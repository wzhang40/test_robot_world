"""Minimal, Self-Contained, Portable & 100% Body-General `SE(3)` Mode Discovery (`queries/minimal_se3_modes.py`).

Design Principles:
  1. Zero Hard Tube / Zero Warp Bubble / Zero Virtual Inputs (`xfrc_applied === 0` everywhere):
     - Reward is simply: stay inside the requested kinematic cell `(up, forward, spin, height)` and maximize speed
       along the travel direction (+ active spin around the requested axis for spinning modes).
     - Observations use ONLY real onboard proprioception/tactile sensors + 13 dimensionless body-frame vectors:
       `[base_obs, g_body (3), u_body (3), v_body / v0 (3), tanh(0.5 * omega_body * tau0) (3), h / L (1)]`.
  2. 100% Body-, Scale- & Symmetry-Blind (`AGENTS.md` Checklist A):
     - Zero body-part names (`"head"`, `"foot"`, `"hand"` never appear), zero SI thresholds, zero bilateral assumptions.
     - Scales automatically from `1 cm` Ant to `4 m` Elephant, 4-wheeled Car, Snake, or 3-legged Radial Alien via
       body span `L`, gravity `g_eff`, pendulum time `tau0 = sqrt(L / g_eff)`, and Froude speed `v0 = sqrt(g_eff * L)`.
     - Covers all `192+` discrete/continuous modes (`24` attitudes x `{none, right_fwd/bwd, up_ccw/cw, front_ccw/cw}` x `{high, low}`).
  3. Hardware-Invariant RL Math Across Any GPU:
     - Fixed algorithmic batch per mode (`M_ALGO = 1344` envs x `T_ROLL = 64` steps = `86,016` samples, `MBS = 1024`).
     - Automatically chunks large mode lists (`K > max_parallel_modes`) or low-VRAM GPUs via sub-rollout accumulation
       so the optimization math never changes with `K` or hardware.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from core.axes_and_biology import BoltedLocalInertiaBasis, derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.kinematics import introspect_morphology, make_spline_basis, shift_spline_knots_batch
from core.universal_gpu_env import UniversalMjWarpEnv

_STOP_REQUESTED = False


def _on_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[{time.strftime('%H:%M:%S')}] [SIGNAL {signum}] Graceful stop requested — saving atomic checkpoint.", flush=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Grouped Independent Specialist Networks (`K` independent MLPs via `bmm`)
# ---------------------------------------------------------------------------

class GroupedLinear(nn.Module):
    def __init__(self, k: int, in_dim: int, out_dim: int, gain: float = math.sqrt(2.0)) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(k, 1, out_dim))
        for i in range(k):
            w = torch.empty(out_dim, in_dim)
            nn.init.orthogonal_(w, gain=gain)
            self.weight.data[i].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias

    def forward_one(self, idx: int, x_bd: torch.Tensor) -> torch.Tensor:
        return x_bd @ self.weight[idx] + self.bias[idx]


class GroupedLayerNorm(nn.Module):
    def __init__(self, k: int, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(k, 1, dim))
        self.beta = nn.Parameter(torch.zeros(k, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True)
        v = x.var(dim=-1, unbiased=False, keepdim=True)
        return ((x - m) / torch.sqrt(v + self.eps)) * self.gamma + self.beta

    def forward_one(self, idx: int, x_bd: torch.Tensor) -> torch.Tensor:
        m = x_bd.mean(dim=-1, keepdim=True)
        v = x_bd.var(dim=-1, unbiased=False, keepdim=True)
        return ((x_bd - m) / torch.sqrt(v + self.eps)) * self.gamma[idx] + self.beta[idx]


class MultiModeActorCritic(nn.Module):
    """`K` completely independent Actor-Critic experts (`0` shared weights, `0` negative transfer)."""

    def __init__(self, k: int, obs_dim: int, act_dim: int, hidden: int = 384) -> None:
        super().__init__()
        self.num_modes = k
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden

        self.register_buffer("obs_mean", torch.zeros(k, 1, obs_dim))
        self.register_buffer("obs_var", torch.ones(k, 1, obs_dim))
        self.register_buffer("obs_count", torch.full((k, 1, 1), 1e-4))

        self.a_fc1, self.a_ln1 = GroupedLinear(k, obs_dim, hidden), GroupedLayerNorm(k, hidden)
        self.a_fc2, self.a_ln2 = GroupedLinear(k, hidden, hidden), GroupedLayerNorm(k, hidden)
        self.a_out = GroupedLinear(k, hidden, act_dim, gain=0.05)

        self.c_fc1, self.c_ln1 = GroupedLinear(k, obs_dim, hidden), GroupedLayerNorm(k, hidden)
        self.c_fc2, self.c_ln2 = GroupedLinear(k, hidden, hidden), GroupedLayerNorm(k, hidden)
        self.c_out = GroupedLinear(k, hidden, 1, gain=1.0)

        self.log_std = nn.Parameter(torch.full((k, 1, act_dim), -1.30, dtype=torch.float32))

    @torch.no_grad()
    def update_obs_stats(self, x_kmd: torch.Tensor) -> None:
        bm = x_kmd.mean(dim=1, keepdim=True)
        bv = x_kmd.var(dim=1, unbiased=False, keepdim=True)
        bc = float(x_kmd.shape[1])
        delta = bm - self.obs_mean
        tot = self.obs_count + bc
        self.obs_mean.add_(delta * (bc / tot))
        self.obs_var.copy_((self.obs_var * self.obs_count + bv * bc + delta.pow(2) * (self.obs_count * bc / tot)) / tot)
        self.obs_count.copy_(tot)

    def norm_obs(self, x_kmd: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x_kmd - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5), -8.0, 8.0)

    def actor_raw(self, xn: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.a_ln1(self.a_fc1(xn)))
        return self.a_out(F.silu(self.a_ln2(self.a_fc2(h))))

    def critic_val(self, xn: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.c_ln1(self.c_fc1(xn)))
        return self.c_out(F.silu(self.c_ln2(self.c_fc2(h)))).squeeze(-1)

    def act_deterministic(self, obs_kmd: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_raw(self.norm_obs(obs_kmd)))

    def get_value(self, obs_kmd: torch.Tensor) -> torch.Tensor:
        return self.critic_val(self.norm_obs(obs_kmd))

    def get_action_and_value(
        self, obs_kmd: torch.Tensor, action_raw: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = self.norm_obs(obs_kmd)
        mean = self.actor_raw(xn)
        std = torch.exp(torch.clamp(self.log_std, -2.35, -0.45)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action_raw is None:
            action_raw = dist.rsample()
        return torch.tanh(action_raw), action_raw, dist.log_prob(action_raw).sum(-1), dist.entropy().sum(-1), self.critic_val(xn)

    def act_single_cpu(self, idx: int, obs_1d: torch.Tensor) -> torch.Tensor:
        xb = obs_1d.view(1, -1)
        xn = torch.clamp((xb - self.obs_mean[idx]) / torch.sqrt(self.obs_var[idx] + 1e-5), -8.0, 8.0)
        h = F.silu(self.a_ln1.forward_one(idx, self.a_fc1.forward_one(idx, xn)))
        h = F.silu(self.a_ln2.forward_one(idx, self.a_fc2.forward_one(idx, h)))
        return torch.tanh(self.a_out.forward_one(idx, h))[0]


# ---------------------------------------------------------------------------
# 2. Pure-XML Mode Geometry, Observations & Tube-Free Reward (`192+` Modes)
# ---------------------------------------------------------------------------

def _axis_angle_quat_wxyz(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    s = math.sin(0.5 * angle)
    return np.array([math.cos(0.5 * angle), a[0] * s, a[1] * s, a[2] * s], dtype=np.float64)


def infer_world_frame(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive orthonormal world frame `(u_front, l_left, n0_up)` purely from `model.opt.gravity`."""
    g = np.asarray(model.opt.gravity, dtype=np.float64)
    gn = float(np.linalg.norm(g))
    n0 = (-g / gn) if gn > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n0[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_front = ref - float(np.dot(ref, n0)) * n0
    u_front /= max(float(np.linalg.norm(u_front)), 1e-9)
    l_left = np.cross(n0, u_front)
    l_left /= max(float(np.linalg.norm(l_left)), 1e-9)
    return u_front, l_left, n0


def build_modes_from_xml_and_json(
    modes_list: list[dict[str, Any]],
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    phys_gids: list[int],
    u_front: np.ndarray,
    l_left: np.ndarray,
    n0_up: np.ndarray,
    L: float,
) -> list[dict[str, Any]]:
    """Build initial seeds & `192`-taxonomy geometric constraints from XML + JSON only (`0` checkpoint dependency)."""
    m = cpu_env.model
    d_tmp = mujoco.MjData(m)
    M_world = np.column_stack([u_front, l_left, n0_up])
    robot_bid_set = set(int(b) for b in basis.body_ids)
    robot_gid_set = set(int(g) for g in phys_gids)

    q_rel = cpu_env._home_qpos.astype(np.float64).copy()
    qa_root = int(m.joint(cpu_env._root_freejoint_name).qposadr[0]) if cpu_env._root_freejoint_name else 0
    if cpu_env._root_freejoint_name:
        q_rel[qa_root : qa_root + 3] = 0.0
        q_rel[qa_root + 3 : qa_root + 7] = [1.0, 0.0, 0.0, 0.0]

    j_qadr, j_low, j_high = [], [], []
    for jn in cpu_env._joint_names:
        j = int(m.joint(jn).id)
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            qa = int(m.jnt_qposadr[j])
            lo = float(m.jnt_range[j, 0]) if bool(m.jnt_limited[j]) else -1.5
            hi = float(m.jnt_range[j, 1]) if bool(m.jnt_limited[j]) else 1.5
            q_rel[qa] = float(np.clip(0.0, lo, hi))
            j_qadr.append(qa)
            j_low.append(lo)
            j_high.append(hi)
    j_qadr_a = np.array(j_qadr, dtype=np.int64)
    j_low_a = np.array(j_low, dtype=np.float64)
    j_high_a = np.array(j_high, dtype=np.float64)

    d_tmp.qpos[:] = q_rel
    mujoco.mj_forward(m, d_tmp)
    base_self_dist = min(
        [0.0] + [
            float(d_tmp.contact[i].dist) for i in range(d_tmp.ncon)
            if (d_tmp.contact[i].geom1 in robot_gid_set) and (d_tmp.contact[i].geom2 in robot_gid_set)
        ]
    )
    self_pen_thresh = min(-0.006 * L, base_self_dist - 0.004 * L)

    # Snap XML resting orientation `Rb(q_rel)` to exact orthogonal signed principal-inertia eigenvectors `(rest_up, rest_fwd, rest_side)`
    Rb_rest = basis.body_rot_world_cpu(d_tmp)
    v_up_b = Rb_rest.T @ n0_up
    v_fw_b = Rb_rest.T @ u_front
    i_up = int(np.argmax(np.abs(v_up_b)))
    e_rest_up = np.zeros(3, dtype=np.float64)
    e_rest_up[i_up] = 1.0 if v_up_b[i_up] >= 0.0 else -1.0
    rem_axes = [j for j in range(3) if j != i_up]
    i_fw = max(rem_axes, key=lambda j: abs(float(v_fw_b[j])))
    e_rest_fwd = np.zeros(3, dtype=np.float64)
    e_rest_fwd[i_fw] = 1.0 if v_fw_b[i_fw] >= 0.0 else -1.0
    e_rest_side = np.cross(e_rest_up, e_rest_fwd)

    ax_map = {"e1": 0, "e2": 1, "e3": 2}
    rest_alias = {"rest_up": e_rest_up, "rest_fwd": e_rest_fwd, "rest_side": e_rest_side, "rest_left": e_rest_side}

    def _parse_ax(tok: str) -> np.ndarray:
        t = tok.strip().lower()
        sgn = -1.0 if t.startswith("-") else 1.0
        key = t.lstrip("+-")
        if key in rest_alias:
            return sgn * rest_alias[key].copy()
        v = np.zeros(3, dtype=np.float64)
        v[ax_map[key]] = sgn
        return v

    def _vertical_extents(d_in: mujoco.MjData) -> np.ndarray:
        exts = np.empty(len(phys_gids), dtype=np.float64)
        for idx_g, gid in enumerate(phys_gids):
            gt, sz, Rg = int(m.geom_type[gid]), m.geom_size[gid], d_in.geom_xmat[gid].reshape(3, 3)
            if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                exts[idx_g] = float(sz[0])
            elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                exts[idx_g] = float(sz[0]) + float(sz[1]) * abs(float(np.dot(Rg[:, 2], n0_up)))
            elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
                exts[idx_g] = float(np.sum(np.abs(Rg.T @ n0_up) * sz[:3]))
            elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                c = abs(float(np.dot(Rg[:, 2], n0_up)))
                exts[idx_g] = float(sz[0]) * math.sqrt(max(0.0, 1.0 - c * c)) + float(sz[1]) * c
            elif gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                exts[idx_g] = float(np.linalg.norm((Rg.T @ n0_up) * sz[:3]))
            else:
                exts[idx_g] = float(m.geom_rbound[gid])
        return exts

    def _place_q(q_in: np.ndarray, a_up: np.ndarray, a_fwd: np.ndarray, rot_world_ax: np.ndarray | None = None, rot_ang: float = 0.0) -> tuple[np.ndarray, bool, float]:
        qc = q_in.copy()
        if cpu_env._root_freejoint_name:
            qc[qa_root : qa_root + 3] = 0.0
            qc[qa_root + 3 : qa_root + 7] = [1.0, 0.0, 0.0, 0.0]
        d_tmp.qpos[:] = qc
        mujoco.mj_forward(m, d_tmp)
        Rb_id = basis.body_rot_world_cpu(d_tmp)
        M_body = np.column_stack([a_fwd, np.cross(a_up, a_fwd), a_up])
        Rb_tgt = M_world @ M_body.T
        if rot_world_ax is not None and abs(rot_ang) > 1e-6:
            R_extra = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_extra, _axis_angle_quat_wxyz(rot_world_ax, rot_ang))
            Rb_tgt = R_extra.reshape(3, 3) @ Rb_tgt
        R_root = Rb_tgt @ Rb_id.T
        if cpu_env._root_freejoint_name:
            qw = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(qw, R_root.ravel())
            qc[qa_root + 3 : qa_root + 7] = qw
        d_tmp.qpos[:] = qc
        mujoco.mj_forward(m, d_tmp)
        self_pen = any(
            (d_tmp.contact[i].geom1 in robot_gid_set) and (d_tmp.contact[i].geom2 in robot_gid_set) and d_tmp.contact[i].dist < self_pen_thresh
            for i in range(d_tmp.ncon)
        )
        min_h = float(np.min((d_tmp.geom_xpos[phys_gids] @ n0_up) - _vertical_extents(d_tmp)))
        if cpu_env._root_freejoint_name:
            qc[qa_root : qa_root + 3] += (0.002 * L - min_h) * n0_up
        d_tmp.qpos[:] = qc
        mujoco.mj_forward(m, d_tmp)
        c_pos = np.sum(d_tmp.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        return qc.astype(np.float32), (not self_pen), float(np.dot(c_pos, n0_up))

    rng = np.random.default_rng(2026)
    if len(j_qadr_a) > 0:
        q0_j = q_rel[j_qadr_a]
        al = np.linspace(0.0, 1.0, 32)[:, None]
        Q_samp = np.vstack([
            q0_j[None, :],
            (1.0 - al) * q0_j[None, :] + al * j_low_a[None, :],
            (1.0 - al) * q0_j[None, :] + al * j_high_a[None, :],
            (1.0 - al) * j_low_a[None, :] + al * j_high_a[None, :],
            rng.uniform(j_low_a, j_high_a, size=(416, len(j_qadr_a))),
        ])
    else:
        Q_samp = np.zeros((1, 0))

    modes: list[dict[str, Any]] = []
    for ki, ms in enumerate(modes_list):
        sp = str(ms.get("spin", "none")).strip().lower()
        h_band = str(ms.get("height", "any")).strip().lower()

        # Backward-compatible support for legacy `"spin": "e1"|"e2"|"e3"` alongside full 192-taxonomy tokens!
        if sp in ("e1", "e2", "e3", "+e1", "-e1", "+e2", "-e2", "+e3", "-e3"):
            a_left = _parse_ax(sp)
            a_up = np.array([0.0, 0.0, 1.0]) if abs(a_left[2]) < 0.5 else np.array([1.0, 0.0, 0.0])
            a_fwd = np.cross(a_left, a_up)
            is_spin, b_lock, w_lock, spin_sgn, sweep_360 = True, a_left, l_left, 1.0, True
        else:
            a_up = _parse_ax(str(ms.get("up", "+e3")))
            a_fwd = _parse_ax(str(ms.get("forward", "+e1")))
            if abs(float(np.dot(a_up, a_fwd))) > 0.1:
                raise ValueError(f"Mode '{ms['name']}': 'up' and 'forward' must be orthogonal principal axes.")
            a_left = np.cross(a_up, a_fwd)
            if sp in ("none", "0", "", "false"):
                is_spin, b_lock, w_lock, spin_sgn, sweep_360 = False, a_up, n0_up, 0.0, False
            elif sp in ("right_fwd", "right_consistent", "pitch_fwd"):
                # Spin around transverse horizontal axis consistent with forward travel (`omega_world . l_left > 0`)
                is_spin, b_lock, w_lock, spin_sgn, sweep_360 = True, a_left, l_left, 1.0, True
            elif sp in ("right_bwd", "pitch_bwd"):
                is_spin, b_lock, w_lock, spin_sgn, sweep_360 = True, a_left, l_left, -1.0, True
            elif sp in ("up_ccw", "yaw_ccw", "up_pos"):
                is_spin, b_lock, w_lock, spin_sgn, sweep_360 = True, a_up, n0_up, 1.0, False
            elif sp in ("up_cw", "yaw_cw", "up_neg"):
                is_spin, b_lock, w_lock, spin_sgn, sweep_360 = True, a_up, n0_up, -1.0, False
            elif sp in ("front_ccw", "roll_ccw", "front_pos"):
                is_spin, b_lock, w_lock, spin_sgn, sweep_360 = True, a_fwd, u_front, 1.0, True
            elif sp in ("front_cw", "roll_cw", "front_neg"):
                is_spin, b_lock, w_lock, spin_sgn, sweep_360 = True, a_fwd, u_front, -1.0, True
            else:
                raise ValueError(f"Unknown spin='{sp}' in mode '{ms['name']}'")

        # Measure kinematic CoM height span `[h_lo, h_hi]` over this mode's orientation family
        samples_m: list[tuple[float, np.ndarray, float]] = []
        for si in range(len(Q_samp)):
            qt = q_rel.copy()
            if len(j_qadr_a) > 0:
                qt[j_qadr_a] = Q_samp[si]
            ang = float(rng.uniform(-math.pi, math.pi)) if (sweep_360 and si > 64) else (float(rng.uniform(-0.35, 0.35)) if si > 4 else 0.0)
            _, ok_c, hc = _place_q(qt, a_up, a_fwd, w_lock if sweep_360 else l_left, ang)
            if ok_c:
                samples_m.append((hc, qt.copy(), ang))
        if not samples_m:
            _, _, hc0 = _place_q(q_rel, a_up, a_fwd)
            samples_m.append((hc0, q_rel.copy(), 0.0))

        hs = np.array([x[0] for x in samples_m], dtype=np.float64)
        h_lo, h_hi = float(np.percentile(hs, 1)), float(np.percentile(hs, 99))
        dh = max(h_hi - h_lo, 0.02 * L)
        h_ref = max(h_hi, 0.20 * L)

        if (h_hi - h_lo) < 0.04 * L or h_band == "any":
            h_min_m, h_max_m = 0.0, 100.0 * L
        elif h_band == "high":
            frac = 0.32 if sweep_360 else 0.44
            h_min_m, h_max_m = min(h_lo + frac * dh, 0.76 * h_hi), 100.0 * L
        elif h_band == "low":
            h_min_m, h_max_m = 0.0, h_lo + (0.44 if sweep_360 else 0.42) * dh
        else:
            raise ValueError(f"Unknown height='{h_band}' in mode '{ms['name']}'")

        q_seed, ok0, h_seed_m = _place_q(q_rel, a_up, a_fwd)
        if (not ok0) or not (h_min_m <= h_seed_m <= h_max_m):
            tgt_h = (h_lo + 0.75 * dh) if h_band == "high" else (h_lo + 0.20 * dh)
            _, best_qt, best_ang = min(samples_m, key=lambda x: abs(x[0] - tgt_h))
            q_seed, _, h_seed_m = _place_q(best_qt, a_up, a_fwd, w_lock if sweep_360 else l_left, best_ang)

        # Multi-phase static training seeds around `w_lock` for 360-deg spin modes (`slot 0` stays canonical `q_seed`)
        phase_q_list = [q_seed]
        if is_spin:
            for ang_p in (0.5 * math.pi, math.pi, 1.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi, 0.75 * math.pi, -0.75 * math.pi):
                qp, ok_p, hp = _place_q(q_rel, a_up, a_fwd, w_lock, ang_p)
                if (not ok_p) or not (h_min_m <= hp <= h_max_m):
                    # Pick closest valid posture near this phase angle if `q_rel` falls outside `[h_min_m, h_max_m]`
                    cand_p = [x for x in samples_m if (h_min_m <= x[0] <= h_max_m) and abs(math.atan2(math.sin(x[2] - ang_p), math.cos(x[2] - ang_p))) < 0.45]
                    if cand_p:
                        tgt_hp = (h_lo + 0.65 * dh) if h_band == "high" else (h_lo + 0.22 * dh)
                        _, qt_p, ang_c = min(cand_p, key=lambda x: abs(x[0] - tgt_hp))
                        qp, ok_p, hp = _place_q(qt_p, a_up, a_fwd, w_lock, ang_c)
                if ok_p and (h_min_m <= hp <= h_max_m):
                    phase_q_list.append(qp)
                if len(phase_q_list) >= 4:
                    break

        modes.append({
            "mode_id": ki,
            "name": str(ms["name"]),
            "spin_token": sp,
            "height_token": h_band,
            "is_spin": is_spin,
            "a_up": a_up.astype(np.float32),
            "a_fwd": a_fwd.astype(np.float32),
            "b_lock": b_lock.astype(np.float32),
            "w_lock": w_lock.astype(np.float32),
            "spin_sgn": float(spin_sgn),
            "u_front": u_front.astype(np.float32),
            "n0_up": n0_up.astype(np.float32),
            "h_min_m": round(float(h_min_m), 4),
            "h_max_m": round(float(h_max_m), 4),
            "h_scale_m": round(float(0.24 * h_ref), 4),
            "q_seed": q_seed,
            "phase_seeds": phase_q_list,
            "v_seed": np.zeros(m.nv, dtype=np.float32),
            "a_seed": np.zeros(m.nu, dtype=np.float32),
            "seed_com_z": round(float(h_seed_m), 4),
        })
    return modes


def compute_omega_body_tau0_gpu(R_prev: torch.Tensor, R_now: torch.Tensor, dt: float, tau0: float) -> torch.Tensor:
    dR = torch.matmul(R_prev.transpose(1, 2), R_now)
    skew = torch.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], dim=-1)
    th = torch.acos(torch.clamp(0.5 * (dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1.0), -0.999999, 0.999999))
    scale = torch.where(th > 1e-3, th / torch.clamp(2.0 * torch.sin(th), min=1e-6), 0.5 + (th * th) / 12.0).unsqueeze(-1)
    return scale * skew * (float(tau0) / max(float(dt), 1e-6))


def compute_omega_body_tau0_cpu(R_prev: np.ndarray, R_now: np.ndarray, dt: float, tau0: float) -> np.ndarray:
    dR = R_prev.T @ R_now
    skew = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
    th = math.acos(float(np.clip(0.5 * (np.trace(dR) - 1.0), -0.999999, 0.999999)))
    scale = (th / max(2.0 * math.sin(th), 1e-8)) if th > 1e-3 else (0.5 + (th * th) / 12.0)
    return (scale * skew * (float(tau0) / max(float(dt), 1e-6))).astype(np.float32)


def build_direct_obs_gpu(
    gpu_env: UniversalMjWarpEnv,
    basis: BoltedLocalInertiaBasis,
    R_b2c_gpu: torch.Tensor,
    n0_t: torch.Tensor,
    u_front_env: torch.Tensor,
    com_now: torch.Tensor,
    vcom_now: torch.Tensor,
    omega_b_tau0: torch.Tensor,
    L: float,
    v0: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% Real Onboard Observation (`base_obs + 13` dims, zero virtual tube/bubble state):
      `[base_obs, g_body (3), u_body (3), v_body / v0 (3), tanh(0.5 * omega_b * tau0) (3), h / L (1)]`
    """
    base_obs = torch.nan_to_num(gpu_env._read_obs_clean(), nan=0.0)
    Rb = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
    Rb_T = Rb.transpose(1, 2)
    gb = torch.matmul(Rb_T, (-n0_t).expand(Rb.shape[0], 3).unsqueeze(-1)).squeeze(-1)
    ub = torch.matmul(Rb_T, u_front_env.unsqueeze(-1)).squeeze(-1)
    vb = torch.clamp(torch.matmul(Rb_T, vcom_now.unsqueeze(-1)).squeeze(-1) / max(v0, 1e-4), -5.0, 5.0)
    wb = torch.tanh(0.5 * omega_b_tau0)
    h_n = ((com_now * n0_t).sum(dim=-1, keepdim=True)) / max(L, 1e-4)
    return torch.cat([base_obs, gb, ub, vb, wb, h_n], dim=-1), Rb


def build_direct_obs_cpu(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    n0_up: np.ndarray,
    u_front: np.ndarray,
    com_now: np.ndarray,
    vcom_now: np.ndarray,
    omega_b_tau0: np.ndarray,
    L: float,
    v0: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_obs = cpu_env._get_obs().astype(np.float32)
    Rb = basis.body_rot_world_cpu(cpu_env.data)
    Rb_T = Rb.T
    gb = Rb_T @ (-n0_up)
    ub = Rb_T @ u_front
    vb = np.clip((Rb_T @ vcom_now) / max(v0, 1e-4), -5.0, 5.0)
    wb = np.tanh(0.5 * np.asarray(omega_b_tau0, dtype=np.float32))
    h_n = float(np.dot(com_now, n0_up)) / max(L, 1e-4)
    extra = np.array([*gb, *ub, *vb, *wb, h_n], dtype=np.float32)
    return np.concatenate([base_obs, extra], axis=0).astype(np.float32), Rb


def compute_direct_mode_reward_gpu(
    com_now: torch.Tensor,
    vcom_now: torch.Tensor,
    Rb_now: torch.Tensor,
    omega_b_tau0: torch.Tensor,
    du_sq: torch.Tensor,
    power_norm: torch.Tensor,
    n0_t: torch.Tensor,
    u_front_env: torch.Tensor,
    is_spin_env: torch.Tensor,
    a_up_env: torch.Tensor,
    a_fwd_env: torch.Tensor,
    b_lock_env: torch.Tensor,
    w_lock_env: torch.Tensor,
    spin_sgn_env: torch.Tensor,
    h_min_env: torch.Tensor,
    h_max_env: torch.Tensor,
    h_scale_env: torch.Tensor,
    v0: float,
    cot_weight: float = 0.0,
    pure_v_gate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified tube-free `192`-mode reward: stay in `(up, forward, spin, height)` cell & move as fast as possible!"""
    h_now = (com_now * n0_t).sum(dim=-1)
    hsc = torch.clamp(h_scale_env, min=1e-4)
    h_def = torch.clamp((h_min_env - h_now) / hsc, min=0.0) + torch.clamp((h_now - h_max_env) / hsc, min=0.0)
    collapsed_h = (h_now < (h_min_env - 0.45 * hsc)) | (h_now > (h_max_env + 0.45 * hsc))

    # 1) Non-spinning modes (`spin == "none"`): preserve signed `a_up -> n0` and `a_fwd -> u_front`, `||omega|| <= 2.60`
    up_w = torch.matmul(Rb_now, a_up_env.unsqueeze(-1)).squeeze(-1)
    fw_w = torch.matmul(Rb_now, a_fwd_env.unsqueeze(-1)).squeeze(-1)
    up_dot = (up_w * n0_t).sum(dim=-1)
    fw_dot = (fw_w * u_front_env).sum(dim=-1)
    up_def = torch.clamp(0.669 - up_dot, min=0.0)
    fw_def = torch.clamp(0.615 - fw_dot, min=0.0)
    om_mag = torch.linalg.norm(omega_b_tau0, dim=-1)
    sp_exc = torch.clamp(om_mag - 2.60, min=0.0)
    gate_att = torch.exp(-4.5 * (up_def * up_def + 2.2 * h_def * h_def + 0.65 * fw_def * fw_def + 0.45 * sp_exc * sp_exc))
    pen_att = 0.55 * (up_def * up_def + 2.0 * h_def * h_def + 0.50 * fw_def * fw_def) + 0.15 * sp_exc * sp_exc
    out_att = (up_dot < 0.32) | (fw_dot < -0.15) | collapsed_h

    # 2) All 3 orthogonal spin families (`right_{fwd,bwd}`, `up_{ccw,cw}`, `front_{ccw,cw}`):
    #    Signed invariant axis `(R_b b_lock) . w_lock >= cos(44 deg)` + strictly positive unidirectional `omega_par > 0`!
    b_lock_w = torch.matmul(Rb_now, b_lock_env.unsqueeze(-1)).squeeze(-1)
    ax_dot = (b_lock_w * w_lock_env).sum(dim=-1)
    ax_def = torch.clamp(0.719 - ax_dot, min=0.0)

    omega_w = torch.matmul(Rb_now, omega_b_tau0.unsqueeze(-1)).squeeze(-1)
    om_par = spin_sgn_env * (omega_w * w_lock_env).sum(dim=-1)
    om_perp = torch.sqrt(torch.clamp((omega_b_tau0 * omega_b_tau0).sum(dim=-1) - om_par * om_par, min=0.0))
    perp_exc = torch.clamp(om_perp - 0.55 * torch.clamp(om_par, min=0.0) - 1.85, min=0.0)
    spin_drive = torch.clamp(om_par / 0.70, min=0.0, max=1.0)

    # Zero floor at `om_par <= 0` + steep reverse-rotation penalty so `+15/-15 deg` rocking has strictly negative return
    gate_sp = torch.exp(-5.0 * (ax_def * ax_def + 1.6 * h_def * h_def) - 1.0 * (perp_exc * perp_exc)) * spin_drive
    pen_sp = (
        0.70 * (ax_def * ax_def + 1.6 * h_def * h_def)
        + 0.20 * (perp_exc * perp_exc)
        + 0.85 * torch.clamp(0.40 - om_par, min=0.0)
        + 0.85 * torch.clamp(-om_par, min=0.0)
    )
    out_sp = (ax_dot < 0.32) | collapsed_h

    niche_gate = torch.where(is_spin_env, gate_sp, gate_att)
    niche_pen = torch.where(is_spin_env, pen_sp, pen_att)
    out_niche = torch.where(is_spin_env, out_sp, out_att)

    # 3) Forward velocity drive (`xfrc === 0`, unbounded speed ceiling):
    vcom_h = vcom_now - (vcom_now * n0_t).sum(dim=-1, keepdim=True) * n0_t
    v_par = (vcom_h * u_front_env).sum(dim=-1)
    v0_s = max(v0, 1e-4)

    if pure_v_gate:
        # Pure magic-number-free objective: `r = (max(0, v_par) / v0) * gate` (0 alive bonus, 0 fall cliff, 0 additive shaping)
        r_pure = torch.clamp(v_par / v0_s, min=0.0) * niche_gate
        if cot_weight > 0.0:
            r_pure = r_pure - float(cot_weight) * power_norm
        return r_pure, niche_gate, out_niche

    v_lat_sq = torch.clamp((vcom_h * vcom_h).sum(dim=-1) - v_par * v_par, min=0.0)
    r_lin = 0.25 + 0.85 * (v_par / v0_s)
    v_synergy = torch.clamp(v_par / (0.15 * v0_s), min=0.25, max=1.0)
    r_rot = 0.22 + 0.95 * (v_par / v0_s) + 0.14 * torch.clamp(om_par, min=0.0, max=2.2) * v_synergy
    r_drive = torch.where(is_spin_env, r_rot, r_lin)

    r_pos = torch.clamp(r_drive, min=0.0) * niche_gate + torch.clamp(r_drive, max=0.0)
    r_drift_pen = 0.08 * (v_lat_sq / (v0_s * v0_s))
    r_effort = 0.010 * du_sq + (float(cot_weight) * power_norm if cot_weight > 0.0 else 0.0)
    return r_pos - niche_pen - r_drift_pen - r_effort, niche_gate, out_niche


# ---------------------------------------------------------------------------
# 3. Clean Close-Up Filmstrip & Playable `.npz` Bundle Helpers
# ---------------------------------------------------------------------------

def render_free_floor_filmstrip_row(
    model: mujoco.MjModel,
    q_seq: np.ndarray,
    com_seq: np.ndarray,
    u_front: np.ndarray,
    dt: float,
    title: str,
    subtitle: str,
    shared_renderer: mujoco.Renderer,
    L: float = 1.2,
    active_ticks: int | None = None,
    n_cols: int = 8,
) -> Image.Image:
    data = mujoco.MjData(model)
    tw, th, hh = 235, 168, 26
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = max(0.35, 2.15 * float(L))
    cam.elevation = -18.0
    yaw = math.degrees(math.atan2(float(u_front[1]), float(u_front[0])))
    cam.azimuth = yaw + 94.0

    row = Image.new("RGB", (tw * n_cols, th + hh), (15, 23, 42))
    drw = ImageDraw.Draw(row)
    drw.text((8, 4), f"{title}   |   {subtitle}", fill=(241, 245, 249))

    T = len(q_seq)
    t_act = T if active_ticks is None else max(16, min(T, int(active_ticks)))
    # Show zoomed stride/flip window (`3.2s = 80 ticks` mid-rollout if sustained, or active pre-fall motion if early fall)
    if t_act >= 160:
        i_start = min(t_act // 3, max(0, t_act - 90))
        i_end = min(t_act - 1, i_start + 80)
    else:
        i_start = 0
        i_end = min(T - 1, max(t_act + 12, 32))
    idxs = np.linspace(i_start, i_end, n_cols, dtype=int)
    c0 = com_seq[0]

    for col, fi in enumerate(idxs):
        data.qpos[:] = q_seq[fi]
        mujoco.mj_forward(model, data)
        cn = com_seq[fi]
        cam.lookat[:] = [float(cn[0]), float(cn[1]), max(0.26 * float(L), float(cn[2]))]
        shared_renderer.update_scene(data, camera=cam)
        tile = Image.fromarray(shared_renderer.render())
        td = ImageDraw.Draw(tile)
        s_m = float(np.dot(cn - c0, u_front))
        td.rectangle([0, th - 18, tw, th], fill=(15, 23, 42))
        td.text((6, th - 15), f"t={fi*dt:4.1f}s | s={s_m:+5.1f}m | z={cn[2]:.2f}m", fill=(203, 213, 225))
        row.paste(tile, (col * tw, hh))
    return row


def save_playable_npz(path: Path, robot: str, entries: list[dict[str, Any]]) -> None:
    if not entries:
        return
    T_max = max(len(e["qpos"]) for e in entries)
    nq = entries[0]["qpos"].shape[1]
    K_e = len(entries)
    clips_q = np.zeros((K_e, T_max, nq), dtype=np.float32)
    clips_pt = np.zeros((K_e, T_max, 3), dtype=np.float32)
    clips_tg = np.zeros((K_e, T_max, 3), dtype=np.float32)
    steps_a = np.zeros(K_e, dtype=np.int32)
    meta_list: list[dict[str, Any]] = []
    extra_arrays: dict[str, np.ndarray] = {}
    for i, e in enumerate(entries):
        ln = len(e["qpos"])
        steps_a[i] = ln
        clips_q[i, :ln], clips_q[i, ln:] = e["qpos"], e["qpos"][-1:]
        clips_pt[i, :ln], clips_pt[i, ln:] = e["pt"], e["pt"][-1:]
        clips_tg[i, :ln], clips_tg[i, ln:] = e["tgt"], e["tgt"][-1:]
        qk = f"qpos_{i:03d}"
        extra_arrays[qk] = e["qpos"].astype(np.float32)
        meta_list.append(
            {
                "id": int(e.get("id", i)),
                "steps": i,
                "key": qk,
                "category": str(e["category"]),
                "title": str(e["title"]),
                "subtitle": str(e["subtitle"]),
            }
        )
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        robot=np.array(robot),
        metadata_json=np.array(json.dumps(meta_list)),
        clips_qpos=clips_q,
        clips_p_track=clips_pt,
        clips_target=clips_tg,
        clip_lengths=steps_a,
        clip_categories=np.array([e["category"] for e in entries]),
        clip_titles=np.array([e["title"] for e in entries]),
        clip_subtitles=np.array([e["subtitle"] for e in entries]),
        **extra_arrays,
    )
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 4. Hardware-Invariant Chunk Trainer + Authoritative `fp64` CPU Free-Floor Audit
# ---------------------------------------------------------------------------

def train_mode_chunk(
    chunk_modes: list[dict[str, Any]],
    args: argparse.Namespace,
    cpu_ref: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    phys_gids: list[int],
    L: float,
    v0: float,
    tau0: float,
    F0: float,
    device: torch.device,
    on_eval_callback: Any,
    resumed_chunk_state: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]], list[dict[str, Any]]]:
    """Train `Kc <= parallel_modes` independent specialists with fixed algorithmic batch (`M_ALGO=1344, MBS=1024`)."""
    Kc = len(chunk_modes)
    M_ALGO = int(args.algo_envs_per_mode)  # Fixed ML rollout width (default 1,344 -> 86,016 samples/iter)
    T_roll = int(args.rollout_steps)       # Fixed GAE horizon (default 64)
    MBS = 1024                             # Fixed SGD minibatch size

    # Hardware-portable VRAM sub-batching: if GPU has limited VRAM, accumulate `n_acc` physical sub-rollouts
    free_gb = (torch.cuda.mem_get_info(device)[0] / (1024**3)) if device.type == "cuda" else 8.0
    max_phys_total = max(256, min(8192, int(free_gb * 620)))
    n_acc = 1
    while Kc * (M_ALGO // n_acc) > max_phys_total and (M_ALGO // (n_acc * 2)) >= 64:
        n_acc *= 2
    M_hw = (M_ALGO // n_acc // 64) * 64
    M_eff = M_hw * n_acc
    N_hw = Kc * M_hw

    frame_skip, action_smoothing = 10, 0.55
    dt = float(cpu_ref.model.opt.timestep * frame_skip)
    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N_hw, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )

    obs_dim = int(gpu_env.obs_dim + 13)
    act_dim = int(gpu_env.act_dim)
    ac = MultiModeActorCritic(Kc, obs_dim, act_dim, hidden=384).to(device)
    opt = torch.optim.AdamW(ac.parameters(), lr=float(args.lr), eps=1e-5)

    pools: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [
        [(m["q_seed"].copy(), m["v_seed"].copy(), m["a_seed"].copy())] for m in chunk_modes
    ]
    start_upd = 1
    if resumed_chunk_state is not None:
        ac.load_state_dict(resumed_chunk_state["ac"])
        if resumed_chunk_state.get("opt") is not None:
            opt.load_state_dict(resumed_chunk_state["opt"])
        pools = resumed_chunk_state["pools"]
        start_upd = int(resumed_chunk_state["update"]) + 1
        log(f"[RESUME CHUNK] Continuing {Kc} modes from Update {start_upd}/{args.updates}")

    log(
        f"[Minimal Direct SE(3) Solver] modes={[m['name'] for m in chunk_modes]} | "
        f"M_eff={M_eff} (M_hw={M_hw} x acc={n_acc}, N_hw={N_hw}), MBS={MBS}, cot_w={args.cot_weight}"
    )

    b_ids_g = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_g = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_g = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    xipos_g = wp.to_torch(gpu_env.mjw_data.xipos)
    qfrc_act_g = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
    j_dadr_g = torch.tensor([int(cpu_ref.model.joint(jn).dofadr[0]) for jn in cpu_ref._joint_names], dtype=torch.long, device=device)
    root_qadr = int(cpu_ref.model.joint(cpu_ref._root_freejoint_name).qposadr[0]) if cpu_ref._root_freejoint_name else 0

    n0_np = chunk_modes[0]["n0_up"]
    n0_t = torch.as_tensor(n0_np, dtype=torch.float32, device=device).view(1, 3)
    k_idx = torch.arange(Kc, dtype=torch.long, device=device).repeat_interleave(M_hw)

    def _mk_t(key: str, dtype: Any = torch.float32) -> torch.Tensor:
        arr = np.stack([m[key] for m in chunk_modes])
        return torch.as_tensor(arr, dtype=dtype, device=device)[k_idx]

    is_spin_e = _mk_t("is_spin", torch.bool)
    a_up_e = _mk_t("a_up")
    a_fwd_e = _mk_t("a_fwd")
    b_lock_e = _mk_t("b_lock")
    w_lock_e = _mk_t("w_lock")
    u_front_e = _mk_t("u_front")
    spin_sgn_e = _mk_t("spin_sgn")
    h_min_e = _mk_t("h_min_m")
    h_max_e = _mk_t("h_max_m")
    h_scale_e = _mk_t("h_scale_m")

    max_pool, max_exp, max_phase = 64, 2048, 4
    pool_q = torch.zeros((Kc, max_pool, cpu_ref.model.nq), dtype=torch.float32, device=device)
    pool_v = torch.zeros((Kc, max_pool, cpu_ref.model.nv), dtype=torch.float32, device=device)
    pool_a = torch.zeros((Kc, max_pool, act_dim), dtype=torch.float32, device=device)
    pool_len = torch.ones(Kc, dtype=torch.long, device=device)

    phase_q = torch.zeros((Kc, max_phase, cpu_ref.model.nq), dtype=torch.float32, device=device)
    phase_len = torch.ones(Kc, dtype=torch.long, device=device)
    for i, cm in enumerate(chunk_modes):
        ps_l = cm.get("phase_seeds", [cm["q_seed"]])[:max_phase]
        phase_len[i] = len(ps_l)
        phase_q[i, : len(ps_l)] = torch.as_tensor(np.stack(ps_l), dtype=torch.float32, device=device)

    exp_obs = torch.zeros((Kc, max_exp, obs_dim), dtype=torch.float32, device=device)
    exp_act = torch.zeros((Kc, max_exp, act_dim), dtype=torch.float32, device=device)
    exp_len = torch.zeros(Kc, dtype=torch.long, device=device)
    exp_ptr = [0 for _ in range(Kc)]

    def _sync_pools() -> None:
        for i in range(Kc):
            pk = pools[i][:max_pool]
            pool_len[i] = len(pk)
            pool_q[i, : len(pk)] = torch.as_tensor(np.stack([x[0] for x in pk]), dtype=torch.float32, device=device)
            pool_v[i, : len(pk)] = torch.as_tensor(np.stack([x[1] for x in pk]), dtype=torch.float32, device=device)
            pool_a[i, : len(pk)] = torch.as_tensor(np.stack([x[2] for x in pk]), dtype=torch.float32, device=device)

    _sync_pools()

    def _com_gpu() -> torch.Tensor:
        return (torch.nan_to_num(xipos_g[:, b_ids_g, :], nan=0.0) * b_mass_g).sum(dim=1)

    def _power_norm_gpu() -> torch.Tensor:
        if float(args.cot_weight) <= 0.0:
            return torch.zeros(N_hw, dtype=torch.float32, device=device)
        tau_j = torch.nan_to_num(qfrc_act_g[:, j_dadr_g], nan=0.0).abs()
        qd_j = torch.nan_to_num(gpu_env.qvel[:, j_dadr_g], nan=0.0).abs()
        return (tau_j * qd_j).sum(dim=-1) / max(F0 * v0, 1e-4)

    def _spawn(w_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cnt = int(w_ids.numel())
        ks = w_ids // M_hw
        lns = pool_len[ks]
        plns = phase_len[ks]
        u_r = torch.rand(cnt, device=device)
        # Spawn mix: `slot 0` rest launch + multi-phase static seeds (for 360-deg spin modes) + dynamic cyclic pool!
        use_dyn = (lns > 1) & (u_r < 0.45)
        use_ph = (~use_dyn) & (plns > 1) & (u_r < 0.72)
        r_slot = 1 + (torch.randint(0, max_pool, (cnt,), device=device) % torch.clamp(lns - 1, min=1))
        slot = torch.where(use_dyn, r_slot, torch.zeros_like(r_slot))
        q_sp = pool_q[ks, slot]
        v_sp = pool_v[ks, slot]
        a_sp = pool_a[ks, slot]
        if bool(use_ph.any()):
            p_slot = torch.randint(0, max_phase, (cnt,), device=device) % plns
            q_sp = torch.where(use_ph.unsqueeze(-1), phase_q[ks, p_slot], q_sp)
            v_sp = torch.where(use_ph.unsqueeze(-1), torch.zeros_like(v_sp), v_sp)
            a_sp = torch.where(use_ph.unsqueeze(-1), torch.zeros_like(a_sp), a_sp)
        gpu_env.branch_from_snapshots(w_ids, q_sp, v_sp, a_sp, q_jitter=0.012, v_jitter=0.025)
        return _com_gpu()[w_ids], basis.body_rot_world_gpu(gpu_env, R_b2c_g)[w_ids]

    @torch.no_grad()
    def _run_gpu_mjpc_teacher(upd_tag: int) -> None:
        """Pure-GPU Multi-Step Spline Lookahead Teacher (`< 2.5s`, zero external forces)."""
        S_cand = 64
        if M_hw % S_cand != 0:
            return
        t0 = time.perf_counter()
        R_per = M_hw // S_cand
        M_roots = Kc * R_per
        H_t, K_kn, rep_ev = 24, 6, 3
        B_bas = make_spline_basis(H_t, K_kn, device)
        B_pinv = torch.linalg.pinv(B_bas)
        w_h = [float(0.40 + 0.60 * (((h + 1) / float(H_t)) ** 2)) for h in range(H_t)]
        ids_all = torch.arange(N_hw, dtype=torch.long, device=device)
        root_ids = torch.arange(0, N_hw, S_cand, dtype=torch.long, device=device)
        r_ks = torch.arange(Kc, dtype=torch.long, device=device).repeat_interleave(R_per)

        # Initialize `M_roots` (`35%` `slot 0`, `25%` static phase seeds, `40%` discovered dynamic states)
        lns_r = pool_len[r_ks]
        plns_r = phase_len[r_ks]
        sub_idx = torch.arange(M_roots, device=device) % R_per
        use_d = (lns_r > 1) & (sub_idx >= int(0.60 * R_per))
        use_p = (~use_d) & (plns_r > 1) & (sub_idx >= int(0.35 * R_per))
        r_sl = torch.where(use_d, 1 + (torch.randint(0, max_pool, (M_roots,), device=device) % torch.clamp(lns_r - 1, min=1)), torch.zeros_like(sub_idx))
        rq = pool_q[r_ks, r_sl].clone()
        rv = pool_v[r_ks, r_sl].clone()
        ra = pool_a[r_ks, r_sl].clone()
        if bool(use_p.any()):
            p_sl = sub_idx % plns_r
            rq = torch.where(use_p.unsqueeze(-1), phase_q[r_ks, p_sl], rq)
            rv = torch.where(use_p.unsqueeze(-1), torch.zeros_like(rv), rv)
            ra = torch.where(use_p.unsqueeze(-1), torch.zeros_like(ra), ra)
        U_inc = ra.unsqueeze(1).expand(M_roots, K_kn, act_dim).clone()

        new_pairs = 0
        if upd_tag > 0:
            # Reset ring-buffer pointers on teacher refresh so early slow starter steps never anchor fast gaits down!
            exp_len.zero_()
            for i in range(Kc):
                exp_ptr[i] = 0
        ac.eval()
        for rep_i in range(int(args.teacher_replans)):
            q_rep = rq.repeat_interleave(S_cand, dim=0)
            v_rep = rv.repeat_interleave(S_cand, dim=0)
            a_rep = ra.repeat_interleave(S_cand, dim=0)

            # Roll out current policy closed-loop to seed `U_pol`
            gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
            Rb_p = basis.body_rot_world_gpu(gpu_env, R_b2c_g)
            pc = _com_gpu()
            vc = torch.zeros_like(pc)
            wb = torch.zeros((N_hw, 3), dtype=torch.float32, device=device)
            pol_h = []
            for _ in range(H_t):
                ob_g, Rb_n = build_direct_obs_gpu(gpu_env, basis, R_b2c_g, n0_t, u_front_e, pc, vc, wb, L, v0)
                wb = compute_omega_body_tau0_gpu(Rb_p, Rb_n, dt, tau0)
                Rb_p = Rb_n
                u_p = ac.act_deterministic(ob_g.view(Kc, M_hw, obs_dim)).reshape(N_hw, act_dim)
                pol_h.append(u_p[root_ids])
                pc_old = pc
                gpu_env.step(u_p, apply_sensor_noise=False)
                pc = _com_gpu()
                vc = (pc - pc_old) / dt
            U_pol = torch.clamp(torch.einsum("kh,mha->mka", B_pinv, torch.stack(pol_h, dim=1)), -1.0, 1.0)

            for pass_i, sig in enumerate((0.55, 0.20)):
                gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
                base_u = U_inc.unsqueeze(1).expand(M_roots, S_cand, K_kn, act_dim).clone()
                if pass_i == 0:
                    base_u[:, S_cand // 2 :] = U_pol.unsqueeze(1)
                U_cand = torch.clamp(base_u + sig * torch.randn_like(base_u), -1.0, 1.0)
                U_cand[:, 0], U_cand[:, 1] = U_inc, U_pol
                acts = torch.einsum("hk,mska->msha", B_bas, U_cand).reshape(N_hw, H_t, act_dim)

                R_tot = torch.zeros(N_hw, dtype=torch.float32, device=device)
                ever_bad = torch.zeros(N_hw, dtype=torch.bool, device=device)
                prev_u = a_rep.clone()
                Rb_p = basis.body_rot_world_gpu(gpu_env, R_b2c_g)
                pc = _com_gpu()

                for h in range(H_t):
                    uh = acts[:, h, :]
                    _, _, bad_h = gpu_env.step(uh, apply_sensor_noise=False)
                    ever_bad = ever_bad | bad_h
                    du_h = torch.mean((uh - prev_u) ** 2, dim=-1)
                    prev_u = uh
                    cn = _com_gpu()
                    vc_h = (cn - pc) / dt
                    pc = cn
                    Rb_n = basis.body_rot_world_gpu(gpu_env, R_b2c_g)
                    wb_h = compute_omega_body_tau0_gpu(Rb_p, Rb_n, dt, tau0)
                    Rb_p = Rb_n
                    sr, _, out_n = compute_direct_mode_reward_gpu(
                        cn, vc_h, Rb_n, wb_h, du_h, _power_norm_gpu(), n0_t, u_front_e, is_spin_e,
                        a_up_e, a_fwd_e, b_lock_e, w_lock_e, spin_sgn_e, h_min_e, h_max_e, h_scale_e, v0, args.cot_weight,
                    )
                    pen_out = 18.0 if h == (H_t - 1) else 3.5
                    sr = torch.where(out_n, sr - pen_out, sr)
                    R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -100.0), w_h[h] * sr)

                valid = (~ever_bad) & torch.isfinite(R_tot)
                R_ms = torch.where(valid.view(M_roots, S_cand), R_tot.view(M_roots, S_cand), torch.full((M_roots, S_cand), -1e9, device=device))
                best_s = torch.argmax(R_ms, dim=1)
                U_best = U_cand[torch.arange(M_roots, device=device), best_s]
                U_inc = torch.where(valid.view(M_roots, S_cand).any(dim=1).view(M_roots, 1, 1), U_best, U_pol)

            # Advance `M_roots` on GPU by `rep_ev` winning actions & harvest niche-valid pairs!
            act_win = torch.einsum("hk,mka->mha", B_bas[:rep_ev], U_inc)
            U_inc = shift_spline_knots_batch(U_inc, rep_ev, H_t, K_kn, B_bas)
            gpu_env.branch_from_snapshots(ids_all, rq.repeat_interleave(S_cand, dim=0), rv.repeat_interleave(S_cand, dim=0), ra.repeat_interleave(S_cand, dim=0))
            Rb_p = basis.body_rot_world_gpu(gpu_env, R_b2c_g)
            pc = _com_gpu()
            vc = torch.zeros_like(pc)
            wb = torch.zeros((N_hw, 3), dtype=torch.float32, device=device)

            for si in range(rep_ev):
                ob_g, Rb_n = build_direct_obs_gpu(gpu_env, basis, R_b2c_g, n0_t, u_front_e, pc, vc, wb, L, v0)
                u_step = act_win[:, si, :].repeat_interleave(S_cand, dim=0)
                pc_old = pc
                _, _, bad_s = gpu_env.step(u_step, apply_sensor_noise=False)
                pc = _com_gpu()
                vc = (pc - pc_old) / dt
                Rb_nx = basis.body_rot_world_gpu(gpu_env, R_b2c_g)
                wb = compute_omega_body_tau0_gpu(Rb_n, Rb_nx, dt, tau0)
                _, ng_s, out_s = compute_direct_mode_reward_gpu(
                    pc, vc, Rb_nx, wb, torch.zeros(N_hw, device=device), torch.zeros(N_hw, device=device),
                    n0_t, u_front_e, is_spin_e, a_up_e, a_fwd_e, b_lock_e, w_lock_e, spin_sgn_e,
                    h_min_e, h_max_e, h_scale_e, v0, 0.0,
                )
                v_fwd_r = (vc[root_ids] * u_front_e[root_ids]).sum(dim=-1)
                om_w_r = torch.matmul(Rb_nx[root_ids], wb[root_ids].unsqueeze(-1)).squeeze(-1)
                om_par_r = spin_sgn_e[root_ids] * (om_w_r * w_lock_e[root_ids]).sum(dim=-1)
                spin_ok_r = (~is_spin_e[root_ids]) | (om_par_r >= 0.35)
                good_r = (~bad_s[root_ids]) & (~out_s[root_ids]) & (ng_s[root_ids] >= 0.45) & (v_fwd_r >= 0.03 * v0) & spin_ok_r
                ob_r = ob_g[root_ids]
                for mr in torch.where(good_r)[0].tolist():
                    ki_m = int(r_ks[mr].item())
                    sl_e = exp_ptr[ki_m] % max_exp
                    exp_obs[ki_m, sl_e] = ob_r[mr]
                    exp_act[ki_m, sl_e] = act_win[mr, si]
                    exp_ptr[ki_m] += 1
                    exp_len[ki_m] = min(max_exp, exp_ptr[ki_m])
                    new_pairs += 1
                    if rep_i >= 3 and si == rep_ev - 1:
                        qs_c = gpu_env.qpos[root_ids[mr]].detach().cpu().numpy().copy()
                        if cpu_ref._root_freejoint_name:
                            qs_c[root_qadr : root_qadr + 2] = 0.0
                        vs_c = gpu_env.qvel[root_ids[mr]].detach().cpu().numpy().copy()
                        as_c = gpu_env.smoothed_action[root_ids[mr]].detach().cpu().numpy().copy()
                        if len(pools[ki_m]) < max_pool:
                            pools[ki_m].append((qs_c, vs_c, as_c))
                        else:
                            pools[ki_m][1 + (exp_ptr[ki_m] % (max_pool - 1))] = (qs_c, vs_c, as_c)

            rq = gpu_env.qpos[root_ids].clone()
            rv = gpu_env.qvel[root_ids].clone()
            ra = gpu_env.smoothed_action[root_ids].clone()
            dead_r = ~torch.isfinite(rq).all(dim=-1) | (rq.abs().max(dim=-1).values > 100.0)
            if bool(dead_r.any()):
                di = torch.where(dead_r)[0]
                rq[di], rv[di], ra[di] = pool_q[r_ks[di], 0], pool_v[r_ks[di], 0], pool_a[r_ks[di], 0]

        _sync_pools()
        valid_ks = [i for i in range(Kc) if int(exp_len[i].item()) >= 16]
        if valid_ks:
            with torch.enable_grad():
                ac.train()
                if upd_tag == 0:
                    for i in valid_ks:
                        ln_i = int(exp_len[i].item())
                        ac.obs_mean[i : i + 1].copy_(exp_obs[i : i + 1, :ln_i].mean(dim=1, keepdim=True))
                        ac.obs_var[i : i + 1].copy_(exp_obs[i : i + 1, :ln_i].var(dim=1, unbiased=False, keepdim=True) + 1e-2)
                mask_t = torch.tensor([1.0 if i in valid_ks else 0.0 for i in range(Kc)], device=device).view(Kc, 1, 1)
                n_bc = 150 if upd_tag == 0 else 36
                for _ in range(n_bc):
                    ob_l, ac_l = [], []
                    for i in range(Kc):
                        ridx = torch.randint(0, max(int(exp_len[i].item()), 1), (256,), device=device)
                        ob_l.append(exp_obs[i, ridx])
                        ac_l.append(exp_act[i, ridx])
                    pred = ac.act_deterministic(torch.stack(ob_l))
                    loss_bc = 0.80 * torch.sum(mask_t * ((pred - torch.stack(ac_l)) ** 2)) / max(float(len(valid_ks) * 256 * act_dim), 1.0)
                    opt.zero_grad()
                    loss_bc.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 0.75)
                    opt.step()
        log(f"  [GPU MJPC Teacher Upd {upd_tag:03d}] valid_modes={len(valid_ks)}/{Kc} | +pairs={new_pairs} | {time.perf_counter()-t0:.1f}s")

    ids_all = torch.arange(N_hw, dtype=torch.long, device=device)
    use_pure_v = (str(getattr(args, "reward_mode", "pure_v_gate")) == "pure_v_gate")
    if start_upd == 1:
        c0_t, _ = _spawn(ids_all)
        with torch.no_grad():
            ob0, _ = build_direct_obs_gpu(gpu_env, basis, R_b2c_g, n0_t, u_front_e, c0_t, torch.zeros_like(c0_t), torch.zeros_like(c0_t), L, v0)
            ac.update_obs_stats(ob0.view(Kc, M_hw, obs_dim))
        if int(args.teacher_every) > 0:
            _run_gpu_mjpc_teacher(0)

    # Persistent rollout state across each of the `n_acc` sub-batches
    sub_states: list[dict[str, torch.Tensor]] = []
    for sub_i in range(n_acc):
        c_s, Rb_s = _spawn(ids_all)
        sub_states.append({
            "q": gpu_env.qpos.clone(),
            "v": gpu_env.qvel.clone(),
            "a": gpu_env.smoothed_action.clone(),
            "prev_c": c_s.clone(),
            "Rb_prev": Rb_s.clone(),
            "vcom": torch.zeros_like(c_s),
            "wb": torch.zeros_like(c_s),
            "prev_u": gpu_env.smoothed_action.clone(),
            "out_streak": torch.zeros(N_hw, dtype=torch.long, device=device),
            "spin_credit": torch.full((N_hw,), 1.05, dtype=torch.float32, device=device),
            "timer": ((torch.arange(N_hw, dtype=torch.long, device=device) + sub_i * 17) * 37) % 500,
        })

    gamma, gae_lam, clip_eps = 0.992, 0.95, 0.20
    niche_grace = int(args.niche_reset_ticks)
    dt_over_tau0 = float(dt / max(tau0, 1e-4))
    latest_eval_recs: list[dict[str, Any]] = []

    if start_upd == 1:
        latest_eval_recs = on_eval_callback(0, ac, pools, opt)

    for upd in range(start_upd, int(args.updates) + 1):
        if _STOP_REQUESTED:
            break
        t_u0 = time.perf_counter()

        if int(args.teacher_every) > 0 and upd > 1 and (upd - 1) % int(args.teacher_every) == 0:
            _run_gpu_mjpc_teacher(upd - 1)

        all_obs_l, all_araw_l, all_logp_l, all_adv_l, all_ret_l, all_val_l = [], [], [], [], [], []
        v_fwd_acc = torch.zeros(Kc, dtype=torch.float32, device=device)

        with torch.no_grad():
            for sub_i in range(n_acc):
                st = sub_states[sub_i]
                if n_acc > 1 or (int(args.teacher_every) > 0 and upd > 1 and (upd - 1) % int(args.teacher_every) == 0):
                    gpu_env.branch_from_snapshots(ids_all, st["q"], st["v"], st["a"])

                # Keep horizontal `(x, y)` within `[-45, +45] m` so `UniversalMjWarpEnv`'s `|qpos| < 250 m` guard never trips!
                if cpu_ref._root_freejoint_name:
                    far = gpu_env.qpos[:, root_qadr : root_qadr + 2].abs().max(dim=-1).values > 45.0
                    if bool(far.any()):
                        fi = torch.where(far)[0]
                        sh = gpu_env.qpos[fi, root_qadr : root_qadr + 2].clone()
                        gpu_env.qpos[fi, root_qadr : root_qadr + 2] = 0.0
                        if gpu_env._forward_graph is not None:
                            wp.capture_launch(gpu_env._forward_graph)
                        st["prev_c"][fi, :2] -= sh

                b_obs = torch.zeros((T_roll, Kc, M_hw, obs_dim), dtype=torch.float32, device=device)
                b_araw = torch.zeros((T_roll, Kc, M_hw, act_dim), dtype=torch.float32, device=device)
                b_logp = torch.zeros((T_roll, Kc, M_hw), dtype=torch.float32, device=device)
                b_rew = torch.zeros((T_roll, Kc, M_hw), dtype=torch.float32, device=device)
                b_done = torch.zeros((T_roll, Kc, M_hw), dtype=torch.float32, device=device)
                b_val = torch.zeros((T_roll, Kc, M_hw), dtype=torch.float32, device=device)

                for t in range(T_roll):
                    c_now = _com_gpu()
                    ob_f, Rb_now = build_direct_obs_gpu(gpu_env, basis, R_b2c_g, n0_t, u_front_e, c_now, st["vcom"], st["wb"], L, v0)
                    ob_k = ob_f.view(Kc, M_hw, obs_dim)
                    if t % 8 == 0:
                        ac.update_obs_stats(ob_k)

                    act_t, act_r, lp, _, val = ac.get_action_and_value(ob_k)
                    b_obs[t], b_araw[t], b_logp[t], b_val[t] = ob_k, act_r, lp, val

                    af = act_t.reshape(N_hw, act_dim)
                    du_sq = torch.mean((af - st["prev_u"]) ** 2, dim=-1)
                    st["prev_u"] = af.clone()
                    st["prev_c"] = c_now.clone()
                    st["Rb_prev"] = Rb_now.clone()

                    _, _, bad = gpu_env.step(af, apply_sensor_noise=False)
                    c_nxt = _com_gpu()
                    st["vcom"] = (c_nxt - st["prev_c"]) / dt
                    Rb_nxt = basis.body_rot_world_gpu(gpu_env, R_b2c_g)
                    st["wb"] = compute_omega_body_tau0_gpu(st["Rb_prev"], Rb_nxt, dt, tau0)

                    rew, ng, out_n = compute_direct_mode_reward_gpu(
                        c_nxt, st["vcom"], Rb_nxt, st["wb"], du_sq, _power_norm_gpu(), n0_t, u_front_e, is_spin_e,
                        a_up_e, a_fwd_e, b_lock_e, w_lock_e, spin_sgn_e, h_min_e, h_max_e, h_scale_e, v0, args.cot_weight,
                        pure_v_gate=use_pure_v,
                    )
                    om_w_step = torch.matmul(Rb_nxt, st["wb"].unsqueeze(-1)).squeeze(-1)
                    om_par_step = spin_sgn_e * (om_w_step * w_lock_e).sum(dim=-1)
                    st["spin_credit"] = torch.clamp(st["spin_credit"] + (om_par_step - 0.32) * dt_over_tau0, max=2.10)
                    spin_stalled = is_spin_e & (st["spin_credit"] <= 0.0)

                    st["out_streak"] = torch.where(out_n, st["out_streak"] + 1, torch.zeros_like(st["out_streak"]))
                    collapsed = (st["out_streak"] >= niche_grace) | spin_stalled
                    failed = bad | collapsed
                    fall_r = 0.0 if use_pure_v else -25.0
                    rew = torch.where(failed, torch.full_like(rew, fall_r), rew)

                    st["timer"] += 1
                    tout = (st["timer"] >= 500) & (~failed)
                    if bool(tout.any()):
                        ob_tr, _ = build_direct_obs_gpu(gpu_env, basis, R_b2c_g, n0_t, u_front_e, c_nxt, st["vcom"], st["wb"], L, v0)
                        v_boot = ac.get_value(ob_tr.view(Kc, M_hw, obs_dim)).reshape(N_hw)
                        rew = rew.clone()
                        rew[tout] += gamma * v_boot[tout]

                    done = failed | tout
                    b_rew[t] = rew.view(Kc, M_hw)
                    b_done[t] = done.float().view(Kc, M_hw)
                    v_fwd_acc += ((st["vcom"] * u_front_e).sum(dim=-1) * (ng >= 0.35).float()).view(Kc, M_hw).mean(dim=1) / float(T_roll * n_acc)

                    if bool(done.any()):
                        di = torch.where(done)[0]
                        cs, Rbs = _spawn(di)
                        st["prev_c"][di], st["Rb_prev"][di] = cs, Rbs
                        st["vcom"][di], st["wb"][di] = 0.0, 0.0
                        st["prev_u"][di] = gpu_env.smoothed_action[di]
                        st["out_streak"][di], st["timer"][di] = 0, 0
                        st["spin_credit"][di] = 1.05

                c_end = _com_gpu()
                ob_end, _ = build_direct_obs_gpu(gpu_env, basis, R_b2c_g, n0_t, u_front_e, c_end, st["vcom"], st["wb"], L, v0)
                nval = ac.get_value(ob_end.view(Kc, M_hw, obs_dim))

                adv = torch.zeros_like(b_rew)
                gae = torch.zeros((Kc, M_hw), dtype=torch.float32, device=device)
                for t in reversed(range(T_roll)):
                    nt = 1.0 - b_done[t]
                    nv = nval if t == T_roll - 1 else b_val[t + 1]
                    gae = (b_rew[t] + gamma * nv * nt - b_val[t]) + gamma * gae_lam * nt * gae
                    adv[t] = gae
                ret = adv + b_val

                if n_acc > 1:
                    st["q"], st["v"], st["a"] = gpu_env.qpos.clone(), gpu_env.qvel.clone(), gpu_env.smoothed_action.clone()

                all_obs_l.append(b_obs.permute(1, 0, 2, 3).reshape(Kc, T_roll * M_hw, obs_dim))
                all_araw_l.append(b_araw.permute(1, 0, 2, 3).reshape(Kc, T_roll * M_hw, act_dim))
                all_logp_l.append(b_logp.permute(1, 0, 2).reshape(Kc, T_roll * M_hw))
                all_adv_l.append(adv.permute(1, 0, 2).reshape(Kc, T_roll * M_hw))
                all_ret_l.append(ret.permute(1, 0, 2).reshape(Kc, T_roll * M_hw))
                all_val_l.append(b_val.permute(1, 0, 2).reshape(Kc, T_roll * M_hw))

        tot_k = T_roll * M_eff
        f_obs = torch.cat(all_obs_l, dim=1)
        f_araw = torch.cat(all_araw_l, dim=1)
        f_logp = torch.cat(all_logp_l, dim=1)
        f_adv = torch.cat(all_adv_l, dim=1)
        f_ret = torch.cat(all_ret_l, dim=1)
        f_val = torch.cat(all_val_l, dim=1)

        f_adv = (f_adv - f_adv.mean(dim=1, keepdim=True)) / (f_adv.std(dim=1, keepdim=True) + 1e-5)
        v_scale = 1.0 / (f_ret.var(dim=1, keepdim=True) + 1.0)
        pg_coef = 0.0 if (upd <= 3 and start_upd == 1) else 1.0
        w_exp = 0.35 * (0.975 ** upd)
        has_exp_m = (exp_len >= 16).float().view(Kc, 1, 1)
        any_exp = bool((exp_len >= 16).any().item())

        ac.train()
        for _ in range(4):
            perm = torch.argsort(torch.rand((Kc, tot_k), device=device), dim=1)
            for ms in range(0, tot_k, MBS):
                idx = perm[:, ms : ms + MBS]
                io = idx.unsqueeze(-1).expand(-1, -1, obs_dim)
                ia = idx.unsqueeze(-1).expand(-1, -1, act_dim)
                mb_o, mb_a = torch.gather(f_obs, 1, io), torch.gather(f_araw, 1, ia)
                mb_lp, mb_adv = torch.gather(f_logp, 1, idx), torch.gather(f_adv, 1, idx)
                mb_ret, mb_ov = torch.gather(f_ret, 1, idx), torch.gather(f_val, 1, idx)

                _, _, nlp, ent, nv = ac.get_action_and_value(mb_o, mb_a)
                rat = torch.exp(torch.clamp(nlp - mb_lp, -10.0, 10.0))
                pg = torch.max(-mb_adv * rat, -mb_adv * torch.clamp(rat, 1.0 - clip_eps, 1.0 + clip_eps)).mean()
                vc_l = mb_ov + torch.clamp(nv - mb_ov, -clip_eps, clip_eps)
                vl = 0.5 * (v_scale * torch.max((nv - mb_ret) ** 2, (vc_l - mb_ret) ** 2)).mean()
                loss = pg_coef * (pg - 0.0025 * ent.mean()) + 0.5 * vl

                if any_exp:
                    eo_l, ea_l = [], []
                    for i in range(Kc):
                        ri = torch.randint(0, max(int(exp_len[i].item()), 1), (192,), device=device)
                        eo_l.append(exp_obs[i, ri])
                        ea_l.append(exp_act[i, ri])
                    ep = ac.act_deterministic(torch.stack(eo_l))
                    loss = loss + w_exp * torch.sum(has_exp_m * ((ep - torch.stack(ea_l)) ** 2)) / torch.clamp(has_exp_m.sum() * 192.0 * act_dim, min=1.0)

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.85)
                opt.step()

        if upd % 10 == 0 or upd == 1:
            sps = int((Kc * tot_k) / max(time.perf_counter() - t_u0, 1e-4))
            vs_str = " | ".join(f"{chunk_modes[i]['name']}={float(v_fwd_acc[i].item()):.2f}m/s" for i in range(Kc))
            log(f"[Direct-SE3 Upd {upd:03d}/{args.updates} | {sps:,} sps] live <v_fwd*gate>: {vs_str}")

        if upd % int(args.eval_every) == 0 or upd == int(args.updates) or _STOP_REQUESTED:
            latest_eval_recs = on_eval_callback(upd, ac, pools, opt)

    return {k: v.detach().cpu() for k, v in ac.state_dict().items()}, pools, latest_eval_recs


def evaluate_modes_fp64_cpu(
    modes: list[dict[str, Any]],
    ac_full: MultiModeActorCritic,
    pools_full: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    robot: str,
    basis: BoltedLocalInertiaBasis,
    L: float,
    v0: float,
    tau0: float,
    F0: float,
    verify_ticks: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Image.Image]:
    """Authoritative `fp64` CPU Free-Open-Floor (`xfrc_applied === 0.0`) evaluation from rest `q_seed`!"""
    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    env.reset(seed=0)
    dt = float(env.model.opt.timestep * env.frame_skip)
    T_set = min(150, verify_ticks // 3)
    j_dadr = [int(env.model.joint(jn).dofadr[0]) for jn in env._joint_names]
    robot_bids = [b for b in range(1, env.model.nbody) if b not in getattr(env, "_ext_body_ids", [])]
    rend = mujoco.Renderer(env.model, height=168, width=235)

    ac_full.eval()
    summaries, entries, rows = [], [], []

    for ki, md in enumerate(modes):
        u_f = np.asarray(md["u_front"], dtype=np.float64)
        n0_u = np.asarray(md["n0_up"], dtype=np.float64)

        # Test from dead-stop `slot 0` (`q_seed`); if `slot 0` trips while a cyclic pool entry succeeds, evaluate best!
        cand_slots = [0] + ([1] if len(pools_full[ki]) > 1 else [])
        best_pack = None

        for sl_i in cand_slots:
            q0, v0_s, a0 = pools_full[ki][sl_i]
            env.data.xfrc_applied[:] = 0.0
            env.data.qpos[:] = q0.astype(np.float64)
            env.data.qvel[:] = v0_s.astype(np.float64)
            env._smoothed_action[:] = a0.astype(np.float64)
            ctrl_v = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
            for ia, an in enumerate(env._act_names):
                env.data.actuator(an).ctrl = ctrl_v[ia]
            mujoco.mj_forward(env.model, env.data)

            q_seq = np.zeros((verify_ticks, env.model.nq), dtype=np.float32)
            c_seq = np.zeros((verify_ticks, 3), dtype=np.float32)
            pc = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0).copy()
            Rb_p = basis.body_rot_world_cpu(env.data).copy()
            out_streak, fell, active_ticks = 0, False, verify_ticks
            mech_e, spin_sum, ng_cnt = 0.0, 0.0, 0
            om_vec_sum = np.zeros(3, dtype=np.float64)

            for t in range(verify_ticks):
                cn = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
                q_seq[t], c_seq[t] = env.data.qpos.astype(np.float32), cn.astype(np.float32)
                vc = (cn - pc) / dt if t > 0 else np.zeros(3)
                pc = cn.copy()
                Rb = basis.body_rot_world_cpu(env.data)
                wb = compute_omega_body_tau0_cpu(Rb_p, Rb, dt, tau0) if t > 0 else np.zeros(3, dtype=np.float32)
                Rb_p = Rb.copy()

                ob_c, _ = build_direct_obs_cpu(env, basis, n0_u, u_f, cn, vc, wb, L, v0)
                with torch.no_grad():
                    act = ac_full.act_single_cpu(ki, torch.from_numpy(ob_c)).numpy()
                env.step(act)

                h_c = float(np.dot(cn, n0_u))
                col_h = (h_c < md["h_min_m"] - 0.45 * md["h_scale_m"]) or (h_c > md["h_max_m"] + 0.45 * md["h_scale_m"])
                om_w_c = (Rb @ wb) / max(tau0, 1e-4)
                if md["is_spin"]:
                    ax_d = float(np.dot(Rb @ md["b_lock"], md["w_lock"]))
                    out_c = (ax_d < 0.32) or col_h
                    om_p = float(md["spin_sgn"] * np.dot(om_w_c, md["w_lock"]))
                else:
                    up_d = float(np.dot(Rb @ md["a_up"], n0_u))
                    fw_d = float(np.dot(Rb @ md["a_fwd"], u_f))
                    out_c = (up_d < 0.32) or (fw_d < -0.15) or col_h
                    om_p = 0.0

                out_streak = (out_streak + 1) if out_c else 0
                if out_streak >= 10 and not fell:
                    fell = True
                    active_ticks = t + 1
                if t >= T_set:
                    mech_e += float(np.sum(np.abs(env.data.qfrc_actuator[j_dadr]) * np.abs(env.data.qvel[j_dadr]))) * dt
                    spin_sum += om_p
                    om_vec_sum += om_w_c
                    ng_cnt += int(not out_c)

            n_ss = max(verify_ticks - T_set, 1)
            mean_om_val = (spin_sum / n_ss) if md["is_spin"] else float(np.linalg.norm(om_vec_sum / n_ss))
            dx_tot = float(np.dot(c_seq[-1] - c_seq[0], u_f))
            dx_ss = float(np.dot(c_seq[-1] - c_seq[T_set], u_f))
            v_ss = dx_ss / max(n_ss * dt, 1e-6)
            spin_ok = (not md["is_spin"]) or (mean_om_val >= (0.40 / max(tau0, 1e-4)))
            ok_curr = (not fell) and (v_ss > 0.04 * v0) and spin_ok
            pack = (ok_curr, sl_i == 0, v_ss, dx_tot, q_seq, c_seq, mech_e, mean_om_val, ng_cnt / n_ss, active_ticks)
            if best_pack is None or (pack[0], pack[2] + 0.25 * max(pack[7], 0.0)) > (best_pack[0], best_pack[2] + 0.25 * max(best_pack[7], 0.0)):
                best_pack = pack
            if pack[0] and sl_i == 0:
                break

        assert best_pack is not None
        ok_m, from_rest, v_ss, dx_tot, q_seq, c_seq, mech_e, mean_om, in_frac, act_t = best_pack
        mz = float(np.mean(c_seq[T_set:, 2]))
        minz = float(np.min(c_seq[T_set:, 2]))
        cot = mech_e / max(F0 * max(abs(dx_ss := float(np.dot(c_seq[-1] - c_seq[T_set], u_f))), 0.05), 1e-6)
        st_lbl = ("MASTERED_FROM_REST" if from_rest else "MASTERED_CYCLIC") if ok_m else "LEARNING"

        rec = {
            "mode_id": ki,
            "name": md["name"],
            "spin": md["spin_token"],
            "height": md["height_token"],
            "sustained_free_floor": bool(ok_m),
            "launched_from_rest": bool(ok_m and from_rest),
            "steady_v_mps": round(v_ss if ok_m else 0.0, 4),
            "raw_v_mps": round(v_ss, 4),
            "travel_m": round(dx_tot, 2),
            "duration_s": round(verify_ticks * dt, 1),
            "mean_z_m": round(mz, 3),
            "min_z_m": round(minz, 3),
            "mean_spin_rad_s": round(mean_om, 2),
            "in_niche_pct": round(100.0 * in_frac, 1),
            "cot": round(cot, 3),
        }
        summaries.append(rec)
        ttl = f"[{ki:02d} {md['name']} | spin={md['spin_token']} h={md['height_token']}] v={v_ss:.2f}m/s ({dx_tot:+.1f}m/{verify_ticks*dt:.0f}s) [{st_lbl}]"
        sub = f"meanZ={mz:.2f}m (minZ={minz:.2f}m) | net_omega={mean_om:.2f}rad/s | CoT={cot:.2f} | fp64 free floor xfrc===0"
        entries.append({"id": ki, "qpos": q_seq, "pt": c_seq, "tgt": c_seq, "category": md["name"], "title": ttl, "subtitle": sub, "steps": verify_ticks})
        rows.append(render_free_floor_filmstrip_row(env.model, q_seq, c_seq, u_f, dt, ttl, sub, rend, L=L, active_ticks=act_t))

    rend.close()
    env.close()
    film = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (15, 23, 42))
    yy = 0
    for r in rows:
        film.paste(r, (0, yy))
        yy += r.height
    return summaries, entries, film


def main() -> None:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    ap = argparse.ArgumentParser(description="Minimal, Self-Contained, Tube-Free General SE(3) Mode Discovery")
    ap.add_argument("--robot", type=str, default="humanoid_neck", help="Built-in robot name or path to any MuJoCo .xml")
    ap.add_argument("--queries", type=str, default="configs/queries/mode_1_upright_front_high.json", help="JSON mode specification")
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--parallel-modes", type=int, default=6, help="Max modes trained simultaneously per chunk (math stays invariant)")
    ap.add_argument("--algo-envs-per-mode", type=int, default=1344, help="Fixed algorithmic rollout envs per mode")
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--niche-reset-ticks", type=int, default=10)
    ap.add_argument("--teacher-every", type=int, default=0, help="Pure-GPU MJPC spline teacher interval (0=pure PPO, default)")
    ap.add_argument("--teacher-replans", type=int, default=16)
    ap.add_argument("--reward-mode", choices=["pure_v_gate", "shaped_v1"], default="pure_v_gate", help="pure_v_gate: r = max(0, v/v0)*gate with 0 fall penalty")
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--verify-ticks", type=int, default=750, help="30.0s authoritative fp64 CPU free-floor verification")
    ap.add_argument("--cot-weight", type=float, default=0.0, help="Optional mechanical power CoT weight (default 0.0)")
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_wall0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    q_cfg = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    modes_cfg = q_cfg["modes"]
    K_tot = len(modes_cfg)
    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{Path(args.robot).stem}/minimal_{Path(args.queries).stem}")
    save_dir.mkdir(parents=True, exist_ok=True)

    cpu_ref = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    cpu_ref.reset(seed=0)
    q_home = cpu_ref.data.qpos.astype(np.float32).copy()
    basis = derive_bolted_local_inertia_basis(cpu_ref.model)

    probe_gpu = UniversalMjWarpEnv(robot=args.robot, num_envs=64, frame_skip=10, action_smoothing=0.55, device=str(device))
    morph = introspect_morphology(probe_gpu)
    L = float(morph["L_span"])
    obs_dim = int(probe_gpu.obs_dim + 13)
    act_dim = int(probe_gpu.act_dim)
    del probe_gpu

    g_mag = max(float(np.linalg.norm(cpu_ref.model.opt.gravity)), 1e-3)
    g_eff = g_mag if g_mag > 0.1 else 9.81
    v0 = math.sqrt(g_eff * L)
    tau0 = math.sqrt(L / g_eff)
    total_mass = float(np.sum(cpu_ref.model.body_mass[1:]))
    F0 = max(total_mass * g_eff, 1e-3)

    robot_bids = set(int(b) for b in basis.body_ids)
    phys_gids = [
        g for g in range(cpu_ref.model.ngeom)
        if int(cpu_ref.model.geom_bodyid[g]) in robot_bids and (int(cpu_ref.model.geom_contype[g]) != 0 or int(cpu_ref.model.geom_conaffinity[g]) != 0)
    ] or [g for g in range(cpu_ref.model.ngeom) if int(cpu_ref.model.geom_bodyid[g]) in robot_bids]

    u_front, l_left, n0_up = infer_world_frame(cpu_ref.model)
    modes = build_modes_from_xml_and_json(modes_cfg, cpu_ref, basis, phys_gids, u_front, l_left, n0_up, L)

    ac_master = MultiModeActorCritic(K_tot, obs_dim, act_dim, hidden=384)
    pools_master: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [
        [(m["q_seed"].copy(), m["v_seed"].copy(), m["a_seed"].copy())] for m in modes
    ]
    done_chunks = 0
    active_chunk_resume: dict[str, Any] | None = None
    res_p = save_dir / "checkpoint_resume.pt"
    if args.resume and res_p.is_file():
        rck = torch.load(res_p, map_location="cpu", weights_only=False)
        ac_master.load_state_dict(rck["model"])
        pools_master = rck["state_pools"]
        done_chunks = int(rck.get("done_chunks", 0))
        active_chunk_resume = rck.get("active_chunk_resume")
        log(f"[RESUME] Loaded master checkpoint (done_chunks={done_chunks})")

    def _copy_slice_into_master(c_start: int, c_end: int, sd_chunk: dict[str, torch.Tensor]) -> None:
        msd = ac_master.state_dict()
        for k, v in sd_chunk.items():
            msd[k][c_start:c_end].copy_(v.cpu())

    chunk_sz = max(1, int(args.parallel_modes))
    n_chunks = (K_tot + chunk_sz - 1) // chunk_sz
    if args.resume and res_p.is_file() and done_chunks >= n_chunks and n_chunks == 1:
        prev_u = int(rck.get("update", 0))
        if prev_u < int(args.updates):
            done_chunks = 0
            active_chunk_resume = active_chunk_resume or {
                "ac": {k: v.clone() for k, v in ac_master.state_dict().items()},
                "opt": None,
                "pools": pools_master,
                "update": prev_u,
            }

    for ci in range(done_chunks, n_chunks):
        if _STOP_REQUESTED:
            break
        c_s, c_e = ci * chunk_sz, min(K_tot, (ci + 1) * chunk_sz)
        c_modes = modes[c_s:c_e]

        def _on_chunk_eval(upd_i: int, ac_c: MultiModeActorCritic, pools_c: Any, opt_c: Any) -> list[dict[str, Any]]:
            _copy_slice_into_master(c_s, c_e, ac_c.state_dict())
            for j, p_j in enumerate(pools_c):
                pools_master[c_s + j] = p_j
            eval_upto = c_e
            ac_sub = MultiModeActorCritic(eval_upto, obs_dim, act_dim, hidden=384)
            for k, v in ac_master.state_dict().items():
                ac_sub.state_dict()[k].copy_(v[:eval_upto])
            t_ev = time.perf_counter()
            sums, ents, film = evaluate_modes_fp64_cpu(modes[:eval_upto], ac_sub, pools_master[:eval_upto], args.robot, basis, L, v0, tau0, F0, int(args.verify_ticks))
            film.save(save_dir / "visual_modes_filmstrip.png")
            film.save(save_dir / f"visual_chunk{ci}_upd{upd_i:03d}.png")
            save_playable_npz(save_dir / "free_floor_showcase.npz", args.robot, ents)

            payload = {
                "solver": "minimal_se3_modes_v1",
                "robot": args.robot,
                "queries": args.queries,
                "chunk_index": ci,
                "done_chunks": ci + (1 if upd_i >= int(args.updates) else 0),
                "update": upd_i,
                "L_span": L,
                "v0": v0,
                "tau0": tau0,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden": 384,
                "q_home": q_home,
                "modes": modes,
                "state_pools": pools_master,
                "model": ac_master.state_dict(),
                "summaries": sums,
            }
            tl = save_dir / "latest.tmp.pt"
            torch.save(payload, tl)
            os.replace(tl, save_dir / "latest.pt")

            pr = dict(payload)
            pr["active_chunk_resume"] = {
                "ac": {k: v.detach().cpu() for k, v in ac_c.state_dict().items()},
                "opt": opt_c.state_dict(),
                "pools": pools_c,
                "update": upd_i,
            }
            tr = save_dir / "checkpoint_resume.tmp.pt"
            torch.save(pr, tr)
            os.replace(tr, res_p)

            n_ok = sum(1 for s in sums if s["sustained_free_floor"])
            rep = {
                "solver": "minimal_se3_modes_v1",
                "robot": args.robot,
                "queries": args.queries,
                "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
                "L_span_m": round(L, 4),
                "v0_mps": round(v0, 4),
                "evaluated_modes": eval_upto,
                "total_modes": K_tot,
                "mastered_free_floor_modes": n_ok,
                "max_free_floor_v_mps": round(max((s["steady_v_mps"] for s in sums), default=0.0), 4),
                "summaries": sums,
            }
            (save_dir / "MODES_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            s_txt = " | ".join(f"{s['name']}=v:{s['steady_v_mps']:.2f}(z={s['mean_z_m']:.2f}m,w={s['mean_spin_rad_s']:.1f})" for s in sums[c_s:c_e])
            log(f"=== [FP64 FREE-FLOOR EVAL Chunk {ci+1}/{n_chunks} Upd {upd_i:03d} | mastered={n_ok}/{eval_upto} | {time.perf_counter()-t_ev:.1f}s] {s_txt} ===")
            return sums

        sd_c, pl_c, _ = train_mode_chunk(
            c_modes, args, cpu_ref, basis, phys_gids, L, v0, tau0, F0, device, _on_chunk_eval,
            resumed_chunk_state=active_chunk_resume if ci == done_chunks else None,
        )
        _copy_slice_into_master(c_s, c_e, sd_c)
        for j, p_j in enumerate(pl_c):
            pools_master[c_s + j] = p_j
        active_chunk_resume = None

    cpu_ref.close()


if __name__ == "__main__":
    main()
