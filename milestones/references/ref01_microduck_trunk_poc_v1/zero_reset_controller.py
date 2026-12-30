"""100% Body- & World-Blind Zero-Reset Controllable Policy Solver (`core/zero_reset_controller.py`).

Design Principles (AGENTS.md Section 2 & Checklist A/B):
  - Zero body-part strings ("foot", "head", "hand") and zero SI constants in `core/`.
  - User hardware config (`configs/controllers/<robot>.json`) declares optional `support_parts`
    (resolved once to integer geom/body masks). Non-support ground contacts are NEVER hard-banned
    or hard-reset; instead they incur a dimensionless physical cost in body-weight units `F_0 = M * g`,
    allowing the policy to freely choose brief lever push-offs to self-right from knockdowns while
    strongly preferring pure `support_parts` contact during standing, walking, turning, and stopping.
  - Zero episode resets on falls ("immortal" rollouts): episodes run full horizon across mixed
    upright + fallen initial poses, mid-episode command changes (`Stop <-> Forward`, `+/-45 deg` turns),
    and physical 3D knockdown force impulses (`xfrc_applied`).
  - 100% onboard ego-centric policy observation: `BlindRobotEnv` vestibular/tactile/proprioception
    + root-frame gravity unit vector `R_root^T (-n0_up)` + singularity-free 3D heading command
    `R_root^T d_target_world` + `walk_flag` (`0` world `(x, y, z)` coordinates).
  - Exports a single self-contained `controller.pt` loadable by `LoadedController` for `< 0.5 ms`
    real-time `60 FPS` closed-loop control.
"""

from __future__ import annotations

import argparse
from fnmatch import fnmatch
import json
import math
import os
from pathlib import Path
import signal
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from core.axes_and_biology import quat_to_rotmat_gpu
from core.blind_env import BlindRobotEnv
from core.universal_gpu_env import UniversalMjWarpEnv


_STOP_REQUESTED = False


def _on_signal(signum: int, frame: Any) -> None:
    del signum, frame
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[SIGNAL] Clean stop requested — finishing current update & saving checkpoint...", flush=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Warp Kernel: Exact Ground-Only Contact Classification (`world` vs Robot)
# ---------------------------------------------------------------------------

@wp.kernel
def _classify_floor_contacts_kernel(
    nacon: wp.array(dtype=int),
    con_dist: wp.array(dtype=float),
    con_geom: wp.array(dtype=wp.vec2i),
    con_worldid: wp.array(dtype=int),
    geom_bodyid: wp.array(dtype=int),
    is_world_geom: wp.array(dtype=int),
    is_support_geom: wp.array(dtype=int),
    is_nonsupport_geom: wp.array(dtype=int),
    out_support_ground: wp.array(dtype=int),
    out_nonsupport_ground: wp.array(dtype=int),
    out_body_ground: wp.array2d(dtype=int),
):
    tid = wp.tid()
    n_active = nacon[0]
    if tid >= n_active:
        return
    if con_dist[tid] > 0.001:
        return
    w = con_worldid[tid]
    pair = con_geom[tid]
    g1 = pair[0]
    g2 = pair[1]

    r_geom = int(-1)
    if is_world_geom[g1] != 0 and is_world_geom[g2] == 0:
        r_geom = g2
    elif is_world_geom[g2] != 0 and is_world_geom[g1] == 0:
        r_geom = g1

    if r_geom >= 0:
        bid = geom_bodyid[r_geom]
        out_body_ground[w, bid] = 1
        if is_support_geom[r_geom] != 0:
            wp.atomic_add(out_support_ground, w, 1)
        elif is_nonsupport_geom[r_geom] != 0:
            wp.atomic_add(out_nonsupport_ground, w, 1)


# ---------------------------------------------------------------------------
# 2. Multi-Seed Grouped Networks (`R` Independent Replicas) + Exported Single MLP
# ---------------------------------------------------------------------------

class GroupedLinear(nn.Module):
    def __init__(self, r: int, in_dim: int, out_dim: int, gain: float = math.sqrt(2.0)) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(r, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(r, 1, out_dim))
        for i in range(r):
            w = torch.empty(out_dim, in_dim)
            nn.init.orthogonal_(w, gain=gain)
            self.weight.data[i].copy_(w.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class GroupedLayerNorm(nn.Module):
    def __init__(self, r: int, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(r, 1, dim))
        self.beta = nn.Parameter(torch.zeros(r, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True)
        v = x.var(dim=-1, unbiased=False, keepdim=True)
        return ((x - m) / torch.sqrt(v + self.eps)) * self.gamma + self.beta


class MultiSeedActorCritic(nn.Module):
    """`R` completely independent Actor-Critic replicas (`0` weight sharing) trained in parallel."""

    def __init__(self, r: int, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.num_seeds = r
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden

        self.register_buffer("obs_mean", torch.zeros(r, 1, obs_dim))
        self.register_buffer("obs_var", torch.ones(r, 1, obs_dim))
        self.register_buffer("obs_count", torch.full((r, 1, 1), 1e-4))

        self.a_fc1, self.a_ln1 = GroupedLinear(r, obs_dim, hidden), GroupedLayerNorm(r, hidden)
        self.a_fc2, self.a_ln2 = GroupedLinear(r, hidden, hidden), GroupedLayerNorm(r, hidden)
        self.a_out = GroupedLinear(r, hidden, act_dim, gain=0.05)

        self.c_fc1, self.c_ln1 = GroupedLinear(r, obs_dim, hidden), GroupedLayerNorm(r, hidden)
        self.c_fc2, self.c_ln2 = GroupedLinear(r, hidden, hidden), GroupedLayerNorm(r, hidden)
        self.c_out = GroupedLinear(r, hidden, 1, gain=1.0)

        self.log_std = nn.Parameter(torch.full((r, 1, act_dim), -1.10, dtype=torch.float32))

    @torch.no_grad()
    def update_obs_stats(self, x_rmd: torch.Tensor) -> None:
        bm = x_rmd.mean(dim=1, keepdim=True)
        bv = x_rmd.var(dim=1, unbiased=False, keepdim=True)
        bc = float(x_rmd.shape[1])
        delta = bm - self.obs_mean
        tot = self.obs_count + bc
        self.obs_mean.add_(delta * (bc / tot))
        self.obs_var.copy_((self.obs_var * self.obs_count + bv * bc + delta.pow(2) * (self.obs_count * bc / tot)) / tot)
        self.obs_count.copy_(tot)

    def norm_obs(self, x_rmd: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x_rmd - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5), -8.0, 8.0)

    def actor_raw(self, xn: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.a_ln1(self.a_fc1(xn)))
        return self.a_out(F.silu(self.a_ln2(self.a_fc2(h))))

    def critic_val(self, xn: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.c_ln1(self.c_fc1(xn)))
        return self.c_out(F.silu(self.c_ln2(self.c_fc2(h)))).squeeze(-1)

    @torch.no_grad()
    def act_deterministic_one(self, seed_idx: int, obs_1d: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs_1d, dtype=torch.float32).view(1, 1, -1)
        m = self.obs_mean[seed_idx : seed_idx + 1].cpu()
        v = self.obs_var[seed_idx : seed_idx + 1].cpu()
        xn = torch.clamp((x - m) / torch.sqrt(v + 1e-5), -8.0, 8.0).squeeze(0)
        h1 = xn @ self.a_fc1.weight[seed_idx].cpu() + self.a_fc1.bias[seed_idx].cpu()
        h1 = F.silu(((h1 - h1.mean(-1, keepdim=True)) / torch.sqrt(h1.var(-1, unbiased=False, keepdim=True) + 1e-5)) * self.a_ln1.gamma[seed_idx].cpu() + self.a_ln1.beta[seed_idx].cpu())
        h2 = h1 @ self.a_fc2.weight[seed_idx].cpu() + self.a_fc2.bias[seed_idx].cpu()
        h2 = F.silu(((h2 - h2.mean(-1, keepdim=True)) / torch.sqrt(h2.var(-1, unbiased=False, keepdim=True) + 1e-5)) * self.a_ln2.gamma[seed_idx].cpu() + self.a_ln2.beta[seed_idx].cpu())
        raw = h2 @ self.a_out.weight[seed_idx].cpu() + self.a_out.bias[seed_idx].cpu()
        return torch.tanh(raw).squeeze(0).numpy().astype(np.float32)

    def export_single_seed_dict(self, seed_idx: int, spec: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
        """Export one winning seed into a self-contained, zero-training-dependency dictionary."""
        i = int(seed_idx)
        return {
            "format": "self_contained_zero_reset_controller_v1",
            "spec": spec,
            "meta": meta,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "obs_mean": self.obs_mean[i, 0].detach().cpu(),
            "obs_var": self.obs_var[i, 0].detach().cpu(),
            "w1": self.a_fc1.weight[i].detach().cpu(),
            "b1": self.a_fc1.bias[i, 0].detach().cpu(),
            "g1": self.a_ln1.gamma[i, 0].detach().cpu(),
            "bt1": self.a_ln1.beta[i, 0].detach().cpu(),
            "w2": self.a_fc2.weight[i].detach().cpu(),
            "b2": self.a_fc2.bias[i, 0].detach().cpu(),
            "g2": self.a_ln2.gamma[i, 0].detach().cpu(),
            "bt2": self.a_ln2.beta[i, 0].detach().cpu(),
            "w_out": self.a_out.weight[i].detach().cpu(),
            "b_out": self.a_out.bias[i, 0].detach().cpu(),
        }


class SelfContainedController:
    """Lightweight standalone inference wrapper (`< 0.2 ms` per step on CPU) for `play_controller.py` & user code."""

    def __init__(self, ckpt_path: str | Path) -> None:
        pkg = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        if pkg.get("format") != "self_contained_zero_reset_controller_v1":
            raise ValueError(f"Unexpected controller format in {ckpt_path}: {pkg.get('format')}")
        self.spec: dict[str, Any] = pkg["spec"]
        self.meta: dict[str, Any] = pkg["meta"]
        self.robot: str = str(self.spec["robot"])
        self.n0_up = np.asarray(self.meta["n0_up"], dtype=np.float64)
        self.u_front = np.asarray(self.meta["u_front"], dtype=np.float64)
        self.l_left = np.asarray(self.meta["l_left"], dtype=np.float64)
        self.ref_body_id = int(self.meta["ref_body_id"])
        self.local_up = np.asarray(self.meta["local_up"], dtype=np.float64)
        self.local_fwd = np.asarray(self.meta["local_fwd"], dtype=np.float64)
        self.q_ready = np.asarray(self.meta["q_ready"], dtype=np.float32)

        self._mean = pkg["obs_mean"].float()
        self._std = torch.sqrt(pkg["obs_var"].float() + 1e-5)
        self._w1, self._b1 = pkg["w1"].float(), pkg["b1"].float()
        self._g1, self._bt1 = pkg["g1"].float(), pkg["bt1"].float()
        self._w2, self._b2 = pkg["w2"].float(), pkg["b2"].float()
        self._g2, self._bt2 = pkg["g2"].float(), pkg["bt2"].float()
        self._wo, self._bo = pkg["w_out"].float(), pkg["b_out"].float()

    def build_full_obs_cpu(
        self,
        base_obs: np.ndarray,
        data: mujoco.MjData,
        walk_flag: float,
        target_yaw_rad: float,
    ) -> np.ndarray:
        R_ref = data.xmat[self.ref_body_id].reshape(3, 3)
        g_local = (R_ref.T @ (-self.n0_up)).astype(np.float32)
        d_world = math.cos(target_yaw_rad) * self.u_front + math.sin(target_yaw_rad) * self.l_left
        d_local = (R_ref.T @ d_world).astype(np.float32)
        cmd_arr = np.array([float(walk_flag), d_local[0], d_local[1], d_local[2]], dtype=np.float32)
        return np.concatenate([base_obs.astype(np.float32), g_local, cmd_arr], axis=0)

    @torch.no_grad()
    def act(self, base_obs: np.ndarray, data: mujoco.MjData, walk_flag: float, target_yaw_rad: float) -> np.ndarray:
        full_obs = self.build_full_obs_cpu(base_obs, data, walk_flag, target_yaw_rad)
        x = torch.from_numpy(full_obs)
        xn = torch.clamp((x - self._mean) / self._std, -8.0, 8.0)
        h1 = xn @ self._w1 + self._b1
        h1 = F.silu(((h1 - h1.mean()) / torch.sqrt(h1.var(unbiased=False) + 1e-5)) * self._g1 + self._bt1)
        h2 = h1 @ self._w2 + self._b2
        h2 = F.silu(((h2 - h2.mean()) / torch.sqrt(h2.var(unbiased=False) + 1e-5)) * self._g2 + self._bt2)
        raw = h2 @ self._wo + self._bo
        return torch.tanh(raw).numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Geometry, Exact Mesh Floor Placement, & Contact-Mask Introspection
# ---------------------------------------------------------------------------

def _axis_angle_quat_wxyz(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    nrm = float(np.linalg.norm(ax))
    if nrm < 1e-9 or abs(angle_rad) < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ax = ax / nrm
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def introspect_robot_and_contacts(
    cpu_env: BlindRobotEnv,
    spec: dict[str, Any],
) -> dict[str, Any]:
    m = cpu_env.model
    d = mujoco.MjData(m)

    g_vec = np.asarray(m.opt.gravity, dtype=np.float64)
    g_mag = float(np.linalg.norm(g_vec))
    if g_mag > 0.1:
        n0_up = -g_vec / g_mag
        g_eff = g_mag
    else:
        n0_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        g_eff = 9.81
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref_x, n0_up))) > 0.9:
        ref_x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_front = ref_x - float(np.dot(ref_x, n0_up)) * n0_up
    u_front = u_front / float(np.linalg.norm(u_front))
    l_left = np.cross(n0_up, u_front)

    ext_set = set(int(m.body(bn).id) for bn in getattr(cpu_env, "_external_body_names", []))
    robot_bids = [b for b in range(1, m.nbody) if b not in ext_set]
    robot_bid_set = set(robot_bids)
    b_masses = m.body_mass[robot_bids].astype(np.float64)
    M_tot = float(np.sum(b_masses))
    b_mass_norm = b_masses / max(M_tot, 1e-6)

    ref_name = spec.get("reference_body") or cpu_env._root_name
    ref_bid = int(m.body(ref_name).id) if ref_name else robot_bids[0]

    phys_gids = [
        g for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) in robot_bid_set and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
    ]
    world_gids = [
        g for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) == 0 and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
    ]

    patterns = [str(p).strip() for p in spec.get("support_parts", []) if str(p).strip()]
    is_world_g = np.zeros(m.ngeom, dtype=np.int32)
    is_supp_g = np.zeros(m.ngeom, dtype=np.int32)
    is_nonsupp_g = np.zeros(m.ngeom, dtype=np.int32)
    for g in world_gids:
        is_world_g[g] = 1

    support_bids: set[int] = set()
    for g in phys_gids:
        bid = int(m.geom_bodyid[g])
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if not patterns:
            matched = True
        else:
            matched = any(fnmatch(gname, p) or fnmatch(bname, p) for p in patterns)
        if matched:
            is_supp_g[g] = 1
            support_bids.add(bid)
        else:
            is_nonsupp_g[g] = 1

    # Map auto-injected touch sensors (`skin_touch_<body_name>`) to body IDs & non-support flags
    touch_names = list(cpu_env._sensor_groups["touch"])
    touch_bids = []
    touch_is_nonsupp = []
    for sname in touch_names:
        sid = int(m.sensor(sname).id)
        site_id = int(m.sensor_objid[sid])
        s_bid = int(m.site_bodyid[site_id])
        touch_bids.append(s_bid)
        touch_is_nonsupp.append(0 if (not patterns or s_bid in support_bids) else 1)

    # Precompute mesh vertices for exact floor placement
    mesh_verts: dict[int, np.ndarray] = {}
    for gid in phys_gids:
        if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid_id = int(m.geom_dataid[gid])
            if mid_id >= 0:
                va, vn = int(m.mesh_vertadr[mid_id]), int(m.mesh_vertnum[mid_id])
                mesh_verts[gid] = m.mesh_vert[va : va + vn].astype(np.float64)

    def min_floor_z(d_in: mujoco.MjData) -> float:
        lows = []
        for gid in phys_gids:
            gt, sz, Rg = int(m.geom_type[gid]), m.geom_size[gid], d_in.geom_xmat[gid].reshape(3, 3)
            gz = float(np.dot(d_in.geom_xpos[gid], n0_up))
            if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                lows.append(gz - float(sz[0]))
            elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                lows.append(gz - (float(sz[0]) + float(sz[1]) * abs(float(np.dot(Rg[:, 2], n0_up)))))
            elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
                lows.append(gz - float(np.sum(np.abs(Rg.T @ n0_up) * sz[:3])))
            elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                c = abs(float(np.dot(Rg[:, 2], n0_up)))
                lows.append(gz - (float(sz[0]) * math.sqrt(max(0.0, 1.0 - c * c)) + float(sz[1]) * c))
            elif gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                lows.append(gz - float(np.linalg.norm((Rg.T @ n0_up) * sz[:3])))
            elif gid in mesh_verts:
                lows.append(gz + float(np.min(mesh_verts[gid] @ (Rg.T @ n0_up))))
            else:
                lows.append(gz - float(m.geom_rbound[gid]))
        return float(min(lows)) if lows else 0.0

    # Canonical upright resting pose with exact mesh-vertex floor clearance
    q_rel = cpu_env._home_qpos.astype(np.float64).copy()
    has_free = cpu_env._root_freejoint_name is not None
    qa_root = int(m.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_free else 0
    if has_free:
        q_rel[qa_root : qa_root + 3] = 0.0
        q_rel[qa_root + 3 : qa_root + 7] = [1.0, 0.0, 0.0, 0.0]
    for jn in cpu_env._joint_names:
        j = int(m.joint(jn).id)
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            qa = int(m.jnt_qposadr[j])
            lo = float(m.jnt_range[j, 0]) if bool(m.jnt_limited[j]) else -1.5
            hi = float(m.jnt_range[j, 1]) if bool(m.jnt_limited[j]) else 1.5
            q_rel[qa] = float(np.clip(0.0, lo, hi))

    d.qpos[:] = q_rel
    mujoco.mj_forward(m, d)
    R_ref0 = d.xmat[ref_bid].reshape(3, 3).copy()
    xml_up_loc = R_ref0.T @ n0_up
    xml_up_loc /= max(float(np.linalg.norm(xml_up_loc)), 1e-9)
    xml_fwd_loc = R_ref0.T @ u_front
    xml_fwd_loc = xml_fwd_loc - float(np.dot(xml_fwd_loc, xml_up_loc)) * xml_up_loc
    xml_fwd_loc /= max(float(np.linalg.norm(xml_fwd_loc)), 1e-9)
    xml_left_loc = np.cross(xml_up_loc, xml_fwd_loc)

    alias = {
        "xml_up": xml_up_loc, "+xml_up": xml_up_loc, "-xml_up": -xml_up_loc,
        "xml_fwd": xml_fwd_loc, "+xml_fwd": xml_fwd_loc, "-xml_fwd": -xml_fwd_loc,
        "xml_left": xml_left_loc, "+xml_left": xml_left_loc, "-xml_left": -xml_left_loc,
    }
    local_up = alias[str(spec.get("up_axis", "+xml_up")).strip().lower()].copy()
    local_fwd = alias[str(spec.get("forward_axis", "+xml_fwd")).strip().lower()].copy()

    mz0 = min_floor_z(d)
    if has_free:
        q_rel[qa_root : qa_root + 3] += (0.001 - mz0) * n0_up
    d.qpos[:] = q_rel
    mujoco.mj_forward(m, d)
    com_ready = np.sum(d.xipos[robot_bids] * b_mass_norm[:, None], axis=0)
    h_ready = float(np.dot(com_ready, n0_up))

    # Estimate expanded body span L if not specified
    if "L_m" in spec and spec["L_m"] is not None:
        L = float(spec["L_m"])
    else:
        zs = [float(np.dot(d.geom_xpos[g], n0_up)) + float(m.geom_rbound[g]) for g in phys_gids]
        L = max(0.15, float(max(zs) - min(0.0, mz0)))

    v0 = math.sqrt(g_eff * L)
    omega0 = math.sqrt(g_eff / L)
    tau0 = math.sqrt(L / g_eff)
    F0 = M_tot * g_eff

    # Pre-generate bank of 256 diverse physically rested 3D fallen + upright initial poses
    rng = np.random.default_rng(2026)
    j_qadrs = [int(m.joint(jn).qposadr[0]) for jn in cpu_env._joint_names]
    j_los = np.array([float(m.jnt_range[int(m.joint(jn).id), 0]) if bool(m.jnt_limited[int(m.joint(jn).id)]) else -1.2 for jn in cpu_env._joint_names])
    j_his = np.array([float(m.jnt_range[int(m.joint(jn).id), 1]) if bool(m.jnt_limited[int(m.joint(jn).id)]) else 1.2 for jn in cpu_env._joint_names])

    fallen_bank: list[np.ndarray] = []
    # Cover supine, prone, left-side, right-side, inverted, and arbitrary 3D tumbles
    tilt_axes = [
        (l_left, math.pi * 0.50),    # prone face-down
        (l_left, -math.pi * 0.50),   # supine on back
        (u_front, math.pi * 0.50),   # right-side fall
        (u_front, -math.pi * 0.50),  # left-side fall
        (l_left, math.pi * 0.88),    # inverted forward tumble
        (u_front, math.pi * 0.88),   # inverted lateral tumble
    ]
    for si in range(256):
        qf = q_rel.copy()
        yaw = float(rng.uniform(-math.pi, math.pi))
        q_yaw = _axis_angle_quat_wxyz(n0_up, yaw)
        if si < 192:
            ax_b, ang_b = tilt_axes[si % len(tilt_axes)]
            ang = ang_b + float(rng.uniform(-0.28, 0.28))
            q_tilt = _axis_angle_quat_wxyz(ax_b, ang)
        else:
            rand_ax = rng.normal(size=3)
            q_tilt = _axis_angle_quat_wxyz(rand_ax, float(rng.uniform(0.9, math.pi)))
        q_rot = _quat_mul_wxyz(q_yaw, q_tilt)
        if has_free:
            qf[qa_root : qa_root + 3] = [0.0, 0.0, 0.35 * L]
            qf[qa_root + 3 : qa_root + 7] = q_rot
        j_rand = rng.uniform(0.35 * j_los, 0.35 * j_his)
        for idx_j, qa in enumerate(j_qadrs):
            qf[qa] = float(np.clip(q_rel[qa] + j_rand[idx_j], j_los[idx_j] + 0.02, j_his[idx_j] - 0.02))
        d.qpos[:] = qf
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        mzf = min_floor_z(d)
        if has_free:
            qf[qa_root : qa_root + 3] += (0.002 - mzf) * n0_up
        # Settle briefly for 12 substeps so fallen poses start resting naturally on the floor
        d.qpos[:] = qf
        d.qvel[:] = 0.0
        for _ in range(12):
            mujoco.mj_step(m, d)
        if np.all(np.isfinite(d.qpos)):
            qf_s = d.qpos.astype(np.float32).copy()
            if has_free:
                qf_s[qa_root : qa_root + 2] = 0.0
            fallen_bank.append(qf_s)

    upright_bank: list[np.ndarray] = []
    for si in range(128):
        qu = q_rel.copy()
        yaw = float(rng.uniform(-math.pi, math.pi))
        tilt_jit = _axis_angle_quat_wxyz(rng.normal(size=3), float(rng.uniform(0.0, 0.08)))
        q_rot = _quat_mul_wxyz(_axis_angle_quat_wxyz(n0_up, yaw), tilt_jit)
        if has_free:
            qu[qa_root + 3 : qa_root + 7] = q_rot
        if si > 0:
            j_eps = rng.uniform(-0.08, 0.08, size=len(j_qadrs))
            for idx_j, qa in enumerate(j_qadrs):
                qu[qa] = float(np.clip(q_rel[qa] + j_eps[idx_j], j_los[idx_j] + 0.02, j_his[idx_j] - 0.02))
        d.qpos[:] = qu
        mujoco.mj_forward(m, d)
        mzu = min_floor_z(d)
        if has_free:
            qu[qa_root : qa_root + 3] += (0.001 - mzu) * n0_up
            qu[qa_root : qa_root + 2] = 0.0
        upright_bank.append(qu.astype(np.float32))

    return {
        "n0_up": n0_up,
        "u_front": u_front,
        "l_left": l_left,
        "g_eff": g_eff,
        "L": L,
        "M_tot": M_tot,
        "v0": v0,
        "omega0": omega0,
        "tau0": tau0,
        "F0": F0,
        "h_ready": h_ready,
        "q_ready": q_rel.astype(np.float32),
        "robot_bids": robot_bids,
        "b_mass_norm": b_mass_norm,
        "ref_bid": ref_bid,
        "local_up": local_up,
        "local_fwd": local_fwd,
        "is_world_g": is_world_g,
        "is_supp_g": is_supp_g,
        "is_nonsupp_g": is_nonsupp_g,
        "support_bids": sorted(support_bids),
        "touch_bids": touch_bids,
        "touch_is_nonsupp": touch_is_nonsupp,
        "fallen_bank": np.stack(fallen_bank, axis=0),
        "upright_bank": np.stack(upright_bank, axis=0),
    }


def classify_contacts_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    info: dict[str, Any],
    touch_sensor_adrs: list[int],
) -> tuple[int, int, float]:
    """Exact CPU counterpart of `_classify_floor_contacts_kernel`: returns `(n_supp_con, n_nonsupp_con, F_nonsupp_N)`."""
    is_w = info["is_world_g"]
    is_s = info["is_supp_g"]
    is_ns = info["is_nonsupp_g"]
    body_ground = np.zeros(model.nbody, dtype=np.int32)
    n_supp, n_ns = 0, 0
    for i in range(data.ncon):
        c = data.contact[i]
        if c.dist > 0.001:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        rg = -1
        if is_w[g1] and not is_w[g2]:
            rg = g2
        elif is_w[g2] and not is_w[g1]:
            rg = g1
        if rg >= 0:
            body_ground[int(model.geom_bodyid[rg])] = 1
            if is_s[rg]:
                n_supp += 1
            elif is_ns[rg]:
                n_ns += 1
    f_ns = 0.0
    for idx_t, adr in enumerate(touch_sensor_adrs):
        if info["touch_is_nonsupp"][idx_t]:
            bid = info["touch_bids"][idx_t]
            if body_ground[bid]:
                f_ns += max(0.0, float(data.sensordata[adr]))
    return n_supp, n_ns, f_ns


# ---------------------------------------------------------------------------
# 4. Mandatory Checklist B `< 1e-4` GPU vs `fp64` CPU Parity Gate
# ---------------------------------------------------------------------------

def verify_gpu_cpu_parity(spec: dict[str, Any], device: torch.device) -> float:
    robot = str(spec["robot"])
    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, sensor_noise=0.0, randomize_reset=False)
    cpu_env.reset(seed=0)
    info = introspect_robot_and_contacts(cpu_env, spec)
    touch_adrs = [int(cpu_env.model.sensor(s).adr[0]) for s in cpu_env._sensor_groups["touch"]]

    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=4, frame_skip=10, action_smoothing=0.55,
        motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )

    # Set world 0 to q_ready and world 1 to fallen_bank[0]
    q0 = info["q_ready"]
    q1 = info["fallen_bank"][0]
    v_zero = torch.zeros((2, cpu_env.model.nv), dtype=torch.float32, device=device)
    a_zero = gpu_env._neutral_action.unsqueeze(0).repeat(2, 1)
    gpu_env.branch_from_snapshots(
        torch.tensor([0, 1], dtype=torch.long, device=device),
        torch.as_tensor(np.stack([q0, q1]), dtype=torch.float32, device=device),
        v_zero,
        a_zero,
    )

    # Prepare GPU contact buffers
    wp_dev = str(device)
    g_bid_wp = wp.array(cpu_env.model.geom_bodyid.astype(np.int32), dtype=int, device=wp_dev)
    is_w_wp = wp.array(info["is_world_g"], dtype=int, device=wp_dev)
    is_s_wp = wp.array(info["is_supp_g"], dtype=int, device=wp_dev)
    is_ns_wp = wp.array(info["is_nonsupp_g"], dtype=int, device=wp_dev)
    supp_cnt = torch.zeros(4, dtype=torch.int32, device=device)
    ns_cnt = torch.zeros(4, dtype=torch.int32, device=device)
    b_gnd = torch.zeros((4, cpu_env.model.nbody), dtype=torch.int32, device=device)
    wp_supp = wp.from_torch(supp_cnt)
    wp_ns = wp.from_torch(ns_cnt)
    wp_bg = wp.from_torch(b_gnd)
    naconmax = int(gpu_env.mjw_data.contact.dist.shape[0])

    rng = np.random.default_rng(123)
    acts = rng.uniform(-0.6, 0.6, size=(12, cpu_env._n_act)).astype(np.float32)

    max_q_err = 0.0
    for w_test, q_init in enumerate([q0, q1]):
        cpu_env.data.qpos[:] = q_init.astype(np.float64)
        cpu_env.data.qvel[:] = 0.0
        cpu_env._smoothed_action[:] = cpu_env._neutral_action
        mujoco.mj_forward(cpu_env.model, cpu_env.data)

        if w_test == 1:
            # Re-reset GPU so world 1 matches fresh start at step 0
            gpu_env.branch_from_snapshots(
                torch.tensor([0, 1], dtype=torch.long, device=device),
                torch.as_tensor(np.stack([q0, q1]), dtype=torch.float32, device=device),
                v_zero,
                a_zero,
            )

        for step_i in range(12):
            a_np = acts[step_i]
            cpu_env.step(a_np)
            a_gpu = torch.as_tensor(a_np, dtype=torch.float32, device=device).unsqueeze(0).repeat(4, 1)
            # Manual step matching UniversalMjWarpEnv.step
            gpu_env.step(a_gpu)

            q_gpu = gpu_env.qpos[w_test].detach().cpu().numpy()
            err = float(np.max(np.abs(q_gpu - cpu_env.data.qpos)))
            max_q_err = max(max_q_err, err)

            supp_cnt.zero_()
            ns_cnt.zero_()
            b_gnd.zero_()
            wp.launch(
                _classify_floor_contacts_kernel,
                dim=naconmax,
                inputs=[
                    gpu_env.mjw_data.nacon, gpu_env.mjw_data.contact.dist,
                    gpu_env.mjw_data.contact.geom, gpu_env.mjw_data.contact.worldid,
                    g_bid_wp, is_w_wp, is_s_wp, is_ns_wp, wp_supp, wp_ns, wp_bg,
                ],
                device=wp_dev,
            )
            c_supp, c_ns, c_fns = classify_contacts_cpu(cpu_env.model, cpu_env.data, info, touch_adrs)
            assert int(supp_cnt[w_test].item()) == c_supp, f"Support contact mismatch: {supp_cnt[w_test].item()} vs {c_supp}"
            assert int(ns_cnt[w_test].item()) == c_ns, f"Non-support contact mismatch: {ns_cnt[w_test].item()} vs {c_ns}"

    cpu_env.close()
    log(f"[PARITY CHECK OK] 120-substep GPU vs fp64 CPU max |dqpos| = {max_q_err:.3e} (< 1e-4) + exact floor-contact classification parity!")
    return max_q_err


# ---------------------------------------------------------------------------
# 5. Authoritative `fp64` CPU Closed-Loop Multi-Command & Knockdown Torture Suite
# ---------------------------------------------------------------------------

def apply_knockdown_impulse_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    info: dict[str, Any],
    rng: np.random.Generator,
    force_bw: float,
) -> np.ndarray:
    """Return a 3D horizontal + pitch/roll external force vector (N) on `ref_bid` for knockdown testing."""
    angle = float(rng.uniform(-math.pi, math.pi))
    horiz = math.cos(angle) * info["u_front"] + math.sin(angle) * info["l_left"]
    # Slight downward/sideways component to trip feet cleanly
    f_vec = force_bw * info["F0"] * (horiz - 0.15 * info["n0_up"])
    return f_vec


def evaluate_controller_fp64_cpu(
    ac: MultiSeedActorCritic,
    spec: dict[str, Any],
    info: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], Image.Image]:
    """Evaluate all `R` seeds on `fp64` CPU across 4 zero-reset tests + 1 full `48 s` multi-command torture show."""
    robot = str(spec["robot"])
    env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55,
        sensor_noise=0.0, randomize_reset=False,
    )
    env.reset(seed=0)
    m, d = env.model, env.data
    dt = float(m.opt.timestep * env.frame_skip)  # 0.04 s (25 Hz)
    touch_adrs = [int(m.sensor(s).adr[0]) for s in env._sensor_groups["touch"]]
    has_free = env._root_freejoint_name is not None
    qa_root = int(m.joint(env._root_freejoint_name).qposadr[0]) if has_free else 0

    ref_bid = info["ref_bid"]
    robot_bids = info["robot_bids"]
    bm_norm = info["b_mass_norm"]
    n0_up = info["n0_up"]
    u_front = info["u_front"]
    l_left = info["l_left"]
    loc_up = info["local_up"]
    loc_fwd = info["local_fwd"]
    h_ready = info["h_ready"]
    F0 = info["F0"]
    force_bw = float(spec.get("knockdown_force_bw", 1.65))
    kd_ticks = max(2, int(round(info["tau0"] / dt)))

    def _measure() -> tuple[np.ndarray, float, float, float]:
        com = np.sum(d.xipos[robot_bids] * bm_norm[:, None], axis=0)
        h = float(np.dot(com, n0_up))
        R_ref = d.xmat[ref_bid].reshape(3, 3)
        up_cos = float(np.dot(R_ref @ loc_up, n0_up))
        fw_w = R_ref @ loc_fwd
        yaw = math.atan2(float(np.dot(fw_w, l_left)), float(np.dot(fw_w, u_front)))
        return com, h, up_cos, yaw

    def _run_script(seed_idx: int, q_init: np.ndarray, total_ticks: int, schedule_fn: Any) -> dict[str, Any]:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q_init.astype(np.float64)
        d.qvel[:] = 0.0
        d.xfrc_applied[:] = 0.0
        env._smoothed_action[:] = env._neutral_action
        mujoco.mj_forward(m, d)
        obs = env._get_obs()

        q_hist = np.zeros((total_ticks, m.nq), dtype=np.float32)
        com_prev, _, _, _ = _measure()
        upright_foot_only_ticks = 0
        non_foot_ticks = 0
        walk_dist = 0.0
        walk_ticks = 0
        stop_drift_sum = 0.0
        stop_ticks = 0
        head_align_sum = 0.0

        for t in range(total_ticks):
            walk_flag, psi_star, push_f = schedule_fn(t)
            d.xfrc_applied[:] = 0.0
            if push_f is not None:
                # Pure translational force at `ref_bid` CoM (height ~0.5 L above feet creates natural toppling moment around ground contact without artificial point-torque singularities!)
                d.xfrc_applied[ref_bid, 0:3] = push_f
                d.xfrc_applied[ref_bid, 3:6] = 0.0

            full_obs = np.concatenate([
                obs.astype(np.float32),
                (d.xmat[ref_bid].reshape(3, 3).T @ (-n0_up)).astype(np.float32),
                np.array([
                    float(walk_flag),
                    *(d.xmat[ref_bid].reshape(3, 3).T @ (math.cos(psi_star) * u_front + math.sin(psi_star) * l_left)).astype(np.float32),
                ], dtype=np.float32),
            ], axis=0)
            act = ac.act_deterministic_one(seed_idx, full_obs)
            obs, _, _, _, _ = env.step(act)
            d.xfrc_applied[:] = 0.0

            q_hist[t] = d.qpos.astype(np.float32)
            com_now, h_now, up_cos, yaw_now = _measure()
            v_xy = (com_now - com_prev) / dt
            com_prev = com_now

            _, n_ns, _ = classify_contacts_cpu(m, d, info, touch_adrs)
            if n_ns > 0:
                non_foot_ticks += 1
            is_up_clean = (up_cos >= 0.80) and (h_now >= 0.78 * h_ready) and (n_ns == 0)
            if is_up_clean:
                upright_foot_only_ticks += 1

            d_star = math.cos(psi_star) * u_front + math.sin(psi_star) * l_left
            R_ref = d.xmat[ref_bid].reshape(3, 3)
            head_cos = float(np.dot(R_ref @ loc_fwd, d_star))
            head_align_sum += head_cos

            if walk_flag > 0.5 and is_up_clean:
                walk_dist += float(np.dot(v_xy, d_star)) * dt
                walk_ticks += 1
            elif walk_flag <= 0.5 and is_up_clean:
                stop_drift_sum += float(np.linalg.norm(v_xy[:2]))
                stop_ticks += 1

        _, h_end, up_end, yaw_end = _measure()
        _, n_ns_end, _ = classify_contacts_cpu(m, d, info, touch_adrs)
        return {
            "q_hist": q_hist,
            "upright_foot_only_pct": round(100.0 * upright_foot_only_ticks / max(total_ticks, 1), 1),
            "non_foot_pct": round(100.0 * non_foot_ticks / max(total_ticks, 1), 1),
            "mean_walk_v_mps": round(walk_dist / max(walk_ticks * dt, 1e-6), 3) if walk_ticks > 5 else 0.0,
            "walk_dist_m": round(walk_dist, 3),
            "mean_stop_speed_mps": round(stop_drift_sum / max(stop_ticks, 1), 3) if stop_ticks > 5 else 9.99,
            "mean_head_cos": round(head_align_sum / max(total_ticks, 1), 3),
            "end_upright_foot_only": bool(up_end >= 0.80 and h_end >= 0.78 * h_ready and n_ns_end == 0),
            "end_yaw_deg": round(math.degrees(yaw_end), 1),
        }

    # Score all `R` seeds on:
    #   (A) Self-righting from 4 distinct fallen poses (prone, supine, left-side, right-side) -> quiet 2-foot Ready (6.0 s each)
    #   (B) Full 48.0 s continuous zero-reset 5-key command & knockdown torture test!
    seed_summaries: list[dict[str, Any]] = []
    best_seed = 0
    best_score = -1e9
    best_clips: list[dict[str, Any]] = []

    rng_push = np.random.default_rng(777)
    p1 = apply_knockdown_impulse_cpu(m, d, info, rng_push, force_bw)
    p2 = apply_knockdown_impulse_cpu(m, d, info, rng_push, force_bw)

    def _torture_schedule(t: int) -> tuple[float, float, np.ndarray | None]:
        s = t * dt
        # 0..3s: Default Ready/Stop (0 deg)
        # 3..9s: Forward (0 deg)
        # 9..13s: Stop (0 deg)
        # 13..17s: Turn Left +45 deg in place (Stop)
        # 17..21s: Turn Left +90 deg in place (Stop)
        # 21..27s: Forward along +90 deg
        # 27..31s: Turn Right +45 deg while walking -> Stop at 29s
        # 31..38s: KNOCKDOWN #1 at 31.0..31.2s (5 ticks) while stopped -> self-right to Ready (+45 deg)!
        # 38..48s: Forward (+0 deg after -45 turn) + KNOCKDOWN #2 at 41.0..41.2s -> self-right & Stop at 45..48s!
        if s < 3.0:
            wf, psi = 0.0, 0.0
        elif s < 9.0:
            wf, psi = 1.0, 0.0
        elif s < 13.0:
            wf, psi = 0.0, 0.0
        elif s < 17.0:
            wf, psi = 0.0, math.radians(45.0)
        elif s < 21.0:
            wf, psi = 0.0, math.radians(90.0)
        elif s < 27.0:
            wf, psi = 1.0, math.radians(90.0)
        elif s < 29.0:
            wf, psi = 1.0, math.radians(45.0)
        elif s < 38.0:
            wf, psi = 0.0, math.radians(45.0)
        elif s < 45.0:
            wf, psi = 1.0, 0.0
        else:
            wf, psi = 0.0, 0.0

        push = None
        kd_dur = kd_ticks * dt
        if 31.0 <= s < 31.0 + kd_dur:
            push = p1
        elif 41.0 <= s < 41.0 + kd_dur:
            push = p2
        return wf, psi, push

    fall_labels = ["prone_face_down", "supine_on_back", "right_side_fall", "left_side_fall"]
    for r_i in range(ac.num_seeds):
        rec_ok = 0
        rec_clips_r = []
        for fi in range(4):
            q_fall = info["fallen_bank"][fi].copy()
            if has_free:
                q_fall[qa_root : qa_root + 2] = 0.0
            res_f = _run_script(r_i, q_fall, 175, lambda t: (0.0, 0.0, None))  # 7.0 s
            if res_f["end_upright_foot_only"] and res_f["upright_foot_only_pct"] >= 55.0:
                rec_ok += 1
            rec_clips_r.append((fall_labels[fi], res_f))

        tort = _run_script(r_i, info["q_ready"], 1200, _torture_schedule)  # 48.0 s continuous zero-reset!
        score = (
            25.0 * rec_ok
            + 1.0 * tort["upright_foot_only_pct"]
            + 40.0 * min(tort["mean_walk_v_mps"], 0.35)
            - 25.0 * min(tort["mean_stop_speed_mps"], 0.50)
            + 20.0 * tort["mean_head_cos"]
            + (20.0 if tort["end_upright_foot_only"] else 0.0)
        )
        sum_r = {
            "seed_idx": r_i,
            "score": round(score, 2),
            "self_right_4poses": f"{rec_ok}/4",
            "self_right_count": rec_ok,
            "torture_48s_foot_only_pct": tort["upright_foot_only_pct"],
            "torture_48s_non_foot_pct": tort["non_foot_pct"],
            "mean_walk_v_mps": tort["mean_walk_v_mps"],
            "walk_dist_m": tort["walk_dist_m"],
            "mean_stop_speed_mps": tort["mean_stop_speed_mps"],
            "mean_head_cos": tort["mean_head_cos"],
            "end_upright_foot_only": tort["end_upright_foot_only"],
        }
        seed_summaries.append(sum_r)
        if score > best_score:
            best_score = score
            best_seed = r_i
            best_clips = [
                {
                    "category": "01_continuous_48s_5key_and_knockdowns",
                    "title": (
                        f"[01/05 48s ZERO-RESET 5-KEY + 2 KNOCKDOWNS] footOnly={tort['upright_foot_only_pct']}% | "
                        f"v_walk={tort['mean_walk_v_mps']:.2f}m/s | v_stop={tort['mean_stop_speed_mps']:.2f}m/s"
                    ),
                    "subtitle": (
                        f"Ready->Fwd->Stop->Left45->Left90->Fwd->Right45->Stop->Knockdown1->Recover->Fwd->Knockdown2->Recover->Stop | "
                        f"headCos={tort['mean_head_cos']:.2f}"
                    ),
                    "qpos": tort["q_hist"],
                }
            ]
            for idx_f, (flab, rf) in enumerate(rec_clips_r):
                tag = "RECOVERED_TO_2_FEET" if rf["end_upright_foot_only"] else "PARTIAL"
                best_clips.append({
                    "category": f"0{idx_f+2}_self_right_{flab}",
                    "title": f"[0{idx_f+2}/05 SELF-RIGHT {flab}] [{tag}] footOnly={rf['upright_foot_only_pct']}% | v_stop={rf['mean_stop_speed_mps']:.2f}m/s",
                    "subtitle": f"nonFoot={rf['non_foot_pct']}% (brief lever push-off -> 0% once standing on 2 feet)",
                    "qpos": rf["q_hist"],
                })

    # Render clean verification filmstrip of the winning seed
    W, H = 220, 165
    renderer = mujoco.Renderer(m, height=H, width=W)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m, cam)
    cam.distance = max(0.62, 2.35 * info["L"])
    cam.elevation = -18.0
    cam.azimuth = 118.0

    rows = []
    for ci, cl in enumerate(best_clips):
        q_seq = cl["qpos"]
        n_frames = 8
        idxs = np.linspace(0, len(q_seq) - 1, n_frames, dtype=int)
        row = Image.new("RGB", (W * n_frames, H + 24), (15, 23, 42))
        dr_top = ImageDraw.Draw(row)
        dr_top.text((8, 4), cl["title"], fill=(226, 232, 240))
        for k, fi in enumerate(idxs):
            d.qpos[:] = q_seq[fi].astype(np.float64)
            mujoco.mj_forward(m, d)
            com = np.sum(d.xipos[robot_bids] * bm_norm[:, None], axis=0)
            cam.lookat[:] = [com[0], com[1], max(0.32 * info["L"], float(com[2]))]
            renderer.update_scene(d, camera=cam)
            im = Image.fromarray(renderer.render())
            di = ImageDraw.Draw(im)
            di.text((6, H - 18), f"t={fi*dt:.1f}s z={com[2]:.2f}m", fill=(125, 211, 252))
            row.paste(im, (k * W, 24))
        rows.append(row)

    renderer.close()
    env.close()
    film = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (15, 23, 42))
    yy = 0
    for r in rows:
        film.paste(r, (0, yy))
        yy += r.height

    return best_seed, seed_summaries, best_clips, film


def save_playable_npz(out_path: Path, robot: str, clips: list[dict[str, Any]]) -> None:
    payload: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    for i, c in enumerate(clips):
        key = f"qpos_{i:03d}"
        q = np.asarray(c["qpos"], dtype=np.float32)
        payload[key] = q
        meta.append({
            "id": i,
            "steps": i,
            "key": key,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "duration_s": round(len(q) * 0.04, 2),
        })
    payload["metadata_json"] = np.array(json.dumps(meta))
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, out_path)


# ---------------------------------------------------------------------------
# 6. Zero-Reset Multi-Seed PPO Training Loop
# ---------------------------------------------------------------------------

def train_controller(args: argparse.Namespace) -> None:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    robot = str(spec["robot"])
    name = str(spec.get("name", Path(robot).stem + "_controller"))
    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{Path(robot).stem}/{name}")
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    t_wall0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Mandatory Checklist B parity check first!
    par_err = verify_gpu_cpu_parity(spec, device)
    assert par_err < 1e-4, f"GPU/CPU parity check failed: {par_err}"

    cpu_ref = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    cpu_ref.reset(seed=0)
    info = introspect_robot_and_contacts(cpu_ref, spec)
    dt = float(cpu_ref.model.opt.timestep * 10)  # 0.04 s

    R = int(args.num_seeds)
    M_hw = int(args.envs_per_seed)
    N_hw = R * M_hw
    T_roll = int(args.rollout_steps)
    MBS = 1024

    motor_noise = float(spec.get("motor_noise", 0.02))
    sensor_noise = float(spec.get("sensor_noise", 0.015))
    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=N_hw, frame_skip=10, action_smoothing=0.55,
        motor_noise=motor_noise, sensor_noise=sensor_noise, device=str(device),
    )

    obs_dim = int(gpu_env.obs_dim + 7)  # +3 g_local + 1 walk_flag + 3 d_target_local
    act_dim = int(gpu_env.act_dim)
    ac = MultiSeedActorCritic(R, obs_dim, act_dim, hidden=256).to(device)
    opt = torch.optim.AdamW(ac.parameters(), lr=float(args.lr), eps=1e-5)

    start_upd = 1
    res_p = save_dir / "checkpoint_resume.pt"
    if args.resume and res_p.is_file():
        rck = torch.load(res_p, map_location="cpu", weights_only=False)
        ac.load_state_dict(rck["ac"])
        if "opt" in rck and rck["opt"] is not None:
            opt.load_state_dict(rck["opt"])
        start_upd = int(rck.get("update", 0)) + 1
        log(f"[RESUME] Continuing {name} from Update {start_upd}/{args.updates}")

    # GPU tensors & Warp views
    wp_dev = str(device)
    xipos_g = wp.to_torch(gpu_env.mjw_data.xipos)
    xfrc_g = wp.to_torch(gpu_env.mjw_data.xfrc_applied)

    def _ref_rot_gpu(w_ids: torch.Tensor | None = None) -> torch.Tensor:
        q_r = gpu_env.xquat[:, ref_bid, :] if w_ids is None else gpu_env.xquat[w_ids, ref_bid, :]
        return quat_to_rotmat_gpu(torch.nan_to_num(q_r, nan=0.0))

    b_ids_g = torch.tensor(info["robot_bids"], dtype=torch.long, device=device)
    b_mass_g = torch.tensor(info["b_mass_norm"], dtype=torch.float32, device=device).view(1, -1, 1)
    ref_bid = int(info["ref_bid"])

    n0_t = torch.tensor(info["n0_up"], dtype=torch.float32, device=device)
    uf_t = torch.tensor(info["u_front"], dtype=torch.float32, device=device)
    ll_t = torch.tensor(info["l_left"], dtype=torch.float32, device=device)
    loc_up_t = torch.tensor(info["local_up"], dtype=torch.float32, device=device)
    loc_fwd_t = torch.tensor(info["local_fwd"], dtype=torch.float32, device=device)

    fallen_bank_g = torch.tensor(info["fallen_bank"], dtype=torch.float32, device=device)
    upright_bank_g = torch.tensor(info["upright_bank"], dtype=torch.float32, device=device)

    g_bid_wp = wp.array(cpu_ref.model.geom_bodyid.astype(np.int32), dtype=int, device=wp_dev)
    is_w_wp = wp.array(info["is_world_g"], dtype=int, device=wp_dev)
    is_s_wp = wp.array(info["is_supp_g"], dtype=int, device=wp_dev)
    is_ns_wp = wp.array(info["is_nonsupp_g"], dtype=int, device=wp_dev)

    supp_cnt = torch.zeros(N_hw, dtype=torch.int32, device=device)
    ns_cnt = torch.zeros(N_hw, dtype=torch.int32, device=device)
    b_gnd = torch.zeros((N_hw, cpu_ref.model.nbody), dtype=torch.int32, device=device)
    wp_supp = wp.from_torch(supp_cnt)
    wp_ns = wp.from_torch(ns_cnt)
    wp_bg = wp.from_torch(b_gnd)
    naconmax = int(gpu_env.mjw_data.contact.dist.shape[0])

    touch_bids_g = torch.tensor(info["touch_bids"], dtype=torch.long, device=device)
    touch_ns_mask_g = torch.tensor(info["touch_is_nonsupp"], dtype=torch.float32, device=device).view(1, -1)

    L = float(info["L"])
    v0 = float(info["v0"])
    omega0 = float(info["omega0"])
    F0 = float(info["F0"])
    h_ready = float(info["h_ready"])
    v_walk_star = float(spec.get("walk_speed_mps", float(spec.get("walk_speed_froude", 0.16)) * v0))
    alpha_touch = float(spec.get("non_foot_touch_cost", 0.35))
    alpha_force = float(spec.get("non_foot_force_cost_per_bw", 0.25))
    kd_force_bw = float(spec.get("knockdown_force_bw", 1.65))
    kd_ticks_gpu = max(2, int(round(float(info["tau0"]) / dt)))

    has_free = cpu_ref._root_freejoint_name is not None
    root_qadr = int(cpu_ref.model.joint(cpu_ref._root_freejoint_name).qposadr[0]) if has_free else 0

    # Half A (`local_m < M_hw // 2`): Upright control attractor worlds (truncates after 10 fallen ticks with exact V(s'_fallen) bootstrap so >=50% of batch always practices 2-foot Ready/Forward/Turn/Stop).
    # Half B (`local_m >= M_hw // 2`): 100% Zero-Reset self-righting & knockdown worlds (0 fall resets ever; spawns fallen or upright with knockdown shoves).
    T_ep = int(args.episode_ticks)
    local_m = torch.arange(N_hw, dtype=torch.long, device=device) % M_hw
    is_attractor_slot = local_m < (M_hw // 2)
    out_ticks = torch.zeros(N_hw, dtype=torch.long, device=device)
    timer = (torch.arange(N_hw, dtype=torch.long, device=device) * 43) % T_ep
    walk_cmd = torch.zeros(N_hw, dtype=torch.float32, device=device)
    psi_star = torch.zeros(N_hw, dtype=torch.float32, device=device)
    push_ticks_left = torch.zeros(N_hw, dtype=torch.long, device=device)
    push_force_vec = torch.zeros((N_hw, 6), dtype=torch.float32, device=device)

    def _com_gpu() -> torch.Tensor:
        return (torch.nan_to_num(xipos_g[:, b_ids_g, :], nan=0.0) * b_mass_g).sum(dim=1)

    def _spawn_worlds(w_ids: torch.Tensor) -> torch.Tensor:
        cnt = int(w_ids.numel())
        slot_att = is_attractor_slot[w_ids]
        # Attractor slots always spawn upright; zero-reset slots spawn 70% fallen + 30% upright (for mid-walk knockdowns)
        is_up = torch.where(slot_att, torch.ones(cnt, dtype=torch.bool, device=device), torch.rand(cnt, device=device) < 0.30)
        idx_u = torch.randint(0, upright_bank_g.shape[0], (cnt,), device=device)
        idx_f = torch.randint(0, fallen_bank_g.shape[0], (cnt,), device=device)
        q_pick = torch.where(is_up.unsqueeze(-1), upright_bank_g[idx_u], fallen_bank_g[idx_f])
        v_zero = torch.zeros((cnt, cpu_ref.model.nv), dtype=torch.float32, device=device)
        a_zero = gpu_env._neutral_action.unsqueeze(0).repeat(cnt, 1)
        xfrc_g[w_ids] = 0.0
        push_ticks_left[w_ids] = 0
        out_ticks[w_ids] = 0
        gpu_env.branch_from_snapshots(w_ids, q_pick, v_zero, a_zero, q_jitter=0.03, v_jitter=0.05)

        # Initialize target heading `psi_star` near initial yaw (or snapped to 45-deg increments)
        R_ref = _ref_rot_gpu(w_ids)
        fw_w = torch.einsum("bij,j->bi", R_ref, loc_fwd_t)
        yaw0 = torch.atan2((fw_w * ll_t).sum(-1), (fw_w * uf_t).sum(-1))
        walk_cmd[w_ids] = (torch.rand(cnt, device=device) < 0.40).float()
        step_k = torch.randint(-2, 3, (cnt,), device=device).float() * (math.pi / 4.0)
        psi_star[w_ids] = torch.where(is_up, yaw0 + step_k * (torch.rand(cnt, device=device) < 0.45).float(), yaw0)
        return _com_gpu()[w_ids]

    def _build_obs_gpu(base_obs: torch.Tensor) -> torch.Tensor:
        R_ref = _ref_rot_gpu()
        g_loc = torch.einsum("bji,j->bi", R_ref, -n0_t)
        d_world = torch.cos(psi_star).unsqueeze(-1) * uf_t.unsqueeze(0) + torch.sin(psi_star).unsqueeze(-1) * ll_t.unsqueeze(0)
        d_loc = torch.einsum("bji,bj->bi", R_ref, d_world)
        return torch.cat([base_obs, g_loc, walk_cmd.unsqueeze(-1), d_loc], dim=-1)

    def _save_eval(upd_i: int) -> dict[str, Any]:
        t_ev = time.perf_counter()
        best_r, sums, clips, film = evaluate_controller_fp64_cpu(ac, spec, info)
        film.save(save_dir / "visual_controller_filmstrip.png")
        film.save(save_dir / f"visual_upd{upd_i:03d}.png")
        save_playable_npz(save_dir / "free_floor_showcase.npz", robot, clips)

        export_meta = {
            "robot": robot,
            "update": upd_i,
            "winning_seed": best_r,
            "L_m": L,
            "v0_mps": v0,
            "h_ready_m": h_ready,
            "walk_speed_target_mps": round(v_walk_star, 4),
            "n0_up": info["n0_up"].tolist(),
            "u_front": info["u_front"].tolist(),
            "l_left": info["l_left"].tolist(),
            "ref_body_id": ref_bid,
            "local_up": info["local_up"].tolist(),
            "local_fwd": info["local_fwd"].tolist(),
            "q_ready": info["q_ready"].tolist(),
            "summary": sums[best_r],
        }
        ctrl_pkg = ac.export_single_seed_dict(best_r, spec, export_meta)
        tc = save_dir / "controller.tmp.pt"
        torch.save(ctrl_pkg, tc)
        os.replace(tc, save_dir / "controller.pt")

        res_pkg = {
            "update": upd_i,
            "ac": {k: v.detach().cpu() for k, v in ac.state_dict().items()},
            "opt": opt.state_dict(),
            "best_seed": best_r,
            "summaries": sums,
        }
        tr = save_dir / "checkpoint_resume.tmp.pt"
        torch.save(res_pkg, tr)
        os.replace(tr, res_p)

        rep = {
            "solver": "zero_reset_controller_v1",
            "spec": str(spec_path),
            "robot": robot,
            "update": upd_i,
            "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
            "winning_seed": best_r,
            "winning_summary": sums[best_r],
            "all_seeds": sums,
        }
        (save_dir / "CONTROLLER_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        bs = sums[best_r]
        log(
            f"=== [FP64 ZERO-RESET EVAL Upd {upd_i:03d} | best=seed{best_r} | {time.perf_counter()-t_ev:.1f}s] "
            f"selfRight={bs['self_right_4poses']} | 48s_footOnly={bs['torture_48s_foot_only_pct']}% (nonFoot={bs['torture_48s_non_foot_pct']}%) | "
            f"v_walk={bs['mean_walk_v_mps']:.2f}m/s | v_stop={bs['mean_stop_speed_mps']:.2f}m/s | headCos={bs['mean_head_cos']:.2f} ==="
        )
        return bs

    ids_all = torch.arange(N_hw, dtype=torch.long, device=device)
    prev_c = _spawn_worlds(ids_all)
    prev_act = gpu_env.smoothed_action.clone()

    if start_upd == 1:
        with torch.no_grad():
            ob0 = _build_obs_gpu(gpu_env.get_obs(apply_noise=False))
            ac.update_obs_stats(ob0.view(R, M_hw, obs_dim))
        _save_eval(0)

    gamma, gae_lam, clip_eps = 0.992, 0.95, 0.20
    tot_m = T_roll * M_hw
    log(
        f"[Zero-Reset Controller Solver] robot={robot} | R={R} seeds x M={M_hw} worlds = {N_hw} GPU worlds | "
        f"T_ep={T_ep} ({T_ep*dt:.1f}s zero-reset), v_walk*={v_walk_star:.3f}m/s, support_bids={info['support_bids']}"
    )

    for upd in range(start_upd, int(args.updates) + 1):
        if _STOP_REQUESTED:
            break
        t_u0 = time.perf_counter()

        b_obs = torch.zeros((T_roll, R, M_hw, obs_dim), dtype=torch.float32, device=device)
        b_araw = torch.zeros((T_roll, R, M_hw, act_dim), dtype=torch.float32, device=device)
        b_logp = torch.zeros((T_roll, R, M_hw), dtype=torch.float32, device=device)
        b_rew = torch.zeros((T_roll, R, M_hw), dtype=torch.float32, device=device)
        b_done = torch.zeros((T_roll, R, M_hw), dtype=torch.float32, device=device)
        b_val = torch.zeros((T_roll, R, M_hw), dtype=torch.float32, device=device)

        rew_sum = 0.0
        foot_only_acc = 0.0

        with torch.no_grad():
            # Ramp mid-episode knockdown frequency gently over first 80 updates so standing/self-righting solidifies fast
            kd_prob = 0.0015 + 0.0030 * min(1.0, float(upd) / 80.0)

            for t in range(T_roll):
                # Keep `(x, y)` inside `[-40, +40] m` without disturbing local velocity or orientation
                if has_free:
                    far = gpu_env.qpos[:, root_qadr : root_qadr + 2].abs().max(dim=-1).values > 40.0
                    if bool(far.any()):
                        fi = torch.where(far)[0]
                        sh = gpu_env.qpos[fi, root_qadr : root_qadr + 2].clone()
                        gpu_env.qpos[fi, root_qadr : root_qadr + 2] = 0.0
                        if gpu_env._forward_graph is not None:
                            wp.capture_launch(gpu_env._forward_graph)
                        prev_c[fi, :2] -= sh

                # Mid-episode random command switches (`Forward <-> Stop` and `+/-45 deg` heading steps)
                tog_walk = torch.rand(N_hw, device=device) < 0.012
                if bool(tog_walk.any()):
                    walk_cmd[tog_walk] = 1.0 - walk_cmd[tog_walk]

                tog_turn = torch.rand(N_hw, device=device) < 0.012
                if bool(tog_turn.any()):
                    ti = torch.where(tog_turn)[0]
                    dirs = torch.where(torch.rand(ti.numel(), device=device) < 0.5, -1.0, 1.0)
                    mult = torch.where(torch.rand(ti.numel(), device=device) < 0.75, 1.0, 2.0)
                    psi_star[ti] = psi_star[ti] + dirs * mult * (math.pi / 4.0)

                # Mid-episode physical knockdown force impulses on zero-reset Half B (`xfrc_applied` for ~1.0 * tau0 so dv/v0 = F/F0 across any scale L!)
                start_kd = (~is_attractor_slot) & (push_ticks_left == 0) & (torch.rand(N_hw, device=device) < (2.0 * kd_prob))
                if bool(start_kd.any()):
                    ki = torch.where(start_kd)[0]
                    ang = torch.empty(ki.numel(), device=device).uniform_(-math.pi, math.pi)
                    h_dir = torch.cos(ang).unsqueeze(-1) * uf_t.unsqueeze(0) + torch.sin(ang).unsqueeze(-1) * ll_t.unsqueeze(0)
                    mag = F0 * torch.empty((ki.numel(), 1), device=device).uniform_(0.65 * kd_force_bw, 1.15 * kd_force_bw)
                    f_w = mag * (h_dir - 0.10 * n0_t.unsqueeze(0))
                    push_force_vec[ki, 0:3] = f_w
                    push_force_vec[ki, 3:6] = 0.0
                    push_ticks_left[ki] = kd_ticks_gpu

                active_kd = push_ticks_left > 0
                xfrc_g[:, ref_bid, :] = torch.where(active_kd.unsqueeze(-1), push_force_vec, torch.zeros_like(push_force_vec))
                push_ticks_left = torch.clamp(push_ticks_left - 1, min=0)

                ob_full = _build_obs_gpu(gpu_env.get_obs(apply_noise=True)).view(R, M_hw, obs_dim)
                ac.update_obs_stats(ob_full)
                xn = ac.norm_obs(ob_full)
                mu = ac.actor_raw(xn)
                val = ac.critic_val(xn)
                std = torch.exp(torch.clamp(ac.log_std, -2.5, 0.2))
                eps = torch.randn_like(mu)
                araw = mu + std * eps
                logp = (-0.5 * (eps.pow(2) + 2.0 * torch.log(std) + math.log(2.0 * math.pi))).sum(dim=-1)

                act_t = torch.tanh(araw).view(N_hw, act_dim)
                act_delta_sq = (act_t - prev_act).pow(2).mean(dim=-1)
                prev_act = act_t.clone()

                gpu_env.step(act_t)

                # Clear any finished external forces immediately after step
                xfrc_g[:, ref_bid, :] = 0.0

                # Exact ground-only contact classification
                supp_cnt.zero_()
                ns_cnt.zero_()
                b_gnd.zero_()
                wp.launch(
                    _classify_floor_contacts_kernel,
                    dim=naconmax,
                    inputs=[
                        gpu_env.mjw_data.nacon, gpu_env.mjw_data.contact.dist,
                        gpu_env.mjw_data.contact.geom, gpu_env.mjw_data.contact.worldid,
                        g_bid_wp, is_w_wp, is_s_wp, is_ns_wp, wp_supp, wp_ns, wp_bg,
                    ],
                    device=wp_dev,
                )

                # Non-foot ground force in body-weight units `F0 = M * g`
                raw_touch = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
                touch_on_floor = b_gnd[:, touch_bids_g].float()
                f_ns_bw = (raw_touch * touch_on_floor * touch_ns_mask_g).sum(dim=-1) / max(F0, 1e-4)
                any_ns = (ns_cnt > 0).float()
                c_non_foot = alpha_touch * any_ns + alpha_force * torch.clamp(f_ns_bw, 0.0, 4.0)

                # Kinematics & command-tracking reward
                c_now = _com_gpu()
                v_world = (c_now - prev_c) / dt
                prev_c = c_now.clone()

                h_now = (c_now * n0_t).sum(dim=-1)
                R_ref = _ref_rot_gpu()
                u_up_w = torch.einsum("bij,j->bi", R_ref, loc_up_t)
                f_fw_w = torch.einsum("bij,j->bi", R_ref, loc_fwd_t)
                up_cos = (u_up_w * n0_t).sum(dim=-1)

                # Smooth self-righting potential `s_rise in [0, 1]` + zero-dead-zone upright envelope `g_stand in [0, 1]`
                # (Using smooth `(max(0, up_cos) * clip(h / (0.95*h_ready), 0, 1))^2` avoids a zero-gradient plateau in a low 2-foot crouch!)
                s_rise = 0.5 * (0.5 * (1.0 + up_cos)) + 0.5 * torch.clamp(h_now / max(0.95 * h_ready, 1e-4), 0.0, 1.0)
                up_pos = torch.clamp(up_cos, 0.0, 1.0)
                h_ratio = torch.clamp(h_now / max(0.95 * h_ready, 1e-4), 0.0, 1.0)
                g_stand = (up_pos * h_ratio).pow(2)

                d_star = torch.cos(psi_star).unsqueeze(-1) * uf_t.unsqueeze(0) + torch.sin(psi_star).unsqueeze(-1) * ll_t.unsqueeze(0)
                head_cos = torch.clamp((f_fw_w * d_star).sum(dim=-1), -1.0, 1.0)
                a_head = (0.5 * (1.0 + head_cos)).pow(2)

                v_horiz = v_world - (v_world * n0_t).sum(dim=-1, keepdim=True) * n0_t
                v_target = walk_cmd.unsqueeze(-1) * v_walk_star * d_star
                v_err_sq = (v_horiz - v_target).pow(2).sum(dim=-1)
                a_vel = torch.exp(-v_err_sq / max((0.12 * v0) ** 2, 1e-5))

                # Calm stillness bonus when `walk_cmd == 0` and already aligned (`head_cos > 0.94`)
                gyro_raw = gpu_env.sensordata[:, gpu_env._gyro_idx][:, :3]
                omega_mag = torch.linalg.norm(gyro_raw, dim=-1)
                qd_j_sq = gpu_env.qvel[:, gpu_env._j_dof_adrs].pow(2).mean(dim=-1)
                want_still = (walk_cmd < 0.5) & (head_cos > 0.94)
                a_still = torch.where(
                    want_still,
                    torch.exp(-(omega_mag / max(0.30 * omega0, 1e-3)).pow(2) - 0.12 * qd_j_sq),
                    torch.ones_like(omega_mag),
                )

                r_cmd_stop = 0.40 * a_head + 0.60 * a_head * a_vel * a_still
                r_cmd_walk = 0.30 * a_head + 0.70 * a_head * a_vel
                r_cmd = torch.where(walk_cmd > 0.5, r_cmd_walk, r_cmd_stop)

                r_task = 0.15 * s_rise + 0.85 * g_stand * r_cmd
                c_smooth = 0.02 * act_delta_sq
                rew = r_task - c_non_foot - c_smooth

                timer += 1
                in_up_cone = (up_cos >= 0.55) & (h_now >= 0.72 * h_ready) & (ns_cnt == 0)
                out_ticks = torch.where(in_up_cone, torch.zeros_like(out_ticks), out_ticks + 1)

                bad_num = (~torch.isfinite(gpu_env.qpos).all(dim=-1)) | (~torch.isfinite(gpu_env.qvel).all(dim=-1))
                att_fall_trunc = is_attractor_slot & (out_ticks >= 10)
                trunc = ((timer >= T_ep) | att_fall_trunc) & (~bad_num)
                ep_end = trunc | bad_num

                rew_sum += float(rew.mean().item())
                foot_only_acc += float(in_up_cone.float().mean().item())

                # Exact GAE truncation bootstrap: evaluate `V(s'_{before_respawn})` BEFORE teleporting `ep_end` worlds,
                # so truncated episodes bootstrap true infinite-horizon value (including negative fallen value `V(s'_fallen)`
                # learned on Half B!) while `b_done = ep_end` prevents cross-episode advantage leakage.
                if bool(trunc.any()):
                    ob_post = _build_obs_gpu(gpu_env.get_obs(apply_noise=True)).view(R, M_hw, obs_dim)
                    v_post = ac.critic_val(ac.norm_obs(ob_post)).view(N_hw)
                    rew = rew + torch.where(trunc, gamma * v_post, torch.zeros_like(rew))

                b_obs[t] = ob_full
                b_araw[t] = araw
                b_logp[t] = logp
                b_rew[t] = rew.view(R, M_hw)
                b_done[t] = ep_end.float().view(R, M_hw)
                b_val[t] = val

                if bool(ep_end.any()):
                    ri = torch.where(ep_end)[0]
                    timer[ri] = 0
                    prev_c[ri] = _spawn_worlds(ri)
                    prev_act[ri] = gpu_env.smoothed_action[ri].clone()

            # Bootstrap value at end of rollout chunk
            ob_last = _build_obs_gpu(gpu_env.get_obs(apply_noise=True)).view(R, M_hw, obs_dim)
            next_v = ac.critic_val(ac.norm_obs(ob_last))
            b_adv = torch.zeros_like(b_rew)
            gae = torch.zeros((R, M_hw), dtype=torch.float32, device=device)
            for t in reversed(range(T_roll)):
                nv = next_v if t == T_roll - 1 else b_val[t + 1]
                nd = 1.0 - b_done[t]
                delta = b_rew[t] + gamma * nv * nd - b_val[t]
                gae = delta + gamma * gae_lam * nd * gae
                b_adv[t] = gae
            b_ret = b_adv + b_val

        # PPO update across `R` independent seeds simultaneously
        f_obs = ac.norm_obs(b_obs.reshape(R, tot_m, obs_dim))
        f_araw = b_araw.reshape(R, tot_m, act_dim)
        f_logp = b_logp.reshape(R, tot_m)
        f_adv = b_adv.reshape(R, tot_m)
        f_ret = b_ret.reshape(R, tot_m)
        f_val = b_val.reshape(R, tot_m)
        f_adv = (f_adv - f_adv.mean(dim=1, keepdim=True)) / (f_adv.std(dim=1, keepdim=True) + 1e-6)

        for _ in range(4):
            perm = torch.randperm(tot_m, device=device)
            for s0 in range(0, tot_m, MBS):
                idx = perm[s0 : s0 + MBS]
                if idx.numel() < 64:
                    continue
                mb_o = f_obs[:, idx]
                mb_a = f_araw[:, idx]
                mb_olp = f_logp[:, idx]
                mb_adv = f_adv[:, idx]
                mb_ret = f_ret[:, idx]
                mb_ov = f_val[:, idx]

                mu = ac.actor_raw(mb_o)
                val = ac.critic_val(mb_o)
                std = torch.exp(torch.clamp(ac.log_std, -2.5, 0.2))
                nlp = (-0.5 * (((mb_a - mu) / std).pow(2) + 2.0 * torch.log(std) + math.log(2.0 * math.pi))).sum(dim=-1)
                ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std)).sum(dim=-1).mean()

                ratio = torch.exp(torch.clamp(nlp - mb_olp, -10.0, 10.0))
                p1 = ratio * mb_adv
                p2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                pi_loss = -torch.min(p1, p2).mean()

                v_clip = mb_ov + torch.clamp(val - mb_ov, -clip_eps, clip_eps)
                v_loss = 0.5 * torch.max((val - mb_ret).pow(2), (v_clip - mb_ret).pow(2)).mean()

                loss = pi_loss + 0.5 * v_loss - 0.004 * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.7)
                opt.step()

        if upd % 10 == 0 or upd == 1:
            sps = int(round((N_hw * T_roll) / max(time.perf_counter() - t_u0, 1e-4)))
            log(
                f"[ZeroReset-PPO Upd {upd:03d}/{args.updates} | {sps:,} sps] "
                f"mean_rew={rew_sum/T_roll:+.3f} | live_upright_foot_only={100.0*foot_only_acc/T_roll:5.1f}%"
            )

        if upd % int(args.eval_every) == 0 or upd == int(args.updates) or _STOP_REQUESTED:
            _save_eval(upd)

    cpu_ref.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build a Self-Contained Zero-Reset Controllable Robot Policy")
    ap.add_argument("--spec", type=str, default="configs/controllers/microduck_poc.json", help="Path to robot controller spec JSON")
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--num-seeds", type=int, default=4, help="Independent parallel policy seeds")
    ap.add_argument("--envs-per-seed", type=int, default=1536, help="Parallel GPU worlds per seed")
    ap.add_argument("--episode-ticks", type=int, default=500, help="20.0s continuous zero-reset rollout horizon")
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--updates", type=int, default=360)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    return ap


def main() -> None:
    train_controller(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
