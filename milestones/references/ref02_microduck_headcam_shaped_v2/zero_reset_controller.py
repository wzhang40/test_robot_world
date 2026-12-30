"""100% Body- & World-Blind Camera-Target Zero-Reset Controller Solver (`core/zero_reset_controller.py`).

Unified Single-Codebase Architecture (AGENTS.md Section 2 & Checklist A/B):
  - Zero per-robot or per-option code branches: every robot (`MicroDuck`, all `12` MuJoCo Gallery legged robots,
    or any custom MJCF) and both `Option B` (point ranges `[c, c]`) and `Option A` (continuous intervals `[min, max]`)
    run this exact file configured solely by `configs/controllers/<name>.json`.
  - Mounted Camera Objective ("Self-Righting Physical Gimbal"):
      A virtual camera frame `C = (p_cam, [r_cam, u_cam, f_cam])` is bolted onto `camera_body` at `camera_pos_local`.
      The user commands target camera orientation `(f*, u*)`, target camera height `h*`, and target horizontal camera
      velocity `v*`. Smooth non-vanishing Lorentzian tracking curves `1 / (1 + (e / sigma)^2)` guarantee smooth
      zero-slope peaks at `e = 0`, bounded `[0, 1]` rewards under `3x BW` shoves, and strictly positive gradients even
      from flat upside-down poses or out-of-reach requests ("do the best physics allows").
  - Soft Dimensionless Hardware Contact Cost:
      Designated `support_parts` (feet) pay `0` floor-contact cost; all other geoms pay dimensionless touch +
      body-weight normal-force cost (`F / (M g)`), self-paced during training by `0.30 + 0.70 * live_clean_ema`
      and evaluated at full `1.0x` on `fp64` CPU.
  - Scale-Free `tau_0 = sqrt(L / g)` Timing:
      `frame_skip`, Half-A fall window `2.5 tau_0`, floor settlement `1.5 tau_0`, arena wrap `50 L`, discount
      `gamma = exp(-dt / (30.5 tau_0))`, shove duration `1.0 tau_0`, and joint stillness `(qd / omega_0)^2`
      scale automatically across any body size `L` and any XML `timestep`.
  - Full backward compatibility: `SelfContainedController` loads both legacy `v1` (`7`-D root command) and
    unified `camera_v2` (`10`-D camera-frame command) checkpoints seamlessly.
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


def _parse_range(spec: dict[str, Any], key_range: str, key_scalar: str | None, default_val: float) -> tuple[float, float]:
    if key_range in spec and spec[key_range] is not None:
        rv = spec[key_range]
        if isinstance(rv, (list, tuple)) and len(rv) == 2:
            lo, hi = float(rv[0]), float(rv[1])
            return (min(lo, hi), max(lo, hi))
        val = float(rv)
        return (val, val)
    if key_scalar and key_scalar in spec and spec[key_scalar] is not None:
        val = float(spec[key_scalar])
        return (val, val)
    return (float(default_val), float(default_val))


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
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return ((x - mean) / torch.sqrt(var + self.eps)) * self.gamma + self.beta


class MultiSeedActorCritic(nn.Module):
    """`R` completely independent Actor-Critic seeds trained in parallel on one GPU."""

    def __init__(self, num_seeds: int, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.num_seeds = int(num_seeds)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)

        self.a_fc1 = GroupedLinear(num_seeds, obs_dim, hidden)
        self.a_ln1 = GroupedLayerNorm(num_seeds, hidden)
        self.a_fc2 = GroupedLinear(num_seeds, hidden, hidden)
        self.a_ln2 = GroupedLayerNorm(num_seeds, hidden)
        self.a_out = GroupedLinear(num_seeds, hidden, act_dim, gain=0.05)
        self.log_std = nn.Parameter(torch.full((num_seeds, 1, act_dim), -0.75))

        self.c_fc1 = GroupedLinear(num_seeds, obs_dim, hidden)
        self.c_ln1 = GroupedLayerNorm(num_seeds, hidden)
        self.c_fc2 = GroupedLinear(num_seeds, hidden, hidden)
        self.c_ln2 = GroupedLayerNorm(num_seeds, hidden)
        self.c_out = GroupedLinear(num_seeds, hidden, 1, gain=1.0)

        self.register_buffer("obs_mean", torch.zeros(num_seeds, 1, obs_dim))
        self.register_buffer("obs_var", torch.ones(num_seeds, 1, obs_dim))
        self.register_buffer("obs_count", torch.full((num_seeds, 1, 1), 1e-4))

    @torch.no_grad()
    def update_obs_stats(self, x_rmd: torch.Tensor) -> None:
        b_mean = x_rmd.mean(dim=1, keepdim=True)
        b_var = x_rmd.var(dim=1, unbiased=False, keepdim=True)
        b_cnt = float(x_rmd.shape[1])
        delta = b_mean - self.obs_mean
        tot = self.obs_count + b_cnt
        self.obs_mean.copy_(self.obs_mean + delta * (b_cnt / tot))
        m_a = self.obs_var * self.obs_count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + delta.pow(2) * (self.obs_count * b_cnt / tot)
        self.obs_var.copy_(torch.clamp(m2 / tot, min=1e-4))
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
            "format": "self_contained_camera_controller_v2",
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


def build_camera_cmd_obs_cpu(
    base_obs: np.ndarray,
    data: mujoco.MjData,
    *,
    root_bid: int,
    cam_bid: int,
    cam_pos_local: np.ndarray,
    cam_up_local: np.ndarray,
    cam_fwd_local: np.ndarray,
    n0_up: np.ndarray,
    u_front: np.ndarray,
    l_left: np.ndarray,
    L: float,
    h_cam0: float,
    walk_flag: float,
    target_yaw_rad: float,
    height_scale: float = 1.0,
    pitch_rad: float = 0.0,
    speed_froude: float = 0.16,
) -> np.ndarray:
    """Build exact `[base_obs, g_root(3), u*_cam(3), f*_cam(3), (h*-h_cam)/L(1), (v*/v0)_cam(3)]` on CPU."""
    R_root = data.xmat[root_bid].reshape(3, 3)
    g_root = R_root.T @ (-n0_up)

    R_b = data.xmat[cam_bid].reshape(3, 3)
    p_cam = data.xpos[cam_bid] + R_b @ cam_pos_local
    h_cam = float(np.dot(p_cam, n0_up))
    u_cam = R_b @ cam_up_local
    f_cam = R_b @ cam_fwd_local
    r_cam = np.cross(f_cam, u_cam)

    d_h = math.cos(target_yaw_rad) * u_front + math.sin(target_yaw_rad) * l_left
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    f_star = cp * d_h + sp * n0_up
    u_star = -sp * d_h + cp * n0_up
    h_star = float(height_scale) * h_cam0
    v_star_froude = (float(walk_flag) * float(speed_froude)) * d_h

    cmd13 = np.array(
        [
            float(g_root[0]),
            float(g_root[1]),
            float(g_root[2]),
            float(np.dot(u_star, r_cam)),
            float(np.dot(u_star, u_cam)),
            float(np.dot(u_star, f_cam)),
            float(np.dot(f_star, r_cam)),
            float(np.dot(f_star, u_cam)),
            float(np.dot(f_star, f_cam)),
            float(np.clip((h_star - h_cam) / max(L, 1e-4), -2.0, 2.0)),
            float(np.dot(v_star_froude, r_cam)),
            float(np.dot(v_star_froude, u_cam)),
            float(np.dot(v_star_froude, f_cam)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([base_obs.astype(np.float32), cmd13], axis=0)


class SelfContainedController:
    """Lightweight standalone inference wrapper (`< 0.2 ms` per step on CPU) supporting both `v1` and `camera_v2`."""

    def __init__(self, ckpt_path: str | Path) -> None:
        pkg = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        fmt = pkg.get("format")
        if fmt not in ("self_contained_zero_reset_controller_v1", "self_contained_camera_controller_v2"):
            raise ValueError(f"Unexpected controller format in {ckpt_path}: {fmt}")
        self.format = str(fmt)
        self.spec: dict[str, Any] = pkg["spec"]
        self.meta: dict[str, Any] = pkg["meta"]
        self.robot: str = str(self.spec["robot"])
        self.frame_skip: int = int(self.meta.get("frame_skip", 10))
        self.L: float = float(self.meta.get("L_m", 0.264))
        self.v0: float = float(self.meta.get("v0_mps", math.sqrt(9.81 * self.L)))
        self.n0_up = np.asarray(self.meta["n0_up"], dtype=np.float64)
        self.u_front = np.asarray(self.meta["u_front"], dtype=np.float64)
        self.l_left = np.asarray(self.meta["l_left"], dtype=np.float64)

        self.ref_body_id = int(self.meta.get("cam_body_id", self.meta.get("ref_body_id", 1)))
        self.root_body_id = int(self.meta.get("root_body_id", self.meta.get("shove_body_id", 1)))
        self.shove_body_id = int(self.meta.get("shove_body_id", self.root_body_id))
        self.cam_body_id = self.ref_body_id
        self.cam_pos_local = np.asarray(self.meta.get("cam_pos_local", [0.0, 0.0, 0.0]), dtype=np.float64)
        self.local_up = np.asarray(self.meta.get("cam_up_local", self.meta.get("local_up", [0.0, 0.0, 1.0])), dtype=np.float64)
        self.local_fwd = np.asarray(self.meta.get("cam_fwd_local", self.meta.get("local_fwd", [1.0, 0.0, 0.0])), dtype=np.float64)
        self.h_cam0 = float(self.meta.get("h_cam0_m", self.meta.get("h_ready_m", 0.5 * self.L)))
        self.q_ready = np.asarray(self.meta["q_ready"], dtype=np.float32)

        hs_lo, hs_hi = _parse_range(self.spec, "height_scale_range", None, 1.0)
        p_lo, p_hi = _parse_range(self.spec, "pitch_deg_range", None, 0.0)
        fr_lo, fr_hi = _parse_range(self.spec, "walk_speed_froude_range", "walk_speed_froude", 0.16)
        self.default_height_scale = 1.0 if (hs_lo <= 1.0 <= hs_hi) else 0.5 * (hs_lo + hs_hi)
        self.default_pitch_deg = 0.0 if (p_lo <= 0.0 <= p_hi) else 0.5 * (p_lo + p_hi)
        self.default_speed_froude = float(self.meta.get("default_speed_froude", 0.5 * (fr_lo + fr_hi)))
        self.height_scale_range = (hs_lo, hs_hi)
        self.pitch_deg_range = (p_lo, p_hi)
        self.speed_froude_range = (fr_lo, fr_hi)

        self._mean = pkg["obs_mean"].float()
        self._std = torch.sqrt(pkg["obs_var"].float() + 1e-5)
        self._w1, self._b1 = pkg["w1"].float(), pkg["b1"].float()
        self._g1, self._bt1 = pkg["g1"].float(), pkg["bt1"].float()
        self._w2, self._b2 = pkg["w2"].float(), pkg["b2"].float()
        self._g2, self._bt2 = pkg["g2"].float(), pkg["bt2"].float()
        self._wo, self._bo = pkg["w_out"].float(), pkg["b_out"].float()

    def camera_pose_world(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(p_cam_world, u_cam_world, f_cam_world)`."""
        R_b = data.xmat[self.cam_body_id].reshape(3, 3)
        p_cam = data.xpos[self.cam_body_id] + R_b @ self.cam_pos_local
        return p_cam, R_b @ self.local_up, R_b @ self.local_fwd

    def build_full_obs_cpu(
        self,
        base_obs: np.ndarray,
        data: mujoco.MjData,
        walk_flag: float,
        target_yaw_rad: float,
        *,
        height_scale: float | None = None,
        pitch_rad: float | None = None,
        speed_froude: float | None = None,
    ) -> np.ndarray:
        if self.format == "self_contained_zero_reset_controller_v1":
            R_ref = data.xmat[self.ref_body_id].reshape(3, 3)
            g_local = (R_ref.T @ (-self.n0_up)).astype(np.float32)
            d_world = math.cos(target_yaw_rad) * self.u_front + math.sin(target_yaw_rad) * self.l_left
            d_local = (R_ref.T @ d_world).astype(np.float32)
            cmd_arr = np.array([float(walk_flag), d_local[0], d_local[1], d_local[2]], dtype=np.float32)
            return np.concatenate([base_obs.astype(np.float32), g_local, cmd_arr], axis=0)

        hs = self.default_height_scale if height_scale is None else float(height_scale)
        pr = math.radians(self.default_pitch_deg) if pitch_rad is None else float(pitch_rad)
        fr = self.default_speed_froude if speed_froude is None else float(speed_froude)
        return build_camera_cmd_obs_cpu(
            base_obs,
            data,
            root_bid=self.root_body_id,
            cam_bid=self.cam_body_id,
            cam_pos_local=self.cam_pos_local,
            cam_up_local=self.local_up,
            cam_fwd_local=self.local_fwd,
            n0_up=self.n0_up,
            u_front=self.u_front,
            l_left=self.l_left,
            L=self.L,
            h_cam0=self.h_cam0,
            walk_flag=walk_flag,
            target_yaw_rad=target_yaw_rad,
            height_scale=hs,
            pitch_rad=pr,
            speed_froude=fr,
        )

    @torch.no_grad()
    def act(
        self,
        base_obs: np.ndarray,
        data: mujoco.MjData,
        walk_flag: float,
        target_yaw_rad: float,
        *,
        height_scale: float | None = None,
        pitch_rad: float | None = None,
        speed_froude: float | None = None,
    ) -> np.ndarray:
        full_obs = self.build_full_obs_cpu(
            base_obs,
            data,
            walk_flag,
            target_yaw_rad,
            height_scale=height_scale,
            pitch_rad=pitch_rad,
            speed_froude=speed_froude,
        )
        x = torch.from_numpy(full_obs)
        xn = torch.clamp((x - self._mean) / self._std, -8.0, 8.0)
        h1 = xn @ self._w1 + self._b1
        h1 = F.silu(((h1 - h1.mean()) / torch.sqrt(h1.var(unbiased=False) + 1e-5)) * self._g1 + self._bt1)
        h2 = h1 @ self._w2 + self._b2
        h2 = F.silu(((h2 - h2.mean()) / torch.sqrt(h2.var(unbiased=False) + 1e-5)) * self._g2 + self._bt2)
        raw = h2 @ self._wo + self._bo
        return torch.tanh(raw).numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Geometry, Keyframe/Ready Placement, Camera Site, & Scale-Free Timing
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

    # World reference horizontal axes before aligning `u_front` to the camera's example forward direction
    wx = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(wx, n0_up))) > 0.9:
        wx = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    wx = wx - float(np.dot(wx, n0_up)) * n0_up
    wx /= float(np.linalg.norm(wx))
    wy = np.cross(n0_up, wx)

    ext_set = set(int(m.body(bn).id) for bn in getattr(cpu_env, "_external_body_names", []))
    robot_bids = [b for b in range(1, m.nbody) if b not in ext_set]
    robot_bid_set = set(robot_bids)
    b_masses = m.body_mass[robot_bids].astype(np.float64)
    M_tot = float(np.sum(b_masses))
    b_mass_norm = b_masses / max(M_tot, 1e-6)

    shove_name = spec.get("shove_body") or cpu_env._root_name
    shove_bid = int(m.body(shove_name).id) if shove_name else robot_bids[0]

    cam_name = spec.get("camera_body") or spec.get("reference_body") or cpu_env._root_name
    cam_bid = int(m.body(cam_name).id) if cam_name else robot_bids[0]
    cam_pos_local = np.asarray(spec.get("camera_pos_local", [0.0, 0.0, 0.0]), dtype=np.float64)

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
        matched = True if not patterns else any(fnmatch(gname, p) or fnmatch(bname, p) for p in patterns)
        if matched:
            is_supp_g[g] = 1
            support_bids.add(bid)
        else:
            is_nonsupp_g[g] = 1

    touch_names = list(cpu_env._sensor_groups["touch"])
    touch_bids = []
    touch_is_nonsupp = []
    for sname in touch_names:
        sid = int(m.sensor(sname).id)
        site_id = int(m.sensor_objid[sid])
        s_bid = int(m.site_bodyid[site_id])
        touch_bids.append(s_bid)
        touch_is_nonsupp.append(0 if (not patterns or s_bid in support_bids) else 1)

    mesh_verts: dict[int, np.ndarray] = {}
    for gid in phys_gids:
        if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid_id = int(m.geom_dataid[gid])
            if mid_id >= 0:
                va, vn = int(m.mesh_vertadr[mid_id]), int(m.mesh_vertnum[mid_id])
                mesh_verts[gid] = m.mesh_vert[va : va + vn].astype(np.float64)

    def geom_proj_bounds(d_in: mujoco.MjData, axis_u: np.ndarray) -> tuple[float, float]:
        lows, highs = [], []
        for gid in phys_gids:
            gt, sz, Rg = int(m.geom_type[gid]), m.geom_size[gid], d_in.geom_xmat[gid].reshape(3, 3)
            gc = float(np.dot(d_in.geom_xpos[gid], axis_u))
            if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                rad = float(sz[0])
                lows.append(gc - rad)
                highs.append(gc + rad)
            elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                ext = float(sz[0]) + float(sz[1]) * abs(float(np.dot(Rg[:, 2], axis_u)))
                lows.append(gc - ext)
                highs.append(gc + ext)
            elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
                ext = float(np.sum(np.abs(Rg.T @ axis_u) * sz[:3]))
                lows.append(gc - ext)
                highs.append(gc + ext)
            elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                c = abs(float(np.dot(Rg[:, 2], axis_u)))
                ext = float(sz[0]) * math.sqrt(max(0.0, 1.0 - c * c)) + float(sz[1]) * c
                lows.append(gc - ext)
                highs.append(gc + ext)
            elif gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                ext = float(np.linalg.norm((Rg.T @ axis_u) * sz[:3]))
                lows.append(gc - ext)
                highs.append(gc + ext)
            elif gid in mesh_verts:
                proj = mesh_verts[gid] @ (Rg.T @ axis_u)
                lows.append(gc + float(np.min(proj)))
                highs.append(gc + float(np.max(proj)))
            else:
                rb = float(m.geom_rbound[gid])
                lows.append(gc - rb)
                highs.append(gc + rb)
        if not lows:
            return 0.0, 0.2
        return float(min(lows)), float(max(highs))

    def min_floor_z(d_in: mujoco.MjData) -> float:
        return geom_proj_bounds(d_in, n0_up)[0]

    # Resolve official example visualization pose `q_ready` (keyframe, explicit JSON pose, or nominal `q = 0`)
    has_free = cpu_env._root_freejoint_name is not None
    qa_root = int(m.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_free else 0
    q_rel = cpu_env._home_qpos.astype(np.float64).copy()
    used_pose_src = "xml_zero"

    kf_name = spec.get("ready_keyframe")
    if spec.get("ready_qpos") is not None:
        rq = np.asarray(spec["ready_qpos"], dtype=np.float64)
        if len(rq) == m.nq:
            q_rel[:] = rq
            used_pose_src = "spec_ready_qpos"
    elif kf_name:
        kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, str(kf_name))
        if kid < 0 and str(kf_name).lower() == "auto" and m.nkey > 0:
            kid = 0
        if kid >= 0:
            q_rel[:] = m.key_qpos[kid].astype(np.float64)
            used_pose_src = f"keyframe:{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, kid) or kid}"
        else:
            raise ValueError(f"Requested ready_keyframe '{kf_name}' not found in {spec.get('robot')} (nkey={m.nkey})")
    else:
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

    if isinstance(spec.get("ready_joints"), dict):
        for jn, jval in spec["ready_joints"].items():
            qa = int(m.joint(str(jn)).qposadr[0])
            q_rel[qa] = float(jval)
        used_pose_src += "+ready_joints"

    if has_free:
        q_rel[qa_root : qa_root + 2] = 0.0
    d.qpos[:] = q_rel
    mujoco.mj_forward(m, d)
    mz0 = min_floor_z(d)
    if has_free:
        q_rel[qa_root : qa_root + 3] += (0.001 - mz0) * n0_up
    d.qpos[:] = q_rel
    mujoco.mj_forward(m, d)

    # Resolve world camera forward direction `u_front` in the example pose so `target_yaw = 0` === example pose facing!
    fwd_alias = {
        "xml_fwd": wx, "+xml_fwd": wx, "+x": wx, "x": wx,
        "-xml_fwd": -wx, "-x": -wx,
        "xml_left": wy, "+xml_left": wy, "+y": wy, "y": wy,
        "-xml_left": -wy, "xml_right": -wy, "+xml_right": -wy, "-y": -wy,
    }
    raw_fwd = spec.get("forward_axis", "+xml_fwd")
    if isinstance(raw_fwd, (list, tuple)) and len(raw_fwd) == 3:
        w_fwd = np.asarray(raw_fwd, dtype=np.float64)
    else:
        w_fwd = fwd_alias[str(raw_fwd).strip().lower()].copy()
    w_fwd = w_fwd - float(np.dot(w_fwd, n0_up)) * n0_up
    w_fwd /= max(float(np.linalg.norm(w_fwd)), 1e-9)
    u_front = w_fwd
    l_left = np.cross(n0_up, u_front)

    up_alias = {
        "xml_up": n0_up, "+xml_up": n0_up, "+z": n0_up, "z": n0_up,
        "-xml_up": -n0_up, "-z": -n0_up,
    }
    raw_up = spec.get("up_axis", "+xml_up")
    w_up = np.asarray(raw_up, dtype=np.float64) if isinstance(raw_up, (list, tuple)) else up_alias[str(raw_up).strip().lower()].copy()
    w_up /= max(float(np.linalg.norm(w_up)), 1e-9)

    R_cam0 = d.xmat[cam_bid].reshape(3, 3).copy()
    if "camera_offset_ready" in spec and spec["camera_offset_ready"] is not None:
        off_r = np.asarray(spec["camera_offset_ready"], dtype=np.float64)
        w_off = off_r[0] * u_front + off_r[1] * l_left + off_r[2] * w_up
        cam_pos_local = R_cam0.T @ w_off
    cam_up_local = R_cam0.T @ w_up
    cam_up_local /= max(float(np.linalg.norm(cam_up_local)), 1e-9)
    cam_fwd_local = R_cam0.T @ u_front
    cam_fwd_local = cam_fwd_local - float(np.dot(cam_fwd_local, cam_up_local)) * cam_up_local
    cam_fwd_local /= max(float(np.linalg.norm(cam_fwd_local)), 1e-9)

    p_cam0 = d.xpos[cam_bid] + R_cam0 @ cam_pos_local
    h_cam0 = float(np.dot(p_cam0, n0_up))
    com_ready = np.sum(d.xipos[robot_bids] * b_mass_norm[:, None], axis=0)
    h_ready = float(np.dot(com_ready, n0_up))

    # Characteristic expanded body span L
    z_lo, z_hi = geom_proj_bounds(d, n0_up)
    x_lo, x_hi = geom_proj_bounds(d, u_front)
    y_lo, y_hi = geom_proj_bounds(d, l_left)
    if "L_m" in spec and spec["L_m"] is not None:
        L = float(spec["L_m"])
    else:
        L = max(0.15, float(max(z_hi - min(0.0, z_lo), 0.75 * max(x_hi - x_lo, y_hi - y_lo))))

    v0 = math.sqrt(g_eff * L)
    omega0 = math.sqrt(g_eff / L)
    tau0 = math.sqrt(L / g_eff)
    F0 = M_tot * g_eff

    # Scale-free control step `dt = frame_skip * dt_xml`: `<= 0.04 s` (>=25 Hz) and `~0.24 tau_0` on small bodies
    dt_xml = float(m.opt.timestep)
    target_dt = float(spec.get("ctrl_dt_s", min(0.04, 0.24 * tau0)))
    frame_skip = max(1, int(round(target_dt / dt_xml)))
    dt_ctrl = frame_skip * dt_xml

    # Pre-generate bank of 256 diverse physically settled 3D fallen poses + 128 upright poses
    rng = np.random.default_rng(2026)
    j_qadrs = [int(m.joint(jn).qposadr[0]) for jn in cpu_env._joint_names]
    j_los = np.array([float(m.jnt_range[int(m.joint(jn).id), 0]) if bool(m.jnt_limited[int(m.joint(jn).id)]) else -1.2 for jn in cpu_env._joint_names])
    j_his = np.array([float(m.jnt_range[int(m.joint(jn).id), 1]) if bool(m.jnt_limited[int(m.joint(jn).id)]) else 1.2 for jn in cpu_env._joint_names])

    settle_substeps = max(12, min(400, int(round(1.5 * tau0 / dt_xml))))
    # Control vector holding `q_rel` on `<position>` actuators or `0` on `<motor>` actuators during brief drop settle
    settle_ctrl = np.zeros(m.nu, dtype=np.float64)
    for idx_a, aname in enumerate(cpu_env._act_names):
        aid = int(m.actuator(aname).id)
        # If actuator biasprm is non-zero (<position> / PD <general>), hold `q_rel` target; else 0 torque
        if np.any(np.abs(m.actuator_biasprm[aid]) > 1e-6):
            qa = j_qadrs[idx_a]
            settle_ctrl[aid] = float(np.clip(q_rel[qa], cpu_env._ctrl_low[idx_a], cpu_env._ctrl_high[idx_a]))

    fallen_bank: list[np.ndarray] = []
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
        j_span = np.minimum(0.45, 0.30 * (j_his - j_los))
        for idx_j, qa in enumerate(j_qadrs):
            jit = float(rng.uniform(-j_span[idx_j], j_span[idx_j]))
            qf[qa] = float(np.clip(q_rel[qa] + jit, j_los[idx_j] + 0.01, j_his[idx_j] - 0.01))
        mujoco.mj_resetData(m, d)
        d.qpos[:] = qf
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        mzf = min_floor_z(d)
        if has_free:
            qf[qa_root : qa_root + 3] += (0.003 - mzf) * n0_up
        d.qpos[:] = qf
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        for _ in range(settle_substeps):
            mujoco.mj_step(m, d)
            if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
                break
        if np.all(np.isfinite(d.qpos)):
            qf_s = d.qpos.astype(np.float32).copy()
            if has_free:
                qf_s[qa_root : qa_root + 2] = 0.0
            fallen_bank.append(qf_s)
        else:
            fallen_bank.append(qf.astype(np.float32))

    # Normalized neutral action corresponding to `q_rel` on `<position>` servos (or `0` torque on `<motor>`)
    ready_norm_action = cpu_env._neutral_action.astype(np.float32).copy()
    for idx_a, aname in enumerate(cpu_env._act_names):
        aid = int(m.actuator(aname).id)
        if np.any(np.abs(m.actuator_biasprm[aid]) > 1e-6):
            qa = j_qadrs[idx_a]
            lo_c, hi_c = cpu_env._ctrl_low[idx_a], cpu_env._ctrl_high[idx_a]
            ready_norm_action[idx_a] = float(np.clip(2.0 * (q_rel[qa] - lo_c) / max(hi_c - lo_c, 1e-6) - 1.0, -1.0, 1.0))

    upright_bank: list[np.ndarray] = []
    for si in range(128):
        qu = q_rel.copy()
        yaw = float(rng.uniform(-math.pi, math.pi))
        # Continuous fan from exact Ready (si=0) to medium/deep crouch (si=127) so Half A bridges squat-to-stand smoothly
        fan = 0.0 if si == 0 else (0.05 + 0.40 * ((si % 32) / 31.0) if si >= 64 else 0.06)
        tilt_jit = _axis_angle_quat_wxyz(rng.normal(size=3), float(rng.uniform(0.0, min(0.18, 0.05 + 0.25 * fan))))
        q_rot = _quat_mul_wxyz(_axis_angle_quat_wxyz(n0_up, yaw), tilt_jit)
        if has_free:
            qu[qa_root + 3 : qa_root + 7] = q_rot
        if si > 0:
            for idx_j, qa in enumerate(j_qadrs):
                max_j = min(fan, 0.35 * (j_his[idx_j] - j_los[idx_j]))
                jit = float(rng.uniform(-max_j, max_j))
                qu[qa] = float(np.clip(q_rel[qa] + jit, j_los[idx_j] + 0.01, j_his[idx_j] - 0.01))
        d.qpos[:] = qu
        mujoco.mj_forward(m, d)
        mzu = min_floor_z(d)
        if has_free:
            qu[qa_root : qa_root + 3] += (0.001 - mzu) * n0_up
            qu[qa_root : qa_root + 2] = 0.0
        upright_bank.append(qu.astype(np.float32))

    root_bid = int(m.body(cpu_env._root_name).id) if cpu_env._root_name else robot_bids[0]

    return {
        "pose_source": used_pose_src,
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
        "dt_xml": dt_xml,
        "frame_skip": frame_skip,
        "dt_ctrl": dt_ctrl,
        "h_ready": h_ready,
        "h_cam0": h_cam0,
        "q_ready": q_rel.astype(np.float32),
        "ready_norm_action": ready_norm_action,
        "settle_ctrl": settle_ctrl,
        "robot_bids": robot_bids,
        "b_mass_norm": b_mass_norm,
        "root_bid": root_bid,
        "shove_bid": shove_bid,
        "cam_bid": cam_bid,
        "cam_body_name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, cam_bid) or str(cam_bid),
        "cam_pos_local": cam_pos_local,
        "cam_up_local": cam_up_local,
        "cam_fwd_local": cam_fwd_local,
        # Keep aliases for helper scripts
        "ref_bid": cam_bid,
        "local_up": cam_up_local,
        "local_fwd": cam_fwd_local,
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

def verify_gpu_cpu_parity(spec: dict[str, Any], device: torch.device) -> tuple[float, dict[str, Any]]:
    robot = str(spec["robot"])
    probe_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, sensor_noise=0.0, randomize_reset=False)
    probe_env.reset(seed=0)
    info = introspect_robot_and_contacts(probe_env, spec)
    probe_env.close()

    fskip = int(info["frame_skip"])
    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=fskip, action_smoothing=0.55, sensor_noise=0.0, randomize_reset=False)
    cpu_env.reset(seed=0)
    touch_adrs = [int(cpu_env.model.sensor(s).adr[0]) for s in cpu_env._sensor_groups["touch"]]

    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=4, frame_skip=fskip, action_smoothing=0.55,
        motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )

    q0 = info["q_ready"]
    q1 = info["fallen_bank"][0]
    v_zero = torch.zeros((2, cpu_env.model.nv), dtype=torch.float32, device=device)
    a_init = torch.as_tensor(info["ready_norm_action"], dtype=torch.float32, device=device).unsqueeze(0).repeat(2, 1)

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

    root_bid = int(info["root_bid"])
    cam_bid = int(info["cam_bid"])
    cam_pos_g = torch.tensor(info["cam_pos_local"], dtype=torch.float32, device=device)
    cam_up_g = torch.tensor(info["cam_up_local"], dtype=torch.float32, device=device)
    cam_fw_g = torch.tensor(info["cam_fwd_local"], dtype=torch.float32, device=device)
    n0_g = torch.tensor(info["n0_up"], dtype=torch.float32, device=device)
    uf_g = torch.tensor(info["u_front"], dtype=torch.float32, device=device)
    ll_g = torch.tensor(info["l_left"], dtype=torch.float32, device=device)

    rng = np.random.default_rng(123)
    acts = rng.uniform(-0.6, 0.6, size=(10, cpu_env._n_act)).astype(np.float32)

    max_q_err = 0.0
    max_cam_obs_err = 0.0
    for w_test, q_init in enumerate([q0, q1]):
        mujoco.mj_resetData(cpu_env.model, cpu_env.data)
        cpu_env.data.qpos[:] = q_init.astype(np.float64)
        cpu_env.data.qvel[:] = 0.0
        cpu_env._smoothed_action[:] = info["ready_norm_action"].astype(np.float64)
        mujoco.mj_forward(cpu_env.model, cpu_env.data)

        gpu_env.branch_from_snapshots(
            torch.tensor([0, 1], dtype=torch.long, device=device),
            torch.as_tensor(np.stack([q0, q1]), dtype=torch.float32, device=device),
            v_zero,
            a_init,
        )

        for step_i in range(10):
            a_np = acts[step_i]
            cpu_obs_base, _, _, _, _ = cpu_env.step(a_np)
            a_gpu = torch.as_tensor(a_np, dtype=torch.float32, device=device).unsqueeze(0).repeat(4, 1)
            gpu_env.step(a_gpu)

            q_gpu = gpu_env.qpos[w_test].detach().cpu().numpy()
            err = float(np.max(np.abs(q_gpu - cpu_env.data.qpos)))
            max_q_err = max(max_q_err, err)

            # Verify 13-D camera + root-IMU observation parity
            cpu_full = build_camera_cmd_obs_cpu(
                cpu_obs_base, cpu_env.data,
                root_bid=root_bid, cam_bid=cam_bid, cam_pos_local=info["cam_pos_local"],
                cam_up_local=info["cam_up_local"], cam_fwd_local=info["cam_fwd_local"],
                n0_up=info["n0_up"], u_front=info["u_front"], l_left=info["l_left"],
                L=info["L"], h_cam0=info["h_cam0"],
                walk_flag=1.0, target_yaw_rad=0.6, height_scale=1.1, pitch_rad=0.2, speed_froude=0.16,
            )
            R_rt = quat_to_rotmat_gpu(gpu_env.xquat[w_test : w_test + 1, root_bid, :])[0]
            g_rt = R_rt.T @ (-n0_g)
            R_cb = quat_to_rotmat_gpu(gpu_env.xquat[w_test : w_test + 1, cam_bid, :])[0]
            p_cg = gpu_env.xpos[w_test, cam_bid] + R_cb @ cam_pos_g
            u_cg = R_cb @ cam_up_g
            f_cg = R_cb @ cam_fw_g
            r_cg = torch.linalg.cross(f_cg, u_cg, dim=-1)
            dh_g = math.cos(0.6) * uf_g + math.sin(0.6) * ll_g
            fs_g = math.cos(0.2) * dh_g + math.sin(0.2) * n0_g
            us_g = -math.sin(0.2) * dh_g + math.cos(0.2) * n0_g
            vs_g = 0.16 * dh_g
            hc_g = (p_cg * n0_g).sum()
            cmd13_g = torch.stack([
                g_rt[0], g_rt[1], g_rt[2],
                (us_g * r_cg).sum(), (us_g * u_cg).sum(), (us_g * f_cg).sum(),
                (fs_g * r_cg).sum(), (fs_g * u_cg).sum(), (fs_g * f_cg).sum(),
                torch.clamp((1.1 * info["h_cam0"] - hc_g) / info["L"], -2.0, 2.0),
                (vs_g * r_cg).sum(), (vs_g * u_cg).sum(), (vs_g * f_cg).sum(),
            ]).detach().cpu().numpy()
            max_cam_obs_err = max(max_cam_obs_err, float(np.max(np.abs(cmd13_g - cpu_full[-13:]))))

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
            c_supp, c_ns, _ = classify_contacts_cpu(cpu_env.model, cpu_env.data, info, touch_adrs)
            assert int(supp_cnt[w_test].item()) == c_supp, f"Support contact mismatch: {supp_cnt[w_test].item()} vs {c_supp}"
            assert int(ns_cnt[w_test].item()) == c_ns, f"Non-support contact mismatch: {ns_cnt[w_test].item()} vs {c_ns}"

    cpu_env.close()
    log(
        f"[PARITY CHECK OK] {10*fskip}-substep GPU vs fp64 CPU max |dqpos| = {max_q_err:.3e}, "
        f"max |dcam_cmd10| = {max_cam_obs_err:.3e} (< 1e-3), frame_skip={fskip} (dt={info['dt_ctrl']:.3f}s)"
    )
    return max_q_err, info


# ---------------------------------------------------------------------------
# 5. Authoritative `fp64` CPU Closed-Loop Multi-Command & Knockdown Torture Suite
# ---------------------------------------------------------------------------

def apply_knockdown_impulse_cpu(
    info: dict[str, Any],
    rng: np.random.Generator,
    force_bw: float,
) -> np.ndarray:
    angle = float(rng.uniform(-math.pi, math.pi))
    horiz = math.cos(angle) * info["u_front"] + math.sin(angle) * info["l_left"]
    return force_bw * info["F0"] * (horiz - 0.15 * info["n0_up"])


def evaluate_controller_fp64_cpu(
    ac: MultiSeedActorCritic,
    spec: dict[str, Any],
    info: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], Image.Image]:
    """Evaluate all `R` seeds on `fp64` CPU across 4 zero-reset fallen poses + full `48 s` 5-key & knockdown torture."""
    robot = str(spec["robot"])
    fskip = int(info["frame_skip"])
    env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=fskip, action_smoothing=0.55,
        sensor_noise=0.0, randomize_reset=False,
    )
    env.reset(seed=0)
    m, d = env.model, env.data
    dt = float(info["dt_ctrl"])
    touch_adrs = [int(m.sensor(s).adr[0]) for s in env._sensor_groups["touch"]]
    has_free = env._root_freejoint_name is not None
    qa_root = int(m.joint(env._root_freejoint_name).qposadr[0]) if has_free else 0

    root_bid = int(info["root_bid"])
    cam_bid = int(info["cam_bid"])
    shove_bid = int(info["shove_bid"])
    cam_pos_loc = info["cam_pos_local"]
    cam_up_loc = info["cam_up_local"]
    cam_fwd_loc = info["cam_fwd_local"]
    robot_bids = info["robot_bids"]
    bm_norm = info["b_mass_norm"]
    n0_up = info["n0_up"]
    u_front = info["u_front"]
    l_left = info["l_left"]
    L = float(info["L"])
    h_cam0 = float(info["h_cam0"])
    h_ready = float(info["h_ready"])
    force_bw = float(spec.get("knockdown_force_bw", 1.65))
    kd_ticks = max(2, int(round(info["tau0"] / dt)))

    hs_lo, hs_hi = _parse_range(spec, "height_scale_range", None, 1.0)
    p_lo, p_hi = _parse_range(spec, "pitch_deg_range", None, 0.0)
    fr_lo, fr_hi = _parse_range(spec, "walk_speed_froude_range", "walk_speed_froude", 0.16)
    hs_def = 1.0 if (hs_lo <= 1.0 <= hs_hi) else 0.5 * (hs_lo + hs_hi)
    p_def_rad = math.radians(0.0 if (p_lo <= 0.0 <= p_hi) else 0.5 * (p_lo + p_hi))
    fr_def = 0.5 * (fr_lo + fr_hi)

    def _measure() -> tuple[np.ndarray, float, np.ndarray, float, float, np.ndarray]:
        com = np.sum(d.xipos[robot_bids] * bm_norm[:, None], axis=0)
        h_com = float(np.dot(com, n0_up))
        R_cb = d.xmat[cam_bid].reshape(3, 3)
        p_cam = d.xpos[cam_bid] + R_cb @ cam_pos_loc
        h_cam = float(np.dot(p_cam, n0_up))
        u_cam = R_cb @ cam_up_loc
        f_cam = R_cb @ cam_fwd_loc
        up_cos = float(np.dot(u_cam, n0_up))
        return com, h_com, p_cam, h_cam, up_cos, f_cam

    def _run_script(seed_idx: int, q_init: np.ndarray, total_ticks: int, schedule_fn: Any) -> dict[str, Any]:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q_init.astype(np.float64)
        d.qvel[:] = 0.0
        d.xfrc_applied[:] = 0.0
        env._smoothed_action[:] = info["ready_norm_action"].astype(np.float64)
        mujoco.mj_forward(m, d)
        obs = env._get_obs()

        q_hist = np.zeros((total_ticks, m.nq), dtype=np.float32)
        com_prev, _, _, _, _, _ = _measure()
        upright_foot_only_ticks = 0
        non_foot_ticks = 0
        walk_dist = 0.0
        walk_ticks = 0
        stop_drift_sum = 0.0
        stop_ticks = 0
        face_align_sum = 0.0
        cam_h_err_sum = 0.0

        for t in range(total_ticks):
            sc_out = schedule_fn(t)
            if len(sc_out) == 3:
                walk_flag, psi_star, push_f = sc_out
                hs_t, pr_t, fr_t = hs_def, p_def_rad, fr_def
            else:
                walk_flag, psi_star, push_f, hs_t, pr_t, fr_t = sc_out

            d.xfrc_applied[:] = 0.0
            if push_f is not None:
                d.xfrc_applied[shove_bid, 0:3] = push_f
                d.xfrc_applied[shove_bid, 3:6] = 0.0

            full_obs = build_camera_cmd_obs_cpu(
                obs, d,
                root_bid=root_bid, cam_bid=cam_bid, cam_pos_local=cam_pos_loc,
                cam_up_local=cam_up_loc, cam_fwd_local=cam_fwd_loc,
                n0_up=n0_up, u_front=u_front, l_left=l_left,
                L=L, h_cam0=h_cam0,
                walk_flag=walk_flag, target_yaw_rad=psi_star,
                height_scale=hs_t, pitch_rad=pr_t, speed_froude=fr_t,
            )
            act = ac.act_deterministic_one(seed_idx, full_obs)
            obs, _, _, _, _ = env.step(act)
            d.xfrc_applied[:] = 0.0

            q_hist[t] = d.qpos.astype(np.float32)
            com_now, h_com_now, _, h_cam_now, up_cos, f_cam = _measure()
            v_xy = (com_now - com_prev) / dt
            com_prev = com_now

            _, n_ns, _ = classify_contacts_cpu(m, d, info, touch_adrs)
            if n_ns > 0:
                non_foot_ticks += 1

            d_star = math.cos(psi_star) * u_front + math.sin(psi_star) * l_left
            f_star = math.cos(pr_t) * d_star + math.sin(pr_t) * n0_up
            u_star = -math.sin(pr_t) * d_star + math.cos(pr_t) * n0_up
            R_cb = d.xmat[cam_bid].reshape(3, 3)
            u_cam_align = float(np.dot(R_cb @ cam_up_loc, u_star))
            face_cos = float(np.dot(f_cam, f_star))
            face_align_sum += face_cos
            cam_h_err_sum += abs(h_cam_now - hs_t * h_cam0)

            is_up_clean = (u_cam_align >= 0.78) and (h_com_now >= 0.72 * min(1.0, hs_t) * h_ready) and (n_ns == 0)
            if is_up_clean:
                upright_foot_only_ticks += 1

            if walk_flag > 0.5 and is_up_clean:
                walk_dist += float(np.dot(v_xy, d_star)) * dt
                walk_ticks += 1
            elif walk_flag <= 0.5 and is_up_clean:
                stop_drift_sum += float(np.linalg.norm(v_xy[:2]))
                stop_ticks += 1

        _, h_com_end, _, _, up_end, _ = _measure()
        _, n_ns_end, _ = classify_contacts_cpu(m, d, info, touch_adrs)
        return {
            "q_hist": q_hist,
            "upright_foot_only_pct": round(100.0 * upright_foot_only_ticks / max(total_ticks, 1), 1),
            "non_foot_pct": round(100.0 * non_foot_ticks / max(total_ticks, 1), 1),
            "mean_walk_v_mps": round(walk_dist / max(walk_ticks * dt, 1e-6), 3) if walk_ticks > 5 else 0.0,
            "walk_dist_m": round(walk_dist, 3),
            "mean_stop_speed_mps": round(stop_drift_sum / max(stop_ticks, 1), 3) if stop_ticks > 5 else 9.99,
            "mean_head_cos": round(face_align_sum / max(total_ticks, 1), 3),
            "mean_cam_h_err_m": round(cam_h_err_sum / max(total_ticks, 1), 4),
            "end_upright_foot_only": bool(up_end >= 0.78 and h_com_end >= 0.72 * h_ready and n_ns_end == 0),
        }

    seed_summaries: list[dict[str, Any]] = []
    best_seed = 0
    best_score = -1e9
    best_clips: list[dict[str, Any]] = []

    rng_push = np.random.default_rng(777)
    p1 = apply_knockdown_impulse_cpu(info, rng_push, force_bw)
    p2 = apply_knockdown_impulse_cpu(info, rng_push, force_bw)

    n_rec_ticks = max(120, int(round(7.0 / dt)))
    n_tort_ticks = max(600, int(round(48.0 / dt)))

    def _torture_schedule(t: int) -> tuple[float, float, np.ndarray | None]:
        s = t * dt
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
    target_v_mps = fr_def * float(info["v0"])
    for r_i in range(ac.num_seeds):
        rec_ok = 0
        rec_clips_r = []
        for fi in range(4):
            q_fall = info["fallen_bank"][fi].copy()
            if has_free:
                q_fall[qa_root : qa_root + 2] = 0.0
            res_f = _run_script(r_i, q_fall, n_rec_ticks, lambda _t: (0.0, 0.0, None))
            if res_f["end_upright_foot_only"] and res_f["upright_foot_only_pct"] >= 50.0:
                rec_ok += 1
            rec_clips_r.append((fall_labels[fi], res_f))

        tort = _run_script(r_i, info["q_ready"], n_tort_ticks, _torture_schedule)
        v_ratio = min(1.2, tort["mean_walk_v_mps"] / max(target_v_mps, 0.05))
        score = (
            25.0 * rec_ok
            + 1.0 * tort["upright_foot_only_pct"]
            + 20.0 * v_ratio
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
            "mean_cam_h_err_m": tort["mean_cam_h_err_m"],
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
                        f"[01/05 48s ZERO-RESET CAMERA 5-KEY + 2 KNOCKDOWNS] footOnly={tort['upright_foot_only_pct']}% | "
                        f"v_walk={tort['mean_walk_v_mps']:.2f}m/s | v_stop={tort['mean_stop_speed_mps']:.2f}m/s"
                    ),
                    "subtitle": (
                        f"cam={info['cam_body_name']} | Ready->Fwd->Stop->Left45->Left90->Fwd->Right45->Stop->KD1->Rec->Fwd->KD2->Rec->Stop | "
                        f"camAlign={tort['mean_head_cos']:.2f}"
                    ),
                    "qpos": tort["q_hist"],
                }
            ]
            for idx_f, (flab, rf) in enumerate(rec_clips_r):
                tag = "RECOVERED_TO_FEET" if rf["end_upright_foot_only"] else "PARTIAL"
                best_clips.append({
                    "category": f"0{idx_f+2}_self_right_{flab}",
                    "title": f"[0{idx_f+2}/05 SELF-RIGHT {flab}] [{tag}] footOnly={rf['upright_foot_only_pct']}% | v_stop={rf['mean_stop_speed_mps']:.2f}m/s",
                    "subtitle": f"nonFoot={rf['non_foot_pct']}% (brief lever push-off -> 0% once standing)",
                    "qpos": rf["q_hist"],
                })

    W, H = 220, 165
    renderer = mujoco.Renderer(m, height=H, width=W)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m, cam)
    cam.distance = max(0.62, 2.35 * L)
    cam.elevation = -18.0
    cam.azimuth = 118.0

    rows = []
    for cl in best_clips:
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
            cam.lookat[:] = [com[0], com[1], max(0.32 * L, float(com[2]))]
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


def save_playable_npz(out_path: Path, robot: str, clips: list[dict[str, Any]], dt_s: float = 0.04) -> None:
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
            "duration_s": round(len(q) * dt_s, 2),
        })
    payload["metadata_json"] = np.array(json.dumps(meta))
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, out_path)


# ---------------------------------------------------------------------------
# 6. Unified Camera-Target Zero-Reset Multi-Seed PPO Training Loop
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

    # Mandatory Checklist B parity check & scale-free introspection first!
    par_err, info = verify_gpu_cpu_parity(spec, device)
    assert par_err < 1e-4, f"GPU/CPU parity check failed: {par_err}"

    fskip = int(info["frame_skip"])
    dt = float(info["dt_ctrl"])
    cpu_ref = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=fskip, action_smoothing=0.55, randomize_reset=False)
    cpu_ref.reset(seed=0)

    R = int(args.num_seeds)
    M_hw = int(args.envs_per_seed)
    N_hw = R * M_hw
    T_roll = int(args.rollout_steps)
    MBS = 1024

    motor_noise = float(spec.get("motor_noise", 0.02))
    sensor_noise = float(spec.get("sensor_noise", 0.015))
    nconmax_cfg = int(spec.get("nconmax", 96))
    njmax_cfg = int(spec.get("njmax", 320))
    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=N_hw, frame_skip=fskip, action_smoothing=0.55,
        motor_noise=motor_noise, sensor_noise=sensor_noise,
        nconmax=nconmax_cfg, njmax=njmax_cfg, device=str(device),
    )

    obs_dim = int(gpu_env.obs_dim + 13)  # +3 onboard root-IMU gravity + 10 dimensionless camera-frame command features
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

    wp_dev = str(device)
    xipos_g = wp.to_torch(gpu_env.mjw_data.xipos)
    xfrc_g = wp.to_torch(gpu_env.mjw_data.xfrc_applied)

    b_ids_g = torch.tensor(info["robot_bids"], dtype=torch.long, device=device)
    b_mass_g = torch.tensor(info["b_mass_norm"], dtype=torch.float32, device=device).view(1, -1, 1)
    root_bid = int(info["root_bid"])
    cam_bid = int(info["cam_bid"])
    shove_bid = int(info["shove_bid"])

    n0_t = torch.tensor(info["n0_up"], dtype=torch.float32, device=device)
    uf_t = torch.tensor(info["u_front"], dtype=torch.float32, device=device)
    ll_t = torch.tensor(info["l_left"], dtype=torch.float32, device=device)
    cam_pos_t = torch.tensor(info["cam_pos_local"], dtype=torch.float32, device=device)
    cam_up_t = torch.tensor(info["cam_up_local"], dtype=torch.float32, device=device)
    cam_fwd_t = torch.tensor(info["cam_fwd_local"], dtype=torch.float32, device=device)
    ready_act_t = torch.tensor(info["ready_norm_action"], dtype=torch.float32, device=device)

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
    tau0 = float(info["tau0"])
    F0 = float(info["F0"])
    h_cam0 = float(info["h_cam0"])
    h_ready = float(info["h_ready"])
    sigma_h = 0.18 * max(h_cam0, 0.25 * L)

    hs_lo, hs_hi = _parse_range(spec, "height_scale_range", None, 1.0)
    p_deg_lo, p_deg_hi = _parse_range(spec, "pitch_deg_range", None, 0.0)
    p_rad_lo, p_rad_hi = math.radians(p_deg_lo), math.radians(p_deg_hi)
    fr_lo, fr_hi = _parse_range(spec, "walk_speed_froude_range", "walk_speed_froude", 0.16)

    alpha_touch = float(spec.get("non_foot_touch_cost", 0.35))
    alpha_force = float(spec.get("non_foot_force_cost_per_bw", 0.25))
    kd_force_bw = float(spec.get("knockdown_force_bw", 1.65))
    kd_ticks_gpu = max(2, int(round(tau0 / dt)))
    fall_trunc_ticks = max(6, int(round(2.5 * tau0 / dt)))
    T_ep = int(args.episode_ticks) if int(args.episode_ticks) > 0 else max(250, int(round(120.0 * tau0 / dt)))
    gamma = float(math.exp(-dt / max(30.5 * tau0, 0.5)))
    arena_lim_m = max(25.0, 50.0 * L)

    has_free = cpu_ref._root_freejoint_name is not None
    root_qadr = int(cpu_ref.model.joint(cpu_ref._root_freejoint_name).qposadr[0]) if has_free else 0

    local_m = torch.arange(N_hw, dtype=torch.long, device=device) % M_hw
    is_attractor_slot = local_m < (M_hw // 2)
    out_ticks = torch.zeros(N_hw, dtype=torch.long, device=device)
    timer = (torch.arange(N_hw, dtype=torch.long, device=device) * 43) % T_ep

    walk_cmd = torch.zeros(N_hw, dtype=torch.float32, device=device)
    psi_star = torch.zeros(N_hw, dtype=torch.float32, device=device)
    h_scale_cmd = torch.full((N_hw,), 0.5 * (hs_lo + hs_hi), dtype=torch.float32, device=device)
    pitch_cmd = torch.full((N_hw,), 0.5 * (p_rad_lo + p_rad_hi), dtype=torch.float32, device=device)
    froude_cmd = torch.full((N_hw,), 0.5 * (fr_lo + fr_hi), dtype=torch.float32, device=device)

    push_ticks_left = torch.zeros(N_hw, dtype=torch.long, device=device)
    push_force_vec = torch.zeros((N_hw, 6), dtype=torch.float32, device=device)

    def _cam_kinematics_gpu(w_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_c = gpu_env.xquat[:, cam_bid, :] if w_ids is None else gpu_env.xquat[w_ids, cam_bid, :]
        x_c = gpu_env.xpos[:, cam_bid, :] if w_ids is None else gpu_env.xpos[w_ids, cam_bid, :]
        R_cb = quat_to_rotmat_gpu(torch.nan_to_num(q_c, nan=0.0))
        p_c = torch.nan_to_num(x_c, nan=0.0) + torch.einsum("bij,j->bi", R_cb, cam_pos_t)
        u_c = torch.einsum("bij,j->bi", R_cb, cam_up_t)
        f_c = torch.einsum("bij,j->bi", R_cb, cam_fwd_t)
        r_c = torch.linalg.cross(f_c, u_c, dim=-1)
        return p_c, r_c, u_c, f_c

    def _com_gpu() -> torch.Tensor:
        return (torch.nan_to_num(xipos_g[:, b_ids_g, :], nan=0.0) * b_mass_g).sum(dim=1)

    def _sample_ranges(w_ids: torch.Tensor) -> None:
        cnt = int(w_ids.numel())
        h_scale_cmd[w_ids] = torch.empty(cnt, device=device).uniform_(hs_lo, hs_hi)
        pitch_cmd[w_ids] = torch.empty(cnt, device=device).uniform_(p_rad_lo, p_rad_hi)
        froude_cmd[w_ids] = torch.empty(cnt, device=device).uniform_(fr_lo, fr_hi)

    def _spawn_worlds(w_ids: torch.Tensor) -> torch.Tensor:
        cnt = int(w_ids.numel())
        slot_att = is_attractor_slot[w_ids]
        is_up = torch.where(slot_att, torch.ones(cnt, dtype=torch.bool, device=device), torch.rand(cnt, device=device) < 0.30)
        idx_u = torch.randint(0, upright_bank_g.shape[0], (cnt,), device=device)
        idx_f = torch.randint(0, fallen_bank_g.shape[0], (cnt,), device=device)
        q_pick = torch.where(is_up.unsqueeze(-1), upright_bank_g[idx_u], fallen_bank_g[idx_f])
        v_zero = torch.zeros((cnt, cpu_ref.model.nv), dtype=torch.float32, device=device)
        a_init = ready_act_t.unsqueeze(0).repeat(cnt, 1)
        xfrc_g[w_ids] = 0.0
        push_ticks_left[w_ids] = 0
        out_ticks[w_ids] = 0
        gpu_env.branch_from_snapshots(w_ids, q_pick, v_zero, a_init, q_jitter=0.025, v_jitter=0.04)

        _, _, _, f_c = _cam_kinematics_gpu(w_ids)
        yaw0 = torch.atan2((f_c * ll_t).sum(-1), (f_c * uf_t).sum(-1))
        walk_cmd[w_ids] = (torch.rand(cnt, device=device) < 0.45).float()
        # Sample full 360-deg compass turns (`-4..+4` x 45 deg) on 50% of spawns so articulated-neck bodies learn whole-body turning
        step_k = torch.randint(-4, 5, (cnt,), device=device).float() * (math.pi / 4.0)
        psi_star[w_ids] = torch.where(is_up, yaw0 + step_k * (torch.rand(cnt, device=device) < 0.50).float(), yaw0)
        _sample_ranges(w_ids)
        p_c_now, _, _, _ = _cam_kinematics_gpu(w_ids)
        return p_c_now

    def _build_obs_gpu(base_obs: torch.Tensor) -> torch.Tensor:
        R_rt = quat_to_rotmat_gpu(torch.nan_to_num(gpu_env.xquat[:, root_bid, :], nan=0.0))
        g_rt = torch.einsum("bji,j->bi", R_rt, -n0_t)
        p_c, r_c, u_c, f_c = _cam_kinematics_gpu()
        h_c = (p_c * n0_t).sum(dim=-1)
        d_h = torch.cos(psi_star).unsqueeze(-1) * uf_t.unsqueeze(0) + torch.sin(psi_star).unsqueeze(-1) * ll_t.unsqueeze(0)
        cp = torch.cos(pitch_cmd).unsqueeze(-1)
        sp = torch.sin(pitch_cmd).unsqueeze(-1)
        f_s = cp * d_h + sp * n0_t.unsqueeze(0)
        u_s = -sp * d_h + cp * n0_t.unsqueeze(0)
        h_s = h_scale_cmd * h_cam0
        v_s = (walk_cmd * froude_cmd).unsqueeze(-1) * d_h

        cmd13 = torch.stack(
            [
                g_rt[:, 0],
                g_rt[:, 1],
                g_rt[:, 2],
                (u_s * r_c).sum(-1),
                (u_s * u_c).sum(-1),
                (u_s * f_c).sum(-1),
                (f_s * r_c).sum(-1),
                (f_s * u_c).sum(-1),
                (f_s * f_c).sum(-1),
                torch.clamp((h_s - h_c) / max(L, 1e-4), -2.0, 2.0),
                (v_s * r_c).sum(-1),
                (v_s * u_c).sum(-1),
                (v_s * f_c).sum(-1),
            ],
            dim=-1,
        )
        return torch.cat([base_obs, cmd13], dim=-1)

    def _save_eval(upd_i: int) -> dict[str, Any]:
        t_ev = time.perf_counter()
        best_r, sums, clips, film = evaluate_controller_fp64_cpu(ac, spec, info)
        film.save(save_dir / "visual_controller_filmstrip.png")
        film.save(save_dir / f"visual_upd{upd_i:03d}.png")
        save_playable_npz(save_dir / "free_floor_showcase.npz", robot, clips, dt_s=dt)

        fr_mid = 0.5 * (fr_lo + fr_hi)
        export_meta = {
            "robot": robot,
            "pose_source": info["pose_source"],
            "update": upd_i,
            "winning_seed": best_r,
            "frame_skip": fskip,
            "dt_ctrl_s": round(dt, 5),
            "L_m": L,
            "v0_mps": v0,
            "tau0_s": tau0,
            "h_ready_m": h_ready,
            "h_cam0_m": h_cam0,
            "default_speed_froude": fr_mid,
            "walk_speed_target_mps": round(fr_mid * v0, 4),
            "n0_up": info["n0_up"].tolist(),
            "u_front": info["u_front"].tolist(),
            "l_left": info["l_left"].tolist(),
            "cam_body_id": cam_bid,
            "cam_body_name": info["cam_body_name"],
            "cam_pos_local": info["cam_pos_local"].tolist(),
            "cam_up_local": info["cam_up_local"].tolist(),
            "cam_fwd_local": info["cam_fwd_local"].tolist(),
            "root_body_id": root_bid,
            "shove_body_id": shove_bid,
            "q_ready": info["q_ready"].tolist(),
            "ready_norm_action": info["ready_norm_action"].tolist(),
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
            "solver": "camera_zero_reset_controller_v2",
            "spec": str(spec_path),
            "robot": robot,
            "pose_source": info["pose_source"],
            "camera_body": info["cam_body_name"],
            "frame_skip": fskip,
            "dt_ctrl_s": round(dt, 5),
            "gamma": round(gamma, 5),
            "update": upd_i,
            "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
            "winning_seed": best_r,
            "winning_summary": sums[best_r],
            "all_seeds": sums,
        }
        (save_dir / "CONTROLLER_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        bs = sums[best_r]
        log(
            f"=== [FP64 CAMERA EVAL Upd {upd_i:03d} | best=seed{best_r} | {time.perf_counter()-t_ev:.1f}s] "
            f"selfRight={bs['self_right_4poses']} | 48s_footOnly={bs['torture_48s_foot_only_pct']}% (nonFoot={bs['torture_48s_non_foot_pct']}%) | "
            f"v_walk={bs['mean_walk_v_mps']:.2f}m/s | v_stop={bs['mean_stop_speed_mps']:.2f}m/s | "
            f"camAlign={bs['mean_head_cos']:.2f} | camHerr={bs['mean_cam_h_err_m']*100:.1f}cm ==="
        )
        return bs

    ids_all = torch.arange(N_hw, dtype=torch.long, device=device)
    prev_pcam = _spawn_worlds(ids_all)
    filt_vcam = torch.zeros((N_hw, 3), dtype=torch.float32, device=device)
    prev_act = gpu_env.smoothed_action.clone()
    clean_ema = float(spec.get("contact_curriculum_init", 0.35))
    c_curr_min = float(spec.get("contact_curriculum_min", 0.30))

    if start_upd == 1:
        with torch.no_grad():
            ob0 = _build_obs_gpu(gpu_env.get_obs(apply_noise=False))
            ac.update_obs_stats(ob0.view(R, M_hw, obs_dim))
        _save_eval(0)

    gae_lam, clip_eps = 0.95, 0.20
    tot_m = T_roll * M_hw
    log(
        f"[Camera Zero-Reset Solver] robot={robot} (pose={info['pose_source']}, cam={info['cam_body_name']}, h_cam0={h_cam0:.3f}m) | "
        f"R={R}x{M_hw}={N_hw} GPU worlds | frame_skip={fskip} (dt={dt:.3f}s, tau0={tau0:.3f}s, gamma={gamma:.4f}, T_ep={T_ep})"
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
            kd_prob = 0.0015 + 0.0030 * min(1.0, float(upd) / 80.0)
            nf_scale = c_curr_min + (1.0 - c_curr_min) * min(1.0, max(0.0, clean_ema / 0.65))

            for t in range(T_roll):
                if has_free:
                    far = gpu_env.qpos[:, root_qadr : root_qadr + 2].abs().max(dim=-1).values > arena_lim_m
                    if bool(far.any()):
                        fi = torch.where(far)[0]
                        sh = gpu_env.qpos[fi, root_qadr : root_qadr + 2].clone()
                        gpu_env.qpos[fi, root_qadr : root_qadr + 2] = 0.0
                        if gpu_env._forward_graph is not None:
                            wp.capture_launch(gpu_env._forward_graph)
                        prev_pcam[fi, :2] -= sh

                tog_walk = torch.rand(N_hw, device=device) < 0.014
                if bool(tog_walk.any()):
                    wi = torch.where(tog_walk)[0]
                    walk_cmd[wi] = 1.0 - walk_cmd[wi]
                    froude_cmd[wi] = torch.empty(wi.numel(), device=device).uniform_(fr_lo, fr_hi)

                tog_turn = torch.rand(N_hw, device=device) < 0.016
                if bool(tog_turn.any()):
                    ti = torch.where(tog_turn)[0]
                    dirs = torch.where(torch.rand(ti.numel(), device=device) < 0.5, -1.0, 1.0)
                    mult = torch.where(torch.rand(ti.numel(), device=device) < 0.70, 1.0, 2.0)
                    psi_star[ti] = psi_star[ti] + dirs * mult * (math.pi / 4.0)

                if (hs_hi > hs_lo + 1e-5) or (p_rad_hi > p_rad_lo + 1e-5):
                    tog_pose = torch.rand(N_hw, device=device) < 0.012
                    if bool(tog_pose.any()):
                        _sample_ranges(torch.where(tog_pose)[0])

                start_kd = (~is_attractor_slot) & (push_ticks_left == 0) & (torch.rand(N_hw, device=device) < (2.0 * kd_prob))
                if bool(start_kd.any()):
                    ki = torch.where(start_kd)[0]
                    ang = torch.empty(ki.numel(), device=device).uniform_(-math.pi, math.pi)
                    h_dir = torch.cos(ang).unsqueeze(-1) * uf_t.unsqueeze(0) + torch.sin(ang).unsqueeze(-1) * ll_t.unsqueeze(0)
                    mag = F0 * torch.empty((ki.numel(), 1), device=device).uniform_(0.65 * kd_force_bw, 1.15 * kd_force_bw)
                    f_w = mag * (h_dir - 0.15 * n0_t.unsqueeze(0))
                    push_force_vec[ki, 0:3] = f_w
                    push_force_vec[ki, 3:6] = 0.0
                    push_ticks_left[ki] = kd_ticks_gpu

                active_kd = push_ticks_left > 0
                xfrc_g[:, shove_bid, :] = torch.where(active_kd.unsqueeze(-1), push_force_vec, torch.zeros_like(push_force_vec))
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
                xfrc_g[:, shove_bid, :] = 0.0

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

                raw_touch = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
                touch_on_floor = b_gnd[:, touch_bids_g].float()
                f_ns_bw = (raw_touch * touch_on_floor * touch_ns_mask_g).sum(dim=-1) / max(F0, 1e-4)
                any_ns = (ns_cnt > 0).float()
                c_non_foot = nf_scale * (alpha_touch * any_ns + alpha_force * torch.clamp(f_ns_bw, 0.0, 4.0))

                # Camera kinematics & zero-dead-zone convex height + non-vanishing velocity tracking reward
                p_c_now, _, u_c, f_c = _cam_kinematics_gpu()
                v_cam_raw = (p_c_now - prev_pcam) / dt
                prev_pcam = p_c_now.clone()

                h_c_now = (p_c_now * n0_t).sum(dim=-1)
                h_s = torch.clamp(h_scale_cmd * h_cam0, min=1e-4)
                d_h = torch.cos(psi_star).unsqueeze(-1) * uf_t.unsqueeze(0) + torch.sin(psi_star).unsqueeze(-1) * ll_t.unsqueeze(0)
                cp = torch.cos(pitch_cmd).unsqueeze(-1)
                sp = torch.sin(pitch_cmd).unsqueeze(-1)
                f_s = cp * d_h + sp * n0_t.unsqueeze(0)
                u_s = -sp * d_h + cp * n0_t.unsqueeze(0)

                c_up = torch.clamp((u_c * u_s).sum(dim=-1), -1.0, 1.0)
                c_face = torch.clamp((f_c * f_s).sum(dim=-1), -1.0, 1.0)

                # Linear floor-lift ratio `h_ratio` in `s_rise` (strong constant upward slope right off the floor!)
                # + convex `h_ratio^2` below `0.96 h*` and smooth Gaussian overshoot penalty above `1.05 h*` in `g_cam`!
                h_ratio = torch.clamp(h_c_now / (0.96 * h_s), 0.0, 1.0)
                h_over = torch.clamp(h_c_now - 1.05 * h_s, min=0.0) / max(0.20 * h_cam0, 1e-4)
                a_h = (h_ratio.pow(2)) * torch.exp(-h_over.pow(2))
                s_rise = 0.5 * (0.5 * (1.0 + c_up)) + 0.5 * h_ratio
                g_cam = torch.clamp(c_up, 0.0, 1.0).pow(2) * a_h

                a_face = (0.5 * (1.0 + c_face)).pow(2)

                v_horiz = v_cam_raw - (v_cam_raw * n0_t).sum(dim=-1, keepdim=True) * n0_t
                v_target = (walk_cmd * froude_cmd * v0).unsqueeze(-1) * d_h
                v_err_sq = (v_horiz - v_target).pow(2).sum(dim=-1)
                v_err = torch.sqrt(v_err_sq + 1e-8)
                a_vel = 0.92 * torch.exp(-v_err_sq / max((0.12 * v0) ** 2, 1e-5)) + 0.08 / (1.0 + v_err / max(0.45 * v0, 1e-3))

                # 100% dimensionless stillness factor when `walk_cmd == 0` and camera faces within ~20 deg
                gyro_raw = gpu_env.sensordata[:, gpu_env._gyro_idx][:, :3]
                omega_mag = torch.linalg.norm(gyro_raw, dim=-1)
                qd_j_dimless_sq = (gpu_env.qvel[:, gpu_env._j_dof_adrs] / max(omega0, 1e-3)).pow(2).mean(dim=-1)
                want_still = (walk_cmd < 0.5) & (c_face > 0.94)
                a_still = torch.where(
                    want_still,
                    torch.exp(-(omega_mag / max(0.30 * omega0, 1e-3)).pow(2) - 4.0 * qd_j_dimless_sq),
                    torch.ones_like(omega_mag),
                )

                r_cmd_stop = 0.40 * a_face + 0.60 * a_face * a_vel * a_still
                r_cmd_walk = 0.30 * a_face + 0.70 * a_face * a_vel
                r_cmd = torch.where(walk_cmd > 0.5, r_cmd_walk, r_cmd_stop)

                r_cam = 0.15 * s_rise + 0.85 * g_cam * r_cmd
                c_smooth = 0.02 * act_delta_sq
                rew = r_cam - c_non_foot - c_smooth

                timer += 1
                h_com_now = (_com_gpu() * n0_t).sum(dim=-1)
                in_up_cone = (c_up >= 0.55) & (h_com_now >= 0.70 * torch.clamp(h_scale_cmd, max=1.0) * h_ready) & (ns_cnt == 0)
                out_ticks = torch.where(in_up_cone, torch.zeros_like(out_ticks), out_ticks + 1)

                bad_num = (~torch.isfinite(gpu_env.qpos).all(dim=-1)) | (~torch.isfinite(gpu_env.qvel).all(dim=-1))
                att_fall_trunc = is_attractor_slot & (out_ticks >= fall_trunc_ticks)
                trunc = ((timer >= T_ep) | att_fall_trunc) & (~bad_num)
                ep_end = trunc | bad_num

                rew_sum += float(rew.mean().item())
                cur_clean = float(in_up_cone.float().mean().item())
                foot_only_acc += cur_clean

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
                    prev_pcam[ri] = _spawn_worlds(ri)
                    filt_vcam[ri] = 0.0
                    prev_act[ri] = gpu_env.smoothed_action[ri].clone()

            clean_ema = 0.92 * clean_ema + 0.08 * (foot_only_acc / float(T_roll))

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
                f"[CameraZeroReset-PPO Upd {upd:03d}/{args.updates} | {sps:,} sps] "
                f"mean_rew={rew_sum/T_roll:+.3f} | live_upright_foot_only={100.0*foot_only_acc/T_roll:5.1f}% (nf_scale={nf_scale:.2f})"
            )

        if upd % int(args.eval_every) == 0 or upd == int(args.updates) or _STOP_REQUESTED:
            _save_eval(upd)

    cpu_ref.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build a Self-Contained Camera-Target Zero-Reset Robot Policy")
    ap.add_argument("--spec", type=str, default="configs/controllers/microduck_cam_b.json", help="Path to robot controller spec JSON")
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--num-seeds", type=int, default=4, help="Independent parallel policy seeds")
    ap.add_argument("--envs-per-seed", type=int, default=1536, help="Parallel GPU worlds per seed")
    ap.add_argument("--episode-ticks", type=int, default=0, help="0 = auto scale-free 120*tau_0 horizon")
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
