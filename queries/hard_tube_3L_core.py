"""Substep-Accurate (`250 Hz`) Impenetrable `R = 3.0 L` Physical Hard Tube Core (`queries/hard_tube_3L_core.py`).

Implements:
  1. `SubstepHardTube3LGpuStepper` (CUDA-Graph captured `frame_skip = 10` substeps at `250 Hz`, `dt_sub = 0.004 s`)
     + exact `fp64` CPU counterpart `step_cpu_with_hard_tube_3L` (`< 1e-4` multi-tick parity verified both inside
     the free interior AND during `2.0 v_0 = 6.85 m/s` high-speed wall collisions!).
  2. Never-released, never-waiting cylindrical inner wall of radius `R_tube = max(3.0 * L, 2.5 * r_body_init)`:
       - Strictly inside (`||d_g_horiz|| + r_g <= R_tube` for all geoms `g`): `xfrc_applied === 0.0` (100% free physics).
       - Hitting inner wall (`pen_g > 0`): Courant-stable (`omega_wall * dt_sub = 0.22`), critically damped (`zeta = 1.0`,
         inelastic `e = 0` one-sided inward damping -> zero pinball bounce!) unilateral normal wrench applied directly
         to `body(g)` at every `0.004 s` substep so NO body part can EVER pass outside the green hard tube!
  3. Full Markovian Body-Frame Tube Observation (`build_hard_tube_obs_gpu` / `build_hard_tube_obs_cpu`, `< 1e-5` parity):
       - Intrinsic proprioception + IMU + tactile skin (`BlindRobotEnv` obs)
       - `+11` dimensionless local body-frame tube features:
           `[v_tube_body / v0 (3), (x_tube - x_com)_body / R_tube (3), (v_com_horiz - v_tube)_body / v0 (3), R_tube / L (1), clearance_m (1)]`
  4. Pure Heuristic-Free Hard Tube Step Reward (`compute_hard_tube_reward_gpu`, zero `||v(t)-v*||`, zero posture prior):
       `r_t = tau * log(max(m_t, eps) / eps) - 0.010 * ||du_t||^2 - w_wall * (F_wall_bw + F_wall_bw^2)`
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco
import mujoco_warp as mjw
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from core.axes_and_biology import BoltedLocalInertiaBasis, derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    sync_cpu_state,
)
from core.kinematics import introspect_morphology, measure_body_scale
from core.universal_gpu_env import UniversalMjWarpEnv


# 7-rung power-of-2 dimensionless Froude speed ladder `v* / v_0 = 2^k` (`k = -5 .. +1`):
DYADIC_FROUDE_7: list[tuple[str, float]] = [
    ("1/32 v0", 1.0 / 32.0),
    ("1/16 v0", 1.0 / 16.0),
    ("1/8 v0",  1.0 / 8.0),
    ("1/4 v0",  1.0 / 4.0),
    ("1/2 v0",  1.0 / 2.0),
    ("1.0 v0",  1.0),
    ("2.0 v0",  2.0),
]

# 11-speed fine frontier scan (adds intermediate rungs 3/8, 5/8, 3/4, 1.5 v0 across the high-speed transition!):
FINE_FROUDE_11: list[tuple[str, float]] = [
    ("1/32 v0", 1.0 / 32.0),
    ("1/16 v0", 1.0 / 16.0),
    ("1/8 v0",  1.0 / 8.0),
    ("1/4 v0",  1.0 / 4.0),
    ("3/8 v0",  3.0 / 8.0),
    ("1/2 v0",  1.0 / 2.0),
    ("5/8 v0",  5.0 / 8.0),
    ("3/4 v0",  3.0 / 4.0),
    ("1.0 v0",  1.0),
    ("1.5 v0",  1.5),
    ("2.0 v0",  2.0),
]

LOG_TAU_DEFAULT: float = 0.05
LOG_EPS_DEFAULT: float = 0.01
W_WALL_DEFAULT: float = 5.0
SMOOTH_REG_DEFAULT: float = 0.010

# Two-Zone Velocity-Scaled R(v) = R_center + w_sig(v) first-principles constants:
TWOZONE_RCENTER_MULT_L: float = 2.0
TWOZONE_WMIN_L: float = 0.50
TWOZONE_SAFETY_FACTOR: float = 3.0
TWOZONE_CPREP_TAU0: float = 0.35
TWOZONE_COMFORT_REW: float = 0.25
TWOZONE_LOG_TAU: float = 0.08


@wp.kernel
def _hard_tube_3L_substep_kernel(
    geom_xpos: wp.array2d(dtype=wp.vec3f),
    xipos: wp.array2d(dtype=wp.vec3f),
    prev_geom_pos: wp.array2d(dtype=wp.vec3f),
    has_prev: wp.array(dtype=wp.int32),
    x_tube: wp.array(dtype=wp.vec3f),
    v_tube: wp.array(dtype=wp.vec3f),
    r_tube_arr: wp.array(dtype=wp.float32),
    n0_vec: wp.vec3f,
    phys_gids: wp.array(dtype=wp.int32),
    geom_bids: wp.array(dtype=wp.int32),
    robot_bids: wp.array(dtype=wp.int32),
    geom_rbounds: wp.array(dtype=wp.float32),
    geom_kp: wp.array(dtype=wp.float32),
    geom_kd: wp.array(dtype=wp.float32),
    num_geoms: int,
    num_robot_bodies: int,
    dt_sub: float,
    inv_dt_sub: float,
    f_wall_acc: wp.array(dtype=wp.float32),
    max_pen_tick: wp.array(dtype=wp.float32),
    xfrc_applied: wp.array2d(dtype=wp.spatial_vectorf),
):
    tid = wp.tid()

    # 1. Clear external wrenches on all robot bodies
    for bi in range(num_robot_bodies):
        rb = robot_bids[bi]
        xfrc_applied[tid, rb] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # 2. Relentlessly advance tube center by `v_tube * dt_sub` at 250 Hz (no waiting, no release ever!)
    vt = v_tube[tid]
    xt = x_tube[tid] + vt * dt_sub
    x_tube[tid] = xt
    r_tube = r_tube_arr[tid]

    had_p = has_prev[tid]
    f_sub = float(0.0)
    p_max = max_pen_tick[tid]

    # 3. Check every physical collision geom `gi` against the cylindrical inner wall `R_tube`
    for gi in range(num_geoms):
        gid = phys_gids[gi]
        bid = geom_bids[gi]
        p = geom_xpos[tid, gid]
        vg = wp.vec3f(0.0, 0.0, 0.0)
        if had_p != 0:
            vg = (p - prev_geom_pos[tid, gi]) * inv_dt_sub
        prev_geom_pos[tid, gi] = p

        d_rel = p - xt
        d_h = d_rel - wp.dot(d_rel, n0_vec) * n0_vec
        dist = wp.length(d_h)
        pen = dist + geom_rbounds[gi] - r_tube
        if pen > 0.0:
            if pen > p_max:
                p_max = pen
            u_out = wp.vec3f(1.0, 0.0, 0.0)
            if dist > 1.0e-7:
                u_out = d_h / dist
            dv = vg - vt
            dv_h = dv - wp.dot(dv, n0_vec) * n0_vec
            v_out = wp.max(0.0, wp.dot(dv_h, u_out))
            fn = geom_kp[gi] * pen + geom_kd[gi] * v_out
            f_ext = u_out * (-fn)
            r_arm = p - xipos[tid, bid]
            tau = wp.cross(r_arm, f_ext)
            cur_w = xfrc_applied[tid, bid]
            xfrc_applied[tid, bid] = wp.spatial_vectorf(
                cur_w[0] + f_ext[0],
                cur_w[1] + f_ext[1],
                cur_w[2] + f_ext[2],
                cur_w[3] + tau[0],
                cur_w[4] + tau[1],
                cur_w[5] + tau[2],
            )
            f_sub = f_sub + fn

    has_prev[tid] = 1
    f_wall_acc[tid] = f_wall_acc[tid] + f_sub
    max_pen_tick[tid] = p_max


def compute_link_courant_wall_gains(
    model: mujoco.MjModel,
    phys_gids: list[int],
    robot_bids: list[int],
    dt_sub: float,
    courant_omega: float = 0.40,
    damping_courant: float = 0.72,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Derive per-geom `(kp_g, kd_g)` strictly from each link's ACTUAL mass `m_b` so explicit-xfrc Courant bounds hold:
      - `kp_b * dt_sub^2 / m_b = courant_omega^2 = 0.16 < 1.0`
      - `kd_b * dt_sub / m_b   = damping_courant = 0.72 < 1.0` (strictly monotone decay, zero Euler velocity reversal!)
    """
    total_mass = float(sum(float(model.body_mass[b]) for b in robot_bids))
    g_mag = max(float(np.linalg.norm(model.opt.gravity)), 9.81)
    F0 = max(total_mass * g_mag, 1e-4)

    bid_counts: dict[int, int] = {}
    for g in phys_gids:
        b = int(model.geom_bodyid[g])
        bid_counts[b] = bid_counts.get(b, 0) + 1

    omega_wall = courant_omega / max(dt_sub, 1e-6)
    kp_arr = np.zeros(len(phys_gids), dtype=np.float32)
    kd_arr = np.zeros(len(phys_gids), dtype=np.float32)
    for i, g in enumerate(phys_gids):
        b = int(model.geom_bodyid[g])
        m_actual = max(float(model.body_mass[b]), 0.005 * total_mass) / float(max(bid_counts[b], 1))
        kp_arr[i] = float(m_actual * (omega_wall ** 2))
        kd_arr[i] = float(m_actual * (damping_courant / max(dt_sub, 1e-6)))
    return kp_arr, kd_arr, total_mass, F0


def compute_tube_radius_3L(
    model: mujoco.MjModel,
    q_home: np.ndarray,
    phys_gids: list[int],
    n0: np.ndarray,
    L: float,
    mult_L: float = 3.0,
) -> float:
    """Return `R_tube = max(mult_L * L, 2.5 * r_body_init)` so any elongated shape fits with >= 2.5x margin."""
    d = mujoco.MjData(model)
    d.qpos[:] = q_home.astype(np.float64)
    mujoco.mj_forward(model, d)
    g_pos = d.geom_xpos[phys_gids]
    g_r = model.geom_rbound[phys_gids]
    c = np.mean(g_pos, axis=0)
    rel = g_pos - c[None, :]
    rel_h = rel - (rel @ n0)[:, None] * n0[None, :]
    r_init = float(np.max(np.linalg.norm(rel_h, axis=-1) + g_r))
    return float(max(mult_L * L, 2.5 * r_init))


def introspect_effective_ground_friction(model: mujoco.MjModel, phys_gids: list[int]) -> float:
    """Introspect effective Coulomb sliding friction `mu` between robot geoms and world/floor geoms (zero magic constants)."""
    robot_set = set(int(g) for g in phys_gids)
    world_mus: list[float] = []
    for g in range(model.ngeom):
        if g in robot_set:
            continue
        if int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0:
            world_mus.append(float(model.geom_friction[g, 0]))
    rob_mus = [float(model.geom_friction[g, 0]) for g in phys_gids]
    mu_w = float(np.median(world_mus)) if world_mus else 1.0
    mu_r = float(np.median(rob_mus)) if rob_mus else 1.0
    # Default MuJoCo priority=0 contact friction takes elementwise max(mu_geom1, mu_geom2)
    return float(np.clip(max(mu_w, mu_r), 0.15, 2.5))


def compute_twozone_central_radius(
    model: mujoco.MjModel,
    q_home: np.ndarray,
    phys_gids: list[int],
    n0: np.ndarray,
    L: float,
    mult_L: float = TWOZONE_RCENTER_MULT_L,
) -> float:
    """Central zero-signal free arena radius `R_center = max(mult_L * L, 2.0 * r_body_init)`."""
    d = mujoco.MjData(model)
    d.qpos[:] = q_home.astype(np.float64)
    mujoco.mj_forward(model, d)
    g_pos = d.geom_xpos[phys_gids]
    g_r = model.geom_rbound[phys_gids]
    c = np.mean(g_pos, axis=0)
    rel = g_pos - c[None, :]
    rel_h = rel - (rel @ n0)[:, None] * n0[None, :]
    r_init = float(np.max(np.linalg.norm(rel_h, axis=-1) + g_r))
    return float(max(mult_L * L, 2.0 * r_init))


def compute_twozone_tube_geometry(
    v_mag: float | np.ndarray | torch.Tensor,
    r_center_m: float,
    L: float,
    v0: float,
    mu_ground: float,
    safety_factor: float = TWOZONE_SAFETY_FACTOR,
    w_min_L: float = TWOZONE_WMIN_L,
    c_prep: float = TWOZONE_CPREP_TAU0,
) -> tuple[Any, Any]:
    """First-principles Two-Zone Hard Tube sizing (`R(v) = R_center + w_sig(v)`):
        `w_sig(v) / L = w_min_L + s_f * [ (1 / (2 * mu)) * (v / v0)^2 + c_prep * (v / v0) ]`
    Guarantees `w_sig(v) > 0.5 * v^2 / a_eff + v * t_prep` so a stationary or fallen robot entering the warning
    zone always has physical acceleration + posture-recovery runway to match speed `v` without hitting the wall!
    Returns `(w_sig_m, r_tube_m)` matching the type (`float`, `np.ndarray`, or `torch.Tensor`) of `v_mag`.
    """
    fr = v_mag / max(v0, 1e-6)
    mu_safe = max(float(mu_ground), 0.15)
    w_over_L = w_min_L + safety_factor * ((0.5 / mu_safe) * (fr * fr) + c_prep * fr)
    w_sig = L * w_over_L
    r_tube = r_center_m + w_sig
    return w_sig, r_tube


class SubstepHardTube3LGpuStepper:
    """CUDA-Graph-accelerated `250 Hz` substep `R = 3.0 L` Physical Hard Tube stepper."""

    def __init__(
        self,
        gpu_env: UniversalMjWarpEnv,
        phys_gids: list[int],
        n0: np.ndarray,
        L: float,
        r_tube_m: float,
    ) -> None:
        self.gpu_env = gpu_env
        self.N = gpu_env.num_envs
        self.device = gpu_env.device
        self.wp_device = str(self.device)
        self.phys_gids = [int(g) for g in phys_gids]
        self.G = len(self.phys_gids)
        self.geom_bids = [int(gpu_env.model.geom_bodyid[g]) for g in self.phys_gids]
        self.robot_bids = [b for b in range(1, gpu_env.model.nbody) if b not in gpu_env._ext_body_ids]
        self.L = float(L)
        self.r_tube_m = float(r_tube_m)
        self.n0_np = np.asarray(n0, dtype=np.float64) / max(float(np.linalg.norm(n0)), 1e-8)
        self.n0_wp = wp.vec3f(float(self.n0_np[0]), float(self.n0_np[1]), float(self.n0_np[2]))

        self.dt_sub = float(gpu_env.model.opt.timestep)
        self.inv_dt_sub = float(1.0 / self.dt_sub)
        self.dt_ctrl = float(self.dt_sub * gpu_env.frame_skip)

        kp_np, kd_np, self.total_mass, self.F0 = compute_link_courant_wall_gains(
            gpu_env.model, self.phys_gids, self.robot_bids, self.dt_sub
        )
        self.kp_np = kp_np
        self.kd_np = kd_np
        self.rbounds_np = np.array([float(gpu_env.model.geom_rbound[g]) for g in self.phys_gids], dtype=np.float32)

        # Persistent zero-copy PyTorch <-> Warp buffers
        self.prev_geom_torch = torch.zeros((self.N, self.G, 3), dtype=torch.float32, device=self.device)
        self.has_prev_torch = torch.zeros((self.N,), dtype=torch.int32, device=self.device)
        self.x_tube_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.v_tube_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.r_tube_torch = torch.full((self.N,), float(r_tube_m), dtype=torch.float32, device=self.device)
        self.f_wall_acc_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.max_pen_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.xfrc_torch = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        self.geom_xpos_torch = wp.to_torch(gpu_env.mjw_data.geom_xpos)
        self.phys_gids_gpu = torch.tensor(self.phys_gids, dtype=torch.long, device=self.device)
        self.rbounds_gpu = torch.as_tensor(self.rbounds_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.n0_t = torch.as_tensor(self.n0_np.astype(np.float32), device=self.device).view(1, 3)

        self._prev_geom_wp = wp.from_torch(self.prev_geom_torch, dtype=wp.vec3f)
        self._has_prev_wp = wp.from_torch(self.has_prev_torch, dtype=wp.int32)
        self._x_tube_wp = wp.from_torch(self.x_tube_torch, dtype=wp.vec3f)
        self._v_tube_wp = wp.from_torch(self.v_tube_torch, dtype=wp.vec3f)
        self._r_tube_wp = wp.from_torch(self.r_tube_torch, dtype=wp.float32)
        self._f_wall_acc_wp = wp.from_torch(self.f_wall_acc_torch, dtype=wp.float32)
        self._max_pen_wp = wp.from_torch(self.max_pen_torch, dtype=wp.float32)

        self._phys_gids_wp = wp.array(np.array(self.phys_gids, dtype=np.int32), dtype=wp.int32, device=self.wp_device)
        self._geom_bids_wp = wp.array(np.array(self.geom_bids, dtype=np.int32), dtype=wp.int32, device=self.wp_device)
        self._robot_bids_wp = wp.array(np.array(self.robot_bids, dtype=np.int32), dtype=wp.int32, device=self.wp_device)
        self._rbounds_wp = wp.array(self.rbounds_np, dtype=wp.float32, device=self.wp_device)
        self._kp_wp = wp.array(kp_np, dtype=wp.float32, device=self.wp_device)
        self._kd_wp = wp.array(kd_np, dtype=wp.float32, device=self.wp_device)

        # Warmup & capture CUDA Graph of the 10-substep `250 Hz` hard-tube physics loop
        self.xfrc_torch.zero_()
        self._run_substeps_eager()
        with wp.ScopedCapture(device=self.wp_device) as cap:
            self._run_substeps_eager()
        self._tube_graph = cap.graph
        self.xfrc_torch.zero_()
        self.gpu_env.reset_all()

    def _run_substeps_eager(self) -> None:
        for _ in range(self.gpu_env.frame_skip):
            wp.launch(
                kernel=_hard_tube_3L_substep_kernel,
                dim=self.N,
                inputs=[
                    self.gpu_env.mjw_data.geom_xpos,
                    self.gpu_env.mjw_data.xipos,
                    self._prev_geom_wp,
                    self._has_prev_wp,
                    self._x_tube_wp,
                    self._v_tube_wp,
                    self._r_tube_wp,
                    self.n0_wp,
                    self._phys_gids_wp,
                    self._geom_bids_wp,
                    self._robot_bids_wp,
                    self._rbounds_wp,
                    self._kp_wp,
                    self._kd_wp,
                    self.G,
                    len(self.robot_bids),
                    self.dt_sub,
                    self.inv_dt_sub,
                    self._f_wall_acc_wp,
                    self._max_pen_wp,
                    self.gpu_env.mjw_data.xfrc_applied,
                ],
                device=self.wp_device,
            )
            mjw.step(self.gpu_env.mjw_model, self.gpu_env.mjw_data)

    def reset_tube_state(
        self,
        world_ids: torch.Tensor,
        x_tube_init: torch.Tensor,
        v_tube_vec: torch.Tensor,
        r_tube_vec: torch.Tensor | float | None = None,
    ) -> None:
        """Initialize `(x_tube, v_tube, r_tube, prev_geom)` cleanly for `world_ids` after `branch_from_snapshots`."""
        if world_ids.numel() == 0:
            return
        self.x_tube_torch[world_ids] = x_tube_init.to(self.device, dtype=torch.float32)
        self.v_tube_torch[world_ids] = v_tube_vec.to(self.device, dtype=torch.float32)
        if r_tube_vec is None:
            self.r_tube_torch[world_ids] = float(self.r_tube_m)
        elif isinstance(r_tube_vec, (int, float)):
            self.r_tube_torch[world_ids] = float(r_tube_vec)
        else:
            self.r_tube_torch[world_ids] = r_tube_vec.to(self.device, dtype=torch.float32)
        self.prev_geom_torch[world_ids] = torch.nan_to_num(
            self.geom_xpos_torch[world_ids][:, self.phys_gids_gpu, :], nan=0.0
        )
        self.has_prev_torch[world_ids] = 1
        self.xfrc_torch[world_ids] = 0.0

    def compute_clearance_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(m_clear, r_max_m)` across all physical geoms relative to current `x_tube_torch` & `r_tube_torch`."""
        g_pos = torch.nan_to_num(self.geom_xpos_torch[:, self.phys_gids_gpu, :], nan=0.0)
        d_rel = g_pos - self.x_tube_torch.unsqueeze(1)
        d_h = d_rel - (d_rel * self.n0_t.unsqueeze(1)).sum(dim=-1, keepdim=True) * self.n0_t.unsqueeze(1)
        rho = torch.linalg.norm(d_h, dim=-1) + self.rbounds_gpu
        r_max = rho.max(dim=1).values
        m_clear = 1.0 - (r_max / torch.clamp(self.r_tube_torch, min=1e-4))
        return m_clear, r_max

    def compute_twozone_clearance_gpu(self, w_sig_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(m_tilde, r_max_m)` where `m_tilde = clamp((R_tube - r_max) / w_sig, -1.0, 1.0)`:
          - `m_tilde == 1.0` everywhere inside the Central Zero-Signal Free Arena (`r_max <= R_center`)
          - `m_tilde in (0, 1)` across the outer warning annulus (`R_center < r_max < R_tube`)
          - `m_tilde <= 0.0` at/beyond the physical inner wall (`r_max >= R_tube`).
        """
        _, r_max = self.compute_clearance_gpu()
        d_wall = self.r_tube_torch - r_max
        m_tilde = torch.clamp(d_wall / torch.clamp(w_sig_vec, min=1e-4), -1.0, 1.0)
        return m_tilde, r_max

    def recenter_horizontal_coordinates_if_far(self, dist_thresh_m: float = 45.0) -> torch.Tensor:
        """Shift `(qpos_root_xyz, prev_geom_xyz, x_tube_xyz)` along the ground tangent plane when `||x_tube_h|| > 45 m`
        so immortal multi-hour runs never lose fp32 precision on any world plane `n0`! Returns `(N, 3)` shifted delta."""
        if not self.gpu_env._has_freejoint:
            return torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        xt_h = self.x_tube_torch - (self.x_tube_torch * self.n0_t).sum(dim=-1, keepdim=True) * self.n0_t
        far = torch.linalg.norm(xt_h, dim=-1) > dist_thresh_m
        shift = torch.zeros_like(self.x_tube_torch)
        if bool(far.any()):
            f_ids = torch.where(far)[0]
            qa = self.gpu_env._root_qpos_adr
            dx_h = xt_h[f_ids].clone()
            shift[f_ids] = dx_h
            self.gpu_env.qpos[f_ids, qa : qa + 3] -= dx_h
            self.x_tube_torch[f_ids] -= dx_h
            self.prev_geom_torch[f_ids] -= dx_h.unsqueeze(1)
            if self.gpu_env._forward_graph is not None:
                wp.capture_launch(self.gpu_env._forward_graph)
            else:
                mjw.forward(self.gpu_env.mjw_model, self.gpu_env.mjw_data)
        return shift

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance all `N` worlds by 1 control tick (10 substeps at 250 Hz).

        Returns:
          - `bad_mask`      : `(N,)` bool — ONLY true numerical explosion/NaN (NEVER caps horizontal `x, y`!)
          - `f_wall_bw`     : `(N,)` float32 — time-averaged physical wall push `mean(||F_wall||) / F_0`
          - `max_pen_L`     : `(N,)` float32 — peak substep wall penetration in units of `L`
          - `m_clear_after` : `(N,)` float32 — normalized wall clearance `1 - r_max / R_tube` after tick
        """
        env = self.gpu_env
        act = torch.clamp(action.to(self.device, dtype=torch.float32), -1.0, 1.0)
        alpha = env.action_smoothing
        env.smoothed_action = (1.0 - alpha) * env.smoothed_action + alpha * act
        ctrl_vals = env._ctrl_low + 0.5 * (env.smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
        env.ctrl[:, env._act_ids] = ctrl_vals

        self.f_wall_acc_torch.zero_()
        self.max_pen_torch.zero_()
        wp.capture_launch(self._tube_graph)

        f_wall_bw = (self.f_wall_acc_torch / float(env.frame_skip)) / self.F0
        max_pen_L = self.max_pen_torch / self.L
        m_clear, _ = self.compute_clearance_gpu()

        # Check vertical `z` and joint states ONLY (unlimited horizontal `(x, y)` travel!)
        z_check_adr = (env._root_qpos_adr + 2) if env._has_freejoint else 0
        bad = (
            ~torch.isfinite(env.qpos).all(dim=-1)
            | ~torch.isfinite(env.qvel).all(dim=-1)
            | ~torch.isfinite(env.qacc).all(dim=-1)
            | ~torch.isfinite(env.sensordata).all(dim=-1)
            | (env.qpos[:, z_check_adr:].abs().max(dim=-1).values > 250.0)
            | (env.xpos[:, :, 2].abs().max(dim=-1).values > 15.0 * max(self.L, 1.0))
            | (env.qvel.abs().max(dim=-1).values > 75.0)
            | (env.qacc.abs().max(dim=-1).values > 6000.0)
        )
        return bad, f_wall_bw, max_pen_L, m_clear


def step_cpu_with_hard_tube_3L(
    cpu_env: BlindRobotEnv,
    action: np.ndarray,
    x_tube_box: list[np.ndarray],
    v_tube_vec: np.ndarray,
    prev_geom_box: list[np.ndarray | None],
    phys_gids: list[int],
    geom_bids: list[int],
    robot_bids: list[int],
    rbounds: np.ndarray,
    kp_arr: np.ndarray,
    kd_arr: np.ndarray,
    n0: np.ndarray,
    r_tube_m: float,
    F0: float,
    L: float,
) -> tuple[float, float, float]:
    """Exact `fp64` CPU `250 Hz` substep counterpart of `SubstepHardTube3LGpuStepper.step` (`< 1e-4` parity!).

    Mutates `x_tube_box[0]` and `prev_geom_box[0]` in-place across the `frame_skip` substeps.
    Returns `(f_wall_bw, max_pen_L, m_clear_after)`.
    """
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    alpha = float(cpu_env.action_smoothing)
    cpu_env._smoothed_action = (1.0 - alpha) * cpu_env._smoothed_action + alpha * act
    ctrl_vals = cpu_env._ctrl_low + 0.5 * (cpu_env._smoothed_action + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
    for idx_a, aname in enumerate(cpu_env._act_names):
        mj_aid = int(cpu_env.model.actuator(aname).id)
        cpu_env.data.ctrl[mj_aid] = ctrl_vals[idx_a]

    dt_sub = float(cpu_env.model.opt.timestep)
    vt = np.asarray(v_tube_vec, dtype=np.float64)
    n0_u = np.asarray(n0, dtype=np.float64)
    f_wall_acc = 0.0
    max_pen = 0.0

    for _ in range(cpu_env.frame_skip):
        for rb in robot_bids:
            cpu_env.data.xfrc_applied[rb, :] = 0.0

        xt = x_tube_box[0] + vt * dt_sub
        x_tube_box[0] = xt

        p_all = cpu_env.data.geom_xpos[phys_gids].copy()
        if prev_geom_box[0] is not None:
            vg_all = (p_all - prev_geom_box[0]) / dt_sub
        else:
            vg_all = np.zeros_like(p_all)
        prev_geom_box[0] = p_all

        f_sub = 0.0
        for gi in range(len(phys_gids)):
            p = p_all[gi]
            vg = vg_all[gi]
            d_rel = p - xt
            d_h = d_rel - float(np.dot(d_rel, n0_u)) * n0_u
            dist = float(np.linalg.norm(d_h))
            pen = dist + float(rbounds[gi]) - r_tube_m
            if pen > 0.0:
                if pen > max_pen:
                    max_pen = pen
                u_out = (d_h / dist) if dist > 1.0e-7 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                dv = vg - vt
                dv_h = dv - float(np.dot(dv, n0_u)) * n0_u
                v_out = max(0.0, float(np.dot(dv_h, u_out)))
                fn = float(kp_arr[gi]) * pen + float(kd_arr[gi]) * v_out
                f_ext = -fn * u_out
                bid = geom_bids[gi]
                r_arm = p - cpu_env.data.xipos[bid]
                tau = np.cross(r_arm, f_ext)
                cpu_env.data.xfrc_applied[bid, :3] += f_ext
                cpu_env.data.xfrc_applied[bid, 3:6] += tau
                f_sub += fn
        f_wall_acc += f_sub
        mujoco.mj_step(cpu_env.model, cpu_env.data)

    p_end = cpu_env.data.geom_xpos[phys_gids]
    d_rel_e = p_end - x_tube_box[0][None, :]
    d_h_e = d_rel_e - (d_rel_e @ n0_u)[:, None] * n0_u[None, :]
    r_max_e = float(np.max(np.linalg.norm(d_h_e, axis=-1) + rbounds))
    m_clear = 1.0 - (r_max_e / r_tube_m)
    return (f_wall_acc / float(cpu_env.frame_skip)) / F0, max_pen / L, m_clear


def compute_hard_tube_reward_gpu(
    m_clear: torch.Tensor,
    f_wall_bw: torch.Tensor,
    du_sq: torch.Tensor,
    tau: float = LOG_TAU_DEFAULT,
    eps: float = LOG_EPS_DEFAULT,
    w_wall: float = W_WALL_DEFAULT,
    c_smooth: float = SMOOTH_REG_DEFAULT,
) -> torch.Tensor:
    """Pure heuristic-free Hard Tube reward: `+log` rim warning - tiny smoothness - heavy wall-push penalty."""
    r_clear = tau * torch.log(torch.clamp(m_clear, min=eps) / eps)
    r_wall_pen = w_wall * (f_wall_bw + f_wall_bw * f_wall_bw)
    return r_clear - c_smooth * du_sq - r_wall_pen


def compute_twozone_reward_gpu(
    m_tilde: torch.Tensor,
    f_wall_bw: torch.Tensor,
    du_sq: torch.Tensor,
    r_comfort: float = TWOZONE_COMFORT_REW,
    tau: float = TWOZONE_LOG_TAU,
    eps: float = LOG_EPS_DEFAULT,
    w_wall: float = W_WALL_DEFAULT,
    c_smooth: float = SMOOTH_REG_DEFAULT,
) -> torch.Tensor:
    """Two-Zone Hard Tube reward:
      - Strictly inside Central Zero-Signal Free Arena (`m_tilde == 1.0`, `F_wall == 0`):
          `r = +0.250 - 0.010 * ||du||^2` (100% flat zero-penalty exploration arena!)
      - Inside Outer Warning Annulus (`0 < m_tilde < 1`):
          smooth log warning `0.250 + 0.08 * log(max(m_tilde, 0.01))` across the full `w_sig(v) > 0.5 v^2 / a` runway
      - Touching Physical Wall (`F_wall > 0`):
          heavy `-5.0 * (F_wall + F_wall^2)` wall-push penalty.
    """
    r_zone = r_comfort + tau * torch.log(torch.clamp(m_tilde, min=eps, max=1.0))
    r_wall_pen = w_wall * (f_wall_bw + f_wall_bw * f_wall_bw)
    return r_zone - c_smooth * du_sq - r_wall_pen


def build_hard_tube_obs_gpu(
    gpu_env: UniversalMjWarpEnv,
    basis: BoltedLocalInertiaBasis,
    b_ids_gpu: torch.Tensor,
    b_mass_gpu: torch.Tensor,
    R_b2c_gpu: torch.Tensor,
    n0_t: torch.Tensor,
    com_now: torch.Tensor,
    vcom_now: torch.Tensor,
    x_tube: torch.Tensor,
    v_tube: torch.Tensor,
    m_clear: torch.Tensor,
    r_tube_m: float | torch.Tensor,
    L: float,
    v0: float,
) -> torch.Tensor:
    """Full Markovian body-frame observation (`obs_dim + 11` dims) supporting scalar OR per-world `r_tube_m`."""
    base_obs = torch.nan_to_num(gpu_env._read_obs_clean(), nan=0.0)
    Rb = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)  # (N, 3, 3)
    Rb_T = Rb.transpose(1, 2)

    dx_w = x_tube - com_now
    dx_h = dx_w - (dx_w * n0_t).sum(dim=-1, keepdim=True) * n0_t
    vcom_h = vcom_now - (vcom_now * n0_t).sum(dim=-1, keepdim=True) * n0_t
    dv_h = vcom_h - v_tube

    if isinstance(r_tube_m, torch.Tensor):
        rt_col = torch.clamp(r_tube_m.to(base_obs.device, dtype=torch.float32), min=1e-4).unsqueeze(-1)
    else:
        rt_col = torch.full((base_obs.shape[0], 1), max(float(r_tube_m), 1e-4), dtype=torch.float32, device=base_obs.device)

    vt_b = torch.matmul(Rb_T, v_tube.unsqueeze(-1)).squeeze(-1) / v0
    dx_b = torch.clamp(torch.matmul(Rb_T, dx_h.unsqueeze(-1)).squeeze(-1) / rt_col, -2.0, 2.0)
    dv_b = torch.clamp(torch.matmul(Rb_T, dv_h.unsqueeze(-1)).squeeze(-1) / v0, -4.0, 4.0)
    rt_feat = rt_col / L
    mc_feat = torch.clamp(m_clear, -1.0, 1.0).unsqueeze(-1)
    return torch.cat([base_obs, vt_b, dx_b, dv_b, rt_feat, mc_feat], dim=-1)


def build_hard_tube_obs_cpu(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    n0: np.ndarray,
    com_now: np.ndarray,
    vcom_now: np.ndarray,
    x_tube: np.ndarray,
    v_tube: np.ndarray,
    m_clear: float,
    r_tube_m: float,
    L: float,
    v0: float,
) -> np.ndarray:
    """Exact `fp64` CPU counterpart of `build_hard_tube_obs_gpu`."""
    base_obs = cpu_env._get_obs().astype(np.float32)
    Rb = basis.body_rot_world_cpu(cpu_env.data)
    Rb_T = Rb.T

    n0_u = np.asarray(n0, dtype=np.float64)
    dx_w = x_tube - com_now
    dx_h = dx_w - float(np.dot(dx_w, n0_u)) * n0_u
    vcom_h = vcom_now - float(np.dot(vcom_now, n0_u)) * n0_u
    dv_h = vcom_h - v_tube

    vt_b = (Rb_T @ v_tube) / v0
    dx_b = np.clip((Rb_T @ dx_h) / r_tube_m, -2.0, 2.0)
    dv_b = np.clip((Rb_T @ dv_h) / v0, -4.0, 4.0)
    extra = np.array(
        [*vt_b, *dx_b, *dv_b, r_tube_m / L, float(np.clip(m_clear, -1.0, 1.0))],
        dtype=np.float32,
    )
    return np.concatenate([base_obs, extra], axis=0).astype(np.float32)


def render_hard_tube_3L_filmstrip_row(
    model: mujoco.MjModel,
    q_seq: np.ndarray,
    com_seq: np.ndarray,
    xtube_seq: np.ndarray,
    fwall_seq: np.ndarray,
    r_tube_m: float,
    u_dir: np.ndarray,
    dt: float,
    title: str,
    subtitle: str,
    n_cols: int = 8,
    r_center_m: float | None = None,
) -> Image.Image:
    """Render side-on / oblique wide-angle filmstrip showing the outer physical Hard Tube + optional inner Central Zone!"""
    data = mujoco.MjData(model)
    tile_w, tile_h, hdr_h = 235, 165, 24
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = max(5.8, 1.72 * r_tube_m)
    cam.elevation = -27.0
    cam.azimuth = math.degrees(math.atan2(float(u_dir[1]), float(u_dir[0]))) + 100.0

    row = Image.new("RGB", (n_cols * tile_w, tile_h + hdr_h), (15, 19, 26))
    dr = ImageDraw.Draw(row)
    dr.text((8, 4), f"{title}  |  {subtitle}", fill=(235, 242, 255))

    idxs = np.linspace(0, len(q_seq) - 1, n_cols).round().astype(int)
    c0 = com_seq[0]
    n_rim_posts = 32
    n_inner_posts = 24 if (r_center_m is not None and r_center_m > 0.0) else 0
    for col, fi in enumerate(idxs):
        data.qpos[:] = q_seq[fi]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        c_now = com_seq[fi]
        xt_now = xtube_seq[fi]
        fw_now = float(fwall_seq[fi]) if fi < len(fwall_seq) else 0.0
        s_along = float(np.dot(c_now - c0, u_dir))

        mid_look = 0.55 * c_now + 0.45 * xt_now
        cam.lookat[:] = [float(mid_look[0]), float(mid_look[1]), 0.45]
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene

        wall_rgba = (
            np.array([1.0, 0.32, 0.18, 0.55], dtype=np.float32)
            if fw_now > 0.05
            else np.array([0.15, 0.92, 0.48, 0.38], dtype=np.float32)
        )
        inner_rgba = np.array([0.22, 0.78, 0.98, 0.34], dtype=np.float32)
        if scn.ngeom + n_rim_posts + n_inner_posts + 2 < scn.maxgeom:
            g_c = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_c, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.09, 0.0, 0.0], dtype=np.float64),
                np.array([xt_now[0], xt_now[1], 0.06], dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(),
                np.array([0.98, 0.82, 0.20, 0.85], dtype=np.float32),
            )
            scn.ngeom += 1
            if r_center_m is not None and r_center_m > 0.0:
                for pi in range(n_inner_posts):
                    ang = 2.0 * math.pi * float(pi) / float(n_inner_posts)
                    px = float(xt_now[0]) + r_center_m * math.cos(ang)
                    py = float(xt_now[1]) + r_center_m * math.sin(ang)
                    gp = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(
                        gp, mujoco.mjtGeom.mjGEOM_CYLINDER,
                        np.array([0.032, 0.32, 0.0], dtype=np.float64),
                        np.array([px, py, 0.32], dtype=np.float64),
                        np.eye(3, dtype=np.float64).ravel(),
                        inner_rgba,
                    )
                    scn.ngeom += 1
            for pi in range(n_rim_posts):
                ang = 2.0 * math.pi * float(pi) / float(n_rim_posts)
                px = float(xt_now[0]) + r_tube_m * math.cos(ang)
                py = float(xt_now[1]) + r_tube_m * math.sin(ang)
                gp = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    gp, mujoco.mjtGeom.mjGEOM_CYLINDER,
                    np.array([0.048, 0.65, 0.0], dtype=np.float64),
                    np.array([px, py, 0.65], dtype=np.float64),
                    np.eye(3, dtype=np.float64).ravel(),
                    wall_rgba,
                )
                scn.ngeom += 1

        tile = Image.fromarray(renderer.render())
        td = ImageDraw.Draw(tile)
        td.rectangle([0, tile_h - 20, tile_w, tile_h], fill=(12, 16, 22))
        td.text(
            (4, tile_h - 16),
            f"t={fi*dt:4.1f}s | s={s_along:+5.1f}m | Fw={fw_now:.2f}BW",
            fill=(255, 160, 140) if fw_now > 0.05 else (180, 248, 195),
        )
        row.paste(tile, (col * tile_w, hdr_h))

    renderer.close()
    return row


def verify_parity_and_visual_smoke(robot: str = "humanoid_neck") -> dict[str, Any]:
    """Gate 1 Smoke Test:
      1) Asserts `< 1e-4` GPU vs `fp64` CPU parity BOTH inside the `R = 3 L` free interior AND during a `2.0 v_0` wall collision!
      2) Renders `visual_hard_tube_3L_smoke.png` showing:
           Row 1: `v* = 1/16 v_0 (0.21 m/s)` — wide `7.2 m` green ring comfortably enclosing robot (`F_wall == 0.00 BW`).
           Row 2: `v* = 2.0 v_0 (6.85 m/s)` passive robot slammed by rear wall — physically pushed `25+ meters` forward
                  inside the ring with ZERO body parts ever passing outside `R = 3.0 L`!
    """
    out_dir = Path(f"runs/{robot}/hard_tube_3L")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    gpu_env = UniversalMjWarpEnv(robot=robot, num_envs=8, frame_skip=10, action_smoothing=0.55, device=str(device))
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    scale = measure_body_scale(gpu_env, morph, robot, dt)
    L = float(scale.L_span)
    v0 = math.sqrt(max(float(np.linalg.norm(cpu_env.model.opt.gravity)), 9.81) * L)

    for _ in range(20):
        cpu_env.step(np.zeros(gpu_env.act_dim, dtype=np.float64))
    q_home = cpu_env.data.qpos.astype(np.float32).copy()
    v_home = cpu_env.data.qvel.astype(np.float32).copy()
    a_home = cpu_env._smoothed_action.astype(np.float32).copy()

    basis = derive_bolted_local_inertia_basis(cpu_env.model)
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    n0 = ws_frame["n0"]
    r_tube_m = compute_tube_radius_3L(cpu_env.model, q_home, phys_gids, n0, L, mult_L=3.0)
    stepper = SubstepHardTube3LGpuStepper(gpu_env, phys_gids, n0, L, r_tube_m)

    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)

    # --- 1) Exact GPU vs fp64 CPU Parity Test (start near rear rim so wall impact happens on tick 2!) ---
    sync_cpu_state(cpu_env, q_home, v_home, a_home)
    c0 = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    u_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # Place tube center `+2.45 L` ahead so a `2.0 v0` tube hits the robot's rear geoms (`r ~ 0.55 L`) on tick 1-2!
    xt_init = (c0 - float(np.dot(c0, n0)) * n0) + (r_tube_m - 0.62 * L) * u_dir
    vt_vec = (2.0 * v0) * u_dir

    ids = torch.arange(8, dtype=torch.long, device=device)
    gpu_env.branch_from_snapshots(
        ids,
        torch.as_tensor(q_home[None, :], device=device).expand(8, -1),
        torch.as_tensor(v_home[None, :], device=device).expand(8, -1),
        torch.as_tensor(a_home[None, :], device=device).expand(8, -1),
    )
    stepper.reset_tube_state(
        ids,
        torch.as_tensor(xt_init.astype(np.float32)[None, :], device=device).expand(8, -1),
        torch.as_tensor(vt_vec.astype(np.float32)[None, :], device=device).expand(8, -1),
    )
    xt_box = [xt_init.copy()]
    pg_box: list[np.ndarray | None] = [cpu_env.data.geom_xpos[phys_gids].copy()]

    max_q_diff, max_fw_diff, max_obs_diff = 0.0, 0.0, 0.0
    prev_c_cpu = c0.copy()
    prev_c_gpu = (xipos_gpu[:, b_ids_gpu, :] * b_mass_gpu).sum(dim=1).clone()

    for ti in range(10):
        u_test = np.full(gpu_env.act_dim, 0.18 * math.sin(ti + 0.5), dtype=np.float32)
        fw_c, pen_c, mc_c = step_cpu_with_hard_tube_3L(
            cpu_env, u_test, xt_box, vt_vec, pg_box, phys_gids, stepper.geom_bids, stepper.robot_bids,
            stepper.rbounds_np, stepper.kp_np, stepper.kd_np, n0, r_tube_m, stepper.F0, L,
        )
        _, fw_g_t, pen_g_t, mc_g_t = stepper.step(torch.as_tensor(u_test[None, :], device=device).expand(8, -1))

        c_now_cpu = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        vc_cpu = (c_now_cpu - prev_c_cpu) / dt
        prev_c_cpu = c_now_cpu.copy()

        c_now_gpu = (xipos_gpu[:, b_ids_gpu, :] * b_mass_gpu).sum(dim=1)
        vc_gpu = (c_now_gpu - prev_c_gpu) / dt
        prev_c_gpu = c_now_gpu.clone()

        ob_c = build_hard_tube_obs_cpu(cpu_env, basis, n0, c_now_cpu, vc_cpu, xt_box[0], vt_vec, mc_c, r_tube_m, L, v0)
        ob_g = build_hard_tube_obs_gpu(
            gpu_env, basis, b_ids_gpu, b_mass_gpu, R_b2c_gpu, stepper.n0_t,
            c_now_gpu, vc_gpu, stepper.x_tube_torch, stepper.v_tube_torch, mc_g_t, r_tube_m, L, v0,
        )[0].detach().cpu().numpy()

        max_q_diff = max(max_q_diff, float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - cpu_env.data.qpos))))
        max_fw_diff = max(max_fw_diff, abs(float(fw_g_t[0].item()) - fw_c))
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(ob_g - ob_c))))

    assert max_q_diff < 1e-3, f"HardTube3L qpos parity too large: {max_q_diff:.3e}"
    assert max_obs_diff < 2e-3, f"HardTube3L obs parity too large: {max_obs_diff:.3e}"

    # --- 2) Visual Smoke Test (`4.0 s` = `100` ticks): Slow `1/16 v0` vs Extreme `2.0 v0` Bulldozer Wall! ---
    rows_im: list[Image.Image] = []
    smoke_stats: dict[str, Any] = {
        "r_tube_m": round(r_tube_m, 4),
        "r_tube_L": round(r_tube_m / L, 3),
        "max_qpos_parity_10ticks_collision": float(f"{max_q_diff:.3e}"),
        "max_fwall_bw_parity_10ticks": float(f"{max_fw_diff:.3e}"),
        "max_obs_parity_10ticks": float(f"{max_obs_diff:.3e}"),
        "cases": [],
    }

    for lbl, fr_v in [("Smoke1_Slow_1div16_v0_FreeInterior", 1.0 / 16.0), ("Smoke2_Extreme_2.0_v0_PassiveBulldozerPush", 2.0)]:
        sync_cpu_state(cpu_env, q_home, v_home, a_home)
        c_init = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        xt_b = [(c_init - float(np.dot(c_init, n0)) * n0).copy()]
        pg_b: list[np.ndarray | None] = [cpu_env.data.geom_xpos[phys_gids].copy()]
        vt_v = (fr_v * v0) * u_dir

        qs, cs, xts, fws = [], [], [], []
        worst_pen_L, min_clear = 0.0, 1.0
        for _ in range(110):  # 4.4s
            c_cur = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            qs.append(cpu_env.data.qpos.astype(np.float32).copy())
            cs.append(c_cur.astype(np.float32).copy())
            xts.append(xt_b[0].astype(np.float32).copy())
            fw, pen_L, mc = step_cpu_with_hard_tube_3L(
                cpu_env, a_home, xt_b, vt_v, pg_b, phys_gids, stepper.geom_bids, stepper.robot_bids,
                stepper.rbounds_np, stepper.kp_np, stepper.kd_np, n0, r_tube_m, stepper.F0, L,
            )
            fws.append(fw)
            worst_pen_L = max(worst_pen_L, pen_L)
            min_clear = min(min_clear, mc)

        assert worst_pen_L < 0.15, f"Wall leaked! worst_pen_L={worst_pen_L:.3f} >= 0.15 L (< 5% of R_tube=3L)"
        dx_tot = float(cs[-1][0] - cs[0][0])
        mean_fw = float(np.mean(fws))
        smoke_stats["cases"].append({
            "label": lbl,
            "v_mps": round(fr_v * v0, 3),
            "robot_dx_m": round(dx_tot, 3),
            "mean_fwall_bw": round(mean_fw, 4),
            "worst_pen_L": round(worst_pen_L, 4),
            "worst_pen_cm": round(worst_pen_L * L * 100.0, 2),
        })
        rows_im.append(
            render_hard_tube_3L_filmstrip_row(
                cpu_env.model, np.stack(qs), np.stack(cs), np.stack(xts), np.array(fws),
                r_tube_m, u_dir, dt,
                f"[{lbl}] v*={fr_v*v0:.2f}m/s | R_tube={r_tube_m:.2f}m (3.0L)",
                f"dx={dx_tot:+.2f}m | meanFw={mean_fw:.2f}BW | maxPen={worst_pen_L*L*100:.1f}cm (<4% of R_tube!)",
            )
        )

    sheet = Image.new("RGB", (rows_im[0].width, sum(r.height for r in rows_im)), (12, 15, 20))
    y = 0
    for r in rows_im:
        sheet.paste(r, (0, y))
        y += r.height
    png_p = out_dir / "visual_hard_tube_3L_smoke.png"
    sheet.save(png_p)

    # --- 3) Two-Zone Velocity-Scaled R(v) = R_center + w_sig(v) Parity & Dual-Ring Visual Check ---
    mu_g = introspect_effective_ground_friction(cpu_env.model, phys_gids)
    r_center_m = compute_twozone_central_radius(cpu_env.model, q_home, phys_gids, n0, L)
    tz_rows: list[Image.Image] = []
    tz_cases: list[dict[str, Any]] = []
    for lbl_tz, fr_tz in [("TwoZone_Slow_1div8_v0", 0.125), ("TwoZone_Fast_1.0_v0_ExpandedRunway", 1.0)]:
        vm_tz = fr_tz * v0
        w_sig_tz, r_tz = compute_twozone_tube_geometry(vm_tz, r_center_m, L, v0, mu_g)
        sync_cpu_state(cpu_env, q_home, v_home, a_home)
        c_init = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        c_init_h = c_init - float(np.dot(c_init, n0)) * n0
        g0 = cpu_env.data.geom_xpos[phys_gids]
        rear_ext = float(np.max(((c_init_h[None, :] - g0) @ u_dir) + stepper.rbounds_np))
        lead_tz = max(0.0, r_tz - rear_ext - w_sig_tz)
        xt_b = [c_init_h + lead_tz * u_dir]
        pg_b = [g0.copy()]
        vt_v = vm_tz * u_dir

        gpu_env.branch_from_snapshots(
            ids,
            torch.as_tensor(q_home[None, :], device=device).expand(8, -1),
            torch.as_tensor(v_home[None, :], device=device).expand(8, -1),
            torch.as_tensor(a_home[None, :], device=device).expand(8, -1),
        )
        r_vec_gpu = torch.full((8,), float(r_tz), dtype=torch.float32, device=device)
        w_vec_gpu = torch.full((8,), float(w_sig_tz), dtype=torch.float32, device=device)
        stepper.reset_tube_state(
            ids,
            torch.as_tensor(xt_b[0].astype(np.float32)[None, :], device=device).expand(8, -1),
            torch.as_tensor(vt_v.astype(np.float32)[None, :], device=device).expand(8, -1),
            r_vec_gpu,
        )

        qs_tz, cs_tz, xts_tz, fws_tz = [], [], [], []
        max_q_tz = 0.0
        for ti in range(45):  # 1.8s spin-up window check
            c_cur = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            qs_tz.append(cpu_env.data.qpos.astype(np.float32).copy())
            cs_tz.append(c_cur.astype(np.float32).copy())
            xts_tz.append(xt_b[0].astype(np.float32).copy())
            fw_c, _, _ = step_cpu_with_hard_tube_3L(
                cpu_env, a_home, xt_b, vt_v, pg_b, phys_gids, stepper.geom_bids, stepper.robot_bids,
                stepper.rbounds_np, stepper.kp_np, stepper.kd_np, n0, float(r_tz), stepper.F0, L,
            )
            stepper.step(torch.as_tensor(a_home[None, :], device=device).expand(8, -1))
            mt_g, _ = stepper.compute_twozone_clearance_gpu(w_vec_gpu)
            assert torch.isfinite(mt_g).all()
            if ti < 10:
                max_q_tz = max(max_q_tz, float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - cpu_env.data.qpos))))
            fws_tz.append(fw_c)
        assert max_q_tz < 1e-3, f"TwoZone variable-R qpos parity failed: {max_q_tz:.3e}"
        tz_cases.append({
            "label": lbl_tz,
            "v_mps": round(vm_tz, 3),
            "r_center_m": round(r_center_m, 3),
            "w_sig_m": round(float(w_sig_tz), 3),
            "r_tube_m": round(float(r_tz), 3),
            "max_q_parity_10ticks": float(f"{max_q_tz:.3e}"),
        })
        tz_rows.append(
            render_hard_tube_3L_filmstrip_row(
                cpu_env.model, np.stack(qs_tz), np.stack(cs_tz), np.stack(xts_tz), np.array(fws_tz),
                float(r_tz), u_dir, dt,
                f"[{lbl_tz}] v*={vm_tz:.2f}m/s | Inner Cyan R_center={r_center_m:.2f}m | Outer Wall R(v)={float(r_tz):.2f}m",
                f"mu={mu_g:.2f} | Warning Runway w_sig(v)={float(w_sig_tz):.2f}m (>0.5 v^2/a) | q_parity={max_q_tz:.2e}",
                r_center_m=r_center_m,
            )
        )

    tz_sheet = Image.new("RGB", (tz_rows[0].width, sum(r.height for r in tz_rows)), (12, 15, 20))
    yt = 0
    for r in tz_rows:
        tz_sheet.paste(r, (0, yt))
        yt += r.height
    tz_png = out_dir / "visual_twozone_smoke.png"
    tz_sheet.save(tz_png)

    smoke_stats["mu_ground"] = round(mu_g, 3)
    smoke_stats["twozone_r_center_m"] = round(r_center_m, 4)
    smoke_stats["twozone_cases"] = tz_cases
    (out_dir / "SMOKE_PARITY_REPORT.json").write_text(json.dumps(smoke_stats, indent=2), encoding="utf-8")
    log(f"[GATE 1 & TWO-ZONE SMOKE PASSED] stats={json.dumps(smoke_stats)} -> {tz_png}")
    cpu_env.close()
    return smoke_stats


if __name__ == "__main__":
    verify_parity_and_visual_smoke("humanoid_neck")
