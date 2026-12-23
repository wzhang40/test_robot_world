"""Immortal Continuous-Point Tutor–Solver GPU-PPO (`spatial_keypoint_ppo.py` v4).

100% morphology-agnostic capability discovery with one unbroken zero-reset life per parallel world,
truly continuous interior + surface 3D body-point sampling across all physical collision geoms,
an online Ensemble Feasibility Judge + Zone-of-Proximal-Development (ZPD) Tutor AI, adaptive target
expiration clocks with anti-cheat breakthrough overtime, PID error observability, and Basin-Hopping
(`Hot Lévy Macro-Kick -> Cold PID Quench`) stagnation recovery.

Explanation of Dimensionless Constants (Zero Body-Specific Priors):
  - `LOG_EPS = 1e-3`: Millimeter regularization floor (`0.001 * L_span`) preventing `-ln(0)` singularity.
  - `SOLVE_TOL_FRAC = 0.035` & `SOLVE_DWELL_TICKS = 25`: Target counts as genuinely solved only when
    6D phase error `d_phase = hypot(d_pos, 2 * d_vel_1step) <= 3.5% L_span` (`~4 cm` AND near-zero speed)
    is held continuously for `25` ticks (`1.0 full second`) — preventing dive-bombing / touch-and-go cheats.
  - `TUTOR_TARGET_SUCC = 0.72` (`sigma = 0.18`): Tutor's target success rate (`~72%` ZPD sweet spot),
    skipping both interpolatively easy targets (`p_solve > 0.90`, including brand-new easy points!) and
    currently impossible targets (`p_solve < 0.05`), with `10%` rehearsal + `10%` uncertainty probes.
  - `T_MIN_TICKS = 100` (`4.0s`) .. `T_MAX_TICKS = 625` (`25.0s`): Adaptive expiration clock scaled linearly
    by Tutor-predicted difficulty `(1 - p_solve)`, plus at most `2` `+4.0s` (`100`-tick) overtime extensions
    requiring `>= 20%` genuine fractional phase-error reduction (`+ln(1.25)`) to block overtime farming.
  - `RECENTER_DIST = 50.0` (m): Translation-invariant `(x, y)` coordinate recentering on open floors so
    immortal `0`-reset `float32` physics maintains sub-millimeter contact accuracy forever.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from blind_env import BlindRobotEnv
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv

LOG_EPS = 1e-3
FATIGUE_LAMBDA = 0.975      # 40-tick (~1.6s @ 25Hz) muscle torque fatigue time constant
PID_INT_LAMBDA = 0.94       # 17-tick (~0.67s @ 25Hz) leaky anti-windup integral horizon
Z_TRY_DIM = 4               # 4D high-level macro-strategy intent vector
SOLVE_TOL_FRAC = 0.035      # 3.5% of body span L_span (~4cm + near-zero speed)
SOLVE_DWELL_TICKS = 25      # 1.0 full second of quiet balance required to count as solved
PHI_GOAL = -math.log(SOLVE_TOL_FRAC + LOG_EPS)
TUTOR_TARGET_SUCC = 0.72    # Legacy v4 target success rate (kept for v4 watch.py compatibility)
TUTOR_V5_BASE_C = 0.68      # Tutor v5 consolidation target continuous competence
TUTOR_V5_MIN_C = 0.28       # Tutor v5 stretch/excitement target competence when global LP stalls
TUTOR_SUCC_SIGMA = 0.18     # Width of ZPD Gaussian utility peak
NAIVE_SAMPLER_PROB = 0.15   # 15% Tutor-independent uniform body x (3L)^3 space explorer
T_MIN_TICKS = 100           # 4.0s minimum budget for easy/rehearsal targets
T_MAX_TICKS = 625           # 25.0s budget for hardest frontier targets
OVERTIME_TICKS = 100        # +4.0s overtime on genuine >=20% error-reduction breakthrough
MAX_OVERTIMES = 2           # Hard anti-cheat cap on overtime extensions per target
OVERTIME_MIN_GAIN = 0.223   # ln(1.25): must shrink phase error by >=20% to earn overtime
QUENCH_TICKS = 50           # 2.0s cold T=0 PID exploitation quench after each hot Lévy kick
RECENTER_DIST = 50.0        # Seamless translation-invariant coordinate shift radius (m)


# ----------------------------------------------------------------------
# 1. Quaternion Math & Continuous Interior + Surface Geom Sampling
# ----------------------------------------------------------------------

def quat_rotate_gpu(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors `vec` `(..., 3)` by unit quaternions `quat` `(..., 4)` `(w, x, y, z)`."""
    w = quat[..., 0:1]
    xyz = quat[..., 1:4]
    t = 2.0 * torch.linalg.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_rotate_cpu(quat_np: np.ndarray, vec_np: np.ndarray) -> np.ndarray:
    w = quat_np[..., 0:1]
    xyz = quat_np[..., 1:4]
    t = 2.0 * np.cross(xyz, vec_np)
    return vec_np + w * t + np.cross(xyz, t)


def compute_horizontal_heading_gpu(root_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return nonsingular unit horizontal heading `(cos_psi, sin_psi)` for any 3D quaternion `(N, 4)`."""
    w, x, y, z = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    hx_x = 1.0 - 2.0 * (y * y + z * z)
    hx_y = 2.0 * (x * y + w * z)
    hz_x = 2.0 * (x * z + w * y)
    hz_y = 2.0 * (y * z - w * x)

    nx = torch.hypot(hx_x, hx_y)
    nz = torch.hypot(hz_x, hz_y)
    use_x = nx > 0.25
    raw_c = torch.where(use_x, hx_x / torch.clamp(nx, min=1e-6), hz_x / torch.clamp(nz, min=1e-6))
    raw_s = torch.where(use_x, hx_y / torch.clamp(nx, min=1e-6), hz_y / torch.clamp(nz, min=1e-6))
    valid = (nx > 1e-4) | (nz > 1e-4)
    return torch.where(valid, raw_c, torch.ones_like(raw_c)), torch.where(valid, raw_s, torch.zeros_like(raw_s))


def compute_horizontal_heading_cpu(quat_np: np.ndarray) -> tuple[float, float]:
    w, x, y, z = float(quat_np[0]), float(quat_np[1]), float(quat_np[2]), float(quat_np[3])
    hx_x = 1.0 - 2.0 * (y * y + z * z)
    hx_y = 2.0 * (x * y + w * z)
    nx = math.hypot(hx_x, hx_y)
    if nx > 0.25:
        return hx_x / nx, hx_y / nx
    hz_x = 2.0 * (x * z + w * y)
    hz_y = 2.0 * (y * z - w * x)
    nz = math.hypot(hz_x, hz_y)
    if nz > 1e-4:
        return hz_x / nz, hz_y / nz
    return 1.0, 0.0


def rel_goal_to_world_gpu(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    rel_goal: torch.Tensor,
    arena_bound: float = 1e6,
) -> torch.Tensor:
    """Map `(dx_heading, dy_heading, z_world)` `(..., 3)` -> world 3D target `p_world`."""
    cos_p, sin_p = compute_horizontal_heading_gpu(root_quat)
    if rel_goal.dim() == 3:
        # `(M, C, 3)` candidate batch for `M` worlds
        cos_p = cos_p.unsqueeze(1)
        sin_p = sin_p.unsqueeze(1)
        rx = root_pos[:, 0:1]
        ry = root_pos[:, 1:2]
    else:
        rx = root_pos[:, 0]
        ry = root_pos[:, 1]
    dx, dy, zw = rel_goal[..., 0], rel_goal[..., 1], rel_goal[..., 2]
    wx = rx + cos_p * dx - sin_p * dy
    wy = ry + sin_p * dx + cos_p * dy
    if arena_bound < 1e5:
        wx = torch.clamp(wx, -arena_bound, arena_bound)
        wy = torch.clamp(wy, -arena_bound, arena_bound)
    return torch.stack([wx, wy, zw], dim=-1)


def rel_goal_to_world_cpu(
    root_pos_np: np.ndarray,
    root_quat_np: np.ndarray,
    rel_goal_np: np.ndarray,
    arena_bound: float = 1e6,
) -> np.ndarray:
    cos_p, sin_p = compute_horizontal_heading_cpu(root_quat_np)
    dx, dy, zw = float(rel_goal_np[0]), float(rel_goal_np[1]), float(rel_goal_np[2])
    wx = float(root_pos_np[0]) + cos_p * dx - sin_p * dy
    wy = float(root_pos_np[1]) + sin_p * dx + cos_p * dy
    if arena_bound < 1e5:
        wx = float(np.clip(wx, -arena_bound, arena_bound))
        wy = float(np.clip(wy, -arena_bound, arena_bound))
    return np.array([wx, wy, zw], dtype=np.float64)


def _geom_volume_and_area(gtype: int, gsize: np.ndarray, rbound: float) -> tuple[float, float]:
    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        R = float(gsize[0])
        return (4.0 / 3.0) * math.pi * (R ** 3), 4.0 * math.pi * (R ** 2)
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        sx, sy, sz = float(gsize[0]), float(gsize[1]), float(gsize[2])
        return 8.0 * sx * sy * sz, 8.0 * (sx * sy + sy * sz + sz * sx)
    if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        R, h = float(gsize[0]), float(gsize[1])
        return (
            math.pi * (R ** 2) * (2.0 * h) + (4.0 / 3.0) * math.pi * (R ** 3),
            2.0 * math.pi * R * (2.0 * h) + 4.0 * math.pi * (R ** 2),
        )
    if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        R, h = float(gsize[0]), float(gsize[1])
        return math.pi * (R ** 2) * (2.0 * h), 2.0 * math.pi * R * (2.0 * h) + 2.0 * math.pi * (R ** 2)
    R = max(0.02, rbound)
    return (4.0 / 3.0) * math.pi * (R ** 3), 4.0 * math.pi * (R ** 2)


@torch.no_grad()
def sample_continuous_geom_points_gpu(
    morph: dict[str, Any],
    geom_indices: torch.Tensor,
    is_surface: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample TRULY CONTINUOUS 3D interior (`is_surface=False`) or skin (`is_surface=True`) points on GPU!

    Given `geom_indices` `(M,)` in `0..G-1` and `is_surface` `(M,)` bool, returns:
      - `link_idx` `(M,)` in `0..K-1`
      - `r_local`  `(M, 3)` continuous 3D point offset in parent rigid body's local frame
      - `min_z`    `(M,)` physical floor non-penetration height for that exact point
    """
    M = int(geom_indices.numel())
    dev = geom_indices.device
    gtypes = morph["geom_types"][geom_indices]     # (M,)
    gsizes = morph["geom_sizes"][geom_indices]     # (M, 3)
    grbounds = morph["geom_rbounds"][geom_indices] # (M,)
    gpos = morph["geom_pos"][geom_indices]         # (M, 3)
    gquat = morph["geom_quat"][geom_indices]       # (M, 4)
    link_idx = morph["geom_link_idx"][geom_indices]

    u1 = torch.rand(M, device=dev)
    u2 = torch.rand(M, device=dev)
    u3 = torch.rand(M, device=dev)
    u4 = torch.rand(M, device=dev)

    theta = 2.0 * math.pi * u1
    cz = 2.0 * u2 - 1.0
    sz = torch.sqrt(torch.clamp(1.0 - cz * cz, min=0.0))
    unit_dir = torch.stack([sz * torch.cos(theta), sz * torch.sin(theta), cz], dim=-1)

    p_geom = torch.zeros((M, 3), dtype=torch.float32, device=dev)
    clr = torch.full((M,), 0.018, dtype=torch.float32, device=dev)

    # 1. SPHERE (`mjtGeom.mjGEOM_SPHERE == 2`)
    m_sph = gtypes == int(mujoco.mjtGeom.mjGEOM_SPHERE)
    if bool(m_sph.any()):
        R = gsizes[m_sph, 0]
        surf_s = is_surface[m_sph]
        rad = torch.where(surf_s, R, R * u3[m_sph].pow(1.0 / 3.0))
        p_geom[m_sph] = rad.unsqueeze(-1) * unit_dir[m_sph]
        clr[m_sph] = torch.clamp(R - rad + 0.015, min=0.016)

    # 2. BOX (`mjtGeom.mjGEOM_BOX == 6`)
    m_box = gtypes == int(mujoco.mjtGeom.mjGEOM_BOX)
    if bool(m_box.any()):
        s_xyz = gsizes[m_box]  # (Mb, 3)
        sx, sy, sz_b = s_xyz[:, 0], s_xyz[:, 1], s_xyz[:, 2]
        surf_b = is_surface[m_box]
        p_int = torch.stack(
            [(2.0 * u1[m_box] - 1.0) * sx, (2.0 * u2[m_box] - 1.0) * sy, (2.0 * u3[m_box] - 1.0) * sz_b],
            dim=-1,
        )
        ax, ay, az = sy * sz_b, sx * sz_b, sx * sy
        tot_a = torch.clamp(ax + ay + az, min=1e-8)
        pick = u4[m_box] * tot_a
        sgn = torch.where(u3[m_box] >= 0.5, torch.ones_like(sx), -torch.ones_like(sx))
        u3_s = torch.where(u3[m_box] >= 0.5, (u3[m_box] - 0.5) * 2.0, u3[m_box] * 2.0)
        f_x = torch.stack([sgn * sx, (2.0 * u1[m_box] - 1.0) * sy, (2.0 * u3_s - 1.0) * sz_b], dim=-1)
        f_y = torch.stack([(2.0 * u1[m_box] - 1.0) * sx, sgn * sy, (2.0 * u3_s - 1.0) * sz_b], dim=-1)
        f_z = torch.stack([(2.0 * u1[m_box] - 1.0) * sx, (2.0 * u3_s - 1.0) * sy, sgn * sz_b], dim=-1)
        p_srf = torch.where((pick < ax).unsqueeze(-1), f_x, torch.where((pick < ax + ay).unsqueeze(-1), f_y, f_z))
        p_geom[m_box] = torch.where(surf_b.unsqueeze(-1), p_srf, p_int)
        clr[m_box] = 0.018

    # 3. CAPSULE or CYLINDER
    m_cap = (gtypes == int(mujoco.mjtGeom.mjGEOM_CAPSULE)) | (gtypes == int(mujoco.mjtGeom.mjGEOM_CYLINDER))
    if bool(m_cap.any()):
        R = gsizes[m_cap, 0]
        h = gsizes[m_cap, 1]
        is_c = gtypes[m_cap] == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        surf_c = is_surface[m_cap]
        th_c = theta[m_cap]
        ud_c = unit_dir[m_cap]

        # Interior of capsule/cylinder
        v_cyl = math.pi * R.pow(2) * (2.0 * h)
        v_end = torch.where(is_c, (4.0 / 3.0) * math.pi * R.pow(3), torch.zeros_like(R))
        in_cyl = (u4[m_cap] * (v_cyl + v_end)) < v_cyl
        rp_i = R * torch.sqrt(u3[m_cap])
        zp_i = (2.0 * u2[m_cap] - 1.0) * h
        p_icyl = torch.stack([rp_i * torch.cos(th_c), rp_i * torch.sin(th_c), zp_i], dim=-1)
        sgn_i = torch.where(ud_c[:, 2] >= 0.0, torch.ones_like(R), -torch.ones_like(R))
        rad_i = R * u3[m_cap].pow(1.0 / 3.0)
        p_icap = torch.stack([rad_i * ud_c[:, 0], rad_i * ud_c[:, 1], sgn_i * h + rad_i * sgn_i * ud_c[:, 2].abs()], dim=-1)
        p_int = torch.where(in_cyl.unsqueeze(-1), p_icyl, p_icap)

        # Surface of capsule/cylinder
        a_cyl = 2.0 * math.pi * R * (2.0 * h)
        a_end = torch.where(is_c, 4.0 * math.pi * R.pow(2), 2.0 * math.pi * R.pow(2))
        on_cyl = (u4[m_cap] * (a_cyl + a_end)) < a_cyl
        zp_s = (2.0 * u2[m_cap] - 1.0) * h
        p_scyl = torch.stack([R * torch.cos(th_c), R * torch.sin(th_c), zp_s], dim=-1)
        sgn_s = torch.where(u3[m_cap] >= 0.5, torch.ones_like(R), -torch.ones_like(R))
        p_scap = torch.stack([R * ud_c[:, 0], R * ud_c[:, 1], sgn_s * h + R * sgn_s * ud_c[:, 2].abs()], dim=-1)
        rp_d = R * torch.sqrt(u2[m_cap])
        p_sdisk = torch.stack([rp_d * torch.cos(th_c), rp_d * torch.sin(th_c), sgn_s * h], dim=-1)
        p_send = torch.where(is_c.unsqueeze(-1), p_scap, p_sdisk)
        p_srf = torch.where(on_cyl.unsqueeze(-1), p_scyl, p_send)

        p_geom[m_cap] = torch.where(surf_c.unsqueeze(-1), p_srf, p_int)
        clr[m_cap] = torch.where(surf_c, torch.full_like(R, 0.016), torch.clamp(R * 0.4 + 0.015, min=0.018))

    # 4. Fallback for arbitrary meshes / ellipsoids
    m_oth = ~(m_sph | m_box | m_cap)
    if bool(m_oth.any()):
        R = torch.clamp(0.6 * grbounds[m_oth], min=0.025)
        rad = torch.where(is_surface[m_oth], R, R * u3[m_oth].pow(1.0 / 3.0))
        p_geom[m_oth] = rad.unsqueeze(-1) * unit_dir[m_oth]

    r_local = gpos + quat_rotate_gpu(gquat, p_geom)
    min_z = morph["z_floor"] + clr
    return link_idx, r_local, min_z


def sample_continuous_geom_point_cpu(
    morph_cpu: dict[str, Any],
    geom_idx: int,
    is_surface: bool,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, float, str]:
    """Single-point CPU mirror of `sample_continuous_geom_points_gpu` for live `watch.py`."""
    dev = torch.device("cpu")
    m_tmp = {
        "geom_types": torch.as_tensor(morph_cpu["geom_types_np"], dtype=torch.long, device=dev),
        "geom_sizes": torch.as_tensor(morph_cpu["geom_sizes_np"], dtype=torch.float32, device=dev),
        "geom_rbounds": torch.as_tensor(morph_cpu["geom_rbounds_np"], dtype=torch.float32, device=dev),
        "geom_pos": torch.as_tensor(morph_cpu["geom_pos_np"], dtype=torch.float32, device=dev),
        "geom_quat": torch.as_tensor(morph_cpu["geom_quat_np"], dtype=torch.float32, device=dev),
        "geom_link_idx": torch.as_tensor(morph_cpu["geom_link_idx_np"], dtype=torch.long, device=dev),
        "z_floor": float(morph_cpu["z_floor"]),
    }
    torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
    li, r_loc, mz = sample_continuous_geom_points_gpu(
        m_tmp,
        torch.tensor([geom_idx], dtype=torch.long),
        torch.tensor([is_surface], dtype=torch.bool),
    )
    gname = morph_cpu["geom_names"][geom_idx]
    label = f"{gname}:{'skin' if is_surface else 'core'}"
    return int(li[0].item()), r_loc[0].numpy().astype(np.float32), float(mz[0].item()), label


def introspect_morphology(env: UniversalMjWarpEnv) -> dict[str, Any]:
    """Introspect all rigid links & all physical collision geoms (`15` on humanoid_open) automatically."""
    m = env.model
    dev = env.device
    root_bid = env._root_body_id
    robot_bids: list[int] = []
    for bid in range(1, m.nbody):
        cur = bid
        while cur > 0:
            if cur == root_bid:
                robot_bids.append(bid)
                break
            cur = int(m.body_parentid[cur])

    K = len(robot_bids)
    link_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}" for b in robot_bids]

    phys_geoms: list[int] = []
    geom_link_idx: list[int] = []
    geom_names: list[str] = []
    geom_types: list[int] = []
    geom_sizes: list[np.ndarray] = []
    geom_rbounds: list[float] = []
    geom_pos: list[np.ndarray] = []
    geom_quat: list[np.ndarray] = []
    vols, areas = [], []
    z_floor = 0.0

    for gid in range(m.ngeom):
        g_bid = int(m.geom_bodyid[gid])
        if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            z_floor = float(m.geom_pos[gid, 2])
            continue
        if g_bid not in robot_bids:
            continue
        if int(m.geom_contype[gid]) == 0 and int(m.geom_conaffinity[gid]) == 0:
            continue
        li = robot_bids.index(g_bid)
        phys_geoms.append(gid)
        geom_link_idx.append(li)
        raw_gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or link_names[li]
        geom_names.append(raw_gn.replace("_geom", ""))
        gtype = int(m.geom_type[gid])
        gsize = m.geom_size[gid].copy().astype(np.float32)
        grb = float(m.geom_rbound[gid])
        geom_types.append(gtype)
        geom_sizes.append(gsize)
        geom_rbounds.append(grb)
        geom_pos.append(m.geom_pos[gid].copy().astype(np.float32))
        geom_quat.append(m.geom_quat[gid].copy().astype(np.float32))
        v, a = _geom_volume_and_area(gtype, gsize, grb)
        vols.append(v)
        areas.append(a)

    G = len(phys_geoms)
    vols_np = np.array(vols, dtype=np.float64)
    areas_np = np.array(areas, dtype=np.float64)
    # Physical baseline prior (`50%` 3D volume + `50%` 2D skin surface area — zero magic constants!)
    geom_base_prior = 0.50 * (vols_np / max(vols_np.sum(), 1e-9)) + 0.50 * (areas_np / max(areas_np.sum(), 1e-9))
    geom_base_prior = (geom_base_prior / geom_base_prior.sum()).astype(np.float32)

    d_cpu = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    max_pair = np.zeros((K, K), dtype=np.float32)
    j_qadrs = env._j_qpos_adrs.cpu().numpy()
    j_lim = env._jnt_limited_np
    j_lo = env._jnt_low.cpu().numpy()
    j_hi = env._jnt_high.cpu().numpy()
    home_q = env._home_qpos.cpu().numpy()

    d_cpu.qpos[:] = home_q
    mujoco.mj_forward(m, d_cpu)
    g_world0 = d_cpu.geom_xpos[phys_geoms]
    home_span = float(np.max(np.linalg.norm(g_world0[:, None, :] - g_world0[None, :, :], axis=-1)))
    L_span = float(max(0.34, home_span + 0.8 * max(geom_rbounds, default=0.05)))

    for s_i in range(64):
        q = home_q.copy()
        if s_i > 0:
            for idx_j, qa in enumerate(j_qadrs):
                if j_lim[idx_j]:
                    q[qa] = rng.uniform(j_lo[idx_j], j_hi[idx_j])
        d_cpu.qpos[:] = q
        mujoco.mj_forward(m, d_cpu)
        pts = d_cpu.xpos[robot_bids]
        dist_mat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1).astype(np.float32)
        max_pair = np.maximum(max_pair, dist_mat)

    arena_bound = 1e6
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) == 0 and m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            gx, gy = abs(float(m.geom_pos[gid, 0])), abs(float(m.geom_pos[gid, 1]))
            if max(gx, gy) > 0.4:
                arena_bound = min(arena_bound, max(gx, gy) - 0.25)

    extremity_link_idx = int(np.argmax(max_pair[0]))
    top_link_idx = robot_bids.index(env._top_body_id) if env._top_body_id in robot_bids else 0

    # Find distal-most geom (e.g. hand/foot) & top/head geom for clean evaluation scenarios
    top_geoms = [gi for gi, li in enumerate(geom_link_idx) if li == top_link_idx]
    ext_geoms = [gi for gi, li in enumerate(geom_link_idx) if li == extremity_link_idx]
    top_geom_idx = top_geoms[0] if top_geoms else 0
    ext_geom_idx = ext_geoms[-1] if ext_geoms else (G - 1)

    return {
        "robot_bids": torch.tensor(robot_bids, dtype=torch.long, device=dev),
        "robot_bids_list": robot_bids,
        "link_names": link_names,
        "K": K,
        "G": G,
        "geom_names": geom_names,
        "geom_link_idx": torch.tensor(geom_link_idx, dtype=torch.long, device=dev),
        "geom_link_idx_np": np.array(geom_link_idx, dtype=np.int64),
        "geom_types": torch.tensor(geom_types, dtype=torch.long, device=dev),
        "geom_types_np": np.array(geom_types, dtype=np.int64),
        "geom_sizes": torch.as_tensor(np.stack(geom_sizes, axis=0), dtype=torch.float32, device=dev),
        "geom_sizes_np": np.stack(geom_sizes, axis=0),
        "geom_rbounds": torch.tensor(geom_rbounds, dtype=torch.float32, device=dev),
        "geom_rbounds_np": np.array(geom_rbounds, dtype=np.float32),
        "geom_pos": torch.as_tensor(np.stack(geom_pos, axis=0), dtype=torch.float32, device=dev),
        "geom_pos_np": np.stack(geom_pos, axis=0),
        "geom_quat": torch.as_tensor(np.stack(geom_quat, axis=0), dtype=torch.float32, device=dev),
        "geom_quat_np": np.stack(geom_quat, axis=0),
        "geom_base_prior": torch.as_tensor(geom_base_prior, dtype=torch.float32, device=dev),
        "geom_base_prior_np": geom_base_prior,
        "z_floor": z_floor,
        "max_pair_dist": torch.as_tensor(max_pair, dtype=torch.float32, device=dev),
        "L_span": L_span,
        "arena_bound": arena_bound,
        "extremity_idx": extremity_link_idx,
        "top_link_idx": top_link_idx,
        "top_geom_idx": top_geom_idx,
        "ext_geom_idx": ext_geom_idx,
    }


def active_point_world_gpu(
    body_xpos: torch.Tensor,
    body_xquat: torch.Tensor,
    w_link_idx: torch.Tensor,
    w_r_local: torch.Tensor,
) -> torch.Tensor:
    """Compute world 3D position `(N, 3)` of each world's active continuous body point `(link_idx, r_local)`."""
    ar = torch.arange(body_xpos.shape[0], device=body_xpos.device)
    return body_xpos[ar, w_link_idx] + quat_rotate_gpu(body_xquat[ar, w_link_idx], w_r_local)


def active_point_world_cpu(
    d: mujoco.MjData,
    robot_bids_list: list[int],
    link_idx: int,
    r_local_np: np.ndarray,
) -> np.ndarray:
    mjc_b = robot_bids_list[link_idx]
    return d.xpos[mjc_b] + quat_rotate_cpu(d.xquat[mjc_b], r_local_np.astype(np.float64))


# ----------------------------------------------------------------------
# 2. Adaptive Tutor AI (`EnsembleFeasibilityJudge` + ZPD Setter)
# ----------------------------------------------------------------------

class _JudgeNet(nn.Module):
    """Single Judge MLP with monotonic distance-prior residual so Update-1 cold-start is physically calibrated."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, 2),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Last feature `x[..., -1]` is initial normalized distance `d0 / L`
        d0_norm = x[..., -1]
        out = self.net(x)
        # Distance prior: ~73% solve prob at d0=0.0, ~50% at d0=0.25L, ~5% at d0=1.0L before data overrides it!
        solve_logit = out[..., 0] + (1.0 - 4.0 * d0_norm)
        pred_phi_norm = torch.sigmoid(out[..., 1] + (0.6 - 2.2 * d0_norm))
        return solve_logit, pred_phi_norm


class AdaptiveTutorAI(nn.Module):
    """Online 2-Judge Ensemble Tutor that eliminates weak body geoms, skips new-but-easy targets, & sets deadlines."""

    def __init__(self, morph: dict[str, Any], device: torch.device, buf_cap: int = 24576) -> None:
        super().__init__()
        self.morph = morph
        self.device = device
        self.K = int(morph["K"])
        self.G = int(morph["G"])
        self.L = float(morph["L_span"])
        # Judge input: posture(8) + one_hot(K) + r_local(3) + is_surf(1) + rel_goal(3) + d0_norm(1)
        self.j_dim = 8 + self.K + 3 + 1 + 3 + 1

        self.judge1 = _JudgeNet(self.j_dim).to(device)
        self.judge2 = _JudgeNet(self.j_dim).to(device)
        #Perturb judge2 slightly differently so initial epistemic disagreement is informative
        for p in self.judge2.parameters():
            if p.dim() >= 2:
                nn.init.orthogonal_(p, gain=0.85)

        self.opt = torch.optim.Adam(
            list(self.judge1.parameters()) + list(self.judge2.parameters()), lr=1e-3, weight_decay=1e-5
        )

        # Rolling experience buffer of completed `(judge_feat, solved_bool, achieved_phi_norm)` attempts
        self.buf_cap = buf_cap
        self.buf_x = torch.zeros((buf_cap, self.j_dim), dtype=torch.float32, device=device)
        self.buf_solved = torch.zeros(buf_cap, dtype=torch.float32, device=device)
        self.buf_phi = torch.zeros(buf_cap, dtype=torch.float32, device=device)
        self.buf_ptr = 0
        self.buf_size = 0

        # Per-geom rolling competence EMA in `[0, 1]` for Weakest-Body-Part Adaptive Sampling
        self.geom_competence = torch.full((self.G,), 0.30, dtype=torch.float32, device=device)
        self.geom_trials = torch.zeros(self.G, dtype=torch.float32, device=device)

        # Tutor v5 Dynamic Target-Competence ("Excitement") Annealing & Fixed 3D Reference Probe Grid
        self.cur_target_c = TUTOR_V5_BASE_C
        self.cur_unc_beta = 0.55
        self.c_grid_mean = 0.25
        self.c_grid_fast = 0.25
        self.c_grid_slow = 0.25
        self.lp_global = 0.0
        self.naive_solves = 0
        self.naive_attempts = 0
        self._init_reference_probe_grid()

        # Track maximum solved target height `z*` & horizontal reach `||(dx, dy)||` genuinely achieved
        self.max_solved_z = float(morph["z_floor"] + 0.12)
        self.max_solved_xy = 0.10
        self.total_solved = 0
        self.total_attempts = 0
        self.last_bce_loss = 0.0

    @torch.no_grad()
    def _init_reference_probe_grid(self) -> None:
        """Build deterministic 270-probe (`G x 18`) 3D reference grid across ground..standing..(3L)^3 envelope.

        Only build on GPU/training morph dicts (where tensor geom metadata is populated).
        """
        self.n_probes_per_geom = 18
        if "geom_types" not in self.morph:
            self.probe_pt_tail: torch.Tensor | None = None
            self.probe_rel: torch.Tensor | None = None
            self.probe_r_loc: torch.Tensor | None = None
            self.probe_link_idx: torch.Tensor | None = None
            return

        dev = self.device
        L = self.L
        P_tot = self.G * self.n_probes_per_geom
        g_rep = torch.arange(self.G, device=dev).repeat_interleave(self.n_probes_per_geom)
        p_mod = torch.arange(self.n_probes_per_geom, device=dev).repeat(self.G)
        is_surf = (p_mod % 2) == 1

        # Save & restore RNG state so deterministic probe setup doesn't perturb training seed
        cpu_rng_st = torch.get_rng_state()
        cuda_rng_st = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
        torch.manual_seed(202605)
        if dev.type == "cuda":
            torch.cuda.manual_seed(202605)
        link_idx, r_loc, min_z = sample_continuous_geom_points_gpu(self.morph, g_rep, is_surf)
        torch.set_rng_state(cpu_rng_st)
        if cuda_rng_st is not None:
            torch.cuda.set_rng_state(cuda_rng_st, dev)

        # 6 height levels x 3 radial distances = 18 standardized 3D probes per geom
        h_fracs = torch.tensor([0.08, 0.28, 0.52, 0.78, 0.98, 1.25], device=dev)
        r_fracs = torch.tensor([0.10, 0.50, 1.05], device=dev)
        h_sel = h_fracs[(p_mod // 3) % 6] * L
        r_sel = r_fracs[p_mod % 3] * L
        ang_sel = (p_mod.float() * 2.399963)  # golden-angle azimuth spread
        z_sel = torch.maximum(min_z + 0.02, h_sel)
        rel_goal = torch.stack([r_sel * torch.cos(ang_sel), r_sel * torch.sin(ang_sel), z_sel], dim=-1)
        if self.morph["arena_bound"] < 1e5:
            ab = float(self.morph["arena_bound"])
            rel_goal[:, 0:2] = torch.clamp(rel_goal[:, 0:2], -ab, ab)

        oh_k = F.one_hot(link_idx, num_classes=self.K).float()
        self.probe_link_idx = link_idx                              # (P_tot,)
        self.probe_r_loc = r_loc                                    # (P_tot, 3)
        self.probe_rel = rel_goal                                   # (P_tot, 3)
        self.probe_pt_tail = torch.cat([oh_k, r_loc / L, is_surf.float().unsqueeze(-1)], dim=-1)  # (P_tot, K+4)

    @torch.no_grad()
    def evaluate_reference_grid(self, env: UniversalMjWarpEnv, fatigue: torch.Tensor, upd: int) -> None:
        """Evaluate unbiased per-geom competence on the fixed 3D reference grid & anneal `cur_target_c`!"""
        if self.probe_pt_tail is None:
            return
        dev = self.device
        L = self.L
        P_tot = self.G * self.n_probes_per_geom
        n_sample_w = min(24, env.num_envs)
        stride = max(1, env.num_envs // n_sample_w)
        wids = torch.arange(0, n_sample_w * stride, stride, device=dev)[:n_sample_w]
        W = int(wids.numel())

        post_8 = self.build_posture_summary_gpu(env, wids, fatigue)  # (W, 8)
        root_p = env.xpos[wids, env._root_body_id]
        root_q = env.xquat[wids, env._root_body_id]
        b_xpos = env.xpos[wids][:, self.morph["robot_bids"]]
        b_xquat = env.xquat[wids][:, self.morph["robot_bids"]]

        # Active point positions `(W, P_tot, 3)` and world probe targets `(W, P_tot, 3)`
        bx_sel = b_xpos[:, self.probe_link_idx]    # (W, P_tot, 3)
        bq_sel = b_xquat[:, self.probe_link_idx]   # (W, P_tot, 4)
        x_pts = bx_sel + quat_rotate_gpu(bq_sel, self.probe_r_loc.unsqueeze(0).expand(W, P_tot, 3))
        p_worlds = rel_goal_to_world_gpu(
            root_p, root_q, self.probe_rel.unsqueeze(0).expand(W, P_tot, 3), self.morph["arena_bound"]
        )
        d0_norm = torch.linalg.norm(p_worlds - x_pts, dim=-1, keepdim=True) / L  # (W, P_tot, 1)

        jx = torch.cat(
            [
                post_8.unsqueeze(1).expand(W, P_tot, 8),
                self.probe_pt_tail.unsqueeze(0).expand(W, P_tot, self.K + 4),
                (self.probe_rel / L).unsqueeze(0).expand(W, P_tot, 3),
                d0_norm,
            ],
            dim=-1,
        ).reshape(W * P_tot, self.j_dim)

        l1, _ = self.judge1(jx)
        l2, _ = self.judge2(jx)
        c_pred = (0.5 * (torch.sigmoid(l1) + torch.sigmoid(l2))).view(W, self.G, self.n_probes_per_geom)
        geom_grid_c = c_pred.mean(dim=(0, 2))  # (G,)
        self.geom_competence.copy_(torch.clamp(0.75 * self.geom_competence + 0.25 * geom_grid_c, 0.02, 0.98))

        grid_all = float(geom_grid_c.mean().item())
        if upd <= 25:
            self.c_grid_mean = grid_all
            self.c_grid_fast = grid_all
            self.c_grid_slow = grid_all
            self.lp_global = 0.0
        else:
            self.c_grid_mean = grid_all
            self.c_grid_fast = 0.78 * self.c_grid_fast + 0.22 * grid_all
            self.c_grid_slow = 0.95 * self.c_grid_slow + 0.05 * grid_all
            self.lp_global = max(0.0, self.c_grid_fast - self.c_grid_slow)

            # Dynamic Target-Competence ("Excitement") Annealing:
            # When fixed-grid learning progress stalls (< 0.0025), dial target competence down toward 0.28
            # and boost epistemic uncertainty seeking to bridge contact-mode cliffs (e.g. kneeling -> standing)!
            if upd >= 60 and self.lp_global < 0.0025:
                self.cur_target_c = max(TUTOR_V5_MIN_C, self.cur_target_c - 0.025)
                self.cur_unc_beta = min(1.15, self.cur_unc_beta + 0.06)
            elif self.lp_global >= 0.0040:
                self.cur_target_c = min(TUTOR_V5_BASE_C, self.cur_target_c + 0.020)
                self.cur_unc_beta = max(0.55, self.cur_unc_beta - 0.05)

    def build_posture_summary_gpu(
        self,
        env: UniversalMjWarpEnv,
        wids: torch.Tensor,
        fatigue: torch.Tensor,
    ) -> torch.Tensor:
        """Compact 8D posture summary `(grav_ego[3], root_z/L, speed_xy/L, ang_spd/6, top_z/L, mean_fatigue)`."""
        M = int(wids.numel())
        root_p = env.xpos[wids, env._root_body_id]
        root_q = env.xquat[wids, env._root_body_id]
        grav_ego = _quat_rotate_inv(root_q, env._grav_world.expand(M, 3))
        if env._has_freejoint:
            fa = env._root_dof_adr
            spd = torch.linalg.norm(env.qvel[wids, fa : fa + 2], dim=-1) / self.L
            ang = torch.clamp(torch.linalg.norm(env.qvel[wids, fa + 3 : fa + 6], dim=-1) / 6.0, 0.0, 3.0)
        else:
            spd = torch.zeros(M, device=self.device)
            ang = torch.zeros(M, device=self.device)
        top_z = env.xpos[wids, env._top_body_id, 2] / self.L
        fat_m = fatigue[wids].mean(dim=-1)
        return torch.cat(
            [grav_ego, (root_p[:, 2:3] / self.L), spd.unsqueeze(-1), ang.unsqueeze(-1), top_z.unsqueeze(-1), fat_m.unsqueeze(-1)],
            dim=-1,
        )

    def build_posture_summary_cpu(
        self,
        env: BlindRobotEnv,
        fatigue_np: np.ndarray,
        device: torch.device,
    ) -> torch.Tensor:
        m, d = env.model, env.data
        root_bid = int(m.body(env._root_name).id)
        top_bid = int(m.body(env._top_body_name).id)
        rq = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        grav_ego = _quat_rotate_inv(rq, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))
        if env._root_freejoint_name is not None:
            fa = int(m.joint(env._root_freejoint_name).dofadr[0])
            spd = float(np.linalg.norm(d.qvel[fa : fa + 2])) / self.L
            ang = min(3.0, float(np.linalg.norm(d.qvel[fa + 3 : fa + 6])) / 6.0)
        else:
            spd, ang = 0.0, 0.0
        rz = float(d.xpos[root_bid, 2]) / self.L
        tz = float(d.xpos[top_bid, 2]) / self.L
        fm = float(np.mean(fatigue_np))
        tail = torch.tensor([[rz, spd, ang, tz, fm]], dtype=torch.float32, device=device)
        return torch.cat([grav_ego, tail], dim=-1)

    @torch.no_grad()
    def geom_sampling_probs(self) -> torch.Tensor:
        """Adaptive Weakest-Point Geom Distribution (`30%` Volume+Area floor + `70%` inverse competence)."""
        weakness = torch.clamp(1.0 - self.geom_competence, min=0.05).pow(1.5)
        # Weight weakness by sqrt(base_prior) so tiny & large geoms balance without neglecting weak spots
        w_adapt = weakness * torch.sqrt(self.morph["geom_base_prior"] + 0.02)
        w_adapt = w_adapt / torch.clamp(w_adapt.sum(), min=1e-8)
        probs = 0.30 * self.morph["geom_base_prior"] + 0.70 * w_adapt
        return probs / probs.sum()

    @torch.no_grad()
    def assign_goals_for_worlds(
        self,
        env: UniversalMjWarpEnv,
        wids: torch.Tensor,
        fatigue: torch.Tensor,
        w_geom_idx: torch.Tensor,
        w_link_idx: torch.Tensor,
        w_r_local: torch.Tensor,
        w_is_surf: torch.Tensor,
        w_target_world: torch.Tensor,
        w_goal_dur: torch.Tensor,
        w_pred_succ: torch.Tensor,
        w_judge_x0: torch.Tensor,
        w_is_naive: torch.Tensor | None = None,
    ) -> None:
        """Tutor AI (85%) + Tutor-Independent Naive `(3L)^3` Explorer (15%) goal assignment."""
        M = int(wids.numel())
        if M == 0:
            return
        dev = self.device
        L = self.L

        # 0. Draw `15%` Tutor-Independent Naive `(3L)^3` Explorer worlds vs `85%` Adaptive Tutor worlds
        is_naive = torch.rand(M, device=dev) < NAIVE_SAMPLER_PROB

        # 1. Sample physical collision geom: Weakest-Point Adaptive for Tutor (85%), Uniform 1/G for Naive (15%)
        g_probs = self.geom_sampling_probs()
        g_tutor = torch.multinomial(g_probs, M, replacement=True)
        g_naive = torch.randint(0, self.G, (M,), device=dev)
        g_idx = torch.where(is_naive, g_naive, g_tutor)
        is_surf = torch.rand(M, device=dev) < 0.50
        link_idx, r_loc, min_z = sample_continuous_geom_points_gpu(self.morph, g_idx, is_surf)

        # Current 3D world position of each world's newly chosen continuous body point
        b_xpos = env.xpos[wids][:, self.morph["robot_bids"]]
        b_xquat = env.xquat[wids][:, self.morph["robot_bids"]]
        ar_m = torch.arange(M, device=dev)
        x_pt_cur = b_xpos[ar_m, link_idx] + quat_rotate_gpu(b_xquat[ar_m, link_idx], r_loc)

        root_p = env.xpos[wids, env._root_body_id]
        root_q = env.xquat[wids, env._root_body_id]
        cos_p, sin_p = compute_horizontal_heading_gpu(root_q)
        wx_rel = x_pt_cur[:, 0] - root_p[:, 0]
        wy_rel = x_pt_cur[:, 1] - root_p[:, 1]
        dx_cur = cos_p * wx_rel + sin_p * wy_rel
        dy_cur = -sin_p * wx_rel + cos_p * wy_rel
        pt_rel_cur = torch.stack([dx_cur, dy_cur, x_pt_cur[:, 2]], dim=-1)  # (M, 3)

        # 2A. Propose `C = 32` Multi-Scale 3D Candidate Targets per world for Tutor:
        #     - 12 local `[0.05L .. 0.28L]` around current point
        #     - 12 medium `[0.25L .. 0.80L]` (climbing & striding)
        #     -  8 full `(3L)^3` global envelope `[-1.48L .. +1.48L]^2 x [min_z .. 1.48L]`
        C = 32
        dirs = torch.randn((M, 24, 3), device=dev)
        dirs = dirs / torch.clamp(torch.linalg.norm(dirs, dim=-1, keepdim=True), min=1e-6)
        r_loc12 = (0.05 + 0.23 * torch.rand((M, 12), device=dev)) * L
        r_med12 = (0.25 + 0.55 * torch.rand((M, 12), device=dev)) * L
        r_24 = torch.cat([r_loc12, r_med12], dim=1)
        cand_24 = pt_rel_cur.unsqueeze(1) + r_24.unsqueeze(-1) * dirs

        gx_8 = (2.0 * torch.rand((M, 8), device=dev) - 1.0) * (1.48 * L)
        gy_8 = (2.0 * torch.rand((M, 8), device=dev) - 1.0) * (1.48 * L)
        gz_8 = min_z.unsqueeze(1) + (1.48 * L - min_z.unsqueeze(1)) * torch.rand((M, 8), device=dev)
        cand_8 = torch.stack([gx_8, gy_8, gz_8], dim=-1)

        cands_rel = torch.cat([cand_24, cand_8], dim=1)  # (M, 32, 3)
        mz_exp = min_z.unsqueeze(1)
        under = cands_rel[:, :, 2] < mz_exp
        cands_rel[:, :, 2] = torch.where(under, mz_exp + (mz_exp - cands_rel[:, :, 2]), cands_rel[:, :, 2])
        cands_rel[:, :, 2] = torch.clamp(cands_rel[:, :, 2], max=1.50 * L)
        cands_rel[:, :, 0:2] = torch.clamp(cands_rel[:, :, 0:2], -1.50 * L, 1.50 * L)

        # 2B. Pure Naive `(3L)^3` Uniform Box Sample (`[-1.5L, +1.5L]^2 x [min_z, 1.5L]`) placed in slot 0 for `is_naive`!
        naive_rel = torch.stack(
            [
                (2.0 * torch.rand(M, device=dev) - 1.0) * (1.50 * L),
                (2.0 * torch.rand(M, device=dev) - 1.0) * (1.50 * L),
                min_z + (1.50 * L - min_z) * torch.rand(M, device=dev),
            ],
            dim=-1,
        )
        cands_rel[:, 0, :] = torch.where(is_naive.unsqueeze(-1), naive_rel, cands_rel[:, 0, :])

        cands_world = rel_goal_to_world_gpu(root_p, root_q, cands_rel, self.morph["arena_bound"])  # (M, 32, 3)
        d0_cands = torch.linalg.norm(cands_world - x_pt_cur.unsqueeze(1), dim=-1) / L  # (M, 32)

        # 3. Evaluate all `M x 32` candidates through Continuous-Precision Ensemble Judge `(J_1, J_2)`
        post_8 = self.build_posture_summary_gpu(env, wids, fatigue)  # (M, 8)
        oh_k = F.one_hot(link_idx, num_classes=self.K).float()       # (M, K)
        pt_head = torch.cat([post_8, oh_k, r_loc / L, is_surf.float().unsqueeze(-1)], dim=-1)  # (M, 12+K)
        pt_head_exp = pt_head.unsqueeze(1).expand(M, C, pt_head.shape[-1])
        jx = torch.cat([pt_head_exp, cands_rel / L, d0_cands.unsqueeze(-1)], dim=-1).reshape(M * C, self.j_dim)

        l1, _ = self.judge1(jx)
        l2, _ = self.judge2(jx)
        p1 = torch.sigmoid(l1).view(M, C)
        p2 = torch.sigmoid(l2).view(M, C)
        p_mean = 0.5 * (p1 + p2)
        p_unc = (p1 - p2).abs()

        # 4. Pedagogical Utility Selection for Tutor (85%), using Dynamic Excitement Target `self.cur_target_c`!
        zpd_u = (
            torch.exp(-0.5 * ((p_mean - self.cur_target_c) / TUTOR_SUCC_SIGMA).pow(2))
            + self.cur_unc_beta * p_unc
            + 0.09 * torch.clamp(d0_cands, 0.0, 1.5)
        )
        reh_u = p_mean + 0.25 * torch.clamp(d0_cands, 0.0, 0.9)
        unc_u = p_unc + 0.15 * torch.rand((M, C), device=dev)

        mode_draw = torch.rand(M, device=dev)
        pick_zpd = torch.argmax(zpd_u, dim=-1)
        pick_reh = torch.argmax(reh_u, dim=-1)
        pick_unc = torch.argmax(unc_u, dim=-1)
        tutor_c = torch.where(mode_draw < 0.80, pick_zpd, torch.where(mode_draw < 0.90, pick_reh, pick_unc))
        # Naive `(3L)^3` worlds deterministically take slot 0 (100% independent of Judge filtering!)
        best_c = torch.where(is_naive, torch.zeros_like(tutor_c), tutor_c)

        chosen_world = cands_world[ar_m, best_c]
        chosen_p = p_mean[ar_m, best_c]
        chosen_d0 = d0_cands[ar_m, best_c]
        jx_view = jx.view(M, C, self.j_dim)
        chosen_jx = jx_view[ar_m, best_c]

        # 5. Adaptive Expiration Clock: Judge-difficulty for Tutor; pure Euclidean distance clock for Naive `(3L)^3`!
        difficulty = torch.clamp(1.0 - chosen_p, 0.0, 1.0)
        tutor_dur = (T_MIN_TICKS + difficulty * float(T_MAX_TICKS - T_MIN_TICKS)).long()
        naive_dur = torch.clamp((150.0 + 320.0 * chosen_d0).long(), T_MIN_TICKS, T_MAX_TICKS)
        adapt_dur = torch.where(is_naive, naive_dur, tutor_dur)

        w_geom_idx[wids] = g_idx
        w_link_idx[wids] = link_idx
        w_r_local[wids] = r_loc
        w_is_surf[wids] = is_surf
        w_target_world[wids] = chosen_world
        w_goal_dur[wids] = adapt_dur
        w_pred_succ[wids] = chosen_p
        w_judge_x0[wids] = chosen_jx
        if w_is_naive is not None:
            w_is_naive[wids] = is_naive

    @torch.no_grad()
    def record_outcomes(
        self,
        done_jx: torch.Tensor,
        done_geoms: torch.Tensor,
        done_solved: torch.Tensor,
        done_comp: torch.Tensor,
        done_max_phi: torch.Tensor,
        done_target_z: torch.Tensor,
        done_d0_xy: torch.Tensor,
        done_is_naive: torch.Tensor | None = None,
    ) -> None:
        """Train Judge on ALL outcomes (including Naive `(3L)^3`!) while keeping geom competence unbiased!"""
        M = int(done_solved.numel())
        if M == 0:
            return
        self.total_attempts += M
        n_sol = int(done_solved.sum().item())
        self.total_solved += n_sol

        if done_is_naive is not None:
            self.naive_attempts += int(done_is_naive.sum().item())
            self.naive_solves += int((done_solved[done_is_naive] > 0.5).sum().item())

        if n_sol > 0:
            sol_mask = done_solved > 0.5
            self.max_solved_z = max(self.max_solved_z, float(done_target_z[sol_mask].max().item()))
            self.max_solved_xy = max(self.max_solved_xy, float(done_d0_xy[sol_mask].max().item()))

        # Before reference grid takes over at upd=20, update cold-start geom EMA ONLY on non-naive Tutor trials!
        for k_i in range(M):
            if done_is_naive is not None and bool(done_is_naive[k_i].item()):
                continue
            gi = int(done_geoms[k_i].item())
            self.geom_trials[gi] += 1.0
            if self.buf_size < 2048:
                self.geom_competence[gi] = 0.96 * self.geom_competence[gi] + 0.04 * float(done_comp[k_i].item())

        # Store continuous-precision competence `c in [0, 1]` for Judge training (YES for Naive + Tutor!)
        phi_norm = torch.clamp(done_max_phi / 5.0, 0.0, 1.0)
        idx = (torch.arange(M, device=self.device) + self.buf_ptr) % self.buf_cap
        self.buf_x[idx] = done_jx
        self.buf_solved[idx] = torch.clamp(done_comp, 0.0, 1.0)
        self.buf_phi[idx] = phi_norm
        self.buf_ptr = (self.buf_ptr + M) % self.buf_cap
        self.buf_size = min(self.buf_cap, self.buf_size + M)

    def train_judges_step(self, batch_size: int = 1024, steps: int = 3) -> float:
        """Supervised online training of `J_1, J_2` on distinct bootstrap minibatches (`< 0.5 ms`!)."""
        if self.buf_size < 128:
            return self.last_bce_loss
        tot_loss = 0.0
        bs = min(batch_size, self.buf_size)
        for _ in range(steps):
            i1 = torch.randint(0, self.buf_size, (bs,), device=self.device)
            i2 = torch.randint(0, self.buf_size, (bs,), device=self.device)
            l1, ph1 = self.judge1(self.buf_x[i1])
            l2, ph2 = self.judge2(self.buf_x[i2])
            loss1 = F.binary_cross_entropy_with_logits(l1, self.buf_solved[i1]) + 0.35 * F.mse_loss(ph1, self.buf_phi[i1])
            loss2 = F.binary_cross_entropy_with_logits(l2, self.buf_solved[i2]) + 0.35 * F.mse_loss(ph2, self.buf_phi[i2])
            loss = loss1 + loss2
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            tot_loss += float(loss.item()) * 0.5
        self.last_bce_loss = tot_loss / float(steps)
        return self.last_bce_loss

    @torch.no_grad()
    def propose_goal_cpu(
        self,
        env: BlindRobotEnv,
        morph_cpu: dict[str, Any],
        fatigue_np: np.ndarray,
        rng: np.random.Generator,
        device: torch.device,
        forced_geom_idx: int | None = None,
        target_succ: float | None = None,
    ) -> dict[str, Any]:
        """Single-world CPU Tutor query for live `watch.py` & deterministic 0-teleport evaluation."""
        if target_succ is None:
            target_succ = float(self.cur_target_c)
        m, d = env.model, env.data
        L = self.L
        root_bid = int(m.body(env._root_name).id)
        r_bids = morph_cpu["robot_bids_list"]

        if forced_geom_idx is not None:
            g_idx = int(forced_geom_idx)
        else:
            probs = self.geom_sampling_probs().cpu().numpy()
            g_idx = int(rng.choice(len(probs), p=probs / probs.sum()))

        is_surf = bool(rng.random() < 0.50)
        link_idx, r_loc_np, min_z, pt_label = sample_continuous_geom_point_cpu(morph_cpu, g_idx, is_surf, rng)
        x_pt_cur = active_point_world_cpu(d, r_bids, link_idx, r_loc_np)

        root_p = d.xpos[root_bid].copy()
        root_q = d.xquat[root_bid].copy()
        c0, s0 = compute_horizontal_heading_cpu(root_q)
        wx_r, wy_r = float(x_pt_cur[0] - root_p[0]), float(x_pt_cur[1] - root_p[1])
        pt_rel_cur = np.array([c0 * wx_r + s0 * wy_r, -s0 * wx_r + c0 * wy_r, float(x_pt_cur[2])], dtype=np.float32)

        C = 52
        cands_rel = np.zeros((C, 3), dtype=np.float32)
        for ci in range(C):
            if ci < 16:
                rad = float(rng.uniform(0.06, 0.30)) * L
                v = rng.standard_normal(3)
                v = v / max(float(np.linalg.norm(v)), 1e-6)
                cand = pt_rel_cur + rad * v
            elif ci < 36:
                rad = float(rng.uniform(0.28, 0.85)) * L
                v = rng.standard_normal(3)
                v = v / max(float(np.linalg.norm(v)), 1e-6)
                cand = pt_rel_cur + rad * v
            else:
                cand = np.array(
                    [
                        float(rng.uniform(-1.45 * L, 1.45 * L)),
                        float(rng.uniform(-1.45 * L, 1.45 * L)),
                        float(rng.uniform(min_z, 1.45 * L)),
                    ],
                    dtype=np.float32,
                )
            if cand[2] < min_z:
                cand[2] = min_z + (min_z - cand[2])
            cand[2] = min(1.48 * L, max(min_z, float(cand[2])))
            cand[0] = float(np.clip(cand[0], -1.48 * L, 1.48 * L))
            cand[1] = float(np.clip(cand[1], -1.48 * L, 1.48 * L))
            cands_rel[ci] = cand

        cands_world = np.stack(
            [rel_goal_to_world_cpu(root_p, root_q, cands_rel[ci], float(morph_cpu["arena_bound"])) for ci in range(C)],
            axis=0,
        )
        d0_cands = np.linalg.norm(cands_world - x_pt_cur[None, :], axis=-1) / L

        post_8 = self.build_posture_summary_cpu(env, fatigue_np, device)  # (1, 8)
        oh_k = F.one_hot(torch.tensor([link_idx], device=device), num_classes=self.K).float()
        r_loc_t = torch.as_tensor(r_loc_np / L, dtype=torch.float32, device=device).unsqueeze(0)
        sf_t = torch.tensor([[1.0 if is_surf else 0.0]], dtype=torch.float32, device=device)
        head_t = torch.cat([post_8, oh_k, r_loc_t, sf_t], dim=-1).expand(C, -1)
        jx = torch.cat(
            [
                head_t,
                torch.as_tensor(cands_rel / L, dtype=torch.float32, device=device),
                torch.as_tensor(d0_cands[:, None], dtype=torch.float32, device=device),
            ],
            dim=-1,
        )
        l1, _ = self.judge1(jx)
        l2, _ = self.judge2(jx)
        p1 = torch.sigmoid(l1).cpu().numpy()
        p2 = torch.sigmoid(l2).cpu().numpy()
        p_mean = 0.5 * (p1 + p2)
        p_unc = np.abs(p1 - p2)

        util = (
            np.exp(-0.5 * (((p_mean - target_succ) / TUTOR_SUCC_SIGMA) ** 2))
            + float(self.cur_unc_beta) * p_unc
            + 0.12 * np.clip(d0_cands, 0.0, 1.4)
        )
        pick = int(np.argmax(util))
        p_sel = float(p_mean[pick])
        u_sel = float(p_unc[pick])
        dur_ticks = int(T_MIN_TICKS + (1.0 - np.clip(p_sel, 0.0, 1.0)) * float(T_MAX_TICKS - T_MIN_TICKS))
        return {
            "geom_idx": g_idx,
            "link_idx": link_idx,
            "r_local": r_loc_np,
            "is_surface": is_surf,
            "label": pt_label,
            "p_world": cands_world[pick],
            "rel_goal": cands_rel[pick],
            "pred_succ": p_sel,
            "pred_unc": u_sel,
            "dur_ticks": dur_ticks,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "j_dim": self.j_dim,
            "judge1": self.judge1.state_dict(),
            "judge2": self.judge2.state_dict(),
            "opt": self.opt.state_dict(),
            "geom_competence": self.geom_competence.cpu(),
            "geom_trials": self.geom_trials.cpu(),
            "cur_target_c": self.cur_target_c,
            "cur_unc_beta": self.cur_unc_beta,
            "c_grid_mean": self.c_grid_mean,
            "c_grid_fast": self.c_grid_fast,
            "c_grid_slow": self.c_grid_slow,
            "lp_global": self.lp_global,
            "naive_solves": self.naive_solves,
            "naive_attempts": self.naive_attempts,
            "max_solved_z": self.max_solved_z,
            "max_solved_xy": self.max_solved_xy,
            "total_solved": self.total_solved,
            "total_attempts": self.total_attempts,
            "last_bce_loss": self.last_bce_loss,
        }

    def load_state(self, st: dict[str, Any]) -> None:
        self.judge1.load_state_dict(st["judge1"])
        self.judge2.load_state_dict(st["judge2"])
        if "opt" in st:
            self.opt.load_state_dict(st["opt"])
        self.geom_competence.copy_(st["geom_competence"].to(self.device))
        self.geom_trials.copy_(st["geom_trials"].to(self.device))
        self.cur_target_c = float(st.get("cur_target_c", TUTOR_V5_BASE_C))
        self.cur_unc_beta = float(st.get("cur_unc_beta", 0.55))
        self.c_grid_mean = float(st.get("c_grid_mean", 0.25))
        self.c_grid_fast = float(st.get("c_grid_fast", self.c_grid_mean))
        self.c_grid_slow = float(st.get("c_grid_slow", self.c_grid_mean))
        self.lp_global = float(st.get("lp_global", 0.0))
        self.naive_solves = int(st.get("naive_solves", 0))
        self.naive_attempts = int(st.get("naive_attempts", 0))
        self.max_solved_z = float(st.get("max_solved_z", self.max_solved_z))
        self.max_solved_xy = float(st.get("max_solved_xy", self.max_solved_xy))
        self.total_solved = int(st.get("total_solved", 0))
        self.total_attempts = int(st.get("total_attempts", 0))


# ----------------------------------------------------------------------
# 3. Actor-Critic & Basin-Hopping (`Hot Lévy Kick -> Cold PID Quench`)
# ----------------------------------------------------------------------

class GPURunningMeanStd(nn.Module):
    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(epsilon, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_count = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * (b_count / tot)
        m2 = self.var * self.count + b_var * b_count + delta.pow(2) * (self.count * b_count / tot)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot, min=1e-4))
        self.count.copy_(tot)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-5), -8.0, 8.0)


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ELU()])
        prev = h
    last = nn.Linear(prev, out_dim)
    nn.init.orthogonal_(last.weight, gain=0.01 if out_dim < 64 else 1.0)
    nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class SpatialKeypointActorCritic(nn.Module):
    """Legacy v1/v2 Actor-Critic preserved so older checkpoints still load in `watch.py`."""

    def __init__(self, in_dim: int, act_dim: int, hidden: tuple[int, ...] = (512, 256, 128)) -> None:
        super().__init__()
        self.obs_rms = GPURunningMeanStd((in_dim,))
        self.actor = _mlp(in_dim, hidden, act_dim)
        self.critic = _mlp(in_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.55))

    @torch.no_grad()
    def act_deterministic(self, raw_in: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(self.obs_rms.normalize(raw_in)))


class BoredomReheatingActorCritic(nn.Module):
    """PID + Basin-Hopping Bilinear Lévy Strategy Actor-Critic (shared by v3 and v4)."""

    def __init__(
        self,
        in_dim: int,
        act_dim: int,
        z_dim: int = Z_TRY_DIM,
        hidden: tuple[int, ...] = (512, 256, 128),
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.base_dim = in_dim - z_dim

        self.obs_rms = GPURunningMeanStd((self.base_dim,))
        trunk_layers: list[nn.Module] = []
        prev = self.base_dim
        for h in hidden:
            trunk_layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ELU()])
            prev = h
        self.actor_trunk = nn.Sequential(*trunk_layers)
        self.actor_mean = nn.Linear(prev, act_dim)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)

        self.strategy_head = nn.Linear(prev, act_dim * z_dim)
        nn.init.orthogonal_(self.strategy_head.weight, gain=0.42)
        nn.init.zeros_(self.strategy_head.bias)

        self.critic = _mlp(in_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.55))

    def _forward_mu_and_critic_in(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_raw = raw_in[:, : self.base_dim]
        z_try = raw_in[:, self.base_dim :]
        base_norm = self.obs_rms.normalize(base_raw)
        h = self.actor_trunk(base_norm)
        base_logits = self.actor_mean(h)
        G = torch.tanh(self.strategy_head(h)).view(-1, self.act_dim, self.z_dim)
        strat_shift = torch.bmm(G, z_try.unsqueeze(-1)).squeeze(-1)
        mu = torch.tanh(base_logits + 0.85 * strat_shift)
        critic_in = torch.cat([base_norm, torch.clamp(z_try, -4.0, 4.0)], dim=-1)
        return mu, critic_in

    def act_and_value(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, critic_in = self._forward_mu_and_critic_in(raw_in)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.25))
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        return a, dist.log_prob(a).sum(dim=-1), self.critic(critic_in).squeeze(-1)

    def evaluate(self, raw_in: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, critic_in = self._forward_mu_and_critic_in(raw_in)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.25))
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic(critic_in).squeeze(-1)

    @torch.no_grad()
    def value_only(self, raw_in: torch.Tensor) -> torch.Tensor:
        base_norm = self.obs_rms.normalize(raw_in[:, : self.base_dim])
        critic_in = torch.cat([base_norm, torch.clamp(raw_in[:, self.base_dim :], -4.0, 4.0)], dim=-1)
        return self.critic(critic_in).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, raw_in: torch.Tensor) -> torch.Tensor:
        mu, _ = self._forward_mu_and_critic_in(raw_in)
        return mu


def compute_boredom_temp_gpu(stall_steps: torch.Tensor, quench_rem: torch.Tensor, d_phase: torch.Tensor, L: float) -> torch.Tensor:
    """Basin-Hopping Temperature: `0` during cold PID exploitation quench or near bullseye; rises with stall."""
    active = (d_phase > 0.042 * L) & (quench_rem <= 0)
    return torch.tanh(torch.clamp(stall_steps.float() - 22.0, min=0.0) / 38.0) * active.float()


def compute_boredom_temp_cpu(stall_steps: int, quench_rem: int, d_phase: float, L: float) -> float:
    if d_phase <= 0.042 * L or quench_rem > 0 or stall_steps <= 22:
        return 0.0
    return math.tanh((float(stall_steps) - 22.0) / 38.0)


@torch.no_grad()
def step_basin_hopping_levy_gpu(
    stall_steps: torch.Tensor,
    d_phase: torch.Tensor,
    L: float,
    z_try: torch.Tensor,
    z_rem: torch.Tensor,
    quench_rem: torch.Tensor,
) -> torch.Tensor:
    """Alternating `Hot Lévy Macro-Kick (0.4-2.6s) -> Cold T=0 PID Quench (2.0s)` Basin-Hopping controller!"""
    near_goal = d_phase <= 0.042 * L
    if bool(near_goal.any()):
        z_try[near_goal] = 0.0
        z_rem[near_goal] = 0
        quench_rem[near_goal] = 0

    # 1. Worlds currently in Cold PID Quench (`quench_rem > 0`): keep `z_try = 0` so policy exploits new posture!
    in_quench = (~near_goal) & (quench_rem > 0)
    if bool(in_quench.any()):
        quench_rem[in_quench] -= 1
        z_try[in_quench] = 0.0
        z_rem[in_quench] = 0

    # 2. Worlds eligible for Hot Lévy Macro-Kick
    T_raw = compute_boredom_temp_gpu(stall_steps, quench_rem, d_phase, L)
    cold = T_raw < 0.05
    if bool(cold.any()):
        z_try[cold] = 0.0
        z_rem[cold] = 0

    hot_running = (~cold) & (z_rem > 0)
    if bool(hot_running.any()):
        z_rem[hot_running] -= 1
        # The exact tick a Hot Lévy Kick finishes (`z_rem == 0`), transition into `2.0s` Cold PID Quench!
        just_finished_kick = hot_running & (z_rem == 0)
        if bool(just_finished_kick.any()):
            quench_rem[just_finished_kick] = QUENCH_TICKS
            z_try[just_finished_kick] = 0.0

    need_new_kick = (~cold) & (quench_rem <= 0) & (z_rem <= 0) & (~hot_running)
    if bool(need_new_kick.any()):
        ids = torch.where(need_new_kick)[0]
        M = int(ids.numel())
        dev = z_try.device
        u_dur = torch.clamp(torch.rand(M, device=dev), min=1e-4, max=1.0)
        dur = torch.clamp((10.0 * u_dur.pow(-1.0 / 1.55)).long(), 10, 65)
        g_num = torch.randn((M, Z_TRY_DIM), device=dev)
        chi2_df2 = 0.5 * (torch.randn((M, 1), device=dev).pow(2) + torch.randn((M, 1), device=dev).pow(2))
        levy_vec = g_num / torch.sqrt(chi2_df2 + 0.04)
        z_try[ids] = torch.clamp(T_raw[ids].unsqueeze(-1) * levy_vec, -3.5, 3.5)
        z_rem[ids] = dur

    return compute_boredom_temp_gpu(stall_steps, quench_rem, d_phase, L)


def step_basin_hopping_levy_cpu(
    stall_steps: int,
    d_phase: float,
    L: float,
    z_try_np: np.ndarray,
    z_rem: int,
    quench_rem: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int, float]:
    """Exact CPU mirror of `step_basin_hopping_levy_gpu`."""
    if d_phase <= 0.042 * L:
        return np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
    if quench_rem > 0:
        return np.zeros(Z_TRY_DIM, dtype=np.float32), 0, quench_rem - 1, 0.0
    T_raw = compute_boredom_temp_cpu(stall_steps, 0, d_phase, L)
    if T_raw < 0.05:
        return np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
    if z_rem > 0:
        z_rem -= 1
        if z_rem == 0:
            return np.zeros(Z_TRY_DIM, dtype=np.float32), 0, QUENCH_TICKS, 0.0
        return z_try_np, z_rem, 0, T_raw
    u_dur = max(1e-4, float(rng.random()))
    z_rem = int(np.clip(int(10.0 * (u_dur ** (-1.0 / 1.55))), 10, 65))
    g_num = rng.standard_normal(Z_TRY_DIM)
    chi2_df2 = 0.5 * float(rng.standard_normal() ** 2 + rng.standard_normal() ** 2)
    levy_vec = g_num / math.sqrt(chi2_df2 + 0.04)
    z_try_np = np.clip(T_raw * levy_vec, -3.5, 3.5).astype(np.float32)
    return z_try_np, z_rem, 0, T_raw


# ----------------------------------------------------------------------
# 4. v4 Continuous-Point + PID + Basin-Hopping Feature Builders (+ Legacy Exports)
# ----------------------------------------------------------------------

def build_v4_input_gpu(
    env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    blind_obs: torch.Tensor,
    fatigue: torch.Tensor,
    prev_body_xpos: torch.Tensor,
    prev_body_xquat: torch.Tensor,
    cur_body_xpos: torch.Tensor,
    cur_body_xquat: torch.Tensor,
    w_link_idx: torch.Tensor,
    w_r_local: torch.Tensor,
    w_is_surf: torch.Tensor,
    p_world: torch.Tensor,
    pid_int_ego: torch.Tensor,
    max_phi_so_far: torch.Tensor,
    T_bored: torch.Tensor,
    z_try: torch.Tensor,
    rem_frac: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build v4 Markov state with continuous `(one_hot(b), r_local/L, is_surf)`, `PID`, record gap, & `z_try`."""
    N = env.num_envs
    K = morph["K"]
    L = morph["L_span"]
    dt = float(env.model.opt.timestep * env.frame_skip)

    root_pos = env.xpos[:, env._root_body_id]
    root_quat = env.xquat[:, env._root_body_id]
    grav_ego = _quat_rotate_inv(root_quat, env._grav_world.expand(N, 3))

    if env._has_freejoint:
        fa = env._root_dof_adr
        v_world = env.qvel[:, fa : fa + 3]
        w_ego = env.qvel[:, fa + 3 : fa + 6]
        v_ego = _quat_rotate_inv(root_quat, v_world) / L
        w_norm = torch.clamp(w_ego / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((N, 3), device=env.device)
        w_norm = torch.zeros((N, 3), device=env.device)

    x_pt = active_point_world_gpu(cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local)
    prev_x_pt = active_point_world_gpu(prev_body_xpos, prev_body_xquat, w_link_idx, w_r_local)
    dx_1step = x_pt - prev_x_pt

    oh_b = F.one_hot(w_link_idx, num_classes=K).float()
    r_loc_norm = w_r_local / L

    dp_w = p_world - x_pt
    d_pos = torch.linalg.norm(dp_w, dim=-1)
    # 2-tick kinetic braking scale (`2 * dx_1step`) prevents high-speed fly-by / touch-and-go reward cheating!
    d_vel_2step = 2.0 * torch.linalg.norm(dx_1step, dim=-1)
    d_phase = torch.hypot(d_pos, d_vel_2step)

    dp_ego = _quat_rotate_inv(root_quat, dp_w) / L
    dir_ego = _quat_rotate_inv(root_quat, dp_w / (d_pos.unsqueeze(-1) + LOG_EPS * L))
    vel_pt_ego = torch.clamp(_quat_rotate_inv(root_quat, dx_1step / max(dt, 1e-4)) / L, -6.0, 6.0)
    rel_pt_ego = _quat_rotate_inv(root_quat, x_pt - root_pos) / L

    log_d_pos = torch.log(d_pos / L + LOG_EPS)
    log_d_phase = torch.log(d_phase / L + LOG_EPS)
    phi_now = -log_d_phase
    record_gap = torch.clamp(max_phi_so_far - phi_now, 0.0, 6.0) / 3.0

    meta = torch.stack(
        [
            w_is_surf.float(),
            x_pt[:, 2] / L,
            (p_world[:, 2] - x_pt[:, 2]) / L,
            d_pos / L,
            log_d_pos / 3.5,
            log_d_phase / 3.5,
            max_phi_so_far / 3.5,
            record_gap,
            T_bored,
            rem_frac,
        ],
        dim=-1,
    )

    feat = torch.cat(
        [
            blind_obs,
            fatigue,
            grav_ego,
            v_ego,
            w_norm,
            oh_b,
            r_loc_norm,
            rel_pt_ego,
            dp_ego,
            pid_int_ego,
            dir_ego,
            vel_pt_ego,
            meta,
            z_try,
        ],
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, d_phase, dp_ego, x_pt


def build_v4_input_cpu(
    env: BlindRobotEnv,
    morph_cpu: dict[str, Any],
    blind_obs_np: np.ndarray,
    fatigue_np: np.ndarray,
    prev_body_xpos_np: np.ndarray,
    prev_body_xquat_np: np.ndarray,
    link_idx: int,
    r_local_np: np.ndarray,
    is_surf: bool,
    p_world_np: np.ndarray,
    pid_int_ego_np: np.ndarray,
    max_phi_so_far: float,
    T_bored: float,
    z_try_np: np.ndarray,
    rem_frac: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, float, float, np.ndarray, np.ndarray]:
    """Exact single-world CPU mirror of `build_v4_input_gpu`."""
    m, d = env.model, env.data
    K = int(morph_cpu["K"])
    L = float(morph_cpu["L_span"])
    r_bids = morph_cpu["robot_bids_list"]
    dt = float(m.opt.timestep * env.frame_skip)
    root_bid = int(m.body(env._root_name).id)

    root_pos = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    root_quat = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_ego = _quat_rotate_inv(root_quat, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))

    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego = _quat_rotate_inv(root_quat, vw) / L
        w_norm = torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((1, 3), device=device)
        w_norm = torch.zeros((1, 3), device=device)

    x_pt_np = active_point_world_cpu(d, r_bids, link_idx, r_local_np)
    prev_x_pt_np = prev_body_xpos_np[link_idx] + quat_rotate_cpu(prev_body_xquat_np[link_idx], r_local_np.astype(np.float64))
    dx_1step_np = x_pt_np - prev_x_pt_np

    oh_b = F.one_hot(torch.tensor([link_idx], device=device), num_classes=K).float()
    r_loc_norm = torch.as_tensor(r_local_np / L, dtype=torch.float32, device=device).unsqueeze(0)

    x_pt = torch.as_tensor(x_pt_np, dtype=torch.float32, device=device).unsqueeze(0)
    dx_1step = torch.as_tensor(dx_1step_np, dtype=torch.float32, device=device).unsqueeze(0)
    p_t = torch.as_tensor(p_world_np, dtype=torch.float32, device=device).unsqueeze(0)

    dp_w = p_t - x_pt
    d_pos = float(torch.linalg.norm(dp_w, dim=-1).item())
    d_vel_2step = 2.0 * float(torch.linalg.norm(dx_1step, dim=-1).item())
    d_phase = math.hypot(d_pos, d_vel_2step)

    dp_ego = _quat_rotate_inv(root_quat, dp_w) / L
    dp_ego_np = dp_ego.squeeze(0).cpu().numpy()
    dir_ego = _quat_rotate_inv(root_quat, dp_w / (d_pos + LOG_EPS * L))
    vel_pt_ego = torch.clamp(_quat_rotate_inv(root_quat, dx_1step / max(dt, 1e-4)) / L, -6.0, 6.0)
    rel_pt_ego = _quat_rotate_inv(root_quat, x_pt - root_pos) / L

    log_d_pos = math.log(d_pos / L + LOG_EPS)
    log_d_phase = math.log(d_phase / L + LOG_EPS)
    phi_now = -log_d_phase
    record_gap = min(6.0, max(0.0, max_phi_so_far - phi_now)) / 3.0

    meta = torch.tensor(
        [[
            1.0 if is_surf else 0.0,
            float(x_pt_np[2]) / L,
            float(p_world_np[2] - x_pt_np[2]) / L,
            d_pos / L,
            log_d_pos / 3.5,
            log_d_phase / 3.5,
            max_phi_so_far / 3.5,
            record_gap,
            T_bored,
            rem_frac,
        ]],
        dtype=torch.float32,
        device=device,
    )

    feat = torch.cat(
        [
            torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device),
            torch.as_tensor(fatigue_np[None], dtype=torch.float32, device=device),
            grav_ego,
            v_ego,
            w_norm,
            oh_b,
            r_loc_norm,
            rel_pt_ego,
            dp_ego,
            torch.as_tensor(pid_int_ego_np[None], dtype=torch.float32, device=device),
            dir_ego,
            vel_pt_ego,
            meta,
            torch.as_tensor(z_try_np[None], dtype=torch.float32, device=device),
        ],
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, d_phase, dp_ego_np, x_pt_np


def build_v5_input_gpu(
    env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    blind_obs: torch.Tensor,
    fatigue: torch.Tensor,
    c_pain: torch.Tensor,
    l_pain: torch.Tensor,
    prev_body_xpos: torch.Tensor,
    prev_body_xquat: torch.Tensor,
    cur_body_xpos: torch.Tensor,
    cur_body_xquat: torch.Tensor,
    w_link_idx: torch.Tensor,
    w_r_local: torch.Tensor,
    w_is_surf: torch.Tensor,
    p_world: torch.Tensor,
    pid_int_ego: torch.Tensor,
    max_phi_so_far: torch.Tensor,
    T_bored: torch.Tensor,
    z_try: torch.Tensor,
    rem_frac: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build v5 Markov state: v4 continuous-point + PID + Basin-Hopping PLUS real-time Contact & Ligament Nociceptors!"""
    N = env.num_envs
    K = morph["K"]
    L = morph["L_span"]
    dt = float(env.model.opt.timestep * env.frame_skip)

    root_pos = env.xpos[:, env._root_body_id]
    root_quat = env.xquat[:, env._root_body_id]
    grav_ego = _quat_rotate_inv(root_quat, env._grav_world.expand(N, 3))

    if env._has_freejoint:
        fa = env._root_dof_adr
        v_world = env.qvel[:, fa : fa + 3]
        w_ego = env.qvel[:, fa + 3 : fa + 6]
        v_ego = _quat_rotate_inv(root_quat, v_world) / L
        w_norm = torch.clamp(w_ego / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((N, 3), device=env.device)
        w_norm = torch.zeros((N, 3), device=env.device)

    x_pt = active_point_world_gpu(cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local)
    prev_x_pt = active_point_world_gpu(prev_body_xpos, prev_body_xquat, w_link_idx, w_r_local)
    dx_1step = x_pt - prev_x_pt

    oh_b = F.one_hot(w_link_idx, num_classes=K).float()
    r_loc_norm = w_r_local / L

    dp_w = p_world - x_pt
    d_pos = torch.linalg.norm(dp_w, dim=-1)
    d_vel_2step = 2.0 * torch.linalg.norm(dx_1step, dim=-1)
    d_phase = torch.hypot(d_pos, d_vel_2step)

    dp_ego = _quat_rotate_inv(root_quat, dp_w) / L
    dir_ego = _quat_rotate_inv(root_quat, dp_w / (d_pos.unsqueeze(-1) + LOG_EPS * L))
    vel_pt_ego = torch.clamp(_quat_rotate_inv(root_quat, dx_1step / max(dt, 1e-4)) / L, -6.0, 6.0)
    rel_pt_ego = _quat_rotate_inv(root_quat, x_pt - root_pos) / L

    log_d_pos = torch.log(d_pos / L + LOG_EPS)
    log_d_phase = torch.log(d_phase / L + LOG_EPS)
    phi_now = -log_d_phase
    record_gap = torch.clamp(max_phi_so_far - phi_now, 0.0, 6.0) / 3.0

    noc_contact = torch.log1p(torch.clamp(c_pain, min=0.0)) / 2.5
    noc_ligament = torch.log1p(torch.clamp(l_pain, min=0.0)) / 2.5

    meta = torch.stack(
        [
            w_is_surf.float(),
            x_pt[:, 2] / L,
            (p_world[:, 2] - x_pt[:, 2]) / L,
            d_pos / L,
            log_d_pos / 3.5,
            log_d_phase / 3.5,
            max_phi_so_far / 3.5,
            record_gap,
            T_bored,
            rem_frac,
            noc_contact,
            noc_ligament,
        ],
        dim=-1,
    )

    feat = torch.cat(
        [
            blind_obs,
            fatigue,
            grav_ego,
            v_ego,
            w_norm,
            oh_b,
            r_loc_norm,
            rel_pt_ego,
            dp_ego,
            pid_int_ego,
            dir_ego,
            vel_pt_ego,
            meta,
            z_try,
        ],
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, d_phase, dp_ego, x_pt


def build_v5_input_cpu(
    env: BlindRobotEnv,
    morph_cpu: dict[str, Any],
    blind_obs_np: np.ndarray,
    fatigue_np: np.ndarray,
    c_pain: float,
    l_pain: float,
    prev_body_xpos_np: np.ndarray,
    prev_body_xquat_np: np.ndarray,
    link_idx: int,
    r_local_np: np.ndarray,
    is_surf: bool,
    p_world_np: np.ndarray,
    pid_int_ego_np: np.ndarray,
    max_phi_so_far: float,
    T_bored: float,
    z_try_np: np.ndarray,
    rem_frac: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, float, float, np.ndarray, np.ndarray]:
    """Exact single-world CPU mirror of `build_v5_input_gpu`."""
    m, d = env.model, env.data
    K = int(morph_cpu["K"])
    L = float(morph_cpu["L_span"])
    r_bids = morph_cpu["robot_bids_list"]
    dt = float(m.opt.timestep * env.frame_skip)
    root_bid = int(m.body(env._root_name).id)

    root_pos = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    root_quat = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_ego = _quat_rotate_inv(root_quat, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))

    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego = _quat_rotate_inv(root_quat, vw) / L
        w_norm = torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((1, 3), device=device)
        w_norm = torch.zeros((1, 3), device=device)

    x_pt_np = active_point_world_cpu(d, r_bids, link_idx, r_local_np)
    prev_x_pt_np = prev_body_xpos_np[link_idx] + quat_rotate_cpu(prev_body_xquat_np[link_idx], r_local_np.astype(np.float64))
    dx_1step_np = x_pt_np - prev_x_pt_np

    oh_b = F.one_hot(torch.tensor([link_idx], device=device), num_classes=K).float()
    r_loc_norm = torch.as_tensor(r_local_np / L, dtype=torch.float32, device=device).unsqueeze(0)

    x_pt = torch.as_tensor(x_pt_np, dtype=torch.float32, device=device).unsqueeze(0)
    dx_1step = torch.as_tensor(dx_1step_np, dtype=torch.float32, device=device).unsqueeze(0)
    p_t = torch.as_tensor(p_world_np, dtype=torch.float32, device=device).unsqueeze(0)

    dp_w = p_t - x_pt
    d_pos = float(torch.linalg.norm(dp_w, dim=-1).item())
    d_vel_2step = 2.0 * float(torch.linalg.norm(dx_1step, dim=-1).item())
    d_phase = math.hypot(d_pos, d_vel_2step)

    dp_ego = _quat_rotate_inv(root_quat, dp_w) / L
    dp_ego_np = dp_ego.squeeze(0).cpu().numpy()
    dir_ego = _quat_rotate_inv(root_quat, dp_w / (d_pos + LOG_EPS * L))
    vel_pt_ego = torch.clamp(_quat_rotate_inv(root_quat, dx_1step / max(dt, 1e-4)) / L, -6.0, 6.0)
    rel_pt_ego = _quat_rotate_inv(root_quat, x_pt - root_pos) / L

    log_d_pos = math.log(d_pos / L + LOG_EPS)
    log_d_phase = math.log(d_phase / L + LOG_EPS)
    phi_now = -log_d_phase
    record_gap = min(6.0, max(0.0, max_phi_so_far - phi_now)) / 3.0

    noc_c = math.log1p(max(0.0, c_pain)) / 2.5
    noc_l = math.log1p(max(0.0, l_pain)) / 2.5

    meta = torch.tensor(
        [[
            1.0 if is_surf else 0.0,
            float(x_pt_np[2]) / L,
            float(p_world_np[2] - x_pt_np[2]) / L,
            d_pos / L,
            log_d_pos / 3.5,
            log_d_phase / 3.5,
            max_phi_so_far / 3.5,
            record_gap,
            T_bored,
            rem_frac,
            noc_c,
            noc_l,
        ]],
        dtype=torch.float32,
        device=device,
    )

    feat = torch.cat(
        [
            torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device),
            torch.as_tensor(fatigue_np[None], dtype=torch.float32, device=device),
            grav_ego,
            v_ego,
            w_norm,
            oh_b,
            r_loc_norm,
            rel_pt_ego,
            dp_ego,
            torch.as_tensor(pid_int_ego_np[None], dtype=torch.float32, device=device),
            dir_ego,
            vel_pt_ego,
            meta,
            torch.as_tensor(z_try_np[None], dtype=torch.float32, device=device),
        ],
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, d_phase, dp_ego_np, x_pt_np


def update_pid_integral_gpu(pid_int_ego: torch.Tensor, dp_ego: torch.Tensor) -> torch.Tensor:
    return torch.clamp(
        PID_INT_LAMBDA * pid_int_ego + (1.0 - PID_INT_LAMBDA) * torch.clamp(dp_ego, -1.0, 1.0),
        -1.0,
        1.0,
    )


def update_pid_integral_cpu(pid_int_ego_np: np.ndarray, dp_ego_np: np.ndarray) -> np.ndarray:
    return np.clip(
        PID_INT_LAMBDA * pid_int_ego_np + (1.0 - PID_INT_LAMBDA) * np.clip(dp_ego_np, -1.0, 1.0),
        -1.0,
        1.0,
    ).astype(np.float32)


def update_muscle_fatigue_cpu(fatigue_np: np.ndarray, blind_obs_np: np.ndarray, act_dim: int) -> np.ndarray:
    tau_norm = np.clip(blind_obs_np[-2 * act_dim : -act_dim], -1.0, 1.0)
    return (FATIGUE_LAMBDA * fatigue_np + (1.0 - FATIGUE_LAMBDA) * (tau_norm ** 2)).astype(np.float32)


# Keep v1/v2/v3 CPU helpers exported so existing checkpoints remain 100% playable in `watch.py`
def compute_all_body_points_cpu(d: mujoco.MjData, morph_cpu: dict[str, Any]) -> np.ndarray:
    r_bids = morph_cpu["robot_bids_list"]
    pt_link = np.asarray(morph_cpu["pt_link_np"], dtype=np.int64)
    pt_loc = np.asarray(morph_cpu["pt_local_np"], dtype=np.float64)
    b_mjc = [r_bids[int(li)] for li in pt_link]
    return d.xpos[b_mjc] + quat_rotate_cpu(d.xquat[b_mjc], pt_loc)


def step_levy_boredom_macro_cpu(T_bored: float, z_try_np: np.ndarray, z_rem: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    if T_bored < 0.05:
        return np.zeros(Z_TRY_DIM, dtype=np.float32), 0
    z_rem -= 1
    if z_rem <= 0:
        u_dur = max(1e-4, float(rng.random()))
        z_rem = int(np.clip(int(10.0 * (u_dur ** (-1.0 / 1.55))), 10, 65))
        g_num = rng.standard_normal(Z_TRY_DIM)
        chi2_df2 = 0.5 * float(rng.standard_normal() ** 2 + rng.standard_normal() ** 2)
        z_try_np = np.clip(T_bored * (g_num / math.sqrt(chi2_df2 + 0.04)), -3.5, 3.5).astype(np.float32)
    return z_try_np, z_rem


def build_v3_input_cpu(
    env: BlindRobotEnv, morph_cpu: dict[str, Any], blind_obs_np: np.ndarray, fatigue_np: np.ndarray,
    prev_all_pts_np: np.ndarray, cur_all_pts_np: np.ndarray, pt_idx: int, p_world_np: np.ndarray,
    pid_int_ego_np: np.ndarray, max_phi_so_far: float, stall_steps: int, z_try_np: np.ndarray,
    rem_frac: float = 1.0, device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, float, float, np.ndarray, float]:
    m, d = env.model, env.data
    K, L = int(morph_cpu["K"]), float(morph_cpu["L_span"])
    dt = float(m.opt.timestep * env.frame_skip)
    root_bid = int(m.body(env._root_name).id)
    root_pos = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    root_quat = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_ego = _quat_rotate_inv(root_quat, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))
    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego, w_norm = _quat_rotate_inv(root_quat, vw) / L, torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego, w_norm = torch.zeros((1, 3), device=device), torch.zeros((1, 3), device=device)
    x_pt_np, dx_1step_np = cur_all_pts_np[pt_idx], cur_all_pts_np[pt_idx] - prev_all_pts_np[pt_idx]
    b_idx = int(morph_cpu["pt_link_np"][pt_idx])
    r_loc_norm = torch.as_tensor(morph_cpu["pt_local_np"][pt_idx] / L, dtype=torch.float32, device=device).unsqueeze(0)
    oh_b = F.one_hot(torch.tensor([b_idx], device=device), num_classes=K).float()
    x_pt = torch.as_tensor(x_pt_np, dtype=torch.float32, device=device).unsqueeze(0)
    dx_1step = torch.as_tensor(dx_1step_np, dtype=torch.float32, device=device).unsqueeze(0)
    p_t = torch.as_tensor(p_world_np, dtype=torch.float32, device=device).unsqueeze(0)
    dp_w = p_t - x_pt
    d_pos = float(torch.linalg.norm(dp_w, dim=-1).item())
    d_phase = math.hypot(d_pos, float(torch.linalg.norm(dx_1step, dim=-1).item()))
    dp_ego = _quat_rotate_inv(root_quat, dp_w) / L
    dp_ego_np = dp_ego.squeeze(0).cpu().numpy()
    dir_ego = _quat_rotate_inv(root_quat, dp_w / (d_pos + LOG_EPS * L))
    vel_pt_ego = torch.clamp(_quat_rotate_inv(root_quat, dx_1step / max(dt, 1e-4)) / L, -6.0, 6.0)
    rel_pt_ego = _quat_rotate_inv(root_quat, x_pt - root_pos) / L
    log_d_pos, log_d_phase = math.log(d_pos / L + LOG_EPS), math.log(d_phase / L + LOG_EPS)
    T_b = 0.0 if (d_phase <= 0.042 * L or stall_steps <= 20) else math.tanh((stall_steps - 20.0) / 40.0)
    meta = torch.tensor([[float(x_pt_np[2])/L, float(p_world_np[2]-x_pt_np[2])/L, d_pos/L, log_d_pos/3.5, log_d_phase/3.5, max_phi_so_far/3.5, min(6.0, max(0.0, max_phi_so_far + log_d_phase))/3.0, T_b, rem_frac]], dtype=torch.float32, device=device)
    feat = torch.cat([torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device), torch.as_tensor(fatigue_np[None], dtype=torch.float32, device=device), grav_ego, v_ego, w_norm, oh_b, r_loc_norm, rel_pt_ego, dp_ego, torch.as_tensor(pid_int_ego_np[None], dtype=torch.float32, device=device), dir_ego, vel_pt_ego, meta, torch.as_tensor(z_try_np[None], dtype=torch.float32, device=device)], dim=-1)
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, d_phase, dp_ego_np, T_b


def build_single_target_input_cpu(
    env: BlindRobotEnv, morph_cpu: dict[str, Any], blind_obs_np: np.ndarray, fatigue_np: np.ndarray,
    prev_all_link_pos_np: np.ndarray, b_idx: int, p_world_np: np.ndarray, rem_frac: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, float, float, np.ndarray]:
    m, d = env.model, env.data
    K, L, r_bids = int(morph_cpu["K"]), float(morph_cpu["L_span"]), morph_cpu["robot_bids_list"]
    dt = float(m.opt.timestep * env.frame_skip)
    root_bid = int(m.body(env._root_name).id)
    root_pos = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    root_quat = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_ego = _quat_rotate_inv(root_quat, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))
    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego, w_norm = _quat_rotate_inv(root_quat, vw) / L, torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego, w_norm = torch.zeros((1, 3), device=device), torch.zeros((1, 3), device=device)
    cur_all_np = d.xpos[r_bids].copy()
    x_b_np, dx_1step_np = cur_all_np[b_idx], cur_all_np[b_idx] - prev_all_link_pos_np[b_idx]
    x_b = torch.as_tensor(x_b_np, dtype=torch.float32, device=device).unsqueeze(0)
    dx_1step = torch.as_tensor(dx_1step_np, dtype=torch.float32, device=device).unsqueeze(0)
    p_t = torch.as_tensor(p_world_np, dtype=torch.float32, device=device).unsqueeze(0)
    dp_w = p_t - x_b
    d_pos = float(torch.linalg.norm(dp_w, dim=-1).item())
    d_phase = math.hypot(d_pos, float(torch.linalg.norm(dx_1step, dim=-1).item()))
    z_info = torch.tensor([[float(x_b_np[2])/L, float(p_world_np[2]-x_b_np[2])/L, d_pos/L, math.log(d_pos/L+LOG_EPS)/3.5, math.log(d_phase/L+LOG_EPS)/3.5]], dtype=torch.float32, device=device)
    oh_b = F.one_hot(torch.tensor([b_idx], device=device), num_classes=K).float()
    feat = torch.cat([torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device), torch.as_tensor(fatigue_np[None], dtype=torch.float32, device=device), grav_ego, v_ego, w_norm, oh_b, _quat_rotate_inv(root_quat, x_b - root_pos)/L, _quat_rotate_inv(root_quat, dp_w)/L, _quat_rotate_inv(root_quat, dp_w/(d_pos+LOG_EPS*L)), torch.clamp(_quat_rotate_inv(root_quat, dx_1step/max(dt,1e-4))/L, -6.0, 6.0), z_info, torch.tensor([[rem_frac]], dtype=torch.float32, device=device)], dim=-1)
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, d_phase, cur_all_np


def build_policy_input_cpu(
    env: BlindRobotEnv, morph_cpu: dict[str, Any], blind_obs_np: np.ndarray, b1: int, p1: np.ndarray,
    b2: int = 0, p2: np.ndarray | None = None, act2: float = 0.0, rem_frac: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, float, float]:
    m, d = env.model, env.data
    K, L, r_bids = morph_cpu["K"], morph_cpu["L_span"], morph_cpu["robot_bids_list"]
    root_bid = int(m.body(env._root_name).id)
    root_pos = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    root_quat = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_ego = _quat_rotate_inv(root_quat, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))
    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego, w_norm = _quat_rotate_inv(root_quat, vw) / L, torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego, w_norm = torch.zeros((1, 3), device=device), torch.zeros((1, 3), device=device)
    x1 = torch.as_tensor(d.xpos[r_bids[b1]].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    x2 = torch.as_tensor(d.xpos[r_bids[b2]].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    p1_t = torch.as_tensor(p1, dtype=torch.float32, device=device).unsqueeze(0)
    p2_t = torch.as_tensor(p2 if p2 is not None else p1, dtype=torch.float32, device=device).unsqueeze(0)
    dp1_w, dp2_w = p1_t - x1, (p2_t - x2) * act2
    d1, d2 = float(torch.linalg.norm(dp1_w, dim=-1).item()), float(torch.linalg.norm(p2_t - x2, dim=-1).item())
    z1_info = torch.tensor([[(float(x1[0, 2])/L), (float(p1_t[0, 2]-x1[0, 2])/L), d1/L]], device=device)
    z2_info = torch.tensor([[(float(x2[0, 2])/L), (float(p2_t[0, 2]-x2[0, 2])/L), d2/L]], device=device) * act2
    oh1, oh2 = F.one_hot(torch.tensor([b1], device=device), num_classes=K).float(), F.one_hot(torch.tensor([b2], device=device), num_classes=K).float() * act2
    feat = torch.cat([torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device), grav_ego, v_ego, w_norm, oh1, _quat_rotate_inv(root_quat, x1 - root_pos)/L, _quat_rotate_inv(root_quat, dp1_w)/L, z1_info, torch.tensor([[act2]], dtype=torch.float32, device=device), oh2, _quat_rotate_inv(root_quat, x2 - root_pos)*act2/L, _quat_rotate_inv(root_quat, dp2_w)/L, z2_info, torch.tensor([[rem_frac]], dtype=torch.float32, device=device)], dim=-1)
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d1, d2


def select_frontier_showcase_goals(tree_state: dict[str, Any], morph: dict[str, Any]) -> dict[str, tuple[int, np.ndarray]]:
    """Legacy v2/v3 Goal-Tree showcase selector kept for backward compatibility in `watch.py`."""
    m_links = tree_state["mastered_links"].numpy()
    m_pts = tree_state["mastered_pts"].numpy() if "mastered_pts" in tree_state else m_links
    m_rel = tree_state["mastered_rel_targets"].numpy()
    m_hold = tree_state["mastered_hold_loss"].numpy()
    L, ext_idx, top_idx = float(morph["L_span"]), int(morph["extremity_idx"]), int(morph.get("top_link_idx", 0))
    horiz = np.hypot(m_rel[:, 0], m_rel[:, 1])
    mp_t = morph["max_pair_dist"]
    dist_from_root = mp_t[0].cpu().numpy() if hasattr(mp_t, "cpu") else np.asarray(mp_t)[0]
    core_mask = (m_links == top_idx) | (dist_from_root[m_links] <= 0.30 * max(float(np.max(dist_from_root)), 1e-4))
    if not bool(np.any(core_mask)):
        core_mask = np.ones_like(m_links, dtype=bool)
    steady_core = core_mask & (m_hold <= -2.25)
    cand_stand = np.where(steady_core)[0] if bool(np.any(steady_core)) else np.where(core_mask)[0]
    i_stand = int(cand_stand[int(np.argmax(m_rel[cand_stand, 2] - 0.30 * horiz[cand_stand]))])
    i_walk = int(cand_stand[int(np.argmax(1.25 * m_rel[cand_stand, 2] + 0.70 * horiz[cand_stand]))])
    walk_rel = m_rel[i_walk].copy()
    if math.hypot(float(walk_rel[0]), float(walk_rel[1])) < 0.25 * L:
        walk_rel[0] = 0.55 * L
    ext_mask = m_links == ext_idx
    ext_cands = np.where(ext_mask)[0] if bool(np.any(ext_mask)) else np.array([i_stand])
    i_ext = int(ext_cands[int(np.argmax(m_rel[ext_cands, 2] - 0.20 * horiz[ext_cands]))])
    return {
        "stand": (int(m_pts[i_stand]), m_rel[i_stand].copy()),
        "walk": (int(m_pts[i_walk]), walk_rel),
        "apex": (int(m_pts[i_stand]), m_rel[i_stand].copy()),
        "extremity": (int(m_pts[i_ext]), m_rel[i_ext].copy()),
    }


# ----------------------------------------------------------------------
# 5. 3D Visual Markers, Dashboard Plotter, & Tutor-Guided Evaluator
# ----------------------------------------------------------------------

def _add_3d_target_markers(
    scn: mujoco.MjvScene,
    body_pt_pos: np.ndarray,
    target_pos: np.ndarray,
    rgba_sphere: tuple[float, float, float, float] = (0.15, 0.95, 0.55, 0.75),
    radius: float = 0.060,
    boredom_temp: float = 0.0,
) -> None:
    if scn.ngeom + 3 > scn.maxgeom:
        return
    g_sph = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g_sph, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0], dtype=np.float64),
        target_pos.astype(np.float64), np.eye(3, dtype=np.float64).ravel(), np.array(rgba_sphere, dtype=np.float32),
    )
    scn.ngeom += 1

    t_b = float(np.clip(boredom_temp, 0.0, 1.0))
    pin_rgba = np.array([0.15 + 0.85 * t_b, 0.90 - 0.45 * t_b, 1.0 - 0.85 * t_b, 0.94], dtype=np.float32)
    g_pin = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g_pin, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.026, 0.0, 0.0], dtype=np.float64),
        body_pt_pos.astype(np.float64), np.eye(3, dtype=np.float64).ravel(), pin_rgba,
    )
    scn.ngeom += 1

    if float(np.linalg.norm(target_pos - body_pt_pos)) > 1e-3:
        g_con = scn.geoms[scn.ngeom]
        beam_rgba = np.array([0.15 + 0.85 * t_b, 0.85 - 0.45 * t_b, 1.0 - 0.85 * t_b, 0.56], dtype=np.float32)
        mujoco.mjv_initGeom(
            g_con, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), beam_rgba,
        )
        mujoco.mjv_connector(
            g_con, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.011, body_pt_pos.astype(np.float64), target_pos.astype(np.float64),
        )
        scn.ngeom += 1


class GPUHighlightRecorder:
    """Automatic 3D simulator highlight recorder (`<save_dir>/highlights.npz`) for live & post-training replay!

    Tracks a rolling `6.4s` (`160`-step) GPU ring buffer across `K_rec = 64` parallel worlds and archives
    full `qpos` + 3D `(target_pos, body_pt_pos, boredom_temp)` trajectories across 5 physical categories:
      1. `height_breakthrough` (pinned developmental height milestones requiring low pain `< 0.85`!)
      2. `precision_mastery`   (clean comfort-gated solves of high `z*`, long reach, or Naive `(3L)^3` surprises)
      3. `locomotion_sprint`   (longest clean horizontal `(x, y)` travel over `6.4s`)
      4. `airborne_acrobatics` (dynamic flight / zero-contact airborne ticks & athletic recoveries)
      5. `basin_hopping_escape`(fiery-orange `Hot Lévy Kick -> Cold Quench` stagnation escapes that lock `< 6cm`)
    """

    def __init__(
        self,
        robot: str,
        nq: int,
        num_envs: int,
        morph: dict[str, Any],
        device: torch.device,
        clip_len: int = 160,
        k_worlds: int = 64,
        max_clips: int = 44,
    ) -> None:
        self.robot = robot
        self.nq = nq
        self.morph = morph
        self.device = device
        self.T = clip_len
        self.K = min(k_worlds, num_envs)
        self.max_clips = max_clips

        self.ring_qpos = torch.zeros((self.T, self.K, nq), dtype=torch.float32, device=device)
        self.ring_target = torch.zeros((self.T, self.K, 3), dtype=torch.float32, device=device)
        self.ring_pt = torch.zeros((self.T, self.K, 3), dtype=torch.float32, device=device)
        self.ring_temp = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)
        self.ring_top_z = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)
        self.ring_pain = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)
        self.ring_air = torch.zeros((self.T, self.K), dtype=torch.bool, device=device)
        self.ring_err = torch.full((self.T, self.K), 9.9, dtype=torch.float32, device=device)

        self.ptr = 0
        self.filled = 0
        self.cooldown = torch.zeros(self.K, dtype=torch.long, device=device)
        self.best_clean_z = float(morph["z_floor"] + 0.16)
        self.best_loco_xy = 0.45
        self.best_air_score = 3.0
        self.next_id = 0
        self.clips: list[dict[str, Any]] = []
        self.dirty = False

    @torch.no_grad()
    def record_step(
        self,
        env: UniversalMjWarpEnv,
        w_target_world: torch.Tensor,
        x_pt_now: torch.Tensor,
        w_T_bored: torch.Tensor,
        top_z_now: torch.Tensor,
        total_normal_pain: torch.Tensor,
        d_pos: torch.Tensor,
        bad: torch.Tensor | None = None,
    ) -> None:
        k = self.K
        p = self.ptr
        self.ring_qpos[p].copy_(env.qpos[:k])
        self.ring_target[p].copy_(w_target_world[:k])
        self.ring_pt[p].copy_(x_pt_now[:k])
        self.ring_temp[p].copy_(w_T_bored[:k])
        self.ring_top_z[p].copy_(top_z_now[:k])
        self.ring_pain[p].copy_(total_normal_pain[:k])
        raw_touch_k = env.sensordata[:k, env._touch_idx]
        self.ring_air[p].copy_(raw_touch_k.max(dim=-1).values < 1.0)
        self.ring_err[p].copy_(d_pos[:k])

        self.ptr = (p + 1) % self.T
        self.filled = min(self.T, self.filled + 1)
        self.cooldown = torch.clamp(self.cooldown - 1, min=0)
        if bad is not None and bool(bad[:k].any()):
            self.cooldown = torch.where(bad[:k], torch.full_like(self.cooldown, self.T + 4), self.cooldown)

    @torch.no_grad()
    def on_recenter(self, f_ids: torch.Tensor, shift_xy: torch.Tensor) -> None:
        """Shift historical `(x, y)` inside the ring buffer whenever a monitored world recenters at 50m!"""
        in_k = f_ids < self.K
        if not bool(in_k.any()):
            return
        w_k = f_ids[in_k]
        s_k = shift_xy[in_k].unsqueeze(0)  # (1, M_k, 2)
        self.ring_qpos[:, w_k, 0:2] -= s_k
        self.ring_target[:, w_k, 0:2] -= s_k
        self.ring_pt[:, w_k, 0:2] -= s_k

    def _extract_world_clip(self, w: int) -> dict[str, np.ndarray]:
        n = self.filled
        if n < self.T:
            idx = torch.arange(0, n, device=self.device)
        else:
            idx = (torch.arange(self.T, device=self.device) + self.ptr) % self.T
        return {
            "qpos": self.ring_qpos[idx, w].detach().cpu().numpy().astype(np.float32),
            "target": self.ring_target[idx, w].detach().cpu().numpy().astype(np.float32),
            "pt": self.ring_pt[idx, w].detach().cpu().numpy().astype(np.float32),
            "temp": self.ring_temp[idx, w].detach().cpu().numpy().astype(np.float32),
        }

    def _add_clip(
        self,
        w: int,
        category: str,
        title: str,
        subtitle: str,
        score: float,
        steps_done: int,
        pinned: bool = False,
    ) -> None:
        arrays = self._extract_world_clip(w)
        cid = self.next_id
        self.next_id += 1
        self.clips.append(
            {
                "id": cid,
                "category": category,
                "title": title,
                "subtitle": subtitle,
                "score": float(score),
                "steps": int(steps_done),
                "pinned": bool(pinned),
                **arrays,
            }
        )
        self.cooldown[w] = 110
        self.dirty = True

        # Cap total clips while preserving pinned developmental breakthroughs (up to 16 pinned)
        if len(self.clips) > self.max_clips:
            pinned_c = [c for c in self.clips if c["pinned"]]
            if len(pinned_c) > 16:
                # Thin middle pinned milestones evenly while always keeping Birth #0 and newest breakthroughs
                keep_idx = np.linspace(0, len(pinned_c) - 1, 16).astype(int)
                keep_ids = {pinned_c[i]["id"] for i in keep_idx}
                for c in pinned_c:
                    if c["id"] not in keep_ids:
                        c["pinned"] = False
            unpinned = [c for c in self.clips if not c["pinned"]]
            if unpinned:
                # Drop lowest-score clip within the most over-represented category
                cat_counts: dict[str, int] = {}
                for c in unpinned:
                    cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1
                max_cat = max(cat_counts, key=lambda k_c: cat_counts[k_c])
                pool = [c for c in unpinned if c["category"] == max_cat]
                drop = min(pool, key=lambda c: c["score"])
                self.clips = [c for c in self.clips if c["id"] != drop["id"]]

    @torch.no_grad()
    def seed_birth_clip_if_empty(self, steps_done: int) -> None:
        if not self.clips and self.filled >= 16:
            pk_z = float(self.ring_top_z[: self.filled, 0].max().item())
            self._add_clip(
                0,
                "birth_awakening",
                f"Step {steps_done/1e6:.2f}M: Birth #0 Supine Awakening",
                f"First autonomous movements from flat supine rest | peak_topZ={pk_z:.2f}m",
                score=0.1,
                steps_done=steps_done,
                pinned=True,
            )

    @torch.no_grad()
    def harvest_after_rollout(
        self,
        steps_done: int,
        w_geom_idx: torch.Tensor,
        recent_solved_mask: torch.Tensor,
        recent_solved_is_naive: torch.Tensor,
    ) -> bool:
        """Scan `64`-world ring buffer for fresh physical breakthroughs (`< 0.2 ms` on GPU). Returns True on new height record."""
        if self.filled < min(64, self.T):
            return False
        n = self.filled
        idx = torch.arange(0, n, device=self.device) if n < self.T else ((torch.arange(self.T, device=self.device) + self.ptr) % self.T)
        tz = self.ring_top_z[idx]          # (n, K)
        pn = self.ring_pain[idx]           # (n, K)
        qp = self.ring_qpos[idx]           # (n, K, nq)
        air = self.ring_air[idx]           # (n, K)
        tmp = self.ring_temp[idx]          # (n, K)
        err = self.ring_err[idx]           # (n, K)
        max_step_xy = torch.linalg.norm(qp[1:, :, 0:2] - qp[:-1, :, 0:2], dim=-1).max(dim=0).values
        cont_ok = max_step_xy < 0.35
        ready = (self.cooldown <= 0) & cont_ok

        mean_pn = pn.mean(dim=0)
        clean_w = ready & (mean_pn < 0.85)
        gnames = self.morph["geom_names"]
        new_height = False

        # 1. Developmental Height Breakthrough (clean low-pain peak `top_z` exceeding all-time record by >= 3.5cm!)
        if bool(clean_w.any()):
            # Require peak height frame itself to also be low-pain (`pn < 0.90`) so head-stands cannot win!
            clean_tz = torch.where(pn < 0.90, tz, torch.zeros_like(tz))
            pk_per_w = clean_tz.max(dim=0).values
            pk_masked = torch.where(clean_w, pk_per_w, torch.zeros_like(pk_per_w))
            w_best_z = int(torch.argmax(pk_masked).item())
            val_z = float(pk_masked[w_best_z].item())
            if val_z >= self.best_clean_z + 0.035:
                self.best_clean_z = val_z
                g_nm = gnames[int(w_geom_idx[w_best_z].item())]
                self._add_clip(
                    w_best_z,
                    "height_breakthrough",
                    f"Step {steps_done/1e6:.1f}M: Clean Height Record {val_z:.2f}m",
                    f"peak_topZ={val_z:.2f}m | mean_pain={float(mean_pn[w_best_z].item()):.2f} | active_geom={g_nm}",
                    score=val_z * 10.0,
                    steps_done=steps_done,
                    pinned=True,
                )
                new_height = True
                ready = (self.cooldown <= 0) & cont_ok
                clean_w = ready & (mean_pn < 0.85)

        # 2. Clean Difficult Precision Mastery (or Naive `(3L)^3` Surprise Solve!)
        sol_k = recent_solved_mask[: self.K] & clean_w
        if bool(sol_k.any()):
            last_tgt_z = self.ring_target[idx[-1], :, 2]
            xy_span = torch.linalg.norm(qp[-1, :, 0:2] - qp[0, :, 0:2], dim=-1)
            sol_score = last_tgt_z + 0.55 * xy_span + 0.35 * recent_solved_is_naive[: self.K].float()
            sol_score = torch.where(sol_k, sol_score, torch.full_like(sol_score, -1.0))
            w_s = int(torch.argmax(sol_score).item())
            sc_v = float(sol_score[w_s].item())
            min_existing = min(
                (c["score"] for c in self.clips if c["category"] == "precision_mastery"), default=0.32
            )
            if sc_v > max(0.35, min_existing * 0.92):
                is_nv = bool(recent_solved_is_naive[w_s].item())
                g_nm = gnames[int(w_geom_idx[w_s].item())]
                tag = "Naive (3L)^3 Surprise Solve" if is_nv else "Precision Target Mastery"
                self._add_clip(
                    w_s,
                    "precision_mastery",
                    f"Step {steps_done/1e6:.1f}M: {tag} ({g_nm})",
                    f"target_z*={float(last_tgt_z[w_s].item()):.2f}m | min_err={float(err[:, w_s].min().item())*100:.1f}cm | pain={float(mean_pn[w_s].item()):.2f}",
                    score=sc_v,
                    steps_done=steps_done,
                )
                ready = (self.cooldown <= 0) & cont_ok
                clean_w = ready & (mean_pn < 0.85)

        # 3. Long-Distance Locomotion Sprint
        if self.morph["arena_bound"] > 1e5 or self.nq >= 7:
            xy_disp = torch.linalg.norm(qp[-1, :, 0:2] - qp[0, :, 0:2], dim=-1)
            loco_sc = torch.where(clean_w, xy_disp + 0.35 * tz.mean(dim=0), torch.zeros_like(xy_disp))
            w_l = int(torch.argmax(loco_sc).item())
            d_xy = float(xy_disp[w_l].item())
            if d_xy > max(0.55, self.best_loco_xy * 0.92) and bool(clean_w[w_l].item()):
                self.best_loco_xy = max(self.best_loco_xy, d_xy)
                self._add_clip(
                    w_l,
                    "locomotion_sprint",
                    f"Step {steps_done/1e6:.1f}M: Locomotion Travel {d_xy:.2f}m",
                    f"6.4s travel={d_xy:.2f}m | mean_topZ={float(tz[:, w_l].mean().item()):.2f}m | pain={float(mean_pn[w_l].item()):.2f}",
                    score=float(loco_sc[w_l].item()),
                    steps_done=steps_done,
                )
                ready = (self.cooldown <= 0) & cont_ok

        # 4. Airborne Acrobatics / Dynamic Flight
        air_high = (air & (tz > 0.28)).float().sum(dim=0)
        air_sc = torch.where(ready & (mean_pn < 1.25), air_high + 2.0 * tz.max(dim=0).values, torch.zeros_like(air_high))
        w_a = int(torch.argmax(air_sc).item())
        n_air = int(air_high[w_a].item())
        if n_air >= 4 and float(air_sc[w_a].item()) >= self.best_air_score * 0.94:
            self.best_air_score = max(self.best_air_score, float(air_sc[w_a].item()))
            self._add_clip(
                w_a,
                "airborne_acrobatics",
                f"Step {steps_done/1e6:.1f}M: Dynamic Airborne Maneuver ({n_air*40}ms flight)",
                f"airborne={n_air} ticks | peak_topZ={float(tz[:, w_a].max().item()):.2f}m | pain={float(mean_pn[w_a].item()):.2f}",
                score=float(air_sc[w_a].item()),
                steps_done=steps_done,
            )
            ready = (self.cooldown <= 0) & cont_ok

        # 5. Basin-Hopping Stagnation Escape (`Hot Lévy Kick -> Cold PID Quench` breakthrough!)
        half = n // 2
        kick_first = tmp[:half].max(dim=0).values
        err_second = err[half:].min(dim=0).values
        bh_mask = ready & (mean_pn < 0.95) & (kick_first > 0.55) & (err_second < 0.052)
        if bool(bh_mask.any()):
            bh_sc = torch.where(bh_mask, kick_first - 8.0 * err_second + tz.max(dim=0).values, torch.full_like(kick_first, -9.0))
            w_b = int(torch.argmax(bh_sc).item())
            min_bh = min((c["score"] for c in self.clips if c["category"] == "basin_hopping_escape"), default=0.40)
            if float(bh_sc[w_b].item()) >= min_bh:
                self._add_clip(
                    w_b,
                    "basin_hopping_escape",
                    f"Step {steps_done/1e6:.1f}M: Hot Lévy Kick -> Cold Quench Escape",
                    f"peak_boredom_T={float(kick_first[w_b].item()):.2f} -> quenched_err={float(err_second[w_b].item())*100:.1f}cm",
                    score=float(bh_sc[w_b].item()),
                    steps_done=steps_done,
                )

        return new_height

    def save_atomic(self, path: Path) -> None:
        if not self.clips:
            return
        ordered = sorted(self.clips, key=lambda c: (c["steps"], c["id"]))
        bundle: dict[str, Any] = {"robot": np.array(self.robot)}
        meta_list: list[dict[str, Any]] = []
        for idx_c, c in enumerate(ordered):
            qk = f"qpos_{idx_c:03d}"
            tk = f"target_{idx_c:03d}"
            pk = f"pt_{idx_c:03d}"
            bk = f"temp_{idx_c:03d}"
            bundle[qk] = c["qpos"]
            bundle[tk] = c["target"]
            bundle[pk] = c["pt"]
            bundle[bk] = c["temp"]
            meta_list.append(
                {
                    "id": idx_c,
                    "key": qk,
                    "target_key": tk,
                    "pt_key": pk,
                    "temp_key": bk,
                    "category": c["category"],
                    "title": c["title"],
                    "subtitle": c["subtitle"],
                    "score": round(float(c["score"]), 4),
                    "steps": int(c["steps"]),
                    "pinned": bool(c["pinned"]),
                }
            )
        bundle["metadata_json"] = np.array(json.dumps(meta_list))
        tmp_npz = path.parent / f".{path.stem}_tmp.npz"
        np.savez_compressed(tmp_npz, **bundle)
        os.replace(tmp_npz, path)
        self.dirty = False

    def load_existing(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            b = np.load(path, allow_pickle=False)
            meta = json.loads(str(b["metadata_json"]))
            self.clips.clear()
            for m in meta:
                cid = int(m["id"])
                q_arr = b[m["key"]]
                n_f = len(q_arr)
                self.clips.append(
                    {
                        "id": cid,
                        "category": str(m["category"]),
                        "title": str(m["title"]),
                        "subtitle": str(m["subtitle"]),
                        "score": float(m.get("score", 0.5)),
                        "steps": int(m.get("steps", 0)),
                        "pinned": bool(m.get("pinned", False)),
                        "qpos": q_arr,
                        "target": b[m["target_key"]] if m.get("target_key") in b else np.zeros((n_f, 3), dtype=np.float32),
                        "pt": b[m["pt_key"]] if m.get("pt_key") in b else np.zeros((n_f, 3), dtype=np.float32),
                        "temp": b[m["temp_key"]] if m.get("temp_key") in b else np.zeros(n_f, dtype=np.float32),
                    }
                )
                if m["category"] == "height_breakthrough":
                    self.best_clean_z = max(self.best_clean_z, float(m.get("score", 0.0)) / 10.0)
            self.next_id = max((c["id"] for c in self.clips), default=-1) + 1
        except Exception:
            pass


def plot_v5_dashboard(
    history: list[dict[str, float]],
    tutor: AdaptiveTutorAI,
    morph: dict[str, Any],
    robot: str,
    out_dir: Path,
) -> None:
    """Atomically save 6-panel dashboard of Tutor v5 Excitement Annealing, Normal Pain, & Geom Competence."""
    if not history:
        return
    L = float(morph["L_span"])
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), dpi=150)
    fig.patch.set_facecolor("#10141d")
    st_m = [r["steps"] / 1e6 for r in history]
    for ax in axes.ravel():
        ax.set_facecolor("#161b26")
        ax.grid(True, alpha=0.22, linestyle="--")

    # A. Immortal Height & Clean Solved Target Ceiling
    axes[0, 0].plot(st_m, [r["peak_z_upd"] for r in history], color="#38bdf8", lw=1.9, label="Live Peak Z (m)")
    axes[0, 0].plot(st_m, [r["max_z_ever"] for r in history], color="#facc15", ls="--", lw=1.8, label="Best Live Z (m)")
    axes[0, 0].plot(st_m, [r["max_solved_z"] for r in history], color="#22c55e", lw=2.1, label="Max Clean Solved Z* (m)")
    axes[0, 0].axhline(0.88 * L, color="#f472b6", ls=":", label=f"Standing Scale (0.88L={0.88*L:.2f}m)")
    axes[0, 0].legend(fontsize=7.5)
    axes[0, 0].set_title(f"A. {robot.upper()} Zero-Reset Height & Clean Solved Z*")
    axes[0, 0].set_xlabel("GPU Physics Steps (Millions)")

    # B. Tutor Continuous Competence, 270-Probe Grid Competence, & Dynamic Excitement Target c_target
    axes[0, 1].plot(st_m, [r["emp_comp_pct"] for r in history], color="#22c55e", lw=2.0, label="Achieved Cont. Comp (%)")
    axes[0, 1].plot(st_m, [r["grid_comp_pct"] for r in history], color="#38bdf8", lw=1.9, label="Fixed 270-Probe Grid (%)")
    axes[0, 1].plot(st_m, [r["cur_target_c_pct"] for r in history], color="#f472b6", ls="--", lw=1.9, label="Dynamic Excitement Target (%)")
    axes[0, 1].plot(st_m, [r["emp_solve_pct"] for r in history], color="#a3e635", ls=":", lw=1.6, label="Strict 1s-<4cm Solve (%)")
    axes[0, 1].legend(fontsize=7.2)
    axes[0, 1].set_title("B. Continuous-Precision Judge & Excitement Annealing")
    axes[0, 1].set_xlabel("GPU Physics Steps (Millions)")

    # C. Step Return, Adaptive Clock, & Highlight Clips Archived
    axes[0, 2].plot(st_m, [r["mean_rew"] for r in history], color="#a78bfa", lw=2.1, label="Mean Step Reward")
    axes[0, 2].plot(st_m, [r["mean_budget_s"] / 5.0 for r in history], color="#34d399", ls="--", lw=1.8, label="Mean Target Clock / 5 (s)")
    axes[0, 2].legend(fontsize=8.0)
    axes[0, 2].set_title("C. Step Return & Adaptive Expiration Clock")
    axes[0, 2].set_xlabel("GPU Physics Steps (Millions)")

    # D. Normal Pain (Contact Overload + Joint-Stop Ligament Strain), Fatigue, & Boredom T
    axes[1, 0].plot(st_m, [r["mean_boredom"] for r in history], color="#fb923c", lw=1.9, label="Basin-Hopping Boredom T")
    axes[1, 0].plot(st_m, [r["mean_contact_pain"] for r in history], color="#fbbf24", lw=1.9, label="Contact Overload Log-Pain")
    axes[1, 0].plot(st_m, [r["mean_ligament_pain"] for r in history], color="#ef4444", lw=1.9, label="Joint-Stop Ligament Log-Pain")
    axes[1, 0].plot(st_m, [r["mean_fatigue"] for r in history], color="#94a3b8", ls="--", lw=1.6, label="Muscle Torque Fatigue")
    axes[1, 0].legend(fontsize=7.2)
    axes[1, 0].set_title("D. Normal Pain (Contact & Ligament), Fatigue & Boredom")
    axes[1, 0].set_xlabel("GPU Physics Steps (Millions)")

    # E. Unbiased 270-Probe Reference Grid Competence Across All `G=15` Collision Geoms
    gnames = morph["geom_names"]
    comp = tutor.geom_competence.detach().cpu().numpy() * 100.0
    y_pos = np.arange(len(gnames))
    axes[1, 1].barh(y_pos, comp, color="#38bdf8", alpha=0.88)
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(gnames, fontsize=7.5)
    axes[1, 1].set_xlim(0, 100)
    axes[1, 1].set_title(f"E. Fixed-Grid Competence Across All {len(gnames)} Geoms (%)")
    axes[1, 1].set_xlabel("Unbiased 3D Reference Grid Competence (%)")

    # F. Current Tutor Adaptive Body-Point Sampling Weights (%)
    gprobs = tutor.geom_sampling_probs().detach().cpu().numpy() * 100.0
    axes[1, 2].barh(y_pos, gprobs, color="#fb923c", alpha=0.88)
    axes[1, 2].set_yticks(y_pos)
    axes[1, 2].set_yticklabels(gnames, fontsize=7.5)
    axes[1, 2].set_title("F. Tutor Weakest-Point Sampling Weights (85% Tutor)")
    axes[1, 2].set_xlabel("Selection Probability (%) (+15% Uniform Naive 3L^3)")

    plt.tight_layout()
    tmp_png = out_dir / "training_curves.tmp.png"
    fig.savefig(tmp_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    os.replace(tmp_png, out_dir / "training_curves.png")


def evaluate_and_render_v5(
    robot: str,
    model_ac: BoredomReheatingActorCritic,
    tutor: AdaptiveTutorAI,
    morph: dict[str, Any],
    out_dir: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate strictly from flat supine Birth `#0` (`0` teleports!) with v5 normal-pain nociception."""
    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=0.01, randomize_reset=False)
    L = float(morph["L_span"])
    r_bids = morph["robot_bids_list"]
    act_dim = len(env._act_names)
    top_bid = int(env.model.body(env._top_body_name).id)
    root_bid = int(env.model.body(env._root_name).id)
    top_g = int(morph["top_geom_idx"])
    ext_g = int(morph["ext_geom_idx"])

    scenarios = [
        {"name": "tutor_top_stand", "title": "1. Birth #0 -> Tutor Frontier Upright Balance (Head/Top Geom, Weak Neck)", "steps": 350, "forced_g": top_g, "chain": False, "tsucc": 0.48},
        {"name": "tutor_chained_walk", "title": "2. Birth #0 -> Tutor Chained Multi-Target Progression (Top Geom)", "steps": 450, "forced_g": top_g, "chain": True, "tsucc": 0.58},
        {"name": "tutor_distal_skill", "title": "3. Birth #0 -> Tutor Distal Surface/Interior Control (Hand/Foot)", "steps": 350, "forced_g": ext_g, "chain": True, "tsucc": 0.62},
        {"name": "tutor_full_body_play", "title": "4. Continuous Zero-Reset Tutor-Guided Full-Body Play (20s, All 15 Geoms)", "steps": 500, "forced_g": None, "chain": True, "tsucc": None},
    ]

    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    npz_bundle: dict[str, Any] = {"robot": np.array(robot)}
    strip_rows: list[np.ndarray] = []

    for sc_idx, sc in enumerate(scenarios):
        obs, _ = env.reset(seed=42 + sc_idx)
        rng = np.random.default_rng(400 + sc_idx)
        fatigue_np = np.zeros(act_dim, dtype=np.float32)
        prev_bx = env.data.xpos[r_bids].copy()
        prev_bq = env.data.xquat[r_bids].copy()
        cp_cur, lp_cur = env.compute_normal_pain()

        prop = tutor.propose_goal_cpu(
            env, morph, fatigue_np, rng, device, forced_geom_idx=sc["forced_g"], target_succ=sc["tsucc"]
        )
        link_idx, r_loc, is_surf, p1 = prop["link_idx"], prop["r_local"], prop["is_surface"], prop["p_world"]
        g_dur = max(prop["dur_ticks"], 300 if not sc["chain"] else prop["dur_ticks"])
        x0 = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
        max_phi = -math.log(float(np.linalg.norm(p1 - x0)) / L + LOG_EPS)
        last_ot_phi = max_phi
        ot_used = 0
        pid_int = np.zeros(3, dtype=np.float32)
        stall, z_try, z_rem, quench_rem, T_cur = 0, np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
        g_t, fine_dwell = 0, 0

        q_trace, t1_trace, pt_pos_trace, temp_trace = [], [], [], []
        z_top_hist, d_pos_hist, pain_hist = [], [], []
        air_ticks, solves_count = 0, 0
        xy0 = env.data.xpos[root_bid, :2].copy()

        for _ in range(sc["steps"]):
            rem_f = max(0.0, 1.0 - g_t / max(1.0, float(g_dur)))
            feat, d_pos, d_phase, dp_ego_np, _ = build_v5_input_cpu(
                env, morph, obs, fatigue_np, cp_cur, lp_cur, prev_bx, prev_bq, link_idx, r_loc, is_surf,
                p1, pid_int, max_phi, T_cur, z_try, rem_f, device,
            )
            prev_bx = env.data.xpos[r_bids].copy()
            prev_bq = env.data.xquat[r_bids].copy()

            act = model_ac.act_deterministic(feat).squeeze(0).cpu().numpy()
            obs, _, _, _, info = env.step(act)
            cp_cur, lp_cur = env.compute_normal_pain()
            fatigue_np = update_muscle_fatigue_cpu(fatigue_np, obs, act_dim)
            pid_int = update_pid_integral_cpu(pid_int, dp_ego_np)

            phi_now = -math.log(d_phase / L + LOG_EPS)
            if phi_now > max_phi + 0.015 or d_phase <= 0.040 * L:
                stall = 0
                quench_rem = 0
            else:
                stall += 1
            max_phi = max(max_phi, phi_now)
            if ot_used < MAX_OVERTIMES and (max_phi - last_ot_phi) >= OVERTIME_MIN_GAIN and (g_dur - g_t) < 100:
                g_dur += OVERTIME_TICKS
                ot_used += 1
                last_ot_phi = max_phi

            z_try, z_rem, quench_rem, T_cur = step_basin_hopping_levy_cpu(
                stall, d_phase, L, z_try, z_rem, quench_rem, rng
            )

            q_trace.append(env.data.qpos.astype(np.float32).copy())
            t1_trace.append(p1.astype(np.float32).copy())
            pt_pos_trace.append(active_point_world_cpu(env.data, r_bids, link_idx, r_loc).astype(np.float32).copy())
            temp_trace.append(np.float32(T_cur))

            z_top_hist.append(float(env.data.xpos[top_bid, 2]))
            d_pos_hist.append(d_pos)
            pain_hist.append(cp_cur + lp_cur)
            if int(info["observer"]["active_contacts"]) == 0:
                air_ticks += 1

            fine_dwell = (fine_dwell + 1) if (d_phase <= SOLVE_TOL_FRAC * L and (cp_cur + lp_cur) <= 0.65) else 0
            g_t += 1

            if sc["chain"] and (fine_dwell >= SOLVE_DWELL_TICKS or g_t >= g_dur):
                if fine_dwell >= SOLVE_DWELL_TICKS:
                    solves_count += 1
                prop = tutor.propose_goal_cpu(
                    env, morph, fatigue_np, rng, device, forced_geom_idx=sc["forced_g"], target_succ=sc["tsucc"]
                )
                link_idx, r_loc, is_surf, p1 = prop["link_idx"], prop["r_local"], prop["is_surface"], prop["p_world"]
                g_dur = prop["dur_ticks"]
                x0 = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
                max_phi = -math.log(float(np.linalg.norm(p1 - x0)) / L + LOG_EPS)
                last_ot_phi, ot_used = max_phi, 0
                pid_int[:] = 0.0
                stall, z_try[:], z_rem, quench_rem, T_cur, g_t, fine_dwell = 0, 0.0, 0, 0, 0.0, 0, 0

        xy_disp = float(np.linalg.norm(env.data.xpos[root_bid, :2] - xy0))
        final_err_cm = float(np.mean(d_pos_hist[-20:])) * 100.0
        min_err_cm = float(np.min(d_pos_hist)) * 100.0
        mean_pn = float(np.mean(pain_hist))

        renderer = mujoco.Renderer(env.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(env.model, cam)
        cam.distance = 2.05 if robot == "snake" else 2.85
        cam.elevation = -20.0
        cam.azimuth = 128.0

        d_vis = mujoco.MjData(env.model)
        frames: list[np.ndarray] = []
        for t_i, q_i in enumerate(q_trace):
            d_vis.qpos[:] = q_i.astype(np.float64)
            mujoco.mj_forward(env.model, d_vis)
            cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
            cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
            cam.lookat[2] = max(0.24, min(0.76, float(d_vis.xpos[top_bid, 2]) * 0.50))
            renderer.update_scene(d_vis, camera=cam)
            _add_3d_target_markers(renderer.scene, pt_pos_trace[t_i], t1_trace[t_i], boredom_temp=float(temp_trace[t_i]))
            frames.append(renderer.render().copy())
        renderer.close()

        mp4_path = vid_dir / f"{sc_idx:02d}_{sc['name']}.mp4"
        with tempfile.TemporaryDirectory() as td:
            for fi, fr in enumerate(frames):
                Image.fromarray(fr).save(Path(td) / f"f_{fi:04d}.png")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-framerate", "25",
                    "-i", str(Path(td) / "f_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path),
                ],
                check=False,
            )

        pick_idx = np.linspace(0, len(frames) - 1, 6).astype(int)
        tiles = []
        for pi in pick_idx:
            im = Image.fromarray(frames[pi]).resize((256, 192), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 256, 22], fill=(14, 18, 28))
            dr.text(
                (5, 4),
                f"t={pi*0.04:.1f}s z={z_top_hist[pi]:.2f}m e={d_pos_hist[pi]*100:.0f}cm p={pain_hist[pi]:.1f}",
                fill=(255, 200, 140) if float(temp_trace[pi]) > 0.25 else (180, 235, 255),
            )
            tiles.append(np.asarray(im))
        row_strip = np.concatenate(tiles, axis=1)
        hdr = Image.new("RGB", (row_strip.shape[1], 44), (16, 21, 33))
        dh = ImageDraw.Draw(hdr)
        sub_txt = (
            f"peak_topZ={max(z_top_hist):.2f}m | final_topZ={np.mean(z_top_hist[-20:]):.2f}m | "
            f"best_err={min_err_cm:.1f}cm | solves={solves_count} | xy={xy_disp:.2f}m | pain={mean_pn:.2f}"
        )
        dh.text((10, 4), sc["title"], fill=(240, 246, 255))
        dh.text((10, 23), sub_txt, fill=(134, 239, 172))
        strip_rows.append(np.concatenate([np.asarray(hdr), row_strip], axis=0))

        qk, tk, pk, bk = f"qpos_{sc_idx:02d}", f"target_{sc_idx:02d}", f"pt_{sc_idx:02d}", f"temp_{sc_idx:02d}"
        npz_bundle[qk] = np.stack(q_trace, axis=0)
        npz_bundle[tk] = np.stack(t1_trace, axis=0)
        npz_bundle[pk] = np.stack(pt_pos_trace, axis=0)
        npz_bundle[bk] = np.array(temp_trace, dtype=np.float32)
        results.append(
            {
                "id": sc_idx,
                "key": qk,
                "target_key": tk,
                "pt_key": pk,
                "temp_key": bk,
                "category": sc["name"],
                "title": sc["title"],
                "subtitle": sub_txt,
                "peak_top_z": round(float(max(z_top_hist)), 3),
                "final_top_z": round(float(np.mean(z_top_hist[-20:])), 3),
                "final_err_cm": round(final_err_cm, 2),
                "min_err_cm": round(min_err_cm, 2),
                "xy_disp": round(xy_disp, 3),
                "mean_normal_pain": round(mean_pn, 3),
                "airborne_ticks": int(air_ticks),
                "solves": int(solves_count),
                "mp4": str(mp4_path),
            }
        )
        print(f"  [EVAL 0-TELEPORT] {sc['title']}\n      {sub_txt}", flush=True)

    env.close()
    npz_bundle["metadata_json"] = np.array(json.dumps(results))
    np.savez_compressed(out_dir / "playable_trajectories.npz", **npz_bundle)
    Image.fromarray(np.concatenate(strip_rows, axis=0)).save(out_dir / "showcase_filmstrip.png")
    return results


# ----------------------------------------------------------------------
# 6. Zero-Reset Immortal Coordinate Recentering & Main GPU Training Loop
# ----------------------------------------------------------------------

@torch.no_grad()
def recenter_far_immortal_worlds_gpu(
    env: UniversalMjWarpEnv,
    w_target_world: torch.Tensor,
    prev_body_xpos: torch.Tensor,
    cur_body_xpos: torch.Tensor,
    recorder: GPUHighlightRecorder | None = None,
    radius: float = RECENTER_DIST,
) -> int:
    """Translation-invariant `(x, y)` shift on infinite open floor (`0` change to velocities, contacts, or sensors!)."""
    if not env._has_freejoint:
        return 0
    root_xy = env.qpos[:, 0:2]
    far = torch.hypot(root_xy[:, 0], root_xy[:, 1]) > radius
    if not bool(far.any()):
        return 0
    f_ids = torch.where(far)[0]
    shift_xy = env.qpos[f_ids, 0:2].clone()
    env.qpos[f_ids, 0:2] -= shift_xy
    w_target_world[f_ids, 0:2] -= shift_xy
    prev_body_xpos[f_ids, :, 0:2] -= shift_xy.unsqueeze(1)
    cur_body_xpos[f_ids, :, 0:2] -= shift_xy.unsqueeze(1)
    if recorder is not None:
        recorder.on_recenter(f_ids, shift_xy)
    import warp as wp
    import mujoco_warp as mjw
    if env._forward_graph is not None:
        wp.capture_launch(env._forward_graph)
    else:
        mjw.forward(env.mjw_model, env.mjw_data)
    return int(f_ids.numel())


def _atomic_save_checkpoint(ckpt: dict[str, Any], path: Path) -> None:
    tmp_path = path.parent / f".{path.name}.tmp"
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)


def train_spatial_keypoint_ppo(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=args.num_envs,
        motor_noise=args.motor_noise,
        sensor_noise=args.sensor_noise,
        device=str(device),
    )
    N = env.num_envs
    morph = introspect_morphology(env)
    K, G, L = morph["K"], morph["G"], morph["L_span"]
    r_bids = morph["robot_bids"]

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    highlights_path = out_dir / "highlights.npz"

    tutor = AdaptiveTutorAI(morph, device=device)
    recorder = GPUHighlightRecorder(args.robot, env.nq, N, morph, device=device)

    # Birth `#0` happens ONCE at `t = 0` — zero arbitrary episode resets thereafter!
    obs = env.reset_all(q_jitter=0.03)
    c_pain0, l_pain0 = env.compute_normal_pain()
    fatigue = torch.zeros((N, env.act_dim), dtype=torch.float32, device=device)
    cur_body_xpos = env.xpos[:, r_bids].clone()
    cur_body_xquat = env.xquat[:, r_bids].clone()
    prev_body_xpos = cur_body_xpos.clone()
    prev_body_xquat = cur_body_xquat.clone()

    w_geom_idx = torch.zeros(N, dtype=torch.long, device=device)
    w_link_idx = torch.zeros(N, dtype=torch.long, device=device)
    w_r_local = torch.zeros((N, 3), dtype=torch.float32, device=device)
    w_is_surf = torch.zeros(N, dtype=torch.bool, device=device)
    w_is_naive = torch.zeros(N, dtype=torch.bool, device=device)
    w_target_world = torch.zeros((N, 3), dtype=torch.float32, device=device)
    w_goal_dur = torch.full((N,), 200, dtype=torch.long, device=device)
    w_pred_succ = torch.full((N,), 0.65, dtype=torch.float32, device=device)
    w_judge_x0 = torch.zeros((N, tutor.j_dim), dtype=torch.float32, device=device)
    w_d0_xy = torch.zeros(N, dtype=torch.float32, device=device)

    w_pid_int = torch.zeros((N, 3), dtype=torch.float32, device=device)
    w_stall_steps = torch.zeros(N, dtype=torch.long, device=device)
    w_z_try = torch.zeros((N, Z_TRY_DIM), dtype=torch.float32, device=device)
    w_z_rem = torch.zeros(N, dtype=torch.long, device=device)
    w_quench_rem = torch.zeros(N, dtype=torch.long, device=device)
    w_T_bored = torch.zeros(N, dtype=torch.float32, device=device)

    goal_steps = torch.zeros(N, dtype=torch.long, device=device)
    fine_dwell = torch.zeros(N, dtype=torch.long, device=device)
    overtimes_used = torch.zeros(N, dtype=torch.long, device=device)

    all_wids = torch.arange(N, device=device)
    tutor.assign_goals_for_worlds(
        env, all_wids, fatigue, w_geom_idx, w_link_idx, w_r_local, w_is_surf,
        w_target_world, w_goal_dur, w_pred_succ, w_judge_x0, w_is_naive,
    )
    x_pt0 = active_point_world_gpu(cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local)
    d0 = torch.linalg.norm(w_target_world - x_pt0, dim=-1)
    w_d0_xy = torch.linalg.norm(w_target_world[:, :2] - x_pt0[:, :2], dim=-1)
    w_phi0 = -torch.log(d0 / L + LOG_EPS)
    w_max_phi = w_phi0.clone()
    w_hold_phi_ema = w_phi0.clone()
    w_last_ot_phi = w_phi0.clone()

    cur_in, _, _, dp_ego0, _ = build_v5_input_gpu(
        env, morph, obs, fatigue, c_pain0, l_pain0, prev_body_xpos, prev_body_xquat, cur_body_xpos, cur_body_xquat,
        w_link_idx, w_r_local, w_is_surf, w_target_world, w_pid_int, w_max_phi, w_T_bored, w_z_try,
        torch.ones(N, device=device),
    )
    in_dim = int(cur_in.shape[-1])

    ac = BoredomReheatingActorCritic(in_dim, env.act_dim, z_dim=Z_TRY_DIM).to(device)
    lr = float(args.lr)
    optimizer = torch.optim.Adam(ac.parameters(), lr=lr, eps=1e-5)

    H = args.rollout_steps
    start_upd = 1
    history: list[dict[str, float]] = []
    max_top_z_ever = 0.0
    ema_emp_solve = 0.45
    ema_emp_comp = 0.55
    ema_pred_comp = 0.55
    ema_budget_s = 10.0

    if args.resume and Path(args.resume).exists():
        r_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(r_ckpt["ac_state"])
        if "opt_state" in r_ckpt:
            optimizer.load_state_dict(r_ckpt["opt_state"])
        lr = float(r_ckpt.get("lr", lr))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        if "tutor" in r_ckpt:
            tutor.load_state(r_ckpt["tutor"])
        recorder.load_existing(highlights_path)
        if "live_worlds" in r_ckpt and r_ckpt["live_worlds"]["qpos"].shape[0] == N:
            lw = r_ckpt["live_worlds"]
            env.branch_from_snapshots(
                all_wids, lw["qpos"].to(device), lw["qvel"].to(device), lw["sact"].to(device), q_jitter=0.0, v_jitter=0.0
            )
            fatigue.copy_(lw["fatigue"].to(device))
            obs = env.get_obs(apply_noise=True)
            c_pain0, l_pain0 = env.compute_normal_pain()
            cur_body_xpos = env.xpos[:, r_bids].clone()
            cur_body_xquat = env.xquat[:, r_bids].clone()
            prev_body_xpos = cur_body_xpos.clone()
            prev_body_xquat = cur_body_xquat.clone()
        history = list(r_ckpt.get("history", []))
        steps_prev = int(r_ckpt.get("steps", 0))
        start_upd = (steps_prev // (N * H)) + 1
        max_top_z_ever = float(r_ckpt.get("max_top_z_ever", 0.0))
        tutor.assign_goals_for_worlds(
            env, all_wids, fatigue, w_geom_idx, w_link_idx, w_r_local, w_is_surf,
            w_target_world, w_goal_dur, w_pred_succ, w_judge_x0, w_is_naive,
        )
        x_pt0 = active_point_world_gpu(cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local)
        d0 = torch.linalg.norm(w_target_world - x_pt0, dim=-1)
        w_d0_xy = torch.linalg.norm(w_target_world[:, :2] - x_pt0[:, :2], dim=-1)
        w_phi0 = -torch.log(d0 / L + LOG_EPS)
        w_max_phi = w_phi0.clone()
        w_hold_phi_ema = w_phi0.clone()
        w_last_ot_phi = w_phi0.clone()
        cur_in, _, _, dp_ego0, _ = build_v5_input_gpu(
            env, morph, obs, fatigue, c_pain0, l_pain0, prev_body_xpos, prev_body_xquat, cur_body_xpos, cur_body_xquat,
            w_link_idx, w_r_local, w_is_surf, w_target_world, w_pid_int, w_max_phi, w_T_bored, w_z_try,
            torch.ones(N, device=device),
        )
        print(
            f"Resumed immortal v5 world state, Tutor AI, & {len(recorder.clips)} highlight clips from {args.resume} at step {steps_prev:,}",
            flush=True,
        )

    total_updates = max(start_upd, int(args.total_steps // (N * H)))

    buf_in = torch.empty((H, N, in_dim), device=device)
    buf_act = torch.empty((H, N, env.act_dim), device=device)
    buf_logp = torch.empty((H, N), device=device)
    buf_rew = torch.empty((H, N), device=device)
    buf_val = torch.empty((H, N), device=device)
    buf_done = torch.empty((H, N), device=device)

    prev_act = torch.zeros((N, env.act_dim), device=device)
    last_dp_ego = dp_ego0.clone()
    t_start = time.perf_counter()
    steps_at_launch = (start_upd - 1) * N * H

    print(
        f"Training v5 Immortal Continuous-Point Tutor–Solver GPU-PPO ({args.robot}) on {device}\n"
        f"  N={N} zero-reset worlds | K={K} rigid bodies | G={G} physical collision geoms | L_span={L:.3f}m\n"
        f"  Normal Pain: ON (Newtonian Contact Overload + Static/Dynamic Joint-Stop Ligament Nociceptors)\n"
        f"  Tutor v5: Continuous-Precision Judge + Dynamic Excitement Annealing (0.68->0.28) + 15% Naive (3L)^3\n"
        f"  Live 3D Highlights: Auto-recording to {highlights_path}\n"
        f"  in_dim={in_dim} -> act_dim={env.act_dim} | updates={start_upd}..{total_updates} ({args.total_steps/1e6:.1f}M steps)",
        flush=True,
    )

    for upd in range(start_upd, total_updates + 1):
        peak_z_upd_t = torch.zeros((), dtype=torch.float32, device=device)
        fat_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        cpain_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        lpain_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        bored_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        recent_solved_mask = torch.zeros(N, dtype=torch.bool, device=device)
        recent_solved_naive = torch.zeros(N, dtype=torch.bool, device=device)

        done_jx_b: list[torch.Tensor] = []
        done_geom_b: list[torch.Tensor] = []
        done_sol_b: list[torch.Tensor] = []
        done_comp_b: list[torch.Tensor] = []
        done_phi_b: list[torch.Tensor] = []
        done_tz_b: list[torch.Tensor] = []
        done_xy_b: list[torch.Tensor] = []
        done_pred_b: list[torch.Tensor] = []
        done_dur_b: list[torch.Tensor] = []
        done_naive_b: list[torch.Tensor] = []

        with torch.no_grad():
            ac.obs_rms.update(cur_in[::4, : ac.base_dim])

            for t in range(H):
                act_raw, logp, val = ac.act_and_value(cur_in)
                act_exec = torch.clamp(act_raw, -1.0, 1.0)
                obs_next, dest_pain, bad = env.step(act_exec)
                c_pain, l_pain = env.compute_normal_pain()
                tot_norm_pain = c_pain + l_pain
                goal_steps += 1

                tau_norm = torch.clamp(env.actuator_force[:, env._act_ids] / env._max_forces, -1.0, 1.0)
                qd_norm = torch.clamp(env.qvel[:, env._j_dof_adrs] / 7.5, -2.0, 2.0)
                fatigue = FATIGUE_LAMBDA * fatigue + (1.0 - FATIGUE_LAMBDA) * tau_norm.pow(2)
                w_pid_int = update_pid_integral_gpu(w_pid_int, last_dp_ego)

                prev_body_xpos = cur_body_xpos
                prev_body_xquat = cur_body_xquat
                cur_body_xpos = env.xpos[:, r_bids].clone()
                cur_body_xquat = env.xquat[:, r_bids].clone()

                if morph["arena_bound"] > 1e5:
                    n_rec = recenter_far_immortal_worlds_gpu(
                        env, w_target_world, prev_body_xpos, cur_body_xpos, recorder=recorder
                    )
                    if n_rec > 0:
                        cur_body_xpos = env.xpos[:, r_bids].clone()
                        cur_body_xquat = env.xquat[:, r_bids].clone()

                x_pt_now = active_point_world_gpu(cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local)
                prev_x_pt = active_point_world_gpu(prev_body_xpos, prev_body_xquat, w_link_idx, w_r_local)
                dx_1step = x_pt_now - prev_x_pt
                d_pos = torch.linalg.norm(w_target_world - x_pt_now, dim=-1)
                d_phase = torch.hypot(d_pos, 2.0 * torch.linalg.norm(dx_1step, dim=-1))

                phi_t = -torch.log(d_phase / L + LOG_EPS)
                # Comfort gate: resting body weight on an overloaded/buckled joint cannot farm hold reward or solves!
                comfort_gate = torch.exp(-0.85 * tot_norm_pain)
                comfortable = (tot_norm_pain <= 0.65) & (~bad)

                # 1. First-Time Closer-Distance Record Achievement (`>= 0`, comfort-gated)
                record_gain = torch.clamp(phi_t - w_max_phi, min=0.0, max=2.5) * comfort_gate
                in_fine_zone = (d_phase <= 0.040 * L) & comfortable
                improved = ((phi_t > w_max_phi + 0.015) & (tot_norm_pain <= 1.25)) | in_fine_zone
                w_max_phi = torch.where(tot_norm_pain <= 1.25, torch.maximum(w_max_phi, phi_t), w_max_phi)
                w_hold_phi_ema = 0.88 * w_hold_phi_ema + 0.12 * (phi_t * comfort_gate)
                w_stall_steps = torch.where(improved, torch.zeros_like(w_stall_steps), w_stall_steps + 1)
                w_quench_rem = torch.where(improved, torch.zeros_like(w_quench_rem), w_quench_rem)

                near_deadline = (w_goal_dur - goal_steps) < 100
                can_overtime = (
                    near_deadline
                    & (overtimes_used < MAX_OVERTIMES)
                    & ((w_max_phi - w_last_ot_phi) >= OVERTIME_MIN_GAIN)
                    & (~bad)
                )
                if bool(can_overtime.any()):
                    w_goal_dur = torch.where(can_overtime, w_goal_dur + OVERTIME_TICKS, w_goal_dur)
                    overtimes_used = torch.where(can_overtime, overtimes_used + 1, overtimes_used)
                    w_last_ot_phi = torch.where(can_overtime, w_max_phi, w_last_ot_phi)

                # 2. Comfort-Gated Boredom-Habituated Log-Well Hold Reward
                habituation = torch.where(
                    in_fine_zone, torch.ones_like(phi_t), torch.exp(-w_stall_steps.float() / 35.0)
                )
                r_achieve = 3.2 * record_gain
                r_well = 0.38 * torch.clamp(phi_t, 0.0, 6.91) * habituation * comfort_gate

                # 3. Basin-Hopping (`Hot Lévy Macro-Kick -> 2.0s Cold PID Quench`)
                w_T_bored = step_basin_hopping_levy_gpu(w_stall_steps, d_phase, L, w_z_try, w_z_rem, w_quench_rem)
                bored_acc_t += w_T_bored.mean()

                top_z_now = env.xpos[:, env._top_body_id, 2]
                peak_z_upd_t = torch.maximum(peak_z_upd_t, top_z_now.max())

                # Record 3D trajectory frame into `64`-world highlight ring buffer BEFORE goal reset!
                recorder.record_step(env, w_target_world, x_pt_now, w_T_bored, top_z_now, tot_norm_pain, d_pos, bad=bad)

                rem_next = torch.clamp(1.0 - goal_steps.float() / w_goal_dur.float(), 0.0, 1.0)
                next_in_same_goal, _, _, _, _ = build_v5_input_gpu(
                    env, morph, obs_next, fatigue, c_pain, l_pain, prev_body_xpos, prev_body_xquat,
                    cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local, w_is_surf, w_target_world,
                    w_pid_int, w_max_phi, w_T_bored, w_z_try, rem_next,
                )

                in_solve_hold = (d_phase <= SOLVE_TOL_FRAC * L) & comfortable
                fine_dwell = torch.where(in_solve_hold, fine_dwell + 1, torch.zeros_like(fine_dwell))
                goal_solved = fine_dwell >= SOLVE_DWELL_TICKS
                goal_expired = goal_steps >= w_goal_dur
                recent_solved_mask |= goal_solved
                recent_solved_naive |= (goal_solved & w_is_naive)

                fat_pen = 0.35 * fatigue.pow(2).mean(dim=-1)
                pow_pen = 0.035 * (tau_norm * qd_norm).abs().mean(dim=-1)
                rate_pen = 0.028 * (act_exec - prev_act).pow(2).mean(dim=-1)
                cp_log = torch.log1p(c_pain)
                lp_log = torch.log1p(l_pain)
                dest_log = torch.log1p(torch.clamp(dest_pain, min=0.0))
                pain_pen = 0.55 * (cp_log + lp_log) + 0.03 * dest_log

                rew = (
                    r_achieve
                    + r_well
                    + 8.0 * goal_solved.float()
                    - fat_pen
                    - pow_pen
                    - rate_pen
                    - pain_pen
                    - 3.0 * bad.float()
                )

                fat_acc_t += fatigue.mean()
                cpain_acc_t += cp_log.mean()
                lpain_acc_t += lp_log.mean()

                goal_finished = goal_solved | goal_expired | bad
                if bool(goal_finished.any()):
                    gf_ids = torch.where(goal_finished)[0]
                    sol_b = goal_solved[gf_ids] & (~bad[gf_ids])
                    sol_f = sol_b.float()
                    phi_f = torch.where(bad[gf_ids], torch.zeros_like(w_max_phi[gf_ids]), w_max_phi[gf_ids])
                    # Continuous-Precision Competence `c in [0, 1]` (log-octave progress + terminal hold!)
                    eff_end_phi = torch.maximum(
                        w_hold_phi_ema[gf_ids], 0.5 * (w_max_phi[gf_ids] + w_hold_phi_ema[gf_ids])
                    )
                    denom = torch.clamp(PHI_GOAL - w_phi0[gf_ids], min=0.40)
                    raw_c = torch.clamp((eff_end_phi - w_phi0[gf_ids]) / denom, 0.0, 0.92)
                    comp_f = torch.where(
                        bad[gf_ids],
                        torch.zeros_like(raw_c),
                        torch.where(sol_b, torch.ones_like(raw_c), raw_c),
                    )
                    done_jx_b.append(w_judge_x0[gf_ids].clone())
                    done_geom_b.append(w_geom_idx[gf_ids].clone())
                    done_sol_b.append(sol_f.clone())
                    done_comp_b.append(comp_f.clone())
                    done_phi_b.append(phi_f.clone())
                    done_tz_b.append(w_target_world[gf_ids, 2].clone())
                    done_xy_b.append(w_d0_xy[gf_ids].clone())
                    done_pred_b.append(w_pred_succ[gf_ids].clone())
                    done_dur_b.append(w_goal_dur[gf_ids].float().clone())
                    done_naive_b.append(w_is_naive[gf_ids].clone())

                switch_goal = (goal_solved | goal_expired) & (~bad)
                if bool(switch_goal.any()):
                    boot_ids = torch.where(switch_goal)[0]
                    v_boot = ac.value_only(next_in_same_goal[boot_ids])
                    rew[boot_ids] = rew[boot_ids] + args.gamma * v_boot

                done_gae = bad | switch_goal

                buf_in[t] = cur_in
                buf_act[t] = act_raw
                buf_logp[t] = logp
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = done_gae.float()
                prev_act = act_exec.clone()

                if bool(bad.any()):
                    b_ids = torch.where(bad)[0]
                    fatigue[b_ids] = 0.0
                    prev_act[b_ids] = 0.0
                    cur_body_xpos[b_ids] = env.xpos[b_ids][:, r_bids].clone()
                    cur_body_xquat[b_ids] = env.xquat[b_ids][:, r_bids].clone()
                    prev_body_xpos[b_ids] = cur_body_xpos[b_ids].clone()
                    prev_body_xquat[b_ids] = cur_body_xquat[b_ids].clone()

                if bool(goal_finished.any()):
                    ng_ids = torch.where(goal_finished)[0]
                    tutor.assign_goals_for_worlds(
                        env, ng_ids, fatigue, w_geom_idx, w_link_idx, w_r_local, w_is_surf,
                        w_target_world, w_goal_dur, w_pred_succ, w_judge_x0, w_is_naive,
                    )
                    goal_steps[ng_ids] = 0
                    fine_dwell[ng_ids] = 0
                    overtimes_used[ng_ids] = 0
                    w_pid_int[ng_ids] = 0.0
                    w_stall_steps[ng_ids] = 0
                    w_z_try[ng_ids] = 0.0
                    w_z_rem[ng_ids] = 0
                    w_quench_rem[ng_ids] = 0
                    w_T_bored[ng_ids] = 0.0

                    x_ng = active_point_world_gpu(cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local)[ng_ids]
                    px_ng = active_point_world_gpu(prev_body_xpos, prev_body_xquat, w_link_idx, w_r_local)[ng_ids]
                    d_pos_ng = torch.linalg.norm(w_target_world[ng_ids] - x_ng, dim=-1)
                    d_ph_ng = torch.hypot(d_pos_ng, 2.0 * torch.linalg.norm(x_ng - px_ng, dim=-1))
                    phi_init = -torch.log(d_ph_ng / L + LOG_EPS)
                    w_phi0[ng_ids] = phi_init
                    w_max_phi[ng_ids] = phi_init
                    w_hold_phi_ema[ng_ids] = phi_init
                    w_last_ot_phi[ng_ids] = phi_init
                    w_d0_xy[ng_ids] = torch.linalg.norm(w_target_world[ng_ids, :2] - x_ng[:, :2], dim=-1)

                obs = env.get_obs(apply_noise=True)
                c_pain_cur, l_pain_cur = env.compute_normal_pain()
                rem_cur = torch.clamp(1.0 - goal_steps.float() / w_goal_dur.float(), 0.0, 1.0)
                cur_in, _, _, last_dp_ego, _ = build_v5_input_gpu(
                    env, morph, obs, fatigue, c_pain_cur, l_pain_cur, prev_body_xpos, prev_body_xquat,
                    cur_body_xpos, cur_body_xquat, w_link_idx, w_r_local, w_is_surf, w_target_world,
                    w_pid_int, w_max_phi, w_T_bored, w_z_try, rem_cur,
                )

            if done_sol_b:
                cat_sol = torch.cat(done_sol_b)
                cat_comp = torch.cat(done_comp_b)
                cat_pred = torch.cat(done_pred_b)
                cat_dur = torch.cat(done_dur_b)
                cat_naive = torch.cat(done_naive_b)
                tutor.record_outcomes(
                    torch.cat(done_jx_b), torch.cat(done_geom_b), cat_sol, cat_comp,
                    torch.cat(done_phi_b), torch.cat(done_tz_b), torch.cat(done_xy_b), cat_naive,
                )
                tutor_m = ~cat_naive
                if bool(tutor_m.any()):
                    ema_emp_solve = 0.90 * ema_emp_solve + 0.10 * float(cat_sol[tutor_m].mean().item())
                    ema_emp_comp = 0.90 * ema_emp_comp + 0.10 * float(cat_comp[tutor_m].mean().item())
                    ema_pred_comp = 0.90 * ema_pred_comp + 0.10 * float(cat_pred[tutor_m].mean().item())
                ema_budget_s = 0.90 * ema_budget_s + 0.10 * (float(cat_dur.mean().item()) * 0.04)

            peak_z_upd = float(peak_z_upd_t.item())
            mean_fat = float((fat_acc_t / float(H)).item())
            mean_cpain = float((cpain_acc_t / float(H)).item())
            mean_lpain = float((lpain_acc_t / float(H)).item())
            mean_bored = float((bored_acc_t / float(H)).item())

            next_val = ac.value_only(cur_in)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nv = next_val if t == H - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + buf_val

        # Update Continuous-Precision Ensemble Judges online (`< 0.5 ms`)
        tutor.train_judges_step(batch_size=1024, steps=3)
        if upd % 20 == 0 or upd == start_upd:
            tutor.evaluate_reference_grid(env, fatigue, upd)

        # PPO Optimization
        b_in = buf_in.reshape(-1, in_dim)
        b_act = buf_act.reshape(-1, env.act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        B_tot = b_in.shape[0]
        mb_size = args.minibatch_size
        approx_kl_acc, n_mb = 0.0, 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_tot, device=device)
            for start in range(0, B_tot, mb_size):
                mb = perm[start : start + mb_size]
                new_logp, ent, new_v = ac.evaluate(b_in[mb], b_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl_acc += ((ratio - 1.0) - log_ratio).mean().item()
                    n_mb += 1

                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()
                v_loss = 0.5 * (new_v - b_ret[mb]).pow(2).mean()
                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent.mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                optimizer.step()

        mean_kl = approx_kl_acc / max(1, n_mb)
        if mean_kl > 0.028:
            lr = max(3e-5, lr * 0.78)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
        elif mean_kl < 0.007:
            lr = min(8e-4, lr * 1.12)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        max_top_z_ever = max(max_top_z_ever, peak_z_upd)
        steps_done = upd * N * H
        elapsed = time.perf_counter() - t_start
        sps = (steps_done - steps_at_launch) / max(elapsed, 1e-3)

        recorder.seed_birth_clip_if_empty(steps_done)
        new_height_clip = recorder.harvest_after_rollout(
            steps_done, w_geom_idx, recent_solved_mask, recent_solved_naive
        )

        if upd % 25 == 0 or upd == start_upd or upd == total_updates:
            mean_r = float(buf_rew.mean().item())
            min_comp = float(tutor.geom_competence.min().item()) * 100.0
            weak_g = morph["geom_names"][int(torch.argmin(tutor.geom_competence).item())]
            rec = {
                "update": upd,
                "steps": steps_done,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "mean_rew": round(mean_r, 3),
                "emp_solve_pct": round(ema_emp_solve * 100.0, 1),
                "emp_comp_pct": round(ema_emp_comp * 100.0, 1),
                "pred_comp_pct": round(ema_pred_comp * 100.0, 1),
                "grid_comp_pct": round(tutor.c_grid_mean * 100.0, 1),
                "cur_target_c_pct": round(tutor.cur_target_c * 100.0, 1),
                "lp_global": round(tutor.lp_global, 5),
                "mean_budget_s": round(ema_budget_s, 1),
                "max_solved_z": round(tutor.max_solved_z, 3),
                "max_solved_xy": round(tutor.max_solved_xy, 3),
                "min_geom_comp": round(min_comp, 1),
                "mean_boredom": round(mean_bored, 4),
                "mean_fatigue": round(mean_fat, 4),
                "mean_contact_pain": round(mean_cpain, 4),
                "mean_ligament_pain": round(mean_lpain, 4),
                "mean_pain": round(mean_cpain + mean_lpain, 4),
                "peak_z_upd": round(peak_z_upd, 3),
                "max_z_ever": round(max_top_z_ever, 3),
                "highlight_clips": len(recorder.clips),
                "lr": lr,
            }
            history.append(rec)
            print(
                f"upd {upd:4d}/{total_updates} ({steps_done/1e6:6.1f}M, {sps/1e3:4.1f}k/s) | "
                f"rew={mean_r:5.2f} comp={ema_emp_comp*100:4.1f}% (c*={tutor.cur_target_c*100:2.0f}% grid={tutor.c_grid_mean*100:4.1f}% sol={ema_emp_solve*100:4.1f}%) | "
                f"solZ*={tutor.max_solved_z:.2f}m cleanZ={recorder.best_clean_z:.2f}m | "
                f"pain=({mean_cpain:.2f},{mean_lpain:.2f}) weak={weak_g}({min_comp:.0f}%) clips={len(recorder.clips)}",
                flush=True,
            )

        if upd == start_upd or upd % 50 == 0 or upd == total_updates or new_height_clip:
            if recorder.dirty or upd == start_upd or upd == total_updates:
                recorder.save_atomic(highlights_path)

        if upd == start_upd or upd % 50 == 0 or upd == total_updates:
            ckpt = {
                "algo": "spatial_keypoint_ppo_v5",
                "robot": args.robot,
                "steps": steps_done,
                "in_dim": in_dim,
                "act_dim": env.act_dim,
                "z_dim": Z_TRY_DIM,
                "L_span": L,
                "K": K,
                "G": G,
                "robot_bids_list": morph["robot_bids_list"],
                "link_names": morph["link_names"],
                "geom_names": morph["geom_names"],
                "geom_link_idx_np": morph["geom_link_idx_np"],
                "geom_types_np": morph["geom_types_np"],
                "geom_sizes_np": morph["geom_sizes_np"],
                "geom_rbounds_np": morph["geom_rbounds_np"],
                "geom_pos_np": morph["geom_pos_np"],
                "geom_quat_np": morph["geom_quat_np"],
                "geom_base_prior_np": morph["geom_base_prior_np"],
                "z_floor": morph["z_floor"],
                "arena_bound": morph["arena_bound"],
                "max_pair_dist": morph["max_pair_dist"].cpu(),
                "extremity_idx": morph["extremity_idx"],
                "top_link_idx": morph["top_link_idx"],
                "top_geom_idx": morph["top_geom_idx"],
                "ext_geom_idx": morph["ext_geom_idx"],
                "ac_state": ac.state_dict(),
                "opt_state": optimizer.state_dict(),
                "lr": lr,
                "max_top_z_ever": max_top_z_ever,
                "tutor": tutor.export_state(),
                "live_worlds": {
                    "qpos": env.qpos.detach().cpu(),
                    "qvel": env.qvel.detach().cpu(),
                    "sact": env.smoothed_action.detach().cpu(),
                    "fatigue": fatigue.detach().cpu(),
                },
                "history": history,
            }
            _atomic_save_checkpoint(ckpt, out_dir / "latest.pt")
            if upd % 100 == 0 or upd == total_updates:
                plot_v5_dashboard(history, tutor, morph, args.robot, out_dir)

    recorder.save_atomic(highlights_path)
    plot_v5_dashboard(history, tutor, morph, args.robot, out_dir)
    print("\n=== EVALUATING 0-TELEPORT TUTOR-GUIDED TRAJECTORIES FROM BIRTH #0 ===", flush=True)
    eval_res = evaluate_and_render_v5(args.robot, ac, tutor, morph, out_dir, device)
    (out_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "robot": args.robot,
                "L_span": L,
                "G_geoms": G,
                "highlight_clips_saved": len(recorder.clips),
                "best_clean_z": round(recorder.best_clean_z, 3),
                "history_tail": history[-1] if history else {},
                "tutor_summary": {
                    "total_solved": tutor.total_solved,
                    "total_attempts": tutor.total_attempts,
                    "naive_solves": tutor.naive_solves,
                    "naive_attempts": tutor.naive_attempts,
                    "cur_target_c": round(tutor.cur_target_c, 3),
                    "c_grid_mean": round(tutor.c_grid_mean, 3),
                    "max_solved_z": round(tutor.max_solved_z, 3),
                    "max_solved_xy": round(tutor.max_solved_xy, 3),
                    "geom_competence": {
                        gn: round(float(c) * 100.0, 1)
                        for gn, c in zip(morph["geom_names"], tutor.geom_competence.cpu().tolist())
                    },
                },
                "eval": eval_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved v5 Tutor-Solver checkpoint, live highlights.npz ({len(recorder.clips)} clips), dashboard, & MP4s to {out_dir}/", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v5 Immortal Weak-Neck + Normal-Pain Tutor-Solver GPU-PPO")
    p.add_argument("--robot", choices=["humanoid_neck", "humanoid_open", "humanoid", "snake", "rover"], default="humanoid_neck")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--total-steps", type=int, default=240_000_000)
    p.add_argument("--minibatch-size", type=int, default=16384)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--motor-noise", type=float, default=0.02)
    p.add_argument("--sensor-noise", type=float, default=0.01)
    p.add_argument("--resume", type=str, default=None, help="Path to v5 latest.pt to resume immortal life")
    p.add_argument("--save-dir", type=str, default="checkpoints_spatial_ppo_neck_v5")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train_spatial_keypoint_ppo(parse_args())
