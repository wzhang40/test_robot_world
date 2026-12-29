"""Minimal, Self-Contained, 100% Body-Blind Pure-Physics Jump Discovery (`queries/minimal_physics_jumps.py`).

Trains `K = 6` independent specialists simultaneously on open flat ground (`xfrc_applied === 0` everywhere,
zero limb names, zero posture gates, zero preparation-region limits, exact `250 Hz` substep contact physics):
  0. `01_highest_point`        : Maximize `max_t z_max(t)` (peak height of any point on body; no airborne req)
  1. `02_highest_com`          : Maximize `max_t z_CoM(t)` (peak Center-of-Mass height; no airborne req)
  2. `03_highest_lowest_point` : Maximize `max_t z_min(t)` (peak floor clearance of entire body; no airborne req)
  3. `04_longest_airborne_time`: Maximize longest single contiguous `250 Hz` zero-ground-contact flight `t_land - t_to`
  4. `05_farthest_airborne_com`: Maximize longest single contiguous `250 Hz` airborne horizontal CoM travel `||c_h(t_land) - c_h(t_to)||`
  5. `06_farthest_contact_gap` : Maximize longest single contiguous `250 Hz` floor-contact chasm gap
                                 `max(0, min_{t in [t_land, t_land + 1.3*tau0]} p_c(t).d - max_{contacts(t_to)} p_c.d)`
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
import mujoco_warp as mjw
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import warp as wp

from core.axes_and_biology import BoltedLocalInertiaBasis, derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.kinematics import introspect_morphology
from core.universal_gpu_env import UniversalMjWarpEnv
from queries.minimal_se3_modes import (
    MultiModeActorCritic,
    compute_omega_body_tau0_cpu,
    compute_omega_body_tau0_gpu,
    infer_world_frame,
    log,
    save_playable_npz,
)

_STOP_REQUESTED = False

JUMP_SPECS: list[dict[str, Any]] = [
    {"id": 0, "name": "01_highest_point", "unit": "m", "require_air": False, "desc": "Highest highest point max_t z_max(t)"},
    {"id": 1, "name": "02_highest_com", "unit": "m", "require_air": False, "desc": "Highest CoM max_t z_CoM(t)"},
    {"id": 2, "name": "03_highest_lowest_point", "unit": "m", "require_air": False, "desc": "Highest lowest point max_t z_min(t)"},
    {"id": 3, "name": "04_longest_airborne_time", "unit": "s", "require_air": True, "desc": "Longest single airborne time"},
    {"id": 4, "name": "05_farthest_airborne_com", "unit": "m", "require_air": True, "desc": "Farthest single-flight airborne CoM displacement"},
    {"id": 5, "name": "06_farthest_contact_gap", "unit": "m", "require_air": True, "desc": "Farthest single-flight floor-contact chasm gap"},
]


def _on_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[{time.strftime('%H:%M:%S')}] [SIGNAL {signum}] Graceful stop requested — saving atomic checkpoint.", flush=True)


# ---------------------------------------------------------------------------
# 1. Exact 3D Primitive Support Extent & `250 Hz` Substep Contact Kernels
# ---------------------------------------------------------------------------

def geom_vertical_half_cpu(model: mujoco.MjModel, data: mujoco.MjData, g: int, n0: np.ndarray) -> float:
    gt = int(model.geom_type[g])
    sz = model.geom_size[g]
    R = data.geom_xmat[g].reshape(3, 3)
    rx = abs(float(R[:, 0] @ n0))
    ry = abs(float(R[:, 1] @ n0))
    rz = abs(float(R[:, 2] @ n0))
    if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return float(sz[0])
    if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return float(sz[0]) + float(sz[1]) * rz
    if gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return float(sz[1]) * rz + float(sz[0]) * math.sqrt(max(0.0, 1.0 - rz * rz))
    if gt == int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(sz[0]) * rx + float(sz[1]) * ry + float(sz[2]) * rz
    if gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return math.sqrt((float(sz[0]) * rx) ** 2 + (float(sz[1]) * ry) ** 2 + (float(sz[2]) * rz) ** 2)
    if gt == int(mujoco.mjtGeom.mjGEOM_MESH):
        ab = model.geom_aabb[g]
        return float(ab[3]) * rx + float(ab[4]) * ry + float(ab[5]) * rz
    return float(model.geom_rbound[g])


def geom_vertical_center_cpu(model: mujoco.MjModel, data: mujoco.MjData, g: int, n0: np.ndarray) -> float:
    gp = data.geom_xpos[g]
    if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        R = data.geom_xmat[g].reshape(3, 3)
        gp = gp + R @ model.geom_aabb[g, :3]
    return float(gp @ n0)


def infer_floor_offset_cpu(model: mujoco.MjModel, robot_bids: set[int], n0: np.ndarray) -> float:
    d_tmp = mujoco.MjData(model)
    mujoco.mj_forward(model, d_tmp)
    planes = [
        float(d_tmp.geom_xpos[g] @ n0)
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) not in robot_bids and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
    ]
    return float(min(planes)) if planes else 0.0


def build_neutral_standing_seed(
    cpu_env: BlindRobotEnv,
    robot_bids: set[int],
    phys_gids: list[int],
    n0: np.ndarray,
    z_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Derive 100% body-blind neutral standing/resting pose placed cleanly on `z_floor` with active contact."""
    m, d = cpu_env.model, cpu_env.data
    q = cpu_env._home_qpos.astype(np.float64).copy()
    if cpu_env._root_freejoint_name:
        qa = int(m.joint(cpu_env._root_freejoint_name).qposadr[0])
        q[qa : qa + 3] = 0.0
        q[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
    for jn in cpu_env._joint_names:
        jid = int(m.joint(jn).id)
        if int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            jqa = int(m.jnt_qposadr[jid])
            lo, hi = (float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])) if bool(m.jnt_limited[jid]) else (-1.5, 1.5)
            q[jqa] = float(np.clip(0.0, lo, hi))

    d.qpos[:] = q
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    z_bot = min((geom_vertical_center_cpu(m, d, g, n0) - z_floor) - geom_vertical_half_cpu(m, d, g, n0) for g in phys_gids)
    if cpu_env._root_freejoint_name:
        qa = int(m.joint(cpu_env._root_freejoint_name).qposadr[0])
        q[qa : qa + 3] -= z_bot * n0

    d.qpos[:] = q
    d.qvel[:] = 0.0
    a0 = cpu_env._neutral_action.astype(np.float32).copy()
    ctrl_v = cpu_env._ctrl_low + 0.5 * (a0.astype(np.float64) + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
    for ia, an in enumerate(cpu_env._act_names):
        d.actuator(an).ctrl = ctrl_v[ia]
    for _ in range(6):
        mujoco.mj_step(m, d)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    q_seed = d.qpos.astype(np.float32).copy()
    v_seed = np.zeros(m.nv, dtype=np.float32)
    b_list = sorted(robot_bids)
    bm = m.body_mass[b_list]
    bm = bm / max(float(np.sum(bm)), 1e-8)
    com0 = np.sum(d.xipos[b_list] * bm[:, None], axis=0)
    z_com0 = float(com0 @ n0) - z_floor
    z_max0 = max((geom_vertical_center_cpu(m, d, g, n0) - z_floor) + geom_vertical_half_cpu(m, d, g, n0) for g in phys_gids)
    z_min0 = max(0.0, min((geom_vertical_center_cpu(m, d, g, n0) - z_floor) - geom_vertical_half_cpu(m, d, g, n0) for g in phys_gids))
    return q_seed, v_seed, a0, (z_max0, z_com0, z_min0)


@wp.kernel
def _clear_substep_contacts_kernel(
    sub_has_con: wp.array(dtype=int),
    sub_umin: wp.array(dtype=float),
    sub_umax: wp.array(dtype=float),
    sub_vmin: wp.array(dtype=float),
    sub_vmax: wp.array(dtype=float),
):
    w = wp.tid()
    sub_has_con[w] = 0
    sub_umin[w] = 1.0e9
    sub_umax[w] = -1.0e9
    sub_vmin[w] = 1.0e9
    sub_vmax[w] = -1.0e9


@wp.kernel
def _scatter_substep_contacts_kernel(
    nacon: wp.array(dtype=int),
    con_worldid: wp.array(dtype=int),
    con_geom: wp.array(dtype=wp.vec2i),
    con_pos: wp.array(dtype=wp.vec3),
    con_efc: wp.array2d(dtype=int),
    is_robot_geom: wp.array(dtype=int),
    u_front: wp.vec3,
    l_left: wp.vec3,
    sub_has_con: wp.array(dtype=int),
    sub_umin: wp.array(dtype=float),
    sub_umax: wp.array(dtype=float),
    sub_vmin: wp.array(dtype=float),
    sub_vmax: wp.array(dtype=float),
):
    c = wp.tid()
    if c >= nacon[0]:
        return
    if con_efc[c, 0] < 0:
        return
    gm = con_geom[c]
    r0 = is_robot_geom[gm[0]]
    r1 = is_robot_geom[gm[1]]
    if r0 == r1:
        return
    w = con_worldid[c]
    p = con_pos[c]
    u = wp.dot(p, u_front)
    v = wp.dot(p, l_left)
    sub_has_con[w] = 1
    wp.atomic_min(sub_umin, w, u)
    wp.atomic_max(sub_umax, w, u)
    wp.atomic_min(sub_vmin, w, v)
    wp.atomic_max(sub_vmax, w, v)


@wp.kernel
def _update_jump_substep_metrics_kernel(
    xipos: wp.array2d(dtype=wp.vec3),
    geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xquat: wp.array2d(dtype=wp.quat),
    robot_bids: wp.array(dtype=int),
    body_masses_norm: wp.array(dtype=float),
    phys_gids: wp.array(dtype=int),
    geom_types: wp.array(dtype=int),
    geom_sizes: wp.array(dtype=wp.vec3),
    geom_rbounds: wp.array(dtype=float),
    geom_aabb_centers: wp.array(dtype=wp.vec3),
    geom_aabb_halves: wp.array(dtype=wp.vec3),
    n_bodies: int,
    n_geoms: int,
    n0: wp.vec3,
    u_front: wp.vec3,
    l_left: wp.vec3,
    z_floor: float,
    dt_sub: float,
    settle_substeps: int,
    sub_has_con: wp.array(dtype=int),
    sub_umin: wp.array(dtype=float),
    sub_umax: wp.array(dtype=float),
    sub_vmin: wp.array(dtype=float),
    sub_vmax: wp.array(dtype=float),
    # Persistent per-world episode jump state:
    has_grounded: wp.array(dtype=int),
    is_airborne: wp.array(dtype=int),
    air_substeps: wp.array(dtype=int),
    last_g_com_uv: wp.array(dtype=wp.vec2),
    last_g_cbox: wp.array2d(dtype=float),
    to_com_uv: wp.array(dtype=wp.vec2),
    to_cbox: wp.array2d(dtype=float),
    prev_com_z: wp.array(dtype=float),
    best_up_vz: wp.array(dtype=float),
    # 3 cyclic pending post-landing sandpit verification slots per world:
    pend_active: wp.array2d(dtype=int),
    pend_timer: wp.array2d(dtype=int),
    pend_dir_uv: wp.array2d(dtype=wp.vec2),
    pend_s_to: wp.array2d(dtype=float),
    pend_min_sand: wp.array2d(dtype=float),
    pend_ptr: wp.array(dtype=int),
    # Running episode maxima for the 6 physical objectives:
    best_z_max: wp.array(dtype=float),
    best_z_com: wp.array(dtype=float),
    best_z_min: wp.array(dtype=float),
    best_air_time: wp.array(dtype=float),
    best_air_com: wp.array(dtype=float),
    best_con_gap: wp.array(dtype=float),
):
    w = wp.tid()

    # 1) Exact CoM & upward vertical speed
    com = wp.vec3(0.0, 0.0, 0.0)
    for bi in range(n_bodies):
        bid = robot_bids[bi]
        com = com + xipos[w, bid] * body_masses_norm[bi]
    z_com = wp.dot(com, n0) - z_floor
    vz = (z_com - prev_com_z[w]) / dt_sub
    prev_com_z[w] = z_com
    if vz > best_up_vz[w]:
        best_up_vz[w] = vz
    com_uv = wp.vec2(wp.dot(com, u_front), wp.dot(com, l_left))

    # 2) Exact 3D primitive vertical bounds `[z_min, z_max]` (MuJoCo `geom_xquat` is scalar-first `(w, x, y, z)`)
    z_hi = float(-1.0e9)
    z_lo = float(1.0e9)
    for gi in range(n_geoms):
        gid = phys_gids[gi]
        gp = geom_xpos[w, gid]
        gq = geom_xquat[w, gid]
        qw = gq[0]
        qx = gq[1]
        qy = gq[2]
        qz = gq[3]

        rx_vec = wp.vec3(1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz), 2.0 * (qx * qz - qw * qy))
        ry_vec = wp.vec3(2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx))
        rz_vec = wp.vec3(2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy))

        rx = wp.abs(wp.dot(rx_vec, n0))
        ry = wp.abs(wp.dot(ry_vec, n0))
        rz = wp.abs(wp.dot(rz_vec, n0))

        gt = geom_types[gi]
        sz = geom_sizes[gi]
        hg = geom_rbounds[gi]
        if gt == 2:      # mjGEOM_SPHERE
            hg = sz[0]
        elif gt == 3:    # mjGEOM_CAPSULE
            hg = sz[0] + sz[1] * rz
        elif gt == 5:    # mjGEOM_CYLINDER
            hg = sz[1] * rz + sz[0] * wp.sqrt(wp.max(0.0, 1.0 - rz * rz))
        elif gt == 6:    # mjGEOM_BOX
            hg = sz[0] * rx + sz[1] * ry + sz[2] * rz
        elif gt == 4:    # mjGEOM_ELLIPSOID
            hg = wp.sqrt((sz[0] * rx) * (sz[0] * rx) + (sz[1] * ry) * (sz[1] * ry) + (sz[2] * rz) * (sz[2] * rz))
        elif gt == 7:    # mjGEOM_MESH
            ac = geom_aabb_centers[gi]
            ah = geom_aabb_halves[gi]
            gp = gp + rx_vec * ac[0] + ry_vec * ac[1] + rz_vec * ac[2]
            hg = ah[0] * rx + ah[1] * ry + ah[2] * rz

        gz = wp.dot(gp, n0) - z_floor
        if gz + hg > z_hi:
            z_hi = gz + hg
        if gz - hg < z_lo:
            z_lo = gz - hg

    z_min_cl = wp.max(0.0, z_lo)
    if z_hi > best_z_max[w]:
        best_z_max[w] = z_hi
    if z_com > best_z_com[w]:
        best_z_com[w] = z_com
    if z_min_cl > best_z_min[w]:
        best_z_min[w] = z_min_cl

    # 3) Update any active post-landing sandpit verification windows (Objective 6)
    grounded = sub_has_con[w]
    umin = sub_umin[w]
    umax = sub_umax[w]
    vmin = sub_vmin[w]
    vmax = sub_vmax[w]

    for sl in range(3):
        if pend_active[w, sl] == 1:
            if grounded == 1:
                du = pend_dir_uv[w, sl][0]
                dv = pend_dir_uv[w, sl][1]
                min_p = wp.min(umin * du, umax * du) + wp.min(vmin * dv, vmax * dv)
                if min_p < pend_min_sand[w, sl]:
                    pend_min_sand[w, sl] = min_p
            nt = pend_timer[w, sl] + 1
            pend_timer[w, sl] = nt
            if nt >= settle_substeps:
                gap = wp.max(0.0, pend_min_sand[w, sl] - pend_s_to[w, sl])
                if gap > best_con_gap[w]:
                    best_con_gap[w] = gap
                pend_active[w, sl] = 0

    # 4) Exact `250 Hz` grounded <-> airborne state machine (Objectives 4, 5, 6)
    if grounded == 1:
        if is_airborne[w] == 1:
            # Touchdown (`t = t_land`): finalize flight `[t_to, t_land]`!
            n_air = air_substeps[w]
            t_air = float(n_air) * dt_sub
            if t_air > best_air_time[w]:
                best_air_time[w] = t_air
            d_uv = com_uv - to_com_uv[w]
            dist_com = wp.length(d_uv)
            if dist_com > best_air_com[w]:
                best_air_com[w] = dist_com

            if n_air >= 2:
                du = float(1.0)
                dv = float(0.0)
                if dist_com > 1.0e-5:
                    du = d_uv[0] / dist_com
                    dv = d_uv[1] / dist_com
                s_to = wp.max(to_cbox[w, 0] * du, to_cbox[w, 1] * du) + wp.max(to_cbox[w, 2] * dv, to_cbox[w, 3] * dv)
                s_land0 = wp.min(umin * du, umax * du) + wp.min(vmin * dv, vmax * dv)
                sl_new = pend_ptr[w] % 3
                pend_ptr[w] = pend_ptr[w] + 1
                # If overwriting an unfinished slot (rare >3 landings inside 0.45s), never commit unverified gap
                pend_active[w, sl_new] = 1
                pend_timer[w, sl_new] = 1
                pend_dir_uv[w, sl_new] = wp.vec2(du, dv)
                pend_s_to[w, sl_new] = s_to
                pend_min_sand[w, sl_new] = s_land0

            is_airborne[w] = 0
            air_substeps[w] = 0

        has_grounded[w] = 1
        last_g_com_uv[w] = com_uv
        last_g_cbox[w, 0] = umin
        last_g_cbox[w, 1] = umax
        last_g_cbox[w, 2] = vmin
        last_g_cbox[w, 3] = vmax
    else:
        if has_grounded[w] == 1:
            if is_airborne[w] == 0:
                is_airborne[w] = 1
                air_substeps[w] = 1
                to_com_uv[w] = last_g_com_uv[w]
                to_cbox[w, 0] = last_g_cbox[w, 0]
                to_cbox[w, 1] = last_g_cbox[w, 1]
                to_cbox[w, 2] = last_g_cbox[w, 2]
                to_cbox[w, 3] = last_g_cbox[w, 3]
            else:
                air_substeps[w] = air_substeps[w] + 1

            t_air_live = float(air_substeps[w]) * dt_sub
            if t_air_live > best_air_time[w]:
                best_air_time[w] = t_air_live
            dist_live = wp.length(com_uv - to_com_uv[w])
            if dist_live > best_air_com[w]:
                best_air_com[w] = dist_live


class SubstepJumpTrackerGPU:
    """CUDA-Graph-captured `250 Hz` physics + exact substep contact/geometry jump observer."""

    def __init__(
        self,
        gpu_env: UniversalMjWarpEnv,
        basis: BoltedLocalInertiaBasis,
        phys_gids: list[int],
        u_front: np.ndarray,
        l_left: np.ndarray,
        n0_up: np.ndarray,
        z_floor: float,
        tau0: float,
        z_init_tuple: tuple[float, float, float],
    ) -> None:
        self.gpu_env = gpu_env
        self.N = gpu_env.num_envs
        self.device = gpu_env.device
        self.wp_dev = str(self.device)
        m = gpu_env.model
        self.dt_sub = float(m.opt.timestep)
        self.settle_substeps = max(25, int(round(1.30 * tau0 / max(self.dt_sub, 1e-6))))
        self.z_init = z_init_tuple
        self.z_floor = float(z_floor)

        robot_bid_set = set(int(b) for b in basis.body_ids)
        is_rob_g = np.array([1 if int(m.geom_bodyid[g]) in robot_bid_set else 0 for g in range(m.ngeom)], dtype=np.int32)
        g_types = np.array([int(m.geom_type[g]) for g in phys_gids], dtype=np.int32)
        g_sizes = np.array([m.geom_size[g, :3] for g in phys_gids], dtype=np.float32)
        g_rbounds = np.array([float(m.geom_rbound[g]) for g in phys_gids], dtype=np.float32)
        g_aabb_c = np.array([m.geom_aabb[g, 0:3] for g in phys_gids], dtype=np.float32)
        g_aabb_h = np.array([m.geom_aabb[g, 3:6] for g in phys_gids], dtype=np.float32)

        self.is_rob_g_wp = wp.array(is_rob_g, dtype=int, device=self.wp_dev)
        self.rbids_wp = wp.array(np.asarray(basis.body_ids, dtype=np.int32), dtype=int, device=self.wp_dev)
        self.bmass_wp = wp.array(np.asarray(basis.body_masses_norm, dtype=np.float32), dtype=float, device=self.wp_dev)
        self.pgids_wp = wp.array(np.asarray(phys_gids, dtype=np.int32), dtype=int, device=self.wp_dev)
        self.gtypes_wp = wp.array(g_types, dtype=int, device=self.wp_dev)
        self.gsizes_wp = wp.array(g_sizes, dtype=wp.vec3, device=self.wp_dev)
        self.grbounds_wp = wp.array(g_rbounds, dtype=float, device=self.wp_dev)
        self.gaabbc_wp = wp.array(g_aabb_c, dtype=wp.vec3, device=self.wp_dev)
        self.gaabbh_wp = wp.array(g_aabb_h, dtype=wp.vec3, device=self.wp_dev)

        self.n_bodies = len(basis.body_ids)
        self.n_geoms = len(phys_gids)
        self.n0_wp = wp.vec3(float(n0_up[0]), float(n0_up[1]), float(n0_up[2]))
        self.uf_wp = wp.vec3(float(u_front[0]), float(u_front[1]), float(u_front[2]))
        self.ll_wp = wp.vec3(float(l_left[0]), float(l_left[1]), float(l_left[2]))
        self.naconmax = int(gpu_env.mjw_data.contact.dist.shape[0])

        # Allocate per-world buffers backed by PyTorch tensors for fast vectorized resets & reads
        self.sub_has_con = torch.zeros(self.N, dtype=torch.int32, device=self.device)
        self.sub_umin = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self.sub_umax = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self.sub_vmin = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self.sub_vmax = torch.zeros(self.N, dtype=torch.float32, device=self.device)

        self.has_grounded = torch.zeros(self.N, dtype=torch.int32, device=self.device)
        self.is_airborne = torch.zeros(self.N, dtype=torch.int32, device=self.device)
        self.air_substeps = torch.zeros(self.N, dtype=torch.int32, device=self.device)
        self.last_g_com_uv = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.last_g_cbox = torch.zeros((self.N, 4), dtype=torch.float32, device=self.device)
        self.to_com_uv = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.to_cbox = torch.zeros((self.N, 4), dtype=torch.float32, device=self.device)
        self.prev_com_z = torch.full((self.N,), float(z_init_tuple[1]), dtype=torch.float32, device=self.device)
        self.best_up_vz = torch.zeros(self.N, dtype=torch.float32, device=self.device)

        self.pend_active = torch.zeros((self.N, 3), dtype=torch.int32, device=self.device)
        self.pend_timer = torch.zeros((self.N, 3), dtype=torch.int32, device=self.device)
        self.pend_dir_uv = torch.zeros((self.N, 3, 2), dtype=torch.float32, device=self.device)
        self.pend_s_to = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.pend_min_sand = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.pend_ptr = torch.zeros(self.N, dtype=torch.int32, device=self.device)

        self.best_z_max = torch.full((self.N,), float(z_init_tuple[0]), dtype=torch.float32, device=self.device)
        self.best_z_com = torch.full((self.N,), float(z_init_tuple[1]), dtype=torch.float32, device=self.device)
        self.best_z_min = torch.full((self.N,), float(z_init_tuple[2]), dtype=torch.float32, device=self.device)
        self.best_air_time = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self.best_air_com = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self.best_con_gap = torch.zeros(self.N, dtype=torch.float32, device=self.device)

        # Warp views (`wp.from_torch` maps `torch.int32 -> wp.int32` and `torch.float32 -> wp.float32` automatically)
        self._wp_sub_has = wp.from_torch(self.sub_has_con)
        self._wp_umin = wp.from_torch(self.sub_umin)
        self._wp_umax = wp.from_torch(self.sub_umax)
        self._wp_vmin = wp.from_torch(self.sub_vmin)
        self._wp_vmax = wp.from_torch(self.sub_vmax)

        self._wp_has_g = wp.from_torch(self.has_grounded)
        self._wp_is_air = wp.from_torch(self.is_airborne)
        self._wp_air_sub = wp.from_torch(self.air_substeps)
        self._wp_lg_com = wp.from_torch(self.last_g_com_uv, dtype=wp.vec2)
        self._wp_lg_box = wp.from_torch(self.last_g_cbox)
        self._wp_to_com = wp.from_torch(self.to_com_uv, dtype=wp.vec2)
        self._wp_to_box = wp.from_torch(self.to_cbox)
        self._wp_prev_cz = wp.from_torch(self.prev_com_z)
        self._wp_best_vz = wp.from_torch(self.best_up_vz)

        self._wp_p_act = wp.from_torch(self.pend_active)
        self._wp_p_tim = wp.from_torch(self.pend_timer)
        self._wp_p_dir = wp.from_torch(self.pend_dir_uv, dtype=wp.vec2)
        self._wp_p_sto = wp.from_torch(self.pend_s_to)
        self._wp_p_msd = wp.from_torch(self.pend_min_sand)
        self._wp_p_ptr = wp.from_torch(self.pend_ptr)

        self._wp_bzmax = wp.from_torch(self.best_z_max)
        self._wp_bzcom = wp.from_torch(self.best_z_com)
        self._wp_bzmin = wp.from_torch(self.best_z_min)
        self._wp_bairt = wp.from_torch(self.best_air_time)
        self._wp_bairc = wp.from_torch(self.best_air_com)
        self._wp_bgap = wp.from_torch(self.best_con_gap)

        # Capture fused `frame_skip` physics + `250 Hz` jump observer CUDA Graph
        self._graph: Any = None
        if self.device.type == "cuda" and gpu_env._step_graph is not None:
            self._run_substeps_eager(1)
            with wp.ScopedCapture(device=self.wp_dev) as cap:
                self._run_substeps_eager(gpu_env.frame_skip)
            self._graph = cap.graph

    def _launch_observer_once(self) -> None:
        d = self.gpu_env.mjw_data
        wp.launch(
            _clear_substep_contacts_kernel,
            dim=self.N,
            inputs=[self._wp_sub_has, self._wp_umin, self._wp_umax, self._wp_vmin, self._wp_vmax],
            device=self.wp_dev,
        )
        wp.launch(
            _scatter_substep_contacts_kernel,
            dim=self.naconmax,
            inputs=[
                d.nacon, d.contact.worldid, d.contact.geom, d.contact.pos, d.contact.efc_address,
                self.is_rob_g_wp, self.uf_wp, self.ll_wp,
                self._wp_sub_has, self._wp_umin, self._wp_umax, self._wp_vmin, self._wp_vmax,
            ],
            device=self.wp_dev,
        )
        wp.launch(
            _update_jump_substep_metrics_kernel,
            dim=self.N,
            inputs=[
                d.xipos, d.geom_xpos, d.geom_xquat,
                self.rbids_wp, self.bmass_wp, self.pgids_wp, self.gtypes_wp, self.gsizes_wp, self.grbounds_wp,
                self.gaabbc_wp, self.gaabbh_wp,
                self.n_bodies, self.n_geoms, self.n0_wp, self.uf_wp, self.ll_wp,
                self.z_floor, self.dt_sub, self.settle_substeps,
                self._wp_sub_has, self._wp_umin, self._wp_umax, self._wp_vmin, self._wp_vmax,
                self._wp_has_g, self._wp_is_air, self._wp_air_sub, self._wp_lg_com, self._wp_lg_box,
                self._wp_to_com, self._wp_to_box, self._wp_prev_cz, self._wp_best_vz,
                self._wp_p_act, self._wp_p_tim, self._wp_p_dir, self._wp_p_sto, self._wp_p_msd, self._wp_p_ptr,
                self._wp_bzmax, self._wp_bzcom, self._wp_bzmin, self._wp_bairt, self._wp_bairc, self._wp_bgap,
            ],
            device=self.wp_dev,
        )

    def _run_substeps_eager(self, n_sub: int) -> None:
        for _ in range(n_sub):
            mjw.step(self.gpu_env.mjw_model, self.gpu_env.mjw_data)
            self._launch_observer_once()

    def reset_worlds(self, w_ids: torch.Tensor) -> None:
        if w_ids.numel() == 0:
            return
        self.has_grounded[w_ids] = 0
        self.is_airborne[w_ids] = 0
        self.air_substeps[w_ids] = 0
        self.last_g_com_uv[w_ids] = 0.0
        self.last_g_cbox[w_ids] = 0.0
        self.to_com_uv[w_ids] = 0.0
        self.to_cbox[w_ids] = 0.0
        self.prev_com_z[w_ids] = float(self.z_init[1])
        self.best_up_vz[w_ids] = 0.0
        self.pend_active[w_ids] = 0
        self.pend_timer[w_ids] = 0
        self.pend_dir_uv[w_ids] = 0.0
        self.pend_s_to[w_ids] = 0.0
        self.pend_min_sand[w_ids] = 0.0
        self.pend_ptr[w_ids] = 0

        self.best_z_max[w_ids] = float(self.z_init[0])
        self.best_z_com[w_ids] = float(self.z_init[1])
        self.best_z_min[w_ids] = float(self.z_init[2])
        self.best_air_time[w_ids] = 0.0
        self.best_air_com[w_ids] = 0.0
        self.best_con_gap[w_ids] = 0.0

        # Seed initial `t = 0` grounded footprint immediately from current `mjw_data` forward state!
        d = self.gpu_env.mjw_data
        wp.launch(
            _clear_substep_contacts_kernel,
            dim=self.N,
            inputs=[self._wp_sub_has, self._wp_umin, self._wp_umax, self._wp_vmin, self._wp_vmax],
            device=self.wp_dev,
        )
        wp.launch(
            _scatter_substep_contacts_kernel,
            dim=self.naconmax,
            inputs=[
                d.nacon, d.contact.worldid, d.contact.geom, d.contact.pos, d.contact.efc_address,
                self.is_rob_g_wp, self.uf_wp, self.ll_wp,
                self._wp_sub_has, self._wp_umin, self._wp_umax, self._wp_vmin, self._wp_vmax,
            ],
            device=self.wp_dev,
        )
        hg_init = self.sub_has_con[w_ids]
        self.has_grounded[w_ids] = hg_init
        c_box_init = torch.stack(
            [self.sub_umin[w_ids], self.sub_umax[w_ids], self.sub_vmin[w_ids], self.sub_vmax[w_ids]], dim=-1
        )
        self.last_g_cbox[w_ids] = torch.where((hg_init == 1).unsqueeze(-1), c_box_init, torch.zeros_like(c_box_init))

    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Advance `frame_skip` `250 Hz` substeps with exact contact/jump tracking -> `bad_mask` `(N,)`."""
        ge = self.gpu_env
        act = torch.clamp(action.to(self.device, dtype=torch.float32), -1.0, 1.0)
        if ge.motor_noise > 0.0:
            act = torch.clamp(act + ge.motor_noise * torch.randn_like(act), -1.0, 1.0)
        alpha = ge.action_smoothing
        ge.smoothed_action = (1.0 - alpha) * ge.smoothed_action + alpha * act
        ctrl_vals = ge._ctrl_low + 0.5 * (ge.smoothed_action + 1.0) * (ge._ctrl_high - ge._ctrl_low)
        ge.ctrl[:, ge._act_ids] = ctrl_vals

        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._run_substeps_eager(ge.frame_skip)

        bad = (
            ~torch.isfinite(ge.qpos).all(dim=-1)
            | ~torch.isfinite(ge.qvel).all(dim=-1)
            | ~torch.isfinite(ge.qacc).all(dim=-1)
            | ~torch.isfinite(ge.sensordata).all(dim=-1)
            | (ge.qpos.abs().max(dim=-1).values > 250.0)
            | (ge.xpos[:, :, 2].abs().max(dim=-1).values > 25.0)
            | (ge.qvel.abs().max(dim=-1).values > 65.0)
            | (ge.qacc.abs().max(dim=-1).values > 5000.0)
        )
        return bad

    def compute_dimensionless_scores(self, k_env: torch.Tensor, L: float, tau0: float) -> torch.Tensor:
        """Return running best dimensionless episode score `M_t >= 0` for each world's assigned objective `0..5` (`0` shaping!)."""
        L_s = max(L, 1e-4)
        t_s = max(tau0, 1e-4)
        s0 = torch.clamp((self.best_z_max - float(self.z_init[0])) / L_s, min=0.0)
        s1 = torch.clamp((self.best_z_com - float(self.z_init[1])) / L_s, min=0.0)
        s2 = torch.clamp((self.best_z_min - float(self.z_init[2])) / L_s, min=0.0)
        s3 = torch.clamp(self.best_air_time / t_s, min=0.0)
        s4 = torch.clamp(self.best_air_com / L_s, min=0.0)
        s5 = torch.clamp(self.best_con_gap / L_s, min=0.0)

        stacked = torch.stack([s0, s1, s2, s3, s4, s5], dim=-1)
        return torch.gather(stacked, 1, k_env.unsqueeze(1)).squeeze(1)


# ---------------------------------------------------------------------------
# 2. Real Onboard Observations + `fp64` CPU Substep-Exact Evaluator & Parity
# ---------------------------------------------------------------------------

def build_jump_obs_gpu(
    gpu_env: UniversalMjWarpEnv,
    basis: BoltedLocalInertiaBasis,
    R_b2c_gpu: torch.Tensor,
    n0_t: torch.Tensor,
    u_front_t: torch.Tensor,
    com_now: torch.Tensor,
    vcom_now: torch.Tensor,
    omega_b_tau0: torch.Tensor,
    time_rem_norm: torch.Tensor,
    best_so_far_norm: torch.Tensor,
    z_floor: float,
    L: float,
    v0: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% Markovian Onboard Observation (`base_obs + 15` dims, zero virtual targets):
      `[base_obs, g_body (3), u_body (3), v_body / v0 (3), tanh(0.5 * omega_b * tau0) (3), h / L (1), time_rem (1), best_M_t (1)]`
    """
    base_obs = torch.nan_to_num(gpu_env.get_obs(apply_noise=(gpu_env.sensor_noise > 0.0)), nan=0.0)
    Rb = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
    Rb_T = Rb.transpose(1, 2)
    gb = torch.matmul(Rb_T, (-n0_t).expand(Rb.shape[0], 3).unsqueeze(-1)).squeeze(-1)
    ub = torch.matmul(Rb_T, u_front_t.expand(Rb.shape[0], 3).unsqueeze(-1)).squeeze(-1)
    vb = torch.clamp(torch.matmul(Rb_T, vcom_now.unsqueeze(-1)).squeeze(-1) / max(v0, 1e-4), -6.0, 6.0)
    wb = torch.tanh(0.5 * omega_b_tau0)
    h_n = (((com_now * n0_t).sum(dim=-1, keepdim=True)) - float(z_floor)) / max(L, 1e-4)
    tr = time_rem_norm.view(-1, 1)
    bm = torch.clamp(best_so_far_norm.view(-1, 1), 0.0, 10.0)
    return torch.cat([base_obs, gb, ub, vb, wb, h_n, tr, bm], dim=-1), Rb


def build_jump_obs_cpu(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    n0_up: np.ndarray,
    u_front: np.ndarray,
    com_now: np.ndarray,
    vcom_now: np.ndarray,
    omega_b_tau0: np.ndarray,
    time_rem_norm: float,
    best_so_far_norm: float,
    z_floor: float,
    L: float,
    v0: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_obs = cpu_env._get_obs().astype(np.float32)
    Rb = basis.body_rot_world_cpu(cpu_env.data)
    Rb_T = Rb.T
    gb = Rb_T @ (-n0_up)
    ub = Rb_T @ u_front
    vb = np.clip((Rb_T @ vcom_now) / max(v0, 1e-4), -6.0, 6.0)
    wb = np.tanh(0.5 * np.asarray(omega_b_tau0, dtype=np.float32))
    h_n = (float(np.dot(com_now, n0_up)) - float(z_floor)) / max(L, 1e-4)
    extra = np.array([*gb, *ub, *vb, *wb, h_n, float(time_rem_norm), min(max(float(best_so_far_norm), 0.0), 10.0)], dtype=np.float32)
    return np.concatenate([base_obs, extra], axis=0).astype(np.float32), Rb


def rollout_jump_fp64_cpu(
    env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    phys_gids: list[int],
    u_front: np.ndarray,
    l_left: np.ndarray,
    n0_up: np.ndarray,
    z_floor: float,
    L: float,
    v0: float,
    tau0: float,
    q_seed: np.ndarray,
    v_seed: np.ndarray,
    a_seed: np.ndarray,
    ep_steps: int,
    policy_fn: Any,
    obj_id: int = 0,
    motor_noise: float = 0.0,
) -> dict[str, Any]:
    """Exact `250 Hz` substep `fp64` CPU rollout (`xfrc_applied === 0.0`) mirroring `SubstepJumpTrackerGPU`."""
    m, d = env.model, env.data
    m.opt.iterations = max(int(m.opt.iterations), 80)
    m.opt.ls_iterations = max(int(m.opt.ls_iterations), 50)
    dt_sub = float(m.opt.timestep)
    dt = dt_sub * env.frame_skip
    settle_substeps = max(25, int(round(1.30 * tau0 / max(dt_sub, 1e-6))))
    robot_bid_set = set(int(b) for b in basis.body_ids)
    is_rob_g = np.array([int(m.geom_bodyid[g]) in robot_bid_set for g in range(m.ngeom)], dtype=bool)

    d.xfrc_applied[:] = 0.0
    d.qpos[:] = q_seed.astype(np.float64)
    d.qvel[:] = v_seed.astype(np.float64)
    d.qacc[:] = 0.0
    d.qacc_warmstart[:] = 0.0
    d.sensordata[:] = 0.0
    d.actuator_force[:] = 0.0
    env._smoothed_action[:] = a_seed.astype(np.float64)
    ctrl_v = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
    for ia, an in enumerate(env._act_names):
        d.actuator(an).ctrl = ctrl_v[ia]
    mujoco.mj_forward(m, d)

    def _scan_contacts() -> tuple[bool, float, float, float, float]:
        has_c = False
        umin, umax, vmin, vmax = 1e9, -1e9, 1e9, -1e9
        for ci in range(d.ncon):
            con = d.contact[ci]
            if con.efc_address < 0:
                continue
            if bool(is_rob_g[int(con.geom1)]) == bool(is_rob_g[int(con.geom2)]):
                continue
            has_c = True
            u = float(con.pos @ u_front)
            v = float(con.pos @ l_left)
            umin, umax = min(umin, u), max(umax, u)
            vmin, vmax = min(vmin, v), max(vmax, v)
        return has_c, umin, umax, vmin, vmax

    hc0, u0, u1, v0_c, v1_c = _scan_contacts()
    has_grounded = hc0
    is_airborne = False
    air_substeps = 0
    last_g_com_uv = np.zeros(2, dtype=np.float64)
    last_g_cbox = np.array([u0, u1, v0_c, v1_c] if hc0 else [0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    to_com_uv = np.zeros(2, dtype=np.float64)
    to_cbox = np.zeros(4, dtype=np.float64)
    to_ctrl_tick = 0

    com0 = np.sum(d.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    z_com0 = float(com0 @ n0_up) - z_floor
    z_max0 = max((geom_vertical_center_cpu(m, d, g, n0_up) - z_floor) + geom_vertical_half_cpu(m, d, g, n0_up) for g in phys_gids)
    z_min0 = max(0.0, min((geom_vertical_center_cpu(m, d, g, n0_up) - z_floor) - geom_vertical_half_cpu(m, d, g, n0_up) for g in phys_gids))

    best_z_max, tick_z_max = z_max0, 0
    best_z_com, tick_z_com = z_com0, 0
    best_z_min, tick_z_min = z_min0, 0
    best_air_time, tick_air_time = 0.0, 0
    best_air_com, tick_air_com = 0.0, 0
    best_con_gap, tick_con_gap = 0.0, 0
    best_completed_air_time = 0.0
    best_completed_air_com = 0.0

    # 3 cyclic pending post-landing sandpit slots
    pend_active = [False, False, False]
    pend_timer = [0, 0, 0]
    pend_dir = [np.zeros(2), np.zeros(2), np.zeros(2)]
    pend_s_to = [0.0, 0.0, 0.0]
    pend_min_sand = [0.0, 0.0, 0.0]
    pend_tick = [0, 0, 0]
    pend_ptr = 0

    q_seq = np.zeros((ep_steps, m.nq), dtype=np.float32)
    c_seq = np.zeros((ep_steps, 3), dtype=np.float32)
    air_seq = np.zeros(ep_steps, dtype=bool)
    zmin_seq = np.zeros(ep_steps, dtype=np.float32)
    zmax_seq = np.zeros(ep_steps, dtype=np.float32)

    pc = com0.copy()
    Rb_p = basis.body_rot_world_cpu(d).copy()
    prev_com_z_sub = z_com0
    best_up_vz = 0.0
    rng_mn = np.random.default_rng(2026 + int(obj_id))
    pain_sum = 0.0

    def _cpu_dimless_score() -> float:
        L_s, t_s = max(L, 1e-4), max(tau0, 1e-4)
        if obj_id == 0:
            return max(0.0, (best_z_max - z_max0) / L_s)
        if obj_id == 1:
            return max(0.0, (best_z_com - z_com0) / L_s)
        if obj_id == 2:
            return max(0.0, (best_z_min - z_min0) / L_s)
        if obj_id == 3:
            return max(0.0, best_air_time / t_s)
        if obj_id == 4:
            return max(0.0, best_air_com / L_s)
        return max(0.0, best_con_gap / L_s)

    for t in range(ep_steps):
        cn = np.sum(d.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        q_seq[t], c_seq[t] = d.qpos.astype(np.float32), cn.astype(np.float32)
        vc = (cn - pc) / dt if t > 0 else np.zeros(3, dtype=np.float64)
        pc = cn.copy()
        Rb = basis.body_rot_world_cpu(d)
        wb = compute_omega_body_tau0_cpu(Rb_p, Rb, dt, tau0) if t > 0 else np.zeros(3, dtype=np.float32)
        Rb_p = Rb.copy()
        time_rem = float(ep_steps - t) / max(float(ep_steps), 1.0)
        cur_m_norm = _cpu_dimless_score()

        ob_c, _ = build_jump_obs_cpu(env, basis, n0_up, u_front, cn, vc, wb, time_rem, cur_m_norm, z_floor, L, v0)
        act = np.clip(np.asarray(policy_fn(t, ob_c), dtype=np.float64), -1.0, 1.0)
        if motor_noise > 0.0:
            act = np.clip(act + float(motor_noise) * rng_mn.normal(size=act.shape), -1.0, 1.0)

        alpha = env.action_smoothing
        env._smoothed_action = (1.0 - alpha) * env._smoothed_action + alpha * act
        ctrl_vals = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
        for ia, an in enumerate(env._act_names):
            d.actuator(an).ctrl = ctrl_vals[ia]

        any_air_in_tick = False
        tick_hi, tick_lo = -1e9, 1e9
        for _ in range(env.frame_skip):
            mujoco.mj_step(m, d)
            com_s = np.sum(d.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            z_com_s = float(com_s @ n0_up) - z_floor
            vz_sub = (z_com_s - prev_com_z_sub) / dt_sub
            prev_com_z_sub = z_com_s
            if vz_sub > best_up_vz:
                best_up_vz = vz_sub
            com_uv = np.array([float(com_s @ u_front), float(com_s @ l_left)], dtype=np.float64)

            z_hi = max((geom_vertical_center_cpu(m, d, g, n0_up) - z_floor) + geom_vertical_half_cpu(m, d, g, n0_up) for g in phys_gids)
            z_lo = max(0.0, min((geom_vertical_center_cpu(m, d, g, n0_up) - z_floor) - geom_vertical_half_cpu(m, d, g, n0_up) for g in phys_gids))
            tick_hi = max(tick_hi, z_hi)
            tick_lo = min(tick_lo, z_lo)

            if z_hi > best_z_max:
                best_z_max, tick_z_max = z_hi, t
            if z_com_s > best_z_com:
                best_z_com, tick_z_com = z_com_s, t
            if z_lo > best_z_min:
                best_z_min, tick_z_min = z_lo, t

            grounded, umin, umax, vmin, vmax = _scan_contacts()
            if not grounded:
                any_air_in_tick = True

            for sl in range(3):
                if pend_active[sl]:
                    if grounded:
                        du, dv = float(pend_dir[sl][0]), float(pend_dir[sl][1])
                        min_p = min(umin * du, umax * du) + min(vmin * dv, vmax * dv)
                        if min_p < pend_min_sand[sl]:
                            pend_min_sand[sl] = min_p
                    pend_timer[sl] += 1
                    if pend_timer[sl] >= settle_substeps:
                        gap = max(0.0, pend_min_sand[sl] - pend_s_to[sl])
                        if gap > best_con_gap:
                            best_con_gap, tick_con_gap = gap, pend_tick[sl]
                        pend_active[sl] = False

            if grounded:
                if is_airborne:
                    t_air = air_substeps * dt_sub
                    best_completed_air_time = max(best_completed_air_time, t_air)
                    if t_air >= best_air_time - 1e-9:
                        best_air_time, tick_air_time = max(best_air_time, t_air), (to_ctrl_tick + t) // 2
                    d_uv = com_uv - to_com_uv
                    dist_com = float(np.linalg.norm(d_uv))
                    best_completed_air_com = max(best_completed_air_com, dist_com)
                    if dist_com >= best_air_com - 1e-9:
                        best_air_com, tick_air_com = max(best_air_com, dist_com), (to_ctrl_tick + t) // 2

                    if air_substeps >= 2:
                        du, dv = (float(d_uv[0] / dist_com), float(d_uv[1] / dist_com)) if dist_com > 1e-5 else (1.0, 0.0)
                        s_to = max(to_cbox[0] * du, to_cbox[1] * du) + max(to_cbox[2] * dv, to_cbox[3] * dv)
                        s_land0 = min(umin * du, umax * du) + min(vmin * dv, vmax * dv)
                        sl_n = pend_ptr % 3
                        pend_ptr += 1
                        pend_active[sl_n] = True
                        pend_timer[sl_n] = 1
                        pend_dir[sl_n] = np.array([du, dv], dtype=np.float64)
                        pend_s_to[sl_n] = s_to
                        pend_min_sand[sl_n] = s_land0
                        pend_tick[sl_n] = (to_ctrl_tick + t) // 2
                    is_airborne = False
                    air_substeps = 0

                has_grounded = True
                last_g_com_uv = com_uv.copy()
                last_g_cbox = np.array([umin, umax, vmin, vmax], dtype=np.float64)
            else:
                if has_grounded:
                    if not is_airborne:
                        is_airborne = True
                        air_substeps = 1
                        to_com_uv = last_g_com_uv.copy()
                        to_cbox = last_g_cbox.copy()
                        to_ctrl_tick = t
                    else:
                        air_substeps += 1
                    t_air_l = air_substeps * dt_sub
                    if t_air_l > best_air_time:
                        best_air_time, tick_air_time = t_air_l, (to_ctrl_tick + t) // 2
                    dist_l = float(np.linalg.norm(com_uv - to_com_uv))
                    if dist_l > best_air_com:
                        best_air_com, tick_air_com = dist_l, (to_ctrl_tick + t) // 2

        air_seq[t] = any_air_in_tick
        zmax_seq[t] = float(tick_hi)
        zmin_seq[t] = float(max(0.0, tick_lo))
        cp_t, lp_t = env.compute_normal_pain()
        pain_sum += float(cp_t + lp_t)

    return {
        "best_z_max": float(best_z_max),
        "gain_z_max": float(best_z_max - z_max0),
        "best_z_com": float(best_z_com),
        "gain_z_com": float(best_z_com - z_com0),
        "best_z_min": float(best_z_min),
        "best_air_time": float(best_air_time),
        "completed_air_time": float(best_completed_air_time),
        "best_air_com": float(best_air_com),
        "completed_air_com": float(best_completed_air_com),
        "best_con_gap": float(best_con_gap),
        "mean_pain": float(pain_sum / max(ep_steps, 1)),
        "peak_ticks": [tick_z_max, tick_z_com, tick_z_min, tick_air_time, tick_air_com, tick_con_gap],
        "q_seq": q_seq,
        "c_seq": c_seq,
        "air_seq": air_seq,
        "zmin_seq": zmin_seq,
        "zmax_seq": zmax_seq,
    }


def verify_gpu_cpu_jump_parity(
    robot: str,
    basis: BoltedLocalInertiaBasis,
    phys_gids: list[int],
    u_front: np.ndarray,
    l_left: np.ndarray,
    n0_up: np.ndarray,
    z_floor: float,
    L: float,
    v0: float,
    tau0: float,
    q_seed: np.ndarray,
    v_seed: np.ndarray,
    a_seed: np.ndarray,
    z_init_tuple: tuple[float, float, float],
    device: torch.device,
) -> float:
    """Verify `< 1e-4` GPU (`SubstepJumpTrackerGPU`) vs. `fp64` CPU (`rollout_jump_fp64_cpu`) parity across all 6 metrics!"""
    T_test = 10
    cpu_e = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    cpu_e.reset(seed=0)
    gpu_e = UniversalMjWarpEnv(
        robot=robot, num_envs=4, frame_skip=10, action_smoothing=0.55,
        motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    tracker = SubstepJumpTrackerGPU(gpu_e, basis, phys_gids, u_front, l_left, n0_up, z_floor, tau0, z_init_tuple)

    rng = np.random.default_rng(12345)
    acts_seq = rng.uniform(-1.0, 1.0, size=(T_test, cpu_e.model.nu)).astype(np.float32)
    cpu_obs_list: list[np.ndarray] = []

    def _pol_fn(t_idx: int, ob_c: np.ndarray) -> np.ndarray:
        cpu_obs_list.append(ob_c.copy())
        return acts_seq[t_idx]

    res_cpu = rollout_jump_fp64_cpu(
        cpu_e, basis, phys_gids, u_front, l_left, n0_up, z_floor, L, v0, tau0,
        q_seed, v_seed, a_seed, T_test, _pol_fn, obj_id=0,
    )

    w_all = torch.arange(4, dtype=torch.long, device=device)
    qs_t = torch.as_tensor(np.repeat(q_seed[None, :], 4, axis=0), dtype=torch.float32, device=device)
    vs_t = torch.as_tensor(np.repeat(v_seed[None, :], 4, axis=0), dtype=torch.float32, device=device)
    as_t = torch.as_tensor(np.repeat(a_seed[None, :], 4, axis=0), dtype=torch.float32, device=device)
    gpu_e.branch_from_snapshots(w_all, qs_t, vs_t, as_t)
    tracker.reset_worlds(w_all)

    b_ids_g = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_g = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_g = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    xipos_g = wp.to_torch(gpu_e.mjw_data.xipos)
    n0_t = torch.as_tensor(n0_up, dtype=torch.float32, device=device).view(1, 3)
    uf_t = torch.as_tensor(u_front, dtype=torch.float32, device=device).view(1, 3)
    k_zero = torch.zeros(4, dtype=torch.long, device=device)
    dt = float(cpu_e.model.opt.timestep * 10)

    pc_g = (torch.nan_to_num(xipos_g[:, b_ids_g, :], nan=0.0) * b_mass_g).sum(dim=1)
    Rb_p = basis.body_rot_world_gpu(gpu_e, R_b2c_g)
    vc_g = torch.zeros_like(pc_g)
    wb_g = torch.zeros_like(pc_g)
    max_obs_err = 0.0

    for t in range(T_test):
        cn_g = (torch.nan_to_num(xipos_g[:, b_ids_g, :], nan=0.0) * b_mass_g).sum(dim=1)
        if t > 0:
            vc_g = (cn_g - pc_g) / dt
        pc_g = cn_g.clone()
        Rb_n = basis.body_rot_world_gpu(gpu_e, R_b2c_g)
        if t > 0:
            wb_g = compute_omega_body_tau0_gpu(Rb_p, Rb_n, dt, tau0)
        Rb_p = Rb_n.clone()
        tr_t = torch.full((4,), float(T_test - t) / float(T_test), dtype=torch.float32, device=device)
        m_now = tracker.compute_dimensionless_scores(k_zero, L, tau0)
        ob_g, _ = build_jump_obs_gpu(gpu_e, basis, R_b2c_g, n0_t, uf_t, cn_g, vc_g, wb_g, tr_t, m_now, z_floor, L, v0)
        max_obs_err = max(max_obs_err, float(np.max(np.abs(ob_g[0].detach().cpu().numpy() - cpu_obs_list[t]))))
        act_t = torch.as_tensor(np.repeat(acts_seq[t : t + 1], 4, axis=0), dtype=torch.float32, device=device)
        tracker.step(act_t)

    gpu_vals = [
        float(tracker.best_z_max[0].item()),
        float(tracker.best_z_com[0].item()),
        float(tracker.best_z_min[0].item()),
        float(tracker.best_air_time[0].item()),
        float(tracker.best_air_com[0].item()),
        float(tracker.best_con_gap[0].item()),
    ]
    cpu_vals = [
        res_cpu["best_z_max"],
        res_cpu["best_z_com"],
        res_cpu["best_z_min"],
        res_cpu["best_air_time"],
        res_cpu["best_air_com"],
        res_cpu["best_con_gap"],
    ]
    metric_err = max(abs(a - b) for a, b in zip(gpu_vals, cpu_vals))
    cpu_e.close()
    del gpu_e
    tot_err = max(max_obs_err, metric_err)
    log(f"[PARITY CHECK] max_obs_err={max_obs_err:.2e} | max_6metric_err={metric_err:.2e}")
    return tot_err


# ---------------------------------------------------------------------------
# 3. Event-Centered Visual Filmstrip & `fp64` CPU Evaluation
# ---------------------------------------------------------------------------

def render_jump_filmstrip_row(
    model: mujoco.MjModel,
    res: dict[str, Any],
    peak_tick: int,
    u_front: np.ndarray,
    dt: float,
    L: float,
    title: str,
    subtitle: str,
    renderer: mujoco.Renderer,
    n_cols: int = 8,
) -> Image.Image:
    data = mujoco.MjData(model)
    q_seq, c_seq = res["q_seq"], res["c_seq"]
    air_seq, zmin_seq, zmax_seq = res["air_seq"], res["zmin_seq"], res["zmax_seq"]
    T = len(q_seq)
    tw, th, hh = 235, 172, 26

    # Align camera side-on to the actual horizontal displacement vector of the trajectory!
    dc = c_seq[min(T - 1, max(peak_tick + 10, 1))] - c_seq[0]
    if float(np.linalg.norm(dc[:2])) > 0.15 * L:
        yaw = math.degrees(math.atan2(float(dc[1]), float(dc[0])))
    else:
        yaw = math.degrees(math.atan2(float(u_front[1]), float(u_front[0])))

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = max(0.45, 2.55 * float(L))
    cam.elevation = -14.0
    cam.azimuth = yaw + 92.0

    # Frame 0: start; Frame 1: mid-approach; Frames 2..7: tight window `[peak - 0.60s .. peak + 0.48s]` around peak jump!
    w_pre = max(6, int(round(0.60 / max(dt, 1e-4))))
    w_post = max(6, int(round(0.48 / max(dt, 1e-4))))
    i_lo = max(1, min(T - 7, peak_tick - w_pre))
    i_hi = min(T - 1, max(i_lo + 5, peak_tick + w_post))
    zoom_idxs = np.linspace(i_lo, i_hi, n_cols - 2, dtype=int).tolist()
    idxs = [0, max(0, i_lo // 2)] + zoom_idxs

    row = Image.new("RGB", (tw * n_cols, th + hh), (15, 23, 42))
    drw = ImageDraw.Draw(row)
    drw.text((8, 4), f"{title}   |   {subtitle}", fill=(241, 245, 249))
    c0 = c_seq[0]

    for col, fi in enumerate(idxs):
        data.qpos[:] = q_seq[fi]
        mujoco.mj_forward(model, data)
        cn = c_seq[fi]
        cam.lookat[:] = [float(cn[0]), float(cn[1]), max(0.38 * float(L), 0.75 * float(cn[2]))]
        renderer.update_scene(data, camera=cam)
        tile = Image.fromarray(renderer.render())
        td = ImageDraw.Draw(tile)
        d_xy = float(np.linalg.norm(cn[:2] - c0[:2]))
        tag = "AIR" if bool(air_seq[fi]) else "GND"
        bg_col = (6, 78, 59) if bool(air_seq[fi]) else (15, 23, 42)
        td.rectangle([0, th - 20, tw, th], fill=bg_col)
        td.text(
            (5, th - 16),
            f"t={fi*dt:3.1f}s [{tag}] z:{zmin_seq[fi]:.2f}..{zmax_seq[fi]:.2f}m d:{d_xy:.1f}m",
            fill=(226, 232, 240),
        )
        row.paste(tile, (col * tw, hh))
    return row


def evaluate_jumps_fp64_cpu(
    ac: MultiModeActorCritic,
    robot: str,
    basis: BoltedLocalInertiaBasis,
    phys_gids: list[int],
    u_front: np.ndarray,
    l_left: np.ndarray,
    n0_up: np.ndarray,
    z_floor: float,
    L: float,
    v0: float,
    tau0: float,
    q_seed: np.ndarray,
    v_seed: np.ndarray,
    a_seed: np.ndarray,
    ep_steps: int,
    active_specs: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Image.Image]:
    specs = active_specs if active_specs is not None else JUMP_SPECS
    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    env.reset(seed=0)
    dt = float(env.model.opt.timestep * env.frame_skip)
    rend = mujoco.Renderer(env.model, height=172, width=235)

    ac_cpu = MultiModeActorCritic(len(specs), ac.obs_dim, ac.act_dim, hidden=ac.hidden)
    ac_cpu.load_state_dict({k: v.detach().cpu() for k, v in ac.state_dict().items()})
    ac_cpu.eval()
    summaries, entries, rows = [], [], []
    metric_keys = ["best_z_max", "best_z_com", "best_z_min", "completed_air_time", "completed_air_com", "best_con_gap"]

    for ki, sp in enumerate(specs):
        oid = int(sp["id"])
        def _pol_k(_t: int, ob_c: np.ndarray, _k: int = ki) -> np.ndarray:
            with torch.no_grad():
                return ac_cpu.act_single_cpu(_k, torch.from_numpy(ob_c)).numpy()

        res = rollout_jump_fp64_cpu(
            env, basis, phys_gids, u_front, l_left, n0_up, z_floor, L, v0, tau0,
            q_seed, v_seed, a_seed, ep_steps, _pol_k, obj_id=oid,
        )
        val = float(res[metric_keys[oid]])
        pk_tick = int(res["peak_ticks"][oid])
        rec = {
            "mode_id": ki,
            "name": sp["name"],
            "description": sp["desc"],
            "primary_value": round(val, 4),
            "primary_unit": sp["unit"],
            "max_z_max_m": round(res["best_z_max"], 4),
            "gain_z_max_m": round(res["gain_z_max"], 4),
            "max_z_com_m": round(res["best_z_com"], 4),
            "gain_z_com_m": round(res["gain_z_com"], 4),
            "max_z_min_m": round(res["best_z_min"], 4),
            "longest_air_time_s": round(res["completed_air_time"], 4),
            "farthest_air_com_m": round(res["completed_air_com"], 4),
            "farthest_contact_gap_m": round(res["best_con_gap"], 4),
            "peak_time_s": round(pk_tick * dt, 2),
        }
        summaries.append(rec)
        ttl = f"[{ki:02d} {sp['name']}] peak={val:.3f} {sp['unit']} (at t={pk_tick*dt:.2f}s)"
        sub = (
            f"z_max={res['best_z_max']:.2f}m | z_CoM={res['best_z_com']:.2f}m | z_min={res['best_z_min']:.2f}m | "
            f"t_air={res['completed_air_time']:.3f}s | d_CoM={res['completed_air_com']:.2f}m | gap={res['best_con_gap']:.2f}m"
        )
        entries.append({
            "id": ki,
            "qpos": res["q_seq"],
            "pt": res["c_seq"],
            "tgt": res["c_seq"],
            "category": sp["name"],
            "title": ttl,
            "subtitle": sub,
            "steps": ep_steps,
        })
        rows.append(render_jump_filmstrip_row(env.model, res, pk_tick, u_front, dt, L, ttl, sub, rend))

    rend.close()
    env.close()
    film = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (15, 23, 42))
    yy = 0
    for r in rows:
        film.paste(r, (0, yy))
        yy += r.height
    return summaries, entries, film


# ---------------------------------------------------------------------------
# 4. Main Pure-PPO `K = 6` Parallel Jump Trainer (Stop & Resume + `60 FPS`)
# ---------------------------------------------------------------------------

def main() -> None:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    ap = argparse.ArgumentParser(description="Minimal 100% Body-Blind Pure-Physics 6-Objective Jump Discovery")
    ap.add_argument("--robot", type=str, default="humanoid_neck", help="Built-in robot name or path to any MuJoCo .xml")
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--envs-per-mode", type=int, default=1344, help="Parallel GPU worlds per jump objective (6 x 1344 = 8064)")
    ap.add_argument("--episode-steps", type=int, default=200, help="8.0s finite jump episode (unlimited flat-ground prep)")
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--objectives", type=str, default="0,1,2,3,4,5", help="Comma-separated jump objective IDs 0..5 (e.g. '2' for 03_highest_lowest_point)")
    ap.add_argument("--L-m", type=float, default=None, help="Optional common-sense expanded body span L (m)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_wall0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    obj_ids = [int(x.strip()) for x in str(args.objectives).split(",") if x.strip()]
    active_specs = [JUMP_SPECS[i] for i in obj_ids]
    K = len(active_specs)
    M_hw = int(args.envs_per_mode)
    N_hw = K * M_hw
    T_ep = int(args.episode_steps)
    T_roll = int(args.rollout_steps)
    MBS = 1024

    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{Path(args.robot).stem}/minimal_physics_jumps_6")
    save_dir.mkdir(parents=True, exist_ok=True)

    cpu_ref = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    cpu_ref.reset(seed=0)
    q_home = cpu_ref.data.qpos.astype(np.float32).copy()
    basis = derive_bolted_local_inertia_basis(cpu_ref.model)
    dt = float(cpu_ref.model.opt.timestep * 10)

    probe_gpu = UniversalMjWarpEnv(robot=args.robot, num_envs=16, frame_skip=10, action_smoothing=0.55, device=str(device))
    morph = introspect_morphology(probe_gpu)
    L = float(args.L_m) if args.L_m is not None else float(morph["L_span"])
    obs_dim = int(probe_gpu.obs_dim + 15)
    act_dim = int(probe_gpu.act_dim)
    del probe_gpu

    g_mag = max(float(np.linalg.norm(cpu_ref.model.opt.gravity)), 1e-3)
    g_eff = g_mag if g_mag > 0.1 else 9.81
    v0 = math.sqrt(g_eff * L)
    tau0 = math.sqrt(L / g_eff)

    robot_bids = set(int(b) for b in basis.body_ids)
    phys_gids = [
        g for g in range(cpu_ref.model.ngeom)
        if int(cpu_ref.model.geom_bodyid[g]) in robot_bids and (int(cpu_ref.model.geom_contype[g]) != 0 or int(cpu_ref.model.geom_conaffinity[g]) != 0)
    ] or [g for g in range(cpu_ref.model.ngeom) if int(cpu_ref.model.geom_bodyid[g]) in robot_bids]

    u_front, l_left, n0_up = infer_world_frame(cpu_ref.model)
    z_floor = infer_floor_offset_cpu(cpu_ref.model, robot_bids, n0_up)
    q_seed, v_seed, a_seed, z_init = build_neutral_standing_seed(cpu_ref, robot_bids, phys_gids, n0_up, z_floor)

    # Mandatory Checklist B `< 1e-4` GPU vs. `fp64` CPU `250 Hz` substep parity audit!
    par_err = verify_gpu_cpu_jump_parity(
        args.robot, basis, phys_gids, u_front, l_left, n0_up, z_floor, L, v0, tau0, q_seed, v_seed, a_seed, z_init, device
    )
    assert par_err < 1e-4, f"GPU/CPU jump substep parity check failed: {par_err:.6f}"

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N_hw, frame_skip=10, action_smoothing=0.55,
        motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    tracker = SubstepJumpTrackerGPU(gpu_env, basis, phys_gids, u_front, l_left, n0_up, z_floor, tau0, z_init)

    ac = MultiModeActorCritic(K, obs_dim, act_dim, hidden=384).to(device)
    ac.log_std.data.fill_(-0.85)
    opt = torch.optim.AdamW(ac.parameters(), lr=float(args.lr), eps=1e-5)

    start_upd = 1
    res_p = save_dir / "checkpoint_resume.pt"
    if args.resume and res_p.is_file():
        rck = torch.load(res_p, map_location="cpu", weights_only=False)
        ac.load_state_dict(rck["model"])
        if rck.get("opt") is not None:
            opt.load_state_dict(rck["opt"])
        start_upd = int(rck.get("update", 0)) + 1
        log(f"[RESUME] Continuing 6 jump specialists from Update {start_upd}/{args.updates}")

    b_ids_g = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_g = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_g = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    xipos_g = wp.to_torch(gpu_env.mjw_data.xipos)
    n0_t = torch.as_tensor(n0_up, dtype=torch.float32, device=device).view(1, 3)
    uf_t = torch.as_tensor(u_front, dtype=torch.float32, device=device).view(1, 3)
    k_env = torch.tensor(obj_ids, dtype=torch.long, device=device).repeat_interleave(M_hw)
    ids_all = torch.arange(N_hw, dtype=torch.long, device=device)

    q_seed_g = torch.as_tensor(q_seed, dtype=torch.float32, device=device).unsqueeze(0)
    v_seed_g = torch.as_tensor(v_seed, dtype=torch.float32, device=device).unsqueeze(0)
    a_seed_g = torch.as_tensor(a_seed, dtype=torch.float32, device=device).unsqueeze(0)

    def _com_gpu() -> torch.Tensor:
        return (torch.nan_to_num(xipos_g[:, b_ids_g, :], nan=0.0) * b_mass_g).sum(dim=1)

    def _spawn(w_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_w = int(w_ids.numel())
        gpu_env.branch_from_snapshots(
            w_ids,
            q_seed_g.expand(n_w, -1),
            v_seed_g.expand(n_w, -1),
            a_seed_g.expand(n_w, -1),
            q_jitter=0.012,
            v_jitter=0.020,
        )
        tracker.reset_worlds(w_ids)
        return _com_gpu()[w_ids], basis.body_rot_world_gpu(gpu_env, R_b2c_g)[w_ids]

    def _save_eval(upd_i: int) -> None:
        t_ev = time.perf_counter()
        sums, ents, film = evaluate_jumps_fp64_cpu(
            ac, args.robot, basis, phys_gids, u_front, l_left, n0_up, z_floor,
            L, v0, tau0, q_seed, v_seed, a_seed, T_ep, active_specs=active_specs,
        )
        film.save(save_dir / "visual_jumps_filmstrip.png")
        film.save(save_dir / f"visual_upd{upd_i:03d}.png")
        save_playable_npz(save_dir / "free_floor_showcase.npz", args.robot, ents)

        modes_meta = [
            {
                "name": sp["name"],
                "description": sp["desc"],
                "unit": sp["unit"],
                "u_front": u_front.astype(np.float32),
                "l_left": l_left.astype(np.float32),
                "n0_up": n0_up.astype(np.float32),
                "z_floor": float(z_floor),
                "ep_steps": T_ep,
            }
            for sp in active_specs
        ]
        pools_meta = [[(q_seed.copy(), v_seed.copy(), a_seed.copy())] for _ in active_specs]
        payload = {
            "solver": "minimal_physics_jumps_v1",
            "robot": args.robot,
            "update": upd_i,
            "L_span": L,
            "v0": v0,
            "tau0": tau0,
            "z_floor": z_floor,
            "ep_steps": T_ep,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden": 384,
            "q_home": q_home,
            "modes": modes_meta,
            "state_pools": pools_meta,
            "model": {k: v.detach().cpu() for k, v in ac.state_dict().items()},
            "summaries": sums,
        }
        tl = save_dir / "latest.tmp.pt"
        torch.save(payload, tl)
        os.replace(tl, save_dir / "latest.pt")

        pr = dict(payload)
        pr["opt"] = opt.state_dict()
        tr = save_dir / "checkpoint_resume.tmp.pt"
        torch.save(pr, tr)
        os.replace(tr, res_p)

        rep = {
            "solver": "minimal_physics_jumps_v1",
            "robot": args.robot,
            "update": upd_i,
            "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
            "L_span_m": round(L, 4),
            "v0_mps": round(v0, 4),
            "tau0_s": round(tau0, 4),
            "episode_s": round(T_ep * dt, 2),
            "init_z_max_m": round(z_init[0], 4),
            "init_z_com_m": round(z_init[1], 4),
            "init_z_min_m": round(z_init[2], 4),
            "summaries": sums,
        }
        (save_dir / "JUMPS_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        s_txt = " | ".join(f"{s['name']}={s['primary_value']:.3f}{s['primary_unit']}" for s in sums)
        log(f"=== [FP64 JUMP EVAL Upd {upd_i:03d} | {time.perf_counter()-t_ev:.1f}s] {s_txt} ===")

    prev_c, Rb_prev = _spawn(ids_all)
    vcom = torch.zeros_like(prev_c)
    wb = torch.zeros_like(prev_c)
    # Stagger initial episode timers across `[0, T_ep)` so resets distribute evenly across PPO rollouts
    timer = (torch.arange(N_hw, dtype=torch.long, device=device) * 37) % T_ep
    prev_score = tracker.compute_dimensionless_scores(k_env, L, tau0)

    if start_upd == 1:
        with torch.no_grad():
            tr0 = (float(T_ep) - timer.float()) / float(T_ep)
            ob0, _ = build_jump_obs_gpu(gpu_env, basis, R_b2c_g, n0_t, uf_t, prev_c, vcom, wb, tr0, prev_score, z_floor, L, v0)
            ac.update_obs_stats(ob0.view(K, M_hw, obs_dim))
        _save_eval(0)

    # Near-undiscounted finite-horizon PPO (`gamma = 0.999` so a `4s` sprint run-up is NOT taxed `0.45x`!)
    gamma, gae_lam, clip_eps = 0.999, 0.97, 0.20
    tot_k = T_roll * M_hw
    log(
        f"[Minimal Physics Jumps] K={K} objectives x M={M_hw} worlds = {N_hw} GPU worlds | "
        f"T_ep={T_ep} ({T_ep*dt:.1f}s), gamma={gamma}, z_init=({z_init[0]:.3f}, {z_init[1]:.3f}, {z_init[2]:.3f})m"
    )

    for upd in range(start_upd, int(args.updates) + 1):
        if _STOP_REQUESTED:
            break
        t_u0 = time.perf_counter()

        b_obs = torch.zeros((T_roll, K, M_hw, obs_dim), dtype=torch.float32, device=device)
        b_araw = torch.zeros((T_roll, K, M_hw, act_dim), dtype=torch.float32, device=device)
        b_logp = torch.zeros((T_roll, K, M_hw), dtype=torch.float32, device=device)
        b_rew = torch.zeros((T_roll, K, M_hw), dtype=torch.float32, device=device)
        b_done = torch.zeros((T_roll, K, M_hw), dtype=torch.float32, device=device)
        b_val = torch.zeros((T_roll, K, M_hw), dtype=torch.float32, device=device)

        with torch.no_grad():
            for t in range(T_roll):
                c_now = _com_gpu()
                tr_n = (float(T_ep) - timer.float()) / float(T_ep)
                ob_f, Rb_now = build_jump_obs_gpu(
                    gpu_env, basis, R_b2c_g, n0_t, uf_t, c_now, vcom, wb, tr_n, prev_score, z_floor, L, v0
                )
                ob_k = ob_f.view(K, M_hw, obs_dim)
                if t % 8 == 0:
                    ac.update_obs_stats(ob_k)

                act_t, act_r, lp, _, val = ac.get_action_and_value(ob_k)
                b_obs[t], b_araw[t], b_logp[t], b_val[t] = ob_k, act_r, lp, val

                prev_c = c_now.clone()
                Rb_prev = Rb_now.clone()
                bad = tracker.step(act_t.reshape(N_hw, act_dim))

                c_nxt = _com_gpu()
                vcom = (c_nxt - prev_c) / dt
                Rb_nxt = basis.body_rot_world_gpu(gpu_env, R_b2c_g)
                wb = compute_omega_body_tau0_gpu(Rb_prev, Rb_nxt, dt, tau0)

                cur_score = tracker.compute_dimensionless_scores(k_env, L, tau0)
                # Pure telescoping single-best-jump improvement `r_t = M_t - M_{t-1} >= 0` (`0` on NaN explosion)
                rew = torch.where(bad, torch.zeros_like(cur_score), torch.clamp(cur_score - prev_score, min=0.0))
                prev_score = cur_score

                timer = timer + 1
                done = bad | (timer >= T_ep)
                b_rew[t] = rew.view(K, M_hw)
                b_done[t] = done.float().view(K, M_hw)

                if bool(done.any()):
                    di = torch.where(done)[0]
                    cs, Rbs = _spawn(di)
                    prev_c[di], Rb_prev[di] = cs, Rbs
                    vcom[di], wb[di] = 0.0, 0.0
                    timer[di] = 0
                    prev_score[di] = tracker.compute_dimensionless_scores(k_env, L, tau0)[di]

            c_end = _com_gpu()
            tr_end = (float(T_ep) - timer.float()) / float(T_ep)
            ob_end, _ = build_jump_obs_gpu(
                gpu_env, basis, R_b2c_g, n0_t, uf_t, c_end, vcom, wb, tr_end, prev_score, z_floor, L, v0
            )
            nval = ac.get_value(ob_end.view(K, M_hw, obs_dim))

            adv = torch.zeros_like(b_rew)
            gae = torch.zeros((K, M_hw), dtype=torch.float32, device=device)
            for t in reversed(range(T_roll)):
                nt = 1.0 - b_done[t]
                nv = nval if t == T_roll - 1 else b_val[t + 1]
                gae = (b_rew[t] + gamma * nv * nt - b_val[t]) + gamma * gae_lam * nt * gae
                adv[t] = gae
            ret = adv + b_val

        f_obs = b_obs.permute(1, 0, 2, 3).reshape(K, tot_k, obs_dim)
        f_araw = b_araw.permute(1, 0, 2, 3).reshape(K, tot_k, act_dim)
        f_logp = b_logp.permute(1, 0, 2).reshape(K, tot_k)
        f_adv = adv.permute(1, 0, 2).reshape(K, tot_k)
        f_ret = ret.permute(1, 0, 2).reshape(K, tot_k)
        f_val = b_val.permute(1, 0, 2).reshape(K, tot_k)

        f_adv = (f_adv - f_adv.mean(dim=1, keepdim=True)) / (f_adv.std(dim=1, keepdim=True) + 1e-5)
        v_scale = 1.0 / (f_ret.var(dim=1, keepdim=True) + 1.0)
        pg_coef = 0.0 if (upd <= 3 and start_upd == 1) else 1.0

        ac.train()
        for _ in range(4):
            perm = torch.argsort(torch.rand((K, tot_k), device=device), dim=1)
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
                loss = pg_coef * (pg - 0.0020 * ent.mean()) + 0.5 * vl

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.85)
                opt.step()

        if upd % 10 == 0 or upd == 1:
            sps = int((K * tot_k) / max(time.perf_counter() - t_u0, 1e-4))
            with torch.no_grad():
                zm_k = tracker.best_z_max.max().item()
                zc_k = tracker.best_z_com.max().item()
                zl_k = tracker.best_z_min.max().item()
                at_k = tracker.best_air_time.max().item()
                ac_k = tracker.best_air_com.max().item()
                cg_k = tracker.best_con_gap.max().item()
            log(
                f"[Jumps Upd {upd:03d}/{args.updates} | {sps:,} sps] GPU batch max: "
                f"z_max={zm_k:.2f}m | z_CoM={zc_k:.2f}m | z_min={zl_k:.3f}m | "
                f"t_air={at_k:.3f}s | d_CoM={ac_k:.2f}m | gap={cg_k:.2f}m"
            )

        if upd % int(args.eval_every) == 0 or upd == int(args.updates) or _STOP_REQUESTED:
            _save_eval(upd)

    cpu_ref.close()


if __name__ == "__main__":
    main()
