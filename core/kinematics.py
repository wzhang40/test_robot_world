"""Self-Contained Scale-Invariant Morphology, Physical Scaling & Spline Utilities (`core/kinematics.py`).

Decouples active `core/` and `play/` modules from legacy experiment files in `archive/legacy_experiments/`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mujoco
import numpy as np
import torch

from core.universal_gpu_env import UniversalMjWarpEnv


@dataclass
class BodyPhysicalScale:
    robot: str
    mass_kg: float
    gravity: float
    weight_n: float
    L_span: float
    z_floor: float
    tau_0: float          # sqrt(L / g) natural pendulum timescale
    v_0: float            # L / tau_0 natural Froude velocity scale
    dt: float             # control tick duration (timestep * frame_skip)
    H_mpc: int            # derived MPC horizon in ticks (~3.3 * tau_0 / dt)
    K_knots: int          # spline knot count
    pos_tol: float        # 0.042 * L_span
    v_calm: float         # 0.10 * v_0
    hold_ticks: int       # ~3.0 * tau_0 / dt
    tau_fat: float        # 6.0 * tau_0
    act_dim: int
    nq: int
    nv: int
    n_links: int
    n_geoms: int
    n_touch: int
    has_freejoint: bool
    voronoi_rad: float = 0.75
    r_funnel: float = 0.64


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
    R = max(1e-4, rbound)
    return (4.0 / 3.0) * math.pi * (R ** 3), 4.0 * math.pi * (R ** 2)


def introspect_morphology(env: UniversalMjWarpEnv) -> dict[str, Any]:
    """Introspect all rigid links & physical collision geoms on any body across any length scale."""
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
    geom_base_prior = 0.50 * (vols_np / max(vols_np.sum(), 1e-12)) + 0.50 * (areas_np / max(areas_np.sum(), 1e-12))
    geom_base_prior = (geom_base_prior / max(geom_base_prior.sum(), 1e-12)).astype(np.float32)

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
    home_span = float(np.max(np.linalg.norm(g_world0[:, None, :] - g_world0[None, :, :], axis=-1))) if G > 1 else 0.0
    # Scale-invariant span (no 0.34m clamp so Ant L=1cm to Elephant L=4m scales linearly!)
    L_span = float(max(1e-5, home_span + 0.8 * max(geom_rbounds, default=0.0)))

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
            if max(gx, gy) > 0.4 * L_span:
                arena_bound = min(arena_bound, max(gx, gy) - 0.2 * L_span)

    extremity_link_idx = int(np.argmax(max_pair[0])) if K > 0 else 0
    top_link_idx = robot_bids.index(env._top_body_id) if env._top_body_id in robot_bids else 0
    top_geoms = [gi for gi, li in enumerate(geom_link_idx) if li == top_link_idx]
    ext_geoms = [gi for gi, li in enumerate(geom_link_idx) if li == extremity_link_idx]
    top_geom_idx = top_geoms[0] if top_geoms else 0
    ext_geom_idx = ext_geoms[-1] if ext_geoms else max(0, G - 1)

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


def measure_body_scale(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    robot: str,
    dt: float,
    h_override: int | None = None,
) -> BodyPhysicalScale:
    m = gpu_env.model
    r_bids = morph["robot_bids_list"]
    mass_kg = max(float(np.sum(m.body_mass[r_bids])), 1e-6)
    g_mag = float(np.linalg.norm(m.opt.gravity))
    L_span = float(morph["L_span"])
    z_floor = float(morph["z_floor"])
    if g_mag > 1e-3:
        tau_0 = math.sqrt(L_span / g_mag)
    else:
        sum_tau = max(float(gpu_env._max_forces.sum().item()), 1e-4)
        tau_0 = math.sqrt((mass_kg * (0.25 * L_span) ** 2) / sum_tau)
        g_mag = L_span / max(tau_0 * tau_0, 1e-8)
    v_0 = L_span / max(tau_0, 1e-6)
    h_mpc = int(h_override) if h_override is not None else int(np.clip(round(3.3 * tau_0 / dt), 20, 36))
    hold_ticks = max(25, int(round(3.0 * tau_0 / dt)))
    return BodyPhysicalScale(
        robot=robot,
        mass_kg=mass_kg,
        gravity=g_mag,
        weight_n=mass_kg * g_mag,
        L_span=L_span,
        z_floor=z_floor,
        tau_0=tau_0,
        v_0=v_0,
        dt=dt,
        H_mpc=h_mpc,
        K_knots=7,
        pos_tol=0.042 * L_span,
        v_calm=0.10 * v_0,
        hold_ticks=hold_ticks,
        tau_fat=6.0 * tau_0,
        act_dim=int(gpu_env.act_dim),
        nq=int(gpu_env.nq),
        nv=int(gpu_env.nv),
        n_links=int(morph["K"]),
        n_geoms=int(morph["G"]),
        n_touch=int(len(gpu_env._touch_idx)),
        has_freejoint=bool(gpu_env._has_freejoint),
    )


def make_spline_basis(horizon: int, num_knots: int, device: torch.device) -> torch.Tensor:
    """Linear-interpolation spline basis matrix `B` of shape `(H, K)`."""
    t = torch.linspace(0.0, float(num_knots - 1), horizon, device=device)
    B = torch.zeros((horizon, num_knots), dtype=torch.float32, device=device)
    for h in range(horizon):
        ti = float(t[h].item())
        lo = min(int(ti), num_knots - 2)
        alpha = ti - float(lo)
        B[h, lo] = 1.0 - alpha
        B[h, lo + 1] = alpha
    return B


def shift_spline_knots_batch(
    U_mean: torch.Tensor, shift_ticks: int, horizon: int, num_knots: int, B: torch.Tensor
) -> torch.Tensor:
    actions = torch.einsum("hk,mka->mha", B, U_mean)
    knot_t = torch.linspace(0.0, float(horizon - 1), num_knots, device=U_mean.device)
    idx = torch.clamp((knot_t + float(shift_ticks)).round().long(), max=horizon - 1)
    return actions[:, idx, :].clone()


def quat_rotate_gpu(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    w = quat[..., 0:1]
    xyz = quat[..., 1:4]
    t = 2.0 * torch.linalg.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.linalg.cross(xyz, t, dim=-1)


def all_geom_centers_world_gpu(
    body_xpos: torch.Tensor,
    body_xquat: torch.Tensor,
    geom_link_idx: torch.Tensor,
    geom_pos_local: torch.Tensor,
) -> torch.Tensor:
    N = body_xpos.shape[0]
    G = geom_link_idx.shape[0]
    bx = body_xpos[:, geom_link_idx]
    bq = body_xquat[:, geom_link_idx]
    rl = geom_pos_local.unsqueeze(0).expand(N, G, 3)
    return bx + quat_rotate_gpu(bq, rl)


def all_geom_centers_world_cpu(
    data: mujoco.MjData,
    robot_bids_list: list[int],
    geom_link_idx_np: np.ndarray,
    geom_pos_np: np.ndarray,
) -> np.ndarray:
    G = len(geom_link_idx_np)
    out = np.zeros((G, 3), dtype=np.float64)
    for g in range(G):
        bid = robot_bids_list[int(geom_link_idx_np[g])]
        R = data.xmat[bid].reshape(3, 3)
        out[g] = data.xpos[bid] + R @ geom_pos_np[g]
    return out


def sanity_bad_mask_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    nan_flag: torch.Tensor,
) -> torch.Tensor:
    r_bids = morph["robot_bids"]
    fin_ok = (
        torch.isfinite(gpu_env.qpos).all(dim=-1)
        & torch.isfinite(gpu_env.qvel).all(dim=-1)
        & torch.isfinite(gpu_env.xpos[:, r_bids]).all(dim=-1).all(dim=-1)
    )
    min_bz = gpu_env.xpos[:, r_bids, 2].min(dim=-1).values
    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        r_spd = torch.linalg.norm(gpu_env.qvel[:, r0 : r0 + 3], dim=-1)
    else:
        r_spd = torch.zeros(gpu_env.num_envs, device=gpu_env.device)
    return nan_flag | (~fin_ok) | (min_bz < (scale.z_floor - 0.015 * scale.L_span)) | (r_spd > (10.0 * scale.v_0))


def resolve_5_body_parts(morph: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    """Legacy helper for 5-extremity benchmarks; falls back gracefully on arbitrary bodies."""
    gnames: list[str] = morph["geom_names"]
    pref = ("head", "l_hand", "r_hand", "l_foot", "r_foot")
    found_names = [nm for nm in pref if nm in gnames]
    if len(found_names) == 5:
        return found_names, np.array([gnames.index(nm) for nm in found_names], dtype=np.int64)
    idxs = np.linspace(0, max(0, len(gnames) - 1), min(5, len(gnames))).round().astype(np.int64)
    return [gnames[i] for i in idxs], idxs


def _add_3d_target_markers(
    scn: mujoco.MjvScene,
    body_pt_pos: np.ndarray,
    target_pos: np.ndarray,
    rgba_sphere: tuple[float, float, float, float] = (0.15, 0.95, 0.55, 0.75),
    radius: float = 0.060,
    boredom_temp: float = 0.0,
) -> None:
    if scn.ngeom + 4 > scn.maxgeom:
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
            g_con, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008,
            body_pt_pos.astype(np.float64), target_pos.astype(np.float64),
        )
        scn.ngeom += 1
