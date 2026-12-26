"""Pure Non-ML / Non-DL / Non-RL Body-World Capability Atlas Core Library.

Provides:
  - BodyPhysicalScale: first-principles dimensional scaling from body mass, gravity, span, dt.
  - PARAMETER_REGISTRY: complete audit trail of every first-principles formula & magic number.
  - Heading- & translation-invariant posture descriptor `psi` (GPU & CPU exact mirrors).
  - Pain, fatigue, and noise/gust disturbance models across noise hierarchy levels `sigma`.
  - BatchedDialMPC: zero-body-prior GPU spline shooting solver with pluggable objectives.
  - Pure classical graph, spectral, and information-theoretic algorithms:
      * Tarjan SCC
      * Viability kernel pruning
      * Multi-metric Floyd-Warshall APSP (time, fatigue/energy, pain)
      * Exact Blahut-Arimoto Shannon empowerment (in bits) under stochastic noise
      * Normalized-Laplacian spectral recursive abstraction (Micro -> Basin -> Macro)
      * Noise-filtration robustness hierarchy
      * Gait & virtuoso trick cycle extraction
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from fixed_cube_her_ppo import all_geom_centers_world_cpu, all_geom_centers_world_gpu
from spatial_keypoint_ppo import compute_horizontal_heading_cpu, compute_horizontal_heading_gpu
from universal_gpu_env import UniversalMjWarpEnv


# ======================================================================
# 1. First-Principles Physical Scale & Complete Parameter Registry
# ======================================================================

NOISE_LEVELS_DEFAULT: tuple[float, ...] = (0.00, 0.05, 0.15, 0.30, 0.55)


@dataclass
class BodyPhysicalScale:
    robot: str
    mass_kg: float
    gravity: float
    weight_n: float
    L_span: float
    z_floor: float
    tau_0: float          # sqrt(L / g) natural pendulum timescale
    v_0: float            # sqrt(g * L) ballistic velocity scale
    dt: float             # control tick duration (timestep * frame_skip)
    H_mpc: int            # derived MPC horizon in ticks (~3.3 * tau_0 / dt)
    K_knots: int          # spline knot count
    pos_tol: float        # 0.042 * L_span (~5 cm on humanoid_neck)
    v_calm: float         # 0.10 * v_0 (~0.34 m/s on humanoid_neck)
    hold_ticks: int       # ~3.0 * tau_0 / dt (~1.0 s on humanoid_neck)
    tau_fat: float        # fatigue exponential time constant (6.0 * tau_0)
    act_dim: int
    nq: int
    nv: int
    n_links: int
    n_geoms: int
    n_touch: int
    has_freejoint: bool
    voronoi_rad: float = 0.75
    r_funnel: float = 0.64


def measure_body_scale(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    robot: str,
    dt: float,
    h_override: int | None = None,
) -> BodyPhysicalScale:
    m = gpu_env.model
    r_bids = morph["robot_bids_list"]
    mass_kg = float(np.sum(m.body_mass[r_bids]))
    g_mag = float(np.linalg.norm(m.opt.gravity))
    if g_mag < 1e-3:
        g_mag = 9.81
    L_span = float(morph["L_span"])
    z_floor = float(morph["z_floor"])
    tau_0 = math.sqrt(L_span / g_mag)
    v_0 = math.sqrt(g_mag * L_span)
    h_mpc = int(h_override) if h_override is not None else int(np.clip(round(3.3 * tau_0 / dt), 24, 36))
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


def build_parameter_registry(scale: BodyPhysicalScale) -> list[dict[str, Any]]:
    """Explicit registry documenting EVERY first-principles formula and magic number."""
    return [
        {
            "symbol": "tau_0",
            "value": round(scale.tau_0, 4),
            "unit": "s",
            "category": "first_principles",
            "formula": "sqrt(L_span / g)",
            "meaning": "Natural inverted-pendulum / gravitational fall timescale",
            "cleanup_note": "Exact dimensional analysis; zero magic constants.",
        },
        {
            "symbol": "v_0",
            "value": round(scale.v_0, 4),
            "unit": "m/s",
            "category": "first_principles",
            "formula": "sqrt(g * L_span)",
            "meaning": "Natural ballistic velocity scale",
            "cleanup_note": "Exact dimensional analysis; zero magic constants.",
        },
        {
            "symbol": "W_0",
            "value": round(scale.weight_n, 3),
            "unit": "N",
            "category": "first_principles",
            "formula": "M_body * g",
            "meaning": "Body weight normalizing contact forces & pain",
            "cleanup_note": "Exact physics from MuJoCo model masses.",
        },
        {
            "symbol": "H_mpc",
            "value": scale.H_mpc,
            "unit": "ticks",
            "category": "semi_principled",
            "formula": "clip(round(3.3 * tau_0 / dt), 24, 36)",
            "meaning": "Dial-MPC planning horizon (~1.1-1.4s)",
            "cleanup_note": "3.3*tau_0 covers fall+recovery cycle; bounds [24,36] are compute caps.",
        },
        {
            "symbol": "K_knots",
            "value": scale.K_knots,
            "unit": "knots",
            "category": "heuristic_magic_number",
            "formula": "7",
            "meaning": "Linear spline control knots over horizon H_mpc (~0.18-0.22s spacing)",
            "cleanup_note": "Later derive from actuator bandwidth / Nyquist frequency.",
        },
        {
            "symbol": "pos_tol",
            "value": round(scale.pos_tol, 4),
            "unit": "m",
            "category": "semi_principled",
            "formula": "0.042 * L_span",
            "meaning": "Spatial target hold tolerance (~5cm on humanoid_neck)",
            "cleanup_note": "Constant 0.042 chosen to match earlier 5cm humanoid benchmark.",
        },
        {
            "symbol": "v_calm",
            "value": round(scale.v_calm, 4),
            "unit": "m/s",
            "category": "semi_principled",
            "formula": "0.10 * v_0",
            "meaning": "Calm hold velocity threshold (~0.34 m/s on humanoid_neck)",
            "cleanup_note": "Dimensionless fraction 0.10 of ballistic speed.",
        },
        {
            "symbol": "hold_ticks",
            "value": scale.hold_ticks,
            "unit": "ticks",
            "category": "semi_principled",
            "formula": "max(25, round(3.0 * tau_0 / dt))",
            "meaning": "Continuous settle/hold duration (~1.0s on humanoid_neck)",
            "cleanup_note": "Requires balancing for 3 pendulum fall times.",
        },
        {
            "symbol": "tau_fat",
            "value": round(scale.tau_fat, 4),
            "unit": "s",
            "category": "heuristic_magic_number",
            "formula": "6.0 * tau_0",
            "meaning": "Fatigue leaky-integrator time constant",
            "cleanup_note": "Replace with thermal/muscle-model constant if hardware model available.",
        },
        {
            "symbol": "psi_vel_weight",
            "value": 0.30,
            "unit": "dimless",
            "category": "heuristic_magic_number",
            "formula": "0.30",
            "meaning": "Velocity weight relative to normalized positions/angles in descriptor psi",
            "cleanup_note": "Prioritizes static posture identity over transient speed; sensitivity sweep TBD.",
        },
        {
            "symbol": "psi_contact_weight",
            "value": 0.35,
            "unit": "dimless",
            "category": "heuristic_magic_number",
            "formula": "0.35",
            "meaning": "Binary contact-mode weight in descriptor psi",
            "cleanup_note": "Separates contact topologies (e.g. supine vs tripod vs bipedal).",
        },
        {
            "symbol": "contact_thresh_ratio",
            "value": 0.05,
            "unit": "F / W_0",
            "category": "heuristic_magic_number",
            "formula": "touch > 0.05 * W_0",
            "meaning": "Binary load threshold defining active physical contact",
            "cleanup_note": "Rejects grazing noise; replace with sensor noise floor when noisy.",
        },
        {
            "symbol": "voronoi_rad",
            "value": round(scale.voronoi_rad, 4),
            "unit": "psi_dist",
            "category": "auto_calibrated",
            "formula": "0.38 * median_pairwise_psi_dist(random_probe)",
            "meaning": "Minimum invariant posture separation for admitting a new hub",
            "cleanup_note": "Fraction 0.38 controls atlas resolution (45-65 hubs); scale-free across bodies.",
        },
        {
            "symbol": "r_funnel",
            "value": round(scale.r_funnel, 4),
            "unit": "psi_dist",
            "category": "auto_calibrated",
            "formula": "0.85 * voronoi_rad",
            "meaning": "Capture basin radius for hub-to-hub transition success",
            "cleanup_note": "Slightly tighter than voronoi_rad so transitions clearly enter hub basin.",
        },
        {
            "symbol": "mpc_cost_temp",
            "value": 0.25,
            "unit": "z_score",
            "category": "semi_principled",
            "formula": "softmax(-z_scored_cost / 0.25)",
            "meaning": "MPPI softmax temperature after per-beam z-scoring",
            "cleanup_note": "Z-scoring removes task cost scale sensitivity; 0.25 concentrates mass on top ~5% elites.",
        },
        {
            "symbol": "noise_levels",
            "value": list(NOISE_LEVELS_DEFAULT),
            "unit": "sigma",
            "category": "heuristic_magic_number",
            "formula": "[0.00, 0.05, 0.15, 0.30, 0.55]",
            "meaning": "Five-level noise/gust robustness hierarchy sweep",
            "cleanup_note": "Spans deterministic (0) to severe storm/malfunction (0.55).",
        },
        {
            "symbol": "motor_noise_scale",
            "value": 0.45,
            "unit": "act/sigma",
            "category": "heuristic_magic_number",
            "formula": "motor_noise = 0.45 * sigma",
            "meaning": "Action-space tremor amplitude per unit sigma",
            "cleanup_note": "At sigma=0.55, tremor std is ~0.25 of full actuator range.",
        },
        {
            "symbol": "p_gust",
            "value": 0.20,
            "unit": "prob/tick",
            "category": "heuristic_magic_number",
            "formula": "0.20 (when sigma > 0)",
            "meaning": "Per-tick probability of an impulsive external push/ground-shake gust",
            "cleanup_note": "Corresponds to ~5 random impulses per second.",
        },
        {
            "symbol": "gust_lin_scale",
            "value": 0.55,
            "unit": "v_0/sigma",
            "category": "semi_principled",
            "formula": "0.55 * sigma * v_0",
            "meaning": "Linear horizontal gust velocity impulse scale",
            "cleanup_note": "Scaled by ballistic v_0 so identical sigma means comparable relative push.",
        },
        {
            "symbol": "gust_ang_scale",
            "value": 0.85,
            "unit": "(1/tau_0)/sigma",
            "category": "semi_principled",
            "formula": "0.85 * sigma / tau_0",
            "meaning": "Angular gust velocity impulse scale",
            "cleanup_note": "Scaled by 1/tau_0 so identical sigma means comparable relative topple.",
        },
        {
            "symbol": "hub_survive_thresh",
            "value": 0.70,
            "unit": "prob",
            "category": "heuristic_magic_number",
            "formula": "survive_rate >= 0.70",
            "meaning": "Minimum survival fraction across trials for a hub to survive at noise sigma",
            "cleanup_note": "Defines Noise-Robustness Filtration level membership.",
        },
        {
            "symbol": "edge_survive_thresh",
            "value": 0.60,
            "unit": "prob",
            "category": "heuristic_magic_number",
            "formula": "p_succ >= 0.60",
            "meaning": "Minimum reliability for an edge to enter the deterministic viable graph",
            "cleanup_note": "Continuous p_succ is still used in Blahut-Arimoto empowerment.",
        },
        {
            "symbol": "curiosity_mix_4way",
            "value": [0.375, 0.25, 0.1875, 0.1875],
            "unit": "frac",
            "category": "heuristic_magic_number",
            "formula": "37.5% altitude_unpinned / 25% puppet_3d / 18.75% voronoi / 18.75% contact",
            "meaning": "Stage 1 v2 4-way curiosity wave beam allocation",
            "cleanup_note": "Unpinned altitude unlocks vertical equilibria (kneel/headstand/stand) without upright heuristics.",
        },
        {
            "symbol": "fps_potential_weight",
            "value": 3.0,
            "unit": "psi_dist / (z/L)",
            "category": "semi_principled",
            "formula": "feat = [psi_geom, 3.0 * com_z / L_span]",
            "meaning": "Dimensionless gravitational potential weight in Farthest-Point Sampling",
            "cleanup_note": "Balances full-body posture novelty against gravitational potential diversity across hubs.",
        },
        {
            "symbol": "glitch_root_spd_mult",
            "value": 10.0,
            "unit": "v_0",
            "category": "semi_principled",
            "formula": "root_spd > 10.0 * v_0",
            "meaning": "Physical sanity guard rejecting solver explosions/tunneling",
            "cleanup_note": "10*v_0 is ~34 m/s on humanoid_neck; far above real locomotion.",
        },
        {
            "symbol": "glitch_min_z_margin",
            "value": -0.015,
            "unit": "m",
            "category": "heuristic_magic_number",
            "formula": "min_body_z < z_floor - 0.015",
            "meaning": "Floor penetration guard rejecting tunneling exploits",
            "cleanup_note": "Slightly looser than -0.005 to allow normal MuJoCo soft-contact deflection.",
        },
    ]


def save_parameter_registry(scale: BodyPhysicalScale, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = build_parameter_registry(scale)
    payload = {
        "scale": asdict(scale),
        "parameters": reg,
    }
    (out_dir / "parameter_registry.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ======================================================================
# 2. Invariant Posture Descriptor `psi`, Contacts, Pain & Fatigue
# ======================================================================

def _quat_rotate_inv_gpu(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[:, 0:1]
    xyz = q[:, 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


def _quat_rotate_inv_cpu(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = float(q[0])
    xyz = q[1:4]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def compute_invariant_psi_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
) -> torch.Tensor:
    """Translation- & yaw-invariant posture descriptor `(N, D_psi)` on GPU."""
    N = gpu_env.num_envs
    root_bid = gpu_env._root_body_id
    r_bids = morph["robot_bids"]

    root_pos = gpu_env.xpos[:, root_bid]                       # (N, 3)
    root_quat = gpu_env.xquat[:, root_bid]                     # (N, 4)
    grav_w = gpu_env._grav_world.expand(N, 3)
    grav_ego = _quat_rotate_inv_gpu(root_quat, grav_w)         # (N, 3)

    cos_psi, sin_psi = compute_horizontal_heading_gpu(root_quat)
    rel_w = (gpu_env.xpos[:, r_bids] - root_pos.unsqueeze(1)) / scale.L_span  # (N, K, 3)
    rx = rel_w[:, :, 0]
    ry = rel_w[:, :, 1]
    rz = rel_w[:, :, 2]
    c = cos_psi.unsqueeze(1)
    s = sin_psi.unsqueeze(1)
    rel_yaw = torch.stack([c * rx + s * ry, -s * rx + c * ry, rz], dim=-1).reshape(N, -1)

    q_j = gpu_env.qpos[:, gpu_env._j_qpos_adrs]
    lo = gpu_env._jnt_low.unsqueeze(0)
    hi = gpu_env._jnt_high.unsqueeze(0)
    mid = 0.5 * (lo + hi)
    half = torch.clamp(0.5 * (hi - lo), min=0.25)
    lim_m = gpu_env._jnt_limited_mask.unsqueeze(0)
    j_norm = torch.where(lim_m, (q_j - mid) / half, q_j / math.pi)
    j_norm = torch.clamp(j_norm, -1.5, 1.5)

    qd_j = torch.clamp(gpu_env.qvel[:, gpu_env._j_dof_adrs] * scale.tau_0, -4.0, 4.0)
    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        rv_w = gpu_env.qvel[:, r0 : r0 + 3] / scale.v_0
        rv_yaw = torch.stack(
            [cos_psi * rv_w[:, 0] + sin_psi * rv_w[:, 1], -sin_psi * rv_w[:, 0] + cos_psi * rv_w[:, 1], rv_w[:, 2]],
            dim=-1,
        )
        rw_w = gpu_env.qvel[:, r0 + 3 : r0 + 6] * scale.tau_0
        rw_yaw = torch.stack(
            [cos_psi * rw_w[:, 0] + sin_psi * rw_w[:, 1], -sin_psi * rw_w[:, 0] + cos_psi * rw_w[:, 1], rw_w[:, 2]],
            dim=-1,
        )
        vel_feat = 0.30 * torch.clamp(torch.cat([rv_yaw, rw_yaw, qd_j], dim=-1), -4.0, 4.0)
    else:
        vel_feat = 0.30 * qd_j

    if scale.n_touch > 0:
        raw_touch = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
        c_bin = (raw_touch > 0.05 * scale.weight_n).float() * 0.35
    else:
        c_bin = torch.zeros((N, 0), dtype=torch.float32, device=gpu_env.device)

    psi = torch.cat([grav_ego, rel_yaw, j_norm, vel_feat, c_bin], dim=-1)
    return torch.nan_to_num(psi, nan=0.0, posinf=0.0, neginf=0.0)


def compute_invariant_psi_cpu(
    data: mujoco.MjData,
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
) -> np.ndarray:
    """Exact numpy mirror of `compute_invariant_psi_gpu` for a single CPU MjData state."""
    root_bid = gpu_env._root_body_id
    r_bids = morph["robot_bids_list"]

    root_pos = data.xpos[root_bid].astype(np.float64)
    root_quat = data.xquat[root_bid].astype(np.float64)
    grav_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    grav_ego = _quat_rotate_inv_cpu(root_quat, grav_w)

    c, s = compute_horizontal_heading_cpu(root_quat)
    rel_w = (data.xpos[r_bids].astype(np.float64) - root_pos[None, :]) / scale.L_span
    rx, ry, rz = rel_w[:, 0], rel_w[:, 1], rel_w[:, 2]
    rel_yaw = np.stack([c * rx + s * ry, -s * rx + c * ry, rz], axis=-1).reshape(-1)

    j_qadrs = gpu_env._j_qpos_adrs.detach().cpu().numpy()
    j_dadrs = gpu_env._j_dof_adrs.detach().cpu().numpy()
    lo = gpu_env._jnt_low.detach().cpu().numpy()
    hi = gpu_env._jnt_high.detach().cpu().numpy()
    lim_m = gpu_env._jnt_limited_np
    mid = 0.5 * (lo + hi)
    half = np.maximum(0.5 * (hi - lo), 0.25)
    q_j = data.qpos[j_qadrs].astype(np.float64)
    j_norm = np.where(lim_m, (q_j - mid) / half, q_j / math.pi)
    j_norm = np.clip(j_norm, -1.5, 1.5)

    qd_j = np.clip(data.qvel[j_dadrs].astype(np.float64) * scale.tau_0, -4.0, 4.0)
    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        rv_w = data.qvel[r0 : r0 + 3].astype(np.float64) / scale.v_0
        rv_yaw = np.array([c * rv_w[0] + s * rv_w[1], -s * rv_w[0] + c * rv_w[1], rv_w[2]])
        rw_w = data.qvel[r0 + 3 : r0 + 6].astype(np.float64) * scale.tau_0
        rw_yaw = np.array([c * rw_w[0] + s * rw_w[1], -s * rw_w[0] + c * rw_w[1], rw_w[2]])
        vel_feat = 0.30 * np.clip(np.concatenate([rv_yaw, rw_yaw, qd_j]), -4.0, 4.0)
    else:
        vel_feat = 0.30 * qd_j

    if scale.n_touch > 0:
        t_idx = gpu_env._touch_idx.detach().cpu().numpy()
        raw_touch = np.maximum(data.sensordata[t_idx].astype(np.float64), 0.0)
        c_bin = (raw_touch > 0.05 * scale.weight_n).astype(np.float64) * 0.35
    else:
        c_bin = np.zeros((0,), dtype=np.float64)

    psi = np.concatenate([grav_ego, rel_yaw, j_norm, vel_feat, c_bin]).astype(np.float32)
    return np.nan_to_num(psi, nan=0.0, posinf=0.0, neginf=0.0)


def compute_com_pos_gpu(gpu_env: UniversalMjWarpEnv, morph: dict[str, Any]) -> torch.Tensor:
    """World-frame body Center of Mass `(N, 3)` on GPU."""
    r_bids = morph["robot_bids"]
    masses = torch.as_tensor(
        gpu_env.model.body_mass[morph["robot_bids_list"]].astype(np.float32),
        device=gpu_env.device,
    )
    w = masses / torch.clamp(masses.sum(), min=1e-6)
    return (gpu_env.xpos[:, r_bids] * w.view(1, -1, 1)).sum(dim=1)


def compute_com_pos_cpu(data: mujoco.MjData, model: mujoco.MjModel, morph: dict[str, Any]) -> np.ndarray:
    r_bids = morph["robot_bids_list"]
    masses = model.body_mass[r_bids].astype(np.float64)
    w = masses / max(float(masses.sum()), 1e-6)
    return (data.xpos[r_bids].astype(np.float64) * w[:, None]).sum(axis=0)


def compute_contact_mask_gpu(gpu_env: UniversalMjWarpEnv, scale: BodyPhysicalScale) -> torch.Tensor:
    if scale.n_touch == 0:
        return torch.zeros((gpu_env.num_envs, 0), dtype=torch.bool, device=gpu_env.device)
    raw = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
    return raw > (0.05 * scale.weight_n)


def compute_contact_mask_cpu(data: mujoco.MjData, gpu_env: UniversalMjWarpEnv, scale: BodyPhysicalScale) -> np.ndarray:
    if scale.n_touch == 0:
        return np.zeros((0,), dtype=bool)
    t_idx = gpu_env._touch_idx.detach().cpu().numpy()
    raw = np.maximum(data.sensordata[t_idx].astype(np.float64), 0.0)
    return raw > (0.05 * scale.weight_n)


def get_touch_sensor_names(gpu_env: UniversalMjWarpEnv) -> list[str]:
    """Return human-readable sensor names purely for logging/observer plots (NEVER fed to control)."""
    m = gpu_env.model
    out: list[str] = []
    t_adr_to_name: dict[int, str] = {}
    for sid in range(m.nsensor):
        if int(m.sensor_type[sid]) == int(mujoco.mjtSensor.mjSENS_TOUCH):
            adr = int(m.sensor_adr[sid])
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, sid) or f"touch_{sid}"
            t_adr_to_name[adr] = nm.replace("_touch", "")
    for idx in gpu_env._touch_idx.detach().cpu().numpy().tolist():
        out.append(t_adr_to_name.get(int(idx), f"t{idx}"))
    return out


def describe_contact_signature(mask_bool: np.ndarray, touch_names: list[str]) -> str:
    active = [touch_names[i] for i, flag in enumerate(mask_bool) if flag]
    if not active:
        return "airborne"
    return "+".join(sorted(active)[:5]) + ("+..." if len(active) > 5 else "")


def apply_gusts_gpu(
    gpu_env: UniversalMjWarpEnv,
    scale: BodyPhysicalScale,
    sigma: float,
    rng_gen: torch.Generator | None = None,
) -> None:
    """Apply random external wind/ground-shake impulses proportional to `sigma`."""
    if sigma <= 0.0:
        return
    N = gpu_env.num_envs
    dev = gpu_env.device
    p_gust = 0.20
    u_hit = torch.rand(N, device=dev, generator=rng_gen) < p_gust
    if not bool(u_hit.any()):
        return
    hit_ids = torch.where(u_hit)[0]
    nh = int(hit_ids.numel())
    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        lin = torch.randn((nh, 3), device=dev, generator=rng_gen)
        lin[:, :2] *= sigma * 0.55 * scale.v_0
        lin[:, 2] *= sigma * 0.35 * 0.55 * scale.v_0
        ang = torch.randn((nh, 3), device=dev, generator=rng_gen) * (sigma * 0.85 / scale.tau_0)
        gpu_env.qvel[hit_ids, r0 : r0 + 3] = gpu_env.qvel[hit_ids, r0 : r0 + 3] + lin
        gpu_env.qvel[hit_ids, r0 + 3 : r0 + 6] = gpu_env.qvel[hit_ids, r0 + 3 : r0 + 6] + ang
    j_d = gpu_env._j_dof_adrs
    j_kick = torch.randn((nh, gpu_env.act_dim), device=dev, generator=rng_gen) * (sigma * 0.25 / scale.tau_0)
    gpu_env.qvel[hit_ids.unsqueeze(1), j_d.unsqueeze(0)] = (
        gpu_env.qvel[hit_ids.unsqueeze(1), j_d.unsqueeze(0)] + j_kick
    )


def apply_gusts_cpu(
    data: mujoco.MjData,
    gpu_env: UniversalMjWarpEnv,
    scale: BodyPhysicalScale,
    sigma: float,
    rng: np.random.Generator,
) -> bool:
    """CPU mirror of `apply_gusts_gpu`; returns True if a gust fired this tick."""
    if sigma <= 0.0:
        return False
    if rng.random() >= 0.20:
        return False
    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        lin = rng.standard_normal(3)
        lin[:2] *= sigma * 0.55 * scale.v_0
        lin[2] *= sigma * 0.35 * 0.55 * scale.v_0
        ang = rng.standard_normal(3) * (sigma * 0.85 / scale.tau_0)
        data.qvel[r0 : r0 + 3] += lin
        data.qvel[r0 + 3 : r0 + 6] += ang
    j_d = gpu_env._j_dof_adrs.detach().cpu().numpy()
    data.qvel[j_d] += rng.standard_normal(len(j_d)) * (sigma * 0.25 / scale.tau_0)
    return True


def update_fatigue_gpu(fatigue: torch.Tensor, smoothed_u: torch.Tensor, dt: float, tau_fat: float) -> torch.Tensor:
    beta = math.exp(-dt / max(tau_fat, 1e-4))
    effort = (smoothed_u * smoothed_u).mean(dim=-1)
    return beta * fatigue + (1.0 - beta) * effort


def update_fatigue_cpu(fatigue: float, smoothed_u: np.ndarray, dt: float, tau_fat: float) -> float:
    beta = math.exp(-dt / max(tau_fat, 1e-4))
    effort = float(np.mean(smoothed_u * smoothed_u))
    return beta * fatigue + (1.0 - beta) * effort


# ======================================================================
# 3. Spline Basis & General Batched GPU Dial-MPC Solver
# ======================================================================

def make_spline_basis(horizon: int, num_knots: int, device: torch.device) -> torch.Tensor:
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


def sanity_bad_mask_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    nan_flag: torch.Tensor,
) -> torch.Tensor:
    """Reject NaNs, floor tunneling, and non-physical solver explosions."""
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
    return nan_flag | (~fin_ok) | (min_bz < (scale.z_floor - 0.015)) | (r_spd > (10.0 * scale.v_0))


def calibrate_voronoi_radius(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    q0: np.ndarray,
    v0: np.ndarray,
    a0: np.ndarray,
) -> tuple[float, float]:
    """Auto-calibrate `voronoi_rad` and `r_funnel` from random spline rollouts (zero body magic!)."""
    N = gpu_env.num_envs
    n_probe = min(N, 256)
    dev = gpu_env.device
    ids = torch.arange(n_probe, dtype=torch.long, device=dev)
    q_r = torch.as_tensor(q0.astype(np.float32), device=dev).unsqueeze(0).expand(n_probe, -1)
    v_r = torch.as_tensor(v0.astype(np.float32), device=dev).unsqueeze(0).expand(n_probe, -1)
    a_r = torch.as_tensor(a0.astype(np.float32), device=dev).unsqueeze(0).expand(n_probe, -1)
    gpu_env.branch_from_snapshots(ids, q_r, v_r, a_r, q_jitter=0.0, v_jitter=0.0)

    H = 35
    K = 5
    B = make_spline_basis(H, K, dev)
    U = torch.clamp(0.85 * torch.randn((n_probe, K, scale.act_dim), device=dev), -1.0, 1.0)
    psis = []
    for h in range(H):
        act_p = torch.einsum("k,nka->na", B[h], U)
        full_act = torch.zeros((N, scale.act_dim), device=dev)
        full_act[:n_probe] = act_p
        gpu_env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
        if h in (14, 24, 34):
            psis.append(compute_invariant_psi_gpu(gpu_env, morph, scale)[:n_probe].detach().clone())
    psi_cat = torch.cat(psis, dim=0)
    # Sample 256 points to compute median pairwise distance
    perm = torch.randperm(psi_cat.shape[0], device=dev)[:256]
    pts = psi_cat[perm]
    dmat = torch.cdist(pts, pts)
    triu = dmat[torch.triu(torch.ones_like(dmat, dtype=torch.bool), diagonal=1)]
    med = float(torch.median(triu).item())
    # Clamp only against degenerate zero/huge cases
    vor_rad = float(np.clip(0.38 * med, 0.35, 3.50))
    r_fun = 0.85 * vor_rad
    scale.voronoi_rad = vor_rad
    scale.r_funnel = r_fun
    return vor_rad, r_fun


@torch.no_grad()
def dial_mpc_plan_batch(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    q_m: torch.Tensor,
    v_m: torch.Tensor,
    a_m: torch.Tensor,
    U_mean: torch.Tensor,
    M: int,
    S: int,
    H: int,
    B: torch.Tensor,
    sigmas: list[float],
    cost_step_fn: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    cost_term_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    noise_sigma_env: float = 0.0,
    temp_z: float = 0.25,
    zero_seed_last_half: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Run batched Dial-MPC shooting across `M` problems x `S` splines on GPU.

    `cost_step_fn(h, pain, fatigue, bad_mask)` returns per-world cost `(N,)` to MINIMIZE.
    `cost_term_fn(bad_mask)` returns optional terminal cost `(N,)`.
    Returns `(new_U_mean, best_costs_m, sim_steps, nan_count)`.
    """
    dev = gpu_env.device
    N = M * S
    K = U_mean.shape[1]
    A = scale.act_dim
    all_ids = torch.arange(N, dtype=torch.long, device=dev)

    q_rep = q_m.repeat_interleave(S, dim=0)
    v_rep = v_m.repeat_interleave(S, dim=0)
    a_rep = a_m.repeat_interleave(S, dim=0)

    sim_steps = 0
    nan_count = 0
    best_costs_m = torch.zeros(M, dtype=torch.float32, device=dev)

    for r_idx, sig in enumerate(sigmas):
        gpu_env.branch_from_snapshots(all_ids, q_rep, v_rep, a_rep, q_jitter=0.0, v_jitter=0.0)
        noise = sig * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
        base_u = U_mean.unsqueeze(1).expand(M, S, K, A).clone()
        if r_idx == 0 and zero_seed_last_half is not None and bool(zero_seed_last_half.any()) and S >= 2:
            z_idx = torch.where(zero_seed_last_half)[0]
            base_u[z_idx, S // 2 :, :, :] = 0.0
        U_cand = torch.clamp(base_u + noise, -1.0, 1.0)
        # Keep incumbent mean at spline index 0 (monotonic safeguard!)
        U_cand[:, 0, :, :] = U_mean

        U_flat = U_cand.reshape(N, K, A)
        costs = torch.zeros(N, dtype=torch.float32, device=dev)
        fatigue = torch.zeros(N, dtype=torch.float32, device=dev)
        ever_bad = torch.zeros(N, dtype=torch.bool, device=dev)

        for h in range(H):
            act_h = torch.einsum("k,nka->na", B[h], U_flat)
            _, pain, nan_flag = gpu_env.step(
                act_h,
                motor_noise_override=0.45 * noise_sigma_env if noise_sigma_env > 0.0 else 0.0,
                apply_sensor_noise=False,
            )
            if noise_sigma_env > 0.0:
                apply_gusts_gpu(gpu_env, scale, noise_sigma_env)
            sim_steps += N
            fatigue = update_fatigue_gpu(fatigue, gpu_env.smoothed_action, scale.dt, scale.tau_fat)
            bad = sanity_bad_mask_gpu(gpu_env, morph, scale, nan_flag)
            nan_count += int(nan_flag.sum().item())
            ever_bad = ever_bad | bad
            step_c = cost_step_fn(h, pain, fatigue, bad)
            costs = costs + torch.nan_to_num(step_c, nan=1e4, posinf=1e4, neginf=-1e4)

        if cost_term_fn is not None:
            tc = cost_term_fn(ever_bad)
            costs = costs + torch.nan_to_num(tc, nan=1e4, posinf=1e4, neginf=-1e4)
        costs = torch.where(ever_bad, costs + 1.0e5, costs)

        c_ms = costs.reshape(M, S)
        best_costs_m = c_ms.min(dim=1).values
        # Scale-free z-score MPPI update (robust across tasks with arbitrary cost units)
        c_mean = c_ms.mean(dim=1, keepdim=True)
        c_std = torch.clamp(c_ms.std(dim=1, keepdim=True), min=1e-4)
        z_adv = -(c_ms - c_mean) / c_std
        # Clamp extreme glitch outliers before softmax
        z_adv = torch.clamp(z_adv, -6.0, 6.0)
        weights = F.softmax(z_adv / temp_z, dim=1)  # (M, S)
        U_mean = torch.einsum("ms,mska->mka", weights, U_cand)
        U_mean = torch.clamp(U_mean, -1.0, 1.0)

    return U_mean, best_costs_m, sim_steps, nan_count


# ======================================================================
# 4. Pure Non-ML Graph, Spectral, Empowerment & Cycle Algorithms
# ======================================================================

def tarjan_scc(n_nodes: int, adj: dict[int, list[int]]) -> list[list[int]]:
    """Iterative Tarjan Strongly Connected Components."""
    index_counter = 0
    indices = [-1] * n_nodes
    lowlink = [0] * n_nodes
    on_stack = [False] * n_nodes
    stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(n_nodes):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj.get(v, [])
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))
    sccs.sort(key=lambda c: (-len(c), c[0]))
    return sccs


def compute_viability_kernel(n_nodes: int, adj: dict[int, list[int]], holdable: list[bool] | None = None) -> list[int]:
    """Iterative pruning of dead-end hubs with no viable outgoing transition."""
    alive = set(range(n_nodes))
    changed = True
    while changed:
        changed = False
        to_drop = []
        for u in alive:
            has_self = (holdable is not None and holdable[u])
            has_out = any(v in alive for v in adj.get(u, []))
            if not (has_self or has_out):
                to_drop.append(u)
        if to_drop:
            for u in to_drop:
                alive.remove(u)
            changed = True
    return sorted(alive)


def floyd_warshall_multi(
    n_nodes: int,
    edges: list[dict[str, Any]],
    metric_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact All-Pairs Shortest Paths minimizing `edge[metric_key]`.

    Returns `(dist_mat, next_hop_mat)`. `next_hop_mat[i, j] == -1` if unreachable.
    """
    INF = 1e18
    dist = np.full((n_nodes, n_nodes), INF, dtype=np.float64)
    nxt = np.full((n_nodes, n_nodes), -1, dtype=np.int64)
    for i in range(n_nodes):
        dist[i, i] = 0.0
        nxt[i, i] = i
    for e in edges:
        u = int(e["src"])
        v = int(e["dst"])
        w = float(e[metric_key])
        if w < dist[u, v]:
            dist[u, v] = w
            nxt[u, v] = v
    for k in range(n_nodes):
        dk = dist[:, k : k + 1] + dist[k : k + 1, :]
        better = dk < dist
        dist = np.where(better, dk, dist)
        nxt = np.where(better, nxt[:, k : k + 1], nxt)
    return dist, nxt


def reconstruct_path(nxt: np.ndarray, src: int, dst: int) -> list[int]:
    if nxt[src, dst] == -1:
        return []
    path = [src]
    cur = src
    guard = nxt.shape[0] + 2
    while cur != dst and guard > 0:
        cur = int(nxt[cur, dst])
        if cur == -1:
            return []
        path.append(cur)
        guard -= 1
    return path if path[-1] == dst else []


def blahut_arimoto_capacity(P: np.ndarray, n_iter: int = 80, tol: float = 1e-10) -> float:
    """Exact Shannon channel capacity C(P) in BITS for transition matrix `P (|A|, |Y|)`."""
    n_a, n_y = P.shape
    if n_a <= 1 or n_y <= 1:
        return 0.0
    P = np.asarray(P, dtype=np.float64)
    row_sums = P.sum(axis=1, keepdims=True)
    P = np.where(row_sums > 0, P / np.maximum(row_sums, 1e-15), 1.0 / n_y)
    r = np.full(n_a, 1.0 / n_a, dtype=np.float64)
    cap_bits = 0.0
    eps = 1e-15
    for _ in range(n_iter):
        q = r @ P  # (n_y,)
        ratio = np.where(P > eps, P / np.maximum(q[None, :], eps), 1.0)
        d_kl = np.sum(np.where(P > eps, P * np.log2(np.maximum(ratio, eps)), 0.0), axis=1)
        d_shift = d_kl - np.max(d_kl)
        exp_d = np.exp(d_shift * math.log(2.0))
        r_new = r * exp_d
        r_sum = float(r_new.sum())
        if r_sum <= eps:
            break
        r_new /= r_sum
        new_cap = float(np.sum(r_new * d_kl))
        if abs(new_cap - cap_bits) < tol:
            cap_bits = new_cap
            break
        cap_bits = new_cap
        r = r_new
    return max(0.0, cap_bits)


def compute_graph_empowerment(
    n_nodes: int,
    hub_survive: dict[float, list[float]],
    edge_succ_by_sigma: dict[float, list[tuple[int, int, float]]],
    sigmas: tuple[float, ...],
) -> dict[float, np.ndarray]:
    """Exact Blahut-Arimoto 1-step Empowerment E_sigma(u) in BITS for every hub & noise level.

    Outcome space Y = {0..n_nodes-1, FAIL_SINK}.
    Actions at u:
      - hold/self action (stays at u w.p. s_u, else FAIL_SINK)
      - each outgoing edge (u -> v) (reaches v w.p. p_uv, else FAIL_SINK)
    """
    out: dict[float, np.ndarray] = {}
    FAIL = n_nodes
    for sig in sigmas:
        s_vec = hub_survive[sig]
        by_src: dict[int, list[tuple[int, float]]] = {i: [] for i in range(n_nodes)}
        for u, v, p in edge_succ_by_sigma[sig]:
            if u != v and p > 0.01:
                by_src[u].append((v, float(np.clip(p, 0.0, 1.0))))
        emp = np.zeros(n_nodes, dtype=np.float64)
        for u in range(n_nodes):
            rows: list[np.ndarray] = []
            # Self-hold action
            p_self = float(np.clip(s_vec[u], 0.0, 1.0))
            r0 = np.zeros(n_nodes + 1, dtype=np.float64)
            r0[u] = p_self
            r0[FAIL] = 1.0 - p_self
            rows.append(r0)
            # Outgoing transitions
            for v, p_uv in by_src[u]:
                rv = np.zeros(n_nodes + 1, dtype=np.float64)
                rv[v] = p_uv
                rv[FAIL] = 1.0 - p_uv
                rows.append(rv)
            P_mat = np.stack(rows, axis=0)
            # Compress to active outcome columns for speed
            col_keep = P_mat.sum(axis=0) > 1e-12
            P_c = P_mat[:, col_keep]
            emp[u] = blahut_arimoto_capacity(P_c)
        out[sig] = emp
    return out


def _kmeans_deterministic(X: np.ndarray, k: int, n_iter: int = 50) -> np.ndarray:
    n = X.shape[0]
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros(n, dtype=np.int64)
    # Deterministic farthest-first (k-means++ greedy) seeding
    centers = [0]
    for _ in range(1, k):
        dmin = np.min(
            np.stack([np.sum((X - X[c]) ** 2, axis=1) for c in centers], axis=1),
            axis=1,
        )
        centers.append(int(np.argmax(dmin)))
    C = X[centers].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                C[ci] = X[mask].mean(axis=0)
    return labels


def build_recursive_abstraction(
    n_nodes: int,
    psi_mat: np.ndarray,
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    """Normalized-Laplacian spectral coarsening: Micro-Hubs -> Metastable Basins -> Macro-Capabilities."""
    if n_nodes <= 2:
        return {
            "n_basins": 1,
            "n_macros": 1,
            "hub_to_basin": [0] * n_nodes,
            "basin_to_macro": [0],
            "hub_to_macro": [0] * n_nodes,
            "eigvals": [],
        }

    # Build symmetrized affinity matrix W combining transition reliability + posture similarity
    W = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for e in edges:
        u, v = int(e["src"]), int(e["dst"])
        p = float(e.get("p_succ", 1.0))
        W[u, v] += p
        W[v, u] += p
    dmat = np.linalg.norm(psi_mat[:, None, :] - psi_mat[None, :, :], axis=-1)
    med_d = max(float(np.median(dmat[dmat > 1e-6])), 1e-3) if np.any(dmat > 1e-6) else 1.0
    W_post = np.exp(-0.5 * (dmat / med_d) ** 2)
    np.fill_diagonal(W_post, 0.0)
    W = W + 0.25 * W_post

    deg = W.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n_nodes) - (inv_sqrt[:, None] * W * inv_sqrt[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)

    n_basins = max(3, min(10, int(round(n_nodes / 5.0))))
    n_basins = min(n_basins, n_nodes)
    emb_b = eigvecs[:, :n_basins]
    norms = np.maximum(np.linalg.norm(emb_b, axis=1, keepdims=True), 1e-9)
    hub_to_basin = _kmeans_deterministic(emb_b / norms, n_basins).tolist()

    # Coarsen basins into macro-capabilities using induced affinity
    n_macros = max(2, min(4, int(round(n_basins / 2.0))))
    n_macros = min(n_macros, n_basins)
    W_b = np.zeros((n_basins, n_basins), dtype=np.float64)
    for i in range(n_nodes):
        for j in range(n_nodes):
            bi, bj = hub_to_basin[i], hub_to_basin[j]
            if bi != bj:
                W_b[bi, bj] += W[i, j]
    deg_b = W_b.sum(axis=1)
    inv_b = np.where(deg_b > 1e-12, 1.0 / np.sqrt(np.maximum(deg_b, 1e-12)), 0.0)
    L_b = np.eye(n_basins) - (inv_b[:, None] * W_b * inv_b[None, :])
    _, evec_b = np.linalg.eigh(0.5 * (L_b + L_b.T))
    emb_m = evec_b[:, :n_macros]
    nm = np.maximum(np.linalg.norm(emb_m, axis=1, keepdims=True), 1e-9)
    basin_to_macro = _kmeans_deterministic(emb_m / nm, n_macros).tolist()
    hub_to_macro = [basin_to_macro[b] for b in hub_to_basin]

    return {
        "n_basins": n_basins,
        "n_macros": n_macros,
        "hub_to_basin": hub_to_basin,
        "basin_to_macro": basin_to_macro,
        "hub_to_macro": hub_to_macro,
        "eigvals": [round(float(x), 5) for x in eigvals[: min(12, len(eigvals))]],
    }


def extract_cycles_and_tricks(
    n_nodes: int,
    edges: list[dict[str, Any]],
    psi_mat: np.ndarray,
    hub_heights: list[float],
    max_len: int = 5,
    max_keep: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    """Find reliable gait/locomotion cycles and high-excursion virtuoso trick cycles."""
    by_src: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_nodes)}
    for e in edges:
        if e["src"] != e["dst"]:
            by_src[int(e["src"])].append(e)

    seen_canon: set[tuple[int, ...]] = set()
    candidates: list[dict[str, Any]] = []

    for start in range(n_nodes):
        # Bounded DFS for short simple cycles starting at `start`
        stack: list[tuple[list[int], list[dict[str, Any]]]] = [([start], [])]
        while stack:
            nodes_p, edges_p = stack.pop()
            if len(edges_p) >= max_len:
                continue
            cur = nodes_p[-1]
            for e in by_src[cur]:
                nxt = int(e["dst"])
                if nxt == start and len(edges_p) >= 1:
                    # Canonical rotation to deduplicate
                    cyc = tuple(nodes_p)
                    min_i = int(np.argmin(cyc))
                    canon = cyc[min_i:] + cyc[:min_i]
                    if canon in seen_canon:
                        continue
                    seen_canon.add(canon)
                    ce = edges_p + [e]
                    p_rel = float(np.prod([float(x.get("p_succ", 1.0)) for x in ce]))
                    t_tot = float(sum(float(x["time_s"]) for x in ce))
                    pain_tot = float(sum(float(x["risk_pain"]) for x in ce))
                    disp_tot = float(sum(float(x.get("disp_m", 0.0)) for x in ce))
                    z_vals = [hub_heights[u] for u in cyc]
                    z_span = float(max(z_vals) - min(z_vals))
                    psi_exc = float(
                        max(
                            np.linalg.norm(psi_mat[u] - psi_mat[start])
                            for u in cyc
                        )
                    )
                    candidates.append(
                        {
                            "nodes": list(cyc),
                            "length": len(cyc),
                            "reliability": round(p_rel, 4),
                            "time_s": round(t_tot, 3),
                            "risk_pain": round(pain_tot, 4),
                            "disp_m": round(disp_tot, 3),
                            "z_span_m": round(z_span, 3),
                            "psi_excursion": round(psi_exc, 3),
                        }
                    )
                elif nxt not in nodes_p and nxt > start and len(edges_p) + 1 < max_len:
                    stack.append((nodes_p + [nxt], edges_p + [e]))

    gait_cycles = sorted(
        candidates,
        key=lambda c: (-c["disp_m"] / max(c["time_s"], 0.1) * c["reliability"], c["risk_pain"]),
    )[:max_keep]
    trick_cycles = sorted(
        candidates,
        key=lambda c: (-(c["psi_excursion"] + 2.0 * c["z_span_m"]) * c["reliability"], c["risk_pain"]),
    )[:max_keep]
    return {"gait_cycles": gait_cycles, "trick_cycles": trick_cycles, "total_found": len(candidates)}
