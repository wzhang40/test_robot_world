"""Option 2 Systematic Directional Study: Ready Position -> 3D CoM Waypoint Transitions (8 Directions x 3 Step Sizes = 24 Runs).

Zero new training, zero teleports, 100% unassisted `fp64` CPU MuJoCo (`xfrc_applied === 0.0`):
  - Starting Posture (`Same Stand, Not Alternating`):
      Canonical #1 Highest-Empowerment Ready / Stand-By Position (`CALM_PRECISION STANDBY #1` from
      `INTRINSIC_EMPOWERMENT_REPORT.json`, `CoM z = 0.636 m`, `empowerment = 6.52 bits`, zero-force verified).
  - Target on 3D CoM + Same Ready Attitude/Posture:
      Waypoint `k` places its spatial target directly on 3D Center of Mass:
          `c*_k = c_ready + (k * ds) * u_dir`
      while preserving the Ready posture's bolted orientation `R_ready` (no yaw-turning into a forward walk!)
      and settling toward `q_joints_ready` at each waypoint.
  - 8 Intrinsic Horizontal Directions (`theta_d = d * 45 deg`, `d = 0..7`) in Ready posture's bolted horizontal frame `(e1_h, e2_h)`.
  - 3 Dimensionless Power-of-2 Step Sizes (`ds / L in {2^-3, 2^-2, 2^-1} = {0.125 L, 0.25 L, 0.50 L}`).
  - Total = `8 x 3 = 24` continuous `20.0 s` (`500`-tick) trajectories simulated in ONE parallel `24 x 340 = 8,160`-env GPU batch!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from core.axes_and_biology import BoltedLocalInertiaBasis, derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    SE3MultiGeomActorCritic,
    build_se3_multigeom_obs_cpu,
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import introspect_morphology, make_spline_basis, shift_spline_knots_batch
from core.universal_gpu_env import UniversalMjWarpEnv


OUT_DIR = Path("runs/humanoid_neck/naive_baselines")

# Principled dimensionless power-of-2 step-size ladder in units of characteristic body span L:
STEP_FRACS_L: list[tuple[str, float]] = [
    ("L/8 (0.125L)", 0.125),
    ("L/4 (0.250L)", 0.250),
    ("L/2 (0.500L)", 0.500),
]

DIR_ANGLES_DEG: list[int] = [0, 45, 90, 135, 180, 225, 270, 315]
DIR_SHORT_LABELS: list[str] = [
    "000deg (+e1)",
    "045deg (+e1+e2)",
    "090deg (+e2)",
    "135deg (-e1+e2)",
    "180deg (-e1)",
    "225deg (-e1-e2)",
    "270deg (-e2)",
    "315deg (+e1-e2)",
]


def compute_com_cpu(env: BlindRobotEnv, body_ids: np.ndarray, body_masses_norm: np.ndarray) -> np.ndarray:
    return np.sum(env.data.xipos[body_ids] * body_masses_norm[:, None], axis=0)


def load_canonical_ready_posture(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    ck: dict[str, Any],
    L: float,
    dt: float,
) -> dict[str, Any]:
    """Load and verify the #1 Highest-Empowerment Ready / Stand-By posture (`CALM_PRECISION STANDBY #1`)."""
    sb_npz = Path("runs/humanoid_neck/standby_empowerment_playable.npz")
    hold_pool: list[dict[str, Any]] = ck["hold_pool"]

    if sb_npz.is_file():
        b_sb = np.load(sb_npz, allow_pickle=False)
        q_sb0 = b_sb["qpos_000"][0].astype(np.float32)
        best_h = min(hold_pool, key=lambda h: float(np.linalg.norm(np.asarray(h["q_hold"], dtype=np.float32)[3:] - q_sb0[3:])))
    else:
        best_h = max(hold_pool, key=lambda h: float(h.get("body_elev_m", 0.0)))

    qh = np.asarray(best_h["q_hold"], dtype=np.float32).copy()
    vh = np.asarray(best_h["v_hold"], dtype=np.float32).copy()
    ah = np.asarray(best_h["a_hold"], dtype=np.float32).copy()
    if cpu_env._root_freejoint_name is not None:
        qa = int(cpu_env.model.joint(cpu_env._root_freejoint_name).qposadr[0])
        qh[qa : qa + 2] = 0.0

    # Settle for 1.5s on fp64 CPU with strictly `xfrc_applied === 0` to confirm rock-solid Ready equilibrium
    sync_cpu_state(cpu_env, qh, vh, ah)
    cpu_env.data.xfrc_applied[:] = 0.0
    c_init = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm).copy()
    settle_ticks = max(25, int(round(1.5 / dt)))
    for _ in range(settle_ticks):
        cpu_env.step(ah.astype(np.float64))
    c_ready = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm).copy()
    assert abs(float(c_ready[2] - c_init[2])) < 0.04 * L, "Ready posture failed zero-force vertical stability check!"

    q_ready = cpu_env.data.qpos.astype(np.float32).copy()
    v_ready = cpu_env.data.qvel.astype(np.float32).copy()
    a_ready = cpu_env._smoothed_action.astype(np.float32).copy()
    if cpu_env._root_freejoint_name is not None:
        qa = int(cpu_env.model.joint(cpu_env._root_freejoint_name).qposadr[0])
        q_ready[qa : qa + 2] = 0.0
    sync_cpu_state(cpu_env, q_ready, v_ready, a_ready)
    c_ready = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm).copy()
    R_ready = basis.body_rot_world_cpu(cpu_env.data).copy()

    return {
        "q": q_ready,
        "v": v_ready,
        "a": a_ready,
        "com0": c_ready,
        "R0": R_ready,
        "source_label": f"CALM_PRECISION_STANDBY#1 ({best_h.get('g_name', 'stand')}, CoM_z={c_ready[2]:.3f}m)",
    }


def derive_intrinsic_8_directions(R_ready: np.ndarray, n0: np.ndarray, t1_fallback: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Project Ready posture's bolted principal-inertia axes onto ground plane `perp n0` to get 8 intrinsic compass rays."""
    # Pick the bolted principal axis (among e1, e2, e3) most parallel to ground (`min |e_i . n0|`, breaking ties toward e1)
    best_ax = None
    best_horiz_norm = -1.0
    for col_i in range(3):
        v = R_ready[:, col_i]
        vh = v - float(np.dot(v, n0)) * n0
        hn = float(np.linalg.norm(vh))
        # Prefer e1 (`col_i == 0`) whenever horizontal projection is well-defined (`> 0.75`)
        score = hn + (0.25 if col_i == 0 and hn > 0.75 else 0.0)
        if score > best_horiz_norm:
            best_horiz_norm = score
            best_ax = vh / max(hn, 1e-8)
    d0 = best_ax if (best_ax is not None and best_horiz_norm > 0.2) else t1_fallback.copy()
    d90 = np.cross(n0, d0)
    d90 /= max(float(np.linalg.norm(d90)), 1e-8)

    dirs: list[np.ndarray] = []
    for deg in DIR_ANGLES_DEG:
        rad = math.radians(float(deg))
        u = math.cos(rad) * d0 + math.sin(rad) * d90
        u /= max(float(np.linalg.norm(u)), 1e-8)
        dirs.append(u.astype(np.float64))
    return d0, d90, dirs


def render_24grid_comparison_chart(records: list[dict[str, Any]], L: float, v0: float, out_png: Path) -> None:
    """Plot 8-Direction Polar Speed Radar (left) + 8x3 Speed/Sustainability Matrix Heatmap (right)."""
    fig = plt.figure(figsize=(15.5, 6.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    # Left: Polar radar plot of directional transition speed `v_proj` (m/s) across 8 directions for the 3 step sizes
    ax_pol = fig.add_subplot(1, 2, 1, projection="polar")
    ax_pol.set_facecolor("#1e293b")
    ax_pol.set_theta_zero_location("E")
    ax_pol.set_theta_direction(1)

    colors = ["#38bdf8", "#4ade80", "#facc15"]
    for s_idx, (s_lbl, s_frac) in enumerate(STEP_FRACS_L):
        sub = [r for r in records if int(r["step_idx"]) == s_idx]
        sub.sort(key=lambda x: int(x["dir_idx"]))
        angs = [math.radians(float(r["angle_deg"])) for r in sub]
        spds = [max(0.0, float(r["v_proj_mps"])) for r in sub]
        sust = [bool(r["upright_all_20s"]) for r in sub]
        angs_c = angs + [angs[0]]
        spds_c = spds + [spds[0]]
        ax_pol.plot(angs_c, spds_c, lw=2.3, color=colors[s_idx], label=f"ds = {s_lbl} ({s_frac*L:.2f}m)")
        for a_i, v_i, ok_i in zip(angs, spds, sust):
            ax_pol.scatter(
                [a_i], [v_i], s=62,
                 facecolors=(colors[s_idx] if ok_i else "none"),
                edgecolors=(colors[s_idx] if ok_i else "#fb7185"),
                linewidths=2.0, zorder=5,
            )

    ax_pol.set_xticks([math.radians(a) for a in DIR_ANGLES_DEG])
    ax_pol.set_xticklabels(
        ["0° (+e1)", "45°", "90° (+e2)", "135°", "180° (-e1)", "225°", "270° (-e2)", "315°"],
        color="#e2e8f0", fontsize=9,
    )
    ax_pol.tick_params(colors="#94a3b8")
    ax_pol.grid(color="#475569", alpha=0.45)
    ax_pol.set_title(
        "Option 2: 8-Direction Ready-to-Ready CoM Transition Speed [m/s]\n(Solid = Upright all 20.0s; Hollow Red = Stumbled/Fell)",
        color="#f8fafc", fontsize=11, pad=18,
    )
    ax_pol.legend(loc="upper right", bbox_to_anchor=(1.22, 1.12), facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.8)

    # Right: 8 directions (rows) x 3 step sizes (cols) annotated heatmap
    ax_hm = fig.add_subplot(1, 2, 2)
    ax_hm.set_facecolor("#1e293b")
    mat_v = np.zeros((8, 3), dtype=np.float64)
    for r in records:
        mat_v[int(r["dir_idx"]), int(r["step_idx"])] = max(0.0, float(r["v_proj_mps"]))

    im = ax_hm.imshow(mat_v, cmap="viridis", aspect="auto", vmin=0.0, vmax=max(0.45, float(mat_v.max()) * 1.05))
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")
    cbar.set_label("Along-Ray Average Speed v_proj [m/s]", color="#cbd5e1")

    ax_hm.set_xticks([0, 1, 2])
    ax_hm.set_xticklabels([f"{lbl}\n({fr*L:.2f} m)" for lbl, fr in STEP_FRACS_L], color="#f8fafc", fontsize=9.5)
    ax_hm.set_yticks(list(range(8)))
    ax_hm.set_yticklabels(DIR_SHORT_LABELS, color="#f8fafc", fontsize=9.5)

    for r in records:
        di, si = int(r["dir_idx"]), int(r["step_idx"])
        vp = float(r["v_proj_mps"])
        dp = float(r["proj_dist_m"])
        nw = int(r["waypoints_reached"])
        mz = float(r["min_com_z_m"])
        ok = bool(r["upright_all_20s"])
        status = "UP" if ok else "FELL"
        txt_col = "#0f172a" if vp > 0.24 else "#f8fafc"
        if not ok:
            txt_col = "#fecdd3"
        ax_hm.text(
            si, di,
            f"{vp:.2f} m/s ({dp:+.1f}m)\n{nw} stands | minZ={mz:.2f}m [{status}]",
            ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold",
        )

    ax_hm.set_title(
        f"24-Run Directional Matrix (8 Dirs x 3 Step Sizes, 20.0s Continuous, L={L:.2f}m, v0={v0:.2f}m/s)",
        color="#f8fafc", fontsize=10.8, pad=12,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_24runs_filmstrip(
    model: mujoco.MjModel,
    entries: list[dict[str, Any]],
    dt: float,
    out_png: Path,
    n_cols: int = 7,
) -> None:
    """Render all 24 runs (grouped by direction & step size) with side-on camera tracking each travel ray."""
    data = mujoco.MjData(model)
    tile_w, tile_h, hdr_h = 215, 145, 22
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.65
    cam.elevation = -20.0

    rows_im: list[Image.Image] = []
    for ent in entries:
        q_seq = ent["qpos"]
        pt_seq = ent["pt"]
        tgt_seq = ent["tgt"]
        u_dir = np.asarray(ent.get("u_dir", [1.0, 0.0, 0.0]), dtype=np.float64)
        # Place camera perpendicular to travel ray `u_dir` so horizontal stepping is viewed side-on!
        ray_az_deg = math.degrees(math.atan2(float(u_dir[1]), float(u_dir[0])))
        cam.azimuth = ray_az_deg + 100.0

        row = Image.new("RGB", (n_cols * tile_w, tile_h + hdr_h), (15, 19, 26))
        dr = ImageDraw.Draw(row)
        dr.text((8, 4), f"{ent['title']}  |  {ent['subtitle']}", fill=(235, 242, 255))

        idxs = np.linspace(0, len(q_seq) - 1, n_cols).round().astype(int)
        c0 = pt_seq[0]
        for col, fi in enumerate(idxs):
            data.qpos[:] = q_seq[fi]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            c_now = pt_seq[fi]
            s_along = float(np.dot(c_now - c0, u_dir))
            cam.lookat[:] = [float(c_now[0]), float(c_now[1]), max(0.35, float(c_now[2]) * 0.85)]
            renderer.update_scene(data, camera=cam)
            scn = renderer.scene
            if scn.ngeom + 2 < scn.maxgeom:
                # Green sphere = 3D CoM target `c*_k`; Orange sphere = live 3D CoM `c(t)`!
                g_t = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_t, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.055, 0.0, 0.0], dtype=np.float64),
                    tgt_seq[fi].astype(np.float64), np.eye(3, dtype=np.float64).ravel(),
                    np.array([0.15, 0.95, 0.45, 0.85], dtype=np.float32),
                )
                scn.ngeom += 1
                g_p = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_p, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.040, 0.0, 0.0], dtype=np.float64),
                    c_now.astype(np.float64), np.eye(3, dtype=np.float64).ravel(),
                    np.array([1.0, 0.50, 0.15, 0.90], dtype=np.float32),
                )
                scn.ngeom += 1
            tile = Image.fromarray(renderer.render())
            td = ImageDraw.Draw(tile)
            td.rectangle([0, tile_h - 19, tile_w, tile_h], fill=(12, 16, 22))
            td.text((5, tile_h - 15), f"t={fi*dt:4.1f}s | s={s_along:+5.2f}m | z={c_now[2]:.2f}m", fill=(250, 232, 150))
            row.paste(tile, (col * tile_w, hdr_h))
        rows_im.append(row)

    renderer.close()
    sheet = Image.new("RGB", (rows_im[0].width, sum(r.height for r in rows_im)), (12, 15, 20))
    y = 0
    for r in rows_im:
        sheet.paste(r, (0, y))
        y += r.height
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    frame_skip = int(ck.get("frame_skip", 10))
    action_smoothing = float(ck.get("action_smoothing", 0.55))
    L = float(ck["L_span"])
    pos_tol = float(ck["pos_tol"])

    M = 24  # 8 directions x 3 step sizes
    S = 340  # 24 * 340 = 8,160 parallel GPU worlds!
    N_tot = M * S

    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=N_tot, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)

    cpu_ref = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    dt = float(cpu_ref.model.opt.timestep * cpu_ref.frame_skip)
    g_mag = max(float(np.linalg.norm(cpu_ref.model.opt.gravity)), 1e-6)
    v0 = math.sqrt(g_mag * L)

    basis = derive_bolted_local_inertia_basis(cpu_ref.model)
    ws_frame = infer_coord_free_workspace_frame(cpu_ref.model, np.asarray(ck["q_home"], dtype=np.float32), phys_gids)
    n0 = np.asarray(ws_frame["n0"], dtype=np.float64)

    policy = SE3MultiGeomActorCritic(int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 512))).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    ready = load_canonical_ready_posture(cpu_ref, basis, ck, L, dt)
    d0_ax, d90_ax, dirs_8 = derive_intrinsic_8_directions(ready["R0"], n0, ws_frame["t1"])
    log(
        f"[Option 2 24-Grid] Ready Posture: {ready['source_label']} | L={L:.3f}m, v0={v0:.3f}m/s | "
        f"e1_horiz={np.round(d0_ax, 3)}, e2_horiz={np.round(d90_ax, 3)}"
    )

    # Nearest geom to Ready 3D CoM (used ONLY to query the pretrained single-geom SE(3) policy for warm-start spline #1)
    sync_cpu_state(cpu_ref, ready["q"], ready["v"], ready["a"])
    g_ready = cpu_ref.data.geom_xpos[phys_gids]
    com_near_gl = int(np.argmin(np.linalg.norm(g_ready - ready["com0"][None, :], axis=-1)))
    com_to_near_offset = (g_ready[com_near_gl] - ready["com0"]).copy()

    # Build the 24 `(dir_idx, step_idx)` tasks
    tasks: list[dict[str, Any]] = []
    for d_idx, (deg, d_lbl, u_vec) in enumerate(zip(DIR_ANGLES_DEG, DIR_SHORT_LABELS, dirs_8)):
        u_lat = np.cross(n0, u_vec)
        u_lat /= max(float(np.linalg.norm(u_lat)), 1e-8)
        for s_idx, (s_lbl, s_frac) in enumerate(STEP_FRACS_L):
            ds_m = s_frac * L
            tasks.append({
                "task_id": len(tasks),
                "dir_idx": d_idx,
                "step_idx": s_idx,
                "angle_deg": deg,
                "dir_label": d_lbl,
                "step_label": s_lbl,
                "step_frac_L": s_frac,
                "ds_m": ds_m,
                "u_dir": u_vec,
                "u_lat": u_lat,
            })
    assert len(tasks) == M

    cpu_envs = [
        BlindRobotEnv(
            robot=robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(M)
    ]
    for ce in cpu_envs:
        ce.reset(seed=0)
        sync_cpu_state(ce, ready["q"], ready["v"], ready["a"])
        ce.data.xfrc_applied[:] = 0.0

    # Batched GPU planner tensors
    H, K_kn, replan_every = 24, 6, 2
    A = gpu_env.act_dim
    B_basis = make_spline_basis(H, K_kn, device)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)
    geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)

    R_ready_t = torch.as_tensor(ready["R0"].astype(np.float32), device=device).unsqueeze(0)  # (1, 3, 3)
    has_fj = gpu_env._has_freejoint
    j_start_q = 7 if has_fj else 0
    q_jnt_ready_t = torch.as_tensor(ready["q"][j_start_q:], dtype=torch.float32, device=device).unsqueeze(0)
    a_ready_knots = torch.as_tensor(ready["a"], dtype=torch.float32, device=device).view(1, 1, A).expand(M, K_kn, A).clone()
    U_inc = a_ready_knots.clone()

    wp_idx = [1 for _ in range(M)]
    wp_completed = [0 for _ in range(M)]
    wp_dwell = [0 for _ in range(M)]
    wp_ticks = [0 for _ in range(M)]
    prev_g_cpu = [ce.data.geom_xpos[phys_gids].astype(np.float32).copy() for ce in cpu_envs]

    q_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    com_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    tgt_logs: list[list[np.ndarray]] = [[] for _ in range(M)]

    total_ticks = 500  # 20.0s continuous rollout across all 24 tasks!
    nq, nv = cpu_ref.model.nq, cpu_ref.model.nv
    z_ready = float(ready["com0"][2])

    for t_tick in range(0, total_ticks, replan_every):
        q_np = np.zeros((M, nq), dtype=np.float32)
        v_np = np.zeros((M, nv), dtype=np.float32)
        a_np = np.zeros((M, A), dtype=np.float32)
        com_tgt_np = np.zeros((M, 3), dtype=np.float32)
        pol_u_np = np.zeros((M, A), dtype=np.float32)

        for m, tk in enumerate(tasks):
            ce = cpu_envs[m]
            q_np[m] = ce.data.qpos.astype(np.float32)
            v_np[m] = ce.data.qvel.astype(np.float32)
            a_np[m] = ce._smoothed_action.astype(np.float32)
            # Target directly on 3D CoM: `c*_k = c_ready + (k * ds) * u_dir`!
            c_star = ready["com0"] + (float(wp_idx[m]) * tk["ds_m"]) * tk["u_dir"]
            com_tgt_np[m] = c_star.astype(np.float32)

            # Query pretrained r16 SE(3) policy for warm-start seed #1
            g_star = (c_star + com_to_near_offset).astype(np.float32)
            ob_c, _, _, _ = build_se3_multigeom_obs_cpu(
                ce, gpu_env, phys_gids, prev_g_cpu[m], com_near_gl, g_star, L, pos_tol, dt
            )
            with torch.no_grad():
                pol_u_np[m] = policy.act_deterministic(torch.as_tensor(ob_c, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()

        q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
        com_tgt_rep = torch.as_tensor(com_tgt_np, device=device).repeat_interleave(S, dim=0)
        pol_knots = torch.as_tensor(pol_u_np, device=device).unsqueeze(1).expand(M, K_kn, A)

        with torch.no_grad():
            for pass_i, sig in enumerate((0.46, 0.16)):
                xfrc_gpu.zero_()
                gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
                base_u = U_inc.unsqueeze(1).expand(M, S, K_kn, A).clone()
                if pass_i == 0:
                    s_q = S // 5
                    base_u[:, 1 : 1 + s_q, :, :] = pol_knots.unsqueeze(1)
                    base_u[:, 1 + s_q : 1 + 2 * s_q, :, :] = a_ready_knots.unsqueeze(1)
                U_cand = torch.clamp(base_u + sig * torch.randn((M, S, K_kn, A), device=device), -1.0, 1.0)
                U_cand[:, 0, :, :] = U_inc
                if pass_i == 0:
                    U_cand[:, 1, :, :] = pol_knots
                    U_cand[:, 2, :, :] = a_ready_knots

                actions_all = torch.einsum("hk,nska->nsha", B_basis, U_cand).reshape(N_tot, H, A)
                R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
                ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
                prev_u = a_rep.clone()
                prev_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0).clone()

                for h in range(H):
                    u_h = actions_all[:, h, :]
                    bad_h = fast_plan_step_unassisted(gpu_env, u_h)
                    ever_bad = ever_bad | bad_h

                    com_h = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    cur_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                    v_body_dl = torch.sqrt(torch.mean(torch.sum(((cur_g - prev_g) / dt) ** 2, dim=-1), dim=-1)) / v0
                    prev_g = cur_g.clone()

                    # 1) Primary spatial target directly on 3D CoM (`||c(t) - c*_k|| / L`):
                    d_com_L = torch.linalg.norm(com_h - com_tgt_rep, dim=-1) / L

                    # 2) Same Ready Stand preservation (`||R(t) - R_ready||_F` + `||q_joints - q_ready||`):
                    Rb_h = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                    rot_err = 0.5 * torch.linalg.norm((Rb_h - R_ready_t).reshape(N_tot, 9), dim=-1)  # in [0, sqrt(2)]
                    j_err = torch.sqrt(torch.mean((gpu_env.qpos[:, j_start_q:] - q_jnt_ready_t) ** 2, dim=-1))
                    du_sq = torch.mean((u_h - prev_u) ** 2, dim=-1)
                    prev_u = u_h

                    near_wp = (d_com_L <= 0.10).float()
                    w_h = 0.35 + 0.65 * (((h + 1) / float(H)) ** 2)
                    sr = w_h * (
                        -5.2 * d_com_L
                        + 2.4 * torch.exp(-d_com_L / 0.10)
                        - 2.2 * rot_err
                        - (0.30 + 0.55 * near_wp) * j_err
                        - (0.04 + 0.24 * near_wp) * v_body_dl
                        - 0.012 * du_sq
                    )
                    if h == H - 1:
                        sr = sr - 6.5 * d_com_L - 2.8 * rot_err - 0.55 * near_wp * j_err - 0.30 * near_wp * v_body_dl
                    R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -80.0), sr)

                valid = (~ever_bad) & torch.isfinite(R_tot)
                R_ms = torch.where(valid.view(M, S), R_tot.view(M, S), torch.full((M, S), -1e9, device=device))
                has_any = valid.view(M, S).any(dim=1)
                best_s = torch.argmax(R_ms, dim=1)
                U_best = U_cand[torch.arange(M, device=device), best_s, :, :]
                U_inc = torch.where(has_any.view(M, 1, 1), U_best, U_inc)

            act_chunk = torch.einsum("hk,mka->mha", B_basis[:replan_every], U_inc).cpu().numpy()
            U_inc = shift_spline_knots_batch(U_inc, replan_every, H, K_kn, B_basis)

        n_exec = min(replan_every, total_ticks - t_tick)
        for s_i in range(n_exec):
            for m, tk in enumerate(tasks):
                ce = cpu_envs[m]
                c_star = ready["com0"] + (float(wp_idx[m]) * tk["ds_m"]) * tk["u_dir"]
                c_now = compute_com_cpu(ce, basis.body_ids, basis.body_masses_norm)

                q_logs[m].append(ce.data.qpos.astype(np.float32).copy())
                com_logs[m].append(c_now.astype(np.float32).copy())
                tgt_logs[m].append(c_star.astype(np.float32).copy())

                prev_g_cpu[m] = ce.data.geom_xpos[phys_gids].astype(np.float32).copy()
                ce.data.xfrc_applied[:] = 0.0
                ce.step(act_chunk[m, s_i].astype(np.float64))
                wp_ticks[m] += 1

                # Check arrival at translated Ready position `c_star`:
                c_after = compute_com_cpu(ce, basis.body_ids, basis.body_masses_norm)
                R_after = basis.body_rot_world_cpu(ce.data)
                d_com_now = float(np.linalg.norm(c_after - c_star))
                rot_err_now = 0.5 * float(np.linalg.norm(R_after - ready["R0"]))
                tol_m = max(0.065 * L, 0.28 * tk["ds_m"])
                if d_com_now <= tol_m and float(c_after[2]) >= 0.72 * z_ready and rot_err_now <= 0.60:
                    wp_dwell[m] += 1
                else:
                    wp_dwell[m] = 0

                if wp_dwell[m] >= 2:
                    wp_completed[m] += 1
                    wp_idx[m] += 1
                    wp_dwell[m] = 0
                    wp_ticks[m] = 0
                elif wp_ticks[m] >= 65:
                    # Only advance target if robot actually progressed past midpoint of current step while still upright;
                    # otherwise keep current waypoint so stalled/fallen cases are measured honestly!
                    prog_m = float(np.dot(c_after - ready["com0"], tk["u_dir"]))
                    if prog_m >= (float(wp_idx[m]) - 0.45) * tk["ds_m"] and float(c_after[2]) >= 0.68 * z_ready:
                        wp_idx[m] += 1
                    wp_dwell[m] = 0
                    wp_ticks[m] = 0

        if (t_tick + n_exec) % 100 == 0 or (t_tick + n_exec) >= total_ticks:
            log(f"  [Option 2 24-Grid] tick {t_tick + n_exec:3d}/{total_ticks} | elapsed={time.perf_counter()-t0:.1f}s")

    records: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    dur_s = (total_ticks - 1) * dt

    for m, tk in enumerate(tasks):
        qa = np.stack(q_logs[m], axis=0)
        ca = np.stack(com_logs[m], axis=0)
        ta = np.stack(tgt_logs[m], axis=0)

        disp_vec = ca[-1].astype(np.float64) - ca[0].astype(np.float64)
        proj_m = float(np.dot(disp_vec, tk["u_dir"]))
        lat_m = float(np.dot(disp_vec, tk["u_lat"]))
        v_proj = proj_m / max(dur_s, 1e-6)
        mid = len(ca) // 2
        v_h1 = float(np.dot(ca[mid].astype(np.float64) - ca[0].astype(np.float64), tk["u_dir"])) / max(mid * dt, 1e-6)
        v_h2 = float(np.dot(ca[-1].astype(np.float64) - ca[mid].astype(np.float64), tk["u_dir"])) / max((len(ca) - 1 - mid) * dt, 1e-6)
        min_z = float(np.min(ca[:, 2]))
        mean_z = float(np.mean(ca[:, 2]))
        end_z = float(np.mean(ca[-25:, 2]))
        upright_all_20s = bool(min_z >= 0.60 * z_ready and end_z >= 0.72 * z_ready)

        rec = {
            "run_id": m,
            "dir_idx": tk["dir_idx"],
            "step_idx": tk["step_idx"],
            "angle_deg": tk["angle_deg"],
            "dir_label": tk["dir_label"],
            "step_label": tk["step_label"],
            "step_frac_L": tk["step_frac_L"],
            "ds_m": round(tk["ds_m"], 4),
            "duration_s": round(dur_s, 2),
            "proj_dist_m": round(proj_m, 3),
            "lat_drift_m": round(lat_m, 3),
            "v_proj_mps": round(v_proj, 3),
            "v_froude": round(v_proj / v0, 4),
            "v_half1_mps": round(v_h1, 3),
            "v_half2_mps": round(v_h2, 3),
            "waypoints_reached": int(wp_completed[m]),
            "min_com_z_m": round(min_z, 3),
            "mean_com_z_m": round(mean_z, 3),
            "end_com_z_m": round(end_z, 3),
            "upright_all_20s": upright_all_20s,
        }
        records.append(rec)
        st_tag = "UPRIGHT_20s" if upright_all_20s else "FELL"
        log(
            f"  [{m:02d} | {tk['dir_label']:15s} | {tk['step_label']}] "
            f"proj={proj_m:+5.2f}m (v={v_proj:+.2f}m/s, h1={v_h1:+.2f}->h2={v_h2:+.2f}) | "
            f"lat={lat_m:+.2f}m | stands={wp_completed[m]:2d} | minZ={min_z:.2f}m [{st_tag}]"
        )
        entries.append({
            "id": m,
            "qpos": qa,
            "pt": ca,
            "tgt": ta,
            "u_dir": tk["u_dir"],
            "category": f"dir_{tk['angle_deg']:03d}deg",
            "title": (
                f"[#{m:02d} Dir {tk['dir_label']} | ds={tk['step_label']}={tk['ds_m']:.2f}m] "
                f"s={proj_m:+.2f}m (v={v_proj:.2f}m/s) | {wp_completed[m]} stands | minZ={min_z:.2f}m [{st_tag}]"
            ),
            "subtitle": f"Ready->Ready 3D CoM Transitions (h1={v_h1:.2f}->h2={v_h2:.2f}m/s, lat={lat_m:+.2f}m, 0 training, 0 teleports)",
            "steps": len(qa),
        })

    # Save dedicated playable bundle (both canonical Option 2 filename & explicit 24-run filename, chronological 0..23)
    npz_24 = OUT_DIR / "option2_ready_8dir_x_3step_24runs.npz"
    npz_opt2 = OUT_DIR / "option2_standing_path_transitions.npz"
    save_playable_bundle_atomic(npz_24, robot, entries)
    save_playable_bundle_atomic(npz_opt2, robot, entries)

    chart_png = OUT_DIR / "visual_option2_24grid_comparison.png"
    render_24grid_comparison_chart(records, L, v0, chart_png)
    film_png = OUT_DIR / "visual_option2_24runs_filmstrip.png"
    render_24runs_filmstrip(cpu_ref.model, entries, dt, film_png)

    rep_out = {
        "robot": robot,
        "L_span_m": round(L, 4),
        "v0_mps": round(v0, 4),
        "ready_posture": ready["source_label"],
        "ready_com_z_m": round(z_ready, 4),
        "step_size_rule": "Dimensionless power-of-2 ladder ds / L in {2^-3, 2^-2, 2^-1} = {0.125, 0.25, 0.50} L",
        "direction_rule": "8 compass rays every 45 deg in Ready posture's bolted principal-inertia horizontal frame (e1_horiz, e2_horiz)",
        "total_runs": len(records),
        "upright_all_20s_count": sum(1 for r in records if r["upright_all_20s"]),
        "elapsed_wall_s": round(time.perf_counter() - t0, 2),
        "records": records,
    }
    (OUT_DIR / "OPTION2_24GRID_REPORT.json").write_text(json.dumps(rep_out, indent=2), encoding="utf-8")
    log(
        f"[OPTION 2 24-GRID COMPLETE] Upright 20s={rep_out['upright_all_20s_count']}/24 | "
        f"Saved {npz_24} & {chart_png} in {rep_out['elapsed_wall_s']:.1f}s"
    )

    for ce in cpu_envs:
        ce.close()
    cpu_ref.close()


if __name__ == "__main__":
    main()
