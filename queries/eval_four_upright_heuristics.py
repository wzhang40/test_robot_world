"""Branch 1.3 BFS Shootout: 4 Continuous Upright Locomotion Heuristics Across Power-of-2 Speeds (Zero RL Training).

Compares 4 upright heuristics side-by-side in ONE `16 x 512 = 8,192`-world parallel GPU `MJPC` (`argmax`) batch
over `20.0 full seconds` (`500` ticks, `fp64` CPU MuJoCo `xfrc_applied === 0.0`, `0` teleports, Pain=OFF, Fatigue=OFF, Noise=OFF),
starting from the canonical Ready stance (`CALM_PRECISION_STANDBY#1`, `CoM_z = 0.645 m`) along `+e1_horiz` (`0 deg` forward)
across 4 dyadic Froude speeds `v* / v_0 in {1/8, 1/4, 1/2, 1}` (`{0.43, 0.86, 1.71, 3.43} m/s` on `humanoid_neck`):

  1. `H1_Halfway_ReadyCoM`  : Discrete 3D CoM target `c*_k = c_0 + k * ds * u_0` (`ds = (v*/v_0) * L`) that switches
                              `k -> k + 1` as soon as progress crosses `50%` (`halfway`, inside BOTH mental rollout & CPU!)
                              with ZERO arrival braking, preserving `R_ready` + light `q_ready`.
  2. `H2_Moving_ReadyCoM`   : Relentless constant-velocity 3D CoM target `c*(t) = c_0 + (v* t) * u_0` (zero `max_lag` waiting)
                              + `R_ready` + very light `q_ready`.
  3. `H3_Posture_x_Vel`     : Multiplicative `r_posture(z_ready, R_ready) * r_disp(v*)` using cumulative horizon displacement
                              `(c_h - c_start) vs v* * dt_h` (no 40ms instantaneous velocity brake, zero `q_ready` joint lock!).
  4. `H4_High_x_Fast`       : Orientation-free `(clamp(z_h / z_ready, 0, 1.2)^2) * r_disp(v*)` — zero `R_ready` orientation lock
                              and zero `q_ready` joint lock (arms, hips, and torso 100% free to swing naturally!).

Outputs ONE dedicated `60 FPS` playable `.npz` file per heuristic (`watch.py --playable <file.npz> --chronological`),
plus `visual_heuristic_shootout_chart.png`, `visual_heuristic_shootout_filmstrip.png`, and `HEURISTIC_SHOOTOUT_REPORT.json`.
"""

from __future__ import annotations

import argparse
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

from core.axes_and_biology import derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import introspect_morphology, make_spline_basis, shift_spline_knots_batch
from core.universal_gpu_env import UniversalMjWarpEnv
from queries.eval_option2_ready_24grid import (
    compute_com_cpu,
    derive_intrinsic_8_directions,
    load_canonical_ready_posture,
)


OUT_DIR = Path("runs/humanoid_neck/heuristic_shootout")

HEURISTICS: list[tuple[int, str, str]] = [
    (0, "H1_Halfway_ReadyCoM", "h1_halfway_ready_com.npz"),
    (1, "H2_Moving_ReadyCoM", "h2_moving_ready_com.npz"),
    (2, "H3_Posture_x_Vel", "h3_posture_times_vel.npz"),
    (3, "H4_High_x_Fast", "h4_high_times_fast.npz"),
]

# Dyadic power-of-2 Froude speed ladder `v* / v_0 in {2^-3, 2^-2, 2^-1, 2^0}`:
FROUDE_LADDER: list[tuple[str, float]] = [
    ("1/8 v0", 0.125),
    ("1/4 v0", 0.250),
    ("1/2 v0", 0.500),
    ("1.0 v0", 1.000),
]


def render_shootout_chart(records: list[dict[str, Any]], v0: float, z_ready: float, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(alpha=0.28, color="#64748b")
        for sp in ax.spines.values():
            sp.set_color("#475569")

    colors = ["#38bdf8", "#a78bfa", "#4ade80", "#facc15"]
    max_t = max(float(r["target_v_mps"]) for r in records)
    axes[0].plot([0, max_t], [0, max_t], ls="--", lw=1.5, color="#94a3b8", label="Ideal v_actual = v*")

    for h_id, h_name, _ in HEURISTICS:
        sub = sorted([r for r in records if int(r["heur_id"]) == h_id], key=lambda x: float(x["target_v_mps"]))
        xs = [float(r["target_v_mps"]) for r in sub]
        ys = [float(r["v_proj_mps"]) for r in sub]
        zs = [float(r["mean_com_z_m"]) for r in sub]
        oks = [bool(r["upright_all_20s"]) for r in sub]

        axes[0].plot(xs, ys, lw=2.3, color=colors[h_id], label=h_name)
        axes[1].plot(xs, zs, lw=2.3, color=colors[h_id], label=h_name)
        for x_i, y_i, z_i, ok_i in zip(xs, ys, zs, oks):
            axes[0].scatter(
                [x_i], [y_i], s=70,
                facecolors=(colors[h_id] if ok_i else "none"),
                edgecolors=(colors[h_id] if ok_i else "#fb7185"),
                linewidths=2.1, zorder=5,
            )
            axes[1].scatter(
                [x_i], [z_i], s=70,
                facecolors=(colors[h_id] if ok_i else "none"),
                edgecolors=(colors[h_id] if ok_i else "#fb7185"),
                linewidths=2.1, zorder=5,
            )

    axes[1].axhline(z_ready, ls=":", lw=1.5, color="#94a3b8", label=f"Ready CoM z0 = {z_ready:.2f}m")
    axes[1].axhline(0.60 * z_ready, ls="--", lw=1.2, color="#fb7185", label=f"Upright Floor (0.60 z0 = {0.60*z_ready:.2f}m)")

    axes[0].set_title("Achieved 20.0s Average Speed vs. Commanded Speed\n(Solid = Upright all 20s; Hollow Red = Dipped/Crawled/Fell)", color="#f8fafc", fontsize=10.8)
    axes[0].set_xlabel(f"Commanded Speed v* [m/s] (v0 = {v0:.2f} m/s)", color="#e2e8f0")
    axes[0].set_ylabel("Achieved 20.0s Forward Speed v_avg [m/s]", color="#e2e8f0")
    axes[0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    axes[1].set_title("20.0s Mean CoM Height vs. Commanded Speed", color="#f8fafc", fontsize=10.8)
    axes[1].set_xlabel("Commanded Speed v* [m/s]", color="#e2e8f0")
    axes[1].set_ylabel("Mean CoM Height z [m]", color="#e2e8f0")
    axes[1].set_ylim(0.0, max(0.80, z_ready * 1.22))
    axes[1].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_shootout_filmstrip(
    model: mujoco.MjModel,
    entries: list[dict[str, Any]],
    u_dir: np.ndarray,
    dt: float,
    out_png: Path,
    n_cols: int = 8,
) -> None:
    data = mujoco.MjData(model)
    tile_w, tile_h, hdr_h = 220, 150, 22
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.70
    cam.elevation = -19.0
    cam.azimuth = math.degrees(math.atan2(float(u_dir[1]), float(u_dir[0]))) + 98.0

    rows_im: list[Image.Image] = []
    for ent in entries:
        q_seq = ent["qpos"]
        pt_seq = ent["pt"]
        tgt_seq = ent["tgt"]
        show_t = bool(ent.get("show_target", True))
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
            cam.lookat[:] = [float(c_now[0]), float(c_now[1]), max(0.34, float(c_now[2]) * 0.85)]
            renderer.update_scene(data, camera=cam)
            scn = renderer.scene
            if show_t and scn.ngeom + 2 < scn.maxgeom:
                g_t = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_t, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.055, 0.0, 0.0], dtype=np.float64),
                    tgt_seq[fi].astype(np.float64), np.eye(3, dtype=np.float64).ravel(),
                    np.array([0.15, 0.95, 0.45, 0.82], dtype=np.float32),
                )
                scn.ngeom += 1
                g_p = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_p, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.038, 0.0, 0.0], dtype=np.float64),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-h1", action="store_true", help="Re-evaluate only H1 and merge into existing H2..H4 results")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    frame_skip = int(ck.get("frame_skip", 10))
    action_smoothing = float(ck.get("action_smoothing", 0.55))
    L = float(ck["L_span"])

    active_heuristics = [HEURISTICS[0]] if args.only_h1 else HEURISTICS
    M = len(active_heuristics) * len(FROUDE_LADDER)
    S = 512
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

    ready = load_canonical_ready_posture(cpu_ref, basis, ck, L, dt)
    d0_ax, d90_ax, _ = derive_intrinsic_8_directions(ready["R0"], n0, ws_frame["t1"])
    u_fwd = d0_ax.copy()       # +e1_horiz (0 deg chest-forward in Ready stance)
    u_lat = d90_ax.copy()      # +e2_horiz (90 deg left in Ready stance)
    z_ready = float(ready["com0"][2])

    tasks: list[dict[str, Any]] = []
    for h_id, h_name, h_npz in active_heuristics:
        for sp_i, (fr_lbl, fr_val) in enumerate(FROUDE_LADDER):
            v_mps = fr_val * v0
            ds_m = fr_val * L  # 1.0 * tau0 * v* = (v*/v0) * L in {L/8, L/4, L/2, L}
            tasks.append({
                "task_id": len(tasks),
                "heur_id": h_id,
                "heur_name": h_name,
                "heur_npz": h_npz,
                "speed_idx": sp_i,
                "froude_label": fr_lbl,
                "v_froude": fr_val,
                "v_mps": v_mps,
                "ds_m": ds_m,
            })
    assert len(tasks) == M
    log(
        f"[Branch 1.3 Shootout] Ready: {ready['source_label']} | M={M} tasks x S={S} splines = {N_tot} GPU worlds | "
        f"speeds={[round(fr*v0, 2) for _, fr in FROUDE_LADDER]} m/s"
    )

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

    H, K_kn, replan_every = 28, 7, 2
    A = gpu_env.act_dim
    B_basis = make_spline_basis(H, K_kn, device)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)
    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)

    c_ready_t = torch.as_tensor(ready["com0"].astype(np.float32), device=device).view(1, 3)
    u_fwd_t = torch.as_tensor(u_fwd.astype(np.float32), device=device).view(1, 3)
    u_lat_t = torch.as_tensor(u_lat.astype(np.float32), device=device).view(1, 3)
    n0_t = torch.as_tensor(n0.astype(np.float32), device=device).view(1, 3)
    R_ready_t = torch.as_tensor(ready["R0"].astype(np.float32), device=device).unsqueeze(0)

    has_fj = gpu_env._has_freejoint
    j_start_q = 7 if has_fj else 0
    q_jnt_ready_t = torch.as_tensor(ready["q"][j_start_q:], dtype=torch.float32, device=device).unsqueeze(0)
    a_ready_knots = torch.as_tensor(ready["a"], dtype=torch.float32, device=device).view(1, 1, A).expand(M, K_kn, A).clone()
    U_inc = a_ready_knots.clone()

    heur_rep = torch.tensor([tk["heur_id"] for tk in tasks], dtype=torch.long, device=device).repeat_interleave(S)
    vmps_rep = torch.tensor([tk["v_mps"] for tk in tasks], dtype=torch.float32, device=device).repeat_interleave(S)
    ds_rep = torch.tensor([tk["ds_m"] for tk in tasks], dtype=torch.float32, device=device).repeat_interleave(S)

    is_h1 = heur_rep == 0
    is_h2 = heur_rep == 1
    is_h3 = heur_rep == 2
    is_h4 = heur_rep == 3

    # Active halfway waypoint index `k_wp` for H1 (starts at k = 1, advances whenever `(c - c0).u_fwd >= (k - 0.5) * ds`!)
    wp_k_cpu = [1 for _ in range(M)]
    halfway_advances = [0 for _ in range(M)]

    q_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    com_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    tgt_logs: list[list[np.ndarray]] = [[] for _ in range(M)]

    total_ticks = 500  # 20.0 full seconds continuous
    nq, nv = cpu_ref.model.nq, cpu_ref.model.nv
    w_h_list = [float(0.35 + 0.65 * (((h + 1) / float(H)) ** 2)) for h in range(H)]

    for t_tick in range(0, total_ticks, replan_every):
        q_np = np.zeros((M, nq), dtype=np.float32)
        v_np = np.zeros((M, nv), dtype=np.float32)
        a_np = np.zeros((M, A), dtype=np.float32)
        for m in range(M):
            ce = cpu_envs[m]
            q_np[m] = ce.data.qpos.astype(np.float32)
            v_np[m] = ce.data.qvel.astype(np.float32)
            a_np[m] = ce._smoothed_action.astype(np.float32)

        q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
        k_init_rep = torch.tensor(wp_k_cpu, dtype=torch.float32, device=device).repeat_interleave(S)

        with torch.no_grad():
            for pass_i, sig in enumerate((0.52, 0.18)):
                xfrc_gpu.zero_()
                gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
                base_u = U_inc.unsqueeze(1).expand(M, S, K_kn, A).clone()
                if pass_i == 0:
                    base_u[:, 1 : 1 + S // 6, :, :] = a_ready_knots.unsqueeze(1)
                noise = torch.randn((M, S, K_kn, A), device=device)
                sig_mat = torch.full((M, S, 1, 1), sig, device=device)
                sig_mat[:, S // 2 :, :, :] = 0.45 * sig
                U_cand = torch.clamp(base_u + sig_mat * noise, -1.0, 1.0)
                U_cand[:, 0, :, :] = U_inc
                if pass_i == 0:
                    U_cand[:, 1, :, :] = a_ready_knots

                actions_all = torch.einsum("hk,nska->nsha", B_basis, U_cand).reshape(N_tot, H, A)
                R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
                ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
                prev_u = a_rep.clone()

                com_start = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1).clone()
                com_start_h = com_start - ((com_start - c_ready_t) * n0_t).sum(dim=-1, keepdim=True) * n0_t
                k_cur = k_init_rep.clone()

                for h in range(H):
                    u_h = actions_all[:, h, :]
                    bad_h = fast_plan_step_unassisted(gpu_env, u_h)
                    # Note: universal_gpu_env / fast_plan_step_unassisted checks NaN/explosion; do not cap horizontal xy
                    ever_bad = ever_bad | bad_h

                    com_h = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    rel_c0 = com_h - c_ready_t
                    z_h = z_ready + (rel_c0 * n0_t).sum(dim=-1)
                    s_prog = (rel_c0 * u_fwd_t).sum(dim=-1)
                    s_lat = (rel_c0 * u_lat_t).sum(dim=-1)

                    Rb_h = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                    rot_err = 0.5 * torch.linalg.norm((Rb_h - R_ready_t).reshape(N_tot, 9), dim=-1)
                    j_err = torch.sqrt(torch.mean((gpu_env.qpos[:, j_start_q:] - q_jnt_ready_t) ** 2, dim=-1))
                    du_sq = torch.mean((u_h - prev_u) ** 2, dim=-1)
                    prev_u = u_h

                    # --- H1: Halfway-Advancing Ready-CoM Target (`50%` advance on real robot, zero arrival velocity brake!) ---
                    # Keep active carrot `k_init_rep` fixed inside the mental lookahead (preventing the goalpost-jump cliff
                    # paradox where advancing `k` inside `-||c - c*_k||` punishes crossing the 50% line by `-4.8 * ds/L`!).
                    c_star_h1 = c_ready_t + (k_init_rep * ds_rep).unsqueeze(-1) * u_fwd_t
                    d_h1_L = torch.linalg.norm(com_h - c_star_h1, dim=-1) / L
                    sr_h1 = (
                        -4.8 * torch.sqrt(d_h1_L * d_h1_L + 0.04 * 0.04)
                        + 2.0 * torch.exp(-d_h1_L / 0.14)
                        - 1.8 * rot_err
                        - 0.18 * j_err
                        - 0.010 * du_sq
                    )

                    # --- H2: Constant-Velocity Moving Ready-CoM Target `c*(t) = c_0 + (v* t) * u_0` ---
                    t_abs = float(t_tick + h + 1) * dt
                    c_star_h2 = c_ready_t + (vmps_rep * t_abs).unsqueeze(-1) * u_fwd_t
                    d_h2_L = torch.linalg.norm(com_h - c_star_h2, dim=-1) / L
                    sr_h2 = (
                        -4.8 * torch.sqrt(d_h2_L * d_h2_L + 0.05 * 0.05)
                        + 2.0 * torch.exp(-d_h2_L / 0.16)
                        - 1.8 * rot_err
                        - 0.12 * j_err
                        - 0.010 * du_sq
                    )

                    # --- Cumulative Horizon-Displacement Factor `r_disp` (shared by H3 & H4; zero 40ms v(t) brake!) ---
                    dt_h = float(h + 1) * dt
                    com_now_h = com_h - ((com_h - c_ready_t) * n0_t).sum(dim=-1, keepdim=True) * n0_t
                    disp_vec_h = com_now_h - com_start_h
                    disp_tgt_h = (vmps_rep * dt_h).unsqueeze(-1) * u_fwd_t
                    e_disp = torch.linalg.norm(disp_vec_h - disp_tgt_h, dim=-1) / (v0 * dt_h + 0.08 * L)
                    prog_frac = torch.clamp(((disp_vec_h * u_fwd_t).sum(dim=-1)) / torch.clamp(vmps_rep * dt_h, min=1e-4), 0.0, 1.15)
                    r_disp = torch.exp(-e_disp / 0.22) + 0.40 * prog_frac

                    # --- H3: `r_posture(z_ready, R_ready) * r_disp` (no `q_ready` joint lock -> arms/legs swing freely!) ---
                    dz_L = (z_h - z_ready) / L
                    r_posture = torch.exp(-(dz_L * dz_L) / (2.0 * 0.13 * 0.13)) * torch.exp(-(rot_err * rot_err) / (2.0 * 0.40 * 0.40))
                    low_pen = torch.clamp(0.62 * z_ready - z_h, min=0.0) / L
                    sr_h3 = 4.2 * (r_posture * r_disp) - 2.0 * low_pen - 0.010 * du_sq

                    # --- H4: Orientation-Free `High * Fast` (`(z_h / z_ready)^2 * r_disp`, torso/hips/arms 100% free!) ---
                    r_high = torch.clamp(z_h / max(z_ready, 1e-4), 0.0, 1.20) ** 2
                    sr_h4 = 4.2 * (r_high * r_disp) - 0.35 * (s_lat.abs() / L) - 0.010 * du_sq

                    sr = torch.where(is_h1, sr_h1, torch.where(is_h2, sr_h2, torch.where(is_h3, sr_h3, sr_h4)))
                    R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -80.0), w_h_list[h] * sr)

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
            cur_tick = t_tick + s_i
            for m, tk in enumerate(tasks):
                ce = cpu_envs[m]
                c_now = compute_com_cpu(ce, basis.body_ids, basis.body_masses_norm)
                if tk["heur_id"] == 0:
                    c_vis = ready["com0"] + (float(wp_k_cpu[m]) * tk["ds_m"]) * u_fwd
                else:
                    c_vis = ready["com0"] + (tk["v_mps"] * (cur_tick * dt)) * u_fwd

                q_logs[m].append(ce.data.qpos.astype(np.float32).copy())
                com_logs[m].append(c_now.astype(np.float32).copy())
                tgt_logs[m].append(c_vis.astype(np.float32).copy())

                ce.data.xfrc_applied[:] = 0.0
                ce.step(act_chunk[m, s_i].astype(np.float64))

                if tk["heur_id"] == 0:
                    c_after = compute_com_cpu(ce, basis.body_ids, basis.body_masses_norm)
                    s_p = float(np.dot(c_after - ready["com0"], u_fwd))
                    while s_p >= (float(wp_k_cpu[m]) - 0.5) * tk["ds_m"]:
                        wp_k_cpu[m] += 1
                        halfway_advances[m] += 1

        if (t_tick + n_exec) % 100 == 0 or (t_tick + n_exec) >= total_ticks:
            log(f"  [Branch 1.3 Shootout] tick {t_tick + n_exec:3d}/{total_ticks} | elapsed={time.perf_counter()-t0:.1f}s")

    records: list[dict[str, Any]] = []
    all_entries: list[dict[str, Any]] = []
    by_heur_entries: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    dur_s = (total_ticks - 1) * dt

    for m, tk in enumerate(tasks):
        qa = np.stack(q_logs[m], axis=0)
        ca = np.stack(com_logs[m], axis=0)
        ta = np.stack(tgt_logs[m], axis=0)

        disp = ca[-1].astype(np.float64) - ca[0].astype(np.float64)
        proj_m = float(np.dot(disp, u_fwd))
        lat_m = float(np.dot(disp, u_lat))
        v_proj = proj_m / max(dur_s, 1e-6)
        mid = len(ca) // 2
        v_h1 = float(np.dot(ca[mid].astype(np.float64) - ca[0].astype(np.float64), u_fwd)) / max(mid * dt, 1e-6)
        v_h2 = float(np.dot(ca[-1].astype(np.float64) - ca[mid].astype(np.float64), u_fwd)) / max((len(ca) - 1 - mid) * dt, 1e-6)
        min_z = float(np.min(ca[:, 2]))
        mean_z = float(np.mean(ca[:, 2]))
        end_z = float(np.mean(ca[-25:, 2]))
        upright_all_20s = bool(min_z >= 0.60 * z_ready and end_z >= 0.68 * z_ready)

        rec = {
            "task_id": m,
            "heur_id": tk["heur_id"],
            "heur_name": tk["heur_name"],
            "froude_label": tk["froude_label"],
            "target_v_froude": tk["v_froude"],
            "target_v_mps": round(tk["v_mps"], 3),
            "duration_s": round(dur_s, 2),
            "proj_dist_m": round(proj_m, 3),
            "lat_drift_m": round(lat_m, 3),
            "v_proj_mps": round(v_proj, 3),
            "achieved_froude": round(v_proj / v0, 4),
            "v_half1_mps": round(v_h1, 3),
            "v_half2_mps": round(v_h2, 3),
            "min_com_z_m": round(min_z, 3),
            "mean_com_z_m": round(mean_z, 3),
            "end_com_z_m": round(end_z, 3),
            "upright_all_20s": upright_all_20s,
            "halfway_advances": int(halfway_advances[m]) if tk["heur_id"] == 0 else None,
        }
        records.append(rec)
        tag = "UPRIGHT_20s" if upright_all_20s else ("ELEV_STRIDE" if mean_z >= 0.36 else "LOW/FELL")
        log(
            f"  [{m:02d} | {tk['heur_name']:19s} | {tk['froude_label']} ({tk['v_mps']:.2f}m/s)] -> "
            f"actual={v_proj:+.2f}m/s ({proj_m:+.2f}m, h1={v_h1:+.2f}->h2={v_h2:+.2f}) | "
            f"meanZ={mean_z:.2f}m minZ={min_z:.2f}m endZ={end_z:.2f}m [{tag}]"
        )
        ent = {
            "id": len(by_heur_entries[tk["heur_id"]]),
            "qpos": qa,
            "pt": ca,
            "tgt": ta,
            "show_target": (tk["heur_id"] in (0, 1)),
            "category": tk["heur_name"],
            "title": (
                f"[{tk['heur_name']} | v*={tk['v_mps']:.2f}m/s ({tk['froude_label']})]"
                f" -> v={v_proj:.2f}m/s ({proj_m:+.2f}m/20s) | meanZ={mean_z:.2f}m minZ={min_z:.2f}m [{tag}]"
            ),
            "subtitle": f"h1={v_h1:.2f}->h2={v_h2:.2f}m/s | lat={lat_m:+.2f}m | 0 training, 0 teleports, pain/fatigue/noise=OFF",
            "steps": len(qa),
        }
        by_heur_entries[tk["heur_id"]].append(ent)
        all_entries.append({**ent, "id": m})

    # Save 1 dedicated simulator file per evaluated heuristic + merge if `--only-h1`
    for h_id, _, h_npz in active_heuristics:
        save_playable_bundle_atomic(OUT_DIR / h_npz, robot, by_heur_entries[h_id])

    if args.only_h1 and (OUT_DIR / "HEURISTIC_SHOOTOUT_REPORT.json").is_file():
        old_rep = json.loads((OUT_DIR / "HEURISTIC_SHOOTOUT_REPORT.json").read_text(encoding="utf-8"))
        kept_recs = [r for r in old_rep["records"] if int(r["heur_id"]) != 0]
        records = sorted(records + kept_recs, key=lambda r: int(r["task_id"]))

        old_b = np.load(OUT_DIR / "all_four_heuristics_16runs.npz", allow_pickle=False)
        old_meta = json.loads(str(old_b["metadata_json"]))
        merged_entries = list(all_entries)
        for om in old_meta:
            oid = int(om["id"])
            if oid >= 4:
                merged_entries.append({
                    "id": oid,
                    "qpos": old_b[om["key"]],
                    "pt": old_b[om["pt_key"]],
                    "tgt": old_b[om["target_key"]],
                    "show_target": (oid < 8),
                    "category": om["category"],
                    "title": om["title"],
                    "subtitle": om["subtitle"],
                    "steps": int(om["steps"]),
                })
        merged_entries.sort(key=lambda e: int(e["id"]))
        all_entries = merged_entries

    save_playable_bundle_atomic(OUT_DIR / "all_four_heuristics_16runs.npz", robot, all_entries)

    render_shootout_chart(records, v0, z_ready, OUT_DIR / "visual_heuristic_shootout_chart.png")
    render_shootout_filmstrip(cpu_ref.model, all_entries, u_fwd, dt, OUT_DIR / "visual_heuristic_shootout_filmstrip.png")

    rep_payload = {
        "robot": robot,
        "L_span_m": round(L, 4),
        "v0_mps": round(v0, 4),
        "ready_posture": ready["source_label"],
        "ready_com_z_m": round(z_ready, 4),
        "direction": "+e1_horiz (0 deg chest-forward in Ready bolted basis)",
        "speeds_froude": [fr for _, fr in FROUDE_LADDER],
        "speeds_mps": [round(fr * v0, 3) for _, fr in FROUDE_LADDER],
        "elapsed_wall_s": round(time.perf_counter() - t0, 2),
        "records": records,
    }
    (OUT_DIR / "HEURISTIC_SHOOTOUT_REPORT.json").write_text(json.dumps(rep_payload, indent=2), encoding="utf-8")
    log(f"[BRANCH 1.3 SHOOTOUT COMPLETE] Saved 4 heuristic .npz files + report in {rep_payload['elapsed_wall_s']:.1f}s")

    for ce in cpu_envs:
        ce.close()
    cpu_ref.close()


if __name__ == "__main__":
    main()
