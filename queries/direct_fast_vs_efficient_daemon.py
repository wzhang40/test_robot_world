"""Stoppable Daemon: Causal Library-Free `A -> (x_B, y_B) + brief stop -> random (x_C, y_C)` (`MOST_EFFICIENT` vs `FASTEST`).

Experimental Setup (Aligned & Audited per `AGENTS.md` — Zero `core/` Edits, Zero Saved Pose Library in Objective):
  1. **Fixed Standing Start `A`:**
     - Both `MOST_EFFICIENT` and `FASTEST` start from the exact same upright zero-pain standing state `A`
       to cleanly isolate the physical effect of energy efficiency (`CoT`) vs minimum time on the walking gait.
  2. **2D Ground CoM Targets `(x_B, y_B)` and `(x_C, y_C)` with Height `z` Completely Free & Zero Pose Library:**
     - Neither `B` nor `C` prescribes CoM height `z`, facing yaw, joint angles, or any `hold_pool` library match.
     - Readiness at `B` emerges purely causally: the robot must walk to `(x_B, y_B)`, hold a brief calm stop (`0.24 s`)
       while surviving motor noise + local pain/fatigue + an external horizontal push attack, and then immediately
       move to a **newly revealed random next ground location `(x_C, y_C)`** and stop there.
  3. **Non-Anticipative 4-Branch Scenario-Tree GPU Spline Rollout (`128 Trunks x 4 Directional Leaves = 512 Lanes/Probe`):**
     - Before `C` is revealed, shared trunk knots `U_trunk` cannot peek at the hidden true `C`; once a simulated rollout
       completes the brief stop at `B`, its 4 leaf branches `U_leaf[0..3]` test launching toward 4 orthogonal directions
       `(+t1, -t1, +t2, -t2)`, rewarding whatever end gesture at `B` launches best across unknown next moves!
     - Uses monotonic mission distance-to-go `D_rem` so transitioning from Stage 1 (`B`) to Stage 2 (`C`) has zero cliff.
  4. **Daemon-Safe & Stoppable Anytime:**
     - Writes PID to `<out_dir>/RUNNING.pid`, handles `SIGTERM`/`SIGINT` & `<out_dir>/STOP`, and saves `60 FPS` playable
       `.npz`, `EGL` multi-frame filmstrips (showing both `B` and `C`), and `FAST_VS_EFFICIENT_REPORT.json` every round.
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
import torch.nn.functional as F
import warp as wp

from core.axes_and_biology import (
    BoltedLocalInertiaBasis,
    DimensionlessBiologyEngine,
    derive_bolted_local_inertia_basis,
)
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import (
    introspect_morphology,
    make_spline_basis,
    measure_body_scale,
    shift_spline_knots_batch,
)
from core.universal_gpu_env import UniversalMjWarpEnv


_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"[SIGNAL {signum}] Graceful stop requested — finishing current step and saving cleanly.")


def atomic_json_write(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def pick_initial_standing_state_A(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    bio: DimensionlessBiologyEngine,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    q_home: np.ndarray,
    ckpt_path: Path | None,
) -> dict[str, Any]:
    """Select one fixed, zero-pain standing initial condition `A` (used ONLY as t=0 initial state, NEVER in reward!)."""
    sc = bio.scales
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]
    has_surf = bool(ws_frame.get("has_surface", True))

    candidates: list[dict[str, Any]] = []
    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for idx_h, h in enumerate(ck.get("hold_pool", [])):
            qh = np.asarray(h.get("q_hold", h.get("q")), dtype=np.float32).copy()
            vh = np.asarray(h.get("v_hold", h.get("v")), dtype=np.float32).copy()
            ah = np.asarray(h.get("a_hold", h.get("a")), dtype=np.float32).copy()
            if qh.shape[0] != cpu_env.model.nq:
                continue
            for j in range(cpu_env.model.njnt):
                if int(cpu_env.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qa = int(cpu_env.model.jnt_qposadr[j])
                    qh[qa : qa + 2] = 0.0
                    break
            sync_cpu_state(cpu_env, qh, vh, ah)
            fat = np.zeros(bio.A, dtype=np.float32)
            imp = np.zeros(bio.A, dtype=np.float32)
            max_fp, sum_tp, max_vb = 0.0, 0.0, 0.0
            pg = cpu_env.data.geom_xpos[phys_gids].copy()
            ok = True
            for _ in range(20):
                ud = bio.degrade_action_cpu(ah, fat, imp)
                cpu_env.step(ud.astype(np.float64))
                if not np.all(np.isfinite(cpu_env.data.qpos)):
                    ok = False
                    break
                ng = cpu_env.data.geom_xpos[phys_gids].copy()
                vb = float(np.sqrt(np.mean(np.sum(((ng - pg) / sc.dt) ** 2, axis=-1))))
                pg = ng
                max_vb = max(max_vb, vb)
                fat, imp, tp, fp, _ = bio.step_biology_cpu(cpu_env.data, fat, imp)
                max_fp = max(max_fp, fp)
                sum_tp += tp
            if not ok or max_fp > 0.02 or (sum_tp / 20.0) > 0.15 or max_vb > 0.12 * sc.v0:
                continue
            g_end = cpu_env.data.geom_xpos[phys_gids]
            g_proj = (g_end - origin[None, :]) @ n0
            intr_h = float(np.mean(g_proj) - np.min(g_proj)) if has_surf else float(0.5 * (np.max(g_proj) - np.min(g_proj)))
            com = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            com_h = float(np.dot(com - origin, n0))
            candidates.append({
                "label": f"Pool#{idx_h:03d}_{h.get('g_name', 'geom')}",
                "q": cpu_env.data.qpos.astype(np.float32).copy(),
                "v": cpu_env.data.qvel.astype(np.float32).copy(),
                "a": cpu_env._smoothed_action.astype(np.float32).copy(),
                "com": com.copy(),
                "com_h": com_h,
                "R0": basis.body_rot_world_cpu(cpu_env.data).copy(),
                "score": intr_h / sc.L,
            })

    if candidates:
        candidates.sort(key=lambda c: c["score"], reverse=True)
        top_k = candidates[: max(1, min(8, len(candidates)))]
        return top_k[min(2, len(top_k) - 1)]

    sync_cpu_state(cpu_env, q_home, np.zeros(cpu_env.model.nv, dtype=np.float32), bio.u_neutral)
    com = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    return {
        "label": "Node0_Home",
        "q": q_home.copy(),
        "v": np.zeros(cpu_env.model.nv, dtype=np.float32),
        "a": bio.u_neutral.copy(),
        "com": com.copy(),
        "com_h": float(np.dot(com - origin, n0)),
        "R0": basis.body_rot_world_cpu(cpu_env.data).copy(),
        "score": 0.0,
    }


def build_mass_proportional_push_forces_gpu(
    basis: BoltedLocalInertiaBasis,
    impulse_v0: float,
    n_push_ticks: int,
    M_tot: float,
    v0: float,
    dt: float,
    angles_rad: torch.Tensor,
    t1_t: torch.Tensor,
    t2_t: torch.Tensor,
) -> torch.Tensor:
    """Distribute horizontal impulse `impulse_v0 * M * v0` across rigid bodies proportional to mass `(N, B_ext, 3)`."""
    dev = angles_rad.device
    b_w = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=dev).view(1, -1, 1)
    f_tot_mag = (impulse_v0 * M_tot * v0) / (float(n_push_ticks) * dt)
    dir_vec = torch.cos(angles_rad).unsqueeze(-1) * t1_t.view(1, 3) + torch.sin(angles_rad).unsqueeze(-1) * t2_t.view(1, 3)
    return f_tot_mag * b_w * dir_vec.unsqueeze(1)


def render_two_stage_filmstrip_row(
    model: mujoco.MjModel,
    basis: BoltedLocalInertiaBasis,
    qpos_seq: np.ndarray,
    xy_B: np.ndarray,
    xy_C: np.ndarray,
    switch_tick: int,
    h_pillar: float,
    L: float,
    dt: float,
    title_text: str,
    n_frames: int = 8,
    tile_w: int = 230,
    tile_h: int = 180,
) -> Image.Image:
    """Render 8 frames across `A -> B (green pillar) + stop -> C (gold/orange pillar) + stop`."""
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.65 * L
    cam.elevation = -21.0
    cam.azimuth = 128.0

    T = len(qpos_seq)
    # Include frames before B, at the exact B->C switch/stop moment, and arriving at C!
    sw = int(np.clip(switch_tick, 2, max(T - 3, 2)))
    idxs = np.unique(
        np.concatenate([
            np.linspace(0, sw, 5).round().astype(int),
            np.linspace(sw, T - 1, 4).round().astype(int),
        ])
    )
    if len(idxs) < n_frames:
        idxs = np.linspace(0, max(T - 1, 0), n_frames).round().astype(int)
    else:
        idxs = idxs[:n_frames]

    header_h = 26
    bg_hdr = (18, 46, 34) if "MOST_EFFICIENT" in title_text else (52, 26, 22)
    row_img = Image.new("RGB", (tile_w * len(idxs), tile_h + header_h), bg_hdr)
    draw = ImageDraw.Draw(row_img)
    draw.text((8, 6), title_text[:188], fill=(242, 247, 255))

    data.qpos[:] = qpos_seq[0].astype(np.float64)
    mujoco.mj_forward(model, data)
    com0 = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)

    for col, fi in enumerate(idxs):
        data.qpos[:] = qpos_seq[fi].astype(np.float64)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        cam.lookat[:] = [float(com[0]), float(com[1]), max(float(com[2]), 0.28 * L)]
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene
        if scn.ngeom + 4 < scn.maxgeom:
            # Start A footprint (Blue disc)
            g_a = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_a, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.035 * L, 0.0, 0.0], dtype=np.float64),
                np.array([com0[0], com0[1], 0.03 * L], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(),
                np.array([0.25, 0.55, 1.0, 0.70], dtype=np.float32),
            )
            scn.ngeom += 1
            # Waypoint B 2D Ground Pillar (Green cylinder — height z is FREE!)
            g_b = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_b, mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([0.055 * L, 0.5 * h_pillar, 0.0], dtype=np.float64),
                np.array([float(xy_B[0]), float(xy_B[1]), 0.5 * h_pillar], dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(),
                np.array([0.15, 0.95, 0.45, 0.42 if fi <= sw else 0.22], dtype=np.float32),
            )
            scn.ngeom += 1
            # Revealed Next Target C 2D Ground Pillar (Gold/Orange cylinder once fi >= sw)
            if fi >= sw:
                g_c = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_c, mujoco.mjtGeom.mjGEOM_CYLINDER,
                    np.array([0.055 * L, 0.5 * h_pillar, 0.0], dtype=np.float64),
                    np.array([float(xy_C[0]), float(xy_C[1]), 0.5 * h_pillar], dtype=np.float64),
                    np.eye(3, dtype=np.float64).ravel(),
                    np.array([1.0, 0.65, 0.12, 0.48], dtype=np.float32),
                )
                scn.ngeom += 1

        tile = Image.fromarray(renderer.render())
        td = ImageDraw.Draw(tile)
        stg = "A->B" if fi < sw else ("@B->C!" if fi == sw else "B->C")
        d_act = float(np.linalg.norm(com[:2] - (xy_B if fi < sw else xy_C)))
        td.text(
            (5, tile_h - 18),
            f"{stg} {fi*dt:.2f}s | d={d_act:.2f}m | z={com[2]:.2f}m",
            fill=(255, 235, 160) if fi != sw else (130, 255, 165),
        )
        row_img.paste(tile, (col * tile_w, header_h))

    renderer.close()
    return row_img


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Causal Library-Free A -> (x_B, y_B) + stop -> random (x_C, y_C): Efficient vs Fast.")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/latest.pt")
    ap.add_argument("--out-dir", type=str, default="runs/humanoid_neck/fast_vs_efficient")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--total-ticks", type=int, default=156, help="6.24s continuous causal A -> B(stop+push) -> random C(stop)")
    ap.add_argument("--motor-noise", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    t_wall0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "RUNNING.pid"
    stop_file = out_dir / "STOP"
    if stop_file.exists():
        stop_file.unlink()
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        frame_skip = 10
        action_smoothing = 0.45
        N_tot = int(args.num_envs)
        M = 16
        S = N_tot // M
        K_br = 4
        S_tr = S // K_br
        assert M * S_tr * K_br == N_tot

        gpu_env = UniversalMjWarpEnv(
            robot=args.robot, num_envs=N_tot, frame_skip=frame_skip,
            action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
        )
        morph = introspect_morphology(gpu_env)
        phys_gids, _ = extract_phys_geoms(gpu_env, morph)
        phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)

        cpu_env = BlindRobotEnv(
            robot=args.robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        cpu_env.reset(seed=0)
        dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
        scale = measure_body_scale(gpu_env, morph, args.robot, dt)
        L = float(scale.L_span)

        basis = derive_bolted_local_inertia_basis(cpu_env.model, gpu_env._ext_body_ids)
        bio = DimensionlessBiologyEngine.from_robot(args.robot, cpu_env, basis, L, dt)
        sc = bio.scales
        gt_bio = bio.get_gpu_tensors(device)

        for _ in range(25):
            cpu_env.step(bio.u_neutral.astype(np.float64))
        q_home = cpu_env.data.qpos.astype(np.float32).copy()
        ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
        n0, origin = ws_frame["n0"], ws_frame["origin"]
        t1, t2 = ws_frame["t1"], ws_frame["t2"]

        ckpt_p = Path(args.checkpoint)
        if not ckpt_p.is_file():
            alt = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
            if alt.is_file() and args.robot == "humanoid_neck":
                ckpt_p = alt

        start_A = pick_initial_standing_state_A(cpu_env, basis, bio, phys_gids, ws_frame, q_home, ckpt_p)
        h_start = float(start_A["com_h"])
        R_start = start_A["R0"]

        log(
            f"[DAEMON PID={os.getpid()}] Fixed standing start A={start_A['label']} (z_0={h_start:.3f}m, L={L:.3f}m, v0={sc.v0:.2f}m/s) | "
            f"Stop anytime: kill $(cat {pid_file})"
        )

        # Horizontal labeling axes aligned with initial standing attitude `R_start`
        e1_h = R_start[:, 0] - float(np.dot(R_start[:, 0], n0)) * n0
        if float(np.linalg.norm(e1_h)) < 0.25:
            e1_h = R_start[:, 2] - float(np.dot(R_start[:, 2], n0)) * n0
        if float(np.linalg.norm(e1_h)) < 0.25:
            e1_h = t1.copy()
        d_fwd = e1_h / max(float(np.linalg.norm(e1_h)), 1e-8)
        d_left = np.cross(n0, d_fwd)
        d_left /= max(float(np.linalg.norm(d_left)), 1e-8)
        d_diag_fl = (d_fwd + d_left) / math.sqrt(2.0)
        d_diag_fr = (d_fwd - d_left) / math.sqrt(2.0)
        d_diag_bl = (-d_fwd + d_left) / math.sqrt(2.0)

        sync_cpu_state(cpu_env, start_A["q"], start_A["v"], start_A["a"])
        c0 = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        c0_rel = c0 - origin
        c0_h = c0_rel - float(np.dot(c0_rel, n0)) * n0

        # 8 Scenarios x 2 Regimes (`MOST_EFFICIENT` vs `FASTEST`) = 16 parallel probes.
        # Note: `theta_C` is strictly HIDDEN from the planner until the robot completes its brief stop at `B`!
        rng_scen = np.random.default_rng(args.seed)
        dist_BC_L = 1.20
        scenario_specs = [
            ("Ahead_1.4L", d_fwd, 1.40),
            ("Ahead_2.0L", d_fwd, 2.00),
            ("Left_1.4L", d_left, 1.40),
            ("Right_1.4L", -d_left, 1.40),
            ("Behind_1.4L", -d_fwd, 1.40),
            ("DiagFwdL_1.6L", d_diag_fl, 1.60),
            ("DiagFwdR_1.6L", d_diag_fr, 1.60),
            ("DiagBackL_1.5L", d_diag_bl, 1.50),
        ]
        probes: list[dict[str, Any]] = []
        for s_idx, (t_tag, d_vec, dist_AB_L) in enumerate(scenario_specs):
            p_horiz_B = origin + c0_h + (dist_AB_L * L) * d_vec
            theta_C = float(rng_scen.uniform(-math.pi, math.pi))
            d_C = math.cos(theta_C) * d_fwd + math.sin(theta_C) * d_left
            p_horiz_C = p_horiz_B + (dist_BC_L * L) * d_C
            c_deg = round(math.degrees(theta_C), 1)
            for mode in ("MOST_EFFICIENT", "FASTEST"):
                probes.append({
                    "pair_id": s_idx,
                    "target_tag": t_tag,
                    "mode": mode,
                    "name": f"{t_tag}__{mode}",
                    "dist_AB_L": dist_AB_L,
                    "dist_BC_L": dist_BC_L,
                    "hidden_C_angle_deg": c_deg,
                    "p_horiz_B": p_horiz_B.astype(np.float32),
                    "p_horiz_C_true": p_horiz_C.astype(np.float32),
                })
        assert len(probes) == M

        # 4 orthogonal scenario-tree branch directions around `B` used BEFORE true `C` is revealed!
        branch_dirs_np = np.stack([d_fwd, -d_fwd, d_left, -d_left], axis=0).astype(np.float32)  # (4, 3)
        pB_m_gpu = torch.as_tensor(np.stack([p["p_horiz_B"] for p in probes]), dtype=torch.float32, device=device)  # (M, 3)
        pB_rep_gpu = pB_m_gpu.repeat_interleave(S, dim=0)  # (N_tot, 3)
        pC_true_m_gpu = torch.as_tensor(np.stack([p["p_horiz_C_true"] for p in probes]), dtype=torch.float32, device=device)
        branch_offs_gpu = (dist_BC_L * L) * torch.as_tensor(branch_dirs_np, dtype=torch.float32, device=device)  # (4, 3)
        # Imaginary branch C targets `(M, S_tr, K_br, 3)` -> `(N_tot, 3)` when C is NOT yet revealed
        pC_branches_gpu = (pB_m_gpu[:, None, None, :] + branch_offs_gpu[None, None, :, :]).expand(M, S_tr, K_br, 3).reshape(N_tot, 3)

        is_fast_gpu = torch.tensor([p["mode"] == "FASTEST" for p in probes], dtype=torch.bool, device=device).repeat_interleave(S)

        # Lookahead horizon H = 28 ticks (1.12s), K = 7 knots = 4 Non-Anticipative Trunk Knots + 3 Branch Leaf Knots
        H = 28
        K, K_tr, K_lf = 7, 4, 3
        assert K_tr + K_lf == K
        B_basis = make_spline_basis(H, K, device)
        h_weights = [float(0.35 + 0.65 * (((h + 1.0) / float(H)) ** 2) + (1.8 if h == H - 1 else 0.0)) for h in range(H)]

        T_tot = int(args.total_ticks)
        N_stop_ticks = 6          # 0.24s brief calm stop required at B
        stop_rad_dl = 0.15        # within 0.15 L (~18 cm) of (x_B, y_B)
        stop_spd_dl = 0.22        # whole-body RMS speed <= 0.22 v_0 (~0.75 m/s) during brief stop
        max_stage1_tick = min(100, max(2, int(round(0.64 * T_tot))))  # C reveals by 64% of rollout even if a probe dawdled

        ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
        xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        qfrc_gpu = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
        geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
        xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)

        b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
        b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
        n0_t = torch.tensor(n0, dtype=torch.float32, device=device)
        t1_t = torch.tensor(t1, dtype=torch.float32, device=device)
        t2_t = torch.tensor(t2, dtype=torch.float32, device=device)
        orig_t = torch.tensor(origin, dtype=torch.float32, device=device)

        replan_step = 2
        best_u_seqs: list[np.ndarray | None] = [None] * M
        best_scores = np.full(M, -1e9, dtype=np.float64)
        best_records: list[dict[str, Any] | None] = [None] * M
        best_q_seqs: list[np.ndarray | None] = [None] * M
        best_c_seqs: list[np.ndarray | None] = [None] * M

        for rnd in range(1, int(args.rounds) + 1):
            if _STOP_REQUESTED or stop_file.exists():
                break
            t_r0 = time.perf_counter()
            torch.manual_seed(args.seed + rnd * 131)
            rng_r = np.random.default_rng(args.seed + rnd * 131)

            cpu_envs = [
                BlindRobotEnv(
                    robot=args.robot, max_steps=0, frame_skip=frame_skip,
                    action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
                )
                for _ in range(M)
            ]
            fat_m = np.zeros((M, bio.A), dtype=np.float32)
            imp_m = np.zeros((M, bio.A), dtype=np.float32)
            for m in range(M):
                cpu_envs[m].reset(seed=0)
                sync_cpu_state(cpu_envs[m], start_A["q"], start_A["v"], start_A["a"])

            # Causal episode state per probe `m` (strictly non-anticipative!)
            stage_m = np.zeros(M, dtype=np.int64)      # 0 = Stage 1 (A -> B + stop), 1 = Stage 2 (C revealed!)
            hold_cnt_m = np.zeros(M, dtype=np.int64)   # consecutive calm-stop ticks accumulated inside B
            b_pushed_m = np.zeros(M, dtype=bool)       # whether the stop-at-B push disturbance has triggered
            b_push_rem_m = np.zeros(M, dtype=np.int64) # remaining ticks (out of 3) of the stop-at-B push
            switch_tick_m = np.full(M, max_stage1_tick, dtype=np.int64)

            # Paired identical push vectors for (MOST_EFFICIENT, FASTEST) on each scenario `mp`:
            # 1) Mid-walk push at tick 22..24 (`0.16 v_0`), 2) Stop-at-B push (`0.20 v_0`) triggered upon reaching B!
            atk_b_weights = basis.body_masses_norm.copy()
            walk_push_vecs = np.zeros((M, 3), dtype=np.float64)
            stopB_push_vecs = np.zeros((M, 3), dtype=np.float64)
            for mp in range(M // 2):
                a1 = float(rng_r.uniform(-math.pi, math.pi))
                a2 = float(rng_r.uniform(-math.pi, math.pi))
                f1 = ((0.16 * sc.M * sc.v0) / (3.0 * dt)) * (math.cos(a1) * t1 + math.sin(a1) * t2)
                f2 = ((0.20 * sc.M * sc.v0) / (3.0 * dt)) * (math.cos(a2) * t1 + math.sin(a2) * t2)
                walk_push_vecs[2 * mp] = walk_push_vecs[2 * mp + 1] = f1
                stopB_push_vecs[2 * mp] = stopB_push_vecs[2 * mp + 1] = f2

            u_init_t = torch.as_tensor(start_A["a"], dtype=torch.float32, device=device)
            U_trunk = u_init_t.view(1, 1, -1).repeat(M, K_tr, 1)
            U_leaf = u_init_t.view(1, 1, 1, -1).repeat(M, K_br, K_lf, 1)

            u_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
            knot_idx_np = np.linspace(0, H - 1, K).round().astype(int)
            nq, nv, A = cpu_env.model.nq, cpu_env.model.nv, bio.A
            prev_g_cpu = [cpu_envs[m].data.geom_xpos[phys_gids].copy() for m in range(M)]

            for t_tick in range(0, T_tot, replan_step):
                if _STOP_REQUESTED or stop_file.exists():
                    break
                q_np = np.zeros((M, nq), dtype=np.float32)
                v_np = np.zeros((M, nv), dtype=np.float32)
                a_np = np.zeros((M, A), dtype=np.float32)
                for m in range(M):
                    ce = cpu_envs[m]
                    q_np[m] = ce.data.qpos.astype(np.float32)
                    v_np[m] = ce.data.qvel.astype(np.float32)
                    a_np[m] = ce._smoothed_action.astype(np.float32)

                U_prev_warm: torch.Tensor | None = None
                if rnd > 1 and all(bu is not None for bu in best_u_seqs):
                    w_knots = np.zeros((M, K, A), dtype=np.float32)
                    for m in range(M):
                        bu = best_u_seqs[m]
                        assert bu is not None
                        idxs_w = np.clip(t_tick + knot_idx_np, 0, len(bu) - 1)
                        w_knots[m] = bu[idxs_w]
                    U_prev_warm = torch.as_tensor(w_knots, device=device)

                q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
                v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
                a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
                fat_rep0 = torch.as_tensor(fat_m, device=device).repeat_interleave(S, dim=0)
                imp_rep0 = torch.as_tensor(imp_m, device=device).repeat_interleave(S, dim=0)

                stage_rep0 = torch.as_tensor(stage_m, dtype=torch.long, device=device).repeat_interleave(S)
                hold_rep0 = torch.as_tensor(hold_cnt_m, dtype=torch.long, device=device).repeat_interleave(S)
                # Causal target C inside lookahead:
                # - If `stage_m[m] == 1` (stop at B already completed!), true `p_horiz_C_true` IS known and used by all S lanes!
                # - If `stage_m[m] == 0` (before stopping at B!), true `C` is HIDDEN — each of the 4 leaf branches uses its own orthogonal `pC_branches_gpu`!
                c_known_mask = (stage_rep0 == 1).unsqueeze(-1)
                pC_lookahead_gpu = torch.where(c_known_mask, pC_true_m_gpu.repeat_interleave(S, dim=0), pC_branches_gpu)

                sigmas = (0.72, 0.38, 0.16) if (t_tick == 0 and rnd == 1) else (0.40, 0.18, 0.07)
                m_noise = float(args.motor_noise)

                for sig in sigmas:
                    xfrc_gpu.zero_()
                    gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)

                    # Sample shared non-anticipative Trunks `(M, S_tr, 1, K_tr, A)` + 4 directional Leaves `(M, S_tr, K_br, K_lf, A)`
                    U_cand_tr = torch.clamp(
                        U_trunk[:, None, None, :, :] + sig * torch.randn((M, S_tr, 1, K_tr, A), device=device), -1.0, 1.0
                    )
                    U_cand_tr[:, 0, 0, :, :] = U_trunk
                    U_cand_lf = torch.clamp(
                        U_leaf[:, None, :, :, :] + sig * torch.randn((M, S_tr, K_br, K_lf, A), device=device), -1.0, 1.0
                    )
                    U_cand_lf[:, 0, :, :, :] = U_leaf

                    if U_prev_warm is not None:
                        nw = S_tr // 4
                        U_cand_tr[:, 1 : 1 + nw, 0, :, :] = torch.clamp(
                            U_prev_warm[:, None, :K_tr, :] + (0.5 * sig) * torch.randn((M, nw, K_tr, A), device=device), -1.0, 1.0
                        )
                        U_cand_tr[:, 1, 0, :, :] = U_prev_warm[:, :K_tr, :]
                        U_cand_lf[:, 1 : 1 + nw, :, :, :] = torch.clamp(
                            U_prev_warm[:, None, None, K_tr:, :] + (0.5 * sig) * torch.randn((M, nw, K_br, K_lf, A), device=device), -1.0, 1.0
                        )
                        U_cand_lf[:, 1, :, :, :] = U_prev_warm[:, None, K_tr:, :]

                    U_cand = torch.cat([U_cand_tr.expand(M, S_tr, K_br, K_tr, A), U_cand_lf], dim=3)  # (M, S_tr, K_br, K, A)
                    actions_all = torch.einsum("hk,nka->nha", B_basis, U_cand.reshape(N_tot, K, A))

                    R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
                    ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
                    fat_c = fat_rep0.clone()
                    imp_c = imp_rep0.clone()
                    stg_c = stage_rep0.clone()
                    hld_c = hold_rep0.clone()
                    prev_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :].clone(), nan=0.0)
                    prev_u = a_rep.clone()

                    # Initial mission distance-to-go `D_rem_0` for exact horizon Cost-of-Transport `CoT_H`
                    com0_g = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    com0_rel = com0_g - orig_t.view(1, 3)
                    com0_h = orig_t.view(1, 3) + (com0_rel - (com0_rel * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3))
                    d0_B = torch.linalg.norm(com0_h - pB_rep_gpu, dim=-1) / L
                    d0_C = torch.linalg.norm(com0_h - pC_lookahead_gpu, dim=-1) / L
                    D_rem_0 = torch.where(
                        stg_c == 0,
                        d0_B + 0.25 * (1.0 - hld_c.float() / float(N_stop_ticks)) + dist_BC_L,
                        d0_C,
                    )
                    e_accum_dl = torch.zeros(N_tot, dtype=torch.float32, device=device)

                    ang_in = torch.empty(N_tot, device=device).uniform_(-math.pi, math.pi)
                    f_micro_bodies = build_mass_proportional_push_forces_gpu(
                        basis, 0.14, 2, sc.M, sc.v0, dt, ang_in, t1_t, t2_t
                    )

                    for h in range(H):
                        u_plan = actions_all[:, h, :]
                        u_noisy = torch.clamp(u_plan + m_noise * torch.randn_like(u_plan), -1.0, 1.0)
                        u_deg = bio.degrade_action_gpu(u_noisy, fat_c, imp_c)

                        xfrc_gpu.zero_()
                        if h in (H // 2, H // 2 + 1):
                            xfrc_gpu[:, b_ids_gpu, :3] = f_micro_bodies

                        bad_env = fast_plan_step_unassisted(gpu_env, u_deg)
                        xfrc_gpu.zero_()
                        fat_c, imp_c, tp_h, fp_h, eff_h = bio.step_biology_gpu(gpu_env, qfrc_gpu, fat_c, imp_c)

                        tau_act = torch.nan_to_num(qfrc_gpu[:, gt_bio["dadr"]], nan=0.0)
                        qd_act = torch.nan_to_num(gpu_env.qvel[:, gt_bio["dadr"]], nan=0.0)
                        mech_pow_dl = (tau_act.abs() * qd_act.abs()).sum(dim=-1) / max(sc.F0 * sc.v0, 1e-6)
                        du_sq = ((u_plan - prev_u) ** 2).mean(dim=-1)
                        e_rate_dl = mech_pow_dl + 0.35 * eff_h + 0.18 * du_sq
                        e_accum_dl = e_accum_dl + e_rate_dl * (dt / sc.tau0)

                        cur_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                        com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                        v_body_dl = torch.sqrt(torch.mean(torch.sum(((cur_all_g - prev_all_g) / dt) ** 2, dim=-1), dim=-1)) / sc.v0
                        prev_all_g = cur_all_g.clone()
                        prev_u = u_plan

                        bad_h = bad_env | (fp_h > bio.crit_fragile_pain) | (tp_h > bio.crit_tot_pain) | (v_body_dl > 6.5)
                        ever_bad = ever_bad | bad_h

                        # Pure 2D Horizontal CoM Distances (height `z` is 100% FREE; ZERO saved pose library!)
                        com_rel = com_now - orig_t.view(1, 3)
                        com_horiz = orig_t.view(1, 3) + (com_rel - (com_rel * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3))
                        d_B_dl = torch.linalg.norm(com_horiz - pB_rep_gpu, dim=-1) / L
                        d_C_dl = torch.linalg.norm(com_horiz - pC_lookahead_gpu, dim=-1) / L

                        # Advance simulated brief-stop counter at B (`stg_c == 0` -> `stg_c == 1`)
                        in_B_stop = (stg_c == 0) & (d_B_dl <= stop_rad_dl) & (v_body_dl <= stop_spd_dl)
                        hld_c = torch.where(stg_c == 0, torch.where(in_B_stop, hld_c + 1, torch.clamp(hld_c - 1, min=0)), hld_c)
                        just_finished_B = (stg_c == 0) & ((hld_c >= N_stop_ticks) | ((t_tick + h + 1) >= max_stage1_tick))
                        earned_B_stop = (stg_c == 0) & (hld_c >= N_stop_ticks)
                        stg_c = torch.where(just_finished_B, torch.ones_like(stg_c), stg_c)

                        # Monotonic Mission Distance-To-Go `D_rem_h` (zero cliff when switching B -> C!)
                        D_rem_h = torch.where(
                            stg_c == 0,
                            d_B_dl + 0.25 * (1.0 - hld_c.float() / float(N_stop_ticks)) + dist_BC_L,
                            d_C_dl,
                        )
                        d_active_dl = torch.where(stg_c == 0, d_B_dl, d_C_dl)
                        near_active = torch.exp(-((d_active_dl / 0.18) ** 2))
                        r_calm_stop = near_active * (1.65 * torch.exp(-v_body_dl / 0.12) - 0.45 * v_body_dl) + 2.50 * earned_B_stop.float()
                        r_pain = -0.65 * (tp_h + 2.5 * fp_h)

                        # Horizon Cost-of-Transport efficiency `1 / CoT_H = Delta_D_rem / (E_H + 0.06)` at h == H - 1
                        cot_bonus = torch.zeros_like(D_rem_h)
                        if h == H - 1:
                            d_prog = torch.clamp(D_rem_0 - D_rem_h, min=0.0)
                            eta_cot = d_prog / (e_accum_dl + 0.06)
                            cot_bonus = torch.where(D_rem_0 > 0.16, 5.20 * eta_cot, torch.zeros_like(eta_cot))

                        # Regime 1: `MOST_EFFICIENT` (Minimum CoT + Smoothness, zero height/pose target)
                        r_eff = (
                            -3.10 * D_rem_h
                            + 1.80 * torch.exp(-d_active_dl / 0.18)
                            + r_calm_stop
                            - 0.82 * e_rate_dl
                            - 0.65 * fat_c.mean(dim=-1)
                            + cot_bonus
                            + r_pain
                        )
                        # Regime 2: `FASTEST` (Minimum Time to complete A -> B(stop) -> C(stop), zero height/pose target)
                        done_C = (stg_c == 1) & (d_C_dl <= 0.12)
                        r_fast = (
                            -5.40 * D_rem_h
                            - 1.60 * (~done_C).float()
                            + 2.60 * torch.exp(-d_active_dl / 0.14)
                            + r_calm_stop
                            - 0.06 * e_rate_dl
                            + r_pain
                        )

                        sr = h_weights[h] * torch.where(is_fast_gpu, r_fast, r_eff) - 50.0 * bad_h.float()
                        R_tot = R_tot + torch.where(ever_bad, torch.zeros_like(sr), sr)

                    valid = (~ever_bad) & torch.isfinite(R_tot)
                    R_3d = R_tot.view(M, S_tr, K_br)
                    v_3d = valid.view(M, S_tr, K_br)

                    # 1) Update each directional Leaf `b in 0..3` from its own branch returns `(M, S_tr)`
                    for b_i in range(K_br):
                        Rb_m = R_3d[:, :, b_i]
                        vb_m = v_3d[:, :, b_i]
                        has_b = vb_m.any(dim=1)
                        if bool(has_b.any()):
                            Rn_b = torch.where(vb_m, Rb_m, torch.full_like(Rb_m, -1e6))
                            Rmax_b = Rn_b.max(dim=1, keepdim=True).values
                            cnt_b = vb_m.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                            Rmean_b = torch.where(vb_m, Rb_m, torch.zeros_like(Rb_m)).sum(dim=1, keepdim=True) / cnt_b
                            Rvar_b = torch.where(vb_m, (Rb_m - Rmean_b).pow(2), torch.zeros_like(Rb_m)).sum(dim=1, keepdim=True) / cnt_b
                            tmp_b = torch.clamp(torch.sqrt(Rvar_b) * 0.09, min=1e-4)
                            wb = F.softmax(torch.where(vb_m, (Rn_b - Rmax_b) / tmp_b, torch.full_like(Rb_m, -1e9)), dim=1)
                            Ulf_new = torch.clamp((wb[:, :, None, None] * U_cand_lf[:, :, b_i, :, :]).sum(dim=1), -1.0, 1.0)
                            U_leaf[:, b_i, :, :] = torch.where(has_b.view(M, 1, 1), Ulf_new, U_leaf[:, b_i, :, :])

                    # 2) Update non-anticipative shared Trunk from expected + worst-case return across all 4 branches!
                    v_tr = v_3d.all(dim=2)
                    any_all_valid = v_tr.any(dim=1)
                    v_tr_use = torch.where(any_all_valid.unsqueeze(1), v_tr, v_3d.any(dim=2))
                    R_safe_3d = torch.where(v_3d, R_3d, torch.full_like(R_3d, -1e4))
                    R_tr_m = 0.70 * (torch.where(v_3d, R_3d, torch.zeros_like(R_3d)).sum(dim=2) / v_3d.float().sum(dim=2).clamp(min=1.0)) + 0.30 * R_safe_3d.min(dim=2).values
                    has_tr = v_tr_use.any(dim=1)
                    if bool(has_tr.any()):
                        Rn_t = torch.where(v_tr_use, R_tr_m, torch.full_like(R_tr_m, -1e6))
                        Rmax_t = Rn_t.max(dim=1, keepdim=True).values
                        cnt_t = v_tr_use.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                        Rmean_t = torch.where(v_tr_use, R_tr_m, torch.zeros_like(R_tr_m)).sum(dim=1, keepdim=True) / cnt_t
                        Rvar_t = torch.where(v_tr_use, (R_tr_m - Rmean_t).pow(2), torch.zeros_like(R_tr_m)).sum(dim=1, keepdim=True) / cnt_t
                        tmp_t = torch.clamp(torch.sqrt(Rvar_t) * 0.08, min=1e-4)
                        wt = F.softmax(torch.where(v_tr_use, (Rn_t - Rmax_t) / tmp_t, torch.full_like(R_tr_m, -1e9)), dim=1)
                        Utr_new = torch.clamp((wt[:, :, None, None] * U_cand_tr[:, :, 0, :, :]).sum(dim=1), -1.0, 1.0)
                        U_trunk = torch.where(has_tr.view(M, 1, 1), Utr_new, U_trunk)

                # Execute first `replan_step` ticks from non-anticipative `[U_trunk, mean(U_leaf)]`
                U_exec_full = torch.cat([U_trunk, U_leaf.mean(dim=1)], dim=1)  # (M, K, A)
                act_chunk = torch.einsum("hk,mka->mha", B_basis[:replan_step], U_exec_full).detach().cpu().numpy()

                # Warm-shift spline knots forward by `replan_step`
                for b_i in range(K_br):
                    U_b_full = shift_spline_knots_batch(torch.cat([U_trunk, U_leaf[:, b_i, :, :]], dim=1), replan_step, H, K, B_basis)
                    U_leaf[:, b_i, :, :] = U_b_full[:, K_tr:, :]
                    if b_i == 0:
                        U_trunk_shifted = U_b_full[:, :K_tr, :]
                U_trunk = U_trunk_shifted

                n_exec = min(replan_step, T_tot - t_tick)
                for s_i in range(n_exec):
                    cur_t = t_tick + s_i
                    for m in range(M):
                        ce = cpu_envs[m]
                        u_clean = act_chunk[m, s_i].astype(np.float32)
                        u_noisy_c = np.clip(u_clean + rng_r.normal(0.0, m_noise, size=A).astype(np.float32), -1.0, 1.0)
                        u_logs[m].append(u_noisy_c.copy())
                        u_deg_c = bio.degrade_action_cpu(u_noisy_c, fat_m[m], imp_m[m])

                        # Apply mid-walk push (ticks 22..24) AND stop-at-B push upon arriving at B!
                        ce.data.xfrc_applied[:] = 0.0
                        if 22 <= cur_t < 25:
                            ce.data.xfrc_applied[basis.body_ids, :3] = atk_b_weights[:, None] * walk_push_vecs[m][None, :]
                        elif b_push_rem_m[m] > 0:
                            ce.data.xfrc_applied[basis.body_ids, :3] = atk_b_weights[:, None] * stopB_push_vecs[m][None, :]
                            b_push_rem_m[m] -= 1

                        ce.step(u_deg_c.astype(np.float64))
                        ce.data.xfrc_applied[:] = 0.0
                        fat_m[m], imp_m[m], _, _, _ = bio.step_biology_cpu(ce.data, fat_m[m], imp_m[m])

                        ng = ce.data.geom_xpos[phys_gids].copy()
                        vb_dl = float(np.sqrt(np.mean(np.sum(((ng - prev_g_cpu[m]) / dt) ** 2, axis=-1)))) / sc.v0
                        prev_g_cpu[m] = ng
                        cm_now = np.sum(ce.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
                        cm_rel = cm_now - origin
                        cm_h = origin + (cm_rel - float(np.dot(cm_rel, n0)) * n0)
                        dB_dl = float(np.linalg.norm(cm_h - probes[m]["p_horiz_B"])) / L

                        if stage_m[m] == 0:
                            if (not b_pushed_m[m]) and dB_dl <= 0.20:
                                b_pushed_m[m] = True
                                b_push_rem_m[m] = 3
                            if dB_dl <= stop_rad_dl and vb_dl <= stop_spd_dl:
                                hold_cnt_m[m] += 1
                            else:
                                hold_cnt_m[m] = max(0, hold_cnt_m[m] - 1)
                            if hold_cnt_m[m] >= N_stop_ticks or (cur_t + 1) >= max_stage1_tick:
                                stage_m[m] = 1
                                switch_tick_m[m] = cur_t + 1

                if (t_tick + n_exec) % 32 == 0 or (t_tick + n_exec) >= T_tot:
                    log(
                        f"  [R{rnd:02d} WAVE] tick {t_tick + n_exec:3d}/{T_tot} | "
                        f"Stage2_revealed={int(np.sum(stage_m))}/{M} | elapsed={time.perf_counter()-t_r0:.1f}s"
                    )

            for ce in cpu_envs:
                ce.close()
            if _STOP_REQUESTED or stop_file.exists():
                break

            # Authoritative fp64 CPU Verification (Stage 1 A->B CoT & Time, Self-Chosen Height z_B, Stage 2 B->C CoT & Time)
            ver_env = BlindRobotEnv(
                robot=args.robot, max_steps=0, frame_skip=frame_skip,
                action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
            )
            for m, pr in enumerate(probes):
                sync_cpu_state(ver_env, start_A["q"], start_A["v"], start_A["a"])
                fat_v = np.zeros(bio.A, dtype=np.float32)
                imp_v = np.zeros(bio.A, dtype=np.float32)
                q_seq = [ver_env.data.qpos.astype(np.float32).copy()]
                com0 = np.sum(ver_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
                com_seq = [com0.copy()]
                vbody_seq = []
                mech_work_AB_j, iso_heat_AB_j = 0.0, 0.0
                mech_work_tot_j, iso_heat_tot_j = 0.0, 0.0
                max_fp = 0.0
                sum_tp = 0.0

                stg_v = 0
                hld_v = 0
                b_pushed_v = False
                b_push_rem_v = 0
                b_stop_tick: int | None = None
                sw_tick_v = max_stage1_tick
                c_arrive_tick: int | None = None
                z_at_B = float(np.dot(com0 - origin, n0))
                err_at_B = float(np.linalg.norm(com0[:2] - pr["p_horiz_B"][:2]))
                pg = ver_env.data.geom_xpos[phys_gids].copy()

                for ti_u, u_c in enumerate(u_logs[m]):
                    u_deg_c = bio.degrade_action_cpu(u_c, fat_v, imp_v)
                    ver_env.data.xfrc_applied[:] = 0.0
                    if 22 <= ti_u < 25:
                        ver_env.data.xfrc_applied[basis.body_ids, :3] = atk_b_weights[:, None] * walk_push_vecs[m][None, :]
                    elif b_push_rem_v > 0:
                        ver_env.data.xfrc_applied[basis.body_ids, :3] = atk_b_weights[:, None] * stopB_push_vecs[m][None, :]
                        b_push_rem_v -= 1

                    ver_env.step(u_deg_c.astype(np.float64))
                    ver_env.data.xfrc_applied[:] = 0.0

                    tau_a = np.abs(ver_env.data.qfrc_actuator[bio.j_dadr])
                    qd_a = np.abs(ver_env.data.qvel[bio.j_dadr])
                    dw = float(np.sum(tau_a * qd_a)) * dt
                    dh = float(np.mean((tau_a / bio.tau_max) ** 2)) * (sc.F0 * sc.v0 * 0.35) * dt
                    mech_work_tot_j += dw
                    iso_heat_tot_j += dh
                    if stg_v == 0:
                        mech_work_AB_j += dw
                        iso_heat_AB_j += dh

                    fat_v, imp_v, tp_v, fp_v, _ = bio.step_biology_cpu(ver_env.data, fat_v, imp_v)
                    max_fp = max(max_fp, fp_v)
                    sum_tp += tp_v
                    ng = ver_env.data.geom_xpos[phys_gids].copy()
                    vb_mps = float(np.sqrt(np.mean(np.sum(((ng - pg) / dt) ** 2, axis=-1))))
                    vbody_seq.append(vb_mps)
                    pg = ng

                    q_seq.append(ver_env.data.qpos.astype(np.float32).copy())
                    cm_n = np.sum(ver_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
                    com_seq.append(cm_n)

                    cm_rel = cm_n - origin
                    cm_h = origin + (cm_rel - float(np.dot(cm_rel, n0)) * n0)
                    dB_m = float(np.linalg.norm(cm_h - pr["p_horiz_B"]))
                    dC_m = float(np.linalg.norm(cm_h - pr["p_horiz_C_true"]))

                    if stg_v == 0:
                        if (not b_pushed_v) and (dB_m / L) <= 0.20:
                            b_pushed_v = True
                            b_push_rem_v = 3
                        if (dB_m / L) <= stop_rad_dl and (vb_mps / sc.v0) <= stop_spd_dl:
                            hld_v += 1
                        else:
                            hld_v = max(0, hld_v - 1)
                        if hld_v >= N_stop_ticks:
                            b_stop_tick = ti_u + 1
                            sw_tick_v = ti_u + 1
                            stg_v = 1
                            z_at_B = float(np.dot(cm_rel, n0))
                            err_at_B = dB_m
                        elif (ti_u + 1) >= max_stage1_tick:
                            sw_tick_v = ti_u + 1
                            stg_v = 1
                            z_at_B = float(np.dot(cm_rel, n0))
                            err_at_B = dB_m
                    else:
                        if c_arrive_tick is None and (dC_m / L) <= stop_rad_dl and (vb_mps / sc.v0) <= stop_spd_dl:
                            c_arrive_tick = ti_u + 1

                com_arr = np.asarray(com_seq, dtype=np.float64)
                q_arr = np.asarray(q_seq, dtype=np.float32)

                sw_idx = min(int(sw_tick_v), len(com_arr) - 1)
                # Path & net segment displacements for Dimensionless Cost of Transport `CoT = E / (M g d)`
                disp_AB = max(float(np.linalg.norm(com_arr[sw_idx, :2] - com_arr[0, :2])), 0.05 * L)
                disp_BC = max(float(np.linalg.norm(com_arr[-1, :2] - com_arr[sw_idx, :2])), 0.05 * L)
                tot_disp = disp_AB + disp_BC

                energy_AB_j = mech_work_AB_j + iso_heat_AB_j
                energy_tot_j = mech_work_tot_j + iso_heat_tot_j
                cot_AB = energy_AB_j / max(sc.F0 * disp_AB, 1e-6)
                cot_tot = energy_tot_j / max(sc.F0 * tot_disp, 1e-6)

                cm_end_rel = com_arr[-1] - origin
                cm_end_h = origin + (cm_end_rel - float(np.dot(cm_end_rel, n0)) * n0)
                err_at_C = float(np.linalg.norm(cm_end_h - pr["p_horiz_C_true"]))
                z_at_C = float(np.dot(cm_end_rel, n0))

                t_B_s = round(b_stop_tick * dt, 2) if b_stop_tick is not None else round(sw_tick_v * dt, 2)
                t_tot_s = round(c_arrive_tick * dt, 2) if c_arrive_tick is not None else round(T_tot * dt, 2)
                b_completed = b_stop_tick is not None
                c_completed = (c_arrive_tick is not None) or (err_at_C <= 0.20 * L)

                if pr["mode"] == "MOST_EFFICIENT":
                    q_score = (
                        (8.0 if b_completed else 0.0)
                        + (8.0 if c_completed else 0.0)
                        - 3.0 * ((err_at_B + err_at_C) / L)
                        - 1.8 * cot_tot
                        - 2.0 * max_fp
                    )
                else:
                    q_score = (
                        (8.0 if b_completed else 0.0)
                        + (8.0 if c_completed else 0.0)
                        - 3.0 * ((err_at_B + err_at_C) / L)
                        - 2.0 * (t_tot_s / sc.tau0)
                        - 2.0 * max_fp
                    )

                rec = {
                    "round": rnd,
                    "id": m,
                    "target_B": pr["target_tag"],
                    "hidden_C_angle_deg": pr["hidden_C_angle_deg"],
                    "mode": pr["mode"],
                    "stopped_at_B": bool(b_completed),
                    "reached_C": bool(c_completed),
                    "time_to_B_stop_s": t_B_s,
                    "time_total_ABC_s": t_tot_s,
                    "switch_tick": int(sw_idx),
                    "travel_AB_m": round(float(np.linalg.norm(com_arr[sw_idx, :2] - com_arr[0, :2])), 3),
                    "travel_BC_m": round(float(np.linalg.norm(com_arr[-1, :2] - com_arr[sw_idx, :2])), 3),
                    "cot_AB_dimless": round(cot_AB, 4),
                    "cot_total_dimless": round(cot_tot, 4),
                    "energy_AB_J": round(energy_AB_j, 1),
                    "energy_total_J": round(energy_tot_j, 1),
                    "mech_work_total_J": round(mech_work_tot_j, 1),
                    "chosen_z_at_B_m": round(z_at_B, 3),
                    "chosen_z_at_C_m": round(z_at_C, 3),
                    "xy_err_at_B_m": round(err_at_B, 3),
                    "xy_err_at_C_m": round(err_at_C, 3),
                    "max_fragile_pain": round(max_fp, 3),
                    "mean_total_pain": round(sum_tp / max(len(vbody_seq), 1), 3),
                    "end_max_fatigue": round(float(np.max(fat_v)), 3),
                }

                if q_score > best_scores[m]:
                    best_scores[m] = q_score
                    best_u_seqs[m] = np.asarray(u_logs[m], dtype=np.float32)
                    best_records[m] = rec
                    best_q_seqs[m] = q_arr
                    best_c_seqs[m] = com_arr.astype(np.float32)

            ver_env.close()

            log(f"=== [ROUND {rnd:02d} SUMMARY ({time.perf_counter()-t_r0:.1f}s) | Causal A -> B(stop+push) -> random C(stop)] ===")
            for mp in range(M // 2):
                r_ef = best_records[2 * mp]
                r_fa = best_records[2 * mp + 1]
                assert r_ef is not None and r_fa is not None
                log(
                    f"  {r_ef['target_B']:14s} (C@{r_ef['hidden_C_angle_deg']:+5.0f}d) | "
                    f"EFF: tB={r_ef['time_to_B_stop_s']:4.2f}s tABC={r_ef['time_total_ABC_s']:4.2f}s CoT={r_ef['cot_total_dimless']:5.3f} ({r_ef['energy_total_J']:5.0f}J) zB={r_ef['chosen_z_at_B_m']:.2f}m errC={r_ef['xy_err_at_C_m']:.2f}m || "
                    f"FAST: tB={r_fa['time_to_B_stop_s']:4.2f}s tABC={r_fa['time_total_ABC_s']:4.2f}s CoT={r_fa['cot_total_dimless']:5.3f} ({r_fa['energy_total_J']:5.0f}J) zB={r_fa['chosen_z_at_B_m']:.2f}m errC={r_fa['xy_err_at_C_m']:.2f}m"
                )

            playable_entries = []
            film_rows = []
            vis_pairs = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]
            for m, pr in enumerate(probes):
                br = best_records[m]
                bq = best_q_seqs[m]
                bc = best_c_seqs[m]
                assert br is not None and bq is not None and bc is not None
                sw_t = int(br["switch_tick"])
                t_seq = np.zeros((len(bq), 3), dtype=np.float32)
                t_seq[: sw_t + 1] = np.array([pr["p_horiz_B"][0], pr["p_horiz_B"][1], h_start], dtype=np.float32)
                t_seq[sw_t + 1 :] = np.array([pr["p_horiz_C_true"][0], pr["p_horiz_C_true"][1], h_start], dtype=np.float32)

                ttl = (
                    f"[{m:02d} {pr['mode']}] {pr['target_tag']} -> C({pr['hidden_C_angle_deg']:+.0f}deg) | "
                    f"tB={br['time_to_B_stop_s']:.2f}s, tABC={br['time_total_ABC_s']:.2f}s, "
                    f"CoT={br['cot_total_dimless']:.3f} ({br['energy_total_J']:.0f}J), "
                    f"z@B={br['chosen_z_at_B_m']:.2f}m, errB={br['xy_err_at_B_m']:.2f}m, errC={br['xy_err_at_C_m']:.2f}m, "
                    f"fragPain={br['max_fragile_pain']:.2f}, fat={br['end_max_fatigue']:.2f}"
                )
                playable_entries.append({
                    "qpos": bq,
                    "pt": bc,
                    "tgt": t_seq,
                    "category": pr["mode"],
                    "title": ttl,
                    "subtitle": f"Round {br['round']} | Library-Free Causal A->B(stop)->random C",
                    "steps": int(len(bq)),
                })
                if m in vis_pairs:
                    film_rows.append(
                        render_two_stage_filmstrip_row(
                            cpu_env.model, basis, bq, pr["p_horiz_B"][:2], pr["p_horiz_C_true"][:2],
                            sw_t, h_start, L, dt, ttl,
                        )
                    )

            save_playable_bundle_atomic(out_dir / "fast_vs_efficient_playable.npz", args.robot, playable_entries)
            if film_rows:
                sheet = Image.new("RGB", (film_rows[0].width, sum(r.height for r in film_rows)), (14, 18, 24))
                yo = 0
                for r_im in film_rows:
                    sheet.paste(r_im, (0, yo))
                    yo += r_im.height
                r_png = out_dir / f"visual_fast_vs_efficient_r{rnd:02d}.png"
                sheet.save(r_png)
                sheet.save(out_dir / "visual_fast_vs_efficient_latest.png")

            atomic_json_write(
                {
                    "robot": args.robot,
                    "daemon_pid": os.getpid(),
                    "latest_round": rnd,
                    "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
                    "fixed_start_A": {"label": start_A["label"], "com_h_m": round(h_start, 4)},
                    "motor_noise": args.motor_noise,
                    "mid_walk_push_v0": 0.16,
                    "stop_at_B_push_v0": 0.20,
                    "zero_pose_library_in_objective": True,
                    "height_z_free": True,
                    "best_trajectories": best_records,
                },
                out_dir / "FAST_VS_EFFICIENT_REPORT.json",
            )

        cpu_env.close()
        log(f"[DAEMON EXIT] Finished cleanly after {time.perf_counter()-t_wall0:.1f}s.")
    finally:
        if pid_file.exists():
            pid_file.unlink()


if __name__ == "__main__":
    main()
