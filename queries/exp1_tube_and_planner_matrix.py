"""Experiment 1: Systematic `4 Formulations x 4 Speeds` Moving Hard Tube & Planner Matrix (`queries/exp1_tube_and_planner_matrix.py`).

Tests 4 orthogonal combinations across 4 Froude speeds `v / v_0 in {0.18, 0.32, 0.52, 0.75}` (`0.62 .. 2.57 m/s`):
  1. `COM_CYL__MJPC_ARGMAX`  : CoM Hard Tube (`delta = 0.16 L`, zero posture prior) + True MJPC Greedy `argmax` Predictive Sampling
  2. `BODY_CYL__MJPC_ARGMAX` : Whole-Body Physical Inner-Wall Tube (`R_body`, zero posture prior) + True MJPC Greedy `argmax`
  3. `COM_CYL__DIAL_MPPI`    : CoM Hard Tube (`delta = 0.16 L`, zero posture prior) + `softmax` MPPI (mode-averaging ablation)
  4. `POSTURE_REF__MJPC`     : CoM Hard Tube + Multiplicative Posture Gate `r_posture(z0, R0) * r_vel` (explicit heuristic benchmark)

Uses a 2-step multi-stride horizon (`H = 36` ticks = `1.44 s`, `K = 10` knots) over an `8.00 s` (`200`-tick) continuous
NO-RELEASE Moving Hard Tube episode, measuring zero-wall-force fraction (`% ticks with F_wall === 0`), mean wall force,
achieved steady speed, gait class, and closed-thermodynamic `CoT(v)`. Atomically updates the live `60 FPS` playable bundle.
"""

from __future__ import annotations

import argparse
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

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import warp as wp

from core.axes_and_biology import (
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
from queries.moving_tube_core import (
    MovingHardTubeEngine,
    MovingTubeConfig,
    atomic_json_write,
    choose_natural_travel_dirs,
    compute_cpu_com_pos_vel,
    render_multi_series_cot_chart,
    render_tube_filmstrip_row,
    select_equilibrium_posture_seeds,
    tube_carriage_offset_scalar,
)


_STOP_REQUESTED = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"[SIGNAL {signum}] Graceful stop requested — saving current round cleanly.")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 1: Moving Hard Tube Geometry x MJPC Argmax vs MPPI Matrix.")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/latest.pt")
    ap.add_argument("--out-dir", type=str, default="runs/humanoid_neck/tube_study")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--total-ticks", type=int, default=625, help="25.00s (625-tick) Closed-Loop CPU xfrc===0 Moving Hard Tube MPC rollout")
    ap.add_argument("--closed-loop-unassisted", action="store_true", default=True, help="Execute closed-loop MPC on fp64 CPU with strict xfrc_applied===0 while planning inside virtual Moving Hard Tube")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    t_wall0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir = out_dir / "exp1_planner_matrix"
    exp_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "RUNNING.pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        frame_skip = 10
        action_smoothing = 0.45
        N_tot = int(args.num_envs)
        M = 16
        S = N_tot // M
        assert M * S == N_tot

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

        for _ in range(20):
            cpu_env.step(bio.u_neutral.astype(np.float64))
        q_home = cpu_env.data.qpos.astype(np.float32).copy()
        ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
        n0, origin = ws_frame["n0"], ws_frame["origin"]

        ckpt_p = Path(args.checkpoint)
        if not ckpt_p.is_file():
            alt = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
            if alt.is_file() and args.robot == "humanoid_neck":
                ckpt_p = alt

        seeds = select_equilibrium_posture_seeds(cpu_env, basis, bio, phys_gids, ws_frame, q_home, ckpt_p)
        sd_high = seeds["high"]
        d_fwd, _ = choose_natural_travel_dirs(sd_high, n0, ws_frame["t1"])

        log(
            f"[EXP1 PID={os.getpid()}] Seed={sd_high['label']} (z0={sd_high['com_h']:.3f}m, maxRad={sd_high['max_horiz_rad']:.3f}m) | "
            f"L={L:.3f}m, v0={sc.v0:.2f}m/s | Stop: kill $(cat {pid_file})"
        )

        # 4 Formulations x 4 Speeds = 16 parallel probes (comparing tube geometries, MJPC argmax vs Dial-MPC softmax, and r_posture reference!)
        formulations = [
            ("COM_CYL__MJPC_ARGMAX", MovingTubeConfig(tube_kind="com_cyl", delta_com_L=0.16, ramp_tau0=3.4, posture_prior_weight=0.0), "argmax"),
            ("BODY_CYL__DIAL_MPC", MovingTubeConfig(tube_kind="body_cyl", body_cyl_L=0.52, ramp_tau0=3.4, posture_prior_weight=0.0), "mppi"),
            ("CORRIDOR_BOX__DIAL_MPC", MovingTubeConfig(tube_kind="corridor_box", box_fwd_L=0.16, box_lat_L=0.16, ramp_tau0=3.4, posture_prior_weight=0.0), "mppi"),
            ("POSTURE_REF__DIAL_MPC", MovingTubeConfig(tube_kind="com_cyl", delta_com_L=0.16, ramp_tau0=3.4, posture_prior_weight=1.0), "mppi"),
        ]
        froude_speeds = [0.14, 0.26, 0.40, 0.58]

        probes: list[dict[str, Any]] = []
        tube_engines: list[MovingHardTubeEngine] = []
        for f_name, t_cfg, opt_kind in formulations:
            for vf in froude_speeds:
                eng = MovingHardTubeEngine(
                    cpu_env.model, basis, bio, phys_gids, ws_frame, t_cfg,
                    init_max_horiz_rad_m=sd_high["max_horiz_rad"],
                )
                tube_engines.append(eng)
                probes.append({
                    "series": f_name,
                    "tube_kind": t_cfg.tube_kind,
                    "opt_kind": opt_kind,
                    "posture_w": t_cfg.posture_prior_weight,
                    "v_froude": vf,
                    "v_mps": vf * sc.v0,
                    "dir_fwd": d_fwd.copy(),
                    "tube_rad_m": eng.body_cyl_m if t_cfg.tube_kind == "body_cyl" else eng.delta_com_m,
                })
        assert len(probes) == M

        # Group indices by tube_kind (`com_cyl`, `body_cyl`, `corridor_box`)
        is_body_m = np.array([p["tube_kind"] == "body_cyl" for p in probes], dtype=bool)
        is_cbox_m = np.array([p["tube_kind"] == "corridor_box" for p in probes], dtype=bool)
        is_argmax_m = torch.tensor([p["opt_kind"] == "argmax" for p in probes], dtype=torch.bool, device=device)
        post_w_rep = torch.tensor([p["posture_w"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        vf_rep = torch.tensor([p["v_froude"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        vt_mps_rep = torch.tensor([p["v_mps"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        dir_rep = torch.as_tensor(np.stack([p["dir_fwd"] for p in probes]), dtype=torch.float32, device=device).repeat_interleave(S, dim=0)

        eng_com_gpu = tube_engines[0]    # com_cyl
        eng_body_gpu = tube_engines[4]   # body_cyl
        eng_cbox_gpu = tube_engines[8]   # corridor_box
        is_body_rep = torch.as_tensor(is_body_m, dtype=torch.bool, device=device).repeat_interleave(S)
        is_cbox_rep = torch.as_tensor(is_cbox_m, dtype=torch.bool, device=device).repeat_interleave(S)

        # 1.28s receding horizon (~3.6 tau_0): H = 32 ticks, K = 8 knots
        H = 32
        K = 8
        B_basis = make_spline_basis(H, K, device)
        h_weights = [
            float(
                0.35
                + 0.75 * (((h + 1.0) / float(H)) ** 2)
                + (1.2 if h >= (3 * H) // 4 else 0.0)
                + (2.4 if h == H - 1 else 0.0)
            )
            for h in range(H)
        ]

        ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
        xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        xfrc_tmp = torch.zeros_like(xfrc_gpu)
        qfrc_gpu = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
        geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
        xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)

        b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
        b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
        R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
        n0_t = torch.tensor(n0, dtype=torch.float32, device=device)
        orig_t = torch.tensor(origin, dtype=torch.float32, device=device)

        z0_ref = float(sd_high["com_h"])
        up0_body = torch.as_tensor((sd_high["R0"].T @ n0).astype(np.float32), device=device).unsqueeze(0)  # (1, 3)
        we_rep = 0.45 / (1.0 + 1.2 * (vf_rep ** 2))

        T_tot = int(args.total_ticks)
        T_ss = min(100, max(eng_com_gpu.ramp_ticks + 24, T_tot // 4))
        replan_step = 2

        best_u_seqs: list[np.ndarray | None] = [None] * M
        best_scores = np.full(M, -1e9, dtype=np.float64)
        best_records: list[dict[str, Any] | None] = [None] * M
        best_q_seqs: list[np.ndarray | None] = [None] * M
        best_c_seqs: list[np.ndarray | None] = [None] * M
        best_ref_seqs: list[np.ndarray | None] = [None] * M

        for rnd in range(1, int(args.rounds) + 1):
            if _STOP_REQUESTED:
                break
            t_r0 = time.perf_counter()
            torch.manual_seed(args.seed + rnd * 149)

            cpu_envs = [
                BlindRobotEnv(
                    robot=args.robot, max_steps=0, frame_skip=frame_skip,
                    action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
                )
                for _ in range(M)
            ]
            fat_m = np.zeros((M, bio.A), dtype=np.float32)
            imp_m = np.zeros((M, bio.A), dtype=np.float32)
            c0_h_m = np.zeros((M, 3), dtype=np.float64)
            prev_c_cpu = np.zeros((M, 3), dtype=np.float64)
            prev_g_cpu = []

            for m in range(M):
                cpu_envs[m].reset(seed=0)
                sync_cpu_state(cpu_envs[m], sd_high["q"], sd_high["v"], sd_high["a"])
                cp, _ = compute_cpu_com_pos_vel(cpu_envs[m].data, basis, cpu_env.model)
                crel = cp - origin
                c0_h_m[m] = origin + (crel - float(np.dot(crel, n0)) * n0)
                prev_c_cpu[m] = cp.copy()
                prev_g_cpu.append(cpu_envs[m].data.geom_xpos[phys_gids].copy())

            c0_h_rep = torch.as_tensor(c0_h_m, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
            U_inc = torch.as_tensor(np.tile(sd_high["a"][None, None, :], (M, K, 1)), dtype=torch.float32, device=device)
            u_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
            knot_idx_np = np.linspace(0, H - 1, K).round().astype(int)
            nq, nv, A = cpu_env.model.nq, cpu_env.model.nv, bio.A

            for t_tick in range(0, T_tot, replan_step):
                if _STOP_REQUESTED:
                    break
                q_np = np.zeros((M, nq), dtype=np.float32)
                v_np = np.zeros((M, nv), dtype=np.float32)
                a_np = np.zeros((M, A), dtype=np.float32)
                pc_np = np.zeros((M, 3), dtype=np.float32)
                pg_np = np.zeros((M, len(phys_gids), 3), dtype=np.float32)
                for m in range(M):
                    ce = cpu_envs[m]
                    q_np[m] = ce.data.qpos.astype(np.float32)
                    v_np[m] = ce.data.qvel.astype(np.float32)
                    a_np[m] = ce._smoothed_action.astype(np.float32)
                    pc_np[m] = prev_c_cpu[m].astype(np.float32)
                    pg_np[m] = prev_g_cpu[m].astype(np.float32)

                U_prev_warm: torch.Tensor | None = None
                if rnd > 1 and all(bu is not None for bu in best_u_seqs):
                    wk = np.zeros((M, K, A), dtype=np.float32)
                    for m in range(M):
                        bu = best_u_seqs[m]
                        assert bu is not None
                        wk[m] = bu[np.clip(t_tick + knot_idx_np, 0, len(bu) - 1)]
                    U_prev_warm = torch.as_tensor(wk, device=device)

                q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
                v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
                a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
                fat_rep0 = torch.as_tensor(fat_m, device=device).repeat_interleave(S, dim=0)
                imp_rep0 = torch.as_tensor(imp_m, device=device).repeat_interleave(S, dim=0)
                pc_rep0 = torch.as_tensor(pc_np, device=device).repeat_interleave(S, dim=0)
                pg_rep0 = torch.as_tensor(pg_np, device=device).repeat_interleave(S, dim=0)

                # Global Moving Hard Tube carriage `c0_h + pos_off(t_tick + h)` clamped within `0.42 L` of current CPU CoM `cur_c_h`
                # so lagging probes always feel smooth forward gradient back into the Moving Hard Tube while inside-tube penalty is strictly 0.0!
                c_anchor_np = np.zeros((M, 3), dtype=np.float32)
                r_tk = eng_com_gpu.ramp_ticks
                pos_off_cur, _ = tube_carriage_offset_scalar(1.0, t_tick, dt, r_tk)
                for m, pr in enumerate(probes):
                    cp_cur, _ = compute_cpu_com_pos_vel(cpu_envs[m].data, basis, cpu_env.model)
                    crel_c = cp_cur - origin
                    cur_ch = origin + (crel_c - float(np.dot(crel_c, n0)) * n0)
                    p_sched = c0_h_m[m] + (pr["v_mps"] * pos_off_cur) * pr["dir_fwd"]
                    d_lag = p_sched - cur_ch
                    lag_n = float(np.linalg.norm(d_lag))
                    max_lag = max(0.38 * L, float(pr["tube_rad_m"]) + 0.12 * L)
                    if lag_n > max_lag:
                        p_sched = cur_ch + d_lag * (max_lag / lag_n)
                    c_anchor_np[m] = (p_sched - (pr["v_mps"] * pos_off_cur) * pr["dir_fwd"]).astype(np.float32)
                c_plan_h_rep = torch.as_tensor(c_anchor_np, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)

                sigmas = (0.65, 0.28, 0.12) if (t_tick == 0 and rnd == 1) else (0.36, 0.14)

                for pass_idx, sig in enumerate(sigmas):
                    xfrc_gpu.zero_()
                    gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)

                    # Multi-scale Predictive Sampling distribution: half wide `sig`, half fine `0.45 * sig`, slot 0 = exact incumbent!
                    U_cand = torch.clamp(U_inc.unsqueeze(1) + sig * torch.randn((M, S, K, A), device=device), -1.0, 1.0)
                    half_s = S // 2
                    U_cand[:, half_s:, :, :] = torch.clamp(
                        U_inc.unsqueeze(1) + (0.45 * sig) * torch.randn((M, S - half_s, K, A), device=device), -1.0, 1.0
                    )
                    U_cand[:, 0, :, :] = U_inc
                    if U_prev_warm is not None:
                        nw = S // 5
                        U_cand[:, 1 : 1 + nw, :, :] = torch.clamp(
                            U_prev_warm.unsqueeze(1) + (0.4 * sig) * torch.randn((M, nw, K, A), device=device), -1.0, 1.0
                        )
                        U_cand[:, 1, :, :] = U_prev_warm

                    actions_all = torch.einsum("hk,nka->nha", B_basis, U_cand.reshape(N_tot, K, A))
                    R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
                    ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
                    wall_cd = torch.zeros(N_tot, dtype=torch.long, device=device)
                    fat_c = fat_rep0.clone()
                    imp_c = imp_rep0.clone()
                    prev_com = pc_rep0.clone()
                    prev_geom = pg_rep0.clone()
                    prev_u = a_rep.clone()

                    com_start = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    v_start = (com_start - prev_com) / dt
                    z_start_dl = ((com_start - orig_t.view(1, 3)) * n0_t.view(1, 3)).sum(dim=-1) / L
                    emech_0 = z_start_dl + 0.5 * ((torch.linalg.norm(v_start, dim=-1) / sc.v0) ** 2)

                    for h in range(H):
                        local_tick = t_tick + h
                        c_anchor = c_plan_h_rep
                        u_plan = actions_all[:, h, :]
                        u_deg = bio.degrade_action_gpu(u_plan, fat_c, imp_c)

                        # Compute Moving Hard Tube wall violations (`com_cyl`, `body_cyl`, `corridor_box`) inside GPU mental rollouts!
                        fw_com, pm_com, _, _ = eng_com_gpu.apply_wall_forces_gpu(
                            xfrc_gpu, xipos_gpu, geom_xpos_gpu, prev_com, prev_geom, c_anchor, dir_rep, vt_mps_rep, local_tick
                        )
                        fw_body, pm_body, _, _ = eng_body_gpu.apply_wall_forces_gpu(
                            xfrc_tmp, xipos_gpu, geom_xpos_gpu, prev_com, prev_geom, c_anchor, dir_rep, vt_mps_rep, local_tick
                        )
                        fw_cbox, pm_cbox, _, _ = eng_cbox_gpu.apply_wall_forces_gpu(
                            xfrc_gpu, xipos_gpu, geom_xpos_gpu, prev_com, prev_geom, c_anchor, dir_rep, vt_mps_rep, local_tick
                        )
                        fw_bw = torch.where(is_body_rep, fw_body, torch.where(is_cbox_rep, fw_cbox, fw_com))
                        pm_L = torch.where(is_body_rep, pm_body, torch.where(is_cbox_rep, pm_cbox, pm_com))

                        if args.closed_loop_unassisted:
                            # Zero-Hallucination Parity: evaluate exact Moving Hard Tube violation (`fw_bw, pm_L`)
                            # WITHOUT applying imaginary wall push forces in the mental rollout when CPU runs with `xfrc === 0`!
                            xfrc_gpu.zero_()

                        prev_com = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1).clone()
                        prev_geom = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0).clone()

                        bad_env = fast_plan_step_unassisted(gpu_env, u_deg)
                        xfrc_gpu.zero_()
                        fat_c, imp_c, tp_h, fp_h, eff_h = bio.step_biology_gpu(gpu_env, qfrc_gpu, fat_c, imp_c)

                        tau_act = torch.nan_to_num(qfrc_gpu[:, gt_bio["dadr"]], nan=0.0)
                        qd_act = torch.nan_to_num(gpu_env.qvel[:, gt_bio["dadr"]], nan=0.0)
                        mech_pow_dl = (tau_act.abs() * qd_act.abs()).sum(dim=-1) / max(sc.F0 * sc.v0, 1e-6)
                        du_sq = ((u_plan - prev_u) ** 2).mean(dim=-1)
                        e_rate_dl = mech_pow_dl + 0.30 * eff_h + 0.14 * du_sq
                        prev_u = u_plan

                        com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                        vcom_now = (com_now - prev_com) / dt
                        cur_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                        v_body_dl = torch.sqrt(torch.mean(torch.sum(((cur_g - prev_geom) / dt) ** 2, dim=-1), dim=-1)) / sc.v0

                        # CRITICAL: Only true numerical simulation divergence (`bad_env`: NaN/Inf/explosion) invalidates a rollout!
                        # Physical pain, posture tilt, and velocity excess MUST remain finite continuous penalties so `has_any`
                        # never locks up to False and the planner ALWAYS actively recovers from stumbles or ground contacts!
                        ever_bad = ever_bad | bad_env

                        # Inside Moving Hard Tube (`pm_L == 0`): ZERO tube penalty (`r_wall === 0.000`!).
                        vcom_h = vcom_now - (vcom_now * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3)
                        vz_dl = ((vcom_now * n0_t.view(1, 3)).sum(dim=-1)) / sc.v0
                        z_now = ((com_now - orig_t.view(1, 3)) * n0_t.view(1, 3)).sum(dim=-1)
                        vel_fac_h = min(1.0, float(local_tick + 1) / float(max(eng_com_gpu.ramp_ticks, 1)))
                        v_tgt_vec = (vt_mps_rep * vel_fac_h).unsqueeze(-1) * dir_rep
                        v_err_dl = torch.linalg.norm(vcom_h - v_tgt_vec, dim=-1) / sc.v0
                        r_vel = -2.60 * v_err_dl + 2.40 * torch.exp(-v_err_dl / 0.18)

                        # Optional posture preservation on `POSTURE_REF` (`post_w_rep == 1.0`, `0.0` on general heuristic-free tubes!):
                        # Calibrated directly between v6 (`0.08 L` walked 2.7m at 0.82m/s) and v7 (`0.03 L` balanced 9.0s on 1 leg):
                        dz_drop = torch.clamp((z0_ref - 0.065 * L - z_now) / L, min=0.0)
                        dz_high = torch.clamp((z_now - (z0_ref + 0.15 * L)) / L, min=0.0)
                        dz_over = dz_drop + dz_high
                        fall_rate_pen = dz_drop * torch.clamp(-vz_dl, min=0.0)
                        Rb_now = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                        up_now = torch.matmul(Rb_now.transpose(1, 2), n0_t.view(1, 3, 1)).squeeze(-1)
                        tilt_sq = ((up_now - up0_body) ** 2).sum(dim=-1)
                        tilt_over = torch.clamp(tilt_sq - 0.06, min=0.0)
                        r_post_pen = (
                            -20.0 * dz_over
                            - 36.0 * (dz_over ** 2)
                            - 11.0 * tilt_over
                            - 15.0 * fall_rate_pen
                            + 1.90 * torch.exp(-(dz_over / 0.07) - 1.8 * tilt_over)
                        )

                        r_core = torch.where(post_w_rep > 0.5, r_vel + r_post_pen, r_vel)
                        pm_quad = torch.clamp(pm_L, max=0.80)
                        r_wall = -18.0 * pm_L - 45.0 * (pm_quad ** 2)
                        v_excess_pen = torch.clamp(v_body_dl - 5.5, min=0.0) ** 2
                        fp_over = torch.clamp(fp_h - 0.65 * bio.crit_fragile_pain, min=0.0)
                        pain_pen = 1.20 * tp_h + 7.50 * fp_h + 25.0 * (fp_over ** 2)
                        r_eff = -we_rep * e_rate_dl - 0.45 * fat_c.mean(dim=-1) - pain_pen - 4.0 * v_excess_pen

                        if h == H - 1:
                            emech_h = (z_now / L) + 0.5 * ((torch.linalg.norm(vcom_now, dim=-1) / sc.v0) ** 2)
                            r_eff = r_eff - (3.0 * we_rep) * torch.clamp(emech_0 - emech_h, min=0.0)

                        sr = h_weights[h] * (r_core + r_wall + r_eff) - 80.0 * bad_env.float()
                        R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -80.0), sr)

                    valid = (~ever_bad) & torch.isfinite(R_tot)
                    R_ms, v_ms = R_tot.view(M, S), valid.view(M, S)
                    has_any = v_ms.any(dim=1)
                    if bool(has_any.any()):
                        R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                        # Branch 1: True MJPC Predictive Sampling (`argmax` single best rollout — ZERO mode averaging!)
                        best_s = torch.argmax(R_neg, dim=1)
                        U_argmax = U_cand[torch.arange(M, device=device), best_s, :, :]

                        # Branch 2: Dial-MPC (`MPPI softmax` with annealed temperature: sharp `0.025*std` on wide pass to break
                        # left/right bimodal symmetry, smooth `0.055*std` on fine pass to polish single-basin spline!)
                        R_max = R_neg.max(dim=1, keepdim=True).values
                        cnt = v_ms.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                        R_mean = torch.where(v_ms, R_ms, torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                        R_var = torch.where(v_ms, (R_ms - R_mean).pow(2), torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                        t_scale = 0.045 if pass_idx == 0 else 0.070
                        temp = torch.clamp(torch.sqrt(R_var) * t_scale, min=1e-4)
                        w = F.softmax(torch.where(v_ms, (R_neg - R_max) / temp, torch.full_like(R_ms, -1e9)), dim=1)
                        U_mppi = torch.clamp((w[:, :, None, None] * U_cand).sum(dim=1), -1.0, 1.0)

                        U_picked = torch.where(is_argmax_m.view(M, 1, 1), U_argmax, U_mppi)
                        U_inc = torch.where(has_any.view(M, 1, 1), U_picked, U_inc)

                act_chunk = torch.einsum("hk,mka->mha", B_basis[:replan_step], U_inc).detach().cpu().numpy()
                U_inc = shift_spline_knots_batch(U_inc, replan_step, H, K, B_basis)

                n_exec = min(replan_step, T_tot - t_tick)
                for s_i in range(n_exec):
                    cur_t = t_tick + s_i
                    for m, pr in enumerate(probes):
                        ce = cpu_envs[m]
                        u_c = act_chunk[m, s_i].astype(np.float32)
                        u_logs[m].append(u_c.copy())
                        u_deg_c = bio.degrade_action_cpu(u_c, fat_m[m], imp_m[m])
                        if args.closed_loop_unassisted:
                            # 100% UNASSISTED fp64 CPU execution (`xfrc_applied === 0` at EVERY tick!)
                            ce.data.xfrc_applied[:] = 0.0
                        else:
                            tube_engines[m].apply_wall_forces_cpu(
                                ce.data, prev_c_cpu[m], prev_g_cpu[m], c0_h_m[m], pr["dir_fwd"], pr["v_mps"], cur_t
                            )
                        prev_c_cpu[m] = np.sum(ce.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0).copy()
                        prev_g_cpu[m] = ce.data.geom_xpos[phys_gids].copy()
                        ce.step(u_deg_c.astype(np.float64))
                        ce.data.xfrc_applied[:] = 0.0
                        fat_m[m], imp_m[m], _, _, _ = bio.step_biology_cpu(ce.data, fat_m[m], imp_m[m])

                if (t_tick + n_exec) % 40 == 0 or (t_tick + n_exec) >= T_tot:
                    log(f"  [EXP1 R{rnd:02d}] tick {t_tick + n_exec:3d}/{T_tot} | elapsed={time.perf_counter()-t_r0:.1f}s")

            for ce in cpu_envs:
                ce.close()
            if _STOP_REQUESTED:
                break

            # Authoritative fp64 CPU Verification: BOTH In-Tube Zero-Force Fraction AND Tube-OFF Free Replay!
            ver_env = BlindRobotEnv(
                robot=args.robot, max_steps=0, frame_skip=frame_skip,
                action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
            )
            for m, pr in enumerate(probes):
                # 1) Measure In-Tube Steady-State (`t >= T_ss`) Zero-Wall-Force Fraction & CoT
                sync_cpu_state(ver_env, sd_high["q"], sd_high["v"], sd_high["a"])
                fv = np.zeros(bio.A, dtype=np.float32)
                iv = np.zeros(bio.A, dtype=np.float32)
                cp0, vc0 = compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)
                crel0 = cp0 - origin
                c0h = origin + (crel0 - float(np.dot(crel0, n0)) * n0)
                pc_v = cp0.copy()
                pg_v = ver_env.data.geom_xpos[phys_gids].copy()

                q_seq = [ver_env.data.qpos.astype(np.float32).copy()]
                com_seq = [cp0.copy()]
                vcom_seq = [vc0.copy()]
                ref_seq = [c0h.astype(np.float32).copy()]

                zero_wall_ticks = 0
                sum_wall_bw = 0.0
                mw_j, ih_j = 0.0, 0.0
                max_fp, sum_tp = 0.0, 0.0
                n_ss = 0

                for ti_u, uc in enumerate(u_logs[m]):
                    udc = bio.degrade_action_cpu(uc, fv, iv)
                    fw_bw_c, _, _, xt_c = tube_engines[m].apply_wall_forces_cpu(
                        ver_env.data, pc_v, pg_v, c0h, pr["dir_fwd"], pr["v_mps"], ti_u
                    )
                    pc_v = np.sum(ver_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0).copy()
                    pg_v = ver_env.data.geom_xpos[phys_gids].copy()
                    ver_env.step(udc.astype(np.float64))
                    ver_env.data.xfrc_applied[:] = 0.0

                    ta = np.abs(ver_env.data.qfrc_actuator[bio.j_dadr])
                    qa = np.abs(ver_env.data.qvel[bio.j_dadr])
                    dw = float(np.sum(ta * qa)) * dt
                    dh = float(np.mean((ta / bio.tau_max) ** 2)) * (sc.F0 * sc.v0 * 0.30) * dt
                    fv, iv, tpv, fpv, _ = bio.step_biology_cpu(ver_env.data, fv, iv)

                    if ti_u >= T_ss:
                        n_ss += 1
                        if fw_bw_c == 0.0:
                            zero_wall_ticks += 1
                        sum_wall_bw += fw_bw_c
                        mw_j += dw
                        ih_j += dh
                        max_fp = max(max_fp, fpv)
                        sum_tp += tpv

                    cpn, cvn = compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)
                    q_seq.append(ver_env.data.qpos.astype(np.float32).copy())
                    com_seq.append(cpn.copy())
                    vcom_seq.append(cvn.copy())
                    ref_seq.append(xt_c.astype(np.float32).copy())

                # 2) ALSO replay the exact same discovered motor sequence `u_logs[m]` with TUBE 100% OFF (`xfrc_applied === 0`!)
                sync_cpu_state(ver_env, sd_high["q"], sd_high["v"], sd_high["a"])
                ver_env.data.xfrc_applied[:] = 0.0
                fv_f = np.zeros(bio.A, dtype=np.float32)
                iv_f = np.zeros(bio.A, dtype=np.float32)
                com_free = [compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)[0].copy()]
                q_free = [ver_env.data.qpos.astype(np.float32).copy()]
                vcom_free = [compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)[1].copy()]
                mw_free_j, ih_free_j, max_fp_free = 0.0, 0.0, 0.0
                fp_free_list: list[float] = []
                for ti_u, uc in enumerate(u_logs[m]):
                    assert float(np.max(np.abs(ver_env.data.xfrc_applied))) == 0.0
                    udc = bio.degrade_action_cpu(uc, fv_f, iv_f)
                    ver_env.step(udc.astype(np.float64))
                    ta = np.abs(ver_env.data.qfrc_actuator[bio.j_dadr])
                    qa = np.abs(ver_env.data.qvel[bio.j_dadr])
                    dw = float(np.sum(ta * qa)) * dt
                    dh = float(np.mean((ta / bio.tau_max) ** 2)) * (sc.F0 * sc.v0 * 0.30) * dt
                    fv_f, iv_f, _, fpv_f, _ = bio.step_biology_cpu(ver_env.data, fv_f, iv_f)
                    if ti_u >= T_ss:
                        mw_free_j += dw
                        ih_free_j += dh
                        max_fp_free = max(max_fp_free, fpv_f)
                        fp_free_list.append(float(fpv_f))
                    cpn, cvn = compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)
                    com_free.append(cpn.copy())
                    vcom_free.append(cvn.copy())
                    q_free.append(ver_env.data.qpos.astype(np.float32).copy())

                cf_arr = np.asarray(com_free, dtype=np.float64)
                vf_arr = np.asarray(vcom_free, dtype=np.float64)
                qf_arr = np.asarray(q_free, dtype=np.float32)

                i1, i2 = min(T_ss, len(cf_arr) - 2), len(cf_arr) - 1
                imid = (i1 + i2) // 2
                dur_ss = max((i2 - i1) * dt, dt)
                fwd_free = float(np.dot(cf_arr[i2] - cf_arr[i1], pr["dir_fwd"]))
                fwd_h1 = float(np.dot(cf_arr[imid] - cf_arr[i1], pr["dir_fwd"]))
                fwd_h2 = float(np.dot(cf_arr[i2] - cf_arr[imid], pr["dir_fwd"]))
                v_free_mps = fwd_free / dur_ss
                v_h1 = fwd_h1 / max((imid - i1) * dt, dt)
                v_h2 = fwd_h2 / max((i2 - imid) * dt, dt)

                z_free = (cf_arr - origin[None, :]) @ n0
                z_mean = float(np.mean(z_free[i1 : i2 + 1]))
                em1 = sc.F0 * float(z_free[i1]) + 0.5 * sc.M * float(np.sum(vf_arr[i1] ** 2))
                em2 = sc.F0 * float(z_free[i2]) + 0.5 * sc.M * float(np.sum(vf_arr[i2] ** 2))
                edef_j = max(0.0, em1 - em2)
                cot_free = (mw_free_j + ih_free_j + edef_j) / max(sc.F0 * max(fwd_free, 0.02 * L), 1e-6)
                cot_mech = (mw_free_j + edef_j) / max(sc.F0 * max(fwd_free, 0.02 * L), 1e-6)

                zw_frac = zero_wall_ticks / max(n_ss, 1)
                mean_wall_bw = sum_wall_bw / max(n_ss, 1)
                p98_fp_free = float(np.percentile(fp_free_list, 98)) if fp_free_list else max_fp_free
                struct_ok = (p98_fp_free <= bio.crit_fragile_pain) and (float(np.max(iv_f)) <= 0.35)
                sust_free = (
                    (0.82 <= (v_free_mps / max(pr["v_mps"], 1e-6)) <= 1.20)
                    and (v_h2 >= 0.82 * max(v_h1, 1e-4))
                    and struct_ok
                )
                sust_any = (v_free_mps >= 0.06 * sc.v0) and (v_h2 >= 0.78 * max(v_h1, 1e-4)) and struct_ok

                if z_mean >= 0.40 * L:
                    g_cls = "UPRIGHT_BIPED" if v_free_mps < 0.48 * sc.v0 else "UPRIGHT_RUN"
                elif z_mean >= 0.26 * L:
                    g_cls = "CROUCH_STRIDE"
                else:
                    g_cls = "LOW_4LIMB_ROLL"

                q_sc = (10.0 if sust_free else 0.0) + 4.0 * zw_frac - 4.0 * abs(v_free_mps / pr["v_mps"] - 1.0) - 1.2 * min(cot_free, 8.0)
                rec = {
                    "round": rnd,
                    "id": m,
                    "series": pr["series"],
                    "tube_kind": pr["tube_kind"],
                    "opt_kind": pr["opt_kind"],
                    "target_v_froude": pr["v_froude"],
                    "target_v_mps": round(pr["v_mps"], 3),
                    "in_tube_zero_wall_pct": round(100.0 * zw_frac, 1),
                    "in_tube_mean_wall_bw": round(mean_wall_bw, 4),
                    "steady_v_mps": round(v_free_mps, 3),
                    "steady_v_froude": round(v_free_mps / sc.v0, 3),
                    "v_half1_mps": round(v_h1, 3),
                    "v_half2_mps": round(v_h2, 3),
                    "sustainable_25s": bool(sust_free),
                    "sustained_any_speed_25s": bool(sust_any),
                    "gait_class": g_cls,
                    "steady_mean_z_m": round(z_mean, 3),
                    "steady_cot_dimless": round(cot_free, 4),
                    "mech_only_cot_dimless": round(cot_mech, 4),
                    "total_travel_25s_m": round(float(np.dot(cf_arr[i2] - cf_arr[0], pr["dir_fwd"])), 2),
                    "max_fragile_pain": round(max_fp_free, 3),
                    "end_max_fatigue": round(float(np.max(fv_f)), 3),
                }
                if q_sc > best_scores[m]:
                    best_scores[m] = q_sc
                    best_u_seqs[m] = np.asarray(u_logs[m], dtype=np.float32)
                    best_records[m] = rec
                    best_q_seqs[m] = qf_arr
                    best_c_seqs[m] = cf_arr.astype(np.float32)
                    best_ref_seqs[m] = np.asarray(ref_seq, dtype=np.float32)

            ver_env.close()

            log(f"=== [EXP1 ROUND {rnd:02d} MATRIX SUMMARY ({time.perf_counter()-t_r0:.1f}s) | Tube-OFF Free Replay Verified] ===")
            for m in range(M):
                r = best_records[m]
                assert r is not None
                log(
                    f"  [{m:02d} {r['series']:22s}] v*={r['target_v_mps']:.2f}m/s -> free_v={r['steady_v_mps']:.2f}m/s "
                    f"(h1={r['v_half1_mps']:.2f}, h2={r['v_half2_mps']:.2f}, dist={r['total_travel_25s_m']:4.1f}m, 0-wall={r['in_tube_zero_wall_pct']:4.1f}%) | "
                    f"{r['gait_class']:14s} z={r['steady_mean_z_m']:.2f}m CoT={r['steady_cot_dimless']:.3f} "
                    f"[{'25s_OK' if r['sustainable_25s'] else ('CYCLE_OK' if r['sustained_any_speed_25s'] else 'NO')}]"
                )

            series_map: dict[str, list[dict[str, Any]]] = {}
            playable_entries = []
            film_rows = []
            vis_ids = [0, 1, 2, 3, 4, 6, 8, 10, 12, 13, 14, 15]
            for m, pr in enumerate(probes):
                br = best_records[m]
                bq = best_q_seqs[m]
                bc = best_c_seqs[m]
                bref = best_ref_seqs[m]
                assert br is not None and bq is not None and bc is not None and bref is not None
                series_map.setdefault(br["series"], []).append(br)
                ttl = (
                    f"[{m:02d} {br['series']}] v*={br['target_v_mps']:.2f}m/s -> free_v={br['steady_v_mps']:.2f}m/s "
                    f"(0-wall={br['in_tube_zero_wall_pct']:.0f}%) | {br['gait_class']} z={br['steady_mean_z_m']:.2f}m | "
                    f"CoT={br['steady_cot_dimless']:.3f}, travel={br['total_travel_25s_m']:.1f}m"
                )
                playable_entries.append({
                    "qpos": bq,
                    "pt": bc,
                    "tgt": bref,
                    "category": br["series"],
                    "title": ttl,
                    "subtitle": f"Exp1 R{br['round']} | Tube-OFF xfrc===0 Verified",
                    "steps": int(len(bq)),
                })
                if m in vis_ids:
                    film_rows.append(
                        render_tube_filmstrip_row(cpu_env.model, basis, bq, bref, pr["tube_rad_m"], L, dt, ttl)
                    )

            save_playable_bundle_atomic(exp_dir / "exp1_matrix_playable.npz", args.robot, playable_entries)
            save_playable_bundle_atomic(out_dir / "live_sustainable_gaits_playable.npz", args.robot, playable_entries)
            render_multi_series_cot_chart(
                series_map, sc.v0, L,
                f"Exp 1: Moving Hard Tube Geometry x MJPC Argmax vs MPPI (Round {rnd:02d}, Tube-OFF Verified)",
                exp_dir / "visual_exp1_cot_comparison.png",
            )
            if film_rows:
                sheet = Image.new("RGB", (film_rows[0].width, sum(r.height for r in film_rows)), (14, 18, 24))
                yo = 0
                for r_im in film_rows:
                    sheet.paste(r_im, (0, yo))
                    yo += r_im.height
                sheet.save(exp_dir / f"visual_exp1_filmstrip_r{rnd:02d}.png")
                sheet.save(exp_dir / "visual_exp1_filmstrip_latest.png")

            torch.save(
                {
                    "robot": args.robot,
                    "seed_high": sd_high,
                    "probes": probes,
                    "records": [r for r in best_records if r is not None],
                    "u_seqs": best_u_seqs,
                    "q_seqs": best_q_seqs,
                },
                exp_dir / "verified_25s_mpc_trajs.pt",
            )
            atomic_json_write(
                {
                    "experiment": "exp1_tube_and_planner_matrix",
                    "robot": args.robot,
                    "round": rnd,
                    "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
                    "results": [r for r in best_records if r is not None],
                },
                exp_dir / "EXP1_REPORT.json",
            )

        cpu_env.close()
        log(f"[EXP1 DONE] Finished cleanly in {time.perf_counter()-t_wall0:.1f}s.")
    finally:
        if pid_file.exists():
            pid_file.unlink()


if __name__ == "__main__":
    main()
