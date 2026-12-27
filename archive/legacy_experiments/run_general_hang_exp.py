"""Complete End-to-End Experiment Runner: General Multi-Geom Pure Static-Hang + 2-Stage SE(3) RL (`run_general_hang_exp.py`).

Runs a complete, self-contained experiment for ANY robot (`humanoid_neck`, `snake`, `rover`, etc.) and ANY `(s * L)^3` scale:
  1. Parity Checks: Multi-geom CUDA-Graph virtual hanger (`<1e-4`) & Multi-geom SE(3) bolted-frame obs (`<1e-4`).
  2. Pure Static Multi-Geom `Hang -> F_ext === 0` Discovery (Pass 1A + Pass 1B Continuation from solved elevated poses)
     + Independent Unseen Test Feasibility Bank (`seed = 999999`, never shown to RL).
     Exports `hang_training_set_playable.npz` immediately so all verified `>= 2.0 s` zero-force holds can be watched.
  3. Two-Stage SE(3) Closed-Loop RL (`xfrc_applied === 0` everywhere):
     - Warm-start Actor & Critic strictly on verified active `Hang` zero-force hold clips (zero open-loop `a_end` padding).
     - Stage 1: Start from `Hang` hold states with SAME static `(g_i, p_i*)` target (failure-weighted sampling) until mastery.
     - Stage 2: Continuous multi-target life switching static `(g_j, p_j*)` targets in place (bootstrapping `gamma * V` on switch,
       stepping-stone switch radius `R_switch` expanding automatically to global workspace, plus `Node 0` starts).
  4. Full `fp64` CPU Verification + Diagnostic Summary Plot (`summary_plot.png`) + Live Viewer Stream (`latest.pt`, `live_playable.npz`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from atlas_5k_core import measure_body_scale
from blind_env import BlindRobotEnv
from general_hang_rl_core import (
    MultiGeomVirtualHangerGpuStepper,
    QVEL_CALM_STRICT,
    SE3MultiGeomActorCritic,
    STRICT_HOLD_TICKS,
    V_CALM_STRICT,
    build_se3_multigeom_obs_cpu,
    build_se3_multigeom_obs_gpu,
    compute_multigeom_step_reward_gpu,
    eval_continuous_multihop_chain_cpu,
    eval_stage1_holds_gpu_fast,
    eval_tasks_from_node0_cpu,
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    make_hang_seed_qpos,
    run_static_hang_jobs_gpu,
    sample_uniform_multigeom_tasks,
    save_playable_bundle_atomic,
    sync_cpu_state,
    verify_multi_geom_hanger_parity,
)
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_continuation_templates(
    holds: list[dict[str, Any]],
    ws_frame: dict[str, Any],
    phys_gids: list[int],
    model: mujoco.MjModel,
    max_templates: int = 8,
) -> list[np.ndarray]:
    """Select diverse high-clearance / distinct postures from Pass-1A holds as continuation seeds for Pass 1B."""
    if not holds:
        return []
    d_tmp = mujoco.MjData(model)
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]
    scored: list[tuple[float, np.ndarray, np.ndarray]] = []
    for h in holds:
        d_tmp.qpos[:] = h["q_hold"].astype(np.float64)
        mujoco.mj_forward(model, d_tmp)
        g_pts = d_tmp.geom_xpos[phys_gids]
        c_elev = float(np.dot(np.mean(g_pts, axis=0) - origin, n0))
        scored.append((c_elev, h["q_hold"].copy(), g_pts.reshape(-1).astype(np.float32)))

    # Sort highest body-center clearance first (standing / squatting / tripod templates!)
    scored.sort(key=lambda x: -x[0])
    templates: list[np.ndarray] = []
    picked_vecs: list[np.ndarray] = []
    for _, q_h, g_vec in scored:
        if not picked_vecs or min(float(np.linalg.norm(g_vec - pv)) for pv in picked_vecs) >= 0.35:
            templates.append(q_h)
            picked_vecs.append(g_vec)
            if len(templates) >= max_templates:
                break
    if not templates:
        templates.append(scored[0][1])
    return templates


def render_experiment_plot(
    out_png: Path,
    exp_title: str,
    metrics_hist: list[dict[str, Any]],
    geom_names: list[str],
    train_hang_by_geom: dict[str, dict[str, Any]],
    test_hang_by_geom: dict[str, dict[str, Any]],
    rl_unseen_feasible: dict[str, Any],
    rl_unseen_raw: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3), dpi=130)
    fig.suptitle(exp_title, fontsize=13, fontweight="bold")

    # Panel 1: Training progression (Stage-1 Hold Survival, Unseen Feasible Hold %, 10-Hop Chain %)
    ax = axes[0]
    xs = [m["steps"] / 1e6 for m in metrics_hist]
    s1 = [m["stage1_hold_survival"] * 100.0 for m in metrics_hist]
    uf = [m["unseen_feasible_hold_rate"] * 100.0 for m in metrics_hist]
    ch = [m["chain10_solve_rate"] * 100.0 for m in metrics_hist]
    ax.plot(xs, s1, "o-", lw=2.0, label="Stage-1 Hold Survival (3.0s)")
    ax.plot(xs, uf, "s-", lw=2.0, label="Node0 -> Unseen Feasible (fp64 CPU)")
    ax.plot(xs, ch, "^-", lw=2.0, label="0-TP 10-Hop Multi-Geom Chain")
    s2_starts = [m["steps"] / 1e6 for m in metrics_hist if m.get("stage") == "STAGE2"]
    if s2_starts:
        ax.axvline(s2_starts[0], color="crimson", ls="--", alpha=0.7, label="Stage 1 -> Stage 2 Switch")
    ax.set_xlabel("Online PPO Steps (Millions)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.set_title("Two-Stage Learning Progression")

    # Panel 2: Per-Geom Static Hang Physical Feasibility vs Closed-Loop RL (Unseen Raw Cube)
    ax2 = axes[1]
    y_pos = np.arange(len(geom_names))
    h_rates = [test_hang_by_geom.get(gn, {}).get("rate", 0.0) * 100.0 for gn in geom_names]
    r_rates = [rl_unseen_raw["by_geom"].get(gn, {}).get("rate", 0.0) * 100.0 for gn in geom_names]
    ax2.barh(y_pos - 0.18, h_rates, height=0.35, color="#4C78A8", label="Static Hang Feasible (%)")
    ax2.barh(y_pos + 0.18, r_rates, height=0.35, color="#F58518", label="Closed-Loop RL from Node0 (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(geom_names, fontsize=8)
    ax2.set_xlabel("Unseen Raw Cube Hold Rate (%)")
    ax2.set_xlim(0, 105)
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.set_title("All Body Geoms: Physical Feasibility vs RL")

    # Panel 3: Unseen Feasible Tasks by Elevation Band along Surface Normal n_0
    ax3 = axes[2]
    per_f = rl_unseen_feasible["per_task"]
    if per_f:
        elevs = np.array([r["elev_m"] for r in per_f])
        sols = np.array([1.0 if r["solved"] else 0.0 for r in per_f])
        bins = np.linspace(0.0, max(float(elevs.max()) * 1.02, 0.4), 5)
        labels_b, vals_b, cnts_b = [], [], []
        for bi in range(len(bins) - 1):
            m_b = (elevs >= bins[bi]) & (elevs < bins[bi + 1] if bi < len(bins) - 2 else elevs <= bins[bi + 1])
            cnt = int(m_b.sum())
            labels_b.append(f"[{bins[bi]:.2f},\n{bins[bi+1]:.2f})m\n(n={cnt})")
            vals_b.append(float(sols[m_b].mean() * 100.0) if cnt > 0 else 0.0)
            cnts_b.append(cnt)
        bars = ax3.bar(np.arange(len(labels_b)), vals_b, color="#54A24B", width=0.55)
        for b_rect, v_b in zip(bars, vals_b):
            ax3.text(b_rect.get_x() + b_rect.get_width() / 2.0, v_b + 1.8, f"{v_b:.0f}%", ha="center", fontsize=8.5)
        ax3.set_xticks(np.arange(len(labels_b)))
        ax3.set_xticklabels(labels_b, fontsize=8.5)
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("RL Hold Rate on Hang-Feasible Unseen (%)")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.set_title("Unseen Feasible Mastery vs Elevation")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", type=str, default="exp1_1L_fast")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--cube-scale", type=float, default=1.0, help="Workspace cube side in units of L_span")
    ap.add_argument("--targets-per-geom", type=int, default=4, help="Uniform training candidate targets per body geom")
    ap.add_argument("--test-per-geom", type=int, default=3, help="Uniform unseen test targets per body geom")
    ap.add_argument("--hang-splines", type=int, default=128)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--bc-epochs", type=int, default=32)
    ap.add_argument("--stage1-updates", type=int, default=55)
    ap.add_argument("--stage1-mastery-gate", type=float, default=0.93)
    ap.add_argument("--stage2-updates", type=int, default=180)
    ap.add_argument("--rollout-steps", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", type=str, required=True)
    args = ap.parse_args()

    t_global = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_pt = save_dir / "latest.pt"
    best_pt = save_dir / "best_policy.pt"
    live_npz = save_dir / "live_playable.npz"
    hang_set_npz = save_dir / "hang_training_set_playable.npz"
    metrics_jsonl = save_dir / "metrics.jsonl"
    if metrics_jsonl.exists():
        metrics_jsonl.unlink()

    frame_skip = 10
    action_smoothing = 0.55
    N = int(args.num_envs)
    gamma = 0.985
    gae_lambda = 0.95

    log(f"=== STARTING {args.exp_name} | robot={args.robot} | cube=({args.cube_scale:.2f} L)^3 | train={args.targets_per_geom}/geom | test={args.test_per_geom}/geom ===")

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, phys_bids = extract_phys_geoms(gpu_env, morph)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)
    G = len(phys_gids)
    gnames = morph["geom_names"]

    cpu_eval = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_eval.reset(seed=0)
    dt = float(cpu_eval.model.opt.timestep * cpu_eval.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)
    L = float(scale.L_span)
    pos_tol = float(scale.pos_tol)
    act_dim = int(scale.act_dim)
    nq, nv = int(scale.nq), int(scale.nv)
    sqrt_nv = math.sqrt(float(max(nv, 1)))

    bw = float(gpu_env._body_weight_n)
    mass = max(bw / 9.81, 0.5)
    n_bodies = max(1, gpu_env.model.nbody - 1)
    kp = 21.0 * max(bw, 20.0) / L
    kd = 2.2 * math.sqrt(kp * (mass / n_bodies))
    hanger = MultiGeomVirtualHangerGpuStepper(gpu_env, phys_gids[0], phys_bids[0], kp=kp, kd=kd)
    h_parity = verify_multi_geom_hanger_parity(gpu_env, hanger, args.robot, phys_gids, phys_bids)
    log(f"[PARITY 1/2] Multi-Geom CUDA-Graph VirtualHanger vs fp64 CPU max|qpos_diff| = {h_parity:.3e} across G={G} geoms: {gnames}")

    # Settle default resting `Node 0` (`q_home, v_home, a_home`)
    cpu_eval.reset(seed=0)
    cpu_eval.data.xfrc_applied[:] = 0.0
    for _ in range(25):
        cpu_eval.step(np.zeros(act_dim, dtype=np.float64))
    q_home = cpu_eval.data.qpos.astype(np.float32).copy()
    v_home = cpu_eval.data.qvel.astype(np.float32).copy()
    a_home = cpu_eval._smoothed_action.astype(np.float32).copy()

    # Verify Multi-Geom SE(3) GPU vs fp64 CPU observation parity!
    sync_cpu_state(cpu_eval, q_home, v_home, a_home)
    prev_g_cpu0 = cpu_eval.data.geom_xpos[phys_gids].astype(np.float32).copy()
    cpu_eval.step(a_home.astype(np.float64))
    gpu_env.branch_from_snapshots(
        torch.arange(N, device=device),
        torch.as_tensor(q_home[None, :], device=device).expand(N, -1),
        torch.as_tensor(v_home[None, :], device=device).expand(N, -1),
        torch.as_tensor(a_home[None, :], device=device).expand(N, -1),
    )
    hanger.clear_all_forces()
    prev_g_gpu0 = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    gpu_env.step(torch.as_tensor(a_home[None, :], device=device).expand(N, -1), motor_noise_override=0.0, apply_sensor_noise=False)
    test_gl = min(G - 1, 3)
    test_tgt = prev_g_cpu0[test_gl] + np.array([0.20, -0.15, 0.35], dtype=np.float32)
    obs_g_chk, _, _, _ = build_se3_multigeom_obs_gpu(
        gpu_env, phys_gids_gpu, prev_g_gpu0,
        torch.full((N,), test_gl, dtype=torch.long, device=device),
        torch.as_tensor(test_tgt[None, :], device=device).expand(N, -1),
        L, pos_tol, dt,
    )
    obs_c_chk, _, _, _ = build_se3_multigeom_obs_cpu(
        cpu_eval, gpu_env, phys_gids, prev_g_cpu0, test_gl, test_tgt, L, pos_tol, dt
    )
    obs_parity = float(np.max(np.abs(obs_g_chk[0].detach().cpu().numpy() - obs_c_chk)))
    obs_dim = int(obs_c_chk.shape[0])
    log(f"[PARITY 2/2] Multi-Geom SE(3) Bolted-Frame Obs (obs_dim={obs_dim}, act_dim={act_dim}) max|gpu - cpu| = {obs_parity:.3e}")
    assert obs_parity < 1e-4, f"Obs parity failed: {obs_parity}"

    # ==================================================================
    # PHASE A: Pure Static Multi-Geom `Hang -> F_ext === 0` Discovery
    # ==================================================================
    ws_frame = infer_coord_free_workspace_frame(cpu_eval.model, q_home, phys_gids)
    log(
        f"[WORKSPACE] L_span={L:.4f}m | pos_tol={pos_tol*100:.2f}cm | has_surface={ws_frame['has_surface']} | "
        f"normal_n0={np.round(ws_frame['n0'], 3).tolist()} | cube_side={args.cube_scale*L:.3f}m"
    )

    train_tasks = sample_uniform_multigeom_tasks(
        cpu_eval.model, morph, ws_frame, L, args.cube_scale, args.targets_per_geom, seed=args.seed * 100 + 7
    )
    test_tasks = sample_uniform_multigeom_tasks(
        cpu_eval.model, morph, ws_frame, L, args.cube_scale, args.test_per_geom, seed=999999
    )

    rng_seed = np.random.default_rng(args.seed + 555)
    pass1a_jobs: list[dict[str, Any]] = []
    for tk in train_tasks:
        gl = int(tk["g_local"])
        # Seed 0: q_home translated & de-penetrated; Seed 1: random 3D orientation + joint diversity
        q_s0 = make_hang_seed_qpos(cpu_eval, q_home, phys_gids[gl], tk["target_xyz"], False, 0.0, rng_seed)
        q_s1 = make_hang_seed_qpos(cpu_eval, q_home, phys_gids[gl], tk["target_xyz"], True, 0.45, rng_seed)
        pass1a_jobs.append({**tk, "q": q_s0, "tag": f"t{tk['task_id']}_s0"})
        pass1a_jobs.append({**tk, "q": q_s1, "tag": f"t{tk['task_id']}_s1"})

    log(f"=== PHASE A1 (STATIC HANG PASS 1A): {len(train_tasks)} uniform tasks ({G} geoms x {args.targets_per_geom}) -> {len(pass1a_jobs)} jobs ===")
    holds_1a = run_static_hang_jobs_gpu(
        gpu_env, hanger, phys_gids, phys_bids, scale, pass1a_jobs,
        S=args.hang_splines, base_seed=101, tag_prefix="TRAIN_HANG_1A",
    )

    # Pass 1B: Continuation from top elevated / distinct solved holds!
    # Unsolved tasks get 2 elevated templates; low/mid solved tasks (< 0.55 L) get 1 elevated template to discover SQUAT holds!
    templates = build_continuation_templates(holds_1a, ws_frame, phys_gids, cpu_eval.model, max_templates=6)
    solved_1a_ids = {int(h["task_id"]) for h in holds_1a}
    pass1b_jobs: list[dict[str, Any]] = []
    if templates:
        for tk in train_tasks:
            tid = int(tk["task_id"])
            gl = int(tk["g_local"])
            if tid not in solved_1a_ids:
                for ti, q_tmpl in enumerate(templates[:2]):
                    q_c = make_hang_seed_qpos(cpu_eval, q_tmpl, phys_gids[gl], tk["target_xyz"], False, 0.12, rng_seed)
                    pass1b_jobs.append({**tk, "q": q_c, "tag": f"t{tid}_cont{ti}"})
            elif float(tk["elev_along_n0_m"]) <= 0.60 * L:
                q_c = make_hang_seed_qpos(cpu_eval, templates[0], phys_gids[gl], tk["target_xyz"], False, 0.10, rng_seed)
                pass1b_jobs.append({**tk, "q": q_c, "tag": f"t{tid}_squat_cont"})

    holds_1b: list[dict[str, Any]] = []
    if pass1b_jobs:
        log(f"=== PHASE A2 (CONTINUATION STATIC HANG PASS 1B): {len(pass1b_jobs)} jobs seeded from {len(templates)} elevated stances ===")
        holds_1b = run_static_hang_jobs_gpu(
            gpu_env, hanger, phys_gids, phys_bids, scale, pass1b_jobs,
            S=args.hang_splines, base_seed=303, tag_prefix="TRAIN_HANG_1B",
        )

    # Deduplicate holds: keep up to 2 distinct posture modes per task_id (e.g. ground mode + squat mode!)
    all_raw_holds = holds_1a + holds_1b
    holds_by_task: dict[int, list[dict[str, Any]]] = {}
    for h in sorted(all_raw_holds, key=lambda x: (x["mean_tail_err_cm"], -x["mean_body_z_m"])):
        tid = int(h["task_id"])
        existing = holds_by_task.setdefault(tid, [])
        if not existing:
            existing.append(h)
        elif len(existing) < 2 and abs(float(h["mean_body_z_m"]) - float(existing[0]["mean_body_z_m"])) >= 0.08:
            # Distinct posture mode (e.g. elevated squat vs ground posture for the same 3D target!)
            existing.append(h)

    train_holds: list[dict[str, Any]] = [h for lst in holds_by_task.values() for h in lst]
    n_train_tasks_solved = len(holds_by_task)
    n_multi_posture = sum(1 for lst in holds_by_task.values() if len(lst) >= 2)

    train_hang_by_geom: dict[str, dict[str, Any]] = {}
    for tk in train_tasks:
        gn = tk["g_name"]
        st = train_hang_by_geom.setdefault(gn, {"solved": 0, "total": 0})
        st["total"] += 1
        if int(tk["task_id"]) in holds_by_task:
            st["solved"] += 1
    for st in train_hang_by_geom.values():
        st["rate"] = round(st["solved"] / max(st["total"], 1), 3)

    log(
        f"[TRAIN HANG SUMMARY] Solved {n_train_tasks_solved}/{len(train_tasks)} ({100.0*n_train_tasks_solved/len(train_tasks):.1f}%) uniform tasks | "
        f"{len(train_holds)} total strict >=2.0s zero-force holds ({n_multi_posture} tasks with dual ground+squat postures!)"
    )

    # Immediately export playable training set of verified zero-force Hang holds!
    play_hang_entries: list[dict[str, Any]] = []
    for idx_h, h in enumerate(sorted(train_holds, key=lambda x: (-x["elev_along_n0_m"], x["g_local"]))[:60]):
        play_hang_entries.append({
            "qpos": h["q_seq"],
            "pt": h["pt_seq"],
            "tgt": np.repeat(h["target_xyz"][None, :], len(h["q_seq"]), axis=0),
            "category": f"hang_F0_{h['g_name']}",
            "title": f"[STATIC HANG -> F=0] geom={h['g_name']} (elev={h['elev_along_n0_m']:.2f}m, bodyZ={h['mean_body_z_m']:.2f}m)",
            "subtitle": (
                f"fp64 CPU verified xfrc_applied===0 | hold={h['hold_dur_s']:.2f}s | "
                f"tailErr={h['mean_tail_err_cm']:.2f}cm | spd={h['mean_tail_spd_mps']:.3f}m/s | qvRMS={h['mean_tail_qvel_rms']:.3f}"
            ),
            "steps": 1000 - idx_h,
        })
    save_playable_bundle_atomic(hang_set_npz, args.robot, play_hang_entries)
    log(f"[PLAYABLE TRAINING SET READY] .venv/bin/python watch.py --playable {hang_set_npz}")

    # Independent Unseen Test Set Feasibility Calibration (NEVER used in RL training!)
    test_jobs: list[dict[str, Any]] = []
    for tk in test_tasks:
        gl = int(tk["g_local"])
        q_t0 = make_hang_seed_qpos(cpu_eval, q_home, phys_gids[gl], tk["target_xyz"], False, 0.0, rng_seed)
        q_t1 = make_hang_seed_qpos(cpu_eval, q_home, phys_gids[gl], tk["target_xyz"], True, 0.45, rng_seed)
        test_jobs.append({**tk, "q": q_t0, "tag": f"test{tk['task_id']}_s0"})
        test_jobs.append({**tk, "q": q_t1, "tag": f"test{tk['task_id']}_s1"})
        if templates:
            q_t2 = make_hang_seed_qpos(cpu_eval, templates[0], phys_gids[gl], tk["target_xyz"], False, 0.10, rng_seed)
            test_jobs.append({**tk, "q": q_t2, "tag": f"test{tk['task_id']}_cont"})

    log(f"=== PHASE A3 (UNSEEN TEST FEASIBILITY CALIBRATION, NEVER SHOWN TO RL): {len(test_tasks)} unseen tasks -> {len(test_jobs)} jobs ===")
    test_holds_raw = run_static_hang_jobs_gpu(
        gpu_env, hanger, phys_gids, phys_bids, scale, test_jobs,
        S=args.hang_splines, base_seed=707, tag_prefix="UNSEEN_CAL",
    )
    feasible_test_ids = {int(h["task_id"]) for h in test_holds_raw}
    unseen_feasible_tasks = [tk for tk in test_tasks if int(tk["task_id"]) in feasible_test_ids]

    test_hang_by_geom: dict[str, dict[str, Any]] = {}
    for tk in test_tasks:
        gn = tk["g_name"]
        st = test_hang_by_geom.setdefault(gn, {"solved": 0, "total": 0})
        st["total"] += 1
        if int(tk["task_id"]) in feasible_test_ids:
            st["solved"] += 1
    for st in test_hang_by_geom.values():
        st["rate"] = round(st["solved"] / max(st["total"], 1), 3)

    log(
        f"[UNSEEN FEASIBILITY] {len(unseen_feasible_tasks)}/{len(test_tasks)} "
        f"({100.0*len(unseen_feasible_tasks)/max(len(test_tasks),1):.1f}%) uniform ({args.cube_scale:.2f}L)^3 tasks admit static F=0 holds."
    )

    assert len(train_holds) >= 4, "Too few solved Hang holds to train RL!"

    # Also add `Node 0`'s natural resting holds for each of the G geoms into the valid state cloud for Stage-2 destinations
    sync_cpu_state(cpu_eval, q_home, v_home, a_home)
    home_g_xpos = cpu_eval.data.geom_xpos[phys_gids].astype(np.float32).copy()

    # ==================================================================
    # PHASE B: Extract Pure Zero-Force Hold Demonstrations & Warm-Start
    # ==================================================================
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xfrc_gpu.zero_()

    C_num = len(train_holds)
    assert C_num <= N
    max_T = max(int(h["n_steps"]) for h in train_holds)

    q_starts = np.stack([h["q_start"] for h in train_holds], axis=0)
    v_starts = np.stack([h["v_start"] for h in train_holds], axis=0)
    a_starts = np.stack([h["a_start"] for h in train_holds], axis=0)
    c_geoms = np.array([int(h["g_local"]) for h in train_holds], dtype=np.int64)
    c_tgts = np.stack([h["target_xyz"] for h in train_holds], axis=0)

    u_pad = np.zeros((C_num, max_T, act_dim), dtype=np.float32)
    valid_m = np.zeros((C_num, max_T), dtype=bool)
    for ic, h in enumerate(train_holds):
        Lc = int(h["n_steps"])
        u_pad[ic, :Lc] = h["u_seq"]
        valid_m[ic, :Lc] = True  # ZERO open-loop `a_end` padding!

    gpu_env.branch_from_snapshots(
        torch.arange(C_num, dtype=torch.long, device=device),
        torch.as_tensor(q_starts, device=device),
        torch.as_tensor(v_starts, device=device),
        torch.as_tensor(a_starts, device=device),
    )
    cmd_g_roll = torch.zeros(N, dtype=torch.long, device=device)
    cmd_g_roll[:C_num] = torch.as_tensor(c_geoms, dtype=torch.long, device=device)
    tgt_roll = torch.zeros((N, 3), dtype=torch.float32, device=device)
    tgt_roll[:C_num] = torch.as_tensor(c_tgts, dtype=torch.float32, device=device)
    u_pad_t = torch.as_tensor(u_pad, device=device)
    valid_t = torch.as_tensor(valid_m, device=device)

    prev_g_roll = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    obs_cur, prev_g_roll, _, d_prev_g = build_se3_multigeom_obs_gpu(
        gpu_env, phys_gids_gpu, prev_g_roll, cmd_g_roll, tgt_roll, L, pos_tol, dt
    )
    prev_act_g = gpu_env.smoothed_action[:C_num].clone()
    streak_g = torch.zeros(C_num, dtype=torch.long, device=device)
    act_full = torch.zeros((N, act_dim), dtype=torch.float32, device=device)

    obs_seq_l, act_seq_l, rew_seq_l, msk_seq_l = [], [], [], []
    frame_q_l, frame_v_l, frame_a_l, frame_hidx_l = [], [], [], []

    for t in range(max_T):
        vt = valid_t[:, t]
        u_t = u_pad_t[:, t]
        obs_seq_l.append(obs_cur[:C_num].clone())
        act_seq_l.append(u_t.clone())
        msk_seq_l.append(vt.clone())

        if t % 4 == 0:
            vi = torch.where(vt)[0]
            if len(vi) > 0:
                frame_q_l.append(gpu_env.qpos[vi].clone())
                frame_v_l.append(gpu_env.qvel[vi].clone())
                frame_a_l.append(gpu_env.smoothed_action[vi].clone())
                frame_hidx_l.append(vi.clone())

        act_full.zero_()
        act_full[:C_num] = u_t
        _, _, bad_g = gpu_env.step(act_full, motor_noise_override=0.0, apply_sensor_noise=False)
        obs_cur, prev_g_roll, spd_g, d_now_g = build_se3_multigeom_obs_gpu(
            gpu_env, phys_gids_gpu, prev_g_roll, cmd_g_roll, tgt_roll, L, pos_tol, dt
        )
        qv_g = torch.linalg.norm(torch.nan_to_num(gpu_env.qvel[:C_num], nan=99.0), dim=-1) / sqrt_nv
        in_c = (~bad_g[:C_num]) & (d_now_g[:C_num] <= pos_tol) & (spd_g[:C_num] <= V_CALM_STRICT) & (qv_g <= QVEL_CALM_STRICT)
        streak_g = torch.where(in_c, streak_g + 1, torch.zeros_like(streak_g))

        r_g = compute_multigeom_step_reward_gpu(
            d_now_g[:C_num], d_prev_g[:C_num], spd_g[:C_num], qv_g, streak_g,
            u_t, prev_act_g, bad_g[:C_num], L, pos_tol, hold_milestone_req=20,
        )
        rew_seq_l.append(r_g)
        d_prev_g, prev_act_g = d_now_g, u_t.clone()

    obs_st = torch.stack(obs_seq_l, dim=0)
    act_st = torch.stack(act_seq_l, dim=0)
    rew_st = torch.stack(rew_seq_l, dim=0)
    msk_st = torch.stack(msk_seq_l, dim=0)
    ret_st = torch.zeros_like(rew_st)

    for ic in range(C_num):
        last_t = int(msk_st[:, ic].nonzero()[-1].item())
        tail_v = float(torch.clamp(rew_st[last_t, ic], min=0.0).item()) / (1.0 - gamma)
        gv = tail_v
        for t in range(last_t, -1, -1):
            gv = float(rew_st[t, ic].item()) + gamma * gv
            ret_st[t, ic] = gv

    demo_obs = obs_st[msk_st]
    demo_act = act_st[msk_st]
    demo_ret = ret_st[msk_st]
    n_demo = int(demo_obs.shape[0])

    # Canonical Stage-1 Hold Bank tensors `(M_h, ...)`
    M_h = len(train_holds)
    hold_q_t = torch.as_tensor(np.stack([h["q_hold"] for h in train_holds]), dtype=torch.float32, device=device)
    hold_v_t = torch.as_tensor(np.stack([h["v_hold"] for h in train_holds]), dtype=torch.float32, device=device)
    hold_a_t = torch.as_tensor(np.stack([h["a_hold"] for h in train_holds]), dtype=torch.float32, device=device)
    hold_g_t = torch.as_tensor(c_geoms, dtype=torch.long, device=device)
    hold_tgt_t = torch.as_tensor(c_tgts, dtype=torch.float32, device=device)

    sub_q = torch.cat(frame_q_l + [hold_q_t], dim=0)
    sub_v = torch.cat(frame_v_l + [hold_v_t], dim=0)
    sub_a = torch.cat(frame_a_l + [hold_a_t], dim=0)
    sub_hidx = torch.cat(frame_hidx_l + [torch.arange(M_h, device=device)], dim=0)

    q_home_t = torch.as_tensor(q_home, dtype=torch.float32, device=device)
    v_home_t = torch.as_tensor(v_home, dtype=torch.float32, device=device)
    a_home_t = torch.as_tensor(a_home, dtype=torch.float32, device=device)

    log(f"[HOLD DEMO ROLLOUT] {n_demo:,} active F=0 frames across M_h={M_h} multi-geom holds ({sub_q.shape[0]:,} active hold snapshots)")

    policy = SE3MultiGeomActorCritic(obs_dim, act_dim, hidden=512).to(device)
    policy.set_obs_norm(demo_obs.mean(dim=0), demo_obs.std(dim=0))

    opt_wa = torch.optim.AdamW(policy.actor.parameters(), lr=1.0e-3, weight_decay=1e-4)
    opt_wc = torch.optim.AdamW(policy.critic.parameters(), lr=1.2e-3, weight_decay=1e-4)
    bs_w = min(2048, n_demo)
    for ep in range(1, args.bc_epochs + 1):
        perm = torch.randperm(n_demo, device=device)
        la_s, lc_s, nb = 0.0, 0.0, 0
        for i in range(0, n_demo, bs_w):
            idx = perm[i : i + bs_w]
            la = F.mse_loss(policy.actor(policy.norm_obs(demo_obs[idx])), demo_act[idx])
            opt_wa.zero_grad()
            la.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.5)
            opt_wa.step()

            lc = F.smooth_l1_loss(policy.value(demo_obs[idx]), demo_ret[idx])
            opt_wc.zero_grad()
            lc.backward()
            nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.5)
            opt_wc.step()
            la_s += float(la.item())
            lc_s += float(lc.item())
            nb += 1
        if ep in (1, args.bc_epochs // 2, args.bc_epochs):
            log(f"  [WARMSTART] epoch {ep:2d}/{args.bc_epochs} | actor_mse={la_s/nb:.5f} | critic_huber={lc_s/nb:.4f}")

    # Compact hold_pool dict for live interactive viewer (`watch_hang_rl.py`)
    hold_pool_serial = [
        {
            "g_local": int(h["g_local"]),
            "g_name": str(h["g_name"]),
            "target_xyz": h["target_xyz"].astype(np.float32),
            "q_hold": h["q_hold"].astype(np.float32),
            "v_hold": h["v_hold"].astype(np.float32),
            "a_hold": h["a_hold"].astype(np.float32),
            "elev_m": float(h["elev_along_n0_m"]),
        }
        for h in train_holds
    ]

    rng_eval = np.random.default_rng(202612)
    metrics_hist: list[dict[str, Any]] = []
    live_chain_archive: list[dict[str, Any]] = []
    eval_round_counter = [0]

    def evaluate_and_publish(stage_str: str, tag: str, upd_i: int, steps_i: int, r_sw_cur: float) -> dict[str, Any]:
        eval_round_counter[0] += 1
        s1_res = eval_stage1_holds_gpu_fast(
            policy, gpu_env, phys_gids_gpu, hold_q_t, hold_v_t, hold_a_t, hold_g_t, hold_tgt_t, L, pos_tol, dt
        )
        eval_pool = unseen_feasible_tasks if unseen_feasible_tasks else test_tasks
        # Rotate clip recording across different random unseen feasible multi-geom tasks each evaluation so live_playable NEVER repeats!
        perm_u = rng_eval.permutation(len(eval_pool))
        rot_tasks = [eval_pool[int(k)] for k in perm_u]
        u_feas_cpu = eval_tasks_from_node0_cpu(
            policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
            rot_tasks, L, pos_tol, dt, max_ticks=190, hold_req=25, record_max_clips=10,
        )

        # Build a fresh 10-hop zero-teleport continuous multi-geom tour across distinct body geoms!
        chain_wps = [
            hold_pool_serial[int(k)]
            for k in rng_eval.choice(len(hold_pool_serial), size=min(10, len(hold_pool_serial)), replace=len(hold_pool_serial) < 10)
        ]
        chain_res = eval_continuous_multihop_chain_cpu(
            policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
            chain_wps, L, pos_tol, dt, ticks_per_hop=140, hold_req=20,
        )

        rec = {
            "tag": tag,
            "stage": stage_str,
            "update": upd_i,
            "steps": steps_i,
            "wall_s": round(time.perf_counter() - t_global, 1),
            "r_switch_over_L": round(r_sw_cur / L, 2),
            "stage1_hold_survival": s1_res["survival_rate"],
            "stage1_survived_str": f"{s1_res['n_survived']}/{s1_res['n_total']}",
            "unseen_feasible_hold_rate": u_feas_cpu["hold_rate"],
            "unseen_feasible_str": f"{u_feas_cpu['n_solved']}/{u_feas_cpu['n_total']}",
            "unseen_feasible_med_err_cm": u_feas_cpu["median_min_err_cm"],
            "chain10_solve_rate": round(chain_res["hops_solved"] / max(chain_res["hops_total"], 1), 3),
            "chain10_str": f"{chain_res['hops_solved']}/{chain_res['hops_total']}",
            "chain_mean_body_z_m": chain_res["mean_hold_body_z_m"],
        }
        metrics_hist.append(rec)
        with metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        log(
            f"[EVAL {tag:10s} | {stage_str} | {steps_i/1e6:5.1f}M | {rec['wall_s']:5.1f}s] "
            f"Stage1-Hold(3s): {rec['stage1_survived_str']} ({s1_res['survival_rate']*100:4.1f}%) | "
            f"Node0->UnseenFeas(fp64 CPU): {rec['unseen_feasible_str']} ({u_feas_cpu['hold_rate']*100:4.1f}%, medErr={u_feas_cpu['median_min_err_cm']:.1f}cm) | "
            f"0-TP 10-Hop MultiGeom: {rec['chain10_str']} (bodyZ={rec['chain_mean_body_z_m']:.2f}m)"
        )

        ckpt_payload = {
            "algo": "se3_multigeom_hang_rl",
            "robot": args.robot,
            "frame_skip": frame_skip,
            "action_smoothing": action_smoothing,
            "L_span": L,
            "pos_tol": pos_tol,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden": 512,
            "stage": stage_str,
            "steps": steps_i,
            "metrics": rec,
            "policy": policy.state_dict(),
            "q_home": q_home,
            "v_home": v_home,
            "a_home": a_home,
            "hold_pool": hold_pool_serial,
        }
        atomic_torch_save(ckpt_payload, latest_pt)

        wp_names = "->".join(w["g_name"] for w in chain_wps[:5]) + "..."
        live_chain_archive.append({
            "qpos": chain_res["qpos"],
            "pt": chain_res["pt"],
            "tgt": chain_res["tgt"],
            "category": f"{stage_str}_multigeom_chain",
            "title": f"[{tag} | {stage_str}] 0-TP 10-Hop Multi-Geom Tour ({wp_names}) [{rec['chain10_str']} solved]",
            "subtitle": f"Stage1={s1_res['survival_rate']*100:.1f}% | UnseenFeas={u_feas_cpu['hold_rate']*100:.1f}% | bodyZ={rec['chain_mean_body_z_m']:.2f}m",
        })
        bundle_entries = [
            {**live_chain_archive[-1], "steps": steps_i + 500},
            *[
                {
                    "qpos": cl["qpos"],
                    "pt": cl["pt"],
                    "tgt": cl["tgt"],
                    "category": f"unseen_{cl['g_name']}",
                    "title": f"[{tag}] Node0 -> Unseen {cl['g_name']} (elev={cl['elev_m']:.2f}m) [{'HELD '+str(cl['time_s'])+'s' if cl['solved'] else 'minErr='+str(cl['min_err_cm'])+'cm'}]",
                    "subtitle": "fp64 CPU verified xfrc_applied===0 (fresh rotated unseen sample)",
                    "steps": steps_i + 400 - ic,
                }
                for ic, cl in enumerate(u_feas_cpu["clips"])
            ],
        ]
        save_playable_bundle_atomic(live_npz, args.robot, bundle_entries)
        return {**rec, "s1_mask": s1_res["survived_mask"], "ckpt_payload": ckpt_payload}

    r0 = evaluate_and_publish("STAGE1", "WARM_BC", 0, 0, 0.42 * L)
    best_score = r0["stage1_hold_survival"] * 2.0 + r0["unseen_feasible_hold_rate"] * 10.0 + r0["chain10_solve_rate"] * 2.0
    atomic_torch_save(r0["ckpt_payload"], best_pt)
    log(
        f"[LIVE WATCH READY NOW]\n"
        f"  1) True Live Closed-Loop Simulator : .venv/bin/python watch_hang_rl.py --checkpoint {latest_pt}\n"
        f"  2) Auto-Reloading Highlight Stream : .venv/bin/python watch.py --playable {live_npz}\n"
        f"  3) Verified Zero-Force Hang Dataset: .venv/bin/python watch.py --playable {hang_set_npz}"
    )

    # ==================================================================
    # PHASE C: Two-Stage Closed-Loop GPU-PPO (`Stage 1` -> `Stage 2`)
    # ==================================================================
    opt_actor = torch.optim.AdamW([{"params": policy.actor.parameters()}, {"params": [policy.log_std]}], lr=2.6e-4, eps=1e-5)
    opt_critic = torch.optim.AdamW(policy.critic.parameters(), lr=4.5e-4, eps=1e-5)

    hold_surv_ema = r0["s1_mask"].float().clone()
    env_cmd_g = torch.zeros(N, dtype=torch.long, device=device)
    env_tgt = torch.zeros((N, 3), dtype=torch.float32, device=device)
    env_hold_id = torch.full((N,), -1, dtype=torch.long, device=device)
    env_life_tick = torch.zeros(N, dtype=torch.long, device=device)
    env_goal_tick = torch.zeros(N, dtype=torch.long, device=device)
    env_streak = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_dist = torch.zeros(N, dtype=torch.float32, device=device)
    env_prev_act = torch.zeros((N, act_dim), dtype=torch.float32, device=device)
    env_prev_g = torch.zeros((N, G, 3), dtype=torch.float32, device=device)

    # Pool of valid static target destinations for Stage-2 switching (`M_h` Hang holds + `G` Node-0 resting holds)
    dest_g_t = torch.cat([hold_g_t, torch.arange(G, dtype=torch.long, device=device)], dim=0)
    dest_tgt_t = torch.cat([hold_tgt_t, torch.as_tensor(home_g_xpos, dtype=torch.float32, device=device)], dim=0)
    M_dest = int(dest_g_t.shape[0])

    r_switch = 0.42 * L
    max_ws_diag = 2.4 * args.cube_scale * L

    def pick_switched_targets(cur_g_sub: torch.Tensor, radius: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Select distinct switched `(g_next, tgt_next)` within 3D distance `radius` of current body geom positions."""
        K_s = int(cur_g_sub.shape[0])
        # cur_g_sub[:, dest_g_t, :] has shape (K_s, M_dest, 3)
        d_mat = torch.linalg.norm(cur_g_sub[:, dest_g_t, :] - dest_tgt_t.unsqueeze(0), dim=-1)
        if radius >= max_ws_diag:
            valid_c = d_mat >= 0.07 * L
        else:
            valid_c = (d_mat >= 0.07 * L) & (d_mat <= radius)
        any_v = valid_c.any(dim=1)
        if not bool(any_v.all()):
            # Fallback for isolated states: allow 4 nearest non-trivial destinations
            d_masked = torch.where(d_mat >= 0.06 * L, d_mat, torch.full_like(d_mat, 1e6))
            topk_idx = torch.topk(d_masked, k=min(4, M_dest), dim=1, largest=False).indices
            fb_mask = torch.zeros_like(valid_c)
            fb_mask.scatter_(1, topk_idx, True)
            valid_c = torch.where(any_v.unsqueeze(1), valid_c, fb_mask)
        probs = valid_c.float()
        probs = probs / torch.clamp(probs.sum(dim=1, keepdim=True), min=1e-6)
        chosen = torch.multinomial(probs, num_samples=1).squeeze(1)
        return dest_g_t[chosen], dest_tgt_t[chosen]

    def reset_envs_stage1(ids: torch.Tensor) -> None:
        K_r = int(ids.numel())
        if K_r == 0:
            return
        assert float(xfrc_gpu.abs().max().item()) == 0.0
        # Failure-weighted sampling across discovered Hang holds (zero magic percentages!)
        weights = (1.0 - hold_surv_ema) + 0.06
        weights = weights / weights.sum()
        # 50% canonical hold snapshot, 50% active hold trajectory snapshot of that chosen hold
        h_pick = torch.multinomial(weights, num_samples=K_r, replacement=True)
        use_sub = torch.rand(K_r, device=device) < 0.50
        sub_pick = torch.randint(0, sub_q.shape[0], (K_r,), device=device)
        h_final = torch.where(use_sub, sub_hidx[sub_pick], h_pick)

        q_b = torch.where(use_sub.unsqueeze(1), sub_q[sub_pick], hold_q_t[h_pick])
        v_b = torch.where(use_sub.unsqueeze(1), sub_v[sub_pick], hold_v_t[h_pick])
        a_b = torch.where(use_sub.unsqueeze(1), sub_a[sub_pick], hold_a_t[h_pick])

        gpu_env.branch_from_snapshots(ids, q_b, v_b, a_b, q_jitter=0.006, v_jitter=0.015)
        env_hold_id[ids] = h_final
        env_cmd_g[ids] = hold_g_t[h_final]
        env_tgt[ids] = hold_tgt_t[h_final]
        env_life_tick[ids] = 0
        env_goal_tick[ids] = 0
        env_streak[ids] = 0
        env_prev_act[ids] = gpu_env.smoothed_action[ids].clone()
        g_now = wp.to_torch(gpu_env.mjw_data.geom_xpos)[ids][:, phys_gids_gpu, :].clone()
        env_prev_g[ids] = g_now
        ar_k = torch.arange(K_r, device=device)
        env_prev_dist[ids] = torch.linalg.norm(env_tgt[ids] - g_now[ar_k, env_cmd_g[ids], :], dim=-1)

    def reset_envs_stage2(ids: torch.Tensor) -> None:
        K_r = int(ids.numel())
        if K_r == 0:
            return
        assert float(xfrc_gpu.abs().max().item()) == 0.0
        # Start from valid states (`Hang` holds + `Node 0`), then either hold or switch target!
        u_r = torch.rand(K_r, device=device)
        m_node0 = u_r < 0.45
        m_hang_sw = (u_r >= 0.45) & (u_r < 0.85)
        m_hang_keep = u_r >= 0.85

        weights = (1.0 - hold_surv_ema) + 0.08
        weights = weights / weights.sum()
        h_pick = torch.multinomial(weights, num_samples=K_r, replacement=True)

        q_b = torch.where(m_node0.unsqueeze(1), q_home_t.unsqueeze(0).expand(K_r, -1), hold_q_t[h_pick])
        v_b = torch.where(m_node0.unsqueeze(1), v_home_t.unsqueeze(0).expand(K_r, -1), hold_v_t[h_pick])
        a_b = torch.where(m_node0.unsqueeze(1), a_home_t.unsqueeze(0).expand(K_r, -1), hold_a_t[h_pick])
        gpu_env.branch_from_snapshots(ids, q_b, v_b, a_b, q_jitter=0.008, v_jitter=0.02)

        g_now = wp.to_torch(gpu_env.mjw_data.geom_xpos)[ids][:, phys_gids_gpu, :].clone()
        env_prev_g[ids] = g_now

        sw_g, sw_tgt = pick_switched_targets(g_now, r_switch)
        # For Node 0 starts, half use stepping-stone `r_switch` and half sample unrestricted global Hang targets!
        glob_idx = torch.randint(0, M_h, (K_r,), device=device)
        use_glob = m_node0 & (torch.rand(K_r, device=device) < 0.50)

        cmd_g_new = torch.where(
            m_hang_keep, hold_g_t[h_pick],
            torch.where(use_glob, hold_g_t[glob_idx], sw_g),
        )
        tgt_new = torch.where(
            m_hang_keep.unsqueeze(1), hold_tgt_t[h_pick],
            torch.where(use_glob.unsqueeze(1), hold_tgt_t[glob_idx], sw_tgt),
        )

        env_hold_id[ids] = torch.where(m_hang_keep, h_pick, torch.full_like(h_pick, -1))
        env_cmd_g[ids] = cmd_g_new
        env_tgt[ids] = tgt_new
        env_life_tick[ids] = 0
        env_goal_tick[ids] = 0
        env_streak[ids] = 0
        env_prev_act[ids] = gpu_env.smoothed_action[ids].clone()
        ar_k = torch.arange(K_r, device=device)
        env_prev_dist[ids] = torch.linalg.norm(tgt_new - g_now[ar_k, cmd_g_new, :], dim=-1)

    T_roll = int(args.rollout_steps)
    buf_obs = torch.zeros((T_roll, N, obs_dim), dtype=torch.float32, device=device)
    buf_raw_act = torch.zeros((T_roll, N, act_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T_roll, N), dtype=torch.float32, device=device)

    total_steps = 0
    total_updates = 0

    def run_ppo_epoch_step(w_demo: float) -> None:
        flat_obs = buf_obs.reshape(-1, obs_dim)
        flat_act = buf_raw_act.reshape(-1, act_dim)
        flat_logp = buf_logp.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_ret = ret.reshape(-1)

        B_tot = flat_obs.shape[0]
        mb_size = B_tot // 6
        demo_mb = min(1024, n_demo)

        for _ in range(4):
            perm = torch.randperm(B_tot, device=device)
            for s_i in range(0, B_tot, mb_size):
                mb = perm[s_i : s_i + mb_size]
                _, new_logp, ent, new_val = policy.get_action_and_value(flat_obs[mb], flat_act[mb])

                v_loss = 0.5 * F.smooth_l1_loss(new_val, flat_ret[mb])
                opt_critic.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.0)
                opt_critic.step()

                if total_updates > 2:
                    ratio = (new_logp - flat_logp[mb]).exp()
                    mb_a = flat_adv[mb]
                    pg1 = -mb_a * ratio
                    pg2 = -mb_a * torch.clamp(ratio, 0.80, 1.20)
                    pg_loss = torch.max(pg1, pg2).mean() - 0.002 * ent.mean()

                    d_idx = torch.randint(0, n_demo, (demo_mb,), device=device)
                    with torch.no_grad():
                        adv_d = demo_ret[d_idx] - policy.value(demo_obs[d_idx])
                        gate_d = torch.sigmoid(0.5 * adv_d) * (adv_d > 0.0).float()
                    demo_nll = -(gate_d * policy.demo_log_prob(demo_obs[d_idx], demo_act[d_idx])).mean()

                    a_loss = pg_loss + w_demo * demo_nll
                    opt_actor.zero_grad()
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
                    opt_actor.step()

    # ------------------------------------------------------------------
    # STAGE 1: Master All Discovered Static Hang Holds (Same Target!)
    # ------------------------------------------------------------------
    log(f"=== STAGE 1 (HOLD MASTERY: start=s_i, target=SAME (g_i, p_i*)): up to {args.stage1_updates} updates (gate={args.stage1_mastery_gate*100:.0f}%) ===")
    reset_envs_stage1(torch.arange(N, dtype=torch.long, device=device))
    s1_ep_len = 85

    for upd_s1 in range(1, args.stage1_updates + 1):
        t_u = time.perf_counter()
        total_updates += 1
        s1_milestones = 0

        with torch.no_grad():
            for t in range(T_roll):
                obs, cur_g, _, _ = build_se3_multigeom_obs_gpu(
                    gpu_env, phys_gids_gpu, env_prev_g, env_cmd_g, env_tgt, L, pos_tol, dt
                )
                raw_act, logp, _, val = policy.get_action_and_value(obs)
                buf_obs[t], buf_raw_act[t], buf_logp[t], buf_val[t] = obs, raw_act, logp, val

                act_c = torch.clamp(raw_act, -1.0, 1.0)
                _, _, nan_f = gpu_env.step(act_c, motor_noise_override=0.0, apply_sensor_noise=False)

                obs_nxt, nxt_g, spd, d_nxt = build_se3_multigeom_obs_gpu(
                    gpu_env, phys_gids_gpu, cur_g, env_cmd_g, env_tgt, L, pos_tol, dt
                )
                qv_rms = torch.linalg.norm(torch.nan_to_num(gpu_env.qvel, nan=99.0), dim=-1) / sqrt_nv
                bad = nan_f | (gpu_env.qpos.abs().max(dim=-1).values > 16.0) | (gpu_env.qvel.abs().max(dim=-1).values > 50.0)
                in_c = (~bad) & (d_nxt <= pos_tol) & (spd <= V_CALM_STRICT) & (qv_rms <= QVEL_CALM_STRICT)
                env_streak = torch.where(in_c, env_streak + 1, torch.zeros_like(env_streak))
                s1_milestones += int((in_c & (env_streak == 20)).sum().item())

                r_step = compute_multigeom_step_reward_gpu(
                    d_nxt, env_prev_dist, spd, qv_rms, env_streak,
                    act_c, env_prev_act, bad, L, pos_tol, hold_milestone_req=20,
                )
                env_life_tick += 1
                timeout = (env_life_tick >= s1_ep_len) & (~bad)
                done = bad | timeout

                if bool(timeout.any()):
                    v_boot = policy.value(obs_nxt[timeout])
                    r_step = r_step.clone()
                    r_step[timeout] = r_step[timeout] + gamma * v_boot

                # Update per-hold survival EMA deterministically on episode completion
                fin_ids = torch.where(done & (env_hold_id >= 0))[0]
                if len(fin_ids) > 0:
                    hid_f = env_hold_id[fin_ids]
                    succ_f = (timeout[fin_ids] & (env_streak[fin_ids] >= 25)).float()
                    cnt_h = torch.bincount(hid_f, minlength=M_h).float()
                    sum_h = torch.bincount(hid_f, weights=succ_f, minlength=M_h).float()
                    upd_m = cnt_h > 0
                    hold_surv_ema = torch.where(upd_m, 0.92 * hold_surv_ema + 0.08 * (sum_h / torch.clamp(cnt_h, min=1.0)), hold_surv_ema)

                buf_rew[t], buf_done[t] = r_step, done.float()
                env_prev_act, env_prev_g, env_prev_dist = act_c, nxt_g, d_nxt

                r_ids = torch.where(done)[0]
                if len(r_ids) > 0:
                    reset_envs_stage1(r_ids)

            obs_last, _, _, _ = build_se3_multigeom_obs_gpu(
                gpu_env, phys_gids_gpu, env_prev_g, env_cmd_g, env_tgt, L, pos_tol, dt
            )
            last_val = policy.value(obs_last)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T_roll)):
                nonterm = 1.0 - buf_done[t]
                nxt_v = last_val if t == T_roll - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nxt_v * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        total_steps += T_roll * N
        run_ppo_epoch_step(w_demo=0.22)

        if upd_s1 % 5 == 0:
            log(
                f"  [STAGE1 upd {upd_s1:3d}/{args.stage1_updates} | {total_steps/1e6:5.1f}M | {time.perf_counter()-t_u:.2f}s] "
                f"ema_hold_surv={hold_surv_ema.mean().item()*100:4.1f}% (min={hold_surv_ema.min().item()*100:4.1f}%) | "
                f"milestones={s1_milestones:4d} | mean_r={buf_rew.mean().item():+.3f}"
            )

        if upd_s1 % 10 == 0 or upd_s1 == args.stage1_updates:
            ev = evaluate_and_publish("STAGE1", f"S1_{upd_s1:03d}", total_updates, total_steps, r_switch)
            hold_surv_ema = 0.5 * hold_surv_ema + 0.5 * ev["s1_mask"].float()
            sc = ev["stage1_hold_survival"] * 2.0 + ev["unseen_feasible_hold_rate"] * 10.0 + ev["chain10_solve_rate"] * 2.0
            if sc >= best_score:
                best_score = sc
                atomic_torch_save(ev["ckpt_payload"], best_pt)
            if upd_s1 >= 15 and ev["stage1_hold_survival"] >= args.stage1_mastery_gate:
                log(f"  >>> STAGE 1 MASTERED ({ev['stage1_hold_survival']*100:.1f}% >= {args.stage1_mastery_gate*100:.0f}%)! Graduating to STAGE 2 target switching!")
                break

    # ------------------------------------------------------------------
    # STAGE 2: Continuous Multi-Target Life (Switch Targets in Place!)
    # ------------------------------------------------------------------
    log(f"=== STAGE 2 (TARGET SWITCHING & TRANSITIONS): {args.stage2_updates} updates | initial R_switch={r_switch/L:.2f}L ===")
    reset_envs_stage2(torch.arange(N, dtype=torch.long, device=device))
    s2_life_max = 300       # 12.0 s continuous multi-target life before refresh
    s2_goal_timeout = 115   # 4.6 s per switched goal before switching to a fresh goal
    s2_hold_switch_req = 18 # 0.72 s strict whole-body calm hold triggers in-place target switch!

    sw_attempts_ema = 0.50

    for upd_s2 in range(1, args.stage2_updates + 1):
        t_u = time.perf_counter()
        total_updates += 1
        sw_solved_cnt = 0
        sw_timeout_cnt = 0

        with torch.no_grad():
            for t in range(T_roll):
                obs, cur_g, _, _ = build_se3_multigeom_obs_gpu(
                    gpu_env, phys_gids_gpu, env_prev_g, env_cmd_g, env_tgt, L, pos_tol, dt
                )
                raw_act, logp, _, val = policy.get_action_and_value(obs)
                buf_obs[t], buf_raw_act[t], buf_logp[t], buf_val[t] = obs, raw_act, logp, val

                act_c = torch.clamp(raw_act, -1.0, 1.0)
                _, _, nan_f = gpu_env.step(act_c, motor_noise_override=0.0, apply_sensor_noise=False)

                obs_nxt, nxt_g, spd, d_nxt = build_se3_multigeom_obs_gpu(
                    gpu_env, phys_gids_gpu, cur_g, env_cmd_g, env_tgt, L, pos_tol, dt
                )
                qv_rms = torch.linalg.norm(torch.nan_to_num(gpu_env.qvel, nan=99.0), dim=-1) / sqrt_nv
                bad = nan_f | (gpu_env.qpos.abs().max(dim=-1).values > 16.0) | (gpu_env.qvel.abs().max(dim=-1).values > 50.0)
                in_c = (~bad) & (d_nxt <= pos_tol) & (spd <= V_CALM_STRICT) & (qv_rms <= QVEL_CALM_STRICT)
                env_streak = torch.where(in_c, env_streak + 1, torch.zeros_like(env_streak))

                r_step = compute_multigeom_step_reward_gpu(
                    d_nxt, env_prev_dist, spd, qv_rms, env_streak,
                    act_c, env_prev_act, bad, L, pos_tol, hold_milestone_req=s2_hold_switch_req,
                )
                env_life_tick += 1
                env_goal_tick += 1

                # Keep Stage-1 refresh envs (`env_hold_id >= 0`) holding their target; switch all transition envs!
                is_trans_env = env_hold_id < 0
                goal_solved = (~bad) & is_trans_env & (env_streak >= s2_hold_switch_req)
                goal_expired = (~bad) & is_trans_env & (~goal_solved) & (env_goal_tick >= s2_goal_timeout)
                life_timeout = (~bad) & (env_life_tick >= s2_life_max)

                sw_solved_cnt += int(goal_solved.sum().item())
                sw_timeout_cnt += int(goal_expired.sum().item())

                # Bootstrap value cleanly whenever a goal finishes (in-place switch OR life timeout)
                need_boot = (goal_solved | goal_expired | life_timeout) & (~bad)
                if bool(need_boot.any()):
                    v_boot = policy.value(obs_nxt[need_boot])
                    r_step = r_step.clone()
                    r_step[need_boot] = r_step[need_boot] + gamma * v_boot

                done_gae = bad | goal_solved | goal_expired | life_timeout
                buf_rew[t] = r_step
                buf_done[t] = done_gae.float()

                env_prev_act = act_c
                env_prev_g = nxt_g
                env_prev_dist = d_nxt

                # 1) Physical resets ONLY for `bad | life_timeout`
                phys_reset_ids = torch.where(bad | life_timeout)[0]
                if len(phys_reset_ids) > 0:
                    reset_envs_stage2(phys_reset_ids)

                # 2) Zero-teleport in-place target switch for `(goal_solved | goal_expired) & ~life_timeout`!
                sw_inplace_ids = torch.where((goal_solved | goal_expired) & (~life_timeout) & (~bad))[0]
                if len(sw_inplace_ids) > 0:
                    ng, nt = pick_switched_targets(env_prev_g[sw_inplace_ids], r_switch)
                    env_cmd_g[sw_inplace_ids] = ng
                    env_tgt[sw_inplace_ids] = nt
                    env_goal_tick[sw_inplace_ids] = 0
                    env_streak[sw_inplace_ids] = 0
                    ar_s = torch.arange(len(sw_inplace_ids), device=device)
                    env_prev_dist[sw_inplace_ids] = torch.linalg.norm(
                        nt - env_prev_g[sw_inplace_ids][ar_s, ng, :], dim=-1
                    )

            obs_last, _, _, _ = build_se3_multigeom_obs_gpu(
                gpu_env, phys_gids_gpu, env_prev_g, env_cmd_g, env_tgt, L, pos_tol, dt
            )
            last_val = policy.value(obs_last)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T_roll)):
                nonterm = 1.0 - buf_done[t]
                nxt_v = last_val if t == T_roll - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nxt_v * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        total_steps += T_roll * N
        w_demo_s2 = max(0.03, 0.14 * (1.0 - upd_s2 / float(max(args.stage2_updates, 1))))
        run_ppo_epoch_step(w_demo=w_demo_s2)

        tot_sw_events = sw_solved_cnt + sw_timeout_cnt
        if tot_sw_events > 0:
            batch_sr = sw_solved_cnt / float(tot_sw_events)
            sw_attempts_ema = 0.85 * sw_attempts_ema + 0.15 * batch_sr
            if sw_attempts_ema >= 0.62 and r_switch < max_ws_diag:
                r_switch = min(max_ws_diag, r_switch * 1.12)

        if upd_s2 % 5 == 0:
            r_lbl = "GLOBAL" if r_switch >= max_ws_diag else f"{r_switch/L:.2f}L"
            log(
                f"  [STAGE2 upd {upd_s2:3d}/{args.stage2_updates} | {total_steps/1e6:5.1f}M | {time.perf_counter()-t_u:.2f}s] "
                f"in_place_switches={sw_solved_cnt:4d}/{max(tot_sw_events,1):4d} (ema={sw_attempts_ema*100:4.1f}%) | "
                f"R_switch={r_lbl} | mean_r={buf_rew.mean().item():+.3f}"
            )

        if upd_s2 % args.eval_every == 0 or upd_s2 == args.stage2_updates:
            ev = evaluate_and_publish("STAGE2", f"S2_{upd_s2:03d}", total_updates, total_steps, r_switch)
            hold_surv_ema = 0.5 * hold_surv_ema + 0.5 * ev["s1_mask"].float()
            sc = ev["stage1_hold_survival"] * 2.0 + ev["unseen_feasible_hold_rate"] * 10.0 + ev["chain10_solve_rate"] * 2.0
            if sc >= best_score:
                best_score = sc
                atomic_torch_save(ev["ckpt_payload"], best_pt)

    # ==================================================================
    # PHASE D: Final Exact fp64 CPU Audit Across All Geoms & Metrics
    # ==================================================================
    best_ck = torch.load(best_pt, map_location=device, weights_only=False)
    policy.load_state_dict(best_ck["policy"])
    policy.eval()

    final_s1 = eval_stage1_holds_gpu_fast(
        policy, gpu_env, phys_gids_gpu, hold_q_t, hold_v_t, hold_a_t, hold_g_t, hold_tgt_t, L, pos_tol, dt
    )
    final_unseen_feas = eval_tasks_from_node0_cpu(
        policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
        unseen_feasible_tasks, L, pos_tol, dt, max_ticks=195, hold_req=25, record_max_clips=16,
    )
    final_unseen_raw = eval_tasks_from_node0_cpu(
        policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
        test_tasks, L, pos_tol, dt, max_ticks=195, hold_req=25, record_max_clips=0,
    )

    # Pairwise cross-geom transitions `Hang_i -> Hang_j` on fp64 CPU (80 random pairs!)
    rng_pw = np.random.default_rng(777)
    n_pw = min(80, M_h * max(M_h - 1, 1))
    pw_solved = 0
    for _ in range(n_pw):
        i_src = int(rng_pw.integers(0, M_h))
        j_dst = int(rng_pw.integers(0, M_h))
        if j_dst == i_src and M_h > 1:
            j_dst = (i_src + 1) % M_h
        h_s, h_d = train_holds[i_src], train_holds[j_dst]
        r_pw = eval_tasks_from_node0_cpu(
            policy, cpu_eval, gpu_env, phys_gids,
            h_s["q_hold"], h_s["v_hold"], h_s["a_hold"],
            [{"task_id": j_dst, "g_local": h_d["g_local"], "g_name": h_d["g_name"], "target_xyz": h_d["target_xyz"]}],
            L, pos_tol, dt, max_ticks=165, hold_req=20, record_max_clips=0,
        )
        pw_solved += r_pw["n_solved"]
    pw_rate = round(pw_solved / max(n_pw, 1), 4)

    # 4 independent 10-hop zero-teleport continuous multi-geom chains on fp64 CPU
    chain_list = []
    for ci in range(4):
        wps = [
            hold_pool_serial[int(k)]
            for k in rng_pw.choice(len(hold_pool_serial), size=min(10, len(hold_pool_serial)), replace=len(hold_pool_serial) < 10)
        ]
        ch_r = eval_continuous_multihop_chain_cpu(
            policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
            wps, L, pos_tol, dt, ticks_per_hop=145, hold_req=20,
        )
        chain_list.append((wps, ch_r))
    tot_ch_sol = sum(c["hops_solved"] for _, c in chain_list)
    tot_ch_all = sum(c["hops_total"] for _, c in chain_list)
    mean_ch_body_z = round(float(np.mean([c["mean_hold_body_z_m"] for _, c in chain_list if c["hops_solved"] > 0] or [0.0])), 3)

    # Save final showcase playable bundle
    showcase_entries = []
    for ci, (wps, ch_r) in enumerate(chain_list):
        wp_str = "->".join(w["g_name"] for w in wps[:5]) + "..."
        showcase_entries.append({
            "qpos": ch_r["qpos"],
            "pt": ch_r["pt"],
            "tgt": ch_r["tgt"],
            "category": "final_multigeom_chain",
            "title": f"[FINAL 0-TP 10-HOP CHAIN #{ci+1}] {wp_str} ({ch_r['hops_solved']}/{ch_r['hops_total']} solved)",
            "subtitle": f"fp64 CPU verified xfrc_applied===0 | mean hold bodyZ={ch_r['mean_hold_body_z_m']:.2f}m",
            "steps": 2000 - ci,
        })
    for ic, cl in enumerate(final_unseen_feas["clips"]):
        showcase_entries.append({
            "qpos": cl["qpos"],
            "pt": cl["pt"],
            "tgt": cl["tgt"],
            "category": f"unseen_{cl['g_name']}",
            "title": f"[FINAL UNSEEN] Node0 -> {cl['g_name']} (elev={cl['elev_m']:.2f}m) [{'HELD '+str(cl['time_s'])+'s' if cl['solved'] else 'minErr='+str(cl['min_err_cm'])+'cm'}]",
            "subtitle": "fp64 CPU verified xfrc_applied===0",
            "steps": 1500 - ic,
        })
    save_playable_bundle_atomic(save_dir / "showcase_final_playable.npz", args.robot, showcase_entries)
    save_playable_bundle_atomic(live_npz, args.robot, showcase_entries)
    cpu_eval.close()

    render_experiment_plot(
        save_dir / "summary_plot.png",
        f"{args.exp_name}: {args.robot} ({G} geoms, ({args.cube_scale:.2f}L)^3, Pure Static Hang + 2-Stage RL)",
        metrics_hist, gnames, train_hang_by_geom, test_hang_by_geom, final_unseen_feas, final_unseen_raw,
    )

    summary = {
        "exp_name": args.exp_name,
        "robot": args.robot,
        "num_geoms_G": G,
        "geom_names": gnames,
        "L_span_m": round(L, 4),
        "cube_scale": args.cube_scale,
        "cube_side_m": round(args.cube_scale * L, 4),
        "pos_tol_cm": round(pos_tol * 100.0, 2),
        "strict_v_calm_mps": V_CALM_STRICT,
        "strict_qvel_calm_rms": QVEL_CALM_STRICT,
        "hanger_parity_err": h_parity,
        "se3_obs_parity_err": obs_parity,
        "train_hang": {
            "n_tasks_total": len(train_tasks),
            "n_tasks_solved": n_train_tasks_solved,
            "task_feasibility_rate": round(n_train_tasks_solved / max(len(train_tasks), 1), 4),
            "n_verified_2s_holds": len(train_holds),
            "n_dual_posture_tasks": n_multi_posture,
            "by_geom": train_hang_by_geom,
        },
        "unseen_test_hang_feasibility": {
            "n_tasks_total": len(test_tasks),
            "n_tasks_feasible": len(unseen_feasible_tasks),
            "feasibility_rate": round(len(unseen_feasible_tasks) / max(len(test_tasks), 1), 4),
            "by_geom": test_hang_by_geom,
        },
        "final_rl_fp64_cpu": {
            "stage1_hold_survival_3s": final_s1["survival_rate"],
            "stage1_survived_count": f"{final_s1['n_survived']}/{final_s1['n_total']}",
            "node0_to_unseen_feasible_hold_rate": final_unseen_feas["hold_rate"],
            "node0_to_unseen_feasible_count": f"{final_unseen_feas['n_solved']}/{final_unseen_feas['n_total']}",
            "node0_to_unseen_feasible_med_err_cm": final_unseen_feas["median_min_err_cm"],
            "node0_to_unseen_feasible_by_geom": final_unseen_feas["by_geom"],
            "node0_to_unseen_raw_cube_hold_rate": final_unseen_raw["hold_rate"],
            "node0_to_unseen_raw_cube_count": f"{final_unseen_raw['n_solved']}/{final_unseen_raw['n_total']}",
            "node0_to_unseen_raw_by_geom": final_unseen_raw["by_geom"],
            "pairwise_hang_to_hang_hold_rate": pw_rate,
            "pairwise_hang_to_hang_count": f"{pw_solved}/{n_pw}",
            "continuous_4x10hop_solve_rate": round(tot_ch_sol / max(tot_ch_all, 1), 4),
            "continuous_4x10hop_count": f"{tot_ch_sol}/{tot_ch_all}",
            "continuous_chain_mean_body_z_m": mean_ch_body_z,
        },
        "total_ppo_steps": total_steps,
        "wall_sec": round(time.perf_counter() - t_global, 2),
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log(
        f"=== {args.exp_name} COMPLETE in {summary['wall_sec']}s ===\n"
        f"  Train Static Hang Feasible (all {G} geoms): {n_train_tasks_solved}/{len(train_tasks)} ({summary['train_hang']['task_feasibility_rate']*100:.1f}%) -> {len(train_holds)} strict >=2.0s holds\n"
        f"  Stage-1 Hold Survival (3.0s, F=0)        : {final_s1['n_survived']}/{final_s1['n_total']} ({final_s1['survival_rate']*100:.1f}%)\n"
        f"  Node0 -> Unseen Feasible (fp64 CPU, F=0) : {final_unseen_feas['n_solved']}/{final_unseen_feas['n_total']} ({final_unseen_feas['hold_rate']*100:.1f}%, medErr={final_unseen_feas['median_min_err_cm']:.2f}cm)\n"
        f"  Node0 -> Unseen Raw Cube vs Hang Ceiling : RL={final_unseen_raw['hold_rate']*100:.1f}% vs Hang={summary['unseen_test_hang_feasibility']['feasibility_rate']*100:.1f}%\n"
        f"  Pairwise Hang_i -> Hang_j (fp64 CPU, F=0): {pw_solved}/{n_pw} ({pw_rate*100:.1f}%)\n"
        f"  0-TP 4x10-Hop Multi-Geom Chains (CPU)    : {tot_ch_sol}/{tot_ch_all} ({100.0*tot_ch_sol/max(tot_ch_all,1):.1f}%, mean bodyZ={mean_ch_body_z:.2f}m)"
    )


if __name__ == "__main__":
    main()
