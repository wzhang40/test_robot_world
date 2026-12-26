"""General Zero-Body-Prior GPU Dial-MPC + Stall-Triggered Tabu Escape (`mjpc_reach_any.py`).

Reaches and calmly holds ANY 3D point in space with ANY body part on `humanoid_neck` (zero upright/body
heuristics, zero RL training, zero teleports on authoritative CPU rollouts):
  - `--suite bench16`: runs all 16 targets from `bench_anneal_hold.TARGETS_HUMANOID_NECK` in ONE
    batched GPU call (`16 x S = 8,192` worlds at `S = 512`), exact apples-to-apples parity with
    PPO Baseline (5/16) and Isolated PPO + Handoff (7/16).
  - `--part <name> --target x,y,z`: reaches & holds any custom `(body_part, x, y, z)` target.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from bench_anneal_hold import (
    EP_LEN_DEFAULT,
    HOLD_DIST_M,
    HOLD_SPEED_MPS,
    HOLD_TICKS_REQ,
    resolve_targets,
)
from blind_env import BlindRobotEnv
from fixed_cube_her_ppo import all_geom_centers_world_cpu, all_geom_centers_world_gpu
from spatial_keypoint_ppo import _add_3d_target_markers, introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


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
    """Shift `(M, K, A)` splines forward by `shift_ticks` and resample at knots."""
    actions = torch.einsum("hk,mka->mha", B, U_mean)  # (M, H, A)
    knot_t = torch.linspace(0.0, float(horizon - 1), num_knots, device=U_mean.device)
    idx = torch.clamp((knot_t + float(shift_ticks)).round().long(), max=horizon - 1)
    return actions[:, idx, :].clone()


def run_batched_reach(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    part_ids_np: np.ndarray,
    targets_np: np.ndarray,
    labels: list[str],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    device = gpu_env.device

    M = len(labels)
    S = args.splines_per_target
    N = M * S
    H = args.horizon
    K = args.num_knots
    EP_LEN = args.total_ticks
    replan_every = args.replan_every

    gnames: list[str] = morph["geom_names"]
    A = gpu_env.act_dim
    nq = gpu_env.nq
    sqrt_nq = math.sqrt(float(nq))
    ext_set = set(gpu_env._ext_body_ids)
    r_bids_list = [bi for bi in range(1, gpu_env.model.nbody) if bi not in ext_set]
    r_bids = morph["robot_bids"]
    g_link = morph["geom_link_idx"]
    g_pos = morph["geom_pos"]
    r_bids_phys = torch.tensor(r_bids_list, dtype=torch.long, device=device)

    # Create M authoritative CPU environments (zero teleports on real rollouts)
    cpu_envs = [
        BlindRobotEnv(
            robot=args.robot,
            max_steps=0,
            frame_skip=args.frame_skip,
            action_smoothing=args.action_smoothing,
            sensor_noise=0.0,
            randomize_reset=False,
        )
        for _ in range(M)
    ]
    dt = float(cpu_envs[0].model.opt.timestep * cpu_envs[0].frame_skip)
    for ce in cpu_envs:
        ce.reset(seed=0)

    # 1-step zero-action GPU-vs-CPU parity check
    all_ids = torch.arange(N, dtype=torch.long, device=device)
    q0_rep = torch.as_tensor(cpu_envs[0].data.qpos.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
    v0_rep = torch.as_tensor(cpu_envs[0].data.qvel.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
    a0_rep = torch.as_tensor(cpu_envs[0]._smoothed_action.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
    gpu_env.branch_from_snapshots(all_ids, q0_rep, v0_rep, a0_rep, q_jitter=0.0, v_jitter=0.0)
    gpu_env.step(torch.zeros((N, A), dtype=torch.float32, device=device), motor_noise_override=0.0, apply_sensor_noise=False)
    probe = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    probe.reset(seed=0)
    probe.step(np.zeros(A, dtype=np.float32))
    q_diff = float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - probe.data.qpos)))
    probe.close()
    print(
        f"=== GPU Dial-MPC Reach-Any | M={M} targets x S={S} splines = {N:,} GPU worlds | "
        f"H={H} ({H*dt:.2f}s) K={K} EP={EP_LEN} ({EP_LEN*dt:.1f}s) ===\n"
        f"  [PARITY CHECK] 1-step zero-action max |qpos_gpu - qpos_cpu| = {q_diff:.3e}",
        flush=True,
    )
    assert q_diff < 1e-4, f"GPU/CPU parity check failed: {q_diff}"

    B = make_spline_basis(H, K, device)
    # Time weight w_h = ((h+1)/H)^2 frees early ticks to detour (roll, step, swing)
    w_h_arr = [((h + 1) / float(H)) ** 2 for h in range(H)]

    init_sigmas = [0.85, 0.60, 0.40, 0.25, 0.15, 0.08]
    step_sigmas = [float(x) for x in args.rounds.split(",") if x.strip()]

    part_ids_gpu = torch.as_tensor(part_ids_np, dtype=torch.long, device=device)  # (M,)
    targets_gpu = torch.as_tensor(targets_np, dtype=torch.float32, device=device)  # (M, 3)
    w_part = part_ids_gpu.repeat_interleave(S)                                      # (N,)
    w_tgt = targets_gpu.repeat_interleave(S, dim=0)                                 # (N, 3)
    ar_n = torch.arange(N, dtype=torch.long, device=device)

    U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=device)

    # Per-target stall-triggered Tabu Escape state (up to 4 stuck qpos vectors per target)
    MAX_TABU = 4
    tabu_q = torch.zeros((M, MAX_TABU, nq), dtype=torch.float32, device=device)
    tabu_valid = torch.zeros((M, MAX_TABU), dtype=torch.bool, device=device)
    tabu_ptr = [0] * M
    recent_best_d = [9.9] * M
    escape_start_d = [9.9] * M
    stall_replans = [0] * M
    escape_rem = [0] * M
    escape_triggers = [0] * M

    # Recording traces on CPU envs (step 0..EP_LEN-1 after actions, parity with bench_anneal_hold)
    q_traces: list[list[np.ndarray]] = [[] for _ in range(M)]
    pt_traces: list[list[np.ndarray]] = [[] for _ in range(M)]
    t_traces: list[list[np.ndarray]] = [[] for _ in range(M)]
    temp_traces: list[list[float]] = [[] for _ in range(M)]
    dists_all: list[list[float]] = [[] for _ in range(M)]
    spds_all: list[list[float]] = [[] for _ in range(M)]
    prev_pts_cpu = [
        all_geom_centers_world_cpu(
            cpu_envs[m].data, morph["robot_bids_list"], morph["geom_link_idx_np"], morph["geom_pos_np"]
        )[int(part_ids_np[m])].copy()
        for m in range(M)
    ]

    t_start = time.perf_counter()
    total_sim_steps = 0
    nan_rollout_count = 0

    # Initialize rolling recent_best_d at t = 0
    for m in range(M):
        recent_best_d[m] = float(np.linalg.norm(prev_pts_cpu[m] - targets_np[m]))

    t_tick = 0
    while t_tick < EP_LEN:
        # Compute per-target current distances & update Tabu Escape state machine
        # (NEVER trigger Tabu Escape inside 14cm capture basin; compare against rolling recent_best_d)
        cur_ds = [
            float(np.linalg.norm(prev_pts_cpu[m] - targets_np[m]))
            for m in range(M)
        ]
        for m in range(M):
            cd = cur_ds[m]
            if cd <= 0.14:
                stall_replans[m] = 0
                escape_rem[m] = 0
                recent_best_d[m] = cd
            elif escape_rem[m] > 0:
                if cd <= 0.12 or cd < escape_start_d[m] - 0.05:
                    escape_rem[m] = 0
                    stall_replans[m] = 0
                    recent_best_d[m] = cd
                else:
                    escape_rem[m] -= 1
                    if escape_rem[m] == 0:
                        recent_best_d[m] = cd
            else:
                if cd < recent_best_d[m] - 0.015:
                    recent_best_d[m] = cd
                    stall_replans[m] = 0
                else:
                    stall_replans[m] += 1
                    if stall_replans[m] >= args.stall_replans:
                        # Push stuck state into Tabu ring & enter escape mode (keep U_mean incumbent!)
                        tp = tabu_ptr[m]
                        tabu_q[m, tp].copy_(torch.as_tensor(cpu_envs[m].data.qpos.astype(np.float32), device=device))
                        tabu_valid[m, tp] = True
                        tabu_ptr[m] = (tp + 1) % MAX_TABU
                        escape_start_d[m] = cd
                        escape_rem[m] = args.escape_replans
                        stall_replans[m] = 0
                        escape_triggers[m] += 1

        esc_mask_m = torch.tensor([escape_rem[m] > 0 for m in range(M)], dtype=torch.bool, device=device)  # (M,)
        close_mask_m = torch.tensor([cur_ds[m] <= 0.12 for m in range(M)], dtype=torch.bool, device=device)  # (M,)
        close_mask_w = close_mask_m.repeat_interleave(S)                                                   # (N,)
        tabu_has_m = tabu_valid.any(dim=1)                                                                # (M,)
        use_tabu_w = (esc_mask_m & tabu_has_m).repeat_interleave(S)                                       # (N,)

        # Pack authoritative CPU snapshots `(M, ...)` -> repeat_interleave to `(N, ...)`
        q_m = torch.as_tensor(np.stack([ce.data.qpos.astype(np.float32) for ce in cpu_envs]), device=device)
        v_m = torch.as_tensor(np.stack([ce.data.qvel.astype(np.float32) for ce in cpu_envs]), device=device)
        a_m = torch.as_tensor(np.stack([ce._smoothed_action.astype(np.float32) for ce in cpu_envs]), device=device)
        q_rep = q_m.repeat_interleave(S, dim=0)
        v_rep = v_m.repeat_interleave(S, dim=0)
        a_rep = a_m.repeat_interleave(S, dim=0)
        prev_u_real = a_rep.clone()

        sigmas = init_sigmas if t_tick == 0 else step_sigmas
        for r_idx, sigma in enumerate(sigmas):
            gpu_env.branch_from_snapshots(all_ids, q_rep, v_rep, a_rep, q_jitter=0.0, v_jitter=0.0)

            # Distance-adaptive annealing sigmas on t > 0:
            #   close (<=12cm): [0.20, 0.05] | normal far: [0.55, 0.12] | escape: [0.85, 0.16]
            if t_tick == 0:
                sig_m = torch.full((M,), sigma, device=device)
            elif r_idx == 0:
                sig_m = torch.where(
                    esc_mask_m,
                    torch.full((M,), 0.85, device=device),
                    torch.where(close_mask_m, torch.full((M,), 0.20, device=device), torch.full((M,), sigma, device=device)),
                )
            else:
                sig_m = torch.where(
                    esc_mask_m,
                    torch.full((M,), 0.16, device=device),
                    torch.where(close_mask_m, torch.full((M,), 0.05, device=device), torch.full((M,), sigma, device=device)),
                )

            noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=device)
            base_u = U_mean.unsqueeze(1).expand(M, S, K, A).clone()
            if r_idx == 0 and bool(esc_mask_m.any()) and S >= 2:
                esc_idx = torch.where(esc_mask_m)[0]
                base_u[esc_idx, S // 2 :, :, :] = 0.0
            U_samples = torch.clamp(base_u + noise, -1.0, 1.0)
            U_samples[:, 0].copy_(U_mean)  # Always keep incumbent at index 0

            U_flat = U_samples.view(N, K, A)
            actions = torch.einsum("hk,nka->nha", B, U_flat)  # (N, H, A)

            R = torch.zeros(N, dtype=torch.float32, device=device)
            ever_bad = torch.zeros(N, dtype=torch.bool, device=device)

            gpts0 = all_geom_centers_world_gpu(gpu_env.xpos[:, r_bids], gpu_env.xquat[:, r_bids], g_link, g_pos)
            pt_prev = torch.nan_to_num(gpts0[ar_n, w_part], nan=0.0)
            prev_u = prev_u_real

            for h in range(H):
                u_h = actions[:, h, :]
                _, _, bad_env = gpu_env.step(u_h, motor_noise_override=0.0, apply_sensor_noise=False)
                total_sim_steps += N

                bx = gpu_env.xpos[:, r_bids_phys, :]
                fin_ok = torch.isfinite(bx).all(dim=(1, 2)) & torch.isfinite(gpu_env.qvel).all(dim=1)
                bx_safe = torch.nan_to_num(bx, nan=0.0, posinf=0.0, neginf=0.0)
                min_bz = bx_safe[:, :, 2].min(dim=-1).values
                r0 = gpu_env._root_dof_adr
                root_spd = torch.linalg.norm(
                    torch.nan_to_num(gpu_env.qvel[:, r0 : r0 + 3], nan=99.0, posinf=99.0, neginf=99.0), dim=-1
                )
                bad_h = bad_env | (~fin_ok) | (min_bz < -0.005) | (root_spd > 10.0)
                ever_bad = ever_bad | bad_h

                gpts = all_geom_centers_world_gpu(gpu_env.xpos[:, r_bids], gpu_env.xquat[:, r_bids], g_link, g_pos)
                cur_pt = torch.nan_to_num(gpts[ar_n, w_part], nan=0.0, posinf=0.0, neginf=0.0)
                d_h = torch.linalg.norm(cur_pt - w_tgt, dim=-1)
                v_h = torch.linalg.norm((cur_pt - pt_prev) / dt, dim=-1)
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                pt_prev = cur_pt
                prev_u = u_h

                w_h = w_h_arr[h]
                hold_far = 0.35 * (d_h <= HOLD_DIST_M).float() * torch.exp(-v_h / 0.25)
                r_far = (
                    w_h * (-d_h + hold_far)
                    - 0.03 * v_h * (d_h <= 0.15).float()
                    - 0.015 * du_sq
                    - 50.0 * bad_h.float()
                )
                # Close-range calm hold mode: uniform time weight w_h = 1.0 + stronger calm hold shaping
                hold_close = 0.80 * (d_h <= HOLD_DIST_M).float() * torch.exp(-v_h / 0.20)
                r_close = (
                    -d_h + hold_close
                    - 0.12 * v_h
                    - 0.015 * du_sq
                    - 50.0 * bad_h.float()
                )
                r_norm = torch.where(close_mask_w, r_close, r_far)

                if h < H - 1 and bool(use_tabu_w.any()):
                    # Body-agnostic Tabu repulsion for escaping targets on intermediate ticks
                    q_ms = torch.nan_to_num(gpu_env.qpos, nan=0.0, posinf=0.0, neginf=0.0).view(M, S, nq)
                    dq = torch.linalg.norm(q_ms.unsqueeze(2) - tabu_q.unsqueeze(1), dim=-1) / sqrt_nq
                    dq = torch.where(tabu_valid.unsqueeze(1), dq, torch.full_like(dq, 99.0))
                    min_tabu_d = dq.min(dim=-1).values.reshape(N)
                    r_esc = 0.35 * torch.clamp(min_tabu_d, 0.0, 3.0) - 0.015 * du_sq - 50.0 * bad_h.float()
                    step_r = torch.where(use_tabu_w, r_esc, r_norm)
                else:
                    step_r = r_norm

                if h == H - 1:
                    step_r = (
                        step_r
                        - 6.0 * d_h
                        - 0.35 * v_h * (d_h <= 0.12).float()
                        + 1.5 * (d_h <= HOLD_DIST_M).float() * torch.exp(-v_h / 0.25)
                    )

                R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

            valid = (~ever_bad) & torch.isfinite(R)
            nan_rollout_count += int((~torch.isfinite(R)).sum().item())

            R_ms = R.view(M, S)
            v_ms = valid.view(M, S)
            has_any = v_ms.any(dim=1)  # (M,)
            if bool(has_any.any()):
                R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                R_max = R_neg.max(dim=1, keepdim=True).values
                # Per-target valid std
                cnt = v_ms.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                R_mean = torch.where(v_ms, R_ms, torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                R_var = torch.where(v_ms, (R_ms - R_mean).pow(2), torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                temp = torch.clamp(torch.sqrt(R_var) * 0.08, min=1e-4)
                logits = torch.where(v_ms, (R_neg - R_max) / temp, torch.full_like(R_ms, -1e9))
                w = F.softmax(logits, dim=1)  # (M, S)
                U_new = torch.clamp((w[:, :, None, None] * U_samples).sum(dim=1), -1.0, 1.0)
                U_mean = torch.where(has_any.view(M, 1, 1), U_new, U_mean)

        # Execute `replan_every` ticks on authoritative CPU environments
        plan_actions = torch.einsum("hk,mka->mha", B, U_mean).detach().cpu().numpy()
        n_exec = min(replan_every, EP_LEN - t_tick)
        for ei in range(n_exec):
            for m in range(M):
                ce = cpu_envs[m]
                ce.step(plan_actions[m, ei])
                gpts_c = all_geom_centers_world_cpu(
                    ce.data, morph["robot_bids_list"], morph["geom_link_idx_np"], morph["geom_pos_np"]
                )
                cur_pt = gpts_c[int(part_ids_np[m])]
                v_pt = float(np.linalg.norm(cur_pt - prev_pts_cpu[m]) / dt)
                d_pt = float(np.linalg.norm(cur_pt - targets_np[m]))
                prev_pts_cpu[m] = cur_pt.copy()

                q_traces[m].append(ce.data.qpos.astype(np.float32).copy())
                pt_traces[m].append(cur_pt.astype(np.float32).copy())
                t_traces[m].append(targets_np[m].astype(np.float32).copy())
                temp_traces[m].append(1.0 if escape_rem[m] > 0 else 0.0)
                dists_all[m].append(d_pt)
                spds_all[m].append(v_pt)
        t_tick += n_exec

        if t_tick % 50 == 0 or t_tick >= EP_LEN:
            el = time.perf_counter() - t_start
            sps = total_sim_steps / max(el, 1e-6)
            cur_ds_p = [dists_all[m][-1] * 100.0 for m in range(M)]
            n_close = sum(1 for d in cur_ds_p if d <= HOLD_DIST_M * 100.0)
            n_esc = sum(1 for e in escape_rem if e > 0)
            print(
                f"  tick {t_tick:3d}/{EP_LEN} ({t_tick*dt:4.1f}s) | <=5cm: {n_close:2d}/{M} | "
                f"medErr={np.median(cur_ds_p):5.1f}cm minErr={np.min(cur_ds_p):4.1f}cm | "
                f"escaping={n_esc:2d} | {sps/1e3:6.1f}k/s ({el:5.1f}s)",
                flush=True,
            )

        U_mean = shift_spline_knots_batch(U_mean, n_exec, H, K, B)

    wall_s = time.perf_counter() - t_start

    # Exact post-run audit across all M targets
    per_target: list[dict[str, Any]] = []
    bundle: dict[str, Any] = {"robot": np.array(args.robot)}
    bundle_meta: list[dict[str, Any]] = []
    strip_rows: list[np.ndarray] = []

    d_vis = mujoco.MjData(cpu_envs[0].model)
    renderer = mujoco.Renderer(cpu_envs[0].model, height=210, width=280)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(cpu_envs[0].model, cam)
    cam.distance = 2.45
    cam.elevation = -20.0
    cam.azimuth = 125.0
    root_bid = int(cpu_envs[0].model.body(cpu_envs[0]._root_name).id)
    top_bid = int(cpu_envs[0].model.body(cpu_envs[0]._top_body_name).id)

    for m in range(M):
        dists = dists_all[m]
        spds = spds_all[m]
        q_arr = np.stack(q_traces[m], axis=0)
        pt_arr = np.stack(pt_traces[m], axis=0)
        t_arr = np.stack(t_traces[m], axis=0)
        tmp_arr = np.array(temp_traces[m], dtype=np.float32)

        hold_streak = 0
        max_hold_streak = 0
        hold_end_t = -1
        min_bz = 9.9
        for t in range(len(dists)):
            if dists[t] <= HOLD_DIST_M and spds[t] <= HOLD_SPEED_MPS:
                hold_streak += 1
                if hold_streak > max_hold_streak:
                    max_hold_streak = hold_streak
                    hold_end_t = t
            else:
                hold_streak = 0
            d_vis.qpos[:] = q_arr[t].astype(np.float64)
            d_vis.qvel[:] = 0.0
            mujoco.mj_kinematics(cpu_envs[0].model, d_vis)
            min_bz = min(min_bz, float(np.min(d_vis.xpos[r_bids_list, 2])))

        solved = max_hold_streak >= HOLD_TICKS_REQ
        min_d = float(np.min(dists))
        final_d = float(np.mean(dists[-25:]))
        final_v = float(np.mean(spds[-25:]))
        nan_q = int(np.sum(~np.isfinite(q_arr)))
        pid = int(part_ids_np[m])

        entry = {
            "id": m,
            "label": labels[m],
            "part": gnames[pid],
            "target": [round(float(x), 3) for x in targets_np[m]],
            "solved": bool(solved),
            "max_hold_ticks": int(max_hold_streak),
            "max_hold_sec": round(max_hold_streak * dt, 2),
            "min_err_cm": round(min_d * 100.0, 2),
            "final_err_cm": round(final_d * 100.0, 2),
            "final_spd_mps": round(final_v, 3),
            "escape_triggers": int(escape_triggers[m]),
            "min_body_z": round(min_bz, 4),
            "nan_qpos_count": nan_q,
        }
        per_target.append(entry)

        qk, tk, pk, bk = f"qpos_{m:02d}", f"target_{m:02d}", f"pt_{m:02d}", f"temp_{m:02d}"
        bundle[qk] = q_arr
        bundle[tk] = t_arr
        bundle[pk] = pt_arr
        bundle[bk] = tmp_arr
        status_tag = f"HELD {max_hold_streak*dt:.2f}s" if solved else f"UNSOLVED (min={min_d*100:.1f}cm)"
        bundle_meta.append(
            {
                "id": m, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                "category": "solved_hold" if solved else "unsolved",
                "title": f"[#{m:02d} {labels[m]}] {gnames[pid]} -> {status_tag}",
                "subtitle": f"final_err={final_d*100:.1f}cm | min_err={min_d*100:.1f}cm | hold={max_hold_streak*dt:.2f}s | v={final_v:.2f}m/s | esc={escape_triggers[m]}",
                "steps": m,
            }
        )

        # Render 6-frame contact-sheet row
        if solved and hold_end_t >= HOLD_TICKS_REQ:
            hs = max(0, hold_end_t - max_hold_streak + 1)
            f_idxs = [0, max(1, hs // 2), max(1, hs - 10), hs, (hs + hold_end_t) // 2, hold_end_t]
        else:
            f_idxs = np.linspace(0, len(q_arr) - 1, 6).astype(int).tolist()
        tiles = []
        for fi in f_idxs:
            d_vis.qpos[:] = q_arr[fi].astype(np.float64)
            d_vis.qvel[:] = 0.0
            mujoco.mj_forward(cpu_envs[0].model, d_vis)
            cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
            cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
            cam.lookat[2] = max(0.22, min(0.75, float(d_vis.xpos[top_bid, 2]) * 0.50))
            renderer.update_scene(d_vis, camera=cam)
            _add_3d_target_markers(renderer.scene, pt_arr[fi], t_arr[fi], boredom_temp=float(tmp_arr[fi]))
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 280, 20], fill=(12, 16, 24))
            col = (110, 245, 150) if dists[fi] <= HOLD_DIST_M else ((255, 200, 110) if tmp_arr[fi] > 0.5 else (220, 230, 245))
            dr.text((5, 4), f"t={fi*dt:.2f}s err={dists[fi]*100:.1f}cm v={spds[fi]:.2f}", fill=col)
            tiles.append(np.asarray(im))
        row_img = np.concatenate(tiles, axis=1)
        hdr = Image.new("RGB", (row_img.shape[1], 28), (16, 20, 30))
        dh = ImageDraw.Draw(hdr)
        hcol = (100, 250, 145) if solved else (255, 130, 120)
        dh.text(
            (8, 7),
            f"#{m:02d} {labels[m]} ({gnames[pid]} -> {np.round(targets_np[m], 2).tolist()}) | "
            f"{status_tag} | final={final_d*100:.1f}cm | esc={escape_triggers[m]}",
            fill=hcol,
        )
        strip_rows.append(np.concatenate([np.asarray(hdr), row_img], axis=0))

    renderer.close()
    for ce in cpu_envs:
        ce.close()

    bundle["metadata_json"] = np.array(json.dumps(bundle_meta))
    np.savez_compressed(out_dir / "deterministic_eval.npz", **bundle)
    solved_meta = [x for x in bundle_meta if x["category"] == "solved_hold"]
    if solved_meta:
        sb = {"robot": np.array(args.robot), "metadata_json": np.array(json.dumps(solved_meta))}
        for x in solved_meta:
            for kk in ("key", "target_key", "pt_key", "temp_key"):
                sb[x[kk]] = bundle[x[kk]]
        np.savez_compressed(out_dir / "solved_holds.npz", **sb)
    Image.fromarray(np.concatenate(strip_rows, axis=0)).save(out_dir / "eval_filmstrip.png")

    n_solved = sum(1 for r in per_target if r["solved"])
    mean_final = float(np.mean([r["final_err_cm"] for r in per_target]))
    mean_min = float(np.mean([r["min_err_cm"] for r in per_target]))
    tier_solved = (
        [
            sum(1 for r in per_target[0:4] if r["solved"]),
            sum(1 for r in per_target[4:8] if r["solved"]),
            sum(1 for r in per_target[8:12] if r["solved"]),
            sum(1 for r in per_target[12:16] if r["solved"]),
        ]
        if M == 16
        else None
    )
    summary = {
        "n_solved": n_solved,
        "total_targets": M,
        "tier_solved": tier_solved,
        "mean_final_err_cm": round(mean_final, 2),
        "mean_min_err_cm": round(mean_min, 2),
        "wall_sec": round(wall_s, 2),
        "sim_steps": int(total_sim_steps),
        "sim_sps": round(total_sim_steps / max(wall_s, 1e-6), 0),
        "nan_rollout_count": int(nan_rollout_count),
        "per_target": per_target,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n=== FINAL GPU DIAL-MPC + TABU ESCAPE RESULTS ({wall_s:.1f}s, {total_sim_steps/1e6:.1f}M steps, {summary['sim_sps']/1e3:.1f}k/s) ===\n"
        f"Held >=1.0s (<=5cm, <=0.30m/s): {n_solved}/{M}"
        + (f" | Tiers={tier_solved}" if tier_solved is not None else "")
        + f" | mean_final_err={mean_final:.1f}cm | mean_min_err={mean_min:.1f}cm",
        flush=True,
    )
    for r in per_target:
        mark = "HOLD" if r["solved"] else "----"
        print(
            f"  [#{r['id']:02d} {mark}] {r['label']:<22} ({r['part']:<6}) | hold={r['max_hold_sec']:4.2f}s | "
            f"minE={r['min_err_cm']:5.1f}cm | finalE={r['final_err_cm']:5.1f}cm | v={r['final_spd_mps']:.2f} | "
            f"esc={r['escape_triggers']} | minZ={r['min_body_z']:.3f}",
            flush=True,
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Reach & hold any 3D target with any body part via GPU Dial-MPC + Tabu Escape.")
    p.add_argument("--robot", type=str, default="humanoid_neck")
    p.add_argument("--suite", choices=["bench16", "custom"], default="bench16")
    p.add_argument("--part", type=str, default=None, help="Body part name for --suite custom")
    p.add_argument("--target", type=str, default=None, help="x,y,z target in meters for --suite custom")
    p.add_argument("--splines-per-target", type=int, default=None)
    p.add_argument("--frame-skip", type=int, default=10)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--num-knots", type=int, default=7)
    p.add_argument("--replan-every", type=int, default=2)
    p.add_argument("--total-ticks", type=int, default=EP_LEN_DEFAULT)
    p.add_argument("--rounds", type=str, default="0.55,0.12")
    p.add_argument("--stall-replans", type=int, default=12)
    p.add_argument("--escape-replans", type=int, default=12)
    p.add_argument("--save-dir", type=str, default="checkpoints_mjpc_bench16")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.suite == "bench16":
        if args.splines_per_target is None:
            args.splines_per_target = 512
        M = 16
    else:
        if args.part is None or args.target is None:
            p.error("--suite custom requires both --part <name> and --target x,y,z")
        if args.splines_per_target is None:
            args.splines_per_target = 2048
        M = 1

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=M * args.splines_per_target,
        frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.0,
        device=str(device),
    )
    morph = introspect_morphology(gpu_env)

    if args.suite == "bench16":
        part_ids_np, targets_np, labels = resolve_targets(morph)
    else:
        gnames = morph["geom_names"]
        if args.part not in gnames:
            raise ValueError(f"Unknown part '{args.part}'. Valid parts: {gnames}")
        xyz = [float(v.strip()) for v in args.target.split(",")]
        if len(xyz) != 3:
            raise ValueError(f"--target must be 'x,y,z', got '{args.target}'")
        part_ids_np = np.array([gnames.index(args.part)], dtype=np.int64)
        targets_np = np.array([xyz], dtype=np.float32)
        labels = [f"custom_{args.part}_{xyz[0]:.2f}_{xyz[1]:.2f}_{xyz[2]:.2f}"]

    run_batched_reach(gpu_env, morph, part_ids_np, targets_np, labels, args, out_dir)


if __name__ == "__main__":
    main()
