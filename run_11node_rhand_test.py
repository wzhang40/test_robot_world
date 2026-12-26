"""Exhaustive 11-Node (Node 0 + 10 Uniform Targets in (1L)^3) Right-Hand All-Pairs Test.

- Morphology: `humanoid_neck` (`L = 1.1970 m`), tracked body point: `r_hand` (`r_hand_geom` center).
- Targets: 10 points sampled uniformly in `[-0.5 L, +0.5 L]^2 x [0.0, 1.0 L]` (`seed = 42`).
- Planning cost: pure shortest arrival-and-hold time (strictly zero pain, zero fatigue, zero noise).
- Phase 1: Discover canonical holding state `(q_i, v_i, a_i)` for each of the 10 targets (with exact CPU verification).
- Phase 2: 100% exhaustive, unbiased all-pairs (`11 x 10 = 110` ordered pairs) GPU Dial-MPC solve
  (`8` independent random-seed restarts x `S = 128` splines per pair, identical budget for every pair),
  keeping the strictly minimum CPU-verified transition time `w(i -> j)` and exact CPU `qpos` trajectory.
- Graph analysis: Exact all-pairs shortest paths (Floyd-Warshall), shortest-path edge backbone
  (`w(u->v) == D(u,v)`), and node centrality `C(i) = mean_{j != i, D(i,j) < inf} D(i, j)`.
- Saves replayable `.npz` bundles (`watch.py --playable`) + full data checkpoint for plotting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from atlas_5k_core import (
    all_geom_centers_world_cpu,
    all_geom_centers_world_gpu,
    make_spline_basis,
    measure_body_scale,
    resolve_5_body_parts,
    sanity_bad_mask_gpu,
)
from blind_env import BlindRobotEnv
from non_ml_atlas_core import shift_spline_knots_batch
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpu_verify_and_trim(
    robot: str,
    frame_skip: int,
    action_smoothing: float,
    morph: dict[str, Any],
    rhand_gid_local: int,
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    u_seq: np.ndarray,
    target_xyz: np.ndarray,
    pos_tol: float,
    v_calm: float,
    dt: float,
    hold_req: int,
) -> dict[str, Any] | None:
    """Replay `u_seq` on exact fp64 CPU MuJoCo and return trimmed trajectory at earliest `hold_req` calm hold."""
    env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    env.reset(seed=0)
    env.data.qpos[:] = q_start.astype(np.float64)
    env.data.qvel[:] = v_start.astype(np.float64)
    env._smoothed_action[:] = a_start.astype(np.float64)
    mujoco.mj_forward(env.model, env.data)

    r_bids = morph["robot_bids_list"]
    g_lidx = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos = morph["geom_pos"].detach().cpu().numpy()

    p_prev = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
    q_hist = [env.data.qpos.astype(np.float32).copy()]
    pt_hist = [p_prev.astype(np.float32).copy()]
    u_used = []

    streak = 0
    best_err = float(np.linalg.norm(p_prev - target_xyz))

    for t_idx in range(len(u_seq)):
        u = u_seq[t_idx].astype(np.float64)
        env.step(u)
        q_now = env.data.qpos
        v_now = env.data.qvel
        if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))):
            env.close()
            return None
        if np.max(np.abs(q_now)) > 15.0 or np.max(np.abs(v_now)) > 60.0:
            env.close()
            return None

        p_now = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
        d_now = float(np.linalg.norm(p_now - target_xyz))
        spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
        p_prev = p_now

        q_hist.append(q_now.astype(np.float32).copy())
        pt_hist.append(p_now.astype(np.float32).copy())
        u_used.append(u_seq[t_idx].astype(np.float32).copy())
        if d_now < best_err:
            best_err = d_now

        if d_now <= pos_tol and spd_now <= v_calm:
            streak += 1
            if streak >= hold_req:
                n_steps = t_idx + 1
                t_hold_s = round(n_steps * dt, 4)
                t_enter_s = round((n_steps - hold_req + 1) * dt, 4)
                out = {
                    "n_steps": n_steps,
                    "time_s": t_hold_s,
                    "enter_time_s": t_enter_s,
                    "final_err": round(d_now, 5),
                    "final_spd": round(spd_now, 5),
                    "q_end": q_now.astype(np.float32).copy(),
                    "v_end": v_now.astype(np.float32).copy(),
                    "a_end": env._smoothed_action.astype(np.float32).copy(),
                    "q_seq": np.asarray(q_hist, dtype=np.float32),       # (n_steps + 1, nq) includes start frame
                    "pt_seq": np.asarray(pt_hist, dtype=np.float32),     # (n_steps + 1, 3)
                    "u_seq": np.asarray(u_used, dtype=np.float32),       # (n_steps, nu)
                }
                env.close()
                return out
        else:
            streak = 0

    env.close()
    return None


@torch.no_grad()
def solve_batch_shortest_time_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: Any,
    rhand_gid_local: int,
    tasks: list[tuple[int, int, int]],  # [(src_id, dst_id, restart_seed_offset), ...]
    node_q: np.ndarray,
    node_v: np.ndarray,
    node_a: np.ndarray,
    node_xyz: np.ndarray,
    M: int,
    S: int,
    H: int,
    K: int,
    replan_every: int,
    max_ticks: int,
    pos_tol: float,
    v_calm: float,
    hold_req: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    """Run batched shortest-time GPU Dial-MPC on `tasks`, returning GPU-candidate solutions for CPU verification."""
    dev = gpu_env.qpos.device
    N_tot = gpu_env.qpos.shape[0]
    assert M * S <= N_tot, f"M*S={M*S} exceeds N_tot={N_tot}"
    N_act = M * S
    nq, nv, A = scale.nq, scale.nv, scale.act_dim
    dt = scale.dt
    r_bids = morph["robot_bids"]

    B = make_spline_basis(H, K, dev)  # (H, K)
    ids_pad = torch.arange(N_tot, dtype=torch.long, device=dev)
    ar_act = torch.arange(N_act, dtype=torch.long, device=dev)
    ar_m = torch.arange(M, dtype=torch.long, device=dev)

    q_pad_def = torch.as_tensor(node_q[0:1], device=dev).expand(N_tot - N_act, -1) if N_act < N_tot else None
    v_pad_def = torch.as_tensor(node_v[0:1], device=dev).expand(N_tot - N_act, -1) if N_act < N_tot else None
    a_pad_def = torch.as_tensor(node_a[0:1], device=dev).expand(N_tot - N_act, -1) if N_act < N_tot else None

    q_rep_pad = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
    v_rep_pad = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
    a_rep_pad = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
    full_act = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)

    candidates: list[dict[str, Any]] = []

    for b_start in range(0, len(tasks), M):
        chunk = tasks[b_start : b_start + M]
        B_cur = len(chunk)
        torch.manual_seed(base_seed + b_start * 97)

        q_m = torch.zeros((M, nq), dtype=torch.float32, device=dev)
        v_m = torch.zeros((M, nv), dtype=torch.float32, device=dev)
        a_m = torch.zeros((M, A), dtype=torch.float32, device=dev)
        tgt_m = torch.zeros((M, 3), dtype=torch.float32, device=dev)
        active = np.zeros(M, dtype=bool)

        for s, (src_i, dst_i, _) in enumerate(chunk):
            q_m[s] = torch.as_tensor(node_q[src_i], device=dev)
            v_m[s] = torch.as_tensor(node_v[src_i], device=dev)
            a_m[s] = torch.as_tensor(node_a[src_i], device=dev)
            tgt_m[s] = torch.as_tensor(node_xyz[dst_i], device=dev)
            active[s] = True
        for s in range(B_cur, M):
            q_m[s] = torch.as_tensor(node_q[0], device=dev)
            v_m[s] = torch.as_tensor(node_v[0], device=dev)
            a_m[s] = torch.as_tensor(node_a[0], device=dev)

        # Initial hand positions
        q_s0 = torch.as_tensor(node_q[0:1], device=dev).expand(N_tot, -1).clone()
        v_s0 = torch.as_tensor(node_v[0:1], device=dev).expand(N_tot, -1).clone()
        a_s0 = torch.as_tensor(node_a[0:1], device=dev).expand(N_tot, -1).clone()
        q_s0[:M] = q_m
        v_s0[:M] = v_m
        a_s0[:M] = a_m
        gpu_env.branch_from_snapshots(ids_pad, q_s0, v_s0, a_s0, q_jitter=0.0, v_jitter=0.0)
        g0 = all_geom_centers_world_gpu(
            gpu_env.xpos[:M][:, r_bids], gpu_env.xquat[:M][:, r_bids], morph["geom_link_idx"], morph["geom_pos"]
        )
        cur_pt_m = g0[:, rhand_gid_local, :].clone()
        prev_pt_m = cur_pt_m.clone()

        U_mean = a_m.unsqueeze(1).expand(M, K, A).clone()
        u_hist: list[list[np.ndarray]] = [[] for _ in range(M)]
        streak = np.zeros(M, dtype=np.int32)
        slot_tick = np.zeros(M, dtype=np.int32)

        init_sigmas = (0.85, 0.45, 0.20)
        step_sigmas = (0.42,)
        n_iters = (max_ticks + replan_every - 1) // replan_every
        w_h_arr = [((h + 1) / float(H)) ** 2 for h in range(H)]
        sqrt_nq = math.sqrt(float(nq))

        # Stall-triggered Tabu escape so supine starts can tuck/roll to stand for z > 0.85m targets
        MAX_TABU = 4
        tabu_q = torch.zeros((M, MAX_TABU, nq), dtype=torch.float32, device=dev)
        tabu_valid = torch.zeros((M, MAX_TABU), dtype=torch.bool, device=dev)
        tabu_ptr = [0] * M
        recent_best_d = [9.9] * M
        esc_start_d = [9.9] * M
        stall_cnt = [0] * M
        esc_rem = [0] * M
        init_d_np = torch.linalg.norm(cur_pt_m - tgt_m, dim=-1).cpu().numpy()
        for s in range(B_cur):
            recent_best_d[s] = float(init_d_np[s])

        log(f"    [batch {b_start//M + 1}/{math.ceil(len(tasks)/M)}] running {B_cur} parallel solves (M={M}, S={S}, H={H}, max_ticks={max_ticks})...")

        for it in range(n_iters):
            if not active.any():
                break

            cur_d = torch.linalg.norm(cur_pt_m - tgt_m, dim=-1)
            cur_d_np = cur_d.cpu().numpy()
            esc_mask = torch.zeros(M, dtype=torch.bool, device=dev)
            for s in range(B_cur):
                if not active[s]:
                    continue
                cd = float(cur_d_np[s])
                if cd <= 0.14:
                    stall_cnt[s] = 0
                    esc_rem[s] = 0
                    recent_best_d[s] = cd
                elif esc_rem[s] > 0:
                    if cd <= 0.12 or cd < esc_start_d[s] - 0.05:
                        esc_rem[s] = 0
                        stall_cnt[s] = 0
                        recent_best_d[s] = cd
                    else:
                        esc_rem[s] -= 1
                        if esc_rem[s] == 0:
                            recent_best_d[s] = cd
                else:
                    if cd < recent_best_d[s] - 0.015:
                        recent_best_d[s] = cd
                        stall_cnt[s] = 0
                    else:
                        stall_cnt[s] += 1
                        if stall_cnt[s] >= 9:
                            tp = tabu_ptr[s]
                            tabu_q[s, tp].copy_(q_m[s])
                            tabu_valid[s, tp] = True
                            tabu_ptr[s] = (tp + 1) % MAX_TABU
                            esc_start_d[s] = cd
                            esc_rem[s] = 5
                            stall_cnt[s] = 0
                esc_mask[s] = esc_rem[s] > 0

            close_m = cur_d <= 0.14
            close_w = close_m.repeat_interleave(S)
            use_tabu_w = (esc_mask & tabu_valid.any(dim=1)).repeat_interleave(S)
            tabu_q_w = tabu_q.repeat_interleave(S, dim=0)
            tabu_v_w = tabu_valid.repeat_interleave(S, dim=0)
            tgt_act = tgt_m.repeat_interleave(S, dim=0)

            q_rep_pad[:N_act] = q_m.repeat_interleave(S, dim=0)
            v_rep_pad[:N_act] = v_m.repeat_interleave(S, dim=0)
            a_rep_pad[:N_act] = a_m.repeat_interleave(S, dim=0)
            if N_act < N_tot:
                q_rep_pad[N_act:] = q_pad_def
                v_rep_pad[N_act:] = v_pad_def
                a_rep_pad[N_act:] = a_pad_def

            sigmas = init_sigmas if it == 0 else step_sigmas
            for r_idx, sig_base in enumerate(sigmas):
                gpu_env.branch_from_snapshots(ids_pad, q_rep_pad, v_rep_pad, a_rep_pad, q_jitter=0.0, v_jitter=0.0)
                sig_close = 0.18 if r_idx == 0 else 0.05
                sig_m = torch.where(
                    esc_mask,
                    torch.full((M,), 0.85 if r_idx == 0 else 0.20, device=dev),
                    torch.where(close_m, torch.full((M,), sig_close, device=dev), torch.full((M,), sig_base, device=dev)),
                )
                noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
                base_u = U_mean.unsqueeze(1).expand(M, S, K, A).clone()
                if r_idx == 0 and bool(esc_mask.any()) and S >= 2:
                    base_u[torch.where(esc_mask)[0], S // 2 :, :, :] = 0.0
                U_cand = torch.clamp(base_u + noise, -1.0, 1.0)
                U_cand[:, 0, :, :] = U_mean
                U_flat = U_cand.reshape(N_act, K, A)

                R = torch.zeros(N_act, dtype=torch.float32, device=dev)
                ever_bad = torch.zeros(N_act, dtype=torch.bool, device=dev)
                prev_pt_roll = cur_pt_m.repeat_interleave(S, dim=0)
                prev_u = a_rep_pad[:N_act].clone()

                for h in range(H):
                    u_h = torch.einsum("k,nka->na", B[h], U_flat)
                    full_act.zero_()
                    full_act[:N_act] = u_h
                    _, _, nf = gpu_env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
                    bad_h = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:N_act]
                    ever_bad = ever_bad | bad_h

                    g_pts = all_geom_centers_world_gpu(
                        gpu_env.xpos[:N_act][:, r_bids], gpu_env.xquat[:N_act][:, r_bids],
                        morph["geom_link_idx"], morph["geom_pos"],
                    )
                    pt_h = torch.nan_to_num(g_pts[:, rhand_gid_local, :], nan=0.0, posinf=0.0, neginf=0.0)
                    d_h = torch.linalg.norm(pt_h - tgt_act, dim=-1)
                    v_h = torch.linalg.norm((pt_h - prev_pt_roll) / dt, dim=-1)
                    du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                    prev_pt_roll = pt_h
                    prev_u = u_h

                    # Time weight w_h = ((h+1)/H)^2 frees early horizon ticks to tuck/roll/stand,
                    # while +1.6*in_calm at EVERY tick still rewards earliest calm arrival & hold!
                    w_h = w_h_arr[h]
                    in_calm = ((d_h <= pos_tol) & (v_h <= v_calm)).float()
                    in_near = (d_h <= pos_tol).float() * torch.exp(-v_h / 0.25)
                    r_far = w_h * (-1.35 * d_h) + 1.40 * in_calm + 0.45 * in_near - 0.03 * v_h * (d_h <= 0.14).float() - 0.010 * du_sq - 50.0 * bad_h.float()
                    r_close = -1.25 * d_h + 1.85 * in_calm + 0.75 * in_near - 0.13 * v_h - 0.010 * du_sq - 50.0 * bad_h.float()
                    r_norm = torch.where(close_w, r_close, r_far)
                    if h < H - 1 and bool(use_tabu_w.any()):
                        q_cur = torch.nan_to_num(gpu_env.qpos[:N_act], nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(1)
                        dq = torch.linalg.norm(q_cur - tabu_q_w, dim=-1) / sqrt_nq
                        dq = torch.where(tabu_v_w, dq, torch.full_like(dq, 99.0))
                        r_esc = 0.35 * torch.clamp(dq.min(dim=-1).values, 0.0, 3.0) - 0.010 * du_sq - 50.0 * bad_h.float()
                        step_r = torch.where(use_tabu_w, r_esc, r_norm)
                    else:
                        step_r = r_norm
                    if h == H - 1:
                        step_r = step_r - 5.5 * d_h - 0.35 * v_h * (d_h <= 0.12).float() + 1.5 * in_calm

                    R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

                valid = (~ever_bad) & torch.isfinite(R)
                R_ms = R.view(M, S)
                v_ms = valid.view(M, S)
                has_any = v_ms.any(dim=1)
                if bool(has_any.any()):
                    R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                    R_max = R_neg.max(dim=1, keepdim=True).values
                    cnt = v_ms.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                    R_mean = torch.where(v_ms, R_ms, torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                    R_var = torch.where(v_ms, (R_ms - R_mean).pow(2), torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                    temp = torch.clamp(torch.sqrt(R_var) * 0.08, min=1e-4)
                    logits = torch.where(v_ms, (R_neg - R_max) / temp, torch.full_like(R_ms, -1e9))
                    w = F.softmax(logits, dim=1)
                    U_new = torch.clamp((w[:, :, None, None] * U_cand).sum(dim=1), -1.0, 1.0)
                    U_mean = torch.where(has_any.view(M, 1, 1), U_new, U_mean)

            # Execute `replan_every` authoritative steps on GPU
            act_chunk = torch.einsum("hk,mka->mha", B[:replan_every], U_mean)
            q_s0[:M] = q_m
            v_s0[:M] = v_m
            a_s0[:M] = a_m
            gpu_env.branch_from_snapshots(ids_pad, q_s0, v_s0, a_s0, q_jitter=0.0, v_jitter=0.0)

            for si in range(replan_every):
                full_act.zero_()
                full_act[:M] = act_chunk[:, si, :]
                _, _, nf_t = gpu_env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
                bad_m = sanity_bad_mask_gpu(gpu_env, morph, scale, nf_t)[:M]
                g_now = all_geom_centers_world_gpu(
                    gpu_env.xpos[:M][:, r_bids], gpu_env.xquat[:M][:, r_bids],
                    morph["geom_link_idx"], morph["geom_pos"],
                )
                pt_now = g_now[:, rhand_gid_local, :]
                spd_now = torch.linalg.norm(pt_now - prev_pt_m, dim=-1) / dt
                prev_pt_m = pt_now.clone()
                cur_pt_m = pt_now.clone()

                d_np = torch.linalg.norm(pt_now - tgt_m, dim=-1).cpu().numpy()
                s_np = spd_now.cpu().numpy()
                b_np = bad_m.cpu().numpy()
                u_np = act_chunk[:, si, :].cpu().numpy()

                for s in range(B_cur):
                    if not active[s]:
                        continue
                    slot_tick[s] += 1
                    u_hist[s].append(u_np[s].copy())
                    if b_np[s]:
                        active[s] = False
                        continue
                    if d_np[s] <= pos_tol and s_np[s] <= v_calm:
                        streak[s] += 1
                        # Collect slightly extra pad (+3 ticks) so fp64 CPU verify has margin if 1 tick off
                        if streak[s] >= hold_req + 2:
                            src_i, dst_i, r_seed = chunk[s]
                            candidates.append({
                                "src": src_i,
                                "dst": dst_i,
                                "restart": r_seed,
                                "gpu_ticks": int(slot_tick[s]),
                                "u_seq": np.asarray(u_hist[s], dtype=np.float32),
                            })
                            active[s] = False
                    else:
                        streak[s] = 0
                    if active[s] and slot_tick[s] >= max_ticks:
                        # Also pass near-threshold late finishers to CPU verify just in case streak>=hold_req already hit
                        if streak[s] >= hold_req:
                            src_i, dst_i, r_seed = chunk[s]
                            candidates.append({
                                "src": src_i,
                                "dst": dst_i,
                                "restart": r_seed,
                                "gpu_ticks": int(slot_tick[s]),
                                "u_seq": np.asarray(u_hist[s], dtype=np.float32),
                            })
                        active[s] = False

            q_m = gpu_env.qpos[:M].clone()
            v_m = gpu_env.qvel[:M].clone()
            a_m = gpu_env.smoothed_action[:M].clone()
            U_mean = shift_spline_knots_batch(U_mean, replan_every, H, K, B)

    return candidates


def save_playable_npz(out_path: Path, robot: str, clips: list[dict[str, Any]]) -> None:
    arrays: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    for idx, c in enumerate(clips):
        kq = f"qpos_{idx:03d}"
        kt = f"tgt_{idx:03d}"
        kp = f"pt_{idx:03d}"
        arrays[kq] = c["qpos"].astype(np.float32)
        arrays[kt] = c["tgt"].astype(np.float32)
        arrays[kp] = c["pt"].astype(np.float32)
        meta.append({
            "id": idx,
            "key": kq,
            "target_key": kt,
            "pt_key": kp,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "steps": idx,
        })
    arrays["metadata_json"] = np.array(json.dumps(meta))
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="11-Node (1L)^3 Right-Hand Exhaustive All-Pairs Shortest-Time Test")
    p.add_argument("--robot", type=str, default="humanoid_neck")
    p.add_argument("--num-targets", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-dir", type=str, default="test_11node_rhand")
    p.add_argument("--restarts-p1", type=int, default=12)
    p.add_argument("--restarts-p2", type=int, default=4)
    p.add_argument("--hold-req", type=int, default=10)
    args = p.parse_args()

    t_global = time.perf_counter()
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    frame_skip = 10
    action_smoothing = 0.55
    N_GPU = 8192

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N_GPU, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    cpu0 = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu0.reset(seed=0)
    dt = float(cpu0.model.opt.timestep * cpu0.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)
    pnames, pgids = resolve_5_body_parts(morph)
    rhand_idx_5 = list(pnames).index("r_hand")
    rhand_gid_local = int(pgids[rhand_idx_5])

    # Settle Node 0 (initial supine state) for 25 zero-action ticks (1.0 s)
    for _ in range(25):
        cpu0.step(np.zeros(scale.act_dim, dtype=np.float32))
    q_home = cpu0.data.qpos.astype(np.float32).copy()
    v_home = cpu0.data.qvel.astype(np.float32).copy()
    a_home = cpu0._smoothed_action.astype(np.float32).copy()
    p0_rhand = all_geom_centers_world_cpu(
        cpu0.data, morph["robot_bids_list"],
        morph["geom_link_idx"].detach().cpu().numpy(),
        morph["geom_pos"].detach().cpu().numpy(),
    )[rhand_gid_local].astype(np.float32)
    cpu0.close()

    L = float(scale.L_span)
    pos_tol = float(scale.pos_tol)  # 0.05028 m (~5.0 cm)
    v_calm = float(scale.v_calm)    # 0.3427 m/s

    # Sample 10 targets uniformly in (1L)^3 = [-0.5 L, +0.5 L]^2 x [0.0, 1.0 L]
    rng = np.random.default_rng(args.seed)
    K_tgt = int(args.num_targets)
    pts_10 = np.stack(
        [
            rng.uniform(-0.5 * L, 0.5 * L, size=K_tgt),
            rng.uniform(-0.5 * L, 0.5 * L, size=K_tgt),
            rng.uniform(0.0, 1.0 * L, size=K_tgt),
        ],
        axis=-1,
    ).astype(np.float32)
    # Sort 1..10 by altitude z for clean readability (uniform i.i.d. set is invariant to relabeling)
    order_z = np.argsort(pts_10[:, 2])
    pts_10 = pts_10[order_z]

    n_nodes = 1 + K_tgt  # 11
    node_xyz = np.zeros((n_nodes, 3), dtype=np.float32)
    node_xyz[0] = p0_rhand
    node_xyz[1:] = pts_10

    log(
        f"=== 11-NODE (1L)^3 RIGHT-HAND TEST | L={L:.4f}m | pos_tol={pos_tol*100:.2f}cm | "
        f"v_calm={v_calm:.3f}m/s | hold_req={args.hold_req} ticks ({args.hold_req*dt:.2f}s) ==="
    )
    for i in range(n_nodes):
        tag = "Node 0 (init r_hand)" if i == 0 else f"Node {i:2d} (target)    "
        log(f"  {tag}: xyz = ({node_xyz[i,0]:+.3f}, {node_xyz[i,1]:+.3f}, {node_xyz[i,2]:.3f}) m")

    node_q = np.zeros((n_nodes, scale.nq), dtype=np.float32)
    node_v = np.zeros((n_nodes, scale.nv), dtype=np.float32)
    node_a = np.zeros((n_nodes, scale.act_dim), dtype=np.float32)
    node_solved = np.zeros(n_nodes, dtype=bool)

    node_q[0], node_v[0], node_a[0] = q_home, v_home, a_home
    node_solved[0] = True

    # ------------------------------------------------------------------
    # PHASE 1: Establish Canonical Holding State (q_i, v_i, a_i) for Nodes 1..10
    # ------------------------------------------------------------------
    # Phase 1 Wave 1: M=16 x S=512 = 8,192 worlds (10 targets + extra tries on highest 6 targets in ONE batch!)
    t_p1 = time.perf_counter()
    p1_tasks = [(0, dst, 0) for dst in range(1, n_nodes)] + [(0, dst, 1) for dst in range(max(1, n_nodes - 6), n_nodes)]
    log(f"Phase 1 (Wave 1 from Node 0): {len(p1_tasks)} parallel tries (M=16, S=512, H=28, max_ticks=200)")
    cands_p1 = solve_batch_shortest_time_gpu(
        gpu_env, morph, scale, rhand_gid_local, p1_tasks,
        node_q, node_v, node_a, node_xyz,
        M=16, S=512, H=28, K=7, replan_every=2, max_ticks=200,
        pos_tol=pos_tol, v_calm=v_calm, hold_req=args.hold_req, base_seed=1000 + args.seed,
    )
    best_p1: dict[int, dict[str, Any]] = {}
    for c in cands_p1:
        ver = cpu_verify_and_trim(
            args.robot, frame_skip, action_smoothing, morph, rhand_gid_local,
            node_q[c["src"]], node_v[c["src"]], node_a[c["src"]],
            c["u_seq"], node_xyz[c["dst"]], pos_tol, v_calm, dt, args.hold_req,
        )
        if ver is not None:
            dst = int(c["dst"])
            if dst not in best_p1 or ver["time_s"] < best_p1[dst]["time_s"]:
                best_p1[dst] = {**ver, "src": int(c["src"]), "dst": dst}

    for dst, sol in best_p1.items():
        node_q[dst] = sol["q_end"]
        node_v[dst] = sol["v_end"]
        node_a[dst] = sol["a_end"]
        node_solved[dst] = True

    unsolved = [i for i in range(1, n_nodes) if not node_solved[i]]
    if unsolved:
        # Multi-hop climb wave: start from highest solved states with S=512!
        solved_srcs = sorted([i for i in range(n_nodes) if node_solved[i]], key=lambda s: node_xyz[s, 2], reverse=True)
        w2_tasks = []
        for dst in unsolved:
            for src in solved_srcs[:4]:
                w2_tasks.append((src, dst, 0))
        w2_tasks = w2_tasks[:16]
        log(f"Phase 1 (Wave 2 chaining from elevated {solved_srcs[:4]} -> unsolved {unsolved}): {len(w2_tasks)} tries (M=16, S=512, max_ticks=210)")
        cands_w2 = solve_batch_shortest_time_gpu(
            gpu_env, morph, scale, rhand_gid_local, w2_tasks,
            node_q, node_v, node_a, node_xyz,
            M=16, S=512, H=28, K=7, replan_every=2, max_ticks=210,
            pos_tol=pos_tol, v_calm=v_calm, hold_req=args.hold_req, base_seed=5000 + args.seed,
        )
        for c in cands_w2:
            ver = cpu_verify_and_trim(
                args.robot, frame_skip, action_smoothing, morph, rhand_gid_local,
                node_q[c["src"]], node_v[c["src"]], node_a[c["src"]],
                c["u_seq"], node_xyz[c["dst"]], pos_tol, v_calm, dt, args.hold_req,
            )
            if ver is not None:
                dst = int(c["dst"])
                if (not node_solved[dst]) or (dst in best_p1 and ver["time_s"] < best_p1[dst]["time_s"]):
                    best_p1[dst] = {**ver, "src": int(c["src"]), "dst": dst}
                    node_q[dst] = ver["q_end"]
                    node_v[dst] = ver["v_end"]
                    node_a[dst] = ver["a_end"]
                    node_solved[dst] = True

    log(f"Phase 1 done in {time.perf_counter()-t_p1:.1f}s | Solved states: {int(node_solved.sum())}/{n_nodes} ({[i for i in range(n_nodes) if node_solved[i]]})")

    # ------------------------------------------------------------------
    # PHASE 2: 100% Exhaustive, Unbiased All-Pairs (11 x 10 = 110 pairs)
    # Every pair (i, j) with solved i != j gets IDENTICAL solver effort!
    # ------------------------------------------------------------------
    t_p2 = time.perf_counter()
    # If any previously unsolved destination `dst` gets solved during Phase 2,
    # immediately promote it (`node_solved[dst] = True`) and test its outgoing pairs with identical budget!
    tested_sources: set[int] = set()
    best_edges: dict[tuple[int, int], dict[str, Any]] = {}
    n_cpu_verified = 0
    n_pairs_tested = 0

    while True:
        new_srcs = [i for i in range(n_nodes) if node_solved[i] and i not in tested_sources]
        if not new_srcs:
            break
        wave_tasks: list[tuple[int, int, int]] = []
        for i in new_srcs:
            tested_sources.add(i)
            for j in range(n_nodes):
                if i == j:
                    continue
                for r in range(args.restarts_p2):
                    wave_tasks.append((i, j, r))
        n_wave_pairs = len(wave_tasks) // max(args.restarts_p2, 1)
        n_pairs_tested += n_wave_pairs
        log(
            f"Phase 2 (EXHAUSTIVE ALL-PAIRS from sources {new_srcs}): {n_wave_pairs} pairs x {args.restarts_p2} restarts = "
            f"{len(wave_tasks)} solves (M=64, S=128, H=26, max_ticks=130 [5.2s], identical budget!)"
        )
        cands_p2 = solve_batch_shortest_time_gpu(
            gpu_env, morph, scale, rhand_gid_local, wave_tasks,
            node_q, node_v, node_a, node_xyz,
            M=64, S=128, H=26, K=7, replan_every=2, max_ticks=130,
            pos_tol=pos_tol, v_calm=v_calm, hold_req=args.hold_req, base_seed=9000 + args.seed + n_pairs_tested * 13,
        )
        for c in cands_p2:
            src, dst = int(c["src"]), int(c["dst"])
            ver = cpu_verify_and_trim(
                args.robot, frame_skip, action_smoothing, morph, rhand_gid_local,
                node_q[src], node_v[src], node_a[src],
                c["u_seq"], node_xyz[dst], pos_tol, v_calm, dt, args.hold_req,
            )
            if ver is not None:
                n_cpu_verified += 1
                key = (src, dst)
                if key not in best_edges or ver["time_s"] < best_edges[key]["time_s"]:
                    best_edges[key] = {**ver, "src": src, "dst": dst, "restart": int(c["restart"])}
                if not node_solved[dst]:
                    log(f"  [PROMOTED] Node #{dst} (z={node_xyz[dst,2]:.2f}m) solved via #{src}->#{dst} ({ver['time_s']:.2f}s)! Queuing its outgoing pairs.")
                    node_q[dst] = ver["q_end"]
                    node_v[dst] = ver["v_end"]
                    node_a[dst] = ver["a_end"]
                    node_solved[dst] = True

    log(
        f"Phase 2 done in {time.perf_counter()-t_p2:.1f}s | GPU hits={len(cands_p2)} -> CPU-verified={n_cpu_verified} -> "
        f"Unique solved pairs: {len(best_edges)}/{n_pairs_tested} ({100.0*len(best_edges)/max(n_pairs_tested,1):.1f}%)"
    )

    # ------------------------------------------------------------------
    # PHASE 3: Exact All-Pairs Shortest Paths, Centrality & Shortest-Path Edge Filter
    # ------------------------------------------------------------------
    W_direct = np.full((n_nodes, n_nodes), np.inf, dtype=np.float64)
    np.fill_diagonal(W_direct, 0.0)
    for (u, v), e in best_edges.items():
        W_direct[u, v] = float(e["time_s"])

    # Exact Floyd-Warshall APSP
    D_apsp = W_direct.copy()
    nxt_hop = np.full((n_nodes, n_nodes), -1, dtype=np.int32)
    for u in range(n_nodes):
        for v in range(n_nodes):
            if u != v and np.isfinite(W_direct[u, v]):
                nxt_hop[u, v] = v
    for k in range(n_nodes):
        for i in range(n_nodes):
            if not np.isfinite(D_apsp[i, k]):
                continue
            for j in range(n_nodes):
                if not np.isfinite(D_apsp[k, j]):
                    continue
                cand = D_apsp[i, k] + D_apsp[k, j]
                if cand + 1e-9 < D_apsp[i, j]:
                    D_apsp[i, j] = cand
                    nxt_hop[i, j] = nxt_hop[i, k]

    # Identify edges on AT LEAST ONE shortest path:
    # Condition 1: exists (s != t) with D(s,t) < inf s.t. D(s,u) + W(u,v) + D(v,t) <= D(s,t) + 1e-9
    # Condition 2: W(u,v) <= D(u,v) + 1e-9
    sp_edges: list[tuple[int, int]] = []
    pruned_edges: list[tuple[int, int]] = []
    edge_sp_pair_count: dict[tuple[int, int], int] = {}

    for (u, v), e in sorted(best_edges.items()):
        w_uv = float(e["time_s"])
        cnt_pairs = 0
        for s in range(n_nodes):
            if not np.isfinite(D_apsp[s, u]):
                continue
            for t in range(n_nodes):
                if s == t or not np.isfinite(D_apsp[v, t]) or not np.isfinite(D_apsp[s, t]):
                    continue
                if D_apsp[s, u] + w_uv + D_apsp[v, t] <= D_apsp[s, t] + 1e-9:
                    cnt_pairs += 1
        cond1 = cnt_pairs > 0
        cond2 = w_uv <= D_apsp[u, v] + 1e-9
        assert cond1 == cond2, f"Theorem check failed on ({u}->{v}): cond1={cond1}, cond2={cond2}"
        edge_sp_pair_count[(u, v)] = cnt_pairs
        if cond1:
            sp_edges.append((u, v))
        else:
            pruned_edges.append((u, v))

    # Centrality: C(i) = average of minimum time to reach all other reachable nodes
    centrality: list[dict[str, Any]] = []
    # Also compute C_no0(i) excluding j=0 just in case Node 0 is viewed as start-only
    for i in range(n_nodes):
        reach_js = [j for j in range(n_nodes) if j != i and np.isfinite(D_apsp[i, j])]
        reach_no0 = [j for j in range(1, n_nodes) if j != i and np.isfinite(D_apsp[i, j])]
        c_val = float(np.mean([D_apsp[i, j] for j in reach_js])) if reach_js else float("inf")
        c_no0 = float(np.mean([D_apsp[i, j] for j in reach_no0])) if reach_no0 else float("inf")
        in_js = [j for j in range(n_nodes) if j != i and np.isfinite(D_apsp[j, i])]
        centrality.append({
            "node": i,
            "xyz": [round(float(x), 4) for x in node_xyz[i]],
            "state_solved": bool(node_solved[i]),
            "reachable_out_count": len(reach_js),
            "reachable_in_count": len(in_js),
            "direct_out_deg": int(sum(1 for (u, _) in best_edges if u == i)),
            "direct_in_deg": int(sum(1 for (_, v) in best_edges if v == i)),
            "sp_out_deg": int(sum(1 for (u, _) in sp_edges if u == i)),
            "sp_in_deg": int(sum(1 for (_, v) in sp_edges if v == i)),
            "centrality_avg_min_time_s": round(c_val, 4) if math.isfinite(c_val) else None,
            "centrality_targets_1_10_only_s": round(c_no0, 4) if math.isfinite(c_no0) else None,
        })

    log(f"APSP & Shortest-Path Filter: {len(best_edges)} direct edges -> {len(sp_edges)} on >=1 shortest path ({len(pruned_edges)} slower direct edges pruned)")
    for row in sorted(centrality, key=lambda r: (r["centrality_avg_min_time_s"] is None, r["centrality_avg_min_time_s"] or 1e9)):
        c_s = f"{row['centrality_avg_min_time_s']:.3f}s" if row["centrality_avg_min_time_s"] is not None else "inf"
        log(
            f"  Node #{row['node']:2d} (z={row['xyz'][2]:.2f}m): C = {c_s:6s} | "
            f"reach={row['reachable_out_count']:2d}/10 | direct=({row['direct_out_deg']:2d} out,{row['direct_in_deg']:2d} in) | "
            f"SP_backbone=({row['sp_out_deg']:2d} out,{row['sp_in_deg']:2d} in)"
        )

    # ------------------------------------------------------------------
    # Save Replayable Simulator Bundles (`watch.py --playable`)
    # ------------------------------------------------------------------
    # 1) Shortest-path backbone bundle (11 node states + all shortest-path edges!)
    sp_clips: list[dict[str, Any]] = []
    # First include brief 1.0s live CPU holds of the 11 states in centrality rank order? Keep chronological 0..10 + SP edges!
    for (u, v) in sorted(sp_edges, key=lambda uv: (centrality[uv[0]]["centrality_avg_min_time_s"] or 999.0, best_edges[uv]["time_s"])):
        e = best_edges[(u, v)]
        T_frames = len(e["q_seq"])
        tgt_rep = np.repeat(node_xyz[v : v + 1], T_frames, axis=0)
        sp_clips.append({
            "qpos": e["q_seq"],
            "tgt": tgt_rep,
            "pt": e["pt_seq"],
            "category": "shortest_path_edge",
            "title": f"SP Edge #{u} -> #{v} ({e['time_s']:.2f}s | used by {edge_sp_pair_count[(u,v)]} shortest paths)",
            "subtitle": f"enter={e['enter_time_s']:.2f}s + {args.hold_req}t hold | finalErr={e['final_err']*100:.1f}cm | tgt_z={node_xyz[v,2]:.2f}m",
        })
    save_playable_npz(out_dir / "shortest_path_edges_playable.npz", args.robot, sp_clips)

    all_clips: list[dict[str, Any]] = []
    for (u, v), e in sorted(best_edges.items()):
        T_frames = len(e["q_seq"])
        tgt_rep = np.repeat(node_xyz[v : v + 1], T_frames, axis=0)
        on_sp = (u, v) in edge_sp_pair_count and edge_sp_pair_count[(u, v)] > 0
        all_clips.append({
            "qpos": e["q_seq"],
            "tgt": tgt_rep,
            "pt": e["pt_seq"],
            "category": "sp_edge" if on_sp else "pruned_direct",
            "title": f"Direct #{u} -> #{v} ({e['time_s']:.2f}s) [{'ON SHORTEST PATH' if on_sp else f'PRUNED: APSP={D_apsp[u,v]:.2f}s'}]",
            "subtitle": f"finalErr={e['final_err']*100:.1f}cm | sp_pairs={edge_sp_pair_count.get((u,v),0)}",
        })
    save_playable_npz(out_dir / "all_pairs_playable.npz", args.robot, all_clips)

    # Save summary JSON & full .pt for plotting
    summary = {
        "robot": args.robot,
        "L_span_m": round(L, 5),
        "cube_bounds_m": {
            "x": [round(-0.5 * L, 4), round(0.5 * L, 4)],
            "y": [round(-0.5 * L, 4), round(0.5 * L, 4)],
            "z": [0.0, round(1.0 * L, 4)],
        },
        "seed": args.seed,
        "dt_s": dt,
        "frame_skip": frame_skip,
        "action_smoothing": action_smoothing,
        "pos_tol_m": round(pos_tol, 5),
        "v_calm_mps": round(v_calm, 5),
        "hold_req_ticks": args.hold_req,
        "restarts_p1": args.restarts_p1,
        "restarts_p2": args.restarts_p2,
        "n_nodes": n_nodes,
        "n_states_solved": int(node_solved.sum()),
        "n_pairs_tested": n_pairs_tested,
        "n_direct_edges_solved": len(best_edges),
        "n_apsp_reachable_pairs": int(np.sum(np.isfinite(D_apsp)) - n_nodes),
        "n_shortest_path_edges": len(sp_edges),
        "n_pruned_direct_edges": len(pruned_edges),
        "wall_sec": round(time.perf_counter() - t_global, 2),
        "centrality_by_node": centrality,
        "shortest_path_edges": [
            {
                "src": u, "dst": v,
                "time_s": best_edges[(u, v)]["time_s"],
                "enter_time_s": best_edges[(u, v)]["enter_time_s"],
                "sp_pairs_using_edge": edge_sp_pair_count[(u, v)],
                "final_err_cm": round(best_edges[(u, v)]["final_err"] * 100.0, 2),
            }
            for (u, v) in sp_edges
        ],
        "pruned_direct_edges": [
            {
                "src": u, "dst": v,
                "direct_time_s": best_edges[(u, v)]["time_s"],
                "faster_apsp_time_s": round(float(D_apsp[u, v]), 4),
            }
            for (u, v) in pruned_edges
        ],
    }
    (out_dir / "summary_11node.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    torch.save(
        {
            "summary": summary,
            "node_xyz": node_xyz,
            "node_q": node_q,
            "node_v": node_v,
            "node_a": node_a,
            "node_solved": node_solved,
            "W_direct": W_direct,
            "D_apsp": D_apsp,
            "nxt_hop": nxt_hop,
            "sp_edges": sp_edges,
            "pruned_edges": pruned_edges,
            "edge_sp_pair_count": edge_sp_pair_count,
            "best_edges": best_edges,
            "rhand_gid_local": rhand_gid_local,
        },
        out_dir / "results_11node.pt",
    )
    log(f"=== COMPLETE in {time.perf_counter()-t_global:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
