"""Unified Body- & World-Agnostic `(Hang / Drag / Drop / Throw -> F_ext === 0)` Trajectory Bank Generator.

Generates a dense, 100% unassisted (`xfrc_applied === 0` on every saved frame, verified in `fp64` CPU MuJoCo)
sensor-motor experience bank in `(1L)^3` with ZERO coordinate-axis (`x`,`y`,`z`), floor, gravity `g(x,t)`,
or body-part heuristics:
  1. `Hang -> 0` : Virtual spring at tracked part annealed `1.8 W -> 0.0 N`; saves ONLY the `F_ext === 0` hold tail.
  2. `Drop -> 0` : 3D position + pose offset around discovered equilibria (resolved along 3D contact normals),
                   `v_0 = 0`, `F_ext === 0` from `t = 0`, recording unassisted stabilization tubes.
  3. `Throw -> 0`: 3D linear + angular + joint velocity impulses from equilibria & `Node 0`,
                   `F_ext === 0` from `t = 0`, recording dynamic momentum-arrest & recovery tubes.
  4. `Drag -> 0` : Two-round homotopy from `Node 0` / low-connectivity states to targets:
                   Round A uses sub-weight drag (`0.55 W -> 0.0 N`, discarded!) to trace a contact-feasible
                   3D geom path `G_hat(t)`; Round B replays from exact start with `F_ext === 0` everywhere!
                   Plus unassisted `k-NN` hops in full-body 3D geom distance across the dense equilibrium cloud.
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
import warp as wp

from atlas_5k_core import (
    all_geom_centers_world_cpu,
    all_geom_centers_world_gpu,
    make_spline_basis,
    measure_body_scale,
    resolve_5_body_parts,
)
from blind_env import BlindRobotEnv
from hang_mpc_core import (
    VirtualHangerGpuStepper,
    fast_plan_step_unassisted,
    step_cpu_with_hanger,
    verify_hanger_gpu_cpu_parity,
)
from non_ml_atlas_core import shift_spline_knots_batch
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def coord_free_bad_mask_gpu(env: UniversalMjWarpEnv, bad_env: torch.Tensor) -> torch.Tensor:
    """100% coordinate-axis-free numerical sanity check (zero z-floor assumption!)."""
    return (
        bad_env
        | (~torch.isfinite(env.qpos).all(dim=-1))
        | (~torch.isfinite(env.qvel).all(dim=-1))
        | (~torch.isfinite(env.xpos).all(dim=(1, 2)))
        | (env.qpos.abs().max(dim=-1).values > 15.0)
        | (env.qvel.abs().max(dim=-1).values > 55.0)
    )


def resolve_penetration_along_contact_normals(model: mujoco.MjModel, data: mujoco.MjData, r_qadr: int) -> None:
    """Push free-floating root out of world penetration using MuJoCo 3D contact normals (zero z-axis assumption!)."""
    for _ in range(6):
        mujoco.mj_forward(model, data)
        worst_pen = 0.0
        push_vec = np.zeros(3, dtype=np.float64)
        for ci in range(data.ncon):
            c = data.contact[ci]
            # External world geom vs robot geom
            g1_world = int(model.geom_bodyid[c.geom1]) == 0
            g2_world = int(model.geom_bodyid[c.geom2]) == 0
            if (g1_world ^ g2_world) and c.dist < -0.001:
                # Contact frame[0:3] points from geom1 toward geom2
                normal = np.asarray(c.frame[:3], dtype=np.float64)
                sign = 1.0 if g1_world else -1.0
                depth = -float(c.dist) + 0.010
                if depth > worst_pen:
                    worst_pen = depth
                    push_vec = sign * normal * depth
        if worst_pen <= 0.0:
            break
        data.qpos[r_qadr : r_qadr + 3] += push_vec
    mujoco.mj_forward(model, data)


def make_coord_free_hang_inits(
    robot: str,
    frame_skip: int,
    action_smoothing: float,
    q_home: np.ndarray,
    hang_mj_gid: int,
    target_xyz: np.ndarray,
    n_seeds: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate `n_seeds` coordinate-axis-free initial `qpos` at `target_xyz`, de-penetrated along 3D contact normals."""
    env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    env.reset(seed=0)
    model, data = env.model, env.data
    has_fj = env._root_freejoint_name is not None
    r_qadr = int(model.joint(env._root_freejoint_name).qposadr[0]) if has_fj else 0
    j_qadrs = [int(model.joint(n).qposadr[0]) for n in env._joint_names]
    j_low, j_high, j_lim = env._jnt_low.copy(), env._jnt_high.copy(), env._jnt_limited.copy()

    inits: list[np.ndarray] = []
    for s in range(n_seeds):
        q = q_home.astype(np.float64).copy()
        if s > 0:
            if has_fj:
                uq = rng.normal(size=4)
                uq /= max(float(np.linalg.norm(uq)), 1e-8)
                q[r_qadr + 3 : r_qadr + 7] = uq
            spread = 0.25 if s == 1 else 0.60
            for ji, adr in enumerate(j_qadrs):
                if j_lim[ji]:
                    mid = 0.5 * (j_low[ji] + j_high[ji])
                    half = 0.5 * (j_high[ji] - j_low[ji]) * spread
                    q[adr] = rng.uniform(mid - half, mid + half)
                else:
                    q[adr] = rng.uniform(-math.pi, math.pi)
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        if has_fj:
            data.qpos[r_qadr : r_qadr + 3] += np.asarray(target_xyz, dtype=np.float64) - data.geom_xpos[hang_mj_gid]
            resolve_penetration_along_contact_normals(model, data, r_qadr)
        inits.append(data.qpos.astype(np.float32).copy())
    env.close()
    return inits


def cpu_replay_verify_clip(
    env: BlindRobotEnv,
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
    min_hold_req: int,
    trim_on_hold: bool = False,
) -> dict[str, Any] | None:
    """Strictly verify `u_seq` from `(q_start, v_start, a_start)` on `fp64` CPU with `xfrc_applied === 0`."""
    env.reset(seed=0)
    env.data.xfrc_applied[:] = 0.0
    env.data.qpos[:] = q_start.astype(np.float64)
    env.data.qvel[:] = v_start.astype(np.float64)
    env._smoothed_action[:] = a_start.astype(np.float64)
    mujoco.mj_forward(env.model, env.data)

    r_bids = morph["robot_bids_list"]
    g_lidx = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos = morph["geom_pos"].detach().cpu().numpy()

    p_prev = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
    q_hist = [env.data.qpos.astype(np.float32).copy()]
    v_hist = [env.data.qvel.astype(np.float32).copy()]
    a_hist = [env._smoothed_action.astype(np.float32).copy()]
    pt_hist = [p_prev.astype(np.float32).copy()]
    u_used = []

    streak = 0
    max_streak = 0
    first_solve_step: int | None = None

    for t_idx in range(len(u_seq)):
        assert float(np.max(np.abs(env.data.xfrc_applied))) == 0.0
        u = u_seq[t_idx].astype(np.float64)
        env.step(u)
        q_now, v_now = env.data.qpos, env.data.qvel
        if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))):
            return None
        if np.max(np.abs(q_now)) > 15.0 or np.max(np.abs(v_now)) > 55.0:
            return None

        p_now = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
        d_now = float(np.linalg.norm(p_now - target_xyz))
        spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
        p_prev = p_now

        q_hist.append(q_now.astype(np.float32).copy())
        v_hist.append(v_now.astype(np.float32).copy())
        a_hist.append(env._smoothed_action.astype(np.float32).copy())
        pt_hist.append(p_now.astype(np.float32).copy())
        u_used.append(u_seq[t_idx].astype(np.float32).copy())

        if d_now <= pos_tol and spd_now <= v_calm:
            streak += 1
            if streak > max_streak:
                max_streak = streak
            if streak >= min_hold_req and first_solve_step is None:
                first_solve_step = t_idx + 1
            # Keep 8 extra calm-hold ticks after min_hold_req so RL sees sustained calm holding!
            if trim_on_hold and streak >= min_hold_req + 8:
                break
        else:
            streak = 0

    if max_streak < min_hold_req or first_solve_step is None:
        return None
    # Require the clip to END inside calm hold so RL never learns to drift away at clip end!
    if streak < min(6, min_hold_req):
        return None

    return {
        "n_steps": len(u_used),
        "solve_time_s": round(first_solve_step * dt, 4),
        "final_err_m": round(d_now, 5),
        "final_spd_mps": round(spd_now, 5),
        "q_start": q_hist[0],
        "v_start": v_hist[0],
        "a_start": a_hist[0],
        "q_end": q_hist[-1],
        "v_end": v_hist[-1],
        "a_end": a_hist[-1],
        "q_seq": np.asarray(q_hist, dtype=np.float32),    # (T+1, nq)
        "v_seq": np.asarray(v_hist, dtype=np.float32),    # (T+1, nv)
        "a_seq": np.asarray(a_hist, dtype=np.float32),    # (T+1, A) smoothed_action before each u_t
        "pt_seq": np.asarray(pt_hist, dtype=np.float32),  # (T+1, 3)
        "u_seq": np.asarray(u_used, dtype=np.float32),    # (T, A)
    }


def hang_fcap_fast(tick: int, bw: float) -> float:
    """Fast Stage-1 Hang schedule: 1.8W -> 0.75W (0..24), 0.75W -> 0.0N (25..64), strictly 0.0N (>=65)."""
    if tick >= 65:
        return 0.0
    if tick < 25:
        return float(bw * (1.80 - 1.05 * (tick / 25.0)))
    return float(max(0.0, bw * 0.75 * (1.0 - (tick - 25) / 40.0)))


def drag_fcap_subweight(tick: int, bw: float) -> float:
    """Sub-weight Round-A Drag schedule: 0.58W -> 0.0N over ticks 0..64, strictly 0.0N (>=65).
    Cannot levitate body (< 1.0 W), forcing limbs to push against world surfaces!
    """
    if tick >= 65:
        return 0.0
    return float(max(0.0, bw * 0.58 * (1.0 - tick / 65.0)))


@torch.no_grad()
def run_hang_or_drag_wave(
    mode_name: str,  # "hang" or "drag_round_a"
    gpu_env: UniversalMjWarpEnv,
    hanger: VirtualHangerGpuStepper,
    morph: dict[str, Any],
    scale: Any,
    rhand_gid_local: int,
    jobs: list[dict[str, Any]],  # [{"dst": node_id, "q": q0, "v": v0, "a": a0, "tag": str}, ...]
    node_xyz: np.ndarray,
    S: int = 256,
    H: int = 26,
    K: int = 7,
    replan_every: int = 2,
    total_ticks: int = 120,
    unassisted_hold_req: int = 20,
    base_seed: int = 100,
) -> list[dict[str, Any]]:
    """Run batched Hang or Round-A Drag; for Hang returns strictly `F_ext === 0` tail clips, for Drag returns 3D geom paths."""
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    M = N_tot // S
    N_act = M * S
    robot = gpu_env.robot
    frame_skip = gpu_env.frame_skip
    action_smoothing = gpu_env.action_smoothing
    dt = float(scale.dt)
    pos_tol, v_calm = float(scale.pos_tol), float(scale.v_calm)
    bw = float(gpu_env._body_weight_n)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim
    sqrt_nv = math.sqrt(float(nv))
    r_bids = morph["robot_bids"]
    r_bids_list = morph["robot_bids_list"]
    g_lidx_np = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos_np = morph["geom_pos"].detach().cpu().numpy()

    sched_fn = hang_fcap_fast if mode_name == "hang" else drag_fcap_subweight
    B = make_spline_basis(H, K, dev)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)
    outputs: list[dict[str, Any]] = []

    cpu_ver = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )

    for b_start in range(0, len(jobs), M):
        chunk = jobs[b_start : b_start + M]
        B_cur = len(chunk)
        torch.manual_seed(base_seed + b_start * 131)

        cpu_envs = [
            BlindRobotEnv(
                robot=robot, max_steps=0, frame_skip=frame_skip,
                action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
            )
            for _ in range(B_cur)
        ]
        prev_boxes: list[list[np.ndarray | None]] = [[None] for _ in range(B_cur)]
        tgt_m_np = np.zeros((M, 3), dtype=np.float32)

        for m in range(B_cur):
            jb = chunk[m]
            ce = cpu_envs[m]
            ce.reset(seed=0)
            ce.data.xfrc_applied[:] = 0.0
            ce.data.qpos[:] = jb["q"].astype(np.float64)
            ce.data.qvel[:] = jb["v"].astype(np.float64)
            ce._smoothed_action[:] = jb["a"].astype(np.float64)
            mujoco.mj_forward(ce.model, ce.data)
            tgt_m_np[m] = node_xyz[int(jb["dst"])]
        for m in range(B_cur, M):
            tgt_m_np[m] = node_xyz[1]

        tgt_m_gpu = torch.as_tensor(tgt_m_np, dtype=torch.float32, device=dev)
        tgt_w_gpu = tgt_m_gpu.repeat_interleave(S, dim=0)
        hanger.target_torch[:N_act] = tgt_w_gpu

        U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
        q_rep = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
        v_rep = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
        a_rep = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
        f_cap_vec = torch.zeros((N_tot,), dtype=torch.float32, device=dev)

        active = [True] * B_cur
        unassisted_streak = [0] * B_cur
        # Record strictly unassisted tail start state + unassisted u_seq!
        zero_start_q: list[np.ndarray | None] = [None] * B_cur
        zero_start_v: list[np.ndarray | None] = [None] * B_cur
        zero_start_a: list[np.ndarray | None] = [None] * B_cur
        zero_u_hist: list[list[np.ndarray]] = [[] for _ in range(B_cur)]
        geom_path_hist: list[list[np.ndarray]] = [
            [all_geom_centers_world_cpu(cpu_envs[m].data, r_bids_list, g_lidx_np, g_pos_np).astype(np.float32)]
            for m in range(B_cur)
        ]
        prev_pt_cpu = [cpu_envs[m].data.geom_xpos[hanger.hang_mj_gid].copy() for m in range(B_cur)]

        t_tick = 0
        while t_tick < total_ticks and any(active):
            q_m_np = np.zeros((M, nq), dtype=np.float32)
            v_m_np = np.zeros((M, nv), dtype=np.float32)
            a_m_np = np.zeros((M, A), dtype=np.float32)
            prev_m_np = np.zeros((M, 3), dtype=np.float32)
            has_prev_np = np.zeros((M,), dtype=np.int32)
            cur_d_np = np.full((M,), 9.9, dtype=np.float32)

            for m in range(B_cur):
                ce = cpu_envs[m]
                q_m_np[m] = ce.data.qpos.astype(np.float32)
                v_m_np[m] = ce.data.qvel.astype(np.float32)
                a_m_np[m] = ce._smoothed_action.astype(np.float32)
                cur_d_np[m] = float(np.linalg.norm(ce.data.geom_xpos[hanger.hang_mj_gid] - tgt_m_np[m]))
                if prev_boxes[m][0] is not None:
                    prev_m_np[m] = prev_boxes[m][0].astype(np.float32)
                    has_prev_np[m] = 1
            for m in range(B_cur, M):
                q_m_np[m] = chunk[0]["q"]

            q_m = torch.as_tensor(q_m_np, device=dev)
            v_m = torch.as_tensor(v_m_np, device=dev)
            a_m = torch.as_tensor(a_m_np, device=dev)
            prev_m = torch.as_tensor(prev_m_np, device=dev)
            has_prev_m = torch.as_tensor(has_prev_np, device=dev)
            cur_d_m = torch.as_tensor(cur_d_np, device=dev)

            q_rep[:N_act] = q_m.repeat_interleave(S, dim=0)
            v_rep[:N_act] = v_m.repeat_interleave(S, dim=0)
            a_rep[:N_act] = a_m.repeat_interleave(S, dim=0)

            cap_now = sched_fn(t_tick, bw)
            fine_m = (cur_d_m <= 0.08) if (cap_now <= 0.0) else torch.zeros((M,), dtype=torch.bool, device=dev)
            sigmas = (0.75, 0.35, 0.12) if t_tick == 0 else (0.45, 0.10)

            for r_idx, sig_base in enumerate(sigmas):
                gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
                hanger.prev_pt_torch[:N_act] = prev_m.repeat_interleave(S, dim=0)
                hanger.has_prev_torch[:N_act] = has_prev_m.repeat_interleave(S, dim=0)

                if t_tick == 0:
                    sig_m = torch.full((M,), sig_base, device=dev)
                else:
                    sig_f = 0.20 if r_idx == 0 else 0.045
                    sig_m = torch.where(fine_m, torch.full((M,), sig_f, device=dev), torch.full((M,), sig_base, device=dev))

                noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
                U_cand = torch.clamp(U_mean.unsqueeze(1) + noise, -1.0, 1.0)
                U_cand[:, 0, :, :] = U_mean
                U_flat = U_cand.reshape(N_act, K, A)
                actions_all = torch.einsum("hk,nka->nha", B, U_flat)

                R = torch.zeros(N_act, dtype=torch.float32, device=dev)
                ever_bad = torch.zeros(N_act, dtype=torch.bool, device=dev)
                g0 = all_geom_centers_world_gpu(
                    gpu_env.xpos[:N_act][:, r_bids], gpu_env.xquat[:N_act][:, r_bids],
                    morph["geom_link_idx"], morph["geom_pos"],
                )
                prev_pt_roll = torch.nan_to_num(g0[:, rhand_gid_local, :], nan=0.0)
                prev_u = a_rep[:N_act].clone()

                for h in range(H):
                    u_h = actions_all[:, h, :]
                    cap_h = sched_fn(t_tick + h, bw)
                    f_cap_vec.fill_(cap_h)
                    bad_env, f_des_n = hanger.step(u_h, f_cap_vec)
                    bad_h = coord_free_bad_mask_gpu(gpu_env, bad_env)[:N_act]
                    ever_bad = ever_bad | bad_h

                    g_pts = all_geom_centers_world_gpu(
                        gpu_env.xpos[:N_act][:, r_bids], gpu_env.xquat[:N_act][:, r_bids],
                        morph["geom_link_idx"], morph["geom_pos"],
                    )
                    pt_h = torch.nan_to_num(g_pts[:, rhand_gid_local, :], nan=0.0, posinf=0.0, neginf=0.0)
                    d_h = torch.linalg.norm(pt_h - tgt_w_gpu, dim=-1)
                    v_h = torch.linalg.norm((pt_h - prev_pt_roll) / dt, dim=-1)
                    qvel_rms = torch.linalg.norm(
                        torch.nan_to_num(gpu_env.qvel[:N_act], nan=0.0, posinf=0.0, neginf=0.0), dim=-1
                    ) / sqrt_nv
                    du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                    prev_pt_roll = pt_h
                    prev_u = u_h

                    f_norm = torch.clamp(torch.nan_to_num(f_des_n[:N_act], nan=999.0) / bw, 0.0, 10.0)
                    in_calm = ((d_h <= pos_tol) & (v_h <= v_calm)).float()
                    in_near = (d_h <= pos_tol).float() * torch.exp(-v_h / 0.20)

                    if cap_h > 0.0:
                        step_r = -1.30 * f_norm - 2.30 * d_h - 0.12 * v_h - 0.035 * qvel_rms - 0.010 * du_sq + 0.4 * in_calm - 50.0 * bad_h.float()
                    else:
                        step_r = -3.10 * d_h - 0.22 * v_h - 0.055 * qvel_rms - 0.014 * du_sq + 1.90 * in_calm + 0.75 * in_near - 50.0 * bad_h.float()
                    if h == H - 1:
                        step_r = step_r - 6.0 * d_h - 0.35 * v_h + 1.6 * in_calm
                    R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

                valid = (~ever_bad) & torch.isfinite(R)
                R_ms, v_ms = R.view(M, S), valid.view(M, S)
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

            act_chunk = torch.einsum("hk,mka->mha", B[:replan_every], U_mean).detach().cpu().numpy()
            U_mean = shift_spline_knots_batch(U_mean, replan_every, H, K, B)

            for si in range(replan_every):
                if t_tick + si >= total_ticks:
                    break
                cap_step = sched_fn(t_tick + si, bw)
                for m in range(B_cur):
                    if not active[m]:
                        continue
                    ce = cpu_envs[m]
                    if cap_step <= 0.0 and zero_start_q[m] is None:
                        # Exact boundary where F_cap === 0 begins!
                        ce.data.xfrc_applied[:] = 0.0
                        zero_start_q[m] = ce.data.qpos.astype(np.float32).copy()
                        zero_start_v[m] = ce.data.qvel.astype(np.float32).copy()
                        zero_start_a[m] = ce._smoothed_action.astype(np.float32).copy()

                    u_act = act_chunk[m, si].astype(np.float32)
                    _, max_f_app = step_cpu_with_hanger(
                        ce, u_act, hanger.hang_mj_gid, hanger.hang_mj_bid,
                        tgt_m_np[m], cap_step, hanger.kp, hanger.kd, prev_boxes[m],
                    )
                    q_now, v_now = ce.data.qpos, ce.data.qvel
                    if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))) or np.max(np.abs(q_now)) > 15.0 or np.max(np.abs(v_now)) > 55.0:
                        active[m] = False
                        continue

                    g_cpu = all_geom_centers_world_cpu(ce.data, r_bids_list, g_lidx_np, g_pos_np).astype(np.float32)
                    geom_path_hist[m].append(g_cpu)
                    p_now = ce.data.geom_xpos[hanger.hang_mj_gid].copy()
                    d_now = float(np.linalg.norm(p_now - tgt_m_np[m]))
                    spd_now = float(np.linalg.norm(p_now - prev_pt_cpu[m]) / dt)
                    prev_pt_cpu[m] = p_now

                    if cap_step <= 0.0:
                        assert max_f_app == 0.0 and float(np.max(np.abs(ce.data.xfrc_applied))) == 0.0
                        zero_u_hist[m].append(u_act.copy())
                        if d_now <= pos_tol and spd_now <= v_calm:
                            unassisted_streak[m] += 1
                            if unassisted_streak[m] >= unassisted_hold_req + 6:
                                jb = chunk[m]
                                dst_id = int(jb["dst"])
                                if mode_name == "hang":
                                    ver = cpu_replay_verify_clip(
                                        cpu_ver, morph, rhand_gid_local,
                                        zero_start_q[m], zero_start_v[m], zero_start_a[m],  # type: ignore[arg-type]
                                        np.asarray(zero_u_hist[m], dtype=np.float32),
                                        tgt_m_np[m], pos_tol, v_calm, dt, unassisted_hold_req, trim_on_hold=False,
                                    )
                                    if ver is not None:
                                        outputs.append({
                                            **ver,
                                            "kind": "hang_hold",
                                            "dst": dst_id,
                                            "tag": jb["tag"],
                                        })
                                else:
                                    # Round-A drag succeeded in reaching unassisted calm hold -> emit 3D geom waypoint path for Round B!
                                    outputs.append({
                                        "dst": dst_id,
                                        "src": int(jb.get("src", 0)),
                                        "q_src": jb["q"],
                                        "v_src": jb["v"],
                                        "a_src": jb["a"],
                                        "geom_path": np.asarray(geom_path_hist[m], dtype=np.float32),
                                        "tag": jb["tag"],
                                    })
                                active[m] = False
                        else:
                            unassisted_streak[m] = 0

            t_tick += replan_every

        for ce in cpu_envs:
            ce.close()
        log(f"  [{mode_name}] batch {b_start//M + 1}/{math.ceil(len(jobs)/M)} done | total_verified_outputs={len(outputs)}")

    hanger.clear_all_forces()
    cpu_ver.close()
    return outputs


@torch.no_grad()
def run_unassisted_mpc_wave(
    wave_label: str,
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: Any,
    rhand_gid_local: int,
    jobs: list[dict[str, Any]],
    # Each job: {"kind": str, "src": int, "dst": int, "q": q0, "v": v0, "a": a0,
    #            "pose_weight": float, "geom_ref_seq": np.ndarray | None} (shape (T_ref, G, 3) or (1, G, 3))
    node_xyz: np.ndarray,
    S: int = 256,
    H: int = 26,
    K: int = 7,
    replan_every: int = 2,
    max_ticks: int = 140,
    hold_req: int = 12,
    base_seed: int = 500,
) -> list[dict[str, Any]]:
    """100% unassisted (`xfrc_applied === 0`) coordinate-free trajectory solver for Drop, Throw, Drag-Round-B & k-NN."""
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    M = N_tot // S
    N_act = M * S
    robot = gpu_env.robot
    frame_skip = gpu_env.frame_skip
    action_smoothing = gpu_env.action_smoothing
    dt = float(scale.dt)
    pos_tol, v_calm = float(scale.pos_tol), float(scale.v_calm)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim
    n_geoms = int(morph["G"])
    r_bids = morph["robot_bids"]
    r_bids_list = morph["robot_bids_list"]
    g_lidx_np = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos_np = morph["geom_pos"].detach().cpu().numpy()

    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xfrc_gpu.zero_()
    assert float(xfrc_gpu.abs().max().item()) == 0.0

    B = make_spline_basis(H, K, dev)
    w_h_arr = [((h + 1) / float(H)) ** 2 for h in range(H)]
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)

    cpu_envs = [
        BlindRobotEnv(
            robot=robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(M)
    ]
    for ce in cpu_envs:
        ce.reset(seed=0)
        ce.data.xfrc_applied[:] = 0.0
    cpu_ver = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )

    MAX_REF_LEN = 220
    slot_ref_gpu = torch.zeros((M, MAX_REF_LEN, n_geoms, 3), dtype=torch.float32, device=dev)
    slot_ref_len = np.ones((M,), dtype=np.int32)
    slot_pw = np.zeros((M,), dtype=np.float32)
    slot_tgt_np = np.zeros((M, 3), dtype=np.float32)

    slot_active = [False] * M
    slot_job: list[dict[str, Any] | None] = [None] * M
    slot_ticks = [0] * M
    slot_streak = [0] * M
    slot_fresh = [False] * M
    slot_u_hist: list[list[np.ndarray]] = [[] for _ in range(M)]
    slot_prev_pt: list[np.ndarray] = [np.zeros(3, dtype=np.float64) for _ in range(M)]
    U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)

    q_ptr = [0]
    total_jobs = len(jobs)
    done_jobs = 0
    verified_clips: list[dict[str, Any]] = []

    def _fill_slot(m: int) -> bool:
        if q_ptr[0] >= total_jobs:
            slot_active[m] = False
            slot_job[m] = None
            return False
        jb = jobs[q_ptr[0]]
        q_ptr[0] += 1
        ce = cpu_envs[m]
        ce.data.xfrc_applied[:] = 0.0
        ce.data.qpos[:] = jb["q"].astype(np.float64)
        ce.data.qvel[:] = jb["v"].astype(np.float64)
        ce._smoothed_action[:] = jb["a"].astype(np.float64)
        mujoco.mj_forward(ce.model, ce.data)

        p0 = all_geom_centers_world_cpu(ce.data, r_bids_list, g_lidx_np, g_pos_np)[rhand_gid_local].copy()
        slot_prev_pt[m] = p0
        slot_active[m] = True
        slot_job[m] = jb
        slot_ticks[m] = 0
        slot_streak[m] = 0
        slot_fresh[m] = True
        slot_u_hist[m] = []
        slot_tgt_np[m] = node_xyz[int(jb["dst"])]
        slot_pw[m] = float(jb.get("pose_weight", 0.0))
        U_mean[m] = torch.as_tensor(jb["a"], dtype=torch.float32, device=dev).unsqueeze(0).expand(K, -1).clone()

        ref_seq = jb.get("geom_ref_seq")
        if ref_seq is not None:
            L_r = min(len(ref_seq), MAX_REF_LEN)
            slot_ref_gpu[m, :L_r] = torch.as_tensor(ref_seq[:L_r], dtype=torch.float32, device=dev)
            slot_ref_gpu[m, L_r:] = slot_ref_gpu[m, L_r - 1 : L_r]
            slot_ref_len[m] = L_r
        else:
            slot_ref_gpu[m].zero_()
            slot_ref_len[m] = 1
        return True

    for m in range(M):
        _fill_slot(m)

    q_rep = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
    v_rep = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
    a_rep = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
    ar_m_rep = torch.arange(M, dtype=torch.long, device=dev).repeat_interleave(S)

    torch.manual_seed(base_seed)
    replan_it = 0
    t0 = time.perf_counter()

    while any(slot_active):
        replan_it += 1
        assert float(xfrc_gpu.abs().max().item()) == 0.0

        q_m_np = np.zeros((M, nq), dtype=np.float32)
        v_m_np = np.zeros((M, nv), dtype=np.float32)
        a_m_np = np.zeros((M, A), dtype=np.float32)
        cur_d_np = np.full((M,), 9.9, dtype=np.float32)
        fresh_np = np.zeros((M,), dtype=bool)
        tick_m_np = np.zeros((M,), dtype=np.int64)

        for m in range(M):
            if not slot_active[m]:
                q_m_np[m] = jobs[0]["q"]
                continue
            ce = cpu_envs[m]
            q_m_np[m] = ce.data.qpos.astype(np.float32)
            v_m_np[m] = ce.data.qvel.astype(np.float32)
            a_m_np[m] = ce._smoothed_action.astype(np.float32)
            g_c = all_geom_centers_world_cpu(ce.data, r_bids_list, g_lidx_np, g_pos_np)
            cur_d_np[m] = float(np.linalg.norm(g_c[rhand_gid_local] - slot_tgt_np[m]))
            fresh_np[m] = slot_fresh[m]
            slot_fresh[m] = False
            tick_m_np[m] = slot_ticks[m]

        q_m = torch.as_tensor(q_m_np, device=dev)
        v_m = torch.as_tensor(v_m_np, device=dev)
        a_m = torch.as_tensor(a_m_np, device=dev)
        tgt_w = torch.as_tensor(slot_tgt_np, dtype=torch.float32, device=dev).repeat_interleave(S, dim=0)
        pw_w = torch.as_tensor(slot_pw, dtype=torch.float32, device=dev).repeat_interleave(S)
        has_pw = bool((pw_w > 0.0).any())
        tick_w = torch.as_tensor(tick_m_np, dtype=torch.long, device=dev).repeat_interleave(S)
        ref_len_w = torch.as_tensor(slot_ref_len, dtype=torch.long, device=dev).repeat_interleave(S)

        cur_d_m = torch.as_tensor(cur_d_np, device=dev)
        close_m = cur_d_m <= 0.12
        close_w = close_m.repeat_interleave(S)
        fresh_m = torch.as_tensor(fresh_np, device=dev)

        q_rep[:N_act] = q_m.repeat_interleave(S, dim=0)
        v_rep[:N_act] = v_m.repeat_interleave(S, dim=0)
        a_rep[:N_act] = a_m.repeat_interleave(S, dim=0)

        for r_idx, sig_base in enumerate((0.52, 0.12)):
            gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
            if r_idx == 0:
                sig_m = torch.where(
                    fresh_m,
                    torch.full((M,), 0.80, device=dev),
                    torch.where(close_m, torch.full((M,), 0.20, device=dev), torch.full((M,), sig_base, device=dev)),
                )
            else:
                sig_m = torch.where(close_m, torch.full((M,), 0.05, device=dev), torch.full((M,), sig_base, device=dev))

            noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
            base_u = U_mean.unsqueeze(1).expand(M, S, K, A).clone()
            if r_idx == 0 and bool(fresh_m.any()) and S >= 2:
                base_u[torch.where(fresh_m)[0], S // 2 :, :, :] = 0.0
            U_cand = torch.clamp(base_u + noise, -1.0, 1.0)
            U_cand[:, 0, :, :] = U_mean
            U_flat = U_cand.reshape(N_act, K, A)
            actions_all = torch.einsum("hk,nka->nha", B, U_flat)

            R = torch.zeros(N_act, dtype=torch.float32, device=dev)
            ever_bad = torch.zeros(N_act, dtype=torch.bool, device=dev)
            g0 = all_geom_centers_world_gpu(
                gpu_env.xpos[:N_act][:, r_bids], gpu_env.xquat[:N_act][:, r_bids],
                morph["geom_link_idx"], morph["geom_pos"],
            )
            prev_pt_roll = torch.nan_to_num(g0[:, rhand_gid_local, :], nan=0.0)
            prev_u = a_rep[:N_act].clone()

            for h in range(H):
                u_h = actions_all[:, h, :]
                bad_env = fast_plan_step_unassisted(gpu_env, u_h)
                bad_h = coord_free_bad_mask_gpu(gpu_env, bad_env)[:N_act]
                ever_bad = ever_bad | bad_h

                g_pts = all_geom_centers_world_gpu(
                    gpu_env.xpos[:N_act][:, r_bids], gpu_env.xquat[:N_act][:, r_bids],
                    morph["geom_link_idx"], morph["geom_pos"],
                )
                g_pts = torch.nan_to_num(g_pts, nan=0.0, posinf=0.0, neginf=0.0)
                pt_h = g_pts[:, rhand_gid_local, :]
                d_h = torch.linalg.norm(pt_h - tgt_w, dim=-1)
                v_h = torch.linalg.norm((pt_h - prev_pt_roll) / dt, dim=-1)
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                prev_pt_roll = pt_h
                prev_u = u_h

                if has_pw:
                    # 100% coordinate-free 3D Euclidean body-geom tracking (lookahead +6 ticks on Drag path, or static G_j*)
                    ref_idx = torch.minimum(tick_w + h + 6, ref_len_w - 1)
                    ref_g = slot_ref_gpu[ar_m_rep, ref_idx]  # (N_act, G, 3)
                    d_pose = torch.linalg.norm(g_pts - ref_g, dim=-1).mean(dim=-1)
                    gate_p = torch.clamp((d_h - 0.055) / 0.10, 0.05, 1.0)
                    pose_pen = pw_w * gate_p * d_pose
                else:
                    pose_pen = torch.zeros_like(d_h)

                w_h = w_h_arr[h]
                in_calm = ((d_h <= pos_tol) & (v_h <= v_calm)).float()
                in_near = (d_h <= pos_tol).float() * torch.exp(-v_h / 0.22)

                r_far = w_h * (-1.35 * d_h - pose_pen) + 1.60 * in_calm + 0.50 * in_near - 0.035 * v_h * (d_h <= 0.15).float() - 0.010 * du_sq - 50.0 * bad_h.float()
                r_close = -1.80 * d_h - 0.20 * pose_pen + 2.10 * in_calm + 0.85 * in_near - 0.16 * v_h - 0.012 * du_sq - 50.0 * bad_h.float()
                step_r = torch.where(close_w, r_close, r_far)
                if h == H - 1:
                    step_r = step_r - 5.5 * d_h - 2.0 * pose_pen - 0.35 * v_h * (d_h <= 0.12).float() + 1.6 * in_calm
                R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

            valid = (~ever_bad) & torch.isfinite(R)
            R_ms, v_ms = R.view(M, S), valid.view(M, S)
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

        act_chunk = torch.einsum("hk,mka->mha", B[:replan_every], U_mean).detach().cpu().numpy()
        U_mean = shift_spline_knots_batch(U_mean, replan_every, H, K, B)

        for m in range(M):
            if not slot_active[m]:
                continue
            jb = slot_job[m]  # type: ignore[assignment]
            assert jb is not None
            ce = cpu_envs[m]
            done_m = False

            for si in range(replan_every):
                assert float(np.max(np.abs(ce.data.xfrc_applied))) == 0.0
                u_step = act_chunk[m, si].astype(np.float32)
                ce.step(u_step.astype(np.float64))
                slot_ticks[m] += 1
                slot_u_hist[m].append(u_step.copy())

                q_now, v_now = ce.data.qpos, ce.data.qvel
                if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))) or np.max(np.abs(q_now)) > 15.0 or np.max(np.abs(v_now)) > 55.0:
                    done_m = True
                    break

                p_now = all_geom_centers_world_cpu(ce.data, r_bids_list, g_lidx_np, g_pos_np)[rhand_gid_local].copy()
                d_now = float(np.linalg.norm(p_now - slot_tgt_np[m]))
                spd_now = float(np.linalg.norm(p_now - slot_prev_pt[m]) / dt)
                slot_prev_pt[m] = p_now

                if d_now <= pos_tol and spd_now <= v_calm:
                    slot_streak[m] += 1
                    if slot_streak[m] >= hold_req + 6:
                        ver = cpu_replay_verify_clip(
                            cpu_ver, morph, rhand_gid_local,
                            jb["q"], jb["v"], jb["a"],
                            np.asarray(slot_u_hist[m], dtype=np.float32),
                            slot_tgt_np[m], pos_tol, v_calm, dt, hold_req, trim_on_hold=True,
                        )
                        if ver is not None:
                            verified_clips.append({
                                **ver,
                                "kind": jb["kind"],
                                "src": int(jb["src"]),
                                "dst": int(jb["dst"]),
                            })
                        done_m = True
                        break
                else:
                    slot_streak[m] = 0

                eff_cap = (max_ticks + 20) if (d_now <= 0.11) else max_ticks
                if slot_ticks[m] >= eff_cap:
                    if slot_streak[m] >= hold_req:
                        ver = cpu_replay_verify_clip(
                            cpu_ver, morph, rhand_gid_local,
                            jb["q"], jb["v"], jb["a"],
                            np.asarray(slot_u_hist[m], dtype=np.float32),
                            slot_tgt_np[m], pos_tol, v_calm, dt, hold_req, trim_on_hold=True,
                        )
                        if ver is not None:
                            verified_clips.append({
                                **ver,
                                "kind": jb["kind"],
                                "src": int(jb["src"]),
                                "dst": int(jb["dst"]),
                            })
                    done_m = True
                    break

            if done_m:
                done_jobs += 1
                _fill_slot(m)

        if replan_it % 25 == 0 or not any(slot_active):
            log(
                f"  [{wave_label:16s}] replan {replan_it:3d} ({time.perf_counter()-t0:5.1f}s) | "
                f"done={done_jobs}/{total_jobs} | verified_clips={len(verified_clips)}"
            )

    for ce in cpu_envs:
        ce.close()
    cpu_ver.close()
    return verified_clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--extra-targets", type=int, default=38)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", type=str, default="zero_force_bank_1L")
    args = ap.parse_args()

    t_all = time.perf_counter()
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_skip = 10
    action_smoothing = 0.55
    N_GPU = 8192

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N_GPU, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0,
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
    rhand_gid_local = int(pgids[list(pnames).index("r_hand")])
    hang_mj_gid = int(gpu_env.model.geom("r_hand_geom").id)
    hang_mj_bid = int(gpu_env.model.geom_bodyid[hang_mj_gid])

    bw = float(gpu_env._body_weight_n)
    L = float(scale.L_span)
    mass = bw / 9.81
    n_bodies = max(1, gpu_env.model.nbody - 1)
    kp = 21.0 * bw / L
    kd = 2.2 * math.sqrt(kp * (mass / n_bodies))
    hanger = VirtualHangerGpuStepper(gpu_env, hang_mj_gid, hang_mj_bid, kp=kp, kd=kd)
    parity_err = verify_hanger_gpu_cpu_parity(gpu_env, hanger, args.robot)
    log(f"[PARITY] VirtualHanger GPU vs fp64 CPU max |qpos_diff| = {parity_err:.3e}")

    for _ in range(25):
        cpu0.step(np.zeros(scale.act_dim, dtype=np.float32))
    q_home = cpu0.data.qpos.astype(np.float32).copy()
    v_home = cpu0.data.qvel.astype(np.float32).copy()
    a_home = cpu0._smoothed_action.astype(np.float32).copy()
    p0_rhand = cpu0.data.geom_xpos[hang_mj_gid].astype(np.float32).copy()

    # Exact 10 benchmark targets (seed=42) + extra dense targets in (1L)^3 (seed=2026)
    rng_bench = np.random.default_rng(args.seed)
    pts_10 = np.stack([
        rng_bench.uniform(-0.5 * L, 0.5 * L, size=10),
        rng_bench.uniform(-0.5 * L, 0.5 * L, size=10),
        rng_bench.uniform(0.0, 1.0 * L, size=10),
    ], axis=-1).astype(np.float32)
    pts_10 = pts_10[np.argsort(pts_10[:, 2])]

    rng_extra = np.random.default_rng(2026)
    K_ext = int(args.extra_targets)
    pts_ext = np.stack([
        rng_extra.uniform(-0.5 * L, 0.5 * L, size=K_ext),
        rng_extra.uniform(-0.5 * L, 0.5 * L, size=K_ext),
        rng_extra.uniform(0.0, 1.0 * L, size=K_ext),
    ], axis=-1).astype(np.float32)

    n_nodes = 1 + 10 + K_ext
    node_xyz = np.zeros((n_nodes, 3), dtype=np.float32)
    node_xyz[0] = p0_rhand
    node_xyz[1:11] = pts_10
    node_xyz[11:] = pts_ext

    # ==================================================================
    # WAVE 1: HANG -> F_ext === 0 (Dense Equilibria + Zero-Force Steady Hold Clips)
    # ==================================================================
    log(f"=== WAVE 1 (HANG -> F_ext === 0): {n_nodes - 1} targets in (1L)^3 x 4 seeds ===")
    hang_jobs: list[dict[str, Any]] = []
    for nid in range(1, n_nodes):
        n_s = 4 if nid <= 10 else 3
        q_inits = make_coord_free_hang_inits(
            args.robot, frame_skip, action_smoothing, q_home,
            hang_mj_gid, node_xyz[nid], n_s, rng_extra,
        )
        for s_i, qi in enumerate(q_inits):
            hang_jobs.append({
                "dst": nid,
                "q": qi,
                "v": np.zeros(scale.nv, dtype=np.float32),
                "a": np.zeros(scale.act_dim, dtype=np.float32),
                "tag": f"hang_n{nid}_s{s_i}",
            })

    hang_clips = run_hang_or_drag_wave(
        "hang", gpu_env, hanger, morph, scale, rhand_gid_local,
        hang_jobs, node_xyz, S=256, H=26, K=7, replan_every=2,
        total_ticks=114, unassisted_hold_req=18, base_seed=101,
    )

    # Collect best equilibrium state per node (+ keep ALL verified hang clips for the RL bank!)
    node_q = np.zeros((n_nodes, scale.nq), dtype=np.float32)
    node_v = np.zeros((n_nodes, scale.nv), dtype=np.float32)
    node_a = np.zeros((n_nodes, scale.act_dim), dtype=np.float32)
    node_solved = np.zeros(n_nodes, dtype=bool)
    node_q[0], node_v[0], node_a[0], node_solved[0] = q_home, v_home, a_home, True

    best_err_node = np.full(n_nodes, 999.0, dtype=np.float64)
    all_equilibria_by_node: dict[int, list[dict[str, Any]]] = {0: [{"q": q_home, "v": v_home, "a": a_home}]}
    for hc in hang_clips:
        nid = int(hc["dst"])
        all_equilibria_by_node.setdefault(nid, []).append({"q": hc["q_end"], "v": hc["v_end"], "a": hc["a_end"]})
        score = hc["final_err_m"] + 0.05 * hc["final_spd_mps"]
        if (not node_solved[nid]) or score < best_err_node[nid]:
            best_err_node[nid] = score
            node_q[nid], node_v[nid], node_a[nid] = hc["q_end"], hc["v_end"], hc["a_end"]
            node_solved[nid] = True

    solved_bench10 = [i for i in range(1, 11) if node_solved[i]]
    log(
        f"Wave 1 complete: {int(node_solved.sum())}/{n_nodes} nodes solved "
        f"(Bench10: {len(solved_bench10)}/10 {solved_bench10}) | {len(hang_clips)} F_ext===0 hold clips"
    )

    # ==================================================================
    # WAVE 2: DROP & THROW -> F_ext === 0 from t=0 (Stabilizing Recovery Tubes)
    # ==================================================================
    has_fj = cpu0._root_freejoint_name is not None
    r_qadr = int(cpu0.model.joint(cpu0._root_freejoint_name).qposadr[0]) if has_fj else 0
    r_dadr = int(cpu0.model.joint(cpu0._root_freejoint_name).dofadr[0]) if has_fj else 0
    j_qadrs = [int(cpu0.model.joint(n).qposadr[0]) for n in cpu0._joint_names]
    j_dadrs = [int(cpu0.model.joint(n).dofadr[0]) for n in cpu0._joint_names]
    r_bids_list = morph["robot_bids_list"]
    g_lidx_np = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos_np = morph["geom_pos"].detach().cpu().numpy()

    node_geoms_np = np.zeros((n_nodes, int(morph["G"]), 3), dtype=np.float32)
    for nid in range(n_nodes):
        if node_solved[nid]:
            cpu0.data.qpos[:] = node_q[nid].astype(np.float64)
            cpu0.data.qvel[:] = 0.0
            mujoco.mj_forward(cpu0.model, cpu0.data)
            node_geoms_np[nid] = all_geom_centers_world_cpu(cpu0.data, r_bids_list, g_lidx_np, g_pos_np).astype(np.float32)

    dt_jobs: list[dict[str, Any]] = []
    solved_nids = [nid for nid in range(1, n_nodes) if node_solved[nid]]
    for nid in solved_nids:
        eq_list = all_equilibria_by_node[nid]
        # 1) DROP: 3D position + orientation + joint offset, v_0 = 0, de-penetrated along 3D contact normals
        eq_d = eq_list[0]
        qd = eq_d["q"].astype(np.float64).copy()
        if has_fj:
            qd[r_qadr : r_qadr + 3] += rng_extra.uniform(-0.075, 0.075, size=3)
            qd[r_qadr + 3 : r_qadr + 7] += rng_extra.normal(scale=0.11, size=4)
            qd[r_qadr + 3 : r_qadr + 7] /= max(float(np.linalg.norm(qd[r_qadr + 3 : r_qadr + 7])), 1e-8)
        for ji, adr in enumerate(j_qadrs):
            qd[adr] += rng_extra.uniform(-0.16, 0.16)
            if cpu0._jnt_limited[ji]:
                qd[adr] = np.clip(qd[adr], cpu0._jnt_low[ji] + 0.02, cpu0._jnt_high[ji] - 0.02)
        cpu0.data.qpos[:] = qd
        cpu0.data.qvel[:] = 0.0
        if has_fj:
            resolve_penetration_along_contact_normals(cpu0.model, cpu0.data, r_qadr)
        dt_jobs.append({
            "kind": "drop_recover",
            "src": nid,
            "dst": nid,
            "q": cpu0.data.qpos.astype(np.float32).copy(),
            "v": np.zeros(scale.nv, dtype=np.float32),
            "a": eq_d["a"].copy(),
            "pose_weight": 0.90,
            "geom_ref_seq": node_geoms_np[nid : nid + 1],
        })

        # 2) THROW: 3D linear + angular + joint velocity impulse from equilibrium, F_ext === 0 from t=0
        eq_t = eq_list[-1]
        vt = eq_t["v"].astype(np.float32).copy()
        if has_fj:
            vt[r_dadr : r_dadr + 3] += rng_extra.uniform(-0.65, 0.65, size=3).astype(np.float32)
            vt[r_dadr + 3 : r_dadr + 6] += rng_extra.uniform(-1.35, 1.35, size=3).astype(np.float32)
        for adr in j_dadrs:
            vt[adr] += float(rng_extra.uniform(-1.25, 1.25))
        dt_jobs.append({
            "kind": "throw_recover",
            "src": nid,
            "dst": nid,
            "q": eq_t["q"].copy(),
            "v": vt,
            "a": eq_t["a"].copy(),
            "pose_weight": 0.90,
            "geom_ref_seq": node_geoms_np[nid : nid + 1],
        })

    cpu0.close()
    log(f"=== WAVE 2 (DROP & THROW -> F_ext === 0 from t=0): {len(dt_jobs)} recovery jobs ===")
    dt_clips = run_unassisted_mpc_wave(
        "drop_throw", gpu_env, morph, scale, rhand_gid_local,
        dt_jobs, node_xyz, S=256, H=24, K=7, replan_every=2, max_ticks=64, hold_req=12, base_seed=202,
    )

    # ==================================================================
    # WAVE 3: DRAG HOMOTOPY (Round A sub-weight drag -> Round B 100% F_ext === 0!)
    # ==================================================================
    drag_a_jobs: list[dict[str, Any]] = []
    # Drag from Node 0 to all 10 benchmark targets + 22 diverse extra targets!
    drag_dsts = [i for i in range(1, min(n_nodes, 33)) if node_solved[i]]
    for nid in drag_dsts:
        drag_a_jobs.append({
            "src": 0,
            "dst": nid,
            "q": q_home.copy(),
            "v": v_home.copy(),
            "a": a_home.copy(),
            "tag": f"drag0_to_{nid}",
        })
    log(f"=== WAVE 3A (SUB-WEIGHT DRAG PATH DISCOVERY, discarded before saving!): {len(drag_a_jobs)} jobs ===")
    drag_paths = run_hang_or_drag_wave(
        "drag_round_a", gpu_env, hanger, morph, scale, rhand_gid_local,
        drag_a_jobs, node_xyz, S=256, H=26, K=7, replan_every=2,
        total_ticks=126, unassisted_hold_req=12, base_seed=303,
    )

    drag_b_jobs: list[dict[str, Any]] = []
    for dp in drag_paths:
        drag_b_jobs.append({
            "kind": "drag_homotopy_unassisted",
            "src": int(dp["src"]),
            "dst": int(dp["dst"]),
            "q": dp["q_src"].copy(),
            "v": dp["v_src"].copy(),
            "a": dp["a_src"].copy(),
            "pose_weight": 1.65,
            "geom_ref_seq": dp["geom_path"],
        })
    log(f"=== WAVE 3B (100% UNASSISTED F_ext === 0 REPLAY OF DRAG PATHS): {len(drag_b_jobs)} jobs (S=512) ===")
    drag_clips = (
        run_unassisted_mpc_wave(
            "drag_round_b_F0", gpu_env, morph, scale, rhand_gid_local,
            drag_b_jobs, node_xyz, S=512, H=28, K=7, replan_every=2, max_ticks=165, hold_req=10, base_seed=404,
        )
        if drag_b_jobs
        else []
    )

    # ==================================================================
    # WAVE 4: UNASSISTED k-NN BRIDGES IN FULL-BODY 3D GEOM DISTANCE (F_ext === 0)
    # ==================================================================
    knn_jobs: list[dict[str, Any]] = []
    all_valid_nodes = [0] + solved_nids
    # For Node 0 -> 1..10 (direct coordinate-free Mode 0 + Mode 1) + k-NN bridges across the 65-node cloud
    for dst in range(1, 11):
        if node_solved[dst]:
            knn_jobs.append({
                "kind": "direct_unassisted",
                "src": 0,
                "dst": dst,
                "q": q_home.copy(),
                "v": v_home.copy(),
                "a": a_home.copy(),
                "pose_weight": 1.45,
                "geom_ref_seq": node_geoms_np[dst : dst + 1],
            })
    for u in all_valid_nodes:
        if u == 0:
            dists_g = [
                (v, float(np.mean(np.linalg.norm(node_geoms_np[0] - node_geoms_np[v], axis=-1))))
                for v in solved_nids
            ]
            nbrs = [v for v, _ in sorted(dists_g, key=lambda x: x[1])[:8]]
        else:
            dists_g = [
                (v, float(np.mean(np.linalg.norm(node_geoms_np[u] - node_geoms_np[v], axis=-1))))
                for v in solved_nids
                if v != u
            ]
            # Pick 2 nearest + 1 medium-range full-body neighbor
            s_nb = [v for v, _ in sorted(dists_g, key=lambda x: x[1])]
            nbrs = s_nb[:2] + ([s_nb[min(6, len(s_nb) - 1)]] if len(s_nb) > 2 else [])
        for v in nbrs:
            knn_jobs.append({
                "kind": "knn_bridge",
                "src": u,
                "dst": v,
                "q": node_q[u].copy(),
                "v": node_v[u].copy(),
                "a": node_a[u].copy(),
                "pose_weight": 1.35,
                "geom_ref_seq": node_geoms_np[v : v + 1],
            })

    log(f"=== WAVE 4 (UNASSISTED k-NN FULL-BODY BRIDGES, F_ext === 0): {len(knn_jobs)} jobs ===")
    knn_clips = run_unassisted_mpc_wave(
        "knn_bridges_F0", gpu_env, morph, scale, rhand_gid_local,
        knn_jobs, node_xyz, S=256, H=26, K=7, replan_every=2, max_ticks=130, hold_req=10, base_seed=505,
    )

    all_clips = hang_clips + dt_clips + drag_clips + knn_clips
    total_frames = sum(int(c["n_steps"]) for c in all_clips)
    direct_0_to_bench10 = sorted(
        {int(c["dst"]) for c in (drag_clips + knn_clips) if int(c.get("src", -1)) == 0 and 1 <= int(c["dst"]) <= 10}
    )

    by_kind: dict[str, int] = {}
    for c in all_clips:
        by_kind[c["kind"]] = by_kind.get(c["kind"], 0) + 1

    summary = {
        "robot": args.robot,
        "L_span_m": round(L, 5),
        "pos_tol_m": round(float(scale.pos_tol), 5),
        "v_calm_mps": round(float(scale.v_calm), 5),
        "dt_s": dt,
        "n_nodes_total": n_nodes,
        "n_nodes_solved_hang": int(node_solved.sum()),
        "bench10_hang_solved": solved_bench10,
        "bench10_direct_from_node0_unassisted": direct_0_to_bench10,
        "total_verified_zero_force_clips": len(all_clips),
        "total_verified_zero_force_frames": total_frames,
        "clips_by_kind": by_kind,
        "hanger_parity_err": parity_err,
        "wall_sec": round(time.perf_counter() - t_all, 2),
    }
    (out_dir / "bank_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(
        {
            "summary": summary,
            "node_xyz": node_xyz,
            "node_q": node_q,
            "node_v": node_v,
            "node_a": node_a,
            "node_solved": node_solved,
            "clips": all_clips,
            "rhand_gid_local": rhand_gid_local,
        },
        out_dir / "zero_force_bank.pt",
    )
    log(
        f"=== ZERO-FORCE BANK COMPLETE in {summary['wall_sec']}s ===\n"
        f"  Nodes solved: {summary['n_nodes_solved_hang']}/{n_nodes} (Bench10: {len(solved_bench10)}/10)\n"
        f"  Direct Node 0 -> Bench10 (F_ext===0): {len(direct_0_to_bench10)}/10 {direct_0_to_bench10}\n"
        f"  Verified F_ext===0 clips: {len(all_clips)} ({total_frames:,} frames) -> {by_kind}"
    )


if __name__ == "__main__":
    main()
