"""GPU Dial-MPC Moving-Target Tracking Demo (`mjpc_moving_target.py`).

Tests 3 zero-body-prior moving-target scenarios in parallel in ONE `3 x 1,024 = 3,072`-world
GPU batch (`300` real ticks = `12.0 s` each, `0` teleports on authoritative CPU MuJoCo):
  1. `head_stand_walk_preview` : stand from flat supine, then walk +2.56m weaving following moving head sphere (with 1.12s preview)
  2. `rhand_3d_circle_preview` : trace a continuous tilted 3D floating circle (period 4.0s) with r_hand (with 1.12s preview)
  3. `head_stand_walk_reactive`: exact same head-walk trajectory with NO future preview (only current p*(t) visible)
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
    actions = torch.einsum("hk,mka->mha", B, U_mean)
    knot_t = torch.linspace(0.0, float(horizon - 1), num_knots, device=U_mean.device)
    idx = torch.clamp((knot_t + float(shift_ticks)).round().long(), max=horizon - 1)
    return actions[:, idx, :].clone()


def head_walk_pos(t_sec: float) -> np.ndarray:
    if t_sec <= 3.0:
        return np.array([0.0, 0.0, 0.94], dtype=np.float32)
    tau = min(t_sec - 3.0, 8.0)
    x = 0.32 * tau
    y = 0.25 * math.sin(2.0 * math.pi * tau / 6.0)
    return np.array([x, y, 0.94], dtype=np.float32)


def rhand_circle_pos(t_sec: float) -> np.ndarray:
    if t_sec <= 1.5:
        alpha = max(0.0, t_sec / 1.5)
        p0 = np.array([0.15, -0.25, 0.45], dtype=np.float32)
        p1 = np.array([0.45, -0.20, 0.52], dtype=np.float32)
        return (1.0 - alpha) * p0 + alpha * p1
    tau = t_sec - 1.5
    w = 2.0 * math.pi / 4.0
    x = 0.15 + 0.30 * math.cos(w * tau)
    y = -0.20 + 0.30 * math.sin(w * tau)
    z = 0.52 + 0.20 * math.sin(w * tau)
    return np.array([x, y, z], dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, default="checkpoints_mjpc_moving")
    p.add_argument("--splines-per-target", type=int, default=1024)
    p.add_argument("--frame-skip", type=int, default=10)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--horizon", type=int, default=28)
    p.add_argument("--num-knots", type=int, default=7)
    p.add_argument("--replan-every", type=int, default=2)
    p.add_argument("--total-ticks", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        {
            "name": "head_stand_walk_preview",
            "part": "head",
            "fn": head_walk_pos,
            "preview": True,
            "track_start_s": 3.0,
        },
        {
            "name": "rhand_3d_circle_preview",
            "part": "r_hand",
            "fn": rhand_circle_pos,
            "preview": True,
            "track_start_s": 1.5,
        },
        {
            "name": "head_stand_walk_reactive",
            "part": "head",
            "fn": head_walk_pos,
            "preview": False,
            "track_start_s": 3.0,
        },
    ]
    M = len(scenarios)
    S = args.splines_per_target
    N = M * S
    H = args.horizon
    K = args.num_knots
    EP_LEN = args.total_ticks

    gpu_env = UniversalMjWarpEnv(
        robot="humanoid_neck",
        num_envs=N,
        frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.0,
        device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    gnames: list[str] = morph["geom_names"]
    A = gpu_env.act_dim
    ext_set = set(gpu_env._ext_body_ids)
    r_bids_list = [bi for bi in range(1, gpu_env.model.nbody) if bi not in ext_set]
    r_bids = morph["robot_bids"]
    g_link = morph["geom_link_idx"]
    g_pos = morph["geom_pos"]
    r_bids_phys = torch.tensor(r_bids_list, dtype=torch.long, device=device)

    part_ids_np = np.array([gnames.index(sc["part"]) for sc in scenarios], dtype=np.int64)
    part_ids_gpu = torch.as_tensor(part_ids_np, dtype=torch.long, device=device)
    w_part = part_ids_gpu.repeat_interleave(S)
    ar_n = torch.arange(N, dtype=torch.long, device=device)

    cpu_envs = [
        BlindRobotEnv(
            robot="humanoid_neck", max_steps=0, frame_skip=args.frame_skip,
            action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(M)
    ]
    dt = float(cpu_envs[0].model.opt.timestep * cpu_envs[0].frame_skip)
    for ce in cpu_envs:
        ce.reset(seed=0)

    # 1-step zero-action parity check
    all_ids = torch.arange(N, dtype=torch.long, device=device)
    q0_rep = torch.as_tensor(cpu_envs[0].data.qpos.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
    v0_rep = torch.as_tensor(cpu_envs[0].data.qvel.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
    a0_rep = torch.as_tensor(cpu_envs[0]._smoothed_action.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
    gpu_env.branch_from_snapshots(all_ids, q0_rep, v0_rep, a0_rep, q_jitter=0.0, v_jitter=0.0)
    gpu_env.step(torch.zeros((N, A), dtype=torch.float32, device=device), motor_noise_override=0.0, apply_sensor_noise=False)
    probe = BlindRobotEnv(
        robot="humanoid_neck", max_steps=0, frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    probe.reset(seed=0)
    probe.step(np.zeros(A, dtype=np.float32))
    q_diff = float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - probe.data.qpos)))
    probe.close()
    print(
        f"=== GPU Dial-MPC Moving-Target Demo | M={M} x S={S} = {N:,} GPU worlds | "
        f"H={H} ({H*dt:.2f}s) K={K} EP={EP_LEN} ({EP_LEN*dt:.1f}s) ===\n"
        f"  [PARITY CHECK] 1-step zero-action max |qpos_gpu - qpos_cpu| = {q_diff:.3e}",
        flush=True,
    )
    assert q_diff < 1e-4, f"Parity check failed: {q_diff}"

    B = make_spline_basis(H, K, device)
    w_h_prog = [((h + 1) / float(H)) ** 2 for h in range(H)]
    init_sigmas = [0.85, 0.60, 0.40, 0.25, 0.15, 0.08]

    U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=device)

    q_traces: list[list[np.ndarray]] = [[] for _ in range(M)]
    pt_traces: list[list[np.ndarray]] = [[] for _ in range(M)]
    t_traces: list[list[np.ndarray]] = [[] for _ in range(M)]
    dists_all: list[list[float]] = [[] for _ in range(M)]
    prev_pts_cpu = [
        all_geom_centers_world_cpu(
            cpu_envs[m].data, morph["robot_bids_list"], morph["geom_link_idx_np"], morph["geom_pos_np"]
        )[int(part_ids_np[m])].copy()
        for m in range(M)
    ]

    t_start = time.perf_counter()
    total_sim_steps = 0
    nan_rollout_count = 0

    t_tick = 0
    while t_tick < EP_LEN:
        t_now = t_tick * dt
        cur_tgts = [scenarios[m]["fn"](t_now) for m in range(M)]
        cur_ds = [float(np.linalg.norm(prev_pts_cpu[m] - cur_tgts[m])) for m in range(M)]

        # Horizon target sequences: `(M, H, 3)` and target velocities `(M, H, 3)`
        tgt_seq_np = np.zeros((M, H, 3), dtype=np.float32)
        vtgt_seq_np = np.zeros((M, H, 3), dtype=np.float32)
        for m in range(M):
            fn = scenarios[m]["fn"]
            if scenarios[m]["preview"]:
                prev_tp = fn(t_now)
                for h in range(H):
                    tp = fn((t_tick + h + 1) * dt)
                    tgt_seq_np[m, h] = tp
                    vtgt_seq_np[m, h] = (tp - prev_tp) / dt
                    prev_tp = tp
            else:
                tp = fn(t_now)
                tgt_seq_np[m, :, :] = tp[None, :]
                vtgt_seq_np[m, :, :] = 0.0

        tgt_seq_w = torch.as_tensor(tgt_seq_np, device=device).repeat_interleave(S, dim=0)    # (N, H, 3)
        vtgt_seq_w = torch.as_tensor(vtgt_seq_np, device=device).repeat_interleave(S, dim=0)  # (N, H, 3)

        # Detour weighting only during initial stand-up (t < 2.5s and cur_d > 0.15m)
        use_detour_m = torch.tensor([(t_now < 2.5 and cur_ds[m] > 0.15) for m in range(M)], dtype=torch.bool, device=device)
        use_detour_w = use_detour_m.repeat_interleave(S)
        close_mask_m = torch.tensor([cur_ds[m] <= 0.10 for m in range(M)], dtype=torch.bool, device=device)

        q_m = torch.as_tensor(np.stack([ce.data.qpos.astype(np.float32) for ce in cpu_envs]), device=device)
        v_m = torch.as_tensor(np.stack([ce.data.qvel.astype(np.float32) for ce in cpu_envs]), device=device)
        a_m = torch.as_tensor(np.stack([ce._smoothed_action.astype(np.float32) for ce in cpu_envs]), device=device)
        q_rep = q_m.repeat_interleave(S, dim=0)
        v_rep = v_m.repeat_interleave(S, dim=0)
        a_rep = a_m.repeat_interleave(S, dim=0)
        prev_u_real = a_rep.clone()

        sigmas = init_sigmas if t_tick == 0 else [0.50, 0.12]
        for r_idx, sigma in enumerate(sigmas):
            gpu_env.branch_from_snapshots(all_ids, q_rep, v_rep, a_rep, q_jitter=0.0, v_jitter=0.0)
            if t_tick == 0:
                sig_m = torch.full((M,), sigma, device=device)
            elif r_idx == 0:
                sig_m = torch.where(close_mask_m, torch.full((M,), 0.25, device=device), torch.full((M,), 0.50, device=device))
            else:
                sig_m = torch.where(close_mask_m, torch.full((M,), 0.06, device=device), torch.full((M,), 0.12, device=device))

            noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=device)
            U_samples = torch.clamp(U_mean.unsqueeze(1) + noise, -1.0, 1.0)
            U_samples[:, 0].copy_(U_mean)

            actions = torch.einsum("hk,nka->nha", B, U_samples.view(N, K, A))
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
                v_pt = (cur_pt - pt_prev) / dt
                pt_prev = cur_pt

                tgt_h = tgt_seq_w[:, h, :]
                vtgt_h = vtgt_seq_w[:, h, :]
                d_h = torch.linalg.norm(cur_pt - tgt_h, dim=-1)
                v_rel = torch.linalg.norm(v_pt - vtgt_h, dim=-1)
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                prev_u = u_h

                w_h = torch.where(use_detour_w, torch.full_like(d_h, w_h_prog[h]), torch.ones_like(d_h))
                step_r = (
                    w_h * (-d_h + 0.35 * (d_h <= 0.06).float() * torch.exp(-v_rel / 0.35))
                    - 0.04 * v_rel * (d_h <= 0.15).float()
                    - 0.015 * du_sq
                    - 50.0 * bad_h.float()
                )
                if h == H - 1:
                    step_r = step_r - 4.0 * d_h - 0.20 * v_rel * (d_h <= 0.15).float()

                R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

            valid = (~ever_bad) & torch.isfinite(R)
            nan_rollout_count += int((~torch.isfinite(R)).sum().item())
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
                U_new = torch.clamp((w[:, :, None, None] * U_samples).sum(dim=1), -1.0, 1.0)
                U_mean = torch.where(has_any.view(M, 1, 1), U_new, U_mean)

        # Execute `replan_every` ticks on authoritative CPU environments
        plan_actions = torch.einsum("hk,mka->mha", B, U_mean).detach().cpu().numpy()
        n_exec = min(args.replan_every, EP_LEN - t_tick)
        for ei in range(n_exec):
            t_post = (t_tick + ei + 1) * dt
            for m in range(M):
                ce = cpu_envs[m]
                ce.step(plan_actions[m, ei])
                gpts_c = all_geom_centers_world_cpu(
                    ce.data, morph["robot_bids_list"], morph["geom_link_idx_np"], morph["geom_pos_np"]
                )
                cur_pt = gpts_c[int(part_ids_np[m])]
                tgt_post = scenarios[m]["fn"](t_post)
                d_pt = float(np.linalg.norm(cur_pt - tgt_post))
                prev_pts_cpu[m] = cur_pt.copy()

                q_traces[m].append(ce.data.qpos.astype(np.float32).copy())
                pt_traces[m].append(cur_pt.astype(np.float32).copy())
                t_traces[m].append(tgt_post.astype(np.float32).copy())
                dists_all[m].append(d_pt)
        t_tick += n_exec

        if t_tick % 50 == 0 or t_tick >= EP_LEN:
            el = time.perf_counter() - t_start
            sps = total_sim_steps / max(el, 1e-6)
            errs_str = " | ".join(f"{scenarios[m]['name'][:10]}={dists_all[m][-1]*100:4.1f}cm" for m in range(M))
            print(f"  tick {t_tick:3d}/{EP_LEN} ({t_tick*dt:4.1f}s) | {errs_str} | {sps/1e3:6.1f}k/s ({el:5.1f}s)", flush=True)

        U_mean = shift_spline_knots_batch(U_mean, n_exec, H, K, B)

    wall_s = time.perf_counter() - t_start

    # Exact CPU audit + filmstrip + highlights.npz
    model = cpu_envs[0].model
    d_vis = mujoco.MjData(model)
    foot_bids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot"),
    }
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")
    root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    masses_np = np.array([float(model.body_mass[b]) for b in r_bids_list], dtype=np.float32)
    masses_np /= max(1e-6, float(masses_np.sum()))

    renderer = mujoco.Renderer(model, height=210, width=280)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.45
    cam.elevation = -18.0
    cam.azimuth = 122.0

    results = []
    bundle: dict[str, Any] = {"robot": np.array("humanoid_neck")}
    meta = []
    strip_rows = []

    for m, sc in enumerate(scenarios):
        q_arr = np.stack(q_traces[m], axis=0)
        pt_arr = np.stack(pt_traces[m], axis=0)
        t_arr = np.stack(t_traces[m], axis=0)
        dists = np.array(dists_all[m], dtype=np.float32)
        T = len(q_arr)

        tags = []
        feet_run = max_feet = stand_run = max_stand = 0
        min_bz = 9.9
        max_spd = 0.0
        prev_rp = None
        xy0 = None
        xy_end = None
        for t in range(T):
            d_vis.qpos[:] = q_arr[t].astype(np.float64)
            d_vis.qvel[:] = 0.0
            mujoco.mj_forward(model, d_vis)
            bz = d_vis.xpos[r_bids_list, 2]
            cz = float(np.sum(bz * masses_np))
            hz = float(d_vis.xpos[head_bid, 2])
            rp = d_vis.xpos[root_bid].copy()
            if xy0 is None:
                xy0 = rp[:2].copy()
            xy_end = rp[:2].copy()
            if prev_rp is not None:
                max_spd = max(max_spd, float(np.linalg.norm(rp - prev_rp) / dt))
            prev_rp = rp
            min_bz = min(min_bz, float(np.min(bz)))
            tb = set()
            for ci in range(d_vis.ncon):
                g1, g2 = int(d_vis.contact[ci].geom1), int(d_vis.contact[ci].geom2)
                if g1 == 0 or g2 == 0:
                    tb.add(int(model.geom_bodyid[g2 if g1 == 0 else g1]))
            if len(tb) == 0:
                tags.append("AIR")
                feet_run = stand_run = 0
            elif tb.issubset(foot_bids):
                tags.append("FEET-ONLY")
                feet_run += 1
                max_feet = max(max_feet, feet_run)
                if hz >= 0.75 and cz >= 0.50:
                    stand_run += 1
                    max_stand = max(max_stand, stand_run)
                else:
                    stand_run = 0
            else:
                tags.append("MULTI/FLOOR")
                feet_run = stand_run = 0

        tr_start = int(round(sc["track_start_s"] / dt))
        d_tr = dists[tr_start:] * 100.0
        xy_disp = float(np.linalg.norm(xy_end - xy0)) if (xy0 is not None and xy_end is not None) else 0.0
        au = {
            "name": sc["name"],
            "part": sc["part"],
            "preview": sc["preview"],
            "track_start_s": sc["track_start_s"],
            "track_mean_err_cm": round(float(np.mean(d_tr)), 2),
            "track_med_err_cm": round(float(np.median(d_tr)), 2),
            "track_pct_le_10cm": round(100.0 * float(np.mean(d_tr <= 10.0)), 1),
            "track_pct_le_5cm": round(100.0 * float(np.mean(d_tr <= 5.0)), 1),
            "xy_disp_m": round(xy_disp, 3),
            "max_feet_only_sec": round(max_feet * dt, 2),
            "max_bipedal_stand_sec": round(max_stand * dt, 2),
            "min_body_z": round(min_bz, 4),
            "max_root_spd_mps": round(max_spd, 2),
            "nan_qpos_count": int(np.sum(~np.isfinite(q_arr))),
        }
        results.append(au)
        print(f"  [SUMMARY {sc['name']}] {json.dumps(au)}", flush=True)

        qk, tk, pk, bk = f"qpos_{m:02d}", f"target_{m:02d}", f"pt_{m:02d}", f"temp_{m:02d}"
        bundle[qk] = q_arr
        bundle[tk] = t_arr
        bundle[pk] = pt_arr
        bundle[bk] = np.zeros(T, dtype=np.float32)
        meta.append(
            {
                "id": m, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                "category": sc["name"],
                "title": f"{sc['name']}: mean={au['track_mean_err_cm']:.1f}cm, <=10cm:{au['track_pct_le_10cm']:.0f}%, xy={au['xy_disp_m']:.2f}m",
                "subtitle": f"med={au['track_med_err_cm']:.1f}cm | <=5cm:{au['track_pct_le_5cm']:.0f}% | biped={au['max_bipedal_stand_sec']:.2f}s | minZ={au['min_body_z']:.3f}m",
                "steps": m,
            }
        )

        # Render 8-frame filmstrip row
        f_idxs = np.linspace(0, T - 1, 8).astype(int)
        tiles = []
        for fi in f_idxs:
            d_vis.qpos[:] = q_arr[fi].astype(np.float64)
            d_vis.qvel[:] = 0.0
            mujoco.mj_forward(model, d_vis)
            cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
            cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
            cam.lookat[2] = max(0.24, min(0.75, float(d_vis.xpos[head_bid, 2]) * 0.50))
            renderer.update_scene(d_vis, camera=cam)
            _add_3d_target_markers(renderer.scene, pt_arr[fi], t_arr[fi], boredom_temp=0.0)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            tag = tags[fi]
            col = (95, 250, 145) if tag == "FEET-ONLY" else ((255, 210, 100) if tag == "AIR" else (220, 230, 245))
            dr.rectangle([0, 0, 280, 34], fill=(12, 16, 24))
            dr.text((5, 3), f"t={(fi+1)*dt:.2f}s  [{tag}]", fill=col)
            dr.text((5, 18), f"err={dists[fi]*100:.1f}cm  x={d_vis.xpos[root_bid,0]:+.2f}m", fill=(235, 240, 250))
            tiles.append(np.asarray(im))
        row_img = np.concatenate(tiles, axis=1)
        hdr = Image.new("RGB", (row_img.shape[1], 30), (16, 20, 30))
        dh = ImageDraw.Draw(hdr)
        hcol = (100, 250, 145) if au["track_pct_le_10cm"] >= 70.0 else (255, 195, 120)
        dh.text(
            (8, 8),
            f"{sc['name'].upper()} ({sc['part']}, {'PREVIEW' if sc['preview'] else 'NO-PREVIEW'}) | "
            f"meanE={au['track_mean_err_cm']:.1f}cm medE={au['track_med_err_cm']:.1f}cm | "
            f"<=10cm:{au['track_pct_le_10cm']:.0f}% <=5cm:{au['track_pct_le_5cm']:.0f}% | "
            f"xy={au['xy_disp_m']:.2f}m feetOnly={au['max_feet_only_sec']:.2f}s biped={au['max_bipedal_stand_sec']:.2f}s",
            fill=hcol,
        )
        strip_rows.append(np.concatenate([np.asarray(hdr), row_img], axis=0))

    renderer.close()
    for ce in cpu_envs:
        ce.close()

    bundle["metadata_json"] = np.array(json.dumps(meta))
    np.savez_compressed(out_dir / "highlights.npz", **bundle)
    Image.fromarray(np.concatenate(strip_rows, axis=0)).save(out_dir / "filmstrip.png")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "wall_sec": round(wall_s, 2),
                "sim_steps": int(total_sim_steps),
                "sim_sps": round(total_sim_steps / max(wall_s, 1e-6), 0),
                "nan_rollout_count": int(nan_rollout_count),
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_dir}/highlights.npz, {out_dir}/filmstrip.png, {out_dir}/summary.json ({wall_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
