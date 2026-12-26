"""Clean GPU Predictive Sampling / Dial-MPC (MJPC-style) test on humanoid_neck.

Tests from flat supine Birth #0 (0 teleports on the real rollout, ZERO "upright"/"head"/"feet" heuristics)
whether exact-physics spline shooting in MJWarp stands humanoid_neck up and balances bipedally under:
  1. `pure_com_z`   : pure center-of-mass height only over H = 24 (0.96s) horizon
  2. `com_hold_calm`: same com_z + body-agnostic stillness / smoothness damping

Authoritative state lives in CPU BlindRobotEnv; GPU MJWarp acts purely as the receding-horizon planner.
"""

from __future__ import annotations

import argparse
import json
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

TARGET_HEAD_94 = np.array([0.0, 0.0, 0.94], dtype=np.float32)


def make_spline_basis(horizon: int, num_knots: int, device: torch.device) -> torch.Tensor:
    """Linear-interpolation spline basis matrix `B` of shape `(H, K)`."""
    t = torch.linspace(0.0, float(num_knots - 1), horizon, device=device)
    B = torch.zeros((horizon, num_knots), dtype=torch.float32, device=device)
    for h in range(horizon):
        ti = float(t[h].item())
        lo = min(int(ti), num_knots - 2)
        alpha = ti - float(lo)
        B[h, lo] = 1.0 - alpha
        B[h, lo + 1] = alpha
    return B


def shift_spline_knots(U_mean: torch.Tensor, shift_ticks: int, horizon: int, num_knots: int, B: torch.Tensor) -> torch.Tensor:
    """Evaluate current spline shifted forward by `shift_ticks` and resample at knot positions."""
    actions = B @ U_mean  # (H, A)
    knot_t = torch.linspace(0.0, float(horizon - 1), num_knots, device=U_mean.device)
    idx = torch.clamp((knot_t + float(shift_ticks)).round().long(), max=horizon - 1)
    return actions[idx].clone()


def run_experiment(
    mode: str,
    gpu_env: UniversalMjWarpEnv,
    cpu_env: BlindRobotEnv,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    N = gpu_env.num_envs
    A = gpu_env.act_dim
    H = args.horizon
    K = args.num_knots
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)

    ext_set = set(gpu_env._ext_body_ids)
    r_bids_list = [bi for bi in range(1, gpu_env.model.nbody) if bi not in ext_set]
    r_bids = torch.tensor(r_bids_list, dtype=torch.long, device=device)
    masses_np = np.array([float(gpu_env.model.body_mass[b]) for b in r_bids_list], dtype=np.float32)
    masses_np /= max(1e-6, float(masses_np.sum()))
    masses = torch.as_tensor(masses_np, dtype=torch.float32, device=device)
    head_bid = int(gpu_env.model.body("head").id)

    morph = introspect_morphology(gpu_env)
    head_geom_idx = morph["geom_names"].index("head")
    tgt_gpu = torch.as_tensor(TARGET_HEAD_94, dtype=torch.float32, device=device).unsqueeze(0)  # (1, 3)

    all_ids = torch.arange(N, dtype=torch.long, device=device)
    B = make_spline_basis(H, K, device)

    init_sigmas = [0.80, 0.55, 0.35, 0.22, 0.14, 0.08]
    step_sigmas = [float(x) for x in args.rounds.split(",") if x.strip()]

    cpu_env.reset(seed=0)
    U_mean = torch.zeros((K, A), dtype=torch.float32, device=device)

    # Parity check on step 0 (once per invocation)
    if args._do_parity_check:
        args._do_parity_check = False
        q0_rep = torch.as_tensor(cpu_env.data.qpos.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
        v0_rep = torch.as_tensor(cpu_env.data.qvel.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
        a0_rep = torch.as_tensor(cpu_env._smoothed_action.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
        gpu_env.branch_from_snapshots(all_ids, q0_rep, v0_rep, a0_rep, q_jitter=0.0, v_jitter=0.0)
        z_act = torch.zeros((N, A), dtype=torch.float32, device=device)
        gpu_env.step(z_act, motor_noise_override=0.0, apply_sensor_noise=False)
        gpu_q1 = gpu_env.qpos[0].detach().cpu().numpy()
        probe_env = BlindRobotEnv(
            robot="humanoid_neck", max_steps=0, frame_skip=args.frame_skip,
            action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        probe_env.reset(seed=0)
        probe_env.step(np.zeros(A, dtype=np.float32))
        q_diff = float(np.max(np.abs(gpu_q1 - probe_env.data.qpos)))
        probe_env.close()
        print(f"  [PARITY CHECK] 1-step zero-action max |qpos_gpu - qpos_cpu| = {q_diff:.3e}", flush=True)
        cpu_env.reset(seed=0)

    q_trace: list[np.ndarray] = [cpu_env.data.qpos.astype(np.float32).copy()]
    t_start = time.perf_counter()
    total_sim_steps = 0
    nan_count = 0

    t_tick = 0
    while t_tick < args.total_ticks:
        sigmas = init_sigmas if t_tick == 0 else step_sigmas
        q_rep = torch.as_tensor(cpu_env.data.qpos.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
        v_rep = torch.as_tensor(cpu_env.data.qvel.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
        a_rep = torch.as_tensor(cpu_env._smoothed_action.astype(np.float32), device=device).unsqueeze(0).expand(N, -1)
        prev_u_real = a_rep[:, :].clone()  # (N, A)

        for sigma in sigmas:
            gpu_env.branch_from_snapshots(all_ids, q_rep, v_rep, a_rep, q_jitter=0.0, v_jitter=0.0)
            noise = sigma * torch.randn((N, K, A), dtype=torch.float32, device=device)
            U_samples = torch.clamp(U_mean.unsqueeze(0) + noise, -1.0, 1.0)
            U_samples[0].copy_(U_mean)  # Keep unperturbed incumbent

            actions = torch.einsum("hk,nka->nha", B, U_samples)  # (N, H, A)

            R = torch.zeros(N, dtype=torch.float32, device=device)
            ever_bad = torch.zeros(N, dtype=torch.bool, device=device)

            com_prev = (torch.nan_to_num(gpu_env.xpos[:, r_bids, :], nan=0.0) * masses.view(1, -1, 1)).sum(dim=1)
            head_prev = torch.nan_to_num(gpu_env.xpos[:, head_bid, :], nan=0.0)
            if mode == "target_head_94cm":
                gpts0 = all_geom_centers_world_gpu(
                    gpu_env.xpos[:, morph["robot_bids"]], gpu_env.xquat[:, morph["robot_bids"]],
                    morph["geom_link_idx"], morph["geom_pos"],
                )
                head_pt_prev = torch.nan_to_num(gpts0[:, head_geom_idx, :], nan=0.0)
            else:
                head_pt_prev = head_prev
            prev_u = prev_u_real

            for h in range(H):
                u_h = actions[:, h, :]
                _, _, bad_env = gpu_env.step(u_h, motor_noise_override=0.0, apply_sensor_noise=False)
                total_sim_steps += N

                bx = gpu_env.xpos[:, r_bids, :]
                fin_ok = torch.isfinite(bx).all(dim=(1, 2)) & torch.isfinite(gpu_env.qvel).all(dim=1)
                bx_safe = torch.nan_to_num(bx, nan=0.0, posinf=0.0, neginf=0.0)
                min_bz = bx_safe[:, :, 2].min(dim=-1).values
                r0 = gpu_env._root_dof_adr
                root_spd = torch.linalg.norm(
                    torch.nan_to_num(gpu_env.qvel[:, r0 : r0 + 3], nan=99.0, posinf=99.0, neginf=99.0), dim=-1
                )
                bad_h = bad_env | (~fin_ok) | (min_bz < -0.005) | (root_spd > 10.0)
                ever_bad = ever_bad | bad_h

                com_pos = (bx_safe * masses.view(1, -1, 1)).sum(dim=1)
                com_z = com_pos[:, 2]
                v_com_norm = torch.linalg.norm((com_pos - com_prev) / dt, dim=-1)
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)

                if mode == "pure_com_z":
                    step_r = com_z - 50.0 * bad_h.float()
                    if h == H - 1:
                        step_r = step_r + 4.0 * com_z
                elif mode == "com_hold_calm":
                    step_r = com_z - 0.05 * v_com_norm - 0.02 * du_sq - 50.0 * bad_h.float()
                    if h == H - 1:
                        step_r = step_r + 4.0 * com_z - 0.30 * v_com_norm
                elif mode == "max_head_z":
                    head_pos = torch.nan_to_num(gpu_env.xpos[:, head_bid, :], nan=0.0)
                    head_z = head_pos[:, 2]
                    v_head_norm = torch.linalg.norm((head_pos - head_prev) / dt, dim=-1)
                    step_r = head_z - 0.05 * v_head_norm - 0.02 * du_sq - 50.0 * bad_h.float()
                    if h == H - 1:
                        step_r = step_r + 4.0 * head_z - 0.30 * v_head_norm
                    head_prev = head_pos
                elif mode == "target_head_94cm":
                    gpts = all_geom_centers_world_gpu(
                        gpu_env.xpos[:, morph["robot_bids"]], gpu_env.xquat[:, morph["robot_bids"]],
                        morph["geom_link_idx"], morph["geom_pos"],
                    )
                    head_pt = torch.nan_to_num(gpts[:, head_geom_idx, :], nan=0.0)
                    v_head_norm = torch.linalg.norm((head_pt - head_pt_prev) / dt, dim=-1)
                    d_head = torch.linalg.norm(head_pt - tgt_gpu, dim=-1)
                    hold_bonus = 0.30 * (d_head <= 0.05).float() * torch.exp(-v_head_norm / 0.25)
                    step_r = -d_head - 0.05 * v_head_norm - 0.02 * du_sq + hold_bonus - 50.0 * bad_h.float()
                    if h == H - 1:
                        step_r = step_r - 4.0 * d_head - 0.30 * v_head_norm
                    head_pt_prev = head_pt
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)
                com_prev = com_pos
                prev_u = u_h

            valid = (~ever_bad) & torch.isfinite(R)
            nan_count += int((~torch.isfinite(R)).sum().item())
            if bool(valid.any()):
                R_masked = torch.where(valid, R, torch.full_like(R, -1e6))
                R_val = R[valid]
                temp = max(1e-4, float(R_val.std().item()) * 0.08) if R_val.numel() > 1 else 1.0
                # Softmax strictly over valid rollouts
                logits = torch.where(valid, (R_masked - R_val.max()) / temp, torch.full_like(R, -1e9))
                w = F.softmax(logits, dim=0)
                U_mean = torch.clamp((w[:, None, None] * U_samples).sum(dim=0), -1.0, 1.0)
            # else: keep previous U_mean

        # Execute `replan_every` ticks of the refined spline on authoritative CPU MuJoCo
        plan_actions = (B @ U_mean).detach().cpu().numpy()
        n_exec = min(args.replan_every, args.total_ticks - t_tick)
        for ei in range(n_exec):
            cpu_env.step(plan_actions[ei])
            q_trace.append(cpu_env.data.qpos.astype(np.float32).copy())
        t_tick += n_exec

        if t_tick % 40 == 0 or t_tick >= args.total_ticks:
            el = time.perf_counter() - t_start
            sps = total_sim_steps / max(el, 1e-6)
            # Current CoM_z and head_z on CPU
            cz = float(np.sum(cpu_env.data.xpos[r_bids_list, 2] * masses_np))
            hz = float(cpu_env.data.xpos[cpu_env.model.body("head").id, 2])
            print(
                f"  [{mode}] tick {t_tick:3d}/{args.total_ticks} ({t_tick*dt:4.2f}s) | "
                f"CoM_z={cz:.3f}m head_z={hz:.3f}m | {sps/1e3:6.1f}k/s ({el:5.1f}s)",
                flush=True,
            )

        U_mean = shift_spline_knots(U_mean, n_exec, H, K, B)

    wall_s = time.perf_counter() - t_start
    q_arr = np.stack(q_trace, axis=0)

    # Exact post-run physics & contact audit on CPU MuJoCo
    target_pt = TARGET_HEAD_94 if mode == "target_head_94cm" else None
    audit = audit_trace(cpu_env.model, q_arr, r_bids_list, masses_np, dt, target_pt=target_pt, morph=morph, head_geom_idx=head_geom_idx)
    audit["mode"] = mode
    audit["wall_sec"] = round(wall_s, 2)
    audit["sim_steps"] = int(total_sim_steps)
    audit["sim_sps"] = round(total_sim_steps / max(wall_s, 1e-6), 0)
    audit["nan_rollout_count"] = int(nan_count)
    return {"q_trace": q_arr, "audit": audit}


def audit_trace(
    model: mujoco.MjModel,
    q_arr: np.ndarray,
    r_bids_list: list[int],
    masses_np: np.ndarray,
    dt: float,
    target_pt: np.ndarray | None = None,
    morph: dict[str, Any] | None = None,
    head_geom_idx: int = 2,
) -> dict[str, Any]:
    d = mujoco.MjData(model)
    foot_bids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot"),
    }
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")
    root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    T = len(q_arr)
    com_zs = np.zeros(T, dtype=np.float32)
    head_zs = np.zeros(T, dtype=np.float32)
    pt_trace = np.zeros((T, 3), dtype=np.float32)
    tgt_errs = np.zeros(T, dtype=np.float32)
    tgt_spds = np.zeros(T, dtype=np.float32)
    min_bz = 9.9
    max_root_spd = 0.0
    nan_q = int(np.sum(~np.isfinite(q_arr)))
    contact_tags: list[str] = []

    feet_run = 0
    max_feet_run = 0
    stand_run = 0
    max_stand_run = 0
    hold_run = 0
    max_hold_run = 0
    prev_rp = None
    prev_pt = None

    for t in range(T):
        d.qpos[:] = q_arr[t].astype(np.float64)
        d.qvel[:] = 0.0
        mujoco.mj_forward(model, d)

        bz = d.xpos[r_bids_list, 2]
        cz = float(np.sum(bz * masses_np))
        hz = float(d.xpos[head_bid, 2])
        rp = d.xpos[root_bid].copy()
        if prev_rp is not None:
            spd = float(np.linalg.norm(rp - prev_rp) / dt)
            max_root_spd = max(max_root_spd, spd)
        prev_rp = rp

        if target_pt is not None and morph is not None:
            gpts_c = all_geom_centers_world_cpu(d, morph["robot_bids_list"], morph["geom_link_idx_np"], morph["geom_pos_np"])
            cur_pt = gpts_c[head_geom_idx].astype(np.float32)
            pt_trace[t] = cur_pt
            err = float(np.linalg.norm(cur_pt - target_pt))
            vpt = float(np.linalg.norm(cur_pt - prev_pt) / dt) if prev_pt is not None else 0.0
            prev_pt = cur_pt.copy()
            tgt_errs[t] = err
            tgt_spds[t] = vpt
            if err <= 0.05 and vpt <= 0.30:
                hold_run += 1
                max_hold_run = max(max_hold_run, hold_run)
            else:
                hold_run = 0

        com_zs[t] = cz
        head_zs[t] = hz
        min_bz = min(min_bz, float(np.min(bz)))

        touch_bodies = set()
        for ci in range(d.ncon):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == 0 or g2 == 0:
                og = g2 if g1 == 0 else g1
                touch_bodies.add(int(model.geom_bodyid[og]))

        if len(touch_bodies) == 0:
            tag = "AIR"
            feet_run = 0
            stand_run = 0
        elif touch_bodies.issubset(foot_bids):
            tag = "FEET-ONLY"
            feet_run += 1
            max_feet_run = max(max_feet_run, feet_run)
            if hz >= 0.75 and cz >= 0.50:
                stand_run += 1
                max_stand_run = max(max_stand_run, stand_run)
            else:
                stand_run = 0
        else:
            tag = "MULTI/FLOOR"
            feet_run = 0
            stand_run = 0
        contact_tags.append(tag)

    win_len = max(1, int(round(2.0 / dt)))  # 50 ticks = 2.0s
    win_mins = [float(np.min(com_zs[i : i + win_len])) for i in range(max(1, T - win_len + 1))]
    sustained_2s_com_z = max(win_mins)
    last_half = max(1, T // 2)

    out: dict[str, Any] = {
        "frames": int(T),
        "duration_sec": round((T - 1) * dt, 2),
        "peak_com_z": round(float(np.max(com_zs)), 3),
        "mean_last4s_com_z": round(float(np.mean(com_zs[last_half:])), 3),
        "sustained_2s_com_z": round(sustained_2s_com_z, 3),
        "peak_head_z": round(float(np.max(head_zs)), 3),
        "mean_last4s_head_z": round(float(np.mean(head_zs[last_half:])), 3),
        "max_feet_only_sec": round(max_feet_run * dt, 2),
        "max_bipedal_stand_sec": round(max_stand_run * dt, 2),
        "min_body_z": round(min_bz, 4),
        "max_root_spd_mps": round(max_root_spd, 2),
        "nan_qpos_count": nan_q,
        "_com_zs": com_zs,
        "_head_zs": head_zs,
        "_contact_tags": contact_tags,
    }
    if target_pt is not None:
        out["min_err_cm"] = round(float(np.min(tgt_errs)) * 100.0, 2)
        out["final_err_cm"] = round(float(np.mean(tgt_errs[-25:])) * 100.0, 2)
        out["max_hold_sec"] = round(max_hold_run * dt, 2)
        out["_pt_trace"] = pt_trace
        out["_target_pt"] = target_pt.astype(np.float32)
        out["_tgt_errs"] = tgt_errs
    return out


def render_filmstrip(
    model: mujoco.MjModel,
    results: list[dict[str, Any]],
    dt: float,
    out_path: Path,
) -> None:
    renderer = mujoco.Renderer(model, height=220, width=280)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.4
    cam.elevation = -18.0
    cam.azimuth = 126.0
    d_vis = mujoco.MjData(model)
    root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")

    rows = []
    for res in results:
        q_arr = res["q_trace"]
        au = res["audit"]
        com_zs = au["_com_zs"]
        head_zs = au["_head_zs"]
        tags = au["_contact_tags"]

        f_idxs = np.linspace(0, len(q_arr) - 1, 8).astype(int)
        tiles = []
        for fi in f_idxs:
            d_vis.qpos[:] = q_arr[fi].astype(np.float64)
            d_vis.qvel[:] = 0.0
            mujoco.mj_forward(model, d_vis)
            cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
            cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
            cam.lookat[2] = max(0.24, min(0.75, float(d_vis.xpos[head_bid, 2]) * 0.50))
            renderer.update_scene(d_vis, camera=cam)
            if "_pt_trace" in au:
                _add_3d_target_markers(renderer.scene, au["_pt_trace"][fi], au["_target_pt"], boredom_temp=0.0)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            tag = tags[fi]
            col = (95, 250, 145) if tag == "FEET-ONLY" else ((255, 210, 100) if tag == "AIR" else (220, 230, 245))
            dr.rectangle([0, 0, 280, 34], fill=(12, 16, 24))
            dr.text((5, 3), f"t={fi*dt:.2f}s  [{tag}]", fill=col)
            if "_tgt_errs" in au:
                dr.text((5, 18), f"err={au['_tgt_errs'][fi]*100:.1f}cm  head={head_zs[fi]:.2f}m", fill=(235, 240, 250))
            else:
                dr.text((5, 18), f"CoM={com_zs[fi]:.2f}m  head={head_zs[fi]:.2f}m", fill=(235, 240, 250))
            tiles.append(np.asarray(im))
        row_img = np.concatenate(tiles, axis=1)
        hdr = Image.new("RGB", (row_img.shape[1], 32), (16, 20, 32))
        dh = ImageDraw.Draw(hdr)
        hcol = (100, 250, 150) if au["max_bipedal_stand_sec"] >= 1.0 else (255, 190, 120)
        extra = ""
        if "min_err_cm" in au:
            extra = f"  minE={au['min_err_cm']:.1f}cm  finE={au['final_err_cm']:.1f}cm  hold={au['max_hold_sec']:.2f}s"
        dh.text(
            (10, 8),
            f"{au['mode'].upper()}  |  peakCoM={au['peak_com_z']:.3f}m  2sHoldCoM={au['sustained_2s_com_z']:.3f}m  "
            f"peakHead={au['peak_head_z']:.3f}m  feetOnly={au['max_feet_only_sec']:.2f}s  "
            f"bipedStand={au['max_bipedal_stand_sec']:.2f}s{extra}  time={au['wall_sec']:.1f}s",
            fill=hcol,
        )
        rows.append(np.concatenate([np.asarray(hdr), row_img], axis=0))

    renderer.close()
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, default="checkpoints_mjpc_test")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--frame-skip", type=int, default=10)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--num-knots", type=int, default=6)
    p.add_argument("--replan-every", type=int, default=2)
    p.add_argument("--total-ticks", type=int, default=200)
    p.add_argument("--rounds", type=str, default="0.50,0.12")
    p.add_argument("--modes", type=str, default="pure_com_z,com_hold_calm")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args._do_parity_check = True

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_env = UniversalMjWarpEnv(
        robot="humanoid_neck",
        num_envs=args.num_envs,
        frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.0,
        device=str(device),
    )
    cpu_env = BlindRobotEnv(
        robot="humanoid_neck",
        max_steps=0,
        frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing,
        sensor_noise=0.0,
        randomize_reset=False,
    )
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = []
    for mode in modes:
        print(f"\n=== Running Dial-MPC Experiment: {mode} (N={args.num_envs}, H={args.horizon}, K={args.num_knots}, rounds=[{args.rounds}]) ===", flush=True)
        res = run_experiment(mode, gpu_env, cpu_env, args, device)
        results.append(res)
        au = {k: v for k, v in res["audit"].items() if not k.startswith("_")}
        print(f"  [SUMMARY {mode}] {json.dumps(au)}", flush=True)

    # Save filmstrip
    render_filmstrip(cpu_env.model, results, dt, out_dir / "filmstrip.png")

    # Save playable highlights.npz compatible with watch.py --playable
    bundle: dict[str, Any] = {"robot": np.array("humanoid_neck")}
    meta = []
    summary_list = []
    for i, res in enumerate(results):
        au_full = res["audit"]
        au = {k: v for k, v in au_full.items() if not k.startswith("_")}
        qk = f"qpos_{i:02d}"
        bundle[qk] = res["q_trace"]
        entry: dict[str, Any] = {
            "id": i,
            "key": qk,
            "category": au["mode"],
            "title": f"Dial-MPC {au['mode']}: peakHead={au['peak_head_z']:.3f}m, 2sHoldCoM={au['sustained_2s_com_z']:.3f}m, biped={au['max_bipedal_stand_sec']:.2f}s",
            "subtitle": f"peakCoM={au['peak_com_z']:.3f}m | feetOnly={au['max_feet_only_sec']:.2f}s | minZ={au['min_body_z']:.3f}m | maxSpd={au['max_root_spd_mps']:.2f}m/s",
            "steps": i,
        }
        if "_pt_trace" in au_full:
            tk, pk, bk = f"target_{i:02d}", f"pt_{i:02d}", f"temp_{i:02d}"
            bundle[tk] = np.broadcast_to(au_full["_target_pt"][None, :], (len(res["q_trace"]), 3)).copy()
            bundle[pk] = au_full["_pt_trace"]
            bundle[bk] = np.zeros(len(res["q_trace"]), dtype=np.float32)
            entry["target_key"] = tk
            entry["pt_key"] = pk
            entry["temp_key"] = bk
            entry["subtitle"] += f" | minE={au['min_err_cm']:.1f}cm | finE={au['final_err_cm']:.1f}cm | hold={au['max_hold_sec']:.2f}s"
        meta.append(entry)
        summary_list.append(au)
    bundle["metadata_json"] = np.array(json.dumps(meta))
    np.savez_compressed(out_dir / "highlights.npz", **bundle)
    save_args = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    (out_dir / "summary.json").write_text(json.dumps({"args": save_args, "results": summary_list}, indent=2), encoding="utf-8")

    cpu_env.close()
    print(f"\nSaved {out_dir}/highlights.npz, {out_dir}/filmstrip.png, and {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
