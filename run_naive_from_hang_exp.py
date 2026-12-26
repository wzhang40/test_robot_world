"""Experiment Series Runner: Continuous Adaptive-to-Naive Multi-Geom Goals from Static-Hang Starts (`run_naive_from_hang_exp.py`).

Directly tests the hypothesis:
  - NO Stage-1 same-target freezing (`err == 0`), NO demo-cloning anchor during PPO!
  - Static `Hang -> F_ext === 0` is used ONLY to discover a diverse set of valid zero-force initial postures
    (2-foot standing, squats, tripods, kneeling, planks) across all `G` body geoms.
  - From Update 1, parallel worlds start across `{Hang postures} U {Node 0}` and pursue CONTINUOUS 3D goals
    `(g ~ Uniform(0..G-1), p* ~ Continuous Free Space)` that require active movement & dynamic balance!
  - Adaptive goal radius `r_goal` starts at `0.25 L` around `p_g(t)` (so standing worlds practice reaching,
    weight-shifting, squatting, and stepping without collapsing on tick 1, while `d_0 >= 10-30 cm` prevents
    rigid freezing) and expands automatically to `FULL NAIVE (s * L)^3` uniform goals!
  - Uses pure 3D whole-body RMS geom speed `v_body_rms = sqrt(mean_g ||v_g||^2) <= 0.22 m/s` (`[m/s]`,
    unit-consistent across any body, immune to joint exploration tremor while rejecting falling torsos).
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
    SE3MultiGeomActorCritic,
    V_BODY_CALM_STRICT,
    V_CALM_STRICT,
    build_se3_multigeom_obs_cpu,
    build_se3_multigeom_obs_gpu,
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    make_hang_seed_qpos,
    resolve_penetration_along_contact_normals,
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


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def make_6face_cube_hang_seeds(
    cpu_env: BlindRobotEnv,
    q_home: np.ndarray,
    hang_mj_gid: int,
    target_xyz: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate 6 symmetric orthogonal cube-face SO(3) root orientations (100% body- & world-agnostic!).
    Guarantees all 6 faces of the body (feet-first, head/hands-first, prone, supine, left-side, right-side)
    are tested on EVERY target instead of relying on 14.6% single-quaternion luck!
    """
    model, data = cpu_env.model, cpu_env.data
    has_fj = cpu_env._root_freejoint_name is not None
    r_qadr = int(model.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_fj else 0
    j_qadrs = [int(model.joint(n).qposadr[0]) for n in cpu_env._joint_names]
    j_low, j_high, j_lim = cpu_env._jnt_low, cpu_env._jnt_high, cpu_env._jnt_limited

    s2 = 1.0 / math.sqrt(2.0)
    cube_quats = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        np.array([s2, s2, 0.0, 0.0], dtype=np.float64),
        np.array([s2, -s2, 0.0, 0.0], dtype=np.float64),
        np.array([s2, 0.0, s2, 0.0], dtype=np.float64),
        np.array([s2, 0.0, -s2, 0.0], dtype=np.float64),
    ]
    # Small random global rotation jitter so cube faces aren't locked to world coordinate axes!
    q_jit = np.array([1.0, *rng.normal(scale=0.14, size=3)], dtype=np.float64)
    q_jit /= np.linalg.norm(q_jit)
    q_base_root = q_home[r_qadr + 3 : r_qadr + 7].astype(np.float64) if has_fj else np.array([1.0, 0.0, 0.0, 0.0])

    seeds: list[np.ndarray] = []
    for fi, q_face in enumerate(cube_quats):
        q = q_home.astype(np.float64).copy()
        if has_fj:
            qf = quat_mul_np(q_jit, quat_mul_np(q_base_root, q_face))
            qf /= max(float(np.linalg.norm(qf)), 1e-8)
            q[r_qadr + 3 : r_qadr + 7] = qf
        spread = 0.0 if fi == 0 else 0.22
        for ji, adr in enumerate(j_qadrs):
            if j_lim[ji]:
                mid = 0.5 * (j_low[ji] + j_high[ji])
                half = 0.5 * (j_high[ji] - j_low[ji]) * spread
                q[adr] = mid if spread == 0.0 else rng.uniform(mid - half, mid + half)
            elif spread > 0.0:
                q[adr] = rng.uniform(-0.5, 0.5)
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        if has_fj:
            data.qpos[r_qadr : r_qadr + 3] += np.asarray(target_xyz, dtype=np.float64) - data.geom_xpos[hang_mj_gid]
            resolve_penetration_along_contact_normals(model, data, r_qadr)
        seeds.append(data.qpos.astype(np.float32).copy())
    return seeds


def compute_coord_free_posture_weights(
    q_arr: np.ndarray,
    model: mujoco.MjModel,
    phys_gids: list[int],
    root_bid: int,
    L_span: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute coordinate-axis-free inverse-crowd-density weights `w_i ~ 1 / rho_i` over `M_all` postures.
    Eliminates redundant ground-pose crowding AND eliminates arbitrary `75%/25%` reset percentages!
    Returns `(weights, feat_matrix)`.
    """
    d_tmp = mujoco.MjData(model)
    feats: list[np.ndarray] = []
    for q in q_arr:
        d_tmp.qpos[:] = q.astype(np.float64)
        mujoco.mj_forward(model, d_tmp)
        p_r = d_tmp.xpos[root_bid]
        R_r = d_tmp.xmat[root_bid].reshape(3, 3)
        g_rel = (d_tmp.geom_xpos[phys_gids] - p_r[None, :]) / max(L_span, 1e-4)
        feats.append(np.concatenate([R_r.ravel() * 0.35, g_rel.ravel()], axis=0))
    F_mat = np.stack(feats, axis=0).astype(np.float64)
    diff = F_mat[:, None, :] - F_mat[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    pos_d2 = dist_sq[dist_sq > 1e-6]
    sigma2 = float(np.median(pos_d2)) * 0.22 if len(pos_d2) > 0 else 1.0
    rho = np.sum(np.exp(-dist_sq / max(sigma2, 1e-4)), axis=1)
    w = 1.0 / np.maximum(rho, 1.0)
    return (w / np.sum(w)).astype(np.float32), F_mat.astype(np.float32)


def select_diverse_continuation_templates(
    holds: list[dict[str, Any]],
    q_home: np.ndarray,
    phys_gids: list[int],
    root_bid: int,
    L_span: float,
    model: mujoco.MjModel,
    max_templates: int = 8,
) -> list[np.ndarray]:
    """Farthest-Point Sampling in coordinate-free posture space starting farthest from `q_home` (zero z-axis!)."""
    if not holds:
        return []
    q_all = np.stack([q_home] + [h["q_hold"] for h in holds], axis=0)
    _, F_mat = compute_coord_free_posture_weights(q_all, model, phys_gids, root_bid, L_span)
    f_home = F_mat[0]
    f_holds = F_mat[1:]
    min_dists = np.linalg.norm(f_holds - f_home[None, :], axis=-1)

    templates: list[np.ndarray] = []
    for _ in range(min(max_templates, len(holds))):
        best_i = int(np.argmax(min_dists))
        if min_dists[best_i] < 0.15 and templates:
            break
        templates.append(holds[best_i]["q_hold"].copy())
        d_new = np.linalg.norm(f_holds - f_holds[best_i : best_i + 1], axis=-1)
        min_dists = np.minimum(min_dists, d_new)
    return templates


def compute_3d_calm_step_reward_gpu(
    dist_next: torch.Tensor,
    prev_dist: torch.Tensor,
    part_spd: torch.Tensor,
    body_spd_rms: torch.Tensor,
    hold_streak: torch.Tensor,
    act_clamped: torch.Tensor,
    prev_act: torch.Tensor,
    bad_mask: torch.Tensor,
    L_span: float,
    pos_tol: float,
    hold_milestone_req: int = 16,
) -> torch.Tensor:
    """100% coordinate-axis-free 3D reward using unit-consistent 3D whole-body RMS geom speed `body_spd_rms`."""
    prog = torch.clamp(prev_dist - dist_next, -0.16, 0.16)
    in_tol = (~bad_mask) & (dist_next <= pos_tol)
    in_calm = in_tol & (part_spd <= V_CALM_STRICT) & (body_spd_rms <= V_BODY_CALM_STRICT)
    hit_milestone = in_calm & (hold_streak == hold_milestone_req)
    act_rate = torch.mean((act_clamped - prev_act) ** 2, dim=-1)

    r = (
        -0.75 * (dist_next / L_span)
        + 1.35 * torch.exp(-dist_next / (0.24 * L_span))
        + 1.80 * torch.exp(-dist_next / pos_tol)
        + 5.00 * (prog / L_span)
        + 1.20 * in_tol.float()
        + 3.50 * in_calm.float()
        + 11.0 * hit_milestone.float()
        - 0.035 * part_spd * in_tol.float()
        - 0.055 * body_spd_rms * in_tol.float()
        - 0.005 * act_rate
    )
    return torch.where(bad_mask, torch.full_like(r, -6.0), r)


@torch.no_grad()
def eval_hang_holds_3d_calm_gpu(
    policy: SE3MultiGeomActorCritic,
    gpu_env: UniversalMjWarpEnv,
    phys_gids_gpu: torch.Tensor,
    hold_q_t: torch.Tensor,
    hold_v_t: torch.Tensor,
    hold_a_t: torch.Tensor,
    hold_g_t: torch.Tensor,
    hold_tgt_t: torch.Tensor,
    L_span: float,
    pos_tol: float,
    dt: float,
    eval_ticks: int = 75,
    req_calm_ticks: int = 50,
) -> dict[str, Any]:
    """Check 3.0 s unassisted hold survival across discovered Hang postures using pure 3D `v_body_rms`."""
    dev = gpu_env.device
    N = gpu_env.num_envs
    M_h = int(hold_q_t.shape[0])
    q_f = hold_q_t[0:1].expand(N, -1).clone()
    v_f = hold_v_t[0:1].expand(N, -1).clone()
    a_f = hold_a_t[0:1].expand(N, -1).clone()
    g_f = torch.zeros(N, dtype=torch.long, device=dev)
    t_f = torch.zeros((N, 3), dtype=torch.float32, device=dev)
    q_f[:M_h], v_f[:M_h], a_f[:M_h] = hold_q_t, hold_v_t, hold_a_t
    g_f[:M_h], t_f[:M_h] = hold_g_t, hold_tgt_t
    gpu_env.branch_from_snapshots(torch.arange(N, device=dev), q_f, v_f, a_f)

    prev_g = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    obs, prev_g, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, prev_g, g_f, t_f, L_span, pos_tol, dt)
    streak = torch.zeros(M_h, dtype=torch.long, device=dev)
    max_streak = torch.zeros(M_h, dtype=torch.long, device=dev)

    for _ in range(eval_ticks):
        act = policy.act_deterministic(obs)
        _, _, bad = gpu_env.step(act, motor_noise_override=0.0, apply_sensor_noise=False)
        g_prev_step = prev_g[:M_h].clone()
        obs, prev_g, spd, dist = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, prev_g, g_f, t_f, L_span, pos_tol, dt)
        v_all = torch.linalg.norm((prev_g[:M_h] - g_prev_step) / dt, dim=-1)
        body_rms = torch.sqrt(torch.mean(v_all * v_all, dim=-1))
        ok = (~bad[:M_h]) & (dist[:M_h] <= pos_tol) & (spd[:M_h] <= V_CALM_STRICT) & (body_rms <= V_BODY_CALM_STRICT)
        streak = torch.where(ok, streak + 1, torch.zeros_like(streak))
        max_streak = torch.maximum(max_streak, streak)

    survived = (max_streak >= req_calm_ticks) & (streak >= 20)
    return {
        "n_survived": int(survived.sum().item()),
        "n_total": M_h,
        "survival_rate": round(float(survived.float().mean().item()), 4),
    }


@torch.no_grad()
def eval_tasks_3d_calm_cpu(
    policy: SE3MultiGeomActorCritic,
    cpu_env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    phys_gids: list[int],
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    tasks: list[dict[str, Any]],
    L_span: float,
    pos_tol: float,
    dt: float,
    max_ticks: int = 195,
    hold_req: int = 25,
    record_max_clips: int = 0,
) -> dict[str, Any]:
    """Exact `fp64` CPU closed-loop evaluator (`xfrc_applied === 0`) requiring `1.0 s` strict 3D whole-body calm hold."""
    dev = next(policy.parameters()).device
    results: list[dict[str, Any]] = []
    clips: list[dict[str, Any]] = []

    for idx, tk in enumerate(tasks):
        gl = int(tk["g_local"])
        gname = str(tk["g_name"])
        tgt = np.asarray(tk["target_xyz"], dtype=np.float32)
        cpu_env.reset(seed=0)
        sync_cpu_state(cpu_env, q_start, v_start, a_start)
        prev_g = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
        obs_c, prev_g, _, d0 = build_se3_multigeom_obs_cpu(cpu_env, gpu_ref, phys_gids, prev_g, gl, tgt, L_span, pos_tol, dt)

        rec_this = len(clips) < record_max_clips
        q_hist = [cpu_env.data.qpos.astype(np.float32).copy()] if rec_this else []
        pt_hist = [prev_g[gl].copy()] if rec_this else []

        streak = 0
        solved = False
        solve_time_s: float | None = None
        min_err = d0

        for t in range(max_ticks):
            assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
            u = policy.act_deterministic(torch.as_tensor(obs_c, dtype=torch.float32, device=dev).unsqueeze(0))[0].cpu().numpy()
            cpu_env.step(u.astype(np.float64))
            if not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel))):
                break

            g_before = prev_g.copy()
            obs_c, prev_g, spd_now, d_now = build_se3_multigeom_obs_cpu(
                cpu_env, gpu_ref, phys_gids, prev_g, gl, tgt, L_span, pos_tol, dt
            )
            v_geoms = np.linalg.norm((prev_g - g_before) / dt, axis=-1)
            body_rms = float(np.sqrt(np.mean(v_geoms * v_geoms)))
            min_err = min(min_err, d_now)

            if rec_this:
                q_hist.append(cpu_env.data.qpos.astype(np.float32).copy())
                pt_hist.append(prev_g[gl].copy())

            if d_now <= pos_tol and spd_now <= V_CALM_STRICT and body_rms <= V_BODY_CALM_STRICT:
                streak += 1
                if streak >= hold_req and not solved:
                    solved = True
                    solve_time_s = round((t + 1) * dt, 2)
                    if not rec_this:
                        break
                if solved and streak >= hold_req + 12:
                    break
            else:
                streak = 0

        results.append({
            "task_id": int(tk.get("task_id", idx)),
            "g_local": gl,
            "g_name": gname,
            "target_xyz": [round(float(x), 4) for x in tgt],
            "elev_m": float(tk.get("elev_along_n0_m", tgt[2])),
            "solved": solved,
            "time_s": solve_time_s,
            "min_err_cm": round(min_err * 100.0, 2),
        })
        if rec_this and len(q_hist) > 2:
            clips.append({
                "qpos": np.asarray(q_hist, dtype=np.float32),
                "pt": np.asarray(pt_hist, dtype=np.float32),
                "tgt": np.repeat(tgt[None, :], len(q_hist), axis=0),
                "g_name": gname,
                "elev_m": float(tk.get("elev_along_n0_m", tgt[2])),
                "solved": solved,
                "time_s": solve_time_s,
                "min_err_cm": round(min_err * 100.0, 2),
            })

    n_sol = sum(1 for r in results if r["solved"])
    by_geom: dict[str, dict[str, Any]] = {}
    for r in results:
        gn = r["g_name"]
        st = by_geom.setdefault(gn, {"solved": 0, "total": 0})
        st["total"] += 1
        st["solved"] += int(r["solved"])
    for st in by_geom.values():
        st["rate"] = round(st["solved"] / max(st["total"], 1), 3)

    return {
        "n_solved": n_sol,
        "n_total": len(results),
        "hold_rate": round(n_sol / max(len(results), 1), 4),
        "median_min_err_cm": round(float(np.median([r["min_err_cm"] for r in results])) if results else 99.0, 2),
        "by_geom": by_geom,
        "per_task": results,
        "clips": clips,
    }


@torch.no_grad()
def eval_chain_3d_calm_cpu(
    policy: SE3MultiGeomActorCritic,
    cpu_env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    phys_gids: list[int],
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    waypoints: list[dict[str, Any]],
    L_span: float,
    pos_tol: float,
    dt: float,
    ticks_per_hop: int = 145,
    hold_req: int = 20,
) -> dict[str, Any]:
    dev = next(policy.parameters()).device
    cpu_env.reset(seed=0)
    sync_cpu_state(cpu_env, q_start, v_start, a_start)
    prev_g = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()

    hop_idx = 0
    cur_gl = int(waypoints[0]["g_local"])
    cur_tgt = np.asarray(waypoints[0]["target_xyz"], dtype=np.float32)
    obs_c, prev_g, _, _ = build_se3_multigeom_obs_cpu(cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt)

    q_hist = [cpu_env.data.qpos.astype(np.float32).copy()]
    pt_hist = [prev_g[cur_gl].copy()]
    tgt_hist = [cur_tgt.copy()]

    streak = 0
    hop_ticks = 0
    hops_solved = 0
    hold_body_z: list[float] = []

    for _ in range(ticks_per_hop * len(waypoints)):
        assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
        u = policy.act_deterministic(torch.as_tensor(obs_c, dtype=torch.float32, device=dev).unsqueeze(0))[0].cpu().numpy()
        cpu_env.step(u.astype(np.float64))
        hop_ticks += 1
        if not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel))):
            break

        g_before = prev_g.copy()
        obs_c, prev_g, spd_now, d_now = build_se3_multigeom_obs_cpu(
            cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt
        )
        v_geoms = np.linalg.norm((prev_g - g_before) / dt, axis=-1)
        body_rms = float(np.sqrt(np.mean(v_geoms * v_geoms)))

        q_hist.append(cpu_env.data.qpos.astype(np.float32).copy())
        pt_hist.append(prev_g[cur_gl].copy())
        tgt_hist.append(cur_tgt.copy())

        if d_now <= pos_tol and spd_now <= V_CALM_STRICT and body_rms <= V_BODY_CALM_STRICT:
            streak += 1
            if streak >= hold_req:
                hops_solved += 1
                hold_body_z.append(float(np.mean(prev_g[:, 2])))
                hop_idx += 1
                if hop_idx >= len(waypoints):
                    break
                cur_gl = int(waypoints[hop_idx]["g_local"])
                cur_tgt = np.asarray(waypoints[hop_idx]["target_xyz"], dtype=np.float32)
                streak, hop_ticks = 0, 0
                obs_c, _, _, _ = build_se3_multigeom_obs_cpu(
                    cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt
                )
        else:
            streak = 0
            if hop_ticks >= ticks_per_hop:
                hop_idx += 1
                if hop_idx >= len(waypoints):
                    break
                cur_gl = int(waypoints[hop_idx]["g_local"])
                cur_tgt = np.asarray(waypoints[hop_idx]["target_xyz"], dtype=np.float32)
                streak, hop_ticks = 0, 0
                obs_c, _, _, _ = build_se3_multigeom_obs_cpu(
                    cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt
                )

    return {
        "qpos": np.asarray(q_hist, dtype=np.float32),
        "pt": np.asarray(pt_hist, dtype=np.float32),
        "tgt": np.asarray(tgt_hist, dtype=np.float32),
        "hops_solved": hops_solved,
        "hops_total": len(waypoints),
        "mean_hold_body_z_m": round(float(np.mean(hold_body_z)) if hold_body_z else 0.0, 3),
    }


def render_plot(
    out_png: Path,
    title: str,
    metrics_hist: list[dict[str, Any]],
    geom_names: list[str],
    test_hang_by_geom: dict[str, dict[str, Any]],
    rl_unseen_feas: dict[str, Any],
    rl_unseen_raw: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3), dpi=130)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax = axes[0]
    xs = [m["steps"] / 1e6 for m in metrics_hist]
    ax.plot(xs, [m["hang_hold_survival"] * 100.0 for m in metrics_hist], "o-", lw=2.0, label="Hang/Stand Survival (3.0s)")
    ax.plot(xs, [m["stand_reach_rate"] * 100.0 for m in metrics_hist], "d-", lw=2.0, label="Stand -> Unseen Feasible (fp64 CPU)")
    ax.plot(xs, [m["unseen_feasible_hold_rate"] * 100.0 for m in metrics_hist], "s-", lw=2.0, label="Node0 -> Unseen Feasible (fp64 CPU)")
    ax.plot(xs, [m["chain10_solve_rate"] * 100.0 for m in metrics_hist], "^-", lw=2.0, label="0-TP 10-Hop Multi-Geom Chain")
    ax.set_xlabel("Online PPO Steps (Millions)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="lower right")
    ax.set_title("Zero-Stage-1 Adaptive->Naive Learning")

    ax2 = axes[1]
    y_pos = np.arange(len(geom_names))
    h_r = [test_hang_by_geom.get(gn, {}).get("rate", 0.0) * 100.0 for gn in geom_names]
    n0_r = [rl_unseen_raw["by_geom"].get(gn, {}).get("rate", 0.0) * 100.0 for gn in geom_names]
    ax2.barh(y_pos - 0.18, h_r, height=0.35, color="#4C78A8", label="Static Hang Feasible (%)")
    ax2.barh(y_pos + 0.18, n0_r, height=0.35, color="#F58518", label="Closed-Loop RL from Node0 (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(geom_names, fontsize=8)
    ax2.set_xlabel("Unseen Raw Cube Hold Rate (%)")
    ax2.set_xlim(0, 105)
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.set_title("All Body Geoms: Physical Ceiling vs RL")

    ax3 = axes[2]
    per_f = rl_unseen_feas["per_task"]
    if per_f:
        elevs = np.array([r["elev_m"] for r in per_f])
        sols = np.array([1.0 if r["solved"] else 0.0 for r in per_f])
        bins = np.linspace(0.0, max(float(elevs.max()) * 1.02, 0.4), 5)
        lbls, vals = [], []
        for bi in range(len(bins) - 1):
            m_b = (elevs >= bins[bi]) & (elevs < bins[bi + 1] if bi < len(bins) - 2 else elevs <= bins[bi + 1])
            cnt = int(m_b.sum())
            lbls.append(f"[{bins[bi]:.2f},\n{bins[bi+1]:.2f})m\n(n={cnt})")
            vals.append(float(sols[m_b].mean() * 100.0) if cnt > 0 else 0.0)
        bars = ax3.bar(np.arange(len(lbls)), vals, color="#54A24B", width=0.55)
        for br, vb in zip(bars, vals):
            ax3.text(br.get_x() + br.get_width() / 2.0, vb + 1.8, f"{vb:.0f}%", ha="center", fontsize=8.5)
        ax3.set_xticks(np.arange(len(lbls)))
        ax3.set_xticklabels(lbls, fontsize=8.5)
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("Node0 -> Unseen Feasible Hold Rate (%)")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.set_title("Unseen Feasible Mastery vs Elevation")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", type=str, default="exp2_1L_adaptive_from_hang")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--cube-scale", type=float, default=1.0)
    ap.add_argument("--targets-per-geom", type=int, default=8)
    ap.add_argument("--test-per-geom", type=int, default=3)
    ap.add_argument("--hang-splines", type=int, default=64)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--ppo-updates", type=int, default=240)
    ap.add_argument("--rollout-steps", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--init-r-goal-frac", type=float, default=0.26, help="Initial adaptive goal radius in units of L_span (set >=3.0 for pure naive from step 1)")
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
    hang_cache_pt = save_dir / "hang_cache.pt"
    metrics_jsonl = save_dir / "metrics.jsonl"
    if metrics_jsonl.exists():
        metrics_jsonl.unlink()

    frame_skip = 10
    action_smoothing = 0.55
    N = int(args.num_envs)
    gamma = 0.985
    gae_lambda = 0.95

    log(
        f"=== STARTING {args.exp_name} | robot={args.robot} | cube=({args.cube_scale:.2f}L)^3 | "
        f"train={args.targets_per_geom}/geom | NO STAGE 1 | init_r_goal={args.init_r_goal_frac:.2f}L ==="
    )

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

    bw = float(gpu_env._body_weight_n)
    mass = max(bw / 9.81, 0.5)
    n_bodies = max(1, gpu_env.model.nbody - 1)
    kp = 21.0 * max(bw, 20.0) / L
    kd = 2.2 * math.sqrt(kp * (mass / n_bodies))
    hanger = MultiGeomVirtualHangerGpuStepper(gpu_env, phys_gids[0], phys_bids[0], kp=kp, kd=kd)
    h_parity = verify_multi_geom_hanger_parity(gpu_env, hanger, args.robot, phys_gids, phys_bids)

    cpu_eval.reset(seed=0)
    cpu_eval.data.xfrc_applied[:] = 0.0
    for _ in range(25):
        cpu_eval.step(np.zeros(act_dim, dtype=np.float64))
    q_home = cpu_eval.data.qpos.astype(np.float32).copy()
    v_home = cpu_eval.data.qvel.astype(np.float32).copy()
    a_home = cpu_eval._smoothed_action.astype(np.float32).copy()

    # Check SE(3) obs parity
    sync_cpu_state(cpu_eval, q_home, v_home, a_home)
    prev_g_c0 = cpu_eval.data.geom_xpos[phys_gids].astype(np.float32).copy()
    cpu_eval.step(a_home.astype(np.float64))
    gpu_env.branch_from_snapshots(
        torch.arange(N, device=device),
        torch.as_tensor(q_home[None, :], device=device).expand(N, -1),
        torch.as_tensor(v_home[None, :], device=device).expand(N, -1),
        torch.as_tensor(a_home[None, :], device=device).expand(N, -1),
    )
    hanger.clear_all_forces()
    prev_g_g0 = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    gpu_env.step(torch.as_tensor(a_home[None, :], device=device).expand(N, -1), motor_noise_override=0.0, apply_sensor_noise=False)
    obs_g_chk, _, _, _ = build_se3_multigeom_obs_gpu(
        gpu_env, phys_gids_gpu, prev_g_g0,
        torch.zeros(N, dtype=torch.long, device=device),
        torch.as_tensor((prev_g_c0[0] + 0.25)[None, :], device=device).expand(N, -1),
        L, pos_tol, dt,
    )
    obs_c_chk, _, _, _ = build_se3_multigeom_obs_cpu(
        cpu_eval, gpu_env, phys_gids, prev_g_c0, 0, prev_g_c0[0] + 0.25, L, pos_tol, dt
    )
    obs_parity = float(np.max(np.abs(obs_g_chk[0].detach().cpu().numpy() - obs_c_chk)))
    obs_dim = int(obs_c_chk.shape[0])
    assert obs_parity < 1e-4
    log(f"[PARITY] Hanger={h_parity:.3e} | SE(3) Obs={obs_parity:.3e} (obs_dim={obs_dim}, act_dim={act_dim}, G={G})")

    ws_frame = infer_coord_free_workspace_frame(cpu_eval.model, q_home, phys_gids)

    # ==================================================================
    # PHASE A: Static Multi-Geom `Hang -> F=0` Initial-Posture Discovery
    # ==================================================================
    if hang_cache_pt.exists():
        cache = torch.load(hang_cache_pt, map_location="cpu", weights_only=False)
        train_tasks = cache["train_tasks"]
        train_holds = cache["train_holds"]
        test_tasks = cache["test_tasks"]
        unseen_feasible_tasks = cache["unseen_feasible_tasks"]
        train_hang_by_geom = cache["train_hang_by_geom"]
        test_hang_by_geom = cache["test_hang_by_geom"]
        log(f"[CACHE LOADED] {len(train_holds)} verified >=2.0s Hang postures | {len(unseen_feasible_tasks)}/{len(test_tasks)} unseen feasible")
    else:
        train_tasks = sample_uniform_multigeom_tasks(
            cpu_eval.model, morph, ws_frame, L, args.cube_scale, args.targets_per_geom, seed=args.seed * 100 + 19
        )
        test_tasks = sample_uniform_multigeom_tasks(
            cpu_eval.model, morph, ws_frame, L, args.cube_scale, args.test_per_geom, seed=999999
        )
        rng_s = np.random.default_rng(args.seed + 888)
        jobs_1a: list[dict[str, Any]] = []
        for tk in train_tasks:
            gl = int(tk["g_local"])
            # 6 symmetric orthogonal cube-face SO(3) seeds per task (covers all 6 sides of the body deterministically!)
            for si, q_seed in enumerate(make_6face_cube_hang_seeds(cpu_eval, q_home, phys_gids[gl], tk["target_xyz"], rng_s)):
                jobs_1a.append({**tk, "q": q_seed, "tag": f"t{tk['task_id']}_f{si}"})

        log(f"=== PHASE A1 (6-FACE CUBE STATIC HANG PASS 1A, S={args.hang_splines}): {len(train_tasks)} tasks -> {len(jobs_1a)} jobs ===")
        holds_1a = run_static_hang_jobs_gpu(
            gpu_env, hanger, phys_gids, phys_bids, scale, jobs_1a,
            S=args.hang_splines, anneal_ticks=76, post_zero_ticks=66, base_seed=101, tag_prefix="HANG_1A",
        )
        templates = select_diverse_continuation_templates(
            holds_1a, q_home, phys_gids, gpu_env._root_body_id, L, cpu_eval.model, max_templates=8
        )
        solved_1a = {int(h["task_id"]) for h in holds_1a}
        jobs_1b: list[dict[str, Any]] = []
        if templates:
            for tk in train_tasks:
                tid = int(tk["task_id"])
                gl = int(tk["g_local"])
                if tid not in solved_1a:
                    for ti, qt in enumerate(templates[:3]):
                        qc = make_hang_seed_qpos(cpu_eval, qt, phys_gids[gl], tk["target_xyz"], False, 0.10, rng_s)
                        jobs_1b.append({**tk, "q": qc, "tag": f"t{tid}_c{ti}"})
                else:
                    # Seed solved tasks from the 2 postures farthest from q_home to discover standing/squatting dual modes!
                    for ti, qt in enumerate(templates[:2]):
                        qc = make_hang_seed_qpos(cpu_eval, qt, phys_gids[gl], tk["target_xyz"], False, 0.08, rng_s)
                        jobs_1b.append({**tk, "q": qc, "tag": f"t{tid}_alt{ti}"})

        log(f"=== PHASE A2 (CONTINUATION STATIC HANG PASS 1B): {len(jobs_1b)} jobs from {len(templates)} posture-distinct templates ===")
        holds_1b = (
            run_static_hang_jobs_gpu(
                gpu_env, hanger, phys_gids, phys_bids, scale, jobs_1b,
                S=args.hang_splines, anneal_ticks=68, post_zero_ticks=66, base_seed=303, tag_prefix="HANG_1B",
            )
            if jobs_1b else []
        )

        # Keep up to 2 posture-distinct verified holds per task (measured by full-body 3D geom layout difference, zero z-axis!)
        d_tmp = mujoco.MjData(cpu_eval.model)
        def _posture_layout(q_vec: np.ndarray) -> np.ndarray:
            d_tmp.qpos[:] = q_vec.astype(np.float64)
            mujoco.mj_forward(cpu_eval.model, d_tmp)
            pr = d_tmp.xpos[gpu_env._root_body_id]
            return ((d_tmp.geom_xpos[phys_gids] - pr[None, :]) / L).ravel().astype(np.float32)

        holds_by_task: dict[int, list[dict[str, Any]]] = {}
        layouts_by_task: dict[int, list[np.ndarray]] = {}
        # Prefer postures farthest from supine q_home first so standing/squatting postures are never dropped!
        lay_home = _posture_layout(q_home)
        all_cand_holds = holds_1a + holds_1b
        for h in all_cand_holds:
            h["_dist_from_home"] = float(np.linalg.norm(_posture_layout(h["q_hold"]) - lay_home))
        for h in sorted(all_cand_holds, key=lambda x: (-x["_dist_from_home"], x["mean_tail_err_cm"])):
            tid = int(h["task_id"])
            lst = holds_by_task.setdefault(tid, [])
            lays = layouts_by_task.setdefault(tid, [])
            lay_h = _posture_layout(h["q_hold"])
            if not lst:
                lst.append(h)
                lays.append(lay_h)
            elif len(lst) < 2 and float(np.linalg.norm(lay_h - lays[0])) >= 0.35:
                lst.append(h)
                lays.append(lay_h)
        train_holds = [h for lst in holds_by_task.values() for h in lst]

        # Recompute templates from full `train_holds` so unseen test calibration also benefits from standing templates!
        templates_final = select_diverse_continuation_templates(
            train_holds, q_home, phys_gids, gpu_env._root_body_id, L, cpu_eval.model, max_templates=6
        )

        train_hang_by_geom = {}
        for tk in train_tasks:
            st = train_hang_by_geom.setdefault(tk["g_name"], {"solved": 0, "total": 0})
            st["total"] += 1
            st["solved"] += int(int(tk["task_id"]) in holds_by_task)
        for st in train_hang_by_geom.values():
            st["rate"] = round(st["solved"] / max(st["total"], 1), 3)

        test_jobs: list[dict[str, Any]] = []
        for tk in test_tasks:
            gl = int(tk["g_local"])
            for si, q_seed in enumerate(make_6face_cube_hang_seeds(cpu_eval, q_home, phys_gids[gl], tk["target_xyz"], rng_s)[:3]):
                test_jobs.append({**tk, "q": q_seed, "tag": f"u{tk['task_id']}_f{si}"})
            for ti, qt in enumerate(templates_final[:2]):
                test_jobs.append({**tk, "q": make_hang_seed_qpos(cpu_eval, qt, phys_gids[gl], tk["target_xyz"], False, 0.08, rng_s), "tag": f"u{tk['task_id']}_c{ti}"})
        log(f"=== PHASE A3 (UNSEEN TEST CALIBRATION, S={args.hang_splines}): {len(test_tasks)} tasks -> {len(test_jobs)} jobs ===")
        test_holds_raw = run_static_hang_jobs_gpu(
            gpu_env, hanger, phys_gids, phys_bids, scale, test_jobs,
            S=args.hang_splines, anneal_ticks=72, post_zero_ticks=66, base_seed=707, tag_prefix="UNSEEN_CAL",
        )
        feas_ids = {int(h["task_id"]) for h in test_holds_raw}
        unseen_feasible_tasks = [tk for tk in test_tasks if int(tk["task_id"]) in feas_ids]
        test_hang_by_geom = {}
        for tk in test_tasks:
            st = test_hang_by_geom.setdefault(tk["g_name"], {"solved": 0, "total": 0})
            st["total"] += 1
            st["solved"] += int(int(tk["task_id"]) in feas_ids)
        for st in test_hang_by_geom.values():
            st["rate"] = round(st["solved"] / max(st["total"], 1), 3)

        torch.save(
            {
                "train_tasks": train_tasks,
                "train_holds": train_holds,
                "test_tasks": test_tasks,
                "unseen_feasible_tasks": unseen_feasible_tasks,
                "train_hang_by_geom": train_hang_by_geom,
                "test_hang_by_geom": test_hang_by_geom,
            },
            hang_cache_pt,
        )

    play_hang_entries = [
        {
            "qpos": h["q_seq"],
            "pt": h["pt_seq"],
            "tgt": np.repeat(h["target_xyz"][None, :], len(h["q_seq"]), axis=0),
            "category": f"hang_F0_{h['g_name']}",
            "title": f"[STATIC HANG -> F=0] geom={h['g_name']} (elev={h['elev_along_n0_m']:.2f}m, bodyZ={h['mean_body_z_m']:.2f}m)",
            "subtitle": f"fp64 CPU verified xfrc_applied===0 | hold={h['hold_dur_s']:.2f}s | tailErr={h['mean_tail_err_cm']:.2f}cm",
            "steps": 1000 - ih,
        }
        for ih, h in enumerate(sorted(train_holds, key=lambda x: (-x["elev_along_n0_m"], x["g_local"]))[:60])
    ]
    save_playable_bundle_atomic(hang_set_npz, args.robot, play_hang_entries)
    log(
        f"[HANG POSTURE POOL READY] M_h={len(train_holds)} strict >=2.0s postures across {G} geoms | "
        f"Unseen feasible={len(unseen_feasible_tasks)}/{len(test_tasks)} ({100.0*len(unseen_feasible_tasks)/max(len(test_tasks),1):.1f}%)"
    )

    # ==================================================================
    # PHASE B: Continuous Adaptive-to-Naive Multi-Geom RL from Hang Starts
    #          (ZERO Stage-1 Freezing, ZERO BC Anchor During PPO!)
    # ==================================================================
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xfrc_gpu.zero_()

    M_h = len(train_holds)
    hold_q_t = torch.as_tensor(np.stack([h["q_hold"] for h in train_holds]), dtype=torch.float32, device=device)
    hold_v_t = torch.as_tensor(np.stack([h["v_hold"] for h in train_holds]), dtype=torch.float32, device=device)
    hold_a_t = torch.as_tensor(np.stack([h["a_hold"] for h in train_holds]), dtype=torch.float32, device=device)
    hold_g_t = torch.as_tensor(np.array([int(h["g_local"]) for h in train_holds]), dtype=torch.long, device=device)
    hold_tgt_t = torch.as_tensor(np.stack([h["target_xyz"] for h in train_holds]), dtype=torch.float32, device=device)

    # Pick highest-body-center standing posture for "Stand -> Unseen Feasible" dynamic balance benchmark!
    tallest_idx = int(np.argmax([float(h["mean_body_z_m"]) for h in train_holds]))
    q_stand_ref = train_holds[tallest_idx]["q_hold"].copy()
    v_stand_ref = train_holds[tallest_idx]["v_hold"].copy()
    a_stand_ref = train_holds[tallest_idx]["a_hold"].copy()

    q_home_t = torch.as_tensor(q_home, dtype=torch.float32, device=device)
    v_home_t = torch.as_tensor(v_home, dtype=torch.float32, device=device)
    a_home_t = torch.as_tensor(a_home, dtype=torch.float32, device=device)

    # Workspace basis tensors on GPU for 100% continuous coordinate-free 3D goal sampling!
    ws_origin_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=device)
    ws_t1_t = torch.as_tensor(ws_frame["t1"], dtype=torch.float32, device=device)
    ws_t2_t = torch.as_tensor(ws_frame["t2"], dtype=torch.float32, device=device)
    ws_n0_t = torch.as_tensor(ws_frame["n0"], dtype=torch.float32, device=device)
    ws_has_surf = bool(ws_frame["has_surface"])
    ws_side = float(args.cube_scale * L)
    max_ws_diag = 2.4 * ws_side

    # Estimate initial obs normalization across diverse Hang postures + random moving goals (NOT err==0!)
    n_probe = min(N, max(M_h * 16, 1024))
    p_idx = torch.randint(0, M_h, (n_probe,), device=device)
    gpu_env.branch_from_snapshots(torch.arange(n_probe, device=device), hold_q_t[p_idx], hold_v_t[p_idx], hold_a_t[p_idx])
    g_p0 = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    rnd_g_p = torch.randint(0, G, (N,), device=device)
    u1_p = (torch.rand((N, 1), device=device) - 0.5) * ws_side
    u2_p = (torch.rand((N, 1), device=device) - 0.5) * ws_side
    u3_p = (0.03 + torch.rand((N, 1), device=device) * (ws_side - 0.03)) if ws_has_surf else ((torch.rand((N, 1), device=device) - 0.5) * ws_side)
    rnd_t_p = ws_origin_t + u1_p * ws_t1_t + u2_p * ws_t2_t + u3_p * ws_n0_t
    obs_probe, _, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, g_p0, rnd_g_p, rnd_t_p, L, pos_tol, dt)

    policy = SE3MultiGeomActorCritic(obs_dim, act_dim, hidden=512).to(device)
    # Start exploration noise at -1.45 (sigma=0.235) — exploratory without violent high-frequency ragdoll shaking!
    policy.log_std.data.fill_(-1.45)
    policy.set_obs_norm(obs_probe[:n_probe].mean(dim=0), obs_probe[:n_probe].std(dim=0))

    # Brief 4-epoch posture-reflex seeding ONLY on `(q_hold -> a_hold)` with noisy target errors so legs don't instantly ragdoll at update 1,
    # while NEVER clamping err=0 and using ZERO BC loss during PPO!
    opt_seed = torch.optim.AdamW(policy.actor.parameters(), lr=8e-4)
    for _ in range(4):
        idx_s = torch.randint(0, M_h, (min(1024, n_probe),), device=device)
        gpu_env.branch_from_snapshots(torch.arange(len(idx_s), device=device), hold_q_t[idx_s], hold_v_t[idx_s], hold_a_t[idx_s])
        gp_s = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
        tg_s = torch.zeros((N, 3), device=device)
        cg_s = torch.zeros(N, dtype=torch.long, device=device)
        cg_s[: len(idx_s)] = hold_g_t[idx_s]
        # Add 3 cm target jitter so actor doesn't collapse on exact err=0
        tg_s[: len(idx_s)] = hold_tgt_t[idx_s] + 0.03 * torch.randn((len(idx_s), 3), device=device)
        ob_s, _, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, gp_s, cg_s, tg_s, L, pos_tol, dt)
        loss_s = F.mse_loss(policy.actor(policy.norm_obs(ob_s[: len(idx_s)])), hold_a_t[idx_s])
        opt_seed.zero_grad()
        loss_s.backward()
        opt_seed.step()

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

    r_goal = float(args.init_r_goal_frac * L)

    def sample_continuous_adaptive_or_naive_goals(cur_g_sub: torch.Tensor, radius: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample continuous `(g_local, p_world*)` across ALL `G` geoms:
        - `65%` continuous free-space targets in `(s * L)^3` (pulled within `radius` of `cur_g_sub[g]` while `radius < max_ws_diag`)
        - `35%` verified Hang `(g_j, p_j*)` targets within `radius` (guaranteeing dense boundary targets on exact physical equilibria!)
        Always enforces `||p* - cur_g_sub[g]|| >= 1.6 * pos_tol` (`>= 8 cm`) so rigid freezing NEVER solves a goal!
        """
        K_s = int(cur_g_sub.shape[0])
        ar_k = torch.arange(K_s, device=device)

        # Branch 1: Pure continuous uniform `(g, p_raw)` in `(s * L)^3`
        g_cont = torch.randint(0, G, (K_s,), device=device)
        u1 = (torch.rand((K_s, 1), device=device) - 0.5) * ws_side
        u2 = (torch.rand((K_s, 1), device=device) - 0.5) * ws_side
        u3 = (0.030 + torch.rand((K_s, 1), device=device) * (ws_side - 0.030)) if ws_has_surf else ((torch.rand((K_s, 1), device=device) - 0.5) * ws_side)
        p_raw = ws_origin_t + u1 * ws_t1_t + u2 * ws_t2_t + u3 * ws_n0_t

        p_cur = cur_g_sub[ar_k, g_cont, :]
        delta = p_raw - p_cur
        d_raw = torch.clamp(torch.linalg.norm(delta, dim=-1, keepdim=True), min=1e-6)
        min_move = min(1.7 * pos_tol, 0.5 * radius)
        if radius < max_ws_diag:
            # Map distance smoothly into `[min_move, radius]`!
            t_len = min_move + torch.rand((K_s, 1), device=device) * max(radius - min_move, 0.04)
            p_cont = p_cur + (delta / d_raw) * torch.minimum(d_raw, t_len)
        else:
            p_cont = torch.where(d_raw < min_move, p_cur + (delta / d_raw) * min_move, p_raw)

        if ws_has_surf:
            # Project any sub-surface point cleanly above contact plane (`>= 0.028 m` along `n0`, zero z-axis hardcoding!)
            h_n0 = torch.sum((p_cont - ws_origin_t) * ws_n0_t, dim=-1, keepdim=True)
            deficit = torch.clamp(0.028 - h_n0, min=0.0)
            p_cont = p_cont + deficit * ws_n0_t

        # Branch 2: Verified Hang `(g_j, p_j*)` targets within `radius` (and `>= min_move` away!)
        d_mat = torch.linalg.norm(cur_g_sub[:, hold_g_t, :] - hold_tgt_t.unsqueeze(0), dim=-1)
        if radius < max_ws_diag:
            v_mask = (d_mat >= min_move) & (d_mat <= max(radius * 1.15, 0.22 * L))
        else:
            v_mask = d_mat >= min_move
        has_v = v_mask.any(dim=1)
        d_fb = torch.where(d_mat >= min_move, d_mat, torch.full_like(d_mat, 1e6))
        fb_top = torch.topk(d_fb, k=min(4, M_h), dim=1, largest=False).indices
        fb_m = torch.zeros_like(v_mask).scatter_(1, fb_top, True)
        v_mask = torch.where(has_v.unsqueeze(1), v_mask, fb_m)
        probs = v_mask.float()
        probs = probs / torch.clamp(probs.sum(dim=1, keepdim=True), min=1e-6)
        pick_h = torch.multinomial(probs, num_samples=1).squeeze(1)

        use_cont = torch.rand(K_s, device=device) < 0.65
        g_out = torch.where(use_cont, g_cont, hold_g_t[pick_h])
        p_out = torch.where(use_cont.unsqueeze(1), p_cont, hold_tgt_t[pick_h])
        return g_out, p_out

    # Build unified initial-posture bank = `{Node 0} U {M_h Hang postures}` weighted by coordinate-free inverse crowd density `1 / rho_i`!
    all_init_q_np = np.concatenate([q_home[None, :], np.stack([h["q_hold"] for h in train_holds])], axis=0)
    all_init_v_np = np.concatenate([v_home[None, :], np.stack([h["v_hold"] for h in train_holds])], axis=0)
    all_init_a_np = np.concatenate([a_home[None, :], np.stack([h["a_hold"] for h in train_holds])], axis=0)
    init_weights_np, _ = compute_coord_free_posture_weights(
        all_init_q_np, cpu_eval.model, phys_gids, gpu_env._root_body_id, L
    )
    init_q_t = torch.as_tensor(all_init_q_np, dtype=torch.float32, device=device)
    init_v_t = torch.as_tensor(all_init_v_np, dtype=torch.float32, device=device)
    init_a_t = torch.as_tensor(all_init_a_np, dtype=torch.float32, device=device)
    init_prob_t = torch.as_tensor(init_weights_np, dtype=torch.float32, device=device)
    hang_only_probs = init_weights_np[1:] / max(float(np.sum(init_weights_np[1:])), 1e-8)

    elev_cnt_35 = sum(1 for h in train_holds if float(h["mean_body_z_m"]) >= 0.35)
    elev_prob_35 = float(sum(init_weights_np[i + 1] for i, h in enumerate(train_holds) if float(h["mean_body_z_m"]) >= 0.35))
    log(
        f"[INVERSE-DENSITY POSTURE WEIGHTS] total_init_states={len(all_init_q_np)} (Node0 + {M_h} Hang) | "
        f"elevated/standing postures (bodyZ>=0.35m): count={elev_cnt_35}/{M_h} -> reset_share={elev_prob_35*100:.1f}% (Node0_share={init_weights_np[0]*100:.1f}%)"
    )

    rng_eval = np.random.default_rng()  # Unseeded so live_playable.npz never repeats fixed start+target loops!
    metrics_hist: list[dict[str, Any]] = []
    live_chains: list[dict[str, Any]] = []

    def evaluate_and_publish(tag: str, upd_i: int, steps_i: int) -> dict[str, Any]:
        h_surv = eval_hang_holds_3d_calm_gpu(
            policy, gpu_env, phys_gids_gpu, hold_q_t, hold_v_t, hold_a_t, hold_g_t, hold_tgt_t, L, pos_tol, dt
        )
        eval_pool = unseen_feasible_tasks if unseen_feasible_tasks else test_tasks
        perm_u = rng_eval.permutation(len(eval_pool))
        rot_tasks = [eval_pool[int(k)] for k in perm_u]

        # 1) From supine `Node 0` -> Unseen Feasible Multi-Geom (`fp64` CPU)
        n0_unseen = eval_tasks_3d_calm_cpu(
            policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
            rot_tasks, L, pos_tol, dt, max_ticks=195, hold_req=25, record_max_clips=4,
        )
        # 2) Diverse Random Hang/Stand Starts -> Random Unseen Feasible Targets (`fp64` CPU — different start posture every trial!)
        rnd_hang_clips: list[dict[str, Any]] = []
        rnd_hang_solved = 0
        rnd_hang_errs: list[float] = []
        n_rh_eval = len(rot_tasks)
        start_indices = rng_eval.choice(M_h, size=n_rh_eval, replace=n_rh_eval > M_h, p=hang_only_probs)
        for k_i, tk_u in enumerate(rot_tasks):
            hi_s = train_holds[int(start_indices[k_i])]
            res_1 = eval_tasks_3d_calm_cpu(
                policy, cpu_eval, gpu_env, phys_gids,
                hi_s["q_hold"], hi_s["v_hold"], hi_s["a_hold"],
                [tk_u], L, pos_tol, dt, max_ticks=170, hold_req=25, record_max_clips=1 if len(rnd_hang_clips) < 8 else 0,
            )
            rnd_hang_solved += res_1["n_solved"]
            rnd_hang_errs.append(res_1["per_task"][0]["min_err_cm"])
            if res_1["clips"]:
                cl0 = res_1["clips"][0]
                cl0["start_desc"] = f"HangStart({hi_s['g_name']},bodyZ={hi_s['mean_body_z_m']:.2f}m)"
                rnd_hang_clips.append(cl0)
        rh_rate = round(rnd_hang_solved / max(n_rh_eval, 1), 4)
        rh_med = round(float(np.median(rnd_hang_errs)) if rnd_hang_errs else 99.0, 2)

        # 3) Zero-teleport 10-hop continuous multi-geom tour starting from a freshly sampled Hang/Stand posture!
        ch_start = train_holds[int(rng_eval.choice(M_h, p=hang_only_probs))]
        wps = [
            hold_pool_serial[int(k)]
            for k in rng_eval.choice(len(hold_pool_serial), size=min(10, len(hold_pool_serial)), replace=len(hold_pool_serial) < 10)
        ]
        ch_res = eval_chain_3d_calm_cpu(
            policy, cpu_eval, gpu_env, phys_gids,
            ch_start["q_hold"], ch_start["v_hold"], ch_start["a_hold"],
            wps, L, pos_tol, dt, ticks_per_hop=145, hold_req=20,
        )

        r_lbl = "NAIVE_FULL" if r_goal >= max_ws_diag else f"{r_goal/L:.2f}L"
        rec = {
            "tag": tag,
            "update": upd_i,
            "steps": steps_i,
            "wall_s": round(time.perf_counter() - t_global, 1),
            "r_goal": r_lbl,
            "hang_hold_survival": h_surv["survival_rate"],
            "hang_survived_str": f"{h_surv['n_survived']}/{h_surv['n_total']}",
            "stand_reach_rate": rh_rate,
            "stand_reach_str": f"{rnd_hang_solved}/{n_rh_eval}",
            "stand_med_err_cm": rh_med,
            "unseen_feasible_hold_rate": n0_unseen["hold_rate"],
            "unseen_feasible_str": f"{n0_unseen['n_solved']}/{n0_unseen['n_total']}",
            "unseen_feasible_med_err_cm": n0_unseen["median_min_err_cm"],
            "chain10_solve_rate": round(ch_res["hops_solved"] / max(ch_res["hops_total"], 1), 3),
            "chain10_str": f"{ch_res['hops_solved']}/{ch_res['hops_total']}",
            "chain_mean_body_z_m": ch_res["mean_hold_body_z_m"],
        }
        metrics_hist.append(rec)
        with metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        log(
            f"[EVAL {tag:8s} | {steps_i/1e6:5.1f}M | r={r_lbl:10s} | {rec['wall_s']:5.1f}s] "
            f"HangSurv(3s):{rec['hang_survived_str']}({h_surv['survival_rate']*100:4.1f}%) | "
            f"RndHang->Unseen:{rec['stand_reach_str']}({rh_rate*100:4.1f}%,med={rh_med:.1f}cm) | "
            f"Node0->Unseen:{rec['unseen_feasible_str']}({n0_unseen['hold_rate']*100:4.1f}%,med={n0_unseen['median_min_err_cm']:.1f}cm) | "
            f"10-Hop:{rec['chain10_str']}(bodyZ={rec['chain_mean_body_z_m']:.2f}m)"
        )

        ckpt_payload = {
            "algo": "se3_multigeom_hang_rl",
            "robot": args.robot,
            "cube_scale": args.cube_scale,
            "frame_skip": frame_skip,
            "action_smoothing": action_smoothing,
            "L_span": L,
            "pos_tol": pos_tol,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden": 512,
            "stage": f"ADAPTIVE_{r_lbl}",
            "steps": steps_i,
            "metrics": rec,
            "policy": policy.state_dict(),
            "q_home": q_home,
            "v_home": v_home,
            "a_home": a_home,
            "hold_pool": hold_pool_serial,
        }
        atomic_torch_save(ckpt_payload, latest_pt)

        wp_names = "->".join(w["g_name"] for w in wps[:5]) + "..."
        live_chains.append({
            "qpos": ch_res["qpos"],
            "pt": ch_res["pt"],
            "tgt": ch_res["tgt"],
            "category": "random_hang_chain",
            "title": f"[{tag} | r={r_lbl}] 10-Hop from Hang({ch_start['g_name']},bodyZ={ch_start['mean_body_z_m']:.2f}m) ({wp_names}) [{rec['chain10_str']}]",
            "subtitle": f"RndHang->Unseen={rh_rate*100:.1f}% | Node0->Unseen={n0_unseen['hold_rate']*100:.1f}% | bodyZ={rec['chain_mean_body_z_m']:.2f}m",
        })
        # Put short diverse RandomHangStart -> RandomUnseenTarget clips FIRST so live_playable.npz shows fresh random Hang starts immediately!
        bundle = [
            *[
                {
                    "qpos": cl["qpos"],
                    "pt": cl["pt"],
                    "tgt": cl["tgt"],
                    "category": f"rnd_hang_to_{cl['g_name']}",
                    "title": f"[{tag}] {cl['start_desc']} -> Unseen {cl['g_name']} (elev={cl['elev_m']:.2f}m) [{'HELD '+str(cl['time_s'])+'s' if cl['solved'] else 'minErr='+str(cl['min_err_cm'])+'cm'}]",
                    "subtitle": "Random Hang/Stand posture -> Random Unseen Target (fp64 CPU, F=0)",
                    "steps": steps_i + 700 - ic,
                }
                for ic, cl in enumerate(rnd_hang_clips)
            ],
            *[
                {
                    "qpos": cl["qpos"],
                    "pt": cl["pt"],
                    "tgt": cl["tgt"],
                    "category": f"node0_to_{cl['g_name']}",
                    "title": f"[{tag}] Node0 -> Unseen {cl['g_name']} (elev={cl['elev_m']:.2f}m) [{'HELD '+str(cl['time_s'])+'s' if cl['solved'] else 'minErr='+str(cl['min_err_cm'])+'cm'}]",
                    "subtitle": "Full ground-to-hold transition (fp64 CPU, F=0)",
                    "steps": steps_i + 500 - ic,
                }
                for ic, cl in enumerate(n0_unseen["clips"])
            ],
            {**live_chains[-1], "steps": steps_i + 300},
        ]
        save_playable_bundle_atomic(live_npz, args.robot, bundle)
        return {**rec, "ckpt_payload": ckpt_payload}

    r0 = evaluate_and_publish("INIT", 0, 0)
    best_score = r0["unseen_feasible_hold_rate"] * 8.0 + r0["stand_reach_rate"] * 6.0 + r0["chain10_solve_rate"] * 4.0
    atomic_torch_save(r0["ckpt_payload"], best_pt)
    log(
        f"[LIVE WATCH READY NOW]\n"
        f"  1) True Live Closed-Loop Simulator : .venv/bin/python watch_hang_rl.py --checkpoint {latest_pt}\n"
        f"  2) Auto-Reloading Highlight Stream : .venv/bin/python watch.py --playable {live_npz}"
    )

    opt_actor = torch.optim.AdamW([{"params": policy.actor.parameters()}, {"params": [policy.log_std]}], lr=2.8e-4, eps=1e-5)
    opt_critic = torch.optim.AdamW(policy.critic.parameters(), lr=5.0e-4, eps=1e-5)

    env_cmd_g = torch.zeros(N, dtype=torch.long, device=device)
    env_tgt = torch.zeros((N, 3), dtype=torch.float32, device=device)
    env_life_tick = torch.zeros(N, dtype=torch.long, device=device)
    env_goal_tick = torch.zeros(N, dtype=torch.long, device=device)
    env_streak = torch.zeros(N, dtype=torch.long, device=device)
    env_req_hold = torch.full((N,), 30, dtype=torch.long, device=device)
    env_prev_dist = torch.zeros(N, dtype=torch.float32, device=device)
    env_prev_act = torch.zeros((N, act_dim), dtype=torch.float32, device=device)
    env_prev_g = torch.zeros((N, G, 3), dtype=torch.float32, device=device)

    def reset_envs(ids: torch.Tensor) -> None:
        K_r = int(ids.numel())
        if K_r == 0:
            return
        assert float(xfrc_gpu.abs().max().item()) == 0.0
        # 100% first-principles inverse-density posture sampling across {Node 0} U {Hang postures} (zero magic 75%/25%!)
        pick_i = torch.multinomial(init_prob_t, num_samples=K_r, replacement=True)
        gpu_env.branch_from_snapshots(ids, init_q_t[pick_i], init_v_t[pick_i], init_a_t[pick_i], q_jitter=0.012, v_jitter=0.03)

        g_now = wp.to_torch(gpu_env.mjw_data.geom_xpos)[ids][:, phys_gids_gpu, :].clone()
        env_prev_g[ids] = g_now
        ng, nt = sample_continuous_adaptive_or_naive_goals(g_now, r_goal)
        env_cmd_g[ids] = ng
        env_tgt[ids] = nt
        env_life_tick[ids] = 0
        env_goal_tick[ids] = 0
        env_streak[ids] = 0
        # Randomize required hold duration in [26, 44] ticks (1.04s - 1.76s > 25-tick eval) so arrivals lock in permanently!
        env_req_hold[ids] = torch.randint(26, 45, (K_r,), device=device)
        env_prev_act[ids] = gpu_env.smoothed_action[ids].clone()
        ar_k = torch.arange(K_r, device=device)
        env_prev_dist[ids] = torch.linalg.norm(nt - g_now[ar_k, ng, :], dim=-1)

    reset_envs(torch.arange(N, dtype=torch.long, device=device))

    T_roll = int(args.rollout_steps)
    life_max_ticks = 240     # 9.6 s continuous multi-goal life before refreshing from inverse-density posture pool
    goal_timeout_ticks = 105 # 4.2 s per goal before switching to a fresh goal in place
    hold_milestone_tick = 25 # Matches 1.00 s eval threshold; switch fires at randomized env_req_hold in [26..44]!

    buf_obs = torch.zeros((T_roll, N, obs_dim), dtype=torch.float32, device=device)
    buf_raw_act = torch.zeros((T_roll, N, act_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T_roll, N), dtype=torch.float32, device=device)

    total_steps = 0
    solve_ema = 0.20
    calm_occ_ema = 0.10

    for upd in range(1, args.ppo_updates + 1):
        t_u = time.perf_counter()
        goals_solved = 0
        goals_expired = 0
        calm_ticks_sum = 0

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
                v_all_g = torch.linalg.norm((nxt_g - cur_g) / dt, dim=-1)
                body_spd_rms = torch.sqrt(torch.mean(v_all_g * v_all_g, dim=-1))

                bad = nan_f | (gpu_env.qpos.abs().max(dim=-1).values > 16.0) | (gpu_env.qvel.abs().max(dim=-1).values > 50.0)
                in_c = (~bad) & (d_nxt <= pos_tol) & (spd <= V_CALM_STRICT) & (body_spd_rms <= V_BODY_CALM_STRICT)
                calm_ticks_sum += int(in_c.sum().item())
                env_streak = torch.where(in_c, env_streak + 1, torch.zeros_like(env_streak))

                r_step = compute_3d_calm_step_reward_gpu(
                    d_nxt, env_prev_dist, spd, body_spd_rms, env_streak,
                    act_c, env_prev_act, bad, L, pos_tol, hold_milestone_req=hold_milestone_tick,
                )
                env_life_tick += 1
                env_goal_tick += 1

                g_sol = (~bad) & (env_streak >= env_req_hold)
                g_exp = (~bad) & (~g_sol) & (env_goal_tick >= goal_timeout_ticks)
                l_end = (~bad) & (env_life_tick >= life_max_ticks)

                goals_solved += int(g_sol.sum().item())
                goals_expired += int(g_exp.sum().item())

                need_boot = (g_sol | g_exp | l_end) & (~bad)
                if bool(need_boot.any()):
                    v_boot = policy.value(obs_nxt[need_boot])
                    r_step = r_step.clone()
                    r_step[need_boot] = r_step[need_boot] + gamma * v_boot

                done_gae = bad | g_sol | g_exp | l_end
                buf_rew[t] = r_step
                buf_done[t] = done_gae.float()

                env_prev_act = act_c
                env_prev_g = nxt_g
                env_prev_dist = d_nxt

                phys_ids = torch.where(bad | l_end)[0]
                if len(phys_ids) > 0:
                    reset_envs(phys_ids)

                sw_ids = torch.where((g_sol | g_exp) & (~l_end) & (~bad))[0]
                if len(sw_ids) > 0:
                    ng, nt = sample_continuous_adaptive_or_naive_goals(env_prev_g[sw_ids], r_goal)
                    env_cmd_g[sw_ids] = ng
                    env_tgt[sw_ids] = nt
                    env_goal_tick[sw_ids] = 0
                    env_streak[sw_ids] = 0
                    env_req_hold[sw_ids] = torch.randint(26, 45, (len(sw_ids),), device=device)
                    ar_s = torch.arange(len(sw_ids), device=device)
                    env_prev_dist[sw_ids] = torch.linalg.norm(nt - env_prev_g[sw_ids][ar_s, ng, :], dim=-1)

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
        flat_obs = buf_obs.reshape(-1, obs_dim)
        flat_act = buf_raw_act.reshape(-1, act_dim)
        flat_logp = buf_logp.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_ret = ret.reshape(-1)

        B_tot = flat_obs.shape[0]
        mb_size = B_tot // 6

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

                if upd > 2:
                    ratio = (new_logp - flat_logp[mb]).exp()
                    mb_a = flat_adv[mb]
                    pg1 = -mb_a * ratio
                    pg2 = -mb_a * torch.clamp(ratio, 0.80, 1.20)
                    # Pure PPO objective — ZERO BC freezing loss!
                    a_loss = torch.max(pg1, pg2).mean() - 0.0015 * ent.mean()
                    opt_actor.zero_grad()
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
                    opt_actor.step()

        calm_occ = calm_ticks_sum / float(T_roll * N)
        calm_occ_ema = 0.82 * calm_occ_ema + 0.18 * calm_occ
        tot_ev = goals_solved + goals_expired
        if tot_ev > 0:
            sr_b = goals_solved / float(tot_ev)
            solve_ema = 0.82 * solve_ema + 0.18 * sr_b
        if (solve_ema >= 0.28 or calm_occ_ema >= 0.28) and r_goal < max_ws_diag:
            r_goal = min(max_ws_diag, r_goal * 1.08)
            if r_goal >= 1.45 * ws_side:
                r_goal = max_ws_diag

        if upd % 5 == 0:
            r_lbl = "NAIVE_FULL" if r_goal >= max_ws_diag else f"{r_goal/L:.2f}L"
            log(
                f"  [PPO upd {upd:3d}/{args.ppo_updates} | {total_steps/1e6:5.1f}M | {time.perf_counter()-t_u:.2f}s] "
                f"online_solved={goals_solved:4d}/{max(tot_ev,1):4d} (ema={solve_ema*100:4.1f}%, calmOcc={calm_occ_ema*100:4.1f}%) | "
                f"r_goal={r_lbl:10s} | std={policy.log_std.exp().mean().item():.3f} | mean_r={buf_rew.mean().item():+.3f}"
            )

        if upd % args.eval_every == 0 or upd == args.ppo_updates:
            ev = evaluate_and_publish(f"PPO_{upd:03d}", upd, total_steps)
            sc = ev["unseen_feasible_hold_rate"] * 8.0 + ev["stand_reach_rate"] * 6.0 + ev["chain10_solve_rate"] * 4.0
            if sc >= best_score:
                best_score = sc
                atomic_torch_save(ev["ckpt_payload"], best_pt)

    # ==================================================================
    # PHASE C: Final fp64 CPU Audit Across All Geoms, Stand-Balance & Node0
    # ==================================================================
    best_ck = torch.load(best_pt, map_location=device, weights_only=False)
    policy.load_state_dict(best_ck["policy"])
    policy.eval()

    fin_hsurv = eval_hang_holds_3d_calm_gpu(
        policy, gpu_env, phys_gids_gpu, hold_q_t, hold_v_t, hold_a_t, hold_g_t, hold_tgt_t, L, pos_tol, dt
    )
    fin_stand_unseen = eval_tasks_3d_calm_cpu(
        policy, cpu_eval, gpu_env, phys_gids, q_stand_ref, v_stand_ref, a_stand_ref,
        unseen_feasible_tasks, L, pos_tol, dt, max_ticks=185, hold_req=25, record_max_clips=10,
    )
    fin_n0_unseen = eval_tasks_3d_calm_cpu(
        policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
        unseen_feasible_tasks, L, pos_tol, dt, max_ticks=195, hold_req=25, record_max_clips=12,
    )
    fin_n0_raw = eval_tasks_3d_calm_cpu(
        policy, cpu_eval, gpu_env, phys_gids, q_home, v_home, a_home,
        test_tasks, L, pos_tol, dt, max_ticks=195, hold_req=25, record_max_clips=0,
    )

    rng_pw = np.random.default_rng(777)
    n_pw = min(80, M_h * max(M_h - 1, 1))
    pw_solved = 0
    for _ in range(n_pw):
        i_s = int(rng_pw.integers(0, M_h))
        j_d = int(rng_pw.integers(0, M_h))
        if j_d == i_s and M_h > 1:
            j_d = (i_s + 1) % M_h
        hs, hd = train_holds[i_s], train_holds[j_d]
        r_pw = eval_tasks_3d_calm_cpu(
            policy, cpu_eval, gpu_env, phys_gids, hs["q_hold"], hs["v_hold"], hs["a_hold"],
            [{"task_id": j_d, "g_local": hd["g_local"], "g_name": hd["g_name"], "target_xyz": hd["target_xyz"]}],
            L, pos_tol, dt, max_ticks=170, hold_req=20, record_max_clips=0,
        )
        pw_solved += r_pw["n_solved"]
    pw_rate = round(pw_solved / max(n_pw, 1), 4)

    chains = []
    for ci in range(4):
        wps = [
            hold_pool_serial[int(k)]
            for k in rng_pw.choice(len(hold_pool_serial), size=min(10, len(hold_pool_serial)), replace=len(hold_pool_serial) < 10)
        ]
        q_init_c = q_stand_ref if ci < 2 else q_home
        v_init_c = v_stand_ref if ci < 2 else v_home
        a_init_c = a_stand_ref if ci < 2 else a_home
        ch_r = eval_chain_3d_calm_cpu(
            policy, cpu_eval, gpu_env, phys_gids, q_init_c, v_init_c, a_init_c,
            wps, L, pos_tol, dt, ticks_per_hop=145, hold_req=20,
        )
        chains.append((wps, ch_r, "StandStart" if ci < 2 else "Node0Start"))
    tot_ch_sol = sum(c["hops_solved"] for _, c, _ in chains)
    tot_ch_all = sum(c["hops_total"] for _, c, _ in chains)
    mean_ch_bz = round(float(np.mean([c["mean_hold_body_z_m"] for _, c, _ in chains if c["hops_solved"] > 0] or [0.0])), 3)

    showcase_entries = []
    for ci, (wps, ch_r, st_lbl) in enumerate(chains):
        wp_str = "->".join(w["g_name"] for w in wps[:5]) + "..."
        showcase_entries.append({
            "qpos": ch_r["qpos"],
            "pt": ch_r["pt"],
            "tgt": ch_r["tgt"],
            "category": f"chain_{st_lbl}",
            "title": f"[FINAL 0-TP 10-HOP ({st_lbl})] {wp_str} ({ch_r['hops_solved']}/{ch_r['hops_total']} solved)",
            "subtitle": f"fp64 CPU verified xfrc_applied===0 | mean hold bodyZ={ch_r['mean_hold_body_z_m']:.2f}m",
            "steps": 2000 - ci,
        })
    for ic, cl in enumerate(fin_stand_unseen["clips"]):
        showcase_entries.append({
            "qpos": cl["qpos"],
            "pt": cl["pt"],
            "tgt": cl["tgt"],
            "category": f"stand_to_{cl['g_name']}",
            "title": f"[STAND -> UNSEEN] {cl['g_name']} (elev={cl['elev_m']:.2f}m) [{'HELD '+str(cl['time_s'])+'s' if cl['solved'] else 'minErr='+str(cl['min_err_cm'])+'cm'}]",
            "subtitle": "Dynamic balance & reach from standing Hang posture (fp64 CPU, F=0)",
            "steps": 1700 - ic,
        })
    for ic, cl in enumerate(fin_n0_unseen["clips"]):
        showcase_entries.append({
            "qpos": cl["qpos"],
            "pt": cl["pt"],
            "tgt": cl["tgt"],
            "category": f"node0_to_{cl['g_name']}",
            "title": f"[NODE0 -> UNSEEN] {cl['g_name']} (elev={cl['elev_m']:.2f}m) [{'HELD '+str(cl['time_s'])+'s' if cl['solved'] else 'minErr='+str(cl['min_err_cm'])+'cm'}]",
            "subtitle": "Full ground-to-hold transition (fp64 CPU, F=0)",
            "steps": 1400 - ic,
        })
    save_playable_bundle_atomic(save_dir / "showcase_final_playable.npz", args.robot, showcase_entries)
    save_playable_bundle_atomic(live_npz, args.robot, showcase_entries)
    cpu_eval.close()

    render_plot(
        save_dir / "summary_plot.png",
        f"{args.exp_name}: {args.robot} ({G} geoms, ({args.cube_scale:.2f}L)^3, Continuous Adaptive->Naive Goals from Hang Starts)",
        metrics_hist, gnames, test_hang_by_geom, fin_n0_unseen, fin_n0_raw,
    )

    summary = {
        "exp_name": args.exp_name,
        "robot": args.robot,
        "num_geoms_G": G,
        "L_span_m": round(L, 4),
        "cube_scale": args.cube_scale,
        "n_hang_start_postures": M_h,
        "final_r_goal": "NAIVE_FULL" if r_goal >= max_ws_diag else round(r_goal / L, 3),
        "unseen_test_hang_feasibility": {
            "n_tasks_total": len(test_tasks),
            "n_tasks_feasible": len(unseen_feasible_tasks),
            "feasibility_rate": round(len(unseen_feasible_tasks) / max(len(test_tasks), 1), 4),
            "by_geom": test_hang_by_geom,
        },
        "final_rl_fp64_cpu": {
            "hang_hold_survival_3s": fin_hsurv["survival_rate"],
            "hang_survived_count": f"{fin_hsurv['n_survived']}/{fin_hsurv['n_total']}",
            "stand_to_unseen_feasible_hold_rate": fin_stand_unseen["hold_rate"],
            "stand_to_unseen_feasible_count": f"{fin_stand_unseen['n_solved']}/{fin_stand_unseen['n_total']}",
            "stand_to_unseen_feasible_med_err_cm": fin_stand_unseen["median_min_err_cm"],
            "node0_to_unseen_feasible_hold_rate": fin_n0_unseen["hold_rate"],
            "node0_to_unseen_feasible_count": f"{fin_n0_unseen['n_solved']}/{fin_n0_unseen['n_total']}",
            "node0_to_unseen_feasible_med_err_cm": fin_n0_unseen["median_min_err_cm"],
            "node0_to_unseen_feasible_by_geom": fin_n0_unseen["by_geom"],
            "node0_to_unseen_raw_cube_hold_rate": fin_n0_raw["hold_rate"],
            "node0_to_unseen_raw_cube_count": f"{fin_n0_raw['n_solved']}/{fin_n0_raw['n_total']}",
            "node0_to_unseen_raw_by_geom": fin_n0_raw["by_geom"],
            "pairwise_hang_to_hang_hold_rate": pw_rate,
            "pairwise_hang_to_hang_count": f"{pw_solved}/{n_pw}",
            "continuous_4x10hop_solve_rate": round(tot_ch_sol / max(tot_ch_all, 1), 4),
            "continuous_4x10hop_count": f"{tot_ch_sol}/{tot_ch_all}",
            "continuous_chain_mean_body_z_m": mean_ch_bz,
        },
        "total_ppo_steps": total_steps,
        "wall_sec": round(time.perf_counter() - t_global, 2),
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log(
        f"=== {args.exp_name} COMPLETE in {summary['wall_sec']}s ===\n"
        f"  Hang/Stand Survival (3.0s, F=0)           : {fin_hsurv['n_survived']}/{fin_hsurv['n_total']} ({fin_hsurv['survival_rate']*100:.1f}%)\n"
        f"  Stand -> Unseen Feasible (fp64 CPU, F=0)  : {fin_stand_unseen['n_solved']}/{fin_stand_unseen['n_total']} ({fin_stand_unseen['hold_rate']*100:.1f}%, medErr={fin_stand_unseen['median_min_err_cm']:.2f}cm)\n"
        f"  Node0 -> Unseen Feasible (fp64 CPU, F=0)  : {fin_n0_unseen['n_solved']}/{fin_n0_unseen['n_total']} ({fin_n0_unseen['hold_rate']*100:.1f}%, medErr={fin_n0_unseen['median_min_err_cm']:.2f}cm)\n"
        f"  Node0 -> Unseen Raw Cube vs Hang Ceiling  : RL={fin_n0_raw['hold_rate']*100:.1f}% vs Hang={summary['unseen_test_hang_feasibility']['feasibility_rate']*100:.1f}%\n"
        f"  Pairwise Hang_i -> Hang_j (fp64 CPU, F=0) : {pw_solved}/{n_pw} ({pw_rate*100:.1f}%)\n"
        f"  0-TP 4x10-Hop Multi-Geom Chains (CPU)     : {tot_ch_sol}/{tot_ch_all} ({100.0*tot_ch_sol/max(tot_ch_all,1):.1f}%, mean bodyZ={mean_ch_bz:.2f}m)"
    )


if __name__ == "__main__":
    main()
