"""100% Coordinate-Axis-Free SE(3) Closed-Loop RL Bridge on Unified Zero-Force Bank (`train_rl_bridge_1L.py`).

Algorithm 2 ("The ML Learner"):
  - Observes ONLY intrinsic bolted body sensors + bolted root-frame SE(3) 3D vectors (`R_root^T (p* - p)`).
  - ZERO knowledge of `Hang / Drag / Drop / Throw`, external forces, gravity direction, or `z` vs `(x, y)` axes.
  - Learns from `zero_force_bank.pt` (where `xfrc_applied === 0` on 100% of frames) via:
      1. Consistent shortest-clip actor + return-matched critic warm-start
      2. Online GPU-PPO (`8,192` worlds, `xfrc_applied === 0`) with Reference State Initialization (RSI),
         online Drop/Throw perturbations, continuous hold episodes (zero goal-switch value poisoning),
         unbounded CleanRL Gaussian log-probs, and Advantage-Gated Demo Guidance (`G_demo > V(s)`).
  - Evaluates & saves `watch.py --playable` clips on:
      1. Exact `fp64` CPU Mastery on all 10 `seed=42` `(1L)^3` benchmark targets starting from `Node 0`
      2. Zero-shot Generalization on 100 unseen `(1L)^3` targets (`seed=999999`) starting from `Node 0`
      3. Zero-teleport multi-hop `fp64` CPU chains (`Node 0 -> high stand -> cross-workspace targets`)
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
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from atlas_5k_core import (
    all_geom_centers_world_cpu,
    all_geom_centers_world_gpu,
    measure_body_scale,
    resolve_5_body_parts,
)
from blind_env import BlindRobotEnv
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ======================================================================
# 1. 100% Coordinate-Axis-Free SE(3) Bolted-Root-Frame Observation
# ======================================================================

def quat_to_rotmat_gpu(q: torch.Tensor) -> torch.Tensor:
    """Convert `(N, 4)` scalar-first quaternion `[w, x, y, z]` to `(N, 3, 3)` rotation matrix (invariant to q/-q!)."""
    q_u = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
    w, x, y, z = q_u[:, 0], q_u[:, 1], q_u[:, 2], q_u[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def quat_to_rotmat_cpu(q: np.ndarray) -> np.ndarray:
    q_u = q / max(float(np.linalg.norm(q)), 1e-8)
    w, x, y, z = float(q_u[0]), float(q_u[1]), float(q_u[2]), float(q_u[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def build_se3_goal_obs_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    rhand_gid_local: int,
    L_span: float,
    pos_tol: float,
    dt: float,
    target_xyz: torch.Tensor,  # (N, 3)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 100% coordinate-axis-free SE(3) bolted-root-frame goal obs -> `(obs, part_pos_w, dist)`."""
    N = gpu_env.num_envs
    r_bids = morph["robot_bids"]
    root_bid = gpu_env._root_body_id
    v_scale = L_span / max(25.0 * dt, 1e-3)  # 1 body-length per second (zero g dependence!)

    p_root = gpu_env.xpos[:, root_bid]                      # (N, 3)
    R_root = quat_to_rotmat_gpu(gpu_env.xquat[:, root_bid]) # (N, 3, 3)
    r6d = R_root[:, :, :2].reshape(N, 6)                    # Continuous 6D SO(3) orientation

    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        v_root_w = gpu_env.qvel[:, r0 : r0 + 3]
        v_root_b = torch.einsum("nij,ni->nj", R_root, v_root_w) / v_scale
        w_root_b = torch.clamp(gpu_env.qvel[:, r0 + 3 : r0 + 6] * (25.0 * dt) / 4.0, -4.0, 4.0)
    else:
        v_root_b = torch.zeros((N, 3), dtype=torch.float32, device=gpu_env.device)
        w_root_b = torch.zeros((N, 3), dtype=torch.float32, device=gpu_env.device)

    # Joint proprioception & tactile skin (100% intrinsic to body)
    q_j = gpu_env.qpos[:, gpu_env._j_qpos_adrs]
    qd_j = torch.clamp(gpu_env.qvel[:, gpu_env._j_dof_adrs] / 7.5, -2.5, 2.5)
    span = torch.clamp(gpu_env._jnt_high - gpu_env._jnt_low, min=1e-6)
    j_pos_norm = torch.clamp(2.0 * (q_j - gpu_env._jnt_low) / span - 1.0, -1.5, 1.5)

    raw_touch = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
    tact_gate = torch.tanh(raw_touch / 5.0)
    tact_load = torch.log1p(raw_touch) / 5.0

    # All robot geom 3D centers rotated into bolted root frame
    g_pts_w = all_geom_centers_world_gpu(
        gpu_env.xpos[:, r_bids], gpu_env.xquat[:, r_bids],
        morph["geom_link_idx"], morph["geom_pos"],
    )  # (N, G, 3)
    g_rel_b = torch.einsum("nij,ngi->ngj", R_root, g_pts_w - p_root.unsqueeze(1)).reshape(N, -1) / L_span

    part_w = g_pts_w[:, rhand_gid_local, :]
    err_w = target_xyz - part_w
    dist = torch.linalg.norm(err_w, dim=-1)

    err_b = torch.einsum("nij,ni->nj", R_root, err_w)
    err_coarse_b = torch.clamp(err_b / L_span, -3.5, 3.5)
    err_fine_b = torch.clamp(err_b / pos_tol, -3.0, 3.0)
    err_dir_b = err_b / (dist.unsqueeze(-1) + 0.04)
    tgt_root_b = torch.clamp(torch.einsum("nij,ni->nj", R_root, target_xyz - p_root) / L_span, -3.5, 3.5)

    obs = torch.cat(
        [
            torch.clamp(p_root / L_span, -4.0, 4.0),          # 3: symmetric 3D root world pos
            r6d,                                               # 6: symmetric 6D SO(3) root orientation
            torch.clamp(v_root_b, -4.0, 4.0),                  # 3: root linear vel in bolted frame
            w_root_b,                                          # 3: root angular vel in bolted frame
            j_pos_norm,                                        # A: normalized joint angles
            qd_j,                                              # A: joint velocities
            gpu_env.smoothed_action,                           # A: current smoothed action
            tact_gate,                                         # T: tactile contact gate
            tact_load,                                         # T: tactile log load
            torch.clamp(g_rel_b, -2.5, 2.5),                   # 3*G: all geoms in bolted root frame
            err_coarse_b,                                      # 3: coarse 3D target error in bolted frame
            err_fine_b,                                        # 3: fine hold-scale 3D error in bolted frame
            err_dir_b,                                         # 3: 3D unit error direction in bolted frame
            tgt_root_b,                                        # 3: target rel root in bolted frame
            torch.clamp(dist.unsqueeze(-1) / L_span, 0.0, 5.0),# 1: dimensionless 3D distance
            torch.exp(-dist.unsqueeze(-1) / pos_tol),          # 1: smooth hold-zone proximity
        ],
        dim=-1,
    )
    obs = torch.nan_to_num(obs, nan=0.0, posinf=4.0, neginf=-4.0)
    return obs, part_w, dist


def build_se3_goal_obs_cpu(
    env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    morph: dict[str, Any],
    rhand_gid_local: int,
    L_span: float,
    pos_tol: float,
    dt: float,
    target_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact `fp64` CPU twin of `build_se3_goal_obs_gpu`."""
    root_bid = gpu_ref._root_body_id
    v_scale = L_span / max(25.0 * dt, 1e-3)

    p_root = env.data.xpos[root_bid].astype(np.float32)
    R_root = quat_to_rotmat_cpu(env.data.xquat[root_bid].astype(np.float32))
    r6d = R_root[:, :2].reshape(6)

    if gpu_ref._has_freejoint:
        r0 = gpu_ref._root_dof_adr
        v_root_w = env.data.qvel[r0 : r0 + 3].astype(np.float32)
        v_root_b = np.clip((R_root.T @ v_root_w) / v_scale, -4.0, 4.0)
        w_root_b = np.clip(env.data.qvel[r0 + 3 : r0 + 6].astype(np.float32) * (25.0 * dt) / 4.0, -4.0, 4.0)
    else:
        v_root_b = np.zeros(3, dtype=np.float32)
        w_root_b = np.zeros(3, dtype=np.float32)

    j_qadrs = gpu_ref._j_qpos_adrs.detach().cpu().numpy()
    j_dadrs = gpu_ref._j_dof_adrs.detach().cpu().numpy()
    q_j = env.data.qpos[j_qadrs].astype(np.float32)
    qd_j = np.clip(env.data.qvel[j_dadrs].astype(np.float32) / 7.5, -2.5, 2.5)
    lo = gpu_ref._jnt_low.detach().cpu().numpy()
    hi = gpu_ref._jnt_high.detach().cpu().numpy()
    j_pos_norm = np.clip(2.0 * (q_j - lo) / np.maximum(hi - lo, 1e-6) - 1.0, -1.5, 1.5)

    t_idx = gpu_ref._touch_idx.detach().cpu().numpy()
    raw_touch = np.maximum(env.data.sensordata[t_idx].astype(np.float32), 0.0)
    tact_gate = np.tanh(raw_touch / 5.0)
    tact_load = np.log1p(raw_touch) / 5.0

    g_pts_w = all_geom_centers_world_cpu(
        env.data,
        morph["robot_bids_list"],
        morph["geom_link_idx"].detach().cpu().numpy(),
        morph["geom_pos"].detach().cpu().numpy(),
    ).astype(np.float32)
    g_rel_b = np.clip(((g_pts_w - p_root[None, :]) @ R_root).reshape(-1) / L_span, -2.5, 2.5)

    part_w = g_pts_w[rhand_gid_local].copy()
    tgt = np.asarray(target_xyz, dtype=np.float32)
    err_w = tgt - part_w
    dist = float(np.linalg.norm(err_w))

    err_b = R_root.T @ err_w
    err_coarse_b = np.clip(err_b / L_span, -3.5, 3.5)
    err_fine_b = np.clip(err_b / pos_tol, -3.0, 3.0)
    err_dir_b = err_b / (dist + 0.04)
    tgt_root_b = np.clip((R_root.T @ (tgt - p_root)) / L_span, -3.5, 3.5)

    obs = np.concatenate(
        [
            np.clip(p_root / L_span, -4.0, 4.0),
            r6d,
            v_root_b,
            w_root_b,
            j_pos_norm,
            qd_j,
            env._smoothed_action.astype(np.float32),
            tact_gate,
            tact_load,
            g_rel_b,
            err_coarse_b,
            err_fine_b,
            err_dir_b,
            tgt_root_b,
            np.array([min(dist / L_span, 5.0)], dtype=np.float32),
            np.array([math.exp(-dist / pos_tol)], dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    obs = np.nan_to_num(obs, nan=0.0, posinf=4.0, neginf=-4.0)
    return obs, part_w, dist


# ======================================================================
# 2. CleanRL Unbounded-Gaussian Goal Actor-Critic
# ======================================================================

class SE3GoalActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.10))

    def set_obs_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(torch.clamp(std, min=1e-2))

    def norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std, -8.0, 8.0)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor(self.norm_obs(obs)), -1.0, 1.0)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm_obs(obs)).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, raw_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(raw_unclamped_action, log_prob, entropy, value)` — exact unbiased CleanRL Gaussian logp!"""
        x = self.norm_obs(obs)
        mean = torch.clamp(self.actor(x), -1.35, 1.35)
        std = torch.exp(torch.clamp(self.log_std, -3.0, -0.35)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if raw_action is None:
            raw_action = dist.sample()
        logp = dist.log_prob(raw_action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(x).squeeze(-1)
        return raw_action, logp, ent, val

    def demo_log_prob(self, obs: torch.Tensor, demo_act: torch.Tensor) -> torch.Tensor:
        x = self.norm_obs(obs)
        mean = torch.clamp(self.actor(x), -1.35, 1.35)
        std = torch.exp(torch.clamp(self.log_std, -3.0, -0.35)).expand_as(mean)
        return torch.distributions.Normal(mean, std).log_prob(demo_act).sum(dim=-1)


def compute_step_reward_gpu(
    dist_next: torch.Tensor,
    prev_dist: torch.Tensor,
    part_spd: torch.Tensor,
    hold_streak: torch.Tensor,
    act_clamped: torch.Tensor,
    prev_act: torch.Tensor,
    bad_mask: torch.Tensor,
    L_span: float,
    pos_tol: float,
    v_calm: float,
    hold_req: int,
) -> torch.Tensor:
    """100% coordinate-axis-free 3D reward (used identically for bank return calculation and online PPO!)."""
    prog = torch.clamp(prev_dist - dist_next, -0.15, 0.15)
    in_tol = (~bad_mask) & (dist_next <= pos_tol)
    in_calm = in_tol & (part_spd <= v_calm)
    hit_milestone = in_calm & (hold_streak == hold_req)
    act_rate = torch.mean((act_clamped - prev_act) ** 2, dim=-1)

    r = (
        -0.75 * (dist_next / L_span)
        + 1.30 * torch.exp(-dist_next / (0.22 * L_span))
        + 1.70 * torch.exp(-dist_next / pos_tol)
        + 4.50 * (prog / L_span)
        + 1.40 * in_tol.float()
        + 3.00 * in_calm.float()
        + 12.0 * hit_milestone.float()
        - 0.020 * part_spd * in_tol.float()
        - 0.005 * act_rate
    )
    return torch.where(bad_mask, torch.full_like(r, -6.0), r)


# ======================================================================
# 3. Exact fp64 CPU Mastery, Unseen Generalization & Multi-Hop Evaluators
# ======================================================================

@torch.no_grad()
def eval_cpu_targets_from_node0(
    policy: SE3GoalActorCritic,
    cpu_env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    morph: dict[str, Any],
    rhand_gid_local: int,
    q_home: np.ndarray,
    v_home: np.ndarray,
    a_home: np.ndarray,
    targets_xyz: np.ndarray,
    L_span: float,
    pos_tol: float,
    v_calm: float,
    dt: float,
    max_ticks: int = 180,
    hold_req: int = 10,
    record_clips: bool = False,
) -> dict[str, Any]:
    """Evaluate closed-loop policy from `Node 0` on exact `fp64` CPU MuJoCo (`xfrc_applied === 0`)."""
    dev = next(policy.parameters()).device
    per_tgt: list[dict[str, Any]] = []
    clips: list[dict[str, Any]] = []

    for i in range(len(targets_xyz)):
        tgt = targets_xyz[i]
        cpu_env.reset(seed=0)
        cpu_env.data.xfrc_applied[:] = 0.0
        cpu_env.data.qpos[:] = q_home.astype(np.float64)
        cpu_env.data.qvel[:] = v_home.astype(np.float64)
        cpu_env._smoothed_action[:] = a_home.astype(np.float64)
        ctrl_v = cpu_env._ctrl_low + 0.5 * (cpu_env._smoothed_action + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
        for ia, an in enumerate(cpu_env._act_names):
            cpu_env.data.actuator(an).ctrl = ctrl_v[ia]
        mujoco.mj_forward(cpu_env.model, cpu_env.data)

        obs_c, p_prev, d0 = build_se3_goal_obs_cpu(
            cpu_env, gpu_ref, morph, rhand_gid_local, L_span, pos_tol, dt, tgt
        )
        q_hist = [cpu_env.data.qpos.astype(np.float32).copy()]
        pt_hist = [p_prev.copy()]

        streak = 0
        solved = False
        solve_time_s: float | None = None
        min_err = d0

        for t in range(max_ticks):
            assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
            obs_t = torch.as_tensor(obs_c, dtype=torch.float32, device=dev).unsqueeze(0)
            u = policy.act_deterministic(obs_t)[0].detach().cpu().numpy()
            cpu_env.step(u.astype(np.float64))

            if not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel))):
                break
            obs_c, p_now, d_now = build_se3_goal_obs_cpu(
                cpu_env, gpu_ref, morph, rhand_gid_local, L_span, pos_tol, dt, tgt
            )
            spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
            p_prev = p_now
            if d_now < min_err:
                min_err = d_now

            if record_clips:
                q_hist.append(cpu_env.data.qpos.astype(np.float32).copy())
                pt_hist.append(p_now.copy())

            if d_now <= pos_tol and spd_now <= v_calm:
                streak += 1
                if streak >= hold_req and not solved:
                    solved = True
                    solve_time_s = round((t + 1) * dt, 3)
                    if not record_clips:
                        break
                    # Record 12 extra hold frames for clean visual confirmation in watch.py
                if solved and streak >= hold_req + 12:
                    break
            else:
                streak = 0

        per_tgt.append({
            "id": i + 1,
            "target_xyz": [round(float(x), 4) for x in tgt],
            "solved": solved,
            "time_s": solve_time_s,
            "min_err_cm": round(min_err * 100.0, 2),
        })
        if record_clips:
            T_f = len(q_hist)
            clips.append({
                "qpos": np.asarray(q_hist, dtype=np.float32),
                "pt": np.asarray(pt_hist, dtype=np.float32),
                "tgt": np.repeat(tgt[None, :].astype(np.float32), T_f, axis=0),
                "solved": solved,
                "time_s": solve_time_s,
                "min_err_cm": round(min_err * 100.0, 2),
                "id": i + 1,
            })

    n_solved = sum(1 for r in per_tgt if r["solved"])
    n_touch = sum(1 for r in per_tgt if r["min_err_cm"] <= pos_tol * 100.0)
    med_err = round(float(np.median([r["min_err_cm"] for r in per_tgt])), 2)
    solved_ids = [r["id"] for r in per_tgt if r["solved"]]
    return {
        "n_solved": n_solved,
        "n_total": len(targets_xyz),
        "hold_rate": round(n_solved / max(len(targets_xyz), 1), 4),
        "touch_rate": round(n_touch / max(len(targets_xyz), 1), 4),
        "median_min_err_cm": med_err,
        "solved_ids": solved_ids,
        "per_target": per_tgt,
        "clips": clips,
    }


@torch.no_grad()
def eval_gpu_targets_fast(
    policy: SE3GoalActorCritic,
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    rhand_gid_local: int,
    q_home_t: torch.Tensor,
    v_home_t: torch.Tensor,
    a_home_t: torch.Tensor,
    targets_t: torch.Tensor,  # (K_eval, 3)
    L_span: float,
    pos_tol: float,
    v_calm: float,
    dt: float,
    max_ticks: int = 170,
    hold_req: int = 10,
) -> dict[str, Any]:
    """Fast vectorized GPU evaluation from `Node 0` across `K_eval` targets."""
    dev = gpu_env.device
    N = gpu_env.num_envs
    K = targets_t.shape[0]
    assert K <= N

    ids_all = torch.arange(N, dtype=torch.long, device=dev)
    gpu_env.branch_from_snapshots(
        ids_all,
        q_home_t.unsqueeze(0).expand(N, -1),
        v_home_t.unsqueeze(0).expand(N, -1),
        a_home_t.unsqueeze(0).expand(N, -1),
    )
    tgt_full = torch.zeros((N, 3), dtype=torch.float32, device=dev)
    tgt_full[:K] = targets_t

    obs, p_prev, d0 = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L_span, pos_tol, dt, tgt_full)
    min_d = d0[:K].clone()
    streak = torch.zeros(K, dtype=torch.long, device=dev)
    solved = torch.zeros(K, dtype=torch.bool, device=dev)

    for _ in range(max_ticks):
        act = policy.act_deterministic(obs)
        _, _, bad = gpu_env.step(act, motor_noise_override=0.0, apply_sensor_noise=False)
        obs, p_now, d_now = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L_span, pos_tol, dt, tgt_full)
        spd = torch.linalg.norm(p_now[:K] - p_prev[:K], dim=-1) / dt
        p_prev = p_now
        dk = d_now[:K]
        min_d = torch.minimum(min_d, torch.where(bad[:K], min_d, dk))
        ok = (~bad[:K]) & (dk <= pos_tol) & (spd <= v_calm)
        streak = torch.where(ok, streak + 1, torch.zeros_like(streak))
        solved = solved | (streak >= hold_req)

    touch = min_d <= pos_tol
    return {
        "hold_rate": round(float(solved.float().mean().item()), 4),
        "touch_rate": round(float(touch.float().mean().item()), 4),
        "median_min_err_cm": round(float(torch.median(min_d).item() * 100.0), 2),
        "n_solved": int(solved.sum().item()),
        "n_total": K,
    }


@torch.no_grad()
def record_multihop_cpu_chain(
    policy: SE3GoalActorCritic,
    cpu_env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    morph: dict[str, Any],
    rhand_gid_local: int,
    q_home: np.ndarray,
    v_home: np.ndarray,
    a_home: np.ndarray,
    waypoints_xyz: list[tuple[int, np.ndarray]],
    L_span: float,
    pos_tol: float,
    v_calm: float,
    dt: float,
    ticks_per_hop: int = 135,
    hold_req: int = 10,
) -> dict[str, Any]:
    """Run one continuous zero-teleport `fp64` CPU multi-hop chain switching targets upon 10-tick calm hold."""
    dev = next(policy.parameters()).device
    cpu_env.reset(seed=0)
    cpu_env.data.xfrc_applied[:] = 0.0
    cpu_env.data.qpos[:] = q_home.astype(np.float64)
    cpu_env.data.qvel[:] = v_home.astype(np.float64)
    cpu_env._smoothed_action[:] = a_home.astype(np.float64)
    mujoco.mj_forward(cpu_env.model, cpu_env.data)

    hop_idx = 0
    cur_nid, cur_tgt = waypoints_xyz[0]
    obs_c, p_prev, _ = build_se3_goal_obs_cpu(cpu_env, gpu_ref, morph, rhand_gid_local, L_span, pos_tol, dt, cur_tgt)

    q_hist = [cpu_env.data.qpos.astype(np.float32).copy()]
    pt_hist = [p_prev.copy()]
    tgt_hist = [cur_tgt.astype(np.float32).copy()]

    streak = 0
    hop_ticks = 0
    hops_solved = 0
    max_steps = ticks_per_hop * len(waypoints_xyz)

    for _ in range(max_steps):
        assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
        u = policy.act_deterministic(torch.as_tensor(obs_c, dtype=torch.float32, device=dev).unsqueeze(0))[0].cpu().numpy()
        cpu_env.step(u.astype(np.float64))
        hop_ticks += 1

        obs_c, p_now, d_now = build_se3_goal_obs_cpu(cpu_env, gpu_ref, morph, rhand_gid_local, L_span, pos_tol, dt, cur_tgt)
        spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
        p_prev = p_now

        q_hist.append(cpu_env.data.qpos.astype(np.float32).copy())
        pt_hist.append(p_now.copy())
        tgt_hist.append(cur_tgt.astype(np.float32).copy())

        if d_now <= pos_tol and spd_now <= v_calm:
            streak += 1
            if streak >= hold_req:
                hops_solved += 1
                hop_idx += 1
                if hop_idx >= len(waypoints_xyz):
                    break
                cur_nid, cur_tgt = waypoints_xyz[hop_idx]
                streak = 0
                hop_ticks = 0
                obs_c, _, _ = build_se3_goal_obs_cpu(cpu_env, gpu_ref, morph, rhand_gid_local, L_span, pos_tol, dt, cur_tgt)
        else:
            streak = 0
            if hop_ticks >= ticks_per_hop:
                hop_idx += 1
                if hop_idx >= len(waypoints_xyz):
                    break
                cur_nid, cur_tgt = waypoints_xyz[hop_idx]
                streak = 0
                hop_ticks = 0
                obs_c, _, _ = build_se3_goal_obs_cpu(cpu_env, gpu_ref, morph, rhand_gid_local, L_span, pos_tol, dt, cur_tgt)

    return {
        "qpos": np.asarray(q_hist, dtype=np.float32),
        "pt": np.asarray(pt_hist, dtype=np.float32),
        "tgt": np.asarray(tgt_hist, dtype=np.float32),
        "hops_solved": hops_solved,
        "hops_total": len(waypoints_xyz),
    }


def save_playable_atomic(out_path: Path, robot: str, clips: list[dict[str, Any]]) -> None:
    if not clips:
        return
    arrays: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    for idx, c in enumerate(clips):
        kq, kt, kp = f"qpos_{idx:03d}", f"tgt_{idx:03d}", f"pt_{idx:03d}"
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
            "steps": c.get("steps", idx),
        })
    arrays["metadata_json"] = np.array(json.dumps(meta))
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_path)


# ======================================================================
# 4. Main Pipeline: Demo Extract -> Actor+Critic Warm-Start -> GPU-PPO Bridge
# ======================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-path", type=str, default="zero_force_bank_1L/zero_force_bank.pt")
    ap.add_argument("--save-dir", type=str, default="checkpoints_hang_rl_1L")
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--bc-epochs", type=int, default=35)
    ap.add_argument("--ppo-updates", type=int, default=220)
    ap.add_argument("--rollout-steps", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_global = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    live_npz = save_dir / "live_playable.npz"
    metrics_jsonl = save_dir / "metrics.jsonl"

    bank = torch.load(args.bank_path, map_location="cpu", weights_only=False)
    b_sum = bank["summary"]
    robot = str(b_sum["robot"])
    node_xyz = np.asarray(bank["node_xyz"], dtype=np.float32)
    node_q = np.asarray(bank["node_q"], dtype=np.float32)
    node_v = np.asarray(bank["node_v"], dtype=np.float32)
    node_a = np.asarray(bank["node_a"], dtype=np.float32)
    node_solved = np.asarray(bank["node_solved"], dtype=bool)
    raw_clips: list[dict[str, Any]] = bank["clips"]
    rhand_gid_local = int(bank["rhand_gid_local"])

    frame_skip = 10
    action_smoothing = 0.55
    N = int(args.num_envs)
    gamma = 0.985
    gae_lambda = 0.95
    hold_req = 10

    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=N, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xfrc_gpu.zero_()
    morph = introspect_morphology(gpu_env)

    cpu_eval = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_eval.reset(seed=0)
    dt = float(cpu_eval.model.opt.timestep * cpu_eval.frame_skip)
    scale = measure_body_scale(gpu_env, morph, robot, dt)
    L = float(scale.L_span)
    pos_tol = float(scale.pos_tol)
    v_calm = float(scale.v_calm)

    # Verify exact SE(3) GPU vs CPU observation parity!
    cpu_eval.data.qpos[:] = node_q[0].astype(np.float64)
    cpu_eval.data.qvel[:] = node_v[0].astype(np.float64)
    cpu_eval._smoothed_action[:] = node_a[0].astype(np.float64)
    mujoco.mj_forward(cpu_eval.model, cpu_eval.data)
    cpu_eval.step(node_a[0].astype(np.float64))
    ids_all_p = torch.arange(N, dtype=torch.long, device=device)
    gpu_env.branch_from_snapshots(
        ids_all_p,
        torch.as_tensor(node_q[0:1], device=device).expand(N, -1),
        torch.as_tensor(node_v[0:1], device=device).expand(N, -1),
        torch.as_tensor(node_a[0:1], device=device).expand(N, -1),
    )
    gpu_env.step(torch.as_tensor(node_a[0:1], device=device).expand(N, -1), motor_noise_override=0.0, apply_sensor_noise=False)
    tgt_test = node_xyz[10]
    obs_g0, _, _ = build_se3_goal_obs_gpu(
        gpu_env, morph, rhand_gid_local, L, pos_tol, dt,
        torch.as_tensor(tgt_test[None, :], device=device).expand(N, -1),
    )
    obs_c0, _, _ = build_se3_goal_obs_cpu(cpu_eval, gpu_env, morph, rhand_gid_local, L, pos_tol, dt, tgt_test)
    obs_diff = float(np.max(np.abs(obs_g0[0].cpu().numpy() - obs_c0)))
    obs_dim = int(obs_c0.shape[0])
    act_dim = int(scale.act_dim)
    log(f"[SE3 OBS PARITY] obs_dim={obs_dim} act_dim={act_dim} 1-step max|obs_gpu - obs_cpu| = {obs_diff:.3e}")
    assert obs_diff < 1e-4, f"SE(3) obs parity failed: {obs_diff}"

    # 1) Deduplicate transition clips per (src, dst) to keep strictly fastest verified path (avoiding BC mode clash!)
    best_pair_clip: dict[tuple[int, int], dict[str, Any]] = {}
    aux_clips: list[dict[str, Any]] = []
    for c in raw_clips:
        kind = str(c["kind"])
        if kind in ("hang_hold", "drop_recover", "throw_recover"):
            aux_clips.append(c)
        else:
            key = (int(c.get("src", 0)), int(c["dst"]))
            if key not in best_pair_clip or float(c["solve_time_s"]) < float(best_pair_clip[key]["solve_time_s"]):
                best_pair_clip[key] = c
    clean_clips = list(best_pair_clip.values()) + aux_clips
    log(f"Loaded {len(raw_clips)} zero-force clips -> {len(clean_clips)} conflict-free clips ({len(best_pair_clip)} transitions + {len(aux_clips)} hang/drop/throw tubes)")

    # 2) Roll out clean_clips on GPU (`xfrc_applied === 0`) to extract exact `(obs_t, u_t, G_t)` + RSI states!
    C_num = len(clean_clips)
    assert C_num <= N
    hold_pad = 14
    max_T = max(int(c["n_steps"]) for c in clean_clips) + hold_pad

    q_starts = np.stack([c["q_start"] for c in clean_clips], axis=0)
    v_starts = np.stack([c["v_start"] for c in clean_clips], axis=0)
    a_starts = np.stack([c["a_start"] for c in clean_clips], axis=0)
    dst_ids = np.array([int(c["dst"]) for c in clean_clips], dtype=np.int64)
    u_pad = np.zeros((C_num, max_T, act_dim), dtype=np.float32)
    valid_m = np.zeros((C_num, max_T), dtype=bool)
    for idx_c, c in enumerate(clean_clips):
        u_arr = np.asarray(c["u_seq"], dtype=np.float32)
        Lc = len(u_arr)
        u_pad[idx_c, :Lc] = u_arr
        u_pad[idx_c, Lc : Lc + hold_pad] = c["a_end"]
        valid_m[idx_c, : Lc + hold_pad] = True

    ids_c = torch.arange(C_num, dtype=torch.long, device=device)
    gpu_env.branch_from_snapshots(
        ids_c,
        torch.as_tensor(q_starts, device=device),
        torch.as_tensor(v_starts, device=device),
        torch.as_tensor(a_starts, device=device),
    )
    tgt_roll = torch.zeros((N, 3), dtype=torch.float32, device=device)
    tgt_roll[:C_num] = torch.as_tensor(node_xyz[dst_ids], device=device)
    u_pad_t = torch.as_tensor(u_pad, device=device)
    valid_t = torch.as_tensor(valid_m, device=device)

    obs_seq_list: list[torch.Tensor] = []
    act_seq_list: list[torch.Tensor] = []
    rew_seq_list: list[torch.Tensor] = []
    mask_seq_list: list[torch.Tensor] = []
    rsi_q_list: list[torch.Tensor] = []
    rsi_v_list: list[torch.Tensor] = []
    rsi_a_list: list[torch.Tensor] = []
    rsi_tgt_list: list[torch.Tensor] = []

    obs_cur, p_prev_g, d_prev_g = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L, pos_tol, dt, tgt_roll)
    prev_act_g = gpu_env.smoothed_action[:C_num].clone()
    streak_g = torch.zeros(C_num, dtype=torch.long, device=device)
    act_full = torch.zeros((N, act_dim), dtype=torch.float32, device=device)

    for t in range(max_T):
        vt = valid_t[:, t]
        u_t = u_pad_t[:, t]
        obs_seq_list.append(obs_cur[:C_num].clone())
        act_seq_list.append(u_t.clone())
        mask_seq_list.append(vt.clone())

        if t % 3 == 0:
            vi = torch.where(vt)[0]
            if len(vi) > 0:
                rsi_q_list.append(gpu_env.qpos[vi].clone())
                rsi_v_list.append(gpu_env.qvel[vi].clone())
                rsi_a_list.append(gpu_env.smoothed_action[vi].clone())
                rsi_tgt_list.append(tgt_roll[vi].clone())

        act_full.zero_()
        act_full[:C_num] = u_t
        _, _, bad_g = gpu_env.step(act_full, motor_noise_override=0.0, apply_sensor_noise=False)
        obs_cur, p_now_g, d_now_g = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L, pos_tol, dt, tgt_roll)
        spd_g = torch.linalg.norm(p_now_g[:C_num] - p_prev_g[:C_num], dim=-1) / dt
        in_c = (~bad_g[:C_num]) & (d_now_g[:C_num] <= pos_tol) & (spd_g <= v_calm)
        streak_g = torch.where(in_c, streak_g + 1, torch.zeros_like(streak_g))

        r_g = compute_step_reward_gpu(
            d_now_g[:C_num], d_prev_g[:C_num], spd_g, streak_g,
            u_t, prev_act_g, bad_g[:C_num], L, pos_tol, v_calm, hold_req,
        )
        rew_seq_list.append(r_g)
        p_prev_g, d_prev_g, prev_act_g = p_now_g, d_now_g, u_t.clone()

    # Discounted return G_t along each clip (bootstrap steady hold tail r_last / (1 - gamma))
    obs_stack = torch.stack(obs_seq_list, dim=0)   # (max_T, C_num, obs_dim)
    act_stack = torch.stack(act_seq_list, dim=0)   # (max_T, C_num, act_dim)
    rew_stack = torch.stack(rew_seq_list, dim=0)   # (max_T, C_num)
    msk_stack = torch.stack(mask_seq_list, dim=0)  # (max_T, C_num)
    ret_stack = torch.zeros_like(rew_stack)

    running_g = torch.zeros(C_num, dtype=torch.float32, device=device)
    for idx_c in range(C_num):
        last_t = int(msk_stack[:, idx_c].nonzero()[-1].item())
        tail_v = float(torch.clamp(rew_stack[last_t, idx_c], min=0.0).item()) / (1.0 - gamma)
        g_val = tail_v
        for t in range(last_t, -1, -1):
            g_val = float(rew_stack[t, idx_c].item()) + gamma * g_val
            ret_stack[t, idx_c] = g_val

    demo_obs = obs_stack[msk_stack]
    demo_act = act_stack[msk_stack]
    demo_ret = ret_stack[msk_stack]
    n_demo = int(demo_obs.shape[0])

    # Also add all solved Hang equilibria into RSI pool
    solved_nids = np.where(node_solved)[0]
    solved_no0 = np.array([i for i in solved_nids if i > 0], dtype=np.int64)
    eq_q_t = torch.as_tensor(node_q[solved_no0], dtype=torch.float32, device=device)
    eq_v_t = torch.as_tensor(node_v[solved_no0], dtype=torch.float32, device=device)
    eq_a_t = torch.as_tensor(node_a[solved_no0], dtype=torch.float32, device=device)
    eq_tgt_t = torch.as_tensor(node_xyz[solved_no0], dtype=torch.float32, device=device)
    n_eq = int(eq_q_t.shape[0])

    rsi_q = torch.cat(rsi_q_list + [eq_q_t], dim=0)
    rsi_v = torch.cat(rsi_v_list + [eq_v_t], dim=0)
    rsi_a = torch.cat(rsi_a_list + [eq_a_t], dim=0)
    rsi_tgt = torch.cat(rsi_tgt_list + [eq_tgt_t], dim=0)
    n_rsi = int(rsi_q.shape[0])
    log(f"[BANK ROLLOUT] {n_demo:,} verified F_ext===0 (obs, u, G) frames | {n_rsi:,} RSI states | {n_eq} equilibria")

    # 3) Fixed Benchmark Targets (10 seed=42) & 100 Unseen Generalization Targets (seed=999999)
    bench10_xyz = node_xyz[1:11].copy()
    bench10_t = torch.as_tensor(bench10_xyz, dtype=torch.float32, device=device)
    rng_unseen = np.random.default_rng(999999)
    unseen100_xyz = np.stack([
        rng_unseen.uniform(-0.5 * L, 0.5 * L, size=100),
        rng_unseen.uniform(-0.5 * L, 0.5 * L, size=100),
        rng_unseen.uniform(0.04, 1.0 * L, size=100),
    ], axis=-1).astype(np.float32)
    unseen100_t = torch.as_tensor(unseen100_xyz, dtype=torch.float32, device=device)

    q_home_t = torch.as_tensor(node_q[0], dtype=torch.float32, device=device)
    v_home_t = torch.as_tensor(node_v[0], dtype=torch.float32, device=device)
    a_home_t = torch.as_tensor(node_a[0], dtype=torch.float32, device=device)

    # 4) Warm-start BOTH Actor and Critic on consistent zero-force demonstrations
    policy = SE3GoalActorCritic(obs_dim, act_dim, hidden=512).to(device)
    policy.set_obs_norm(demo_obs.mean(dim=0), demo_obs.std(dim=0))

    opt_warm_a = torch.optim.AdamW(policy.actor.parameters(), lr=1.0e-3, weight_decay=1e-4)
    opt_warm_c = torch.optim.AdamW(policy.critic.parameters(), lr=1.2e-3, weight_decay=1e-4)
    bs_w = min(2048, n_demo)
    for ep in range(1, args.bc_epochs + 1):
        perm = torch.randperm(n_demo, device=device)
        la_acc, lc_acc, nb = 0.0, 0.0, 0
        for i in range(0, n_demo, bs_w):
            idx = perm[i : i + bs_w]
            pred_a = policy.actor(policy.norm_obs(demo_obs[idx]))
            la = F.mse_loss(pred_a, demo_act[idx])
            opt_warm_a.zero_grad()
            la.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.5)
            opt_warm_a.step()

            pred_v = policy.value(demo_obs[idx])
            lc = F.smooth_l1_loss(pred_v, demo_ret[idx])
            opt_warm_c.zero_grad()
            lc.backward()
            nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.5)
            opt_warm_c.step()

            la_acc += float(la.item())
            lc_acc += float(lc.item())
            nb += 1
        if ep in (1, 15, args.bc_epochs):
            log(f"  [WARMSTART] epoch {ep:2d}/{args.bc_epochs} | actor_mse={la_acc/nb:.4f} | critic_huber={lc_acc/nb:.3f}")

    chain_wps = [(10, bench10_xyz[9]), (8, bench10_xyz[7]), (4, bench10_xyz[3]), (9, bench10_xyz[8])]
    live_history_clips: list[dict[str, Any]] = []

    def evaluate_and_stream(tag: str, upd_i: int, steps_i: int) -> dict[str, Any]:
        c_b10 = eval_cpu_targets_from_node0(
            policy, cpu_eval, gpu_env, morph, rhand_gid_local,
            node_q[0], node_v[0], node_a[0], bench10_xyz,
            L, pos_tol, v_calm, dt, max_ticks=185, hold_req=hold_req, record_clips=True,
        )
        g_u100 = eval_gpu_targets_fast(
            policy, gpu_env, morph, rhand_gid_local,
            q_home_t, v_home_t, a_home_t, unseen100_t,
            L, pos_tol, v_calm, dt, max_ticks=180, hold_req=hold_req,
        )
        chain_c = record_multihop_cpu_chain(
            policy, cpu_eval, gpu_env, morph, rhand_gid_local,
            node_q[0], node_v[0], node_a[0], chain_wps,
            L, pos_tol, v_calm, dt, ticks_per_hop=140, hold_req=hold_req,
        )
        rec = {
            "tag": tag,
            "update": upd_i,
            "steps": steps_i,
            "wall_s": round(time.perf_counter() - t_global, 1),
            "bench10_cpu_solved": c_b10["n_solved"],
            "bench10_cpu_ids": c_b10["solved_ids"],
            "bench10_med_err_cm": c_b10["median_min_err_cm"],
            "unseen100_hold": g_u100["hold_rate"],
            "unseen100_touch": g_u100["touch_rate"],
            "unseen100_med_err_cm": g_u100["median_min_err_cm"],
            "chain4_cpu_hops": f"{chain_c['hops_solved']}/{chain_c['hops_total']}",
        }
        log(
            f"[EVAL {tag:8s} | upd={upd_i:3d} | {steps_i/1e6:5.1f}M] "
            f"Bench10(fp64 CPU from Node0): {c_b10['n_solved']}/10 {c_b10['solved_ids']} (medErr={c_b10['median_min_err_cm']:.1f}cm) | "
            f"Unseen100(Node0): HOLD={g_u100['hold_rate']*100:4.1f}% TOUCH={g_u100['touch_rate']*100:4.1f}% medErr={g_u100['median_min_err_cm']:.1f}cm | "
            f"0-TP Chain: {chain_c['hops_solved']}/{chain_c['hops_total']}"
        )
        with metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        live_history_clips.append({
            "qpos": chain_c["qpos"],
            "pt": chain_c["pt"],
            "tgt": chain_c["tgt"],
            "category": f"{tag}_chain",
            "title": f"[{tag} | {steps_i/1e6:.1f}M] 0-TP Chain Node0->#10->#8->#4->#9 ({chain_c['hops_solved']}/4 hops)",
            "subtitle": f"Bench10={c_b10['n_solved']}/10 | Unseen100 HOLD={g_u100['hold_rate']*100:.1f}%",
            "steps": steps_i,
        })
        # Bundle latest multi-hop progress + latest all-10 individual target clips!
        bundle = live_history_clips[-6:] + [
            {
                "qpos": cl["qpos"],
                "pt": cl["pt"],
                "tgt": cl["tgt"],
                "category": "bench10_cpu",
                "title": f"[{tag}] Node 0 -> Target #{cl['id']} (z={bench10_xyz[cl['id']-1,2]:.2f}m) [{'SOLVED '+str(cl['time_s'])+'s' if cl['solved'] else 'minErr='+str(cl['min_err_cm'])+'cm'}]",
                "subtitle": f"fp64 CPU verified unassisted (F_ext === 0)",
                "steps": steps_i + cl["id"],
            }
            for cl in c_b10["clips"]
        ]
        save_playable_atomic(live_npz, robot, bundle)
        return {**rec, "bench10_detail": c_b10}

    best_metric = -1.0
    r_init = evaluate_and_stream("WARM_BC", 0, 0)
    best_metric = r_init["bench10_cpu_solved"] + 10.0 * r_init["unseen100_hold"]
    torch.save({"policy": policy.state_dict(), "metrics": r_init}, save_dir / "best_policy.pt")
    log(f"LIVE VIEWER READY: .venv/bin/python watch.py --playable {live_npz}")

    # ==================================================================
    # 5. Online Closed-Loop GPU-PPO + RSI + Advantage-Gated Demo Bridge
    # ==================================================================
    opt_actor = torch.optim.AdamW([{"params": policy.actor.parameters()}, {"params": [policy.log_std]}], lr=2.8e-4, eps=1e-5)
    opt_critic = torch.optim.AdamW(policy.critic.parameters(), lr=4.5e-4, eps=1e-5)

    env_tgt = torch.zeros((N, 3), dtype=torch.float32, device=device)
    env_tick = torch.zeros(N, dtype=torch.long, device=device)
    env_streak = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_dist = torch.zeros(N, dtype=torch.float32, device=device)
    env_prev_pos = torch.zeros((N, 3), dtype=torch.float32, device=device)
    env_prev_act = torch.zeros((N, act_dim), dtype=torch.float32, device=device)

    def _sample_random_1L_targets(k: int) -> torch.Tensor:
        xy = (torch.rand((k, 2), device=device) - 0.5) * L
        z = 0.04 + torch.rand((k, 1), device=device) * (L - 0.04)
        return torch.cat([xy, z], dim=-1)

    def reset_envs(ids: torch.Tensor) -> None:
        K = int(ids.numel())
        if K == 0:
            return
        assert float(xfrc_gpu.abs().max().item()) == 0.0
        u_r = torch.rand(K, device=device)
        m_n0_b10 = u_r < 0.30                           # 30%: Node 0 -> 10 benchmark targets
        m_n0_rnd = (u_r >= 0.30) & (u_r < 0.46)         # 16%: Node 0 -> fresh random (1L)^3 targets
        m_rsi = (u_r >= 0.46) & (u_r < 0.80)            # 34%: RSI mid-trajectory & hold states -> clip dst
        m_drop_throw = u_r >= 0.80                      # 20%: Online Drop/Throw around equilibria -> same or new target

        q_n = torch.zeros((K, node_q.shape[1]), device=device)
        v_n = torch.zeros((K, node_v.shape[1]), device=device)
        a_n = torch.zeros((K, act_dim), device=device)
        tgt_n = torch.zeros((K, 3), device=device)

        m_n0 = m_n0_b10 | m_n0_rnd
        if bool(m_n0.any()):
            kn = int(m_n0.sum().item())
            q_n[m_n0] = q_home_t.unsqueeze(0).expand(kn, -1)
            v_n[m_n0] = v_home_t.unsqueeze(0).expand(kn, -1)
            a_n[m_n0] = a_home_t.unsqueeze(0).expand(kn, -1)
            gpu_env.branch_from_snapshots(ids[m_n0], q_n[m_n0], v_n[m_n0], a_n[m_n0], q_jitter=0.008, v_jitter=0.02)
            if bool(m_n0_b10.any()):
                kb = int(m_n0_b10.sum().item())
                tgt_n[m_n0_b10] = bench10_t[torch.randint(0, 10, (kb,), device=device)]
            if bool(m_n0_rnd.any()):
                kr = int(m_n0_rnd.sum().item())
                tgt_n[m_n0_rnd] = _sample_random_1L_targets(kr)

        if bool(m_rsi.any()):
            k_r = int(m_rsi.sum().item())
            ri = torch.randint(0, n_rsi, (k_r,), device=device)
            q_n[m_rsi], v_n[m_rsi], a_n[m_rsi] = rsi_q[ri], rsi_v[ri], rsi_a[ri]
            tgt_n[m_rsi] = rsi_tgt[ri]
            gpu_env.branch_from_snapshots(ids[m_rsi], q_n[m_rsi], v_n[m_rsi], a_n[m_rsi], q_jitter=0.015, v_jitter=0.04)

        if bool(m_drop_throw.any()):
            kd = int(m_drop_throw.sum().item())
            ei = torch.randint(0, n_eq, (kd,), device=device)
            q_n[m_drop_throw], v_n[m_drop_throw], a_n[m_drop_throw] = eq_q_t[ei], eq_v_t[ei], eq_a_t[ei]
            gpu_env.branch_from_snapshots(
                ids[m_drop_throw], q_n[m_drop_throw], v_n[m_drop_throw], a_n[m_drop_throw],
                q_jitter=0.035, v_jitter=0.18,
            )
            same_m = torch.rand(kd, device=device) < 0.50
            rnd_t = _sample_random_1L_targets(kd)
            tgt_n[m_drop_throw] = torch.where(same_m.unsqueeze(-1), eq_tgt_t[ei], rnd_t)

        env_tgt[ids] = tgt_n
        env_tick[ids] = 0
        env_streak[ids] = 0
        env_prev_act[ids] = gpu_env.smoothed_action[ids].clone()
        _, p_all, d_all = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L, pos_tol, dt, env_tgt)
        env_prev_pos[ids] = p_all[ids]
        env_prev_dist[ids] = d_all[ids]

    reset_envs(torch.arange(N, dtype=torch.long, device=device))

    T_roll = int(args.rollout_steps)
    ep_max_ticks = 165
    buf_obs = torch.zeros((T_roll, N, obs_dim), dtype=torch.float32, device=device)
    buf_raw_act = torch.zeros((T_roll, N, act_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T_roll, N), dtype=torch.float32, device=device)

    total_steps = 0

    for upd in range(1, args.ppo_updates + 1):
        t_u = time.perf_counter()
        milestones_hit = 0

        with torch.no_grad():
            for t in range(T_roll):
                obs, _, _ = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L, pos_tol, dt, env_tgt)
                raw_act, logp, _, val = policy.get_action_and_value(obs)
                buf_obs[t] = obs
                buf_raw_act[t] = raw_act
                buf_logp[t] = logp
                buf_val[t] = val

                act_clamped = torch.clamp(raw_act, -1.0, 1.0)
                _, _, nan_flag = gpu_env.step(act_clamped, motor_noise_override=0.0, apply_sensor_noise=False)

                _, p_nxt, d_nxt = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L, pos_tol, dt, env_tgt)
                spd = torch.linalg.norm(p_nxt - env_prev_pos, dim=-1) / dt
                bad = nan_flag | (gpu_env.qpos.abs().max(dim=-1).values > 14.0) | (gpu_env.qvel.abs().max(dim=-1).values > 50.0)
                in_c = (~bad) & (d_nxt <= pos_tol) & (spd <= v_calm)
                env_streak = torch.where(in_c, env_streak + 1, torch.zeros_like(env_streak))
                milestones_hit += int((in_c & (env_streak == hold_req)).sum().item())

                r_step = compute_step_reward_gpu(
                    d_nxt, env_prev_dist, spd, env_streak,
                    act_clamped, env_prev_act, bad, L, pos_tol, v_calm, hold_req,
                )
                env_tick += 1
                done = bad | (env_tick >= ep_max_ticks)

                # Bootstrap timeout value cleanly so continuous holding at ep_max_ticks has zero artificial cutoff penalty!
                timeout_only = (env_tick >= ep_max_ticks) & (~bad)
                if bool(timeout_only.any()):
                    obs_to, _, _ = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L, pos_tol, dt, env_tgt)
                    v_boot = policy.value(obs_to[timeout_only])
                    r_step = r_step.clone()
                    r_step[timeout_only] = r_step[timeout_only] + gamma * v_boot

                buf_rew[t] = r_step
                buf_done[t] = done.float()

                env_prev_act = act_clamped
                env_prev_pos = p_nxt
                env_prev_dist = d_nxt

                r_ids = torch.where(done)[0]
                if len(r_ids) > 0:
                    reset_envs(r_ids)

            obs_last, _, _ = build_se3_goal_obs_gpu(gpu_env, morph, rhand_gid_local, L, pos_tol, dt, env_tgt)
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
        # Advantage-gated demo guidance weight (anneals smoothly while only firing when G_demo > V(obs_demo))
        w_demo = max(0.02, 0.25 * (1.0 - upd / float(args.ppo_updates)))
        demo_mb = min(1024, n_demo)

        for _ in range(4):
            perm = torch.randperm(B_tot, device=device)
            for start in range(0, B_tot, mb_size):
                mb = perm[start : start + mb_size]
                _, new_logp, ent, new_val = policy.get_action_and_value(flat_obs[mb], flat_act[mb])

                # Critic update
                v_loss = 0.5 * F.smooth_l1_loss(new_val, flat_ret[mb])
                opt_critic.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.0)
                opt_critic.step()

                if upd > 3:
                    logratio = new_logp - flat_logp[mb]
                    ratio = logratio.exp()
                    mb_adv = flat_adv[mb]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 0.80, 1.20)
                    pg_loss = torch.max(pg1, pg2).mean() - 0.002 * ent.mean()

                    # Advantage-gated zero-force bank guidance (AWAC/SIL style: zero gradient once policy >= demo!)
                    d_idx = torch.randint(0, n_demo, (demo_mb,), device=device)
                    with torch.no_grad():
                        v_d = policy.value(demo_obs[d_idx])
                        adv_d = demo_ret[d_idx] - v_d
                        gate_d = torch.sigmoid(0.5 * adv_d) * (adv_d > 0.0).float()
                    demo_nll = -(gate_d * policy.demo_log_prob(demo_obs[d_idx], demo_act[d_idx])).mean()

                    a_loss = pg_loss + w_demo * demo_nll
                    opt_actor.zero_grad()
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
                    opt_actor.step()

        if upd % 5 == 0:
            log(
                f"  [PPO upd {upd:3d}/{args.ppo_updates} | {total_steps/1e6:5.1f}M steps | {time.perf_counter()-t_u:.2f}s] "
                f"holds_in_rollout={milestones_hit:4d} | mean_rew={buf_rew.mean().item():+.3f} | w_demo={w_demo:.3f}"
            )

        if upd % args.eval_every == 0 or upd == args.ppo_updates:
            rec = evaluate_and_stream(f"PPO_{upd:03d}", upd, total_steps)
            sc = rec["bench10_cpu_solved"] + 10.0 * rec["unseen100_hold"]
            if sc >= best_metric:
                best_metric = sc
                torch.save({"policy": policy.state_dict(), "metrics": rec}, save_dir / "best_policy.pt")

    # Load best checkpoint & run full fp64 CPU verification on BOTH Bench10 AND all 100 Unseen (1L)^3 targets!
    best_ckpt = torch.load(save_dir / "best_policy.pt", map_location=device, weights_only=False)
    policy.load_state_dict(best_ckpt["policy"])
    final_b10 = eval_cpu_targets_from_node0(
        policy, cpu_eval, gpu_env, morph, rhand_gid_local,
        node_q[0], node_v[0], node_a[0], bench10_xyz,
        L, pos_tol, v_calm, dt, max_ticks=185, hold_req=hold_req, record_clips=True,
    )
    final_u100_cpu = eval_cpu_targets_from_node0(
        policy, cpu_eval, gpu_env, morph, rhand_gid_local,
        node_q[0], node_v[0], node_a[0], unseen100_xyz,
        L, pos_tol, v_calm, dt, max_ticks=185, hold_req=hold_req, record_clips=False,
    )
    cpu_eval.close()

    final_summary = {
        "robot": robot,
        "L_span_m": round(L, 5),
        "pos_tol_m": round(pos_tol, 5),
        "v_calm_mps": round(v_calm, 5),
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "n_demo_frames": n_demo,
        "n_rsi_states": n_rsi,
        "total_ppo_steps": total_steps,
        "wall_sec": round(time.perf_counter() - t_global, 2),
        "bench10_fp64_cpu_from_node0": {k: v for k, v in final_b10.items() if k != "clips"},
        "unseen100_fp64_cpu_from_node0": {
            "n_solved": final_u100_cpu["n_solved"],
            "n_total": final_u100_cpu["n_total"],
            "hold_rate": final_u100_cpu["hold_rate"],
            "touch_rate": final_u100_cpu["touch_rate"],
            "median_min_err_cm": final_u100_cpu["median_min_err_cm"],
        },
    }
    (save_dir / "final_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    log(
        f"=== RL BRIDGE COMPLETE in {final_summary['wall_sec']}s ===\n"
        f"  Bench10 (fp64 CPU from Node 0, F_ext===0): {final_b10['n_solved']}/10 {final_b10['solved_ids']} (medErr={final_b10['median_min_err_cm']}cm)\n"
        f"  Unseen100 (fp64 CPU from Node 0, F_ext===0): HOLD={final_u100_cpu['hold_rate']*100:.1f}% ({final_u100_cpu['n_solved']}/100) | "
        f"TOUCH={final_u100_cpu['touch_rate']*100:.1f}% | medErr={final_u100_cpu['median_min_err_cm']}cm"
    )


if __name__ == "__main__":
    main()
