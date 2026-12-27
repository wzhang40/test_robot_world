"""BC Pretraining + Reference State Initialization (RSI) + GPU-PPO Distillation
from the verified 5,001-node (3L)^3 Transition Map (`atlas_5k/humanoid_neck/`).

Trains ONE closed-loop, XY-translation-invariant, goal-conditioned neural policy
`pi(a | obs, part_id, target_rel)` on 8,192 parallel MJWarp environments,
evaluated live on:
  1. 80 continuous 0-teleport multi-hop APSP chains (vs 7.5% / 26.3% open-loop baseline)
  2. 500 unseen random targets in (3L)^3 (z <= 1.25m, seed=999999)
  3. Moderate noise/gust robustness (sigma = 0.15)

Streams CPU-verified 3D clips with glowing target spheres atomically to
`<save_dir>/live_playable.npz` every ~20-30s so `watch.py --playable`
auto-reloads and shows training progress almost live in the 3D simulator.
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

from atlas_5k_core import (
    STATUS_HOLD,
    all_geom_centers_world_cpu,
    all_geom_centers_world_gpu,
    apply_gusts_gpu,
    build_5001_nodes,
    gpu_apsp_all_pairs,
    measure_body_scale,
    reconstruct_path_from_dist,
)
from blind_env import BlindRobotEnv
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# SE(2)-Invariant (XY + Yaw Heading-Local) Goal Observation (GPU & CPU Parity)
# ---------------------------------------------------------------------------

def _rot_z_inv_gpu(v: torch.Tensor, cos_y: torch.Tensor, sin_y: torch.Tensor) -> torch.Tensor:
    """Rotate (..., 3) vectors by R_z(-yaw) using broadcastable cos_y, sin_y."""
    x = v[..., 0] * cos_y + v[..., 1] * sin_y
    y = -v[..., 0] * sin_y + v[..., 1] * cos_y
    return torch.stack([x, y, v[..., 2]], dim=-1)


def _quat_inv_rot_vec_gpu(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vector `v (N,3)` by inverse of unit quaternion `q (N,4)` [w,x,y,z]."""
    w = q[:, 0:1]
    u = -q[:, 1:4]  # conjugate
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _rot_z_inv_cpu(v: np.ndarray, cos_y: float, sin_y: float) -> np.ndarray:
    x = v[..., 0] * cos_y + v[..., 1] * sin_y
    y = -v[..., 0] * sin_y + v[..., 1] * cos_y
    return np.stack([x, y, v[..., 2]], axis=-1)


def _quat_inv_rot_vec_cpu(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = float(q[0])
    u = -q[1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def build_goal_obs_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    part_gids_t: torch.Tensor,  # (5,) long indices into morph geoms
    r_bids: list[int],
    L_span: float,
    part_idx: torch.Tensor,     # (N,) long in 0..4
    target_xyz: torch.Tensor,   # (N, 3) float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (N, obs_dim) SE(2)-invariant heading-local obs + (active_part_pos, dist)."""
    N = gpu_env.qpos.shape[0]
    qpos = gpu_env.qpos
    qvel_raw = gpu_env.qvel
    s_act = gpu_env.smoothed_action

    # Unit root quaternion [w, x, y, z] -> heading yaw (free of q/-q double-cover!)
    q = qpos[:, 3:7]
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-6)
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)

    # Canonical body-frame orientation features (gravity & heading-forward in root frame; invariant to q vs -q!)
    up_w = torch.zeros((N, 3), dtype=torch.float32, device=qpos.device)
    up_w[:, 2] = 1.0
    fwd_w = torch.stack([cos_y, sin_y, torch.zeros_like(cos_y)], dim=-1)
    up_body = _quat_inv_rot_vec_gpu(q, up_w)    # (N, 3)
    fwd_body = _quat_inv_rot_vec_gpu(q, fwd_w)  # (N, 3)

    # Rotate root linear & angular velocity into heading frame
    lin_v_loc = _rot_z_inv_gpu(qvel_raw[:, 0:3], cos_y, sin_y)
    ang_v_loc = _rot_z_inv_gpu(qvel_raw[:, 3:6], cos_y, sin_y)
    qvel_loc = torch.clamp(torch.cat([lin_v_loc, ang_v_loc, qvel_raw[:, 6:]], dim=-1) / 5.0, -4.0, 4.0)

    g_pos = all_geom_centers_world_gpu(
        gpu_env.xpos[:, r_bids], gpu_env.xquat[:, r_bids], morph["geom_link_idx"], morph["geom_pos"]
    )  # (N, G, 3)
    p5 = g_pos[:, part_gids_t, :]  # (N, 5, 3)
    root_pos = qpos[:, :3]         # (N, 3)

    ar = torch.arange(N, device=qpos.device)
    act_pos = p5[ar, part_idx, :]  # (N, 3)
    err_w = target_xyz - act_pos   # (N, 3)
    dist = torch.linalg.norm(err_w, dim=-1)  # (N,)

    # Rotate spatial vectors into heading frame
    err_loc = _rot_z_inv_gpu(err_w, cos_y, sin_y)
    err_dir = err_loc / (dist.unsqueeze(-1) + 0.05)
    p5_rel_loc = _rot_z_inv_gpu(p5 - root_pos.unsqueeze(1), cos_y.unsqueeze(1), sin_y.unsqueeze(1)).reshape(N, 15) / L_span
    p5_z = p5[:, :, 2] / L_span  # (N, 5)
    part_oh = F.one_hot(part_idx, num_classes=5).float()
    tgt_rel_loc = _rot_z_inv_gpu(target_xyz - root_pos, cos_y, sin_y) / L_span
    tgt_z = target_xyz[:, 2:3] / L_span

    obs = torch.cat(
        [
            qpos[:, 2:3] / L_span,       # 1: root z
            up_body,                     # 3: world-up in root frame (no quat sign flip!)
            fwd_body,                    # 3: heading-forward in root frame
            qpos[:, 7:],                 # 18: joint angles
            qvel_loc,                    # 24: heading-local root vel + joint vel
            s_act,                       # 18: current smoothed action
            p5_rel_loc,                  # 15: all 5 parts rel to root (heading frame)
            p5_z,                        # 5: all 5 part heights
            part_oh,                     # 5: active part one-hot
            torch.clamp(err_loc / L_span, -3.0, 3.0),            # 3: active part error (heading frame)
            torch.clamp(dist.unsqueeze(-1) / L_span, 0.0, 4.0),  # 1: distance
            err_dir,                                             # 3: unit direction (heading frame)
            torch.clamp(tgt_rel_loc, -3.0, 3.0),                 # 3: target rel root (heading frame)
            tgt_z,                       # 1: target height
        ],
        dim=-1,
    )
    obs = torch.nan_to_num(obs, nan=0.0, posinf=4.0, neginf=-4.0)
    return obs, act_pos, dist


def build_goal_obs_cpu(
    env: BlindRobotEnv,
    morph: dict[str, Any],
    part_gids: list[int],
    L_span: float,
    part_idx: int,
    target_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact CPU twin of `build_goal_obs_gpu`."""
    qpos = env.data.qpos.astype(np.float32)
    qvel_raw = env.data.qvel.astype(np.float32)
    s_act = env._smoothed_action.astype(np.float32)

    q = qpos[3:7].copy()
    q = q / max(float(np.linalg.norm(q)), 1e-6)
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    up_body = _quat_inv_rot_vec_cpu(q, np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)
    fwd_body = _quat_inv_rot_vec_cpu(q, np.array([cos_y, sin_y, 0.0], dtype=np.float32)).astype(np.float32)

    lin_v_loc = _rot_z_inv_cpu(qvel_raw[0:3], cos_y, sin_y).astype(np.float32)
    ang_v_loc = _rot_z_inv_cpu(qvel_raw[3:6], cos_y, sin_y).astype(np.float32)
    qvel_loc = np.clip(np.concatenate([lin_v_loc, ang_v_loc, qvel_raw[6:]], axis=0) / 5.0, -4.0, 4.0)

    g_pos = all_geom_centers_world_cpu(
        env.data,
        morph["robot_bids_list"],
        morph["geom_link_idx"].detach().cpu().numpy(),
        morph["geom_pos"].detach().cpu().numpy(),
    ).astype(np.float32)  # (G, 3)
    p5 = g_pos[part_gids, :]  # (5, 3)
    root_pos = qpos[:3]

    act_pos = p5[part_idx].copy()
    tgt = np.asarray(target_xyz, dtype=np.float32)
    err_w = tgt - act_pos
    dist = float(np.linalg.norm(err_w))
    err_loc = _rot_z_inv_cpu(err_w, cos_y, sin_y).astype(np.float32)
    err_dir = err_loc / (dist + 0.05)

    p5_rel_loc = (_rot_z_inv_cpu(p5 - root_pos[None, :], cos_y, sin_y).reshape(15) / L_span).astype(np.float32)
    p5_z = (p5[:, 2] / L_span).astype(np.float32)
    part_oh = np.zeros(5, dtype=np.float32)
    part_oh[part_idx] = 1.0
    tgt_rel_loc = (_rot_z_inv_cpu(tgt - root_pos, cos_y, sin_y) / L_span).astype(np.float32)
    tgt_z = np.array([tgt[2] / L_span], dtype=np.float32)

    obs = np.concatenate(
        [
            np.array([qpos[2] / L_span], dtype=np.float32),
            up_body,
            fwd_body,
            qpos[7:],
            qvel_loc,
            s_act,
            p5_rel_loc,
            p5_z,
            part_oh,
            np.clip(err_loc / L_span, -3.0, 3.0),
            np.array([min(dist / L_span, 4.0)], dtype=np.float32),
            err_dir,
            np.clip(tgt_rel_loc, -3.0, 3.0),
            tgt_z,
        ],
        axis=0,
    )
    obs = np.nan_to_num(obs, nan=0.0, posinf=4.0, neginf=-4.0)
    return obs, act_pos, dist


# ---------------------------------------------------------------------------
# Goal-Conditioned Closed-Loop Actor-Critic
# ---------------------------------------------------------------------------

class GoalActorCritic(nn.Module):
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
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.15))

    def set_obs_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(torch.clamp(std, min=1e-2))

    def norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std, -8.0, 8.0)

    def act_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(self.norm_obs(obs)))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm_obs(obs)).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm_obs(obs)
        mean = torch.tanh(self.actor(x))
        std = torch.exp(torch.clamp(self.log_std, -3.2, -0.2)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            raw_a = dist.sample()
            action = torch.clamp(raw_a, -1.0, 1.0)
        logp = dist.log_prob(action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(x).squeeze(-1)
        return action, logp, ent, val


# ---------------------------------------------------------------------------
# Vectorized Evaluations on GPU (0-TP Chains, Unseen Targets, Noise)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_0tp_chains_gpu(
    policy: GoalActorCritic,
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    part_gids_t: torch.Tensor,
    r_bids: list[int],
    L_span: float,
    v_paths: list[list[int]],
    node_q_t: torch.Tensor,
    node_v_t: torch.Tensor,
    node_a_t: torch.Tensor,
    node_part_t: torch.Tensor,
    node_xyz_t: torch.Tensor,
    pos_tol: float,
    v_calm: float,
    dt: float,
    ticks_per_hop: int = 85,
    hold_req: int = 10,
) -> dict[str, float]:
    """Evaluate closed-loop policy on the exact 80 multi-hop 0-teleport chains."""
    device = node_q_t.device
    P = len(v_paths)
    if P == 0:
        return {"n_tested": 0, "n_reached_all": 0, "rate": 0.0, "hops_reached": 0, "hops_total": 0, "hop_rate": 0.0}

    max_hops = max(len(p) - 1 for p in v_paths)
    hop_nodes = torch.zeros((P, max_hops + 1), dtype=torch.long, device=device)
    hop_counts = torch.zeros(P, dtype=torch.long, device=device)
    for i, p in enumerate(v_paths):
        hop_counts[i] = len(p) - 1
        for k, nid in enumerate(p):
            hop_nodes[i, k] = int(nid)

    N_gpu = gpu_env.qpos.shape[0]
    ids_p = torch.arange(P, dtype=torch.long, device=device)
    src0 = hop_nodes[:, 0]
    gpu_env.branch_from_snapshots(ids_p, node_q_t[src0], node_v_t[src0], node_a_t[src0], q_jitter=0.0, v_jitter=0.0)

    cur_hop = torch.zeros(P, dtype=torch.long, device=device)
    hop_tick = torch.zeros(P, dtype=torch.long, device=device)
    hold_streak = torch.zeros(P, dtype=torch.long, device=device)
    done = torch.zeros(P, dtype=torch.bool, device=device)
    reached_all = torch.zeros(P, dtype=torch.bool, device=device)
    hops_reached = torch.zeros(P, dtype=torch.long, device=device)

    prev_pos = None
    act_full = torch.zeros((N_gpu, gpu_env.smoothed_action.shape[1]), device=device)
    max_total_ticks = max_hops * ticks_per_hop

    for _ in range(max_total_ticks):
        if done.all():
            break
        dst_nid = hop_nodes[ids_p, torch.clamp(cur_hop + 1, max=max_hops)]
        p_idx = torch.clamp(node_part_t[dst_nid], min=0)
        t_xyz = node_xyz_t[dst_nid]

        # Build obs only for all N_gpu (cheap vectorized) or slice P
        p_all = torch.zeros(N_gpu, dtype=torch.long, device=device)
        t_all = torch.zeros((N_gpu, 3), dtype=torch.float32, device=device)
        p_all[:P] = p_idx
        t_all[:P] = t_xyz
        obs_all, pos_all, dist_all = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, L_span, p_all, t_all)

        act_p = policy.act_mean(obs_all[:P])
        act_full.zero_()
        act_full[:P] = act_p
        _, _, nan_flag = gpu_env.step(act_full, motor_noise_override=0.0, apply_sensor_noise=False)

        # Check progress after step
        obs_next, pos_next, dist_next = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, L_span, p_all, t_all)
        pos_p = pos_next[:P]
        dist_p = dist_next[:P]
        if prev_pos is None:
            spd_p = torch.zeros(P, device=device)
        else:
            spd_p = torch.linalg.norm(pos_p - prev_pos, dim=-1) / dt
        prev_pos = pos_p.clone()

        active = ~done
        bad = nan_flag[:P]
        done = done | bad

        in_ball = active & (~bad) & (dist_p <= pos_tol) & (spd_p <= v_calm * 1.5)
        hold_streak = torch.where(in_ball, hold_streak + 1, torch.zeros_like(hold_streak))
        hop_tick = hop_tick + active.long()

        hop_done = active & (~bad) & (hold_streak >= hold_req)
        if hop_done.any():
            hops_reached = hops_reached + hop_done.long()
            cur_hop = cur_hop + hop_done.long()
            hold_streak = torch.where(hop_done, torch.zeros_like(hold_streak), hold_streak)
            hop_tick = torch.where(hop_done, torch.zeros_like(hop_tick), hop_tick)
            prev_pos = None  # part may switch on next hop
            fin = hop_done & (cur_hop >= hop_counts)
            reached_all = reached_all | fin
            done = done | fin

        timeout = active & (~hop_done) & (hop_tick >= ticks_per_hop)
        done = done | timeout

    n_all = int(reached_all.sum().item())
    hr = int(hops_reached.sum().item())
    ht = int(hop_counts.sum().item())
    return {
        "n_tested": P,
        "n_reached_all": n_all,
        "rate": round(n_all / max(P, 1), 4),
        "hops_reached": hr,
        "hops_total": ht,
        "hop_rate": round(hr / max(ht, 1), 4),
    }


@torch.no_grad()
def eval_unseen_targets_gpu(
    policy: GoalActorCritic,
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    part_gids_t: torch.Tensor,
    r_bids: list[int],
    scale: Any,
    start_q: torch.Tensor,
    start_v: torch.Tensor,
    start_a: torch.Tensor,
    unseen_part: torch.Tensor,
    unseen_xyz: torch.Tensor,
    pos_tol: float,
    noise_sigma: float = 0.0,
    max_ticks: int = 120,
    hold_req: int = 12,
) -> dict[str, float]:
    """Evaluate closed-loop generalization on unseen (3L)^3 targets (optionally noisy)."""
    device = start_q.device
    M = unseen_part.shape[0]
    N_gpu = gpu_env.qpos.shape[0]
    ids_m = torch.arange(M, dtype=torch.long, device=device)
    gpu_env.branch_from_snapshots(ids_m, start_q, start_v, start_a, q_jitter=0.0, v_jitter=0.0)

    p_all = torch.zeros(N_gpu, dtype=torch.long, device=device)
    t_all = torch.zeros((N_gpu, 3), dtype=torch.float32, device=device)
    p_all[:M] = unseen_part
    t_all[:M] = unseen_xyz
    act_full = torch.zeros((N_gpu, gpu_env.smoothed_action.shape[1]), device=device)

    ever_touch = torch.zeros(M, dtype=torch.bool, device=device)
    ever_hold = torch.zeros(M, dtype=torch.bool, device=device)
    hold_streak = torch.zeros(M, dtype=torch.long, device=device)
    min_err = torch.full((M,), 1e9, device=device)
    prev_pos = None

    for _ in range(max_ticks):
        obs_all, _, _ = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, p_all, t_all)
        act_full.zero_()
        act_full[:M] = policy.act_mean(obs_all[:M])
        _, _, nan_flag = gpu_env.step(
            act_full,
            motor_noise_override=0.45 * noise_sigma if noise_sigma > 0.0 else 0.0,
            apply_sensor_noise=False,
        )
        if noise_sigma > 0.0:
            apply_gusts_gpu(gpu_env, scale, noise_sigma)
        _, pos_all, dist_all = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, p_all, t_all)
        pos_m = pos_all[:M]
        dist_m = dist_all[:M]
        bad = nan_flag[:M]
        spd_m = torch.zeros(M, device=device) if prev_pos is None else (torch.linalg.norm(pos_m - prev_pos, dim=-1) / scale.dt)
        prev_pos = pos_m.clone()

        valid = ~bad
        min_err = torch.where(valid, torch.minimum(min_err, dist_m), min_err)
        ever_touch = ever_touch | (valid & (dist_m <= pos_tol))
        in_hold = valid & (dist_m <= pos_tol) & (spd_m <= scale.v_calm * 1.5)
        hold_streak = torch.where(in_hold, hold_streak + 1, torch.zeros_like(hold_streak))
        ever_hold = ever_hold | (hold_streak >= hold_req)

    return {
        "n": M,
        "hold_rate": round(float(ever_hold.float().mean().item()), 4),
        "touch_rate": round(float(ever_touch.float().mean().item()), 4),
        "median_min_err_cm": round(float(torch.median(min_err).item()) * 100.0, 2),
    }


# ---------------------------------------------------------------------------
# Live CPU 3D Showcase Recorder (Atomic Replace for watch.py Auto-Reload)
# ---------------------------------------------------------------------------

@torch.no_grad()
def record_live_cpu_clip(
    policy: GoalActorCritic,
    morph: dict[str, Any],
    part_gids: list[int],
    scale: Any,
    start_q: np.ndarray,
    start_v: np.ndarray,
    start_a: np.ndarray,
    waypoints: list[tuple[int, np.ndarray, str]],  # [(part_idx, tgt_xyz, desc), ...]
    action_smoothing: float,
    frame_skip: int,
    pos_tol: float,
    ticks_per_hop: int = 85,
    hold_req: int = 10,
) -> dict[str, Any]:
    """Roll out closed-loop policy on CPU MuJoCo along a 0-teleport multi-hop chain."""
    device = next(policy.parameters()).device
    env = BlindRobotEnv("humanoid_neck", max_steps=0, frame_skip=frame_skip, action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False)
    env.reset(seed=0)
    env.data.qpos[:] = start_q.astype(np.float64)
    env.data.qvel[:] = start_v.astype(np.float64)
    env._smoothed_action[:] = start_a.astype(np.float64)
    mujoco.mj_forward(env.model, env.data)

    qs, tgts, ntgts, pts = [], [], [], []
    hops_ok = 0
    prev_p = None
    max_jv = 0.0

    for wi, (p_idx, tgt_xyz, _) in enumerate(waypoints):
        nxt_xyz = waypoints[wi + 1][1] if (wi + 1) < len(waypoints) else tgt_xyz
        streak = 0
        prev_p = None
        for _ in range(ticks_per_hop):
            obs, act_pos, dist = build_goal_obs_cpu(env, morph, part_gids, scale.L_span, p_idx, tgt_xyz)
            qs.append(env.data.qpos.astype(np.float32).copy())
            tgts.append(tgt_xyz.astype(np.float32).copy())
            ntgts.append(nxt_xyz.astype(np.float32).copy())
            pts.append(act_pos.astype(np.float32).copy())

            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            act_np = policy.act_mean(obs_t)[0].cpu().numpy().astype(np.float64)
            prev_q = env.data.qpos.copy()
            env.step(act_np)
            jv = float(np.abs(env.data.qpos[7:] - prev_q[7:]).max() / scale.dt)
            if jv > max_jv:
                max_jv = jv

            _, act_pos2, dist2 = build_goal_obs_cpu(env, morph, part_gids, scale.L_span, p_idx, tgt_xyz)
            spd = 0.0 if prev_p is None else float(np.linalg.norm(act_pos2 - prev_p) / scale.dt)
            prev_p = act_pos2.copy()
            if dist2 <= pos_tol and spd <= scale.v_calm * 1.5:
                streak += 1
                if streak >= hold_req:
                    hops_ok += 1
                    break
            else:
                streak = 0
        else:
            # Did not hold this waypoint; still continue to show closed-loop attempt on next
            pass

    env.close()
    return {
        "qpos": np.asarray(qs, dtype=np.float32),
        "tgt": np.asarray(tgts, dtype=np.float32),
        "ntgt": np.asarray(ntgts, dtype=np.float32),
        "pt": np.asarray(pts, dtype=np.float32),
        "hops_ok": hops_ok,
        "hops_total": len(waypoints),
        "max_jv": round(max_jv, 1),
    }


def save_live_playable_atomic(
    out_path: Path,
    clips: list[dict[str, Any]],
) -> None:
    """Atomically write `live_playable.npz` so `watch.py --playable` auto-reloads safely."""
    arrays: dict[str, Any] = {"robot": np.array("humanoid_neck")}
    meta = []
    for i, c in enumerate(clips):
        k_q = f"qpos_{i:03d}"
        k_t = f"tgt_{i:03d}"
        k_nt = f"ntgt_{i:03d}"
        k_p = f"pt_{i:03d}"
        arrays[k_q] = c["qpos"]
        arrays[k_t] = c["tgt"]
        arrays[k_nt] = c["ntgt"]
        arrays[k_p] = c["pt"]
        meta.append({
            "id": i,
            "key": k_q,
            "target_key": k_t,
            "next_target_key": k_nt,
            "pt_key": k_p,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "steps": int(c["steps"]),
        })
    arrays["metadata_json"] = np.array(json.dumps(meta))
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, out_path)


# ---------------------------------------------------------------------------
# Main Pipeline: GPU Demo Extraction -> BC Pretraining -> RSI + PPO Live Loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="BC + RSI + GPU-PPO Distillation from 5K Transition Map")
    parser.add_argument("--atlas-dir", type=str, default="atlas_5k/humanoid_neck")
    parser.add_argument("--save-dir", type=str, default="checkpoints_distill_5k")
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--bc-epochs", type=int, default=35)
    parser.add_argument("--ppo-updates", type=int, default=120)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    atlas_dir = Path(args.atlas_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    live_npz_path = save_dir / "live_playable.npz"
    metrics_path = save_dir / "metrics.jsonl"

    frame_skip = 10
    action_smoothing = 0.55
    pos_tol = 0.050
    N = int(args.num_envs)

    log(f"=== DISTILL 5K RL (BC + RSI + GPU-PPO) | N_envs={N:,} | save_dir={save_dir} ===")

    # 1) Load 5K atlas artifacts
    p1 = torch.load(atlas_dir / "phase1_nodes.pt", map_location="cpu", weights_only=False)
    p2 = torch.load(atlas_dir / "phase2_edges.pt", map_location="cpu", weights_only=False)
    all_edges: list[dict[str, Any]] = p2["edges"]
    node_status = np.asarray(p1["node_status"], dtype=np.int8)
    node_q_np = np.asarray(p1["node_q"], dtype=np.float32)
    node_v_np = np.asarray(p1["node_v"], dtype=np.float32)
    node_a_np = np.asarray(p1["node_a"], dtype=np.float32)

    # 2) Initialize GPU env & morphology (exact 5K setup)
    gpu_env = UniversalMjWarpEnv(
        robot="humanoid_neck", num_envs=N, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    cpu_probe = BlindRobotEnv("humanoid_neck", max_steps=0, frame_skip=frame_skip, action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False)
    cpu_probe.reset(seed=0)
    dt = float(cpu_probe.model.opt.timestep * cpu_probe.frame_skip)
    scale = measure_body_scale(gpu_env, morph, "humanoid_neck", dt)
    nodes_info = build_5001_nodes(morph, num_pts=1000, grid_seed=202608)
    r_bids = morph["robot_bids_list"]
    part_gids = [int(g) for g in nodes_info["part_geom_ids"]]
    part_gids_t = torch.as_tensor(part_gids, dtype=torch.long, device=device)

    # Fix Node 0 target so return-home edges target (part=0 [head], home head xyz)
    node_part_np = nodes_info["node_part"].copy()
    node_xyz_np = nodes_info["node_xyz"].copy()
    cpu_probe.data.qpos[:] = node_q_np[0].astype(np.float64)
    cpu_probe.data.qvel[:] = node_v_np[0].astype(np.float64)
    cpu_probe._smoothed_action[:] = node_a_np[0].astype(np.float64)
    mujoco.mj_forward(cpu_probe.model, cpu_probe.data)
    home_head_xyz = all_geom_centers_world_cpu(
        cpu_probe.data,
        morph["robot_bids_list"],
        morph["geom_link_idx"].detach().cpu().numpy(),
        morph["geom_pos"].detach().cpu().numpy(),
    )[part_gids[0]].astype(np.float32)
    node_part_np[0] = 0
    node_xyz_np[0] = home_head_xyz

    # Verify exact GPU vs CPU observation parity before anything else!
    ids0 = torch.zeros(1, dtype=torch.long, device=device)
    gpu_env.branch_from_snapshots(
        ids0,
        torch.as_tensor(node_q_np[0:1], device=device),
        torch.as_tensor(node_v_np[0:1], device=device),
        torch.as_tensor(node_a_np[0:1], device=device),
        q_jitter=0.0, v_jitter=0.0,
    )
    obs_g, _, _ = build_goal_obs_gpu(
        gpu_env, morph, part_gids_t, r_bids, scale.L_span,
        torch.zeros(N, dtype=torch.long, device=device),
        torch.as_tensor(node_xyz_np[10:11], device=device).expand(N, -1),
    )
    obs_c, _, _ = build_goal_obs_cpu(cpu_probe, morph, part_gids, scale.L_span, 0, node_xyz_np[10])
    obs_diff = float(np.max(np.abs(obs_g[0].cpu().numpy() - obs_c)))
    cpu_probe.close()
    obs_dim = int(obs_c.shape[0])
    act_dim = int(scale.act_dim)
    log(f"[OBS PARITY] obs_dim={obs_dim} act_dim={act_dim} max|obs_gpu - obs_cpu|={obs_diff:.3e}")
    assert obs_diff < 1e-4, f"Obs parity mismatch: {obs_diff}"

    node_q_t = torch.as_tensor(node_q_np, dtype=torch.float32, device=device)
    node_v_t = torch.as_tensor(node_v_np, dtype=torch.float32, device=device)
    node_a_t = torch.as_tensor(node_a_np, dtype=torch.float32, device=device)
    node_part_t = torch.as_tensor(node_part_np, dtype=torch.long, device=device)
    node_xyz_t = torch.as_tensor(node_xyz_np, dtype=torch.float32, device=device)

    hold_nids = np.where(node_status == STATUS_HOLD)[0]
    hold_nids_t = torch.as_tensor(hold_nids, dtype=torch.long, device=device)

    # 3) Reconstruct exact 80 multi-hop 0-TP verification chains (same seed & APSP as Phase 2!)
    e_src = np.array([int(e["src"]) for e in all_edges], dtype=np.int64)
    e_dst = np.array([int(e["dst"]) for e in all_edges], dtype=np.int64)
    w_hops = np.ones(len(all_edges), dtype=np.float32)
    w_time = np.array([float(e["time_s"]) for e in all_edges], dtype=np.float32)
    d_hops = gpu_apsp_all_pairs(5001, e_src, e_dst, w_hops, device)
    d_time = gpu_apsp_all_pairs(5001, e_src, e_dst, w_time, device)
    adj_t: dict[int, list[tuple[int, float]]] = {}
    for e in all_edges:
        adj_t.setdefault(int(e["src"]), []).append((int(e["dst"]), float(e["time_s"])))

    reach_m = np.isfinite(d_time)
    np.fill_diagonal(reach_m, False)
    rs, cs = np.where(reach_m & (d_hops >= 2) & (d_hops <= 6))
    rng_eval = np.random.default_rng(args.seed)
    v_paths: list[list[int]] = []
    if len(rs) > 0:
        pick_i = rng_eval.choice(len(rs), size=min(160, len(rs)), replace=False)
        for pi in pick_i:
            pth = reconstruct_path_from_dist(int(rs[pi]), int(cs[pi]), d_time, adj_t, max_len=8)
            if len(pth) >= 3:
                v_paths.append(pth)
            if len(v_paths) >= 80:
                break
    log(f"Built {len(v_paths)} multi-hop 0-TP eval chains (mean hops={np.mean([len(p)-1 for p in v_paths]):.2f})")

    # Build 500 fixed unseen random targets within reachable local radius (<=1.1m XY of start, z<=1.22m, seed=999999)
    rng_unseen = np.random.default_rng(999999)
    n_unseen = 500
    unseen_part_np = rng_unseen.integers(0, 5, size=n_unseen, dtype=np.int64)
    L = scale.L_span
    unseen_start_nids = rng_unseen.choice(hold_nids, size=n_unseen, replace=True)
    unseen_start_xy = node_q_np[unseen_start_nids, :2]
    dx_u = rng_unseen.uniform(-1.05, 1.05, size=n_unseen)
    dy_u = rng_unseen.uniform(-1.05, 1.05, size=n_unseen)
    unseen_xyz_np = np.stack(
        [
            np.clip(unseen_start_xy[:, 0] + dx_u, -1.5 * L, 1.5 * L),
            np.clip(unseen_start_xy[:, 1] + dy_u, -1.5 * L, 1.5 * L),
            rng_unseen.uniform(0.05, 1.20, size=n_unseen),
        ],
        axis=-1,
    ).astype(np.float32)
    unseen_start_q = node_q_t[torch.as_tensor(unseen_start_nids, device=device)]
    unseen_start_v = node_v_t[torch.as_tensor(unseen_start_nids, device=device)]
    unseen_start_a = node_a_t[torch.as_tensor(unseen_start_nids, device=device)]
    unseen_part_t = torch.as_tensor(unseen_part_np, dtype=torch.long, device=device)
    unseen_xyz_t = torch.as_tensor(unseen_xyz_np, dtype=torch.float32, device=device)

    # Pick 2 dramatic live-watch showcase scenarios:
    # Scenario A: 4-hop 0-teleport chain starting from Birth #0 -> elevated stand -> hand reach -> foot/cross-part!
    # Pick a clean 3-hop chain from v_paths with high z span AND a Birth#0 -> standing -> high hand -> cross-part chain
    stand_nids = [int(n) for n in hold_nids if node_part_np[n] == 0 and node_xyz_np[n, 2] >= 0.98]
    high_lh_nids = [int(n) for n in hold_nids if node_part_np[n] == 1 and node_xyz_np[n, 2] >= 1.15]
    high_rh_nids = [int(n) for n in hold_nids if node_part_np[n] == 2 and node_xyz_np[n, 2] >= 1.15]
    high_lf_nids = [int(n) for n in hold_nids if node_part_np[n] == 3 and node_xyz_np[n, 2] >= 0.85]
    # Find close XY standing + high hand targets near origin so 0->stand->hand->swap is vivid and feasible
    def _closest_origin(cands):
        return min(cands, key=lambda n: float(np.linalg.norm(node_xyz_np[n, :2])))
    n_stand = _closest_origin(stand_nids)
    # Pick high l_hand and r_hand within 0.6m XY of n_stand
    n_lh = min(high_lh_nids, key=lambda n: float(np.linalg.norm(node_xyz_np[n, :2] - node_xyz_np[n_stand, :2])))
    n_rh = min(high_rh_nids, key=lambda n: float(np.linalg.norm(node_xyz_np[n, :2] - node_xyz_np[n_stand, :2])))
    n_lf = min(high_lf_nids, key=lambda n: float(np.linalg.norm(node_xyz_np[n, :2] - node_xyz_np[n_stand, :2])))
    live_chain_nodes = [n_stand, n_lh, n_rh]
    live_waypoints_a = [(int(node_part_np[n]), node_xyz_np[n].copy(), f"#{n}") for n in live_chain_nodes]
    # Scenario B: Starting from an actual v_paths 3-hop chain (non-zero start, cross-part)
    best_vp = max(v_paths, key=lambda p: len(set(int(node_part_np[x]) for x in p[1:])) * 10 + float(max(node_xyz_np[x, 2] for x in p[1:])))
    live_waypoints_b = [(int(node_part_np[n]), node_xyz_np[n].copy(), f"#{n}") for n in best_vp[1:]]
    log(
        f"Live showcase A (from Birth#0): {[f'#{n}(p{node_part_np[n]},z={node_xyz_np[n,2]:.2f})' for n in live_chain_nodes]} | "
        f"B (from #{best_vp[0]}): {[f'#{n}(p{node_part_np[n]},z={node_xyz_np[n,2]:.2f})' for n in best_vp[1:]]}"
    )

    # ------------------------------------------------------------------
    # PHASE A: Vectorized GPU Demo Rollout -> Exact (obs, u_demo) + RSI Pool
    # ------------------------------------------------------------------
    t_demo = time.perf_counter()
    valid_edges = [e for e in all_edges if "u_seq" in e and len(e["u_seq"]) >= 2]
    E = len(valid_edges)
    max_len = max(len(e["u_seq"]) for e in valid_edges)
    hold_pad = 10  # append 10 destination-hold ticks so BC learns to HOLD calmly!

    src_ids = torch.tensor([int(e["src"]) for e in valid_edges], dtype=torch.long, device=device)
    dst_ids = torch.tensor([int(e["dst"]) for e in valid_edges], dtype=torch.long, device=device)
    u_padded = np.zeros((E, max_len + hold_pad, act_dim), dtype=np.float32)
    mask_valid = np.zeros((E, max_len + hold_pad), dtype=bool)
    for i, e in enumerate(valid_edges):
        u = np.asarray(e["u_seq"], dtype=np.float32)
        L_u = len(u)
        u_padded[i, :L_u] = u
        u_padded[i, L_u : L_u + hold_pad] = node_a_np[int(e["dst"])]
        mask_valid[i, : L_u + hold_pad] = True
    u_padded_t = torch.as_tensor(u_padded, device=device)
    mask_valid_t = torch.as_tensor(mask_valid, device=device)

    obs_chunks: list[torch.Tensor] = []
    act_chunks: list[torch.Tensor] = []
    rsi_q_list: list[torch.Tensor] = [node_q_t[hold_nids_t]]
    rsi_v_list: list[torch.Tensor] = [node_v_t[hold_nids_t]]
    rsi_a_list: list[torch.Tensor] = [node_a_t[hold_nids_t]]
    rsi_dst_list: list[torch.Tensor] = [hold_nids_t]

    # Roll out in chunks of N (single pass since E=6093 <= 8192!)
    for start_i in range(0, E, N):
        end_i = min(E, start_i + N)
        B = end_i - start_i
        ids_b = torch.arange(B, dtype=torch.long, device=device)
        s_b = src_ids[start_i:end_i]
        d_b = dst_ids[start_i:end_i]
        gpu_env.branch_from_snapshots(ids_b, node_q_t[s_b], node_v_t[s_b], node_a_t[s_b], q_jitter=0.0, v_jitter=0.0)

        p_all = torch.zeros(N, dtype=torch.long, device=device)
        t_all = torch.zeros((N, 3), dtype=torch.float32, device=device)
        p_all[:B] = node_part_t[d_b]
        t_all[:B] = node_xyz_t[d_b]
        act_full = torch.zeros((N, act_dim), device=device)
        ever_nan = torch.zeros(B, dtype=torch.bool, device=device)

        for t in range(max_len + hold_pad):
            m_t = mask_valid_t[start_i:end_i, t] & (~ever_nan)
            if not m_t.any():
                continue
            obs_all, _, _ = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, p_all, t_all)
            u_t = u_padded_t[start_i:end_i, t]
            obs_chunks.append(obs_all[:B][m_t].cpu())
            act_chunks.append(u_t[m_t].cpu())

            # Subsample mid-trajectory states for RSI every 6 ticks
            if t % 6 == 0 and t > 0:
                idx_m = torch.where(m_t)[0]
                if len(idx_m) > 0:
                    rsi_q_list.append(gpu_env.qpos[idx_m].clone())
                    rsi_v_list.append(gpu_env.qvel[idx_m].clone())
                    rsi_a_list.append(gpu_env.smoothed_action[idx_m].clone())
                    rsi_dst_list.append(d_b[idx_m].clone())

            act_full.zero_()
            act_full[:B] = u_t
            _, _, nan_flag = gpu_env.step(act_full, motor_noise_override=0.0, apply_sensor_noise=False)
            ever_nan = ever_nan | nan_flag[:B]

    bc_obs = torch.cat(obs_chunks, dim=0).to(device)
    bc_act = torch.cat(act_chunks, dim=0).to(device)
    rsi_q = torch.cat(rsi_q_list, dim=0)
    rsi_v = torch.cat(rsi_v_list, dim=0)
    rsi_a = torch.cat(rsi_a_list, dim=0)
    rsi_dst = torch.cat(rsi_dst_list, dim=0)
    n_bc = bc_obs.shape[0]
    n_rsi = rsi_q.shape[0]
    log(f"[DEMO EXTRACT] {E:,} edges rolled out in {time.perf_counter()-t_demo:.2f}s -> {n_bc:,} (obs,u) pairs | {n_rsi:,} RSI states")

    # Build neighbor table for multi-hop training chains
    out_neighbors: list[list[int]] = [[] for _ in range(5001)]
    for e in all_edges:
        out_neighbors[int(e["src"])].append(int(e["dst"]))
    # Pack fixed-width neighbor matrix on GPU for O(1) random next-hop sampling
    max_deg = max(max(len(x) for x in out_neighbors), 1)
    nbr_mat = np.zeros((5001, max_deg), dtype=np.int64)
    nbr_cnt = np.zeros(5001, dtype=np.int64)
    for u in range(5001):
        ns = out_neighbors[u]
        if ns:
            nbr_cnt[u] = len(ns)
            nbr_mat[u, : len(ns)] = ns
    nbr_mat_t = torch.as_tensor(nbr_mat, dtype=torch.long, device=device)
    nbr_cnt_t = torch.as_tensor(nbr_cnt, dtype=torch.long, device=device)

    # ------------------------------------------------------------------
    # PHASE B: Supervised BC Pretraining
    # ------------------------------------------------------------------
    policy = GoalActorCritic(obs_dim, act_dim, hidden=512).to(device)
    policy.set_obs_norm(bc_obs.mean(dim=0), bc_obs.std(dim=0))

    opt_bc = torch.optim.AdamW(policy.actor.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched_bc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bc, T_max=args.bc_epochs, eta_min=1e-4)
    bs_bc = 4096
    t_bc = time.perf_counter()
    for ep in range(1, args.bc_epochs + 1):
        perm = torch.randperm(n_bc, device=device)
        loss_sum = 0.0
        n_b = 0
        for i in range(0, n_bc, bs_bc):
            idx = perm[i : i + bs_bc]
            pred = policy.act_mean(bc_obs[idx])
            loss = F.mse_loss(pred, bc_act[idx])
            opt_bc.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), 2.0)
            opt_bc.step()
            loss_sum += float(loss.item())
            n_b += 1
        sched_bc.step()
        if ep in (1, 10, 20, args.bc_epochs):
            log(f"  [BC] epoch {ep:2d}/{args.bc_epochs} | mse={loss_sum/max(n_b,1):.4f} | {time.perf_counter()-t_bc:.1f}s")

    # Eval #0 (BC-only) & write initial live_playable.npz immediately!
    live_clips: list[dict[str, Any]] = []

    def run_eval_and_stream(tag: str, update_idx: int, total_steps: int) -> dict[str, Any]:
        e_0tp = eval_0tp_chains_gpu(
            policy, gpu_env, morph, part_gids_t, r_bids, scale.L_span,
            v_paths, node_q_t, node_v_t, node_a_t, node_part_t, node_xyz_t,
            pos_tol=pos_tol, v_calm=scale.v_calm, dt=dt, ticks_per_hop=85, hold_req=10,
        )
        e_unseen = eval_unseen_targets_gpu(
            policy, gpu_env, morph, part_gids_t, r_bids, scale,
            unseen_start_q, unseen_start_v, unseen_start_a, unseen_part_t, unseen_xyz_t,
            pos_tol=pos_tol, noise_sigma=0.0, max_ticks=120, hold_req=12,
        )
        e_noisy = eval_unseen_targets_gpu(
            policy, gpu_env, morph, part_gids_t, r_bids, scale,
            unseen_start_q[:256], unseen_start_v[:256], unseen_start_a[:256],
            unseen_part_t[:256], unseen_xyz_t[:256],
            pos_tol=pos_tol, noise_sigma=0.15, max_ticks=120, hold_req=12,
        )
        rec = {
            "tag": tag,
            "update": update_idx,
            "steps": total_steps,
            "wall_s": round(time.perf_counter() - t_global, 1),
            "otp_full": e_0tp["rate"],
            "otp_hop": e_0tp["hop_rate"],
            "otp_n": f"{e_0tp['n_reached_all']}/{e_0tp['n_tested']}",
            "unseen_hold": e_unseen["hold_rate"],
            "unseen_touch": e_unseen["touch_rate"],
            "unseen_med_err_cm": e_unseen["median_min_err_cm"],
            "noisy15_hold": e_noisy["hold_rate"],
        }
        log(
            f"[EVAL {tag:8s} | upd={update_idx:3d} | {total_steps/1e6:5.1f}M steps] "
            f"0-TP Chain: {e_0tp['rate']*100:5.1f}% full ({e_0tp['n_reached_all']}/{e_0tp['n_tested']}), "
            f"{e_0tp['hop_rate']*100:5.1f}%/hop (vs 7.5%/26.3% open-loop!) | "
            f"Unseen(500): HOLD={e_unseen['hold_rate']*100:4.1f}% TOUCH={e_unseen['touch_rate']*100:4.1f}% medErr={e_unseen['median_min_err_cm']:.1f}cm | "
            f"Noisy(0.15): HOLD={e_noisy['hold_rate']*100:4.1f}%"
        )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        # Record 2 fresh live CPU 3D clips for watch.py auto-reload!
        c_a = record_live_cpu_clip(
            policy, morph, part_gids, scale, node_q_np[0], node_v_np[0], node_a_np[0],
            live_waypoints_a, action_smoothing, frame_skip, pos_tol, ticks_per_hop=85, hold_req=10,
        )
        c_b = record_live_cpu_clip(
            policy, morph, part_gids, scale, node_q_np[best_vp[0]], node_v_np[best_vp[0]], node_a_np[best_vp[0]],
            live_waypoints_b, action_smoothing, frame_skip, pos_tol, ticks_per_hop=85, hold_req=10,
        )
        live_clips.append({
            **c_a,
            "category": f"{tag}_from_floor",
            "title": f"[{tag} | {total_steps/1e6:.1f}M] Birth#0 -> Stand -> Hands ({c_a['hops_ok']}/{c_a['hops_total']} hops)",
            "subtitle": f"0-TP={e_0tp['rate']*100:.1f}%/{e_0tp['hop_rate']*100:.1f}% | UnseenHOLD={e_unseen['hold_rate']*100:.1f}% | maxJV={c_a['max_jv']} r/s",
            "steps": total_steps,
        })
        live_clips.append({
            **c_b,
            "category": f"{tag}_multihop",
            "title": f"[{tag} | {total_steps/1e6:.1f}M] 0-TP Cross-Part Chain ({c_b['hops_ok']}/{c_b['hops_total']} hops)",
            "subtitle": f"UnseenHOLD={e_unseen['hold_rate']*100:.1f}% | Noisy(0.15)={e_noisy['hold_rate']*100:.1f}% | maxJV={c_b['max_jv']} r/s",
            "steps": total_steps + 1,
        })
        # Keep BC baseline (first 2) + most recent 10 clips so watch.py cycles crisp history
        trimmed = live_clips[:2] + live_clips[-10:] if len(live_clips) > 12 else live_clips
        save_live_playable_atomic(live_npz_path, trimmed)
        return rec

    t_global = time.perf_counter()
    best_score = -1.0
    r0 = run_eval_and_stream("BC_PRE", 0, 0)
    best_score = r0["otp_hop"] + r0["unseen_hold"]
    torch.save({"policy": policy.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim, "metrics": r0}, save_dir / "bc_pretrained.pt")
    log(f"LIVE 3D VIEWER READY -> .venv/bin/python watch.py --playable {live_npz_path}")

    # ------------------------------------------------------------------
    # PHASE C: Online GPU-PPO + RSI + Zero-Teleport Multi-Hop Fine-Tuning
    # ------------------------------------------------------------------
    opt_actor = torch.optim.AdamW([{"params": policy.actor.parameters()}, {"params": [policy.log_std]}], lr=3.0e-4, eps=1e-5)
    opt_critic = torch.optim.AdamW(policy.critic.parameters(), lr=4.5e-4, eps=1e-5)

    # Env tracking state for N=8192 parallel envs
    cur_nid = torch.zeros(N, dtype=torch.long, device=device)      # last reached node id (for graph chaining)
    env_part = torch.zeros(N, dtype=torch.long, device=device)
    env_tgt = torch.zeros((N, 3), dtype=torch.float32, device=device)
    env_ep_tick = torch.zeros(N, dtype=torch.long, device=device)
    env_hold_streak = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_dist = torch.zeros(N, dtype=torch.float32, device=device)
    env_prev_pos = torch.zeros((N, 3), dtype=torch.float32, device=device)
    env_prev_act = torch.zeros((N, act_dim), dtype=torch.float32, device=device)

    n_hold_pool = len(hold_nids_t)

    def sample_next_goal_for(ids: torch.Tensor, from_nids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For each env in `ids`, pick next goal: 70% graph neighbor / nearby solved node, 30% random (3L)^3 point."""
        K = ids.shape[0]
        deg = nbr_cnt_t[from_nids]
        use_nbr = (deg > 0) & (torch.rand(K, device=device) < 0.55)
        use_rand_xyz = (~use_nbr) & (torch.rand(K, device=device) < 0.35)

        # Graph neighbor
        r_idx = (torch.rand(K, device=device) * torch.clamp(deg.float(), min=1.0)).long()
        nbr_dst = nbr_mat_t[from_nids, torch.clamp(r_idx, max=max_deg - 1)]
        # Random solved HOLD node
        rand_nid = hold_nids_t[torch.randint(0, n_hold_pool, (K,), device=device)]
        chosen_nid = torch.where(use_nbr, nbr_dst, rand_nid)

        p_out = node_part_t[chosen_nid].clone()
        xyz_out = node_xyz_t[chosen_nid].clone()

        if use_rand_xyz.any():
            m = use_rand_xyz
            km = int(m.sum().item())
            # Sample feasible random 3D point within 1.4m XY of current root (or anywhere in half-cube)
            p_out[m] = torch.randint(0, 5, (km,), device=device)
            root_xy = gpu_env.qpos[ids[m], :2]
            dx = (torch.rand(km, device=device) * 2.0 - 1.0) * 1.15
            dy = (torch.rand(km, device=device) * 2.0 - 1.0) * 1.15
            rx = torch.clamp(root_xy[:, 0] + dx, -1.5 * L, 1.5 * L)
            ry = torch.clamp(root_xy[:, 1] + dy, -1.5 * L, 1.5 * L)
            rz = 0.05 + torch.rand(km, device=device) * 1.18
            xyz_out[m] = torch.stack([rx, ry, rz], dim=-1)
            chosen_nid[m] = 0
        return chosen_nid, p_out, xyz_out

    def reset_envs(ids: torch.Tensor) -> None:
        K = ids.shape[0]
        if K == 0:
            return
        u_r = torch.rand(K, device=device)
        m_rsi = u_r < 0.50          # 50% RSI from mid-trajectory & solved states targeting verified dst
        m_floor = u_r >= 0.85       # 15% from Birth #0 (floor)
        m_chain = (~m_rsi) & (~m_floor)  # 35% from solved HOLD nodes into multi-hop chains

        q_new = torch.zeros((K, node_q_t.shape[1]), device=device)
        v_new = torch.zeros((K, node_v_t.shape[1]), device=device)
        a_new = torch.zeros((K, act_dim), device=device)
        dst_new = torch.zeros(K, dtype=torch.long, device=device)
        p_new = torch.zeros(K, dtype=torch.long, device=device)
        xyz_new = torch.zeros((K, 3), dtype=torch.float32, device=device)

        if m_rsi.any():
            k1 = int(m_rsi.sum().item())
            ri = torch.randint(0, n_rsi, (k1,), device=device)
            q_new[m_rsi] = rsi_q[ri]
            v_new[m_rsi] = rsi_v[ri]
            a_new[m_rsi] = rsi_a[ri]
            d1 = rsi_dst[ri]
            dst_new[m_rsi] = d1
            p_new[m_rsi] = node_part_t[d1]
            xyz_new[m_rsi] = node_xyz_t[d1]

        if m_chain.any():
            k2 = int(m_chain.sum().item())
            sn = hold_nids_t[torch.randint(0, n_hold_pool, (k2,), device=device)]
            q_new[m_chain] = node_q_t[sn]
            v_new[m_chain] = node_v_t[sn]
            a_new[m_chain] = node_a_t[sn]
            gpu_env.branch_from_snapshots(ids[m_chain], q_new[m_chain], v_new[m_chain], a_new[m_chain], q_jitter=0.015, v_jitter=0.05)
            d2, p2_o, x2_o = sample_next_goal_for(ids[m_chain], sn)
            dst_new[m_chain] = d2
            p_new[m_chain] = p2_o
            xyz_new[m_chain] = x2_o

        if m_floor.any():
            k3 = int(m_floor.sum().item())
            z3 = torch.zeros(k3, dtype=torch.long, device=device)
            q_new[m_floor] = node_q_t[z3]
            v_new[m_floor] = node_v_t[z3]
            a_new[m_floor] = node_a_t[z3]
            gpu_env.branch_from_snapshots(ids[m_floor], q_new[m_floor], v_new[m_floor], a_new[m_floor], q_jitter=0.01, v_jitter=0.02)
            d3, p3_o, x3_o = sample_next_goal_for(ids[m_floor], z3)
            dst_new[m_floor] = d3
            p_new[m_floor] = p3_o
            xyz_new[m_floor] = x3_o

        if m_rsi.any():
            gpu_env.branch_from_snapshots(ids[m_rsi], q_new[m_rsi], v_new[m_rsi], a_new[m_rsi], q_jitter=0.01, v_jitter=0.03)

        cur_nid[ids] = dst_new
        env_part[ids] = p_new
        env_tgt[ids] = xyz_new
        env_ep_tick[ids] = 0
        env_hold_streak[ids] = 0
        env_prev_act[ids] = a_new

        _, pos_all, dist_all = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, env_part, env_tgt)
        env_prev_pos[ids] = pos_all[ids]
        env_prev_dist[ids] = dist_all[ids]

    reset_envs(torch.arange(N, dtype=torch.long, device=device))

    T_roll = int(args.rollout_steps)
    buf_obs = torch.zeros((T_roll, N, obs_dim), dtype=torch.float32, device=device)
    buf_act = torch.zeros((T_roll, N, act_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T_roll, N), dtype=torch.float32, device=device)

    total_env_steps = 0
    ep_max_ticks = 220
    hold_req_train = 10
    critic_warmup_updates = 4
    gamma, gae_lambda = 0.985, 0.95

    for upd in range(1, args.ppo_updates + 1):
        t_u = time.perf_counter()
        # Mild curriculum noise on 25% of envs after warmup so policy learns closed-loop disturbance rejection
        train_noise = 0.0 if upd <= critic_warmup_updates else (0.06 if upd < 40 else 0.10)
        hops_solved_upd = 0

        with torch.no_grad():
            for t in range(T_roll):
                obs, _, _ = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, env_part, env_tgt)
                act, logp, _, val = policy.get_action_and_value(obs)
                buf_obs[t] = obs
                buf_act[t] = act
                buf_logp[t] = logp
                buf_val[t] = val

                _, pain, nan_flag = gpu_env.step(
                    act,
                    motor_noise_override=0.45 * train_noise if train_noise > 0.0 else 0.0,
                    apply_sensor_noise=False,
                )
                if train_noise > 0.0 and (t % 4 == 0):
                    # Apply mild gusts to random 25% subset
                    apply_gusts_gpu(gpu_env, scale, train_noise * 0.6)

                _, pos_next, dist_next = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, env_part, env_tgt)
                part_spd = torch.linalg.norm(pos_next - env_prev_pos, dim=-1) / dt
                prog = torch.clamp(env_prev_dist - dist_next, -0.15, 0.15)
                in_ball = (~nan_flag) & (dist_next <= pos_tol)
                calm_ball = in_ball & (part_spd <= scale.v_calm * 1.5)
                env_hold_streak = torch.where(calm_ball, env_hold_streak + 1, torch.zeros_like(env_hold_streak))
                hop_done = env_hold_streak >= hold_req_train

                act_rate = torch.mean((act - env_prev_act) ** 2, dim=-1)
                r_step = (
                    -1.0 * dist_next
                    + 1.5 * torch.exp(-4.0 * dist_next)
                    + 6.0 * prog
                    + 2.5 * in_ball.float()
                    + 2.0 * calm_ball.float()
                    + 15.0 * hop_done.float()
                    - 0.002 * act_rate
                )
                bad = nan_flag | (torch.abs(gpu_env.qpos).max(dim=-1).values > 12.0) | (torch.abs(gpu_env.qvel).max(dim=-1).values > 45.0)
                r_step = torch.where(bad, torch.full_like(r_step, -5.0), r_step)

                env_ep_tick += 1
                done = bad | (env_ep_tick >= ep_max_ticks)
                buf_rew[t] = r_step
                buf_done[t] = done.float()

                env_prev_act = act.clone()
                env_prev_pos = pos_next.clone()
                env_prev_dist = dist_next.clone()

                # Zero-teleport chaining on hop_done (for non-done envs)!
                chain_ids = torch.where(hop_done & (~done))[0]
                if len(chain_ids) > 0:
                    hops_solved_upd += int(len(chain_ids))
                    nxt_nid, nxt_p, nxt_xyz = sample_next_goal_for(chain_ids, cur_nid[chain_ids])
                    cur_nid[chain_ids] = nxt_nid
                    env_part[chain_ids] = nxt_p
                    env_tgt[chain_ids] = nxt_xyz
                    env_hold_streak[chain_ids] = 0
                    _, p_c, d_c = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, env_part, env_tgt)
                    env_prev_pos[chain_ids] = p_c[chain_ids]
                    env_prev_dist[chain_ids] = d_c[chain_ids]

                reset_ids = torch.where(done)[0]
                if len(reset_ids) > 0:
                    reset_envs(reset_ids)

            obs_last, _, _ = build_goal_obs_gpu(gpu_env, morph, part_gids_t, r_bids, scale.L_span, env_part, env_tgt)
            last_val = policy.value(obs_last)

            # GAE
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T_roll)):
                nxt_nonterm = 1.0 - buf_done[t]
                nxt_v = last_val if t == T_roll - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nxt_v * nxt_nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * nxt_nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        total_env_steps += T_roll * N

        # PPO + decaying BC anchor update
        flat_obs = buf_obs.reshape(-1, obs_dim)
        flat_act = buf_act.reshape(-1, act_dim)
        flat_logp = buf_logp.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_ret = ret.reshape(-1)

        B_tot = flat_obs.shape[0]
        mb_size = B_tot // 4
        bc_coef = 0.0  # Pure BC-init + RSI (no BC anchor dragging PPO back to averaged open-loop demos)

        v_loss_acc = 0.0
        pg_loss_acc = 0.0
        for _ in range(4):
            perm = torch.randperm(B_tot, device=device)
            for s in range(0, B_tot, mb_size):
                idx = perm[s : s + mb_size]
                _, new_logp, ent, new_val = policy.get_action_and_value(flat_obs[idx], flat_act[idx])
                v_loss = F.smooth_l1_loss(new_val, flat_ret[idx], beta=5.0)
                opt_critic.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.0)
                opt_critic.step()
                v_loss_acc += float(v_loss.item())

                if upd > critic_warmup_updates:
                    ratio = torch.exp(torch.clamp(new_logp - flat_logp[idx], -10.0, 10.0))
                    a_mb = flat_adv[idx]
                    pg1 = -a_mb * ratio
                    pg2 = -a_mb * torch.clamp(ratio, 0.8, 1.2)
                    pg_loss = torch.max(pg1, pg2).mean() - 0.002 * ent.mean()
                    opt_actor.zero_grad()
                    pg_loss.backward()
                    nn.utils.clip_grad_norm_(list(policy.actor.parameters()) + [policy.log_std], 1.0)
                    opt_actor.step()
                    pg_loss_acc += float(pg_loss.item())

        sps = (T_roll * N) / max(time.perf_counter() - t_u, 1e-3)
        if upd % 5 == 0 or upd == 1 or upd == critic_warmup_updates + 1:
            log(
                f"upd={upd:3d}/{args.ppo_updates} ({total_env_steps/1e6:5.1f}M) | "
                f"rew={float(buf_rew.mean()):+.3f} hops={hops_solved_upd:5d} | "
                f"vL={v_loss_acc/16:.3f} bc={bc_coef:.2f} std={float(torch.exp(policy.log_std.detach()).mean()):.3f} | "
                f"{sps/1e3:.0f}k sps"
            )

        if upd % args.eval_every == 0 or upd == args.ppo_updates:
            rec = run_eval_and_stream(f"PPO_{upd:03d}", upd, total_env_steps)
            ckpt = {
                "policy": policy.state_dict(),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "update": upd,
                "steps": total_env_steps,
                "metrics": rec,
            }
            torch.save(ckpt, save_dir / "latest.pt")
            score = rec["otp_hop"] + rec["unseen_hold"]
            if score > best_score:
                best_score = score
                torch.save(ckpt, save_dir / "best.pt")

    log(f"=== DISTILLATION COMPLETE in {time.perf_counter()-t_global:.1f}s | best_score={best_score:.3f} ===")


if __name__ == "__main__":
    main()
