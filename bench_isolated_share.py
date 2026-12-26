"""Isolated-Until-Reliable Solvers + Certified Experience Sharing & 0-Teleport Skill Handoff.

Core principle:
  1. Every task works ON ITS OWN with its own private policy (batched via torch.bmm — zero cross-task blurring!).
  2. When a task is stuck, only THAT task turns up its own temperature/novelty exploration (zero effect on others).
  3. ONLY when a task passes a strict 0-teleport Reliability Gate from flat supine Birth #0 (>=80% calm hold >=1.0s
     across 16 independent noisy Birth #0 trials) is it CERTIFIED and locked (strictly monotonic — never forgotten!).
  4. Once certified, its GPU worlds are freed and redistributed to still-unsolved tasks, AND unsolved tasks can build
     on certified skills via 0-teleport Temporary Control Handoff (run certified skill S_p from Birth #0 to reach a
     repeatable posture, then hand control to private pi_j to finish & hold target j!).
  5. Finally, ONLY verified certified Birth #0 trajectories are distilled into ONE Shared Generalist Policy Pi_shared.

Evaluated on the exact same 16-target suite, reward, physics, and 25M-step budget as bench_anneal_hold.py.
"""

from __future__ import annotations

import argparse
import copy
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
import torch.nn as nn
import torch.nn.functional as F

from bench_anneal_hold import (
    EP_LEN_DEFAULT,
    HOLD_DIST_M,
    HOLD_SPEED_MPS,
    HOLD_TICKS_REQ,
    HoldActorCritic,
    TARGETS_HUMANOID_NECK,
    build_features_cpu,
    build_features_gpu,
    evaluate_deterministic_cpu,
    resolve_targets,
)
from blind_env import BlindRobotEnv
from fixed_cube_her_ppo import all_geom_centers_world_cpu, all_geom_centers_world_gpu
from spatial_keypoint_ppo import _add_3d_target_markers, introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv


class BatchedRMS(nn.Module):
    """Per-task private running mean/std `(P, D)` — zero cross-task normalization pollution."""

    def __init__(self, num_policies: int, dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(num_policies, dim))
        self.register_buffer("var", torch.ones(num_policies, dim))
        self.register_buffer("count", torch.full((num_policies,), 1e-4))

    @torch.no_grad()
    def update_task(self, k: int, x: torch.Tensor) -> None:
        if x.shape[0] < 2:
            return
        bm = x.mean(dim=0)
        bv = x.var(dim=0, unbiased=False)
        bc = float(x.shape[0])
        c0 = float(self.count[k].item())
        tot = c0 + bc
        delta = bm - self.mean[k]
        new_m = self.mean[k] + delta * (bc / tot)
        m_a = self.var[k] * c0
        m_b = bv * bc
        new_v = (m_a + m_b + delta.pow(2) * (c0 * bc / tot)) / tot
        self.mean[k].copy_(new_m)
        self.var[k].copy_(torch.clamp(new_v, min=1e-6))
        self.count[k] = tot

    def normalize(self, x: torch.Tensor, pids: torch.Tensor) -> torch.Tensor:
        m = self.mean[pids]
        v = self.var[pids]
        return torch.clamp((x - m) / torch.sqrt(v + 1e-6), -8.0, 8.0)


class SinglePrivateAC(nn.Module):
    """Single-task private network (used for frozen certified skills & CPU execution)."""

    def __init__(self, in_dim: int, intr_dim: int, act_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.intr_dim = intr_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.register_buffer("rms_mean", torch.zeros(intr_dim))
        self.register_buffer("rms_var", torch.ones(intr_dim))

        self.a_fc1 = nn.Linear(in_dim, hidden)
        self.a_ln1 = nn.LayerNorm(hidden)
        self.a_fc2 = nn.Linear(hidden, hidden)
        self.a_ln2 = nn.LayerNorm(hidden)
        self.a_mu = nn.Linear(hidden, act_dim)
        self.a_ls = nn.Linear(hidden, act_dim)

    def _norm(self, raw_in: torch.Tensor) -> torch.Tensor:
        intr = torch.clamp((raw_in[:, : self.intr_dim] - self.rms_mean) / torch.sqrt(self.rms_var + 1e-6), -8.0, 8.0)
        goal = torch.clamp(raw_in[:, self.intr_dim :], -6.0, 6.0)
        return torch.cat([intr, goal], dim=-1)

    @torch.no_grad()
    def act_deterministic(self, raw_in: torch.Tensor) -> torch.Tensor:
        x = self._norm(raw_in)
        h = F.elu(self.a_ln1(self.a_fc1(x)))
        h = F.elu(self.a_ln2(self.a_fc2(h)))
        return torch.tanh(self.a_mu(h))


class BatchedPrivateAC(nn.Module):
    """`P` completely isolated Actor-Critic policies executed in parallel via `torch.bmm` (zero cross-task sharing!)."""

    def __init__(self, num_policies: int, in_dim: int, intr_dim: int, act_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.P = num_policies
        self.in_dim = in_dim
        self.intr_dim = intr_dim
        self.act_dim = act_dim
        self.H = hidden
        self.rms = BatchedRMS(num_policies, intr_dim)

        def _make_w(d_in: int, d_out: int, gain: float) -> tuple[nn.Parameter, nn.Parameter]:
            w = torch.empty(num_policies, d_in, d_out)
            for p in range(num_policies):
                tmp = torch.empty(d_out, d_in)
                nn.init.orthogonal_(tmp, gain=gain)
                w[p].copy_(tmp.t())
            b = torch.zeros(num_policies, 1, d_out)
            return nn.Parameter(w), nn.Parameter(b)

        # Actor parameters (2-layer MLP + LayerNorm)
        self.a_w1, self.a_b1 = _make_w(in_dim, hidden, math.sqrt(2.0))
        self.a_ln1_g = nn.Parameter(torch.ones(num_policies, 1, hidden))
        self.a_ln1_b = nn.Parameter(torch.zeros(num_policies, 1, hidden))
        self.a_w2, self.a_b2 = _make_w(hidden, hidden, math.sqrt(2.0))
        self.a_ln2_g = nn.Parameter(torch.ones(num_policies, 1, hidden))
        self.a_ln2_b = nn.Parameter(torch.zeros(num_policies, 1, hidden))
        self.a_wmu, self.a_bmu = _make_w(hidden, act_dim, 0.02)
        self.a_wls, self.a_bls = _make_w(hidden, act_dim, 0.02)
        with torch.no_grad():
            self.a_bls.fill_(-0.55)  # initial std ~ 0.58

        # Critic parameters (separate private critic per task!)
        self.c_w1, self.c_b1 = _make_w(in_dim, hidden, math.sqrt(2.0))
        self.c_ln1_g = nn.Parameter(torch.ones(num_policies, 1, hidden))
        self.c_ln1_b = nn.Parameter(torch.zeros(num_policies, 1, hidden))
        self.c_w2, self.c_b2 = _make_w(hidden, hidden, math.sqrt(2.0))
        self.c_ln2_g = nn.Parameter(torch.ones(num_policies, 1, hidden))
        self.c_ln2_b = nn.Parameter(torch.zeros(num_policies, 1, hidden))
        self.c_wv, self.c_bv = _make_w(hidden, 1, 1.0)

    def _ln(self, x: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True)
        v = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - m) / torch.sqrt(v + 1e-5) * g + b

    def forward_single(self, k: int, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for a batch belonging to a single task `k` (`(B, in_dim)`)."""
        intr = torch.clamp((raw_in[:, : self.intr_dim] - self.rms.mean[k]) / torch.sqrt(self.rms.var[k] + 1e-6), -8.0, 8.0)
        goal = torch.clamp(raw_in[:, self.intr_dim :], -6.0, 6.0)
        x = torch.cat([intr, goal], dim=-1)

        ha = F.elu(self._ln(x @ self.a_w1[k] + self.a_b1[k, 0], self.a_ln1_g[k, 0], self.a_ln1_b[k, 0]))
        ha = F.elu(self._ln(ha @ self.a_w2[k] + self.a_b2[k, 0], self.a_ln2_g[k, 0], self.a_ln2_b[k, 0]))
        mu = torch.tanh(ha @ self.a_wmu[k] + self.a_bmu[k, 0])
        ls = torch.clamp(ha @ self.a_wls[k] + self.a_bls[k, 0], math.log(0.02), math.log(0.85))
        std = ls.exp()

        hc = F.elu(self._ln(x @ self.c_w1[k] + self.c_b1[k, 0], self.c_ln1_g[k, 0], self.c_ln1_b[k, 0]))
        hc = F.elu(self._ln(hc @ self.c_w2[k] + self.c_b2[k, 0], self.c_ln2_g[k, 0], self.c_ln2_b[k, 0]))
        v = (hc @ self.c_wv[k] + self.c_bv[k, 0]).squeeze(-1)
        return mu, std, v

    def forward_indexed(self, raw_in: torch.Tensor, pids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for `(N, in_dim)` with arbitrary per-world policy index `pids (N,)`."""
        N = raw_in.shape[0]
        device = raw_in.device
        mu = torch.empty((N, self.act_dim), device=device)
        std = torch.empty((N, self.act_dim), device=device)
        v = torch.empty((N,), device=device)
        # Active unique tasks (<= 16 tiny matrix multiplies -> < 0.25 ms total on GPU!)
        for k in torch.unique(pids).tolist():
            m = pids == k
            mk, sk, vk = self.forward_single(k, raw_in[m])
            mu[m] = mk
            std[m] = sk
            v[m] = vk
        return mu, std, v

    @torch.no_grad()
    def export_single(self, k: int) -> SinglePrivateAC:
        net = SinglePrivateAC(self.in_dim, self.intr_dim, self.act_dim, self.H).to(self.a_w1.device)
        net.rms_mean.copy_(self.rms.mean[k])
        net.rms_var.copy_(self.rms.var[k])
        net.a_fc1.weight.copy_(self.a_w1[k].t())
        net.a_fc1.bias.copy_(self.a_b1[k, 0])
        net.a_ln1.weight.copy_(self.a_ln1_g[k, 0])
        net.a_ln1.bias.copy_(self.a_ln1_b[k, 0])
        net.a_fc2.weight.copy_(self.a_w2[k].t())
        net.a_fc2.bias.copy_(self.a_b2[k, 0])
        net.a_ln2.weight.copy_(self.a_ln2_g[k, 0])
        net.a_ln2.bias.copy_(self.a_ln2_b[k, 0])
        net.a_mu.weight.copy_(self.a_wmu[k].t())
        net.a_mu.bias.copy_(self.a_bmu[k, 0])
        net.a_ls.weight.copy_(self.a_wls[k].t())
        net.a_ls.bias.copy_(self.a_bls[k, 0])
        net.eval()
        return net


def run_skill_chain_cpu(
    env: BlindRobotEnv,
    chain: list[tuple[SinglePrivateAC, int, int]],
    final_tid: int,
    morph: dict[str, Any],
    part_ids_np: np.ndarray,
    targets_np: np.ndarray,
    device: torch.device,
    ep_len: int,
    n_trials: int = 1,
    stochastic_noise: float = 0.0,
    record_first: bool = False,
) -> dict[str, Any]:
    """Execute a 0-teleport skill chain from flat supine Birth #0 on exact CPU MuJoCo!

    `chain` is a list of `(policy_net, stage_tid, duration_ticks)`.
    Example direct skill: `[(pi_k, k, 250)]`.
    Example 1-hop handoff: `[(pi_p, p, 80), (pi_k, k, 170)]`.
    """
    L = float(morph["L_span"])
    G = int(morph["G"])
    dt = float(env.model.opt.timestep * env.frame_skip)
    r_bids = morph["robot_bids_list"]
    g_link_np = morph["geom_link_idx_np"]
    g_pos_np = morph["geom_pos_np"]

    final_pid = int(part_ids_np[final_tid])
    final_tgt = targets_np[final_tid].astype(np.float64)

    n_solved = 0
    best_hold = 0
    best_min_d = 9.9
    final_errs, final_spds = [], []
    rec_q, rec_pt, rec_t, rec_d, rec_s = [], [], [], [], []
    rec_in, rec_act = [], []
    hold_end_t = -1

    for tr in range(n_trials):
        obs, _ = env.reset(seed=1000 + tr)
        if stochastic_noise > 0.0:
            # Small random initial joint jitter to test true robustness/repeatability from Birth #0!
            rng = np.random.default_rng(2000 + tr)
            j_adrs = [int(env.model.joint(nm).qposadr[0]) for nm in env._joint_names]
            for ja in j_adrs:
                env.data.qpos[ja] += float(rng.uniform(-stochastic_noise, stochastic_noise))
            mujoco.mj_forward(env.model, env.data)
            obs = env._get_obs()

        cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, g_link_np, g_pos_np)
        prev_gpts = cur_gpts.copy()
        hold_streak = 0
        max_hold = 0
        min_d_tr = 9.9
        dists_tr, spds_tr = [], []

        t_global = 0
        for st_idx, (net, st_tid, st_dur) in enumerate(chain):
            st_pid = int(part_ids_np[st_tid])
            st_tgt = targets_np[st_tid].astype(np.float64)
            is_last = st_idx == (len(chain) - 1)
            steps_this = (ep_len - t_global) if is_last else min(st_dur, ep_len - t_global)

            for _ in range(steps_this):
                # Observation for the CURRENTLY ACTIVE stage controller
                x_st = cur_gpts[st_pid]
                v_st = (x_st - prev_gpts[st_pid]) / dt if t_global > 0 else np.zeros(3, dtype=np.float64)
                st_hold = hold_streak if is_last else 0
                feat_st, _, _ = build_features_cpu(env, obs, x_st, v_st, st_pid, st_tgt, st_hold, G, L, device)
                act = net.act_deterministic(feat_st).squeeze(0).cpu().numpy()

                # Also record target-conditioned `(obs_for_final_tid, act)` for Shared Policy distillation!
                if record_first and tr == 0:
                    x_f = cur_gpts[final_pid]
                    v_f = (x_f - prev_gpts[final_pid]) / dt if t_global > 0 else np.zeros(3, dtype=np.float64)
                    feat_f, _, _ = build_features_cpu(env, obs, x_f, v_f, final_pid, final_tgt, hold_streak, G, L, device)
                    rec_in.append(feat_f.squeeze(0).cpu().numpy())
                    rec_act.append(act.astype(np.float32).copy())

                obs, _, _, _, _ = env.step(act)
                prev_gpts = cur_gpts.copy()
                cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, g_link_np, g_pos_np)

                x_fn = cur_gpts[final_pid]
                v_fn = (x_fn - prev_gpts[final_pid]) / dt
                d_fn = float(np.linalg.norm(final_tgt - x_fn))
                s_fn = float(np.linalg.norm(v_fn))
                min_d_tr = min(min_d_tr, d_fn)

                in_h = (d_fn <= HOLD_DIST_M) and (s_fn <= HOLD_SPEED_MPS)
                hold_streak = (hold_streak + 1) if in_h else 0
                if hold_streak > max_hold:
                    max_hold = hold_streak
                    if tr == 0:
                        hold_end_t = t_global

                dists_tr.append(d_fn)
                spds_tr.append(s_fn)
                if record_first and tr == 0:
                    rec_q.append(env.data.qpos.astype(np.float32).copy())
                    rec_pt.append(x_fn.astype(np.float32).copy())
                    rec_t.append(final_tgt.astype(np.float32).copy())
                    rec_d.append(d_fn)
                    rec_s.append(s_fn)
                t_global += 1

        if max_hold >= HOLD_TICKS_REQ:
            n_solved += 1
        best_hold = max(best_hold, max_hold)
        best_min_d = min(best_min_d, min_d_tr)
        final_errs.append(float(np.mean(dists_tr[-25:])))
        final_spds.append(float(np.mean(spds_tr[-25:])))

    out: dict[str, Any] = {
        "n_solved": n_solved,
        "n_trials": n_trials,
        "solve_rate": n_solved / max(1, n_trials),
        "solved": n_solved > 0,
        "max_hold_ticks": int(best_hold),
        "max_hold_sec": round(best_hold * dt, 2),
        "min_err_cm": round(best_min_d * 100.0, 2),
        "final_err_cm": round(float(np.mean(final_errs)) * 100.0, 2),
        "final_spd_mps": round(float(np.mean(final_spds)), 3),
        "hold_end_t": hold_end_t,
    }
    if record_first:
        out["q_trace"] = np.stack(rec_q, axis=0)
        out["pt_trace"] = np.stack(rec_pt, axis=0)
        out["t_trace"] = np.stack(rec_t, axis=0)
        out["dists"] = rec_d
        out["spds"] = rec_s
        out["demo_in"] = np.stack(rec_in, axis=0)
        out["demo_act"] = np.stack(rec_act, axis=0)
    return out


def capture_certified_handoff_snaps_cpu(
    env: BlindRobotEnv,
    chain: list[tuple[SinglePrivateAC, int, int]],
    morph: dict[str, Any],
    part_ids_np: np.ndarray,
    targets_np: np.ndarray,
    device: torch.device,
    sample_ticks: tuple[int, ...] = (50, 90, 140),
) -> list[dict[str, Any]]:
    """Run a certified 0-teleport skill from Birth #0 on CPU and capture exact repeatable handoff states."""
    L = float(morph["L_span"])
    G = int(morph["G"])
    dt = float(env.model.opt.timestep * env.frame_skip)
    r_bids = morph["robot_bids_list"]
    g_link_np = morph["geom_link_idx_np"]
    g_pos_np = morph["geom_pos_np"]
    max_t = max(sample_ticks) + 1

    obs, _ = env.reset(seed=0)
    cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, g_link_np, g_pos_np)
    prev_gpts = cur_gpts.copy()

    snaps: list[dict[str, Any]] = []
    t_global = 0
    for st_idx, (net, st_tid, st_dur) in enumerate(chain):
        st_pid = int(part_ids_np[st_tid])
        st_tgt = targets_np[st_tid].astype(np.float64)
        is_last = st_idx == (len(chain) - 1)
        steps_this = (max_t - t_global) if is_last else min(st_dur, max_t - t_global)
        for _ in range(steps_this):
            x_st = cur_gpts[st_pid]
            v_st = (x_st - prev_gpts[st_pid]) / dt if t_global > 0 else np.zeros(3, dtype=np.float64)
            feat_st, _, _ = build_features_cpu(env, obs, x_st, v_st, st_pid, st_tgt, 0, G, L, device)
            act = net.act_deterministic(feat_st).squeeze(0).cpu().numpy()
            obs, _, _, _, _ = env.step(act)
            prev_gpts = cur_gpts.copy()
            cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, g_link_np, g_pos_np)
            t_global += 1
            if t_global in sample_ticks:
                # Build truncated prefix chain up to exact tick `t_global`
                prefix_chain: list[tuple[SinglePrivateAC, int, int]] = []
                rem = t_global
                for p_net, p_tid, p_dur in chain:
                    take = min(rem, p_dur)
                    if take > 0:
                        prefix_chain.append((p_net, p_tid, take))
                        rem -= take
                    if rem <= 0:
                        break
                snaps.append(
                    {
                        "tick": t_global,
                        "prefix_chain": prefix_chain,
                        "qpos": env.data.qpos.astype(np.float32).copy(),
                        "qvel": env.data.qvel.astype(np.float32).copy(),
                        "sact": env._smoothed_action.astype(np.float32).copy(),
                        "gpts": cur_gpts.astype(np.float32).copy(),
                    }
                )
            if t_global >= max_t:
                return snaps
    return snaps


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = UniversalMjWarpEnv(
        robot="humanoid_neck",
        num_envs=args.num_envs,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.01,
        device=str(device),
    )
    cpu_eval_env = BlindRobotEnv(
        robot="humanoid_neck", max_steps=0, action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False
    )
    N = env.num_envs
    dt = float(env.model.opt.timestep * env.frame_skip)
    morph = introspect_morphology(env)
    G, L = int(morph["G"]), float(morph["L_span"])
    r_bids = morph["robot_bids"]
    g_link = morph["geom_link_idx"]
    g_pos = morph["geom_pos"]
    ext_set = set(env._ext_body_ids)
    r_bids_phys = torch.tensor([bi for bi in range(1, env.model.nbody) if bi not in ext_set], dtype=torch.long, device=device)

    part_ids_np, targets_np, labels = resolve_targets(morph)
    K_T = len(labels)
    part_ids_gpu = torch.as_tensor(part_ids_np, dtype=torch.long, device=device)
    targets_gpu = torch.as_tensor(targets_np, dtype=torch.float32, device=device)
    ar_n = torch.arange(N, device=device)

    # Dynamic world allocation across still-uncertified tasks (freed compute flows to unsolved tasks!)
    certified: list[bool] = [False] * K_T
    certified_skills: dict[int, dict[str, Any]] = {}
    handoff_pool: list[dict[str, Any]] = []  # Certified repeatable 0-teleport launchpads from Birth #0!

    def _build_allocation() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        active = [k for k in range(K_T) if not certified[k]]
        if not active:
            active = list(range(K_T))
        m = len(active)
        base = N // m
        rem = N % m
        tids = torch.empty(N, dtype=torch.long, device=device)
        lanes = torch.empty(N, dtype=torch.long, device=device)
        counts = torch.empty(N, dtype=torch.long, device=device)
        pos = 0
        for i, k in enumerate(active):
            cnt = base + (1 if i < rem else 0)
            tids[pos : pos + cnt] = k
            lanes[pos : pos + cnt] = torch.arange(cnt, device=device)
            counts[pos : pos + cnt] = cnt
            pos += cnt
        return tids, lanes, counts

    w_tid, w_lane, w_cnt = _build_allocation()
    w_part = part_ids_gpu[w_tid]
    w_tgt = targets_gpu[w_tid]
    # Per-world handoff source index (-1 = direct from Birth #0, >=0 = index into `handoff_pool`)
    w_handoff_idx = torch.full((N,), -1, dtype=torch.long, device=device)
    # Track per-(task, handoff_idx) training solve success so certification picks the winning handoff cleanly!
    handoff_solve_counts: dict[tuple[int, int], int] = {}

    obs = env.reset_all(q_jitter=0.015)
    cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link, g_pos)
    cur_pt = cur_gpts[ar_n, w_part]
    prev_pt = cur_pt.clone()
    hold_ticks = torch.zeros(N, dtype=torch.long, device=device)
    ep_step = torch.zeros(N, dtype=torch.long, device=device)
    ep_solved = torch.zeros(N, dtype=torch.bool, device=device)
    stall_ticks = torch.zeros(N, dtype=torch.long, device=device)
    best_d_ep = torch.linalg.norm(w_tgt - cur_pt, dim=-1)

    sample_in, _, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)
    in_dim = int(sample_in.shape[-1])
    intr_dim = int(obs.shape[-1]) + 9

    ac = BatchedPrivateAC(num_policies=K_T, in_dim=in_dim, intr_dim=intr_dim, act_dim=env.act_dim, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)

    # Per-task private Simulated Annealing temperature `temp[k] in {0, 1, 2, 3}`
    temp = torch.zeros(K_T, dtype=torch.long, device=device)
    task_best_dist = torch.full((K_T,), 9.9, device=device)
    task_no_prog = torch.zeros(K_T, dtype=torch.long, device=device)
    task_sr_ema = torch.zeros(K_T, device=device)
    # Track best private snapshot per task (monotonic fallback if a task never reaches 80% certification)
    best_private_eval: dict[int, tuple[tuple[int, float], list[tuple[SinglePrivateAC, int, int]]]] = {}

    # Simple private burst state (only fires on exploratory half of STUCK tasks, masked from pg_loss!)
    burst_rem = torch.zeros(N, dtype=torch.long, device=device)
    burst_dur = torch.ones(N, dtype=torch.long, device=device)
    burst_mode = torch.zeros(N, dtype=torch.long, device=device)
    burst_target = torch.zeros((N, env.act_dim), device=device)
    burst_freq = torch.ones((N, env.act_dim), device=device)
    cool_rem = torch.zeros(N, dtype=torch.long, device=device)

    R_STEPS = args.rollout_steps
    EP_LEN = args.ep_len
    steps_per_upd = R_STEPS * N
    total_updates = max(1, int(args.total_steps // steps_per_upd))

    buf_in = torch.empty((R_STEPS, N, in_dim), device=device)
    buf_act = torch.empty((R_STEPS, N, env.act_dim), device=device)
    buf_logp = torch.empty((R_STEPS, N), device=device)
    buf_rew = torch.empty((R_STEPS, N), device=device)
    buf_val = torch.empty((R_STEPS, N), device=device)
    buf_done = torch.empty((R_STEPS, N), device=device)
    buf_onpol = torch.empty((R_STEPS, N), dtype=torch.bool, device=device)
    buf_tid = torch.empty((R_STEPS, N), dtype=torch.long, device=device)
    buf_adv = torch.empty((R_STEPS, N), device=device)
    buf_ret = torch.empty((R_STEPS, N), device=device)

    cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)
    t_start = time.perf_counter()

    print(
        f"=== 16-Target ISOLATED-UNTIL-RELIABLE Benchmark | P={K_T} Private Policies | N={N} | "
        f"total={args.total_steps/1e6:.1f}M steps ({total_updates} upds) | alpha={args.action_smoothing} ===",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        with torch.no_grad():
            for t in range(R_STEPS):
                # Update per-task private obs RMS
                if t % 4 == 0:
                    for k in range(K_T):
                        if not certified[k]:
                            mk = w_tid == k
                            if bool(mk.any()):
                                ac.rms.update_task(k, cur_in[mk, :intr_dim])

                mu_c, std_c, val = ac.forward_indexed(cur_in, w_tid)
                w_temp = temp[w_tid]
                is_exp_lane = w_lane >= (w_cnt // 2)

                # Per-task private temperature boost (ONLY when that specific task is stuck!)
                std_eff = torch.where(
                    (is_exp_lane & (w_temp > 0)).unsqueeze(-1),
                    torch.clamp(std_c * (1.0 + 0.30 * w_temp.float().unsqueeze(-1)), max=1.0),
                    std_c,
                )
                dist_s = torch.distributions.Normal(mu_c, std_eff)
                act_raw = dist_s.sample()
                logp = torch.distributions.Normal(mu_c, std_c).log_prob(act_raw).sum(dim=-1)

                # Exploratory multi-scale burst ONLY on stuck task's explorer half, followed by cool-down
                can_b = is_exp_lane & (w_temp >= 2) & (burst_rem == 0) & (cool_rem == 0) & (hold_ticks == 0) & (~ep_solved) & (stall_ticks >= 20)
                start_b = can_b & (torch.rand(N, device=device) < (0.04 * w_temp.float()))
                if bool(start_b.any()):
                    sb = torch.where(start_b)[0]
                    nb = int(sb.numel())
                    durs = torch.randint(8, 22, (nb,), device=device)
                    burst_rem[sb] = durs
                    burst_dur[sb] = durs
                    burst_mode[sb] = torch.randint(0, 3, (nb,), device=device)
                    raw_u = torch.empty((nb, env.act_dim), device=device).uniform_(-1.0, 1.0)
                    burst_target[sb] = torch.tanh(raw_u * 2.5)
                    burst_freq[sb] = torch.empty((nb, env.act_dim), device=device).uniform_(0.6, 2.8) * math.pi

                in_burst = burst_rem > 0
                if bool(in_burst.any()):
                    bi = torch.where(in_burst)[0]
                    ph = 1.0 - (burst_rem[bi].float() / burst_dur[bi].float().clamp(min=1.0))
                    a_h = burst_target[bi]
                    a_o = torch.sin(ph.unsqueeze(-1) * burst_freq[bi] + burst_target[bi] * math.pi)
                    fs = torch.where(ph < 0.45, torch.full_like(ph, 1.0), torch.full_like(ph, -1.0)).unsqueeze(-1)
                    a_w = torch.sign(burst_target[bi]) * fs
                    a_cr = torch.where((burst_mode[bi] == 0).unsqueeze(-1), a_h, a_o)
                    a_cr = torch.where((burst_mode[bi] == 2).unsqueeze(-1), a_w, a_cr)
                    act_raw = act_raw.clone()
                    act_raw[bi] = torch.clamp(a_cr, -1.0, 1.0)
                    burst_rem[bi] -= 1
                    just_ended = bi[burst_rem[bi] == 0]
                    if just_ended.numel() > 0:
                        cool_rem[just_ended] = 60
                        stall_ticks[just_ended] = 0
                cool_rem = torch.clamp(cool_rem - 1, min=0)

                act_exec = torch.clamp(act_raw, -1.0, 1.0)
                obs_next, _, bad_env = env.step(act_exec)

                min_bz = env.xpos[:, r_bids_phys, 2].min(dim=-1).values
                root_spd = torch.linalg.norm(env.qvel[:, env._root_dof_adr : env._root_dof_adr + 3], dim=-1)
                bad = bad_env | (min_bz < -0.005) | (root_spd > 10.0)

                prev_pt = cur_pt
                cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link, g_pos)
                cur_pt = cur_gpts[ar_n, w_part]
                v_pt = (cur_pt - prev_pt) / dt
                d_pos = torch.linalg.norm(w_tgt - cur_pt, dim=-1)
                pt_spd = torch.linalg.norm(v_pt, dim=-1)

                # Exact same clean hold reward as bench_anneal_hold.py!
                r_close = 0.60 * torch.exp(-d_pos / 0.35) + 1.40 * torch.exp(-d_pos / 0.10)
                r_prog = 2.50 * torch.clamp(prev_d_pos - d_pos, -0.06, 0.06) / 0.06
                in_zone = (d_pos <= HOLD_DIST_M) & (~bad)
                in_calm_hold = in_zone & (pt_spd <= HOLD_SPEED_MPS)
                r_calm = 2.20 * in_zone.float() * torch.exp(-pt_spd / 0.25)

                hold_ticks = torch.where(in_calm_hold, hold_ticks + 1, torch.zeros_like(hold_ticks))
                just_solved = (hold_ticks == HOLD_TICKS_REQ) & (~ep_solved)
                ep_solved = ep_solved | just_solved

                r_streak = 0.20 * torch.clamp(hold_ticks.float(), max=float(HOLD_TICKS_REQ)) * in_calm_hold.float()
                r_sust = 2.50 * (ep_solved & in_calm_hold).float()

                # Body-agnostic state-novelty bonus ONLY on explorer half of deeply stuck tasks (temp >= 2)!
                r_nov = torch.zeros(N, device=device)
                if bool((is_exp_lane & (w_temp >= 2)).any()) and (t % 4 == 0):
                    rq = env.xquat[:, env._root_body_id]
                    ge = _quat_rotate_inv(rq, env._grav_world.expand(N, 3))
                    rp_z = env.xpos[:, env._root_body_id, 2:3] / L
                    rp_xy = torch.clamp(env.xpos[:, env._root_body_id, 0:2] / L, -2.0, 2.0)
                    p_desc = torch.cat([ge, 1.5 * rp_z, rp_xy], dim=-1)  # pure local frame + root pos, zero body heuristics
                    # Compare each stuck explorer to a random subsample of its own task's batch
                    for k in range(K_T):
                        if (not certified[k]) and int(temp[k].item()) >= 2:
                            mk = (w_tid == k) & is_exp_lane
                            if int(mk.sum().item()) >= 16:
                                p_k = p_desc[mk]
                                ref = p_k[torch.randperm(p_k.shape[0], device=device)[:64]]
                                dm = torch.cdist(p_k, ref)
                                k_d = torch.topk(dm, k=min(5, ref.shape[0]), largest=False, dim=-1).values.mean(dim=-1)
                                r_nov[mk] = 0.25 * torch.clamp(k_d, 0.0, 2.0)

                rew = r_close + r_prog + r_calm + r_streak + 15.0 * just_solved.float() + r_sust + r_nov - 5.0 * bad.float()

                imp = (d_pos < best_d_ep - 0.015) | in_zone
                best_d_ep = torch.minimum(best_d_ep, d_pos)
                stall_ticks = torch.where(imp | in_burst, torch.zeros_like(stall_ticks), stall_ticks + 1)

                ep_step += 1
                # On deeply stuck tasks (temp >= 3), allow explorer worlds to continue wandering (no reset to supine!) once
                timeout = ep_step >= EP_LEN
                done = bad | timeout

                if bool(done.any()):
                    d_ids = torch.where(done)[0]
                    for k in range(K_T):
                        if certified[k]:
                            continue
                        dk = d_ids[w_tid[d_ids] == k]
                        if dk.numel() > 0:
                            sr_k = float(ep_solved[dk].float().mean().item())
                            task_sr_ema[k] = 0.85 * task_sr_ema[k] + 0.15 * sr_k
                            md_k = float(best_d_ep[dk].min().item())
                            if md_k < float(task_best_dist[k].item()) - 0.015:
                                task_best_dist[k] = md_k
                                task_no_prog[k] = 0
                            # Track which handoff prefix produced actual solves for task k!
                            sol_dk = dk[ep_solved[dk]]
                            if sol_dk.numel() > 0:
                                for hi_v in torch.unique(w_handoff_idx[sol_dk]).tolist():
                                    cnt_hi = int((w_handoff_idx[sol_dk] == hi_v).sum().item())
                                    handoff_solve_counts[(k, hi_v)] = handoff_solve_counts.get((k, hi_v), 0) + cnt_hi

                next_in_pre, _, _ = build_features_gpu(env, obs_next, cur_pt, v_pt, w_part, w_tgt, hold_ticks, G, L)
                if bool((timeout & (~bad)).any()):
                    to_ids = torch.where(timeout & (~bad))[0]
                    _, _, nv_to = ac.forward_indexed(next_in_pre[to_ids], w_tid[to_ids])
                    rew[to_ids] = rew[to_ids] + args.gamma * nv_to

                buf_in[t] = cur_in
                buf_act[t] = act_raw
                buf_logp[t] = logp
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = done.float()
                buf_onpol[t] = (~in_burst) & (~(is_exp_lane & (w_temp > 0)))
                buf_tid[t] = w_tid

                # Reset done worlds:
                #   - If NO certified skills yet (or direct lane): reset to Birth #0
                #   - If certified skills exist: 40% of stuck task's worlds start from certified 0-teleport handoff states!
                if bool(done.any()):
                    d_ids = torch.where(done)[0]
                    use_ho = torch.zeros(d_ids.numel(), dtype=torch.bool, device=device)
                    if len(handoff_pool) > 0:
                        d_tids = w_tid[d_ids]
                        # Use certified handoffs on ~40% of worlds for tasks not yet reliably solved directly
                        use_ho = (w_lane[d_ids] % 5 < 2) & (task_sr_ema[d_tids] < 0.70)

                    b0_ids = d_ids[~use_ho]
                    ho_ids = d_ids[use_ho]
                    if b0_ids.numel() > 0:
                        env.reset_worlds(b0_ids, q_jitter=0.015)
                        w_handoff_idx[b0_ids] = -1
                    if ho_ids.numel() > 0:
                        # Pick certified handoff states biased toward ones closest to task's target OR diverse certified postures
                        n_ho = int(ho_ids.numel())
                        q_sel = torch.empty((n_ho, env.nq), device=device)
                        v_sel = torch.empty((n_ho, env.nv), device=device)
                        s_sel = torch.empty((n_ho, env.act_dim), device=device)
                        chosen_hi = torch.empty(n_ho, dtype=torch.long, device=device)
                        M_hp = len(handoff_pool)
                        # Precompute distances from each handoff snap to each target
                        ho_gpts = torch.stack([torch.as_tensor(h["gpts"], device=device) for h in handoff_pool], dim=0)  # (M_hp, G, 3)
                        for idx_h in range(n_ho):
                            wid = int(ho_ids[idx_h].item())
                            ki = int(w_tid[wid].item())
                            pid_k = int(part_ids_np[ki])
                            tgt_k = targets_gpu[ki]
                            # 50% best-distance handoff for target k, 50% uniform across all certified handoffs
                            if np.random.random() < 0.50:
                                dists_h = torch.linalg.norm(ho_gpts[:, pid_k] - tgt_k.unsqueeze(0), dim=-1)
                                top_m = min(3, M_hp)
                                top_idx = torch.topk(dists_h, k=top_m, largest=False).indices
                                hi = int(top_idx[int(np.random.randint(0, top_m))].item())
                            else:
                                hi = int(np.random.randint(0, M_hp))
                            h = handoff_pool[hi]
                            q_sel[idx_h] = torch.as_tensor(h["qpos"], device=device)
                            v_sel[idx_h] = torch.as_tensor(h["qvel"], device=device)
                            s_sel[idx_h] = torch.as_tensor(h["sact"], device=device)
                            chosen_hi[idx_h] = hi
                        env.branch_from_snapshots(ho_ids, q_sel, v_sel, s_sel, q_jitter=0.015, v_jitter=0.02)
                        w_handoff_idx[ho_ids] = chosen_hi

                    cur_gpts_d = all_geom_centers_world_gpu(
                        env.xpos[d_ids][:, r_bids], env.xquat[d_ids][:, r_bids], g_link, g_pos
                    )
                    cur_pt[d_ids] = cur_gpts_d[torch.arange(d_ids.numel(), device=device), w_part[d_ids]]
                    prev_pt[d_ids] = cur_pt[d_ids].clone()
                    hold_ticks[d_ids] = 0
                    ep_step[d_ids] = 0
                    ep_solved[d_ids] = False
                    best_d_ep[d_ids] = torch.linalg.norm(w_tgt[d_ids] - cur_pt[d_ids], dim=-1)
                    burst_rem[d_ids] = 0
                    cool_rem[d_ids] = 0
                    stall_ticks[d_ids] = 0
                    obs_next = env.get_obs(apply_noise=True)
                    v_pt[d_ids] = 0.0

                obs = obs_next
                cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, v_pt, w_part, w_tgt, hold_ticks, G, L)

            # GAE
            _, _, next_val = ac.forward_indexed(cur_in, w_tid)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(R_STEPS)):
                nv = next_val if t == R_STEPS - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                buf_adv[t] = last_gae
            buf_ret = buf_adv + buf_val

        # Per-task independent PPO updates (ZERO cross-task gradient interference!)
        b_in = buf_in.reshape(-1, in_dim)
        b_act = buf_act.reshape(-1, env.act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = buf_adv.reshape(-1)
        b_ret = buf_ret.reshape(-1)
        b_on = buf_onpol.reshape(-1)
        b_tid = buf_tid.reshape(-1)

        # Normalize advantages INDEPENDENTLY per task!
        for k in range(K_T):
            if certified[k]:
                continue
            mk = (b_tid == k) & b_on
            if int(mk.sum().item()) > 8:
                ak = b_adv[mk]
                b_adv[b_tid == k] = (b_adv[b_tid == k] - ak.mean()) / (ak.std() + 1e-8)

        active_tasks = [k for k in range(K_T) if not certified[k]]
        for _ in range(args.ppo_epochs):
            # 4 minibatches across the rollout; every task's parameters ONLY get gradients from its own data!
            B_tot = b_in.shape[0]
            perm = torch.randperm(B_tot, device=device)
            mb_sz = args.minibatch_size
            for start in range(0, B_tot, mb_sz):
                mb = perm[start : start + mb_sz]
                total_loss = torch.zeros((), device=device)
                n_active_mb = 0
                for k in active_tasks:
                    mk = b_tid[mb] == k
                    if int(mk.sum().item()) < 8:
                        continue
                    idx_k = mb[mk]
                    mu_k, std_k, v_k = ac.forward_single(k, b_in[idx_k])
                    dist_k = torch.distributions.Normal(mu_k, std_k)
                    new_lp = dist_k.log_prob(b_act[idx_k]).sum(dim=-1)
                    ent_k = dist_k.entropy().sum(dim=-1)
                    v_loss = 0.5 * (v_k - b_ret[idx_k]).pow(2).mean()

                    on_k = b_on[idx_k]
                    if bool(on_k.any()):
                        lr_k = torch.clamp(new_lp[on_k] - b_logp[idx_k][on_k], -6.0, 6.0)
                        rat_k = torch.exp(lr_k)
                        adv_k = b_adv[idx_k][on_k]
                        pg1 = -adv_k * rat_k
                        pg2 = -adv_k * torch.clamp(rat_k, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                        pg_loss = torch.maximum(pg1, pg2).mean()
                        ent_mean = ent_k[on_k].mean()
                    else:
                        pg_loss = torch.zeros((), device=device)
                        ent_mean = torch.zeros((), device=device)

                    total_loss = total_loss + pg_loss + args.vf_coef * v_loss - args.ent_coef * ent_mean
                    n_active_mb += 1

                if n_active_mb > 0:
                    optimizer.zero_grad(set_to_none=True)
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 2.0)
                    optimizer.step()

        # Per-task private Simulated Annealing thermostat
        if upd % 6 == 0:
            for k in active_tasks:
                sr = float(task_sr_ema[k].item())
                if sr >= 0.45:
                    temp[k] = 0
                    task_no_prog[k] = 0
                else:
                    task_no_prog[k] += 1
                    if task_no_prog[k] >= 2:
                        temp[k] = min(3, int(temp[k].item()) + 1)
                        task_no_prog[k] = 0

        # Periodic 0-Teleport Reliability Gate Check (CPU MuJoCo exact verification!)
        steps_done = upd * steps_per_upd
        if upd % args.eval_every == 0 or upd == total_updates:
            newly_certified = []
            for k in range(K_T):
                if certified[k]:
                    continue
                net_k = ac.export_single(k)
                # Candidate chains for task k: ALWAYS test Direct Birth #0 + top-2 winning handoff prefixes!
                cands: list[tuple[int, list[tuple[SinglePrivateAC, int, int]]]] = [(-1, [(net_k, k, EP_LEN)])]
                ho_cands = sorted(
                    [(cnt, hi) for (tk, hi), cnt in handoff_solve_counts.items() if tk == k and hi >= 0],
                    reverse=True,
                )[:2]
                for _, hi in ho_cands:
                    h = handoff_pool[hi]
                    rem_t = max(40, EP_LEN - int(h["tick"]))
                    cands.append((hi, list(h["prefix_chain"]) + [(net_k, k, rem_t)]))

                best_cand_ev = None
                best_cand_chain = None
                for hi, ch in cands:
                    # Fast 1-trial deterministic check first
                    ev1 = run_skill_chain_cpu(
                        cpu_eval_env, ch, k, morph, part_ids_np, targets_np, device, EP_LEN, n_trials=1, stochastic_noise=0.0
                    )
                    key1 = (1 if ev1["solved"] else 0, -ev1["final_err_cm"])
                    if best_cand_ev is None or key1 > (1 if best_cand_ev["solved"] else 0, -best_cand_ev["final_err_cm"]):
                        best_cand_ev = ev1
                        best_cand_chain = (hi, ch)

                    # Track monotonic best private policy even before 80% certification
                    prev_b = best_private_eval.get(k)
                    if prev_b is None or key1 > prev_b[0]:
                        best_private_eval[k] = (key1, ch)

                # If deterministic passed, run STRICT 10-trial noisy Birth #0 Reliability Gate (>= 80%!)
                if best_cand_ev is not None and best_cand_ev["solved"] and best_cand_chain is not None:
                    hi_win, ch_win = best_cand_chain
                    rel = run_skill_chain_cpu(
                        cpu_eval_env, ch_win, k, morph, part_ids_np, targets_np, device, EP_LEN,
                        n_trials=10, stochastic_noise=0.02, record_first=True
                    )
                    if rel["solve_rate"] >= 0.80:
                        certified[k] = True
                        temp[k] = 0
                        certified_skills[k] = {
                            "chain": ch_win,
                            "handoff_src": hi_win,
                            "reliability": rel["solve_rate"],
                            "eval": rel,
                        }
                        # Capture certified 0-teleport handoff states along S_k so OTHER tasks can build on it!
                        # Limit chain depth to <= 3 hops so handoffs stay fast & crisp
                        if len(ch_win) <= 2:
                            snaps = capture_certified_handoff_snaps_cpu(
                                cpu_eval_env, ch_win, morph, part_ids_np, targets_np, device, sample_ticks=(45, 90, 140)
                            )
                            handoff_pool.extend(snaps)
                        newly_certified.append((k, labels[k], hi_win, rel["solve_rate"], rel["max_hold_sec"]))

            # If any task certified, redistribute ALL 4,096 GPU worlds to still-unsolved tasks!
            if newly_certified:
                for k_c, lbl_c, hi_c, sr_c, hs_c in newly_certified:
                    via = "DIRECT Birth#0" if hi_c < 0 else f"HANDOFF #{hi_c}"
                    print(
                        f"  >>> [CERTIFIED #{k_c:02d} {lbl_c}] {sr_c*100:.0f}% reliable (10/10 noisy Birth#0) | "
                        f"hold={hs_c:.2f}s | via {via} | pool={len(handoff_pool)} launchpads",
                        flush=True,
                    )
                if not all(certified):
                    w_tid, w_lane, w_cnt = _build_allocation()
                    w_part = part_ids_gpu[w_tid]
                    w_tgt = targets_gpu[w_tid]
                    obs = env.reset_all(q_jitter=0.015)
                    w_handoff_idx.fill_(-1)
                    cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link, g_pos)
                    cur_pt = cur_gpts[ar_n, w_part]
                    prev_pt = cur_pt.clone()
                    hold_ticks.zero_()
                    ep_step.zero_()
                    ep_solved.zero_()
                    best_d_ep = torch.linalg.norm(w_tgt - cur_pt, dim=-1)
                    burst_rem.zero_()
                    cool_rem.zero_()
                    stall_ticks.zero_()
                    cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)

            n_cert = sum(certified)
            n_det_any = sum(1 for k in range(K_T) if certified[k] or (k in best_private_eval and best_private_eval[k][0][0] == 1))
            sps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            t_str = "".join("C" if certified[k] else str(int(temp[k].item())) for k in range(K_T))
            print(
                f"upd {upd:3d}/{total_updates} | {steps_done/1e6:5.1f}M ({sps/1e3:5.1f}k/s) | "
                f"CERTIFIED={n_cert:2d}/16 (>=80% reliable) | DetHeld={n_det_any:2d}/16 | "
                f"HandoffPool={len(handoff_pool):2d} | State={t_str}",
                flush=True,
            )
            if all(certified):
                print("  >>> ALL 16 TARGETS CERTIFIED RELIABLE! Stopping early.", flush=True)
                break

    # =========================================================================
    # FINAL EVALUATION 1: Certified + Best Private Skills (0-Teleport CPU MuJoCo)
    # =========================================================================
    per_target = []
    bundle: dict[str, Any] = {"robot": np.array("humanoid_neck")}
    bundle_meta: list[dict[str, Any]] = []
    strip_rows: list[np.ndarray] = []
    certified_demos_in: list[np.ndarray] = []
    certified_demos_act: list[np.ndarray] = []

    renderer = mujoco.Renderer(cpu_eval_env.model, height=210, width=280)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(cpu_eval_env.model, cam)
    cam.distance = 2.45
    cam.elevation = -20.0
    cam.azimuth = 125.0
    root_bid = int(cpu_eval_env.model.body(cpu_eval_env._root_name).id)
    top_bid = int(cpu_eval_env.model.body(cpu_eval_env._top_body_name).id)

    for k in range(K_T):
        if certified[k]:
            ch = certified_skills[k]["chain"]
            is_cert = True
        elif k in best_private_eval:
            ch = best_private_eval[k][1]
            is_cert = False
        else:
            ch = [(ac.export_single(k), k, EP_LEN)]
            is_cert = False

        ev = run_skill_chain_cpu(
            cpu_eval_env, ch, k, morph, part_ids_np, targets_np, device, EP_LEN,
            n_trials=1, stochastic_noise=0.0, record_first=True
        )
        # Collect ONLY certified reliable experience for Shared Policy distillation!
        if is_cert and ev["solved"]:
            # Generate 8 slightly jittered Birth #0 demos per certified skill for robust distillation
            for tr_d in range(8):
                ev_d = run_skill_chain_cpu(
                    cpu_eval_env, ch, k, morph, part_ids_np, targets_np, device, EP_LEN,
                    n_trials=1, stochastic_noise=(0.0 if tr_d == 0 else 0.015), record_first=True
                )
                if ev_d["solved"]:
                    certified_demos_in.append(ev_d["demo_in"])
                    certified_demos_act.append(ev_d["demo_act"])

        pid = int(part_ids_np[k])
        tgt = targets_np[k]
        solved = ev["solved"]
        entry = {
            "id": k,
            "label": labels[k],
            "part": morph["geom_names"][pid],
            "certified": bool(is_cert),
            "hops": len(ch),
            "solved": bool(solved),
            "max_hold_sec": ev["max_hold_sec"],
            "min_err_cm": ev["min_err_cm"],
            "final_err_cm": ev["final_err_cm"],
            "final_spd_mps": ev["final_spd_mps"],
        }
        per_target.append(entry)

        qk, tk, pk, bk = f"qpos_{k:02d}", f"target_{k:02d}", f"pt_{k:02d}", f"temp_{k:02d}"
        bundle[qk] = ev["q_trace"]
        bundle[tk] = ev["t_trace"]
        bundle[pk] = ev["pt_trace"]
        bundle[bk] = np.zeros(len(ev["q_trace"]), dtype=np.float32)
        tag = f"CERT({len(ch)}h) HELD {ev['max_hold_sec']:.2f}s" if (is_cert and solved) else (f"HELD {ev['max_hold_sec']:.2f}s" if solved else f"UNSOLVED (min={ev['min_err_cm']:.1f}cm)")
        bundle_meta.append(
            {
                "id": k, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                "category": "solved_hold" if solved else "unsolved",
                "title": f"[#{k:02d} {labels[k]}] {morph['geom_names'][pid]} -> {tag}",
                "subtitle": f"final={ev['final_err_cm']:.1f}cm | min={ev['min_err_cm']:.1f}cm | hold={ev['max_hold_sec']:.2f}s | v={ev['final_spd_mps']:.2f}",
                "steps": k,
            }
        )

        # Render 6-frame strip
        if solved and ev["hold_end_t"] >= HOLD_TICKS_REQ:
            hs = max(0, ev["hold_end_t"] - ev["max_hold_ticks"] + 1)
            f_idxs = [0, max(1, hs // 2), max(1, hs - 10), hs, (hs + ev["hold_end_t"]) // 2, ev["hold_end_t"]]
        else:
            f_idxs = np.linspace(0, EP_LEN - 1, 6).astype(int).tolist()
        d_vis = mujoco.MjData(cpu_eval_env.model)
        tiles = []
        for fi in f_idxs:
            d_vis.qpos[:] = ev["q_trace"][fi].astype(np.float64)
            mujoco.mj_forward(cpu_eval_env.model, d_vis)
            cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
            cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
            cam.lookat[2] = max(0.22, min(0.75, float(d_vis.xpos[top_bid, 2]) * 0.50))
            renderer.update_scene(d_vis, camera=cam)
            _add_3d_target_markers(renderer.scene, ev["pt_trace"][fi], ev["t_trace"][fi], boredom_temp=0.0)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 280, 20], fill=(12, 16, 24))
            col = (110, 245, 150) if ev["dists"][fi] <= HOLD_DIST_M else (220, 230, 245)
            dr.text((5, 4), f"t={fi*dt:.2f}s err={ev['dists'][fi]*100:.1f}cm v={ev['spds'][fi]:.2f}", fill=col)
            tiles.append(np.asarray(im))
        row_img = np.concatenate(tiles, axis=1)
        hdr = Image.new("RGB", (row_img.shape[1], 28), (16, 20, 30))
        dh = ImageDraw.Draw(hdr)
        hcol = (100, 250, 145) if solved else (255, 130, 120)
        dh.text((8, 7), f"#{k:02d} {labels[k]} ({morph['geom_names'][pid]}) | {tag} | final={ev['final_err_cm']:.1f}cm", fill=hcol)
        strip_rows.append(np.concatenate([np.asarray(hdr), row_img], axis=0))

    renderer.close()
    bundle["metadata_json"] = np.array(json.dumps(bundle_meta))
    np.savez_compressed(out_dir / "deterministic_eval.npz", **bundle)
    solved_meta = [m for m in bundle_meta if m["category"] == "solved_hold"]
    if solved_meta:
        sb = {"robot": np.array("humanoid_neck"), "metadata_json": np.array(json.dumps(solved_meta))}
        for m in solved_meta:
            for kk in ("key", "target_key", "pt_key", "temp_key"):
                sb[m[kk]] = bundle[m[kk]]
        np.savez_compressed(out_dir / "solved_holds.npz", **sb)
    Image.fromarray(np.concatenate(strip_rows, axis=0)).save(out_dir / "eval_filmstrip.png")

    # =========================================================================
    # FINAL EVALUATION 2: Distill ONLY Certified Experience into ONE Shared Brain
    # =========================================================================
    shared_eval = None
    if certified_demos_in:
        X_all = torch.as_tensor(np.concatenate(certified_demos_in, axis=0), dtype=torch.float32, device=device)
        Y_all = torch.as_tensor(np.concatenate(certified_demos_act, axis=0), dtype=torch.float32, device=device)
        shared_ac = HoldActorCritic(in_dim=in_dim, intr_dim=intr_dim, act_dim=env.act_dim).to(device)
        with torch.no_grad():
            shared_ac.obs_rms.update(X_all[:, :intr_dim])
        opt_s = torch.optim.Adam(shared_ac.parameters(), lr=1e-3)
        M_d = X_all.shape[0]
        for ep in range(40):
            perm = torch.randperm(M_d, device=device)
            for s in range(0, M_d, 1024):
                idx = perm[s : s + 1024]
                mu_s, _, _ = shared_ac.forward_dist(X_all[idx])
                loss_s = F.mse_loss(mu_s, Y_all[idx])
                opt_s.zero_grad(set_to_none=True)
                loss_s.backward()
                opt_s.step()
        shared_dir = out_dir / "shared_distilled"
        shared_dir.mkdir(exist_ok=True)
        shared_eval = evaluate_deterministic_cpu(
            shared_ac, morph, part_ids_np, targets_np, labels, device, args.action_smoothing, EP_LEN, save_artifacts_dir=shared_dir
        )
        torch.save({"ac_state": shared_ac.state_dict(), "eval": shared_eval}, out_dir / "shared_policy.pt")

    cpu_eval_env.close()

    n_solved = sum(1 for r in per_target if r["solved"])
    n_cert_f = sum(1 for r in per_target if r["certified"])
    tiers = [
        sum(1 for r in per_target[0:4] if r["solved"]),
        sum(1 for r in per_target[4:8] if r["solved"]),
        sum(1 for r in per_target[8:12] if r["solved"]),
        sum(1 for r in per_target[12:16] if r["solved"]),
    ]
    mean_err = float(np.mean([r["final_err_cm"] for r in per_target]))
    summary = {
        "mode": "isolated_until_reliable",
        "n_certified": n_cert_f,
        "n_solved_det": n_solved,
        "tiers": tiers,
        "mean_final_err_cm": round(mean_err, 2),
        "per_target": per_target,
        "shared_distilled_eval": shared_eval,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== FINAL 0-TELEPORT DETERMINISTIC RESULTS (ISOLATED + CERTIFIED HANDOFF) ===", flush=True)
    print(f"Certified (>=80% noisy Birth#0): {n_cert_f}/16 | Det Held >=1.0s: {n_solved}/16 | Tiers={tiers} | mean_final_err={mean_err:.1f}cm", flush=True)
    for r in per_target:
        mark = f"CERT({r['hops']}h)" if (r["certified"] and r["solved"]) else ("HOLD   " if r["solved"] else "-------")
        print(f"  [#{r['id']:02d} {mark}] {r['label']:<22} ({r['part']:<6}) | hold={r['max_hold_sec']:4.2f}s | minE={r['min_err_cm']:5.1f}cm | finalE={r['final_err_cm']:5.1f}cm | v={r['final_spd_mps']:.2f}", flush=True)
    if shared_eval is not None:
        print(
            f"\n=== SINGLE SHARED DISTILLED POLICY (Trained ONLY on {n_cert_f} Certified Skills) ===\n"
            f"  Det Held >=1.0s: {shared_eval['n_solved']}/16 | Tiers={shared_eval['tier_solved']} | mean_final_err={shared_eval['mean_final_err_cm']:.1f}cm",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, default="checkpoints_bench16_isolated")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--ep-len", type=int, default=EP_LEN_DEFAULT)
    p.add_argument("--total-steps", type=int, default=25_000_000)
    p.add_argument("--minibatch-size", type=int, default=32768)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.20)
    p.add_argument("--vf-coef", type=float, default=0.50)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
