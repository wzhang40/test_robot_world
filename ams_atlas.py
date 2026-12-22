"""Scale-Free Contraction-Hierarchy & Adaptive Multilevel Splitting Atlas Builder (`ams_atlas.py`).

Addresses four foundational principles with minimal magic numbers and zero physics-specific rewards:
  1. Intrinsic 1-Step Self-Normalization & Von Holst Action-Echo Subtraction:
     All distances are measured in units of the median 1-step random-action exafferent change `sigma_1`,
     automatically downweighting self-commanded servo-echo wires (`modality_slices=None`).
  2. Three Domain-Agnostic Exploration Modes:
     - `--mode ams`             : Pure forward Adaptive Multilevel Splitting (AMS) from Origin + discovered hubs.
     - `--mode global_hybrid`   : Non-penetrating Valid-State Seeding + Falling-Cat Contraction CEM + Origin Bridge-MPPI.
     - `--mode kinodynamic_prm` : Unified Static Markovian Error-Ball Graph (retaining both stationary funnels and
                                  `velocity != 0` moving balls via 2-tick Takens delay coordinates) + Dissipative
                                  Manifold Collapse + GPU-Batched `k`-NN Directed Steering Percolation + Recursive
                                  Round-Trip Commute `k`-Medoids Hierarchy & Post-Hoc Cycle Queries.
  3. Scale-Free Quantile Contraction Hierarchy (`Layer 0 -> ... -> Layer L` Top Concepts):
     Collapses passive random-walk basins and promotes Hourglass Hubs (`In-Funnel x Out-Cone x ActiveLeverage`)
     by fixed quantile compression (`1/3` per layer) until `<= 8` Top-Level Concepts remain.
  4. Multi-Criteria APSP & Macro-Scale "Trick" Discovery:
     Stores `(time, effort, risk, macro_kl_precision, peak_excursion)` per edge so any non-negative user
     cost `w(e)` can query shortest paths in milliseconds, and ranks genuine Tricks by
     `MacroBasinKL * PeakMacroExcursion * LandingHold` (preventing micro-bullseye floor twitching).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from blind_env import BlindRobotEnv
from open_ended_mpc import knots_to_horizon, sample_sparse_causal_mask, symlog
from train import RunningMeanStd
from universal_gpu_env import UniversalMjWarpEnv


# ----------------------------------------------------------------------
# 1. Scale-Free Exafferent Metric (Units = 1 Typical Random Micro-Step)
# ----------------------------------------------------------------------

class ScaleFreeExafferentMetric:
    """Wire-permutation-invariant Von Holst efference-subtracted distance in 1-step random units."""

    def __init__(self, obs_dim: int, act_dim: int, device: torch.device) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        self.rms = RunningMeanStd(shape=(obs_dim,))
        self.weights = torch.ones(obs_dim, dtype=torch.float32, device=device)
        self._has_weights = False
        self.sigma_1 = 1.0
        self._k_top = max(2, obs_dim // 4)

    def _rms_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        m = torch.as_tensor(self.rms.mean, dtype=torch.float32, device=self.device).unsqueeze(0)
        s = torch.sqrt(torch.as_tensor(self.rms.var, dtype=torch.float32, device=self.device) + 1e-6).unsqueeze(0)
        return m, s

    def encode_obs(self, obs_raw: torch.Tensor) -> torch.Tensor:
        m, s = self._rms_tensors()
        while m.ndim < obs_raw.ndim:
            m = m.unsqueeze(1)
            s = s.unsqueeze(1)
        return symlog(torch.clamp((obs_raw.float() - m) / s, -10.0, 10.0))

    @torch.no_grad()
    def calibrate_and_update(
        self,
        obs_seq_raw: torch.Tensor,  # (B, T, D_o)
        act_seq: torch.Tensor,      # (B, T, A)
        is_random_walk: bool = False,
        update_rms: bool = True,
    ) -> None:
        B, T, D_o = obs_seq_raw.shape
        if update_rms:
            flat_np = np.nan_to_num(
                obs_seq_raw[::2].detach().cpu().numpy().reshape(-1, D_o), nan=0.0, posinf=0.0, neginf=0.0
            )
            self.rms.update(flat_np)

        if T >= 8:
            # Multi-timescale exponential motor traces strip slow free-air servo joint tracking (`R^2 -> 0.96`)!
            ema4 = torch.zeros_like(act_seq)
            ema10 = torch.zeros_like(act_seq)
            cur4 = act_seq[:, 0]
            cur10 = act_seq[:, 0]
            for ti in range(T):
                cur4 = 0.60 * cur4 + 0.40 * act_seq[:, ti]
                cur10 = 0.82 * cur10 + 0.18 * act_seq[:, ti]
                ema4[:, ti] = cur4
                ema10[:, ti] = cur10

            o_sym = self.encode_obs(obs_seq_raw[:, 5:]).reshape(-1, D_o)
            ac = act_seq[:, 5:].reshape(-1, self.act_dim)
            ap = act_seq[:, 4:-1].reshape(-1, self.act_dim)
            e4 = ema4[:, 5:].reshape(-1, self.act_dim)
            e10 = ema10[:, 5:].reshape(-1, self.act_dim)

            M = o_sym.shape[0]
            ones = torch.ones((M, 1), dtype=torch.float32, device=self.device)
            X = torch.cat([ones, ac, ap, ac - ap, e4, e10], dim=-1)
            valid = torch.isfinite(o_sym).all(dim=-1) & torch.isfinite(X).all(dim=-1)
            if int(valid.sum().item()) >= 128:
                Xv = X[valid]
                Yv = o_sym[valid]
                reg = 8.0 * torch.eye(Xv.shape[1], dtype=torch.float32, device=self.device)
                reg[0, 0] = 1e-3
                try:
                    W = torch.linalg.solve(Xv.T @ Xv + reg, Xv.T @ Yv)
                except RuntimeError:
                    W = torch.linalg.lstsq(Xv, Yv).solution
                pred = Xv @ W
                var_res = (Yv - pred).var(dim=0)
                var_tot = Yv.var(dim=0)
                r2 = torch.where(
                    var_tot > 1e-3,
                    torch.clamp(1.0 - var_res / (var_tot + 1e-4), 0.0, 0.985),
                    torch.full_like(var_tot, 0.92),
                )
                raw_w = torch.pow(1.0 - r2, 2.2) + 0.015
                new_w = raw_w / torch.clamp(raw_w.mean(), min=1e-4)
                if not self._has_weights:
                    self.weights.copy_(new_w)
                    self._has_weights = True
                else:
                    self.weights.mul_(0.50).add_(0.50 * new_w)

        if is_random_walk and T >= 4:
            o_end = self.encode_obs(obs_seq_raw[:, -1])
            sub = o_end[torch.randperm(B, device=self.device)[: min(128, B)]]
            dp = self._raw_dist_matrix(sub, sub)
            nz = dp[dp > 1e-4]
            if nz.numel() > 16:
                # Scale-free unit: median pair of distinct states = 10.0 units (so r_ball ~ 1.8 is ~18% of diameter, never 45%!)
                target_s = float(torch.median(nz).item()) / 10.0
                if target_s > 1e-4:
                    self.sigma_1 = target_s if self.sigma_1 == 1.0 else (0.5 * self.sigma_1 + 0.5 * target_s)

    def _raw_paired(self, oa: torch.Tensor, ob: torch.Tensor) -> torch.Tensor:
        diff = (oa.float() - ob.float()).abs() * self.weights.unsqueeze(0)
        top_d = torch.topk(diff, k=self._k_top, dim=-1).values.mean(dim=-1)
        return 0.5 * diff.mean(dim=-1) + 0.5 * top_d

    def _raw_dist_matrix(self, rows_sym: torch.Tensor, cols_sym: torch.Tensor) -> torch.Tensor:
        w = self.weights.view(1, 1, -1)
        diff = (rows_sym.float().unsqueeze(1) - cols_sym.float().unsqueeze(0)).abs() * w
        top_d = torch.topk(diff, k=self._k_top, dim=-1).values.mean(dim=-1)
        return 0.5 * diff.mean(dim=-1) + 0.5 * top_d

    def paired_dist(self, oa_sym: torch.Tensor, ob_sym: torch.Tensor) -> torch.Tensor:
        return self._raw_paired(oa_sym, ob_sym) / max(self.sigma_1, 1e-4)

    def dist_matrix(self, rows_sym: torch.Tensor, cols_sym: torch.Tensor) -> torch.Tensor:
        R, C = rows_sym.shape[0], cols_sym.shape[0]
        if R == 0 or C == 0:
            return torch.zeros((R, C), dtype=torch.float32, device=self.device)
        out = torch.empty((R, C), dtype=torch.float32, device=self.device)
        w = self.weights.view(1, 1, -1)
        chunk = max(1, min(C, 2048 // max(1, R // 64 + 1)))
        for c0 in range(0, C, chunk):
            c1 = min(C, c0 + chunk)
            diff = (rows_sym.float().unsqueeze(1) - cols_sym[c0:c1].float().unsqueeze(0)).abs() * w
            top_d = torch.topk(diff, k=self._k_top, dim=-1).values.mean(dim=-1)
            out[:, c0:c1] = (0.5 * diff.mean(dim=-1) + 0.5 * top_d) / max(self.sigma_1, 1e-4)
        return out


# ----------------------------------------------------------------------
# 2. Generic Proposals, Active Probe, & "Falling-Cat" Fixed-Point CEM
# ----------------------------------------------------------------------

@torch.no_grad()
def sample_stage_proposals(
    n_worlds: int,
    horizon: int,
    act_dim: int,
    base_acts: torch.Tensor,  # (N, A)
    device: torch.device,
) -> torch.Tensor:
    """Domain-agnostic action proposals `(N, H, A)`: sparse causal, ramp, wave, & impulse."""
    n1 = n_worlds // 4
    n2 = n_worlds // 4
    n3 = n_worlds // 4
    n4 = n_worlds - n1 - n2 - n3

    # 1. Sparse LogUniform(1, A) perturbations around current command
    mask = sample_sparse_causal_mask((n1,), act_dim, device)
    k1 = torch.clamp(base_acts[:n1].unsqueeze(1) + 0.85 * torch.randn((n1, 3, act_dim), device=device) * mask, -1.0, 1.0)
    a1 = knots_to_horizon(k1, horizon)

    # 2. Smooth 2-knot full-range ramps
    k2_end = torch.empty((n2, 1, act_dim), device=device).uniform_(-1.0, 1.0)
    k2 = torch.cat([base_acts[n1 : n1 + n2].unsqueeze(1), k2_end], dim=1)
    a2 = knots_to_horizon(k2, horizon)

    # 3. Coordinated traveling / anti-phase oscillations
    t_g = torch.linspace(0.0, 2.0 * math.pi, horizon, device=device).view(1, horizon, 1)
    freq = torch.empty((n3, 1, 1), device=device).uniform_(0.6, 2.2)
    ch = torch.arange(act_dim, device=device, dtype=torch.float32).view(1, 1, act_dim)
    wk = torch.empty((n3, 1, 1), device=device).uniform_(-1.2, 1.2)
    ph = torch.empty((n3, 1, act_dim), device=device).uniform_(0.0, 2.0 * math.pi)
    trav = (torch.rand((n3, 1, 1), device=device) < 0.6).float()
    a3 = torch.clamp(
        0.3 * base_acts[n1 + n2 : n1 + n2 + n3].unsqueeze(1)
        + 0.85 * torch.sin(freq * t_g + trav * (ch * wk + ph[:, :, :1]) + (1.0 - trav) * ph),
        -1.0,
        1.0,
    )

    # 4. Countermovement impulse (cock -> opposite push -> hold)
    cock = torch.empty((n4, 1, act_dim), device=device).uniform_(-1.0, 1.0)
    push = -torch.sign(cock) * torch.empty((n4, 1, act_dim), device=device).uniform_(0.75, 1.0)
    hold = torch.empty((n4, 1, act_dim), device=device).uniform_(-0.8, 0.8)
    a4 = knots_to_horizon(torch.cat([cock, push, hold], dim=1), horizon)
    return torch.cat([a1, a2, a3, a4], dim=0)


@torch.no_grad()
def probe_active_leverage_batch(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    snap_qpos: torch.Tensor,
    snap_qvel: torch.Tensor,
    snap_sact: torch.Tensor,
    o_end_sym: torch.Tensor,
    passive_archive: torch.Tensor,  # (P, D_o)
    probe_steps: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compare 10-step passive/null drift vs. active command hold across all `N` worlds on GPU.

    Returns `(active_leverage (N,), o_hold_sym (N, D_o), o_passive_sym (N, D_o))` in 1-step units.
    """
    N = env.num_envs
    wids = torch.arange(N, device=env.device)

    # 1. Uncontrolled / null-action relaxation probe
    env.branch_from_snapshots(wids, snap_qpos, snap_qvel, snap_sact, q_jitter=0.0, v_jitter=0.0)
    null_a = env._neutral_action.unsqueeze(0).expand(N, env.act_dim)
    for _ in range(probe_steps):
        obs_p, pain_p, _ = env.step(null_a, motor_noise_override=0.0, apply_sensor_noise=False)
    o_pass_sym = metric.encode_obs(obs_p)

    # 2. Active arrival-command hold probe (check only simulator validity `~nan_bad`, zero domain-specific pain veto!)
    env.branch_from_snapshots(wids, snap_qpos, snap_qvel, snap_sact, q_jitter=0.0, v_jitter=0.0)
    any_bad = torch.zeros(N, dtype=torch.bool, device=env.device)
    for _ in range(probe_steps):
        obs_h, _, bad_h = env.step(snap_sact, motor_noise_override=0.0, apply_sensor_noise=False)
        any_bad = any_bad | bad_h
    o_hold_sym = metric.encode_obs(obs_h)

    d_div = metric.paired_dist(o_hold_sym, o_pass_sym)
    d_drift = metric.paired_dist(o_end_sym, o_hold_sym)
    if passive_archive.shape[0] > 0:
        d_sink = metric.dist_matrix(o_hold_sym, passive_archive).min(dim=1).values
    else:
        d_sink = torch.zeros(N, device=env.device)

    # Scale-free Active Leverage (zero magic weights, zero domain-specific pain terms!)
    leverage = (d_div - d_drift) + d_sink
    leverage = torch.where(~any_bad, leverage, torch.full_like(leverage, -10.0))
    return leverage, o_hold_sym, o_pass_sym


@torch.no_grad()
def select_niche_survivors(
    scores_a: torch.Tensor,
    scores_b: torch.Tensor,
    states_sym: torch.Tensor,
    metric: ScaleFreeExafferentMetric,
    n_keep: int,
) -> list[int]:
    """Select `n_keep` diverse elites (50% by `scores_a`, 50% by `scores_b`) without magic radii."""
    N = states_sym.shape[0]
    # Self-calibrating niche radius = 25th percentile of random sample pairwise distances
    sub_idx = torch.randperm(N, device=states_sym.device)[: min(128, N)]
    d_sub = metric.dist_matrix(states_sym[sub_idx], states_sym[sub_idx])
    tri = d_sub[torch.triu(torch.ones_like(d_sub, dtype=torch.bool), diagonal=1)]
    r_niche = float(torch.quantile(tri, 0.20).item()) if tri.numel() > 0 else 0.5

    chosen: list[int] = []
    chosen_set: set[int] = set()

    for quota, sc in ((n_keep // 2, scores_a), (n_keep, scores_b)):
        order = torch.argsort(sc, descending=True).tolist()
        for idx in order:
            if len(chosen) >= quota:
                break
            if idx in chosen_set:
                continue
            if chosen:
                c_t = states_sym[chosen]
                min_d = float(metric.dist_matrix(states_sym[idx : idx + 1], c_t).min().item())
                if min_d < r_niche:
                    continue
            chosen.append(idx)
            chosen_set.add(idx)

    if len(chosen) < n_keep:
        for idx in torch.argsort(scores_a + scores_b, descending=True).tolist():
            if len(chosen) >= n_keep:
                break
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
    return chosen


def paired_delay_dist(
    metric: ScaleFreeExafferentMetric,
    o_now: torch.Tensor,
    o_prev2: torch.Tensor,
    dst_o: torch.Tensor,
    dst_prev2: torch.Tensor,
    is_moving_mask: torch.Tensor,
) -> torch.Tensor:
    """2-tick Takens delay-coordinate distance `(o_{t-2}, o_t)` for causal velocity-aware ball matching."""
    d_now = metric.paired_dist(o_now, dst_o)
    d_prev = metric.paired_dist(o_prev2, dst_prev2)
    return torch.where(is_moving_mask, 0.65 * d_now + 0.35 * d_prev, 0.85 * d_now + 0.15 * d_prev)


def apply_hub_reflex(hub: dict[str, Any], o_sym: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Closed-loop affine Lyapunov funnel reflex `a = clamp(a_hold + 0.35 * tanh((o - o_hub) V U^T), -1, 1)`."""
    hold = hub["hold_act"].to(device).unsqueeze(0)
    if hub.get("fb_U") is None or hub.get("fb_V") is None:
        return hold.expand(o_sym.shape[0], -1)
    o_ref = hub["o_sym"].to(device).unsqueeze(0)
    U = hub["fb_U"].to(device)  # (A, r)
    V = hub["fb_V"].to(device)  # (D_o, r)
    fb = ((o_sym - o_ref) @ V) @ U.T
    return torch.clamp(hold + 0.35 * torch.tanh(fb), -1.0, 1.0)


@torch.no_grad()
def cat_righting_contraction_and_verify(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    cands: list[dict[str, Any]],
    passive_archive: torch.Tensor,
    cem_iters: int = 6,
    horizon: int = 18,
    dwell_steps: int = 24,
    min_p_stay: float = 0.65,
) -> list[dict[str, Any]]:
    """Domain-agnostic 'Falling-Cat' closed-loop reflex CEM + 32-world noisy funnel test."""
    if not cands:
        return []
    N = env.num_envs
    K_w = 32
    r_fb = 2
    B_max = max(1, N // K_w)
    verified_hubs: list[dict[str, Any]] = []
    P_dim = 2 * env.act_dim + r_fb * (env.act_dim + env.obs_dim)

    for b0 in range(0, len(cands), B_max):
        sub = cands[b0 : b0 + B_max]
        C = len(sub)
        M = C * K_w
        wids = torch.arange(M, device=env.device)
        c_wids = torch.arange(C, device=env.device)

        # 1 settle step so gravity & contact sensors populate `o_ref` cleanly!
        q_c0 = torch.stack([c["qpos"] for c in sub], dim=0).to(env.device)
        v_c0 = torch.stack([c["qvel"] for c in sub], dim=0).to(env.device)
        a_c0 = torch.stack([c["sact"] for c in sub], dim=0).to(env.device)
        env.branch_from_snapshots(c_wids, q_c0, v_c0, a_c0)
        full_a = env._neutral_action.unsqueeze(0).expand(N, env.act_dim).clone()
        full_a[:C] = a_c0
        obs_1, _, _ = env.step(full_a, motor_noise_override=0.0, apply_sensor_noise=False)
        snap_1 = env.get_snapshots(c_wids)
        o_ref = metric.encode_obs(obs_1[:C])  # (C, D_o)

        sq = snap_1["qpos"].unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        sv = snap_1["qvel"].unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        sa = snap_1["smoothed_action"].unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        o_ref_rep = o_ref.unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)

        # Optimize `(a_catch, a_hold, U, V)` closed-loop reflex via parallel CEM
        mu = torch.zeros((C, P_dim), device=env.device)
        mu[:, : env.act_dim] = snap_1["smoothed_action"]
        mu[:, env.act_dim : 2 * env.act_dim] = snap_1["smoothed_action"]
        std = torch.full((C, P_dim), 0.40, device=env.device)
        std[:, 2 * env.act_dim :] = 0.16

        for _ in range(cem_iters):
            par = mu.unsqueeze(1) + std.unsqueeze(1) * torch.randn((C, K_w, P_dim), device=env.device)
            par[:, 0] = mu
            pf = par.reshape(M, P_dim)
            a0 = torch.clamp(pf[:, : env.act_dim], -1.0, 1.0)
            a1 = torch.clamp(pf[:, env.act_dim : 2 * env.act_dim], -1.0, 1.0)
            U = pf[:, 2 * env.act_dim : 2 * env.act_dim + env.act_dim * r_fb].reshape(M, env.act_dim, r_fb)
            V = (
                pf[:, 2 * env.act_dim + env.act_dim * r_fb :].reshape(M, env.obs_dim, r_fb)
                * metric.weights.view(1, -1, 1)
            )

            obs_t = env.branch_from_snapshots(wids, sq, sv, sa, q_jitter=0.005, v_jitter=0.01)
            o_mid = o_end = None
            drift_late = torch.zeros(M, device=env.device)
            any_bad = torch.zeros(M, dtype=torch.bool, device=env.device)
            for t in range(horizon):
                alpha = min(1.0, t / 6.0)
                ab = (1.0 - alpha) * a0 + alpha * a1
                ot_s = metric.encode_obs(obs_t[:M])
                fb = torch.bmm(U, torch.bmm(V.transpose(1, 2), (ot_s - o_ref_rep).unsqueeze(-1))).squeeze(-1)
                full_a[:M] = torch.clamp(ab + 0.35 * torch.tanh(fb), -1.0, 1.0)
                obs_t, _, bad_t = env.step(full_a, motor_noise_override=0.01, apply_sensor_noise=False)
                any_bad = any_bad | bad_t[:M]
                ot_s2 = metric.encode_obs(obs_t[:M])
                if t >= horizon // 2:
                    drift_late += metric.paired_dist(ot_s2, o_ref_rep)
                if t == horizon // 2:
                    o_mid = ot_s2
                if t == horizon - 1:
                    o_end = ot_s2

            assert o_mid is not None and o_end is not None
            stat_err = 1.5 * metric.paired_dist(o_end, o_mid) + (drift_late / max(1, horizon - horizon // 2))
            cost = stat_err + torch.where(any_bad, torch.full_like(stat_err, 80.0), torch.zeros_like(stat_err))
            elites = torch.topk(cost.reshape(C, K_w), k=5, dim=1, largest=False).indices
            el_p = torch.gather(par, 1, elites.unsqueeze(-1).expand(-1, -1, P_dim))
            mu = el_p.mean(dim=1)
            std = el_p.std(dim=1).clamp(min=0.03, max=0.45)

        # Capture settled center snapshot & closed-loop reflex `(hold_cmds, U_best, V_best)`
        a0_b = torch.clamp(mu[:, : env.act_dim], -1.0, 1.0)
        hold_cmds = torch.clamp(mu[:, env.act_dim : 2 * env.act_dim], -1.0, 1.0)
        U_best = mu[:, 2 * env.act_dim : 2 * env.act_dim + env.act_dim * r_fb].reshape(C, env.act_dim, r_fb)
        V_best = (
            mu[:, 2 * env.act_dim + env.act_dim * r_fb :].reshape(C, env.obs_dim, r_fb)
            * metric.weights.view(1, -1, 1)
        )

        obs_c = env.branch_from_snapshots(c_wids, snap_1["qpos"], snap_1["qvel"], snap_1["smoothed_action"])
        catch_trace = torch.empty((C, horizon + 1, env.act_dim), device=env.device)
        catch_trace[:, 0] = a_c0
        for t in range(horizon):
            alpha = min(1.0, t / 6.0)
            ab = (1.0 - alpha) * a0_b + alpha * hold_cmds
            oc_s = metric.encode_obs(obs_c[:C])
            fb_c = torch.bmm(U_best, torch.bmm(V_best.transpose(1, 2), (oc_s - o_ref).unsqueeze(-1))).squeeze(-1)
            cmd_c = torch.clamp(ab + 0.35 * torch.tanh(fb_c), -1.0, 1.0)
            catch_trace[:, t + 1] = cmd_c
            full_a[:C] = cmd_c
            obs_c, _, _ = env.step(full_a, motor_noise_override=0.0, apply_sensor_noise=False)

        settled_snaps = env.get_snapshots(c_wids)
        settled_om = env.get_observer_metrics()
        settled_o_sym = metric.encode_obs(obs_c[:C])

        # Independent 32-world Noisy Closed-Loop Dwell Verification (24 active reflex vs. 8 passive null)!
        hq = settled_snaps["qpos"].unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        hv = settled_snaps["qvel"].unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        ha = settled_snaps["smoothed_action"].unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        h_cmd_rep = hold_cmds.unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        U_rep = U_best.unsqueeze(1).expand(C, K_w, -1, -1).reshape(M, env.act_dim, r_fb)
        V_rep = V_best.unsqueeze(1).expand(C, K_w, -1, -1).reshape(M, env.obs_dim, r_fb)
        is_null = torch.zeros((C, K_w), dtype=torch.bool, device=env.device)
        is_null[:, 24:] = True
        is_null_flat = is_null.reshape(M)

        obs_v = env.branch_from_snapshots(wids, hq, hv, ha, q_jitter=0.015, v_jitter=0.02)
        drifts = torch.zeros((M, dwell_steps), device=env.device)
        any_bad_v = torch.zeros(M, dtype=torch.bool, device=env.device)
        ref_ver = settled_o_sym.unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        for t in range(dwell_steps):
            ov_in = metric.encode_obs(obs_v[:M])
            fb_v = torch.bmm(U_rep, torch.bmm(V_rep.transpose(1, 2), (ov_in - ref_ver).unsqueeze(-1))).squeeze(-1)
            act_reflex = torch.clamp(h_cmd_rep + 0.35 * torch.tanh(fb_v), -1.0, 1.0)
            full_a[:M] = torch.where(
                is_null_flat.unsqueeze(-1), env._neutral_action.unsqueeze(0).expand(M, -1), act_reflex
            )
            obs_v, _, bad_v = env.step(full_a)
            any_bad_v = any_bad_v | bad_v[:M]
            ov_sym = metric.encode_obs(obs_v[:M])
            drifts[:, t] = metric.paired_dist(ov_sym, ref_ver)

        o_final_v = ov_sym.reshape(C, K_w, -1)
        drifts_c = drifts.reshape(C, K_w, dwell_steps)
        bad_c = any_bad_v.reshape(C, K_w)

        # 2-Phase Humpty-Dumpty Causal Irreversibility Test (`I_tipping`):
        # Phase 1: 35 steps uncontrolled null relaxation; Phase 2: 20 steps re-applying each hub's local reflex!
        # Reversible floor limb-holds return right back (`I_tip ~ 0.4`); genuine tipping points (Stand, Sit,
        # Squat, Inverted Balance) cross a one-way separatrix (`I_tip ~ 6..10`) with zero physics assumptions!
        K_ir = 8
        M_ir = C * K_ir
        w_ir = torch.arange(M_ir, device=env.device)
        iq = settled_snaps["qpos"].unsqueeze(1).expand(C, K_ir, -1).reshape(M_ir, -1)
        iv = settled_snaps["qvel"].unsqueeze(1).expand(C, K_ir, -1).reshape(M_ir, -1)
        ia = settled_snaps["smoothed_action"].unsqueeze(1).expand(C, K_ir, -1).reshape(M_ir, -1)
        ih_rep = hold_cmds.unsqueeze(1).expand(C, K_ir, -1).reshape(M_ir, -1)
        iU_rep = U_best.unsqueeze(1).expand(C, K_ir, -1, -1).reshape(M_ir, env.act_dim, r_fb)
        iV_rep = V_best.unsqueeze(1).expand(C, K_ir, -1, -1).reshape(M_ir, env.obs_dim, r_fb)
        iref_rep = settled_o_sym.unsqueeze(1).expand(C, K_ir, -1).reshape(M_ir, -1)

        env.branch_from_snapshots(w_ir, iq, iv, ia, q_jitter=0.01, v_jitter=0.01)
        null_full = env._neutral_action.unsqueeze(0).expand(N, -1)
        for _ in range(34):
            obs_ir, _, _ = env.step(null_full)
        for _ in range(20):
            oir_in = metric.encode_obs(obs_ir[:M_ir])
            fb_ir = torch.bmm(iU_rep, torch.bmm(iV_rep.transpose(1, 2), (oir_in - iref_rep).unsqueeze(-1))).squeeze(-1)
            full_a[:M_ir] = torch.clamp(ih_rep + 0.35 * torch.tanh(fb_ir), -1.0, 1.0)
            obs_ir, _, _ = env.step(full_a)
        o_reapply_c = metric.encode_obs(obs_ir[:M_ir]).reshape(C, K_ir, -1).mean(dim=1)
        irrev_vec = metric.paired_dist(settled_o_sym, o_reapply_c)

        for ci in range(C):
            act_end_d = drifts_c[ci, :24, -4:].mean(dim=-1)
            null_end_o = o_final_v[ci, 24:].mean(dim=0, keepdim=True)
            act_end_o = o_final_v[ci, :24].mean(dim=0, keepdim=True)
            null_drift = float(metric.paired_dist(act_end_o, null_end_o).item())
            r_funnel = max(1.6, min(2.6, 0.32 * null_drift + 1.5))
            survived = (act_end_d <= r_funnel) & (~bad_c[ci, :24])
            p_stay = float(survived.float().mean().item())
            active_lev = float(irrev_vec[ci].item())
            effort = float(hold_cmds[ci].pow(2).mean().item())

            if p_stay >= min_p_stay:
                ob_dict = {
                    "top_z": float(settled_om["top_z"][ci].item()),
                    "root_z": float(settled_om["root_z"][ci].item()),
                    "speed": float(settled_om["speed"][ci].item()),
                    "active_contacts": int(settled_om["active_contacts"][ci].item()),
                    "ext_obj_disp": float(settled_om["ext_obj_disp"][ci].item()),
                }
                catch_acts = catch_trace[ci].detach().cpu()
                full_traj = (
                    torch.cat([sub[ci]["traj_acts"], catch_acts], dim=0)
                    if sub[ci].get("traj_acts") is not None
                    else None
                )
                o_c_cpu = settled_o_sym[ci].detach().cpu()
                verified_hubs.append(
                    {
                        "qpos": settled_snaps["qpos"][ci].detach().cpu(),
                        "qvel": settled_snaps["qvel"][ci].detach().cpu(),
                        "sact": settled_snaps["smoothed_action"][ci].detach().cpu(),
                        "hold_act": hold_cmds[ci].detach().cpu(),
                        "fb_U": U_best[ci].detach().cpu(),
                        "fb_V": V_best[ci].detach().cpu(),
                        "o_sym": o_c_cpu,
                        "o_prev2": o_c_cpu.clone(),
                        "o_flow": act_end_o.squeeze(0).detach().cpu(),
                        "o_passive": null_end_o.squeeze(0).detach().cpu(),
                        "is_moving": False,
                        "r_funnel": r_funnel,
                        "p_stay": p_stay,
                        "tube_coherence": p_stay,
                        "active_leverage": active_lev,
                        "effort": effort,
                        "observer": ob_dict,
                        "parent_hub": sub[ci].get("parent_hub", -1),
                        "traj_acts": full_traj,
                        "seed_arm": sub[ci].get("seed_arm", "global"),
                        "reachable_from_origin": bool(sub[ci].get("reachable_from_origin", False)),
                    }
                )
    return verified_hubs


@torch.no_grad()
def verify_moving_balls_batch(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    cands: list[dict[str, Any]],
    passive_archive: torch.Tensor,
    flow_steps: int = 6,
) -> list[dict[str, Any]]:
    """Verify coherent moving error balls (`velocity != 0`) via 32-world noisy 6-step flow-tube test."""
    if not cands:
        return []
    N = env.num_envs
    K_w = 32
    B_max = max(1, N // K_w)
    verified_moving: list[dict[str, Any]] = []
    full_a = env._neutral_action.unsqueeze(0).expand(N, env.act_dim).clone()

    for b0 in range(0, len(cands), B_max):
        sub = cands[b0 : b0 + B_max]
        C = len(sub)
        M = C * K_w
        wids = torch.arange(M, device=env.device)
        c_wids = torch.arange(C, device=env.device)

        q_c = torch.stack([c["qpos"] for c in sub], dim=0).to(env.device)
        v_c = torch.stack([c["qvel"] for c in sub], dim=0).to(env.device)
        a_c = torch.stack([c["sact"] for c in sub], dim=0).to(env.device)
        o_now_c = torch.stack([c["o_sym"] for c in sub], dim=0).to(env.device)
        o_prev_c = torch.stack([c.get("o_prev2", c["o_sym"]) for c in sub], dim=0).to(env.device)

        # Measure clean observer stats at center snapshot
        env.branch_from_snapshots(c_wids, q_c, v_c, a_c, q_jitter=0.0, v_jitter=0.0)
        om_c = env.get_observer_metrics()

        # Branch 32 noisy worlds across the candidate moving error ball
        sq = q_c.unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        sv = v_c.unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        sa = a_c.unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        env.branch_from_snapshots(wids, sq, sv, sa, q_jitter=0.012, v_jitter=0.020)
        any_bad = torch.zeros(M, dtype=torch.bool, device=env.device)
        full_a[:M] = sa
        for _ in range(flow_steps):
            obs_f, _, bad_f = env.step(full_a)
            any_bad = any_bad | bad_f[:M]

        o_end_all = metric.encode_obs(obs_f[:M]).reshape(C, K_w, -1)
        bad_c = any_bad.reshape(C, K_w)
        o_flow_mean = o_end_all.mean(dim=1)  # (C, D_o)
        o_flow_rep = o_flow_mean.unsqueeze(1).expand(C, K_w, -1).reshape(M, -1)
        spread = metric.paired_dist(o_end_all.reshape(M, -1), o_flow_rep).reshape(C, K_w)

        speed_exaff = metric.paired_dist(o_now_c, o_prev_c)
        if passive_archive.shape[0] > 0:
            exc_flow = metric.dist_matrix(o_flow_mean, passive_archive).min(dim=1).values
            exc_now = metric.dist_matrix(o_now_c, passive_archive).min(dim=1).values
        else:
            exc_flow = torch.zeros(C, device=env.device)
            exc_now = torch.zeros(C, device=env.device)

        for ci in range(C):
            coh = float(((spread[ci] <= 2.35) & (~bad_c[ci])).float().mean().item())
            spd = float(speed_exaff[ci].item())
            if coh >= 0.80 and spd >= 0.85:
                lev = 0.55 * max(float(exc_flow[ci].item()), float(exc_now[ci].item())) + 0.45 * spd
                ob_dict = {
                    "top_z": float(om_c["top_z"][ci].item()),
                    "root_z": float(om_c["root_z"][ci].item()),
                    "speed": float(om_c["speed"][ci].item()),
                    "active_contacts": int(om_c["active_contacts"][ci].item()),
                    "ext_obj_disp": float(om_c["ext_obj_disp"][ci].item()),
                }
                verified_moving.append(
                    {
                        "qpos": q_c[ci].detach().cpu(),
                        "qvel": v_c[ci].detach().cpu(),
                        "sact": a_c[ci].detach().cpu(),
                        "hold_act": a_c[ci].detach().cpu(),
                        "fb_U": None,
                        "fb_V": None,
                        "o_sym": o_now_c[ci].detach().cpu(),
                        "o_prev2": o_prev_c[ci].detach().cpu(),
                        "o_flow": o_flow_mean[ci].detach().cpu(),
                        "o_passive": o_flow_mean[ci].detach().cpu(),
                        "is_moving": True,
                        "r_funnel": 2.05,
                        "p_stay": 0.0,
                        "tube_coherence": coh,
                        "active_leverage": lev,
                        "effort": float(a_c[ci].pow(2).mean().item()),
                        "observer": ob_dict,
                        "parent_hub": sub[ci].get("parent_hub", -1),
                        "traj_acts": sub[ci].get("traj_acts"),
                        "seed_arm": sub[ci].get("seed_arm", "global"),
                        "reachable_from_origin": bool(sub[ci].get("reachable_from_origin", False)),
                    }
                )
    return verified_moving


# ----------------------------------------------------------------------
# 3. Generic Non-Penetrating State Seeder (Mode B Fallback)
# ----------------------------------------------------------------------

def sample_generic_valid_states(
    robot: str,
    n_seeds: int,
    existing_hubs: list[dict[str, Any]],
    rng: np.random.Generator,
    with_velocity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid non-penetrating `(qpos, qvel, sact)` for ANY `MjModel` without body labels."""
    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = cpu_env.model, cpu_env.data
    q_list, v_list, a_list = [], [], []

    j_qadrs = [int(m.joint(jn).qposadr[0]) for jn in cpu_env._joint_names]
    j_dadrs = [int(m.joint(jn).dofadr[0]) for jn in cpu_env._joint_names]
    j_lim = cpu_env._jnt_limited
    j_lo, j_hi = cpu_env._jnt_low, cpu_env._jnt_high
    j_mid = 0.5 * (j_lo + j_hi)
    has_free = cpu_env._root_freejoint_name is not None
    f_qadr = int(m.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_free else 0
    f_dadr = int(m.joint(cpu_env._root_freejoint_name).dofadr[0]) if has_free else 0
    has_ext_objs = len(cpu_env._external_body_names) > 0
    ext_radius = 1.15
    if has_ext_objs:
        ext_xy = np.array([pos[:2] for pos in cpu_env._ext_home_xpos.values()], dtype=np.float64)
        ext_radius = float(max(0.8, np.max(np.linalg.norm(ext_xy, axis=-1)) * 1.05))

    high_lev_hubs = sorted(existing_hubs, key=lambda h: h["active_leverage"], reverse=True)[: max(1, min(10, len(existing_hubs)))]

    for i in range(n_seeds):
        use_tunnel = len(high_lev_hubs) > 1 and (i % 2 == 1)
        if use_tunnel:
            # Large non-causal jump ("kinematic tunneling") around an existing high-leverage ball
            base_h = high_lev_hubs[int(rng.integers(0, len(high_lev_hubs)))]
            q = base_h["qpos"].numpy().copy()
        else:
            # Global unbiased configuration draw
            q = cpu_env._home_qpos.copy()
            if has_free:
                # Isotropic uniform 3D orientation quaternion on S^3 (zero concept of "upright"!)
                u_quat = rng.standard_normal(4).astype(np.float64)
                u_quat /= max(np.linalg.norm(u_quat), 1e-8)
                q[f_qadr + 3 : f_qadr + 7] = u_quat
                q[f_qadr + 2] = 1.25  # Lift before exact contact surface projection
                if has_ext_objs and rng.random() < 0.55:
                    q[f_qadr + 0] = float(rng.uniform(-ext_radius, ext_radius))
                    q[f_qadr + 1] = float(rng.uniform(-ext_radius, ext_radius))
            # Unbiased interpolation between skeleton qpos0 (`_home_qpos`) and joint mid-range `j_mid`
            beta = float(rng.uniform(0.0, 1.0))
            for idx_j, qadr in enumerate(j_qadrs):
                if j_lim[idx_j]:
                    q[qadr] = (1.0 - beta) * float(cpu_env._home_qpos[qadr]) + beta * float(j_mid[idx_j])

        # Sparse LogUniform(1, A) joint perturbation (avoids high-frequency pretzel tangles)
        n_act = len(j_qadrs)
        k_active = max(1, int(round(math.exp(rng.uniform(0.0, math.log(max(2, n_act)))))))
        chosen_js = rng.choice(n_act, size=min(k_active, n_act), replace=False)
        scale = 0.40 if use_tunnel else 0.55
        for idx_j in chosen_js:
            qadr = j_qadrs[idx_j]
            if j_lim[idx_j]:
                half = 0.46 * (j_hi[idx_j] - j_lo[idx_j])
                base_v = q[qadr]
                q[qadr] = float(np.clip(base_v + rng.uniform(-scale, scale) * half, j_lo[idx_j] + 0.02, j_hi[idx_j] - 0.02))
            else:
                q[qadr] = float(rng.uniform(-math.pi, math.pi))

        if use_tunnel and has_free:
            dq_rot = 0.25 * rng.standard_normal(4)
            quat = q[f_qadr + 3 : f_qadr + 7] + dq_rot
            q[f_qadr + 3 : f_qadr + 7] = quat / max(np.linalg.norm(quat), 1e-8)
            q[f_qadr + 2] += 0.35

        # Exact surface-tangency projection using analytical collision geoms (zero shape heuristics!)
        if has_free:
            d.qpos[:] = q
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            root_bid = int(m.body(cpu_env._root_name).id)
            min_bottom = 1e6
            for gid in range(m.ngeom):
                if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                    continue
                bid = int(m.geom_bodyid[gid])
                cur_b = bid
                in_robot = False
                while cur_b > 0:
                    if cur_b == root_bid:
                        in_robot = True
                        break
                    cur_b = int(m.body_parentid[cur_b])
                if in_robot:
                    min_bottom = min(min_bottom, float(d.geom_xpos[gid, 2] - m.geom_rbound[gid]))
            if min_bottom < 1e5:
                q[f_qadr + 2] -= (min_bottom - 0.015)
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            if d.ncon > 0:
                min_dist = min(float(d.contact[ci].dist) for ci in range(d.ncon))
                if min_dist < 0.0:
                    q[f_qadr + 2] += (-min_dist + 0.005)
                    d.qpos[:] = q
                    mujoco.mj_forward(m, d)
                    if d.ncon > 0 and min(float(d.contact[ci].dist) for ci in range(d.ncon)) < -0.01:
                        # Lateral wall/object overlap -> fall back to collision-free origin XY
                        q[f_qadr + 0] = float(cpu_env._home_qpos[f_qadr + 0])
                        q[f_qadr + 1] = float(cpu_env._home_qpos[f_qadr + 1])

        v_init = np.zeros(m.nv, dtype=np.float32)
        if with_velocity and rng.random() < 0.35:
            for idx_j in chosen_js:
                v_init[j_dadrs[idx_j]] = float(rng.uniform(-0.9, 0.9))
            if has_free:
                v_init[f_dadr : f_dadr + 3] = rng.uniform(-0.35, 0.35, size=3).astype(np.float32)
                v_init[f_dadr + 3 : f_dadr + 6] = rng.uniform(-0.75, 0.75, size=3).astype(np.float32)

        # Initialize actuator command matching sampled joint angles so servos don't snap away
        a_init = np.zeros(n_act, dtype=np.float32)
        for idx_j, qadr in enumerate(j_qadrs):
            lo_c, hi_c = float(cpu_env._ctrl_low[idx_j]), float(cpu_env._ctrl_high[idx_j])
            if j_lim[idx_j] and hi_c > lo_c + 1e-5:
                a_init[idx_j] = float(np.clip(2.0 * (q[qadr] - lo_c) / (hi_c - lo_c) - 1.0, -1.0, 1.0))
            elif with_velocity:
                a_init[idx_j] = float(rng.uniform(-0.9, 0.9))

        q_list.append(torch.as_tensor(q, dtype=torch.float32))
        v_list.append(torch.as_tensor(v_init, dtype=torch.float32))
        a_list.append(torch.as_tensor(a_init, dtype=torch.float32))

    cpu_env.close()
    return torch.stack(q_list, 0), torch.stack(v_list, 0), torch.stack(a_list, 0)


_CPU_ENV_CACHE: dict[str, BlindRobotEnv] = {}


def _get_cached_cpu_env(robot: str) -> BlindRobotEnv:
    env = _CPU_ENV_CACHE.get(robot)
    if env is None:
        env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
        _CPU_ENV_CACHE[robot] = env
    return env


def sample_adaptive_seed_ensemble(
    robot: str,
    n_seeds: int,
    hubs: list[dict[str, Any]],
    perc: dict[str, Any] | None,
    metric: ScaleFreeExafferentMetric,
    pair_fail_counts: dict[tuple[int, int], int],
    comp_fail_counts: dict[tuple[int, int], int],
    near_miss_pool: list[dict[str, Any]],
    rng: np.random.Generator,
    with_velocity: bool = False,
    max_balls: int = 240,
    concept_cut_pairs: set[tuple[int, int]] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[str],
    list[int],
    list[torch.Tensor | None],
    dict[str, float],
]:
    """Soft Exploration-Exploitation Seed Mixture: Global Prior + Geodesic Cut Bridges + Near-Miss Frontier."""
    V = len(hubs)
    cpu_env = _get_cached_cpu_env(robot)
    m, d = cpu_env.model, cpu_env.data
    root_bid = int(m.body(cpu_env._root_name).id)

    j_qadrs = [int(m.joint(jn).qposadr[0]) for jn in cpu_env._joint_names]
    j_dadrs = [int(m.joint(jn).dofadr[0]) for jn in cpu_env._joint_names]
    j_lim = cpu_env._jnt_limited
    j_lo, j_hi = cpu_env._jnt_low, cpu_env._jnt_high
    j_mid = 0.5 * (j_lo + j_hi)
    n_act = len(j_qadrs)
    has_free = cpu_env._root_freejoint_name is not None
    root_free_jid = int(m.joint(cpu_env._root_freejoint_name).id) if has_free else -1
    f_qadr = int(m.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_free else 0
    f_dadr = int(m.joint(cpu_env._root_freejoint_name).dofadr[0]) if has_free else 0
    quat_joints: list[tuple[int, slice]] = []
    for jid in range(m.njnt):
        jt = int(m.jnt_type[jid])
        qa_i = int(m.jnt_qposadr[jid])
        if jt == mujoco.mjtJoint.mjJNT_FREE:
            quat_joints.append((jid, slice(qa_i + 3, qa_i + 7)))
        elif jt == mujoco.mjtJoint.mjJNT_BALL:
            quat_joints.append((jid, slice(qa_i, qa_i + 4)))

    has_ext_objs = len(cpu_env._external_body_names) > 0
    ext_xy = np.zeros((0, 2), dtype=np.float64)
    ext_radius = 1.15
    if has_ext_objs:
        ext_xy = np.array([pos[:2] for pos in cpu_env._ext_home_xpos.values()], dtype=np.float64)
        ext_radius = float(max(0.8, np.max(np.linalg.norm(ext_xy, axis=-1)) * 1.05))

    # Build soft Boltzmann/UCB distribution over disconnected component cuts `(u, v)` (vectorized for V=1500+)
    cut_pairs: list[tuple[int, int]] = []
    cut_probs = np.zeros(0, dtype=np.float64)
    mean_decay = 0.0

    if perc is not None and V >= 3 and perc["reach_matrix"].shape[0] == V:
        reach = perc["reach_matrix"]
        scc_mat = reach & reach.T
        comp_id = np.full(V, -1, dtype=np.int32)
        comp_sizes: dict[int, int] = {}
        for i in range(V):
            if comp_id[i] < 0:
                members = np.where(scc_mat[i])[0]
                rep_cid = int(members.min())
                comp_id[members] = rep_cid
                comp_sizes[rep_cid] = int(len(members))

        all_o = torch.stack([h["o_sym"] for h in hubs], 0).to(metric.device)
        all_fl = torch.stack([h.get("o_flow", h["o_sym"]) for h in hubs], 0).to(metric.device)
        d_oo = metric.dist_matrix(all_o, all_o).cpu().numpy()
        d_fo = metric.dist_matrix(all_fl, all_o).cpu().numpy()
        d_kino = np.minimum(d_fo, 0.70 * d_fo + 0.30 * d_oo)
        np.fill_diagonal(d_kino, 1e6)

        k_sp = min(3, V - 1)
        sparsity = np.partition(d_oo, k_sp, axis=1)[:, k_sp] if k_sp >= 1 else np.ones(V, dtype=np.float32)

        unreach_uv = ~reach
        np.fill_diagonal(unreach_uv, False)
        reach0 = reach[0]
        d_orig_src = np.where(unreach_uv & reach0[:, None], d_kino, 1e6)
        d_oth_src = np.where(unreach_uv & (~reach0[:, None]), d_kino, 1e6)
        k_o = min(3, V)
        k_i = min(2, V)
        top_orig_u = np.argpartition(d_orig_src, k_o - 1, axis=0)[:k_o]  # (k_o, V)
        top_oth_u = np.argpartition(d_oth_src, k_i - 1, axis=0)[:k_i]    # (k_i, V)

        cand_set: set[tuple[int, int]] = set()
        for v in range(V):
            for u in top_orig_u[:, v]:
                if d_orig_src[int(u), v] < 9e5:
                    cand_set.add((int(u), v))
            for u in top_oth_u[:, v]:
                if d_oth_src[int(u), v] < 9e5:
                    cand_set.add((int(u), v))
        if concept_cut_pairs:
            for u_c, v_c in concept_cut_pairs:
                if 0 <= u_c < V and 0 <= v_c < V and u_c != v_c and not reach[u_c, v_c]:
                    cand_set.add((u_c, v_c))

        raw_weights: list[float] = []
        decays: list[float] = []
        for u, v in cand_set:
            cu, cv = int(comp_id[u]), int(comp_id[v])
            eff_fail = float(pair_fail_counts.get((u, v), 0)) + 0.35 * float(comp_fail_counts.get((cu, cv), 0))
            decay = 1.0 / math.sqrt(1.0 + eff_fail)
            orig_mult = 1.65 if (reach0[u] and not reach0[v]) else 1.0
            concept_mult = 2.15 if (concept_cut_pairs and (u, v) in concept_cut_pairs) else 1.0
            mass_u = 1.0 + math.log1p(float(comp_sizes.get(cu, 1)))
            val_v = 1.0 + 0.30 * float(hubs[v]["active_leverage"]) + 0.45 * float(sparsity[v])
            prox = math.exp(-0.22 * min(float(d_kino[u, v]), 25.0))
            w_uv = orig_mult * concept_mult * mass_u * val_v * prox * decay
            if w_uv > 1e-6:
                cut_pairs.append((u, v))
                raw_weights.append(w_uv)
                decays.append(decay)

        if raw_weights:
            w_arr = np.array(raw_weights, dtype=np.float64)
            cut_probs = w_arr / max(float(w_arr.sum()), 1e-12)
            mean_decay = float(np.average(np.array(decays, dtype=np.float64), weights=cut_probs))

    # Self-regulating Exploration-Exploitation mixture weights (higher global floor early so large budgets cover all continents!)
    fill_ratio = float(V) / max(1.0, float(max_balls))
    global_floor = 0.35 if fill_ratio < 0.45 else 0.25
    if len(cut_pairs) == 0:
        w_global = 0.78 if near_miss_pool else 1.0
        w_front = 1.0 - w_global
        w_gap = 0.0
    else:
        w_global = max(global_floor, 0.55 - 0.30 * mean_decay)
        w_front = 0.24 if len(near_miss_pool) >= 3 else 0.0
        w_gap = max(0.0, 1.0 - w_global - w_front)

    nm_probs = np.zeros(0, dtype=np.float64)
    if near_miss_pool:
        nm_sc = np.array(
            [math.exp(0.30 * min(float(nm.get("progress", 1.0)), 10.0)) / math.sqrt(1.0 + nm.get("uses", 0)) for nm in near_miss_pool],
            dtype=np.float64,
        )
        nm_probs = nm_sc / max(float(nm_sc.sum()), 1e-12)

    def _project_surface_tangency(q_vec: np.ndarray) -> np.ndarray:
        for _, q_sl in quat_joints:
            qn = float(np.linalg.norm(q_vec[q_sl]))
            if qn > 1e-8:
                q_vec[q_sl] = q_vec[q_sl] / qn
        if not has_free:
            return q_vec
        d.qpos[:] = q_vec
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        min_bottom = 1e6
        for gid in range(m.ngeom):
            if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            bid = int(m.geom_bodyid[gid])
            cur_b = bid
            in_robot = False
            while cur_b > 0:
                if cur_b == root_bid:
                    in_robot = True
                    break
                cur_b = int(m.body_parentid[cur_b])
            if in_robot:
                min_bottom = min(min_bottom, float(d.geom_xpos[gid, 2] - m.geom_rbound[gid]))
        if min_bottom < 1e5:
            q_vec[f_qadr + 2] -= (min_bottom - 0.015)
        d.qpos[:] = q_vec
        mujoco.mj_forward(m, d)
        if d.ncon > 0:
            min_dist = min(float(d.contact[ci].dist) for ci in range(d.ncon))
            if min_dist < 0.0:
                q_vec[f_qadr + 2] += (-min_dist + 0.005)
                d.qpos[:] = q_vec
                mujoco.mj_forward(m, d)
                if d.ncon > 0 and min(float(d.contact[ci].dist) for ci in range(d.ncon)) < -0.01:
                    q_vec[f_qadr + 0] = float(cpu_env._home_qpos[f_qadr + 0])
                    q_vec[f_qadr + 1] = float(cpu_env._home_qpos[f_qadr + 1])
        return q_vec

    q_list, v_list, a_list = [], [], []
    arms_chosen: list[str] = []
    parents_out: list[int] = []
    trajs_out: list[torch.Tensor | None] = []

    for _ in range(n_seeds):
        r_draw = float(rng.random())
        v_init = np.zeros(m.nv, dtype=np.float32)
        p_hub = -1
        t_acts: torch.Tensor | None = None

        if r_draw < w_gap and len(cut_pairs) > 0:
            arm = "gap"
            c_idx = int(rng.choice(len(cut_pairs), p=cut_probs))
            u_id, v_id = cut_pairs[c_idx]
            qu = hubs[u_id]["qpos"].numpy().astype(np.float64)
            qv = hubs[v_id]["qpos"].numpy().astype(np.float64)
            lam = float(np.clip(rng.beta(2.0, 2.0), 0.14, 0.86))
            q = (1.0 - lam) * qu + lam * qv

            # Shortest-arc SO(3) quaternion geodesic interpolation across ALL free/ball joints (body + external objects!)
            for jid, q_sl in quat_joints:
                qa = qu[q_sl].copy()
                qb = qv[q_sl].copy()
                if float(np.dot(qa, qb)) < 0.0:
                    qb = -qb
                qm = (1.0 - lam) * qa + lam * qb
                if jid == root_free_jid:
                    qm = qm + 0.11 * rng.standard_normal(4)
                q[q_sl] = qm / max(float(np.linalg.norm(qm)), 1e-8)
            if has_free:
                q[f_qadr + 2] = max(float(qu[f_qadr + 2]), float(qv[f_qadr + 2])) + 0.25

            k_active = max(1, int(round(math.exp(rng.uniform(0.0, math.log(max(2, n_act)))))))
            chosen_js = set(int(x) for x in rng.choice(n_act, size=min(k_active, n_act), replace=False))
            for idx_j, qadr in enumerate(j_qadrs):
                if j_lim[idx_j]:
                    jit = float(rng.uniform(-0.20, 0.20) * 0.46 * (j_hi[idx_j] - j_lo[idx_j])) if idx_j in chosen_js else 0.0
                    q[qadr] = float(np.clip(q[qadr] + jit, j_lo[idx_j] + 0.02, j_hi[idx_j] - 0.02))
                else:
                    su = (1.0 - lam) * math.sin(float(qu[qadr])) + lam * math.sin(float(qv[qadr]))
                    cu_ang = (1.0 - lam) * math.cos(float(qu[qadr])) + lam * math.cos(float(qv[qadr]))
                    q[qadr] = float(math.atan2(su, cu_ang))
            q = _project_surface_tangency(q)

            if with_velocity:
                vu = hubs[u_id]["qvel"].numpy().astype(np.float32)
                vv = hubs[v_id]["qvel"].numpy().astype(np.float32)
                v_init = (1.0 - lam) * vu + lam * vv
                for idx_j, qadr in enumerate(j_qadrs):
                    if j_lim[idx_j]:
                        dq_j = float(qv[qadr] - qu[qadr])
                        v_init[j_dadrs[idx_j]] = float(np.clip(v_init[j_dadrs[idx_j]] + 0.85 * dq_j, -2.2, 2.2))

        elif r_draw < (w_gap + w_front) and len(near_miss_pool) > 0:
            arm = "near_miss"
            nm_i = int(rng.choice(len(near_miss_pool), p=nm_probs))
            nm = near_miss_pool[nm_i]
            nm["uses"] = nm.get("uses", 0) + 1
            q = nm["qpos"].numpy().astype(np.float64).copy()
            v_init = nm["qvel"].numpy().astype(np.float32).copy() if with_velocity else np.zeros(m.nv, dtype=np.float32)
            p_hub = int(nm.get("parent_hub", -1))
            t_acts = nm.get("traj_acts")
            if not with_velocity:
                k_active = max(1, min(3, n_act))
                for idx_j in rng.choice(n_act, size=k_active, replace=False):
                    qadr = j_qadrs[int(idx_j)]
                    if j_lim[int(idx_j)]:
                        span = j_hi[int(idx_j)] - j_lo[int(idx_j)]
                        q[qadr] = float(np.clip(q[qadr] + rng.uniform(-0.08, 0.08) * span, j_lo[int(idx_j)] + 0.02, j_hi[int(idx_j)] - 0.02))
                q = _project_surface_tangency(q)

        else:
            arm = "global"
            use_tunnel = len(hubs) > 4 and (rng.random() < 0.35)
            if use_tunnel:
                top_pool = sorted(hubs, key=lambda h: float(h["active_leverage"]), reverse=True)[: min(18, len(hubs))]
                bh = top_pool[int(rng.integers(0, len(top_pool)))]
                q = bh["qpos"].numpy().astype(np.float64).copy()
                if has_free:
                    dq_rot = 0.28 * rng.standard_normal(4)
                    quat = q[f_qadr + 3 : f_qadr + 7] + dq_rot
                    q[f_qadr + 3 : f_qadr + 7] = quat / max(np.linalg.norm(quat), 1e-8)
                    q[f_qadr + 2] += 0.35
            else:
                q = cpu_env._home_qpos.copy()
                if has_free:
                    u_quat = rng.standard_normal(4).astype(np.float64)
                    u_quat /= max(np.linalg.norm(u_quat), 1e-8)
                    q[f_qadr + 3 : f_qadr + 7] = u_quat
                    q[f_qadr + 2] = 1.25
                    if has_ext_objs:
                        r_xy = rng.random()
                        if r_xy < 0.32 and len(ext_xy) > 0:
                            obj_xy = ext_xy[int(rng.integers(0, len(ext_xy)))]
                            q[f_qadr + 0] = float(np.clip(obj_xy[0] + rng.uniform(-0.38, 0.38), -ext_radius, ext_radius))
                            q[f_qadr + 1] = float(np.clip(obj_xy[1] + rng.uniform(-0.38, 0.38), -ext_radius, ext_radius))
                        elif r_xy < 0.65:
                            q[f_qadr + 0] = float(rng.uniform(-ext_radius, ext_radius))
                            q[f_qadr + 1] = float(rng.uniform(-ext_radius, ext_radius))
                beta = float(rng.uniform(0.0, 1.0))
                for idx_j, qadr in enumerate(j_qadrs):
                    if j_lim[idx_j]:
                        q[qadr] = (1.0 - beta) * float(cpu_env._home_qpos[qadr]) + beta * float(j_mid[idx_j])
            k_active = max(1, int(round(math.exp(rng.uniform(0.0, math.log(max(2, n_act)))))))
            chosen_js_g = rng.choice(n_act, size=min(k_active, n_act), replace=False)
            sc_g = 0.40 if use_tunnel else 0.55
            for idx_j in chosen_js_g:
                qadr = j_qadrs[int(idx_j)]
                if j_lim[int(idx_j)]:
                    half = 0.46 * (j_hi[int(idx_j)] - j_lo[int(idx_j)])
                    q[qadr] = float(np.clip(q[qadr] + rng.uniform(-sc_g, sc_g) * half, j_lo[int(idx_j)] + 0.02, j_hi[int(idx_j)] - 0.02))
                else:
                    q[qadr] = float(rng.uniform(-math.pi, math.pi))
            q = _project_surface_tangency(q)
            if with_velocity and rng.random() < 0.35:
                for idx_j in chosen_js_g:
                    v_init[j_dadrs[int(idx_j)]] = float(rng.uniform(-0.9, 0.9))
                if has_free:
                    v_init[f_dadr : f_dadr + 3] = rng.uniform(-0.35, 0.35, size=3).astype(np.float32)
                    v_init[f_dadr + 3 : f_dadr + 6] = rng.uniform(-0.75, 0.75, size=3).astype(np.float32)

        a_init = np.zeros(n_act, dtype=np.float32)
        for idx_j, qadr in enumerate(j_qadrs):
            lo_c, hi_c = float(cpu_env._ctrl_low[idx_j]), float(cpu_env._ctrl_high[idx_j])
            if j_lim[idx_j] and hi_c > lo_c + 1e-5:
                a_init[idx_j] = float(np.clip(2.0 * (q[qadr] - lo_c) / (hi_c - lo_c) - 1.0, -1.0, 1.0))
            elif with_velocity:
                a_init[idx_j] = float(rng.uniform(-0.9, 0.9))

        q_list.append(torch.as_tensor(q, dtype=torch.float32))
        v_list.append(torch.as_tensor(v_init, dtype=torch.float32))
        a_list.append(torch.as_tensor(a_init, dtype=torch.float32))
        arms_chosen.append(arm)
        parents_out.append(p_hub)
        trajs_out.append(t_acts)

    mix_info = {"w_global": w_global, "w_gap": w_gap, "w_front": w_front, "mean_cut_decay": mean_decay, "n_cuts": float(len(cut_pairs))}
    return torch.stack(q_list, 0), torch.stack(v_list, 0), torch.stack(a_list, 0), arms_chosen, parents_out, trajs_out, mix_info


# ----------------------------------------------------------------------
# 4. Noisy Macro-Edge Verification & Goal-Directed Bridge-CEM
# ----------------------------------------------------------------------

@torch.no_grad()
def verify_macro_edge_noisy(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    src_hub: dict[str, Any],
    dst_hub: dict[str, Any],
    act_seq: torch.Tensor,  # (T, A)
    passive_archive: torch.Tensor,
) -> dict[str, Any] | None:
    """Verify `(src -> dst)` across 32 noisy worlds vs. 32 random worlds at MACRO-BASIN scale."""
    K_ver = 32
    M = 2 * K_ver
    wids = torch.arange(M, device=env.device)
    T = int(act_seq.shape[0])
    H_tot = T + 14

    sq = src_hub["qpos"].unsqueeze(0).expand(M, -1)
    sv = src_hub["qvel"].unsqueeze(0).expand(M, -1)
    sa = src_hub["sact"].unsqueeze(0).expand(M, -1)
    obs_cur = env.branch_from_snapshots(wids, sq, sv, sa, q_jitter=0.012, v_jitter=0.015)

    src_o = src_hub["o_sym"].to(env.device).unsqueeze(0).expand(M, -1)
    dst_o = dst_hub["o_sym"].to(env.device).unsqueeze(0).expand(M, -1)
    r_macro = max(float(dst_hub["r_funnel"]) * 1.12, 1.85)
    is_self_loop = int(src_hub["id"]) == int(dst_hub["id"])
    departed = torch.full((M,), not is_self_loop, dtype=torch.bool, device=env.device)

    rand_seq = knots_to_horizon(torch.empty((K_ver, 4, env.act_dim), device=env.device).uniform_(-1.0, 1.0), H_tot)
    full_a = env._neutral_action.unsqueeze(0).expand(env.num_envs, env.act_dim).clone()

    any_bad = torch.zeros(M, dtype=torch.bool, device=env.device)
    tail_d_acc = torch.zeros(M, device=env.device)
    tail_cnt = 0
    first_t = torch.full((M,), float(T), device=env.device)
    ever_near = torch.zeros(M, dtype=torch.bool, device=env.device)
    peak_exc = torch.zeros(M, device=env.device)
    effort_acc = 0.0
    rep_qpos = []

    for t in range(H_tot):
        o_in = metric.encode_obs(obs_cur[:K_ver])
        reflex_sk = apply_hub_reflex(dst_hub, o_in, env.device)
        if t < T:
            cmd_vec = act_seq[t].to(env.device).unsqueeze(0).expand(K_ver, -1)
        else:
            cmd_vec = reflex_sk
        effort_acc += float(cmd_vec.pow(2).mean().item())
        full_a[:K_ver] = cmd_vec
        full_a[K_ver:M] = rand_seq[:, t]
        obs_cur, _, bad_t = env.step(full_a)
        any_bad = any_bad | bad_t[:M]
        rep_qpos.append(env.qpos[0].detach().cpu().numpy().copy())

        o_sym = metric.encode_obs(obs_cur[:M])
        if is_self_loop:
            d_src = metric.paired_dist(o_sym, src_o)
            departed = departed | (d_src >= r_macro * 1.45)
        if passive_archive.shape[0] > 0:
            exc_t = metric.dist_matrix(o_sym, passive_archive).min(dim=1).values
            peak_exc = torch.maximum(peak_exc, exc_t)
        d_dst = metric.paired_dist(o_sym, dst_o)
        near_now = departed & (d_dst <= r_macro) & (~any_bad) & (t >= (T // 2 if is_self_loop else 2))
        first_t = torch.where(near_now & (~ever_near), torch.full_like(first_t, float(t + 1)), first_t)
        ever_near = ever_near | near_now
        # Sustained capture over final 6 closed-loop reflex steps eliminates 1-tick accelerometer spoofing!
        if t >= H_tot - 6:
            tail_d_acc += d_dst
            tail_cnt += 1

    hit = departed & (~any_bad) & ((tail_d_acc / max(1, tail_cnt)) <= r_macro)

    p_sk = float(hit[:K_ver].float().mean().item())
    p_rn = float(hit[K_ver:M].float().mean().item())
    if p_sk < 0.55:
        return None
    t_mean = float(first_t[:K_ver].mean().item())
    kl_prec = math.log(max(p_sk, 1e-3) / (p_rn + 0.01))
    pk_exc = float(peak_exc[:K_ver].mean().item())
    # Trick score = Macro-Basin KL Precision (bits/nats above random) * Peak Macro-Excursion * Landing Stability
    trick_score = max(0.0, kl_prec) * pk_exc * float(dst_hub["p_stay"])
    cut_t = min(len(rep_qpos), max(4, int(round(t_mean)) + 4))
    return {
        "src": int(src_hub["id"]),
        "dst": int(dst_hub["id"]),
        "act_seq": act_seq[:cut_t].detach().cpu() if cut_t <= T else torch.cat([act_seq.detach().cpu(), dst_hub["hold_act"].cpu().unsqueeze(0).repeat(cut_t - T, 1)], 0),
        "p_skill": p_sk,
        "p_rand": p_rn,
        "dt": t_mean,
        "effort": effort_acc / max(1, H_tot),
        "risk": -math.log(max(p_sk, 1e-3)),
        "kl_precision": max(0.0, kl_prec),
        "peak_excursion": pk_exc,
        "trick_score": trick_score,
        "qpos_snippet": np.stack(rep_qpos[:cut_t], axis=0),
    }


@torch.no_grad()
def optimize_bridge_mppi_cem(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    src_hub: dict[str, Any],
    dst_hub: dict[str, Any],
    horizon: int = 28,
    n_knots: int = 5,
    cem_iters: int = 8,
) -> torch.Tensor:
    """Focus all `N = 1,024` parallel worlds for `cem_iters` generations to bridge `src_hub -> dst_hub`."""
    N = env.num_envs
    wids = torch.arange(N, device=env.device)
    sq = src_hub["qpos"].unsqueeze(0).expand(N, -1)
    sv = src_hub["qvel"].unsqueeze(0).expand(N, -1)
    sa = src_hub["sact"].unsqueeze(0).expand(N, -1)
    dst_o = dst_hub["o_sym"].to(env.device).unsqueeze(0).expand(N, -1)
    dst_hold = dst_hub["hold_act"].to(env.device)

    mu = torch.linspace(0.0, 1.0, n_knots, device=env.device).view(n_knots, 1) * (
        dst_hold.unsqueeze(0) - src_hub["hold_act"].to(env.device).unsqueeze(0)
    ) + src_hub["hold_act"].to(env.device).unsqueeze(0)
    std = torch.full((n_knots, env.act_dim), 0.65, device=env.device)
    best_act_seq = knots_to_horizon(mu.unsqueeze(0), horizon).squeeze(0)
    best_cost = 1e9

    for _ in range(cem_iters):
        knots = torch.clamp(mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn((N, n_knots, env.act_dim), device=env.device), -1.0, 1.0)
        knots[0] = torch.clamp(mu, -1.0, 1.0)
        aseq = knots_to_horizon(knots, horizon)

        env.branch_from_snapshots(wids, sq, sv, sa, q_jitter=0.006, v_jitter=0.01)
        min_d = torch.full((N,), 1e6, device=env.device)
        any_bad = torch.zeros(N, dtype=torch.bool, device=env.device)
        for t in range(horizon):
            obs_t, _, bad_t = env.step(aseq[:, t], motor_noise_override=0.01, apply_sensor_noise=False)
            any_bad = any_bad | bad_t
            if t >= horizon // 3:
                ot_sym = metric.encode_obs(obs_t)
                dt = metric.paired_dist(ot_sym, dst_o)
                min_d = torch.minimum(min_d, dt)

        end_d = metric.paired_dist(metric.encode_obs(obs_t), dst_o)
        cost = 0.65 * min_d + 0.35 * end_d + torch.where(any_bad, torch.full_like(end_d, 40.0), torch.zeros_like(end_d))
        top_idx = torch.topk(cost, k=max(16, N // 16), largest=False).indices
        if float(cost[top_idx[0]].item()) < best_cost:
            best_cost = float(cost[top_idx[0]].item())
            best_act_seq = aseq[top_idx[0]].detach().clone()
        el_k = knots[top_idx]
        mu = el_k.mean(dim=0)
        std = el_k.std(dim=0).clamp(min=0.06, max=0.65)

    return best_act_seq


@torch.no_grad()
def optimize_trick_excursion_cem(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    launch_hub: dict[str, Any],
    all_hubs: list[dict[str, Any]],
    passive_archive: torch.Tensor,
    horizon: int = 26,
    n_knots: int = 5,
    cem_iters: int = 6,
) -> tuple[torch.Tensor, int]:
    """Launch from `launch_hub`: maximize peak macro-excursion subject to landing back inside ANY hub funnel."""
    N = env.num_envs
    wids = torch.arange(N, device=env.device)
    sq = launch_hub["qpos"].unsqueeze(0).expand(N, -1)
    sv = launch_hub["qvel"].unsqueeze(0).expand(N, -1)
    sa = launch_hub["sact"].unsqueeze(0).expand(N, -1)

    hub_os = torch.stack([h["o_sym"] for h in all_hubs], dim=0).to(env.device)  # (H_n, D_o)
    mu = torch.zeros((n_knots, env.act_dim), device=env.device)
    mu[-1] = launch_hub["hold_act"].to(env.device)
    std = torch.full((n_knots, env.act_dim), 0.80, device=env.device)

    best_seq = knots_to_horizon(mu.unsqueeze(0), horizon).squeeze(0)
    best_land_id = int(launch_hub["id"])
    best_obj = -1e9

    for _ in range(cem_iters):
        knots = torch.clamp(mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn((N, n_knots, env.act_dim), device=env.device), -1.0, 1.0)
        aseq = knots_to_horizon(knots, horizon)
        env.branch_from_snapshots(wids, sq, sv, sa, q_jitter=0.005, v_jitter=0.01)

        peak_exc = torch.zeros(N, device=env.device)
        peak_diff_launch = torch.zeros(N, device=env.device)
        launch_o = launch_hub["o_sym"].to(env.device).unsqueeze(0).expand(N, -1)
        any_bad = torch.zeros(N, dtype=torch.bool, device=env.device)

        for t in range(horizon):
            obs_t, _, bad_t = env.step(aseq[:, t], motor_noise_override=0.01, apply_sensor_noise=False)
            any_bad = any_bad | bad_t
            o_sym = metric.encode_obs(obs_t)
            peak_diff_launch = torch.maximum(peak_diff_launch, metric.paired_dist(o_sym, launch_o))
            if passive_archive.shape[0] > 0:
                peak_exc = torch.maximum(peak_exc, metric.dist_matrix(o_sym, passive_archive).min(dim=1).values)

        # Final 6 steps hold nearest hub to check clean landing!
        d_to_hubs = metric.dist_matrix(o_sym, hub_os)  # (N, H_n)
        min_hub_d, land_idx = d_to_hubs.min(dim=1)

        # Objective: high peak excursion & departure from launch, penalized strongly if failing to land near a hub
        land_pen = F.relu(min_hub_d - 2.2) * 3.0
        bad_pen = torch.where(any_bad, torch.full_like(peak_exc, 40.0), torch.zeros_like(peak_exc))
        score = peak_exc + 0.6 * peak_diff_launch - land_pen - bad_pen

        top_idx = torch.topk(score, k=max(16, N // 16), largest=True).indices
        if float(score[top_idx[0]].item()) > best_obj:
            best_obj = float(score[top_idx[0]].item())
            best_seq = aseq[top_idx[0]].detach().clone()
            best_land_id = int(all_hubs[int(land_idx[top_idx[0]].item())]["id"])
        el_k = knots[top_idx]
        mu = el_k.mean(dim=0)
        std = el_k.std(dim=0).clamp(min=0.08, max=0.75)

    return best_seq, best_land_id


# ----------------------------------------------------------------------
# 4B. Batched Parallel Kinodynamic PRM Local Steering & Verification
# ----------------------------------------------------------------------

@torch.no_grad()
def steer_knn_pairs_batch(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    src_balls: list[dict[str, Any]],
    dst_balls: list[dict[str, Any]],
    horizon: int = 28,
    n_knots: int = 5,
    cem_iters: int = 7,
) -> tuple[list[torch.Tensor], list[int], list[dict[str, Any]]]:
    """Steer `B` directed `(src_b -> dst_b)` ball pairs IN PARALLEL and harvest near-miss frontier snapshots."""
    B = len(src_balls)
    assert B > 0 and B == len(dst_balls)
    N = env.num_envs
    K_p = max(8, N // B)
    M = B * K_p
    wids = torch.arange(M, device=env.device)

    sq = torch.stack([s["qpos"] for s in src_balls], 0).to(env.device).unsqueeze(1).expand(B, K_p, -1).reshape(M, -1)
    sv = torch.stack([s["qvel"] for s in src_balls], 0).to(env.device).unsqueeze(1).expand(B, K_p, -1).reshape(M, -1)
    sa = torch.stack([s["sact"] for s in src_balls], 0).to(env.device).unsqueeze(1).expand(B, K_p, -1).reshape(M, -1)

    dst_o = torch.stack([d["o_sym"] for d in dst_balls], 0).to(env.device)
    dst_p2 = torch.stack([d.get("o_prev2", d["o_sym"]) for d in dst_balls], 0).to(env.device)
    dst_mov = torch.tensor([bool(d.get("is_moving", False)) for d in dst_balls], dtype=torch.bool, device=env.device)
    dst_hold = torch.stack([d["hold_act"] for d in dst_balls], 0).to(env.device)
    src_act = torch.stack([s["sact"] for s in src_balls], 0).to(env.device)

    dst_o_rep = dst_o.unsqueeze(1).expand(B, K_p, -1).reshape(M, -1)
    dst_p2_rep = dst_p2.unsqueeze(1).expand(B, K_p, -1).reshape(M, -1)
    dst_mov_rep = dst_mov.unsqueeze(1).expand(B, K_p).reshape(M)

    ramp = torch.linspace(0.0, 1.0, n_knots, device=env.device).view(1, n_knots, 1)
    mu = src_act.unsqueeze(1) + ramp * (dst_hold.unsqueeze(1) - src_act.unsqueeze(1))
    std = torch.full((B, n_knots, env.act_dim), 0.70, device=env.device)

    init_seqs = knots_to_horizon(mu, horizon)
    best_seqs = [init_seqs[b].detach().clone() for b in range(B)]
    best_cuts = [horizon for _ in range(B)]
    best_costs = [1e9 for _ in range(B)]
    full_a = env._neutral_action.unsqueeze(0).expand(N, env.act_dim).clone()
    n_el = max(4, K_p // 8)

    for _ in range(cem_iters):
        knots = torch.clamp(
            mu.unsqueeze(1) + std.unsqueeze(1) * torch.randn((B, K_p, n_knots, env.act_dim), device=env.device),
            -1.0,
            1.0,
        )
        knots[:, 0] = torch.clamp(mu, -1.0, 1.0)
        aseq = knots_to_horizon(knots.reshape(M, n_knots, env.act_dim), horizon)

        obs_0 = env.branch_from_snapshots(wids, sq, sv, sa, q_jitter=0.008, v_jitter=0.014)
        o_prev2 = metric.encode_obs(obs_0[:M])
        o_prev1 = o_prev2
        min_d = torch.full((M,), 1e6, device=env.device)
        best_t_w = torch.full((M,), horizon, dtype=torch.long, device=env.device)
        any_bad = torch.zeros(M, dtype=torch.bool, device=env.device)

        for t in range(horizon):
            full_a[:M] = aseq[:, t]
            obs_t, _, bad_t = env.step(full_a, motor_noise_override=0.01, apply_sensor_noise=False)
            any_bad = any_bad | bad_t[:M]
            ot_sym = metric.encode_obs(obs_t[:M])
            if t >= 4:
                dt = paired_delay_dist(metric, ot_sym, o_prev2, dst_o_rep, dst_p2_rep, dst_mov_rep)
                better = (dt < min_d) & (~any_bad)
                best_t_w = torch.where(better, torch.full_like(best_t_w, t + 1), best_t_w)
                min_d = torch.where(better, dt, min_d)
            o_prev2 = o_prev1
            o_prev1 = ot_sym

        end_d = paired_delay_dist(metric, ot_sym, o_prev2, dst_o_rep, dst_p2_rep, dst_mov_rep)
        # For stationary targets, prioritize final arrival state (`0.80 * end_d`) rather than transient 1-tick jerk spikes!
        blend = torch.where(dst_mov_rep, 0.85 * min_d + 0.15 * end_d, 0.22 * min_d + 0.78 * end_d)
        cost = blend + torch.where(any_bad, torch.full_like(blend, 40.0), torch.zeros_like(blend))

        cost_bk = cost.reshape(B, K_p)
        aseq_bk = aseq.reshape(B, K_p, horizon, env.act_dim)
        bt_bk = best_t_w.reshape(B, K_p)
        top_idx = torch.topk(cost_bk, k=n_el, dim=1, largest=False).indices

        for b in range(B):
            w0 = int(top_idx[b, 0].item())
            c0 = float(cost_bk[b, w0].item())
            if c0 < best_costs[b]:
                best_costs[b] = c0
                best_seqs[b] = aseq_bk[b, w0].detach().clone()
                best_cuts[b] = max(4, int(bt_bk[b, w0].item())) if bool(dst_mov[b].item()) else horizon

        el_k = torch.gather(knots, 1, top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, n_knots, env.act_dim))
        mu = el_k.mean(dim=1)
        std = el_k.std(dim=1).clamp(min=0.06, max=0.68)

    # Harvest near-miss forward rollout endpoints (0 extra physics steps!) for curved momentum detours
    end_snaps = env.get_snapshots()
    src_o_b = torch.stack([s["o_sym"] for s in src_balls], 0).to(env.device)
    d_init_b = metric.paired_dist(src_o_b, dst_o)
    ot_bk = o_prev1.reshape(B, K_p, -1)
    op2_bk = o_prev2.reshape(B, K_p, -1)
    end_d_bk = end_d.reshape(B, K_p)
    bad_bk = any_bad.reshape(B, K_p)

    near_misses: list[dict[str, Any]] = []
    for b in range(B):
        w0 = int(top_idx[b, 0].item())
        if bool(bad_bk[b, w0].item()):
            continue
        wg = b * K_p + w0
        d_ini = float(d_init_b[b].item())
        d_fin = float(end_d_bk[b, w0].item())
        d_step = float(metric.paired_dist(ot_bk[b, w0 : w0 + 1], src_o_b[b : b + 1]).item())
        # Keep genuine partial-bridge trajectories that advanced >= 1.8 units and closed >= 22% of the gap
        if d_step >= 1.8 and d_fin < 0.78 * d_ini and d_fin > 1.3:
            near_misses.append(
                {
                    "qpos": end_snaps["qpos"][wg].detach().cpu(),
                    "qvel": end_snaps["qvel"][wg].detach().cpu(),
                    "sact": end_snaps["smoothed_action"][wg].detach().cpu(),
                    "o_sym": ot_bk[b, w0].detach().cpu(),
                    "o_prev2": op2_bk[b, w0].detach().cpu(),
                    "parent_hub": int(src_balls[b]["id"]),
                    "traj_acts": aseq_bk[b, w0].detach().cpu(),
                    "progress": d_ini - d_fin,
                    "seed_arm": "near_miss",
                    "uses": 0,
                }
            )

    return best_seqs, best_cuts, near_misses


@torch.no_grad()
def verify_ball_edges_batch(
    env: UniversalMjWarpEnv,
    metric: ScaleFreeExafferentMetric,
    src_balls: list[dict[str, Any]],
    dst_balls: list[dict[str, Any]],
    act_seqs: list[torch.Tensor],
    cut_ts: list[int],
    passive_archive: torch.Tensor,
    min_p_skill: float = 0.58,
) -> list[dict[str, Any]]:
    """Verify `B` ball-to-ball transitions IN PARALLEL (`32` noisy + `32` random worlds per pair)."""
    B = len(src_balls)
    if B == 0:
        return []
    K_ver = 32
    W_pair = 2 * K_ver
    M = B * W_pair
    assert M <= env.num_envs
    wids = torch.arange(M, device=env.device)

    H_max = max(cut_ts) + 12
    r_fb = 2

    sq = torch.stack([s["qpos"] for s in src_balls], 0).to(env.device).unsqueeze(1).expand(B, W_pair, -1).reshape(M, -1)
    sv = torch.stack([s["qvel"] for s in src_balls], 0).to(env.device).unsqueeze(1).expand(B, W_pair, -1).reshape(M, -1)
    sa = torch.stack([s["sact"] for s in src_balls], 0).to(env.device).unsqueeze(1).expand(B, W_pair, -1).reshape(M, -1)

    src_o = torch.stack([s["o_sym"] for s in src_balls], 0).to(env.device).unsqueeze(1).expand(B, W_pair, -1).reshape(M, -1)
    dst_o_b = torch.stack([d["o_sym"] for d in dst_balls], 0).to(env.device)
    dst_p2_b = torch.stack([d.get("o_prev2", d["o_sym"]) for d in dst_balls], 0).to(env.device)
    dst_fl_b = torch.stack([d.get("o_flow", d["o_sym"]) for d in dst_balls], 0).to(env.device)
    dst_mov_b = torch.tensor([bool(d.get("is_moving", False)) for d in dst_balls], dtype=torch.bool, device=env.device)
    dst_r_b = torch.tensor([float(d["r_funnel"]) for d in dst_balls], dtype=torch.float32, device=env.device)
    is_self_b = torch.tensor([int(s["id"]) == int(d["id"]) for s, d in zip(src_balls, dst_balls)], dtype=torch.bool, device=env.device)
    cut_b = torch.tensor(cut_ts, dtype=torch.long, device=env.device)

    dst_o_rep = dst_o_b.unsqueeze(1).expand(B, W_pair, -1).reshape(M, -1)
    dst_p2_rep = dst_p2_b.unsqueeze(1).expand(B, W_pair, -1).reshape(M, -1)
    dst_fl_rep = dst_fl_b.unsqueeze(1).expand(B, W_pair, -1).reshape(M, -1)
    dst_mov_rep = dst_mov_b.unsqueeze(1).expand(B, W_pair).reshape(M)
    r_ball_rep = torch.where(
        dst_mov_b, torch.clamp(dst_r_b, max=1.90), torch.clamp(dst_r_b * 1.08, min=1.80, max=2.45)
    ).unsqueeze(1).expand(B, W_pair).reshape(M)
    is_self_rep = is_self_b.unsqueeze(1).expand(B, W_pair).reshape(M)
    cut_rep = cut_b.unsqueeze(1).expand(B, W_pair).reshape(M)

    # Pre-pack open-loop schedule & closed-loop destination reflex matrices
    sched = torch.zeros((B, H_max, env.act_dim), device=env.device)
    dst_hold = torch.stack([d["hold_act"] for d in dst_balls], 0).to(env.device)
    dst_U = torch.stack(
        [d["fb_U"] if d.get("fb_U") is not None else torch.zeros((env.act_dim, r_fb)) for d in dst_balls], 0
    ).to(env.device)
    dst_V = torch.stack(
        [d["fb_V"] if d.get("fb_V") is not None else torch.zeros((env.obs_dim, r_fb)) for d in dst_balls], 0
    ).to(env.device)
    for b in range(B):
        ct = min(cut_ts[b], int(act_seqs[b].shape[0]))
        sched[b, :ct] = act_seqs[b][:ct].to(env.device)
        sched[b, ct:] = dst_hold[b].unsqueeze(0)

    rand_seq = knots_to_horizon(
        torch.empty((B * K_ver, 4, env.act_dim), device=env.device).uniform_(-1.0, 1.0), H_max
    ).reshape(B, K_ver, H_max, env.act_dim)

    obs_cur = env.branch_from_snapshots(wids, sq, sv, sa, q_jitter=0.012, v_jitter=0.018)
    o_prev2 = metric.encode_obs(obs_cur[:M])
    o_prev1 = o_prev2

    departed = ~is_self_rep.clone()
    d_dst_hist: list[torch.Tensor] = []
    mov_hit = torch.zeros(M, dtype=torch.bool, device=env.device)
    stat_tail_sum = torch.zeros(M, device=env.device)
    stat_tail_cnt = torch.zeros(M, device=env.device)
    first_t = torch.full((M,), float(H_max), device=env.device)
    peak_exc = torch.zeros(M, device=env.device)
    any_bad = torch.zeros(M, dtype=torch.bool, device=env.device)
    eff_sum = torch.zeros(B, device=env.device)
    rep_qpos: list[np.ndarray] = []
    full_a = env._neutral_action.unsqueeze(0).expand(env.num_envs, env.act_dim).clone()

    dst_hold_sk = dst_hold.unsqueeze(1).expand(B, K_ver, -1).reshape(B * K_ver, -1)
    dst_o_sk = dst_o_b.unsqueeze(1).expand(B, K_ver, -1).reshape(B * K_ver, -1)
    dst_U_sk = dst_U.unsqueeze(1).expand(B, K_ver, -1, -1).reshape(B * K_ver, env.act_dim, r_fb)
    dst_V_sk = dst_V.unsqueeze(1).expand(B, K_ver, -1, -1).reshape(B * K_ver, env.obs_dim, r_fb)
    cut_sk = cut_b.unsqueeze(1).expand(B, K_ver)

    for t in range(H_max):
        obs_bw = obs_cur[:M].reshape(B, W_pair, -1)
        o_sk_in = metric.encode_obs(obs_bw[:, :K_ver].reshape(B * K_ver, -1))
        fb = torch.bmm(dst_U_sk, torch.bmm(dst_V_sk.transpose(1, 2), (o_sk_in - dst_o_sk).unsqueeze(-1))).squeeze(-1)
        reflex_cmd = torch.clamp(dst_hold_sk + 0.35 * torch.tanh(fb), -1.0, 1.0).reshape(B, K_ver, -1)
        open_cmd = sched[:, t].unsqueeze(1).expand(B, K_ver, -1)
        use_open = (t < cut_sk).unsqueeze(-1)
        cmd_sk = torch.where(use_open, open_cmd, reflex_cmd)
        eff_sum += cmd_sk.pow(2).mean(dim=(1, 2))

        cmd_pair = torch.cat([cmd_sk, rand_seq[:, :, t]], dim=1).reshape(M, -1)
        full_a[:M] = cmd_pair
        obs_cur, _, bad_t = env.step(full_a)
        any_bad = any_bad | bad_t[:M]
        rep_qpos.append(env.qpos[:M:W_pair].detach().cpu().numpy().copy())  # (B, nq)

        o_sym = metric.encode_obs(obs_cur[:M])
        if bool(is_self_b.any()):
            d_src = metric.paired_dist(o_sym, src_o)
            departed = departed | (d_src >= r_ball_rep * 1.45)
        if passive_archive.shape[0] > 0:
            exc_t = metric.dist_matrix(o_sym, passive_archive).min(dim=1).values
            peak_exc = torch.maximum(peak_exc, exc_t)

        d_dst = paired_delay_dist(metric, o_sym, o_prev2, dst_o_rep, dst_p2_rep, dst_mov_rep)
        min_req = torch.where(is_self_rep, cut_rep // 2, torch.full_like(cut_rep, 3))

        # 1. Moving-ball verification: 3-point tube (`o_{t-6}, o_{t-4}` matched `dst`, AND 4 ticks later `o_t` matches `dst.o_flow`!)
        d_dst_hist.append(d_dst)
        if t >= 6 and bool(dst_mov_b.any()):
            was_in_dst = dst_mov_rep & departed & (d_dst_hist[t - 4] <= r_ball_rep) & (~any_bad)
            if bool(was_in_dst.any()):
                d_fl = metric.paired_dist(o_sym, dst_fl_rep)
                ok_fl = was_in_dst & (d_fl <= r_ball_rep * 1.35)
                first_t = torch.where(ok_fl & (~mov_hit), torch.full_like(first_t, float(t - 3)), first_t)
                mov_hit = mov_hit | ok_fl

        # 2. Stationary-funnel verification: sustained closed-loop capture over the last 6 dwell steps `[cut_b + 6 .. cut_b + 11]`!
        in_stat_tail = (~dst_mov_rep) & (t >= (cut_rep + 6)) & (t < (cut_rep + 12))
        if bool(in_stat_tail.any()):
            stat_tail_sum = torch.where(in_stat_tail, stat_tail_sum + d_dst, stat_tail_sum)
            stat_tail_cnt = torch.where(in_stat_tail, stat_tail_cnt + 1.0, stat_tail_cnt)
            near_stat = (~dst_mov_rep) & departed & (d_dst <= r_ball_rep) & (~any_bad) & ((t + 1) >= min_req)
            first_t = torch.where(near_stat & (first_t >= float(H_max)), torch.full_like(first_t, float(t + 1)), first_t)

        o_prev2 = o_prev1
        o_prev1 = o_sym

    stat_hit = (~dst_mov_rep) & departed & (~any_bad) & (stat_tail_cnt > 0) & ((stat_tail_sum / torch.clamp(stat_tail_cnt, min=1.0)) <= r_ball_rep)
    hit = torch.where(dst_mov_rep, mov_hit & (~any_bad), stat_hit)

    hit_bw = hit.reshape(B, W_pair)
    ft_bw = first_t.reshape(B, W_pair)
    pk_bw = peak_exc.reshape(B, W_pair)
    rep_arr = np.stack(rep_qpos, axis=1)  # (B, H_max, nq)

    verified: list[dict[str, Any]] = []
    for b in range(B):
        p_sk = float(hit_bw[b, :K_ver].float().mean().item())
        p_rn = float(hit_bw[b, K_ver:].float().mean().item())
        if p_sk < min_p_skill:
            continue
        hit_times = ft_bw[b, :K_ver][hit_bw[b, :K_ver]]
        t_mean = float(hit_times.mean().item()) if hit_times.numel() > 0 else float(cut_ts[b])
        kl_prec = math.log(max(p_sk, 1e-3) / (p_rn + 0.01))
        pk_exc = float(pk_bw[b, :K_ver].mean().item())
        dst_h = dst_balls[b]
        stab = float(dst_h.get("tube_coherence", 0.8)) if dst_h.get("is_moving", False) else float(dst_h["p_stay"])
        trick_score = max(0.0, kl_prec) * pk_exc * stab
        pad_tail = 1 if dst_h.get("is_moving", False) else 0
        cut_out = min(H_max, max(3, int(cut_ts[b]) + pad_tail))
        verified.append(
            {
                "src": int(src_balls[b]["id"]),
                "dst": int(dst_h["id"]),
                "act_seq": sched[b, :cut_out].detach().cpu().clone(),
                "p_skill": p_sk,
                "p_rand": p_rn,
                "dt": t_mean,
                "effort": float(eff_sum[b].item()) / max(1, H_max),
                "risk": -math.log(max(p_sk, 1e-3)),
                "kl_precision": max(0.0, kl_prec),
                "peak_excursion": pk_exc,
                "trick_score": trick_score,
                "qpos_snippet": rep_arr[b, :cut_out].copy(),
            }
        )
    return verified


def prune_pareto_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep up to 4 Pareto-extreme verified edges per `(src, dst)` (`fastest`, `lowest-effort`, `safest`, `highest-trick`)."""
    by_pair: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for e in edges:
        by_pair.setdefault((int(e["src"]), int(e["dst"])), []).append(e)
    kept: list[dict[str, Any]] = []
    for (u, v), elist in by_pair.items():
        if u == v:
            best_self = max(elist, key=lambda x: float(x.get("trick_score", 0.0)))
            if float(best_self.get("trick_score", 0.0)) > 0.25:
                kept.append(best_self)
            continue
        if len(elist) <= 2:
            kept.extend(elist)
            continue
        picks = [
            min(elist, key=lambda x: float(x["dt"]) / max(float(x["p_skill"]), 0.1)),
            min(elist, key=lambda x: float(x["dt"]) * (0.3 + 2.5 * float(x["effort"])) + 4.0 * float(x["risk"])),
            min(elist, key=lambda x: 10.0 * float(x["risk"]) + 0.15 * float(x["dt"])),
            max(elist, key=lambda x: float(x.get("trick_score", 0.0))),
        ]
        seen_ids: set[int] = set()
        for p in picks:
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                kept.append(p)
    return kept


def compute_percolation_stats(V: int, edges: list[dict[str, Any]], hubs: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact graph percolation & ergodicity diagnostics on the static Markovian ball graph (CUDA-accelerated at large V)."""
    adj = np.zeros((V, V), dtype=bool)
    np.fill_diagonal(adj, True)
    n_dir_edges = 0
    for e in edges:
        u, v = int(e["src"]), int(e["dst"])
        if 0 <= u < V and 0 <= v < V:
            if u != v and not adj[u, v]:
                n_dir_edges += 1
            adj[u, v] = True

    if V >= 160 and torch.cuda.is_available():
        r_t = torch.as_tensor(adj, dtype=torch.bool, device="cuda")
        w_t = r_t | r_t.T
        for k in range(V):
            r_t |= r_t[:, k : k + 1] & r_t[k : k + 1, :]
            w_t |= w_t[:, k : k + 1] & w_t[k : k + 1, :]
        reach = r_t.cpu().numpy()
        w_reach = w_t.cpu().numpy()
    else:
        reach = adj.copy()
        for k in range(V):
            reach |= reach[:, k : k + 1] & reach[k : k + 1, :]
        w_reach = adj | adj.T
        for k in range(V):
            w_reach |= w_reach[:, k : k + 1] & w_reach[k : k + 1, :]

    largest_wcc = int(w_reach.sum(axis=1).max()) if V > 0 else 0
    scc_mat = reach & reach.T
    largest_scc = int(scc_mat.sum(axis=1).max()) if V > 0 else 0

    orig_reach_mask = reach[0] if V > 0 else np.zeros(0, dtype=bool)
    n_orig_reach = int(orig_reach_mask.sum())
    n_ret_orig = int((orig_reach_mask & reach[:, 0]).sum()) if V > 0 else 0
    n_moving = sum(1 for h in hubs if h.get("is_moving", False))

    return {
        "n_balls": V,
        "n_stationary": V - n_moving,
        "n_moving": n_moving,
        "n_unique_edges": n_dir_edges,
        "mean_out_degree": float(n_dir_edges) / max(1, V),
        "largest_wcc_frac": float(largest_wcc) / max(1, V),
        "largest_scc_frac": float(largest_scc) / max(1, V),
        "origin_reach_frac": float(n_orig_reach) / max(1, V),
        "return_to_origin_frac": float(n_ret_orig) / max(1, n_orig_reach),
        "reach_matrix": reach,
        "direct_adj": adj,
    }


def select_knn_percolation_pairs(
    hubs: list[dict[str, Any]],
    perc: dict[str, Any],
    metric: ScaleFreeExafferentMetric,
    attempted_pairs: set[tuple[int, int]],
    n_select: int = 64,
    k_neighbors: int = 12,
    comp_fail_counts: dict[tuple[int, int], int] | None = None,
    rng: np.random.Generator | None = None,
    concept_cut_pairs: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Soft Exploration-Exploitation `k`-NN pair selection with UCB component-diode decay & Concept-Cut priority."""
    V = len(hubs)
    if V < 2:
        return [], np.zeros(V, dtype=np.int32)
    all_o = torch.stack([h["o_sym"] for h in hubs], 0).to(metric.device)
    all_flow = torch.stack([h.get("o_flow", h["o_sym"]) for h in hubs], 0).to(metric.device)
    d_oo = metric.dist_matrix(all_o, all_o).cpu().numpy()
    d_fo = metric.dist_matrix(all_flow, all_o).cpu().numpy()
    d_kino = np.minimum(d_fo, 0.70 * d_fo + 0.30 * d_oo)
    np.fill_diagonal(d_kino, 1e6)

    reach = perc["reach_matrix"]
    scc_mat = reach & reach.T
    comp_id = np.full(V, -1, dtype=np.int32)
    for i in range(V):
        if comp_id[i] < 0:
            members = np.where(scc_mat[i])[0]
            rep_cid = int(members.min())
            comp_id[members] = rep_cid

    k_sp = min(3, V - 1)
    sparsity = np.partition(d_oo, k_sp, axis=1)[:, k_sp] if k_sp >= 1 else np.ones(V, dtype=np.float32)

    adj = perc["direct_adj"]
    out_deg = adj.sum(axis=1) - 1
    in_deg = adj.sum(axis=0) - 1
    reach0 = reach[0]

    selected: list[tuple[int, int]] = []
    sel_set: set[tuple[int, int]] = set()
    src_counts: dict[int, int] = {}
    dst_counts: dict[int, int] = {}

    def _can_pick(u: int, v: int, max_per_node: int = 4) -> bool:
        if u == v or adj[u, v] or (u, v) in attempted_pairs or (u, v) in sel_set:
            return False
        if src_counts.get(u, 0) >= max_per_node or dst_counts.get(v, 0) >= max_per_node:
            return False
        return True

    def _add(u: int, v: int) -> None:
        selected.append((u, v))
        sel_set.add((u, v))
        src_counts[u] = src_counts.get(u, 0) + 1
        dst_counts[v] = dst_counts.get(v, 0) + 1

    def _diode_pen(u: int, v: int) -> float:
        if comp_fail_counts is None:
            return 1.0
        cf = comp_fail_counts.get((int(comp_id[u]), int(comp_id[v])), 0)
        return math.sqrt(1.0 + 0.45 * float(cf))

    def _soft_jit() -> float:
        return float(math.exp(0.16 * rng.standard_normal())) if rng is not None else 1.0

    # Quota 0: Explicit Recursive-Hierarchy Macro-Concept Cuts (up to 6 top unbridged family pairs -> first long-horizon chunk!)
    if concept_cut_pairs:
        for u_c, v_c in concept_cut_pairs:
            if len(selected) >= min(6, n_select // 6):
                break
            if 0 <= u_c < V and 0 <= v_c < V and not reach[u_c, v_c] and _can_pick(u_c, v_c, max_per_node=3):
                _add(u_c, v_c)

    # Quota 1 (~34%): Frontier Percolation Cut (`Origin-Reachable -> Unreachable`) vectorized for large V
    q1_target = int(round(0.34 * n_select))
    orig_us = np.where(reach0)[0]
    unr_vs = np.where(~reach0)[0]
    cut_cands: list[tuple[float, int, int]] = []
    if len(orig_us) > 0 and len(unr_vs) > 0:
        sub_d = d_kino[np.ix_(orig_us, unr_vs)]
        k_top_u = min(12, len(orig_us))
        best_u_rows = np.argpartition(sub_d, k_top_u - 1, axis=0)[:k_top_u]
        for j_col, v in enumerate(unr_vs):
            v_int = int(v)
            val_bonus = 1.0 + 0.12 * float(hubs[v_int]["active_leverage"]) + 0.22 * float(sparsity[v_int])
            for r_i in best_u_rows[:, j_col]:
                u_int = int(orig_us[int(r_i)])
                if not _can_pick(u_int, v_int):
                    continue
                sc = (float(d_kino[u_int, v_int]) * _diode_pen(u_int, v_int) / val_bonus) * _soft_jit()
                cut_cands.append((sc, u_int, v_int))
    cut_cands.sort(key=lambda x: x[0])
    for _, u, v in cut_cands:
        if len(selected) >= q1_target:
            break
        if _can_pick(u, v, max_per_node=3):
            _add(u, v)

    # Quota 2 (~36%): Local `k`-NN Roadmap across ALL balls (including `island -> island` & `moving <-> stationary`)
    q2_target = len(selected) + int(round(0.36 * n_select))
    knn_cands: list[tuple[float, int, int]] = []
    k_eff = min(k_neighbors, V - 1)
    for u in range(V):
        nbrs = np.argsort(d_kino[u])[:k_eff]
        for v_i in nbrs:
            v = int(v_i)
            if not _can_pick(u, v):
                continue
            deg_pen = (1.0 + 0.28 * float(out_deg[u])) * (1.0 + 0.18 * float(in_deg[v]))
            mov_bonus = 0.85 if (hubs[u].get("is_moving", False) or hubs[v].get("is_moving", False)) else 1.0
            sp_bonus = 1.0 / (1.0 + 0.15 * float(sparsity[v]))
            knn_cands.append((float(d_kino[u, v]) * deg_pen * mov_bonus * sp_bonus * _diode_pen(u, v) * _soft_jit(), u, v))
    for v in range(V):
        if in_deg[v] <= 1 and (hubs[v]["active_leverage"] >= 1.5 or sparsity[v] >= 3.0):
            preds = np.argsort(d_kino[:, v])[: min(8, V - 1)]
            for u_i in preds:
                u = int(u_i)
                if _can_pick(u, v):
                    knn_cands.append((float(d_kino[u, v]) * 0.82 * _diode_pen(u, v) * _soft_jit(), u, v))
    knn_cands.sort(key=lambda x: x[0])
    for _, u, v in knn_cands:
        if len(selected) >= q2_target:
            break
        if _can_pick(u, v, max_per_node=4):
            _add(u, v)

    # Quota 3 (~30%): Ergodic SCC Return & Cycle Closure
    all_pass = torch.stack([h.get("o_passive", h["o_sym"]) for h in hubs], 0).to(metric.device)
    d_po = metric.dist_matrix(all_pass, all_o).cpu().numpy()
    d_ret = np.minimum(d_kino, 0.65 * d_po + 0.35 * d_oo)
    np.fill_diagonal(d_ret, 1e6)
    ret0 = reach[:, 0]

    cyc_cands: list[tuple[float, int, int]] = []
    for u in range(V):
        nbrs = set(int(x) for x in np.argsort(d_ret[u])[: min(16, V - 1)])
        if not ret0[u]:
            ret_targets = [v for v in range(V) if ret0[v] and v != u]
            ret_targets.sort(key=lambda v: float(d_ret[u, v]))
            nbrs.update(ret_targets[:4])
        for v in nbrs:
            if not _can_pick(u, v, max_per_node=5):
                continue
            closes_orig_scc = bool(reach0[u] and ret0[v] and not ret0[u])
            closes_local_scc = bool(reach[v, u] and not reach[u, v])
            opens_new = bool(not reach[u, v])
            w_mult = 0.42 if closes_orig_scc else (0.55 if closes_local_scc else (0.85 if opens_new else 1.40))
            cyc_cands.append((float(d_ret[u, v]) * w_mult * _diode_pen(u, v) * _soft_jit(), u, v))
    cyc_cands.sort(key=lambda x: x[0])
    for _, u, v in cyc_cands:
        if len(selected) >= n_select:
            break
        if _can_pick(u, v, max_per_node=5):
            _add(u, v)

    # Auto-widen neighborhood search (`k -> 56`) when local `k`-NN saturates on mature multi-hour atlases!
    if len(selected) < n_select and V >= 4:
        k_wide = min(56, V - 1)
        wide_cands: list[tuple[float, int, int]] = []
        for u in range(V):
            nbrs_w = np.argpartition(d_kino[u], k_wide - 1)[:k_wide]
            for v_i in nbrs_w:
                v = int(v_i)
                if not _can_pick(u, v, max_per_node=5):
                    continue
                cross_bonus = 0.62 if not reach[u, v] else 1.15
                wide_cands.append((float(d_kino[u, v]) * cross_bonus * _diode_pen(u, v) * _soft_jit(), u, v))
        wide_cands.sort(key=lambda x: x[0])
        for _, u, v in wide_cands:
            if len(selected) >= n_select:
                break
            if _can_pick(u, v, max_per_node=5):
                _add(u, v)

    return selected, comp_id


# ----------------------------------------------------------------------
# 5. Scale-Free Quantile Contraction Hierarchy & Multi-Criteria APSP
# ----------------------------------------------------------------------

def build_quantile_contraction_hierarchy(
    hubs: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    metric: ScaleFreeExafferentMetric,
    max_top_concepts: int = 7,
) -> dict[str, Any]:
    """Build parameter-free Contraction Hierarchy (`1/3` compression per layer -> `<= 7` Top Concepts)."""
    V = len(hubs)
    in_deg = np.zeros(V, dtype=np.float32)
    out_deg = np.zeros(V, dtype=np.float32)
    for e in edges:
        if e["src"] != e["dst"]:
            out_deg[e["src"]] += e["p_skill"]
            in_deg[e["dst"]] += e["p_skill"]

    # Hourglass Centrality = Stay * sqrt((1 + InFunnel) * (1 + OutCone)) * (1 + ActiveLeverage)
    for i, h in enumerate(hubs):
        hg = float(h["p_stay"]) * math.sqrt((1.0 + float(in_deg[i])) * (1.0 + float(out_deg[i]))) * (
            1.0 + float(h["active_leverage"])
        )
        # Slight bonus for Origin-connected hubs so top concepts prioritize executable continent
        h["in_funnel"] = float(in_deg[i])
        h["out_cone"] = float(out_deg[i])
        h["hourglass_centrality"] = hg * (1.25 if h["reachable_from_origin"] else 0.85)

    all_o = torch.stack([h["o_sym"] for h in hubs], dim=0).to(metric.device)
    d_mat = metric.dist_matrix(all_o, all_o).cpu().numpy()

    layers: list[dict[str, Any]] = [{"level": 0, "nodes": list(range(V))}]
    cur_nodes = list(range(V))
    lvl = 0
    while len(cur_nodes) > max_top_concepts and lvl < 6:
        lvl += 1
        target_k = max(min(max_top_concepts, len(cur_nodes) - 1), int(math.ceil(len(cur_nodes) / 2.6)))
        if target_k >= len(cur_nodes):
            break
        # Farthest-point + Hourglass-Centrality quantile promotion (always include Origin #0 or top-centrality root)
        ranked = sorted(cur_nodes, key=lambda idx: hubs[idx]["hourglass_centrality"], reverse=True)
        promoted = [ranked[0]]
        # Ensure Origin's passive sink basin AND top distant unbridged islands are visible at the Concept layer!
        if 0 in cur_nodes and 0 not in promoted and target_k >= 3:
            promoted.append(0)
        unbridged_cands = [c for c in cur_nodes if not hubs[c]["reachable_from_origin"] and c not in promoted]
        if unbridged_cands and len(promoted) < target_k:
            best_isl = max(
                unbridged_cands,
                key=lambda c: min(float(d_mat[c, p]) for p in promoted) * (1.0 + hubs[c]["active_leverage"]),
            )
            promoted.append(best_isl)
        while len(promoted) < target_k:
            best_cand = None
            best_val = -1.0
            for c in ranked:
                if c in promoted:
                    continue
                min_d_p = min(float(d_mat[c, p]) for p in promoted)
                # Rank-product free of magic scale: distance * log(2 + centrality)
                val = min_d_p * math.log(2.0 + hubs[c]["hourglass_centrality"])
                if val > best_val:
                    best_val = val
                    best_cand = c
            if best_cand is None:
                break
            promoted.append(best_cand)
        promoted.sort(key=lambda idx: hubs[idx]["hourglass_centrality"], reverse=True)
        layers.append({"level": lvl, "nodes": promoted})
        cur_nodes = promoted

    # Ensure top distinct high-irreversibility unbridged island(s) are visible at the top Concept layer!
    all_unbridged = [h["id"] for h in hubs if not h["reachable_from_origin"] and h["id"] not in cur_nodes]
    if all_unbridged:
        best_global_isl = max(
            all_unbridged,
            key=lambda c: float(d_mat[c, 0]) * float(hubs[c]["p_stay"]) * (1.0 + float(hubs[c]["active_leverage"]))
            * (1.0 + float(out_deg[c]) + float(in_deg[c])),
        )
        if len(cur_nodes) >= max_top_concepts:
            drop_c = min([c for c in cur_nodes if c != 0], key=lambda c: hubs[c]["hourglass_centrality"])
            cur_nodes = [c for c in cur_nodes if c != drop_c] + [best_global_isl]
        else:
            cur_nodes = cur_nodes + [best_global_isl]
        layers[-1]["nodes"] = cur_nodes

    # Assign every Layer-0 hub to its nearest Top-Level Concept (Voronoi / Contraction Cluster)
    top_concepts = layers[-1]["nodes"]
    assignments: dict[int, list[int]] = {c: [] for c in top_concepts}
    for i in range(V):
        nearest_c = min(top_concepts, key=lambda c: float(d_mat[i, c]))
        hubs[i]["top_concept"] = int(nearest_c)
        assignments[nearest_c].append(i)

    return {"layers": layers, "top_concepts": top_concepts, "clusters": assignments, "d_mat": d_mat}


def build_commute_medoid_hierarchy(
    hubs: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    metric: ScaleFreeExafferentMetric,
    max_top_concepts: int = 10,
) -> dict[str, Any]:
    """Recursive multi-layer graph partition by Round-Trip Commute Distance `D(u->v) + D(v->u)` + PAM Medoid Tree."""
    V = len(hubs)
    in_deg = np.zeros(V, dtype=np.float32)
    out_deg = np.zeros(V, dtype=np.float32)
    for e in edges:
        u, v = int(e["src"]), int(e["dst"])
        if 0 <= u < V and 0 <= v < V and u != v:
            out_deg[u] += float(e["p_skill"])
            in_deg[v] += float(e["p_skill"])
    for i, h in enumerate(hubs):
        h["in_funnel"] = float(in_deg[i])
        h["out_cone"] = float(out_deg[i])
        stab = float(h.get("tube_coherence", 0.8)) if h.get("is_moving", False) else float(h["p_stay"])
        h["hourglass_centrality"] = stab * math.sqrt((1.0 + float(in_deg[i])) * (1.0 + float(out_deg[i]))) * (
            1.0 + float(h["active_leverage"])
        )

    all_o = torch.stack([h["o_sym"] for h in hubs], dim=0).to(metric.device)
    all_fl = torch.stack([h.get("o_flow", h["o_sym"]) for h in hubs], dim=0).to(metric.device)
    d_sensor = metric.dist_matrix(all_o, all_o).cpu().numpy()
    d_flow = metric.dist_matrix(all_fl, all_o).cpu().numpy()
    d_kino = np.minimum(d_flow, 0.70 * d_flow + 0.30 * d_sensor)
    np.fill_diagonal(d_kino, 1e6)

    d_time, nxt_time, be_time = query_apsp_custom_weight(V, edges, mode="time")

    finite_uv = d_time < 1e5
    finite_rt = finite_uv & finite_uv.T
    d_rt = d_time + d_time.T
    max_rt = float(d_rt[finite_rt].max()) if bool(finite_rt.any()) else 80.0
    max_rt = max(max_rt, 30.0)

    d_comm = np.empty((V, V), dtype=np.float64)
    one_way = finite_uv ^ finite_uv.T
    min_dir = np.minimum(d_time, d_time.T)
    d_comm[:] = 1.30 * max_rt + 3.5 * d_sensor
    d_comm[one_way] = 0.95 * max_rt + 0.35 * min_dir[one_way] + 2.5 * d_sensor[one_way]
    d_comm[finite_rt] = d_rt[finite_rt]
    np.fill_diagonal(d_comm, 0.0)

    d_dir_eff = np.where(finite_uv, d_time, 1.15 * max_rt + 3.0 * d_sensor)
    d_med_cost = 0.65 * d_dir_eff + 0.35 * d_dir_eff.T

    scc_sizes = finite_rt.sum(axis=1)
    cur_mass = {
        i: (1.0 + 0.15 * float(hubs[i]["active_leverage"])) * (1.30 if scc_sizes[i] > 1 else 0.75)
        for i in range(V)
    }
    cur_members: dict[int, list[int]] = {i: [i] for i in range(V)}

    def _compute_layer_macro_edges(layer_medoids: list[int], fam_map: dict[int, list[int]]) -> list[dict[str, Any]]:
        ball_to_med: dict[int, int] = {}
        for med_id, mems in fam_map.items():
            for b_id in mems:
                ball_to_med[int(b_id)] = int(med_id)
        direct_cnt: dict[tuple[int, int], int] = {}
        direct_flux: dict[tuple[int, int], float] = {}
        for e in edges:
            u_b, v_b = int(e["src"]), int(e["dst"])
            mu, mv = ball_to_med.get(u_b, -1), ball_to_med.get(v_b, -1)
            if mu >= 0 and mv >= 0 and mu != mv:
                direct_cnt[(mu, mv)] = direct_cnt.get((mu, mv), 0) + 1
                direct_flux[(mu, mv)] = direct_flux.get((mu, mv), 0.0) + float(e["p_skill"])

        m_edges: list[dict[str, Any]] = []
        for ma in layer_medoids:
            for mb in layer_medoids:
                if ma == mb:
                    continue
                d_cnt = direct_cnt.get((ma, mb), 0)
                flux = direct_flux.get((ma, mb), 0.0)
                has_path = bool(finite_uv[ma, mb])
                if not has_path and d_cnt == 0:
                    continue
                p_e = extract_path(nxt_time, be_time, ma, mb) if has_path else []
                cum_p = float(np.prod([float(x["p_skill"]) for x in p_e])) if p_e else 0.0
                dt_s = float(sum(float(x["dt"]) for x in p_e)) * 0.04 if p_e else 0.0
                m_eff = float(np.mean([float(x["effort"]) for x in p_e])) if p_e else 0.0
                m_edges.append(
                    {
                        "src": int(ma),
                        "dst": int(mb),
                        "direct_family_edges": int(d_cnt),
                        "family_flux": float(flux),
                        "medoid_reachable": has_path,
                        "n_hops": len(p_e),
                        "time_s": dt_s,
                        "cum_prob": cum_p,
                        "mean_effort": m_eff,
                        "path_balls": ([int(ma)] + [int(x["dst"]) for x in p_e]) if p_e else [],
                    }
                )
        m_edges.sort(key=lambda x: (-x["family_flux"], x["time_s"] if x["time_s"] > 0 else 999.0))
        return m_edges

    layers: list[dict[str, Any]] = [
        {
            "level": 0,
            "nodes": list(range(V)),
            "masses": {i: float(cur_mass[i]) for i in range(V)},
            "member_counts": {i: 1 for i in range(V)},
            "parent_of_prev": {},
            "children_of": {i: [i] for i in range(V)},
        }
    ]
    cur_nodes = list(range(V))
    lvl = 0

    while len(cur_nodes) > max_top_concepts and lvl < 10:
        lvl += 1
        target_k = max(min(max_top_concepts, len(cur_nodes) - 1), int(math.ceil(len(cur_nodes) / 2.4)))
        if target_k >= len(cur_nodes):
            break

        sub_idx = np.array(cur_nodes, dtype=np.int64)
        node_w = np.array([cur_mass[i] for i in cur_nodes], dtype=np.float64)
        sub_comm = d_comm[np.ix_(sub_idx, sub_idx)]
        sub_med = d_med_cost[np.ix_(sub_idx, sub_idx)]
        hold_pen = np.array([5.0 * (1.0 - float(hubs[i]["p_stay"])) for i in cur_nodes], dtype=np.float64)

        first_pos = int(np.argmin((sub_med * node_w[None, :]).sum(axis=1) / max(node_w.sum(), 1e-6) + hold_pen))
        med_pos = [first_pos]
        cur_min_d = sub_comm[first_pos].copy()

        while len(med_pos) < target_k:
            best_pos = -1
            best_gain = -1.0
            for cand_p in range(len(cur_nodes)):
                if cand_p in med_pos:
                    continue
                gain = float(np.sum(node_w * np.maximum(0.0, cur_min_d - sub_comm[cand_p])))
                if gain > best_gain:
                    best_gain = gain
                    best_pos = cand_p
            if best_pos < 0:
                break
            med_pos.append(best_pos)
            cur_min_d = np.minimum(cur_min_d, sub_comm[best_pos])

        medoids = [cur_nodes[p] for p in med_pos]

        groups: dict[int, list[int]] = {m: [] for m in medoids}
        for _ in range(12):
            groups = {m: [] for m in medoids}
            for u in cur_nodes:
                nearest_m = min(medoids, key=lambda m: float(d_comm[m, u]))
                groups[nearest_m].append(u)
            new_medoids: list[int] = []
            for m in medoids:
                fam = groups[m]
                if not fam:
                    new_medoids.append(m)
                    continue
                fam_w = np.array([cur_mass[v] for v in fam], dtype=np.float64)
                w_tot = max(float(fam_w.sum()), 1e-6)
                best_u = min(
                    fam,
                    key=lambda u: float(sum(cur_mass[v] * d_med_cost[u, v] for v in fam)) / w_tot
                    + 5.0 * (1.0 - float(hubs[u]["p_stay"])),
                )
                new_medoids.append(best_u if best_u not in new_medoids else m)
            if new_medoids == medoids:
                break
            medoids = new_medoids

        final_groups: dict[int, list[int]] = {m: [] for m in medoids}
        parent_of_prev: dict[int, int] = {}
        for u in cur_nodes:
            nearest_m = min(medoids, key=lambda m: float(d_comm[m, u]))
            final_groups[nearest_m].append(u)
            parent_of_prev[int(u)] = int(nearest_m)

        next_mass = {m: float(sum(cur_mass[u] for u in final_groups[m])) for m in medoids}
        next_members: dict[int, list[int]] = {
            m: [b for child in final_groups[m] for b in cur_members[child]] for m in medoids
        }

        medoids.sort(
            key=lambda idx: float(hubs[idx]["hourglass_centrality"]) * math.log(2.0 + len(next_members[idx])),
            reverse=True,
        )
        m_edges_lvl = _compute_layer_macro_edges(medoids, next_members) if len(medoids) <= 64 else []
        layers.append(
            {
                "level": lvl,
                "nodes": medoids,
                "masses": next_mass,
                "member_counts": {m: len(next_members[m]) for m in medoids},
                "parent_of_prev": parent_of_prev,
                "children_of": {m: list(final_groups[m]) for m in medoids},
                "macro_edges": m_edges_lvl,
            }
        )
        cur_mass = next_mass
        cur_members = next_members
        cur_nodes = medoids

    top_concepts = layers[-1]["nodes"]
    # Exact tree-consistent Layer-0 -> Top-Concept family assignment (and fallback Voronoi if single layer)
    assignments: dict[int, list[int]] = {c: list(cur_members[c]) for c in top_concepts}
    for c, mems in assignments.items():
        for i in mems:
            hubs[i]["top_concept"] = int(c)
        fin_vals = [float(d_rt[c, j]) for j in mems if j != c and finite_rt[c, j]]
        hubs[c]["commute_radius"] = float(np.mean(fin_vals)) if fin_vals else 0.0
        hubs[c]["family_moving_cnt"] = sum(1 for j in mems if hubs[j].get("is_moving", False))

    # Universal State Importance score across all balls + Top-10 Most Important States & Transitions
    for i, h in enumerate(hubs):
        c_parent = int(h.get("top_concept", i))
        fam_sz = len(assignments.get(c_parent, [i])) if i == c_parent else 1
        h["importance_score"] = float(h["hourglass_centrality"]) * math.log(2.0 + float(fam_sz))

    # Top-K states = Top-Layer Medoids covering 100% of families, ensuring Origin-reachable summit/root is represented!
    top_important = list(top_concepts)
    if len(top_important) < min(max_top_concepts, V):
        for cand in sorted(range(V), key=lambda idx: hubs[idx]["importance_score"], reverse=True):
            if cand not in top_important:
                top_important.append(cand)
            if len(top_important) >= min(max_top_concepts, V):
                break
    reach_cands = [i for i in range(V) if finite_uv[0, i]]
    if reach_cands and not any(finite_uv[0, c] for c in top_important):
        best_r = max(reach_cands, key=lambda idx: hubs[idx]["importance_score"])
        top_important[-1] = int(best_r)
    top_important.sort(key=lambda idx: hubs[idx]["importance_score"], reverse=True)
    top_macro_edges = _compute_layer_macro_edges(top_important, {c: assignments.get(c, [c]) for c in top_important})

    # Identify closest boundary ball pairs `(u in C_a, v in C_b)` between disconnected Top-Concept families for active bridging!
    unbridged_concept_cuts: list[tuple[int, int]] = []
    cut_scored: list[tuple[float, int, int]] = []
    for ca in top_concepts:
        f_a = assignments[ca]
        if not f_a:
            continue
        for cb in top_concepts:
            if ca == cb or finite_uv[ca, cb]:
                continue
            f_b = assignments[cb]
            if not f_b:
                continue
            sub_k = d_kino[np.ix_(f_a, f_b)]
            flat_min = int(np.argmin(sub_k))
            ia, ib = divmod(flat_min, len(f_b))
            u_best, v_best = int(f_a[ia]), int(f_b[ib])
            if not finite_uv[u_best, v_best]:
                orig_boost = 0.65 if (finite_uv[0, u_best] and not finite_uv[0, v_best]) else 1.0
                cut_scored.append((float(sub_k[ia, ib]) * orig_boost, u_best, v_best))
    cut_scored.sort(key=lambda x: x[0])
    for _, uc, vc in cut_scored[:16]:
        unbridged_concept_cuts.append((uc, vc))

    return {
        "layers": layers,
        "top_concepts": top_concepts,
        "top_important_states": top_important,
        "top_macro_edges": top_macro_edges,
        "unbridged_concept_cuts": unbridged_concept_cuts,
        "clusters": assignments,
        "d_mat": d_sensor,
        "d_comm": d_comm,
    }


def extract_natural_cycles(
    hubs: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    metric: ScaleFreeExafferentMetric,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Post-hoc static-graph query: discover non-trivial closed directed cycles (`u -> ... -> v -> ... -> u`)."""
    V = len(hubs)
    if V < 2 or not edges:
        return []
    dist_m, nxt_m, be_m = query_apsp_custom_weight(V, edges, mode="time")
    all_o = torch.stack([h["o_sym"] for h in hubs], 0).to(metric.device)
    d_sens = metric.dist_matrix(all_o, all_o).cpu().numpy()

    candidates: list[dict[str, Any]] = []
    seen_sets: set[frozenset[int]] = set()

    for u in range(V):
        for v in range(u + 1, V):
            if dist_m[u, v] >= 1e5 or dist_m[v, u] >= 1e5:
                continue
            if float(d_sens[u, v]) < 2.2:
                continue
            p_uv = extract_path(nxt_m, be_m, u, v)
            p_vu = extract_path(nxt_m, be_m, v, u)
            if not p_uv or not p_vu:
                continue
            cyc_e = p_uv + p_vu
            if len(cyc_e) > 7:
                continue
            nodes_visited = [int(e["src"]) for e in cyc_e]
            # Keep simple cycles without repeated intermediate sub-loops
            if len(set(nodes_visited)) != len(nodes_visited):
                continue
            key = frozenset(nodes_visited)
            if key in seen_sets:
                continue
            seen_sets.add(key)

            cum_p = float(np.prod([float(e["p_skill"]) for e in cyc_e]))
            if cum_p < 0.30:
                continue
            tot_steps = sum(float(e["dt"]) for e in cyc_e)
            has_mov = any(hubs[nid].get("is_moving", False) for nid in nodes_visited)
            max_exc = max(float(e["peak_excursion"]) for e in cyc_e)
            max_lev = max(float(hubs[nid]["active_leverage"]) for nid in nodes_visited)
            orig_ok = any(hubs[nid]["reachable_from_origin"] for nid in nodes_visited)
            # Score favors reliable, compact, high-excursion / dynamic momentum cycles
            score = (
                cum_p
                * (float(d_sens[u, v]) + 0.5 * max_exc + 0.35 * max_lev)
                * (1.25 if has_mov else 1.0)
                * (1.20 if orig_ok else 0.90)
                / math.sqrt(max(8.0, tot_steps))
            )
            # Rotate cycle so it begins at an Origin-reachable node (or lowest-risk anchor)
            start_idx = 0
            best_anchor = -1e9
            for idx_n, nid in enumerate(nodes_visited):
                anch = (10.0 if hubs[nid]["reachable_from_origin"] else 0.0) + float(hubs[nid]["p_stay"])
                if anch > best_anchor:
                    best_anchor = anch
                    start_idx = idx_n
            cyc_rot = cyc_e[start_idx:] + cyc_e[:start_idx]
            candidates.append(
                {
                    "start_node": int(cyc_rot[0]["src"]),
                    "nodes": [int(e["src"]) for e in cyc_rot] + [int(cyc_rot[0]["src"])],
                    "edges": cyc_rot,
                    "period_steps": tot_steps,
                    "lap_prob": cum_p,
                    "span_sigma1": float(d_sens[u, v]),
                    "has_moving_ball": has_mov,
                    "origin_reachable": bool(hubs[int(cyc_rot[0]["src"])]["reachable_from_origin"]),
                    "score": score,
                }
            )

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:top_k]


def query_apsp_custom_weight(
    V: int,
    edges: list[dict[str, Any]],
    mode: str = "time",
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], dict[str, Any]]]:
    """Compute exact APSP on verified Pareto multi-edges for user-chosen non-negative edge cost `w(e)`."""
    dist = np.full((V, V), 1e6, dtype=np.float64)
    nxt = np.full((V, V), -1, dtype=np.int32)
    best_edge: dict[tuple[int, int], dict[str, Any]] = {}
    np.fill_diagonal(dist, 0.0)
    for i in range(V):
        nxt[i, i] = i

    for e in edges:
        u, v = int(e["src"]), int(e["dst"])
        if u == v:
            continue
        if mode == "time":
            w = float(e["dt"]) / max(float(e["p_skill"]), 0.1)
        elif mode == "effort":
            w = float(e["dt"]) * (0.3 + 2.5 * float(e["effort"])) + 4.0 * float(e["risk"])
        elif mode == "risk":
            w = 10.0 * float(e["risk"]) + 0.15 * float(e["dt"])
        else:
            w = float(e["dt"])
        if w < dist[u, v]:
            dist[u, v] = w
            nxt[u, v] = v
            best_edge[(u, v)] = e

    for k in range(V):
        via = dist[:, k : k + 1] + dist[k : k + 1, :]
        imp = via < (dist - 1e-6)
        dist = np.where(imp, via, dist)
        nxt = np.where(imp, nxt[:, k : k + 1], nxt)
    return dist, nxt, best_edge


def extract_path(nxt: np.ndarray, best_edge: dict[tuple[int, int], dict[str, Any]], u: int, v: int) -> list[dict[str, Any]]:
    if u == v or nxt[u, v] < 0:
        return []
    out = []
    cur = u
    guard = 0
    while cur != v and guard < 32:
        guard += 1
        nh = int(nxt[cur, v])
        if nh < 0 or nh == cur or (cur, nh) not in best_edge:
            return []
        out.append(best_edge[(cur, nh)])
        cur = nh
    return out if cur == v else []


# ----------------------------------------------------------------------
# 6. Continuous Forward Noisy Execution & Human Visual Dashboards
# ----------------------------------------------------------------------

def execute_path_noisy_continuous(
    robot: str,
    hubs: list[dict[str, Any]],
    path_edges: list[dict[str, Any]],
    metric: ScaleFreeExafferentMetric,
    start_hub_id: int = 0,
    motor_noise: float = 0.03,
    sensor_noise: float = 0.02,
    hold_steps: int = 30,
    seed: int = 77,
    nxt_mat: np.ndarray | None = None,
    best_edge_map: dict[tuple[int, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute `path_edges` continuously in forward noisy physics (`0` mid-path teleports!)."""
    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=sensor_noise, randomize_reset=False)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    if start_hub_id == 0:
        q_trace = [env.data.qpos.astype(np.float32).copy()]
        z_trace = [float(env.data.body(env._top_body_name).xpos[2])]
        xy_start = env.data.body(env._root_name).xpos[:2].copy()
        for _ in range(8):
            obs, _, _, _, info = env.step(env._neutral_action)
            q_trace.append(info["qpos"].copy())
            z_trace.append(float(info["observer"]["top_z"]))
    else:
        sh = hubs[start_hub_id]
        env.data.qpos[:] = sh["qpos"].numpy().astype(np.float64)
        env.data.qvel[:] = sh["qvel"].numpy().astype(np.float64)
        env._smoothed_action[:] = sh["sact"].numpy().copy()
        ctrl = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
        act_ids = [int(env.model.actuator(n).id) for n in env._act_names]
        env.data.ctrl[act_ids] = ctrl
        mujoco.mj_forward(env.model, env.data)
        obs = env._get_obs()
        q_trace = [env.data.qpos.astype(np.float32).copy()]
        z_trace = [float(env.data.body(env._top_body_name).xpos[2])]
        xy_start = env.data.body(env._root_name).xpos[:2].copy()

    o_init = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
    o_prev2 = o_init.clone()
    o_prev1 = o_init.clone()

    hops_hit = 0
    airborne_ticks = 0
    goal_id = int(path_edges[-1]["dst"]) if path_edges else start_hub_id
    all_ho = torch.stack([h["o_sym"] for h in hubs], 0).to(metric.device) if nxt_mat is not None else None
    queue_edges = list(path_edges)
    max_attempts = max(len(queue_edges), len(queue_edges) + (6 if nxt_mat is not None else 0))
    attempts = 0

    while queue_edges and attempts < max_attempts:
        e = queue_edges.pop(0)
        attempts += 1
        dst = hubs[e["dst"]]
        dst_o = dst["o_sym"].to(metric.device).unsqueeze(0)
        dst_p2 = dst.get("o_prev2", dst["o_sym"]).to(metric.device).unsqueeze(0)
        is_mov = bool(dst.get("is_moving", False))
        mov_mask = torch.tensor([is_mov], dtype=torch.bool, device=metric.device)
        r_mac = min(float(dst["r_funnel"]) * 1.15, 2.15) if is_mov else max(float(dst["r_funnel"]) * 1.15, 1.85)
        aseq = e["act_seq"].numpy()
        # If `act_seq` stored padded hold tail (legacy checkpoints), switch to closed-loop reflex on the constant tail!
        open_len = len(aseq)
        if not is_mov and open_len > 14:
            h_np = dst["hold_act"].numpy()
            while open_len > 6 and float(np.max(np.abs(aseq[open_len - 1] - h_np))) < 1e-5:
                open_len -= 1
        extra_pad = 4 if is_mov else 14
        min_hit_t = 3 if is_mov else max(4, open_len)
        consec_in = 0
        req_consec = 1 if is_mov else 3
        hit_this = False
        for t in range(open_len + extra_pad):
            o_in = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
            if t < open_len:
                cmd = aseq[t]
            else:
                cmd = apply_hub_reflex(dst, o_in, metric.device).squeeze(0).cpu().numpy()
            noisy = np.clip(cmd + motor_noise * rng.standard_normal(cmd.shape).astype(np.float32), -1.0, 1.0)
            obs, _, _, _, info = env.step(noisy)
            q_trace.append(info["qpos"].copy())
            z_trace.append(float(info["observer"]["top_z"]))
            if int(info["observer"]["active_contacts"]) == 0:
                airborne_ticks += 1
            o_s = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
            d_del = float(paired_delay_dist(metric, o_s, o_prev2, dst_o, dst_p2, mov_mask).item())
            o_prev2 = o_prev1
            o_prev1 = o_s
            if d_del <= r_mac and (t + 1) >= min_hit_t:
                consec_in += 1
            else:
                consec_in = 0
            if consec_in >= req_consec:
                hit_this = True
                # Momentum-preserving coarticulation: 0 braking ticks at moving balls, 3 settle ticks at funnels!
                if not is_mov:
                    for _ in range(3):
                        o_h = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
                        c_ref = apply_hub_reflex(dst, o_h, metric.device).squeeze(0).cpu().numpy()
                        c_h = np.clip(c_ref + motor_noise * rng.standard_normal(cmd.shape).astype(np.float32), -1.0, 1.0)
                        obs, _, _, _, info = env.step(c_h)
                        q_trace.append(info["qpos"].copy())
                        z_trace.append(float(info["observer"]["top_z"]))
                        o_s2 = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
                        o_prev2 = o_prev1
                        o_prev1 = o_s2
                break
        if hit_this:
            hops_hit += 1
            if int(e["dst"]) == goal_id and not queue_edges:
                break
        elif nxt_mat is not None and best_edge_map is not None and all_ho is not None:
            # Closed-loop Markovian ball re-localization: find nearest ball that can reach `goal_id` and re-route!
            d_all = metric.dist_matrix(o_prev1, all_ho).squeeze(0).cpu().numpy()
            valid_bs = [b for b in range(len(hubs)) if b == goal_id or nxt_mat[b, goal_id] >= 0]
            if valid_bs:
                cur_b = min(valid_bs, key=lambda b: float(d_all[b]))
                if cur_b == goal_id and float(d_all[cur_b]) <= r_mac * 1.2:
                    hops_hit += 1
                    break
                reroute = extract_path(nxt_mat, best_edge_map, cur_b, goal_id)
                if reroute:
                    queue_edges = reroute

    fin_hub = hubs[path_edges[-1]["dst"]] if path_edges else hubs[0]
    fin_o = fin_hub["o_sym"].to(metric.device).unsqueeze(0)
    r_fin = max(float(fin_hub["r_funnel"]) * 1.35, 2.3)
    dwell_ok = 0
    eff_hold = 0 if fin_hub.get("is_moving", False) else hold_steps
    for _ in range(eff_hold):
        o_h = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
        c_ref = apply_hub_reflex(fin_hub, o_h, metric.device).squeeze(0).cpu().numpy()
        c_h = np.clip(
            c_ref + motor_noise * rng.standard_normal(fin_hub["hold_act"].shape).astype(np.float32),
            -1.0,
            1.0,
        )
        obs, _, _, _, info = env.step(c_h)
        q_trace.append(info["qpos"].copy())
        z_trace.append(float(info["observer"]["top_z"]))
        o_s = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
        if float(metric.paired_dist(o_s, fin_o).item()) <= r_fin:
            dwell_ok += 1

    xy_end = env.data.body(env._root_name).xpos[:2].copy()
    xy_disp = float(np.linalg.norm(xy_end - xy_start))
    env.close()
    return {
        "qpos_trace": np.stack(q_trace, axis=0),
        "peak_z": float(max(z_trace)),
        "final_z": float(np.mean(z_trace[-max(1, max(4, eff_hold // 2)) :])),
        "hops_hit": hops_hit,
        "total_hops": max(len(path_edges), attempts),
        "hold_pct": (100.0 * dwell_ok / max(1, eff_hold)) if eff_hold > 0 else 100.0,
        "airborne_ticks": airborne_ticks,
        "xy_disp": xy_disp,
    }


def classify_concept_role(h: dict[str, Any], max_lev: float) -> str:
    if h.get("is_moving", False):
        return "Dynamic Momentum Medoid"
    lev_ratio = h["active_leverage"] / max(max_lev, 1e-3)
    if h["id"] == 0 or lev_ratio < 0.20:
        return "Passive Sink / Rest"
    if lev_ratio >= 0.58 and h["p_stay"] >= 0.70:
        return "High-Leverage Balance Hub"
    if h.get("family_moving_cnt", 0) >= 2:
        return "Cyclic / Gait Family Medoid"
    if h["out_cone"] >= h["in_funnel"] + 0.5:
        return "Poised Launch Hub"
    return "Stepping-Stone Saddle"


def render_concept_cards(
    robot: str,
    hubs: list[dict[str, Any]],
    hier: dict[str, Any],
    out_path: Path,
) -> None:
    top_ids = hier["top_concepts"]
    clusters = hier["clusters"]
    env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, 260, 290)
    cam = mujoco.MjvCamera()
    cam.distance = 1.50 if robot == "snake" else (2.55 if robot == "rover" else 2.25)
    cam.elevation = -22.0
    cam.azimuth = 128.0

    max_lev = max((h["active_leverage"] for h in hubs), default=1.0)
    cards = []
    for rank_i, cid in enumerate(top_ids):
        h = hubs[cid]
        d.qpos[:] = h["qpos"].numpy()
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        cam.lookat[:] = d.body(env._root_name).xpos
        cam.lookat[2] = max(0.22, float(h["observer"]["top_z"]) * 0.55)
        renderer.update_scene(d, cam)
        im = Image.fromarray(renderer.render())

        card = Image.new("RGB", (290, 368), (28, 32, 40))
        card.paste(im, (0, 0))
        dr = ImageDraw.Draw(card)
        role = classify_concept_role(h, max_lev)
        reach_tag = "REACHABLE" if h["reachable_from_origin"] else "ISLAND (unbridged)"
        share = 100.0 * len(clusters[cid]) / max(1, len(hubs))
        dr.text((10, 266), f"Concept C{rank_i} (Hub #{cid}) [{reach_tag}]", fill=(245, 215, 110))
        dr.text((10, 286), f"Role: {role}", fill=(220, 230, 245))
        stab_txt = (
            f"Tube={100*h.get('tube_coherence', 0.8):.0f}%(MOV)"
            if h.get("is_moving", False)
            else f"Hold={100*h['p_stay']:.0f}%"
        )
        dr.text(
            (10, 306),
            f"Lev={h['active_leverage']:.1f} | {stab_txt} | Fam={share:.0f}%",
            fill=(170, 225, 185),
        )
        dr.text(
            (10, 326),
            f"In/Out=({h['in_funnel']:.1f}, {h['out_cone']:.1f}) | Effort={h['effort']:.2f}",
            fill=(185, 200, 220),
        )
        dr.text(
            (10, 346),
            f"[Observer: z={h['observer']['top_z']:.2f}m, contacts={h['observer']['active_contacts']}]",
            fill=(150, 165, 185),
        )
        cards.append(np.asarray(card))

    renderer.close()
    env.close()

    # Arrange in rows of up to 4 cards
    rows = []
    cols = min(4, len(cards))
    for r0 in range(0, len(cards), cols):
        chunk = cards[r0 : r0 + cols]
        while len(chunk) < cols:
            chunk.append(np.full_like(cards[0], 28))
        rows.append(np.concatenate(chunk, axis=1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_path)


def render_Labeled_filmstrip_rows(
    robot: str,
    named_traces: list[tuple[str, np.ndarray]],
    out_path: Path,
    n_tiles: int = 6,
) -> None:
    if not named_traces:
        return
    env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, 230, 280)
    cam = mujoco.MjvCamera()
    cam.distance = 1.55 if robot == "snake" else (2.60 if robot == "rover" else 2.25)
    cam.elevation = -22.0
    cam.azimuth = 128.0

    full_rows = []
    for label, q_seq in named_traces:
        T = len(q_seq)
        hz = []
        for q in q_seq:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            hz.append(float(d.body(env._top_body_name).xpos[2]))
        pk = int(np.argmax(hz))
        grid = [int(round(i * (T - 1) / max(1, n_tiles - 1))) for i in range(n_tiles)]
        if pk not in grid and n_tiles >= 3:
            nearest = int(np.argmin([abs(g - pk) for g in grid[1:-1]])) + 1
            grid[nearest] = pk
        picks = sorted(grid)

        tiles = []
        for fi in picks:
            d.qpos[:] = q_seq[fi]
            mujoco.mj_forward(m, d)
            cam.lookat[:] = d.body(env._root_name).xpos
            cam.lookat[2] = max(0.24, float(hz[fi]) * 0.50)
            renderer.update_scene(d, cam)
            tiles.append(renderer.render())
        strip = Image.fromarray(np.concatenate(tiles, axis=1))
        banner = Image.new("RGB", (strip.width, strip.height + 30), (24, 28, 36))
        banner.paste(strip, (0, 30))
        dr = ImageDraw.Draw(banner)
        dr.text((12, 7), label, fill=(242, 222, 135))
        full_rows.append(np.asarray(banner))

    renderer.close()
    env.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(full_rows, axis=0)).save(out_path)


# ----------------------------------------------------------------------
# 7. Main Scale-Free AMS / Hybrid-Global Atlas Construction Loop
# ----------------------------------------------------------------------

def run_ams_atlas(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=args.num_envs,
        motor_noise=args.motor_noise,
        sensor_noise=args.sensor_noise,
        device=str(device),
    )
    N = env.num_envs
    metric = ScaleFreeExafferentMetric(env.obs_dim, env.act_dim, device)
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    sim_steps = 0

    # 1. Calibrate quiescent pairwise distance scale `sigma_1` & Von Holst weights using smooth ramps
    cal_rng = np.random.default_rng(args.seed + 999)
    if args.mode in ("global_hybrid", "kinodynamic_prm"):
        sq_cal, sv_cal, sa_cal = sample_generic_valid_states(args.robot, 64, [], cal_rng)
        rep = N // 64
        env.branch_from_snapshots(
            torch.arange(64 * rep, device=device),
            sq_cal.repeat(rep, 1),
            sv_cal.repeat(rep, 1),
            sa_cal.repeat(rep, 1),
        )
    else:
        env.reset_all(q_jitter=0.08)
    cal_obs = torch.empty((N, 16, env.obs_dim), device=device)
    cal_act = torch.empty((N, 16, env.act_dim), device=device)
    ra = torch.empty((N, env.act_dim), device=device).uniform_(-1.0, 1.0)
    for t in range(16):
        if t % 5 == 0:
            ra = torch.empty((N, env.act_dim), device=device).uniform_(-1.0, 1.0)
        obs_n, _, _ = env.step(ra, motor_noise_override=0.0, apply_sensor_noise=False)
        cal_obs[:, t] = obs_n
        cal_act[:, t] = ra
        sim_steps += N
    metric.calibrate_and_update(cal_obs, cal_act, is_random_walk=True, update_rms=True)

    # Seed Hub #0 (Origin settled under neutral command)
    env.reset_all()
    neut = env._neutral_action.unsqueeze(0).expand(N, env.act_dim)
    for _ in range(8):
        obs0, _, _ = env.step(neut, motor_noise_override=0.0, apply_sensor_noise=False)
        sim_steps += N
    snap0 = env.get_snapshots(torch.tensor([0], device=device))
    om0 = env.get_observer_metrics()
    o0_sym = metric.encode_obs(obs0[0:1]).squeeze(0).detach().cpu()

    hubs: list[dict[str, Any]] = [
        {
            "id": 0,
            "qpos": snap0["qpos"][0].cpu(),
            "qvel": snap0["qvel"][0].cpu(),
            "sact": snap0["smoothed_action"][0].cpu(),
            "hold_act": env._neutral_action.cpu(),
            "o_sym": o0_sym,
            "o_prev2": o0_sym.clone(),
            "o_flow": o0_sym.clone(),
            "o_passive": o0_sym.clone(),
            "is_moving": False,
            "r_funnel": 2.4,
            "p_stay": 1.0,
            "tube_coherence": 1.0,
            "active_leverage": 0.0,
            "effort": float(env._neutral_action.pow(2).mean().item()),
            "observer": {
                "top_z": float(om0["top_z"][0].item()),
                "root_z": float(om0["root_z"][0].item()),
                "speed": 0.0,
                "active_contacts": int(om0["active_contacts"][0].item()),
                "ext_obj_disp": 0.0,
            },
            "reachable_from_origin": True,
            "visits": 0,
        }
    ]
    edges: list[dict[str, Any]] = []
    passive_sinks: list[torch.Tensor] = [o0_sym.to(device)]
    attempted_pairs: set[tuple[int, int]] = set()
    pair_fail_counts: dict[tuple[int, int], int] = {}
    comp_fail_counts: dict[tuple[int, int], int] = {}
    near_miss_pool: list[dict[str, Any]] = []
    percolation_history: list[dict[str, Any]] = []
    active_concept_cuts: list[tuple[int, int]] = []
    start_round = 1
    prev_elapsed_s = 0.0

    if args.resume and Path(args.resume).exists():
        r_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        metric.sigma_1 = float(r_ck["sigma_1"])
        metric.weights.copy_(r_ck["exaff_weights"].to(device))
        metric.rms.load_state_dict(r_ck["obs_rms"])
        hubs = r_ck["hubs"]
        edges = prune_pareto_edges(r_ck["edges"])
        percolation_history = list(r_ck.get("percolation_history", []))
        if percolation_history:
            start_round = int(percolation_history[-1]["round"]) + 1
            prev_elapsed_s = float(percolation_history[-1]["elapsed_s"])
            sim_steps = int(percolation_history[-1]["sim_steps"])
        attempted_pairs = set(r_ck.get("attempted_pairs", []))
        pair_fail_counts = dict(r_ck.get("pair_fail_counts", {}))
        comp_fail_counts = dict(r_ck.get("comp_fail_counts", {}))
        near_miss_pool = list(r_ck.get("near_miss_pool", []))
        passive_sinks = [
            h.get("o_passive", h["o_sym"]).to(device)
            for h in hubs
            if float(h.get("active_leverage", 0.0)) < 1.8
        ][:64] or [hubs[0]["o_sym"].to(device)]
        if r_ck.get("hierarchy") and r_ck["hierarchy"].get("unbridged_concept_cuts"):
            active_concept_cuts = list(r_ck["hierarchy"]["unbridged_concept_cuts"])
        print(
            f"Resumed {args.robot} atlas from {args.resume} at round {start_round} "
            f"(balls={len(hubs)}, edges={len(edges)}, prev_elapsed={prev_elapsed_s:.1f}s)"
        )

    max_balls = max(64, int(args.max_balls))
    hard_ball_cap = int(round(1.22 * max_balls))
    max_moving_balls = max(24, int(round(0.32 * max_balls)))

    def _try_admit_hubs(verified_list: list[dict[str, Any]]) -> list[int]:
        admitted_ids: list[int] = []
        n_mov_cur = sum(1 for h in hubs if h.get("is_moving", False))
        stat_levs = [float(h["active_leverage"]) for h in hubs if not h.get("is_moving", False) and h["id"] != 0]
        med_lev = float(np.median(stat_levs)) if len(stat_levs) >= 6 else 2.2
        low_cut = min(2.2, max(0.35, 0.55 * med_lev))
        fill_frac = float(len(hubs)) / float(max_balls)
        # Scale-free Adaptive Mesh Refinement: coarse in passive sinks, finer inside high-leverage narrow passages as map matures!
        amr_scale = max(0.70, 1.0 - 0.30 * min(1.0, fill_frac))

        for vh in verified_list:
            is_mov = bool(vh.get("is_moving", False))
            is_bridge_seed = vh.get("seed_arm") in ("gap", "near_miss")
            vo = vh["o_sym"].to(device).unsqueeze(0)
            vprev = vh.get("o_prev2", vh["o_sym"]).to(device).unsqueeze(0)
            vp = vh["o_passive"].to(device).unsqueeze(0)
            all_ho = torch.stack([h["o_sym"] for h in hubs], dim=0).to(device)

            if is_mov:
                all_hp = torch.stack([h.get("o_prev2", h["o_sym"]) for h in hubs], dim=0).to(device)
                d_delay_all = 0.65 * metric.dist_matrix(vo, all_ho).squeeze(0) + 0.35 * metric.dist_matrix(
                    vprev, all_hp
                ).squeeze(0)
                min_d, nearest_idx = float(d_delay_all.min().item()), int(d_delay_all.argmin().item())
                m_thresh = (1.80 if is_bridge_seed else 2.20) * amr_scale
                if min_d < m_thresh or n_mov_cur >= max_moving_balls or len(hubs) >= max_balls:
                    admitted_ids.append(nearest_idx)
                    continue
                n_mov_cur += 1
            else:
                d_to_existing = metric.dist_matrix(vo, all_ho).squeeze(0)
                min_d, nearest_idx = float(d_to_existing.min().item()), int(d_to_existing.argmin().item())
                is_low_lev = vh["active_leverage"] < low_cut
                merge_thresh = (2.7 if is_bridge_seed else 3.3) if is_low_lev else ((1.30 if is_bridge_seed else 1.55) * amr_scale)
                if min_d < merge_thresh:
                    admitted_ids.append(nearest_idx)
                    continue
                if len(hubs) >= max_balls:
                    # Mature-atlas summit reserve (+22%): admit ONLY genuinely novel high-leverage tipping points!
                    if len(hubs) >= hard_ball_cap or vh["active_leverage"] < 1.20 * med_lev or min_d < 1.80:
                        admitted_ids.append(nearest_idx)
                        continue
                elif len(hubs) >= int(0.86 * max_balls) and (
                    is_low_lev
                    or (not is_bridge_seed and vh["active_leverage"] < med_lev and min_d < 2.3)
                ):
                    admitted_ids.append(nearest_idx)
                    continue
                if is_low_lev and not is_bridge_seed:
                    p_mat = metric.dist_matrix(vp, torch.stack(passive_sinks, dim=0)).squeeze(0)
                    if float(p_mat.min().item()) < 2.3 and len(hubs) > 12:
                        admitted_ids.append(nearest_idx)
                        continue
                    passive_sinks.append(vp.squeeze(0).detach())

            new_id = len(hubs)
            vh["id"] = new_id
            vh["visits"] = 0
            vh["reachable_from_origin"] = False
            hubs.append(vh)
            admitted_ids.append(new_id)
        return admitted_ids

    def _recompute_origin_reachability() -> None:
        for h in hubs:
            h["reachable_from_origin"] = (h["id"] == 0)
        changed = True
        while changed:
            changed = False
            for e in edges:
                if hubs[e["src"]]["reachable_from_origin"] and not hubs[e["dst"]]["reachable_from_origin"]:
                    hubs[e["dst"]]["reachable_from_origin"] = True
                    changed = True

    def _save_atomic_checkpoint(hier_cur: dict[str, Any] | None = None, cycles_cur: list[dict[str, Any]] | None = None) -> None:
        h_out = hier_cur or build_commute_medoid_hierarchy(hubs, edges, metric, max_top_concepts=args.top_k_concepts)
        c_out = cycles_cur if cycles_cur is not None else extract_natural_cycles(hubs, edges, metric, top_k=5)
        payload = {
            "algo": "scale_free_contraction_atlas",
            "robot": args.robot,
            "mode": args.mode,
            "sigma_1": metric.sigma_1,
            "exaff_weights": metric.weights.detach().cpu(),
            "obs_rms": metric.rms.state_dict(),
            "hubs": hubs,
            "edges": edges,
            "hierarchy": h_out,
            "percolation_history": percolation_history,
            "natural_cycles": c_out,
            "attempted_pairs": list(attempted_pairs),
            "pair_fail_counts": pair_fail_counts,
            "comp_fail_counts": comp_fail_counts,
            "near_miss_pool": near_miss_pool,
        }
        tmp_pt = out_dir / "contraction_atlas.pt.tmp"
        torch.save(payload, tmp_pt)
        os.replace(tmp_pt, out_dir / "contraction_atlas.pt")
        if percolation_history:
            latest_rec = dict(percolation_history[-1])
            latest_rec["hierarchy_layers"] = [len(l["nodes"]) for l in h_out["layers"]]
            latest_rec["top_important_states"] = [int(x) for x in h_out.get("top_important_states", h_out["top_concepts"])]
            tmp_js = out_dir / "live_status.json.tmp"
            tmp_js.write_text(json.dumps(latest_rec, indent=2), encoding="utf-8")
            os.replace(tmp_js, out_dir / "live_status.json")

    print(
        f"Building Scale-Free Contraction Atlas ({args.robot}, mode={args.mode}) on {device} | "
        f"N={N} worlds | max_balls={max_balls} | top_k={args.top_k_concepts} | "
        f"sigma_1={metric.sigma_1:.4f} | rounds={start_round}..{args.rounds} | budget={args.time_budget_sec:.0f}s"
    )

    n_survivors = 64
    clones_per_surv = N // n_survivors

    for rnd in range(start_round, args.rounds + 1):
        if args.time_budget_sec > 0 and (time.perf_counter() - t_start) >= args.time_budget_sec:
            print(f"Reached time budget ({args.time_budget_sec:.0f}s) before round {rnd}; finalizing checkpoint.")
            break
        p_arch = torch.stack(passive_sinks[-64:], dim=0)

        if args.mode == "kinodynamic_prm":
            w_all = torch.arange(N, device=device)
            perc_seed = compute_percolation_stats(len(hubs), edges, hubs) if len(hubs) >= 3 else None
            mix_info = {"w_global": 1.0, "w_gap": 0.0, "w_front": 0.0, "mean_cut_decay": 1.0, "n_cuts": 0.0}
            concept_cut_set = set(active_concept_cuts)

            if len(hubs) < hard_ball_cap:
                n_prop = min(N, 256)
                n_cat = 128 if rnd == 1 else (44 if len(hubs) < max_balls else 20)
                sq_p, sv_p, sa_p, arms_p, pars_p, trajs_p, mix_info = sample_adaptive_seed_ensemble(
                    args.robot,
                    n_prop,
                    hubs,
                    perc_seed,
                    metric,
                    pair_fail_counts,
                    comp_fail_counts,
                    near_miss_pool,
                    rng,
                    with_velocity=False,
                    max_balls=max_balls,
                    concept_cut_pairs=concept_cut_set,
                )
                wp_ids = torch.arange(n_prop, device=device)
                env.branch_from_snapshots(wp_ids, sq_p, sv_p, sa_p)
                full_ap = env._neutral_action.unsqueeze(0).expand(N, env.act_dim).clone()
                full_ap[:n_prop] = sa_p.to(device)
                obs_p0, _, bad_p1 = env.step(full_ap, motor_noise_override=0.0, apply_sensor_noise=False)
                sim_steps += N
                bad_p = bad_p1[:n_prop]
                op_sym = metric.encode_obs(obs_p0[:n_prop])

                all_ho = torch.stack([h["o_sym"] for h in hubs], 0).to(device)
                nov_p = metric.dist_matrix(op_sym, all_ho).min(dim=1).values
                sink_p = metric.dist_matrix(op_sym, p_arch).min(dim=1).values
                # Slight exploration boost for gap & near-miss bridge particles so narrow-passage seeds aren't crowded out
                bridge_boost = torch.tensor(
                    [1.25 if arms_p[i] in ("gap", "near_miss") else 1.0 for i in range(n_prop)],
                    dtype=torch.float32,
                    device=device,
                )
                nov_p = torch.where(~bad_p, nov_p * bridge_boost, torch.full_like(nov_p, -20.0))
                sink_p = torch.where(~bad_p, sink_p * bridge_boost, torch.full_like(sink_p, -20.0))
                keep_p = select_niche_survivors(sink_p, nov_p, op_sym, metric, n_cat)

                cat_cands = [
                    {
                        "qpos": sq_p[i],
                        "qvel": sv_p[i],
                        "sact": sa_p[i],
                        "o_sym": op_sym[i],
                        "parent_hub": pars_p[i],
                        "traj_acts": trajs_p[i],
                        "seed_arm": arms_p[i],
                        "reachable_from_origin": False,
                    }
                    for i in keep_p
                    if not bool(bad_p[i].item())
                ]
                v_cat = cat_righting_contraction_and_verify(
                    env, metric, cat_cands, p_arch, cem_iters=6 if rnd == 1 else 5, horizon=18 if rnd == 1 else 16, min_p_stay=0.62
                )
                sim_steps += len(cat_cands) * 32 * ((6 * 18 if rnd == 1 else 5 * 16) + 38)
                adm_cat = _try_admit_hubs(v_cat)

                # Verify causal parent -> near-miss stabilized stepping-stone edges immediately!
                nm_srcs, nm_dsts, nm_seqs, nm_cuts = [], [], [], []
                for vh, hid in zip(v_cat, adm_cat):
                    pid = int(vh.get("parent_hub", -1))
                    if pid >= 0 and pid != hid and vh.get("traj_acts") is not None and len(vh["traj_acts"]) <= 70:
                        nm_srcs.append(hubs[pid])
                        nm_dsts.append(hubs[hid])
                        nm_seqs.append(vh["traj_acts"])
                        nm_cuts.append(int(vh["traj_acts"].shape[0]))
                B_max_nm = max(1, N // 64)
                for c0 in range(0, len(nm_srcs), B_max_nm):
                    c1 = min(len(nm_srcs), c0 + B_max_nm)
                    edges.extend(
                        verify_ball_edges_batch(env, metric, nm_srcs[c0:c1], nm_dsts[c0:c1], nm_seqs[c0:c1], nm_cuts[c0:c1], p_arch)
                    )
                    sim_steps += (c1 - c0) * 64 * 40

                # 1B. Short Dissipative Manifold-Collapse Rollout (`T_col = 8` steps) from Adaptive Seed Ensemble
                perc_seed_b = compute_percolation_stats(len(hubs), edges, hubs) if len(hubs) >= 3 else None
                n_seeds = 64
                sq_s, sv_s, sa_s, arms_s, _, _, _ = sample_adaptive_seed_ensemble(
                    args.robot,
                    n_seeds,
                    hubs,
                    perc_seed_b,
                    metric,
                    pair_fail_counts,
                    comp_fail_counts,
                    near_miss_pool,
                    rng,
                    with_velocity=True,
                    max_balls=max_balls,
                    concept_cut_pairs=concept_cut_set,
                )
                rep_s = max(1, N // n_seeds)
                M_s = n_seeds * rep_s
                q_rep = sq_s.repeat_interleave(rep_s, dim=0)[:M_s].to(device)
                v_rep = sv_s.repeat_interleave(rep_s, dim=0)[:M_s].to(device)
                a_rep = sa_s.repeat_interleave(rep_s, dim=0)[:M_s].to(device)
                arms_rep = [arms_s[i // rep_s] for i in range(M_s)]
                env.branch_from_snapshots(torch.arange(M_s, device=device), q_rep, v_rep, a_rep)

                T_col = 8
                prop_col = sample_stage_proposals(N, T_col, env.act_dim, env.smoothed_action.clone(), device)
                col_obs = torch.empty((N, T_col, env.obs_dim), device=device)
                any_bad_col = torch.zeros(N, dtype=torch.bool, device=device)
                for t in range(T_col):
                    obs_t, _, bad_t = env.step(prop_col[:, t], motor_noise_override=0.0, apply_sensor_noise=False)
                    col_obs[:, t] = obs_t
                    any_bad_col = any_bad_col | bad_t
                sim_steps += N * T_col
                metric.calibrate_and_update(col_obs[::2], prop_col[::2], is_random_walk=False, update_rms=False)
                snap_mid = env.get_snapshots()

                o_m7 = metric.encode_obs(col_obs[:, 7])
                o_m5 = metric.encode_obs(col_obs[:, 5])
                spd_m = metric.paired_dist(o_m7, o_m5)
                all_ho = torch.stack([h["o_sym"] for h in hubs], 0).to(device)
                nov_m = metric.dist_matrix(o_m7, all_ho).min(dim=1).values
                exc_m = metric.dist_matrix(o_m7, p_arch).min(dim=1).values
                valid_mov = (~any_bad_col) & (spd_m >= 0.95)
                sc_mov_a = torch.where(valid_mov, exc_m + 0.5 * spd_m, torch.full_like(spd_m, -20.0))
                sc_mov_b = torch.where(valid_mov, nov_m, torch.full_like(nov_m, -20.0))
                n_mov_pick = 18 if rnd == 1 else 10
                mov_idx = select_niche_survivors(sc_mov_a, sc_mov_b, o_m7, metric, n_mov_pick)
                mov_cands = [
                    {
                        "qpos": snap_mid["qpos"][idx].detach().cpu(),
                        "qvel": snap_mid["qvel"][idx].detach().cpu(),
                        "sact": snap_mid["smoothed_action"][idx].detach().cpu(),
                        "o_sym": o_m7[idx].detach().cpu(),
                        "o_prev2": o_m5[idx].detach().cpu(),
                        "parent_hub": -1,
                        "traj_acts": None,
                        "seed_arm": arms_rep[idx] if idx < len(arms_rep) else "global",
                    }
                    for idx in mov_idx
                    if bool(valid_mov[idx].item())
                ]
                v_mov = verify_moving_balls_batch(env, metric, mov_cands, p_arch, flow_steps=6)
                sim_steps += len(mov_cands) * 32 * 6
                _try_admit_hubs(v_mov)

            # 2. Local Neighborhood Burst from 16 under-visited balls across BOTH Origin-component & Islands
            all_scores = [
                (h["active_leverage"] + 1.2)
                * (1.3 if h["reachable_from_origin"] else 1.0)
                / math.sqrt(1.0 + h["visits"])
                for h in hubs
            ]
            chosen_balls = [hubs[i] for i in np.argsort(-np.array(all_scores))[: min(16, len(hubs))]]
            for cb in chosen_balls:
                cb["visits"] += 1
            b_rids = np.array([chosen_balls[i % len(chosen_balls)]["id"] for i in range(N)], dtype=np.int64)
            bq = torch.stack([hubs[rid]["qpos"] for rid in b_rids], 0).to(device)
            bv = torch.stack([hubs[rid]["qvel"] for rid in b_rids], 0).to(device)
            bsa = torch.stack([hubs[rid]["sact"] for rid in b_rids], 0).to(device)
            bbase = torch.stack([hubs[rid]["hold_act"] for rid in b_rids], 0).to(device)

            H_loc = 14
            env.branch_from_snapshots(w_all, bq, bv, bsa, q_jitter=0.005)
            loc_acts = sample_stage_proposals(N, H_loc, env.act_dim, bbase, device)
            loc_obs = torch.empty((N, H_loc, env.obs_dim), device=device)
            loc_bad = torch.zeros(N, dtype=torch.bool, device=device)
            for t in range(H_loc):
                ot, _, bt = env.step(loc_acts[:, t], motor_noise_override=0.0, apply_sensor_noise=False)
                loc_obs[:, t] = ot
                loc_bad = loc_bad | bt
            sim_steps += N * H_loc
            loc_snaps = env.get_snapshots()
            o_loc_end = metric.encode_obs(loc_obs[:, -1])
            o_loc_p2 = metric.encode_obs(loc_obs[:, -3])
            all_ho = torch.stack([h["o_sym"] for h in hubs], 0).to(device)
            d_loc_mat = metric.dist_matrix(o_loc_end, all_ho)
            nov_loc = torch.where(~loc_bad, d_loc_mat.min(dim=1).values, torch.full((N,), -10.0, device=device))

            # Admit up to 12 novel stationary funnels + 8 novel moving balls from local neighborhood expansion
            if len(hubs) < int(0.84 * max_balls):
                lev_loc, _, _ = probe_active_leverage_batch(
                    env, metric, loc_snaps["qpos"], loc_snaps["qvel"], loc_snaps["smoothed_action"], o_loc_end, p_arch, probe_steps=8
                )
                sim_steps += N * 16
                loc_picks = select_niche_survivors(lev_loc, nov_loc, o_loc_end, metric, 14)
                loc_stat_cands = [
                    {
                        "qpos": loc_snaps["qpos"][i].detach().cpu(),
                        "qvel": loc_snaps["qvel"][i].detach().cpu(),
                        "sact": loc_snaps["smoothed_action"][i].detach().cpu(),
                        "o_sym": o_loc_end[i].detach().cpu(),
                        "parent_hub": int(b_rids[i]),
                        "traj_acts": loc_acts[i].detach().cpu(),
                    }
                    for i in loc_picks
                    if not bool(loc_bad[i].item())
                ]
                v_loc_s = cat_righting_contraction_and_verify(
                    env, metric, loc_stat_cands, p_arch, cem_iters=4, horizon=14, min_p_stay=0.60
                )
                sim_steps += len(loc_stat_cands) * 32 * (4 * 14 + 38)
                adm_s = _try_admit_hubs(v_loc_s)

                spd_loc = metric.paired_dist(o_loc_end, o_loc_p2)
                mov_mask_l = (~loc_bad) & (spd_loc >= 0.95) & (nov_loc >= 2.0)
                if int(mov_mask_l.sum().item()) > 0:
                    m_sc = torch.where(mov_mask_l, nov_loc + 0.5 * spd_loc, torch.full_like(nov_loc, -20.0))
                    m_picks = select_niche_survivors(m_sc, spd_loc, o_loc_end, metric, 10)
                    loc_mov_cands = [
                        {
                            "qpos": loc_snaps["qpos"][i].detach().cpu(),
                            "qvel": loc_snaps["qvel"][i].detach().cpu(),
                            "sact": loc_snaps["smoothed_action"][i].detach().cpu(),
                            "o_sym": o_loc_end[i].detach().cpu(),
                            "o_prev2": o_loc_p2[i].detach().cpu(),
                            "parent_hub": int(b_rids[i]),
                            "traj_acts": loc_acts[i].detach().cpu(),
                        }
                        for i in m_picks
                        if bool(mov_mask_l[i].item())
                    ]
                    v_loc_m = verify_moving_balls_batch(env, metric, loc_mov_cands, p_arch, flow_steps=6)
                    sim_steps += len(loc_mov_cands) * 32 * 6
                    adm_m = _try_admit_hubs(v_loc_m)
                else:
                    v_loc_m, adm_m = [], []

                # Batch-verify direct parent -> child local rollout edges
                dir_srcs, dir_dsts, dir_seqs, dir_cuts = [], [], [], []
                for vh, hid in list(zip(v_loc_s, adm_s)) + list(zip(v_loc_m, adm_m)):
                    pid = int(vh.get("parent_hub", -1))
                    if pid >= 0 and pid != hid and vh.get("traj_acts") is not None:
                        dir_srcs.append(hubs[pid])
                        dir_dsts.append(hubs[hid])
                        dir_seqs.append(vh["traj_acts"])
                        dir_cuts.append(int(vh["traj_acts"].shape[0]))
                B_max_v = max(1, N // 64)
                for c0 in range(0, len(dir_srcs), B_max_v):
                    c1 = min(len(dir_srcs), c0 + B_max_v)
                    ve = verify_ball_edges_batch(
                        env, metric, dir_srcs[c0:c1], dir_dsts[c0:c1], dir_seqs[c0:c1], dir_cuts[c0:c1], p_arch
                    )
                    sim_steps += (c1 - c0) * 64 * 32
                    edges.extend(ve)

            # 3. GPU-Batched `k`-NN Directed Local Steering Percolation (`args.knn_pairs` pairs per round!)
            p_arch = torch.stack(passive_sinks[-64:], dim=0)
            _recompute_origin_reachability()
            perc_mid = compute_percolation_stats(len(hubs), edges, hubs)
            knn_pairs, comp_id_mid = select_knn_percolation_pairs(
                hubs,
                perc_mid,
                metric,
                attempted_pairs,
                n_select=args.knn_pairs,
                k_neighbors=14 if len(hubs) >= 350 else 12,
                comp_fail_counts=comp_fail_counts,
                rng=rng,
                concept_cut_pairs=active_concept_cuts,
            )
            attempted_pairs.update(knn_pairs)
            B_chunk = max(1, min(16, N // 64))
            new_nm_round: list[dict[str, Any]] = []
            for p0 in range(0, len(knn_pairs), B_chunk):
                sub_p = knn_pairs[p0 : p0 + B_chunk]
                s_balls = [hubs[u] for u, _ in sub_p]
                d_balls = [hubs[v] for _, v in sub_p]
                # First chunk holds Recursive Concept-Cut & Frontier Cut pairs -> multi-scale long horizon (up to 52 steps = 2.08s)!
                if p0 == 0:
                    h_st = 52 if (rnd >= 8 and rnd % 2 == 0) else 40
                    nk_st = 8 if h_st >= 48 else 6
                    ci_st = 8 if h_st >= 48 else 7
                else:
                    h_st, nk_st, ci_st = 26, 5, 7
                st_seqs, st_cuts, nms = steer_knn_pairs_batch(
                    env, metric, s_balls, d_balls, horizon=h_st, n_knots=nk_st, cem_iters=ci_st
                )
                sim_steps += N * ci_st * h_st
                ver_knn = verify_ball_edges_batch(
                    env, metric, s_balls, d_balls, st_seqs, st_cuts, p_arch, min_p_skill=0.58
                )
                sim_steps += len(sub_p) * 64 * (max(st_cuts) + 12)
                edges.extend(ver_knn)

                ok_pairs = {(int(e["src"]), int(e["dst"])) for e in ver_knn}
                for u_p, v_p in sub_p:
                    cu, cv = int(comp_id_mid[u_p]), int(comp_id_mid[v_p])
                    if (u_p, v_p) in ok_pairs:
                        if cu != cv:
                            comp_fail_counts[(cu, cv)] = 0
                    else:
                        pair_fail_counts[(u_p, v_p)] = pair_fail_counts.get((u_p, v_p), 0) + 1
                        if cu != cv:
                            comp_fail_counts[(cu, cv)] = comp_fail_counts.get((cu, cv), 0) + 1

                for nm in nms:
                    if (int(nm["parent_hub"]), -1) != (-1, -1):
                        new_nm_round.append(nm)

            # Update bounded diverse Near-Miss Frontier Ensemble (`<= 48` highest-progress novel endpoints)
            if new_nm_round:
                all_ho = torch.stack([h["o_sym"] for h in hubs], 0).to(device)
                for nm in new_nm_round:
                    d_nm = float(metric.dist_matrix(nm["o_sym"].to(device).unsqueeze(0), all_ho).min().item())
                    if d_nm >= 1.45:
                        near_miss_pool.append(nm)
                near_miss_pool.sort(key=lambda x: float(x.get("progress", 0.0)) / (1.0 + 0.5 * x.get("uses", 0)), reverse=True)
                near_miss_pool[:] = near_miss_pool[:48]

            # 4. High-Leverage Dynamic Excursion Probes (1 Origin-Reachable + 1 Global Tipping-Point Hub!)
            _recompute_origin_reachability()
            stat_reach = sorted(
                [h for h in hubs if h["reachable_from_origin"] and not h.get("is_moving", False)],
                key=lambda h: h["active_leverage"],
                reverse=True,
            )
            stat_global = sorted(
                [h for h in hubs if not h.get("is_moving", False)],
                key=lambda h: h["active_leverage"],
                reverse=True,
            )
            ex_launchers: list[dict[str, Any]] = []
            if stat_reach:
                ex_launchers.append(stat_reach[rnd % min(6, len(stat_reach))])
            if stat_global and rnd % 2 == 0:
                gp = stat_global[rnd % min(8, len(stat_global))]
                if all(gp["id"] != x["id"] for x in ex_launchers):
                    ex_launchers.append(gp)
            for l_hub in ex_launchers:
                t_seq, land_id = optimize_trick_excursion_cem(env, metric, l_hub, hubs, p_arch, horizon=28, cem_iters=5)
                sim_steps += N * 5 * 28
                ed_t = verify_macro_edge_noisy(env, metric, l_hub, hubs[land_id], t_seq, p_arch)
                sim_steps += 64 * 42
                if ed_t is not None:
                    edges.append(ed_t)

            if rnd % 5 == 0:
                edges = prune_pareto_edges(edges)
            _recompute_origin_reachability()
            if rnd % 2 == 0 and device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

            perc_end = compute_percolation_stats(len(hubs), edges, hubs)
            elapsed = prev_elapsed_s + (time.perf_counter() - t_start)
            reach_now = [h for h in hubs if h["reachable_from_origin"]]
            max_z_reach = max((h["observer"]["top_z"] for h in reach_now), default=0.0)
            max_z_all = max((h["observer"]["top_z"] for h in hubs), default=0.0)
            max_lev_r = max((h["active_leverage"] for h in reach_now), default=0.0)
            best_tr = max((e["trick_score"] for e in edges), default=0.0)
            arm_counts = {
                "global": sum(1 for h in hubs if h.get("seed_arm", "global") == "global"),
                "gap": sum(1 for h in hubs if h.get("seed_arm") == "gap"),
                "near_miss": sum(1 for h in hubs if h.get("seed_arm") == "near_miss"),
            }
            max_diode_fails = max(comp_fail_counts.values(), default=0)
            rec = {
                "round": rnd,
                "elapsed_s": elapsed,
                "sim_steps": sim_steps,
                "n_balls": perc_end["n_balls"],
                "n_stationary": perc_end["n_stationary"],
                "n_moving": perc_end["n_moving"],
                "n_unique_edges": perc_end["n_unique_edges"],
                "mean_out_degree": perc_end["mean_out_degree"],
                "largest_wcc_frac": perc_end["largest_wcc_frac"],
                "largest_scc_frac": perc_end["largest_scc_frac"],
                "origin_reach_frac": perc_end["origin_reach_frac"],
                "return_to_origin_frac": perc_end["return_to_origin_frac"],
                "max_z_reach": max_z_reach,
                "max_z_all": max_z_all,
                "max_lev_reach": max_lev_r,
                "mix_weights": dict(mix_info),
                "arm_ball_counts": arm_counts,
                "max_diode_fails": int(max_diode_fails),
            }
            percolation_history.append(rec)
            print(
                f"round {rnd:3d}/{args.rounds} ({elapsed:6.1f}s, {sim_steps/1e6:6.2f}M) | "
                f"balls={perc_end['n_balls']:4d}(S={perc_end['n_stationary']},M={perc_end['n_moving']} | G={arm_counts['global']},Gap={arm_counts['gap']},NM={arm_counts['near_miss']}) "
                f"edges={perc_end['n_unique_edges']:4d}(<k>={perc_end['mean_out_degree']:.2f}) | "
                f"WCC={100*perc_end['largest_wcc_frac']:4.0f}% SCC={100*perc_end['largest_scc_frac']:4.0f}% "
                f"Orig={100*perc_end['origin_reach_frac']:4.0f}%(Ret={100*perc_end['return_to_origin_frac']:3.0f}%) | "
                f"w=({mix_info['w_global']:.2f},{mix_info['w_gap']:.2f},{mix_info['w_front']:.2f}) | maxZ={max_z_reach:.3f}/{max_z_all:.3f}m",
                flush=True,
            )
            if args.checkpoint_every > 0 and (rnd % args.checkpoint_every == 0):
                hier_mid = build_commute_medoid_hierarchy(hubs, edges, metric, max_top_concepts=args.top_k_concepts)
                active_concept_cuts = list(hier_mid.get("unbridged_concept_cuts", []))
                _save_atomic_checkpoint(hier_cur=hier_mid)
            continue

        # Optional Mode B: Valid-State Seeding + Falling-Cat Contraction (256 broad seeds in Round 1, 64 tunneling/global on even rounds)
        if args.mode == "global_hybrid" and (rnd == 1 or rnd % 2 == 0):
            n_g_seeds = 256 if rnd == 1 else 64
            sq_g, sv_g, sa_g = sample_generic_valid_states(args.robot, n_g_seeds, hubs, rng)
            wg = torch.arange(n_g_seeds, device=device)
            obs_g = env.branch_from_snapshots(wg, sq_g, sv_g, sa_g)
            og_sym = metric.encode_obs(obs_g[:n_g_seeds])
            g_cands = [
                {
                    "qpos": sq_g[i],
                    "qvel": sv_g[i],
                    "sact": sa_g[i],
                    "o_sym": og_sym[i],
                    "parent_hub": -1,
                    "traj_acts": None,
                    "reachable_from_origin": False,
                }
                for i in range(n_g_seeds)
            ]
            v_global = cat_righting_contraction_and_verify(env, metric, g_cands, p_arch, cem_iters=6, horizon=18)
            sim_steps += n_g_seeds * 32 * (6 * 18 + 24)
            _try_admit_hubs(v_global)

        # ==================================================================
        # Forward Adaptive Multilevel Splitting (AMS) Cascade (`S` stages!)
        # ==================================================================
        reach_hubs = [h for h in hubs if h["reachable_from_origin"]]
        all_ho = torch.stack([h["o_sym"] for h in hubs], dim=0).to(device)
        # Pick up to 8 diverse reachable launch roots prioritizing Active Leverage & Novelty
        if len(reach_hubs) > 1:
            ro = torch.stack([h["o_sym"] for h in reach_hubs], dim=0).to(device)
            d_rr = metric.dist_matrix(ro, ro)
            d_rr.fill_diagonal_(1e6)
            sp = d_rr.min(dim=1).values.cpu().numpy()
        else:
            sp = np.ones(len(reach_hubs), dtype=np.float32)
        root_scores = [
            (h["active_leverage"] + 1.0) * (float(sp[i]) + 1.0) / math.sqrt(1.0 + h["visits"])
            for i, h in enumerate(reach_hubs)
        ]
        chosen_roots = [reach_hubs[i] for i in np.argsort(-np.array(root_scores))[: min(8, len(reach_hubs))]]
        for rh in chosen_roots:
            rh["visits"] += 1

        branch_root_ids = np.array([chosen_roots[i % len(chosen_roots)]["id"] for i in range(N)], dtype=np.int64)
        cur_qpos = torch.stack([hubs[rid]["qpos"] for rid in branch_root_ids], dim=0).to(device)
        cur_qvel = torch.stack([hubs[rid]["qvel"] for rid in branch_root_ids], dim=0).to(device)
        cur_sact = torch.stack([hubs[rid]["sact"] for rid in branch_root_ids], dim=0).to(device)
        cur_base = torch.stack([hubs[rid]["hold_act"] for rid in branch_root_ids], dim=0).to(device)
        branch_acts: list[torch.Tensor] = [torch.empty((0, env.act_dim)) for _ in range(N)]

        stage_h = args.stage_steps
        cascade_pool: list[dict[str, Any]] = []
        w_all = torch.arange(N, device=device)

        for stg in range(args.ams_stages):
            env.branch_from_snapshots(w_all, cur_qpos, cur_qvel, cur_sact, q_jitter=0.004 if stg == 0 else 0.0)
            prop_acts = sample_stage_proposals(N, stage_h, env.act_dim, cur_base, device)
            stg_obs = torch.empty((N, stage_h, env.obs_dim), device=device)
            any_bad_stg = torch.zeros(N, dtype=torch.bool, device=device)
            for t in range(stage_h):
                obs_t, _, bad_t = env.step(prop_acts[:, t], motor_noise_override=0.0, apply_sensor_noise=False)
                stg_obs[:, t] = obs_t
                any_bad_stg = any_bad_stg | bad_t
            sim_steps += N * stage_h

            if stg == 0:
                metric.calibrate_and_update(stg_obs[::2], prop_acts[::2], is_random_walk=False, update_rms=False)

            end_snaps = env.get_snapshots()
            o_end_sym = metric.encode_obs(stg_obs[:, -1])
            lev_s, o_hold_s, o_pass_s = probe_active_leverage_batch(
                env, metric, end_snaps["qpos"], end_snaps["qvel"], end_snaps["smoothed_action"], o_end_sym, p_arch, probe_steps=8
            )
            sim_steps += N * 16

            all_ho = torch.stack([h["o_sym"] for h in hubs], dim=0).to(device)
            nov_s = metric.dist_matrix(o_end_sym, all_ho).min(dim=1).values
            nov_s = torch.where(~any_bad_stg, nov_s, torch.full_like(nov_s, -10.0))

            surv_idx = select_niche_survivors(lev_s, nov_s, o_end_sym, metric, n_survivors)

            # Harvest top 4 active-leverage & top 2 novelty states from this splitting stage
            top_harvest = sorted(surv_idx, key=lambda idx: float((lev_s[idx] + 0.4 * nov_s[idx]).item()), reverse=True)[:6]
            for hi in top_harvest:
                full_a_hi = torch.cat([branch_acts[hi], prop_acts[hi].detach().cpu()], dim=0)
                cascade_pool.append(
                    {
                        "qpos": end_snaps["qpos"][hi].detach().cpu(),
                        "qvel": end_snaps["qvel"][hi].detach().cpu(),
                        "sact": end_snaps["smoothed_action"][hi].detach().cpu(),
                        "o_sym": o_end_sym[hi].detach().cpu(),
                        "score": float((lev_s[hi] + 0.4 * nov_s[hi]).item()),
                        "parent_hub": int(branch_root_ids[hi]),
                        "traj_acts": full_a_hi,
                        "reachable_from_origin": True,
                    }
                )

            # Clone the 64 survivors x 16 across all 1,024 worlds for Stage `stg + 1`!
            new_q, new_v, new_sa, new_ba, new_roots, new_b_acts = [], [], [], [], [], []
            for si in surv_idx:
                cat_a = torch.cat([branch_acts[si], prop_acts[si].detach().cpu()], dim=0)
                for _ in range(clones_per_surv):
                    new_q.append(end_snaps["qpos"][si])
                    new_v.append(end_snaps["qvel"][si])
                    new_sa.append(end_snaps["smoothed_action"][si])
                    new_ba.append(end_snaps["smoothed_action"][si])
                    new_roots.append(int(branch_root_ids[si]))
                    new_b_acts.append(cat_a)
            cur_qpos = torch.stack(new_q, 0)
            cur_qvel = torch.stack(new_v, 0)
            cur_sact = torch.stack(new_sa, 0)
            cur_base = torch.stack(new_ba, 0)
            branch_root_ids = np.array(new_roots, dtype=np.int64)
            branch_acts = new_b_acts

        # Contract & noisy-verify top 24 distinct candidates from the AMS cascade
        cascade_pool.sort(key=lambda c: c["score"], reverse=True)
        picked_cands: list[dict[str, Any]] = []
        for cp in cascade_pool:
            if len(picked_cands) >= 24:
                break
            if picked_cands:
                po = torch.stack([p["o_sym"] for p in picked_cands], 0).to(device)
                if float(metric.dist_matrix(cp["o_sym"].to(device).unsqueeze(0), po).min().item()) < 1.8:
                    continue
            picked_cands.append(cp)

        v_ams = cat_righting_contraction_and_verify(env, metric, picked_cands, p_arch, cem_iters=4, horizon=14)
        sim_steps += len(picked_cands) * 32 * (4 * 14 + 24)
        admitted = _try_admit_hubs(v_ams)

        # Verify noisy macro-edges for AMS trajectories whose hub was admitted
        for vh, hid in zip(v_ams, admitted):
            p_id = int(vh.get("parent_hub", -1))
            if p_id >= 0 and p_id != hid and vh.get("traj_acts") is not None and len(vh["traj_acts"]) <= 80:
                ed = verify_macro_edge_noisy(env, metric, hubs[p_id], hubs[hid], vh["traj_acts"], p_arch)
                sim_steps += 64 * (len(vh["traj_acts"]) + 14)
                if ed is not None:
                    edges.append(ed)
        _recompute_origin_reachability()

        # ==================================================================
        # Bridge Optimization (Connect Reachable Component -> High-Leverage Hubs)
        # & High-Leverage Trick Excursions
        # ==================================================================
        p_arch = torch.stack(passive_sinks[-64:], dim=0)
        reach_list = [h for h in hubs if h["reachable_from_origin"]]
        unreach_list = sorted(
            [h for h in hubs if not h["reachable_from_origin"]],
            key=lambda h: h["active_leverage"],
            reverse=True,
        )

        # Pick up to 5 bridge pairs per round: 3 nearest stepping-stone islands + 2 high-leverage targets!
        bridge_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        if unreach_list and reach_list:
            ro_t = torch.stack([h["o_sym"] for h in reach_list], 0).to(device)
            uo_t = torch.stack([h["o_sym"] for h in unreach_list], 0).to(device)
            d_ru = metric.dist_matrix(ro_t, uo_t).cpu().numpy()
            used_u: set[int] = set()
            for ui in np.argsort(d_ru.min(axis=0))[:3]:
                ri = int(np.argmin(d_ru[:, ui]))
                bridge_pairs.append((reach_list[ri], unreach_list[int(ui)]))
                used_u.add(int(ui))
            # Also try bridging from top-leverage reachable stepping stones directly toward top-leverage islands!
            for ui in range(min(6, len(unreach_list))):
                if len(bridge_pairs) >= 5:
                    break
                if ui not in used_u:
                    ri = int(np.argmin(d_ru[:, ui]))
                    bridge_pairs.append((reach_list[ri], unreach_list[ui]))
                    used_u.add(ui)
        elif len(reach_list) >= 3:
            top_r = sorted(reach_list, key=lambda h: h["active_leverage"], reverse=True)[:6]
            for _ in range(2):
                a_h, b_h = random.sample(top_r, 2)
                bridge_pairs.append((a_h, b_h))

        for sh, dh in bridge_pairs:
            b_seq = optimize_bridge_mppi_cem(env, metric, sh, dh, horizon=44, n_knots=7, cem_iters=10)
            sim_steps += N * 10 * 44
            ed = verify_macro_edge_noisy(env, metric, sh, dh, b_seq, p_arch)
            sim_steps += 64 * 58
            if ed is not None:
                edges.append(ed)
                if sh["reachable_from_origin"]:
                    dh["reachable_from_origin"] = True

        # Launch Dynamic Trick Excursions: 1 from top Origin-reachable hub + 1 from top Global Tipping-Point hub!
        trick_launchers: list[dict[str, Any]] = []
        reach_by_lev = sorted([h for h in hubs if h["reachable_from_origin"]], key=lambda h: h["active_leverage"], reverse=True)
        if reach_by_lev:
            trick_launchers.append(reach_by_lev[rnd % min(3, len(reach_by_lev))])
        global_by_lev = sorted(hubs, key=lambda h: h["active_leverage"], reverse=True)
        if global_by_lev:
            g_pick = global_by_lev[rnd % min(4, len(global_by_lev))]
            if all(g_pick["id"] != tl["id"] for tl in trick_launchers):
                trick_launchers.append(g_pick)

        for l_hub in trick_launchers:
            t_seq, land_id = optimize_trick_excursion_cem(env, metric, l_hub, hubs, p_arch, horizon=26, cem_iters=6)
            sim_steps += N * 6 * 26
            ed_t = verify_macro_edge_noisy(env, metric, l_hub, hubs[land_id], t_seq, p_arch)
            sim_steps += 64 * 40
            if ed_t is not None:
                edges.append(ed_t)

        _recompute_origin_reachability()

        if rnd % 2 == 0 and device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_start
        reach_now = [h for h in hubs if h["reachable_from_origin"]]
        max_z_reach = max((h["observer"]["top_z"] for h in reach_now), default=0.0)
        max_z_all = max((h["observer"]["top_z"] for h in hubs), default=0.0)
        max_lev_r = max((h["active_leverage"] for h in reach_now), default=0.0)
        best_tr = max((e["trick_score"] for e in edges), default=0.0)
        print(
            f"round {rnd:2d}/{args.rounds} ({elapsed:5.1f}s, {sim_steps/1e6:5.2f}M steps) | "
            f"hubs={len(hubs):3d} (origin_reach={len(reach_now):3d}) edges={len(edges):3d} | "
            f"maxLev_reach={max_lev_r:5.2f} | maxZ_reach={max_z_reach:.3f}m (all={max_z_all:.3f}m) | bestTrick={best_tr:5.1f}"
        )

    edges = prune_pareto_edges(edges)
    # Build Hierarchy (`Commute-Distance k-Medoids` for `kinodynamic_prm`, `Quantile Contraction` otherwise)
    if args.mode == "kinodynamic_prm":
        hier = build_commute_medoid_hierarchy(hubs, edges, metric, max_top_concepts=args.top_k_concepts)
    else:
        hier = build_quantile_contraction_hierarchy(hubs, edges, metric, max_top_concepts=args.top_k_concepts)
    top_ids = hier["top_concepts"]

    print("\n" + "=" * 78)
    print(f"=== TOP-LEVEL CONCEPTS EXTRACTED ({args.robot}, mode={args.mode}, {len(hier['layers'])} hierarchy layers) ===")
    for li in hier["layers"]:
        print(f"  Layer {li['level']}: {len(li['nodes']):3d} macro-nodes -> {li['nodes'][:10]}")
    max_lev_all = max((h["active_leverage"] for h in hubs), default=1.0)
    for ci, hid in enumerate(top_ids):
        h = hubs[hid]
        role = classify_concept_role(h, max_lev_all)
        share = 100.0 * len(hier["clusters"][hid]) / max(1, len(hubs))
        stab_str = (
            f"Tube={100*h.get('tube_coherence', 0.8):3.0f}%(MOV)"
            if h.get("is_moving", False)
            else f"Hold={100*h['p_stay']:3.0f}%     "
        )
        comm_r = float(h.get("commute_radius", 0.0))
        print(
            f"  Concept C{ci} (Ball #{hid:3d}, {'REACHABLE' if h['reachable_from_origin'] else 'ISLAND   '}): "
            f"{role:27s} | Lev={h['active_leverage']:5.2f} {stab_str} "
            f"Fam={share:4.1f}%(CommR={comm_r:4.1f}) | [z={h['observer']['top_z']:.3f}m, c={h['observer']['active_contacts']}]"
        )

    # Render Concept Cards
    render_concept_cards(args.robot, hubs, hier, out_dir / "concept_cards.png")

    # Multi-Criteria APSP Queries from Origin (#0) to Highest-Leverage Stationary Reachable Hub!
    reach_non0 = [h for h in hubs if h["reachable_from_origin"] and h["id"] != 0 and not h.get("is_moving", False)]
    if not reach_non0:
        reach_non0 = [h for h in hubs if h["reachable_from_origin"] and h["id"] != 0]
    named_strips: list[tuple[str, np.ndarray]] = []
    if reach_non0:
        goal_hub = max(reach_non0, key=lambda h: h["active_leverage"])
        print(f"\n=== MULTI-CRITERIA SHORTEST PATHS: Origin #0 -> Top Reachable Hub #{goal_hub['id']} (z={goal_hub['observer']['top_z']:.3f}m) ===")
        for w_mode in ("time", "effort", "risk"):
            dist_m, nxt_m, be_m = query_apsp_custom_weight(len(hubs), edges, mode=w_mode)
            path_e = extract_path(nxt_m, be_m, 0, int(goal_hub["id"]))
            if path_e:
                ex = execute_path_noisy_continuous(
                    args.robot,
                    hubs,
                    path_e,
                    metric,
                    motor_noise=args.motor_noise,
                    sensor_noise=args.sensor_noise,
                    nxt_mat=nxt_m,
                    best_edge_map=be_m,
                )
                tot_dt = sum(e["dt"] for e in path_e) * 0.04
                mean_eff = float(np.mean([e["effort"] for e in path_e]))
                cum_p = float(np.prod([e["p_skill"] for e in path_e]))
                lbl = (
                    f"APSP [{w_mode.upper()}]: #0 -> #{goal_hub['id']} ({len(path_e)} hops, {tot_dt:.1f}s, eff={mean_eff:.2f}, p={100*cum_p:.0f}%) "
                    f"| Noisy 0-Teleport: {ex['hops_hit']}/{ex['total_hops']} hops, peakZ={ex['peak_z']:.2f}m, finalZ={ex['final_z']:.2f}m (hold={ex['hold_pct']:.0f}%)"
                )
                print(" ", lbl)
                if w_mode in ("time", "effort"):
                    named_strips.append((lbl, ex["qpos_trace"]))

    # Top Discovered Macro-Tricks (up to 2 Origin-Connected + up to 2 Global High-Tipping Continent Tricks!)
    all_tricks = sorted([e for e in edges if e["trick_score"] > 0.5], key=lambda e: e["trick_score"], reverse=True)
    seen_pairs: set[tuple[int, int]] = set()
    picked_reach: list[dict[str, Any]] = []
    picked_global: list[dict[str, Any]] = []
    for te in all_tricks:
        pair = (te["src"], te["dst"])
        if pair in seen_pairs:
            continue
        if hubs[te["src"]]["reachable_from_origin"] and len(picked_reach) < 2:
            seen_pairs.add(pair)
            picked_reach.append(te)
        elif not hubs[te["src"]]["reachable_from_origin"] and len(picked_global) < 2:
            seen_pairs.add(pair)
            picked_global.append(te)
    picked_tricks = picked_reach + picked_global

    if picked_tricks:
        print("\n=== TOP DISCOVERED MACRO-TRICKS (High KL Control Precision x Macro-Excursion x Funnel Recovery) ===")
        dist_t, nxt_t, be_t = query_apsp_custom_weight(len(hubs), edges, mode="risk")
        for ti, te in enumerate(picked_tricks, start=1):
            is_r = hubs[te["src"]]["reachable_from_origin"]
            if is_r:
                prefix = extract_path(nxt_t, be_t, 0, int(te["src"]))
                full_p = prefix + [te]
                start_h = 0
                tag = "ORIGIN-CONNECTED"
            else:
                full_p = [te]
                start_h = int(te["src"])
                tag = f"ISLAND HUB #{start_h}"
            ex_t = execute_path_noisy_continuous(
                args.robot, hubs, full_p, metric, start_hub_id=start_h, motor_noise=args.motor_noise, sensor_noise=args.sensor_noise
            )
            lbl_t = (
                f"TRICK #{ti} [{tag}] (#{te['src']} -> #{te['dst']}): Score={te['trick_score']:.1f} "
                f"(KL={te['kl_precision']:.2f} nats: p_skill={100*te['p_skill']:.0f}% vs p_rand={100*te['p_rand']:.0f}%, Exc={te['peak_excursion']:.1f}) "
                f"| Noisy Exec: peakZ={ex_t['peak_z']:.2f}m, airborne={ex_t['airborne_ticks']} ticks, hold={ex_t['hold_pct']:.0f}%"
            )
            print(" ", lbl_t)
            named_strips.append((lbl_t, ex_t["qpos_trace"]))

    # Post-Hoc Static Graph Query: Natural Closed Directed Cycles (`u -> ... -> v -> ... -> u`)
    natural_cycles = extract_natural_cycles(hubs, edges, metric, top_k=3)
    if natural_cycles:
        print("\n=== NATURAL CYCLES EMERGING IN STATIC BALL GRAPH (Executed Continuously Over 2 Laps, 0 Teleports) ===")
        dist_c, nxt_c, be_c = query_apsp_custom_weight(len(hubs), edges, mode="time")
        for ci_idx, cyc in enumerate(natural_cycles, start=1):
            s_node = int(cyc["start_node"])
            if cyc["origin_reachable"] and s_node != 0:
                pre_c = extract_path(nxt_c, be_c, 0, s_node)
                two_laps = pre_c + cyc["edges"] + cyc["edges"]
                start_c = 0
                ctag = "ORIGIN->2-LAP CYCLE"
            else:
                two_laps = cyc["edges"] + cyc["edges"]
                start_c = s_node
                ctag = f"BALL #{s_node} 2-LAP CYCLE"
            ex_c = execute_path_noisy_continuous(
                args.robot,
                hubs,
                two_laps,
                metric,
                start_hub_id=start_c,
                motor_noise=args.motor_noise,
                sensor_noise=args.sensor_noise,
                hold_steps=16,
            )
            chain_str = "->".join(
                f"{nid}{'m' if hubs[nid].get('is_moving', False) else ''}" for nid in cyc["nodes"]
            )
            lbl_c = (
                f"CYCLE #{ci_idx} [{ctag}] ({chain_str}, T={0.04*cyc['period_steps']:.2f}s, p_lap={100*cyc['lap_prob']:.0f}%): "
                f"Noisy 2-Lap={ex_c['hops_hit']}/{ex_c['total_hops']} hops, xy={ex_c['xy_disp']:.2f}m, peakZ={ex_c['peak_z']:.2f}m"
            )
            print(" ", lbl_c)
            if ci_idx == 1:
                named_strips.append((lbl_c, ex_c["qpos_trace"]))

    render_Labeled_filmstrip_rows(args.robot, named_strips, out_dir / "paths_and_tricks.png")

    _save_atomic_checkpoint(hier_cur=hier, cycles_cur=natural_cycles)
    ckpt = torch.load(out_dir / "contraction_atlas.pt", map_location="cpu", weights_only=False)
    print(f"\nSaved Scale-Free Contraction Atlas & visuals to {out_dir}/ ({prev_elapsed_s + (time.perf_counter() - t_start):.1f}s)", flush=True)
    return ckpt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scale-Free Contraction-Hierarchy & Adaptive Multilevel Splitting Atlas")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "snake", "rover"], default="humanoid_open")
    p.add_argument("--mode", choices=["ams", "global_hybrid", "kinodynamic_prm"], default="kinodynamic_prm")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--max-balls", type=int, default=240)
    p.add_argument("--top-k-concepts", type=int, default=10)
    p.add_argument("--time-budget-sec", type=float, default=0.0)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--knn-pairs", type=int, default=64)
    p.add_argument("--ams-stages", type=int, default=8)
    p.add_argument("--stage-steps", type=int, default=10)
    p.add_argument("--motor-noise", type=float, default=0.03)
    p.add_argument("--sensor-noise", type=float, default=0.02)
    p.add_argument("--save-dir", type=str, default="atlas_ams_humanoid")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_ams_atlas(parse_args())
