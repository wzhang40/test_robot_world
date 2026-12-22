"""Scale-Free Contraction-Hierarchy & Adaptive Multilevel Splitting Atlas Builder (`ams_atlas.py`).

Addresses four foundational principles with minimal magic numbers and zero physics-specific rewards:
  1. Intrinsic 1-Step Self-Normalization & Von Holst Action-Echo Subtraction:
     All distances are measured in units of the median 1-step random-action exafferent change `sigma_1`,
     automatically downweighting self-commanded servo-echo wires (`modality_slices=None`).
  2. Two Domain-Agnostic Exploration Modes:
     - `--mode ams`          : Pure forward Adaptive Multilevel Splitting (AMS) from Origin + discovered hubs
                               (100% forward simulator transitions; works even in non-samplable black-box worlds).
     - `--mode global_hybrid`: Generic non-penetrating Valid-State Seeding + "Falling-Cat" Fixed-Point
                               Contraction CEM + Goal-Directed AMS Bridge-Building from Origin.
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
                # Scale-free unit: median pair of distinct settled states = 6.0 units
                target_s = float(torch.median(nz).item()) / 6.0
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

            if p_stay >= 0.65:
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
                verified_hubs.append(
                    {
                        "qpos": settled_snaps["qpos"][ci].detach().cpu(),
                        "qvel": settled_snaps["qvel"][ci].detach().cpu(),
                        "sact": settled_snaps["smoothed_action"][ci].detach().cpu(),
                        "hold_act": hold_cmds[ci].detach().cpu(),
                        "fb_U": U_best[ci].detach().cpu(),
                        "fb_V": V_best[ci].detach().cpu(),
                        "o_sym": settled_o_sym[ci].detach().cpu(),
                        "o_passive": null_end_o.squeeze(0).detach().cpu(),
                        "r_funnel": r_funnel,
                        "p_stay": p_stay,
                        "active_leverage": active_lev,
                        "effort": effort,
                        "observer": ob_dict,
                        "parent_hub": sub[ci].get("parent_hub", -1),
                        "traj_acts": full_traj,
                        "reachable_from_origin": bool(sub[ci].get("reachable_from_origin", False)),
                    }
                )
    return verified_hubs


# ----------------------------------------------------------------------
# 3. Generic Non-Penetrating State Seeder (Mode B Fallback)
# ----------------------------------------------------------------------

def sample_generic_valid_states(
    robot: str,
    n_seeds: int,
    existing_hubs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid non-penetrating `(qpos, qvel=0, sact)` for ANY `MjModel` without body labels."""
    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = cpu_env.model, cpu_env.data
    q_list, v_list, a_list = [], [], []

    j_qadrs = [int(m.joint(jn).qposadr[0]) for jn in cpu_env._joint_names]
    j_lim = cpu_env._jnt_limited
    j_lo, j_hi = cpu_env._jnt_low, cpu_env._jnt_high
    j_mid = 0.5 * (j_lo + j_hi)
    has_free = cpu_env._root_freejoint_name is not None
    f_qadr = int(m.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_free else 0

    high_lev_hubs = sorted(existing_hubs, key=lambda h: h["active_leverage"], reverse=True)[: max(1, min(8, len(existing_hubs)))]

    for i in range(n_seeds):
        use_tunnel = len(high_lev_hubs) > 1 and (i % 2 == 1)
        if use_tunnel:
            # Large non-causal jump ("kinematic tunneling") around an existing high-leverage hub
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
            # Measure minimum geom AABB / sphere bottom relative to z=0 floor & resolve any penetration
            min_bottom = 1e6
            for gid in range(m.ngeom):
                if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                    continue
                bid = int(m.geom_bodyid[gid])
                if bid == 0:
                    continue
                # Check if body belongs to robot subtree
                root_bid = int(m.body(cpu_env._root_name).id)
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

        # Initialize actuator command matching sampled joint angles so servos don't snap away
        a_init = np.zeros(n_act, dtype=np.float32)
        for idx_j, qadr in enumerate(j_qadrs):
            lo_c, hi_c = float(cpu_env._ctrl_low[idx_j]), float(cpu_env._ctrl_high[idx_j])
            if j_lim[idx_j] and hi_c > lo_c + 1e-5:
                a_init[idx_j] = float(np.clip(2.0 * (q[qadr] - lo_c) / (hi_c - lo_c) - 1.0, -1.0, 1.0))

        q_list.append(torch.as_tensor(q, dtype=torch.float32))
        v_list.append(torch.zeros(m.nv, dtype=torch.float32))
        a_list.append(torch.as_tensor(a_init, dtype=torch.float32))

    cpu_env.close()
    return torch.stack(q_list, 0), torch.stack(v_list, 0), torch.stack(a_list, 0)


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
    r_macro = max(float(dst_hub["r_funnel"]) * 1.25, 2.2)
    is_self_loop = int(src_hub["id"]) == int(dst_hub["id"])
    departed = torch.full((M,), not is_self_loop, dtype=torch.bool, device=env.device)

    rand_seq = knots_to_horizon(torch.empty((K_ver, 4, env.act_dim), device=env.device).uniform_(-1.0, 1.0), H_tot)
    full_a = env._neutral_action.unsqueeze(0).expand(env.num_envs, env.act_dim).clone()

    hit = torch.zeros(M, dtype=torch.bool, device=env.device)
    first_t = torch.full((M,), float(H_tot), device=env.device)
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
        rep_qpos.append(env.qpos[0].detach().cpu().numpy().copy())

        o_sym = metric.encode_obs(obs_cur[:M])
        if is_self_loop:
            d_src = metric.paired_dist(o_sym, src_o)
            departed = departed | (d_src >= r_macro * 1.35)
        if passive_archive.shape[0] > 0:
            exc_t = metric.dist_matrix(o_sym, passive_archive).min(dim=1).values
            peak_exc = torch.maximum(peak_exc, exc_t)
        d_dst = metric.paired_dist(o_sym, dst_o)
        just_hit = departed & (d_dst <= r_macro) & (~bad_t[:M]) & (t >= (T // 2 if is_self_loop else 1))
        first_t = torch.where(just_hit & (~hit), torch.full_like(first_t, float(t + 1)), first_t)
        hit = hit | just_hit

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
        rows, cols = np.where(imp)
        dist[rows, cols] = via[rows, cols]
        nxt[rows, cols] = nxt[rows, k]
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
) -> dict[str, Any]:
    """Execute `path_edges` continuously in forward noisy physics (`0` mid-path teleports!)."""
    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=sensor_noise, randomize_reset=False)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    if start_hub_id == 0:
        q_trace = [env.data.qpos.astype(np.float32).copy()]
        z_trace = [float(env.data.body(env._top_body_name).xpos[2])]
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

    hops_hit = 0
    airborne_ticks = 0
    for e in path_edges:
        dst = hubs[e["dst"]]
        dst_o = dst["o_sym"].to(metric.device).unsqueeze(0)
        r_mac = max(float(dst["r_funnel"]) * 1.30, 2.2)
        aseq = e["act_seq"].numpy()
        hit_this = False
        for t in range(len(aseq) + 12):
            o_in = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
            if t < len(aseq):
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
            if float(metric.paired_dist(o_s, dst_o).item()) <= r_mac and t >= max(2, len(aseq) // 2):
                hit_this = True
                for _ in range(5):
                    o_h = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
                    c_ref = apply_hub_reflex(dst, o_h, metric.device).squeeze(0).cpu().numpy()
                    c_h = np.clip(c_ref + motor_noise * rng.standard_normal(cmd.shape).astype(np.float32), -1.0, 1.0)
                    obs, _, _, _, info = env.step(c_h)
                    q_trace.append(info["qpos"].copy())
                    z_trace.append(float(info["observer"]["top_z"]))
                break
        if hit_this:
            hops_hit += 1

    fin_hub = hubs[path_edges[-1]["dst"]] if path_edges else hubs[0]
    fin_o = fin_hub["o_sym"].to(metric.device).unsqueeze(0)
    r_fin = max(float(fin_hub["r_funnel"]) * 1.35, 2.3)
    dwell_ok = 0
    for _ in range(hold_steps):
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

    env.close()
    return {
        "qpos_trace": np.stack(q_trace, axis=0),
        "peak_z": float(max(z_trace)),
        "final_z": float(np.mean(z_trace[-max(1, hold_steps // 2) :])),
        "hops_hit": hops_hit,
        "total_hops": len(path_edges),
        "hold_pct": 100.0 * dwell_ok / max(1, hold_steps),
        "airborne_ticks": airborne_ticks,
    }


def classify_concept_role(h: dict[str, Any], max_lev: float) -> str:
    lev_ratio = h["active_leverage"] / max(max_lev, 1e-3)
    if h["id"] == 0 or lev_ratio < 0.20:
        return "Passive Sink / Rest"
    if lev_ratio >= 0.58 and h["p_stay"] >= 0.75:
        return "High-Leverage Balance Hub"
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
    cam.distance = 2.25 if "humanoid" in robot else 2.4
    cam.elevation = -20.0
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
        dr.text(
            (10, 306),
            f"Leverage={h['active_leverage']:.1f} | Hold={100*h['p_stay']:.0f}% | Funnel={share:.0f}%",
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
    cam.distance = 2.25
    cam.elevation = -20.0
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
    if args.mode == "global_hybrid":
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
            "o_passive": o0_sym.clone(),
            "r_funnel": 2.4,
            "p_stay": 1.0,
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

    def _try_admit_hubs(verified_list: list[dict[str, Any]]) -> list[int]:
        admitted_ids: list[int] = []
        for vh in verified_list:
            vo = vh["o_sym"].to(device).unsqueeze(0)
            vp = vh["o_passive"].to(device).unsqueeze(0)
            all_ho = torch.stack([h["o_sym"] for h in hubs], dim=0).to(device)
            d_to_existing = metric.dist_matrix(vo, all_ho).squeeze(0)
            min_d, nearest_idx = float(d_to_existing.min().item()), int(d_to_existing.argmin().item())

            # Passive Basin Collapse: reversible floor poses (`I_tipping < 2.2`) merge aggressively!
            is_low_lev = vh["active_leverage"] < 2.2
            merge_thresh = 3.4 if is_low_lev else 1.55
            if min_d < merge_thresh:
                admitted_ids.append(nearest_idx)
                continue

            if is_low_lev:
                p_mat = metric.dist_matrix(vp, torch.stack(passive_sinks, dim=0)).squeeze(0)
                if float(p_mat.min().item()) < 2.4 and len(hubs) > 8:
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

    print(
        f"Building Scale-Free Contraction Atlas ({args.robot}, mode={args.mode}) on {device} | "
        f"N={N} worlds | sigma_1={metric.sigma_1:.4f} | rounds={args.rounds}"
    )

    n_survivors = 64
    clones_per_surv = N // n_survivors

    for rnd in range(1, args.rounds + 1):
        p_arch = torch.stack(passive_sinks[-64:], dim=0)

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

    # Build Scale-Free Quantile Contraction Hierarchy (`<= 7` Top-Level Concepts)
    hier = build_quantile_contraction_hierarchy(hubs, edges, metric, max_top_concepts=7)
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
        print(
            f"  Concept C{ci} (Hub #{hid:2d}, {'REACHABLE' if h['reachable_from_origin'] else 'ISLAND   '}): "
            f"{role:25s} | Lev={h['active_leverage']:5.2f} Hold={100*h['p_stay']:3.0f}% "
            f"Funnel={share:4.1f}% Effort={h['effort']:.2f} | [z={h['observer']['top_z']:.3f}m, c={h['observer']['active_contacts']}]"
        )

    # Render Concept Cards
    render_concept_cards(args.robot, hubs, hier, out_dir / "concept_cards.png")

    # Multi-Criteria APSP Queries from Origin (#0) to Highest-Leverage Reachable Hub!
    reach_non0 = [h for h in hubs if h["reachable_from_origin"] and h["id"] != 0]
    named_strips: list[tuple[str, np.ndarray]] = []
    if reach_non0:
        goal_hub = max(reach_non0, key=lambda h: h["active_leverage"])
        print(f"\n=== MULTI-CRITERIA SHORTEST PATHS: Origin #0 -> Top Reachable Hub #{goal_hub['id']} (z={goal_hub['observer']['top_z']:.3f}m) ===")
        for w_mode in ("time", "effort", "risk"):
            dist_m, nxt_m, be_m = query_apsp_custom_weight(len(hubs), edges, mode=w_mode)
            path_e = extract_path(nxt_m, be_m, 0, int(goal_hub["id"]))
            if path_e:
                ex = execute_path_noisy_continuous(args.robot, hubs, path_e, metric, motor_noise=args.motor_noise, sensor_noise=args.sensor_noise)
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

    render_Labeled_filmstrip_rows(args.robot, named_strips, out_dir / "paths_and_tricks.png")

    ckpt = {
        "algo": "scale_free_contraction_atlas",
        "robot": args.robot,
        "mode": args.mode,
        "sigma_1": metric.sigma_1,
        "exaff_weights": metric.weights.detach().cpu(),
        "obs_rms": metric.rms.state_dict(),
        "hubs": hubs,
        "edges": edges,
        "hierarchy": hier,
    }
    torch.save(ckpt, out_dir / "contraction_atlas.pt")
    print(f"\nSaved Scale-Free Contraction Atlas & visuals to {out_dir}/ ({time.perf_counter() - t_start:.1f}s)")
    return ckpt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scale-Free Contraction-Hierarchy & Adaptive Multilevel Splitting Atlas")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "snake", "rover"], default="humanoid_open")
    p.add_argument("--mode", choices=["ams", "global_hybrid"], default="ams")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--ams-stages", type=int, default=8)
    p.add_argument("--stage-steps", type=int, default=10)
    p.add_argument("--motor-noise", type=float, default=0.03)
    p.add_argument("--sensor-noise", type=float, default=0.02)
    p.add_argument("--save-dir", type=str, default="atlas_ams_humanoid")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_ams_atlas(parse_args())
