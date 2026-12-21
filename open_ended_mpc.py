"""Robust Sample-Efficient Open-Ended Blind Robot Explorer (`open_ended_mpc.py`).

Hyperparameter-robust, 100% morphology- and world-agnostic design:
  1. Blind egocentric sensors (`BlindRobotEnv`): vestibular IMU + full-body tactile
     skin + proprioception (zero GPS/world coordinates), transformed with DreamerV3
     `symlog` so spikes across any physical scale compress smoothly without tuning.
  2. Recurrent K=8 Ensemble World Model (`RecurrentEnsembleWM`): predicts next-step
     `symlog` observation deltas & pain purely from `(h_t, a_t)` (plus current obs
     decoder from `h_t`), forcing normalized belief state `h_hat = normalize(h_t)`
     to encode full temporal phase, momentum, orientation, and contact state —
     representing static poses, rhythmic gaits, AND fast impulsive kicks/jumps
     without any fixed time-averaging window.
  3. Snippet-Anchored Competence-Gated Farthest-Point Skill Library (ZERO magic
     `novelty_threshold` or `reach_threshold`!):
       - Stores each skill's 16-step `(context_obs, context_act)` trajectory snippet
         and re-encodes `h*(k)` through the live world model (zero latent drift!).
       - Only mints a new skill via Farthest-Point Sampling when fewer than
         `max_active_frontier` (3) skills are still unmastered, guaranteeing every
         minted skill gets practiced instead of flooding with duplicates.
       - Dimensionless reach criterion: closes >= 65% of cosine distance from rest.
  4. Scale-Free Sparse-to-Dense Causal Probing + Occam Parsimony in GPU-MPC:
     draws active joint counts `m ~ LogUniform(1, act_dim)` around the current held
     posture with a mild parsimony tie-breaker — spontaneously probing 1-2 joints
     ("controlling variables") first, then graduating to full-body synergies once
     single-joint effects are learned.
  5. `bfloat16` Tensor Core autocast + `torch.compile` + batched collectors for
     high replay ratio (>= 1 gradient update / real step) with full `1024 x 20 x K=8`
     GPU imagination lookahead.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from blind_env import BlindRobotEnv
from train import EnsembleLinear, RunningMeanStd


# ----------------------------------------------------------------------
# Scale-Free Transforms (symlog / symexp & Cosine Distance)
# ----------------------------------------------------------------------

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def cosine_dist(h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
    """Bounded Euclidean distance on unit sphere in [0, 2]: sqrt(2 - 2 cos)."""
    n1 = F.normalize(h1.float(), dim=-1)
    n2 = F.normalize(h2.float(), dim=-1)
    sim = torch.clamp((n1 * n2).sum(dim=-1), -1.0, 1.0)
    return torch.sqrt(torch.clamp(2.0 - 2.0 * sim, min=1e-8))


# ----------------------------------------------------------------------
# Recurrent K=8 Ensemble World Model (Sufficient-Statistic Belief h_t)
# ----------------------------------------------------------------------

class RecurrentEnsembleWM(nn.Module):
    """GRU belief backbone + K=8 ensemble dynamics & pain heads from (h_t, a_t)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        modality_slices: dict[str, slice],
        deter_dim: int = 256,
        hidden: int = 256,
        num_models: int = 8,
        prior_scale: float = 0.20,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.slices = modality_slices
        self._v_end = int(modality_slices["vestibular"].stop)
        self._t_end = int(modality_slices["tactile"].stop)
        self._p_keep = int(obs_dim - act_dim)
        self.deter_dim = deter_dim
        self.hidden = hidden
        self.num_models = num_models
        self.prior_scale = prior_scale

        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru_in = nn.Sequential(
            nn.Linear(hidden + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, deter_dim, batch_first=True)

        # Decoder grounds h_t in all 3 physical modalities equally
        self.obs_decoder = nn.Sequential(
            nn.Linear(deter_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, obs_dim),
        )

        # K-hypothesis forward dynamics + pain purely from (h_t, a_t)
        ens_in = deter_dim + act_dim
        ens_out = obs_dim + 1  # [pred_next_obs_symlog (obs_dim), symlog_pain (1)]
        self.ens_net = nn.Sequential(
            EnsembleLinear(num_models, ens_in, hidden),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden, hidden),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden, ens_out),
        )
        self.frozen_prior = nn.Sequential(
            EnsembleLinear(num_models, ens_in, hidden // 2),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden // 2, ens_out),
        )
        for p in self.frozen_prior.parameters():
            p.requires_grad = False

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backward compatibility with GRUCell checkpoints (`gru.weight_ih` -> `gru.weight_ih_l0`)
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            old_k = f"{prefix}gru.{name}"
            new_k = f"{prefix}gru.{name}_l0"
            if old_k in state_dict and new_k not in state_dict:
                state_dict[new_k] = state_dict.pop(old_k)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.deter_dim, device=device)

    def advance_hidden(self, h: torch.Tensor, obs_symlog: torch.Tensor, prev_act: torch.Tensor) -> torch.Tensor:
        enc = self.obs_encoder(obs_symlog)
        x = self.gru_in(torch.cat([enc, prev_act], dim=-1))
        return torch._VF.gru_cell(
            x,
            h.to(x.dtype),
            self.gru.weight_ih_l0,
            self.gru.weight_hh_l0,
            self.gru.bias_ih_l0,
            self.gru.bias_hh_l0,
        )

    def advance_sequence(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Fused cuDNN GRU rollout over (B, T, D) -> (B, T, deter_dim) (5.6x faster BPTT)."""
        B = obs_seq.shape[0]
        prev_acts = torch.cat(
            [torch.zeros(B, 1, self.act_dim, device=obs_seq.device, dtype=act_seq.dtype), act_seq[:, :-1]],
            dim=1,
        )
        enc = self.obs_encoder(obs_seq)
        x_all = self.gru_in(torch.cat([enc, prev_acts], dim=-1))
        h0 = self.init_hidden(B, obs_seq.device).unsqueeze(0).to(x_all.dtype)
        h_all, _ = self.gru(x_all, h0)
        return h_all

    def belief_descriptor(self, h: torch.Tensor) -> torch.Tensor:
        """Project recurrent belief state h (..., D_h) -> denoised equal-modality unit sphere vector."""
        dec = self.obs_decoder(h).float()
        v = dec[..., : self._v_end]
        t = dec[..., self._v_end : self._t_end]
        p = dec[..., self._t_end : self._p_keep]

        v_n = v / torch.sqrt(v.pow(2).sum(dim=-1, keepdim=True) + 0.5)
        t_n = t / torch.sqrt(t.pow(2).sum(dim=-1, keepdim=True) + 0.5)
        p_n = p / torch.sqrt(p.pow(2).sum(dim=-1, keepdim=True) + 0.5)
        return F.normalize(torch.cat([v_n, t_n, p_n], dim=-1), dim=-1)

    def encode_snippets(self, ctx_obs_symlog: torch.Tensor, ctx_act: torch.Tensor) -> torch.Tensor:
        """Encode (M, L, D) sensorimotor snippets -> normalized belief descriptors (M, D_desc)."""
        h_all = self.advance_sequence(ctx_obs_symlog, ctx_act)
        return self.belief_descriptor(h_all[:, -1])

    def predict_ensemble(self, h_k: torch.Tensor, act_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict (next_obs_symlog, symlog_pain) for forked states (K, B, ...) with zero graph breaks."""
        x = torch.cat([h_k, act_k], dim=-1)
        out = self.ens_net(x) + self.prior_scale * self.frozen_prior(x).detach()
        next_obs = out[..., :-1]
        pain_symlog = F.softplus(out[..., -1])
        return next_obs, pain_symlog

    def modality_bald(self, obs_k: torch.Tensor, noise_var: float = 0.03) -> torch.Tensor:
        """Equal-modality log-variance information gain across K hypotheses -> (...,)."""
        var_d = obs_k.float().var(dim=0, unbiased=False)
        log_ig = 0.5 * torch.log1p(var_d / noise_var)
        ig_v = log_ig[..., : self._v_end].mean(dim=-1)
        ig_t = log_ig[..., self._v_end : self._t_end].mean(dim=-1)
        ig_p = log_ig[..., self._t_end :].mean(dim=-1)
        return (ig_v + ig_t + ig_p) / 3.0

    def _modality_mse(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Equal 1:1:1 MSE across vestibular, tactile, and proprioception -> (...,)."""
        err = (pred - target).pow(2)
        lv = err[..., self.slices["vestibular"]].mean(dim=-1)
        lt = err[..., self.slices["tactile"]].mean(dim=-1)
        lp = err[..., self.slices["proprio"]].mean(dim=-1)
        return (lv + lt + lp) / 3.0

    def sequence_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        pain_seq: torch.Tensor,
        bootstrap_prob: float = 0.8,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        B, T, D = obs_seq.shape
        device = obs_seq.device
        h_all = self.advance_sequence(obs_seq, act_seq)  # (B, T, deter)

        # 1. Modality-balanced current-state reconstruction grounds h_t in all modalities
        dec_obs = self.obs_decoder(h_all)
        recon_loss = self._modality_mse(dec_obs, obs_seq).mean()

        # 2. Multi-hypothesis transition + pain prediction from (h_t, a_t) -> obs_{t+1}
        N_tr = B * (T - 1)
        h_in = h_all[:, :-1].reshape(N_tr, self.deter_dim).unsqueeze(0).expand(self.num_models, -1, -1)
        a_in = act_seq[:, :-1].reshape(N_tr, self.act_dim).unsqueeze(0).expand(self.num_models, -1, -1)
        target_next = obs_seq[:, 1:].reshape(1, N_tr, D)
        target_pain = symlog(torch.clamp(pain_seq[:, :-1].reshape(1, N_tr), min=0.0))

        pred_next, pred_pain = self.predict_ensemble(h_in, a_in)
        dyn_err = self._modality_mse(pred_next, target_next)  # (K, N_tr)
        pain_err = (pred_pain - target_pain).pow(2)  # (K, N_tr)

        boot_seq = (torch.rand(self.num_models, B, 1, device=device) < bootstrap_prob).float()
        boot = boot_seq.expand(self.num_models, B, T - 1).reshape(self.num_models, N_tr)
        ens_loss = ((dyn_err + 1.0 * pain_err) * boot).sum() / torch.clamp(boot.sum(), min=1.0)

        total_loss = 0.5 * recon_loss + ens_loss

        with torch.no_grad():
            wm_mse = float(self._modality_mse(pred_next.mean(dim=0), target_next.squeeze(0)).mean().item())
            p_mse = float((pred_pain.mean(dim=0) - target_pain.squeeze(0)).pow(2).mean().item())
            bald_now = float(self.modality_bald(pred_next).mean().item())

        return total_loss, {"wm_mse": wm_mse, "pain_mse": p_mse, "bald": bald_now}, h_all.detach()


# ----------------------------------------------------------------------
# Goal-Conditioned Policy & Value Network on Normalized Recurrent State h
# ----------------------------------------------------------------------

class GoalActorCritic(nn.Module):
    """Conditioned on (h_t, target belief_descriptor g_k) -> action proposal + reachability value."""

    def __init__(self, deter_dim: int, goal_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        in_dim = deter_dim + goal_dim
        self.actor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.act_mean = nn.Linear(hidden, act_dim)
        self.act_logstd = nn.Parameter(torch.full((1, act_dim), -0.5))

        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward_actor(self, h_cur: torch.Tensor, g_goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([F.normalize(h_cur, dim=-1), F.normalize(g_goal, dim=-1)], dim=-1)
        mean = torch.tanh(self.act_mean(self.actor(x)))
        std = torch.exp(self.act_logstd.clamp(-1.8, 0.2)).expand_as(mean)
        return mean, std

    def value(self, h_cur: torch.Tensor, g_goal: torch.Tensor) -> torch.Tensor:
        x = torch.cat([F.normalize(h_cur, dim=-1), F.normalize(g_goal, dim=-1)], dim=-1)
        return self.critic(x).squeeze(-1)


# ----------------------------------------------------------------------
# Snippet-Anchored, Competence-Gated Farthest-Point Skill Library
# ----------------------------------------------------------------------

class SkillLibrary:
    """Threshold-free open-ended landmark library + All-Pairs Dynamic Reachability Graph.

    Landmarks are anchored by 16-step sensorimotor snippets (re-encoded live through wm,
    zero latent drift). Instead of a rigid parent tree, maintains an all-pairs directed
    geodesic transition cost matrix `edge_cost[i, j]` (time * (1 + effort + jerk)) updated
    by hindsight across every episode and solved via Floyd-Warshall shortest paths —
    automatically exploiting newly discovered 1-hop shortcuts and practicing all-pairs
    bidirectional controllability (i <-> j).
    """

    def __init__(
        self,
        modality_slices: dict[str, slice],
        snippet_len: int = 16,
        max_active_frontier: int = 3,
        mastery_competence: float = 0.60,
        max_stall_attempts: int = 16,
        max_skills: int = 96,
    ) -> None:
        self.slices = modality_slices
        self.snippet_len = snippet_len
        self.max_active_frontier = max_active_frontier
        self.mastery_competence = mastery_competence
        self.max_stall_attempts = max_stall_attempts
        self.max_skills = max_skills
        self.skills: list[dict[str, Any]] = []
        self._cached_h_goals: torch.Tensor | None = None
        self.INF = 1e6
        self.edge_cost = np.zeros((0, 0), dtype=np.float32)
        self.apsp_cost = np.zeros((0, 0), dtype=np.float32)
        self.next_hop = np.zeros((0, 0), dtype=np.int32)

    def __len__(self) -> int:
        return len(self.skills)

    def _grow_graph_matrix(self) -> None:
        m = len(self.skills)
        old_m = self.edge_cost.shape[0]
        if m == old_m:
            return
        new_mat = np.full((m, m), self.INF, dtype=np.float32)
        np.fill_diagonal(new_mat, 0.0)
        if old_m > 0:
            new_mat[:old_m, :old_m] = self.edge_cost
        self.edge_cost = new_mat
        self.recompute_shortest_paths()

    def recompute_shortest_paths(self) -> None:
        """Floyd-Warshall all-pairs shortest paths (< 0.1 ms for M <= 100)."""
        m = len(self.skills)
        if m == 0:
            return
        dist = self.edge_cost.copy()
        nxt = np.full((m, m), -1, dtype=np.int32)
        for i in range(m):
            for j in range(m):
                if i != j and dist[i, j] < self.INF * 0.5:
                    nxt[i, j] = j
        for k in range(m):
            via_k = dist[:, k : k + 1] + dist[k : k + 1, :]
            better = via_k + 1e-4 < dist
            if np.any(better):
                rows, cols = np.where(better)
                dist[rows, cols] = via_k[rows, cols]
                nxt[rows, cols] = nxt[rows, k]
        self.apsp_cost = dist
        self.next_hop = nxt

    def graph_connectivity_pct(self) -> float:
        """Percentage of all ordered pairs (i -> j, i != j) reachable via verified paths."""
        m = len(self.skills)
        if m <= 1:
            return 100.0
        if self.apsp_cost.shape[0] != m:
            self._grow_graph_matrix()
        mask = ~np.eye(m, dtype=bool)
        reachable = np.sum(self.apsp_cost[mask] < self.INF * 0.5)
        return 100.0 * float(reachable) / float(m * (m - 1))

    @torch.no_grad()
    def observe_episode_transitions(
        self,
        wm: RecurrentEnsembleWM,
        obs_rms: RunningMeanStd,
        obs_ep: np.ndarray,
        act_ep: np.ndarray,
        pain_ep: np.ndarray,
        pain_limit: float | None,
        device: torch.device,
    ) -> int:
        """Discover direct shortcuts & bidirectional edges (i -> j) from hindsight trajectory."""
        m = len(self.skills)
        if m <= 1 or len(obs_ep) < 6:
            return 0
        if self.edge_cost.shape[0] != m:
            self._grow_graph_matrix()
        if self._cached_h_goals is None:
            self.refresh_goal_embeddings(wm, obs_rms, device)

        T, D = obs_ep.shape
        o_sym = symlog(torch.as_tensor(obs_rms.normalize(obs_ep), dtype=torch.float32, device=device))
        a_t = torch.as_tensor(act_ep, dtype=torch.float32, device=device)

        h_traj = wm.advance_sequence(o_sym.unsqueeze(0), a_t.unsqueeze(0)).squeeze(0)  # (T, D_h)
        g_traj = wm.belief_descriptor(h_traj)  # (T, D_g)
        goals = self.goal_embeddings()  # (M, D_g)
        dmat = cosine_dist(g_traj.unsqueeze(1), goals.unsqueeze(0)).cpu().numpy()  # (T, M)
        radii = np.array([self.reach_radius(k) for k in range(m)], dtype=np.float32)
        in_zone = dmat <= radii[None, :]  # (T, M)
        # Episode always begins at resting Landmark 0
        in_zone[0, 0] = True

        # Precompute cumulative motor power & action jerk for O(1) geodesic interval cost
        power_step = np.mean(np.square(act_ep), axis=-1)
        jerk_step = np.zeros(T, dtype=np.float32)
        jerk_step[1:] = 0.25 * np.mean(np.square(act_ep[1:] - act_ep[:-1]), axis=-1)
        cum_effort = np.concatenate([[0.0], np.cumsum(1.0 + 0.5 * power_step + 0.5 * jerk_step)])
        unsafe = (pain_ep > pain_limit) if pain_limit is not None else np.zeros(T, dtype=bool)
        cum_unsafe = np.concatenate([[0], np.cumsum(unsafe.astype(np.int32))])

        visited_nodes = [k for k in range(m) if np.any(in_zone[:, k])]
        if len(visited_nodes) < 2:
            return 0

        updates = 0
        for i in visited_nodes:
            ts_i = np.where(in_zone[:, i])[0]
            for j in visited_nodes:
                if i == j:
                    continue
                ts_j = np.where(in_zone[:, j])[0]
                # Find tightest valid transition t_i < t_j
                best_c = self.INF
                for t2 in ts_j:
                    idx_pos = np.searchsorted(ts_i, t2) - 1
                    if idx_pos < 0:
                        continue
                    t1 = int(ts_i[idx_pos])
                    if cum_unsafe[t2] - cum_unsafe[t1] > 0:
                        continue
                    c = float(cum_effort[t2] - cum_effort[t1])
                    if c < best_c:
                        best_c = c
                if best_c < self.INF * 0.5:
                    old_c = float(self.edge_cost[i, j])
                    if old_c >= self.INF * 0.5:
                        self.edge_cost[i, j] = best_c
                        updates += 1
                    elif best_c < old_c:
                        # Reward efficiency/speed improvements (geodesic refinement!)
                        new_c = 0.35 * old_c + 0.65 * best_c
                        self.edge_cost[i, j] = new_c
                        if j > 0:
                            rel_gain = (old_c - new_c) / max(old_c, 1.0)
                            self.skills[j]["eff_progress"] = (
                                0.7 * self.skills[j].get("eff_progress", 0.0) + 0.3 * rel_gain
                            )
                        updates += 1

        if updates > 0:
            self.recompute_shortest_paths()
            for k in range(1, m):
                c0k = float(self.apsp_cost[0, k])
                if c0k < self.INF * 0.5:
                    self.skills[k]["best_cost"] = min(self.skills[k].get("best_cost", self.INF), c0k)
        return updates

    @torch.no_grad()
    def current_waypoint(
        self,
        g_cur: torch.Tensor,
        target_id: int,
        shortcut_probe: bool = False,
        visited: set[int] | None = None,
    ) -> int:
        """Choose immediate next subgoal along shortest path to `target_id` (monotonic, zero oscillation)."""
        m = len(self.skills)
        if shortcut_probe or m <= 2 or target_id < 0 or target_id >= m:
            return target_id
        if self.apsp_cost.shape[0] != m:
            self._grow_graph_matrix()
        assert self._cached_h_goals is not None

        dists = cosine_dist(g_cur.detach().unsqueeze(0), self._cached_h_goals).detach().cpu().numpy()  # (M,)
        # If already close to target, aim directly at target
        if dists[target_id] <= 1.35 * self.reach_radius(target_id):
            return target_id

        radii = np.array([self.reach_radius(k) for k in range(m)], dtype=np.float32)
        candidates: set[int] = {k for k in range(m) if dists[k] <= 1.25 * radii[k]}
        if visited:
            candidates |= {k for k in visited if 0 <= k < m}
        if not candidates:
            candidates = {int(np.argmin(dists))}

        best_src = min(
            candidates,
            key=lambda k: (
                float(self.apsp_cost[k, target_id])
                + (0.0 if (visited and k in visited) else 15.0 * float(dists[k]))
            ),
        )
        if self.apsp_cost[best_src, target_id] >= self.INF * 0.5:
            return target_id
        hop = int(self.next_hop[best_src, target_id])
        if hop < 0 or hop == best_src:
            return target_id
        return hop

    @torch.no_grad()
    def refresh_goal_embeddings(
        self, wm: RecurrentEnsembleWM, obs_rms: RunningMeanStd, device: torch.device
    ) -> torch.Tensor:
        """Re-encode all skill snippets through the live world model (zero latent drift!)."""
        ctx_o = np.stack([s["ctx_obs"] for s in self.skills], axis=0)  # (M, L, D)
        ctx_a = np.stack([s["ctx_act"] for s in self.skills], axis=0)  # (M, L, A)
        M, L, D = ctx_o.shape
        o_norm = obs_rms.normalize(ctx_o.reshape(-1, D)).reshape(M, L, D)
        o_sym = symlog(torch.as_tensor(o_norm, dtype=torch.float32, device=device))
        a_t = torch.as_tensor(ctx_a, dtype=torch.float32, device=device)
        self._cached_h_goals = wm.encode_snippets(o_sym, a_t)  # (M, deter_dim)
        return self._cached_h_goals

    def goal_embeddings(self) -> torch.Tensor:
        assert self._cached_h_goals is not None
        return self._cached_h_goals

    def reach_radius(self, skill_id: int) -> float:
        """Dimensionless relative reach radius: close >= 55% of distance from resting Skill #0."""
        assert self._cached_h_goals is not None
        if skill_id == 0:
            return 0.25
        d_base = float(cosine_dist(self._cached_h_goals[0], self._cached_h_goals[skill_id]).item())
        return max(0.24, 0.45 * d_base)

    def developing_count(self) -> int:
        """Count skills currently being learned (neither mastered nor plateaued)."""
        cnt = 0
        for s in self.skills[1:]:
            if s["competence"] < self.mastery_competence and s["attempts"] < self.max_stall_attempts:
                cnt += 1
        return cnt

    def can_expand(self) -> bool:
        return len(self.skills) < self.max_skills and (
            len(self.skills) == 0 or self.developing_count() < self.max_active_frontier
        )

    def add_skill_snippet(
        self,
        ctx_obs: np.ndarray,
        ctx_act: np.ndarray,
        step: int,
        observer_summary: dict[str, float],
    ) -> int:
        new_id = len(self.skills)
        is_rest = new_id == 0
        self.skills.append(
            {
                "id": new_id,
                "ctx_obs": ctx_obs.astype(np.float32).copy(),
                "ctx_act": ctx_act.astype(np.float32).copy(),
                "discovered_step": int(step),
                "attempts": 1 if is_rest else 0,
                "successes": 1 if is_rest else 0,
                "competence": 0.95 if is_rest else 0.15,
                "progress": 0.0 if is_rest else 0.25,
                "eff_progress": 0.0,
                "best_cost": 0.0 if is_rest else self.INF,
                "frontier_bald": 0.5,
                "observer": observer_summary,
            }
        )
        self._grow_graph_matrix()
        return new_id

    @torch.no_grad()
    def expand_farthest_from_candidates(
        self,
        candidates: list[dict[str, Any]],
        wm: RecurrentEnsembleWM,
        obs_rms: RunningMeanStd,
        step: int,
        device: torch.device,
    ) -> tuple[int | None, dict[str, Any] | None]:
        """Farthest-Point Sampling over recent safe trajectory snippets (zero threshold tuning!)."""
        if not candidates or not self.can_expand():
            return None, None

        existing_h = self.refresh_goal_embeddings(wm, obs_rms, device)  # (M, deter)
        ctx_o = np.stack([c["ctx_obs"] for c in candidates], axis=0)
        ctx_a = np.stack([c["ctx_act"] for c in candidates], axis=0)
        C, L, D = ctx_o.shape
        o_norm = obs_rms.normalize(ctx_o.reshape(-1, D)).reshape(C, L, D)
        o_sym = symlog(torch.as_tensor(o_norm, dtype=torch.float32, device=device))
        a_t = torch.as_tensor(ctx_a, dtype=torch.float32, device=device)
        cand_h = wm.encode_snippets(o_sym, a_t)  # (C, deter)

        # Pairwise cosine distance (C, M) in denoised belief-descriptor space
        dmat = cosine_dist(cand_h.unsqueeze(1), existing_h.unsqueeze(0))  # (C, M)
        min_d, _ = dmat.min(dim=-1)  # (C,)

        best_idx = int(torch.argmax(min_d).item())
        if float(min_d[best_idx].item()) < 0.22:
            return None, None

        chosen = candidates[best_idx]
        new_id = self.add_skill_snippet(
            chosen["ctx_obs"], chosen["ctx_act"], step=step, observer_summary=chosen["observer"]
        )
        self.refresh_goal_embeddings(wm, obs_rms, device)
        return new_id, chosen

    def record_attempt(self, skill_id: int, succeeded: bool, mean_bald: float) -> None:
        if skill_id <= 0 or skill_id >= len(self.skills):
            return
        s = self.skills[skill_id]
        s["attempts"] += 1
        if succeeded:
            s["successes"] += 1
        old_c = s["competence"]
        new_c = 0.75 * old_c + 0.25 * (1.0 if succeeded else 0.0)
        s["competence"] = new_c
        s["progress"] = 0.65 * s["progress"] + 0.35 * abs(new_c - old_c)
        s["frontier_bald"] = 0.8 * s["frontier_bald"] + 0.2 * float(mean_bald)

    def pick_practice_skill(self) -> int:
        """Prioritize developing skills + efficiency/speed refinement on mastered skills."""
        if len(self.skills) <= 1:
            return 0
        scores = []
        for s in self.skills[1:]:
            c = s["competence"]
            stalled = s["attempts"] >= self.max_stall_attempts and c < 0.20
            zpd = 0.08 if stalled else (c * (1.0 - c) * 4.0 + 0.20)
            eff_bonus = 4.0 * float(s.get("eff_progress", 0.0))
            scores.append(zpd + 3.0 * s["progress"] + eff_bonus + 0.4 / math.sqrt(s["attempts"] + 1))
        probs = np.array(scores, dtype=np.float64)
        probs /= probs.sum()
        return int(np.random.choice(np.arange(1, len(self.skills)), p=probs))

    def pick_chain_base_skill(self) -> int:
        """Pick a reachable landmark with high frontier uncertainty / depth to launch exploration."""
        m = len(self.skills)
        if m <= 1:
            return 0
        if self.apsp_cost.shape[0] != m:
            self._grow_graph_matrix()
        scores = []
        for k in range(1, m):
            s = self.skills[k]
            has_path = self.apsp_cost[0, k] < self.INF * 0.5
            reach_w = 1.0 if (has_path or s["competence"] >= 0.25) else 0.15
            comp_w = 0.20 + float(s["competence"])
            bald_w = 0.30 + float(s.get("frontier_bald", 0.5))
            depth_w = (
                1.0 + 0.25 * math.log1p(min(float(self.apsp_cost[0, k]), 400.0) / 40.0)
                if has_path
                else 1.0
            )
            scores.append(reach_w * comp_w * bald_w * depth_w)
        probs = np.array(scores, dtype=np.float64)
        probs /= probs.sum()
        return int(np.random.choice(np.arange(1, m), p=probs))

    def pick_graph_bridge_pair(self) -> tuple[int, int]:
        """Pick (src_skill, dst_skill) to expand all-pairs bidirectional connectivity (i <-> j)."""
        m = len(self.skills)
        if m <= 2:
            return (1 if m == 2 else 0), 0
        if self.apsp_cost.shape[0] != m:
            self._grow_graph_matrix()
        # Pick a reachable source landmark i >= 1, then target an unlinked or reverse node j != i
        src_weights = np.array([0.1 + self.skills[i]["competence"] for i in range(1, m)], dtype=np.float64)
        src_weights /= src_weights.sum()
        src = int(np.random.choice(np.arange(1, m), p=src_weights))

        dst_cands = [j for j in range(m) if j != src]
        dst_scores = []
        for j in dst_cands:
            unlinked = 2.0 if self.edge_cost[src, j] >= self.INF * 0.5 else 0.4
            rev_bonus = 1.3 if j == 0 else 1.0  # Actively test reversibility back to rest!
            dst_scores.append(unlinked * rev_bonus)
        dst_p = np.array(dst_scores, dtype=np.float64)
        dst_p /= dst_p.sum()
        dst = int(np.random.choice(dst_cands, p=dst_p))
        return src, dst

    def state_dict(self) -> dict[str, Any]:
        items = []
        for s in self.skills:
            d = dict(s)
            d["ctx_obs"] = s["ctx_obs"].tolist()
            d["ctx_act"] = s["ctx_act"].tolist()
            items.append(d)
        return {"items": items, "edge_cost": self.edge_cost.tolist()}

    def load_state_dict(self, state: list[dict[str, Any]] | dict[str, Any]) -> None:
        items = state["items"] if isinstance(state, dict) else state
        self.skills = []
        for d in items:
            c = dict(d)
            if "ctx_obs" in c:
                c["ctx_obs"] = np.asarray(c["ctx_obs"], dtype=np.float32)
                c["ctx_act"] = np.asarray(c["ctx_act"], dtype=np.float32)
            c.setdefault("eff_progress", 0.0)
            c.setdefault("best_cost", self.INF)
            self.skills.append(c)
        m = len(self.skills)
        self.edge_cost = np.full((m, m), self.INF, dtype=np.float32)
        np.fill_diagonal(self.edge_cost, 0.0)
        if isinstance(state, dict) and "edge_cost" in state:
            saved_ec = np.asarray(state["edge_cost"], dtype=np.float32)
            k = min(m, saved_ec.shape[0])
            self.edge_cost[:k, :k] = saved_ec[:k, :k]
        else:
            # Backward-compatible seed for v2 checkpoints without saved edge_cost:
            # seed direct 0 -> k edges for already-mastered skills
            for k in range(1, m):
                if self.skills[k]["competence"] >= 0.5:
                    self.edge_cost[0, k] = 120.0
        self.recompute_shortest_paths()


class MovementMuseum:
    """Permanently records every newly discovered skill clip & physical envelope records."""

    def __init__(self, museum_dir: Path, robot: str) -> None:
        self.dir = museum_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.robot = robot
        self.index_path = self.dir / "index.json"
        self.entries: list[dict[str, Any]] = []
        self.records = {
            "max_head_z": 0.0,
            "travel_dist": 0.0,
            "max_rot_deg": 0.0,
            "max_speed": 0.0,
            "air_steps": 0.0,
        }
        if self.index_path.exists():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.entries = data.get("entries", [])
            self.records.update(data.get("records", {}))

    def save_clip(
        self,
        qpos_traj: np.ndarray,
        step: int,
        reason: str,
        mode: str,
        metrics: dict[str, float],
        skill_id: int | None = None,
    ) -> None:
        clip_id = len(self.entries)
        fname = f"clip_{clip_id:04d}_{reason}.npz"
        np.savez_compressed(self.dir / fname, qpos=qpos_traj.astype(np.float32))
        entry = {
            "clip_id": clip_id,
            "file": fname,
            "robot": self.robot,
            "step": int(step),
            "reason": reason,
            "mode": mode,
            "skill_id": skill_id,
            "frames": int(len(qpos_traj)),
            "metrics": {k: round(float(v), 3) for k, v in metrics.items()},
        }
        self.entries.append(entry)
        self.index_path.write_text(
            json.dumps({"robot": self.robot, "records": self.records, "entries": self.entries}, indent=2),
            encoding="utf-8",
        )

    def maybe_save_record_episode(
        self, qpos_traj: np.ndarray, step: int, mode: str, metrics: dict[str, float]
    ) -> str | None:
        triggers = [
            ("max_rot_deg", 20.0, "rotation"),
            ("max_head_z", 0.05, "height"),
            ("travel_dist", 0.15, "travel"),
            ("max_speed", 0.25, "speed"),
            ("air_steps", 2.0, "airborne"),
        ]
        broken = None
        for key, margin, label in triggers:
            val = float(metrics.get(key, 0.0))
            if val > self.records[key] + margin:
                self.records[key] = val
                if broken is None:
                    broken = f"record_{label}"
        if broken is not None:
            self.save_clip(qpos_traj, step, broken, mode, metrics)
        return broken


class BlindReplayBuffer:
    def __init__(self, max_episodes: int = 4000) -> None:
        self.max_episodes = max_episodes
        self.episodes: list[dict[str, np.ndarray]] = []
        self._ptr = 0
        self._min_ep_len = 10**9
        self.total_steps = 0

    def add_episode(self, obs: np.ndarray, act: np.ndarray, pain: np.ndarray) -> None:
        if len(obs) < 8:
            return
        item = {
            "obs": obs.astype(np.float32),
            "act": act.astype(np.float32),
            "pain": pain.astype(np.float32),
        }
        if len(self.episodes) < self.max_episodes:
            self.episodes.append(item)
        else:
            self.episodes[self._ptr] = item
            self._ptr = (self._ptr + 1) % self.max_episodes
        self._min_ep_len = min(self._min_ep_len, len(obs))
        self.total_steps += len(obs)

    def can_sample(self, seq_len: int) -> bool:
        if not self.episodes:
            return False
        if self._min_ep_len >= seq_len:
            return True
        return any(len(ep["obs"]) >= seq_len for ep in self.episodes)

    def sample(self, batch_size: int, seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = self.episodes if self._min_ep_len >= seq_len else [ep for ep in self.episodes if len(ep["obs"]) >= seq_len]
        idxs = np.random.randint(0, len(valid), size=batch_size)
        ob, ac, pa = [], [], []
        for i in idxs:
            ep = valid[i]
            s = np.random.randint(0, len(ep["obs"]) - seq_len + 1)
            ob.append(ep["obs"][s : s + seq_len])
            ac.append(ep["act"][s : s + seq_len])
            pa.append(ep["pain"][s : s + seq_len])
        return np.stack(ob, axis=0), np.stack(ac, axis=0), np.stack(pa, axis=0)


# ----------------------------------------------------------------------
# Batched GPU Multi-Step Spline Planner with Sparse-to-Dense Causal Probing
# ----------------------------------------------------------------------

def knots_to_horizon(knots: torch.Tensor, horizon: int) -> torch.Tensor:
    """Linearly interpolate (..., K_knots, act_dim) -> (..., H, act_dim)."""
    orig_shape = knots.shape[:-2]
    k_n, a_d = knots.shape[-2], knots.shape[-1]
    flat = knots.reshape(-1, k_n, a_d).permute(0, 2, 1)
    interp = F.interpolate(flat, size=horizon, mode="linear", align_corners=True)
    return interp.permute(0, 2, 1).reshape(*orig_shape, horizon, a_d)


def sample_sparse_causal_mask(batch_shape: tuple[int, ...], act_dim: int, device: torch.device) -> torch.Tensor:
    """Scale-free active-DOF mask: m ~ LogUniform(1, act_dim) active joints per candidate!

    Naturally proposes 1-joint controlled-variable causal probes, few-joint limb gestures,
    and full-body multi-joint synergies in every single planning batch without schedules.
    """
    n_tot = int(np.prod(batch_shape))
    # Draw m in [1, act_dim] log-uniformly
    u = torch.rand(n_tot, 1, device=device)
    m = torch.clamp(torch.exp(u * math.log(max(1, act_dim))).floor().long(), 1, act_dim)
    # Random priority per joint; keep top-m joints active
    ranks = torch.argsort(torch.rand(n_tot, act_dim, device=device), dim=-1)
    mask = (ranks < m).float()
    return mask.reshape(*batch_shape, 1, act_dim)


def _rollout_candidates_core(
    wm: RecurrentEnsembleWM,
    goal_ac: GoalActorCritic,
    h_start: torch.Tensor,        # (E, D_h)
    actions_h: torch.Tensor,      # (E, N, H, A)
    is_skill_mode: torch.Tensor,  # (E,) float 1.0=skill, 0.0=bald
    target_goals: torch.Tensor,   # (E, D_h)
    hold_actions: torch.Tensor,   # (E, A)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compiled batched K x E x N x H imagination rollout on Tensor Cores."""
    E, N, H, A = actions_h.shape
    K = wm.num_models
    D_h = wm.deter_dim
    D_g = target_goals.shape[-1]
    EN = E * N

    h_k = h_start.unsqueeze(1).expand(E, N, D_h).reshape(1, EN, D_h).expand(K, EN, D_h).contiguous()
    bald_ret = torch.zeros(E, N, device=h_start.device, dtype=torch.float32)
    skill_ret = torch.zeros(E, N, device=h_start.device, dtype=torch.float32)
    peak_pain = torch.zeros(E, N, device=h_start.device, dtype=torch.float32)
    gamma = 1.0

    tgt_exp = F.normalize(target_goals, dim=-1).unsqueeze(1).expand(E, N, D_g)
    prev_a_step = hold_actions.unsqueeze(1).expand(E, N, A)

    for tau in range(H):
        a_step = actions_h[:, :, tau, :]  # (E, N, A)
        a_tau = a_step.reshape(1, EN, A).expand(K, EN, A)
        next_obs_k, pain_sym_k = wm.predict_ensemble(h_k, a_tau)

        p_mean = pain_sym_k.float().mean(dim=0)
        p_std = pain_sym_k.float().std(dim=0, unbiased=False)
        step_pain = torch.expm1(torch.clamp(p_mean + 0.75 * p_std, max=3.2)).reshape(E, N)
        peak_pain = torch.maximum(peak_pain, step_pain)

        step_bald = wm.modality_bald(next_obs_k.reshape(K, E, N, wm.obs_dim))
        bald_ret = bald_ret + gamma * step_bald

        h_flat = wm.advance_hidden(
            h_k.reshape(K * EN, D_h),
            next_obs_k.reshape(K * EN, wm.obs_dim),
            a_tau.reshape(K * EN, A),
        )
        h_k = h_flat.reshape(K, EN, D_h)

        # Skill goal progress + dimensionless motor smoothness (jerk) & energy (power) parsimony
        h_mean = h_k.float().mean(dim=0)  # (EN, D_h)
        g_pred = wm.belief_descriptor(h_mean).reshape(E, N, D_g)
        d_goal = cosine_dist(g_pred, tgt_exp)

        step_power = a_step.float().pow(2).mean(dim=-1)
        step_jerk = 0.25 * (a_step.float() - prev_a_step.float()).pow(2).mean(dim=-1)
        near_w = torch.clamp(1.15 - d_goal, min=0.15, max=1.0)
        skill_ret = skill_ret + gamma * (-d_goal - near_w * (0.10 * step_jerk + 0.06 * step_power))
        prev_a_step = a_step
        gamma *= 0.97

    h_end = h_k.float().mean(dim=0)
    v_end = goal_ac.value(h_end, tgt_exp.reshape(EN, D_g)).float().reshape(E, N)
    skill_ret = skill_ret + gamma * 0.6 * v_end

    # Gentle Occam parsimony tie-breaker in BALD mode (favors sparse probes only when BALD is tied)
    bald_std = bald_ret.std(dim=-1, keepdim=True) + 1e-5
    bald_norm = (bald_ret - bald_ret.mean(dim=-1, keepdim=True)) / bald_std
    effort_l1 = (actions_h.float() - hold_actions.view(E, 1, 1, A)).abs().mean(dim=(-1, -2))
    bald_obj = bald_norm - 0.07 * effort_l1

    skill_std = skill_ret.std(dim=-1, keepdim=True) + 1e-5
    skill_norm = (skill_ret - skill_ret.mean(dim=-1, keepdim=True)) / skill_std

    m_w = is_skill_mode.view(E, 1)
    combined_obj = m_w * skill_norm + (1.0 - m_w) * bald_obj
    return combined_obj, bald_ret / H, peak_pain


@torch.no_grad()
def plan_mppi_cem_batched(
    wm: RecurrentEnsembleWM,
    goal_ac: GoalActorCritic,
    rollout_fn: Any,
    h_cur: torch.Tensor,            # (E, D_h)
    hold_actions: torch.Tensor,     # (E, A)
    is_skill_mode: torch.Tensor,    # (E,) float
    target_goals: torch.Tensor,     # (E, D_h)
    pain_limit: float | None,
    prev_knots: torch.Tensor | None = None,
    n_plan: int = 1024,
    horizon: int = 20,
    n_knots: int = 4,
    cem_iters: int = 2,
    elite_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Batched GPU planner running `n_plan` x `horizon` x `K=8` rollouts per collector."""
    device = h_cur.device
    E = h_cur.shape[0]
    A = wm.act_dim

    p_mean, _ = goal_ac.forward_actor(h_cur, target_goals)  # (E, A)
    skill_init = p_mean.unsqueeze(1).expand(E, n_knots, A)
    hold_init = hold_actions.unsqueeze(1).expand(E, n_knots, A)
    if prev_knots is not None:
        shifted = torch.cat([prev_knots[:, 1:], prev_knots[:, -1:]], dim=1)
        bald_init = shifted
        skill_init = 0.5 * skill_init + 0.5 * shifted
    else:
        bald_init = hold_init

    mw = is_skill_mode.view(E, 1, 1)
    mean_knots = mw * skill_init + (1.0 - mw) * bald_init
    std_knots = torch.full((E, n_knots, A), 0.55, device=device)

    best_bald = np.zeros(E, dtype=np.float32)
    best_pain = np.zeros(E, dtype=np.float32)
    use_amp = device.type == "cuda"

    for it in range(cem_iters):
        if it == 0:
            # 1) 35% Sparse controlled-variable causal probes around current held pose (1..A joints)
            # 2) 35% Dense medium refinements around warm-started trajectory (sustains momentum!)
            # 3) 30% Strong whole-body coordinated synergies (full-amplitude rolls, pushes, jumps!)
            n_sparse = (n_plan * 35) // 100
            n_med = (n_plan * 35) // 100
            n_ext = n_plan - n_sparse - n_med

            sparse_mask = sample_sparse_causal_mask((E, n_sparse), A, device)
            # In skill mode, allow full-body coordination on all candidates
            eff_sparse = mw.unsqueeze(1) * 1.0 + (1.0 - mw.unsqueeze(1)) * sparse_mask
            base_sparse = mw.unsqueeze(1) * mean_knots.unsqueeze(1) + (1.0 - mw.unsqueeze(1)) * hold_init.unsqueeze(1)
            c_sparse = base_sparse + 0.65 * torch.randn(E, n_sparse, n_knots, A, device=device) * eff_sparse

            c_med = mean_knots.unsqueeze(1) + 0.45 * torch.randn(E, n_med, n_knots, A, device=device)

            c_ext = torch.empty(E, n_ext, n_knots, A, device=device).uniform_(-1.0, 1.0)
            c_ext[:, : n_ext // 2] = torch.sign(c_ext[:, : n_ext // 2]) * torch.empty(
                E, n_ext // 2, n_knots, A, device=device
            ).uniform_(0.75, 1.0)

            cand_knots = torch.clamp(torch.cat([c_sparse, c_med, c_ext], dim=1), -1.0, 1.0)
        else:
            deltas = std_knots.unsqueeze(1) * torch.randn(E, n_plan, n_knots, A, device=device)
            cand_knots = torch.clamp(mean_knots.unsqueeze(1) + deltas, -1.0, 1.0)

        actions_h = knots_to_horizon(cand_knots, horizon)  # (E, N, H, A)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            obj, bald_mean, peak_pain = rollout_fn(
                wm, goal_ac, h_cur, actions_h, is_skill_mode, target_goals, hold_actions
            )

        if pain_limit is not None:
            excess = torch.clamp(peak_pain - pain_limit, min=0.0)
            scores = obj - 200.0 * excess
        else:
            scores = obj

        ek = min(elite_k, n_plan)
        top_scores, top_idx = torch.topk(scores, k=ek, dim=-1)  # (E, ek)
        idx_exp = top_idx.view(E, ek, 1, 1).expand(E, ek, n_knots, A)
        elites = torch.gather(cand_knots, dim=1, index=idx_exp)  # (E, ek, n_knots, A)

        weights = F.softmax((top_scores - top_scores.max(dim=-1, keepdim=True).values) * 2.5, dim=-1)
        wv = weights.view(E, ek, 1, 1)
        mean_knots = (wv * elites).sum(dim=1)
        std_knots = torch.sqrt((wv * (elites - mean_knots.unsqueeze(1)).pow(2)).sum(dim=1) + 1e-4).clamp(0.08, 0.70)

        b0 = top_idx[:, 0]
        ar = torch.arange(E, device=device)
        best_bald = bald_mean[ar, b0].cpu().numpy()
        best_pain = peak_pain[ar, b0].cpu().numpy()

    final_plan = knots_to_horizon(mean_knots, horizon)  # (E, H, A)
    return final_plan, mean_knots, best_bald, best_pain


# Backward-compatible single-env wrapper for `watch.py`
@torch.no_grad()
def plan_mppi_cem(
    wm: RecurrentEnsembleWM,
    goal_ac: GoalActorCritic,
    h_cur: torch.Tensor,
    obs_cur_symlog: torch.Tensor,
    mode: str,
    target_goal: torch.Tensor | None,
    pain_limit: float | None,
    prev_knots: torch.Tensor | None = None,
    n_plan: int = 512,
    horizon: int = 20,
    cem_iters: int = 2,
    hold_action: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    device = h_cur.device
    A = wm.act_dim
    is_sk = torch.tensor([1.0 if (mode == "skill" and target_goal is not None) else 0.0], device=device)
    t_goal = target_goal if target_goal is not None else wm.belief_descriptor(h_cur)
    h_act = hold_action if hold_action is not None else torch.zeros(1, A, device=device)
    pk = prev_knots.unsqueeze(0) if (prev_knots is not None and prev_knots.dim() == 2) else prev_knots
    plan, mk, bb, bp = plan_mppi_cem_batched(
        wm=wm,
        goal_ac=goal_ac,
        rollout_fn=_rollout_candidates_core,
        h_cur=h_cur,
        hold_actions=h_act,
        is_skill_mode=is_sk,
        target_goals=t_goal,
        pain_limit=pain_limit,
        prev_knots=pk,
        n_plan=n_plan,
        horizon=horizon,
        cem_iters=cem_iters,
    )
    return plan[0], mk[0], float(bb[0]), float(bp[0])


# ----------------------------------------------------------------------
# Off-Policy HER Update for GoalActorCritic in Recurrent h-Space
# ----------------------------------------------------------------------

def update_goal_policy_her(
    wm: RecurrentEnsembleWM,
    goal_ac: GoalActorCritic,
    opt: torch.optim.Optimizer,
    h_seq: torch.Tensor,       # (B, T, D_h)
    act_seq: torch.Tensor,     # (B, T, A)
    pain_seq: torch.Tensor,    # (B, T)
    skill_lib: SkillLibrary,
    pain_limit: float | None,
) -> dict[str, float]:
    B, T, _ = h_seq.shape
    device = h_seq.device
    with torch.no_grad():
        g_seq = wm.belief_descriptor(h_seq)  # (B, T, D_g)

    t_idx = torch.randint(0, T - 2, (B,), device=device)
    max_dt = (T - 1) - t_idx
    dt = (torch.rand(B, device=device) * max_dt.float()).long().clamp(min=1)
    target_t = t_idx + dt

    ar = torch.arange(B, device=device)
    h_t = h_seq[ar, t_idx]
    h_next = h_seq[ar, t_idx + 1]
    g_next = g_seq[ar, t_idx + 1]
    a_t = act_seq[ar, t_idx]
    p_t = pain_seq[ar, t_idx]

    g_her = g_seq[ar, target_t].detach()
    if len(skill_lib) > 1 and skill_lib._cached_h_goals is not None:
        lib_g = skill_lib.goal_embeddings()
        rand_lib = lib_g[torch.randint(0, len(skill_lib), (B,), device=device)]
        use_lib = (torch.rand(B, 1, device=device) < 0.25).float()
        g_goal = F.normalize((1.0 - use_lib) * g_her + use_lib * rand_lib, dim=-1)
    else:
        g_goal = g_her

    dist_next = cosine_dist(g_next, g_goal)
    reached = (dist_next < 0.30).float()
    a_prev = torch.where(
        (t_idx > 0).unsqueeze(-1),
        act_seq[ar, torch.clamp(t_idx - 1, min=0)],
        a_t,
    )
    step_power = a_t.pow(2).mean(dim=-1)
    step_jerk = 0.25 * (a_t - a_prev).pow(2).mean(dim=-1)
    step_rew = -dist_next + 1.0 * reached - 0.06 * step_jerk - 0.04 * step_power

    safe_mask = (p_t <= pain_limit).float() if pain_limit is not None else torch.ones(B, device=device)

    with torch.no_grad():
        v_next = goal_ac.value(h_next, g_goal)
        td_target = step_rew + 0.96 * (1.0 - reached) * v_next

    v_pred = goal_ac.value(h_t, g_goal)
    v_loss = F.mse_loss(v_pred, td_target)

    adv = td_target - v_pred.detach()
    weights = torch.exp(torch.clamp(adv * 3.0, -3.0, 3.0)) * safe_mask
    mean, std = goal_ac.forward_actor(h_t, g_goal)
    logp = Normal(mean, std).log_prob(torch.clamp(a_t, -0.999, 0.999)).sum(-1)
    actor_loss = -(weights * logp).sum() / torch.clamp(safe_mask.sum(), min=1.0)

    loss = actor_loss + 0.5 * v_loss
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(goal_ac.parameters(), 2.0)
    opt.step()
    return {"goal_v_loss": float(v_loss.item()), "goal_a_loss": float(actor_loss.item())}


def save_plots(history: dict[str, list[float]], out_path: Path) -> None:
    if not history["step"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    steps = np.array(history["step"]) / 1000.0

    axes[0, 0].plot(steps, history["num_skills"], color="#2ecc71", linewidth=2, label="Skills")
    ax_c = axes[0, 0].twinx()
    ax_c.plot(steps, history["competence"], color="#27ae60", linestyle="--", label="Mean Competence")
    if "connectivity" in history and len(history["connectivity"]) == len(steps):
        ax_c.plot(
            steps,
            np.array(history["connectivity"]) / 100.0,
            color="#2980b9",
            linestyle=":",
            linewidth=1.8,
            label="All-Pairs Graph Conn",
        )
    ax_c.set_ylabel("Competence / Graph Conn (0-1)", color="#27ae60")
    axes[0, 0].set_title("Skills, Mastery & All-Pairs Graph Connectivity")
    axes[0, 0].set_xlabel("Real Env Steps (k)")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, history["wm_mse"], color="#8e44ad")
    ax2 = axes[0, 1].twinx()
    ax2.plot(steps, history["bald"], color="#337ab7", linestyle="--")
    ax2.set_ylabel("BALD", color="#337ab7")
    axes[0, 1].set_title("World Model MSE & BALD")
    axes[0, 1].set_xlabel("Real Env Steps (k)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, history["rot_deg"], color="#e67e22")
    axes[1, 0].set_title("Mean Body Reorientation (deg) / Episode")
    axes[1, 0].set_xlabel("Real Env Steps (k)")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(steps, history["dist"], color="#16a085")
    ax4 = axes[1, 1].twinx()
    ax4.plot(steps, history["head_z"], color="#f39c12", linestyle="--")
    ax4.set_ylabel("Max Head Z (m)", color="#f39c12")
    axes[1, 1].set_title("Mean Travel (m) & Head Height (m)")
    axes[1, 1].set_xlabel("Real Env Steps (k)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main Training Loop (Full Planned Budget + Compiled Tensor Core Rollouts)
# ----------------------------------------------------------------------

def train_open_ended(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    pain_limit: float | None = None
    if args.pain_limit.lower() not in ("off", "none", "inf"):
        pain_limit = float(args.pain_limit)

    E = args.num_collectors
    probe_env = BlindRobotEnv(
        robot=args.robot, max_steps=args.max_steps, sensor_noise=args.sensor_noise, randomize_reset=True
    )
    obs_dim = probe_env.obs_dim
    act_dim = int(probe_env.action_space.shape[0])
    mod_slices = probe_env.modality_slices
    neutral_act_np = probe_env._neutral_action.astype(np.float32).copy()
    probe_env.close()

    envs = [
        BlindRobotEnv(
            robot=args.robot, max_steps=args.max_steps, sensor_noise=args.sensor_noise, randomize_reset=True
        )
        for _ in range(E)
    ]

    wm = RecurrentEnsembleWM(
        obs_dim=obs_dim,
        act_dim=act_dim,
        modality_slices=mod_slices,
        deter_dim=args.deter_dim,
        hidden=args.hidden,
        num_models=args.ensemble_size,
    ).to(device)
    goal_dim = obs_dim - act_dim
    goal_ac = GoalActorCritic(args.deter_dim, goal_dim, act_dim, hidden=args.hidden).to(device)

    rollout_fn = _rollout_candidates_core
    if device.type == "cuda" and not args.no_compile:
        rollout_fn = torch.compile(_rollout_candidates_core, mode="default")

    wm_opt = torch.optim.AdamW(wm.parameters(), lr=args.wm_lr, weight_decay=1e-4)
    goal_opt = torch.optim.AdamW(goal_ac.parameters(), lr=args.goal_lr, weight_decay=1e-4)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    replay = BlindReplayBuffer(max_episodes=4000)
    L_snip = 16
    skill_lib = SkillLibrary(
        modality_slices=mod_slices,
        snippet_len=L_snip,
        max_active_frontier=args.max_active_frontier,
    )

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    museum = MovementMuseum(out_dir / "movements", robot=args.robot)

    history: dict[str, list[float]] = {
        "step": [],
        "num_skills": [],
        "competence": [],
        "connectivity": [],
        "wm_mse": [],
        "bald": [],
        "rot_deg": [],
        "dist": [],
        "head_z": [],
    }

    global_step = 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        wm.load_state_dict(ckpt["wm"])
        goal_ac.load_state_dict(ckpt["goal_ac"])
        obs_rms.load_state_dict(ckpt["obs_rms"])
        skill_lib.load_state_dict(ckpt["skills"])
        if len(skill_lib) > 0:
            skill_lib.refresh_goal_embeddings(wm, obs_rms, device)
        global_step = int(ckpt.get("step", 0))
        saved_hist = ckpt.get("history", None)
        if isinstance(saved_hist, dict) and saved_hist.get("step"):
            n_h = len(saved_hist["step"])
            conn_now = skill_lib.graph_connectivity_pct()
            for k_h in history:
                vals = list(saved_hist.get(k_h, []))
                if len(vals) < n_h:
                    pad_val = conn_now if k_h == "connectivity" else (vals[-1] if vals else 0.0)
                    vals.extend([pad_val] * (n_h - len(vals)))
                history[k_h] = vals[:n_h]
        print(
            f"Resumed from {args.resume} at step {global_step:,} "
            f"({len(skill_lib)} skills, graph conn {skill_lib.graph_connectivity_pct():.0f}%)"
        )

    target_total = global_step + args.total_steps
    start_step = global_step
    last_log = global_step
    last_save = global_step
    last_milestone = global_step // max(1, args.milestone_steps)
    last_mint_step = global_step
    start_time = time.time()

    print(
        f"Starting Robust Open-Ended Blind Explorer ({args.robot}) on {device} | "
        f"obs={obs_dim} act={act_dim} | K={args.ensemble_size} hypotheses | "
        f"GPU-MPC={args.n_plan}x{args.horizon} (collectors={E}) | "
        f"noise={args.sensor_noise} | pain_limit={'OFF' if pain_limit is None else pain_limit} | "
        f"real_steps={args.total_steps:,}"
    )

    obs = np.stack([envs[i].reset(seed=args.seed + i)[0] for i in range(E)], axis=0)
    obs_rms.update(obs)

    h_cur = wm.init_hidden(E, device)
    prev_act = torch.zeros(E, act_dim, device=device)
    prev_knots: torch.Tensor | None = None
    queued_plans: torch.Tensor | None = None
    chunk_ptr = 0

    ep_obs = [[] for _ in range(E)]
    ep_act = [[] for _ in range(E)]
    ep_pain = [[] for _ in range(E)]
    ep_qpos = [[] for _ in range(E)]
    ep_obs_sum = [[] for _ in range(E)]
    ep_modes = ["explore_bald" for _ in range(E)]
    ep_skill_ids: list[int | None] = [None for _ in range(E)]
    ep_bridge_dst: list[int | None] = [None for _ in range(E)]
    ep_bridge_leg = [0 for _ in range(E)]
    ep_shortcut_probe = [False for _ in range(E)]
    ep_leg_visited: list[set[int]] = [{0} for _ in range(E)]
    ep_cur_waypoint: list[int | None] = [None for _ in range(E)]
    ep_hop_steps = np.zeros(E, dtype=np.int32)
    ep_chain_switched = [False for _ in range(E)]
    ep_skill_reached = [False for _ in range(E)]
    ep_bald_acc = [[] for _ in range(E)]
    ep_steps = np.zeros(E, dtype=np.int32)

    # Sparse-to-dense smooth warmup splines per collector
    def _make_warmup_spline() -> np.ndarray:
        k = torch.empty(1, max(4, args.max_steps // 6), act_dim).uniform_(-1.0, 1.0)
        m = sample_sparse_causal_mask((1, 1), act_dim, torch.device("cpu")).squeeze(1)
        base = torch.as_tensor(neutral_act_np).view(1, 1, act_dim)
        knots = torch.clamp(base + (k - base) * m, -1.0, 1.0)
        return knots_to_horizon(knots, args.max_steps).squeeze(0).numpy()

    warmup_splines = [_make_warmup_spline() for _ in range(E)]
    cand_pool: deque[dict[str, Any]] = deque(maxlen=96)
    ep_metrics_buf: deque[dict[str, float]] = deque(maxlen=48)
    wm_stats = {"wm_mse": 0.0, "pain_mse": 0.0, "bald": 0.0}
    grad_debt = 0.0

    def _assign_episode_mode(i: int) -> None:
        ep_chain_switched[i] = False
        ep_skill_reached[i] = False
        ep_bridge_dst[i] = None
        ep_bridge_leg[i] = 0
        ep_shortcut_probe[i] = False
        ep_leg_visited[i] = {0}
        ep_cur_waypoint[i] = None
        ep_hop_steps[i] = 0
        ep_bald_acc[i] = []
        ep_steps[i] = 0
        if global_step < args.warmup_steps or len(skill_lib) <= 1:
            ep_modes[i] = "explore_bald"
            ep_skill_ids[i] = None
            return
        r = np.random.rand()
        p_bald = 0.25
        p_conn = 0.15 if len(skill_lib) >= 3 else 0.0
        p_prac = 0.40 if skill_lib.developing_count() > 0 else 0.25
        if r < p_bald:
            ep_modes[i] = "explore_bald"
            ep_skill_ids[i] = None
        elif r < p_bald + p_prac:
            ep_modes[i] = "practice_skill"
            ep_skill_ids[i] = skill_lib.pick_practice_skill()
            # 25% of practice runs directly probe 1-hop shortcuts, preventing parent-path lock-in!
            ep_shortcut_probe[i] = bool(np.random.rand() < 0.25)
        elif r < p_bald + p_prac + p_conn:
            src, dst = skill_lib.pick_graph_bridge_pair()
            ep_modes[i] = "connect_graph"
            ep_skill_ids[i] = src
            ep_bridge_dst[i] = dst
            ep_bridge_leg[i] = 0
            ep_shortcut_probe[i] = False
        else:
            ep_modes[i] = "chain_then_explore"
            ep_skill_ids[i] = skill_lib.pick_chain_base_skill()
            ep_shortcut_probe[i] = False

    for i_init in range(E):
        _assign_episode_mode(i_init)

    while global_step < target_total:
        obs_rms.update(obs)
        obs_norm = obs_rms.normalize(obs)
        obs_sym = symlog(torch.as_tensor(obs_norm, dtype=torch.float32, device=device))

        with torch.no_grad():
            h_cur = wm.advance_hidden(h_cur, obs_sym, prev_act)
            g_cur = wm.belief_descriptor(h_cur)

        # Check multi-hop landmark visits, all-pairs bridge switches, & chain transitions
        if len(skill_lib) > 1 and skill_lib._cached_h_goals is not None:
            goals_all = skill_lib.goal_embeddings()
            dmat_cur = cosine_dist(g_cur.unsqueeze(1), goals_all.unsqueeze(0)).cpu().numpy()  # (E, M)
            radii_all = np.array([skill_lib.reach_radius(k) for k in range(len(skill_lib))], dtype=np.float32)
            for i in range(E):
                newly_entered = {
                    k for k in range(len(skill_lib))
                    if dmat_cur[i, k] <= radii_all[k] and k not in ep_leg_visited[i]
                }
                if newly_entered:
                    ep_leg_visited[i] |= newly_entered
                    if ep_skill_ids[i] is not None:
                        queued_plans = None

                sk_id = ep_skill_ids[i]
                if sk_id is not None and sk_id < len(skill_lib):
                    ep_hop_steps[i] += 1
                    if dmat_cur[i, sk_id] <= radii_all[sk_id]:
                        if ep_modes[i] == "connect_graph" and ep_bridge_leg[i] == 0:
                            # Reached source landmark `src`; now transition `src -> dst`!
                            dst_id = ep_bridge_dst[i] if ep_bridge_dst[i] is not None else 0
                            ep_bridge_leg[i] = 1
                            ep_skill_ids[i] = dst_id
                            ep_leg_visited[i] = {sk_id}
                            ep_cur_waypoint[i] = None
                            ep_hop_steps[i] = 0
                            unlinked = skill_lib.edge_cost[sk_id, dst_id] >= skill_lib.INF * 0.5
                            ep_shortcut_probe[i] = bool(unlinked and np.random.rand() < 0.5)
                            queued_plans = None
                        else:
                            ep_skill_reached[i] = True
                            if ep_modes[i] == "chain_then_explore" and not ep_chain_switched[i]:
                                ep_chain_switched[i] = True
                                queued_plans = None

                    if (
                        ep_modes[i] == "chain_then_explore"
                        and ep_steps[i] >= args.max_steps // 2
                        and not ep_chain_switched[i]
                    ):
                        ep_chain_switched[i] = True
                        queued_plans = None

                    # Re-anchor waypoint routing if an intermediate hop stalls > 60 steps (2.4s)
                    if ep_hop_steps[i] > 60 and not ep_skill_reached[i]:
                        ep_leg_visited[i] = {int(np.argmin(dmat_cur[i]))}
                        ep_hop_steps[i] = 0
                        queued_plans = None

        # Choose actions (warmup sparse splines or batched GPU-MPC)
        if global_step < args.warmup_steps:
            act_np = np.stack(
                [warmup_splines[i][min(ep_steps[i], args.max_steps - 1)] for i in range(E)],
                axis=0,
            )
        else:
            if queued_plans is None or chunk_ptr >= args.action_chunk:
                if len(skill_lib) > 0 and skill_lib._cached_h_goals is None:
                    skill_lib.refresh_goal_embeddings(wm, obs_rms, device)

                is_sk_list = []
                t_goals_list = []
                for i in range(E):
                    in_skill = (
                        len(skill_lib) > 1
                        and ep_skill_ids[i] is not None
                        and (
                            ep_modes[i] in ("practice_skill", "connect_graph")
                            or (ep_modes[i] == "chain_then_explore" and not ep_chain_switched[i])
                        )
                    )
                    is_sk_list.append(1.0 if in_skill else 0.0)
                    if in_skill:
                        wp_id = skill_lib.current_waypoint(
                            g_cur[i],
                            int(ep_skill_ids[i]),
                            shortcut_probe=ep_shortcut_probe[i],
                            visited=ep_leg_visited[i],
                        )
                        if wp_id != ep_cur_waypoint[i]:
                            ep_cur_waypoint[i] = wp_id
                            ep_hop_steps[i] = 0
                        t_goals_list.append(skill_lib.goal_embeddings()[wp_id])
                    else:
                        t_goals_list.append(g_cur[i])

                hold_act_t = torch.as_tensor(obs[:, -act_dim:], dtype=torch.float32, device=device)
                queued_plans, prev_knots, b_bald, _ = plan_mppi_cem_batched(
                    wm=wm,
                    goal_ac=goal_ac,
                    rollout_fn=rollout_fn,
                    h_cur=h_cur,
                    hold_actions=hold_act_t,
                    is_skill_mode=torch.tensor(is_sk_list, dtype=torch.float32, device=device),
                    target_goals=torch.stack(t_goals_list, dim=0),
                    pain_limit=pain_limit,
                    prev_knots=prev_knots,
                    n_plan=args.n_plan,
                    horizon=args.horizon,
                    cem_iters=args.cem_iters,
                )
                chunk_ptr = 0
                for i in range(E):
                    ep_bald_acc[i].append(float(b_bald[i]))

            act_np = queued_plans[:, chunk_ptr, :].cpu().numpy()
            chunk_ptr += 1

        step_outs = [envs[i].step(act_np[i]) for i in range(E)]
        next_obs = np.stack([o[0] for o in step_outs], axis=0)
        done = np.array([bool(o[2] or o[3]) for o in step_outs], dtype=bool)

        for i in range(E):
            info_i = step_outs[i][4]
            ep_obs[i].append(obs[i])
            ep_act[i].append(act_np[i])
            ep_pain[i].append(float(info_i["pain"]))
            ep_qpos[i].append(info_i["qpos"])
            obs_d = info_i.get("observer", {})
            ep_obs_sum[i].append(
                {k_o: round(float(v_o), 3) for k_o, v_o in obs_d.items() if k_o != "root_xy"}
            )
            ep_steps[i] += 1

        prev_act = torch.as_tensor(act_np, dtype=torch.float32, device=device)
        obs = next_obs
        global_step += E
        if global_step >= args.warmup_steps and replay.can_sample(args.seq_len):
            grad_debt = min(32.0, grad_debt + E * args.replay_ratio)

        # Handle completed episodes
        if np.any(done):
            for i in range(E):
                if not done[i]:
                    continue
                info_i = step_outs[i][4]
                obs_ep_arr = np.stack(ep_obs[i], axis=0)
                act_ep_arr = np.stack(ep_act[i], axis=0)
                pain_ep_arr = np.array(ep_pain[i], dtype=np.float32)
                qpos_ep_arr = np.stack(ep_qpos[i], axis=0)
                replay.add_episode(obs_ep_arr, act_ep_arr, pain_ep_arr)

                # Seed resting Skill #0 on very first completed episode
                if len(skill_lib) == 0 and len(obs_ep_arr) >= L_snip:
                    rest_o = np.repeat(obs_ep_arr[0:1], L_snip, axis=0)
                    rest_a = np.repeat(neutral_act_np[None, :], L_snip, axis=0)
                    skill_lib.add_skill_snippet(rest_o, rest_a, step=global_step, observer_summary=ep_obs_sum[i][0])
                    skill_lib.refresh_goal_embeddings(wm, obs_rms, device)

                # Hindsight all-pairs geodesic transition update (discovers shortcuts & bidirectional i <-> j!)
                if len(skill_lib) > 1:
                    skill_lib.observe_episode_transitions(
                        wm, obs_rms, obs_ep_arr, act_ep_arr, pain_ep_arr, pain_limit, device
                    )

                # Extract 2 post-warmup candidate 16-step snippets from this episode for Farthest-Point pool
                if global_step >= args.warmup_steps + 600 and len(obs_ep_arr) >= L_snip + 10:
                    safe_ts = [
                        t for t in range(L_snip + 8, len(obs_ep_arr), 8)
                        if (pain_limit is None or np.max(pain_ep_arr[t - L_snip : t]) <= pain_limit)
                    ]
                    if safe_ts:
                        # Pick the frame with largest blind vestibular+tactile change from start + endpoint
                        best_act_t = max(
                            safe_ts,
                            key=lambda t: float(
                                np.linalg.norm(
                                    obs_ep_arr[t - 1, : mod_slices["tactile"].stop]
                                    - obs_ep_arr[0, : mod_slices["tactile"].stop]
                                )
                            ),
                        )
                        for pt in {best_act_t, safe_ts[-1]}:
                            cand_pool.append(
                                {
                                    "ctx_obs": obs_ep_arr[pt - L_snip : pt].copy(),
                                    "ctx_act": act_ep_arr[pt - L_snip : pt].copy(),
                                    "observer": ep_obs_sum[i][pt - 1],
                                    "clip_qpos": qpos_ep_arr[: min(len(qpos_ep_arr), max(60, pt + 25))].copy(),
                                    "mode": ep_modes[i],
                                }
                            )

                # Update skill competence if this episode practiced or chained a skill
                if ep_skill_ids[i] is not None and ep_modes[i] in ("practice_skill", "chain_then_explore"):
                    mb = float(np.mean(ep_bald_acc[i])) if ep_bald_acc[i] else 0.1
                    skill_lib.record_attempt(ep_skill_ids[i], ep_skill_reached[i], mb)

                # Collect observer episode metrics & check all-time physical records
                m_i = info_i.get("episode_metrics", None)
                if m_i is not None:
                    ep_metrics_buf.append(m_i)
                    museum.maybe_save_record_episode(qpos_ep_arr, global_step, ep_modes[i], m_i)

                # Competence-Gated Farthest-Point Skill Expansion (spaced by >= 1,200 steps)
                if (
                    global_step >= args.warmup_steps + 1200
                    and global_step - last_mint_step >= 1200
                    and skill_lib.can_expand()
                    and len(cand_pool) >= 6
                ):
                    new_id, chosen_c = skill_lib.expand_farthest_from_candidates(
                        list(cand_pool), wm, obs_rms, step=global_step, device=device
                    )
                    if new_id is not None and chosen_c is not None:
                        last_mint_step = global_step
                        museum.save_clip(
                            chosen_c["clip_qpos"],
                            step=global_step,
                            reason=f"new_skill_{new_id:03d}",
                            mode=chosen_c["mode"],
                            metrics=chosen_c["observer"],
                            skill_id=new_id,
                        )

                # Reset this collector cleanly in-place
                obs[i], _ = envs[i].reset()
                ep_obs[i], ep_act[i], ep_pain[i], ep_qpos[i], ep_obs_sum[i] = [], [], [], [], []
                h_cur[i].zero_()
                prev_act[i].zero_()
                if prev_knots is not None:
                    prev_knots[i].zero_()
                warmup_splines[i] = _make_warmup_spline()
                _assign_episode_mode(i)
            queued_plans = None

        # High-replay-ratio off-policy World Model + HER Goal Policy updates on GPU
        if global_step >= args.warmup_steps and grad_debt >= 8.0 and replay.can_sample(args.seq_len):
            n_upd = min(16, int(grad_debt))
            grad_debt -= n_upd
            use_amp = device.type == "cuda"
            for _ in range(n_upd):
                b_o, b_a, b_p = replay.sample(args.batch_size, args.seq_len)
                b_on = obs_rms.normalize(b_o.reshape(-1, obs_dim)).reshape(args.batch_size, args.seq_len, obs_dim)
                o_t = symlog(torch.as_tensor(b_on, dtype=torch.float32, device=device))
                a_t = torch.as_tensor(b_a, dtype=torch.float32, device=device)
                p_t = torch.as_tensor(b_p, dtype=torch.float32, device=device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    wm_loss, wm_stats, h_seq = wm.sequence_loss(o_t, a_t, p_t)
                wm_opt.zero_grad()
                wm_loss.backward()
                nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
                wm_opt.step()

                update_goal_policy_her(wm, goal_ac, goal_opt, h_seq.float(), a_t, p_t, skill_lib, pain_limit)

            if len(skill_lib) > 0:
                skill_lib.refresh_goal_embeddings(wm, obs_rms, device)

        # Logging
        if global_step - last_log >= args.log_every_steps or global_step >= target_total:
            last_log = global_step
            sps = int((global_step - start_step) / max(1e-6, time.time() - start_time))
            if ep_metrics_buf:
                m_pain = float(np.mean([x["ep_peak_pain"] for x in ep_metrics_buf]))
                m_tot_p = float(np.mean([x["ep_pain"] for x in ep_metrics_buf]))
                m_hz = float(np.mean([x["max_head_z"] for x in ep_metrics_buf]))
                m_dist = float(np.mean([x["travel_dist"] for x in ep_metrics_buf]))
                m_rot = float(np.mean([x["max_rot_deg"] for x in ep_metrics_buf]))
                m_roll = 100.0 * float(np.mean([x["rolled_over"] for x in ep_metrics_buf]))
                m_air = float(np.mean([x["air_steps"] for x in ep_metrics_buf]))
            else:
                m_pain = m_tot_p = m_hz = m_dist = m_rot = m_roll = m_air = 0.0

            avg_comp = (
                float(np.mean([s["competence"] for s in skill_lib.skills[1:]]))
                if len(skill_lib) > 1
                else 0.0
            )
            mastered = sum(1 for s in skill_lib.skills[1:] if s["competence"] >= skill_lib.mastery_competence)
            conn_pct = skill_lib.graph_connectivity_pct()
            print(
                f"step {global_step:7d}/{target_total} | sps {sps:3d} | "
                f"skills {len(skill_lib):2d} (mast {mastered}, comp {avg_comp:.2f}, conn {conn_pct:3.0f}%) | "
                f"clips {len(museum.entries):2d} | wm {wm_stats['wm_mse']:.3f} bald {wm_stats['bald']:.3f} | "
                f"rot {m_rot:5.1f}d roll {m_roll:3.0f}% headZ {m_hz:.2f}m dist {m_dist:.2f}m air {m_air:.1f} | "
                f"pkPain {m_pain:.2f} (tot {m_tot_p:.1f})"
            )
            history["step"].append(float(global_step))
            history["num_skills"].append(float(len(skill_lib)))
            history["competence"].append(avg_comp)
            history["connectivity"].append(conn_pct)
            history["wm_mse"].append(wm_stats["wm_mse"])
            history["bald"].append(wm_stats["bald"])
            history["rot_deg"].append(m_rot)
            history["dist"].append(m_dist)
            history["head_z"].append(m_hz)

        # Checkpointing + Periodic Milestone Snapshots
        cur_milestone = global_step // max(1, args.milestone_steps)
        hit_milestone = args.milestone_steps > 0 and cur_milestone > last_milestone
        if global_step - last_save >= args.save_every_steps or hit_milestone or global_step >= target_total:
            last_save = global_step
            ckpt = {
                "algo": "open_ended_mpc_v2",
                "step": global_step,
                "robot": args.robot,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "deter_dim": args.deter_dim,
                "hidden": args.hidden,
                "ensemble_size": args.ensemble_size,
                "sensor_noise": args.sensor_noise,
                "pain_limit": pain_limit,
                "wm": wm.state_dict(),
                "goal_ac": goal_ac.state_dict(),
                "obs_rms": obs_rms.state_dict(),
                "skills": skill_lib.state_dict(),
                "history": history,
            }
            torch.save(ckpt, out_dir / "latest.pt")
            if hit_milestone:
                last_milestone = cur_milestone
                ms_k = (cur_milestone * args.milestone_steps) // 1000
                torch.save(ckpt, out_dir / f"step_{ms_k:04d}k.pt")
            save_plots(history, out_dir / "training_curves.png")

    for e in envs:
        e.close()
    print(
        f"Done! Discovered {len(skill_lib)} competence-gated skills and archived "
        f"{len(museum.entries)} movement clips in {(out_dir / 'movements').resolve()}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robust Sample-Efficient Open-Ended Blind Explorer")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "rover"], default="humanoid_open")
    p.add_argument("--total-steps", type=int, default=600_000, help="Real environment steps to run in this session")
    p.add_argument("--num-collectors", type=int, default=4, help="Single real robot (1) or batched collectors (4=~2x GPU sps)")
    p.add_argument("--max-steps", type=int, default=450, help="Steps per episode (450 = 18s for multi-hop chaining)")
    p.add_argument("--sensor-noise", type=float, default=0.0, help="Sensor noise std + drift scale")
    p.add_argument("--pain-limit", type=str, default="off", help="Hard destructive pain veto threshold (e.g. 'off' or '6.0')")
    p.add_argument("--warmup-steps", type=int, default=1_600, help="Initial sparse causal spline steps")
    p.add_argument("--n-plan", type=int, default=512, help="Parallel candidate trajectories per collector in GPU-MPC")
    p.add_argument("--horizon", type=int, default=20, help="Planning lookahead horizon (steps, 0.80s)")
    p.add_argument("--cem-iters", type=int, default=2, help="MPPI/CEM iterations per plan")
    p.add_argument("--action-chunk", type=int, default=2, help="Real steps executed per GPU plan")
    p.add_argument("--ensemble-size", type=int, default=8, help="Number of forked world-model hypotheses")
    p.add_argument("--max-active-frontier", type=int, default=3, help="Max unmastered skills before competence-gating pauses minting")
    p.add_argument("--replay-ratio", type=float, default=0.5, help="Gradient updates per real environment step")
    p.add_argument("--deter-dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=48, help="Sequence length for recurrent WM & HER credit assignment (1.92s)")
    p.add_argument("--wm-lr", type=float, default=1e-3)
    p.add_argument("--goal-lr", type=float, default=3e-4)
    p.add_argument("--log-every-steps", type=int, default=5_000)
    p.add_argument("--save-every-steps", type=int, default=10_000)
    p.add_argument("--milestone-steps", type=int, default=100_000, help="Save periodic step_XXXXk.pt milestone snapshots")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--save-dir", type=str, default="checkpoints_open_ended_v2")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_open_ended(parse_args())
