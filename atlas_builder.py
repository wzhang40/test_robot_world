"""Program 1: Universal GPU Directed Funnel-HNSW Capabilities Atlas Builder (`atlas_builder.py`).

Given ANY `(body, world)` wrapped by `UniversalMjWarpEnv` and realistic motor/sensor noise,
discovers as fast as possible on a single laptop GPU what the body can physically reach, actively
stabilize (feedback-stabilized tipping points & limit cycles), and dynamically visit-and-recover-from
(acrobatic excursions), organizing the capabilities into an executable Directed Funnel-HNSW map.

Fairness & Generality Invariants:
  - Zero external task rewards, zero privileged `(x, y, z)` coordinates, and zero sensor modality labels.
  - Simulator snapshot branching is used ONLY during GPU search & verification; every stored node
    stabilizer and edge controller operates closed-loop on noisy egocentric sensors `o_t` alone.
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from immortal_shout import ChannelSlotEncoder, ClosedLoopGoalActor, QuasimetricCritic, observer_regime_key
from open_ended_mpc import knots_to_horizon, sample_sparse_causal_mask, symlog
from train import RunningMeanStd
from universal_gpu_env import UniversalMjWarpEnv


# ----------------------------------------------------------------------
# Wire-Label-Free Egocentric Belief, Quasimetric, & Closed-Loop Policies
# ----------------------------------------------------------------------

class ResidualFunnelStabilizer(nn.Module):
    """Closed-loop feedback residual `delta_a in [-0.45, 0.45]^A` around a node/spline base command."""

    def __init__(self, d_model: int, act_dim: int, max_delta: float = 0.45) -> None:
        super().__init__()
        self.max_delta = max_delta
        self.net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, act_dim),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.04)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_cur: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
        return self.max_delta * torch.tanh(self.net(torch.cat([z_cur, z_target - z_cur], dim=-1)))


class AtlasBrain(nn.Module):
    """Egocentric belief encoder + 1-step dynamics grounder + Quasimetric + Closed-Loop Controllers."""

    def __init__(self, obs_dim: int, act_dim: int, d_model: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.d_model = d_model
        self._k_top = max(2, obs_dim // 4)

        self.slot_encoder = ChannelSlotEncoder(obs_dim + act_dim, d_chan=64, num_slots=16, d_out=d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.dyn_head = nn.Sequential(
            nn.Linear(d_model + act_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model + obs_dim),
        )
        self.obs_decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, obs_dim),
        )
        self.q_critic = QuasimetricCritic(d_model=d_model)
        self.transit_actor = ClosedLoopGoalActor(d_model=d_model, act_dim=act_dim, hidden=d_model)
        self.stabilizer = ResidualFunnelStabilizer(d_model=d_model, act_dim=act_dim, max_delta=0.45)
        self.register_buffer("exaff_weights", torch.ones(obs_dim, dtype=torch.float32))

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_model), dtype=torch.float32, device=device)

    def step_belief(
        self, h_prev: torch.Tensor, obs_sym: torch.Tensor, prev_act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.slot_encoder(torch.cat([obs_sym, prev_act], dim=-1))
        h_next = torch._VF.gru_cell(
            u,
            h_prev.to(u.dtype),
            self.gru.weight_ih_l0,
            self.gru.weight_hh_l0,
            self.gru.bias_ih_l0,
            self.gru.bias_hh_l0,
        )
        return h_next, F.layer_norm(h_next, (self.d_model,))

    def encode_sequence(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Encode `(B, T, D_o)` and `act_seq (B, T, A)` (where `act_seq[:, t]` is `a_{t-1}`) -> `z (B, T, D)`."""
        u = self.slot_encoder(torch.cat([obs_seq, act_seq], dim=-1))
        h_all, _ = self.gru(u)
        return F.layer_norm(h_all, (self.d_model,))

    @torch.no_grad()
    def update_exafference_weights(
        self,
        obs_sym_flat: torch.Tensor,
        act_cur_flat: torch.Tensor,
        act_prev_flat: torch.Tensor,
        act_mean_flat: torch.Tensor | None = None,
    ) -> None:
        """100% wire-permutation-invariant Von Holst efference subtraction: downweight trivial motor-echo channels."""
        M = obs_sym_flat.shape[0]
        if M < 128:
            return
        ones = torch.ones((M, 1), dtype=torch.float32, device=obs_sym_flat.device)
        feats = [ones, act_cur_flat, act_prev_flat, act_cur_flat - act_prev_flat]
        if act_mean_flat is not None:
            feats.append(act_mean_flat)
        X = torch.cat(feats, dim=-1)
        valid = torch.isfinite(obs_sym_flat).all(dim=-1) & torch.isfinite(X).all(dim=-1)
        if int(valid.sum().item()) < 128:
            return
        X = X[valid]
        obs_sym_flat = obs_sym_flat[valid]
        F_dim = X.shape[1]
        reg = 10.0 * torch.eye(F_dim, dtype=torch.float32, device=X.device)
        reg[0, 0] = 1e-3
        try:
            W = torch.linalg.solve(X.T @ X + reg, X.T @ obs_sym_flat)
        except RuntimeError:
            W = torch.linalg.lstsq(X, obs_sym_flat).solution
        pred = X @ W
        var_res = (obs_sym_flat - pred).var(dim=0)
        var_tot = obs_sym_flat.var(dim=0)
        r2_eff = torch.where(
            var_tot > 1e-3,
            torch.clamp(1.0 - var_res / (var_tot + 1e-4), 0.0, 0.975),
            torch.full_like(var_tot, 0.88),
        )
        raw_w = torch.pow(1.0 - r2_eff, 1.75) + 0.025
        new_w = raw_w / torch.clamp(raw_w.mean(), min=1e-4)
        self.exaff_weights.mul_(0.60).add_(0.40 * new_w)

    def ego_obs_distance_paired(self, o_a: torch.Tensor, o_b: torch.Tensor) -> torch.Tensor:
        """Paired row-wise exafference-weighted `mean + top-k` egocentric sensor distance `(B,)`."""
        diff = (o_a.float() - o_b.float()).abs() * self.exaff_weights.unsqueeze(0)
        top_d = torch.topk(diff, k=self._k_top, dim=-1).values.mean(dim=-1)
        return (0.50 * diff.mean(dim=-1) + 0.50 * top_d) * 5.2

    def ego_obs_distance_matrix(self, o_rows: torch.Tensor, o_cols: torch.Tensor) -> torch.Tensor:
        """Wire-permutation-invariant exafference-weighted `mean + top-k` egocentric sensor distance `(R, C)`."""
        R = o_rows.shape[0]
        C = o_cols.shape[0]
        out = torch.empty((R, C), dtype=torch.float32, device=o_rows.device)
        w = self.exaff_weights.view(1, 1, -1)
        chunk = max(1, min(C, 4096 // max(1, R // 64 + 1)))
        for c0 in range(0, C, chunk):
            c1 = min(C, c0 + chunk)
            diff = (o_rows.float().unsqueeze(1) - o_cols[c0:c1].float().unsqueeze(0)).abs() * w  # (R, c, D_o)
            top_d = torch.topk(diff, k=self._k_top, dim=-1).values.mean(dim=-1)
            out[:, c0:c1] = (0.50 * diff.mean(dim=-1) + 0.50 * top_d) * 5.2
        return out

    def hybrid_sym_distance_matrix(
        self,
        z_rows: torch.Tensor,
        o_rows: torch.Tensor,
        z_cols: torch.Tensor,
        o_cols: torch.Tensor,
        alpha_q: float,
    ) -> torch.Tensor:
        """Symmetrized hybrid control distance `max(d(A->B), d(B->A))` `(R, C)`."""
        d_ego = self.ego_obs_distance_matrix(o_rows, o_cols)
        if alpha_q <= 1e-4:
            return d_ego
        d_ab = torch.clamp(self.q_critic.pairwise_matrix(z_rows.float(), z_cols.float()), max=35.0)
        d_ba = torch.clamp(self.q_critic.pairwise_matrix(z_cols.float(), z_rows.float()).T, max=35.0)
        d_q_sym = torch.maximum(d_ab, d_ba)
        return (1.0 - alpha_q) * d_ego + alpha_q * d_q_sym

    def channel_mse(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        err = (pred - target).pow(2)
        top_e = torch.topk(err, k=self._k_top, dim=-1).values.mean(dim=-1)
        return 0.65 * err.mean(dim=-1) + 0.35 * top_e


# ----------------------------------------------------------------------
# Directed Funnel-HNSW Graph Container & Pyramid Indexer
# ----------------------------------------------------------------------

class DirectedFunnelHNSW:
    """Stores verified funnel basins, dynamic excursion landmarks, noisy edges, & HNSW highway layers."""

    def __init__(self, d_model: int, obs_dim: int, act_dim: int, r_cap: float = 2.3) -> None:
        self.d_model = d_model
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.r_cap = float(r_cap)
        self.nodes: list[dict[str, Any]] = []
        # Key: (src_id, dst_id, via_dyn_id) -> edge dict
        self.edges: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.hnsw_layers: list[dict[str, Any]] = []
        self.dist_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.next_hop: np.ndarray = np.zeros((0, 0), dtype=np.int32)

    @property
    def funnel_ids(self) -> list[int]:
        return [n["id"] for n in self.nodes if n["kind"] == "funnel"]

    @property
    def dynamic_ids(self) -> list[int]:
        return [n["id"] for n in self.nodes if n["kind"] == "dynamic"]

    def add_node(
        self,
        kind: str,
        z: torch.Tensor,
        obs_sym: torch.Tensor,
        hold_act: torch.Tensor,
        obs_hist: torch.Tensor,
        act_hist: torch.Tensor,
        snap_qpos: torch.Tensor,
        snap_qvel: torch.Tensor,
        snap_act: torch.Tensor,
        p_stay: float,
        observer: dict[str, float],
        discovered_wave: int,
    ) -> int:
        nid = len(self.nodes)
        self.nodes.append(
            {
                "id": nid,
                "kind": kind,  # "funnel" or "dynamic"
                "z": z.detach().float().cpu(),
                "obs_sym": obs_sym.detach().float().cpu(),
                "hold_act": hold_act.detach().float().cpu(),
                "obs_hist": obs_hist.detach().float().cpu(),  # (L_h, obs_dim) raw unnormalized obs
                "act_hist": act_hist.detach().float().cpu(),  # (L_h, act_dim) prev actions
                "snap_qpos": snap_qpos.detach().float().cpu(),
                "snap_qvel": snap_qvel.detach().float().cpu(),
                "snap_act": snap_act.detach().float().cpu(),
                "p_stay": float(p_stay),
                "empowerment": 0.0,
                "sink_score": 0.0,
                "hnsw_level": 0,
                "expansions": 0,
                "discovered_wave": int(discovered_wave),
                "observer": dict(observer),
            }
        )
        return nid

    def add_or_update_edge(
        self,
        src: int,
        dst: int,
        via_dyn: int,
        knots: torch.Tensor | None,
        horizon: int,
        p_skill: float,
        p_rand: float,
        t_mean: float,
        traj_qpos: np.ndarray,
    ) -> None:
        if src == dst and via_dyn < 0:
            return
        key = (int(src), int(dst), int(via_dyn))
        t_eff = float(t_mean) / max(float(p_skill), 0.05)
        virt = float(math.log(max(p_skill, 1e-4) / (max(p_rand, 0.0) + 1e-3)))
        virt = max(0.0, virt)

        prev = self.edges.get(key)
        if prev is not None:
            # Keep the higher-reliability or faster controller
            if prev["t_eff"] < t_eff and prev["p_skill"] >= p_skill:
                return

        self.edges[key] = {
            "src": int(src),
            "dst": int(dst),
            "via_dyn": int(via_dyn),
            "knots": knots.detach().float().cpu() if knots is not None else None,
            "horizon": int(horizon),
            "p_skill": float(p_skill),
            "p_rand": float(p_rand),
            "virtuosity": virt,
            "t_mean": float(t_mean),
            "t_eff": t_eff,
            "traj_qpos": np.asarray(traj_qpos, dtype=np.float32),
        }

    @torch.no_grad()
    def refresh_latents(self, brain: AtlasBrain, obs_rms: RunningMeanStd, device: torch.device) -> None:
        """Re-encode all node sensorimotor histories so node `z` & `obs_sym` stay synced with `brain`."""
        if not self.nodes:
            return
        raw_h = np.stack([n["obs_hist"].numpy() for n in self.nodes], axis=0)  # (V, L_h, D_o)
        act_h = torch.stack([n["act_hist"] for n in self.nodes], dim=0).to(device)
        V, L_h, D_o = raw_h.shape
        norm_h = obs_rms.normalize(raw_h.reshape(-1, D_o)).reshape(V, L_h, D_o)
        o_sym_h = symlog(torch.as_tensor(norm_h, dtype=torch.float32, device=device))
        z_seq = brain.encode_sequence(o_sym_h, act_h)
        z_last = z_seq[:, -1].cpu()
        o_last = o_sym_h[:, -1].cpu()
        for i, n in enumerate(self.nodes):
            n["z"] = z_last[i]
            n["obs_sym"] = o_last[i]

    def node_tensors(self, device: torch.device, funnels_only: bool = False) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        sub = [n for n in self.nodes if (not funnels_only or n["kind"] == "funnel")]
        ids = [n["id"] for n in sub]
        zs = torch.stack([n["z"] for n in sub], dim=0).to(device)
        os = torch.stack([n["obs_sym"] for n in sub], dim=0).to(device)
        return ids, zs, os

    @torch.no_grad()
    def rebuild_empowerment_and_hnsw(
        self, brain: AtlasBrain, device: torch.device, p_min_reliable: float = 0.60
    ) -> None:
        """Compute passive sinks, Noise-Robust Macro-Empowerment E(u), All-Pairs DP, & HNSW Layers 0..L."""
        V = len(self.nodes)
        if V == 0:
            return

        # 1. All-pairs shortest expected noisy time T_eff via Floyd-Warshall over funnel nodes
        INF = 1e6
        dist = np.full((V, V), INF, dtype=np.float32)
        nxt = np.full((V, V), -1, dtype=np.int32)
        np.fill_diagonal(dist, 0.0)
        for i in range(V):
            nxt[i, i] = i

        in_rand = np.zeros(V, dtype=np.float32)
        out_reliable: dict[int, list[dict[str, Any]]] = {i: [] for i in range(V)}

        for e in self.edges.values():
            u, v = e["src"], e["dst"]
            in_rand[v] += e["p_rand"]
            if e["p_skill"] >= p_min_reliable:
                out_reliable[u].append(e)
                if u != v and e["t_eff"] < dist[u, v]:
                    dist[u, v] = e["t_eff"]
                    nxt[u, v] = v

        f_ids = self.funnel_ids
        for k in f_ids:
            dk_col = dist[:, k : k + 1]
            dk_row = dist[k : k + 1, :]
            cand = dk_col + dk_row
            better = cand < dist
            if np.any(better):
                rows, cols = np.where(better)
                dist[rows, cols] = cand[rows, cols]
                nxt[rows, cols] = nxt[rows, k]

        self.dist_matrix = dist
        self.next_hop = nxt

        # 2. Continuous hybrid directed time estimate `T_est(a -> b)` (fills unprobed reverse pairs cleanly!)
        all_z = torch.stack([n["z"] for n in self.nodes], dim=0).to(device)
        all_o = torch.stack([n["obs_sym"] for n in self.nodes], dim=0).to(device)
        d_q_all = torch.clamp(brain.q_critic.pairwise_matrix(all_z, all_z), min=0.0, max=60.0).cpu().numpy()
        d_e_all = brain.ego_obs_distance_matrix(all_o, all_o).cpu().numpy()
        learned_t = 0.65 * d_q_all + 0.55 * d_e_all
        t_est = np.where(dist < INF * 0.5, np.minimum(dist, learned_t * 1.5 + 4.0), learned_t * 1.35 + 4.0)
        np.fill_diagonal(t_est, 0.0)

        # Identify passive sinks & compute sampling-unbiased Asymmetric Causal Height: E_v[T(v -> u) - T(u -> v)]
        for i, n in enumerate(self.nodes):
            n["sink_score"] = float(in_rand[i]) + (1.0 if i == 0 else 0.0)

        f_arr = np.array(f_ids, dtype=np.int64)
        # Out-closeness advantage: positive when u reaches others faster than others can climb up to u!
        if len(f_arr) >= 2:
            t_ff = t_est[np.ix_(f_arr, f_arr)]
            # Mean time for others to climb TO u minus mean time for u to drop/reach others
            in_time = t_ff.mean(axis=0)   # (F,) mean_v T(v -> u)
            out_time = t_ff.mean(axis=1)  # (F,) mean_v T(u -> v)
            causal_height_f = in_time - out_time
            ch_shift = causal_height_f - float(causal_height_f.min())
        else:
            causal_height_f = np.zeros(len(f_arr), dtype=np.float32)
            ch_shift = np.zeros(len(f_arr), dtype=np.float32)

        ch_by_id = {int(fid): float(ch_shift[idx]) for idx, fid in enumerate(f_arr)}
        raw_ch_by_id = {int(fid): float(causal_height_f[idx]) for idx, fid in enumerate(f_arr)}

        # 3. Noise-Robust Macro-Empowerment E(u) = p_stay(u)^1.4 * (ExafferentOptionSpread + PassivePotentialDrift + VerifiedOptions)
        for i, n in enumerate(self.nodes):
            n["causal_height"] = float(n.get("mc_pot_drift", 0.0)) + 0.35 * raw_ch_by_id.get(i, 0.0)
            if n["kind"] != "funnel":
                n["empowerment"] = 0.0
                n["hnsw_level"] = 0
                continue
            edge_vals: list[float] = []
            for e in out_reliable[i]:
                tgt = e["via_dyn"] if e["via_dyn"] >= 0 else e["dst"]
                tgt_pot = float(self.nodes[tgt].get("mc_pot_drift", 0.0)) + 0.3 * ch_by_id.get(tgt, 0.0)
                val = e["p_skill"] * math.log1p(0.5 + max(0.0, tgt_pot) + 0.40 * e["virtuosity"])
                edge_vals.append(val)
            edge_vals.sort(reverse=True)
            top_edge_opt = sum(edge_vals[:6])

            reach_frac = float(np.mean(t_est[i, f_arr] <= 28.0)) if len(f_arr) > 1 else 0.0
            opt_spread = float(n.get("mc_option_spread", 0.0))
            pot_drift = float(n.get("mc_pot_drift", 0.0))
            upstream_d = min(float(d_e_all[0, i]), 20.0)
            watershed = 1.75 * opt_spread + 1.15 * pot_drift + 0.45 * upstream_d + 0.45 * top_edge_opt + 2.0 * reach_frac
            n["empowerment"] = float((n["p_stay"] ** 1.40) * watershed)
            n["hnsw_level"] = 0

        # 4. Scale-Free Geometric Empowerment-First Recursive HNSW Pyramid (Layers 0 .. L)
        self.hnsw_layers = [
            {
                "level": 0,
                "tau": round(self.r_cap, 2),
                "hubs": list(f_ids),
                "num_edges": len(self.edges),
            }
        ]
        if len(f_arr) >= 4:
            sym_ff = np.maximum(t_est[np.ix_(f_arr, f_arr)], t_est[np.ix_(f_arr, f_arr)].T).copy()
            valid_vals = sym_ff[sym_ff < 5e5]
            np.fill_diagonal(sym_ff, 1e6)
            d_min = max(self.r_cap, float(np.percentile(sym_ff.min(axis=1), 22)))
            d_max = max(d_min * 2.1, (float(np.percentile(valid_vals, 96)) if len(valid_vals) > 0 else d_min * 3.0) * 0.86)
        else:
            d_min = self.r_cap
            d_max = self.r_cap * 3.0

        ranked_funnels = sorted(f_ids, key=lambda idx: self.nodes[idx]["empowerment"], reverse=True)
        cur_candidates = ranked_funnels
        for ell in range(1, 5):
            if len(cur_candidates) < 3:
                break
            tau_l = float(d_min * ((d_max / d_min) ** (ell / 4.0)))
            sub_d = np.maximum(t_est[np.ix_(cur_candidates, cur_candidates)], t_est[np.ix_(cur_candidates, cur_candidates)].T)
            if float(sub_d.max()) <= tau_l:
                break

            promoted: list[int] = []
            for cand in cur_candidates:
                far_enough = True
                for h in promoted:
                    d_mut = max(float(t_est[cand, h]), float(t_est[h, cand]))
                    if d_mut <= tau_l:
                        far_enough = False
                        break
                if far_enough:
                    promoted.append(cand)
                    self.nodes[cand]["hnsw_level"] = ell

            if len(promoted) <= 1:
                break
            if len(promoted) >= len(cur_candidates):
                continue

            hw_edges = []
            for a in promoted:
                for b in promoted:
                    if a != b and dist[a, b] <= 4.0 * tau_l and dist[a, b] < INF * 0.5:
                        hw_edges.append({"src": int(a), "dst": int(b), "t_eff": float(dist[a, b]), "first_hop": int(nxt[a, b])})

            self.hnsw_layers.append(
                {
                    "level": ell,
                    "tau": round(tau_l, 2),
                    "hubs": promoted,
                    "highway_edges": hw_edges,
                }
            )
            cur_candidates = promoted

    def serializable_nodes(self) -> list[dict[str, Any]]:
        return self.nodes

    def serializable_edges(self) -> list[dict[str, Any]]:
        return list(self.edges.values())


# ----------------------------------------------------------------------
# Replay Buffer & Neural Training Updates for AtlasBrain
# ----------------------------------------------------------------------

class GpuTransitionRing:
    """Compact ring buffer of multi-step trajectories `(B, T, ...)` for `AtlasBrain` updates."""

    def __init__(self, obs_dim: int, act_dim: int, seq_len: int = 24, cap_seqs: int = 2048) -> None:
        self.obs_buf = np.zeros((cap_seqs, seq_len, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((cap_seqs, seq_len, act_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.cap = cap_seqs
        self.seq_len = seq_len

    def push_batch(self, obs_seqs: np.ndarray, act_seqs: np.ndarray) -> None:
        n = min(len(obs_seqs), 128)
        if n == 0 or obs_seqs.shape[1] < self.seq_len:
            return
        idx = np.random.choice(len(obs_seqs), size=n, replace=False)
        for i in idx:
            self.obs_buf[self.ptr] = obs_seqs[i, : self.seq_len]
            self.act_buf[self.ptr] = act_seqs[i, : self.seq_len]
            self.ptr = (self.ptr + 1) % self.cap
            self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return self.obs_buf[idxs], self.act_buf[idxs]


def train_brain_representation_and_quasimetric(
    brain: AtlasBrain,
    opt: torch.optim.Optimizer,
    obs_rms: RunningMeanStd,
    ring: GpuTransitionRing,
    atlas: DirectedFunnelHNSW,
    device: torch.device,
    n_updates: int = 8,
    batch_size: int = 48,
) -> dict[str, float]:
    if ring.size < 16:
        return {"dyn_loss": 0.0, "d1": 0.0, "d_med": 0.0}

    use_amp = device.type == "cuda"
    last_stats = {"dyn_loss": 0.0, "d1": 0.0, "d_med": 0.0}
    for _ in range(n_updates):
        bo, ba = ring.sample(batch_size)
        B, T, D_o = bo.shape
        bon = obs_rms.normalize(bo.reshape(-1, D_o)).reshape(B, T, D_o)
        o_sym = symlog(torch.as_tensor(bon, dtype=torch.float32, device=device))
        a_t = torch.as_tensor(ba, dtype=torch.float32, device=device)
        prev_a = torch.cat([torch.zeros((B, 1, brain.act_dim), device=device), a_t[:, :-1]], dim=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_seq = brain.encode_sequence(o_sym, prev_a)  # (B, T, D)
            recon_l = brain.channel_mse(brain.obs_decoder(z_seq), o_sym).mean()
            pred = brain.dyn_head(torch.cat([z_seq[:, :-1], a_t[:, :-1]], dim=-1))
            dz = pred[..., : brain.d_model]
            do = pred[..., brain.d_model :]
            z_next_hat = F.layer_norm(z_seq[:, :-1] + 0.35 * torch.tanh(dz), (brain.d_model,))
            o_next_hat = o_sym[:, :-1] + do
            dyn_l = brain.channel_mse(o_next_hat, o_sym[:, 1:]).mean() + 0.5 * (
                z_next_hat - z_seq[:, 1:].detach()
            ).pow(2).mean()

        # Quasimetric QRL update on detached z_seq + node bank
        zf = z_seq.detach().float()
        z_t1 = zf[:, :-1].reshape(-1, brain.d_model)
        z_n1 = zf[:, 1:].reshape(-1, brain.d_model)
        d1 = brain.q_critic(z_t1, z_n1)
        step_cost = 1.0 + 0.10 * a_t[:, :-1].reshape(-1, brain.act_dim).pow(2).mean(dim=-1)
        ub1 = F.relu(d1 - step_cost).pow(2).mean()

        z_t4 = zf[:, :-4].reshape(-1, brain.d_model)
        z_n4 = zf[:, 4:].reshape(-1, brain.d_model)
        ub4 = F.relu(brain.q_critic(z_t4, z_n4) - 4.2).pow(2).mean()

        pool = z_t1
        if len(atlas.nodes) >= 4:
            _, nz, _ = atlas.node_tensors(device)
            pool = torch.cat([pool, nz], dim=0)
        ia = torch.randint(0, pool.shape[0], (256,), device=device)
        ib = torch.randint(0, pool.shape[0], (256,), device=device)
        dr = brain.q_critic(pool[ia], pool[ib])
        sep = (20.0 * torch.log1p(dr / 20.0) - 0.015 * F.relu(dr - 50.0).pow(2)).mean()

        lam = F.softplus(brain.q_critic.lagrange_log) + 5.0
        viol = ub1 + 0.35 * ub4 - 0.03
        q_loss = -sep + lam.detach() * (ub1 + 0.35 * ub4) - brain.q_critic.lagrange_log * viol.detach()

        loss = 0.4 * recon_l + dyn_l + q_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(brain.parameters(), 3.5)
        opt.step()
        with torch.no_grad():
            brain.q_critic.lagrange_log.clamp_(-1.0, 5.0)
        last_stats = {
            "dyn_loss": float(dyn_l.item()),
            "d1": float(d1.mean().item()),
            "d_med": float(dr.median().item()),
        }
    return last_stats


# ----------------------------------------------------------------------
# Parallel GPU Action Proposal & Closed-Loop Verification Helpers
# ----------------------------------------------------------------------

@torch.no_grad()
def generate_burst_actions(
    n_worlds: int,
    horizon: int,
    n_knots: int,
    act_dim: int,
    parent_hold_acts: torch.Tensor,  # (N, A)
    device: torch.device,
) -> torch.Tensor:
    """5-family morphology-agnostic action burst `(N, H, A)`: sparse causal, CPG, countermovement, & spline."""
    n1 = n_worlds // 4
    n2 = n_worlds // 4
    n3 = n_worlds // 4
    n4 = n_worlds - n1 - n2 - n3

    # 1. Sparse LogUniform(1, A) causal moves around parent equilibrium action
    m_sp = sample_sparse_causal_mask((n1,), act_dim, device)
    k_sp = torch.clamp(
        parent_hold_acts[:n1].unsqueeze(1) + 0.75 * torch.randn((n1, n_knots, act_dim), device=device) * m_sp,
        -1.0,
        1.0,
    )
    a1 = knots_to_horizon(k_sp, horizon)

    # 2. Multi-frequency traveling & anti-phase sinusoidal CPG waves (gaits / limit cycles / slithering)
    t_grid = torch.linspace(0.0, 2.0 * math.pi, horizon, device=device).view(1, horizon, 1)
    freqs = torch.empty((n2, 1, 1), device=device).uniform_(0.7, 2.4)
    ch_idx = torch.arange(act_dim, device=device, dtype=torch.float32).view(1, 1, act_dim)
    wave_k = torch.empty((n2, 1, 1), device=device).uniform_(-1.2, 1.2)
    ph0 = torch.empty((n2, 1, act_dim), device=device).uniform_(0.0, 2.0 * math.pi)
    # Mix traveling wave phase (for serial chains/limbs) with random phase
    use_trav = (torch.rand((n2, 1, 1), device=device) < 0.6).float()
    phases = use_trav * (ch_idx * wave_k + ph0[:, :, :1]) + (1.0 - use_trav) * ph0
    amps = torch.empty((n2, 1, act_dim), device=device).uniform_(0.55, 1.0)
    bias = 0.35 * parent_hold_acts[n1 : n1 + n2].unsqueeze(1)
    a2 = torch.clamp(bias + amps * torch.sin(freqs * t_grid + phases), -1.0, 1.0)

    # 3. Explosive countermovement -> launch -> tuck -> recovery 4-knot impulses (jumps, kip-ups, flips, kicks!)
    cock = torch.empty((n3, 1, act_dim), device=device).uniform_(-0.9, 0.9)
    launch = -torch.sign(cock) * torch.empty((n3, 1, act_dim), device=device).uniform_(0.75, 1.0)
    tuck = torch.empty((n3, 1, act_dim), device=device).uniform_(-1.0, 1.0)
    land = parent_hold_acts[n1 + n2 : n1 + n2 + n3].unsqueeze(1) + 0.25 * torch.randn(
        (n3, 1, act_dim), device=device
    )
    k_imp = torch.clamp(torch.cat([cock, launch, tuck, land], dim=1), -1.0, 1.0)
    a3 = knots_to_horizon(k_imp, horizon)

    # 4. Broad full-range smooth knot splines
    k_broad = torch.empty((n4, n_knots, act_dim), device=device).uniform_(-1.0, 1.0)
    a4 = knots_to_horizon(k_broad, horizon)

    return torch.cat([a1, a2, a3, a4], dim=0)


def save_atlas_plots(history: dict[str, list[float]], atlas: DirectedFunnelHNSW, out_path: Path) -> None:
    if not history["wave"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    w = np.array(history["wave"])

    axes[0, 0].plot(w, history["funnels"], color="#2ecc71", linewidth=2.2, label="Stabilized Funnels")
    axes[0, 0].plot(w, history["dynamics"], color="#9b59b6", linewidth=2.0, linestyle="--", label="Acrobatic Landmarks")
    ax_e = axes[0, 0].twinx()
    ax_e.plot(w, history["edges"], color="#2980b9", linestyle=":", linewidth=1.9, label="Verified Noisy Edges")
    ax_e.set_ylabel("Verified Directed Edges", color="#2980b9")
    axes[0, 0].set_title("Directed Funnel-HNSW Atlas Growth vs. GPU Waves")
    axes[0, 0].set_xlabel("GPU Wave")
    axes[0, 0].set_ylabel("Nodes (Funnels & Dynamic)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(w, history["max_emp"], color="#e67e22", linewidth=2.2, label="Max Hub Empowerment")
    ax_lv = axes[0, 1].twinx()
    ax_lv.plot(w, history["hnsw_levels"], color="#e74c3c", linestyle="--", linewidth=1.9, label="HNSW Pyramid Layers")
    ax_lv.set_ylabel("HNSW Layers", color="#e74c3c")
    axes[0, 1].set_title("Top Tipping-Point Macro-Empowerment & HNSW Depth")
    axes[0, 1].set_xlabel("GPU Wave")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(w, history["max_top_z"], color="#d35400", linewidth=2.2, label="Atlas Max Height (m)")
    axes[1, 0].plot(w, history["top_hub_z"], color="#27ae60", linestyle="--", linewidth=2.0, label="Top-Empowerment Hub Height (m)")
    axes[1, 0].set_title("Discovered Peak Height vs. Highest-Control Hub Height")
    axes[1, 0].set_xlabel("GPU Wave")
    axes[1, 0].set_ylabel("Height Z (m)")
    axes[1, 0].legend(loc="lower right", fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(w, history["regimes"], color="#16a085", linewidth=2.2, label="Physical Regimes Covered")
    ax_v = axes[1, 1].twinx()
    ax_v.plot(w, history["max_virtuosity"], color="#8e44ad", linestyle="--", linewidth=1.9, label="Max Edge Virtuosity (nats)")
    ax_v.set_ylabel("Peak Skill Virtuosity (nats)", color="#8e44ad")
    axes[1, 1].set_title("Physical Regimes & Peak Skill Virtuosity")
    axes[1, 1].set_xlabel("GPU Wave")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main Phase-I Fast GPU Funnel-HNSW Atlas Builder
# ----------------------------------------------------------------------

def build_atlas(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=args.num_envs,
        motor_noise=args.motor_noise,
        sensor_noise=args.sensor_noise,
        device=str(device),
    )
    obs_dim, act_dim = env.obs_dim, env.act_dim
    N = env.num_envs
    L_hist = 12

    brain = AtlasBrain(obs_dim=obs_dim, act_dim=act_dim, d_model=args.d_model).to(device)
    rep_params = (
        list(brain.slot_encoder.parameters())
        + list(brain.gru.parameters())
        + list(brain.dyn_head.parameters())
        + list(brain.obs_decoder.parameters())
        + list(brain.q_critic.parameters())
    )
    rep_opt = torch.optim.AdamW(rep_params, lr=1e-3, weight_decay=1e-4)
    ctrl_opt = torch.optim.AdamW(
        list(brain.transit_actor.parameters()) + list(brain.stabilizer.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    ring = GpuTransitionRing(obs_dim=obs_dim, act_dim=act_dim, seq_len=args.burst_horizon, cap_seqs=2048)
    atlas = DirectedFunnelHNSW(d_model=args.d_model, obs_dim=obs_dim, act_dim=act_dim, r_cap=args.r_cap)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed Node 0: initial resting state settled under neutral control
    obs0 = env.reset_all(q_jitter=0.0)
    obs_h0 = [obs0[0].detach().cpu().numpy()]
    act_h0 = [np.zeros(act_dim, dtype=np.float32)]
    neut_batch = env._neutral_action.unsqueeze(0).expand(N, act_dim)
    for _ in range(L_hist - 1):
        obs0, _, _ = env.step(neut_batch, motor_noise_override=0.0, apply_sensor_noise=False)
        obs_h0.append(obs0[0].detach().cpu().numpy())
        act_h0.append(env._neutral_action.detach().cpu().numpy())
    obs_rms.update(np.stack(obs_h0, axis=0))

    snap0 = env.get_snapshots(torch.tensor([0], device=device))
    om0 = env.get_observer_metrics()
    obs_info0 = {
        "top_z": float(om0["top_z"][0].item()),
        "root_z": float(om0["root_z"][0].item()),
        "speed": float(om0["speed"][0].item()),
        "ang_speed": float(om0["ang_speed"][0].item()),
        "active_contacts": float(om0["active_contacts"][0].item()),
        "ext_obj_disp": float(om0["ext_obj_disp"][0].item()),
        "grav_dir": om0["grav_dir"][0].detach().cpu().numpy().tolist(),
    }
    oh0_t = torch.as_tensor(np.stack(obs_h0, axis=0), dtype=torch.float32)
    ah0_t = torch.as_tensor(np.stack(act_h0, axis=0), dtype=torch.float32)
    atlas.add_node(
        kind="funnel",
        z=torch.zeros(args.d_model),
        obs_sym=torch.zeros(obs_dim),
        hold_act=env._neutral_action.cpu(),
        obs_hist=oh0_t,
        act_hist=ah0_t,
        snap_qpos=snap0["qpos"][0],
        snap_qvel=snap0["qvel"][0],
        snap_act=snap0["smoothed_action"][0],
        p_stay=1.0,
        observer=obs_info0,
        discovered_wave=0,
    )
    atlas.refresh_latents(brain, obs_rms, device)
    atlas.rebuild_empowerment_and_hnsw(brain, device, p_min_reliable=args.p_min)

    discovered_regimes: set[tuple[int, int, int, int]] = {observer_regime_key(obs_info0)}
    total_sim_steps = N * (L_hist - 1)
    start_time = time.perf_counter()

    history: dict[str, list[float]] = {
        "wave": [],
        "funnels": [],
        "dynamics": [],
        "edges": [],
        "hnsw_levels": [],
        "max_emp": [],
        "max_top_z": [],
        "top_hub_z": [],
        "regimes": [],
        "max_virtuosity": [],
    }

    print(
        f"Building Phase-I Directed Funnel-HNSW Atlas ({args.robot}) on {device} (CUDA Graph={env._step_graph is not None}) | "
        f"N={N} parallel worlds | obs={obs_dim} act={act_dim} | noise=({args.motor_noise},{args.sensor_noise}) | waves={args.waves}"
    )

    # Buffers of verified closed-loop demonstrations for continuous actor & stabilizer distillation
    transit_demos: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []  # (z_seq, g_z, act_seq)
    stab_demos: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []     # (z_seq, u_z, delta_act_seq)

    H = args.burst_horizon
    K_ver = 32  # Parallel noisy worlds per candidate verification
    max_batch_cands = max(1, N // K_ver)

    def _rms_tensors() -> tuple[torch.Tensor, torch.Tensor]:
        m_t = torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device).unsqueeze(0)
        s_t = torch.sqrt(torch.as_tensor(obs_rms.var, dtype=torch.float32, device=device) + 1e-6).unsqueeze(0)
        return m_t, s_t

    def _symlog_norm(obs_gpu: torch.Tensor, m_t: torch.Tensor, s_t: torch.Tensor) -> torch.Tensor:
        return symlog(torch.clamp((obs_gpu - m_t) / s_t, -10.0, 10.0))

    for wave in range(1, args.waves + 1):
        alpha_q = float(np.clip((wave - 2) / 14.0, 0.0, 0.72))
        f_ids = atlas.funnel_ids
        rms_m, rms_s = _rms_tensors()

        # ==================================================================
        # STAGE A: 2-Generation Parallel Evolutionary Frontier Burst (GPU!)
        #   Gen 1: Broad 4-family proposals from top 16 frontier/hub funnels
        #   Gen 2: 50% CEM spline mutation + 50% 2-stage dynamic continuation
        # ==================================================================
        n_parents = min(len(f_ids), max(1, min(16, N // 32)))
        emps = np.array([atlas.nodes[i]["empowerment"] for i in f_ids], dtype=np.float64)
        e_std = float(emps.std()) + 1e-5
        e_norm = (emps - emps.min()) / e_std
        _, f_z, f_o = atlas.node_tensors(device, funnels_only=True)
        if len(f_ids) >= 3:
            with torch.no_grad():
                d_ff = brain.hybrid_sym_distance_matrix(f_z, f_o, f_z, f_o, alpha_q)
                d_ff.fill_diagonal_(1e6)
                k_nn = min(3, len(f_ids) - 1)
                sparsity = torch.topk(d_ff, k=k_nn, dim=-1, largest=False).values.mean(dim=-1).cpu().numpy()
                sp_norm = sparsity / (float(sparsity.mean()) + 1e-5)
        else:
            sp_norm = np.ones(len(f_ids), dtype=np.float64)

        ucb_scores = np.zeros(len(f_ids), dtype=np.float64)
        for idx_f, nid in enumerate(f_ids):
            exp_n = atlas.nodes[nid]["expansions"]
            ch_b = max(0.0, float(atlas.nodes[nid].get("causal_height", 0.0)))
            ucb_scores[idx_f] = 1.15 * sp_norm[idx_f] + 0.65 * e_norm[idx_f] + 0.12 * ch_b + 2.4 / math.sqrt(1.0 + exp_n)
        chosen_local = np.argsort(-ucb_scores)[:n_parents]
        parent_ids = [f_ids[i] for i in chosen_local]
        for pid in parent_ids:
            atlas.nodes[pid]["expansions"] += 1

        world_parent = np.array([parent_ids[i % len(parent_ids)] for i in range(N)], dtype=np.int64)
        p_qpos = torch.stack([atlas.nodes[p]["snap_qpos"] for p in world_parent], dim=0)
        p_qvel = torch.stack([atlas.nodes[p]["snap_qvel"] for p in world_parent], dim=0)
        p_sact = torch.stack([atlas.nodes[p]["snap_act"] for p in world_parent], dim=0)
        p_hold = torch.stack([atlas.nodes[p]["hold_act"] for p in world_parent], dim=0).to(device)
        p_oh = torch.stack([atlas.nodes[p]["obs_hist"] for p in world_parent], dim=0).to(device)
        p_ah = torch.stack([atlas.nodes[p]["act_hist"] for p in world_parent], dim=0).to(device)

        all_wids = torch.arange(N, device=device)
        obs_cur = env.branch_from_snapshots(all_wids, p_qpos, p_qvel, p_sact, q_jitter=0.015, v_jitter=0.02)

        with torch.no_grad():
            p_osym = _symlog_norm(p_oh, rms_m.unsqueeze(1), rms_s.unsqueeze(1))
            _, h_warm = brain.gru(brain.slot_encoder(torch.cat([p_osym, p_ah], dim=-1)))
            h_cur = h_warm.squeeze(0)

        burst_acts = generate_burst_actions(N, H, args.n_knots, act_dim, p_hold, device)
        n_cl = N // 5
        rand_dirs = F.layer_norm(torch.randn((n_cl, args.d_model), device=device), (args.d_model,))

        g1_obs = torch.empty((N, H, obs_dim), dtype=torch.float32, device=device)
        g1_acts = torch.empty((N, H, act_dim), dtype=torch.float32, device=device)
        g1_qpos = torch.empty((N, H, env.nq), dtype=torch.float32, device=device)
        g1_qvel = torch.empty((N, H, env.nv), dtype=torch.float32, device=device)
        g1_sact = torch.empty((N, H, act_dim), dtype=torch.float32, device=device)
        g1_z = torch.empty((N, H, args.d_model), dtype=torch.float32, device=device)
        g1_pain = torch.empty((N, H), dtype=torch.float32, device=device)
        g1_topz = torch.empty((N, H), dtype=torch.float32, device=device)
        g1_spd = torch.empty((N, H), dtype=torch.float32, device=device)
        g1_ang = torch.empty((N, H), dtype=torch.float32, device=device)
        g1_cnt = torch.empty((N, H), dtype=torch.float32, device=device)
        g1_ext = torch.empty((N, H), dtype=torch.float32, device=device)
        g1_grav = torch.empty((N, H, 3), dtype=torch.float32, device=device)

        prev_a = p_sact.to(device)
        for tau in range(H):
            obs_sym = _symlog_norm(obs_cur, rms_m, rms_s)
            with torch.no_grad():
                h_cur, z_cur = brain.step_belief(h_cur, obs_sym, prev_a)
                a_step = burst_acts[:, tau]
                if wave >= 3 and n_cl > 0:
                    cl_a, _ = brain.transit_actor(z_cur[:n_cl], rand_dirs)
                    a_step = a_step.clone()
                    a_step[:n_cl] = torch.clamp(cl_a + 0.22 * torch.randn_like(cl_a), -1.0, 1.0)

            obs_next, pain_t, _ = env.step(a_step)
            total_sim_steps += N

            g1_obs[:, tau] = obs_next
            g1_acts[:, tau] = a_step
            g1_qpos[:, tau] = env.qpos
            g1_qvel[:, tau] = env.qvel
            g1_sact[:, tau] = env.smoothed_action
            g1_z[:, tau] = z_cur
            g1_pain[:, tau] = pain_t

            om = env.get_observer_metrics()
            g1_topz[:, tau] = om["top_z"]
            g1_spd[:, tau] = om["speed"]
            g1_ang[:, tau] = om["ang_speed"]
            g1_cnt[:, tau] = om["active_contacts"]
            g1_ext[:, tau] = om["ext_obj_disp"]
            g1_grav[:, tau] = om["grav_dir"]

            prev_a = a_step
            obs_cur = obs_next

        # Generation 2: Select top 16 Frontier Elites (purely egocentric exafference + causal climb!)
        with torch.no_grad():
            _, ex_z0, ex_o0 = atlas.node_tensors(device, funnels_only=False)
            sink_o0 = ex_o0[: min(3, len(ex_o0))]
            eval_t = H - 1
            e_osym = _symlog_norm(g1_obs[:, eval_t], rms_m, rms_s)
            e_z = g1_z[:, eval_t]
            d_nov = brain.hybrid_sym_distance_matrix(e_z, e_osym, ex_z0, ex_o0, alpha_q).min(dim=1).values
            d_sink = brain.ego_obs_distance_matrix(e_osym, sink_o0).min(dim=1).values
            z0_exp = ex_z0[0:1].expand(N, -1)
            c_climb = F.relu(brain.q_critic(z0_exp, e_z) - brain.q_critic(e_z, z0_exp))
            pain_ok = (g1_pain.max(dim=1).values < 8.0).float()
            g1_score = pain_ok * (d_nov + 0.50 * d_sink + 0.25 * torch.clamp(c_climb, max=15.0))

            n_elites = 16
            per_e = N // n_elites
            elite_ws: list[int] = []
            sc_work = g1_score.clone()
            for _ in range(n_elites):
                ew = int(torch.argmax(sc_work).item())
                elite_ws.append(ew)
                d_sim = brain.ego_obs_distance_matrix(e_osym, e_osym[ew : ew + 1]).squeeze(1)
                sc_work = torch.where(d_sim < args.r_cap * 0.75, sc_work * 0.2, sc_work)
                sc_work[ew] = -1.0

            g2_parent_ids = np.empty(N, dtype=np.int64)
            g2_is_cont = np.zeros(N, dtype=bool)
            g2_prefix_acts = torch.zeros((N, H, act_dim), dtype=torch.float32, device=device)
            g2_prefix_qpos = torch.zeros((N, H, env.nq), dtype=torch.float32, device=device)
            g2_init_qpos = torch.empty((N, env.nq), dtype=torch.float32, device=device)
            g2_init_qvel = torch.empty((N, env.nv), dtype=torch.float32, device=device)
            g2_init_sact = torch.empty((N, act_dim), dtype=torch.float32, device=device)
            g2_oh = torch.empty((N, L_hist, obs_dim), dtype=torch.float32, device=device)
            g2_ah = torch.empty((N, L_hist, act_dim), dtype=torch.float32, device=device)
            g2_acts_plan = torch.empty((N, H, act_dim), dtype=torch.float32, device=device)

            for e_idx, ew in enumerate(elite_ws):
                sl = slice(e_idx * per_e, (e_idx + 1) * per_e)
                cnt_w = (e_idx + 1) * per_e - e_idx * per_e
                pid_e = int(world_parent[ew])
                g2_parent_ids[sl] = pid_e
                if e_idx < n_elites // 2:
                    pn = atlas.nodes[pid_e]
                    g2_init_qpos[sl] = pn["snap_qpos"].to(device)
                    g2_init_qvel[sl] = pn["snap_qvel"].to(device)
                    g2_init_sact[sl] = pn["snap_act"].to(device)
                    g2_oh[sl] = pn["obs_hist"].to(device)
                    g2_ah[sl] = pn["act_hist"].to(device)
                    base_seq = g1_acts[ew : ew + 1].expand(cnt_w, H, act_dim)
                    m_mut = sample_sparse_causal_mask((cnt_w,), act_dim, device)
                    k_mut = knots_to_horizon(
                        0.32 * torch.randn((cnt_w, 6, act_dim), device=device) * m_mut, H
                    )
                    g2_acts_plan[sl] = torch.clamp(base_seq + k_mut, -1.0, 1.0)
                else:
                    g2_is_cont[sl] = True
                    g2_prefix_acts[sl] = g1_acts[ew : ew + 1]
                    g2_prefix_qpos[sl] = g1_qpos[ew : ew + 1]
                    g2_init_qpos[sl] = g1_qpos[ew, eval_t]
                    g2_init_qvel[sl] = g1_qvel[ew, eval_t]
                    g2_init_sact[sl] = g1_sact[ew, eval_t]
                    g2_oh[sl] = g1_obs[ew, H - L_hist : H].unsqueeze(0)
                    ah_e = torch.cat([p_sact[ew : ew + 1].to(device), g1_acts[ew, :-1]], dim=0)[-L_hist:]
                    g2_ah[sl] = ah_e.unsqueeze(0)
                    g2_acts_plan[sl] = generate_burst_actions(
                        cnt_w, H, args.n_knots, act_dim, g1_sact[ew : ew + 1, eval_t].expand(cnt_w, -1), device
                    )

        obs_cur2 = env.branch_from_snapshots(
            all_wids, g2_init_qpos, g2_init_qvel, g2_init_sact, q_jitter=0.010, v_jitter=0.015
        )
        with torch.no_grad():
            g2_osym0 = _symlog_norm(g2_oh, rms_m.unsqueeze(1), rms_s.unsqueeze(1))
            _, hw2 = brain.gru(brain.slot_encoder(torch.cat([g2_osym0, g2_ah], dim=-1)))
            h_cur2 = hw2.squeeze(0)

        g2_obs = torch.empty((N, H, obs_dim), dtype=torch.float32, device=device)
        g2_acts = torch.empty((N, H, act_dim), dtype=torch.float32, device=device)
        g2_qpos = torch.empty((N, H, env.nq), dtype=torch.float32, device=device)
        g2_qvel = torch.empty((N, H, env.nv), dtype=torch.float32, device=device)
        g2_sact = torch.empty((N, H, act_dim), dtype=torch.float32, device=device)
        g2_pain = torch.empty((N, H), dtype=torch.float32, device=device)
        g2_topz = torch.empty((N, H), dtype=torch.float32, device=device)
        g2_spd = torch.empty((N, H), dtype=torch.float32, device=device)
        g2_ang = torch.empty((N, H), dtype=torch.float32, device=device)
        g2_cnt = torch.empty((N, H), dtype=torch.float32, device=device)
        g2_ext = torch.empty((N, H), dtype=torch.float32, device=device)
        g2_grav = torch.empty((N, H, 3), dtype=torch.float32, device=device)

        prev_a2 = g2_init_sact
        for tau in range(H):
            obs_sym2 = _symlog_norm(obs_cur2, rms_m, rms_s)
            with torch.no_grad():
                h_cur2, _ = brain.step_belief(h_cur2, obs_sym2, prev_a2)
                a_step2 = g2_acts_plan[:, tau]
            obs_next2, pain_t2, _ = env.step(a_step2)
            total_sim_steps += N

            g2_obs[:, tau] = obs_next2
            g2_acts[:, tau] = a_step2
            g2_qpos[:, tau] = env.qpos
            g2_qvel[:, tau] = env.qvel
            g2_sact[:, tau] = env.smoothed_action
            g2_pain[:, tau] = pain_t2

            om2 = env.get_observer_metrics()
            g2_topz[:, tau] = om2["top_z"]
            g2_spd[:, tau] = om2["speed"]
            g2_ang[:, tau] = om2["ang_speed"]
            g2_cnt[:, tau] = om2["active_contacts"]
            g2_ext[:, tau] = om2["ext_obj_disp"]
            g2_grav[:, tau] = om2["grav_dir"]

            prev_a2 = a_step2
            obs_cur2 = obs_next2

        g1_obs_np = np.nan_to_num(g1_obs.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        g1_acts_np = np.nan_to_num(g1_acts.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        g2_obs_np = np.nan_to_num(g2_obs.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        g2_acts_np = np.nan_to_num(g2_acts.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)

        obs_rms.update(g1_obs_np[::4].reshape(-1, obs_dim))
        obs_rms.update(g2_obs_np[::4].reshape(-1, obs_dim))
        rms_m, rms_s = _rms_tensors()

        with torch.no_grad():
            sub_o = _symlog_norm(g1_obs[::2, 7:].reshape(-1, obs_dim), rms_m, rms_s)
            sub_ac = g1_acts[::2, 7:].reshape(-1, act_dim)
            sub_ap = g1_acts[::2, 6:-1].reshape(-1, act_dim)
            # 8-step motor history average captures slow servo joint-tracking efference cleanly!
            csum = torch.cumsum(g1_acts[::2], dim=1)
            sub_am = ((csum[:, 7:] - torch.cat([torch.zeros_like(csum[:, :1]), csum[:, :-8]], dim=1)) / 8.0).reshape(-1, act_dim)
            brain.update_exafference_weights(sub_o, sub_ac, sub_ap, sub_am)

        ring.push_batch(g1_obs_np, g1_acts_np)
        ring.push_batch(g2_obs_np, g2_acts_np)
        train_brain_representation_and_quasimetric(
            brain, rep_opt, obs_rms, ring, atlas, device, n_updates=8, batch_size=48
        )
        atlas.refresh_latents(brain, obs_rms, device)

        pool_obs = np.concatenate([g1_obs_np, g2_obs_np], axis=0)
        pool_acts = np.concatenate([g1_acts_np, g2_acts_np], axis=0)
        pool_qpos = np.concatenate([g1_qpos.cpu().numpy(), g2_qpos.cpu().numpy()], axis=0)
        pool_qvel = np.concatenate([g1_qvel.cpu().numpy(), g2_qvel.cpu().numpy()], axis=0)
        pool_sact = np.concatenate([g1_sact.cpu().numpy(), g2_sact.cpu().numpy()], axis=0)
        pool_pain = np.concatenate([g1_pain.cpu().numpy(), g2_pain.cpu().numpy()], axis=0)
        pool_topz = np.concatenate([g1_topz.cpu().numpy(), g2_topz.cpu().numpy()], axis=0)
        pool_spd = np.concatenate([g1_spd.cpu().numpy(), g2_spd.cpu().numpy()], axis=0)
        pool_ang = np.concatenate([g1_ang.cpu().numpy(), g2_ang.cpu().numpy()], axis=0)
        pool_cnt = np.concatenate([g1_cnt.cpu().numpy(), g2_cnt.cpu().numpy()], axis=0)
        pool_ext = np.concatenate([g1_ext.cpu().numpy(), g2_ext.cpu().numpy()], axis=0)
        pool_grav = np.concatenate([g1_grav.cpu().numpy(), g2_grav.cpu().numpy()], axis=0)
        pool_parents = np.concatenate([world_parent, g2_parent_ids], axis=0)
        g2_pref_a_np = g2_prefix_acts.cpu().numpy()
        g2_pref_q_np = g2_prefix_qpos.cpu().numpy()
        g2_init_a_np = g2_init_sact.cpu().numpy()
        p_sact_np = p_sact.numpy()

        for w_i in range(0, 2 * N, 4):
            for t_i in (7, 15, 23, H - 1):
                if t_i < H:
                    rk = observer_regime_key(
                        {
                            "grav_dir": pool_grav[w_i, t_i],
                            "top_z": float(pool_topz[w_i, t_i]),
                            "active_contacts": int(pool_cnt[w_i, t_i]),
                            "speed": float(pool_spd[w_i, t_i]),
                        }
                    )
                    discovered_regimes.add(rk)

        cand_taus = sorted({min(H - 1, 12), min(H - 1, 16), min(H - 1, 20), min(H - 1, 24), H - 1})
        sub_worlds = np.arange(0, 2 * N, 2)
        cand_w_list, cand_t_list = [], []
        for t_c in cand_taus:
            max_p_t = pool_pain[sub_worlds, : t_c + 1].max(axis=1)
            ok_ws = sub_worlds[max_p_t < 8.0]
            cand_w_list.extend(ok_ws.tolist())
            cand_t_list.extend([int(t_c)] * len(ok_ws))

        new_candidates: list[dict[str, Any]] = []
        if cand_w_list:
            cw = np.array(cand_w_list, dtype=np.int64)
            ct = np.array(cand_t_list, dtype=np.int64)
            c_obs_raw = pool_obs[cw, ct]
            c_osym = symlog(torch.as_tensor(obs_rms.normalize(c_obs_raw), dtype=torch.float32, device=device))
            c_oh_np = np.stack([pool_obs[w_i, t_i + 1 - L_hist : t_i + 1] for w_i, t_i in zip(cw, ct)], axis=0)
            c_ah_list = []
            for w_i, t_i in zip(cw, ct):
                init_a = p_sact_np[w_i : w_i + 1] if w_i < N else g2_init_a_np[w_i - N : w_i - N + 1]
                ah = np.concatenate([init_a, pool_acts[w_i, :t_i]], axis=0)[-L_hist:]
                c_ah_list.append(ah)
            c_ah_np = np.stack(c_ah_list, axis=0)

            with torch.no_grad():
                M_c = len(cw)
                c_ohn = obs_rms.normalize(c_oh_np.reshape(-1, obs_dim)).reshape(M_c, L_hist, obs_dim)
                c_z = brain.encode_sequence(
                    symlog(torch.as_tensor(c_ohn, dtype=torch.float32, device=device)),
                    torch.as_tensor(c_ah_np, dtype=torch.float32, device=device),
                )[:, -1]

                _, ex_z, ex_o = atlas.node_tensors(device, funnels_only=False)
                min_d = brain.hybrid_sym_distance_matrix(c_z, c_osym, ex_z, ex_o, alpha_q).min(dim=1).values
                sink_d = brain.ego_obs_distance_matrix(c_osym, ex_o[: min(3, len(ex_o))]).min(dim=1).values
                z0_rep = ex_z[0:1].expand(M_c, -1)
                causal_climb = F.relu(brain.q_critic(z0_rep, c_z) - brain.q_critic(c_z, z0_rep))
                cand_priority = min_d * (1.0 + 0.14 * torch.clamp(causal_climb, max=12.0) + 0.10 * torch.clamp(sink_d, max=12.0))

                cap_scale = 1.0 + max(0.0, (len(atlas.nodes) - args.max_nodes * 0.78) / max(20.0, args.max_nodes * 0.22))
                r_new = args.r_cap * 1.15 * cap_scale
                n_pick = min(max_batch_cands // 2, max(4, args.max_nodes - len(atlas.nodes)))

                for _ in range(max(0, n_pick)):
                    _, best_idx_t = torch.max(cand_priority, dim=0)
                    bi = int(best_idx_t.item())
                    best_val = min_d[bi]
                    if float(best_val.item()) < r_new:
                        cand_priority[bi] = -1.0
                        if float(cand_priority.max().item()) <= 0.0:
                            break
                        continue
                    w_sel, t_sel = int(cw[bi]), int(ct[bi])
                    if w_sel >= N and g2_is_cont[w_sel - N]:
                        full_act_np = np.concatenate([g2_pref_a_np[w_sel - N], pool_acts[w_sel, : t_sel + 1]], axis=0)
                        full_qpos_np = np.concatenate([g2_pref_q_np[w_sel - N], pool_qpos[w_sel, : t_sel + 1]], axis=0)
                    else:
                        full_act_np = pool_acts[w_sel, : t_sel + 1]
                        full_qpos_np = pool_qpos[w_sel, : t_sel + 1].copy()

                    act_seg = torch.as_tensor(full_act_np, dtype=torch.float32, device=device)
                    L_seg = act_seg.shape[0]
                    n_k_edge = min(L_seg, max(args.n_knots, 14 if L_seg > H else 10))
                    knot_idx = torch.linspace(0, L_seg - 1, n_k_edge, device=device).long()
                    seg_knots = act_seg[knot_idx]

                    new_candidates.append(
                        {
                            "parent_id": int(pool_parents[w_sel]),
                            "z": c_z[bi].detach(),
                            "obs_sym": c_osym[bi].detach(),
                            "hold_act": torch.as_tensor(pool_sact[w_sel, t_sel], dtype=torch.float32, device=device),
                            "obs_hist": torch.as_tensor(c_oh_np[bi], dtype=torch.float32),
                            "act_hist": torch.as_tensor(c_ah_np[bi], dtype=torch.float32),
                            "snap_qpos": torch.as_tensor(pool_qpos[w_sel, t_sel], dtype=torch.float32),
                            "snap_qvel": torch.as_tensor(pool_qvel[w_sel, t_sel], dtype=torch.float32),
                            "snap_act": torch.as_tensor(pool_sact[w_sel, t_sel], dtype=torch.float32),
                            "knots": seg_knots.detach(),
                            "horizon": int(L_seg),
                            "traj_qpos": full_qpos_np,
                            "dist_novel": float(best_val.item()),
                            "observer": {
                                "top_z": float(pool_topz[w_sel, t_sel]),
                                "root_z": float(pool_qpos[w_sel, t_sel, 2]) if env._has_freejoint else 0.0,
                                "speed": float(pool_spd[w_sel, t_sel]),
                                "ang_speed": float(pool_ang[w_sel, t_sel]),
                                "active_contacts": float(pool_cnt[w_sel, t_sel]),
                                "ext_obj_disp": float(pool_ext[w_sel, t_sel]),
                                "grav_dir": pool_grav[w_sel, t_sel].tolist(),
                            },
                        }
                    )
                    d_to_pick = brain.hybrid_sym_distance_matrix(
                        c_z, c_osym, c_z[bi : bi + 1], c_osym[bi : bi + 1], alpha_q
                    ).squeeze(1)
                    min_d = torch.minimum(min_d, d_to_pick)
                    cand_priority = torch.where(
                        min_d >= r_new,
                        min_d * (1.0 + 0.14 * torch.clamp(causal_climb, max=12.0) + 0.10 * torch.clamp(sink_d, max=12.0)),
                        torch.full_like(min_d, -1.0),
                    )

        # ==================================================================
        # STAGE B: Parallel Active-Equilibrium Search + Noisy Funnel-Dwell Test
        #          + Hub-Returnability Test for Dynamic/Acrobatic Landmarks
        # ==================================================================
        C_n = len(new_candidates)
        if C_n > 0:
            M_dw = C_n * K_ver
            wids_dw = torch.arange(M_dw, device=device)
            dw_qpos = torch.stack([c["snap_qpos"] for c in new_candidates for _ in range(K_ver)], dim=0)
            dw_qvel = torch.stack([c["snap_qvel"] for c in new_candidates for _ in range(K_ver)], dim=0)
            dw_sact = torch.stack([c["snap_act"] for c in new_candidates for _ in range(K_ver)], dim=0)
            dw_hold = torch.stack([c["hold_act"] for c in new_candidates for _ in range(K_ver)], dim=0)
            dw_tz = torch.stack([c["z"] for c in new_candidates for _ in range(K_ver)], dim=0)
            dw_to = torch.stack([c["obs_sym"] for c in new_candidates for _ in range(K_ver)], dim=0)
            dw_oh = torch.stack([c["obs_hist"] for c in new_candidates for _ in range(K_ver)], dim=0).to(device)
            dw_ah = torch.stack([c["act_hist"] for c in new_candidates for _ in range(K_ver)], dim=0).to(device)

            # Step B1 (14 steps): Parallel Active-Equilibrium Action Search!
            eq_holds = dw_hold.clone()
            neut_r = env._neutral_action.unsqueeze(0)
            sp_mask_eq = sample_sparse_causal_mask((M_dw,), act_dim, device).squeeze(1)
            rand_eq = eq_holds + 0.32 * torch.randn_like(eq_holds) * sp_mask_eq
            for c_i in range(C_n):
                b0 = c_i * K_ver
                eq_holds[b0 + 1] = 0.5 * dw_hold[b0] + 0.5 * neut_r.squeeze(0)
                eq_holds[b0 + 2] = 0.25 * dw_hold[b0] + 0.75 * neut_r.squeeze(0)
                eq_holds[b0 + 3 : b0 + 12] = dw_hold[b0 : b0 + 1] + 0.14 * torch.randn((9, act_dim), device=device)
                eq_holds[b0 + 12 : b0 + K_ver] = rand_eq[b0 + 12 : b0 + K_ver]
            eq_holds = torch.clamp(eq_holds, -1.0, 1.0)

            obs_eq = env.branch_from_snapshots(wids_dw, dw_qpos, dw_qvel, dw_sact, q_jitter=0.008, v_jitter=0.015)
            with torch.no_grad():
                _, hw_eq = brain.gru(
                    brain.slot_encoder(torch.cat([_symlog_norm(dw_oh, rms_m.unsqueeze(1), rms_s.unsqueeze(1)), dw_ah], dim=-1))
                )
                h_eq = hw_eq.squeeze(0)
            max_pain_eq = torch.zeros(M_dw, device=device)
            prev_a_eq = dw_sact.to(device)
            for _ in range(14):
                o_sym_eq = _symlog_norm(obs_eq[:M_dw], rms_m, rms_s)
                with torch.no_grad():
                    h_eq, z_eq = brain.step_belief(h_eq, o_sym_eq, prev_a_eq)
                    a_eq = torch.clamp(eq_holds + brain.stabilizer(z_eq, dw_tz), -1.0, 1.0)
                full_act = env._neutral_action.unsqueeze(0).expand(N, act_dim).clone()
                full_act[:M_dw] = a_eq
                obs_eq, pain_eq, _ = env.step(full_act)
                total_sim_steps += M_dw
                max_pain_eq = torch.maximum(max_pain_eq, pain_eq[:M_dw])
                prev_a_eq = a_eq

            with torch.no_grad():
                o_eq_end = _symlog_norm(obs_eq[:M_dw], rms_m, rms_s)
                eq_cost = brain.ego_obs_distance_paired(o_eq_end, dw_to) + 2.0 * F.relu(max_pain_eq - 5.0)
                best_holds = []
                for c_i in range(C_n):
                    sl_c = slice(c_i * K_ver, (c_i + 1) * K_ver)
                    best_k = int(torch.argmin(eq_cost[sl_c]).item()) + c_i * K_ver
                    best_h = eq_holds[best_k]
                    new_candidates[c_i]["hold_act"] = best_h.detach()
                    best_holds.append(best_h.unsqueeze(0).expand(K_ver, -1))
                dw_hold = torch.cat(best_holds, dim=0)

            # Step B2 (24 steps = 1.0s): Strict Independent Noisy Dwell Verification with `best_hold_act + stabilizer`!
            obs_dw = env.branch_from_snapshots(
                wids_dw, dw_qpos, dw_qvel, dw_sact, q_jitter=0.018, v_jitter=0.03
            )
            with torch.no_grad():
                _, hw = brain.gru(
                    brain.slot_encoder(
                        torch.cat([_symlog_norm(dw_oh, rms_m.unsqueeze(1), rms_s.unsqueeze(1)), dw_ah], dim=-1)
                    )
                )
                h_dw = hw.squeeze(0)

            H_dwell = 24
            exp_delta = 0.12 * torch.randn((M_dw, act_dim), device=device)
            n_det_dw = (3 * K_ver) // 4
            for c_i in range(C_n):
                exp_delta[c_i * K_ver : c_i * K_ver + n_det_dw].zero_()

            dw_z_trace = torch.empty((M_dw, H_dwell, args.d_model), dtype=torch.float32, device=device)
            dw_dact_trace = torch.empty((M_dw, H_dwell, act_dim), dtype=torch.float32, device=device)
            dw_raw_hist_t = torch.empty((M_dw, H_dwell, obs_dim), dtype=torch.float32, device=device)
            dw_act_hist_t = torch.empty((M_dw, H_dwell, act_dim), dtype=torch.float32, device=device)
            max_pain_dw = torch.zeros(M_dw, device=device)
            prev_a_dw = dw_sact.to(device)

            mid_tau = H_dwell // 2
            mid_qpos = None
            mid_qvel = None
            mid_sact = None
            mid_z = None
            mid_osym = None

            for tau in range(H_dwell):
                o_sym = _symlog_norm(obs_dw[:M_dw], rms_m, rms_s)
                with torch.no_grad():
                    h_dw, z_dw = brain.step_belief(h_dw, o_sym, prev_a_dw)
                    res_a = brain.stabilizer(z_dw, dw_tz) + exp_delta
                    a_dw = torch.clamp(dw_hold + res_a, -1.0, 1.0)
                dw_z_trace[:, tau] = z_dw
                dw_dact_trace[:, tau] = a_dw - dw_hold

                full_act = env._neutral_action.unsqueeze(0).expand(N, act_dim).clone()
                full_act[:M_dw] = a_dw
                obs_dw, pain_dw, _ = env.step(full_act)
                total_sim_steps += M_dw
                max_pain_dw = torch.maximum(max_pain_dw, pain_dw[:M_dw])
                prev_a_dw = a_dw

                dw_raw_hist_t[:, tau] = obs_dw[:M_dw]
                dw_act_hist_t[:, tau] = a_dw

                if tau == mid_tau:
                    mid_qpos = env.qpos[:M_dw].detach().cpu()
                    mid_qvel = env.qvel[:M_dw].detach().cpu()
                    mid_sact = env.smoothed_action[:M_dw].detach().cpu()
                    mid_osym = _symlog_norm(obs_dw[:M_dw], rms_m, rms_s)
                    with torch.no_grad():
                        _, mid_z = brain.step_belief(h_dw, mid_osym, prev_a_dw)
                    mid_om = env.get_observer_metrics()
                    mid_obs_metrics = {
                        k: v[:M_dw].detach().cpu().numpy() for k, v in mid_om.items()
                    }

            o_end_sym = _symlog_norm(obs_dw[:M_dw], rms_m, rms_s)
            with torch.no_grad():
                _, z_end = brain.step_belief(h_dw, o_end_sym, prev_a_dw)
                ref_z_list, ref_o_list = [], []
                for c_i in range(C_n):
                    dsl = slice(c_i * K_ver, c_i * K_ver + n_det_dw)
                    rz = F.layer_norm(mid_z[dsl].mean(dim=0, keepdim=True), (args.d_model,))
                    ro = mid_osym[dsl].mean(dim=0, keepdim=True)
                    ref_z_list.append(rz.expand(K_ver, -1))
                    ref_o_list.append(ro.expand(K_ver, -1))
                ref_z_all = torch.cat(ref_z_list, dim=0)
                ref_o_all = torch.cat(ref_o_list, dim=0)

                d_ego_end = brain.ego_obs_distance_paired(o_end_sym, ref_o_all)
                d_q_end = torch.maximum(brain.q_critic(z_end, ref_z_all), brain.q_critic(ref_z_all, z_end))
                d_end = (1.0 - alpha_q) * d_ego_end + alpha_q * torch.clamp(d_q_end, max=35.0)
                stayed = (d_end <= args.r_cap * 1.25) & (max_pain_dw < 8.0)

            admitted_edges_to_verify: list[tuple[int, int, int, dict[str, Any]]] = []
            dynamic_cands: list[dict[str, Any]] = []

            for c_i, cand in enumerate(new_candidates):
                sl = slice(c_i * K_ver, (c_i + 1) * K_ver)
                det_sl = slice(c_i * K_ver, c_i * K_ver + n_det_dw)
                p_stay = float(stayed[det_sl].float().mean().item())
                any_stayed = stayed[sl]

                rep_w = c_i * K_ver
                set_z = ref_z_all[rep_w : rep_w + 1]
                set_o = ref_o_all[rep_w : rep_w + 1]
                with torch.no_grad():
                    _, cur_fz, cur_fo = atlas.node_tensors(device, funnels_only=True)
                    d_set_hyb = float(
                        brain.hybrid_sym_distance_matrix(set_z, set_o, cur_fz, cur_fo, alpha_q).min().item()
                    )
                    d_set_exaff = float(brain.ego_obs_distance_matrix(set_o, cur_fo).min().item())

                if int(any_stayed.sum().item()) >= 3 and d_set_hyb >= args.r_cap * 0.90:
                    good_idx = torch.where(any_stayed)[0] + c_i * K_ver
                    pick_g = good_idx[:4]
                    stab_demos.append(
                        (
                            dw_z_trace[pick_g].detach(),
                            set_z.expand(len(pick_g), -1).detach(),
                            dw_dact_trace[pick_g].detach(),
                        )
                    )
                    if len(stab_demos) > 96:
                        stab_demos.pop(0)

                if p_stay >= args.p_stay_min and d_set_hyb >= args.r_cap * 0.95 and d_set_exaff >= args.r_cap * 0.72:
                    surv_det = torch.where(stayed[det_sl])[0]
                    w_rep = int(surv_det[0].item()) + c_i * K_ver if len(surv_det) > 0 else rep_w
                    oh_set = dw_raw_hist_t[w_rep, mid_tau + 1 - L_hist : mid_tau + 1].detach().cpu()
                    ah_set = dw_act_hist_t[w_rep, mid_tau + 1 - L_hist : mid_tau + 1].detach().cpu()
                    set_obs_info = {
                        "top_z": float(mid_obs_metrics["top_z"][w_rep]),
                        "root_z": float(mid_obs_metrics["root_z"][w_rep]),
                        "speed": float(mid_obs_metrics["speed"][w_rep]),
                        "ang_speed": float(mid_obs_metrics["ang_speed"][w_rep]),
                        "active_contacts": float(mid_obs_metrics["active_contacts"][w_rep]),
                        "ext_obj_disp": float(mid_obs_metrics["ext_obj_disp"][w_rep]),
                        "grav_dir": mid_obs_metrics["grav_dir"][w_rep].tolist(),
                    }
                    nid = atlas.add_node(
                        kind="funnel",
                        z=set_z.squeeze(0),
                        obs_sym=set_o.squeeze(0),
                        hold_act=cand["hold_act"].cpu(),
                        obs_hist=oh_set,
                        act_hist=ah_set,
                        snap_qpos=mid_qpos[w_rep],
                        snap_qvel=mid_qvel[w_rep],
                        snap_act=mid_sact[w_rep],
                        p_stay=p_stay,
                        observer=set_obs_info,
                        discovered_wave=wave,
                    )
                    admitted_edges_to_verify.append((cand["parent_id"], nid, -1, cand))
                elif cand["dist_novel"] >= args.r_cap * 1.30:
                    dynamic_cands.append(cand)

            # Test Hub-Returnability for extreme Dynamic Landmarks (`cand -> nearest stabilized funnel hub`)!
            if dynamic_cands and len(atlas.funnel_ids) >= 1:
                D_n = min(len(dynamic_cands), max_batch_cands)
                dynamic_cands = dynamic_cands[:D_n]
                M_rc = D_n * K_ver
                wids_rc = torch.arange(M_rc, device=device)

                _, f_z_all, f_o_all = atlas.node_tensors(device, funnels_only=True)
                f_id_list = atlas.funnel_ids
                # Pick best recovery target funnel for each dynamic candidate (nearest high-empowerment funnel)
                rec_targets: list[int] = []
                for dc in dynamic_cands:
                    with torch.no_grad():
                        d_to_f = brain.q_critic(dc["z"].unsqueeze(0).expand(len(f_id_list), -1), f_z_all)
                        emp_t = torch.tensor([atlas.nodes[fid]["empowerment"] for fid in f_id_list], device=device)
                        score_f = -d_to_f + 0.35 * emp_t
                        best_f = f_id_list[int(torch.argmax(score_f).item())]
                        rec_targets.append(best_f)

                rc_qpos = torch.stack([dc["snap_qpos"] for dc in dynamic_cands for _ in range(K_ver)], dim=0)
                rc_qvel = torch.stack([dc["snap_qvel"] for dc in dynamic_cands for _ in range(K_ver)], dim=0)
                rc_sact = torch.stack([dc["snap_act"] for dc in dynamic_cands for _ in range(K_ver)], dim=0)
                rc_hold = torch.stack([atlas.nodes[rt]["hold_act"] for rt in rec_targets for _ in range(K_ver)], dim=0).to(device)
                rc_tz = torch.stack([atlas.nodes[rt]["z"] for rt in rec_targets for _ in range(K_ver)], dim=0).to(device)
                rc_to = torch.stack([atlas.nodes[rt]["obs_sym"] for rt in rec_targets for _ in range(K_ver)], dim=0).to(device)
                rc_oh = np.stack([dc["obs_hist"].numpy() for dc in dynamic_cands for _ in range(K_ver)], axis=0)
                rc_ah = torch.stack([dc["act_hist"] for dc in dynamic_cands for _ in range(K_ver)], dim=0).to(device)

                obs_rc = env.branch_from_snapshots(wids_rc, rc_qpos, rc_qvel, rc_sact, q_jitter=0.015, v_jitter=0.025)
                with torch.no_grad():
                    ohn_r = obs_rms.normalize(rc_oh.reshape(-1, obs_dim)).reshape(M_rc, L_hist, obs_dim)
                    _, hwr = brain.gru(
                        brain.slot_encoder(
                            torch.cat([symlog(torch.as_tensor(ohn_r, dtype=torch.float32, device=device)), rc_ah], dim=-1)
                        )
                    )
                    h_rc = hwr.squeeze(0)

                H_rec = 22
                landed = torch.zeros(M_rc, dtype=torch.bool, device=device)
                max_pain_rc = torch.zeros(M_rc, device=device)
                rec_qpos_rep = np.empty((D_n, H_rec, env.nq), dtype=np.float32)
                prev_a_rc = rc_sact.to(device)

                for tau in range(H_rec):
                    o_sym = _symlog_norm(obs_rc[:M_rc], rms_m, rms_s)
                    with torch.no_grad():
                        h_rc, z_rc = brain.step_belief(h_rc, o_sym, prev_a_rc)
                        a_tr, _ = brain.transit_actor(z_rc, rc_tz)
                        a_st = torch.clamp(rc_hold + brain.stabilizer(z_rc, rc_tz), -1.0, 1.0)
                        w_st = float(tau / max(1, H_rec - 1))
                        a_rc = torch.clamp((1.0 - w_st) * a_tr + w_st * a_st, -1.0, 1.0)

                    full_act = env._neutral_action.unsqueeze(0).expand(N, act_dim).clone()
                    full_act[:M_rc] = a_rc
                    obs_rc, pain_rc, _ = env.step(full_act)
                    total_sim_steps += M_rc
                    max_pain_rc = torch.maximum(max_pain_rc, pain_rc[:M_rc])
                    for d_i in range(D_n):
                        rec_qpos_rep[d_i, tau] = env.qpos[d_i * K_ver].detach().cpu().numpy()

                    if tau >= 8:
                        o_n2 = _symlog_norm(obs_rc[:M_rc], rms_m, rms_s)
                        de = brain.ego_obs_distance_paired(o_n2, rc_to)
                        dq = torch.maximum(brain.q_critic(z_rc, rc_tz), brain.q_critic(rc_tz, z_rc))
                        dh = (1.0 - alpha_q) * de + alpha_q * torch.clamp(dq, max=35.0)
                        landed = landed | ((dh <= args.r_cap * 1.20) & (max_pain_rc < 8.0))
                    prev_a_rc = a_rc

                for d_i, dc in enumerate(dynamic_cands):
                    sl = slice(d_i * K_ver, (d_i + 1) * K_ver)
                    p_rec = float(landed[sl].float().mean().item())
                    if p_rec >= args.p_min:
                        did = atlas.add_node(
                            kind="dynamic",
                            z=dc["z"],
                            obs_sym=dc["obs_sym"],
                            hold_act=dc["hold_act"],
                            obs_hist=dc["obs_hist"],
                            act_hist=dc["act_hist"],
                            snap_qpos=dc["snap_qpos"],
                            snap_qvel=dc["snap_qvel"],
                            snap_act=dc["snap_act"],
                            p_stay=0.0,
                            observer=dc["observer"],
                            discovered_wave=wave,
                        )
                        full_q = np.concatenate([dc["traj_qpos"], rec_qpos_rep[d_i]], axis=0)
                        # Verify end-to-end noisy excursion `(parent -> did -> rec_target)`!
                        dc_copy = dict(dc)
                        dc_copy["traj_qpos"] = full_q
                        dc_copy["rec_target"] = rec_targets[d_i]
                        admitted_edges_to_verify.append((dc["parent_id"], rec_targets[d_i], did, dc_copy))

            # Batch-Verify Incoming Edges (`p_skill` under noise vs `p_rand` random baseline -> Virtuosity!)
            if admitted_edges_to_verify:
                E_n = min(len(admitted_edges_to_verify), max(1, N // (2 * K_ver)))
                sub_edges = admitted_edges_to_verify[:E_n]
                # Each edge gets K_ver skilled worlds + K_ver random baseline worlds = 2 * K_ver worlds!
                W_per = 2 * K_ver
                M_ev = E_n * W_per
                wids_ev = torch.arange(M_ev, device=device)

                ev_qpos, ev_qvel, ev_sact, ev_oh, ev_ah = [], [], [], [], []
                ev_dst_z, ev_dst_o, ev_dst_hold = [], [], []
                ev_dyn_z, ev_dyn_o, has_dyn_mask = [], [], []
                max_h_ev = max(item[3]["horizon"] + (18 if item[2] >= 0 else 14) for item in sub_edges)

                spline_batch = torch.zeros((M_ev, max_h_ev, act_dim), device=device)
                is_rand_mask = torch.zeros(M_ev, dtype=torch.bool, device=device)
                rand_splines = knots_to_horizon(
                    torch.empty((M_ev, args.n_knots, act_dim), device=device).uniform_(-1.0, 1.0), max_h_ev
                )

                for e_i, (u_id, v_id, d_id, cd) in enumerate(sub_edges):
                    un = atlas.nodes[u_id]
                    vn = atlas.nodes[v_id]
                    dn = atlas.nodes[d_id] if d_id >= 0 else vn
                    sp_h = knots_to_horizon(cd["knots"].unsqueeze(0).to(device), cd["horizon"]).squeeze(0)
                    for k_i in range(W_per):
                        w_flat = e_i * W_per + k_i
                        ev_qpos.append(un["snap_qpos"])
                        ev_qvel.append(un["snap_qvel"])
                        ev_sact.append(un["snap_act"])
                        ev_oh.append(un["obs_hist"].numpy())
                        ev_ah.append(un["act_hist"])
                        ev_dst_z.append(vn["z"])
                        ev_dst_o.append(vn["obs_sym"])
                        ev_dst_hold.append(vn["hold_act"])
                        ev_dyn_z.append(dn["z"])
                        ev_dyn_o.append(dn["obs_sym"])
                        has_dyn_mask.append(d_id >= 0)
                        if k_i >= K_ver:
                            is_rand_mask[w_flat] = True
                            spline_batch[w_flat] = rand_splines[w_flat]
                        else:
                            L_sp = sp_h.shape[0]
                            spline_batch[w_flat, :L_sp] = sp_h
                            spline_batch[w_flat, L_sp:] = vn["hold_act"].to(device)

                obs_ev = env.branch_from_snapshots(
                    wids_ev,
                    torch.stack(ev_qpos, 0),
                    torch.stack(ev_qvel, 0),
                    torch.stack(ev_sact, 0),
                    q_jitter=0.015,
                    v_jitter=0.02,
                )
                ev_dst_z_t = torch.stack(ev_dst_z, 0).to(device)
                ev_dst_o_t = torch.stack(ev_dst_o, 0).to(device)
                ev_dst_hold_t = torch.stack(ev_dst_hold, 0).to(device)
                ev_dyn_z_t = torch.stack(ev_dyn_z, 0).to(device)
                ev_dyn_o_t = torch.stack(ev_dyn_o, 0).to(device)
                has_dyn_t = torch.tensor(has_dyn_mask, dtype=torch.bool, device=device)

                with torch.no_grad():
                    ohn_e = obs_rms.normalize(np.stack(ev_oh, 0).reshape(-1, obs_dim)).reshape(M_ev, L_hist, obs_dim)
                    _, hwe = brain.gru(
                        brain.slot_encoder(
                            torch.cat(
                                [
                                    symlog(torch.as_tensor(ohn_e, dtype=torch.float32, device=device)),
                                    torch.stack(ev_ah, 0).to(device),
                                ],
                                dim=-1,
                            )
                        )
                    )
                    h_ev = hwe.squeeze(0)

                hit_dyn = ~has_dyn_t
                hit_dst = torch.zeros(M_ev, dtype=torch.bool, device=device)
                first_hit_t = torch.full((M_ev,), float(max_h_ev), device=device)
                ev_z_trace = torch.empty((M_ev, max_h_ev, args.d_model), device=device)
                ev_a_trace = torch.empty((M_ev, max_h_ev, act_dim), device=device)
                max_pain_ev = torch.zeros(M_ev, device=device)
                prev_a_ev = torch.stack(ev_sact, 0).to(device)

                for tau in range(max_h_ev):
                    o_sym = _symlog_norm(obs_ev[:M_ev], rms_m, rms_s)
                    with torch.no_grad():
                        h_ev, z_ev = brain.step_belief(h_ev, o_sym, prev_a_ev)
                        base_a = spline_batch[:, tau]
                        fb_a = brain.stabilizer(z_ev, ev_dst_z_t)
                        tr_a, _ = brain.transit_actor(z_ev, ev_dst_z_t)
                        skilled_a = torch.where(
                            (has_dyn_t & hit_dyn).unsqueeze(-1),
                            torch.clamp(0.55 * tr_a + 0.45 * (ev_dst_hold_t + fb_a), -1.0, 1.0),
                            torch.clamp(base_a + 0.6 * fb_a, -1.0, 1.0),
                        )
                        a_ev = torch.where(is_rand_mask.unsqueeze(-1), base_a, skilled_a)

                    ev_z_trace[:, tau] = z_ev
                    ev_a_trace[:, tau] = a_ev
                    full_act = env._neutral_action.unsqueeze(0).expand(N, act_dim).clone()
                    full_act[:M_ev] = a_ev
                    obs_ev, pain_ev, _ = env.step(full_act)
                    total_sim_steps += M_ev
                    max_pain_ev = torch.maximum(max_pain_ev, pain_ev[:M_ev])

                    o_n2 = _symlog_norm(obs_ev[:M_ev], rms_m, rms_s)
                    if bool(has_dyn_t.any()):
                        ded = brain.ego_obs_distance_paired(o_n2, ev_dyn_o_t)
                        hit_dyn = hit_dyn | (ded <= args.r_cap * 1.40)

                    dev = brain.ego_obs_distance_paired(o_n2, ev_dst_o_t)
                    dqv = torch.maximum(brain.q_critic(z_ev, ev_dst_z_t), brain.q_critic(ev_dst_z_t, z_ev))
                    dhv = (1.0 - alpha_q) * dev + alpha_q * torch.clamp(dqv, max=35.0)
                    just_hit = hit_dyn & (dhv <= args.r_cap * 1.25) & (max_pain_ev < 8.5)
                    first_hit_t = torch.where(just_hit & (~hit_dst), torch.full_like(first_hit_t, float(tau + 1)), first_hit_t)
                    hit_dst = hit_dst | just_hit
                    prev_a_ev = a_ev

                for e_i, (u_id, v_id, d_id, cd) in enumerate(sub_edges):
                    sk_sl = slice(e_i * W_per, e_i * W_per + K_ver)
                    rn_sl = slice(e_i * W_per + K_ver, (e_i + 1) * W_per)
                    p_sk = float(hit_dst[sk_sl].float().mean().item())
                    p_rn = float(hit_dst[rn_sl].float().mean().item())
                    t_m = float(first_hit_t[sk_sl].mean().item())
                    if p_sk >= args.p_min * 0.85:
                        atlas.add_or_update_edge(
                            src=u_id,
                            dst=v_id,
                            via_dyn=d_id,
                            knots=cd["knots"],
                            horizon=cd["horizon"],
                            p_skill=p_sk,
                            p_rand=p_rn,
                            t_mean=t_m,
                            traj_qpos=cd["traj_qpos"],
                        )
                        # Record verified skilled trajectories for `transit_actor` distillation!
                        succ_w = torch.where(hit_dst[sk_sl])[0] + e_i * W_per
                        if len(succ_w) >= 2 and d_id < 0:
                            pick_s = succ_w[:3]
                            L_tr = min(max_h_ev, cd["horizon"])
                            transit_demos.append(
                                (
                                    ev_z_trace[pick_s, :L_tr].detach(),
                                    atlas.nodes[v_id]["z"].to(device).unsqueeze(0).expand(len(pick_s), -1).detach(),
                                    ev_a_trace[pick_s, :L_tr].detach(),
                                )
                            )
                            if len(transit_demos) > 128:
                                transit_demos.pop(0)

        # ==================================================================
        # STAGE C: Closed-Loop Controller Distillation & All-Pairs Shortcuts
        # ==================================================================
        if transit_demos or stab_demos:
            for _ in range(6):
                c_loss = torch.zeros((), device=device)
                if stab_demos:
                    s_picks = random.sample(stab_demos, k=min(12, len(stab_demos)))
                    sz = torch.cat([x[0] for x in s_picks], dim=0)  # (B_s, T_s, D)
                    sg = torch.cat([x[1] for x in s_picks], dim=0).unsqueeze(1).expand_as(sz)
                    sa = torch.cat([x[2] for x in s_picks], dim=0)
                    pred_da = brain.stabilizer(sz, sg)
                    c_loss = c_loss + F.mse_loss(pred_da, torch.clamp(sa, -0.45, 0.45))
                if transit_demos:
                    t_picks = random.sample(transit_demos, k=min(12, len(transit_demos)))
                    # Sample 8 steps per demo for uniform batch tensor
                    tz_l, tg_l, ta_l = [], [], []
                    for dz_i, dg_i, da_i in t_picks:
                        T_i = dz_i.shape[1]
                        t_idx = torch.randint(0, T_i, (min(8, T_i),), device=device)
                        tz_l.append(dz_i[:, t_idx].reshape(-1, args.d_model))
                        tg_l.append(dg_i.unsqueeze(1).expand(-1, len(t_idx), -1).reshape(-1, args.d_model))
                        ta_l.append(da_i[:, t_idx].reshape(-1, act_dim))
                    tz = torch.cat(tz_l, dim=0)
                    tg = torch.cat(tg_l, dim=0)
                    ta = torch.cat(ta_l, dim=0)
                    mean_a, _ = brain.transit_actor(tz, tg)
                    c_loss = c_loss + F.mse_loss(mean_a, ta)
                ctrl_opt.zero_grad()
                c_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(brain.transit_actor.parameters()) + list(brain.stabilizer.parameters()), 3.0
                )
                ctrl_opt.step()

        # Probe direct closed-loop 1-hop shortcuts `(u -> w)` every 2 waves once >= 4 funnels exist!
        f_ids = atlas.funnel_ids
        if wave % 2 == 0 and len(f_ids) >= 4 and transit_demos:
            _, f_z_mat, _ = atlas.node_tensors(device, funnels_only=True)
            with torch.no_grad():
                dq_mat = brain.q_critic.pairwise_matrix(f_z_mat, f_z_mat).cpu().numpy()
            cand_pairs: list[tuple[float, int, int]] = []
            for ia, ua in enumerate(f_ids):
                for ib, wb in enumerate(f_ids):
                    if ua == wb or (ua, wb, -1) in atlas.edges:
                        continue
                    cur_g_dist = atlas.dist_matrix[ua, wb] if ua < len(atlas.dist_matrix) and wb < len(atlas.dist_matrix) else 1e6
                    pred_d = float(dq_mat[ia, ib])
                    if pred_d < min(24.0, cur_g_dist * 0.78):
                        cand_pairs.append((cur_g_dist - pred_d, ua, wb))
            cand_pairs.sort(reverse=True)
            S_n = min(len(cand_pairs), max(1, N // (2 * K_ver)))
            if S_n > 0:
                chosen_sc = cand_pairs[:S_n]
                W_per = 2 * K_ver
                M_sc = S_n * W_per
                wids_sc = torch.arange(M_sc, device=device)
                sc_qpos, sc_qvel, sc_sact, sc_oh, sc_ah = [], [], [], [], []
                sc_tz, sc_to, sc_hold = [], [], []
                is_rand_sc = torch.zeros(M_sc, dtype=torch.bool, device=device)
                H_sc = 22
                rand_sc_acts = knots_to_horizon(
                    torch.empty((M_sc, args.n_knots, act_dim), device=device).uniform_(-1.0, 1.0), H_sc
                )
                for s_i, (_, ua, wb) in enumerate(chosen_sc):
                    un, wn = atlas.nodes[ua], atlas.nodes[wb]
                    for k_i in range(W_per):
                        sc_qpos.append(un["snap_qpos"])
                        sc_qvel.append(un["snap_qvel"])
                        sc_sact.append(un["snap_act"])
                        sc_oh.append(un["obs_hist"].numpy())
                        sc_ah.append(un["act_hist"])
                        sc_tz.append(wn["z"])
                        sc_to.append(wn["obs_sym"])
                        sc_hold.append(wn["hold_act"])
                        if k_i >= K_ver:
                            is_rand_sc[s_i * W_per + k_i] = True

                obs_sc = env.branch_from_snapshots(
                    wids_sc,
                    torch.stack(sc_qpos, 0),
                    torch.stack(sc_qvel, 0),
                    torch.stack(sc_sact, 0),
                    q_jitter=0.015,
                    v_jitter=0.02,
                )
                sc_tz_t = torch.stack(sc_tz, 0).to(device)
                sc_to_t = torch.stack(sc_to, 0).to(device)
                sc_hold_t = torch.stack(sc_hold, 0).to(device)
                with torch.no_grad():
                    ohn_s = obs_rms.normalize(np.stack(sc_oh, 0).reshape(-1, obs_dim)).reshape(M_sc, L_hist, obs_dim)
                    _, hws = brain.gru(
                        brain.slot_encoder(
                            torch.cat(
                                [
                                    symlog(torch.as_tensor(ohn_s, dtype=torch.float32, device=device)),
                                    torch.stack(sc_ah, 0).to(device),
                                ],
                                dim=-1,
                            )
                        )
                    )
                    h_sc = hws.squeeze(0)

                hit_sc = torch.zeros(M_sc, dtype=torch.bool, device=device)
                first_t_sc = torch.full((M_sc,), float(H_sc), device=device)
                rep_q_sc = np.empty((S_n, H_sc, env.nq), dtype=np.float32)
                prev_a_sc = torch.stack(sc_sact, 0).to(device)

                for tau in range(H_sc):
                    o_sym = _symlog_norm(obs_sc[:M_sc], rms_m, rms_s)
                    with torch.no_grad():
                        h_sc, z_sc = brain.step_belief(h_sc, o_sym, prev_a_sc)
                        tr_a, _ = brain.transit_actor(z_sc, sc_tz_t)
                        st_a = torch.clamp(sc_hold_t + brain.stabilizer(z_sc, sc_tz_t), -1.0, 1.0)
                        d_now = brain.q_critic(z_sc, sc_tz_t)
                        near_m = (d_now <= args.r_cap * 1.6).unsqueeze(-1)
                        cl_a = torch.where(near_m, st_a, tr_a)
                        a_sc = torch.where(is_rand_sc.unsqueeze(-1), rand_sc_acts[:, tau], cl_a)

                    full_act = env._neutral_action.unsqueeze(0).expand(N, act_dim).clone()
                    full_act[:M_sc] = a_sc
                    obs_sc, pain_sc, _ = env.step(full_act)
                    total_sim_steps += M_sc
                    for s_i in range(S_n):
                        rep_q_sc[s_i, tau] = env.qpos[s_i * W_per].detach().cpu().numpy()

                    o_n2 = _symlog_norm(obs_sc[:M_sc], rms_m, rms_s)
                    des = brain.ego_obs_distance_paired(o_n2, sc_to_t)
                    dqs = torch.maximum(brain.q_critic(z_sc, sc_tz_t), brain.q_critic(sc_tz_t, z_sc))
                    dhs = (1.0 - alpha_q) * des + alpha_q * torch.clamp(dqs, max=35.0)
                    jh = (dhs <= args.r_cap * 1.20) & (pain_sc[:M_sc] < 8.0)
                    first_t_sc = torch.where(jh & (~hit_sc), torch.full_like(first_t_sc, float(tau + 1)), first_t_sc)
                    hit_sc = hit_sc | jh
                    prev_a_sc = a_sc

                for s_i, (_, ua, wb) in enumerate(chosen_sc):
                    sk_sl = slice(s_i * W_per, s_i * W_per + K_ver)
                    rn_sl = slice(s_i * W_per + K_ver, (s_i + 1) * W_per)
                    psk = float(hit_sc[sk_sl].float().mean().item())
                    prn = float(hit_sc[rn_sl].float().mean().item())
                    tm = float(first_t_sc[sk_sl].mean().item())
                    if psk >= args.p_min:
                        atlas.add_or_update_edge(
                            src=ua,
                            dst=wb,
                            via_dyn=-1,
                            knots=None,  # Pure closed-loop `transit_actor + stabilizer` shortcut!
                            horizon=int(round(tm)) + 2,
                            p_skill=psk,
                            p_rand=prn,
                            t_mean=tm,
                            traj_qpos=rep_q_sc[s_i, : max(2, int(round(tm)))],
                        )

        # ==================================================================
        # STAGE D: Direct GPU Monte-Carlo Empowerment Probe + HNSW Pyramid
        # ==================================================================
        K_emp = 16
        H_emp = 18
        need_emp = [
            fid
            for fid in atlas.funnel_ids
            if atlas.nodes[fid].get("mc_probed_wave", -1) < (4 if wave >= 4 else 0)
        ]
        if need_emp:
            B_emp = min(len(need_emp), max(1, N // K_emp))
            probe_fids = need_emp[:B_emp]
            M_emp = B_emp * K_emp
            wids_emp = torch.arange(M_emp, device=device)

            # Fixed deterministic 16-option probing bank (0=hold, 1=passive relax, 2..15=diverse open-loop options)
            g_rng = torch.Generator(device=device)
            g_rng.manual_seed(777)
            opt_knots = 2.0 * torch.rand((K_emp, 3, act_dim), generator=g_rng, device=device) - 1.0
            opt_seq = knots_to_horizon(opt_knots, H_emp)  # (16, H_emp, A)

            emp_qpos = torch.stack([atlas.nodes[fid]["snap_qpos"] for fid in probe_fids for _ in range(K_emp)], dim=0)
            emp_qvel = torch.stack([atlas.nodes[fid]["snap_qvel"] for fid in probe_fids for _ in range(K_emp)], dim=0)
            emp_sact = torch.stack([atlas.nodes[fid]["snap_act"] for fid in probe_fids for _ in range(K_emp)], dim=0)
            emp_hold = torch.stack([atlas.nodes[fid]["hold_act"] for fid in probe_fids for _ in range(K_emp)], dim=0).to(device)
            emp_tz = torch.stack([atlas.nodes[fid]["z"] for fid in probe_fids for _ in range(K_emp)], dim=0).to(device)
            emp_oh = torch.stack([atlas.nodes[fid]["obs_hist"] for fid in probe_fids for _ in range(K_emp)], dim=0).to(device)
            emp_ah = torch.stack([atlas.nodes[fid]["act_hist"] for fid in probe_fids for _ in range(K_emp)], dim=0).to(device)

            obs_em = env.branch_from_snapshots(wids_emp, emp_qpos, emp_qvel, emp_sact, q_jitter=0.0, v_jitter=0.0)
            with torch.no_grad():
                _, hw_em = brain.gru(
                    brain.slot_encoder(torch.cat([_symlog_norm(emp_oh, rms_m.unsqueeze(1), rms_s.unsqueeze(1)), emp_ah], dim=-1))
                )
                h_em = hw_em.squeeze(0)

            opt_tiled = opt_seq.unsqueeze(0).expand(B_emp, -1, -1, -1).reshape(M_emp, H_emp, act_dim)
            is_hold_m = torch.zeros(M_emp, dtype=torch.bool, device=device)
            is_relax_m = torch.zeros(M_emp, dtype=torch.bool, device=device)
            is_hold_m[0::K_emp] = True
            is_relax_m[1::K_emp] = True
            neut_em = env._neutral_action.unsqueeze(0).expand(M_emp, -1)
            prev_a_em = emp_sact.to(device)

            for tau in range(H_emp):
                o_sym_em = _symlog_norm(obs_em[:M_emp], rms_m, rms_s)
                with torch.no_grad():
                    h_em, z_em = brain.step_belief(h_em, o_sym_em, prev_a_em)
                    a_hold_em = torch.clamp(emp_hold + brain.stabilizer(z_em, emp_tz), -1.0, 1.0)
                    a_em = torch.where(
                        is_hold_m.unsqueeze(-1),
                        a_hold_em,
                        torch.where(is_relax_m.unsqueeze(-1), neut_em, opt_tiled[:, tau]),
                    )
                full_act = env._neutral_action.unsqueeze(0).expand(N, act_dim).clone()
                full_act[:M_emp] = a_em
                obs_em, _, _ = env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
                total_sim_steps += M_emp
                prev_a_em = a_em

            with torch.no_grad():
                o_end_em = _symlog_norm(obs_em[:M_emp], rms_m, rms_s).reshape(B_emp, K_emp, obs_dim)
                for b_i, fid in enumerate(probe_fids):
                    o_b = o_end_em[b_i]  # (16, D_o)
                    pot_d = float(brain.ego_obs_distance_paired(o_b[0:1], o_b[1:2]).item())
                    # Pairwise exafferent future spread across active options {0, 2..15}
                    act_opts = torch.cat([o_b[0:1], o_b[2:]], dim=0)  # (15, D_o)
                    pw_mat = brain.ego_obs_distance_matrix(act_opts, act_opts)
                    spread = float(pw_mat.sum().item() / max(1, 15 * 14))
                    atlas.nodes[fid]["mc_pot_drift"] = pot_d
                    atlas.nodes[fid]["mc_option_spread"] = spread
                    atlas.nodes[fid]["mc_probed_wave"] = int(wave)

        atlas.rebuild_empowerment_and_hnsw(brain, device, p_min_reliable=args.p_min * 0.85)

        f_nodes = [n for n in atlas.nodes if n["kind"] == "funnel"]
        top_hub = max(f_nodes, key=lambda n: n["empowerment"])
        all_top_z = max(n["observer"].get("top_z", 0.0) for n in atlas.nodes)
        max_virt = max((e["virtuosity"] for e in atlas.edges.values()), default=0.0)

        history["wave"].append(float(wave))
        history["funnels"].append(float(len(f_nodes)))
        history["dynamics"].append(float(len(atlas.dynamic_ids)))
        history["edges"].append(float(len(atlas.edges)))
        history["hnsw_levels"].append(float(len(atlas.hnsw_layers)))
        history["max_emp"].append(float(top_hub["empowerment"]))
        history["max_top_z"].append(float(all_top_z))
        history["top_hub_z"].append(float(top_hub["observer"].get("top_z", 0.0)))
        history["regimes"].append(float(len(discovered_regimes)))
        history["max_virtuosity"].append(float(max_virt))

        if wave % 4 == 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if wave % args.log_every == 0 or wave == 1 or wave == args.waves:
            elapsed = time.perf_counter() - start_time
            sps = int(total_sim_steps / max(elapsed, 1e-6))
            lvl_counts = [len(ly["hubs"]) for ly in atlas.hnsw_layers]
            print(
                f"wave {wave:3d}/{args.waves} ({elapsed:5.1f}s, {sps:7,d} step/s) | "
                f"funnels {len(f_nodes):3d} dyn {len(atlas.dynamic_ids):2d} edges {len(atlas.edges):4d} | "
                f"HNSW {lvl_counts} | topHub #{top_hub['id']}(E={top_hub['empowerment']:.1f}, z={top_hub['observer']['top_z']:.2f}m, "
                f"c={int(top_hub['observer']['active_contacts'])}) | maxZ {all_top_z:.2f}m virt {max_virt:.2f} reg {len(discovered_regimes)}"
            )

    ckpt_path = out_dir / "atlas.pt"
    ckpt = {
        "algo": "funnel_hnsw_atlas",
        "robot": args.robot,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "d_model": args.d_model,
        "motor_noise": args.motor_noise,
        "sensor_noise": args.sensor_noise,
        "r_cap": args.r_cap,
        "n_knots": args.n_knots,
        "waves": args.waves,
        "total_sim_steps": total_sim_steps,
        "discovered_regimes": [list(r) for r in discovered_regimes],
        "obs_rms": obs_rms.state_dict(),
        "brain": brain.state_dict(),
        "nodes": atlas.serializable_nodes(),
        "edges": atlas.serializable_edges(),
        "hnsw_layers": atlas.hnsw_layers,
        "dist_matrix": atlas.dist_matrix,
        "next_hop": atlas.next_hop,
        "history": history,
    }
    torch.save(ckpt, ckpt_path)
    save_atlas_plots(history, atlas, out_dir / "atlas_curves.png")

    elapsed = time.perf_counter() - start_time
    print(
        f"\nSaved Directed Funnel-HNSW Atlas to {ckpt_path} ({elapsed:.1f}s, {total_sim_steps:,} GPU steps) | "
        f"funnels={len(atlas.funnel_ids)} | dynamic_excursions={len(atlas.dynamic_ids)} | "
        f"verified_edges={len(atlas.edges)} | hnsw_layers={len(atlas.hnsw_layers)} | regimes={len(discovered_regimes)}"
    )
    return ckpt_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Program 1: Universal GPU Directed Funnel-HNSW Capabilities Atlas Builder")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "snake", "rover"], default="humanoid_open")
    p.add_argument("--num-envs", type=int, default=1024, help="Parallel CUDA MJWarp worlds")
    p.add_argument("--waves", type=int, default=60, help="Number of 4-stage GPU expansion & verification waves")
    p.add_argument("--burst-horizon", type=int, default=28, help="Steps per Stage-A frontier burst (1.12s)")
    p.add_argument("--n-knots", type=int, default=4, help="Control spline knots per edge primitive")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--r-cap", type=float, default=2.45, help="Layer-0 funnel capture radius in hybrid steps")
    p.add_argument("--p-stay-min", type=float, default=0.65, help="Min noisy 1.0s dwell survival for funnel hub")
    p.add_argument("--p-min", type=float, default=0.65, help="Min noisy closed-loop arrival rate for verified edge")
    p.add_argument("--motor-noise", type=float, default=0.03, help="Closed-loop motor perturbation std")
    p.add_argument("--sensor-noise", type=float, default=0.02, help="Closed-loop sensor noise scale")
    p.add_argument("--max-nodes", type=int, default=320, help="Soft Layer-0 node budget before radius tightening")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save-dir", type=str, default="atlas_humanoid_open")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    build_atlas(parse_args())
