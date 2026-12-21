"""Immortal Adaptive-Depth Recursive Predict-and-Shout Explorer (`immortal_shout.py`).

100% general, morphology- and world-agnostic single-life ("immortal", zero-reset) autonomous
discovery system:
  1. Level-0 Factorized Cross-Channel Slot Predictor: treats every scalar sensor & motor
     channel as a generic token attended by causal slots ("anything can predict anything"),
     updating a contractive LayerNorm-bounded belief state z^(0)_t (never drifts over millions
     of continuous steps) with K-ensemble multi-step latent + observation-delta overshooting.
     Predictable channels go silent (shout = 0); unexpected nonlinear events emit shouts.
  2. Adaptive-Depth Recursive Shout Hierarchy (Level 1 .. L(t)): uniform `RecursiveShoutLevel`
     blocks clock event-driven ticks on lower-level shouts (plus a "no-shout" silence heartbeat)
     to predict lower shouts/states recursively — stretching their physical timescale as lower
     levels master routine physics and dynamically spawning new hierarchy levels L -> L+1 during
     the robot's lifetime whenever top-level shouts retain unresolved structure.
  3. Precursor-Indexed Episodic Flashback Memory: snapshots `[precursor -> action -> outcome]`
     around impressive shouts; live latent similarity flashes back stored breakthrough trajectories
     into planning and refreshes local world-model updates just-in-time.
  4. Quasimetric Temporal Control Distance d_tau(z_A, z_B) + 100% Imagination-Trained Closed-Loop
     Goal Policy: collapses trivial floor-velocity permutations, bridges non-convex multi-second
     posture transitions without cosine local minima, and marks states "covered" once both
     predictable (low ensemble shout) AND reachable in imagination — dedicating 100% of real-world
     steps to unknown frontier coverage and boredom-driven self-unstucking.
  5. Exact VM-Style Hibernation Snapshots: saves full MuJoCo physics (`mjSTATE_FULLPHYSICS`),
     all grown levels, live mental states, stream + flashback memories, and optimizer states so
     `--resume` continues mid-motion with zero perceived reset.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import random
import signal
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from blind_env import BlindRobotEnv
from open_ended_mpc import MovementMuseum, knots_to_horizon, sample_sparse_causal_mask, symlog
from train import EnsembleLinear, RunningMeanStd


# ----------------------------------------------------------------------
# External Scientific Observer Physical Coverage Gauge (NEVER seen by agent!)
# ----------------------------------------------------------------------

def observer_regime_key(obs_info: dict[str, Any]) -> tuple[int, int, int, int]:
    """Quantize true physical state into a discrete regime voxel for external coverage evaluation."""
    g = np.asarray(obs_info.get("grav_dir", [0.0, 0.0, -1.0]), dtype=np.float32)
    # 14-cell orientation partition on unit sphere: 6 dominant axis poles + 8 octants
    ax = int(np.argmax(np.abs(g)))
    pole = ax * 2 + (1 if g[ax] >= 0 else 0)  # 0..5
    octant = (4 if g[0] >= 0 else 0) + (2 if g[1] >= 0 else 0) + (1 if g[2] >= 0 else 0)
    orient_bin = pole if float(np.max(np.abs(g))) > 0.78 else (6 + octant)

    top_z = float(obs_info.get("top_z", 0.0))
    height_bin = int(np.clip(math.floor(top_z / 0.10), 0, 14))

    c = int(obs_info.get("active_contacts", 0))
    if c <= 4:
        contact_bin = c  # 0 (airborne), 1 (1-pt), 2 (2-pt), 3 (tripod), 4 (quadruped) tracked individually!
    elif c <= 7:
        contact_bin = 5
    else:
        contact_bin = 6

    spd = float(obs_info.get("speed", 0.0))
    if spd < 0.12:
        speed_bin = 0
    elif spd < 0.40:
        speed_bin = 1
    elif spd < 0.90:
        speed_bin = 2
    else:
        speed_bin = 3
    return (orient_bin, height_bin, contact_bin, speed_bin)


def make_observer_config_projector(jnt_dim: int, proj_dim: int = 6) -> np.ndarray:
    """Deterministic orthogonal projection matrix for morphology-agnostic whole-body posture voxels."""
    rng = np.random.default_rng(10_007 + jnt_dim * 31)
    k = min(proj_dim, max(1, jnt_dim))
    mat = rng.standard_normal((jnt_dim, k)).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    # Scale columns by 1 / sqrt(jnt_dim / k) so q_norm in [-1, 1]^J maps into roughly [-1.5, 1.5]^k
    return (q[:, :k] / max(1.0, math.sqrt(jnt_dim / max(1, k)) * 0.55)).astype(np.float32)


def observer_config_key(obs_info: dict[str, Any], proj_mat: np.ndarray) -> tuple[int, ...]:
    """External observer-only intrinsic posture + orientation + height voxel across any morphology."""
    g = np.asarray(obs_info.get("grav_dir", [0.0, 0.0, -1.0]), dtype=np.float32)
    ax = int(np.argmax(np.abs(g)))
    pole = ax * 2 + (1 if g[ax] >= 0 else 0)
    octant = (4 if g[0] >= 0 else 0) + (2 if g[1] >= 0 else 0) + (1 if g[2] >= 0 else 0)
    orient_bin = pole if float(np.max(np.abs(g))) > 0.78 else (6 + octant)
    height_bin = int(np.clip(math.floor(float(obs_info.get("top_z", 0.0)) / 0.10), 0, 14))
    jn = np.asarray(obs_info.get("jnt_norm", []), dtype=np.float32)
    if jn.size == proj_mat.shape[0] and jn.size > 0:
        proj = jn @ proj_mat
        jbins = tuple(int(np.clip(np.round(v * 2.0), -3, 3)) for v in proj)
    else:
        jbins = ()
    return (orient_bin, height_bin, *jbins)


class EventRingBuffer:
    """Chronological per-level macro-event ring buffer enabling multi-minute recursive horizons."""

    def __init__(self, d_model: int = 256, d_shout: int = 64, capacity: int = 16_384) -> None:
        self.d_model = d_model
        self.d_shout = d_shout
        self.cap = capacity
        self.z_ring = np.zeros((capacity, d_model), dtype=np.float32)
        self.s_ring = np.zeros((capacity, d_shout), dtype=np.float32)
        self.ae_ring = np.zeros((capacity, d_shout), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, z_below: torch.Tensor, s_below: torch.Tensor, pooled_ae: torch.Tensor) -> None:
        self.z_ring[self.ptr] = z_below.detach().float().view(-1).cpu().numpy()
        self.s_ring[self.ptr] = s_below.detach().float().view(-1).cpu().numpy()
        self.ae_ring[self.ptr] = pooled_ae.detach().float().view(-1).cpu().numpy()
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def can_sample(self, seq_len: int) -> bool:
        return self.size >= seq_len + 4

    def sample(
        self, batch_size: int, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_off = self.size - seq_len
        base = (self.ptr - self.size) % self.cap
        zb, sb, ab = [], [], []
        for _ in range(batch_size):
            if random.random() < 0.35 and max_off > 256:
                off = random.randint(max(0, max_off - 256), max_off)
            else:
                off = random.randint(0, max_off)
            idxs = (np.arange(base + off, base + off + seq_len) % self.cap)
            zb.append(self.z_ring[idxs])
            sb.append(self.s_ring[idxs])
            ab.append(self.ae_ring[idxs])
        return (
            torch.as_tensor(np.stack(zb, 0), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(sb, 0), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(ab, 0), dtype=torch.float32, device=device),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "z_ring": self.z_ring[: self.size].copy(),
            "s_ring": self.s_ring[: self.size].copy(),
            "ae_ring": self.ae_ring[: self.size].copy(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        zr = np.asarray(state.get("z_ring", np.zeros((0, self.d_model))), dtype=np.float32)
        sr = np.asarray(state.get("s_ring", np.zeros((0, self.d_shout))), dtype=np.float32)
        ar = np.asarray(state.get("ae_ring", np.zeros((0, self.d_shout))), dtype=np.float32)
        n = min(len(zr), self.cap)
        if n > 0:
            self.z_ring[:n] = zr[-n:]
            self.s_ring[:n] = sr[-n:]
            self.ae_ring[:n] = ar[-n:]
        self.size = n
        self.ptr = n % self.cap


# ----------------------------------------------------------------------
# Level 0 + Uniform Adaptive-Depth Recursive Shout Hierarchy
# ----------------------------------------------------------------------

class ChannelSlotEncoder(nn.Module):
    """Morphology-agnostic per-channel tokenizer + causal slot cross-attention."""

    def __init__(self, num_channels: int, d_chan: int = 64, num_slots: int = 16, d_out: int = 256) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.d_chan = d_chan
        self.num_slots = num_slots

        self.chan_id_emb = nn.Parameter(torch.randn(num_channels, d_chan) * 0.06)
        self.chan_val_w = nn.Parameter(torch.randn(num_channels, d_chan) * 0.15)
        self.chan_norm = nn.LayerNorm(d_chan)

        self.slot_queries = nn.Parameter(torch.randn(num_slots, d_chan) * (d_chan ** -0.5))
        self.k_proj = nn.Linear(d_chan, d_chan, bias=False)
        self.v_proj = nn.Linear(d_chan, d_chan, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(num_slots * d_chan, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
        )

    def forward(self, x_ch: torch.Tensor) -> torch.Tensor:
        """Encode (..., C) scalar sensor+action channels -> (..., d_out)."""
        lead_shape = x_ch.shape[:-1]
        B_flat = int(np.prod(lead_shape))
        x = x_ch.reshape(B_flat, self.num_channels, 1)
        tok = self.chan_norm(x * self.chan_val_w.unsqueeze(0) + self.chan_id_emb.unsqueeze(0))
        q = self.slot_queries.unsqueeze(0).expand(B_flat, -1, -1)
        k = self.k_proj(tok)
        v = self.v_proj(tok)
        # Single-head FlashAttention across all C channels -> (B_flat, num_slots, d_chan)
        slots = F.scaled_dot_product_attention(q, k, v)
        out = self.out_proj(slots.reshape(B_flat, self.num_slots * self.d_chan))
        return out.reshape(*lead_shape, -1)


@torch.no_grad()
def _eliminate_and_regenerate_hypothesis(
    ens_net: nn.Sequential,
    prior_net: nn.Sequential,
    dead_k: int,
    win_k: int,
) -> None:
    """Eliminate falsified hypothesis `dead_k` and fork a mutated generalization from `win_k`."""
    for mod in ens_net:
        if isinstance(mod, EnsembleLinear):
            w_std = float(mod.weight[win_k].std().item()) + 1e-4
            mod.weight.data[dead_k].copy_(mod.weight.data[win_k] + 0.06 * w_std * torch.randn_like(mod.weight[dead_k]))
            mod.bias.data[dead_k].copy_(mod.bias.data[win_k] + 0.03 * w_std * torch.randn_like(mod.bias[dead_k]))
    for mod in prior_net:
        if isinstance(mod, EnsembleLinear):
            p_std = float(mod.weight[win_k].std().item()) + 1e-4
            mod.weight.data[dead_k].copy_(mod.weight.data[win_k] + 0.12 * p_std * torch.randn_like(mod.weight[dead_k]))
            mod.bias.data[dead_k].copy_(mod.bias.data[win_k] + 0.05 * p_std * torch.randn_like(mod.bias[dead_k]))


class RecursiveShoutLevel(nn.Module):
    """Uniform recursive predictor, hypothesis-eliminator, & macro-planner for any level ell >= 1.

    Listens to event-clocked `(z_below, shout_below, macro_act_emb)` from Level ell - 1,
    updates contractive LayerNorm state `z_self`, maintains K competing macro-hypotheses with
    live Bayesian posterior weights (eliminating falsified hypotheses & mutating survivors),
    learns a grounded reachable macro-intention prior `pi(c | z_self)` for top-down planning,
    and emits its own higher-order shout when surprised.
    """

    def __init__(self, d_model: int = 256, d_shout: int = 64, num_models: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_shout = d_shout
        self.num_models = num_models

        in_dim = d_model + d_shout + d_shout
        self.enc = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.gate_net = nn.Linear(d_model * 2, d_model)
        self.cand_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Grounded macro-intention encoder (inverse dynamics residual) & reachable intention prior
        self.intent_enc = nn.Sequential(
            nn.Linear(d_model * 2 + d_shout, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_shout),
        )
        nn.init.zeros_(self.intent_enc[-1].weight)
        nn.init.zeros_(self.intent_enc[-1].bias)

        self.intent_prior = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_shout * 2),
        )

        ens_in = d_model + d_shout
        ens_out = d_model + d_shout
        self.ens_pred = nn.Sequential(
            EnsembleLinear(num_models, ens_in, d_model),
            nn.SiLU(),
            EnsembleLinear(num_models, d_model, ens_out),
        )
        self.frozen_prior = nn.Sequential(
            EnsembleLinear(num_models, ens_in, d_model // 2),
            nn.SiLU(),
            EnsembleLinear(num_models, d_model // 2, ens_out),
        )
        for p in self.frozen_prior.parameters():
            p.requires_grad = False

        self.shout_proj = nn.Linear(d_model + d_shout, d_shout)

        # Developmental maturity, adaptive clocking, & Bayesian hypothesis posterior buffers
        self.register_buffer("ema_err", torch.tensor(0.35))
        self.register_buffer("ema_base_err", torch.tensor(0.40))
        self.register_buffer("ema_shout_rate", torch.tensor(0.50))
        self.register_buffer("clock_thresh", torch.tensor(0.45))
        self.register_buffer("events_seen", torch.tensor(0, dtype=torch.long))
        self.register_buffer("hyp_logw", torch.zeros(num_models))
        self.register_buffer("hyp_low_streak", torch.zeros(num_models, dtype=torch.long))
        self.register_buffer("eliminations", torch.tensor(0, dtype=torch.long))

    @property
    def loss_ratio(self) -> float:
        return float(self.ema_err.item() / max(float(self.ema_base_err.item()), 1e-4))

    @property
    def is_mature(self) -> bool:
        return int(self.events_seen.item()) >= 4000 and self.loss_ratio < 0.85

    def posterior_weights(self) -> torch.Tensor:
        return F.softmax(self.hyp_logw.float(), dim=0)

    def encode_realized_intention(
        self, z_self_pre: torch.Tensor, z_below_next: torch.Tensor, pooled_ae: torch.Tensor
    ) -> torch.Tensor:
        res = self.intent_enc(torch.cat([z_self_pre.detach(), z_below_next.detach(), pooled_ae], dim=-1))
        noisy_res = res + (0.10 * torch.randn_like(res) if self.training else 0.0)
        return pooled_ae + 0.5 * torch.tanh(noisy_res)

    def intention_prior_dist(self, z_self: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ms = self.intent_prior(z_self)
        mean = ms[..., : self.d_shout]
        std = torch.exp(ms[..., self.d_shout :].clamp(-1.8, 0.3))
        return mean, std

    def sample_macro_intentions(self, z_self: torch.Tensor, horizon: int) -> torch.Tensor:
        """Sample `(N, H_hi, d_shout)` reachable macro-intention rollouts from `z_self` `(N, D)`."""
        mean, std = self.intention_prior_dist(z_self)  # (N, d_shout)
        eps = torch.randn(z_self.shape[0], horizon, self.d_shout, device=z_self.device, dtype=z_self.dtype)
        return mean.unsqueeze(1) + std.unsqueeze(1) * eps

    def hypothesis_splitting_ig(self, pred_zk: torch.Tensor, pred_sk: torch.Tensor) -> torch.Tensor:
        """Posterior-weighted BALD disagreement across surviving plausible hypotheses at this level."""
        w = self.posterior_weights().view(self.num_models, *([1] * (pred_zk.dim() - 1)))
        pzf = pred_zk.float()
        psf = pred_sk.float()
        mz = (w * pzf).sum(dim=0, keepdim=True)
        ms = (w * psf).sum(dim=0, keepdim=True)
        vz = (w * (pzf - mz).pow(2)).sum(dim=0).mean(dim=-1)
        vs = (w * (psf - ms).pow(2)).sum(dim=0).mean(dim=-1)
        return 0.5 * torch.log1p(vz / 0.012) + 0.5 * torch.log1p(vs / 0.012)

    @torch.no_grad()
    def update_posterior_and_eliminate(
        self, pred_zk: torch.Tensor, pred_sk: torch.Tensor, actual_z: torch.Tensor, actual_s: torch.Tensor
    ) -> None:
        """Tempered Bayesian posterior update over macro-hypotheses (bounded prior floor prevents forgetting)."""
        per_k = (
            0.5 * (pred_zk.float() - actual_z.float().unsqueeze(0)).abs().reshape(self.num_models, -1).mean(dim=1)
            + 0.5 * (pred_sk.float() - actual_s.float().unsqueeze(0)).abs().reshape(self.num_models, -1).mean(dim=1)
        )
        scale = max(0.03, float(self.ema_err.item()))
        rel = (per_k - per_k.min()) / scale
        self.hyp_logw.mul_(0.94).sub_(0.55 * torch.clamp(rel, max=2.5))
        # Tempered prior floor: preserves global ensemble diversity across unvisited regimes!
        self.hyp_logw = torch.clamp(self.hyp_logw - self.hyp_logw.max(), min=-1.8)
        self.hyp_logw.sub_(torch.logsumexp(self.hyp_logw, dim=0))

    def advance_state(
        self, z_prev: torch.Tensor, z_below: torch.Tensor, shout_below: torch.Tensor, act_emb: torch.Tensor
    ) -> torch.Tensor:
        u = self.enc(torch.cat([z_below, shout_below, act_emb], dim=-1))
        cat = torch.cat([u, z_prev], dim=-1)
        g = 0.06 + 0.94 * torch.sigmoid(self.gate_net(cat))
        cand = self.cand_net(cat)
        return F.layer_norm((1.0 - g) * z_prev + g * cand, (self.d_model,))

    def predict_next_event(
        self, z_self: torch.Tensor, next_act_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next event `(z_below_k, shout_below_k)` across K models for any batch shape."""
        K = self.num_models
        if z_self.dim() >= 2 and z_self.shape[0] == K and next_act_emb.shape[0] == K and z_self.dim() == next_act_emb.dim() and z_self.shape[:-1] == next_act_emb.shape[:-1] and z_self.dim() >= 3:
            batch_shape = z_self.shape[1:-1]
            zk = z_self.reshape(K, -1, self.d_model)
            ak = next_act_emb.reshape(K, -1, self.d_shout)
        else:
            batch_shape = z_self.shape[:-1]
            b_flat = int(np.prod(batch_shape)) if len(batch_shape) > 0 else 1
            zk = z_self.reshape(1, b_flat, self.d_model).expand(K, b_flat, self.d_model)
            ak = next_act_emb.reshape(1, b_flat, self.d_shout).expand(K, b_flat, self.d_shout)
        inp = torch.cat([zk, ak], dim=-1)
        out = self.ens_pred(inp) + 0.15 * self.frozen_prior(inp).detach()
        pred_z = F.layer_norm(zk + 0.5 * torch.tanh(out[..., : self.d_model]), (self.d_model,))
        pred_s = torch.tanh(out[..., self.d_model :])
        return pred_z.reshape(K, *batch_shape, self.d_model), pred_s.reshape(K, *batch_shape, self.d_shout)

    def compute_event_shout(
        self,
        pred_z_mean: torch.Tensor,
        pred_s_mean: torch.Tensor,
        actual_z: torch.Tensor,
        actual_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Emit silence (0) if lower event/shout was predicted, or higher-level shout if unexpected."""
        diff_z = (actual_z - pred_z_mean).abs()
        diff_s = (actual_s - pred_s_mean).abs()
        err_mag = 0.5 * diff_z.mean(dim=-1) + 0.5 * diff_s.mean(dim=-1)
        scale = torch.clamp(self.ema_err, min=0.03)
        s_mag = F.relu(err_mag / scale - 1.10)
        gate = (s_mag > 0.0).float().unsqueeze(-1)
        s_vec = gate * torch.tanh(self.shout_proj(torch.cat([diff_z, diff_s], dim=-1)))
        return s_vec, s_mag


class AdaptiveRecursiveWorldModel(nn.Module):
    """Level-0 cross-channel predictor + dynamically growing stack of RecursiveShoutLevels."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        modality_slices: dict[str, slice] | None = None,
        d_model: int = 256,
        d_shout: int = 64,
        num_models: int = 6,
        max_higher_levels: int = 6,
        prior_scale: float = 0.18,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.slices = modality_slices
        self._k_top_ch = max(1, min(8, obs_dim // 6))
        self.d_model = d_model
        self.d_shout = d_shout
        self.num_models = num_models
        self.max_higher_levels = max_higher_levels
        self.prior_scale = prior_scale

        self.slot_encoder = ChannelSlotEncoder(obs_dim + act_dim, d_chan=64, num_slots=16, d_out=d_model)
        self.gru0 = nn.GRU(d_model, d_model, batch_first=True)
        self.obs_decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, obs_dim),
        )
        self.act_embedder = nn.Sequential(
            nn.Linear(act_dim, d_shout),
            nn.LayerNorm(d_shout),
            nn.SiLU(),
        )
        self.shout0_proj = nn.Linear(obs_dim, d_shout)

        ens_in = d_model + act_dim
        ens_out = d_model + obs_dim
        self.ens0 = nn.Sequential(
            EnsembleLinear(num_models, ens_in, d_model),
            nn.SiLU(),
            EnsembleLinear(num_models, d_model, d_model),
            nn.SiLU(),
            EnsembleLinear(num_models, d_model, ens_out),
        )
        self.prior0 = nn.Sequential(
            EnsembleLinear(num_models, ens_in, d_model // 2),
            nn.SiLU(),
            EnsembleLinear(num_models, d_model // 2, ens_out),
        )
        for p in self.prior0.parameters():
            p.requires_grad = False

        self.register_buffer("ema_ch_err", torch.full((obs_dim,), 0.15))
        self.register_buffer("ema_u0", torch.tensor(0.08))
        self.register_buffer("ema_os6", torch.tensor(1.00))
        self.register_buffer("hyp0_logw", torch.zeros(num_models))
        self.register_buffer("hyp0_low_streak", torch.zeros(num_models, dtype=torch.long))
        self.register_buffer("hyp0_eliminations", torch.tensor(0, dtype=torch.long))

        # Dynamically growing stack of higher recursive levels (starts with Level 1)
        self.higher_levels = nn.ModuleList(
            [RecursiveShoutLevel(d_model=d_model, d_shout=d_shout, num_models=num_models)]
        )

    @property
    def total_levels(self) -> int:
        return 1 + len(self.higher_levels)

    def ensure_num_higher_levels(self, count: int, device: torch.device) -> None:
        while len(self.higher_levels) < count:
            self.higher_levels.append(
                RecursiveShoutLevel(self.d_model, self.d_shout, self.num_models).to(device)
            )

    def maybe_spawn_higher_level(
        self,
        optimizer: torch.optim.Optimizer | None = None,
        event_buffers: list[EventRingBuffer] | None = None,
    ) -> bool:
        """Spawn Level L+1 when current top Level L has >= 64 real live events, matures, & still hears shouts."""
        if len(self.higher_levels) >= self.max_higher_levels:
            return False
        top_idx = len(self.higher_levels) - 1
        if event_buffers is not None and (top_idx >= len(event_buffers) or event_buffers[top_idx].size < 64):
            return False
        top = self.higher_levels[-1]
        if (
            int(top.events_seen.item()) >= 4000
            and top.loss_ratio < 0.82
            and float(top.ema_shout_rate.item()) > 0.06
        ):
            device = top.ema_err.device
            new_lvl = RecursiveShoutLevel(self.d_model, self.d_shout, self.num_models).to(device)
            self.higher_levels.append(new_lvl)
            if optimizer is not None:
                optimizer.add_param_group({"params": list(new_lvl.parameters())})
            return True
        return False

    def init_level0(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_model, device=device)

    def advance_level0_raw(
        self, h_prev: torch.Tensor, obs_sym: torch.Tensor, prev_act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance bounded GRU state `h_prev` in (-1, 1)^D -> `(h_next, z_next_layernorm)`."""
        slot_u = self.slot_encoder(torch.cat([obs_sym, prev_act], dim=-1))
        h_next = torch._VF.gru_cell(
            slot_u,
            h_prev.to(slot_u.dtype),
            self.gru0.weight_ih_l0,
            self.gru0.weight_hh_l0,
            self.gru0.bias_ih_l0,
            self.gru0.bias_hh_l0,
        )
        return h_next, F.layer_norm(h_next, (self.d_model,))

    def advance_level0(self, z_prev: torch.Tensor, obs_sym: torch.Tensor, prev_act: torch.Tensor) -> torch.Tensor:
        _, z_next = self.advance_level0_raw(z_prev, obs_sym, prev_act)
        return z_next

    def advance_level0_sequence(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor, h0_init: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Fused FlashAttention + cuDNN GRU over `(B, T, D_o)` -> LayerNorm beliefs `(B, T, D)`."""
        B, _T, _ = obs_seq.shape
        prev_acts = torch.cat(
            [torch.zeros(B, 1, self.act_dim, device=obs_seq.device, dtype=act_seq.dtype), act_seq[:, :-1]],
            dim=1,
        )
        slot_all = self.slot_encoder(torch.cat([obs_seq, prev_acts], dim=-1))  # (B, T, D)
        h0 = (
            h0_init.unsqueeze(0).to(slot_all.dtype)
            if h0_init is not None
            else torch.zeros(1, B, self.d_model, device=obs_seq.device, dtype=slot_all.dtype)
        )
        h_all, _ = self.gru0(slot_all, h0)
        return F.layer_norm(h_all, (self.d_model,))

    def predict_level0_ensemble(
        self, z_k: torch.Tensor, act_k: torch.Tensor, obs_prev_k: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict `(z_next_k, obs_next_k)` across K hypotheses for any `(K, ...)` batch shape."""
        K = self.num_models
        batch_shape = z_k.shape[1:-1]
        b_flat = int(np.prod(batch_shape)) if len(batch_shape) > 0 else 1
        zf = z_k.reshape(K, b_flat, self.d_model)
        af = act_k.reshape(K, b_flat, self.act_dim)
        inp = torch.cat([zf, af], dim=-1)
        out = self.ens0(inp) + self.prior_scale * self.prior0(inp).detach()
        dz = out[..., : self.d_model]
        do = out[..., self.d_model :]
        z_next = F.layer_norm(zf + 0.35 * torch.tanh(dz), (self.d_model,)).reshape(K, *batch_shape, self.d_model)
        base_o = (
            obs_prev_k.reshape(K, b_flat, self.obs_dim)
            if obs_prev_k is not None
            else self.obs_decoder(zf)
        )
        obs_next = (base_o + do).reshape(K, *batch_shape, self.obs_dim)
        return z_next, obs_next

    def imagine_mean_step(self, z: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable closed-loop latent step returning `(z_next_mean, epistemic_u)`."""
        K = self.num_models
        batch_shape = z.shape[:-1]
        b_flat = int(np.prod(batch_shape)) if len(batch_shape) > 0 else 1
        zk = z.reshape(1, b_flat, self.d_model).expand(K, b_flat, self.d_model)
        ak = act.reshape(1, b_flat, self.act_dim).expand(K, b_flat, self.act_dim)
        inp = torch.cat([zk, ak], dim=-1)
        out = self.ens0(inp) + self.prior_scale * self.prior0(inp).detach()
        dz = out[..., : self.d_model]
        do = out[..., self.d_model :]
        z_next_k = F.layer_norm(zk + 0.35 * torch.tanh(dz), (self.d_model,))
        u_step = self.epistemic_uncertainty(do, z_next_k).reshape(*batch_shape)
        z_mean = F.layer_norm(z_next_k.mean(dim=0), (self.d_model,)).reshape(*batch_shape, self.d_model)
        return z_mean, u_step

    def level0_posterior(self) -> torch.Tensor:
        return F.softmax(self.hyp0_logw.float(), dim=0)

    @property
    def total_eliminations(self) -> int:
        return int(self.hyp0_eliminations.item()) + sum(int(lv.eliminations.item()) for lv in self.higher_levels)

    @torch.no_grad()
    def update_level0_posterior_and_eliminate(self, pred_obs_k: torch.Tensor, actual_obs: torch.Tensor) -> None:
        """Tempered Bayesian posterior update over Level-0 hypotheses (preserves multi-regime memory)."""
        per_k = self._modality_mse(pred_obs_k.float(), actual_obs.float().unsqueeze(0)).reshape(
            self.num_models, -1
        ).mean(dim=1)
        scale = max(0.02, float(per_k.median().item()))
        rel = (per_k - per_k.min()) / scale
        self.hyp0_logw.mul_(0.96).sub_(0.40 * torch.clamp(rel, max=2.5))
        self.hyp0_logw = torch.clamp(self.hyp0_logw - self.hyp0_logw.max(), min=-1.8)
        self.hyp0_logw.sub_(torch.logsumexp(self.hyp0_logw, dim=0))

    def epistemic_uncertainty(self, do_or_obs_k: torch.Tensor, z_next_k: torch.Tensor) -> torch.Tensor:
        """100% wire-permutation-invariant posterior-weighted BALD hypothesis-splitting gain."""
        w = self.level0_posterior().view(self.num_models, *([1] * (do_or_obs_k.dim() - 1)))
        of = do_or_obs_k.float()
        zf = z_next_k.float()
        mo = (w * of).sum(dim=0, keepdim=True)
        mz = (w * zf).sum(dim=0, keepdim=True)
        var_o = (w * (of - mo).pow(2)).sum(dim=0)
        log_o = 0.5 * torch.log1p(var_o / 0.015)
        top_u = torch.topk(log_o, k=self._k_top_ch, dim=-1).values.mean(dim=-1)
        u_obs = 0.55 * log_o.mean(dim=-1) + 0.45 * top_u
        var_z = (w * (zf - mz).pow(2)).sum(dim=0).mean(dim=-1)
        return u_obs + 0.35 * torch.log1p(var_z / 0.02)

    def _modality_mse(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Wire-label-free, permutation-invariant mean + sparse-peak squared prediction error."""
        err = (pred - target).pow(2)
        top_e = torch.topk(err, k=self._k_top_ch, dim=-1).values.mean(dim=-1)
        return 0.65 * err.mean(dim=-1) + 0.35 * top_e

    def compute_level0_shout(
        self, pred_obs_mean: torch.Tensor, actual_obs: torch.Tensor, update_ema: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wire-permutation-invariant per-channel thresholded surprise -> `(shout_vec, shout_mag)`."""
        err_ch = (actual_obs - pred_obs_mean).abs().float()
        if update_ema and err_ch.numel() >= self.obs_dim:
            flat_mean = err_ch.detach().reshape(-1, self.obs_dim).mean(dim=0)
            self.ema_ch_err.mul_(0.995).add_(flat_mean, alpha=0.005)
        scale = torch.clamp(self.ema_ch_err, min=0.025)
        ch_shout = F.relu(err_ch / scale - 1.20)
        top_s = torch.topk(ch_shout, k=self._k_top_ch, dim=-1).values.mean(dim=-1)
        s_mag = 0.55 * ch_shout.mean(dim=-1) + 0.45 * top_s
        gate = (s_mag > 0.0).float().unsqueeze(-1)
        s_vec = gate * torch.tanh(self.shout0_proj(ch_shout))
        return s_vec, s_mag

    def sequence_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        burn_in: int = 16,
        overshoot: int = 6,
        bootstrap_prob: float = 0.85,
        event_buffers: list[EventRingBuffer] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor]:
        """Train Level-0 multi-step overshooting + all active RecursiveShoutLevels on `(B, T, D)`."""
        B, T, D_o = obs_seq.shape
        K = self.num_models
        device = obs_seq.device

        z_all = self.advance_level0_sequence(obs_seq, act_seq)  # (B, T, D)
        z_act = z_all[:, burn_in - 1 :]                         # (B, T_a, D)
        o_act = obs_seq[:, burn_in - 1 :]                       # (B, T_a, D_o)
        a_act = act_seq[:, burn_in - 1 :]                       # (B, T_a, A)
        T_a = o_act.shape[1]

        # 1. Ground belief state z^(0)_t in all sensory modalities
        recon_loss = self._modality_mse(self.obs_decoder(z_act), o_act).mean()

        # 2. Full 1-step prediction (every transition) + Strided Multi-step Overshooting (tau = 2..H_os)
        M_1 = B * (T_a - 1)
        zk1 = z_act[:, :-1].reshape(1, M_1, self.d_model).expand(K, M_1, self.d_model).contiguous()
        ak1 = a_act[:, :-1].reshape(1, M_1, self.act_dim).expand(K, M_1, self.act_dim)
        ok1 = o_act[:, :-1].reshape(1, M_1, D_o).expand(K, M_1, D_o)
        z_next1_k, o_next1_k = self.predict_level0_ensemble(zk1, ak1, ok1)

        boot_b = (torch.rand(K, B, 1, device=device) < bootstrap_prob).float()
        boot1 = boot_b.expand(K, B, T_a - 1).reshape(K, M_1)
        b1_den = torch.clamp(boot1.sum(), min=1.0)
        err_o1 = self._modality_mse(o_next1_k, o_act[:, 1:].reshape(1, M_1, D_o))
        err_z1 = (z_next1_k - z_act[:, 1:].detach().reshape(1, M_1, self.d_model)).pow(2).mean(dim=-1)
        os_obs_loss = (err_o1 * boot1).sum() / b1_den
        os_lat_loss = 0.5 * (err_z1 * boot1).sum() / b1_den

        with torch.no_grad():
            o_next1_mean = o_next1_k.detach().mean(dim=0).reshape(B, T_a - 1, D_o)
            u_b = self.epistemic_uncertainty(o_next1_k.detach() - ok1.detach(), z_next1_k.detach())
            u1_now = float(u_b.mean().item())
            self.ema_u0.mul_(0.98).add_(u1_now, alpha=0.02)

        # Strided multi-step open-loop overshooting (stride 3 -> 3x faster, full trajectory coverage)
        H_os = min(overshoot, T_a - 1)
        anc_idx = torch.arange(0, T_a - H_os, 3, device=device)
        N_anc = int(anc_idx.numel())
        os_ratio_last = 1.0
        if N_anc > 0 and H_os >= 2:
            BN = B * N_anc
            # Start at tau=1 output from the exact anchor indices!
            z1_anc = z_next1_k.reshape(K, B, T_a - 1, self.d_model)[:, :, anc_idx].reshape(K, BN, self.d_model)
            o1_anc = o_next1_k.reshape(K, B, T_a - 1, D_o)[:, :, anc_idx].reshape(K, BN, D_o)
            o0_anc = o_act[:, anc_idx].reshape(BN, D_o)
            boot_os = boot_b.expand(K, B, N_anc).reshape(K, BN)
            bos_den = torch.clamp(boot_os.sum(), min=1.0)
            z_k, o_k = z1_anc, o1_anc

            for tau in range(1, H_os):
                a_tau = a_act[:, anc_idx + tau].reshape(1, BN, self.act_dim).expand(K, BN, self.act_dim)
                z_k, o_k = self.predict_level0_ensemble(z_k, a_tau, o_k)
                tgt_o = o_act[:, anc_idx + tau + 1].reshape(1, BN, D_o)
                tgt_z = z_act[:, anc_idx + tau + 1].detach().reshape(1, BN, self.d_model)
                w_tau = 0.75 / max(1, H_os - 1)
                os_obs_loss = os_obs_loss + w_tau * (self._modality_mse(o_k, tgt_o) * boot_os).sum() / bos_den
                os_lat_loss = os_lat_loss + w_tau * 0.5 * ((z_k - tgt_z).pow(2).mean(-1) * boot_os).sum() / bos_den
                if tau == H_os - 1:
                    with torch.no_grad():
                        m_err = float(self._modality_mse(o_k.mean(dim=0), tgt_o.squeeze(0)).mean().item())
                        b_err = float(self._modality_mse(o0_anc, tgt_o.squeeze(0)).mean().item())
                        os_ratio_last = m_err / max(b_err, 1e-5)
                        self.ema_os6.mul_(0.96).add_(float(np.clip(os_ratio_last, 0.05, 1.25)), alpha=0.04)

        s0_vec, s0_mag = self.compute_level0_shout(o_next1_mean, o_act[:, 1:], update_ema=True)
        act_emb_all = self.act_embedder(a_act[:, :-1])  # (B, T_a - 1, d_shout)

        # 3. Train Recursive Higher Levels (Level 1 .. L) on true multi-minute EventRingBuffers!
        hier_loss = self._train_recursive_levels(
            z_stream=z_act[:, 1:].detach(),
            s_vec_stream=s0_vec.detach(),
            s_mag_stream=s0_mag.detach(),
            act_emb_stream=act_emb_all,
            event_buffers=event_buffers,
        )

        total_loss = 0.4 * recon_loss + os_obs_loss + os_lat_loss + 0.5 * hier_loss
        stats = {
            "wm_loss": float(total_loss.item()),
            "os6_ratio": os_ratio_last,
            "u0": u1_now,
            "s0_rate": float((s0_mag > 0).float().mean().item()),
            "levels": float(self.total_levels),
            "top_ratio": self.higher_levels[-1].loss_ratio,
        }
        return total_loss, stats, z_act.detach(), s0_mag.detach()

    def _train_level_on_event_batch(
        self,
        lvl: RecursiveShoutLevel,
        ev_z: torch.Tensor,   # (B_e, E, D)
        ev_sv: torch.Tensor,  # (B_e, E, D_s)
        ev_ae: torch.Tensor,  # (B_e, E, D_s)
    ) -> torch.Tensor:
        """Train `lvl` directly on `(B_e, E)` true recorded macro-events (multi-second to multi-minute span!)."""
        B_e, E, _ = ev_z.shape
        device = ev_z.device
        z_self = F.layer_norm(torch.zeros(B_e, self.d_model, device=device, dtype=ev_z.dtype), (self.d_model,))
        z_pre_list = []
        for e_idx in range(E - 1):
            z_self = lvl.advance_state(z_self, ev_z[:, e_idx], ev_sv[:, e_idx], ev_ae[:, e_idx])
            z_pre_list.append(z_self)

        # Ignore first 3 burn-in macro-events so z_self has full recurrent context
        b_in = min(3, E - 3)
        z_pre = torch.stack(z_pre_list, dim=1)[:, b_in:]      # (B_e, E_a, D)
        tz = ev_z[:, 1 + b_in :].detach()                     # (B_e, E_a, D)
        ts = ev_sv[:, 1 + b_in :].detach()                    # (B_e, E_a, D_s)
        ae_next = ev_ae[:, 1 + b_in :].detach()               # (B_e, E_a, D_s)
        prev_z = ev_z[:, b_in:-1].detach()
        prev_s = ev_sv[:, b_in:-1].detach()

        c_real = lvl.encode_realized_intention(z_pre, tz, ae_next)
        p_mean, p_std = lvl.intention_prior_dist(z_pre.detach())
        prior_nll = (0.5 * ((c_real.detach() - p_mean) / (p_std + 1e-5)).pow(2) + torch.log(p_std + 1e-5)).mean(-1)

        pzk, psk = lvl.predict_next_event(z_pre, c_real)
        boot_h = (torch.rand(self.num_models, B_e, 1, device=device) < 0.80).float()
        per_kbt = (pzk - tz.unsqueeze(0)).pow(2).mean(-1) + (psk - ts.unsqueeze(0)).pow(2).mean(-1)
        weighted_k = (per_kbt * boot_h).sum(dim=0) / torch.clamp(boot_h.sum(dim=0), min=1.0)
        lvl_loss = (weighted_k + 0.15 * prior_nll).mean()

        with torch.no_grad():
            w_post = lvl.posterior_weights().view(self.num_models, 1, 1, 1)
            pzm = (w_post * pzk.float()).sum(dim=0).to(pzk.dtype)
            psm = (w_post * psk.float()).sum(dim=0).to(psk.dtype)
            _, hi_sm = lvl.compute_event_shout(pzm, psm, tz, ts)
            me = float((0.5 * (tz - pzm).abs().mean(-1) + 0.5 * (ts - psm).abs().mean(-1)).mean().item())
            be = float((0.5 * (tz - prev_z).abs().mean(-1) + 0.5 * (ts - prev_s).abs().mean(-1)).mean().item())
            s_rate = float((hi_sm > 0).float().mean().item())
            lvl.ema_err.mul_(0.96).add_(me, alpha=0.04)
            lvl.ema_base_err.mul_(0.96).add_(max(be, 0.03), alpha=0.04)
            lvl.ema_shout_rate.mul_(0.96).add_(s_rate, alpha=0.04)
            lvl.events_seen.add_(int(tz.shape[0] * tz.shape[1]))
        return lvl_loss

    def _train_recursive_levels(
        self,
        z_stream: torch.Tensor,       # (B, L_s, D)
        s_vec_stream: torch.Tensor,   # (B, L_s, D_s)
        s_mag_stream: torch.Tensor,   # (B, L_s)
        act_emb_stream: torch.Tensor, # (B, L_s, D_s)
        event_buffers: list[EventRingBuffer] | None = None,
    ) -> torch.Tensor:
        """Train higher levels on their per-level multi-minute EventRingBuffers (with bootstrap scan fallback)."""
        device = z_stream.device
        B = z_stream.shape[0]
        total_h_loss = torch.zeros((), device=device)

        # Fast path: any level with >= 24 recorded live macro-events trains directly on its EventRingBuffer!
        unbuffered_indices: list[int] = []
        for idx, lvl in enumerate(self.higher_levels):
            if event_buffers is not None and idx < len(event_buffers) and event_buffers[idx].can_sample(20):
                ev_z, ev_sv, ev_ae = event_buffers[idx].sample(min(32, B), 20, device)
                total_h_loss = total_h_loss + self._train_level_on_event_batch(lvl, ev_z, ev_sv, ev_ae)
            elif event_buffers is None or idx == 0:
                # Only Level 1 (idx == 0) uses the Level-0 micro-tick scan during its first ~150 steps!
                unbuffered_indices.append(idx)

        if not unbuffered_indices:
            return total_h_loss

        cur_z, cur_sv, cur_sm, cur_ae = z_stream, s_vec_stream, s_mag_stream, act_emb_stream

        for idx, lvl in enumerate(self.higher_levels):
            if idx > max(unbuffered_indices):
                break
            T_s = cur_z.shape[1]
            if T_s < 3:
                break
            thresh = torch.clamp(lvl.clock_thresh, min=0.18, max=2.5)

            z_self = F.layer_norm(torch.zeros(B, self.d_model, device=device, dtype=cur_z.dtype), (self.d_model,))
            prev_ev_z = cur_z[:, 0]
            prev_ev_s = cur_sv[:, 0]
            has_pred = torch.zeros(B, dtype=torch.bool, device=device)

            acc_s = torch.zeros(B, device=device, dtype=torch.float32)
            ae_sum = torch.zeros(B, self.d_shout, device=device, dtype=cur_ae.dtype)
            dt = torch.zeros(B, dtype=torch.long, device=device)

            z_pre_list, ae_list, tz_list, ts_list, pz_prev_list, ps_prev_list, vmask_list, fire_list = (
                [], [], [], [], [], [], [], []
            )
            ev_mag_sum = torch.zeros((), device=device)
            ev_tot = torch.zeros((), device=device)

            for t in range(T_s):
                acc_s = acc_s + cur_sm[:, t].float()
                ae_sum = ae_sum + cur_ae[:, t]
                dt = dt + 1
                fire = (acc_s >= thresh) | (dt >= 8) | (t == T_s - 1)
                pooled_ae = ae_sum / dt.clamp(min=1).unsqueeze(-1).to(ae_sum.dtype)
                valid = fire & has_pred

                z_pre_list.append(z_self)
                ae_list.append(pooled_ae)
                tz_list.append(cur_z[:, t].detach())
                ts_list.append(cur_sv[:, t].detach())
                pz_prev_list.append(prev_ev_z)
                ps_prev_list.append(prev_ev_s)
                vmask_list.append(valid.float())
                fire_list.append(fire)

                z_cand = lvl.advance_state(z_self, cur_z[:, t], cur_sv[:, t], pooled_ae)
                f_col = fire.unsqueeze(-1)
                z_self = torch.where(f_col, z_cand, z_self)

                with torch.no_grad():
                    ev_mag_sum = ev_mag_sum + (acc_s * fire.float()).sum()
                    ev_tot = ev_tot + fire.float().sum()
                    prev_ev_z = torch.where(f_col, cur_z[:, t], prev_ev_z)
                    prev_ev_s = torch.where(f_col, cur_sv[:, t], prev_ev_s)
                    has_pred = has_pred | fire
                    acc_s = torch.where(fire, torch.zeros_like(acc_s), acc_s)
                    ae_sum = torch.where(f_col, torch.zeros_like(ae_sum), ae_sum)
                    dt = torch.where(fire, torch.zeros_like(dt), dt)

            # Grounded macro-intention codes + independent per-hypothesis bootstrap training!
            z_pre_all = torch.stack(z_pre_list, dim=1)     # (B, T_s, D)
            ae_all = torch.stack(ae_list, dim=1)           # (B, T_s, D_s)
            tz_all = torch.stack(tz_list, dim=1)           # (B, T_s, D)
            ts_all = torch.stack(ts_list, dim=1)           # (B, T_s, D_s)
            vmask_all = torch.stack(vmask_list, dim=1)     # (B, T_s)

            c_real = lvl.encode_realized_intention(z_pre_all, tz_all, ae_all)
            p_mean, p_std = lvl.intention_prior_dist(z_pre_all.detach())
            prior_nll = (0.5 * ((c_real.detach() - p_mean) / (p_std + 1e-5)).pow(2) + torch.log(p_std + 1e-5)).mean(-1)

            pzk_all, psk_all = lvl.predict_next_event(z_pre_all, c_real)  # (K, B, T_s, ...)
            boot_h = (torch.rand(self.num_models, B, 1, device=device) < 0.80).float()
            per_kbt = (pzk_all - tz_all.unsqueeze(0)).pow(2).mean(-1) + (psk_all - ts_all.unsqueeze(0)).pow(2).mean(-1)
            weighted_k = (per_kbt * boot_h).sum(dim=0) / torch.clamp(boot_h.sum(dim=0), min=1.0)
            loss_num = ((weighted_k + 0.15 * prior_nll) * vmask_all).sum()
            loss_cnt = vmask_all.sum()

            with torch.no_grad():
                w_post = lvl.posterior_weights().view(self.num_models, 1, 1, 1)
                pzm_all = (w_post * pzk_all.float()).sum(dim=0).to(pzk_all.dtype)
                psm_all = (w_post * psk_all.float()).sum(dim=0).to(psk_all.dtype)
                hi_sv_all, hi_sm_all = lvl.compute_event_shout(pzm_all, psm_all, tz_all, ts_all)
                prev_z_all = torch.stack(pz_prev_list, dim=1)
                prev_s_all = torch.stack(ps_prev_list, dim=1)
                me_all = 0.5 * (tz_all - pzm_all).abs().mean(-1) + 0.5 * (ts_all - psm_all).abs().mean(-1)
                be_all = 0.5 * (tz_all - prev_z_all).abs().mean(-1) + 0.5 * (ts_all - prev_s_all).abs().mean(-1)
                m_err_sum = (me_all * vmask_all).sum()
                b_err_sum = (be_all * vmask_all).sum()
                shout_cnt = ((hi_sm_all > 0).float() * vmask_all).sum()

                masked_sm = hi_sm_all * vmask_all
                masked_sv = hi_sv_all.to(cur_sv.dtype) * vmask_all.unsqueeze(-1)
                z_post_all = torch.cat([z_pre_all[:, 1:], z_self.detach().unsqueeze(1)], dim=1)

                # Geometric stride-2 compression for upper levels preserves total shout sum in O(T_s)
                next_z_cols, next_sv_cols, next_sm_cols, next_ae_cols = [], [], [], []
                for t0 in range(0, T_s, 2):
                    t1 = min(t0 + 1, T_s - 1)
                    next_z_cols.append(z_post_all[:, t1])
                    next_sm_cols.append(masked_sm[:, t0 : t1 + 1].sum(dim=1))
                    next_sv_cols.append(masked_sv[:, t1])
                    next_ae_cols.append(ae_all[:, t1].detach())

            if idx in unbuffered_indices and float(loss_cnt.item()) > 0:
                total_h_loss = total_h_loss + (loss_num / loss_cnt)
                with torch.no_grad():
                    cnt_f = float(loss_cnt.item())
                    lvl.ema_err.mul_(0.96).add_(float(m_err_sum.item()) / cnt_f, alpha=0.04)
                    lvl.ema_base_err.mul_(0.96).add_(max(float(b_err_sum.item()) / cnt_f, 0.03), alpha=0.04)
                    lvl.ema_shout_rate.mul_(0.96).add_(float(shout_cnt.item()) / cnt_f, alpha=0.04)
                    lvl.events_seen.add_(int(cnt_f))
                    if float(ev_tot.item()) > 0:
                        mean_ev = float(ev_mag_sum.item() / ev_tot.item())
                        lvl.clock_thresh.mul_(0.98).add_(float(np.clip(mean_ev, 0.18, 2.0)), alpha=0.02)

            if len(next_z_cols) < 3:
                break
            cur_z = torch.stack(next_z_cols, dim=1)
            cur_sv = torch.stack(next_sv_cols, dim=1)
            cur_sm = torch.stack(next_sm_cols, dim=1)
            cur_ae = torch.stack(next_ae_cols, dim=1)

        return total_h_loss


class LiveHierarchyState:
    """Tracks live event clocks, EventRingBuffers, latched subgoals, and beliefs z^(1..L)_t."""

    def __init__(self, wm: AdaptiveRecursiveWorldModel, device: torch.device) -> None:
        self.device = device
        self.z_levels: list[torch.Tensor] = []
        self.pred_z_below: list[torch.Tensor | None] = []
        self.pred_s_below: list[torch.Tensor | None] = []
        self.acc_shout: list[float] = []
        self.ticks_waiting: list[int] = []
        self.act_accum: list[list[torch.Tensor]] = []
        self.event_buffers: list[EventRingBuffer] = []
        self.latched_subgoal: list[torch.Tensor | None] = []
        self.latched_conf: list[float] = []
        self.latched_age: list[int] = []
        self.sync_depth(wm)

    def sync_depth(self, wm: AdaptiveRecursiveWorldModel) -> None:
        while len(self.z_levels) < len(wm.higher_levels):
            z_init = F.layer_norm(torch.zeros(1, wm.d_model, device=self.device), (wm.d_model,))
            self.z_levels.append(z_init)
            self.pred_z_below.append(None)
            self.pred_s_below.append(None)
            self.acc_shout.append(0.0)
            self.ticks_waiting.append(0)
            self.act_accum.append([])
            self.event_buffers.append(EventRingBuffer(d_model=wm.d_model, d_shout=wm.d_shout))
            self.latched_subgoal.append(None)
            self.latched_conf.append(0.0)
            self.latched_age.append(0)

    @torch.no_grad()
    def step_live(
        self,
        wm: AdaptiveRecursiveWorldModel,
        z0: torch.Tensor,          # (1, D)
        s0_vec: torch.Tensor,      # (1, D_s)
        s0_mag: float,
        act_t: torch.Tensor,       # (1, A)
    ) -> list[float]:
        """Propagate Level-0 shout recursively up Level 1 .. L; record true macro-events per level."""
        self.sync_depth(wm)
        shouts_out = [float(s0_mag)]
        cur_z = z0
        cur_sv = s0_vec
        cur_sm = float(s0_mag)
        cur_ae = wm.act_embedder(act_t)

        for idx, lvl in enumerate(wm.higher_levels):
            self.acc_shout[idx] += cur_sm
            self.ticks_waiting[idx] += 1
            self.act_accum[idx].append(cur_ae)
            thresh = float(torch.clamp(lvl.clock_thresh, min=0.15, max=2.5).item())

            if self.acc_shout[idx] >= thresh or self.ticks_waiting[idx] >= 8:
                pooled_ae = torch.stack(self.act_accum[idx], dim=0).mean(dim=0)
                self.event_buffers[idx].push(cur_z, cur_sv, pooled_ae)
                # Natural event-clocked subgoal boundary: allow Level idx to refresh its subgoal!
                self.latched_subgoal[idx] = None
                self.latched_age[idx] = 0

                if self.pred_z_below[idx] is not None and self.pred_s_below[idx] is not None:
                    c_real = lvl.encode_realized_intention(self.z_levels[idx], cur_z, pooled_ae)
                    pz_eval_k, ps_eval_k = lvl.predict_next_event(self.z_levels[idx], c_real)
                    lvl.update_posterior_and_eliminate(pz_eval_k, ps_eval_k, cur_z, cur_sv)

                    hi_sv, hi_sm_t = lvl.compute_event_shout(
                        self.pred_z_below[idx], self.pred_s_below[idx], cur_z, cur_sv
                    )
                    hi_sm = float(hi_sm_t.item())
                else:
                    c_real = pooled_ae
                    hi_sv = torch.zeros_like(cur_sv)
                    hi_sm = 0.0

                z_new = lvl.advance_state(self.z_levels[idx], cur_z, cur_sv, pooled_ae)
                self.z_levels[idx] = z_new
                p_mean, _ = lvl.intention_prior_dist(z_new)
                pz_k, ps_k = lvl.predict_next_event(z_new, p_mean)
                w_p = lvl.posterior_weights().view(lvl.num_models, 1, 1)
                self.pred_z_below[idx] = (w_p * pz_k.float()).sum(dim=0)
                self.pred_s_below[idx] = (w_p * ps_k.float()).sum(dim=0)

                # Adapt event clock threshold online toward mean accumulated event shout
                lvl.clock_thresh.mul_(0.985).add_(
                    float(np.clip(self.acc_shout[idx], 0.18, 2.0)), alpha=0.015
                )

                self.acc_shout[idx] = 0.0
                self.ticks_waiting[idx] = 0
                self.act_accum[idx] = []

                shouts_out.append(hi_sm)
                cur_z, cur_sv, cur_sm, cur_ae = z_new, hi_sv, hi_sm, c_real
            else:
                shouts_out.append(0.0)
                break

        while len(shouts_out) < wm.total_levels:
            shouts_out.append(0.0)
        return shouts_out

    def state_dict(self) -> dict[str, Any]:
        return {
            "z_levels": [z.detach().cpu() for z in self.z_levels],
            "pred_z_below": [p.detach().cpu() if p is not None else None for p in self.pred_z_below],
            "pred_s_below": [p.detach().cpu() if p is not None else None for p in self.pred_s_below],
            "acc_shout": list(self.acc_shout),
            "ticks_waiting": list(self.ticks_waiting),
            "event_buffers": [eb.state_dict() for eb in self.event_buffers],
        }

    def load_state_dict(self, state: dict[str, Any], wm: AdaptiveRecursiveWorldModel) -> None:
        self.z_levels = [z.to(self.device) for z in state.get("z_levels", [])]
        self.pred_z_below = [
            p.to(self.device) if p is not None else None for p in state.get("pred_z_below", [])
        ]
        self.pred_s_below = [
            p.to(self.device) if p is not None else None for p in state.get("pred_s_below", [])
        ]
        self.acc_shout = list(state.get("acc_shout", []))
        self.ticks_waiting = list(state.get("ticks_waiting", []))
        self.act_accum = [[] for _ in self.z_levels]
        raw_ebs = state.get("event_buffers", [])
        self.event_buffers = []
        for i in range(len(self.z_levels)):
            eb = EventRingBuffer(d_model=wm.d_model, d_shout=wm.d_shout)
            if i < len(raw_ebs):
                eb.load_state_dict(raw_ebs[i])
            self.event_buffers.append(eb)
        self.latched_subgoal = [None for _ in self.z_levels]
        self.latched_conf = [0.0 for _ in self.z_levels]
        self.latched_age = [0 for _ in self.z_levels]
        self.sync_depth(wm)


# ----------------------------------------------------------------------
# Asymmetric Quasimetric Temporal Distance + Closed-Loop Imagination Policy
# ----------------------------------------------------------------------

class QuasimetricCritic(nn.Module):
    """Metric Residual Network (MRN) asymmetric steps-to-go d_tau(z_A, z_B) >= 0.

    Satisfies d_tau(z, z) == 0, asymmetry d_tau(A, B) != d_tau(B, A) (gravity!), and the exact
    directed triangle inequality d_tau(A, C) <= d_tau(A, B) + d_tau(B, C) by construction.
    """

    def __init__(self, d_model: int = 256, d_emb: int = 128) -> None:
        super().__init__()
        self.d_emb = d_emb
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_emb * 2),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.08)
        nn.init.zeros_(self.net[-1].bias)
        self.lagrange_log = nn.Parameter(torch.tensor(2.0))

    def embed(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        uv = self.net(z)
        return uv[..., : self.d_emb], uv[..., self.d_emb :]

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        ua, va = self.embed(z_a)
        ub, vb = self.embed(z_b)
        sym = torch.sqrt((ua - ub).pow(2).mean(dim=-1) + 1e-6) * 12.0
        asym = F.relu(va - vb).max(dim=-1).values * 12.0
        return sym + asym

    def pairwise_matrix(self, z_rows: torch.Tensor, z_cols: torch.Tensor) -> torch.Tensor:
        """Compute `(R, C)` directed temporal distance matrix `d_tau(z_rows[i], z_cols[j])`."""
        ur, vr = self.embed(z_rows)  # (R, E)
        uc, vc = self.embed(z_cols)  # (C, E)
        sym = torch.sqrt((ur.unsqueeze(1) - uc.unsqueeze(0)).pow(2).mean(dim=-1) + 1e-6) * 12.0
        asym = F.relu(vr.unsqueeze(1) - vc.unsqueeze(0)).max(dim=-1).values * 12.0
        return sym + asym


class InfoValueCritic(nn.Module):
    """Expected discounted future multi-level information gain V_info(z^(0)) >= 0.

    Replaces all hardcoded mode switches (warmup / calibrate / frontier / unstuck):
      - Familiar floor basins where all levels stay silent decay toward V_info -> 0 (natural repulsion!).
      - Precarious unexplored regimes (kneeling, planks, sparse-contact balance) maintain high V_info,
        and falling back onto the known floor drops V_info — naturally motivating quiet stabilization!
    """

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.target_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.target_net.load_state_dict(self.net.state_dict())
        for p in self.target_net.parameters():
            p.requires_grad = False

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(z).squeeze(-1))

    @torch.no_grad()
    def forward_target(self, z: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.target_net(z).squeeze(-1))

    @torch.no_grad()
    def update_ema(self, tau: float = 0.02) -> None:
        for p, tp in zip(self.net.parameters(), self.target_net.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


class ClosedLoopGoalActor(nn.Module):
    """Reactive goal-conditioned policy pi(a | z_t, g) trained 100% in GPU imagination."""

    def __init__(self, d_model: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d_model * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden, act_dim)
        self.logstd_head = nn.Linear(hidden, act_dim)

    def forward(self, z: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([z, g - z], dim=-1))
        mean = torch.tanh(self.mean_head(h))
        std = torch.exp(self.logstd_head(h).clamp(-2.0, 0.2))
        return mean, std

    def sample_reparam(self, z: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([z, g - z], dim=-1))
        raw_mean = self.mean_head(h)
        std = torch.exp(self.logstd_head(h).clamp(-2.0, 0.2))
        eps = torch.randn_like(std)
        act = torch.tanh(raw_mean + std * eps)
        ent = 0.5 + 0.5 * math.log(2 * math.pi) + torch.log(std + 1e-6)
        return act, ent.mean(dim=-1)


# ----------------------------------------------------------------------
# Lifelong Stream Buffer + Reservoir + Precursor-Indexed Flashback Memory
# ----------------------------------------------------------------------

class LifelongFlashbackMemory:
    """Zero-reset continuous memory: stream ring + stratified reservoir + precursor flashbacks."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        d_model: int = 256,
        stream_capacity: int = 60_000,
        max_flashbacks: int = 384,
        snip_len: int = 32,
    ) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.d_model = d_model
        self.stream_cap = stream_capacity
        self.max_flashbacks = max_flashbacks
        self.snip_len = snip_len

        self.obs_ring = np.zeros((stream_capacity, obs_dim), dtype=np.float32)
        self.act_ring = np.zeros((stream_capacity, act_dim), dtype=np.float32)
        self.shout_ring = np.zeros(stream_capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.total_pushed = 0

        # Precursor-indexed impressive memories / frontier landmarks
        self.flashbacks: list[dict[str, Any]] = []
        self._last_fb_step = -1000

    def push_step(self, obs: np.ndarray, act: np.ndarray, shout: float) -> None:
        self.obs_ring[self.ptr] = obs
        self.act_ring[self.ptr] = act
        self.shout_ring[self.ptr] = shout
        self.ptr = (self.ptr + 1) % self.stream_cap
        self.size = min(self.size + 1, self.stream_cap)
        self.total_pushed += 1

    def can_sample(self, seq_len: int) -> bool:
        return self.size >= seq_len + 8

    def get_recent_window(self, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = min(length, self.size)
        idxs = (np.arange(self.ptr - n, self.ptr) % self.stream_cap)
        return self.obs_ring[idxs].copy(), self.act_ring[idxs].copy(), self.shout_ring[idxs].copy()

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        triggered_fb_indices: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mix live continuous stream chunks with lifelong flashback episodes (prevents forgetting!)."""
        ob_batch, ac_batch, sh_batch = [], [], []
        n_fb = 0
        if self.flashbacks and seq_len <= self.snip_len:
            n_fb = min(batch_size // 3, len(self.flashbacks))

        # Include cue-triggered flashbacks first (just-in-time local world-model refresh!)
        chosen_fb: list[int] = []
        if triggered_fb_indices and n_fb > 0:
            for idx in triggered_fb_indices:
                if 0 <= idx < len(self.flashbacks) and len(chosen_fb) < n_fb:
                    chosen_fb.append(idx)
        while len(chosen_fb) < n_fb:
            chosen_fb.append(random.randrange(len(self.flashbacks)))

        for idx in chosen_fb:
            fb = self.flashbacks[idx]
            s0 = 0 if self.snip_len == seq_len else random.randint(0, self.snip_len - seq_len)
            ob_batch.append(fb["obs"][s0 : s0 + seq_len])
            ac_batch.append(fb["act"][s0 : s0 + seq_len])
            if "shouts" in fb and len(fb["shouts"]) >= s0 + seq_len:
                sh_batch.append(fb["shouts"][s0 : s0 + seq_len])
            else:
                sh_batch.append(np.full(seq_len, float(fb.get("peak_shout", 0.4)) * 0.35, dtype=np.float32))

        # Remaining sequences sampled uniformly across the valid continuous ring buffer
        n_stream = batch_size - len(ob_batch)
        max_offset = self.size - seq_len
        start_base = (self.ptr - self.size) % self.stream_cap
        for _ in range(n_stream):
            if random.random() < 0.30 and max_offset > 2000:
                off = random.randint(max(0, max_offset - 2000), max_offset)
            else:
                off = random.randint(0, max_offset)
            idxs = (np.arange(start_base + off, start_base + off + seq_len) % self.stream_cap)
            ob_batch.append(self.obs_ring[idxs])
            ac_batch.append(self.act_ring[idxs])
            sh_batch.append(self.shout_ring[idxs])

        return np.stack(ob_batch, axis=0), np.stack(ac_batch, axis=0), np.stack(sh_batch, axis=0)

    @torch.no_grad()
    def maybe_record_flashback(
        self,
        step: int,
        pre_z: torch.Tensor,         # (D,) state ~16 steps before shout/event
        target_z: torch.Tensor,      # (D,) state at shout/frontier event
        obs_snip: np.ndarray,        # (snip_len, D_o)
        act_snip: np.ndarray,        # (snip_len, A)
        shout_snip: np.ndarray,      # (snip_len,)
        shout_score: float,
        q_critic: QuasimetricCritic,
        observer_summary: dict[str, Any],
    ) -> tuple[bool, bool]:
        """Store impressive experiences & new quasimetric landmarks (protects rarest discoveries!)."""
        if len(obs_snip) < self.snip_len or step - self._last_fb_step < 16:
            return False, False

        pz = pre_z.detach().float()
        tz = target_z.detach().float()

        is_new_landmark = False
        min_mutual_d = 10.0
        if not self.flashbacks:
            is_new_landmark = True
        else:
            bank_z = torch.stack([fb["target_z"].to(tz.device) for fb in self.flashbacks], dim=0)
            d_from_bank = q_critic(bank_z, tz.unsqueeze(0).expand_as(bank_z))
            d_to_bank = q_critic(tz.unsqueeze(0).expand_as(bank_z), bank_z)
            min_mutual_d = float(torch.minimum(d_from_bank, d_to_bank).min().item())
            if min_mutual_d > 2.4:
                is_new_landmark = True

        recent_shouts = self.shout_ring[: self.size]
        p92 = float(np.percentile(recent_shouts[-4000:], 92)) if self.size >= 100 else 0.5
        is_big_shout = shout_score > max(0.35, p92)

        if not (is_new_landmark or is_big_shout):
            return False, False

        self._last_fb_step = step
        clean_obs = {
            k: round(float(v), 3)
            for k, v in observer_summary.items()
            if isinstance(v, (int, float, np.floating, np.integer))
        }
        entry = {
            "step": int(step),
            "pre_z": pz.cpu(),
            "target_z": tz.cpu(),
            "obs": obs_snip[-self.snip_len :].astype(np.float32).copy(),
            "act": act_snip[-self.snip_len :].astype(np.float32).copy(),
            "shouts": shout_snip[-self.snip_len :].astype(np.float32).copy(),
            "peak_shout": float(shout_score),
            "unresolved_u": float(max(0.25, shout_score)),
            "v_info": float(max(0.5, shout_score)),
            "rarity": float(np.clip(min_mutual_d / 2.5, 0.7, 3.0)),
            "covered": False,
            "visits": 0,
            "observer": clean_obs,
        }

        if len(self.flashbacks) < self.max_flashbacks:
            self.flashbacks.append(entry)
        else:
            # Protect top-25% rarest quasimetric landmarks from eviction so rare postures stay forever!
            rarities = np.array([fb.get("rarity", 1.0) for fb in self.flashbacks], dtype=np.float32)
            r_protect = float(np.percentile(rarities, 75))
            candidates = [i for i, fb in enumerate(self.flashbacks) if fb.get("rarity", 1.0) <= r_protect]
            if not candidates:
                candidates = list(range(len(self.flashbacks)))
            evict_idx = min(
                candidates,
                key=lambda i: (0.2 if self.flashbacks[i].get("covered", False) else 1.0)
                * self.flashbacks[i].get("v_info", 0.5)
                * self.flashbacks[i].get("rarity", 1.0),
            )
            self.flashbacks[evict_idx] = entry
        return True, is_new_landmark

    @torch.no_grad()
    def query_precursor_flashbacks(
        self, z_cur: torch.Tensor, horizon: int, top_k: int = 3
    ) -> tuple[list[int], torch.Tensor | None]:
        """Associative recall: match `z_cur` against precursor keys -> flashed-back action sequences."""
        if not self.flashbacks:
            return [], None
        device = z_cur.device
        pre_bank = torch.stack([fb["pre_z"] for fb in self.flashbacks], dim=0).to(device)
        zn = F.normalize(z_cur.detach().float().view(1, -1), dim=-1)
        bn = F.normalize(pre_bank.float(), dim=-1)
        sims = (zn * bn).sum(dim=-1)  # (M,)

        k = min(top_k, len(self.flashbacks))
        vals, idxs = torch.topk(sims, k=k)
        matched_ids: list[int] = []
        act_seqs: list[torch.Tensor] = []
        half = self.snip_len // 2
        for v, idx_t in zip(vals.tolist(), idxs.tolist()):
            if v >= 0.68:
                matched_ids.append(int(idx_t))
                a_np = self.flashbacks[int(idx_t)]["act"]
                # Take action segment starting from the precursor point (mid-snippet onward)
                seg = a_np[max(0, self.snip_len - horizon) :] if horizon > half else a_np[half - 2 : half - 2 + horizon]
                if len(seg) < horizon:
                    pad = np.repeat(seg[-1:], horizon - len(seg), axis=0)
                    seg = np.concatenate([seg, pad], axis=0)
                act_seqs.append(torch.as_tensor(seg[:horizon], dtype=torch.float32, device=device))

        if not act_seqs:
            return [], None
        return matched_ids, torch.stack(act_seqs, dim=0)

    @torch.no_grad()
    def audit_coverage_and_pick_frontier(
        self,
        wm: AdaptiveRecursiveWorldModel,
        obs_rms: RunningMeanStd,
        q_critic: QuasimetricCritic,
        actor: ClosedLoopGoalActor,
        z_cur: torch.Tensor,
        device: torch.device,
        info_critic: InfoValueCritic | None = None,
    ) -> tuple[int | None, int]:
        """Re-encode memories, mark predictable+reachable ones `covered`, & rank uncovered potential."""
        M = len(self.flashbacks)
        if M == 0:
            return None, 0

        half = self.snip_len // 2
        snips_o = np.stack([fb["obs"] for fb in self.flashbacks], axis=0)
        snips_a = np.stack([fb["act"] for fb in self.flashbacks], axis=0)
        o_norm = obs_rms.normalize(snips_o.reshape(-1, self.obs_dim)).reshape(M, self.snip_len, self.obs_dim)
        o_sym = symlog(torch.as_tensor(o_norm, dtype=torch.float32, device=device))
        a_t = torch.as_tensor(snips_a, dtype=torch.float32, device=device)

        z_seq = wm.advance_level0_sequence(o_sym, a_t)
        pre_zs = z_seq[:, max(0, half - 4)]
        tgt_zs = z_seq[:, -1]
        v_infos = info_critic(tgt_zs).cpu().numpy() if info_critic is not None else np.ones(M, dtype=np.float32)

        for i in range(M):
            self.flashbacks[i]["pre_z"] = pre_zs[i].detach().cpu()
            self.flashbacks[i]["target_z"] = tgt_zs[i].detach().cpu()
            self.flashbacks[i]["v_info"] = float(v_infos[i])

        K = wm.num_models
        u_acc = torch.zeros(M, device=device)
        for p_idx in range(4):
            if p_idx == 0:
                a_probe = a_t[:, -1]
            else:
                a_probe = torch.clamp(a_t[:, -1] + 0.25 * torch.randn(M, self.act_dim, device=device), -1.0, 1.0)
            zk = tgt_zs.unsqueeze(0).expand(K, M, wm.d_model)
            ak = a_probe.unsqueeze(0).expand(K, M, self.act_dim)
            ok = o_sym[:, -1].unsqueeze(0).expand(K, M, self.obs_dim)
            zn_k, on_k = wm.predict_level0_ensemble(zk, ak, ok)
            u_acc = u_acc + wm.epistemic_uncertainty(on_k - ok, zn_k) / 4.0

        z_im = z_seq[:, max(0, self.snip_len - 9)].clone()
        im_u_max = torch.zeros(M, device=device)
        for _ in range(8):
            a_im, _ = actor(z_im, tgt_zs)
            z_im, u_step = wm.imagine_mean_step(z_im, a_im)
            im_u_max = torch.maximum(im_u_max, u_step)
        d_rem = q_critic(z_im, tgt_zs)

        d_mat = q_critic.pairwise_matrix(tgt_zs, tgt_zs)
        d_mat.fill_diagonal_(1e6)
        k_nn = min(4, max(1, M - 1))
        knn_d = torch.topk(d_mat, k=k_nn, dim=-1, largest=False).values.mean(dim=-1)
        knn_norm = knn_d / (knn_d.mean() + 1e-4)

        u_np = u_acc.cpu().numpy()
        u_q35 = float(np.percentile(u_np, 35)) if M >= 8 else 0.04
        u_thresh = max(0.04, u_q35, 1.15 * float(wm.ema_u0.item()))
        covered_cnt = 0
        for i in range(M):
            ui = float(u_np[i])
            self.flashbacks[i]["unresolved_u"] = ui
            self.flashbacks[i]["rarity"] = float(torch.clamp(knn_norm[i], 0.4, 3.5).item())
            is_cov = (ui <= u_thresh) and (float(im_u_max[i].item()) <= 1.35 * u_thresh) and (float(d_rem[i].item()) <= 3.8)
            self.flashbacks[i]["covered"] = bool(is_cov)
            if is_cov:
                covered_cnt += 1

        d_from_cur = q_critic(z_cur.expand(M, -1), tgt_zs).cpu().numpy()
        scores = np.zeros(M, dtype=np.float64)
        for i, fb in enumerate(self.flashbacks):
            cov_mult = 0.05 if fb["covered"] else 1.0
            reach_factor = math.exp(-0.03 * min(float(d_from_cur[i]), 65.0))
            info_pot = fb.get("v_info", 0.5) + fb["unresolved_u"]
            scores[i] = cov_mult * (info_pot + 0.02) * (fb["rarity"] ** 1.25) * reach_factor

        if float(scores.max()) <= 0.0:
            return None, covered_cnt
        chosen = int(np.argmax(scores))
        return chosen, covered_cnt

    def state_dict(self) -> dict[str, Any]:
        return {
            "obs_ring": self.obs_ring[: self.size].copy(),
            "act_ring": self.act_ring[: self.size].copy(),
            "shout_ring": self.shout_ring[: self.size].copy(),
            "total_pushed": self.total_pushed,
            "last_fb_step": self._last_fb_step,
            "flashbacks": self.flashbacks,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        ob = np.asarray(state["obs_ring"], dtype=np.float32)
        ac = np.asarray(state["act_ring"], dtype=np.float32)
        sh = np.asarray(state["shout_ring"], dtype=np.float32)
        n = min(len(ob), self.stream_cap)
        self.obs_ring[:n] = ob[-n:]
        self.act_ring[:n] = ac[-n:]
        self.shout_ring[:n] = sh[-n:]
        self.size = n
        self.ptr = n % self.stream_cap
        self.total_pushed = int(state.get("total_pushed", n))
        self._last_fb_step = int(state.get("last_fb_step", 0))
        self.flashbacks = []
        for fb in state.get("flashbacks", []):
            d = dict(fb)
            if isinstance(d.get("pre_z"), torch.Tensor):
                d["pre_z"] = d["pre_z"].detach().cpu()
            if isinstance(d.get("target_z"), torch.Tensor):
                d["target_z"] = d["target_z"].detach().cpu()
            self.flashbacks.append(d)


# ----------------------------------------------------------------------
# Quasimetric + Closed-Loop Imagination Policy Training Updates
# ----------------------------------------------------------------------

def update_quasimetric_info_and_actor_in_imagination(
    wm: AdaptiveRecursiveWorldModel,
    q_critic: QuasimetricCritic,
    info_critic: InfoValueCritic,
    actor: ClosedLoopGoalActor,
    q_opt: torch.optim.Optimizer,
    info_opt: torch.optim.Optimizer,
    actor_opt: torch.optim.Optimizer,
    z_seq: torch.Tensor,         # (B, T_a, D) detached Level-0 beliefs from batch
    act_seq: torch.Tensor,       # (B, T_a, A)
    shout_seq: torch.Tensor,     # (B, T_a - 1) multi-level realized shouts
    memory: LifelongFlashbackMemory,
    imag_horizon: int = 12,
) -> dict[str, float]:
    B, T_a, D = z_seq.shape
    device = z_seq.device

    # ---- 1. Quasimetric Temporal Distance Update (QRL objective) ----
    z_t1 = z_seq[:, :-1].reshape(-1, D)
    z_n1 = z_seq[:, 1:].reshape(-1, D)
    a_1 = act_seq[:, :-1].reshape(-1, wm.act_dim)
    step_cost1 = 1.0 + 0.10 * a_1.pow(2).mean(dim=-1)
    d_1 = q_critic(z_t1, z_n1)
    ub_loss1 = F.relu(d_1 - step_cost1).pow(2).mean()

    z_t3 = z_seq[:, :-3].reshape(-1, D)
    z_n3 = z_seq[:, 3:].reshape(-1, D)
    d_3 = q_critic(z_t3, z_n3)
    ub_loss3 = F.relu(d_3 - 3.2).pow(2).mean()

    pool_z = z_t1
    if memory.flashbacks:
        fb_z = torch.stack([fb["target_z"] for fb in memory.flashbacks], dim=0).to(device)
        pool_z = torch.cat([pool_z, fb_z], dim=0)
    idx_a = torch.randint(0, pool_z.shape[0], (256,), device=device)
    idx_b = torch.randint(0, pool_z.shape[0], (256,), device=device)
    d_rand = q_critic(pool_z[idx_a], pool_z[idx_b])
    sep_obj = (22.0 * torch.log1p(d_rand / 22.0) - 0.015 * F.relu(d_rand - 55.0).pow(2)).mean()

    lam = F.softplus(q_critic.lagrange_log) + 5.0
    ub_viol = ub_loss1 + 0.35 * ub_loss3 - 0.03
    q_loss = -sep_obj + lam.detach() * (ub_loss1 + 0.35 * ub_loss3) - q_critic.lagrange_log * ub_viol.detach()

    q_opt.zero_grad()
    q_loss.backward()
    nn.utils.clip_grad_norm_(q_critic.parameters(), 3.0)
    q_opt.step()
    with torch.no_grad():
        q_critic.lagrange_log.clamp_(-1.0, 5.0)

    # ---- 1b. Lifelong Information Value V_info(z) TD Update ----
    r_info = torch.clamp(shout_seq.reshape(-1), min=0.0, max=6.0)
    with torch.no_grad():
        v_next = info_critic.forward_target(z_n1)
        v_td = r_info + 0.96 * v_next
    v_pred = info_critic(z_t1)
    info_loss = F.smooth_l1_loss(v_pred, v_td)
    info_opt.zero_grad()
    info_loss.backward()
    nn.utils.clip_grad_norm_(info_critic.parameters(), 3.0)
    info_opt.step()
    info_critic.update_ema(tau=0.02)

    # ---- 2. Closed-Loop Policy Training 100% in Differentiable Latent Imagination ----
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in q_critic.parameters():
        p.requires_grad_(False)

    n_im = 48
    starts = pool_z[torch.randint(0, pool_z.shape[0], (n_im,), device=device)].detach()
    if len(memory.flashbacks) >= 4:
        fb_all = torch.stack([fb["target_z"] for fb in memory.flashbacks], dim=0).to(device)
        g_fb = fb_all[torch.randint(0, fb_all.shape[0], (n_im // 2,), device=device)]
        g_st = pool_z[torch.randint(0, pool_z.shape[0], (n_im - n_im // 2,), device=device)]
        goals = torch.cat([g_fb, g_st], dim=0).detach()
    else:
        goals = pool_z[torch.randint(0, pool_z.shape[0], (n_im,), device=device)].detach()

    z_cur = starts
    a_prev = torch.zeros(n_im, wm.act_dim, device=device)
    cum_u = torch.zeros(n_im, device=device)
    actor_obj = torch.zeros((), device=device)
    u_ref = max(0.04, float(wm.ema_u0.item()))

    for tau in range(imag_horizon):
        act_tau, ent_tau = actor.sample_reparam(z_cur, goals)
        z_next, u_step = wm.imagine_mean_step(z_cur, act_tau)
        cum_u = cum_u + (u_step.detach() / (u_ref * 4.0))
        trust_w = torch.exp(-torch.clamp(cum_u, max=4.0))

        # Minimize temporal distance AT EVERY STEP so policy BOTH reaches and SUSTAINS goals quietly!
        d_goal = q_critic(z_next, goals)
        ctrl_cost = 0.03 * act_tau.pow(2).mean(dim=-1) + 0.06 * (act_tau - a_prev).pow(2).mean(dim=-1)
        step_loss = trust_w * (d_goal + ctrl_cost - 0.012 * ent_tau)
        actor_obj = actor_obj + (0.96 ** tau) * step_loss.mean()

        z_cur = z_next
        a_prev = act_tau

    actor_opt.zero_grad()
    actor_obj.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
    actor_opt.step()

    for p in wm.parameters():
        p.requires_grad_(True)
    for p in q_critic.parameters():
        p.requires_grad_(True)

    return {
        "d_med": float(d_rand.detach().median().item()),
        "d1": float(d_1.detach().mean().item()),
        "v_info": float(v_pred.detach().mean().item()),
        "act_loss": float(actor_obj.item()),
    }


# ----------------------------------------------------------------------
# Top-Down Recursive Multi-Level Planner + Autonomous Goal Decision
# ----------------------------------------------------------------------

@torch.no_grad()
def plan_recursive_hierarchy(
    wm: AdaptiveRecursiveWorldModel,
    live_hier: LiveHierarchyState,
    q_critic: QuasimetricCritic,
    info_critic: InfoValueCritic,
    actor: ClosedLoopGoalActor,
    z_cur: torch.Tensor,                        # (1, D)
    obs_cur_sym: torch.Tensor,                  # (1, D_o)
    hold_action: torch.Tensor,                  # (1, A)
    memory_frontier_goal: torch.Tensor | None,  # (1, D) best uncovered flashback candidate
    memory_frontier_pot: float,
    flashback_acts: torch.Tensor | None,        # (F, H, A)
    prev_plan: torch.Tensor | None = None,      # (H, A)
    user_override_goal: torch.Tensor | None = None,
    cov_z_bank: torch.Tensor | None = None,     # (M_cov, D) covered landmarks C for D_cov(z)
    ablation: str = "none",                     # "none" (full v6) or "flat_shout" (Level-0 BALD baseline)
    n_plan: int = 384,
    horizon: int = 18,
    n_knots: int = 6,
) -> tuple[torch.Tensor, float, int]:
    """Event-latched top-down recursive planner + Quasimetric Frontier Expansion D_cov(z).

    Zero hardcoded mode switches & zero wire/morphology assumptions.
    Returns `(best_motor_plan: (H, A), expected_ig0: float, active_planning_depth: int)`.
    """
    device = z_cur.device
    A = wm.act_dim
    K = wm.num_models
    H = horizon
    kn = min(n_knots, H)
    use_amp = device.type == "cuda"
    is_flat_ablation = ablation == "flat_shout"

    live_hier.sync_depth(wm)
    # Self-calibrated world-model multi-step competence in [0, 1] (0 at birth -> ~0.8 once calibrated!)
    alpha_cal = 0.0 if is_flat_ablation else float(np.clip(1.0 - float(wm.ema_os6.item()), 0.0, 0.90))

    # ---- Phase 1: Event-Latched Top-Down Macro-Planning Cascade (Level L_top -> ... -> Level 1) ----
    if is_flat_ablation or alpha_cal < 0.15:
        top_idx = -1
        active_depth = 1
    else:
        mature_idxs = [i for i, lv in enumerate(wm.higher_levels) if lv.is_mature]
        top_idx = max(mature_idxs) if mature_idxs else -1
        active_depth = top_idx + 2 if top_idx >= 0 else 1

    parent_subgoal: torch.Tensor | None = None
    parent_conf: float = 0.0

    if top_idx >= 0:
        N_hi = 128
        H_hi = 4
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for idx in range(top_idx, -1, -1):
                lvl = wm.higher_levels[idx]
                z_lower_now = z_cur if idx == 0 else live_hier.z_levels[idx - 1]
                latched_g = live_hier.latched_subgoal[idx]
                max_hold = 10 * (2 ** min(idx, 3))

                # Keep latched subgoal until Level idx's event clock fires, subgoal is reached, or timeout!
                if latched_g is not None and live_hier.latched_age[idx] < max_hold:
                    if idx == 0:
                        reached = float(q_critic(z_lower_now, latched_g).item()) <= 2.2
                    else:
                        reached = float(torch.sqrt((z_lower_now - latched_g).pow(2).mean() + 1e-6).item()) <= 0.25
                    if not reached:
                        live_hier.latched_age[idx] += 1
                        parent_subgoal = latched_g
                        parent_conf = live_hier.latched_conf[idx]
                        continue

                z_start = live_hier.z_levels[idx].expand(N_hi, -1)
                c_seq = lvl.sample_macro_intentions(z_start, H_hi)  # (N_hi, H_hi, D_s)
                zk = z_start.unsqueeze(0).expand(K, N_hi, wm.d_model).contiguous()
                w_post = lvl.posterior_weights().view(K, 1, 1)

                cum_u_hi = torch.zeros(N_hi, device=device, dtype=torch.float32)
                hi_score = torch.zeros(N_hi, device=device, dtype=torch.float32)
                step0_z_below = z_start
                step0_trust = torch.ones(N_hi, device=device, dtype=torch.float32)

                for m in range(H_hi):
                    cm = c_seq[:, m, :]
                    cm_k = cm.unsqueeze(0).expand(K, N_hi, wm.d_shout)
                    pzk, psk = lvl.predict_next_event(zk, cm_k)
                    ig_m = lvl.hypothesis_splitting_ig(pzk, psk).float()
                    trust_m = torch.exp(-torch.clamp(cum_u_hi, max=4.0))

                    z_below_m = F.layer_norm((w_post * pzk.float()).sum(dim=0), (wm.d_model,))
                    if m == 0:
                        step0_z_below = z_below_m
                        step0_trust = trust_m

                    step_val = ig_m
                    if idx == 0:
                        step_val = step_val + 0.40 * info_critic(z_below_m).float()
                        if cov_z_bank is not None and cov_z_bank.shape[0] > 0:
                            dcov_m = q_critic.pairwise_matrix(cov_z_bank, z_below_m).min(dim=0).values.float()
                            step_val = step_val + 0.30 * torch.clamp(dcov_m, max=35.0)

                    zk = lvl.advance_state(
                        zk.reshape(K * N_hi, -1),
                        pzk.reshape(K * N_hi, -1),
                        psk.reshape(K * N_hi, -1),
                        cm_k.reshape(K * N_hi, -1),
                    ).reshape(K, N_hi, -1)

                    if parent_subgoal is not None and parent_conf > 1e-3:
                        z_self_m = F.layer_norm((w_post * zk.float()).sum(dim=0), (wm.d_model,))
                        d_par = torch.sqrt((z_self_m - parent_subgoal).pow(2).mean(dim=-1) + 1e-6)
                        step_val = step_val - parent_conf * 2.5 * d_par

                    hi_score = hi_score + (0.92 ** m) * trust_m * step_val
                    cum_u_hi = cum_u_hi + ig_m * 0.6

                top_hv, top_hi = torch.topk(hi_score, k=12)
                wh = F.softmax((top_hv - top_hv.max()) * 3.0, dim=-1)
                parent_subgoal = F.layer_norm(
                    (wh.unsqueeze(-1) * step0_z_below[top_hi]).sum(dim=0, keepdim=True),
                    (wm.d_model,),
                )
                raw_conf = float(np.clip(1.0 - lvl.loss_ratio, 0.0, 0.85))
                parent_conf = raw_conf * float((wh * step0_trust[top_hi]).sum().item())
                live_hier.latched_subgoal[idx] = parent_subgoal.detach()
                live_hier.latched_conf[idx] = parent_conf
                live_hier.latched_age[idx] = 1

    # ---- Phase 2: Autonomous Self-Chosen Goal Arbitration (or Viewer Override) ----
    if user_override_goal is not None:
        g0 = user_override_goal
        w_g0 = 1.0
    elif is_flat_ablation:
        g0 = None
        w_g0 = 0.0
    else:
        g0 = parent_subgoal
        w_g0 = parent_conf
        if memory_frontier_goal is not None and memory_frontier_pot > 0.0:
            hier_pot = (
                w_g0 * float(info_critic(parent_subgoal).item())
                if (parent_subgoal is not None and w_g0 > 0.02)
                else 0.0
            )
            if memory_frontier_pot > hier_pot * 1.10:
                g0 = memory_frontier_goal
                w_g0 = float(np.clip(0.35 + 0.35 * math.tanh(memory_frontier_pot * 0.5), 0.30, 0.88))

    # ---- Phase 3: Level-0 Closed-Loop + Flashback + Causal Imagination Execution ----
    cands: list[torch.Tensor] = []

    if not is_flat_ablation and alpha_cal >= 0.12:
        pol_frac = 0.15 + 0.22 * alpha_cal
        n_pol_tot = int(n_plan * pol_frac)
        n_quiet = n_pol_tot // 2
        n_exp_pol = n_pol_tot - n_quiet
        if n_pol_tot > 0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                g_rep = (g0 if g0 is not None else z_cur).expand(n_pol_tot, -1)
                z_p = z_cur.expand(n_pol_tot, -1).clone()
                res_q = 0.05 * torch.randn(n_quiet, kn, A, device=device)
                if n_quiet > 0:
                    res_q[0].zero_()
                res_e = 0.32 * torch.randn(n_exp_pol, kn, A, device=device)
                res_h = knots_to_horizon(torch.cat([res_q, res_e], dim=0), H)
                pol_acts = []
                for tau in range(H):
                    m_a, _ = actor(z_p, g_rep)
                    a_step = torch.clamp(m_a.float() + res_h[:, tau], -1.0, 1.0)
                    pol_acts.append(a_step)
                    z_p, _ = wm.imagine_mean_step(z_p, a_step)
            cands.append(torch.stack(pol_acts, dim=1))

        if flashback_acts is not None and flashback_acts.shape[0] > 0:
            fb_h = flashback_acts[:, :H]
            if fb_h.shape[1] < H:
                fb_h = torch.cat([fb_h, fb_h[:, -1:].expand(-1, H - fb_h.shape[1], -1)], dim=1)
            n_fb_rep = min(48, n_plan // 6)
            idx_f = torch.arange(n_fb_rep, device=device) % fb_h.shape[0]
            noise_f = 0.18 * knots_to_horizon(torch.randn(n_fb_rep, kn, A, device=device), H)
            noise_f[: fb_h.shape[0]].zero_()
            cands.append(torch.clamp(fb_h[idx_f] + noise_f, -1.0, 1.0))

    if prev_plan is not None and prev_plan.shape[0] >= H:
        shifted = torch.cat([prev_plan[1:H], prev_plan[H - 1 : H]], dim=0)
        n_warm = n_plan // 7
        w_noise = 0.22 * knots_to_horizon(torch.randn(n_warm, kn, A, device=device), H)
        w_noise[0].zero_()
        cands.append(torch.clamp(shifted.unsqueeze(0) + w_noise, -1.0, 1.0))

    rem = n_plan - sum(c.shape[0] for c in cands)
    n_sparse = rem // 2
    n_macro = rem - n_sparse

    if n_sparse > 0:
        mask = sample_sparse_causal_mask((n_sparse,), A, device)
        k_sp = hold_action.view(1, 1, A) + 0.65 * torch.randn(n_sparse, kn, A, device=device) * mask
        cands.append(torch.clamp(knots_to_horizon(k_sp, H), -1.0, 1.0))

    if n_macro > 0:
        k_mac = torch.empty(n_macro, kn, A, device=device).uniform_(-1.0, 1.0)
        half_m = n_macro // 2
        if half_m > 0:
            t_grid = torch.linspace(0.0, math.pi * 2.0, H, device=device).view(1, H, 1)
            freqs = torch.empty(half_m, 1, 1, device=device).uniform_(0.6, 1.8)
            phases = torch.empty(half_m, 1, A, device=device).uniform_(0.0, math.pi * 2.0)
            amps = torch.empty(half_m, 1, A, device=device).uniform_(0.60, 1.0)
            waves = torch.clamp(amps * torch.sin(freqs * t_grid + phases), -1.0, 1.0)
            mac_h = torch.cat([waves, knots_to_horizon(k_mac[half_m:], H)], dim=0)
        else:
            mac_h = knots_to_horizon(k_mac, H)
        cands.append(mac_h)

    actions_h = torch.cat(cands, dim=0)[:n_plan]
    N = actions_h.shape[0]
    u_ref = max(0.04, float(wm.ema_u0.item()))
    w0_post = wm.level0_posterior().view(K, 1, 1)
    has_cov_bank = (not is_flat_ablation) and (cov_z_bank is not None) and (cov_z_bank.shape[0] > 0)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        z_k = z_cur.expand(N, -1).unsqueeze(0).expand(K, N, -1).contiguous()
        o_k = obs_cur_sym.expand(N, -1).unsqueeze(0).expand(K, N, -1).contiguous()
        prev_a = hold_action.expand(N, -1)

        cum_untrust = torch.zeros(N, device=device, dtype=torch.float32)
        ig_acc = torch.zeros(N, device=device, dtype=torch.float32)
        vinfo_acc = torch.zeros(N, device=device, dtype=torch.float32)
        dcov_acc = torch.zeros(N, device=device, dtype=torch.float32)
        goal_cost_acc = torch.zeros(N, device=device, dtype=torch.float32)
        ctrl_cost_acc = torch.zeros(N, device=device, dtype=torch.float32)

        for tau in range(H):
            a_step = actions_h[:, tau, :]
            ak = a_step.unsqueeze(0).expand(K, N, A)
            o_prev = o_k
            z_k, o_k = wm.predict_level0_ensemble(z_k, ak, o_prev)

            u_tau = wm.epistemic_uncertainty(o_k - o_prev, z_k).float()
            trust_w = torch.exp(-torch.clamp(cum_untrust, max=4.5))
            disc = (0.97 ** tau) * trust_w

            ig_acc = ig_acc + disc * u_tau
            cum_untrust = cum_untrust + u_tau / (u_ref * 3.5)

            if not is_flat_ablation:
                z_mean = F.layer_norm((w0_post * z_k.float()).sum(dim=0), (wm.d_model,))
                vinfo_acc = vinfo_acc + disc * info_critic(z_mean).float()

                if has_cov_bank and (tau % 4 == 3 or tau == H - 1):
                    d_from_cov = q_critic.pairwise_matrix(cov_z_bank, z_mean).min(dim=0).values.float()
                    dcov_acc = dcov_acc + disc * torch.clamp(d_from_cov, max=40.0)

                if g0 is not None and w_g0 > 1e-3:
                    goal_cost_acc = goal_cost_acc + disc * q_critic(z_mean, g0.expand(N, -1)).float()

            jerk = 0.25 * (a_step - prev_a).float().pow(2).mean(dim=-1)
            power = a_step.float().pow(2).mean(dim=-1)
            ctrl_cost_acc = ctrl_cost_acc + disc * (0.08 * jerk + 0.04 * power)
            prev_a = a_step

    def _zscore(v: torch.Tensor) -> torch.Tensor:
        return (v - v.mean()) / (v.std() + 1e-5)

    if is_flat_ablation or alpha_cal < 0.05:
        scores = _zscore(ig_acc) - ctrl_cost_acc
    else:
        w_front = 0.45 * alpha_cal
        w_ig = 1.0 - w_front
        if has_cov_bank:
            explore_scores = (
                w_ig * _zscore(ig_acc)
                + (0.65 * w_front) * _zscore(dcov_acc)
                + (0.35 * w_front) * _zscore(vinfo_acc)
                - ctrl_cost_acc
            )
        else:
            explore_scores = w_ig * _zscore(ig_acc) + w_front * _zscore(vinfo_acc) - ctrl_cost_acc

        if g0 is not None and w_g0 > 1e-3:
            d_cur_g0 = float(q_critic(z_cur, g0).item())
            # Smooth distance-gated commitment scaled by WM self-calibration alpha_cal
            transit_w = float(np.clip((d_cur_g0 - 2.2) / 4.5, 0.15, 0.88)) * w_g0 * alpha_cal
            scores = (1.0 - transit_w) * explore_scores - transit_w * _zscore(goal_cost_acc) - 0.5 * transit_w * ctrl_cost_acc
        else:
            scores = explore_scores

    top_v, top_i = torch.topk(scores, k=min(20, N))
    w = F.softmax((top_v - top_v.max()) * 3.2, dim=-1).view(-1, 1, 1)
    best_plan = (w * actions_h[top_i]).sum(dim=0)
    best_u = float(ig_acc[top_i[0]].item() / H)
    return best_plan, best_u, active_depth


# Backward-compatible wrapper
@torch.no_grad()
def plan_immortal_step(
    wm: AdaptiveRecursiveWorldModel,
    q_critic: QuasimetricCritic,
    actor: ClosedLoopGoalActor,
    z_cur: torch.Tensor,
    obs_cur_sym: torch.Tensor,
    hold_action: torch.Tensor,
    mode: str = "auto",
    frontier_goal: torch.Tensor | None = None,
    recent_z_bank: torch.Tensor | None = None,
    flashback_acts: torch.Tensor | None = None,
    prev_plan: torch.Tensor | None = None,
    n_plan: int = 384,
    horizon: int = 18,
    n_knots: int = 6,
    live_hier: LiveHierarchyState | None = None,
    info_critic: InfoValueCritic | None = None,
) -> tuple[torch.Tensor, float]:
    lh = live_hier if live_hier is not None else LiveHierarchyState(wm, z_cur.device)
    ic = info_critic if info_critic is not None else InfoValueCritic(wm.d_model).to(z_cur.device)
    plan, bu, _ = plan_recursive_hierarchy(
        wm=wm,
        live_hier=lh,
        q_critic=q_critic,
        info_critic=ic,
        actor=actor,
        z_cur=z_cur,
        obs_cur_sym=obs_cur_sym,
        hold_action=hold_action,
        memory_frontier_goal=None,
        memory_frontier_pot=0.0,
        flashback_acts=flashback_acts,
        prev_plan=prev_plan,
        user_override_goal=frontier_goal,
        n_plan=n_plan,
        horizon=horizon,
        n_knots=n_knots,
    )
    return plan, bu


# ----------------------------------------------------------------------
# Diagnostic Plots & Snapshot Persistence
# ----------------------------------------------------------------------

def save_immortal_plots(history: dict[str, list[float]], out_path: Path) -> None:
    if not history["step"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    steps = np.array(history["step"]) / 1000.0

    axes[0, 0].plot(steps, history["regimes"], color="#2ecc71", linewidth=2.2, label="Physical Regimes")
    ax_cov = axes[0, 0].twinx()
    ax_cov.plot(steps, history["flashbacks"], color="#2980b9", linestyle="--", label="Flashback Landmarks")
    ax_cov.plot(steps, history["covered_fb"], color="#27ae60", linestyle=":", label="Covered in WM")
    ax_cov.set_ylabel("Flashbacks / Covered", color="#2980b9")
    axes[0, 0].set_title("State-Space Regimes Covered vs. Real Steps")
    axes[0, 0].set_xlabel("Immortal Real Steps (k)")
    axes[0, 0].set_ylabel("Distinct Physical Regimes", color="#2ecc71")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, history["os6_ratio"], color="#8e44ad", linewidth=2.0, label="6-Step Open-Loop Ratio")
    axes[0, 1].axhline(0.35, color="#95a5a6", linestyle=":", linewidth=1.0)
    ax_lv = axes[0, 1].twinx()
    ax_lv.plot(steps, history["levels"], color="#e74c3c", linestyle="--", linewidth=1.8, label="Hierarchy Depth")
    ax_lv.set_ylabel("Grown Recursive Levels L(t)", color="#e74c3c")
    axes[0, 1].set_title("Multi-Step WM Error Ratio (<1 beats baseline) & Depth")
    axes[0, 1].set_xlabel("Immortal Real Steps (k)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, history["win_max_head_z"], color="#f39c12", linewidth=2.0, label="Window Max Head Z")
    axes[1, 0].plot(steps, history["all_max_head_z"], color="#d35400", linestyle="--", label="All-Time Max Head Z")
    axes[1, 0].set_title("Head / Top Height (m) Across Single Immortal Life")
    axes[1, 0].set_xlabel("Immortal Real Steps (k)")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend(loc="lower right", fontsize=8)

    axes[1, 1].plot(steps, history["low_contact_pct"], color="#16a085", linewidth=2.0, label="<=3 Contacts %")
    ax_sp = axes[1, 1].twinx()
    ax_sp.plot(steps, history["win_travel"], color="#34495e", linestyle="--", label="Window Travel (m)")
    ax_sp.set_ylabel("Window Travel (m)", color="#34495e")
    axes[1, 1].set_title("Sparse-Contact / Upright % (<=3 Links Touching) & Travel")
    axes[1, 1].set_xlabel("Immortal Real Steps (k)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main Single-Life Immortal Loop (Zero Resets!)
# ----------------------------------------------------------------------

def train_immortal(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # max_steps=0 => ZERO resets (one continuous immortal lifetime!)
    env = BlindRobotEnv(
        robot=args.robot,
        max_steps=0,
        sensor_noise=args.sensor_noise,
        randomize_reset=False,
    )
    obs_dim = env.obs_dim
    act_dim = int(env.action_space.shape[0])

    # Optional wire-permutation test: randomly shuffle ALL sensor & actuator wires at birth!
    perm_rng = np.random.default_rng(args.seed + 991)
    if args.permute_channels:
        obs_perm = perm_rng.permutation(obs_dim).astype(np.int64)
        act_perm = perm_rng.permutation(act_dim).astype(np.int64)
        act_inv_perm = np.argsort(act_perm).astype(np.int64)
    else:
        obs_perm = np.arange(obs_dim, dtype=np.int64)
        act_perm = np.arange(act_dim, dtype=np.int64)
        act_inv_perm = np.arange(act_dim, dtype=np.int64)

    jnt_obs_dim = sum(1 if lim else 2 for lim in env._jnt_limited)
    config_proj = make_observer_config_projector(jnt_obs_dim, proj_dim=6)

    # Zero modality_slices passed — agent receives completely unlabeled scalar sensor channels!
    wm = AdaptiveRecursiveWorldModel(
        obs_dim=obs_dim,
        act_dim=act_dim,
        modality_slices=None,
        d_model=args.d_model,
        d_shout=args.d_shout,
        num_models=args.ensemble_size,
        max_higher_levels=args.max_higher_levels,
    ).to(device)
    q_critic = QuasimetricCritic(d_model=args.d_model).to(device)
    info_critic = InfoValueCritic(d_model=args.d_model).to(device)
    actor = ClosedLoopGoalActor(d_model=args.d_model, act_dim=act_dim, hidden=args.d_model).to(device)

    def _make_wm_optimizer(model: AdaptiveRecursiveWorldModel) -> torch.optim.AdamW:
        base_params = [
            p for name, p in model.named_parameters()
            if p.requires_grad and not name.startswith("higher_levels.")
        ] + list(model.higher_levels[0].parameters())
        opt = torch.optim.AdamW(base_params, lr=args.wm_lr, weight_decay=1e-4)
        for extra_lvl in list(model.higher_levels)[1:]:
            opt.add_param_group({"params": list(extra_lvl.parameters())})
        return opt

    wm_opt = _make_wm_optimizer(wm)
    q_opt = torch.optim.AdamW(q_critic.parameters(), lr=args.q_lr, weight_decay=1e-5)
    info_opt = torch.optim.AdamW(info_critic.parameters(), lr=args.q_lr, weight_decay=1e-4)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr, weight_decay=1e-4)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    memory = LifelongFlashbackMemory(
        obs_dim=obs_dim,
        act_dim=act_dim,
        d_model=args.d_model,
        stream_capacity=args.stream_capacity,
        max_flashbacks=args.max_flashbacks,
        snip_len=32,
    )
    live_hier = LiveHierarchyState(wm, device)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    museum = MovementMuseum(out_dir / "movements", robot=args.robot)

    history: dict[str, list[float]] = {
        "step": [],
        "regimes": [],
        "configs": [],
        "world_objs": [],
        "flashbacks": [],
        "covered_fb": [],
        "os6_ratio": [],
        "levels": [],
        "win_max_head_z": [],
        "all_max_head_z": [],
        "low_contact_pct": [],
        "win_travel": [],
    }
    discovered_regimes: set[tuple[int, int, int, int]] = set()
    discovered_configs: set[tuple[int, ...]] = set()
    discovered_obj_states: set[tuple[int, ...]] = set()
    max_ext_obj_disp = 0.0
    all_time_max_head_z = 0.0
    covered_count = 0
    active_frontier_idx: int | None = None
    frontier_hold_steps = 0
    boredom = 0.0

    global_step = 0
    h0_cur = wm.init_level0(1, device)
    z_cur = F.layer_norm(h0_cur, (args.d_model,))
    prev_act = torch.zeros(1, act_dim, device=device)

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        wm.ensure_num_higher_levels(int(ckpt.get("num_higher_levels", 1)), device)
        wm.load_state_dict(ckpt["wm"], strict=False)
        wm_opt = _make_wm_optimizer(wm)
        q_critic.load_state_dict(ckpt["q_critic"], strict=False)
        if "info_critic" in ckpt:
            info_critic.load_state_dict(ckpt["info_critic"], strict=False)
        actor.load_state_dict(ckpt["actor"], strict=False)
        if "wm_opt" in ckpt:
            try:
                wm_opt.load_state_dict(ckpt["wm_opt"])
            except ValueError:
                pass
        if "q_opt" in ckpt:
            q_opt.load_state_dict(ckpt["q_opt"])
        if "info_opt" in ckpt:
            info_opt.load_state_dict(ckpt["info_opt"])
        if "actor_opt" in ckpt:
            actor_opt.load_state_dict(ckpt["actor_opt"])
        obs_rms.load_state_dict(ckpt["obs_rms"])
        memory.load_state_dict(ckpt["memory"])
        live_hier.load_state_dict(ckpt["live_hier"], wm)
        h0_cur = ckpt.get("h0_cur", ckpt["z_cur"]).to(device)
        z_cur = ckpt["z_cur"].to(device)
        prev_act = ckpt["prev_act"].to(device)
        obs_raw = env.set_physics_snapshot(ckpt["physics_snapshot"])
        if "obs_perm" in ckpt:
            obs_perm = np.asarray(ckpt["obs_perm"], dtype=np.int64)
            act_perm = np.asarray(ckpt["act_perm"], dtype=np.int64)
            act_inv_perm = np.argsort(act_perm).astype(np.int64)
        obs = obs_raw[obs_perm]
        discovered_regimes = {tuple(x) for x in ckpt.get("discovered_regimes", [])}
        discovered_configs = {tuple(x) for x in ckpt.get("discovered_configs", [])}
        discovered_obj_states = {tuple(x) for x in ckpt.get("discovered_obj_states", [])}
        max_ext_obj_disp = float(ckpt.get("max_ext_obj_disp", 0.0))
        all_time_max_head_z = float(ckpt.get("all_time_max_head_z", 0.0))
        boredom = float(ckpt.get("boredom", 0.0))
        if isinstance(ckpt.get("history"), dict):
            for k_h in history:
                history[k_h] = list(ckpt["history"].get(k_h, []))
        global_step = int(ckpt["step"])
        if "py_rng" in ckpt:
            random.setstate(ckpt["py_rng"])
        if "np_rng" in ckpt:
            np.random.set_state(ckpt["np_rng"])
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"].cpu())
        print(
            f"Resumed IMMORTAL timeline seamlessly at step {global_step:,} "
            f"(0 perceived reset | levels={wm.total_levels} | flashbacks={len(memory.flashbacks)} | "
            f"regimes={len(discovered_regimes)})"
        )
    else:
        # Single birth of the immortal robot (the ONLY reset in its entire existence!)
        obs_raw, _ = env.reset(seed=args.seed)
        obs = obs_raw[obs_perm]
        obs_rms.update(obs[None])

    stop_requested = False

    def _handle_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        print("\n[Signal] Interrupt received — hibernating immortal snapshot cleanly before exit...")
        stop_requested = True

    old_sigint = signal.signal(signal.SIGINT, _handle_sigint)

    def _save_snapshot(is_milestone: bool = False) -> None:
        ckpt = {
            "algo": "immortal_shout",
            "step": global_step,
            "robot": args.robot,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "d_model": args.d_model,
            "d_shout": args.d_shout,
            "ensemble_size": args.ensemble_size,
            "max_higher_levels": args.max_higher_levels,
            "num_higher_levels": len(wm.higher_levels),
            "sensor_noise": args.sensor_noise,
            "wm": wm.state_dict(),
            "q_critic": q_critic.state_dict(),
            "info_critic": info_critic.state_dict(),
            "actor": actor.state_dict(),
            "wm_opt": wm_opt.state_dict(),
            "q_opt": q_opt.state_dict(),
            "info_opt": info_opt.state_dict(),
            "actor_opt": actor_opt.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "memory": memory.state_dict(),
            "live_hier": live_hier.state_dict(),
            "h0_cur": h0_cur.detach().cpu(),
            "z_cur": z_cur.detach().cpu(),
            "prev_act": prev_act.detach().cpu(),
            "physics_snapshot": env.get_physics_snapshot(),
            "ablation": args.ablation,
            "permute_channels": bool(args.permute_channels),
            "obs_perm": obs_perm,
            "act_perm": act_perm,
            "discovered_regimes": [list(r) for r in discovered_regimes],
            "discovered_configs": [list(c) for c in discovered_configs],
            "discovered_obj_states": [list(o) for o in discovered_obj_states],
            "max_ext_obj_disp": max_ext_obj_disp,
            "all_time_max_head_z": all_time_max_head_z,
            "boredom": boredom,
            "history": history,
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
        }
        torch.save(ckpt, out_dir / "latest.pt")
        if is_milestone:
            ms_k = global_step // 1000
            torch.save(ckpt, out_dir / f"step_{ms_k:04d}k.pt")
        save_immortal_plots(history, out_dir / "training_curves.png")

    target_total = global_step + args.total_steps
    start_step = global_step
    last_log = global_step
    last_save = global_step
    last_audit = global_step
    last_milestone = global_step // max(1, args.milestone_steps)
    last_record_clip_step = global_step - 500
    start_time = time.time()

    print(
        f"Starting IMMORTAL Universal Event-Quasimetric Explorer ({args.robot}) on {device} | "
        f"1 body, 0 resets | obs={obs_dim} act={act_dim} (unlabeled, permute={args.permute_channels}) | "
        f"ablation={args.ablation} | K={args.ensemble_size} | steps={args.total_steps:,}"
    )

    # Rolling continuous life buffers (no episodes!)
    z_hist: deque[torch.Tensor] = deque(maxlen=96)
    qpos_window: deque[np.ndarray] = deque(maxlen=180)
    win_head_z: deque[float] = deque(maxlen=2000)
    win_contacts: deque[int] = deque(maxlen=2000)
    win_speed: deque[float] = deque(maxlen=2000)
    win_shouts: deque[float] = deque(maxlen=500)
    win_modes: deque[str] = deque(maxlen=500)
    last_xy = env.data.body(env._root_name).xpos[:2].copy()
    win_travel_steps: deque[float] = deque(maxlen=2000)

    queued_plan: torch.Tensor | None = None
    chunk_ptr = 0
    prev_full_plan: torch.Tensor | None = None
    triggered_fb_ids: list[int] = []
    wm_stats = {"wm_loss": 0.0, "os6_ratio": 1.0, "u0": 0.08, "s0_rate": 0.5, "levels": 2.0, "top_ratio": 1.0}
    im_stats = {"d_med": 0.0, "d1": 0.0, "v_info": 0.0, "act_loss": 0.0}
    grad_debt = 0.0
    plan_depth = 1

    try:
        while global_step < target_total and not stop_requested:
            obs_rms.update(obs[None])
            obs_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))

            with torch.no_grad():
                h0_cur, z_cur = wm.advance_level0_raw(h0_cur, obs_sym, prev_act)
                z_hist.append(z_cur.squeeze(0).detach())

            # Periodic imagination coverage audit (updates which memories have graduated to `covered`)
            if len(memory.flashbacks) > 0 and (global_step - last_audit >= 160 or active_frontier_idx is None):
                last_audit = global_step
                cand_idx, covered_count = memory.audit_coverage_and_pick_frontier(
                    wm, obs_rms, q_critic, actor, z_cur, device, info_critic=info_critic
                )
                # Latch uncovered frontier choice for >= 48 steps unless reached or already covered
                if (
                    active_frontier_idx is None
                    or active_frontier_idx >= len(memory.flashbacks)
                    or memory.flashbacks[active_frontier_idx].get("covered", False)
                    or frontier_hold_steps >= 48
                ):
                    active_frontier_idx = cand_idx
                    frontier_hold_steps = 0

            # Autonomous Top-Down Multi-Level Planning (zero hardcoded warmup/calibrate/unstuck modes!)
            if queued_plan is None or chunk_ptr >= args.action_chunk:
                hold_a = prev_act
                triggered_fb_ids, fb_acts = memory.query_precursor_flashbacks(z_cur, args.horizon, top_k=3)

                mem_goal: torch.Tensor | None = None
                mem_pot = 0.0
                if active_frontier_idx is not None and active_frontier_idx < len(memory.flashbacks):
                    fb_tgt = memory.flashbacks[active_frontier_idx]
                    mem_goal = fb_tgt["target_z"].to(device).unsqueeze(0)
                    d_to_fb = float(q_critic(z_cur, mem_goal).item())
                    frontier_hold_steps += args.action_chunk
                    if d_to_fb <= 2.4:
                        fb_tgt["visits"] += 1
                        active_frontier_idx = None
                        frontier_hold_steps = 0
                        mem_goal = None
                    else:
                        mem_pot = (
                            (fb_tgt.get("v_info", 0.5) + fb_tgt.get("unresolved_u", 0.2))
                            * fb_tgt.get("rarity", 1.0)
                            * math.exp(-0.03 * min(d_to_fb, 65.0))
                        )

                # Build reference covered set C for Quasimetric Frontier Expansion D_cov(z)
                cov_tensors = [fb["target_z"] for fb in memory.flashbacks if fb.get("covered", False)]
                if len(cov_tensors) >= 4:
                    if len(cov_tensors) > 64:
                        step_c = max(1, len(cov_tensors) // 64)
                        cov_tensors = cov_tensors[::step_c][:64]
                    cov_bank: torch.Tensor | None = torch.stack(cov_tensors, dim=0).to(device)
                elif len(z_hist) >= 30:
                    # Early birth before 4 memories graduate: use older states (>1s ago, never current state!)
                    old_z = list(z_hist)[:-20:4][:12]
                    cov_bank = torch.stack(old_z, dim=0).to(device) if old_z else None
                else:
                    cov_bank = None

                queued_plan, _, plan_depth = plan_recursive_hierarchy(
                    wm=wm,
                    live_hier=live_hier,
                    q_critic=q_critic,
                    info_critic=info_critic,
                    actor=actor,
                    z_cur=z_cur,
                    obs_cur_sym=obs_sym,
                    hold_action=hold_a,
                    memory_frontier_goal=mem_goal,
                    memory_frontier_pot=mem_pot,
                    flashback_acts=fb_acts,
                    prev_plan=prev_full_plan,
                    cov_z_bank=cov_bank,
                    ablation=args.ablation,
                    n_plan=args.n_plan,
                    horizon=args.horizon,
                )
                prev_full_plan = queued_plan
                chunk_ptr = 0

            act_np = queued_plan[chunk_ptr].cpu().numpy()
            chunk_ptr += 1

            # Predict next obs BEFORE stepping so we hear the genuine real-world shout!
            act_t = torch.as_tensor(act_np[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                K = wm.num_models
                _, pred_next_k = wm.predict_level0_ensemble(
                    z_cur.unsqueeze(0).expand(K, 1, args.d_model),
                    act_t.unsqueeze(0).expand(K, 1, act_dim),
                    obs_sym.unsqueeze(0).expand(K, 1, obs_dim),
                )
                w0_p = wm.level0_posterior().view(K, 1, 1)
                pred_next_mean = (w0_p * pred_next_k.float()).sum(dim=0)

            env_act = act_np[act_inv_perm]
            next_obs_raw, _, _, _, info = env.step(env_act)

            if not np.all(np.isfinite(next_obs_raw)):
                next_obs_raw, _ = env.reset()
            next_obs = next_obs_raw[obs_perm]

            next_obs_sym = symlog(
                torch.as_tensor(obs_rms.normalize(next_obs[None]), dtype=torch.float32, device=device)
            )
            with torch.no_grad():
                wm.update_level0_posterior_and_eliminate(pred_next_k, next_obs_sym)
                s0_vec, s0_mag_t = wm.compute_level0_shout(pred_next_mean, next_obs_sym, update_ema=False)
                s0_mag = float(s0_mag_t.item())
                level_shouts = live_hier.step_live(wm, z_cur, s0_vec, s0_mag, act_t)
                total_shout = sum((1.4 ** ell) * s_val for ell, s_val in enumerate(level_shouts))

            memory.push_step(obs, act_np, total_shout)
            qpos_window.append(info["qpos"])
            obs_info = info["observer"]

            # External scientific observer logging (never seen by agent!)
            reg_key = observer_regime_key(obs_info)
            discovered_regimes.add(reg_key)
            cfg_key = observer_config_key(obs_info, config_proj)
            discovered_configs.add(cfg_key)
            ext_bins = tuple(obs_info.get("ext_obj_bins", ()))
            if ext_bins:
                discovered_obj_states.add(ext_bins)
                max_ext_obj_disp = max(max_ext_obj_disp, float(obs_info.get("ext_obj_disp", 0.0)))

            top_z = float(obs_info["top_z"])
            c_cnt = int(obs_info["active_contacts"])
            spd = float(obs_info["speed"])
            cur_xy = np.asarray(obs_info["root_xy"], dtype=np.float64)
            step_dx = float(np.linalg.norm(cur_xy - last_xy))
            last_xy = cur_xy

            win_head_z.append(top_z)
            win_contacts.append(c_cnt)
            win_speed.append(spd)
            win_shouts.append(total_shout)
            win_travel_steps.append(step_dx)

            # Movement Museum archival: pure observer height records + genuine top-level shouts / landmarks!
            all_time_max_head_z = max(all_time_max_head_z, top_z)
            museum.records["max_speed"] = max(museum.records.get("max_speed", 0.0), spd)
            if len(qpos_window) >= 40:
                prev_rec_hz = museum.records.get("max_head_z", 0.0)
                if top_z > prev_rec_hz + 0.03 and global_step - last_record_clip_step >= 150:
                    museum.records["max_head_z"] = top_z
                    last_record_clip_step = global_step
                    museum.save_clip(
                        np.stack(list(qpos_window), axis=0),
                        step=global_step,
                        reason="record_height",
                        mode=f"auto_L{plan_depth}",
                        metrics={"max_head_z": top_z, "active_contacts": float(c_cnt), "speed": spd},
                    )

            # Record precursor-indexed Flashback memory on impressive shouts / new quasimetric landmarks
            if len(z_hist) >= 20 and memory.size >= 36:
                ob_snip, ac_snip, sh_snip = memory.get_recent_window(32)
                pre_z = list(z_hist)[-18]
                z_next_live = wm.advance_level0(h0_cur, next_obs_sym, act_t).squeeze(0)
                added_fb, new_lm = memory.maybe_record_flashback(
                    step=global_step,
                    pre_z=pre_z,
                    target_z=z_next_live,
                    obs_snip=ob_snip,
                    act_snip=ac_snip,
                    shout_snip=sh_snip,
                    shout_score=total_shout,
                    q_critic=q_critic,
                    observer_summary=obs_info,
                )
                top_lvl_shouted = len(level_shouts) >= 2 and level_shouts[-1] > 0.5
                if (
                    (new_lm or top_lvl_shouted)
                    and len(qpos_window) >= 40
                    and global_step - last_record_clip_step >= 1200
                ):
                    last_record_clip_step = global_step
                    museum.save_clip(
                        np.stack(list(qpos_window), axis=0),
                        step=global_step,
                        reason="top_level_shout" if top_lvl_shouted else f"landmark_{len(memory.flashbacks):03d}",
                        mode=f"auto_L{plan_depth}",
                        metrics={"top_z": top_z, "active_contacts": float(c_cnt), "shout": total_shout},
                    )

            prev_act = act_t
            obs = next_obs
            global_step += 1

            # Continuous online GPU learning (recursive predictors + quasimetric + InfoValue + imagination policy)
            if memory.can_sample(args.seq_len):
                grad_debt = min(16.0, grad_debt + args.replay_ratio)
                if grad_debt >= 4.0:
                    n_upd = int(grad_debt)
                    grad_debt -= n_upd
                    use_amp = device.type == "cuda"
                    for _ in range(n_upd):
                        b_o, b_a, b_s = memory.sample_sequences(
                            args.batch_size, args.seq_len, triggered_fb_indices=triggered_fb_ids
                        )
                        b_on = obs_rms.normalize(b_o.reshape(-1, obs_dim)).reshape(
                            args.batch_size, args.seq_len, obs_dim
                        )
                        o_t = symlog(torch.as_tensor(b_on, dtype=torch.float32, device=device))
                        a_seq_t = torch.as_tensor(b_a, dtype=torch.float32, device=device)
                        s_seq_t = torch.as_tensor(b_s[:, 16:], dtype=torch.float32, device=device)

                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            wm_loss, wm_stats, z_act_seq, _ = wm.sequence_loss(
                                o_t,
                                a_seq_t,
                                burn_in=16,
                                overshoot=6,
                                event_buffers=live_hier.event_buffers,
                            )
                        wm_opt.zero_grad()
                        wm_loss.backward()
                        nn.utils.clip_grad_norm_(wm.parameters(), 4.0)
                        wm_opt.step()

                        im_stats = update_quasimetric_info_and_actor_in_imagination(
                            wm=wm,
                            q_critic=q_critic,
                            info_critic=info_critic,
                            actor=actor,
                            q_opt=q_opt,
                            info_opt=info_opt,
                            actor_opt=actor_opt,
                            z_seq=z_act_seq.float(),
                            act_seq=a_seq_t[:, 15:],
                            shout_seq=s_seq_t,
                            memory=memory,
                            imag_horizon=12,
                        )

                    if wm.maybe_spawn_higher_level(optimizer=wm_opt, event_buffers=live_hier.event_buffers):
                        live_hier.sync_depth(wm)
                        print(
                            f"  *** [Hierarchy Genesis @ step {global_step:,}] "
                            f"Spawned Recursive Shout Level {wm.total_levels - 1} "
                            f"(total depth = {wm.total_levels} levels)! ***"
                        )

            # Logging
            if global_step - last_log >= args.log_every_steps or global_step >= target_total:
                last_log = global_step
                sps = int((global_step - start_step) / max(1e-6, time.time() - start_time))
                w_max_hz = float(max(win_head_z)) if win_head_z else top_z
                w_mean_hz = float(np.mean(win_head_z)) if win_head_z else top_z
                low_c_pct = 100.0 * float(np.mean([c <= 3 for c in win_contacts])) if win_contacts else 0.0
                zero_c_steps = int(sum(1 for c in win_contacts if c == 0))
                w_trav = float(sum(win_travel_steps))
                m_shout = float(np.mean(win_shouts)) if win_shouts else 0.0

                obj_str = (
                    f" objVox {len(discovered_obj_states):3d}({max_ext_obj_disp:.1f}m)"
                    if discovered_obj_states
                    else ""
                )
                print(
                    f"step {global_step:7d}/{target_total} | sps {sps:3d} | "
                    f"reg {len(discovered_regimes):4d} cfg {len(discovered_configs):4d}{obj_str} | "
                    f"fb {len(memory.flashbacks):3d}(cov {covered_count:3d}) | "
                    f"lvls {wm.total_levels}(planL{plan_depth}) "
                    f"os6 {wm_stats['os6_ratio']:.2f} vI {im_stats['v_info']:.2f} | "
                    f"headZ {w_mean_hz:.2f}/{w_max_hz:.2f}m(max {all_time_max_head_z:.2f}m) | "
                    f"<=3c {low_c_pct:4.1f}% trav {w_trav:4.1f}m"
                )
                history["step"].append(float(global_step))
                history["regimes"].append(float(len(discovered_regimes)))
                history["configs"].append(float(len(discovered_configs)))
                history["world_objs"].append(float(len(discovered_obj_states)))
                history["flashbacks"].append(float(len(memory.flashbacks)))
                history["covered_fb"].append(float(covered_count))
                history["os6_ratio"].append(float(wm_stats["os6_ratio"]))
                history["levels"].append(float(wm.total_levels))
                history["win_max_head_z"].append(w_max_hz)
                history["all_max_head_z"].append(all_time_max_head_z)
                history["low_contact_pct"].append(low_c_pct)
                history["win_travel"].append(w_trav)

            # Periodic Snapshot Hibernation
            cur_ms = global_step // max(1, args.milestone_steps)
            hit_ms = args.milestone_steps > 0 and cur_ms > last_milestone
            if global_step - last_save >= args.save_every_steps or hit_ms or global_step >= target_total:
                last_save = global_step
                if hit_ms:
                    last_milestone = cur_ms
                _save_snapshot(is_milestone=hit_ms)

        if stop_requested:
            _save_snapshot(is_milestone=False)
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        env.close()

    print(
        f"Hibernated IMMORTAL explorer at step {global_step:,} | "
        f"regimes={len(discovered_regimes)} | configs={len(discovered_configs)} | "
        f"obj_states={len(discovered_obj_states)} | levels={wm.total_levels} | "
        f"flashbacks={len(memory.flashbacks)} (covered={covered_count}) | "
        f"museum_clips={len(museum.entries)} in {(out_dir / 'movements').resolve()}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Immortal Universal Event-Quasimetric Recursive Explorer")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "rover", "snake"], default="humanoid_open")
    p.add_argument("--ablation", choices=["none", "flat_shout"], default="none")
    p.add_argument("--permute-channels", action="store_true", help="Shuffle all sensor & motor wires at birth")
    p.add_argument("--total-steps", type=int, default=50_000, help="Real steps to run in this session")
    p.add_argument("--sensor-noise", type=float, default=0.0, help="Sensor noise scale (0.0 for clean PoC)")
    p.add_argument("--warmup-steps", type=int, default=600, help="Initial sparse causal probe steps at birth")
    p.add_argument("--n-plan", type=int, default=384, help="Parallel imagined rollouts per planning step")
    p.add_argument("--horizon", type=int, default=18, help="Imagination lookahead steps (0.72s)")
    p.add_argument("--action-chunk", type=int, default=3, help="Real steps executed per plan")
    p.add_argument("--ensemble-size", type=int, default=6, help="Ensemble hypotheses per recursive level")
    p.add_argument("--max-higher-levels", type=int, default=6, help="VRAM safety cap on spawned recursive levels")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--d-shout", type=int, default=64)
    p.add_argument("--replay-ratio", type=float, default=0.20, help="Batched WM + imagination policy updates / step")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=48, help="16 burn-in + 32 active steps")
    p.add_argument("--stream-capacity", type=int, default=60_000)
    p.add_argument("--max-flashbacks", type=int, default=384)
    p.add_argument("--wm-lr", type=float, default=8e-4)
    p.add_argument("--q-lr", type=float, default=5e-4)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--log-every-steps", type=int, default=3_000)
    p.add_argument("--save-every-steps", type=int, default=10_000)
    p.add_argument("--milestone-steps", type=int, default=25_000)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--save-dir", type=str, default="checkpoints_immortal_v4")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_immortal(parse_args())
