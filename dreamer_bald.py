"""Compact DreamerV3-style Discrete Latent World Model + Exact BALD (Hypothesis-Splitting)
+ Off-Policy Imagination + Pain Predictor.

Key properties:
  1. Off-policy sequence replay buffer (high sample efficiency: learns policy in imagination).
  2. Recurrent discrete stochastic latent state (GRU + factored categoricals with unimix
     straight-through gradients) -> automatic macro-state clustering + noise immunity.
  3. Batched K-model ensemble transition with frozen Randomized Priors -> exact closed-form
     BALD / Jensen-Shannon Divergence information gain (rewards 50/50 hypothesis splits,
     immune to single outliers and irreducible aleatoric noise).
  4. Learned pain world model -> rejects painful experiments in imagination.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from env import make_playpen_env
from train import RunningMeanStd, highlight_score, save_highlights


# ----------------------------------------------------------------------
# Helpers & Batched Ensemble Layer
# ----------------------------------------------------------------------

def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Apply DreamerV3 uniform mixture (1%) to categorical probabilities for stability."""
    probs = F.softmax(logits, dim=-1)
    n_classes = logits.shape[-1]
    return (1.0 - unimix) * probs + unimix / n_classes


def sample_categorical_st(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Sample straight-through one-hot from factored categoricals (..., S, C)."""
    probs = unimix_probs(logits, unimix=unimix)
    flat = probs.reshape(-1, probs.shape[-1])
    idx = torch.multinomial(flat, num_samples=1).squeeze(-1)
    one_hot = F.one_hot(idx, num_classes=probs.shape[-1]).float().reshape_as(probs)
    # Straight-through gradient estimator
    return one_hot + probs - probs.detach()


def kl_categorical(q_logits: torch.Tensor, p_logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Summed KL(q || p) over factored categorical dims (..., S, C) -> (...)."""
    q = unimix_probs(q_logits, unimix)
    p = unimix_probs(p_logits, unimix)
    return (q * (torch.log(q + 1e-8) - torch.log(p + 1e-8))).sum(dim=(-1, -2))


class EnsembleLinear(nn.Module):
    """Batched linear layer running K independent hypothesis heads in one GPU kernel."""

    def __init__(self, num_models: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_models = num_models
        self.weight = nn.Parameter(torch.empty(num_models, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(num_models, 1, out_features))
        for k in range(num_models):
            nn.init.orthogonal_(self.weight[k], gain=np.sqrt(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


# ----------------------------------------------------------------------
# Discrete Latent World Model + K-Hypothesis Transition Ensemble
# ----------------------------------------------------------------------

class DiscreteWorldModel(nn.Module):
    """Recurrent discrete RSSM with K-hypothesis transition ensemble & pain head."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        deter_dim: int = 256,
        n_stoch: int = 16,
        n_classes: int = 16,
        num_models: int = 8,
        hidden: int = 256,
        prior_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.deter_dim = deter_dim
        self.n_stoch = n_stoch
        self.n_classes = n_classes
        self.stoch_dim = n_stoch * n_classes
        self.feat_dim = deter_dim + self.stoch_dim
        self.num_models = num_models
        self.prior_scale = prior_scale

        # Recurrent deterministic state transition: (z_t, a_t) -> h_{t+1}
        self.in_proj = nn.Sequential(
            nn.Linear(self.stoch_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(hidden, deter_dim)

        # Posterior encoder: (h_t, obs_t) -> q(z_t | h_t, obs_t)
        self.encoder = nn.Sequential(
            nn.Linear(deter_dim + obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.stoch_dim),
        )

        # Trainable K-hypothesis transition ensemble: h_t -> p_k(z_t | h_t)
        self.ens_prior = nn.Sequential(
            EnsembleLinear(num_models, deter_dim, hidden),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden, self.stoch_dim),
        )
        # Frozen Randomized Priors (keeps ensemble hypotheses diverse on unvisited states)
        self.frozen_prior = nn.Sequential(
            EnsembleLinear(num_models, deter_dim, hidden // 2),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden // 2, self.stoch_dim),
        )
        for p in self.frozen_prior.parameters():
            p.requires_grad = False

        # Observation decoder: (h_t, z_t) -> obs_pred
        self.decoder = nn.Sequential(
            nn.Linear(self.feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, obs_dim),
        )

        # Pain predictor: (h_t, z_t) -> log1p(pain) >= 0
        self.pain_head = nn.Sequential(
            nn.Linear(self.feat_dim, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, self.deter_dim, device=device)
        z = torch.zeros(batch_size, self.stoch_dim, device=device)
        return h, z

    def prior_logits_all(self, h: torch.Tensor) -> torch.Tensor:
        """Compute categorical logits (K, B, S, C) for all K hypotheses."""
        B = h.shape[0]
        h_ens = h.unsqueeze(0).expand(self.num_models, -1, -1)
        trainable = self.ens_prior(h_ens)
        with torch.no_grad():
            fixed = self.frozen_prior(h_ens)
        logits = trainable + self.prior_scale * fixed
        return logits.reshape(self.num_models, B, self.n_stoch, self.n_classes)

    def bald_info_gain(self, prior_logits_k: torch.Tensor) -> torch.Tensor:
        """Exact BALD / Jensen-Shannon Divergence across K hypotheses (B,).

        IG = sum_s [ H(mean_k p_{k,s}) - mean_k H(p_{k,s}) ]
        Peaks on 50/50 hypothesis splits; immune to single outliers and aleatoric noise.
        """
        probs_k = unimix_probs(prior_logits_k)  # (K, B, S, C)
        mean_probs = probs_k.mean(dim=0)  # (B, S, C)
        h_mean = -(mean_probs * torch.log(mean_probs + 1e-8)).sum(dim=-1)  # (B, S)
        h_each = -(probs_k * torch.log(probs_k + 1e-8)).sum(dim=-1).mean(dim=0)  # (B, S)
        return torch.clamp(h_mean - h_each, min=0.0).sum(dim=-1)  # (B,)

    def observe_step(
        self, h: torch.Tensor, z: torch.Tensor, act: torch.Tensor, obs_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance recurrent state with real observation -> (h_next, z_next, post_logits, prior_logits_k)."""
        x = self.in_proj(torch.cat([z, act], dim=-1))
        h_next = self.gru(x, h)
        post_logits = self.encoder(torch.cat([h_next, obs_norm], dim=-1)).reshape(
            -1, self.n_stoch, self.n_classes
        )
        z_next = sample_categorical_st(post_logits).reshape(-1, self.stoch_dim)
        prior_logits_k = self.prior_logits_all(h_next)
        return h_next, z_next, post_logits, prior_logits_k

    def imagine_step(
        self, h: torch.Tensor, z: torch.Tensor, act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one step inside imagination -> (h_next, z_next, bald_ig, pred_pain)."""
        x = self.in_proj(torch.cat([z, act], dim=-1))
        h_next = self.gru(x, h)
        prior_logits_k = self.prior_logits_all(h_next)  # (K, B, S, C)
        bald_ig = self.bald_info_gain(prior_logits_k)

        # Sample next latent state from a randomly chosen hypothesis per batch item
        B = h_next.shape[0]
        k_idx = torch.randint(0, self.num_models, (B,), device=h_next.device)
        chosen_logits = prior_logits_k[k_idx, torch.arange(B, device=h_next.device)]
        z_next = sample_categorical_st(chosen_logits).reshape(B, self.stoch_dim)

        feat = torch.cat([h_next, z_next], dim=-1)
        pred_pain = torch.expm1(F.softplus(self.pain_head(feat).squeeze(-1)).clamp(max=4.0))
        return h_next, z_next, bald_ig, pred_pain

    def loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        pain_seq: torch.Tensor,
        bootstrap_prob: float = 0.8,
        free_nats: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor]:
        """Train world model on (B, T, ...) real sequences; returns loss, stats, detached (h, z) starts."""
        B, T, _ = obs_seq.shape
        device = obs_seq.device
        h, z = self.init_state(B, device)
        prev_act = torch.zeros(B, self.act_dim, device=device)

        hs, zs, post_list, prior_k_list = [], [], [], []
        for t in range(T):
            h, z, post_l, prior_kl = self.observe_step(h, z, prev_act, obs_seq[:, t])
            hs.append(h)
            zs.append(z)
            post_list.append(post_l)
            prior_k_list.append(prior_kl)
            prev_act = act_seq[:, t]

        h_all = torch.stack(hs, dim=1)  # (B, T, D)
        z_all = torch.stack(zs, dim=1)  # (B, T, S*C)
        feat_all = torch.cat([h_all, z_all], dim=-1)  # (B, T, feat)

        # 1. Observation reconstruction loss
        obs_pred = self.decoder(feat_all)
        recon_loss = F.mse_loss(obs_pred, obs_seq)

        # 2. Pain prediction loss (log1p-scaled for smooth gradients across 0..10 pain)
        pain_pred_log = F.softplus(self.pain_head(feat_all).squeeze(-1))
        pain_target_log = torch.log1p(torch.clamp(pain_seq, min=0.0))
        pain_loss = F.mse_loss(pain_pred_log, pain_target_log)

        # 3. Bootstrapped KL balancing (DreamerV3-style) across all K hypothesis heads
        post_all = torch.stack(post_list, dim=1)  # (B, T, S, C)
        prior_k_all = torch.stack(prior_k_list, dim=2)  # (K, B, T, S, C)

        post_exp = post_all.unsqueeze(0).expand(self.num_models, -1, -1, -1, -1)
        kl_dyn = kl_categorical(post_exp.detach(), prior_k_all)  # (K, B, T) trains priors
        kl_rep = kl_categorical(post_exp, prior_k_all.detach())  # (K, B, T) regularizes encoder

        boot = (torch.rand(self.num_models, B, 1, device=device) < bootstrap_prob).float()
        kl_dyn_clamped = torch.clamp(kl_dyn, min=free_nats)
        kl_rep_clamped = torch.clamp(kl_rep, min=free_nats)
        kl_loss = (
            (0.5 * kl_dyn_clamped + 0.1 * kl_rep_clamped) * boot
        ).sum() / torch.clamp(boot.sum() * T, min=1.0)

        total_loss = recon_loss + 2.0 * pain_loss + 0.5 * kl_loss

        with torch.no_grad():
            bald_mean = float(
                self.bald_info_gain(prior_k_all.reshape(self.num_models, B * T, self.n_stoch, self.n_classes)).mean()
            )
        stats = {
            "wm_recon": float(recon_loss.item()),
            "wm_pain": float(pain_loss.item()),
            "wm_kl": float(kl_dyn.mean().item()),
            "bald_ig": bald_mean,
        }
        return total_loss, stats, h_all.detach(), z_all.detach()


# ----------------------------------------------------------------------
# Latent Actor-Critic (Trained Purely in Imagination!)
# ----------------------------------------------------------------------

class LatentActorCritic(nn.Module):
    """Gaussian policy + value network operating on compact latent features (h, z)."""

    def __init__(self, feat_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.act_mean = nn.Linear(hidden, act_dim)
        self.act_logstd = nn.Parameter(torch.full((1, act_dim), -0.3))

        self.critic = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def dist(self, feat: torch.Tensor) -> Normal:
        mean = torch.tanh(self.act_mean(self.actor(feat)))
        std = torch.exp(self.act_logstd.clamp(-2.0, 0.3)).expand_as(mean)
        return Normal(mean, std)

    def act(self, feat: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.dist(feat)
        if deterministic:
            a = d.mean
        else:
            a = d.sample()
        a_clip = torch.clamp(a, -1.0, 1.0)
        logp = d.log_prob(a).sum(-1)
        ent = d.entropy().sum(-1)
        return a_clip, logp, ent

    def value(self, feat: torch.Tensor) -> torch.Tensor:
        return self.critic(feat).squeeze(-1)


# ----------------------------------------------------------------------
# Choreographer-Style Macro-State Skill Codebook & Skill Policy
# ----------------------------------------------------------------------

class SkillCodebook(nn.Module):
    """Online EMA VQ codebook clustering discrete latent states z into K macro-states.

    Dead/underused prototypes automatically snap to newly discovered surprising
    (high-BALD) latent states, archiving discoveries as callable skills.
    """

    def __init__(self, stoch_dim: int, num_skills: int = 12, ema_decay: float = 0.98) -> None:
        super().__init__()
        self.stoch_dim = stoch_dim
        self.num_skills = num_skills
        self.ema_decay = ema_decay
        self.register_buffer("codes", F.normalize(torch.randn(num_skills, stoch_dim), dim=-1))
        self.register_buffer("counts", torch.zeros(num_skills))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def update(self, z_flat: torch.Tensor, surprise: torch.Tensor | None = None) -> dict[str, float]:
        """Update prototypes with EMA k-means; revive dead codes using highest-surprise states."""
        z_norm = F.normalize(z_flat.detach(), dim=-1)  # (N, D)
        N = z_norm.shape[0]
        if N < self.num_skills:
            return {"active_skills": int((self.counts > 1.0).sum().item())}

        if not bool(self.initialized.item()):
            # Seed initial codebook with farthest-point / high-surprise samples
            idx = torch.randperm(N, device=z_norm.device)[: self.num_skills]
            self.codes.copy_(z_norm[idx])
            self.counts.fill_(1.0)
            self.initialized.fill_(True)
            return {"active_skills": self.num_skills}

        # Assign each latent state to nearest prototype (cosine similarity)
        sims = z_norm @ self.codes.T  # (N, K)
        assign = sims.argmax(dim=-1)  # (N,)

        for k in range(self.num_skills):
            mask = assign == k
            cnt = int(mask.sum().item())
            if cnt > 0:
                mean_z = F.normalize(z_norm[mask].mean(dim=0), dim=-1)
                self.codes[k].mul_(self.ema_decay).add_(mean_z, alpha=1.0 - self.ema_decay)
                self.codes[k].copy_(F.normalize(self.codes[k], dim=-1))
                self.counts[k] = self.ema_decay * self.counts[k] + (1.0 - self.ema_decay) * cnt
            else:
                self.counts[k] *= self.ema_decay

        # Revive any dead/unused prototype by snapping it to the most surprising / farthest state
        dead = torch.where(self.counts < 0.25)[0]
        if len(dead) > 0:
            max_sim = sims.max(dim=-1).values  # lower = farther from existing codes
            novelty = (1.0 - max_sim) + (0.5 * surprise / (surprise.max() + 1e-6) if surprise is not None else 0.0)
            top_idx = torch.topk(novelty, k=min(len(dead), N)).indices
            for d_i, s_i in zip(dead[: len(top_idx)], top_idx):
                self.codes[d_i].copy_(z_norm[s_i])
                self.counts[d_i] = 1.0

        active = int((self.counts >= 0.25).sum().item())
        return {"active_skills": active}

    def similarity(self, z: torch.Tensor, skill_idx: torch.Tensor) -> torch.Tensor:
        """Cosine similarity in [-1, 1] between latent state z (B, D) and target prototype c_k."""
        z_norm = F.normalize(z, dim=-1)
        target = self.codes[skill_idx]  # (B, D)
        return (z_norm * target).sum(dim=-1)


class SkillActorCritic(nn.Module):
    """Skill-conditioned policy pi(a | h, z, skill_k) trained purely in imagination."""

    def __init__(self, feat_dim: int, num_skills: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.num_skills = num_skills
        in_dim = feat_dim + num_skills
        self.actor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.act_mean = nn.Linear(hidden, act_dim)
        self.act_logstd = nn.Parameter(torch.full((1, act_dim), -0.4))

        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def _cond(self, feat: torch.Tensor, skill_idx: torch.Tensor) -> torch.Tensor:
        sk_oh = F.one_hot(skill_idx, num_classes=self.num_skills).float()
        return torch.cat([feat, sk_oh], dim=-1)

    def act(
        self, feat: torch.Tensor, skill_idx: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._cond(feat, skill_idx)
        mean = torch.tanh(self.act_mean(self.actor(x)))
        std = torch.exp(self.act_logstd.clamp(-2.0, 0.2)).expand_as(mean)
        d = Normal(mean, std)
        a = d.mean if deterministic else d.sample()
        return torch.clamp(a, -1.0, 1.0), d.log_prob(a).sum(-1), d.entropy().sum(-1)

    def value(self, feat: torch.Tensor, skill_idx: torch.Tensor) -> torch.Tensor:
        return self.critic(self._cond(feat, skill_idx)).squeeze(-1)


# ----------------------------------------------------------------------
# Off-Policy Episode Sequence Replay Buffer
# ----------------------------------------------------------------------

class SequenceReplayBuffer:
    """Stores complete episodes and samples contiguous (B, T) sequences."""

    def __init__(self, max_episodes: int = 2000) -> None:
        self.episodes: deque[dict[str, np.ndarray]] = deque(maxlen=max_episodes)
        self.total_steps = 0

    def add_episode(self, obs: np.ndarray, act: np.ndarray, pain: np.ndarray) -> None:
        if len(obs) < 2:
            return
        self.episodes.append({"obs": obs, "act": act, "pain": pain})
        self.total_steps += len(obs)

    def can_sample(self, seq_len: int) -> bool:
        return any(len(ep["obs"]) >= seq_len for ep in self.episodes)

    def sample(self, batch_size: int, seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = [ep for ep in self.episodes if len(ep["obs"]) >= seq_len]
        obs_b, act_b, pain_b = [], [], []
        idxs = np.random.randint(0, len(valid), size=batch_size)
        for i in idxs:
            ep = valid[i]
            max_start = len(ep["obs"]) - seq_len
            s = np.random.randint(0, max_start + 1)
            obs_b.append(ep["obs"][s : s + seq_len])
            act_b.append(ep["act"][s : s + seq_len])
            pain_b.append(ep["pain"][s : s + seq_len])
        return (
            np.stack(obs_b, axis=0).astype(np.float32),
            np.stack(act_b, axis=0).astype(np.float32),
            np.stack(pain_b, axis=0).astype(np.float32),
        )


def compute_lambda_returns(
    rewards: torch.Tensor, values: torch.Tensor, last_value: torch.Tensor, gamma: float = 0.99, lam: float = 0.95
) -> torch.Tensor:
    """Dreamer-style lambda returns over imagined horizon (H, B)."""
    H = rewards.shape[0]
    returns = torch.zeros_like(rewards)
    next_val = last_value
    for t in reversed(range(H)):
        next_val = rewards[t] + gamma * ((1.0 - lam) * (values[t + 1] if t + 1 < H else last_value) + lam * next_val)
        returns[t] = next_val
    return returns


def save_plots(history: dict[str, list[float]], out_path: Path) -> None:
    if not history["step"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    steps = np.array(history["step"]) / 1000.0

    axes[0, 0].plot(steps, history["pain"], color="#d9534f")
    axes[0, 0].set_title("Mean Real Pain / Episode")
    axes[0, 0].set_xlabel("Real Env Steps (k)")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, history["bald_ig"], color="#337ab7", label="BALD Info Gain")
    ax2 = axes[0, 1].twinx()
    ax2.plot(steps, history["wm_recon"], color="#8e44ad", linestyle="--", alpha=0.8, label="Recon MSE")
    ax2.set_ylabel("WM Recon MSE", color="#8e44ad")
    axes[0, 1].set_title("Exact BALD Info Gain & World Model Recon")
    axes[0, 1].set_xlabel("Real Env Steps (k)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, history["primary_metric"], color="#5cb85c")
    axes[1, 0].set_title("Travel Distance (m) / Toy Play")
    axes[1, 0].set_xlabel("Real Env Steps (k)")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(steps, history["head_z"], color="#f0ad4e")
    axes[1, 1].set_title("Max Head Height (m)")
    axes[1, 1].set_xlabel("Real Env Steps (k)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main Off-Policy Imagination Training Loop
# ----------------------------------------------------------------------

def train_dreamer_bald(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    def _make(seed: int):
        def _thunk():
            e = make_playpen_env(robot=args.robot, max_steps=args.max_steps, randomize_reset=True)
            e.reset(seed=seed)
            return e
        return _thunk

    vec_cls = gym.vector.SyncVectorEnv if args.num_envs == 1 else gym.vector.AsyncVectorEnv
    envs = vec_cls([_make(args.seed + i) for i in range(args.num_envs)])
    obs_dim = int(envs.single_observation_space.shape[0])
    act_dim = int(envs.single_action_space.shape[0])

    wm = DiscreteWorldModel(
        obs_dim=obs_dim,
        act_dim=act_dim,
        deter_dim=args.deter_dim,
        n_stoch=args.n_stoch,
        n_classes=args.n_classes,
        num_models=args.ensemble_size,
        hidden=args.hidden,
    ).to(device)
    ac = LatentActorCritic(wm.feat_dim, act_dim, hidden=args.hidden).to(device)
    codebook = SkillCodebook(wm.stoch_dim, num_skills=args.num_skills).to(device)
    skill_ac = SkillActorCritic(wm.feat_dim, args.num_skills, act_dim, hidden=args.hidden).to(device)

    wm_opt = torch.optim.Adam(wm.parameters(), lr=args.wm_lr, eps=1e-5)
    actor_opt = torch.optim.Adam(
        list(ac.actor.parameters()) + list(ac.act_mean.parameters()) + [ac.act_logstd],
        lr=args.actor_lr,
        eps=1e-5,
    )
    critic_opt = torch.optim.Adam(ac.critic.parameters(), lr=args.critic_lr, eps=1e-5)
    skill_actor_opt = torch.optim.Adam(
        list(skill_ac.actor.parameters()) + list(skill_ac.act_mean.parameters()) + [skill_ac.act_logstd],
        lr=args.actor_lr,
        eps=1e-5,
    )
    skill_critic_opt = torch.optim.Adam(skill_ac.critic.parameters(), lr=args.critic_lr, eps=1e-5)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    bald_rms = RunningMeanStd(shape=())
    replay = SequenceReplayBuffer(max_episodes=2000)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-env episode buffers
    ep_obs = [[] for _ in range(args.num_envs)]
    ep_act = [[] for _ in range(args.num_envs)]
    ep_pain = [[] for _ in range(args.num_envs)]
    ep_qpos = [[] for _ in range(args.num_envs)]
    ep_metrics_buf: deque[dict[str, float]] = deque(maxlen=64)
    highlights: list[dict] = []

    obs, _ = envs.reset(seed=args.seed)
    obs_rms.update(obs)
    h_env, z_env = wm.init_state(args.num_envs, device)
    prev_act_env = torch.zeros(args.num_envs, act_dim, device=device)

    history: dict[str, list[float]] = {
        "step": [], "pain": [], "bald_ig": [], "wm_recon": [], "primary_metric": [], "head_z": []
    }
    next_milestone = args.milestone_steps if args.milestone_steps > 0 else 0
    global_step = 0
    last_log_step = 0
    last_save_step = 0
    start_time = time.time()
    wm_stats = {"wm_recon": 0.0, "wm_pain": 0.0, "wm_kl": 0.0, "bald_ig": 0.0}
    skill_stats = {"active_skills": 0, "skill_sim": 0.0}

    print(
        f"Starting Dreamer-BALD ({args.robot}) | K={args.ensemble_size} hypotheses | "
        f"latents={args.n_stoch}x{args.n_classes} | skills={args.num_skills} | imag_H={args.imag_horizon} | "
        f"envs={args.num_envs} | total_real_steps={args.total_steps}"
    )

    while global_step < args.total_steps:
        # 1. Collect real environment steps using current latent policy (or random during warmup)
        for _ in range(args.collect_every):
            obs_norm = obs_rms.normalize(obs)
            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
            with torch.no_grad():
                h_env, z_env, _, _ = wm.observe_step(h_env, z_env, prev_act_env, obs_t)
                if global_step < args.warmup_steps:
                    act_np = np.random.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                else:
                    feat = torch.cat([h_env, z_env], dim=-1)
                    act_t, _, _ = ac.act(feat, deterministic=False)
                    act_np = act_t.cpu().numpy()

            next_obs, rew_ext, terminated, truncated, infos = envs.step(act_np)
            done = np.logical_or(terminated, truncated)
            pain_np = (-rew_ext).astype(np.float32)
            obs_rms.update(next_obs)

            qpos_batch = infos.get("qpos", None)
            for i in range(args.num_envs):
                ep_obs[i].append(obs[i].astype(np.float32))
                ep_act[i].append(act_np[i])
                ep_pain[i].append(pain_np[i])
                if qpos_batch is not None:
                    ep_qpos[i].append(np.asarray(qpos_batch[i], dtype=np.float32))

            # Collect completed episodes into replay buffer + highlights
            completed: list[tuple[int, dict[str, float]]] = []
            if "episode_metrics" in infos:
                ep_mask = infos.get("_episode_metrics", None)
                ep_arr = infos["episode_metrics"]
                if isinstance(ep_arr, dict) and ep_mask is not None:
                    for idx, flag in enumerate(ep_mask):
                        if flag:
                            completed.append((idx, {k: float(v[idx]) for k, v in ep_arr.items()}))
                elif not isinstance(ep_arr, dict):
                    for idx, item in enumerate(ep_arr):
                        if item is not None and (ep_mask is None or ep_mask[idx]):
                            completed.append((idx, item))

            completed_map = dict(completed)
            for i in range(args.num_envs):
                if done[i]:
                    replay.add_episode(
                        np.stack(ep_obs[i], axis=0),
                        np.stack(ep_act[i], axis=0),
                        np.array(ep_pain[i], dtype=np.float32),
                    )
                    if i in completed_map:
                        m = completed_map[i]
                        ep_metrics_buf.append(m)
                        if ep_qpos[i] and args.num_highlights > 0:
                            traj = np.stack(ep_qpos[i], axis=0)
                            sc = highlight_score(m)
                            if len(highlights) < args.num_highlights:
                                highlights.append({"score": sc, "step": global_step, "metrics": m, "qpos": traj})
                            else:
                                min_i = min(range(len(highlights)), key=lambda k: highlights[k]["score"])
                                if sc > highlights[min_i]["score"]:
                                    highlights[min_i] = {"score": sc, "step": global_step, "metrics": m, "qpos": traj}
                    ep_obs[i], ep_act[i], ep_pain[i], ep_qpos[i] = [], [], [], []
                    h_env[i].zero_()
                    z_env[i].zero_()
                    prev_act_env[i].zero_()
                else:
                    prev_act_env[i] = torch.as_tensor(act_np[i], dtype=torch.float32, device=device)

            obs = next_obs
            global_step += args.num_envs

        # 2. Off-policy World Model + Imagination Actor-Critic updates
        if global_step >= args.warmup_steps and replay.can_sample(args.seq_len):
            for _ in range(args.train_iters):
                o_seq, a_seq, p_seq = replay.sample(args.batch_size, args.seq_len)
                o_seq_norm = obs_rms.normalize(o_seq.reshape(-1, obs_dim)).reshape(args.batch_size, args.seq_len, obs_dim)

                o_t = torch.as_tensor(o_seq_norm, dtype=torch.float32, device=device)
                a_t = torch.as_tensor(a_seq, dtype=torch.float32, device=device)
                p_t = torch.as_tensor(p_seq, dtype=torch.float32, device=device)

                # (a) Update discrete RSSM world model + K-hypothesis ensemble + pain head
                wm_loss, wm_stats, h_starts, z_starts = wm.loss(o_t, a_t, p_t)
                wm_opt.zero_grad()
                wm_loss.backward()
                nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
                wm_opt.step()

                # (b) Roll out pure imagination from sampled replay states
                B_imag = args.batch_size * args.seq_len
                if B_imag > args.imag_batch:
                    sel = torch.randint(0, B_imag, (args.imag_batch,), device=device)
                    h_im = h_starts.reshape(B_imag, -1)[sel]
                    z_im = z_starts.reshape(B_imag, -1)[sel]
                else:
                    h_im = h_starts.reshape(B_imag, -1)
                    z_im = z_starts.reshape(B_imag, -1)

                feats_im, logps_im, ents_im, rews_im, vals_im = [], [], [], [], []
                for _ in range(args.imag_horizon):
                    feat = torch.cat([h_im, z_im], dim=-1)
                    act_im, logp_im, ent_im = ac.act(feat, deterministic=False)
                    val_im = ac.value(feat)
                    with torch.no_grad():
                        h_next, z_next, bald_ig, pred_pain = wm.imagine_step(h_im, z_im, act_im.detach())

                    bald_rms.update(bald_ig.cpu().numpy())
                    bald_norm = bald_ig / (float(np.sqrt(bald_rms.var)) + 1e-6)
                    # Imagined reward = Exact BALD hypothesis-splitting - predicted pain
                    r_im = args.int_coef * bald_norm - args.ext_coef * pred_pain

                    feats_im.append(feat.detach())
                    logps_im.append(logp_im)
                    ents_im.append(ent_im)
                    rews_im.append(r_im.detach())
                    vals_im.append(val_im)
                    h_im, z_im = h_next.detach(), z_next.detach()

                with torch.no_grad():
                    last_val = ac.value(torch.cat([h_im, z_im], dim=-1))

                rews_t = torch.stack(rews_im, dim=0)
                vals_t = torch.stack(vals_im, dim=0)
                logps_t = torch.stack(logps_im, dim=0)
                ents_t = torch.stack(ents_im, dim=0)

                returns = compute_lambda_returns(rews_t, vals_t.detach(), last_val, gamma=0.99, lam=0.95)
                adv = returns - vals_t.detach()
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)

                # Update actor & critic purely from imagined rollouts!
                actor_loss = -(logps_t * adv).mean() - args.ent_coef * ents_t.mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(ac.actor.parameters(), 1.0)
                actor_opt.step()

                critic_loss = 0.5 * F.mse_loss(vals_t, returns.detach())
                critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(ac.critic.parameters(), 1.0)
                critic_opt.step()

                # (c) Update macro-state Skill Codebook & train Skill Policy purely in imagination!
                with torch.no_grad():
                    z_flat = z_starts.reshape(B_imag, -1)
                    h_flat = h_starts.reshape(B_imag, -1)
                    surp = wm.bald_info_gain(wm.prior_logits_all(h_flat))
                    cb_info = codebook.update(z_flat, surprise=surp)

                if B_imag > args.imag_batch:
                    sel_s = torch.randint(0, B_imag, (args.imag_batch,), device=device)
                    hs_im = h_flat[sel_s]
                    zs_im = z_flat[sel_s]
                else:
                    hs_im = h_flat
                    zs_im = z_flat
                target_skills = torch.randint(0, args.num_skills, (hs_im.shape[0],), device=device)

                s_logps, s_ents, s_rews, s_vals, s_sims = [], [], [], [], []
                for _ in range(args.imag_horizon):
                    feat_s = torch.cat([hs_im, zs_im], dim=-1)
                    act_s, logp_s, ent_s = skill_ac.act(feat_s, target_skills, deterministic=False)
                    val_s = skill_ac.value(feat_s, target_skills)
                    with torch.no_grad():
                        hs_next, zs_next, _, pred_pain_s = wm.imagine_step(hs_im, zs_im, act_s.detach())
                        sim = codebook.similarity(zs_next, target_skills)
                    r_skill = 2.0 * sim - args.ext_coef * pred_pain_s
                    s_logps.append(logp_s)
                    s_ents.append(ent_s)
                    s_rews.append(r_skill.detach())
                    s_vals.append(val_s)
                    s_sims.append(sim.mean().item())
                    hs_im, zs_im = hs_next.detach(), zs_next.detach()

                with torch.no_grad():
                    last_val_s = skill_ac.value(torch.cat([hs_im, zs_im], dim=-1), target_skills)

                s_rews_t = torch.stack(s_rews, dim=0)
                s_vals_t = torch.stack(s_vals, dim=0)
                s_logps_t = torch.stack(s_logps, dim=0)
                s_ents_t = torch.stack(s_ents, dim=0)
                s_returns = compute_lambda_returns(s_rews_t, s_vals_t.detach(), last_val_s, gamma=0.99, lam=0.95)
                s_adv = s_returns - s_vals_t.detach()
                s_adv = (s_adv - s_adv.mean()) / (s_adv.std() + 1e-6)

                s_actor_loss = -(s_logps_t * s_adv).mean() - args.ent_coef * s_ents_t.mean()
                skill_actor_opt.zero_grad()
                s_actor_loss.backward()
                nn.utils.clip_grad_norm_(skill_ac.actor.parameters(), 1.0)
                skill_actor_opt.step()

                s_critic_loss = 0.5 * F.mse_loss(s_vals_t, s_returns.detach())
                skill_critic_opt.zero_grad()
                s_critic_loss.backward()
                nn.utils.clip_grad_norm_(skill_ac.critic.parameters(), 1.0)
                skill_critic_opt.step()

                skill_stats = {
                    "active_skills": cb_info["active_skills"],
                    "skill_sim": float(np.mean(s_sims)),
                }

        # 3. Logging
        if global_step - last_log_step >= args.log_every_steps or global_step >= args.total_steps:
            last_log_step = global_step
            sps = int(global_step / max(1e-6, time.time() - start_time))
            if ep_metrics_buf:
                mean_pain = float(np.mean([m["ep_pain"] for m in ep_metrics_buf]))
                if args.robot == "humanoid_open":
                    mean_hz = float(np.mean([m["max_head_z"] for m in ep_metrics_buf]))
                    mean_dist = float(np.mean([m["travel_dist"] for m in ep_metrics_buf]))
                    mean_spd = float(np.mean([m["max_speed"] for m in ep_metrics_buf]))
                    mean_roll = 100.0 * float(np.mean([m["rolled_over"] for m in ep_metrics_buf]))
                    extra = f"headZ {mean_hz:.2f}m | dist {mean_dist:.2f}m | spd {mean_spd:.2f}m/s | roll {mean_roll:3.0f}%"
                    primary = mean_dist
                else:
                    mean_hz = 0.0
                    mean_inter = float(np.mean([m["ep_toy_interactions"] for m in ep_metrics_buf]))
                    mean_ball = float(np.mean([m["ball_disp"] for m in ep_metrics_buf]))
                    extra = f"toys {mean_inter:5.1f} | ball {mean_ball:.2f}m"
                    primary = mean_inter
            else:
                mean_pain = mean_hz = primary = 0.0
                extra = "(collecting initial episodes...)"

            print(
                f"step {global_step:7d}/{args.total_steps} | sps {sps:4d} | eps {len(replay.episodes):4d} | "
                f"pain {mean_pain:6.1f} | BALD {wm_stats['bald_ig']:.3f} | "
                f"recon {wm_stats['wm_recon']:.4f} | skills {skill_stats['active_skills']:2d}/{args.num_skills} "
                f"(sim {skill_stats['skill_sim']:.2f}) | {extra}"
            )
            history["step"].append(float(global_step))
            history["pain"].append(mean_pain)
            history["bald_ig"].append(wm_stats["bald_ig"])
            history["wm_recon"].append(wm_stats["wm_recon"])
            history["primary_metric"].append(primary)
            history["head_z"].append(mean_hz)

        # 4. Checkpoints & highlights
        def _build_ckpt() -> dict:
            return {
                "algo": "dreamer_bald",
                "step": global_step,
                "robot": args.robot,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "deter_dim": args.deter_dim,
                "n_stoch": args.n_stoch,
                "n_classes": args.n_classes,
                "ensemble_size": args.ensemble_size,
                "num_skills": args.num_skills,
                "hidden": args.hidden,
                "wm": wm.state_dict(),
                "ac": ac.state_dict(),
                "codebook": codebook.state_dict(),
                "skill_ac": skill_ac.state_dict(),
                "obs_rms": obs_rms.state_dict(),
            }

        if global_step - last_save_step >= args.save_every_steps or global_step >= args.total_steps:
            last_save_step = global_step
            torch.save(_build_ckpt(), out_dir / "latest.pt")
            save_plots(history, out_dir / "training_curves.png")
            save_highlights(highlights, out_dir / "highlights.npz", robot=args.robot)

        if next_milestone > 0 and global_step >= next_milestone:
            tag = f"step_{global_step // 1000:04d}k.pt"
            torch.save(_build_ckpt(), out_dir / tag)
            print(f"  [milestone] saved {out_dir / tag}")
            while next_milestone <= global_step:
                next_milestone += args.milestone_steps

    envs.close()
    print(f"Done! Saved Dreamer-BALD checkpoints, highlights ({len(highlights)} clips), and plots to {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dreamer-BALD: Discrete World Model + Hypothesis-Splitting + Imagination")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "rover"], default="humanoid_open")
    p.add_argument("--total-steps", type=int, default=100_000, help="Total real environment steps")
    p.add_argument("--num-envs", type=int, default=8, help="Parallel CPU MuJoCo envs")
    p.add_argument("--max-steps", type=int, default=500, help="Max steps per episode")
    p.add_argument("--warmup-steps", type=int, default=4_000, help="Random steps before imagination training starts")
    p.add_argument("--collect-every", type=int, default=16, help="Real steps per env between imagination update bursts")
    p.add_argument("--train-iters", type=int, default=4, help="WM + imagination gradient updates per collect burst")
    p.add_argument("--batch-size", type=int, default=16, help="Sequence batch size for WM training")
    p.add_argument("--seq-len", type=int, default=32, help="Sequence length for WM training")
    p.add_argument("--imag-horizon", type=int, default=12, help="Imagination rollout horizon")
    p.add_argument("--imag-batch", type=int, default=256, help="Number of parallel imagined rollouts")
    p.add_argument("--deter-dim", type=int, default=256, help="GRU deterministic state dimension")
    p.add_argument("--n-stoch", type=int, default=16, help="Number of discrete categorical latent variables")
    p.add_argument("--n-classes", type=int, default=16, help="Classes per discrete latent variable")
    p.add_argument("--ensemble-size", type=int, default=8, help="Number of world-model hypotheses (K)")
    p.add_argument("--num-skills", type=int, default=12, help="Number of discrete macro-state skills in archive")
    p.add_argument("--hidden", type=int, default=256, help="Hidden layer width")
    p.add_argument("--wm-lr", type=float, default=3e-4, help="World model learning rate")
    p.add_argument("--actor-lr", type=float, default=1e-4, help="Imagination actor learning rate")
    p.add_argument("--critic-lr", type=float, default=3e-4, help="Imagination critic learning rate")
    p.add_argument("--int-coef", type=float, default=1.0, help="Weight on exact BALD information gain")
    p.add_argument("--ext-coef", type=float, default=0.5, help="Weight on imagined pain avoidance")
    p.add_argument("--ent-coef", type=float, default=0.01, help="Actor entropy bonus")
    p.add_argument("--log-every-steps", type=int, default=4_000, help="Log every N real steps")
    p.add_argument("--save-every-steps", type=int, default=20_000, help="Save latest checkpoint & highlights every N steps")
    p.add_argument("--milestone-steps", type=int, default=50_000, help="Save milestone checkpoint every N steps")
    p.add_argument("--num-highlights", type=int, default=8, help="Top-K highlights to save")
    p.add_argument("--save-dir", type=str, default="checkpoints_bald", help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_dreamer_bald(parse_args())
