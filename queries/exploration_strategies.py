"""Pluggable Scale-Free & Zero-Prior Exploration / Craziness Controllers (`queries/exploration_strategies.py`).

All controllers are 100% body- and task-blind (`0` limb names, `0` SI thresholds, `0` fixed magic timeframes):
  1. `white`           : Standard i.i.d. Gaussian motor exploration (baseline control).
  2. `pink_adaptive`   : Scale-free `1/f` Pink Action Noise (log-spaced AR(1) octave bank covering ALL timescales
                         from `1` step up to full episode length `T_ep` simultaneously, *Eberhard et al. ICLR 2023*)
                         + Stagnation-Adaptive Heat/Cool Temperature + per-world Craziness Spectrum `c_w`.
  3. `levy_quench`     : Heavy-tailed Pareto/Levy Latent Macro-Kicks (`dur ~ tau0 * u^(-1/alpha)`, scale-free in
                         pendulum time `tau0`) alternating with Cold `c = 0` Exploitation Quenches (`2.2 * tau0`).
  4. `domino_diverse`  : Zero-Prior Reward-Maximizing Diverse Branches (*Zahavy et al. NeurIPS 2022*): `K` parallel
                         branches optimize the SAME task reward while lagging/incubating branches are repelled from
                         earlier branches' sensorimotor feature occupancy (plus `1/f` pink action exploration).
  5. `layer_craziness` : Recursive Layer-Escalating Craziness + Quench: when output exploration stalls, escalates
                         coherent power-law perturbations into Hidden Layer 2 synergies, then Hidden Layer 1 features,
                         and cools all levels back toward `0` whenever cold-exploiter return breaks out to a new record.
  6. `rnd_pink`        : Stagnation-Gated Random Network Distillation (*Burda et al. ICLR 2019*) + `1/f` Pink Noise:
                         pushes hot explorer worlds off flat `0`-gradient reward plateaus via proprioceptive prediction
                         error while keeping the cold `25%` exploiter worlds on `100%` undistorted physics reward (`c = 0`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn


EXPLORER_CHOICES = (
    "white",
    "pink_adaptive",
    "levy_quench",
    "domino_diverse",
    "layer_craziness",
    "rnd_pink",
)


def craziness_std_multiplier(c_eff: torch.Tensor) -> torch.Tensor:
    """Deterministic mapping from conditioned craziness channel `c_eff >= 0` to Gaussian std multiplier.

    Used identically in BOTH `sample_action` and `ModularActorCritic.evaluate_actions` so PPO importance ratios
    start at exact `1.000000` and score-function variance `E[((a - mu)/sigma_eff)^2] == 1` across hot & cold worlds!
    """
    return torch.clamp(0.30 + 0.90 * c_eff, 0.30, 1.80)


class StagnationThermostat:
    """Per-branch adaptive temperature `T_k in [T_min, T_max]` driven by cold-exploiter progress."""

    def __init__(
        self,
        num_modes: int,
        device: torch.device,
        t_init: float = 0.65,
        t_min: float = 0.12,
        t_max: float = 1.65,
        patience_updates: int = 6,
    ) -> None:
        self.K = int(num_modes)
        self.device = device
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.patience = int(patience_updates)

        self.temp = torch.full((self.K,), float(t_init), dtype=torch.float32, device=device)
        self.ema_metric = torch.full((self.K,), float("nan"), dtype=torch.float32, device=device)
        self.best_metric = torch.full((self.K,), -1e9, dtype=torch.float32, device=device)
        self.stall_count = torch.zeros(self.K, dtype=torch.long, device=device)
        self.esc_level = torch.zeros(self.K, dtype=torch.long, device=device)  # 0 -> L0, 1 -> L2, 2 -> L1

    @torch.no_grad()
    def update_from_progress(self, cold_metric_k: torch.Tensor) -> None:
        """Update per-branch temperature & abstraction escalation level from cold-exploiter performance."""
        raw_m = torch.nan_to_num(cold_metric_k.to(self.device, dtype=torch.float32), nan=-1e9)
        uninit = torch.isnan(self.ema_metric)
        self.ema_metric = torch.where(uninit, raw_m, 0.65 * self.ema_metric + 0.35 * raw_m)
        m = self.ema_metric

        tol = 1e-4 + 0.006 * self.best_metric.abs()
        first = self.best_metric < -1e8
        improved = first | (m > (self.best_metric + tol))

        self.best_metric = torch.where(improved, m, self.best_metric)
        self.stall_count = torch.where(improved, torch.zeros_like(self.stall_count), self.stall_count + 1)

        # Cool down on genuine cold-policy progress to exploit & polish; heat up & escalate level when stalled
        cooled = torch.clamp(self.temp * 0.86, min=self.t_min, max=self.t_max)
        need_heat = (~improved) & (self.stall_count >= self.patience)
        heated = torch.clamp(self.temp * 1.16 + 0.04, min=self.t_min, max=self.t_max)
        self.temp = torch.where(improved, cooled, torch.where(need_heat, heated, self.temp))

        at_high_t = need_heat & (self.temp >= 0.68 * self.t_max)
        self.esc_level = torch.where(
            improved,
            torch.clamp(self.esc_level - 1, min=0),
            torch.where(at_high_t, torch.clamp(self.esc_level + 1, max=2), self.esc_level),
        )
        self.stall_count = torch.where(need_heat, torch.zeros_like(self.stall_count), self.stall_count)

    def state_dict(self) -> dict[str, Any]:
        return {
            "temp": self.temp.detach().cpu(),
            "ema_metric": self.ema_metric.detach().cpu(),
            "best_metric": self.best_metric.detach().cpu(),
            "stall_count": self.stall_count.detach().cpu(),
            "esc_level": self.esc_level.detach().cpu(),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        for k in ("temp", "ema_metric", "best_metric", "stall_count", "esc_level"):
            if k in sd:
                getattr(self, k).copy_(sd[k].to(self.device))


class ScaleFreePinkNoiseBank:
    """`O(1)` per-step `1/f` Pink Noise via log-spaced octave AR(1) bank (`0` fixed timeframes).

    Superposes `B = ceil(log2(T_ep)) + 1` stationary unit-variance Ornstein-Uhlenbeck processes with
    correlation timescales `2^0, 2^1, ..., 2^(B-1)` steps (`1` step up to full episode horizon `T_ep`),
    normalized to exact marginal `N(0, 1)`!
    """

    def __init__(self, num_envs: int, act_dim: int, max_horizon_steps: int, device: torch.device) -> None:
        self.N = int(num_envs)
        self.A = int(act_dim)
        self.B = max(3, int(math.ceil(math.log2(max(4, max_horizon_steps)))) + 1)
        self.device = device

        taus = torch.tensor([float(2 ** b) for b in range(self.B)], dtype=torch.float32, device=device)
        rhos = torch.where(taus <= 1.01, torch.zeros_like(taus), torch.exp(-1.0 / taus))
        self.rho = rhos.view(1, self.B, 1)
        self.innov_scale = torch.sqrt(torch.clamp(1.0 - self.rho * self.rho, min=0.0))
        self.norm_factor = 1.0 / math.sqrt(float(self.B))
        self.state = torch.zeros((self.N, self.B, self.A), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset_worlds(self, w_ids: torch.Tensor) -> None:
        if w_ids.numel() > 0:
            self.state[w_ids] = torch.randn((int(w_ids.numel()), self.B, self.A), device=self.device)

    @torch.no_grad()
    def sample(self) -> torch.Tensor:
        eps = torch.randn_like(self.state)
        self.state.mul_(self.rho).add_(self.innov_scale * eps)
        return self.state.sum(dim=1) * self.norm_factor


class BodyBlindRND(nn.Module):
    """Lightweight proprioceptive Random Network Distillation (*Burda et al. ICLR 2019*) for flat plateaus."""

    def __init__(self, in_dim: int, out_dim: int = 32, hidden: int = 128) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(1, in_dim))
        self.register_buffer("obs_var", torch.ones(1, in_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.register_buffer("err_var", torch.tensor(1.0))
        self.register_buffer("err_count", torch.tensor(1e-4))

        self.target = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.predictor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=1e-3)

    def _norm(self, x_nd: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x_nd - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5), -5.0, 5.0)

    @torch.no_grad()
    def compute_novelty(self, x_nd: torch.Tensor, update_stats: bool = False) -> torch.Tensor:
        if update_stats:
            bm = x_nd.mean(dim=0, keepdim=True)
            bv = x_nd.var(dim=0, unbiased=False, keepdim=True)
            bc = float(x_nd.shape[0])
            tot = self.obs_count + bc
            delta = bm - self.obs_mean
            self.obs_mean.add_(delta * (bc / tot))
            self.obs_var.copy_((self.obs_var * self.obs_count + bv * bc + delta.pow(2) * (self.obs_count * bc / tot)) / tot)
            self.obs_count.copy_(tot)

        xn = self._norm(x_nd)
        err = (self.predictor(xn) - self.target(xn)).pow(2).mean(dim=-1)
        if update_stats:
            ev = err.var(unbiased=False)
            ec = float(err.numel())
            etot = self.err_count + ec
            self.err_var.copy_((self.err_var * self.err_count + ev * ec) / etot)
            self.err_count.copy_(etot)
        return torch.clamp(err / (torch.sqrt(self.err_var) + 1e-4), 0.0, 5.0)

    def fit_subsample(self, x_nd: torch.Tensor, batch_size: int = 2048) -> None:
        n = int(x_nd.shape[0])
        idx = torch.randint(0, n, (min(n, batch_size),), device=x_nd.device)
        xn = self._norm(x_nd[idx].detach())
        with torch.no_grad():
            tgt = self.target(xn)
        loss = (self.predictor(xn) - tgt).pow(2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()


class ExplorationController:
    """Unified plug-in exploration interface for `ppo_solver.py` and `fp64` CPU evaluators."""

    def __init__(
        self,
        kind: str,
        num_modes: int,
        envs_per_mode: int,
        act_dim: int,
        episode_steps: int,
        dt: float,
        tau0: float,
        device: torch.device,
        gamma: float = 0.999,
        task_obs_dim: int = 0,
        latent_dim: int = 4,
        max_temp: float = 1.65,
        init_temp: float = 0.45,
    ) -> None:
        if kind not in EXPLORER_CHOICES:
            raise ValueError(f"Unknown explorer '{kind}' (valid: {EXPLORER_CHOICES})")
        self.kind = kind
        self.K = int(num_modes)
        self.M = int(envs_per_mode)
        self.N = self.K * self.M
        self.A = int(act_dim)
        self.T_ep = int(episode_steps)
        self.dt = float(dt)
        self.tau0 = max(float(tau0), 1e-4)
        self.gamma = float(gamma)
        self.eff_horizon = min(float(self.T_ep), 1.0 / max(1.0 - self.gamma, 1e-4))
        self.device = device
        self.Z = int(latent_dim)

        # Convention: whenever `has_craziness_channel == True` (`kind != "white"`), the LAST observation channel
        # `obs[..., -1]` is ALWAYS `c_eff >= 0` (`c_eff == 0.0` on cold rank-0 worlds, quenched worlds, and `fp64` eval!).
        self.has_craziness_channel = kind != "white"
        if kind == "white":
            self.extra_obs_dim = 0
            self.hidden_code_dim = 0
        elif kind in ("pink_adaptive", "domino_diverse", "rnd_pink"):
            self.extra_obs_dim = 1  # [c_eff]
            self.hidden_code_dim = 0
        elif kind == "levy_quench":
            self.extra_obs_dim = self.Z + 1  # [z_eff (Z), c_eff (1)]
            self.hidden_code_dim = 0
        else:  # layer_craziness
            self.extra_obs_dim = self.Z + 3  # [z_eff (Z), c1 (1), c2 (1), c_eff (1)]
            self.hidden_code_dim = self.Z

        self.thermostat = StagnationThermostat(self.K, device, t_init=min(float(init_temp), float(max_temp)), t_max=float(max_temp))
        # Coldest `25%` of worlds (`m < M_cold`) have `rank == 0.0` (`c_eff == 0.0` exact test-time exploitation!);
        # remaining `75%` form a smooth power-law craziness spectrum `(0 -> 1]`.
        self.M_cold = max(1, self.M // 4) if self.M >= 4 else 1
        ranks = torch.zeros(self.M, dtype=torch.float32, device=device)
        if self.M > self.M_cold:
            hot_span = max(float(self.M - 1 - self.M_cold), 1.0)
            hot_idx = torch.arange(self.M - self.M_cold, dtype=torch.float32, device=device)
            ranks[self.M_cold :] = (hot_idx / hot_span).pow(1.35)
        self.world_rank_km = ranks.unsqueeze(0).expand(self.K, self.M)
        self.world_rank_n = self.world_rank_km.reshape(self.N)

        self.pink_bank: ScaleFreePinkNoiseBank | None = None
        if kind in ("pink_adaptive", "domino_diverse", "layer_craziness", "rnd_pink"):
            self.pink_bank = ScaleFreePinkNoiseBank(self.N, self.A, self.T_ep, device)
            self.pink_bank.reset_worlds(torch.arange(self.N, device=device))

        # Scale-free Pareto/Levy kick + cold quench state (`levy_quench` & `layer_craziness`)
        self.z_vec = torch.zeros((self.N, self.Z), dtype=torch.float32, device=device)
        self.kick_rem = torch.zeros(self.N, dtype=torch.long, device=device)
        self.quench_rem = torch.zeros(self.N, dtype=torch.long, device=device)
        self.min_kick_ticks = max(2, int(round(0.45 * self.tau0 / max(self.dt, 1e-4))))
        self.quench_ticks = max(4, int(round(2.20 * self.tau0 / max(self.dt, 1e-4))))

        # `DOMiNO` zero-prior sensorimotor occupancy prototypes (`10` universal body-frame dims: `gb(3), vb(3), wb(3), h/L(1)`)
        self.phi_dim = 10
        self.branch_proto = torch.zeros((self.K, self.phi_dim), dtype=torch.float32, device=device)
        self.branch_proto_ready = torch.zeros(self.K, dtype=torch.bool, device=device)
        self.div_weight = torch.linspace(0.0, 0.45, steps=max(self.K, 1), device=device)
        if self.K > 0:
            self.div_weight[0] = 0.0  # Branch 0 is always 100% pure undistorted task-reward greedy!

        # `RND` novelty module (`rnd_pink`)
        self.rnd: BodyBlindRND | None = None
        if kind == "rnd_pink" and task_obs_dim > 0:
            self.rnd = BodyBlindRND(int(task_obs_dim)).to(device)
        self._rnd_obs_buffer: list[torch.Tensor] = []

    def test_time_extra_obs_cpu(self) -> np.ndarray:
        """At deterministic `fp64` test time, `c_eff = 0` and `z_eff = 0` (100% in-distribution with cold `M_cold` worlds!)."""
        return np.zeros(self.extra_obs_dim, dtype=np.float32)

    @torch.no_grad()
    def reset_worlds(self, w_ids: torch.Tensor) -> None:
        if w_ids.numel() == 0:
            return
        if self.pink_bank is not None:
            self.pink_bank.reset_worlds(w_ids)
        self.z_vec[w_ids] = 0.0
        self.kick_rem[w_ids] = 0
        self.quench_rem[w_ids] = 0
        if self.kind in ("levy_quench", "layer_craziness"):
            self._step_levy_schedule(w_ids)

    @torch.no_grad()
    def _step_levy_schedule(self, subset_ids: torch.Tensor | None = None) -> None:
        """Advance scale-free `Hot Pareto/Levy Kick -> Cold c_eff=0 Quench` state machine."""
        temp_n = self.thermostat.temp.repeat_interleave(self.M)
        c_n = temp_n * self.world_rank_n

        if subset_ids is None:
            in_q = self.quench_rem > 0
            if bool(in_q.any()):
                self.quench_rem[in_q] -= 1
                self.z_vec[in_q] = 0.0

            in_k = (~in_q) & (self.kick_rem > 0)
            if bool(in_k.any()):
                self.kick_rem[in_k] -= 1
                just_end = in_k & (self.kick_rem == 0)
                if bool(just_end.any()):
                    self.quench_rem[just_end] = self.quench_ticks
                    self.z_vec[just_end] = 0.0

            need = (self.quench_rem <= 0) & (self.kick_rem <= 0) & (c_n > 0.02)
            ids = torch.where(need)[0]
        else:
            ids = subset_ids[c_n[subset_ids] > 0.02]

        if ids.numel() > 0:
            m_cnt = int(ids.numel())
            u = torch.clamp(torch.rand(m_cnt, device=self.device), min=1e-4, max=1.0)
            dur = torch.clamp((float(self.min_kick_ticks) * u.pow(-1.0 / 1.45)).long(), self.min_kick_ticks, self.T_ep)
            g_num = torch.randn((m_cnt, self.Z), device=self.device)
            chi2 = 0.5 * (torch.randn((m_cnt, 1), device=self.device).pow(2) + torch.randn((m_cnt, 1), device=self.device).pow(2))
            levy_dir = g_num / torch.sqrt(chi2 + 0.08)
            amp = torch.clamp(c_n[ids].unsqueeze(-1), 0.0, 2.0)
            self.z_vec[ids] = torch.clamp(amp * levy_dir, -3.0, 3.0)
            self.kick_rem[ids] = dur

    @torch.no_grad()
    def step_before_obs(self) -> torch.Tensor | None:
        """Advance exploration state for current tick -> `extra_obs_n` (with `c_eff` ALWAYS in the last column)."""
        if self.kind == "white":
            return None

        temp_k = self.thermostat.temp
        c_km = temp_k.unsqueeze(1) * self.world_rank_km
        c_n = c_km.reshape(self.N, 1)

        if self.kind in ("pink_adaptive", "domino_diverse", "rnd_pink"):
            return c_n

        self._step_levy_schedule(None)
        active_mask = (self.kick_rem > 0).float().unsqueeze(-1)
        z_eff = self.z_vec * active_mask
        c_eff = c_n * active_mask

        if self.kind == "levy_quench":
            return torch.cat([z_eff, c_eff], dim=-1)

        # `layer_craziness`: escalate perturbation amplitude across `(L0 motor, L2 synergy, L1 feature)` based on `esc_level`!
        esc_n = self.thermostat.esc_level.repeat_interleave(self.M).unsqueeze(-1)
        c2 = torch.where(esc_n >= 1, c_eff, 0.25 * c_eff)
        c1 = torch.where(esc_n >= 2, c_eff, 0.05 * c_eff)
        return torch.cat([z_eff, c1, c2, c_eff], dim=-1)

    @torch.no_grad()
    def sample_action(
        self,
        mean_kma: torch.Tensor,
        eff_std_kma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample behavior action `(act_tanh, act_raw, log_prob_under_eff_pi)` with exact marginal `N(mean, eff_std^2)`."""
        if self.pink_bank is not None:
            eps = self.pink_bank.sample().view(self.K, self.M, self.A)
        else:
            eps = torch.randn_like(mean_kma)
        araw = mean_kma + eff_std_kma * eps
        dist_pi = torch.distributions.Normal(mean_kma, eff_std_kma)
        return torch.tanh(araw), araw, dist_pi.log_prob(araw).sum(dim=-1)

    @torch.no_grad()
    def augment_reward(
        self,
        rew_km: torch.Tensor,
        sensorimotor_phi_kmd: torch.Tensor,
        task_obs_nd: torch.Tensor,
        step_idx: int = 0,
    ) -> torch.Tensor:
        """Apply zero-prior `DOMiNO` branch repulsion or stagnation-gated `RND` novelty (`0` on cold `M_cold` worlds!)."""
        out = rew_km
        if self.kind == "domino_diverse" and self.K > 1:
            phi = torch.nan_to_num(sensorimotor_phi_kmd[..., : self.phi_dim], nan=0.0)
            # Build each branch's occupancy prototype from its cold exploiter slice (`:M_cold`)
            cold_mean = phi[:, : self.M_cold, :].mean(dim=1)  # (K, D)
            for k in range(self.K):
                if not bool(self.branch_proto_ready[k].item()):
                    self.branch_proto[k].copy_(cold_mean[k])
                    self.branch_proto_ready[k] = True
                else:
                    self.branch_proto[k].mul_(0.95).add_(0.05 * cold_mean[k])

            out = rew_km.clone()
            temp_scale = torch.clamp(self.thermostat.temp / 0.80, 0.15, 1.50)
            per_step_floor = 0.25 / max(self.eff_horizon, 1.0)
            task_mag = max(float(rew_km[0].mean().abs().item()), per_step_floor)
            for k in range(1, self.K):
                if not bool(self.branch_proto_ready[:k].all().item()):
                    continue
                diffs = phi[k].unsqueeze(1) - self.branch_proto[:k].unsqueeze(0)  # (M, k, D)
                dists = torch.linalg.norm(diffs, dim=-1).min(dim=1).values        # (M,)
                rep_bonus = torch.tanh(dists / 1.05)
                w_k = float(self.div_weight[k].item()) * float(temp_scale[k].item())
                out[k] = out[k] + w_k * task_mag * rep_bonus

        elif self.kind == "rnd_pink":
            if self.rnd is None:
                self.rnd = BodyBlindRND(int(task_obs_nd.shape[-1])).to(self.device)
            nov_n = self.rnd.compute_novelty(task_obs_nd, update_stats=(step_idx % 8 == 0))
            if step_idx % 16 == 0:
                self._rnd_obs_buffer.append(task_obs_nd.detach())
            c_km = self.thermostat.temp.unsqueeze(1) * self.world_rank_km  # `0.0` on cold `:M_cold` worlds!
            # Scale intrinsic bonus by `1 / H_eff` so `H_eff` novel steps sum to `~0.18 * c_km` (breaks `0`-reward plateaus without drowning jumps)
            int_scale = max(0.18 / max(self.eff_horizon, 1.0), 0.06 * float(rew_km.mean().abs().item()))
            out = rew_km + int_scale * c_km * nov_n.view(self.K, self.M)

        return out

    def on_update_end(self, cold_metric_k: torch.Tensor) -> str:
        if self.kind == "rnd_pink" and self.rnd is not None and len(self._rnd_obs_buffer) > 0:
            cat_obs = torch.cat(self._rnd_obs_buffer, dim=0)
            self.rnd.fit_subsample(cat_obs, batch_size=2048)
            self.rnd.fit_subsample(cat_obs, batch_size=2048)
            self._rnd_obs_buffer.clear()

        self.thermostat.update_from_progress(cold_metric_k)
        t_mean = float(self.thermostat.temp.mean().item())
        e_max = int(self.thermostat.esc_level.max().item())
        return f"explorer={self.kind}(<T>={t_mean:.2f},esc={e_max})"

    def state_dict(self) -> dict[str, Any]:
        sd: dict[str, Any] = {
            "kind": self.kind,
            "thermostat": self.thermostat.state_dict(),
            "branch_proto": self.branch_proto.detach().cpu(),
            "branch_proto_ready": self.branch_proto_ready.detach().cpu(),
        }
        if self.rnd is not None:
            sd["rnd"] = {k: v.detach().cpu() for k, v in self.rnd.state_dict().items()}
        return sd

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if "thermostat" in sd:
            self.thermostat.load_state_dict(sd["thermostat"])
        if "branch_proto" in sd and sd["branch_proto"].shape == self.branch_proto.shape:
            self.branch_proto.copy_(sd["branch_proto"].to(self.device))
            self.branch_proto_ready.copy_(sd["branch_proto_ready"].to(self.device))
        if "rnd" in sd and self.rnd is not None:
            self.rnd.load_state_dict(sd["rnd"])
