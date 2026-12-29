"""Reusable Hardware-Invariant Grouped PPO Engine (`queries/ppo_solver.py`).

Decouples:
  1. Grouped Independent Specialist / Branch Networks (`ModularActorCritic`)
  2. Pluggable Exploration / Craziness Controller (`ExplorationController` from `queries/exploration_strategies.py`)
  3. Pluggable Task Objective (`TaskPlugin`: locomotion modes, unconstrained `max v`, pure-physics jumps, etc.)
  4. Atomic `Round 0` & periodic `latest.pt` / `checkpoint_resume.pt` stop-and-resume + `60 FPS` `watch.py` export.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from queries.exploration_strategies import ExplorationController, craziness_std_multiplier
from queries.minimal_se3_modes import GroupedLayerNorm, GroupedLinear, log, save_playable_npz


class ModularActorCritic(nn.Module):
    """`K` independent grouped MLPs (`0` negative transfer) with `c_eff`-conditioned std & hidden synergy projection."""

    def __init__(
        self,
        k: int,
        obs_dim: int,
        act_dim: int,
        hidden: int = 384,
        hidden_code_dim: int = 0,
        has_craziness_channel: bool = False,
    ) -> None:
        super().__init__()
        self.num_modes = int(k)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.hidden_code_dim = int(hidden_code_dim)
        self.has_craziness_channel = bool(has_craziness_channel)

        self.register_buffer("obs_mean", torch.zeros(k, 1, obs_dim))
        self.register_buffer("obs_var", torch.ones(k, 1, obs_dim))
        self.register_buffer("obs_count", torch.full((k, 1, 1), 1e-4))

        self.a_fc1, self.a_ln1 = GroupedLinear(k, obs_dim, hidden), GroupedLayerNorm(k, hidden)
        self.a_fc2, self.a_ln2 = GroupedLinear(k, hidden, hidden), GroupedLayerNorm(k, hidden)
        self.a_out = GroupedLinear(k, hidden, act_dim, gain=0.05)

        self.c_fc1, self.c_ln1 = GroupedLinear(k, obs_dim, hidden), GroupedLayerNorm(k, hidden)
        self.c_fc2, self.c_ln2 = GroupedLinear(k, hidden, hidden), GroupedLayerNorm(k, hidden)
        self.c_out = GroupedLinear(k, hidden, 1, gain=1.0)

        self.log_std = nn.Parameter(torch.full((k, 1, act_dim), -1.05, dtype=torch.float32))

        if self.hidden_code_dim > 0:
            g = torch.Generator()
            g.manual_seed(202604)
            scale = 0.45 / max(self.hidden_code_dim ** 0.5, 1.0)
            proj1 = torch.randn((k, self.hidden_code_dim, hidden), generator=g) * scale
            proj2 = torch.randn((k, self.hidden_code_dim, hidden), generator=g) * scale
            self.register_buffer("hid_proj1", proj1)
            self.register_buffer("hid_proj2", proj2)

    @torch.no_grad()
    def update_obs_stats(self, x_kmd: torch.Tensor) -> None:
        bm = x_kmd.mean(dim=1, keepdim=True)
        bv = x_kmd.var(dim=1, unbiased=False, keepdim=True)
        bc = float(x_kmd.shape[1])
        delta = bm - self.obs_mean
        tot = self.obs_count + bc
        self.obs_mean.add_(delta * (bc / tot))
        self.obs_var.copy_((self.obs_var * self.obs_count + bv * bc + delta.pow(2) * (self.obs_count * bc / tot)) / tot)
        self.obs_count.copy_(tot)

    def norm_obs(self, x_kmd: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x_kmd - self.obs_mean) / torch.sqrt(self.obs_var + 4e-3), -8.0, 8.0)

    def actor_mean(self, obs_raw_kmd: torch.Tensor) -> torch.Tensor:
        xn = self.norm_obs(obs_raw_kmd)
        h1 = self.a_ln1(self.a_fc1(xn))
        if self.hidden_code_dim > 0:
            # Extra tail layout for `layer_craziness`: `[z_eff (Z), c1 (1), c2 (1), c_eff (1)]`
            z_dim = self.hidden_code_dim
            tail = obs_raw_kmd[..., -(z_dim + 3) :]
            z_eff = tail[..., :z_dim]
            c1 = tail[..., z_dim : z_dim + 1]
            c2 = tail[..., z_dim + 1 : z_dim + 2]
            h1 = h1 + torch.bmm(z_eff * c1, self.hid_proj1)
            h2 = self.a_ln2(self.a_fc2(F.silu(h1))) + torch.bmm(z_eff * c2, self.hid_proj2)
            return self.a_out(F.silu(h2))
        h2 = self.a_ln2(self.a_fc2(F.silu(h1)))
        return self.a_out(F.silu(h2))

    def critic_val_raw(self, obs_raw_kmd: torch.Tensor) -> torch.Tensor:
        xn = self.norm_obs(obs_raw_kmd)
        h = F.silu(self.c_ln1(self.c_fc1(xn)))
        return self.c_out(F.silu(self.c_ln2(self.c_fc2(h)))).squeeze(-1)

    def current_std(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_std, -2.35, -0.40)).expand_as(ref_tensor)

    def effective_std(self, obs_raw_kmd: torch.Tensor, mean_kma: torch.Tensor) -> torch.Tensor:
        base = self.current_std(mean_kma)
        if not self.has_craziness_channel:
            return base
        c_eff = obs_raw_kmd[..., -1:]
        return torch.clamp(base * craziness_std_multiplier(c_eff), 0.05, 1.15)

    def evaluate_actions(
        self, obs_raw_kmd: torch.Tensor, action_raw_kma: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(obs_raw_kmd)
        std = self.effective_std(obs_raw_kmd, mean)
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(action_raw_kma).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic_val_raw(obs_raw_kmd)

    def act_single_cpu(self, idx: int, obs_1d: torch.Tensor) -> torch.Tensor:
        """Deterministic `< 0.2 ms` CPU inference (`z_eff = 0, c_eff = 0` at test time -> hidden projections vanish!)."""
        xb = obs_1d.view(1, -1)
        xn = torch.clamp((xb - self.obs_mean[idx]) / torch.sqrt(self.obs_var[idx] + 4e-3), -8.0, 8.0)
        h = F.silu(self.a_ln1.forward_one(idx, self.a_fc1.forward_one(idx, xn)))
        h = F.silu(self.a_ln2.forward_one(idx, self.a_fc2.forward_one(idx, h)))
        return torch.tanh(self.a_out.forward_one(idx, h))[0]


class TaskPlugin(Protocol):
    """Minimal task interface (`reset`, `read_obs`, `step_reward_done`, `fp64_eval`)."""

    solver_tag: str
    robot: str
    num_modes: int
    envs_per_mode: int
    base_task_obs_dim: int
    act_dim: int
    episode_steps: int
    is_finite_horizon: bool
    gamma: float
    gae_lam: float
    L: float
    v0: float
    tau0: float

    def reset_all_gpu(self) -> torch.Tensor: ...
    def reset_worlds_gpu(self, w_ids: torch.Tensor) -> None: ...
    def read_task_obs_and_phi_gpu(self) -> tuple[torch.Tensor, torch.Tensor]: ...
    def step_physics_and_reward_gpu(
        self, actions_na: torch.Tensor, m_cold: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
    def evaluate_fp64_cpu(
        self, ac: ModularActorCritic, explorer: ExplorationController
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Image.Image, dict[str, Any]]: ...
    def format_live_progress(self, cold_metric_k: torch.Tensor) -> str: ...
    def checkpoint_metadata(self) -> dict[str, Any]: ...


def run_modular_ppo(
    task: TaskPlugin,
    explorer: ExplorationController,
    save_dir: Path,
    updates: int = 400,
    rollout_steps: int = 64,
    mbs: int = 1024,
    lr: float = 2.8e-4,
    eval_every: int = 50,
    resume: bool = False,
    init_weights: str | None = None,
    stop_flag_fn: Any = None,
) -> dict[str, Any]:
    """Train any `TaskPlugin` x `ExplorationController` combination with atomic stop/resume & `60 FPS` outputs."""
    save_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()
    device = explorer.device

    K = task.num_modes
    M = task.envs_per_mode
    N = K * M
    T_roll = int(rollout_steps)
    tot_k = T_roll * M
    obs_dim = int(task.base_task_obs_dim + explorer.extra_obs_dim)
    act_dim = int(task.act_dim)

    ac = ModularActorCritic(
        K,
        obs_dim,
        act_dim,
        hidden=384,
        hidden_code_dim=explorer.hidden_code_dim,
        has_craziness_channel=explorer.has_craziness_channel,
    ).to(device)
    init_bias = getattr(task, "init_action_bias", None)
    if init_bias is not None:
        ac.a_out.weight.data.mul_(0.20)  # gain 0.01 around a_home so initial policy holds clean keyframe pose
        b_t = torch.as_tensor(init_bias, dtype=torch.float32, device=device).view(1, 1, act_dim).expand(K, 1, act_dim)
        ac.a_out.bias.data.copy_(b_t)
    init_ls = getattr(task, "init_log_std", None)
    if init_ls is not None:
        ac.log_std.data.fill_(float(init_ls))
    opt = torch.optim.AdamW(ac.parameters(), lr=float(lr), eps=1e-5)

    start_upd = 1
    res_p = save_dir / "checkpoint_resume.pt"
    if resume and res_p.is_file():
        rck = torch.load(res_p, map_location="cpu", weights_only=False)
        ac.load_state_dict(rck["model"])
        if rck.get("opt") is not None:
            opt.load_state_dict(rck["opt"])
        if rck.get("explorer") is not None:
            explorer.load_state_dict(rck["explorer"])
        start_upd = int(rck.get("update", 0)) + 1
        log(f"[RESUME] Loaded {res_p} -> continuing from Update {start_upd}/{updates}")
    elif init_weights is not None and Path(init_weights).is_file():
        wck = torch.load(init_weights, map_location="cpu", weights_only=False)
        wsd = wck["model"]
        cur_sd = ac.state_dict()
        for k_p, v_p in wsd.items():
            if k_p.startswith("c_"):
                continue  # Let critic warm up cleanly to new task reward during first 3 critic-only updates!
            if k_p in cur_sd:
                if v_p.shape == cur_sd[k_p].shape:
                    cur_sd[k_p].copy_(v_p)
                elif v_p.shape[0] == 1 and cur_sd[k_p].shape[0] == K and v_p.shape[1:] == cur_sd[k_p].shape[1:]:
                    cur_sd[k_p].copy_(v_p.expand_as(cur_sd[k_p]))
        ac.load_state_dict(cur_sd)
        ac.log_std.data.clamp_(min=-1.75)
        log(f"[WARM-START] Loaded actor + obs stats from {init_weights} (critic 3-upd warmup active)")

    def _assemble_obs(task_obs_nd: torch.Tensor, extra_ne: torch.Tensor | None) -> torch.Tensor:
        if extra_ne is None:
            return task_obs_nd.view(K, M, obs_dim)
        return torch.cat([task_obs_nd, extra_ne], dim=-1).view(K, M, obs_dim)

    def _save_and_eval(upd_i: int) -> dict[str, Any]:
        t_ev = time.perf_counter()
        sums, ents, film, extra_rep = task.evaluate_fp64_cpu(ac, explorer)
        film.save(save_dir / "visual_filmstrip.png")
        film.save(save_dir / f"visual_upd{upd_i:03d}.png")
        save_playable_npz(save_dir / "free_floor_showcase.npz", task.robot, ents)

        meta = task.checkpoint_metadata()
        payload = {
            "solver": task.solver_tag,
            "explorer_kind": explorer.kind,
            "extra_obs_dim": explorer.extra_obs_dim,
            "hidden_code_dim": explorer.hidden_code_dim,
            "has_craziness_channel": explorer.has_craziness_channel,
            "robot": task.robot,
            "update": upd_i,
            "L_span": task.L,
            "v0": task.v0,
            "tau0": task.tau0,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden": 384,
            **meta,
            "model": {k: v.detach().cpu() for k, v in ac.state_dict().items()},
            "summaries": sums,
        }
        tl = save_dir / "latest.tmp.pt"
        torch.save(payload, tl)
        os.replace(tl, save_dir / "latest.pt")

        pr = dict(payload)
        pr["opt"] = opt.state_dict()
        pr["explorer"] = explorer.state_dict()
        tr = save_dir / "checkpoint_resume.tmp.pt"
        torch.save(pr, tr)
        os.replace(tr, res_p)

        rep = {
            "solver": task.solver_tag,
            "explorer": explorer.kind,
            "robot": task.robot,
            "update": upd_i,
            "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
            "L_span_m": round(task.L, 4),
            "v0_mps": round(task.v0, 4),
            "tau0_s": round(task.tau0, 4),
            **extra_rep,
            "summaries": sums,
        }
        (save_dir / "REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        s_str = " | ".join(
            f"{s['name']}={s.get('primary_value', s.get('steady_v_mps', 0.0)):.3f}{s.get('primary_unit', 'm/s')}"
            for s in sums
        )
        log(f"=== [FP64 EVAL Upd {upd_i:03d} | {explorer.kind} | {time.perf_counter()-t_ev:.1f}s] {s_str} ===")
        return rep

    ids_all = task.reset_all_gpu()
    explorer.reset_worlds(ids_all)

    if start_upd == 1:
        with torch.no_grad():
            to0, _ = task.read_task_obs_and_phi_gpu()
            ex0 = explorer.step_before_obs()
            ac.update_obs_stats(_assemble_obs(to0, ex0))
        latest_rep = _save_and_eval(0)
    else:
        latest_rep = {}

    gamma, gae_lam, clip_eps = float(task.gamma), float(task.gae_lam), 0.20
    log(
        f"[Modular PPO] solver={task.solver_tag} | explorer={explorer.kind} (extra_obs={explorer.extra_obs_dim}, "
        f"hid_code={explorer.hidden_code_dim}, cold_slice={explorer.M_cold}/{M}) | K={K} x M={M} = {N} worlds | gamma={gamma}"
    )

    for upd in range(start_upd, int(updates) + 1):
        if stop_flag_fn is not None and stop_flag_fn():
            break
        t_u0 = time.perf_counter()

        b_obs = torch.zeros((T_roll, K, M, obs_dim), dtype=torch.float32, device=device)
        b_araw = torch.zeros((T_roll, K, M, act_dim), dtype=torch.float32, device=device)
        b_logp = torch.zeros((T_roll, K, M), dtype=torch.float32, device=device)
        b_rew = torch.zeros((T_roll, K, M), dtype=torch.float32, device=device)
        b_done = torch.zeros((T_roll, K, M), dtype=torch.float32, device=device)
        b_val = torch.zeros((T_roll, K, M), dtype=torch.float32, device=device)
        cold_metric_sum = torch.zeros(K, dtype=torch.float32, device=device)

        with torch.no_grad():
            for t in range(T_roll):
                t_obs, phi_nd = task.read_task_obs_and_phi_gpu()
                ex_obs = explorer.step_before_obs()
                ob_k = _assemble_obs(t_obs, ex_obs)
                if t % 8 == 0:
                    ac.update_obs_stats(ob_k)

                mean_k = ac.actor_mean(ob_k)
                eff_std_k = ac.effective_std(ob_k, mean_k)
                val_k = ac.critic_val_raw(ob_k)
                act_t, act_r, lp = explorer.sample_action(mean_k, eff_std_k)

                b_obs[t], b_araw[t], b_logp[t], b_val[t] = ob_k, act_r, lp, val_k

                rew_n, done_n, tout_boot_n, cold_step_k = task.step_physics_and_reward_gpu(
                    act_t.reshape(N, act_dim), explorer.M_cold
                )
                cold_metric_sum = cold_metric_sum + cold_step_k / float(T_roll)

                rew_km = explorer.augment_reward(rew_n.view(K, M), phi_nd.view(K, M, -1), t_obs, step_idx=t)

                # Bootstrap infinite-horizon time-limit truncations (`tout_boot_n` is False on true finite-horizon tasks!)
                if (not task.is_finite_horizon) and bool(tout_boot_n.any()):
                    t_obs_tr, _ = task.read_task_obs_and_phi_gpu()
                    ob_tr = _assemble_obs(t_obs_tr, ex_obs)
                    v_boot = ac.critic_val_raw(ob_tr).reshape(N)
                    rf = rew_km.reshape(N).clone()
                    rf[tout_boot_n] += gamma * v_boot[tout_boot_n]
                    rew_km = rf.view(K, M)

                b_rew[t] = rew_km
                b_done[t] = done_n.float().view(K, M)

                if bool(done_n.any()):
                    di = torch.where(done_n)[0]
                    task.reset_worlds_gpu(di)
                    explorer.reset_worlds(di)

            t_obs_e, _ = task.read_task_obs_and_phi_gpu()
            ex_e = explorer.step_before_obs()
            nval = ac.critic_val_raw(_assemble_obs(t_obs_e, ex_e))

            adv = torch.zeros_like(b_rew)
            gae = torch.zeros((K, M), dtype=torch.float32, device=device)
            for t in reversed(range(T_roll)):
                nt = 1.0 - b_done[t]
                nv = nval if t == T_roll - 1 else b_val[t + 1]
                gae = (b_rew[t] + gamma * nv * nt - b_val[t]) + gamma * gae_lam * nt * gae
                adv[t] = gae
            ret = adv + b_val

        f_obs = b_obs.permute(1, 0, 2, 3).reshape(K, tot_k, obs_dim)
        f_araw = b_araw.permute(1, 0, 2, 3).reshape(K, tot_k, act_dim)
        f_logp = b_logp.permute(1, 0, 2).reshape(K, tot_k)
        f_adv = adv.permute(1, 0, 2).reshape(K, tot_k)
        f_ret = ret.permute(1, 0, 2).reshape(K, tot_k)
        f_val = b_val.permute(1, 0, 2).reshape(K, tot_k)

        f_adv = (f_adv - f_adv.mean(dim=1, keepdim=True)) / (f_adv.std(dim=1, keepdim=True) + 1e-5)
        v_scale = 1.0 / (f_ret.var(dim=1, keepdim=True) + 1.0)
        pg_coef = 0.0 if (upd <= 3 and start_upd == 1) else 1.0
        ent_coef = 0.0020 if explorer.kind == "white" else 0.0002

        ac.train()
        for _ in range(4):
            perm = torch.argsort(torch.rand((K, tot_k), device=device), dim=1)
            for ms in range(0, tot_k, mbs):
                idx = perm[:, ms : ms + mbs]
                io = idx.unsqueeze(-1).expand(-1, -1, obs_dim)
                ia = idx.unsqueeze(-1).expand(-1, -1, act_dim)
                mb_o, mb_a = torch.gather(f_obs, 1, io), torch.gather(f_araw, 1, ia)
                mb_lp, mb_adv = torch.gather(f_logp, 1, idx), torch.gather(f_adv, 1, idx)
                mb_ret, mb_ov = torch.gather(f_ret, 1, idx), torch.gather(f_val, 1, idx)

                nlp, ent, nv = ac.evaluate_actions(mb_o, mb_a)
                rat = torch.exp(torch.clamp(nlp - mb_lp, -10.0, 10.0))
                pg = torch.max(-mb_adv * rat, -mb_adv * torch.clamp(rat, 1.0 - clip_eps, 1.0 + clip_eps)).mean()
                vc_l = mb_ov + torch.clamp(nv - mb_ov, -clip_eps, clip_eps)
                vl = 0.5 * (v_scale * torch.max((nv - mb_ret) ** 2, (vc_l - mb_ret) ** 2)).mean()
                loss = pg_coef * (pg - ent_coef * ent.mean()) + 0.5 * vl

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.85)
                opt.step()

        exp_status = explorer.on_update_end(cold_metric_sum)
        if upd % 10 == 0 or upd == 1:
            sps = int((K * tot_k) / max(time.perf_counter() - t_u0, 1e-4))
            log(f"[Upd {upd:03d}/{updates} | {sps:,} sps | {exp_status}] {task.format_live_progress(cold_metric_sum)}")

        if upd % int(eval_every) == 0 or upd == int(updates) or (stop_flag_fn is not None and stop_flag_fn()):
            latest_rep = _save_and_eval(upd)

    return latest_rep
