"""Universal Body-, World-, and Goal-Agnostic RL Solver (with Physical Guard & Almost-Live 3D Reload).

Core Design (ZERO body semantics, ZERO motion heuristics, ZERO goal-specific RL code):
  1. Minimal Embodied State (One Arbitrary Bolted Local Frame + 4-Frame History):
       - Proprioception (joint pos, vel, actuator force, prev action) + tactile skin +
         local accelerometer + local gyro + gravity direction in ONE arbitrary solid link's frame.
       - Stacked over the last K=4 ticks so the policy infers velocity & rebound timing on its own.
       - NO global (x, y, z), NO global linear velocity, NO per-link world heights, NO "upright" label.
  2. Black-Box Goal Interface (`BlackBoxGoal`):
       - Any goal is simply a scalar trajectory score J(tau_{0:t}) defined OUTSIDE the solver.
       - Step reward is ALWAYS scale-normalized marginal progress: r_t = (J_t - J_{t-1}) / J_scale.
       - Built-in plugins:
           * `max_height` : Peak height of highest surface point on the body (m)
           * `hold_high`  : Highest CoM height sustained over a full contiguous W=2.0s window (m)
           * `move_fast`  : Horizontal travel distance from Start (m)
           * `spin_fast`  : Cumulative body rotation around any axis (rad)
  3. Strict Physical-Validity Guard (Zero Integrator/Solver Exploits):
       - Rejects any step with excessive velocity (|qvel|>28), solver acceleration blowup (|qacc|>1500),
         sub-floor penetration (z < -0.005m), or impossible vertical jump (|dz|/dt > 12 m/s).
  4. Almost-Live 3D Auto-Reload + Resumable Training:
       - Atomically refreshes `highlights.npz`, `latest.pt`, `curves.png`, and `summary.json` every
         --live-interval updates (~15s), so `watch.py --playable <save_dir>/highlights.npz` auto-reloads live!

Usage:
  .venv/bin/python universal_solver.py --robot humanoid_neck --goal max_height --total-steps 100000000 --resume checkpoints_univ_humanoid_max_height/latest.pt
  .venv/bin/python watch.py --playable checkpoints_univ_humanoid_max_height/highlights.npz
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import warp as wp

from blind_env import BlindRobotEnv
from crazy_climb_poc import ExactGeomHeightCalculator, save_playable_highlights
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv


# =============================================================================
# 1. BLACK-BOX GOAL PLUGINS (External to the solver)
# =============================================================================

class BlackBoxGoal:
    name: str = "base"
    unit: str = ""

    def reset_worlds(self, ids: torch.Tensor, env: UniversalMjWarpEnv) -> None:
        raise NotImplementedError

    def eval_J(self, env: UniversalMjWarpEnv, bad: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def init_cpu_state(self, data: mujoco.MjData) -> dict[str, Any]:
        return {}

    def eval_step_cpu(self, data: mujoco.MjData, state: dict[str, Any]) -> float:
        raise NotImplementedError


class MaxHeightGoal(BlackBoxGoal):
    """Peak height of the highest surface point on the body (doesn't have to hold)."""
    name = "max_height"
    unit = "m"

    def __init__(self, env: UniversalMjWarpEnv, robot_bids: list[int], device: torch.device) -> None:
        self.geom_xpos = wp.to_torch(env.mjw_data.geom_xpos)
        self.geom_xquat = wp.to_torch(env.mjw_data.geom_xquat)
        self.calc = ExactGeomHeightCalculator(env.model, robot_bids, device)
        self.best_z = torch.zeros(env.num_envs, device=device)

    def reset_worlds(self, ids: torch.Tensor, env: UniversalMjWarpEnv) -> None:
        z = self.calc.highest_z_gpu(self.geom_xpos, self.geom_xquat)
        self.best_z[ids] = z[ids]

    def eval_J(self, env: UniversalMjWarpEnv, bad: torch.Tensor) -> torch.Tensor:
        z = torch.where(bad, torch.zeros_like(self.best_z), self.calc.highest_z_gpu(self.geom_xpos, self.geom_xquat))
        self.best_z = torch.maximum(self.best_z, z)
        return self.best_z

    def init_cpu_state(self, data: mujoco.MjData) -> dict[str, Any]:
        return {"best": self.calc.highest_z_cpu(data)}

    def eval_step_cpu(self, data: mujoco.MjData, state: dict[str, Any]) -> float:
        state["best"] = max(state["best"], self.calc.highest_z_cpu(data))
        return state["best"]


class HoldHighGoal(BlackBoxGoal):
    """True sustained hold: highest CoM height maintained continuously over a full W-second window!

    J(tau_{0:t}) = max_{k <= t} min_{u in [k-W, k]} com_z(s_u).
    - Climb-time invariant: reaching 0.60m at t=7s and holding 2s beats 0.30m held for 10s!
    - Jump-proof: brief airborne leaps drop back inside the 2s window, so window-min stays low!
    """
    name = "hold_high"
    unit = "m"

    def __init__(
        self,
        env: UniversalMjWarpEnv,
        robot_bids: list[int],
        device: torch.device,
        dt_ctrl: float,
        hold_seconds: float = 2.0,
    ) -> None:
        self.r_bids = torch.tensor(robot_bids, dtype=torch.long, device=device)
        self.r_bids_list = robot_bids
        masses = np.array([float(env.model.body_mass[b]) for b in robot_bids], dtype=np.float32)
        masses /= max(1e-6, float(masses.sum()))
        self.masses_np = masses
        self.masses = torch.as_tensor(masses, dtype=torch.float32, device=device)
        self.win_len = max(4, int(round(hold_seconds / dt_ctrl)))
        self.ring = torch.zeros((env.num_envs, self.win_len), dtype=torch.float32, device=device)
        self.ptr = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        self.best_hold = torch.zeros(env.num_envs, dtype=torch.float32, device=device)
        self.all_arange = torch.arange(env.num_envs, device=device)

    def _com_z_gpu(self, env: UniversalMjWarpEnv) -> torch.Tensor:
        z = torch.nan_to_num(env.xpos[:, self.r_bids, 2], nan=0.0, posinf=0.0, neginf=0.0)
        return (z * self.masses.unsqueeze(0)).sum(dim=-1)

    def reset_worlds(self, ids: torch.Tensor, env: UniversalMjWarpEnv) -> None:
        cz = self._com_z_gpu(env)[ids]
        self.ring[ids] = cz.unsqueeze(1).expand(-1, self.win_len)
        self.ptr[ids] = 0
        self.best_hold[ids] = cz

    def eval_J(self, env: UniversalMjWarpEnv, bad: torch.Tensor) -> torch.Tensor:
        cz = torch.where(bad, torch.zeros_like(self.best_hold), self._com_z_gpu(env))
        self.ring[self.all_arange, self.ptr] = cz
        self.ptr = (self.ptr + 1) % self.win_len
        win_min = self.ring.min(dim=1).values
        win_min = torch.where(bad, torch.zeros_like(win_min), win_min)
        self.best_hold = torch.maximum(self.best_hold, win_min)
        return self.best_hold

    def init_cpu_state(self, data: mujoco.MjData) -> dict[str, Any]:
        zs = np.array([float(data.xpos[b, 2]) for b in self.r_bids_list], dtype=np.float32)
        c0 = float(np.sum(zs * self.masses_np))
        return {"buf": deque([c0] * self.win_len, maxlen=self.win_len), "best": c0}

    def eval_step_cpu(self, data: mujoco.MjData, state: dict[str, Any]) -> float:
        zs = np.array([float(data.xpos[b, 2]) for b in self.r_bids_list], dtype=np.float32)
        cz = float(np.sum(zs * self.masses_np))
        state["buf"].append(cz)
        state["best"] = max(state["best"], min(state["buf"]))
        return state["best"]


class MoveFastGoal(BlackBoxGoal):
    """Travel as far/fast as possible in any horizontal direction from Start."""
    name = "move_fast"
    unit = "m"

    def __init__(self, env: UniversalMjWarpEnv, device: torch.device) -> None:
        self.root_bid = env._root_body_id
        self.start_xy = torch.zeros((env.num_envs, 2), device=device)
        self.best_dist = torch.zeros(env.num_envs, device=device)

    def reset_worlds(self, ids: torch.Tensor, env: UniversalMjWarpEnv) -> None:
        xy = torch.nan_to_num(env.xpos[:, self.root_bid, :2], nan=0.0)
        self.start_xy[ids] = xy[ids]
        self.best_dist[ids] = 0.0

    def eval_J(self, env: UniversalMjWarpEnv, bad: torch.Tensor) -> torch.Tensor:
        xy = torch.nan_to_num(env.xpos[:, self.root_bid, :2], nan=0.0)
        dist = torch.linalg.norm(xy - self.start_xy, dim=-1)
        dist = torch.where(bad, torch.zeros_like(dist), dist)
        self.best_dist = torch.maximum(self.best_dist, dist)
        return self.best_dist

    def init_cpu_state(self, data: mujoco.MjData) -> dict[str, Any]:
        return {"start_xy": data.xpos[self.root_bid, :2].copy(), "best": 0.0}

    def eval_step_cpu(self, data: mujoco.MjData, state: dict[str, Any]) -> float:
        d = float(np.linalg.norm(data.xpos[self.root_bid, :2] - state["start_xy"]))
        state["best"] = max(state["best"], d)
        return state["best"]


class SpinFastGoal(BlackBoxGoal):
    """Total accumulated body rotation (radians spun around any axis)."""
    name = "spin_fast"
    unit = "rad"

    def __init__(self, env: UniversalMjWarpEnv, device: torch.device, dt_ctrl: float) -> None:
        self.has_fj = env._has_freejoint
        self.r0 = env._root_dof_adr
        self.dt = dt_ctrl
        self.cum_rad = torch.zeros(env.num_envs, device=device)

    def reset_worlds(self, ids: torch.Tensor, env: UniversalMjWarpEnv) -> None:
        self.cum_rad[ids] = 0.0

    def eval_J(self, env: UniversalMjWarpEnv, bad: torch.Tensor) -> torch.Tensor:
        if self.has_fj:
            w = torch.linalg.norm(torch.nan_to_num(env.qvel[:, self.r0 + 3 : self.r0 + 6], nan=0.0), dim=-1)
        else:
            w = torch.linalg.norm(torch.nan_to_num(env.qvel, nan=0.0), dim=-1)
        inc = torch.where(bad, torch.zeros_like(w), torch.clamp(w, 0.0, 20.0) * self.dt)
        self.cum_rad = self.cum_rad + inc
        return self.cum_rad

    def init_cpu_state(self, data: mujoco.MjData) -> dict[str, Any]:
        return {"cum": 0.0}

    def eval_step_cpu(self, data: mujoco.MjData, state: dict[str, Any]) -> float:
        w = float(np.linalg.norm(data.qvel[self.r0 + 3 : self.r0 + 6])) if self.has_fj else float(np.linalg.norm(data.qvel))
        state["cum"] += min(20.0, w) * self.dt
        return state["cum"]


def make_goal(
    name: str, env: UniversalMjWarpEnv, robot_bids: list[int], device: torch.device, dt_ctrl: float, hold_seconds: float
) -> BlackBoxGoal:
    if name == "max_height":
        return MaxHeightGoal(env, robot_bids, device)
    if name == "hold_high":
        return HoldHighGoal(env, robot_bids, device, dt_ctrl, hold_seconds=hold_seconds)
    if name == "move_fast":
        return MoveFastGoal(env, device)
    if name == "spin_fast":
        return SpinFastGoal(env, device, dt_ctrl)
    raise ValueError(f"Unknown goal: {name}")


# =============================================================================
# 2. UNIVERSAL SOLVER CORE
# =============================================================================

class RunningMeanStd(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        bm = x.mean(dim=0)
        bv = x.var(dim=0, unbiased=False)
        bc = float(x.shape[0])
        delta = bm - self.mean
        tot = self.count + bc
        self.mean.add_(delta * (bc / tot))
        m_a = self.var * self.count
        m_b = bv * bc
        self.var.copy_((m_a + m_b + delta.pow(2) * (self.count * bc / tot)) / tot)
        self.count.copy_(tot)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -6.0, 6.0)


class StateDepActorCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 384) -> None:
        super().__init__()
        self.rms = RunningMeanStd(in_dim)
        self.actor_body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
        )
        self.mean_head = nn.Linear(hidden, act_dim)
        self.logstd_head = nn.Linear(hidden, act_dim)
        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.05)
        nn.init.orthogonal_(self.logstd_head.weight, gain=0.02)
        nn.init.constant_(self.logstd_head.bias, -0.55)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward_stats(self, x: torch.Tensor, min_std: float = 0.08) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = self.rms.normalize(x)
        h = self.actor_body(xn)
        mean = torch.tanh(self.mean_head(h))
        log_std = torch.clamp(self.logstd_head(h), math.log(min_std), math.log(1.05))
        std = log_std.exp()
        val = self.critic(xn).squeeze(-1)
        return mean, std, val

    def act(
        self, x: torch.Tensor, std_mult: torch.Tensor | None = None, min_std: float = 0.08
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward_stats(x, min_std=min_std)
        s_eff = std if std_mult is None else torch.clamp(std * std_mult.unsqueeze(-1), min=min_std, max=1.40)
        a = torch.distributions.Normal(mean, s_eff).sample()
        logp = torch.distributions.Normal(mean, std).log_prob(a).sum(dim=-1)
        return a, logp, val

    def evaluate(self, x: torch.Tensor, a: torch.Tensor, min_std: float = 0.08) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward_stats(x, min_std=min_std)
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(a).sum(dim=-1), dist.entropy().sum(dim=-1), val

    @torch.no_grad()
    def shrink_and_perturb_head(self, noise_scale: float = 0.07) -> None:
        fresh = torch.empty_like(self.mean_head.weight)
        nn.init.orthogonal_(fresh, gain=0.05)
        self.mean_head.weight.mul_(1.0 - noise_scale).add_(fresh * noise_scale)
        self.mean_head.bias.mul_(1.0 - noise_scale)
        self.logstd_head.bias.clamp_(min=math.log(0.35))


class UnsupervisedParetoArchive:
    """Heuristic-free Go-Explore archive using frozen random projection of raw internal sensors."""

    def __init__(self, obs_dim: int, nq: int, nv: int, act_dim: int, device: torch.device, cap: int = 128, desc_dim: int = 16) -> None:
        self.cap = cap
        self.half = cap // 2
        self.device = device
        proj = torch.empty((obs_dim, desc_dim), device=device)
        nn.init.orthogonal_(proj)
        self.proj = proj

        self.qpos = torch.zeros((cap, nq), dtype=torch.float32, device=device)
        self.qvel = torch.zeros((cap, nv), dtype=torch.float32, device=device)
        self.sact = torch.zeros((cap, act_dim), dtype=torch.float32, device=device)
        self.desc = torch.zeros((cap, desc_dim), dtype=torch.float32, device=device)
        self.score = torch.full((cap,), -1e9, dtype=torch.float32, device=device)
        self.visits = torch.zeros(cap, dtype=torch.float32, device=device)
        self.filled = torch.zeros(cap, dtype=torch.bool, device=device)

    @torch.no_grad()
    def _embed(self, sensor_norm: torch.Tensor) -> torch.Tensor:
        z = sensor_norm @ self.proj
        return z / (torch.linalg.norm(z, dim=-1, keepdim=True) + 1e-6)

    @torch.no_grad()
    def update_batch(
        self,
        sensor_norm: torch.Tensor,
        score_J: torch.Tensor,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        sact: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if not bool(valid_mask.any()):
            return
        ids = torch.where(valid_mask)[0]
        if ids.numel() > 256:
            ids = ids[torch.randperm(ids.numel(), device=self.device)[:256]]
        z_cand = self._embed(sensor_norm[ids])
        sc_cand = score_J[ids]

        n_nov = int(self.filled[: self.half].sum().item())
        if n_nov < self.half:
            slot = n_nov
            pick = int(torch.randint(0, ids.numel(), (1,), device=self.device).item())
            wid = int(ids[pick].item())
            self.qpos[slot] = qpos[wid]
            self.qvel[slot] = qvel[wid]
            self.sact[slot] = sact[wid]
            self.desc[slot] = z_cand[pick]
            self.score[slot] = sc_cand[pick]
            self.visits[slot] = 0.0
            self.filled[slot] = True
        else:
            d_mat = torch.cdist(z_cand, self.desc[: self.half])
            min_d, _ = d_mat.min(dim=1)
            best_c = int(torch.argmax(min_d).item())
            self_d = torch.cdist(self.desc[: self.half], self.desc[: self.half])
            self_d.fill_diagonal_(1e9)
            crowd_d, _ = self_d.min(dim=1)
            replace_slot = int(torch.argmin(crowd_d).item())
            if float(min_d[best_c].item()) > float(crowd_d[replace_slot].item()) * 1.05:
                wid = int(ids[best_c].item())
                self.qpos[replace_slot] = qpos[wid]
                self.qvel[replace_slot] = qvel[wid]
                self.sact[replace_slot] = sact[wid]
                self.desc[replace_slot] = z_cand[best_c]
                self.score[replace_slot] = sc_cand[best_c]
                self.visits[replace_slot] = 0.0

        order = torch.argsort(sc_cand, descending=True)
        n_fit = int(self.filled[self.half :].sum().item())
        for k in order[:12].tolist():
            zc = z_cand[k]
            sc = float(sc_cand[k].item())
            wid = int(ids[k].item())
            if n_fit == 0:
                slot = self.half
                n_fit = 1
            else:
                active_d = torch.linalg.norm(self.desc[self.half : self.half + n_fit] - zc.unsqueeze(0), dim=-1)
                nearest_i = int(torch.argmin(active_d).item())
                if float(active_d[nearest_i].item()) < 0.28:
                    slot = self.half + nearest_i
                    if sc <= float(self.score[slot].item()) + 1e-4:
                        continue
                elif n_fit < self.half:
                    slot = self.half + n_fit
                    n_fit += 1
                else:
                    worst_i = int(torch.argmin(self.score[self.half :]).item())
                    slot = self.half + worst_i
                    if sc <= float(self.score[slot].item()) + 1e-4:
                        continue
            self.qpos[slot] = qpos[wid]
            self.qvel[slot] = qvel[wid]
            self.sact[slot] = sact[wid]
            self.desc[slot] = zc
            self.score[slot] = sc
            self.visits[slot] = 0.0
            self.filled[slot] = True

    @torch.no_grad()
    def sample(self, n: int, crazy_level: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        valid = torch.where(self.filled)[0]
        if valid.numel() == 0:
            return None
        sc = self.score[valid]
        sc_norm = (sc - sc.mean()) / (sc.std() + 1e-6)
        nov_bonus = 1.0 / torch.sqrt(1.0 + self.visits[valid])
        logits = sc_norm + (0.6 + 0.55 * crazy_level) * nov_bonus
        probs = torch.softmax(logits, dim=0)
        pick = valid[torch.multinomial(probs, n, replacement=True)]
        self.visits.index_add_(0, pick, torch.ones(n, device=self.device) / max(1.0, float(n) / 16.0))
        return self.qpos[pick], self.qvel[pick], self.sact[pick]

    def num_filled(self) -> int:
        return int(self.filled.sum().item())


def make_embodied_frame_gpu(env: UniversalMjWarpEnv, obs: torch.Tensor) -> torch.Tensor:
    rq = env.xquat[:, env._root_body_id]
    grav_local = _quat_rotate_inv(rq, env._grav_world.expand(env.num_envs, 3))
    return torch.nan_to_num(torch.cat([obs, grav_local], dim=-1), nan=0.0, posinf=0.0, neginf=0.0)


def generate_multiscale_burst(
    phase: torch.Tensor,
    mode: torch.Tensor,
    target_a: torch.Tensor,
    freq: torch.Tensor,
    crazy_level: int,
) -> torch.Tensor:
    amp = min(1.0, 0.78 + 0.05 * crazy_level)
    a_hold = target_a * amp
    a_osc = torch.sin(phase.unsqueeze(-1) * freq + target_a * math.pi) * amp
    flip_s = torch.where(phase < 0.45, torch.full_like(phase, 1.0), torch.full_like(phase, -1.0)).unsqueeze(-1)
    a_flip = torch.sign(target_a) * flip_s * amp
    out = torch.where((mode == 0).unsqueeze(-1), a_hold, a_osc)
    out = torch.where((mode == 2).unsqueeze(-1), a_flip, out)
    return torch.clamp(out, -1.0, 1.0)


def eval_deterministic_cpu(
    robot: str,
    goal: BlackBoxGoal,
    ac: StateDepActorCritic,
    ep_len: int,
    frame_skip: int,
    action_smoothing: float,
    k_hist: int,
    device: torch.device,
) -> dict[str, Any]:
    env = BlindRobotEnv(
        robot=robot,
        max_steps=0,
        frame_skip=frame_skip,
        action_smoothing=action_smoothing,
        sensor_noise=0.0,
        randomize_reset=False,
    )
    env.model.opt.ls_iterations = max(int(env.model.opt.ls_iterations), 100)
    obs, _ = env.reset()
    root_bid = int(env.model.body(env._root_name).id)
    g_state = goal.init_cpu_state(env.data)

    def _qrot_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        w, xyz = q[0], q[1:4]
        t = 2.0 * np.cross(-xyz, v)
        return v + w * t + np.cross(-xyz, t)

    def _frame(o: np.ndarray) -> np.ndarray:
        rq = env.data.xquat[root_bid].astype(np.float32)
        gl = _qrot_inv(rq, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        return np.concatenate([o, gl]).astype(np.float32)

    f0 = _frame(obs)
    hist = np.tile(f0, (k_hist, 1))
    q_list, j_list = [], []
    j_now = goal.eval_step_cpu(env.data, g_state)
    max_qvel, max_qacc = 0.0, 0.0
    phys_glitch = False

    ac.eval()
    with torch.no_grad():
        for _ in range(ep_len):
            q_list.append(env.data.qpos.copy())
            j_list.append(j_now)
            x = torch.as_tensor(hist.reshape(1, -1), dtype=torch.float32, device=device)
            mean, _, _ = ac.forward_stats(x)
            obs, _, _, _, _ = env.step(mean[0].cpu().numpy())
            if (not np.isfinite(env.data.qpos).all()) or (not np.isfinite(env.data.qvel).all()):
                phys_glitch = True
                break
            qv = float(np.abs(env.data.qvel).max())
            qa = float(np.abs(env.data.qacc).max())
            max_qvel = max(max_qvel, qv)
            max_qacc = max(max_qacc, qa)
            root_spd = float(np.linalg.norm(env.data.qvel[:3])) if env._root_freejoint_name else 0.0
            min_bz = float(np.min(env.data.xpos[1:, 2]))
            if qv > 55.0 or root_spd > 10.0 or min_bz < 0.0:
                phys_glitch = True
                break
            j_now = goal.eval_step_cpu(env.data, g_state)
            hist[:-1] = hist[1:]
            hist[-1] = _frame(obs)
    ac.train()
    j_arr = np.array(j_list, dtype=np.float32)
    return {
        "qpos": np.stack(q_list, axis=0),
        "peak_idx": int(np.argmax(j_arr)),
        "final_J": float(j_now),
        "peak_J": float(np.max(j_arr)),
        "max_qvel": round(max_qvel, 2),
        "max_qacc": round(max_qacc, 1),
        "phys_clean": not phys_glitch,
    }


def save_curves_atomic(
    robot: str,
    goal: BlackBoxGoal,
    history: list[dict[str, float]],
    out_dir: Path,
) -> None:
    if not history:
        return
    st_m = [h["steps"] / 1e6 for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(alpha=0.22, color="#94a3b8")
        for sp in ax.spines.values():
            sp.set_color("#475569")

    axes[0].plot(st_m, [h["birth_best_J"] for h in history], color="#38bdf8", lw=2.2, label=f"0-TP Peak J ({goal.unit})")
    axes[0].plot(st_m, [h["birth_top1_J"] for h in history], color="#facc15", lw=1.8, label="Birth#0 Top-1% J")
    axes[0].plot(st_m, [h["calm_mean_J"] for h in history], color="#4ade80", lw=1.9, label="Calm-Core Mean J")
    axes[0].plot(st_m, [h["frontier_best_J"] for h in history], color="#f472b6", lw=1.4, ls="--", label="Frontier Peak J")
    polish_steps = [h["steps"] / 1e6 for h in history if h.get("phase") == "polish"]
    if polish_steps:
        axes[0].axvline(polish_steps[0], color="#c084fc", ls=":", lw=1.8, label="Polish Phase")
    axes[0].set_title(f"Universal Solver: {robot} | goal={goal.name}", color="#f8fafc", fontsize=11)
    axes[0].set_xlabel("Env Steps (M)", color="#cbd5e1")
    axes[0].set_ylabel(f"Goal Score J ({goal.unit})", color="#cbd5e1")
    axes[0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.0)

    axes[1].step(st_m, [h["crazy_level"] for h in history], where="post", color="#fb7185", lw=2.0, label="Crazy Level (L0-L6)")
    ax2 = axes[1].twinx()
    ax2.plot(st_m, [h["mean_std"] for h in history], color="#38bdf8", lw=1.8, label="Mean Policy std(s)")
    ax2.tick_params(colors="#38bdf8")
    ax2.set_ylabel("Policy std(s)", color="#38bdf8")
    axes[1].set_title("Explore -> Polish Thermostat & State-Dep std(s)", color="#f8fafc", fontsize=11)
    axes[1].set_xlabel("Env Steps (M)", color="#cbd5e1")
    axes[1].set_ylabel("Crazy Level", color="#fb7185")
    axes[1].legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.0)

    fig.tight_layout()
    tmp = out_dir / "curves.tmp.png"
    fig.savefig(tmp, facecolor=fig.get_facecolor())
    plt.close(fig)
    tmp.replace(out_dir / "curves.png")


def render_filmstrip(
    robot: str,
    goal: BlackBoxGoal,
    clips: list[dict[str, Any]],
    dt_clip: float,
    out_dir: Path,
) -> None:
    if not clips:
        return
    picked = clips if len(clips) <= 4 else [clips[0], clips[len(clips) // 2], clips[-2], clips[-1]]
    env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, height=220, width=280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.9 if robot != "snake" else 2.0
    cam.elevation = -16.0
    cam.azimuth = 125.0

    rows = []
    n_cols = 7
    for c in picked:
        q_seq = c["qpos"]
        T = len(q_seq)
        peak_i = int(c.get("peak_idx", T - 1))
        if goal.name in ("move_fast", "hold_high", "spin_fast"):
            idxs = np.linspace(0, T - 1, n_cols).astype(int)
        else:
            span = int(round(2.4 / dt_clip))
            start_i = max(0, peak_i - span)
            end_i = min(T - 1, peak_i + max(4, span // 6))
            approach = np.linspace(start_i, peak_i, n_cols - 2).astype(int)
            idxs = np.concatenate([[0], approach, [end_i]])
            idxs[n_cols - 2] = peak_i

        tiles = []
        for col_i, fi in enumerate(idxs):
            d.qpos[:] = q_seq[int(fi)]
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            cam.lookat[0] = float(d.body(env._root_name).xpos[0])
            cam.lookat[1] = float(d.body(env._root_name).xpos[1])
            cam.lookat[2] = max(0.35, float(d.body(env._root_name).xpos[2]) * 0.6)
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, 280, 22], fill=(15, 23, 42))
            is_pk = (goal.name == "max_height") and (col_i == n_cols - 2)
            tag = "PEAK!" if is_pk else f"t={int(fi)*dt_clip:.2f}s"
            dr.text((6, 4), tag, fill=(250, 204, 21) if is_pk else (226, 232, 240))
            tiles.append(np.asarray(img))

        row = np.concatenate(tiles, axis=1)
        banner = Image.new("RGB", (row.shape[1], 28), (15, 23, 42))
        ImageDraw.Draw(banner).text((10, 6), f"{c['title']}  —  {c['subtitle']}", fill=(56, 189, 248))
        rows.append(np.concatenate([np.asarray(banner), row], axis=0))

    renderer.close()
    tmp = out_dir / "showcase_filmstrip.tmp.png"
    Image.fromarray(np.concatenate(rows, axis=0)).save(tmp)
    tmp.replace(out_dir / "showcase_filmstrip.png")


def _load_existing_clips(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        b = np.load(path, allow_pickle=False)
        meta = json.loads(str(b["metadata_json"]))
        out = []
        for m in meta:
            if m.get("category") in ("live_latest", "final_deterministic"):
                continue
            out.append(
                {
                    "qpos": b[m["key"]].copy(),
                    "peak_idx": 0,
                    "steps": int(m.get("steps", 0)),
                    "category": str(m.get("category", "search")),
                    "title": str(m.get("title", "")),
                    "subtitle": str(m.get("subtitle", "")),
                }
            )
        return out
    except Exception:
        return []


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    N = args.num_envs
    H = args.rollout_steps
    ep_len = args.ep_len
    k_hist = args.hist_len
    dt_ctrl = 0.004 * args.frame_skip
    clip_stride = max(1, int(round(0.04 / dt_ctrl)))
    dt_clip = dt_ctrl * clip_stride

    # Default to physical smoothing (0.35) on light snake unless explicitly overridden
    alpha = args.action_smoothing
    if alpha is None:
        alpha = 0.35 if args.robot == "snake" else 1.0

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=N,
        frame_skip=args.frame_skip,
        action_smoothing=alpha,
        motor_noise=0.0,
        sensor_noise=0.0,
        device=str(device),
    )
    # Increase solver linesearch budget to prevent contact-linesearch overflow exploits
    env.model.opt.ls_iterations = max(int(env.model.opt.ls_iterations), 100)
    env.mjw_model.opt.ls_iterations = max(int(env.mjw_model.opt.ls_iterations), 100)

    ext_set = set(env._ext_body_ids)
    r_bids_list = [b for b in range(1, env.model.nbody) if b not in ext_set]
    robot_bids = torch.tensor(r_bids_list, dtype=torch.long, device=device)
    goal = make_goal(args.goal, env, r_bids_list, device, dt_ctrl, args.hold_seconds)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    highlights_path = out_dir / "highlights.npz"

    N_calm = N // 4
    N_birth = N // 2 if args.use_archive else N
    w_idx_all = torch.arange(N, device=device)
    is_calm_search = w_idx_all < N_calm
    birth_arange = torch.arange(N_birth, device=device)

    obs = env.reset_all(q_jitter=0.02)
    all_ids = torch.arange(N, device=device)
    goal.reset_worlds(all_ids, env)
    j_cur = goal.eval_J(env, torch.zeros(N, dtype=torch.bool, device=device)).clone()
    j_init_val = float(j_cur.mean().item())
    ep_best_j = j_cur.clone()
    ep_step = torch.zeros(N, dtype=torch.long, device=device)
    if N_birth < N:
        ep_step[N_birth:] = torch.randint(0, ep_len, (N - N_birth,), device=device)
    world_stall = torch.zeros(N, dtype=torch.long, device=device)
    prev_root_z = env.xpos[:, env._root_body_id, 2].clone()

    f0 = make_embodied_frame_gpu(env, obs)
    frame_dim = int(f0.shape[-1])
    hist_buf = f0.unsqueeze(1).repeat(1, k_hist, 1)
    in_dim = k_hist * frame_dim

    sensor_rms = RunningMeanStd(frame_dim).to(device)
    archive = UnsupervisedParetoArchive(frame_dim, env.nq, env.nv, env.act_dim, device=device, cap=128)

    tape_len = (ep_len + clip_stride - 1) // clip_stride
    tape_qpos = torch.zeros((N_birth, tape_len, env.nq), dtype=torch.float32, device=device)
    tape_j = torch.zeros((N_birth, tape_len), dtype=torch.float32, device=device)

    burst_rem = torch.zeros(N, dtype=torch.long, device=device)
    burst_dur = torch.ones(N, dtype=torch.long, device=device)
    burst_mode = torch.zeros(N, dtype=torch.long, device=device)
    burst_target = torch.zeros((N, env.act_dim), dtype=torch.float32, device=device)
    burst_freq = torch.ones((N, env.act_dim), dtype=torch.float32, device=device)

    ac = StateDepActorCritic(in_dim, env.act_dim, hidden=args.hidden).to(device)
    best_ac_state = copy.deepcopy(ac.state_dict())
    best_calm_mean_j = -1e9
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)

    steps_offset = 0
    history: list[dict[str, float]] = []
    clips: list[dict[str, Any]] = []
    birth_best_j = float(j_cur[:N_birth].max().item())
    frontier_best_j = birth_best_j
    j_scale = 1.0

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac_state"])
        best_ac_state = copy.deepcopy(ck["ac_state"])
        if "sensor_rms" in ck:
            sensor_rms.load_state_dict(ck["sensor_rms"])
        same_goal = (ck.get("goal") == goal.name) and (ck.get("unit") == goal.unit)
        if same_goal:
            steps_offset = int(ck.get("steps", 0))
            history = list(ck.get("history", []))
            birth_best_j = max(birth_best_j, float(ck.get("birth_best_J", 0.0)))
            frontier_best_j = max(frontier_best_j, float(ck.get("frontier_best_J", 0.0)))
            if history:
                best_calm_mean_j = max(float(h.get("calm_mean_J", -1e9)) for h in history)
            j_scale = max(0.15, birth_best_j - j_init_val)
            clips = _load_existing_clips(highlights_path)
            print(
                f"Resumed {args.robot} | {goal.name} from {args.resume} at {steps_offset/1e6:.1f}M steps "
                f"(best={birth_best_j:.3f} {goal.unit}, {len(clips)} existing clips)!",
                flush=True,
            )
        else:
            print(f"Warm-started weights from {args.resume} into new goal {goal.name} ({goal.unit})!", flush=True)

    buf_in = torch.empty((H, N, in_dim), device=device)
    buf_act = torch.empty((H, N, env.act_dim), device=device)
    buf_logp = torch.empty((H, N), device=device)
    buf_rew = torch.empty((H, N), device=device)
    buf_val = torch.empty((H, N), device=device)
    buf_done = torch.empty((H, N), device=device)
    buf_onpol = torch.empty((H, N), dtype=torch.bool, device=device)

    total_updates = max(1, int(args.total_steps // (N * H)))
    polish_start_upd = int(round(total_updates * (1.0 - args.polish_frac)))

    crazy_level = 0
    max_crazy = 6
    ref_best_j = birth_best_j
    ref_calm_j = max(best_calm_mean_j, float(j_cur[:N_calm].mean().item()))
    no_prog_upds = 0
    clip_best_j = birth_best_j
    latest_live_clip: dict[str, Any] | None = None
    phys_rejects_total = 0

    t_start = time.perf_counter()
    stall_thresh = int(round(1.5 / dt_ctrl))

    def _save_live_bundle(cur_steps: int, live_clip: dict[str, Any] | None) -> None:
        out_clips = list(clips)
        if live_clip is not None:
            out_clips.append(live_clip)
        save_playable_highlights(highlights_path, args.robot, out_clips)

    def _save_live_checkpoint(cur_steps: int) -> None:
        tmp = out_dir / "latest.tmp.pt"
        torch.save(
            {
                "algo": "universal_solver",
                "robot": args.robot,
                "goal": goal.name,
                "unit": goal.unit,
                "hist_len": k_hist,
                "frame_skip": args.frame_skip,
                "action_smoothing": alpha,
                "steps": cur_steps,
                "ac_state": ac.state_dict(),
                "best_ac_state": best_ac_state,
                "sensor_rms": sensor_rms.state_dict(),
                "birth_best_J": birth_best_j,
                "frontier_best_J": frontier_best_j,
                "history": history,
            },
            tmp,
        )
        tmp.replace(out_dir / "latest.pt")

    print(
        f"Universal Body/World/Goal-Agnostic Solver ({args.robot} | goal={goal.name} | alpha={alpha}) on {device}\n"
        f"  Obs: ONLY 1 bolted local frame + internal sensors x {k_hist}-frame stack (in_dim={in_dim}) | Strict Physical Guard: ON\n"
        f"  N={N} | H={H} ({H*dt_ctrl:.2f}s) | ep_len={ep_len} ({ep_len*dt_ctrl:.1f}s) | gamma={args.gamma}\n"
        f"  Search: upd 1..{polish_start_upd} | Polish: upd {polish_start_upd+1}..{total_updates} (+{args.total_steps/1e6:.1f}M steps)\n"
        f"  ALMOST-LIVE 3D VIEWER: .venv/bin/python watch.py --playable {highlights_path}",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        in_polish = upd > polish_start_upd
        if in_polish:
            crazy_eff = 0
            prog_p = (upd - polish_start_upd) / max(1, total_updates - polish_start_upd)
            lr_cur = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog_p)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur
            std_mult = torch.ones(N, device=device)
            ent_eff = args.ent_coef * 0.25
            min_std_eff = 0.08
            is_calm_now = torch.ones(N, dtype=torch.bool, device=device)
        else:
            crazy_eff = crazy_level
            lr_cur = float(optimizer.param_groups[0]["lr"])
            std_mult = torch.where(
                is_calm_search, torch.ones(N, device=device), torch.full((N,), 1.0 + 0.35 * crazy_eff, device=device)
            )
            ent_eff = args.ent_coef * (1.0 + 2.0 * crazy_eff)
            min_std_eff = 0.12
            is_calm_now = is_calm_search

        p_burst_base = 0.0 if in_polish else (0.002 + 0.012 * crazy_eff)
        calm_ep_js: list[torch.Tensor] = []
        birth_ep_js: list[torch.Tensor] = []

        with torch.no_grad():
            for t in range(H):
                cur_in = hist_buf.reshape(N, in_dim)
                ac.rms.update(cur_in[::8])
                sensor_rms.update(hist_buf[::8, -1, :])

                act_pol, logp_pol, val = ac.act(cur_in, std_mult=std_mult, min_std=min_std_eff)

                act_exec = act_pol
                logp_exec = logp_pol
                if not in_polish:
                    stalled_boost = torch.where(world_stall >= stall_thresh, 0.02 + 0.015 * crazy_eff, 0.0)
                    start_b = (~is_calm_now) & (burst_rem == 0) & (torch.rand(N, device=device) < (p_burst_base + stalled_boost))
                    if bool(start_b.any()):
                        sb_ids = torch.where(start_b)[0]
                        nb = int(sb_ids.numel())
                        durs = torch.randint(3 * clip_stride, 22 * clip_stride, (nb,), device=device)
                        burst_rem[sb_ids] = durs
                        burst_dur[sb_ids] = durs
                        burst_mode[sb_ids] = torch.randint(0, 3, (nb,), device=device)
                        raw_u = torch.empty((nb, env.act_dim), device=device).uniform_(-1.0, 1.0)
                        raw_u = torch.tanh(raw_u * (1.4 + 0.5 * crazy_eff))
                        burst_target[sb_ids] = raw_u
                        burst_freq[sb_ids] = torch.empty((nb, env.act_dim), device=device).uniform_(0.6, 3.2) * math.pi

                    in_burst = burst_rem > 0
                    if bool(in_burst.any()):
                        b_ids = torch.where(in_burst)[0]
                        phase = 1.0 - (burst_rem[b_ids].float() / burst_dur[b_ids].float().clamp(min=1.0))
                        a_crazy = generate_multiscale_burst(
                            phase, burst_mode[b_ids], burst_target[b_ids], burst_freq[b_ids], crazy_eff
                        )
                        act_exec = act_pol.clone()
                        act_exec[b_ids] = a_crazy
                        lp_b, _, _ = ac.evaluate(cur_in[b_ids], a_crazy, min_std=min_std_eff)
                        logp_exec = logp_pol.clone()
                        logp_exec[b_ids] = lp_b
                        burst_rem[b_ids] -= 1

                b_steps = ep_step[:N_birth]
                rec_now = (b_steps % clip_stride) == 0
                if bool(rec_now.any()):
                    r_wids = birth_arange[rec_now]
                    r_col = (b_steps[rec_now] // clip_stride).clamp(max=tape_len - 1)
                    tape_qpos[r_wids, r_col] = env.qpos[r_wids]
                    tape_j[r_wids, r_col] = j_cur[r_wids]

                obs_next, _pain_ignored, bad_env = env.step(act_exec, apply_sensor_noise=False)

                # --- Physical-Validity Guard (blocks floor-tunneling & fake-energy rocket exploits!) ---
                root_z_now = env.xpos[:, env._root_body_id, 2]
                min_body_z = env.xpos[:, robot_bids, 2].min(dim=-1).values
                dz_speed = (root_z_now - prev_root_z).abs() / dt_ctrl
                if env._has_freejoint:
                    r0 = env._root_dof_adr
                    root_lin_spd = torch.linalg.norm(env.qvel[:, r0 : r0 + 3], dim=-1)
                else:
                    root_lin_spd = torch.zeros_like(dz_speed)
                phys_bad = (
                    bad_env
                    | (min_body_z < 0.0)
                    | (root_lin_spd > 10.0)
                    | (dz_speed > 10.0)
                )
                extra_bad = phys_bad & (~bad_env)
                if bool(extra_bad.any()):
                    phys_rejects_total += int(extra_bad.sum().item())
                bad = phys_bad
                prev_root_z = root_z_now.clone()

                j_next = goal.eval_J(env, bad)

                delta_j = torch.where(bad, torch.zeros_like(j_next), j_next - j_cur)
                if args.risk_beta > 0.0:
                    jn_new = torch.clamp((j_next - j_init_val) / j_scale, 0.0, 2.5)
                    jn_old = torch.clamp((j_cur - j_init_val) / j_scale, 0.0, 2.5)
                    rew = torch.where(
                        bad,
                        torch.zeros_like(j_next),
                        (torch.exp(args.risk_beta * jn_new) - torch.exp(args.risk_beta * jn_old)) / max(1.0, args.risk_beta),
                    )
                else:
                    rew = 10.0 * (delta_j / j_scale)

                improved = (~bad) & (j_next > ep_best_j + 0.003 * j_scale)
                ep_best_j = torch.where(bad, ep_best_j, torch.maximum(ep_best_j, j_next))
                world_stall = torch.where(improved, torch.zeros_like(world_stall), world_stall + 1)

                j_clean_b = torch.where(bad[:N_birth], torch.full_like(j_next[:N_birth], -1e9), j_next[:N_birth])
                j_clean_all = torch.where(bad, torch.full_like(j_next, -1e9), j_next)
                birth_best_j = max(birth_best_j, float(j_clean_b.max().item()))
                frontier_best_j = max(frontier_best_j, float(j_clean_all.max().item()))

                if (not in_polish) and (t % 4 == 0):
                    s_norm = sensor_rms.normalize(hist_buf[:, -1, :])
                    archive.update_batch(s_norm, j_next, env.qpos, env.qvel, env.smoothed_action, ~bad)

                ep_step += 1
                done = (ep_step >= ep_len) | bad

                buf_in[t] = cur_in
                buf_act[t] = act_exec
                buf_logp[t] = logp_exec
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = done.float()
                buf_onpol[t] = is_calm_now

                f_next = make_embodied_frame_gpu(env, obs_next)
                hist_buf[:, :-1, :] = hist_buf[:, 1:, :]
                hist_buf[:, -1, :] = f_next

                if bool(done.any()):
                    done_ids = torch.where(done)[0]
                    done_calm = done_ids[is_calm_now[done_ids]]
                    done_birth = done_ids[done_ids < N_birth]
                    done_front = done_ids[done_ids >= N_birth]

                    if done_calm.numel() > 0:
                        calm_ep_js.append(ep_best_j[done_calm].detach().clone())
                        # Capture latest clean Calm-Core rollout for almost-live 3D viewer!
                        good_c = done_calm[(~bad[done_calm]) & (done_calm < N_birth)]
                        if good_c.numel() > 0:
                            c_js = ep_best_j[good_c]
                            ci = int(torch.argmax(c_js).item())
                            cwid = int(good_c[ci].item())
                            cval = float(c_js[ci].item())
                            p_idx_c = int(torch.argmax(tape_j[cwid]).item())
                            latest_live_clip = {
                                "qpos": tape_qpos[cwid].detach().cpu().numpy().copy(),
                                "peak_idx": p_idx_c,
                                "steps": steps_offset + upd * N * H + 1,
                                "category": "live_latest",
                                "title": f"[LIVE] Calm-Core {goal.name} = {cval:.3f} {goal.unit} ({'Polish' if in_polish else f'L{crazy_eff}'})",
                                "subtitle": f"upd={upd} ({(steps_offset+upd*N*H)/1e6:.1f}M) | auto-reloads live in watch.py!",
                            }

                    if done_birth.numel() > 0:
                        birth_ep_js.append(ep_best_j[done_birth].detach().clone())
                        good_b = done_birth[~bad[done_birth]]
                        if good_b.numel() > 0:
                            g_js = ep_best_j[good_b]
                            bj = int(torch.argmax(g_js).item())
                            pk = float(g_js[bj].item())
                            wid = int(good_b[bj].item())
                            if pk >= clip_best_j + max(0.03, 0.04 * j_scale) or (len(clips) == 0 and upd >= 2):
                                clip_best_j = max(clip_best_j, pk)
                                p_idx = int(torch.argmax(tape_j[wid]).item())
                                clips.append(
                                    {
                                        "qpos": tape_qpos[wid].detach().cpu().numpy().copy(),
                                        "peak_idx": p_idx,
                                        "steps": steps_offset + upd * N * H,
                                        "category": "polish" if in_polish else f"search_L{crazy_eff}",
                                        "title": f"0-TP Record {goal.name} = {pk:.3f} {goal.unit} ({'Polish' if in_polish else f'L{crazy_eff}'})",
                                        "subtitle": f"upd={upd} ({(steps_offset+upd*N*H)/1e6:.1f}M) | t={p_idx*dt_clip:.2f}s | bolted-frame only",
                                    }
                                )
                                if len(clips) > 20:
                                    clips = [clips[0]] + clips[-19:]
                                _save_live_bundle(steps_offset + upd * N * H, latest_live_clip)
                        tape_j[done_birth] = 0.0

                    if in_polish:
                        obs_next = env.reset_worlds(done_ids, q_jitter=0.02)
                    else:
                        if done_birth.numel() > 0:
                            obs_next = env.reset_worlds(done_birth, q_jitter=0.02)
                        if done_front.numel() > 0:
                            lp = archive.sample(int(done_front.numel()), crazy_eff)
                            if lp is not None and upd >= 2:
                                q_lp, v_lp, a_lp = lp
                                obs_next = env.branch_from_snapshots(
                                    done_front, q_lp, v_lp, a_lp, q_jitter=0.04, v_jitter=0.25
                                )
                            else:
                                obs_next = env.reset_worlds(done_front, q_jitter=0.02)

                    goal.reset_worlds(done_ids, env)
                    j_after = goal.eval_J(env, torch.zeros(N, dtype=torch.bool, device=device))
                    j_next[done_ids] = j_after[done_ids]
                    ep_best_j[done_ids] = j_after[done_ids]
                    ep_step[done_ids] = 0
                    world_stall[done_ids] = 0
                    burst_rem[done_ids] = 0
                    prev_root_z[done_ids] = env.xpos[done_ids, env._root_body_id, 2]

                    f_reset = make_embodied_frame_gpu(env, obs_next)[done_ids]
                    hist_buf[done_ids] = f_reset.unsqueeze(1).repeat(1, k_hist, 1)

                j_cur = j_next
                obs = obs_next

            _, _, next_val = ac.forward_stats(hist_buf.reshape(N, in_dim), min_std=min_std_eff)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nv = next_val if t == H - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + buf_val

        # PPO update
        b_in = buf_in.reshape(-1, in_dim)
        b_act = buf_act.reshape(-1, env.act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_onpol = buf_onpol.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        if (not in_polish) and args.pos_adv_boost > 1.0:
            b_adv = torch.where(b_adv > 0, b_adv * args.pos_adv_boost, b_adv)

        B_tot = b_in.shape[0]
        kl_acc, kl_n = 0.0, 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_tot, device=device)
            for start in range(0, B_tot, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                new_logp, ent, new_v = ac.evaluate(b_in[mb], b_act[mb], min_std=min_std_eff)
                log_ratio = torch.clamp(new_logp - b_logp[mb], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    on_m = b_onpol[mb]
                    if bool(on_m.any()):
                        kl_acc += ((ratio[on_m] - 1.0) - log_ratio[on_m]).mean().item()
                        kl_n += 1

                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()
                v_loss = 0.5 * (new_v - b_ret[mb]).pow(2).mean()
                loss = pg_loss + 0.5 * v_loss - ent_eff * ent.mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                optimizer.step()

        if not in_polish:
            mean_kl = kl_acc / max(1, kl_n)
            if mean_kl > 0.025:
                lr_cur = max(5e-5, lr_cur * 0.85)
            elif mean_kl < 0.008:
                lr_cur = min(8e-4, lr_cur * 1.10)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur

        calm_mean_j = float(torch.cat(calm_ep_js).mean().item()) if calm_ep_js else float(ep_best_j[:N_calm].mean().item())
        birth_top1_j = (
            float(torch.quantile(torch.cat(birth_ep_js), 0.99).item())
            if birth_ep_js
            else float(torch.quantile(ep_best_j[:N_birth], 0.99).item())
        )
        j_scale = max(0.15, 0.92 * j_scale + 0.08 * max(0.15, birth_best_j - j_init_val))

        if calm_mean_j > best_calm_mean_j:
            best_calm_mean_j = calm_mean_j
            best_ac_state = copy.deepcopy(ac.state_dict())

        if not in_polish:
            tol = max(0.015, 0.02 * j_scale)
            if (birth_best_j >= ref_best_j + tol) or (calm_mean_j >= ref_calm_j + tol):
                ref_best_j = max(ref_best_j, birth_best_j)
                ref_calm_j = max(ref_calm_j, calm_mean_j)
                no_prog_upds = 0
                if crazy_level > 0:
                    crazy_level = max(0, crazy_level - 2)
            else:
                no_prog_upds += 1
                if no_prog_upds >= args.patience:
                    no_prog_upds = 0
                    if crazy_level < max_crazy:
                        crazy_level += 1
                        if crazy_level >= 3:
                            ac.shrink_and_perturb_head(noise_scale=0.05 + 0.02 * (crazy_level - 3))
        elif upd == polish_start_upd + 1:
            ac.load_state_dict(best_ac_state)
            print(
                f"  >>> [ENTERING POLISH PHASE at upd {upd}] Loaded best Search checkpoint (calm_mean={best_calm_mean_j:.3f} {goal.unit}), 100% Birth-#0, L0!",
                flush=True,
            )

        steps_done = steps_offset + upd * N * H
        elapsed = time.perf_counter() - t_start
        sps = (upd * N * H) / max(elapsed, 1e-3)

        if upd == 1 or upd % 10 == 0 or upd == total_updates:
            with torch.no_grad():
                _, std_sample, _ = ac.forward_stats(hist_buf[:256].reshape(256, in_dim), min_std=min_std_eff)
                mean_std = float(std_sample.mean().item())
            rec = {
                "update": upd,
                "steps": steps_done,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "birth_best_J": round(birth_best_j, 4),
                "birth_top1_J": round(birth_top1_j, 4),
                "calm_mean_J": round(calm_mean_j, 4),
                "frontier_best_J": round(frontier_best_j, 4),
                "crazy_level": crazy_eff,
                "mean_std": round(mean_std, 3),
                "archive_filled": archive.num_filled(),
                "phys_rejects": phys_rejects_total,
                "phase": "polish" if in_polish else "search",
            }
            history.append(rec)
            print(
                f"upd {upd:4d}/{total_updates} ({steps_done/1e6:5.1f}M, {sps/1e3:5.1f}k/s) [{rec['phase'].upper():6s}] | "
                f"{goal.name}: 0-TP best={birth_best_j:.3f} top1%={birth_top1_j:.3f} mean={calm_mean_j:.3f} (front={frontier_best_j:.3f}) {goal.unit} | "
                f"L{crazy_eff} std={mean_std:.2f} arch={archive.num_filled()}/{archive.cap} rej={phys_rejects_total} clips={len(clips)}",
                flush=True,
            )

        # Almost-live hot-reload updates (every --live-interval updates!)
        if upd % args.live_interval == 0:
            _save_live_bundle(steps_done, latest_live_clip)
            _save_live_checkpoint(steps_done)
            save_curves_atomic(args.robot, goal, history, out_dir)

    # Final deterministic CPU verification
    det_final = eval_deterministic_cpu(args.robot, goal, ac, ep_len, args.frame_skip, alpha, k_hist, device)
    ac_best = StateDepActorCritic(in_dim, env.act_dim, hidden=args.hidden).to(device)
    ac_best.load_state_dict(best_ac_state)
    det_best = eval_deterministic_cpu(args.robot, goal, ac_best, ep_len, args.frame_skip, alpha, k_hist, device)
    det = det_final if det_final["peak_J"] >= det_best["peak_J"] else det_best
    save_state = ac.state_dict() if det_final["peak_J"] >= det_best["peak_J"] else best_ac_state

    det_q = det["qpos"][::clip_stride]
    det_pidx = min(len(det_q) - 1, det["peak_idx"] // clip_stride)
    clips.append(
        {
            "qpos": det_q,
            "peak_idx": det_pidx,
            "steps": steps_offset + total_updates * N * H + 1,
            "category": "final_deterministic",
            "title": f"FINAL Deterministic Policy: {goal.name} = {det['peak_J']:.3f} {goal.unit}",
            "subtitle": f"CPU 0-TP Birth#0 | phys_clean={det['phys_clean']} max_qv={det['max_qvel']} | {args.robot}",
        }
    )

    torch.save(
        {
            "algo": "universal_solver",
            "robot": args.robot,
            "goal": goal.name,
            "unit": goal.unit,
            "hist_len": k_hist,
            "frame_skip": args.frame_skip,
            "action_smoothing": alpha,
            "steps": steps_offset + total_updates * N * H,
            "ac_state": save_state,
            "best_ac_state": best_ac_state,
            "sensor_rms": sensor_rms.state_dict(),
            "birth_best_J": birth_best_j,
            "frontier_best_J": frontier_best_j,
            "det_eval": {k: v for k, v in det.items() if k != "qpos"},
            "history": history,
        },
        out_dir / "latest.pt",
    )
    save_playable_highlights(highlights_path, args.robot, clips)
    save_curves_atomic(args.robot, goal, history, out_dir)
    render_filmstrip(args.robot, goal, clips, dt_clip, out_dir)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "robot": args.robot,
                "goal": goal.name,
                "unit": goal.unit,
                "action_smoothing": alpha,
                "steps": steps_offset + total_updates * N * H,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "birth_best_J": round(birth_best_j, 4),
                "frontier_best_J": round(frontier_best_j, 4),
                "best_calm_mean_J": round(best_calm_mean_j, 4),
                "final_calm_mean_J": history[-1]["calm_mean_J"] if history else 0.0,
                "det_peak_J": round(det["peak_J"], 4),
                "det_final_J": round(det["final_J"], 4),
                "det_phys_clean": det["phys_clean"],
                "det_max_qvel": det["max_qvel"],
                "phys_rejects_total": phys_rejects_total,
                "clips_saved": len(clips),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\nDONE! Universal Solver ({args.robot} | goal={goal.name} | alpha={alpha}):\n"
        f"  0-TP Birth#0 Peak   = {birth_best_j:.3f} {goal.unit} (Frontier={frontier_best_j:.3f} {goal.unit})\n"
        f"  Calm-Core Mean      = {best_calm_mean_j:.3f} {goal.unit}\n"
        f"  Deterministic CPU   = {det['peak_J']:.3f} {goal.unit} (phys_clean={det['phys_clean']}, max_qv={det['max_qvel']})\n"
        f"  Physics Guard Rej   = {phys_rejects_total:,}\n"
        f"  Saved {len(clips)} 3D clips -> {highlights_path}\n"
        f"  Saved plots & strip -> {out_dir}/curves.png, {out_dir}/showcase_filmstrip.png",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal Body/World/Goal-Agnostic RL Solver")
    p.add_argument("--robot", choices=["humanoid_neck", "humanoid_open", "humanoid", "snake", "rover"], default="humanoid_neck")
    p.add_argument("--goal", choices=["max_height", "hold_high", "move_fast", "spin_fast"], default="max_height")
    p.add_argument("--hold-seconds", type=float, default=2.0, help="Sustained window W (seconds) for hold_high goal")
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--frame-skip", type=int, default=10, help="10=25Hz (0.04s), 5=50Hz (0.02s)")
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--ep-len", type=int, default=250, help="250 ticks at 25Hz = 10s")
    p.add_argument("--hist-len", type=int, default=4, help="Number of stacked embodied sensor frames")
    p.add_argument("--total-steps", type=int, default=100_000_000)
    p.add_argument("--minibatch-size", type=int, default=65536)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--risk-beta", type=float, default=1.2)
    p.add_argument("--pos-adv-boost", type=float, default=1.25)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--polish-frac", type=float, default=0.20)
    p.add_argument("--live-interval", type=int, default=10, help="Updates between live highlights.npz/curves/checkpoint reloads")
    p.add_argument("--action-smoothing", type=float, default=None, help="None=auto (0.35 snake, 1.0 others)")
    p.add_argument("--no-archive", dest="use_archive", action="store_false")
    p.set_defaults(use_archive=True)
    p.add_argument("--resume", type=str, default=None, help="Resume from latest.pt")
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.save_dir is None:
        args.save_dir = f"checkpoints_univ_{args.robot}_{args.goal}"
    return args


if __name__ == "__main__":
    train(parse_args())
