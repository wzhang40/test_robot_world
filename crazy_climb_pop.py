"""Batched Multi-Policy Risk-Seeking GPU-PPO ("Crazy-Climb Population") — Reach the True Physical Ceiling!

Upgrades over single-policy PPO:
  1. Batched Population of P=8 independent actor-critic policies running in parallel inside ONE
     GPU batch (`torch.bmm`, zero Python loop over policies!). Each policy has its own weights,
     std, Adam optimizer, craziness level (L0..L6), and risk-seeking profile.
  2. Risk-Seeking Convex Telescoping Reward:
       r_t = exp(beta_p * (h_t - 1.0)) - exp(beta_p * (ep_best_h - 1.0))  for h_t > ep_best_h
     across a spectrum beta_p in [2.0 .. 5.5] + asymmetric positive-advantage boosting so upper-tail
     policies gladly abandon safe 1.48m basins to chase 1.70-2.00m+ aerial leaps!
  3. 50 Hz actuator control (frame_skip=5, dt=0.02s, alpha=1.0) for crisp jump/ankle timing.
  4. Shared 12x6 (Height x Speed) MAP-Elites Frontier Grid + Periodic PBT-Lite (clone/mutate top
     performer & respawn fresh explorers on stalled bottom policies).
  5. All reported official records, 3D clips, and deterministic CPU rollouts are 100% 0-teleport
     from flat supine Birth #0.

Usage:
  .venv/bin/python crazy_climb_pop.py --robot humanoid_neck
  .venv/bin/python watch.py --playable checkpoints_crazy_pop/highlights.npz --chronological
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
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
import torch.nn.functional as F
import warp as wp

from blind_env import BlindRobotEnv
from crazy_climb_poc import (
    DiverseFrontierGrid,
    ExactGeomHeightCalculator,
    generate_crazy_burst_actions,
    save_playable_highlights,
)
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv


class BatchedRunningMeanStd(nn.Module):
    """Per-policy running normalization `(P, dim)`."""

    def __init__(self, num_policies: int, dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(num_policies, dim))
        self.register_buffer("var", torch.ones(num_policies, dim))
        self.register_buffer("count", torch.full((num_policies, 1), 1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        # x: (P, B, dim)
        bm = x.mean(dim=1)
        bv = x.var(dim=1, unbiased=False)
        bc = float(x.shape[1])
        delta = bm - self.mean
        tot = self.count + bc
        self.mean.add_(delta * (bc / tot))
        m_a = self.var * self.count
        m_b = bv * bc
        self.var.copy_((m_a + m_b + delta.pow(2) * (self.count * bc / tot)) / tot)
        self.count.copy_(tot)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (P, B, dim)
        return torch.clamp((x - self.mean.unsqueeze(1)) / torch.sqrt(self.var.unsqueeze(1) + 1e-6), -6.0, 6.0)


class BatchedLinear(nn.Module):
    """Vectorized `(P, B, in_f) -> (P, B, out_f)` linear layer across P independent policies in 1 bmm!"""

    def __init__(self, num_policies: int, in_f: int, out_f: int, gain: float = math.sqrt(2.0)) -> None:
        super().__init__()
        self.P = num_policies
        self.in_f = in_f
        self.out_f = out_f
        self.gain = gain
        self.weight = nn.Parameter(torch.empty(num_policies, in_f, out_f))
        self.bias = nn.Parameter(torch.zeros(num_policies, 1, out_f))
        self.reset_all()

    @torch.no_grad()
    def reset_policy(self, p: int) -> None:
        w = torch.empty(self.out_f, self.in_f, device=self.weight.device)
        nn.init.orthogonal_(w, gain=self.gain)
        self.weight[p].copy_(w.t())
        self.bias[p].zero_()

    @torch.no_grad()
    def reset_all(self) -> None:
        for p in range(self.P):
            self.reset_policy(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class BatchedActorCritic(nn.Module):
    """P completely independent Actor-Critic MLPs executed in parallel via batched GEMMs."""

    def __init__(self, num_policies: int, in_dim: int, act_dim: int, hidden: int = 384) -> None:
        super().__init__()
        self.P = num_policies
        self.in_dim = in_dim
        self.act_dim = act_dim
        self.rms = BatchedRunningMeanStd(num_policies, in_dim)

        self.a1 = BatchedLinear(num_policies, in_dim, hidden)
        self.a2 = BatchedLinear(num_policies, hidden, hidden)
        self.a3 = BatchedLinear(num_policies, hidden, act_dim, gain=0.05)

        self.c1 = BatchedLinear(num_policies, in_dim, hidden)
        self.c2 = BatchedLinear(num_policies, hidden, hidden)
        self.c3 = BatchedLinear(num_policies, hidden, 1, gain=1.0)

        self.log_std = nn.Parameter(torch.full((num_policies, 1, act_dim), -0.45))

    def forward_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (P, B, in_dim)
        xn = self.rms.normalize(x)
        ha = F.elu(self.a2(F.elu(self.a1(xn))))
        mean = torch.tanh(self.a3(ha))
        std = torch.clamp(self.log_std.exp(), min=0.14, max=1.25).expand_as(mean)
        hc = F.elu(self.c2(F.elu(self.c1(xn))))
        val = self.c3(hc).squeeze(-1)
        return mean, std, val

    def act(self, x: torch.Tensor, std_mult: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward_stats(x)
        s_eff = std if std_mult is None else torch.clamp(std * std_mult.unsqueeze(-1), min=0.14, max=1.55)
        a = torch.distributions.Normal(mean, s_eff).sample()
        logp = torch.distributions.Normal(mean, std).log_prob(a).sum(dim=-1)
        return a, logp, val

    def evaluate(self, x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward_stats(x)
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(a).sum(dim=-1), dist.entropy().sum(dim=-1), val

    @torch.no_grad()
    def shrink_and_perturb_policy(self, p: int, noise_scale: float = 0.08) -> None:
        fresh = torch.empty(self.act_dim, self.a3.in_f, device=self.a3.weight.device)
        nn.init.orthogonal_(fresh, gain=0.05)
        self.a3.weight[p].mul_(1.0 - noise_scale).add_(fresh.t() * noise_scale)
        self.a3.bias[p].mul_(1.0 - noise_scale)
        self.log_std.data[p].clamp_(min=math.log(0.42))

    @torch.no_grad()
    def clone_and_mutate_policy(self, dst: int, src: int, mutate_scale: float = 0.06) -> None:
        self.rms.mean[dst].copy_(self.rms.mean[src])
        self.rms.var[dst].copy_(self.rms.var[src])
        self.rms.count[dst].copy_(self.rms.count[src])
        for layer in (self.a1, self.a2, self.a3, self.c1, self.c2, self.c3):
            layer.weight[dst].copy_(layer.weight[src])
            layer.bias[dst].copy_(layer.bias[src])
        self.log_std.data[dst].copy_(self.log_std.data[src])
        self.shrink_and_perturb_policy(dst, noise_scale=mutate_scale)

    @torch.no_grad()
    def respawn_policy(self, p: int) -> None:
        for layer in (self.a1, self.a2, self.a3, self.c1, self.c2, self.c3):
            layer.reset_policy(p)
        self.log_std.data[p].fill_(-0.35)


def build_rich_state_gpu(
    env: UniversalMjWarpEnv,
    obs: torch.Tensor,
    robot_bids: torch.Tensor,
    prev_link_z: torch.Tensor,
    h_cur: torch.Tensor,
    h_prev: torch.Tensor,
    ep_best_h: torch.Tensor,
    world_stall: torch.Tensor,
    dt_ctrl: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    root_quat = env.xquat[:, env._root_body_id]
    grav_local = _quat_rotate_inv(root_quat, env._grav_world.expand(env.num_envs, 3))
    if env._has_freejoint:
        r0 = env._root_dof_adr
        root_linvel_w = env.qvel[:, r0 : r0 + 3]
        root_angvel_w = env.qvel[:, r0 + 3 : r0 + 6]
        root_linvel_local = torch.clamp(_quat_rotate_inv(root_quat, root_linvel_w) / 4.0, -4.0, 4.0)
        root_angvel_local = torch.clamp(root_angvel_w / 6.0, -4.0, 4.0)
        horiz_speed = torch.linalg.norm(root_linvel_w[:, :2], dim=-1)
    else:
        root_linvel_local = torch.zeros((env.num_envs, 3), device=env.device)
        root_angvel_local = torch.zeros((env.num_envs, 3), device=env.device)
        horiz_speed = torch.zeros(env.num_envs, device=env.device)

    link_z = torch.nan_to_num(env.xpos[:, robot_bids, 2], nan=0.0, posinf=0.0, neginf=0.0)
    link_vz = torch.clamp((link_z - prev_link_z) / dt_ctrl / 4.0, -4.0, 4.0)
    dh = torch.clamp((h_cur - h_prev) / dt_ctrl / 4.0, -4.0, 4.0)
    gap = torch.clamp(ep_best_h - h_cur, 0.0, 3.0)
    wc = torch.clamp(world_stall.float() / (1.5 / dt_ctrl), 0.0, 1.0)

    state = torch.cat(
        [
            obs,
            grav_local,
            root_linvel_local,
            root_angvel_local,
            link_z,
            link_vz,
            h_cur.unsqueeze(-1),
            dh.unsqueeze(-1),
            gap.unsqueeze(-1),
            wc.unsqueeze(-1),
        ],
        dim=-1,
    )
    return torch.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0), link_z, horiz_speed


def eval_population_deterministic(
    robot: str,
    metric: str,
    ac: BatchedActorCritic,
    ep_len: int,
    frame_skip: int,
    action_smoothing: float,
    geom_calc: ExactGeomHeightCalculator,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Deterministic 0-teleport CPU rollout from flat Birth #0 for every policy in the population."""
    results: list[dict[str, Any]] = []
    dt_ctrl = 0.004 * frame_skip
    env = BlindRobotEnv(
        robot=robot,
        max_steps=0,
        frame_skip=frame_skip,
        action_smoothing=action_smoothing,
        sensor_noise=0.0,
        randomize_reset=False,
    )
    ext_set = {env.model.body(bn).id for bn in env._external_body_names}
    r_bids = [b for b in range(1, env.model.nbody) if b not in ext_set]
    masses = np.array([float(env.model.body_mass[b]) for b in r_bids], dtype=np.float32)
    masses /= max(1e-6, float(masses.sum()))
    root_bid = int(env.model.body(env._root_name).id)
    has_fj = env._root_freejoint_name is not None
    r0 = int(env.model.joint(env._root_freejoint_name).dofadr[0]) if has_fj else 0

    def _qrot_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        w, xyz = q[0], q[1:4]
        t = 2.0 * np.cross(-xyz, v)
        return v + w * t + np.cross(-xyz, t)

    def _heights() -> tuple[float, float, float, np.ndarray]:
        lz = np.array([float(env.data.xpos[b, 2]) for b in r_bids], dtype=np.float32)
        return geom_calc.highest_z_cpu(env.data), float(env.data.body(env._top_body_name).xpos[2]), float(np.sum(lz * masses)), lz

    def _sel(hi: float, tp: float, c: float) -> float:
        return hi if metric == "highest" else (tp if metric == "top" else c)

    ac.eval()
    for p in range(ac.P):
        obs, _ = env.reset()
        hi0, top0, com0, prev_lz = _heights()
        h_cur = _sel(hi0, top0, com0)
        h_prev = h_cur
        ep_best = h_cur
        stall = 0
        q_list, h_list = [], []
        best_hi, best_top, best_com, max_spd = hi0, top0, com0, 0.0

        with torch.no_grad():
            for _ in range(ep_len):
                q_list.append(env.data.qpos.copy())
                h_list.append(h_cur)
                rq = env.data.xquat[root_bid].astype(np.float32)
                grav_local = _qrot_inv(rq, np.array([0.0, 0.0, -1.0], dtype=np.float32))
                if has_fj:
                    lv_w = env.data.qvel[r0 : r0 + 3].astype(np.float32)
                    av_w = env.data.qvel[r0 + 3 : r0 + 6].astype(np.float32)
                    lv_l = np.clip(_qrot_inv(rq, lv_w) / 4.0, -4.0, 4.0)
                    av_l = np.clip(av_w / 6.0, -4.0, 4.0)
                    max_spd = max(max_spd, float(np.linalg.norm(lv_w[:2])))
                else:
                    lv_l = np.zeros(3, dtype=np.float32)
                    av_l = np.zeros(3, dtype=np.float32)

                _, _, _, lz_now = _heights()
                lvz = np.clip((lz_now - prev_lz) / dt_ctrl / 4.0, -4.0, 4.0)
                dh = np.clip((h_cur - h_prev) / dt_ctrl / 4.0, -4.0, 4.0)
                gap = np.clip(ep_best - h_cur, 0.0, 3.0)
                wc = min(1.0, stall / (1.5 / dt_ctrl))

                inp = np.concatenate(
                    [obs, grav_local, lv_l, av_l, lz_now, lvz, np.array([h_cur, dh, gap, wc], dtype=np.float32)]
                ).astype(np.float32)
                # Evaluate policy p directly
                x = torch.as_tensor(inp, dtype=torch.float32, device=device)
                xn = torch.clamp((x - ac.rms.mean[p]) / torch.sqrt(ac.rms.var[p] + 1e-6), -6.0, 6.0)
                h1 = F.elu(xn @ ac.a1.weight[p] + ac.a1.bias[p, 0])
                h2 = F.elu(h1 @ ac.a2.weight[p] + ac.a2.bias[p, 0])
                act = torch.tanh(h2 @ ac.a3.weight[p] + ac.a3.bias[p, 0]).cpu().numpy()

                obs, _, _, _, _ = env.step(act)
                prev_lz = lz_now
                hi_n, tp_n, c_n, _ = _heights()
                h_next = _sel(hi_n, tp_n, c_n)
                best_hi, best_top, best_com = max(best_hi, hi_n), max(best_top, tp_n), max(best_com, c_n)
                if h_next > ep_best + 0.002:
                    ep_best = h_next
                    stall = 0
                else:
                    stall += 1
                h_prev = h_cur
                h_cur = h_next

        h_arr = np.array(h_list, dtype=np.float32)
        results.append(
            {
                "policy": p,
                "qpos": np.stack(q_list, axis=0),
                "peak_idx": int(np.argmax(h_arr)),
                "peak_h": float(ep_best),
                "best_highest": best_hi,
                "best_top": best_top,
                "best_com": best_com,
                "max_spd": max_spd,
            }
        )
    ac.train()
    return results


def render_pop_showcase(
    robot: str,
    clips: list[dict[str, Any]],
    history: list[dict[str, Any]],
    metric: str,
    dt_clip: float,
    geom_calc: ExactGeomHeightCalculator,
    out_dir: Path,
) -> None:
    if history:
        st_m = [h["steps"] / 1e6 for h in history]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        for ax in axes:
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#cbd5e1")
            ax.grid(alpha=0.22, color="#94a3b8")
            for sp in ax.spines.values():
                sp.set_color("#475569")

        axes[0].plot(st_m, [h["birth_best_h"] for h in history], color="#38bdf8", lw=2.3, label=f"0-TP Peak {metric}_z")
        axes[0].plot(st_m, [h["best_pol_top1"] for h in history], color="#facc15", lw=1.9, label="Best Policy Top-1% Peak")
        axes[0].plot(st_m, [h["best_pol_mean"] for h in history], color="#4ade80", lw=1.9, label="Best Policy Calm Mean")
        axes[0].plot(st_m, [h["frontier_best_h"] for h in history], color="#f472b6", lw=1.5, ls="--", label="Frontier-Launch Peak")
        axes[0].set_title(f"Population Risk-Seeking Progress ({robot})", color="#f8fafc", fontsize=11)
        axes[0].set_xlabel("Env Steps (M)", color="#cbd5e1")
        axes[0].set_ylabel("Height (m)", color="#cbd5e1")
        axes[0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.0)

        # Plot every policy's top-1% trajectory to show multi-modal specialization!
        P = len(history[-1]["pol_top1"])
        cmap = plt.get_cmap("turbo")
        for p in range(P):
            axes[1].plot(
                st_m,
                [h["pol_top1"][p] for h in history],
                color=cmap(p / max(1, P - 1)),
                lw=1.5,
                alpha=0.9,
                label=f"P{p} (β={history[-1]['betas'][p]:.1f})",
            )
        axes[1].set_title("Per-Policy Top-1% Peak (Risk Spectrum)", color="#f8fafc", fontsize=11)
        axes[1].set_xlabel("Env Steps (M)", color="#cbd5e1")
        axes[1].set_ylabel("Height (m)", color="#cbd5e1")
        axes[1].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.2, ncol=2)

        axes[2].plot(st_m, [h["birth_best_highest"] for h in history], color="#a78bfa", lw=2.2, label="0-TP Highest Point")
        axes[2].plot(st_m, [h["birth_best_top"] for h in history], color="#38bdf8", lw=2.0, label="0-TP Head/Top")
        axes[2].plot(st_m, [h["birth_best_com"] for h in history], color="#f472b6", lw=2.0, label="0-TP CoM")
        axes[2].set_title("0-Teleport All-Time Peaks (From Flat Floor)", color="#f8fafc", fontsize=11)
        axes[2].set_xlabel("Env Steps (M)", color="#cbd5e1")
        axes[2].set_ylabel("Height (m)", color="#cbd5e1")
        axes[2].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

        fig.tight_layout()
        fig.savefig(out_dir / "curves.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    if not clips:
        return
    picked = clips if len(clips) <= 4 else [clips[0], clips[len(clips) // 2], clips[-2], clips[-1]]

    env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, height=220, width=280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.1 if robot != "snake" else 2.0
    cam.elevation = -14.0
    cam.azimuth = 125.0

    rows = []
    n_cols = 7
    for c in picked:
        q_seq = c["qpos"]
        T = len(q_seq)
        peak_i = int(c.get("peak_idx", T - 1))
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
            hz = geom_calc.highest_z_cpu(d)
            cam.lookat[0] = float(d.body(env._root_name).xpos[0])
            cam.lookat[1] = float(d.body(env._root_name).xpos[1])
            cam.lookat[2] = max(0.50, hz * 0.45)
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, 280, 22], fill=(15, 23, 42))
            is_pk = col_i == (n_cols - 2)
            tag = "PEAK!" if is_pk else f"t={int(fi)*dt_clip:.2f}s"
            dr.text((6, 4), f"{tag} | high={hz:.2f}m", fill=(250, 204, 21) if is_pk else (226, 232, 240))
            tiles.append(np.asarray(img))

        row = np.concatenate(tiles, axis=1)
        banner = Image.new("RGB", (row.shape[1], 28), (15, 23, 42))
        ImageDraw.Draw(banner).text((10, 6), f"{c['title']}  —  {c['subtitle']}", fill=(56, 189, 248))
        rows.append(np.concatenate([np.asarray(banner), row], axis=0))

    renderer.close()
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "showcase_filmstrip.png")


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    P = args.num_policies
    assert args.num_envs % P == 0, f"--num-envs ({args.num_envs}) must be divisible by --num-policies ({P})"
    N_p = args.num_envs // P
    N = args.num_envs
    H = args.rollout_steps
    ep_len = args.ep_len
    dt_ctrl = 0.004 * args.frame_skip
    # Subsample clip frames so watch.py (0.04s/frame) plays back at 1.0x real time!
    clip_stride = max(1, int(round(0.04 / dt_ctrl)))
    dt_clip = dt_ctrl * clip_stride

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=N,
        frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.0,
        device=str(device),
    )

    ext_set = set(env._ext_body_ids)
    r_bids_list = [b for b in range(1, env.model.nbody) if b not in ext_set]
    robot_bids = torch.tensor(r_bids_list, dtype=torch.long, device=device)
    masses_np = np.array([float(env.model.body_mass[b]) for b in r_bids_list], dtype=np.float32)
    masses_np /= max(1e-6, float(masses_np.sum()))
    body_mass_norm = torch.as_tensor(masses_np, dtype=torch.float32, device=device)

    geom_xpos = wp.to_torch(env.mjw_data.geom_xpos)
    geom_xquat = wp.to_torch(env.mjw_data.geom_xquat)
    geom_calc = ExactGeomHeightCalculator(env.model, r_bids_list, device)

    def _get_all_heights() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hi = geom_calc.highest_z_gpu(geom_xpos, geom_xquat)
        top = torch.nan_to_num(env.xpos[:, env._top_body_id, 2], nan=0.0, posinf=0.0, neginf=0.0)
        lz = torch.nan_to_num(env.xpos[:, robot_bids, 2], nan=0.0, posinf=0.0, neginf=0.0)
        com = (lz * body_mass_norm.unsqueeze(0)).sum(dim=-1)
        return hi, top, com

    def _sel(hi: torch.Tensor, top: torch.Tensor, com: torch.Tensor) -> torch.Tensor:
        return hi if args.metric == "highest" else (top if args.metric == "top" else com)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    highlights_path = out_dir / "highlights.npz"

    # Within each policy's N_p worlds:
    #   [0 .. N_calm_p)       : Calm Birth-#0 exploitation core (25%)
    #   [N_calm_p .. N_birth_p): Crazy Birth-#0 explorers (25%)
    #   [N_birth_p .. N_p)    : Diverse MAP-Elites Frontier-Launch explorers (50%)
    N_calm_p = N_p // 4
    N_birth_p = N_p // 2 if args.frontier_launch else N_p
    local_idx = torch.arange(N, device=device) % N_p
    pol_id = torch.arange(N, device=device) // N_p
    is_calm = local_idx < N_calm_p
    is_birth = local_idx < N_birth_p
    is_crazy = ~is_calm
    birth_wids = torch.where(is_birth)[0]
    N_birth_tot = int(birth_wids.numel())
    wid_to_bslot = torch.full((N,), -1, dtype=torch.long, device=device)
    wid_to_bslot[birth_wids] = torch.arange(N_birth_tot, device=device)
    bslot_arange = torch.arange(N_birth_tot, device=device)

    # Risk-seeking spectrum across the P policies!
    betas_list = np.linspace(2.0, 5.5, P).tolist() if P > 1 else [4.0]
    risk_boosts_list = np.linspace(1.0, 1.8, P).tolist() if P > 1 else [1.4]
    beta_world = torch.tensor([betas_list[i] for i in range(P)], dtype=torch.float32, device=device).repeat_interleave(N_p)
    risk_boost_p = torch.tensor(risk_boosts_list, dtype=torch.float32, device=device).view(P, 1)

    obs = env.reset_all(q_jitter=0.02)
    hi_z, top_z, com_z = _get_all_heights()
    h_cur = _sel(hi_z, top_z, com_z)
    h_prev = h_cur.clone()
    ep_best_h = h_cur.clone()
    ep_step = torch.zeros(N, dtype=torch.long, device=device)
    if N_birth_p < N_p:
        ep_step[~is_birth] = torch.randint(0, ep_len, (int((~is_birth).sum().item()),), device=device)
    world_stall = torch.zeros(N, dtype=torch.long, device=device)
    prev_link_z = torch.nan_to_num(env.xpos[:, robot_bids, 2], nan=0.0, posinf=0.0, neginf=0.0)

    cur_in, prev_link_z, cur_spd = build_rich_state_gpu(
        env, obs, robot_bids, prev_link_z, h_cur, h_prev, ep_best_h, world_stall, dt_ctrl
    )
    in_dim = int(cur_in.shape[-1])

    # Compact 25Hz qpos tape across ALL Birth-#0 worlds (100% zero missed breakthroughs!)
    tape_len = (ep_len + clip_stride - 1) // clip_stride
    tape_qpos = torch.zeros((N_birth_tot, tape_len, env.nq), dtype=torch.float32, device=device)
    tape_h = torch.zeros((N_birth_tot, tape_len), dtype=torch.float32, device=device)
    tape_hi = torch.zeros((N_birth_tot, tape_len), dtype=torch.float32, device=device)
    tape_top = torch.zeros((N_birth_tot, tape_len), dtype=torch.float32, device=device)
    tape_com = torch.zeros((N_birth_tot, tape_len), dtype=torch.float32, device=device)

    burst_rem = torch.zeros(N, dtype=torch.long, device=device)
    burst_dur = torch.ones(N, dtype=torch.long, device=device)
    burst_mode = torch.zeros(N, dtype=torch.long, device=device)
    burst_target = torch.zeros((N, env.act_dim), dtype=torch.float32, device=device)
    burst_freq = torch.ones((N, env.act_dim), dtype=torch.float32, device=device)

    ac = BatchedActorCritic(P, in_dim, env.act_dim, hidden=args.hidden).to(device)
    best_ac_state = copy.deepcopy(ac.state_dict())
    best_pop_top1 = -1.0

    # Single vectorized Adam optimizer over all P batched parameter tensors (each policy updates independently!)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)
    grid = DiverseFrontierGrid(env.nq, env.nv, env.act_dim, device=device, n_h=14, n_v=6, h_max=2.1, v_max=4.0)

    steps_offset = 0
    history: list[dict[str, Any]] = []
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck.get("final_ac_state", ck["ac_state"]))
        best_ac_state = copy.deepcopy(ck["ac_state"])
        steps_offset = int(ck.get("steps", 0))
        history = list(ck.get("history", []))
        print(f"Resumed population from {args.resume} at {steps_offset/1e6:.1f}M steps!", flush=True)

    buf_in = torch.empty((H, P, N_p, in_dim), device=device)
    buf_act = torch.empty((H, P, N_p, env.act_dim), device=device)
    buf_logp = torch.empty((H, P, N_p), device=device)
    buf_rew = torch.empty((H, P, N_p), device=device)
    buf_val = torch.empty((H, P, N_p), device=device)
    buf_done = torch.empty((H, P, N_p), device=device)

    # Per-policy craziness levels (L0..L6)
    max_crazy = 6
    pol_crazy = [0] * P
    pol_ref_top1 = [0.0] * P
    pol_ref_best = [0.0] * P
    pol_no_prog = [0] * P

    birth_best_h = float(h_cur[birth_wids].max().item())
    birth_best_hi = float(hi_z[birth_wids].max().item())
    birth_best_top = float(top_z[birth_wids].max().item())
    birth_best_com = float(com_z[birth_wids].max().item())
    frontier_best_h = birth_best_h
    clip_best_h = birth_best_h
    clips: list[dict[str, Any]] = []
    if args.resume and Path(args.resume).exists():
        birth_best_h = max(birth_best_h, float(ck.get("birth_best_h", 0.0)))
        frontier_best_h = max(frontier_best_h, float(ck.get("frontier_best_h", 0.0)))
        if history:
            birth_best_hi = max(birth_best_hi, float(history[-1].get("birth_best_highest", 0.0)))
            birth_best_top = max(birth_best_top, float(history[-1].get("birth_best_top", 0.0)))
            birth_best_com = max(birth_best_com, float(history[-1].get("birth_best_com", 0.0)))
            pol_ref_top1 = list(history[-1].get("pol_top1", [0.0] * P))
            best_pop_top1 = max(pol_ref_top1)
        clip_best_h = max(0.0, birth_best_h - 0.04)

    total_updates = max(1, int(args.total_steps // (N * H)))
    t_start = time.perf_counter()
    mb_per_p = max(256, args.minibatch_size // P)

    print(
        f"Crazy-Climb POPULATION ({args.robot}, metric={args.metric}, P={P} policies x {N_p} worlds = {N})\n"
        f"  50Hz control: frame_skip={args.frame_skip} (dt={dt_ctrl:.3f}s), alpha={args.action_smoothing} | H={H} ({H*dt_ctrl:.2f}s) | ep_len={ep_len} ({ep_len*dt_ctrl:.1f}s)\n"
        f"  Risk-seeking β spectrum: {[round(b, 1) for b in betas_list]} | Pos-adv boost: {[round(r, 2) for r in risk_boosts_list]}\n"
        f"  {args.total_steps/1e6:.1f}M steps ({total_updates} updates) | ZERO pain/fatigue/hold/SIL | 100% 0-TP official clips",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        crazy_p_t = torch.tensor(pol_crazy, dtype=torch.float32, device=device)
        crazy_w = crazy_p_t.repeat_interleave(N_p)
        std_mult_w = torch.where(is_calm, torch.ones(N, device=device), 1.0 + 0.35 * crazy_w)
        std_mult_p = std_mult_w.view(P, N_p)
        ent_p = (args.ent_coef * (1.0 + 2.0 * crazy_p_t)).view(P, 1)
        p_burst_w = 0.002 + 0.011 * crazy_w

        pol_calm_peaks: list[list[torch.Tensor]] = [[] for _ in range(P)]
        pol_birth_peaks: list[list[torch.Tensor]] = [[] for _ in range(P)]
        stall_thresh = int(round(1.4 / dt_ctrl))

        with torch.no_grad():
            for t in range(H):
                cur_in_p = cur_in.view(P, N_p, in_dim)
                ac.rms.update(cur_in_p[:, ::4, :])
                act_p, logp_p, val_p = ac.act(cur_in_p, std_mult=std_mult_p)

                act_pol = act_p.reshape(N, env.act_dim)
                logp_pol = logp_p.reshape(N)

                stalled_boost = torch.where(world_stall >= stall_thresh, 0.018 + 0.012 * crazy_w, 0.0)
                start_burst = is_crazy & (burst_rem == 0) & (torch.rand(N, device=device) < (p_burst_w + stalled_boost))
                if bool(start_burst.any()):
                    sb_ids = torch.where(start_burst)[0]
                    nb = int(sb_ids.numel())
                    dur_scale = clip_stride
                    durs = torch.randint(4 * dur_scale, 18 * dur_scale, (nb,), device=device)
                    burst_rem[sb_ids] = durs
                    burst_dur[sb_ids] = durs
                    burst_mode[sb_ids] = torch.randint(0, 3, (nb,), device=device)
                    raw_u = torch.empty((nb, env.act_dim), device=device).uniform_(-1.0, 1.0)
                    raw_u = torch.tanh(raw_u * (1.5 + 0.5 * crazy_w[sb_ids].unsqueeze(-1)))
                    burst_target[sb_ids] = raw_u
                    burst_freq[sb_ids] = torch.empty((nb, env.act_dim), device=device).uniform_(0.6, 3.2) * math.pi

                in_burst = burst_rem > 0
                act_exec = act_pol
                logp_exec = logp_pol
                if bool(in_burst.any()):
                    b_ids = torch.where(in_burst)[0]
                    phase = 1.0 - (burst_rem[b_ids].float() / burst_dur[b_ids].float().clamp(min=1.0))
                    # Use mean crazy level of burst worlds for amplitude (all high)
                    a_crazy = generate_crazy_burst_actions(
                        phase, burst_mode[b_ids], burst_target[b_ids], burst_freq[b_ids], max(pol_crazy)
                    )
                    act_exec = act_pol.clone()
                    act_exec[b_ids] = a_crazy
                    # Evaluate logp under each world's own policy
                    lp_all, _, _ = ac.evaluate(cur_in_p, act_exec.view(P, N_p, env.act_dim))
                    logp_exec = lp_all.reshape(N)
                    burst_rem[b_ids] -= 1

                # Tape all Birth-#0 worlds at 25 Hz
                b_steps = ep_step[birth_wids]
                record_now = (b_steps % clip_stride) == 0
                if bool(record_now.any()):
                    r_slots = bslot_arange[record_now]
                    r_wids = birth_wids[record_now]
                    r_col = (b_steps[record_now] // clip_stride).clamp(max=tape_len - 1)
                    tape_qpos[r_slots, r_col] = env.qpos[r_wids]
                    tape_h[r_slots, r_col] = h_cur[r_wids]
                    tape_hi[r_slots, r_col] = hi_z[r_wids]
                    tape_top[r_slots, r_col] = top_z[r_wids]
                    tape_com[r_slots, r_col] = com_z[r_wids]

                obs_next, _pain_ignored, bad = env.step(act_exec, apply_sensor_noise=False)
                hi_n, top_n, com_n = _get_all_heights()
                h_next = _sel(hi_n, top_n, com_n)

                h_clean = torch.where(bad, torch.zeros_like(h_next), h_next)
                hi_clean = torch.where(bad, torch.zeros_like(hi_n), hi_n)
                top_clean = torch.where(bad, torch.zeros_like(top_n), top_n)
                com_clean = torch.where(bad, torch.zeros_like(com_n), com_n)

                # RISK-SEEKING CONVEX TELESCOPING PEAK REWARD!
                # Sum over episode = exp(beta_p * (max_t h_t - 1.0)) - exp(beta_p * (h_0 - 1.0))
                improved = h_clean > (ep_best_h + 0.002)
                new_best = torch.maximum(ep_best_h, h_clean)
                val_new = torch.exp(torch.clamp(beta_world * (new_best - 1.0), -6.0, 7.0))
                val_old = torch.exp(torch.clamp(beta_world * (ep_best_h - 1.0), -6.0, 7.0))
                rew = torch.where(bad, torch.zeros_like(h_clean), 8.0 * (val_new - val_old))

                ep_best_h = new_best
                world_stall = torch.where(improved, torch.zeros_like(world_stall), world_stall + 1)

                birth_best_h = max(birth_best_h, float(h_clean[birth_wids].max().item()))
                birth_best_hi = max(birth_best_hi, float(hi_clean[birth_wids].max().item()))
                birth_best_top = max(birth_best_top, float(top_clean[birth_wids].max().item()))
                birth_best_com = max(birth_best_com, float(com_clean[birth_wids].max().item()))
                frontier_best_h = max(frontier_best_h, float(h_clean.max().item()))

                if t % 6 == 0:
                    valid_lp = (~bad) & (h_clean > 0.25)
                    grid.update_batch(h_clean, cur_spd, ep_best_h, env.qpos, env.qvel, env.smoothed_action, valid_lp)

                ep_step += 1
                done = (ep_step >= ep_len) | bad

                buf_in[t] = cur_in_p
                buf_act[t] = act_exec.view(P, N_p, env.act_dim)
                buf_logp[t] = logp_exec.view(P, N_p)
                buf_rew[t] = rew.view(P, N_p)
                buf_val[t] = val_p
                buf_done[t] = done.float().view(P, N_p)

                if bool(done.any()):
                    done_ids = torch.where(done)[0]
                    done_birth = done_ids[is_birth[done_ids]]
                    done_front = done_ids[~is_birth[done_ids]]

                    # Log per-policy Birth-#0 peaks
                    for p in range(P):
                        dm_c = done_ids[(pol_id[done_ids] == p) & is_calm[done_ids]]
                        dm_b = done_ids[(pol_id[done_ids] == p) & is_birth[done_ids]]
                        if dm_c.numel() > 0:
                            pol_calm_peaks[p].append(ep_best_h[dm_c].detach().clone())
                        if dm_b.numel() > 0:
                            pol_birth_peaks[p].append(ep_best_h[dm_b].detach().clone())

                    if done_birth.numel() > 0:
                        good_b = done_birth[~bad[done_birth]]
                        if good_b.numel() > 0:
                            g_peaks = ep_best_h[good_b]
                            best_j = int(torch.argmax(g_peaks).item())
                            pk = float(g_peaks[best_j].item())
                            wid = int(good_b[best_j].item())
                            if pk >= clip_best_h + 0.04 or (len(clips) == 0 and upd >= 2):
                                clip_best_h = max(clip_best_h, pk)
                                slot = int(wid_to_bslot[wid].item())
                                p_idx = int(torch.argmax(tape_h[slot]).item())
                                p_owner = int(pol_id[wid].item())
                                pk_hi = float(tape_hi[slot].max().item())
                                pk_top = float(tape_top[slot].max().item())
                                pk_com = float(tape_com[slot].max().item())
                                clips.append(
                                    {
                                        "qpos": tape_qpos[slot].detach().cpu().numpy().copy(),
                                        "peak_idx": p_idx,
                                        "steps": steps_offset + upd * N * H,
                                        "category": f"P{p_owner}_L{pol_crazy[p_owner]}",
                                        "title": f"0-TP Record {args.metric}_z = {pk:.3f}m (P{p_owner} β={betas_list[p_owner]:.1f} L{pol_crazy[p_owner]})",
                                        "subtitle": f"upd={upd} ({(steps_offset+upd*N*H)/1e6:.1f}M) | high={pk_hi:.2f} head={pk_top:.2f} com={pk_com:.2f} | t={p_idx*dt_clip:.2f}s",
                                    }
                                )
                                if len(clips) > 24:
                                    clips = [clips[0]] + clips[-23:]
                                save_playable_highlights(highlights_path, args.robot, clips)
                        tape_h[wid_to_bslot[done_birth]] = 0.0
                        obs_next = env.reset_worlds(done_birth, q_jitter=0.02)

                    if done_front.numel() > 0:
                        lp = grid.sample(int(done_front.numel()), max(pol_crazy))
                        if lp is not None and upd >= 2:
                            q_lp, v_lp, a_lp = lp
                            obs_next = env.branch_from_snapshots(
                                done_front, q_lp, v_lp, a_lp, q_jitter=0.05, v_jitter=0.35
                            )
                        else:
                            obs_next = env.reset_worlds(done_front, q_jitter=0.02)

                    hi_r, top_r, com_r = _get_all_heights()
                    h_r = _sel(hi_r, top_r, com_r)
                    hi_n[done_ids], top_n[done_ids], com_n[done_ids] = hi_r[done_ids], top_r[done_ids], com_r[done_ids]
                    h_next[done_ids] = h_r[done_ids]
                    ep_best_h[done_ids] = h_r[done_ids]
                    ep_step[done_ids] = 0
                    world_stall[done_ids] = 0
                    burst_rem[done_ids] = 0
                    prev_link_z[done_ids] = torch.nan_to_num(env.xpos[done_ids][:, robot_bids, 2], nan=0.0)

                h_prev = h_cur
                h_cur = h_next
                hi_z, top_z, com_z = hi_n, top_n, com_n
                obs = obs_next
                cur_in, prev_link_z, cur_spd = build_rich_state_gpu(
                    env, obs, robot_bids, prev_link_z, h_cur, h_prev, ep_best_h, world_stall, dt_ctrl
                )

            _, _, next_val = ac.forward_stats(cur_in.view(P, N_p, in_dim))
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros((P, N_p), device=device)
            for t in reversed(range(H)):
                nv = next_val if t == H - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + buf_val

        # Batched Risk-Seeking PPO update across ALL P policies in parallel!
        # Reshape (H, P, N_p, ...) -> (P, H*N_p, ...)
        B_p = H * N_p
        b_in = buf_in.permute(1, 0, 2, 3).reshape(P, B_p, in_dim)
        b_act = buf_act.permute(1, 0, 2, 3).reshape(P, B_p, env.act_dim)
        b_logp = buf_logp.permute(1, 0, 2).reshape(P, B_p)
        b_adv = adv.permute(1, 0, 2).reshape(P, B_p)
        b_ret = returns.permute(1, 0, 2).reshape(P, B_p)
        # Per-policy advantage normalization + asymmetric risk-seeking boost!
        b_adv = (b_adv - b_adv.mean(dim=1, keepdim=True)) / (b_adv.std(dim=1, keepdim=True) + 1e-8)
        b_adv_rs = torch.where(b_adv > 0, b_adv * risk_boost_p, b_adv)

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_p, device=device)
            for start in range(0, B_p, mb_per_p):
                mb = perm[start : start + mb_per_p]
                new_logp, ent, new_v = ac.evaluate(b_in[:, mb, :], b_act[:, mb, :])
                log_ratio = torch.clamp(new_logp - b_logp[:, mb], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                a_mb = b_adv_rs[:, mb]
                pg1 = -a_mb * ratio
                pg2 = -a_mb * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                # Sum per-policy losses so each policy gets identical gradient magnitude independent of P!
                pg_loss = torch.maximum(pg1, pg2).mean(dim=1)
                v_loss = 0.5 * (new_v - b_ret[:, mb]).pow(2).mean(dim=1)
                ent_loss = (ent_p.squeeze(-1) * ent.mean(dim=1))
                loss = (pg_loss + 0.5 * v_loss - ent_loss).sum()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.5 * math.sqrt(P))
                optimizer.step()

        # Per-policy metrics & escalating craziness + PBT-Lite evolutionary refresh!
        pol_mean_list: list[float] = []
        pol_top1_list: list[float] = []
        pol_max_list: list[float] = []
        for p in range(P):
            p_start = p * N_p
            if pol_calm_peaks[p]:
                pm = float(torch.cat(pol_calm_peaks[p]).mean().item())
            else:
                pm = float(ep_best_h[p_start : p_start + N_calm_p].mean().item())
            if pol_birth_peaks[p]:
                bt = torch.cat(pol_birth_peaks[p])
                pt1 = float(torch.quantile(bt, 0.99).item())
                pmx = float(bt.max().item())
            else:
                bt = ep_best_h[p_start : p_start + N_birth_p]
                pt1 = float(torch.quantile(bt, 0.99).item())
                pmx = float(bt.max().item())
            pol_mean_list.append(pm)
            pol_top1_list.append(pt1)
            pol_max_list.append(pmx)

            if pt1 >= pol_ref_top1[p] + 0.02 or pmx >= pol_ref_best[p] + 0.025:
                pol_ref_top1[p] = max(pol_ref_top1[p], pt1)
                pol_ref_best[p] = max(pol_ref_best[p], pmx)
                pol_no_prog[p] = 0
                if pol_crazy[p] > 0:
                    pol_crazy[p] = max(0, pol_crazy[p] - 2)
            else:
                pol_no_prog[p] += 1
                if pol_no_prog[p] >= args.patience:
                    pol_no_prog[p] = 0
                    if pol_crazy[p] < max_crazy:
                        pol_crazy[p] += 1
                        if pol_crazy[p] >= 3:
                            ac.shrink_and_perturb_policy(p, noise_scale=0.05 + 0.02 * (pol_crazy[p] - 3))

        best_p_idx = int(np.argmax(pol_top1_list))
        if pol_top1_list[best_p_idx] > best_pop_top1:
            best_pop_top1 = pol_top1_list[best_p_idx]
            best_ac_state = copy.deepcopy(ac.state_dict())

        # PBT-Lite every 65 updates: clone/mutate worst stalled policy from top performer & respawn 2nd-worst if badly behind!
        if P >= 4 and upd % 65 == 0 and upd < total_updates - 20:
            order = np.argsort(pol_top1_list)  # ascending
            worst = int(order[0])
            second_worst = int(order[1])
            best_p = int(order[-1])
            if pol_top1_list[best_p] - pol_top1_list[worst] > 0.10:
                ac.clone_and_mutate_policy(worst, best_p, mutate_scale=0.08)
                pol_crazy[worst] = 2
                pol_ref_top1[worst] = pol_top1_list[best_p] * 0.92
                pol_no_prog[worst] = 0
                print(
                    f"  >>> [PBT] Cloned+mutated P{worst} ({pol_top1_list[worst]:.2f}m) <- P{best_p} ({pol_top1_list[best_p]:.2f}m)",
                    flush=True,
                )
            if pol_top1_list[best_p] - pol_top1_list[second_worst] > 0.14 and pol_crazy[second_worst] >= 4:
                ac.respawn_policy(second_worst)
                pol_crazy[second_worst] = 1
                pol_ref_top1[second_worst] = 0.0
                pol_no_prog[second_worst] = 0
                print(
                    f"  >>> [PBT] Respawned stalled P{second_worst} ({pol_top1_list[second_worst]:.2f}m) to search a fresh basin!",
                    flush=True,
                )

        steps_done = steps_offset + upd * N * H
        elapsed = time.perf_counter() - t_start
        sps = (upd * N * H) / max(elapsed, 1e-3)

        if upd == 1 or upd % 10 == 0 or upd == total_updates:
            rec = {
                "update": upd,
                "steps": steps_done,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "birth_best_h": round(birth_best_h, 4),
                "best_pol_top1": round(max(pol_top1_list), 4),
                "best_pol_mean": round(max(pol_mean_list), 4),
                "frontier_best_h": round(frontier_best_h, 4),
                "birth_best_highest": round(birth_best_hi, 4),
                "birth_best_top": round(birth_best_top, 4),
                "birth_best_com": round(birth_best_com, 4),
                "pol_top1": [round(x, 4) for x in pol_top1_list],
                "pol_crazy": list(pol_crazy),
                "betas": [round(b, 2) for b in betas_list],
                "grid_filled": grid.num_filled(),
            }
            history.append(rec)
            top1_str = " ".join(f"P{p}:{pol_top1_list[p]:.2f}(L{pol_crazy[p]})" for p in range(P))
            print(
                f"upd {upd:4d}/{total_updates} ({steps_done/1e6:5.1f}M, {sps/1e3:5.1f}k/s) | "
                f"0-TP best={birth_best_h:.3f}m (front={frontier_best_h:.3f}m) | hi={birth_best_hi:.2f} head={birth_best_top:.2f} com={birth_best_com:.2f} | "
                f"grid={grid.num_filled()}/{grid.cap} clips={len(clips)}\n"
                f"    top1%: {top1_str}",
                flush=True,
            )

    # Evaluate ALL P policies deterministically from flat Birth #0 (using best population snapshot & final)!
    ac_best = BatchedActorCritic(P, in_dim, env.act_dim, hidden=args.hidden).to(device)
    ac_best.load_state_dict(best_ac_state)
    eval_best_snap = eval_population_deterministic(
        args.robot, args.metric, ac_best, ep_len, args.frame_skip, args.action_smoothing, geom_calc, device
    )
    eval_final = eval_population_deterministic(
        args.robot, args.metric, ac, ep_len, args.frame_skip, args.action_smoothing, geom_calc, device
    )
    all_evals = eval_best_snap + eval_final
    all_evals.sort(key=lambda r: r["peak_h"], reverse=True)
    winner = all_evals[0]

    # Subsample winner qpos to 25Hz for 1.0x real-time watch.py replay
    win_q = winner["qpos"][::clip_stride]
    win_pidx = min(len(win_q) - 1, winner["peak_idx"] // clip_stride)
    clips.append(
        {
            "qpos": win_q,
            "peak_idx": win_pidx,
            "steps": steps_offset + total_updates * N * H + 1,
            "category": "final_deterministic",
            "title": f"WINNER Deterministic Policy P{winner['policy']}: {args.metric}_z = {winner['peak_h']:.3f}m",
            "subtitle": f"CPU 0-TP Birth#0 | high={winner['best_highest']:.2f}m head={winner['best_top']:.2f}m com={winner['best_com']:.2f}m maxSpd={winner['max_spd']:.2f}m/s",
        }
    )

    torch.save(
        {
            "algo": "crazy_climb_pop",
            "robot": args.robot,
            "metric": args.metric,
            "num_policies": P,
            "frame_skip": args.frame_skip,
            "action_smoothing": args.action_smoothing,
            "steps": steps_offset + total_updates * N * H,
            "ac_state": best_ac_state,
            "final_ac_state": ac.state_dict(),
            "betas": betas_list,
            "birth_best_h": birth_best_h,
            "frontier_best_h": frontier_best_h,
            "winner_eval": {k: v for k, v in winner.items() if k != "qpos"},
            "history": history,
        },
        out_dir / "latest.pt",
    )
    save_playable_highlights(highlights_path, args.robot, clips)
    render_pop_showcase(args.robot, clips, history, args.metric, dt_clip, geom_calc, out_dir)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "robot": args.robot,
                "metric": args.metric,
                "num_policies": P,
                "frame_skip": args.frame_skip,
                "action_smoothing": args.action_smoothing,
                "steps": total_updates * N * H,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "birth_best_h": round(birth_best_h, 4),
                "birth_best_highest": round(birth_best_hi, 4),
                "birth_best_top": round(birth_best_top, 4),
                "birth_best_com": round(birth_best_com, 4),
                "frontier_best_h": round(frontier_best_h, 4),
                "winner_policy": int(winner["policy"]),
                "winner_det_peak_h": round(winner["peak_h"], 4),
                "winner_det_highest": round(winner["best_highest"], 4),
                "winner_det_top": round(winner["best_top"], 4),
                "winner_det_com": round(winner["best_com"], 4),
                "winner_det_max_spd": round(winner["max_spd"], 3),
                "all_final_det_peaks": [round(r["peak_h"], 3) for r in eval_final],
                "all_best_snap_det_peaks": [round(r["peak_h"], 3) for r in eval_best_snap],
                "clips_saved": len(clips),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\nDONE! Population Results for {args.robot} (P={P}, 50Hz frame_skip={args.frame_skip}, metric={args.metric}):\n"
        f"  0-Teleport Birth#0 Peak   = {birth_best_h:.3f} m | Highest={birth_best_hi:.3f} m | Head={birth_best_top:.3f} m | CoM={birth_best_com:.3f} m\n"
        f"  Frontier-Launch Peak      = {frontier_best_h:.3f} m\n"
        f"  WINNER Deterministic (P{winner['policy']}) = {winner['peak_h']:.3f} m | Highest={winner['best_highest']:.3f} m | Head={winner['best_top']:.2f} m | CoM={winner['best_com']:.2f} m | maxSpd={winner['max_spd']:.2f} m/s\n"
        f"  All 8 Final Det Peaks     = {[round(r['peak_h'], 3) for r in eval_final]}\n"
        f"  Saved {len(clips)} 3D clips -> {highlights_path}\n"
        f"  Saved plots & filmstrip   -> {out_dir}/curves.png, {out_dir}/showcase_filmstrip.png",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batched 8-Policy Risk-Seeking Crazy-Climb GPU-PPO")
    p.add_argument("--robot", choices=["humanoid_neck", "humanoid_open", "humanoid", "snake", "rover"], default="humanoid_neck")
    p.add_argument("--metric", choices=["highest", "top", "com"], default="highest")
    p.add_argument("--num-policies", type=int, default=8)
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--frame-skip", type=int, default=5, help="5=50Hz (0.02s), 10=25Hz (0.04s)")
    p.add_argument("--rollout-steps", type=int, default=48)
    p.add_argument("--ep-len", type=int, default=400, help="400 ticks at 50Hz = 8.0s")
    p.add_argument("--total-steps", type=int, default=120_000_000)
    p.add_argument("--minibatch-size", type=int, default=65536)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.996)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--patience", type=int, default=14)
    p.add_argument("--action-smoothing", type=float, default=1.0)
    p.add_argument("--no-frontier-launch", dest="frontier_launch", action="store_false")
    p.set_defaults(frontier_launch=True)
    p.add_argument("--resume", type=str, default=None, help="Resume from a previous crazy_climb_pop latest.pt")
    p.add_argument("--save-dir", type=str, default="checkpoints_crazy_pop")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
