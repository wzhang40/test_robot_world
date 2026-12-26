"""Simple Escalating-Craziness GPU-PPO Proof of Concept: Reach the Highest Possible Point!

Philosophy:
  - Given ANY robot body, maximize the EXACT highest surface point on the body (doesn't have to hold!).
  - ZERO pain, ZERO fatigue, ZERO action/torque penalty, ZERO hold reward, ZERO artificial motor smoothing.
  - Full clean kinematic + proprioceptive state (body-frame gravity, root z, linear/angular velocity,
    joint pos/vel, link heights/velocities, contacts) so the robot can actually balance, stand, run, & jump.
  - Try really hard -> If no progress, get crazy -> If still no progress, get crazier:
      * NO behavioral cloning (SIL) freeze — pure GPU-PPO with long horizon (H=32, gamma=0.995).
      * Diverse (Height x Speed) MAP-Elites Frontier Launchpads so it explores jumping from standing,
        crouching, AND running — not 64 copies of one falling pose!
      * Escalating Craziness (L0 -> L6): ramps multi-step correlated rail slams, resonant pumps,
        compress-and-explode flips, explorer std, entropy, and one-shot Shrink-and-Perturb plasticity kicks.
  - All reported official records, clips, and deterministic CPU rollouts are 100% 0-teleport from flat Birth #0.

Usage:
  .venv/bin/python crazy_climb_poc.py --robot humanoid_neck
  .venv/bin/python crazy_climb_poc.py --robot snake
  .venv/bin/python watch.py --playable checkpoints_crazy_highest/highlights.npz --chronological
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
import warp as wp

from blind_env import BlindRobotEnv
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv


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


class SimpleActorCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.rms = RunningMeanStd(in_dim)
        self.actor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = self.rms.normalize(x)
        mean = torch.tanh(self.actor(xn))
        std = torch.clamp(self.log_std.exp(), min=0.14, max=1.20).expand_as(mean)
        val = self.critic(xn).squeeze(-1)
        return mean, std, val

    def act(self, x: torch.Tensor, std_mult: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward_stats(x)
        s_eff = std if std_mult is None else torch.clamp(std * std_mult.unsqueeze(-1), min=0.14, max=1.50)
        a = torch.distributions.Normal(mean, s_eff).sample()
        logp = torch.distributions.Normal(mean, std).log_prob(a).sum(dim=-1)
        return a, logp, val

    def evaluate(self, x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward_stats(x)
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(a).sum(dim=-1), dist.entropy().sum(dim=-1), val

    @torch.no_grad()
    def shrink_and_perturb_actor(self, noise_scale: float = 0.08) -> None:
        """One-shot plasticity kick on the actor head to escape stubborn local optima."""
        last: nn.Linear = self.actor[-1]  # type: ignore[assignment]
        fresh = torch.empty_like(last.weight)
        nn.init.orthogonal_(fresh, gain=0.05)
        last.weight.mul_(1.0 - noise_scale).add_(fresh * noise_scale)
        last.bias.mul_(1.0 - noise_scale)
        self.log_std.data.clamp_(min=math.log(0.40))


class DiverseFrontierGrid:
    """MAP-Elites (Height x Horizontal-Speed) Launchpad Bank: preserves standing, crouching, AND running states!"""

    def __init__(
        self,
        nq: int,
        nv: int,
        act_dim: int,
        device: torch.device,
        n_h: int = 12,
        n_v: int = 6,
        h_max: float = 1.8,
        v_max: float = 3.5,
    ) -> None:
        self.n_h, self.n_v = n_h, n_v
        self.cap = n_h * n_v
        self.h_max, self.v_max = h_max, v_max
        self.device = device
        self.qpos = torch.zeros((self.cap, nq), dtype=torch.float32, device=device)
        self.qvel = torch.zeros((self.cap, nv), dtype=torch.float32, device=device)
        self.sact = torch.zeros((self.cap, act_dim), dtype=torch.float32, device=device)
        self.score = torch.full((self.cap,), -1.0, dtype=torch.float32, device=device)
        self.filled = torch.zeros(self.cap, dtype=torch.bool, device=device)

    @torch.no_grad()
    def update_batch(
        self,
        h_vals: torch.Tensor,
        spd_vals: torch.Tensor,
        score_vals: torch.Tensor,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        sact: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if not bool(valid_mask.any()):
            return
        ids = torch.where(valid_mask)[0]
        # Subsample up to 256 candidates per tick for O(1) GPU overhead
        if ids.numel() > 256:
            ids = ids[torch.randperm(ids.numel(), device=self.device)[:256]]
        hb = torch.clamp((h_vals[ids] / self.h_max * self.n_h).long(), 0, self.n_h - 1)
        vb = torch.clamp((spd_vals[ids] / self.v_max * self.n_v).long(), 0, self.n_v - 1)
        cell = hb * self.n_v + vb
        sc = score_vals[ids]
        # Keep the best candidate per cell among this batch
        order = torch.argsort(sc, descending=True)
        seen: set[int] = set()
        for k in order[:48].tolist():
            c = int(cell[k].item())
            if c in seen:
                continue
            seen.add(c)
            s_val = float(sc[k].item())
            # Allow stochastic replacement (15%) or improvement so launchpads stay fresh & diverse!
            if (not bool(self.filled[c].item())) or (s_val >= float(self.score[c].item()) - 0.03):
                wid = int(ids[k].item())
                self.qpos[c] = qpos[wid]
                self.qvel[c] = qvel[wid]
                self.sact[c] = sact[wid]
                self.score[c] = max(s_val, float(self.score[c].item()))
                self.filled[c] = True

    def sample(self, n: int, crazy_level: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        valid_cells = torch.where(self.filled)[0]
        if valid_cells.numel() == 0:
            return None
        sc = self.score[valid_cells]
        # At low craziness focus more on high-score cells; at high craziness spread wide across running/crouching bins!
        temp = max(0.5, 3.5 - 0.5 * crazy_level)
        probs = torch.softmax((sc - sc.max()) * temp, dim=0)
        pick = valid_cells[torch.multinomial(probs, n, replacement=True)]
        return self.qpos[pick], self.qvel[pick], self.sact[pick]

    def num_filled(self) -> int:
        return int(self.filled.sum().item())


class ExactGeomHeightCalculator:
    """Computes the exact highest surface point across ALL robot collision geoms (sphere, capsule, box)."""

    def __init__(self, model: mujoco.MjModel, robot_bids_list: list[int], device: torch.device) -> None:
        r_set = set(robot_bids_list)
        g_ids = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in r_set and int(model.geom_contype[g]) + int(model.geom_conaffinity[g]) > 0
        ]
        if not g_ids:
            g_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in r_set]
        self.g_ids_np = np.array(g_ids, dtype=np.int64)
        self.g_ids = torch.tensor(g_ids, dtype=torch.long, device=device)
        g_types = np.array([int(model.geom_type[g]) for g in g_ids], dtype=np.int64)
        g_sizes = np.array([model.geom_size[g] for g in g_ids], dtype=np.float32)  # (G, 3)

        self.is_sphere = torch.tensor(g_types == int(mujoco.mjtGeom.mjGEOM_SPHERE), device=device)
        self.is_capsule = torch.tensor(g_types == int(mujoco.mjtGeom.mjGEOM_CAPSULE), device=device)
        self.is_box = torch.tensor(g_types == int(mujoco.mjtGeom.mjGEOM_BOX), device=device)
        self.sizes = torch.as_tensor(g_sizes, dtype=torch.float32, device=device)
        self.rbounds = torch.tensor([float(model.geom_rbound[g]) for g in g_ids], dtype=torch.float32, device=device)

        # CPU copies
        self.g_types_np = g_types
        self.g_sizes_np = g_sizes
        self.rbounds_np = np.array([float(model.geom_rbound[g]) for g in g_ids], dtype=np.float32)

    def highest_z_gpu(self, geom_xpos: torch.Tensor, geom_xquat: torch.Tensor) -> torch.Tensor:
        """Exact highest surface z across all robot geoms -> `(N,)`."""
        pos_z = geom_xpos[:, self.g_ids, 2]  # (N, G)
        q = geom_xquat[:, self.g_ids]  # (N, G, 4) scalar-first (w, x, y, z)
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        # Third row of rotation matrix R (world-z component of each local axis)
        rz0 = (2.0 * (x * z - w * y)).abs()
        rz1 = (2.0 * (y * z + w * x)).abs()
        rz2 = (1.0 - 2.0 * (x * x + y * y)).abs()

        s0 = self.sizes[:, 0].unsqueeze(0)
        s1 = self.sizes[:, 1].unsqueeze(0)
        s2 = self.sizes[:, 2].unsqueeze(0)

        ext = self.rbounds.unsqueeze(0).expand_as(pos_z)
        ext = torch.where(self.is_sphere.unsqueeze(0), s0, ext)
        ext = torch.where(self.is_capsule.unsqueeze(0), s1 * rz2 + s0, ext)
        ext = torch.where(self.is_box.unsqueeze(0), s0 * rz0 + s1 * rz1 + s2 * rz2, ext)
        top_all = torch.nan_to_num(pos_z + ext, nan=0.0, posinf=0.0, neginf=0.0)
        return top_all.max(dim=-1).values

    def highest_z_cpu(self, data: mujoco.MjData) -> float:
        pos_z = data.geom_xpos[self.g_ids_np, 2]
        xmat = data.geom_xmat[self.g_ids_np].reshape(-1, 3, 3)
        rz0 = np.abs(xmat[:, 2, 0])
        rz1 = np.abs(xmat[:, 2, 1])
        rz2 = np.abs(xmat[:, 2, 2])
        ext = self.rbounds_np.copy()
        m_sph = self.g_types_np == int(mujoco.mjtGeom.mjGEOM_SPHERE)
        m_cap = self.g_types_np == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        m_box = self.g_types_np == int(mujoco.mjtGeom.mjGEOM_BOX)
        ext[m_sph] = self.g_sizes_np[m_sph, 0]
        ext[m_cap] = self.g_sizes_np[m_cap, 1] * rz2[m_cap] + self.g_sizes_np[m_cap, 0]
        ext[m_box] = (
            self.g_sizes_np[m_box, 0] * rz0[m_box]
            + self.g_sizes_np[m_box, 1] * rz1[m_box]
            + self.g_sizes_np[m_box, 2] * rz2[m_box]
        )
        return float(np.max(pos_z + ext))


def build_rich_state_gpu(
    env: UniversalMjWarpEnv,
    obs: torch.Tensor,
    robot_bids: torch.Tensor,
    prev_link_z: torch.Tensor,
    h_cur: torch.Tensor,
    h_prev: torch.Tensor,
    ep_best_h: torch.Tensor,
    world_stall: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full proprioceptive + kinematic state (NO blind-IMU handicap!) -> `(state, link_z, horiz_speed)`."""
    root_quat = env.xquat[:, env._root_body_id]  # (N, 4)
    grav_local = _quat_rotate_inv(root_quat, env._grav_world.expand(env.num_envs, 3))  # (N, 3) exact UP direction!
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
    link_vz = torch.clamp((link_z - prev_link_z) / 0.04 / 4.0, -4.0, 4.0)
    dh = torch.clamp((h_cur - h_prev) / 0.04 / 4.0, -4.0, 4.0)
    gap = torch.clamp(ep_best_h - h_cur, 0.0, 3.0)
    wc = torch.clamp(world_stall.float() / 40.0, 0.0, 1.0)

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


def generate_crazy_burst_actions(
    phase: torch.Tensor,
    mode: torch.Tensor,
    target_a: torch.Tensor,
    freq: torch.Tensor,
    crazy_level: int,
) -> torch.Tensor:
    """Multi-step explosive motor bursts: rail slams, resonant pumps, crouch-and-explode flips."""
    amp = min(1.0, 0.80 + 0.05 * crazy_level)
    a_slam = target_a * amp
    a_pump = torch.sin(phase.unsqueeze(-1) * freq + target_a * math.pi) * amp
    flip_sign = torch.where(phase < 0.45, torch.full_like(phase, 1.0), torch.full_like(phase, -1.0)).unsqueeze(-1)
    a_flip = torch.sign(target_a) * flip_sign * amp
    out = torch.where((mode == 0).unsqueeze(-1), a_slam, a_pump)
    out = torch.where((mode == 2).unsqueeze(-1), a_flip, out)
    return torch.clamp(out, -1.0, 1.0)


def save_playable_highlights(path: Path, robot: str, clips: list[dict[str, Any]]) -> None:
    if not clips:
        return
    bundle: dict[str, Any] = {"robot": np.array(robot)}
    meta: list[dict[str, Any]] = []
    for i, c in enumerate(clips):
        key = f"qpos_{i:02d}"
        bundle[key] = c["qpos"].astype(np.float32)
        meta.append(
            {
                "id": i,
                "key": key,
                "steps": int(c["steps"]),
                "category": str(c["category"]),
                "title": str(c["title"]),
                "subtitle": str(c["subtitle"]),
            }
        )
    bundle["metadata_json"] = np.array(json.dumps(meta))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **bundle)
    tmp.replace(path)


def render_showcase(
    robot: str,
    clips: list[dict[str, Any]],
    history: list[dict[str, float]],
    metric: str,
    geom_calc: ExactGeomHeightCalculator,
    out_dir: Path,
) -> None:
    if history:
        st_m = [h["steps"] / 1e6 for h in history]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        for ax in axes:
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#cbd5e1")
            ax.grid(alpha=0.22, color="#94a3b8")
            for sp in ax.spines.values():
                sp.set_color("#475569")

        axes[0].plot(st_m, [h["birth_best_h"] for h in history], color="#38bdf8", lw=2.2, label=f"0-Teleport Peak {metric}_z")
        axes[0].plot(st_m, [h["birth_top1_h"] for h in history], color="#facc15", lw=1.8, label="Birth#0 Top-1% Ep Peak")
        axes[0].plot(st_m, [h["birth_mean_h"] for h in history], color="#4ade80", lw=1.8, label="Calm-Core Mean Ep Peak")
        axes[0].plot(st_m, [h["frontier_best_h"] for h in history], color="#f472b6", lw=1.5, ls="--", label="Frontier-Launch Peak")
        axes[0].set_title(f"Peak Height Progress ({robot}, metric={metric})", color="#f8fafc", fontsize=11)
        axes[0].set_xlabel("Env Steps (M)", color="#cbd5e1")
        axes[0].set_ylabel("Height (m)", color="#cbd5e1")
        axes[0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.0)

        axes[1].plot(st_m, [h["birth_best_highest"] for h in history], color="#a78bfa", lw=2.2, label="0-TP Highest Point (m)")
        axes[1].plot(st_m, [h["birth_best_top"] for h in history], color="#38bdf8", lw=2.0, label="0-TP Head/Top (m)")
        axes[1].plot(st_m, [h["birth_best_com"] for h in history], color="#f472b6", lw=2.0, label="0-TP CoM (m)")
        axes[1].set_title("0-Teleport All-Time Peaks (From Flat Floor)", color="#f8fafc", fontsize=11)
        axes[1].set_xlabel("Env Steps (M)", color="#cbd5e1")
        axes[1].set_ylabel("Height (m)", color="#cbd5e1")
        axes[1].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

        axes[2].step(st_m, [h["crazy_level"] for h in history], where="post", color="#fb7185", lw=2.2, label="Crazy Level")
        axes[2].set_title("Escalating Craziness Thermostat", color="#f8fafc", fontsize=11)
        axes[2].set_xlabel("Env Steps (M)", color="#cbd5e1")
        axes[2].set_ylabel("Crazy Level (0=Calm -> 6=Unhinged)", color="#cbd5e1")
        axes[2].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

        fig.tight_layout()
        fig.savefig(out_dir / "curves.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    if not clips:
        return
    if len(clips) <= 4:
        picked = clips
    else:
        picked = [clips[0], clips[len(clips) // 2], clips[-2], clips[-1]]

    env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, height=220, width=280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.9 if robot != "snake" else 2.0
    cam.elevation = -14.0
    cam.azimuth = 125.0

    rows = []
    n_cols = 7
    for c in picked:
        q_seq = c["qpos"]
        T = len(q_seq)
        peak_i = int(c.get("peak_idx", T - 1))
        start_i = max(0, peak_i - 60)
        end_i = min(T - 1, peak_i + 10)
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
            cam.lookat[2] = max(0.45, hz * 0.45)
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, 280, 22], fill=(15, 23, 42))
            is_pk = col_i == (n_cols - 2)
            tag = "PEAK!" if is_pk else f"t={int(fi)*0.04:.2f}s"
            dr.text((6, 4), f"{tag} | high={hz:.2f}m", fill=(250, 204, 21) if is_pk else (226, 232, 240))
            tiles.append(np.asarray(img))

        row = np.concatenate(tiles, axis=1)
        banner = Image.new("RGB", (row.shape[1], 28), (15, 23, 42))
        ImageDraw.Draw(banner).text((10, 6), f"{c['title']}  —  {c['subtitle']}", fill=(56, 189, 248))
        rows.append(np.concatenate([np.asarray(banner), row], axis=0))

    renderer.close()
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "showcase_filmstrip.png")


def eval_deterministic_rollout(
    robot: str,
    metric: str,
    ac: SimpleActorCritic,
    ep_len: int,
    action_smoothing: float,
    geom_calc: ExactGeomHeightCalculator,
    device: torch.device,
) -> dict[str, Any]:
    """Deterministic 0-teleport CPU rollout from flat supine Birth #0."""
    env = BlindRobotEnv(
        robot=robot,
        max_steps=0,
        action_smoothing=action_smoothing,
        sensor_noise=0.0,
        randomize_reset=False,
    )
    obs, _ = env.reset()
    ext_set = {env.model.body(bn).id for bn in env._external_body_names}
    r_bids = [b for b in range(1, env.model.nbody) if b not in ext_set]
    masses = np.array([float(env.model.body_mass[b]) for b in r_bids], dtype=np.float32)
    masses /= max(1e-6, float(masses.sum()))
    root_bid = int(env.model.body(env._root_name).id)
    has_fj = env._root_freejoint_name is not None
    r0 = int(env.model.joint(env._root_freejoint_name).dofadr[0]) if has_fj else 0

    def _quat_rot_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        w, xyz = q[0], q[1:4]
        t = 2.0 * np.cross(-xyz, v)
        return v + w * t + np.cross(-xyz, t)

    def _heights() -> tuple[float, float, float, np.ndarray]:
        lz = np.array([float(env.data.xpos[b, 2]) for b in r_bids], dtype=np.float32)
        com = float(np.sum(lz * masses))
        top = float(env.data.body(env._top_body_name).xpos[2])
        hi = geom_calc.highest_z_cpu(env.data)
        return hi, top, com, lz

    def _sel(hi: float, tp: float, c: float) -> float:
        return hi if metric == "highest" else (tp if metric == "top" else c)

    hi0, top0, com0, prev_lz = _heights()
    h_cur = _sel(hi0, top0, com0)
    h_prev = h_cur
    ep_best = h_cur
    stall = 0
    q_list, h_list = [], []
    best_hi, best_top, best_com = hi0, top0, com0
    max_spd = 0.0

    ac.eval()
    with torch.no_grad():
        for _ in range(ep_len):
            q_list.append(env.data.qpos.copy())
            h_list.append(h_cur)
            rq = env.data.xquat[root_bid].astype(np.float32)
            grav_local = _quat_rot_inv_np(rq, np.array([0.0, 0.0, -1.0], dtype=np.float32))
            if has_fj:
                lv_w = env.data.qvel[r0 : r0 + 3].astype(np.float32)
                av_w = env.data.qvel[r0 + 3 : r0 + 6].astype(np.float32)
                lv_l = np.clip(_quat_rot_inv_np(rq, lv_w) / 4.0, -4.0, 4.0)
                av_l = np.clip(av_w / 6.0, -4.0, 4.0)
                max_spd = max(max_spd, float(np.linalg.norm(lv_w[:2])))
            else:
                lv_l = np.zeros(3, dtype=np.float32)
                av_l = np.zeros(3, dtype=np.float32)

            hi_now, _, _, lz_now = _heights()
            lvz = np.clip((lz_now - prev_lz) / 0.04 / 4.0, -4.0, 4.0)
            dh = np.clip((h_cur - h_prev) / 0.04 / 4.0, -4.0, 4.0)
            gap = np.clip(ep_best - h_cur, 0.0, 3.0)
            wc = min(1.0, stall / 40.0)

            inp = np.concatenate(
                [obs, grav_local, lv_l, av_l, lz_now, lvz, np.array([h_cur, dh, gap, wc], dtype=np.float32)]
            ).astype(np.float32)
            x = torch.as_tensor(inp[None], dtype=torch.float32, device=device)
            mean, _, _ = ac.forward_stats(x)
            obs, _, _, _, _ = env.step(mean[0].cpu().numpy())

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
    ac.train()
    h_arr = np.array(h_list, dtype=np.float32)
    return {
        "qpos": np.stack(q_list, axis=0),
        "peak_idx": int(np.argmax(h_arr)),
        "peak_h": float(ep_best),
        "best_highest": best_hi,
        "best_top": best_top,
        "best_com": best_com,
        "max_spd": max_spd,
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=args.num_envs,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.0,
        device=str(device),
    )
    N = env.num_envs
    H = args.rollout_steps
    ep_len = args.ep_len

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

    # World roles: 25% Calm Birth#0 | 25% Crazy Birth#0 | 50% Diverse (Height x Speed) Frontier-Launch
    N_calm = N // 4
    N_birth = N // 2 if args.frontier_launch else N
    w_idx_all = torch.arange(N, device=device)
    is_calm = w_idx_all < N_calm
    is_crazy = ~is_calm

    obs = env.reset_all(q_jitter=0.02)
    hi_z, top_z, com_z = _get_all_heights()
    h_cur = _sel(hi_z, top_z, com_z)
    h_prev = h_cur.clone()
    ep_best_h = h_cur.clone()
    ep_step = torch.zeros(N, dtype=torch.long, device=device)
    if N_birth < N:
        ep_step[N_birth:] = torch.randint(0, ep_len, (N - N_birth,), device=device)
    world_stall = torch.zeros(N, dtype=torch.long, device=device)
    prev_link_z = torch.nan_to_num(env.xpos[:, robot_bids, 2], nan=0.0, posinf=0.0, neginf=0.0)

    cur_in, prev_link_z, cur_spd = build_rich_state_gpu(
        env, obs, robot_bids, prev_link_z, h_cur, h_prev, ep_best_h, world_stall
    )
    in_dim = int(cur_in.shape[-1])

    # Full 0-teleport qpos tape on 100% of Birth-#0 worlds for lossless 3D highlight clips!
    birth_arange = torch.arange(N_birth, device=device)
    tape_qpos = torch.zeros((N_birth, ep_len, env.nq), dtype=torch.float32, device=device)
    tape_qvel = torch.zeros((N_birth, ep_len, env.nv), dtype=torch.float32, device=device)
    tape_sact = torch.zeros((N_birth, ep_len, env.act_dim), dtype=torch.float32, device=device)
    tape_h = torch.zeros((N_birth, ep_len), dtype=torch.float32, device=device)
    tape_hi = torch.zeros((N_birth, ep_len), dtype=torch.float32, device=device)
    tape_top = torch.zeros((N_birth, ep_len), dtype=torch.float32, device=device)
    tape_com = torch.zeros((N_birth, ep_len), dtype=torch.float32, device=device)

    burst_rem = torch.zeros(N, dtype=torch.long, device=device)
    burst_dur = torch.ones(N, dtype=torch.long, device=device)
    burst_mode = torch.zeros(N, dtype=torch.long, device=device)
    burst_target = torch.zeros((N, env.act_dim), dtype=torch.float32, device=device)
    burst_freq = torch.ones((N, env.act_dim), dtype=torch.float32, device=device)

    ac = SimpleActorCritic(in_dim, env.act_dim, hidden=args.hidden).to(device)
    best_ac_state = copy.deepcopy(ac.state_dict())
    best_calm_score = -1.0

    lr = float(args.lr)
    optimizer = torch.optim.Adam(ac.parameters(), lr=lr, eps=1e-5)
    grid = DiverseFrontierGrid(env.nq, env.nv, env.act_dim, device=device, n_h=12, n_v=6)

    steps_offset = 0
    history: list[dict[str, float]] = []
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac_state"])
        best_ac_state = copy.deepcopy(ac.state_dict())
        steps_offset = int(ck.get("steps", 0))
        history = list(ck.get("history", []))
        print(f"Resumed policy from {args.resume} at {steps_offset/1e6:.1f}M steps!", flush=True)

    buf_in = torch.empty((H, N, in_dim), device=device)
    buf_act = torch.empty((H, N, env.act_dim), device=device)
    buf_logp = torch.empty((H, N), device=device)
    buf_rew = torch.empty((H, N), device=device)
    buf_val = torch.empty((H, N), device=device)
    buf_done = torch.empty((H, N), device=device)
    buf_onpol = torch.empty((H, N), dtype=torch.bool, device=device)

    crazy_level = 0
    max_crazy = 6
    birth_best_h = float(h_cur[:N_birth].max().item())
    birth_best_hi = float(hi_z[:N_birth].max().item())
    birth_best_top = float(top_z[:N_birth].max().item())
    birth_best_com = float(com_z[:N_birth].max().item())
    frontier_best_h = birth_best_h
    ref_birth_best = birth_best_h
    ref_calm_mean = float(h_cur[:N_calm].mean().item())
    no_prog_upds = 0
    clip_best_h = birth_best_h
    clips: list[dict[str, Any]] = []

    total_updates = max(1, int(args.total_steps // (N * H)))
    t_start = time.perf_counter()

    print(
        f"Crazy-Climb PoC v2 ({args.robot}, metric={args.metric}, alpha={args.action_smoothing}) on {device}\n"
        f"  N={N} (CalmBirth={N_calm}, CrazyBirth={N_birth-N_calm}, DiverseFrontier={N-N_birth}) | H={H} | gamma={args.gamma} | ep_len={ep_len} ({ep_len*0.04:.1f}s)\n"
        f"  Full kinematic state (grav_dir + vel + link_z) | ZERO SIL freeze | ZERO pain/fatigue/hold | {args.total_steps/1e6:.1f}M steps ({total_updates} upds)",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        std_mult = torch.where(is_calm, torch.ones(N, device=device), torch.full((N,), 1.0 + 0.35 * crazy_level, device=device))
        ent_eff = args.ent_coef * (1.0 + 2.0 * crazy_level)
        p_burst_base = 0.002 + 0.012 * crazy_level

        calm_ep_peaks: list[torch.Tensor] = []
        birth_ep_peaks: list[torch.Tensor] = []

        with torch.no_grad():
            for t in range(H):
                ac.rms.update(cur_in[::8])
                act_pol, logp_pol, val = ac.act(cur_in, std_mult=std_mult)

                stalled_boost = torch.where(world_stall >= 35, 0.02 + 0.015 * crazy_level, 0.0)
                start_burst = is_crazy & (burst_rem == 0) & (torch.rand(N, device=device) < (p_burst_base + stalled_boost))
                if bool(start_burst.any()):
                    sb_ids = torch.where(start_burst)[0]
                    nb = int(sb_ids.numel())
                    dur_max = min(24, 10 + 2 * crazy_level)
                    durs = torch.randint(4, dur_max + 1, (nb,), device=device)
                    burst_rem[sb_ids] = durs
                    burst_dur[sb_ids] = durs
                    burst_mode[sb_ids] = torch.randint(0, 3, (nb,), device=device)
                    raw_u = torch.empty((nb, env.act_dim), device=device).uniform_(-1.0, 1.0)
                    if crazy_level >= 1:
                        raw_u = torch.tanh(raw_u * (1.4 + 0.6 * crazy_level))
                    burst_target[sb_ids] = raw_u
                    burst_freq[sb_ids] = torch.empty((nb, env.act_dim), device=device).uniform_(0.6, 3.0) * math.pi

                in_burst = burst_rem > 0
                act_exec = act_pol
                logp_exec = logp_pol
                if bool(in_burst.any()):
                    b_ids = torch.where(in_burst)[0]
                    phase = 1.0 - (burst_rem[b_ids].float() / burst_dur[b_ids].float().clamp(min=1.0))
                    a_crazy = generate_crazy_burst_actions(
                        phase, burst_mode[b_ids], burst_target[b_ids], burst_freq[b_ids], crazy_level
                    )
                    act_exec = act_pol.clone()
                    act_exec[b_ids] = a_crazy
                    lp_b, _, _ = ac.evaluate(cur_in[b_ids], a_crazy)
                    logp_exec = logp_pol.clone()
                    logp_exec[b_ids] = lp_b
                    burst_rem[b_ids] -= 1

                # Tape all Birth-#0 worlds
                t_col = ep_step[:N_birth].clamp(max=ep_len - 1)
                tape_qpos[birth_arange, t_col] = env.qpos[:N_birth]
                tape_qvel[birth_arange, t_col] = env.qvel[:N_birth]
                tape_sact[birth_arange, t_col] = env.smoothed_action[:N_birth]
                tape_h[birth_arange, t_col] = h_cur[:N_birth]
                tape_hi[birth_arange, t_col] = hi_z[:N_birth]
                tape_top[birth_arange, t_col] = top_z[:N_birth]
                tape_com[birth_arange, t_col] = com_z[:N_birth]

                obs_next, _pain_ignored, bad = env.step(act_exec, apply_sensor_noise=False)
                hi_n, top_n, com_n = _get_all_heights()
                h_next = _sel(hi_n, top_n, com_n)

                h_clean = torch.where(bad, torch.zeros_like(h_next), h_next)
                hi_clean = torch.where(bad, torch.zeros_like(hi_n), hi_n)
                top_clean = torch.where(bad, torch.zeros_like(top_n), top_n)
                com_clean = torch.where(bad, torch.zeros_like(com_n), com_n)

                # PURE PEAK-HEIGHT REWARD (zero hold reward, zero pain, zero fatigue, zero action penalty!)
                improved = h_clean > (ep_best_h + 0.002)
                delta_peak = torch.clamp(h_clean - ep_best_h, min=0.0)
                rew = (10.0 + 25.0 * h_clean.pow(2)) * delta_peak
                rew = torch.where(bad, torch.zeros_like(rew), rew)

                ep_best_h = torch.maximum(ep_best_h, h_clean)
                world_stall = torch.where(improved, torch.zeros_like(world_stall), world_stall + 1)

                birth_best_h = max(birth_best_h, float(h_clean[:N_birth].max().item()))
                birth_best_hi = max(birth_best_hi, float(hi_clean[:N_birth].max().item()))
                birth_best_top = max(birth_best_top, float(top_clean[:N_birth].max().item()))
                birth_best_com = max(birth_best_com, float(com_clean[:N_birth].max().item()))
                frontier_best_h = max(frontier_best_h, float(h_clean.max().item()))

                # Populate Diverse (Height x Speed) MAP-Elites Launchpad Grid!
                if t % 4 == 0:
                    valid_lp = (~bad) & (h_clean > 0.20)
                    grid.update_batch(h_clean, cur_spd, ep_best_h, env.qpos, env.qvel, env.smoothed_action, valid_lp)

                ep_step += 1
                done = (ep_step >= ep_len) | bad

                buf_in[t] = cur_in
                buf_act[t] = act_exec
                buf_logp[t] = logp_exec
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = done.float()
                buf_onpol[t] = is_calm

                if bool(done.any()):
                    done_ids = torch.where(done)[0]
                    done_calm = done_ids[done_ids < N_calm]
                    done_birth = done_ids[done_ids < N_birth]
                    done_front = done_ids[done_ids >= N_birth]

                    if done_calm.numel() > 0:
                        calm_ep_peaks.append(ep_best_h[done_calm].detach().clone())
                    if done_birth.numel() > 0:
                        birth_ep_peaks.append(ep_best_h[done_birth].detach().clone())
                        good_b = done_birth[~bad[done_birth]]
                        if good_b.numel() > 0:
                            g_peaks = ep_best_h[good_b]
                            best_j = int(torch.argmax(g_peaks).item())
                            pk = float(g_peaks[best_j].item())
                            wid = int(good_b[best_j].item())
                            if pk >= clip_best_h + 0.04 or (len(clips) == 0 and upd >= 2):
                                clip_best_h = max(clip_best_h, pk)
                                p_idx = int(torch.argmax(tape_h[wid]).item())
                                pk_hi = float(tape_hi[wid].max().item())
                                pk_top = float(tape_top[wid].max().item())
                                pk_com = float(tape_com[wid].max().item())
                                clips.append(
                                    {
                                        "qpos": tape_qpos[wid].detach().cpu().numpy().copy(),
                                        "peak_idx": p_idx,
                                        "steps": steps_offset + upd * N * H,
                                        "category": f"crazy_lvl{crazy_level}",
                                        "title": f"0-Teleport Record {args.metric}_z = {pk:.3f}m (Crazy L{crazy_level})",
                                        "subtitle": f"upd={upd} ({(steps_offset+upd*N*H)/1e6:.1f}M) | high={pk_hi:.2f} head={pk_top:.2f} com={pk_com:.2f} | t={p_idx*0.04:.2f}s",
                                    }
                                )
                                if len(clips) > 24:
                                    clips = [clips[0]] + clips[-23:]
                                save_playable_highlights(highlights_path, args.robot, clips)
                        tape_h[done_birth] = 0.0

                    if done_birth.numel() > 0:
                        obs_next = env.reset_worlds(done_birth, q_jitter=0.02)

                    if done_front.numel() > 0:
                        lp = grid.sample(int(done_front.numel()), crazy_level)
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
                    env, obs, robot_bids, prev_link_z, h_cur, h_prev, ep_best_h, world_stall
                )

            _, _, next_val = ac.forward_stats(cur_in)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nv = next_val if t == H - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + buf_val

        # Pure PPO update (NO SIL behavioral cloning freeze!)
        b_in = buf_in.reshape(-1, in_dim)
        b_act = buf_act.reshape(-1, env.act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_onpol = buf_onpol.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        B_tot = b_in.shape[0]
        kl_acc, kl_n = 0.0, 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_tot, device=device)
            for start in range(0, B_tot, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                new_logp, ent, new_v = ac.evaluate(b_in[mb], b_act[mb])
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

        mean_kl = kl_acc / max(1, kl_n)
        if mean_kl > 0.025:
            lr = max(5e-5, lr * 0.82)
        elif mean_kl < 0.008:
            lr = min(1.0e-3, lr * 1.12)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        birth_mean_h = float(torch.cat(calm_ep_peaks).mean().item()) if calm_ep_peaks else float(ep_best_h[:N_calm].mean().item())
        birth_top1_h = (
            float(torch.quantile(torch.cat(birth_ep_peaks), 0.99).item())
            if birth_ep_peaks
            else float(torch.quantile(ep_best_h[:N_birth], 0.99).item())
        )
        if birth_mean_h > best_calm_score:
            best_calm_score = birth_mean_h
            best_ac_state = copy.deepcopy(ac.state_dict())

        # Escalating Craziness Thermostat
        made_progress = (birth_best_h >= ref_birth_best + 0.02) or (birth_mean_h >= ref_calm_mean + 0.02)
        if made_progress:
            ref_birth_best = max(ref_birth_best, birth_best_h)
            ref_calm_mean = max(ref_calm_mean, birth_mean_h)
            no_prog_upds = 0
            if crazy_level > 0:
                crazy_level = max(0, crazy_level - 2)
        else:
            no_prog_upds += 1
            if no_prog_upds >= args.patience:
                no_prog_upds = 0
                if crazy_level < max_crazy:
                    crazy_level += 1
                    # At L3+, apply a one-shot Shrink-and-Perturb plasticity kick so it can discover brand-new skills!
                    if crazy_level >= 3:
                        ac.shrink_and_perturb_actor(noise_scale=0.04 + 0.02 * (crazy_level - 3))
                        lr = min(1.0e-3, max(lr, 4e-4))
                        for pg in optimizer.param_groups:
                            pg["lr"] = lr
                    print(
                        f"  >>> [NO PROGRESS -> ESCALATING TO CRAZY LEVEL {crazy_level}/{max_crazy}] "
                        f"crazy_std={1.0 + 0.35 * crazy_level:.2f}x, burst_p={0.002 + 0.012 * crazy_level:.3f}/tick, "
                        f"ent={args.ent_coef * (1.0 + 2.0 * crazy_level):.4f}, grid={grid.num_filled()}/{grid.cap}",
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
                "birth_top1_h": round(birth_top1_h, 4),
                "birth_mean_h": round(birth_mean_h, 4),
                "frontier_best_h": round(frontier_best_h, 4),
                "birth_best_highest": round(birth_best_hi, 4),
                "birth_best_top": round(birth_best_top, 4),
                "birth_best_com": round(birth_best_com, 4),
                "crazy_level": crazy_level,
                "std": round(float(ac.log_std.exp().mean().item()), 3),
                "grid_filled": grid.num_filled(),
                "lr": lr,
            }
            history.append(rec)
            print(
                f"upd {upd:4d}/{total_updates} ({steps_done/1e6:5.1f}M, {sps/1e3:5.1f}k/s) | "
                f"0-TP {args.metric}_z: best={birth_best_h:.3f}m top1%={birth_top1_h:.3f}m calm_mean={birth_mean_h:.3f}m (front={frontier_best_h:.3f}m) | "
                f"all(hi={birth_best_hi:.2f} head={birth_best_top:.2f} com={birth_best_com:.2f}) | "
                f"CRAZY=L{crazy_level} std={rec['std']:.2f} grid={grid.num_filled()}/{grid.cap} clips={len(clips)}",
                flush=True,
            )

    # Evaluate BOTH final policy and best-calm-mean checkpoint deterministically from flat Birth #0!
    det_final = eval_deterministic_rollout(args.robot, args.metric, ac, ep_len, args.action_smoothing, geom_calc, device)
    ac_best = SimpleActorCritic(in_dim, env.act_dim, hidden=args.hidden).to(device)
    ac_best.load_state_dict(best_ac_state)
    det_best = eval_deterministic_rollout(args.robot, args.metric, ac_best, ep_len, args.action_smoothing, geom_calc, device)
    det = det_best if det_best["peak_h"] >= det_final["peak_h"] else det_final
    save_state = best_ac_state if det_best["peak_h"] >= det_final["peak_h"] else ac.state_dict()

    clips.append(
        {
            "qpos": det["qpos"],
            "peak_idx": det["peak_idx"],
            "steps": steps_offset + total_updates * N * H + 1,
            "category": "final_deterministic",
            "title": f"FINAL Deterministic Policy: {args.metric}_z = {det['peak_h']:.3f}m",
            "subtitle": f"CPU 0-TP Birth#0 | high={det['best_highest']:.2f}m head={det['best_top']:.2f}m com={det['best_com']:.2f}m maxSpd={det['max_spd']:.2f}m/s",
        }
    )

    torch.save(
        {
            "algo": "crazy_climb_poc_v2",
            "robot": args.robot,
            "metric": args.metric,
            "action_smoothing": args.action_smoothing,
            "steps": steps_offset + total_updates * N * H,
            "ac_state": save_state,
            "birth_best_h": birth_best_h,
            "frontier_best_h": frontier_best_h,
            "det_eval": {k: v for k, v in det.items() if k != "qpos"},
            "history": history,
        },
        out_dir / "latest.pt",
    )
    save_playable_highlights(highlights_path, args.robot, clips)
    render_showcase(args.robot, clips, history, args.metric, geom_calc, out_dir)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "robot": args.robot,
                "metric": args.metric,
                "action_smoothing": args.action_smoothing,
                "steps": steps_offset + total_updates * N * H,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "birth_best_h": round(birth_best_h, 4),
                "birth_best_highest": round(birth_best_hi, 4),
                "birth_best_top": round(birth_best_top, 4),
                "birth_best_com": round(birth_best_com, 4),
                "frontier_best_h": round(frontier_best_h, 4),
                "det_peak_h": round(det["peak_h"], 4),
                "det_best_highest": round(det["best_highest"], 4),
                "det_best_top": round(det["best_top"], 4),
                "det_best_com": round(det["best_com"], 4),
                "det_max_spd": round(det["max_spd"], 3),
                "best_calm_mean_h": round(best_calm_score, 4),
                "clips_saved": len(clips),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\nDONE! Results for {args.robot} (metric={args.metric}, alpha={args.action_smoothing}):\n"
        f"  0-Teleport Birth#0 Peak  = {birth_best_h:.3f} m | Highest={birth_best_hi:.3f} m | Head={birth_best_top:.3f} m | CoM={birth_best_com:.3f} m\n"
        f"  Frontier-Launch Peak     = {frontier_best_h:.3f} m\n"
        f"  Deterministic Policy     = {det['peak_h']:.3f} m | Highest={det['best_highest']:.3f} m | Head={det['best_top']:.3f} m | CoM={det['best_com']:.3f} m | maxSpd={det['max_spd']:.2f} m/s\n"
        f"  Saved {len(clips)} 3D clips -> {highlights_path}\n"
        f"  Saved plots & filmstrip -> {out_dir}/curves.png, {out_dir}/showcase_filmstrip.png",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simple Escalating-Craziness GPU-PPO: Reach the Highest Possible Point")
    p.add_argument("--robot", choices=["humanoid_neck", "humanoid_open", "humanoid", "snake", "rover"], default="humanoid_neck")
    p.add_argument("--metric", choices=["highest", "top", "com"], default="highest", help="highest=exact top surface of ANY geom, top=head, com=center of mass")
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--ep-len", type=int, default=250, help="Episode length in ticks (250 = 10s)")
    p.add_argument("--total-steps", type=int, default=80_000_000)
    p.add_argument("--minibatch-size", type=int, default=65536)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.004)
    p.add_argument("--patience", type=int, default=14, help="Updates without Birth-#0 progress before escalating craziness")
    p.add_argument("--action-smoothing", type=float, default=1.0, help="1.0=full unsmoothed actuator authority (0.35=wrapper filter)")
    p.add_argument("--no-frontier-launch", dest="frontier_launch", action="store_false", help="Disable Diverse Frontier-Launch worlds")
    p.set_defaults(frontier_launch=True)
    p.add_argument("--resume", type=str, default=None, help="Resume from a previous latest.pt")
    p.add_argument("--save-dir", type=str, default="checkpoints_crazy_highest")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
