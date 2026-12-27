"""Off-Policy SAC + METRA (Metric-Aware Abstraction) Unsupervised Skill Discovery.

100% general (no task rewards, no robot-specific shaping). Learns a 1-Lipschitz
state embedding phi(s) in R^d and a skill-conditioned policy pi(a | s, z) that
maximizes directional progress (phi(s_{t+1}) - phi(s_t)) . z minus gentle pain.

Why this avoids getting stuck on the ground:
  - Lying still yields 0 progress in phi-space.
  - Under the 1-Lipschitz constraint ||phi(s') - phi(s)|| <= 1, maximizing
    cumulative progress over an episode forces each skill z to discover large,
    sustained, macroscopically distinct motions (rolling, pushing up, crawling,
    spinning, standing, locomotion in different directions).
"""

from __future__ import annotations

import argparse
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
# METRA 1-Lipschitz Representation phi(s)
# ----------------------------------------------------------------------

class PhiNetwork(nn.Module):
    """State embedding phi(s) -> R^skill_dim trained with dual 1-Lipschitz constraint."""

    def __init__(self, obs_dim: int, skill_dim: int = 6, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, skill_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# ----------------------------------------------------------------------
# Off-Policy SAC Networks (Skill-Conditioned)
# ----------------------------------------------------------------------

class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, skill_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + skill_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mean = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([obs, z], dim=-1))
        mean = self.mean(h)
        log_std = self.log_std(h).clamp(-5.0, 2.0)
        return mean, log_std

    def sample(
        self, obs: torch.Tensor, z: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs, z)
        if deterministic:
            return torch.tanh(mean), torch.zeros(obs.shape[0], device=obs.device)
        std = log_std.exp()
        dist = Normal(mean, std)
        u = dist.rsample()
        a = torch.tanh(u)
        # Tanh Jacobian correction
        logp = dist.log_prob(u).sum(-1) - torch.log(1.0 - a.pow(2) + 1e-6).sum(-1)
        return a, logp


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, skill_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        in_dim = obs_dim + skill_dim + act_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, z: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, z, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


# ----------------------------------------------------------------------
# Fast Flat Off-Policy Replay Buffer
# ----------------------------------------------------------------------

class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, skill_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.xy = np.zeros((capacity, 2), dtype=np.float32)
        self.next_xy = np.zeros((capacity, 2), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.z = np.zeros((capacity, skill_dim), dtype=np.float32)
        self.pain = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        xy: np.ndarray,
        next_xy: np.ndarray,
        act: np.ndarray,
        z: np.ndarray,
        pain: np.ndarray,
        done: np.ndarray,
    ) -> None:
        n = obs.shape[0]
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.xy[idx] = xy
        self.next_xy[idx] = next_xy
        self.act[idx] = act
        self.z[idx] = z
        self.pain[idx] = pain
        self.done[idx] = done
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.next_obs[idx],
            self.xy[idx],
            self.next_xy[idx],
            self.act[idx],
            self.z[idx],
            self.pain[idx],
            self.done[idx],
        )


def sample_unit_skills(n: int, skill_dim: int) -> np.ndarray:
    z = np.random.randn(n, skill_dim).astype(np.float32)
    z /= np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8
    return z


def make_canonical_skills(skill_dim: int) -> np.ndarray:
    """2 * skill_dim canonical basis directions (+e_i, -e_i) for clean inspection in watch.py."""
    eye = np.eye(skill_dim, dtype=np.float32)
    return np.concatenate([eye, -eye], axis=0)


def save_plots(history: dict[str, list[float]], out_path: Path) -> None:
    if not history["step"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    steps = np.array(history["step"]) / 1000.0

    axes[0, 0].plot(steps, history["pain"], color="#d9534f")
    axes[0, 0].set_title("Mean Pain / Episode")
    axes[0, 0].set_xlabel("Env Steps (k)")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, history["metra_rew"], color="#337ab7")
    axes[0, 1].set_title("Mean METRA Skill Progress")
    axes[0, 1].set_xlabel("Env Steps (k)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, history["dist"], color="#5cb85c")
    axes[1, 0].set_title("Travel Distance (m) / Toy Play")
    axes[1, 0].set_xlabel("Env Steps (k)")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(steps, history["head_z"], color="#f0ad4e")
    axes[1, 1].set_title("Max Head Height (m)")
    axes[1, 1].set_xlabel("Env Steps (k)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main SAC + METRA Loop
# ----------------------------------------------------------------------

def train_metra(args: argparse.Namespace) -> None:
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
    skill_dim = args.skill_dim

    phi = PhiNetwork(obs_dim + 2, skill_dim=skill_dim, hidden=args.hidden).to(device)
    actor = SquashedGaussianActor(obs_dim, skill_dim, act_dim, hidden=args.hidden).to(device)
    critic = TwinQCritic(obs_dim, skill_dim, act_dim, hidden=args.hidden).to(device)
    critic_target = TwinQCritic(obs_dim, skill_dim, act_dim, hidden=args.hidden).to(device)
    critic_target.load_state_dict(critic.state_dict())

    # Learnable dual Lagrange multiplier for 1-Lipschitz constraint ||phi(s') - phi(s)|| <= 1
    log_dual_lam = torch.tensor(np.log(30.0), dtype=torch.float32, device=device, requires_grad=True)
    # Learnable SAC entropy temperature alpha
    target_entropy = -float(act_dim) * 0.7
    log_alpha = torch.tensor(np.log(0.2), dtype=torch.float32, device=device, requires_grad=True)

    phi_opt = torch.optim.Adam(phi.parameters(), lr=args.lr)
    lam_opt = torch.optim.Adam([log_dual_lam], lr=1e-3)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.lr)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    replay = ReplayBuffer(args.buffer_size, obs_dim, act_dim, skill_dim)

    global_step = 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if ckpt.get("algo") == "metra" and ckpt.get("skill_dim") == skill_dim:
            actor.load_state_dict(ckpt["actor"])
            phi.load_state_dict(ckpt["phi"])
            if "critic" in ckpt:
                critic.load_state_dict(ckpt["critic"])
                critic_target.load_state_dict(ckpt["critic"])
            obs_rms.load_state_dict(ckpt["obs_rms"])
            global_step = int(ckpt.get("step", 0))
            print(f"Resumed METRA from {args.resume} at step {global_step:,}")
        else:
            print(f"Warning: {args.resume} incompatible with current skill_dim={skill_dim}; starting fresh.")

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = envs.reset(seed=args.seed)
    obs_rms.update(obs)
    cur_xy = np.zeros((args.num_envs, 2), dtype=np.float32)
    # Each env commits to a continuous unit skill z for the entire episode
    cur_z = sample_unit_skills(args.num_envs, skill_dim)

    ep_qpos = [[] for _ in range(args.num_envs)]
    ep_metrics_buf: deque[dict[str, float]] = deque(maxlen=64)
    highlights: list[dict] = []
    history: dict[str, list[float]] = {"step": [], "pain": [], "metra_rew": [], "dist": [], "head_z": []}

    last_log_step = global_step
    last_save_step = global_step
    target_total_steps = global_step + args.total_steps
    next_milestone = (global_step + args.milestone_steps) if args.milestone_steps > 0 else 0
    start_time = time.time()
    last_metra_rew = 0.0
    last_lip_norm = 0.0

    print(
        f"Starting SAC+METRA ({args.robot}) | skill_dim={skill_dim} ({2*skill_dim} canonical skills) | "
        f"envs={args.num_envs} | pain_coef={args.pain_coef} | target_step={target_total_steps:,}"
    )

    while global_step < target_total_steps:
        # 1. Step parallel environments
        if replay.size < args.warmup_steps:
            act_np = np.random.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
        else:
            obs_n = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
            z_t = torch.as_tensor(cur_z, dtype=torch.float32, device=device)
            with torch.no_grad():
                act_t, _ = actor.sample(obs_n, z_t, deterministic=False)
            act_np = act_t.cpu().numpy()

        next_obs, rew_ext, terminated, truncated, infos = envs.step(act_np)
        done = np.logical_or(terminated, truncated)
        pain_np = (-rew_ext).astype(np.float32)
        obs_rms.update(next_obs)
        next_xy = np.asarray(infos.get("rover_xy", cur_xy), dtype=np.float32)

        # Store non-reset transitions (when done=True, Gymnasium auto-resets next_obs; mask it)
        valid = ~done
        if np.any(valid):
            replay.add_batch(
                obs[valid],
                next_obs[valid],
                cur_xy[valid],
                next_xy[valid],
                act_np[valid],
                cur_z[valid],
                pain_np[valid],
                terminated[valid].astype(np.float32),
            )

        qpos_batch = infos.get("qpos", None)
        if qpos_batch is not None:
            for i in range(args.num_envs):
                ep_qpos[i].append(np.asarray(qpos_batch[i], dtype=np.float32))

        completed: dict[int, dict[str, float]] = {}
        if "episode_metrics" in infos:
            ep_mask = infos.get("_episode_metrics", None)
            ep_arr = infos["episode_metrics"]
            if isinstance(ep_arr, dict) and ep_mask is not None:
                for idx, flag in enumerate(ep_mask):
                    if flag:
                        completed[idx] = {k: float(v[idx]) for k, v in ep_arr.items()}
            elif not isinstance(ep_arr, dict):
                for idx, item in enumerate(ep_arr):
                    if item is not None and (ep_mask is None or ep_mask[idx]):
                        completed[idx] = item

        for i in range(args.num_envs):
            if done[i]:
                if i in completed:
                    m = completed[i]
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
                ep_qpos[i] = []
                cur_z[i] = sample_unit_skills(1, skill_dim)[0]
                cur_xy[i] = 0.0
            else:
                cur_xy[i] = next_xy[i]

        obs = next_obs
        global_step += args.num_envs

        # 2. Off-policy METRA phi + SAC updates
        if replay.size >= max(args.warmup_steps, args.batch_size):
            for _ in range(args.grad_steps):
                b_o, b_no, b_xy, b_nxy, b_a, b_z, b_p, b_d = replay.sample(args.batch_size)
                o_t = torch.as_tensor(obs_rms.normalize(b_o), dtype=torch.float32, device=device)
                no_t = torch.as_tensor(obs_rms.normalize(b_no), dtype=torch.float32, device=device)
                # Weight world displacement (xy) strongly relative to 86-D joint obs so phi
                # discovers macroscopic locomotion & posture changes instead of static limb poses
                xy_t = torch.as_tensor(b_xy * 4.0, dtype=torch.float32, device=device)
                nxy_t = torch.as_tensor(b_nxy * 4.0, dtype=torch.float32, device=device)
                phi_in_s = torch.cat([0.25 * o_t, xy_t], dim=-1)
                phi_in_ns = torch.cat([0.25 * no_t, nxy_t], dim=-1)
                a_t = torch.as_tensor(b_a, dtype=torch.float32, device=device)
                z_t = torch.as_tensor(b_z, dtype=torch.float32, device=device)
                p_t = torch.as_tensor(b_p, dtype=torch.float32, device=device)
                d_t = torch.as_tensor(b_d, dtype=torch.float32, device=device)

                # (a) Update METRA 1-Lipschitz representation phi(s, xy)
                phi_s = phi(phi_in_s)
                phi_ns = phi(phi_in_ns)
                delta_phi = phi_ns - phi_s
                ip = (delta_phi * z_t).sum(dim=-1)  # directional progress
                sq_dist = delta_phi.pow(2).sum(dim=-1)
                eps_slack = 1e-3
                cst_violation = torch.clamp(1.0 - sq_dist, max=eps_slack)  # <= 0 when ||dphi|| > 1
                lam = log_dual_lam.exp().clamp(max=1e4)
                phi_loss = -(ip + lam.detach() * cst_violation).mean()

                phi_opt.zero_grad()
                phi_loss.backward()
                nn.utils.clip_grad_norm_(phi.parameters(), 5.0)
                phi_opt.step()

                # Update dual Lagrange multiplier lam
                lam_loss = (log_dual_lam.exp() * cst_violation.detach()).mean()
                lam_opt.zero_grad()
                lam_loss.backward()
                lam_opt.step()

                # (b) Compute METRA intrinsic reward - gentle pain penalty
                with torch.no_grad():
                    metra_r = ((phi(phi_in_ns) - phi(phi_in_s)) * z_t).sum(dim=-1)
                    r_total = 5.0 * metra_r - args.pain_coef * torch.log1p(p_t)
                    last_metra_rew = float(metra_r.mean().item())
                    last_lip_norm = float(torch.sqrt(sq_dist + 1e-8).mean().item())

                    next_a, next_logp = actor.sample(no_t, z_t)
                    tq1, tq2 = critic_target(no_t, z_t, next_a)
                    alpha = log_alpha.exp()
                    target_q = r_total + args.gamma * (1.0 - d_t) * (torch.min(tq1, tq2) - alpha * next_logp)

                # (c) Update Twin Q Critics
                q1, q2 = critic(o_t, z_t, a_t)
                critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                critic_opt.step()

                # (d) Update Skill-Conditioned Actor + SAC temperature
                new_a, new_logp = actor.sample(o_t, z_t)
                q1_new, q2_new = critic(o_t, z_t, new_a)
                alpha = log_alpha.exp().detach()
                actor_loss = (alpha * new_logp - torch.min(q1_new, q2_new)).mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                actor_opt.step()

                alpha_loss = -(log_alpha * (new_logp.detach() + target_entropy)).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()

                # Soft target update
                with torch.no_grad():
                    for p_src, p_tgt in zip(critic.parameters(), critic_target.parameters()):
                        p_tgt.data.mul_(1.0 - args.tau).add_(p_src.data, alpha=args.tau)

        # 3. Logging
        if global_step - last_log_step >= args.log_every_steps or global_step >= target_total_steps:
            last_log_step = global_step
            sps = int((global_step - (target_total_steps - args.total_steps)) / max(1e-6, time.time() - start_time))
            if ep_metrics_buf:
                mean_pain = float(np.mean([m["ep_pain"] for m in ep_metrics_buf]))
                if args.robot == "humanoid_open":
                    mean_hz = float(np.mean([m["max_head_z"] for m in ep_metrics_buf]))
                    mean_dist = float(np.mean([m["travel_dist"] for m in ep_metrics_buf]))
                    mean_spd = float(np.mean([m["max_speed"] for m in ep_metrics_buf]))
                    mean_roll = 100.0 * float(np.mean([m["rolled_over"] for m in ep_metrics_buf]))
                    mean_air = float(np.mean([m["air_steps"] for m in ep_metrics_buf]))
                    extra = (
                        f"headZ {mean_hz:.2f}m | dist {mean_dist:.2f}m | "
                        f"spd {mean_spd:.2f}m/s | roll {mean_roll:3.0f}% | air {mean_air:.1f}"
                    )
                else:
                    mean_hz = 0.0
                    mean_dist = float(np.mean([m["ep_toy_interactions"] for m in ep_metrics_buf]))
                    mean_ball = float(np.mean([m["ball_disp"] for m in ep_metrics_buf]))
                    extra = f"toys {mean_dist:5.1f} | ball {mean_ball:.2f}m"
            else:
                mean_pain = mean_hz = mean_dist = 0.0
                extra = "(warming up...)"

            print(
                f"step {global_step:7d}/{args.total_steps} | sps {sps:4d} | pain {mean_pain:6.1f} | "
                f"metra {last_metra_rew:+.3f} (||dphi|| {last_lip_norm:.2f}) | {extra}"
            )
            history["step"].append(float(global_step))
            history["pain"].append(mean_pain)
            history["metra_rew"].append(last_metra_rew)
            history["dist"].append(mean_dist)
            history["head_z"].append(mean_hz)

        # 4. Save checkpoints & highlights
        def _build_ckpt() -> dict:
            return {
                "algo": "metra",
                "step": global_step,
                "robot": args.robot,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "skill_dim": skill_dim,
                "hidden": args.hidden,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "phi": phi.state_dict(),
                "obs_rms": obs_rms.state_dict(),
                "canonical_skills": make_canonical_skills(skill_dim),
            }

        if global_step - last_save_step >= args.save_every_steps or global_step >= target_total_steps:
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
    print(f"Done! Saved METRA checkpoints, highlights ({len(highlights)} clips), and plots to {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAC + METRA Unsupervised Skill Discovery.")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "rover"], default="humanoid_open")
    p.add_argument("--total-steps", type=int, default=300_000)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--skill-dim", type=int, default=4, help="Latent skill dimension (gives 2*d canonical skills)")
    p.add_argument("--resume", type=str, default=None, help="Path to existing METRA checkpoint to continue training")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--pain-coef", type=float, default=0.03, help="Gentle log-pain weight so it avoids slams without freezing")
    p.add_argument("--buffer-size", type=int, default=500_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--warmup-steps", type=int, default=5_000)
    p.add_argument("--grad-steps", type=int, default=2, help="SAC+METRA gradient steps per vector env step")
    p.add_argument("--log-every-steps", type=int, default=10_000)
    p.add_argument("--save-every-steps", type=int, default=50_000)
    p.add_argument("--milestone-steps", type=int, default=100_000)
    p.add_argument("--num-highlights", type=int, default=8)
    p.add_argument("--save-dir", type=str, default="checkpoints_metra")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_metra(parse_args())
