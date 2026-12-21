"""GPU-Accelerated DP Option-Value (Empowerment) + BALD Curiosity + Frontier Archive.

Runs 1,024+ parallel 16-DOF humanoids 100% on NVIDIA CUDA via MJWarp (`gpu_env.py`)
and PyTorch zero-copy tensors.

Design (100% general, zero task rewards, pain-only external signal):
  Phase 1: Batched K-model world-model ensemble with frozen Randomized Priors
           + pain predictor -> estimates 1-step controllable options I(A; S' | s)
           (spread of safe reachable next states minus epistemic uncertainty).
  Phase 2: Recursive DP Option-Value backup V_opt(s) via GPU-batched PPO:
           r_t = w_emp * I_norm(A; S' | s') + w_bald * Disagree_norm(s, a) - w_pain * log1p(pain)
  Phase 3: Frontier Archive (Go-Explore rung-by-rung climbing): stores top-V_opt
           discovered (qpos, qvel) states on GPU; 40% of resets branch from
           high-V_opt frontiers while 60% always start flat on the back.
  Phase 4: Checkpoints (compatible with watch.py), --resume, supine-only metrics,
           milestone checkpoints, highlights.npz, and training_curves.png.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_env import HumanoidOpenGpuEnv
from train import ActorCritic, EnsembleLinear, RunningMeanStd, highlight_score, save_highlights


# ----------------------------------------------------------------------
# Phase 1: Batched World-Model Ensemble + 1-Step Controllable Options
# ----------------------------------------------------------------------

class GpuWorldModelEnsemble(nn.Module):
    """K-model forward dynamics + pain predictor with frozen Randomized Priors."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_models: int = 5,
        hidden: int = 256,
        prior_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_models = num_models
        self.prior_scale = prior_scale
        in_dim = obs_dim + act_dim
        out_dim = obs_dim + 1  # [delta_obs_norm (obs_dim), log1p_pain (1)]

        self.net = nn.Sequential(
            EnsembleLinear(num_models, in_dim, hidden),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden, hidden),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden, out_dim),
        )
        self.frozen_prior = nn.Sequential(
            EnsembleLinear(num_models, in_dim, hidden // 2),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden // 2, out_dim),
        )
        for p in self.frozen_prior.parameters():
            p.requires_grad = False

        # Fixed diverse probe actions (M=16) on GPU for low-variance 1-step option estimation
        rng = np.random.default_rng(12345)
        probes = rng.uniform(-1.0, 1.0, size=(16, act_dim)).astype(np.float32)
        # Include neutral (0) and full-extremes
        probes[0] = 0.0
        probes[1] = 0.85
        probes[2] = -0.85
        self.register_buffer("probe_actions", torch.as_tensor(probes))

    def predict(self, obs_norm: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict (delta_obs (K, B, D), log1p_pain (K, B)) for all K models."""
        x = torch.cat([obs_norm, act], dim=-1)
        x_ens = x.unsqueeze(0).expand(self.num_models, -1, -1)
        out = self.net(x_ens)
        with torch.no_grad():
            prior_out = self.frozen_prior(x_ens)
        out = out + self.prior_scale * prior_out
        delta_obs = out[..., :-1]
        log_pain = F.softplus(out[..., -1])
        return delta_obs, log_pain

    @torch.no_grad()
    def disagreement(self, obs_norm: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Epistemic disagreement (mean std across K models) -> (B,)."""
        delta_obs, _ = self.predict(obs_norm, act)
        return delta_obs.std(dim=0, unbiased=False).mean(dim=-1)

    @torch.no_grad()
    def one_step_options(self, obs_norm: torch.Tensor) -> torch.Tensor:
        """Estimate 1-step safe controllable options I(A; S' | s) -> (B,).

        Samples M=16 diverse actions at state s, predicts their next-state deltas
        and pains via the K-model ensemble, weights by safety exp(-0.4 * pain),
        and computes controllable next-state dispersion minus epistemic uncertainty.
        """
        B, D = obs_norm.shape
        M = self.probe_actions.shape[0]
        obs_rep = obs_norm.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        act_rep = self.probe_actions.unsqueeze(0).expand(B, M, self.act_dim).reshape(B * M, self.act_dim)

        delta_k, log_pain_k = self.predict(obs_rep, act_rep)  # (K, B*M, D), (K, B*M)
        delta_k = delta_k.reshape(self.num_models, B, M, D)
        log_pain_k = log_pain_k.reshape(self.num_models, B, M)

        # Mean predicted next-state delta across ensemble: (B, M, D)
        mean_delta = delta_k.mean(dim=0)
        # Epistemic uncertainty per probe action: (B, M)
        epistemic_unc = delta_k.std(dim=0, unbiased=False).mean(dim=-1)

        # Safety weight per probe action: penalize actions predicted to hurt
        pred_pain = torch.expm1(log_pain_k.mean(dim=0).clamp(max=4.0))
        safe_w = torch.exp(-0.35 * pred_pain)  # (B, M) in (0, 1]
        w_sum = safe_w.sum(dim=1, keepdim=True) + 1e-6
        w_norm = safe_w / w_sum  # (B, M)

        # Safe weighted dispersion across the M reachable next states
        w_mean = (w_norm.unsqueeze(-1) * mean_delta).sum(dim=1, keepdim=True)  # (B, 1, D)
        w_var = (w_norm.unsqueeze(-1) * (mean_delta - w_mean).pow(2)).sum(dim=1)  # (B, D)
        # Log-spread (sublinear, resistant to single-dim spikes)
        total_spread = torch.log1p(torch.sqrt(w_var + 1e-6)).mean(dim=-1)  # (B,)

        # Subtract epistemic uncertainty (unpredictable tumbling != controllable options)
        mean_unc = (w_norm * epistemic_unc).sum(dim=1)
        # Scale by fraction of safe options available
        safe_frac = safe_w.mean(dim=1)
        return torch.clamp(safe_frac * total_spread - 0.5 * mean_unc, min=0.0)

    def loss(
        self,
        obs_norm: torch.Tensor,
        act: torch.Tensor,
        next_obs_norm: torch.Tensor,
        pain: torch.Tensor,
        valid_mask: torch.Tensor,
        bootstrap_prob: float = 0.8,
    ) -> tuple[torch.Tensor, float, float]:
        target_delta = (next_obs_norm - obs_norm).unsqueeze(0)  # (1, B, D)
        target_lp = torch.log1p(torch.clamp(pain, min=0.0)).unsqueeze(0)  # (1, B)

        pred_delta, pred_lp = self.predict(obs_norm, act)
        sq_dyn = (pred_delta - target_delta).pow(2).mean(dim=-1)  # (K, B)
        sq_pain = (pred_lp - target_lp).pow(2)  # (K, B)

        boot = (torch.rand_like(sq_dyn) < bootstrap_prob).float()
        mask = boot * valid_mask.unsqueeze(0)
        denom = torch.clamp(mask.sum(), min=1.0)
        loss = ((sq_dyn + 1.5 * sq_pain) * mask).sum() / denom

        with torch.no_grad():
            wm_mse = float(
                ((pred_delta.mean(dim=0) - target_delta.squeeze(0)).pow(2).mean(dim=-1) * valid_mask).sum()
                / torch.clamp(valid_mask.sum(), min=1.0)
            )
            p_mse = float(
                ((pred_lp.mean(dim=0) - target_lp.squeeze(0)).pow(2) * valid_mask).sum()
                / torch.clamp(valid_mask.sum(), min=1.0)
            )
        return loss, wm_mse, p_mse


# ----------------------------------------------------------------------
# Phase 3: GPU Frontier Archive (Go-Explore Rung-by-Rung Climbing)
# ----------------------------------------------------------------------

class FrontierArchive:
    """Stores top-V_opt discovered (qpos, qvel) states on GPU for Return-Then-Explore."""

    def __init__(self, capacity: int, nq: int, nv: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.qpos = torch.zeros(capacity, nq, dtype=torch.float32, device=device)
        self.qvel = torch.zeros(capacity, nv, dtype=torch.float32, device=device)
        self.scores = torch.full((capacity,), -1e9, dtype=torch.float32, device=device)
        self.size = 0

    @torch.no_grad()
    def update(self, qpos_batch: torch.Tensor, qvel_batch: torch.Tensor, scores_batch: torch.Tensor) -> None:
        """Keep top-capacity states ranked purely by learned DP Option-Value V_opt."""
        # Take top-16 candidates from the current batch
        k = min(16, qpos_batch.shape[0])
        top_scores, top_idx = torch.topk(scores_batch, k=k)
        cand_q = qpos_batch[top_idx]
        cand_v = qvel_batch[top_idx]

        if self.size < self.capacity:
            n_add = min(k, self.capacity - self.size)
            self.qpos[self.size : self.size + n_add] = cand_q[:n_add]
            self.qvel[self.size : self.size + n_add] = cand_v[:n_add]
            self.scores[self.size : self.size + n_add] = top_scores[:n_add]
            self.size += n_add
            return

        # Replace lowest-scoring archived states if new candidates beat them
        all_scores = torch.cat([self.scores, top_scores], dim=0)
        all_q = torch.cat([self.qpos, cand_q], dim=0)
        all_v = torch.cat([self.qvel, cand_v], dim=0)
        best_scores, best_idx = torch.topk(all_scores, k=self.capacity)
        self.scores.copy_(best_scores)
        self.qpos.copy_(all_q[best_idx])
        self.qvel.copy_(all_v[best_idx])

    @torch.no_grad()
    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (n,), device=self.device)
        return self.qpos[idx], self.qvel[idx]


# ----------------------------------------------------------------------
# Phase 1 Verification Gate: Does 1-Step Option Value Rank Postures?
# ----------------------------------------------------------------------

@torch.no_grad()
def verify_posture_options(env: HumanoidOpenGpuEnv, wm: GpuWorldModelEnsemble, obs_rms: RunningMeanStd) -> dict[str, float]:
    """Evaluate learned 1-step options I(A; S'|s) on 4 canonical postures (zero task rewards!)."""
    device = env.device
    # Save current world 0..3 state
    saved_q = env.qpos[:4].clone()
    saved_v = env.qvel[:4].clone()
    saved_a = env.smoothed_action[:4].clone()

    # 0: Supine (lying on back), 1: Prone (belly), 2: Kneeling/crouched, 3: Standing
    q_postures = env._home_qpos.unsqueeze(0).repeat(4, 1)
    # 0: supine (already _home_qpos)
    # 1: prone (rotate +90 deg around Y so front faces floor, z=0.10)
    q_postures[1, 2] = 0.10
    q_postures[1, 3:7] = torch.tensor([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0], device=device)
    # 2: kneeling/propped (upright torso, bent knees, z=0.38)
    q_postures[2, 2] = 0.38
    q_postures[2, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
    # 3: standing upright (z=0.62, identity quat)
    q_postures[3, 2] = 0.62
    q_postures[3, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)

    env.qpos[:4] = q_postures
    env.qvel[:4] = 0.0
    env.smoothed_action[:4] = env._neutral_action
    import mujoco_warp as mjw
    mjw.forward(env.mjw_model, env.mjw_data)

    obs4 = env._get_obs()[:4]
    obs4_n = torch.as_tensor(obs_rms.normalize(obs4.cpu().numpy()), dtype=torch.float32, device=device)
    opts = wm.one_step_options(obs4_n).cpu().numpy()

    # Restore worlds 0..3
    env.qpos[:4] = saved_q
    env.qvel[:4] = saved_v
    env.smoothed_action[:4] = saved_a
    mjw.forward(env.mjw_model, env.mjw_data)

    return {
        "supine": float(opts[0]),
        "prone": float(opts[1]),
        "kneeling": float(opts[2]),
        "standing": float(opts[3]),
    }


def save_plots(history: dict[str, list[float]], out_path: Path) -> None:
    if not history["step"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    steps = np.array(history["step"]) / 1e6

    axes[0, 0].plot(steps, history["pain"], color="#d9534f")
    axes[0, 0].set_title("Mean Pain / Supine Episode")
    axes[0, 0].set_xlabel("Env Steps (M)")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, history["emp"], color="#2ecc71", label="1-Step Options")
    ax2 = axes[0, 1].twinx()
    ax2.plot(steps, history["bald"], color="#337ab7", linestyle="--", alpha=0.8, label="BALD")
    ax2.set_ylabel("BALD", color="#337ab7")
    axes[0, 1].set_title("Learned 1-Step Options & BALD")
    axes[0, 1].set_xlabel("Env Steps (M)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, history["head_z"], color="#f0ad4e")
    axes[1, 0].set_title("Max Head Height from Supine (m)")
    axes[1, 0].set_xlabel("Env Steps (M)")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(steps, history["dist"], color="#9b59b6")
    axes[1, 1].set_title("Travel Distance from Supine (m)")
    axes[1, 1].set_xlabel("Env Steps (M)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main GPU Training Loop
# ----------------------------------------------------------------------

def train_empowerment_dp(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")

    env = HumanoidOpenGpuEnv(
        num_envs=args.num_envs,
        max_steps=args.max_steps,
        frame_skip=10,
        device="cuda:0",
    )
    obs_dim, act_dim = env.obs_dim, env.act_dim

    policy = ActorCritic(obs_dim, act_dim, hidden=args.hidden).to(device)
    wm = GpuWorldModelEnsemble(
        obs_dim, act_dim, num_models=args.ensemble_size, hidden=args.hidden
    ).to(device)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    wm_opt = torch.optim.Adam(wm.parameters(), lr=args.wm_lr, eps=1e-5)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    emp_rms = RunningMeanStd(shape=())
    bald_rms = RunningMeanStd(shape=())
    archive = FrontierArchive(args.archive_size, env.nq, env.nv, device)

    global_step = 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        if "wm" in ckpt and ckpt["wm"] is not None:
            wm.load_state_dict(ckpt["wm"])
        obs_rms.load_state_dict(ckpt["obs_rms"])
        global_step = int(ckpt.get("step", 0))
        print(f"Resumed GPU DP-Empowerment from {args.resume} at step {global_step:,}")

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs = env.reset_all()
    obs_rms.update(obs.cpu().numpy())

    # Warmup obs stats briefly
    for _ in range(5):
        rand_a = torch.empty(args.num_envs, act_dim, device=device).uniform_(-1.0, 1.0)
        obs, _, _, _ = env.step(rand_a)
        obs_rms.update(obs.cpu().numpy())
    obs = env.reset_all()

    T = args.rollout_steps
    N = args.num_envs
    batch_size = T * N
    num_updates = max(1, args.total_steps // batch_size)

    # Buffers on GPU
    obs_buf = torch.zeros(T, N, obs_dim, device=device)
    next_obs_buf = torch.zeros(T, N, obs_dim, device=device)
    act_buf = torch.zeros(T, N, act_dim, device=device)
    logp_buf = torch.zeros(T, N, device=device)
    pain_buf = torch.zeros(T, N, device=device)
    emp_buf = torch.zeros(T, N, device=device)
    bald_buf = torch.zeros(T, N, device=device)
    done_buf = torch.zeros(T, N, device=device)
    val_buf = torch.zeros(T, N, device=device)

    supine_metrics: deque[dict[str, float]] = deque(maxlen=256)
    highlights: list[dict] = []
    w0_qpos_buf: list[np.ndarray] = []
    history: dict[str, list[float]] = {"step": [], "pain": [], "emp": [], "bald": [], "head_z": [], "dist": []}

    start_step = global_step
    next_milestone = (global_step + args.milestone_steps) if args.milestone_steps > 0 else 0
    start_time = time.time()

    print(
        f"Starting GPU DP-Empowerment + BALD + Frontier Archive | "
        f"nworld={N} | rollout={T} | batch={batch_size:,} | updates={num_updates} | "
        f"frontier_prob={args.frontier_prob} | w_emp={args.w_emp} w_bald={args.w_bald} w_pain={args.w_pain}"
    )

    for update in range(1, num_updates + 1):
        obs_mean_t = torch.as_tensor(obs_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.as_tensor(np.sqrt(obs_rms.var + 1e-8), dtype=torch.float32, device=device)

        for t in range(T):
            obs_n = torch.clamp((obs - obs_mean_t) / obs_std_t, -5.0, 5.0)
            obs_buf[t] = obs_n

            with torch.no_grad():
                act, logp, _, v_opt, _ = policy.get_action_and_value(obs_n)
            act_clip = torch.clamp(act, -1.0, 1.0)

            next_obs, rew_pain, done, info = env.step(act_clip)
            pain = info["pain"]
            next_obs_n = torch.clamp((next_obs - obs_mean_t) / obs_std_t, -5.0, 5.0)

            with torch.no_grad():
                emp_r = wm.one_step_options(next_obs_n)
                bald_r = wm.disagreement(obs_n, act_clip)

            act_buf[t] = act
            logp_buf[t] = logp
            pain_buf[t] = pain
            emp_buf[t] = emp_r
            bald_buf[t] = bald_r
            done_buf[t] = done.float()
            val_buf[t] = v_opt
            next_obs_buf[t] = next_obs_n

            # Record world 0 trajectory for highlights (only when world 0 started supine)
            if not bool(env.from_frontier[0].item()):
                w0_qpos_buf.append(env.qpos[0].cpu().numpy().copy())

            # Update Frontier Archive periodically with highest-V_opt safe states
            if t == T - 1 and update >= 3:
                safe_mask = pain < 1.0
                if safe_mask.any():
                    cand_scores = v_opt[safe_mask] + 0.5 * emp_r[safe_mask]
                    archive.update(env.qpos[safe_mask], env.qvel[safe_mask], cand_scores)

            # Handle completed episodes & Go-Explore Frontier resets
            if done.any():
                done_ids = torch.where(done)[0]
                # Log supine-only episodes so progress is 100% honest from-scratch!
                supine_done = done_ids[~info["from_frontier"][done_ids]]
                for idx_t in supine_done[:32]:
                    i = int(idx_t.item())
                    m = {
                        "ep_pain": float(info["ep_pain"][i].item()),
                        "max_head_z": float(info["max_head_z"][i].item()),
                        "travel_dist": float(info["travel_dist"][i].item()),
                        "max_speed": float(info["max_speed"][i].item()),
                        "rolled_over": float(info["rolled_over"][i].item()),
                        "air_steps": float(info["air_steps"][i].item()),
                    }
                    supine_metrics.append(m)
                    if i == 0 and w0_qpos_buf and args.num_highlights > 0:
                        traj = np.stack(w0_qpos_buf, axis=0)
                        sc = highlight_score(m)
                        if len(highlights) < args.num_highlights:
                            highlights.append({"score": sc, "step": global_step, "metrics": m, "qpos": traj})
                        else:
                            min_i = min(range(len(highlights)), key=lambda k: highlights[k]["score"])
                            if sc > highlights[min_i]["score"]:
                                highlights[min_i] = {"score": sc, "step": global_step, "metrics": m, "qpos": traj}
                if bool(done[0].item()):
                    w0_qpos_buf = []

                # Split resets: frontier_prob go to high-V_opt Frontier Archive, rest start supine
                if archive.size >= 16 and args.frontier_prob > 0.0:
                    use_f = torch.rand(len(done_ids), device=device) < args.frontier_prob
                    # Always keep world 0 starting supine for clean highlight recording
                    use_f = use_f & (done_ids != 0)
                    f_ids = done_ids[use_f]
                    s_ids = done_ids[~use_f]
                    if len(f_ids) > 0:
                        fq, fv = archive.sample(len(f_ids))
                        env.reset_envs(f_ids, frontier_qpos=fq, frontier_qvel=fv)
                    if len(s_ids) > 0:
                        env.reset_envs(s_ids)
                else:
                    env.reset_envs(done_ids)
                next_obs = env._get_obs()

            obs = next_obs
            global_step += N

        # Update running stats (subsample for speed)
        obs_rms.update(obs.cpu().numpy())
        emp_rms.update(emp_buf.reshape(-1).cpu().numpy()[::16])
        bald_rms.update(bald_buf.reshape(-1).cpu().numpy()[::16])

        emp_norm = emp_buf / (float(np.sqrt(emp_rms.var)) + 1e-6)
        bald_norm = bald_buf / (float(np.sqrt(bald_rms.var)) + 1e-6)

        # Combined DP Option-Value step reward
        rew_total = (
            args.w_emp * emp_norm
            + args.w_bald * bald_norm
            - args.w_pain * torch.log1p(pain_buf)
        )

        # Bootstrap V_opt and compute GAE entirely on GPU
        with torch.no_grad():
            last_obs_n = torch.clamp((obs - obs_mean_t) / obs_std_t, -5.0, 5.0)
            last_v, _ = policy.get_values(last_obs_n)

        adv = torch.zeros(T, N, device=device)
        last_gae = torch.zeros(N, device=device)
        for t in reversed(range(T)):
            non_term = 1.0 - done_buf[t]
            next_v = last_v if t == T - 1 else val_buf[t + 1]
            delta = rew_total[t] + args.gamma * next_v * non_term - val_buf[t]
            last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
            adv[t] = last_gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Flatten GPU tensors
        b_obs = obs_buf.reshape(-1, obs_dim)
        b_next_obs = next_obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1, act_dim)
        b_act_clip = torch.clamp(b_act, -1.0, 1.0)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_pain = pain_buf.reshape(-1)
        b_valid = 1.0 - done_buf.reshape(-1)

        # PPO + World Model updates on GPU
        mb_size = batch_size // args.num_minibatches
        wm_mses, p_mses = [], []
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                mb = perm[start : start + mb_size]
                _, new_logp, entropy, new_v, _ = policy.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = torch.exp(new_logp - b_logp[mb])
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()
                p_loss = pg_loss + 0.5 * v_loss - args.ent_coef * entropy.mean()

                policy_opt.zero_grad()
                p_loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                policy_opt.step()

            # Train world-model ensemble on 4 random minibatches per epoch (fast & sharp)
            for _ in range(4):
                w_idx = torch.randint(0, batch_size, (1024,), device=device)
                w_loss, wm_mse, p_mse = wm.loss(
                    b_obs[w_idx], b_act_clip[w_idx], b_next_obs[w_idx], b_pain[w_idx], b_valid[w_idx]
                )
                wm_opt.zero_grad()
                w_loss.backward()
                nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                wm_opt.step()
                wm_mses.append(wm_mse)
                p_mses.append(p_mse)

        # Logging
        if update % args.log_every == 0 or update == 1 or update == num_updates:
            sps = int((global_step - start_step) / max(1e-6, time.time() - start_time))
            mean_emp = float(emp_buf.mean().item())
            mean_bald = float(bald_buf.mean().item())
            mean_wm = float(np.mean(wm_mses))
            if supine_metrics:
                m_pain = float(np.mean([m["ep_pain"] for m in supine_metrics]))
                m_hz = float(np.mean([m["max_head_z"] for m in supine_metrics]))
                m_dist = float(np.mean([m["travel_dist"] for m in supine_metrics]))
                m_spd = float(np.mean([m["max_speed"] for m in supine_metrics]))
                m_roll = 100.0 * float(np.mean([m["rolled_over"] for m in supine_metrics]))
                m_air = float(np.mean([m["air_steps"] for m in supine_metrics]))
            else:
                m_pain = float(pain_buf.sum(dim=0).mean().item())
                m_hz = m_dist = m_spd = m_roll = m_air = 0.0

            print(
                f"upd {update:4d}/{num_updates} | step {global_step:8d} | sps {sps:6d} | "
                f"pain {m_pain:5.1f} | opt {mean_emp:.3f} | bald {mean_bald:.3f} | wm {mean_wm:.4f} | "
                f"supine: headZ {m_hz:.2f}m dist {m_dist:.2f}m spd {m_spd:.2f} roll {m_roll:3.0f}% air {m_air:.1f} | "
                f"arch {archive.size}"
            )
            history["step"].append(float(global_step))
            history["pain"].append(m_pain)
            history["emp"].append(mean_emp)
            history["bald"].append(mean_bald)
            history["head_z"].append(m_hz)
            history["dist"].append(m_dist)

        if args.verify_postures and (update == 20 or update == num_updates):
            ranks = verify_posture_options(env, wm, obs_rms)
            print(
                f"  [Phase 1 Posture Options] supine={ranks['supine']:.3f} | "
                f"prone={ranks['prone']:.3f} | kneeling={ranks['kneeling']:.3f} | standing={ranks['standing']:.3f}"
            )

        def _build_ckpt() -> dict:
            return {
                "algo": "empowerment_dp",
                "curiosity": "dp_empowerment_bald",
                "step": global_step,
                "robot": "humanoid_open",
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden": args.hidden,
                "policy": policy.state_dict(),
                "wm": wm.state_dict(),
                "obs_rms": obs_rms.state_dict(),
            }

        if update % args.save_every == 0 or update == num_updates:
            torch.save(_build_ckpt(), out_dir / "latest.pt")
            save_plots(history, out_dir / "training_curves.png")
            save_highlights(highlights, out_dir / "highlights.npz", robot="humanoid_open")

        if next_milestone > 0 and global_step >= next_milestone:
            tag = f"step_{global_step // 1000:04d}k.pt"
            torch.save(_build_ckpt(), out_dir / tag)
            print(f"  [milestone] saved {out_dir / tag}")
            while next_milestone <= global_step:
                next_milestone += args.milestone_steps

    print(f"Done! Saved GPU DP-Empowerment checkpoints, highlights ({len(highlights)} clips), and plots to {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU MJWarp DP Option-Value + BALD + Frontier Archive")
    p.add_argument("--total-steps", type=int, default=2_000_000, help="Total GPU env steps")
    p.add_argument("--num-envs", type=int, default=1024, help="Parallel CUDA MJWarp worlds")
    p.add_argument("--rollout-steps", type=int, default=32, help="Steps per world per PPO update")
    p.add_argument("--max-steps", type=int, default=500, help="Steps per episode")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--ensemble-size", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wm-lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--w-emp", type=float, default=1.5, help="Weight on learned 1-step controllable options")
    p.add_argument("--w-bald", type=float, default=0.8, help="Weight on BALD curiosity")
    p.add_argument("--w-pain", type=float, default=0.12, help="Weight on log1p(pain)")
    p.add_argument("--frontier-prob", type=float, default=0.40, help="Fraction of resets branching from Frontier Archive")
    p.add_argument("--archive-size", type=int, default=256)
    p.add_argument("--verify-postures", action="store_true", default=True, help="Print Phase 1 posture option ranking")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--milestone-steps", type=int, default=500_000)
    p.add_argument("--num-highlights", type=int, default=8)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--save-dir", type=str, default="checkpoints_dp_gpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train_empowerment_dp(parse_args())
