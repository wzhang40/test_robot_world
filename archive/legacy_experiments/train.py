"""PPO + Plan2Explore (Ensemble Dynamics Disagreement) / RND curiosity trainer.

Runs CPU-vectorized MuJoCo environments (AsyncVectorEnv) with PyTorch policy,
value, and curiosity networks on GPU (CUDA). External reward is pain-only (<= 0);
intrinsic reward comes from either:
  - plan2explore (default): epistemic disagreement across an ensemble of forward
    dynamics models predicting state deltas (targets learnable cause-and-effect).
  - rnd: Random Network Distillation state-novelty error.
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
from torch.distributions import Normal

from env import make_playpen_env
from playpen import ARENA_HALF_SIZE


class RunningMeanStd:
    """Welford running mean/variance tracker for obs and intrinsic return scaling."""

    def __init__(self, shape: tuple[int, ...] = (), eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean = d["mean"]
        self.var = d["var"]
        self.count = d["count"]


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    """Gaussian policy with separate extrinsic (pain) and intrinsic (curiosity) critics."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.actor_body = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.actor_mean = _ortho_init(nn.Linear(hidden, act_dim), std=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

        self.critic_body = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.value_ext = _ortho_init(nn.Linear(hidden, 1), std=1.0)
        self.value_int = _ortho_init(nn.Linear(hidden, 1), std=1.0)

    def get_values(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.critic_body(obs)
        return self.value_ext(h).squeeze(-1), self.value_int(h).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.actor_body(obs))
        std = torch.exp(self.actor_logstd.clamp(-2.0, 0.5)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        v_ext, v_int = self.get_values(obs)
        return action, logprob, entropy, v_ext, v_int

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor_mean(self.actor_body(obs)), -1.0, 1.0)


class RNDModel(nn.Module):
    """Random Network Distillation for curiosity-driven exploration."""

    def __init__(self, obs_dim: int, embed_dim: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.target = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.LeakyReLU(0.1),
            _ortho_init(nn.Linear(hidden, embed_dim), std=1.0),
        )
        for p in self.target.parameters():
            p.requires_grad = False

        self.predictor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.LeakyReLU(0.1),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.LeakyReLU(0.1),
            _ortho_init(nn.Linear(hidden, embed_dim), std=1.0),
        )

    def forward(self, obs_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            t = self.target(obs_norm)
        p = self.predictor(obs_norm)
        return p, t

    def intrinsic_reward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        p, t = self.forward(obs_norm)
        return 0.5 * torch.mean((p - t) ** 2, dim=-1)


class EnsembleLinear(nn.Module):
    """Batched linear layer running K independent ensemble members in one kernel."""

    def __init__(self, num_models: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_models = num_models
        self.weight = nn.Parameter(torch.empty(num_models, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(num_models, 1, out_features))
        for k in range(num_models):
            nn.init.orthogonal_(self.weight[k], gain=np.sqrt(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (K, B, in_features) -> (K, B, out_features)
        return torch.bmm(x, self.weight) + self.bias


class EnsembleDynamics(nn.Module):
    """Plan2Explore-style ensemble of K forward dynamics models f_k(s, a) -> delta_s.

    Intrinsic reward is epistemic disagreement (mean std across ensemble predictions),
    which drives the rover toward interactions whose cause-and-effect physics it
    has not yet mastered while ignoring irreducible noise.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_models: int = 5,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.num_models = num_models
        in_dim = obs_dim + act_dim
        self.net = nn.Sequential(
            EnsembleLinear(num_models, in_dim, hidden),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden, hidden),
            nn.SiLU(),
            EnsembleLinear(num_models, hidden, obs_dim),
        )

    def predict(self, obs_norm: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Predict normalized state delta (K, B, obs_dim) for all K models."""
        x = torch.cat([obs_norm, act], dim=-1)  # (B, obs_dim + act_dim)
        x_ens = x.unsqueeze(0).expand(self.num_models, -1, -1)
        return self.net(x_ens)

    @torch.no_grad()
    def disagreement(self, obs_norm: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Epistemic disagreement reward: mean std across ensemble predictions (B,)."""
        preds = self.predict(obs_norm, act)  # (K, B, obs_dim)
        return preds.std(dim=0, unbiased=False).mean(dim=-1)

    def loss(
        self,
        obs_norm: torch.Tensor,
        act: torch.Tensor,
        next_obs_norm: torch.Tensor,
        valid_mask: torch.Tensor,
        bootstrap_prob: float = 0.8,
    ) -> tuple[torch.Tensor, float]:
        """Bootstrapped MSE loss on non-reset transitions + mean ensemble MSE."""
        target_delta = (next_obs_norm - obs_norm).unsqueeze(0)  # (1, B, obs_dim)
        preds = self.predict(obs_norm, act)  # (K, B, obs_dim)
        sq_err = (preds - target_delta).pow(2).mean(dim=-1)  # (K, B)

        # Bootstrap mask per member so models retain healthy epistemic diversity
        boot = (torch.rand_like(sq_err) < bootstrap_prob).float()
        mask = boot * valid_mask.unsqueeze(0)
        loss = (sq_err * mask).sum() / torch.clamp(mask.sum(), min=1.0)

        with torch.no_grad():
            mean_pred = preds.mean(dim=0)
            wm_mse = float(
                (((mean_pred - target_delta.squeeze(0)).pow(2).mean(dim=-1)) * valid_mask).sum()
                / torch.clamp(valid_mask.sum(), min=1.0)
            )
        return loss, wm_mse


def make_env(robot: str, seed: int, max_steps: int):
    def _thunk():
        env = make_playpen_env(robot=robot, max_steps=max_steps, randomize_reset=True)
        env.reset(seed=seed)
        return env

    return _thunk


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation over (T, N) rollout buffers."""
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        next_val = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def highlight_score(m: dict[str, float]) -> float:
    """Rank completed episodes by rich, safe exploration for training highlights."""
    if "max_head_z" in m:
        # Open-floor humanoid motor milestone score (pain is a gentle tie-breaker, not dominant)
        return float(
            10.0 * m.get("max_head_z", 0.0)
            + 6.0 * m.get("rolled_over", 0.0)
            + 4.0 * m.get("travel_dist", 0.0)
            + 2.0 * m.get("max_speed", 0.0)
            + 1.0 * m.get("air_steps", 0.0)
            - 0.002 * min(m.get("ep_pain", 0.0), 1000.0)
        )
    return float(
        0.02 * m.get("ep_toy_interactions", 0.0)
        + 1.5 * m.get("ball_disp", 0.0)
        + 2.0 * m.get("cube_disp", 0.0)
        + 1.5 * m.get("pillar_disp", 0.0)
        + 2.5 * m.get("pillar_tipped", 0.0)
        + 2.0 * m.get("lever_max_angle", 0.0)
        - 0.08 * m.get("ep_pain", 0.0)
    )


def save_highlights(highlights: list[dict], out_path: Path, robot: str = "humanoid") -> None:
    """Save top-K recorded qpos trajectories + JSON metadata to a compressed .npz."""
    if not highlights:
        return
    ordered = sorted(highlights, key=lambda h: h["score"], reverse=True)
    arrays: dict[str, np.ndarray] = {}
    meta: list[dict] = []
    for i, item in enumerate(ordered):
        arrays[f"qpos_{i}"] = item["qpos"]
        meta.append(
            {
                "index": i,
                "robot": robot,
                "step": int(item["step"]),
                "score": float(item["score"]),
                **{k: float(v) for k, v in item["metrics"].items()},
            }
        )
    arrays["metadata_json"] = np.array(json.dumps(meta))
    np.savez_compressed(out_path, **arrays)


def save_plots(history: dict[str, list[float]], out_path: Path, curiosity: str) -> None:
    if not history["step"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    steps = np.array(history["step"]) / 1000.0

    axes[0, 0].plot(steps, history["pain"], color="#d9534f")
    axes[0, 0].set_title("Mean Pain per Episode (lower = safer)")
    axes[0, 0].set_xlabel("Env Steps (k)")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, history["int_rew"], color="#337ab7", label="Disagreement / Int")
    if curiosity == "plan2explore" and history.get("wm_mse"):
        ax2 = axes[0, 1].twinx()
        ax2.plot(steps, history["wm_mse"], color="#8e44ad", linestyle="--", alpha=0.8, label="WM MSE")
        ax2.set_ylabel("World Model MSE", color="#8e44ad")
    axes[0, 1].set_title(
        "Plan2Explore Disagreement & World-Model MSE"
        if curiosity == "plan2explore"
        else "Mean Intrinsic Curiosity Reward (RND)"
    )
    axes[0, 1].set_xlabel("Env Steps (k)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, history["toy_interactions"], color="#5cb85c")
    axes[1, 0].set_title("Toy Interaction Steps / Episode")
    axes[1, 0].set_xlabel("Env Steps (k)")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(steps, history["coverage_pct"], color="#f0ad4e")
    axes[1, 1].set_title("Arena Spatial Coverage (%)")
    axes[1, 1].set_xlabel("Env Steps (k)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    vec_cls = gym.vector.SyncVectorEnv if args.num_envs == 1 else gym.vector.AsyncVectorEnv
    envs = vec_cls([make_env(args.robot, args.seed + i, args.max_steps) for i in range(args.num_envs)])

    obs_dim = int(envs.single_observation_space.shape[0])
    act_dim = int(envs.single_action_space.shape[0])

    policy = ActorCritic(obs_dim, act_dim, hidden=args.hidden).to(device)
    rnd: RNDModel | None = None
    ensemble: EnsembleDynamics | None = None
    if args.curiosity == "plan2explore":
        ensemble = EnsembleDynamics(
            obs_dim, act_dim, num_models=args.ensemble_size, hidden=args.hidden
        ).to(device)
        policy_opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
        wm_opt = torch.optim.Adam(ensemble.parameters(), lr=args.wm_lr, eps=1e-5)
    else:
        rnd = RNDModel(obs_dim, embed_dim=64, hidden=args.hidden).to(device)
        policy_opt = torch.optim.Adam(
            list(policy.parameters()) + list(rnd.predictor.parameters()),
            lr=args.lr,
            eps=1e-5,
        )
        wm_opt = None

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    int_ret_rms = RunningMeanStd(shape=())
    int_ret_running = np.zeros(args.num_envs, dtype=np.float32)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = envs.reset(seed=args.seed)

    # Warm up observation normalization briefly with random actions
    for _ in range(10):
        rand_act = np.random.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
        obs, _, _, _, _ = envs.step(rand_act)
        obs_rms.update(obs)

    num_steps = args.rollout_steps
    batch_size = num_steps * args.num_envs
    num_updates = max(1, args.total_steps // batch_size)

    ep_metrics_buf: deque[dict[str, float]] = deque(maxlen=64)
    ep_qpos_buffers: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
    highlights: list[dict] = []
    next_milestone = args.milestone_steps if args.milestone_steps > 0 else 0
    grid_bins = 10
    history: dict[str, list[float]] = {
        "step": [],
        "pain": [],
        "int_rew": [],
        "wm_mse": [],
        "toy_interactions": [],
        "coverage_pct": [],
    }

    global_step = 0
    start_time = time.time()

    print(
        f"Starting PPO+{args.curiosity.upper()} ({args.robot}) | envs={args.num_envs} | rollout={num_steps} | "
        f"batch={batch_size} | updates={num_updates} | ext_coef={args.ext_coef} | int_coef={args.int_coef}"
    )

    for update in range(1, num_updates + 1):
        obs_buf = np.zeros((num_steps, args.num_envs, obs_dim), dtype=np.float32)
        next_obs_buf = np.zeros((num_steps, args.num_envs, obs_dim), dtype=np.float32)
        act_buf = np.zeros((num_steps, args.num_envs, act_dim), dtype=np.float32)
        logp_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
        rew_ext_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
        rew_int_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
        done_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
        val_ext_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
        val_int_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)

        visited_cells: set[tuple[int, int]] = set()

        for t in range(num_steps):
            obs_buf[t] = obs
            obs_norm = obs_rms.normalize(obs)
            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)

            with torch.no_grad():
                action_t, logp_t, _, v_ext_t, v_int_t = policy.get_action_and_value(obs_t)

            action_np = action_t.cpu().numpy()
            act_clipped = np.clip(action_np, -1.0, 1.0)
            next_obs, rew_ext, terminated, truncated, infos = envs.step(act_clipped)
            done = np.logical_or(terminated, truncated)

            # Track rover spatial visitation across the arena
            rover_xys = infos.get("rover_xy", None)
            if rover_xys is not None:
                for xy in rover_xys:
                    gx = int(np.clip((xy[0] + ARENA_HALF_SIZE) / (2 * ARENA_HALF_SIZE) * grid_bins, 0, grid_bins - 1))
                    gy = int(np.clip((xy[1] + ARENA_HALF_SIZE) / (2 * ARENA_HALF_SIZE) * grid_bins, 0, grid_bins - 1))
                    visited_cells.add((gx, gy))

            # Record per-env qpos frames for highlight replay
            qpos_batch = infos.get("qpos", None)
            if qpos_batch is not None:
                for idx in range(args.num_envs):
                    ep_qpos_buffers[idx].append(np.asarray(qpos_batch[idx], dtype=np.float32))

            # Collect completed episode metrics & candidate highlights
            completed_eps: list[tuple[int, dict[str, float]]] = []
            if "episode_metrics" in infos:
                ep_mask = infos.get("_episode_metrics", None)
                ep_arr = infos["episode_metrics"]
                if isinstance(ep_arr, dict):
                    if ep_mask is not None:
                        for idx, flag in enumerate(ep_mask):
                            if flag:
                                completed_eps.append((idx, {k: float(v[idx]) for k, v in ep_arr.items()}))
                else:
                    for idx, item in enumerate(ep_arr):
                        if item is not None and (ep_mask is None or ep_mask[idx]):
                            completed_eps.append((idx, item))

            for idx, m in completed_eps:
                ep_metrics_buf.append(m)
                if ep_qpos_buffers[idx] and args.num_highlights > 0:
                    traj = np.stack(ep_qpos_buffers[idx], axis=0)
                    sc = highlight_score(m)
                    # Keep top-K highlights; replace lowest if this beats it
                    if len(highlights) < args.num_highlights:
                        highlights.append({"score": sc, "step": global_step, "metrics": m, "qpos": traj})
                    else:
                        min_i = min(range(len(highlights)), key=lambda i: highlights[i]["score"])
                        if sc > highlights[min_i]["score"]:
                            highlights[min_i] = {"score": sc, "step": global_step, "metrics": m, "qpos": traj}
                ep_qpos_buffers[idx] = []

            # Clear buffer on any done env even if episode_metrics wasn't present
            for idx in range(args.num_envs):
                if done[idx] and ep_qpos_buffers[idx]:
                    ep_qpos_buffers[idx] = []

            # Intrinsic curiosity reward
            with torch.no_grad():
                if ensemble is not None:
                    act_t = torch.as_tensor(act_clipped, dtype=torch.float32, device=device)
                    r_int = ensemble.disagreement(obs_t, act_t).cpu().numpy()
                else:
                    next_obs_norm = obs_rms.normalize(next_obs)
                    r_int = rnd.intrinsic_reward(
                        torch.as_tensor(next_obs_norm, dtype=torch.float32, device=device)
                    ).cpu().numpy()

            act_buf[t] = action_np
            logp_buf[t] = logp_t.cpu().numpy()
            rew_ext_buf[t] = rew_ext.astype(np.float32)
            rew_int_buf[t] = r_int.astype(np.float32)
            done_buf[t] = done.astype(np.float32)
            val_ext_buf[t] = v_ext_t.cpu().numpy()
            val_int_buf[t] = v_int_t.cpu().numpy()
            next_obs_buf[t] = next_obs

            obs = next_obs
            global_step += args.num_envs

        # Update running stats for obs and intrinsic reward scale
        obs_rms.update(next_obs_buf.reshape(-1, obs_dim))
        for t in range(num_steps):
            int_ret_running = int_ret_running * args.gamma_int + rew_int_buf[t]
            int_ret_rms.update(int_ret_running)
        rew_int_scaled = rew_int_buf / (np.sqrt(int_ret_rms.var) + 1e-8)

        # Bootstrap last values
        with torch.no_grad():
            last_obs_t = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
            last_v_ext_t, last_v_int_t = policy.get_values(last_obs_t)
            last_v_ext = last_v_ext_t.cpu().numpy()
            last_v_int = last_v_int_t.cpu().numpy()

        # Extrinsic GAE (episodic) and Intrinsic GAE (non-episodic per RND paper)
        adv_ext, ret_ext = compute_gae(
            rew_ext_buf, val_ext_buf, done_buf, last_v_ext, args.gamma_ext, args.gae_lambda
        )
        adv_int, ret_int = compute_gae(
            rew_int_scaled,
            val_int_buf,
            np.zeros_like(done_buf),
            last_v_int,
            args.gamma_int,
            args.gae_lambda,
        )

        # Combine extrinsic pain advantage + intrinsic curiosity advantage
        adv_total = args.ext_coef * adv_ext + args.int_coef * adv_int
        adv_total = (adv_total - adv_total.mean()) / (adv_total.std() + 1e-8)

        # Flatten buffers to GPU tensors
        b_obs = torch.as_tensor(obs_rms.normalize(obs_buf.reshape(-1, obs_dim)), dtype=torch.float32, device=device)
        b_next_obs = torch.as_tensor(obs_rms.normalize(next_obs_buf.reshape(-1, obs_dim)), dtype=torch.float32, device=device)
        b_act = torch.as_tensor(act_buf.reshape(-1, act_dim), dtype=torch.float32, device=device)
        b_act_clipped = torch.clamp(b_act, -1.0, 1.0)
        b_logp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32, device=device)
        b_adv = torch.as_tensor(adv_total.reshape(-1), dtype=torch.float32, device=device)
        b_ret_ext = torch.as_tensor(ret_ext.reshape(-1), dtype=torch.float32, device=device)
        b_ret_int = torch.as_tensor(ret_int.reshape(-1), dtype=torch.float32, device=device)
        b_valid = torch.as_tensor(1.0 - done_buf.reshape(-1), dtype=torch.float32, device=device)

        # PPO + curiosity minibatch updates
        inds = np.arange(batch_size)
        mb_size = max(64, batch_size // args.num_minibatches)
        wm_mse_vals: list[float] = []
        for _ in range(args.ppo_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, mb_size):
                mb = inds[start : start + mb_size]
                _, new_logp, entropy, new_v_ext, new_v_int = policy.get_action_and_value(
                    b_obs[mb], b_act[mb]
                )
                ratio = torch.exp(new_logp - b_logp[mb])
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                v_loss = 0.5 * (
                    ((new_v_ext - b_ret_ext[mb]) ** 2).mean()
                    + ((new_v_int - b_ret_int[mb]) ** 2).mean()
                )
                ent_loss = entropy.mean()
                loss = pg_loss + 0.5 * v_loss - args.ent_coef * ent_loss

                if rnd is not None:
                    rnd_err = rnd.intrinsic_reward(b_next_obs[mb])
                    rnd_mask = (torch.rand_like(rnd_err) < args.rnd_update_prop).float()
                    rnd_loss = (rnd_err * rnd_mask).sum() / torch.clamp(rnd_mask.sum(), min=1.0)
                    loss = loss + rnd_loss

                policy_opt.zero_grad()
                loss.backward()
                params = list(policy.parameters()) + (list(rnd.predictor.parameters()) if rnd is not None else [])
                nn.utils.clip_grad_norm_(params, 0.5)
                policy_opt.step()

                if ensemble is not None and wm_opt is not None:
                    wm_loss, wm_mse = ensemble.loss(
                        b_obs[mb], b_act_clipped[mb], b_next_obs[mb], b_valid[mb]
                    )
                    wm_opt.zero_grad()
                    wm_loss.backward()
                    nn.utils.clip_grad_norm_(ensemble.parameters(), 1.0)
                    wm_opt.step()
                    wm_mse_vals.append(wm_mse)

        # Logging
        if update % args.log_every == 0 or update == 1 or update == num_updates:
            sps = int(global_step / max(1e-6, time.time() - start_time))
            cov_pct = 100.0 * len(visited_cells) / (grid_bins * grid_bins)
            mean_int = float(rew_int_buf.mean())

            mean_wm_mse = float(np.mean(wm_mse_vals)) if wm_mse_vals else 0.0
            wm_str = f" | wm_mse {mean_wm_mse:.4f}" if ensemble is not None else ""
            if args.robot == "humanoid_open":
                if ep_metrics_buf:
                    mean_pain = float(np.mean([m["ep_pain"] for m in ep_metrics_buf]))
                    mean_p_ev = float(np.mean([m["ep_pain_events"] for m in ep_metrics_buf]))
                    mean_hz = float(np.mean([m["max_head_z"] for m in ep_metrics_buf]))
                    mean_dist = float(np.mean([m["travel_dist"] for m in ep_metrics_buf]))
                    mean_spd = float(np.mean([m["max_speed"] for m in ep_metrics_buf]))
                    mean_roll = 100.0 * float(np.mean([m["rolled_over"] for m in ep_metrics_buf]))
                    mean_air = float(np.mean([m["air_steps"] for m in ep_metrics_buf]))
                else:
                    mean_pain = float(-rew_ext_buf.sum(axis=0).mean())
                    mean_p_ev = mean_hz = mean_dist = mean_spd = mean_roll = mean_air = 0.0
                print(
                    f"upd {update:4d}/{num_updates} | step {global_step:7d} | sps {sps:5d} | "
                    f"pain {mean_pain:5.1f} (ev {mean_p_ev:4.1f}) | int {mean_int:6.4f}{wm_str} | "
                    f"headZ {mean_hz:.2f}m | dist {mean_dist:.2f}m | spd {mean_spd:.2f}m/s | "
                    f"roll {mean_roll:3.0f}% | air {mean_air:.1f}"
                )
                mean_inter = mean_dist
            else:
                if ep_metrics_buf:
                    mean_pain = float(np.mean([m["ep_pain"] for m in ep_metrics_buf]))
                    mean_p_ev = float(np.mean([m["ep_pain_events"] for m in ep_metrics_buf]))
                    mean_inter = float(np.mean([m["ep_toy_interactions"] for m in ep_metrics_buf]))
                    mean_ball = float(np.mean([m["ball_disp"] for m in ep_metrics_buf]))
                    mean_cube = float(np.mean([m["cube_disp"] for m in ep_metrics_buf]))
                    mean_tip = 100.0 * float(np.mean([m["pillar_tipped"] for m in ep_metrics_buf]))
                    mean_lever = float(np.mean([m["lever_max_angle"] for m in ep_metrics_buf]))
                else:
                    mean_pain = float(-rew_ext_buf.sum(axis=0).mean())
                    mean_p_ev = mean_inter = mean_ball = mean_cube = mean_tip = mean_lever = 0.0
                print(
                    f"upd {update:4d}/{num_updates} | step {global_step:7d} | sps {sps:5d} | "
                    f"pain {mean_pain:5.2f} (ev {mean_p_ev:4.1f}) | int {mean_int:6.4f}{wm_str} | "
                    f"toys {mean_inter:5.1f} | ball {mean_ball:.2f}m cube {mean_cube:.2f}m "
                    f"tip {mean_tip:4.0f}% lever {mean_lever:.2f}r | cov {cov_pct:4.0f}%"
                )

            history["step"].append(float(global_step))
            history["pain"].append(mean_pain)
            history["int_rew"].append(mean_int)
            history["wm_mse"].append(mean_wm_mse)
            history["toy_interactions"].append(mean_inter)
            history["coverage_pct"].append(cov_pct)

        if update % args.save_every == 0 or update == num_updates:
            ckpt = {
                "step": global_step,
                "robot": args.robot,
                "curiosity": args.curiosity,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden": args.hidden,
                "policy": policy.state_dict(),
                "ensemble": ensemble.state_dict() if ensemble is not None else None,
                "rnd": rnd.state_dict() if rnd is not None else None,
                "obs_rms": obs_rms.state_dict(),
            }
            torch.save(ckpt, out_dir / "latest.pt")
            save_plots(history, out_dir / "training_curves.png", args.curiosity)
            save_highlights(highlights, out_dir / "highlights.npz", robot=args.robot)

        if next_milestone > 0 and global_step >= next_milestone:
            ckpt = {
                "step": global_step,
                "robot": args.robot,
                "curiosity": args.curiosity,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden": args.hidden,
                "policy": policy.state_dict(),
                "ensemble": ensemble.state_dict() if ensemble is not None else None,
                "rnd": rnd.state_dict() if rnd is not None else None,
                "obs_rms": obs_rms.state_dict(),
            }
            tag = f"step_{global_step // 1000:04d}k.pt"
            torch.save(ckpt, out_dir / tag)
            print(f"  [milestone] saved {out_dir / tag}")
            while next_milestone <= global_step:
                next_milestone += args.milestone_steps

    envs.close()
    print(f"Done! Saved checkpoints, highlights ({len(highlights)} clips), and plots to {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train curiosity-driven wheeled rover in MuJoCo.")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "rover"], default="humanoid_open", help="Robot body to simulate")
    p.add_argument("--curiosity", choices=["plan2explore", "rnd"], default="plan2explore", help="Intrinsic motivation method")
    p.add_argument("--ensemble-size", type=int, default=5, help="Number of forward dynamics models for Plan2Explore")
    p.add_argument("--wm-lr", type=float, default=1e-3, help="World-model ensemble learning rate")
    p.add_argument("--total-steps", type=int, default=400_000, help="Total environment steps")
    p.add_argument("--num-envs", type=int, default=16, help="Number of parallel CPU MuJoCo envs")
    p.add_argument("--rollout-steps", type=int, default=128, help="Steps per env per PPO update")
    p.add_argument("--max-steps", type=int, default=500, help="Max steps per episode")
    p.add_argument("--hidden", type=int, default=256, help="MLP hidden width")
    p.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate")
    p.add_argument("--gamma-ext", type=float, default=0.99, help="Extrinsic (pain) discount")
    p.add_argument("--gamma-int", type=float, default=0.99, help="Intrinsic (curiosity) discount")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    p.add_argument("--ext-coef", type=float, default=2.0, help="Weight on pain avoidance advantage")
    p.add_argument("--int-coef", type=float, default=1.0, help="Weight on curiosity advantage")
    p.add_argument("--ent-coef", type=float, default=0.01, help="Policy entropy bonus")
    p.add_argument("--clip-coef", type=float, default=0.2, help="PPO clip epsilon")
    p.add_argument("--ppo-epochs", type=int, default=4, help="PPO epochs per update")
    p.add_argument("--num-minibatches", type=int, default=8, help="Minibatches per epoch")
    p.add_argument("--rnd-update-prop", type=float, default=0.25, help="Fraction of batch used to train RND")
    p.add_argument("--log-every", type=int, default=5, help="Print metrics every N updates")
    p.add_argument("--save-every", type=int, default=20, help="Save latest checkpoint & highlights every N updates")
    p.add_argument("--milestone-steps", type=int, default=100_000, help="Save milestone checkpoint every N steps (0 to disable)")
    p.add_argument("--num-highlights", type=int, default=8, help="Number of top training highlight episodes to keep")
    p.add_argument("--save-dir", type=str, default="checkpoints", help="Checkpoint output directory")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--cpu", action="store_true", help="Force PyTorch on CPU")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
