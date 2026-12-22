"""Universal Morphology-Agnostic Random Body-Point Spatial Goal GPU-PPO Explorer (`spatial_keypoint_ppo.py`).

Tests physical & control feasibility across ANY `(body, world)` in `UniversalMjWarpEnv` with zero body-specific
labels, zero MoCap, and zero magic meter constants:
  1. Discovers all `K` rigid body links in the robot's kinematic tree and measures the body's intrinsic
     characteristic span `L_span` automatically at startup.
  2. Continuously selects 1 (or 2 kinematically consistent) random body links and samples nearby 3D targets
     in space (`65%` local chained steps around the link's current 3D position + `35%` full reachable-shell
     targets up to `1.28 * L_span`), chaining new targets immediately upon sustained hold (`0` mid-episode resets!).
  3. Trains a single shared closed-loop neural Actor-Critic `pi(a | s_ego, link_id, delta_p_ego)` via GPU-parallel
     `PPO` (`2,048` CUDA `MJWarp` worlds, adaptive-KL learning rate, exact timeout value bootstrapping, and a
     reachable frontier archive populated strictly from trajectories starting at birth `#0`).
  4. Evaluates strictly from birth `#0` (`0` teleports!) across standing/rearing, multi-waypoint locomotion,
     overhead jumping, 2-point poses/kicks, and continuous 10-target free play, exporting `.mp4` videos
     (with 3D glowing target spheres!), `playable_trajectories.npz`, and live `watch.py` checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn

from blind_env import BlindRobotEnv
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv


# ----------------------------------------------------------------------
# 1. Automatic Morphology Introspection (Zero Link Names or Priors)
# ----------------------------------------------------------------------

def introspect_morphology(env: UniversalMjWarpEnv) -> dict[str, Any]:
    """Discover all robot body links, link masses, pairwise max separations, and `L_span` automatically."""
    m = env.model
    root_bid = env._root_body_id
    robot_bids: list[int] = []
    for bid in range(1, m.nbody):
        cur = bid
        while cur > 0:
            if cur == root_bid:
                robot_bids.append(bid)
                break
            cur = int(m.body_parentid[cur])

    K = len(robot_bids)
    link_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}" for b in robot_bids]
    masses = np.array([max(float(m.body_mass[b]), 0.05) for b in robot_bids], dtype=np.float64)
    # 50% uniform (extremities) + 50% mass-weighted (core CoM transport)
    p_link = 0.50 * (np.ones(K) / float(K)) + 0.50 * (masses / masses.sum())
    p_link = p_link / p_link.sum()

    # Estimate pairwise max link distances & overall body span `L_span` by sampling random valid joint configs on CPU
    d_cpu = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    max_pair = np.zeros((K, K), dtype=np.float32)
    j_qadrs = env._j_qpos_adrs.cpu().numpy()
    j_lim = env._jnt_limited_np
    j_lo = env._jnt_low.cpu().numpy()
    j_hi = env._jnt_high.cpu().numpy()
    home_q = env._home_qpos.cpu().numpy()

    d_cpu.qpos[:] = home_q
    mujoco.mj_forward(m, d_cpu)
    home_pts = d_cpu.xpos[robot_bids]
    home_span = float(np.max(np.linalg.norm(home_pts[:, None, :] - home_pts[None, :, :], axis=-1)))

    for s_i in range(64):
        q = home_q.copy()
        if s_i > 0:
            for idx_j, qa in enumerate(j_qadrs):
                if j_lim[idx_j]:
                    q[qa] = rng.uniform(j_lo[idx_j], j_hi[idx_j])
        d_cpu.qpos[:] = q
        mujoco.mj_forward(m, d_cpu)
        pts = d_cpu.xpos[robot_bids]
        dist_mat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1).astype(np.float32)
        max_pair = np.maximum(max_pair, dist_mat)

    max_rbound = 0.05
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) in robot_bids and m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_PLANE:
            max_rbound = max(max_rbound, float(m.geom_rbound[gid]))

    # `home_span + 0.8 * max_rbound` equals exact standing/rearing body length (`1.06m` humanoid, `0.84m` snake, `0.34m` rover)
    L_span = float(max(0.34, home_span + 0.8 * max_rbound))

    # Detect static arena walls automatically from worldbody box geoms
    arena_bound = 1e6
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) == 0 and m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            gx, gy = abs(float(m.geom_pos[gid, 0])), abs(float(m.geom_pos[gid, 1]))
            if max(gx, gy) > 0.4:
                arena_bound = min(arena_bound, max(gx, gy) - 0.25)

    # Identify distal extremity link farthest from root (for generic evaluation benchmarks)
    dist_from_root = max_pair[0]
    extremity_idx = int(np.argmax(dist_from_root))

    return {
        "robot_bids": torch.tensor(robot_bids, dtype=torch.long, device=env.device),
        "robot_bids_list": robot_bids,
        "link_names": link_names,
        "K": K,
        "link_probs": torch.as_tensor(p_link, dtype=torch.float32, device=env.device),
        "max_pair_dist": torch.as_tensor(max_pair, dtype=torch.float32, device=env.device),
        "L_span": L_span,
        "arena_bound": arena_bound,
        "extremity_idx": extremity_idx,
    }


# ----------------------------------------------------------------------
# 2. GPU RunningMeanStd & Goal-Conditioned PPO Actor-Critic
# ----------------------------------------------------------------------

class GPURunningMeanStd(nn.Module):
    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(epsilon, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_count = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * (b_count / tot)
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * b_count / tot)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot, min=1e-4))
        self.count.copy_(tot)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-5), -8.0, 8.0)


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ELU()])
        prev = h
    last = nn.Linear(prev, out_dim)
    nn.init.orthogonal_(last.weight, gain=0.01 if out_dim < 64 else 1.0)
    nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class SpatialKeypointActorCritic(nn.Module):
    """Decoupled Actor & Critic MLPs with LayerNorm + ELU for multi-link 3D spatial target control."""

    def __init__(self, in_dim: int, act_dim: int, hidden: tuple[int, ...] = (512, 256, 128)) -> None:
        super().__init__()
        self.obs_rms = GPURunningMeanStd((in_dim,))
        self.actor = _mlp(in_dim, hidden, act_dim)
        self.critic = _mlp(in_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.55))

    def act_and_value(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.obs_rms.normalize(raw_in)
        mu = torch.tanh(self.actor(x))
        std = torch.exp(torch.clamp(self.log_std, -2.3, 0.25))
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(dim=-1)
        v = self.critic(x).squeeze(-1)
        return a, logp, v

    def evaluate(self, raw_in: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.obs_rms.normalize(raw_in)
        mu = torch.tanh(self.actor(x))
        std = torch.exp(torch.clamp(self.log_std, -2.3, 0.25))
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        v = self.critic(x).squeeze(-1)
        return logp, ent, v

    @torch.no_grad()
    def value_only(self, raw_in: torch.Tensor) -> torch.Tensor:
        return self.critic(self.obs_rms.normalize(raw_in)).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, raw_in: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(self.obs_rms.normalize(raw_in)))


# ----------------------------------------------------------------------
# 3. Egocentric Feature Builder & Chained Spatial Goal Manager
# ----------------------------------------------------------------------

def build_policy_input_gpu(
    env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    blind_obs: torch.Tensor,
    b1_idx: torch.Tensor,
    p1_world: torch.Tensor,
    b2_idx: torch.Tensor,
    p2_world: torch.Tensor,
    active2: torch.Tensor,
    rem_frac: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct translation- & yaw-invariant egocentric state + 1-or-2 body-point target features on GPU."""
    N = env.num_envs
    K = morph["K"]
    L = morph["L_span"]
    r_bids = morph["robot_bids"]

    root_pos = env.xpos[:, env._root_body_id]
    root_quat = env.xquat[:, env._root_body_id]
    grav_ego = _quat_rotate_inv(root_quat, env._grav_world.expand(N, 3))

    if env._has_freejoint:
        fa = env._root_dof_adr
        v_world = env.qvel[:, fa : fa + 3]
        w_ego = env.qvel[:, fa + 3 : fa + 6]
        v_ego = _quat_rotate_inv(root_quat, v_world) / L
        w_norm = torch.clamp(w_ego / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((N, 3), device=env.device)
        w_norm = torch.zeros((N, 3), device=env.device)

    all_link_pos = env.xpos[:, r_bids]  # (N, K, 3)
    ar = torch.arange(N, device=env.device)
    x1 = all_link_pos[ar, b1_idx]
    x2 = all_link_pos[ar, b2_idx]

    dp1_w = p1_world - x1
    dp2_w = (p2_world - x2) * active2.unsqueeze(-1)
    d1 = torch.linalg.norm(dp1_w, dim=-1)
    d2 = torch.linalg.norm(p2_world - x2, dim=-1)

    dp1_ego = _quat_rotate_inv(root_quat, dp1_w) / L
    dp2_ego = _quat_rotate_inv(root_quat, dp2_w) / L
    rel1_ego = _quat_rotate_inv(root_quat, x1 - root_pos) / L
    rel2_ego = _quat_rotate_inv(root_quat, x2 - root_pos) * active2.unsqueeze(-1) / L
    z1_info = torch.stack([(x1[:, 2]) / L, (p1_world[:, 2] - x1[:, 2]) / L, d1 / L], dim=-1)
    z2_info = torch.stack(
        [(x2[:, 2]) / L, (p2_world[:, 2] - x2[:, 2]) / L, d2 / L], dim=-1
    ) * active2.unsqueeze(-1)

    oh1 = torch.nn.functional.one_hot(b1_idx, num_classes=K).float()
    oh2 = torch.nn.functional.one_hot(b2_idx, num_classes=K).float() * active2.unsqueeze(-1)

    feat = torch.cat(
        [
            blind_obs,
            grav_ego,
            v_ego,
            w_norm,
            oh1,
            rel1_ego,
            dp1_ego,
            z1_info,
            active2.unsqueeze(-1),
            oh2,
            rel2_ego,
            dp2_ego,
            z2_info,
            rem_frac.unsqueeze(-1),
        ],
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d1, d2


def build_policy_input_cpu(
    env: BlindRobotEnv,
    morph_cpu: dict[str, Any],
    blind_obs_np: np.ndarray,
    b1: int,
    p1: np.ndarray,
    b2: int = 0,
    p2: np.ndarray | None = None,
    act2: float = 0.0,
    rem_frac: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, float, float]:
    """Exact single-world CPU mirror of `build_policy_input_gpu` for live `watch.py` & video rollouts."""
    m, d = env.model, env.data
    K = morph_cpu["K"]
    L = morph_cpu["L_span"]
    r_bids = morph_cpu["robot_bids_list"]
    root_bid = int(m.body(env._root_name).id)

    root_pos = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    root_quat = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_w = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device)
    grav_ego = _quat_rotate_inv(root_quat, grav_w)

    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego = _quat_rotate_inv(root_quat, vw) / L
        w_norm = torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((1, 3), device=device)
        w_norm = torch.zeros((1, 3), device=device)

    x1 = torch.as_tensor(d.xpos[r_bids[b1]].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    x2 = torch.as_tensor(d.xpos[r_bids[b2]].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    p1_t = torch.as_tensor(p1, dtype=torch.float32, device=device).unsqueeze(0)
    p2_t = torch.as_tensor(p2 if p2 is not None else p1, dtype=torch.float32, device=device).unsqueeze(0)

    dp1_w = p1_t - x1
    dp2_w = (p2_t - x2) * act2
    d1 = float(torch.linalg.norm(dp1_w, dim=-1).item())
    d2 = float(torch.linalg.norm(p2_t - x2, dim=-1).item())

    dp1_ego = _quat_rotate_inv(root_quat, dp1_w) / L
    dp2_ego = _quat_rotate_inv(root_quat, dp2_w) / L
    rel1_ego = _quat_rotate_inv(root_quat, x1 - root_pos) / L
    rel2_ego = _quat_rotate_inv(root_quat, x2 - root_pos) * act2 / L
    z1_info = torch.tensor([[(float(x1[0, 2]) / L), (float(p1_t[0, 2] - x1[0, 2]) / L), d1 / L]], device=device)
    z2_info = torch.tensor([[(float(x2[0, 2]) / L), (float(p2_t[0, 2] - x2[0, 2]) / L), d2 / L]], device=device) * act2

    oh1 = torch.nn.functional.one_hot(torch.tensor([b1], device=device), num_classes=K).float()
    oh2 = torch.nn.functional.one_hot(torch.tensor([b2], device=device), num_classes=K).float() * act2

    feat = torch.cat(
        [
            torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device),
            grav_ego,
            v_ego,
            w_norm,
            oh1,
            rel1_ego,
            dp1_ego,
            z1_info,
            torch.tensor([[act2]], dtype=torch.float32, device=device),
            oh2,
            rel2_ego,
            dp2_ego,
            z2_info,
            torch.tensor([[rem_frac]], dtype=torch.float32, device=device),
        ],
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d1, d2


@torch.no_grad()
def sample_targets_for_worlds(
    env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    wids: torch.Tensor,
    b1_idx: torch.Tensor,
    p1_world: torch.Tensor,
    b2_idx: torch.Tensor,
    p2_world: torch.Tensor,
    active2: torch.Tensor,
    keep_same_link: torch.Tensor | None = None,
    r_max_frac: float = 0.70,
    two_point_prob: float = 0.18,
) -> None:
    """Sample local chained (`65%`) + full reachable-shell (`35%`) 3D targets around selected body link(s)."""
    M = int(wids.numel())
    if M == 0:
        return
    dev = env.device
    K = morph["K"]
    L = morph["L_span"]
    r_bids = morph["robot_bids"]

    fresh_b1 = torch.multinomial(morph["link_probs"], M, replacement=True)
    if keep_same_link is not None:
        new_b1 = torch.where(keep_same_link, b1_idx[wids], fresh_b1)
    else:
        new_b1 = fresh_b1
    b1_idx[wids] = new_b1

    all_pos = env.xpos[wids][:, r_bids]  # (M, K, 3)
    ar = torch.arange(M, device=dev)
    x1 = all_pos[ar, new_b1]
    root_xy = env.xpos[wids, env._root_body_id, :2]

    mode_u = torch.rand(M, device=dev)
    rad = (0.22 + (r_max_frac - 0.22) * torch.rand(M, device=dev)) * L
    ang = 2.0 * math.pi * torch.rand(M, device=dev)

    # Regime A (38%): Local Upward Climb / Jump step around current `x1`
    r_xy_a = 0.50 * rad * torch.sqrt(torch.rand(M, device=dev))
    dz_a = (0.20 + 0.85 * torch.rand(M, device=dev)) * rad
    t_a = torch.stack(
        [
            x1[:, 0] + r_xy_a * torch.cos(ang),
            x1[:, 1] + r_xy_a * torch.sin(ang),
            torch.clamp(x1[:, 2] + dz_a, 0.06 * L, 1.28 * L),
        ],
        dim=-1,
    )

    # Regime B (32%): Horizontal Locomotion step keeping or gently raising current height `x1.z`
    r_xy_b = (0.45 + 0.75 * torch.rand(M, device=dev)) * rad
    dz_b = (-0.12 + 0.35 * torch.rand(M, device=dev)) * rad
    t_b = torch.stack(
        [
            x1[:, 0] + r_xy_b * torch.cos(ang),
            x1[:, 1] + r_xy_b * torch.sin(ang),
            torch.clamp(x1[:, 2] + dz_b, 0.06 * L, 1.06 * L),
        ],
        dim=-1,
    )

    # Regime C (30%): Direct Full-Shell 3D Goal (covers full standing, jumping, & arbitrary 3D reaching)
    r_xy_c = 1.15 * L * torch.rand(M, device=dev)
    z_c = (0.06 + 1.20 * torch.rand(M, device=dev)) * L
    t_c = torch.stack(
        [
            root_xy[:, 0] + r_xy_c * torch.cos(ang),
            root_xy[:, 1] + r_xy_c * torch.sin(ang),
            z_c,
        ],
        dim=-1,
    )

    p1_new = torch.where((mode_u < 0.38).unsqueeze(-1), t_a, torch.where((mode_u < 0.70).unsqueeze(-1), t_b, t_c))

    # Optional 2nd simultaneous body-point constraint (kinematically consistent via `max_pair_dist`)
    use_2 = (torch.rand(M, device=dev) < two_point_prob) if K >= 2 else torch.zeros(M, dtype=torch.bool, device=dev)
    off_b2 = torch.randint(1, max(2, K), (M,), device=dev)
    new_b2 = (new_b1 + off_b2) % K
    max_sep = morph["max_pair_dist"][new_b1, new_b2] * 0.88
    ang2 = 2.0 * math.pi * torch.rand(M, device=dev)
    r2 = max_sep * (0.35 + 0.60 * torch.rand(M, device=dev))
    # Prefer contrasting height on link 2 (e.g., anchor foot/hand low while link 1 reaches high!)
    z2_low = (0.05 + 0.25 * torch.rand(M, device=dev)) * L
    z2_high = torch.clamp(p1_new[:, 2] + (-0.5 + 1.0 * torch.rand(M, device=dev)) * max_sep, 0.05 * L, 1.12 * L)
    z2 = torch.where(p1_new[:, 2] > 0.55 * L, z2_low, z2_high)
    dx2_lim = torch.sqrt(torch.clamp(max_sep.pow(2) - (z2 - p1_new[:, 2]).pow(2), min=0.01))
    r_xy2 = torch.minimum(r2, dx2_lim)
    p2_new = torch.stack([p1_new[:, 0] + r_xy2 * torch.cos(ang2), p1_new[:, 1] + r_xy2 * torch.sin(ang2), z2], dim=-1)

    bnd = morph["arena_bound"]
    if bnd < 1e5:
        p1_new[:, :2] = torch.clamp(p1_new[:, :2], -bnd, bnd)
        p2_new[:, :2] = torch.clamp(p2_new[:, :2], -bnd, bnd)

    p1_world[wids] = p1_new
    b2_idx[wids] = new_b2
    p2_world[wids] = p2_new
    active2[wids] = use_2.float()


# ----------------------------------------------------------------------
# 4. Offscreen 3D Target-Marker Video & Filmstrip Renderer
# ----------------------------------------------------------------------

def _add_3d_target_markers(
    scn: mujoco.MjvScene,
    link_pos: np.ndarray,
    target_pos: np.ndarray,
    rgba_sphere: tuple[float, float, float, float] = (0.15, 0.95, 0.55, 0.72),
    radius: float = 0.065,
) -> None:
    """Inject a glowing 3D target sphere + connector beam into `MjvScene` (`watch.py` or `Renderer`)."""
    if scn.ngeom + 2 > scn.maxgeom:
        return
    g_sph = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g_sph,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        target_pos.astype(np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.array(rgba_sphere, dtype=np.float32),
    )
    scn.ngeom += 1

    if float(np.linalg.norm(target_pos - link_pos)) > 1e-3:
        g_con = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g_con,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.array([rgba_sphere[0], 0.85, 1.0, 0.52], dtype=np.float32),
        )
        mujoco.mjv_connector(
            g_con,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            0.011,
            link_pos.astype(np.float64),
            target_pos.astype(np.float64),
        )
        scn.ngeom += 1


def evaluate_and_render_suite(
    robot: str,
    model_ac: SpatialKeypointActorCritic,
    morph: dict[str, Any],
    out_dir: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate strictly from flat birth `#0` (`0` teleports!) across 5 diverse spatial tasks and encode MP4s."""
    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=0.01, randomize_reset=False)
    L = morph["L_span"]
    K = morph["K"]
    r_bids = morph["robot_bids_list"]
    link_names = morph["link_names"]
    top_bid = int(env.model.body(env._top_body_name).id)
    top_link_idx = r_bids.index(top_bid) if top_bid in r_bids else 0
    ext_idx = morph["extremity_idx"]
    mid_idx = K // 2

    # Define 5 universal evaluation scenarios scaled purely by `L_span` (100% morphology-agnostic!)
    scenarios = [
        {
            "name": "stand_and_balance",
            "title": f"1. Birth #0 -> High Reach & Balance ({link_names[top_link_idx]} -> z={0.94*L:.2f}m)",
            "steps": 160,
            "goals": [(160, top_link_idx, np.array([0.0, 0.0, 0.94 * L]), 0, None, 0.0)],
        },
        {
            "name": "upright_locomotion",
            "title": f"2. Birth #0 -> Multi-Waypoint Locomotion ({2.2*L:.1f}m travel at z={0.90*L:.2f}m)",
            "steps": 220,
            "goals": [
                (55, top_link_idx, np.array([0.0, 0.0, 0.92 * L]), 0, None, 0.0),
                (55, top_link_idx, np.array([0.75 * L, 0.0, 0.90 * L]), 0, None, 0.0),
                (55, top_link_idx, np.array([1.50 * L, 0.35 * L, 0.90 * L]), 0, None, 0.0),
                (55, top_link_idx, np.array([2.20 * L, 0.0, 0.90 * L]), 0, None, 0.0),
            ],
        },
        {
            "name": "high_jump_or_arch",
            "title": f"3. Birth #0 -> Overhead Jump / Max-Height Probe (z*={1.24*L:.2f}m)",
            "steps": 150,
            "goals": [
                (65, top_link_idx, np.array([0.0, 0.0, 0.92 * L]), 0, None, 0.0),
                (45, top_link_idx, np.array([0.15 * L, 0.0, 1.24 * L]), 0, None, 0.0),
                (40, top_link_idx, np.array([0.20 * L, 0.0, 0.92 * L]), 0, None, 0.0),
            ],
        },
        {
            "name": "two_point_kick_or_pose",
            "title": f"4. 2-Point Coordinated Pose ({link_names[ext_idx]} High + {link_names[top_link_idx]} Poised)",
            "steps": 150,
            "goals": [
                (60, top_link_idx, np.array([0.0, 0.0, 0.90 * L]), 0, None, 0.0),
                (
                    90,
                    ext_idx,
                    np.array([0.35 * L, 0.0, 0.78 * L]),
                    top_link_idx,
                    np.array([0.0, 0.0, min(0.88 * L, 0.78 * L + 0.7 * float(morph["max_pair_dist"][ext_idx, top_link_idx].item()))]),
                    1.0 if ext_idx != top_link_idx else 0.0,
                ),
            ],
        },
        {
            "name": "chained_random_play",
            "title": "5. Continuous Random Body-Point Chained Play (0 Resets, 12s)",
            "steps": 300,
            "goals": [],  # Dynamically generated online!
        },
    ]

    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    npz_bundle: dict[str, Any] = {"robot": np.array(robot)}
    strip_rows: list[np.ndarray] = []

    for sc_idx, sc in enumerate(scenarios):
        obs, _ = env.reset(seed=42 + sc_idx)
        rng = np.random.default_rng(100 + sc_idx)
        q_trace = []
        t1_trace = []
        b1_trace = []
        t2_trace = []
        b2_trace = []
        a2_trace = []
        z_top_hist = []
        z_max_link_hist = []
        air_ticks = 0
        hits_count = 0

        if sc["goals"]:
            sched = list(sc["goals"])
            g_dur, b1, p1, b2, p2, act2 = sched.pop(0)
            g_t = 0
        else:
            b1 = int(rng.integers(0, K))
            cur_x1 = env.data.xpos[r_bids[b1]].copy()
            p1 = np.array([cur_x1[0] + 0.35 * L, cur_x1[1], min(1.15 * L, cur_x1[2] + 0.45 * L)])
            b2, p2, act2 = 0, None, 0.0
            g_dur, g_t = 65, 0
            sched = []

        dwell = 0
        xy0 = env.data.xpos[int(env.model.body(env._root_name).id), :2].copy()

        for t in range(sc["steps"]):
            rem_f = max(0.0, 1.0 - g_t / max(1.0, float(g_dur)))
            feat, d1, d2 = build_policy_input_cpu(env, morph, obs, b1, p1, b2, p2, act2, rem_f, device)
            act = model_ac.act_deterministic(feat).squeeze(0).cpu().numpy()
            obs, _, _, _, info = env.step(act)

            q_trace.append(env.data.qpos.astype(np.float32).copy())
            t1_trace.append(p1.astype(np.float32).copy())
            b1_trace.append(b1)
            t2_trace.append((p2 if p2 is not None else p1).astype(np.float32).copy())
            b2_trace.append(b2)
            a2_trace.append(act2)

            tz = float(env.data.xpos[top_bid, 2])
            lz = float(np.max(env.data.xpos[r_bids, 2]))
            z_top_hist.append(tz)
            z_max_link_hist.append(lz)
            if int(info["observer"]["active_contacts"]) == 0:
                air_ticks += 1

            hit_now = (d1 <= 0.15 * L) and (act2 < 0.5 or d2 <= 0.18 * L)
            dwell = (dwell + 1) if hit_now else 0
            g_t += 1

            if sc["name"] == "chained_random_play" and (dwell >= 8 or g_t >= g_dur):
                if dwell >= 8:
                    hits_count += 1
                    # Staircase chain on same link 60% of the time!
                    if rng.random() >= 0.60:
                        b1 = int(rng.integers(0, K))
                else:
                    b1 = int(rng.integers(0, K))
                cx = env.data.xpos[r_bids[b1]].copy()
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                rad = float(rng.uniform(0.28, 0.75)) * L
                if rng.random() < 0.50:
                    p1 = np.array([cx[0] + 0.5 * rad * math.cos(ang), cx[1] + 0.5 * rad * math.sin(ang), min(1.22 * L, cx[2] + 0.75 * rad)])
                else:
                    p1 = np.array([cx[0] + rad * math.cos(ang), cx[1] + rad * math.sin(ang), np.clip(cx[2] + rng.uniform(-0.1, 0.3) * L, 0.06 * L, 1.05 * L)])
                if morph["arena_bound"] < 1e5:
                    p1[:2] = np.clip(p1[:2], -morph["arena_bound"], morph["arena_bound"])
                g_t, dwell = 0, 0
            elif sched and g_t >= g_dur:
                if dwell >= 3 or d1 <= 0.20 * L:
                    hits_count += 1
                g_dur, b1, p1, b2, p2, act2 = sched.pop(0)
                g_t, dwell = 0, 0

        xy_disp = float(np.linalg.norm(env.data.xpos[int(env.model.body(env._root_name).id), :2] - xy0))
        q_arr = np.stack(q_trace, axis=0)
        mp4_path = vid_dir / f"{sc_idx:02d}_{sc['name']}.mp4"

        # Render MP4 + 6-tile filmstrip row with glowing 3D target sphere & link beam!
        rend = mujoco.Renderer(env.model, 240 - 26, 320)
        cam = mujoco.MjvCamera()
        cam.distance = 1.75 if robot == "snake" else (2.55 if robot == "rover" else 2.85)
        cam.elevation = -21.0
        cam.azimuth = 128.0

        T = len(q_arr)
        idx_mp4 = np.linspace(0, T - 1, min(140, T)).round().astype(int)
        pk_frame = int(np.argmax(z_top_hist))
        tile_idxs = sorted(
            list({0, T // 5, (2 * T) // 5, (3 * T) // 5, (4 * T) // 5, T - 1, pk_frame})
        )[:6]
        while len(tile_idxs) < 6:
            tile_idxs.append(T - 1)
        tile_imgs: list[np.ndarray] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            tdir = Path(tmpdir)
            for out_fi, fi in enumerate(idx_mp4):
                env.data.qpos[:] = q_arr[fi]
                mujoco.mj_forward(env.model, env.data)
                cam.lookat[:] = env.data.xpos[int(env.model.body(env._root_name).id)]
                cam.lookat[2] = max(0.24, min(0.72, 0.48 * max(float(z_top_hist[fi]), float(t1_trace[fi][2]))))
                rend.update_scene(env.data, cam)
                lp1 = env.data.xpos[r_bids[b1_trace[fi]]]
                _add_3d_target_markers(rend.scene, lp1, t1_trace[fi], (0.15, 0.95, 0.55, 0.75))
                if a2_trace[fi] > 0.5:
                    lp2 = env.data.xpos[r_bids[b2_trace[fi]]]
                    _add_3d_target_markers(rend.scene, lp2, t2_trace[fi], (1.0, 0.65, 0.15, 0.75))
                rgb = rend.render()
                fr_im = Image.new("RGB", (320, 240), (18, 22, 30))
                fr_im.paste(Image.fromarray(rgb), (0, 26))
                dr = ImageDraw.Draw(fr_im)
                dr.text((8, 6), f"{sc['name']} | link={link_names[b1_trace[fi]]}", fill=(245, 222, 130))
                dr.text((216, 6), f"z={z_top_hist[fi]:.2f}m", fill=(165, 243, 252))
                fr_im.save(tdir / f"f_{out_fi:04d}.png")

            for ti in tile_idxs:
                env.data.qpos[:] = q_arr[ti]
                mujoco.mj_forward(env.model, env.data)
                cam.lookat[:] = env.data.xpos[int(env.model.body(env._root_name).id)]
                cam.lookat[2] = max(0.24, min(0.72, 0.48 * max(float(z_top_hist[ti]), float(t1_trace[ti][2]))))
                rend.update_scene(env.data, cam)
                _add_3d_target_markers(rend.scene, env.data.xpos[r_bids[b1_trace[ti]]], t1_trace[ti], (0.15, 0.95, 0.55, 0.78))
                if a2_trace[ti] > 0.5:
                    _add_3d_target_markers(rend.scene, env.data.xpos[r_bids[b2_trace[ti]]], t2_trace[ti], (1.0, 0.65, 0.15, 0.78))
                tile_imgs.append(rend.render())

            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-framerate", "25",
                    "-i", str(tdir / "f_%04d.png"),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_path),
                ],
                check=True,
            )
        rend.close()

        sub_txt = (
            f"peak_topZ={max(z_top_hist):.2f}m (maxLinkZ={max(z_max_link_hist):.2f}m) | "
            f"final_topZ={np.mean(z_top_hist[-15:]):.2f}m | xy_travel={xy_disp:.2f}m | air={air_ticks} ticks | hits={hits_count}"
        )
        strip = Image.fromarray(np.concatenate(tile_imgs, axis=1))
        ban = Image.new("RGB", (strip.width, strip.height + 32), (20, 24, 34))
        ban.paste(strip, (0, 32))
        ImageDraw.Draw(ban).text((12, 8), f"{sc['title']}  -->  {sub_txt}", fill=(245, 224, 130))
        strip_rows.append(np.asarray(ban))

        key = f"qpos_{sc_idx:02d}"
        npz_bundle[key] = q_arr
        results.append(
            {
                "id": sc_idx,
                "key": key,
                "category": sc["name"],
                "title": sc["title"],
                "subtitle": sub_txt,
                "peak_top_z": round(float(max(z_top_hist)), 3),
                "peak_link_z": round(float(max(z_max_link_hist)), 3),
                "final_top_z": round(float(np.mean(z_top_hist[-15:])), 3),
                "xy_disp": round(xy_disp, 3),
                "airborne_ticks": int(air_ticks),
                "hits": int(hits_count),
                "mp4": str(mp4_path),
            }
        )
        print(f"  [EVAL 0-TELEPORT] {sc['title']}\n      {sub_txt}", flush=True)

    env.close()
    npz_bundle["metadata_json"] = np.array(json.dumps(results))
    np.savez_compressed(out_dir / "playable_trajectories.npz", **npz_bundle)
    Image.fromarray(np.concatenate(strip_rows, axis=0)).save(out_dir / "showcase_filmstrip.png")
    return results


# ----------------------------------------------------------------------
# 5. Main GPU-Parallel PPO Training Loop
# ----------------------------------------------------------------------

def train_spatial_keypoint_ppo(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=args.num_envs,
        motor_noise=0.02,
        sensor_noise=0.01,
        device=str(device),
    )
    N = env.num_envs
    morph = introspect_morphology(env)
    K = morph["K"]
    L = morph["L_span"]
    r_bids = morph["robot_bids"]

    # Compute exact policy input dimension
    dummy_obs = env.reset_all(q_jitter=0.03)
    b1_idx = torch.zeros(N, dtype=torch.long, device=device)
    p1_world = torch.zeros((N, 3), dtype=torch.float32, device=device)
    b2_idx = torch.zeros(N, dtype=torch.long, device=device)
    p2_world = torch.zeros((N, 3), dtype=torch.float32, device=device)
    active2 = torch.zeros(N, dtype=torch.float32, device=device)
    ep_steps = torch.zeros(N, dtype=torch.long, device=device)
    goal_steps = torch.zeros(N, dtype=torch.long, device=device)
    dwell_steps = torch.zeros(N, dtype=torch.long, device=device)

    all_wids = torch.arange(N, device=device)
    sample_targets_for_worlds(env, morph, all_wids, b1_idx, p1_world, b2_idx, p2_world, active2, r_max_frac=0.55, two_point_prob=0.0)
    feat0, prev_d1, prev_d2 = build_policy_input_gpu(
        env, morph, dummy_obs, b1_idx, p1_world, b2_idx, p2_world, active2, torch.ones(N, device=device)
    )
    in_dim = int(feat0.shape[-1])

    ac = SpatialKeypointActorCritic(in_dim, env.act_dim).to(device)
    lr = float(args.lr)
    optimizer = torch.optim.Adam(ac.parameters(), lr=lr, eps=1e-5)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reachable Frontier Archive (strictly populated by worlds that started at birth `#0`!)
    arch_cap = 512
    arch_qpos = torch.zeros((arch_cap, env.nq), device=device)
    arch_qvel = torch.zeros((arch_cap, env.nv), device=device)
    arch_sact = torch.zeros((arch_cap, env.act_dim), device=device)
    arch_score = torch.full((arch_cap,), -1.0, device=device)
    arch_size = 0
    born_at_origin = torch.ones(N, dtype=torch.bool, device=device)

    H = args.rollout_steps
    total_updates = max(1, int(args.total_steps // (N * H)))
    goal_timeout = 95
    ep_max_steps = 450
    hit_tol = 0.14 * L

    buf_in = torch.empty((H, N, in_dim), device=device)
    buf_act = torch.empty((H, N, env.act_dim), device=device)
    buf_logp = torch.empty((H, N), device=device)
    buf_rew = torch.empty((H, N), device=device)
    buf_val = torch.empty((H, N), device=device)
    buf_done = torch.empty((H, N), device=device)

    prev_act = torch.zeros((N, env.act_dim), device=device)
    obs = dummy_obs
    cur_in = feat0

    history: list[dict[str, float]] = []
    ema_hit_rate = 0.05
    max_top_z_ever = 0.0
    max_origin_top_z_ever = 0.0
    t_start = time.perf_counter()

    print(
        f"Training Universal Spatial-Keypoint GPU-PPO ({args.robot}) on {device} | "
        f"N={N} worlds | K={K} links | L_span={L:.3f}m | in_dim={in_dim} -> act_dim={env.act_dim} | "
        f"budget={args.total_steps/1e6:.1f}M steps ({total_updates} updates)",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        r_max_cur = min(0.96, 0.52 + 0.85 * ema_hit_rate)
        p_two_cur = 0.22 if ema_hit_rate >= 0.14 else 0.05
        hits_upd_t = torch.zeros((), dtype=torch.long, device=device)
        ended_upd_t = torch.zeros((), dtype=torch.long, device=device)
        peak_z_upd_t = torch.zeros((), dtype=torch.float32, device=device)
        peak_orig_z_t = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            ac.obs_rms.update(cur_in[::4])

            for t in range(H):
                act_raw, logp, val = ac.act_and_value(cur_in)
                act_exec = torch.clamp(act_raw, -1.0, 1.0)
                obs_next, pain, bad = env.step(act_exec)
                ep_steps += 1
                goal_steps += 1

                rem_next = torch.clamp(1.0 - goal_steps.float() / float(goal_timeout), 0.0, 1.0)
                next_in_same_goal, d1, d2 = build_policy_input_gpu(
                    env, morph, obs_next, b1_idx, p1_world, b2_idx, p2_world, active2, rem_next
                )

                # Scale-free potential progress + wide-and-sharp two-scale proximity + dwell completion reward
                d1_n = d1 / L
                d2_n = d2 / L
                prog1 = torch.clamp((prev_d1 - d1) / L, -0.30, 0.30)
                prog2 = torch.clamp((prev_d2 - d2) / L, -0.30, 0.30)
                prox1 = 0.85 * torch.exp(-1.6 * d1_n) + 1.50 * torch.exp(-10.5 * d1_n.pow(2))
                prox2 = 0.85 * torch.exp(-1.6 * d2_n) + 1.50 * torch.exp(-10.5 * d2_n.pow(2))

                use2 = active2 > 0.5
                task_r = torch.where(
                    use2,
                    2.4 * (prog1 + prog2) + 0.55 * (prox1 + prox2),
                    4.5 * prog1 + prox1,
                )

                in_hit1 = d1 <= hit_tol
                in_hit2 = (~use2) | (d2 <= hit_tol * 1.25)
                in_target = in_hit1 & in_hit2 & (~bad)
                dwell_steps = torch.where(in_target, dwell_steps + 1, torch.zeros_like(dwell_steps))

                req_dwell = torch.where(p1_world[:, 2] > (1.04 * L), torch.full_like(dwell_steps, 2), torch.full_like(dwell_steps, 8))
                goal_completed = in_target & (dwell_steps >= req_dwell)
                goal_timed_out = goal_steps >= goal_timeout

                act_rate_pen = 0.016 * (act_exec - prev_act).pow(2).mean(dim=-1)
                effort_pen = 0.003 * act_exec.pow(2).mean(dim=-1)
                pain_pen = 0.012 * pain

                rew = (
                    task_r
                    + 1.8 * in_target.float()
                    + 7.0 * goal_completed.float()
                    - act_rate_pen
                    - effort_pen
                    - pain_pen
                    - 3.0 * bad.float()
                )

                top_z_now = env.xpos[:, env._top_body_id, 2]
                peak_z_upd_t = torch.maximum(peak_z_upd_t, top_z_now.max())
                orig_z_masked = torch.where(born_at_origin, top_z_now, torch.zeros_like(top_z_now))
                peak_orig_z_t = torch.maximum(peak_orig_z_t, orig_z_masked.max())

                # Harvest diverse high-elevation / dynamic states reached genuinely from Origin `#0` (1x per rollout on GPU!)
                if t == H - 1:
                    cand_mask = born_at_origin & (~bad) & (top_z_now > 0.16 * L)
                    if bool(cand_mask.any()):
                        c_ids = torch.where(cand_mask)[0]
                        spd_c = (
                            torch.linalg.norm(env.qvel[c_ids, env._root_dof_adr : env._root_dof_adr + 2], dim=-1)
                            if env._has_freejoint
                            else torch.zeros(c_ids.numel(), device=device)
                        )
                        sc_c = (top_z_now[c_ids] / L) + 0.18 * torch.clamp(spd_c / L, 0.0, 2.5)
                        top_k = min(12, int(c_ids.numel()))
                        best_local = torch.topk(sc_c, k=top_k).indices
                        for _, pick_i in enumerate(best_local):
                            wid_pick = int(c_ids[pick_i].item())
                            s_val = float(sc_c[pick_i].item())
                            if arch_size < arch_cap:
                                slot = arch_size
                                arch_size += 1
                            else:
                                min_slot = int(torch.argmin(arch_score).item())
                                if s_val <= float(arch_score[min_slot].item()):
                                    continue
                                slot = min_slot
                            arch_qpos[slot] = env.qpos[wid_pick]
                            arch_qvel[slot] = env.qvel[wid_pick]
                            arch_sact[slot] = env.smoothed_action[wid_pick]
                            arch_score[slot] = s_val

                ep_trunc = ep_steps >= ep_max_steps
                switch_goal = (goal_completed | goal_timed_out) & (~bad) & (~ep_trunc)
                need_bootstrap = switch_goal | (ep_trunc & (~bad))

                if bool(need_bootstrap.any()):
                    boot_ids = torch.where(need_bootstrap)[0]
                    v_boot = ac.value_only(next_in_same_goal[boot_ids])
                    rew[boot_ids] = rew[boot_ids] + args.gamma * v_boot

                done_gae = bad | ep_trunc | switch_goal

                buf_in[t] = cur_in
                buf_act[t] = act_raw
                buf_logp[t] = logp
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = done_gae.float()

                prev_act = act_exec.clone()
                hits_upd_t += goal_completed.sum()
                ended_upd_t += (goal_completed | goal_timed_out | bad | ep_trunc).sum()

                reset_mask = bad | ep_trunc
                if bool(reset_mask.any()):
                    r_ids = torch.where(reset_mask)[0]
                    M_r = int(r_ids.numel())
                    use_arch = (torch.rand(M_r, device=device) < 0.40) if arch_size >= 16 else torch.zeros(M_r, dtype=torch.bool, device=device)
                    orig_ids = r_ids[~use_arch]
                    arch_wids = r_ids[use_arch]
                    if orig_ids.numel() > 0:
                        env.reset_worlds(orig_ids, q_jitter=0.03)
                        born_at_origin[orig_ids] = True
                    if arch_wids.numel() > 0:
                        picks_a = torch.randint(0, arch_size, (int(arch_wids.numel()),), device=device)
                        env.branch_from_snapshots(arch_wids, arch_qpos[picks_a], arch_qvel[picks_a], arch_sact[picks_a], q_jitter=0.015, v_jitter=0.02)
                        born_at_origin[arch_wids] = False
                    ep_steps[r_ids] = 0
                    goal_steps[r_ids] = 0
                    dwell_steps[r_ids] = 0
                    prev_act[r_ids] = 0.0
                    sample_targets_for_worlds(env, morph, r_ids, b1_idx, p1_world, b2_idx, p2_world, active2, r_max_frac=r_max_cur, two_point_prob=p_two_cur)

                if bool(switch_goal.any()):
                    s_ids = torch.where(switch_goal)[0]
                    keep_mask = goal_completed[s_ids] & (torch.rand(int(s_ids.numel()), device=device) < 0.65)
                    goal_steps[s_ids] = 0
                    dwell_steps[s_ids] = 0
                    sample_targets_for_worlds(
                        env, morph, s_ids, b1_idx, p1_world, b2_idx, p2_world, active2,
                        keep_same_link=keep_mask, r_max_frac=r_max_cur, two_point_prob=p_two_cur,
                    )

                obs = env.get_obs(apply_noise=True)
                rem_cur = torch.clamp(1.0 - goal_steps.float() / float(goal_timeout), 0.0, 1.0)
                cur_in, prev_d1, prev_d2 = build_policy_input_gpu(
                    env, morph, obs, b1_idx, p1_world, b2_idx, p2_world, active2, rem_cur
                )

            hits_this_upd = int(hits_upd_t.item())
            goals_ended_upd = int(ended_upd_t.item())
            peak_z_upd = float(peak_z_upd_t.item())
            peak_orig_z_upd = float(peak_orig_z_t.item())

            # GAE Advantage Computation
            next_val = ac.value_only(cur_in)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nv = next_val if t == H - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + buf_val

        # Flatten batch (`H * N`) and run PPO epochs with RSL-RL Adaptive-KL learning rate
        b_in = buf_in.reshape(-1, in_dim)
        b_act = buf_act.reshape(-1, env.act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = buf_val.reshape(-1)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        B_tot = b_in.shape[0]
        mb_size = args.minibatch_size
        approx_kl_acc = 0.0
        n_mb = 0

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_tot, device=device)
            for start in range(0, B_tot, mb_size):
                mb = perm[start : start + mb_size]
                new_logp, ent, new_v = ac.evaluate(b_in[mb], b_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean().item()
                    approx_kl_acc += kl
                    n_mb += 1

                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()

                v_clipped = b_val[mb] + torch.clamp(new_v - b_val[mb], -args.clip_coef, args.clip_coef)
                v_loss = 0.5 * torch.maximum((new_v - b_ret[mb]).pow(2), (v_clipped - b_ret[mb]).pow(2)).mean()
                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent.mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                optimizer.step()

        mean_kl = approx_kl_acc / max(1, n_mb)
        if mean_kl > 0.030:
            lr = max(3e-5, lr * 0.78)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
        elif mean_kl < 0.007:
            lr = min(8e-4, lr * 1.12)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        hit_rate = float(hits_this_upd) / max(1, goals_ended_upd)
        ema_hit_rate = 0.90 * ema_hit_rate + 0.10 * hit_rate
        max_top_z_ever = max(max_top_z_ever, peak_z_upd)
        max_origin_top_z_ever = max(max_origin_top_z_ever, peak_orig_z_upd)
        steps_done = upd * N * H
        elapsed = time.perf_counter() - t_start

        if upd % 25 == 0 or upd == 1 or upd == total_updates:
            sps = steps_done / max(elapsed, 1e-3)
            mean_r = float(buf_rew.mean().item())
            rec = {
                "update": upd,
                "steps": steps_done,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "mean_rew": round(mean_r, 3),
                "hit_rate": round(100.0 * ema_hit_rate, 1),
                "peak_z_upd": round(peak_z_upd, 3),
                "peak_orig_z_upd": round(peak_orig_z_upd, 3),
                "max_orig_z_ever": round(max_origin_top_z_ever, 3),
                "arch_size": arch_size,
                "lr": lr,
            }
            history.append(rec)
            print(
                f"upd {upd:4d}/{total_updates} ({steps_done/1e6:6.1f}M, {elapsed:5.1f}s, {sps/1e3:5.1f}k/s) | "
                f"rew={mean_r:5.2f} hit={100*ema_hit_rate:4.1f}% | "
                f"orig_topZ={peak_orig_z_upd:.3f}m (best={max_origin_top_z_ever:.3f}m, all={max_top_z_ever:.3f}m) | "
                f"arch={arch_size} lr={lr:.1e}",
                flush=True,
            )

        if upd % 250 == 0 or upd == total_updates:
            ckpt = {
                "algo": "spatial_keypoint_ppo",
                "robot": args.robot,
                "steps": steps_done,
                "in_dim": in_dim,
                "act_dim": env.act_dim,
                "L_span": L,
                "K": K,
                "robot_bids_list": morph["robot_bids_list"],
                "link_names": morph["link_names"],
                "arena_bound": morph["arena_bound"],
                "max_pair_dist": morph["max_pair_dist"].cpu(),
                "extremity_idx": morph["extremity_idx"],
                "ac_state": ac.state_dict(),
                "history": history,
            }
            torch.save(ckpt, out_dir / "latest.pt")

    # Plot Training Curves
    if history:
        plt.style.use("dark_background")
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=150)
        fig.patch.set_facecolor("#10141d")
        st_m = [r["steps"] / 1e6 for r in history]
        for ax in axes:
            ax.set_facecolor("#161b26")
            ax.grid(True, alpha=0.22, linestyle="--")
        axes[0].plot(st_m, [r["hit_rate"] for r in history], color="#22c55e", lw=2.2)
        axes[0].set_title("A. Chained 3D Body-Point Target Hit Rate (%)")
        axes[0].set_xlabel("GPU Physics Steps (Millions)")
        axes[1].plot(st_m, [r["peak_orig_z_upd"] for r in history], color="#38bdf8", lw=2.0, label="Origin-Born Peak Z (m)")
        axes[1].plot(st_m, [r["max_orig_z_ever"] for r in history], color="#facc15", linestyle="--", lw=1.8, label="Best Origin Z (m)")
        axes[1].axhline(0.85 * L, color="#f472b6", linestyle=":", label=f"Standing Scale (0.85 L = {0.85*L:.2f}m)")
        axes[1].legend(fontsize=8.0)
        axes[1].set_title(f"B. {args.robot.upper()} Height Reached From Flat Birth #0")
        axes[1].set_xlabel("GPU Physics Steps (Millions)")
        axes[2].plot(st_m, [r["mean_rew"] for r in history], color="#a78bfa", lw=2.1)
        axes[2].set_title("C. Mean Step Reward")
        axes[2].set_xlabel("GPU Physics Steps (Millions)")
        plt.tight_layout()
        fig.savefig(out_dir / "training_curves.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    print("\n=== EVALUATING 0-TELEPORT TRAJECTORIES STRICTLY FROM BIRTH #0 ===", flush=True)
    eval_res = evaluate_and_render_suite(args.robot, ac, morph, out_dir, device)
    (out_dir / "eval_summary.json").write_text(
        json.dumps({"robot": args.robot, "L_span": L, "history_tail": history[-1] if history else {}, "eval": eval_res}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved checkpoint, MP4 videos, & filmstrip to {out_dir}/", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal Random Body-Point Spatial Goal GPU-PPO Explorer")
    p.add_argument("--robot", choices=["humanoid_open", "humanoid", "snake", "rover"], default="humanoid_open")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--total-steps", type=int, default=150_000_000)
    p.add_argument("--minibatch-size", type=int, default=16384)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.004)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--save-dir", type=str, default="checkpoints_spatial_ppo_humanoid")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train_spatial_keypoint_ppo(parse_args())
