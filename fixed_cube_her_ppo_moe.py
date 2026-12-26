"""Hardware-Matched Zero-Timeout `(G x N_hw)` Persistent Bank + Cross-Task HER/GCSL + Transition Map (`v8`).

Implements the hardware-aligned, zero-timeout Transition-Map discovery architecture:
  1. Hardware-Matched Half-Cube (`K_TARGETS = N_hw = 2,048` fixed 3D targets in `[-1.5 L, 1.5 L]^2 x [z_floor+0.035, z_floor+1.5 L]`,
     sorted by `z*` for clean wavefront visibility while remaining 100% i.i.d. uniform).
  2. `[G, N_hw]` Persistent Zero-Timeout Virtual-World Bank (`15 x 2,048 = 30,720` unbroken worlds on `humanoid_neck`,
     `~21 MB` GPU tensor):
     - Full hardware (`2,048` parallel `MJWarp` worlds) runs ONE body part `b` across ALL `2,048` targets simultaneously
       for `H_SLICE = 16` steps, then swaps `bank[b]` out in `< 0.2 ms` and loads the next body part in a Shuffled
       Round-Robin permutation (`np.random.permutation(G)` every pass — exact `1/G` fairness, zero fixed-sequence bias).
     - `K_POOL = 4` distinct body parts are pooled into every `PPO + GCSL` optimization step (`0` single-body-part drift).
  3. Zero Timeout & Zero Wasted Experience (Solvable AND Unsolvable Targets Both Build the Transition Map!):
     - Unsolved / exterior targets NEVER time out and NEVER reset: non-vanishing `Phi(d) = -ln(d/L + eps) - 0.85*(d/L)`
       + Basin-Hopping Lévy kicks pull each body part against the physical outer envelope, streaming all visited states,
       directed edges `(u -> v)` (with executable `(b, p*_rel, dt)` puppet-string handles!), and Cross-Task Hindsight
       `(b', k')` hits into the shared policy and Transition Map.
     - When a virtual world `(b, w)` DOES solve its target from node `u`, it records `(b, w)` + edge `(u -> v)` and
       re-branches from another discovered Transition-Map node `u'` (preferring low-out-degree / prone / frontier poses)
       to expand all-pairs connectivity across the map.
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
import torch.nn.functional as F

from blind_env import BlindRobotEnv
from spatial_keypoint_ppo import (
    FATIGUE_LAMBDA,
    GPURunningMeanStd,
    LOG_EPS,
    RECENTER_DIST,
    Z_TRY_DIM,
    _add_3d_target_markers,
    _atomic_save_checkpoint,
    _mlp,
    active_point_world_cpu,
    compute_horizontal_heading_cpu,
    compute_horizontal_heading_gpu,
    introspect_morphology,
    quat_rotate_gpu,
    step_basin_hopping_levy_cpu,
    step_basin_hopping_levy_gpu,
    update_muscle_fatigue_cpu,
    update_pid_integral_cpu,
    update_pid_integral_gpu,
)
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv

H_SLICE_DEFAULT = 16        # 16 ticks (0.64s) per body-part hardware slice
K_POOL_DEFAULT = 4          # Pool 4 distinct body parts per PPO+GCSL update (zero single-part drift!)
SOLVE_TOL_V8 = 0.038        # 3.8% of L_span (~4.5cm) + calm relative speed
SOLVE_HOLD_TICKS = 15       # 0.60s (15 consecutive ticks) of quiet low-pain hold to graduate & re-branch
HER_TOL_V8 = 0.042          # 4.2% of L_span (~5.0cm) calm cross-task hindsight capture radius
HER_MIN_TRAVEL_FRAC = 0.085 # Body part b' must genuinely move >= 8.5% L (~10cm) into target k'
HER_SNIP_LEN = 12           # 12-tick (0.48s) causal approach+hold snippet within each 16-tick slice
HER_BUF_CAP = 32768         # GPU ring buffer of relabeled (obs, act) hindsight & solved demonstrations


# ----------------------------------------------------------------------
# 1. Hardware-Matched Half-Cube Targets & Coordinate Transforms
# ----------------------------------------------------------------------

def build_fixed_half_cube_targets(
    L_span: float,
    z_floor: float,
    num_targets: int,
    grid_seed: int = 202608,
) -> np.ndarray:
    """Uniformly sample `num_targets = N_hw` fixed 3D targets in `[-1.5 L, 1.5 L]^2 x [z_floor+0.035, z_floor+1.5 L]`.

    Sorted monotonically by `z*` (preserving the exact i.i.d. uniform set!) so column `0..N_hw-1` visualizes
    the vertical wavefront from floor to sky.
    """
    rng = np.random.default_rng(grid_seed)
    half_xy = 1.5 * float(L_span)
    z_lo = float(z_floor) + 0.035
    z_hi = float(z_floor) + 1.5 * float(L_span)
    dx = rng.uniform(-half_xy, half_xy, size=(num_targets,)).astype(np.float32)
    dy = rng.uniform(-half_xy, half_xy, size=(num_targets,)).astype(np.float32)
    tz = rng.uniform(z_lo, z_hi, size=(num_targets,)).astype(np.float32)
    pts = np.stack([dx, dy, tz], axis=-1)
    order = np.argsort(pts[:, 2], kind="mergesort")
    return pts[order].copy()


def anchor_rel_to_world_gpu(
    anchor_xy: torch.Tensor,
    anchor_cos: torch.Tensor,
    anchor_sin: torch.Tensor,
    rel_pts: torch.Tensor,
    arena_bound: float = 1e6,
) -> torch.Tensor:
    dx, dy, tz = rel_pts[..., 0], rel_pts[..., 1], rel_pts[..., 2]
    wx = anchor_xy[..., 0] + anchor_cos * dx - anchor_sin * dy
    wy = anchor_xy[..., 1] + anchor_sin * dx + anchor_cos * dy
    if arena_bound < 1e5:
        wx = torch.clamp(wx, -arena_bound, arena_bound)
        wy = torch.clamp(wy, -arena_bound, arena_bound)
    return torch.stack([wx, wy, tz], dim=-1)


def anchor_rel_to_world_cpu(
    anchor_xy: np.ndarray,
    anchor_cos: float,
    anchor_sin: float,
    rel_pt: np.ndarray,
    arena_bound: float = 1e6,
) -> np.ndarray:
    wx = float(anchor_xy[0]) + anchor_cos * float(rel_pt[0]) - anchor_sin * float(rel_pt[1])
    wy = float(anchor_xy[1]) + anchor_sin * float(rel_pt[0]) + anchor_cos * float(rel_pt[1])
    if arena_bound < 1e5:
        wx = float(np.clip(wx, -arena_bound, arena_bound))
        wy = float(np.clip(wy, -arena_bound, arena_bound))
    return np.array([wx, wy, float(rel_pt[2])], dtype=np.float64)


def world_to_heading_rel_gpu(
    world_pts: torch.Tensor,
    ref_xy: torch.Tensor,
    ref_cos: torch.Tensor,
    ref_sin: torch.Tensor,
) -> torch.Tensor:
    """Transform `(N, ..., 3)` world points into horizontal heading frame `(ref_xy, ref_cos, ref_sin)`."""
    if world_pts.ndim == 3:
        rx = world_pts[:, :, 0] - ref_xy[:, 0:1]
        ry = world_pts[:, :, 1] - ref_xy[:, 1:2]
        c, s = ref_cos.unsqueeze(1), ref_sin.unsqueeze(1)
        return torch.stack([c * rx + s * ry, -s * rx + c * ry, world_pts[:, :, 2]], dim=-1)
    rx = world_pts[:, 0] - ref_xy[:, 0]
    ry = world_pts[:, 1] - ref_xy[:, 1]
    return torch.stack([ref_cos * rx + ref_sin * ry, -ref_sin * rx + ref_cos * ry, world_pts[:, 2]], dim=-1)


def all_geom_centers_world_gpu(
    body_xpos: torch.Tensor,
    body_xquat: torch.Tensor,
    geom_link_idx: torch.Tensor,
    geom_pos_local: torch.Tensor,
) -> torch.Tensor:
    N = body_xpos.shape[0]
    G = geom_link_idx.shape[0]
    bx = body_xpos[:, geom_link_idx]
    bq = body_xquat[:, geom_link_idx]
    rl = geom_pos_local.unsqueeze(0).expand(N, G, 3)
    return bx + quat_rotate_gpu(bq, rl)


def all_geom_centers_world_cpu(
    data: mujoco.MjData,
    robot_bids_list: list[int],
    geom_link_idx_np: np.ndarray,
    geom_pos_np: np.ndarray,
) -> np.ndarray:
    G = len(geom_link_idx_np)
    out = np.zeros((G, 3), dtype=np.float64)
    for g in range(G):
        out[g] = active_point_world_cpu(data, robot_bids_list, int(geom_link_idx_np[g]), geom_pos_np[g])
    return out


def compute_hybrid_phi_gpu(d_phase: torch.Tensor, L: float) -> torch.Tensor:
    """Non-vanishing linear + log closeness potential `Phi(d) = -ln(d/L + eps) - 0.85 * (d/L)`."""
    u = d_phase / L
    return -torch.log(u + LOG_EPS) - 0.85 * u


def compute_hybrid_phi_cpu(d_phase: float, L: float) -> float:
    u = d_phase / L
    return -math.log(u + LOG_EPS) - 0.85 * u


# ----------------------------------------------------------------------
# 2. Protected-Scale Multi-Task Actor-Critic
# ----------------------------------------------------------------------

class FixedCubeActorCritic(nn.Module):
    """Multi-task Neural Mixture-of-Experts (E experts) + State-Dependent std(s) + EM-GCSL (zero blurring!)."""

    def __init__(
        self,
        in_dim: int,
        intr_dim: int,
        act_dim: int,
        z_dim: int = Z_TRY_DIM,
        hidden: tuple[int, ...] = (512, 256, 256),
        num_experts: int = 8,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.intr_dim = intr_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.num_experts = int(num_experts)
        self.base_dim = in_dim - z_dim

        self.obs_rms = GPURunningMeanStd((intr_dim,))
        trunk_layers: list[nn.Module] = []
        prev = self.base_dim
        for h in hidden:
            trunk_layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ELU()])
            prev = h
        self.actor_trunk = nn.Sequential(*trunk_layers)

        # E specialized expert heads + learned router + state-dependent log_std(s)
        self.expert_means = nn.Linear(prev, self.num_experts * act_dim)
        nn.init.orthogonal_(self.expert_means.weight, gain=0.04)
        nn.init.zeros_(self.expert_means.bias)

        self.router = nn.Linear(prev, self.num_experts)
        nn.init.orthogonal_(self.router.weight, gain=0.10)
        nn.init.zeros_(self.router.bias)

        self.logstd_head = nn.Linear(prev, act_dim)
        nn.init.orthogonal_(self.logstd_head.weight, gain=0.02)
        nn.init.constant_(self.logstd_head.bias, -0.55)

        self.strategy_head = nn.Linear(prev, act_dim * z_dim)
        nn.init.orthogonal_(self.strategy_head.weight, gain=0.40)
        nn.init.zeros_(self.strategy_head.bias)

        self.critic = _mlp(in_dim, hidden, 1)

    def _prep_base_and_z(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        intr_norm = self.obs_rms.normalize(raw_in[:, : self.intr_dim])
        goal_part = torch.clamp(raw_in[:, self.intr_dim : self.base_dim], -6.0, 6.0)
        z_try = torch.clamp(raw_in[:, self.base_dim :], -4.0, 4.0)
        return torch.cat([intr_norm, goal_part], dim=-1), z_try

    def _forward_moe(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        base_cat, z_try = self._prep_base_and_z(raw_in)
        h = self.actor_trunk(base_cat)
        G_mat = torch.tanh(self.strategy_head(h)).view(-1, self.act_dim, self.z_dim)
        strat_shift = torch.bmm(G_mat, z_try.unsqueeze(-1)).squeeze(-1)  # (B, A)

        exp_logits = self.expert_means(h).view(-1, self.num_experts, self.act_dim)
        exp_mu = torch.tanh(exp_logits + 0.85 * strat_shift.unsqueeze(1))  # (B, E, A)

        r_logits = self.router(h)  # (B, E)
        r_probs = F.softmax(r_logits, dim=-1)  # (B, E)
        mu = torch.sum(r_probs.unsqueeze(-1) * exp_mu, dim=1)  # (B, A)

        log_std = torch.clamp(self.logstd_head(h), math.log(0.08), math.log(0.95))
        std = log_std.exp()
        return mu, std, exp_mu, r_logits, torch.cat([base_cat, z_try], dim=-1)

    def forward_mu_and_critic_in(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, _, _, _, critic_in = self._forward_moe(raw_in)
        return mu, critic_in

    def forward_mu_only(self, raw_in: torch.Tensor) -> torch.Tensor:
        mu, _, _, _, _ = self._forward_moe(raw_in)
        return mu

    def em_gcsl_loss(self, h_in: torch.Tensor, h_act: torch.Tensor, h_w: torch.Tensor) -> torch.Tensor:
        """Responsibility-weighted (EM) MoE imitation loss — routes conflicting modes to distinct experts (zero blurring!)."""
        _, _, exp_mu, r_logits, _ = self._forward_moe(h_in)
        # Per-expert MSE (B, E)
        err_e = (exp_mu - h_act.unsqueeze(1)).pow(2).mean(dim=-1)
        # Soft Winner-Take-All responsibility (detached)
        resp = F.softmax(-err_e.detach() / 0.10, dim=-1)
        exp_loss = ((resp * err_e).sum(dim=-1) * h_w).mean()

        # Train router to match responsibilities + gentle load-balance entropy across batch
        log_p = F.log_softmax(r_logits, dim=-1)
        r_probs = log_p.exp()
        router_ce = (-(resp * log_p).sum(dim=-1) * h_w).mean()
        mean_p = r_probs.mean(dim=0)
        balance_loss = (mean_p * torch.log(mean_p + 1e-8)).sum()  # minimize negative entropy -> uniform usage
        return exp_loss + 0.12 * router_ce + 0.03 * balance_loss

    def act_and_value(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, _, _, critic_in = self._forward_moe(raw_in)
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        return a, dist.log_prob(a).sum(dim=-1), self.critic(critic_in).squeeze(-1)

    def evaluate(self, raw_in: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, _, _, critic_in = self._forward_moe(raw_in)
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic(critic_in).squeeze(-1)

    @torch.no_grad()
    def value_only(self, raw_in: torch.Tensor) -> torch.Tensor:
        base_cat, z_try = self._prep_base_and_z(raw_in)
        return self.critic(torch.cat([base_cat, z_try], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, raw_in: torch.Tensor) -> torch.Tensor:
        mu, _, _, _, _ = self._forward_moe(raw_in)
        return mu


# ----------------------------------------------------------------------
# 3. Feature Builders (Zero Timeout -> `age_phase` Replaces Countdown Clock!)
# ----------------------------------------------------------------------

def extract_intrinsic_state_gpu(
    env: UniversalMjWarpEnv,
    L: float,
    blind_obs: torch.Tensor,
    fatigue: torch.Tensor,
    c_pain: torch.Tensor,
    l_pain: torch.Tensor,
) -> torch.Tensor:
    N = env.num_envs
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
    noc_c = torch.log1p(torch.clamp(c_pain, min=0.0)).unsqueeze(-1) / 2.5
    noc_l = torch.log1p(torch.clamp(l_pain, min=0.0)).unsqueeze(-1) / 2.5
    return torch.nan_to_num(
        torch.cat([blind_obs, fatigue, grav_ego, v_ego, w_norm, noc_c, noc_l], dim=-1),
        nan=0.0, posinf=0.0, neginf=0.0,
    )


def compose_v8_input_from_slices_gpu(
    intr_vec: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    x_pt: torch.Tensor,
    dx_1step: torch.Tensor,
    geom_idx: torch.Tensor,
    p_world: torch.Tensor,
    pid_int_ego: torch.Tensor,
    max_phi_so_far: torch.Tensor,
    T_bored: torch.Tensor,
    z_try: torch.Tensor,
    G: int,
    L: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-timeout goal-conditioned input (no expiration clock; timeless closed-loop skill representation!)."""
    oh_g = F.one_hot(geom_idx, num_classes=G).float()
    dp_w = p_world - x_pt
    d_pos = torch.linalg.norm(dp_w, dim=-1)
    d_phase = torch.hypot(d_pos, 2.0 * torch.linalg.norm(dx_1step, dim=-1))

    dp_ego = _quat_rotate_inv(root_quat, dp_w) / L
    dp_tanh = torch.tanh(dp_ego / 1.6)
    dir_ego = _quat_rotate_inv(root_quat, dp_w / (d_pos.unsqueeze(-1) + LOG_EPS * L))
    vel_pt_ego = torch.clamp(_quat_rotate_inv(root_quat, dx_1step / max(dt, 1e-4)) / (2.5 * L), -2.5, 2.5)
    rel_pt_ego = torch.clamp(_quat_rotate_inv(root_quat, x_pt - root_pos) / L, -2.0, 2.0)

    phi_now = compute_hybrid_phi_gpu(d_phase, L)
    record_gap = torch.clamp(max_phi_so_far - phi_now, 0.0, 6.0) / 3.0
    log_d_pos = torch.clamp(torch.log(d_pos / L + LOG_EPS) / 3.5, -2.5, 1.5)
    log_d_phase = torch.clamp(torch.log(d_phase / L + LOG_EPS) / 3.5, -2.5, 1.5)

    meta = torch.stack(
        [
            x_pt[:, 2] / (1.5 * L),
            p_world[:, 2] / (1.5 * L),
            (p_world[:, 2] - x_pt[:, 2]) / (1.5 * L),
            torch.clamp(d_pos / (2.2 * L), 0.0, 2.5),
            log_d_pos,
            log_d_phase,
            torch.clamp(max_phi_so_far / 4.0, -1.5, 2.0),
            record_gap,
            T_bored,
        ],
        dim=-1,
    )
    feat = torch.cat(
        [intr_vec, oh_g, rel_pt_ego, vel_pt_ego, dp_tanh, pid_int_ego, dir_ego, meta, z_try],
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, d_phase, dp_ego


def build_v8_input_cpu(
    env: BlindRobotEnv,
    morph_cpu: dict[str, Any],
    blind_obs_np: np.ndarray,
    fatigue_np: np.ndarray,
    c_pain: float,
    l_pain: float,
    prev_geom_pts_np: np.ndarray,
    cur_geom_pts_np: np.ndarray,
    geom_idx: int,
    p_world_np: np.ndarray,
    pid_int_ego_np: np.ndarray,
    max_phi_so_far: float,
    T_bored: float,
    z_try_np: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, float, float, np.ndarray, np.ndarray]:
    m, d = env.model, env.data
    G = int(morph_cpu["G"])
    L = float(morph_cpu["L_span"])
    dt = float(m.opt.timestep * env.frame_skip)
    root_bid = int(m.body(env._root_name).id)

    root_pos = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    root_quat = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_ego = _quat_rotate_inv(root_quat, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))

    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego = _quat_rotate_inv(root_quat, vw) / L
        w_norm = torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((1, 3), dtype=torch.float32, device=device)
        w_norm = torch.zeros((1, 3), dtype=torch.float32, device=device)

    noc_c = math.log1p(max(0.0, float(c_pain))) / 2.5
    noc_l = math.log1p(max(0.0, float(l_pain))) / 2.5
    intr_vec = torch.cat(
        [
            torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device),
            torch.as_tensor(fatigue_np[None], dtype=torch.float32, device=device),
            grav_ego,
            v_ego,
            w_norm,
            torch.tensor([[noc_c, noc_l]], dtype=torch.float32, device=device),
        ],
        dim=-1,
    )

    x_pt_np = cur_geom_pts_np[geom_idx].copy()
    dx_np = x_pt_np - prev_geom_pts_np[geom_idx]
    feat, d_pos_t, d_phase_t, dp_ego_t = compose_v8_input_from_slices_gpu(
        intr_vec=intr_vec,
        root_pos=root_pos,
        root_quat=root_quat,
        x_pt=torch.as_tensor(x_pt_np[None], dtype=torch.float32, device=device),
        dx_1step=torch.as_tensor(dx_np[None], dtype=torch.float32, device=device),
        geom_idx=torch.tensor([geom_idx], dtype=torch.long, device=device),
        p_world=torch.as_tensor(p_world_np[None], dtype=torch.float32, device=device),
        pid_int_ego=torch.as_tensor(pid_int_ego_np[None], dtype=torch.float32, device=device),
        max_phi_so_far=torch.tensor([max_phi_so_far], dtype=torch.float32, device=device),
        T_bored=torch.tensor([T_bored], dtype=torch.float32, device=device),
        z_try=torch.as_tensor(z_try_np[None], dtype=torch.float32, device=device),
        G=G,
        L=L,
        dt=dt,
    )
    return feat, float(d_pos_t.item()), float(d_phase_t.item()), dp_ego_t.squeeze(0).cpu().numpy(), x_pt_np


# ----------------------------------------------------------------------
# 4. Online Translation-Invariant State Transition Map `G_map = (V, E)`
# ----------------------------------------------------------------------

class OnlineStateTransitionMap:
    """Translation- & yaw-invariant whole-body State Transition Map `G_map = (V, E)` built from all `G x N_hw` worlds.

    - Nodes `u in V` (`|V| <= max_nodes`): real MuJoCo snapshots `(qpos, qvel, sact)` indexed by an ego-invariant
      whole-body descriptor `psi(s)` (`grav_ego[3]`, all `K` link heights `z_k / L`, horizontal link spread `(dx,dy)_ego / L`,
      clamped root linear/angular velocity, and airborne flag — `0` `(x,y)` coordinates, `0` body-name heuristics!).
    - Directed Edges `(u -> v) in E`: recorded from BOTH solvable and unsolvable target trajectories! Stores the
      executable `(body_part b, rel_target_from_u, dur_ticks)` puppet-string handle that drove `u -> v`, enabling
      Floyd-Warshall all-pairs shortest paths, 3-layer commute `k-Medoids` hierarchy, and closed-loop Dijkstra routing.
    """

    def __init__(self, env: UniversalMjWarpEnv, morph: dict[str, Any], max_nodes: int = 220) -> None:
        self.device = env.device
        self.morph = morph
        self.K = int(morph["K"])
        self.G = int(morph["G"])
        self.L = float(morph["L_span"])
        self.r_bids = morph["robot_bids"]
        self.max_nodes = max_nodes
        self.nq = env.nq
        self.nv = env.nv
        self.act_dim = env.act_dim

        # psi(s) dim: grav_ego(3) + link_z(K) + link_xy_ego(2*K) + v_ego(3) + w_ego(3) + airborne(1) = 3*K + 10
        self.psi_dim = 3 * self.K + 10
        self.node_psi = torch.zeros((max_nodes, self.psi_dim), dtype=torch.float32, device=self.device)
        self.node_qpos = torch.zeros((max_nodes, self.nq), dtype=torch.float32, device=self.device)
        self.node_qvel = torch.zeros((max_nodes, self.nv), dtype=torch.float32, device=self.device)
        self.node_sact = torch.zeros((max_nodes, self.act_dim), dtype=torch.float32, device=self.device)
        self.node_top_z = torch.zeros(max_nodes, dtype=torch.float32, device=self.device)
        self.node_grav_x = torch.zeros(max_nodes, dtype=torch.float32, device=self.device)
        self.node_visits = torch.zeros(max_nodes, dtype=torch.float32, device=self.device)
        self.node_branches = torch.zeros(max_nodes, dtype=torch.float32, device=self.device)
        self.num_nodes = 0
        self.voronoi_rad = 0.42

        self.edge_counts = np.zeros((max_nodes, max_nodes), dtype=np.int32)
        self.edge_cost = np.full((max_nodes, max_nodes), np.inf, dtype=np.float32)
        # Executable puppet-string handle per directed edge `(u, v)`
        self.edge_handles: dict[tuple[int, int], dict[str, Any]] = {}
        self.apsp_dist = np.full((max_nodes, max_nodes), np.inf, dtype=np.float32)
        self.apsp_next = np.full((max_nodes, max_nodes), -1, dtype=np.int32)
        self.hub_scores = np.zeros(max_nodes, dtype=np.float32)
        self.hierarchy_summary: dict[str, Any] = {
            "num_nodes": 0, "num_edges": 0, "scc_pct": 100.0, "reach0_pct": 100.0,
            "layers": [0, 0, 0], "top_concepts": [], "prone_nodes": 0, "upright_nodes": 0,
            "unsolvable_assisted_edges": 0,
        }
        self.unsolvable_assisted_edges = 0

    @torch.no_grad()
    def compute_invariant_psi_gpu(self, env: UniversalMjWarpEnv, wids: torch.Tensor | None = None) -> torch.Tensor:
        if wids is None:
            rp = env.xpos[:, env._root_body_id]
            rq = env.xquat[:, env._root_body_id]
            bx = env.xpos[:, self.r_bids]
            qv = env.qvel
            sens = env.sensordata
        else:
            rp = env.xpos[wids, env._root_body_id]
            rq = env.xquat[wids, env._root_body_id]
            bx = env.xpos[wids][:, self.r_bids]
            qv = env.qvel[wids]
            sens = env.sensordata[wids]

        M = rp.shape[0]
        L = self.L
        grav_ego = _quat_rotate_inv(rq, env._grav_world.expand(M, 3))
        link_z = (bx[:, :, 2] - float(self.morph["z_floor"])) / L

        rel_w = bx - rp.unsqueeze(1)
        rq_exp = rq.unsqueeze(1).expand(M, self.K, 4).reshape(M * self.K, 4)
        rel_ego = _quat_rotate_inv(rq_exp, rel_w.reshape(M * self.K, 3)).view(M, self.K, 3)
        link_xy = torch.clamp(rel_ego[:, :, :2].reshape(M, 2 * self.K) / L, -1.5, 1.5)

        if env._has_freejoint:
            fa = env._root_dof_adr
            v_ego = torch.clamp(_quat_rotate_inv(rq, qv[:, fa : fa + 3]) / (1.5 * L), -2.0, 2.0)
            w_ego = torch.clamp(qv[:, fa + 3 : fa + 6] / 6.0, -2.0, 2.0)
        else:
            v_ego = torch.zeros((M, 3), device=self.device)
            w_ego = torch.zeros((M, 3), device=self.device)

        airborne = (sens[:, env._touch_idx].sum(dim=-1, keepdim=True) <= 1e-3).float() * 0.40
        psi = torch.cat([1.35 * grav_ego, 1.60 * link_z, 0.75 * link_xy, 0.45 * v_ego, 0.30 * w_ego, airborne], dim=-1)
        return torch.nan_to_num(psi, nan=0.0, posinf=0.0, neginf=0.0)

    def compute_invariant_psi_cpu(self, env: BlindRobotEnv, morph_cpu: dict[str, Any]) -> np.ndarray:
        m, d = env.model, env.data
        L = float(morph_cpu["L_span"])
        root_bid = int(m.body(env._root_name).id)
        r_bids = morph_cpu["robot_bids_list"]
        rp = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32).unsqueeze(0)
        rq = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32).unsqueeze(0)
        bx = torch.as_tensor(d.xpos[r_bids].copy(), dtype=torch.float32).unsqueeze(0)

        grav_ego = _quat_rotate_inv(rq, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32))
        link_z = (bx[:, :, 2] - float(morph_cpu["z_floor"])) / L
        rel_w = bx - rp.unsqueeze(1)
        rel_ego = _quat_rotate_inv(rq.expand(self.K, 4), rel_w.squeeze(0)).unsqueeze(0)
        link_xy = torch.clamp(rel_ego[:, :, :2].reshape(1, 2 * self.K) / L, -1.5, 1.5)

        if env._root_freejoint_name is not None:
            fa = int(m.joint(env._root_freejoint_name).dofadr[0])
            vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32).unsqueeze(0)
            we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32).unsqueeze(0)
            v_ego = torch.clamp(_quat_rotate_inv(rq, vw) / (1.5 * L), -2.0, 2.0)
            w_ego = torch.clamp(we / 6.0, -2.0, 2.0)
        else:
            v_ego = torch.zeros((1, 3), dtype=torch.float32)
            w_ego = torch.zeros((1, 3), dtype=torch.float32)

        touch_sum = sum(max(0.0, float(d.sensor(s).data[0])) for s in env._sensor_groups["touch"])
        air = torch.tensor([[0.40 if touch_sum <= 1e-3 else 0.0]], dtype=torch.float32)
        psi = torch.cat([1.35 * grav_ego, 1.60 * link_z, 0.75 * link_xy, 0.45 * v_ego, 0.30 * w_ego, air], dim=-1)
        return psi.squeeze(0).numpy()

    @torch.no_grad()
    def seed_origin(self, env: UniversalMjWarpEnv) -> None:
        w0 = torch.tensor([0], dtype=torch.long, device=self.device)
        psi0 = self.compute_invariant_psi_gpu(env, w0)[0]
        self._write_node(0, env, 0, psi0)
        self.num_nodes = 1

    @torch.no_grad()
    def _write_node(self, slot: int, env: UniversalMjWarpEnv, wid: int, psi_vec: torch.Tensor) -> None:
        q = env.qpos[wid].clone()
        if env._has_freejoint:
            q[0] = 0.0
            q[1] = 0.0
        self.node_psi[slot].copy_(psi_vec)
        self.node_qpos[slot].copy_(q)
        self.node_qvel[slot].copy_(env.qvel[wid])
        self.node_sact[slot].copy_(env.smoothed_action[wid])
        self.node_top_z[slot] = env.xpos[wid, env._top_body_id, 2]
        rq = env.xquat[wid : wid + 1, env._root_body_id]
        gx = _quat_rotate_inv(rq, env._grav_world)[0, 0]
        self.node_grav_x[slot] = gx
        self.node_visits[slot] = 1.0
        self.node_branches[slot] = 0.0

    @torch.no_grad()
    def nearest_nodes_gpu(self, psi_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dmat = torch.cdist(psi_batch, self.node_psi[: self.num_nodes])
        min_d, near_u = dmat.min(dim=-1)
        return near_u, min_d

    @torch.no_grad()
    def harvest_states_and_edges_gpu(
        self,
        env: UniversalMjWarpEnv,
        active_b: int,
        w_start_node: torch.Tensor,
        w_target_world: torch.Tensor,
        w_solved_now: torch.Tensor,
        tot_norm_pain: torch.Tensor,
        bad: torch.Tensor,
        max_new_nodes: int = 3,
    ) -> torch.Tensor:
        """Admit novel whole-body states & record directed transitions `(u -> v)` from BOTH solved & unsolved worlds!"""
        psi_all = self.compute_invariant_psi_gpu(env)
        clean = (~bad) & (tot_norm_pain <= 0.72)

        # 1. Admit novel postures (Farthest-First Voronoi admission across all 2,048 worlds!)
        if bool(clean.any()):
            c_ids = torch.where(clean)[0]
            for _ in range(max_new_nodes):
                dmat = torch.cdist(psi_all[c_ids], self.node_psi[: self.num_nodes])
                min_d = dmat.min(dim=-1).values
                best_sub = int(torch.argmax(min_d).item())
                best_dist = float(min_d[best_sub].item())
                if best_dist < self.voronoi_rad:
                    break
                wid = int(c_ids[best_sub].item())
                if self.num_nodes < self.max_nodes:
                    slot = self.num_nodes
                    self.num_nodes += 1
                    self._write_node(slot, env, wid, psi_all[wid])
                else:
                    # Slight radius growth so genuinely extreme outer-envelope states can replace redundant interior pairs
                    self.voronoi_rad = min(1.35, self.voronoi_rad * 1.015)
                    if self.num_nodes > 2:
                        pdist = torch.cdist(self.node_psi[: self.num_nodes], self.node_psi[: self.num_nodes])
                        pdist.fill_diagonal_(999.0)
                        pdist[0, :] = 999.0
                        pdist[:, 0] = 999.0
                        min_pair = float(pdist.min().item())
                        if best_dist > min_pair * 1.30:
                            flat_i = int(torch.argmin(pdist).item())
                            u_a, u_b = flat_i // self.num_nodes, flat_i % self.num_nodes
                            evict = u_a if float(self.node_visits[u_a]) <= float(self.node_visits[u_b]) else u_b
                            if evict > 0:
                                self._write_node(evict, env, wid, psi_all[wid])
                                self.edge_counts[evict, :] = 0
                                self.edge_counts[:, evict] = 0
                                self.edge_cost[evict, :] = np.inf
                                self.edge_cost[:, evict] = np.inf
                                for ek in [k for k in self.edge_handles if k[0] == evict or k[1] == evict]:
                                    del self.edge_handles[ek]
                    break

        # 2. Localize all 2,048 worlds onto `V` and record verified directed transitions `u -> v`!
        v_now, v_dist = self.nearest_nodes_gpu(psi_all)
        in_ball = clean & (v_dist <= 1.35 * self.voronoi_rad)
        if bool(in_ball.any()):
            self.node_visits.index_add_(
                0, v_now[in_ball], torch.ones(int(in_ball.sum().item()), device=self.device)
            )

        trans_mask = in_ball & (v_now != w_start_node) & (w_start_node < self.num_nodes)
        if bool(trans_mask.any()):
            t_wids = torch.where(trans_mask)[0]
            # Compute target offset in current/start heading frame so `(b, rel_p*)` acts as a reusable puppet-string!
            rp_t = env.xpos[t_wids, env._root_body_id]
            rq_t = env.xquat[t_wids, env._root_body_id]
            ct, st = compute_horizontal_heading_gpu(rq_t)
            rel_p_t = world_to_heading_rel_gpu(w_target_world[t_wids], rp_t[:, :2], ct, st).detach().cpu().numpy()

            u_np = w_start_node[t_wids].detach().cpu().numpy()
            v_np = v_now[t_wids].detach().cpu().numpy()
            pn_np = tot_norm_pain[t_wids].detach().cpu().numpy()
            sol_np = w_solved_now[t_wids].detach().cpu().numpy()

            for i in range(len(u_np)):
                u_i, v_i = int(u_np[i]), int(v_np[i])
                if u_i == v_i or u_i >= self.num_nodes or v_i >= self.num_nodes:
                    continue
                c_step = 1.0 + 0.5 * float(pn_np[i])
                prev_n = self.edge_counts[u_i, v_i]
                self.edge_counts[u_i, v_i] = prev_n + 1
                if prev_n == 0:
                    self.edge_cost[u_i, v_i] = c_step
                    if not bool(sol_np[i]):
                        self.unsolvable_assisted_edges += 1
                else:
                    self.edge_cost[u_i, v_i] = 0.85 * self.edge_cost[u_i, v_i] + 0.15 * c_step

                key = (u_i, v_i)
                rp_vec = np.clip(rel_p_t[i], -2.2 * self.L, 2.2 * self.L).astype(np.float32)
                rp_vec[2] = float(np.clip(rel_p_t[i, 2], float(self.morph["z_floor"]) + 0.03, 1.65 * self.L))
                if key not in self.edge_handles or float(pn_np[i]) <= self.edge_handles[key]["pain"] + 0.05:
                    self.edge_handles[key] = {
                        "geom_idx": int(active_b),
                        "rel_target": rp_vec,
                        "dur_ticks": int(H_SLICE_DEFAULT * 2),
                        "pain": float(pn_np[i]),
                        "from_solved": bool(sol_np[i]),
                    }

            # Advance `w_start_node` for worlds that cleanly entered new state region `v_now`
            w_start_node = torch.where(trans_mask, v_now, w_start_node)

        return w_start_node

    @torch.no_grad()
    def sample_rebranch_nodes_gpu(self, n_pick: int) -> torch.Tensor:
        """Select diverse Transition-Map nodes `u'` (preferring low-out-degree / prone / under-branched poses + 15% Birth #0)."""
        if self.num_nodes <= 1 or n_pick <= 0:
            return torch.zeros(max(1, n_pick), dtype=torch.long, device=self.device)[:n_pick]
        V = self.num_nodes
        out_deg = (self.edge_counts[:V, :V] > 0).sum(axis=1).astype(np.float32)
        br = self.node_branches[:V].detach().cpu().numpy()
        gx = self.node_grav_x[:V].detach().cpu().numpy()
        tz = self.node_top_z[:V].detach().cpu().numpy()
        # Inverse out-degree + inverse branch count + bonus for prone/elevated frontier postures
        w = (1.0 / np.sqrt(1.0 + out_deg)) * (1.0 / np.sqrt(1.0 + 0.25 * br))
        w *= (1.0 + 0.65 * (gx > 0.35).astype(np.float32) + 0.60 * np.clip(tz / self.L, 0.0, 1.2))
        w = w / max(float(w.sum()), 1e-8)
        picks = np.random.choice(V, size=n_pick, replace=True, p=w)
        # Keep 15% anchored to Birth #0 so supine-to-everywhere reachability never degrades
        birth_m = np.random.random(n_pick) < 0.15
        picks[birth_m] = 0
        picks_t = torch.as_tensor(picks, dtype=torch.long, device=self.device)
        self.node_branches.index_add_(0, picks_t, torch.ones(n_pick, device=self.device))
        return picks_t

    def run_graph_analysis(self) -> None:
        """Floyd-Warshall All-Pairs Shortest Paths, Origin-SCC Percolation, Hubs, & 3-Layer Commute Hierarchy (`< 1 ms`)."""
        V = self.num_nodes
        if V == 0:
            return
        dist = self.edge_cost[:V, :V].copy()
        nxt = np.where(np.isfinite(dist), np.arange(V, dtype=np.int32)[None, :], -1)
        np.fill_diagonal(dist, 0.0)
        np.fill_diagonal(nxt, np.arange(V, dtype=np.int32))

        for k in range(V):
            cand = dist[:, k : k + 1] + dist[k : k + 1, :]
            imp = cand < (dist - 1e-6)
            nxt = np.where(imp, nxt[:, k : k + 1], nxt)
            dist = np.minimum(dist, cand)

        self.apsp_dist[:V, :V] = dist
        self.apsp_next[:V, :V] = nxt

        reach_from_0 = np.isfinite(dist[0, :])
        reach_to_0 = np.isfinite(dist[:, 0])
        scc_0 = reach_from_0 & reach_to_0

        out_reach = np.isfinite(dist).sum(axis=1).astype(np.float32) / float(max(1, V))
        in_reach = np.isfinite(dist).sum(axis=0).astype(np.float32) / float(max(1, V))
        tz_np = self.node_top_z[:V].detach().cpu().numpy()
        self.hub_scores[:V] = 0.50 * out_reach + 0.30 * in_reach + 0.20 * np.clip(tz_np / self.L, 0.0, 1.2)

        # 3-Layer Recursive Commute k-Medoids (`V -> L1 -> L2 Top Concepts`)
        psi_np = self.node_psi[:V].detach().cpu().numpy()
        p_d = np.linalg.norm(psi_np[:, None, :] - psi_np[None, :, :], axis=-1)
        sym_c = np.minimum(0.5 * (dist + dist.T), 15.0)
        sym_c = np.where(np.isfinite(sym_c), sym_c, 15.0 + 2.0 * p_d)
        k1 = min(V, max(2, int(round(math.sqrt(V) * 1.4))))
        k2 = min(k1, min(10, max(2, int(round(math.sqrt(V) * 0.65)))))

        def _greedy_medoids(d_m: np.ndarray, k_m: int) -> list[int]:
            chosen = [int(np.argmax(self.hub_scores[:V]))]
            min_d = d_m[chosen[0]].copy()
            for _ in range(1, k_m):
                nx_i = int(np.argmax(min_d))
                chosen.append(nx_i)
                min_d = np.minimum(min_d, d_m[nx_i])
            return chosen

        med1 = _greedy_medoids(sym_c, k1)
        med2 = sorted(_greedy_medoids(sym_c, k2), key=lambda u: -float(self.hub_scores[u]))

        gx_np = self.node_grav_x[:V].detach().cpu().numpy()
        n_edges = int((self.edge_counts[:V, :V] > 0).sum())
        self.hierarchy_summary = {
            "num_nodes": int(V),
            "num_edges": n_edges,
            "scc_pct": round(100.0 * float(scc_0.mean()), 1),
            "reach0_pct": round(100.0 * float(reach_from_0.mean()), 1),
            "layers": [int(V), int(len(med1)), int(len(med2))],
            "top_concepts": [int(u) for u in med2],
            "prone_nodes": int((gx_np > 0.35).sum()),
            "upright_nodes": int((tz_np > 0.62 * self.L).sum()),
            "unsolvable_assisted_edges": int(self.unsolvable_assisted_edges),
        }

    def export_state(self) -> dict[str, Any]:
        V = self.num_nodes
        ser_handles = [
            {
                "u": int(u),
                "v": int(v),
                "geom_idx": int(h["geom_idx"]),
                "rel_target": h["rel_target"].tolist(),
                "dur_ticks": int(h["dur_ticks"]),
                "pain": round(float(h["pain"]), 4),
                "from_solved": bool(h["from_solved"]),
            }
            for (u, v), h in self.edge_handles.items()
            if u < V and v < V
        ]
        return {
            "num_nodes": V,
            "voronoi_rad": self.voronoi_rad,
            "node_psi": self.node_psi[:V].detach().cpu(),
            "node_qpos": self.node_qpos[:V].detach().cpu(),
            "node_qvel": self.node_qvel[:V].detach().cpu(),
            "node_sact": self.node_sact[:V].detach().cpu(),
            "node_top_z": self.node_top_z[:V].detach().cpu(),
            "node_grav_x": self.node_grav_x[:V].detach().cpu(),
            "node_visits": self.node_visits[:V].detach().cpu(),
            "node_branches": self.node_branches[:V].detach().cpu(),
            "edge_counts": self.edge_counts[:V, :V].copy(),
            "edge_cost": self.edge_cost[:V, :V].copy(),
            "apsp_dist": self.apsp_dist[:V, :V].copy(),
            "apsp_next": self.apsp_next[:V, :V].copy(),
            "hub_scores": self.hub_scores[:V].copy(),
            "edge_handles": ser_handles,
            "hierarchy_summary": self.hierarchy_summary,
            "unsolvable_assisted_edges": self.unsolvable_assisted_edges,
        }

    def load_state(self, st: dict[str, Any]) -> None:
        V = min(self.max_nodes, int(st.get("num_nodes", 0)))
        self.num_nodes = V
        self.voronoi_rad = float(st.get("voronoi_rad", self.voronoi_rad))
        if V > 0:
            self.node_psi[:V].copy_(st["node_psi"][:V].to(self.device))
            self.node_qpos[:V].copy_(st["node_qpos"][:V].to(self.device))
            self.node_qvel[:V].copy_(st["node_qvel"][:V].to(self.device))
            self.node_sact[:V].copy_(st["node_sact"][:V].to(self.device))
            self.node_top_z[:V].copy_(st["node_top_z"][:V].to(self.device))
            self.node_grav_x[:V].copy_(st["node_grav_x"][:V].to(self.device))
            self.node_visits[:V].copy_(st["node_visits"][:V].to(self.device))
            self.node_branches[:V].copy_(st["node_branches"][:V].to(self.device))
            self.edge_counts[:V, :V] = st["edge_counts"][:V, :V]
            self.edge_cost[:V, :V] = st["edge_cost"][:V, :V]
            if "apsp_dist" in st:
                self.apsp_dist[:V, :V] = st["apsp_dist"][:V, :V]
                self.apsp_next[:V, :V] = st["apsp_next"][:V, :V]
            if "hub_scores" in st:
                self.hub_scores[:V] = st["hub_scores"][:V]
        self.edge_handles.clear()
        for item in st.get("edge_handles", []):
            u, v = int(item["u"]), int(item["v"])
            if u < V and v < V:
                self.edge_handles[(u, v)] = {
                    "geom_idx": int(item["geom_idx"]),
                    "rel_target": np.asarray(item["rel_target"], dtype=np.float32),
                    "dur_ticks": int(item["dur_ticks"]),
                    "pain": float(item.get("pain", 0.0)),
                    "from_solved": bool(item.get("from_solved", False)),
                }
        self.hierarchy_summary = dict(st.get("hierarchy_summary", self.hierarchy_summary))
        self.unsolvable_assisted_edges = int(st.get("unsolvable_assisted_edges", 0))


# ----------------------------------------------------------------------
# 5. Cross-Task Hindsight `GCSL` & Multiplexed Zero-Jump Highlight Recorder
# ----------------------------------------------------------------------

class SliceCrossTaskHindsightRelabeler:
    """Harvests `12`-tick approach+hold cross-task `(b', k')` solves across all `G x N_hw` tasks within each slice."""

    def __init__(
        self,
        num_envs: int,
        G: int,
        intr_dim: int,
        in_dim: int,
        act_dim: int,
        L: float,
        dt: float,
        target_grid_gpu: torch.Tensor,
        slice_len: int,
        device: torch.device,
    ) -> None:
        self.N = num_envs
        self.G = G
        self.K_T = int(target_grid_gpu.shape[0])
        self.intr_dim = intr_dim
        self.in_dim = in_dim
        self.act_dim = act_dim
        self.L = L
        self.dt = dt
        self.target_grid = target_grid_gpu
        self.W = max(slice_len + 2, HER_SNIP_LEN + 2)
        self.device = device

        self.win_intr = torch.zeros((self.W, num_envs, intr_dim), dtype=torch.float32, device=device)
        self.win_root_pos = torch.zeros((self.W, num_envs, 3), dtype=torch.float32, device=device)
        self.win_root_quat = torch.zeros((self.W, num_envs, 4), dtype=torch.float32, device=device)
        self.win_gpts = torch.zeros((self.W, num_envs, G, 3), dtype=torch.float32, device=device)
        self.win_dgpts = torch.zeros((self.W, num_envs, G, 3), dtype=torch.float32, device=device)
        self.win_act = torch.zeros((self.W, num_envs, act_dim), dtype=torch.float32, device=device)
        self.win_len = 0
        self.valid_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.cooldown = torch.zeros((num_envs, G), dtype=torch.long, device=device)

        self.buf_in = torch.zeros((HER_BUF_CAP, in_dim), dtype=torch.float32, device=device)
        self.buf_act = torch.zeros((HER_BUF_CAP, act_dim), dtype=torch.float32, device=device)
        self.buf_weight = torch.ones(HER_BUF_CAP, dtype=torch.float32, device=device)
        self.buf_ptr = 0
        self.buf_size = 0
        self.total_her_snippets = 0
        self.last_gcsl_loss = 0.0

    @torch.no_grad()
    def begin_slice(self) -> None:
        self.win_len = 0
        self.valid_steps.zero_()
        self.cooldown.zero_()

    @torch.no_grad()
    def record_pre_step(
        self,
        intr_vec: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        gpts_world: torch.Tensor,
        dgpts_1step: torch.Tensor,
        act_exec: torch.Tensor,
    ) -> None:
        p = self.win_len % self.W
        self.win_intr[p].copy_(intr_vec)
        self.win_root_pos[p].copy_(root_pos)
        self.win_root_quat[p].copy_(root_quat)
        self.win_gpts[p].copy_(gpts_world)
        self.win_dgpts[p].copy_(dgpts_1step)
        self.win_act[p].copy_(act_exec)
        self.win_len += 1
        self.valid_steps += 1
        self.cooldown = torch.clamp(self.cooldown - 1, min=0)

    @torch.no_grad()
    def on_recenter(self, f_ids: torch.Tensor, shift_xy: torch.Tensor) -> None:
        self.win_root_pos[:, f_ids, 0:2] -= shift_xy.unsqueeze(0)
        self.win_gpts[:, f_ids, :, 0:2] -= shift_xy.unsqueeze(0).unsqueeze(2)

    @torch.no_grad()
    def on_world_rebranched(self, wids: torch.Tensor) -> None:
        self.valid_steps[wids] = 0
        self.cooldown[wids] = 0

    @torch.no_grad()
    def scan_and_harvest_gpu(
        self,
        cur_gpts_world: torch.Tensor,
        cur_dgpts_1step: torch.Tensor,
        anchor_xy: torch.Tensor,
        anchor_cos: torch.Tensor,
        anchor_sin: torch.Tensor,
        comfortable: torch.Tensor,
        task_any_solves: torch.Tensor,
        task_best_err: torch.Tensor,
        arena_bound: float,
        max_harvest: int = 16,
    ) -> tuple[int, float]:
        if self.win_len < HER_SNIP_LEN:
            return 0, 0.0
        L = self.L
        pts_anch = world_to_heading_rel_gpu(cur_gpts_world, anchor_xy, anchor_cos, anchor_sin)
        flat_pts = pts_anch.reshape(self.N * self.G, 3)

        min_dists = torch.empty(self.N * self.G, dtype=torch.float32, device=self.device)
        near_ks = torch.empty(self.N * self.G, dtype=torch.long, device=self.device)
        chunk_sz = 8192
        for st in range(0, flat_pts.shape[0], chunk_sz):
            ed = min(flat_pts.shape[0], st + chunk_sz)
            md, nk = torch.cdist(flat_pts[st:ed], self.target_grid).min(dim=-1)
            min_dists[st:ed] = md
            near_ks[st:ed] = nk

        min_dists = min_dists.view(self.N, self.G)
        near_ks = near_ks.view(self.N, self.G)

        spd_1step = torch.linalg.norm(cur_dgpts_1step, dim=-1)
        d_phase_all = torch.hypot(min_dists, 1.8 * spd_1step)
        idx_start = (self.win_len - HER_SNIP_LEN) % self.W
        travel_dist = torch.linalg.norm(cur_gpts_world - self.win_gpts[idx_start], dim=-1)

        valid_w = comfortable & (self.valid_steps >= HER_SNIP_LEN)
        hit_mask = (
            valid_w.unsqueeze(1)
            & (self.cooldown <= 0)
            & (min_dists <= HER_TOL_V8 * L)
            & (d_phase_all <= 0.050 * L)
            & (travel_dist >= HER_MIN_TRAVEL_FRAC * L)
        )
        if not bool(hit_mask.any()):
            return 0, 0.0

        hit_w, hit_b = torch.where(hit_mask)
        hit_k = near_ks[hit_w, hit_b]
        hit_d = min_dists[hit_w, hit_b]
        self.cooldown[hit_w, hit_b] = 16

        prev_counts = task_any_solves[hit_b, hit_k].float()
        task_any_solves.index_put_(
            (hit_b, hit_k), torch.ones_like(hit_k, dtype=task_any_solves.dtype), accumulate=True
        )
        task_best_err[hit_b, hit_k] = torch.minimum(task_best_err[hit_b, hit_k], hit_d)

        hit_z = self.target_grid[hit_k, 2]
        rarity_w = (1.0 + 1.8 * torch.clamp(hit_z / L, 0.0, 1.6)) / torch.sqrt(1.0 + prev_counts)
        if hit_w.numel() > max_harvest:
            top_idx = torch.topk(rarity_w, k=max_harvest).indices
            hit_w, hit_b, hit_k, hit_z, rarity_w = (
                hit_w[top_idx], hit_b[top_idx], hit_k[top_idx], hit_z[top_idx], rarity_w[top_idx]
            )

        M_h = int(hit_w.numel())
        max_hz = float(hit_z.max().item())
        p_world_her = anchor_rel_to_world_gpu(
            anchor_xy[hit_w], anchor_cos[hit_w], anchor_sin[hit_w], self.target_grid[hit_k], arena_bound=arena_bound
        )

        pid_acc = torch.zeros((M_h, 3), dtype=torch.float32, device=self.device)
        x_s0 = self.win_gpts[idx_start, hit_w, hit_b]
        dx_s0 = self.win_dgpts[idx_start, hit_w, hit_b]
        dph_0 = torch.hypot(torch.linalg.norm(p_world_her - x_s0, dim=-1), 2.0 * torch.linalg.norm(dx_s0, dim=-1))
        max_phi_acc = compute_hybrid_phi_gpu(dph_0, L)
        zero_bored = torch.zeros(M_h, dtype=torch.float32, device=self.device)
        zero_ztry = torch.zeros((M_h, Z_TRY_DIM), dtype=torch.float32, device=self.device)
        norm_rw = torch.clamp(rarity_w, 0.25, 3.0)

        obs_snips, act_snips, w_snips = [], [], []
        for s_i in range(HER_SNIP_LEN):
            t_ptr = (idx_start + s_i) % self.W
            feat_s, _, dph_s, dp_ego_s = compose_v8_input_from_slices_gpu(
                intr_vec=self.win_intr[t_ptr, hit_w],
                root_pos=self.win_root_pos[t_ptr, hit_w],
                root_quat=self.win_root_quat[t_ptr, hit_w],
                x_pt=self.win_gpts[t_ptr, hit_w, hit_b],
                dx_1step=self.win_dgpts[t_ptr, hit_w, hit_b],
                geom_idx=hit_b,
                p_world=p_world_her,
                pid_int_ego=pid_acc,
                max_phi_so_far=max_phi_acc,
                T_bored=zero_bored,
                z_try=zero_ztry,
                G=self.G,
                L=L,
                dt=self.dt,
            )
            pid_acc = update_pid_integral_gpu(pid_acc, dp_ego_s)
            max_phi_acc = torch.maximum(max_phi_acc, compute_hybrid_phi_gpu(dph_s, L))
            obs_snips.append(feat_s)
            act_snips.append(self.win_act[t_ptr, hit_w])
            w_snips.append(norm_rw)

        all_in = torch.cat(obs_snips, dim=0)
        all_act = torch.cat(act_snips, dim=0)
        all_w = torch.cat(w_snips, dim=0)
        K_add = int(all_in.shape[0])
        ins_idx = (torch.arange(K_add, device=self.device) + self.buf_ptr) % HER_BUF_CAP
        self.buf_in[ins_idx] = all_in
        self.buf_act[ins_idx] = all_act
        self.buf_weight[ins_idx] = all_w
        self.buf_ptr = (self.buf_ptr + K_add) % HER_BUF_CAP
        self.buf_size = min(HER_BUF_CAP, self.buf_size + K_add)
        self.total_her_snippets += M_h
        return M_h, max_hz

    def sample_gcsl_batch(self, batch_size: int = 2048) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.buf_size < 256:
            return None
        bs = min(batch_size, self.buf_size)
        idx = torch.randint(0, self.buf_size, (bs,), device=self.device)
        return self.buf_in[idx], self.buf_act[idx], self.buf_weight[idx]


class MultiplexedHighlightRecorder:
    """Dedicated virtual-camera highlight recorder (`4` cameras per body part `b`, `0` swap discontinuities!)."""

    def __init__(
        self,
        robot: str,
        nq: int,
        num_envs: int,
        morph: dict[str, Any],
        device: torch.device,
        window_ticks: int = 160,
        max_clips: int = 48,
    ) -> None:
        self.robot = robot
        self.nq = nq
        self.G = int(morph["G"])
        self.morph = morph
        self.device = device
        self.T = window_ticks
        self.max_clips = max_clips

        # 4 fixed target lanes per body part spanning low, medium, standing, and sky height bands
        self.cam_wids = torch.tensor(
            sorted({
                min(num_envs - 1, int(0.15 * num_envs)),
                min(num_envs - 1, int(0.45 * num_envs)),
                min(num_envs - 1, int(0.72 * num_envs)),
                min(num_envs - 1, int(0.92 * num_envs)),
            }),
            dtype=torch.long,
            device=device,
        )
        self.C_per_g = int(self.cam_wids.numel())
        self.K = self.G * self.C_per_g

        self.ring_qpos = torch.zeros((self.T, self.K, nq), dtype=torch.float32, device=device)
        self.ring_target = torch.zeros((self.T, self.K, 3), dtype=torch.float32, device=device)
        self.ring_pt = torch.zeros((self.T, self.K, 3), dtype=torch.float32, device=device)
        self.ring_temp = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)
        self.ring_top_z = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)
        self.ring_pain = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)
        self.ring_air = torch.zeros((self.T, self.K), dtype=torch.bool, device=device)
        self.ring_err = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)
        self.ring_grav_x = torch.zeros((self.T, self.K), dtype=torch.float32, device=device)

        self.slot_ptr = torch.zeros(self.K, dtype=torch.long, device=device)
        self.slot_filled = torch.zeros(self.K, dtype=torch.long, device=device)
        self.slot_valid = torch.zeros(self.K, dtype=torch.long, device=device)
        self.slot_cooldown = torch.zeros(self.K, dtype=torch.long, device=device)

        self.clips: list[dict[str, Any]] = []
        self.next_id = 0
        self.best_clean_z = 0.16
        self.best_loco_xy = 0.45
        self.best_air_score = 0.0
        self.best_prone_score = 0.35
        self.dirty = False

    def _slots_for_b(self, b: int) -> torch.Tensor:
        base = b * self.C_per_g
        return torch.arange(base, base + self.C_per_g, device=self.device)

    @torch.no_grad()
    def record_slice_step(
        self,
        b: int,
        env: UniversalMjWarpEnv,
        w_target_world: torch.Tensor,
        x_pt_now: torch.Tensor,
        w_T_bored: torch.Tensor,
        top_z_now: torch.Tensor,
        tot_norm_pain: torch.Tensor,
        d_pos: torch.Tensor,
        bad: torch.Tensor,
    ) -> None:
        slots = self._slots_for_b(b)
        cw = self.cam_wids
        ptrs = self.slot_ptr[slots]
        self.ring_qpos[ptrs, slots] = env.qpos[cw]
        self.ring_target[ptrs, slots] = w_target_world[cw]
        self.ring_pt[ptrs, slots] = x_pt_now[cw]
        self.ring_temp[ptrs, slots] = w_T_bored[cw]
        self.ring_top_z[ptrs, slots] = top_z_now[cw]
        self.ring_pain[ptrs, slots] = tot_norm_pain[cw]
        self.ring_air[ptrs, slots] = env.sensordata[cw][:, env._touch_idx].sum(dim=-1) <= 1e-3
        self.ring_err[ptrs, slots] = d_pos[cw]
        rq = env.xquat[cw, env._root_body_id]
        self.ring_grav_x[ptrs, slots] = _quat_rotate_inv(rq, env._grav_world.expand(self.C_per_g, 3))[:, 0]

        self.slot_ptr[slots] = (ptrs + 1) % self.T
        self.slot_filled[slots] = torch.clamp(self.slot_filled[slots] + 1, max=self.T)
        self.slot_valid[slots] = torch.where(bad[cw], torch.zeros_like(self.slot_valid[slots]), self.slot_valid[slots] + 1)
        self.slot_cooldown[slots] = torch.clamp(self.slot_cooldown[slots] - 1, min=0)

    @torch.no_grad()
    def on_recenter(self, b: int, f_ids: torch.Tensor, shift_xy: torch.Tensor) -> None:
        slots = self._slots_for_b(b)
        for c_i in range(self.C_per_g):
            w_id = int(self.cam_wids[c_i].item())
            m = f_ids == w_id
            if bool(m.any()):
                sh = shift_xy[torch.where(m)[0][0]]
                sl = int(slots[c_i].item())
                self.ring_qpos[:, sl, 0:2] -= sh.unsqueeze(0)
                self.ring_target[:, sl, 0:2] -= sh.unsqueeze(0)
                self.ring_pt[:, sl, 0:2] -= sh.unsqueeze(0)

    @torch.no_grad()
    def on_rebranch(self, b: int, branched_wids: torch.Tensor) -> None:
        slots = self._slots_for_b(b)
        for c_i in range(self.C_per_g):
            w_id = int(self.cam_wids[c_i].item())
            if bool((branched_wids == w_id).any()):
                self.slot_valid[slots[c_i]] = 0

    def _extract_slot_clip(self, sl: int) -> dict[str, np.ndarray] | None:
        n = min(int(self.slot_filled[sl].item()), int(self.slot_valid[sl].item()), self.T)
        if n < 64:
            return None
        ptr = int(self.slot_ptr[sl].item())
        idx = ((torch.arange(n, device=self.device) + (ptr - n)) % self.T)
        qp = self.ring_qpos[idx, sl]
        max_jump = float(torch.linalg.norm(qp[1:, 0:2] - qp[:-1, 0:2], dim=-1).max().item())
        if max_jump >= 0.30:
            return None
        return {
            "qpos": qp.detach().cpu().numpy().copy(),
            "target": self.ring_target[idx, sl].detach().cpu().numpy().copy(),
            "pt": self.ring_pt[idx, sl].detach().cpu().numpy().copy(),
            "temp": self.ring_temp[idx, sl].detach().cpu().numpy().copy(),
        }

    def _add_clip(self, sl: int, category: str, title: str, subtitle: str, score: float, steps_done: int, pinned: bool = False) -> bool:
        arrays = self._extract_slot_clip(sl)
        if arrays is None:
            return False
        cid = self.next_id
        self.next_id += 1
        self.clips.append(
            {
                "id": cid, "category": category, "title": title, "subtitle": subtitle,
                "score": float(score), "steps": int(steps_done), "pinned": bool(pinned), **arrays,
            }
        )
        self.slot_cooldown[sl] = 120
        self.dirty = True
        if len(self.clips) > self.max_clips:
            pinned_c = [c for c in self.clips if c["pinned"]]
            if len(pinned_c) > 16:
                keep_ids = {pinned_c[i]["id"] for i in np.linspace(0, len(pinned_c) - 1, 16).astype(int)}
                for c in pinned_c:
                    if c["id"] not in keep_ids:
                        c["pinned"] = False
            unpinned = [c for c in self.clips if not c["pinned"]]
            if unpinned:
                cat_counts: dict[str, int] = {}
                for c in unpinned:
                    cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1
                max_cat = max(cat_counts, key=lambda kc: cat_counts[kc])
                drop = min([c for c in unpinned if c["category"] == max_cat], key=lambda c: c["score"])
                self.clips = [c for c in self.clips if c["id"] != drop["id"]]
        return True

    @torch.no_grad()
    def harvest_for_body_part(self, b: int, steps_done: int, solved_cam_mask: torch.Tensor) -> bool:
        slots = self._slots_for_b(b)
        g_nm = self.morph["geom_names"][b]
        L_sp = float(self.morph["L_span"])
        new_h = False

        if not self.clips and int(self.slot_valid[slots[0]].item()) >= 16:
            sl0 = int(slots[0].item())
            n0 = int(self.slot_valid[sl0].item())
            p0 = int(self.slot_ptr[sl0].item())
            idx0 = ((torch.arange(n0, device=self.device) + (p0 - n0)) % self.T)
            qp0 = self.ring_qpos[idx0, sl0].detach().cpu().numpy().copy()
            self.clips.append(
                {
                    "id": self.next_id, "category": "birth_awakening",
                    "title": f"Step {steps_done/1e6:.2f}M: Birth #0 Supine Awakening",
                    "subtitle": f"First autonomous movements ({g_nm})",
                    "score": 0.1, "steps": int(steps_done), "pinned": True,
                    "qpos": qp0,
                    "target": self.ring_target[idx0, sl0].detach().cpu().numpy().copy(),
                    "pt": self.ring_pt[idx0, sl0].detach().cpu().numpy().copy(),
                    "temp": self.ring_temp[idx0, sl0].detach().cpu().numpy().copy(),
                }
            )
            self.next_id += 1
            self.dirty = True

        for c_i in range(self.C_per_g):
            sl = int(slots[c_i].item())
            n = min(int(self.slot_filled[sl].item()), int(self.slot_valid[sl].item()), self.T)
            if n < 80 or int(self.slot_cooldown[sl].item()) > 0:
                continue
            ptr = int(self.slot_ptr[sl].item())
            idx = ((torch.arange(n, device=self.device) + (ptr - n)) % self.T)
            tz = self.ring_top_z[idx, sl]
            pn = self.ring_pain[idx, sl]
            air = self.ring_air[idx, sl]
            qp = self.ring_qpos[idx, sl]
            err = self.ring_err[idx, sl]
            gx = self.ring_grav_x[idx, sl]
            mean_pn = float(pn.mean().item())
            if mean_pn >= 0.85:
                continue

            # 1. Ground-supported Height Breakthrough
            supp = (~air) & (pn < 0.90)
            if bool(supp.any()):
                pk_z = float(torch.where(supp, tz, torch.zeros_like(tz)).max().item())
                sust = int((supp & (tz >= pk_z - 0.06)).sum().item())
                if sust >= 6 and pk_z >= self.best_clean_z + 0.035:
                    if self._add_clip(
                        sl, "height_breakthrough",
                        f"Step {steps_done/1e6:.1f}M: Clean Height Record {pk_z:.2f}m ({g_nm})",
                        f"peak_topZ={pk_z:.2f}m | mean_pain={mean_pn:.2f} | puppet_body={g_nm}",
                        score=pk_z * 10.0, steps_done=steps_done, pinned=True,
                    ):
                        self.best_clean_z = pk_z
                        new_h = True
                        continue

            # 2. Solved Precision Mastery
            if bool(solved_cam_mask[c_i].item()):
                zt = float(self.ring_target[idx[-1], sl, 2].item())
                min_e = float(err.min().item()) * 100.0
                min_ex = min((c["score"] for c in self.clips if c["category"] == "precision_mastery"), default=0.30)
                if zt > max(0.32, min_ex * 0.92):
                    if self._add_clip(
                        sl, "precision_mastery",
                        f"Step {steps_done/1e6:.1f}M: Half-Cube Target Mastery ({g_nm})",
                        f"target_z*={zt:.2f}m | min_err={min_e:.1f}cm | pain={mean_pn:.2f}",
                        score=zt, steps_done=steps_done,
                    ):
                        continue

            # 3. Prone Recovery / Belly-Down Crawl & Locomotion
            xy_d = float(torch.linalg.norm(qp[-1, 0:2] - qp[0, 0:2]).item())
            if float(gx[:16].mean().item()) > 0.40 and (float(tz[-20:].max().item()) > 0.58 * L_sp or xy_d > 0.65):
                sc_p = float(tz.max().item()) + 0.85 * xy_d
                if sc_p >= self.best_prone_score * 0.92:
                    if self._add_clip(
                        sl, "prone_recovery_crawl",
                        f"Step {steps_done/1e6:.1f}M: Prone Recovery / Crawl ({g_nm})",
                        f"travel={xy_d:.2f}m | peak_topZ={float(tz.max().item()):.2f}m | pain={mean_pn:.2f}",
                        score=sc_p, steps_done=steps_done,
                    ):
                        self.best_prone_score = max(self.best_prone_score, sc_p)
                        continue

            # 4. Airborne Acrobatics (driven by exterior sky targets!)
            n_air = int((air & (tz > 0.28)).sum().item())
            sc_a = n_air + 2.0 * float(tz.max().item())
            if n_air >= 4 and sc_a >= self.best_air_score * 0.94:
                if self._add_clip(
                    sl, "airborne_acrobatics",
                    f"Step {steps_done/1e6:.1f}M: Dynamic Airborne Gesture ({n_air*40}ms flight, {g_nm})",
                    f"airborne={n_air} ticks | peak_topZ={float(tz.max().item()):.2f}m | pain={mean_pn:.2f}",
                    score=sc_a, steps_done=steps_done,
                ):
                    self.best_air_score = max(self.best_air_score, sc_a)
                    continue

            if xy_d > max(0.60, self.best_loco_xy * 0.92):
                if self._add_clip(
                    sl, "locomotion_sprint",
                    f"Step {steps_done/1e6:.1f}M: Locomotion Travel {xy_d:.2f}m ({g_nm})",
                    f"travel={xy_d:.2f}m | mean_topZ={float(tz.mean().item()):.2f}m | pain={mean_pn:.2f}",
                    score=xy_d + 0.35 * float(tz.mean().item()), steps_done=steps_done,
                ):
                    self.best_loco_xy = max(self.best_loco_xy, xy_d)

        return new_h

    def save_atomic(self, path: Path) -> None:
        if not self.clips:
            return
        ordered = sorted(self.clips, key=lambda c: (c["steps"], c["id"]))
        bundle: dict[str, Any] = {"robot": np.array(self.robot)}
        meta_list: list[dict[str, Any]] = []
        for idx_c, c in enumerate(ordered):
            qk, tk, pk, bk = f"qpos_{idx_c:03d}", f"target_{idx_c:03d}", f"pt_{idx_c:03d}", f"temp_{idx_c:03d}"
            bundle[qk] = c["qpos"]
            bundle[tk] = c["target"]
            bundle[pk] = c["pt"]
            bundle[bk] = c["temp"]
            meta_list.append(
                {
                    "id": idx_c, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                    "category": c["category"], "title": c["title"], "subtitle": c["subtitle"],
                    "score": round(float(c["score"]), 4), "steps": int(c["steps"]), "pinned": bool(c["pinned"]),
                }
            )
        bundle["metadata_json"] = np.array(json.dumps(meta_list))
        tmp = path.parent / f".{path.name}.tmp.npz"
        np.savez_compressed(tmp, **bundle)
        os.replace(tmp, path)
        self.dirty = False

    def load_existing(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            b = np.load(path, allow_pickle=False)
            meta = json.loads(str(b["metadata_json"]))
            self.clips.clear()
            for m in meta:
                self.clips.append(
                    {
                        **m,
                        "qpos": b[m["key"]].copy(),
                        "target": b[m["target_key"]].copy(),
                        "pt": b[m["pt_key"]].copy(),
                        "temp": b[m["temp_key"]].copy(),
                    }
                )
            self.next_id = max((c["id"] for c in self.clips), default=-1) + 1
            for c in self.clips:
                if c["category"] == "height_breakthrough":
                    self.best_clean_z = max(self.best_clean_z, float(c["score"]) / 10.0)
        except Exception:
            pass


# ----------------------------------------------------------------------
# 6. Dashboard Plotter & Transition-Map + Half-Cube Evaluator
# ----------------------------------------------------------------------

def plot_v8_dashboard(
    history: list[dict[str, Any]],
    target_grid_np: np.ndarray,
    task_cmd_solves: torch.Tensor,
    task_any_solves: torch.Tensor,
    tmap: OnlineStateTransitionMap,
    morph: dict[str, Any],
    robot: str,
    out_dir: Path,
) -> None:
    if not history:
        return
    L = float(morph["L_span"])
    z_fl = float(morph["z_floor"])
    gnames = morph["geom_names"]
    G = len(gnames)
    K_T = len(target_grid_np)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.4), dpi=150)
    fig.patch.set_facecolor("#10141d")
    st_m = [r["steps"] / 1e6 for r in history]
    for ax in axes.ravel():
        ax.set_facecolor("#161b26")
        ax.grid(True, alpha=0.22, linestyle="--")

    # A. Height & Outer-Boundary Records
    axes[0, 0].plot(st_m, [r["clean_z_rec"] for r in history], color="#38bdf8", lw=2.1, label="Clean Supported Z Record (m)")
    axes[0, 0].plot(st_m, [r["max_cmd_z"] for r in history], color="#22c55e", lw=2.0, label="Max Commanded Solved Z* (m)")
    axes[0, 0].plot(st_m, [r["max_any_z"] for r in history], color="#facc15", ls="--", lw=1.8, label="Max Discovered (Cmd+HER) Z* (m)")
    axes[0, 0].axhline(0.80 * L, color="#f472b6", ls=":", label=f"Standing Scale (0.80L={0.80*L:.2f}m)")
    axes[0, 0].legend(fontsize=7.3)
    axes[0, 0].set_title(f"A. {robot.upper()} Zero-Timeout Height & Envelope Records")
    axes[0, 0].set_xlabel("GPU Physics Steps (Millions)")

    # B. 30,720-Pair Persistent Bank Coverage (Commanded vs. Cmd+Hindsight)
    axes[0, 1].plot(st_m, [r["cmd_cov_pct"] for r in history], color="#22c55e", lw=2.2, label="Commanded Pairs Solved (%)")
    axes[0, 1].plot(st_m, [r["any_cov_pct"] for r in history], color="#38bdf8", ls="--", lw=2.0, label="Discovered (Cmd+HER) (%)")
    for col, key, lbl in [("#94a3b8", "z1_pct", "0-.3L"), ("#60a5fa", "z2_pct", ".3-.6L"),
                          ("#4ade80", "z3_pct", ".6-.9L (Stand)"), ("#facc15", "z4_pct", ".9-1.2L"), ("#f472b6", "z5_pct", "1.2-1.5L")]:
        axes[0, 1].plot(st_m, [r.get(key, 0.0) for r in history], color=col, lw=1.3, alpha=0.85, label=f"Band {lbl}")
    axes[0, 1].legend(fontsize=6.6, ncol=2)
    axes[0, 1].set_title(f"B. {G}x{K_T:,}={G*K_T:,} Persistent Zero-Timeout Bank (%)")
    axes[0, 1].set_xlabel("GPU Physics Steps (Millions)")

    # C. State Transition Map Growth, SCC Percolation, & Unsolvable-Driven Edges!
    axes[0, 2].plot(st_m, [r["map_nodes"] for r in history], color="#38bdf8", lw=2.1, label="Map Nodes |V|")
    axes[0, 2].plot(st_m, [r["map_scc_pct"] for r in history], color="#22c55e", lw=2.0, label="Origin-SCC Percolation (%)")
    axes[0, 2].plot(st_m, [r["map_edges"] / 25.0 for r in history], color="#a78bfa", ls="--", lw=1.8, label="Directed Edges |E| / 25")
    axes[0, 2].plot(st_m, [r["map_unsolv_edges"] / 25.0 for r in history], color="#fb923c", ls=":", lw=1.8, label="Unsolvable-Driven Edges / 25")
    axes[0, 2].legend(fontsize=7.2)
    axes[0, 2].set_title("C. State Transition Map G=(V,E) & Unsolvable Edge Reuse")
    axes[0, 2].set_xlabel("GPU Physics Steps (Millions)")

    # D. Normal Pain, Boredom, & Hindsight GCSL Loss
    axes[1, 0].plot(st_m, [r["mean_boredom"] for r in history], color="#fb923c", lw=1.8, label="Basin-Hopping Boredom T")
    axes[1, 0].plot(st_m, [r["mean_contact_pain"] for r in history], color="#fbbf24", lw=1.9, label="Contact Overload Log-Pain")
    axes[1, 0].plot(st_m, [r["mean_ligament_pain"] for r in history], color="#ef4444", lw=1.9, label="Joint-Stop Ligament Log-Pain")
    axes[1, 0].plot(st_m, [r["gcsl_loss"] for r in history], color="#a78bfa", ls="--", lw=1.7, label="Hindsight GCSL Loss")
    axes[1, 0].legend(fontsize=7.3)
    axes[1, 0].set_title("D. Normal Pain, Basin-Hopping & Hindsight GCSL")
    axes[1, 0].set_xlabel("GPU Physics Steps (Millions)")

    # E. Equal-Hardware Per-Body-Part Solved % Across All N_hw Targets
    cmd_mat = (task_cmd_solves.detach().cpu().numpy() > 0).astype(np.float32)
    any_mat = (task_any_solves.detach().cpu().numpy() > 0).astype(np.float32)
    y_pos = np.arange(G)
    axes[1, 1].barh(y_pos, any_mat.mean(axis=1) * 100.0, color="#38bdf8", alpha=0.45, label="Cmd + Hindsight (%)")
    axes[1, 1].barh(y_pos, cmd_mat.mean(axis=1) * 100.0, color="#22c55e", alpha=0.90, label="Commanded (%)")
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(gnames, fontsize=7.5)
    axes[1, 1].set_xlim(0, 100)
    axes[1, 1].legend(fontsize=7.3)
    axes[1, 1].set_title(f"E. Equal-Hardware Coverage Across All {G} Body Parts (%)")

    # F. Ground-Truth Body-Part x Height-Band Empirical Feasibility Envelope
    tz = target_grid_np[:, 2] - z_fl
    edges = [0.0, 0.30 * L, 0.60 * L, 0.90 * L, 1.20 * L, 1.55 * L]
    heat = np.zeros((G, 5), dtype=np.float32)
    for bi in range(5):
        m_b = (tz >= edges[bi]) & (tz < edges[bi + 1])
        if np.any(m_b):
            heat[:, bi] = any_mat[:, m_b].mean(axis=1) * 100.0
    im = axes[1, 2].imshow(heat, aspect="auto", cmap="viridis", vmin=0.0, vmax=100.0)
    axes[1, 2].set_yticks(y_pos)
    axes[1, 2].set_yticklabels(gnames, fontsize=7.3)
    axes[1, 2].set_xticks(range(5))
    axes[1, 2].set_xticklabels(["0-.3L", ".3-.6L", ".6-.9L", ".9-1.2L", "1.2-1.5L"], fontsize=7.5)
    axes[1, 2].set_title("F. Empirical Reachable Envelope (Cmd+HER % by Height)")
    fig.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    tmp_png = out_dir / "training_curves.tmp.png"
    fig.savefig(tmp_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    os.replace(tmp_png, out_dir / "training_curves.png")


def _pick_best_solved_target(
    target_grid_np: np.ndarray,
    cmd_row: np.ndarray,
    any_row: np.ndarray,
    prefer_z_max: float,
    min_xy: float = 0.0,
) -> int:
    horiz = np.hypot(target_grid_np[:, 0], target_grid_np[:, 1])
    elig = (target_grid_np[:, 2] <= prefer_z_max) & (horiz >= min_xy)
    cmd_ok = (cmd_row > 0) & elig
    if np.any(cmd_ok):
        cands = np.where(cmd_ok)[0]
        return int(cands[int(np.argmax(target_grid_np[cands, 2] + 0.005 * np.minimum(cmd_row[cands], 5)))])
    any_ok = (any_row > 0) & elig
    if np.any(any_ok):
        cands = np.where(any_ok)[0]
        return int(cands[int(np.argmax(target_grid_np[cands, 2]))])
    cands = np.where(elig)[0] if np.any(elig) else np.arange(len(target_grid_np))
    return int(cands[int(np.argmin(np.abs(target_grid_np[cands, 2] - min(prefer_z_max, 0.78))))])


def evaluate_and_render_v8(
    robot: str,
    model_ac: FixedCubeActorCritic,
    target_grid_np: np.ndarray,
    task_cmd_solves: torch.Tensor,
    task_any_solves: torch.Tensor,
    tmap: OnlineStateTransitionMap,
    morph: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    action_smoothing: float = 1.0,
) -> list[dict[str, Any]]:
    """5 Deterministic 0-Teleport Benchmarks: Standing, Face-Down Prone Recovery, Multi-Hop Transition-Map Navigation, High Extremity, & Outer-Boundary Jump/Stretch!"""
    env = BlindRobotEnv(robot=robot, max_steps=0, action_smoothing=action_smoothing, sensor_noise=0.01, randomize_reset=False)
    L = float(morph["L_span"])
    r_bids = morph["robot_bids_list"]
    act_dim = len(env._act_names)
    top_bid = int(env.model.body(env._top_body_name).id)
    root_bid = int(env.model.body(env._root_name).id)
    top_g = int(morph["top_geom_idx"])
    ext_g = int(morph["ext_geom_idx"])
    G = int(morph["G"])
    gnames = morph["geom_names"]
    cmd_np = task_cmd_solves.detach().cpu().numpy()
    any_np = task_any_solves.detach().cpu().numpy()

    k_head_hi = _pick_best_solved_target(target_grid_np, cmd_np[top_g], any_np[top_g], prefer_z_max=0.98 * L)
    k_ext_hi = _pick_best_solved_target(target_grid_np, cmd_np[ext_g], any_np[ext_g], prefer_z_max=1.18 * L)
    # Exterior sky puppet-string target directly overhead (`z* = 1.42 L`) to test reusing unsolvable pull!
    sky_cands = np.where((target_grid_np[:, 2] >= 1.25 * L) & (np.hypot(target_grid_np[:, 0], target_grid_np[:, 1]) <= 0.45 * L))[0]
    k_sky = int(sky_cands[0]) if len(sky_cands) > 0 else (len(target_grid_np) - 1)

    tmap.run_graph_analysis()
    top_concepts = tmap.hierarchy_summary.get("top_concepts", [])

    scenarios = [
        {"name": "birth_upright_target", "title": f"1. Supine Birth #0 -> Solved High Target #{k_head_hi} ({gnames[top_g]} z*={target_grid_np[k_head_hi,2]:.2f}m)", "steps": 320, "prone": False, "mode": "fixed_seq", "seq": [(top_g, k_head_hi)]},
        {"name": "prone_recovery_target", "title": f"2. Face-Down Prone -> Autonomous Recovery to Target #{k_head_hi} ({gnames[top_g]} z*={target_grid_np[k_head_hi,2]:.2f}m)", "steps": 340, "prone": True, "mode": "fixed_seq", "seq": [(top_g, k_head_hi)]},
        {"name": "transition_map_tour", "title": f"3. Closed-Loop Dijkstra Tour Across Transition Map G=({tmap.num_nodes}V, {tmap.hierarchy_summary.get('num_edges',0)}E)", "steps": 440, "prone": False, "mode": "map_dijkstra", "seq": []},
        {"name": "distal_high_gesture", "title": f"4. Supine Birth #0 -> High Extremity Gesture #{k_ext_hi} ({gnames[ext_g]} z*={target_grid_np[k_ext_hi,2]:.2f}m)", "steps": 300, "prone": False, "mode": "fixed_seq", "seq": [(ext_g, k_ext_hi)]},
        {"name": "exterior_sky_envelope", "title": f"5. Unsolvable Exterior Sky Puppet-String #{k_sky} ({gnames[top_g]} z*={target_grid_np[k_sky,2]:.2f}m -> Max Envelope!)", "steps": 320, "prone": False, "mode": "fixed_seq", "seq": [(top_g, k_sky)]},
    ]

    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    npz_bundle: dict[str, Any] = {"robot": np.array(robot)}
    strip_rows: list[np.ndarray] = []

    node_psi_np = tmap.node_psi[: tmap.num_nodes].detach().cpu().numpy() if tmap.num_nodes > 0 else np.zeros((1, tmap.psi_dim), dtype=np.float32)

    for sc_idx, sc in enumerate(scenarios):
        obs, _ = env.reset(seed=42 + sc_idx)
        if sc["prone"] and env._root_freejoint_name is not None:
            qa = int(env.model.joint(env._root_freejoint_name).qposadr[0])
            env.data.qpos[qa + 2] = 0.16
            env.data.qpos[qa + 3 : qa + 7] = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
            env.data.qvel[:] = 0.0
            for _ in range(80):
                mujoco.mj_step(env.model, env.data)
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            obs = env._get_obs()

        rng = np.random.default_rng(800 + sc_idx)
        fatigue_np = np.zeros(act_dim, dtype=np.float32)
        cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, morph["geom_link_idx_np"], morph["geom_pos_np"])
        prev_gpts = cur_gpts.copy()
        cp_cur, lp_cur = env.compute_normal_pain()

        concept_ptr = 0
        goal_node = top_concepts[0] if top_concepts else 0

        def _pick_command() -> tuple[int, np.ndarray, int]:
            nonlocal concept_ptr, goal_node
            anch_xy = env.data.xpos[root_bid, :2].copy()
            c0, s0 = compute_horizontal_heading_cpu(env.data.xquat[root_bid])
            if sc["mode"] == "map_dijkstra" and tmap.num_nodes >= 2 and len(tmap.edge_handles) >= 1:
                psi_cur = tmap.compute_invariant_psi_cpu(env, morph)
                u_cur = int(np.argmin(np.linalg.norm(node_psi_np - psi_cur[None, :], axis=-1)))
                if u_cur == goal_node or not np.isfinite(tmap.apsp_dist[u_cur, goal_node]):
                    if top_concepts:
                        goal_node = int(top_concepts[concept_ptr % len(top_concepts)])
                        concept_ptr += 1
                    else:
                        goal_node = int(rng.integers(0, tmap.num_nodes))
                v_hop = int(tmap.apsp_next[u_cur, goal_node]) if u_cur != goal_node else -1
                if (u_cur, v_hop) in tmap.edge_handles:
                    h = tmap.edge_handles[(u_cur, v_hop)]
                    pw = anchor_rel_to_world_cpu(anch_xy, c0, s0, h["rel_target"], float(morph["arena_bound"]))
                    return int(h["geom_idx"]), pw, max(200, int(h["dur_ticks"]))
            if sc["seq"]:
                gi, ki = sc["seq"][0]
            else:
                gi = int(rng.integers(0, G))
                ki = int(rng.integers(0, len(target_grid_np)))
            pw = anchor_rel_to_world_cpu(anch_xy, c0, s0, target_grid_np[ki], float(morph["arena_bound"]))
            return gi, pw, 360

        g_cur, p_cur, hop_budget = _pick_command()
        d0 = float(np.linalg.norm(p_cur - cur_gpts[g_cur]))
        max_phi = compute_hybrid_phi_cpu(d0, L)
        pid_int = np.zeros(3, dtype=np.float32)
        stall, z_try, z_rem, quench_rem, T_cur = 0, np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
        g_t, fine_dwell = 0, 0

        q_trace, t_trace, pt_trace, temp_trace = [], [], [], []
        z_top_hist, d_pos_hist, pain_hist = [], [], []
        air_ticks, solves_count = 0, 0
        xy0 = env.data.xpos[root_bid, :2].copy()

        for _ in range(sc["steps"]):
            feat, d_pos, d_phase, dp_ego_np, x_pt_np = build_v8_input_cpu(
                env, morph, obs, fatigue_np, cp_cur, lp_cur, prev_gpts, cur_gpts,
                g_cur, p_cur, pid_int, max_phi, T_cur, z_try, device,
            )
            prev_gpts = cur_gpts.copy()
            act = model_ac.act_deterministic(feat).squeeze(0).cpu().numpy()
            obs, _, _, _, info = env.step(act)
            cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, morph["geom_link_idx_np"], morph["geom_pos_np"])
            cp_cur, lp_cur = env.compute_normal_pain()
            fatigue_np = update_muscle_fatigue_cpu(fatigue_np, obs, act_dim)
            pid_int = update_pid_integral_cpu(pid_int, dp_ego_np)

            phi_now = compute_hybrid_phi_cpu(d_phase, L)
            if phi_now > max_phi + 0.015 or d_phase <= 0.045 * L:
                stall, quench_rem = 0, 0
            else:
                stall += 1
            max_phi = max(max_phi, phi_now)
            z_try, z_rem, quench_rem, T_cur = step_basin_hopping_levy_cpu(stall, d_phase, L, z_try, z_rem, quench_rem, rng)

            q_trace.append(env.data.qpos.astype(np.float32).copy())
            t_trace.append(p_cur.astype(np.float32).copy())
            pt_trace.append(x_pt_np.astype(np.float32).copy())
            temp_trace.append(np.float32(T_cur))
            z_top_hist.append(float(env.data.xpos[top_bid, 2]))
            d_pos_hist.append(d_pos)
            pain_hist.append(cp_cur + lp_cur)
            if int(info["observer"]["active_contacts"]) == 0:
                air_ticks += 1

            g_t += 1
            comf_ok = True  # Pain/fatigue OFF: pure goal holding!
            fine_dwell = (fine_dwell + 1) if (d_phase <= SOLVE_TOL_V8 * L and comf_ok) else 0
            if fine_dwell == SOLVE_HOLD_TICKS:
                solves_count += 1

            if sc["mode"] == "map_dijkstra" and (fine_dwell >= SOLVE_HOLD_TICKS or g_t >= hop_budget):
                g_cur, p_cur, hop_budget = _pick_command()
                d0 = float(np.linalg.norm(p_cur - cur_gpts[g_cur]))
                max_phi = compute_hybrid_phi_cpu(d0, L)
                pid_int[:] = 0.0
                stall, z_try[:], z_rem, quench_rem, T_cur, g_t, fine_dwell = 0, 0.0, 0, 0, 0.0, 0, 0

        xy_disp = float(np.linalg.norm(env.data.xpos[root_bid, :2] - xy0))
        final_err_cm = float(np.mean(d_pos_hist[-20:])) * 100.0
        min_err_cm = float(np.min(d_pos_hist)) * 100.0
        mean_pn = float(np.mean(pain_hist))

        renderer = mujoco.Renderer(env.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(env.model, cam)
        cam.distance = 2.05 if robot == "snake" else 2.75
        cam.elevation = -20.0
        cam.azimuth = 128.0
        d_vis = mujoco.MjData(env.model)
        frames: list[np.ndarray] = []
        for t_i, q_i in enumerate(q_trace):
            d_vis.qpos[:] = q_i.astype(np.float64)
            mujoco.mj_forward(env.model, d_vis)
            cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
            cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
            cam.lookat[2] = max(0.24, min(0.76, float(d_vis.xpos[top_bid, 2]) * 0.50))
            renderer.update_scene(d_vis, camera=cam)
            _add_3d_target_markers(renderer.scene, pt_trace[t_i], t_trace[t_i], boredom_temp=float(temp_trace[t_i]))
            frames.append(renderer.render().copy())
        renderer.close()

        mp4_path = vid_dir / f"{sc_idx:02d}_{sc['name']}.mp4"
        with tempfile.TemporaryDirectory() as td:
            for fi, fr in enumerate(frames):
                Image.fromarray(fr).save(Path(td) / f"f_{fi:04d}.png")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-framerate", "25",
                    "-i", str(Path(td) / "f_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path),
                ],
                check=False,
            )

        pick_idx = np.linspace(0, len(frames) - 1, 6).astype(int)
        tiles = []
        for pi in pick_idx:
            im = Image.fromarray(frames[pi]).resize((256, 192), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 256, 22], fill=(14, 18, 28))
            dr.text(
                (5, 4),
                f"t={pi*0.04:.1f}s z={z_top_hist[pi]:.2f}m e={d_pos_hist[pi]*100:.0f}cm p={pain_hist[pi]:.1f}",
                fill=(255, 200, 140) if float(temp_trace[pi]) > 0.25 else (180, 235, 255),
            )
            tiles.append(np.asarray(im))
        row_strip = np.concatenate(tiles, axis=1)
        hdr = Image.new("RGB", (row_strip.shape[1], 44), (16, 21, 33))
        dh = ImageDraw.Draw(hdr)
        sub_txt = (
            f"peak_topZ={max(z_top_hist):.2f}m | final_topZ={np.mean(z_top_hist[-20:]):.2f}m | "
            f"best_err={min_err_cm:.1f}cm | solves={solves_count} | air={air_ticks} | xy={xy_disp:.2f}m | pain={mean_pn:.2f}"
        )
        dh.text((10, 4), sc["title"], fill=(240, 246, 255))
        dh.text((10, 23), sub_txt, fill=(134, 239, 172))
        strip_rows.append(np.concatenate([np.asarray(hdr), row_strip], axis=0))

        qk, tk, pk, bk = f"qpos_{sc_idx:02d}", f"target_{sc_idx:02d}", f"pt_{sc_idx:02d}", f"temp_{sc_idx:02d}"
        npz_bundle[qk] = np.stack(q_trace, axis=0)
        npz_bundle[tk] = np.stack(t_trace, axis=0)
        npz_bundle[pk] = np.stack(pt_trace, axis=0)
        npz_bundle[bk] = np.array(temp_trace, dtype=np.float32)
        results.append(
            {
                "id": sc_idx, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                "category": sc["name"], "title": sc["title"], "subtitle": sub_txt,
                "peak_top_z": round(float(max(z_top_hist)), 3),
                "final_top_z": round(float(np.mean(z_top_hist[-20:])), 3),
                "final_err_cm": round(final_err_cm, 2),
                "min_err_cm": round(min_err_cm, 2),
                "xy_disp": round(xy_disp, 3),
                "mean_normal_pain": round(mean_pn, 3),
                "airborne_ticks": int(air_ticks),
                "solves": int(solves_count),
                "mp4": str(mp4_path),
            }
        )
        print(f"  [EVAL v8] {sc['title']}\n      {sub_txt}", flush=True)

    env.close()
    npz_bundle["metadata_json"] = np.array(json.dumps(results))
    np.savez_compressed(out_dir / "playable_trajectories.npz", **npz_bundle)
    Image.fromarray(np.concatenate(strip_rows, axis=0)).save(out_dir / "showcase_filmstrip.png")
    return results


# ----------------------------------------------------------------------
# 7. Zero-Reset Coordinate Recentering & Main `[G, N_hw]` Training Loop
# ----------------------------------------------------------------------

@torch.no_grad()
def recenter_v8_worlds_gpu(
    b: int,
    env: UniversalMjWarpEnv,
    w_target_world: torch.Tensor,
    w_anchor_xy: torch.Tensor,
    prev_gpts_world: torch.Tensor,
    cur_gpts_world: torch.Tensor,
    her: SliceCrossTaskHindsightRelabeler,
    recorder: MultiplexedHighlightRecorder,
    radius: float = RECENTER_DIST,
) -> int:
    if not env._has_freejoint:
        return 0
    root_xy = env.qpos[:, 0:2]
    far = torch.hypot(root_xy[:, 0], root_xy[:, 1]) > radius
    if not bool(far.any()):
        return 0
    f_ids = torch.where(far)[0]
    shift_xy = env.qpos[f_ids, 0:2].clone()
    env.qpos[f_ids, 0:2] -= shift_xy
    w_target_world[f_ids, 0:2] -= shift_xy
    w_anchor_xy[f_ids] -= shift_xy
    prev_gpts_world[f_ids, :, 0:2] -= shift_xy.unsqueeze(1)
    cur_gpts_world[f_ids, :, 0:2] -= shift_xy.unsqueeze(1)
    her.on_recenter(f_ids, shift_xy)
    recorder.on_recenter(b, f_ids, shift_xy)
    import warp as wp
    import mujoco_warp as mjw
    if env._forward_graph is not None:
        wp.capture_launch(env._forward_graph)
    else:
        mjw.forward(env.mjw_model, env.mjw_data)
    return int(f_ids.numel())


@torch.no_grad()
def launch_mjw_forward(env: UniversalMjWarpEnv) -> None:
    import warp as wp
    import mujoco_warp as mjw
    if env._forward_graph is not None:
        wp.capture_launch(env._forward_graph)
    else:
        mjw.forward(env.mjw_model, env.mjw_data)


def train_fixed_cube_her_ppo(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng_np = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=args.num_envs,
        action_smoothing=args.action_smoothing,
        motor_noise=args.motor_noise,
        sensor_noise=args.sensor_noise,
        device=str(device),
    )
    ext_set_phys = set(env._ext_body_ids)
    r_bids_phys = torch.tensor([bi for bi in range(1, env.model.nbody) if bi not in ext_set_phys], dtype=torch.long, device=device)
    N = env.num_envs
    dt_step = float(env.model.opt.timestep * env.frame_skip)
    morph = introspect_morphology(env)
    K, G, L = int(morph["K"]), int(morph["G"]), float(morph["L_span"])
    r_bids = morph["robot_bids"]
    g_link_idx = morph["geom_link_idx"]
    g_pos_local = morph["geom_pos"]
    ab_lim = float(morph["arena_bound"])
    z_fl = float(morph["z_floor"])

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    highlights_path = out_dir / "highlights.npz"

    # 1. Hardware-Matched Half-Cube Target Grid (`K_T = N_hw` -> World `w` owns Target `w`!)
    target_grid_np = build_fixed_half_cube_targets(L, z_fl, num_targets=N, grid_seed=args.grid_seed)
    target_grid_gpu = torch.as_tensor(target_grid_np, dtype=torch.float32, device=device)
    K_T = N
    ar_n = torch.arange(N, device=device)

    # 2. Ground-Truth `G x N_hw` Scoreboard (`30,720` persistent pairs on `humanoid_neck`!)
    task_cmd_solves = torch.zeros((G, K_T), dtype=torch.int32, device=device)
    task_any_solves = torch.zeros((G, K_T), dtype=torch.int32, device=device)
    task_best_err = torch.full((G, K_T), 9.9, dtype=torch.float32, device=device)

    # 3. Online State Transition Map `G_map = (V, E)` & Multiplexed Highlight Recorder
    tmap = OnlineStateTransitionMap(env, morph, max_nodes=args.max_map_nodes)
    recorder = MultiplexedHighlightRecorder(args.robot, env.nq, N, morph, device=device, max_clips=48)

    # 4. Initialize `[G, N_hw]` Persistent Zero-Timeout World Bank (`~21 MB` on GPU!)
    obs0 = env.reset_all(q_jitter=0.025)
    tmap.seed_origin(env)
    c_p0, l_p0 = env.compute_normal_pain()
    fat0 = torch.zeros((N, env.act_dim), dtype=torch.float32, device=device)
    gpts0 = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link_idx, g_pos_local)
    rp0 = env.xpos[:, env._root_body_id]
    rq0 = env.xquat[:, env._root_body_id]
    c0_h, s0_h = compute_horizontal_heading_gpu(rq0)
    anch0_xy = rp0[:, :2].clone()
    tgt0_world = anchor_rel_to_world_gpu(anch0_xy, c0_h, s0_h, target_grid_gpu, arena_bound=ab_lim)

    bank_qpos = env.qpos.unsqueeze(0).repeat(G, 1, 1).clone()
    bank_qvel = env.qvel.unsqueeze(0).repeat(G, 1, 1).clone()
    bank_sact = env.smoothed_action.unsqueeze(0).repeat(G, 1, 1).clone()
    bank_prev_act = torch.zeros((G, N, env.act_dim), dtype=torch.float32, device=device)
    bank_fatigue = torch.zeros((G, N, env.act_dim), dtype=torch.float32, device=device)
    bank_prev_gpts = gpts0.unsqueeze(0).repeat(G, 1, 1, 1).clone()
    bank_anchor_xy = anch0_xy.unsqueeze(0).repeat(G, 1, 1).clone()
    bank_anchor_cos = c0_h.unsqueeze(0).repeat(G, 1).clone()
    bank_anchor_sin = s0_h.unsqueeze(0).repeat(G, 1).clone()
    bank_target_world = tgt0_world.unsqueeze(0).repeat(G, 1, 1).clone()

    bank_phi0 = torch.zeros((G, N), dtype=torch.float32, device=device)
    for bi in range(G):
        d_bi = torch.linalg.norm(tgt0_world - gpts0[:, bi], dim=-1)
        bank_phi0[bi] = compute_hybrid_phi_gpu(d_bi, L)
    bank_max_phi = bank_phi0.clone()
    bank_pid_int = torch.zeros((G, N, 3), dtype=torch.float32, device=device)
    bank_stall = torch.zeros((G, N), dtype=torch.long, device=device)
    bank_z_try = torch.zeros((G, N, Z_TRY_DIM), dtype=torch.float32, device=device)
    bank_z_rem = torch.zeros((G, N), dtype=torch.long, device=device)
    bank_quench = torch.zeros((G, N), dtype=torch.long, device=device)
    bank_T_bored = torch.zeros((G, N), dtype=torch.float32, device=device)
    bank_dwell = torch.zeros((G, N), dtype=torch.long, device=device)
    bank_start_node = torch.zeros((G, N), dtype=torch.long, device=device)

    intr0 = extract_intrinsic_state_gpu(env, L, obs0, fat0, c_p0, l_p0)
    intr_dim = int(intr0.shape[-1])
    sample_in, _, _, _ = compose_v8_input_from_slices_gpu(
        intr0, rp0, rq0, gpts0[:, 0], torch.zeros_like(gpts0[:, 0]),
        torch.zeros(N, dtype=torch.long, device=device), tgt0_world,
        bank_pid_int[0], bank_max_phi[0], bank_T_bored[0], bank_z_try[0], G, L, dt_step,
    )
    in_dim = int(sample_in.shape[-1])

    H_s = args.slice_steps
    K_p = args.pool_parts
    steps_per_upd = K_p * H_s * N

    ac = FixedCubeActorCritic(
        in_dim=in_dim, intr_dim=intr_dim, act_dim=env.act_dim, z_dim=Z_TRY_DIM, num_experts=args.num_experts
    ).to(device)
    # Decoupled explorer mask (odd worlds can fire gentle multi-scale correlated bursts when bored!)
    is_explorer_w = (torch.arange(N, device=device) % 2) == 1
    burst_rem = torch.zeros(N, dtype=torch.long, device=device)
    burst_dur = torch.ones(N, dtype=torch.long, device=device)
    burst_mode = torch.zeros(N, dtype=torch.long, device=device)
    burst_target = torch.zeros((N, env.act_dim), dtype=torch.float32, device=device)
    burst_freq = torch.ones((N, env.act_dim), dtype=torch.float32, device=device)
    her = SliceCrossTaskHindsightRelabeler(
        num_envs=N, G=G, intr_dim=intr_dim, in_dim=in_dim, act_dim=env.act_dim,
        L=L, dt=dt_step, target_grid_gpu=target_grid_gpu, slice_len=H_s, device=device,
    )
    lr = float(args.lr)
    optimizer = torch.optim.Adam(ac.parameters(), lr=lr, eps=1e-5)

    start_upd = 1
    history: list[dict[str, Any]] = []
    max_top_z_ever = 0.0
    max_cmd_z = float(z_fl + 0.08)
    max_any_z = float(z_fl + 0.08)
    total_graduations = 0
    crazy_level = 0
    max_crazy = 6
    ref_cmd_cov = 0
    ref_max_cmd_z = max_cmd_z
    no_prog_upds = 0

    if args.resume and Path(args.resume).exists():
        r_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(r_ckpt["ac_state"])
        if "opt_state" in r_ckpt:
            optimizer.load_state_dict(r_ckpt["opt_state"])
        lr = float(r_ckpt.get("lr", lr))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        if "target_grid_np" in r_ckpt and len(r_ckpt["target_grid_np"]) == N:
            target_grid_np = r_ckpt["target_grid_np"]
            target_grid_gpu = torch.as_tensor(target_grid_np, dtype=torch.float32, device=device)
            her.target_grid = target_grid_gpu
        if "scoreboard" in r_ckpt:
            sb = r_ckpt["scoreboard"]
            if sb["task_cmd_solves"].shape == (G, K_T):
                task_cmd_solves.copy_(sb["task_cmd_solves"].to(device))
                task_any_solves.copy_(sb["task_any_solves"].to(device))
                task_best_err.copy_(sb["task_best_err"].to(device))
            max_cmd_z = float(sb.get("max_cmd_z", max_cmd_z))
            max_any_z = float(sb.get("max_any_z", max_any_z))
            total_graduations = int(sb.get("total_graduations", 0))
        if "transition_map" in r_ckpt:
            tmap.load_state(r_ckpt["transition_map"])
        if "persistent_bank" in r_ckpt and r_ckpt["persistent_bank"]["qpos"].shape == (G, N, env.nq):
            pb = r_ckpt["persistent_bank"]
            bank_qpos.copy_(pb["qpos"].to(device))
            bank_qvel.copy_(pb["qvel"].to(device))
            bank_sact.copy_(pb["sact"].to(device))
            bank_fatigue.copy_(pb["fatigue"].to(device))
            bank_anchor_xy.copy_(pb["anchor_xy"].to(device))
            bank_anchor_cos.copy_(pb["anchor_cos"].to(device))
            bank_anchor_sin.copy_(pb["anchor_sin"].to(device))
            bank_target_world.copy_(pb["target_world"].to(device))
            bank_phi0.copy_(pb["phi0"].to(device))
            bank_max_phi.copy_(pb["max_phi"].to(device))
            bank_start_node.copy_(pb["start_node"].to(device))
            # Refresh `bank_prev_gpts` cleanly via forward kinematics per body part
            for bi in range(G):
                env.qpos.copy_(bank_qpos[bi])
                env.qvel.copy_(bank_qvel[bi])
                launch_mjw_forward(env)
                bank_prev_gpts[bi].copy_(
                    all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link_idx, g_pos_local)
                )
        recorder.load_existing(highlights_path)
        history = list(r_ckpt.get("history", []))
        steps_prev = int(r_ckpt.get("steps", 0))
        start_upd = (steps_prev // steps_per_upd) + 1
        max_top_z_ever = float(r_ckpt.get("max_top_z_ever", 0.0))
        print(
            f"Resumed v8 Persistent Bank ({G}x{K_T}={G*K_T:,} worlds) & Transition Map (|V|={tmap.num_nodes}) at step {steps_prev:,}",
            flush=True,
        )

    total_updates = max(start_upd, int(args.total_steps // steps_per_upd))

    buf_in = torch.empty((K_p, H_s, N, in_dim), device=device)
    buf_act = torch.empty((K_p, H_s, N, env.act_dim), device=device)
    buf_logp = torch.empty((K_p, H_s, N), device=device)
    buf_rew = torch.empty((K_p, H_s, N), device=device)
    buf_val = torch.empty((K_p, H_s, N), device=device)
    buf_done = torch.empty((K_p, H_s, N), device=device)
    buf_adv = torch.empty((K_p, H_s, N), device=device)
    buf_ret = torch.empty((K_p, H_s, N), device=device)
    buf_onpol = torch.empty((K_p, H_s, N), dtype=torch.bool, device=device)

    tz_rel = target_grid_np[:, 2] - z_fl
    band_masks = [
        torch.as_tensor((tz_rel >= 0.00 * L) & (tz_rel < 0.30 * L), device=device),
        torch.as_tensor((tz_rel >= 0.30 * L) & (tz_rel < 0.60 * L), device=device),
        torch.as_tensor((tz_rel >= 0.60 * L) & (tz_rel < 0.90 * L), device=device),
        torch.as_tensor((tz_rel >= 0.90 * L) & (tz_rel < 1.20 * L), device=device),
        torch.as_tensor(tz_rel >= 1.20 * L, device=device),
    ]

    perm_queue: list[int] = []
    t_start = time.perf_counter()
    steps_at_launch = (start_upd - 1) * steps_per_upd

    print(
        f"Training v8 Hardware-Matched Zero-Timeout Bank ({G} Body Parts x {K_T:,} Targets = {G*K_T:,} Persistent Worlds) ({args.robot}) on {device}\n"
        f"  1. Hardware Cycle : Shuffled Round-Robin across {G} body parts (100% of {N:,} GPU worlds per body part, K_pool={K_p} x H={H_s} pooled PPO!)\n"
        f"  2. Zero Timeout   : Unsolved/exterior pairs NEVER reset; solved pairs re-branch from discovered Transition-Map nodes u'!\n"
        f"  3. Experience Use : Shared Multi-Task PPO + All-{G} Cross-Task Hindsight GCSL + State Transition Map G=(V,E) (|V|<={args.max_map_nodes})\n"
        f"  Live 3D Highlights: Auto-recording {recorder.K} virtual cameras to {highlights_path}\n"
        f"  in_dim={in_dim} (intr_dim={intr_dim}) -> act_dim={env.act_dim} | updates={start_upd}..{total_updates} ({args.total_steps/1e6:.1f}M steps)",
        flush=True,
    )

    for upd in range(start_upd, total_updates + 1):
        peak_z_upd_t = torch.zeros((), dtype=torch.float32, device=device)
        fat_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        cpain_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        lpain_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        bored_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        upd_her_snips = 0
        upd_grads = 0
        new_height_clip = False

        with torch.no_grad():
            for p_idx in range(K_p):
                if not perm_queue:
                    perm_queue = rng_np.permutation(G).tolist()
                b = int(perm_queue.pop())
                b_vec = torch.full((N,), b, dtype=torch.long, device=device)

                # --- SWAP IN persistent zero-timeout state for Body Part `b` (`< 0.15 ms`!) ---
                env.qpos.copy_(bank_qpos[b])
                env.qvel.copy_(bank_qvel[b])
                env.qacc.zero_()
                env.qacc_warmstart.zero_()
                env.smoothed_action.copy_(bank_sact[b])
                env.sensor_drift.zero_()
                launch_mjw_forward(env)

                prev_act = bank_prev_act[b].clone()
                fatigue = bank_fatigue[b].clone()
                prev_gpts = bank_prev_gpts[b].clone()
                w_anchor_xy = bank_anchor_xy[b].clone()
                w_anchor_cos = bank_anchor_cos[b].clone()
                w_anchor_sin = bank_anchor_sin[b].clone()
                w_target_world = bank_target_world[b].clone()
                w_phi0 = bank_phi0[b].clone()
                w_max_phi = bank_max_phi[b].clone()
                w_pid_int = bank_pid_int[b].clone()
                w_stall = bank_stall[b].clone()
                w_z_try = bank_z_try[b].clone()
                w_z_rem = bank_z_rem[b].clone()
                w_quench = bank_quench[b].clone()
                w_T_bored = bank_T_bored[b].clone()
                fine_dwell = bank_dwell[b].clone()
                w_start_node = bank_start_node[b].clone()

                obs = env.get_obs(apply_noise=True)
                cp_c, lp_c = env.compute_normal_pain()
                cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link_idx, g_pos_local)
                cur_dgpts = cur_gpts - prev_gpts
                cur_intr = extract_intrinsic_state_gpu(env, L, obs, fatigue, cp_c, lp_c)
                ac.obs_rms.update(cur_intr[::4])

                cur_in, _, _, last_dp_ego = compose_v8_input_from_slices_gpu(
                    cur_intr, env.xpos[:, env._root_body_id], env.xquat[:, env._root_body_id],
                    cur_gpts[:, b], cur_dgpts[:, b], b_vec, w_target_world,
                    w_pid_int, w_max_phi, w_T_bored, w_z_try, G, L, dt_step,
                )
                her.begin_slice()
                burst_rem.zero_()
                solved_cam_mask = torch.zeros(recorder.C_per_g, dtype=torch.bool, device=device)

                for t in range(H_s):
                    # Decoupled explorer std boost + FULL-STRENGTH multi-scale correlated bursts!
                    act_raw, logp, val = ac.act_and_value(cur_in)
                    if crazy_level > 0:
                        mu_c, std_c, _, _, _ = ac._forward_moe(cur_in)
                        s_boost = torch.where(
                            is_explorer_w.unsqueeze(-1),
                            torch.clamp(std_c * (1.0 + 0.30 * crazy_level), max=1.35),
                            std_c,
                        )
                        act_raw = torch.distributions.Normal(mu_c, s_boost).sample()
                        logp = torch.distributions.Normal(mu_c, std_c).log_prob(act_raw).sum(dim=-1)

                    p_trig = 0.015 + 0.015 * crazy_level
                    start_b = is_explorer_w & (burst_rem == 0) & ((w_stall >= 16) | (w_T_bored > 0.20) | (crazy_level >= 1)) & (fine_dwell == 0) & (torch.rand(N, device=device) < p_trig)
                    if bool(start_b.any()):
                        sb_ids = torch.where(start_b)[0]
                        nb = int(sb_ids.numel())
                        durs = torch.randint(4, min(16, H_s) + 1, (nb,), device=device)
                        burst_rem[sb_ids] = durs
                        burst_dur[sb_ids] = durs
                        burst_mode[sb_ids] = torch.randint(0, 3, (nb,), device=device)
                        raw_u = torch.empty((nb, env.act_dim), device=device).uniform_(-1.0, 1.0)
                        burst_target[sb_ids] = torch.tanh(raw_u * (1.5 + 0.5 * crazy_level))
                        burst_freq[sb_ids] = torch.empty((nb, env.act_dim), device=device).uniform_(0.6, 3.2) * math.pi
                    in_b = burst_rem > 0
                    if bool(in_b.any()):
                        b_ids = torch.where(in_b)[0]
                        amp = min(1.0, 0.85 + 0.04 * crazy_level)
                        ph = 1.0 - (burst_rem[b_ids].float() / burst_dur[b_ids].float().clamp(min=1.0))
                        a_h = burst_target[b_ids] * amp
                        a_o = torch.sin(ph.unsqueeze(-1) * burst_freq[b_ids] + burst_target[b_ids] * math.pi) * amp
                        fs = torch.where(ph < 0.45, torch.full_like(ph, 1.0), torch.full_like(ph, -1.0)).unsqueeze(-1)
                        a_f = torch.sign(burst_target[b_ids]) * fs * amp
                        a_cr = torch.where((burst_mode[b_ids] == 0).unsqueeze(-1), a_h, a_o)
                        a_cr = torch.where((burst_mode[b_ids] == 2).unsqueeze(-1), a_f, a_cr)
                        act_raw = act_raw.clone()
                        act_raw[b_ids] = torch.clamp(a_cr, -1.0, 1.0)
                        lp_b, _, _ = ac.evaluate(cur_in[b_ids], act_raw[b_ids])
                        logp = logp.clone()
                        logp[b_ids] = lp_b
                        burst_rem[b_ids] -= 1
                    act_exec = torch.clamp(act_raw, -1.0, 1.0)

                    her.record_pre_step(
                        intr_vec=cur_intr,
                        root_pos=env.xpos[:, env._root_body_id],
                        root_quat=env.xquat[:, env._root_body_id],
                        gpts_world=cur_gpts,
                        dgpts_1step=cur_dgpts,
                        act_exec=act_exec,
                    )

                    obs_next, dest_pain, bad_env = env.step(act_exec)
                    # Physical-validity guard (zero solver tunneling/rocket exploits, zero pain/fatigue!)
                    min_bz = env.xpos[:, r_bids_phys, 2].min(dim=-1).values
                    root_spd = (
                        torch.linalg.norm(env.qvel[:, env._root_dof_adr : env._root_dof_adr + 3], dim=-1)
                        if env._has_freejoint
                        else torch.zeros_like(min_bz)
                    )
                    bad = bad_env | (min_bz < 0.0) | (root_spd > 10.0)
                    c_pain, l_pain = env.compute_normal_pain()
                    tot_norm_pain = torch.zeros_like(c_pain)  # PAIN OFF!

                    fatigue.zero_()  # FATIGUE OFF!
                    w_pid_int = update_pid_integral_gpu(w_pid_int, last_dp_ego)

                    prev_gpts = cur_gpts
                    cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link_idx, g_pos_local)

                    if ab_lim > 1e5:
                        recenter_v8_worlds_gpu(
                            b, env, w_target_world, w_anchor_xy, prev_gpts, cur_gpts, her, recorder
                        )

                    cur_dgpts = cur_gpts - prev_gpts
                    x_pt_now = cur_gpts[:, b]
                    dx_1step = cur_dgpts[:, b]
                    d_pos = torch.linalg.norm(w_target_world - x_pt_now, dim=-1)
                    d_phase = torch.hypot(d_pos, 2.0 * torch.linalg.norm(dx_1step, dim=-1))
                    phi_t = compute_hybrid_phi_gpu(d_phase, L)

                    comfort_gate = torch.ones_like(phi_t)
                    comfortable = ~bad

                    record_gain = torch.clamp(phi_t - w_max_phi, min=0.0, max=3.0)
                    in_fine_zone = (d_phase <= 0.045 * L) & comfortable
                    improved = (phi_t > w_max_phi + 0.015) | in_fine_zone
                    w_max_phi = torch.maximum(w_max_phi, phi_t)
                    w_stall = torch.where(improved, torch.zeros_like(w_stall), w_stall + 1)
                    w_quench = torch.where(improved, torch.zeros_like(w_quench), w_quench)

                    delta_phi_sust = torch.clamp(phi_t - w_phi0, min=0.0, max=7.5)
                    r_achieve = 4.0 * record_gain
                    r_sustained = 0.25 * delta_phi_sust + 0.60 * in_fine_zone.float()

                    w_T_bored = step_basin_hopping_levy_gpu(w_stall, d_phase, L, w_z_try, w_z_rem, w_quench)
                    bored_acc_t += w_T_bored.mean()

                    top_z_now = env.xpos[:, env._top_body_id, 2]
                    peak_z_upd_t = torch.maximum(peak_z_upd_t, top_z_now.max())

                    recorder.record_slice_step(
                        b, env, w_target_world, x_pt_now, w_T_bored, top_z_now, tot_norm_pain, d_pos, bad
                    )

                    # Harvest mid-slice dynamic postures (jumps/kicks) & end-of-slice transitions into Transition Map!
                    if t in (H_s // 2 - 1, H_s - 1):
                        in_hold_tmp = (d_phase <= SOLVE_TOL_V8 * L) & comfortable
                        w_start_node = tmap.harvest_states_and_edges_gpu(
                            env, b, w_start_node, w_target_world, in_hold_tmp, tot_norm_pain, bad,
                            max_new_nodes=(2 if t == H_s - 1 else 1),
                        )

                    # Cross-Task Hindsight Scan across ALL `G x N_hw` pairs (`t >= 11` has 12 causal approach+hold ticks!)
                    if (t >= HER_SNIP_LEN - 1) and ((t == H_s - 1) or ((t - (HER_SNIP_LEN - 1)) % 6 == 0)):
                        n_her, hz_max = her.scan_and_harvest_gpu(
                            cur_gpts_world=cur_gpts,
                            cur_dgpts_1step=cur_dgpts,
                            anchor_xy=w_anchor_xy,
                            anchor_cos=w_anchor_cos,
                            anchor_sin=w_anchor_sin,
                            comfortable=comfortable,
                            task_any_solves=task_any_solves,
                            task_best_err=task_best_err,
                            arena_bound=ab_lim,
                        )
                        upd_her_snips += n_her
                        max_any_z = max(max_any_z, hz_max)

                    next_intr = extract_intrinsic_state_gpu(env, L, obs_next, fatigue, c_pain, l_pain)
                    next_in_same_goal, _, _, _ = compose_v8_input_from_slices_gpu(
                        next_intr, env.xpos[:, env._root_body_id], env.xquat[:, env._root_body_id],
                        x_pt_now, dx_1step, b_vec, w_target_world,
                        w_pid_int, w_max_phi, w_T_bored, w_z_try, G, L, dt_step,
                    )

                    # Zero-Timeout Graduation Check (NO `goal_expired` ever!)
                    in_hold = (d_phase <= SOLVE_TOL_V8 * L) & comfortable
                    fine_dwell = torch.where(in_hold, fine_dwell + 1, torch.zeros_like(fine_dwell))
                    goal_solved = fine_dwell >= SOLVE_HOLD_TICKS
                    task_best_err[b] = torch.minimum(task_best_err[b], d_pos)
                    solved_cam_mask |= goal_solved[recorder.cam_wids]

                    cp_log = torch.log1p(c_pain)
                    lp_log = torch.log1p(l_pain)

                    # NO pain, NO fatigue, NO power/rate penalties — TRY LIKE CRAZY!
                    rew = (
                        r_achieve
                        + r_sustained
                        + 12.0 * goal_solved.float()
                        - 3.0 * bad.float()
                    )

                    fat_acc_t += fatigue.mean()
                    cpain_acc_t += cp_log.mean()
                    lpain_acc_t += lp_log.mean()

                    if bool((goal_solved & (~bad)).any()):
                        boot_ids = torch.where(goal_solved & (~bad))[0]
                        rew[boot_ids] = rew[boot_ids] + args.gamma * ac.value_only(next_in_same_goal[boot_ids])

                    done_gae = bad | goal_solved
                    buf_in[p_idx, t] = cur_in
                    buf_act[p_idx, t] = act_raw
                    buf_logp[p_idx, t] = logp
                    buf_rew[p_idx, t] = rew
                    buf_val[p_idx, t] = val
                    buf_done[p_idx, t] = done_gae.float()
                    buf_onpol[p_idx, t] = ~in_b
                    prev_act = act_exec.clone()

                    if bool(bad.any()):
                        b_ids = torch.where(bad)[0]
                        fatigue[b_ids] = 0.0
                        prev_act[b_ids] = 0.0
                        w_start_node[b_ids] = 0
                        her.on_world_rebranched(b_ids)
                        cur_gpts[b_ids] = all_geom_centers_world_gpu(
                            env.xpos[b_ids][:, r_bids], env.xquat[b_ids][:, r_bids], g_link_idx, g_pos_local
                        )
                        prev_gpts[b_ids] = cur_gpts[b_ids].clone()
                        cur_dgpts[b_ids] = 0.0

                    # When `(b, w)` SOLVES its target: record & re-branch from another Transition-Map node `u'`!
                    sol_clean = goal_solved & (~bad)
                    if bool(sol_clean.any()):
                        s_wids = torch.where(sol_clean)[0]
                        n_sc = int(s_wids.numel())
                        upd_grads += n_sc
                        total_graduations += n_sc
                        ones_s = torch.ones(n_sc, dtype=torch.int32, device=device)
                        task_cmd_solves[b].index_put_((s_wids,), ones_s, accumulate=True)
                        task_any_solves[b].index_put_((s_wids,), ones_s, accumulate=True)
                        sz_max = float(w_target_world[s_wids, 2].max().item())
                        max_cmd_z = max(max_cmd_z, sz_max)
                        max_any_z = max(max_any_z, sz_max)

                        # Re-branch solved slots to discovered Transition-Map postures `u'` to map all-pairs edges!
                        u_primes = tmap.sample_rebranch_nodes_gpu(n_sc)
                        env.branch_from_snapshots(
                            s_wids,
                            tmap.node_qpos[u_primes],
                            tmap.node_qvel[u_primes],
                            tmap.node_sact[u_primes],
                            q_jitter=0.015,
                            v_jitter=0.02,
                        )
                        fatigue[s_wids] *= 0.25
                        prev_act[s_wids] = env.smoothed_action[s_wids].clone()
                        w_start_node[s_wids] = u_primes
                        her.on_world_rebranched(s_wids)
                        recorder.on_rebranch(b, s_wids)

                        rp_s = env.xpos[s_wids, env._root_body_id]
                        rq_s = env.xquat[s_wids, env._root_body_id]
                        cs_h, ss_h = compute_horizontal_heading_gpu(rq_s)
                        w_anchor_xy[s_wids] = rp_s[:, :2]
                        w_anchor_cos[s_wids] = cs_h
                        w_anchor_sin[s_wids] = ss_h
                        w_target_world[s_wids] = anchor_rel_to_world_gpu(
                            w_anchor_xy[s_wids], cs_h, ss_h, target_grid_gpu[s_wids], arena_bound=ab_lim
                        )

                        cur_gpts[s_wids] = all_geom_centers_world_gpu(
                            env.xpos[s_wids][:, r_bids], env.xquat[s_wids][:, r_bids], g_link_idx, g_pos_local
                        )
                        prev_gpts[s_wids] = cur_gpts[s_wids].clone()
                        cur_dgpts[s_wids] = 0.0
                        fine_dwell[s_wids] = 0
                        w_pid_int[s_wids] = 0.0
                        w_stall[s_wids] = 0
                        w_z_try[s_wids] = 0.0
                        w_z_rem[s_wids] = 0
                        w_quench[s_wids] = 0
                        w_T_bored[s_wids] = 0.0
                        phi_new = compute_hybrid_phi_gpu(
                            torch.linalg.norm(w_target_world[s_wids] - cur_gpts[s_wids, b], dim=-1), L
                        )
                        w_phi0[s_wids] = phi_new
                        w_max_phi[s_wids] = phi_new

                    obs = env.get_obs(apply_noise=True)
                    cp_c, lp_c = env.compute_normal_pain()
                    cur_intr = extract_intrinsic_state_gpu(env, L, obs, fatigue, cp_c, lp_c)
                    cur_in, _, _, last_dp_ego = compose_v8_input_from_slices_gpu(
                        cur_intr, env.xpos[:, env._root_body_id], env.xquat[:, env._root_body_id],
                        cur_gpts[:, b], cur_dgpts[:, b], b_vec, w_target_world,
                        w_pid_int, w_max_phi, w_T_bored, w_z_try, G, L, dt_step,
                    )

                # Per-slice exact infinite-horizon GAE before swapping `bank[b]` out!
                next_val = ac.value_only(cur_in)
                last_gae = torch.zeros(N, device=device)
                for t in reversed(range(H_s)):
                    nv = next_val if t == H_s - 1 else buf_val[p_idx, t + 1]
                    nonterm = 1.0 - buf_done[p_idx, t]
                    delta = buf_rew[p_idx, t] + args.gamma * nv * nonterm - buf_val[p_idx, t]
                    last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                    buf_adv[p_idx, t] = last_gae
                buf_ret[p_idx] = buf_adv[p_idx] + buf_val[p_idx]

                steps_so_far = (upd - 1) * steps_per_upd + (p_idx + 1) * H_s * N
                if recorder.harvest_for_body_part(b, steps_so_far, solved_cam_mask):
                    new_height_clip = True

                # --- SWAP OUT persistent state back into `bank[b]`! ---
                bank_qpos[b].copy_(env.qpos)
                bank_qvel[b].copy_(env.qvel)
                bank_sact[b].copy_(env.smoothed_action)
                bank_prev_act[b].copy_(prev_act)
                bank_fatigue[b].copy_(fatigue)
                bank_prev_gpts[b].copy_(cur_gpts)
                bank_anchor_xy[b].copy_(w_anchor_xy)
                bank_anchor_cos[b].copy_(w_anchor_cos)
                bank_anchor_sin[b].copy_(w_anchor_sin)
                bank_target_world[b].copy_(w_target_world)
                bank_phi0[b].copy_(w_phi0)
                bank_max_phi[b].copy_(w_max_phi)
                bank_pid_int[b].copy_(w_pid_int)
                bank_stall[b].copy_(w_stall)
                bank_z_try[b].copy_(w_z_try)
                bank_z_rem[b].copy_(w_z_rem)
                bank_quench[b].copy_(w_quench)
                bank_T_bored[b].copy_(w_T_bored)
                bank_dwell[b].copy_(fine_dwell)
                bank_start_node[b].copy_(w_start_node)

            denom_steps = float(K_p * H_s)
            peak_z_upd = float(peak_z_upd_t.item())
            mean_fat = float((fat_acc_t / denom_steps).item())
            mean_cpain = float((cpain_acc_t / denom_steps).item())
            mean_lpain = float((lpain_acc_t / denom_steps).item())
            mean_bored = float((bored_acc_t / denom_steps).item())

        # Joint Multi-Body-Part PPO + All-`G` Cross-Task Hindsight `GCSL` Optimization!
        b_in = buf_in.reshape(-1, in_dim)
        b_act = buf_act.reshape(-1, env.act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = buf_adv.reshape(-1)
        b_ret = buf_ret.reshape(-1)
        b_onpol = buf_onpol.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        if args.pos_adv_boost > 1.0:
            b_adv = torch.where(b_adv > 0, b_adv * args.pos_adv_boost, b_adv)

        B_tot = b_in.shape[0]
        mb_size = args.minibatch_size
        approx_kl_acc, gcsl_acc, n_mb = 0.0, 0.0, 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_tot, device=device)
            for start in range(0, B_tot, mb_size):
                mb = perm[start : start + mb_size]
                new_logp, ent, new_v = ac.evaluate(b_in[mb], b_act[mb])
                log_ratio = torch.clamp(new_logp - b_logp[mb], -8.0, 8.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    on_m = b_onpol[mb]
                    if bool(on_m.any()):
                        approx_kl_acc += ((ratio[on_m] - 1.0) - log_ratio[on_m]).mean().item()
                        n_mb += 1

                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()
                v_loss = 0.5 * (new_v - b_ret[mb]).pow(2).mean()
                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent.mean()

                if args.her_coef > 0.0:
                    her_batch = her.sample_gcsl_batch(batch_size=2048)
                    if her_batch is not None:
                        h_in, h_act, h_w = her_batch
                        gcsl_l = ac.em_gcsl_loss(h_in, h_act, h_w)
                        loss = loss + args.her_coef * gcsl_l
                        gcsl_acc += float(gcsl_l.item())

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                optimizer.step()

        her.last_gcsl_loss = gcsl_acc / max(1, n_mb)
        mean_kl = approx_kl_acc / max(1, n_mb)
        if mean_kl > 0.060:
            lr = max(1.5e-4, lr * 0.88)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
        elif mean_kl < 0.012:
            lr = min(6e-4, lr * 1.08)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # Global Escalating Craziness Thermostat (L0 -> L6)
        cur_cmd_n = int((task_cmd_solves > 0).sum().item())
        if cur_cmd_n >= ref_cmd_cov + 8 or max_cmd_z >= ref_max_cmd_z + 0.03:
            ref_cmd_cov = max(ref_cmd_cov, cur_cmd_n)
            ref_max_cmd_z = max(ref_max_cmd_z, max_cmd_z)
            no_prog_upds = 0
            if crazy_level > 0:
                crazy_level = max(0, crazy_level - 1)
        else:
            no_prog_upds += 1
            if no_prog_upds >= 10:
                no_prog_upds = 0
                if crazy_level < max_crazy:
                    crazy_level += 1
                    print(f"  >>> [CRAZY ESCALATION -> L{crazy_level}/{max_crazy}] burst_p={0.015+0.015*crazy_level:.3f}, std_boost={1+0.3*crazy_level:.2f}x", flush=True)

        if upd % 10 == 0 or upd == start_upd or upd == total_updates:
            tmap.run_graph_analysis()

        max_top_z_ever = max(max_top_z_ever, peak_z_upd)
        steps_done = upd * steps_per_upd
        elapsed = time.perf_counter() - t_start
        sps = (steps_done - steps_at_launch) / max(elapsed, 1e-3)

        if upd % 15 == 0 or upd == start_upd or upd == total_updates:
            cmd_bin = (task_cmd_solves > 0).float()
            any_bin = (task_any_solves > 0).float()
            cmd_cov_n = int(cmd_bin.sum().item())
            any_cov_n = int(any_bin.sum().item())
            tot_tasks = G * K_T
            cmd_cov_pct = 100.0 * cmd_cov_n / float(tot_tasks)
            any_cov_pct = 100.0 * any_cov_n / float(tot_tasks)
            b_pcts = [
                round(float(any_bin[:, bm].mean().item()) * 100.0, 1) if bool(bm.any()) else 0.0
                for bm in band_masks
            ]
            ms = tmap.hierarchy_summary
            rec = {
                "update": upd,
                "steps": steps_done,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "mean_rew": round(float(buf_rew.mean().item()), 3),
                "cmd_cov_n": cmd_cov_n,
                "any_cov_n": any_cov_n,
                "cmd_cov_pct": round(cmd_cov_pct, 2),
                "any_cov_pct": round(any_cov_pct, 2),
                "total_graduations": total_graduations,
                "upd_grads": upd_grads,
                "z1_pct": b_pcts[0],
                "z2_pct": b_pcts[1],
                "z3_pct": b_pcts[2],
                "z4_pct": b_pcts[3],
                "z5_pct": b_pcts[4],
                "map_nodes": int(ms.get("num_nodes", 1)),
                "map_edges": int(ms.get("num_edges", 0)),
                "map_scc_pct": float(ms.get("scc_pct", 100.0)),
                "map_prone_nodes": int(ms.get("prone_nodes", 0)),
                "map_upright_nodes": int(ms.get("upright_nodes", 0)),
                "map_unsolv_edges": int(ms.get("unsolvable_assisted_edges", 0)),
                "her_buf_size": her.buf_size,
                "her_total_snips": her.total_her_snippets,
                "upd_her_snips": upd_her_snips,
                "gcsl_loss": round(her.last_gcsl_loss, 4),
                "max_cmd_z": round(max_cmd_z, 3),
                "max_any_z": round(max_any_z, 3),
                "clean_z_rec": round(recorder.best_clean_z, 3),
                "peak_z_upd": round(peak_z_upd, 3),
                "max_z_ever": round(max_top_z_ever, 3),
                "mean_boredom": round(mean_bored, 4),
                "mean_fatigue": round(mean_fat, 4),
                "mean_contact_pain": round(mean_cpain, 4),
                "mean_ligament_pain": round(mean_lpain, 4),
                "mean_pain": round(mean_cpain + mean_lpain, 4),
                "highlight_clips": len(recorder.clips),
                "lr": lr,
            }
            history.append(rec)
            print(
                f"upd {upd:4d}/{total_updates} ({steps_done/1e6:6.1f}M, {sps/1e3:4.1f}k/s) | "
                f"cmd={cmd_cov_n:5d}/{tot_tasks} ({cmd_cov_pct:4.1f}%) +HER={any_cov_n:5d} ({any_cov_pct:4.1f}%) | "
                f"Map={ms.get('num_nodes',1)}V/{ms.get('num_edges',0)}E(unsolv={ms.get('unsolvable_assisted_edges',0)}) SCC={ms.get('scc_pct',100):.0f}% | "
                f"cleanZ={recorder.best_clean_z:.2f}m cmdZ*={max_cmd_z:.2f}m pain=({mean_cpain:.2f},{mean_lpain:.2f})",
                flush=True,
            )

        if upd == start_upd or upd % 10 == 0 or upd == total_updates or new_height_clip:
            if recorder.dirty or upd == start_upd or upd == total_updates:
                recorder.save_atomic(highlights_path)

        if upd == start_upd or upd % 30 == 0 or upd == total_updates:
            tmap.run_graph_analysis()
            ckpt = {
                "algo": "fixed_cube_her_ppo_v8",
                "robot": args.robot,
                "steps": steps_done,
                "in_dim": in_dim,
                "intr_dim": intr_dim,
                "act_dim": env.act_dim,
                "z_dim": Z_TRY_DIM,
                "L_span": L,
                "K": K,
                "G": G,
                "num_targets": K_T,
                "target_grid_np": target_grid_np,
                "robot_bids_list": morph["robot_bids_list"],
                "link_names": morph["link_names"],
                "geom_names": morph["geom_names"],
                "geom_link_idx_np": morph["geom_link_idx_np"],
                "geom_types_np": morph["geom_types_np"],
                "geom_sizes_np": morph["geom_sizes_np"],
                "geom_rbounds_np": morph["geom_rbounds_np"],
                "geom_pos_np": morph["geom_pos_np"],
                "geom_quat_np": morph["geom_quat_np"],
                "geom_base_prior_np": morph["geom_base_prior_np"],
                "z_floor": z_fl,
                "arena_bound": ab_lim,
                "max_pair_dist": morph["max_pair_dist"].cpu(),
                "extremity_idx": morph["extremity_idx"],
                "top_link_idx": morph["top_link_idx"],
                "top_geom_idx": morph["top_geom_idx"],
                "ext_geom_idx": morph["ext_geom_idx"],
                "ac_state": ac.state_dict(),
                "opt_state": optimizer.state_dict(),
                "lr": lr,
                "max_top_z_ever": max_top_z_ever,
                "scoreboard": {
                    "task_cmd_solves": task_cmd_solves.detach().cpu(),
                    "task_any_solves": task_any_solves.detach().cpu(),
                    "task_best_err": task_best_err.detach().cpu(),
                    "max_cmd_z": max_cmd_z,
                    "max_any_z": max_any_z,
                    "total_graduations": total_graduations,
                    "her_total_snippets": her.total_her_snippets,
                },
                "transition_map": tmap.export_state(),
                "persistent_bank": {
                    "qpos": bank_qpos.detach().cpu(),
                    "qvel": bank_qvel.detach().cpu(),
                    "sact": bank_sact.detach().cpu(),
                    "fatigue": bank_fatigue.detach().cpu(),
                    "anchor_xy": bank_anchor_xy.detach().cpu(),
                    "anchor_cos": bank_anchor_cos.detach().cpu(),
                    "anchor_sin": bank_anchor_sin.detach().cpu(),
                    "target_world": bank_target_world.detach().cpu(),
                    "phi0": bank_phi0.detach().cpu(),
                    "max_phi": bank_max_phi.detach().cpu(),
                    "start_node": bank_start_node.detach().cpu(),
                },
                "history": history,
            }
            _atomic_save_checkpoint(ckpt, out_dir / "latest.pt")
            if upd % 60 == 0 or upd == total_updates:
                plot_v8_dashboard(history, target_grid_np, task_cmd_solves, task_any_solves, tmap, morph, args.robot, out_dir)

    recorder.save_atomic(highlights_path)
    tmap.run_graph_analysis()
    plot_v8_dashboard(history, target_grid_np, task_cmd_solves, task_any_solves, tmap, morph, args.robot, out_dir)
    print(f"\n=== EVALUATING v8 ZERO-TIMEOUT BANK ({G}x{K_T}) & TRANSITION MAP (|V|={tmap.num_nodes}) ===", flush=True)
    eval_res = evaluate_and_render_v8(
        args.robot, ac, target_grid_np, task_cmd_solves, task_any_solves, tmap, morph, out_dir, device,
        action_smoothing=args.action_smoothing,
    )

    cmd_mat_np = (task_cmd_solves.detach().cpu().numpy() > 0).astype(np.float32)
    any_mat_np = (task_any_solves.detach().cpu().numpy() > 0).astype(np.float32)
    (out_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "algo": "fixed_cube_her_ppo_v8",
                "robot": args.robot,
                "L_span": L,
                "G_geoms": G,
                "num_targets": K_T,
                "total_persistent_worlds": G * K_T,
                "commanded_tasks_solved": int(cmd_mat_np.sum()),
                "commanded_coverage_pct": round(float(cmd_mat_np.mean()) * 100.0, 2),
                "discovered_tasks_solved": int(any_mat_np.sum()),
                "discovered_coverage_pct": round(float(any_mat_np.mean()) * 100.0, 2),
                "total_graduations": total_graduations,
                "her_total_snippets": her.total_her_snippets,
                "highlight_clips_saved": len(recorder.clips),
                "best_clean_z": round(recorder.best_clean_z, 3),
                "max_cmd_z": round(max_cmd_z, 3),
                "max_any_z": round(max_any_z, 3),
                "transition_map_summary": tmap.hierarchy_summary,
                "per_geom_commanded_pct": {
                    gn: round(float(cmd_mat_np[gi].mean()) * 100.0, 1)
                    for gi, gn in enumerate(morph["geom_names"])
                },
                "per_geom_discovered_pct": {
                    gn: round(float(any_mat_np[gi].mean()) * 100.0, 1)
                    for gi, gn in enumerate(morph["geom_names"])
                },
                "history_tail": history[-1] if history else {},
                "eval": eval_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\nSaved v8 Zero-Timeout Persistent Bank + Transition Map checkpoint, highlights.npz ({len(recorder.clips)} clips), & MP4s to {out_dir}/",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v8 Hardware-Matched Zero-Timeout (G x N_hw) Persistent Bank + HER/GCSL + Transition Map")
    p.add_argument("--robot", choices=["humanoid_neck", "humanoid_open", "humanoid", "snake", "rover"], default="humanoid_neck")
    p.add_argument("--num-envs", type=int, default=2048, help="Hardware parallel world count N_hw (= number of half-cube targets!)")
    p.add_argument("--slice-steps", type=int, default=H_SLICE_DEFAULT, help="Physics steps per body-part hardware slice")
    p.add_argument("--pool-parts", type=int, default=K_POOL_DEFAULT, help="Distinct body parts pooled per PPO+GCSL update")
    p.add_argument("--num-experts", type=int, default=8, help="Number of Neural MoE experts in the actor")
    p.add_argument("--pos-adv-boost", type=float, default=1.35, help="Asymmetric positive-advantage risk-seeking boost")
    p.add_argument("--action-smoothing", type=float, default=1.0, help="1.0=full unsmoothed motor authority")
    p.add_argument("--max-map-nodes", type=int, default=220)
    p.add_argument("--grid-seed", type=int, default=202608)
    p.add_argument("--her-coef", type=float, default=0.25, help="Weight of EM-routed Cross-Task Hindsight MoE GCSL loss")
    p.add_argument("--total-steps", type=int, default=240_000_000)
    p.add_argument("--minibatch-size", type=int, default=16384)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--motor-noise", type=float, default=0.02)
    p.add_argument("--sensor-noise", type=float, default=0.01)
    p.add_argument("--resume", type=str, default=None, help="Path to v8 latest.pt to resume persistent bank & map")
    p.add_argument("--save-dir", type=str, default="checkpoints_fixed_cube_neck_v8")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train_fixed_cube_her_ppo(parse_args())
