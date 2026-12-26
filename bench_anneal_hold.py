"""Focused 16-Target Calm-Hold A/B Benchmark: Clean PPO Baseline vs. Annealed Burst-Cool + Archive.

Tests one crystal-clear question with zero confounding variables:
  Starting from flat supine Birth #0 (0 teleports at eval), with no pain/fatigue/body heuristics,
  does Per-Target Annealed Burst-then-Cool + Stepping-Stone Archive + Verified Elite Distillation
  strictly beat clean PPO at solving AND calmly holding physically reachable targets?

Hold Criterion (verified deterministically with std=0, 0 teleports on CPU MuJoCo):
  - Tracked body part within `<= 5.0 cm` of target 3D point
  - Quiet body-part speed `<= 0.30 m/s` (<= 1.2 cm/tick)
  - Sustained for `>= 25` consecutive ticks (`1.00 full second`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from blind_env import BlindRobotEnv
from fixed_cube_her_ppo import all_geom_centers_world_cpu, all_geom_centers_world_gpu
from spatial_keypoint_ppo import GPURunningMeanStd, _add_3d_target_markers, introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv

HOLD_DIST_M = 0.050       # 5.0 cm position tolerance
HOLD_SPEED_MPS = 0.30     # 0.30 m/s calm velocity ceiling
HOLD_TICKS_REQ = 25       # 1.00 full second at 25 Hz (dt = 0.04s)
EP_LEN_DEFAULT = 250      # 10.0 s per episode (time to try, burst, cool down, approach & hold)

# 16 physically reachable targets for `humanoid_neck` (L_span = 1.197m), spanning 4 difficulty tiers:
#   Tier 1 (0..3)  : Floor / supine reaches
#   Tier 2 (4..7)  : Seated / roll-up / all-fours reaches
#   Tier 3 (8..11) : Horizontal displacement (0.6-1.1m) + calm brake & hold
#   Tier 4 (12..15): High tripod / crouch / full standing reaches (classic supine local-minimum traps)
TARGETS_HUMANOID_NECK: list[tuple[str, tuple[float, float, float], str]] = [
    # Tier 1: Low / Floor-accessible
    ("r_hand", (0.15, -0.25, 0.35), "T1_low_rhand"),
    ("l_foot", (0.35, 0.10, 0.45), "T1_low_lfoot"),
    ("head", (-0.25, 0.00, 0.32), "T1_low_head_crunch"),
    ("pelvis", (0.05, 0.00, 0.28), "T1_low_pelvis_bridge"),
    # Tier 2: Mid / Roll or Push-up
    ("r_hand", (-0.35, -0.10, 0.55), "T2_mid_rhand_up"),
    ("torso", (0.00, 0.00, 0.48), "T2_mid_torso_up"),
    ("head", (0.00, 0.00, 0.58), "T2_mid_head_kneel"),
    ("l_hand", (0.45, 0.15, 0.45), "T2_mid_lhand_fwd"),
    # Tier 3: Horizontal Travel + Calm Hold
    ("pelvis", (0.00, 0.70, 0.18), "T3_move_pelvis_side"),
    ("torso", (-0.85, 0.00, 0.32), "T3_move_torso_back"),
    ("head", (0.65, 0.00, 0.38), "T3_move_head_fwd"),
    ("r_foot", (0.10, -0.65, 0.35), "T3_move_rfoot_side"),
    # Tier 4: High / Standing / Elevated Holds
    ("head", (0.00, 0.00, 0.78), "T4_high_head_78cm"),
    ("head", (0.00, 0.00, 0.94), "T4_stand_head_94cm"),
    ("r_hand", (0.00, -0.15, 0.92), "T4_high_rhand_92cm"),
    ("pelvis", (0.00, 0.00, 0.52), "T4_stand_pelvis_52cm"),
]


def resolve_targets(morph: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    gnames: list[str] = morph["geom_names"]
    name_to_idx = {n: i for i, n in enumerate(gnames)}
    part_ids = np.array([name_to_idx[p] for p, _, _ in TARGETS_HUMANOID_NECK], dtype=np.int64)
    pts = np.array([xyz for _, xyz, _ in TARGETS_HUMANOID_NECK], dtype=np.float32)
    labels = [lbl for _, _, lbl in TARGETS_HUMANOID_NECK]
    return part_ids, pts, labels


class HoldActorCritic(nn.Module):
    """Identical architecture for both Baseline and Anneal modes; state-dependent std(s) down to 0.02."""

    def __init__(self, in_dim: int, intr_dim: int, act_dim: int, hidden: tuple[int, ...] = (512, 256, 256)) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.intr_dim = intr_dim
        self.act_dim = act_dim
        self.obs_rms = GPURunningMeanStd((intr_dim,))

        def _make_trunk() -> nn.Sequential:
            layers: list[nn.Module] = []
            prev = in_dim
            for h in hidden:
                layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ELU()])
                prev = h
            return nn.Sequential(*layers)

        self.actor_trunk = _make_trunk()
        self.mu_head = nn.Linear(hidden[-1], act_dim)
        nn.init.orthogonal_(self.mu_head.weight, gain=0.02)
        nn.init.zeros_(self.mu_head.bias)

        self.logstd_head = nn.Linear(hidden[-1], act_dim)
        nn.init.orthogonal_(self.logstd_head.weight, gain=0.02)
        nn.init.constant_(self.logstd_head.bias, -0.60)  # initial std ~ 0.55

        self.critic_trunk = _make_trunk()
        self.v_head = nn.Linear(hidden[-1], 1)
        nn.init.orthogonal_(self.v_head.weight, gain=1.0)
        nn.init.zeros_(self.v_head.bias)

    def _norm_in(self, raw_in: torch.Tensor) -> torch.Tensor:
        intr = self.obs_rms.normalize(raw_in[:, : self.intr_dim])
        goal = torch.clamp(raw_in[:, self.intr_dim :], -6.0, 6.0)
        return torch.cat([intr, goal], dim=-1)

    def forward_dist(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._norm_in(raw_in)
        ha = self.actor_trunk(x)
        mu = torch.tanh(self.mu_head(ha))
        log_std = torch.clamp(self.logstd_head(ha), math.log(0.02), math.log(0.80))
        std = log_std.exp()
        v = self.v_head(self.critic_trunk(x)).squeeze(-1)
        return mu, std, v

    def act_and_value(self, raw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, v = self.forward_dist(raw_in)
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        return a, dist.log_prob(a).sum(dim=-1), v, mu

    def evaluate(self, raw_in: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, v = self.forward_dist(raw_in)
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1), v

    @torch.no_grad()
    def value_only(self, raw_in: torch.Tensor) -> torch.Tensor:
        x = self._norm_in(raw_in)
        return self.v_head(self.critic_trunk(x)).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, raw_in: torch.Tensor) -> torch.Tensor:
        x = self._norm_in(raw_in)
        return torch.tanh(self.mu_head(self.actor_trunk(x)))


def build_features_gpu(
    env: UniversalMjWarpEnv,
    blind_obs: torch.Tensor,
    x_pt: torch.Tensor,
    v_pt_world: torch.Tensor,
    part_ids: torch.Tensor,
    target_world: torch.Tensor,
    hold_ticks: torch.Tensor,
    G: int,
    L: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimal bolted-frame + ego goal features (no body semantics, no upright heuristics)."""
    N = env.num_envs
    rp = env.xpos[:, env._root_body_id]
    rq = env.xquat[:, env._root_body_id]
    grav_ego = _quat_rotate_inv(rq, env._grav_world.expand(N, 3))
    if env._has_freejoint:
        fa = env._root_dof_adr
        v_ego = torch.clamp(_quat_rotate_inv(rq, env.qvel[:, fa : fa + 3]) / L, -4.0, 4.0)
        w_ego = torch.clamp(env.qvel[:, fa + 3 : fa + 6] / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((N, 3), device=env.device)
        w_ego = torch.zeros((N, 3), device=env.device)

    intr = torch.cat([blind_obs, grav_ego, v_ego, w_ego], dim=-1)

    dp_w = target_world - x_pt
    d_pos = torch.linalg.norm(dp_w, dim=-1)
    pt_spd = torch.linalg.norm(v_pt_world, dim=-1)

    dp_ego = _quat_rotate_inv(rq, dp_w) / L
    dp_tanh = torch.tanh(dp_ego / 1.2)
    dir_ego = _quat_rotate_inv(rq, dp_w / (d_pos.unsqueeze(-1) + 1e-4))
    rel_pt_ego = torch.clamp(_quat_rotate_inv(rq, x_pt - rp) / L, -2.0, 2.0)
    v_pt_ego = torch.clamp(_quat_rotate_inv(rq, v_pt_world) / (2.0 * L), -2.5, 2.5)
    oh_part = F.one_hot(part_ids, num_classes=G).float()

    scalars = torch.stack(
        [
            torch.clamp(d_pos / L, 0.0, 3.0),
            torch.clamp(torch.log(d_pos / L + 0.01) / 3.0, -2.0, 1.5),
            torch.clamp(pt_spd / (2.0 * L), 0.0, 3.0),
            x_pt[:, 2] / L,
            target_world[:, 2] / L,
            (target_world[:, 2] - x_pt[:, 2]) / L,
            torch.clamp(hold_ticks.float() / float(HOLD_TICKS_REQ), 0.0, 1.5),
        ],
        dim=-1,
    )
    feat = torch.cat([intr, oh_part, rel_pt_ego, v_pt_ego, dp_tanh, dir_ego, scalars], dim=-1)
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), d_pos, pt_spd


def build_features_cpu(
    env: BlindRobotEnv,
    blind_obs_np: np.ndarray,
    x_pt_np: np.ndarray,
    v_pt_np: np.ndarray,
    part_id: int,
    target_np: np.ndarray,
    hold_ticks: int,
    G: int,
    L: float,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    m, d = env.model, env.data
    root_bid = int(m.body(env._root_name).id)
    rp = torch.as_tensor(d.xpos[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    rq = torch.as_tensor(d.xquat[root_bid].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    grav_ego = _quat_rotate_inv(rq, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device))
    if env._root_freejoint_name is not None:
        fa = int(m.joint(env._root_freejoint_name).dofadr[0])
        vw = torch.as_tensor(d.qvel[fa : fa + 3].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        we = torch.as_tensor(d.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32, device=device).unsqueeze(0)
        v_ego = torch.clamp(_quat_rotate_inv(rq, vw) / L, -4.0, 4.0)
        w_ego = torch.clamp(we / 6.0, -3.0, 3.0)
    else:
        v_ego = torch.zeros((1, 3), dtype=torch.float32, device=device)
        w_ego = torch.zeros((1, 3), dtype=torch.float32, device=device)

    intr = torch.cat([torch.as_tensor(blind_obs_np[None], dtype=torch.float32, device=device), grav_ego, v_ego, w_ego], dim=-1)
    x_pt = torch.as_tensor(x_pt_np[None], dtype=torch.float32, device=device)
    v_pt = torch.as_tensor(v_pt_np[None], dtype=torch.float32, device=device)
    tgt = torch.as_tensor(target_np[None], dtype=torch.float32, device=device)

    dp_w = tgt - x_pt
    d_pos = torch.linalg.norm(dp_w, dim=-1)
    pt_spd = torch.linalg.norm(v_pt, dim=-1)

    dp_ego = _quat_rotate_inv(rq, dp_w) / L
    dp_tanh = torch.tanh(dp_ego / 1.2)
    dir_ego = _quat_rotate_inv(rq, dp_w / (d_pos.unsqueeze(-1) + 1e-4))
    rel_pt_ego = torch.clamp(_quat_rotate_inv(rq, x_pt - rp) / L, -2.0, 2.0)
    v_pt_ego = torch.clamp(_quat_rotate_inv(rq, v_pt) / (2.0 * L), -2.5, 2.5)
    oh_part = F.one_hot(torch.tensor([part_id], dtype=torch.long, device=device), num_classes=G).float()

    scalars = torch.stack(
        [
            torch.clamp(d_pos / L, 0.0, 3.0),
            torch.clamp(torch.log(d_pos / L + 0.01) / 3.0, -2.0, 1.5),
            torch.clamp(pt_spd / (2.0 * L), 0.0, 3.0),
            x_pt[:, 2] / L,
            tgt[:, 2] / L,
            (tgt[:, 2] - x_pt[:, 2]) / L,
            torch.tensor([min(1.5, hold_ticks / float(HOLD_TICKS_REQ))], dtype=torch.float32, device=device),
        ],
        dim=-1,
    )
    feat = torch.cat([intr, oh_part, rel_pt_ego, v_pt_ego, dp_tanh, dir_ego, scalars], dim=-1)
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), float(d_pos.item()), float(pt_spd.item())


def evaluate_deterministic_cpu(
    ac: HoldActorCritic,
    morph: dict[str, Any],
    part_ids_np: np.ndarray,
    targets_np: np.ndarray,
    labels: list[str],
    device: torch.device,
    action_smoothing: float,
    ep_len: int,
    save_artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Exact 0-teleport deterministic CPU MuJoCo evaluation from flat supine Birth #0 on all 16 targets."""
    env = BlindRobotEnv(
        robot="humanoid_neck", max_steps=0, action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False
    )
    L = float(morph["L_span"])
    G = int(morph["G"])
    dt = float(env.model.opt.timestep * env.frame_skip)
    r_bids = morph["robot_bids_list"]
    g_link_np = morph["geom_link_idx_np"]
    g_pos_np = morph["geom_pos_np"]
    root_bid = int(env.model.body(env._root_name).id)
    top_bid = int(env.model.body(env._top_body_name).id)

    per_target: list[dict[str, Any]] = []
    bundle: dict[str, Any] = {"robot": np.array("humanoid_neck")}
    bundle_meta: list[dict[str, Any]] = []
    strip_rows: list[np.ndarray] = []

    renderer = mujoco.Renderer(env.model, height=210, width=280) if save_artifacts_dir is not None else None
    cam = mujoco.MjvCamera()
    if renderer is not None:
        mujoco.mjv_defaultFreeCamera(env.model, cam)
        cam.distance = 2.45
        cam.elevation = -20.0
        cam.azimuth = 125.0

    for k in range(len(labels)):
        obs, _ = env.reset(seed=0)
        pid = int(part_ids_np[k])
        tgt = targets_np[k].astype(np.float64)

        cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, g_link_np, g_pos_np)
        prev_pt = cur_gpts[pid].copy()
        hold_streak = 0
        max_hold_streak = 0
        hold_end_t = -1
        min_d = 9.9
        dists, spds, q_trace, pt_trace, t_trace = [], [], [], [], []

        for t in range(ep_len):
            x_pt = cur_gpts[pid]
            v_pt = (x_pt - prev_pt) / dt if t > 0 else np.zeros(3, dtype=np.float64)
            feat, d_pos, pt_spd = build_features_cpu(env, obs, x_pt, v_pt, pid, tgt, hold_streak, G, L, device)
            act = ac.act_deterministic(feat).squeeze(0).cpu().numpy()

            obs, _, _, _, _ = env.step(act)
            prev_pt = x_pt.copy()
            cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, g_link_np, g_pos_np)
            x_next = cur_gpts[pid]
            v_next = (x_next - prev_pt) / dt
            d_next = float(np.linalg.norm(tgt - x_next))
            s_next = float(np.linalg.norm(v_next))

            min_d = min(min_d, d_next)
            in_hold = (d_next <= HOLD_DIST_M) and (s_next <= HOLD_SPEED_MPS)
            hold_streak = (hold_streak + 1) if in_hold else 0
            if hold_streak > max_hold_streak:
                max_hold_streak = hold_streak
                hold_end_t = t

            dists.append(d_next)
            spds.append(s_next)
            if save_artifacts_dir is not None:
                q_trace.append(env.data.qpos.astype(np.float32).copy())
                pt_trace.append(x_next.astype(np.float32).copy())
                t_trace.append(tgt.astype(np.float32).copy())

        solved = max_hold_streak >= HOLD_TICKS_REQ
        final_d = float(np.mean(dists[-25:]))
        final_spd = float(np.mean(spds[-25:]))
        entry = {
            "id": k,
            "label": labels[k],
            "part": morph["geom_names"][pid],
            "target": [round(float(x), 3) for x in tgt],
            "solved": bool(solved),
            "max_hold_ticks": int(max_hold_streak),
            "max_hold_sec": round(max_hold_streak * dt, 2),
            "min_err_cm": round(min_d * 100.0, 2),
            "final_err_cm": round(final_d * 100.0, 2),
            "final_spd_mps": round(final_spd, 3),
        }
        per_target.append(entry)

        if save_artifacts_dir is not None and renderer is not None:
            qk, tk, pk, bk = f"qpos_{k:02d}", f"target_{k:02d}", f"pt_{k:02d}", f"temp_{k:02d}"
            bundle[qk] = np.stack(q_trace, axis=0)
            bundle[tk] = np.stack(t_trace, axis=0)
            bundle[pk] = np.stack(pt_trace, axis=0)
            bundle[bk] = np.zeros(len(q_trace), dtype=np.float32)
            status_tag = f"HELD {max_hold_streak*dt:.2f}s" if solved else f"UNSOLVED (min={min_d*100:.1f}cm)"
            bundle_meta.append(
                {
                    "id": k, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                    "category": "solved_hold" if solved else "unsolved",
                    "title": f"[#{k:02d} {labels[k]}] {morph['geom_names'][pid]} -> {status_tag}",
                    "subtitle": f"final_err={final_d*100:.1f}cm | min_err={min_d*100:.1f}cm | hold={max_hold_streak}f ({max_hold_streak*dt:.2f}s) | spd={final_spd:.2f}m/s",
                    "steps": k,
                }
            )
            # Render 6-frame strip for this target
            if solved and hold_end_t >= HOLD_TICKS_REQ:
                hs = max(0, hold_end_t - max_hold_streak + 1)
                f_idxs = [0, max(1, hs // 2), max(1, hs - 10), hs, (hs + hold_end_t) // 2, hold_end_t]
            else:
                f_idxs = np.linspace(0, ep_len - 1, 6).astype(int).tolist()
            d_vis = mujoco.MjData(env.model)
            tiles = []
            for fi in f_idxs:
                d_vis.qpos[:] = q_trace[fi].astype(np.float64)
                mujoco.mj_forward(env.model, d_vis)
                cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
                cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
                cam.lookat[2] = max(0.22, min(0.75, float(d_vis.xpos[top_bid, 2]) * 0.50))
                renderer.update_scene(d_vis, camera=cam)
                _add_3d_target_markers(renderer.scene, pt_trace[fi], t_trace[fi], boredom_temp=0.0)
                im = Image.fromarray(renderer.render().copy())
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, 280, 20], fill=(12, 16, 24))
                col = (110, 245, 150) if dists[fi] <= HOLD_DIST_M else (220, 230, 245)
                dr.text((5, 4), f"t={fi*dt:.2f}s err={dists[fi]*100:.1f}cm v={spds[fi]:.2f}", fill=col)
                tiles.append(np.asarray(im))
            row_img = np.concatenate(tiles, axis=1)
            hdr = Image.new("RGB", (row_img.shape[1], 28), (16, 20, 30))
            dh = ImageDraw.Draw(hdr)
            hcol = (100, 250, 145) if solved else (255, 130, 120)
            dh.text((8, 7), f"#{k:02d} {labels[k]} ({morph['geom_names'][pid]} -> {tgt.round(2).tolist()}) | {status_tag} | final={final_d*100:.1f}cm", fill=hcol)
            strip_rows.append(np.concatenate([np.asarray(hdr), row_img], axis=0))

    if renderer is not None:
        renderer.close()
    env.close()

    if save_artifacts_dir is not None:
        bundle["metadata_json"] = np.array(json.dumps(bundle_meta))
        np.savez_compressed(save_artifacts_dir / "deterministic_eval.npz", **bundle)
        # Also save a solved-only playable bundle for instant 3D viewing of successful calm holds
        solved_meta = [m for m in bundle_meta if m["category"] == "solved_hold"]
        if solved_meta:
            sb = {"robot": np.array("humanoid_neck"), "metadata_json": np.array(json.dumps(solved_meta))}
            for m in solved_meta:
                for kk in ("key", "target_key", "pt_key", "temp_key"):
                    sb[m[kk]] = bundle[m[kk]]
            np.savez_compressed(save_artifacts_dir / "solved_holds.npz", **sb)
        Image.fromarray(np.concatenate(strip_rows, axis=0)).save(save_artifacts_dir / "eval_filmstrip.png")

    n_solved = sum(1 for r in per_target if r["solved"])
    mean_final = float(np.mean([r["final_err_cm"] for r in per_target]))
    mean_min = float(np.mean([r["min_err_cm"] for r in per_target]))
    tier_solved = [
        sum(1 for r in per_target[0:4] if r["solved"]),
        sum(1 for r in per_target[4:8] if r["solved"]),
        sum(1 for r in per_target[8:12] if r["solved"]),
        sum(1 for r in per_target[12:16] if r["solved"]),
    ]
    return {
        "n_solved": n_solved,
        "total_targets": len(labels),
        "tier_solved": tier_solved,
        "mean_final_err_cm": round(mean_final, 2),
        "mean_min_err_cm": round(mean_min, 2),
        "per_target": per_target,
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = UniversalMjWarpEnv(
        robot="humanoid_neck",
        num_envs=args.num_envs,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.01,
        device=str(device),
    )
    N = env.num_envs
    dt = float(env.model.opt.timestep * env.frame_skip)
    morph = introspect_morphology(env)
    G, L = int(morph["G"]), float(morph["L_span"])
    r_bids = morph["robot_bids"]
    g_link = morph["geom_link_idx"]
    g_pos = morph["geom_pos"]
    ext_set = set(env._ext_body_ids)
    r_bids_phys = torch.tensor([bi for bi in range(1, env.model.nbody) if bi not in ext_set], dtype=torch.long, device=device)

    part_ids_np, targets_np, labels = resolve_targets(morph)
    K_T = len(labels)
    assert N % K_T == 0, f"num_envs ({N}) must be divisible by K_T ({K_T})"
    W_per_T = N // K_T

    # Static assignment: world `w` owns target `w_tid = w // W_per_T`
    w_tid = torch.arange(N, device=device) // W_per_T
    w_lane = torch.arange(N, device=device) % W_per_T
    part_ids_gpu = torch.as_tensor(part_ids_np, dtype=torch.long, device=device)
    targets_gpu = torch.as_tensor(targets_np, dtype=torch.float32, device=device)
    w_part = part_ids_gpu[w_tid]
    w_tgt = targets_gpu[w_tid]
    ar_n = torch.arange(N, device=device)

    # Role partition for `--mode anneal` (within each target's W_per_T worlds):
    #   Lanes [0 .. 50%): Calm Learners (ZERO bursts ever! 65% start Birth#0, 35% start Archive stepping stones)
    #   Lanes [50% .. 100%): Annealing Explorers (multi-scale Heat burst -> mandatory >=80-tick Cool-Down!)
    is_explorer = (w_lane >= (W_per_T // 2)) if args.mode == "anneal" else torch.zeros(N, dtype=torch.bool, device=device)
    is_arch_lane = (w_lane >= int(0.32 * W_per_T)) & (w_lane < (W_per_T // 2)) if args.mode == "anneal" else torch.zeros(N, dtype=torch.bool, device=device)
    # Multi-scale craziness assignment across explorers: 1=mild, 2=medium, 3=crazy
    exp_scale = torch.where(
        w_lane < int(0.67 * W_per_T),
        torch.ones(N, dtype=torch.long, device=device),
        torch.where(w_lane < int(0.84 * W_per_T), torch.full((N,), 2, dtype=torch.long, device=device), torch.full((N,), 3, dtype=torch.long, device=device)),
    )

    obs = env.reset_all(q_jitter=0.015)
    cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link, g_pos)
    cur_pt = cur_gpts[ar_n, w_part]
    prev_pt = cur_pt.clone()
    hold_ticks = torch.zeros(N, dtype=torch.long, device=device)
    ep_step = torch.zeros(N, dtype=torch.long, device=device)
    ep_solved = torch.zeros(N, dtype=torch.bool, device=device)
    ep_from_birth0 = torch.ones(N, dtype=torch.bool, device=device)
    ep_min_d = torch.linalg.norm(w_tgt - cur_pt, dim=-1)
    ep_min_t = torch.zeros(N, dtype=torch.long, device=device)
    ep_used_burst = torch.zeros(N, dtype=torch.bool, device=device)

    sample_in, _, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)
    in_dim = int(sample_in.shape[-1])
    intr_dim = int(obs.shape[-1]) + 9  # blind_obs + grav_ego(3) + v_ego(3) + w_ego(3)

    ac = HoldActorCritic(in_dim=in_dim, intr_dim=intr_dim, act_dim=env.act_dim).to(device)
    lr = float(args.lr)
    optimizer = torch.optim.Adam(ac.parameters(), lr=lr, eps=1e-5)

    # --- Anneal-only structures: Per-Target State Archive + Per-Target Verified Elite Replay ---
    ARCH_SLOTS = 16
    arch_qpos = torch.zeros((K_T, ARCH_SLOTS, env.nq), device=device)
    arch_qvel = torch.zeros((K_T, ARCH_SLOTS, env.nv), device=device)
    arch_sact = torch.zeros((K_T, ARCH_SLOTS, env.act_dim), device=device)
    arch_score = torch.full((K_T, ARCH_SLOTS), -1e9, device=device)
    arch_valid = torch.zeros((K_T, ARCH_SLOTS), dtype=torch.bool, device=device)
    # Track per-target Birth#0 solve rate & adaptive temperature `target_temp[k] in {0, 1, 2, 3}`
    target_b0_ema = torch.zeros(K_T, device=device)
    target_temp = torch.ones(K_T, dtype=torch.long, device=device) if args.mode == "anneal" else torch.zeros(K_T, dtype=torch.long, device=device)
    target_best_b0_dist = torch.full((K_T,), 9.9, device=device)

    # Verified Elite Trajectory Buffer (only Birth#0 -> Hold or strict Birth#0 best-calm-approach!)
    ELITE_PER_T = 12
    EP_LEN = args.ep_len
    if args.mode == "anneal":
        ep_hist_in = torch.zeros((N, EP_LEN, in_dim), dtype=torch.float16, device=device)
        ep_hist_act = torch.zeros((N, EP_LEN, env.act_dim), dtype=torch.float16, device=device)
        ep_hist_calm = torch.zeros((N, EP_LEN), dtype=torch.bool, device=device)
        # Compact flat ring of verified elite transitions per target (cap = 2048 steps per target = 32k total)
        ELITE_CAP_T = 2048
        elite_in = torch.zeros((K_T, ELITE_CAP_T, in_dim), dtype=torch.float16, device=device)
        elite_act = torch.zeros((K_T, ELITE_CAP_T, env.act_dim), dtype=torch.float16, device=device)
        elite_w = torch.zeros((K_T, ELITE_CAP_T), dtype=torch.float16, device=device)
        elite_ptr = torch.zeros(K_T, dtype=torch.long, device=device)
        elite_size = torch.zeros(K_T, dtype=torch.long, device=device)
        elite_has_solve = torch.zeros(K_T, dtype=torch.bool, device=device)

    # Annealing explorer state machines: HEAT (burst_rem > 0) -> MANDATORY COOL (cool_rem > 0, ZERO bursts!)
    burst_rem = torch.zeros(N, dtype=torch.long, device=device)
    burst_dur = torch.ones(N, dtype=torch.long, device=device)
    burst_mode = torch.zeros(N, dtype=torch.long, device=device)
    burst_amp = torch.zeros(N, device=device)
    burst_target = torch.zeros((N, env.act_dim), device=device)
    burst_freq = torch.ones((N, env.act_dim), device=device)
    cool_rem = torch.zeros(N, dtype=torch.long, device=device)
    stall_ticks = torch.zeros(N, dtype=torch.long, device=device)
    best_d_since_cool = ep_min_d.clone()

    R_STEPS = args.rollout_steps
    steps_per_upd = R_STEPS * N
    total_updates = max(1, int(args.total_steps // steps_per_upd))
    polish_start_upd = int(0.82 * total_updates)

    buf_in = torch.empty((R_STEPS, N, in_dim), device=device)
    buf_act = torch.empty((R_STEPS, N, env.act_dim), device=device)
    buf_logp = torch.empty((R_STEPS, N), device=device)
    buf_rew = torch.empty((R_STEPS, N), device=device)
    buf_val = torch.empty((R_STEPS, N), device=device)
    buf_done = torch.empty((R_STEPS, N), device=device)
    buf_onpol = torch.empty((R_STEPS, N), dtype=torch.bool, device=device)
    buf_adv = torch.empty((R_STEPS, N), device=device)
    buf_ret = torch.empty((R_STEPS, N), device=device)

    cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)

    # Monotonic incumbent tracking via exact CPU deterministic 0-teleport eval!
    best_eval_key = (-1, -999.0)
    best_state_dict: dict[str, Any] | None = None
    best_eval_summary: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    print(
        f"=== 16-Target Calm-Hold Benchmark | mode={args.mode.upper()} | N={N} ({W_per_T}/target) | "
        f"total={args.total_steps/1e6:.1f}M steps ({total_updates} upds) | alpha={args.action_smoothing} ===",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        in_polish = (args.mode == "anneal") and (upd >= polish_start_upd)
        if in_polish and upd == polish_start_upd:
            print(f"  >>> [FINAL POLISH PHASE at upd {upd}/{total_updates}] Cooling all worlds to T=0 (Birth #0 calm holds!)", flush=True)
            burst_rem.zero_()
            cool_rem.fill_(999)

        upd_b0_solves = 0
        upd_b0_eps = 0
        upd_burst_frac = 0.0

        with torch.no_grad():
            for t in range(R_STEPS):
                ac.obs_rms.update(cur_in[::8, :intr_dim])
                act_raw, logp, val, mu_c = ac.act_and_value(cur_in)

                in_burst = torch.zeros(N, dtype=torch.bool, device=device)
                if args.mode == "anneal" and not in_polish:
                    # Only trigger a burst when: explorer lane + NOT in burst + NOT in mandatory cool-down + target temp > 0 + (early random kick OR stalled!)
                    w_temp = target_temp[w_tid]
                    can_start = (
                        is_explorer
                        & (burst_rem == 0)
                        & (cool_rem == 0)
                        & (w_temp > 0)
                        & (hold_ticks == 0)
                        & (~ep_solved)
                        & ((stall_ticks >= 18) | ((ep_step <= 4) & (torch.rand(N, device=device) < 0.30)))
                    )
                    # Higher temperature -> higher trigger chance when stalled
                    p_tr = 0.04 + 0.05 * w_temp.float()
                    start_b = can_start & (torch.rand(N, device=device) < p_tr)
                    if bool(start_b.any()):
                        sb = torch.where(start_b)[0]
                        nb = int(sb.numel())
                        sc = torch.minimum(exp_scale[sb], w_temp[sb])  # 1=mild, 2=medium, 3=crazy
                        # Duration: mild 6-10, medium 10-16, crazy 12-22
                        d_lo = torch.where(sc == 1, 6, torch.where(sc == 2, 10, 12))
                        d_hi = torch.where(sc == 1, 10, torch.where(sc == 2, 16, 22))
                        u_d = torch.rand(nb, device=device)
                        durs = (d_lo.float() + u_d * (d_hi - d_lo + 1).float()).long()
                        burst_rem[sb] = durs
                        burst_dur[sb] = durs
                        burst_amp[sb] = torch.where(sc == 1, 0.45, torch.where(sc == 2, 0.80, 1.00))
                        burst_mode[sb] = torch.randint(0, 3, (nb,), device=device)
                        raw_u = torch.empty((nb, env.act_dim), device=device).uniform_(-1.0, 1.0)
                        burst_target[sb] = torch.tanh(raw_u * (1.2 + 0.6 * sc.float().unsqueeze(-1)))
                        burst_freq[sb] = torch.empty((nb, env.act_dim), device=device).uniform_(0.6, 2.8) * math.pi
                        ep_used_burst[sb] = True

                    in_burst = burst_rem > 0
                    if bool(in_burst.any()):
                        bi = torch.where(in_burst)[0]
                        amp = burst_amp[bi].unsqueeze(-1)
                        ph = 1.0 - (burst_rem[bi].float() / burst_dur[bi].float().clamp(min=1.0))
                        a_hold = burst_target[bi] * amp
                        a_osc = torch.sin(ph.unsqueeze(-1) * burst_freq[bi] + burst_target[bi] * math.pi) * amp
                        fs = torch.where(ph < 0.45, torch.full_like(ph, 1.0), torch.full_like(ph, -1.0)).unsqueeze(-1)
                        a_whip = torch.sign(burst_target[bi]) * fs * amp
                        a_cr = torch.where((burst_mode[bi] == 0).unsqueeze(-1), a_hold, a_osc)
                        a_cr = torch.where((burst_mode[bi] == 2).unsqueeze(-1), a_whip, a_cr)
                        # Mild bursts add to policy mean; medium/crazy replace to escape local basin
                        a_mix = torch.where((burst_amp[bi] < 0.55).unsqueeze(-1), mu_c[bi] + a_cr, a_cr)
                        act_raw = act_raw.clone()
                        act_raw[bi] = torch.clamp(a_mix, -1.0, 1.0)
                        burst_rem[bi] -= 1
                        just_ended = bi[burst_rem[bi] == 0]
                        if just_ended.numel() > 0:
                            # MANDATORY COOL-DOWN WINDOW: >= 80 ticks (3.2s) of pure calm convergence!
                            cool_rem[just_ended] = 80
                            stall_ticks[just_ended] = 0
                            best_d_since_cool[just_ended] = 9.9
                    cool_rem = torch.clamp(cool_rem - 1, min=0)
                    upd_burst_frac += float(in_burst.float().mean().item())

                act_exec = torch.clamp(act_raw, -1.0, 1.0)

                if args.mode == "anneal":
                    t_idx = torch.clamp(ep_step, max=EP_LEN - 1)
                    ep_hist_in[ar_n, t_idx] = cur_in.half()
                    ep_hist_act[ar_n, t_idx] = act_exec.half()
                    ep_hist_calm[ar_n, t_idx] = ~in_burst

                obs_next, _, bad_env = env.step(act_exec)
                min_bz = env.xpos[:, r_bids_phys, 2].min(dim=-1).values
                root_spd = torch.linalg.norm(env.qvel[:, env._root_dof_adr : env._root_dof_adr + 3], dim=-1)
                bad = bad_env | (min_bz < -0.005) | (root_spd > 10.0)

                prev_pt = cur_pt
                cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link, g_pos)
                cur_pt = cur_gpts[ar_n, w_part]
                v_pt = (cur_pt - prev_pt) / dt
                d_pos = torch.linalg.norm(w_tgt - cur_pt, dim=-1)
                pt_spd = torch.linalg.norm(v_pt, dim=-1)

                # Clean, non-poisonable dense + calm-hold reward (100% identical for Baseline and Anneal!)
                r_close = 0.60 * torch.exp(-d_pos / 0.35) + 1.40 * torch.exp(-d_pos / 0.10)
                r_prog = 2.50 * torch.clamp(prev_d_pos - d_pos, -0.06, 0.06) / 0.06
                in_zone = (d_pos <= HOLD_DIST_M) & (~bad)
                in_calm_hold = in_zone & (pt_spd <= HOLD_SPEED_MPS)
                r_calm = 2.20 * in_zone.float() * torch.exp(-pt_spd / 0.25)

                hold_ticks = torch.where(in_calm_hold, hold_ticks + 1, torch.zeros_like(hold_ticks))
                just_solved = (hold_ticks == HOLD_TICKS_REQ) & (~ep_solved)
                ep_solved = ep_solved | just_solved

                r_streak = 0.20 * torch.clamp(hold_ticks.float(), max=float(HOLD_TICKS_REQ)) * in_calm_hold.float()
                r_sust_bonus = 2.50 * (ep_solved & in_calm_hold).float()
                rew = r_close + r_prog + r_calm + r_streak + 15.0 * just_solved.float() + r_sust_bonus - 5.0 * bad.float()

                # Track episode min distance (for calm states) & explorer stall
                improved_cool = (d_pos < best_d_since_cool - 0.015) | in_zone
                best_d_since_cool = torch.minimum(best_d_since_cool, d_pos)
                stall_ticks = torch.where(improved_cool | in_burst, torch.zeros_like(stall_ticks), stall_ticks + 1)

                calm_better = (~in_burst) & (~bad) & (pt_spd <= 0.60) & (d_pos < ep_min_d)
                ep_min_d = torch.where(calm_better, d_pos, ep_min_d)
                ep_min_t = torch.where(calm_better, ep_step, ep_min_t)

                ep_step += 1
                timeout = ep_step >= EP_LEN
                done = bad | timeout

                # Update Per-Target Stepping-Stone Archive (Anneal mode only, clean non-burst states!)
                if args.mode == "anneal" and not in_polish and (t % 8 == 7):
                    cand_ok = (~bad) & (~in_burst) & (pt_spd <= 1.2)
                    # Score: closeness + quietness bonus (prefers reachable stepping stones near target!)
                    cand_sc = -d_pos + 0.08 * torch.exp(-pt_spd / 0.4)
                    cand_sc = torch.where(cand_ok, cand_sc, torch.full_like(cand_sc, -1e9))
                    sc_mat = cand_sc.view(K_T, W_per_T)
                    best_vals, best_lanes = sc_mat.max(dim=1)
                    for k_i in range(K_T):
                        bv = float(best_vals[k_i].item())
                        if bv <= -1e8:
                            continue
                        wid = k_i * W_per_T + int(best_lanes[k_i].item())
                        q_cand = env.qpos[wid]
                        # Check diversity vs existing slots in target k_i's archive
                        if bool(arch_valid[k_i].any()):
                            v_idx = torch.where(arch_valid[k_i])[0]
                            q_diffs = torch.linalg.norm(arch_qpos[k_i, v_idx] - q_cand.unsqueeze(0), dim=-1)
                            min_qd, near_sub = q_diffs.min(dim=0)
                            if float(min_qd.item()) < 0.25:
                                near_slot = int(v_idx[int(near_sub.item())].item())
                                if bv > float(arch_score[k_i, near_slot].item()) + 0.02:
                                    arch_qpos[k_i, near_slot].copy_(q_cand)
                                    arch_qvel[k_i, near_slot].copy_(env.qvel[wid])
                                    arch_sact[k_i, near_slot].copy_(env.smoothed_action[wid])
                                    arch_score[k_i, near_slot] = bv
                                continue
                        # Insert into empty slot or replace worst slot if strictly better
                        if not bool(arch_valid[k_i].all()):
                            slot = int(torch.where(~arch_valid[k_i])[0][0].item())
                        else:
                            slot = int(torch.argmin(arch_score[k_i]).item())
                            if bv <= float(arch_score[k_i, slot].item()) + 0.015:
                                continue
                        arch_qpos[k_i, slot].copy_(q_cand)
                        arch_qvel[k_i, slot].copy_(env.qvel[wid])
                        arch_sact[k_i, slot].copy_(env.smoothed_action[wid])
                        arch_score[k_i, slot] = bv
                        arch_valid[k_i, slot] = True

                # Harvest verified Birth #0 winning episodes BEFORE resetting done worlds!
                if bool(done.any()):
                    d_ids = torch.where(done)[0]
                    b0_done = d_ids[ep_from_birth0[d_ids]]
                    if b0_done.numel() > 0:
                        upd_b0_eps += int(b0_done.numel())
                        upd_b0_solves += int(ep_solved[b0_done].sum().item())
                        # Update per-target Birth #0 solve EMA
                        for k_i in range(K_T):
                            km = w_tid[b0_done] == k_i
                            if bool(km.any()):
                                sr_k = float(ep_solved[b0_done[km]].float().mean().item())
                                target_b0_ema[k_i] = 0.85 * target_b0_ema[k_i] + 0.15 * sr_k

                        if args.mode == "anneal":
                            # Vectorized filter so Python loop only visits qualifying Birth#0 winning/record trajectories
                            b0_tids = w_tid[b0_done]
                            b0_sol = ep_solved[b0_done]
                            b0_md = ep_min_d[b0_done]
                            b0_ok = ~bad[b0_done]
                            qual = b0_ok & (b0_sol | ((~elite_has_solve[b0_tids]) & (b0_md < target_best_b0_dist[b0_tids] - 0.01) & (b0_md < 0.45)))
                            if bool(qual.any()):
                                q_wids = b0_done[qual]
                                # Cap to at most 48 insertions per tick to keep it instant
                                if q_wids.numel() > 48:
                                    q_wids = q_wids[torch.randperm(q_wids.numel(), device=device)[:48]]
                                for wid_t in q_wids:
                                    wid = int(wid_t.item())
                                    k_i = int(w_tid[wid].item())
                                    solved_w = bool(ep_solved[wid].item())
                                    md_w = float(ep_min_d[wid].item())
                                    if solved_w:
                                        if not bool(elite_has_solve[k_i].item()):
                                            elite_has_solve[k_i] = True
                                            elite_ptr[k_i] = 0
                                            elite_size[k_i] = 0
                                        L_save = min(int(ep_step[wid].item()), EP_LEN)
                                    else:
                                        if md_w >= float(target_best_b0_dist[k_i].item()) - 0.005:
                                            continue
                                        target_best_b0_dist[k_i] = min(float(target_best_b0_dist[k_i].item()), md_w)
                                        L_save = min(int(ep_min_t[wid].item()) + 1, EP_LEN)
                                    if L_save >= 8:
                                        p0 = int(elite_ptr[k_i].item())
                                        idx_ring = (torch.arange(L_save, device=device) + p0) % ELITE_CAP_T
                                        elite_in[k_i, idx_ring] = ep_hist_in[wid, :L_save]
                                        elite_act[k_i, idx_ring] = ep_hist_act[wid, :L_save]
                                        w_vec = torch.where(ep_hist_calm[wid, :L_save], 1.0, 0.30).half()
                                        if not solved_w:
                                            w_vec = w_vec * 0.40
                                        elite_w[k_i, idx_ring] = w_vec
                                        elite_ptr[k_i] = (p0 + L_save) % ELITE_CAP_T
                                        elite_size[k_i] = min(ELITE_CAP_T, int(elite_size[k_i].item()) + L_save)

                # Bootstrap value on timeout (never on bad)
                next_in_pre, _, _ = build_features_gpu(env, obs_next, cur_pt, v_pt, w_part, w_tgt, hold_ticks, G, L)
                if bool((timeout & (~bad)).any()):
                    to_ids = torch.where(timeout & (~bad))[0]
                    rew[to_ids] = rew[to_ids] + args.gamma * ac.value_only(next_in_pre[to_ids])

                buf_in[t] = cur_in
                buf_act[t] = act_raw
                buf_logp[t] = logp
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = done.float()
                buf_onpol[t] = ~in_burst

                # Reset done worlds
                if bool(done.any()):
                    d_ids = torch.where(done)[0]
                    use_arch = torch.zeros(d_ids.numel(), dtype=torch.bool, device=device)
                    if args.mode == "anneal" and not in_polish:
                        # Archive lanes branch from their target's Archive when available & target isn't already mastered
                        d_tids = w_tid[d_ids]
                        has_a = arch_valid[d_tids].any(dim=-1)
                        not_mastered = target_b0_ema[d_tids] < 0.65
                        use_arch = is_arch_lane[d_ids] & has_a & not_mastered

                    b0_ids = d_ids[~use_arch]
                    ar_ids = d_ids[use_arch]
                    if b0_ids.numel() > 0:
                        env.reset_worlds(b0_ids, q_jitter=0.015)
                        ep_from_birth0[b0_ids] = True
                    if ar_ids.numel() > 0:
                        a_tids = w_tid[ar_ids]
                        # Pick random valid archive slot per world
                        q_sel = torch.zeros((ar_ids.numel(), env.nq), device=device)
                        v_sel = torch.zeros((ar_ids.numel(), env.nv), device=device)
                        s_sel = torch.zeros((ar_ids.numel(), env.act_dim), device=device)
                        for idx_a in range(ar_ids.numel()):
                            ki = int(a_tids[idx_a].item())
                            val_slots = torch.where(arch_valid[ki])[0]
                            sl = int(val_slots[int(torch.randint(0, val_slots.numel(), (1,)).item())].item())
                            q_sel[idx_a] = arch_qpos[ki, sl]
                            v_sel[idx_a] = arch_qvel[ki, sl]
                            s_sel[idx_a] = arch_sact[ki, sl]
                        env.branch_from_snapshots(ar_ids, q_sel, v_sel, s_sel, q_jitter=0.02, v_jitter=0.03)
                        ep_from_birth0[ar_ids] = False

                    cur_gpts_d = all_geom_centers_world_gpu(
                        env.xpos[d_ids][:, r_bids], env.xquat[d_ids][:, r_bids], g_link, g_pos
                    )
                    cur_pt[d_ids] = cur_gpts_d[torch.arange(d_ids.numel(), device=device), w_part[d_ids]]
                    prev_pt[d_ids] = cur_pt[d_ids].clone()
                    hold_ticks[d_ids] = 0
                    ep_step[d_ids] = 0
                    ep_solved[d_ids] = False
                    ep_used_burst[d_ids] = False
                    d0_reset = torch.linalg.norm(w_tgt[d_ids] - cur_pt[d_ids], dim=-1)
                    ep_min_d[d_ids] = d0_reset
                    ep_min_t[d_ids] = 0
                    best_d_since_cool[d_ids] = d0_reset
                    burst_rem[d_ids] = 0
                    cool_rem[d_ids] = 0
                    stall_ticks[d_ids] = 0
                    obs_next = env.get_obs(apply_noise=True)
                    v_pt[d_ids] = 0.0

                obs = obs_next
                cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, v_pt, w_part, w_tgt, hold_ticks, G, L)

            # GAE
            next_val = ac.value_only(cur_in)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(R_STEPS)):
                nv = next_val if t == R_STEPS - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                buf_adv[t] = last_gae
            buf_ret = buf_adv + buf_val

        # Update per-target adaptive temperature (Anneal mode): solved -> T=0, stuck -> escalate up to T=3!
        if args.mode == "anneal" and not in_polish and upd % 8 == 0:
            for k_i in range(K_T):
                sr = float(target_b0_ema[k_i].item())
                if sr >= 0.35:
                    target_temp[k_i] = 0
                elif sr >= 0.10:
                    target_temp[k_i] = 1
                else:
                    target_temp[k_i] = min(3, int(target_temp[k_i].item()) + 1)

        # PPO Optimization (CRITICAL: raw burst ticks are 100% MASKED OUT of pg_loss!)
        b_in = buf_in.reshape(-1, in_dim)
        b_act = buf_act.reshape(-1, env.act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = buf_adv.reshape(-1)
        b_ret = buf_ret.reshape(-1)
        b_on = buf_onpol.reshape(-1)
        # Normalize advantage over on-policy calm ticks only
        on_adv = b_adv[b_on]
        adv_mean = on_adv.mean()
        adv_std = on_adv.std() + 1e-8
        b_adv = (b_adv - adv_mean) / adv_std

        B_tot = b_in.shape[0]
        mb_size = args.minibatch_size
        kl_acc, bc_acc, n_mb = 0.0, 0.0, 0

        if in_polish:
            # Gentle LR annealing during Final Polish
            frac_p = (upd - polish_start_upd) / max(1, total_updates - polish_start_upd)
            cur_lr = lr * (1.0 - 0.70 * frac_p)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_tot, device=device)
            for start in range(0, B_tot, mb_size):
                mb = perm[start : start + mb_size]
                new_logp, ent, new_v = ac.evaluate(b_in[mb], b_act[mb])
                on_m = b_on[mb]
                v_loss = 0.5 * (new_v - b_ret[mb]).pow(2).mean()

                if bool(on_m.any()):
                    log_ratio = torch.clamp(new_logp[on_m] - b_logp[mb][on_m], -6.0, 6.0)
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        kl_acc += ((ratio - 1.0) - log_ratio).mean().item()
                        n_mb += 1
                    adv_m = b_adv[mb][on_m]
                    pg1 = -adv_m * ratio
                    pg2 = -adv_m * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    ent_loss = ent[on_m].mean()
                else:
                    pg_loss = torch.zeros((), device=device)
                    ent_loss = torch.zeros((), device=device)

                ent_c = (args.ent_coef * 0.25) if in_polish else args.ent_coef
                loss = pg_loss + args.vf_coef * v_loss - ent_c * ent_loss

                # Verified Elite Distillation (ONLY winning Birth#0 holds or record calm approaches!)
                if args.mode == "anneal" and args.bc_coef > 0.0:
                    has_e = torch.where(elite_size > 16)[0]
                    if has_e.numel() > 0:
                        n_b = 1024
                        t_pick = has_e[torch.randint(0, has_e.numel(), (n_b,), device=device)]
                        s_max = elite_size[t_pick]
                        s_idx = (torch.rand(n_b, device=device) * s_max.float()).long()
                        e_in = elite_in[t_pick, s_idx].float()
                        e_act = elite_act[t_pick, s_idx].float()
                        e_w = elite_w[t_pick, s_idx].float()
                        mu_e, _, _ = ac.forward_dist(e_in)
                        bc_l = ((mu_e - e_act).pow(2).mean(dim=-1) * e_w).mean()
                        loss = loss + args.bc_coef * bc_l
                        bc_acc += float(bc_l.item())

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                optimizer.step()

        mean_kl = kl_acc / max(1, n_mb)
        if not in_polish:
            if mean_kl > 0.035:
                lr = max(1.0e-4, lr * 0.90)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
            elif mean_kl < 0.008:
                lr = min(6.0e-4, lr * 1.06)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

        # Periodic exact deterministic 0-teleport CPU evaluation & monotonic incumbent checkpointing!
        steps_done = upd * steps_per_upd
        if upd % args.eval_every == 0 or upd == total_updates:
            ev = evaluate_deterministic_cpu(
                ac, morph, part_ids_np, targets_np, labels, device, args.action_smoothing, EP_LEN, save_artifacts_dir=None
            )
            ev_key = (ev["n_solved"], -ev["mean_final_err_cm"])
            is_best = ev_key > best_eval_key
            if is_best:
                best_eval_key = ev_key
                best_state_dict = {k: v.detach().cpu().clone() for k, v in ac.state_dict().items()}
                best_eval_summary = ev
                torch.save({"ac_state": best_state_dict, "eval": ev, "steps": steps_done, "args": vars(args)}, out_dir / "best.pt")

            sps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            with torch.no_grad():
                _, std_now, _ = ac.forward_dist(cur_in[:256])
                std_mean = float(std_now.mean().item())
                std_min_v = float(std_now.min().item())
            temps_str = "".join(str(int(x)) for x in target_temp.tolist())
            solved_e = int(elite_has_solve.sum().item()) if args.mode == "anneal" else 0
            rec = {
                "upd": upd,
                "steps": steps_done,
                "sps": round(sps, 0),
                "det_solved": ev["n_solved"],
                "det_tiers": ev["tier_solved"],
                "det_final_err_cm": ev["mean_final_err_cm"],
                "det_min_err_cm": ev["mean_min_err_cm"],
                "best_solved": best_eval_key[0],
                "best_err_cm": round(-best_eval_key[1], 2),
                "train_b0_sr": round(upd_b0_solves / max(1, upd_b0_eps), 3),
                "std_mean": round(std_mean, 3),
                "std_min": round(std_min_v, 3),
                "burst_pct": round(100.0 * upd_burst_frac / R_STEPS, 1),
                "bc_loss": round(bc_acc / max(1, n_mb), 4),
                "elite_solved_targets": solved_e,
            }
            history.append(rec)
            star = " ★NEW BEST★" if is_best else ""
            print(
                f"upd {upd:3d}/{total_updates} | {steps_done/1e6:5.1f}M ({sps/1e3:5.1f}k/s) | "
                f"DET 0-TP Held={ev['n_solved']:2d}/16 (T1-4={ev['tier_solved']}) err={ev['mean_final_err_cm']:5.1f}cm | "
                f"BEST={best_eval_key[0]:2d}/16 ({-best_eval_key[1]:4.1f}cm) | "
                f"std={std_mean:.2f}(min {std_min_v:.2f}) | burst={rec['burst_pct']:4.1f}% T={temps_str} elite={solved_e:2d}{star}",
                flush=True,
            )

    # Restore strictly best monotonic incumbent for final artifacts (filmstrip + playable 3D .npz!)
    if best_state_dict is not None:
        ac.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    final_ev = evaluate_deterministic_cpu(
        ac, morph, part_ids_np, targets_np, labels, device, args.action_smoothing, EP_LEN, save_artifacts_dir=out_dir
    )
    (out_dir / "summary.json").write_text(
        json.dumps({"mode": args.mode, "args": vars(args), "final_best_eval": final_ev, "history": history}, indent=2),
        encoding="utf-8",
    )
    print("\n=== FINAL MONOTONIC BEST DETERMINISTIC 0-TELEPORT RESULTS ===", flush=True)
    print(f"Mode={args.mode.upper()} | Held >=1.0s: {final_ev['n_solved']}/16 | Tiers={final_ev['tier_solved']} | mean_final_err={final_ev['mean_final_err_cm']:.1f}cm", flush=True)
    for r in final_ev["per_target"]:
        mark = "HOLD" if r["solved"] else "----"
        print(f"  [#{r['id']:02d} {mark}] {r['label']:<22} ({r['part']:<6}) | hold={r['max_hold_sec']:4.2f}s | minE={r['min_err_cm']:5.1f}cm | finalE={r['final_err_cm']:5.1f}cm | v={r['final_spd_mps']:.2f}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["baseline", "anneal"], required=True)
    p.add_argument("--save-dir", type=str, required=True)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--ep-len", type=int, default=EP_LEN_DEFAULT)
    p.add_argument("--total-steps", type=int, default=25_000_000)
    p.add_argument("--minibatch-size", type=int, default=32768)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.20)
    p.add_argument("--vf-coef", type=float, default=0.50)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--bc-coef", type=float, default=0.10)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
