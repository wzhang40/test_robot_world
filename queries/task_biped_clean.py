"""Common-Sense Upright 2-Foot Standing & Bipedal Forward Walking Task Plug-In (`queries/task_biped_clean.py`).

Designed for strict sequential, zero-loophole mastery on real legged hardware (`configs/robots/*.xml` +
`configs/biology/*_biology.json`) with ZERO edits to `core/`:
  1. Uses each robot's verified `<keyframe name="home">` upright 2-foot standing pose (CoM centered over flat soles
     barely kissing `z = 0`), initializing the Actor output bias at `atanh(a_home)` so Update 0 holds `ctrl_home`.
  2. Multi-link common-sense orientation (`reference_bodies`, e.g. both `pelvis` AND `torso_link` on H1; both
     `trunk_base` AND `jaw_soft` on MicroDuck) — preventing waist-twisting or torso-folding loopholes.
  3. Strict feet-only floor support (`foot_bodies`): ANY non-foot collision geom touching the floor immediately
     terminates the episode (`failed = True`), eliminating knee-walking, butt-sitting, and face-sledding.
  4. Strict hardware limits & smoothness: datasheet `motor_noise` + `sensor_noise`, `exp(-pain_weight * pain)` +
     hard pain termination (`pain > max_safe_pain`), action-slew smoothness, and `< 1e-4` GPU/CPU parity check.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from core.axes_and_biology import quat_to_rotmat_gpu
from core.blind_env import BlindRobotEnv
from core.kinematics import introspect_morphology
from core.universal_gpu_env import UniversalMjWarpEnv
from queries.exploration_strategies import ExplorationController
from queries.minimal_physics_jumps import (
    geom_vertical_center_cpu,
    geom_vertical_half_cpu,
    infer_floor_offset_cpu,
)
from queries.minimal_se3_modes import infer_world_frame, log
from queries.ppo_solver import ModularActorCritic

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _quat_rotate_axis_angle_wxyz(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    s = math.sin(0.5 * angle_rad)
    return np.array([math.cos(0.5 * angle_rad), a[0] * s, a[1] * s, a[2] * s], dtype=np.float64)


class CleanBipedTask:
    """`TaskPlugin` for Task 1 (`mode='stand'`) and Task 2 (`mode='walk'`, warm-started from `stand`)."""

    is_finite_horizon = False

    def __init__(
        self,
        robot: str,
        mode: str = "stand",
        envs_per_mode: int = 1536,
        episode_steps: int = 500,
        verify_ticks: int = 750,
        motor_noise: float = 0.02,
        sensor_noise: float = 0.015,
        pain_weight: float = 1.0,
        gamma: float = 0.992,
        gae_lam: float = 0.95,
        device: torch.device | None = None,
    ) -> None:
        if mode not in ("stand", "walk"):
            raise ValueError(f"mode must be 'stand' or 'walk', got {mode}")
        self.robot = robot
        self.mode = mode
        self.solver_tag = f"clean_biped_{mode}_v1"
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.num_modes = 1
        self.envs_per_mode = int(envs_per_mode)
        self.N = self.envs_per_mode
        self.episode_steps = int(episode_steps)
        self.verify_ticks = int(verify_ticks)
        self.motor_noise = float(motor_noise)
        self.sensor_noise = float(sensor_noise)
        self.pain_weight = float(pain_weight)
        self.gamma = float(gamma)
        self.gae_lam = float(gae_lam)
        self.init_log_std = -1.75

        stem = Path(robot).stem
        bio_p = _REPO_ROOT / "configs" / "biology" / f"{stem}_biology.json"
        self.bio: dict[str, Any] = json.loads(bio_p.read_text(encoding="utf-8")) if bio_p.is_file() else {}
        self.max_safe_pain = float(self.bio.get("max_safe_pain", 4.0))
        self.safe_force_bw = float(self.bio.get("default_part_contact", {}).get("safe_force_bw", 2.6))

        self.cpu_ref = BlindRobotEnv(
            robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False
        )
        self.cpu_ref.reset(seed=0)
        m = self.cpu_ref.model
        self.dt = float(m.opt.timestep * 10)

        probe_gpu = UniversalMjWarpEnv(
            robot=robot, num_envs=8, frame_skip=10, action_smoothing=0.55, device=str(self.device)
        )
        self.L = float(introspect_morphology(probe_gpu)["L_span"])
        self.act_dim = int(probe_gpu.act_dim)
        # Identical obs layout for BOTH `stand` and `walk`:
        # `[blind_onboard_obs, u_fwd_in_root (3), v_body/v0 (3), spot_anchor_xy_in_root (2), prev_action (A)]`
        self.base_task_obs_dim = int(probe_gpu.obs_dim + 8 + self.act_dim)
        del probe_gpu

        g_mag = max(float(np.linalg.norm(m.opt.gravity)), 1e-3)
        self.g_eff = g_mag if g_mag > 0.1 else 9.81
        self.v0 = math.sqrt(self.g_eff * self.L)
        self.tau0 = math.sqrt(self.L / self.g_eff)
        self.omega0 = 1.0 / max(self.tau0, 1e-4)

        ext_bids = set(getattr(self.cpu_ref, "_ext_body_ids", []))
        self.robot_bids = [b for b in range(1, m.nbody) if b not in ext_bids]
        b_masses = m.body_mass[self.robot_bids].astype(np.float64)
        self.total_mass = float(np.sum(b_masses))
        self.b_masses_norm = (b_masses / max(self.total_mass, 1e-6)).astype(np.float32)
        self.F0 = max(self.total_mass * self.g_eff, 1e-3)
        self.root_bid = int(m.body(self.cpu_ref._root_name).id)
        self.root_qadr = (
            int(m.joint(self.cpu_ref._root_freejoint_name).qposadr[0]) if self.cpu_ref._root_freejoint_name else 0
        )

        self.u_front, self.l_left, self.n0_up = infer_world_frame(m)
        self.z_floor = infer_floor_offset_cpu(m, set(self.robot_bids), self.n0_up)

        # Load verified upright 2-foot `<keyframe name="home">` (or fallback to qpos0)
        if m.nkey > 0:
            self.q_home = m.key_qpos[0].astype(np.float32).copy()
            ctrl_home = m.key_ctrl[0].astype(np.float64).copy()
        else:
            self.q_home = m.qpos0.astype(np.float32).copy()
            ctrl_home = np.zeros(self.act_dim, dtype=np.float64)
        self.v_home = np.zeros(m.nv, dtype=np.float32)
        self.a_home = np.clip(
            2.0 * (ctrl_home - self.cpu_ref._ctrl_low)
            / np.maximum(self.cpu_ref._ctrl_high - self.cpu_ref._ctrl_low, 1e-6)
            - 1.0,
            -0.96,
            0.96,
        ).astype(np.float32)
        self.init_action_bias = np.arctanh(np.clip(self.a_home, -0.95, 0.95)).astype(np.float32)

        # Forward kinematics at exact `q_home` to establish common-sense multi-link UP/FRONT axes & standing height
        d0 = mujoco.MjData(m)
        d0.qpos[:] = self.q_home.astype(np.float64)
        mujoco.mj_forward(m, d0)
        com_home = np.sum(d0.xipos[self.robot_bids] * self.b_masses_norm[:, None], axis=0)
        self.h_home = float(com_home @ self.n0_up) - self.z_floor

        ref_names = list(self.bio.get("reference_bodies", [self.cpu_ref._root_name]))
        self.ref_bids = [int(m.body(bn).id) for bn in ref_names]
        # In each reference body's frame at `q_home`, store the exact unit vectors pointing along world `+n0_up` & `+u_front`
        self.ref_local_up = np.stack(
            [(d0.xmat[b].reshape(3, 3).T @ self.n0_up) for b in self.ref_bids], axis=0
        ).astype(np.float32)
        self.ref_local_fwd = np.stack(
            [(d0.xmat[b].reshape(3, 3).T @ self.u_front) for b in self.ref_bids], axis=0
        ).astype(np.float32)
        self.root_local_fwd = (d0.xmat[self.root_bid].reshape(3, 3).T @ self.u_front).astype(np.float32)

        # Separate foot collision geoms vs non-foot collision geoms (strict feet-only ground contact!)
        foot_bnames = set(self.bio.get("foot_bodies", []))
        self.foot_bids = [int(m.body(bn).id) for bn in foot_bnames]
        foot_bid_set = set(self.foot_bids)
        robot_bid_set = set(self.robot_bids)
        self.phys_gids = [
            g for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) in robot_bid_set
            and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
        ]
        self.foot_gids = [g for g in self.phys_gids if int(m.geom_bodyid[g]) in foot_bid_set]
        self.non_foot_gids = [g for g in self.phys_gids if int(m.geom_bodyid[g]) not in foot_bid_set]
        self.floor_gids_cpu = {
            g for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) == 0 and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
        }
        # Floor touch threshold for non-foot collision geoms (`2 mm` above floor plane; standing clearance is >= 25..61 mm)
        self.non_foot_z_eps = 0.0020

        self.j_qadrs = np.array([int(m.joint(jn).qposadr[0]) for jn in self.cpu_ref._joint_names], dtype=np.int64)
        self.j_dadrs = np.array([int(m.joint(jn).dofadr[0]) for jn in self.cpu_ref._joint_names], dtype=np.int64)
        self.qj_home = self.q_home[self.j_qadrs].astype(np.float32)
        self.j_spans = np.where(
            self.cpu_ref._jnt_limited,
            np.maximum(self.cpu_ref._jnt_high - self.cpu_ref._jnt_low, 0.40),
            np.full_like(self.cpu_ref._jnt_high, math.pi),
        ).astype(np.float32)

        self._verify_gpu_cpu_parity()

        self.gpu_env = UniversalMjWarpEnv(
            robot=robot,
            num_envs=self.N,
            frame_skip=10,
            action_smoothing=0.55,
            motor_noise=self.motor_noise,
            sensor_noise=self.sensor_noise,
            device=str(self.device),
        )
        self.xipos_g = wp.to_torch(self.gpu_env.mjw_data.xipos)
        self.gxpos_g = wp.to_torch(self.gpu_env.mjw_data.geom_xpos)
        self.gxquat_g = wp.to_torch(self.gpu_env.mjw_data.geom_xquat)
        self.xfrc_g = wp.to_torch(self.gpu_env.mjw_data.xfrc_applied)
        self.qfrc_act_g = wp.to_torch(self.gpu_env.mjw_data.qfrc_actuator)

        self.b_ids_g = torch.tensor(self.robot_bids, dtype=torch.long, device=self.device)
        self.b_mass_g = torch.tensor(self.b_masses_norm, dtype=torch.float32, device=self.device).view(1, -1, 1)
        self.ref_bids_g = torch.tensor(self.ref_bids, dtype=torch.long, device=self.device)
        self.ref_up_g = torch.tensor(self.ref_local_up, dtype=torch.float32, device=self.device)    # (R, 3)
        self.ref_fwd_g = torch.tensor(self.ref_local_fwd, dtype=torch.float32, device=self.device)  # (R, 3)
        self.n0_g = torch.tensor(self.n0_up, dtype=torch.float32, device=self.device).view(1, 3)
        self.uf_g = torch.tensor(self.u_front, dtype=torch.float32, device=self.device).view(1, 3)
        self.ll_g = torch.tensor(self.l_left, dtype=torch.float32, device=self.device).view(1, 3)

        # Precompute non-foot geom metadata on GPU for exact `O(1)` floor-touch check
        nf = self.non_foot_gids
        self.nf_gids_g = torch.tensor(nf, dtype=torch.long, device=self.device)
        self.nf_types_g = torch.tensor([int(m.geom_type[g]) for g in nf], dtype=torch.long, device=self.device).view(1, -1)
        self.nf_sizes_g = torch.tensor(np.asarray(m.geom_size[nf], dtype=np.float32), device=self.device).unsqueeze(0)
        self.nf_aabb_c_g = torch.tensor(np.asarray(m.geom_aabb[nf, :3], dtype=np.float32), device=self.device).unsqueeze(0)
        self.nf_aabb_h_g = torch.tensor(np.abs(np.asarray(m.geom_aabb[nf, 3:6], dtype=np.float32)), device=self.device).unsqueeze(0)
        self.nf_rbound_g = torch.tensor(np.asarray(m.geom_rbound[nf], dtype=np.float32), device=self.device).unsqueeze(0)

        self.j_qadrs_g = torch.tensor(self.j_qadrs, dtype=torch.long, device=self.device)
        self.j_dadrs_g = torch.tensor(self.j_dadrs, dtype=torch.long, device=self.device)
        self.qj_home_g = torch.tensor(self.qj_home, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.j_spans_g = torch.tensor(self.j_spans, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.q_home_g = torch.tensor(self.q_home, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.v_home_g = torch.tensor(self.v_home, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.a_home_g = torch.tensor(self.a_home, dtype=torch.float32, device=self.device).unsqueeze(0)

        self.prev_act = self.a_home_g.expand(self.N, -1).clone()
        self.start_com = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.prev_com = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.vcom = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.timer = (torch.arange(self.N, dtype=torch.long, device=self.device) * 37) % self.episode_steps
        self.push_rem = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.push_f = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)

    def _verify_gpu_cpu_parity(self) -> None:
        """Mandatory `< 1e-4` GPU (`MJWarp`) vs `fp64` CPU parity smoke check before training."""
        g_test = UniversalMjWarpEnv(
            robot=self.robot, num_envs=2, frame_skip=10, action_smoothing=0.55,
            motor_noise=0.0, sensor_noise=0.0, device=str(self.device),
        )
        c_test = BlindRobotEnv(
            robot=self.robot, max_steps=0, frame_skip=10, action_smoothing=0.55,
            sensor_noise=0.0, randomize_reset=False,
        )
        c_test.reset(seed=0)
        c_test.data.qpos[:] = self.q_home.astype(np.float64)
        c_test.data.qvel[:] = 0.0
        c_test._smoothed_action[:] = self.a_home.astype(np.float64)
        ctrl0 = c_test._ctrl_low + 0.5 * (c_test._smoothed_action + 1.0) * (c_test._ctrl_high - c_test._ctrl_low)
        for ia, an in enumerate(c_test._act_names):
            c_test.data.actuator(an).ctrl = ctrl0[ia]
        mujoco.mj_forward(c_test.model, c_test.data)

        ids = torch.tensor([0, 1], dtype=torch.long, device=self.device)
        qh = torch.tensor(self.q_home, dtype=torch.float32, device=self.device).unsqueeze(0).expand(2, -1)
        vh = torch.zeros((2, c_test.model.nv), dtype=torch.float32, device=self.device)
        ah = torch.tensor(self.a_home, dtype=torch.float32, device=self.device).unsqueeze(0).expand(2, -1)
        g_test.branch_from_snapshots(ids, qh, vh, ah, q_jitter=0.0, v_jitter=0.0)

        rng = np.random.default_rng(7)
        max_q_err, max_o_err = 0.0, 0.0
        for _ in range(12):
            act = np.clip(self.a_home + 0.08 * rng.standard_normal(self.act_dim), -1.0, 1.0).astype(np.float32)
            c_test.step(act)
            g_test.step(torch.tensor(act, device=self.device).unsqueeze(0).expand(2, -1), apply_sensor_noise=False)
            gq = g_test.qpos[0].detach().cpu().numpy()
            go = g_test.get_obs(apply_noise=False)[0].detach().cpu().numpy()
            co = c_test._get_obs()
            max_q_err = max(max_q_err, float(np.max(np.abs(gq - c_test.data.qpos))))
            max_o_err = max(max_o_err, float(np.max(np.abs(go - co))))
        c_test.close()
        log(f"[PARITY CHECK | {Path(self.robot).stem}] 120-substep max_qpos_err={max_q_err:.2e} | max_obs_err={max_o_err:.2e}")
        assert max_q_err < 1e-4, f"GPU/CPU qpos parity failed: {max_q_err}"

    def _hardware_pain_gpu(self) -> torch.Tensor:
        """First-principles hardware overload pain:
          1. Joint-stop ligament overload (`lp` from `compute_normal_pain()`: passive stop torque > 1.1 tau_max or over-limit rad).
          2. Impact / load shock exceeding datasheet `safe_force_bw * M * g` (e.g. `2.6 * body_weight` per link, so normal
             1-foot stance `1.0..2.2 * body_weight` during standing/walking has zero false pain, while stomps/crashes hurt!).
        """
        _, lp = self.gpu_env.compute_normal_pain()
        raw_touch = torch.clamp(self.gpu_env.sensordata[:, self.gpu_env._touch_idx], min=0.0)
        f_safe = self.safe_force_bw * self.F0
        impact_p = (torch.clamp(raw_touch - f_safe, min=0.0) / f_safe).sum(dim=-1)
        return torch.clamp(lp + impact_p, 0.0, 25.0)

    def _hardware_pain_cpu(self, env: BlindRobotEnv) -> float:
        _, lp = env.compute_normal_pain()
        f_safe = self.safe_force_bw * self.F0
        impact_p = 0.0
        for s in env._sensor_groups["touch"]:
            ft = max(0.0, float(env.data.sensor(s).data[0]))
            if ft > f_safe:
                impact_p += (ft - f_safe) / f_safe
        return float(min(25.0, lp + impact_p))

    def _com_gpu(self) -> torch.Tensor:
        return (torch.nan_to_num(self.xipos_g[:, self.b_ids_g, :], nan=0.0) * self.b_mass_g).sum(dim=1)

    def _non_foot_touch_gpu(self) -> torch.Tensor:
        if len(self.non_foot_gids) == 0:
            return torch.zeros(self.N, dtype=torch.bool, device=self.device)
        n_nf = len(self.non_foot_gids)
        xp = self.gxpos_g[:, self.nf_gids_g, :]                 # (N, G, 3)
        xq = torch.nan_to_num(self.gxquat_g[:, self.nf_gids_g, :], nan=0.0).reshape(self.N * n_nf, 4)
        xm = quat_to_rotmat_gpu(xq).reshape(self.N, n_nf, 3, 3)
        n0 = self.n0_g.view(1, 1, 3)
        is_mesh = (self.nf_types_g == int(mujoco.mjtGeom.mjGEOM_MESH)).unsqueeze(-1)
        mesh_off = torch.matmul(xm, self.nf_aabb_c_g.unsqueeze(-1)).squeeze(-1)
        gp = torch.where(is_mesh, xp + mesh_off, xp)
        zc = (gp * n0).sum(dim=-1) - self.z_floor

        # Exact vertical half-extents for sphere(2), capsule(3), cylinder(5), box(6), mesh(7)
        r_proj = torch.matmul(xm.transpose(-1, -2), n0.unsqueeze(-1)).squeeze(-1).abs()  # (N, G, 3)
        rx, ry, rz = r_proj[..., 0], r_proj[..., 1], r_proj[..., 2]
        s0, s1, s2 = self.nf_sizes_g[..., 0], self.nf_sizes_g[..., 1], self.nf_sizes_g[..., 2]
        gt = self.nf_types_g
        zh = self.nf_rbound_g.expand(self.N, -1)
        zh = torch.where(gt == int(mujoco.mjtGeom.mjGEOM_SPHERE), s0, zh)
        zh = torch.where(gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE), s0 + s1 * rz, zh)
        zh = torch.where(
            gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            s1 * rz + s0 * torch.sqrt(torch.clamp(1.0 - rz * rz, min=0.0)),
            zh,
        )
        zh = torch.where(gt == int(mujoco.mjtGeom.mjGEOM_BOX), s0 * rx + s1 * ry + s2 * rz, zh)
        zh = torch.where(
            gt == int(mujoco.mjtGeom.mjGEOM_MESH),
            self.nf_aabb_h_g[..., 0] * rx + self.nf_aabb_h_g[..., 1] * ry + self.nf_aabb_h_g[..., 2] * rz,
            zh,
        )
        min_z_bot = (zc - zh).min(dim=-1).values
        return min_z_bot <= self.non_foot_z_eps

    def _ref_align_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        # q_ref: (N, R, 4) -> R_ref: (N, R, 3, 3)
        n_r = len(self.ref_bids)
        q_ref = torch.nan_to_num(self.gpu_env.xquat[:, self.ref_bids_g, :], nan=0.0).reshape(self.N * n_r, 4)
        R_ref = quat_to_rotmat_gpu(q_ref).reshape(self.N, n_r, 3, 3)
        up_w = torch.matmul(R_ref, self.ref_up_g.unsqueeze(0).unsqueeze(-1)).squeeze(-1)
        fw_w = torch.matmul(R_ref, self.ref_fwd_g.unsqueeze(0).unsqueeze(-1)).squeeze(-1)
        u_dots = (up_w * self.n0_g.unsqueeze(1)).sum(dim=-1)
        f_dots = (fw_w * self.uf_g.unsqueeze(1)).sum(dim=-1)
        return u_dots.min(dim=-1).values, f_dots.min(dim=-1).values

    def reset_all_gpu(self) -> torch.Tensor:
        ids = torch.arange(self.N, dtype=torch.long, device=self.device)
        self.reset_worlds_gpu(ids)
        self.timer = (torch.arange(self.N, dtype=torch.long, device=self.device) * 37) % self.episode_steps
        return ids

    def reset_worlds_gpu(self, w_ids: torch.Tensor) -> None:
        nw = int(w_ids.numel())
        if nw == 0:
            return
        # Reset cleanly at `q_home` first (zero floor penetration!), then perturb ONLY joint angles, root orientation & velocities
        self.gpu_env.branch_from_snapshots(
            w_ids,
            self.q_home_g.expand(nw, -1),
            self.v_home_g.expand(nw, -1),
            self.a_home_g.expand(nw, -1),
            q_jitter=0.0,
            v_jitter=0.0,
        )
        ang_jit = 0.020 if self.mode == "stand" else 0.012
        vel_jit = 0.040 if self.mode == "stand" else 0.020
        # Lift root z by +1.5 mm so small joint perturbations never embed soles inside floor plane
        if self.cpu_ref._root_freejoint_name:
            ra = self.root_qadr
            self.gpu_env.qpos[w_ids, ra + 2] = self.q_home_g[0, ra + 2] + 0.0015
            dq = ang_jit * torch.randn((nw, 3), device=self.device)
            q_cur = self.gpu_env.qpos[w_ids, ra + 3 : ra + 7]
            q_pert = torch.cat([torch.ones((nw, 1), device=self.device), 0.5 * dq], dim=-1)
            q_pert = q_pert / torch.linalg.norm(q_pert, dim=-1, keepdim=True)
            # Small-angle quaternion perturbation `q_pert * q_cur` (at q_home=[1,0,0,0], q_pert * I == q_pert)
            w1, x1, y1, z1 = q_pert[:, 0:1], q_pert[:, 1:2], q_pert[:, 2:3], q_pert[:, 3:4]
            w2, x2, y2, z2 = q_cur[:, 0:1], q_cur[:, 1:2], q_cur[:, 2:3], q_cur[:, 3:4]
            self.gpu_env.qpos[w_ids, ra + 3 : ra + 7] = torch.cat([
                w1*w2 - x1*x2 - y1*y2 - z1*z2,
                w1*x2 + x1*w2 + y1*z2 - z1*y2,
                w1*y2 - x1*z2 + y1*w2 + z1*x2,
                w1*z2 + x1*y2 - y1*x2 + z1*w2,
            ], dim=-1)
        j_lo = torch.tensor(self.cpu_ref._jnt_low, dtype=torch.float32, device=self.device).unsqueeze(0)
        j_hi = torch.tensor(self.cpu_ref._jnt_high, dtype=torch.float32, device=self.device).unsqueeze(0)
        qj_new = self.qj_home_g + ang_jit * torch.randn((nw, len(self.j_qadrs)), device=self.device)
        self.gpu_env.qpos[w_ids.unsqueeze(-1), self.j_qadrs_g.unsqueeze(0)] = torch.clamp(qj_new, j_lo + 0.03, j_hi - 0.03)
        self.gpu_env.qvel[w_ids] = (vel_jit * self.v0) * torch.randn((nw, self.cpu_ref.model.nv), device=self.device) * 0.25
        if self.gpu_env._forward_graph is not None:
            wp.capture_launch(self.gpu_env._forward_graph)

        self.prev_act[w_ids] = self.a_home_g.expand(nw, -1)
        c_init = self._com_gpu()[w_ids]
        self.start_com[w_ids] = c_init
        self.prev_com[w_ids] = c_init
        self.vcom[w_ids] = 0.0
        self.timer[w_ids] = 0
        self.push_rem[w_ids] = 0
        self.push_f[w_ids] = 0.0
        self.xfrc_g[w_ids] = 0.0

    def read_task_obs_and_phi_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cpu_ref._root_freejoint_name:
            far = self.gpu_env.qpos[:, self.root_qadr : self.root_qadr + 2].abs().max(dim=-1).values > 35.0
            if bool(far.any()):
                fi = torch.where(far)[0]
                sh = self.gpu_env.qpos[fi, self.root_qadr : self.root_qadr + 2].clone()
                self.gpu_env.qpos[fi, self.root_qadr : self.root_qadr + 2] = 0.0
                if self.gpu_env._forward_graph is not None:
                    wp.capture_launch(self.gpu_env._forward_graph)
                self.prev_com[fi, :2] -= sh
                self.start_com[fi, :2] -= sh

        c_now = self._com_gpu()
        base_obs = torch.nan_to_num(self.gpu_env.get_obs(apply_noise=(self.sensor_noise > 0.0)), nan=0.0)
        q_root = torch.nan_to_num(self.gpu_env.xquat[:, self.root_bid, :], nan=0.0)
        R_root = quat_to_rotmat_gpu(q_root)
        R_root_T = R_root.transpose(1, 2)
        u_fwd_b = torch.matmul(R_root_T, self.uf_g.unsqueeze(-1)).squeeze(-1)
        v_b = torch.clamp(torch.matmul(R_root_T, self.vcom.unsqueeze(-1)).squeeze(-1) / max(self.v0, 1e-4), -4.0, 4.0)
        if self.mode == "stand":
            d_spot = self.start_com - c_now
            d_spot_b = torch.matmul(R_root_T, d_spot.unsqueeze(-1)).squeeze(-1)[:, :2]
            anchor_xy = torch.tanh(d_spot_b / max(0.25 * self.L, 1e-3))
        else:
            anchor_xy = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        ob = torch.cat([base_obs, u_fwd_b, v_b, anchor_xy, self.prev_act], dim=-1)

        gb = torch.matmul(R_root_T, (-self.n0_g).unsqueeze(-1)).squeeze(-1)
        wb = torch.tanh(0.25 * self.gpu_env.qvel[:, 3:6] / max(self.omega0, 1e-4))
        h_n = (((c_now * self.n0_g).sum(dim=-1, keepdim=True) - self.z_floor) / max(self.L, 1e-4))
        phi10 = torch.cat([gb, v_b, wb, h_n], dim=-1)
        return ob, phi10

    def step_physics_and_reward_gpu(
        self, actions_na: torch.Tensor, m_cold: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Random horizontal push perturbations during `stand` training so standing balance is genuinely robust!
        if self.mode == "stand":
            start_push = (self.timer > 15) & (self.push_rem <= 0) & (torch.rand(self.N, device=self.device) < 0.016)
            if bool(start_push.any()):
                pi = torch.where(start_push)[0]
                ang = 2.0 * math.pi * torch.rand(int(pi.numel()), device=self.device)
                # 3-tick impulse of 0.02..0.06 M v_0 (~0.08..0.22 m/s CoM velocity nudge, realistic human shove!)
                imp = (0.02 + 0.04 * torch.rand(int(pi.numel()), device=self.device)) * self.total_mass * self.v0
                f_mag = imp / max(3.0 * self.dt, 1e-4)
                self.push_f[pi] = f_mag.unsqueeze(-1) * (
                    torch.cos(ang).unsqueeze(-1) * self.uf_g + torch.sin(ang).unsqueeze(-1) * self.ll_g
                )
                self.push_rem[pi] = 3
            active_p = self.push_rem > 0
            self.xfrc_g[:, self.root_bid, :3] = torch.where(
                active_p.unsqueeze(-1), self.push_f, torch.zeros_like(self.push_f)
            )
            self.push_rem = torch.clamp(self.push_rem - 1, min=0)
        else:
            self.xfrc_g.zero_()

        c_before = self._com_gpu()
        slew_sq = (actions_na - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = actions_na.clone()

        _, _, bad = self.gpu_env.step(actions_na, apply_sensor_noise=False)
        self.xfrc_g.zero_()

        c_after = self._com_gpu()
        self.vcom = (c_after - c_before) / self.dt
        self.prev_com = c_after

        h_now = (c_after * self.n0_g).sum(dim=-1) - self.z_floor
        u_min, f_min = self._ref_align_gpu()
        nf_touch = self._non_foot_touch_gpu()
        pain = self._hardware_pain_gpu()

        # Strict common-sense upright & feet-only termination rules
        min_u_thresh = 0.75 if self.mode == "stand" else 0.70
        min_f_thresh = 0.60 if self.mode == "stand" else 0.50
        failed = (
            bad
            | nf_touch
            | (u_min < min_u_thresh)
            | (f_min < min_f_thresh)
            | (h_now < 0.72 * self.h_home)
            | (h_now > 1.32 * self.h_home)
            | (pain > self.max_safe_pain)
        )

        h_err_sq = ((h_now - self.h_home) / max(self.h_home, 1e-3)).pow(2)
        q_err_sq = ((self.gpu_env.qpos[:, self.j_qadrs_g] - self.qj_home_g) / self.j_spans_g).pow(2).mean(dim=-1)
        gate = torch.exp(
            -5.0 * torch.clamp(1.0 - u_min, min=0.0)
            - 3.5 * torch.clamp(1.0 - f_min, min=0.0)
            - 12.0 * h_err_sq
            - self.pain_weight * pain
        )

        mc = max(1, min(int(m_cold), self.envs_per_mode))
        if self.mode == "stand":
            v_sq = (self.vcom.pow(2).sum(dim=-1)) / max(self.v0 * self.v0, 1e-4)
            w_sq = (self.gpu_env.qvel[:, 3:6].pow(2).sum(dim=-1)) / max(self.omega0 * self.omega0, 1e-4)
            d_xy = (c_after - self.start_com) - ((c_after - self.start_com) * self.n0_g).sum(dim=-1, keepdim=True) * self.n0_g
            drift_sq = d_xy.pow(2).sum(dim=-1) / max((0.20 * self.L) ** 2, 1e-4)
            rew = gate * torch.exp(-2.2 * q_err_sq - 12.0 * v_sq - 1.5 * drift_sq - 0.25 * w_sq - 0.25 * slew_sq)
            rew = torch.where(failed, torch.zeros_like(rew), rew)
            metric_k = rew[:mc].mean().view(1)
        else:
            v_fwd = (self.vcom * self.uf_g).sum(dim=-1)
            v_lat = (self.vcom * self.ll_g).sum(dim=-1)
            v_vert = (self.vcom * self.n0_g).sum(dim=-1)
            tau_j = torch.nan_to_num(self.qfrc_act_g[:, self.j_dadrs_g], nan=0.0).abs()
            qd_j = torch.nan_to_num(self.gpu_env.qvel[:, self.j_dadrs_g], nan=0.0).abs()
            p_norm = (tau_j * qd_j).sum(dim=-1) / max(self.F0 * self.v0, 1e-4)

            # Analytical anti-dive baseline b0 = 0.20 > (T_dive * (1 - gamma)) * (v_dive / v0) ~ 0.10
            smooth_gate = torch.exp(
                -1.0 * (v_lat / max(self.v0, 1e-4)).pow(2)
                - 1.0 * (v_vert / max(self.v0, 1e-4)).pow(2)
                - 0.15 * q_err_sq
                - 0.20 * slew_sq
                - 0.04 * p_norm
            )
            rew = (0.20 + torch.clamp(v_fwd / max(self.v0, 1e-4), min=0.0)) * gate * smooth_gate
            rew = torch.where(failed, torch.zeros_like(rew), rew)
            live_v = torch.where(failed, torch.zeros_like(v_fwd), v_fwd)
            metric_k = live_v[:mc].mean().view(1)

        self.timer = self.timer + 1
        tout = (self.timer >= self.episode_steps) & (~failed)
        done = failed | tout
        return rew, done, tout, metric_k

    def format_live_progress(self, cold_metric_k: torch.Tensor) -> str:
        val = float(cold_metric_k[0].item())
        if self.mode == "stand":
            return f"live stand_quality={val:.3f}/1.000"
        return f"live walk_v={val:.3f}m/s"

    def checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "clean_biped_mode": self.mode,
            "q_home": self.q_home,
            "a_home": self.a_home,
            "h_home": self.h_home,
            "reference_bodies": list(self.bio.get("reference_bodies", [self.cpu_ref._root_name])),
            "foot_bodies": list(self.bio.get("foot_bodies", [])),
        }

    def _has_non_foot_floor_contact_cpu(self, env: BlindRobotEnv) -> bool:
        m, d = env.model, env.data
        nf_set = set(self.non_foot_gids)
        for ic in range(d.ncon):
            c = d.contact[ic]
            if float(c.dist) > 1e-4:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.floor_gids_cpu and g2 in nf_set) or (g2 in self.floor_gids_cpu and g1 in nf_set):
                return True
        return False

    def _foot_floor_contacts_cpu(self, env: BlindRobotEnv) -> tuple[bool, bool]:
        """Return `(foot_0_touching, foot_1_touching)` to count genuine alternating left/right footsteps."""
        if len(self.foot_bids) < 2:
            return True, True
        m, d = env.model, env.data
        b0, b1 = self.foot_bids[0], self.foot_bids[1]
        t0, t1 = False, False
        for ic in range(d.ncon):
            c = d.contact[ic]
            if float(c.dist) > 1e-3:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 in self.floor_gids_cpu else (g1 if g2 in self.floor_gids_cpu else -1)
            if other >= 0:
                bid = int(m.geom_bodyid[other])
                if bid == b0:
                    t0 = True
                elif bid == b1:
                    t1 = True
        return t0, t1

    def _render_closeup_row(
        self,
        model: mujoco.MjModel,
        q_seq: np.ndarray,
        com_seq: np.ndarray,
        active_ticks: int,
        title: str,
        subtitle: str,
        n_frames: int = 8,
    ) -> Image.Image:
        w, h = 240, 210
        header_h = 46
        rend = mujoco.Renderer(model, height=h, width=w)
        d = mujoco.MjData(model)
        end_t = max(1, min(int(active_ticks), len(q_seq)))
        idxs = np.linspace(0, end_t - 1, n_frames).round().astype(int)

        row = Image.new("RGB", (w * n_frames, h + header_h), (15, 23, 42))
        dr = ImageDraw.Draw(row)
        ok_col = (110, 245, 150) if "[OK]" in title else (255, 130, 120)
        dr.text((10, 6), title, fill=ok_col)
        dr.text((10, 24), subtitle, fill=(195, 210, 230))

        for fi, ti in enumerate(idxs):
            d.qpos[:] = q_seq[ti].astype(np.float64)
            mujoco.mj_forward(model, d)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, cam)
            cam.lookat[:] = com_seq[ti]
            cam.distance = max(0.42, 1.38 * self.L)
            cam.elevation = -11.0
            # Side-3/4 view (`azimuth = 108 deg` -> `+X` forward goes cleanly left-to-right AND both legs are visible!)
            cam.azimuth = 108.0
            rend.update_scene(d, camera=cam)
            im = Image.fromarray(rend.render())
            imd = ImageDraw.Draw(im)
            dx = float(np.dot(com_seq[ti] - com_seq[0], self.u_front))
            hz = float(np.dot(com_seq[ti], self.n0_up)) - self.z_floor
            imd.rectangle([0, h - 20, w, h], fill=(10, 15, 28))
            imd.text((6, h - 17), f"t={ti*self.dt:4.1f}s | x={dx:+.2f}m | z={hz:.2f}m", fill=(235, 242, 255))
            row.paste(im, (fi * w, header_h))
        rend.close()
        return row

    def evaluate_fp64_cpu(
        self, ac: ModularActorCritic, explorer: ExplorationController
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Image.Image, dict[str, Any]]:
        env = BlindRobotEnv(
            robot=self.robot,
            max_steps=0,
            frame_skip=10,
            action_smoothing=0.55,
            sensor_noise=self.sensor_noise,
            randomize_reset=False,
        )
        env.reset(seed=0)
        m = env.model
        T_v = self.verify_ticks
        rng_mn = np.random.default_rng(2026)

        ac_cpu = ModularActorCritic(
            1,
            ac.obs_dim,
            ac.act_dim,
            hidden=ac.hidden,
            hidden_code_dim=ac.hidden_code_dim,
            has_craziness_channel=ac.has_craziness_channel,
        )
        ac_cpu.load_state_dict({k: v.detach().cpu() for k, v in ac.state_dict().items()})
        ac_cpu.eval()
        ex_z = explorer.test_time_extra_obs_cpu()

        # Scenarios (`xfrc_applied === 0.0` strictly on every tick!)
        if self.mode == "stand":
            q_fwd = self.q_home.astype(np.float64).copy()
            qp_f = _quat_rotate_axis_angle_wxyz(self.l_left, 0.055)  # ~3.2 deg pitch forward
            mujoco.mju_mulQuat(q_fwd[3:7], qp_f, self.q_home[3:7].astype(np.float64))
            v_fwd_p = np.zeros(m.nv, dtype=np.float64)
            v_fwd_p[:3] = 0.04 * self.v0 * self.u_front

            q_lat = self.q_home.astype(np.float64).copy()
            qp_l = _quat_rotate_axis_angle_wxyz(self.u_front, 0.06)  # ~3.5 deg lateral roll
            mujoco.mju_mulQuat(q_lat[3:7], qp_l, self.q_home[3:7].astype(np.float64))
            v_lat_p = np.zeros(m.nv, dtype=np.float64)
            v_lat_p[:3] = 0.05 * self.v0 * self.l_left - 0.04 * self.v0 * self.u_front

            scenarios = [
                ("01_quiet_upright_stand_30s", self.q_home.astype(np.float64), np.zeros(m.nv, dtype=np.float64)),
                ("02_forward_tilt_recovery_stand", q_fwd, v_fwd_p),
                ("03_lateral_roll_recovery_stand", q_lat, v_lat_p),
            ]
        else:
            scenarios = [
                ("01_bipedal_forward_walk_30s", self.q_home.astype(np.float64), np.zeros(m.nv, dtype=np.float64)),
            ]

        summaries, entries, rows = [], [], []
        for si, (sname, q0, v0_s) in enumerate(scenarios):
            env.data.xfrc_applied[:] = 0.0
            env.data.qpos[:] = q0
            env.data.qvel[:] = v0_s
            env._smoothed_action[:] = self.a_home.astype(np.float64)
            ctrl_v = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
            for ia, an in enumerate(env._act_names):
                env.data.actuator(an).ctrl = ctrl_v[ia]
            mujoco.mj_forward(m, env.data)
            # Ensure soles never start below z_floor after tilt perturbation
            min_zb = min(
                geom_vertical_center_cpu(m, env.data, g, self.n0_up) - geom_vertical_half_cpu(m, env.data, g, self.n0_up)
                for g in self.phys_gids
            )
            if min_zb < self.z_floor:
                env.data.qpos[2] += (self.z_floor - min_zb + 0.0002)
                mujoco.mj_forward(m, env.data)

            prev_a = self.a_home.copy()
            c_start_cpu = np.sum(env.data.xipos[self.robot_bids] * self.b_masses_norm[:, None], axis=0).copy()
            c_prev_cpu = c_start_cpu.copy()
            q_seq = np.zeros((T_v, m.nq), dtype=np.float32)
            c_seq = np.zeros((T_v, 3), dtype=np.float32)
            fell = False
            fail_reason = "none"
            act_t = T_v
            min_u_all = 1.0
            min_f_all = 1.0
            max_pain_all = 0.0
            pain_sum = 0.0
            swings_0, swings_1 = 0, 0
            air_streak_0, air_streak_1 = 0, 0

            for t in range(T_v):
                cn = np.sum(env.data.xipos[self.robot_bids] * self.b_masses_norm[:, None], axis=0)
                vc = (cn - c_prev_cpu) / self.dt if t > 0 else np.zeros(3, dtype=np.float64)
                c_prev_cpu = cn.copy()
                q_seq[t] = env.data.qpos.astype(np.float32)
                c_seq[t] = cn.astype(np.float32)

                R_root = env.data.xmat[self.root_bid].reshape(3, 3)
                u_fwd_b = (R_root.T @ self.u_front).astype(np.float32)
                v_b_cpu = np.clip((R_root.T @ vc) / max(self.v0, 1e-4), -4.0, 4.0).astype(np.float32)
                if self.mode == "stand":
                    d_sp_b = (R_root.T @ (c_start_cpu - cn))[:2]
                    anc_cpu = np.tanh(d_sp_b / max(0.25 * self.L, 1e-3)).astype(np.float32)
                else:
                    anc_cpu = np.zeros(2, dtype=np.float32)
                base_ob = env._get_obs().astype(np.float32)
                ob_c = np.concatenate([base_ob, u_fwd_b, v_b_cpu, anc_cpu, prev_a], axis=0)
                full_ob = np.concatenate([ob_c, ex_z], axis=0) if len(ex_z) > 0 else ob_c
                with torch.no_grad():
                    act = ac_cpu.act_single_cpu(0, torch.from_numpy(full_ob)).numpy()
                if self.motor_noise > 0.0:
                    act = np.clip(act + self.motor_noise * rng_mn.normal(size=act.shape), -1.0, 1.0).astype(np.float32)
                prev_a = act.copy()
                env.step(act)

                pt = self._hardware_pain_cpu(env)
                pain_sum += pt
                max_pain_all = max(max_pain_all, pt)

                u_cur = min(
                    float((env.data.xmat[b].reshape(3, 3) @ self.ref_local_up[ib]) @ self.n0_up)
                    for ib, b in enumerate(self.ref_bids)
                )
                f_cur = min(
                    float((env.data.xmat[b].reshape(3, 3) @ self.ref_local_fwd[ib]) @ self.u_front)
                    for ib, b in enumerate(self.ref_bids)
                )
                min_u_all = min(min_u_all, u_cur)
                min_f_all = min(min_f_all, f_cur)
                h_cur = float(cn @ self.n0_up) - self.z_floor
                nf_hit = self._has_non_foot_floor_contact_cpu(env)

                t0_f, t1_f = self._foot_floor_contacts_cpu(env)
                if not t0_f:
                    air_streak_0 += 1
                    if air_streak_0 == 2:
                        swings_0 += 1
                else:
                    air_streak_0 = 0
                if not t1_f:
                    air_streak_1 += 1
                    if air_streak_1 == 2:
                        swings_1 += 1
                else:
                    air_streak_1 = 0

                if not fell:
                    min_u_th = 0.75 if self.mode == "stand" else 0.70
                    min_f_th = 0.60 if self.mode == "stand" else 0.50
                    if nf_hit:
                        fell, fail_reason, act_t = True, "non_foot_contact", t + 1
                    elif u_cur < min_u_th:
                        fell, fail_reason, act_t = True, f"tilt(u={u_cur:.2f})", t + 1
                    elif f_cur < min_f_th:
                        fell, fail_reason, act_t = True, f"yaw(f={f_cur:.2f})", t + 1
                    elif h_cur < 0.72 * self.h_home or h_cur > 1.32 * self.h_home:
                        fell, fail_reason, act_t = True, f"height(h={h_cur:.2f})", t + 1
                    elif pt > self.max_safe_pain:
                        fell, fail_reason, act_t = True, f"pain({pt:.2f})", t + 1
                    if fell:
                        break

            dur_s = T_v * self.dt
            surv_s = act_t * self.dt
            dx_tot = float((c_seq[act_t - 1] - c_seq[0]) @ self.u_front)
            dy_tot = float((c_seq[act_t - 1] - c_seq[0]) @ self.l_left)
            T_ss = min(100, act_t // 3)
            v_ss = float((c_seq[act_t - 1] - c_seq[T_ss]) @ self.u_front) / max((act_t - T_ss) * self.dt, 1e-4)
            mean_h = float(np.mean(c_seq[:act_t] @ self.n0_up - self.z_floor))
            mean_pain = pain_sum / max(act_t, 1)

            if self.mode == "stand":
                drift_mag = math.hypot(dx_tot, dy_tot)
                in_place = drift_mag <= 0.45 * self.L
                ok_s = (not fell) and (min_u_all >= 0.88) and in_place
                if (not fell) and (not in_place):
                    fail_reason = f"drifted({drift_mag:.2f}m)"
                prim_val = surv_s if ok_s else 0.0
                prim_unit = "s"
                ttl = (
                    f"[{si+1}/{len(scenarios)} {sname}] {'[OK]' if ok_s else f'[FELL:{fail_reason}]'} "
                    f"stood={surv_s:.1f}/{dur_s:.1f}s | minUpCos={min_u_all:.3f} | drift=({dx_tot:+.2f},{dy_tot:+.2f})m"
                )
            else:
                ok_s = (not fell) and (v_ss > 0.04 * self.v0) and (min(swings_0, swings_1) >= 4)
                prim_val = v_ss if ok_s else 0.0
                prim_unit = "m/s"
                ttl = (
                    f"[{sname}] {'[OK]' if ok_s else f'[FAIL:{fail_reason}]'} "
                    f"v={v_ss:.2f}m/s ({dx_tot:+.2f}m/{surv_s:.1f}s) | steps(L/R)={swings_0}/{swings_1}"
                )
            sub = (
                f"meanH={mean_h:.3f}m (nom={self.h_home:.3f}m) | minUp={min_u_all:.2f} minFwd={min_f_all:.2f} | "
                f"meanPain={mean_pain:.2f} (max={max_pain_all:.2f}) | feet-only (mn={self.motor_noise},sn={self.sensor_noise})"
            )

            summaries.append({
                "scenario_id": si,
                "name": sname,
                "passed": bool(ok_s),
                "fail_reason": fail_reason,
                "primary_value": round(prim_val, 4),
                "primary_unit": prim_unit,
                "survived_s": round(surv_s, 2),
                "steady_v_mps": round(v_ss, 4),
                "travel_x_m": round(dx_tot, 3),
                "drift_y_m": round(dy_tot, 3),
                "left_foot_swings": int(swings_0),
                "right_foot_swings": int(swings_1),
                "min_up_cos": round(min_u_all, 4),
                "min_fwd_cos": round(min_f_all, 4),
                "mean_h_m": round(mean_h, 4),
                "nominal_h_m": round(self.h_home, 4),
                "mean_pain": round(mean_pain, 4),
                "max_pain": round(max_pain_all, 4),
            })
            entries.append({
                "id": si,
                "qpos": q_seq[:act_t] if fell else q_seq,
                "pt": c_seq[:act_t] if fell else c_seq,
                "tgt": c_seq[:act_t] if fell else c_seq,
                "category": sname,
                "title": ttl,
                "subtitle": sub,
                "steps": act_t if fell else T_v,
            })
            rows.append(self._render_closeup_row(m, q_seq, c_seq, act_t, ttl, sub))

        env.close()
        film = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (15, 23, 42))
        yy = 0
        for r in rows:
            film.paste(r, (0, yy))
            yy += r.height

        extra_rep = {
            "mode": self.mode,
            "all_passed": all(s["passed"] for s in summaries),
            "nominal_h_m": round(self.h_home, 4),
        }
        return summaries, entries, film, extra_rep

    def close(self) -> None:
        self.cpu_ref.close()
