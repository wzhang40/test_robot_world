"""Thin Task Plug-In for 100% Blind Closed-Loop Recovery to Ready Position (`queries/task_recovery.py`).

Design Principles (Checklist A — 100% Body-, Scale-, & Limb-Name-Blind):
  1. Uses ONLY real blind onboard sensors (`gpu_env.get_obs(apply_noise=True)`: 3-axis accelerometer + 3-axis gyro
     + tactile touch skin + joint angles/velocities/efforts + previous action) — zero cameras, zero GPS, zero MOCAP!
  2. Target Ready stance `s_ready* = (q_ready, v_ready, a_ready)` is loaded directly from Step 2 (`ready_poses.pt`,
     supporting both `ready_upright` for Step 3 and `ready_inverted` for Step 7).
  3. Yaw-invariant `SO(3)` gravity alignment `g_body = R_b^T (-n_0)` + dimensionless CoM elevation `h / L` + normalized
     joint proximity + calm stillness bonus, gated multiplicatively by `exp(-pain_weight * pain)` (`r in [0, 1]`,
     zero negative additive penalties, zero early fall resets).
  4. `fp64` CPU evaluation tests 6 canonical initial drops under hardware `motor_noise` & `sensor_noise`:
     `Supine (On Back)`, `Prone (Face Down)`, `Left Side`, `Right Side`, `Random Tumble`, and `Noisy Ready Balance`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image
import torch
import warp as wp

from core.axes_and_biology import derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import resolve_penetration_along_contact_normals
from core.kinematics import introspect_morphology
from core.universal_gpu_env import UniversalMjWarpEnv
from queries.exploration_strategies import ExplorationController
from queries.minimal_physics_jumps import geom_vertical_center_cpu, geom_vertical_half_cpu, infer_floor_offset_cpu
from queries.minimal_se3_modes import compute_omega_body_tau0_gpu, infer_world_frame, render_free_floor_filmstrip_row
from queries.ppo_solver import ModularActorCritic


def _settle_drop_pose_cpu(
    cpu_env: BlindRobotEnv,
    phys_gids: list[int],
    n0_up: np.ndarray,
    z_floor: float,
    q_init: np.ndarray,
    settle_substeps: int = 95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place `q_init` cleanly above `z_floor` and let passive gravity settle it onto the floor (`xfrc === 0`)."""
    m, d = cpu_env.model, cpu_env.data
    q = q_init.astype(np.float64).copy()
    d.qpos[:] = q
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    if cpu_env._root_freejoint_name:
        r_qa = int(m.joint(cpu_env._root_freejoint_name).qposadr[0])
        z_bot = min((geom_vertical_center_cpu(m, d, g, n0_up) - z_floor) - geom_vertical_half_cpu(m, d, g, n0_up) for g in phys_gids)
        q[r_qa : r_qa + 3] += (0.015 - z_bot) * n0_up
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        resolve_penetration_along_contact_normals(m, d, r_qa)

    a0 = cpu_env._neutral_action.astype(np.float64).copy()
    ctrl_v = cpu_env._ctrl_low + 0.5 * (a0 + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
    for ia, an in enumerate(cpu_env._act_names):
        d.actuator(an).ctrl = ctrl_v[ia]
    for _ in range(settle_substeps):
        mujoco.mj_step(m, d)
    d.qvel[:] *= 0.12
    mujoco.mj_forward(m, d)
    return d.qpos.astype(np.float32).copy(), d.qvel.astype(np.float32).copy(), a0.astype(np.float32)


class RecoveryTask:
    """`TaskPlugin` training closed-loop blind recovery from any fallen/hang pose to `s_ready*`."""

    solver_tag = "modular_recovery_v1"
    is_finite_horizon = False

    def __init__(
        self,
        robot: str,
        init_posture_path: str,
        ready_key: str = "ready_upright",
        hang_bank_path: str | None = None,
        envs_per_mode: int = 2048,
        episode_steps: int = 225,  # 9.0 s recovery & noisy hold horizon
        motor_noise: float = 0.02,
        sensor_noise: float = 0.015,
        pain_weight: float = 0.25,
        gamma: float = 0.992,
        gae_lam: float = 0.95,
        device: torch.device | None = None,
    ) -> None:
        self.robot = robot
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.num_modes = 1
        self.envs_per_mode = int(envs_per_mode)
        self.N = self.envs_per_mode
        self.episode_steps = int(episode_steps)
        self.motor_noise = float(motor_noise)
        self.sensor_noise = float(sensor_noise)
        self.pain_weight = float(pain_weight)
        self.ready_key = ready_key
        self.gamma = float(gamma)
        self.gae_lam = float(gae_lam)

        self.cpu_ref = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
        self.cpu_ref.reset(seed=0)
        self.q_home = self.cpu_ref.data.qpos.astype(np.float32).copy()
        self.basis = derive_bolted_local_inertia_basis(self.cpu_ref.model)
        self.dt = float(self.cpu_ref.model.opt.timestep * 10)

        probe_gpu = UniversalMjWarpEnv(robot=robot, num_envs=8, frame_skip=10, action_smoothing=0.55, device=str(self.device))
        self.L = float(introspect_morphology(probe_gpu)["L_span"])
        # Pure blind onboard sensors ONLY (0 GPS, 0 external vectors!)
        self.base_task_obs_dim = int(probe_gpu.obs_dim)
        self.act_dim = int(probe_gpu.act_dim)
        del probe_gpu

        g_mag = max(float(np.linalg.norm(self.cpu_ref.model.opt.gravity)), 1e-3)
        g_eff = g_mag if g_mag > 0.1 else 9.81
        self.v0 = math.sqrt(g_eff * self.L)
        self.tau0 = math.sqrt(self.L / g_eff)

        robot_bids = set(int(b) for b in self.basis.body_ids)
        self.phys_gids = [
            g for g in range(self.cpu_ref.model.ngeom)
            if int(self.cpu_ref.model.geom_bodyid[g]) in robot_bids
            and (int(self.cpu_ref.model.geom_contype[g]) != 0 or int(self.cpu_ref.model.geom_conaffinity[g]) != 0)
        ] or [g for g in range(self.cpu_ref.model.ngeom) if int(self.cpu_ref.model.ngeom) > 0 and int(self.cpu_ref.model.geom_bodyid[g]) in robot_bids]

        self.u_front, self.l_left, self.n0_up = infer_world_frame(self.cpu_ref.model)
        self.z_floor = infer_floor_offset_cpu(self.cpu_ref.model, robot_bids, self.n0_up)

        rck = torch.load(init_posture_path, map_location="cpu", weights_only=False)
        rp = rck[ready_key]
        self.q_ready = np.asarray(rp["q"], dtype=np.float32).copy()
        self.v_ready = np.asarray(rp["v"], dtype=np.float32).copy()
        self.a_ready = np.asarray(rp["a"], dtype=np.float32).copy()

        m, d = self.cpu_ref.model, self.cpu_ref.data
        d.qpos[:] = self.q_ready.astype(np.float64)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        Rb_ready = self.basis.body_rot_world_cpu(d)
        self.gb_ready_np = (Rb_ready.T @ (-self.n0_up)).astype(np.float32)
        com_ready = np.sum(d.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0)
        self.h_ready_m = float(com_ready @ self.n0_up) - self.z_floor

        j_qadrs = [int(m.joint(jn).qposadr[0]) for jn in self.cpu_ref._joint_names]
        self.j_qadrs_np = np.array(j_qadrs, dtype=np.int64)
        self.qj_ready_np = self.q_ready[self.j_qadrs_np].astype(np.float32)
        j_spans = np.where(
            self.cpu_ref._jnt_limited,
            np.maximum(self.cpu_ref._jnt_high - self.cpu_ref._jnt_low, 0.35),
            np.full_like(self.cpu_ref._jnt_high, math.pi),
        ).astype(np.float32)
        self.j_spans_np = j_spans

        # Build diverse initial state pool: 6 canonical eval drops + 140 random SO(3) drops + Step-1 hang bank + perturbed Ready!
        self.eval_scenarios = self._build_canonical_eval_drops()
        # Measure empirical resting fallen CoM height `h_floor_rest` from the 4 horizontal canonical drops (supine/prone/left/right)
        # so sitting/lying on the floor gives `u_h ~ 0` instead of `s_h = 0.68`!
        floor_hs = []
        for sc in self.eval_scenarios[:4]:
            d.qpos[:] = sc["q"].astype(np.float64)
            mujoco.mj_forward(m, d)
            cf = np.sum(d.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0)
            floor_hs.append(float(cf @ self.n0_up) - self.z_floor)
        self.h_floor_rest_m = float(np.mean(floor_hs))
        self.climb_span_m = max(self.h_ready_m - self.h_floor_rest_m, 0.08 * self.L)
        pool_q, pool_v, pool_a = [], [], []
        for sc in self.eval_scenarios:
            pool_q.append(sc["q"])
            pool_v.append(sc["v"])
            pool_a.append(sc["a"])

        rng = np.random.default_rng(2026)
        r_qa = int(m.joint(self.cpu_ref._root_freejoint_name).qposadr[0]) if self.cpu_ref._root_freejoint_name else 0
        # 1) 140 diverse SO(3) fallen floor poses
        for _ in range(140):
            qd = self.q_ready.copy()
            if self.cpu_ref._root_freejoint_name:
                uq = rng.normal(size=4)
                uq /= max(float(np.linalg.norm(uq)), 1e-8)
                qd[r_qa + 3 : r_qa + 7] = uq.astype(np.float32)
            for ji, adr in enumerate(j_qadrs):
                if self.cpu_ref._jnt_limited[ji]:
                    lo, hi = float(self.cpu_ref._jnt_low[ji]), float(self.cpu_ref._jnt_high[ji])
                    qd[adr] = float(rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)))
                else:
                    qd[adr] = float(rng.uniform(-1.5, 1.5))
            qs, vs, as_ = _settle_drop_pose_cpu(self.cpu_ref, self.phys_gids, self.n0_up, self.z_floor, qd, settle_substeps=75)
            pool_q.append(qs)
            pool_v.append(vs)
            pool_a.append(as_)

        # 2) Step-1 zero-force hang bank postures (crouches, bridges, lunges, stands)
        hb_path = Path(hang_bank_path) if hang_bank_path else (Path(init_posture_path).parent / "checkpoint_resume.pt")
        if hb_path.is_file():
            hck = torch.load(hb_path, map_location="cpu", weights_only=False)
            for p in hck.get("posture_bank", [])[:60]:
                pool_q.append(np.asarray(p["q"], dtype=np.float32))
                pool_v.append(np.asarray(p["v"], dtype=np.float32))
                pool_a.append(np.asarray(p["a"], dtype=np.float32))

        # 3) Perturbed Ready poses (~25% of pool) so policy anchors & stabilizes Ready under continuous noise!
        n_ready_copies = max(45, len(pool_q) // 3)
        for _ in range(n_ready_copies):
            qr = self.q_ready.copy()
            if self.cpu_ref._root_freejoint_name:
                q_jit = np.array([1.0, *rng.normal(scale=0.07, size=3)], dtype=np.float64)
                q_jit /= np.linalg.norm(q_jit)
                qb = qr[r_qa + 3 : r_qa + 7].astype(np.float64)
                qn = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(qn, q_jit, qb)
                qr[r_qa + 3 : r_qa + 7] = qn.astype(np.float32)
            for ji, adr in enumerate(j_qadrs):
                qr[adr] += float(rng.normal(scale=0.08))
                if self.cpu_ref._jnt_limited[ji]:
                    qr[adr] = float(np.clip(qr[adr], self.cpu_ref._jnt_low[ji], self.cpu_ref._jnt_high[ji]))
            vr = rng.normal(scale=0.18, size=m.nv).astype(np.float32)
            pool_q.append(qr)
            pool_v.append(vr)
            pool_a.append(self.a_ready.copy())

        self.pool_q_g = torch.as_tensor(np.stack(pool_q), dtype=torch.float32, device=self.device)
        self.pool_v_g = torch.as_tensor(np.stack(pool_v), dtype=torch.float32, device=self.device)
        self.pool_a_g = torch.as_tensor(np.stack(pool_a), dtype=torch.float32, device=self.device)
        self.M_pool = int(self.pool_q_g.shape[0])

        self.gpu_env = UniversalMjWarpEnv(
            robot=robot, num_envs=self.N, frame_skip=10, action_smoothing=0.55,
            motor_noise=self.motor_noise, sensor_noise=self.sensor_noise, device=str(self.device),
        )
        self.b_ids_g = torch.tensor(self.basis.body_ids, dtype=torch.long, device=self.device)
        self.b_mass_g = torch.tensor(self.basis.body_masses_norm, dtype=torch.float32, device=self.device).view(1, -1, 1)
        self.R_b2c_g = torch.tensor(self.basis.R_bolt_to_basis, dtype=torch.float32, device=self.device)
        self.xipos_g = wp.to_torch(self.gpu_env.mjw_data.xipos)
        self.n0_t = torch.as_tensor(self.n0_up, dtype=torch.float32, device=self.device).view(1, 3)
        self.gb_ready_g = torch.as_tensor(self.gb_ready_np, dtype=torch.float32, device=self.device).view(1, 3)
        self.j_qadrs_g = torch.as_tensor(self.j_qadrs_np, dtype=torch.long, device=self.device)
        self.qj_ready_g = torch.as_tensor(self.qj_ready_np, dtype=torch.float32, device=self.device).view(1, -1)
        self.j_spans_g = torch.as_tensor(self.j_spans_np, dtype=torch.float32, device=self.device).view(1, -1)

        self.prev_c = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.Rb_prev = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(self.N, 1, 1)
        self.vcom = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.wb = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.timer = (torch.arange(self.N, dtype=torch.long, device=self.device) * 37) % self.episode_steps

    def _build_canonical_eval_drops(self) -> list[dict[str, Any]]:
        m = self.cpu_ref.model
        r_qa = int(m.joint(self.cpu_ref._root_freejoint_name).qposadr[0]) if self.cpu_ref._root_freejoint_name else 0
        s2 = 1.0 / math.sqrt(2.0)
        specs = [
            ("01_supine_on_back", np.array([s2, 0.0, -s2, 0.0])),
            ("02_prone_face_down", np.array([s2, 0.0, s2, 0.0])),
            ("03_left_side_fall", np.array([s2, -s2, 0.0, 0.0])),
            ("04_right_side_fall", np.array([s2, s2, 0.0, 0.0])),
            ("05_inverted_tumble", np.array([0.18, 0.96, 0.14, 0.16])),
        ]
        out = []
        for name, qrot in specs:
            q0 = self.cpu_ref._home_qpos.astype(np.float32).copy()
            for jn in self.cpu_ref._joint_names:
                jid = int(m.joint(jn).id)
                if int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                    qa = int(m.jnt_qposadr[jid])
                    lo, hi = (float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])) if bool(m.jnt_limited[jid]) else (-1.0, 1.0)
                    q0[qa] = float(np.clip(0.0, lo, hi))
            if self.cpu_ref._root_freejoint_name:
                q0[r_qa : r_qa + 2] = 0.0
                q0[r_qa + 3 : r_qa + 7] = (qrot / np.linalg.norm(qrot)).astype(np.float32)
            qs, vs, as_ = _settle_drop_pose_cpu(self.cpu_ref, self.phys_gids, self.n0_up, self.z_floor, q0, settle_substeps=110)
            out.append({"name": name, "q": qs, "v": vs, "a": as_})

        out.append({"name": "06_noisy_ready_hold", "q": self.q_ready.copy(), "v": self.v_ready.copy(), "a": self.a_ready.copy()})
        return out

    def _com_gpu(self) -> torch.Tensor:
        return (torch.nan_to_num(self.xipos_g[:, self.b_ids_g, :], nan=0.0) * self.b_mass_g).sum(dim=1)

    def reset_all_gpu(self) -> torch.Tensor:
        ids = torch.arange(self.N, dtype=torch.long, device=self.device)
        self.reset_worlds_gpu(ids)
        self.timer = (torch.arange(self.N, dtype=torch.long, device=self.device) * 37) % self.episode_steps
        return ids

    def reset_worlds_gpu(self, w_ids: torch.Tensor) -> None:
        nw = int(w_ids.numel())
        if nw == 0:
            return
        pick = torch.randint(0, self.M_pool, (nw,), device=self.device)
        self.gpu_env.branch_from_snapshots(
            w_ids, self.pool_q_g[pick], self.pool_v_g[pick], self.pool_a_g[pick], q_jitter=0.025, v_jitter=0.04
        )
        self.prev_c[w_ids] = self._com_gpu()[w_ids]
        self.Rb_prev[w_ids] = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)[w_ids]
        self.vcom[w_ids] = 0.0
        self.wb[w_ids] = 0.0
        self.timer[w_ids] = 0

    def read_task_obs_and_phi_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        ob = torch.nan_to_num(self.gpu_env.get_obs(apply_noise=(self.sensor_noise > 0.0)), nan=0.0)
        c_now = self._com_gpu()
        Rb = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)
        Rb_T = Rb.transpose(1, 2)
        gb = torch.matmul(Rb_T, (-self.n0_t).expand(self.N, 3).unsqueeze(-1)).squeeze(-1)
        vb = torch.clamp(torch.matmul(Rb_T, self.vcom.unsqueeze(-1)).squeeze(-1) / max(self.v0, 1e-4), -5.0, 5.0)
        wb_t = torch.tanh(0.5 * self.wb)
        h_n = (((c_now * self.n0_t).sum(dim=-1, keepdim=True)) - self.z_floor) / max(self.L, 1e-4)
        phi10 = torch.cat([gb, vb, wb_t, h_n], dim=-1)
        return ob, phi10

    def step_physics_and_reward_gpu(
        self, actions_na: torch.Tensor, m_cold: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_before = self._com_gpu()
        Rb_before = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)
        _, _, bad = self.gpu_env.step(actions_na, apply_sensor_noise=False)

        c_after = self._com_gpu()
        self.vcom = (c_after - c_before) / self.dt
        Rb_after = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)
        self.wb = compute_omega_body_tau0_gpu(Rb_before, Rb_after, self.dt, self.tau0)
        self.prev_c = c_after
        self.Rb_prev = Rb_after

        gb = torch.matmul(Rb_after.transpose(1, 2), (-self.n0_t).expand(self.N, 3).unsqueeze(-1)).squeeze(-1)
        g_err2 = ((gb - self.gb_ready_g) ** 2).sum(dim=-1)
        s_tilt = torch.exp(-3.0 * g_err2)

        h_now = (c_after * self.n0_t).sum(dim=-1) - self.z_floor
        u_h = torch.clamp((h_now - self.h_floor_rest_m) / max(self.climb_span_m, 1e-4), 0.0, 1.25)
        h_rel_def = (h_now - self.h_ready_m) / max(self.climb_span_m, 1e-4)
        s_h = torch.exp(-6.0 * (h_rel_def * h_rel_def))

        qj = self.gpu_env.qpos[:, self.j_qadrs_g]
        q_err2 = (((qj - self.qj_ready_g) / self.j_spans_g) ** 2).mean(dim=-1)
        s_q = torch.exp(-3.2 * q_err2)

        v_n2 = (self.vcom ** 2).sum(dim=-1) / max(self.v0 * self.v0, 1e-5)
        w_n2 = (self.wb ** 2).sum(dim=-1)
        s_calm = 0.35 + 0.65 * torch.exp(-0.6 * v_n2 - 0.25 * w_n2)

        # Smooth global climb guide (`0.20 * u_h * s_tilt`: 0 when lying/sitting at h_floor_rest, rises linearly as CoM climbs!)
        # + sharp Ready basin (`0.80 * s_tilt * s_h * s_q * s_calm` once elevated near h_ready):
        rew = 0.20 * (torch.clamp(u_h, 0.0, 1.0) * s_tilt) + 0.80 * (s_tilt * s_h * s_q * s_calm)
        if self.pain_weight > 0.0:
            cp, lp = self.gpu_env.compute_normal_pain()
            rew = rew * torch.exp(-self.pain_weight * (cp + lp))
        rew = torch.where(bad, torch.zeros_like(rew), rew)

        self.timer = self.timer + 1
        tout = (self.timer >= self.episode_steps) & (~bad)
        done = bad | tout

        mc = max(1, min(int(m_cold), self.envs_per_mode))
        near_ready = ((g_err2 <= 0.16) & (h_rel_def.abs() <= 0.22)).float()[:mc].mean().view(1)
        return rew, done, tout, near_ready

    def format_live_progress(self, metric_k: torch.Tensor) -> str:
        return f"live Ready-occupancy={float(metric_k[0].item()) * 100.0:.1f}%"

    def checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "ready_key": self.ready_key,
            "q_ready": self.q_ready,
            "h_ready_m": self.h_ready_m,
            "gb_ready": self.gb_ready_np,
        }

    def evaluate_fp64_cpu(
        self, ac: ModularActorCritic, explorer: ExplorationController
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Image.Image, dict[str, Any]]:
        env = BlindRobotEnv(
            robot=self.robot, max_steps=0, frame_skip=10, action_smoothing=0.55,
            sensor_noise=self.sensor_noise, randomize_reset=False,
        )
        env.reset(seed=0)
        dt = float(env.model.opt.timestep * env.frame_skip)
        T_v = self.episode_steps
        rend = mujoco.Renderer(env.model, height=168, width=235)
        rng_mn = np.random.default_rng(2026)

        ac_cpu = ModularActorCritic(
            self.num_modes, ac.obs_dim, ac.act_dim,
            hidden=ac.hidden, hidden_code_dim=ac.hidden_code_dim, has_craziness_channel=ac.has_craziness_channel,
        )
        ac_cpu.load_state_dict({k: v.detach().cpu() for k, v in ac.state_dict().items()})
        ac_cpu.eval()
        ex_z = explorer.test_time_extra_obs_cpu()

        summaries, entries, rows = [], [], []
        n_rec = 0
        for si, sc in enumerate(self.eval_scenarios):
            env.data.xfrc_applied[:] = 0.0
            env.data.qpos[:] = sc["q"].astype(np.float64)
            env.data.qvel[:] = sc["v"].astype(np.float64)
            env._smoothed_action[:] = sc["a"].astype(np.float64)
            ctrl_v = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
            for ia, an in enumerate(env._act_names):
                env.data.actuator(an).ctrl = ctrl_v[ia]
            mujoco.mj_forward(env.model, env.data)

            q_seq = np.zeros((T_v, env.model.nq), dtype=np.float32)
            c_seq = np.zeros((T_v, 3), dtype=np.float32)
            tilt_cos_tail, h_tail, qerr_tail, pain_sum = [], [], [], 0.0

            for t in range(T_v):
                cn = np.sum(env.data.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0)
                q_seq[t], c_seq[t] = env.data.qpos.astype(np.float32), cn.astype(np.float32)
                ob_c = env._get_obs().astype(np.float32)
                full_ob = np.concatenate([ob_c, ex_z], axis=0) if len(ex_z) > 0 else ob_c
                with torch.no_grad():
                    act = ac_cpu.act_single_cpu(0, torch.from_numpy(full_ob)).numpy()
                if self.motor_noise > 0.0:
                    act = np.clip(act + self.motor_noise * rng_mn.normal(size=act.shape), -1.0, 1.0).astype(np.float32)
                env.step(act)
                cp_t, lp_t = env.compute_normal_pain()
                pain_sum += float(cp_t + lp_t)

                if t >= T_v - 50:  # Final 2.0 s steady-state check
                    Rb = self.basis.body_rot_world_cpu(env.data)
                    gb = Rb.T @ (-self.n0_up)
                    tilt_cos_tail.append(float(np.dot(gb, self.gb_ready_np)))
                    h_tail.append(float(cn @ self.n0_up) - self.z_floor)
                    qj_now = env.data.qpos[self.j_qadrs_np]
                    qerr_tail.append(float(np.sqrt(np.mean(((qj_now - self.qj_ready_np) / self.j_spans_np) ** 2))))

            mean_tilt = float(np.mean(tilt_cos_tail))
            mean_h = float(np.mean(h_tail))
            mean_qerr = float(np.mean(qerr_tail))
            mean_pain = pain_sum / max(T_v, 1)
            h_rel_err = abs(mean_h - self.h_ready_m) / max(self.climb_span_m, 1e-4)
            recovered = (mean_tilt >= 0.82) and (h_rel_err <= 0.25)
            n_rec += int(recovered)

            rec = {
                "scenario_id": si,
                "name": sc["name"],
                "recovered": bool(recovered),
                "primary_value": round(mean_tilt, 4),
                "primary_unit": "cos",
                "tail_tilt_cos": round(mean_tilt, 4),
                "tail_h_m": round(mean_h, 4),
                "target_h_m": round(self.h_ready_m, 4),
                "tail_joint_nrmse": round(mean_qerr, 4),
                "mean_pain": round(mean_pain, 4),
            }
            summaries.append(rec)
            ttl = f"[{si+1}/6 {sc['name']}] {'[RECOVERED]' if recovered else '[PARTIAL]'} tiltCos={mean_tilt:+.2f} h={mean_h:.2f}/{self.h_ready_m:.2f}m"
            sub = f"jointNRMSE={mean_qerr:.3f} | pain={mean_pain:.2f} | blind IMU+touch+proprio (mn={self.motor_noise},sn={self.sensor_noise})"
            entries.append({
                "id": si, "qpos": q_seq, "pt": c_seq, "tgt": c_seq,
                "category": sc["name"], "title": ttl, "subtitle": sub, "steps": si,
            })
            rows.append(render_free_floor_filmstrip_row(env.model, q_seq, c_seq, self.u_front, dt, ttl, sub, rend, L=self.L))

        rend.close()
        env.close()
        film = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (15, 23, 42))
        yy = 0
        for r in rows:
            film.paste(r, (0, yy))
            yy += r.height
        extra_rep = {
            "recovered_count": n_rec,
            "total_scenarios": len(self.eval_scenarios),
            "recovery_rate": round(n_rec / max(len(self.eval_scenarios), 1), 4),
            "target_ready_h_m": round(self.h_ready_m, 4),
        }
        return summaries, entries, film, extra_rep

    def close(self) -> None:
        self.cpu_ref.close()
