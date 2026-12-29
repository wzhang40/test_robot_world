"""Thin Task Plug-In for Both Zero-Prior Unconstrained `max v` & Queried `SE(3)` Locomotion (`queries/task_locomotion.py`).

Supports two modes through the exact same `TaskPlugin` interface:
  1. `--unconstrained` (`Zero-Prior Fastest Locomotion`, `niche_gate === 1.0`, `out_niche === False`):
     - Zero human `SE(3)` orientation boxes, zero height limits, zero spin filters!
     - Pure `r = max(0, v_par) / v0` across `K` parallel branches (ideal acid test for `DOMiNO` & adaptive craziness!).
  2. `--queries configs/queries/<file>.json`:
     - Any queried `SE(3)` modes (`r = max(0, v_par) / v0 * niche_gate`), upgraded with any pluggable explorer.
"""

from __future__ import annotations

import json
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
from core.kinematics import introspect_morphology
from core.universal_gpu_env import UniversalMjWarpEnv
from queries.exploration_strategies import ExplorationController
from queries.minimal_physics_jumps import build_neutral_standing_seed, infer_floor_offset_cpu
from queries.minimal_se3_modes import (
    build_direct_obs_cpu,
    build_direct_obs_gpu,
    build_modes_from_xml_and_json,
    compute_direct_mode_reward_gpu,
    compute_omega_body_tau0_cpu,
    compute_omega_body_tau0_gpu,
    infer_world_frame,
    render_free_floor_filmstrip_row,
)
from queries.ppo_solver import ModularActorCritic


class LocomotionTask:
    """`TaskPlugin` for zero-prior unconstrained `max v` OR queried `SE(3)` modes."""

    solver_tag = "modular_locomotion_v1"
    is_finite_horizon = False

    def __init__(
        self,
        robot: str = "humanoid_neck",
        unconstrained: bool = True,
        queries_path: str | None = None,
        num_branches: int = 6,
        envs_per_mode: int = 1344,
        episode_steps: int = 500,
        verify_ticks: int = 750,
        niche_reset_ticks: int = 10,
        cot_weight: float = 0.0,
        start_from_home: bool = False,
        init_posture_path: str | None = None,
        ready_key: str = "ready_upright",
        motor_noise: float = 0.0,
        sensor_noise: float = 0.0,
        pain_weight: float = 0.0,
        gamma: float = 0.992,
        gae_lam: float = 0.95,
        device: torch.device | None = None,
    ) -> None:
        self.robot = robot
        self.unconstrained = bool(unconstrained)
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.envs_per_mode = int(envs_per_mode)
        self.episode_steps = int(episode_steps)
        self.verify_ticks = int(verify_ticks)
        self.niche_grace = int(niche_reset_ticks)
        self.cot_weight = float(cot_weight)
        self.motor_noise = float(motor_noise)
        self.sensor_noise = float(sensor_noise)
        self.pain_weight = float(pain_weight)
        self.init_posture_path = init_posture_path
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
        self.base_task_obs_dim = int(probe_gpu.obs_dim + 13)
        self.act_dim = int(probe_gpu.act_dim)
        del probe_gpu

        g_mag = max(float(np.linalg.norm(self.cpu_ref.model.opt.gravity)), 1e-3)
        g_eff = g_mag if g_mag > 0.1 else 9.81
        self.v0 = math.sqrt(g_eff * self.L)
        self.tau0 = math.sqrt(self.L / g_eff)
        total_mass = float(np.sum(self.cpu_ref.model.body_mass[1:]))
        self.F0 = max(total_mass * g_eff, 1e-3)

        robot_bids = set(int(b) for b in self.basis.body_ids)
        self.phys_gids = [
            g for g in range(self.cpu_ref.model.ngeom)
            if int(self.cpu_ref.model.geom_bodyid[g]) in robot_bids
            and (int(self.cpu_ref.model.geom_contype[g]) != 0 or int(self.cpu_ref.model.geom_conaffinity[g]) != 0)
        ] or [g for g in range(self.cpu_ref.model.ngeom) if int(self.cpu_ref.model.geom_bodyid[g]) in robot_bids]

        self.u_front, self.l_left, self.n0_up = infer_world_frame(self.cpu_ref.model)
        z_floor = infer_floor_offset_cpu(self.cpu_ref.model, robot_bids, self.n0_up)

        if self.unconstrained:
            if start_from_home:
                q_s = self.q_home.copy()
                v_s = np.zeros(self.cpu_ref.model.nv, dtype=np.float32)
                a_s = self.cpu_ref._neutral_action.astype(np.float32).copy()
            else:
                q_s, v_s, a_s, _ = build_neutral_standing_seed(self.cpu_ref, robot_bids, self.phys_gids, self.n0_up, z_floor)
            self.modes = [
                {
                    "mode_id": bi,
                    "name": f"b{bi:02d}_unconstrained_max_v",
                    "spin_token": "any",
                    "height_token": "any",
                    "is_spin": False,
                    "a_up": np.array([0.0, 0.0, 1.0], dtype=np.float32),
                    "a_fwd": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    "b_lock": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                    "w_lock": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                    "spin_sgn": 1.0,
                    "u_front": self.u_front.astype(np.float32),
                    "n0_up": self.n0_up.astype(np.float32),
                    "h_min_m": -10.0 * self.L,
                    "h_max_m": 100.0 * self.L,
                    "h_scale_m": max(0.24 * self.L, 1e-3),
                    "q_seed": q_s.copy(),
                    "phase_seeds": [q_s.copy()],
                    "v_seed": v_s.copy(),
                    "a_seed": a_s.copy(),
                }
                for bi in range(max(1, int(num_branches)))
            ]
        else:
            qp = Path(queries_path or "configs/queries/mode_1_upright_front_high.json")
            q_cfg = json.loads(qp.read_text(encoding="utf-8"))
            self.modes = build_modes_from_xml_and_json(
                q_cfg["modes"], self.cpu_ref, self.basis, self.phys_gids, self.u_front, self.l_left, self.n0_up, self.L
            )

        if init_posture_path is not None:
            rck = torch.load(init_posture_path, map_location="cpu", weights_only=False)
            rp = rck[ready_key]
            q_r = np.asarray(rp["q"], dtype=np.float32).copy()
            v_r = np.asarray(rp["v"], dtype=np.float32).copy()
            a_r = np.asarray(rp["a"], dtype=np.float32).copy()
            # Align yaw around n0_up so Ready's forward axis faces each mode's target u_front while preserving Ready's exact pitch/roll/height & joints!
            d_tmp = mujoco.MjData(self.cpu_ref.model)
            for md in self.modes:
                qr_m = q_r.copy()
                if self.cpu_ref._root_freejoint_name:
                    qa_r = int(self.cpu_ref.model.joint(self.cpu_ref._root_freejoint_name).qposadr[0])
                    qr_m[qa_r : qa_r + 2] = 0.0
                    d_tmp.qpos[:] = qr_m.astype(np.float64)
                    mujoco.mj_forward(self.cpu_ref.model, d_tmp)
                    Rb_r = self.basis.body_rot_world_cpu(d_tmp)
                    fw_cur = Rb_r @ np.asarray(md["a_fwd"], dtype=np.float64)
                    fw_h = fw_cur - float(np.dot(fw_cur, self.n0_up)) * self.n0_up
                    if float(np.linalg.norm(fw_h)) > 0.15:
                        fw_h /= float(np.linalg.norm(fw_h))
                        ang_cur = math.atan2(float(np.dot(fw_h, self.l_left)), float(np.dot(fw_h, self.u_front)))
                        dyaw = -ang_cur
                        qy = np.array([math.cos(0.5 * dyaw), *(math.sin(0.5 * dyaw) * self.n0_up)], dtype=np.float64)
                        qb = qr_m[qa_r + 3 : qa_r + 7].astype(np.float64)
                        qnew = np.zeros(4, dtype=np.float64)
                        mujoco.mju_mulQuat(qnew, qy, qb)
                        qr_m[qa_r + 3 : qa_r + 7] = qnew.astype(np.float32)
                    d_tmp.qpos[:] = qr_m.astype(np.float64)
                    mujoco.mj_forward(self.cpu_ref.model, d_tmp)
                    cr_z = float(np.sum(d_tmp.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0) @ self.n0_up)
                    # Relax h_min slightly if discovered Ready stance sits lower than synthetic kinematic percentile
                    if md["height_token"] == "high" and cr_z < md["h_min_m"]:
                        md["h_min_m"] = round(max(0.10 * self.L, 0.78 * cr_z), 4)
                md["q_seed"] = qr_m
                md["v_seed"] = v_r.copy()
                md["a_seed"] = a_r.copy()
                md["phase_seeds"] = [qr_m] + list(md.get("phase_seeds", [])[1:])

        self.num_modes = len(self.modes)
        self.N = self.num_modes * self.envs_per_mode

        self.gpu_env = UniversalMjWarpEnv(
            robot=robot, num_envs=self.N, frame_skip=10, action_smoothing=0.55,
            motor_noise=self.motor_noise, sensor_noise=self.sensor_noise, device=str(self.device),
        )
        self.b_ids_g = torch.tensor(self.basis.body_ids, dtype=torch.long, device=self.device)
        self.b_mass_g = torch.tensor(self.basis.body_masses_norm, dtype=torch.float32, device=self.device).view(1, -1, 1)
        self.R_b2c_g = torch.tensor(self.basis.R_bolt_to_basis, dtype=torch.float32, device=self.device)
        self.xipos_g = wp.to_torch(self.gpu_env.mjw_data.xipos)
        self.qfrc_act_g = wp.to_torch(self.gpu_env.mjw_data.qfrc_actuator)
        self.j_dadr_g = torch.tensor(
            [int(self.cpu_ref.model.joint(jn).dofadr[0]) for jn in self.cpu_ref._joint_names],
            dtype=torch.long, device=self.device,
        )
        self.root_qadr = int(self.cpu_ref.model.joint(self.cpu_ref._root_freejoint_name).qposadr[0]) if self.cpu_ref._root_freejoint_name else 0

        self.n0_t = torch.as_tensor(self.n0_up, dtype=torch.float32, device=self.device).view(1, 3)
        k_idx = torch.arange(self.num_modes, dtype=torch.long, device=self.device).repeat_interleave(self.envs_per_mode)

        def _mk(key: str, dtype: Any = torch.float32) -> torch.Tensor:
            return torch.as_tensor(np.stack([m[key] for m in self.modes]), dtype=dtype, device=self.device)[k_idx]

        self.is_spin_e = _mk("is_spin", torch.bool)
        self.pure_spin_e = torch.as_tensor(
            np.array([bool(m.get("pure_spin", False)) for m in self.modes], dtype=bool),
            dtype=torch.bool, device=self.device,
        )[k_idx]
        self.a_up_e = _mk("a_up")
        self.a_fwd_e = _mk("a_fwd")
        self.b_lock_e = _mk("b_lock")
        self.w_lock_e = _mk("w_lock")
        self.u_front_e = _mk("u_front")
        self.spin_sgn_e = _mk("spin_sgn")
        self.h_min_e = _mk("h_min_m")
        self.h_max_e = _mk("h_max_m")
        self.h_scale_e = _mk("h_scale_m")

        self.seed_q = _mk("q_seed")
        self.seed_v = _mk("v_seed")
        self.seed_a = _mk("a_seed")

        self.prev_c = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.Rb_prev = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(self.N, 1, 1)
        self.vcom = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.wb = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.out_streak = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.spin_credit = torch.full((self.N,), 1.05, dtype=torch.float32, device=self.device)
        self.timer = (torch.arange(self.N, dtype=torch.long, device=self.device) * 37) % self.episode_steps
        self.dt_over_tau0 = float(self.dt / max(self.tau0, 1e-4))

    def _com_gpu(self) -> torch.Tensor:
        return (torch.nan_to_num(self.xipos_g[:, self.b_ids_g, :], nan=0.0) * self.b_mass_g).sum(dim=1)

    def _power_norm_gpu(self) -> torch.Tensor:
        if self.cot_weight <= 0.0:
            return torch.zeros(self.N, dtype=torch.float32, device=self.device)
        tau_j = torch.nan_to_num(self.qfrc_act_g[:, self.j_dadr_g], nan=0.0).abs()
        qd_j = torch.nan_to_num(self.gpu_env.qvel[:, self.j_dadr_g], nan=0.0).abs()
        return (tau_j * qd_j).sum(dim=-1) / max(self.F0 * self.v0, 1e-4)

    def reset_all_gpu(self) -> torch.Tensor:
        ids = torch.arange(self.N, dtype=torch.long, device=self.device)
        self.reset_worlds_gpu(ids)
        self.timer = (torch.arange(self.N, dtype=torch.long, device=self.device) * 37) % self.episode_steps
        return ids

    def reset_worlds_gpu(self, w_ids: torch.Tensor) -> None:
        if w_ids.numel() == 0:
            return
        self.gpu_env.branch_from_snapshots(
            w_ids, self.seed_q[w_ids], self.seed_v[w_ids], self.seed_a[w_ids], q_jitter=0.012, v_jitter=0.025
        )
        self.prev_c[w_ids] = self._com_gpu()[w_ids]
        self.Rb_prev[w_ids] = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)[w_ids]
        self.vcom[w_ids] = 0.0
        self.wb[w_ids] = 0.0
        self.out_streak[w_ids] = 0
        self.spin_credit[w_ids] = 1.05
        self.timer[w_ids] = 0

    def read_task_obs_and_phi_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cpu_ref._root_freejoint_name:
            far = self.gpu_env.qpos[:, self.root_qadr : self.root_qadr + 2].abs().max(dim=-1).values > 45.0
            if bool(far.any()):
                fi = torch.where(far)[0]
                sh = self.gpu_env.qpos[fi, self.root_qadr : self.root_qadr + 2].clone()
                self.gpu_env.qpos[fi, self.root_qadr : self.root_qadr + 2] = 0.0
                if self.gpu_env._forward_graph is not None:
                    wp.capture_launch(self.gpu_env._forward_graph)
                self.prev_c[fi, :2] -= sh

        c_now = self._com_gpu()
        ob, _ = build_direct_obs_gpu(
            self.gpu_env, self.basis, self.R_b2c_g, self.n0_t, self.u_front_e,
            c_now, self.vcom, self.wb, self.L, self.v0,
        )
        # Tail 13 dims of `build_direct_obs_gpu`: `[gb(3), ub(3), vb(3), wb(3), h/L(1)]` -> `10D` `[gb(3), vb(3), wb(3), h/L(1)]`
        tail13 = ob[:, -13:]
        phi10 = torch.cat([tail13[:, 0:3], tail13[:, 6:13]], dim=-1)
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

        mc = max(1, min(int(m_cold), self.envs_per_mode))
        if self.unconstrained:
            vcom_h = self.vcom - (self.vcom * self.n0_t).sum(dim=-1, keepdim=True) * self.n0_t
            v_par = (vcom_h * self.u_front_e).sum(dim=-1)
            rew = torch.clamp(v_par / max(self.v0, 1e-4), min=0.0)
            if self.cot_weight > 0.0:
                rew = rew - self.cot_weight * self._power_norm_gpu()
            failed = bad
            v_metric = v_par.view(self.num_modes, self.envs_per_mode)[:, :mc].mean(dim=1)
        else:
            rew, ng, out_n = compute_direct_mode_reward_gpu(
                c_after, self.vcom, Rb_after, self.wb, self._power_norm_gpu(), self.n0_t, self.u_front_e,
                self.is_spin_e, self.a_up_e, self.a_fwd_e, self.b_lock_e, self.w_lock_e, self.spin_sgn_e,
                self.h_min_e, self.h_max_e, self.h_scale_e, self.v0, self.cot_weight, self.pure_spin_e,
            )
            om_w = torch.matmul(Rb_after, self.wb.unsqueeze(-1)).squeeze(-1)
            om_par = self.spin_sgn_e * (om_w * self.w_lock_e).sum(dim=-1)
            self.spin_credit = torch.clamp(self.spin_credit + (om_par - 0.32) * self.dt_over_tau0, max=2.10)
            spin_stalled = self.is_spin_e & (~self.pure_spin_e) & (self.spin_credit <= 0.0)
            self.out_streak = torch.where(out_n, self.out_streak + 1, torch.zeros_like(self.out_streak))
            failed = bad | (self.out_streak >= self.niche_grace) | spin_stalled
            v_fwd = (self.vcom * self.u_front_e).sum(dim=-1) * (ng >= 0.35).float()
            om_rad_s = (om_par / max(self.tau0, 1e-4)) * (ng >= 0.35).float()
            raw_m = torch.where(self.pure_spin_e, om_rad_s, v_fwd)
            v_metric = raw_m.view(self.num_modes, self.envs_per_mode)[:, :mc].mean(dim=1)

        if self.pain_weight > 0.0:
            cp, lp = self.gpu_env.compute_normal_pain()
            rew = rew * torch.exp(-self.pain_weight * (cp + lp))
        rew = torch.where(failed, torch.zeros_like(rew), rew)
        self.timer = self.timer + 1
        tout = (self.timer >= self.episode_steps) & (~failed)
        done = failed | tout
        return rew, done, tout, v_metric

    def format_live_progress(self, metric_k: torch.Tensor) -> str:
        parts = []
        for i in range(self.num_modes):
            u = "rad/s" if self.modes[i].get("pure_spin", False) else "m/s"
            parts.append(f"{self.modes[i]['name']}={float(metric_k[i].item()):.2f}{u}")
        return "live: " + " | ".join(parts)

    def checkpoint_metadata(self) -> dict[str, Any]:
        pools_meta = [[(m["q_seed"].copy(), m["v_seed"].copy(), m["a_seed"].copy())] for m in self.modes]
        return {
            "unconstrained": self.unconstrained,
            "q_home": self.q_home,
            "modes": self.modes,
            "state_pools": pools_meta,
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
        T_v = self.verify_ticks
        T_set = min(150, T_v // 3)
        j_dadr = [int(env.model.joint(jn).dofadr[0]) for jn in env._joint_names]
        rend = mujoco.Renderer(env.model, height=168, width=235)
        rng_mn = np.random.default_rng(2026)

        ac_cpu = ModularActorCritic(
            self.num_modes,
            ac.obs_dim,
            ac.act_dim,
            hidden=ac.hidden,
            hidden_code_dim=ac.hidden_code_dim,
            has_craziness_channel=ac.has_craziness_channel,
        )
        ac_cpu.load_state_dict({k: v.detach().cpu() for k, v in ac.state_dict().items()})
        ac_cpu.eval()
        ex_z = explorer.test_time_extra_obs_cpu()

        summaries, entries, rows = [], [], []
        for ki, md in enumerate(self.modes):
            u_f = np.asarray(md["u_front"], dtype=np.float64)
            n0_u = np.asarray(md["n0_up"], dtype=np.float64)
            q0, v0_s, a0 = md["q_seed"], md["v_seed"], md["a_seed"]

            env.data.xfrc_applied[:] = 0.0
            env.data.qpos[:] = q0.astype(np.float64)
            env.data.qvel[:] = v0_s.astype(np.float64)
            env._smoothed_action[:] = a0.astype(np.float64)
            ctrl_v = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
            for ia, an in enumerate(env._act_names):
                env.data.actuator(an).ctrl = ctrl_v[ia]
            mujoco.mj_forward(env.model, env.data)

            q_seq = np.zeros((T_v, env.model.nq), dtype=np.float32)
            c_seq = np.zeros((T_v, 3), dtype=np.float32)
            pc = np.sum(env.data.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0).copy()
            Rb_p = self.basis.body_rot_world_cpu(env.data).copy()
            mech_e, spin_sum, out_streak, fell, act_t = 0.0, 0.0, 0, False, T_v
            om_vec_sum = np.zeros(3, dtype=np.float64)
            om_par_sum = 0.0
            pain_sum = 0.0
            up_z_sum = 0.0

            for t in range(T_v):
                cn = np.sum(env.data.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0)
                q_seq[t], c_seq[t] = env.data.qpos.astype(np.float32), cn.astype(np.float32)
                vc = (cn - pc) / dt if t > 0 else np.zeros(3)
                pc = cn.copy()
                Rb = self.basis.body_rot_world_cpu(env.data)
                wb = compute_omega_body_tau0_cpu(Rb_p, Rb, dt, self.tau0) if t > 0 else np.zeros(3, dtype=np.float32)
                Rb_p = Rb.copy()

                ob_c, _ = build_direct_obs_cpu(env, self.basis, n0_u, u_f, cn, vc, wb, self.L, self.v0)
                full_ob = np.concatenate([ob_c, ex_z], axis=0) if len(ex_z) > 0 else ob_c
                with torch.no_grad():
                    act = ac_cpu.act_single_cpu(ki, torch.from_numpy(full_ob)).numpy()
                if self.motor_noise > 0.0:
                    act = np.clip(act + self.motor_noise * rng_mn.normal(size=act.shape), -1.0, 1.0).astype(np.float32)
                env.step(act)
                cp_t, lp_t = env.compute_normal_pain()
                pain_sum += float(cp_t + lp_t)

                om_w_c = (Rb @ wb) / max(self.tau0, 1e-4)
                if not self.unconstrained:
                    h_c = float(np.dot(cn, n0_u))
                    col_h = (h_c < md["h_min_m"] - 0.45 * md["h_scale_m"]) or (h_c > md["h_max_m"] + 0.45 * md["h_scale_m"])
                    if md["is_spin"]:
                        out_c = (float(np.dot(Rb @ md["b_lock"], md["w_lock"])) < 0.32) or col_h
                    else:
                        out_c = (float(np.dot(Rb @ md["a_up"], n0_u)) < 0.32) or (float(np.dot(Rb @ md["a_fwd"], u_f)) < -0.15) or col_h
                    out_streak = (out_streak + 1) if out_c else 0
                    if out_streak >= 10 and not fell:
                        fell, act_t = True, t + 1
                if t >= T_set:
                    mech_e += float(np.sum(np.abs(env.data.qfrc_actuator[j_dadr]) * np.abs(env.data.qvel[j_dadr]))) * dt
                    om_vec_sum += om_w_c
                    om_par_sum += float(md["spin_sgn"] * np.dot(om_w_c, md["w_lock"]))
                    spin_sum += float(np.linalg.norm(om_w_c))
                    up_z_sum += float(np.dot(Rb[:, 2], n0_u))

            n_ss = max(T_v - T_set, 1)
            dx_tot = float(np.dot(c_seq[-1] - c_seq[0], u_f))
            dx_ss = float(np.dot(c_seq[-1] - c_seq[T_set], u_f))
            v_ss = dx_ss / max(n_ss * dt, 1e-6)
            om_par_ss = om_par_sum / n_ss
            mz = float(np.mean(c_seq[T_set:, 2]))
            minz = float(np.min(c_seq[T_set:, 2]))
            mean_om_mag = spin_sum / n_ss
            mean_pain = pain_sum / max(T_v, 1)
            mean_e3_up = up_z_sum / n_ss
            cot = mech_e / max(self.F0 * max(abs(dx_ss), 0.05), 1e-6)
            is_ps = bool(md.get("pure_spin", False))
            ok_m = (not fell) and ((om_par_ss > 0.35 / max(self.tau0, 1e-3)) if is_ps else (v_ss > 0.04 * self.v0))
            prim_val = om_par_ss if is_ps else v_ss
            prim_unit = "rad/s" if is_ps else "m/s"

            rec = {
                "mode_id": ki,
                "name": md["name"],
                "pure_spin": is_ps,
                "primary_value": round(prim_val if ok_m else 0.0, 4),
                "primary_unit": prim_unit,
                "sustained_free_floor": bool(ok_m),
                "steady_v_mps": round(v_ss, 4),
                "steady_omega_par_rad_s": round(om_par_ss, 4),
                "travel_m": round(dx_tot, 2),
                "duration_s": round(T_v * dt, 1),
                "mean_z_m": round(mz, 3),
                "min_z_m": round(minz, 3),
                "mean_omega_mag_rad_s": round(mean_om_mag, 2),
                "mean_pain": round(mean_pain, 4),
                "mean_e3_up_dot": round(mean_e3_up, 3),
                "cot": round(cot, 3),
            }
            summaries.append(rec)
            if is_ps:
                ttl = f"[{ki:02d} {md['name']} | {explorer.kind}] omega={om_par_ss:.2f}rad/s ({om_par_ss*T_v*dt*180/math.pi:.0f}deg/{T_v*dt:.0f}s) {'[OK]' if ok_m else '[FELL]'}"
            else:
                ttl = f"[{ki:02d} {md['name']} | {explorer.kind}] v={v_ss:.2f}m/s ({dx_tot:+.1f}m/{T_v*dt:.0f}s) {'[OK]' if ok_m else '[FELL]'}"
            sub = f"meanZ={mz:.2f}m (minZ={minz:.2f}m) | |omega|={mean_om_mag:.2f}rad/s | pain={mean_pain:.2f} | CoT={cot:.2f} (mn={self.motor_noise},sn={self.sensor_noise})"
            entries.append({
                "id": ki, "qpos": q_seq, "pt": c_seq, "tgt": c_seq,
                "category": md["name"], "title": ttl, "subtitle": sub, "steps": T_v,
            })
            rows.append(render_free_floor_filmstrip_row(env.model, q_seq, c_seq, u_f, dt, ttl, sub, rend, L=self.L, active_ticks=act_t))

        rend.close()
        env.close()
        film = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (15, 23, 42))
        yy = 0
        for r in rows:
            film.paste(r, (0, yy))
            yy += r.height
        extra_rep = {
            "unconstrained": self.unconstrained,
            "max_free_floor_v_mps": round(max((s["steady_v_mps"] for s in summaries), default=0.0), 4),
        }
        return summaries, entries, film, extra_rep

    def close(self) -> None:
        self.cpu_ref.close()
