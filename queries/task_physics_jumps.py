"""Thin Task Plug-In for Pure-Physics `6`-Objective Jump Discovery (`queries/task_physics_jumps.py`).

Reuses `SubstepJumpTrackerGPU` and `fp64` CPU `250 Hz` substep evaluator from `queries/minimal_physics_jumps.py`
with zero code duplication, plugging directly into `ppo_solver.py` + any `ExplorationController`.
"""

from __future__ import annotations

import math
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
from queries.minimal_physics_jumps import (
    JUMP_SPECS,
    SubstepJumpTrackerGPU,
    build_jump_obs_cpu,
    build_jump_obs_gpu,
    build_neutral_standing_seed,
    geom_vertical_center_cpu,
    geom_vertical_half_cpu,
    infer_floor_offset_cpu,
    render_jump_filmstrip_row,
    rollout_jump_fp64_cpu,
    verify_gpu_cpu_jump_parity,
)
from queries.minimal_se3_modes import compute_omega_body_tau0_gpu, infer_world_frame
from queries.ppo_solver import ModularActorCritic


class PhysicsJumpsTask:
    """`TaskPlugin` wrapping the `6` pure-physics jump objectives (or `K` branches on `1` focused jump objective)."""

    solver_tag = "modular_jumps_v1"
    is_finite_horizon = True

    def __init__(
        self,
        robot: str = "humanoid_neck",
        envs_per_mode: int = 1344,
        episode_steps: int = 200,
        focus_jump: int | None = None,
        num_branches: int = 6,
        init_posture_path: str | None = None,
        ready_key: str = "ready_upright",
        motor_noise: float = 0.0,
        sensor_noise: float = 0.0,
        pain_weight: float = 0.0,
        gamma: float = 0.999,
        gae_lam: float = 0.97,
        device: torch.device | None = None,
    ) -> None:
        self.robot = robot
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.envs_per_mode = int(envs_per_mode)
        self.episode_steps = int(episode_steps)
        self.motor_noise = float(motor_noise)
        self.sensor_noise = float(sensor_noise)
        self.pain_weight = float(pain_weight)
        self.init_posture_path = init_posture_path
        self.ready_key = ready_key
        self.gamma = float(gamma)
        self.gae_lam = float(gae_lam)

        if focus_jump is None:
            self.active_specs = [dict(sp) for sp in JUMP_SPECS]
        else:
            if not (0 <= int(focus_jump) < len(JUMP_SPECS)):
                raise ValueError(f"focus_jump must be in 0..{len(JUMP_SPECS)-1}")
            base_sp = JUMP_SPECS[int(focus_jump)]
            self.active_specs = [
                {**base_sp, "branch_id": bi, "name": f"b{bi:02d}_{base_sp['name']}"}
                for bi in range(max(1, int(num_branches)))
            ]
        self.num_modes = len(self.active_specs)
        self.N = self.num_modes * self.envs_per_mode

        self.cpu_ref = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
        self.cpu_ref.reset(seed=0)
        self.q_home = self.cpu_ref.data.qpos.astype(np.float32).copy()
        self.basis = derive_bolted_local_inertia_basis(self.cpu_ref.model)
        self.dt = float(self.cpu_ref.model.opt.timestep * 10)

        probe_gpu = UniversalMjWarpEnv(robot=robot, num_envs=8, frame_skip=10, action_smoothing=0.55, device=str(self.device))
        self.L = float(introspect_morphology(probe_gpu)["L_span"])
        self.base_task_obs_dim = int(probe_gpu.obs_dim + 15)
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
        ] or [g for g in range(self.cpu_ref.model.ngeom) if int(self.cpu_ref.model.geom_bodyid[g]) in robot_bids]

        self.u_front, self.l_left, self.n0_up = infer_world_frame(self.cpu_ref.model)
        self.z_floor = infer_floor_offset_cpu(self.cpu_ref.model, robot_bids, self.n0_up)
        if init_posture_path is not None:
            rck = torch.load(init_posture_path, map_location="cpu", weights_only=False)
            rp = rck[ready_key]
            self.q_seed = np.asarray(rp["q"], dtype=np.float32).copy()
            self.v_seed = np.asarray(rp["v"], dtype=np.float32).copy()
            self.a_seed = np.asarray(rp["a"], dtype=np.float32).copy()
            m, d = self.cpu_ref.model, self.cpu_ref.data
            d.qpos[:] = self.q_seed.astype(np.float64)
            d.qvel[:] = self.v_seed.astype(np.float64)
            mujoco.mj_forward(m, d)
            com0 = np.sum(d.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0)
            zc0 = float(com0 @ self.n0_up) - self.z_floor
            zm0 = max((geom_vertical_center_cpu(m, d, g, self.n0_up) - self.z_floor) + geom_vertical_half_cpu(m, d, g, self.n0_up) for g in self.phys_gids)
            zl0 = max(0.0, min((geom_vertical_center_cpu(m, d, g, self.n0_up) - self.z_floor) - geom_vertical_half_cpu(m, d, g, self.n0_up) for g in self.phys_gids))
            self.z_init = (zm0, zc0, zl0)
        else:
            self.q_seed, self.v_seed, self.a_seed, self.z_init = build_neutral_standing_seed(
                self.cpu_ref, robot_bids, self.phys_gids, self.n0_up, self.z_floor
            )

        par_err = verify_gpu_cpu_jump_parity(
            robot, self.basis, self.phys_gids, self.u_front, self.l_left, self.n0_up,
            self.z_floor, self.L, self.v0, self.tau0, self.q_seed, self.v_seed, self.a_seed, self.z_init, self.device,
        )
        assert par_err < 1e-4, f"GPU/CPU jump substep parity check failed: {par_err:.6f}"

        self.gpu_env = UniversalMjWarpEnv(
            robot=robot, num_envs=self.N, frame_skip=10, action_smoothing=0.55,
            motor_noise=self.motor_noise, sensor_noise=self.sensor_noise, device=str(self.device),
        )
        self.tracker = SubstepJumpTrackerGPU(
            self.gpu_env, self.basis, self.phys_gids, self.u_front, self.l_left, self.n0_up,
            self.z_floor, self.tau0, self.z_init,
        )

        self.b_ids_g = torch.tensor(self.basis.body_ids, dtype=torch.long, device=self.device)
        self.b_mass_g = torch.tensor(self.basis.body_masses_norm, dtype=torch.float32, device=self.device).view(1, -1, 1)
        self.R_b2c_g = torch.tensor(self.basis.R_bolt_to_basis, dtype=torch.float32, device=self.device)
        self.xipos_g = wp.to_torch(self.gpu_env.mjw_data.xipos)
        self.n0_t = torch.as_tensor(self.n0_up, dtype=torch.float32, device=self.device).view(1, 3)
        self.uf_t = torch.as_tensor(self.u_front, dtype=torch.float32, device=self.device).view(1, 3)

        obj_ids = [int(sp["id"]) for sp in self.active_specs]
        self.k_obj_env = torch.tensor(obj_ids, dtype=torch.long, device=self.device).repeat_interleave(self.envs_per_mode)

        self.q_seed_g = torch.as_tensor(self.q_seed, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.v_seed_g = torch.as_tensor(self.v_seed, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.a_seed_g = torch.as_tensor(self.a_seed, dtype=torch.float32, device=self.device).unsqueeze(0)

        self.prev_c = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.Rb_prev = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(self.N, 1, 1)
        self.vcom = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.wb = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.timer = (torch.arange(self.N, dtype=torch.long, device=self.device) * 37) % self.episode_steps
        self.prev_score = torch.zeros(self.N, dtype=torch.float32, device=self.device)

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
        self.gpu_env.branch_from_snapshots(
            w_ids,
            self.q_seed_g.expand(nw, -1),
            self.v_seed_g.expand(nw, -1),
            self.a_seed_g.expand(nw, -1),
            q_jitter=0.012,
            v_jitter=0.020,
        )
        self.tracker.reset_worlds(w_ids)
        self.prev_c[w_ids] = self._com_gpu()[w_ids]
        self.Rb_prev[w_ids] = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)[w_ids]
        self.vcom[w_ids] = 0.0
        self.wb[w_ids] = 0.0
        self.timer[w_ids] = 0
        self.prev_score[w_ids] = self.tracker.compute_dimensionless_scores(self.k_obj_env, self.L, self.tau0)[w_ids]

    def read_task_obs_and_phi_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        c_now = self._com_gpu()
        tr_n = (float(self.episode_steps) - self.timer.float()) / float(self.episode_steps)
        ob, _ = build_jump_obs_gpu(
            self.gpu_env, self.basis, self.R_b2c_g, self.n0_t, self.uf_t,
            c_now, self.vcom, self.wb, tr_n, self.prev_score, self.z_floor, self.L, self.v0,
        )
        # Body-blind `10D` sensorimotor signature `[gb(3), vb(3), wb(3), h/L(1)]` for `DOMiNO` repulsion
        # In `build_jump_obs_gpu`, extra tail is `[gb(3), ub(3), vb(3), wb(3), h/L(1), tr(1), bm(1)]` (`15` dims)
        tail15 = ob[:, -15:]
        phi10 = torch.cat([tail15[:, 0:3], tail15[:, 6:13]], dim=-1)
        return ob, phi10

    def step_physics_and_reward_gpu(
        self, actions_na: torch.Tensor, m_cold: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_before = self._com_gpu()
        Rb_before = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)
        bad = self.tracker.step(actions_na)

        c_after = self._com_gpu()
        self.vcom = (c_after - c_before) / self.dt
        Rb_after = self.basis.body_rot_world_gpu(self.gpu_env, self.R_b2c_g)
        self.wb = compute_omega_body_tau0_gpu(Rb_before, Rb_after, self.dt, self.tau0)
        self.prev_c = c_after
        self.Rb_prev = Rb_after

        cur_score = self.tracker.compute_dimensionless_scores(self.k_obj_env, self.L, self.tau0)
        rew = torch.where(bad, torch.zeros_like(cur_score), torch.clamp(cur_score - self.prev_score, min=0.0))
        if self.pain_weight > 0.0:
            cp, lp = self.gpu_env.compute_normal_pain()
            rew = rew * torch.exp(-self.pain_weight * (cp + lp))
        self.prev_score = cur_score

        self.timer = self.timer + 1
        done = bad | (self.timer >= self.episode_steps)
        tout_boot = torch.zeros_like(done)

        # Cold-slice (`:m_cold`, `c_eff == 0`) 90th-percentile score -> outlier-free progress signal for thermostat!
        mc = max(1, min(int(m_cold), self.envs_per_mode))
        cold_scores = cur_score.view(self.num_modes, self.envs_per_mode)[:, :mc]
        step_metric_k = torch.quantile(cold_scores, 0.90, dim=1) if mc >= 4 else cold_scores.mean(dim=1)
        return rew, done, tout_boot, step_metric_k

    def format_live_progress(self, _metric_k: torch.Tensor) -> str:
        K, M = self.num_modes, self.envs_per_mode
        raw_tensors = [
            self.tracker.best_z_max,
            self.tracker.best_z_com,
            self.tracker.best_z_min,
            self.tracker.best_air_time,
            self.tracker.best_air_com,
            self.tracker.best_con_gap,
        ]
        parts = []
        for ki, sp in enumerate(self.active_specs):
            oid = int(sp["id"])
            val = float(raw_tensors[oid].view(K, M)[ki].max().item())
            parts.append(f"{sp['name']}={val:.3f}{sp['unit']}")
        return "GPU max: " + " | ".join(parts)

    def checkpoint_metadata(self) -> dict[str, Any]:
        modes_meta = [
            {
                "name": sp["name"],
                "obj_id": int(sp["id"]),
                "description": sp["desc"],
                "unit": sp["unit"],
                "u_front": self.u_front.astype(np.float32),
                "l_left": self.l_left.astype(np.float32),
                "n0_up": self.n0_up.astype(np.float32),
                "z_floor": float(self.z_floor),
                "ep_steps": self.episode_steps,
            }
            for sp in self.active_specs
        ]
        pools_meta = [[(self.q_seed.copy(), self.v_seed.copy(), self.a_seed.copy())] for _ in self.active_specs]
        return {
            "z_floor": float(self.z_floor),
            "ep_steps": self.episode_steps,
            "q_home": self.q_home,
            "modes": modes_meta,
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
        rend = mujoco.Renderer(env.model, height=172, width=235)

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
        metric_keys = ["best_z_max", "best_z_com", "best_z_min", "completed_air_time", "completed_air_com", "best_con_gap"]

        for ki, sp in enumerate(self.active_specs):
            oid = int(sp["id"])

            def _pol_k(_t: int, ob_c: np.ndarray, _k: int = ki) -> np.ndarray:
                full_ob = np.concatenate([ob_c, ex_z], axis=0) if len(ex_z) > 0 else ob_c
                with torch.no_grad():
                    return ac_cpu.act_single_cpu(_k, torch.from_numpy(full_ob)).numpy()

            res = rollout_jump_fp64_cpu(
                env, self.basis, self.phys_gids, self.u_front, self.l_left, self.n0_up, self.z_floor,
                self.L, self.v0, self.tau0, self.q_seed, self.v_seed, self.a_seed, self.episode_steps, _pol_k,
                obj_id=oid, motor_noise=self.motor_noise,
            )
            val = float(res[metric_keys[oid]])
            pk_tick = int(res["peak_ticks"][oid])
            rec = {
                "mode_id": ki,
                "name": sp["name"],
                "objective_id": oid,
                "description": sp["desc"],
                "primary_value": round(val, 4),
                "primary_unit": sp["unit"],
                "max_z_max_m": round(res["best_z_max"], 4),
                "gain_z_max_m": round(res["gain_z_max"], 4),
                "max_z_com_m": round(res["best_z_com"], 4),
                "gain_z_com_m": round(res["gain_z_com"], 4),
                "max_z_min_m": round(res["best_z_min"], 4),
                "longest_air_time_s": round(res["completed_air_time"], 4),
                "farthest_air_com_m": round(res["completed_air_com"], 4),
                "farthest_contact_gap_m": round(res["best_con_gap"], 4),
                "mean_pain": round(res.get("mean_pain", 0.0), 4),
                "peak_time_s": round(pk_tick * dt, 2),
            }
            summaries.append(rec)
            ttl = f"[{ki:02d} {sp['name']} | {explorer.kind}] peak={val:.3f} {sp['unit']} (at t={pk_tick*dt:.2f}s)"
            sub = (
                f"z_max={res['best_z_max']:.2f}m | z_CoM={res['best_z_com']:.2f}m | z_min={res['best_z_min']:.2f}m | "
                f"t_air={res['completed_air_time']:.3f}s | gap={res['best_con_gap']:.2f}m | pain={res.get('mean_pain',0.0):.2f} (mn={self.motor_noise},sn={self.sensor_noise})"
            )
            entries.append({
                "id": ki, "qpos": res["q_seq"], "pt": res["c_seq"], "tgt": res["c_seq"],
                "category": sp["name"], "title": ttl, "subtitle": sub, "steps": self.episode_steps,
            })
            rows.append(render_jump_filmstrip_row(env.model, res, pk_tick, self.u_front, dt, self.L, ttl, sub, rend))

        rend.close()
        env.close()
        film = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (15, 23, 42))
        yy = 0
        for r in rows:
            film.paste(r, (0, yy))
            yy += r.height
        extra_rep = {
            "episode_s": round(self.episode_steps * dt, 2),
            "init_z_max_m": round(self.z_init[0], 4),
            "init_z_com_m": round(self.z_init[1], 4),
            "init_z_min_m": round(self.z_init[2], 4),
        }
        return summaries, entries, film, extra_rep

    def close(self) -> None:
        self.cpu_ref.close()
