"""Universal CUDA MJWarp wrapper (`UniversalMjWarpEnv`) for any `BlindRobotEnv` body & world.

Provides:
  - 100% morphology- and world-agnostic GPU batch simulation (512-4,096 parallel worlds)
  - Exact observation parity with CPU `BlindRobotEnv` (vestibular + full-body tactile skin + proprioception)
  - Batched physics snapshot capture & branching (`get_snapshots`, `branch_from_snapshots`) preserving
    external world objects and walls
  - Configurable motor and sensor noise (`motor_noise`, `sensor_noise`) for closed-loop funnel verification
  - Warp CUDA Graph capture of the inner `frame_skip` physics loop for maximum GPU throughput
"""

from __future__ import annotations

from typing import Any
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from core.blind_env import BlindRobotEnv


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) `v` `(..., 3)` by inverse of scalar-first quaternion `q` `(..., 4)`."""
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * torch.linalg.cross(-xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(-xyz, t, dim=-1)


class UniversalMjWarpEnv:
    """Batched CUDA `mujoco_warp` environment auto-configured from `BlindRobotEnv(robot)`."""

    def __init__(
        self,
        robot: str = "humanoid_open",
        num_envs: int = 1024,
        frame_skip: int = 10,
        action_smoothing: float = 0.35,
        motor_noise: float = 0.0,
        sensor_noise: float = 0.0,
        nconmax: int = 64,
        njmax: int = 256,
        use_cuda_graph: bool = True,
        device: str = "cuda:0",
    ) -> None:
        self.robot = robot
        self.num_envs = int(num_envs)
        self.frame_skip = int(frame_skip)
        self.action_smoothing = float(action_smoothing)
        self.motor_noise = float(motor_noise)
        self.sensor_noise = float(sensor_noise)
        self.device = torch.device(device)

        # Build canonical CPU BlindRobotEnv once to inherit auto-injected tactile skin & actuator metadata
        cpu_env = BlindRobotEnv(
            robot=robot,
            max_steps=0,
            frame_skip=frame_skip,
            action_smoothing=action_smoothing,
            sensor_noise=0.0,
            randomize_reset=False,
        )
        self.model: mujoco.MjModel = cpu_env.model
        cpu_data: mujoco.MjData = cpu_env.data
        self.obs_dim = int(cpu_env.obs_dim)
        self.act_dim = int(cpu_env._n_act)
        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)
        self.root_name = cpu_env._root_name
        self.top_body_name = cpu_env._top_body_name

        self._home_qpos = torch.as_tensor(cpu_env._home_qpos, dtype=torch.float32, device=self.device)
        self._neutral_action = torch.as_tensor(
            cpu_env._neutral_action, dtype=torch.float32, device=self.device
        )
        self._ctrl_low = torch.as_tensor(cpu_env._ctrl_low, dtype=torch.float32, device=self.device)
        self._ctrl_high = torch.as_tensor(cpu_env._ctrl_high, dtype=torch.float32, device=self.device)
        self._max_forces = torch.as_tensor(cpu_env._max_forces, dtype=torch.float32, device=self.device)
        self._jnt_limited_np = cpu_env._jnt_limited.copy()
        self._jnt_low = torch.as_tensor(cpu_env._jnt_low, dtype=torch.float32, device=self.device)
        self._jnt_high = torch.as_tensor(cpu_env._jnt_high, dtype=torch.float32, device=self.device)
        self._body_weight_n = float(cpu_env._body_weight_n)
        self._resting_touch = torch.as_tensor(
            cpu_env._resting_touch, dtype=torch.float32, device=self.device
        )
        self._touch_f_cap = torch.as_tensor(
            cpu_env._touch_f_cap, dtype=torch.float32, device=self.device
        )
        self._touch_body_weight = torch.as_tensor(
            cpu_env._touch_body_weight, dtype=torch.float32, device=self.device
        )

        # Named element indices resolved via MuJoCo named accessors
        self._root_body_id = int(self.model.body(self.root_name).id)
        self._top_body_id = int(self.model.body(self.top_body_name).id)
        self._has_freejoint = cpu_env._root_freejoint_name is not None
        if self._has_freejoint:
            fj = self.model.joint(cpu_env._root_freejoint_name)
            self._root_qpos_adr = int(fj.qposadr[0])
            self._root_dof_adr = int(fj.dofadr[0])
        else:
            self._root_qpos_adr = 0
            self._root_dof_adr = 0

        self._act_ids = torch.tensor(
            [int(self.model.actuator(n).id) for n in cpu_env._act_names],
            dtype=torch.long,
            device=self.device,
        )
        self._j_qpos_adrs = torch.tensor(
            [int(self.model.joint(n).qposadr[0]) for n in cpu_env._joint_names],
            dtype=torch.long,
            device=self.device,
        )
        self._j_dof_adrs = torch.tensor(
            [int(self.model.joint(n).dofadr[0]) for n in cpu_env._joint_names],
            dtype=torch.long,
            device=self.device,
        )

        # Precompute index gathering plan for mixed limited (1-D) & unbounded (sin/cos 2-D) joints
        self._all_joints_limited = bool(np.all(self._jnt_limited_np))
        self._jnt_limited_mask = torch.as_tensor(
            self._jnt_limited_np, dtype=torch.bool, device=self.device
        )

        # Sensor addresses in sensordata
        acc_cols: list[int] = []
        for sname in cpu_env._sensor_groups["acc"]:
            adr = int(self.model.sensor(sname).adr[0])
            acc_cols.extend([adr, adr + 1, adr + 2])
        gyro_cols: list[int] = []
        for sname in cpu_env._sensor_groups["gyro"]:
            adr = int(self.model.sensor(sname).adr[0])
            gyro_cols.extend([adr, adr + 1, adr + 2])
        touch_cols = [int(self.model.sensor(sname).adr[0]) for sname in cpu_env._sensor_groups["touch"]]
        self._head_touch_mask = torch.tensor(
            ["head" in sname for sname in cpu_env._sensor_groups["touch"]],
            dtype=torch.bool,
            device=self.device,
        )

        self._acc_idx = torch.tensor(acc_cols, dtype=torch.long, device=self.device)
        self._gyro_idx = torch.tensor(gyro_cols, dtype=torch.long, device=self.device)
        self._touch_idx = torch.tensor(touch_cols, dtype=torch.long, device=self.device)

        # External world dynamic objects (for external scientific observer only!)
        self._ext_body_ids = [int(self.model.body(bn).id) for bn in cpu_env._external_body_names]
        if self._ext_body_ids:
            self._ext_home_xpos = torch.stack(
                [
                    torch.as_tensor(cpu_env._ext_home_xpos[bn], dtype=torch.float32, device=self.device)
                    for bn in cpu_env._external_body_names
                ],
                dim=0,
            )  # (E, 3)
        else:
            self._ext_home_xpos = torch.zeros((0, 3), dtype=torch.float32, device=self.device)

        cpu_env.close()

        # Ensure sufficient constraint solver & linesearch iterations across all morphologies (e.g. serial chains like snake)
        self.model.opt.iterations = max(int(self.model.opt.iterations), 80)
        self.model.opt.ls_iterations = max(int(self.model.opt.ls_iterations), 50)

        # Upload model & allocate N parallel worlds on CUDA
        self.mjw_model = mjw.put_model(self.model)
        self.mjw_data = mjw.put_data(
            self.model, cpu_data, nworld=self.num_envs, nconmax=nconmax, njmax=njmax
        )

        # Zero-copy PyTorch views into Warp device memory
        self.qpos = wp.to_torch(self.mjw_data.qpos)
        self.qvel = wp.to_torch(self.mjw_data.qvel)
        self.qacc = wp.to_torch(self.mjw_data.qacc)
        self.qacc_warmstart = wp.to_torch(self.mjw_data.qacc_warmstart)
        self.xpos = wp.to_torch(self.mjw_data.xpos)
        self.xquat = wp.to_torch(self.mjw_data.xquat)
        self.sensordata = wp.to_torch(self.mjw_data.sensordata)
        self.actuator_force = wp.to_torch(self.mjw_data.actuator_force)
        self.qfrc_constraint = wp.to_torch(self.mjw_data.qfrc_constraint)
        self.ctrl = wp.to_torch(self.mjw_data.ctrl)

        self.smoothed_action = self._neutral_action.unsqueeze(0).repeat(self.num_envs, 1)
        self.sensor_drift = torch.zeros((self.num_envs, self.obs_dim), dtype=torch.float32, device=self.device)
        self._noise_mask = torch.ones((1, self.obs_dim), dtype=torch.float32, device=self.device)
        self._noise_mask[:, -self.act_dim :] = 0.0
        self._grav_world = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.device)

        # Capture inner frame_skip physics substeps AND forward kinematics as CUDA Graphs when supported
        self._step_graph: Any = None
        self._forward_graph: Any = None
        if use_cuda_graph and self.device.type == "cuda":
            try:
                mjw.forward(self.mjw_model, self.mjw_data)
                with wp.ScopedCapture(device=str(self.device)) as f_capture:
                    mjw.forward(self.mjw_model, self.mjw_data)
                self._forward_graph = f_capture.graph

                mjw.step(self.mjw_model, self.mjw_data)
                with wp.ScopedCapture(device=str(self.device)) as capture:
                    for _ in range(self.frame_skip):
                        mjw.step(self.mjw_model, self.mjw_data)
                self._step_graph = capture.graph
            except Exception:
                self._step_graph = None
                self._forward_graph = None

        self.reset_all()

    def _read_obs_clean(self) -> torch.Tensor:
        """Exact GPU tensor equivalent of `BlindRobotEnv._read_modalities_clean()` -> `(N, obs_dim)`."""
        acc = torch.clamp(self.sensordata[:, self._acc_idx], -80.0, 80.0) / 15.0
        gyro = torch.clamp(self.sensordata[:, self._gyro_idx], -25.0, 25.0) / 10.0

        raw_touch = torch.clamp(self.sensordata[:, self._touch_idx], min=0.0)
        contact_gate = torch.tanh(raw_touch / 5.0)
        contact_load = torch.log1p(raw_touch) / 5.0

        q_j = self.qpos[:, self._j_qpos_adrs]
        qd_j = torch.clamp(self.qvel[:, self._j_dof_adrs], -15.0, 15.0) / 7.5
        if self._all_joints_limited:
            span = torch.clamp(self._jnt_high - self._jnt_low, min=1e-6)
            j_pos_feats = torch.clamp(2.0 * (q_j - self._jnt_low) / span - 1.0, -1.5, 1.5)
        else:
            parts = []
            for i in range(self.act_dim):
                qi = q_j[:, i : i + 1]
                if self._jnt_limited_np[i]:
                    span_i = max(float((self._jnt_high[i] - self._jnt_low[i]).item()), 1e-6)
                    qn = torch.clamp(2.0 * (qi - self._jnt_low[i]) / span_i - 1.0, -1.5, 1.5)
                    parts.append(qn)
                else:
                    parts.append(torch.sin(qi))
                    parts.append(torch.cos(qi))
            j_pos_feats = torch.cat(parts, dim=-1)

        act_frc = torch.clamp(self.actuator_force[:, self._act_ids] / self._max_forces, -1.5, 1.5)
        raw_obs = torch.cat(
            [acc, gyro, contact_gate, contact_load, j_pos_feats, qd_j, act_frc, self.smoothed_action],
            dim=-1,
        )
        return torch.nan_to_num(raw_obs, nan=0.0, posinf=0.0, neginf=0.0)

    def get_obs(self, apply_noise: bool = True) -> torch.Tensor:
        clean = self._read_obs_clean()
        if apply_noise and self.sensor_noise > 0.0:
            self.sensor_drift.mul_(0.98).add_(
                0.05 * self.sensor_noise * torch.randn_like(clean) * self._noise_mask
            )
            white = self.sensor_noise * torch.randn_like(clean) * self._noise_mask
            clean = clean + self.sensor_drift + white
        return clean

    def compute_destructive_pain(self) -> torch.Tensor:
        """Morphology-agnostic destructive impact / joint-limit abuse signal `(N,)` >= 0."""
        bw = self._body_weight_n
        raw_touch = torch.clamp(self.sensordata[:, self._touch_idx], min=0.0)
        mult = torch.where(self._head_touch_mask, 0.75 * bw, 1.85 * bw)
        thresh = mult.unsqueeze(0) + self._resting_touch.unsqueeze(0)
        impact_pain = (3.0 * torch.clamp(raw_touch - thresh, min=0.0) / bw).sum(dim=-1)

        acc_3 = self.sensordata[:, self._acc_idx].reshape(self.num_envs, -1, 3)
        acc_mag = torch.linalg.norm(acc_3, dim=-1)
        shock_pain = (0.06 * torch.clamp(acc_mag - 60.0, min=0.0)).sum(dim=-1)

        q_j = self.qpos[:, self._j_qpos_adrs]
        qd_j = self.qvel[:, self._j_dof_adrs].abs()
        near_lim = self._jnt_limited_mask.unsqueeze(0) & (
            (q_j < (self._jnt_low + 0.03).unsqueeze(0)) | (q_j > (self._jnt_high - 0.03).unsqueeze(0))
        )
        limit_pain = (0.12 * torch.clamp(qd_j - 3.5, min=0.0) * near_lim.float()).sum(dim=-1)
        total_pain = torch.nan_to_num(impact_pain + shock_pain + limit_pain, nan=15.0, posinf=15.0, neginf=0.0)
        return torch.clamp(total_pain, 0.0, 15.0)

    def compute_normal_pain(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact GPU mirror of `BlindRobotEnv.compute_normal_pain()` -> `(contact_pain, ligament_pain)` `(N,)`."""
        raw_touch = torch.clamp(self.sensordata[:, self._touch_idx], min=0.0)
        safe_f = torch.maximum(1.15 * self._resting_touch, self._touch_f_cap).unsqueeze(0)
        contact_p = (
            self._touch_body_weight.unsqueeze(0)
            * torch.clamp(raw_touch - safe_f, min=0.0)
            / self._touch_f_cap.unsqueeze(0)
        ).sum(dim=-1)

        acc_3 = self.sensordata[:, self._acc_idx].reshape(self.num_envs, -1, 3)
        acc_mag = torch.linalg.norm(acc_3, dim=-1)
        contact_p = contact_p + (0.05 * torch.clamp(acc_mag - 50.0, min=0.0)).sum(dim=-1)

        q_j = self.qpos[:, self._j_qpos_adrs]
        qd_j = self.qvel[:, self._j_dof_adrs].abs()
        qfrc_c = self.qfrc_constraint[:, self._j_dof_adrs]
        lo = self._jnt_low.unsqueeze(0)
        hi = self._jnt_high.unsqueeze(0)
        lim_m = self._jnt_limited_mask.unsqueeze(0).float()

        at_lo = (q_j <= (lo + 0.025)).float()
        at_hi = (q_j >= (hi - 0.025)).float()
        tau_stop = at_lo * torch.clamp(qfrc_c, min=0.0) + at_hi * torch.clamp(-qfrc_c, min=0.0)
        over_rad = torch.clamp((lo - q_j) - 0.005, min=0.0) + torch.clamp((q_j - hi) - 0.005, min=0.0)
        near_l = ((q_j <= (lo + 0.03)) | (q_j >= (hi - 0.03))).float()

        lig_per_j = lim_m * (
            1.8 * torch.clamp((tau_stop / self._max_forces.unsqueeze(0)) - 1.10, min=0.0)
            + 25.0 * over_rad
            + 0.15 * near_l * torch.clamp(qd_j - 3.0, min=0.0)
        )
        lig_p = lig_per_j.sum(dim=-1)
        return (
            torch.clamp(torch.nan_to_num(contact_p, nan=25.0, posinf=25.0, neginf=0.0), 0.0, 25.0),
            torch.clamp(torch.nan_to_num(lig_p, nan=25.0, posinf=25.0, neginf=0.0), 0.0, 25.0),
        )

    def reset_all(self, q_jitter: float = 0.0) -> torch.Tensor:
        ids = torch.arange(self.num_envs, device=self.device)
        return self.reset_worlds(ids, q_jitter=q_jitter)

    def reset_worlds(self, world_ids: torch.Tensor, q_jitter: float = 0.0) -> torch.Tensor:
        n = int(world_ids.numel())
        if n == 0:
            return self.get_obs(apply_noise=False)
        q_new = self._home_qpos.unsqueeze(0).repeat(n, 1)
        if q_jitter > 0.0 and self._all_joints_limited:
            noise = torch.empty((n, self.act_dim), device=self.device).uniform_(-q_jitter, q_jitter)
            q_new[:, self._j_qpos_adrs] = torch.clamp(
                q_new[:, self._j_qpos_adrs] + noise,
                (self._jnt_low + 0.02).unsqueeze(0),
                (self._jnt_high - 0.02).unsqueeze(0),
            )
        self.qpos[world_ids] = q_new
        self.qvel[world_ids] = 0.0
        self.qacc[world_ids] = 0.0
        self.qacc_warmstart[world_ids] = 0.0
        self.sensordata[world_ids] = 0.0
        self.actuator_force[world_ids] = 0.0
        self.ctrl[world_ids] = 0.0
        self.smoothed_action[world_ids] = self._neutral_action
        self.sensor_drift[world_ids] = 0.0
        if self._forward_graph is not None:
            wp.capture_launch(self._forward_graph)
        else:
            mjw.forward(self.mjw_model, self.mjw_data)
        return self.get_obs(apply_noise=False)

    def get_snapshots(self, world_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Capture exact GPU snapshots `(qpos, qvel, smoothed_action)` for subset or all worlds."""
        if world_ids is None:
            return {
                "qpos": self.qpos.detach().clone(),
                "qvel": self.qvel.detach().clone(),
                "smoothed_action": self.smoothed_action.detach().clone(),
            }
        return {
            "qpos": self.qpos[world_ids].detach().clone(),
            "qvel": self.qvel[world_ids].detach().clone(),
            "smoothed_action": self.smoothed_action[world_ids].detach().clone(),
        }

    def branch_from_snapshots(
        self,
        world_ids: torch.Tensor,
        snap_qpos: torch.Tensor,
        snap_qvel: torch.Tensor,
        snap_act: torch.Tensor,
        q_jitter: float = 0.0,
        v_jitter: float = 0.0,
    ) -> torch.Tensor:
        """Teleport `world_ids` onto `(snap_qpos, snap_qvel, snap_act)` with optional funnel jitter."""
        n = int(world_ids.numel())
        if n == 0:
            return self.get_obs(apply_noise=False)
        qn = snap_qpos.to(self.device, dtype=torch.float32).clone()
        vn = snap_qvel.to(self.device, dtype=torch.float32).clone()
        an = snap_act.to(self.device, dtype=torch.float32).clone()

        if q_jitter > 0.0:
            j_eps = q_jitter * torch.randn((n, self.act_dim), device=self.device)
            j_vals = qn[:, self._j_qpos_adrs] + j_eps
            if self._all_joints_limited:
                j_vals = torch.clamp(
                    j_vals,
                    (self._jnt_low + 0.015).unsqueeze(0),
                    (self._jnt_high - 0.015).unsqueeze(0),
                )
            qn[:, self._j_qpos_adrs] = j_vals
        if v_jitter > 0.0:
            vn[:, self._j_dof_adrs] = vn[:, self._j_dof_adrs] + v_jitter * torch.randn(
                (n, self.act_dim), device=self.device
            )
            if self._has_freejoint:
                r0 = self._root_dof_adr
                vn[:, r0 : r0 + 6] = vn[:, r0 : r0 + 6] + (0.4 * v_jitter) * torch.randn(
                    (n, 6), device=self.device
                )

        self.qpos[world_ids] = torch.nan_to_num(qn, nan=0.0, posinf=0.0, neginf=0.0)
        self.qvel[world_ids] = torch.nan_to_num(vn, nan=0.0, posinf=0.0, neginf=0.0)
        self.qacc[world_ids] = 0.0
        self.qacc_warmstart[world_ids] = 0.0
        self.sensordata[world_ids] = 0.0
        self.actuator_force[world_ids] = 0.0
        self.smoothed_action[world_ids] = torch.clamp(torch.nan_to_num(an, nan=0.0), -1.0, 1.0)
        ctrl_vals = self._ctrl_low + 0.5 * (self.smoothed_action[world_ids] + 1.0) * (
            self._ctrl_high - self._ctrl_low
        )
        self.ctrl[world_ids.unsqueeze(1), self._act_ids.unsqueeze(0)] = ctrl_vals
        self.sensor_drift[world_ids] = 0.0
        if self._forward_graph is not None:
            wp.capture_launch(self._forward_graph)
        else:
            mjw.forward(self.mjw_model, self.mjw_data)
        bad_f = (
            ~torch.isfinite(self.qacc).all(dim=-1)
            | ~torch.isfinite(self.sensordata).all(dim=-1)
        )
        if bool(bad_f.any()):
            self.reset_worlds(torch.where(bad_f)[0])
        return self.get_obs(apply_noise=True)

    def step(
        self,
        action: torch.Tensor,
        motor_noise_override: float | None = None,
        apply_sensor_noise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance all `N` GPU worlds by `frame_skip` substeps -> `(obs, pain, nan_reset_mask)`."""
        m_noise = self.motor_noise if motor_noise_override is None else float(motor_noise_override)
        act = action.to(self.device, dtype=torch.float32)
        if m_noise > 0.0:
            act = act + m_noise * torch.randn_like(act)
        act = torch.clamp(act, -1.0, 1.0)

        alpha = self.action_smoothing
        self.smoothed_action = (1.0 - alpha) * self.smoothed_action + alpha * act
        ctrl_vals = self._ctrl_low + 0.5 * (self.smoothed_action + 1.0) * (
            self._ctrl_high - self._ctrl_low
        )
        self.ctrl[:, self._act_ids] = ctrl_vals

        if self._step_graph is not None:
            wp.capture_launch(self._step_graph)
        else:
            for _ in range(self.frame_skip):
                mjw.step(self.mjw_model, self.mjw_data)

        bad = (
            ~torch.isfinite(self.qpos).all(dim=-1)
            | ~torch.isfinite(self.qvel).all(dim=-1)
            | ~torch.isfinite(self.qacc).all(dim=-1)
            | ~torch.isfinite(self.sensordata).all(dim=-1)
            | (self.qpos.abs().max(dim=-1).values > 250.0)
            | (self.xpos[:, :, 2].abs().max(dim=-1).values > 15.0)
            | (self.qvel.abs().max(dim=-1).values > 55.0)
            | (self.qacc.abs().max(dim=-1).values > 4000.0)
        )
        if bool(bad.any()):
            bad_ids = torch.where(bad)[0]
            self.reset_worlds(bad_ids)

        pain = self.compute_destructive_pain()
        pain = torch.where(bad, torch.full_like(pain, 15.0), pain)
        obs = self.get_obs(apply_noise=apply_sensor_noise)
        return obs, pain, bad

    def get_observer_metrics(self) -> dict[str, torch.Tensor]:
        """External scientific observer metrics `(N, ...)` (NEVER visible to the agent!)."""
        top_z = self.xpos[:, self._top_body_id, 2]
        root_pos = self.xpos[:, self._root_body_id]
        root_quat = self.xquat[:, self._root_body_id]
        grav_dir = _quat_rotate_inv(root_quat, self._grav_world.expand(self.num_envs, 3))

        if self._has_freejoint:
            speed = torch.linalg.norm(
                self.qvel[:, self._root_dof_adr : self._root_dof_adr + 2], dim=-1
            )
            ang_speed = torch.linalg.norm(
                self.qvel[:, self._root_dof_adr + 3 : self._root_dof_adr + 6], dim=-1
            )
        else:
            speed = torch.zeros(self.num_envs, device=self.device)
            ang_speed = torch.zeros(self.num_envs, device=self.device)

        raw_touch = torch.clamp(self.sensordata[:, self._touch_idx], min=0.0)
        active_contacts = (raw_touch > 1.0).sum(dim=-1)

        if self._ext_body_ids:
            ext_pos = self.xpos[:, self._ext_body_ids]  # (N, E, 3)
            ext_disp = torch.linalg.norm(ext_pos - self._ext_home_xpos.unsqueeze(0), dim=-1).sum(dim=-1)
        else:
            ext_disp = torch.zeros(self.num_envs, device=self.device)

        return {
            "top_z": torch.nan_to_num(top_z, nan=0.0, posinf=0.0, neginf=0.0),
            "root_z": torch.nan_to_num(root_pos[:, 2], nan=0.0, posinf=0.0, neginf=0.0),
            "root_xy": torch.nan_to_num(root_pos[:, :2], nan=0.0, posinf=0.0, neginf=0.0),
            "grav_dir": torch.nan_to_num(grav_dir, nan=0.0, posinf=0.0, neginf=0.0),
            "speed": torch.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0),
            "ang_speed": torch.nan_to_num(ang_speed, nan=0.0, posinf=0.0, neginf=0.0),
            "active_contacts": active_contacts,
            "ext_obj_disp": torch.nan_to_num(ext_disp, nan=0.0, posinf=0.0, neginf=0.0),
        }
