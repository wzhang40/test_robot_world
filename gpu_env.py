"""MJWarp (CUDA) GPU-vectorized 16-DOF supine open-floor humanoid environment.

Runs 512-2048+ parallel humanoids 100% on GPU with zero-copy PyTorch tensors
(`wp.to_torch`), exact 86-D observation parity with CPU `HumanoidOpenEnv` (so
trained checkpoints play directly in `watch.py`), pain-only external reward,
and instant GPU per-world resets including Go-Explore Frontier Archive resets.
"""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from humanoid_playpen import HUMANOID_JOINTS, build_humanoid_playpen_spec


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) v (..., 3) by inverse of scalar-first quat q (..., 4)."""
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    # Inverse quaternion has -xyz
    t = 2.0 * torch.linalg.cross(-xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(-xyz, t, dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply scalar-first quaternions (..., 4)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_to_z_axis(q: torch.Tensor) -> torch.Tensor:
    """Return world-frame local +Z axis (3rd col of rotmat) from scalar-first quat."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
        dim=-1,
    )


def quat_to_x_axis(q: torch.Tensor) -> torch.Tensor:
    """Return world-frame local +X axis (1st col of rotmat) from scalar-first quat."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)],
        dim=-1,
    )


class HumanoidOpenGpuEnv:
    """Batched CUDA MJWarp environment for the 16-DOF supine open-floor humanoid."""

    def __init__(
        self,
        num_envs: int = 1024,
        max_steps: int = 500,
        frame_skip: int = 10,
        action_smoothing: float = 0.35,
        nconmax: int = 48,
        njmax: int = 192,
        device: str = "cuda:0",
    ) -> None:
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.action_smoothing = action_smoothing
        self.device = torch.device(device)

        spec = build_humanoid_playpen_spec(
            include_toys=False, include_walls=False, start_supine=True
        )
        self.model = spec.compile()
        cpu_data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, cpu_data)

        # Settle initial supine pose on CPU once for clean zero-penetration home state
        for i, (jname, _, _, _) in enumerate(HUMANOID_JOINTS):
            cpu_data.actuator(f"{jname}_act").ctrl = 0.0
        for _ in range(15):
            mujoco.mj_step(self.model, cpu_data)
        cpu_data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, cpu_data)
        self._home_qpos = torch.as_tensor(cpu_data.qpos.copy(), dtype=torch.float32, device=self.device)

        # Resolve named element addresses once (no hardcoded magic indices)
        self._pelvis_id = int(self.model.body("pelvis").id)
        self._torso_id = int(self.model.body("torso").id)
        self._head_id = int(self.model.body("head").id)
        self._root_qpos_adr = int(self.model.joint("root_freejoint").qposadr[0])
        self._root_dof_adr = int(self.model.joint("root_freejoint").dofadr[0])

        self._j_qpos_idx = torch.tensor(
            [int(self.model.joint(j[0]).qposadr[0]) for j in HUMANOID_JOINTS],
            dtype=torch.long,
            device=self.device,
        )
        self._j_dof_idx = torch.tensor(
            [int(self.model.joint(j[0]).dofadr[0]) for j in HUMANOID_JOINTS],
            dtype=torch.long,
            device=self.device,
        )
        self._act_idx = torch.tensor(
            [int(self.model.actuator(f"{j[0]}_act").id) for j in HUMANOID_JOINTS],
            dtype=torch.long,
            device=self.device,
        )
        self._ctrl_low = torch.tensor([j[1][0] for j in HUMANOID_JOINTS], dtype=torch.float32, device=self.device)
        self._ctrl_high = torch.tensor([j[1][1] for j in HUMANOID_JOINTS], dtype=torch.float32, device=self.device)
        self._max_forces = torch.tensor([j[3] for j in HUMANOID_JOINTS], dtype=torch.float32, device=self.device)
        self._neutral_action = 2.0 * (0.0 - self._ctrl_low) / (self._ctrl_high - self._ctrl_low) - 1.0

        # Sensor addresses
        self._acc_adr = int(self.model.sensor("torso_acc").adr[0])
        self._gyro_adr = int(self.model.sensor("torso_gyro").adr[0])
        self._touch_idx = torch.tensor(
            [
                int(self.model.sensor(s).adr[0])
                for s in (
                    "head_touch",
                    "torso_touch",
                    "l_hand_touch",
                    "r_hand_touch",
                    "l_foot_touch",
                    "r_foot_touch",
                )
            ],
            dtype=torch.long,
            device=self.device,
        )

        # Allocate MJWarp GPU model & batched data
        self.mjw_model = mjw.put_model(self.model)
        self.mjw_data = mjw.put_data(
            self.model, cpu_data, nworld=num_envs, nconmax=nconmax, njmax=njmax
        )

        # Zero-copy PyTorch views into Warp CUDA arrays
        self.qpos = wp.to_torch(self.mjw_data.qpos)
        self.qvel = wp.to_torch(self.mjw_data.qvel)
        self.xpos = wp.to_torch(self.mjw_data.xpos)
        self.xquat = wp.to_torch(self.mjw_data.xquat)
        self.sensordata = wp.to_torch(self.mjw_data.sensordata)
        self.actuator_force = wp.to_torch(self.mjw_data.actuator_force)
        self.ctrl = wp.to_torch(self.mjw_data.ctrl)

        self.obs_dim = 86
        self.act_dim = len(HUMANOID_JOINTS)
        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)

        # Per-world episode trackers on GPU
        self.smoothed_action = self._neutral_action.unsqueeze(0).repeat(num_envs, 1)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ep_pain = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.ep_pain_events = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.max_head_z = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.max_speed = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.rolled_over = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.air_steps = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.start_xy = torch.zeros(num_envs, 2, dtype=torch.float32, device=self.device)
        self.from_frontier = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        self._grav_world = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
        self._g_vec = torch.tensor([0.0, 0.0, 9.81], dtype=torch.float32, device=self.device)

        self.reset_all()

    def _get_obs(self) -> torch.Tensor:
        """Compute 86-D observation tensor (N, 86) matching CPU HumanoidOpenEnv."""
        pelvis_pos = self.xpos[:, self._pelvis_id]  # (N, 3)
        pelvis_q = self.xquat[:, self._pelvis_id]  # (N, 4)
        torso_q = self.xquat[:, self._torso_id]
        head_z = self.xpos[:, self._head_id, 2:3]  # (N, 1)

        grav_local = quat_rotate_inv(pelvis_q, self._grav_world.expand_as(pelvis_pos))
        torso_up_z = quat_to_z_axis(torso_q)[:, 2:3]
        torso_front_z = quat_to_x_axis(torso_q)[:, 2:3]

        root_vel = self.qvel[:, self._root_dof_adr : self._root_dof_adr + 3]
        lin_vel_local = torch.clamp(quat_rotate_inv(pelvis_q, root_vel), -6.0, 6.0) / 3.0

        gyro = torch.clamp(self.sensordata[:, self._gyro_adr : self._gyro_adr + 3], -20.0, 20.0) / 10.0
        acc = (
            torch.clamp(self.sensordata[:, self._acc_adr : self._acc_adr + 3] - self._g_vec, -60.0, 60.0)
            / 25.0
        )

        j_pos = self.qpos[:, self._j_qpos_idx]
        j_pos_norm = 2.0 * (j_pos - self._ctrl_low) / (self._ctrl_high - self._ctrl_low) - 1.0
        j_vel = torch.clamp(self.qvel[:, self._j_dof_idx], -12.0, 12.0) / 6.0
        act_frc = self.actuator_force[:, self._act_idx] / self._max_forces

        touch = torch.log1p(torch.clamp(self.sensordata[:, self._touch_idx], min=0.0)) / 6.0

        return torch.cat(
            [
                pelvis_pos[:, 2:3],
                head_z,
                torso_up_z,
                torso_front_z,
                grav_local,
                lin_vel_local,
                gyro,
                acc,
                j_pos_norm,
                j_vel,
                act_frc,
                touch,
                self.smoothed_action,
            ],
            dim=-1,
        )

    def _compute_pain(self) -> torch.Tensor:
        """Compute per-world non-negative pain magnitude (N,) for current physics substep."""
        touch = self.sensordata[:, self._touch_idx]
        head_f = touch[:, 0]
        torso_f = touch[:, 1]
        acc_dev = torch.linalg.norm(
            self.sensordata[:, self._acc_adr : self._acc_adr + 3] - self._g_vec, dim=-1
        )

        pain_head = 0.04 * torch.clamp(head_f - 55.0, min=0.0)
        pain_torso = 0.008 * torch.clamp(torso_f - 170.0, min=0.0)
        pain_jolt = 0.015 * torch.clamp(acc_dev - 50.0, min=0.0)

        j_pos = self.qpos[:, self._j_qpos_idx]
        j_vel = self.qvel[:, self._j_dof_idx].abs()
        near_lim = (j_pos < self._ctrl_low + 0.04) | (j_pos > self._ctrl_high - 0.04)
        pain_limit = (0.04 * torch.clamp(j_vel - 2.5, min=0.0) * near_lim.float()).sum(dim=-1)

        act_ratio = (self.actuator_force[:, self._act_idx] / self._max_forces).abs()
        pain_torque = 0.02 * torch.clamp(act_ratio - 0.92, min=0.0).sum(dim=-1)

        return torch.clamp(pain_head + pain_torso + pain_jolt + pain_limit + pain_torque, 0.0, 10.0)

    def reset_all(self) -> torch.Tensor:
        ids = torch.arange(self.num_envs, device=self.device)
        return self.reset_envs(ids)

    def reset_envs(
        self,
        env_ids: torch.Tensor,
        frontier_qpos: torch.Tensor | None = None,
        frontier_qvel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reset a subset of worlds to supine start (or to Go-Explore frontier states)."""
        n = len(env_ids)
        if n == 0:
            return self._get_obs()

        if frontier_qpos is not None:
            q_new = frontier_qpos.clone()
            # Re-center horizontal XY to origin so travel distance is measured cleanly
            q_new[:, self._root_qpos_adr : self._root_qpos_adr + 2] = 0.0
            # Tiny joint jitter around frontier for robustness
            q_new[:, self._j_qpos_idx] += torch.empty(n, self.act_dim, device=self.device).uniform_(-0.04, 0.04)
            q_new[:, self._j_qpos_idx] = torch.clamp(
                q_new[:, self._j_qpos_idx], self._ctrl_low + 0.02, self._ctrl_high - 0.02
            )
            self.qpos[env_ids] = q_new
            self.qvel[env_ids] = frontier_qvel if frontier_qvel is not None else 0.0
            j_norm = 2.0 * (q_new[:, self._j_qpos_idx] - self._ctrl_low) / (self._ctrl_high - self._ctrl_low) - 1.0
            self.smoothed_action[env_ids] = j_norm
            self.from_frontier[env_ids] = True
        else:
            q_new = self._home_qpos.unsqueeze(0).repeat(n, 1)
            # Random yaw around world Z while keeping supine orientation
            yaw = torch.empty(n, device=self.device).uniform_(-np.pi, np.pi)
            q_yaw = torch.zeros(n, 4, device=self.device)
            q_yaw[:, 0] = torch.cos(0.5 * yaw)
            q_yaw[:, 3] = torch.sin(0.5 * yaw)
            q_supine = self._home_qpos[self._root_qpos_adr + 3 : self._root_qpos_adr + 7].unsqueeze(0).expand(n, 4)
            q_new[:, self._root_qpos_adr + 3 : self._root_qpos_adr + 7] = quat_mul(q_yaw, q_supine)
            q_new[:, self._j_qpos_idx] += torch.empty(n, self.act_dim, device=self.device).uniform_(-0.08, 0.08)
            q_new[:, self._j_qpos_idx] = torch.clamp(
                q_new[:, self._j_qpos_idx], self._ctrl_low + 0.02, self._ctrl_high - 0.02
            )
            self.qpos[env_ids] = q_new
            self.qvel[env_ids] = 0.0
            self.smoothed_action[env_ids] = self._neutral_action
            self.from_frontier[env_ids] = False

        # Recompute forward kinematics & sensors on GPU
        mjw.forward(self.mjw_model, self.mjw_data)

        self.step_count[env_ids] = 0
        self.ep_pain[env_ids] = 0.0
        self.ep_pain_events[env_ids] = 0.0
        self.max_head_z[env_ids] = self.xpos[env_ids, self._head_id, 2]
        self.max_speed[env_ids] = 0.0
        self.rolled_over[env_ids] = 0.0
        self.air_steps[env_ids] = 0.0
        self.start_xy[env_ids] = self.xpos[env_ids, self._pelvis_id, :2]
        return self._get_obs()

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step all N GPU humanoids by frame_skip physics substeps."""
        act = torch.clamp(action, -1.0, 1.0)
        a = self.action_smoothing
        self.smoothed_action = (1.0 - a) * self.smoothed_action + a * act

        ctrl_vals = self._ctrl_low + 0.5 * (self.smoothed_action + 1.0) * (self._ctrl_high - self._ctrl_low)
        self.ctrl[:, self._act_idx] = ctrl_vals

        worst_pain = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for _ in range(self.frame_skip):
            mjw.step(self.mjw_model, self.mjw_data)
            p = self._compute_pain()
            worst_pain = torch.maximum(worst_pain, p)

        # Guard against rare float32 NaN/explosion in individual worlds
        bad = ~torch.isfinite(self.qpos).all(dim=-1) | ~torch.isfinite(self.qvel).all(dim=-1)
        if bad.any():
            bad_ids = torch.where(bad)[0]
            self.reset_envs(bad_ids)
            worst_pain[bad_ids] = 0.0

        self.step_count += 1
        self.ep_pain += worst_pain
        self.ep_pain_events += (worst_pain > 0.05).float()

        head_z = self.xpos[:, self._head_id, 2]
        self.max_head_z = torch.maximum(self.max_head_z, head_z)
        speed_xy = torch.linalg.norm(self.qvel[:, self._root_dof_adr : self._root_dof_adr + 2], dim=-1)
        self.max_speed = torch.maximum(self.max_speed, speed_xy)
        torso_front_z = quat_to_x_axis(self.xquat[:, self._torso_id])[:, 2]
        self.rolled_over = torch.maximum(self.rolled_over, (torso_front_z < -0.5).float())
        total_touch = self.sensordata[:, self._touch_idx].sum(dim=-1)
        in_air = (total_touch < 0.5) & (self.xpos[:, self._pelvis_id, 2] > 0.25)
        self.air_steps += in_air.float()

        done = self.step_count >= self.max_steps
        obs = self._get_obs()
        pelvis_xy = self.xpos[:, self._pelvis_id, :2]
        travel_dist = torch.linalg.norm(pelvis_xy - self.start_xy, dim=-1)

        info = {
            "pain": worst_pain,
            "head_z": head_z,
            "pelvis_xy": pelvis_xy,
            "travel_dist": travel_dist,
            "ep_pain": self.ep_pain.clone(),
            "max_head_z": self.max_head_z.clone(),
            "max_speed": self.max_speed.clone(),
            "rolled_over": self.rolled_over.clone(),
            "air_steps": self.air_steps.clone(),
            "from_frontier": self.from_frontier.clone(),
        }
        return obs, -worst_pain, done, info
