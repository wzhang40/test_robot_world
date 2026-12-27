"""Gymnasium environment for the curiosity-driven wheeled rover playpen.

External reward is strictly PAIN-ONLY (<= 0.0): the rover receives zero external
reward for exploration or toy manipulation, and negative reward only when it
hurts itself (hard impacts, chassis/head collisions, tipping, or violent slams).
"""

from __future__ import annotations

from typing import Any
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from playpen import ARENA_HALF_SIZE, build_playpen_spec
from humanoid_playpen import HUMANOID_JOINTS, build_humanoid_playpen_spec


class RoverPlaypenEnv(gym.Env):
    """Wheeled pusher rover in a 3.2m x 3.2m playpen with interactive toys."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        max_steps: int = 500,
        frame_skip: int = 10,
        action_smoothing: float = 0.35,
        randomize_reset: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.action_smoothing = action_smoothing
        self.randomize_reset = randomize_reset
        self.render_mode = render_mode

        # Build & compile MuJoCo model via MjSpec
        spec = build_playpen_spec()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._home_qpos = self.data.qpos.copy()

        # Action space: [left_wheel_vel, right_wheel_vel, pusher_target_angle] in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Actuator ranges for scaling [-1, 1] -> physical ctrl
        self._ctrl_low = np.array([-12.0, -12.0, -0.45], dtype=np.float64)
        self._ctrl_high = np.array([12.0, 12.0, 0.85], dtype=np.float64)
        self._max_forces = np.array([5.5, 5.5, 4.5], dtype=np.float64)

        self._smoothed_action = np.zeros(3, dtype=np.float64)
        self._step_count = 0
        self._init_toy_pos: dict[str, np.ndarray] = {}
        self._ep_pain = 0.0
        self._ep_pain_events = 0
        self._ep_toy_interactions = 0
        self._ep_lever_max = 0.0

        # Determine observation dimension dynamically from _get_obs()
        obs0 = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs0.shape, dtype=np.float32
        )

        self._renderer: mujoco.Renderer | None = None

    def _rover_frame_xy(self, world_xy: np.ndarray) -> np.ndarray:
        """Transform a world 2D point into the rover's local horizontal frame."""
        rover_pos = self.data.body("rover").xpos[:2]
        xmat = self.data.body("rover").xmat.reshape(3, 3)
        fwd = xmat[:2, 0]
        left = xmat[:2, 1]
        delta = world_xy - rover_pos
        return np.array([np.dot(delta, fwd), np.dot(delta, left)], dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        """Build fixed-size proprioceptive + toy-state observation vector."""
        rover_pos = self.data.body("rover").xpos.copy()
        xmat = self.data.body("rover").xmat.reshape(3, 3)
        fwd_x, fwd_y = float(xmat[0, 0]), float(xmat[1, 0])
        up_z = float(xmat[2, 2])

        # Rover linear velocity in body horizontal frame
        rover_qvel = self.data.joint("rover_freejoint").qvel
        lin_vel_world = rover_qvel[:2]
        vx_local = float(np.dot(lin_vel_world, xmat[:2, 0]))
        vy_local = float(np.dot(lin_vel_world, xmat[:2, 1]))

        gyro = np.clip(self.data.sensor("rover_gyro").data.copy(), -20.0, 20.0) / 10.0
        acc = np.clip(self.data.sensor("rover_acc").data.copy() - np.array([0.0, 0.0, 9.81]), -40.0, 40.0) / 20.0

        lw_vel = float(self.data.joint("left_wheel_joint").qvel[0]) / 12.0
        rw_vel = float(self.data.joint("right_wheel_joint").qvel[0]) / 12.0
        p_pos = float(self.data.joint("pusher_joint").qpos[0])
        p_vel = float(self.data.joint("pusher_joint").qvel[0]) / 5.0

        act_frc = np.array(
            [
                self.data.actuator("left_wheel_vel").force[0],
                self.data.actuator("right_wheel_vel").force[0],
                self.data.actuator("pusher_pos").force[0],
            ],
            dtype=np.float64,
        ) / self._max_forces

        chassis_t = np.log1p(max(0.0, float(self.data.sensor("chassis_touch").data[0]))) / 5.0
        head_t = np.log1p(max(0.0, float(self.data.sensor("head_touch").data[0]))) / 5.0
        pusher_t = np.log1p(max(0.0, float(self.data.sensor("pusher_touch").data[0]))) / 5.0

        # Toy states (world normalized + rover-relative + velocity)
        toy_feats = []
        for toy_name, jnt_name in [
            ("toy_ball", "toy_ball_joint"),
            ("toy_cube", "toy_cube_joint"),
            ("toy_pillar", "toy_pillar_joint"),
        ]:
            pos = self.data.body(toy_name).xpos.copy()
            rel = self._rover_frame_xy(pos[:2]) / ARENA_HALF_SIZE
            vel = np.clip(self.data.joint(jnt_name).qvel[:2], -5.0, 5.0) / 2.0
            toy_feats.extend([pos[0] / ARENA_HALF_SIZE, pos[1] / ARENA_HALF_SIZE, rel[0], rel[1], vel[0], vel[1]])

        # Pillar uprightness (1.0 standing, ~0.0 knocked over)
        pillar_up_z = float(self.data.body("toy_pillar").xmat.reshape(3, 3)[2, 2])

        # Hinged lever state
        lever_pos = self.data.body("toy_lever").xpos[:2].copy()
        lever_rel = self._rover_frame_xy(lever_pos) / ARENA_HALF_SIZE
        lever_qpos = float(self.data.joint("toy_lever_joint").qpos[0]) / 1.6
        lever_qvel = float(np.clip(self.data.joint("toy_lever_joint").qvel[0], -10.0, 10.0)) / 5.0

        obs = np.concatenate(
            [
                np.array(
                    [
                        rover_pos[0] / ARENA_HALF_SIZE,
                        rover_pos[1] / ARENA_HALF_SIZE,
                        rover_pos[2],
                        fwd_x,
                        fwd_y,
                        up_z,
                        vx_local,
                        vy_local,
                        lw_vel,
                        rw_vel,
                        p_pos,
                        p_vel,
                        chassis_t,
                        head_t,
                        pusher_t,
                    ],
                    dtype=np.float64,
                ),
                gyro,
                acc,
                act_frc,
                self._smoothed_action,
                np.array(toy_feats, dtype=np.float64),
                np.array([pillar_up_z, lever_rel[0], lever_rel[1], lever_qpos, lever_qvel], dtype=np.float64),
            ]
        )
        return obs.astype(np.float32)

    def _compute_pain(self) -> tuple[float, bool, dict[str, float]]:
        """Compute strictly non-positive pain reward when the rover hurts itself."""
        chassis_force = float(self.data.sensor("chassis_touch").data[0])
        head_force = float(self.data.sensor("head_touch").data[0])
        pusher_force = float(self.data.sensor("pusher_touch").data[0])

        acc_dev = float(
            np.linalg.norm(self.data.sensor("rover_acc").data - np.array([0.0, 0.0, 9.81]))
        )
        up_z = float(self.data.body("rover").xmat.reshape(3, 3)[2, 2])

        # 1. Hard chassis collision (gentle bumps < 30N are painless)
        pain_chassis = 0.025 * max(0.0, chassis_force - 30.0)
        # 2. Fragile head dome impact
        pain_head = 0.25 * max(0.0, head_force - 1.5)
        # 3. Violent pusher slam (pushing toys is typically 1-35N, slamming walls is >55N)
        pain_pusher = 0.015 * max(0.0, pusher_force - 55.0)
        # 4. High-G shock/jolt (> 4.5 G excludes normal driving / gentle toy taps)
        pain_jolt = 0.015 * max(0.0, acc_dev - 45.0)
        # 5. Tipping over
        pain_tip = 1.5 * max(0.0, 0.78 - up_z)
        # 6. Pusher joint-limit slam
        p_pos = float(self.data.joint("pusher_joint").qpos[0])
        p_vel = abs(float(self.data.joint("pusher_joint").qvel[0]))
        near_limit = (p_pos < -0.42) or (p_pos > 0.82)
        pain_limit = 0.08 * max(0.0, p_vel - 1.2) if near_limit else 0.0

        # 7. Sustained over-torque (motor strain)
        act_ratio = np.abs(
            np.array(
                [
                    self.data.actuator("left_wheel_vel").force[0],
                    self.data.actuator("right_wheel_vel").force[0],
                    self.data.actuator("pusher_pos").force[0],
                ]
            )
            / self._max_forces
        )
        pain_torque = 0.05 * float(np.sum(np.maximum(0.0, act_ratio - 0.92)))

        # Flip termination if upside-down
        flipped = up_z < 0.25
        pain_flip = 5.0 if flipped else 0.0

        total_pain = float(
            np.clip(
                pain_chassis + pain_head + pain_pusher + pain_jolt + pain_tip + pain_limit + pain_torque + pain_flip,
                0.0,
                10.0,
            )
        )
        breakdown = {
            "pain_chassis": pain_chassis,
            "pain_head": pain_head,
            "pain_pusher": pain_pusher,
            "pain_jolt": pain_jolt,
            "pain_tip": pain_tip,
            "pain_limit": pain_limit,
            "pain_torque": pain_torque,
            "pain_flip": pain_flip,
        }
        return -total_pain, flipped, breakdown

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._home_qpos
        self.data.qvel[:] = 0.0

        if self.randomize_reset:
            # Randomize rover yaw and slight position jitter near center
            yaw = float(self.np_random.uniform(-np.pi, np.pi))
            quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 0.0, 1.0]), yaw)
            rover_qpos = self.data.joint("rover_freejoint").qpos
            rover_qpos[0] = float(self.np_random.uniform(-0.20, 0.20))
            rover_qpos[1] = float(self.np_random.uniform(-0.20, 0.20))
            rover_qpos[3:7] = quat

            # Slightly jitter free toy XY positions within their quadrants
            for jnt_name in ("toy_ball_joint", "toy_cube_joint", "toy_pillar_joint"):
                jq = self.data.joint(jnt_name).qpos
                jq[0] += float(self.np_random.uniform(-0.22, 0.22))
                jq[1] += float(self.np_random.uniform(-0.22, 0.22))

        mujoco.mj_forward(self.model, self.data)

        self._smoothed_action = np.zeros(3, dtype=np.float64)
        self._step_count = 0
        self._ep_pain = 0.0
        self._ep_pain_events = 0
        self._ep_toy_interactions = 0
        self._ep_lever_max = 0.0
        self._init_toy_pos = {
            name: self.data.body(name).xpos[:2].copy()
            for name in ("toy_ball", "toy_cube", "toy_pillar")
        }

        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        alpha = self.action_smoothing
        self._smoothed_action = (1.0 - alpha) * self._smoothed_action + alpha * action

        # Map [-1, 1] -> physical actuator ranges
        ctrl = self._ctrl_low + 0.5 * (self._smoothed_action + 1.0) * (
            self._ctrl_high - self._ctrl_low
        )
        self.data.actuator("left_wheel_vel").ctrl = ctrl[0]
        self.data.actuator("right_wheel_vel").ctrl = ctrl[1]
        self.data.actuator("pusher_pos").ctrl = ctrl[2]

        # Step physics and track peak pain across substeps so brief impacts aren't missed
        worst_pain_reward = 0.0
        flipped = False
        worst_breakdown: dict[str, float] = {}
        toy_touched = False

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            r_pain, is_flipped, breakdown = self._compute_pain()
            if r_pain < worst_pain_reward:
                worst_pain_reward = r_pain
                worst_breakdown = breakdown
            if is_flipped:
                flipped = True
                break
            if float(self.data.sensor("pusher_touch").data[0]) > 0.5:
                toy_touched = True

        self._step_count += 1
        self._ep_pain += -worst_pain_reward
        if worst_pain_reward < -0.05:
            self._ep_pain_events += 1

        # Track toy interactions
        any_toy_moving = any(
            float(np.linalg.norm(self.data.joint(j).qvel[:2])) > 0.08
            for j in ("toy_ball_joint", "toy_cube_joint", "toy_pillar_joint")
        )
        lever_angle = abs(float(self.data.joint("toy_lever_joint").qpos[0]))
        self._ep_lever_max = max(self._ep_lever_max, lever_angle)
        if toy_touched or any_toy_moving or lever_angle > 0.08:
            self._ep_toy_interactions += 1

        terminated = flipped
        truncated = self._step_count >= self.max_steps

        info: dict[str, Any] = {
            "pain": -worst_pain_reward,
            "rover_xy": self.data.body("rover").xpos[:2].copy(),
            "qpos": self.data.qpos.astype(np.float32).copy(),
            "flipped": flipped,
            **worst_breakdown,
        }
        if terminated or truncated:
            ball_disp = float(np.linalg.norm(self.data.body("toy_ball").xpos[:2] - self._init_toy_pos["toy_ball"]))
            cube_disp = float(np.linalg.norm(self.data.body("toy_cube").xpos[:2] - self._init_toy_pos["toy_cube"]))
            pillar_disp = float(np.linalg.norm(self.data.body("toy_pillar").xpos[:2] - self._init_toy_pos["toy_pillar"]))
            pillar_tipped = float(self.data.body("toy_pillar").xmat.reshape(3, 3)[2, 2] < 0.5)
            info["episode_metrics"] = {
                "ep_pain": self._ep_pain,
                "ep_pain_events": self._ep_pain_events,
                "ep_toy_interactions": self._ep_toy_interactions,
                "ball_disp": ball_disp,
                "cube_disp": cube_disp,
                "pillar_disp": pillar_disp,
                "pillar_tipped": pillar_tipped,
                "lever_max_angle": self._ep_lever_max,
                "ep_len": self._step_count,
            }

        return self._get_obs(), worst_pain_reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="overview")
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class HumanoidPlaypenEnv(gym.Env):
    """16-DOF humanoid in the 3.2m x 3.2m toy playpen with pain-only external reward."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        max_steps: int = 500,
        frame_skip: int = 10,
        action_smoothing: float = 0.35,
        randomize_reset: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.action_smoothing = action_smoothing
        self.randomize_reset = randomize_reset
        self.render_mode = render_mode

        spec = build_humanoid_playpen_spec()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._home_qpos = self.data.qpos.copy()

        self._joint_names = [j[0] for j in HUMANOID_JOINTS]
        self._act_names = [f"{j[0]}_act" for j in HUMANOID_JOINTS]
        self._ctrl_low = np.array([j[1][0] for j in HUMANOID_JOINTS], dtype=np.float64)
        self._ctrl_high = np.array([j[1][1] for j in HUMANOID_JOINTS], dtype=np.float64)
        self._max_forces = np.array([j[3] for j in HUMANOID_JOINTS], dtype=np.float64)
        self._n_act = len(HUMANOID_JOINTS)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self._n_act,), dtype=np.float32)

        self._smoothed_action = np.zeros(self._n_act, dtype=np.float64)
        self._step_count = 0
        self._init_toy_pos: dict[str, np.ndarray] = {}
        self._ep_pain = 0.0
        self._ep_pain_events = 0
        self._ep_toy_interactions = 0
        self._ep_lever_max = 0.0

        obs0 = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs0.shape, dtype=np.float32
        )
        self._renderer: mujoco.Renderer | None = None

    def _body_frame_xy(self, world_xy: np.ndarray) -> np.ndarray:
        pelvis_pos = self.data.body("pelvis").xpos[:2]
        xmat = self.data.body("pelvis").xmat.reshape(3, 3)
        fwd = xmat[:2, 0]
        left = xmat[:2, 1]
        norm_f = float(np.linalg.norm(fwd))
        norm_l = float(np.linalg.norm(left))
        fwd = fwd / norm_f if norm_f > 1e-6 else np.array([1.0, 0.0])
        left = left / norm_l if norm_l > 1e-6 else np.array([0.0, 1.0])
        delta = world_xy - pelvis_pos
        return np.array([np.dot(delta, fwd), np.dot(delta, left)], dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        pelvis_pos = self.data.body("pelvis").xpos.copy()
        pelvis_mat = self.data.body("pelvis").xmat.reshape(3, 3)
        torso_up_z = float(self.data.body("torso").xmat.reshape(3, 3)[2, 2])
        head_z = float(self.data.body("head").xpos[2])

        root_qvel = self.data.joint("root_freejoint").qvel
        lin_vel = np.clip(root_qvel[:3], -6.0, 6.0) / 3.0

        gyro = np.clip(self.data.sensor("torso_gyro").data.copy(), -20.0, 20.0) / 10.0
        acc = np.clip(self.data.sensor("torso_acc").data.copy() - np.array([0.0, 0.0, 9.81]), -60.0, 60.0) / 25.0

        # Joint angles normalized to [-1, 1], joint velocities, actuator forces
        j_pos = np.array([float(self.data.joint(n).qpos[0]) for n in self._joint_names], dtype=np.float64)
        j_pos_norm = 2.0 * (j_pos - self._ctrl_low) / (self._ctrl_high - self._ctrl_low) - 1.0
        j_vel = np.clip(
            np.array([float(self.data.joint(n).qvel[0]) for n in self._joint_names], dtype=np.float64),
            -12.0,
            12.0,
        ) / 6.0
        act_frc = np.array(
            [float(self.data.actuator(n).force[0]) for n in self._act_names], dtype=np.float64
        ) / self._max_forces

        # 6 tactile touch sensors (head, torso, left/right hands, left/right feet)
        touch = np.array(
            [
                np.log1p(max(0.0, float(self.data.sensor(s).data[0]))) / 6.0
                for s in (
                    "head_touch",
                    "torso_touch",
                    "l_hand_touch",
                    "r_hand_touch",
                    "l_foot_touch",
                    "r_foot_touch",
                )
            ],
            dtype=np.float64,
        )

        # Toy states
        toy_feats = []
        for toy_name, jnt_name in [
            ("toy_ball", "toy_ball_joint"),
            ("toy_cube", "toy_cube_joint"),
            ("toy_pillar", "toy_pillar_joint"),
        ]:
            pos = self.data.body(toy_name).xpos.copy()
            rel = self._body_frame_xy(pos[:2]) / ARENA_HALF_SIZE
            vel = np.clip(self.data.joint(jnt_name).qvel[:2], -5.0, 5.0) / 2.0
            toy_feats.extend([pos[0] / ARENA_HALF_SIZE, pos[1] / ARENA_HALF_SIZE, rel[0], rel[1], vel[0], vel[1]])

        pillar_up_z = float(self.data.body("toy_pillar").xmat.reshape(3, 3)[2, 2])
        lever_pos = self.data.body("toy_lever").xpos[:2].copy()
        lever_rel = self._body_frame_xy(lever_pos) / ARENA_HALF_SIZE
        lever_qpos = float(self.data.joint("toy_lever_joint").qpos[0]) / 1.6
        lever_qvel = float(np.clip(self.data.joint("toy_lever_joint").qvel[0], -10.0, 10.0)) / 5.0

        obs = np.concatenate(
            [
                np.array(
                    [
                        pelvis_pos[0] / ARENA_HALF_SIZE,
                        pelvis_pos[1] / ARENA_HALF_SIZE,
                        pelvis_pos[2],
                        head_z,
                        float(pelvis_mat[0, 0]),
                        float(pelvis_mat[1, 0]),
                        float(pelvis_mat[2, 2]),
                        torso_up_z,
                    ],
                    dtype=np.float64,
                ),
                lin_vel,
                gyro,
                acc,
                j_pos_norm,
                j_vel,
                act_frc,
                touch,
                self._smoothed_action,
                np.array(toy_feats, dtype=np.float64),
                np.array([pillar_up_z, lever_rel[0], lever_rel[1], lever_qpos, lever_qvel], dtype=np.float64),
            ]
        )
        return obs.astype(np.float32)

    def _compute_pain(self) -> tuple[float, dict[str, float]]:
        """Strictly non-positive pain reward: head impacts, hard slams, jolts, joint strain."""
        head_force = float(self.data.sensor("head_touch").data[0])
        torso_force = float(self.data.sensor("torso_touch").data[0])
        acc_dev = float(
            np.linalg.norm(self.data.sensor("torso_acc").data - np.array([0.0, 0.0, 9.81]))
        )

        # 1. Head contact: mild discomfort if leaning on head (>15N), sharp pain on hard slams (>60N)
        pain_head = 0.008 * max(0.0, head_force - 15.0) + 0.03 * max(0.0, head_force - 60.0)
        # 2. Hard torso slam (gentle lying/rolling is painless; hard slams >160N hurt)
        pain_torso = 0.005 * max(0.0, torso_force - 160.0)
        # 3. High-G shock
        pain_jolt = 0.012 * max(0.0, acc_dev - 50.0)

        # 4. Joint-limit slams
        pain_limit = 0.0
        for i, jname in enumerate(self._joint_names):
            q = float(self.data.joint(jname).qpos[0])
            qd = abs(float(self.data.joint(jname).qvel[0]))
            if (q < self._ctrl_low[i] + 0.04 or q > self._ctrl_high[i] - 0.04) and qd > 2.5:
                pain_limit += 0.04 * (qd - 2.5)

        # 5. Sustained over-torque
        act_ratio = np.abs(
            np.array([float(self.data.actuator(n).force[0]) for n in self._act_names])
            / self._max_forces
        )
        pain_torque = 0.02 * float(np.sum(np.maximum(0.0, act_ratio - 0.92)))

        total_pain = float(np.clip(pain_head + pain_torso + pain_jolt + pain_limit + pain_torque, 0.0, 10.0))
        breakdown = {
            "pain_head": pain_head,
            "pain_torso": pain_torso,
            "pain_jolt": pain_jolt,
            "pain_limit": pain_limit,
            "pain_torque": pain_torque,
        }
        return -total_pain, breakdown

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._home_qpos
        self.data.qvel[:] = 0.0

        if self.randomize_reset:
            yaw = float(self.np_random.uniform(-np.pi, np.pi))
            quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 0.0, 1.0]), yaw)
            root_qpos = self.data.joint("root_freejoint").qpos
            root_qpos[0] = float(self.np_random.uniform(-0.15, 0.15))
            root_qpos[1] = float(self.np_random.uniform(-0.15, 0.15))
            root_qpos[3:7] = quat

            # Small random initial limb posture jitter
            for i, jname in enumerate(self._joint_names):
                lo, hi = self._ctrl_low[i], self._ctrl_high[i]
                self.data.joint(jname).qpos[0] = float(
                    np.clip(self.np_random.uniform(-0.12, 0.12), lo + 0.02, hi - 0.02)
                )

            for jnt_name in ("toy_ball_joint", "toy_cube_joint", "toy_pillar_joint"):
                jq = self.data.joint(jnt_name).qpos
                jq[0] += float(self.np_random.uniform(-0.18, 0.18))
                jq[1] += float(self.np_random.uniform(-0.18, 0.18))

        mujoco.mj_forward(self.model, self.data)

        self._smoothed_action = np.zeros(self._n_act, dtype=np.float64)
        self._step_count = 0
        self._ep_pain = 0.0
        self._ep_pain_events = 0
        self._ep_toy_interactions = 0
        self._ep_lever_max = 0.0
        self._init_toy_pos = {
            name: self.data.body(name).xpos[:2].copy()
            for name in ("toy_ball", "toy_cube", "toy_pillar")
        }
        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        alpha = self.action_smoothing
        self._smoothed_action = (1.0 - alpha) * self._smoothed_action + alpha * action

        ctrl = self._ctrl_low + 0.5 * (self._smoothed_action + 1.0) * (
            self._ctrl_high - self._ctrl_low
        )
        for i, aname in enumerate(self._act_names):
            self.data.actuator(aname).ctrl = ctrl[i]

        worst_pain_reward = 0.0
        worst_breakdown: dict[str, float] = {}
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            r_pain, breakdown = self._compute_pain()
            if r_pain < worst_pain_reward:
                worst_pain_reward = r_pain
                worst_breakdown = breakdown

        self._step_count += 1
        self._ep_pain += -worst_pain_reward
        if worst_pain_reward < -0.05:
            self._ep_pain_events += 1

        any_toy_moving = any(
            float(np.linalg.norm(self.data.joint(j).qvel[:2])) > 0.08
            for j in ("toy_ball_joint", "toy_cube_joint", "toy_pillar_joint")
        )
        lever_angle = abs(float(self.data.joint("toy_lever_joint").qpos[0]))
        self._ep_lever_max = max(self._ep_lever_max, lever_angle)
        if any_toy_moving or lever_angle > 0.08:
            self._ep_toy_interactions += 1

        terminated = False  # Never die on falling; let it roll, crawl, stand, and play!
        truncated = self._step_count >= self.max_steps

        info: dict[str, Any] = {
            "pain": -worst_pain_reward,
            "rover_xy": self.data.body("pelvis").xpos[:2].copy(),
            "qpos": self.data.qpos.astype(np.float32).copy(),
            "head_z": float(self.data.body("head").xpos[2]),
            **worst_breakdown,
        }
        if truncated:
            ball_disp = float(np.linalg.norm(self.data.body("toy_ball").xpos[:2] - self._init_toy_pos["toy_ball"]))
            cube_disp = float(np.linalg.norm(self.data.body("toy_cube").xpos[:2] - self._init_toy_pos["toy_cube"]))
            pillar_disp = float(np.linalg.norm(self.data.body("toy_pillar").xpos[:2] - self._init_toy_pos["toy_pillar"]))
            pillar_tipped = float(self.data.body("toy_pillar").xmat.reshape(3, 3)[2, 2] < 0.5)
            info["episode_metrics"] = {
                "ep_pain": self._ep_pain,
                "ep_pain_events": self._ep_pain_events,
                "ep_toy_interactions": self._ep_toy_interactions,
                "ball_disp": ball_disp,
                "cube_disp": cube_disp,
                "pillar_disp": pillar_disp,
                "pillar_tipped": pillar_tipped,
                "lever_max_angle": self._ep_lever_max,
                "ep_len": self._step_count,
            }

        return self._get_obs(), worst_pain_reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="overview")
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class HumanoidOpenEnv(gym.Env):
    """16-DOF humanoid starting flat on its back on an infinite empty floor.

    Pure proprioception + tactile sensors, zero toys, zero walls, strictly
    pain-only external reward (resting gently on its back = 0 pain; hard slams,
    high-G shocks, joint-limit slams, or over-torque = negative reward).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        max_steps: int = 500,
        frame_skip: int = 10,
        action_smoothing: float = 0.35,
        randomize_reset: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.action_smoothing = action_smoothing
        self.randomize_reset = randomize_reset
        self.render_mode = render_mode

        spec = build_humanoid_playpen_spec(
            include_toys=False, include_walls=False, start_supine=True
        )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._home_qpos = self.data.qpos.copy()

        self._joint_names = [j[0] for j in HUMANOID_JOINTS]
        self._act_names = [f"{j[0]}_act" for j in HUMANOID_JOINTS]
        self._ctrl_low = np.array([j[1][0] for j in HUMANOID_JOINTS], dtype=np.float64)
        self._ctrl_high = np.array([j[1][1] for j in HUMANOID_JOINTS], dtype=np.float64)
        self._max_forces = np.array([j[3] for j in HUMANOID_JOINTS], dtype=np.float64)
        self._n_act = len(HUMANOID_JOINTS)
        # Action vector corresponding to straight neutral posture (q=0)
        self._neutral_action = (
            2.0 * (0.0 - self._ctrl_low) / (self._ctrl_high - self._ctrl_low) - 1.0
        )

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self._n_act,), dtype=np.float32)

        self._smoothed_action = self._neutral_action.copy()
        self._step_count = 0
        self._ep_pain = 0.0
        self._ep_pain_events = 0
        self._max_head_z = 0.0
        self._max_speed = 0.0
        self._rolled_over = False
        self._air_steps = 0

        obs0 = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs0.shape, dtype=np.float32
        )
        self._renderer: mujoco.Renderer | None = None

    def _get_obs(self) -> np.ndarray:
        pelvis_pos = self.data.body("pelvis").xpos.copy()
        pelvis_mat = self.data.body("pelvis").xmat.reshape(3, 3)
        torso_mat = self.data.body("torso").xmat.reshape(3, 3)
        head_z = float(self.data.body("head").xpos[2])

        # Gravity direction expressed in pelvis frame (tells robot which way is down)
        grav_local = pelvis_mat.T @ np.array([0.0, 0.0, -1.0])
        torso_up_z = float(torso_mat[2, 2])
        torso_front_z = float(torso_mat[2, 0])  # +1 facing sky (supine), -1 facing floor (prone)

        root_qvel = self.data.joint("root_freejoint").qvel
        lin_vel_local = pelvis_mat.T @ root_qvel[:3]
        lin_vel_scaled = np.clip(lin_vel_local, -6.0, 6.0) / 3.0

        gyro = np.clip(self.data.sensor("torso_gyro").data.copy(), -20.0, 20.0) / 10.0
        acc = np.clip(self.data.sensor("torso_acc").data.copy() - np.array([0.0, 0.0, 9.81]), -60.0, 60.0) / 25.0

        j_pos = np.array([float(self.data.joint(n).qpos[0]) for n in self._joint_names], dtype=np.float64)
        j_pos_norm = 2.0 * (j_pos - self._ctrl_low) / (self._ctrl_high - self._ctrl_low) - 1.0
        j_vel = np.clip(
            np.array([float(self.data.joint(n).qvel[0]) for n in self._joint_names], dtype=np.float64),
            -12.0,
            12.0,
        ) / 6.0
        act_frc = np.array(
            [float(self.data.actuator(n).force[0]) for n in self._act_names], dtype=np.float64
        ) / self._max_forces

        touch = np.array(
            [
                np.log1p(max(0.0, float(self.data.sensor(s).data[0]))) / 6.0
                for s in (
                    "head_touch",
                    "torso_touch",
                    "l_hand_touch",
                    "r_hand_touch",
                    "l_foot_touch",
                    "r_foot_touch",
                )
            ],
            dtype=np.float64,
        )

        obs = np.concatenate(
            [
                np.array([pelvis_pos[2], head_z, torso_up_z, torso_front_z], dtype=np.float64),
                grav_local,
                lin_vel_scaled,
                gyro,
                acc,
                j_pos_norm,
                j_vel,
                act_frc,
                touch,
                self._smoothed_action,
            ]
        )
        return obs.astype(np.float32)

    def _compute_pain(self) -> tuple[float, dict[str, float]]:
        """Pain-only reward: resting on back is painless; hard impacts/slams hurt."""
        head_force = float(self.data.sensor("head_touch").data[0])
        torso_force = float(self.data.sensor("torso_touch").data[0])
        acc_dev = float(
            np.linalg.norm(self.data.sensor("torso_acc").data - np.array([0.0, 0.0, 9.81]))
        )

        # Resting head on back is ~15-45N -> threshold 55N means gentle lying = 0 pain, head slams hurt!
        pain_head = 0.04 * max(0.0, head_force - 55.0)
        # Resting torso on back is ~50-85N -> threshold 170N means rolling/lying = 0 pain, hard slams hurt!
        pain_torso = 0.008 * max(0.0, torso_force - 170.0)
        # High-G shock
        pain_jolt = 0.015 * max(0.0, acc_dev - 50.0)

        # Joint-limit slams
        pain_limit = 0.0
        for i, jname in enumerate(self._joint_names):
            q = float(self.data.joint(jname).qpos[0])
            qd = abs(float(self.data.joint(jname).qvel[0]))
            if (q < self._ctrl_low[i] + 0.04 or q > self._ctrl_high[i] - 0.04) and qd > 2.5:
                pain_limit += 0.04 * (qd - 2.5)

        # Sustained over-torque
        act_ratio = np.abs(
            np.array([float(self.data.actuator(n).force[0]) for n in self._act_names])
            / self._max_forces
        )
        pain_torque = 0.02 * float(np.sum(np.maximum(0.0, act_ratio - 0.92)))

        total_pain = float(np.clip(pain_head + pain_torso + pain_jolt + pain_limit + pain_torque, 0.0, 10.0))
        breakdown = {
            "pain_head": pain_head,
            "pain_torso": pain_torso,
            "pain_jolt": pain_jolt,
            "pain_limit": pain_limit,
            "pain_torque": pain_torque,
        }
        return -total_pain, breakdown

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._home_qpos
        self.data.qvel[:] = 0.0

        if self.randomize_reset:
            # Random yaw around world Z while keeping supine orientation
            yaw = float(self.np_random.uniform(-np.pi, np.pi))
            q_yaw = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q_yaw, np.array([0.0, 0.0, 1.0]), yaw)
            q_supine = self._home_qpos[3:7].copy()
            q_res = np.zeros(4)
            mujoco.mju_mulQuat(q_res, q_yaw, q_supine)
            self.data.joint("root_freejoint").qpos[3:7] = q_res

            # Tiny posture jitter
            for i, jname in enumerate(self._joint_names):
                lo, hi = self._ctrl_low[i], self._ctrl_high[i]
                self.data.joint(jname).qpos[0] = float(
                    np.clip(self.np_random.uniform(-0.08, 0.08), lo + 0.02, hi - 0.02)
                )

        # Let body settle gently onto the floor for a few substeps with neutral pose
        for i, aname in enumerate(self._act_names):
            self.data.actuator(aname).ctrl = 0.0
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._smoothed_action = self._neutral_action.copy()
        self._step_count = 0
        self._ep_pain = 0.0
        self._ep_pain_events = 0
        self._max_head_z = float(self.data.body("head").xpos[2])
        self._max_speed = 0.0
        self._rolled_over = False
        self._air_steps = 0
        self._start_xy = self.data.body("pelvis").xpos[:2].copy()
        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        alpha = self.action_smoothing
        self._smoothed_action = (1.0 - alpha) * self._smoothed_action + alpha * action

        ctrl = self._ctrl_low + 0.5 * (self._smoothed_action + 1.0) * (
            self._ctrl_high - self._ctrl_low
        )
        for i, aname in enumerate(self._act_names):
            self.data.actuator(aname).ctrl = ctrl[i]

        worst_pain_reward = 0.0
        worst_breakdown: dict[str, float] = {}
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            r_pain, breakdown = self._compute_pain()
            if r_pain < worst_pain_reward:
                worst_pain_reward = r_pain
                worst_breakdown = breakdown

        self._step_count += 1
        self._ep_pain += -worst_pain_reward
        if worst_pain_reward < -0.05:
            self._ep_pain_events += 1

        # Track emergent motor milestones
        head_z = float(self.data.body("head").xpos[2])
        self._max_head_z = max(self._max_head_z, head_z)
        speed_xy = float(np.linalg.norm(self.data.joint("root_freejoint").qvel[:2]))
        self._max_speed = max(self._max_speed, speed_xy)
        torso_front_z = float(self.data.body("torso").xmat.reshape(3, 3)[2, 0])
        if torso_front_z < -0.5:  # Rolled from back (+1) onto belly (-1)
            self._rolled_over = True
        total_touch = sum(
            float(self.data.sensor(s).data[0])
            for s in ("head_touch", "torso_touch", "l_hand_touch", "r_hand_touch", "l_foot_touch", "r_foot_touch")
        )
        if total_touch < 0.5 and float(self.data.body("pelvis").xpos[2]) > 0.25:
            self._air_steps += 1

        terminated = False
        truncated = self._step_count >= self.max_steps

        pelvis_xy = self.data.body("pelvis").xpos[:2].copy()
        info: dict[str, Any] = {
            "pain": -worst_pain_reward,
            "rover_xy": pelvis_xy,
            "qpos": self.data.qpos.astype(np.float32).copy(),
            "head_z": head_z,
            **worst_breakdown,
        }
        if truncated:
            travel_dist = float(np.linalg.norm(pelvis_xy - self._start_xy))
            info["episode_metrics"] = {
                "ep_pain": self._ep_pain,
                "ep_pain_events": self._ep_pain_events,
                "max_head_z": self._max_head_z,
                "travel_dist": travel_dist,
                "max_speed": self._max_speed,
                "rolled_over": float(self._rolled_over),
                "air_steps": float(self._air_steps),
                "ep_len": self._step_count,
            }

        return self._get_obs(), worst_pain_reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="overview")
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def make_playpen_env(robot: str = "humanoid_open", **kwargs) -> gym.Env:
    if robot == "humanoid_open":
        return HumanoidOpenEnv(**kwargs)
    if robot == "humanoid":
        return HumanoidPlaypenEnv(**kwargs)
    if robot == "rover":
        return RoverPlaypenEnv(**kwargs)
    raise ValueError(f"Unknown robot '{robot}'. Expected 'humanoid_open', 'humanoid', or 'rover'.")
