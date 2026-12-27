"""General morphology- and world-agnostic blind robot environment (`BlindRobotEnv`).

The agent has ZERO privileged world coordinates (no x/y/z GPS, no head_z altimeter,
no external object coordinates). It senses ONLY:
  1. Vestibular / IMU: 3-axis accelerometers (proper acceleration = linear_acc - gravity
     in body frame, naturally sensing tilt/up-direction and freefall) + 3-axis gyroscopes.
  2. Tactile skin: full-body touch sensors automatically injected onto every rigid body
     link in the robot's kinematic tree (both contact gate tanh(f/5) and log1p(f)/5).
  3. Proprioception: normalized joint angles, joint velocities, actuator effort, and
     previous smoothed motor command.

Supports configurable `--sensor-noise` (Gaussian + slow random-walk drift) and reports
physical destructive-strain `pain` plus external observer-only metrics (never visible
to the agent) for human evaluation and recording interesting movements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from configs.envs.humanoid_playpen import build_humanoid_playpen_spec
from configs.envs.playpen import build_playpen_spec
from configs.envs.snake_playpen import build_snake_playpen_spec


def _geom_local_aabb(geom: Any) -> tuple[np.ndarray, np.ndarray]:
    """Compute conservative local AABB (min_xyz, max_xyz) for an mjsGeom."""
    gtype = geom.type
    size = np.asarray(geom.size, dtype=np.float64)
    fromto = np.asarray(geom.fromto, dtype=np.float64)
    has_fromto = not np.all(np.isnan(fromto)) and np.linalg.norm(fromto[3:6] - fromto[0:3]) > 1e-6

    if has_fromto and gtype in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        p1, p2 = fromto[0:3], fromto[3:6]
        r = float(size[0])
        lo = np.minimum(p1, p2) - r
        hi = np.maximum(p1, p2) + r
        return lo, hi

    pos = np.asarray(geom.pos, dtype=np.float64)
    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        r = float(size[0])
        half = np.array([r, r, r])
    elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
        half = size[0:3].copy()
    elif gtype in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        r, h = float(size[0]), float(size[1])
        # Conservative bounding cube independent of local geom rotation
        m = max(r, h + r)
        half = np.array([m, m, m])
    elif gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        half = size[0:3].copy()
    else:
        r = float(np.max(size)) if len(size) > 0 else 0.05
        half = np.array([r, r, r])
    return pos - half, pos + half


def inject_full_body_sensors(spec: mujoco.MjSpec, root_body_name: str | None = None) -> dict[str, list[str]]:
    """Automatically equip any robot subtree in `spec` with full-body tactile skin & root IMU.

    Returns dict of sensor names: {'acc': [...], 'gyro': [...], 'touch': [...]}.
    """
    root_body = (
        spec.body(root_body_name)
        if root_body_name is not None
        else spec.worldbody.first_body()
    )
    if root_body is None:
        raise ValueError("MjSpec has no robot body under worldbody.")

    # Collect all bodies in the robot's kinematic subtree
    robot_bodies: list[Any] = []

    def _walk(b: Any) -> None:
        robot_bodies.append(b)
        child = b.first_body()
        while child is not None:
            _walk(child)
            child = b.next_body(child)

    _walk(root_body)
    robot_body_names = {b.name for b in robot_bodies}

    # Map existing sites -> parent body name so we can find existing robot sensors
    site_to_body: dict[str, str] = {}
    for b in robot_bodies:
        s = b.first_site()
        while s is not None:
            site_to_body[s.name] = b.name
            s = b.next_site(s)

    existing_sensor_names = {s.name for s in spec.sensors}
    acc_names: list[str] = []
    gyro_names: list[str] = []
    touch_names: list[str] = []

    for s in spec.sensors:
        parent_b = site_to_body.get(s.objname)
        if parent_b not in robot_body_names:
            continue
        if s.type == mujoco.mjtSensor.mjSENS_ACCELEROMETER:
            acc_names.append(s.name)
        elif s.type == mujoco.mjtSensor.mjSENS_GYRO:
            gyro_names.append(s.name)
        elif s.type == mujoco.mjtSensor.mjSENS_TOUCH:
            touch_names.append(s.name)

    # Ensure root body also has a 6-axis IMU so every robot has root vestibular sensing
    root_imu_site = f"auto_imu_{root_body.name}"
    if root_imu_site not in site_to_body:
        root_body.add_site(name=root_imu_site, pos=[0.0, 0.0, 0.0], size=[0.012], rgba=[1, 1, 0, 0.0])
        site_to_body[root_imu_site] = root_body.name

    root_acc_name = f"auto_acc_{root_body.name}"
    if root_acc_name not in existing_sensor_names:
        spec.add_sensor(
            name=root_acc_name,
            type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=root_imu_site,
        )
        acc_names.insert(0, root_acc_name)

    root_gyro_name = f"auto_gyro_{root_body.name}"
    if root_gyro_name not in existing_sensor_names:
        spec.add_sensor(
            name=root_gyro_name,
            type=mujoco.mjtObj.mjOBJ_SITE if False else mujoco.mjtSensor.mjSENS_GYRO,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=root_imu_site,
        )
        gyro_names.insert(0, root_gyro_name)

    # Inject an encompassing tactile skin touch sensor on every robot link with collision geoms
    for b in robot_bodies:
        col_aabbs: list[tuple[np.ndarray, np.ndarray]] = []
        g = b.first_geom()
        while g is not None:
            if g.contype != 0 or g.conaffinity != 0:
                col_aabbs.append(_geom_local_aabb(g))
            g = b.next_geom(g)
        if not col_aabbs:
            continue

        skin_sensor_name = f"skin_touch_{b.name}"
        if skin_sensor_name in existing_sensor_names:
            if skin_sensor_name not in touch_names:
                touch_names.append(skin_sensor_name)
            continue

        lo = np.min([ab[0] for ab in col_aabbs], axis=0) - 0.015
        hi = np.max([ab[1] for ab in col_aabbs], axis=0) + 0.015
        center = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo), 0.015)

        site_name = f"skin_site_{b.name}"
        b.add_site(
            name=site_name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=center.tolist(),
            size=half.tolist(),
            rgba=[0.2, 0.9, 0.5, 0.0],
        )
        spec.add_sensor(
            name=skin_sensor_name,
            type=mujoco.mjtSensor.mjSENS_TOUCH,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=site_name,
        )
        touch_names.append(skin_sensor_name)

    return {"acc": acc_names, "gyro": gyro_names, "touch": touch_names}


class BlindRobotEnv(gym.Env):
    """100% blind, egocentric sensorimotor environment for any articulated MuJoCo robot."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        robot: str = "humanoid_open",
        max_steps: int = 400,
        frame_skip: int = 10,
        action_smoothing: float = 0.35,
        sensor_noise: float = 0.0,
        randomize_reset: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.robot = robot
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.action_smoothing = action_smoothing
        self.sensor_noise = float(sensor_noise)
        self.randomize_reset = randomize_reset
        self.render_mode = render_mode

        if robot == "humanoid_open":
            spec = build_humanoid_playpen_spec(
                include_toys=False, include_walls=False, start_supine=True
            )
            root_name = "pelvis"
        elif robot == "humanoid_neck":
            spec = build_humanoid_playpen_spec(
                include_toys=False, include_walls=False, start_supine=True, weak_neck=True
            )
            root_name = "pelvis"
        elif robot == "humanoid":
            spec = build_humanoid_playpen_spec(
                include_toys=True, include_walls=True, start_supine=True
            )
            root_name = "pelvis"
        elif robot == "rover":
            spec = build_playpen_spec()
            root_name = "rover"
        elif robot == "snake":
            spec = build_snake_playpen_spec(include_walls=False)
            root_name = "snake_head"
        elif Path(str(robot)).is_file() or str(robot).endswith(".xml"):
            raw_p = Path(str(robot))
            repo_root = Path(__file__).resolve().parent.parent
            candidates = [
                raw_p,
                repo_root / raw_p,
                repo_root / "configs" / "robots" / raw_p.name,
            ]
            xml_path = next((c for c in candidates if c.is_file()), None)
            if xml_path is None:
                raise FileNotFoundError(f"Custom robot XML file not found: {robot} (checked configs/robots/)")
            spec = mujoco.MjSpec.from_file(str(xml_path))
            # Auto-name any unnamed bodies, geoms, joints, or actuators so arbitrary third-party MJCFs work out of the box!
            bi_cnt, gi_cnt, ji_cnt = [0], [0], [0]

            def _ensure_names(b: Any) -> bool:
                if not b.name:
                    b.name = f"auto_body_{bi_cnt[0]}"
                bi_cnt[0] += 1
                g = b.first_geom()
                while g is not None:
                    if not g.name:
                        g.name = f"auto_geom_{gi_cnt[0]}"
                    gi_cnt[0] += 1
                    g = b.next_geom(g)
                has_j = False
                j = b.first_joint()
                while j is not None:
                    has_j = True
                    if not j.name:
                        j.name = f"auto_jnt_{ji_cnt[0]}"
                    ji_cnt[0] += 1
                    j = b.next_joint(j)
                ch = b.first_body()
                while ch is not None:
                    if _ensure_names(ch):
                        has_j = True
                    ch = b.next_body(ch)
                return has_j

            cand_root: str | None = None
            first_wb_body: str | None = None
            wbc = spec.worldbody.first_body()
            while wbc is not None:
                has_j_sub = _ensure_names(wbc)
                if first_wb_body is None:
                    first_wb_body = wbc.name
                if cand_root is None and has_j_sub:
                    cand_root = wbc.name
                wbc = spec.worldbody.next_body(wbc)
            if cand_root is None and first_wb_body is None:
                raise ValueError(f"Custom XML '{xml_path}' has no body under <worldbody>.")
            root_name = cand_root or first_wb_body  # type: ignore[assignment]

            for ai, act_s in enumerate(spec.actuators):
                if not act_s.name:
                    act_s.name = f"auto_act_{ai}"

            # If worldbody has no static collision floor AND gravity is non-zero, add a clean default ground plane!
            has_world_geom = False
            wg = spec.worldbody.first_geom()
            while wg is not None:
                if int(wg.contype) != 0 or int(wg.conaffinity) != 0:
                    has_world_geom = True
                    break
                wg = spec.worldbody.next_geom(wg)
            grav_vec = np.asarray(spec.option.gravity, dtype=np.float64)
            if (not has_world_geom) and float(np.linalg.norm(grav_vec)) > 1e-4:
                spec.worldbody.add_geom(
                    name="auto_floor",
                    type=mujoco.mjtGeom.mjGEOM_PLANE,
                    size=[40.0, 40.0, 0.1],
                    rgba=[0.22, 0.25, 0.30, 1.0],
                )
        else:
            raise ValueError(f"Unknown robot '{robot}'. Pass a built-in name or path to any MuJoCo .xml file.")

        self._root_name = root_name
        self._sensor_groups = inject_full_body_sensors(spec, root_body_name=root_name)

        # Auto-discover non-robot dynamic external world bodies (for external scientific observer only!)
        robot_sub: set[str] = set()

        def _collect_sub(b: Any) -> None:
            robot_sub.add(b.name)
            ch = b.first_body()
            while ch is not None:
                _collect_sub(ch)
                ch = b.next_body(ch)

        _collect_sub(spec.body(root_name))
        ext_bodies: list[str] = []

        def _collect_ext(b: Any) -> None:
            if b.name not in robot_sub:
                if b.first_joint() is not None:
                    ext_bodies.append(b.name)
                ch = b.first_body()
                while ch is not None:
                    _collect_ext(ch)
                    ch = b.next_body(ch)

        wb_child = spec.worldbody.first_body()
        while wb_child is not None:
            _collect_ext(wb_child)
            wb_child = spec.worldbody.next_body(wb_child)
        self._external_body_names = sorted(ext_bodies)

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # Auto-discover actuated joints & actuator ranges via named spec elements (morphology-agnostic)
        self._act_names: list[str] = []
        self._joint_names: list[str] = []
        ctrl_low, ctrl_high, max_forces = [], [], []
        is_limited_joint: list[bool] = []
        jnt_low, jnt_high = [], []

        for act_spec in spec.actuators:
            aname = act_spec.name
            jname = act_spec.target
            self._act_names.append(aname)
            self._joint_names.append(jname)
            cr = np.asarray(self.model.actuator(aname).ctrlrange, dtype=np.float64)
            if abs(float(cr[1]) - float(cr[0])) < 1e-6:
                cr = np.array([-1.0, 1.0], dtype=np.float64)
            fr = np.asarray(self.model.actuator(aname).forcerange, dtype=np.float64)
            f_max = float(np.max(np.abs(fr)))
            if f_max < 1e-6:
                gear_mag = max(1.0, float(np.max(np.abs(self.model.actuator(aname).gear))))
                f_max = gear_mag * max(1.0, float(np.max(np.abs(cr))))
            ctrl_low.append(float(cr[0]))
            ctrl_high.append(float(cr[1]))
            max_forces.append(max(1e-3, f_max))

            j_lim = bool(self.model.joint(jname).limited[0])
            jr = np.asarray(self.model.joint(jname).range, dtype=np.float64)
            is_limited_joint.append(j_lim)
            jnt_low.append(float(jr[0]) if j_lim else -np.pi)
            jnt_high.append(float(jr[1]) if j_lim else np.pi)

        self._n_act = len(self._act_names)
        self._ctrl_low = np.array(ctrl_low, dtype=np.float64)
        self._ctrl_high = np.array(ctrl_high, dtype=np.float64)
        self._max_forces = np.array(max_forces, dtype=np.float64)
        self._jnt_limited = np.array(is_limited_joint, dtype=bool)
        self._jnt_low = np.array(jnt_low, dtype=np.float64)
        self._jnt_high = np.array(jnt_high, dtype=np.float64)

        # Action vector corresponding to zero control / neutral joint pose
        self._neutral_action = np.clip(
            2.0 * (0.0 - self._ctrl_low) / np.maximum(self._ctrl_high - self._ctrl_low, 1e-6) - 1.0,
            -1.0,
            1.0,
        )

        # Settle initial resting pose cleanly onto floor (150 substeps = 0.60s so bounce transients decay!)
        for i, aname in enumerate(self._act_names):
            self.data.actuator(aname).ctrl = 0.0
        for _ in range(150):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._home_qpos = self.data.qpos.copy()
        self._ext_home_xpos = {
            bn: self.data.body(bn).xpos.copy() for bn in self._external_body_names
        }
        self._ext_home_xmat = {
            bn: self.data.body(bn).xmat.reshape(3, 3).copy() for bn in self._external_body_names
        }

        # Measure baseline resting touch load per skin sensor so resting weight != destructive pain
        self._resting_touch = np.array(
            [max(0.0, float(self.data.sensor(s).data[0])) for s in self._sensor_groups["touch"]],
            dtype=np.float64,
        )
        # Total robot weight in Newtons (true local gravitational weight M*||g||, or actuator force scale in 0-g!)
        total_mass = float(np.sum(self.model.body_mass[1:]))
        g_mag_opt = float(np.linalg.norm(self.model.opt.gravity))
        act_f_ref = 0.25 * float(np.sum(self._max_forces)) if len(self._max_forces) > 0 else 25.0
        self._body_weight_n = max(10.0, total_mass * g_mag_opt if g_mag_opt > 0.05 else act_f_ref)

        # Universal Newtonian structural load capacity `F_cap = 2.0 * tau_joint / r_lever` per touch sensor (0 body-name hacks!)
        touch_f_cap: list[float] = []
        touch_bids: list[int] = []
        root_bid_m = int(self.model.body(root_name).id)
        max_tau_all = float(np.max(self._max_forces)) if len(self._max_forces) > 0 else 30.0
        for sname in self._sensor_groups["touch"]:
            sid = int(self.model.sensor(sname).id)
            site_id = int(self.model.sensor_objid[sid])
            bid = int(self.model.site_bodyid[site_id])
            touch_bids.append(bid)
            cur_b = bid
            b_taus: list[float] = []
            while cur_b > 0 and not b_taus:
                b_taus = [
                    float(self._max_forces[k])
                    for k, jn in enumerate(self._joint_names)
                    if int(self.model.joint(jn).bodyid[0]) == cur_b
                ]
                if not b_taus:
                    if cur_b == root_bid_m:
                        b_taus = [max_tau_all]
                        break
                    cur_b = int(self.model.body_parentid[cur_b])
            tau_sup = max(b_taus) if b_taus else max_tau_all
            r_lev = 0.06
            for gid in range(self.model.ngeom):
                if int(self.model.geom_bodyid[gid]) == bid and (
                    int(self.model.geom_contype[gid]) != 0 or int(self.model.geom_conaffinity[gid]) != 0
                ):
                    d_tip = float(np.linalg.norm(self.model.geom_pos[gid])) + float(self.model.geom_rbound[gid])
                    r_lev = max(r_lev, d_tip)
            touch_f_cap.append(max(15.0, 2.0 * tau_sup / r_lev))
        self._touch_f_cap = np.array(touch_f_cap, dtype=np.float64)
        # Weight each touch sensor by `1 / count(body)` so bodies with multiple overlapping touch sites aren't double-counted
        self._touch_body_weight = np.array(
            [1.0 / max(1, touch_bids.count(b)) for b in touch_bids], dtype=np.float64
        )

        # Find freejoint on root body if present (for yaw randomization & observer speed tracking)
        root_spec = spec.body(root_name)
        fj = root_spec.first_joint()
        self._root_freejoint_name: str | None = None
        while fj is not None:
            if fj.type == mujoco.mjtJoint.mjJNT_FREE:
                self._root_freejoint_name = fj.name
                break
            fj = root_spec.next_joint(fj)

        # Highest-placed body in standing/model tree (for observer height logging only)
        self._top_body_name = "head" if any(b.name == "head" for b in spec.bodies) else root_name

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self._n_act,), dtype=np.float32)
        self._smoothed_action = self._neutral_action.copy()
        self._sensor_drift: np.ndarray | None = None

        # Build clean observation & record modality slices
        imu_v, touch_v, proprio_v = self._read_modalities_clean()
        d1, d2, d3 = len(imu_v), len(touch_v), len(proprio_v)
        self.modality_slices: dict[str, slice] = {
            "vestibular": slice(0, d1),
            "tactile": slice(d1, d1 + d2),
            "proprio": slice(d1 + d2, d1 + d2 + d3),
        }
        self.obs_dim = d1 + d2 + d3
        self._sensor_drift = np.zeros(self.obs_dim, dtype=np.float64)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self._step_count = 0
        self._ep_pain = 0.0
        self._ep_peak_pain = 0.0
        self._max_top_z = 0.0
        self._max_speed = 0.0
        self._rolled_over = False
        self._air_steps = 0
        self._start_xy = np.zeros(2, dtype=np.float64)
        self._init_grav_dir = np.zeros(3, dtype=np.float64)
        self._max_rot_change = 0.0
        self._renderer: mujoco.Renderer | None = None

    def _read_modalities_clean(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read clean egocentric [vestibular, tactile, proprio] vectors (zero GPS!)."""
        # 1. Vestibular: raw proper acceleration (/ 15.0, so 1g = 0.65) + angular velocity (/ 10.0)
        imu_parts = []
        for sname in self._sensor_groups["acc"]:
            acc = np.clip(self.data.sensor(sname).data.copy(), -80.0, 80.0) / 15.0
            imu_parts.append(acc)
        for sname in self._sensor_groups["gyro"]:
            gyro = np.clip(self.data.sensor(sname).data.copy(), -25.0, 25.0) / 10.0
            imu_parts.append(gyro)
        vestibular = np.concatenate(imu_parts, dtype=np.float64)

        # 2. Full-body tactile skin: contact gate tanh(f / 5N) + load intensity log1p(f) / 5
        raw_touch = np.array(
            [max(0.0, float(self.data.sensor(s).data[0])) for s in self._sensor_groups["touch"]],
            dtype=np.float64,
        )
        contact_gate = np.tanh(raw_touch / 5.0)
        contact_load = np.log1p(raw_touch) / 5.0
        tactile = np.concatenate([contact_gate, contact_load], dtype=np.float64)

        # 3. Proprioception: joint angle (sin/cos for unbounded wheels, [-1,1] for limited), vel, force, prev action
        j_pos_feats = []
        j_vels = []
        for i, jname in enumerate(self._joint_names):
            q = float(self.data.joint(jname).qpos[0])
            qd = float(np.clip(self.data.joint(jname).qvel[0], -15.0, 15.0)) / 7.5
            j_vels.append(qd)
            if self._jnt_limited[i]:
                qn = 2.0 * (q - self._jnt_low[i]) / max(self._jnt_high[i] - self._jnt_low[i], 1e-6) - 1.0
                j_pos_feats.append(np.clip(qn, -1.5, 1.5))
            else:
                j_pos_feats.extend([np.sin(q), np.cos(q)])

        act_frc = np.array(
            [float(self.data.actuator(n).force[0]) for n in self._act_names],
            dtype=np.float64,
        ) / self._max_forces

        proprio = np.concatenate(
            [
                np.array(j_pos_feats, dtype=np.float64),
                np.array(j_vels, dtype=np.float64),
                np.clip(act_frc, -1.5, 1.5),
                self._smoothed_action,
            ],
            dtype=np.float64,
        )
        return vestibular, tactile, proprio

    def _get_obs(self) -> np.ndarray:
        vest, tact, prop = self._read_modalities_clean()
        clean = np.concatenate([vest, tact, prop], dtype=np.float64)
        if self.sensor_noise > 0.0 and self._sensor_drift is not None:
            # Slow mean-reverting drift + white Gaussian noise (except on robot's own last command)
            n_cmd = self._n_act
            noise_mask = np.ones(self.obs_dim, dtype=np.float64)
            noise_mask[-n_cmd:] = 0.0
            self._sensor_drift = 0.98 * self._sensor_drift + 0.05 * self.sensor_noise * self.np_random.normal(
                size=self.obs_dim
            ) * noise_mask
            white = self.sensor_noise * self.np_random.normal(size=self.obs_dim) * noise_mask
            clean = clean + self._sensor_drift + white
        return clean.astype(np.float32)

    def _compute_destructive_pain(self) -> float:
        """Morphology-agnostic destructive impact / joint-abuse signal (>= 0).

        Normal resting support, pushing, rolling, and standing weight (~1-1.5x body weight
        on feet/hands/hips) produces 0.0 destructive pain. Violent slams (>2.0x body weight
        spike on a link, >6G shock, high-speed joint-stop hits, or sustained stall) trigger pain.
        """
        bw = self._body_weight_n

        # 1. Violent link impact above safe structural load (2.0x body weight, or 0.8x on head)
        impact_pain = 0.0
        for idx, sname in enumerate(self._sensor_groups["touch"]):
            f = max(0.0, float(self.data.sensor(sname).data[0]))
            thresh = (0.75 * bw if "head" in sname else 1.85 * bw) + self._resting_touch[idx]
            if f > thresh:
                impact_pain += 3.0 * (f - thresh) / bw

        # 2. High-G shock (> 6.0 G proper acceleration)
        shock_pain = 0.0
        for sname in self._sensor_groups["acc"]:
            acc_mag = float(np.linalg.norm(self.data.sensor(sname).data))
            if acc_mag > 60.0:
                shock_pain += 0.06 * (acc_mag - 60.0)

        # 3. High-velocity joint-limit slams
        limit_pain = 0.0
        for i, jname in enumerate(self._joint_names):
            if not self._jnt_limited[i]:
                continue
            q = float(self.data.joint(jname).qpos[0])
            qd = abs(float(self.data.joint(jname).qvel[0]))
            if (q < self._jnt_low[i] + 0.03 or q > self._jnt_high[i] - 0.03) and qd > 3.5:
                limit_pain += 0.12 * (qd - 3.5)

        return float(np.clip(impact_pain + shock_pain + limit_pain, 0.0, 15.0))

    def compute_normal_pain(self) -> tuple[float, float]:
        """Universal biological nociception `(contact_overload_pain, joint_limit_ligament_pain)` (0 body-name strings!).

        1. `contact_pain`: Excess tactile load above `resting_touch + 2.0 * tau_joint / r_lever` (plus >5G shock).
        2. `ligament_pain`: Static AND dynamic passive joint-stop overload torque `tau_stop / tau_max > 1.10`
           plus over-limit deflection `rad`, preventing policies from resting body weight on hard MuJoCo stops!
        """
        raw_touch = np.array(
            [max(0.0, float(self.data.sensor(s).data[0])) for s in self._sensor_groups["touch"]],
            dtype=np.float64,
        )
        safe_f = np.maximum(1.15 * self._resting_touch, self._touch_f_cap)
        contact_p = float(np.sum(self._touch_body_weight * np.maximum(0.0, raw_touch - safe_f) / self._touch_f_cap))
        for sname in self._sensor_groups["acc"]:
            acc_mag = float(np.linalg.norm(self.data.sensor(sname).data))
            if acc_mag > 50.0:
                contact_p += 0.05 * (acc_mag - 50.0)

        lig_p = 0.0
        for i, jname in enumerate(self._joint_names):
            if not self._jnt_limited[i]:
                continue
            j_obj = self.model.joint(jname)
            q = float(self.data.qpos[int(j_obj.qposadr[0])])
            dof_i = int(j_obj.dofadr[0])
            qd = abs(float(self.data.qvel[dof_i]))
            qfrc_c = float(self.data.qfrc_constraint[dof_i])
            lo, hi = self._jnt_low[i], self._jnt_high[i]
            tau_m = max(self._max_forces[i], 1e-3)

            tau_stop = 0.0
            if q <= lo + 0.025:
                tau_stop = max(0.0, qfrc_c)
            elif q >= hi - 0.025:
                tau_stop = max(0.0, -qfrc_c)
            over_rad = max(0.0, (lo - q) - 0.005) + max(0.0, (q - hi) - 0.005)
            near_l = (q <= lo + 0.03) or (q >= hi - 0.03)
            lig_p += (
                1.8 * max(0.0, (tau_stop / tau_m) - 1.10)
                + 25.0 * over_rad
                + (0.15 * max(0.0, qd - 3.0) if near_l else 0.0)
            )

        return float(np.clip(contact_p, 0.0, 25.0)), float(np.clip(lig_p, 0.0, 25.0))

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
            if self._root_freejoint_name is not None:
                yaw = float(self.np_random.uniform(-np.pi, np.pi))
                q_yaw = np.zeros(4)
                mujoco.mju_axisAngle2Quat(q_yaw, np.array([0.0, 0.0, 1.0]), yaw)
                root_q = self.data.joint(self._root_freejoint_name).qpos
                q_orig = root_q[3:7].copy()
                q_res = np.zeros(4)
                mujoco.mju_mulQuat(q_res, q_yaw, q_orig)
                root_q[3:7] = q_res

            for i, jname in enumerate(self._joint_names):
                if self._jnt_limited[i]:
                    lo, hi = self._jnt_low[i], self._jnt_high[i]
                    self.data.joint(jname).qpos[0] = float(
                        np.clip(
                            self.data.joint(jname).qpos[0] + self.np_random.uniform(-0.06, 0.06),
                            lo + 0.02,
                            hi - 0.02,
                        )
                    )

        for aname in self._act_names:
            self.data.actuator(aname).ctrl = 0.0
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._smoothed_action = self._neutral_action.copy()
        if self._sensor_drift is not None:
            self._sensor_drift.fill(0.0)

        self._step_count = 0
        self._ep_pain = 0.0
        self._ep_peak_pain = 0.0
        self._max_top_z = float(self.data.body(self._top_body_name).xpos[2])
        self._max_speed = 0.0
        self._rolled_over = False
        self._air_steps = 0
        self._start_xy = self.data.body(self._root_name).xpos[:2].copy()
        root_mat = self.data.body(self._root_name).xmat.reshape(3, 3)
        self._init_grav_dir = root_mat.T @ np.array([0.0, 0.0, -1.0])
        self._max_rot_change = 0.0

        return self._get_obs(), {"modality_slices": self.modality_slices}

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

        peak_pain = 0.0
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            p = self._compute_destructive_pain()
            if p > peak_pain:
                peak_pain = p

        self._step_count += 1
        self._ep_pain += peak_pain
        self._ep_peak_pain = max(self._ep_peak_pain, peak_pain)

        # Observer-only metrics (NEVER exposed in obs!)
        top_z = float(self.data.body(self._top_body_name).xpos[2])
        root_pos = self.data.body(self._root_name).xpos.copy()
        self._max_top_z = max(self._max_top_z, top_z)

        if self._root_freejoint_name is not None:
            spd = float(np.linalg.norm(self.data.joint(self._root_freejoint_name).qvel[:2]))
        else:
            spd = 0.0
        self._max_speed = max(self._max_speed, spd)

        root_mat = self.data.body(self._root_name).xmat.reshape(3, 3)
        cur_grav_dir = root_mat.T @ np.array([0.0, 0.0, -1.0])
        cos_ang = float(np.clip(np.dot(cur_grav_dir, self._init_grav_dir), -1.0, 1.0))
        rot_deg = float(np.degrees(np.arccos(cos_ang)))
        self._max_rot_change = max(self._max_rot_change, rot_deg)
        if rot_deg > 110.0:  # Turned >110 deg from initial supine gravity orientation
            self._rolled_over = True

        total_touch = 0.0
        active_contacts = 0
        for s in self._sensor_groups["touch"]:
            f_val = max(0.0, float(self.data.sensor(s).data[0]))
            total_touch += f_val
            if f_val > 1.0:
                active_contacts += 1
        if total_touch < 0.5 and root_pos[2] > 0.22:
            self._air_steps += 1

        terminated = False
        truncated = (self.max_steps > 0) and (self._step_count >= self.max_steps)
        travel_dist = float(np.linalg.norm(root_pos[:2] - self._start_xy))

        # External scientific observer: morphology-agnostic joint config & external object displacements
        jnt_obs_norm = []
        for i, jname in enumerate(self._joint_names):
            q = float(self.data.joint(jname).qpos[0])
            if self._jnt_limited[i]:
                qn = 2.0 * (q - self._jnt_low[i]) / max(self._jnt_high[i] - self._jnt_low[i], 1e-6) - 1.0
                jnt_obs_norm.append(float(np.clip(qn, -1.0, 1.0)))
            else:
                jnt_obs_norm.extend([float(np.sin(q)), float(np.cos(q))])

        ext_obj_bins: list[int] = []
        ext_obj_disp = 0.0
        ext_touched_count = 0
        for bn in self._external_body_names:
            xp = self.data.body(bn).xpos
            xm = self.data.body(bn).xmat.reshape(3, 3)
            dx = float(np.linalg.norm(xp - self._ext_home_xpos[bn]))
            # Rotational displacement (for hinged objects like spring lever whose base doesn't translate)
            r_rel = self._ext_home_xmat[bn].T @ xm
            ang_rad = float(np.arccos(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0)))
            disp_i = dx + 0.35 * ang_rad
            ext_obj_disp += disp_i
            if disp_i > 0.06:
                ext_touched_count += 1
            ext_obj_bins.extend(
                [
                    int(np.floor(xp[0] / 0.25)),
                    int(np.floor(xp[1] / 0.25)),
                    int(np.floor(ang_rad / 0.35)),
                ]
            )

        info: dict[str, Any] = {
            "pain": peak_pain,
            "qpos": self.data.qpos.astype(np.float32).copy(),
            "observer": {
                "top_z": top_z,
                "root_z": float(root_pos[2]),
                "root_xy": root_pos[:2].copy(),
                "travel_dist": travel_dist,
                "rot_deg": rot_deg,
                "speed": spd,
                "active_contacts": active_contacts,
                "grav_dir": cur_grav_dir.astype(np.float32).copy(),
                "jnt_norm": np.asarray(jnt_obs_norm, dtype=np.float32),
                "ext_obj_bins": tuple(ext_obj_bins),
                "ext_obj_disp": float(ext_obj_disp),
                "ext_obj_moved": int(ext_touched_count),
            },
        }
        if truncated:
            info["episode_metrics"] = {
                "ep_pain": self._ep_pain,
                "ep_peak_pain": self._ep_peak_pain,
                "max_head_z": self._max_top_z,
                "travel_dist": travel_dist,
                "max_speed": self._max_speed,
                "max_rot_deg": self._max_rot_change,
                "rolled_over": float(self._rolled_over),
                "air_steps": float(self._air_steps),
                "ep_len": self._step_count,
            }

        return self._get_obs(), -peak_pain, terminated, truncated, info

    def get_physics_snapshot(self) -> dict[str, Any]:
        """Capture exact mid-motion MuJoCo physics & env state for zero-reset hibernation."""
        spec_flags = (
            mujoco.mjtState.mjSTATE_FULLPHYSICS
            | mujoco.mjtState.mjSTATE_CTRL
            | mujoco.mjtState.mjSTATE_WARMSTART
        )
        n_sz = mujoco.mj_stateSize(self.model, spec_flags)
        mj_state = np.empty(n_sz, dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, mj_state, spec_flags)
        return {
            "mj_state": mj_state,
            "spec_flags": int(spec_flags),
            "smoothed_action": self._smoothed_action.copy(),
            "sensor_drift": self._sensor_drift.copy() if self._sensor_drift is not None else None,
            "step_count": int(self._step_count),
            "start_xy": self._start_xy.copy(),
            "init_grav_dir": self._init_grav_dir.copy(),
            "max_top_z": float(self._max_top_z),
            "max_speed": float(self._max_speed),
            "rolled_over": bool(self._rolled_over),
            "air_steps": int(self._air_steps),
            "max_rot_change": float(self._max_rot_change),
            "rng_state": self.np_random.bit_generator.state,
        }

    def set_physics_snapshot(self, snap: dict[str, Any]) -> np.ndarray:
        """Restore exact mid-motion MuJoCo physics & env state without any perceived reset."""
        spec_flags = int(
            snap.get(
                "spec_flags",
                mujoco.mjtState.mjSTATE_FULLPHYSICS
                | mujoco.mjtState.mjSTATE_CTRL
                | mujoco.mjtState.mjSTATE_WARMSTART,
            )
        )
        mj_state = np.asarray(snap["mj_state"], dtype=np.float64)
        mujoco.mj_setState(self.model, self.data, mj_state, spec_flags)
        mujoco.mj_forward(self.model, self.data)
        self._smoothed_action = np.asarray(snap["smoothed_action"], dtype=np.float64).copy()
        if snap.get("sensor_drift") is not None and self._sensor_drift is not None:
            self._sensor_drift = np.asarray(snap["sensor_drift"], dtype=np.float64).copy()
        self._step_count = int(snap.get("step_count", 0))
        self._start_xy = np.asarray(snap.get("start_xy", self._start_xy), dtype=np.float64).copy()
        self._init_grav_dir = np.asarray(snap.get("init_grav_dir", self._init_grav_dir), dtype=np.float64).copy()
        self._max_top_z = float(snap.get("max_top_z", self._max_top_z))
        self._max_speed = float(snap.get("max_speed", self._max_speed))
        self._rolled_over = bool(snap.get("rolled_over", self._rolled_over))
        self._air_steps = int(snap.get("air_steps", self._air_steps))
        self._max_rot_change = float(snap.get("max_rot_change", self._max_rot_change))
        if "rng_state" in snap:
            self.np_random.bit_generator.state = snap["rng_state"]
        return self._get_obs()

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
