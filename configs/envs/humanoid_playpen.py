"""Procedural MuJoCo playpen with a 16-DOF compact humanoid and interactive toys."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import mujoco

from configs.envs.playpen import ARENA_HALF_SIZE, WALL_HALF_THICK, WALL_HEIGHT


# Ordered list of actuated joints (16 DOF):
#   2 waist + 6 arms (3 per arm) + 8 legs (4 per leg)
HUMANOID_JOINTS: list[tuple[str, tuple[float, float], float, float]] = [
    # (joint_name, (low, high) rad, kp, max_torque Nm)
    ("abdomen_y", (-0.85, 0.65), 45.0, 45.0),
    ("abdomen_z", (-0.70, 0.70), 35.0, 35.0),
    ("l_shoulder_pitch", (-1.80, 1.40), 25.0, 25.0),
    ("l_shoulder_roll", (-0.40, 1.80), 25.0, 25.0),
    ("l_elbow", (-1.90, 0.05), 18.0, 18.0),
    ("r_shoulder_pitch", (-1.80, 1.40), 25.0, 25.0),
    ("r_shoulder_roll", (-1.80, 0.40), 25.0, 25.0),
    ("r_elbow", (-1.90, 0.05), 18.0, 18.0),
    ("l_hip_pitch", (-1.50, 0.90), 55.0, 55.0),
    ("l_hip_roll", (-0.45, 0.70), 40.0, 40.0),
    ("l_knee", (-0.05, 2.00), 50.0, 50.0),
    ("l_ankle", (-0.75, 0.75), 25.0, 25.0),
    ("r_hip_pitch", (-1.50, 0.90), 55.0, 55.0),
    ("r_hip_roll", (-0.70, 0.45), 40.0, 40.0),
    ("r_knee", (-0.05, 2.00), 50.0, 50.0),
    ("r_ankle", (-0.75, 0.75), 25.0, 25.0),
]

WEAK_NECK_JOINTS: list[tuple[str, tuple[float, float], float, float]] = [
    # 2-DOF weak biological neck (3.2 Nm max torque: easily holds 1.4kg head [0.96 Nm gravity], buckles under body load!)
    ("neck_pitch", (-0.65, 0.55), 3.2, 3.2),
    ("neck_roll", (-0.50, 0.50), 3.2, 3.2),
]


def build_humanoid_playpen_spec(
    include_toys: bool = True,
    include_walls: bool = True,
    start_supine: bool = False,
    weak_neck: bool = False,
) -> mujoco.MjSpec:
    """Build a ~1.15m tall 16-DOF (or 18-DOF with `weak_neck=True`) humanoid."""
    spec = mujoco.MjSpec()
    if weak_neck:
        spec.modelname = "humanoid_neck"
    else:
        spec.modelname = "humanoid_open" if (not include_toys and not include_walls) else "humanoid_playpen"

    # Compiler & physics baseline (SI units, radians, implicitfast + elliptic cone)
    spec.compiler.degree = False
    spec.option.timestep = 0.004  # 250 Hz physics
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    if hasattr(spec.option, "solmix") and hasattr(mujoco, "mjtSolMix"):
        spec.option.solmix = mujoco.mjtSolMix.mjSOLMIX_SERIES
    if hasattr(spec.option, "fricmix") and hasattr(mujoco, "mjtFricMix"):
        spec.option.fricmix = mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC

    spec.default.geom.solref = [0.008, 1.0]
    spec.default.joint.armature = 0.015
    spec.default.joint.damping = [0.3, 0.3, 0.3]

    # Default classes
    main_cls = spec.default
    limb_cls = spec.add_default("limb", main_cls)
    limb_cls.geom.friction = [0.85, 0.015, 0.002]
    limb_cls.geom.condim = 3

    foot_cls = spec.add_default("foot", main_cls)
    foot_cls.geom.friction = [1.2, 0.02, 0.002]
    foot_cls.geom.condim = 4

    toy_cls = spec.add_default("toy", main_cls)
    toy_cls.geom.friction = [0.4, 0.008, 0.001]
    toy_cls.geom.condim = 3

    # Visual textures & materials (calm slate checkerboard with 0.5m metric tiles, zero glare)
    floor_tex = spec.add_texture(
        name="floor_grid_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.30, 0.33, 0.38],
        rgb2=[0.22, 0.25, 0.29],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(name="floor_mat")
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = floor_tex.name
    floor_mat.texuniform = True
    floor_mat.texrepeat = [2.0, 2.0]
    floor_mat.reflectance = 0.04

    # Balanced lighting (directional + gentle headlight so neither floor nor limbs blow out)
    spec.visual.headlight.ambient = [0.18, 0.18, 0.20]
    spec.visual.headlight.diffuse = [0.28, 0.28, 0.30]
    spec.visual.headlight.specular = [0.08, 0.08, 0.08]

    spec.worldbody.add_light(
        name="sun",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[1.8, -1.8, 4.5],
        dir=[-0.3, 0.3, -1.0],
        diffuse=[0.58, 0.58, 0.56],
        specular=[0.18, 0.18, 0.18],
    )
    spec.worldbody.add_light(
        name="fill",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[-2.2, 2.2, 3.2],
        dir=[0.4, -0.4, -1.0],
        diffuse=[0.20, 0.22, 0.26],
        castshadow=False,
    )

    spec.worldbody.add_camera(
        name="overview",
        pos=[0.0, -3.4, 2.4],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.56, 0.83],
    )

    # Floor (infinite plane when open floor, or playpen floor)
    floor_half = 0.0 if not include_walls else ARENA_HALF_SIZE + 1.0
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[floor_half, floor_half, 0.1],
        material=floor_mat.name,
        friction=[1.0, 0.015, 0.002],
    )

    # Arena walls (optional)
    if include_walls:
        wall_len = ARENA_HALF_SIZE + WALL_HALF_THICK
        wall_z = WALL_HEIGHT / 2.0
        wall_rgba = [0.32, 0.36, 0.42, 1.0]
        for name, pos, size in [
            ("wall_north", [0.0, ARENA_HALF_SIZE + WALL_HALF_THICK, wall_z], [wall_len, WALL_HALF_THICK, wall_z]),
            ("wall_south", [0.0, -(ARENA_HALF_SIZE + WALL_HALF_THICK), wall_z], [wall_len, WALL_HALF_THICK, wall_z]),
            ("wall_east", [ARENA_HALF_SIZE + WALL_HALF_THICK, 0.0, wall_z], [WALL_HALF_THICK, wall_len, wall_z]),
            ("wall_west", [-(ARENA_HALF_SIZE + WALL_HALF_THICK), 0.0, wall_z], [WALL_HALF_THICK, wall_len, wall_z]),
        ]:
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=wall_rgba,
                friction=[0.5, 0.01, 0.001],
            )

    # ------------------------------------------------------------------
    # 1. HUMANOID (~1.15m tall, declared BEFORE toys for Cholesky speed)
    # Standing pelvis height = 0.62m; supine (lying on back) z = 0.095m
    # ------------------------------------------------------------------
    if start_supine:
        # Rotate -90 deg around Y so local +X (visor/front) faces +Z (sky)
        pelvis = spec.worldbody.add_body(
            name="pelvis",
            pos=[0.0, 0.0, 0.095],
            quat=[np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0],
        )
    else:
        pelvis = spec.worldbody.add_body(name="pelvis", pos=[0.0, 0.0, 0.62])
    pelvis.add_freejoint(name="root_freejoint")
    pelvis.add_geom(
        limb_cls,
        name="pelvis_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, -0.075, 0.0, 0.0, 0.075, 0.0],
        size=[0.068],
        mass=3.2,
        rgba=[0.22, 0.30, 0.42, 1.0],
    )

    # Upper torso (2-DOF waist: pitch + twist)
    torso = pelvis.add_body(name="torso", pos=[0.0, 0.0, 0.085])
    torso.add_joint(
        name="abdomen_y",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        limited=True,
        range=[-0.85, 0.65],
        damping=[0.5, 0.0, 0.0],
        armature=0.02,
    )
    torso.add_joint(
        name="abdomen_z",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        limited=True,
        range=[-0.70, 0.70],
        damping=[0.4, 0.0, 0.0],
        armature=0.02,
    )
    torso.add_geom(
        limb_cls,
        name="torso_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.14],
        size=[0.075, 0.115, 0.135],
        mass=5.0,
        rgba=[0.20, 0.52, 0.82, 1.0],
    )
    torso.add_site(name="imu_site", pos=[0.0, 0.0, 0.14], size=[0.015], rgba=[1, 1, 0, 0.3])
    torso.add_site(
        name="torso_touch_site",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.14],
        size=[0.085, 0.125, 0.145],
        rgba=[0.2, 0.8, 1.0, 0.0],
    )

    # Head with visor (either welded for legacy 16-DOF or on a 2-DOF weak neck for 18-DOF `humanoid_neck`)
    if weak_neck:
        head = torso.add_body(name="head", pos=[0.0, 0.0, 0.285])
        head.add_joint(
            name="neck_pitch",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            limited=True,
            range=[-0.65, 0.55],
            solref_limit=[0.025, 1.0],
            damping=[0.12, 0.0, 0.0],
            armature=0.004,
        )
        head.add_joint(
            name="neck_roll",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[1.0, 0.0, 0.0],
            limited=True,
            range=[-0.50, 0.50],
            solref_limit=[0.025, 1.0],
            damping=[0.12, 0.0, 0.0],
            armature=0.004,
        )
        # Visual neck collar
        head.add_geom(
            name="neck_collar",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.012],
            size=[0.032, 0.020],
            contype=0,
            conaffinity=0,
            group=1,
            mass=0.0,
            rgba=[0.24, 0.28, 0.36, 1.0],
        )
        h_z_off = 0.070
    else:
        head = torso.add_body(name="head", pos=[0.0, 0.0, 0.355])
        h_z_off = 0.0

    head.add_geom(
        limb_cls,
        name="head_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, h_z_off],
        size=[0.082],
        mass=1.4,
        rgba=[0.94, 0.76, 0.45, 1.0],
    )
    # Visual visor facing +X so forward orientation is unmistakable
    head.add_geom(
        name="head_visor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.068, 0.0, h_z_off + 0.012],
        size=[0.020, 0.052, 0.022],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0.0,
        rgba=[0.12, 0.15, 0.22, 1.0],
    )
    head.add_site(
        name="head_touch_site",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, h_z_off],
        size=[0.092],
        rgba=[1.0, 0.2, 0.2, 0.0],
    )

    # Left & Right Arms (shoulder pitch + roll, elbow)
    for side, sgn in [("l", 1.0), ("r", -1.0)]:
        uarm = torso.add_body(name=f"{side}_upper_arm", pos=[0.0, sgn * 0.145, 0.24])
        uarm.add_joint(
            name=f"{side}_shoulder_pitch",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            limited=True,
            range=[-1.80, 1.40],
            damping=[0.25, 0.0, 0.0],
        )
        uarm.add_joint(
            name=f"{side}_shoulder_roll",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[1.0, 0.0, 0.0],
            limited=True,
            range=[-0.40, 1.80] if side == "l" else [-1.80, 0.40],
            damping=[0.25, 0.0, 0.0],
        )
        uarm.add_geom(
            limb_cls,
            name=f"{side}_uarm_geom",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, -0.21],
            size=[0.036],
            mass=0.85,
            rgba=[0.26, 0.60, 0.88, 1.0],
        )

        farm = uarm.add_body(name=f"{side}_forearm", pos=[0.0, 0.0, -0.22])
        farm.add_joint(
            name=f"{side}_elbow",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            limited=True,
            range=[-1.90, 0.05],
            damping=[0.18, 0.0, 0.0],
        )
        farm.add_geom(
            limb_cls,
            name=f"{side}_farm_geom",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, -0.19],
            size=[0.031],
            mass=0.60,
            rgba=[0.88, 0.88, 0.90, 1.0],
        )
        farm.add_geom(
            limb_cls,
            name=f"{side}_hand_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, -0.21],
            size=[0.038],
            mass=0.25,
            rgba=[0.95, 0.58, 0.20, 1.0],
        )
        farm.add_site(
            name=f"{side}_hand_touch_site",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, -0.21],
            size=[0.046],
            rgba=[1.0, 0.6, 0.2, 0.0],
        )

    # Left & Right Legs (hip pitch + roll, knee, ankle)
    # Pelvis z = 0.62 -> hip z = 0.56 -> knee z = 0.30 -> ankle z = 0.04 -> foot bottom z = 0.00
    for side, sgn in [("l", 1.0), ("r", -1.0)]:
        thigh = pelvis.add_body(name=f"{side}_thigh", pos=[0.0, sgn * 0.088, -0.06])
        thigh.add_joint(
            name=f"{side}_hip_pitch",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            limited=True,
            range=[-1.50, 0.90],
            damping=[0.45, 0.0, 0.0],
            armature=0.02,
        )
        thigh.add_joint(
            name=f"{side}_hip_roll",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[1.0, 0.0, 0.0],
            limited=True,
            range=[-0.45, 0.70] if side == "l" else [-0.70, 0.45],
            damping=[0.35, 0.0, 0.0],
            armature=0.02,
        )
        thigh.add_geom(
            limb_cls,
            name=f"{side}_thigh_geom",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, -0.25],
            size=[0.048],
            mass=1.9,
            rgba=[0.24, 0.34, 0.48, 1.0],
        )

        shin = thigh.add_body(name=f"{side}_shin", pos=[0.0, 0.0, -0.26])
        shin.add_joint(
            name=f"{side}_knee",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            limited=True,
            range=[-0.05, 2.00],
            damping=[0.35, 0.0, 0.0],
            armature=0.02,
        )
        shin.add_geom(
            limb_cls,
            name=f"{side}_shin_geom",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, -0.25],
            size=[0.040],
            mass=1.3,
            rgba=[0.84, 0.86, 0.90, 1.0],
        )

        foot = shin.add_body(name=f"{side}_foot", pos=[0.0, 0.0, -0.26])
        foot.add_joint(
            name=f"{side}_ankle",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            limited=True,
            range=[-0.75, 0.75],
            damping=[0.25, 0.0, 0.0],
        )
        foot.add_geom(
            foot_cls,
            name=f"{side}_foot_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.032, 0.0, -0.020],
            size=[0.088, 0.046, 0.020],
            mass=0.55,
            rgba=[0.18, 0.20, 0.24, 1.0],
        )
        foot.add_site(
            name=f"{side}_foot_touch_site",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.032, 0.0, -0.020],
            size=[0.094, 0.052, 0.026],
            rgba=[0.3, 0.9, 0.4, 0.0],
        )

    # ------------------------------------------------------------------
    # 2. INTERACTIVE TOYS (optional)
    # ------------------------------------------------------------------
    if include_toys:
        ball = spec.worldbody.add_body(name="toy_ball", pos=[0.65, 0.35, 0.12])
        ball.add_freejoint(name="toy_ball_joint")
        ball.add_geom(
            toy_cls,
            name="toy_ball_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.12],
            mass=0.40,
            rgba=[0.90, 0.26, 0.22, 1.0],
            friction=[0.35, 0.005, 0.002],
        )

        cube = spec.worldbody.add_body(name="toy_cube", pos=[0.60, -0.50, 0.10])
        cube.add_freejoint(name="toy_cube_joint")
        cube.add_geom(
            toy_cls,
            name="toy_cube_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.10, 0.10, 0.10],
            mass=1.20,
            rgba=[0.22, 0.74, 0.42, 1.0],
            friction=[0.35, 0.008, 0.001],
        )

        pillar = spec.worldbody.add_body(name="toy_pillar", pos=[-0.65, 0.50, 0.20])
        pillar.add_freejoint(name="toy_pillar_joint")
        pillar.add_geom(
            toy_cls,
            name="toy_pillar_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.075, 0.20],
            mass=0.85,
            rgba=[0.68, 0.34, 0.86, 1.0],
            friction=[0.40, 0.01, 0.002],
        )

        post = spec.worldbody.add_body(name="toy_lever_post", pos=[-0.65, -0.65, 0.18])
        post.add_geom(
            name="toy_lever_post_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.04, 0.18],
            rgba=[0.35, 0.35, 0.38, 1.0],
        )
        lever = post.add_body(name="toy_lever", pos=[0.0, 0.0, -0.02])
        lever.add_joint(
            name="toy_lever_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 0.0, 1.0],
            limited=True,
            range=[-1.6, 1.6],
            stiffness=[1.0, 0.0, 0.0],
            damping=[0.20, 0.0, 0.0],
            armature=0.01,
        )
        lever.add_geom(
            toy_cls,
            name="toy_lever_blade",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.22, 0.0, 0.0],
            size=[0.20, 0.022, 0.10],
            mass=0.55,
            rgba=[0.18, 0.78, 0.78, 1.0],
        )

    # ------------------------------------------------------------------
    # 3. POSITION SERVO ACTUATORS (smooth, natural limb control)
    # ------------------------------------------------------------------
    all_joints = HUMANOID_JOINTS + (WEAK_NECK_JOINTS if weak_neck else [])
    for jname, (lo, hi), kp, max_tau in all_joints:
        act = spec.add_actuator(
            name=f"{jname}_act",
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.set_to_position(kp=kp, dampratio=1.0)
        act.ctrllimited = True
        act.ctrlrange = [lo, hi]
        act.forcelimited = True
        act.forcerange = [-max_tau, max_tau]

    # ------------------------------------------------------------------
    # 4. DECLARATIVE SENSORS (IMU + 6 tactile touch sensors)
    # ------------------------------------------------------------------
    spec.add_sensor(
        name="torso_acc",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="imu_site",
    )
    spec.add_sensor(
        name="torso_gyro",
        type=mujoco.mjtSensor.mjSENS_GYRO,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="imu_site",
    )
    for sname, site_name in [
        ("head_touch", "head_touch_site"),
        ("torso_touch", "torso_touch_site"),
        ("l_hand_touch", "l_hand_touch_site"),
        ("r_hand_touch", "r_hand_touch_site"),
        ("l_foot_touch", "l_foot_touch_site"),
        ("r_foot_touch", "r_foot_touch_site"),
    ]:
        spec.add_sensor(
            name=sname,
            type=mujoco.mjtSensor.mjSENS_TOUCH,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=site_name,
        )

    return spec


def export_humanoid_playpen_xml(output_path: str | Path = "humanoid_playpen.xml") -> Path:
    spec = build_humanoid_playpen_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    spec.add_key(name="home", qpos=data.qpos.copy(), qvel=np.zeros(model.nv))
    out = Path(output_path)
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


if __name__ == "__main__":
    xml_path = export_humanoid_playpen_xml(Path(__file__).with_name("humanoid_playpen.xml"))
    print(f"Exported humanoid playpen MJCF to {xml_path}")
