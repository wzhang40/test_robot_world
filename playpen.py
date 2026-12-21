"""Procedural MuJoCo playpen scene with a wheeled pusher rover and interactive toys."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import mujoco


ARENA_HALF_SIZE = 1.6  # 3.2m x 3.2m walled playpen
WALL_HEIGHT = 0.28
WALL_HALF_THICK = 0.04


def build_playpen_spec() -> mujoco.MjSpec:
    """Build the wheeled rover + interactive toys playpen as an MjSpec."""
    spec = mujoco.MjSpec()
    spec.modelname = "rover_playpen"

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

    # Root default overrides
    spec.default.geom.solref = [0.008, 1.0]
    spec.default.joint.armature = 0.005
    spec.default.joint.damping = [0.05, 0.05, 0.05]

    # Default classes
    main_cls = spec.default
    rubber_cls = spec.add_default("rubber", main_cls)
    rubber_cls.geom.friction = [1.2, 0.01, 0.001]
    rubber_cls.geom.condim = 3

    caster_cls = spec.add_default("caster", main_cls)
    caster_cls.geom.friction = [0.04, 0.001, 0.0001]
    caster_cls.geom.condim = 3

    toy_cls = spec.add_default("toy", main_cls)
    toy_cls.geom.friction = [0.4, 0.008, 0.001]
    toy_cls.geom.condim = 3

    # Visual textures & materials (calm slate checkerboard, zero glare)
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

    # Sky & balanced lighting
    spec.visual.headlight.ambient = [0.18, 0.18, 0.20]
    spec.visual.headlight.diffuse = [0.28, 0.28, 0.30]
    spec.visual.headlight.specular = [0.08, 0.08, 0.08]

    spec.worldbody.add_light(
        name="sun",
        pos=[1.5, -1.5, 4.0],
        dir=[-0.3, 0.3, -1.0],
        diffuse=[0.58, 0.58, 0.56],
        specular=[0.18, 0.18, 0.18],
    )
    spec.worldbody.add_light(
        name="fill",
        pos=[-2.0, 2.0, 3.0],
        dir=[0.4, -0.4, -1.0],
        diffuse=[0.20, 0.22, 0.26],
        castshadow=False,
    )

    # Overview camera
    spec.worldbody.add_camera(
        name="overview",
        pos=[0.0, -3.2, 2.6],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.63, 0.78],
    )

    # Floor
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[ARENA_HALF_SIZE + 1.0, ARENA_HALF_SIZE + 1.0, 0.1],
        material=floor_mat.name,
        friction=[0.9, 0.01, 0.001],
    )

    # Arena walls (4 boxes enclosing [-ARENA_HALF_SIZE, ARENA_HALF_SIZE]^2)
    wall_len = ARENA_HALF_SIZE + WALL_HALF_THICK
    wall_z = WALL_HEIGHT / 2.0
    wall_rgba = [0.32, 0.36, 0.42, 1.0]
    wall_specs = [
        ("wall_north", [0.0, ARENA_HALF_SIZE + WALL_HALF_THICK, wall_z], [wall_len, WALL_HALF_THICK, wall_z]),
        ("wall_south", [0.0, -(ARENA_HALF_SIZE + WALL_HALF_THICK), wall_z], [wall_len, WALL_HALF_THICK, wall_z]),
        ("wall_east", [ARENA_HALF_SIZE + WALL_HALF_THICK, 0.0, wall_z], [WALL_HALF_THICK, wall_len, wall_z]),
        ("wall_west", [-(ARENA_HALF_SIZE + WALL_HALF_THICK), 0.0, wall_z], [WALL_HALF_THICK, wall_len, wall_z]),
    ]
    for name, pos, size in wall_specs:
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=wall_rgba,
            friction=[0.5, 0.01, 0.001],
        )

    # ------------------------------------------------------------------
    # 1. ROVER (hub body declared BEFORE toys for sparse Cholesky speed)
    # ------------------------------------------------------------------
    # Wheel radius = 0.06 m, axle at chassis z = 0.075 - 0.015 = 0.060 m
    rover = spec.worldbody.add_body(name="rover", pos=[0.0, 0.0, 0.075])
    rover.add_freejoint(name="rover_freejoint")

    # Main chassis box (28 cm x 22 cm x 9 cm)
    rover.add_geom(
        name="chassis_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.14, 0.11, 0.045],
        mass=2.2,
        rgba=[0.18, 0.48, 0.78, 1.0],
        friction=[0.5, 0.01, 0.001],
    )
    # Front/rear low-friction caster spheres (bottom at z = 0.075 - 0.055 - 0.02 = 0.0)
    rover.add_geom(
        caster_cls,
        name="caster_front",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.11, 0.0, -0.055],
        size=[0.02],
        mass=0.05,
        rgba=[0.65, 0.68, 0.72, 1.0],
    )
    rover.add_geom(
        caster_cls,
        name="caster_rear",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[-0.115, 0.0, -0.055],
        size=[0.02],
        mass=0.05,
        rgba=[0.65, 0.68, 0.72, 1.0],
    )

    # Sensor sites on rover chassis
    rover.add_site(name="imu_site", pos=[0.0, 0.0, 0.0], size=[0.015], rgba=[1, 1, 0, 0.4])
    rover.add_site(
        name="chassis_touch_site",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[0.148, 0.118, 0.048],
        rgba=[0.1, 0.8, 1.0, 0.0],
    )

    # Fragile sensor dome ("head") on top of chassis
    head = rover.add_body(name="rover_head", pos=[0.01, 0.0, 0.068])
    head.add_geom(
        name="head_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.034],
        mass=0.12,
        rgba=[0.95, 0.55, 0.15, 1.0],
    )
    head.add_site(
        name="head_touch_site",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.0],
        size=[0.040],
        rgba=[1.0, 0.2, 0.2, 0.0],
    )

    # Left & right differential-drive wheels (cylinder axis aligned with Y)
    wheel_quat = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]  # +90 deg around X
    for side, y_pos in [("left", 0.132), ("right", -0.132)]:
        wheel = rover.add_body(name=f"{side}_wheel", pos=[-0.01, y_pos, -0.015])
        wheel.add_joint(
            name=f"{side}_wheel_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            damping=[0.04, 0.0, 0.0],
            armature=0.008,
        )
        wheel.add_geom(
            rubber_cls,
            name=f"{side}_wheel_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.06, 0.018],
            quat=wheel_quat,
            mass=0.25,
            rgba=[0.15, 0.16, 0.18, 1.0],
        )
        # Visual spoke to make wheel rotation obvious
        wheel.add_geom(
            name=f"{side}_wheel_spoke",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.019 if side == "left" else -0.019, 0.0],
            size=[0.042, 0.003, 0.008],
            contype=0,
            conaffinity=0,
            group=1,
            mass=0.0,
            rgba=[0.9, 0.9, 0.9, 1.0],
        )

    # 1-DOF articulated front pusher / paddle
    pusher = rover.add_body(name="pusher", pos=[0.148, 0.0, -0.012])
    pusher.add_joint(
        name="pusher_joint",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        limited=True,
        range=[-0.45, 0.85],
        damping=[0.12, 0.0, 0.0],
        armature=0.01,
    )
    # Short support arms + wide front blade
    pusher.add_geom(
        name="pusher_arm_l",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.025, 0.06, 0.0],
        size=[0.025, 0.01, 0.012],
        mass=0.04,
        rgba=[0.25, 0.28, 0.32, 1.0],
    )
    pusher.add_geom(
        name="pusher_arm_r",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.025, -0.06, 0.0],
        size=[0.025, 0.01, 0.012],
        mass=0.04,
        rgba=[0.25, 0.28, 0.32, 1.0],
    )
    pusher.add_geom(
        name="pusher_blade",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.055, 0.0, 0.0],
        size=[0.012, 0.115, 0.034],
        mass=0.18,
        rgba=[0.92, 0.78, 0.18, 1.0],
        friction=[0.6, 0.01, 0.001],
    )
    pusher.add_site(
        name="pusher_touch_site",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.055, 0.0, 0.0],
        size=[0.020, 0.122, 0.040],
        rgba=[1.0, 0.8, 0.0, 0.0],
    )

    # ------------------------------------------------------------------
    # 2. INTERACTIVE TOYS ("things to figure out")
    # ------------------------------------------------------------------
    # Toy 1: Light rolling ball
    ball = spec.worldbody.add_body(name="toy_ball", pos=[0.75, 0.35, 0.10])
    ball.add_freejoint(name="toy_ball_joint")
    ball.add_geom(
        toy_cls,
        name="toy_ball_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.10],
        mass=0.30,
        rgba=[0.90, 0.26, 0.22, 1.0],
        friction=[0.35, 0.005, 0.002],
    )

    # Toy 2: Medium pushable cube
    cube = spec.worldbody.add_body(name="toy_cube", pos=[0.65, -0.55, 0.085])
    cube.add_freejoint(name="toy_cube_joint")
    cube.add_geom(
        toy_cls,
        name="toy_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.085, 0.085, 0.085],
        mass=0.90,
        rgba=[0.22, 0.74, 0.42, 1.0],
        friction=[0.32, 0.008, 0.001],
    )

    # Toy 3: Tall tipping cylinder / pillar
    pillar = spec.worldbody.add_body(name="toy_pillar", pos=[-0.70, 0.55, 0.16])
    pillar.add_freejoint(name="toy_pillar_joint")
    pillar.add_geom(
        toy_cls,
        name="toy_pillar_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.065, 0.16],
        mass=0.65,
        rgba=[0.68, 0.34, 0.86, 1.0],
        friction=[0.40, 0.01, 0.002],
    )

    # Toy 4: Spring-loaded hinged flap/lever on a fixed post
    post = spec.worldbody.add_body(name="toy_lever_post", pos=[-0.65, -0.65, 0.14])
    post.add_geom(
        name="toy_lever_post_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.035, 0.14],
        rgba=[0.35, 0.35, 0.38, 1.0],
    )
    lever = post.add_body(name="toy_lever", pos=[0.0, 0.0, -0.02])
    lever.add_joint(
        name="toy_lever_joint",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        limited=True,
        range=[-1.6, 1.6],
        stiffness=[0.8, 0.0, 0.0],
        damping=[0.18, 0.0, 0.0],
        armature=0.01,
    )
    lever.add_geom(
        toy_cls,
        name="toy_lever_blade",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.19, 0.0, 0.0],
        size=[0.17, 0.018, 0.08],
        mass=0.45,
        rgba=[0.18, 0.78, 0.78, 1.0],
    )

    # ------------------------------------------------------------------
    # 3. ACTUATORS (always set trntype explicitly)
    # ------------------------------------------------------------------
    for side in ("left", "right"):
        act = spec.add_actuator(
            name=f"{side}_wheel_vel",
            target=f"{side}_wheel_joint",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.set_to_velocity(kv=2.2)
        act.ctrllimited = True
        act.ctrlrange = [-12.0, 12.0]  # rad/s (~0.72 m/s max linear speed)
        act.forcelimited = True
        act.forcerange = [-5.5, 5.5]   # Nm

    pusher_act = spec.add_actuator(
        name="pusher_pos",
        target="pusher_joint",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    pusher_act.set_to_position(kp=14.0, dampratio=1.0)
    pusher_act.ctrllimited = True
    pusher_act.ctrlrange = [-0.45, 0.85]
    pusher_act.forcelimited = True
    pusher_act.forcerange = [-4.5, 4.5]

    # ------------------------------------------------------------------
    # 4. DECLARATIVE SENSORS
    # ------------------------------------------------------------------
    spec.add_sensor(
        name="rover_acc",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="imu_site",
    )
    spec.add_sensor(
        name="rover_gyro",
        type=mujoco.mjtSensor.mjSENS_GYRO,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="imu_site",
    )
    spec.add_sensor(
        name="chassis_touch",
        type=mujoco.mjtSensor.mjSENS_TOUCH,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="chassis_touch_site",
    )
    spec.add_sensor(
        name="head_touch",
        type=mujoco.mjtSensor.mjSENS_TOUCH,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="head_touch_site",
    )
    spec.add_sensor(
        name="pusher_touch",
        type=mujoco.mjtSensor.mjSENS_TOUCH,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="pusher_touch_site",
    )

    return spec


def export_playpen_xml(output_path: str | Path = "playpen.xml") -> Path:
    """Compile and serialize the playpen spec to an MJCF XML file."""
    spec = build_playpen_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Save initial settled state as a named 'home' keyframe
    spec.add_key(name="home", qpos=data.qpos.copy(), qvel=np.zeros(model.nv))
    out = Path(output_path)
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


if __name__ == "__main__":
    xml_path = export_playpen_xml(Path(__file__).with_name("playpen.xml"))
    print(f"Exported playpen MJCF to {xml_path}")
