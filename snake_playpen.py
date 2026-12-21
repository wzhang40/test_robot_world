"""Procedural MuJoCo 8-DOF 3D limbless articulated snake for cross-morphology generality tests."""

from __future__ import annotations

import mujoco


def build_snake_playpen_spec(include_walls: bool = False) -> mujoco.MjSpec:
    """Build an 8-DOF 3D limbless snake (~1.05m, 9 segments, alternating yaw & dorsal pitch)."""
    spec = mujoco.MjSpec()
    spec.modelname = "snake_open"

    spec.compiler.degree = False
    spec.option.timestep = 0.004  # 250 Hz physics
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.iterations = 150
    spec.option.ls_iterations = 30
    if hasattr(spec.option, "solmix") and hasattr(mujoco, "mjtSolMix"):
        spec.option.solmix = mujoco.mjtSolMix.mjSOLMIX_SERIES
    if hasattr(spec.option, "fricmix") and hasattr(mujoco, "mjtFricMix"):
        spec.option.fricmix = mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC

    spec.default.geom.solref = [0.010, 1.0]
    spec.default.joint.armature = 0.012
    spec.default.joint.damping = [0.25, 0.25, 0.25]

    seg_cls = spec.add_default("snake_seg", spec.default)
    # Anisotropic / high-grip belly contact enables both 3D sidewinding and concertina slithering
    seg_cls.geom.friction = [1.05, 0.015, 0.002]
    seg_cls.geom.condim = 3

    # Calm dark-slate 0.5m metric checkerboard floor (zero glare)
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
        pos=[0.0, -2.6, 1.8],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.56, 0.83],
    )

    floor_half = 0.0 if not include_walls else 2.6
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[floor_half, floor_half, 0.1],
        material=floor_mat.name,
        friction=[1.0, 0.015, 0.002],
    )

    # Head segment (freejoint root facing +X)
    head = spec.worldbody.add_body(name="snake_head", pos=[0.35, 0.0, 0.048])
    head.add_freejoint(name="root_freejoint")
    head.add_geom(
        seg_cls,
        name="snake_head_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[-0.055, 0.0, 0.0, 0.055, 0.0, 0.0],
        size=[0.044],
        mass=0.65,
        rgba=[0.92, 0.68, 0.26, 1.0],
    )
    head.add_geom(
        name="snake_visor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.072, 0.0, 0.012],
        size=[0.016, 0.030, 0.014],
        contype=0,
        conaffinity=0,
        mass=0.0,
        rgba=[0.12, 0.16, 0.22, 1.0],
    )

    # 8 articulated segments behind head: alternating lateral yaw (Z) & dorsal pitch (Y)
    # Schedule: yaw, pitch, yaw, yaw, pitch, yaw, pitch, yaw -> full 3D slither + sidewind + head-rear!
    joint_axes = [
        ("yaw", [0.0, 0.0, 1.0], (-1.05, 1.05), 22.0),
        ("pitch", [0.0, 1.0, 0.0], (-0.90, 0.85), 26.0),
        ("yaw", [0.0, 0.0, 1.0], (-1.05, 1.05), 22.0),
        ("yaw", [0.0, 0.0, 1.0], (-1.05, 1.05), 20.0),
        ("pitch", [0.0, 1.0, 0.0], (-0.90, 0.85), 24.0),
        ("yaw", [0.0, 0.0, 1.0], (-1.05, 1.05), 18.0),
        ("pitch", [0.0, 1.0, 0.0], (-0.90, 0.85), 20.0),
        ("yaw", [0.0, 0.0, 1.0], (-1.05, 1.05), 15.0),
    ]

    parent = head
    prev_half = 0.055
    for idx, (kind, axis, (lo, hi), kp) in enumerate(joint_axes, start=1):
        seg_half = max(0.038, 0.054 - 0.002 * idx)
        rad = max(0.026, 0.042 - 0.002 * idx)
        gap = 0.012
        seg = parent.add_body(name=f"snake_seg_{idx}", pos=[-(prev_half + gap), 0.0, 0.0])
        jname = f"snake_j{idx}_{kind}"
        seg.add_joint(
            name=jname,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            pos=[0.0, 0.0, 0.0],
            axis=axis,
            limited=True,
            range=[lo, hi],
            damping=[0.35, 0.0, 0.0],
            armature=0.012,
        )
        shade = 0.30 + 0.05 * (idx % 2)
        seg.add_geom(
            seg_cls,
            name=f"snake_geom_{idx}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-2.0 * seg_half, 0.0, 0.0, 0.0, 0.0, 0.0],
            size=[rad],
            mass=max(0.28, 0.58 - 0.035 * idx),
            rgba=[0.18, 0.54 + 0.03 * (idx % 2), shade, 1.0],
        )

        act = spec.add_actuator(
            name=f"act_{jname}",
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.ctrlrange = [lo, hi]
        act.ctrllimited = True
        act.forcerange = [-kp, kp]
        act.forcelimited = True

        parent = seg
        prev_half = 2.0 * seg_half

    return spec
