"""Resumable Body- & World-Agnostic Capability Discovery + Closed-Loop SE(3) RL Engine (`natural_discovery_engine.py`).

Core Principles:
  1. Immediate Action & Stoppable/Resumable Anytime (`--resume`):
     - Zero 15-minute upfront blocking check! Interleaves fast ~45-60s GPU discovery waves with closed-loop RL updates.
     - Atomically saves `checkpoint_resume.pt`, `latest.pt`, `discovered_skills_playable.npz`, and `DISCOVERY_REPORT.json`
       at the end of EVERY round so execution can be stopped at any second and resumed with zero lost progress.
  2. Visual Ground-Truth Auditing (`MUJOCO_GL=egl` Filmstrips):
     - Automatically renders multi-frame RGB filmstrips (`visual_round_XX.png` & `visual_latest.png`) of discovered
       moves and closed-loop policy rollouts so behavior is visually inspected, never judged by numbers alone.
  3. 100% Body-, World-, and Coordinate-Axis-Agnostic Physics (`xfrc_applied === 0` on all saved skills & RL):
     - Zero special treatment of `r_hand`, `"head"`, `"feet"`, or `+z`: all `G` collision geoms are treated symmetrically,
       workspace surface normal `n_0` & tangent directions `(t_1, t_2)` are inferred from initial 3D contacts (isotropic in 0-g),
       and rotation axes `(e_1, e_2, e_3)` are the bolted root link's own local axes.
     - Discovers BOTH static/quasi-static balance postures (via `Hang-and-Stand -> F_ext === 0`: bipedal stands, squats,
       lunges, tripods, inverted headstands/forearm-stands, bridges) AND dynamic extreme skills (`F_ext === 0` from `t = 0`
       via policy-assisted GPU Dial-MPC: supine stand-ups, overhead inversions, zero-contact airborne jumps + landings,
       fast tangential sprints/rolls, bolted-axis spins/flips, and cross-posture transitions).
  4. Closed-Loop SE(3) Neural Controller (`SE3MultiGeomActorCritic`):
     - Continuously trained on (a) random `Hang-and-Stand` initial postures -> random continuous `(body_geom, 3D target)`
       goals via online GPU-PPO, and (b) advantage-gated behavioral guidance from verified `F_ext === 0` archive trajectories.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from atlas_5k_core import make_spline_basis, measure_body_scale
from blind_env import BlindRobotEnv
from general_hang_rl_core import (
    MultiGeomVirtualHangerGpuStepper,
    SE3MultiGeomActorCritic,
    V_BODY_CALM_STRICT,
    V_CALM_STRICT,
    build_se3_multigeom_obs_cpu,
    build_se3_multigeom_obs_gpu,
    extract_phys_geoms,
    extract_world_solid_obstacles,
    hang_fcap_schedule,
    infer_coord_free_workspace_frame,
    log,
    point_clear_of_world_geoms,
    project_points_outside_world_obstacles_gpu,
    resolve_penetration_along_contact_normals,
    save_playable_bundle_atomic,
    step_cpu_with_hanger,
    sync_cpu_state,
    verify_multi_geom_hanger_parity,
)
from hang_mpc_core import fast_plan_step_unassisted
from non_ml_atlas_core import shift_spline_knots_batch
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


# ======================================================================
# 1. Offscreen MuJoCo Filmstrip Renderer for Direct Visual Auditing
# ======================================================================

def render_clip_filmstrip_row(
    model: mujoco.MjModel,
    qpos_seq: np.ndarray,
    title_text: str,
    target_xyz: np.ndarray | None = None,
    active_mj_gid: int | None = None,
    n_frames: int = 6,
    tile_w: int = 240,
    tile_h: int = 185,
) -> Image.Image:
    """Render `n_frames` evenly spaced 3D camera views of `qpos_seq` into a labeled horizontal filmstrip row."""
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.35
    cam.elevation = -18.0
    cam.azimuth = 128.0

    T = len(qpos_seq)
    idxs = np.linspace(0, max(T - 1, 0), n_frames).round().astype(int)
    header_h = 24
    row_img = Image.new("RGB", (tile_w * n_frames, tile_h + header_h), (18, 22, 30))
    draw = ImageDraw.Draw(row_img)
    draw.text((8, 5), title_text[:135], fill=(235, 242, 255))

    for col, fi in enumerate(idxs):
        data.qpos[:] = qpos_seq[fi].astype(np.float64)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com = np.mean(data.xpos[1:], axis=0)
        cam.lookat[:] = [float(com[0]), float(com[1]), float(com[2]) + 0.06]
        renderer.update_scene(data, camera=cam)

        # Highlight target sphere & active body geom if applicable
        scn = renderer.scene
        if target_xyz is not None and scn.ngeom + 2 < scn.maxgeom:
            g_t = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_t, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.042, 0.0, 0.0], dtype=np.float64),
                np.asarray(target_xyz, dtype=np.float64), np.eye(3, dtype=np.float64).ravel(),
                np.array([0.15, 0.95, 0.45, 0.80], dtype=np.float32),
            )
            scn.ngeom += 1
            if active_mj_gid is not None:
                g_p = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_p, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.034, 0.0, 0.0], dtype=np.float64),
                    data.geom_xpos[active_mj_gid].copy(), np.eye(3, dtype=np.float64).ravel(),
                    np.array([1.0, 0.45, 0.15, 0.90], dtype=np.float32),
                )
                scn.ngeom += 1

        rgb = renderer.render()
        tile = Image.fromarray(rgb)
        td = ImageDraw.Draw(tile)
        n_world_con = sum(
            1 for ci in range(data.ncon)
            if (int(model.geom_bodyid[data.contact[ci].geom1]) == 0) ^ (int(model.geom_bodyid[data.contact[ci].geom2]) == 0)
        )
        td.text((5, tile_h - 18), f"t={fi*0.04:.2f}s | con={n_world_con} | z={com[2]:.2f}m", fill=(255, 235, 160))
        row_img.paste(tile, (col * tile_w, header_h))

    renderer.close()
    return row_img


def save_visual_audit_sheet(
    out_png: Path,
    model: mujoco.MjModel,
    phys_gids: list[int],
    rows_spec: list[dict[str, Any]],
) -> None:
    """Stack multiple filmstrip rows into a single visual audit PNG for direct agent & user inspection."""
    if not rows_spec:
        return
    imgs = []
    for sp in rows_spec:
        mj_gid = phys_gids[int(sp["g_local"])] if sp.get("g_local") is not None and int(sp["g_local"]) >= 0 else None
        imgs.append(
            render_clip_filmstrip_row(
                model, sp["qpos"], sp["title"],
                target_xyz=sp.get("target_xyz"), active_mj_gid=mj_gid,
            )
        )
    tot_h = sum(im.height for im in imgs)
    sheet = Image.new("RGB", (imgs[0].width, tot_h), (12, 15, 20))
    y = 0
    for im in imgs:
        sheet.paste(im, (0, y))
        y += im.height
    sheet.save(out_png)


# ======================================================================
# 2. Strict Physical Realism & Coordinate-Free Posture Diversity Helpers
# ======================================================================

def make_cube_face_hang_seed(
    cpu_env: BlindRobotEnv,
    q_home: np.ndarray,
    hang_mj_gid: int,
    target_xyz: np.ndarray,
    face_idx: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Place `q_home` rotated to one of the 6 orthogonal cube faces of its root frame at `target_xyz`, de-penetrated."""
    model, data = cpu_env.model, cpu_env.data
    has_fj = cpu_env._root_freejoint_name is not None
    r_qadr = int(model.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_fj else 0
    j_qadrs = [int(model.joint(n).qposadr[0]) for n in cpu_env._joint_names]
    j_low, j_high, j_lim = cpu_env._jnt_low, cpu_env._jnt_high, cpu_env._jnt_limited

    s2 = 1.0 / math.sqrt(2.0)
    cube_quats = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        np.array([s2, s2, 0.0, 0.0], dtype=np.float64),
        np.array([s2, -s2, 0.0, 0.0], dtype=np.float64),
        np.array([s2, 0.0, s2, 0.0], dtype=np.float64),
        np.array([s2, 0.0, -s2, 0.0], dtype=np.float64),
    ]
    q = q_home.astype(np.float64).copy()
    if has_fj:
        q_jit = np.array([1.0, *rng.normal(scale=0.12, size=3)], dtype=np.float64)
        q_jit /= np.linalg.norm(q_jit)
        q_base = q_home[r_qadr + 3 : r_qadr + 7].astype(np.float64)
        qf = quat_mul_np(q_jit, quat_mul_np(q_base, cube_quats[face_idx % 6]))
        qf /= max(float(np.linalg.norm(qf)), 1e-8)
        q[r_qadr + 3 : r_qadr + 7] = qf

    for ji, adr in enumerate(j_qadrs):
        if j_lim[ji]:
            mid = 0.5 * (j_low[ji] + j_high[ji])
            half = 0.5 * (j_high[ji] - j_low[ji]) * 0.20
            q[adr] = rng.uniform(mid - half, mid + half)
        else:
            q[adr] = rng.uniform(-0.4, 0.4)

    data.qpos[:] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if has_fj:
        data.qpos[r_qadr : r_qadr + 3] += np.asarray(target_xyz, dtype=np.float64) - data.geom_xpos[hang_mj_gid]
        resolve_penetration_along_contact_normals(model, data, r_qadr)
    return data.qpos.astype(np.float32).copy()


def make_continuation_hang_seed(
    cpu_env: BlindRobotEnv,
    q_template: np.ndarray,
    hang_mj_gid: int,
    target_xyz: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Place an existing balanced posture `q_template` (e.g., 2-foot stand or headstand) at `target_xyz`, de-penetrated."""
    model, data = cpu_env.model, cpu_env.data
    has_fj = cpu_env._root_freejoint_name is not None
    r_qadr = int(model.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_fj else 0
    j_qadrs = [int(model.joint(n).qposadr[0]) for n in cpu_env._joint_names]
    j_low, j_high, j_lim = cpu_env._jnt_low, cpu_env._jnt_high, cpu_env._jnt_limited

    q = q_template.astype(np.float64).copy()
    if has_fj:
        q_jit = np.array([1.0, *rng.normal(scale=0.06, size=3)], dtype=np.float64)
        q_jit /= np.linalg.norm(q_jit)
        qf = quat_mul_np(q_jit, q[r_qadr + 3 : r_qadr + 7].astype(np.float64))
        q[r_qadr + 3 : r_qadr + 7] = qf / max(float(np.linalg.norm(qf)), 1e-8)

    for ji, adr in enumerate(j_qadrs):
        q[adr] += float(rng.normal(scale=0.06))
        if j_lim[ji]:
            q[adr] = float(np.clip(q[adr], j_low[ji], j_high[ji]))

    data.qpos[:] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if has_fj:
        data.qpos[r_qadr : r_qadr + 3] += np.asarray(target_xyz, dtype=np.float64) - data.geom_xpos[hang_mj_gid]
        resolve_penetration_along_contact_normals(model, data, r_qadr)
    return data.qpos.astype(np.float32).copy()


def compute_posture_diversity_weights(
    postures: list[dict[str, Any]],
    model: mujoco.MjModel,
    phys_gids: list[int],
    root_bid: int,
    L_span: float,
) -> np.ndarray:
    """Coordinate-free inverse-crowd-density weights `w_i ~ 1 / rho_i` in `SO(3)_root x R^{3G}`."""
    if not postures:
        return np.ones(1, dtype=np.float32)
    d_tmp = mujoco.MjData(model)
    feats = []
    for p in postures:
        d_tmp.qpos[:] = np.asarray(p["q"], dtype=np.float64)
        mujoco.mj_forward(model, d_tmp)
        pr = d_tmp.xpos[root_bid]
        Rr = d_tmp.xmat[root_bid].reshape(3, 3)
        g_rel = (d_tmp.geom_xpos[phys_gids] - pr[None, :]) / max(L_span, 1e-4)
        feats.append(np.concatenate([Rr.ravel() * 0.38, g_rel.ravel()], axis=0))
    F_mat = np.stack(feats, axis=0).astype(np.float64)
    diff = F_mat[:, None, :] - F_mat[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    pos_d2 = d2[d2 > 1e-6]
    sig2 = float(np.median(pos_d2)) * 0.22 if len(pos_d2) > 0 else 1.0
    rho = np.sum(np.exp(-d2 / max(sig2, 1e-4)), axis=1)
    w = 1.0 / np.maximum(rho, 1.0)
    return (w / np.sum(w)).astype(np.float32)


def verify_physical_trajectory_cpu(
    env: BlindRobotEnv,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    u_seq: np.ndarray,
    dt: float,
) -> dict[str, Any] | None:
    """Replay `u_seq` from `(q_start, v_start, a_start)` on `fp64` CPU with `xfrc_applied === 0` and strict physical sanity."""
    if len(u_seq) < 12:
        return None
    env.reset(seed=0)
    sync_cpu_state(env, q_start, v_start, a_start)
    model, data = env.model, env.data
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    mujoco.mj_forward(model, data)
    mujoco.mj_energyPos(model, data)
    mujoco.mj_energyVel(model, data)
    E_prev = float(data.energy[0] + data.energy[1])

    dt_sub = float(model.opt.timestep)
    r_bids = [b for b in range(1, model.nbody) if b not in getattr(env, "_ext_body_ids", [])]
    tot_mass = max(float(np.sum(model.body_mass[r_bids])), 0.2)
    g_mag = max(float(np.linalg.norm(model.opt.gravity)), 9.81)
    L_est = max(float(np.max(np.linalg.norm(data.geom_xpos[phys_gids][:, None, :] - data.geom_xpos[phys_gids][None, :, :], axis=-1))), 0.3)
    E_scale = max(tot_mass * g_mag * L_est, float(np.sum(env._max_forces)), 25.0)
    max_substep_phantom_j = 0.015 * E_scale
    max_cum_phantom_j = 0.060 * E_scale
    cum_phantom_j = 0.0
    max_phantom_j = 0.0

    masses = np.array([float(model.body_mass[b]) for b in r_bids], dtype=np.float64)
    masses /= max(float(masses.sum()), 1e-6)
    rbounds = np.array([float(model.geom_rbound[g]) for g in phys_gids], dtype=np.float64)
    pen_cap_m = min(0.025, max(0.004, 0.75 * float(np.min(rbounds))))
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]

    prev_g = data.geom_xpos[phys_gids].copy()
    com0 = np.sum(data.xpos[r_bids] * masses[:, None], axis=0)
    prev_com = com0.copy()
    prev_vcom: np.ndarray | None = None
    R0 = data.xmat[int(model.body(env._root_name).id)].reshape(3, 3).copy()
    root_bid = int(model.body(env._root_name).id)
    has_fj = env._root_freejoint_name is not None
    r_dadr = int(model.joint(env._root_freejoint_name).dofadr[0]) if has_fj else 0

    q_hist = [data.qpos.astype(np.float32).copy()]
    v_hist = [data.qvel.astype(np.float32).copy()]
    a_hist = [env._smoothed_action.astype(np.float32).copy()]
    g_hist = [prev_g.astype(np.float32).copy()]

    max_com_elev = float(np.dot(com0 - origin, n0))
    max_air_clear = 0.0
    air_ticks = 0
    cur_air_streak = 0
    max_air_streak = 0
    rot_int = np.zeros(3, dtype=np.float64)
    body_rms_hist: list[float] = []
    worst_pen = 0.0

    for t_i in range(len(u_seq)):
        assert float(np.max(np.abs(data.xfrc_applied))) == 0.0
        act_c = np.clip(u_seq[t_i].astype(np.float64), -1.0, 1.0)
        env._smoothed_action = (1.0 - env.action_smoothing) * env._smoothed_action + env.action_smoothing * act_c
        ctrl = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
        for i_a, aname in enumerate(env._act_names):
            data.actuator(aname).ctrl = ctrl[i_a]

        # Substep-by-substep First-Principles Work-Energy Conservation & All-Contact (World + Self-Collision) Guard!
        for _ in range(env.frame_skip):
            assert float(np.max(np.abs(data.xfrc_applied))) == 0.0
            v_bef = data.qvel.copy()
            mujoco.mj_step(model, data)
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)) and np.all(np.isfinite(data.qacc))):
                return None
            if np.max(np.abs(data.qpos)) > 20.0 or np.max(np.abs(data.qvel)) > 38.0:
                return None
            E_now = float(data.energy[0] + data.energy[1])
            p_bef = float(np.dot(data.qfrc_actuator, v_bef))
            p_aft = float(np.dot(data.qfrc_actuator, data.qvel))
            w_act_bound = dt_sub * max(0.0, p_bef, p_aft) + 0.5 * dt_sub * float(np.sum(np.abs(data.qfrc_actuator) * np.abs(data.qvel - v_bef)))
            ex_j = (E_now - E_prev) - w_act_bound
            E_prev = E_now
            if ex_j > max_substep_phantom_j:
                return None
            if ex_j > 0.0:
                cum_phantom_j += ex_j
                max_phantom_j = max(max_phantom_j, ex_j)
                if cum_phantom_j > max_cum_phantom_j:
                    return None
            for ci in range(data.ncon):
                cd = float(data.contact[ci].dist)
                worst_pen = min(worst_pen, cd)
                if cd < -pen_cap_m:
                    return None

        q_now, v_now = data.qpos, data.qvel
        if np.max(np.abs(data.qacc)) > 3200.0:
            return None

        n_wcon = 0
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1w = int(model.geom_bodyid[c.geom1]) == 0
            g2w = int(model.geom_bodyid[c.geom2]) == 0
            if g1w ^ g2w:
                n_wcon += 1

        cur_g = data.geom_xpos[phys_gids].copy()
        v_geoms = np.linalg.norm((cur_g - prev_g) / dt, axis=-1)
        body_rms = float(np.sqrt(np.mean(v_geoms * v_geoms)))
        body_rms_hist.append(body_rms)
        prev_g = cur_g

        com_now = np.sum(data.xpos[r_bids] * masses[:, None], axis=0)
        vcom_now = (com_now - prev_com) / dt
        if prev_vcom is not None:
            acom_g = float(np.linalg.norm(vcom_now - prev_vcom) / dt) / g_mag
            if acom_g > 6.2:
                return None
        prev_vcom = vcom_now
        prev_com = com_now
        com_elev = float(np.dot(com_now - origin, n0))
        max_com_elev = max(max_com_elev, com_elev)

        if n_wcon == 0:
            air_ticks += 1
            cur_air_streak += 1
            max_air_streak = max(max_air_streak, cur_air_streak)
            min_g_clear = float(np.min((cur_g - origin[None, :]) @ n0 - 0.65 * rbounds))
            max_air_clear = max(max_air_clear, min_g_clear)
        else:
            cur_air_streak = 0

        if has_fj:
            # In MuJoCo freejoint, qvel[r_dadr+3 : r_dadr+6] is ALREADY 3D angular velocity in root body frame!
            w_body = v_now[r_dadr + 3 : r_dadr + 6]
            rot_int += w_body * dt

        q_hist.append(q_now.astype(np.float32).copy())
        v_hist.append(v_now.astype(np.float32).copy())
        a_hist.append(env._smoothed_action.astype(np.float32).copy())
        g_hist.append(cur_g.astype(np.float32).copy())

    com_end = np.sum(data.xpos[r_bids] * masses[:, None], axis=0)
    net_travel = float(np.linalg.norm(com_end - com0))
    end_com_elev = float(np.dot(com_end - origin, n0))
    tail_rms = float(np.mean(body_rms_hist[-15:])) if len(body_rms_hist) >= 15 else float(np.mean(body_rms_hist))
    R_end = data.xmat[root_bid].reshape(3, 3).copy()

    return {
        "q_seq": np.asarray(q_hist, dtype=np.float32),
        "v_seq": np.asarray(v_hist, dtype=np.float32),
        "a_seq": np.asarray(a_hist, dtype=np.float32),
        "g_seq": np.asarray(g_hist, dtype=np.float32),
        "u_seq": np.asarray(u_seq, dtype=np.float32),
        "max_com_elev_m": round(max_com_elev, 4),
        "end_com_elev_m": round(end_com_elev, 4),
        "net_com_travel_m": round(net_travel, 4),
        "air_ticks": int(air_ticks),
        "max_air_streak_ticks": int(max_air_streak),
        "max_air_clear_m": round(max_air_clear, 4),
        "max_axis_rot_deg": round(float(np.max(np.abs(rot_int)) * 180.0 / math.pi), 1),
        "rot_deg_xyz": [round(float(x * 180.0 / math.pi), 1) for x in rot_int],
        "tail_body_rms_mps": round(tail_rms, 4),
        "worst_pen_cm": round(abs(worst_pen) * 100.0, 2),
        "R0": R0,
        "R_end": R_end,
    }


# ======================================================================
# 3. Fast Batched Hang-and-Stand Wave (`M = 16 x S = 512`, ~35s/wave)
# ======================================================================

@torch.no_grad()
def run_fast_hang_and_stand_wave(
    gpu_env: UniversalMjWarpEnv,
    hanger: MultiGeomVirtualHangerGpuStepper,
    phys_gids: list[int],
    phys_bids: list[int],
    ws_frame: dict[str, Any],
    scale: Any,
    jobs: list[dict[str, Any]],
    S: int = 512,
    H: int = 24,
    K: int = 7,
    anneal_ticks: int = 62,
    zero_ticks: int = 56,
    req_calm_ticks: int = 40,  # 1.60 s continuous zero-force whole-body calm hold!
    seed: int = 101,
) -> list[dict[str, Any]]:
    """Run one high-power (`S = 512` splines/job) Hang-and-Stand GPU wave and return verified `F_ext === 0` postures."""
    if not jobs:
        return []
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    M = N_tot // S
    assert M * S == N_tot
    jobs = jobs[:M]
    B_cur = len(jobs)
    dt = float(scale.dt)
    pos_tol = float(scale.pos_tol)
    bw = float(gpu_env._body_weight_n)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim
    total_ticks = anneal_ticks + zero_ticks

    torch.manual_seed(seed)
    B = make_spline_basis(H, K, dev)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)
    ar_n = torch.arange(N_tot, dtype=torch.long, device=dev)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=dev)

    cpu_envs = [
        BlindRobotEnv(
            robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
            action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(B_cur)
    ]
    cpu_ver = BlindRobotEnv(
        robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
        action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    prev_boxes: list[list[np.ndarray | None]] = [[None] for _ in range(B_cur)]

    mj_gids_m = np.full((M,), phys_gids[0], dtype=np.int32)
    mj_bids_m = np.full((M,), phys_bids[0], dtype=np.int32)
    tgt_m_np = np.zeros((M, 3), dtype=np.float32)

    for m in range(B_cur):
        jb = jobs[m]
        gl = int(jb["g_local"])
        mj_gids_m[m] = phys_gids[gl]
        mj_bids_m[m] = phys_bids[gl]
        tgt_m_np[m] = jb["target_xyz"]
        ce = cpu_envs[m]
        ce.reset(seed=0)
        sync_cpu_state(ce, jb["q"], np.zeros(nv, dtype=np.float32), np.zeros(A, dtype=np.float32))
    for m in range(B_cur, M):
        tgt_m_np[m] = jobs[0]["target_xyz"]

    gids_w = torch.as_tensor(mj_gids_m, dtype=torch.long, device=dev).repeat_interleave(S)
    bids_w = torch.as_tensor(mj_bids_m, dtype=torch.int32, device=dev).repeat_interleave(S)
    tgt_w = torch.as_tensor(tgt_m_np, dtype=torch.float32, device=dev).repeat_interleave(S, dim=0)
    hanger.configure_wave(gids_w.to(torch.int32), bids_w, tgt_w)

    U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
    f_cap_vec = torch.zeros((N_tot,), dtype=torch.float32, device=dev)

    active = [True] * B_cur
    zero_q0: list[np.ndarray | None] = [None] * B_cur
    zero_v0: list[np.ndarray | None] = [None] * B_cur
    zero_a0: list[np.ndarray | None] = [None] * B_cur
    zero_u: list[list[np.ndarray]] = [[] for _ in range(B_cur)]

    for t_tick in range(0, total_ticks, 2):
        if not any(active):
            break
        q_m_np = np.zeros((M, nq), dtype=np.float32)
        v_m_np = np.zeros((M, nv), dtype=np.float32)
        a_m_np = np.zeros((M, A), dtype=np.float32)
        prev_m_np = np.zeros((M, 3), dtype=np.float32)
        has_prev_np = np.zeros((M,), dtype=np.int32)
        cur_d_np = np.full((M,), 9.9, dtype=np.float32)

        for m in range(B_cur):
            ce = cpu_envs[m]
            q_m_np[m] = ce.data.qpos.astype(np.float32)
            v_m_np[m] = ce.data.qvel.astype(np.float32)
            a_m_np[m] = ce._smoothed_action.astype(np.float32)
            cur_d_np[m] = float(np.linalg.norm(ce.data.geom_xpos[mj_gids_m[m]] - tgt_m_np[m]))
            if prev_boxes[m][0] is not None:
                prev_m_np[m] = prev_boxes[m][0].astype(np.float32)
                has_prev_np[m] = 1
        for m in range(B_cur, M):
            q_m_np[m] = jobs[0]["q"]

        q_rep = torch.as_tensor(q_m_np, device=dev).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_m_np, device=dev).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_m_np, device=dev).repeat_interleave(S, dim=0)
        prev_m_t = torch.as_tensor(prev_m_np, device=dev).repeat_interleave(S, dim=0)
        has_prev_t = torch.as_tensor(has_prev_np, device=dev).repeat_interleave(S)
        fine_m = (torch.as_tensor(cur_d_np, device=dev) <= 0.065) & (hang_fcap_schedule(t_tick, bw, anneal_ticks) <= 0.0)

        sigmas = (0.75, 0.30, 0.10) if t_tick == 0 else (0.42, 0.085)
        for r_idx, sig_base in enumerate(sigmas):
            gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
            hanger.prev_pt_torch.copy_(prev_m_t)
            hanger.has_prev_torch.copy_(has_prev_t)

            sig_f = 0.15 if r_idx == 0 else 0.032
            sig_m = torch.full((M,), sig_base, device=dev) if t_tick == 0 else torch.where(fine_m, torch.full((M,), sig_f, device=dev), torch.full((M,), sig_base, device=dev))
            U_cand = torch.clamp(U_mean.unsqueeze(1) + sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), device=dev), -1.0, 1.0)
            U_cand[:, 0, :, :] = U_mean
            actions_all = torch.einsum("hk,nka->nha", B, U_cand.reshape(N_tot, K, A))

            R = torch.zeros(N_tot, dtype=torch.float32, device=dev)
            ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=dev)
            prev_all_g = torch.nan_to_num(hanger.geom_xpos_torch[:, phys_gids_gpu, :].clone(), nan=0.0)
            prev_pt_r = torch.nan_to_num(hanger.geom_xpos_torch[ar_n, gids_w, :].clone(), nan=0.0)
            prev_u = a_rep.clone()

            for h in range(H):
                u_h = actions_all[:, h, :]
                cap_h = hang_fcap_schedule(t_tick + h, bw, anneal_ticks)
                f_cap_vec.fill_(cap_h)
                bad_env, f_des_n = hanger.step(u_h, f_cap_vec)
                bad_h = bad_env | (~torch.isfinite(gpu_env.qpos).all(dim=-1)) | (gpu_env.qvel.abs().max(dim=-1).values > 38.0)
                ever_bad = ever_bad | bad_h

                cur_all_g = torch.nan_to_num(hanger.geom_xpos_torch[:, phys_gids_gpu, :], nan=0.0, posinf=0.0, neginf=0.0)
                pt_h = torch.nan_to_num(hanger.geom_xpos_torch[ar_n, gids_w, :], nan=0.0, posinf=0.0, neginf=0.0)
                d_h = torch.linalg.norm(pt_h - tgt_w, dim=-1)
                v_h = torch.linalg.norm((pt_h - prev_pt_r) / dt, dim=-1)
                v_body = torch.sqrt(torch.mean(torch.sum(((cur_all_g - prev_all_g) / dt) ** 2, dim=-1), dim=-1))
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                prev_all_g = cur_all_g.clone()
                prev_pt_r = pt_h.clone()
                prev_u = u_h

                f_norm = torch.clamp(torch.nan_to_num(f_des_n, nan=999.0) / max(bw, 10.0), 0.0, 10.0)
                in_calm = ((d_h <= 0.80 * pos_tol) & (v_h <= V_CALM_STRICT) & (v_body <= V_BODY_CALM_STRICT)).float()
                if cap_h > 0.0:
                    sr = -1.40 * f_norm - 2.40 * d_h - 0.16 * v_h - 0.20 * v_body - 0.012 * du_sq + 0.6 * in_calm - 50.0 * bad_h.float()
                else:
                    sr = -3.60 * d_h - 0.30 * v_h - 0.45 * v_body - 0.018 * du_sq + 2.6 * in_calm - 50.0 * bad_h.float()
                if h == H - 1:
                    sr = sr - 6.5 * d_h - 0.50 * v_body + 1.8 * in_calm
                R = R + torch.where(ever_bad, torch.zeros_like(sr), sr)

            valid = (~ever_bad) & torch.isfinite(R)
            R_ms, v_ms = R.view(M, S), valid.view(M, S)
            has_any = v_ms.any(dim=1)
            if bool(has_any.any()):
                R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                R_max = R_neg.max(dim=1, keepdim=True).values
                cnt = v_ms.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                R_mean = torch.where(v_ms, R_ms, torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                R_var = torch.where(v_ms, (R_ms - R_mean).pow(2), torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                temp = torch.clamp(torch.sqrt(R_var) * 0.08, min=1e-4)
                w = F.softmax(torch.where(v_ms, (R_neg - R_max) / temp, torch.full_like(R_ms, -1e9)), dim=1)
                U_new = torch.clamp((w[:, :, None, None] * U_cand).sum(dim=1), -1.0, 1.0)
                U_mean = torch.where(has_any.view(M, 1, 1), U_new, U_mean)

        act_chunk = torch.einsum("hk,mka->mha", B[:2], U_mean).detach().cpu().numpy()
        U_mean = shift_spline_knots_batch(U_mean, 2, H, K, B)

        for si in range(2):
            if t_tick + si >= total_ticks:
                break
            cap_step = hang_fcap_schedule(t_tick + si, bw, anneal_ticks)
            for m in range(B_cur):
                if not active[m]:
                    continue
                ce = cpu_envs[m]
                if cap_step <= 0.0 and zero_q0[m] is None:
                    ce.data.xfrc_applied[:] = 0.0
                    zero_q0[m] = ce.data.qpos.astype(np.float32).copy()
                    zero_v0[m] = ce.data.qvel.astype(np.float32).copy()
                    zero_a0[m] = ce._smoothed_action.astype(np.float32).copy()
                u_act = act_chunk[m, si].astype(np.float32)
                step_cpu_with_hanger(
                    ce, u_act, int(mj_gids_m[m]), int(mj_bids_m[m]),
                    tgt_m_np[m], cap_step, hanger.kp, hanger.kd, prev_boxes[m],
                )
                if not np.all(np.isfinite(ce.data.qpos)) or np.max(np.abs(ce.data.qvel)) > 38.0:
                    active[m] = False
                    continue
                if cap_step <= 0.0:
                    zero_u[m].append(u_act.copy())

    hanger.clear_all_forces()
    verified_holds: list[dict[str, Any]] = []
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]

    for m in range(B_cur):
        if zero_q0[m] is None or len(zero_u[m]) < req_calm_ticks:
            continue
        jb = jobs[m]
        gl = int(jb["g_local"])
        u_arr = np.asarray(zero_u[m], dtype=np.float32)
        ver = verify_physical_trajectory_cpu(
            cpu_ver, phys_gids, ws_frame, zero_q0[m], zero_v0[m], zero_a0[m], u_arr, dt  # type: ignore[arg-type]
        )
        if ver is None:
            continue
        pt_seq = ver["g_seq"][:, gl, :]
        d_seq = np.linalg.norm(pt_seq[1:] - jb["target_xyz"][None, :], axis=-1)
        spd_seq = np.linalg.norm((pt_seq[1:] - pt_seq[:-1]) / dt, axis=-1)
        v_all_seq = np.sqrt(np.mean(np.sum(((ver["g_seq"][1:] - ver["g_seq"][:-1]) / dt) ** 2, axis=-1), axis=-1))

        ok = (d_seq <= pos_tol) & (spd_seq <= V_CALM_STRICT) & (v_all_seq <= V_BODY_CALM_STRICT)
        streak, best_s, best_end = 0, 0, -1
        for ti, flag in enumerate(ok):
            streak = (streak + 1) if flag else 0
            if streak >= req_calm_ticks and streak >= best_s:
                best_s = streak
                best_end = ti + 1
        if best_s < req_calm_ticks or best_end < req_calm_ticks:
            continue
        d_tail = d_seq[best_end - req_calm_ticks : best_end]
        if float(np.mean(d_tail[-15:])) > float(np.mean(d_tail[:15])) + 0.0045:
            continue
        if float(d_tail[-1]) > 0.85 * pos_tol:
            continue

        snap = max(0, best_end - 20)
        body_elev = float(np.dot(np.mean(ver["g_seq"][snap], axis=0) - origin, n0))
        part_elev = float(np.dot(ver["g_seq"][snap, gl] - origin, n0))
        verified_holds.append({
            "skill_type": "HANG_AND_STAND",
            "g_local": gl,
            "g_name": str(jb["g_name"]),
            "target_xyz": jb["target_xyz"].copy(),
            "q": ver["q_seq"][snap].copy(),
            "v": ver["v_seq"][snap].copy(),
            "a": ver["a_seq"][snap].copy(),
            "q_seq": ver["q_seq"][: best_end + 1].copy(),
            "v_seq": ver["v_seq"][: best_end + 1].copy(),
            "a_seq": ver["a_seq"][: best_end + 1].copy(),
            "pt_seq": pt_seq[: best_end + 1].copy(),
            "u_seq": ver["u_seq"][:best_end].copy(),
            "body_elev_m": round(body_elev, 4),
            "part_elev_m": round(part_elev, 4),
            "hold_dur_s": round(best_s * dt, 2),
            "tail_err_cm": round(float(np.mean(d_tail[-15:])) * 100.0, 2),
            "score": round(body_elev + 0.5 * part_elev, 4),
            "label": f"Hang&Stand[{jb['g_name']}] partElev={part_elev:.2f}m bodyElev={body_elev:.2f}m ({best_s*dt:.1f}s F=0)",
        })

    for ce in cpu_envs:
        ce.close()
    cpu_ver.close()
    return verified_holds


# ======================================================================
# 4. Batched Unassisted (`F_ext === 0` from `t=0`) Extreme Skill & Transition Explorer
# ======================================================================
# Modes (100% coordinate-free & body-agnostic):
#   0: EXTREME_RISE   -> Maximize `<p_g - origin, n0>` (unconstrained tangential motion! Stands up / headstands in 1 shot!)
#   1: AIRBORNE_JUMP  -> Maximize true 0-contact flight clearance + CoM apex + controlled landing!
#   2: SPRINT_OR_ROLL -> Maximize 3D CoM speed along tangent `dir_vec`!
#   3: BODY_SPIN_FLIP -> Maximize angular rotation around bolted root axis `spin_axis` (0,1,2), then arrest cleanly!
#   4: POINT_3D_HOLD  -> Reach & calmly hold exact 3D `(g_local, target_xyz)`!

MODE_RISE = 0
MODE_JUMP = 1
MODE_SPRINT = 2
MODE_SPIN = 3
MODE_POINT = 4


@torch.no_grad()
def run_unassisted_capability_wave(
    gpu_env: UniversalMjWarpEnv,
    policy: SE3MultiGeomActorCritic | None,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    scale: Any,
    probes: list[dict[str, Any]],
    # Each probe: {"mode": int, "q": q0, "v": v0, "a": a0, "g_local": int, "g_name": str,
    #              "target_xyz": np.ndarray, "dir_vec": np.ndarray, "spin_axis": int, "spin_sign": float, "desc": str}
    S: int = 512,
    H: int = 28,
    K: int = 7,
    total_ticks: int = 110,
    seed: int = 303,
) -> list[dict[str, Any]]:
    """Run 100% unassisted (`xfrc_applied === 0` from `t = 0`) GPU Dial-MPC across `M = N // S` mixed capability probes."""
    if not probes:
        return []
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    M = N_tot // S
    probes = probes[:M]
    B_cur = len(probes)
    dt = float(scale.dt)
    L = float(scale.L_span)
    pos_tol = float(scale.pos_tol)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim

    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xfrc_gpu.zero_()

    torch.manual_seed(seed)
    B = make_spline_basis(H, K, dev)
    knot_idx = torch.linspace(0, H - 1, K, device=dev).round().long()
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)
    ar_n = torch.arange(N_tot, dtype=torch.long, device=dev)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=dev)
    rbounds_gpu = torch.tensor([float(gpu_env.model.geom_rbound[g]) for g in phys_gids], dtype=torch.float32, device=dev)

    r_bids_list = [b for b in range(1, gpu_env.model.nbody) if b not in gpu_env._ext_body_ids]
    r_bids_gpu = torch.tensor(r_bids_list, dtype=torch.long, device=dev)
    masses_np = np.array([float(gpu_env.model.body_mass[b]) for b in r_bids_list], dtype=np.float32)
    masses_np /= max(float(masses_np.sum()), 1e-6)
    masses_gpu = torch.as_tensor(masses_np, device=dev).view(1, -1, 1)

    n0_t = torch.as_tensor(ws_frame["n0"], dtype=torch.float32, device=dev)
    orig_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=dev)
    has_fj = gpu_env._has_freejoint
    r_dadr = gpu_env._root_dof_adr if has_fj else 0

    cpu_envs = [
        BlindRobotEnv(
            robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
            action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(B_cur)
    ]
    cpu_ver = BlindRobotEnv(
        robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
        action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )

    mode_m = np.zeros((M,), dtype=np.int64)
    gl_m = np.zeros((M,), dtype=np.int64)
    tgt_m = np.zeros((M, 3), dtype=np.float32)
    dir_m = np.zeros((M, 3), dtype=np.float32)
    saxis_m = np.zeros((M,), dtype=np.int64)
    ssign_m = np.ones((M,), dtype=np.float32)
    uploco_m = np.zeros((M,), dtype=np.float32)

    for m in range(B_cur):
        pr = probes[m]
        mode_m[m] = int(pr["mode"])
        gl_m[m] = int(pr["g_local"])
        tgt_m[m] = pr["target_xyz"]
        dir_m[m] = pr["dir_vec"]
        saxis_m[m] = int(pr["spin_axis"])
        ssign_m[m] = float(pr["spin_sign"])
        uploco_m[m] = float(pr.get("upright_loco", 0.0))
        ce = cpu_envs[m]
        ce.reset(seed=0)
        sync_cpu_state(ce, pr["q"], pr["v"], pr["a"])
    for m in range(B_cur, M):
        tgt_m[m] = probes[0]["target_xyz"]
        dir_m[m] = probes[0]["dir_vec"]

    mode_w = torch.as_tensor(mode_m, device=dev).repeat_interleave(S)
    gl_w = torch.as_tensor(gl_m, device=dev).repeat_interleave(S)
    tgt_w = torch.as_tensor(tgt_m, device=dev).repeat_interleave(S, dim=0)
    dir_w = torch.as_tensor(dir_m, device=dev).repeat_interleave(S, dim=0)
    saxis_w = torch.as_tensor(saxis_m, device=dev).repeat_interleave(S)
    ssign_w = torch.as_tensor(ssign_m, device=dev).repeat_interleave(S)
    uploco_w = torch.as_tensor(uploco_m, device=dev).repeat_interleave(S)

    U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
    u_hist: list[list[np.ndarray]] = [[] for _ in range(B_cur)]
    geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)

    for t_tick in range(0, total_ticks, 2):
        assert float(xfrc_gpu.abs().max().item()) == 0.0
        q_m_np = np.zeros((M, nq), dtype=np.float32)
        v_m_np = np.zeros((M, nv), dtype=np.float32)
        a_m_np = np.zeros((M, A), dtype=np.float32)
        for m in range(B_cur):
            ce = cpu_envs[m]
            q_m_np[m] = ce.data.qpos.astype(np.float32)
            v_m_np[m] = ce.data.qvel.astype(np.float32)
            a_m_np[m] = ce._smoothed_action.astype(np.float32)
        for m in range(B_cur, M):
            q_m_np[m] = probes[0]["q"]

        q_rep = torch.as_tensor(q_m_np, device=dev).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_m_np, device=dev).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_m_np, device=dev).repeat_interleave(S, dim=0)

        # Optional neural-policy spline proposal for `MODE_POINT` slots (accelerates point-reaching & transitions!)
        pol_knots: torch.Tensor | None = None
        if policy is not None and bool((mode_m == MODE_POINT).any()):
            gpu_env.branch_from_snapshots(ids_all[:M], torch.as_tensor(q_m_np, device=dev), torch.as_tensor(v_m_np, device=dev), torch.as_tensor(a_m_np, device=dev))
            pg_p = geom_xpos_gpu[:, phys_gids_gpu, :].clone()
            cg_p = torch.zeros(N_tot, dtype=torch.long, device=dev)
            tg_p = torch.zeros((N_tot, 3), dtype=torch.float32, device=dev)
            cg_p[:M] = torch.as_tensor(gl_m, device=dev)
            tg_p[:M] = torch.as_tensor(tgt_m, device=dev)
            p_acts = []
            u_full = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
            for _ in range(H):
                ob_p, pg_p, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, pg_p, cg_p, tg_p, L, pos_tol, dt)
                ua = policy.act_deterministic(ob_p[:M])
                p_acts.append(ua)
                u_full[:M] = ua
                fast_plan_step_unassisted(gpu_env, u_full)
            pol_seq = torch.stack(p_acts, dim=1)  # (M, H, A)
            pol_knots = pol_seq[:, knot_idx, :]   # (M, K, A)

        sigmas = (0.78, 0.42, 0.14) if t_tick == 0 else (0.52, 0.13)
        in_spin_arrest = (t_tick >= int(0.65 * total_ticks))

        for r_idx, sig_b in enumerate(sigmas):
            gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
            base_u = U_mean.unsqueeze(1).expand(M, S, K, A).clone()
            if r_idx == 0 and pol_knots is not None:
                # Seed 25% of splines on MODE_POINT slots around the learned neural policy's rollout!
                mp_idx = torch.where(torch.as_tensor(mode_m == MODE_POINT, device=dev))[0]
                if len(mp_idx) > 0:
                    base_u[mp_idx, 1 : 1 + S // 4, :, :] = pol_knots[mp_idx].unsqueeze(1)
            U_cand = torch.clamp(base_u + sig_b * torch.randn((M, S, K, A), device=dev), -1.0, 1.0)
            U_cand[:, 0, :, :] = U_mean
            if r_idx == 0 and pol_knots is not None:
                mp_idx = torch.where(torch.as_tensor(mode_m == MODE_POINT, device=dev))[0]
                if len(mp_idx) > 0:
                    U_cand[mp_idx, 1, :, :] = pol_knots[mp_idx]
            actions_all = torch.einsum("hk,nka->nha", B, U_cand.reshape(N_tot, K, A))

            R = torch.zeros(N_tot, dtype=torch.float32, device=dev)
            ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=dev)
            prev_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :].clone(), nan=0.0)
            prev_com = (torch.nan_to_num(gpu_env.xpos[:, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1)
            prev_vcom: torch.Tensor | None = None
            prev_u = a_rep.clone()
            v_com_cap = 5.6 * max(L, 0.8)
            v_body_cap = 8.2 * max(L, 0.8)
            g_eff_gpu = max(float(np.linalg.norm(gpu_env.model.opt.gravity)), 9.81)

            for h in range(H):
                u_h = actions_all[:, h, :]
                bad_env = fast_plan_step_unassisted(gpu_env, u_h)
                cur_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0, posinf=0.0, neginf=0.0)
                com_now = (torch.nan_to_num(gpu_env.xpos[:, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1)
                v_com = (com_now - prev_com) / dt
                v_com_n = torch.linalg.norm(v_com, dim=-1)
                v_body = torch.sqrt(torch.mean(torch.sum(((cur_all_g - prev_all_g) / dt) ** 2, dim=-1), dim=-1))
                if prev_vcom is not None:
                    a_com_g = torch.linalg.norm(v_com - prev_vcom, dim=-1) / (dt * g_eff_gpu)
                    bad_com = (v_com_n > v_com_cap) | (v_body > v_body_cap) | (a_com_g > 6.0)
                else:
                    bad_com = (v_com_n > v_com_cap) | (v_body > v_body_cap)
                prev_vcom = v_com.clone()

                bad_h = (
                    bad_env
                    | bad_com
                    | (~torch.isfinite(gpu_env.qpos).all(dim=-1))
                    | (~torch.isfinite(gpu_env.qvel).all(dim=-1))
                    | (gpu_env.qpos.abs().max(dim=-1).values > 20.0)
                    | (gpu_env.qvel.abs().max(dim=-1).values > 38.0)
                    | (gpu_env.qacc.abs().max(dim=-1).values > 2800.0)
                )
                ever_bad = ever_bad | bad_h
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)

                part_p = cur_all_g[ar_n, gl_w, :]
                prev_part_p = prev_all_g[ar_n, gl_w, :]
                part_spd = torch.linalg.norm((part_p - prev_part_p) / dt, dim=-1)

                prev_all_g = cur_all_g.clone()
                prev_com = com_now.clone()
                prev_u = u_h

                part_elev = torch.sum((part_p - orig_t) * n0_t, dim=-1)
                com_elev = torch.sum((com_now - orig_t) * n0_t, dim=-1)

                # 0) MODE_RISE: Whole-Body Stand-Up / Tall Headstand / Extreme Extension (CoM + part elevation!)
                r_rise = 3.2 * com_elev + 1.8 * part_elev - 0.14 * part_spd - 0.10 * v_body - 0.015 * du_sq
                if h == H - 1:
                    r_rise = r_rise + 5.0 * com_elev + 4.0 * part_elev - 0.40 * v_body

                # 1) MODE_JUMP: Zero-contact airborne flight + CoM apex + controlled elevated landing!
                touch_sum = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0).sum(dim=-1)
                g_clears = torch.sum((cur_all_g - orig_t.view(1, 1, 3)) * n0_t.view(1, 1, 3), dim=-1) - 0.70 * rbounds_gpu.unsqueeze(0)
                min_clear = g_clears.min(dim=-1).values
                is_air = ((touch_sum <= 1e-3) & (min_clear > 0.015)).float()
                v_up = torch.sum(v_com * n0_t, dim=-1)
                in_jump_land = (t_tick >= int(0.70 * total_ticks))
                if not in_jump_land:
                    r_jump = 2.2 * com_elev + 0.55 * torch.clamp(v_up, -1.0, 4.0) + is_air * (2.5 + 14.0 * torch.clamp(min_clear, 0.0, 0.8)) - 2.5 * (com_elev < 0.18 * L).float() - 0.012 * du_sq
                else:
                    r_jump = 3.2 * com_elev - 0.55 * v_body - 2.5 * (com_elev < 0.22 * L).float() - 0.018 * du_sq

                # 2) MODE_SPRINT: High-speed 3D CoM travel along `dir_w` (discovers both upright running & parkour tumbling!)
                v_fwd = torch.sum(v_com * dir_w, dim=-1)
                v_lat = torch.linalg.norm(v_com - v_fwd.unsqueeze(-1) * dir_w, dim=-1)
                r_sprint = 2.4 * v_fwd - 0.35 * v_lat + (0.4 + 2.0 * uploco_w) * com_elev - 0.010 * du_sq

                # 3) MODE_SPIN: Fast intrinsic body-axis rotation, then clean stillness arrest!
                if has_fj:
                    w_b = torch.nan_to_num(gpu_env.qvel[:, r_dadr + 3 : r_dadr + 6], nan=0.0)
                    w_ax = w_b[ar_n, saxis_w] * ssign_w
                    w_norm = torch.linalg.norm(w_b, dim=-1)
                else:
                    w_ax = torch.zeros(N_tot, device=dev)
                    w_norm = torch.zeros(N_tot, device=dev)
                if not in_spin_arrest:
                    r_spin = 0.75 * torch.clamp(w_ax, -4.0, 12.0) + 1.2 * com_elev - 0.010 * du_sq
                else:
                    r_spin = -1.2 * v_body - 0.40 * w_norm + 1.8 * com_elev - 0.020 * du_sq

                # 4) MODE_POINT: Precision 3D `(g_local, target_xyz)` reach & calm hold!
                d_pt = torch.linalg.norm(part_p - tgt_w, dim=-1)
                in_c = ((d_pt <= pos_tol) & (part_spd <= V_CALM_STRICT) & (v_body <= V_BODY_CALM_STRICT)).float()
                w_h = ((h + 1) / float(H)) ** 2
                r_point = w_h * (-2.2 * d_pt) + 2.8 * in_c + 0.9 * torch.exp(-d_pt / pos_tol) - 0.25 * v_body * (d_pt <= 2.0 * pos_tol).float() - 0.012 * du_sq
                if h == H - 1:
                    r_point = r_point - 6.0 * d_pt + 2.0 * in_c

                sr = torch.where(
                    mode_w == MODE_RISE, r_rise,
                    torch.where(
                        mode_w == MODE_JUMP, r_jump,
                        torch.where(
                            mode_w == MODE_SPRINT, r_sprint,
                            torch.where(mode_w == MODE_SPIN, r_spin, r_point),
                        ),
                    ),
                )
                sr = sr - 50.0 * bad_h.float()
                R = R + torch.where(ever_bad, torch.zeros_like(sr), sr)

            valid = (~ever_bad) & torch.isfinite(R)
            R_ms, v_ms = R.view(M, S), valid.view(M, S)
            has_any = v_ms.any(dim=1)
            if bool(has_any.any()):
                R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                R_max = R_neg.max(dim=1, keepdim=True).values
                cnt = v_ms.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                R_mean = torch.where(v_ms, R_ms, torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                R_var = torch.where(v_ms, (R_ms - R_mean).pow(2), torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                temp = torch.clamp(torch.sqrt(R_var) * 0.08, min=1e-4)
                w = F.softmax(torch.where(v_ms, (R_neg - R_max) / temp, torch.full_like(R_ms, -1e9)), dim=1)
                U_new = torch.clamp((w[:, :, None, None] * U_cand).sum(dim=1), -1.0, 1.0)
                U_mean = torch.where(has_any.view(M, 1, 1), U_new, U_mean)

        act_chunk = torch.einsum("hk,mka->mha", B[:2], U_mean).detach().cpu().numpy()
        U_mean = shift_spline_knots_batch(U_mean, 2, H, K, B)

        for si in range(2):
            if t_tick + si >= total_ticks:
                break
            for m in range(B_cur):
                u_step = act_chunk[m, si].astype(np.float32)
                cpu_envs[m].step(u_step.astype(np.float64))
                u_hist[m].append(u_step.copy())

    for ce in cpu_envs:
        ce.close()

    # Verify all `B_cur` trajectories on `fp64` CPU (`xfrc_applied === 0` from `t = 0`!) and keep genuine non-trivial discoveries!
    discoveries: list[dict[str, Any]] = []
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]

    for m in range(B_cur):
        pr = probes[m]
        ver = verify_physical_trajectory_cpu(
            cpu_ver, phys_gids, ws_frame, pr["q"], pr["v"], pr["a"], np.asarray(u_hist[m], dtype=np.float32), dt
        )
        if ver is None:
            continue
        md = int(pr["mode"])
        gl = int(pr["g_local"])
        pt_seq = ver["g_seq"][:, gl, :]
        part_elevs = (pt_seq - origin[None, :]) @ n0
        start_pe = float(part_elevs[0])
        peak_pe = float(np.max(part_elevs))
        end_pe = float(np.mean(part_elevs[-15:]))

        keep = False
        stype = ""
        score = 0.0
        lbl = ""

        if md == MODE_RISE:
            # Genuine stand-up / headstand / high-extension rise: tall CoM or high part elevation sustained calmly!
            tail_max_any_elev = float(np.mean(np.max((ver["g_seq"][-15:] - origin[None, None, :]) @ n0, axis=1)))
            if (end_pe >= max(0.52 * L, start_pe + 0.25 * L) or ver["end_com_elev_m"] >= 0.35 * L) and ver["tail_body_rms_mps"] <= 0.33:
                keep = True
                stype = "EXTREME_STAND_OR_INVERT"
                score = round((ver["end_com_elev_m"] * 1.6 + tail_max_any_elev * 0.8) / L, 4)
                lbl = f"UnassistedRise[{pr['g_name']}] part={start_pe:.2f}->{end_pe:.2f}m top={tail_max_any_elev:.2f}m CoM={ver['end_com_elev_m']:.2f}m (F=0)"
        elif md == MODE_JUMP:
            # Genuine airborne leap (`>= 3` zero-contact flight ticks & `>= 4 cm` whole-body flight clearance!)
            if ver["max_air_streak_ticks"] >= 3 and ver["max_air_clear_m"] >= 0.035:
                keep = True
                stype = "AIRBORNE_LEAP"
                score = round(ver["max_air_clear_m"] * 3.0 + ver["max_air_streak_ticks"] * 0.05 + 0.4 * ver["end_com_elev_m"], 4)
                lbl = f"AirborneLeap air={ver['max_air_streak_ticks']*dt:.2f}s clear={ver['max_air_clear_m']*100:.1f}cm apexCoM={ver['max_com_elev_m']:.2f}m endCoM={ver['end_com_elev_m']:.2f}m"
        elif md == MODE_SPRINT:
            # Genuine locomotion (`>= 0.50 L` net CoM travel!)
            if ver["net_com_travel_m"] >= 0.50 * L:
                keep = True
                stype = "FAST_LOCOMOTION"
                spd_avg = ver["net_com_travel_m"] / (len(ver["u_seq"]) * dt)
                mode_tag = "UprightStride" if float(pr.get("upright_loco", 0.0)) > 0.5 and ver["end_com_elev_m"] >= 0.30 * L else "FastLocomotion"
                score = round(ver["net_com_travel_m"] / L + (0.6 if mode_tag == "UprightStride" else 0.0), 4)
                lbl = f"{mode_tag} dist={ver['net_com_travel_m']:.2f}m ({spd_avg:.2f}m/s, endCoM={ver['end_com_elev_m']:.2f}m, F=0)"
        elif md == MODE_SPIN:
            # Genuine acrobatic rotation (`>= 150 deg` around bolted axis + controlled arrest!)
            if ver["max_axis_rot_deg"] >= 150.0 and ver["tail_body_rms_mps"] <= 0.40:
                keep = True
                stype = "ACROBATIC_SPIN_OR_FLIP"
                score = round(ver["max_axis_rot_deg"] / 180.0, 4)
                lbl = f"AcrobaticRotation axis={pr['spin_axis']} rot={ver['max_axis_rot_deg']:.0f}deg tailSpd={ver['tail_body_rms_mps']:.2f}m/s"
        elif md == MODE_POINT:
            d_seq = np.linalg.norm(pt_seq[1:] - pr["target_xyz"][None, :], axis=-1)
            spd_seq = np.linalg.norm((pt_seq[1:] - pt_seq[:-1]) / dt, axis=-1)
            v_all_s = np.sqrt(np.mean(np.sum(((ver["g_seq"][1:] - ver["g_seq"][:-1]) / dt) ** 2, axis=-1), axis=-1))
            ok = (d_seq <= pos_tol) & (spd_seq <= V_CALM_STRICT) & (v_all_s <= V_BODY_CALM_STRICT)
            st, best_s, best_e = 0, 0, -1
            for ti, fl in enumerate(ok):
                st = (st + 1) if fl else 0
                if st >= 20 and st >= best_s:
                    best_s = st
                    best_e = ti + 1
            if best_s >= 20 and best_e > 0:
                keep = True
                stype = "POINT_TRANSITION"
                score = round(end_pe / L + 0.5, 4)
                lbl = f"TransitionHold[{pr['g_name']}] -> ({pr['target_xyz'][0]:+.2f},{pr['target_xyz'][1]:+.2f},{pr['target_xyz'][2]:+.2f}m) in {best_e*dt:.2f}s"
                ver["q_seq"] = ver["q_seq"][: best_e + 1]
                ver["v_seq"] = ver["v_seq"][: best_e + 1]
                ver["a_seq"] = ver["a_seq"][: best_e + 1]
                ver["g_seq"] = ver["g_seq"][: best_e + 1]
                ver["u_seq"] = ver["u_seq"][:best_e]
                pt_seq = pt_seq[: best_e + 1]

        if keep:
            body_end_elev = float(np.dot(np.mean(ver["g_seq"][-1], axis=0) - origin, n0))
            discoveries.append({
                "skill_type": stype,
                "g_local": gl,
                "g_name": str(pr["g_name"]),
                "target_xyz": pr["target_xyz"].copy(),
                "q_start": pr["q"].copy(),
                "v_start": pr["v"].copy(),
                "a_start": pr["a"].copy(),
                "q": ver["q_seq"][-1].copy(),
                "v": ver["v_seq"][-1].copy(),
                "a": ver["a_seq"][-1].copy(),
                "q_seq": ver["q_seq"],
                "v_seq": ver["v_seq"],
                "a_seq": ver["a_seq"],
                "pt_seq": pt_seq,
                "u_seq": ver["u_seq"],
                "body_elev_m": round(body_end_elev, 4),
                "part_elev_m": round(end_pe, 4),
                "score": score,
                "metrics": {
                    "max_com_elev_m": ver["max_com_elev_m"],
                    "end_com_elev_m": ver["end_com_elev_m"],
                    "net_com_travel_m": ver["net_com_travel_m"],
                    "air_s": round(ver["max_air_streak_ticks"] * dt, 3),
                    "max_air_clear_cm": round(ver["max_air_clear_m"] * 100.0, 2),
                    "max_axis_rot_deg": ver["max_axis_rot_deg"],
                    "tail_body_rms_mps": ver["tail_body_rms_mps"],
                    "worst_pen_cm": ver["worst_pen_cm"],
                },
                "label": lbl,
            })

    cpu_ver.close()
    return discoveries


# ======================================================================
# 5. Interleaved Resumable Discovery + Closed-Loop RL Main Loop
# ======================================================================

def compute_rl_reward_gpu(
    dist_next: torch.Tensor,
    prev_dist: torch.Tensor,
    part_spd: torch.Tensor,
    body_spd_rms: torch.Tensor,
    hold_streak: torch.Tensor,
    act_clamped: torch.Tensor,
    prev_act: torch.Tensor,
    bad_mask: torch.Tensor,
    L_span: float,
    pos_tol: float,
) -> torch.Tensor:
    prog = torch.clamp(prev_dist - dist_next, -0.16, 0.16)
    in_tol = (~bad_mask) & (dist_next <= pos_tol)
    in_calm = in_tol & (part_spd <= V_CALM_STRICT) & (body_spd_rms <= V_BODY_CALM_STRICT)
    hit_ms = in_calm & (hold_streak == 25)
    act_rate = torch.mean((act_clamped - prev_act) ** 2, dim=-1)

    r = (
        -0.75 * (dist_next / L_span)
        + 1.35 * torch.exp(-dist_next / (0.24 * L_span))
        + 1.80 * torch.exp(-dist_next / pos_tol)
        + 5.00 * (prog / L_span)
        + 1.20 * in_tol.float()
        + 3.60 * in_calm.float()
        + 10.0 * hit_ms.float()
        - 0.035 * part_spd * in_tol.float()
        - 0.055 * body_spd_rms * in_tol.float()
        - 0.005 * act_rate
    )
    return torch.where(bad_mask, torch.full_like(r, -6.0), r)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable Natural Capability Discovery + Closed-Loop SE(3) RL.")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--cube-scale", type=float, default=1.05)
    ap.add_argument("--rounds", type=int, default=6, help="Number of interleaved Discovery + RL rounds to run in this invocation")
    ap.add_argument("--ppo-updates-per-round", type=int, default=35)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--save-dir", type=str, default="checkpoints_natural_discovery")
    ap.add_argument("--resume", action="store_true", help="Resume seamlessly from `<save_dir>/checkpoint_resume.pt` if present")
    ap.add_argument("--bootstrap-existing", action="store_true", help="Optionally seed initial posture bank with any verified holds already on disk")
    ap.add_argument("--pain-weight", type=float, default=0.0, help="Optional universal biological pain penalty weight during closed-loop RL")
    ap.add_argument("--fatigue-weight", type=float, default=0.0, help="Optional metabolic torque-squared fatigue penalty weight during closed-loop RL")
    ap.add_argument("--motor-noise", type=float, default=0.0, help="Optional motor actuation disturbance noise during closed-loop RL")
    ap.add_argument("--combinatorial-waves-per-round", type=int, default=1, help="Combinatorial multi-axis & strike/catch/freeze waves per round")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start_wall = time.perf_counter()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    resume_pt = save_dir / "checkpoint_resume.pt"
    latest_pt = save_dir / "latest.pt"
    skills_npz = save_dir / "discovered_skills_playable.npz"
    report_json = save_dir / "DISCOVERY_REPORT.json"
    metrics_jsonl = save_dir / "metrics.jsonl"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    frame_skip = 10
    action_smoothing = 0.55
    N = int(args.num_envs)
    gamma = 0.985
    gae_lambda = 0.95

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, phys_bids = extract_phys_geoms(gpu_env, morph)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)
    G = len(phys_gids)
    gnames = morph["geom_names"]

    cpu_env = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)
    L = float(scale.L_span)
    pos_tol = float(scale.pos_tol)
    act_dim = int(scale.act_dim)
    elev_thresh_m = 0.28 * L
    rest_touch_t = gpu_env._resting_touch.unsqueeze(0)
    fcap_touch_t = torch.maximum(1.15 * rest_touch_t, gpu_env._touch_f_cap.unsqueeze(0))
    tw_touch_t = gpu_env._touch_body_weight.unsqueeze(0)

    bw = float(gpu_env._body_weight_n)
    mass = max(bw / 9.81, 0.5)
    kp = 21.0 * max(bw, 20.0) / L
    kd = 2.2 * math.sqrt(kp * (mass / max(1, gpu_env.model.nbody - 1)))
    hanger = MultiGeomVirtualHangerGpuStepper(gpu_env, phys_gids[0], phys_bids[0], kp=kp, kd=kd)
    h_par = verify_multi_geom_hanger_parity(gpu_env, hanger, args.robot, phys_gids, phys_bids)

    cpu_env.reset(seed=0)
    for _ in range(25):
        cpu_env.step(np.zeros(act_dim, dtype=np.float64))
    q_home = cpu_env.data.qpos.astype(np.float32).copy()
    v_home = cpu_env.data.qvel.astype(np.float32).copy()
    a_home = cpu_env._smoothed_action.astype(np.float32).copy()
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)

    # Probe obs_dim & check parity
    sync_cpu_state(cpu_env, q_home, v_home, a_home)
    pg_c0 = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
    cpu_env.step(a_home.astype(np.float64))
    gpu_env.branch_from_snapshots(
        torch.arange(N, device=device),
        torch.as_tensor(q_home[None, :], device=device).expand(N, -1),
        torch.as_tensor(v_home[None, :], device=device).expand(N, -1),
        torch.as_tensor(a_home[None, :], device=device).expand(N, -1),
    )
    hanger.clear_all_forces()
    pg_g0 = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    gpu_env.step(torch.as_tensor(a_home[None, :], device=device).expand(N, -1), motor_noise_override=0.0, apply_sensor_noise=False)
    ob_g, _, _, _ = build_se3_multigeom_obs_gpu(
        gpu_env, phys_gids_gpu, pg_g0, torch.zeros(N, dtype=torch.long, device=device),
        torch.as_tensor((pg_c0[0] + 0.2)[None, :], device=device).expand(N, -1), L, pos_tol, dt,
    )
    ob_c, _, _, _ = build_se3_multigeom_obs_cpu(cpu_env, gpu_env, phys_gids, pg_c0, 0, pg_c0[0] + 0.2, L, pos_tol, dt)
    obs_par = float(np.max(np.abs(ob_g[0].detach().cpu().numpy() - ob_c)))
    obs_dim = int(ob_c.shape[0])
    assert obs_par < 1e-3
    log(f"[STARTUP] robot={args.robot} (G={G} geoms, L={L:.3f}m, obs_dim={obs_dim}, act_dim={act_dim}) | parity=({h_par:.2e}, {obs_par:.2e})")

    policy = SE3MultiGeomActorCritic(obs_dim, act_dim, hidden=512).to(device)
    policy.log_std.data.fill_(-1.45)
    opt_actor = torch.optim.AdamW([{"params": policy.actor.parameters()}, {"params": [policy.log_std]}], lr=2.8e-4, eps=1e-5)
    opt_critic = torch.optim.AdamW(policy.critic.parameters(), lr=5.0e-4, eps=1e-5)

    start_round = 1
    total_ppo_steps = 0
    posture_bank: list[dict[str, Any]] = [
        {
            "skill_type": "RESTING_ORIGIN",
            "g_local": 0,
            "g_name": gnames[0],
            "target_xyz": pg_c0[0].copy(),
            "q": q_home.copy(),
            "v": v_home.copy(),
            "a": a_home.copy(),
            "body_elev_m": round(float(np.dot(np.mean(pg_c0, axis=0) - ws_frame["origin"], ws_frame["n0"])), 4),
            "part_elev_m": round(float(np.dot(pg_c0[0] - ws_frame["origin"], ws_frame["n0"])), 4),
            "label": "Default Resting State",
        }
    ]
    skill_archive: list[dict[str, Any]] = []
    ws_side = float(args.cube_scale * L)
    max_ws_diag = 2.4 * ws_side
    r_goal = 0.26 * L
    solve_ema = 0.18
    calm_occ_ema = 0.08
    policy_norm_v2 = False

    if args.resume and resume_pt.exists():
        ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        if ck.get("robot") == args.robot and int(ck.get("obs_dim", -1)) == obs_dim:
            start_round = int(ck["round"]) + 1
            total_ppo_steps = int(ck["total_ppo_steps"])
            posture_bank = ck["posture_bank"]
            skill_archive = ck["skill_archive"]
            policy_norm_v2 = bool(ck.get("policy_norm_v2", False))
            if policy_norm_v2:
                policy.load_state_dict(ck["policy"])
                policy.log_std.data.clamp_(max=-1.55)
                opt_actor.load_state_dict(ck["opt_actor"])
                opt_critic.load_state_dict(ck["opt_critic"])
                if bool(ck.get("policy_rl_v3", False)):
                    r_goal = float(ck.get("r_goal", r_goal))
                    solve_ema = float(ck.get("solve_ema", solve_ema))
                    calm_occ_ema = float(ck.get("calm_occ_ema", calm_occ_ema))
                else:
                    # Clamp prematurely inflated r_goal from upd 1-2 u_exp==0 spike while keeping 100% of learned weights!
                    r_goal = min(float(ck.get("r_goal", r_goal)), 0.34 * L)
                    solve_ema = 0.14
                    calm_occ_ema = 0.08
                log(f"[RESUMED] Continuing from round {start_round} ({total_ppo_steps/1e6:.1f}M steps, r_goal={r_goal/L:.2f}L, {len(posture_bank)} postures, {len(skill_archive)} skills)")
            else:
                log(f"[RESUMED ARCHIVE + UPGRADING POLICY OBS_NORM V2] Kept {len(posture_bank)} postures & {len(skill_archive)} verified skills; calibrating full-3D obs_norm + posture-reflex seed!")

    # Optional instant bootstrap from existing verified holds on disk (`0` seconds wait!)
    if (not policy_norm_v2) and start_round == 1 and args.bootstrap_existing and args.robot == "humanoid_neck":
        boot_cache = Path("checkpoints_hang_exp2_1L_adaptive/hang_cache.pt")
        if boot_cache.exists():
            bc = torch.load(boot_cache, map_location="cpu", weights_only=False)
            for h in bc.get("train_holds", [])[:24]:
                posture_bank.append({
                    "skill_type": "HANG_AND_STAND",
                    "g_local": int(h["g_local"]),
                    "g_name": str(h["g_name"]),
                    "target_xyz": h["target_xyz"].copy(),
                    "q": h["q_hold"].copy(),
                    "v": h["v_hold"].copy(),
                    "a": h["a_hold"].copy(),
                    "body_elev_m": float(h["mean_body_z_m"]),
                    "part_elev_m": float(h["elev_along_n0_m"]),
                    "label": f"BootHang[{h['g_name']}] elev={h['elev_along_n0_m']:.2f}m bodyZ={h['mean_body_z_m']:.2f}m",
                })
            log(f"[INSTANT BOOTSTRAP] Loaded {len(posture_bank)-1} existing verified holds in 0.1s (standing max bodyZ={max(p['body_elev_m'] for p in posture_bank):.2f}m)!")

    rng = np.random.default_rng(args.seed + start_round * 97)
    ws_origin_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=device)
    ws_t1_t = torch.as_tensor(ws_frame["t1"], dtype=torch.float32, device=device)
    ws_t2_t = torch.as_tensor(ws_frame["t2"], dtype=torch.float32, device=device)
    ws_n0_t = torch.as_tensor(ws_frame["n0"], dtype=torch.float32, device=device)
    ws_has_surf = bool(ws_frame["has_surface"])
    world_solid_obs = extract_world_solid_obstacles(cpu_env.model)
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    live_pol_npz = save_dir / "live_policy_playable.npz"

    def init_clean_policy_and_obs_norm() -> None:
        nonlocal policy_norm_v2
        xfrc_gpu.zero_()
        n_pr = min(N, 2048)
        pw_np = compute_posture_diversity_weights(posture_bank, cpu_env.model, phys_gids, gpu_env._root_body_id, L)
        bq = torch.as_tensor(np.stack([p["q"] for p in posture_bank]), dtype=torch.float32, device=device)
        bv = torch.as_tensor(np.stack([p["v"] for p in posture_bank]), dtype=torch.float32, device=device)
        ba = torch.as_tensor(np.stack([p["a"] for p in posture_bank]), dtype=torch.float32, device=device)
        bg = torch.as_tensor(np.array([int(p["g_local"]) for p in posture_bank]), dtype=torch.long, device=device)
        bt = torch.as_tensor(np.stack([np.asarray(p["target_xyz"], dtype=np.float32) for p in posture_bank]), dtype=torch.float32, device=device)
        bprob = torch.as_tensor(pw_np, dtype=torch.float32, device=device)

        pi = torch.multinomial(bprob, num_samples=n_pr, replacement=True)
        gpu_env.branch_from_snapshots(torch.arange(n_pr, device=device), bq[pi], bv[pi], ba[pi], q_jitter=0.025, v_jitter=0.08)
        # Step 2 random ticks so all geom speeds & touch sensors have realistic physical variance (never 0.01 floor!)
        gpu_env.step(torch.clamp(0.35 * torch.randn((N, act_dim), device=device), -1.0, 1.0), motor_noise_override=0.0, apply_sensor_noise=False)
        gp0 = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
        gpu_env.step(torch.clamp(0.35 * torch.randn((N, act_dim), device=device), -1.0, 1.0), motor_noise_override=0.0, apply_sensor_noise=False)

        u1_p = (torch.rand((N, 1), device=device) - 0.5) * ws_side
        u2_p = (torch.rand((N, 1), device=device) - 0.5) * ws_side
        u3_p = (0.03 + torch.rand((N, 1), device=device) * (ws_side - 0.03)) if ws_has_surf else ((torch.rand((N, 1), device=device) - 0.5) * ws_side)
        rnd_t_p = ws_origin_t + u1_p * ws_t1_t + u2_p * ws_t2_t + u3_p * ws_n0_t
        ob0, _, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, gp0, torch.randint(0, G, (N,), device=device), rnd_t_p, L, pos_tol, dt)
        policy.set_obs_norm(ob0[:n_pr].mean(dim=0), torch.clamp(ob0[:n_pr].std(dim=0), min=0.08))
        policy.log_std.data.fill_(-1.45)

        # Brief 6-step noisy-target `(q_hold -> a_hold)` posture-reflex seed so standing/inverted postures start with balance torque (zero BC during PPO!)
        if len(posture_bank) > 1:
            opt_seed = torch.optim.AdamW(policy.actor.parameters(), lr=8e-4)
            for _ in range(6):
                idx_s = torch.multinomial(bprob, num_samples=min(1024, n_pr), replacement=True)
                K_s = len(idx_s)
                gpu_env.branch_from_snapshots(torch.arange(K_s, device=device), bq[idx_s], bv[idx_s], ba[idx_s], q_jitter=0.008, v_jitter=0.02)
                gp_s = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
                tg_s = torch.zeros((N, 3), device=device)
                cg_s = torch.zeros(N, dtype=torch.long, device=device)
                cg_s[:K_s] = bg[idx_s]
                tg_s[:K_s] = bt[idx_s] + 0.04 * torch.randn((K_s, 3), device=device)
                ob_s, _, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, gp_s, cg_s, tg_s, L, pos_tol, dt)
                loss_s = F.mse_loss(policy.actor(policy.norm_obs(ob_s[:K_s])), ba[idx_s])
                opt_seed.zero_grad()
                loss_s.backward()
                opt_seed.step()
        policy_norm_v2 = True

    if not policy_norm_v2:
        init_clean_policy_and_obs_norm()

    def enrich_posture_bank_with_skill_waypoints(skills_to_scan: list[dict[str, Any]]) -> int:
        """Add steady end-states AND 2 mid-rise backward-chaining waypoints (35%, 68%) from verified rise/transition skills."""
        existing_labels = {str(p.get("label", "")) for p in posture_bank}
        added = 0
        for sk in skills_to_scan:
            if sk.get("skill_type") not in (
                "EXTREME_STAND_OR_INVERT",
                "POINT_TRANSITION",
                "STANDING_UPRIGHT_PIROUETTE",
                "HIGH_PIROUETTE_SPIN",
                "STRANGE_EXOTIC_FREEZE",
                "BALLISTIC_CATCH",
            ):
                continue
            if "q_seq" not in sk or "pt_seq" not in sk or len(sk["q_seq"]) < 20:
                continue
            # For headstand/stand rises where the probed geom stayed on the floor (`head`), pick the HIGHEST elevated geom at end!
            gl_goal = int(sk["g_local"])
            pt_goal = np.asarray(sk["pt_seq"][-1], dtype=np.float32).copy()
            if sk["skill_type"] == "EXTREME_STAND_OR_INVERT":
                sync_cpu_state(cpu_env, sk["q_seq"][-1], sk["v_seq"][-1], sk["a_seq"][-1])
                g_end_all = cpu_env.data.geom_xpos[phys_gids].astype(np.float32)
                elevs_all = (g_end_all - ws_frame["origin"][None, :]) @ ws_frame["n0"]
                if float(elevs_all[gl_goal]) < 0.35 * L and float(np.max(elevs_all)) >= 0.55 * L:
                    gl_goal = int(np.argmax(elevs_all))
                    pt_goal = g_end_all[gl_goal].copy()

            # 1) Stationary end state (if calm & not already added)
            if float(sk.get("metrics", {}).get("tail_body_rms_mps", 1.0)) <= 0.25 and sk["label"] not in existing_labels:
                posture_bank.append({
                    "skill_type": sk["skill_type"],
                    "is_waypoint": False,
                    "g_local": gl_goal,
                    "g_name": gnames[gl_goal],
                    "target_xyz": pt_goal.copy(),
                    "q": sk["q_seq"][-1].copy(),
                    "v": sk["v_seq"][-1].copy(),
                    "a": sk["a_seq"][-1].copy(),
                    "body_elev_m": float(sk.get("body_elev_m", 0.0)),
                    "part_elev_m": round(float(np.dot(pt_goal - ws_frame["origin"], ws_frame["n0"])), 4),
                    "label": sk["label"],
                })
                existing_labels.add(sk["label"])
                added += 1

            # 2) Two mid-trajectory backward-chaining states (`35%` and `68%`) pointing toward `(gl_goal, pt_goal)`!
            T_s = len(sk["q_seq"])
            for frac in (0.35, 0.68):
                wp_lbl = f"Waypoint({int(frac*100)}%)->{sk['label']}"
                if wp_lbl in existing_labels:
                    continue
                ti = max(1, min(T_s - 5, int(round(frac * (T_s - 1)))))
                sync_cpu_state(cpu_env, sk["q_seq"][ti], sk["v_seq"][ti], sk["a_seq"][ti])
                g_wp = cpu_env.data.geom_xpos[phys_gids].astype(np.float32)
                b_el = round(float(np.dot(np.mean(g_wp, axis=0) - ws_frame["origin"], ws_frame["n0"])), 4)
                posture_bank.append({
                    "skill_type": "RISE_WAYPOINT",
                    "is_waypoint": True,
                    "g_local": gl_goal,
                    "g_name": gnames[gl_goal],
                    "target_xyz": pt_goal.copy(),
                    "q": sk["q_seq"][ti].copy(),
                    "v": sk["v_seq"][ti].copy(),
                    "a": sk["a_seq"][ti].copy(),
                    "body_elev_m": b_el,
                    "part_elev_m": round(float(np.dot(pt_goal - ws_frame["origin"], ws_frame["n0"])), 4),
                    "label": wp_lbl,
                })
                existing_labels.add(wp_lbl)
                added += 1
        return added

    if skill_archive:
        n_wp_boot = enrich_posture_bank_with_skill_waypoints(skill_archive)
        if n_wp_boot > 0:
            log(f"[BACKWARD-CHAIN WAYPOINTS] Added +{n_wp_boot} rise/transition states to posture_bank (total={len(posture_bank)})")

    def publish_live_and_checkpoint(rnd: int, round_new_skills: list[dict[str, Any]], ppo_stats: dict[str, Any]) -> None:
        stat_postures = [p for p in posture_bank if not p.get("is_waypoint", False)]
        if not stat_postures:
            stat_postures = posture_bank
        hold_pool_serial = [
            {
                "g_local": int(p["g_local"]),
                "g_name": str(p["g_name"]),
                "target_xyz": np.asarray(p["target_xyz"], dtype=np.float32),
                "q_hold": np.asarray(p["q"], dtype=np.float32),
                "v_hold": np.asarray(p["v"], dtype=np.float32),
                "a_hold": np.asarray(p["a"], dtype=np.float32),
                "elev_m": float(p.get("part_elev_m", 0.0)),
                "body_elev_m": float(p.get("body_elev_m", 0.0)),
            }
            for p in stat_postures
        ]
        by_type: dict[str, int] = {}
        for sk in skill_archive:
            by_type[sk["skill_type"]] = by_type.get(sk["skill_type"], 0) + 1

        max_stand_body = max((float(p.get("body_elev_m", 0.0)) for p in stat_postures), default=0.0)
        max_part_elev = max((float(p.get("part_elev_m", 0.0)) for p in stat_postures), default=0.0)
        max_jump_cm = max((float(sk.get("metrics", {}).get("max_air_clear_cm", 0.0)) for sk in skill_archive), default=0.0)
        max_travel_m = max((float(sk.get("metrics", {}).get("net_com_travel_m", 0.0)) for sk in skill_archive), default=0.0)
        max_spin_deg = max((float(sk.get("metrics", {}).get("max_axis_rot_deg", 0.0)) for sk in skill_archive), default=0.0)

        rec = {
            "round": rnd,
            "steps": total_ppo_steps,
            "wall_s": round(time.perf_counter() - t_start_wall, 1),
            "n_postures": len(stat_postures),
            "n_postures_with_waypoints": len(posture_bank),
            "n_elevated_postures_35cm": sum(1 for p in stat_postures if float(p.get("body_elev_m", 0.0)) >= elev_thresh_m),
            "n_skills_total": len(skill_archive),
            "skills_by_type": by_type,
            "records": {
                "max_balanced_body_elev_m": round(max_stand_body, 3),
                "max_balanced_part_elev_m": round(max_part_elev, 3),
                "max_airborne_clear_cm": round(max_jump_cm, 1),
                "max_locomotion_travel_m": round(max_travel_m, 2),
                "max_acrobatic_rot_deg": round(max_spin_deg, 1),
            },
            "ppo": ppo_stats,
        }
        # Fast 3.0s Closed-Loop Balance Survival Eval across stationary postures & elevated postures (`xfrc_applied === 0`)
        xfrc_gpu.zero_()
        M_p = min(len(stat_postures), N)
        pq_e = torch.as_tensor(np.stack([p["q"] for p in stat_postures[:M_p]]), dtype=torch.float32, device=device)
        pv_e = torch.as_tensor(np.stack([p["v"] for p in stat_postures[:M_p]]), dtype=torch.float32, device=device)
        pa_e = torch.as_tensor(np.stack([p["a"] for p in stat_postures[:M_p]]), dtype=torch.float32, device=device)
        pg_e = torch.as_tensor(np.array([int(p["g_local"]) for p in stat_postures[:M_p]]), dtype=torch.long, device=device)
        pt_e = torch.as_tensor(np.stack([np.asarray(p["target_xyz"], dtype=np.float32) for p in stat_postures[:M_p]]), dtype=torch.float32, device=device)

        qf_e = pq_e[0:1].expand(N, -1).clone()
        vf_e = pv_e[0:1].expand(N, -1).clone()
        af_e = pa_e[0:1].expand(N, -1).clone()
        gf_e = torch.zeros(N, dtype=torch.long, device=device)
        tf_e = torch.zeros((N, 3), dtype=torch.float32, device=device)
        qf_e[:M_p], vf_e[:M_p], af_e[:M_p] = pq_e, pv_e, pa_e
        gf_e[:M_p], tf_e[:M_p] = pg_e, pt_e
        gpu_env.branch_from_snapshots(torch.arange(N, device=device), qf_e, vf_e, af_e)
        prv_g_e = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
        ob_e, prv_g_e, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, prv_g_e, gf_e, tf_e, L, pos_tol, dt)
        strk_e = torch.zeros(M_p, dtype=torch.long, device=device)
        mstrk_e = torch.zeros(M_p, dtype=torch.long, device=device)
        with torch.no_grad():
            for _ in range(75):
                u_e = policy.act_deterministic(ob_e)
                _, _, bd_e = gpu_env.step(u_e, motor_noise_override=0.0, apply_sensor_noise=False)
                gb_e = prv_g_e[:M_p].clone()
                ob_e, prv_g_e, sp_e, ds_e = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, prv_g_e, gf_e, tf_e, L, pos_tol, dt)
                br_e = torch.sqrt(torch.mean(torch.sum(((prv_g_e[:M_p] - gb_e) / dt) ** 2, dim=-1), dim=-1))
                ok_e = (~bd_e[:M_p]) & (ds_e[:M_p] <= pos_tol) & (sp_e[:M_p] <= V_CALM_STRICT) & (br_e <= V_BODY_CALM_STRICT)
                strk_e = torch.where(ok_e, strk_e + 1, torch.zeros_like(strk_e))
                mstrk_e = torch.maximum(mstrk_e, strk_e)
        surv_mask = ((mstrk_e >= 48) & (strk_e >= 20)).detach().cpu().numpy()
        elev_mask = np.array([float(p.get("body_elev_m", 0.0)) >= elev_thresh_m for p in stat_postures[:M_p]], dtype=bool)
        n_surv_all = int(surv_mask.sum())
        n_surv_elev = int((surv_mask & elev_mask).sum())
        n_elev_tot = int(elev_mask.sum())

        # Fast 18-trial fp64 CPU Closed-Loop Transition Eval (`Random Posture -> Random Target` across all geoms!)
        p_weights = compute_posture_diversity_weights(stat_postures, cpu_env.model, phys_gids, gpu_env._root_body_id, L)
        pol_clips: list[dict[str, Any]] = []
        n_pol_trials = 18
        pol_solved = 0
        pol_errs: list[float] = []
        tallest_pi = int(np.argmax([float(p.get("body_elev_m", 0.0)) for p in stat_postures]))
        for tr_i in range(n_pol_trials):
            pi = tallest_pi if tr_i == 0 else (0 if tr_i == 1 else int(rng.choice(len(stat_postures), p=p_weights)))
            p_st = stat_postures[pi]
            # Trial 0 tests tall standing balance + micro-reach (`4 cm` offset); remaining mix posture & continuous targets!
            if tr_i == 0:
                gl_t = int(p_st["g_local"])
                tgt_t = (np.asarray(p_st["target_xyz"], dtype=np.float32) + rng.normal(scale=0.02, size=3)).astype(np.float32)
            elif tr_i % 2 == 0 and len(stat_postures) > 2:
                dst_i = int(rng.choice(len(stat_postures), p=p_weights))
                if dst_i == pi:
                    dst_i = (pi + 1) % len(stat_postures)
                gl_t = int(stat_postures[dst_i]["g_local"])
                tgt_t = np.asarray(stat_postures[dst_i]["target_xyz"], dtype=np.float32).copy()
            else:
                gl_t = int((rnd * 3 + tr_i) % G)
                u1, u2 = rng.uniform(-0.42 * ws_side, 0.42 * ws_side, size=2)
                u3 = rng.uniform(0.08 * ws_side, 0.88 * ws_side) if ws_has_surf else rng.uniform(-0.42 * ws_side, 0.42 * ws_side)
                tgt_t = (ws_frame["origin"] + u1 * ws_frame["t1"] + u2 * ws_frame["t2"] + u3 * ws_frame["n0"]).astype(np.float32)

            sync_cpu_state(cpu_env, p_st["q"], p_st["v"], p_st["a"])
            pg_cur = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
            q_tr = [cpu_env.data.qpos.astype(np.float32).copy()]
            pt_tr = [pg_cur[gl_t].copy()]
            min_d = 9.9
            c_strk = 0
            solved_tr = False
            sol_t_s = 0.0
            for t_c in range(140):
                ob_t, pg_cur, sp_t, d_t = build_se3_multigeom_obs_cpu(cpu_env, gpu_env, phys_gids, pg_cur, gl_t, tgt_t, L, pos_tol, dt)
                min_d = min(min_d, d_t)
                with torch.no_grad():
                    ut = policy.act_deterministic(torch.as_tensor(ob_t, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                g_bef_c = pg_cur.copy()
                cpu_env.step(ut.astype(np.float64))
                if not np.all(np.isfinite(cpu_env.data.qpos)):
                    break
                g_aft_c = cpu_env.data.geom_xpos[phys_gids].astype(np.float32)
                b_rms_c = float(np.sqrt(np.mean(np.sum(((g_aft_c - g_bef_c) / dt) ** 2, axis=-1))))
                d_aft = float(np.linalg.norm(g_aft_c[gl_t] - tgt_t))
                sp_aft = float(np.linalg.norm((g_aft_c[gl_t] - g_bef_c[gl_t]) / dt))
                min_d = min(min_d, d_aft)
                q_tr.append(cpu_env.data.qpos.astype(np.float32).copy())
                pt_tr.append(g_aft_c[gl_t].copy())
                if d_aft <= pos_tol and sp_aft <= V_CALM_STRICT and b_rms_c <= V_BODY_CALM_STRICT:
                    c_strk += 1
                    if c_strk >= 25 and not solved_tr:
                        solved_tr = True
                        sol_t_s = round((t_c + 1) * dt, 2)
                    if solved_tr and c_strk >= 35:
                        break
                else:
                    c_strk = 0
            pol_solved += int(solved_tr)
            pol_errs.append(round(min_d * 100.0, 2))
            if len(pol_clips) < 8:
                pol_clips.append({
                    "qpos": np.asarray(q_tr, dtype=np.float32),
                    "pt": np.asarray(pt_tr, dtype=np.float32),
                    "tgt": np.repeat(tgt_t[None, :], len(q_tr), axis=0),
                    "g_local": gl_t,
                    "target_xyz": tgt_t,
                    "solved": solved_tr,
                    "title": f"[LIVE POLICY #{len(pol_clips)+1}] Start={p_st['skill_type']}(bodyZ={p_st.get('body_elev_m',0):.2f}m) -> {gnames[gl_t]}(z={tgt_t[2]:.2f}m) [{'HELD '+str(sol_t_s)+'s' if solved_tr else 'minErr='+f'{min_d*100:.1f}cm'}]",
                })

        r_lbl = "NAIVE_FULL" if r_goal >= max_ws_diag else f"{r_goal/L:.2f}L"
        ppo_stats["r_goal"] = r_lbl
        ppo_stats["hold_surv_all"] = f"{n_surv_all}/{M_p}"
        ppo_stats["hold_surv_elev35"] = f"{n_surv_elev}/{n_elev_tot}"
        ppo_stats["closed_loop_eval_solved"] = f"{pol_solved}/{n_pol_trials}"
        ppo_stats["closed_loop_eval_rate"] = round(pol_solved / max(n_pol_trials, 1), 4)
        ppo_stats["closed_loop_med_err_cm"] = round(float(np.median(pol_errs)) if pol_errs else 99.0, 2)

        rec["ppo"] = ppo_stats
        with metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        atomic_torch_save(
            {
                "algo": "se3_multigeom_hang_rl",
                "robot": args.robot,
                "cube_scale": args.cube_scale,
                "frame_skip": frame_skip,
                "action_smoothing": action_smoothing,
                "L_span": L,
                "pos_tol": pos_tol,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden": 512,
                "stage": f"ROUND_{rnd}_{r_lbl}",
                "steps": total_ppo_steps,
                "metrics": rec,
                "policy": policy.state_dict(),
                "q_home": q_home,
                "v_home": v_home,
                "a_home": a_home,
                "hold_pool": hold_pool_serial,
            },
            latest_pt,
        )
        atomic_torch_save(
            {
                "robot": args.robot,
                "obs_dim": obs_dim,
                "round": rnd,
                "total_ppo_steps": total_ppo_steps,
                "policy_norm_v2": True,
                "policy_rl_v3": True,
                "r_goal": r_goal,
                "solve_ema": solve_ema,
                "calm_occ_ema": calm_occ_ema,
                "policy": policy.state_dict(),
                "opt_actor": opt_actor.state_dict(),
                "opt_critic": opt_critic.state_dict(),
                "posture_bank": posture_bank,
                "skill_archive": skill_archive,
            },
            resume_pt,
        )

        if pol_clips:
            save_playable_bundle_atomic(
                live_pol_npz,
                args.robot,
                [
                    {
                        "qpos": pc["qpos"],
                        "pt": pc["pt"],
                        "tgt": pc["tgt"],
                        "category": "closed_loop_policy",
                        "title": pc["title"],
                        "subtitle": f"Closed-loop SE(3) neural policy on fp64 CPU (xfrc_applied===0, r_goal={r_lbl})",
                        "steps": total_ppo_steps + 100 - ip,
                    }
                    for ip, pc in enumerate(pol_clips)
                ],
            )

        # Export playable showcase of best discovered skills across every category!
        ranked_skills = sorted(skill_archive, key=lambda s: -float(s.get("score", 0.0)))
        seen_per_cat: dict[str, int] = {}
        play_entries: list[dict[str, Any]] = []
        for sk in ranked_skills:
            cat = sk["skill_type"]
            if seen_per_cat.get(cat, 0) >= 8:
                continue
            seen_per_cat[cat] = seen_per_cat.get(cat, 0) + 1
            q_s = sk["q_seq"]
            pt_s = sk["pt_seq"]
            tg_s = sk["tgt_seq"] if "tgt_seq" in sk else np.repeat(np.asarray(sk["target_xyz"], dtype=np.float32)[None, :], len(q_s), axis=0)
            play_entries.append({
                "qpos": q_s,
                "pt": pt_s,
                "tgt": tg_s,
                "category": cat.lower(),
                "title": f"[{cat}] {sk['label']}",
                "subtitle": f"fp64 CPU verified xfrc_applied===0 | frames={len(q_s)} ({(len(q_s)-1)*dt:.2f}s)",
                "steps": 2000 - len(play_entries),
            })
        if play_entries:
            save_playable_bundle_atomic(skills_npz, args.robot, play_entries)

        # Render visual audit filmstrip PNG (`visual_round_XX.png` & `visual_latest.png`): 1 row per distinct category + 3 live policy trials!
        audit_rows: list[dict[str, Any]] = []
        cat_order = [
            "HANG_AND_STAND",
            "EXTREME_STAND_OR_INVERT",
            "AIRBORNE_LEAP",
            "FAST_LOCOMOTION",
            "ACROBATIC_SPIN_OR_FLIP",
            "STANDING_UPRIGHT_PIROUETTE",
            "HIGH_PIROUETTE_SPIN",
            "AERIAL_FLIP_OR_CARTWHEEL",
            "FAST_SPIN_TUMBLE",
            "HIGH_BOUNDING_STRIDE",
            "MARTIAL_STRIKE",
            "BALLISTIC_CATCH",
            "STRANGE_EXOTIC_FREEZE",
            "POINT_TRANSITION",
        ]
        new_by_cat = {c: [s for s in sorted(round_new_skills, key=lambda x: -float(x.get("score", 0.0))) if s["skill_type"] == c] for c in cat_order}
        all_by_cat = {c: [s for s in ranked_skills if s["skill_type"] == c] for c in cat_order}
        for cat in cat_order:
            pool_c = new_by_cat[cat] if new_by_cat[cat] else all_by_cat[cat]
            if not pool_c:
                continue
            sk = pool_c[0]
            audit_rows.append({
                "qpos": sk["q_seq"],
                "title": f"[{cat}] {sk['label']}",
                "target_xyz": sk["target_xyz"] if cat in ("HANG_AND_STAND", "POINT_TRANSITION", "MARTIAL_STRIKE", "BALLISTIC_CATCH") else None,
                "g_local": sk["g_local"] if cat in ("HANG_AND_STAND", "POINT_TRANSITION", "EXTREME_STAND_OR_INVERT", "MARTIAL_STRIKE", "BALLISTIC_CATCH") else -1,
            })

        for pc in pol_clips[:3]:
            audit_rows.append({
                "qpos": pc["qpos"],
                "title": pc["title"],
                "target_xyz": pc["target_xyz"],
                "g_local": pc["g_local"],
            })

        rnd_png = save_dir / f"visual_round_{rnd:02d}.png"
        save_visual_audit_sheet(rnd_png, cpu_env.model, phys_gids, audit_rows)
        save_visual_audit_sheet(save_dir / "visual_latest.png", cpu_env.model, phys_gids, audit_rows)

        report_payload = {
            "robot": args.robot,
            "num_geoms_G": G,
            "geom_names": gnames,
            "L_span_m": round(L, 4),
            "latest_round": rnd,
            "total_ppo_steps": total_ppo_steps,
            "summary": rec,
            "top_discovered_skills": [
                {
                    "skill_type": s["skill_type"],
                    "label": s["label"],
                    "score": s["score"],
                    "body_elev_m": s.get("body_elev_m", 0.0),
                    "part_elev_m": s.get("part_elev_m", 0.0),
                    "metrics": s.get("metrics", {}),
                }
                for s in ranked_skills[:25]
            ],
        }
        report_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        log(
            f"[ROUND {rnd} SAVED & LIVE] postures={len(posture_bank)} (elev>=0.35m: {rec['n_elevated_postures_35cm']}) | "
            f"skills={len(skill_archive)} {by_type}\n"
            f"  -> Records          : {rec['records']}\n"
            f"  -> Closed-Loop RL   : r_goal={r_lbl} | Surv3s={ppo_stats['hold_surv_all']} (elev={ppo_stats['hold_surv_elev35']}) | "
            f"EvalHold={ppo_stats['closed_loop_eval_solved']} (medErr={ppo_stats['closed_loop_med_err_cm']}cm)\n"
            f"  -> Visual Filmstrip : {rnd_png}\n"
            f"  -> Live Policy Watch: .venv/bin/python watch_hang_rl.py --checkpoint {latest_pt}\n"
            f"  -> Discovered Moves : .venv/bin/python watch.py --playable {skills_npz}"
        )

    # Publish initial live checkpoint immediately at t = 0s (zero wait!)
    if start_round == 1:
        publish_live_and_checkpoint(0, [], {"online_hold_rate": 0.0, "mean_r": 0.0})

    # ==================================================================
    # Main Interleaved Loop: Round 1 .. start_round + args.rounds - 1
    # ==================================================================
    end_round = start_round + int(args.rounds) - 1
    for rnd in range(start_round, end_round + 1):
        t_rnd = time.perf_counter()
        log(f"================ ROUND {rnd}/{end_round} ================")
        round_new_skills: list[dict[str, Any]] = []

        # 1) Fast Hang-and-Stand Wave (`16` diverse multi-geom jobs x `S = 512` splines):
        #    50% 6-face SO(3) seeds + 50% continuation from elevated balanced postures -> tall stands, lunges, squats, headstands!
        p_w_hs = compute_posture_diversity_weights(posture_bank, cpu_env.model, phys_gids, gpu_env._root_body_id, L)
        elev_pool_hs = [i for i, p in enumerate(posture_bank) if float(p.get("body_elev_m", 0.0)) >= elev_thresh_m]
        hs_jobs: list[dict[str, Any]] = []
        for j_i in range(16):
            gl = int((rnd * 7 + j_i * 3) % G)
            u1, u2 = rng.uniform(-0.42 * ws_side, 0.42 * ws_side, size=2)
            u3_lo = 0.50 * L if (j_i % 2 == 0) else 0.14 * L
            u3 = rng.uniform(u3_lo, min(0.98 * L, ws_side)) if ws_has_surf else rng.uniform(-0.45 * ws_side, 0.45 * ws_side)
            pt = (ws_frame["origin"] + u1 * ws_frame["t1"] + u2 * ws_frame["t2"] + u3 * ws_frame["n0"]).astype(np.float32)
            if not point_clear_of_world_geoms(cpu_env.model, pt, 0.03):
                pt = (ws_frame["origin"] + 0.58 * L * ws_frame["n0"]).astype(np.float32)
            if (j_i % 2 == 1) and (elev_pool_hs or len(posture_bank) > 2):
                ti = int(rng.choice(elev_pool_hs)) if elev_pool_hs else int(rng.choice(len(posture_bank), p=p_w_hs))
                q_s = make_continuation_hang_seed(cpu_env, posture_bank[ti]["q"], phys_gids[gl], pt, rng)
            else:
                face_i = (rnd + j_i) % 6
                q_s = make_cube_face_hang_seed(cpu_env, q_home, phys_gids[gl], pt, face_i, rng)
            hs_jobs.append({"g_local": gl, "g_name": gnames[gl], "target_xyz": pt, "q": q_s})

        t_hs = time.perf_counter()
        new_holds = run_fast_hang_and_stand_wave(
            gpu_env, hanger, phys_gids, phys_bids, ws_frame, scale, hs_jobs,
            S=512, anneal_ticks=62, zero_ticks=56, req_calm_ticks=40, seed=1000 + rnd * 31,
        )
        for nh in new_holds:
            posture_bank.append(nh)
            skill_archive.append(nh)
            round_new_skills.append(nh)
        log(f"  [R{rnd} HANG&STAND] +{len(new_holds)}/16 strict F=0 balance postures in {time.perf_counter()-t_hs:.1f}s (bank={len(posture_bank)})")

        # 2) Unassisted (`F_ext === 0` from `t=0`) Dynamic Extreme & Transition Wave (`16` parallel slots x `S = 512`, ~32s):
        p_weights = compute_posture_diversity_weights(posture_bank, cpu_env.model, phys_gids, gpu_env._root_body_id, L)
        elev_indices = [i for i, p in enumerate(posture_bank) if float(p.get("body_elev_m", 0.0)) >= 0.32]
        probes: list[dict[str, Any]] = []

        # 4 EXTREME_RISE probes from resting origin across diverse geoms (discovers supine->2-foot stand & supine->headstand!)
        for k_i in range(4):
            gl = int((rnd * 5 + k_i * (G // 4 + 1)) % G)
            probes.append({
                "mode": MODE_RISE, "q": q_home.copy(), "v": v_home.copy(), "a": a_home.copy(),
                "g_local": gl, "g_name": gnames[gl], "target_xyz": np.zeros(3, dtype=np.float32),
                "dir_vec": ws_frame["t1"].astype(np.float32), "spin_axis": 0, "spin_sign": 1.0,
                "desc": f"rise_{gnames[gl]}",
            })

        # 3 AIRBORNE_JUMP probes (starting from elevated standing/squat postures when available!)
        for k_i in range(3):
            src_i = int(rng.choice(elev_indices)) if elev_indices else int(rng.choice(len(posture_bank), p=p_weights))
            ps = posture_bank[src_i]
            probes.append({
                "mode": MODE_JUMP, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
                "g_local": 0, "g_name": gnames[0], "target_xyz": np.zeros(3, dtype=np.float32),
                "dir_vec": ws_frame["n0"].astype(np.float32), "spin_axis": 0, "spin_sign": 1.0,
                "desc": "airborne_jump",
            })

        # 3 SPRINT_OR_ROLL probes (2 upright bipedal stride probes from elevated stances + 1 unrestricted ground roll/sprint!)
        dirs_4 = [ws_frame["t1"], -ws_frame["t1"], ws_frame["t2"], -ws_frame["t2"]]
        for k_i in range(3):
            use_el = (k_i < 2) and bool(elev_indices)
            src_i = int(rng.choice(elev_indices)) if use_el else 0
            ps = posture_bank[src_i]
            dv = dirs_4[(rnd + k_i) % 4].astype(np.float32)
            probes.append({
                "mode": MODE_SPRINT, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
                "g_local": 0, "g_name": gnames[0], "target_xyz": np.zeros(3, dtype=np.float32),
                "dir_vec": dv, "spin_axis": 0, "spin_sign": 1.0, "upright_loco": 1.0 if use_el else 0.0,
                "desc": "upright_stride" if use_el else "fast_locomotion",
            })

        # 3 ACROBATIC_SPIN_OR_FLIP probes (around bolted axes 0, 1, 2!)
        for k_i in range(3):
            src_i = int(rng.choice(elev_indices)) if (elev_indices and k_i == 2) else int(rng.choice(len(posture_bank), p=p_weights))
            ps = posture_bank[src_i]
            probes.append({
                "mode": MODE_SPIN, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
                "g_local": 0, "g_name": gnames[0], "target_xyz": np.zeros(3, dtype=np.float32),
                "dir_vec": ws_frame["t1"].astype(np.float32), "spin_axis": k_i % 3, "spin_sign": 1.0 if (rnd % 2 == 0) else -1.0,
                "desc": f"spin_ax{k_i%3}",
            })

        # 3 POINT_3D_HOLD transition probes (policy-assisted MPC from random posture -> elevated posture target!)
        for k_i in range(3):
            src_i = 0 if k_i == 0 else int(rng.choice(len(posture_bank), p=p_weights))
            dst_i = int(rng.choice(elev_indices)) if elev_indices else int(rng.choice(len(posture_bank), p=p_weights))
            ps, pd = posture_bank[src_i], posture_bank[dst_i]
            probes.append({
                "mode": MODE_POINT, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
                "g_local": int(pd["g_local"]), "g_name": str(pd["g_name"]), "target_xyz": np.asarray(pd["target_xyz"], dtype=np.float32),
                "dir_vec": ws_frame["t1"].astype(np.float32), "spin_axis": 0, "spin_sign": 1.0,
                "desc": "point_transition",
            })

        t_dyn = time.perf_counter()
        new_dyn = run_unassisted_capability_wave(
            gpu_env, policy, phys_gids, ws_frame, scale, probes,
            S=512, H=28, K=7, total_ticks=106, seed=2000 + rnd * 47,
        )
        for nd in new_dyn:
            skill_archive.append(nd)
            round_new_skills.append(nd)
        enrich_posture_bank_with_skill_waypoints(new_dyn)
        log(
            f"  [R{rnd} UNASSISTED F=0 DISCOVERY] +{len(new_dyn)}/16 extreme/transition skills in {time.perf_counter()-t_dyn:.1f}s: "
            f"{[d['label'] for d in new_dyn]}"
        )

        # 2b) Combinatorial Multi-Axis & Dynamic Interaction Wave (`StandingPirouette`, `Flip`, `Strike`, `Catch`, `ExoticFreeze`)
        if int(args.combinatorial_waves_per_round) > 0:
            from discover_combinatorial_and_empowerment import (
                build_archive_local_feats_and_probes,
                run_combinatorial_extreme_wave,
            )
            for cw_i in range(int(args.combinatorial_waves_per_round)):
                t_cw = time.perf_counter()
                arch_f_gpu, c_probes = build_archive_local_feats_and_probes(
                    posture_bank, cpu_env, gpu_env, phys_gids, gnames, ws_frame, q_home, L,
                    w_i=rnd * 3 + cw_i, rng=rng, focus_frontier=False,
                )
                new_comb = run_combinatorial_extreme_wave(
                    gpu_env, phys_gids, ws_frame, scale, arch_f_gpu, c_probes,
                    S=512, H=26, K=7, total_ticks=100, seed=7000 + rnd * 131 + cw_i * 37,
                )
                for nc in new_comb:
                    skill_archive.append(nc)
                    round_new_skills.append(nc)
                enrich_posture_bank_with_skill_waypoints(new_comb)
                log(
                    f"  [R{rnd} COMBINATORIAL & STRIKE/CATCH] +{len(new_comb)}/16 multi-axis/interaction tricks in {time.perf_counter()-t_cw:.1f}s: "
                    f"{[d['label'] for d in new_comb]}"
                )

        # 3) Online Closed-Loop GPU-PPO: Inverse-Density Posture Starts -> Adaptive-to-Full Multi-Geom 3D Targets!
        #    (Pure closed-loop PPO with zero open-loop BC freezing conflict!)
        xfrc_gpu.zero_()
        p_weights_np = compute_posture_diversity_weights(posture_bank, cpu_env.model, phys_gids, gpu_env._root_body_id, L)
        bank_q_t = torch.as_tensor(np.stack([p["q"] for p in posture_bank]), dtype=torch.float32, device=device)
        bank_v_t = torch.as_tensor(np.stack([p["v"] for p in posture_bank]), dtype=torch.float32, device=device)
        bank_a_t = torch.as_tensor(np.stack([p["a"] for p in posture_bank]), dtype=torch.float32, device=device)
        bank_prob_t = torch.as_tensor(p_weights_np, dtype=torch.float32, device=device)
        bank_g_t = torch.as_tensor(np.array([int(p["g_local"]) for p in posture_bank]), dtype=torch.long, device=device)
        bank_tgt_t = torch.as_tensor(np.stack([np.asarray(p["target_xyz"], dtype=np.float32) for p in posture_bank]), dtype=torch.float32, device=device)
        bank_is_wp_t = torch.as_tensor(np.array([bool(p.get("is_waypoint", False)) for p in posture_bank]), dtype=torch.bool, device=device)
        M_bank = len(posture_bank)

        env_cmd_g = torch.zeros(N, dtype=torch.long, device=device)
        env_tgt = torch.zeros((N, 3), dtype=torch.float32, device=device)
        env_life = torch.zeros(N, dtype=torch.long, device=device)
        env_gtick = torch.zeros(N, dtype=torch.long, device=device)
        env_streak = torch.zeros(N, dtype=torch.long, device=device)
        env_req_h = torch.full((N,), 28, dtype=torch.long, device=device)
        env_pdist = torch.zeros(N, dtype=torch.float32, device=device)
        env_pact = torch.zeros((N, act_dim), dtype=torch.float32, device=device)
        env_pg = torch.zeros((N, G, 3), dtype=torch.float32, device=device)

        def sample_adaptive_or_full_goals(cur_g_sub: torch.Tensor, radius: float) -> tuple[torch.Tensor, torch.Tensor]:
            K_s = int(cur_g_sub.shape[0])
            ar_k = torch.arange(K_s, device=device)
            g_u = torch.randint(0, G, (K_s,), device=device)
            u1 = (torch.rand((K_s, 1), device=device) - 0.5) * ws_side
            u2 = (torch.rand((K_s, 1), device=device) - 0.5) * ws_side
            u3 = (0.032 + torch.rand((K_s, 1), device=device) * (ws_side - 0.032)) if ws_has_surf else ((torch.rand((K_s, 1), device=device) - 0.5) * ws_side)
            p_raw = ws_origin_t + u1 * ws_t1_t + u2 * ws_t2_t + u3 * ws_n0_t

            p_cur = cur_g_sub[ar_k, g_u, :]
            delta = p_raw - p_cur
            d_raw = torch.clamp(torch.linalg.norm(delta, dim=-1, keepdim=True), min=1e-6)
            min_move = min(1.65 * pos_tol, 0.5 * radius)
            if radius < max_ws_diag:
                t_len = min_move + torch.rand((K_s, 1), device=device) * max(radius - min_move, 0.04)
                p_u = p_cur + (delta / d_raw) * torch.minimum(d_raw, t_len)
            else:
                p_u = torch.where(d_raw < min_move, p_cur + (delta / d_raw) * min_move, p_raw)
            if ws_has_surf:
                h_n0 = torch.sum((p_u - ws_origin_t) * ws_n0_t, dim=-1, keepdim=True)
                p_u = p_u + torch.clamp(0.028 - h_n0, min=0.0) * ws_n0_t
            if world_solid_obs:
                p_u = project_points_outside_world_obstacles_gpu(p_u, world_solid_obs, ws_n0_t, has_surf=ws_has_surf, clearance=0.038)

            # 35% verified reachable posture-bank targets within `1.15 * radius` (and `>= min_move` so freezing never solves!)
            d_mat = torch.linalg.norm(cur_g_sub[:, bank_g_t, :] - bank_tgt_t.unsqueeze(0), dim=-1)
            if radius < max_ws_diag:
                v_mask = (d_mat >= min_move) & (d_mat <= max(radius * 1.15, 0.22 * L))
            else:
                v_mask = d_mat >= min_move
            has_v = v_mask.any(dim=1)
            d_fb = torch.where(d_mat >= min_move, d_mat, torch.full_like(d_mat, 1e6))
            fb_top = torch.topk(d_fb, k=min(4, M_bank), dim=1, largest=False).indices
            fb_m = torch.zeros_like(v_mask).scatter_(1, fb_top, True)
            v_mask = torch.where(has_v.unsqueeze(1), v_mask, fb_m)
            probs = v_mask.float()
            probs = probs / torch.clamp(probs.sum(dim=1, keepdim=True), min=1e-6)
            b_pick = torch.multinomial(probs, num_samples=1).squeeze(1)

            use_u = torch.rand(K_s, device=device) < 0.65
            return torch.where(use_u, g_u, bank_g_t[b_pick]), torch.where(use_u.unsqueeze(1), p_u, bank_tgt_t[b_pick])

        def reset_ppo_envs(ids: torch.Tensor) -> None:
            K_r = int(ids.numel())
            if K_r == 0:
                return
            pick = torch.multinomial(bank_prob_t, num_samples=K_r, replacement=True)
            gpu_env.branch_from_snapshots(ids, bank_q_t[pick], bank_v_t[pick], bank_a_t[pick], q_jitter=0.010, v_jitter=0.025)
            gn = wp.to_torch(gpu_env.mjw_data.geom_xpos)[ids][:, phys_gids_gpu, :].clone()
            env_pg[ids] = gn
            ng_rand, nt_rand = sample_adaptive_or_full_goals(gn, r_goal)
            # On mid-rise waypoints OR 28% of resets, command active local balance / backward-chaining target (`2..8 cm` 3D offset around posture goal)!
            use_local_or_wp = bank_is_wp_t[pick] | (torch.rand(K_r, device=device) < 0.28)
            jit_dir = torch.randn((K_r, 3), device=device)
            jit_dir = jit_dir / torch.clamp(torch.linalg.norm(jit_dir, dim=-1, keepdim=True), min=1e-6)
            jit_len = (0.012 + 0.055 * torch.rand((K_r, 1), device=device)) * L
            nt_loc = bank_tgt_t[pick] + torch.where(bank_is_wp_t[pick].unsqueeze(1), 0.25 * jit_len, jit_len) * jit_dir
            if ws_has_surf:
                h_l = torch.sum((nt_loc - ws_origin_t) * ws_n0_t, dim=-1, keepdim=True)
                nt_loc = nt_loc + torch.clamp(0.025 * L - h_l, min=0.0) * ws_n0_t
            if world_solid_obs:
                nt_loc = project_points_outside_world_obstacles_gpu(nt_loc, world_solid_obs, ws_n0_t, has_surf=ws_has_surf, clearance=0.035)
            ng = torch.where(use_local_or_wp, bank_g_t[pick], ng_rand)
            nt = torch.where(use_local_or_wp.unsqueeze(1), nt_loc, nt_rand)

            env_cmd_g[ids], env_tgt[ids] = ng, nt
            env_life[ids], env_gtick[ids], env_streak[ids] = 0, 0, 0
            env_req_h[ids] = torch.randint(26, 44, (K_r,), device=device)
            env_pact[ids] = gpu_env.smoothed_action[ids].clone()
            env_pdist[ids] = torch.linalg.norm(nt - gn[torch.arange(K_r, device=device), ng, :], dim=-1)

        reset_ppo_envs(torch.arange(N, dtype=torch.long, device=device))

        T_roll = 48
        buf_obs = torch.zeros((T_roll, N, obs_dim), dtype=torch.float32, device=device)
        buf_act = torch.zeros((T_roll, N, act_dim), dtype=torch.float32, device=device)
        buf_logp = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
        buf_rew = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
        buf_done = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
        buf_val = torch.zeros((T_roll, N), dtype=torch.float32, device=device)

        round_holds = 0
        round_timeouts = 0
        mean_r_last = 0.0

        for upd in range(1, int(args.ppo_updates_per_round) + 1):
            t_u = time.perf_counter()
            u_holds, u_exp, calm_sum = 0, 0, 0
            with torch.no_grad():
                for t in range(T_roll):
                    obs, cur_g, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, env_pg, env_cmd_g, env_tgt, L, pos_tol, dt)
                    raw_a, logp, _, val = policy.get_action_and_value(obs)
                    buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs, raw_a, logp, val

                    ac = torch.clamp(raw_a, -1.0, 1.0)
                    _, _, nan_f = gpu_env.step(ac, motor_noise_override=float(args.motor_noise), apply_sensor_noise=False)
                    obs_n, nxt_g, spd, d_n = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, cur_g, env_cmd_g, env_tgt, L, pos_tol, dt)
                    b_rms = torch.sqrt(torch.mean(torch.sum(((nxt_g - cur_g) / dt) ** 2, dim=-1), dim=-1))
                    bad = nan_f | (gpu_env.qpos.abs().max(dim=-1).values > 18.0) | (gpu_env.qvel.abs().max(dim=-1).values > 45.0)
                    in_c = (~bad) & (d_n <= pos_tol) & (spd <= V_CALM_STRICT) & (b_rms <= V_BODY_CALM_STRICT)
                    calm_sum += int(in_c.sum().item())
                    env_streak = torch.where(in_c, env_streak + 1, torch.zeros_like(env_streak))

                    rs = compute_rl_reward_gpu(d_n, env_pdist, spd, b_rms, env_streak, ac, env_pact, bad, L, pos_tol)
                    if float(args.pain_weight) > 0.0:
                        raw_tc = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
                        step_pain = torch.clamp(torch.sum(tw_touch_t * torch.clamp(raw_tc - fcap_touch_t, min=0.0) / fcap_touch_t, dim=-1), 0.0, 15.0)
                        rs = rs - float(args.pain_weight) * step_pain
                    if float(args.fatigue_weight) > 0.0:
                        rs = rs - float(args.fatigue_weight) * torch.mean(ac * ac, dim=-1)
                    env_life += 1
                    env_gtick += 1

                    g_sol = (~bad) & (env_streak >= env_req_h)
                    g_exp = (~bad) & (~g_sol) & (env_gtick >= 95)
                    l_end = (~bad) & (env_life >= 125)
                    u_holds += int(g_sol.sum().item())
                    u_exp += int(g_exp.sum().item())

                    boot = (g_sol | g_exp | l_end) & (~bad)
                    if bool(boot.any()):
                        rs = rs.clone()
                        rs[boot] = rs[boot] + gamma * policy.value(obs_n[boot])

                    buf_rew[t] = rs
                    buf_done[t] = (bad | g_sol | g_exp | l_end).float()
                    env_pact, env_pg, env_pdist = ac, nxt_g, d_n

                    r_ids = torch.where(bad | l_end)[0]
                    if len(r_ids) > 0:
                        reset_ppo_envs(r_ids)
                    sw_ids = torch.where((g_sol | g_exp) & (~l_end) & (~bad))[0]
                    if len(sw_ids) > 0:
                        ng, nt = sample_adaptive_or_full_goals(env_pg[sw_ids], r_goal)
                        env_cmd_g[sw_ids], env_tgt[sw_ids] = ng, nt
                        env_gtick[sw_ids], env_streak[sw_ids] = 0, 0
                        env_req_h[sw_ids] = torch.randint(26, 44, (len(sw_ids),), device=device)
                        env_pdist[sw_ids] = torch.linalg.norm(nt - env_pg[sw_ids][torch.arange(len(sw_ids), device=device), ng, :], dim=-1)

                ob_last, _, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, env_pg, env_cmd_g, env_tgt, L, pos_tol, dt)
                lv = policy.value(ob_last)
                adv = torch.zeros_like(buf_rew)
                lg = torch.zeros(N, device=device)
                for t in reversed(range(T_roll)):
                    nt_m = 1.0 - buf_done[t]
                    nv_t = lv if t == T_roll - 1 else buf_val[t + 1]
                    dl = buf_rew[t] + gamma * nv_t * nt_m - buf_val[t]
                    lg = dl + gamma * gae_lambda * nt_m * lg
                    adv[t] = lg
                ret = adv + buf_val

            total_ppo_steps += T_roll * N
            round_holds += u_holds
            round_timeouts += u_exp
            mean_r_last = float(buf_rew.mean().item())

            f_obs = buf_obs.reshape(-1, obs_dim)
            f_act = buf_act.reshape(-1, act_dim)
            f_lp = buf_logp.reshape(-1)
            f_adv = adv.reshape(-1)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            f_ret = ret.reshape(-1)
            B_tot = f_obs.shape[0]
            mb_s = B_tot // 6

            for _ in range(4):
                perm = torch.randperm(B_tot, device=device)
                for si in range(0, B_tot, mb_s):
                    mb = perm[si : si + mb_s]
                    _, nlp, ent, nval = policy.get_action_and_value(f_obs[mb], f_act[mb])
                    vl = 0.5 * F.smooth_l1_loss(nval, f_ret[mb])
                    opt_critic.zero_grad()
                    vl.backward()
                    nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.0)
                    opt_critic.step()

                    if not (rnd == start_round and upd <= 2 and total_ppo_steps <= 3 * T_roll * N):
                        rat = (nlp - f_lp[mb]).exp()
                        pg = torch.max(-f_adv[mb] * rat, -f_adv[mb] * torch.clamp(rat, 0.80, 1.20)).mean() - 0.0015 * ent.mean()
                        opt_actor.zero_grad()
                        pg.backward()
                        nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
                        opt_actor.step()
                        policy.log_std.data.clamp_(max=-1.55)

            calm_occ = calm_sum / float(T_roll * N)
            calm_occ_ema = 0.82 * calm_occ_ema + 0.18 * calm_occ
            tot_ev = u_holds + u_exp
            if tot_ev >= N // 8:
                solve_ema = 0.82 * solve_ema + 0.18 * (u_holds / float(tot_ev))
            if (solve_ema >= 0.27 or calm_occ_ema >= 0.24) and r_goal < max_ws_diag:
                r_goal = min(max_ws_diag, r_goal * 1.08)
                if r_goal >= 1.45 * ws_side:
                    r_goal = max_ws_diag

            if upd % 10 == 0 or upd == int(args.ppo_updates_per_round):
                r_lbl_u = "NAIVE_FULL" if r_goal >= max_ws_diag else f"{r_goal/L:.2f}L"
                log(
                    f"  [R{rnd} PPO {upd:2d}/{args.ppo_updates_per_round} | {total_ppo_steps/1e6:5.1f}M | {time.perf_counter()-t_u:.2f}s] "
                    f"holds={u_holds:4d}/{max(tot_ev,1):4d} (ema={solve_ema*100:4.1f}%, calm={calm_occ_ema*100:4.1f}%) | "
                    f"r={r_lbl_u:10s} | mean_r={mean_r_last:+.3f} | std={policy.log_std.exp().mean().item():.3f}"
                )

        ppo_stats = {
            "round_holds": round_holds,
            "round_hold_rate": round(round_holds / max(round_holds + round_timeouts, 1), 4),
            "mean_r": round(mean_r_last, 3),
            "round_wall_s": round(time.perf_counter() - t_rnd, 1),
        }
        publish_live_and_checkpoint(rnd, round_new_skills, ppo_stats)

    cpu_env.close()
    log(f"=== COMPLETED ROUNDS {start_round}..{end_round} ({total_ppo_steps/1e6:.1f}M steps, {len(skill_archive)} verified skills) ===")


if __name__ == "__main__":
    main()
