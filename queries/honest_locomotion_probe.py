"""Honest Zero-Cheat Diagnostic Probe on Existing General Solver (`queries/honest_locomotion_probe.py`).

Queries our unmodified general GPU Predictive Spline solver (`core/hang_mpc_core.py` + `core/axes_and_biology.py`)
starting from existing discovered `Hang-and-Stand` zero-force postures (`runs/humanoid_neck/latest.pt` or milestone)
with config-loaded local pain & fatigue (`configs/biology/<robot>_biology.json`):

  Group 1 (Probes  0..3) : `Node 0 -> Ready` (Stand up from supine/floor to Ready CoM elevation & hold calmly)
  Group 2 (Probes  4..7) : `Static Distant Point A -> Point B + Stop` (`1.8L - 2.4L` away ahead/side/behind,
                           ZERO linear-vs-rotation constraint — free to turn, walk, crawl, or shuffle and stop at B!)
  Group 3 (Probes  8..11): `Moving Target p*(t) Without Rotation (omega ~ 0) + Stop` (constant Froude speed for 3.6s
                           preserving initial Ready attitude `R_0`, then 1.2s full balanced stop)
  Group 4 (Probes 12..15): `In-Place Turn (v ~ 0) + Stop` & `Steered Curved Walk + Stop` (3.6s yaw rotation + 1.2s stop)

Re-verifies all 16 trajectories in `fp64` CPU MuJoCo (`xfrc_applied === 0`), saves a 60-FPS-playable `.npz` bundle,
and renders multi-frame `EGL` filmstrips (`visual_honest_locomotion_audit.png`) for direct visual inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import warp as wp

from core.axes_and_biology import (
    BoltedLocalInertiaBasis,
    DimensionlessBiologyEngine,
    derive_bolted_local_inertia_basis,
)
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import (
    introspect_morphology,
    make_spline_basis,
    measure_body_scale,
    shift_spline_knots_batch,
)
from core.universal_gpu_env import UniversalMjWarpEnv


def rodrigues_axis_angle_np(axis: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 1e-9:
        return np.eye(3, dtype=np.float64)
    u = axis / max(float(np.linalg.norm(axis)), 1e-9)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def select_zero_pain_ready_posture(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    bio: DimensionlessBiologyEngine,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    q_home: np.ndarray,
    ckpt_path: Path | None,
) -> dict[str, Any]:
    """Body-blind selection of a zero-pain, zero-force Ready stance from discovered `hold_pool` (falls back to `q_home`)."""
    sc = bio.scales
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]
    has_surf = bool(ws_frame.get("has_surface", True))

    candidates: list[dict[str, Any]] = []
    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for h in ck.get("hold_pool", []):
            qh = np.asarray(h.get("q_hold", h.get("q")), dtype=np.float32).copy()
            vh = np.asarray(h.get("v_hold", h.get("v")), dtype=np.float32).copy()
            ah = np.asarray(h.get("a_hold", h.get("a")), dtype=np.float32).copy()
            if qh.shape[0] != cpu_env.model.nq:
                continue
            # Re-center horizontal (x, y) to origin
            for j in range(cpu_env.model.njnt):
                if int(cpu_env.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qa = int(cpu_env.model.jnt_qposadr[j])
                    qh[qa : qa + 2] = 0.0
                    break
            sync_cpu_state(cpu_env, qh, vh, ah)
            fat = np.zeros(bio.A, dtype=np.float32)
            imp = np.zeros(bio.A, dtype=np.float32)
            max_fp, sum_tp, max_vb = 0.0, 0.0, 0.0
            pg = cpu_env.data.geom_xpos[phys_gids].copy()
            ok = True
            for _ in range(20):
                ud = bio.degrade_action_cpu(ah, fat, imp)
                cpu_env.step(ud.astype(np.float64))
                if not np.all(np.isfinite(cpu_env.data.qpos)):
                    ok = False
                    break
                ng = cpu_env.data.geom_xpos[phys_gids].copy()
                vb = float(np.sqrt(np.mean(np.sum(((ng - pg) / sc.dt) ** 2, axis=-1))))
                pg = ng
                max_vb = max(max_vb, vb)
                fat, imp, tp, fp, _ = bio.step_biology_cpu(cpu_env.data, fat, imp)
                max_fp = max(max_fp, fp)
                sum_tp += tp
            if not ok or max_fp > 0.02 or (sum_tp / 20.0) > 0.15 or max_vb > 0.12 * sc.v0:
                continue
            g_end = cpu_env.data.geom_xpos[phys_gids]
            g_proj = (g_end - origin[None, :]) @ n0
            intr_h = float(np.mean(g_proj) - np.min(g_proj)) if has_surf else float(0.5 * (np.max(g_proj) - np.min(g_proj)))
            com = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            com_h = float(np.dot(com - origin, n0))
            candidates.append({
                "q": cpu_env.data.qpos.astype(np.float32).copy(),
                "v": cpu_env.data.qvel.astype(np.float32).copy(),
                "a": cpu_env._smoothed_action.astype(np.float32).copy(),
                "com": com.copy(),
                "com_h": com_h,
                "intr_h": intr_h,
                "R0": basis.body_rot_world_cpu(cpu_env.data).copy(),
                "score": intr_h / sc.L,
            })

    if candidates:
        candidates.sort(key=lambda c: c["score"], reverse=True)
        # Pick comfortable upper-mid athletic Ready stance (~75th percentile among top stances so knees aren't locked rigid)
        top_k = candidates[: max(1, min(8, len(candidates)))]
        pick = top_k[min(2, len(top_k) - 1)]
        return pick

    sync_cpu_state(cpu_env, q_home, np.zeros(cpu_env.model.nv, dtype=np.float32), bio.u_neutral)
    com = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    return {
        "q": q_home.copy(),
        "v": np.zeros(cpu_env.model.nv, dtype=np.float32),
        "a": bio.u_neutral.copy(),
        "com": com.copy(),
        "com_h": float(np.dot(com - origin, n0)),
        "intr_h": 0.0,
        "R0": basis.body_rot_world_cpu(cpu_env.data).copy(),
        "score": 0.0,
    }


def render_locomotion_filmstrip_row(
    model: mujoco.MjModel,
    basis: BoltedLocalInertiaBasis,
    qpos_seq: np.ndarray,
    tgt_seq: np.ndarray,
    L: float,
    dt: float,
    title_text: str,
    wide_cam: bool = False,
    n_frames: int = 8,
    tile_w: int = 225,
    tile_h: int = 180,
) -> Image.Image:
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = (2.55 if wide_cam else 2.10) * L
    cam.elevation = -19.0
    cam.azimuth = 126.0

    T = len(qpos_seq)
    idxs = np.linspace(0, max(T - 1, 0), n_frames).round().astype(int)
    header_h = 26
    row_img = Image.new("RGB", (tile_w * n_frames, tile_h + header_h), (18, 22, 30))
    draw = ImageDraw.Draw(row_img)
    draw.text((8, 6), title_text[:175], fill=(235, 242, 255))

    data.qpos[:] = qpos_seq[0].astype(np.float64)
    mujoco.mj_forward(model, data)
    com0 = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)

    for col, fi in enumerate(idxs):
        data.qpos[:] = qpos_seq[fi].astype(np.float64)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        cam.lookat[:] = [float(com[0]), float(com[1]), max(float(com[2]), 0.30 * L)]
        renderer.update_scene(data, camera=cam)

        scn = renderer.scene
        if scn.ngeom + 3 < scn.maxgeom:
            # Green sphere = target CoM / Point B; Blue sphere = starting Point A footprint
            g_t = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_t, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.045 * L, 0.0, 0.0], dtype=np.float64),
                tgt_seq[fi].astype(np.float64), np.eye(3, dtype=np.float64).ravel(),
                np.array([0.15, 0.95, 0.45, 0.72], dtype=np.float32),
            )
            scn.ngeom += 1
            g_s = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_s, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.032 * L, 0.0, 0.0], dtype=np.float64),
                np.array([com0[0], com0[1], 0.03 * L], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(),
                np.array([0.25, 0.55, 1.0, 0.65], dtype=np.float32),
            )
            scn.ngeom += 1

        rgb = renderer.render()
        tile = Image.fromarray(rgb)
        td = ImageDraw.Draw(tile)
        disp_xy = float(np.linalg.norm(com[:2] - com0[:2]))
        td.text(
            (5, tile_h - 18),
            f"t={fi*dt:.2f}s | d={disp_xy:.2f}m | z={com[2]:.2f}m",
            fill=(255, 235, 160),
        )
        row_img.paste(tile, (col * tile_w, header_h))

    renderer.close()
    return row_img


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Honest zero-cheat locomotion, turning, and stopping probe on existing solver.")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/latest.pt")
    ap.add_argument("--out-dir", type=str, default="runs/humanoid_neck/honest_locomotion_probe")
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--total-ticks", type=int, default=120, help="4.80s continuous unassisted F_ext===0 rollout")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    frame_skip = 10
    action_smoothing = 0.45
    N_tot = int(args.num_envs)
    M = 16
    S = N_tot // M
    assert M * S == N_tot

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N_tot, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)

    cpu_env = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)
    L = float(scale.L_span)

    basis = derive_bolted_local_inertia_basis(cpu_env.model, gpu_env._ext_body_ids)
    bio = DimensionlessBiologyEngine.from_robot(args.robot, cpu_env, basis, L, dt)
    sc = bio.scales

    for _ in range(25):
        cpu_env.step(bio.u_neutral.astype(np.float64))
    q_home = cpu_env.data.qpos.astype(np.float32).copy()
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]

    ckpt_p = Path(args.checkpoint)
    if not ckpt_p.is_file():
        alt = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
        if alt.is_file() and args.robot == "humanoid_neck":
            ckpt_p = alt

    ready = select_zero_pain_ready_posture(cpu_env, basis, bio, phys_gids, ws_frame, q_home, ckpt_p)
    h_ready = float(ready["com_h"])
    R_ready = ready["R0"]  # (3, 3)

    # Project bolted basis axes `(e1, e2)` onto surface tangent plane relative to `R_ready` (coordinate-choice independent!)
    e1_h = R_ready[:, 0] - float(np.dot(R_ready[:, 0], n0)) * n0
    if float(np.linalg.norm(e1_h)) < 0.25:
        e1_h = R_ready[:, 2] - float(np.dot(R_ready[:, 2], n0)) * n0
    if float(np.linalg.norm(e1_h)) < 0.25:
        e1_h = ws_frame["t1"].copy()
    d_fwd = e1_h / max(float(np.linalg.norm(e1_h)), 1e-8)
    d_left = np.cross(n0, d_fwd)
    d_left /= max(float(np.linalg.norm(d_left)), 1e-8)

    log(
        f"[HONEST PROBE] robot={args.robot} | L={L:.3f}m, v0={sc.v0:.2f}m/s, tau0={sc.tau0:.3f}s | "
        f"Ready CoM_h={h_ready:.3f}m ({h_ready/L:.3f}L) | S={S} splines x M={M} probes"
    )

    # Construct 16 clean, zero-cheat probes across the 4 query categories
    rng = np.random.default_rng(args.seed)
    T_tot = int(args.total_ticks)
    T_move = int(round(0.75 * T_tot))  # 3.60s active travel/turn + 1.20s full calm STOP!

    probes: list[dict[str, Any]] = []
    # Group 1 (0..3): Node 0 / Floor -> Ready Stance (`5.0s`)
    for i in range(4):
        qf = q_home.copy()
        if i > 0:
            for j in range(cpu_env.model.njnt):
                if int(cpu_env.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qa = int(cpu_env.model.jnt_qposadr[j])
                    d_tmp = mujoco.MjData(cpu_env.model)
                    d_tmp.qpos[:] = q_home
                    mujoco.mj_forward(cpu_env.model, d_tmp)
                    R_root0 = d_tmp.xmat[int(cpu_env.model.jnt_bodyid[j])].reshape(3, 3)
                    roll_a = [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi][i]
                    yaw_a = float(rng.uniform(-math.pi, math.pi))
                    Rn = rodrigues_axis_angle_np(n0, yaw_a) @ rodrigues_axis_angle_np(d_fwd, roll_a) @ R_root0
                    qn_quat = np.zeros(4, dtype=np.float64)
                    mujoco.mju_mat2Quat(qn_quat, Rn.ravel())
                    qf[qa + 2] = max(float(q_home[qa + 2]), float(origin[2]) + 0.14 * L)
                    qf[qa + 3 : qa + 7] = qn_quat.astype(np.float32)
                    break
            sync_cpu_state(cpu_env, qf, np.zeros(cpu_env.model.nv, dtype=np.float32), bio.u_neutral)
            for _ in range(12):
                cpu_env.step(bio.u_neutral.astype(np.float64))
            qf = cpu_env.data.qpos.astype(np.float32).copy()
        probes.append({
            "kind": "G1_FLOOR_TO_READY",
            "name": f"G1_FloorToReady_{['Supine', 'Prone', 'SideL', 'SideR'][i]}",
            "q": qf, "v": np.zeros(cpu_env.model.nv, dtype=np.float32), "a": bio.u_neutral.copy(),
            "dir": np.zeros(3), "dist_L": 0.0, "v_froude": 0.0, "w_dl": 0.0, "rot_weight": 0.0,
        })

    # Group 2 (4..7): Static Distant Point A -> Point B + Stop (ZERO linear/rotation separation imposed!)
    for nm, dv, dL in [
        ("G2_StaticPointB_Ahead_1.8L", d_fwd, 1.80),
        ("G2_StaticPointB_Ahead_2.4L", d_fwd, 2.40),
        ("G2_StaticPointB_Left_1.8L", d_left, 1.80),
        ("G2_StaticPointB_Behind_1.8L", -d_fwd, 1.80),
    ]:
        probes.append({
            "kind": "G2_STATIC_A_TO_B",
            "name": nm,
            "q": ready["q"], "v": ready["v"], "a": ready["a"],
            "dir": dv, "dist_L": dL, "v_froude": 0.0, "w_dl": 0.0, "rot_weight": 0.0,
        })

    # Group 3 (8..11): Moving Reference p*(t) Without Rotation (omega ~ 0) + 1.2s Calm Stop
    for nm, dv, vf in [
        ("G3_PureMove_NoRot_Fwd_0.18v0_Stop", d_fwd, 0.18),
        ("G3_PureMove_NoRot_Fwd_0.26v0_Stop", d_fwd, 0.26),
        ("G3_PureMove_NoRot_Back_0.16v0_Stop", -d_fwd, 0.16),
        ("G3_PureMove_NoRot_Left_0.15v0_Stop", d_left, 0.15),
    ]:
        probes.append({
            "kind": "G3_MOVING_NO_ROT",
            "name": nm,
            "q": ready["q"], "v": ready["v"], "a": ready["a"],
            "dir": dv, "dist_L": 0.0, "v_froude": vf, "w_dl": 0.0, "rot_weight": 0.42,
        })

    # Group 4 (12..15): Pure In-Place Turn (v ~ 0) + Stop & Steered Curved Walk + Stop
    for nm, vf, wd in [
        ("G4_PureTurn_InPlace_Left_75deg_s_Stop", 0.0, 0.46),
        ("G4_PureTurn_InPlace_Right_75deg_s_Stop", 0.0, -0.46),
        ("G4_SteeredWalk_Left_0.18v0_55deg_s_Stop", 0.18, 0.34),
        ("G4_SteeredWalk_Right_0.18v0_55deg_s_Stop", 0.18, -0.34),
    ]:
        probes.append({
            "kind": "G4_TURN_AND_STOP",
            "name": nm,
            "q": ready["q"], "v": ready["v"], "a": ready["a"],
            "dir": d_fwd, "dist_L": 0.0, "v_froude": vf, "w_dl": wd, "rot_weight": 0.55,
        })

    assert len(probes) == M

    # Setup GPU Batched Receding-Horizon Predictive Spline Planner (exact working Dial-MPC kernel from core/)
    H = int(scale.H_mpc)
    K = 7
    B_basis = make_spline_basis(H, K, device)
    h_weights = [float(0.30 + 0.70 * (((h + 1.0) / float(H)) ** 2) + (2.5 if h == H - 1 else 0.0)) for h in range(H)]

    ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
    wp.to_torch(gpu_env.mjw_data.xfrc_applied).zero_()
    qfrc_gpu = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
    geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)

    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    n0_t = torch.tensor(n0, dtype=torch.float32, device=device)
    orig_t = torch.tensor(origin, dtype=torch.float32, device=device)

    cpu_envs = [
        BlindRobotEnv(
            robot=args.robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(M)
    ]
    fat_m = np.zeros((M, bio.A), dtype=np.float32)
    imp_m = np.zeros((M, bio.A), dtype=np.float32)
    com_init_m = np.zeros((M, 3), dtype=np.float64)
    p_ref_m = np.zeros((M, 3), dtype=np.float64)
    R_ref_m = np.zeros((M, 3, 3), dtype=np.float64)
    rot_w_m = np.array([float(p["rot_weight"]) for p in probes], dtype=np.float32)
    is_g1_m = np.array([p["kind"] == "G1_FLOOR_TO_READY" for p in probes], dtype=bool)
    is_g2_m = np.array([p["kind"] == "G2_STATIC_A_TO_B" for p in probes], dtype=bool)

    q0_list, v0_list, a0_list = [], [], []
    u_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    tgt_logs: list[list[np.ndarray]] = [[] for _ in range(M)]

    for m, pr in enumerate(probes):
        ce = cpu_envs[m]
        ce.reset(seed=0)
        sync_cpu_state(ce, pr["q"], pr["v"], pr["a"])
        q0_list.append(ce.data.qpos.astype(np.float32).copy())
        v0_list.append(ce.data.qvel.astype(np.float32).copy())
        a0_list.append(ce._smoothed_action.astype(np.float32).copy())
        c0 = np.sum(ce.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        com_init_m[m] = c0
        c0_rel = c0 - origin
        c0_h = c0_rel - float(np.dot(c0_rel, n0)) * n0
        if pr["kind"] == "G2_STATIC_A_TO_B":
            p_ref_m[m] = origin + c0_h + (float(pr["dist_L"]) * L) * pr["dir"] + h_ready * n0
        else:
            p_ref_m[m] = origin + c0_h + h_ready * n0
        R_ref_m[m] = R_ready.copy()

    rot_w_rep = torch.as_tensor(rot_w_m, device=device).repeat_interleave(S)
    is_g1_rep = torch.as_tensor(is_g1_m, device=device).repeat_interleave(S)
    is_g2_rep = torch.as_tensor(is_g2_m, device=device).repeat_interleave(S)

    U_mean = torch.zeros((M, K, bio.A), dtype=torch.float32, device=device)
    torch.manual_seed(args.seed)
    nq, nv, A = cpu_env.model.nq, cpu_env.model.nv, bio.A
    replan_step = 2

    def advance_probe_ref(m_idx: int, tick_idx: int, cur_com: np.ndarray, p_cur: np.ndarray, R_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        pr = probes[m_idx]
        in_stop = tick_idx >= T_move
        if pr["kind"] == "G1_FLOOR_TO_READY":
            # Vertical target at h_ready above current footprint until reaching >= 0.75 * h_ready
            cr = cur_com - origin
            ch = cr - float(np.dot(cr, n0)) * n0
            if float(np.dot(cr, n0)) < 0.75 * h_ready:
                return origin + ch + h_ready * n0, R_cur, True
            return p_cur, R_cur, True
        if pr["kind"] == "G2_STATIC_A_TO_B":
            return p_cur, R_cur, False
        if in_stop:
            return p_cur, R_cur, True
        # Active moving target (G3 or G4)
        R_nxt = rodrigues_axis_angle_np(n0, float(pr["w_dl"]) * sc.omega0 * dt) @ R_cur
        if pr["kind"] == "G4_TURN_AND_STOP":
            f_dir = R_nxt[:, 0] - float(np.dot(R_nxt[:, 0], n0)) * n0
            fn = float(np.linalg.norm(f_dir))
            f_dir = (f_dir / fn) if fn > 0.2 else pr["dir"]
        else:
            f_dir = pr["dir"]
        p_nxt = p_cur + (float(pr["v_froude"]) * sc.v0 * dt) * f_dir
        # Horizontal carrot leash `0.48 * L` so stalled robot always feels local pull
        if float(pr["v_froude"]) > 0.0:
            pr_rel = p_nxt - origin
            ph = pr_rel - float(np.dot(pr_rel, n0)) * n0
            cr = cur_com - origin
            ch = cr - float(np.dot(cr, n0)) * n0
            dh = ph - ch
            dn = float(np.linalg.norm(dh))
            if dn > 0.48 * L:
                dh = dh * ((0.48 * L) / dn)
            p_nxt = origin + ch + dh + h_ready * n0
        return p_nxt, R_nxt, False

    for t_tick in range(0, T_tot, replan_step):
        q_np = np.zeros((M, nq), dtype=np.float32)
        v_np = np.zeros((M, nv), dtype=np.float32)
        a_np = np.zeros((M, A), dtype=np.float32)
        for m in range(M):
            ce = cpu_envs[m]
            q_np[m] = ce.data.qpos.astype(np.float32)
            v_np[m] = ce.data.qvel.astype(np.float32)
            a_np[m] = ce._smoothed_action.astype(np.float32)

        # Precompute H-step reference trajectory `(M, H, 3)` and `(M, H, 3, 3)` and `stop_mask (M, H)`
        p_hor_np = np.zeros((M, H, 3), dtype=np.float32)
        R_hor_np = np.zeros((M, H, 3, 3), dtype=np.float32)
        stop_hor_np = np.zeros((M, H), dtype=np.float32)
        for m in range(M):
            pc = p_ref_m[m].copy()
            Rc = R_ref_m[m].copy()
            cc = np.sum(cpu_envs[m].data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            for h in range(H):
                pc, Rc, st_fl = advance_probe_ref(m, t_tick + h, cc, pc, Rc)
                p_hor_np[m, h] = pc.astype(np.float32)
                R_hor_np[m, h] = Rc.astype(np.float32)
                stop_hor_np[m, h] = 1.0 if st_fl else 0.0

        p_hor_gpu = torch.as_tensor(p_hor_np, device=device).repeat_interleave(S, dim=0)    # (N_tot, H, 3)
        R_hor_gpu = torch.as_tensor(R_hor_np, device=device).repeat_interleave(S, dim=0)    # (N_tot, H, 3, 3)
        stop_hor_gpu = torch.as_tensor(stop_hor_np, device=device).repeat_interleave(S, dim=0)

        q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
        fat_rep0 = torch.as_tensor(fat_m, device=device).repeat_interleave(S, dim=0)
        imp_rep0 = torch.as_tensor(imp_m, device=device).repeat_interleave(S, dim=0)

        sigmas = (0.80, 0.45, 0.22, 0.09) if t_tick == 0 else (0.42, 0.16, 0.07)
        for sig in sigmas:
            gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
            U_cand = torch.clamp(U_mean.unsqueeze(1) + sig * torch.randn((M, S, K, A), device=device), -1.0, 1.0)
            U_cand[:, 0, :, :] = U_mean
            actions_all = torch.einsum("hk,nka->nha", B_basis, U_cand.reshape(N_tot, K, A))

            R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
            ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
            fat_c = fat_rep0.clone()
            imp_c = imp_rep0.clone()
            prev_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :].clone(), nan=0.0)
            prev_u = a_rep.clone()

            for h in range(H):
                u_raw = actions_all[:, h, :]
                u_deg = bio.degrade_action_gpu(u_raw, fat_c, imp_c)
                bad_env = fast_plan_step_unassisted(gpu_env, u_deg)
                fat_c, imp_c, tp_h, fp_h, eff_h = bio.step_biology_gpu(gpu_env, qfrc_gpu, fat_c, imp_c)

                cur_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                Rb_now = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                v_body_dl = torch.sqrt(torch.mean(torch.sum(((cur_all_g - prev_all_g) / dt) ** 2, dim=-1), dim=-1)) / sc.v0
                du_sq = ((u_raw - prev_u) ** 2).mean(dim=-1)
                prev_all_g = cur_all_g.clone()
                prev_u = u_raw

                bad_h = bad_env | (fp_h > bio.crit_fragile_pain) | (tp_h > bio.crit_tot_pain) | (v_body_dl > 6.5)
                ever_bad = ever_bad | bad_h

                p_tgt_h = p_hor_gpu[:, h, :]
                R_tgt_h = R_hor_gpu[:, h, :, :]
                st_h = stop_hor_gpu[:, h]

                # 1) Spatial / Elevation objective (dimensionless in L)
                com_elev = ((com_now - orig_t.view(1, 3)) * n0_t.view(1, 3)).sum(dim=-1)
                h_err_dl = (com_elev - h_ready).abs() / L
                d3_dl = torch.linalg.norm(com_now - p_tgt_h, dim=-1) / L

                # For G1 (Floor -> Ready), horizontal CoM shift is completely free (`h_err_dl` only);
                # For G2 (Static Point B) & G3/G4, `d3_dl` includes both horizontal target and `h_ready`!
                pos_err_dl = torch.where(is_g1_rep, h_err_dl, d3_dl)
                r_pos = -2.4 * pos_err_dl + 2.2 * torch.exp(-pos_err_dl / 0.16) - 1.5 * (~is_g1_rep & (com_elev < 0.55 * h_ready)).float()

                # 2) Optional attitude / no-rotation objective (`rot_w_rep == 0` for G1 and G2!)
                R_rel = torch.matmul(Rb_now.transpose(1, 2), R_tgt_h)
                I3 = torch.eye(3, device=device).unsqueeze(0)
                rot_frob_sq = ((R_rel - I3) ** 2).sum(dim=(1, 2))
                r_rot = -rot_w_rep * (0.45 * rot_frob_sq)

                # 3) Calm Stop / Arrest objective (when in Stop window OR within 0.10 L of static Point B)
                near_goal = (is_g2_rep & (d3_dl <= 0.12)).float()
                arrest_gate = torch.maximum(st_h * torch.exp(-pos_err_dl / 0.18), near_goal)
                r_stop = arrest_gate * (1.6 * torch.exp(-v_body_dl / 0.10) - 0.55 * v_body_dl)

                # 4) Local biological pain & effort cost
                r_bio = -0.45 * (tp_h + 2.0 * fp_h) - 0.06 * eff_h - 0.03 * du_sq

                step_r = h_weights[h] * (r_pos + r_rot + r_stop + r_bio) - 50.0 * bad_h.float()
                R_tot = R_tot + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

            valid = (~ever_bad) & torch.isfinite(R_tot)
            R_ms, v_ms = R_tot.view(M, S), valid.view(M, S)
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

        act_chunk = torch.einsum("hk,mka->mha", B_basis[:replan_step], U_mean).detach().cpu().numpy()
        U_mean = shift_spline_knots_batch(U_mean, replan_step, H, K, B_basis)

        n_exec = min(replan_step, T_tot - t_tick)
        for s_i in range(n_exec):
            for m in range(M):
                ce = cpu_envs[m]
                cc_b = np.sum(ce.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
                p_ref_m[m], R_ref_m[m], _ = advance_probe_ref(m, t_tick + s_i, cc_b, p_ref_m[m], R_ref_m[m])
                tgt_logs[m].append(p_ref_m[m].astype(np.float32).copy())
                u_raw_c = act_chunk[m, s_i].astype(np.float32)
                u_logs[m].append(u_raw_c.copy())
                u_deg_c = bio.degrade_action_cpu(u_raw_c, fat_m[m], imp_m[m])
                ce.step(u_deg_c.astype(np.float64))
                fat_m[m], imp_m[m], _, _, _ = bio.step_biology_cpu(ce.data, fat_m[m], imp_m[m])

        if (t_tick + n_exec) % 30 == 0 or (t_tick + n_exec) >= T_tot:
            log(f"  [WAVE] tick {t_tick + n_exec:3d}/{T_tot} ({(t_tick + n_exec)*dt:.2f}s) | elapsed={time.perf_counter()-t_start:.1f}s")

    for ce in cpu_envs:
        ce.close()

    # Authoritative fp64 CPU Re-Verification, Honest Metrics Report, Playable Bundle & Visual Filmstrips
    ver_env = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    results_summary: list[dict[str, Any]] = []
    playable_entries: list[dict[str, Any]] = []
    film_rows: list[Image.Image] = []

    # Render 10 representative rows across all 4 groups
    render_indices = [0, 1, 4, 5, 6, 7, 8, 9, 12, 14]

    for m, pr in enumerate(probes):
        sync_cpu_state(ver_env, q0_list[m], v0_list[m], a0_list[m])
        fat_v = np.zeros(bio.A, dtype=np.float32)
        imp_v = np.zeros(bio.A, dtype=np.float32)
        q_seq = [ver_env.data.qpos.astype(np.float32).copy()]
        com0 = np.sum(ver_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        Rb0 = basis.body_rot_world_cpu(ver_env.data)
        f0 = Rb0[:, 0] - float(np.dot(Rb0[:, 0], n0)) * n0
        yaw0 = math.atan2(float(np.dot(f0, d_left)), float(np.dot(f0, d_fwd))) if float(np.linalg.norm(f0)) > 0.2 else 0.0

        com_seq = [com0.copy()]
        vbody_seq = []
        max_fp, sum_tp = 0.0, 0.0
        pg = ver_env.data.geom_xpos[phys_gids].copy()

        for u_raw_c in u_logs[m]:
            ver_env.data.xfrc_applied[:] = 0.0
            u_deg_c = bio.degrade_action_cpu(u_raw_c, fat_v, imp_v)
            ver_env.step(u_deg_c.astype(np.float64))
            assert float(np.max(np.abs(ver_env.data.xfrc_applied))) == 0.0
            fat_v, imp_v, tp_v, fp_v, _ = bio.step_biology_cpu(ver_env.data, fat_v, imp_v)
            max_fp = max(max_fp, fp_v)
            sum_tp += tp_v
            ng = ver_env.data.geom_xpos[phys_gids].copy()
            vbody_seq.append(float(np.sqrt(np.mean(np.sum(((ng - pg) / dt) ** 2, axis=-1)))))
            pg = ng
            q_seq.append(ver_env.data.qpos.astype(np.float32).copy())
            com_seq.append(np.sum(ver_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0))

        com_arr = np.asarray(com_seq, dtype=np.float64)
        q_arr = np.asarray(q_seq, dtype=np.float32)
        t_arr = np.asarray([tgt_logs[m][0]] + tgt_logs[m], dtype=np.float32)

        Rb_end = basis.body_rot_world_cpu(ver_env.data)
        fe = Rb_end[:, 0] - float(np.dot(Rb_end[:, 0], n0)) * n0
        yaw_end = math.atan2(float(np.dot(fe, d_left)), float(np.dot(fe, d_fwd))) if float(np.linalg.norm(fe)) > 0.2 else yaw0
        dyaw_deg = math.degrees(math.atan2(math.sin(yaw_end - yaw0), math.cos(yaw_end - yaw0)))

        net_disp_xy = float(np.linalg.norm(com_arr[-1, :2] - com_arr[0, :2]))
        com_h_arr = (com_arr - origin[None, :]) @ n0
        min_h_after1s = float(np.min(com_h_arr[min(25, len(com_h_arr) - 1) :]))
        end_h = float(com_h_arr[-1])
        tail_vbody = float(np.mean(vbody_seq[-15:]))
        end_tgt_dist = float(np.linalg.norm(com_arr[-1] - t_arr[-1]))

        rec = {
            "id": m,
            "kind": pr["kind"],
            "name": pr["name"],
            "net_travel_m": round(net_disp_xy, 3),
            "net_travel_L": round(net_disp_xy / L, 3),
            "mean_move_speed_mps": round(float(np.linalg.norm(com_arr[T_move, :2] - com_arr[0, :2])) / (T_move * dt), 3),
            "net_yaw_change_deg": round(dyaw_deg, 1),
            "min_com_h_after_1s_m": round(min_h_after1s, 3),
            "end_com_h_m": round(end_h, 3),
            "ready_com_h_m": round(h_ready, 3),
            "end_target_err_m": round(end_tgt_dist, 3),
            "tail_stop_body_rms_mps": round(tail_vbody, 3),
            "max_fragile_pain": round(max_fp, 3),
            "mean_total_pain": round(sum_tp / max(len(vbody_seq), 1), 3),
            "end_max_fatigue": round(float(np.max(fat_v)), 3),
        }
        results_summary.append(rec)
        log(
            f"  [{m:02d} {pr['name']:40s}] travel={rec['net_travel_m']:.2f}m ({rec['mean_move_speed_mps']:.2f}m/s) | "
            f"dYaw={rec['net_yaw_change_deg']:+6.1f}deg | h_min={rec['min_com_h_after_1s_m']:.2f}m -> h_end={rec['end_com_h_m']:.2f}m "
            f"(ready={h_ready:.2f}m) | stopRMS={rec['tail_stop_body_rms_mps']:.2f}m/s | fragPain={rec['max_fragile_pain']:.2f}"
        )

        title_txt = (
            f"[{m:02d}] {pr['name']} | travel={rec['net_travel_m']:.2f}m ({rec['mean_move_speed_mps']:.2f}m/s), "
            f"dYaw={rec['net_yaw_change_deg']:+.0f}deg, h={rec['min_com_h_after_1s_m']:.2f}..{rec['end_com_h_m']:.2f}m, "
            f"stopSpd={rec['tail_stop_body_rms_mps']:.2f}m/s, fragPain={rec['max_fragile_pain']:.2f}"
        )
        playable_entries.append({
            "qpos": q_arr,
            "pt": com_arr.astype(np.float32),
            "tgt": t_arr,
            "category": pr["kind"],
            "title": title_txt,
            "subtitle": f"robot={args.robot}, fp64 xfrc=0 verified",
            "steps": int(len(q_arr)),
        })
        if m in render_indices:
            film_rows.append(
                render_locomotion_filmstrip_row(
                    ver_env.model, basis, q_arr, t_arr, L, dt, title_txt, wide_cam=(pr["kind"] in ("G2_STATIC_A_TO_B", "G3_MOVING_NO_ROT"))
                )
            )

    ver_env.close()
    cpu_env.close()

    out_npz = out_dir / "honest_locomotion_playable.npz"
    save_playable_bundle_atomic(out_npz, args.robot, playable_entries)

    out_png = out_dir / "visual_honest_locomotion_audit.png"
    if film_rows:
        sheet = Image.new("RGB", (film_rows[0].width, sum(r.height for r in film_rows)), (14, 18, 24))
        yo = 0
        for r_im in film_rows:
            sheet.paste(r_im, (0, yo))
            yo += r_im.height
        sheet.save(out_png)

    out_json = out_dir / "HONEST_LOCOMOTION_REPORT.json"
    out_json.write_text(json.dumps({"robot": args.robot, "ready_com_h_m": round(h_ready, 4), "probes": results_summary}, indent=2), encoding="utf-8")
    log(f"[DONE in {time.perf_counter()-t_start:.1f}s] Saved playable -> {out_npz} | filmstrip -> {out_png} | report -> {out_json}")


if __name__ == "__main__":
    main()
