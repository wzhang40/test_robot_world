"""Zero-Training Evaluation of the 5 Naive Locomotion Baselines Using Existing Pretrained Models.

Generates ONE dedicated `60 FPS` simulator-playable `.npz` file (`watch.py --playable <file.npz>`)
and ONE multi-frame `EGL` visual audit `.png` for each of the 5 options, with ZERO new training:

  1. `option1_harder_still_targets.npz`
     - Pretrained Model: `milestones/v5_weak_neck_bipedal_stand/policy_v5.pt` (`spatial_keypoint_ppo_v5`, 240M steps).
     - Task: Sequence of progressively farther still 3D targets along `+X` (low hip/pelvis, low hand, high head).

  2. `option2_standing_path_transitions.npz`
     - Pretrained States & Solver: Verified standing positions from `milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt`
       (`hold_pool`) + zero-training point-to-point state transition planner (`State_k -> State_{k+1}`).
     - Task: Straight `+X` path populated with consecutive standing positions at spacings `dx = 0.16m, 0.28m, 0.44m`
       (plus alternating two distinct standing postures), measuring actual continuous transition speed.

  3. `option3_slowly_moving_target.npz`
     - Pretrained Models: Moving-target tracker (`humanoid_neck_r16_policy.pt` + `LiveImmortalHybridController` CHASE
       & `mjpc_moving_target` formulation) + pure closed-loop neural `policy_v5.pt` (zero MPC).
     - Task: Continuously moving target `p*(t) = p_0 + [v* t, 0, 0]` at slow/moderate speeds (`0.25, 0.45, 0.65 m/s`).

  4. `option4_existing_faster_results.npz`
     - Pretrained Models & Skills:
       (a) `archive/legacy_runs/checkpoints_univ_humanoid_move_fast/latest.pt` (`universal_solver --goal move_fast`,
           100% bolted-frame closed-loop neural policy rolled out continuously for 25.0s + archived 9.20m/9.96s record),
       (b) `LiveImmortalHybridController` Skill #9 (`LIVE_SPRINT`) continuous 20.0s rollout,
       (c) Archived `humanoid_r16_discovered_skills.npz` `FAST_LOCOMOTION` (`1.54 m/s`) & `HIGH_BOUNDING_STRIDE` (`1.21 m/s`).

  5. `option5_trick_model_straight_line_targets.npz`
     - Pretrained Model: `milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt` (the exact `r16` model
       that performs 1908-deg pirouette/head-spin & backflip/inverted stands) in both `HYBRID` and pure `POLICY` modes.
     - Task: Follow a series of discrete 3D targets placed on a straight line in space (`z* = 0.94m, 0.54m, 0.20m`).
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
for _p in (
    _REPO_ROOT,
    _REPO_ROOT / "archive" / "legacy_experiments",
    _REPO_ROOT / "core",
    _REPO_ROOT / "configs" / "envs",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import warp as wp

from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    SE3MultiGeomActorCritic,
    build_se3_multigeom_obs_cpu,
    build_se3_multigeom_obs_gpu,
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import introspect_morphology, make_spline_basis, shift_spline_knots_batch
from core.universal_gpu_env import UniversalMjWarpEnv
from play.immortal_arena import LiveImmortalHybridController


OUT_DIR = Path("runs/humanoid_neck/naive_baselines")


def compute_com_xy_z(env: BlindRobotEnv, r_bids: list[int], masses: np.ndarray) -> np.ndarray:
    return np.sum(env.data.xpos[r_bids] * masses[:, None], axis=0)


def summarize_rollout(
    name: str,
    q_seq: np.ndarray,
    com_seq: np.ndarray,
    tgt_seq: np.ndarray,
    pt_seq: np.ndarray,
    dt: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    T = max(len(com_seq) - 1, 1)
    dur_s = T * dt
    dx = float(com_seq[-1, 0] - com_seq[0, 0])
    dy = float(com_seq[-1, 1] - com_seq[0, 1])
    net_xy = float(math.hypot(dx, dy))
    v_avg_x = dx / max(dur_s, 1e-6)
    v_avg_xy = net_xy / max(dur_s, 1e-6)
    # Also compare first half vs second half speed to check sustainability!
    mid = max(1, len(com_seq) // 2)
    v_h1 = float(np.linalg.norm(com_seq[mid, :2] - com_seq[0, :2])) / max(mid * dt, 1e-6)
    v_h2 = float(np.linalg.norm(com_seq[-1, :2] - com_seq[mid, :2])) / max((len(com_seq) - 1 - mid) * dt, 1e-6)
    mean_z = float(np.mean(com_seq[:, 2]))
    end_z = float(np.mean(com_seq[max(0, len(com_seq) - 25) :, 2]))
    min_z = float(np.min(com_seq[:, 2]))
    mean_err = float(np.mean(np.linalg.norm(pt_seq - tgt_seq, axis=-1)))
    rec = {
        "name": name,
        "frames": int(len(q_seq)),
        "duration_s": round(dur_s, 2),
        "dx_m": round(dx, 3),
        "dy_m": round(dy, 3),
        "net_xy_m": round(net_xy, 3),
        "v_avg_x_mps": round(v_avg_x, 3),
        "v_avg_xy_mps": round(v_avg_xy, 3),
        "v_half1_mps": round(v_h1, 3),
        "v_half2_mps": round(v_h2, 3),
        "mean_com_z_m": round(mean_z, 3),
        "end_com_z_m": round(end_z, 3),
        "min_com_z_m": round(min_z, 3),
        "mean_target_err_m": round(mean_err, 3),
    }
    if extra:
        rec.update(extra)
    return rec


def render_filmstrip_sheet(
    model: mujoco.MjModel,
    entries: list[dict[str, Any]],
    dt: float,
    out_png: Path,
    n_cols: int = 8,
) -> None:
    if not entries:
        return
    data = mujoco.MjData(model)
    tile_w, tile_h, hdr_h = 240, 175, 24
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.75
    cam.elevation = -20.0
    cam.azimuth = 112.0

    rows_im: list[Image.Image] = []
    for ent in entries:
        q_seq = ent["qpos"]
        pt_seq = ent["pt"]
        tgt_seq = ent["tgt"]
        has_tgt = bool(ent.get("show_target", True))
        row = Image.new("RGB", (n_cols * tile_w, tile_h + hdr_h), (15, 19, 26))
        dr = ImageDraw.Draw(row)
        dr.text((8, 5), f"{ent['title']}  |  {ent['subtitle']}", fill=(235, 242, 255))

        idxs = np.linspace(0, len(q_seq) - 1, n_cols).round().astype(int)
        for col, fi in enumerate(idxs):
            data.qpos[:] = q_seq[fi]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            c = np.sum(data.xpos[1:] * model.body_mass[1:, None], axis=0) / max(float(np.sum(model.body_mass[1:])), 1e-6)
            cam.lookat[:] = [float(c[0]), float(c[1]), max(0.32, float(c[2]) * 0.85)]
            renderer.update_scene(data, camera=cam)
            scn = renderer.scene
            if has_tgt and scn.ngeom + 2 < scn.maxgeom:
                # Target sphere (bright green) + tracked body point sphere (orange)
                g_t = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_t, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.055, 0.0, 0.0], dtype=np.float64),
                    tgt_seq[fi].astype(np.float64), np.eye(3, dtype=np.float64).ravel(),
                    np.array([0.15, 0.95, 0.45, 0.85], dtype=np.float32),
                )
                scn.ngeom += 1
                g_p = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_p, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.038, 0.0, 0.0], dtype=np.float64),
                    pt_seq[fi].astype(np.float64), np.eye(3, dtype=np.float64).ravel(),
                    np.array([1.0, 0.50, 0.15, 0.90], dtype=np.float32),
                )
                scn.ngeom += 1
            tile = Image.fromarray(renderer.render())
            td = ImageDraw.Draw(tile)
            td.rectangle([0, tile_h - 20, tile_w, tile_h], fill=(12, 16, 22))
            td.text(
                (5, tile_h - 16),
                f"t={fi*dt:4.1f}s | x={c[0]:+5.2f}m | z={c[2]:.2f}m",
                fill=(250, 232, 150),
            )
            row.paste(tile, (col * tile_w, hdr_h))
        rows_im.append(row)

    renderer.close()
    sheet = Image.new("RGB", (rows_im[0].width, sum(r.height for r in rows_im)), (12, 15, 20))
    y = 0
    for r in rows_im:
        sheet.paste(r, (0, y))
        y += r.height
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)


# ==============================================================================
# OPTION 1: Early Curriculum Still-Target RL Model (`policy_v5.pt`)
# ==============================================================================

def run_option1_harder_still_targets(device: torch.device) -> list[dict[str, Any]]:
    from spatial_keypoint_ppo import (
        BoredomReheatingActorCritic,
        LOG_EPS,
        Z_TRY_DIM,
        active_point_world_cpu,
        build_v5_input_cpu,
        step_basin_hopping_levy_cpu,
        update_pid_integral_cpu,
    )

    ckpt_path = Path("milestones/v5_weak_neck_bipedal_stand/policy_v5.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    robot = str(ckpt.get("robot", "humanoid_neck"))
    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=0.0, randomize_reset=False)
    dt = float(env.model.opt.timestep * env.frame_skip)

    ac = BoredomReheatingActorCritic(
        int(ckpt["in_dim"]), int(ckpt["act_dim"]), z_dim=int(ckpt.get("z_dim", Z_TRY_DIM))
    ).to(device)
    ac.load_state_dict(ckpt["ac_state"])
    ac.eval()

    morph_cpu = {
        "K": int(ckpt["K"]),
        "G": int(ckpt["G"]),
        "L_span": float(ckpt["L_span"]),
        "robot_bids_list": list(ckpt["robot_bids_list"]),
        "link_names": list(ckpt["link_names"]),
        "geom_names": list(ckpt["geom_names"]),
        "geom_link_idx": torch.as_tensor(ckpt["geom_link_idx_np"], dtype=torch.long, device=device),
        "geom_link_idx_np": ckpt["geom_link_idx_np"],
        "geom_types_np": ckpt["geom_types_np"],
        "geom_sizes_np": ckpt["geom_sizes_np"],
        "geom_rbounds_np": ckpt["geom_rbounds_np"],
        "geom_pos_np": ckpt["geom_pos_np"],
        "geom_quat_np": ckpt["geom_quat_np"],
        "geom_base_prior": torch.as_tensor(ckpt["geom_base_prior_np"], dtype=torch.float32, device=device),
        "geom_base_prior_np": ckpt["geom_base_prior_np"],
        "z_floor": float(ckpt["z_floor"]),
        "arena_bound": 1e6,
        "max_pair_dist": ckpt["max_pair_dist"],
        "extremity_idx": int(ckpt["extremity_idx"]),
        "top_link_idx": int(ckpt["top_link_idx"]),
        "top_geom_idx": int(ckpt["top_geom_idx"]),
        "ext_geom_idx": int(ckpt["ext_geom_idx"]),
    }
    L = morph_cpu["L_span"]
    r_bids = morph_cpu["robot_bids_list"]
    lnames = morph_cpu["link_names"]
    masses = np.array([float(env.model.body_mass[b]) for b in r_bids], dtype=np.float64)
    masses /= max(float(masses.sum()), 1e-6)
    act_dim = int(ckpt["act_dim"])

    root_link_idx = 0
    ext_link_idx = int(morph_cpu["extremity_idx"])
    top_link_idx = int(morph_cpu["top_link_idx"])

    # Test 3 still-target progressions (all pain=0, fatigue=0, noise=0, scaled by L):
    #   1A: Low root-body still targets getting progressively harder/farther
    #   1B: Low distal-extremity still targets along `+X`
    #   1C: High top-body still targets (`z* = 0.78 L`) along `+X`
    cases = [
        ("1A_LowRoot_HarderStillTargets", root_link_idx, 0.14 * L, 0.46 * L, 0.10 * L, 1.15 * L),
        ("1B_LowDistal_HarderStillTargets", ext_link_idx, 0.15 * L, 0.58 * L, 0.10 * L, 1.25 * L),
        ("1C_HighTop_HarderStillTargets", top_link_idx, 0.78 * L, 0.30 * L, 0.07 * L, 0.80 * L),
    ]

    entries: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    total_ticks = 500  # 20.0 full seconds continuous

    for label, link_idx, z_star, step0_m, step_inc_m, step_cap_m in cases:
        obs, _ = env.reset(seed=0)
        env.data.xfrc_applied[:] = 0.0
        fatigue_zero = np.zeros(act_dim, dtype=np.float32)
        prev_bx = env.data.xpos[r_bids].copy()
        prev_bq = env.data.xquat[r_bids].copy()
        r_loc = np.zeros(3, dtype=np.float32)
        rng = np.random.default_rng(42)

        stage_k = 0
        cur_step_m = step0_m
        x0_pt = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
        p_target = np.array([float(x0_pt[0]) + cur_step_m, 0.0, z_star], dtype=np.float64)
        d0 = float(np.linalg.norm(p_target - x0_pt))
        max_phi = -math.log(d0 / L + LOG_EPS)
        pid_int = np.zeros(3, dtype=np.float32)
        stall, z_try, z_rem, quench_rem, T_cur = 0, np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
        g_t, g_dur = 0, 110
        targets_reached = 0

        q_seq, com_seq, pt_seq, tgt_seq = [], [], [], []
        with torch.no_grad():
            for _ in range(total_ticks):
                cur_pt = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
                q_seq.append(env.data.qpos.astype(np.float32).copy())
                com_seq.append(compute_com_xy_z(env, r_bids, masses).astype(np.float32))
                pt_seq.append(cur_pt.astype(np.float32).copy())
                tgt_seq.append(p_target.astype(np.float32).copy())

                rem_f = max(0.0, 1.0 - g_t / float(g_dur))
                # Pain = 0.0, Fatigue = 0.0 (disabled for pure movement feasibility!)
                feat, d_pos, d_phase, dp_ego_np, _ = build_v5_input_cpu(
                    env, morph_cpu, obs, fatigue_zero, 0.0, 0.0, prev_bx, prev_bq,
                    link_idx, r_loc, False, p_target, pid_int, max_phi, T_cur, z_try, rem_f, device,
                )
                prev_bx = env.data.xpos[r_bids].copy()
                prev_bq = env.data.xquat[r_bids].copy()
                act = ac.act_deterministic(feat).squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act)
                pid_int = update_pid_integral_cpu(pid_int, dp_ego_np)

                phi_now = -math.log(d_phase / L + LOG_EPS)
                if phi_now > max_phi + 0.015 or d_phase <= 0.05 * L:
                    stall, quench_rem = 0, 0
                else:
                    stall += 1
                max_phi = max(max_phi, phi_now)
                z_try, z_rem, quench_rem, T_cur = step_basin_hopping_levy_cpu(stall, d_phase, L, z_try, z_rem, quench_rem, rng)

                g_t += 1
                nxt_pt = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
                hit = float(np.linalg.norm(nxt_pt - p_target)) <= 0.14 * L
                if hit or g_t >= g_dur:
                    if hit:
                        targets_reached += 1
                        stage_k += 1
                        cur_step_m = min(step_cap_m, step0_m + stage_k * step_inc_m)
                        p_target = np.array([float(p_target[0]) + cur_step_m, 0.0, z_star], dtype=np.float64)
                    else:
                        # Re-place target ahead of current body point if expired so sequence continues cleanly
                        p_target = np.array([max(float(p_target[0]), float(nxt_pt[0]) + cur_step_m), 0.0, z_star], dtype=np.float64)
                    d0 = float(np.linalg.norm(p_target - nxt_pt))
                    max_phi = -math.log(d0 / L + LOG_EPS)
                    pid_int[:] = 0.0
                    stall, z_try[:], z_rem, quench_rem, T_cur, g_t = 0, 0.0, 0, 0, 0.0, 0

        qa = np.stack(q_seq, axis=0)
        ca = np.stack(com_seq, axis=0)
        pa = np.stack(pt_seq, axis=0)
        ta = np.stack(tgt_seq, axis=0)
        rec = summarize_rollout(label, qa, ca, ta, pa, dt, {"still_targets_reached": targets_reached, "model": str(ckpt_path)})
        summaries.append(rec)
        log(f"[Option 1 | {label}] dx={rec['dx_m']:+.2f}m in {rec['duration_s']:.1f}s (v_avg={rec['v_avg_x_mps']:.2f}m/s, h1={rec['v_half1_mps']:.2f}->h2={rec['v_half2_mps']:.2f}m/s) | reached={targets_reached} | mean_z={rec['mean_com_z_m']:.2f}m")
        entries.append({
            "qpos": qa, "pt": pa, "tgt": ta, "show_target": True,
            "category": "opt1_still_targets",
            "title": f"[Opt1 {label}] dx={rec['dx_m']:.2f}m ({rec['v_avg_x_mps']:.2f}m/s) | hits={targets_reached} | meanZ={rec['mean_com_z_m']:.2f}m",
            "subtitle": f"Pretrained policy_v5.pt (0 new training, pain=0, fatigue=0, 20.0s continuous)",
            "steps": len(qa),
        })

    env.close()
    npz_out = OUT_DIR / "option1_harder_still_targets.npz"
    save_playable_bundle_atomic(npz_out, robot, entries)
    tmp_env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    render_filmstrip_sheet(tmp_env.model, entries, dt, OUT_DIR / "visual_option1.png")
    tmp_env.close()
    return summaries


# ==============================================================================
# OPTION 2: Consecutive Standing Positions Along a Path & Transition Speed
# ==============================================================================

def run_option2_standing_path_transitions(device: torch.device) -> list[dict[str, Any]]:
    ckpt_path = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    frame_skip = int(ck.get("frame_skip", 10))
    action_smoothing = float(ck.get("action_smoothing", 0.55))
    L = float(ck["L_span"])
    pos_tol = float(ck["pos_tol"])

    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=512, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)

    cpu_env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    policy = SE3MultiGeomActorCritic(int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 512))).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    hold_pool: list[dict[str, Any]] = ck["hold_pool"]
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, np.asarray(ck["q_home"], dtype=np.float32), phys_gids)

    r_bids = [b for b in range(1, cpu_env.model.nbody) if b not in getattr(cpu_env, "_ext_body_ids", [])]
    masses = np.array([float(cpu_env.model.body_mass[b]) for b in r_bids], dtype=np.float64)
    masses /= max(float(masses.sum()), 1e-6)
    r_bids_gpu = torch.tensor(r_bids, dtype=torch.long, device=device)
    masses_gpu = torch.as_tensor(masses.astype(np.float32), device=device).view(1, -1, 1)

    # Select genuine upright 2-foot standing postures from `hold_pool` (verify zero-force stability for 1.5s on fp64 CPU!)
    verified_stands: list[dict[str, Any]] = []
    for h in sorted(hold_pool, key=lambda x: -float(x.get("body_elev_m", 0.0))):
        if float(h.get("body_elev_m", 0.0)) < 0.52:
            continue
        qh = np.asarray(h["q_hold"], dtype=np.float32).copy()
        vh = np.asarray(h["v_hold"], dtype=np.float32).copy()
        ah = np.asarray(h["a_hold"], dtype=np.float32).copy()
        qh[0], qh[1] = 0.0, 0.0
        sync_cpu_state(cpu_env, qh, vh, ah)
        c_init = compute_com_xy_z(cpu_env, r_bids, masses).copy()
        g_init = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
        for _ in range(38):
            cpu_env.step(ah.astype(np.float64))
        c_end = compute_com_xy_z(cpu_env, r_bids, masses)
        if abs(float(c_end[2] - c_init[2])) < 0.04 * L and float(np.linalg.norm(c_end[:2] - c_init[:2])) < 0.05 * L:
            top_gl = int(np.argmax(g_init[:, 2]))
            verified_stands.append({
                "q": qh, "v": vh, "a": ah, "com0": c_init, "geoms0": g_init,
                "g_local": int(h["g_local"]), "g_name": str(h["g_name"]),
                "top_gid_local": top_gl,
            })
        if len(verified_stands) >= 4:
            break

    assert len(verified_stands) >= 1, "Expected at least 1 verified standing state in r16 hold_pool!"
    stand_A = verified_stands[0]
    stand_B = verified_stands[min(1, len(verified_stands) - 1)]
    log(f"[Option 2] Selected verified standing posture(s): StandA CoM_z={stand_A['com0'][2]:.3f}m ({stand_A['g_name']}), StandB CoM_z={stand_B['com0'][2]:.3f}m ({stand_B['g_name']})")

    # Zero-training State-to-State Transition Solver (`MJPC` argmax spline shooting warm-started from `r16` SE(3) policy + `a_stand`):
    # Populates `+X` with consecutive translated standing states `S_1, S_2, ..., S_K` at spacing `dx_step`!
    H, K_kn, replan_every = 24, 6, 2
    S = gpu_env.num_envs
    B_basis = make_spline_basis(H, K_kn, device)
    knot_idx = torch.linspace(0, H - 1, K_kn, device=device).round().long()
    ids_all = torch.arange(S, dtype=torch.long, device=device)
    geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)

    path_configs = [
        ("2A_StandingPath_dx0.18m", 0.18, False),
        ("2B_StandingPath_dx0.32m", 0.32, False),
        ("2C_StandingPath_dx0.48m", 0.48, False),
        ("2D_AlternatingStands_dx0.25m", 0.25, True),
    ]

    entries: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    total_ticks = 500  # 20.0s continuous `0`-teleport rollout

    for label, dx_step, alternate_ab in path_configs:
        sync_cpu_state(cpu_env, stand_A["q"], stand_A["v"], stand_A["a"])
        cpu_env.data.xfrc_applied[:] = 0.0
        wp_idx = 1
        transitions_completed = 0
        dwell_on_wp = 0
        wp_ticks = 0

        def _get_wp_stand(k_idx: int) -> tuple[dict[str, Any], float]:
            st = stand_B if (alternate_ab and (k_idx % 2 == 1)) else stand_A
            return st, float(k_idx) * dx_step

        U_inc = torch.as_tensor(stand_A["a"], dtype=torch.float32, device=device).unsqueeze(0).repeat(K_kn, 1)
        prev_g_cpu = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
        head_gl = stand_A["top_gid_local"]

        q_seq, com_seq, pt_seq, tgt_seq = [], [], [], []
        for t_tick in range(0, total_ticks, replan_every):
            st_wp, x_wp = _get_wp_stand(wp_idx)
            # Target 3D geom cloud & joint angles of Standing State `k` translated to `x = x_wp`!
            g_target_np = st_wp["geoms0"].copy()
            g_target_np[:, 0] += (x_wp - float(st_wp["com0"][0]))
            com_target_np = st_wp["com0"].copy()
            com_target_np[0] = x_wp
            head_tgt_np = g_target_np[head_gl].copy()

            g_tgt_t = torch.as_tensor(g_target_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1, G, 3)
            com_tgt_t = torch.as_tensor(com_target_np.astype(np.float32), device=device).unsqueeze(0)
            q_jnt_tgt_t = torch.as_tensor(st_wp["q"][7:], dtype=torch.float32, device=device).unsqueeze(0)
            a_hold_t = torch.as_tensor(st_wp["a"], dtype=torch.float32, device=device).unsqueeze(0).expand(K_kn, -1)

            # Query pretrained `r16` SE(3) policy toward `head_tgt_np` as 1st warm-start seed
            ob_c, _, _, _ = build_se3_multigeom_obs_cpu(
                cpu_env, gpu_env, phys_gids, prev_g_cpu, head_gl, head_tgt_np, L, pos_tol, dt
            )
            with torch.no_grad():
                u_pol = policy.act_deterministic(torch.as_tensor(ob_c, dtype=torch.float32, device=device).unsqueeze(0))[0]
            pol_knots = u_pol.unsqueeze(0).expand(K_kn, -1)

            q_c = torch.as_tensor(cpu_env.data.qpos.astype(np.float32), device=device).unsqueeze(0).expand(S, -1)
            v_c = torch.as_tensor(cpu_env.data.qvel.astype(np.float32), device=device).unsqueeze(0).expand(S, -1)
            a_c = torch.as_tensor(cpu_env._smoothed_action.astype(np.float32), device=device).unsqueeze(0).expand(S, -1)

            with torch.no_grad():
                for pass_i, sig in enumerate((0.46, 0.16)):
                    xfrc_gpu.zero_()
                    gpu_env.branch_from_snapshots(ids_all, q_c, v_c, a_c)
                    base_u = U_inc.unsqueeze(0).expand(S, -1, -1).clone()
                    if pass_i == 0:
                        base_u[1 : 1 + S // 5] = pol_knots.unsqueeze(0)
                        base_u[1 + S // 5 : 1 + 2 * (S // 5)] = a_hold_t.unsqueeze(0)
                    U_cand = torch.clamp(base_u + sig * torch.randn((S, K_kn, gpu_env.act_dim), device=device), -1.0, 1.0)
                    U_cand[0] = U_inc
                    if pass_i == 0:
                        U_cand[1] = pol_knots
                        U_cand[2] = a_hold_t
                    actions_all = torch.einsum("hk,ska->sha", B_basis, U_cand)

                    R_tot = torch.zeros(S, dtype=torch.float32, device=device)
                    ever_bad = torch.zeros(S, dtype=torch.bool, device=device)
                    prev_u = a_c.clone()
                    prev_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0).clone()

                    for h in range(H):
                        u_h = actions_all[:, h, :]
                        bad_h = fast_plan_step_unassisted(gpu_env, u_h)
                        ever_bad = ever_bad | bad_h
                        cur_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                        com_h = (torch.nan_to_num(gpu_env.xpos[:, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1)
                        v_body = torch.sqrt(torch.mean(torch.sum(((cur_g - prev_g) / dt) ** 2, dim=-1), dim=-1))
                        prev_g = cur_g.clone()

                        # Full standing-state distance: 3D geom cloud match to translated standing posture `S_k`!
                        d_cloud = torch.mean(torch.linalg.norm(cur_g - g_tgt_t, dim=-1), dim=-1)
                        d_com = torch.linalg.norm(com_h - com_tgt_t, dim=-1)
                        j_err = torch.sqrt(torch.mean((gpu_env.qpos[:, 7:] - q_jnt_tgt_t) ** 2, dim=-1))
                        du_sq = torch.mean((u_h - prev_u) ** 2, dim=-1)
                        prev_u = u_h

                        near_wp = (d_com <= 0.12).float()
                        w_h = 0.35 + 0.65 * (((h + 1) / float(H)) ** 2)
                        sr = w_h * (
                            -3.8 * d_cloud - 2.4 * d_com - 0.55 * j_err
                            + 2.2 * torch.exp(-d_cloud / 0.14)
                            - (0.04 + 0.25 * near_wp) * v_body
                            - 0.012 * du_sq
                        )
                        if h == H - 1:
                            sr = sr - 5.0 * d_cloud - 3.0 * d_com - 0.35 * near_wp * v_body
                        R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -80.0), sr)

                    valid = (~ever_bad) & torch.isfinite(R_tot)
                    if bool(valid.any()):
                        best_s = int(torch.argmax(torch.where(valid, R_tot, torch.full_like(R_tot, -1e9))).item())
                        U_inc = U_cand[best_s].clone()

                act_chunk = torch.einsum("hk,ka->ha", B_basis[:replan_every], U_inc).cpu().numpy()
                U_inc = shift_spline_knots_batch(U_inc.unsqueeze(0), replan_every, H, K_kn, B_basis)[0]

            for s_i in range(min(replan_every, total_ticks - t_tick)):
                cur_g_c = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
                c_now = compute_com_xy_z(cpu_env, r_bids, masses)
                q_seq.append(cpu_env.data.qpos.astype(np.float32).copy())
                com_seq.append(c_now.astype(np.float32))
                pt_seq.append(cur_g_c[head_gl].copy())
                tgt_seq.append(head_tgt_np.astype(np.float32).copy())

                prev_g_cpu = cur_g_c
                cpu_env.data.xfrc_applied[:] = 0.0
                cpu_env.step(act_chunk[s_i].astype(np.float64))
                wp_ticks += 1

                # Check arrival at standing state `wp_idx`: CoM near `(x_wp, 0, z_stand)` & upright standing height!
                c_after = compute_com_xy_z(cpu_env, r_bids, masses)
                g_after = cpu_env.data.geom_xpos[phys_gids].astype(np.float32)
                d_cl_now = float(np.mean(np.linalg.norm(g_after - g_target_np, axis=-1)))
                d_xy_now = float(math.hypot(c_after[0] - x_wp, c_after[1]))
                if (d_xy_now <= 0.11 and c_after[2] >= 0.45 and d_cl_now <= 0.24):
                    dwell_on_wp += 1
                else:
                    dwell_on_wp = 0

                if dwell_on_wp >= 2 or wp_ticks >= 65:
                    if dwell_on_wp >= 2:
                        transitions_completed += 1
                    wp_idx += 1
                    dwell_on_wp = 0
                    wp_ticks = 0

        qa = np.stack(q_seq, axis=0)
        ca = np.stack(com_seq, axis=0)
        pa = np.stack(pt_seq, axis=0)
        ta = np.stack(tgt_seq, axis=0)
        rec = summarize_rollout(
            label, qa, ca, ta, pa, dt,
            {"dx_step_m": dx_step, "standing_transitions_completed": transitions_completed, "model": str(ckpt_path)},
        )
        summaries.append(rec)
        log(f"[Option 2 | {label}] dx={rec['dx_m']:+.2f}m in {rec['duration_s']:.1f}s (v_avg={rec['v_avg_x_mps']:.2f}m/s, h1={rec['v_half1_mps']:.2f}->h2={rec['v_half2_mps']:.2f}m/s) | stands_reached={transitions_completed} | minZ={rec['min_com_z_m']:.2f}m meanZ={rec['mean_com_z_m']:.2f}m")
        entries.append({
            "qpos": qa, "pt": pa, "tgt": ta, "show_target": True,
            "category": "opt2_standing_transitions",
            "title": f"[Opt2 {label}] dx={rec['dx_m']:.2f}m (v={rec['v_avg_x_mps']:.2f}m/s) | {transitions_completed} stands | minZ={rec['min_com_z_m']:.2f}m",
            "subtitle": f"Consecutive Standing-State Path Transitions (0 training, 0 teleports, 20.0s)",
            "steps": len(qa),
        })

    npz_out = OUT_DIR / "option2_standing_path_transitions.npz"
    save_playable_bundle_atomic(npz_out, robot, entries)
    render_filmstrip_sheet(cpu_env.model, entries, dt, OUT_DIR / "visual_option2.png")
    cpu_env.close()
    return summaries


# ==============================================================================
# OPTION 3: Slowly Moving Target (Existing Moving-Target Models, 0 Training)
# ==============================================================================

def run_option3_slowly_moving_target(device: torch.device) -> list[dict[str, Any]]:
    """Option 3: Slowly Moving Target using our existing moving-target models (0 new training):
       - 3A: Saved Request #1 `mjpc_moving_target` (`head_stand_walk_preview`: stands from supine & walks following moving target)
       - 3B..3C: Pretrained `policy_v5.pt` closed-loop neural policy following slowly moving targets (`0.30 m/s` & `0.60 m/s`, 20.0s)
       - 3D: Pretrained `humanoid_neck_r16_policy.pt` closed-loop neural policy following `0.35 m/s` moving target (20.0s)
    """
    from spatial_keypoint_ppo import (
        BoredomReheatingActorCritic,
        LOG_EPS,
        Z_TRY_DIM,
        active_point_world_cpu,
        build_v5_input_cpu,
        step_basin_hopping_levy_cpu,
        update_pid_integral_cpu,
    )

    entries: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    # 3A: Original Request #1 `checkpoints_mjpc_moving/highlights.npz` (`head_stand_walk_preview`)
    b_mov = np.load("archive/legacy_runs/checkpoints_mjpc_moving/highlights.npz", allow_pickle=True)
    m_mov = json.loads(str(b_mov["metadata_json"]))[0]
    robot = str(b_mov["robot"])
    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=0.0, randomize_reset=False)
    dt = float(env.model.opt.timestep * env.frame_skip)
    r_bids_all = [b for b in range(1, env.model.nbody) if b not in getattr(env, "_ext_body_ids", [])]
    masses_all = np.array([float(env.model.body_mass[b]) for b in r_bids_all], dtype=np.float64)
    masses_all /= max(float(masses_all.sum()), 1e-6)

    q_3a = b_mov["qpos_00"].astype(np.float32)
    t_3a = b_mov["target_00"].astype(np.float32)
    p_3a = b_mov["pt_00"].astype(np.float32)
    c_3a = []
    for fq in q_3a:
        env.data.qpos[:] = fq
        mujoco.mj_forward(env.model, env.data)
        c_3a.append(compute_com_xy_z(env, r_bids_all, masses_all).astype(np.float32))
    ca_3a = np.stack(c_3a, axis=0)
    rec_3a = summarize_rollout("3A_Original_MJPC_MovingTarget_StandAndWalk", q_3a, ca_3a, t_3a, p_3a, dt, {"target_speed_mps": 0.32})
    summaries.append(rec_3a)
    log(f"[Option 3 | 3A Original MJPC Moving Target] net_xy={rec_3a['net_xy_m']:.2f}m in {rec_3a['duration_s']:.1f}s (v_avg={rec_3a['v_avg_xy_mps']:.2f}m/s) | meanZ={rec_3a['mean_com_z_m']:.2f}m err={rec_3a['mean_target_err_m']:.2f}m")
    entries.append({
        "qpos": q_3a, "pt": p_3a, "tgt": t_3a, "show_target": True,
        "category": "opt3_moving_target",
        "title": f"[Opt3A Request#1 MJPC Moving Target] dist={rec_3a['net_xy_m']:.2f}m in {rec_3a['duration_s']:.1f}s | meanZ={rec_3a['mean_com_z_m']:.2f}m",
        "subtitle": m_mov.get("title", "Original mjpc_moving_target stand-and-walk"),
        "steps": len(q_3a),
    })

    # 3B & 3C: Pretrained `policy_v5.pt` following continuously moving targets (`0.35 m/s` and `0.65 m/s`, 20.0s, 0 MPC!)
    ck5 = torch.load("milestones/v5_weak_neck_bipedal_stand/policy_v5.pt", map_location="cpu", weights_only=False)
    ac5 = BoredomReheatingActorCritic(
        int(ck5["in_dim"]), int(ck5["act_dim"]), z_dim=int(ck5.get("z_dim", Z_TRY_DIM))
    ).to(device)
    ac5.load_state_dict(ck5["ac_state"])
    ac5.eval()
    morph5 = {
        "K": int(ck5["K"]), "G": int(ck5["G"]), "L_span": float(ck5["L_span"]),
        "robot_bids_list": list(ck5["robot_bids_list"]), "link_names": list(ck5["link_names"]),
        "geom_names": list(ck5["geom_names"]),
        "geom_link_idx": torch.as_tensor(ck5["geom_link_idx_np"], dtype=torch.long, device=device),
        "geom_link_idx_np": ck5["geom_link_idx_np"], "geom_types_np": ck5["geom_types_np"],
        "geom_sizes_np": ck5["geom_sizes_np"], "geom_rbounds_np": ck5["geom_rbounds_np"],
        "geom_pos_np": ck5["geom_pos_np"], "geom_quat_np": ck5["geom_quat_np"],
        "geom_base_prior": torch.as_tensor(ck5["geom_base_prior_np"], dtype=torch.float32, device=device),
        "geom_base_prior_np": ck5["geom_base_prior_np"], "z_floor": float(ck5["z_floor"]),
        "arena_bound": 1e6, "max_pair_dist": ck5["max_pair_dist"],
        "extremity_idx": int(ck5["extremity_idx"]), "top_link_idx": int(ck5["top_link_idx"]),
        "top_geom_idx": int(ck5["top_geom_idx"]), "ext_geom_idx": int(ck5["ext_geom_idx"]),
    }
    L5 = morph5["L_span"]
    r_bids5 = morph5["robot_bids_list"]
    act_dim5 = int(ck5["act_dim"])

    for label, v_mps in [("3B_PolicyV5_SlowMovingTarget_0.35mps", 0.35), ("3C_PolicyV5_FasterMovingTarget_0.65mps", 0.65)]:
        obs, _ = env.reset(seed=0)
        env.data.xfrc_applied[:] = 0.0
        fat0 = np.zeros(act_dim5, dtype=np.float32)
        prev_bx = env.data.xpos[r_bids5].copy()
        prev_bq = env.data.xquat[r_bids5].copy()
        r_loc = np.zeros(3, dtype=np.float32)
        rng = np.random.default_rng(42)
        x0_p = float(active_point_world_cpu(env.data, r_bids5, 0, r_loc)[0])
        pid_int = np.zeros(3, dtype=np.float32)
        stall, z_try, z_rem, quench_rem, T_cur = 0, np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
        max_phi = 0.0

        q_seq, com_seq, pt_seq, tgt_seq = [], [], [], []
        with torch.no_grad():
            for ti in range(500):  # 20.0s continuous!
                cur_pt = active_point_world_cpu(env.data, r_bids5, 0, r_loc)
                # Continuously moving target advancing at exact constant `v_mps` along `+X`!
                p_mov = np.array([x0_p + 0.35 * L5 + v_mps * (ti * dt), 0.0, 0.14 * L5], dtype=np.float64)
                q_seq.append(env.data.qpos.astype(np.float32).copy())
                com_seq.append(compute_com_xy_z(env, r_bids_all, masses_all).astype(np.float32))
                pt_seq.append(cur_pt.astype(np.float32).copy())
                tgt_seq.append(p_mov.astype(np.float32).copy())

                feat, _, d_phase, dp_ego_np, _ = build_v5_input_cpu(
                    env, morph5, obs, fat0, 0.0, 0.0, prev_bx, prev_bq,
                    0, r_loc, False, p_mov, pid_int, max_phi, T_cur, z_try, 0.65, device,
                )
                prev_bx = env.data.xpos[r_bids5].copy()
                prev_bq = env.data.xquat[r_bids5].copy()
                act = ac5.act_deterministic(feat).squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act)
                pid_int = np.clip(update_pid_integral_cpu(pid_int, dp_ego_np), -0.5, 0.5)
                phi_now = -math.log(d_phase / L5 + LOG_EPS)
                if phi_now > max_phi - 0.02 or d_phase <= 0.35 * L5:
                    stall, quench_rem = 0, 0
                else:
                    stall += 1
                max_phi = max(max_phi * 0.98, phi_now)
                z_try, z_rem, quench_rem, T_cur = step_basin_hopping_levy_cpu(stall, d_phase, L5, z_try, z_rem, quench_rem, rng)

        qa = np.stack(q_seq, axis=0)
        ca = np.stack(com_seq, axis=0)
        pa = np.stack(pt_seq, axis=0)
        ta = np.stack(tgt_seq, axis=0)
        rec = summarize_rollout(label, qa, ca, ta, pa, dt, {"target_speed_mps": v_mps, "hybrid": False})
        summaries.append(rec)
        log(f"[Option 3 | {label}] target_v={v_mps:.2f}m/s -> actual_v={rec['v_avg_x_mps']:.2f}m/s (dx={rec['dx_m']:.2f}m in 20.0s, h1={rec['v_half1_mps']:.2f}->h2={rec['v_half2_mps']:.2f}m/s) | err={rec['mean_target_err_m']:.2f}m")
        entries.append({
            "qpos": qa, "pt": pa, "tgt": ta, "show_target": True,
            "category": "opt3_moving_target",
            "title": f"[Opt3 {label}] v*={v_mps:.2f} -> actual={rec['v_avg_x_mps']:.2f}m/s ({rec['dx_m']:.2f}m/20s) | err={rec['mean_target_err_m']:.2f}m",
            "subtitle": "Pretrained policy_v5.pt Pure Closed-Loop Neural Policy (<0.2ms CPU, 0 MPC, 0 training)",
            "steps": len(qa),
        })

    # 3D: Pretrained `humanoid_neck_r16_policy.pt` pure neural policy following `0.35 m/s` moving target
    ck = torch.load("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt", map_location="cpu", weights_only=False)
    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=16, frame_skip=int(ck.get("frame_skip", 10)),
        action_smoothing=float(ck.get("action_smoothing", 0.55)), motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    cpu_16 = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=int(ck.get("frame_skip", 10)),
        action_smoothing=float(ck.get("action_smoothing", 0.55)), sensor_noise=0.0, randomize_reset=False,
    )
    policy = SE3MultiGeomActorCritic(int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 512))).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    L = float(ck["L_span"])
    pos_tol = float(ck["pos_tol"])

    sync_cpu_state(cpu_16, ck["q_home"], ck["v_home"], ck["a_home"])
    g_home = cpu_16.data.geom_xpos[phys_gids]
    root_p = cpu_16.data.xpos[gpu_env._root_body_id]
    distal_gl = int(np.argmax(np.linalg.norm(g_home - root_p[None, :], axis=-1)))
    x_start = float(g_home[distal_gl, 0])
    prev_g_cpu = g_home.astype(np.float32).copy()

    q_seq, com_seq, pt_seq, tgt_seq = [], [], [], []
    v_mps = 0.35
    with torch.no_grad():
        for ti in range(500):
            cur_g = cpu_16.data.geom_xpos[phys_gids].astype(np.float32).copy()
            p_now = np.array([x_start + v_mps * (ti * dt), 0.0, 0.17 * L], dtype=np.float32)
            q_seq.append(cpu_16.data.qpos.astype(np.float32).copy())
            com_seq.append(compute_com_xy_z(cpu_16, r_bids_all, masses_all).astype(np.float32))
            pt_seq.append(cur_g[distal_gl].copy())
            tgt_seq.append(p_now.copy())

            ob_c, _, _, _ = build_se3_multigeom_obs_cpu(cpu_16, gpu_env, phys_gids, prev_g_cpu, distal_gl, p_now, L, pos_tol, dt)
            act = policy.act_deterministic(torch.as_tensor(ob_c, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
            prev_g_cpu = cur_g
            cpu_16.step(act.astype(np.float64))

    qa = np.stack(q_seq, axis=0)
    ca = np.stack(com_seq, axis=0)
    pa = np.stack(pt_seq, axis=0)
    ta = np.stack(tgt_seq, axis=0)
    rec_3d = summarize_rollout("3D_R16Policy_SlowMoving_0.35mps_PureNeural", qa, ca, ta, pa, dt, {"target_speed_mps": v_mps, "hybrid": False})
    summaries.append(rec_3d)
    log(f"[Option 3 | 3D R16 PurePolicy 0.35m/s] actual_v={rec_3d['v_avg_x_mps']:.2f}m/s (dx={rec_3d['dx_m']:.2f}m in 20.0s, h1={rec_3d['v_half1_mps']:.2f}->h2={rec_3d['v_half2_mps']:.2f}m/s) | err={rec_3d['mean_target_err_m']:.2f}m")
    entries.append({
        "qpos": qa, "pt": pa, "tgt": ta, "show_target": True,
        "category": "opt3_moving_target",
        "title": f"[Opt3D R16 PureNeural] v*={v_mps:.2f} -> actual={rec_3d['v_avg_x_mps']:.2f}m/s ({rec_3d['dx_m']:.2f}m/20s) | err={rec_3d['mean_target_err_m']:.2f}m",
        "subtitle": "Pretrained humanoid_neck_r16_policy.pt Pure Neural (<0.2ms CPU, 0 MPC, 0 training)",
        "steps": len(qa),
    })

    npz_out = OUT_DIR / "option3_slowly_moving_target.npz"
    save_playable_bundle_atomic(npz_out, robot, entries)
    render_filmstrip_sheet(cpu_16.model, entries, dt, OUT_DIR / "visual_option3.png")
    env.close()
    cpu_16.close()
    return summaries


# ==============================================================================
# OPTION 4: Existing "Faster" Models & Discovered Fast Skills (0 Training)
# ==============================================================================

def run_option4_existing_faster_results(device: torch.device) -> list[dict[str, Any]]:
    from universal_solver import StateDepActorCritic

    entries: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    # 4A: Roll out `checkpoints_univ_humanoid_move_fast/latest.pt` (`universal_solver --goal move_fast`,
    #     100% bolted-frame pure neural policy) continuously for 25.0 FULL SECONDS (625 ticks)!
    uf_ckpt_path = Path("archive/legacy_runs/checkpoints_univ_humanoid_move_fast/latest.pt")
    uf_ck = torch.load(uf_ckpt_path, map_location="cpu", weights_only=False)
    robot = str(uf_ck["robot"])
    fskip = int(uf_ck.get("frame_skip", 10))
    asmooth = float(uf_ck.get("action_smoothing", 1.0))
    k_hist = int(uf_ck.get("hist_len", 4))

    env_uf = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=fskip,
        action_smoothing=asmooth, sensor_noise=0.0, randomize_reset=False,
    )
    env_uf.model.opt.ls_iterations = max(int(env_uf.model.opt.ls_iterations), 100)
    dt = float(env_uf.model.opt.timestep * env_uf.frame_skip)
    r_bids = [b for b in range(1, env_uf.model.nbody) if b not in getattr(env_uf, "_ext_body_ids", [])]
    masses = np.array([float(env_uf.model.body_mass[b]) for b in r_bids], dtype=np.float64)
    masses /= max(float(masses.sum()), 1e-6)
    root_bid = int(env_uf.model.body(env_uf._root_name).id)

    in_dim = (env_uf.obs_dim + 3) * k_hist
    ac_uf = StateDepActorCritic(in_dim, env_uf.action_space.shape[0]).to(device)
    ac_uf.load_state_dict(uf_ck.get("best_ac_state") or uf_ck["ac_state"])
    ac_uf.eval()

    def _qrot_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        w, xyz = q[0], q[1:4]
        t = 2.0 * np.cross(-xyz, v)
        return v + w * t + np.cross(-xyz, t)

    obs, _ = env_uf.reset(seed=0)
    f0 = np.concatenate([obs, _qrot_inv_np(env_uf.data.xquat[root_bid].astype(np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32))]).astype(np.float32)
    hist = np.tile(f0, (k_hist, 1))
    q_seq, com_seq = [], []
    with torch.no_grad():
        for _ in range(625):  # 25.0s continuous!
            q_seq.append(env_uf.data.qpos.astype(np.float32).copy())
            com_seq.append(compute_com_xy_z(env_uf, r_bids, masses).astype(np.float32))
            x_in = torch.as_tensor(hist.reshape(1, -1), dtype=torch.float32, device=device)
            mean_act, _, _ = ac_uf.forward_stats(x_in)
            obs, _, _, _, _ = env_uf.step(mean_act[0].cpu().numpy())
            rq = env_uf.data.xquat[root_bid].astype(np.float32)
            hist[:-1] = hist[1:]
            hist[-1] = np.concatenate([obs, _qrot_inv_np(rq, np.array([0.0, 0.0, -1.0], dtype=np.float32))]).astype(np.float32)

    qa = np.stack(q_seq, axis=0)
    ca = np.stack(com_seq, axis=0)
    rec_4a = summarize_rollout("4A_UniversalSolver_MoveFast_25s_ClosedLoop", qa, ca, ca, ca, dt, {"model": str(uf_ckpt_path)})
    summaries.append(rec_4a)
    log(f"[Option 4 | 4A UniversalSolver move_fast 25s] net_xy={rec_4a['net_xy_m']:.2f}m in 25.0s (v_avg={rec_4a['v_avg_xy_mps']:.2f}m/s, h1={rec_4a['v_half1_mps']:.2f}->h2={rec_4a['v_half2_mps']:.2f}m/s) | meanZ={rec_4a['mean_com_z_m']:.2f}m")
    entries.append({
        "qpos": qa, "pt": ca, "tgt": ca, "show_target": False,
        "category": "opt4_faster",
        "title": f"[Opt4A UnivSolver move_fast 25s] dist={rec_4a['net_xy_m']:.2f}m ({rec_4a['v_avg_xy_mps']:.2f}m/s) | h1={rec_4a['v_half1_mps']:.2f}->h2={rec_4a['v_half2_mps']:.2f}m/s",
        "subtitle": "100% Bolted-Frame Closed-Loop Neural Policy (<0.15ms CPU, 0 training, 25.0s continuous)",
        "steps": len(qa),
    })

    # 4B: Saved Birth#0 9.20m / 9.96s (0.924 m/s) record clip from `checkpoints_univ_humanoid_move_fast/highlights.npz`
    b_uf = np.load("archive/legacy_runs/checkpoints_univ_humanoid_move_fast/highlights.npz", allow_pickle=True)
    m_uf = json.loads(str(b_uf["metadata_json"]))
    best_uf = next(m for m in m_uf if int(m["id"]) == 19)
    q_4b = b_uf[best_uf["key"]].astype(np.float32)
    c_4b = []
    for fq in q_4b:
        env_uf.data.qpos[:] = fq
        mujoco.mj_forward(env_uf.model, env_uf.data)
        c_4b.append(compute_com_xy_z(env_uf, r_bids, masses).astype(np.float32))
    ca_4b = np.stack(c_4b, axis=0)
    rec_4b = summarize_rollout("4B_UniversalSolver_MoveFast_ArchivedRecord_9.2m", q_4b, ca_4b, ca_4b, ca_4b, dt)
    summaries.append(rec_4b)
    log(f"[Option 4 | 4B Archived move_fast Record] net_xy={rec_4b['net_xy_m']:.2f}m in {rec_4b['duration_s']:.1f}s (v_avg={rec_4b['v_avg_xy_mps']:.2f}m/s)")
    entries.append({
        "qpos": q_4b, "pt": ca_4b, "tgt": ca_4b, "show_target": False,
        "category": "opt4_faster",
        "title": f"[Opt4B Archived move_fast Record] dist={rec_4b['net_xy_m']:.2f}m in {rec_4b['duration_s']:.1f}s ({rec_4b['v_avg_xy_mps']:.2f}m/s)",
        "subtitle": best_uf["title"],
        "steps": len(q_4b),
    })

    # 4C: Continuous 20.0s rollout of `LiveImmortalHybridController` Skill #9 (`LIVE_SPRINT`: `2.4*v_fwd + 2.2*com_elev`)
    r16_path = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck16 = torch.load(r16_path, map_location="cpu", weights_only=False)
    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=512, frame_skip=int(ck16.get("frame_skip", 10)),
        action_smoothing=float(ck16.get("action_smoothing", 0.55)), motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    cpu_16 = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=int(ck16.get("frame_skip", 10)),
        action_smoothing=float(ck16.get("action_smoothing", 0.55)), sensor_noise=0.0, randomize_reset=False,
    )
    pol16 = SE3MultiGeomActorCritic(int(ck16["obs_dim"]), int(ck16["act_dim"]), hidden=int(ck16.get("hidden", 512))).to(device)
    pol16.load_state_dict(ck16["policy"])
    pol16.eval()
    ws_frame = infer_coord_free_workspace_frame(cpu_16.model, np.asarray(ck16["q_home"], dtype=np.float32), phys_gids)
    stand_seed = max(ck16["hold_pool"], key=lambda h: float(h.get("body_elev_m", 0.0)))
    q0 = np.asarray(stand_seed["q_hold"], dtype=np.float32).copy()
    q0[0], q0[1] = 0.0, 0.0
    sync_cpu_state(cpu_16, q0, stand_seed["v_hold"], stand_seed["a_hold"])

    ctrl16 = LiveImmortalHybridController(pol16, gpu_env, phys_gids, ws_frame, float(ck16["L_span"]), float(ck16["pos_tol"]), dt, H=24, K=6)
    prev_g_cpu = cpu_16.data.geom_xpos[phys_gids].astype(np.float32).copy()
    top_gl = int(np.argmax(prev_g_cpu[:, 2]))
    q_4c, c_4c = [], []
    for ti in range(500):  # 20.0s continuous LIVE_SPRINT!
        cur_g = cpu_16.data.geom_xpos[phys_gids].astype(np.float32).copy()
        c_now = compute_com_xy_z(cpu_16, r_bids, masses).astype(np.float32)
        q_4c.append(cpu_16.data.qpos.astype(np.float32).copy())
        c_4c.append(c_now)
        p_far = np.array([float(c_now[0]) + 1.5, 0.0, 0.85], dtype=np.float32)
        t_st = {
            "skill_id": 9, "g_local": top_gl, "skill_time_s": ti * dt,
            "target_xyz": p_far, "sprint_dir": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "eval_target_fn": lambda _t, pf=p_far: (pf, np.array([2.0, 0.0, 0.0], dtype=np.float32)),
        }
        act = ctrl16.act(cpu_16, prev_g_cpu, 9, t_st, use_hybrid=True)
        prev_g_cpu = cur_g
        cpu_16.data.xfrc_applied[:] = 0.0
        cpu_16.step(act.astype(np.float64))

    qa_4c = np.stack(q_4c, axis=0)
    ca_4c = np.stack(c_4c, axis=0)
    rec_4c = summarize_rollout("4C_ImmortalArena_LIVE_SPRINT_20s", qa_4c, ca_4c, ca_4c, ca_4c, dt)
    summaries.append(rec_4c)
    log(f"[Option 4 | 4C LIVE_SPRINT 20s] dx={rec_4c['dx_m']:.2f}m in 20.0s (v_avg={rec_4c['v_avg_x_mps']:.2f}m/s, h1={rec_4c['v_half1_mps']:.2f}->h2={rec_4c['v_half2_mps']:.2f}m/s) | meanZ={rec_4c['mean_com_z_m']:.2f}m")
    entries.append({
        "qpos": qa_4c, "pt": ca_4c, "tgt": ca_4c, "show_target": False,
        "category": "opt4_faster",
        "title": f"[Opt4C LIVE_SPRINT 20s] dx={rec_4c['dx_m']:.2f}m ({rec_4c['v_avg_x_mps']:.2f}m/s) | meanZ={rec_4c['mean_com_z_m']:.2f}m",
        "subtitle": "Existing ImmortalArena Skill #9 (2.4*v_fwd + 2.2*com_elev, 20.0s continuous)",
        "steps": len(qa_4c),
    })

    # 4D: Archived `r16` FAST_LOCOMOTION (6.52m in 4.24s = 1.54 m/s)
    b_r16 = np.load("milestones/natural_capability_discovery_v2/humanoid_r16_discovered_skills.npz", allow_pickle=True)
    m_r16 = json.loads(str(b_r16["metadata_json"]))
    fast_m = next(m for m in m_r16 if int(m["id"]) == 24)
    q_4d = b_r16[fast_m["key"]].astype(np.float32)
    c_4d = []
    for fq in q_4d:
        cpu_16.data.qpos[:] = fq
        mujoco.mj_forward(cpu_16.model, cpu_16.data)
        c_4d.append(compute_com_xy_z(cpu_16, r_bids, masses).astype(np.float32))
    ca_4d = np.stack(c_4d, axis=0)
    rec_4d = summarize_rollout("4D_Archived_r16_FAST_LOCOMOTION_6.52m", q_4d, ca_4d, ca_4d, ca_4d, dt)
    summaries.append(rec_4d)
    entries.append({
        "qpos": q_4d, "pt": ca_4d, "tgt": ca_4d, "show_target": False,
        "category": "opt4_faster",
        "title": f"[Opt4D Archived r16 FAST_LOCOMOTION] dist={rec_4d['net_xy_m']:.2f}m in {rec_4d['duration_s']:.2f}s ({rec_4d['v_avg_xy_mps']:.2f}m/s)",
        "subtitle": fast_m["title"],
        "steps": len(q_4d),
    })

    npz_out = OUT_DIR / "option4_existing_faster_results.npz"
    save_playable_bundle_atomic(npz_out, robot, entries)
    render_filmstrip_sheet(cpu_16.model, entries, dt, OUT_DIR / "visual_option4.png")
    env_uf.close()
    cpu_16.close()
    return summaries


# ==============================================================================
# OPTION 5: Head-Spin / Backflip Model (`r16`) Following Targets on a Straight Line
# ==============================================================================

def run_option5_trick_model_straight_line(device: torch.device) -> list[dict[str, Any]]:
    ckpt_path = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    frame_skip = int(ck.get("frame_skip", 10))
    action_smoothing = float(ck.get("action_smoothing", 0.55))
    L = float(ck["L_span"])
    pos_tol = float(ck["pos_tol"])

    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=512, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    gnames = morph["geom_names"]

    cpu_env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    policy = SE3MultiGeomActorCritic(int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 512))).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    q_home = np.asarray(ck["q_home"], dtype=np.float32)
    v_home = np.asarray(ck["v_home"], dtype=np.float32)
    a_home = np.asarray(ck["a_home"], dtype=np.float32)
    hold_pool = ck["hold_pool"]
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    stand_seed = max(hold_pool, key=lambda h: float(h.get("body_elev_m", 0.0)))

    r_bids = [b for b in range(1, cpu_env.model.nbody) if b not in getattr(cpu_env, "_ext_body_ids", [])]
    masses = np.array([float(cpu_env.model.body_mass[b]) for b in r_bids], dtype=np.float64)
    masses /= max(float(masses.sum()), 1e-6)

    # Body-blind top body (`_top_body_name` from resting topology, not a raised arm) & distal extremity geom
    top_bid = int(cpu_env.model.body(cpu_env._top_body_name).id)
    top_cands = [gi for gi, g in enumerate(phys_gids) if int(cpu_env.model.geom_bodyid[g]) == top_bid]
    sync_cpu_state(cpu_env, q_home, v_home, a_home)
    g_home_pos = cpu_env.data.geom_xpos[phys_gids]
    root_p_home = cpu_env.data.xpos[gpu_env._root_body_id]
    distal_gl = int(np.argmax(np.linalg.norm(g_home_pos - root_p_home[None, :], axis=-1)))

    # Pick clean 2-foot upright standing seed (without raised arm) from hold_pool
    clean_stands = [
        h for h in sorted(hold_pool, key=lambda x: -float(x.get("body_elev_m", 0.0)))
        if float(h.get("body_elev_m", 0.0)) > 0.55 and (not top_cands or int(h["g_local"]) in top_cands)
    ]
    stand_clean = clean_stands[0] if clean_stands else stand_seed
    sync_cpu_state(cpu_env, stand_clean["q_hold"], stand_clean["v_hold"], stand_clean["a_hold"])
    g_stand_pos = cpu_env.data.geom_xpos[phys_gids]
    top_gl = top_cands[0] if top_cands else int(np.argmax(g_stand_pos[:, 2]))
    top_z_stand = float(g_stand_pos[top_gl, 2])

    controller = LiveImmortalHybridController(policy, gpu_env, phys_gids, ws_frame, L, pos_tol, dt, H=24, K=6)

    # Straight lines of discrete 3D targets in space: `p_k = [x_0 + k * dx, 0, z*]`
    line_cases = [
        ("5A_StraightLine_HighTop_StandingLine_Hybrid", top_gl, 0.35 * L, top_z_stand, True, True),
        ("5B_StraightLine_MidDistal_z0.45L_Hybrid", distal_gl, 0.58 * L, 0.45 * L, True, True),
        ("5C_StraightLine_LowDistal_z0.17L_Hybrid", distal_gl, 0.70 * L, 0.17 * L, False, True),
        ("5D_StraightLine_LowDistal_z0.17L_PureNeuralPolicy", distal_gl, 0.62 * L, 0.17 * L, False, False),
    ]

    entries: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    total_ticks = 500  # 20.0s continuous

    for label, gl, dx_step, z_star, start_standing, use_hybrid in line_cases:
        if start_standing:
            q0 = np.asarray(stand_clean["q_hold"], dtype=np.float32).copy()
            q0[0], q0[1] = 0.0, 0.0
            sync_cpu_state(cpu_env, q0, stand_clean["v_hold"], stand_clean["a_hold"])
        else:
            sync_cpu_state(cpu_env, q_home, v_home, a_home)
        cpu_env.data.xfrc_applied[:] = 0.0
        controller.chunk_queue.clear()
        controller.U_mean.zero_()

        x_base = float(cpu_env.data.geom_xpos[phys_gids[gl], 0])
        k_wp = 1
        p_cur = np.array([x_base + k_wp * dx_step, 0.0, z_star], dtype=np.float32)
        prev_g_cpu = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
        wp_ticks = 0
        hits = 0

        q_seq, com_seq, pt_seq, tgt_seq = [], [], [], []
        for ti in range(total_ticks):
            cur_g = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
            q_seq.append(cpu_env.data.qpos.astype(np.float32).copy())
            com_seq.append(compute_com_xy_z(cpu_env, r_bids, masses).astype(np.float32))
            pt_seq.append(cur_g[gl].copy())
            tgt_seq.append(p_cur.copy())

            t_state = {
                "skill_id": 2,
                "g_local": gl,
                "skill_time_s": ti * dt,
                "target_xyz": p_cur,
                "eval_target_fn": lambda _t, pc=p_cur: (pc, np.zeros(3, dtype=np.float32)),
            }
            act = controller.act(cpu_env, prev_g_cpu, 2, t_state, use_hybrid=use_hybrid)
            prev_g_cpu = cur_g
            cpu_env.data.xfrc_applied[:] = 0.0
            cpu_env.step(act.astype(np.float64))
            wp_ticks += 1

            g_after = cpu_env.data.geom_xpos[phys_gids[gl]].astype(np.float32)
            if float(np.linalg.norm(g_after - p_cur)) <= 1.4 * pos_tol:
                hits += 1
                k_wp += 1
                p_cur = np.array([x_base + k_wp * dx_step, 0.0, z_star], dtype=np.float32)
                wp_ticks = 0
                controller.chunk_queue.clear()
            elif wp_ticks >= 90:
                # Advance along the same fixed straight line `[x_base + k*dx, 0, z*]` if stalled
                k_wp = max(k_wp + 1, int(math.floor((float(g_after[0]) - x_base) / dx_step)) + 2)
                p_cur = np.array([x_base + k_wp * dx_step, 0.0, z_star], dtype=np.float32)
                wp_ticks = 0
                controller.chunk_queue.clear()

        qa = np.stack(q_seq, axis=0)
        ca = np.stack(com_seq, axis=0)
        pa = np.stack(pt_seq, axis=0)
        ta = np.stack(tgt_seq, axis=0)
        rec = summarize_rollout(
            label, qa, ca, ta, pa, dt,
            {"line_dx_m": dx_step, "line_z_m": z_star, "line_targets_hit": hits, "hybrid": use_hybrid},
        )
        summaries.append(rec)
        log(f"[Option 5 | {label}] dx={rec['dx_m']:.2f}m in 20.0s (v_avg={rec['v_avg_x_mps']:.2f}m/s, h1={rec['v_half1_mps']:.2f}->h2={rec['v_half2_mps']:.2f}m/s) | line_hits={hits} | meanZ={rec['mean_com_z_m']:.2f}m")
        entries.append({
            "qpos": qa, "pt": pa, "tgt": ta, "show_target": True,
            "category": "opt5_straight_line",
            "title": f"[Opt5 {label}] dx={rec['dx_m']:.2f}m ({rec['v_avg_x_mps']:.2f}m/s) | hits={hits} | meanZ={rec['mean_com_z_m']:.2f}m",
            "subtitle": f"r16 Trick Model Following Straight-Line 3D Targets (z*={z_star:.2f}m, dx={dx_step:.2f}m, 0 training)",
            "steps": len(qa),
        })

    npz_out = OUT_DIR / "option5_trick_model_straight_line_targets.npz"
    save_playable_bundle_atomic(npz_out, robot, entries)
    render_filmstrip_sheet(cpu_env.model, entries, dt, OUT_DIR / "visual_option5.png")
    cpu_env.close()
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--option", type=str, default="all", choices=["all", "1", "2", "3", "4", "5"])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    report_path = OUT_DIR / "NAIVE_BASELINES_REPORT.json"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    if args.option in ("all", "1"):
        report["option1_harder_still_targets"] = run_option1_harder_still_targets(device)
    if args.option in ("all", "2"):
        report["option2_standing_path_transitions"] = run_option2_standing_path_transitions(device)
    if args.option in ("all", "3"):
        report["option3_slowly_moving_target"] = run_option3_slowly_moving_target(device)
    if args.option in ("all", "4"):
        report["option4_existing_faster_results"] = run_option4_existing_faster_results(device)
    if args.option in ("all", "5"):
        report["option5_trick_model_straight_line_targets"] = run_option5_trick_model_straight_line(device)

    report["elapsed_wall_s"] = round(time.perf_counter() - t0, 2)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[ALL REQUESTED OPTIONS DONE] Saved report -> {report_path} in {report['elapsed_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
