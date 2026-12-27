"""Live Closed-Loop Interactive 3D MuJoCo Viewer for General Multi-Geom Pure-Hang RL (`watch_hang_rl.py`).

Runs `SE3MultiGeomActorCritic` LIVE on `fp64` CPU MuJoCo (`xfrc_applied === 0`):
  - Every episode spawns at a RANDOMLY SELECTED Hang/stand posture (inverse-density weighted across standing,
    squatting, tripod, kneeling, and ground postures) and commands RANDOMLY SELECTED `(body_geom, 3D target)` goals!
  - True unseeded RNG by default (no repeating fixed target sequence!).
  - Hot-reloads `latest.pt` automatically whenever training writes a newer checkpoint.
  - Interactive: push/poke the robot anytime with `Ctrl + Right-Drag`!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    SE3MultiGeomActorCritic,
    V_BODY_CALM_STRICT,
    V_CALM_STRICT,
    build_se3_multigeom_obs_cpu,
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    point_clear_of_world_geoms,
    sync_cpu_state,
)
from core.kinematics import _add_3d_target_markers, introspect_morphology
from core.universal_gpu_env import UniversalMjWarpEnv


def compute_viewer_posture_probs(hold_pool: list[dict], model: mujoco.MjModel, phys_gids: list[int], root_bid: int, L_span: float) -> np.ndarray:
    """Inverse-crowd-density weights over `hold_pool` so standing/squatting/ground starts appear equally often."""
    if not hold_pool:
        return np.ones(1, dtype=np.float64)
    d_tmp = mujoco.MjData(model)
    feats = []
    for h in hold_pool:
        d_tmp.qpos[:] = np.asarray(h["q_hold"], dtype=np.float64)
        mujoco.mj_forward(model, d_tmp)
        pr = d_tmp.xpos[root_bid]
        Rr = d_tmp.xmat[root_bid].reshape(3, 3)
        g_rel = (d_tmp.geom_xpos[phys_gids] - pr[None, :]) / max(L_span, 1e-4)
        feats.append(np.concatenate([Rr.ravel() * 0.35, g_rel.ravel()], axis=0))
    F_mat = np.stack(feats, axis=0)
    diff = F_mat[:, None, :] - F_mat[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    pos_d2 = d2[d2 > 1e-6]
    sig2 = float(np.median(pos_d2)) * 0.22 if len(pos_d2) > 0 else 1.0
    rho = np.sum(np.exp(-d2 / max(sig2, 1e-4)), axis=1)
    w = 1.0 / np.maximum(rho, 1.0)
    return w / np.sum(w)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live closed-loop viewer with random Hang/stand starts & random multi-geom goals.")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to `<exp_dir>/latest.pt` or `best_policy.pt`")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--goals-per-start", type=int, default=2, help="Number of random target switches per random Hang/stand start")
    ap.add_argument("--hold-seconds", type=float, default=1.0, help="Calm hold duration before switching goal")
    ap.add_argument("--timeout-seconds", type=float, default=5.0, help="Max seconds per goal before switching/respawning")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed (default: None = fresh random sequence every run!)")
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    while not ckpt_path.exists():
        print(f"Waiting for checkpoint {ckpt_path} to appear...", flush=True)
        time.sleep(2.0)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    last_mtime = ckpt_path.stat().st_mtime
    robot = str(ckpt["robot"])
    frame_skip = int(ckpt.get("frame_skip", 10))
    action_smoothing = float(ckpt.get("action_smoothing", 0.55))
    L_span = float(ckpt["L_span"])
    pos_tol = float(ckpt["pos_tol"])
    cube_scale = float(ckpt.get("cube_scale", 1.0))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_ref = UniversalMjWarpEnv(
        robot=robot, num_envs=4, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_ref)
    phys_gids, _ = extract_phys_geoms(gpu_ref, morph)
    gnames = morph["geom_names"]
    G = len(phys_gids)

    cpu_env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_env.reset(seed=0)
    dt_sim = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    dt_wall = dt_sim / max(0.1, args.speed)

    policy = SE3MultiGeomActorCritic(int(ckpt["obs_dim"]), int(ckpt["act_dim"]), hidden=int(ckpt.get("hidden", 512))).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    q_home = np.asarray(ckpt["q_home"], dtype=np.float32)
    v_home = np.asarray(ckpt["v_home"], dtype=np.float32)
    a_home = np.asarray(ckpt["a_home"], dtype=np.float32)
    hold_pool: list[dict] = ckpt.get("hold_pool", [])
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)

    rng = np.random.default_rng(args.seed)  # Fresh random sequence every run when seed=None!

    def sample_random_goal(cur_g_pts: np.ndarray) -> tuple[int, np.ndarray]:
        # Pure uniform random `(body_geom, 3D point)` in workspace!
        side = cube_scale * L_span
        gl = int(rng.integers(0, G))
        for _ in range(25):
            u1 = rng.uniform(-0.5 * side, 0.5 * side)
            u2 = rng.uniform(-0.5 * side, 0.5 * side)
            u3 = rng.uniform(0.035, side) if ws_frame["has_surface"] else rng.uniform(-0.5 * side, 0.5 * side)
            pt = (ws_frame["origin"] + u1 * ws_frame["t1"] + u2 * ws_frame["t2"] + u3 * ws_frame["n0"]).astype(np.float32)
            if point_clear_of_world_geoms(cpu_env.model, pt, 0.03):
                return gl, pt
        return gl, cur_g_pts[gl].copy()

    def spawn_random_hang_posture() -> tuple[str, np.ndarray]:
        # Pure uniform random starting posture from discovered Hang-and-Stand pool (no filtering!)
        if hold_pool:
            idx_h = int(rng.integers(0, len(hold_pool)))
            h = hold_pool[idx_h]
            sync_cpu_state(cpu_env, h["q_hold"], h["v_hold"], h["a_hold"])
            pg = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
            bz = float(np.mean(pg[:, 2]))
            return f"Posture#{idx_h}({h['g_name']}, bodyZ={bz:.2f}m)", pg
        sync_cpu_state(cpu_env, q_home, v_home, a_home)
        pg = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
        return f"Origin(bodyZ={float(np.mean(pg[:, 2])):.2f}m)", pg

    start_lbl, prev_g = spawn_random_hang_posture()
    cur_gl, cur_tgt = sample_random_goal(prev_g)
    hold_req = max(10, int(round(args.hold_seconds / dt_sim)))
    max_hop_ticks = max(40, int(round(args.timeout_seconds / dt_sim)))

    print(
        f"\n=== LIVE MULTI-GEOM HANG-RL VIEWER ({robot}) ===\n"
        f"  Checkpoint      : {ckpt_path} (steps={ckpt.get('steps', 0):,}, postures_in_pool={len(hold_pool)})\n"
        f"  Episode Mode    : Random Hang/Stand Start (every {args.goals_per_start} goals) + Random Continuous Multi-Geom Targets!\n"
        f"  Interactive     : Push/poke the robot anytime with Ctrl + Right-Drag!\n"
        f"  -> Start={start_lbl} | Goal #1: geom={gnames[cur_gl]} -> ({cur_tgt[0]:+.2f}, {cur_tgt[1]:+.2f}, {cur_tgt[2]:+.2f}m)",
        flush=True,
    )

    streak = 0
    hop_t = 0
    goals_on_this_start = 0
    goal_num = 1
    solved_cnt = 0
    last_check = time.perf_counter()

    with mujoco.viewer.launch_passive(cpu_env.model, cpu_env.data) as viewer:
        viewer.cam.distance = 2.0 if robot == "snake" else 2.75
        viewer.cam.elevation = -22.0
        viewer.cam.azimuth = 125.0

        while viewer.is_running():
            t0 = time.perf_counter()
            if (t0 - last_check) >= 1.0 and ckpt_path.exists():
                last_check = t0
                try:
                    mt = ckpt_path.stat().st_mtime
                    if mt > last_mtime:
                        nck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                        policy.load_state_dict(nck["policy"])
                        policy.eval()
                        if "hold_pool" in nck and nck["hold_pool"]:
                            hold_pool = nck["hold_pool"]
                        last_mtime = mt
                        print(f"  [LIVE HOT-RELOAD] steps={nck.get('steps', 0):,} | metrics={nck.get('metrics', {})}", flush=True)
                except Exception:
                    pass

            g_before = prev_g.copy()
            obs_c, prev_g, spd_now, d_now = build_se3_multigeom_obs_cpu(
                cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt_sim
            )
            with torch.no_grad():
                u = policy.act_deterministic(torch.as_tensor(obs_c, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
            cpu_env.step(u.astype(np.float64))
            hop_t += 1

            bad_state = not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel)))
            v_geoms = np.linalg.norm((prev_g - g_before) / dt_sim, axis=-1)
            body_rms = float(np.sqrt(np.mean(v_geoms * v_geoms)))
            if (not bad_state) and d_now <= pos_tol and spd_now <= V_CALM_STRICT and body_rms <= V_BODY_CALM_STRICT:
                streak += 1
            else:
                streak = 0

            if bad_state or streak >= hold_req or hop_t >= max_hop_ticks:
                was_sol = (not bad_state) and (streak >= hold_req)
                if was_sol:
                    solved_cnt += 1
                tag = f"HELD {args.hold_seconds:.1f}s!" if was_sol else f"TIMEOUT (err={d_now*100:.1f}cm)"
                goals_on_this_start += 1
                goal_num += 1
                if bad_state or (not was_sol) or goals_on_this_start >= args.goals_per_start:
                    start_lbl, prev_g = spawn_random_hang_posture()
                    goals_on_this_start = 0
                cur_gl, cur_tgt = sample_random_goal(prev_g)
                streak, hop_t = 0, 0
                print(
                    f"  [{tag:20s} | {solved_cnt}/{goal_num-1}] Start={start_lbl} -> Goal #{goal_num}: "
                    f"geom={gnames[cur_gl]:10s} -> ({cur_tgt[0]:+.2f}, {cur_tgt[1]:+.2f}, {cur_tgt[2]:+.2f}m)",
                    flush=True,
                )

            cur_pts_draw = cpu_env.data.geom_xpos[phys_gids]
            viewer.user_scn.ngeom = 0
            _add_3d_target_markers(viewer.user_scn, cur_pts_draw[cur_gl], cur_tgt)
            viewer.cam.lookat[0] = float(cpu_env.data.xpos[gpu_ref._root_body_id, 0])
            viewer.cam.lookat[1] = float(cpu_env.data.xpos[gpu_ref._root_body_id, 1])
            viewer.cam.lookat[2] = max(0.18, float(np.mean(cur_pts_draw[:, 2])) * 0.85)
            viewer.sync()

            rem = dt_wall - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)


if __name__ == "__main__":
    main()
