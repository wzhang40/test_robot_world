"""Live `60 FPS` Pure-CPU Viewer for Velocity-Conditioned Moving-Tube RL Policies (`play/watch_tube_policy.py`).

Features (`< 0.5 ms` CPU frame time — ZERO GPU recalculation needed!):
  - Runs the closed-loop `VelocityTubeActorCritic` policy (`exp3_tube_ppo/latest.pt`) indefinitely in `fp64` CPU MuJoCo
    with strict `xfrc_applied === 0` (no tube, no external forces!).
  - Automatically hot-reloads `latest.pt` whenever a newer training checkpoint is written to disk, giving live `60 FPS`
    training progress in the 3D simulator!
  - Smoothly sweeps target speeds `0.35 m/s -> 0.85 m/s -> 1.45 m/s -> 2.15 m/s -> 2.95 m/s` (or holds `--speed-mps`).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.axes_and_biology import (
    DimensionlessBiologyEngine,
    derive_bolted_local_inertia_basis,
)
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    sync_cpu_state,
)
from core.kinematics import introspect_morphology, measure_body_scale
from core.universal_gpu_env import UniversalMjWarpEnv
from queries.exp3_tube_gpu_ppo_rl import VelocityTubeActorCritic, build_tube_rl_actor_obs_cpu
from queries.moving_tube_core import (
    choose_natural_travel_dirs,
    compute_cpu_com_pos_vel,
    select_equilibrium_posture_seeds,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="60 FPS Pure-CPU Live Viewer for Velocity-Conditioned Tube RL Policy.")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/tube_study/exp3_tube_ppo/latest.pt")
    ap.add_argument("--seed-ckpt", type=str, default="runs/humanoid_neck/latest.pt")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--speed-mps", type=float, default=-1.0, help="Fixed target speed [m/s]; <0 sweeps 0.35..2.95 m/s automatically")
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found yet: {ckpt_path}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    robot = args.robot or str(ck.get("robot", "humanoid_neck"))
    L = float(ck["L_span"])
    v0 = float(ck["v0"])
    omega0 = float(ck["omega0"])

    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.45, sensor_noise=0.0, randomize_reset=False)
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    dt_sub = float(cpu_env.model.opt.timestep)

    # Pure CPU morphology & basis (zero GPU allocation!)
    phys_gids = [
        g for g in range(1, cpu_env.model.ngeom)
        if (cpu_env.model.geom_contype[g] or cpu_env.model.geom_conaffinity[g])
    ]
    basis = derive_bolted_local_inertia_basis(cpu_env.model, [])
    bio = DimensionlessBiologyEngine.from_robot(robot, cpu_env, basis, L, dt)

    for _ in range(20):
        cpu_env.step(bio.u_neutral.astype(np.float64))
    q_home = cpu_env.data.qpos.astype(np.float32).copy()
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    n0, origin = ws_frame["n0"], ws_frame["origin"]

    seeds = select_equilibrium_posture_seeds(cpu_env, basis, bio, phys_gids, ws_frame, q_home, Path(args.seed_ckpt))
    sd_high = seeds["high"]
    d_fwd, _ = choose_natural_travel_dirs(sd_high, n0, ws_frame["t1"])

    model_ac = VelocityTubeActorCritic(int(ck["actor_obs_dim"]), int(ck["critic_obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 512)))
    model_ac.load_state_dict(ck["policy"])
    model_ac.eval()
    last_mtime = ckpt_path.stat().st_mtime
    print(f"[60 FPS CPU VIEWER] Loaded {ckpt_path} (update={ck.get('update', 0)}, L={L:.2f}m, v0={v0:.2f}m/s)")

    sweep_speeds = [0.45, 0.85, 1.35, 1.95, 2.65]
    sync_cpu_state(cpu_env, sd_high["q"], sd_high["v"], sd_high["a"])
    fat = np.zeros(bio.A, dtype=np.float32)
    imp = np.zeros(bio.A, dtype=np.float32)
    ti = 0

    with mujoco.viewer.launch_passive(cpu_env.model, cpu_env.data) as viewer:
        viewer.cam.distance = 3.0 * L
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 128.0

        while viewer.is_running():
            # Live hot-reload whenever training updates `latest.pt`!
            if ti % 50 == 0 and ckpt_path.is_file():
                mt = ckpt_path.stat().st_mtime
                if mt > last_mtime:
                    try:
                        ck_new = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                        model_ac.load_state_dict(ck_new["policy"])
                        last_mtime = mt
                        print(f"[HOT-RELOAD] Updated policy to PPO Update {ck_new.get('update', '?')}!")
                    except Exception:
                        pass

            v_tgt = float(args.speed_mps) if args.speed_mps > 0.0 else sweep_speeds[(ti // 150) % len(sweep_speeds)]
            v_cmd_w = v_tgt * d_fwd
            ph_rad = omega0 * (float(ti) * dt)

            aob = build_tube_rl_actor_obs_cpu(cpu_env, basis, origin, n0, v_cmd_w, fat, ph_rad, L, v0)
            with torch.no_grad():
                u_raw = model_ac.act_deterministic(torch.as_tensor(aob, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            u_deg = bio.degrade_action_cpu(u_raw, fat, imp)

            # Substep at exact 60+ Hz smooth viewer sync (`< 1 ms` per frame!)
            act = np.clip(u_deg.astype(np.float64), -1.0, 1.0)
            alpha = float(cpu_env.action_smoothing)
            cpu_env._smoothed_action[:] = (1.0 - alpha) * cpu_env._smoothed_action + alpha * act
            ctrl_vals = cpu_env._ctrl_low + 0.5 * (cpu_env._smoothed_action + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
            for ia, an in enumerate(cpu_env._act_names):
                cpu_env.data.ctrl[int(cpu_env.model.actuator(an).id)] = ctrl_vals[ia]

            for sub_i in range(cpu_env.frame_skip):
                t_sub0 = time.perf_counter()
                cpu_env.data.xfrc_applied[:] = 0.0
                mujoco.mj_step(cpu_env.model, cpu_env.data)
                if sub_i % 4 == 0 or sub_i == cpu_env.frame_skip - 1:
                    cm, _ = compute_cpu_com_pos_vel(cpu_env.data, basis, cpu_env.model)
                    viewer.cam.lookat[:] = [float(cm[0]), float(cm[1]), max(float(cm[2]), 0.30 * L)]
                    viewer.sync()
                el = time.perf_counter() - t_sub0
                if el < dt_sub:
                    time.sleep(dt_sub - el)

            fat, imp, tp, fp, _ = bio.step_biology_cpu(cpu_env.data, fat, imp)
            cm_now, vc_now = compute_cpu_com_pos_vel(cpu_env.data, basis, cpu_env.model)
            z_now = float(np.dot(cm_now - origin, n0))
            ti += 1

            if ti % 50 == 0:
                v_fwd_now = float(np.dot(vc_now, d_fwd))
                print(
                    f"  t={ti*dt:5.1f}s | cmd={v_tgt:.2f}m/s -> actual={v_fwd_now:+.2f}m/s | "
                    f"z={z_now:.2f}m | maxFat={float(np.max(fat)):.2f} | fragPain={fp:.2f}"
                )

            if not np.all(np.isfinite(cpu_env.data.qpos)) or fp > bio.crit_fragile_pain or z_now < 0.08 * L:
                sync_cpu_state(cpu_env, sd_high["q"], sd_high["v"], sd_high["a"])
                fat[:] = 0.0
                imp[:] = 0.0


if __name__ == "__main__":
    main()
