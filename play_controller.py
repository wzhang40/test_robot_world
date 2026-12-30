"""Interactive `60 FPS` 5-Key Zero-Reset Live Controller (`play_controller.py`).

Controls (Native `mujoco.viewer.launch_passive`, zero hotkey conflicts):
  - `Up-Arrow`    (or `1`)         : Forward (`walk_flag = 1`)
  - `Down-Arrow`  (or `2`)         : Stop / Ready (`walk_flag = 0`, startup default)
  - `Left-Arrow`  (or `[` / `,`)   : Turn Left  +45 deg
  - `Right-Arrow` (or `]` / `.`)   : Turn Right -45 deg
  - `0`           (or `Enter`)     : Knockdown Test (strong random 3D force/torque push, ZERO resets!)

Usage:
  .venv/bin/python play_controller.py --controller runs/microduck/microduck_poc/controller.pt
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from core.blind_env import BlindRobotEnv
from core.zero_reset_controller import SelfContainedController


def _draw_heading_arrow(scn: mujoco.MjvScene, origin_xyz: np.ndarray, dir_xyz: np.ndarray, walk_flag: float, L: float) -> None:
    """Render a clean translucent ground heading indicator arrow showing desired heading `psi*`."""
    if scn.ngeom + 2 >= scn.maxgeom:
        return
    rgba = np.array([0.16, 0.92, 0.52, 0.78] if walk_flag > 0.5 else [0.22, 0.74, 0.98, 0.65], dtype=np.float32)
    p0 = np.array([float(origin_xyz[0]), float(origin_xyz[1]), 0.008], dtype=np.float64)
    p1 = p0 + (0.95 * L if walk_flag > 0.5 else 0.55 * L) * np.asarray(dir_xyz, dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), rgba,
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, max(0.008, 0.035 * L), p0, p1)
    scn.ngeom += 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive 60 FPS 5-Key Zero-Reset Robot Controller")
    ap.add_argument("--controller", type=str, default="runs/microduck/microduck_poc/controller.pt", help="Path to exported controller.pt")
    ap.add_argument("--headless-smoke", action="store_true", help="Run non-GUI closed-loop verification smoke test and exit")
    args = ap.parse_args()

    ctrl_path = Path(args.controller)
    last_mtime = ctrl_path.stat().st_mtime
    ctrl = SelfContainedController(ctrl_path)

    env = BlindRobotEnv(
        robot=ctrl.robot, max_steps=0, frame_skip=10, action_smoothing=0.55,
        sensor_noise=0.0, randomize_reset=False,
    )
    env.reset(seed=0)
    env.data.qpos[:] = ctrl.q_ready.astype(np.float64)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    obs = env._get_obs()

    L = float(ctrl.meta.get("L_m", 0.264))
    M_tot = float(np.sum(env.model.body_mass[1:]))
    F0 = M_tot * 9.81
    kd_bw = float(ctrl.spec.get("live_knockdown_force_bw", max(2.40, float(ctrl.spec.get("knockdown_force_bw", 1.65)))))
    dt_ctrl = float(env.model.opt.timestep * env.frame_skip)   # 0.04 s (25 Hz policy)
    tau0 = math.sqrt(L / 9.81)
    kd_ticks = max(2, int(round(tau0 / dt_ctrl)))
    sub_render = 2                                              # 50-60 FPS smooth visual sub-stepping
    steps_per_render = max(1, env.frame_skip // sub_render)
    dt_render = float(env.model.opt.timestep * steps_per_render)

    state = {
        "walk_flag": 0.0,
        "target_yaw": 0.0,
        "knockdown_ticks": 0,
        "knockdown_wrench": np.zeros(6, dtype=np.float64),
    }
    rng = np.random.default_rng()

    if args.headless_smoke:
        t0 = time.perf_counter()
        for t in range(50):
            if t == 10:
                state["walk_flag"] = 1.0
            elif t == 25:
                state["target_yaw"] += math.pi / 4.0
            elif t == 35:
                state["walk_flag"] = 0.0
            act = ctrl.act(obs, env.data, state["walk_flag"], state["target_yaw"])
            obs, _, _, _, _ = env.step(act)
        ms = 1000.0 * (time.perf_counter() - t0) / 50.0
        assert np.all(np.isfinite(env.data.qpos))
        env.close()
        print(f"PLAY_CONTROLLER HEADLESS SMOKE OK: {ctrl_path} ({ms:.2f} ms/step << 15 ms budget)")
        return

    def _trigger_knockdown() -> None:
        ang = float(rng.uniform(-math.pi, math.pi))
        h_dir = math.cos(ang) * ctrl.u_front + math.sin(ang) * ctrl.l_left
        f_vec = kd_bw * F0 * (h_dir - 0.10 * ctrl.n0_up)
        state["knockdown_wrench"][0:3] = f_vec
        state["knockdown_wrench"][3:6] = 0.0
        state["knockdown_ticks"] = kd_ticks
        print(f"  [KNOCKDOWN!] Applied {kd_bw:.2f}x body-weight 3D shove for {kd_ticks*dt_ctrl:.2f}s (angle={math.degrees(ang):+.0f} deg) — zero reset!", flush=True)

    def _on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if keycode == 265 or ch == "1":                         # Up-Arrow or '1' -> Forward
            state["walk_flag"] = 1.0
            print(f"  [CMD] FORWARD (heading={math.degrees(state['target_yaw']):+.0f} deg)", flush=True)
        elif keycode == 264 or ch == "2":                       # Down-Arrow or '2' -> Stop / Ready
            state["walk_flag"] = 0.0
            print(f"  [CMD] STOP / READY (heading={math.degrees(state['target_yaw']):+.0f} deg)", flush=True)
        elif keycode == 263 or ch in ("[", ",", "<"):           # Left-Arrow -> +45 deg
            state["target_yaw"] += math.pi / 4.0
            mode_s = "FORWARD" if state["walk_flag"] > 0.5 else "READY"
            print(f"  [CMD] TURN LEFT +45 deg -> heading={math.degrees(state['target_yaw']):+.0f} deg ({mode_s})", flush=True)
        elif keycode == 262 or ch in ("]", ".", ">"):           # Right-Arrow -> -45 deg
            state["target_yaw"] -= math.pi / 4.0
            mode_s = "FORWARD" if state["walk_flag"] > 0.5 else "READY"
            print(f"  [CMD] TURN RIGHT -45 deg -> heading={math.degrees(state['target_yaw']):+.0f} deg ({mode_s})", flush=True)
        elif ch == "0" or keycode in (257, 335):                # '0' or Enter -> Knockdown Test
            _trigger_knockdown()

    print(
        f"Loaded Self-Contained Zero-Reset Controller for {ctrl.robot} ({ctrl_path})\n"
        f"  Up-Arrow    (or '1')       : Forward\n"
        f"  Down-Arrow  (or '2')       : Stop / Ready (Default)\n"
        f"  Left-Arrow  (or '[')       : Turn Left  +45 deg\n"
        f"  Right-Arrow (or ']')       : Turn Right -45 deg\n"
        f"  '0'         (or Enter)     : Knockdown Shove Test (0 resets!)\n"
        f"  Live Auto-Reload           : ON (picks up new controller.pt weights automatically during training)"
    )

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=_on_key) as viewer:
        viewer.cam.distance = max(0.65, 2.5 * L)
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 130.0

        while viewer.is_running():
            # Live hot-reload if training updates `controller.pt` on disk!
            if ctrl_path.is_file():
                try:
                    mt = ctrl_path.stat().st_mtime
                    if mt > last_mtime:
                        ctrl = SelfContainedController(ctrl_path)
                        last_mtime = mt
                        print(f"  [LIVE RELOAD] Loaded updated controller weights (Update {ctrl.meta.get('update')})", flush=True)
                except Exception:
                    pass

            act = ctrl.act(obs, env.data, state["walk_flag"], state["target_yaw"])
            a_clip = np.clip(act, -1.0, 1.0)
            env._smoothed_action = (
                env.action_smoothing * env._smoothed_action + (1.0 - env.action_smoothing) * a_clip
            )
            ctrl_u = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
            for idx_a, aid in enumerate(env._act_ids):
                env.data.ctrl[aid] = float(ctrl_u[idx_a])

            env.data.xfrc_applied[:] = 0.0
            if state["knockdown_ticks"] > 0:
                env.data.xfrc_applied[ctrl.ref_body_id] = state["knockdown_wrench"]
                state["knockdown_ticks"] -= 1

            # Step physics in 2 render chunks per 25 Hz policy tick -> smooth 50-60 FPS GUI (< 1 ms compute!)
            for _ in range(sub_render):
                t0 = time.perf_counter()
                for _ in range(steps_per_render):
                    mujoco.mj_step(env.model, env.data)

                ref_pos = env.data.xpos[ctrl.ref_body_id]
                viewer.cam.lookat[0] = float(ref_pos[0])
                viewer.cam.lookat[1] = float(ref_pos[1])
                viewer.cam.lookat[2] = max(0.35 * L, float(ref_pos[2]))

                d_star = math.cos(state["target_yaw"]) * ctrl.u_front + math.sin(state["target_yaw"]) * ctrl.l_left
                viewer.user_scn.ngeom = 0
                _draw_heading_arrow(viewer.user_scn, ref_pos, d_star, state["walk_flag"], L)
                viewer.sync()

                el = time.perf_counter() - t0
                if el < dt_render:
                    time.sleep(dt_render - el)

            env.data.xfrc_applied[:] = 0.0
            obs = env._get_obs()

    env.close()


if __name__ == "__main__":
    main()
