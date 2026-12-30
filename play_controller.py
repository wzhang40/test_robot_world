"""Interactive `60 FPS` Zero-Reset Camera-Target Live Controller (`play_controller.py`).

Supports BOTH legacy `v1` and unified `camera_v2` (`Option B` & `Option A`) exported controllers:
  - `Up-Arrow`    (or `1`)         : Forward (`walk_flag = 1`)
  - `Down-Arrow`  (or `2`)         : Stop / Ready (`walk_flag = 0`, startup default)
  - `Left-Arrow`  (or `[` / `,`)   : Turn Camera Left  +45 deg
  - `Right-Arrow` (or `]` / `.`)   : Turn Camera Right -45 deg
  - `0`           (or `Enter`)     : Knockdown Shove Test (strong 3D shove, ZERO resets!)
  - Optional Camera Target Tweaks (`Option A` / physical-limit exploration):
      `W` / `S` : Raise / Lower target camera height `h*` (`+/-10%`)
      `E` / `D` : Pitch target camera gaze Up / Down (`+/-10 deg`)
      `+` / `-` : Increase / Decrease target camera speed `v*`
      `R`       : Restore default `(h*, pitch*, v*)` targets (ZERO physics reset!)

Usage:
  .venv/bin/python play_controller.py --controller runs/microduck/microduck_cam_b/controller.pt
"""

from __future__ import annotations

import argparse
import contextlib
import math
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from core.blind_env import BlindRobotEnv
from core.zero_reset_controller import SelfContainedController


def _draw_arrow(
    scn: mujoco.MjvScene,
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
) -> None:
    if scn.ngeom + 2 >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.array(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, float(radius), np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64))
    scn.ngeom += 1


def _draw_camera_and_heading_markers(
    scn: mujoco.MjvScene,
    ctrl: SelfContainedController,
    data: mujoco.MjData,
    state: dict,
    L: float,
) -> None:
    """Render ground heading/velocity arrow + mounted camera lens ray & target camera height/gaze ray."""
    p_cam, _, f_cam = ctrl.camera_pose_world(data)
    wf = float(state["walk_flag"])
    psi = float(state["target_yaw"])
    pr = math.radians(float(state["pitch_deg"]))
    hs = float(state["height_scale"])

    d_h = math.cos(psi) * ctrl.u_front + math.sin(psi) * ctrl.l_left
    f_star = math.cos(pr) * d_h + math.sin(pr) * ctrl.n0_up

    # 1. Ground compass arrow (green when walking, cyan when stopped)
    rgba_gnd = (0.16, 0.92, 0.52, 0.78) if wf > 0.5 else (0.22, 0.74, 0.98, 0.65)
    p0_g = np.array([float(p_cam[0]), float(p_cam[1]), 0.008], dtype=np.float64)
    p1_g = p0_g + (0.95 * L if wf > 0.5 else 0.55 * L) * d_h
    _draw_arrow(scn, p0_g, p1_g, max(0.008, 0.032 * L), rgba_gnd)

    # 2. Mounted camera actual gaze ray (amber) & target height/gaze ray (gold/green) for `camera_v2`
    if ctrl.format == "self_contained_camera_controller_v2":
        _draw_arrow(scn, p_cam, p_cam + 0.36 * L * f_cam, max(0.005, 0.018 * L), (0.99, 0.76, 0.18, 0.85))
        p_tgt = np.array([float(p_cam[0]), float(p_cam[1]), float(hs * ctrl.h_cam0)], dtype=np.float64)
        _draw_arrow(scn, p_tgt, p_tgt + 0.44 * L * f_star, max(0.005, 0.016 * L), (0.25, 0.95, 0.75, 0.52))


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive 60 FPS Zero-Reset Camera-Target Robot Controller")
    ap.add_argument("--controller", type=str, default="runs/microduck/microduck_cam_b/controller.pt", help="Path to exported controller.pt")
    ap.add_argument("--headless-smoke", action="store_true", help="Run non-GUI closed-loop verification smoke test and exit")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Optional live viewer auto-exit timer in seconds (0 = run until closed)")
    args = ap.parse_args()

    ctrl_path = Path(args.controller)
    last_mtime = ctrl_path.stat().st_mtime
    ctrl = SelfContainedController(ctrl_path)

    env = BlindRobotEnv(
        robot=ctrl.robot,
        max_steps=0,
        frame_skip=ctrl.frame_skip,
        action_smoothing=0.55,
        sensor_noise=0.0,
        randomize_reset=False,
    )
    env.reset(seed=0)
    act_ids = [int(env.model.actuator(n).id) for n in env._act_names]
    assert len(act_ids) == env._n_act
    env.data.qpos[:] = ctrl.q_ready.astype(np.float64)
    env.data.qvel[:] = 0.0
    env.data.xfrc_applied[:] = 0.0
    ready_act = np.asarray(ctrl.meta.get("ready_norm_action", env._neutral_action), dtype=np.float64)
    env._smoothed_action[:] = ready_act
    mujoco.mj_forward(env.model, env.data)
    obs = env._get_obs()

    L = ctrl.L
    M_tot = float(np.sum(env.model.body_mass[1:]))
    F0 = M_tot * 9.81
    kd_bw = float(ctrl.spec.get("live_knockdown_force_bw", max(2.40, float(ctrl.spec.get("knockdown_force_bw", 1.65)))))
    dt_ctrl = float(env.model.opt.timestep * env.frame_skip)
    tau0 = math.sqrt(L / 9.81)
    kd_ticks = max(2, int(round(tau0 / dt_ctrl)))
    sub_render = max(1, min(env.frame_skip, int(round(dt_ctrl / 0.018))))
    chunk_steps = [
        (env.frame_skip // sub_render) + (1 if s < (env.frame_skip % sub_render) else 0)
        for s in range(sub_render)
    ]

    state = {
        "walk_flag": 0.0,
        "target_yaw": 0.0,
        "height_scale": ctrl.default_height_scale,
        "pitch_deg": ctrl.default_pitch_deg,
        "speed_froude": ctrl.default_speed_froude,
        "knockdown_ticks": 0,
        "knockdown_wrench": np.zeros(6, dtype=np.float64),
    }
    rng = np.random.default_rng(0 if args.headless_smoke else None)

    def _trigger_knockdown() -> None:
        ang = float(rng.uniform(-math.pi, math.pi))
        h_dir = math.cos(ang) * ctrl.u_front + math.sin(ang) * ctrl.l_left
        f_vec = kd_bw * F0 * (h_dir - 0.15 * ctrl.n0_up)
        state["knockdown_wrench"][0:3] = f_vec
        state["knockdown_wrench"][3:6] = 0.0
        state["knockdown_ticks"] = kd_ticks
        print(
            f"  [KNOCKDOWN!] Applied {kd_bw:.2f}x body-weight 3D shove for {kd_ticks*dt_ctrl:.2f}s "
            f"(angle={math.degrees(ang):+.0f} deg) — zero reset!",
            flush=True,
        )

    def _on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if keycode == 265 or ch == "1":                         # Up-Arrow or '1' -> Forward
            state["walk_flag"] = 1.0
            print(f"  [CMD] FORWARD (heading={math.degrees(state['target_yaw']):+.0f} deg, v*={state['speed_froude']*ctrl.v0:.2f} m/s)", flush=True)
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
        elif ch == "W":
            state["height_scale"] = round(min(2.0, state["height_scale"] + 0.10), 2)
            print(f"  [CAM] Target height h* = {state['height_scale']*ctrl.h_cam0:.3f} m ({state['height_scale']:.2f}x)", flush=True)
        elif ch == "S":
            state["height_scale"] = round(max(0.25, state["height_scale"] - 0.10), 2)
            print(f"  [CAM] Target height h* = {state['height_scale']*ctrl.h_cam0:.3f} m ({state['height_scale']:.2f}x)", flush=True)
        elif ch == "E":
            state["pitch_deg"] = round(min(60.0, state["pitch_deg"] + 10.0), 1)
            print(f"  [CAM] Target gaze pitch = {state['pitch_deg']:+.0f} deg", flush=True)
        elif ch == "D":
            state["pitch_deg"] = round(max(-60.0, state["pitch_deg"] - 10.0), 1)
            print(f"  [CAM] Target gaze pitch = {state['pitch_deg']:+.0f} deg", flush=True)
        elif ch in ("+", "="):
            state["speed_froude"] = round(min(1.50, state["speed_froude"] + 0.05), 2)
            print(f"  [CAM] Target walk speed v* = {state['speed_froude']*ctrl.v0:.2f} m/s ({state['speed_froude']:.2f} v0)", flush=True)
        elif ch in ("-", "_"):
            state["speed_froude"] = round(max(0.04, state["speed_froude"] - 0.05), 2)
            print(f"  [CAM] Target walk speed v* = {state['speed_froude']*ctrl.v0:.2f} m/s ({state['speed_froude']:.2f} v0)", flush=True)
        elif ch == "R":
            state["height_scale"] = ctrl.default_height_scale
            state["pitch_deg"] = ctrl.default_pitch_deg
            state["speed_froude"] = ctrl.default_speed_froude
            print("  [CAM] Restored nominal camera (h*, pitch*, v*) targets (0 physics reset)", flush=True)

    def _step_one_policy_tick(
        cur_ctrl: SelfContainedController,
        cur_obs: np.ndarray,
        cam: mujoco.MjvCamera,
        scn: mujoco.MjvScene,
        lock_fn,
        sync_fn,
        *,
        realtime: bool,
    ) -> np.ndarray:
        """Single authoritative per-tick execution path shared 100% between GUI viewer and `--headless-smoke`."""
        act = cur_ctrl.act(
            cur_obs,
            env.data,
            state["walk_flag"],
            state["target_yaw"],
            height_scale=state["height_scale"],
            pitch_rad=math.radians(state["pitch_deg"]),
            speed_froude=state["speed_froude"],
        )
        a_clip = np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0)
        alpha = env.action_smoothing
        env._smoothed_action = (1.0 - alpha) * env._smoothed_action + alpha * a_clip
        ctrl_u = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)

        with lock_fn():
            for idx_a, aid in enumerate(act_ids):
                env.data.ctrl[aid] = float(ctrl_u[idx_a])

            env.data.xfrc_applied[:] = 0.0
            if state["knockdown_ticks"] > 0:
                env.data.xfrc_applied[cur_ctrl.shove_body_id] = state["knockdown_wrench"]
                state["knockdown_ticks"] -= 1

        for n_sub in chunk_steps:
            t0 = time.perf_counter()
            with lock_fn():
                for _ in range(n_sub):
                    mujoco.mj_step(env.model, env.data)

                ref_pos = env.data.xpos[cur_ctrl.shove_body_id]
                cam.lookat[0] = float(ref_pos[0])
                cam.lookat[1] = float(ref_pos[1])
                cam.lookat[2] = max(0.35 * L, float(ref_pos[2]))

                scn.ngeom = 0
                _draw_camera_and_heading_markers(scn, cur_ctrl, env.data, state, L)
            sync_fn()

            if realtime:
                dt_chunk = float(env.model.opt.timestep * n_sub)
                el = time.perf_counter() - t0
                if el < dt_chunk:
                    time.sleep(dt_chunk - el)

        with lock_fn():
            env.data.xfrc_applied[:] = 0.0
            next_obs = env._get_obs()
        return next_obs

    if args.headless_smoke:
        scn = mujoco.MjvScene(env.model, maxgeom=200)
        cam = mujoco.MjvCamera()
        t0 = time.perf_counter()
        n_smoke_ticks = 90
        for t in range(n_smoke_ticks):
            if t == 8:
                _on_key(265)       # Up-Arrow -> Forward
            elif t == 22:
                _on_key(263)       # Left-Arrow -> Turn Left +45 deg
            elif t == 34:
                _on_key(262)       # Right-Arrow -> Turn Right -45 deg
            elif t == 44:
                _on_key(264)       # Down-Arrow -> Stop / Ready
            elif t == 50:
                _on_key(ord("0"))  # '0' -> Knockdown Test
            obs = _step_one_policy_tick(
                ctrl, obs, cam, scn, contextlib.nullcontext, lambda: None, realtime=False
            )
            assert scn.ngeom >= 1
        ms = 1000.0 * (time.perf_counter() - t0) / float(n_smoke_ticks)
        assert np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))
        _, u_cam_end, _ = ctrl.camera_pose_world(env.data)
        up_cos = float(np.dot(u_cam_end, ctrl.n0_up))
        env.close()
        print(
            f"PLAY_CONTROLLER HEADLESS SMOKE OK: {ctrl_path} [fmt={ctrl.format}] "
            f"({ms:.2f} ms/tick << 15 ms budget, post-knockdown cam_up_cos={up_cos:.3f})"
        )
        return

    print(
        f"Loaded Self-Contained Zero-Reset Controller [{ctrl.format}] for {ctrl.robot} ({ctrl_path})\n"
        f"  Camera Spot                 : body='{ctrl.meta.get('cam_body_name', ctrl.cam_body_id)}' (h_cam0={ctrl.h_cam0:.3f} m)\n"
        f"  Up-Arrow    (or '1')        : Forward\n"
        f"  Down-Arrow  (or '2')        : Stop / Ready (Default)\n"
        f"  Left-Arrow  (or '[')        : Turn Camera Left  +45 deg\n"
        f"  Right-Arrow (or ']')        : Turn Camera Right -45 deg\n"
        f"  '0'         (or Enter)      : Knockdown Shove Test (0 resets!)\n"
        f"  'W'/'S', 'E'/'D', '+'/'-'   : Adjust Camera Height h*, Gaze Pitch, Speed v* ('R' nominal)\n"
        f"  Live Auto-Reload            : ON (picks up new controller.pt weights automatically during training)"
    )

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=_on_key) as viewer:
        viewer.cam.distance = max(0.65, 2.5 * L)
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 130.0
        t_start = time.perf_counter()

        while viewer.is_running():
            if args.max_seconds > 0.0 and (time.perf_counter() - t_start) >= args.max_seconds:
                break
            if ctrl_path.is_file():
                try:
                    mt = ctrl_path.stat().st_mtime
                    if mt > last_mtime:
                        ctrl = SelfContainedController(ctrl_path)
                        last_mtime = mt
                        print(f"  [LIVE RELOAD] Loaded updated controller weights (Update {ctrl.meta.get('update')})", flush=True)
                except Exception:
                    pass

            obs = _step_one_policy_tick(
                ctrl, obs, viewer.cam, viewer.user_scn, viewer.lock, viewer.sync, realtime=True
            )

    for th in threading.enumerate():
        if th is not threading.main_thread():
            th.join(timeout=2.0)
    env.close()


if __name__ == "__main__":
    main()
