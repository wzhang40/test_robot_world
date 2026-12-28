"""Interactive `60 FPS` (`< 0.2 ms` CPU) Free-Floor 3D Viewer for `minimal_se3_modes.py` (`play/watch_minimal_modes.py`).

Controls:
  - `[` / `]` : Previous / Next mode across all `1 .. K` modes
  - `1 .. 9`  : Jump directly to mode `1 .. 9`
  - `R`       : Reset cleanly to mode's initial seed (`q_seed` at rest)
  - `P`       : Reset to mode's dynamic cyclic gait state (`state_pools[k][1]`)
  - `F`       : Drop onto floor (`q_home`) to test perturbation behavior
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco
import mujoco.viewer
import numpy as np
import torch

from core.axes_and_biology import derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from queries.minimal_se3_modes import (
    MultiModeActorCritic,
    build_direct_obs_cpu,
    compute_omega_body_tau0_cpu,
    log,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="60 FPS Free-Floor Live Viewer for Minimal SE(3) Modes")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to runs/<robot>/.../latest.pt")
    ap.add_argument("--mode", type=int, default=1, help="Initial mode 1..K")
    args = ap.parse_args()

    ckpt_p = Path(args.checkpoint)
    while not ckpt_p.exists():
        print(f"Waiting for {ckpt_p} to appear...", flush=True)
        time.sleep(2.0)

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    last_mtime = ckpt_p.stat().st_mtime
    robot = str(ck["robot"])
    L, v0, tau0 = float(ck["L_span"]), float(ck["v0"]), float(ck["tau0"])
    modes = ck["modes"]
    pools = ck["state_pools"]
    K = len(modes)

    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    env.reset(seed=0)
    dt = float(env.model.opt.timestep * env.frame_skip)
    basis = derive_bolted_local_inertia_basis(env.model)

    ac = MultiModeActorCritic(K, int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 384)))
    ac.load_state_dict(ck["model"])
    ac.eval()

    ui = {"k": max(0, min(K - 1, int(args.mode) - 1)), "reset_kind": "rest"}

    def _set_mode(nk: int) -> None:
        ui["k"] = nk % K
        ui["reset_kind"] = "rest"
        md = modes[ui["k"]]
        log(f"[MODE {ui['k']+1}/{K}] {md['name']} (spin={md['spin_token']}, height={md['height_token']})")

    def on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if ch in "123456789" and (int(ch) - 1) < K:
            _set_mode(int(ch) - 1)
        elif ch == "]":
            _set_mode(ui["k"] + 1)
        elif ch == "[":
            _set_mode(ui["k"] - 1)
        elif ch == "R":
            ui["reset_kind"] = "rest"
        elif ch == "P":
            ui["reset_kind"] = "pool"
        elif ch == "F":
            ui["reset_kind"] = "floor"

    prev_c = np.zeros(3, dtype=np.float64)
    Rb_prev = np.eye(3, dtype=np.float64)
    t_step_idx = 0
    last_reload = time.perf_counter()

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        viewer.cam.distance = 3.2
        viewer.cam.elevation = -18.0
        while viewer.is_running():
            t0 = time.perf_counter()
            if (t0 - last_reload) >= 2.0 and ckpt_p.exists():
                last_reload = t0
                try:
                    mt = ckpt_p.stat().st_mtime
                    if mt > last_mtime:
                        nck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                        ac.load_state_dict(nck["model"])
                        ac.eval()
                        pools[:] = nck["state_pools"]
                        last_mtime = mt
                        log(f"[LIVE HOT-RELOAD] update={nck.get('update', 0)} (chunk={nck.get('chunk_index', 0)+1})")
                except Exception:
                    pass

            k = ui["k"]
            md = modes[k]
            u_f = np.asarray(md["u_front"], dtype=np.float64)
            n0_u = np.asarray(md["n0_up"], dtype=np.float64)

            if ui["reset_kind"]:
                rk = ui["reset_kind"]
                ui["reset_kind"] = ""
                if rk == "floor":
                    q_s, v_s, a_s = ck["q_home"], np.zeros(env.model.nv, dtype=np.float32), np.zeros(env.model.nu, dtype=np.float32)
                elif rk == "pool" and len(pools[k]) > 1:
                    q_s, v_s, a_s = pools[k][1]
                else:
                    q_s, v_s, a_s = pools[k][0]
                env.data.xfrc_applied[:] = 0.0
                env.data.qpos[:] = q_s.astype(np.float64)
                env.data.qvel[:] = v_s.astype(np.float64)
                env._smoothed_action[:] = a_s.astype(np.float64)
                ctrl_v = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
                for ia, an in enumerate(env._act_names):
                    env.data.actuator(an).ctrl = ctrl_v[ia]
                mujoco.mj_forward(env.model, env.data)
                prev_c = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0).copy()
                Rb_prev = basis.body_rot_world_cpu(env.data).copy()
                t_step_idx = 0
                viewer.cam.azimuth = math.degrees(math.atan2(float(u_f[1]), float(u_f[0]))) + 95.0

            cn = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            vc = (cn - prev_c) / dt if t_step_idx > 0 else np.zeros(3)
            prev_c = cn.copy()
            Rb = basis.body_rot_world_cpu(env.data)
            wb = compute_omega_body_tau0_cpu(Rb_prev, Rb, dt, tau0) if t_step_idx > 0 else np.zeros(3, dtype=np.float32)
            Rb_prev = Rb.copy()

            ob_c, _ = build_direct_obs_cpu(env, basis, n0_u, u_f, cn, vc, wb, L, v0)
            with torch.no_grad():
                act = ac.act_single_cpu(k, torch.from_numpy(ob_c)).numpy()
            env.step(act)
            t_step_idx += 1

            viewer.cam.lookat[:] = [float(cn[0]), float(cn[1]), max(0.35, float(cn[2]))]
            viewer.sync()
            el = time.perf_counter() - t0
            if dt > el:
                time.sleep(dt - el)


if __name__ == "__main__":
    main()
