"""Interactive `60 FPS` (`< 0.3 ms/frame` CPU) Live 3D Viewer for the `R = 3.0 L` Physical Hard Tube (`play/watch_hard_tube_3L.py`).

Features:
  - Renders the live `R = 3.0 L` (`7.18 m` diameter!) translucent green Hard Tube boundary ring + moving center marker
    (turns bright red whenever any body geom physically contacts the inner wall `F_wall > 0`).
  - Automatically hot-reloads `<checkpoint>` whenever background `GPU-PPO` writes a newer `latest.pt`!
  - Interactive keyboard controls:
      * Keys `1 .. 7` : Switch live among the 7 power-of-2 speeds `{1/32, 1/16, 1/8, 1/4, 1/2, 1.0, 2.0} v_0`
      * Key  `T`      : Toggle physical Hard Tube wall ON (default) <-> Free Open Floor (`F_wall === 0`)
      * Key  `R`      : Respawn alternating Ready upright stance <-> Supine floor stance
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
import torch.nn as nn

from core.axes_and_biology import derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    sync_cpu_state,
)
from queries.hard_tube_3L_core import (
    DYADIC_FROUDE_7,
    build_hard_tube_obs_cpu,
    compute_link_courant_wall_gains,
    compute_tube_radius_3L,
    compute_twozone_central_radius,
    compute_twozone_tube_geometry,
    introspect_effective_ground_friction,
    step_cpu_with_hard_tube_3L,
)


class HardTube3LActorCritic(nn.Module):
    """Fast `< 0.25 ms` CPU / batched-GPU closed-loop Actor-Critic with online observation normalization."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.35, dtype=torch.float32))
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

    @torch.no_grad()
    def update_obs_stats(self, x: torch.Tensor) -> None:
        bm = x.mean(dim=0)
        bv = x.var(dim=0, unbiased=False)
        bc = float(x.shape[0])
        delta = bm - self.obs_mean
        tot = self.obs_count + bc
        self.obs_mean.add_(delta * (bc / tot))
        self.obs_var.copy_((self.obs_var * self.obs_count + bv * bc + delta.pow(2) * (self.obs_count * bc / tot)) / tot)
        self.obs_count.copy_(tot)

    def norm_obs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5), -8.0, 8.0)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(self.norm_obs(obs)))

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = self.norm_obs(obs)
        mean_raw = self.actor(xn)
        std = torch.exp(torch.clamp(self.log_std, -2.4, -0.55)).expand_as(mean_raw)
        dist = torch.distributions.Normal(mean_raw, std)
        if action_raw is None:
            action_raw = dist.rsample()
        log_prob = dist.log_prob(action_raw).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.critic(xn).squeeze(-1)
        return torch.tanh(action_raw), action_raw, log_prob, entropy, val

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm_obs(obs)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="60 FPS Interactive Live Viewer for Hard Tube & Two-Zone Speed-Ratchet Policy")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/hard_tube_3L/ppo_twozone_ratchet/latest.pt")
    ap.add_argument("--speed-rung", type=int, default=4, help="Initial rung 1..7 in {1/32..2} v0 (default 4 = 1/4 v0 = 0.86 m/s)")
    ap.add_argument("--auto-ratchet", action="store_true", help="Enable live smooth speed ratchet when robot stays inside Central Zone")
    ap.add_argument("--playback-speed", type=float, default=1.0)
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    while not ckpt_path.exists():
        print(f"Waiting for {ckpt_path} to appear...", flush=True)
        time.sleep(2.0)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    last_mtime = ckpt_path.stat().st_mtime
    robot = str(ck["robot"])
    frame_skip = int(ck.get("frame_skip", 10))
    action_smoothing = float(ck.get("action_smoothing", 0.55))
    L = float(ck["L_span"])
    v0 = float(ck["v0"])
    r_tube_fixed_m = float(ck["r_tube_m"])
    tube_schema = str(ck.get("tube_schema", "fixed_3L"))

    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=frame_skip, action_smoothing=action_smoothing, randomize_reset=False)
    env.reset(seed=0)
    dt = float(env.model.opt.timestep * env.frame_skip)
    dt_sub = float(env.model.opt.timestep)

    phys_gids = [int(g) for g in ck["phys_gids"]]
    geom_bids = [int(env.model.geom_bodyid[g]) for g in phys_gids]
    robot_bids = [b for b in range(1, env.model.nbody) if b not in getattr(env, "_ext_body_ids", [])]
    rbounds = np.array([float(env.model.geom_rbound[g]) for g in phys_gids], dtype=np.float32)
    kp_arr, kd_arr, _, F0 = compute_link_courant_wall_gains(env.model, phys_gids, robot_bids, dt_sub)
    basis = derive_bolted_local_inertia_basis(env.model)
    n0 = np.asarray(ck["n0"], dtype=np.float64)

    seeds = ck["seeds"]  # {"READY": {...}, "SUPINE": {...}}
    mu_ground = float(ck.get("mu_ground", introspect_effective_ground_friction(env.model, phys_gids)))
    r_center_m = float(
        ck.get("r_center_m", compute_twozone_central_radius(env.model, np.asarray(seeds["SUPINE"]["q"]), phys_gids, n0, L))
    )

    ac = HardTube3LActorCritic(int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 512)))
    ac.load_state_dict(ck["model"])
    ac.eval()

    init_rung = max(0, min(6, int(args.speed_rung) - 1))
    state_ui = {
        "v_mps": float(DYADIC_FROUDE_7[init_rung][1] * v0),
        "auto_ratchet": bool(args.auto_ratchet or (tube_schema == "twozone_v_scaled")),
        "tube_on": True,
        "use_ready": True,
        "need_reset": True,
    }

    def current_tube_geom(v_mps: float) -> tuple[float, float]:
        if tube_schema == "twozone_v_scaled":
            ws, rt = compute_twozone_tube_geometry(v_mps, r_center_m, L, v0, mu_ground)
            return float(ws), float(rt)
        return float(r_tube_fixed_m), float(r_tube_fixed_m)

    def on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if ch in "1234567":
            r_idx = int(ch) - 1
            fr_l, fr_v = DYADIC_FROUDE_7[r_idx]
            state_ui["v_mps"] = float(fr_v * v0)
            ws, rt = current_tube_geom(state_ui["v_mps"])
            log(f"[KEY {ch}] Speed -> {fr_l} ({state_ui['v_mps']:.2f} m/s) | R_tube={rt:.2f}m (w_sig={ws:.2f}m)")
        elif ch in ("=", "+"):
            state_ui["v_mps"] = min(2.5 * v0, state_ui["v_mps"] * 1.05 + 0.02)
            ws, rt = current_tube_geom(state_ui["v_mps"])
            log(f"[KEY +] Speed Ratchet UP -> {state_ui['v_mps']:.2f} m/s ({state_ui['v_mps']/v0:.2f} v0) | R_tube={rt:.2f}m")
        elif ch in ("-", "_"):
            state_ui["v_mps"] = max(0.03 * v0, state_ui["v_mps"] * 0.95)
            ws, rt = current_tube_geom(state_ui["v_mps"])
            log(f"[KEY -] Speed Ease DOWN -> {state_ui['v_mps']:.2f} m/s ({state_ui['v_mps']/v0:.2f} v0) | R_tube={rt:.2f}m")
        elif ch == "A":
            state_ui["auto_ratchet"] = not state_ui["auto_ratchet"]
            log(f"[KEY A] Live Auto Speed Ratchet -> {'ON' if state_ui['auto_ratchet'] else 'OFF'}")
        elif ch == "T":
            state_ui["tube_on"] = not state_ui["tube_on"]
            log(f"[KEY T] Physical Hard Tube Wall -> {'ON' if state_ui['tube_on'] else 'OFF (Free Open Floor)'}")
        elif ch == "R":
            state_ui["use_ready"] = not state_ui["use_ready"]
            state_ui["need_reset"] = True

    xt_box = [np.zeros(3, dtype=np.float64)]
    pg_box: list[np.ndarray | None] = [None]
    u_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    prev_com = np.zeros(3, dtype=np.float64)
    m_feat = 1.0
    fw_now = 0.0
    center_hold_ticks = 0
    wall_hit_ticks = 0
    last_reload = time.perf_counter()

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        _, rt0 = current_tube_geom(state_ui["v_mps"])
        viewer.cam.distance = max(5.8, 1.70 * rt0)
        viewer.cam.elevation = -25.0
        while viewer.is_running():
            t0 = time.perf_counter()
            if (t0 - last_reload) >= 2.0 and ckpt_path.exists():
                last_reload = t0
                try:
                    mt = ckpt_path.stat().st_mtime
                    if mt > last_mtime:
                        nck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                        ac.load_state_dict(nck["model"])
                        ac.eval()
                        last_mtime = mt
                        log(f"[LIVE HOT-RELOAD] update={nck.get('update', 0)} ({nck.get('total_steps', 0):,} steps)")
                except Exception:
                    pass

            w_sig_cur, r_tube_cur = current_tube_geom(state_ui["v_mps"])

            if state_ui["need_reset"]:
                sd_key = "READY" if state_ui["use_ready"] else "SUPINE"
                sd = seeds[sd_key]
                sync_cpu_state(env, sd["q"], sd["v"], sd["a"])
                u_dir = np.asarray(sd["u_dir"], dtype=np.float64)
                c0 = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
                c0_h = c0 - float(np.dot(c0, n0)) * n0
                g0 = env.data.geom_xpos[phys_gids]
                rear_ext = float(np.max(((c0_h[None, :] - g0) @ u_dir) + rbounds))
                lead0 = max(0.0, r_tube_cur - rear_ext - w_sig_cur) if tube_schema == "twozone_v_scaled" else 0.0
                xt_box[0] = (c0_h + lead0 * u_dir).copy()
                pg_box[0] = g0.copy()
                prev_com = c0.copy()
                m_feat = 1.0
                fw_now = 0.0
                center_hold_ticks = 0
                wall_hit_ticks = 0
                viewer.cam.azimuth = math.degrees(math.atan2(float(u_dir[1]), float(u_dir[0]))) + 100.0
                state_ui["need_reset"] = False
                log(
                    f"[RESPAWN] Seed={sd_key} | schema={tube_schema} | v*={state_ui['v_mps']:.2f}m/s | "
                    f"R_center={r_center_m:.2f}m | R_tube={r_tube_cur:.2f}m | Keys: 1..7 speed, +/- ratchet, A auto-ratchet, T wall, R respawn"
                )

            vt_vec = state_ui["v_mps"] * u_dir
            com_now = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            vcom_now = (com_now - prev_com) / dt
            prev_com = com_now.copy()

            xt_obs = xt_box[0] if state_ui["tube_on"] else (com_now - float(np.dot(com_now, n0)) * n0)
            mc_obs = m_feat if state_ui["tube_on"] else (1.0 if tube_schema == "twozone_v_scaled" else 0.85)
            obs_vec = build_hard_tube_obs_cpu(env, basis, n0, com_now, vcom_now, xt_obs, vt_vec, mc_obs, r_tube_cur, L, v0)
            with torch.no_grad():
                act = ac.act_deterministic(torch.as_tensor(obs_vec, dtype=torch.float32).unsqueeze(0))[0].numpy()

            if state_ui["tube_on"]:
                fw_now, _, m_raw = step_cpu_with_hard_tube_3L(
                    env, act, xt_box, vt_vec, pg_box, phys_gids, geom_bids, robot_bids,
                    rbounds, kp_arr, kd_arr, n0, r_tube_cur, F0, L,
                )
                if tube_schema == "twozone_v_scaled":
                    d_wall = m_raw * r_tube_cur
                    m_feat = float(np.clip(d_wall / max(w_sig_cur, 1e-4), -1.0, 1.0))
                else:
                    m_feat = m_raw

                if state_ui["auto_ratchet"]:
                    if fw_now <= 1e-4 and m_feat >= 0.88:
                        center_hold_ticks += 1
                        wall_hit_ticks = 0
                        if center_hold_ticks >= 90:  # 3.6s settled inside Central Arena -> smooth +3.5% speed ratchet!
                            state_ui["v_mps"] = min(2.2 * v0, state_ui["v_mps"] * 1.035 + 0.008 * v0)
                            ws_n, rt_n = current_tube_geom(state_ui["v_mps"])
                            center_hold_ticks = 30
                            log(f"[AUTO-RATCHET UP] Settled in Central Zone! v* -> {state_ui['v_mps']:.2f} m/s ({state_ui['v_mps']/v0:.2f} v0) | R(v)={rt_n:.2f}m (w_sig={ws_n:.2f}m)")
                    elif fw_now > 0.12:
                        wall_hit_ticks += 1
                        center_hold_ticks = 0
                        if wall_hit_ticks >= 100:  # 4.0s battered -> gentle -2% pullback keeping rear wall continuous
                            r_old = r_tube_cur
                            state_ui["v_mps"] = max(0.0625 * v0, state_ui["v_mps"] * 0.98)
                            _, r_new = current_tube_geom(state_ui["v_mps"])
                            xt_box[0] = xt_box[0] + (r_new - r_old) * u_dir
                            wall_hit_ticks = 0
                            log(f"[AUTO-RATCHET EASE] Wall push >0.12BW -> v* eased to {state_ui['v_mps']:.2f} m/s | R(v)={r_new:.2f}m")
                    else:
                        center_hold_ticks = max(0, center_hold_ticks - 1)
            else:
                env.data.xfrc_applied[:] = 0.0
                env.step(act.astype(np.float64))
                xt_box[0] = (com_now - float(np.dot(com_now, n0)) * n0).copy()
                fw_now, m_feat = 0.0, 1.0

            viewer.user_scn.ngeom = 0
            if state_ui["tube_on"]:
                if tube_schema == "twozone_v_scaled":
                    inner_rgba = np.array([0.22, 0.78, 0.98, 0.34], dtype=np.float32)
                    n_in = 24
                    for pi in range(n_in):
                        if viewer.user_scn.ngeom + 1 >= viewer.user_scn.maxgeom:
                            break
                        ang = 2.0 * math.pi * float(pi) / float(n_in)
                        px = float(xt_box[0][0]) + r_center_m * math.cos(ang)
                        py = float(xt_box[0][1]) + r_center_m * math.sin(ang)
                        gp = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                        mujoco.mjv_initGeom(
                            gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.032, 0.32, 0.0], dtype=np.float64),
                            np.array([px, py, 0.32], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), inner_rgba,
                        )
                        viewer.user_scn.ngeom += 1

                rgba = np.array([1.0, 0.30, 0.18, 0.55] if fw_now > 0.05 else [0.15, 0.92, 0.48, 0.36], dtype=np.float32)
                n_posts = 32
                for pi in range(n_posts):
                    if viewer.user_scn.ngeom + 1 >= viewer.user_scn.maxgeom:
                        break
                    ang = 2.0 * math.pi * float(pi) / float(n_posts)
                    px = float(xt_box[0][0]) + r_tube_cur * math.cos(ang)
                    py = float(xt_box[0][1]) + r_tube_cur * math.sin(ang)
                    gp = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(
                        gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.048, 0.65, 0.0], dtype=np.float64),
                        np.array([px, py, 0.65], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), rgba,
                    )
                    viewer.user_scn.ngeom += 1

            mid_look = 0.60 * com_now + 0.40 * xt_box[0]
            viewer.cam.lookat[:] = [float(mid_look[0]), float(mid_look[1]), 0.42]
            viewer.sync()

            rem = (dt / max(0.1, args.playback_speed)) - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)


if __name__ == "__main__":
    main()
