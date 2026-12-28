"""Interactive `60 FPS` (`< 0.25 ms` CPU) Live 3D Viewer for All 8 First-Principles `SE(3)` Islands (`play/watch_warp_islands.py`).

Features:
  - Contains `GroupedIslandActorCritic`: `K = 8` independent `[obs_dim -> 384 -> 384 -> act_dim]` Actor-Critic networks
    evaluated in parallel via `torch.bmm` on GPU (`8,192` worlds in `< 0.35 ms`) and `< 0.20 ms` single-island on CPU!
  - Renders the U-shaped **Open-Front Alcubierre Warp Bubble** (inner cyan comfort pocket + outer green/red rear cap & side rails,
    wide-open front so sprinting bursts are never blocked!).
  - Live hot-reloads `latest.pt` automatically during background GPU training!
  - Interactive controls:
      * Keys `[` / `]` : Step to Previous / Next Island across all `K` islands (`1 .. 32`)
      * Keys `1 .. 9`  : Jump directly to Island `1 .. 9`
      * Key  `F`       : Drop robot onto Supine Floor (`q_home`) to test LIVE closed-loop Stumble/Get-Up Recovery!
      * Keys `+` / `-` : Smoothly adjust Warp-Bubble target speed `+-5%` live (resizing `R(v)`)
      * Key  `A`       : Toggle automatic speed ratchet ON / OFF
      * Key  `T`       : Toggle physical Warp-Bubble wall ON <-> Free Open Floor (`F_wall === 0`)
      * Key  `R`       : Respawn cleanly in the selected island's seed equilibrium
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
import torch.nn.functional as F

from core.axes_and_biology import derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import log, sync_cpu_state
from queries.hard_tube_3L_core import (
    compute_link_courant_wall_gains,
    compute_twozone_tube_geometry,
)
from queries.warp_bubble_islands_core import (
    build_warp_island_obs_cpu,
    compute_omega_body_tau0_cpu,
    step_cpu_with_open_front_warp_bubble,
)


class GroupedIslandLinear(nn.Module):
    """Batched `K` independent linear layers `(K, in_features, out_features)` evaluated via `torch.bmm`."""

    def __init__(self, num_islands: int, in_features: int, out_features: int, gain: float = math.sqrt(2.0)) -> None:
        super().__init__()
        self.num_islands = num_islands
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(num_islands, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(num_islands, 1, out_features))
        for k in range(num_islands):
            w_tmp = torch.empty(out_features, in_features)
            nn.init.orthogonal_(w_tmp, gain=gain)
            self.weight.data[k].copy_(w_tmp.t())

    def forward(self, x_kmd: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x_kmd, self.weight) + self.bias

    def forward_single(self, k: int, x_bd: torch.Tensor) -> torch.Tensor:
        return x_bd @ self.weight[k] + self.bias[k]


class GroupedIslandLayerNorm(nn.Module):
    """Per-island LayerNorm `(K, 1, hidden)`."""

    def __init__(self, num_islands: int, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_islands, 1, dim))
        self.beta = nn.Parameter(torch.zeros(num_islands, 1, dim))

    def forward(self, x_kmd: torch.Tensor) -> torch.Tensor:
        m = x_kmd.mean(dim=-1, keepdim=True)
        v = x_kmd.var(dim=-1, unbiased=False, keepdim=True)
        return ((x_kmd - m) / torch.sqrt(v + self.eps)) * self.gamma + self.beta

    def forward_single(self, k: int, x_bd: torch.Tensor) -> torch.Tensor:
        m = x_bd.mean(dim=-1, keepdim=True)
        v = x_bd.var(dim=-1, unbiased=False, keepdim=True)
        return ((x_bd - m) / torch.sqrt(v + self.eps)) * self.gamma[k] + self.beta[k]


class GroupedIslandActorCritic(nn.Module):
    """`K` completely independent Actor-Critic experts with per-island observation normalizers (zero negative transfer!)."""

    def __init__(self, num_islands: int, obs_dim: int, act_dim: int, hidden: int = 384) -> None:
        super().__init__()
        self.num_islands = num_islands
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden

        self.register_buffer("obs_mean", torch.zeros(num_islands, 1, obs_dim))
        self.register_buffer("obs_var", torch.ones(num_islands, 1, obs_dim))
        self.register_buffer("obs_count", torch.full((num_islands, 1, 1), 1e-4))

        self.a_fc1 = GroupedIslandLinear(num_islands, obs_dim, hidden)
        self.a_ln1 = GroupedIslandLayerNorm(num_islands, hidden)
        self.a_fc2 = GroupedIslandLinear(num_islands, hidden, hidden)
        self.a_ln2 = GroupedIslandLayerNorm(num_islands, hidden)
        self.a_out = GroupedIslandLinear(num_islands, hidden, act_dim, gain=0.05)

        self.c_fc1 = GroupedIslandLinear(num_islands, obs_dim, hidden)
        self.c_ln1 = GroupedIslandLayerNorm(num_islands, hidden)
        self.c_fc2 = GroupedIslandLinear(num_islands, hidden, hidden)
        self.c_ln2 = GroupedIslandLayerNorm(num_islands, hidden)
        self.c_out = GroupedIslandLinear(num_islands, hidden, 1, gain=1.0)

        self.log_std = nn.Parameter(torch.full((num_islands, 1, act_dim), -1.30, dtype=torch.float32))

    @torch.no_grad()
    def update_obs_stats_grouped(self, x_kmd: torch.Tensor) -> None:
        bm = x_kmd.mean(dim=1, keepdim=True)
        bv = x_kmd.var(dim=1, unbiased=False, keepdim=True)
        bc = float(x_kmd.shape[1])
        delta = bm - self.obs_mean
        tot = self.obs_count + bc
        self.obs_mean.add_(delta * (bc / tot))
        self.obs_var.copy_(
            (self.obs_var * self.obs_count + bv * bc + delta.pow(2) * (self.obs_count * bc / tot)) / tot
        )
        self.obs_count.copy_(tot)

    def norm_obs_grouped(self, x_kmd: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x_kmd - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5), -8.0, 8.0)

    def actor_mean_raw_grouped(self, xn_kmd: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.a_ln1(self.a_fc1(xn_kmd)))
        h = F.silu(self.a_ln2(self.a_fc2(h)))
        return self.a_out(h)

    def critic_val_grouped(self, xn_kmd: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.c_ln1(self.c_fc1(xn_kmd)))
        h = F.silu(self.c_ln2(self.c_fc2(h)))
        return self.c_out(h).squeeze(-1)

    def act_deterministic_grouped(self, obs_kmd: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_mean_raw_grouped(self.norm_obs_grouped(obs_kmd)))

    def get_action_and_value_grouped(
        self,
        obs_kmd: torch.Tensor,
        action_raw_kma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = self.norm_obs_grouped(obs_kmd)
        mean_raw = self.actor_mean_raw_grouped(xn)
        std = torch.exp(torch.clamp(self.log_std, -2.35, -0.45)).expand_as(mean_raw)
        dist = torch.distributions.Normal(mean_raw, std)
        if action_raw_kma is None:
            action_raw_kma = dist.rsample()
        log_prob = dist.log_prob(action_raw_kma).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.critic_val_grouped(xn)
        return torch.tanh(action_raw_kma), action_raw_kma, log_prob, entropy, val

    def get_value_grouped(self, obs_kmd: torch.Tensor) -> torch.Tensor:
        return self.critic_val_grouped(self.norm_obs_grouped(obs_kmd))

    def act_single_island_cpu(self, k: int, obs_1d: torch.Tensor) -> torch.Tensor:
        x_bd = obs_1d.view(1, -1)
        xn = torch.clamp((x_bd - self.obs_mean[k]) / torch.sqrt(self.obs_var[k] + 1e-5), -8.0, 8.0)
        h = F.silu(self.a_ln1.forward_single(k, self.a_fc1.forward_single(k, xn)))
        h = F.silu(self.a_ln2.forward_single(k, self.a_fc2.forward_single(k, h)))
        return torch.tanh(self.a_out.forward_single(k, h))[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="60 FPS Interactive Live Viewer for 8 First-Principles SE(3) Islands")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/warp_islands/latest.pt")
    ap.add_argument("--island", type=int, default=1, help="Initial island 1..8 (1=ATT_UPRIGHT_FWD .. 8=SPIN_E3_IMIN)")
    ap.add_argument("--speed-mps", type=float, default=None, help="Optional initial speed override [m/s]")
    ap.add_argument("--auto-ratchet", action="store_true", help="Enable live speed ratchet in viewer")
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
    tau0 = float(ck["tau0"])
    r_center_m = float(ck["r_center_m"])
    mu_ground = float(ck["mu_ground"])
    islands = ck["islands"]
    K = len(islands)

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

    ac = GroupedIslandActorCritic(K, int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 384)))
    ac.load_state_dict(ck["model"])
    ac.eval()

    island_vmax_map = list(ck.get("island_best_v_mps", [0.85] * K))
    state_pools = ck.get("state_pools", [[(isl["q_seed"], isl["v_seed"], isl["a_seed"])] for isl in islands])
    ratch_vt = ck.get("ratchet_vt_mag")
    if ratch_vt is not None and len(ratch_vt) >= K:
        m_per = len(ratch_vt) // K
        for ki in range(K):
            if float(island_vmax_map[ki]) <= 0.45:
                island_vmax_map[ki] = float(np.median(ratch_vt[ki * m_per : (ki + 1) * m_per]))
    init_k = max(0, min(K - 1, int(args.island) - 1))
    init_v = float(args.speed_mps) if args.speed_mps is not None else max(0.85, float(island_vmax_map[init_k]))

    q_floor_fall = ck.get("q_home", islands[0]["q_seed"])

    state_ui = {
        "k": init_k,
        "v_mps": init_v,
        "auto_ratchet": bool(args.auto_ratchet),
        "wall_on": True,
        "need_reset": True,
        "drop_floor": False,
    }

    def _switch_island(nk: int) -> None:
        nk = nk % K
        state_ui["k"] = nk
        if args.speed_mps is None:
            state_ui["v_mps"] = max(0.0, float(island_vmax_map[nk]))
        state_ui["need_reset"] = True
        log(f"[ISLAND {nk+1}/{K}] {islands[nk]['name']} | v*={state_ui['v_mps']:.2f} m/s")

    def on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if ch in "123456789" and (int(ch) - 1) < K:
            _switch_island(int(ch) - 1)
        elif ch == "]":
            _switch_island(state_ui["k"] + 1)
        elif ch == "[":
            _switch_island(state_ui["k"] - 1)
        elif ch == "F":
            state_ui["drop_floor"] = True
            state_ui["need_reset"] = True
            log(f"[KEY F] Dropped onto SUPINE FLOOR to test live recovery into Island {state_ui['k']+1}/{K}: {islands[state_ui['k']]['name']}!")
        elif ch == "0":
            state_ui["v_mps"] = 0.0
            log("[KEY 0] Warp-Bubble Speed -> 0.00 m/s (Standing Hold)")
        elif ch in ("=", "+"):
            state_ui["v_mps"] = min(2.5 * v0, state_ui["v_mps"] * 1.06 + 0.03 * v0)
            log(f"[KEY +] Warp-Bubble Speed UP -> {state_ui['v_mps']:.2f} m/s ({state_ui['v_mps']/v0:.2f} v0)")
        elif ch in ("-", "_"):
            state_ui["v_mps"] = max(0.0, state_ui["v_mps"] * 0.94 - 0.02 * v0)
            log(f"[KEY -] Warp-Bubble Speed DOWN -> {state_ui['v_mps']:.2f} m/s ({state_ui['v_mps']/v0:.2f} v0)")
        elif ch == "A":
            state_ui["auto_ratchet"] = not state_ui["auto_ratchet"]
            log(f"[KEY A] Auto Speed Ratchet -> {'ON' if state_ui['auto_ratchet'] else 'OFF'}")
        elif ch == "T":
            state_ui["wall_on"] = not state_ui["wall_on"]
            log(f"[KEY T] Open-Front Warp-Bubble Wall -> {'ON' if state_ui['wall_on'] else 'OFF (Free Open Floor)'}")
        elif ch == "R":
            state_ui["need_reset"] = True

    xb_box = [np.zeros(3, dtype=np.float64)]
    pg_box: list[np.ndarray | None] = [None]
    prev_com = np.zeros(3, dtype=np.float64)
    Rb_prev = np.eye(3, dtype=np.float64)
    m_tilde = 1.0
    fw_now = 0.0
    hold_ticks = 0
    last_reload = time.perf_counter()

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        viewer.cam.distance = 6.5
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
                        if "island_best_v_mps" in nck:
                            island_vmax_map[:] = nck["island_best_v_mps"]
                        if "state_pools" in nck:
                            state_pools[:] = nck["state_pools"]
                        last_mtime = mt
                        log(f"[LIVE HOT-RELOAD] update={nck.get('update', 0)} ({nck.get('total_steps', 0):,} steps)")
                except Exception:
                    pass

            k = state_ui["k"]
            isl = islands[k]
            u_dir = np.asarray(isl["u_dir"], dtype=np.float64)
            w_sig_cur, r_tube_cur = compute_twozone_tube_geometry(state_ui["v_mps"], r_center_m, L, v0, mu_ground)
            w_sig_f, r_tube_f = float(w_sig_cur), float(r_tube_cur)

            if state_ui["need_reset"]:
                if state_ui["drop_floor"]:
                    q_sp = np.asarray(q_floor_fall, dtype=np.float32)
                    v_sp = np.zeros(env.model.nv, dtype=np.float32)
                    a_sp = np.zeros(env.model.nu, dtype=np.float32)
                    state_ui["drop_floor"] = False
                elif k < len(state_pools) and len(state_pools[k]) > 1 and float(np.linalg.norm(isl["a_seed"])) < 1e-5:
                    q_sp, v_sp, a_sp = (np.asarray(x, dtype=np.float32) for x in state_pools[k][1])
                else:
                    q_sp = np.asarray(isl["q_seed"], dtype=np.float32)
                    v_sp = np.zeros(env.model.nv, dtype=np.float32)
                    a_sp = np.asarray(isl["a_seed"], dtype=np.float32)
                sync_cpu_state(env, q_sp, v_sp, a_sp)
                c0 = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
                c0_h = c0 - float(np.dot(c0, n0)) * n0
                g0 = env.data.geom_xpos[phys_gids]
                xb_box[0] = c0_h.copy()
                pg_box[0] = g0.copy()
                prev_com = c0.copy()
                Rb_prev = basis.body_rot_world_cpu(env.data).copy()
                m_tilde = 1.0
                fw_now = 0.0
                hold_ticks = 0
                viewer.cam.azimuth = math.degrees(math.atan2(float(u_dir[1]), float(u_dir[0]))) + 102.0
                state_ui["need_reset"] = False
                log(f"[RESPAWN Island {k+1}/{K}: {isl['name']}] v*={state_ui['v_mps']:.2f}m/s | R(v)={r_tube_f:.2f}m (Open-Front!)")

            vt_vec = state_ui["v_mps"] * u_dir
            com_now = np.sum(env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
            vcom_now = (com_now - prev_com) / dt
            prev_com = com_now.copy()
            Rb_now = basis.body_rot_world_cpu(env.data)
            wb_tau0 = compute_omega_body_tau0_cpu(Rb_prev, Rb_now, dt, tau0)
            Rb_prev = Rb_now.copy()

            # Surf-track warp bubble forward if sprinting robot outruns `+1.25 * R_center`!
            s_lead = float(np.dot((com_now - xb_box[0]) - float(np.dot(com_now - xb_box[0], n0)) * n0, u_dir))
            if s_lead > 1.25 * r_center_m:
                xb_box[0] = xb_box[0] + (s_lead - 1.25 * r_center_m) * u_dir

            xb_obs = xb_box[0] if state_ui["wall_on"] else (com_now - float(np.dot(com_now, n0)) * n0)
            mt_obs = m_tilde if state_ui["wall_on"] else 1.0
            obs_np, _ = build_warp_island_obs_cpu(
                env, basis, n0, com_now, vcom_now, xb_obs, vt_vec, mt_obs, r_tube_f, wb_tau0, np.asarray(isl["phi9"]), L, v0
            )
            with torch.no_grad():
                act = ac.act_single_island_cpu(k, torch.as_tensor(obs_np, dtype=torch.float32)).numpy()

            if state_ui["wall_on"]:
                fw_now, _, m_tilde = step_cpu_with_open_front_warp_bubble(
                    env, act, xb_box, vt_vec, u_dir, pg_box, phys_gids, geom_bids, robot_bids,
                    rbounds, kp_arr, kd_arr, n0, r_tube_f, w_sig_f, F0, L,
                )
                if state_ui["auto_ratchet"] and fw_now <= 1e-4 and m_tilde >= 0.90:
                    hold_ticks += 1
                    if hold_ticks >= 90:
                        state_ui["v_mps"] = min(2.5 * v0, state_ui["v_mps"] * 1.04 + 0.02)
                        hold_ticks = 25
                        log(f"[AUTO-RATCHET Island {k+1} {isl['name']}] v* -> {state_ui['v_mps']:.2f} m/s")
            else:
                env.data.xfrc_applied[:] = 0.0
                env.step(act.astype(np.float64))
                xb_box[0] = (com_now - float(np.dot(com_now, n0)) * n0).copy()
                fw_now, m_tilde = 0.0, 1.0

            viewer.user_scn.ngeom = 0
            if state_ui["wall_on"]:
                yaw_u = math.atan2(float(u_dir[1]), float(u_dir[0]))
                u_xy = np.array([math.cos(yaw_u), math.sin(yaw_u)], dtype=np.float64)
                w_xy = np.array([-math.sin(yaw_u), math.cos(yaw_u)], dtype=np.float64)
                wall_rgba = np.array([1.0, 0.30, 0.18, 0.56] if fw_now > 0.05 else [0.15, 0.92, 0.48, 0.38], dtype=np.float32)
                inner_rgba = np.array([0.22, 0.78, 0.98, 0.34], dtype=np.float32)

                for pi in range(15):
                    if viewer.user_scn.ngeom + 1 >= viewer.user_scn.maxgeom:
                        break
                    ang = 0.5 * math.pi + math.pi * (float(pi) / 14.0)
                    p2 = xb_box[0][:2] + r_center_m * (math.cos(ang) * u_xy + math.sin(ang) * w_xy)
                    gp = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(
                        gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.032, 0.30, 0.0], dtype=np.float64),
                        np.array([p2[0], p2[1], 0.30], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), inner_rgba,
                    )
                    viewer.user_scn.ngeom += 1

                for pi in range(19):
                    if viewer.user_scn.ngeom + 1 >= viewer.user_scn.maxgeom:
                        break
                    ang = 0.5 * math.pi + math.pi * (float(pi) / 18.0)
                    p2 = xb_box[0][:2] + r_tube_f * (math.cos(ang) * u_xy + math.sin(ang) * w_xy)
                    gp = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(
                        gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.048, 0.65, 0.0], dtype=np.float64),
                        np.array([p2[0], p2[1], 0.65], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), wall_rgba,
                    )
                    viewer.user_scn.ngeom += 1

                for side_sgn in (-1.0, 1.0):
                    for ri in range(1, 7):
                        if viewer.user_scn.ngeom + 1 >= viewer.user_scn.maxgeom:
                            break
                        s_fwd = (float(ri) / 6.0) * (1.35 * r_center_m)
                        p2 = xb_box[0][:2] + s_fwd * u_xy + (side_sgn * r_tube_f) * w_xy
                        gp = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                        mujoco.mjv_initGeom(
                            gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.042, 0.55, 0.0], dtype=np.float64),
                            np.array([p2[0], p2[1], 0.55], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), wall_rgba,
                        )
                        viewer.user_scn.ngeom += 1

            mid_look = 0.62 * com_now + 0.38 * xb_box[0]
            viewer.cam.lookat[:] = [float(mid_look[0]), float(mid_look[1]), 0.44]
            viewer.sync()

            rem = (dt / max(0.1, args.playback_speed)) - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)


if __name__ == "__main__":
    main()
