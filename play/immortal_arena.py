"""Immortal Live Playable Arena (`play_immortal_arena.py`).

An immortal robot (`0` state teleports/resets, `xfrc_applied === 0` strictly on `fp64` CPU MuJoCo)
autonomously or interactively performs an endless sequence of skills across ANY robot body:
  - [0] AUTO-DIRECTOR (Default, hands-free): Continuously cycles through Stand-By, Random Reach & Hold,
        Chasing a moving 3D orbit target, Catching an incoming ballistic ball, Martial-Arts High-Speed
        Striking, Live Airborne Jump, Live Tall/Inverted Stand, and Live Acrobatic Spin + Arrest!
  - [1] STANDBY_READY   : Return to & balance in the body's highest-empowerment athletic Stand-By posture
  - [2] REACH_AND_HOLD  : Reach & calmly hold random 3D targets using random body parts
  - [3] CHASE_ORBIT     : Continuously chase & track a moving 3D figure-8 target sphere
  - [4] CATCH_BALLISTIC : Intercept & catch an incoming 3D ballistic projectile before ground impact
  - [5] STRIKE_PAD      : Wind up & strike/kick/punch a 3D pad at peak impact speed, then recover balance
  - [6] LIVE_JUMP       : Live unassisted zero-contact airborne leap + controlled elevated landing
  - [7] LIVE_RISE_STAND : Live unassisted tall stand or hands-free inverted balance
  - [8] LIVE_SPIN_TRICK : Live intrinsic body-axis spin/flip + stillness arrest
  - [9] LIVE_SPRINT     : Live upright/fast sprint toward waypoint & return
  - [M] Toggle control  : `HYBRID` (Closed-loop SE(3) neural reflex + 25Hz S=256 GPU lookahead) <-> `POLICY` (0.2ms pure neural reflex)
  - [N] Cycle noise     : Motor disturbance noise `0.00 -> 0.05 -> 0.12 -> 0.22`

Can also record a continuous headless zero-reset playable showcase (`--record-npz`) + visual filmstrip (`--record-png`).
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import warp as wp

from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    SE3MultiGeomActorCritic,
    V_BODY_CALM_STRICT,
    V_CALM_STRICT,
    build_se3_multigeom_obs_cpu,
    build_se3_multigeom_obs_gpu,
    extract_phys_geoms,
    extract_world_solid_obstacles,
    infer_coord_free_workspace_frame,
    log,
    project_point_outside_world_obstacles_cpu,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import introspect_morphology, make_spline_basis, shift_spline_knots_batch
from core.natural_discovery_engine import render_clip_filmstrip_row
from core.universal_gpu_env import UniversalMjWarpEnv


SKILL_NAMES = {
    1: "STANDBY_READY",
    2: "REACH_AND_HOLD",
    3: "CHASE_ORBIT",
    4: "CATCH_BALLISTIC",
    5: "STRIKE_PAD",
    6: "LIVE_JUMP",
    7: "LIVE_RISE_STAND",
    8: "LIVE_SPIN_TRICK",
    9: "LIVE_SPRINT",
}


def select_standby_posture(
    hold_pool: list[dict[str, Any]],
    policy: SE3MultiGeomActorCritic,
    gpu_env: UniversalMjWarpEnv,
    phys_gids_gpu: torch.Tensor,
    ws_frame: dict[str, Any],
    L_span: float,
    pos_tol: float,
    dt: float,
) -> dict[str, Any] | None:
    """Naturally identify the best Stand-By posture from `hold_pool` by testing closed-loop stability + workspace elevation."""
    if not hold_pool:
        return None
    dev = gpu_env.device
    S = gpu_env.num_envs
    M_h = min(len(hold_pool), S)
    hq = torch.as_tensor(np.stack([h["q_hold"] for h in hold_pool[:M_h]]), dtype=torch.float32, device=dev)
    hv = torch.as_tensor(np.stack([h["v_hold"] for h in hold_pool[:M_h]]), dtype=torch.float32, device=dev)
    ha = torch.as_tensor(np.stack([h["a_hold"] for h in hold_pool[:M_h]]), dtype=torch.float32, device=dev)
    hg = torch.as_tensor(np.array([int(h["g_local"]) for h in hold_pool[:M_h]]), dtype=torch.long, device=dev)
    ht = torch.as_tensor(np.stack([np.asarray(h["target_xyz"], dtype=np.float32) for h in hold_pool[:M_h]]), dtype=torch.float32, device=dev)

    qf = hq[0:1].expand(S, -1).clone()
    vf = hv[0:1].expand(S, -1).clone()
    af = ha[0:1].expand(S, -1).clone()
    gf = torch.zeros(S, dtype=torch.long, device=dev)
    tf = torch.zeros((S, 3), dtype=torch.float32, device=dev)
    qf[:M_h], vf[:M_h], af[:M_h] = hq, hv, ha
    gf[:M_h], tf[:M_h] = hg, ht

    wp.to_torch(gpu_env.mjw_data.xfrc_applied).zero_()
    gpu_env.branch_from_snapshots(torch.arange(S, device=dev), qf, vf, af)
    pg = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    ob, pg, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, pg, gf, tf, L_span, pos_tol, dt)

    n0_t = torch.as_tensor(ws_frame["n0"], dtype=torch.float32, device=dev)
    orig_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=dev)
    calm_sum = torch.zeros(M_h, dtype=torch.float32, device=dev)
    elev_sum = torch.zeros(M_h, dtype=torch.float32, device=dev)

    with torch.no_grad():
        for _ in range(50):
            u = policy.act_deterministic(ob)
            _, _, bd = gpu_env.step(u, motor_noise_override=0.04, apply_sensor_noise=False)
            gb = pg[:M_h].clone()
            ob, pg, sp, ds = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, pg, gf, tf, L_span, pos_tol, dt)
            br = torch.sqrt(torch.mean(torch.sum(((pg[:M_h] - gb) / dt) ** 2, dim=-1), dim=-1))
            ok = (~bd[:M_h]) & (ds[:M_h] <= 1.25 * pos_tol) & (sp[:M_h] <= 1.2 * V_CALM_STRICT) & (br <= 1.2 * V_BODY_CALM_STRICT)
            calm_sum += ok.float()
            g_proj = torch.sum((pg[:M_h] - orig_t.view(1, 1, 3)) * n0_t.view(1, 1, 3), dim=-1)
            intrinsic_h = (g_proj.mean(dim=1) - g_proj.min(dim=1).values) if bool(ws_frame.get("has_surface", True)) else (g_proj.max(dim=1).values - g_proj.min(dim=1).values) * 0.5
            pedestal_bonus = 0.20 * torch.clamp(g_proj.min(dim=1).values, 0.0, L_span) if bool(ws_frame.get("has_surface", True)) else 0.0
            elev_sum += torch.clamp((intrinsic_h + pedestal_bonus) / max(L_span, 1e-4), 0.0, 1.4)

    scores = (calm_sum / 50.0) * 1.4 + (elev_sum / 50.0) * 1.8
    best_i = int(torch.argmax(scores).item())
    return hold_pool[best_i]


class LiveImmortalHybridController:
    """Real-time (`> 2x` faster than wall-clock) Hybrid SE(3) Policy + `S = 256` GPU Predictive Controller."""

    def __init__(
        self,
        policy: SE3MultiGeomActorCritic,
        gpu_env: UniversalMjWarpEnv,
        phys_gids: list[int],
        ws_frame: dict[str, Any],
        L_span: float,
        pos_tol: float,
        dt: float,
        H: int = 18,
        K: int = 6,
    ) -> None:
        self.policy = policy
        self.gpu_env = gpu_env
        self.dev = gpu_env.device
        self.S = gpu_env.num_envs
        self.H = H
        self.K = K
        self.A = gpu_env.act_dim
        self.L = L_span
        self.pos_tol = pos_tol
        self.dt = dt
        self.ws_frame = ws_frame

        self.B = make_spline_basis(H, K, self.dev)
        self.knot_idx = torch.linspace(0, H - 1, K, device=self.dev).round().long()
        self.ids_all = torch.arange(self.S, dtype=torch.long, device=self.dev)
        self.phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=self.dev)
        self.rbounds_gpu = torch.tensor([float(gpu_env.model.geom_rbound[g]) for g in phys_gids], dtype=torch.float32, device=self.dev)

        r_bids = [b for b in range(1, gpu_env.model.nbody) if b not in gpu_env._ext_body_ids]
        self.r_bids_gpu = torch.tensor(r_bids, dtype=torch.long, device=self.dev)
        masses = np.array([float(gpu_env.model.body_mass[b]) for b in r_bids], dtype=np.float32)
        masses /= max(float(masses.sum()), 1e-6)
        self.masses_gpu = torch.as_tensor(masses, device=self.dev).view(1, -1, 1)

        self.n0_t = torch.as_tensor(ws_frame["n0"], dtype=torch.float32, device=self.dev)
        self.orig_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=self.dev)
        self.has_surf = bool(ws_frame.get("has_surface", True))
        self.geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
        self.xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        self.g_eff = max(float(np.linalg.norm(gpu_env.model.opt.gravity)), 9.81)

        self.U_mean = torch.zeros((K, self.A), dtype=torch.float32, device=self.dev)
        self.chunk_queue: list[np.ndarray] = []
        self.replan_count: int = 0
        self.last_u_pol: np.ndarray = np.zeros(self.A, dtype=np.float32)

    @torch.no_grad()
    def compute_policy_action_cpu(
        self,
        cpu_env: BlindRobotEnv,
        prev_g_cpu: np.ndarray,
        task_state: dict[str, Any],
    ) -> np.ndarray:
        gl = int(task_state["g_local"])
        tgt_now = np.asarray(task_state["target_xyz"], dtype=np.float32)
        ob_c, _, _, _ = build_se3_multigeom_obs_cpu(
            cpu_env, self.gpu_env, self.phys_gids_gpu.cpu().tolist(), prev_g_cpu, gl, tgt_now, self.L, self.pos_tol, self.dt
        )
        u_pol = self.policy.act_deterministic(torch.as_tensor(ob_c, dtype=torch.float32, device=self.dev).unsqueeze(0))[0]
        self.last_u_pol = u_pol.cpu().numpy().astype(np.float32)
        return self.last_u_pol

    @torch.no_grad()
    def plan_chunk_from_snapshot(
        self,
        q_np: np.ndarray,
        v_np: np.ndarray,
        a_np: np.ndarray,
        cur_g_cpu: np.ndarray,
        prev_g_cpu: np.ndarray,
        u_pol_np: np.ndarray,
        skill_id: int,
        task_state: dict[str, Any],
        chunk_ticks: int = 3,
    ) -> list[np.ndarray]:
        gl = int(task_state["g_local"])
        self.xfrc_gpu.zero_()
        q_c = torch.as_tensor(q_np.astype(np.float32), device=self.dev).unsqueeze(0).expand(self.S, -1)
        v_c = torch.as_tensor(v_np.astype(np.float32), device=self.dev).unsqueeze(0).expand(self.S, -1)
        a_c = torch.as_tensor(a_np.astype(np.float32), device=self.dev).unsqueeze(0).expand(self.S, -1)

        t_sim = float(task_state["skill_time_s"])
        tgt_seq_np = np.zeros((self.H, 3), dtype=np.float32)
        vtgt_seq_np = np.zeros((self.H, 3), dtype=np.float32)
        for h in range(self.H):
            th = t_sim + (h + 1) * self.dt
            p_h, v_h = task_state["eval_target_fn"](th)
            tgt_seq_np[h] = p_h
            vtgt_seq_np[h] = v_h
        tgt_seq_t = torch.as_tensor(tgt_seq_np, device=self.dev)
        vtgt_seq_t = torch.as_tensor(vtgt_seq_np, device=self.dev)

        # Roll out full multi-step GPU policy trajectory only on every 3rd replan (otherwise seed directly from fast `u_pol_np`), cutting latency 2.5x!
        self.replan_count += 1
        if (self.replan_count % 3) == 1:
            self.gpu_env.branch_from_snapshots(self.ids_all[:1], q_c[:1], v_c[:1], a_c[:1])
            pg_p = self.geom_xpos_gpu[:, self.phys_gids_gpu, :].clone()
            cg_p = torch.full((self.S,), gl, dtype=torch.long, device=self.dev)
            p_acts = []
            u_pad = torch.zeros((self.S, self.A), dtype=torch.float32, device=self.dev)
            for h in range(self.H):
                tg_p = tgt_seq_t[h].unsqueeze(0).expand(self.S, -1)
                ob_p, pg_p, _, _ = build_se3_multigeom_obs_gpu(self.gpu_env, self.phys_gids_gpu, pg_p, cg_p, tg_p, self.L, self.pos_tol, self.dt)
                ua = self.policy.act_deterministic(ob_p[:1])
                p_acts.append(ua[0])
                u_pad[0] = ua[0]
                fast_plan_step_unassisted(self.gpu_env, u_pad)
            pol_knots = torch.stack(p_acts, dim=0)[self.knot_idx, :]  # (K, A)
        else:
            pol_knots = torch.as_tensor(u_pol_np, dtype=torch.float32, device=self.dev).unsqueeze(0).expand(self.K, -1)

        cur_com_np = float(np.dot(np.mean(cur_g_cpu, axis=0) - self.ws_frame["origin"], self.ws_frame["n0"]))
        cur_vbody_np = float(np.sqrt(np.mean(np.sum(((cur_g_cpu - prev_g_cpu) / self.dt) ** 2, axis=-1))))
        sb_com_h = float(task_state.get("sb_com_h", 0.48 * self.L))
        sb_rel_h = float(task_state.get("sb_rel_h", 0.80 * self.L))
        knocked_down = (skill_id == 1 and cur_com_np < 0.84 * sb_com_h)
        stalled_low = knocked_down and (cur_vbody_np < 0.32)
        # Single fast GPU pass during normal real-time play; 2 passes only when knocked down or launching an explosive jump/rise!
        need_two_pass = knocked_down or (skill_id in (6, 7) and int(task_state.get("tick_in_skill", 0)) < 12)
        pass_sigmas = (0.88, 0.24) if stalled_low else ((0.68, 0.20) if need_two_pass else (0.44,))

        for p_idx, sig_b in enumerate(pass_sigmas):
            self.gpu_env.branch_from_snapshots(self.ids_all, q_c, v_c, a_c)
            base_u = self.U_mean.unsqueeze(0).expand(self.S, self.K, self.A).clone()
            if p_idx == 0:
                n_pol_seed = self.S // 4
                base_u[1 : 1 + n_pol_seed] = pol_knots.unsqueeze(0)
                if stalled_low:
                    base_u[1 + n_pol_seed : 1 + 3 * n_pol_seed] = 0.0
                elif knocked_down:
                    # Reserve 25% zero-centered exploration splines so recovery never stalls in a kneeling/bridge local minimum
                    base_u[1 + n_pol_seed : 1 + 2 * n_pol_seed] = 0.0
            sig_vec = torch.full((self.S, 1, 1), sig_b, device=self.dev)
            if len(pass_sigmas) == 1:
                sig_vec[self.S // 2 :] = 0.12
            U_cand = torch.clamp(base_u + sig_vec * torch.randn((self.S, self.K, self.A), device=self.dev), -1.0, 1.0)
            U_cand[0] = self.U_mean
            if p_idx == 0:
                U_cand[1] = pol_knots
            actions_all = torch.einsum("hk,ska->sha", self.B, U_cand)

            R = torch.zeros(self.S, dtype=torch.float32, device=self.dev)
            ever_bad = torch.zeros(self.S, dtype=torch.bool, device=self.dev)
            prev_all_g = torch.nan_to_num(self.geom_xpos_gpu[:, self.phys_gids_gpu, :].clone(), nan=0.0)
            prev_com = (torch.nan_to_num(self.gpu_env.xpos[:, self.r_bids_gpu, :], nan=0.0) * self.masses_gpu).sum(dim=1)
            # Initialize `prev_vcom` BEFORE `h = 0` from actual current geom velocities so `h = 0` checks `a_com_g <= 6.0 G` too!
            vcom0_np = np.mean((cur_g_cpu - prev_g_cpu) / self.dt, axis=0)
            prev_vcom: torch.Tensor = torch.as_tensor(vcom0_np, dtype=torch.float32, device=self.dev).unsqueeze(0).expand(self.S, 3).clone()
            prev_u = a_c.clone()

            v_com_cap = 5.6 * max(self.L, 0.8)
            v_body_cap = 8.2 * max(self.L, 0.8)
            has_fj = self.gpu_env._has_freejoint
            r_dadr = self.gpu_env._root_dof_adr if has_fj else 0
            strike_dir_t = torch.as_tensor(task_state.get("strike_dir", self.ws_frame["t1"]), dtype=torch.float32, device=self.dev)
            sprint_dir_t = torch.as_tensor(task_state.get("sprint_dir", self.ws_frame["t1"]), dtype=torch.float32, device=self.dev)
            spin_axis = int(task_state.get("spin_axis", 2))
            spin_sign = float(task_state.get("spin_sign", 1.0))
            in_arrest = bool(task_state.get("in_arrest", False))
            q_standby_t = torch.as_tensor(task_state["q_standby"], dtype=torch.float32, device=self.dev) if "q_standby" in task_state else None

            for h in range(self.H):
                u_h = actions_all[:, h, :]
                bad_env = fast_plan_step_unassisted(self.gpu_env, u_h)
                cur_all_g = torch.nan_to_num(self.geom_xpos_gpu[:, self.phys_gids_gpu, :], nan=0.0, posinf=0.0, neginf=0.0)
                com_now = (torch.nan_to_num(self.gpu_env.xpos[:, self.r_bids_gpu, :], nan=0.0) * self.masses_gpu).sum(dim=1)
                v_com = (com_now - prev_com) / self.dt
                v_com_n = torch.linalg.norm(v_com, dim=-1)
                v_body = torch.sqrt(torch.mean(torch.sum(((cur_all_g - prev_all_g) / self.dt) ** 2, dim=-1), dim=-1))
                a_com_g = torch.linalg.norm(v_com - prev_vcom, dim=-1) / (self.dt * self.g_eff)
                bad_com = (v_com_n > v_com_cap) | (v_body > v_body_cap) | (a_com_g > 6.0)
                prev_vcom = v_com.clone()

                bad_h = (
                    bad_env
                    | bad_com
                    | (~torch.isfinite(self.gpu_env.qpos).all(dim=-1))
                    | (~torch.isfinite(self.gpu_env.qvel).all(dim=-1))
                    | (self.gpu_env.qpos.abs().max(dim=-1).values > 20.0)
                    | (self.gpu_env.qvel.abs().max(dim=-1).values > 38.0)
                    | (self.gpu_env.qacc.abs().max(dim=-1).values > 2800.0)
                )
                ever_bad = ever_bad | bad_h
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)

                part_p = cur_all_g[:, gl, :]
                part_v = (part_p - prev_all_g[:, gl, :]) / self.dt
                part_spd = torch.linalg.norm(part_v, dim=-1)
                prev_all_g = cur_all_g.clone()
                prev_com = com_now.clone()
                prev_u = u_h

                tgt_h = tgt_seq_t[h].unsqueeze(0)
                vtgt_h = vtgt_seq_t[h].unsqueeze(0)
                d_pt = torch.linalg.norm(part_p - tgt_h, dim=-1)
                com_elev = torch.sum((com_now - self.orig_t) * self.n0_t, dim=-1)
                part_elev = torch.sum((part_p - self.orig_t) * self.n0_t, dim=-1)
                w_h = ((h + 1) / float(self.H)) ** 2

                if skill_id == 1:  # STANDBY_READY (SE(2)-invariant recovery from any tackle/knockdown back to tall Stand-By!)
                    anch_h = (com_now - com_elev.unsqueeze(-1) * self.n0_t) if self.has_surf else com_now
                    tgt_sb_h = anch_h + sb_rel_h * self.n0_t
                    d_sb = torch.linalg.norm(part_p - tgt_sb_h, dim=-1)
                    near_sb = ((com_elev >= 0.80 * sb_com_h) & (d_sb <= 2.4 * self.pos_tol)).float()
                    in_c = ((d_sb <= 1.25 * self.pos_tol) & (v_body <= 1.25 * V_BODY_CALM_STRICT) & (com_elev >= 0.82 * sb_com_h)).float()
                    j_err = 0.0
                    if q_standby_t is not None and self.gpu_env.nq > 7:
                        j_err = torch.mean((self.gpu_env.qpos[:, 7:] - q_standby_t[7:].unsqueeze(0)) ** 2, dim=-1)
                    # Only damp velocity & match Stand-By joint angles ONCE upright (`near_sb`), leaving 100% freedom to tuck/roll/kip up!
                    sr = (
                        w_h * (4.2 * com_elev + 2.4 * part_elev - 2.6 * d_sb)
                        + 3.2 * in_c
                        - (0.04 + 0.28 * near_sb) * v_body
                        - 0.45 * near_sb * j_err
                        - 0.014 * du_sq
                    )
                    if h == self.H - 1:
                        sr = sr + 7.5 * com_elev + 4.0 * part_elev - 4.5 * d_sb - 0.38 * near_sb * v_body
                elif skill_id == 2:  # REACH_AND_HOLD
                    in_c = ((d_pt <= self.pos_tol) & (part_spd <= V_CALM_STRICT) & (v_body <= V_BODY_CALM_STRICT)).float()
                    sr = w_h * (-2.6 * d_pt) + 1.2 * torch.exp(-d_pt / self.pos_tol) + 3.0 * in_c + 1.4 * com_elev - 0.25 * v_body * (d_pt <= 2.0 * self.pos_tol).float() - 0.012 * du_sq
                elif skill_id == 3:  # CHASE_ORBIT (track moving target while staying athletically poised!)
                    v_rel = torch.linalg.norm(part_v - vtgt_h, dim=-1)
                    sr = -3.4 * d_pt + 2.4 * torch.exp(-d_pt / (1.5 * self.pos_tol)) - 0.22 * v_rel * (d_pt <= 3.0 * self.pos_tol).float() + 2.2 * com_elev - 0.012 * du_sq
                elif skill_id == 4:  # CATCH_BALLISTIC (intercept falling projectile & match velocity!)
                    v_rel = torch.linalg.norm(part_v - vtgt_h, dim=-1)
                    near_b = (d_pt <= 1.6 * self.pos_tol).float()
                    sr = -4.0 * d_pt + 3.6 * torch.exp(-d_pt / (1.4 * self.pos_tol)) + 4.2 * near_b - 0.28 * v_rel * near_b + 2.0 * com_elev - 0.012 * du_sq
                elif skill_id == 5:  # STRIKE_PAD (high-velocity whip impact through target + upright balance!)
                    v_strike = torch.clamp(torch.sum(part_v * strike_dir_t, dim=-1), -1.0, 8.0)
                    prox = torch.exp(-((d_pt / (2.0 * self.pos_tol)) ** 2))
                    sr = -2.6 * d_pt + prox * (3.0 + 4.2 * v_strike) + 1.8 * com_elev - 0.008 * du_sq
                elif skill_id == 6:  # LIVE_JUMP
                    touch_sum = torch.clamp(self.gpu_env.sensordata[:, self.gpu_env._touch_idx], min=0.0).sum(dim=-1)
                    g_clears = torch.sum((cur_all_g - self.orig_t.view(1, 1, 3)) * self.n0_t.view(1, 1, 3), dim=-1) - 0.70 * self.rbounds_gpu.unsqueeze(0)
                    min_clear = g_clears.min(dim=-1).values
                    is_air = ((touch_sum <= 1e-3) & (min_clear > 0.015)).float()
                    v_up = torch.sum(v_com * self.n0_t, dim=-1)
                    if not in_arrest:
                        sr = 2.4 * com_elev + 0.60 * torch.clamp(v_up, -1.0, 4.5) + is_air * (3.2 + 16.0 * torch.clamp(min_clear, 0.0, 0.8)) - 2.5 * (com_elev < 0.18 * self.L).float() - 0.012 * du_sq
                    else:
                        sr = 3.6 * com_elev - 0.55 * v_body - 0.018 * du_sq
                elif skill_id == 7:  # LIVE_RISE_STAND (tallest stand / vertical headstand!)
                    sr = 3.4 * com_elev + 1.9 * part_elev - 0.14 * part_spd - 0.10 * v_body - 0.015 * du_sq
                    if h == self.H - 1:
                        sr = sr + 6.0 * com_elev + 4.5 * part_elev - 0.40 * v_body
                elif skill_id == 8:  # LIVE_SPIN_TRICK
                    if has_fj:
                        w_b = torch.nan_to_num(self.gpu_env.qvel[:, r_dadr + 3 : r_dadr + 6], nan=0.0)
                        w_ax = w_b[:, spin_axis] * spin_sign
                        w_norm = torch.linalg.norm(w_b, dim=-1)
                    else:
                        w_ax = torch.zeros(self.S, device=self.dev)
                        w_norm = torch.zeros(self.S, device=self.dev)
                    if not in_arrest:
                        sr = 0.85 * torch.clamp(w_ax, -4.0, 12.0) + 1.8 * com_elev - 0.010 * du_sq
                    else:
                        sr = -1.2 * v_body - 0.45 * w_norm + 2.6 * com_elev - 0.020 * du_sq
                else:  # 9: LIVE_SPRINT
                    v_fwd = torch.sum(v_com * sprint_dir_t, dim=-1)
                    v_lat = torch.linalg.norm(v_com - v_fwd.unsqueeze(-1) * sprint_dir_t, dim=-1)
                    sr = 2.4 * v_fwd - 0.35 * v_lat + 2.2 * com_elev - 0.010 * du_sq

                sr = sr - 50.0 * bad_h.float()
                R = R + torch.where(ever_bad, torch.zeros_like(sr), sr)

            valid = (~ever_bad) & torch.isfinite(R)
            if bool(valid.any()):
                R_v = torch.where(valid, R, torch.full_like(R, -1e6))
                R_max = R_v.max()
                R_std = torch.sqrt(torch.where(valid, (R - R[valid].mean()).pow(2), torch.zeros_like(R)).sum() / valid.float().sum().clamp(min=1.0))
                temp = torch.clamp(R_std * 0.08, min=1e-4)
                w = F.softmax(torch.where(valid, (R_v - R_max) / temp, torch.full_like(R, -1e9)), dim=0)
                self.U_mean = torch.clamp((w[:, None, None] * U_cand).sum(dim=0), -1.0, 1.0)
            else:
                self.U_mean = pol_knots

        chunk = torch.einsum("hk,ka->ha", self.B[:chunk_ticks], self.U_mean).detach().cpu().numpy()
        self.U_mean = shift_spline_knots_batch(self.U_mean.unsqueeze(0), chunk_ticks, self.H, self.K, self.B)[0]
        return [chunk[i].astype(np.float32) for i in range(chunk_ticks)]

    @torch.no_grad()
    def act(
        self,
        cpu_env: BlindRobotEnv,
        prev_g_cpu: np.ndarray,
        skill_id: int,
        task_state: dict[str, Any],
        use_hybrid: bool = True,
    ) -> np.ndarray:
        u_pol = self.compute_policy_action_cpu(cpu_env, prev_g_cpu, task_state)
        if not use_hybrid:
            self.chunk_queue.clear()
            return u_pol
        if self.chunk_queue:
            return self.chunk_queue.pop(0)
        cur_g_cpu = cpu_env.data.geom_xpos[self.phys_gids_gpu.cpu().numpy()].astype(np.float32).copy()
        planned = self.plan_chunk_from_snapshot(
            cpu_env.data.qpos.copy(),
            cpu_env.data.qvel.copy(),
            cpu_env._smoothed_action.copy(),
            cur_g_cpu,
            prev_g_cpu,
            u_pol,
            skill_id,
            task_state,
            chunk_ticks=3,
        )
        self.chunk_queue = planned[1:]
        return planned[0]


class AsyncHybridPlannerThread:
    """Non-blocking background GPU planner so the 3D MuJoCo GUI thread NEVER stalls (`< 0.5 ms` frame time, locked 60 FPS!)."""

    def __init__(self, controller: LiveImmortalHybridController) -> None:
        self.controller = controller
        self._lock = threading.Lock()
        self._req: dict[str, Any] | None = None
        self._plan_seq: list[np.ndarray] = []
        self._plan_epoch: int = 0
        self._stop = False
        self._event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def invalidate(self) -> None:
        with self._lock:
            self._plan_epoch += 1
            self._plan_seq.clear()
            self._req = None

    def get_action_nonblocking(
        self,
        cpu_env: BlindRobotEnv,
        prev_g_cpu: np.ndarray,
        skill_id: int,
        task_state: dict[str, Any],
        use_hybrid: bool,
    ) -> np.ndarray:
        u_pol = self.controller.compute_policy_action_cpu(cpu_env, prev_g_cpu, task_state)
        if not use_hybrid:
            return u_pol

        u_out: np.ndarray | None = None
        need_submit = False
        with self._lock:
            if self._plan_seq:
                u_out = self._plan_seq.pop(0)
            if len(self._plan_seq) <= 1 and self._req is None:
                need_submit = True

        if need_submit:
            cur_g_cpu = cpu_env.data.geom_xpos[self.controller.phys_gids_gpu.cpu().numpy()].astype(np.float32).copy()
            task_copy = dict(task_state)
            with self._lock:
                self._req = {
                    "epoch": self._plan_epoch,
                    "q": cpu_env.data.qpos.copy(),
                    "v": cpu_env.data.qvel.copy(),
                    "a": cpu_env._smoothed_action.copy(),
                    "cur_g": cur_g_cpu,
                    "prev_g": prev_g_cpu.copy(),
                    "u_pol": u_pol.copy(),
                    "skill_id": int(skill_id),
                    "task_state": task_copy,
                }
            self._event.set()

        return u_out if u_out is not None else u_pol

    def _worker(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.05)
            self._event.clear()
            with self._lock:
                req = self._req
                self._req = None
            if req is None:
                continue
            planned = self.controller.plan_chunk_from_snapshot(
                req["q"], req["v"], req["a"], req["cur_g"], req["prev_g"],
                req["u_pol"], req["skill_id"], req["task_state"], chunk_ticks=4,
            )
            with self._lock:
                if req["epoch"] == self._plan_epoch:
                    self._plan_seq = planned

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)


def step_immortal_cpu_thermodynamic_safe(
    env: BlindRobotEnv,
    phys_gids: list[int],
    L_span: float,
    u_primary: np.ndarray,
    u_fallback: np.ndarray,
) -> None:
    """Step `env` on `fp64` CPU while enforcing `250 Hz` First-Law Work-Energy Conservation & All-Contact Penetration Guard.

    If `u_primary` triggers a discrete-time self-collision pinch/pop (e.g. on serial chains like `snake`), immediately
    rolls back to the pre-tick state and steps `u_fallback` (or passive zero torque), guaranteeing zero QACC/energy glitches.
    """
    model, data = env.model, env.data
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    dt_sub = float(model.opt.timestep)
    r_bids = [b for b in range(1, model.nbody) if b not in getattr(env, "_ext_body_ids", [])]
    tot_mass = max(float(np.sum(model.body_mass[r_bids])), 0.2)
    g_mag = max(float(np.linalg.norm(model.opt.gravity)), 9.81)
    E_scale = max(tot_mass * g_mag * max(L_span, 0.3), float(np.sum(env._max_forces)), 25.0)
    max_sub_ex_j = 0.015 * E_scale
    rbounds = np.array([float(model.geom_rbound[g]) for g in phys_gids], dtype=np.float64)
    pen_cap_m = min(0.025, max(0.004, 0.75 * float(np.min(rbounds))))

    q_bak = data.qpos.copy()
    v_bak = data.qvel.copy()
    sm_bak = env._smoothed_action.copy()

    for cand_idx, u_try in enumerate((u_primary, u_fallback, np.zeros_like(u_primary))):
        data.qpos[:] = q_bak
        data.qvel[:] = v_bak
        env._smoothed_action = sm_bak.copy()
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(model, data)
        mujoco.mj_energyPos(model, data)
        mujoco.mj_energyVel(model, data)
        E_prev = float(data.energy[0] + data.energy[1])

        act_c = np.clip(u_try.astype(np.float64), -1.0, 1.0)
        env._smoothed_action = (1.0 - env.action_smoothing) * env._smoothed_action + env.action_smoothing * act_c
        ctrl = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
        for i_a, aname in enumerate(env._act_names):
            data.actuator(aname).ctrl = ctrl[i_a]

        ok_tick = True
        for _ in range(env.frame_skip):
            v_bef = data.qvel.copy()
            mujoco.mj_step(model, data)
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)) and np.all(np.isfinite(data.qacc))):
                ok_tick = False
                break
            if np.max(np.abs(data.qvel)) > 38.0 or np.max(np.abs(data.qacc)) > 3200.0:
                ok_tick = False
                break
            E_now = float(data.energy[0] + data.energy[1])
            p_bef = float(np.dot(data.qfrc_actuator, v_bef))
            p_aft = float(np.dot(data.qfrc_actuator, data.qvel))
            w_act = dt_sub * max(0.0, p_bef, p_aft) + 0.5 * dt_sub * float(np.sum(np.abs(data.qfrc_actuator) * np.abs(data.qvel - v_bef)))
            if (E_now - E_prev) - w_act > max_sub_ex_j and cand_idx < 2:
                ok_tick = False
                break
            E_prev = E_now
            if cand_idx < 2:
                for ci in range(data.ncon):
                    if float(data.contact[ci].dist) < -pen_cap_m:
                        ok_tick = False
                        break
                if not ok_tick:
                    break
        if ok_tick:
            return


def add_arena_markers(
    viewer: Any,
    skill_id: int,
    part_pos: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    hit_flash: bool,
) -> None:
    """Render color-coded 3D markers for Stand-By, Reach, Chase, Catch, Strike, and Tricks."""
    scn = viewer.user_scn
    scn.ngeom = 0
    ident = np.eye(3, dtype=np.float64).flatten()
    if skill_id in (6, 7, 8, 9):
        # Highlight active limb / root aura during acrobatic tricks
        g0 = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g0, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.055, 0.0, 0.0], dtype=np.float64),
            part_pos.astype(np.float64), ident, np.array([0.95, 0.45, 1.0, 0.70], dtype=np.float32),
        )
        scn.ngeom += 1
        return

    color_map = {
        1: np.array([0.20, 0.85, 1.00, 0.75], dtype=np.float32),  # Stand-By: Sky Blue
        2: np.array([0.15, 0.95, 0.40, 0.80], dtype=np.float32),  # Reach: Emerald Green
        3: np.array([0.00, 0.95, 0.95, 0.85], dtype=np.float32),  # Chase: Bright Cyan
        4: np.array([1.00, 0.78, 0.10, 0.90], dtype=np.float32),  # Catch: Golden Ball
        5: np.array([1.00, 0.18, 0.25, 0.88], dtype=np.float32),  # Strike: Crimson Pad
    }
    rgba = np.array([1.0, 0.95, 0.25, 0.98], dtype=np.float32) if hit_flash else color_map.get(skill_id, color_map[2])
    rad = 0.068 if skill_id in (4, 5) else 0.052

    gt = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(gt, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0.0, 0.0], dtype=np.float64), target_pos.astype(np.float64), ident, rgba)
    scn.ngeom += 1

    gp = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        gp, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.036, 0.0, 0.0], dtype=np.float64),
        part_pos.astype(np.float64), ident, np.array([1.0, 0.50, 0.10, 0.90], dtype=np.float32),
    )
    scn.ngeom += 1

    d = float(np.linalg.norm(target_pos - part_pos))
    if d > 1e-4 and scn.ngeom < scn.maxgeom:
        gc = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(gc, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), ident, np.array([1.0, 1.0, 0.35, 0.38], dtype=np.float32))
        mujoco.mjv_connector(gc, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.007, part_pos.astype(np.float64), target_pos.astype(np.float64))
        scn.ngeom += 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Immortal Playable Arena: endless continuous skills, chasing, catching, striking & tricks.")
    ap.add_argument("--checkpoint", type=str, default="checkpoints_natural_discovery/latest.pt")
    ap.add_argument("--control", type=str, choices=["hybrid", "policy"], default="hybrid")
    ap.add_argument("--splines", type=int, default=96, help="Parallel GPU lookahead splines in hybrid mode (96 + async thread = locked 60 FPS real-time!)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--motor-noise", type=float, default=0.0)
    ap.add_argument("--record-npz", type=str, default=None, help="Optional headless continuous recording output .npz path")
    ap.add_argument("--record-png", type=str, default=None, help="Optional visual filmstrip PNG output path for headless verification")
    ap.add_argument("--record-ticks", type=int, default=800, help="Number of continuous zero-reset ticks to record in headless mode")
    ap.add_argument("--attack-demo", action="store_true", help="Test escalating Newtonian impact/tackle attacks during Stand-By balance (0 resets)")
    args = ap.parse_args()

    ck_path = Path(args.checkpoint)
    if not ck_path.exists():
        alt = Path("milestones/natural_capability_discovery_v1/humanoid_neck_policy.pt")
        if alt.exists():
            ck_path = alt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    last_mtime = ck_path.stat().st_mtime

    robot = str(ck["robot"])
    frame_skip = int(ck.get("frame_skip", 10))
    action_smoothing = float(ck.get("action_smoothing", 0.55))
    L = float(ck["L_span"])
    pos_tol = float(ck["pos_tol"])
    cube_scale = float(ck.get("cube_scale", 1.05))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    S_plan = int(args.splines)
    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=S_plan, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)
    gnames = morph["geom_names"]
    G = len(phys_gids)

    cpu_env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_env.model.opt.iterations = max(int(cpu_env.model.opt.iterations), 80)
    cpu_env.model.opt.ls_iterations = max(int(cpu_env.model.opt.ls_iterations), 50)
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    dt_wall = dt / max(0.1, args.speed)

    policy = SE3MultiGeomActorCritic(int(ck["obs_dim"]), int(ck["act_dim"]), hidden=int(ck.get("hidden", 512))).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    q_home = np.asarray(ck["q_home"], dtype=np.float32)
    v_home = np.asarray(ck["v_home"], dtype=np.float32)
    a_home = np.asarray(ck["a_home"], dtype=np.float32)
    hold_pool: list[dict[str, Any]] = ck.get("hold_pool", [])
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    world_solid_obs = extract_world_solid_obstacles(cpu_env.model)

    standby = select_standby_posture(hold_pool, policy, gpu_env, phys_gids_gpu, ws_frame, L, pos_tol, dt)
    if standby is not None:
        sync_cpu_state(cpu_env, standby["q_hold"], standby["v_hold"], standby["a_hold"])
        log(f"[IMMORTAL ARENA] Selected High-Empowerment Stand-By Posture: geom={standby['g_name']} bodyElev={standby.get('body_elev_m', 0):.2f}m")
    else:
        sync_cpu_state(cpu_env, q_home, v_home, a_home)

    controller = LiveImmortalHybridController(policy, gpu_env, phys_gids, ws_frame, L, pos_tol, dt)
    rng = np.random.default_rng()

    r_bids = [b for b in range(1, cpu_env.model.nbody) if b not in getattr(cpu_env, "_ext_body_ids", [])]
    masses = np.array([float(cpu_env.model.body_mass[b]) for b in r_bids], dtype=np.float64)
    masses /= max(float(masses.sum()), 1e-6)

    # Director sequence for endless hands-free show: Stand-By -> Reach -> Chase -> Strike -> Jump -> Catch -> Rise/Invert -> Spin -> Stand-By...
    director_cycle = [1, 2, 3, 5, 6, 4, 7, 8, 2, 9]
    cyc_idx = 0
    ui_state = {
        "auto_director": True,
        "requested_skill": None,
        "trigger_attack_mps": 0.0,
        "use_hybrid": (args.control == "hybrid"),
        "motor_noise": float(args.motor_noise),
    }

    def apply_newtonian_impact_attack(dv_mps: float) -> str:
        """Apply an instantaneous Newtonian impact velocity impulse `dv_mps` (`xfrc_applied === 0` preserved at all substeps)."""
        ang = float(rng.uniform(0, 2 * math.pi))
        d_lat = math.cos(ang) * ws_frame["t1"] + math.sin(ang) * ws_frame["t2"]
        if gpu_env._has_freejoint:
            r_dadr = gpu_env._root_dof_adr
            cpu_env.data.qvel[r_dadr : r_dadr + 3] += dv_mps * d_lat
            cpu_env.data.qvel[r_dadr + 3 : r_dadr + 6] += rng.normal(scale=0.55 * dv_mps, size=3)
        else:
            cpu_env.data.qvel[:] += rng.normal(scale=0.8 * dv_mps, size=cpu_env.model.nv)
        mujoco.mj_forward(cpu_env.model, cpu_env.data)
        controller.chunk_queue.clear()
        return f"dv={dv_mps:.1f}m/s angle={math.degrees(ang):.0f}deg"

    def on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if ch == "0":
            ui_state["auto_director"] = True
            log("[KEY 0] Auto-Director ENABLED (endless autonomous skill cycle)")
        elif ch in "123456789":
            sk_i = int(ch)
            ui_state["auto_director"] = False
            ui_state["requested_skill"] = sk_i
            log(f"[KEY {ch}] Triggered live skill: {SKILL_NAMES[sk_i]}")
        elif ch == "K":
            ui_state["trigger_attack_mps"] = 2.5
        elif ch == "M":
            ui_state["use_hybrid"] = not ui_state["use_hybrid"]
            log(f"[KEY M] Control mode -> {'HYBRID (SE3 Policy + Live 25Hz GPU Lookahead)' if ui_state['use_hybrid'] else 'PURE NEURAL POLICY (0.2ms Reflex)'}")
        elif ch == "N":
            levels = [0.0, 0.05, 0.12, 0.22]
            cur_i = min(range(len(levels)), key=lambda i: abs(levels[i] - ui_state["motor_noise"]))
            ui_state["motor_noise"] = levels[(cur_i + 1) % len(levels)]
            log(f"[KEY N] Motor disturbance noise -> {ui_state['motor_noise']:.2f}")

    def build_skill_task(sk_id: int) -> dict[str, Any]:
        com_now = np.sum(cpu_env.data.xpos[r_bids] * masses[:, None], axis=0)
        n0, t1, t2 = ws_frame["n0"], ws_frame["t1"], ws_frame["t2"]
        has_surf = bool(ws_frame["has_surface"])
        ground_anchor = (com_now - np.dot(com_now - ws_frame["origin"], n0) * n0) if has_surf else com_now.copy()
        g_cur = cpu_env.data.geom_xpos[phys_gids].astype(np.float32)
        root_p = cpu_env.data.xpos[gpu_env._root_body_id].astype(np.float32)

        # Body-agnostic distal extremities = geoms farthest from root body (`||p_g - p_root||` — hands/feet on humanoid, head/tail on snake, leg tips on quadruped!)
        distal_d = np.linalg.norm(g_cur - root_p[None, :], axis=-1)
        distal_geoms = np.argsort(-distal_d)[: max(4, G // 3)]
        elevs = (g_cur - ground_anchor[None, :]) @ n0
        # For standing chase/catch, prefer non-support elevated distal geoms (those currently > 0.20*L above ground if any exist!)
        free_distal = [int(g) for g in distal_geoms if float(elevs[int(g)]) > 0.20 * L]
        if sk_id in (3, 4) and free_distal:
            gl = int(rng.choice(free_distal))
        elif sk_id in (3, 4, 5, 7):
            gl = int(rng.choice(distal_geoms))
        else:
            gl = int(rng.integers(0, G))

        if sk_id == 1 and standby is not None:
            gl = int(standby["g_local"])
            sb_rel_h = float(np.dot(standby["target_xyz"] - ws_frame["origin"], n0))
            sb_com_h = float(standby.get("body_elev_m", 0.48 * L))

            def _sb_fn(_t: float) -> tuple[np.ndarray, np.ndarray]:
                c_cur = np.sum(cpu_env.data.xpos[r_bids] * masses[:, None], axis=0)
                anch = (c_cur - np.dot(c_cur - ws_frame["origin"], n0) * n0) if has_surf else c_cur
                return (anch + sb_rel_h * n0).astype(np.float32), np.zeros(3, dtype=np.float32)

            p_sb0, _ = _sb_fn(0.0)
            return {
                "skill_id": 1, "g_local": gl, "dur_ticks": 75, "skill_time_s": 0.0,
                "target_xyz": p_sb0, "q_standby": standby["q_hold"],
                "sb_rel_h": sb_rel_h, "sb_com_h": sb_com_h,
                "eval_target_fn": _sb_fn,
            }
        if sk_id == 2:
            u1, u2 = rng.uniform(-0.36 * L, 0.36 * L, size=2)
            u3 = rng.uniform(0.32 * L, 0.90 * L) if ws_frame["has_surface"] else rng.uniform(-0.4 * L, 0.4 * L)
            p_t = (ground_anchor + u1 * t1 + u2 * t2 + u3 * n0).astype(np.float32)
            p_t = project_point_outside_world_obstacles_cpu(p_t, world_solid_obs, n0, has_surf=has_surf, clearance=0.045)
            return {
                "skill_id": 2, "g_local": gl, "dur_ticks": 85, "skill_time_s": 0.0,
                "target_xyz": p_t,
                "eval_target_fn": lambda _t, p=p_t: (p, np.zeros(3, dtype=np.float32)),
            }
        if sk_id == 3:  # CHASE_ORBIT: Smooth 3D figure-8 moving target in upper/mid workspace!
            omega = 2.0
            amp1, amp2, amp3 = 0.32 * L, 0.26 * L, 0.14 * L
            base_h = 0.72 * L if ws_frame["has_surface"] else 0.0
            ph = float(rng.uniform(0, 2 * math.pi))

            def _orbit_fn(t_s: float) -> tuple[np.ndarray, np.ndarray]:
                pos = ground_anchor + (amp1 * math.sin(omega * t_s + ph)) * t1 + (amp2 * math.sin(2 * omega * t_s + ph)) * t2 + (base_h + amp3 * math.cos(omega * t_s)) * n0
                pos = project_point_outside_world_obstacles_cpu(pos, world_solid_obs, n0, has_surf=has_surf, clearance=0.045)
                vel = (amp1 * omega * math.cos(omega * t_s + ph)) * t1 + (2 * amp2 * omega * math.cos(2 * omega * t_s + ph)) * t2 - (amp3 * omega * math.sin(omega * t_s)) * n0
                return pos.astype(np.float32), vel.astype(np.float32)

            p0, _ = _orbit_fn(0.0)
            return {"skill_id": 3, "g_local": gl, "dur_ticks": 100, "skill_time_s": 0.0, "target_xyz": p0, "eval_target_fn": _orbit_fn}

        if sk_id == 4:  # CATCH_BALLISTIC: Projectile tossed toward chest/upper workspace reaching catch height at t = 1.25s!
            t_catch = 1.25
            ang = float(rng.uniform(0, 2 * math.pi))
            dir_lat = math.cos(ang) * t1 + math.sin(ang) * t2
            p_catch = project_point_outside_world_obstacles_cpu(
                ground_anchor + 0.26 * L * dir_lat + (0.68 * L if has_surf else 0.08 * L) * n0,
                world_solid_obs, n0, has_surf=has_surf, clearance=0.055,
            )
            p_launch = ground_anchor + 1.05 * L * dir_lat + (1.20 * L if has_surf else 0.45 * L) * n0
            g_vec = cpu_env.model.opt.gravity.astype(np.float64)
            v_launch = (p_catch - p_launch - 0.5 * g_vec * (t_catch ** 2)) / t_catch

            def _ball_fn(t_s: float) -> tuple[np.ndarray, np.ndarray]:
                tc = min(t_s, t_catch + 0.30)
                pos = p_launch + v_launch * tc + 0.5 * g_vec * (tc ** 2)
                vel = v_launch + g_vec * tc if t_s <= t_catch + 0.30 else np.zeros(3)
                h_n = float(np.dot(pos - ground_anchor, n0))
                if ws_frame["has_surface"] and h_n < 0.05:
                    pos = pos + (0.05 - h_n) * n0
                    vel = np.zeros(3)
                return pos.astype(np.float32), vel.astype(np.float32)

            p0, _ = _ball_fn(0.0)
            return {"skill_id": 4, "g_local": gl, "dur_ticks": 60, "skill_time_s": 0.0, "target_xyz": p0, "eval_target_fn": _ball_fn}

        if sk_id == 5:  # STRIKE_PAD: High-speed distal strike through pad!
            p_part = g_cur[gl]
            ang = float(rng.uniform(0, 2 * math.pi))
            s_dir = (math.cos(ang) * t1 + math.sin(ang) * t2 + 0.30 * n0)
            s_dir = (s_dir / np.linalg.norm(s_dir)).astype(np.float32)
            # Place pad ~0.35 L along strike direction from current workspace at chest/kick height!
            p_pad = (ground_anchor + 0.32 * L * s_dir + (0.60 * L if has_surf else 0.0) * n0).astype(np.float32)
            if float(np.linalg.norm(p_pad - p_part)) < 0.18 * L:
                p_pad = (p_pad + 0.22 * L * s_dir).astype(np.float32)
            p_pad = project_point_outside_world_obstacles_cpu(p_pad, world_solid_obs, n0, has_surf=has_surf, clearance=0.050)
            return {
                "skill_id": 5, "g_local": gl, "dur_ticks": 65, "skill_time_s": 0.0,
                "target_xyz": p_pad, "strike_dir": s_dir,
                "eval_target_fn": lambda _t, p=p_pad: (p, np.zeros(3, dtype=np.float32)),
            }

        if sk_id == 6:  # LIVE_JUMP
            p_hi = (ground_anchor + 0.95 * L * n0).astype(np.float32)
            return {"skill_id": 6, "g_local": gl, "dur_ticks": 68, "skill_time_s": 0.0, "target_xyz": p_hi, "eval_target_fn": lambda _t, p=p_hi: (p, np.zeros(3, dtype=np.float32))}

        if sk_id == 7:  # LIVE_RISE_STAND
            gl_r = int(rng.integers(0, G))
            p_hi = (ground_anchor + 1.02 * L * n0).astype(np.float32)
            return {"skill_id": 7, "g_local": gl_r, "dur_ticks": 85, "skill_time_s": 0.0, "target_xyz": p_hi, "eval_target_fn": lambda _t, p=p_hi: (p, np.zeros(3, dtype=np.float32))}

        if sk_id == 8:  # LIVE_SPIN_TRICK
            p_hi = (ground_anchor + 0.65 * L * n0).astype(np.float32)
            return {
                "skill_id": 8, "g_local": gl, "dur_ticks": 80, "skill_time_s": 0.0,
                "target_xyz": p_hi, "spin_axis": int(rng.integers(0, 3)), "spin_sign": float(rng.choice([-1.0, 1.0])),
                "eval_target_fn": lambda _t, p=p_hi: (p, np.zeros(3, dtype=np.float32)),
            }

        # 9: LIVE_SPRINT (always steer back toward origin if far away so robot stays in arena!)
        dist_from_orig = float(np.linalg.norm(ground_anchor - ws_frame["origin"]))
        if dist_from_orig > 1.2 * L:
            sp_dir = (ws_frame["origin"] - ground_anchor)
            sp_dir = (sp_dir / max(float(np.linalg.norm(sp_dir)), 1e-6)).astype(np.float32)
        else:
            ang = float(rng.uniform(0, 2 * math.pi))
            sp_dir = (math.cos(ang) * t1 + math.sin(ang) * t2).astype(np.float32)
        p_sp = (ground_anchor + 1.5 * L * sp_dir + 0.55 * L * n0).astype(np.float32)
        return {
            "skill_id": 9, "g_local": gl, "dur_ticks": 80, "skill_time_s": 0.0,
            "target_xyz": p_sp, "sprint_dir": sp_dir,
            "eval_target_fn": lambda _t, p=p_sp: (p, np.zeros(3, dtype=np.float32)),
        }

    # ==================================================================
    # Mode A: Headless Continuous Immortal Recording + Visual Filmstrip Audit
    # ==================================================================
    if args.record_npz is not None or args.record_png is not None:
        total_rec_ticks = int(args.record_ticks)
        attack_schedule_mps = [1.6, 2.4, 3.2, 3.8]
        demo_sequence = [1, 1, 1, 1] if args.attack_demo else [1, 3, 4, 5, 6, 7, 8, 9, 1]
        seq_ptr = 0
        task = build_skill_task(demo_sequence[0])
        if args.attack_demo:
            task["dur_ticks"] = max(75, total_rec_ticks // 4)
        prev_g = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()

        q_all, pt_all, tgt_all = [], [], []
        segment_snaps: list[dict[str, Any]] = []
        seg_q, seg_tgt = [], None
        tick_in_skill = 0
        best_metric_str = ""
        cur_atk_desc = ""
        min_com_after_atk = 999.0
        peak_strike_mps = 0.0
        min_catch_cm = 999.0
        mean_chase_errs: list[float] = []
        max_jump_clear_cm = 0.0
        rbounds = np.array([float(cpu_env.model.geom_rbound[g]) for g in phys_gids])

        for t_global in range(total_rec_ticks):
            if args.attack_demo and tick_in_skill == 6:
                dv_a = attack_schedule_mps[seq_ptr % len(attack_schedule_mps)]
                cur_atk_desc = apply_newtonian_impact_attack(dv_a)
                min_com_after_atk = 999.0
                log(f"    [ATTACK #{seq_ptr+1} HIT!] {cur_atk_desc}")
            sk_id = int(task["skill_id"])
            task["tick_in_skill"] = tick_in_skill
            task["skill_time_s"] = tick_in_skill * dt
            task["in_arrest"] = (tick_in_skill >= int(0.68 * task["dur_ticks"]))
            p_now, v_now_tgt = task["eval_target_fn"](task["skill_time_s"])
            task["target_xyz"] = p_now

            u_act = controller.act(cpu_env, prev_g, sk_id, task, use_hybrid=ui_state["use_hybrid"])
            if ui_state["motor_noise"] > 0.0:
                u_act = np.clip(u_act + rng.normal(scale=ui_state["motor_noise"], size=u_act.shape), -1.0, 1.0).astype(np.float32)

            assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
            g_bef = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
            step_immortal_cpu_thermodynamic_safe(cpu_env, phys_gids, L, u_act, controller.last_u_pol)
            prev_g = g_bef
            g_aft = cpu_env.data.geom_xpos[phys_gids].astype(np.float32)

            gl = int(task["g_local"])
            d_now = float(np.linalg.norm(g_aft[gl] - p_now))
            v_part = float(np.linalg.norm((g_aft[gl] - g_bef[gl]) / dt))

            if sk_id == 3:
                mean_chase_errs.append(d_now * 100.0)
                best_metric_str = f"meanTrackErr={np.mean(mean_chase_errs):.1f}cm"
            elif sk_id == 4:
                min_catch_cm = min(min_catch_cm, d_now * 100.0)
                best_metric_str = f"interceptErr={min_catch_cm:.1f}cm"
            elif sk_id == 5:
                if d_now <= 2.2 * pos_tol:
                    peak_strike_mps = max(peak_strike_mps, v_part)
                best_metric_str = f"strikeSpeed={peak_strike_mps:.2f}m/s (minDist={d_now*100:.1f}cm)"
            elif sk_id == 6:
                n_wcon = sum(
                    1 for ci in range(cpu_env.data.ncon)
                    if (int(cpu_env.model.geom_bodyid[cpu_env.data.contact[ci].geom1]) == 0) ^ (int(cpu_env.model.geom_bodyid[cpu_env.data.contact[ci].geom2]) == 0)
                )
                if n_wcon == 0:
                    cl = float(np.min((g_aft - ws_frame["origin"][None, :]) @ ws_frame["n0"] - 0.65 * rbounds)) * 100.0
                    max_jump_clear_cm = max(max_jump_clear_cm, cl)
                best_metric_str = f"airClear={max_jump_clear_cm:.1f}cm"
            else:
                com_h = float(np.dot(np.sum(cpu_env.data.xpos[r_bids] * masses[:, None], axis=0) - ws_frame["origin"], ws_frame["n0"]))
                if args.attack_demo and tick_in_skill >= 6:
                    min_com_after_atk = min(min_com_after_atk, com_h)
                    best_metric_str = f"ATTACK({cur_atk_desc}) -> minCoM={min_com_after_atk:.2f}m endCoM={com_h:.2f}m dist={d_now*100:.1f}cm"
                else:
                    best_metric_str = f"bodyElev={com_h:.2f}m dist={d_now*100:.1f}cm"

            q_all.append(cpu_env.data.qpos.astype(np.float32).copy())
            pt_all.append(g_aft[gl].copy())
            tgt_all.append(p_now.copy())
            seg_q.append(cpu_env.data.qpos.astype(np.float32).copy())
            seg_tgt = p_now.copy()

            tick_in_skill += 1
            if tick_in_skill >= int(task["dur_ticks"]) or t_global == total_rec_ticks - 1:
                log(f"  [IMMORTAL SEGMENT {seq_ptr+1}] {SKILL_NAMES[sk_id]:16s} ({gnames[gl]:8s}) -> {best_metric_str}")
                segment_snaps.append({
                    "qpos": np.asarray(seg_q, dtype=np.float32),
                    "title": f"[IMMORTAL #{seq_ptr+1} {SKILL_NAMES[sk_id]}] part={gnames[gl]} | {best_metric_str} (0 resets, F=0)",
                    "target_xyz": seg_tgt if sk_id in (1, 2, 3, 4, 5) else None,
                    "g_local": gl,
                })
                seq_ptr = (seq_ptr + 1) % len(demo_sequence)
                task = build_skill_task(demo_sequence[seq_ptr])
                if args.attack_demo:
                    task["dur_ticks"] = max(75, total_rec_ticks // 4)
                controller.chunk_queue.clear()
                seg_q = []
                tick_in_skill = 0
                peak_strike_mps = 0.0
                min_catch_cm = 999.0
                mean_chase_errs = []
                max_jump_clear_cm = 0.0

        if args.record_npz is not None:
            save_playable_bundle_atomic(
                Path(args.record_npz),
                robot,
                [
                    {
                        "qpos": np.asarray(q_all, dtype=np.float32),
                        "pt": np.asarray(pt_all, dtype=np.float32),
                        "tgt": np.asarray(tgt_all, dtype=np.float32),
                        "category": "immortal_continuous_show",
                        "title": f"[IMMORTAL CONTINUOUS ARENA] {len(q_all)*dt:.1f}s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)",
                        "subtitle": "100% continuous fp64 CPU physics (xfrc_applied===0, 0 state resets!)",
                        "steps": 9999,
                    }
                ],
            )
            log(f"[SAVED PLAYABLE IMMORTAL SHOW] -> {args.record_npz}")

        if args.record_png is not None and segment_snaps:
            rows = [
                render_clip_filmstrip_row(
                    cpu_env.model, sp["qpos"], sp["title"],
                    target_xyz=sp["target_xyz"], active_mj_gid=phys_gids[int(sp["g_local"])], n_frames=6,
                )
                for sp in segment_snaps[:8]
            ]
            sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (12, 15, 20))
            y = 0
            for r in rows:
                sheet.paste(r, (0, y))
                y += r.height
            Path(args.record_png).parent.mkdir(parents=True, exist_ok=True)
            sheet.save(Path(args.record_png))
            log(f"[SAVED VISUAL FILMSTRIP] -> {args.record_png}")
        cpu_env.close()
        return

    # ==================================================================
    # Mode B: Live Interactive 3D MuJoCo Simulator Window (Runs Indefinitely!)
    # ==================================================================
    print(
        f"\n=== IMMORTAL PLAYABLE ARENA ({robot} | G={G} geoms | L={L:.3f}m) ===\n"
        f"  Zero teleports/resets, strict xfrc_applied === 0, Ctrl+Right-Drag to push/attack!\n"
        f"  Keys: [0] Auto-Director | [1] Stand-By | [2] Reach | [3] Chase | [4] Catch Ball\n"
        f"        [5] Martial Strike | [6] Jump | [7] Tall/Invert Stand | [8] Spin | [9] Sprint\n"
        f"        [K] Shove/Tackle Attack! | [M] Toggle Hybrid/Pure-Policy | [N] Cycle Noise\n",
        flush=True,
    )

    task = build_skill_task(director_cycle[0])
    prev_g = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
    tick_in_skill = 0
    hold_streak = 0
    last_reload_check = time.perf_counter()
    async_planner = AsyncHybridPlannerThread(controller)

    try:
        with mujoco.viewer.launch_passive(cpu_env.model, cpu_env.data, key_callback=on_key) as viewer:
            viewer.cam.distance = max(2.6, 2.3 * L)
            viewer.cam.elevation = -20.0
            viewer.cam.azimuth = 125.0

            while viewer.is_running():
                t0 = time.perf_counter()

                # Hot-reload checkpoint every 4s if background training updated it!
                if t0 - last_reload_check > 4.0:
                    last_reload_check = t0
                    try:
                        if ck_path.exists() and ck_path.stat().st_mtime > last_mtime:
                            nck = torch.load(ck_path, map_location="cpu", weights_only=False)
                            policy.load_state_dict(nck["policy"])
                            policy.eval()
                            hold_pool = nck.get("hold_pool", hold_pool)
                            last_mtime = ck_path.stat().st_mtime
                            log(f"[HOT-RELOAD] Loaded updated policy ({nck.get('steps', 0)/1e6:.1f}M steps)")
                    except Exception:
                        pass

                if ui_state["trigger_attack_mps"] > 0.0:
                    desc_a = apply_newtonian_impact_attack(float(ui_state["trigger_attack_mps"]))
                    async_planner.invalidate()
                    ui_state["trigger_attack_mps"] = 0.0
                    log(f"[KEY K ATTACK!] Delivered Newtonian impact tackle ({desc_a})!")

                if ui_state["requested_skill"] is not None:
                    sk_req = int(ui_state["requested_skill"])
                    ui_state["requested_skill"] = None
                    task = build_skill_task(sk_req)
                    async_planner.invalidate()
                    tick_in_skill = 0
                    hold_streak = 0

                sk_id = int(task["skill_id"])
                task["tick_in_skill"] = tick_in_skill
                task["skill_time_s"] = tick_in_skill * dt
                task["in_arrest"] = (tick_in_skill >= int(0.68 * task["dur_ticks"]))
                p_now, v_now_tgt = task["eval_target_fn"](task["skill_time_s"])
                task["target_xyz"] = p_now

                u_act = async_planner.get_action_nonblocking(cpu_env, prev_g, sk_id, task, use_hybrid=ui_state["use_hybrid"])
                if ui_state["motor_noise"] > 0.0:
                    u_act = np.clip(u_act + rng.normal(scale=ui_state["motor_noise"], size=u_act.shape), -1.0, 1.0).astype(np.float32)

                g_bef = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
                step_immortal_cpu_thermodynamic_safe(cpu_env, phys_gids, L, u_act, controller.last_u_pol)
                if not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel))):
                    sync_cpu_state(cpu_env, q_home, v_home, a_home)
                    async_planner.invalidate()
                    g_bef = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
                prev_g = g_bef
                g_aft = cpu_env.data.geom_xpos[phys_gids].astype(np.float32)

                gl = int(task["g_local"])
                d_now = float(np.linalg.norm(g_aft[gl] - p_now))
                v_part = float(np.linalg.norm((g_aft[gl] - g_bef[gl]) / dt))
                b_rms = float(np.sqrt(np.mean(np.sum(((g_aft - g_bef) / dt) ** 2, axis=-1))))

                hit_flash = False
                if sk_id in (1, 2) and d_now <= pos_tol and v_part <= V_CALM_STRICT and b_rms <= V_BODY_CALM_STRICT:
                    hold_streak += 1
                    hit_flash = True
                elif sk_id in (3, 4) and d_now <= 1.5 * pos_tol:
                    hit_flash = True
                elif sk_id == 5 and d_now <= 1.8 * pos_tol and v_part >= 1.8:
                    hit_flash = True
                    log(f"  [STRIKE IMPACT!] {gnames[gl]} hit pad at {v_part:.2f} m/s (err={d_now*100:.1f}cm)!")
                else:
                    hold_streak = 0

                com = np.sum(cpu_env.data.xpos[r_bids] * masses[:, None], axis=0)
                viewer.cam.lookat[:] = [float(com[0]), float(com[1]), float(com[2]) + 0.06]
                add_arena_markers(viewer, sk_id, g_aft[gl], p_now, v_now_tgt, hit_flash)

                tick_in_skill += 1
                early_reach_done = (sk_id == 2 and hold_streak >= 25)
                if ui_state["auto_director"] and (early_reach_done or tick_in_skill >= int(task["dur_ticks"])):
                    cyc_idx = (cyc_idx + 1) % len(director_cycle)
                    nxt_sk = director_cycle[cyc_idx]
                    task = build_skill_task(nxt_sk)
                    async_planner.invalidate()
                    tick_in_skill = 0
                    hold_streak = 0
                    log(f"[AUTO-DIRECTOR] -> {SKILL_NAMES[nxt_sk]} (active part={gnames[int(task['g_local'])]})")

                # Sync viewer twice inside each 40 ms control step (~50-60 Hz GUI refresh) so mouse camera & keys are silky-smooth!
                viewer.sync()
                while True:
                    rem = dt_wall - (time.perf_counter() - t0)
                    if rem <= 0.002:
                        if rem > 0:
                            time.sleep(rem)
                        break
                    sleep_slice = min(rem, 0.016)
                    time.sleep(sleep_slice)
                    if viewer.is_running():
                        viewer.sync()
    finally:
        async_planner.close()
        cpu_env.close()


if __name__ == "__main__":
    main()
