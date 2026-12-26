"""Combinatorial Extreme Trick Discovery + Natural Stand-By Empowerment Hierarchy (`discover_combinatorial_and_empowerment.py`).

1. Combinatorial Multi-Axis Extreme & Dynamic Interaction Discovery (`xfrc_applied === 0`, 250Hz Thermodynamic Work-Energy Verified):
   - `HIGH_WHILE_SPIN`       : Standing pirouettes & spinning vertical headstands (`High + <w_world, n0> + Upright Arrest`)
   - `AERIAL_FLIP_CARTWHEEL` : Handsprings, cartwheels, front/back flips (`Air/High + <w_world, t_k> + Controlled Landing`)
   - `FAST_WHILE_SPIN`       : Parkour rolling vaults & corkscrew sprints (`Fast Travel + Multi-Axis Spin`)
   - `FAST_WHILE_HIGH_BOUND` : Upright running bounds & hurdling leaps (`Fast Travel + High CoM + Airborne Phases`)
   - `MARTIAL_ARTS_STRIKE`   : High-velocity (`3-8 m/s`) distal kick/punch through 3D pad + balanced recovery
   - `BALLISTIC_CATCH`       : Mid-air intercept of incoming 3D ballistic projectile + balanced post-catch hold
   - `STRANGE_EXOTIC_FREEZE` : Coordinate-free morphological novelty (farthest from existing posture archive) + narrow-contact freeze

2. Natural Discovery of Empowerment & Stand-By Positions Across Physical Regimes (Pain, Fatigue, Noise & Shaking):
   - Evaluates every balanced posture `s_i` in `posture_bank` as a candidate "Stand-By / Ready Position" before an unknown
     upcoming task arrives (`K = 48` random 3D reach, dodge, and survival tasks).
   - Computes Multi-Task Reachability, 3D Reachable Outcome Entropy (Empowerment `0.5 * log det Cov(S_T | s_i)`),
     Universal Biological Pain (`contact overload + joint-stop ligament overload`), and Torque Fatigue (`mean(u^2)`) across:
       * Regime I   (Calm Precision)       : `noise = 0.00, shake = 0.00 W, pain_w = 0.00, fatigue_w = 0.00`
       * Regime II  (Biological Athletic)  : `noise = 0.08, shake = 0.12 W, pain_w = 0.35, fatigue_w = 0.30`
       * Regime III (Violent Storm/Attack) : `noise = 0.28, shake = 0.45 W, pain_w = 0.65, fatigue_w = 0.40`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import warp as wp

from atlas_5k_core import make_spline_basis, measure_body_scale
from blind_env import BlindRobotEnv
from general_hang_rl_core import (
    SE3MultiGeomActorCritic,
    V_BODY_CALM_STRICT,
    V_CALM_STRICT,
    build_se3_multigeom_obs_gpu,
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from hang_mpc_core import fast_plan_step_unassisted
from natural_discovery_engine import (
    atomic_torch_save,
    compute_posture_diversity_weights,
    render_clip_filmstrip_row,
    verify_physical_trajectory_cpu,
)
from non_ml_atlas_core import shift_spline_knots_batch
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


COMB_PIROUETTE = 0
COMB_FLIP_CARTWHEEL = 1
COMB_FAST_SPIN = 2
COMB_FAST_HIGH_BOUND = 3
COMB_MARTIAL_STRIKE = 4
COMB_BALLISTIC_CATCH = 5
COMB_STRANGE_FREEZE = 6
COMB_STANDING_PIROUETTE = 7


def quat_rotate_vec_gpu(q_wxyz: torch.Tensor, v_xyz: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector `v_xyz (N, 3)` by unit quaternion `q_wxyz (N, 4)`."""
    w = q_wxyz[:, 0:1]
    u = q_wxyz[:, 1:4]
    uv = torch.cross(u, v_xyz, dim=-1)
    uuv = torch.cross(u, uv, dim=-1)
    return v_xyz + 2.0 * (w * uv + uuv)


@torch.no_grad()
def run_combinatorial_extreme_wave(
    gpu_env: UniversalMjWarpEnv,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    scale: Any,
    archive_rel_feats_gpu: torch.Tensor,  # (M_arch, 3*G) normalized root-relative geom vectors for `STRANGE` novelty!
    probes: list[dict[str, Any]],
    S: int = 512,
    H: int = 26,
    K: int = 7,
    total_ticks: int = 104,
    seed: int = 707,
) -> list[dict[str, Any]]:
    """Run 100% unassisted (`xfrc_applied === 0`) GPU Dial-MPC across `M = N // S` combinatorial extreme probes."""
    if not probes:
        return []
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    M = N_tot // S
    probes = probes[:M]
    B_cur = len(probes)
    dt = float(scale.dt)
    L = float(scale.L_span)
    pos_tol = float(scale.pos_tol)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim

    wp.to_torch(gpu_env.mjw_data.xfrc_applied).zero_()
    torch.manual_seed(seed)
    B = make_spline_basis(H, K, dev)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)
    ar_n = torch.arange(N_tot, dtype=torch.long, device=dev)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=dev)
    G = len(phys_gids)
    rbounds_gpu = torch.tensor([float(gpu_env.model.geom_rbound[g]) for g in phys_gids], dtype=torch.float32, device=dev)

    r_bids_list = [b for b in range(1, gpu_env.model.nbody) if b not in gpu_env._ext_body_ids]
    r_bids_gpu = torch.tensor(r_bids_list, dtype=torch.long, device=dev)
    masses_np = np.array([float(gpu_env.model.body_mass[b]) for b in r_bids_list], dtype=np.float32)
    masses_np /= max(float(masses_np.sum()), 1e-6)
    masses_gpu = torch.as_tensor(masses_np, device=dev).view(1, -1, 1)

    n0_t = torch.as_tensor(ws_frame["n0"], dtype=torch.float32, device=dev)
    orig_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=dev)
    has_fj = gpu_env._has_freejoint
    r_dadr = gpu_env._root_dof_adr if has_fj else 0
    root_bid = gpu_env._root_body_id
    g_eff_gpu = max(float(np.linalg.norm(gpu_env.model.opt.gravity)), 9.81)

    cpu_envs = [
        BlindRobotEnv(
            robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
            action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(B_cur)
    ]
    cpu_ver = BlindRobotEnv(
        robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
        action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )

    mode_m = np.zeros((M,), dtype=np.int64)
    gl_m = np.zeros((M,), dtype=np.int64)
    dir_m = np.zeros((M, 3), dtype=np.float32)
    waxis_m = np.zeros((M, 3), dtype=np.float32)
    p0_ball_m = np.zeros((M, 3), dtype=np.float32)
    v0_ball_m = np.zeros((M, 3), dtype=np.float32)
    pad_m = np.zeros((M, 3), dtype=np.float32)

    for m in range(B_cur):
        pr = probes[m]
        mode_m[m] = int(pr["mode"])
        gl_m[m] = int(pr["g_local"])
        dir_m[m] = pr["dir_vec"]
        waxis_m[m] = pr["world_spin_axis"]
        p0_ball_m[m] = pr.get("ball_p0", np.zeros(3, dtype=np.float32))
        v0_ball_m[m] = pr.get("ball_v0", np.zeros(3, dtype=np.float32))
        pad_m[m] = pr.get("pad_xyz", np.zeros(3, dtype=np.float32))
        ce = cpu_envs[m]
        ce.reset(seed=0)
        sync_cpu_state(ce, pr["q"], pr["v"], pr["a"])
    for m in range(B_cur, M):
        dir_m[m] = probes[0]["dir_vec"]
        waxis_m[m] = probes[0]["world_spin_axis"]

    mode_w = torch.as_tensor(mode_m, device=dev).repeat_interleave(S)
    gl_w = torch.as_tensor(gl_m, device=dev).repeat_interleave(S)
    dir_w = torch.as_tensor(dir_m, device=dev).repeat_interleave(S, dim=0)
    waxis_w = torch.as_tensor(waxis_m, device=dev).repeat_interleave(S, dim=0)
    p0_ball_w = torch.as_tensor(p0_ball_m, device=dev).repeat_interleave(S, dim=0)
    v0_ball_w = torch.as_tensor(v0_ball_m, device=dev).repeat_interleave(S, dim=0)
    pad_w = torch.as_tensor(pad_m, device=dev).repeat_interleave(S, dim=0)
    grav_t = torch.as_tensor(gpu_env.model.opt.gravity.astype(np.float32), device=dev).unsqueeze(0)

    U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
    u_hist: list[list[np.ndarray]] = [[] for _ in range(B_cur)]
    geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
    v_com_cap = 5.6 * max(L, 0.8)
    v_body_cap = 8.2 * max(L, 0.8)

    for t_tick in range(0, total_ticks, 2):
        q_m_np = np.zeros((M, nq), dtype=np.float32)
        v_m_np = np.zeros((M, nv), dtype=np.float32)
        a_m_np = np.zeros((M, A), dtype=np.float32)
        for m in range(B_cur):
            ce = cpu_envs[m]
            q_m_np[m] = ce.data.qpos.astype(np.float32)
            v_m_np[m] = ce.data.qvel.astype(np.float32)
            a_m_np[m] = ce._smoothed_action.astype(np.float32)
        for m in range(B_cur, M):
            q_m_np[m] = probes[0]["q"]

        q_rep = torch.as_tensor(q_m_np, device=dev).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_m_np, device=dev).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_m_np, device=dev).repeat_interleave(S, dim=0)

        in_arrest_phase = (t_tick >= int(0.68 * total_ticks))
        sigmas = (0.78, 0.42, 0.14) if t_tick == 0 else ((0.34, 0.08) if in_arrest_phase else (0.54, 0.14))

        for sig_b in sigmas:
            gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
            U_cand = torch.clamp(U_mean.unsqueeze(1) + sig_b * torch.randn((M, S, K, A), device=dev), -1.0, 1.0)
            U_cand[:, 0, :, :] = U_mean
            actions_all = torch.einsum("hk,nka->nha", B, U_cand.reshape(N_tot, K, A))

            R = torch.zeros(N_tot, dtype=torch.float32, device=dev)
            ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=dev)
            prev_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :].clone(), nan=0.0)
            prev_com = (torch.nan_to_num(gpu_env.xpos[:, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1)
            prev_vcom: torch.Tensor | None = None
            prev_u = a_rep.clone()

            for h in range(H):
                u_h = actions_all[:, h, :]
                t_abs = (t_tick + h + 1) * dt
                bad_env = fast_plan_step_unassisted(gpu_env, u_h)

                cur_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0, posinf=0.0, neginf=0.0)
                com_now = (torch.nan_to_num(gpu_env.xpos[:, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1)
                v_com = (com_now - prev_com) / dt
                v_com_n = torch.linalg.norm(v_com, dim=-1)
                v_body = torch.sqrt(torch.mean(torch.sum(((cur_all_g - prev_all_g) / dt) ** 2, dim=-1), dim=-1))
                if prev_vcom is not None:
                    a_com_g = torch.linalg.norm(v_com - prev_vcom, dim=-1) / (dt * g_eff_gpu)
                    bad_com = (v_com_n > v_com_cap) | (v_body > v_body_cap) | (a_com_g > 6.0)
                else:
                    bad_com = (v_com_n > v_com_cap) | (v_body > v_body_cap)
                prev_vcom = v_com.clone()

                bad_h = (
                    bad_env
                    | bad_com
                    | (~torch.isfinite(gpu_env.qpos).all(dim=-1))
                    | (~torch.isfinite(gpu_env.qvel).all(dim=-1))
                    | (gpu_env.qpos.abs().max(dim=-1).values > 20.0)
                    | (gpu_env.qvel.abs().max(dim=-1).values > 38.0)
                    | (gpu_env.qacc.abs().max(dim=-1).values > 2800.0)
                )
                ever_bad = ever_bad | bad_h
                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)

                part_p = cur_all_g[ar_n, gl_w, :]
                part_v = (part_p - prev_all_g[ar_n, gl_w, :]) / dt
                prev_all_g = cur_all_g.clone()
                prev_com = com_now.clone()
                prev_u = u_h

                com_elev = torch.sum((com_now - orig_t) * n0_t, dim=-1)
                part_elev = torch.sum((part_p - orig_t) * n0_t, dim=-1)

                # World-frame 3D angular velocity `w_world = R_root @ w_body`
                if has_fj:
                    w_b = torch.nan_to_num(gpu_env.qvel[:, r_dadr + 3 : r_dadr + 6], nan=0.0)
                    q_root = torch.nan_to_num(gpu_env.xquat[:, root_bid, :], nan=0.0)
                    w_world = quat_rotate_vec_gpu(q_root, w_b)
                    w_proj = torch.sum(w_world * waxis_w, dim=-1)
                    w_norm = torch.linalg.norm(w_b, dim=-1)
                else:
                    w_proj = torch.zeros(N_tot, device=dev)
                    w_norm = torch.zeros(N_tot, device=dev)

                touch_raw = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
                touch_sum = touch_raw.sum(dim=-1)
                n_active_con = (touch_raw > 0.25).float().sum(dim=-1)
                g_clears = torch.sum((cur_all_g - orig_t.view(1, 1, 3)) * n0_t.view(1, 1, 3), dim=-1) - 0.70 * rbounds_gpu.unsqueeze(0)
                min_clear = g_clears.min(dim=-1).values
                is_air = ((touch_sum <= 1e-3) & (min_clear > 0.015)).float()

                # 0) HIGH_PIROUETTE: Tall standing / vertical headstand + normal-axis spin + upright arrest!
                if not in_arrest_phase:
                    r_piro = 3.6 * com_elev + 1.0 * part_elev + 0.85 * torch.clamp(w_proj, -3.0, 11.0) - 2.5 * (com_elev < 0.26 * L).float() - 0.012 * du_sq
                else:
                    r_piro = 4.2 * com_elev - 1.1 * v_body - 0.40 * w_norm - 0.020 * du_sq

                # 7) STANDING_PIROUETTE: Tall upright stance (`com_elev >= 0.42 L`) + normal-axis spin/jump-turn + tall upright arrest!
                if not in_arrest_phase:
                    r_spiro = 4.4 * com_elev + 0.95 * torch.clamp(w_proj, -2.0, 11.0) - 5.5 * (com_elev < 0.41 * L).float() - 0.012 * du_sq
                else:
                    r_spiro = 5.0 * com_elev - 5.5 * (com_elev < 0.41 * L).float() - 1.15 * v_body - 0.45 * w_norm - 0.020 * du_sq

                # 1) AERIAL_FLIP_CARTWHEEL: Airborne/elevated + tangent-axis flip/cartwheel + upright landing!
                if not in_arrest_phase:
                    r_flip = 2.6 * com_elev + is_air * (3.2 + 13.0 * torch.clamp(min_clear, 0.0, 0.8)) + 0.95 * torch.clamp(w_proj, -3.0, 12.0) - 2.0 * (com_elev < 0.20 * L).float() - 0.012 * du_sq
                else:
                    r_flip = 3.8 * com_elev - 0.75 * v_body - 0.30 * w_norm - 0.018 * du_sq

                # 2) FAST_WHILE_SPIN: High-speed travel + rapid intrinsic rotation!
                v_fwd = torch.sum(v_com * dir_w, dim=-1)
                v_lat = torch.linalg.norm(v_com - v_fwd.unsqueeze(-1) * dir_w, dim=-1)
                r_fspin = 2.2 * v_fwd - 0.30 * v_lat + 0.55 * torch.clamp(w_proj, -2.0, 10.0) + 1.4 * com_elev - 0.010 * du_sq

                # 3) FAST_WHILE_HIGH_BOUND: Upright running bounds with airborne flight phases!
                r_bound = 2.3 * v_fwd - 0.35 * v_lat + 2.6 * com_elev + 3.2 * is_air - 2.5 * (com_elev < 0.28 * L).float() - 0.010 * du_sq

                # 4) MARTIAL_STRIKE: Explosive high-velocity distal impact through 3D pad (`t <= 1.28 s`) + upright stance recovery!
                d_pad = torch.linalg.norm(part_p - pad_w, dim=-1)
                v_strike = torch.clamp(torch.sum(part_v * dir_w, dim=-1), -1.0, 9.0)
                prox_pad = torch.exp(-((d_pad / (2.3 * pos_tol)) ** 2))
                if t_abs <= 1.28:
                    r_strike = -2.8 * d_pad + prox_pad * (4.0 + 5.4 * v_strike) + 2.6 * com_elev - 2.5 * (com_elev < 0.28 * L).float() - 0.008 * du_sq
                else:
                    r_strike = 4.2 * com_elev - 2.5 * (com_elev < 0.30 * L).float() - 0.85 * v_body - 0.018 * du_sq

                # 5) BALLISTIC_CATCH: Intercept incoming projectile in mid-air at `t_intercept = 1.00 s` & hold caught ball upright!
                t_int = 1.00
                tc = min(t_abs, t_int)
                p_ball = p0_ball_w + v0_ball_w * tc + 0.5 * grav_t * (tc ** 2)
                h_ball = torch.sum((p_ball - orig_t) * n0_t, dim=-1, keepdim=True)
                p_ball = p_ball + torch.clamp(0.08 - h_ball, min=0.0) * n0_t
                v_ball = v0_ball_w + grav_t * tc if t_abs < t_int else torch.zeros_like(v0_ball_w)
                d_ball = torch.linalg.norm(part_p - p_ball, dim=-1)
                v_rel = torch.linalg.norm(part_v - v_ball, dim=-1)
                near_b = (d_ball <= 1.35 * pos_tol).float()
                if t_abs <= t_int + 0.16:
                    r_catch = -4.0 * d_ball + 4.0 * torch.exp(-d_ball / (1.3 * pos_tol)) + 5.0 * near_b - 0.22 * v_rel * near_b + 2.6 * com_elev - 0.010 * du_sq
                else:
                    r_catch = -3.6 * d_ball + 4.5 * near_b - 0.65 * v_body + 3.4 * com_elev - 2.5 * (com_elev < 0.30 * L).float() - 0.016 * du_sq

                # 6) STRANGE_EXOTIC_FREEZE: Root-local SE(3)-invariant morphological novelty + narrow support (`1..2` contacts) + rock-still freeze!
                root_p = torch.nan_to_num(gpu_env.xpos[:, root_bid, :], nan=0.0)
                diff_g = (cur_all_g - root_p.unsqueeze(1)) / max(L, 1e-4)
                if has_fj:
                    q_root_f = torch.nan_to_num(gpu_env.xquat[:, root_bid, :], nan=0.0)
                    q_conj = torch.cat([q_root_f[:, 0:1], -q_root_f[:, 1:4]], dim=-1)
                    q_conj_g = q_conj.unsqueeze(1).expand(N_tot, G, 4).reshape(N_tot * G, 4)
                    rel_g = quat_rotate_vec_gpu(q_conj_g, diff_g.reshape(N_tot * G, 3)).reshape(N_tot, 3 * G)
                else:
                    rel_g = diff_g.reshape(N_tot, 3 * G)
                d_arch = torch.cdist(rel_g, archive_rel_feats_gpu).min(dim=-1).values
                narrow_bonus = ((n_active_con >= 1.0) & (n_active_con <= 2.0)).float() * 1.8
                if not in_arrest_phase:
                    r_strange = 3.2 * d_arch + 2.4 * com_elev + narrow_bonus - 0.20 * v_body - 0.012 * du_sq
                else:
                    r_strange = 3.4 * d_arch + 2.8 * com_elev + narrow_bonus - 2.2 * v_body + 3.2 * (v_body <= V_BODY_CALM_STRICT).float() - 0.020 * du_sq

                sr = torch.where(
                    mode_w == COMB_PIROUETTE, r_piro,
                    torch.where(
                        mode_w == COMB_STANDING_PIROUETTE, r_spiro,
                        torch.where(
                            mode_w == COMB_FLIP_CARTWHEEL, r_flip,
                            torch.where(
                                mode_w == COMB_FAST_SPIN, r_fspin,
                                torch.where(
                                    mode_w == COMB_FAST_HIGH_BOUND, r_bound,
                                    torch.where(
                                        mode_w == COMB_MARTIAL_STRIKE, r_strike,
                                        torch.where(mode_w == COMB_BALLISTIC_CATCH, r_catch, r_strange),
                                    ),
                                ),
                            ),
                        ),
                    ),
                )
                sr = sr - 50.0 * bad_h.float()
                R = R + torch.where(ever_bad, torch.zeros_like(sr), sr)

            valid = (~ever_bad) & torch.isfinite(R)
            R_ms, v_ms = R.view(M, S), valid.view(M, S)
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

        act_chunk = torch.einsum("hk,mka->mha", B[:2], U_mean).detach().cpu().numpy()
        U_mean = shift_spline_knots_batch(U_mean, 2, H, K, B)
        for si in range(2):
            if t_tick + si >= total_ticks:
                break
            for m in range(B_cur):
                u_step = act_chunk[m, si].astype(np.float32)
                cpu_envs[m].step(u_step.astype(np.float64))
                u_hist[m].append(u_step.copy())

    for ce in cpu_envs:
        ce.close()

    # Verify every trajectory on `fp64` CPU with 250Hz Thermodynamic Work-Energy Conservation & score!
    discoveries: list[dict[str, Any]] = []
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]
    has_surf_w = bool(ws_frame["has_surface"])
    min_elev_k = (lambda frac: frac * L) if has_surf_w else (lambda _frac: -1e6)
    arch_np = archive_rel_feats_gpu.detach().cpu().numpy()
    # First-principles self-scaling novelty threshold from archive pairwise nearest-neighbor spacing (`SE(3)`-invariant):
    if len(arch_np) >= 4:
        dmat_a = np.linalg.norm(arch_np[:, None, :] - arch_np[None, :, :], axis=-1) + np.eye(len(arch_np)) * 1e6
        med_nn = float(np.median(np.min(dmat_a, axis=1)))
        nov_thresh = max(0.18, min(0.45, 0.65 * med_nn))
    else:
        nov_thresh = 0.22

    for m in range(B_cur):
        pr = probes[m]
        ver = verify_physical_trajectory_cpu(
            cpu_ver, phys_gids, ws_frame, pr["q"], pr["v"], pr["a"], np.asarray(u_hist[m], dtype=np.float32), dt
        )
        if ver is None:
            continue
        md = int(pr["mode"])
        gl = int(pr["g_local"])
        g_seq = ver["g_seq"]
        pt_seq = g_seq[:, gl, :]

        # Measure world-axis integrated spin `int <R_root w_body, world_spin_axis> dt` in degrees!
        d_tmp = mujoco.MjData(cpu_ver.model)
        w_world_int_deg = 0.0
        if has_fj:
            for ti in range(1, len(ver["q_seq"])):
                d_tmp.qpos[:] = ver["q_seq"][ti].astype(np.float64)
                mujoco.mj_forward(cpu_ver.model, d_tmp)
                Rr = d_tmp.xmat[root_bid].reshape(3, 3)
                wb = ver["v_seq"][ti][r_dadr + 3 : r_dadr + 6].astype(np.float64)
                ww = Rr @ wb
                w_world_int_deg += float(np.dot(ww, pr["world_spin_axis"])) * dt * (180.0 / math.pi)
        abs_w_deg = abs(w_world_int_deg)

        keep = False
        stype = ""
        score = 0.0
        lbl = ""
        tgt_vis = np.zeros(3, dtype=np.float32)
        tgt_seq_custom: np.ndarray | None = None

        if md == COMB_PIROUETTE:
            mean_com_mid = float(np.mean(((np.mean(g_seq[:70], axis=1) - origin[None, :]) @ n0)))
            if abs_w_deg >= 180.0 and mean_com_mid >= 0.30 * L and ver["end_com_elev_m"] >= 0.28 * L and ver["tail_body_rms_mps"] <= 0.35:
                keep = True
                stype = "HIGH_PIROUETTE_SPIN"
                score = round(abs_w_deg / 180.0 + ver["end_com_elev_m"] / L, 4)
                lbl = f"HighPirouette spin={abs_w_deg:.0f}deg meanElev={mean_com_mid:.2f}m endCoM={ver['end_com_elev_m']:.2f}m tailSpd={ver['tail_body_rms_mps']:.2f}m/s"
                tgt_vis = pt_seq[-1].copy()
        elif md == COMB_STANDING_PIROUETTE:
            mean_com_mid = float(np.mean(((np.mean(g_seq[:70], axis=1) - origin[None, :]) @ n0)))
            if abs_w_deg >= 165.0 and mean_com_mid >= 0.41 * L and ver["end_com_elev_m"] >= 0.40 * L and ver["tail_body_rms_mps"] <= 0.36:
                keep = True
                stype = "STANDING_UPRIGHT_PIROUETTE"
                score = round(abs_w_deg / 180.0 + 1.5 * ver["end_com_elev_m"] / L, 4)
                lbl = f"StandingPirouette spin={abs_w_deg:.0f}deg meanElev={mean_com_mid:.2f}m endCoM={ver['end_com_elev_m']:.2f}m tailSpd={ver['tail_body_rms_mps']:.2f}m/s"
                tgt_vis = pt_seq[-1].copy()
        elif md == COMB_FLIP_CARTWHEEL:
            if abs_w_deg >= 200.0 and ver["max_com_elev_m"] >= 0.38 * L and ver["tail_body_rms_mps"] <= 0.38:
                keep = True
                stype = "AERIAL_FLIP_OR_CARTWHEEL"
                score = round(abs_w_deg / 180.0 + ver["max_air_clear_m"] * 2.0 + ver["end_com_elev_m"] / L, 4)
                lbl = f"FlipOrCartwheel flip={abs_w_deg:.0f}deg airClear={ver['max_air_clear_m']*100:.1f}cm endCoM={ver['end_com_elev_m']:.2f}m"
                tgt_vis = pt_seq[-1].copy()
        elif md == COMB_FAST_SPIN:
            if ver["net_com_travel_m"] >= 1.2 * L and (abs_w_deg >= 240.0 or ver["max_axis_rot_deg"] >= 300.0):
                keep = True
                stype = "FAST_SPIN_TUMBLE"
                rot_best = max(abs_w_deg, ver["max_axis_rot_deg"])
                score = round(ver["net_com_travel_m"] / L + rot_best / 360.0, 4)
                lbl = f"FastSpinVault dist={ver['net_com_travel_m']:.2f}m rot={rot_best:.0f}deg apexCoM={ver['max_com_elev_m']:.2f}m"
                tgt_vis = pt_seq[-1].copy()
        elif md == COMB_FAST_HIGH_BOUND:
            if ver["net_com_travel_m"] >= 1.4 * L and ver["air_ticks"] >= 3 and ver["end_com_elev_m"] >= 0.26 * L:
                keep = True
                stype = "HIGH_BOUNDING_STRIDE"
                spd = ver["net_com_travel_m"] / (len(ver["u_seq"]) * dt)
                score = round(ver["net_com_travel_m"] / L + ver["air_ticks"] * 0.06, 4)
                lbl = f"HighBoundingRun dist={ver['net_com_travel_m']:.2f}m ({spd:.2f}m/s) airTicks={ver['air_ticks']} endCoM={ver['end_com_elev_m']:.2f}m"
                tgt_vis = pt_seq[-1].copy()
        elif md == COMB_MARTIAL_STRIKE:
            pad = pr["pad_xyz"].astype(np.float64)
            p_a = pt_seq[:-1].astype(np.float64)
            p_b = pt_seq[1:].astype(np.float64)
            seg = p_b - p_a
            seg_len2 = np.maximum(np.sum(seg * seg, axis=-1), 1e-10)
            alpha = np.clip(np.sum((pad[None, :] - p_a) * seg, axis=-1) / seg_len2, 0.0, 1.0)
            closest = p_a + alpha[:, None] * seg
            seg_dists = np.linalg.norm(closest - pad[None, :], axis=-1)
            spds = np.sqrt(seg_len2) / dt
            win = min(len(seg_dists), 42)
            near = seg_dists[:win] <= 1.75 * pos_tol
            if bool(np.any(near)):
                pk_spd = float(np.max(spds[:win][near]))
                min_d = float(np.min(seg_dists[:win]))
                if pk_spd >= 2.1 and ver["end_com_elev_m"] >= min_elev_k(0.27):
                    keep = True
                    stype = "MARTIAL_STRIKE"
                    score = round(pk_spd * 0.7 + ver["end_com_elev_m"] / L - min_d / pos_tol * 0.2, 4)
                    lbl = f"MartialStrike[{pr['g_name']}] impactSpd={pk_spd:.2f}m/s err={min_d*100:.1f}cm endCoM={ver['end_com_elev_m']:.2f}m"
                    tgt_vis = pad.astype(np.float32)
        elif md == COMB_BALLISTIC_CATCH:
            p0_b, v0_b = pr["ball_p0"].astype(np.float64), pr["ball_v0"].astype(np.float64)
            g_v = cpu_ver.model.opt.gravity.astype(np.float64)
            t_int = 1.00
            ball_traj = np.zeros_like(pt_seq, dtype=np.float32)
            best_catch_d = 999.0
            catch_pt = (p0_b + v0_b * t_int + 0.5 * g_v * (t_int ** 2)).astype(np.float32)
            for ti in range(len(pt_seq)):
                tc = min(ti * dt, t_int)
                pb = p0_b + v0_b * tc + 0.5 * g_v * (tc ** 2)
                hb = float(np.dot(pb - origin, n0))
                if hb < 0.08:
                    pb = pb + (0.08 - hb) * n0
                ball_traj[ti] = pb.astype(np.float32)
                if 18 <= ti <= 32:  # Mid-air intercept window around `t = 1.00 s` (`0.72..1.28 s`)
                    d_b = float(np.linalg.norm(pt_seq[ti] - pb))
                    if d_b < best_catch_d:
                        best_catch_d = d_b
                        catch_pt = pb.astype(np.float32)
            post_hold_d = float(np.mean(np.linalg.norm(pt_seq[-20:] - catch_pt[None, :], axis=-1)))
            if best_catch_d <= 1.35 * pos_tol and post_hold_d <= 2.2 * pos_tol and ver["end_com_elev_m"] >= min_elev_k(0.28):
                keep = True
                stype = "BALLISTIC_CATCH"
                score = round((1.8 - best_catch_d / pos_tol) + (1.5 - 0.4 * post_hold_d / pos_tol) + ver["end_com_elev_m"] / L, 4)
                lbl = f"BallisticCatch[{pr['g_name']}] interceptErr={best_catch_d*100:.1f}cm holdErr={post_hold_d*100:.1f}cm endCoM={ver['end_com_elev_m']:.2f}m"
                tgt_vis = catch_pt
                tgt_seq_custom = ball_traj
        elif md == COMB_STRANGE_FREEZE:
            sync_cpu_state(cpu_ver, ver["q_seq"][-1], ver["v_seq"][-1], ver["a_seq"][-1])
            rp = cpu_ver.data.xpos[root_bid]
            Rr_end = cpu_ver.data.xmat[root_bid].reshape(3, 3)
            if has_fj:
                rel_f = (((cpu_ver.data.geom_xpos[phys_gids] - rp[None, :]) @ Rr_end) / max(L, 1e-4)).ravel()
            else:
                rel_f = ((cpu_ver.data.geom_xpos[phys_gids] - rp[None, :]) / max(L, 1e-4)).ravel()
            nov_d = float(np.min(np.linalg.norm(arch_np - rel_f[None, :], axis=-1)))
            end_wcon = sum(
                1 for ci in range(cpu_ver.data.ncon)
                if (int(cpu_ver.model.geom_bodyid[cpu_ver.data.contact[ci].geom1]) == 0) ^ (int(cpu_ver.model.geom_bodyid[cpu_ver.data.contact[ci].geom2]) == 0)
            )
            wcon_ok = (1 <= end_wcon <= 3) if has_surf_w else (end_wcon == 0)
            if nov_d >= nov_thresh and wcon_ok and ver["tail_body_rms_mps"] <= 0.20 and ver["end_com_elev_m"] >= min_elev_k(0.22):
                keep = True
                stype = "STRANGE_EXOTIC_FREEZE"
                score = round(nov_d * 2.0 + ver["end_com_elev_m"] / L + (0.4 if end_wcon <= 2 else 0.0), 4)
                lbl = f"ExoticFreeze con={end_wcon} novelty={nov_d:.2f}(>={nov_thresh:.2f}) endCoM={ver['end_com_elev_m']:.2f}m tailSpd={ver['tail_body_rms_mps']:.2f}m/s"
                tgt_vis = pt_seq[-1].copy()

        if keep:
            body_end_elev = float(np.dot(np.mean(g_seq[-1], axis=0) - origin, n0))
            rec_item: dict[str, Any] = {
                "skill_type": stype,
                "g_local": gl,
                "g_name": str(pr["g_name"]),
                "target_xyz": tgt_vis,
                "q_start": pr["q"].copy(),
                "v_start": pr["v"].copy(),
                "a_start": pr["a"].copy(),
                "q": ver["q_seq"][-1].copy(),
                "v": ver["v_seq"][-1].copy(),
                "a": ver["a_seq"][-1].copy(),
                "q_seq": ver["q_seq"],
                "v_seq": ver["v_seq"],
                "a_seq": ver["a_seq"],
                "pt_seq": pt_seq,
                "u_seq": ver["u_seq"],
                "body_elev_m": round(body_end_elev, 4),
                "part_elev_m": round(float(np.dot(pt_seq[-1] - origin, n0)), 4),
                "score": score,
                "metrics": {
                    "max_com_elev_m": ver["max_com_elev_m"],
                    "end_com_elev_m": ver["end_com_elev_m"],
                    "net_com_travel_m": ver["net_com_travel_m"],
                    "air_s": round(ver["max_air_streak_ticks"] * dt, 3),
                    "max_air_clear_cm": round(ver["max_air_clear_m"] * 100.0, 2),
                    "max_axis_rot_deg": round(max(abs_w_deg, ver["max_axis_rot_deg"]), 1),
                    "tail_body_rms_mps": ver["tail_body_rms_mps"],
                    "worst_pen_cm": ver["worst_pen_cm"],
                },
                "label": lbl,
            }
            if tgt_seq_custom is not None:
                rec_item["tgt_seq"] = tgt_seq_custom
            discoveries.append(rec_item)

    cpu_ver.close()
    return discoveries


# ======================================================================
# 2. Natural Stand-By / Empowerment Discovery Across (Noise, Pain, Fatigue)
# ======================================================================

@torch.no_grad()
def evaluate_standby_empowerment_hierarchy(
    postures: list[dict[str, Any]],
    policy: SE3MultiGeomActorCritic,
    gpu_env: UniversalMjWarpEnv,
    cpu_env: BlindRobotEnv,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    L: float,
    pos_tol: float,
    dt: float,
) -> dict[str, Any]:
    """Evaluate every stationary posture `s_i` as a Stand-By position across `K` random tasks & 3 `(noise, pain, fatigue)` regimes."""
    dev = gpu_env.device
    N = gpu_env.num_envs
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=dev)
    G = len(phys_gids)
    stat_p = [p for p in postures if not p.get("is_waypoint", False)]
    M_p = len(stat_p)
    K_tasks = min(64, max(16, N // max(M_p, 1)))
    B_tot = M_p * K_tasks
    assert B_tot <= N

    # Build a fixed, fair suite of `K_tasks` diverse upcoming 3D tasks `(g_k, delta_offset_k)` across all `G` geoms!
    rng = np.random.default_rng(2026)
    task_g = np.array([k % G for k in range(K_tasks)], dtype=np.int64)
    task_rel_xyz = np.zeros((K_tasks, 3), dtype=np.float32)
    n0, t1, t2 = ws_frame["n0"], ws_frame["t1"], ws_frame["t2"]
    for k in range(K_tasks):
        u1, u2 = rng.uniform(-0.46 * L, 0.46 * L, size=2)
        u3 = rng.uniform(0.08 * L, 0.96 * L) if ws_frame["has_surface"] else rng.uniform(-0.46 * L, 0.46 * L)
        task_rel_xyz[k] = (u1 * t1 + u2 * t2 + u3 * n0).astype(np.float32)

    pq = torch.as_tensor(np.stack([p["q"] for p in stat_p]), dtype=torch.float32, device=dev)
    pv = torch.as_tensor(np.stack([p["v"] for p in stat_p]), dtype=torch.float32, device=dev)
    pa = torch.as_tensor(np.stack([p["a"] for p in stat_p]), dtype=torch.float32, device=dev)

    # Compute universal resting biological pain of each posture on fp64 CPU (`contact overload + ligament joint-stop pain`)!
    static_pain = np.zeros(M_p, dtype=np.float64)
    static_fatigue = np.zeros(M_p, dtype=np.float64)
    static_wcon = np.zeros(M_p, dtype=np.int32)
    for i, p in enumerate(stat_p):
        sync_cpu_state(cpu_env, p["q"], p["v"], p["a"])
        for _ in range(5):
            cpu_env.step(np.asarray(p["a"], dtype=np.float64))
        cp, lp = cpu_env.compute_normal_pain()
        static_pain[i] = cp + lp
        static_fatigue[i] = float(np.mean(np.square(p["a"])))
        static_wcon[i] = sum(
            1 for ci in range(cpu_env.data.ncon)
            if (int(cpu_env.model.geom_bodyid[cpu_env.data.contact[ci].geom1]) == 0) ^ (int(cpu_env.model.geom_bodyid[cpu_env.data.contact[ci].geom2]) == 0)
        )

    regimes = [
        {"name": "CALM_PRECISION", "motor_noise": 0.00, "shake_frac": 0.00, "w_pain": 0.00, "w_fat": 0.00},
        {"name": "BIOLOGICAL_ATHLETIC", "motor_noise": 0.09, "shake_frac": 0.14, "w_pain": 0.35, "w_fat": 0.35},
        {"name": "VIOLENT_STORM_MALFUNCTION", "motor_noise": 0.30, "shake_frac": 0.48, "w_pain": 0.70, "w_fat": 0.45},
    ]

    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    root_bid = gpu_env._root_body_id
    bw = float(gpu_env._body_weight_n)
    n0_t = torch.as_tensor(n0, dtype=torch.float32, device=dev)
    orig_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=dev)

    # Universal touch overload cap on GPU for dynamic impact/neck pain during rollouts!
    rest_touch_t = gpu_env._resting_touch.unsqueeze(0)
    fcap_touch_t = torch.maximum(1.15 * rest_touch_t, gpu_env._touch_f_cap.unsqueeze(0))
    tw_t = gpu_env._touch_body_weight.unsqueeze(0)

    out_regimes: dict[str, Any] = {}

    for reg in regimes:
        q_rep = pq.repeat_interleave(K_tasks, dim=0)
        v_rep = pv.repeat_interleave(K_tasks, dim=0)
        a_rep = pa.repeat_interleave(K_tasks, dim=0)
        qf = pq[0:1].expand(N, -1).clone()
        vf = pv[0:1].expand(N, -1).clone()
        af = pa[0:1].expand(N, -1).clone()
        qf[:B_tot], vf[:B_tot], af[:B_tot] = q_rep, v_rep, a_rep

        xfrc_gpu.zero_()
        gpu_env.branch_from_snapshots(torch.arange(N, device=dev), qf, vf, af)
        pg = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()

        # Anchor tasks horizontally above each posture's initial ground projection so global XY shift doesn't bias!
        com_init = pg[:B_tot].mean(dim=1)
        g_anch = com_init - torch.sum((com_init - orig_t) * n0_t, dim=-1, keepdim=True) * n0_t
        rel_t = torch.as_tensor(task_rel_xyz, device=dev).unsqueeze(0).expand(M_p, -1, -1).reshape(B_tot, 3)
        tgt_b = g_anch + rel_t
        cmd_g_b = torch.as_tensor(task_g, device=dev).unsqueeze(0).expand(M_p, -1).reshape(B_tot)

        gf = torch.zeros(N, dtype=torch.long, device=dev)
        tf = torch.zeros((N, 3), dtype=torch.float32, device=dev)
        gf[:B_tot], tf[:B_tot] = cmd_g_b, tgt_b

        ob, pg, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, pg, gf, tf, L, pos_tol, dt)
        reached = torch.zeros(B_tot, dtype=torch.bool, device=dev)
        first_hit_t = torch.full((B_tot,), 45.0, dtype=torch.float32, device=dev)
        dyn_pain_sum = torch.zeros(B_tot, dtype=torch.float32, device=dev)
        dyn_fat_sum = torch.zeros(B_tot, dtype=torch.float32, device=dev)
        ever_nan = torch.zeros(B_tot, dtype=torch.bool, device=dev)

        m_noise = float(reg["motor_noise"])
        shake_n = float(reg["shake_frac"]) * bw

        for t_step in range(42):
            u = policy.act_deterministic(ob)
            if m_noise > 0.0:
                u = torch.clamp(u + m_noise * torch.randn_like(u), -1.0, 1.0)
            if shake_n > 0.0:
                xfrc_gpu.zero_()
                xfrc_gpu[:B_tot, root_bid, :3] = shake_n * torch.randn((B_tot, 3), device=dev)
            else:
                xfrc_gpu.zero_()

            _, _, bd = gpu_env.step(u, motor_noise_override=0.0, apply_sensor_noise=False)
            ever_nan = ever_nan | bd[:B_tot]
            gb = pg[:B_tot].clone()
            ob, pg, sp, ds = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, pg, gf, tf, L, pos_tol, dt)
            br = torch.sqrt(torch.mean(torch.sum(((pg[:B_tot] - gb) / dt) ** 2, dim=-1), dim=-1))

            hit_now = (~ever_nan) & (ds[:B_tot] <= 1.25 * pos_tol) & (sp[:B_tot] <= 1.4 * V_CALM_STRICT) & (br <= 1.4 * V_BODY_CALM_STRICT)
            first_hit_t = torch.where(hit_now & (~reached), torch.full_like(first_hit_t, float(t_step + 1)), first_hit_t)
            reached = reached | hit_now

            # Dynamic tactile impact overload pain + actuator torque-squared fatigue
            raw_tc = torch.clamp(gpu_env.sensordata[:B_tot, gpu_env._touch_idx], min=0.0)
            step_pain = torch.sum(tw_t * torch.clamp(raw_tc - fcap_touch_t, min=0.0) / fcap_touch_t, dim=-1)
            dyn_pain_sum += torch.clamp(step_pain, 0.0, 15.0)
            dyn_fat_sum += torch.mean(u[:B_tot] ** 2, dim=-1)

        xfrc_gpu.zero_()

        # Aggregate per-posture multi-task Readiness, 3D Outcome Entropy (Empowerment), Pain, and Fatigue!
        end_pts = (pg[:B_tot].mean(dim=1) - g_anch).view(M_p, K_tasks, 3).detach().cpu().numpy()
        reach_mat = reached.view(M_p, K_tasks).float().mean(dim=1).detach().cpu().numpy()
        speed_mat = (1.0 - (first_hit_t.view(M_p, K_tasks).mean(dim=1) / 45.0)).detach().cpu().numpy()
        dpain_vec = (dyn_pain_sum.view(M_p, K_tasks).mean(dim=1) / 42.0).detach().cpu().numpy()
        dfat_vec = (dyn_fat_sum.view(M_p, K_tasks).mean(dim=1) / 42.0).detach().cpu().numpy()
        surv_vec = (~ever_nan.view(M_p, K_tasks)).float().mean(dim=1).detach().cpu().numpy()

        ranked: list[dict[str, Any]] = []
        for i, p in enumerate(stat_p):
            # 3D Spatial Outcome Entropy (Klyubin-Polani-Nehaniv Empowerment `0.5 * log det(Cov + eps I)`)
            pts_i = end_pts[i]
            cov_i = np.cov(pts_i.T) + 1e-3 * np.eye(3)
            emp_bits = float(0.5 * np.log2(max(float(np.linalg.det(cov_i)), 1e-9)) + 5.0)
            emp_norm = max(0.0, emp_bits / 5.0)

            tot_pain = float(0.45 * static_pain[i] + dpain_vec[i])
            tot_fat = float(0.40 * static_fatigue[i] + dfat_vec[i])
            utility = float(
                surv_vec[i] * (1.8 * reach_mat[i] + 0.9 * speed_mat[i] + 0.45 * emp_norm)
                - reg["w_pain"] * tot_pain
                - reg["w_fat"] * tot_fat
            )
            ranked.append({
                "posture_idx": i,
                "label": p["label"],
                "g_name": p["g_name"],
                "g_local": int(p["g_local"]),
                "body_elev_m": round(float(p.get("body_elev_m", 0.0)), 3),
                "world_contacts": int(static_wcon[i]),
                "reach_rate": round(float(reach_mat[i]), 4),
                "reach_speed_score": round(float(speed_mat[i]), 4),
                "empowerment_bits": round(emp_bits, 3),
                "total_pain": round(tot_pain, 3),
                "total_fatigue": round(tot_fat, 3),
                "utility": round(utility, 4),
            })

        ranked.sort(key=lambda x: -x["utility"])
        out_regimes[reg["name"]] = ranked
        top0 = ranked[0]
        log(
            f"  [EMPOWERMENT STANDBY | {reg['name']:25s}] #1 Posture: bodyElev={top0['body_elev_m']:.2f}m con={top0['world_contacts']} | "
            f"reach={top0['reach_rate']*100:.1f}% emp={top0['empowerment_bits']:.2f}b pain={top0['total_pain']:.2f} fat={top0['total_fatigue']:.2f} -> util={top0['utility']:+.3f} ({top0['label']})"
        )

    return {"stat_postures": stat_p, "regimes": out_regimes}


def render_standby_hierarchy_sheet(
    out_png: Path,
    cpu_env: BlindRobotEnv,
    phys_gids: list[int],
    emp_res: dict[str, Any],
) -> None:
    """Render top-2 naturally discovered Stand-By postures in each `(Calm, Athletic, Storm)` regime."""
    stat_p = emp_res["stat_postures"]
    rows = []
    for reg_name, ranked in emp_res["regimes"].items():
        for rank_k in range(min(2, len(ranked))):
            item = ranked[rank_k]
            p = stat_p[int(item["posture_idx"])]
            q_seq = p["q_seq"] if "q_seq" in p else np.repeat(np.asarray(p["q"], dtype=np.float32)[None, :], 30, axis=0)
            title = (
                f"[{reg_name} STANDBY #{rank_k+1}] bodyElev={item['body_elev_m']:.2f}m con={item['world_contacts']} | "
                f"Reach={item['reach_rate']*100:.1f}% Emp={item['empowerment_bits']:.2f}b Pain={item['total_pain']:.2f} Fat={item['total_fatigue']:.2f} | {item['label'][:48]}"
            )
            rows.append(
                render_clip_filmstrip_row(
                    cpu_env.model, q_seq, title,
                    target_xyz=p.get("target_xyz"), active_mj_gid=phys_gids[int(p["g_local"])], n_frames=6,
                )
            )
    if rows:
        sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (12, 15, 20))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height
        sheet.save(out_png)


def build_archive_local_feats_and_probes(
    posture_bank: list[dict[str, Any]],
    cpu_env: BlindRobotEnv,
    gpu_env: UniversalMjWarpEnv,
    phys_gids: list[int],
    gnames: list[str],
    ws_frame: dict[str, Any],
    q_home: np.ndarray,
    L: float,
    w_i: int,
    rng: np.random.Generator,
    focus_frontier: bool = False,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Build root-local SE(3)-invariant archive features & 16 balanced combinatorial probes for any arbitrary robot."""
    device = gpu_env.device
    G = len(phys_gids)
    root_bid = gpu_env._root_body_id
    has_fj = gpu_env._has_freejoint
    stat_indices = [i for i, p in enumerate(posture_bank) if not p.get("is_waypoint", False)]
    if not stat_indices:
        stat_indices = list(range(len(posture_bank)))
    elev_indices = [i for i in stat_indices if float(posture_bank[i].get("body_elev_m", 0.0)) >= 0.28 * L]
    tall_indices = [i for i in stat_indices if float(posture_bank[i].get("body_elev_m", 0.0)) >= 0.42 * L]
    if not tall_indices:
        tall_indices = sorted(stat_indices, key=lambda idx: -float(posture_bank[idx].get("body_elev_m", 0.0)))[: max(2, len(stat_indices) // 4)]
    p_weights = compute_posture_diversity_weights([posture_bank[i] for i in stat_indices], cpu_env.model, phys_gids, root_bid, L)

    d_tmp = mujoco.MjData(cpu_env.model)
    arch_feats = []
    for si in stat_indices[:64]:
        d_tmp.qpos[:] = np.asarray(posture_bank[si]["q"], dtype=np.float64)
        mujoco.mj_forward(cpu_env.model, d_tmp)
        rp = d_tmp.xpos[root_bid]
        Rr = d_tmp.xmat[root_bid].reshape(3, 3)
        if has_fj:
            arch_feats.append((((d_tmp.geom_xpos[phys_gids] - rp[None, :]) @ Rr) / max(L, 1e-4)).ravel())
        else:
            arch_feats.append(((d_tmp.geom_xpos[phys_gids] - rp[None, :]) / max(L, 1e-4)).ravel())
    arch_feats_gpu = torch.as_tensor(np.stack(arch_feats, axis=0), dtype=torch.float32, device=device)

    d_tmp.qpos[:] = q_home.astype(np.float64)
    mujoco.mj_forward(cpu_env.model, d_tmp)
    distal_geoms = np.argsort(-np.linalg.norm(d_tmp.geom_xpos[phys_gids] - d_tmp.xpos[root_bid][None, :], axis=-1))[: max(4, G // 3)]

    n0, t1, t2 = ws_frame["n0"], ws_frame["t1"], ws_frame["t2"]
    has_surf_b = bool(ws_frame["has_surface"])
    probes: list[dict[str, Any]] = []

    def _pick_elev_or_any() -> dict[str, Any]:
        if elev_indices:
            return posture_bank[int(rng.choice(elev_indices))]
        return posture_bank[stat_indices[int(rng.choice(len(stat_indices), p=p_weights))]]

    def _pick_tall() -> dict[str, Any]:
        return posture_bank[int(rng.choice(tall_indices))]

    t_axes = [t1, -t1, t2, -t2]
    n_spiro = 4 if focus_frontier else 2
    n_piro = 0 if focus_frontier else 2
    n_flip = 0 if focus_frontier else 2
    n_fspin = 0 if focus_frontier else 2
    n_bound = 0 if focus_frontier else 2
    n_strike = 4 if focus_frontier else 2
    n_catch = 4 if focus_frontier else 2
    n_strange = 4 if focus_frontier else 2

    for k in range(n_spiro):
        ps = _pick_tall()
        sgn = 1.0 if (k + w_i) % 2 == 0 else -1.0
        probes.append({
            "mode": COMB_STANDING_PIROUETTE, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": int(ps["g_local"]), "g_name": gnames[int(ps["g_local"])],
            "dir_vec": t1.astype(np.float32), "world_spin_axis": (sgn * n0).astype(np.float32),
        })
    for k in range(n_piro):
        ps = _pick_elev_or_any()
        sgn = 1.0 if (k + w_i) % 2 == 0 else -1.0
        probes.append({
            "mode": COMB_PIROUETTE, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": int(ps["g_local"]), "g_name": gnames[int(ps["g_local"])],
            "dir_vec": t1.astype(np.float32), "world_spin_axis": (sgn * n0).astype(np.float32),
        })
    for k in range(n_flip):
        ps = _pick_elev_or_any()
        wax = t_axes[(w_i * 3 + k) % 4].astype(np.float32)
        probes.append({
            "mode": COMB_FLIP_CARTWHEEL, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": int(ps["g_local"]), "g_name": gnames[int(ps["g_local"])],
            "dir_vec": t1.astype(np.float32), "world_spin_axis": wax,
        })
    for k in range(n_fspin):
        ps = _pick_elev_or_any()
        dv = t_axes[(w_i * 2 + k) % 4].astype(np.float32)
        wax = t_axes[(w_i * 2 + k + 1) % 4].astype(np.float32)
        probes.append({
            "mode": COMB_FAST_SPIN, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": 0, "g_name": gnames[0], "dir_vec": dv, "world_spin_axis": wax,
        })
    for k in range(n_bound):
        ps = _pick_elev_or_any()
        dv = t_axes[(w_i + k) % 4].astype(np.float32)
        probes.append({
            "mode": COMB_FAST_HIGH_BOUND, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": 0, "g_name": gnames[0], "dir_vec": dv, "world_spin_axis": n0.astype(np.float32),
        })
    for k in range(n_strike):
        ps = _pick_tall() if (k % 2 == 0) else _pick_elev_or_any()
        sync_cpu_state(cpu_env, ps["q"], ps["v"], ps["a"])
        g_pos_all = cpu_env.data.geom_xpos[phys_gids]
        com_p = np.mean(g_pos_all, axis=0)
        g_anch = (com_p - np.dot(com_p - ws_frame["origin"], n0) * n0) if has_surf_b else com_p.copy()
        gl_d = int(distal_geoms[(w_i * 3 + k) % len(distal_geoms)])
        p_limb0 = g_pos_all[gl_d]
        ang = float(rng.uniform(0, 2 * math.pi))
        d_lat = math.cos(ang) * t1 + math.sin(ang) * t2
        h_off = rng.uniform(0.42 * L, 0.86 * L) if has_surf_b else rng.uniform(-0.28 * L, 0.28 * L)
        pad = (g_anch + rng.uniform(0.26 * L, 0.40 * L) * d_lat + h_off * n0).astype(np.float32)
        s_vec = pad.astype(np.float64) - p_limb0
        s_dir = (s_vec / max(float(np.linalg.norm(s_vec)), 1e-4)).astype(np.float32)
        probes.append({
            "mode": COMB_MARTIAL_STRIKE, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": gl_d, "g_name": gnames[gl_d], "dir_vec": s_dir,
            "world_spin_axis": n0.astype(np.float32), "pad_xyz": pad,
        })
    for k in range(n_catch):
        ps = _pick_tall()
        sync_cpu_state(cpu_env, ps["q"], ps["v"], ps["a"])
        g_pos_all = cpu_env.data.geom_xpos[phys_gids]
        com_p = np.mean(g_pos_all, axis=0)
        g_anch = (com_p - np.dot(com_p - ws_frame["origin"], n0) * n0) if has_surf_b else com_p.copy()
        free_distal = [
            int(gd) for gd in distal_geoms
            if (not has_surf_b) or float(np.dot(g_pos_all[int(gd)] - ws_frame["origin"], n0)) >= 0.22 * L
        ]
        if not free_distal:
            free_distal = [int(gd) for gd in distal_geoms]
        gl_d = int(free_distal[(w_i * 2 + k) % len(free_distal)])
        ang = float(rng.uniform(0, 2 * math.pi))
        d_lat = math.cos(ang) * t1 + math.sin(ang) * t2
        h_c = rng.uniform(0.56 * L, 0.82 * L) if has_surf_b else rng.uniform(-0.22 * L, 0.22 * L)
        h_l = rng.uniform(1.10 * L, 1.35 * L) if has_surf_b else rng.uniform(-0.55 * L, 0.55 * L)
        p_catch = g_anch + rng.uniform(0.20 * L, 0.34 * L) * d_lat + h_c * n0
        p_launch = g_anch + rng.uniform(0.95 * L, 1.25 * L) * d_lat + h_l * n0
        t_c = 1.00
        v_launch = (p_catch - p_launch - 0.5 * cpu_env.model.opt.gravity * (t_c ** 2)) / t_c
        probes.append({
            "mode": COMB_BALLISTIC_CATCH, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": gl_d, "g_name": gnames[gl_d], "dir_vec": t1.astype(np.float32),
            "world_spin_axis": n0.astype(np.float32),
            "ball_p0": p_launch.astype(np.float32), "ball_v0": v_launch.astype(np.float32),
        })
    for k in range(n_strange):
        ps = _pick_elev_or_any() if (k % 2 == 0) else posture_bank[stat_indices[int(rng.choice(len(stat_indices), p=p_weights))]]
        probes.append({
            "mode": COMB_STRANGE_FREEZE, "q": ps["q"].copy(), "v": ps["v"].copy(), "a": ps["a"].copy(),
            "g_local": int(ps["g_local"]), "g_name": gnames[int(ps["g_local"])],
            "dir_vec": t1.astype(np.float32), "world_spin_axis": n0.astype(np.float32),
        })
    return arch_feats_gpu, probes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-dir", type=str, default="checkpoints_natural_discovery")
    ap.add_argument("--waves", type=int, default=2, help="Number of 16-slot x 512-spline combinatorial extreme waves")
    ap.add_argument("--skip-empowerment", action="store_true", help="Skip Part 1 policy-conditioned empowerment (use analyze_intrinsic_standby_empowerment.py)")
    ap.add_argument("--focus-frontier", action="store_true", help="Dedicate all 16 slots/wave to StandingPirouette, MartialStrike, BallisticCatch & ExoticFreeze")
    args = ap.parse_args()

    save_dir = Path(args.save_dir)
    resume_pt = save_dir / "checkpoint_resume.pt"
    latest_pt = save_dir / "latest.pt"
    ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
    lat = torch.load(latest_pt, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    posture_bank: list[dict[str, Any]] = ck["posture_bank"]
    skill_archive: list[dict[str, Any]] = ck["skill_archive"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_env = UniversalMjWarpEnv(robot=robot, num_envs=8192, frame_skip=10, action_smoothing=0.55, device=str(device))
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    gnames = morph["geom_names"]
    G = len(phys_gids)

    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, sensor_noise=0.0, randomize_reset=False)
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    scale = measure_body_scale(gpu_env, morph, robot, dt)
    L, pos_tol = float(scale.L_span), float(scale.pos_tol)

    q_home = np.asarray(lat["q_home"], dtype=np.float32)
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)

    policy = SE3MultiGeomActorCritic(int(ck["obs_dim"]), int(lat["act_dim"]), hidden=512).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    # ==================================================================
    # Part 1: Natural Stand-By / Empowerment Hierarchy Across Regimes
    # ==================================================================
    if not args.skip_empowerment:
        log(f"=== PART 1: EVALUATING NATURAL STANDBY / EMPOWERMENT HIERARCHY ({len(posture_bank)} states) ===")
        emp_res = evaluate_standby_empowerment_hierarchy(posture_bank, policy, gpu_env, cpu_env, phys_gids, ws_frame, L, pos_tol, dt)
        emp_png = save_dir / "visual_standby_empowerment_hierarchy.png"
        render_standby_hierarchy_sheet(emp_png, cpu_env, phys_gids, emp_res)

        emp_report = {
            "robot": robot,
            "L_span_m": round(L, 4),
            "regimes": {k: v[:10] for k, v in emp_res["regimes"].items()},
        }
        (save_dir / "EMPOWERMENT_STANDBY_REPORT.json").write_text(json.dumps(emp_report, indent=2), encoding="utf-8")

        stat_p = emp_res["stat_postures"]
        sb_entries = []
        for reg_name, ranked in emp_res["regimes"].items():
            for rk in range(min(3, len(ranked))):
                it = ranked[rk]
                p = stat_p[int(it["posture_idx"])]
                q_s = p["q_seq"] if "q_seq" in p else np.repeat(np.asarray(p["q"], dtype=np.float32)[None, :], 60, axis=0)
                pt_s = p["pt_seq"] if "pt_seq" in p else np.repeat(np.asarray(p["target_xyz"], dtype=np.float32)[None, :], len(q_s), axis=0)
                tg_s = np.repeat(np.asarray(p["target_xyz"], dtype=np.float32)[None, :], len(q_s), axis=0)
                sb_entries.append({
                    "qpos": q_s,
                    "pt": pt_s,
                    "tgt": tg_s,
                    "category": reg_name.lower(),
                    "title": f"[{reg_name} STANDBY #{rk+1}] bodyElev={it['body_elev_m']:.2f}m con={it['world_contacts']} | Reach={it['reach_rate']*100:.1f}% Pain={it['total_pain']:.2f}",
                    "subtitle": f"Empowerment={it['empowerment_bits']:.2f} bits | Fatigue={it['total_fatigue']:.2f} | {it['label']}",
                    "steps": 3000 - len(sb_entries),
                })
        save_playable_bundle_atomic(save_dir / "standby_empowerment_playable.npz", robot, sb_entries)
        log(f"[SAVED STANDBY HIERARCHY] -> {emp_png} & {save_dir / 'standby_empowerment_playable.npz'}")

    # ==================================================================
    # Part 2: Combinatorial Multi-Axis Extreme Tricks & Dynamic Strike/Catch
    # ==================================================================
    log(f"=== PART 2: DISCOVERING COMBINATORIAL EXTREMES & STRIKE/CATCH ({args.waves} waves x 16 probes x 512 splines, focus_frontier={args.focus_frontier}) ===")
    rng = np.random.default_rng(888)
    new_comb_skills: list[dict[str, Any]] = []

    for w_i in range(int(args.waves)):
        arch_feats_gpu, probes = build_archive_local_feats_and_probes(
            posture_bank, cpu_env, gpu_env, phys_gids, gnames, ws_frame, q_home, L, w_i, rng, focus_frontier=bool(args.focus_frontier),
        )
        t_w = time.perf_counter()
        found = run_combinatorial_extreme_wave(
            gpu_env, phys_gids, ws_frame, scale, arch_feats_gpu, probes,
            S=512, H=26, K=7, total_ticks=100, seed=5000 + w_i * 97,
        )
        new_comb_skills.extend(found)
        skill_archive.extend(found)
        log(f"  [COMBINATORIAL WAVE {w_i+1}/{args.waves}] +{len(found)}/16 verified combinatorial tricks in {time.perf_counter()-t_w:.1f}s: {[d['label'] for d in found]}")

    # Save updated archive & render per-category combinatorial visual audit sheet!
    ck["skill_archive"] = skill_archive
    atomic_torch_save(ck, resume_pt)

    # Combine ALL combinatorial skills across archive (previous + newly discovered) for complete showcase!
    comb_cats = [
        "STANDING_UPRIGHT_PIROUETTE",
        "HIGH_PIROUETTE_SPIN",
        "AERIAL_FLIP_OR_CARTWHEEL",
        "FAST_SPIN_TUMBLE",
        "HIGH_BOUNDING_STRIDE",
        "MARTIAL_STRIKE",
        "BALLISTIC_CATCH",
        "STRANGE_EXOTIC_FREEZE",
    ]
    all_comb_skills = [s for s in skill_archive if s.get("skill_type") in comb_cats]

    if all_comb_skills:
        comb_ranked = sorted(all_comb_skills, key=lambda s: -float(s["score"]))
        play_comb = []
        seen_comb_cat: dict[str, int] = {}
        for sk in comb_ranked:
            cat = sk["skill_type"]
            if seen_comb_cat.get(cat, 0) >= 5:
                continue
            seen_comb_cat[cat] = seen_comb_cat.get(cat, 0) + 1
            qs = sk["q_seq"]
            tg_arr = sk["tgt_seq"] if "tgt_seq" in sk else np.repeat(np.asarray(sk["target_xyz"], dtype=np.float32)[None, :], len(qs), axis=0)
            play_comb.append({
                "qpos": qs,
                "pt": sk["pt_seq"],
                "tgt": tg_arr,
                "category": cat.lower(),
                "title": f"[{cat}] {sk['label']}",
                "subtitle": "250Hz Thermodynamic Work-Energy Verified (fp64 CPU, xfrc_applied===0)",
                "steps": 4000 - len(play_comb),
            })
        save_playable_bundle_atomic(save_dir / "combinatorial_tricks_playable.npz", robot, play_comb)

        # Also refresh `discovered_skills_playable.npz` with all categories (v1 + new combinatorial categories!)
        all_ranked = sorted(skill_archive, key=lambda s: -float(s.get("score", 0.0)))
        seen_c: dict[str, int] = {}
        all_entries = []
        for sk in all_ranked:
            cat = sk["skill_type"]
            if seen_c.get(cat, 0) >= 5:
                continue
            seen_c[cat] = seen_c.get(cat, 0) + 1
            qs = sk["q_seq"]
            tg_arr = sk["tgt_seq"] if "tgt_seq" in sk else np.repeat(np.asarray(sk["target_xyz"], dtype=np.float32)[None, :], len(qs), axis=0)
            all_entries.append({
                "qpos": qs,
                "pt": sk["pt_seq"],
                "tgt": tg_arr,
                "category": cat.lower(),
                "title": f"[{cat}] {sk['label']}",
                "subtitle": f"fp64 CPU verified xfrc_applied===0 ({len(qs)*dt:.2f}s)",
                "steps": 5000 - len(all_entries),
            })
        save_playable_bundle_atomic(save_dir / "discovered_skills_playable.npz", robot, all_entries)

        # Render 1 row per combinatorial skill category!
        c_rows = []
        for cat in comb_cats:
            cands = [s for s in comb_ranked if s["skill_type"] == cat]
            if not cands:
                continue
            top = cands[0]
            tgt = top["target_xyz"] if cat in ("MARTIAL_STRIKE", "BALLISTIC_CATCH") else None
            c_rows.append(
                render_clip_filmstrip_row(
                    cpu_env.model, top["q_seq"], f"[{cat} (n={len(cands)})] {top['label']}",
                    target_xyz=tgt, active_mj_gid=phys_gids[int(top["g_local"])], n_frames=7,
                )
            )
        if c_rows:
            sheet = Image.new("RGB", (c_rows[0].width, sum(r.height for r in c_rows)), (12, 15, 20))
            y = 0
            for r in c_rows:
                sheet.paste(r, (0, y))
                y += r.height
            sheet.save(save_dir / "visual_combinatorial_tricks.png")
            log(f"[SAVED COMBINATORIAL TRICKS] -> {save_dir / 'visual_combinatorial_tricks.png'} & {save_dir / 'combinatorial_tricks_playable.npz'} (categories={list(seen_comb_cat.keys())})")

    cpu_env.close()


if __name__ == "__main__":
    main()
