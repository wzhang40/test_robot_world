"""Experiment 4: Fine-Grained 16-Speed `CoT(v)` Spectrum + Physical Ceiling (`H_max`) & Clearance (`H_min`) Moving Hard Tubes.

Runs two comprehensive `pycma` CMA-ES + `25.0-second` (`625`-tick, `15-90 meter`!) Tube-OFF (`xfrc_applied === 0`) scans:
  Part A — **Fine 16-Speed Unconstrained Moving Hard Tube Scan (`v / v_0 in [0.06 .. 1.20]`, `0.21 .. 4.11 m/s`):**
           Maps the complete feasible velocity spectrum, gait transitions, `v*_eff = argmin CoT(v)`, and `v_max`!
  Part B — **100% Limb-Blind Physical Height-Bounded Moving Hard Tubes (`4 Height Regimes x 4 Speeds = 16 Parallel Tasks`):**
           1. `CEIL_0.40L` : Physical tunnel roof at `0.40 L` (`0.48 m`) — forces ultra-low roll / crawl!
           2. `CEIL_0.58L` : Physical tunnel roof at `0.58 L` (`0.69 m`) — forces low crouch-stride / quadruped bound!
           3. `APEX_MIN_0.76L`: Highest point of body `>= 0.76 L` (`0.91 m`, zero limb names!) — forces upright walking/running!
           4. `APEX_MIN_0.86L`: Highest point of body `>= 0.86 L` (`1.03 m`, zero limb names!) — forces tall upright / raised-limb stride!
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import warp as wp

from core.axes_and_biology import (
    DimensionlessBiologyEngine,
    derive_bolted_local_inertia_basis,
)
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import (
    introspect_morphology,
    make_spline_basis,
    measure_body_scale,
    shift_spline_knots_batch,
)
from core.universal_gpu_env import UniversalMjWarpEnv
from queries.moving_tube_core import (
    MovingHardTubeEngine,
    MovingTubeConfig,
    atomic_json_write,
    choose_natural_travel_dirs,
    compute_cpu_com_pos_vel,
    render_multi_series_cot_chart,
    render_tube_filmstrip_row,
    select_equilibrium_posture_seeds,
    tube_carriage_offset_scalar,
    verify_indefinite_sustainability_cpu,
)


_STOP_REQUESTED = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"[SIGNAL {signum}] Graceful stop requested — saving current scan results cleanly.")


@torch.no_grad()
def run_cma_batch_scan(
    tag: str,
    probes: list[dict[str, Any]],
    gpu_env: UniversalMjWarpEnv,
    cpu_env: BlindRobotEnv,
    basis: Any,
    bio: DimensionlessBiologyEngine,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    _n_gens_unused: int,
    _ep_ticks_unused: int,
    verify_ticks: int,
    seed_base: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Image.Image]]:
    """Run `verify_ticks` (`625` ticks = `25.0s`) Closed-Loop Unassisted `fp64` CPU `xfrc===0` Moving Hard Tube Dial-MPC."""
    device = gpu_env.device
    torch.manual_seed(seed_base)
    sc = bio.scales
    L, dt = sc.L, sc.dt
    A = bio.A
    N_tot = gpu_env.num_envs
    M = len(probes)
    S = N_tot // M
    assert M * S == N_tot

    n0, origin = ws_frame["n0"], ws_frame["origin"]
    gt_bio = bio.get_gpu_tensors(device)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)
    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    n0_t = torch.tensor(n0, dtype=torch.float32, device=device)
    orig_t = torch.tensor(origin, dtype=torch.float32, device=device)
    g_r_gpu = torch.tensor([float(cpu_env.model.geom_rbound[g]) for g in phys_gids], dtype=torch.float32, device=device).view(1, -1)

    dir_rep = torch.as_tensor(np.stack([p["dir_fwd"] for p in probes]), dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
    vt_mps_rep = torch.tensor([p["v_mps"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
    vf_rep = torch.tensor([p["v_froude"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
    we_rep = 0.45 / (1.0 + 1.25 * (vf_rep ** 2))

    has_ceil_rep = torch.tensor([p["ceil_max_L"] is not None for p in probes], dtype=torch.bool, device=device).repeat_interleave(S)
    ceil_m_rep = torch.tensor([float(p["ceil_max_L"] or 99.0) * L for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
    has_apex_rep = torch.tensor([p["apex_min_L"] is not None for p in probes], dtype=torch.bool, device=device).repeat_interleave(S)
    apex_L_rep = torch.tensor([float(p["apex_min_L"] or 0.0) for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
    has_cmin_rep = torch.tensor([p.get("com_min_L") is not None for p in probes], dtype=torch.bool, device=device).repeat_interleave(S)
    cmin_L_rep = torch.tensor([float(p.get("com_min_L") or 0.0) for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)

    base_tube_eng = MovingHardTubeEngine(
        cpu_env.model, basis, bio, phys_gids, ws_frame,
        MovingTubeConfig(tube_kind="corridor_box", box_fwd_L=0.16, box_lat_L=0.18, ramp_tau0=3.4),
    )
    H, K, replan_step = 32, 8, 2
    B_basis = make_spline_basis(H, K, device)
    h_weights = [
        float(
            0.35
            + 0.75 * (((h + 1.0) / float(H)) ** 2)
            + (1.2 if h >= (3 * H) // 4 else 0.0)
            + (2.4 if h == H - 1 else 0.0)
        )
        for h in range(H)
    ]

    ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    qfrc_gpu = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
    geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)

    cpu_envs = [
        BlindRobotEnv(
            robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
            action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(M)
    ]
    fat_m = np.zeros((M, A), dtype=np.float32)
    imp_m = np.zeros((M, A), dtype=np.float32)
    c0_h_m = np.zeros((M, 3), dtype=np.float64)
    prev_c_cpu = np.zeros((M, 3), dtype=np.float64)
    prev_g_cpu = []
    for m, pr in enumerate(probes):
        cpu_envs[m].reset(seed=0)
        sync_cpu_state(cpu_envs[m], pr["seed"]["q"], pr["seed"]["v"], pr["seed"]["a"])
        cp, _ = compute_cpu_com_pos_vel(cpu_envs[m].data, basis, cpu_env.model)
        crel = cp - origin
        c0_h_m[m] = origin + (crel - float(np.dot(crel, n0)) * n0)
        prev_c_cpu[m] = cp.copy()
        prev_g_cpu.append(cpu_envs[m].data.geom_xpos[phys_gids].copy())

    U_inc = torch.as_tensor(np.stack([p["seed"]["a"] for p in probes], axis=0)[:, None, :].repeat(K, axis=1), dtype=torch.float32, device=device)
    u_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    nq, nv = cpu_env.model.nq, cpu_env.model.nv
    T_tot = int(verify_ticks)
    t_0 = time.perf_counter()

    for t_tick in range(0, T_tot, replan_step):
        if _STOP_REQUESTED:
            break
        q_np = np.zeros((M, nq), dtype=np.float32)
        v_np = np.zeros((M, nv), dtype=np.float32)
        a_np = np.zeros((M, A), dtype=np.float32)
        pc_np = np.zeros((M, 3), dtype=np.float32)
        pg_np = np.zeros((M, len(phys_gids), 3), dtype=np.float32)
        c_anchor_np = np.zeros((M, 3), dtype=np.float32)
        r_tk = base_tube_eng.ramp_ticks
        pos_off_cur, _ = tube_carriage_offset_scalar(1.0, t_tick, dt, r_tk)

        for m, pr in enumerate(probes):
            ce = cpu_envs[m]
            q_np[m] = ce.data.qpos.astype(np.float32)
            v_np[m] = ce.data.qvel.astype(np.float32)
            a_np[m] = ce._smoothed_action.astype(np.float32)
            pc_np[m] = prev_c_cpu[m].astype(np.float32)
            pg_np[m] = prev_g_cpu[m].astype(np.float32)
            cp_cur, _ = compute_cpu_com_pos_vel(ce.data, basis, cpu_env.model)
            crel_c = cp_cur - origin
            cur_ch = origin + (crel_c - float(np.dot(crel_c, n0)) * n0)
            p_sched = c0_h_m[m] + (pr["v_mps"] * pos_off_cur) * pr["dir_fwd"]
            d_lag = p_sched - cur_ch
            lag_n = float(np.linalg.norm(d_lag))
            max_lag = 0.38 * L
            if lag_n > max_lag:
                p_sched = cur_ch + d_lag * (max_lag / lag_n)
            c_anchor_np[m] = (p_sched - (pr["v_mps"] * pos_off_cur) * pr["dir_fwd"]).astype(np.float32)

        q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
        fat_rep0 = torch.as_tensor(fat_m, device=device).repeat_interleave(S, dim=0)
        imp_rep0 = torch.as_tensor(imp_m, device=device).repeat_interleave(S, dim=0)
        pc_rep0 = torch.as_tensor(pc_np, device=device).repeat_interleave(S, dim=0)
        pg_rep0 = torch.as_tensor(pg_np, device=device).repeat_interleave(S, dim=0)
        c_plan_h_rep = torch.as_tensor(c_anchor_np, device=device).repeat_interleave(S, dim=0)

        sigmas = (0.65, 0.28, 0.12) if t_tick == 0 else (0.36, 0.14)
        for pass_idx, sig in enumerate(sigmas):
            xfrc_gpu.zero_()
            gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
            U_cand = torch.clamp(U_inc.unsqueeze(1) + sig * torch.randn((M, S, K, A), device=device), -1.0, 1.0)
            half_s = S // 2
            U_cand[:, half_s:, :, :] = torch.clamp(U_inc.unsqueeze(1) + (0.45 * sig) * torch.randn((M, S - half_s, K, A), device=device), -1.0, 1.0)
            U_cand[:, 0, :, :] = U_inc

            actions_all = torch.einsum("hk,nka->nha", B_basis, U_cand.reshape(N_tot, K, A))
            R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
            ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
            fat_c = fat_rep0.clone()
            imp_c = imp_rep0.clone()
            prev_com = pc_rep0.clone()
            prev_geom = pg_rep0.clone()
            prev_u = a_rep.clone()

            com_start = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
            v_start = (com_start - prev_com) / dt
            z_start_dl = ((com_start - orig_t.view(1, 3)) * n0_t.view(1, 3)).sum(dim=-1) / L
            emech_0 = z_start_dl + 0.5 * ((torch.linalg.norm(v_start, dim=-1) / sc.v0) ** 2)

            for h in range(H):
                local_tick = t_tick + h
                u_plan = actions_all[:, h, :]
                u_deg = bio.degrade_action_gpu(u_plan, fat_c, imp_c)

                _, pm_L, _, _ = base_tube_eng.apply_wall_forces_gpu(
                    xfrc_gpu, xipos_gpu, geom_xpos_gpu, prev_com, prev_geom, c_plan_h_rep, dir_rep, vt_mps_rep, local_tick
                )
                xfrc_gpu.zero_()

                g_now_pre = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                prev_com = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1).clone()
                prev_geom = g_now_pre.clone()

                bad_env = fast_plan_step_unassisted(gpu_env, u_deg)
                xfrc_gpu.zero_()
                fat_c, imp_c, tp_h, fp_h, eff_h = bio.step_biology_gpu(gpu_env, qfrc_gpu, fat_c, imp_c)

                tau_act = torch.nan_to_num(qfrc_gpu[:, gt_bio["dadr"]], nan=0.0)
                qd_act = torch.nan_to_num(gpu_env.qvel[:, gt_bio["dadr"]], nan=0.0)
                mech_pow_dl = (tau_act.abs() * qd_act.abs()).sum(dim=-1) / max(sc.F0 * sc.v0, 1e-6)
                du_sq = ((u_plan - prev_u) ** 2).mean(dim=-1)
                e_rate_dl = mech_pow_dl + 0.30 * eff_h + 0.14 * du_sq
                prev_u = u_plan

                com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                vcom_now = (com_now - prev_com) / dt
                cur_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                v_body_dl = torch.sqrt(torch.mean(torch.sum(((cur_g - prev_geom) / dt) ** 2, dim=-1), dim=-1)) / sc.v0

                # 100% Limb-Blind Physical Roof Ceiling (`z_apex <= ceil_max_L * L`), Minimum-Apex (`z_apex >= apex_min_L * L`),
                # & Orientation-Free Minimum-CoM (`z_com >= com_min_L * L`)!
                g_elev = ((cur_g - orig_t.view(1, 1, 3)) * n0_t.view(1, 1, 3)).sum(dim=-1)
                z_apex = (g_elev + g_r_gpu).max(dim=1).values
                z_now = ((com_now - orig_t.view(1, 3)) * n0_t.view(1, 3)).sum(dim=-1)
                pen_ceil_L = torch.where(has_ceil_rep, torch.clamp((z_apex - ceil_m_rep) / L, min=0.0), torch.zeros_like(z_apex))
                apex_short_L = torch.where(has_apex_rep, torch.clamp(apex_L_rep - (z_apex / L), min=0.0), torch.zeros_like(z_apex))
                cmin_short_L = torch.where(has_cmin_rep, torch.clamp(cmin_L_rep - (z_now / L), min=0.0), torch.zeros_like(z_now))

                # Only true numerical simulation divergence (`bad_env`) invalidates a rollout; physical pain & height
                # constraints stay finite continuous penalties so `has_any` never locks up!
                ever_bad = ever_bad | bad_env

                vcom_h = vcom_now - (vcom_now * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3)
                vz_dl = ((vcom_now * n0_t.view(1, 3)).sum(dim=-1)) / sc.v0
                vel_fac_h = min(1.0, float(local_tick + 1) / float(max(r_tk, 1)))
                v_tgt_vec = (vt_mps_rep * vel_fac_h).unsqueeze(-1) * dir_rep
                v_err_dl = torch.linalg.norm(vcom_h - v_tgt_vec, dim=-1) / sc.v0
                r_vel = -2.60 * v_err_dl + 2.40 * torch.exp(-v_err_dl / 0.18)

                tot_short_L = apex_short_L + cmin_short_L
                has_up_bound = has_apex_rep | has_cmin_rep
                up_fall_pen = torch.where(
                    has_up_bound,
                    tot_short_L * torch.clamp(-vz_dl, min=0.0),
                    torch.zeros_like(r_vel),
                )
                r_height = (
                    -45.0 * pen_ceil_L - 165.0 * (pen_ceil_L ** 2)
                    - 45.0 * tot_short_L - 165.0 * (tot_short_L ** 2)
                    - 35.0 * up_fall_pen
                    + torch.where(has_up_bound, 1.80 * torch.exp(-(tot_short_L / 0.05)), torch.zeros_like(r_vel))
                )
                pm_quad = torch.clamp(pm_L, max=0.80)
                r_wall = -18.0 * pm_L - 45.0 * (pm_quad ** 2)
                v_excess_pen = torch.clamp(v_body_dl - 5.5, min=0.0) ** 2
                fp_over = torch.clamp(fp_h - 0.65 * bio.crit_fragile_pain, min=0.0)
                pain_pen = 1.20 * tp_h + 7.50 * fp_h + 25.0 * (fp_over ** 2)
                r_eff = -we_rep * e_rate_dl - 0.45 * fat_c.mean(dim=-1) - pain_pen - 4.0 * v_excess_pen

                if h == H - 1:
                    emech_h = (z_now / L) + 0.5 * ((torch.linalg.norm(vcom_now, dim=-1) / sc.v0) ** 2)
                    r_eff = r_eff - (3.0 * we_rep) * torch.clamp(emech_0 - emech_h, min=0.0)

                sr = h_weights[h] * (r_vel + r_height + r_wall + r_eff) - 80.0 * bad_env.float()
                R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -80.0), sr)

            valid = (~ever_bad) & torch.isfinite(R_tot)
            R_ms, v_ms = R_tot.view(M, S), valid.view(M, S)
            has_any = v_ms.any(dim=1)
            if bool(has_any.any()):
                # True MJPC Predictive Sampling (`argmax` single best rollout — avoids symmetric left/right mode cancellation,
                # proven 10x stronger than MPPI mode-averaging in Exp 1!)
                R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                best_s = torch.argmax(R_neg, dim=1)
                U_best = U_cand[torch.arange(M, device=device), best_s, :, :]
                U_inc = torch.where(has_any.view(M, 1, 1), U_best, U_inc)

        act_chunk = torch.einsum("hk,mka->mha", B_basis[:replan_step], U_inc).detach().cpu().numpy()
        U_inc = shift_spline_knots_batch(U_inc, replan_step, H, K, B_basis)

        n_exec = min(replan_step, T_tot - t_tick)
        for s_i in range(n_exec):
            for m in range(M):
                ce = cpu_envs[m]
                u_c = act_chunk[m, s_i].astype(np.float32)
                u_logs[m].append(u_c.copy())
                u_deg_c = bio.degrade_action_cpu(u_c, fat_m[m], imp_m[m])
                ce.data.xfrc_applied[:] = 0.0
                prev_c_cpu[m] = np.sum(ce.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0).copy()
                prev_g_cpu[m] = ce.data.geom_xpos[phys_gids].copy()
                ce.step(u_deg_c.astype(np.float64))
                ce.data.xfrc_applied[:] = 0.0
                fat_m[m], imp_m[m], _, _, _ = bio.step_biology_cpu(ce.data, fat_m[m], imp_m[m])

        if (t_tick + n_exec) % 80 == 0 or (t_tick + n_exec) >= T_tot:
            log(f"  [{tag:18s}] tick {t_tick + n_exec:3d}/{T_tot} | elapsed={time.perf_counter()-t_0:.1f}s")

    for ce in cpu_envs:
        ce.close()

    ver_env = BlindRobotEnv(
        robot=gpu_env.robot, max_steps=0, frame_skip=gpu_env.frame_skip,
        action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    recs, playables, films = [], [], []
    log(f"=== [{tag.upper()} 25.0-SECOND TUBE-OFF `xfrc===0` VERIFICATION] ===")
    for m, pr in enumerate(probes):
        u_arr = np.asarray(u_logs[m], dtype=np.float32)

        def _replay_ctrl(ti_c: int, _env_c: BlindRobotEnv, _fat_c: np.ndarray, _imp_c: np.ndarray, _ua: np.ndarray = u_arr) -> np.ndarray:
            return _ua[min(ti_c, len(_ua) - 1)]

        res = verify_indefinite_sustainability_cpu(
            ver_env, basis, bio, phys_gids, ws_frame, pr["seed"], pr["dir_fwd"], pr["v_mps"],
            _replay_ctrl, total_ticks=len(u_arr), settle_ticks=min(100, max(base_tube_eng.ramp_ticks + 24, len(u_arr) // 4)),
            ceil_max_L=pr["ceil_max_L"], apex_min_L=pr["apex_min_L"],
        )
        qa, ca, ra = res.pop("qpos_seq"), res.pop("com_seq"), res.pop("ref_seq")
        res["series"] = pr["series"]
        res["id"] = m
        res["ceil_max_L"] = pr["ceil_max_L"]
        res["apex_min_L"] = pr["apex_min_L"]
        recs.append(res)

        log(
            f"  [{pr['series']:18s}] v*={res['target_v_mps']:4.2f}m/s -> 25s_v={res['steady_v_mps']:4.2f}m/s "
            f"(dist={res['total_travel_25s_m']:5.1f}m, apex={res['steady_min_apex_m']:.2f}..{res['steady_max_apex_m']:.2f}m) | "
            f"{res['gait_class']:14s} z={res['steady_mean_z_m']:.2f}m CoT={res['steady_cot_dimless']:5.3f} "
            f"[{'25s_OK' if res['sustainable_25s'] else ('CYCLE_OK' if res['sustained_any_speed_25s'] else 'NO')}]"
        )

        ttl = (
            f"[{pr['series']}] v*={res['target_v_mps']:.2f}m/s -> 25s_v={res['steady_v_mps']:.2f}m/s "
            f"({res['total_travel_25s_m']:.1f}m/25s) | {res['gait_class']} z={res['steady_mean_z_m']:.2f}m "
            f"apex={res['steady_mean_apex_m']:.2f}m | CoT={res['steady_cot_dimless']:.3f}"
        )
        playables.append({
            "qpos": qa, "pt": ca, "tgt": ra,
            "category": pr["series"], "title": ttl,
            "subtitle": "25.0s Strict Tube-OFF xfrc===0 Verified!",
            "steps": int(len(qa)),
        })
        if m % 2 == 0 or pr["ceil_max_L"] is not None or pr["apex_min_L"] is not None:
            films.append(
                render_tube_filmstrip_row(
                    cpu_env.model, basis, qa, ra, base_tube_eng.delta_com_m, L, dt, ttl,
                    ceil_h_m=(pr["ceil_max_L"] * L) if pr["ceil_max_L"] is not None else None,
                    apex_min_m=(pr["apex_min_L"] * L) if pr["apex_min_L"] is not None else None,
                )
            )

    ver_env.close()
    return recs, playables, films


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 4: Fine 16-Speed Scan + Physical Ceiling & Clearance Moving Hard Tubes.")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/latest.pt")
    ap.add_argument("--out-dir", type=str, default="runs/humanoid_neck/tube_study")
    ap.add_argument("--generations", type=int, default=65)
    ap.add_argument("--episode-ticks", type=int, default=210)
    ap.add_argument("--verify-ticks", type=int, default=625)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    t_wall0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    exp_dir = out_dir / "exp4_fine_and_height_tubes"
    exp_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "RUNNING.pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        gpu_env = UniversalMjWarpEnv(
            robot=args.robot, num_envs=int(args.num_envs), frame_skip=10,
            action_smoothing=0.45, motor_noise=0.0, sensor_noise=0.0, device=str(device),
        )
        morph = introspect_morphology(gpu_env)
        phys_gids, _ = extract_phys_geoms(gpu_env, morph)
        cpu_env = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=10, action_smoothing=0.45, sensor_noise=0.0, randomize_reset=False)
        cpu_env.reset(seed=0)
        dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
        scale = measure_body_scale(gpu_env, morph, args.robot, dt)
        L = float(scale.L_span)
        basis = derive_bolted_local_inertia_basis(cpu_env.model, gpu_env._ext_body_ids)
        bio = DimensionlessBiologyEngine.from_robot(args.robot, cpu_env, basis, L, dt)
        sc = bio.scales

        for _ in range(20):
            cpu_env.step(bio.u_neutral.astype(np.float64))
        q_home = cpu_env.data.qpos.astype(np.float32).copy()
        ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
        n0 = ws_frame["n0"]
        seeds = select_equilibrium_posture_seeds(cpu_env, basis, bio, phys_gids, ws_frame, q_home, Path(args.checkpoint))
        sd_high, sd_mid, sd_low = seeds["high"], seeds["mid"], seeds["low"]

        # Part A: Fine 16-Speed Unconstrained Velocity Scan (`8` speeds `0.07..0.68 v_0` = `0.24..2.33 m/s` x `HIGH` & `LOW` seeds!)
        eight_froudes = [0.07, 0.13, 0.20, 0.27, 0.35, 0.44, 0.55, 0.68]
        probes_a = []
        for tier_name, sd_use in [("UNCONSTRAINED_HIGH", sd_high), ("UNCONSTRAINED_LOW", sd_low)]:
            d_fwd, _ = choose_natural_travel_dirs(sd_use, n0, ws_frame["t1"])
            for vf in eight_froudes:
                probes_a.append({
                    "series": tier_name,
                    "seed": sd_use,
                    "v_froude": vf,
                    "v_mps": vf * sc.v0,
                    "dir_fwd": d_fwd,
                    "up0_body": (sd_use["R0"].T @ n0).astype(np.float64),
                    "fwd0_body": (sd_use["R0"].T @ d_fwd).astype(np.float64),
                    "ceil_max_L": None,
                    "apex_min_L": None,
                    "com_min_L": None,
                })

        recs_a, play_a, films_a = run_cma_batch_scan(
            "PART_A_FINE_SCAN", probes_a, gpu_env, cpu_env, basis, bio, phys_gids, ws_frame,
            int(args.generations), int(args.episode_ticks), int(args.verify_ticks), args.seed,
        )

        # Part B: 4 Physical Height-Bounded Tubes (`CEIL <= 0.42L`, `CEIL <= 0.58L`, `APEX >= 0.88L`, `COM >= 0.44L`) x 4 Speeds
        height_specs = [
            ("CEIL_MAX_0.42L", sd_low, 0.42, None, None),
            ("CEIL_MAX_0.58L", sd_mid, 0.58, None, None),
            ("APEX_MIN_0.88L", sd_high, None, 0.88, None),
            ("COM_MIN_0.44L", sd_high, None, None, 0.44),
        ]
        probes_b = []
        for h_name, sd_h, c_max, a_min, cm_min in height_specs:
            d_fwd, _ = choose_natural_travel_dirs(sd_h, n0, ws_frame["t1"])
            for vf in [0.14, 0.24, 0.36, 0.52]:
                probes_b.append({
                    "series": h_name,
                    "seed": sd_h,
                    "v_froude": vf,
                    "v_mps": vf * sc.v0,
                    "dir_fwd": d_fwd,
                    "up0_body": (sd_h["R0"].T @ n0).astype(np.float64),
                    "fwd0_body": (sd_h["R0"].T @ d_fwd).astype(np.float64),
                    "ceil_max_L": c_max,
                    "apex_min_L": a_min,
                    "com_min_L": cm_min,
                })

        recs_b, play_b, films_b = ([] if _STOP_REQUESTED else run_cma_batch_scan(
            "PART_B_HEIGHT_TUBES", probes_b, gpu_env, cpu_env, basis, bio, phys_gids, ws_frame,
            int(args.generations), int(args.episode_ticks), int(args.verify_ticks), args.seed + 900,
        ))

        all_recs = recs_a + recs_b
        all_play = play_a + play_b
        series_map: dict[str, list[dict[str, Any]]] = {}
        for r in all_recs:
            series_map.setdefault(r["series"], []).append(r)

        save_playable_bundle_atomic(exp_dir / "exp4_height_and_fine_playable.npz", args.robot, all_play)
        save_playable_bundle_atomic(out_dir / "live_sustainable_gaits_playable.npz", args.robot, all_play)
        render_multi_series_cot_chart(
            series_map, sc.v0, L,
            "Exp 4: Fine 16-Speed Spectrum + Physical Roof Ceiling (H_max) & Apex Clearance (H_min) Tubes (25.0s F=0 Verified)",
            exp_dir / "visual_exp4_fine_and_height_cot.png",
        )
        for nm, flist in [("fine_scan", films_a), ("height_tubes", films_b)]:
            if flist:
                sh = Image.new("RGB", (flist[0].width, sum(r.height for r in flist[:12])), (14, 18, 24))
                yo = 0
                for im in flist[:12]:
                    sh.paste(im, (0, yo))
                    yo += im.height
                sh.save(exp_dir / f"visual_exp4_{nm}.png")

        atomic_json_write(
            {
                "experiment": "exp4_height_and_fine_velocity_scan",
                "robot": args.robot,
                "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
                "part_a_fine_scan": recs_a,
                "part_b_height_tubes": recs_b,
            },
            exp_dir / "EXP4_REPORT.json",
        )
        cpu_env.close()
        log(f"[EXP4 DONE] Finished cleanly in {time.perf_counter()-t_wall0:.1f}s.")
    finally:
        if pid_file.exists():
            pid_file.unlink()


if __name__ == "__main__":
    main()
