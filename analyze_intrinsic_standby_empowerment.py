"""First-Principles Intrinsic Physical Empowerment & Stand-By Posture Discovery (`analyze_intrinsic_standby_empowerment.py`).

Why does an athlete stand in a bent-knee ready stance instead of lying on the ground — and why does a violent storm
or body malfunction force a shift to a low tripod/crawl?

Unlike policy-limited evaluation (which reflects whatever postures an unfinished RL policy practiced most), true physical
Empowerment (Klyubin, Polani & Nehaniv 2005) is an INTRINSIC property of `(body, world, posture s_i, noise/pain regime)`:
  From each candidate balanced posture `s_i` (`M_p` postures in `posture_bank`), we shoot `K = 112` diverse smooth cubic-spline
  action trajectories (`M_p * K <= 8,192` parallel GPU worlds in ONE batch!) over reaction horizon `T_react = 0.80 s` (`20` ticks)
  under 3 physical regimes:
    1. `CALM_PRECISION`            : `motor_noise = 0.00, gust_force = 0.00 W, pain_w = 0.00, fatigue_w = 0.00`
    2. `BIOLOGICAL_ATHLETIC`       : `motor_noise = 0.08, gust_force = 0.14 W, pain_w = 0.38, fatigue_w = 0.32`
    3. `VIOLENT_STORM_MALFUNCTION` : `motor_noise = 0.32, gust_force = 0.52 W, pain_w = 0.80, fatigue_w = 0.45`

From the `K` resulting physical trajectories `{tau_1, ..., tau_K}` launched from `s_i`, we measure 4 100% body- & axis-agnostic quantities:
  1. `Empowerment_Bits` : Channel capacity proxy `0.5 * log2 det(Cov(Delta_CoM_3D, Max_Reach_3D) / L^2 + eps * I)` across pain-safe rollouts.
  2. `Dome_Coverage`    : Fraction of a uniform 64-point 3D hemisphere/sphere (`[0.10 L .. 1.12 L]`) interceptable by ANY body geom
                          (`min_{k, t, g} ||p_g(t) - p_dome|| <= 1.5 * pos_tol`) within `0.80 s` reaction time!
  3. `Omni_Burst_Disp`  : Mean peak CoM displacement achievable in all 4 orthogonal tangent directions `(+-t1, +-t2)` within `0.80 s` (`/ L`).
  4. `Biological_Cost`  : Universal resting + dynamic pain (`tactile structural overload > 2*tau/r_lever` + `joint-stop ligament overload`)
                          plus metabolic torque fatigue (`mean(u^2)`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
import torch
import warp as wp

from atlas_5k_core import make_spline_basis, measure_body_scale
from blind_env import BlindRobotEnv
from general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from natural_discovery_engine import render_clip_filmstrip_row
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


@torch.no_grad()
def run_intrinsic_empowerment_analysis(save_dir: Path) -> dict[str, Any]:
    resume_pt = save_dir / "checkpoint_resume.pt"
    latest_pt = save_dir / "latest.pt"
    ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
    lat = torch.load(latest_pt, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    stat_p = [p for p in ck["posture_bank"] if not p.get("is_waypoint", False)]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    N = 8192
    gpu_env = UniversalMjWarpEnv(robot=robot, num_envs=N, frame_skip=10, action_smoothing=0.55, device=str(device))
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)

    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, sensor_noise=0.0, randomize_reset=False)
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    scale = measure_body_scale(gpu_env, morph, robot, dt)
    L, pos_tol, A = float(scale.L_span), float(scale.pos_tol), int(scale.act_dim)

    q_home = np.asarray(lat["q_home"], dtype=np.float32)
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    n0, t1, t2 = ws_frame["n0"], ws_frame["t1"], ws_frame["t2"]
    n0_t = torch.as_tensor(n0, dtype=torch.float32, device=device)
    orig_t = torch.as_tensor(ws_frame["origin"], dtype=torch.float32, device=device)
    dirs4_t = torch.as_tensor(np.stack([t1, -t1, t2, -t2], axis=0), dtype=torch.float32, device=device)  # (4, 3)

    if len(stat_p) > 80:
        # Select 80 maximally diverse postures across the entire bank (including latest elevated stands/freezes!)
        from natural_discovery_engine import compute_posture_diversity_weights
        w_div = compute_posture_diversity_weights(stat_p, cpu_env.model, phys_gids, gpu_env._root_body_id, L)
        top_idx = np.argsort(-w_div)[:80]
        stat_p = [stat_p[int(ii)] for ii in sorted(top_idx)]
    M_p = len(stat_p)
    K_spl = N // M_p
    B_tot = M_p * K_spl

    # Measure resting biological pain (`contact overload + ligament joint-stop pain`), fatigue, and world contact count on fp64 CPU
    static_pain = np.zeros(M_p, dtype=np.float64)
    static_fat = np.zeros(M_p, dtype=np.float64)
    static_wcon = np.zeros(M_p, dtype=np.int32)
    for i, p in enumerate(stat_p):
        sync_cpu_state(cpu_env, p["q"], p["v"], p["a"])
        for _ in range(6):
            cpu_env.step(np.asarray(p["a"], dtype=np.float64))
        cp, lp = cpu_env.compute_normal_pain()
        static_pain[i] = cp + lp
        static_fat[i] = float(np.mean(np.square(p["a"])))
        static_wcon[i] = sum(
            1 for ci in range(cpu_env.data.ncon)
            if (int(cpu_env.model.geom_bodyid[cpu_env.data.contact[ci].geom1]) == 0) ^ (int(cpu_env.model.geom_bodyid[cpu_env.data.contact[ci].geom2]) == 0)
        )

    # Uniform 64-point 3D reaction dome (`[0.10 L .. 1.12 L]` elevation, radius up to `0.85 L`) for any-limb interception coverage!
    rng = np.random.default_rng(42)
    dome_pts = []
    while len(dome_pts) < 64:
        v = rng.uniform(-1.05, 1.05, size=3)
        if np.linalg.norm(v) > 1.12 or np.linalg.norm(v) < 0.15:
            continue
        if ws_frame["has_surface"] and v[2] < 0.10:
            continue
        dome_pts.append((v[0] * L * t1 + v[1] * L * t2 + v[2] * L * n0).astype(np.float32))
    dome_rel_t = torch.as_tensor(np.stack(dome_pts, axis=0), dtype=torch.float32, device=device)  # (64, 3)

    H_emp = 20  # 0.80 s reaction horizon (~2.3x gravitational falling time tau = sqrt(L/g)!)
    K_knots = 5
    B_mat = make_spline_basis(H_emp, K_knots, device)

    pq = torch.as_tensor(np.stack([p["q"] for p in stat_p]), dtype=torch.float32, device=device)
    pv = torch.as_tensor(np.stack([p["v"] for p in stat_p]), dtype=torch.float32, device=device)
    pa = torch.as_tensor(np.stack([p["a"] for p in stat_p]), dtype=torch.float32, device=device)

    # Shared bank of `K_spl` diverse smooth motor splines perturbed around each posture's equilibrium `a_hold`!
    torch.manual_seed(2026)
    d_knots = torch.randn((1, K_spl, K_knots, A), device=device)
    # Multi-scale exploration amplitudes (`0.15 .. 0.85`) + slot 0 = pure hold `0.0`!
    scales_k = torch.linspace(0.0, 0.85, K_spl, device=device).view(1, K_spl, 1, 1)
    U_knots = torch.clamp(pa.view(M_p, 1, 1, A) + scales_k * d_knots, -1.0, 1.0)

    r_bids_list = [b for b in range(1, gpu_env.model.nbody) if b not in gpu_env._ext_body_ids]
    r_bids_gpu = torch.tensor(r_bids_list, dtype=torch.long, device=device)
    masses_np = np.array([float(gpu_env.model.body_mass[b]) for b in r_bids_list], dtype=np.float32)
    masses_np /= max(float(masses_np.sum()), 1e-6)
    masses_gpu = torch.as_tensor(masses_np, device=device).view(1, -1, 1)

    rest_touch_t = gpu_env._resting_touch.unsqueeze(0)
    fcap_touch_t = torch.maximum(1.15 * rest_touch_t, gpu_env._touch_f_cap.unsqueeze(0))
    tw_t = gpu_env._touch_body_weight.unsqueeze(0)
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
    root_bid = gpu_env._root_body_id
    bw = float(gpu_env._body_weight_n)

    U_flat = torch.einsum("hk,nka->nha", B_mat, U_knots.reshape(B_tot, K_knots, A))  # (B_tot, H_emp, A)

    # Step 1: Measure INTRINSIC VOLUNTARY SIGNAL CAPABILITY (`noise = 0`) across `K_spl` diverse motor splines!
    qf = pq[0:1].expand(N, -1).clone()
    vf = pv[0:1].expand(N, -1).clone()
    af = pa[0:1].expand(N, -1).clone()
    qf[:B_tot] = pq.repeat_interleave(K_spl, dim=0)
    vf[:B_tot] = pv.repeat_interleave(K_spl, dim=0)
    af[:B_tot] = pa.repeat_interleave(K_spl, dim=0)

    xfrc_gpu.zero_()
    gpu_env.branch_from_snapshots(torch.arange(N, device=device), qf, vf, af)
    com0 = (gpu_env.xpos[:B_tot, r_bids_gpu, :] * masses_gpu).sum(dim=1)
    g_anch = com0 - torch.sum((com0 - orig_t) * n0_t, dim=-1, keepdim=True) * n0_t

    dome_hit_sig = torch.zeros((M_p, 64), dtype=torch.bool, device=device)
    max_dir_sig = torch.zeros((B_tot, 4), dtype=torch.float32, device=device)
    ever_bad_sig = torch.zeros(B_tot, dtype=torch.bool, device=device)
    u_full = torch.zeros((N, A), dtype=torch.float32, device=device)

    for h in range(H_emp):
        u_full.zero_()
        u_full[:B_tot] = U_flat[:, h, :]
        _, _, bd = gpu_env.step(u_full, motor_noise_override=0.0, apply_sensor_noise=False)
        ever_bad_sig = ever_bad_sig | bd[:B_tot] | (gpu_env.qvel[:B_tot].abs().max(dim=-1).values > 38.0)

        cur_g = torch.nan_to_num(geom_xpos_gpu[:B_tot, phys_gids_gpu, :], nan=0.0)
        com_h = (torch.nan_to_num(gpu_env.xpos[:B_tot, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1)
        d_com = (com_h - com0) / max(L, 1e-4)
        proj4 = torch.matmul(d_com, dirs4_t.T)
        max_dir_sig = torch.maximum(max_dir_sig, torch.where(ever_bad_sig.unsqueeze(1), torch.zeros_like(proj4), proj4))

        valid_w = ~ever_bad_sig
        rel_g_m = (cur_g - g_anch.unsqueeze(1)).view(M_p, K_spl * len(phys_gids), 3)
        v_mask_m = valid_w.unsqueeze(1).expand(B_tot, len(phys_gids)).reshape(M_p, K_spl * len(phys_gids))
        d_dome = torch.cdist(rel_g_m, dome_rel_t.unsqueeze(0).expand(M_p, -1, -1))
        d_dome = torch.where(v_mask_m.unsqueeze(-1), d_dome, torch.full_like(d_dome, 99.0))
        dome_hit_sig = dome_hit_sig | (d_dome.min(dim=1).values <= 1.5 * pos_tol)

    sig_end_np = (((torch.nan_to_num(gpu_env.xpos[:B_tot, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1) - com0) / max(L, 1e-4)).view(M_p, K_spl, 3).detach().cpu().numpy()
    sig_valid_np = (~ever_bad_sig.view(M_p, K_spl)).detach().cpu().numpy()
    dome_cov_sig_np = dome_hit_sig.float().mean(dim=1).detach().cpu().numpy()
    burst_sig_np = max_dir_sig.view(M_p, K_spl, 4).max(dim=1).values.mean(dim=1).detach().cpu().numpy()

    sig_covs = []
    for i in range(M_p):
        vp = sig_end_np[i][sig_valid_np[i]]
        sig_covs.append(np.cov(vp.T) + 1e-4 * np.eye(3) if len(vp) >= 6 else 1e-4 * np.eye(3))

    # Step 2: Test `K_spl` COHERENT DISTURBANCE REALIZATIONS (`T_surv = 45` ticks = 1.80s) per posture across Regimes!
    # True Empowerment `I(A; S) = 0.5 * log2 det(I + Cov_signal @ inv(Cov_noise))` (uncontrolled storm motion REDUCES empowerment!)
    T_surv = 45
    regimes = [
        {"name": "CALM_PRECISION", "m_noise": 0.005, "gust_frac": 0.00, "w_pain": 0.00, "w_fat": 0.00},
        {"name": "BIOLOGICAL_ATHLETIC", "m_noise": 0.08, "gust_frac": 0.12, "w_pain": 0.55, "w_fat": 0.45},
        {"name": "VIOLENT_STORM_MALFUNCTION", "m_noise": 0.35, "gust_frac": 0.52, "w_pain": 1.10, "w_fat": 0.50},
    ]

    results_by_reg: dict[str, list[dict[str, Any]]] = {}

    for reg in regimes:
        qf[:B_tot] = pq.repeat_interleave(K_spl, dim=0)
        vf[:B_tot] = pv.repeat_interleave(K_spl, dim=0)
        af[:B_tot] = pa.repeat_interleave(K_spl, dim=0)
        u_hold_b = pa.repeat_interleave(K_spl, dim=0)

        xfrc_gpu.zero_()
        gpu_env.branch_from_snapshots(torch.arange(N, device=device), qf, vf, af)
        com_init_b = (gpu_env.xpos[:B_tot, r_bids_gpu, :] * masses_gpu).sum(dim=1)
        init_elev_b = torch.sum((com_init_b - orig_t) * n0_t, dim=-1) / max(L, 1e-4)

        dyn_pain = torch.zeros(B_tot, dtype=torch.float32, device=device)
        dyn_fat = torch.zeros(B_tot, dtype=torch.float32, device=device)
        min_elev_b = init_elev_b.clone()
        ever_bad = torch.zeros(B_tot, dtype=torch.bool, device=device)

        mn = float(reg["m_noise"])
        gf_n = float(reg["gust_frac"]) * bw
        # Coherent low-frequency wind/ground-shake gusts (AR(1) correlation `rho = 0.88`, ~0.4s gust persistence!)
        gust_vec = torch.zeros((B_tot, 3), dtype=torch.float32, device=device)

        for _ in range(T_surv):
            uh = torch.clamp(u_hold_b + mn * torch.randn_like(u_hold_b), -1.0, 1.0)
            u_full.zero_()
            u_full[:B_tot] = uh
            if gf_n > 0.0:
                gust_vec = 0.88 * gust_vec + math.sqrt(1.0 - 0.88 ** 2) * gf_n * torch.randn((B_tot, 3), device=device)
                xfrc_gpu.zero_()
                xfrc_gpu[:B_tot, root_bid, :3] = gust_vec
            else:
                xfrc_gpu.zero_()

            _, _, bd = gpu_env.step(u_full, motor_noise_override=0.0, apply_sensor_noise=False)
            ever_bad = ever_bad | bd[:B_tot] | (gpu_env.qvel[:B_tot].abs().max(dim=-1).values > 38.0)

            com_h = (torch.nan_to_num(gpu_env.xpos[:B_tot, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1)
            elev_h = torch.sum((com_h - orig_t) * n0_t, dim=-1) / max(L, 1e-4)
            min_elev_b = torch.minimum(min_elev_b, elev_h)

            raw_tc = torch.clamp(gpu_env.sensordata[:B_tot, gpu_env._touch_idx], min=0.0)
            sp_pain = torch.sum(tw_t * torch.clamp(raw_tc - fcap_touch_t, min=0.0) / fcap_touch_t, dim=-1)
            dyn_pain += torch.clamp(sp_pain, 0.0, 25.0)
            dyn_fat += torch.mean(uh ** 2, dim=-1)

        xfrc_gpu.zero_()
        noise_end_np = (((torch.nan_to_num(gpu_env.xpos[:B_tot, r_bids_gpu, :], nan=0.0) * masses_gpu).sum(dim=1) - com_init_b) / max(L, 1e-4)).view(M_p, K_spl, 3).detach().cpu().numpy()
        drop_mat = torch.clamp(init_elev_b - min_elev_b, min=0.0).view(M_p, K_spl).detach().cpu().numpy()
        # A realization "survived without toppling" if its CoM never dropped > 0.14 L and never went NaN!
        survived_mat = ((~ever_bad.view(M_p, K_spl)).detach().cpu().numpy()) & (drop_mat <= 0.14)
        surv_rate_np = survived_mat.mean(axis=1)
        mean_drop_np = drop_mat.mean(axis=1)
        dpain_np = (dyn_pain.view(M_p, K_spl).mean(dim=1) / float(T_surv)).detach().cpu().numpy()
        dfat_np = (dyn_fat.view(M_p, K_spl).mean(dim=1) / float(T_surv)).detach().cpu().numpy()

        ranked: list[dict[str, Any]] = []
        for i, p in enumerate(stat_p):
            # Noise covariance `Cov_noise` across coherent gust realizations + baseline actuator resolution `5e-4 I`
            n_pts = noise_end_np[i]
            cov_noise = np.cov(n_pts.T) + 5e-4 * np.eye(3)
            # True Information-Theoretic Channel Capacity `I(A; S) = 0.5 * log2 det(I + Cov_signal @ inv(Cov_noise))` (bits)!
            snr_mat = np.eye(3) + sig_covs[i] @ np.linalg.inv(cov_noise)
            emp_bits = float(0.5 * np.log2(max(float(np.linalg.det(snr_mat)), 1.0)))
            emp_norm = emp_bits / 4.0

            stab = float(surv_rate_np[i])
            tot_pain = float(0.50 * static_pain[i] + dpain_np[i] + 2.2 * mean_drop_np[i])
            tot_fat = float(0.55 * static_fat[i] + 0.45 * dfat_np[i])

            # Effective Stand-By Utility = Survivable Voluntary Readiness (3D Dome + Omni Burst + SNR Empowerment) - Pain - Fatigue!
            util = float(
                stab * (2.2 * dome_cov_sig_np[i] + 1.5 * burst_sig_np[i] + 0.45 * emp_norm)
                + (0.18 * emp_norm)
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
                "dome_coverage": round(float(dome_cov_sig_np[i]), 4),
                "omni_burst_L": round(float(burst_sig_np[i]), 4),
                "empowerment_bits": round(emp_bits, 3),
                "stability_under_noise": round(stab, 3),
                "total_pain": round(tot_pain, 3),
                "total_fatigue": round(tot_fat, 3),
                "utility": round(util, 4),
            })

        ranked.sort(key=lambda x: -x["utility"])
        results_by_reg[reg["name"]] = ranked
        t0 = ranked[0]
        log(
            f"  [INTRINSIC STANDBY | {reg['name']:25s}] #1: bodyElev={t0['body_elev_m']:.2f}m con={t0['world_contacts']} | "
            f"Dome={t0['dome_coverage']*100:.1f}% Burst={t0['omni_burst_L']:.2f}L SNR_Emp={t0['empowerment_bits']:.2f}b Stab={t0['stability_under_noise']*100:.0f}% "
            f"Pain={t0['total_pain']:.2f} Fat={t0['total_fatigue']:.2f} -> Util={t0['utility']:+.3f} ({t0['label']})"
        )

    # Render 6-row visual hierarchy sheet (Top 2 per regime) + playable .npz!
    rows = []
    play_sb = []
    for reg_name, ranked in results_by_reg.items():
        for rk in range(min(2, len(ranked))):
            it = ranked[rk]
            p = stat_p[int(it["posture_idx"])]
            qs = p["q_seq"] if "q_seq" in p else np.repeat(np.asarray(p["q"], dtype=np.float32)[None, :], 40, axis=0)
            pts = p["pt_seq"] if "pt_seq" in p else np.repeat(np.asarray(p["target_xyz"], dtype=np.float32)[None, :], len(qs), axis=0)
            title = (
                f"[{reg_name} STANDBY #{rk+1}] bodyElev={it['body_elev_m']:.2f}m con={it['world_contacts']} | "
                f"3DDome={it['dome_coverage']*100:.1f}% Burst={it['omni_burst_L']:.2f}L Emp={it['empowerment_bits']:.2f}b Stab={it['stability_under_noise']:.2f} Pain={it['total_pain']:.2f}"
            )
            rows.append(
                render_clip_filmstrip_row(
                    cpu_env.model, qs, title,
                    target_xyz=p.get("target_xyz"), active_mj_gid=phys_gids[int(p["g_local"])], n_frames=6,
                )
            )
            play_sb.append({
                "qpos": qs,
                "pt": pts,
                "tgt": np.repeat(np.asarray(p["target_xyz"], dtype=np.float32)[None, :], len(qs), axis=0),
                "category": reg_name.lower(),
                "title": title,
                "subtitle": f"Intrinsic 0.8s Empowerment & Multi-Task Readiness | {it['label']}",
                "steps": 6000 - len(play_sb),
            })

    out_png = save_dir / "visual_intrinsic_standby_hierarchy.png"
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (12, 15, 20))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(out_png)

    save_playable_bundle_atomic(save_dir / "standby_empowerment_playable.npz", robot, play_sb)
    rep = {"robot": robot, "L_span_m": round(L, 4), "intrinsic_standby_by_regime": {k: v[:10] for k, v in results_by_reg.items()}}
    (save_dir / "INTRINSIC_EMPOWERMENT_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    log(f"[SAVED INTRINSIC STANDBY HIERARCHY] -> {out_png} & {save_dir / 'standby_empowerment_playable.npz'}")
    cpu_env.close()
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-dir", type=str, default="checkpoints_natural_discovery")
    args = ap.parse_args()
    run_intrinsic_empowerment_analysis(Path(args.save_dir))


if __name__ == "__main__":
    main()
