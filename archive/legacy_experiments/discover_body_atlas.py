"""Body-Agnostic Non-ML Capability Atlas Discovery Pipeline (`discover_body_atlas.py`).

Builds a complete, zero-ML/DL/RL capability atlas for ANY MuJoCo robot morphology:
  - Stage 1: Curiosity Hub Discovery (50% puppet-string, 30% Voronoi, 20% contact novelty)
             + closed-loop Dial-MPC stabilization verification.
  - Stage 2: Directed Transition Graph (k-NN + cross-curiosity edges, zero-teleport CPU verified).
  - Stage 3: 8 Guinness/Olympic/Red-Bull Style Extremes (launched from top diverse hubs)
             + Storm Pain Shield vs. Naive Upright Stand comparison at sigma=0.55.
  - Stage 4: 5-Level Noise/Gust/Pain Filtration Hierarchy, Tarjan SCC, Viability Kernel,
             3-Metric Floyd-Warshall APSP, Exact Blahut-Arimoto Empowerment (bits),
             Normalized-Laplacian Spectral Recursive Abstraction, Cycle/Trick Extraction,
             and 6 continuous 0-teleport multi-hop CPU journeys from Birth #0.

Checkpoints saved after every stage (`stage1_hubs.pt` .. `stage4_hierarchy.pt`) plus live atomic
`<save_dir>/highlights.npz` compatible with `watch.py --playable`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch

from blind_env import BlindRobotEnv
from fixed_cube_her_ppo import all_geom_centers_world_cpu, all_geom_centers_world_gpu
from non_ml_atlas_core import (
    NOISE_LEVELS_DEFAULT,
    BodyPhysicalScale,
    apply_gusts_cpu,
    apply_gusts_gpu,
    build_recursive_abstraction,
    calibrate_voronoi_radius,
    compute_com_pos_cpu,
    compute_com_pos_gpu,
    compute_contact_mask_cpu,
    compute_contact_mask_gpu,
    compute_graph_empowerment,
    compute_invariant_psi_cpu,
    compute_invariant_psi_gpu,
    compute_viability_kernel,
    describe_contact_signature,
    dial_mpc_plan_batch,
    extract_cycles_and_tricks,
    floyd_warshall_multi,
    get_touch_sensor_names,
    make_spline_basis,
    measure_body_scale,
    reconstruct_path,
    sanity_bad_mask_gpu,
    save_parameter_registry,
    shift_spline_knots_batch,
    tarjan_scc,
    update_fatigue_cpu,
    update_fatigue_gpu,
)
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "n_waves": 2,
        "beams": 12,
        "splines": 128,
        "max_hubs": 10,
        "wave_ticks": 90,
        "stab_ticks": 30,
        "knn_k": 3,
        "curiosity_edges": 1,
        "edge_ticks": 75,
        "replan_every": 2,
        "ext_sources": 1,
        "ext_ticks": 120,
        "noise_hub_trials": 4,
        "noise_hub_splines": 16,
        "noise_hub_ticks": 45,
        "noise_edge_trials": 6,
        "do_journeys": 2,
    },
    "medium": {
        "n_waves": 8,
        "beams": 16,
        "splines": 256,
        "max_hubs": 32,
        "wave_ticks": 125,
        "stab_ticks": 40,
        "knn_k": 7,
        "curiosity_edges": 3,
        "edge_ticks": 95,
        "replan_every": 2,
        "ext_sources": 3,
        "ext_ticks": 180,
        "noise_hub_trials": 8,
        "noise_hub_splines": 32,
        "noise_hub_ticks": 60,
        "noise_edge_trials": 10,
        "do_journeys": 6,
    },
    "full": {
        "n_waves": 12,
        "beams": 16,
        "splines": 512,
        "max_hubs": 56,
        "wave_ticks": 140,
        "stab_ticks": 44,
        "knn_k": 8,
        "curiosity_edges": 3,
        "edge_ticks": 100,
        "replan_every": 2,
        "ext_sources": 4,
        "ext_ticks": 200,
        "noise_hub_trials": 8,
        "noise_hub_splines": 64,
        "noise_hub_ticks": 60,
        "noise_edge_trials": 10,
        "do_journeys": 6,
    },
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def atomic_save_npz(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def save_live_highlights(
    out_dir: Path,
    robot: str,
    clips: list[dict[str, Any]],
) -> None:
    """Save unified `<save_dir>/highlights.npz` compatible with `watch.py --playable`."""
    if not clips:
        return
    bundle: dict[str, Any] = {"robot": np.array(robot)}
    meta: list[dict[str, Any]] = []
    for idx, c in enumerate(clips):
        key = f"qpos_{idx:03d}"
        bundle[key] = np.asarray(c["qpos"], dtype=np.float32)
        item: dict[str, Any] = {
            "id": int(idx),
            "key": key,
            "category": str(c.get("category", "atlas")),
            "title": str(c.get("title", f"Clip {idx}")),
            "subtitle": str(c.get("subtitle", "")),
            "steps": int(c.get("steps", idx)),
        }
        for opt_k, arr_k in [("target", "target_key"), ("pt", "pt_key"), ("temp", "temp_key")]:
            if opt_k in c and c[opt_k] is not None:
                ak = f"{opt_k}_{idx:03d}"
                bundle[ak] = np.asarray(c[opt_k], dtype=np.float32)
                item[arr_k] = ak
        meta.append(item)
    bundle["metadata_json"] = np.array(json.dumps(meta))
    atomic_save_npz(out_dir / "highlights.npz", bundle)


def make_cpu_envs(robot: str, count: int, frame_skip: int, action_smoothing: float) -> list[BlindRobotEnv]:
    envs = [
        BlindRobotEnv(
            robot=robot,
            max_steps=0,
            frame_skip=frame_skip,
            action_smoothing=action_smoothing,
            sensor_noise=0.0,
            randomize_reset=False,
        )
        for _ in range(count)
    ]
    for e in envs:
        e.reset(seed=0)
    return envs


def set_cpu_snapshot(env: BlindRobotEnv, qpos: np.ndarray, qvel: np.ndarray, smoothed_act: np.ndarray) -> None:
    env.data.qpos[:] = qpos.astype(np.float64)
    env.data.qvel[:] = qvel.astype(np.float64)
    env.data.qacc[:] = 0.0
    env.data.qacc_warmstart[:] = 0.0
    env._smoothed_action[:] = np.clip(smoothed_act.astype(np.float32), -1.0, 1.0)
    mujoco.mj_forward(env.model, env.data)


def parity_check(
    gpu_env: UniversalMjWarpEnv,
    cpu_env: BlindRobotEnv,
    scale: BodyPhysicalScale,
) -> float:
    dev = gpu_env.device
    N = gpu_env.num_envs
    ids = torch.arange(N, dtype=torch.long, device=dev)
    q0 = torch.as_tensor(cpu_env.data.qpos.astype(np.float32), device=dev).unsqueeze(0).expand(N, -1)
    v0 = torch.as_tensor(cpu_env.data.qvel.astype(np.float32), device=dev).unsqueeze(0).expand(N, -1)
    a0 = torch.as_tensor(cpu_env._smoothed_action.astype(np.float32), device=dev).unsqueeze(0).expand(N, -1)
    gpu_env.branch_from_snapshots(ids, q0, v0, a0, q_jitter=0.0, v_jitter=0.0)
    gpu_env.step(torch.zeros((N, scale.act_dim), dtype=torch.float32, device=dev), motor_noise_override=0.0, apply_sensor_noise=False)
    probe = BlindRobotEnv(
        robot=scale.robot, max_steps=0, frame_skip=cpu_env.frame_skip,
        action_smoothing=cpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    probe.reset(seed=0)
    probe.step(np.zeros(scale.act_dim, dtype=np.float32))
    q_diff = float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - probe.data.qpos)))
    probe.close()
    return q_diff


def snapshot_metrics_cpu(
    env: BlindRobotEnv,
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    touch_names: list[str],
) -> dict[str, Any]:
    r_bids = morph["robot_bids_list"]
    com = compute_com_pos_cpu(env.data, env.model, morph)
    g_pts = all_geom_centers_world_cpu(env.data, r_bids, morph["geom_link_idx_np"], morph["geom_pos_np"])
    max_gz = float(g_pts[:, 2].max())
    min_bz = float(env.data.xpos[r_bids, 2].min())
    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        root_spd = float(np.linalg.norm(env.data.qvel[r0 : r0 + 3]))
    else:
        root_spd = 0.0
    c_mask = compute_contact_mask_cpu(env.data, gpu_env, scale)
    c_sig = describe_contact_signature(c_mask, touch_names)
    psi = compute_invariant_psi_cpu(env.data, gpu_env, morph, scale)
    return {
        "qpos": env.data.qpos.astype(np.float32).copy(),
        "qvel": env.data.qvel.astype(np.float32).copy(),
        "smoothed_act": env._smoothed_action.astype(np.float32).copy(),
        "psi": psi,
        "com_z": float(com[2]),
        "max_geom_z": max_gz,
        "min_body_z": min_bz,
        "root_spd": root_spd,
        "contact_mask": c_mask.astype(np.uint8),
        "contact_sig": c_sig,
        "contact_count": int(c_mask.sum()),
    }


def _hub_is_novel(psi_cand: np.ndarray, hubs: list[dict[str, Any]], vor_rad: float) -> bool:
    if not hubs:
        return True
    dists = [float(np.linalg.norm(psi_cand - h["psi"])) for h in hubs]
    return min(dists) >= vor_rad


# ======================================================================
# STAGE 1: Curiosity Hub Discovery + Stabilization Verification
# ======================================================================

def run_stage1_hubs(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    touch_names: list[str],
    out_dir: Path,
    clips: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dev = gpu_env.device
    M = cfg["beams"]
    S = cfg["splines"]
    H = scale.H_mpc
    K = scale.K_knots
    B = make_spline_basis(H, K, dev)
    replan_every = cfg["replan_every"]
    gnames = morph["geom_names"]
    G = len(gnames)
    rng = np.random.default_rng(args.seed + 101)

    cpu_envs = make_cpu_envs(args.robot, M, args.frame_skip, args.action_smoothing)
    home_q = cpu_envs[0].data.qpos.astype(np.float32).copy()
    home_v = cpu_envs[0].data.qvel.astype(np.float32).copy()
    home_a = cpu_envs[0]._smoothed_action.astype(np.float32).copy()

    # Auto-calibrate voronoi_rad from physics probes
    vor_rad, r_fun = calibrate_voronoi_radius(gpu_env, morph, scale, home_q, home_v, home_a)
    save_parameter_registry(scale, out_dir)
    log(f"Stage 1 start | auto-calibrated voronoi_rad={vor_rad:.3f}, r_funnel={r_fun:.3f} (L={scale.L_span:.3f}m, tau_0={scale.tau_0:.3f}s, v_0={scale.v_0:.3f}m/s, H={H})")

    # Hub #0 = Settled Birth #0 home state (zero-action settle so contacts are real, not mid-air spawn)
    zero_u = np.zeros(scale.act_dim, dtype=np.float32)
    for _ in range(25):
        cpu_envs[0].step(zero_u)
    h0 = snapshot_metrics_cpu(cpu_envs[0], gpu_env, morph, scale, touch_names)
    h0["id"] = 0
    h0["origin"] = "birth_home"
    h0["hold_stable"] = True
    h0["hold_drift"] = 0.0
    h0["hold_spd"] = float(h0["root_spd"])
    h0["hold_pain"] = 0.0
    h0["hold_action"] = np.zeros(scale.act_dim, dtype=np.float32)
    pool: list[dict[str, Any]] = [h0]
    visit_counts: list[int] = [0]
    contact_counts = Counter([h0["contact_sig"]])
    g_end = 3 + 3 * scale.n_links + scale.act_dim
    pool_cap = 3 * cfg["max_hubs"]

    def _feat_pot(psi_vec: np.ndarray, com_z_val: float, w_pot: float = 2.5) -> np.ndarray:
        return np.concatenate([psi_vec[:g_end], np.array([w_pot * com_z_val / scale.L_span], dtype=np.float32)])

    total_sim_steps = 0
    total_nans = 0
    t0 = time.perf_counter()

    # 4-way body-agnostic beam roles: altitude_unpinned (37.5%), puppet_3d (25%), voronoi (18.75%), contact (18.75%)
    n_alt = max(1, int(round(0.375 * M)))
    n_puppet = max(1, int(round(0.25 * M)))
    n_vor = max(1, int(round(0.1875 * M)))
    n_cnt = max(0, M - n_alt - n_puppet - n_vor)
    beam_types = (["altitude"] * n_alt) + (["puppet"] * n_puppet) + (["voronoi"] * n_vor) + (["contact"] * n_cnt)

    H_stab = min(26, H)
    B_stab = make_spline_basis(H_stab, K, dev)

    for w_idx in range(cfg["n_waves"]):
        # Compute pairwise pool distance for frontier source selection
        p_feats = np.stack([_feat_pot(h["psi"], h["com_z"], 2.5) for h in pool], axis=0)
        if len(pool) > 1:
            p_dmat = np.linalg.norm(p_feats[:, None, :] - p_feats[None, :, :], axis=-1)
            np.fill_diagonal(p_dmat, 1e9)
            p_min_d = np.min(p_dmat, axis=1)
        else:
            p_min_d = np.zeros(len(pool), dtype=np.float32)
        f_scores = np.array(
            [
                2.2 * (pool[i]["com_z"] / scale.L_span) + 0.45 * float(p_min_d[i]) - 0.40 * float(visit_counts[i])
                for i in range(len(pool))
            ],
            dtype=np.float64,
        )
        top_frontier = np.argsort(-f_scores)

        # Frontier source selection: 25% Hub #0, 50% highest frontier score, 25% uniform random
        src_ids: list[int] = []
        for bi in range(M):
            if w_idx == 0 or len(pool) == 1:
                pick = 0
            else:
                u_r = float(rng.random())
                if u_r < 0.25:
                    pick = 0
                elif u_r < 0.75:
                    rank_k = int(rng.integers(0, min(len(pool), max(3, len(pool) // 3))))
                    pick = int(top_frontier[rank_k])
                else:
                    pick = int(rng.integers(0, len(pool)))
            src_ids.append(pick)
            visit_counts[pick] += 1
            hs = pool[pick]
            set_cpu_snapshot(cpu_envs[bi], hs["qpos"], hs["qvel"], hs["smoothed_act"])

        # Beam targets
        part_ids = np.zeros(M, dtype=np.int64)
        targets = np.zeros((M, 3), dtype=np.float32)
        alt_is_com = np.zeros(M, dtype=bool)
        alt_tz = np.zeros(M, dtype=np.float32)
        for bi in range(M):
            if beam_types[bi] == "altitude":
                if bi == 0:
                    alt_is_com[bi] = True
                    alt_tz[bi] = float(scale.z_floor + rng.uniform(0.35 * scale.L_span, 0.80 * scale.L_span))
                else:
                    part_ids[bi] = int(rng.integers(0, G))
                    alt_tz[bi] = float(scale.z_floor + rng.uniform(0.20 * scale.L_span, 1.08 * scale.L_span))
            elif beam_types[bi] == "puppet":
                gi = int(rng.integers(0, G))
                part_ids[bi] = gi
                rx = float(cpu_envs[bi].data.xpos[gpu_env._root_body_id, 0])
                ry = float(cpu_envs[bi].data.xpos[gpu_env._root_body_id, 1])
                rad = float(rng.uniform(0.15 * scale.L_span, 1.15 * scale.L_span))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                tz = float(scale.z_floor + rng.uniform(0.04 * scale.L_span, 1.08 * scale.L_span))
                targets[bi] = [rx + rad * math.cos(ang), ry + rad * math.sin(ang), tz]

        w_part = torch.as_tensor(part_ids, device=dev).repeat_interleave(S)
        w_tgt = torch.as_tensor(targets, device=dev).repeat_interleave(S, dim=0)
        w_alt_com = torch.as_tensor(alt_is_com, device=dev).repeat_interleave(S)
        w_alt_tz = torch.as_tensor(alt_tz, device=dev).repeat_interleave(S)
        ar_n = torch.arange(M * S, dtype=torch.long, device=dev)
        is_alt_w = torch.tensor([t == "altitude" for t in beam_types], device=dev).repeat_interleave(S)
        is_puppet_w = torch.tensor([t == "puppet" for t in beam_types], device=dev).repeat_interleave(S)
        is_vor_w = torch.tensor([t == "voronoi" for t in beam_types], device=dev).repeat_interleave(S)

        hub_psi_gpu = torch.as_tensor(np.stack([h["psi"] for h in pool], axis=0), dtype=torch.float32, device=dev)
        common_sig = contact_counts.most_common(1)[0][0]
        common_masks = [h["contact_mask"] for h in pool if h["contact_sig"] == common_sig]
        common_mask_gpu = torch.as_tensor(common_masks[0].astype(np.float32), device=dev).unsqueeze(0)

        U_mean = torch.zeros((M, K, scale.act_dim), dtype=torch.float32, device=dev)
        q_trace_sample: list[np.ndarray] = []

        t_tick = 0
        while t_tick < cfg["wave_ticks"]:
            q_m = torch.as_tensor(np.stack([ce.data.qpos.astype(np.float32) for ce in cpu_envs]), device=dev)
            v_m = torch.as_tensor(np.stack([ce.data.qvel.astype(np.float32) for ce in cpu_envs]), device=dev)
            a_m = torch.as_tensor(np.stack([ce._smoothed_action.astype(np.float32) for ce in cpu_envs]), device=dev)

            def cost_step(h: int, pain: torch.Tensor, fatigue: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
                wh = ((h + 1) / float(H)) ** 2
                g_pts = all_geom_centers_world_gpu(gpu_env.xpos, gpu_env.xquat, morph["geom_link_idx"], morph["geom_pos"])
                pt = g_pts[ar_n, w_part]
                com_z_raw = compute_com_pos_gpu(gpu_env, morph)[:, 2]
                com_w = com_z_raw / scale.L_span

                # Unpinned altitude cost: beam 0 drives CoM altitude; others drive chosen geom altitude
                z_cur = torch.where(w_alt_com, com_z_raw, pt[:, 2])
                if gpu_env._has_freejoint:
                    r0 = gpu_env._root_dof_adr
                    h_spd = torch.linalg.norm(gpu_env.qvel[:, r0 : r0 + 2], dim=-1) / scale.v_0
                else:
                    h_spd = torch.zeros_like(com_w)
                c_alt = wh * (4.8 * (z_cur - w_alt_tz).abs() / scale.L_span) + 0.04 * h_spd + 0.03 * pain + 0.04 * fatigue

                # Pinned 3D puppet reach cost
                d_tgt = torch.linalg.norm(pt - w_tgt, dim=-1) / scale.L_span
                c_pup = wh * (4.0 * d_tgt) + 0.04 * pain + 0.06 * fatigue

                # Voronoi cost: maximize min distance to pool + gravitational potential bonus
                psi_w = compute_invariant_psi_gpu(gpu_env, morph, scale)
                d_hub = torch.cdist(psi_w, hub_psi_gpu).min(dim=1).values
                c_vor = wh * (-2.2 * torch.clamp(d_hub, max=4.0) - 0.90 * com_w) + 0.05 * pain + 0.05 * fatigue

                # Contact novelty cost
                if scale.n_touch > 0:
                    cm = compute_contact_mask_gpu(gpu_env, scale).float()
                    c_ham = (cm - common_mask_gpu).abs().mean(dim=-1)
                else:
                    c_ham = torch.zeros_like(d_tgt)
                c_cnt = wh * (-2.5 * c_ham - 1.1 * torch.clamp(d_hub, max=3.5)) + 0.05 * pain + 0.04 * fatigue

                return torch.where(
                    is_alt_w,
                    c_alt,
                    torch.where(is_puppet_w, c_pup, torch.where(is_vor_w, c_vor, c_cnt)),
                )

            sigs = [0.85, 0.50, 0.25] if t_tick == 0 else [0.55, 0.18]
            U_mean, _, ss, nc = dial_mpc_plan_batch(
                gpu_env, morph, scale, q_m, v_m, a_m, U_mean, M, S, H, B, sigs, cost_step
            )
            total_sim_steps += ss
            total_nans += nc

            act_plan = torch.einsum("hk,mka->mha", B, U_mean).detach().cpu().numpy()
            n_exec = min(replan_every, cfg["wave_ticks"] - t_tick)
            for si in range(n_exec):
                for bi in range(M):
                    cpu_envs[bi].step(act_plan[bi, si])
                q_trace_sample.append(cpu_envs[0].data.qpos.astype(np.float32).copy())
                t_tick += 1
            U_mean = shift_spline_knots_batch(U_mean, n_exec, H, K, B)

        # Warm-started closed-loop stabilization targeting zero-velocity geometric posture + CoM altitude
        psi_refs_np = np.stack([compute_invariant_psi_cpu(ce.data, gpu_env, morph, scale) for ce in cpu_envs])
        psi_geom_refs = torch.as_tensor(psi_refs_np[:, :g_end], dtype=torch.float32, device=dev)
        com_z_refs_np = np.array(
            [float(compute_com_pos_cpu(ce.data, ce.model, morph)[2]) for ce in cpu_envs], dtype=np.float32
        )
        com_z_refs = torch.as_tensor(com_z_refs_np, dtype=torch.float32, device=dev)

        U_stab = U_mean.clone()
        stab_acts: list[list[np.ndarray]] = [[] for _ in range(M)]
        stab_pains: list[list[float]] = [[] for _ in range(M)]
        stab_spds: list[list[float]] = [[] for _ in range(M)]
        st_tick = 0
        while st_tick < cfg["stab_ticks"]:
            q_m = torch.as_tensor(np.stack([ce.data.qpos.astype(np.float32) for ce in cpu_envs]), device=dev)
            v_m = torch.as_tensor(np.stack([ce.data.qvel.astype(np.float32) for ce in cpu_envs]), device=dev)
            a_m = torch.as_tensor(np.stack([ce._smoothed_action.astype(np.float32) for ce in cpu_envs]), device=dev)
            psi_geom_ref_w = psi_geom_refs.repeat_interleave(S, dim=0)
            com_z_ref_w = com_z_refs.repeat_interleave(S)

            def cost_stab(h: int, pain: torch.Tensor, fatigue: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
                psi_w = compute_invariant_psi_gpu(gpu_env, morph, scale)
                d_geom = torch.linalg.norm(psi_w[:, :g_end] - psi_geom_ref_w, dim=-1)
                com_err = (compute_com_pos_gpu(gpu_env, morph)[:, 2] - com_z_ref_w).abs() / scale.L_span
                if gpu_env._has_freejoint:
                    r0 = gpu_env._root_dof_adr
                    spd = torch.linalg.norm(gpu_env.qvel[:, r0 : r0 + 3], dim=-1) / scale.v_0
                else:
                    spd = torch.zeros_like(d_geom)
                j_spd = gpu_env.qvel[:, gpu_env._j_dof_adrs].abs().mean(dim=-1) * scale.tau_0
                return 2.8 * d_geom + 3.8 * com_err + 1.2 * spd + 0.35 * j_spd + 0.20 * pain + 0.12 * fatigue

            U_stab, _, ss, nc = dial_mpc_plan_batch(
                gpu_env, morph, scale, q_m, v_m, a_m, U_stab, M, S, H_stab, B_stab, [0.30, 0.08], cost_stab
            )
            total_sim_steps += ss
            total_nans += nc
            act_s = torch.einsum("hk,mka->mha", B_stab, U_stab).detach().cpu().numpy()
            n_exec = min(2, cfg["stab_ticks"] - st_tick)
            for si in range(n_exec):
                for bi in range(M):
                    cpu_envs[bi].step(act_s[bi, si])
                    stab_acts[bi].append(act_s[bi, si].copy())
                    if gpu_env._has_freejoint:
                        r0 = gpu_env._root_dof_adr
                        sp = float(np.linalg.norm(cpu_envs[bi].data.qvel[r0 : r0 + 3]))
                    else:
                        sp = 0.0
                    stab_spds[bi].append(sp)
                    p_val = 0.0
                    if scale.n_touch > 0:
                        t_idx = gpu_env._touch_idx.detach().cpu().numpy()
                        rt = np.maximum(cpu_envs[bi].data.sensordata[t_idx], 0.0)
                        p_val = float(np.sum(np.maximum(rt - 1.5 * scale.weight_n, 0.0) / max(scale.weight_n, 1.0)) * 3.0)
                    stab_pains[bi].append(min(p_val, 15.0))
                st_tick += 1
            U_stab = shift_spline_knots_batch(U_stab, n_exec, H_stab, K, B_stab)

        # Admit stabilized, novel candidates into pool (using 0.68 * voronoi_rad in potential-augmented posture space)
        added = 0
        fallback_best: tuple[float, dict[str, Any], int] | None = None
        for bi in range(M):
            if len(pool) >= pool_cap:
                break
            m_end = snapshot_metrics_cpu(cpu_envs[bi], gpu_env, morph, scale, touch_names)
            if not np.all(np.isfinite(m_end["qpos"])) or m_end["min_body_z"] < scale.z_floor - 0.025:
                continue
            if m_end["root_spd"] > 5.0 * scale.v_0:
                continue
            cand_feat = _feat_pot(m_end["psi"], m_end["com_z"], 2.5)
            pool_feats = [_feat_pot(h["psi"], h["com_z"], 2.5) for h in pool]
            min_dp = min(float(np.linalg.norm(cand_feat - pf)) for pf in pool_feats)
            if min_dp < 0.68 * vor_rad:
                continue
            end_d_geom = float(np.linalg.norm(m_end["psi"][:g_end] - psi_refs_np[bi, :g_end]))
            mean_last12_spd = float(np.mean(stab_spds[bi][-12:])) if stab_spds[bi] else float(m_end["root_spd"])
            com_err_end = abs(m_end["com_z"] - float(com_z_refs_np[bi]))
            is_stable = (
                (mean_last12_spd <= 1.6 * scale.v_calm)
                and (com_err_end <= 0.12 * scale.L_span)
                and (end_d_geom <= 0.95 * vor_rad)
            )
            m_end["origin"] = beam_types[bi]
            m_end["hold_stable"] = bool(is_stable)
            m_end["hold_drift"] = round(end_d_geom, 4)
            m_end["hold_spd"] = round(mean_last12_spd, 4)
            m_end["hold_pain"] = round(float(np.mean(stab_pains[bi])) if stab_pains[bi] else 0.0, 4)
            m_end["hold_action"] = (
                np.mean(np.stack(stab_acts[bi][-12:], axis=0), axis=0).astype(np.float32)
                if stab_acts[bi]
                else np.zeros(scale.act_dim, dtype=np.float32)
            )
            if is_stable:
                m_end["id"] = len(pool)
                pool.append(m_end)
                visit_counts.append(0)
                contact_counts[m_end["contact_sig"]] += 1
                added += 1
            elif len(pool) < 4:
                score_fb = m_end["com_z"] / scale.L_span - 0.5 * mean_last12_spd
                if fallback_best is None or score_fb > fallback_best[0]:
                    fallback_best = (score_fb, m_end, bi)

        if added == 0 and len(pool) < 4 and fallback_best is not None:
            fb_m = fallback_best[1]
            fb_m["id"] = len(pool)
            pool.append(fb_m)
            visit_counts.append(0)
            contact_counts[fb_m["contact_sig"]] += 1
            added += 1

        max_com = max(h["com_z"] for h in pool)
        max_gz = max(h["max_geom_z"] for h in pool)
        n_stab = sum(1 for h in pool if h["hold_stable"])
        log(
            f"  [S1 wave {w_idx+1:02d}/{cfg['n_waves']:02d}] +{added} pool -> pool={len(pool)} "
            f"(stable={n_stab}, contacts={len(contact_counts)}, maxCoM={max_com:.3f}m, maxG={max_gz:.3f}m, "
            f"elapsed={time.perf_counter()-t0:.0f}s)"
        )
        if w_idx % 3 == 0 and q_trace_sample:
            clips.append({
                "category": "stage1_curiosity",
                "title": f"Wave {w_idx+1}: Unpinned Altitude Discovery",
                "subtitle": f"pool={len(pool)} maxCoM={max_com:.2f}m maxG={max_gz:.2f}m",
                "steps": w_idx + 1,
                "qpos": np.stack(q_trace_sample, axis=0),
            })
            save_live_highlights(out_dir, args.robot, clips)

    # End-of-Stage-1 Farthest-Point Sampling (FPS) in (psi_geom, 3.0 * com_z / L_span)
    pool_size = len(pool)
    if pool_size > cfg["max_hubs"]:
        fps_feats = np.stack([_feat_pot(h["psi"], h["com_z"], 3.0) for h in pool], axis=0)
        selected = [0]
        hi_idx = int(np.argmax([h["com_z"] for h in pool]))
        if hi_idx != 0:
            selected.append(hi_idx)
        sel_set = set(selected)
        while len(selected) < cfg["max_hubs"]:
            d_to_sel = np.min(
                np.stack([np.linalg.norm(fps_feats - fps_feats[s], axis=1) for s in selected], axis=1),
                axis=1,
            )
            for s in sel_set:
                d_to_sel[s] = -1.0
            nxt_i = int(np.argmax(d_to_sel))
            selected.append(nxt_i)
            sel_set.add(nxt_i)
        hubs = []
        for new_id, old_i in enumerate(selected):
            hc = dict(pool[old_i])
            hc["id"] = new_id
            hubs.append(hc)
        log(f"  [S1 FPS] Selected {len(hubs)} diverse hubs from pool={pool_size} (maxCoM={max(h['com_z'] for h in hubs):.3f}m, maxG={max(h['max_geom_z'] for h in hubs):.3f}m)")
    else:
        hubs = []
        for new_id, h in enumerate(pool):
            hc = dict(h)
            hc["id"] = new_id
            hubs.append(hc)

    for ce in cpu_envs:
        ce.close()
    sel_contacts = len(set(h["contact_sig"] for h in hubs))
    stats = {
        "n_hubs": len(hubs),
        "pool_size": pool_size,
        "n_stable_hubs": sum(1 for h in hubs if h["hold_stable"]),
        "unique_contact_modes": sel_contacts,
        "pool_unique_contact_modes": len(contact_counts),
        "max_com_z": round(max(h["com_z"] for h in hubs), 4),
        "max_geom_z": round(max(h["max_geom_z"] for h in hubs), 4),
        "voronoi_rad": round(vor_rad, 4),
        "r_funnel": round(r_fun, 4),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "sim_steps": int(total_sim_steps),
        "nan_count": int(total_nans),
    }
    return hubs, stats


# ======================================================================
# STAGE 2: Directed Transition Graph Discovery (Zero-Teleport CPU)
# ======================================================================

def run_stage2_graph(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    hubs: list[dict[str, Any]],
    out_dir: Path,
    clips: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dev = gpu_env.device
    nh = len(hubs)
    g_end = 3 + 3 * scale.n_links + scale.act_dim
    feat_mat = np.stack(
        [np.concatenate([h["psi"][:g_end], np.array([2.0 * h["com_z"] / scale.L_span], dtype=np.float32)]) for h in hubs],
        axis=0,
    )
    dmat = np.linalg.norm(feat_mat[:, None, :] - feat_mat[None, :, :], axis=-1)
    top_hi_ids = np.argsort([-h["com_z"] for h in hubs])[: min(4, nh)].tolist()
    rng = np.random.default_rng(args.seed + 202)

    # Select candidate directed edges: k-NN in potential-augmented posture + cross-curiosity (incl. >=1 top-4 CoM_z hub)
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for u in range(nh):
        order = np.argsort(dmat[u])
        knn = [int(v) for v in order if v != u][: cfg["knn_k"]]
        far_pool = [int(v) for v in order if v != u and int(v) not in knn]
        cur: list[int] = []
        hi_cands = [v for v in top_hi_ids if v != u and v not in knn]
        if hi_cands and cfg["curiosity_edges"] > 0:
            cur.append(int(rng.choice(hi_cands)))
        rem_pool = [v for v in far_pool if v not in cur]
        need = max(0, cfg["curiosity_edges"] - len(cur))
        if rem_pool and need > 0:
            cur.extend(rng.choice(rem_pool, size=min(need, len(rem_pool)), replace=False).tolist())
        for v in knn + cur:
            if (u, v) not in seen:
                seen.add((u, v))
                pairs.append((u, v))

    log(f"Stage 2 start | {len(pairs)} candidate directed edges across {nh} hubs (r_funnel={scale.r_funnel:.3f})")
    M_max = cfg["beams"]
    S = cfg["splines"]
    H = scale.H_mpc
    K = scale.K_knots
    B = make_spline_basis(H, K, dev)
    replan_every = cfg["replan_every"]
    edge_ticks = cfg["edge_ticks"]

    cpu_envs = make_cpu_envs(args.robot, M_max, args.frame_skip, args.action_smoothing)
    edges: list[dict[str, Any]] = []
    total_sim_steps = 0
    total_nans = 0
    t0 = time.perf_counter()

    n_batches = (len(pairs) + M_max - 1) // M_max
    for b_idx in range(n_batches):
        batch = pairs[b_idx * M_max : (b_idx + 1) * M_max]
        nb = len(batch)
        # Pad unused slots up to M_max with duplicate of last pair
        batch_pad = batch + [batch[-1]] * (M_max - nb)
        tgt_psis = np.stack([hubs[v]["psi"] for _, v in batch_pad], axis=0)
        tgt_gpu = torch.as_tensor(tgt_psis, dtype=torch.float32, device=dev)
        tgt_w = tgt_gpu.repeat_interleave(S, dim=0)
        tgt_com_z_gpu = torch.as_tensor(np.array([hubs[v]["com_z"] for _, v in batch_pad], dtype=np.float32), device=dev)
        tgt_com_z_w = tgt_com_z_gpu.repeat_interleave(S)

        for bi, (u, _) in enumerate(batch_pad):
            hu = hubs[u]
            set_cpu_snapshot(cpu_envs[bi], hu["qpos"], hu["qvel"], hu["smoothed_act"])

        start_xy = [cpu_envs[bi].data.xpos[gpu_env._root_body_id, :2].copy() for bi in range(M_max)]
        U_mean = torch.zeros((M_max, K, scale.act_dim), dtype=torch.float32, device=dev)
        act_traces: list[list[np.ndarray]] = [[] for _ in range(nb)]
        q_traces: list[list[np.ndarray]] = [[] for _ in range(nb)]
        min_d = [999.0] * nb
        best_t = [edge_ticks] * nb
        pain_sum = [0.0] * nb
        fat_val = [0.0] * nb
        calm_hits = [0] * nb
        settled_tick = [-1] * nb

        t_tick = 0
        while t_tick < edge_ticks:
            cur_ds = [
                float(np.linalg.norm(compute_invariant_psi_cpu(cpu_envs[bi].data, gpu_env, morph, scale) - tgt_psis[bi]))
                for bi in range(M_max)
            ]
            # Early-stop whole batch once all real edges settled for >= 8 ticks inside funnel
            if all(settled_tick[bi] >= 0 for bi in range(nb)):
                break
            close_m = torch.tensor([cd <= 1.15 * scale.r_funnel for cd in cur_ds], device=dev)
            close_w = close_m.repeat_interleave(S)

            q_m = torch.as_tensor(np.stack([ce.data.qpos.astype(np.float32) for ce in cpu_envs]), device=dev)
            v_m = torch.as_tensor(np.stack([ce.data.qvel.astype(np.float32) for ce in cpu_envs]), device=dev)
            a_m = torch.as_tensor(np.stack([ce._smoothed_action.astype(np.float32) for ce in cpu_envs]), device=dev)

            def cost_edge(h: int, pain: torch.Tensor, fatigue: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
                wh = torch.where(close_w, torch.ones_like(pain), torch.full_like(pain, ((h + 1) / float(H)) ** 2))
                psi_w = compute_invariant_psi_gpu(gpu_env, morph, scale)
                d_to = torch.linalg.norm(psi_w - tgt_w, dim=-1)
                if gpu_env._has_freejoint:
                    r0 = gpu_env._root_dof_adr
                    spd = torch.linalg.norm(gpu_env.qvel[:, r0 : r0 + 3], dim=-1) / scale.v_0
                else:
                    spd = torch.zeros_like(d_to)
                c_calm = torch.where(close_w, 0.85 * spd, 0.05 * spd)
                com_err = (compute_com_pos_gpu(gpu_env, morph)[:, 2] - tgt_com_z_w).abs() / scale.L_span
                return wh * (3.2 * d_to + 2.2 * com_err) + c_calm + 0.08 * pain + 0.06 * fatigue

            sigs = [0.80, 0.45, 0.20] if t_tick == 0 else [0.45, 0.14]
            U_mean, _, ss, nc = dial_mpc_plan_batch(
                gpu_env, morph, scale, q_m, v_m, a_m, U_mean, M_max, S, H, B, sigs, cost_edge
            )
            total_sim_steps += ss
            total_nans += nc

            act_plan = torch.einsum("hk,mka->mha", B, U_mean).detach().cpu().numpy()
            n_exec = min(replan_every, edge_ticks - t_tick)
            for si in range(n_exec):
                for bi in range(M_max):
                    cpu_envs[bi].step(act_plan[bi, si])
                    if bi < nb:
                        act_traces[bi].append(act_plan[bi, si].copy())
                        q_traces[bi].append(cpu_envs[bi].data.qpos.astype(np.float32).copy())
                        psi_cur = compute_invariant_psi_cpu(cpu_envs[bi].data, gpu_env, morph, scale)
                        d_cur = float(np.linalg.norm(psi_cur - tgt_psis[bi]))
                        if d_cur < min_d[bi]:
                            min_d[bi] = d_cur
                            best_t[bi] = t_tick + 1
                        fat_val[bi] = update_fatigue_cpu(fat_val[bi], cpu_envs[bi]._smoothed_action, scale.dt, scale.tau_fat)
                        if d_cur <= scale.r_funnel:
                            calm_hits[bi] += 1
                            if calm_hits[bi] >= 8 and settled_tick[bi] < 0:
                                settled_tick[bi] = t_tick + 1
                        else:
                            calm_hits[bi] = 0
                t_tick += 1
            U_mean = shift_spline_knots_batch(U_mean, n_exec, H, K, B)

        # Record verified transitions
        for bi, (u, v) in enumerate(batch):
            end_psi = compute_invariant_psi_cpu(cpu_envs[bi].data, gpu_env, morph, scale)
            end_d = float(np.linalg.norm(end_psi - tgt_psis[bi]))
            end_xy = cpu_envs[bi].data.xpos[gpu_env._root_body_id, :2]
            disp = float(np.linalg.norm(end_xy - start_xy[bi]))
            # Rough contact pain proxy via touch forces over body weight
            if scale.n_touch > 0:
                t_idx = gpu_env._touch_idx.detach().cpu().numpy()
                peak_f = float(np.max(np.maximum(cpu_envs[bi].data.sensordata[t_idx], 0.0)))
                risk_p = max(0.0, (peak_f / max(scale.weight_n, 1.0)) - 1.5) * 0.5
            else:
                risk_p = 0.0
            succ = (settled_tick[bi] >= 0) or (end_d <= scale.r_funnel * 1.05) or (min_d[bi] <= 0.85 * scale.r_funnel)
            t_used = float(settled_tick[bi] if settled_tick[bi] >= 0 else best_t[bi]) * scale.dt
            # Store action sequence only for successful edges (keeps checkpoint lean)
            e_rec: dict[str, Any] = {
                "src": int(u),
                "dst": int(v),
                "success": bool(succ),
                "p_succ": 1.0 if succ else 0.0,
                "min_dist": round(float(min_d[bi]), 4),
                "end_dist": round(float(end_d), 4),
                "time_s": round(max(scale.dt, t_used), 3),
                "energy_fatigue": round(float(fat_val[bi]) * t_used + 0.05, 4),
                "risk_pain": round(float(risk_p + 0.02 * t_used), 4),
                "disp_m": round(disp, 4),
                "settled_tick": int(settled_tick[bi]),
            }
            if succ:
                cut = settled_tick[bi] if settled_tick[bi] > 0 else len(act_traces[bi])
                e_rec["u_seq"] = np.stack(act_traces[bi][:cut], axis=0).astype(np.float32)
                e_rec["q_seq"] = np.stack(q_traces[bi][:cut], axis=0).astype(np.float32)
                edges.append(e_rec)

        if (b_idx + 1) % max(1, n_batches // 8) == 0 or (b_idx + 1) == n_batches:
            log(
                f"  [S2 batch {b_idx+1:02d}/{n_batches:02d}] verified_edges={len(edges)} "
                f"(attempt={min((b_idx+1)*M_max, len(pairs))}/{len(pairs)}, elapsed={time.perf_counter()-t0:.0f}s)"
            )

    for ce in cpu_envs:
        ce.close()
    stats = {
        "attempted_edges": len(pairs),
        "verified_edges": len(edges),
        "success_rate": round(len(edges) / max(len(pairs), 1), 4),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "sim_steps": int(total_sim_steps),
        "nan_count": int(total_nans),
    }
    return edges, stats


# ======================================================================
# STAGE 3: 8 Guinness / Olympic / Red-Bull Extremes + Storm Comparison
# ======================================================================

EXTREME_NAMES: list[str] = [
    "high_jump_airborne",
    "high_reach_peak",
    "sprint_distance",
    "acrobatic_flip_trick",
    "breakdance_yaw_spin",
    "inverted_handstand",
    "limbo_low_crawl",
    "storm_pain_shield",
]


def _pick_diverse_source_hubs(hubs: list[dict[str, Any]], k: int) -> list[int]:
    """Pick `k` diverse hubs starting from Birth #0 and highest CoM hub."""
    picks = [0]
    hi_id = int(np.argmax([h["com_z"] for h in hubs]))
    if hi_id not in picks:
        picks.append(hi_id)
    psi_mat = np.stack([h["psi"] for h in hubs], axis=0)
    while len(picks) < min(k, len(hubs)):
        dmin = np.min(
            np.stack([np.linalg.norm(psi_mat - psi_mat[p], axis=1) for p in picks], axis=1),
            axis=1,
        )
        for p in picks:
            dmin[p] = -1.0
        picks.append(int(np.argmax(dmin)))
    return picks


def run_stage3_extremes(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    hubs: list[dict[str, Any]],
    out_dir: Path,
    clips: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    dev = gpu_env.device
    src_hub_ids = _pick_diverse_source_hubs(hubs, cfg["ext_sources"])
    hi_hub_id = int(np.argmax([h["com_z"] for h in hubs]))
    psi_hi_gpu = torch.as_tensor(hubs[hi_hub_id]["psi"], dtype=torch.float32, device=dev).unsqueeze(0)

    # Batch up to 16 runs at a time (`len(EXTREME_NAMES) * len(src_hub_ids)`)
    jobs: list[tuple[str, int, float]] = []
    for ext in EXTREME_NAMES:
        n_sig = 0.55 if ext == "storm_pain_shield" else 0.0
        for sh in src_hub_ids:
            jobs.append((ext, sh, n_sig))
    # Always append the naive upright stand in storm baseline!
    jobs.append(("naive_stand_in_storm", hi_hub_id, 0.55))

    M_max = cfg["beams"]
    S = cfg["splines"]
    H = min(36, scale.H_mpc + 4)
    K = scale.K_knots
    B = make_spline_basis(H, K, dev)
    ext_ticks = cfg["ext_ticks"]
    replan_every = 2 if args.preset == "full" else 3

    cpu_envs = make_cpu_envs(args.robot, M_max, args.frame_skip, args.action_smoothing)
    rng_cpu = np.random.default_rng(args.seed + 303)
    all_runs: list[dict[str, Any]] = []
    total_sim_steps = 0
    total_nans = 0
    t0 = time.perf_counter()

    log(f"Stage 3 start | {len(jobs)} extreme runs from diverse hubs {src_hub_ids} (H={H}, T={ext_ticks})")

    # Run non-storm extremes first, then storm extremes in dedicated noise_sigma_env=0.55 batches
    clean_jobs = [j for j in jobs if j[2] == 0.0]
    storm_jobs = [j for j in jobs if j[2] > 0.0]
    job_batches: list[tuple[list[tuple[str, int, float]], float]] = []
    for i in range(0, len(clean_jobs), M_max):
        job_batches.append((clean_jobs[i : i + M_max], 0.0))
    for i in range(0, len(storm_jobs), M_max):
        job_batches.append((storm_jobs[i : i + M_max], 0.55))

    for b_idx, (batch, env_sig) in enumerate(job_batches):
        nb = len(batch)
        batch_pad = batch + [batch[-1]] * (M_max - nb)

        for bi, (_, sh, _) in enumerate(batch_pad):
            hs = hubs[sh]
            set_cpu_snapshot(cpu_envs[bi], hs["qpos"], hs["qvel"], hs["smoothed_act"])

        start_xy_gpu = torch.as_tensor(
            np.stack([ce.data.xpos[gpu_env._root_body_id, :2].astype(np.float32) for ce in cpu_envs]),
            device=dev,
        ).repeat_interleave(S, dim=0)
        start_xy_cpu = [ce.data.xpos[gpu_env._root_body_id, :2].copy() for ce in cpu_envs]

        U_mean = torch.zeros((M_max, K, scale.act_dim), dtype=torch.float32, device=dev)
        q_tr: list[list[np.ndarray]] = [[] for _ in range(nb)]
        metrics_tr: list[dict[str, list[float]]] = [
            {"com_z": [], "max_gz": [], "air": [], "disp": [], "pain": [], "yaw_rate": [], "pr_rate": [], "min_bz": []}
            for _ in range(nb)
        ]

        job_names = [j[0] for j in batch_pad]
        t_tick = 0
        while t_tick < ext_ticks:
            q_m = torch.as_tensor(np.stack([ce.data.qpos.astype(np.float32) for ce in cpu_envs]), device=dev)
            v_m = torch.as_tensor(np.stack([ce.data.qvel.astype(np.float32) for ce in cpu_envs]), device=dev)
            a_m = torch.as_tensor(np.stack([ce._smoothed_action.astype(np.float32) for ce in cpu_envs]), device=dev)

            def cost_ext(h: int, pain: torch.Tensor, fatigue: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
                com = compute_com_pos_gpu(gpu_env, morph)
                com_z = com[:, 2] / scale.L_span
                g_pts = all_geom_centers_world_gpu(gpu_env.xpos, gpu_env.xquat, morph["geom_link_idx"], morph["geom_pos"])
                max_gz = g_pts[:, :, 2].max(dim=-1).values / scale.L_span
                xy = gpu_env.xpos[:, gpu_env._root_body_id, :2]
                disp = torch.linalg.norm(xy - start_xy_gpu, dim=-1) / scale.L_span
                c_mask = compute_contact_mask_gpu(gpu_env, scale)
                n_cont = c_mask.sum(dim=-1)
                airborne = (n_cont == 0).float()

                if gpu_env._has_freejoint:
                    r0 = gpu_env._root_dof_adr
                    ang_v = gpu_env.qvel[:, r0 + 3 : r0 + 6]
                    yaw_r = ang_v[:, 2].abs() * scale.tau_0
                    pr_r = torch.linalg.norm(ang_v[:, :2], dim=-1) * scale.tau_0
                else:
                    yaw_r = torch.zeros_like(com_z)
                    pr_r = torch.zeros_like(com_z)

                psi_w = compute_invariant_psi_gpu(gpu_env, morph, scale)
                d_hi = torch.linalg.norm(psi_w - psi_hi_gpu, dim=-1)

                out = torch.zeros_like(com_z)
                for bi in range(M_max):
                    sl = slice(bi * S, (bi + 1) * S)
                    nm = job_names[bi]
                    if nm == "high_jump_airborne":
                        out[sl] = -5.5 * (com_z[sl] * (0.25 + 1.75 * airborne[sl])) + 0.04 * pain[sl]
                    elif nm == "high_reach_peak":
                        out[sl] = -6.0 * max_gz[sl] + 0.02 * pain[sl]
                    elif nm == "sprint_distance":
                        out[sl] = -4.5 * disp[sl] + 0.04 * pain[sl] + 0.03 * fatigue[sl]
                    elif nm == "acrobatic_flip_trick":
                        out[sl] = -2.2 * pr_r[sl] * (0.4 + 1.2 * airborne[sl]) - 1.5 * com_z[sl] + 0.03 * pain[sl]
                    elif nm == "breakdance_yaw_spin":
                        out[sl] = -2.5 * yaw_r[sl] + 0.04 * pain[sl]
                    elif nm == "inverted_handstand":
                        far_bonus = torch.clamp(d_hi[sl] - 1.2, min=-1.5, max=0.6)
                        out[sl] = -4.0 * com_z[sl] - 2.0 * far_bonus + 0.12 * pain[sl] + 0.12 * fatigue[sl]
                    elif nm == "limbo_low_crawl":
                        low_pen = 45.0 * torch.clamp(max_gz[sl] - 0.30, min=0.0)
                        out[sl] = -4.0 * disp[sl] + low_pen + 0.06 * pain[sl]
                    elif nm == "storm_pain_shield":
                        out[sl] = 2.8 * pain[sl] + 0.35 * fatigue[sl] + 0.25 * pr_r[sl]
                    elif nm == "naive_stand_in_storm":
                        out[sl] = 3.5 * d_hi[sl] + 0.20 * pain[sl]
                return out

            sigs = [0.85, 0.50, 0.20] if t_tick == 0 else ([0.65, 0.25, 0.08] if args.preset == "full" else [0.60, 0.20])
            U_mean, _, ss, nc = dial_mpc_plan_batch(
                gpu_env, morph, scale, q_m, v_m, a_m, U_mean, M_max, S, H, B, sigs, cost_ext, noise_sigma_env=env_sig
            )
            total_sim_steps += ss
            total_nans += nc

            act_plan = torch.einsum("hk,mka->mha", B, U_mean).detach().cpu().numpy()
            n_exec = min(replan_every, ext_ticks - t_tick)
            for si in range(n_exec):
                for bi in range(M_max):
                    act_u = act_plan[bi, si].copy()
                    if batch_pad[bi][2] > 0.0:
                        act_u = np.clip(act_u + 0.45 * batch_pad[bi][2] * rng_cpu.standard_normal(scale.act_dim), -1.0, 1.0)
                        apply_gusts_cpu(cpu_envs[bi].data, gpu_env, scale, batch_pad[bi][2], rng_cpu)
                    cpu_envs[bi].step(act_u)
                    if bi < nb:
                        d_c = cpu_envs[bi].data
                        r_bids = morph["robot_bids_list"]
                        com_z = float(compute_com_pos_cpu(d_c, cpu_envs[bi].model, morph)[2])
                        gp = all_geom_centers_world_cpu(d_c, r_bids, morph["geom_link_idx_np"], morph["geom_pos_np"])
                        mgz = float(gp[:, 2].max())
                        mbz = float(d_c.xpos[r_bids, 2].min())
                        cm = compute_contact_mask_cpu(d_c, gpu_env, scale)
                        dp = float(np.linalg.norm(d_c.xpos[gpu_env._root_body_id, :2] - start_xy_cpu[bi]))
                        p_val = 0.0
                        if scale.n_touch > 0:
                            t_idx = gpu_env._touch_idx.detach().cpu().numpy()
                            rt = np.maximum(d_c.sensordata[t_idx], 0.0)
                            p_val = float(np.sum(np.maximum(rt - 1.5 * scale.weight_n, 0.0) / max(scale.weight_n, 1.0)) * 3.0)
                        if gpu_env._has_freejoint:
                            r0 = gpu_env._root_dof_adr
                            yr = abs(float(d_c.qvel[r0 + 5]))
                            prr = float(np.linalg.norm(d_c.qvel[r0 + 3 : r0 + 5]))
                        else:
                            yr, prr = 0.0, 0.0
                        mt = metrics_tr[bi]
                        mt["com_z"].append(com_z)
                        mt["max_gz"].append(mgz)
                        mt["air"].append(1.0 if not np.any(cm) else 0.0)
                        mt["disp"].append(dp)
                        mt["pain"].append(min(p_val, 15.0))
                        mt["yaw_rate"].append(yr)
                        mt["pr_rate"].append(prr)
                        mt["min_bz"].append(mbz)
                        q_tr[bi].append(d_c.qpos.astype(np.float32).copy())
                t_tick += 1
            U_mean = shift_spline_knots_batch(U_mean, n_exec, H, K, B)

        for bi, (nm, sh, nsig) in enumerate(batch):
            mt = metrics_tr[bi]
            air_arr = np.array(mt["air"])
            com_arr = np.array(mt["com_z"])
            air_peak_com = float(np.max(com_arr[air_arr > 0.5])) if np.any(air_arr > 0.5) else 0.0
            rec = {
                "name": nm,
                "src_hub": int(sh),
                "noise_sigma": float(nsig),
                "peak_com_z": round(float(np.max(mt["com_z"])), 4),
                "peak_airborne_com_z": round(air_peak_com, 4),
                "airborne_ticks": int(np.sum(air_arr)),
                "peak_geom_z": round(float(np.max(mt["max_gz"])), 4),
                "max_disp_m": round(float(np.max(mt["disp"])), 4),
                "low_crawl_disp_m": round(float(np.max(np.array(mt["disp"]) * (np.array(mt["max_gz"]) <= 0.34 * scale.L_span))), 4),
                "cum_yaw_deg": round(float(np.sum(mt["yaw_rate"]) * scale.dt * 180.0 / math.pi), 1),
                "cum_flip_deg": round(float(np.sum(mt["pr_rate"]) * scale.dt * 180.0 / math.pi), 1),
                "mean_pain": round(float(np.mean(mt["pain"])), 4),
                "max_pain": round(float(np.max(mt["pain"])), 4),
                "min_body_z": round(float(np.min(mt["min_bz"])), 4),
                "qpos": np.stack(q_tr[bi], axis=0),
            }
            all_runs.append(rec)

    for ce in cpu_envs:
        ce.close()

    # Select champion run per extreme name
    def score_key(r: dict[str, Any]) -> float:
        nm = r["name"]
        if nm == "high_jump_airborne":
            return r["peak_airborne_com_z"] if r["airborne_ticks"] > 0 else -1.0
        if nm == "high_reach_peak":
            return r["peak_geom_z"]
        if nm == "sprint_distance":
            return r["max_disp_m"]
        if nm == "acrobatic_flip_trick":
            return r["cum_flip_deg"]
        if nm == "breakdance_yaw_spin":
            return r["cum_yaw_deg"]
        if nm == "inverted_handstand":
            return r["peak_com_z"] - 0.1 * r["mean_pain"]
        if nm == "limbo_low_crawl":
            return r["low_crawl_disp_m"] - 3.0 * max(0.0, r["peak_geom_z"] - 0.36 * scale.L_span)
        if nm in ("storm_pain_shield", "naive_stand_in_storm"):
            return -r["mean_pain"]
        return 0.0

    champions: dict[str, dict[str, Any]] = {}
    for nm in EXTREME_NAMES + ["naive_stand_in_storm"]:
        cands = [r for r in all_runs if r["name"] == nm]
        if cands:
            best = max(cands, key=score_key)
            champions[nm] = best
            log(
                f"  [S3 {nm:<22}] from hub#{best['src_hub']:02d} | peakCoM={best['peak_com_z']:.3f}m "
                f"air={best['airborne_ticks']} peakG={best['peak_geom_z']:.3f}m disp={best['max_disp_m']:.2f}m "
                f"flip={best['cum_flip_deg']:.0f}deg yaw={best['cum_yaw_deg']:.0f}deg pain={best['mean_pain']:.2f}"
            )
            clips.append({
                "category": "extreme",
                "title": f"Extreme: {nm}",
                "subtitle": f"hub#{best['src_hub']} peakG={best['peak_geom_z']:.2f}m disp={best['max_disp_m']:.2f}m pain={best['mean_pain']:.2f}",
                "steps": 100 + len(champions),
                "qpos": best["qpos"],
            })
    save_live_highlights(out_dir, args.robot, clips)

    stats = {
        "total_runs": len(all_runs),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "sim_steps": int(total_sim_steps),
        "nan_count": int(total_nans),
    }
    return {"champions": champions, "src_hub_ids": src_hub_ids}, stats


# ======================================================================
# STAGE 4: Noise Hierarchy, Graph Analysis, Abstraction & 0-TP Journeys
# ======================================================================

def _rollout_cpu_edge_journey(
    env: BlindRobotEnv,
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    node_path: list[int],
    edge_lookup: dict[tuple[int, int], dict[str, Any]],
    hubs: list[dict[str, Any]],
    noise_schedule: list[tuple[int, float]] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Execute a continuous 0-teleport multi-hop CPU journey following stored transitions."""
    env.reset(seed=0)
    q_trace: list[np.ndarray] = [env.data.qpos.astype(np.float32).copy()]
    pain_trace: list[float] = [0.0]
    sig_trace: list[float] = [0.0]
    tick = 0
    for i in range(len(node_path) - 1):
        u, v = node_path[i], node_path[i + 1]
        e = edge_lookup.get((u, v))
        if e is None or "u_seq" not in e:
            continue
        u_seq = e["u_seq"]
        for t in range(len(u_seq)):
            sig = 0.0
            if noise_schedule is not None:
                for t_start, s_val in noise_schedule:
                    if tick >= t_start:
                        sig = s_val
            act = u_seq[t].copy()
            if sig > 0.0 and rng is not None:
                act = np.clip(act + 0.45 * sig * rng.standard_normal(scale.act_dim), -1.0, 1.0)
                apply_gusts_cpu(env.data, gpu_env, scale, sig, rng)
            env.step(act)
            p_val = 0.0
            if scale.n_touch > 0:
                t_idx = gpu_env._touch_idx.detach().cpu().numpy()
                rt = np.maximum(env.data.sensordata[t_idx], 0.0)
                p_val = float(np.sum(np.maximum(rt - 1.5 * scale.weight_n, 0.0) / max(scale.weight_n, 1.0)) * 3.0)
            q_trace.append(env.data.qpos.astype(np.float32).copy())
            pain_trace.append(min(p_val, 15.0))
            sig_trace.append(sig)
            tick += 1
    return np.stack(q_trace, axis=0), pain_trace, sig_trace


def run_stage4_hierarchy(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    hubs: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    extremes_data: dict[str, Any],
    out_dir: Path,
    clips: list[dict[str, Any]],
) -> dict[str, Any]:
    dev = gpu_env.device
    nh = len(hubs)
    psi_mat = np.stack([h["psi"] for h in hubs], axis=0)
    sigmas = NOISE_LEVELS_DEFAULT
    t0 = time.perf_counter()

    log(f"Stage 4 start | 5-level noise stress-test ({sigmas}) on {nh} hubs & ALL {len(edges)} verified edges")

    # 4A. Hub survival under noise using warm-shifted closed-loop GPU MPPI stabilization
    hub_survive: dict[float, list[float]] = {}
    hub_mean_pain: dict[float, list[float]] = {}
    n_tr = cfg["noise_hub_trials"]
    S_h = cfg["noise_hub_splines"]
    H_h = min(18, scale.H_mpc)
    K_h = 5
    B_h = make_spline_basis(H_h, K_h, dev)
    h_ticks = cfg["noise_hub_ticks"]
    g_end = 3 + 3 * scale.n_links + scale.act_dim

    # Chunk hubs to stay within GPU world budget (<= gpu_env.num_envs)
    max_probs = max(1, gpu_env.num_envs // (n_tr * S_h))
    hub_q_all = torch.as_tensor(np.stack([h["qpos"] for h in hubs], axis=0), dtype=torch.float32, device=dev)
    hub_v_all = torch.as_tensor(np.stack([h["qvel"] for h in hubs], axis=0), dtype=torch.float32, device=dev)
    hub_a_all = torch.as_tensor(np.stack([h["smoothed_act"] for h in hubs], axis=0), dtype=torch.float32, device=dev)
    hub_com_all = torch.as_tensor(np.array([h["com_z"] for h in hubs], dtype=np.float32), device=dev)
    hub_hold_u_all = torch.as_tensor(
        np.stack([h.get("hold_action", np.zeros(scale.act_dim, dtype=np.float32)) for h in hubs], axis=0),
        dtype=torch.float32,
        device=dev,
    )
    hub_psi_all = torch.as_tensor(psi_mat, dtype=torch.float32, device=dev)
    tail_start = max(0, h_ticks - 12)

    for sig in sigmas:
        s_rates = [0.0] * nh
        p_means = [0.0] * nh
        for h0 in range(0, nh, max_probs):
            h_slice = list(range(h0, min(nh, h0 + max_probs)))
            M_cur = len(h_slice) * n_tr
            N_cur = M_cur * S_h
            N_tot = gpu_env.num_envs
            idx_h = torch.tensor(h_slice, device=dev).repeat_interleave(n_tr)  # (M_cur,)
            q_state = hub_q_all[idx_h].clone()
            v_state = hub_v_all[idx_h].clone()
            a_state = hub_a_all[idx_h].clone()
            psi_ref_m = hub_psi_all[idx_h]
            com_ref_m = hub_com_all[idx_h]
            U_mean_m = hub_hold_u_all[idx_h].view(M_cur, 1, scale.act_dim).expand(M_cur, K_h, scale.act_dim).clone()

            ever_bad = torch.zeros(M_cur, dtype=torch.bool, device=dev)
            pain_acc = torch.zeros(M_cur, dtype=torch.float32, device=dev)
            tail_dg_sum = torch.zeros(M_cur, dtype=torch.float32, device=dev)
            tail_com_sum = torch.zeros(M_cur, dtype=torch.float32, device=dev)
            tail_cnt = 0

            ids_pad = torch.arange(N_tot, dtype=torch.long, device=dev)
            full_act = torch.zeros((N_tot, scale.act_dim), device=dev)
            plan_h = min(12, H_h)

            for tt in range(0, h_ticks, 2):
                q_r = torch.zeros((N_tot, scale.nq), device=dev)
                v_r = torch.zeros((N_tot, scale.nv), device=dev)
                a_r = torch.zeros((N_tot, scale.act_dim), device=dev)
                q_r[:N_cur] = q_state.repeat_interleave(S_h, dim=0)
                v_r[:N_cur] = v_state.repeat_interleave(S_h, dim=0)
                a_r[:N_cur] = a_state.repeat_interleave(S_h, dim=0)
                q_r[N_cur:] = q_state[0:1]
                v_r[N_cur:] = v_state[0:1]
                a_r[N_cur:] = a_state[0:1]
                gpu_env.branch_from_snapshots(ids_pad, q_r, v_r, a_r, q_jitter=0.0, v_jitter=0.0)

                U_cand = torch.clamp(
                    U_mean_m.unsqueeze(1) + 0.28 * torch.randn((M_cur, S_h, K_h, scale.act_dim), device=dev),
                    -1.0,
                    1.0,
                )
                U_cand[:, 0, :, :] = U_mean_m
                U_flat = U_cand.reshape(N_cur, K_h, scale.act_dim)
                costs = torch.zeros(N_cur, device=dev)
                psi_geom_ref_w = psi_ref_m[:, :g_end].repeat_interleave(S_h, dim=0)
                com_ref_w = com_ref_m.repeat_interleave(S_h)

                for hh in range(plan_h):
                    full_act.zero_()
                    full_act[:N_cur] = torch.einsum("k,nka->na", B_h[hh], U_flat)
                    _, p_step, nf = gpu_env.step(full_act, motor_noise_override=0.45 * sig, apply_sensor_noise=False)
                    if sig > 0.0:
                        apply_gusts_gpu(gpu_env, scale, sig)
                    psi_w = compute_invariant_psi_gpu(gpu_env, morph, scale)[:N_cur]
                    d_g = torch.linalg.norm(psi_w[:, :g_end] - psi_geom_ref_w, dim=-1)
                    com_e = (compute_com_pos_gpu(gpu_env, morph)[:N_cur, 2] - com_ref_w).abs() / scale.L_span
                    if gpu_env._has_freejoint:
                        r0 = gpu_env._root_dof_adr
                        spd_w = torch.linalg.norm(gpu_env.qvel[:N_cur, r0 : r0 + 3], dim=-1) / scale.v_0
                    else:
                        spd_w = torch.zeros_like(d_g)
                    bad_w = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:N_cur]
                    costs = costs + 2.8 * d_g + 3.8 * com_e + 0.8 * spd_w + 0.30 * p_step[:N_cur] + torch.where(bad_w, torch.full_like(d_g, 1e4), 0.0)

                # Z-scored softmax MPPI update
                c_ms = costs.reshape(M_cur, S_h)
                c_mean = c_ms.mean(dim=1, keepdim=True)
                c_std = torch.clamp(c_ms.std(dim=1, keepdim=True), min=1e-4)
                z_adv = torch.clamp(-(c_ms - c_mean) / c_std, -6.0, 6.0)
                weights = torch.softmax(z_adv / 0.25, dim=1)
                U_mean_m = torch.clamp(torch.einsum("ms,mska->mka", weights, U_cand), -1.0, 1.0)

                # Advance authoritative M_cur worlds by 2 ticks under noise
                n_exec = min(2, h_ticks - tt)
                q_s2 = torch.zeros((N_tot, scale.nq), device=dev)
                v_s2 = torch.zeros((N_tot, scale.nv), device=dev)
                a_s2 = torch.zeros((N_tot, scale.act_dim), device=dev)
                q_s2[:M_cur] = q_state
                v_s2[:M_cur] = v_state
                a_s2[:M_cur] = a_state
                gpu_env.branch_from_snapshots(ids_pad, q_s2, v_s2, a_s2, q_jitter=0.0, v_jitter=0.0)
                for hh in range(n_exec):
                    full_act.zero_()
                    full_act[:M_cur] = torch.einsum("k,nka->na", B_h[hh], U_mean_m)
                    _, p_step, nf = gpu_env.step(full_act, motor_noise_override=0.45 * sig, apply_sensor_noise=False)
                    if sig > 0.0:
                        apply_gusts_gpu(gpu_env, scale, sig)
                    pain_acc = pain_acc + p_step[:M_cur]
                    bad_m = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:M_cur]
                    ever_bad = ever_bad | bad_m
                    if (tt + hh) >= tail_start:
                        psi_m = compute_invariant_psi_gpu(gpu_env, morph, scale)[:M_cur]
                        d_post = torch.linalg.norm(psi_m[:, :g_end] - psi_ref_m[:, :g_end], dim=-1)
                        com_err_m = (compute_com_pos_gpu(gpu_env, morph)[:M_cur, 2] - com_ref_m).abs()
                        tail_dg_sum = tail_dg_sum + d_post
                        tail_com_sum = tail_com_sum + com_err_m
                        tail_cnt += 1
                q_state = gpu_env.qpos[:M_cur].detach().clone()
                v_state = gpu_env.qvel[:M_cur].detach().clone()
                a_state = gpu_env.smoothed_action[:M_cur].detach().clone()
                U_mean_m = shift_spline_knots_batch(U_mean_m, n_exec, H_h, K_h, B_h)

            mean_pain_m = pain_acc / float(h_ticks)
            tail_dg_mean = tail_dg_sum / float(max(tail_cnt, 1))
            tail_com_mean = tail_com_sum / float(max(tail_cnt, 1))
            alive_m = (
                (~ever_bad)
                & (tail_dg_mean <= 1.25 * scale.voronoi_rad)
                & (tail_com_mean <= 0.14 * scale.L_span)
                & (mean_pain_m < 2.5)
            )
            alive_np = alive_m.detach().cpu().numpy().reshape(len(h_slice), n_tr)
            pain_np = mean_pain_m.detach().cpu().numpy().reshape(len(h_slice), n_tr)
            for li, hid in enumerate(h_slice):
                s_rates[hid] = round(float(alive_np[li].mean()), 4)
                p_means[hid] = round(float(pain_np[li].mean()), 4)
        hub_survive[sig] = s_rates
        hub_mean_pain[sig] = p_means
        n_alive = sum(1 for x in s_rates if x >= 0.70)
        log(f"  [S4 hubs sigma={sig:.2f}] surviving(>={0.70:.2f})={n_alive}/{nh} | mean_surv={np.mean(s_rates):.2f} | mean_pain={np.mean(p_means):.2f}")

    # 4B. Edge survival under noise on ALL verified edges (zero artificial cap cliff!)
    top_edges = edges
    n_etr = cfg["noise_edge_trials"]
    edge_succ_by_sigma: dict[float, list[tuple[int, int, float]]] = {}
    N_tot = gpu_env.num_envs
    ids_pad = torch.arange(N_tot, dtype=torch.long, device=dev)

    for sig in sigmas:
        if sig == 0.0:
            edge_succ_by_sigma[0.0] = [(int(e["src"]), int(e["dst"]), 1.0) for e in edges]
            continue
        recs: list[tuple[int, int, float]] = []
        max_ep = max(1, N_tot // n_etr)
        for e0 in range(0, len(top_edges), max_ep):
            es = top_edges[e0 : e0 + max_ep]
            ne = len(es)
            M_e = ne * n_etr
            src_idx = torch.tensor([int(e["src"]) for e in es], device=dev).repeat_interleave(n_etr)
            dst_idx = torch.tensor([int(e["dst"]) for e in es], device=dev).repeat_interleave(n_etr)
            max_len = max(len(e["u_seq"]) for e in es)

            q_r = torch.zeros((N_tot, scale.nq), device=dev)
            v_r = torch.zeros((N_tot, scale.nv), device=dev)
            a_r = torch.zeros((N_tot, scale.act_dim), device=dev)
            q_r[:M_e] = hub_q_all[src_idx]
            v_r[:M_e] = hub_v_all[src_idx]
            a_r[:M_e] = hub_a_all[src_idx]
            gpu_env.branch_from_snapshots(ids_pad, q_r, v_r, a_r, q_jitter=0.0, v_jitter=0.0)

            u_mat = np.zeros((M_e, max_len, scale.act_dim), dtype=np.float32)
            lens = np.zeros(M_e, dtype=np.int64)
            for ei, e in enumerate(es):
                us = e["u_seq"]
                for ti in range(n_etr):
                    row = ei * n_etr + ti
                    u_mat[row, : len(us)] = us
                    lens[row] = len(us)
            u_gpu = torch.as_tensor(u_mat, device=dev)
            len_gpu = torch.as_tensor(lens, device=dev)
            psi_dst = hub_psi_all[dst_idx]
            hit_m = torch.zeros(M_e, dtype=torch.bool, device=dev)
            bad_ever = torch.zeros(M_e, dtype=torch.bool, device=dev)
            full_act = torch.zeros((N_tot, scale.act_dim), device=dev)

            for tt in range(max_len):
                full_act.zero_()
                full_act[:M_e] = u_gpu[:, tt, :]
                _, _, nf = gpu_env.step(full_act, motor_noise_override=0.45 * sig, apply_sensor_noise=False)
                apply_gusts_gpu(gpu_env, scale, sig)
                bad_t = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:M_e]
                bad_ever = bad_ever | bad_t
                psi_cur = compute_invariant_psi_gpu(gpu_env, morph, scale)[:M_e]
                d_cur = torch.linalg.norm(psi_cur - psi_dst, dim=-1)
                active = tt < len_gpu
                hit_m = hit_m | (active & (~bad_ever) & (d_cur <= 1.25 * scale.r_funnel))

            hit_np = hit_m.detach().cpu().numpy().reshape(ne, n_etr)
            for ei, e in enumerate(es):
                recs.append((int(e["src"]), int(e["dst"]), round(float(hit_np[ei].mean()), 4)))
        edge_succ_by_sigma[sig] = recs
        surv_e = sum(1 for _, _, p in recs if p >= 0.60)
        log(f"  [S4 edges sigma={sig:.2f}] surviving(>={0.60:.2f})={surv_e}/{len(top_edges)} | mean_p={np.mean([p for _,_,p in recs]):.2f}")

    # 4C. Graph structure, SCC, Viability Kernel, APSP, Empowerment, Abstraction, Cycles
    adj0: dict[int, list[int]] = {i: [] for i in range(nh)}
    edge_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    for e in edges:
        u, v = int(e["src"]), int(e["dst"])
        adj0[u].append(v)
        edge_lookup[(u, v)] = e
    sccs = tarjan_scc(nh, adj0)
    viab = compute_viability_kernel(nh, adj0, holdable=[bool(h["hold_stable"]) for h in hubs])

    dist_t, nxt_t = floyd_warshall_multi(nh, edges, "time_s")
    dist_e, nxt_e = floyd_warshall_multi(nh, edges, "energy_fatigue")
    dist_p, nxt_p = floyd_warshall_multi(nh, edges, "risk_pain")

    emp_by_sigma = compute_graph_empowerment(nh, hub_survive, edge_succ_by_sigma, sigmas)
    abstraction = build_recursive_abstraction(nh, psi_mat, edges)
    cycles = extract_cycles_and_tricks(nh, edges, psi_mat, [h["com_z"] for h in hubs])

    # Filtration summary table across sigma
    filtration_rows: list[dict[str, Any]] = []
    for sig in sigmas:
        alive_h = [i for i in range(nh) if hub_survive[sig][i] >= 0.70]
        alive_e = [(u, v) for u, v, p in edge_succ_by_sigma[sig] if p >= 0.60]
        adj_s: dict[int, list[int]] = {i: [] for i in range(nh)}
        for u, v in alive_e:
            adj_s[u].append(v)
        scc_s = tarjan_scc(nh, adj_s)
        viab_s = compute_viability_kernel(nh, adj_s, holdable=[hub_survive[sig][i] >= 0.70 for i in range(nh)])
        emp_s = emp_by_sigma[sig]
        s_arr = np.array(hub_survive[sig], dtype=np.float64)
        c_arr = np.array([hubs[i]["com_z"] for i in range(nh)], dtype=np.float64)
        w_sum = float(np.sum(s_arr))
        weighted_com = float(np.sum(s_arr * c_arr) / w_sum) if w_sum > 1e-6 else 0.0
        mean_com = float(np.mean([hubs[i]["com_z"] for i in alive_h])) if alive_h else weighted_com
        filtration_rows.append({
            "sigma": float(sig),
            "surviving_hubs": len(alive_h),
            "total_hubs": nh,
            "surviving_edges": len(alive_e),
            "total_edges": len(edges),
            "largest_scc": len(scc_s[0]) if scc_s else 0,
            "viability_kernel": len(viab_s),
            "mean_emp_bits": round(float(np.mean(emp_s)), 3),
            "max_emp_bits": round(float(np.max(emp_s)), 3),
            "mean_surviving_com_z": round(mean_com, 4),
            "weighted_mean_com_z": round(weighted_com, 4),
            "mean_hub_pain": round(float(np.mean(hub_mean_pain[sig])), 4),
        })

    # 4D. Up to 6 continuous 0-teleport multi-hop CPU journeys from Birth #0
    journeys: list[dict[str, Any]] = []
    cpu_j = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=args.frame_skip, action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False)
    rng_j = np.random.default_rng(args.seed + 404)

    # Pick highest reachable hub from 0
    reach_0 = [v for v in range(1, nh) if nxt_t[0, v] != -1]
    target_hi = max(reach_0, key=lambda v: hubs[v]["com_z"]) if reach_0 else 0
    target_emp = max(reach_0, key=lambda v: emp_by_sigma[0.0][v]) if reach_0 else 0
    shield_hub = min(reach_0, key=lambda v: hub_mean_pain[0.55][v]) if reach_0 else 0

    j_specs: list[tuple[str, str, list[int], list[tuple[int, float]] | None]] = []
    if target_hi != 0:
        j_specs.append(("fastest_apsp", f"Fastest APSP: Hub#0 -> Hub#{target_hi} (CoM={hubs[target_hi]['com_z']:.2f}m)", reconstruct_path(nxt_t, 0, target_hi), None))
        j_specs.append(("safest_apsp", f"Safest Min-Pain APSP: Hub#0 -> Hub#{target_hi}", reconstruct_path(nxt_p, 0, target_hi), None))
    if target_emp != 0 and nxt_t[target_emp, 0] != -1:
        p_out = reconstruct_path(nxt_t, 0, target_emp)
        p_back = reconstruct_path(nxt_t, target_emp, 0)
        j_specs.append(("roundtrip", f"Round-Trip: Hub#0 -> HighEmp#{target_emp} -> Hub#0", p_out + p_back[1:], None))
    if cycles["gait_cycles"]:
        gc = cycles["gait_cycles"][0]["nodes"]
        pre = reconstruct_path(nxt_t, 0, gc[0]) if nxt_t[0, gc[0]] != -1 else [0]
        j_specs.append(("gait_cycle", f"Gait Cycle x2: {gc}", pre + gc[1:] + gc + [gc[0]], None))
    if cycles["trick_cycles"]:
        tc = cycles["trick_cycles"][0]["nodes"]
        pre = reconstruct_path(nxt_t, 0, tc[0]) if nxt_t[0, tc[0]] != -1 else [0]
        j_specs.append(("trick_cycle", f"Trick Cycle + Recovery: {tc}", pre + tc[1:] + [tc[0]], None))
    if target_hi != 0 and shield_hub != target_hi and nxt_t[target_hi, shield_hub] != -1:
        p1 = reconstruct_path(nxt_t, 0, target_hi)
        p2 = reconstruct_path(nxt_p, target_hi, shield_hub)
        t_switch = sum(len(edge_lookup[(p1[i], p1[i + 1])]["u_seq"]) for i in range(len(p1) - 1) if (p1[i], p1[i + 1]) in edge_lookup)
        j_specs.append(("storm_escape", f"Calm->Storm(0.55) Escape: #0->#{target_hi}->Shield#{shield_hub}", p1 + p2[1:], [(0, 0.0), (t_switch, 0.55)]))

    for ji, (jtype, jtitle, npath, nsched) in enumerate(j_specs[: cfg["do_journeys"]]):
        if len(npath) < 2:
            continue
        qt, pt, st = _rollout_cpu_edge_journey(cpu_j, gpu_env, morph, scale, npath, edge_lookup, hubs, nsched, rng_j)
        jr = {
            "id": ji,
            "type": jtype,
            "title": jtitle,
            "node_path": [int(x) for x in npath],
            "n_ticks": int(len(qt)),
            "mean_pain": round(float(np.mean(pt)), 4),
            "max_pain": round(float(np.max(pt)), 4),
            "qpos": qt,
            "pain": np.asarray(pt, dtype=np.float32),
            "sigma": np.asarray(st, dtype=np.float32),
        }
        journeys.append(jr)
        clips.append({
            "category": "journey",
            "title": jtitle,
            "subtitle": f"0-TP {len(npath)-1} hops, {len(qt)*scale.dt:.1f}s, meanPain={jr['mean_pain']:.2f}",
            "steps": 200 + ji,
            "qpos": qt,
        })
        log(f"  [S4 journey #{ji}] {jtitle} | ticks={len(qt)} ({len(qt)*scale.dt:.1f}s) | meanPain={jr['mean_pain']:.2f}")
    cpu_j.close()
    save_live_highlights(out_dir, args.robot, clips)

    # Top hubs by empowerment at sigma=0
    emp0 = emp_by_sigma[0.0]
    top_emp_ids = np.argsort(-emp0)[: min(10, nh)].tolist()
    log(
        f"Stage 4 done in {time.perf_counter()-t0:.1f}s | SCCs={len(sccs)} (largest={len(sccs[0]) if sccs else 0}) | "
        f"viability={len(viab)}/{nh} | maxEmp0={float(np.max(emp0)):.2f} bits | "
        f"cycles={cycles['total_found']} | journeys={len(journeys)}"
    )
    return {
        "sigmas": list(sigmas),
        "hub_survive": {str(k): v for k, v in hub_survive.items()},
        "hub_mean_pain": {str(k): v for k, v in hub_mean_pain.items()},
        "edge_succ_by_sigma": {str(k): v for k, v in edge_succ_by_sigma.items()},
        "empowerment_bits": {str(k): [round(float(x), 4) for x in v.tolist()] for k, v in emp_by_sigma.items()},
        "top_emp_hubs_s0": top_emp_ids,
        "sccs": sccs,
        "viability_kernel": viab,
        "filtration": filtration_rows,
        "abstraction": abstraction,
        "cycles": cycles,
        "journeys": journeys,
    }


def _strip_heavy_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in e.items() if k not in ("u_seq", "q_seq")} for e in edges]


def _strip_heavy_hubs(hubs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = ("id", "origin", "com_z", "max_geom_z", "min_body_z", "root_spd", "contact_sig", "contact_count", "hold_stable", "hold_drift", "hold_spd", "hold_pain")
    return [{k: h[k] for k in keep if k in h} for h in hubs]


def main() -> None:
    p = argparse.ArgumentParser(description="Non-ML Body-World Capability Atlas Discovery Pipeline.")
    p.add_argument("--robot", choices=["humanoid_neck", "snake", "rover", "humanoid_open"], default="humanoid_neck")
    p.add_argument("--frame-skip", type=int, default=10)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--preset", choices=["smoke", "medium", "full"], default="smoke")
    p.add_argument("--save-dir", type=str, default="atlas_non_ml/smoke_test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PRESETS[args.preset]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    n_gpu_worlds = cfg["beams"] * cfg["splines"]
    log(f"=== NON-ML CAPABILITY ATLAS | robot={args.robot} preset={args.preset} GPU_worlds={n_gpu_worlds:,} save={out_dir} ===")

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot,
        num_envs=n_gpu_worlds,
        frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.0,
        device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    cpu0 = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=args.frame_skip, action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False)
    cpu0.reset(seed=0)
    dt = float(cpu0.model.opt.timestep * cpu0.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)
    q_diff = parity_check(gpu_env, cpu0, scale)
    cpu0.close()
    log(f"[PARITY CHECK] 1-step zero-action max |qpos_gpu - qpos_cpu| = {q_diff:.3e} | M={scale.mass_kg:.2f}kg L={scale.L_span:.3f}m tau_0={scale.tau_0:.3f}s v_0={scale.v_0:.3f}m/s")
    assert q_diff < 1e-4, f"Parity check failed: {q_diff}"

    touch_names = get_touch_sensor_names(gpu_env)
    save_parameter_registry(scale, out_dir)
    clips: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    # Stage 1
    s1_path = out_dir / "stage1_hubs.pt"
    if args.resume and s1_path.exists():
        d1 = torch.load(s1_path, weights_only=False)
        hubs, s1_stats = d1["hubs"], d1["stats"]
        scale.voronoi_rad = s1_stats["voronoi_rad"]
        scale.r_funnel = s1_stats["r_funnel"]
        save_parameter_registry(scale, out_dir)
        log(f"[RESUME] Loaded Stage 1: {len(hubs)} hubs")
    else:
        hubs, s1_stats = run_stage1_hubs(gpu_env, morph, scale, cfg, args, touch_names, out_dir, clips)
        torch.save({"hubs": hubs, "stats": s1_stats}, s1_path)

    # Stage 2
    s2_path = out_dir / "stage2_graph.pt"
    if args.resume and s2_path.exists():
        d2 = torch.load(s2_path, weights_only=False)
        edges, s2_stats = d2["edges"], d2["stats"]
        log(f"[RESUME] Loaded Stage 2: {len(edges)} verified edges")
    else:
        edges, s2_stats = run_stage2_graph(gpu_env, morph, scale, cfg, args, hubs, out_dir, clips)
        torch.save({"edges": edges, "stats": s2_stats}, s2_path)

    # Stage 3
    s3_path = out_dir / "stage3_extremes.pt"
    if args.resume and s3_path.exists():
        d3 = torch.load(s3_path, weights_only=False)
        ext_data, s3_stats = d3["extremes"], d3["stats"]
        log(f"[RESUME] Loaded Stage 3: {len(ext_data['champions'])} extreme champions")
    else:
        ext_data, s3_stats = run_stage3_extremes(gpu_env, morph, scale, cfg, args, hubs, out_dir, clips)
        torch.save({"extremes": ext_data, "stats": s3_stats}, s3_path)

    # Stage 4
    s4_path = out_dir / "stage4_hierarchy.pt"
    if args.resume and s4_path.exists():
        d4 = torch.load(s4_path, weights_only=False)
        hier = d4["hierarchy"]
        log(f"[RESUME] Loaded Stage 4 hierarchy")
    else:
        hier = run_stage4_hierarchy(gpu_env, morph, scale, cfg, args, hubs, edges, ext_data, out_dir, clips)
        torch.save({"hierarchy": hier}, s4_path)

    # Export clean JSON summary for reporting & HTML explorer
    summary = {
        "robot": args.robot,
        "preset": args.preset,
        "frame_skip": args.frame_skip,
        "action_smoothing": args.action_smoothing,
        "parity_max_qpos_diff": q_diff,
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
        "scale": {k: getattr(scale, k) for k in scale.__dataclass_fields__},
        "stage1": s1_stats,
        "stage2": s2_stats,
        "stage3": s3_stats,
        "hubs": _strip_heavy_hubs(hubs),
        "edges_summary": _strip_heavy_edges(edges),
        "extremes": {
            nm: {k: v for k, v in rec.items() if k != "qpos"}
            for nm, rec in ext_data["champions"].items()
        },
        "filtration": hier["filtration"],
        "empowerment_bits": hier["empowerment_bits"],
        "top_emp_hubs_s0": hier["top_emp_hubs_s0"],
        "sccs_sizes": [len(c) for c in hier["sccs"]],
        "viability_kernel_size": len(hier["viability_kernel"]),
        "abstraction": hier["abstraction"],
        "cycles": {
            "total_found": hier["cycles"]["total_found"],
            "gait_cycles": hier["cycles"]["gait_cycles"][:8],
            "trick_cycles": hier["cycles"]["trick_cycles"][:8],
        },
        "journeys": [
            {k: v for k, v in j.items() if k not in ("qpos", "pain", "sigma")}
            for j in hier["journeys"]
        ],
    }
    (out_dir / "atlas_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"=== COMPLETE in {summary['total_wall_sec']:.1f}s -> {out_dir / 'atlas_summary.json'} ===")


if __name__ == "__main__":
    main()
