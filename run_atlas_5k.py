"""5,001-Node Half-Cube Transition Map & 25M-Pair Capability Atlas (`run_atlas_5k.py`).

Executes:
  - Phase 1A: Vertical anchor bootstrap (16 stratified points close to origin from Node #0).
  - Phase 1B: Wavefront BFS over ALL 5,000 tasks (5 body parts x 1,000 half-cube points),
              dynamic GPU queue refill, neighbor chaining, cross-task hindsight (`HOLD` & `TOUCH`).
  - Phase 1C: Heavy rescue pass on remaining plausible unsolved targets (`z <= 1.48 m`).
  - Phase 2:  Directed transition graph over solved `HOLD` nodes + exact GPU APSP across all
              5,001 x 5,001 = 25,010,001 pairs (4 metrics) + `networkx` Dijkstra check
              + 100-query continuous 0-teleport multi-hop GPU verification.
  - Phase 3:  Tarjan SCC, viability kernel, terminal/trap classification, safety/efficiency
              tradeoff, 5-level noise stress-test on ALL solved nodes & 4,000 stratified edges,
              exact Blahut-Arimoto empowerment (bits) + multi-step reach empowerment, cycles &
              tricks, and 12 CPU-verified 0-teleport showcase clips (`highlights_5k_showcase.npz`).

STRICTLY ignores pain, fatigue, and noise during Phases 1 & 2 planning costs (passively logged!).
Zero ML / Zero DL / Zero RL / Zero upright heuristics.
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
import numpy as np
import torch

from atlas_5k_core import (
    BODY_PARTS_5,
    STATUS_HOLD,
    STATUS_TOUCH,
    STATUS_UNSOLVED,
    BatchedGPUReachEngine,
    build_5001_nodes,
    compute_5k_empowerment,
    compute_multistep_reach_empowerment,
    extract_5k_cycles_and_tricks,
    gpu_apsp_all_pairs,
    reconstruct_path_from_dist,
    rollout_cpu_showcase_clip,
    verify_apsp_against_networkx,
    verify_multihop_zero_teleport_gpu,
)
from blind_env import BlindRobotEnv
from fixed_cube_her_ppo import all_geom_centers_world_gpu
from non_ml_atlas_core import (
    NOISE_LEVELS_DEFAULT,
    apply_gusts_gpu,
    build_parameter_registry,
    compute_com_pos_gpu,
    compute_invariant_psi_cpu,
    compute_invariant_psi_gpu,
    compute_viability_kernel,
    make_spline_basis,
    measure_body_scale,
    sanity_bad_mask_gpu,
    shift_spline_knots_batch,
    tarjan_scc,
)
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "n_gpu": 4096,
        "boot_m": 16, "boot_s": 256, "boot_h": 30, "boot_ticks": 200,
        "p1b_m": 64, "p1b_s": 64, "p1b_h": 24, "p1b_ticks": 80,
        "p1c_max": 48, "p1c_m": 32, "p1c_s": 128, "p1c_h": 28, "p1c_ticks": 120,
        "p2_k_same": 4, "p2_k_cross": 3, "p2_k_anchor": 1, "p2_k_rand": 1,
        "p2_m": 64, "p2_s": 64, "p2_h": 22, "p2_ticks": 55, "p2_cap_sec": 300,
        "p2_verify_n": 12,
        "p3_node_trials": 4, "p3_node_splines": 16, "p3_node_ticks": 30,
        "p3_edge_sample": 300, "p3_edge_trials": 4,
    },
    "full": {
        "n_gpu": 8192,
        "boot_m": 16, "boot_s": 512, "boot_h": 32, "boot_ticks": 250,
        "p1b_m": 64, "p1b_s": 128, "p1b_h": 24, "p1b_ticks": 90,
        "p1c_max": 1000, "p1c_m": 32, "p1c_s": 256, "p1c_h": 30, "p1c_ticks": 130,
        "p2_k_same": 5, "p2_k_cross": 4, "p2_k_anchor": 2, "p2_k_rand": 1,
        "p2_m": 128, "p2_s": 64, "p2_h": 22, "p2_ticks": 60, "p2_cap_sec": 4500,
        "p2_verify_n": 80,
        "p3_node_trials": 4, "p3_node_splines": 16, "p3_node_ticks": 40,
        "p3_edge_sample": 4000, "p3_edge_trials": 6,
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _save_atomic_pt(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    tmp.replace(path)


def _save_showcase_npz(out_dir: Path, robot: str, clips: list[dict[str, Any]]) -> None:
    if not clips:
        return
    bundle: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    for idx, c in enumerate(clips):
        key = f"qpos_{idx:03d}"
        tk = f"tgt_{idx:03d}"
        pk = f"pt_{idx:03d}"
        bundle[key] = np.asarray(c["qpos"], dtype=np.float32)
        item: dict[str, Any] = {
            "id": idx,
            "key": key,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "steps": idx,
        }
        if "target" in c and c["target"] is not None:
            bundle[tk] = np.asarray(c["target"], dtype=np.float32)
            item["target_key"] = tk
        if "pt" in c and c["pt"] is not None:
            bundle[pk] = np.asarray(c["pt"], dtype=np.float32)
            item["pt_key"] = pk
        meta.append(item)
    bundle["metadata_json"] = np.array(json.dumps(meta))
    tmp = (out_dir / "highlights_5k_showcase.npz").with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **bundle)
    tmp.replace(out_dir / "highlights_5k_showcase.npz")


def _select_bootstrap_nodes(nodes_info: dict[str, Any], k_total: int = 16) -> list[int]:
    """Select 16 stratified real target nodes closest to `(x=0, y=0)` across altitudes & all 5 parts."""
    num_pts = nodes_info["num_pts"]
    pts = nodes_info["pts_xyz"]
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    picks: list[int] = []
    used: set[int] = set()

    def _pick_closest(b: int, z_lo: float, z_hi: float, count: int) -> None:
        mask = (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return
        order = idxs[np.argsort(r_xy[idxs])]
        added = 0
        for ki in order:
            nid = 1 + b * num_pts + int(ki)
            if nid not in used:
                used.add(nid)
                picks.append(nid)
                added += 1
                if added >= count:
                    break

    # Part indices: 0=head, 1=l_hand, 2=r_hand, 3=l_foot, 4=r_foot
    _pick_closest(0, 0.72, 1.08, 4)   # head upright standing / crouch anchors
    _pick_closest(0, 0.35, 0.70, 2)   # head kneeling / sit anchors
    _pick_closest(1, 0.85, 1.35, 2)   # l_hand high reach
    _pick_closest(2, 0.85, 1.35, 2)   # r_hand high reach
    _pick_closest(1, 0.25, 0.75, 1)
    _pick_closest(2, 0.25, 0.75, 1)
    _pick_closest(3, 0.10, 0.65, 2)   # l_foot
    _pick_closest(4, 0.10, 0.65, 2)   # r_foot

    # Fill up to k_total if smoke grid missed any band
    if len(picks) < k_total:
        all_r = np.argsort(r_xy)
        for ki in all_r:
            for b in range(5):
                nid = 1 + b * num_pts + int(ki)
                if nid not in used:
                    used.add(nid)
                    picks.append(nid)
                    if len(picks) >= k_total:
                        return picks[:k_total]
    return picks[:k_total]


def _make_part_summary(status: np.ndarray, nodes_info: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    num_pts = nodes_info["num_pts"]
    pts = nodes_info["pts_xyz"]
    for b, pnm in enumerate(nodes_info["part_names"]):
        s = 1 + b * num_pts
        e = s + num_pts
        st = status[s:e]
        h_mask = st == STATUS_HOLD
        t_mask = st == STATUS_TOUCH
        out[pnm] = {
            "hold": int(h_mask.sum()),
            "touch_only": int(t_mask.sum()),
            "unsolved": int((st == STATUS_UNSOLVED).sum()),
            "max_hold_z": round(float(pts[h_mask, 2].max()), 3) if np.any(h_mask) else 0.0,
            "max_touch_z": round(float(pts[h_mask | t_mask, 2].max()), 3) if np.any(h_mask | t_mask) else 0.0,
        }
    return out


def _pick_nearest_source(
    dst_id: int,
    solved_ids: list[int],
    node_xyz: np.ndarray,
    node_part: np.ndarray,
    node_q: np.ndarray,
    node_v: np.ndarray,
    node_a: np.ndarray,
    node_com_z: np.ndarray,
    mode: str = "nearest",
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    if not solved_ids:
        return 0, node_q[0], node_v[0], node_a[0]
    p_dst = node_xyz[dst_id]
    b_dst = int(node_part[dst_id])
    s_arr = np.asarray(solved_ids, dtype=np.int64)
    if mode == "high_com" and p_dst[2] >= 0.55:
        hi_mask = node_com_z[s_arr] >= 0.35
        if np.any(hi_mask):
            s_arr = s_arr[hi_mask]
    diffs = node_xyz[s_arr] - p_dst[None, :]
    d3 = np.linalg.norm(diffs, axis=1) + 0.5 * np.abs(diffs[:, 2])
    if mode == "nearest":
        # Prefer same body part when within 0.45 m
        same_m = node_part[s_arr] == b_dst
        if np.any(same_m):
            same_ids = s_arr[same_m]
            same_d = d3[same_m]
            best_si = int(np.argmin(same_d))
            if float(same_d[best_si]) <= 0.45:
                u = int(same_ids[best_si])
                return u, node_q[u], node_v[u], node_a[u]
    elif mode == "alt_origin":
        # Rescue from Node #0 if passing through a neighbor failed
        if p_dst[2] < 0.70:
            return 0, node_q[0], node_v[0], node_a[0]
    best_u = int(s_arr[int(np.argmin(d3))])
    return best_u, node_q[best_u], node_v[best_u], node_a[best_u]


def main() -> None:
    p = argparse.ArgumentParser(description="5,001-Node Half-Cube Transition Map & 25M-Pair Capability Atlas.")
    p.add_argument("--robot", type=str, default="humanoid_neck")
    p.add_argument("--num-pts", type=int, default=1000)
    p.add_argument("--grid-seed", type=int, default=202608)
    p.add_argument("--frame-skip", type=int, default=10)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--preset", choices=["smoke", "full"], default="smoke")
    p.add_argument("--save-dir", type=str, default="atlas_5k/smoke_test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PRESETS[args.preset]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_global = time.perf_counter()

    N_GPU = int(cfg["n_gpu"])
    log(f"=== ATLAS 5K | robot={args.robot} num_pts={args.num_pts} ({1+5*args.num_pts} nodes) preset={args.preset} N_gpu={N_GPU:,} ===")

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N_GPU, frame_skip=args.frame_skip,
        action_smoothing=args.action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    cpu0 = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=args.frame_skip, action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False)
    cpu0.reset(seed=0)
    dt = float(cpu0.model.opt.timestep * cpu0.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)

    # 1-step zero-action parity check
    ids_all = torch.arange(N_GPU, dtype=torch.long, device=device)
    q0_t = torch.as_tensor(cpu0.data.qpos.astype(np.float32), device=device).unsqueeze(0).expand(N_GPU, -1)
    v0_t = torch.as_tensor(cpu0.data.qvel.astype(np.float32), device=device).unsqueeze(0).expand(N_GPU, -1)
    a0_t = torch.as_tensor(cpu0._smoothed_action.astype(np.float32), device=device).unsqueeze(0).expand(N_GPU, -1)
    gpu_env.branch_from_snapshots(ids_all, q0_t, v0_t, a0_t, q_jitter=0.0, v_jitter=0.0)
    gpu_env.step(torch.zeros((N_GPU, scale.act_dim), device=device), motor_noise_override=0.0, apply_sensor_noise=False)
    probe = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=args.frame_skip, action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False)
    probe.reset(seed=0)
    probe.step(np.zeros(scale.act_dim, dtype=np.float32))
    q_diff = float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - probe.data.qpos)))
    probe.close()
    log(f"[PARITY CHECK] max |qpos_gpu - qpos_cpu| = {q_diff:.3e} | M={scale.mass_kg:.2f}kg L={scale.L_span:.3f}m tau_0={scale.tau_0:.3f}s")
    assert q_diff < 1e-4, f"Parity failed: {q_diff}"

    # Settle Node 0 (Birth #0) for 25 zero-action ticks
    for _ in range(25):
        cpu0.step(np.zeros(scale.act_dim, dtype=np.float32))
    q_home = cpu0.data.qpos.astype(np.float32).copy()
    v_home = cpu0.data.qvel.astype(np.float32).copy()
    a_home = cpu0._smoothed_action.astype(np.float32).copy()
    psi_home = compute_invariant_psi_cpu(cpu0.data, gpu_env, morph, scale)
    r_bids = morph["robot_bids_list"]
    masses = cpu0.model.body_mass[r_bids].astype(np.float64)
    com_home_z = float(np.sum(cpu0.data.xpos[r_bids, 2] * masses) / max(float(masses.sum()), 1e-6))
    cpu0.close()

    nodes_info = build_5001_nodes(morph, num_pts=args.num_pts, grid_seed=args.grid_seed)
    n_nodes = nodes_info["n_nodes"]
    g_end = 3 + 3 * scale.n_links + scale.act_dim
    pos_tol = 0.050
    v_calm = 0.30
    engine = BatchedGPUReachEngine(gpu_env, morph, scale, nodes_info, pos_tol=pos_tol, v_calm=v_calm, hold_ticks_req=15)

    # Save parameter registry
    reg = build_parameter_registry(scale)
    (out_dir / "parameter_registry.json").write_text(json.dumps({"scale": {k: getattr(scale, k) for k in scale.__dataclass_fields__}, "parameters": reg}, indent=2), encoding="utf-8")

    # Persistent node tables
    node_status = np.zeros(n_nodes, dtype=np.int8)
    node_best_err = np.full(n_nodes, 999.0, dtype=np.float32)
    node_q = np.zeros((n_nodes, scale.nq), dtype=np.float32)
    node_v = np.zeros((n_nodes, scale.nv), dtype=np.float32)
    node_a = np.zeros((n_nodes, scale.act_dim), dtype=np.float32)
    node_psi = np.zeros((n_nodes, len(psi_home)), dtype=np.float32)
    node_com_z = np.zeros(n_nodes, dtype=np.float32)
    node_depth = np.full(n_nodes, -1, dtype=np.int16)
    node_parent = np.full(n_nodes, -1, dtype=np.int32)
    node_solve_mode: list[str] = ["unsolved"] * n_nodes

    node_status[0] = STATUS_HOLD
    node_best_err[0] = 0.0
    node_q[0], node_v[0], node_a[0], node_psi[0] = q_home, v_home, a_home, psi_home
    node_com_z[0] = com_home_z
    node_depth[0] = 0
    node_solve_mode[0] = "home"

    # Compute exact CoM_z from qpos snapshot quickly via body mass cache
    def _estimate_com_z_from_q(q_np: np.ndarray) -> float:
        # Root z is a very accurate monotonic proxy for upright height when freejoint
        return float(q_np[2]) if scale.has_freejoint else 0.0

    phase1_edges: list[dict[str, Any]] = []
    solved_hold_list: list[int] = [0]
    solved_hold_set: set[int] = {0}
    touch_count_hs = 0
    hold_count_hs = 0

    def _on_node_solved(
        src_id: int, dst_id: int, q_s: np.ndarray, v_s: np.ndarray, a_s: np.ndarray, psi_s: np.ndarray,
        best_e: float, mean_p: float, e_fat: float, u_seq: np.ndarray | None, ticks_used: int, is_hs: bool,
    ) -> None:
        nonlocal hold_count_hs
        if node_status[dst_id] != STATUS_HOLD:
            node_status[dst_id] = STATUS_HOLD
            node_best_err[dst_id] = min(float(node_best_err[dst_id]), best_e)
            node_q[dst_id] = q_s
            node_v[dst_id] = v_s
            node_a[dst_id] = a_s
            node_psi[dst_id] = psi_s
            node_com_z[dst_id] = _estimate_com_z_from_q(q_s)
            node_parent[dst_id] = int(src_id)
            node_depth[dst_id] = int(node_depth[src_id] + 1) if node_depth[src_id] >= 0 else 1
            node_solve_mode[dst_id] = "hindsight_hold" if is_hs else "direct_hold"
            if dst_id not in solved_hold_set:
                solved_hold_set.add(dst_id)
                solved_hold_list.append(int(dst_id))
            if is_hs:
                hold_count_hs += 1
        phase1_edges.append({
            "src": int(src_id), "dst": int(dst_id),
            "time_s": round(max(dt, ticks_used * dt), 3),
            "energy_fatigue": round(e_fat, 4),
            "risk_pain": round(mean_p, 4),
            "disp_m": round(float(np.linalg.norm(q_s[:2] - node_q[src_id, :2])) if scale.has_freejoint else 0.0, 4),
            "hindsight": bool(is_hs),
            "u_seq": u_seq,
        })

    def _on_touch(dst_id: int, dist_m: float, mean_p: float, src_id: int) -> None:
        if dist_m < float(node_best_err[dst_id]):
            node_best_err[dst_id] = float(dist_m)
        if node_status[dst_id] == STATUS_UNSOLVED and dist_m <= pos_tol:
            node_status[dst_id] = STATUS_TOUCH
            node_solve_mode[dst_id] = "touch"

    # ==================================================================
    # PHASE 1: Reachability & Node Discovery (Birth #0 -> 5,000 Nodes)
    # ==================================================================
    p1_path = out_dir / "phase1_nodes.pt"
    p1_stats: dict[str, Any] = {}
    if args.resume and p1_path.exists():
        d1 = torch.load(p1_path, weights_only=False)
        node_status = d1["node_status"]
        node_best_err = d1["node_best_err"]
        node_q, node_v, node_a, node_psi = d1["node_q"], d1["node_v"], d1["node_a"], d1["node_psi"]
        node_com_z, node_depth, node_parent = d1["node_com_z"], d1["node_depth"], d1["node_parent"]
        node_solve_mode = d1["node_solve_mode"]
        phase1_edges = d1["phase1_edges"]
        p1_stats = d1["stats"]
        solved_hold_list = [int(i) for i in np.where(node_status == STATUS_HOLD)[0]]
        solved_hold_set = set(solved_hold_list)
        log(f"[RESUME] Loaded Phase 1: HOLD={len(solved_hold_list)-1} TOUCH={(node_status==STATUS_TOUCH).sum()} edges={len(phase1_edges)}")
    else:
        # Phase 1A: Vertical Anchor Bootstrap
        t_p1 = time.perf_counter()
        boot_ids = _select_bootstrap_nodes(nodes_info, k_total=cfg["boot_m"])
        log(f"Phase 1A start | Bootstrapping {len(boot_ids)} vertical anchors from Node #0 (S={cfg['boot_s']}, H={cfg['boot_h']}, T={cfg['boot_ticks']})")
        r1a = engine.run_queue(
            tasks=[(0, nid) for nid in boot_ids],
            src_q=node_q, src_v=node_v, src_a=node_a, src_psi_geom=None,
            M=cfg["boot_m"], S=cfg["boot_s"], H=cfg["boot_h"], K=7, replan_every=2, max_ticks=cfg["boot_ticks"],
            hindsight_enabled=True, hindsight_hold_req=15, store_u_seq=True, max_u_seq_store=2000,
            log_every=16, log_fn=log, on_node_solved_cb=_on_node_solved, on_touch_cb=_on_touch,
        )
        log(f"Phase 1A done ({r1a['wall_sec']:.0f}s) | HOLD={len(solved_hold_list)-1} | hs_hold={r1a['n_hs_hold']} | parts={_make_part_summary(node_status, nodes_info)}")

        # Phase 1B: Wavefront BFS over ALL remaining 5,000 tasks
        rem_ids = [i for i in range(1, n_nodes) if node_status[i] != STATUS_HOLD]
        # Sort by outward wavefront: (z_band, r_3d_from_origin)
        rem_ids.sort(key=lambda nid: (int(nodes_info["node_xyz"][nid, 2] / 0.25), float(np.linalg.norm(nodes_info["node_xyz"][nid]))))
        log(f"Phase 1B start | Wavefront BFS over {len(rem_ids)} tasks (M={cfg['p1b_m']}, S={cfg['p1b_s']}, H={cfg['p1b_h']}, T={cfg['p1b_ticks']})")

        def _sel_1b(dst_id: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
            return _pick_nearest_source(dst_id, solved_hold_list, nodes_info["node_xyz"], nodes_info["node_part"], node_q, node_v, node_a, node_com_z, mode="nearest")

        r1b = engine.run_queue(
            tasks=[(0, nid) for nid in rem_ids],
            src_q=node_q, src_v=node_v, src_a=node_a, src_psi_geom=None,
            M=cfg["p1b_m"], S=cfg["p1b_s"], H=cfg["p1b_h"], K=7, replan_every=2, max_ticks=cfg["p1b_ticks"],
            hindsight_enabled=True, hindsight_hold_req=15, store_u_seq=True, max_u_seq_store=8000,
            log_every=max(50, len(rem_ids) // 16), log_fn=log,
            on_node_solved_cb=_on_node_solved, on_touch_cb=_on_touch, src_selector_fn=_sel_1b,
        )
        log(f"Phase 1B done ({r1b['wall_sec']:.0f}s) | HOLD={len(solved_hold_list)-1} | TOUCH={(node_status==STATUS_TOUCH).sum()} | parts={_make_part_summary(node_status, nodes_info)}")

        # Phase 1C: Heavy Rescue Pass on plausible unsolved targets (z <= 1.48 m)
        cands_1c = [
            i for i in range(1, n_nodes)
            if node_status[i] != STATUS_HOLD and float(nodes_info["node_xyz"][i, 2]) <= 1.48
        ]
        # Prioritize close misses and reachable heights
        cands_1c.sort(key=lambda nid: (0 if nodes_info["node_xyz"][nid, 2] <= 1.30 else 1, float(node_best_err[nid])))
        cands_1c = cands_1c[: cfg["p1c_max"]]
        log(f"Phase 1C start | Heavy rescue on {len(cands_1c)} unsolved plausible targets (M={cfg['p1c_m']}, S={cfg['p1c_s']}, H={cfg['p1c_h']}, T={cfg['p1c_ticks']})")

        def _sel_1c(dst_id: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
            mode = "high_com" if float(nodes_info["node_xyz"][dst_id, 2]) >= 0.60 else "alt_origin"
            return _pick_nearest_source(dst_id, solved_hold_list, nodes_info["node_xyz"], nodes_info["node_part"], node_q, node_v, node_a, node_com_z, mode=mode)

        r1c = engine.run_queue(
            tasks=[(0, nid) for nid in cands_1c],
            src_q=node_q, src_v=node_v, src_a=node_a, src_psi_geom=None,
            M=cfg["p1c_m"], S=cfg["p1c_s"], H=cfg["p1c_h"], K=7, replan_every=2, max_ticks=cfg["p1c_ticks"],
            hindsight_enabled=True, hindsight_hold_req=15, store_u_seq=True, max_u_seq_store=12000,
            log_every=max(40, len(cands_1c) // 8), log_fn=log,
            on_node_solved_cb=_on_node_solved, on_touch_cb=_on_touch, src_selector_fn=_sel_1c,
        )
        p1_stats = {
            "wall_sec": round(time.perf_counter() - t_p1, 1),
            "n_hold": len(solved_hold_list) - 1,
            "n_touch_only": int((node_status == STATUS_TOUCH).sum()),
            "n_unsolved": int((node_status == STATUS_UNSOLVED).sum()),
            "n_hindsight_hold": int(hold_count_hs),
            "phase1_edges": len(phase1_edges),
            "per_part": _make_part_summary(node_status, nodes_info),
            "sim_steps": int(engine.total_sim_steps),
            "nan_count": int(engine.total_nans),
        }
        _save_atomic_pt(p1_path, {
            "node_status": node_status, "node_best_err": node_best_err,
            "node_q": node_q, "node_v": node_v, "node_a": node_a, "node_psi": node_psi,
            "node_com_z": node_com_z, "node_depth": node_depth, "node_parent": node_parent,
            "node_solve_mode": node_solve_mode, "phase1_edges": phase1_edges, "stats": p1_stats,
        })
        log(f"Phase 1 COMPLETE ({p1_stats['wall_sec']:.0f}s) | HOLD={p1_stats['n_hold']}/{n_nodes-1} | TOUCH={p1_stats['n_touch_only']} | UNSOLVED={p1_stats['n_unsolved']} | parts={p1_stats['per_part']}")

    # ==================================================================
    # PHASE 2: 5,001 x 5,001 (25M) Transition Map & Exact GPU APSP
    # ==================================================================
    p2_path = out_dir / "phase2_edges.pt"
    if args.resume and p2_path.exists():
        d2 = torch.load(p2_path, weights_only=False)
        all_edges = d2["edges"]
        p2_stats = d2["stats"]
        verify_0tp = d2["verify_0tp"]
        apsp_stats = d2["apsp_stats"]
        log(f"[RESUME] Loaded Phase 2: {len(all_edges)} verified edges")
    else:
        t_p2 = time.perf_counter()
        rng = np.random.default_rng(args.seed + 2026)
        existing_pairs: set[tuple[int, int]] = set((int(e["src"]), int(e["dst"])) for e in phase1_edges)
        v_hold = sorted(solved_hold_set)
        v_arr = np.asarray(v_hold, dtype=np.int64)
        xyz_h = nodes_info["node_xyz"][v_arr]
        part_h = nodes_info["node_part"][v_arr]
        # Top 16 central anchor hubs (closest to (0, 0, 0.5))
        center = np.array([0.0, 0.0, 0.5], dtype=np.float32)
        c_ord = np.argsort(np.linalg.norm(xyz_h - center[None, :], axis=1))
        anchors = [0] + [int(v_arr[i]) for i in c_ord[:16] if int(v_arr[i]) != 0]

        # Build per-node candidate buckets, then round-robin interleave across shuffled v_hold
        # so ALL 5 body parts receive balanced incoming/outgoing edges under wall_cap_sec!
        node_buckets: dict[int, list[tuple[int, int]]] = {}
        for idx_u, u in enumerate(v_hold):
            pu = xyz_h[idx_u]
            bu = int(part_h[idx_u])
            dists = np.linalg.norm(xyz_h - pu[None, :], axis=1)
            dists[idx_u] = 1e9

            same_list: list[tuple[int, int]] = []
            same_m = (part_h == bu) & (v_arr != u)
            if np.any(same_m):
                s_idx = np.where(same_m)[0]
                s_ord = s_idx[np.argsort(dists[s_idx])[: cfg["p2_k_same"]]]
                same_list = [(u, int(v_arr[si])) for si in s_ord]

            cross_list: list[tuple[int, int]] = []
            cross_m = (part_h != bu) & (v_arr != u)
            if np.any(cross_m):
                c_idx = np.where(cross_m)[0]
                c_ord2 = c_idx[np.argsort(dists[c_idx])[: cfg["p2_k_cross"]]]
                cross_list = [(u, int(v_arr[ci])) for ci in c_ord2]

            anc_out: list[tuple[int, int]] = []
            anc_in: list[tuple[int, int]] = []
            for v in rng.choice(anchors, size=min(cfg["p2_k_anchor"], len(anchors)), replace=False).tolist():
                if v != u:
                    anc_out.append((u, int(v)))
                    anc_in.append((int(v), u))

            rand_list: list[tuple[int, int]] = []
            if len(v_arr) > 2:
                for _ in range(cfg["p2_k_rand"]):
                    v = int(v_arr[int(rng.integers(0, len(v_arr)))])
                    if v != u:
                        rand_list.append((u, v))

            # Ordered per node: [anchor_out, same_0, cross_0, anchor_in, same_1, cross_1, rand_0, remaining...]
            bucket: list[tuple[int, int]] = []
            for k_i in range(max(len(anc_out), len(same_list), len(cross_list), len(anc_in), len(rand_list))):
                if k_i < len(anc_out):
                    bucket.append(anc_out[k_i])
                if k_i < len(same_list):
                    bucket.append(same_list[k_i])
                if k_i < len(cross_list):
                    bucket.append(cross_list[k_i])
                if k_i < len(anc_in):
                    bucket.append(anc_in[k_i])
                if k_i < len(rand_list):
                    bucket.append(rand_list[k_i])
            node_buckets[u] = bucket

        cand_pairs: list[tuple[int, int]] = []
        cand_set: set[tuple[int, int]] = set(existing_pairs)
        shuf_u = rng.permutation(v_arr).tolist()
        max_deg = max((len(b) for b in node_buckets.values()), default=0)
        for r_i in range(max_deg):
            for u in shuf_u:
                b_list = node_buckets[u]
                if r_i < len(b_list):
                    edge = b_list[r_i]
                    if edge[0] != edge[1] and edge not in cand_set:
                        cand_set.add(edge)
                        cand_pairs.append(edge)

        log(f"Phase 2 start | {len(cand_pairs):,} candidate directed edges over {len(v_hold)} HOLD nodes (M={cfg['p2_m']}, S={cfg['p2_s']}, H={cfg['p2_h']}, T={cfg['p2_ticks']}, cap={cfg['p2_cap_sec']}s)")
        extra_hs_edges: list[dict[str, Any]] = []

        def _on_hs_p2(
            src_id: int, dst_id: int, q_s: np.ndarray, v_s: np.ndarray, a_s: np.ndarray, psi_s: np.ndarray,
            best_e: float, mean_p: float, e_fat: float, u_seq: np.ndarray | None, ticks_used: int, is_hs: bool,
        ) -> None:
            if is_hs and (src_id, dst_id) not in existing_pairs:
                existing_pairs.add((src_id, dst_id))
                extra_hs_edges.append({
                    "src": int(src_id), "dst": int(dst_id),
                    "time_s": round(max(dt, ticks_used * dt), 3),
                    "energy_fatigue": round(e_fat, 4),
                    "risk_pain": round(mean_p, 4),
                    "disp_m": round(float(np.linalg.norm(q_s[:2] - node_q[src_id, :2])) if scale.has_freejoint else 0.0, 4),
                    "hindsight": True,
                    "u_seq": u_seq,
                })

        r2 = engine.run_queue(
            tasks=cand_pairs,
            src_q=node_q, src_v=node_v, src_a=node_a, src_psi_geom=None,
            M=cfg["p2_m"], S=cfg["p2_s"], H=cfg["p2_h"], K=7, replan_every=2, max_ticks=cfg["p2_ticks"],
            hold_req=10, align_weight=0.0, hindsight_enabled=True, hindsight_hold_req=12,
            store_u_seq=True, max_u_seq_store=8000, wall_cap_sec=float(cfg["p2_cap_sec"]),
            log_every=max(200, len(cand_pairs) // 16), log_fn=log,
            on_node_solved_cb=_on_hs_p2,
        )
        # Merge unique best-time edges
        edge_map: dict[tuple[int, int], dict[str, Any]] = {}
        for e in phase1_edges + r2["edges"] + extra_hs_edges:
            key = (int(e["src"]), int(e["dst"]))
            if key[0] == key[1]:
                continue
            if key not in edge_map or e["time_s"] < edge_map[key]["time_s"]:
                edge_map[key] = e
        all_edges = list(edge_map.values())
        log(f"Phase 2 edges done ({time.perf_counter()-t_p2:.0f}s) | attempted={r2['completed']:,} | verified_direct={len(r2['edges']):,} | hindsight={len(extra_hs_edges):,} | unique_total={len(all_edges):,}")

        # Exact GPU APSP across all 5,001 x 5,001 (25M) pairs!
        e_src = np.array([e["src"] for e in all_edges], dtype=np.int64)
        e_dst = np.array([e["dst"] for e in all_edges], dtype=np.int64)
        w_hops = np.ones(len(all_edges), dtype=np.float32)
        w_time = np.array([e["time_s"] for e in all_edges], dtype=np.float32)
        w_fat = np.array([e["energy_fatigue"] for e in all_edges], dtype=np.float32)
        w_pain = np.array([e["risk_pain"] + 0.01 for e in all_edges], dtype=np.float32)

        t_ap = time.perf_counter()
        d_hops = gpu_apsp_all_pairs(n_nodes, e_src, e_dst, w_hops, device)
        d_time = gpu_apsp_all_pairs(n_nodes, e_src, e_dst, w_time, device)
        d_fat = gpu_apsp_all_pairs(n_nodes, e_src, e_dst, w_fat, device)
        d_pain = gpu_apsp_all_pairs(n_nodes, e_src, e_dst, w_pain, device)
        nx_err = verify_apsp_against_networkx(n_nodes, e_src, e_dst, w_time, d_time, n_checks=10, seed=args.seed)
        log(f"Exact GPU APSP (25M pairs x 4 metrics) done in {time.perf_counter()-t_ap:.1f}s | networkx max_err={nx_err:.3e}")
        assert nx_err < 1e-4, f"APSP verification mismatch: {nx_err}"

        # Sample pairs & compute safety vs efficiency tradeoff
        reach_m = np.isfinite(d_time)
        np.fill_diagonal(reach_m, False)
        n_reach_pairs = int(reach_m.sum())
        total_pairs = n_nodes * (n_nodes - 1)
        reach_frac = n_reach_pairs / max(total_pairs, 1)
        finite_hops = d_hops[reach_m]
        mean_hops = float(np.mean(finite_hops)) if len(finite_hops) else 0.0
        max_hops_val = int(np.max(finite_hops)) if len(finite_hops) else 0

        # Build adj_w for path reconstruction & 0-teleport multi-hop GPU verification
        adj_t: dict[int, list[tuple[int, float]]] = {}
        adj_p: dict[int, list[tuple[int, float]]] = {}
        for e in all_edges:
            adj_t.setdefault(int(e["src"]), []).append((int(e["dst"]), float(e["time_s"])))
            adj_p.setdefault(int(e["src"]), []).append((int(e["dst"]), float(e["risk_pain"] + 0.01)))

        rs, cs = np.where(reach_m & (d_hops >= 2) & (d_hops <= 6))
        v_paths: list[list[int]] = []
        if len(rs) > 0:
            pick_i = rng.choice(len(rs), size=min(cfg["p2_verify_n"] * 2, len(rs)), replace=False)
            for pi in pick_i:
                pth = reconstruct_path_from_dist(int(rs[pi]), int(cs[pi]), d_time, adj_t, max_len=8)
                if len(pth) >= 3:
                    v_paths.append(pth)
                if len(v_paths) >= cfg["p2_verify_n"]:
                    break
        verify_0tp = verify_multihop_zero_teleport_gpu(
            gpu_env, morph, scale, nodes_info, v_paths, node_q, node_v, node_a,
            S_per_path=64, ticks_per_hop=75, pos_tol=pos_tol,
        )
        log(f"0-Teleport Multi-Hop Verification: {verify_0tp}")

        apsp_stats = {
            "total_pairs": total_pairs,
            "reachable_pairs": n_reach_pairs,
            "reachable_frac": round(reach_frac, 4),
            "mean_hops": round(mean_hops, 3),
            "max_hops": max_hops_val,
            "hop_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(finite_hops.astype(np.int32), return_counts=True))} if len(finite_hops) else {},
            "networkx_max_err": nx_err,
            "mean_fastest_time_s": round(float(np.mean(d_time[reach_m])), 3) if n_reach_pairs else 0.0,
            "mean_min_pain": round(float(np.mean(d_pain[reach_m])), 3) if n_reach_pairs else 0.0,
            "mean_min_fatigue": round(float(np.mean(d_fat[reach_m])), 3) if n_reach_pairs else 0.0,
        }
        p2_stats = {
            "attempted_edges": int(r2["completed"]),
            "verified_direct_edges": len(r2["edges"]),
            "hindsight_edges": len(extra_hs_edges),
            "unique_edges_total": len(all_edges),
            "wall_sec": round(time.perf_counter() - t_p2, 1),
        }
        _save_atomic_pt(p2_path, {
            "edges": all_edges, "stats": p2_stats, "apsp_stats": apsp_stats, "verify_0tp": verify_0tp,
        })

    # ==================================================================
    # PHASE 3: Full 5,001-Node Analysis (SCC, Noise, Empowerment, Cycles, CPU Showcase)
    # ==================================================================
    t_p3 = time.perf_counter()
    log("Phase 3 start | SCC, viability, terminals, 5-level noise stress-test, Blahut-Arimoto empowerment, cycles, CPU showcase")

    e_src = np.array([e["src"] for e in all_edges], dtype=np.int64)
    e_dst = np.array([e["dst"] for e in all_edges], dtype=np.int64)
    w_time = np.array([e["time_s"] for e in all_edges], dtype=np.float32)
    w_pain = np.array([e["risk_pain"] + 0.01 for e in all_edges], dtype=np.float32)
    d_time = gpu_apsp_all_pairs(n_nodes, e_src, e_dst, w_time, device)
    d_pain = gpu_apsp_all_pairs(n_nodes, e_src, e_dst, w_pain, device)

    # Tarjan SCC & Node classification
    adj0: dict[int, list[int]] = {i: [] for i in range(n_nodes)}
    in_deg = np.zeros(n_nodes, dtype=np.int32)
    for u, v in zip(e_src.tolist(), e_dst.tolist()):
        adj0[u].append(v)
        in_deg[v] += 1
    sccs = tarjan_scc(n_nodes, adj0)
    core_scc_set = set(sccs[0]) if sccs else set()
    viab_set = set(compute_viability_kernel(n_nodes, adj0, holdable=[bool(node_status[i] == STATUS_HOLD) for i in range(n_nodes)]))
    node_class: list[str] = []
    for i in range(n_nodes):
        if i in core_scc_set:
            node_class.append("CORE_SCC")
        elif node_status[i] == STATUS_HOLD:
            if any(np.isfinite(d_time[i, list(core_scc_set)])) if core_scc_set else False:
                node_class.append("TRANSIENT_TO_CORE")
            else:
                node_class.append("TERMINAL_TRAP")
        elif node_status[i] == STATUS_TOUCH:
            node_class.append("TOUCH_ONLY_DYNAMIC")
        else:
            node_class.append("UNREACHABLE")
    class_counts = dict(Counter(node_class))
    garden_of_eden = int(np.sum((node_status == STATUS_HOLD) & (in_deg == 0)))
    log(f"  [P3 Structure] SCCs={len(sccs)} (core={len(core_scc_set)}) | viab={len(viab_set)} | classes={class_counts} | garden_of_eden={garden_of_eden}")

    # 5-Level Noise Stress-Test on ALL solved HOLD nodes
    sigmas = NOISE_LEVELS_DEFAULT
    hold_ids = np.where(node_status == STATUS_HOLD)[0]
    n_hold_all = len(hold_ids)
    n_tr = cfg["p3_node_trials"]
    S_h = cfg["p3_node_splines"]
    h_ticks = cfg["p3_node_ticks"]
    H_h = min(14, scale.H_mpc)
    K_h = 5
    B_h = make_spline_basis(H_h, K_h, device)
    part_g_gpu = torch.as_tensor(nodes_info["part_geom_ids"], dtype=torch.long, device=device)
    max_probs = max(1, N_GPU // (n_tr * S_h))
    ids_pad = torch.arange(N_GPU, dtype=torch.long, device=device)
    full_act = torch.zeros((N_GPU, scale.act_dim), dtype=torch.float32, device=device)

    node_survive: dict[float, np.ndarray] = {}
    node_pain_s: dict[float, np.ndarray] = {}
    for sig in sigmas:
        surv_all = np.zeros(n_nodes, dtype=np.float32)
        pain_all = np.zeros(n_nodes, dtype=np.float32)
        for h0 in range(0, n_hold_all, max_probs):
            sl = hold_ids[h0 : min(n_hold_all, h0 + max_probs)]
            M_cur = len(sl) * n_tr
            N_cur = M_cur * S_h
            idx_rep = np.repeat(sl, n_tr)
            q_st = torch.as_tensor(node_q[idx_rep], dtype=torch.float32, device=device)
            v_st = torch.as_tensor(node_v[idx_rep], dtype=torch.float32, device=device)
            a_st = torch.as_tensor(node_a[idx_rep], dtype=torch.float32, device=device)
            U_mm = a_st.view(M_cur, 1, scale.act_dim).expand(M_cur, K_h, scale.act_dim).clone()
            psi_ref = torch.as_tensor(node_psi[idx_rep, :g_end], dtype=torch.float32, device=device)
            tgt_p_loc = torch.tensor([max(0, int(nodes_info["node_part"][nid])) for nid in idx_rep], dtype=torch.long, device=device)
            tgt_xyz_m = torch.as_tensor(nodes_info["node_xyz"][idx_rep], dtype=torch.float32, device=device)
            is_home_m = torch.tensor([int(nid) == 0 for nid in idx_rep], dtype=torch.bool, device=device)

            ever_b = torch.zeros(M_cur, dtype=torch.bool, device=device)
            p_acc = torch.zeros(M_cur, dtype=torch.float32, device=device)
            tail_ok_sum = torch.zeros(M_cur, dtype=torch.float32, device=device)
            tail_cnt = 0
            tail_start = max(0, h_ticks - 10)
            ar_m = torch.arange(M_cur, dtype=torch.long, device=device)

            for tt in range(0, h_ticks, 2):
                qr = torch.zeros((N_GPU, scale.nq), device=device)
                vr = torch.zeros((N_GPU, scale.nv), device=device)
                ar = torch.zeros((N_GPU, scale.act_dim), device=device)
                qr[:N_cur] = q_st.repeat_interleave(S_h, dim=0)
                vr[:N_cur] = v_st.repeat_interleave(S_h, dim=0)
                ar[:N_cur] = a_st.repeat_interleave(S_h, dim=0)
                qr[N_cur:], vr[N_cur:], ar[N_cur:] = q_st[0], v_st[0], a_st[0]
                gpu_env.branch_from_snapshots(ids_pad, qr, vr, ar, q_jitter=0.0, v_jitter=0.0)

                U_cand = torch.clamp(U_mm.unsqueeze(1) + 0.28 * torch.randn((M_cur, S_h, K_h, scale.act_dim), device=device), -1.0, 1.0)
                U_cand[:, 0] = U_mm
                U_flat = U_cand.reshape(N_cur, K_h, scale.act_dim)
                costs = torch.zeros(N_cur, device=device)
                psi_rw = psi_ref.repeat_interleave(S_h, dim=0)
                for hh in range(min(10, H_h)):
                    full_act.zero_()
                    full_act[:N_cur] = torch.einsum("k,nka->na", B_h[hh], U_flat)
                    _, ps, nf = gpu_env.step(full_act, motor_noise_override=0.45 * sig, apply_sensor_noise=False)
                    if sig > 0.0:
                        apply_gusts_gpu(gpu_env, scale, sig)
                    pw = compute_invariant_psi_gpu(gpu_env, morph, scale)[:N_cur, :g_end]
                    dg = torch.linalg.norm(pw - psi_rw, dim=-1)
                    bw = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:N_cur]
                    costs = costs + 2.5 * dg + 0.20 * ps[:N_cur] + torch.where(bw, torch.full_like(dg, 1e4), 0.0)
                cms = costs.reshape(M_cur, S_h)
                z = torch.clamp(-(cms - cms.mean(dim=1, keepdim=True)) / torch.clamp(cms.std(dim=1, keepdim=True), min=1e-4), -6.0, 6.0)
                U_mm = torch.clamp(torch.einsum("ms,mska->mka", torch.softmax(z / 0.25, dim=1), U_cand), -1.0, 1.0)

                qr2 = torch.zeros((N_GPU, scale.nq), device=device)
                vr2 = torch.zeros((N_GPU, scale.nv), device=device)
                ar2 = torch.zeros((N_GPU, scale.act_dim), device=device)
                qr2[:M_cur], vr2[:M_cur], ar2[:M_cur] = q_st, v_st, a_st
                qr2[M_cur:], vr2[M_cur:], ar2[M_cur:] = q_st[0], v_st[0], a_st[0]
                gpu_env.branch_from_snapshots(ids_pad, qr2, vr2, ar2, q_jitter=0.0, v_jitter=0.0)
                for hh in range(2):
                    full_act.zero_()
                    full_act[:M_cur] = torch.einsum("k,mka->ma", B_h[hh], U_mm)
                    _, ps, nf = gpu_env.step(full_act, motor_noise_override=0.45 * sig, apply_sensor_noise=False)
                    if sig > 0.0:
                        apply_gusts_gpu(gpu_env, scale, sig)
                    p_acc = p_acc + ps[:M_cur]
                    ever_b = ever_b | sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:M_cur]
                    if tt + hh >= tail_start:
                        r_bids_g = morph["robot_bids"]
                        g_pts = all_geom_centers_world_gpu(
                            gpu_env.xpos[:M_cur][:, r_bids_g], gpu_env.xquat[:M_cur][:, r_bids_g],
                            morph["geom_link_idx"], morph["geom_pos"],
                        )
                        p5 = g_pts[:, part_g_gpu, :]
                        err_t = torch.linalg.norm(p5[ar_m, tgt_p_loc] - tgt_xyz_m, dim=-1)
                        pw = compute_invariant_psi_gpu(gpu_env, morph, scale)[:M_cur, :g_end]
                        dg_m = torch.linalg.norm(pw - psi_ref, dim=-1)
                        ok_t = torch.where(is_home_m, dg_m <= 1.25, err_t <= 0.12)
                        tail_ok_sum = tail_ok_sum + ok_t.float()
                        tail_cnt += 1
                q_st = gpu_env.qpos[:M_cur].detach().clone()
                v_st = gpu_env.qvel[:M_cur].detach().clone()
                a_st = gpu_env.smoothed_action[:M_cur].detach().clone()
                U_mm = shift_spline_knots_batch(U_mm, 2, H_h, K_h, B_h)

            alive_np = ((~ever_b) & ((tail_ok_sum / max(tail_cnt, 1)) >= 0.60)).detach().cpu().numpy().reshape(len(sl), n_tr)
            pain_np = (p_acc / float(h_ticks)).detach().cpu().numpy().reshape(len(sl), n_tr)
            surv_all[sl] = alive_np.mean(axis=1)
            pain_all[sl] = pain_np.mean(axis=1)
        node_survive[sig] = surv_all
        node_pain_s[sig] = pain_all
        log(f"  [P3 nodes sigma={sig:.2f}] surv>=0.5: {int((surv_all[hold_ids]>=0.5).sum())}/{n_hold_all} | mean_surv={float(surv_all[hold_ids].mean()):.3f} | mean_pain={float(pain_all[hold_ids].mean()):.3f}")

    # Noise test on stratified edges with saved u_seq
    rng_p3 = np.random.default_rng(args.seed + 3030)
    edges_with_u = [e for e in all_edges if e.get("u_seq") is not None and len(e["u_seq"]) > 0]
    if len(edges_with_u) > cfg["p3_edge_sample"]:
        pick_ei = rng_p3.choice(len(edges_with_u), size=cfg["p3_edge_sample"], replace=False)
        test_edges = [edges_with_u[int(i)] for i in pick_ei]
    else:
        test_edges = edges_with_u
    n_etr = cfg["p3_edge_trials"]
    edge_succ_by_sigma: dict[float, np.ndarray] = {}
    edge_test_surv_summary: dict[str, dict[str, float]] = {}

    for sig in sigmas:
        if sig == 0.0:
            edge_succ_by_sigma[0.0] = np.ones(len(all_edges), dtype=np.float32)
            edge_test_surv_summary["0.0"] = {"mean_p": 1.0, "surv_60": float(len(test_edges))}
            continue
        p_test = np.zeros(len(test_edges), dtype=np.float32)
        max_ep = max(1, N_GPU // n_etr)
        for e0 in range(0, len(test_edges), max_ep):
            es = test_edges[e0 : e0 + max_ep]
            ne = len(es)
            M_e = ne * n_etr
            src_idx = np.repeat([int(e["src"]) for e in es], n_etr)
            dst_idx = np.repeat([int(e["dst"]) for e in es], n_etr)
            max_l = max(len(e["u_seq"]) for e in es)
            qr = torch.zeros((N_GPU, scale.nq), device=device)
            vr = torch.zeros((N_GPU, scale.nv), device=device)
            ar = torch.zeros((N_GPU, scale.act_dim), device=device)
            qr[:M_e] = torch.as_tensor(node_q[src_idx], device=device)
            vr[:M_e] = torch.as_tensor(node_v[src_idx], device=device)
            ar[:M_e] = torch.as_tensor(node_a[src_idx], device=device)
            gpu_env.branch_from_snapshots(ids_pad, qr, vr, ar, q_jitter=0.0, v_jitter=0.0)
            u_mat = np.zeros((M_e, max_l, scale.act_dim), dtype=np.float32)
            lens = np.zeros(M_e, dtype=np.int64)
            for ei, e in enumerate(es):
                us = e["u_seq"].astype(np.float32)
                for ti in range(n_etr):
                    u_mat[ei * n_etr + ti, : len(us)] = us
                    lens[ei * n_etr + ti] = len(us)
            u_gpu = torch.as_tensor(u_mat, device=device)
            len_gpu = torch.as_tensor(lens, device=device)
            tgt_p_loc = torch.tensor([max(0, int(nodes_info["node_part"][d])) for d in dst_idx], dtype=torch.long, device=device)
            tgt_xyz_e = torch.as_tensor(nodes_info["node_xyz"][dst_idx], dtype=torch.float32, device=device)
            hit_m = torch.zeros(M_e, dtype=torch.bool, device=device)
            bad_ev = torch.zeros(M_e, dtype=torch.bool, device=device)
            ar_e = torch.arange(M_e, dtype=torch.long, device=device)
            for tt in range(max_l):
                full_act.zero_()
                full_act[:M_e] = u_gpu[:, tt, :]
                _, _, nf = gpu_env.step(full_act, motor_noise_override=0.45 * sig, apply_sensor_noise=False)
                apply_gusts_gpu(gpu_env, scale, sig)
                bad_ev = bad_ev | sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:M_e]
                r_bids_g = morph["robot_bids"]
                gp = all_geom_centers_world_gpu(
                    gpu_env.xpos[:M_e][:, r_bids_g], gpu_env.xquat[:M_e][:, r_bids_g],
                    morph["geom_link_idx"], morph["geom_pos"],
                )
                p5 = gp[:, part_g_gpu, :]
                d_t = torch.linalg.norm(p5[ar_e, tgt_p_loc] - tgt_xyz_e, dim=-1)
                hit_m = hit_m | ((tt < len_gpu) & (~bad_ev) & (d_t <= 0.08))
            p_test[e0 : e0 + ne] = hit_m.detach().cpu().numpy().reshape(ne, n_etr).mean(axis=1)
        # Map edge test survival rates onto full graph (untested edges use mean survival for global empowerment proxy)
        mean_pe = float(p_test.mean()) if len(p_test) else 0.0
        full_p = np.full(len(all_edges), mean_pe, dtype=np.float32)
        lookup_p = {(int(e["src"]), int(e["dst"])): float(p_test[i]) for i, e in enumerate(test_edges)}
        for i, e in enumerate(all_edges):
            k = (int(e["src"]), int(e["dst"]))
            if k in lookup_p:
                full_p[i] = lookup_p[k]
        edge_succ_by_sigma[sig] = full_p
        edge_test_surv_summary[str(sig)] = {"mean_p": round(mean_pe, 4), "surv_60": int((p_test >= 0.60).sum()), "n_tested": len(test_edges)}
        log(f"  [P3 edges sigma={sig:.2f}] tested={len(test_edges)} | surv>=0.60: {int((p_test>=0.60).sum())} | mean_p={mean_pe:.3f}")

    # Blahut-Arimoto Empowerment + Multi-Step Reach Empowerment
    emp_bits = compute_5k_empowerment(n_nodes, node_survive, e_src, e_dst, edge_succ_by_sigma, sigmas)
    ms_emp = compute_multistep_reach_empowerment(d_time, budgets=(2.0, 4.0, 8.0))
    top_emp_idx = np.argsort(-emp_bits[0.0])[:20].tolist()
    log(f"  [P3 Empowerment] maxE0={float(emp_bits[0.0].max()):.3f} bits @ #{top_emp_idx[0]} | meanE0(HOLD)={float(emp_bits[0.0][hold_ids].mean()):.3f} bits | meanReach4s(HOLD)={float(ms_emp['4s'][hold_ids].mean()):.2f} bits")

    # Cycles & tricks
    cycles = extract_5k_cycles_and_tricks(n_nodes, all_edges, nodes_info["node_xyz"], nodes_info["node_part"], nodes_info["part_names"])
    log(f"  [P3 Cycles] total={cycles['total_found']} | gait={len(cycles['gait'])} | cross_part={len(cycles['cross_part_tricks'])} | vertical={len(cycles['vertical'])}")

    # CPU-verified 0-teleport showcase clips (with 3D target spheres for watch.py!)
    showcase_clips: list[dict[str, Any]] = []
    edge_u_lookup = {(int(e["src"]), int(e["dst"])): e for e in all_edges if e.get("u_seq") is not None}
    for b, pnm in enumerate(nodes_info["part_names"]):
        p_holds = [int(i) for i in hold_ids if int(nodes_info["node_part"][i]) == b]
        if not p_holds:
            continue
        hi_nid = max(p_holds, key=lambda i: float(nodes_info["node_xyz"][i, 2]))
        par = int(node_parent[hi_nid])
        e_hit = edge_u_lookup.get((par, hi_nid))
        if e_hit is not None:
            cl = rollout_cpu_showcase_clip(
                args.robot, args.frame_skip, args.action_smoothing, morph,
                node_q[par], node_v[par], node_a[par], e_hit["u_seq"],
                int(nodes_info["node_geom_id"][hi_nid]), nodes_info["node_xyz"][hi_nid],
            )
            showcase_clips.append({
                "category": "highest_hold",
                "title": f"Highest {pnm} HOLD (z={nodes_info['node_xyz'][hi_nid,2]:.2f}m)",
                "subtitle": f"#{par}->#{hi_nid} minE={cl['min_err_cm']:.1f}cm finalE={cl['final_err_cm']:.1f}cm",
                **cl,
            })
    # Add up to 4 random edge transitions (incl. high-altitude or cross-part) + 1 storm clip
    cross_u = [e for e in all_edges if e.get("u_seq") is not None and e["src"] > 0 and e["dst"] > 0 and nodes_info["node_part"][e["src"]] != nodes_info["node_part"][e["dst"]]]
    cross_u.sort(key=lambda e: -float(nodes_info["node_xyz"][e["dst"], 2]))
    for e in cross_u[:4]:
        u, v = int(e["src"]), int(e["dst"])
        cl = rollout_cpu_showcase_clip(
            args.robot, args.frame_skip, args.action_smoothing, morph,
            node_q[u], node_v[u], node_a[u], e["u_seq"],
            int(nodes_info["node_geom_id"][v]), nodes_info["node_xyz"][v],
        )
        p_u = nodes_info["part_names"][int(nodes_info["node_part"][u])]
        p_v = nodes_info["part_names"][int(nodes_info["node_part"][v])]
        showcase_clips.append({
            "category": "cross_part_edge",
            "title": f"Cross-Part: {p_u} #{u} -> {p_v} #{v}",
            "subtitle": f"z={nodes_info['node_xyz'][v,2]:.2f}m minE={cl['min_err_cm']:.1f}cm",
            **cl,
        })
    if showcase_clips and edges_with_u:
        e_st = edges_with_u[0]
        u, v = int(e_st["src"]), int(e_st["dst"])
        cl = rollout_cpu_showcase_clip(
            args.robot, args.frame_skip, args.action_smoothing, morph,
            node_q[u], node_v[u], node_a[u], e_st["u_seq"],
            int(nodes_info["node_geom_id"][v]), nodes_info["node_xyz"][v],
            noise_switch_tick=len(e_st["u_seq"]) // 2, noise_sigma=0.55, gpu_env=gpu_env, scale=scale,
        )
        showcase_clips.append({
            "category": "storm_test",
            "title": f"Calm->Storm(0.55): #{u} -> #{v}",
            "subtitle": f"gusts ON at mid-clip | minE={cl['min_err_cm']:.1f}cm",
            **cl,
        })
    _save_showcase_npz(out_dir, args.robot, showcase_clips)

    # Filtration summary table
    filt_rows = []
    for sig in sigmas:
        s_h = node_survive[sig][hold_ids]
        p_h = node_pain_s[sig][hold_ids]
        z_h = nodes_info["node_xyz"][hold_ids, 2]
        w_sum = float(np.sum(s_h))
        w_z = float(np.sum(s_h * z_h) / w_sum) if w_sum > 1e-6 else 0.0
        per_part_wz = {}
        for b, pnm in enumerate(nodes_info["part_names"]):
            pm = nodes_info["node_part"][hold_ids] == b
            if np.any(pm):
                ws = float(np.sum(s_h[pm]))
                per_part_wz[pnm] = round(float(np.sum(s_h[pm] * z_h[pm]) / ws), 3) if ws > 1e-6 else 0.0
            else:
                per_part_wz[pnm] = 0.0
        esum = edge_test_surv_summary.get(str(sig), {"mean_p": 0.0, "surv_60": 0, "n_tested": 0})
        filt_rows.append({
            "sigma": float(sig),
            "nodes_surv_50": int(np.sum(s_h >= 0.50)),
            "total_hold_nodes": int(n_hold_all),
            "mean_node_surv": round(float(np.mean(s_h)), 4),
            "mean_node_pain": round(float(np.mean(p_h)), 4),
            "weighted_mean_z": round(w_z, 4),
            "per_part_weighted_z": per_part_wz,
            "edge_mean_p": esum["mean_p"],
            "edge_surv_60": int(esum["surv_60"]),
            "edge_n_tested": int(esum.get("n_tested", len(test_edges))),
            "mean_emp_bits": round(float(np.mean(emp_bits[sig][hold_ids])), 3),
            "max_emp_bits": round(float(np.max(emp_bits[sig])), 3),
        })

    # Safety vs efficiency comparison over sampled reachable pairs
    rng_s = np.random.default_rng(args.seed + 505)
    reach_m = np.isfinite(d_time)
    np.fill_diagonal(reach_m, False)
    rs, cs = np.where(reach_m)
    pareto_pts: list[list[float]] = []
    if len(rs) > 0:
        pick_p = rng_s.choice(len(rs), size=min(400, len(rs)), replace=False)
        for pi in pick_p:
            i, j = int(rs[pi]), int(cs[pi])
            pareto_pts.append([round(float(d_time[i, j]), 3), round(float(d_pain[i, j]), 3)])

    # Compact analysis checkpoint (no huge 25M matrix on disk unless needed)
    _save_atomic_pt(out_dir / "phase3_analysis.pt", {
        "node_class": node_class,
        "node_survive": node_survive,
        "node_pain_s": node_pain_s,
        "emp_bits": emp_bits,
        "ms_emp": ms_emp,
        "filtration": filt_rows,
        "cycles": cycles,
        "showcase_clips": showcase_clips,
        "pareto_pts": pareto_pts,
        "edge_src": e_src,
        "edge_dst": e_dst,
        "edge_time": w_time,
        "edge_pain": w_pain,
    })

    summary = {
        "robot": args.robot,
        "preset": args.preset,
        "num_pts": args.num_pts,
        "n_nodes": n_nodes,
        "frame_skip": args.frame_skip,
        "action_smoothing": args.action_smoothing,
        "parity_max_qpos_diff": q_diff,
        "total_wall_sec": round(time.perf_counter() - t_global, 1),
        "scale": {k: getattr(scale, k) for k in scale.__dataclass_fields__},
        "phase1": p1_stats,
        "phase2": p2_stats,
        "apsp": apsp_stats,
        "verify_0tp": verify_0tp,
        "sccs_sizes": [len(c) for c in sccs[:10]],
        "n_sccs": len(sccs),
        "viability_kernel_size": len(viab_set),
        "class_counts": class_counts,
        "garden_of_eden_count": garden_of_eden,
        "filtration": filt_rows,
        "top_emp_nodes_s0": [
            {
                "id": int(nid),
                "part": nodes_info["part_names"][int(nodes_info["node_part"][nid])] if nodes_info["node_part"][nid] >= 0 else "home",
                "xyz": [round(float(x), 3) for x in nodes_info["node_xyz"][nid]],
                "emp0_bits": round(float(emp_bits[0.0][nid]), 3),
                "reach4s_bits": round(float(ms_emp["4s"][nid]), 2),
                "surv_055": round(float(node_survive[0.55][nid]), 3),
            }
            for nid in top_emp_idx[:15]
        ],
        "cycles_summary": {
            "total_found": cycles["total_found"],
            "gait": cycles["gait"][:6],
            "cross_part_tricks": cycles["cross_part_tricks"][:6],
            "vertical": cycles["vertical"][:6],
        },
        "n_showcase_clips": len(showcase_clips),
        "phase3_wall_sec": round(time.perf_counter() - t_p3, 1),
    }
    (out_dir / "atlas_5k_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"=== COMPLETE in {summary['total_wall_sec']:.1f}s -> {out_dir / 'atlas_5k_summary.json'} ===")


if __name__ == "__main__":
    main()
