"""Core Library for the 5,001-Node Half-Cube Transition Map & 25M-Pair Capability Analysis.

Reuses physical scaling, invariant posture descriptor, pain/fatigue/gust models, spline basis,
Tarjan SCC, viability kernel, and exact Blahut-Arimoto capacity from `non_ml_atlas_core.py`.
Adds:
  - `resolve_5_body_parts` & `build_5001_nodes` (using `build_fixed_half_cube_targets`).
  - `BatchedGPUReachEngine`: pure-GPU authoritative rollouts with dynamic queue refill,
    distance-adaptive z-scored MPPI softmax, stall-triggered Tabu Escape, optional post-approach
    full-posture alignment, and GPU cross-task hindsight detection (`TOUCH` & `HOLD`).
  - `gpu_apsp_all_pairs`: exact PyTorch GPU sparse Bellman-Ford over all 5,001 x 5,001 (25M) pairs
    with `networkx` Dijkstra verification helper.
  - Fast 5K empowerment, multi-step reach empowerment, cycle/trick extraction, 0-teleport
    continuous multi-hop GPU verification, and CPU parity showcase rollout.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import mujoco
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

from blind_env import BlindRobotEnv
from fixed_cube_her_ppo import (
    all_geom_centers_world_cpu,
    all_geom_centers_world_gpu,
    build_fixed_half_cube_targets,
)
from non_ml_atlas_core import (
    NOISE_LEVELS_DEFAULT,
    BodyPhysicalScale,
    apply_gusts_cpu,
    apply_gusts_gpu,
    blahut_arimoto_capacity,
    build_parameter_registry,
    compute_com_pos_cpu,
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
from universal_gpu_env import UniversalMjWarpEnv


BODY_PARTS_5: tuple[str, ...] = ("head", "l_hand", "r_hand", "l_foot", "r_foot")

# Status codes for nodes
STATUS_UNSOLVED = 0
STATUS_TOUCH = 1
STATUS_HOLD = 2


def resolve_5_body_parts(morph: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    gnames: list[str] = morph["geom_names"]
    found_names: list[str] = []
    found_ids: list[int] = []
    for nm in BODY_PARTS_5:
        if nm in gnames:
            found_names.append(nm)
            found_ids.append(gnames.index(nm))
    if len(found_ids) != 5:
        raise ValueError(f"Expected all 5 body parts {BODY_PARTS_5} in geom_names {gnames}, found {found_names}")
    return found_names, np.array(found_ids, dtype=np.int64)


def build_5001_nodes(
    morph: dict[str, Any],
    num_pts: int = 1000,
    grid_seed: int = 202608,
) -> dict[str, Any]:
    """Construct Node 0 (initial state) + 5 * `num_pts` half-cube target nodes.

    `pts_xyz`: `(num_pts, 3)` i.i.d. uniform in `[-1.5 L, 1.5 L]^2 x [z_floor + 0.035, z_floor + 1.5 L]`,
               sorted by `z*` by `build_fixed_half_cube_targets`.
    `node_id = 1 + b * num_pts + k` for `b in 0..4`, `k in 0..num_pts-1`.
    """
    part_names, part_geom_ids = resolve_5_body_parts(morph)
    L_span = float(morph["L_span"])
    z_floor = float(morph["z_floor"])
    pts_xyz = build_fixed_half_cube_targets(L_span, z_floor, num_pts, grid_seed=grid_seed)  # (P, 3)

    n_nodes = 1 + 5 * num_pts
    node_part = np.full(n_nodes, -1, dtype=np.int64)        # local 0..4 (-1 for Node 0)
    node_geom_id = np.full(n_nodes, -1, dtype=np.int64)     # index into morph["geom_names"]
    node_pt_idx = np.full(n_nodes, -1, dtype=np.int64)      # 0..P-1
    node_xyz = np.zeros((n_nodes, 3), dtype=np.float32)

    for b in range(5):
        s = 1 + b * num_pts
        e = s + num_pts
        node_part[s:e] = b
        node_geom_id[s:e] = int(part_geom_ids[b])
        node_pt_idx[s:e] = np.arange(num_pts, dtype=np.int64)
        node_xyz[s:e] = pts_xyz

    return {
        "n_nodes": n_nodes,
        "num_pts": num_pts,
        "grid_seed": grid_seed,
        "part_names": part_names,
        "part_geom_ids": part_geom_ids,
        "pts_xyz": pts_xyz,
        "node_part": node_part,
        "node_geom_id": node_geom_id,
        "node_pt_idx": node_pt_idx,
        "node_xyz": node_xyz,
        "L_span": L_span,
        "z_floor": z_floor,
    }


def _compute_part_pos_and_spd_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    part_geom_ids_gpu: torch.Tensor,
    prev_pts: torch.Tensor | None = None,
    dt: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(N, 5, 3)` world positions and `(N, 5)` finite-difference speeds of the 5 tracked geoms."""
    r_bids = morph["robot_bids"]
    g_pts = all_geom_centers_world_gpu(
        gpu_env.xpos[:, r_bids], gpu_env.xquat[:, r_bids], morph["geom_link_idx"], morph["geom_pos"]
    )  # (N, G, 3)
    p5 = g_pts[:, part_geom_ids_gpu, :]  # (N, 5, 3)
    if prev_pts is None:
        spd = torch.zeros(p5.shape[:2], dtype=torch.float32, device=p5.device)
    else:
        p5 = p5[: prev_pts.shape[0]]
        spd = torch.linalg.norm(p5 - prev_pts, dim=-1) / max(dt, 1e-6)
    return p5, spd


def compute_node_psi_geom_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
) -> torch.Tensor:
    g_end = 3 + 3 * scale.n_links + scale.act_dim
    return compute_invariant_psi_gpu(gpu_env, morph, scale)[:, :g_end]


class BatchedGPUReachEngine:
    """Pure-GPU batched Dial-MPC + Tabu Escape + Cross-Task Hindsight reach engine.

    Runs `M` active task slots x `S` splines per slot inside one `UniversalMjWarpEnv` (`N = M * S`),
    advancing the `M` authoritative trajectories directly on GPU (zero CPU loop overhead).
    STRICTLY zero pain, zero fatigue, zero noise inside the MPC planning cost (passively logged!).
    """

    def __init__(
        self,
        gpu_env: UniversalMjWarpEnv,
        morph: dict[str, Any],
        scale: BodyPhysicalScale,
        nodes_info: dict[str, Any],
        pos_tol: float = 0.050,
        v_calm: float = 0.30,
        hold_ticks_req: int = 15,
    ) -> None:
        self.gpu_env = gpu_env
        self.morph = morph
        self.scale = scale
        self.nodes_info = nodes_info
        self.dev = gpu_env.device
        self.pos_tol = float(pos_tol)
        self.v_calm = float(v_calm)
        self.hold_ticks_req = int(hold_ticks_req)

        self.num_pts = int(nodes_info["num_pts"])
        self.n_nodes = int(nodes_info["n_nodes"])
        self.part_geom_ids_gpu = torch.as_tensor(nodes_info["part_geom_ids"], dtype=torch.long, device=self.dev)
        self.pts_xyz_gpu = torch.as_tensor(nodes_info["pts_xyz"], dtype=torch.float32, device=self.dev)  # (P, 3)
        self.g_end = 3 + 3 * scale.n_links + scale.act_dim
        self.total_sim_steps = 0
        self.total_nans = 0

    @torch.no_grad()
    def run_queue(
        self,
        tasks: list[tuple[int, int]],
        src_q: np.ndarray,
        src_v: np.ndarray,
        src_a: np.ndarray,
        src_psi_geom: np.ndarray | None,
        M: int,
        S: int,
        H: int,
        K: int,
        replan_every: int,
        max_ticks: int,
        hold_req: int | None = None,
        align_weight: float = 0.0,
        use_tabu: bool = True,
        stall_replans: int = 10,
        escape_replans: int = 10,
        init_sigmas: tuple[float, ...] = (0.85, 0.50, 0.25),
        step_sigmas: tuple[float, ...] = (0.55, 0.14),
        temp_z: float = 0.25,
        hindsight_enabled: bool = True,
        hindsight_hold_req: int = 15,
        store_u_seq: bool = True,
        max_u_seq_store: int = 20000,
        wall_cap_sec: float | None = None,
        log_every: int = 250,
        log_fn: Callable[[str], None] | None = None,
        on_node_solved_cb: Callable[[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray | None, int, bool], None] | None = None,
        on_touch_cb: Callable[[int, float, float, int], None] | None = None,
        on_checkpoint_cb: Callable[[int], None] | None = None,
        checkpoint_every: int = 5000,
        src_selector_fn: Callable[[int], tuple[int, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> dict[str, Any]:
        """Process a dynamic queue of `(src_node_id, dst_node_id)` tasks across `M` parallel slots.

        If `src_selector_fn(dst_node_id)` is provided, it overrides `src_node_id` right when the
        task is popped (so newly solved wavefront nodes are immediately used as stepping stones!).
        """
        dev = self.dev
        gpu_env = self.gpu_env
        morph = self.morph
        scale = self.scale
        N_tot = gpu_env.num_envs
        N_act = M * S
        assert N_act <= N_tot, f"M*S={N_act} exceeds gpu_env.num_envs={N_tot}"

        hold_needed = int(self.hold_ticks_req if hold_req is None else hold_req)
        B = make_spline_basis(H, K, dev)
        A = scale.act_dim
        nq = scale.nq
        nv = scale.nv
        dt = scale.dt
        ids_pad = torch.arange(N_tot, dtype=torch.long, device=dev)
        ar_m = torch.arange(M, dtype=torch.long, device=dev)
        ar_act = torch.arange(N_act, dtype=torch.long, device=dev)
        MAX_TABU = 4

        node_geom_id = self.nodes_info["node_geom_id"]
        node_xyz = self.nodes_info["node_xyz"]
        node_part = self.nodes_info["node_part"]

        # Persistent GPU state for the M active slots
        q_m = torch.zeros((M, nq), dtype=torch.float32, device=dev)
        v_m = torch.zeros((M, nv), dtype=torch.float32, device=dev)
        a_m = torch.zeros((M, A), dtype=torch.float32, device=dev)
        U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
        w_part_m = torch.zeros(M, dtype=torch.long, device=dev)
        w_tgt_m = torch.zeros((M, 3), dtype=torch.float32, device=dev)
        w_psi_tgt_m = torch.zeros((M, self.g_end), dtype=torch.float32, device=dev)
        w_has_psi_m = torch.zeros(M, dtype=torch.bool, device=dev)
        tabu_q = torch.zeros((M, MAX_TABU, nq), dtype=torch.float32, device=dev)
        tabu_valid = torch.zeros((M, MAX_TABU), dtype=torch.bool, device=dev)
        prev_pts_m = torch.zeros((M, 5, 3), dtype=torch.float32, device=dev)

        # Hindsight per-slot counters: consecutive calm-hold ticks on each (b, k) pair
        hs_streak = torch.zeros((M, 5, self.num_pts), dtype=torch.int16, device=dev) if hindsight_enabled else None

        # Python slot bookkeeping
        active = [False] * M
        slot_src = [-1] * M
        slot_dst = [-1] * M
        slot_part_local = [0] * M
        slot_tick = [0] * M
        slot_is_first = [True] * M
        slot_hold_streak = [0] * M
        slot_best_err = [999.0] * M
        slot_best_tick = [0] * M
        slot_touched = [False] * M
        slot_pain_sum = [0.0] * M
        slot_fat = [0.0] * M
        slot_start_xy = np.zeros((M, 2), dtype=np.float32)
        slot_u_hist: list[list[np.ndarray]] = [[] for _ in range(M)]
        slot_tabu_ptr = [0] * M
        slot_recent_best = [9.9] * M
        slot_esc_start_d = [9.9] * M
        slot_stall = [0] * M
        slot_esc_rem = [0] * M
        slot_esc_count = [0] * M
        slot_calm_snap: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None] = [None] * M

        # Precompute node-0 safe fallback snapshot on GPU
        q_pad_def = torch.as_tensor(src_q[0], dtype=torch.float32, device=dev)
        v_pad_def = torch.as_tensor(src_v[0], dtype=torch.float32, device=dev)
        a_pad_def = torch.as_tensor(src_a[0], dtype=torch.float32, device=dev)

        q_ptr = 0
        n_tasks = len(tasks)
        completed = 0
        n_hold = 0
        n_touch_only = 0
        n_fail = 0
        n_hs_hold = 0
        n_hs_touch = 0
        stored_u_count = 0
        results_edges: list[dict[str, Any]] = []
        r_bids = morph["robot_bids"]
        sqrt_nq = math.sqrt(float(nq))
        slot_max_ticks = [int(max_ticks)] * M
        call_sim_steps = 0
        call_nans = 0
        loop_iter = 0
        last_log_c = 0
        last_ckpt_c = 0
        t0 = time.perf_counter()

        def _assign_slot(s: int) -> bool:
            nonlocal q_ptr
            if q_ptr >= n_tasks:
                active[s] = False
                return False
            src_id, dst_id = tasks[q_ptr]
            q_ptr += 1
            if src_selector_fn is not None:
                src_id, sq_np, sv_np, sa_np = src_selector_fn(dst_id)
            else:
                sq_np, sv_np, sa_np = src_q[src_id], src_v[src_id], src_a[src_id]

            active[s] = True
            slot_src[s] = int(src_id)
            slot_dst[s] = int(dst_id)
            slot_part_local[s] = int(node_part[dst_id])
            slot_tick[s] = 0
            slot_is_first[s] = True
            slot_hold_streak[s] = 0
            slot_best_err[s] = 999.0
            slot_best_tick[s] = 0
            slot_touched[s] = False
            slot_pain_sum[s] = 0.0
            slot_fat[s] = 0.0
            slot_start_xy[s] = sq_np[:2] if scale.has_freejoint else 0.0
            dxy_s = float(np.linalg.norm(node_xyz[dst_id, :2] - slot_start_xy[s])) if scale.has_freejoint else 0.0
            slot_max_ticks[s] = int(np.clip(max_ticks + 45.0 * max(0.0, dxy_s - 0.45), max_ticks, max_ticks + 100))
            slot_u_hist[s] = []
            slot_tabu_ptr[s] = 0
            slot_recent_best[s] = 9.9
            slot_esc_start_d[s] = 9.9
            slot_stall[s] = 0
            slot_esc_rem[s] = 0
            slot_esc_count[s] = 0
            slot_calm_snap[s] = None

            q_m[s].copy_(torch.as_tensor(sq_np, dtype=torch.float32, device=dev))
            v_m[s].copy_(torch.as_tensor(sv_np, dtype=torch.float32, device=dev))
            a_m[s].copy_(torch.as_tensor(sa_np, dtype=torch.float32, device=dev))
            U_mean[s].zero_()
            w_part_m[s] = int(node_geom_id[dst_id])
            w_tgt_m[s].copy_(torch.as_tensor(node_xyz[dst_id], dtype=torch.float32, device=dev))
            if src_psi_geom is not None and align_weight > 0.0:
                w_psi_tgt_m[s].copy_(torch.as_tensor(src_psi_geom[dst_id], dtype=torch.float32, device=dev))
                w_has_psi_m[s] = True
            else:
                w_has_psi_m[s] = False
            tabu_valid[s].zero_()
            if hs_streak is not None:
                hs_streak[s].zero_()
            return True

        # Initial fill
        for s in range(M):
            _assign_slot(s)

        # Initialize prev_pts_m via a single forward pass
        q_init = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
        v_init = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
        a_init = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
        q_init[:M] = q_m
        v_init[:M] = v_m
        a_init[:M] = a_m
        q_init[M:] = q_pad_def
        v_init[M:] = v_pad_def
        a_init[M:] = a_pad_def
        gpu_env.branch_from_snapshots(ids_pad, q_init, v_init, a_init, q_jitter=0.0, v_jitter=0.0)
        p5_init, _ = _compute_part_pos_and_spd_gpu(gpu_env, morph, self.part_geom_ids_gpu)
        prev_pts_m.copy_(p5_init[:M])
        cur_d_init = torch.linalg.norm(
            p5_init[ar_m, torch.as_tensor(slot_part_local, device=dev)] - w_tgt_m, dim=-1
        ).cpu().numpy()
        for s in range(M):
            if active[s]:
                slot_recent_best[s] = float(cur_d_init[s])

        # Preallocated scratch buffers
        q_rep_pad = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
        v_rep_pad = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
        a_rep_pad = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
        full_act = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
        w_h_arr = torch.tensor([((h + 1) / float(H)) ** 2 for h in range(H)], dtype=torch.float32, device=dev)
        beta_fat = math.exp(-dt / max(scale.tau_fat, 1e-4))
        last_step_p5 = torch.zeros((M, 5, 3), dtype=torch.float32, device=dev)

        while any(active):
            if wall_cap_sec is not None and (time.perf_counter() - t0) >= wall_cap_sec:
                if log_fn is not None:
                    log_fn(f"  [ENGINE] Wall-clock cap reached ({wall_cap_sec:.0f}s) after {completed}/{n_tasks} tasks.")
                break

            # Current distances for all M slots (1 GPU readback)
            p_local_gpu = torch.as_tensor(slot_part_local, dtype=torch.long, device=dev)
            cur_pt_m = prev_pts_m[ar_m, p_local_gpu]
            cur_ds = torch.linalg.norm(cur_pt_m - w_tgt_m, dim=-1).detach().cpu().numpy()

            esc_mask_m = torch.zeros(M, dtype=torch.bool, device=dev)
            close_mask_m = torch.zeros(M, dtype=torch.bool, device=dev)
            first_mask_m = torch.zeros(M, dtype=torch.bool, device=dev)

            for s in range(M):
                if not active[s]:
                    continue
                cd = float(cur_ds[s])
                first_mask_m[s] = slot_is_first[s]
                if cd <= 0.12:
                    close_mask_m[s] = True
                if use_tabu and not slot_is_first[s]:
                    if cd <= 0.14:
                        slot_stall[s] = 0
                        slot_esc_rem[s] = 0
                        slot_recent_best[s] = cd
                    elif slot_esc_rem[s] > 0:
                        if cd <= 0.12 or cd < slot_esc_start_d[s] - 0.05:
                            slot_esc_rem[s] = 0
                            slot_stall[s] = 0
                            slot_recent_best[s] = cd
                        else:
                            slot_esc_rem[s] -= 1
                            if slot_esc_rem[s] == 0:
                                slot_recent_best[s] = cd
                    else:
                        if cd < slot_recent_best[s] - 0.015:
                            slot_recent_best[s] = cd
                            slot_stall[s] = 0
                        else:
                            slot_stall[s] += 1
                            if slot_stall[s] >= stall_replans:
                                tp = slot_tabu_ptr[s]
                                tabu_q[s, tp].copy_(q_m[s])
                                tabu_valid[s, tp] = True
                                slot_tabu_ptr[s] = (tp + 1) % MAX_TABU
                                slot_esc_start_d[s] = cd
                                slot_esc_rem[s] = escape_replans
                                slot_stall[s] = 0
                                slot_esc_count[s] += 1
                    esc_mask_m[s] = slot_esc_rem[s] > 0

            # Build planning repeats
            q_rep_pad[:N_act] = q_m.repeat_interleave(S, dim=0)
            v_rep_pad[:N_act] = v_m.repeat_interleave(S, dim=0)
            a_rep_pad[:N_act] = a_m.repeat_interleave(S, dim=0)
            if N_act < N_tot:
                q_rep_pad[N_act:] = q_pad_def
                v_rep_pad[N_act:] = v_pad_def
                a_rep_pad[N_act:] = a_pad_def

            w_part_act = w_part_m.repeat_interleave(S)
            w_tgt_act = w_tgt_m.repeat_interleave(S, dim=0)
            w_psi_tgt_act = w_psi_tgt_m.repeat_interleave(S, dim=0)
            w_has_psi_act = w_has_psi_m.repeat_interleave(S)
            close_w = close_mask_m.repeat_interleave(S)
            use_tabu_w = (esc_mask_m & tabu_valid.any(dim=1)).repeat_interleave(S)
            tabu_q_w = tabu_q.repeat_interleave(S, dim=0)          # (N_act, MAX_TABU, nq)
            tabu_v_w = tabu_valid.repeat_interleave(S, dim=0)      # (N_act, MAX_TABU)

            n_rounds = len(init_sigmas) if loop_iter == 0 else len(step_sigmas)
            for r_idx in range(n_rounds):
                gpu_env.branch_from_snapshots(ids_pad, q_rep_pad, v_rep_pad, a_rep_pad, q_jitter=0.0, v_jitter=0.0)
                if r_idx == 0:
                    s_init_v = init_sigmas[0]
                    s_step_v = step_sigmas[0]
                    sig_m = torch.where(
                        first_mask_m,
                        torch.full((M,), s_init_v if loop_iter == 0 else 0.75, device=dev),
                        torch.where(
                            esc_mask_m,
                            torch.full((M,), 0.85, device=dev),
                            torch.where(close_mask_m, torch.full((M,), 0.20, device=dev), torch.full((M,), s_step_v, device=dev)),
                        ),
                    )
                else:
                    s_init_v = init_sigmas[min(r_idx, len(init_sigmas) - 1)]
                    s_step_v = step_sigmas[min(r_idx, len(step_sigmas) - 1)]
                    sig_m = torch.where(
                        first_mask_m,
                        torch.full((M,), s_init_v if loop_iter == 0 else 0.18, device=dev),
                        torch.where(
                            esc_mask_m,
                            torch.full((M,), 0.16, device=dev),
                            torch.where(close_mask_m, torch.full((M,), 0.05, device=dev), torch.full((M,), s_step_v, device=dev)),
                        ),
                    )

                noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
                base_u = U_mean.unsqueeze(1).expand(M, S, K, A).clone()
                if r_idx == 0 and bool(esc_mask_m.any()) and S >= 2:
                    esc_idx = torch.where(esc_mask_m)[0]
                    base_u[esc_idx, S // 2 :, :, :] = 0.0
                U_cand = torch.clamp(base_u + noise, -1.0, 1.0)
                U_cand[:, 0, :, :] = U_mean  # monotonic incumbent safeguard
                U_flat = U_cand.reshape(N_act, K, A)

                # Exact proven `mjpc_reach_any.py` reward & valid-only elite softmax (STRICTLY zero pain/fatigue/noise!)
                R = torch.zeros(N_act, dtype=torch.float32, device=dev)
                ever_bad = torch.zeros(N_act, dtype=torch.bool, device=dev)
                prev_pt_roll = cur_pt_m.repeat_interleave(S, dim=0)
                prev_u = a_rep_pad[:N_act].clone()

                for h in range(H):
                    u_h = torch.einsum("k,nka->na", B[h], U_flat)
                    full_act.zero_()
                    full_act[:N_act] = u_h
                    _, _, nf = gpu_env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
                    call_sim_steps += N_act
                    self.total_sim_steps += N_act
                    bad_h = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:N_act]
                    n_nf = int(nf[:N_act].sum().item())
                    call_nans += n_nf
                    self.total_nans += n_nf
                    ever_bad = ever_bad | bad_h

                    g_pts = all_geom_centers_world_gpu(
                        gpu_env.xpos[:N_act][:, r_bids], gpu_env.xquat[:N_act][:, r_bids], morph["geom_link_idx"], morph["geom_pos"]
                    )
                    pt_h = torch.nan_to_num(g_pts[ar_act, w_part_act], nan=0.0, posinf=0.0, neginf=0.0)
                    d_h = torch.linalg.norm(pt_h - w_tgt_act, dim=-1)
                    v_h = torch.linalg.norm((pt_h - prev_pt_roll) / dt, dim=-1)
                    du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                    prev_pt_roll = pt_h
                    prev_u = u_h

                    w_h = w_h_arr[h]
                    hold_far = 0.35 * (d_h <= self.pos_tol).float() * torch.exp(-v_h / 0.25)
                    r_far = (
                        w_h * (-d_h + hold_far)
                        - 0.03 * v_h * (d_h <= 0.15).float()
                        - 0.015 * du_sq
                        - 50.0 * bad_h.float()
                    )
                    hold_close = 0.80 * (d_h <= self.pos_tol).float() * torch.exp(-v_h / 0.20)
                    r_close = (
                        -d_h + hold_close
                        - 0.12 * v_h
                        - 0.015 * du_sq
                        - 50.0 * bad_h.float()
                    )
                    r_norm = torch.where(close_w, r_close, r_far)

                    # Optional post-approach canonical posture alignment (Phase 2)
                    if align_weight > 0.0:
                        in_align = w_has_psi_act & (d_h <= 0.15)
                        if bool(in_align.any()):
                            psi_g = compute_node_psi_geom_gpu(gpu_env, morph, scale)[:N_act]
                            d_psi = torch.linalg.norm(psi_g - w_psi_tgt_act, dim=-1)
                            r_norm = r_norm - torch.where(in_align, align_weight * d_psi, torch.zeros_like(d_h))

                    # Body-agnostic Tabu Escape repulsion (ONLY outside 14cm when stalled)
                    if h < H - 1 and bool(use_tabu_w.any()):
                        q_cur = torch.nan_to_num(gpu_env.qpos[:N_act], nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(1)
                        dq = torch.linalg.norm(q_cur - tabu_q_w, dim=-1) / sqrt_nq
                        dq = torch.where(tabu_v_w, dq, torch.full_like(dq, 99.0))
                        min_tabu_d = dq.min(dim=-1).values
                        r_esc = 0.35 * torch.clamp(min_tabu_d, 0.0, 3.0) - 0.015 * du_sq - 50.0 * bad_h.float()
                        step_r = torch.where(use_tabu_w, r_esc, r_norm)
                    else:
                        step_r = r_norm

                    if h == H - 1:
                        step_r = (
                            step_r
                            - 6.0 * d_h
                            - 0.35 * v_h * (d_h <= 0.12).float()
                            + 1.5 * (d_h <= self.pos_tol).float() * torch.exp(-v_h / 0.25)
                        )

                    R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

                valid = (~ever_bad) & torch.isfinite(R)
                R_ms = R.view(M, S)
                v_ms = valid.view(M, S)
                has_any = v_ms.any(dim=1)
                if bool(has_any.any()):
                    R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                    R_max = R_neg.max(dim=1, keepdim=True).values
                    cnt = v_ms.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                    R_mean = torch.where(v_ms, R_ms, torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                    R_var = torch.where(v_ms, (R_ms - R_mean).pow(2), torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                    temp = torch.clamp(torch.sqrt(R_var) * 0.08, min=1e-4)
                    logits = torch.where(v_ms, (R_neg - R_max) / temp, torch.full_like(R_ms, -1e9))
                    w = F.softmax(logits, dim=1)
                    U_new = torch.clamp((w[:, :, None, None] * U_cand).sum(dim=1), -1.0, 1.0)
                    U_mean = torch.where(has_any.view(M, 1, 1), U_new, U_mean)

            loop_iter += 1
            for s in range(M):
                slot_is_first[s] = False

            # Advance the M authoritative worlds on GPU by `replan_every` ticks
            act_chunk = torch.einsum("hk,mka->mha", B[:replan_every], U_mean)  # (M, replan_every, A)
            q_s = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
            v_s = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
            a_s = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
            q_s[:M] = q_m
            v_s[:M] = v_m
            a_s[:M] = a_m
            q_s[M:] = q_pad_def
            v_s[M:] = v_pad_def
            a_s[M:] = a_pad_def
            gpu_env.branch_from_snapshots(ids_pad, q_s, v_s, a_s, q_jitter=0.0, v_jitter=0.0)

            done_slots: list[tuple[int, str]] = []
            refill_needed = torch.zeros(M, dtype=torch.bool, device=dev)

            for si in range(replan_every):
                full_act.zero_()
                full_act[:M] = act_chunk[:, si, :]
                _, pain_t, nf_t = gpu_env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
                bad_m = sanity_bad_mask_gpu(gpu_env, morph, scale, nf_t)[:M]
                p5_now, spd5_now = _compute_part_pos_and_spd_gpu(gpu_env, morph, self.part_geom_ids_gpu, prev_pts_m, dt)
                p5_now = p5_now[:M]
                spd5_now = spd5_now[:M]
                last_step_p5.copy_(p5_now)

                # Primary target metrics across all M slots
                tgt_p_now = p5_now[ar_m, p_local_gpu]
                tgt_s_now = spd5_now[ar_m, p_local_gpu]
                d_now_np = torch.linalg.norm(tgt_p_now - w_tgt_m, dim=-1).detach().cpu().numpy()
                s_now_np = tgt_s_now.detach().cpu().numpy()
                bad_np = bad_m.detach().cpu().numpy()
                pain_np = pain_t[:M].detach().cpu().numpy()
                act_np = act_chunk[:, si, :].detach().cpu().numpy()
                eff_np = (gpu_env.smoothed_action[:M] ** 2).mean(dim=-1).detach().cpu().numpy()

                # Cross-task hindsight on GPU: (M, 5, 3) vs (num_pts, 3) -> (M, 5, num_pts)
                hs_grad_list: list[tuple[int, int, int, int]] = []  # (slot, b', k', hold_streak)
                hs_touch_list: list[tuple[int, int, int, float]] = []
                if hindsight_enabled and hs_streak is not None:
                    d_all = torch.cdist(p5_now.reshape(M * 5, 3), self.pts_xyz_gpu).reshape(M, 5, self.num_pts)
                    hit_t = (d_all <= self.pos_tol) & (~bad_m.view(M, 1, 1))
                    hit_calm = hit_t & (spd5_now.unsqueeze(-1) <= self.v_calm)
                    hs_streak[:] = torch.where(hit_calm, hs_streak + 1, torch.zeros_like(hs_streak))
                    if on_touch_cb is not None and bool(hit_t.any()):
                        tz_idx = torch.nonzero(hit_t, as_tuple=False)
                        if tz_idx.shape[0] <= 256:
                            d_vals = d_all[tz_idx[:, 0], tz_idx[:, 1], tz_idx[:, 2]].cpu().numpy()
                            tz_np = tz_idx.cpu().numpy()
                            for ri in range(len(tz_np)):
                                hs_touch_list.append((int(tz_np[ri, 0]), int(tz_np[ri, 1]), int(tz_np[ri, 2]), float(d_vals[ri])))
                    grad_m = hs_streak == hindsight_hold_req
                    if bool(grad_m.any()):
                        gi_np = torch.nonzero(grad_m, as_tuple=False).cpu().numpy()
                        for ri in range(len(gi_np)):
                            hs_grad_list.append((int(gi_np[ri, 0]), int(gi_np[ri, 1]), int(gi_np[ri, 2]), int(hindsight_hold_req)))

                # Save GPU authoritative snapshots for this tick if any slot needs it
                need_snap_any = bool(hs_grad_list) or any(
                    active[s] and (not bad_np[s]) and (d_now_np[s] <= self.pos_tol) and (s_now_np[s] <= self.v_calm)
                    for s in range(M)
                )
                if need_snap_any:
                    q_cur_np = gpu_env.qpos[:M].detach().cpu().numpy()
                    v_cur_np = gpu_env.qvel[:M].detach().cpu().numpy()
                    a_cur_np = gpu_env.smoothed_action[:M].detach().cpu().numpy()
                    psi_cur_np = compute_invariant_psi_gpu(gpu_env, morph, scale)[:M].detach().cpu().numpy()
                else:
                    q_cur_np = v_cur_np = a_cur_np = psi_cur_np = None

                # Fire hindsight callbacks (skip if it's the slot's own primary target)
                for hs_s, hs_b, hs_k, hs_d in hs_touch_list:
                    if active[hs_s]:
                        nid = 1 + hs_b * self.num_pts + hs_k
                        if nid != slot_dst[hs_s] and on_touch_cb is not None:
                            on_touch_cb(nid, hs_d, float(slot_pain_sum[hs_s]), slot_src[hs_s])
                            n_hs_touch += 1

                for hs_s, hs_b, hs_k, _ in hs_grad_list:
                    if active[hs_s] and q_cur_np is not None:
                        nid = 1 + hs_b * self.num_pts + hs_k
                        if nid != slot_dst[hs_s] and on_node_solved_cb is not None:
                            u_hs = np.stack(slot_u_hist[hs_s], axis=0).astype(np.float16) if (store_u_seq and slot_u_hist[hs_s] and stored_u_count < max_u_seq_store) else None
                            on_node_solved_cb(
                                slot_src[hs_s], nid,
                                q_cur_np[hs_s].copy(), v_cur_np[hs_s].copy(), a_cur_np[hs_s].copy(), psi_cur_np[hs_s].copy(),
                                float(self.pos_tol * 0.5), float(slot_pain_sum[hs_s] / max(slot_tick[hs_s], 1)),
                                float(slot_fat[hs_s]), u_hs, slot_tick[hs_s] + 1, True,
                            )
                            n_hs_hold += 1

                # Update each active slot
                for s in range(M):
                    if not active[s]:
                        continue
                    slot_tick[s] += 1
                    slot_pain_sum[s] += float(pain_np[s])
                    slot_fat[s] = beta_fat * slot_fat[s] + (1.0 - beta_fat) * float(eff_np[s])
                    if store_u_seq and stored_u_count < max_u_seq_store:
                        slot_u_hist[s].append(act_np[s].copy())

                    if bad_np[s]:
                        done_slots.append((s, "glitch"))
                        continue

                    dn = float(d_now_np[s])
                    sn = float(s_now_np[s])
                    if dn < slot_best_err[s]:
                        slot_best_err[s] = dn
                        slot_best_tick[s] = slot_tick[s]
                    if dn <= self.pos_tol:
                        slot_touched[s] = True
                        if on_touch_cb is not None:
                            on_touch_cb(slot_dst[s], dn, float(slot_pain_sum[s] / max(slot_tick[s], 1)), slot_src[s])
                        if sn <= self.v_calm:
                            slot_hold_streak[s] += 1
                            if q_cur_np is not None:
                                if slot_calm_snap[s] is None or sn < slot_calm_snap[s][4]:
                                    slot_calm_snap[s] = (
                                        q_cur_np[s].copy(), v_cur_np[s].copy(), a_cur_np[s].copy(), psi_cur_np[s].copy(), sn
                                    )
                        else:
                            slot_hold_streak[s] = 0
                    else:
                        slot_hold_streak[s] = 0

                    if slot_hold_streak[s] >= hold_needed:
                        done_slots.append((s, "hold"))
                    elif float(node_xyz[slot_dst[s], 2]) > 1.52 and slot_tick[s] >= 65 and slot_best_err[s] > 0.28:
                        done_slots.append((s, "sky_abort"))
                    elif slot_tick[s] >= slot_max_ticks[s]:
                        done_slots.append((s, "timeout"))

                prev_pts_m.copy_(p5_now)

                # Copy back updated authoritative state ONLY for slots NOT yet finished
                if si == replan_every - 1 or done_slots:
                    q_m.copy_(gpu_env.qpos[:M])
                    v_m.copy_(gpu_env.qvel[:M])
                    a_m.copy_(gpu_env.smoothed_action[:M])
                if done_slots:
                    # Finish & refill slots immediately; shift U_mean for continuing slots
                    break

            # Shift U_mean for continuing slots
            U_mean = shift_spline_knots_batch(U_mean, si + 1, H, K, B)

            # Process completed slots
            finished_set = set()
            for s, reason in done_slots:
                if s in finished_set:
                    continue
                finished_set.add(s)
                completed += 1
                t_used = float(slot_tick[s]) * dt
                mean_p = float(slot_pain_sum[s] / max(slot_tick[s], 1))
                end_xy = q_m[s, :2].detach().cpu().numpy() if scale.has_freejoint else np.zeros(2)
                disp = float(np.linalg.norm(end_xy - slot_start_xy[s]))
                u_arr = None
                if reason == "hold":
                    n_hold += 1
                    if store_u_seq and slot_u_hist[s] and stored_u_count < max_u_seq_store:
                        u_arr = np.stack(slot_u_hist[s], axis=0).astype(np.float16)
                        stored_u_count += 1
                    snap = slot_calm_snap[s]
                    if snap is not None and on_node_solved_cb is not None:
                        on_node_solved_cb(
                            slot_src[s], slot_dst[s],
                            snap[0], snap[1], snap[2], snap[3],
                            float(slot_best_err[s]), mean_p, float(slot_fat[s] * t_used + 0.02),
                            u_arr, slot_tick[s], False,
                        )
                    results_edges.append({
                        "src": slot_src[s], "dst": slot_dst[s],
                        "time_s": round(max(dt, t_used), 3),
                        "energy_fatigue": round(float(slot_fat[s] * t_used + 0.02), 4),
                        "risk_pain": round(mean_p, 4),
                        "disp_m": round(disp, 4),
                        "best_err_m": round(float(slot_best_err[s]), 4),
                        "u_seq": u_arr,
                    })
                elif slot_touched[s]:
                    n_touch_only += 1
                else:
                    n_fail += 1
                if _assign_slot(s):
                    refill_needed[s] = True

            # Recompute prev_pts_m for freshly refilled slots
            if bool(refill_needed.any()):
                rf_q = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
                rf_v = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
                rf_a = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
                rf_q[:M] = q_m
                rf_v[:M] = v_m
                rf_a[:M] = a_m
                rf_q[M:] = q_pad_def
                rf_v[M:] = v_pad_def
                rf_a[M:] = a_pad_def
                gpu_env.branch_from_snapshots(ids_pad, rf_q, rf_v, rf_a, q_jitter=0.0, v_jitter=0.0)
                p5_rf, _ = _compute_part_pos_and_spd_gpu(gpu_env, morph, self.part_geom_ids_gpu)
                prev_pts_m = torch.where(refill_needed.view(M, 1, 1), p5_rf[:M], prev_pts_m)

            if log_fn is not None and (completed - last_log_c) >= log_every:
                last_log_c = completed
                el = time.perf_counter() - t0
                sps = call_sim_steps / max(el, 1e-6)
                log_fn(
                    f"  [ENGINE] done={completed:5d}/{n_tasks} | hold={n_hold} touch={n_touch_only} fail={n_fail} "
                    f"| hs_hold={n_hs_hold} hs_touch={n_hs_touch} | {sps/1e3:.1f}k steps/s | {el:.0f}s"
                )
            if on_checkpoint_cb is not None and (completed - last_ckpt_c) >= checkpoint_every:
                last_ckpt_c = completed
                on_checkpoint_cb(completed)

        wall_s = time.perf_counter() - t0
        return {
            "completed": completed,
            "n_hold": n_hold,
            "n_touch_only": n_touch_only,
            "n_fail": n_fail,
            "n_hs_hold": n_hs_hold,
            "n_hs_touch": n_hs_touch,
            "edges": results_edges,
            "wall_sec": round(wall_s, 1),
            "sim_steps": int(call_sim_steps),
            "nan_count": int(call_nans),
        }


# ======================================================================
# Exact GPU All-Pairs Shortest Paths (5,001 x 5,001 = 25M Pairs)
# ======================================================================

@torch.no_grad()
def gpu_apsp_all_pairs(
    n_nodes: int,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
    batch_sources: int = 128,
    max_hops: int = 32,
) -> np.ndarray:
    """Exact sparse Bellman-Ford APSP on GPU -> `(n_nodes, n_nodes)` float32 distance matrix."""
    INF = float("inf")
    out = np.full((n_nodes, n_nodes), INF, dtype=np.float32)
    if len(src_idx) == 0:
        np.fill_diagonal(out, 0.0)
        return out

    src_t = torch.as_tensor(src_idx, dtype=torch.long, device=device)
    dst_t = torch.as_tensor(dst_idx, dtype=torch.long, device=device)
    w_t = torch.as_tensor(weights, dtype=torch.float32, device=device)

    for b0 in range(0, n_nodes, batch_sources):
        b1 = min(n_nodes, b0 + batch_sources)
        B = b1 - b0
        dist = torch.full((B, n_nodes), float("inf"), dtype=torch.float32, device=device)
        rows = torch.arange(B, dtype=torch.long, device=device)
        cols = torch.arange(b0, b1, dtype=torch.long, device=device)
        dist[rows, cols] = 0.0

        dst_exp = dst_t.unsqueeze(0).expand(B, -1)
        for _ in range(max_hops):
            cand = dist[:, src_t] + w_t.unsqueeze(0)  # (B, E)
            new_dist = dist.clone()
            new_dist.scatter_reduce_(1, dst_exp, cand, reduce="amin", include_self=True)
            if torch.equal(new_dist, dist):
                break
            dist = new_dist
        out[b0:b1] = dist.cpu().numpy()
    return out


def verify_apsp_against_networkx(
    n_nodes: int,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    weights: np.ndarray,
    gpu_dist: np.ndarray,
    n_checks: int = 10,
    seed: int = 0,
) -> float:
    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))
    for u, v, w in zip(src_idx.tolist(), dst_idx.tolist(), weights.tolist()):
        if G.has_edge(u, v):
            if w < G[u][v]["weight"]:
                G[u][v]["weight"] = float(w)
        else:
            G.add_edge(u, v, weight=float(w))
    rng = np.random.default_rng(seed)
    sources = rng.choice(n_nodes, size=min(n_checks, n_nodes), replace=False).tolist()
    max_err = 0.0
    for s in sources:
        d_nx = nx.single_source_dijkstra_path_length(G, s, weight="weight")
        for t in range(n_nodes):
            g_val = float(gpu_dist[s, t])
            n_val = float(d_nx.get(t, float("inf")))
            if math.isfinite(g_val) or math.isfinite(n_val):
                if math.isfinite(g_val) != math.isfinite(n_val):
                    raise AssertionError(f"APSP reachability mismatch ({s}->{t}): gpu={g_val}, nx={n_val}")
                max_err = max(max_err, abs(g_val - n_val))
    return max_err


def reconstruct_path_from_dist(
    src: int,
    dst: int,
    dist_mat: np.ndarray,
    adj_w: dict[int, list[tuple[int, float]]],
    max_len: int = 32,
) -> list[int]:
    if not math.isfinite(float(dist_mat[src, dst])):
        return []
    path = [src]
    cur = src
    for _ in range(max_len):
        if cur == dst:
            return path
        best_v = -1
        best_val = float("inf")
        target_d = float(dist_mat[cur, dst])
        for v, w in adj_w.get(cur, []):
            dv = float(dist_mat[v, dst])
            if math.isfinite(dv) and (w + dv) < best_val:
                best_val = w + dv
                best_v = v
        if best_v == -1 or best_v in path:
            break
        if best_val > target_d + 1e-3:
            break
        path.append(best_v)
        cur = best_v
    return path if path[-1] == dst else []


# ======================================================================
# 5K-Scale Empowerment, Cycles, 0-TP Verification & CPU Showcase
# ======================================================================

def compute_5k_empowerment(
    n_nodes: int,
    node_survive: dict[float, np.ndarray],
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_succ_by_sigma: dict[float, np.ndarray],
    sigmas: tuple[float, ...],
) -> dict[float, np.ndarray]:
    """Fast exact Blahut-Arimoto 1-step Empowerment (bits) across all `n_nodes` & `sigmas`."""
    out: dict[float, np.ndarray] = {}
    for sig in sigmas:
        s_vec = node_survive[sig]
        p_vec = edge_succ_by_sigma[sig]
        by_src: dict[int, list[tuple[int, float]]] = {}
        for u, v, p in zip(edge_src.tolist(), edge_dst.tolist(), p_vec.tolist()):
            if u != v and p > 0.01:
                by_src.setdefault(u, []).append((v, float(np.clip(p, 0.0, 1.0))))
        emp = np.zeros(n_nodes, dtype=np.float32)
        for u, outs in by_src.items():
            # Deduplicate to max p per destination
            best_d: dict[int, float] = {}
            for v, p in outs:
                if p > best_d.get(v, -1.0):
                    best_d[v] = p
            # Actions: self + outgoing edges; outcomes: {u} + unique dsts + FAIL_SINK
            dsts = list(best_d.keys())
            m_y = len(dsts) + 2  # col 0 = self, 1..k = dsts, last = FAIL
            P = np.zeros((len(dsts) + 1, m_y), dtype=np.float64)
            ps = float(np.clip(s_vec[u], 0.0, 1.0))
            P[0, 0] = ps
            P[0, -1] = 1.0 - ps
            for i, v in enumerate(dsts):
                pv = best_d[v]
                P[i + 1, i + 1] = pv
                P[i + 1, -1] = 1.0 - pv
            emp[u] = float(blahut_arimoto_capacity(P, n_iter=60, tol=1e-7))
        out[sig] = emp
    return out


def compute_multistep_reach_empowerment(
    dist_time: np.ndarray,
    budgets: tuple[float, ...] = (2.0, 4.0, 8.0),
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for T in budgets:
        cnt = np.sum(dist_time <= float(T), axis=1).astype(np.float32)
        out[f"{T:.0f}s"] = np.log2(np.maximum(cnt, 1.0)).astype(np.float32)
    return out


def extract_5k_cycles_and_tricks(
    n_nodes: int,
    edges: list[dict[str, Any]],
    node_xyz: np.ndarray,
    node_part: np.ndarray,
    part_names: list[str],
    max_keep: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    """Fast cycle mining on sparse 5K graph: locomotion, cross-part trick, & high-altitude cycles."""
    by_src: dict[int, list[dict[str, Any]]] = {}
    for e in edges:
        u, v = int(e["src"]), int(e["dst"])
        if u != v and u > 0 and v > 0:
            by_src.setdefault(u, []).append(e)

    # Sort outgoing edges by shortest time for speed
    for u in by_src:
        by_src[u].sort(key=lambda x: x["time_s"])
        by_src[u] = by_src[u][:10]

    seen: set[tuple[int, ...]] = set()
    cands: list[dict[str, Any]] = []
    # Sample up to 600 well-connected hubs as cycle seeds
    seeds = sorted(by_src.keys(), key=lambda u: -len(by_src[u]))[:600]
    for st in seeds:
        stack: list[tuple[list[int], list[dict[str, Any]]]] = [([st], [])]
        expansions = 0
        while stack and expansions < 160:
            expansions += 1
            nodes_p, edges_p = stack.pop()
            if len(edges_p) >= 4:
                continue
            cur = nodes_p[-1]
            for e in by_src.get(cur, [])[:6]:
                nxt = int(e["dst"])
                if nxt == st and len(edges_p) >= 1:
                    cyc = tuple(nodes_p)
                    mi = int(np.argmin(cyc))
                    canon = cyc[mi:] + cyc[:mi]
                    if canon in seen:
                        continue
                    seen.add(canon)
                    ce = edges_p + [e]
                    zs = [float(node_xyz[u, 2]) for u in cyc]
                    xys = np.stack([node_xyz[u, :2] for u in cyc], axis=0)
                    span_xy = float(np.max(np.linalg.norm(xys[:, None, :] - xys[None, :, :], axis=-1)))
                    parts_set = sorted(set(int(node_part[u]) for u in cyc if node_part[u] >= 0))
                    cands.append({
                        "nodes": list(cyc),
                        "length": len(cyc),
                        "parts": [part_names[p] for p in parts_set],
                        "n_parts": len(parts_set),
                        "span_xy_m": round(span_xy, 3),
                        "z_span_m": round(max(zs) - min(zs), 3),
                        "z_max_m": round(max(zs), 3),
                        "time_s": round(float(sum(x["time_s"] for x in ce)), 3),
                        "mean_pain": round(float(np.mean([x["risk_pain"] for x in ce])), 4),
                    })
                elif nxt not in nodes_p and len(edges_p) + 1 < 4:
                    stack.append((nodes_p + [nxt], edges_p + [e]))

    gait = sorted(cands, key=lambda c: (-c["span_xy_m"] / max(c["time_s"], 0.2), c["mean_pain"]))[:max_keep]
    cross_part = sorted([c for c in cands if c["n_parts"] >= 3], key=lambda c: (-c["z_max_m"], c["time_s"]))[:max_keep]
    vertical = sorted(cands, key=lambda c: (-c["z_span_m"], c["mean_pain"]))[:max_keep]
    return {"total_found": len(cands), "gait": gait, "cross_part_tricks": cross_part, "vertical": vertical}


@torch.no_grad()
def verify_multihop_zero_teleport_gpu(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: BodyPhysicalScale,
    nodes_info: dict[str, Any],
    paths: list[list[int]],
    start_q: np.ndarray,
    start_v: np.ndarray,
    start_a: np.ndarray,
    S_per_path: int = 64,
    ticks_per_hop: int = 75,
    pos_tol: float = 0.050,
) -> dict[str, Any]:
    """Execute continuous 0-teleport multi-hop chains in parallel on GPU via closed-loop Dial-MPC."""
    if not paths:
        return {"n_tested": 0, "n_reached_all": 0, "rate": 0.0, "hop_rate": 0.0}
    dev = gpu_env.device
    P = len(paths)
    max_p = max(1, gpu_env.num_envs // S_per_path)
    H = min(22, scale.H_mpc)
    K = scale.K_knots
    B = make_spline_basis(H, K, dev)
    w_h_arr = torch.tensor([((h + 1) / float(H)) ** 2 for h in range(H)], dtype=torch.float32, device=dev)
    N_tot = gpu_env.num_envs
    ids_pad = torch.arange(N_tot, dtype=torch.long, device=dev)
    node_geom_id = nodes_info["node_geom_id"]
    node_xyz = nodes_info["node_xyz"]
    node_part = nodes_info["node_part"]
    part_g_gpu = torch.as_tensor(nodes_info["part_geom_ids"], dtype=torch.long, device=dev)

    n_ok_all = 0
    hops_ok = 0
    hops_tot = 0

    for p0 in range(0, P, max_p):
        ps = paths[p0 : p0 + max_p]
        M = len(ps)
        N_act = M * S_per_path
        ar_m = torch.arange(M, dtype=torch.long, device=dev)
        ar_act = torch.arange(N_act, dtype=torch.long, device=dev)

        # Start from paths[i][0]'s exact snapshot (ZERO teleports after t=0!)
        q_m = torch.as_tensor(np.stack([start_q[p[0]] for p in ps]), dtype=torch.float32, device=dev)
        v_m = torch.as_tensor(np.stack([start_v[p[0]] for p in ps]), dtype=torch.float32, device=dev)
        a_m = torch.as_tensor(np.stack([start_a[p[0]] for p in ps]), dtype=torch.float32, device=dev)
        q_def, v_def, a_def = q_m[0].clone(), v_m[0].clone(), a_m[0].clone()
        full_act = torch.zeros((N_tot, scale.act_dim), dtype=torch.float32, device=dev)

        max_hops = max(len(p) - 1 for p in ps)
        hop_reached = np.zeros((M, max_hops), dtype=bool)
        alive_path = np.ones(M, dtype=bool)
        for mi, p in enumerate(ps):
            hops_tot += len(p) - 1

        for hi in range(max_hops):
            active_m = [mi for mi, p in enumerate(ps) if hi < len(p) - 1 and alive_path[mi]]
            if not active_m:
                break
            dst_ids = [ps[mi][hi + 1] if hi < len(ps[mi]) - 1 else ps[mi][-1] for mi in range(M)]
            w_part_m = torch.tensor([int(node_geom_id[d]) for d in dst_ids], dtype=torch.long, device=dev)
            w_part_act = w_part_m.repeat_interleave(S_per_path)
            w_tgt_m = torch.as_tensor(np.stack([node_xyz[d] for d in dst_ids]), dtype=torch.float32, device=dev)
            w_tgt_act = w_tgt_m.repeat_interleave(S_per_path, dim=0)
            p_loc = torch.tensor([max(0, int(node_part[d])) for d in dst_ids], dtype=torch.long, device=dev)

            U_mean = torch.zeros((M, K, scale.act_dim), dtype=torch.float32, device=dev)
            done_h = np.zeros(M, dtype=bool)
            for mi in range(M):
                if hi >= len(ps[mi]) - 1:
                    done_h[mi] = True

            for tt in range(0, ticks_per_hop, 2):
                if all(done_h[mi] or not alive_path[mi] for mi in range(M)):
                    break
                qr = torch.zeros((N_tot, scale.nq), device=dev)
                vr = torch.zeros((N_tot, scale.nv), device=dev)
                ar = torch.zeros((N_tot, scale.act_dim), device=dev)
                qr[:N_act] = q_m.repeat_interleave(S_per_path, dim=0)
                vr[:N_act] = v_m.repeat_interleave(S_per_path, dim=0)
                ar[:N_act] = a_m.repeat_interleave(S_per_path, dim=0)
                qr[N_act:], vr[N_act:], ar[N_act:] = q_def, v_def, a_def

                r_bids_v = morph["robot_bids"]
                for r_i, sig in enumerate((0.75, 0.25) if tt == 0 else (0.45, 0.14)):
                    gpu_env.branch_from_snapshots(ids_pad, qr, vr, ar, q_jitter=0.0, v_jitter=0.0)
                    U_cand = torch.clamp(U_mean.unsqueeze(1) + sig * torch.randn((M, S_per_path, K, scale.act_dim), device=dev), -1.0, 1.0)
                    U_cand[:, 0] = U_mean
                    U_flat = U_cand.reshape(N_act, K, scale.act_dim)
                    R = torch.zeros(N_act, device=dev)
                    ever_b = torch.zeros(N_act, dtype=torch.bool, device=dev)
                    for hh in range(H):
                        full_act.zero_()
                        full_act[:N_act] = torch.einsum("k,nka->na", B[hh], U_flat)
                        _, _, nf = gpu_env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
                        bad_h = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:N_act]
                        ever_b = ever_b | bad_h
                        gp = all_geom_centers_world_gpu(
                            gpu_env.xpos[:N_act][:, r_bids_v], gpu_env.xquat[:N_act][:, r_bids_v],
                            morph["geom_link_idx"], morph["geom_pos"],
                        )
                        d_h = torch.linalg.norm(gp[ar_act, w_part_act] - w_tgt_act, dim=-1)
                        sr = w_h_arr[hh] * (-d_h) - 50.0 * bad_h.float()
                        if hh == H - 1:
                            sr = sr - 6.0 * d_h
                        R = R + torch.where(ever_b, torch.zeros_like(sr), sr)
                    valid = (~ever_b) & torch.isfinite(R)
                    R_ms = R.view(M, S_per_path)
                    v_ms = valid.view(M, S_per_path)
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

                qr2 = torch.zeros((N_tot, scale.nq), device=dev)
                vr2 = torch.zeros((N_tot, scale.nv), device=dev)
                ar2 = torch.zeros((N_tot, scale.act_dim), device=dev)
                qr2[:M], vr2[:M], ar2[:M] = q_m, v_m, a_m
                qr2[M:], vr2[M:], ar2[M:] = q_def, v_def, a_def
                gpu_env.branch_from_snapshots(ids_pad, qr2, vr2, ar2, q_jitter=0.0, v_jitter=0.0)
                for hh in range(2):
                    full_act.zero_()
                    full_act[:M] = torch.einsum("k,mka->ma", B[hh], U_mean)
                    _, _, nf = gpu_env.step(full_act, motor_noise_override=0.0, apply_sensor_noise=False)
                    p5, _ = _compute_part_pos_and_spd_gpu(gpu_env, morph, part_g_gpu)
                    d_now = torch.linalg.norm(p5[ar_m, p_loc] - w_tgt_m, dim=-1).cpu().numpy()
                    bad_now = sanity_bad_mask_gpu(gpu_env, morph, scale, nf)[:M].cpu().numpy()
                    for mi in range(M):
                        if not done_h[mi] and alive_path[mi]:
                            if bad_now[mi]:
                                alive_path[mi] = False
                            elif float(d_now[mi]) <= pos_tol * 1.15:
                                done_h[mi] = True
                                hop_reached[mi, hi] = True
                q_m.copy_(gpu_env.qpos[:M])
                v_m.copy_(gpu_env.qvel[:M])
                a_m.copy_(gpu_env.smoothed_action[:M])
                U_mean = shift_spline_knots_batch(U_mean, 2, H, K, B)

            for mi in range(M):
                if hi < len(ps[mi]) - 1 and not hop_reached[mi, hi]:
                    alive_path[mi] = False

        for mi, p in enumerate(ps):
            nh_p = len(p) - 1
            hops_ok += int(hop_reached[mi, :nh_p].sum())
            if bool(hop_reached[mi, :nh_p].all()):
                n_ok_all += 1

    return {
        "n_tested": P,
        "n_reached_all": n_ok_all,
        "rate": round(n_ok_all / max(P, 1), 4),
        "hops_reached": hops_ok,
        "hops_total": hops_tot,
        "hop_rate": round(hops_ok / max(hops_tot, 1), 4),
    }


def rollout_cpu_showcase_clip(
    robot: str,
    frame_skip: int,
    action_smoothing: float,
    morph: dict[str, Any],
    start_q: np.ndarray,
    start_v: np.ndarray,
    start_a: np.ndarray,
    u_seq: np.ndarray,
    target_geom_id: int,
    target_xyz: np.ndarray,
    noise_switch_tick: int | None = None,
    noise_sigma: float = 0.0,
    gpu_env: UniversalMjWarpEnv | None = None,
    scale: BodyPhysicalScale | None = None,
) -> dict[str, Any]:
    """Replay action sequence strictly on CPU `BlindRobotEnv` (zero teleports!) for `watch.py` & filmstrips."""
    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=frame_skip, action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False)
    env.reset(seed=0)
    env.data.qpos[:] = start_q.astype(np.float64)
    env.data.qvel[:] = start_v.astype(np.float64)
    env.data.qacc[:] = 0.0
    env.data.qacc_warmstart[:] = 0.0
    env._smoothed_action[:] = np.clip(start_a.astype(np.float32), -1.0, 1.0)
    mujoco.mj_forward(env.model, env.data)

    r_bids = morph["robot_bids_list"]
    g_link = morph["geom_link_idx_np"]
    g_pos = morph["geom_pos_np"]
    rng = np.random.default_rng(7)

    q_tr = [env.data.qpos.astype(np.float32).copy()]
    pt0 = all_geom_centers_world_cpu(env.data, r_bids, g_link, g_pos)[int(target_geom_id)]
    pt_tr = [pt0.astype(np.float32)]
    tgt_tr = [target_xyz.astype(np.float32)]
    min_err = float(np.linalg.norm(pt0 - target_xyz))
    for ti in range(len(u_seq)):
        act = u_seq[ti].astype(np.float32).copy()
        if noise_switch_tick is not None and ti >= noise_switch_tick and noise_sigma > 0.0 and gpu_env is not None and scale is not None:
            act = np.clip(act + 0.45 * noise_sigma * rng.standard_normal(len(act)), -1.0, 1.0)
            apply_gusts_cpu(env.data, gpu_env, scale, noise_sigma, rng)
        env.step(act)
        q_tr.append(env.data.qpos.astype(np.float32).copy())
        pt_now = all_geom_centers_world_cpu(env.data, r_bids, g_link, g_pos)[int(target_geom_id)]
        pt_tr.append(pt_now.astype(np.float32))
        tgt_tr.append(target_xyz.astype(np.float32))
        d = float(np.linalg.norm(pt_now - target_xyz))
        if d < min_err:
            min_err = d
    env.close()
    return {
        "qpos": np.stack(q_tr, axis=0),
        "pt": np.stack(pt_tr, axis=0),
        "target": np.stack(tgt_tr, axis=0),
        "min_err_cm": round(min_err * 100.0, 2),
        "final_err_cm": round(float(np.linalg.norm(pt_tr[-1] - target_xyz)) * 100.0, 2),
    }
