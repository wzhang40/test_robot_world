"""Equal-Budget Benchmark of Unmodified Audited GPU-Batch Black-Box Solvers (`bench_unmodified_gpu_solvers.py`).

Compares 5 standard, peer-reviewed, unmodified general-purpose optimizers on the 10 `(1L)^3`
right-hand targets from `Node 0` (`seed = 42`, `humanoid_neck`):
  1. `pycma_full`     : Nikolaus Hansen's `cma.CMAEvolutionStrategy` (full covariance + IPOP/multistart on `es.stop()`)
  2. `pycma_sep`      : `cma.CMAEvolutionStrategy` with `CMA_diagonal=True` (Ros & Hansen 2008 separable CMA-ES)
  3. `scipy_de`       : `scipy.optimize.differential_evolution(..., vectorized=True, updating='deferred', polish=False)`
  4. `nevergrad_pso`  : Meta `nevergrad.optimizers.PSO` (Particle Swarm Optimization)
  5. `nevergrad_ngopt`: Meta `nevergrad.optimizers.NGOpt` (general-purpose black-box meta-optimizer)

Strict Generality Guarantees:
  - ZERO knowledge of body parts, gravity `g(x, t)`, coordinate axes (`x`, `y`, `z`), floor, "upright", or posture.
  - ZERO external virtual forces (`xfrc_applied === 0` asserted on both GPU and CPU).
  - Solvers interact strictly via `x in [-1, 1]^D -> scalar task loss J(x)`.
  - Every candidate solution is independently verified on exact `fp64` CPU MuJoCo (`BlindRobotEnv`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import cma
import mujoco
import nevergrad as ng
import numpy as np
from scipy.optimize import differential_evolution
import torch
import torch.nn.functional as F
import warp as wp

from atlas_5k_core import (
    all_geom_centers_world_cpu,
    all_geom_centers_world_gpu,
    make_spline_basis,
    measure_body_scale,
    resolve_5_body_parts,
)
from blind_env import BlindRobotEnv
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpu_verify_pure_task(
    env: BlindRobotEnv,
    morph: dict[str, Any],
    rhand_gid_local: int,
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    u_seq: np.ndarray,
    target_xyz: np.ndarray,
    pos_tol: float,
    v_calm: float,
    dt: float,
    hold_req: int,
) -> dict[str, Any]:
    """Replay `u_seq` on exact `fp64` CPU MuJoCo (`xfrc_applied === 0`) and report solved status + min distance."""
    env.reset(seed=0)
    env.data.xfrc_applied[:] = 0.0
    env.data.qpos[:] = q_start.astype(np.float64)
    env.data.qvel[:] = v_start.astype(np.float64)
    env._smoothed_action[:] = a_start.astype(np.float64)
    mujoco.mj_forward(env.model, env.data)

    r_bids = morph["robot_bids_list"]
    g_lidx = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos = morph["geom_pos"].detach().cpu().numpy()

    p_prev = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
    q_hist = [env.data.qpos.astype(np.float32).copy()]
    pt_hist = [p_prev.astype(np.float32).copy()]

    streak = 0
    min_err = float(np.linalg.norm(p_prev - target_xyz))
    best_hold_streak = 0

    for t_idx in range(len(u_seq)):
        assert float(np.max(np.abs(env.data.xfrc_applied))) == 0.0
        env.step(u_seq[t_idx].astype(np.float64))
        q_now = env.data.qpos
        v_now = env.data.qvel
        if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))):
            return {"solved": False, "min_err_m": min_err, "max_streak": best_hold_streak}
        if np.max(np.abs(q_now)) > 15.0 or np.max(np.abs(v_now)) > 55.0:
            return {"solved": False, "min_err_m": min_err, "max_streak": best_hold_streak}

        p_now = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
        d_now = float(np.linalg.norm(p_now - target_xyz))
        spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
        p_prev = p_now

        q_hist.append(q_now.astype(np.float32).copy())
        pt_hist.append(p_now.astype(np.float32).copy())
        if d_now < min_err:
            min_err = d_now

        if d_now <= pos_tol and spd_now <= v_calm:
            streak += 1
            if streak > best_hold_streak:
                best_hold_streak = streak
            if streak >= hold_req:
                n_steps = t_idx + 1
                out = {
                    "solved": True,
                    "n_steps": n_steps,
                    "time_s": round(n_steps * dt, 4),
                    "enter_time_s": round((n_steps - hold_req + 1) * dt, 4),
                    "final_err_m": round(d_now, 5),
                    "final_spd_mps": round(spd_now, 5),
                    "min_err_m": round(min_err, 5),
                    "max_streak": streak,
                    "q_seq": np.asarray(q_hist, dtype=np.float32),
                    "pt_seq": np.asarray(pt_hist, dtype=np.float32),
                    "u_seq": u_seq[:n_steps].astype(np.float32).copy(),
                }
                return out
        else:
            streak = 0

    return {"solved": False, "min_err_m": round(min_err, 5), "max_streak": best_hold_streak}


class PureTaskGpuBatchEvaluator:
    """100% coordinate-axis-, body-, and gravity-agnostic GPU batch trajectory evaluator."""

    def __init__(
        self,
        gpu_env: UniversalMjWarpEnv,
        morph: dict[str, Any],
        rhand_gid_local: int,
        q_start: np.ndarray,
        v_start: np.ndarray,
        a_start: np.ndarray,
        targets_xyz: np.ndarray,  # (N_tgt, 3)
        lanes_per_target: int,
        T_max: int,
        K_knots: int,
        pos_tol: float,
        v_calm: float,
        dt: float,
        hold_req: int,
    ) -> None:
        self.gpu_env = gpu_env
        self.morph = morph
        self.dev = gpu_env.device
        self.rhand_gid_local = int(rhand_gid_local)
        self.N_tgt = int(len(targets_xyz))
        self.W = int(lanes_per_target)
        self.N = self.N_tgt * self.W
        assert self.N == gpu_env.num_envs, f"Expected num_envs={self.N}, got {gpu_env.num_envs}"

        self.T_max = int(T_max)
        self.K = int(K_knots)
        self.A = int(gpu_env.act_dim)
        self.D = self.K * self.A
        self.pos_tol = float(pos_tol)
        self.v_calm = float(v_calm)
        self.dt = float(dt)
        self.hold_req = int(hold_req)

        self.xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        self.xfrc_gpu.zero_()

        self.ids_all = torch.arange(self.N, dtype=torch.long, device=self.dev)
        self.q0_rep = torch.as_tensor(q_start, dtype=torch.float32, device=self.dev).unsqueeze(0).expand(self.N, -1).clone()
        self.v0_rep = torch.as_tensor(v_start, dtype=torch.float32, device=self.dev).unsqueeze(0).expand(self.N, -1).clone()
        self.a0_rep = torch.as_tensor(a_start, dtype=torch.float32, device=self.dev).unsqueeze(0).expand(self.N, -1).clone()
        self.B = make_spline_basis(self.T_max, self.K, self.dev)  # (T_max, K)

        self.targets_np = targets_xyz.astype(np.float32).copy()
        self.tgt_w = (
            torch.as_tensor(self.targets_np, dtype=torch.float32, device=self.dev)
            .repeat_interleave(self.W, dim=0)
        )  # (N, 3)
        self.win_kernel = torch.ones((1, 1, self.hold_req), dtype=torch.float32, device=self.dev) / float(self.hold_req)

        self.q_start_np = q_start.copy()
        self.v_start_np = v_start.copy()
        self.a_start_np = a_start.copy()

        # Per-solver tracking buffers reset via `reset_tracking()`
        self.reset_tracking()

    def reset_tracking(self) -> None:
        self.batch_idx = 0
        self.history: list[dict[str, Any]] = []
        # Top candidates per target: list of (gpu_loss, x_vec_np, u_seq_np)
        self.top_cands: list[list[tuple[float, np.ndarray]]] = [[] for _ in range(self.N_tgt)]
        self.gpu_best_loss = np.full(self.N_tgt, 1e9, dtype=np.float64)
        self.gpu_solved_mask = np.zeros(self.N_tgt, dtype=bool)

    @torch.no_grad()
    def evaluate_batch(self, X_np: np.ndarray) -> np.ndarray:
        """Evaluate `(N_tgt, W, D)` control knot vectors in parallel on GPU -> `(N_tgt, W)` scalar losses."""
        assert X_np.shape == (self.N_tgt, self.W, self.D)
        assert float(self.xfrc_gpu.abs().max().item()) == 0.0

        env = self.gpu_env
        r_bids = self.morph["robot_bids"]
        X_gpu = torch.clamp(
            torch.as_tensor(X_np.reshape(self.N, self.K, self.A), dtype=torch.float32, device=self.dev),
            -1.0,
            1.0,
        )
        U_all = torch.einsum("tk,nka->nta", self.B, X_gpu)  # (N, T_max, A)

        env.branch_from_snapshots(self.ids_all, self.q0_rep, self.v0_rep, self.a0_rep)
        g0 = all_geom_centers_world_gpu(
            env.xpos[:, r_bids], env.xquat[:, r_bids],
            self.morph["geom_link_idx"], self.morph["geom_pos"],
        )
        prev_pt = torch.nan_to_num(g0[:, self.rhand_gid_local, :], nan=0.0)

        d_mat = torch.empty((self.N, self.T_max), dtype=torch.float32, device=self.dev)
        s_mat = torch.empty((self.N, self.T_max), dtype=torch.float32, device=self.dev)
        ever_bad = torch.zeros((self.N,), dtype=torch.bool, device=self.dev)

        alpha = env.action_smoothing
        for t in range(self.T_max):
            act = U_all[:, t, :]
            env.smoothed_action = (1.0 - alpha) * env.smoothed_action + alpha * act
            ctrl_vals = env._ctrl_low + 0.5 * (env.smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
            env.ctrl[:, env._act_ids] = ctrl_vals
            wp.capture_launch(env._step_graph)

            # Strictly coordinate-axis-free numerical explosion check (zero z-floor or body assumptions!)
            bad_t = (
                ~torch.isfinite(env.qpos).all(dim=-1)
                | ~torch.isfinite(env.qvel).all(dim=-1)
                | ~torch.isfinite(env.qacc).all(dim=-1)
                | (env.qpos.abs().max(dim=-1).values > 15.0)
                | (env.qvel.abs().max(dim=-1).values > 55.0)
                | (env.qacc.abs().max(dim=-1).values > 4000.0)
            )
            ever_bad = ever_bad | bad_t

            g_pts = all_geom_centers_world_gpu(
                env.xpos[:, r_bids], env.xquat[:, r_bids],
                self.morph["geom_link_idx"], self.morph["geom_pos"],
            )
            pt_t = torch.nan_to_num(g_pts[:, self.rhand_gid_local, :], nan=1e3, posinf=1e3, neginf=-1e3)
            d_t = torch.linalg.norm(pt_t - self.tgt_w, dim=-1)
            s_t = torch.linalg.norm(pt_t - prev_pt, dim=-1) / self.dt
            prev_pt = pt_t

            d_mat[:, t] = torch.where(ever_bad, torch.full_like(d_t, 1e3), d_t)
            s_mat[:, t] = torch.where(ever_bad, torch.full_like(s_t, 1e3), s_t)

        # Pure task scalar loss J(x):
        # 1) Margin-guarded 10-tick hold check (0.97 * tol so fp32 hits reliably verify on fp64 CPU)
        tol_p_strict = 0.97 * self.pos_tol
        tol_v_strict = 0.97 * self.v_calm
        ok_tick = ((d_mat <= tol_p_strict) & (s_mat <= tol_v_strict)).float().unsqueeze(1)  # (N, 1, T)
        win_ok_frac = F.conv1d(ok_tick, self.win_kernel)  # (N, 1, T - H + 1)
        win_all_ok = (win_ok_frac.squeeze(1) >= 0.999) & (~ever_bad.unsqueeze(1))  # (N, T - H + 1)
        solved_any = win_all_ok.any(dim=1)  # (N,)

        # Earliest window index w_idx -> completion tick is (w_idx + hold_req) in 1..T_max
        first_w = torch.argmax(win_all_ok.int(), dim=1)  # (N,)
        solve_time_s = (first_w.float() + float(self.hold_req)) * self.dt

        # Smooth window-averaged dimensionless violation for unsolved trajectories
        e_tick = (d_mat / self.pos_tol) + 0.25 * torch.clamp((s_mat / self.v_calm) - 1.0, min=0.0)
        win_e = F.conv1d(e_tick.unsqueeze(1), self.win_kernel).squeeze(1)  # (N, T - H + 1)
        best_win_e = win_e.min(dim=1).values
        min_d_norm = (d_mat / self.pos_tol).min(dim=1).values

        # Small tie-breaker (< 0.006s << 0.04s tick) on solved branch
        solved_loss = solve_time_s + 0.005 * torch.clamp(best_win_e, 0.0, 1.0)
        unsolved_loss = (self.T_max * self.dt) + 1.0 + best_win_e + 0.15 * min_d_norm
        loss = torch.where(
            ever_bad,
            torch.full_like(unsolved_loss, 1e5),
            torch.where(solved_any, solved_loss, unsolved_loss),
        )

        # Also check raw un-margined GPU holds so we never miss storing a borderline candidate for CPU verify
        ok_raw = ((d_mat <= self.pos_tol) & (s_mat <= self.v_calm)).float().unsqueeze(1)
        raw_hit = ((F.conv1d(ok_raw, self.win_kernel).squeeze(1) >= 0.999) & (~ever_bad.unsqueeze(1))).any(dim=1)

        loss_np = loss.detach().cpu().numpy().astype(np.float64).reshape(self.N_tgt, self.W)
        raw_hit_np = raw_hit.detach().cpu().numpy().reshape(self.N_tgt, self.W)
        U_np = U_all.detach().cpu().numpy().reshape(self.N_tgt, self.W, self.T_max, self.A)

        # Record top-12 distinct candidates per target for exact fp64 CPU verification
        for tid in range(self.N_tgt):
            row_l = loss_np[tid]
            b_idx = int(np.argmin(row_l))
            if row_l[b_idx] < self.gpu_best_loss[tid]:
                self.gpu_best_loss[tid] = float(row_l[b_idx])
            if np.any(raw_hit_np[tid]):
                self.gpu_solved_mask[tid] = True

            # Check top-2 from this generation (+ any raw hits up to 3)
            cand_indices = list(np.argsort(row_l)[:2])
            hit_idxs = np.where(raw_hit_np[tid])[0]
            for hi in hit_idxs[:3]:
                if int(hi) not in cand_indices:
                    cand_indices.append(int(hi))

            pool = self.top_cands[tid]
            for ci in cand_indices:
                lv = float(row_l[ci])
                if len(pool) < 12 or lv < pool[-1][0] - 1e-4:
                    u_cand = U_np[tid, ci].astype(np.float32).copy()
                    # Avoid near-duplicate entries
                    if any(abs(lv - pl[0]) < 1e-5 for pl in pool):
                        continue
                    pool.append((lv, u_cand))
                    pool.sort(key=lambda item: item[0])
                    if len(pool) > 12:
                        del pool[12:]

        self.batch_idx += 1
        self.history.append({
            "batch": self.batch_idx,
            "evals_per_target": self.batch_idx * self.W,
            "gpu_solved_count": int(self.gpu_solved_mask.sum()),
            "mean_best_loss": round(float(np.mean(self.gpu_best_loss)), 4),
        })
        return loss_np

    def verify_all_on_cpu(self) -> list[dict[str, Any]]:
        """Verify stored top candidates for all `N_tgt` targets on exact `fp64` CPU MuJoCo."""
        results: list[dict[str, Any]] = []
        cpu_ver_env = BlindRobotEnv(
            robot=self.gpu_env.robot,
            max_steps=0,
            frame_skip=self.gpu_env.frame_skip,
            action_smoothing=self.gpu_env.action_smoothing,
            sensor_noise=0.0,
            randomize_reset=False,
        )
        for tid in range(self.N_tgt):
            best_sol: dict[str, Any] | None = None
            best_unsolved_err = 999.0
            best_streak = 0
            for _, u_seq in self.top_cands[tid]:
                ver = cpu_verify_pure_task(
                    cpu_ver_env,
                    self.morph,
                    self.rhand_gid_local,
                    self.q_start_np,
                    self.v_start_np,
                    self.a_start_np,
                    u_seq,
                    self.targets_np[tid],
                    self.pos_tol,
                    self.v_calm,
                    self.dt,
                    self.hold_req,
                )
                if ver["min_err_m"] < best_unsolved_err:
                    best_unsolved_err = float(ver["min_err_m"])
                if ver["max_streak"] > best_streak:
                    best_streak = int(ver["max_streak"])
                if ver["solved"]:
                    if best_sol is None or ver["time_s"] < best_sol["time_s"]:
                        best_sol = ver

            if best_sol is not None:
                results.append({
                    "node": tid + 1,
                    "target_xyz": [round(float(x), 4) for x in self.targets_np[tid]],
                    "solved": True,
                    "time_s": best_sol["time_s"],
                    "enter_time_s": best_sol["enter_time_s"],
                    "final_err_cm": round(best_sol["final_err_m"] * 100.0, 2),
                    "min_err_cm": round(best_sol["min_err_m"] * 100.0, 2),
                    "q_seq": best_sol["q_seq"],
                    "pt_seq": best_sol["pt_seq"],
                    "u_seq": best_sol["u_seq"],
                })
            else:
                results.append({
                    "node": tid + 1,
                    "target_xyz": [round(float(x), 4) for x in self.targets_np[tid]],
                    "solved": False,
                    "time_s": None,
                    "enter_time_s": None,
                    "final_err_cm": None,
                    "min_err_cm": round(best_unsolved_err * 100.0, 2),
                    "max_hold_streak": best_streak,
                })
        cpu_ver_env.close()
        return results


def run_pycma_solver(
    evaluator: PureTaskGpuBatchEvaluator,
    diagonal: bool,
    n_restarts: int,
    pop_per_restart: int,
    n_gens: int,
    base_seed: int,
    label: str,
) -> dict[str, Any]:
    """Run unmodified `cma.CMAEvolutionStrategy` (`diagonal=False` full cov or `diagonal=True` sep-CMA)."""
    assert n_restarts * pop_per_restart == evaluator.W
    evaluator.reset_tracking()
    D = evaluator.D
    N_tgt = evaluator.N_tgt
    rng = np.random.default_rng(base_seed)

    def _make_es(tid: int, rid: int, restart_cnt: int) -> cma.CMAEvolutionStrategy:
        seed_val = int(base_seed + tid * 1009 + rid * 97 + restart_cnt * 7919)
        if rid == 0 and restart_cnt == 0:
            x0 = np.zeros(D, dtype=np.float64)
            sig0 = 0.50
        else:
            x0 = rng.uniform(-0.45, 0.45, size=D)
            sig0 = 0.55
        opts: dict[str, Any] = {
            "bounds": [-1.0, 1.0],
            "popsize": pop_per_restart,
            "seed": seed_val,
            "verbose": -9,
        }
        if diagonal:
            opts["CMA_diagonal"] = True
        return cma.CMAEvolutionStrategy(x0, sig0, opts)

    es_grid = [[_make_es(t, r, 0) for r in range(n_restarts)] for t in range(N_tgt)]
    restarts_cnt = [[0 for _ in range(n_restarts)] for _ in range(N_tgt)]
    total_auto_restarts = 0

    t0 = time.perf_counter()
    X_batch = np.zeros((N_tgt, evaluator.W, D), dtype=np.float32)

    for gen in range(n_gens):
        asked_grid: list[list[list[np.ndarray]]] = [[[] for _ in range(n_restarts)] for _ in range(N_tgt)]
        for t in range(N_tgt):
            for r in range(n_restarts):
                es = es_grid[t][r]
                if es.stop():
                    restarts_cnt[t][r] += 1
                    total_auto_restarts += 1
                    es = _make_es(t, r, restarts_cnt[t][r])
                    es_grid[t][r] = es
                xs = es.ask()
                asked_grid[t][r] = xs
                s0 = r * pop_per_restart
                X_batch[t, s0 : s0 + pop_per_restart, :] = np.asarray(xs, dtype=np.float32)

        losses = evaluator.evaluate_batch(X_batch)

        for t in range(N_tgt):
            for r in range(n_restarts):
                s0 = r * pop_per_restart
                ys = losses[t, s0 : s0 + pop_per_restart].tolist()
                es_grid[t][r].tell(asked_grid[t][r], ys)

        if (gen + 1) % 20 == 0 or (gen + 1) == n_gens:
            h = evaluator.history[-1]
            log(
                f"  [{label:15s}] gen {gen+1:3d}/{n_gens} ({h['evals_per_target']:5d} evals/tgt) | "
                f"gpu_solved={h['gpu_solved_count']:2d}/{N_tgt} | mean_best_J={h['mean_best_loss']:.3f} | "
                f"cma_restarts={total_auto_restarts} | {time.perf_counter()-t0:.1f}s"
            )

    wall_s = time.perf_counter() - t0
    cpu_res = evaluator.verify_all_on_cpu()
    return {
        "solver": label,
        "wall_sec": round(wall_s, 2),
        "evals_per_target": n_gens * evaluator.W,
        "auto_restarts": total_auto_restarts,
        "history": list(evaluator.history),
        "per_target": cpu_res,
    }


def run_nevergrad_solver(
    evaluator: PureTaskGpuBatchEvaluator,
    ng_name: str,
    n_restarts: int,
    pop_per_restart: int,
    n_gens: int,
    base_seed: int,
    label: str,
) -> dict[str, Any]:
    """Run unmodified Meta `nevergrad` optimizer (`PSO` or `NGOpt`) via `ask() / tell()`."""
    assert n_restarts * pop_per_restart == evaluator.W
    evaluator.reset_tracking()
    D = evaluator.D
    N_tgt = evaluator.N_tgt
    budget_per_inst = n_gens * pop_per_restart

    opts_grid: list[list[Any]] = []
    for t in range(N_tgt):
        row = []
        for r in range(n_restarts):
            param = ng.p.Array(shape=(D,), lower=-1.0, upper=1.0)
            param.random_state = np.random.RandomState(base_seed + t * 1009 + r * 97)
            opt = ng.optimizers.registry[ng_name](
                parametrization=param,
                budget=budget_per_inst,
                num_workers=pop_per_restart,
            )
            row.append(opt)
        opts_grid.append(row)

    t0 = time.perf_counter()
    X_batch = np.zeros((N_tgt, evaluator.W, D), dtype=np.float32)

    for gen in range(n_gens):
        cands_grid: list[list[list[Any]]] = [[[] for _ in range(n_restarts)] for _ in range(N_tgt)]
        for t in range(N_tgt):
            for r in range(n_restarts):
                opt = opts_grid[t][r]
                cs = [opt.ask() for _ in range(pop_per_restart)]
                cands_grid[t][r] = cs
                s0 = r * pop_per_restart
                for k_i, c_obj in enumerate(cs):
                    X_batch[t, s0 + k_i, :] = np.asarray(c_obj.value, dtype=np.float32)

        losses = evaluator.evaluate_batch(X_batch)

        for t in range(N_tgt):
            for r in range(n_restarts):
                opt = opts_grid[t][r]
                s0 = r * pop_per_restart
                cs = cands_grid[t][r]
                for k_i, c_obj in enumerate(cs):
                    opt.tell(c_obj, float(losses[t, s0 + k_i]))

        if (gen + 1) % 20 == 0 or (gen + 1) == n_gens:
            h = evaluator.history[-1]
            log(
                f"  [{label:15s}] gen {gen+1:3d}/{n_gens} ({h['evals_per_target']:5d} evals/tgt) | "
                f"gpu_solved={h['gpu_solved_count']:2d}/{N_tgt} | mean_best_J={h['mean_best_loss']:.3f} | "
                f"{time.perf_counter()-t0:.1f}s"
            )

    wall_s = time.perf_counter() - t0
    cpu_res = evaluator.verify_all_on_cpu()
    return {
        "solver": label,
        "wall_sec": round(wall_s, 2),
        "evals_per_target": n_gens * evaluator.W,
        "auto_restarts": 0,
        "history": list(evaluator.history),
        "per_target": cpu_res,
    }


def run_scipy_de_solver(
    evaluator: PureTaskGpuBatchEvaluator,
    n_restarts: int,
    pop_per_restart: int,
    n_gens: int,
    base_seed: int,
    label: str,
) -> dict[str, Any]:
    """Run unmodified `scipy.optimize.differential_evolution(vectorized=True, updating='deferred')`."""
    assert n_restarts * pop_per_restart == evaluator.W
    evaluator.reset_tracking()
    D = evaluator.D
    N_tgt = evaluator.N_tgt
    n_workers = N_tgt * n_restarts
    bounds = [(-1.0, 1.0)] * D

    buf_X = np.zeros((N_tgt, evaluator.W, D), dtype=np.float32)
    buf_Y = np.zeros((N_tgt, evaluator.W), dtype=np.float64)
    done_flags = [False] * n_workers
    cond = threading.Condition()
    arrived = [0]
    t0 = time.perf_counter()

    def _flush_gpu_batch_locked() -> None:
        buf_Y[:] = evaluator.evaluate_batch(buf_X)
        gen = evaluator.batch_idx
        if gen % 20 == 0 or gen == n_gens:
            h = evaluator.history[-1]
            log(
                f"  [{label:15s}] gen {gen:3d}/{n_gens} ({h['evals_per_target']:5d} evals/tgt) | "
                f"gpu_solved={h['gpu_solved_count']:2d}/{N_tgt} | mean_best_J={h['mean_best_loss']:.3f} | "
                f"{time.perf_counter()-t0:.1f}s"
            )
        arrived[0] = 0
        cond.notify_all()

    def _eval_slice(wid: int, t: int, r: int, x_mat: np.ndarray) -> np.ndarray:
        # SciPy vectorized=True passes x_mat of shape (D, S_cur)
        s0 = r * pop_per_restart
        S_cur = x_mat.shape[1]
        with cond:
            buf_X[t, s0 : s0 + S_cur, :] = x_mat.T.astype(np.float32)
            arrived[0] += 1
            active_n = sum(1 for df in done_flags if not df)
            if arrived[0] >= active_n:
                _flush_gpu_batch_locked()
            else:
                cond.wait()
            return buf_Y[t, s0 : s0 + S_cur].copy()

    def _thread_fn(wid: int, t: int, r: int) -> None:
        rng_loc = np.random.default_rng(base_seed + t * 1009 + r * 97)
        init_pop = rng_loc.uniform(-1.0, 1.0, size=(pop_per_restart, D))
        if r == 0:
            init_pop[0, :] = 0.0
        try:
            differential_evolution(
                lambda xm: _eval_slice(wid, t, r, xm),
                bounds=bounds,
                init=init_pop,
                maxiter=max(0, n_gens - 1),  # 1 init evaluation + (n_gens - 1) iterations = exact n_gens batches!
                updating="deferred",
                vectorized=True,
                polish=False,
                tol=0.0,
                atol=0.0,
                seed=int(base_seed + t * 1009 + r * 97),
            )
        finally:
            with cond:
                done_flags[wid] = True
                active_n = sum(1 for df in done_flags if not df)
                if active_n > 0 and arrived[0] >= active_n:
                    _flush_gpu_batch_locked()

    threads = []
    for t in range(N_tgt):
        for r in range(n_restarts):
            wid = t * n_restarts + r
            th = threading.Thread(target=_thread_fn, args=(wid, t, r))
            threads.append(th)
            th.start()
    for th in threads:
        th.join()

    wall_s = time.perf_counter() - t0
    cpu_res = evaluator.verify_all_on_cpu()
    return {
        "solver": label,
        "wall_sec": round(wall_s, 2),
        "evals_per_target": evaluator.batch_idx * evaluator.W,
        "auto_restarts": 0,
        "history": list(evaluator.history),
        "per_target": cpu_res,
    }


def save_playable_npz(out_path: Path, robot: str, clips: list[dict[str, Any]]) -> None:
    if not clips:
        return
    arrays: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    for idx, c in enumerate(clips):
        kq = f"qpos_{idx:03d}"
        kt = f"tgt_{idx:03d}"
        kp = f"pt_{idx:03d}"
        arrays[kq] = c["qpos"].astype(np.float32)
        arrays[kt] = c["tgt"].astype(np.float32)
        arrays[kp] = c["pt"].astype(np.float32)
        meta.append({
            "id": idx,
            "key": kq,
            "target_key": kt,
            "pt_key": kp,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "steps": idx,
        })
    arrays["metadata_json"] = np.array(json.dumps(meta))
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--ep-ticks", type=int, default=150)
    ap.add_argument("--knots", type=int, default=15)
    ap.add_argument("--hold-req", type=int, default=10)
    ap.add_argument("--solvers", type=str, default="pycma_full,pycma_sep,scipy_de,nevergrad_pso,nevergrad_ngopt")
    ap.add_argument("--save-dir", type=str, default="bench_unmodified_solvers")
    args = ap.parse_args()

    t_all = time.perf_counter()
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_skip = 10
    action_smoothing = 0.55
    W = args.restarts * args.pop
    K_tgt = 10
    N_GPU = K_tgt * W

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N_GPU, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0,
    )
    morph = introspect_morphology(gpu_env)

    cpu0 = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu0.reset(seed=0)
    dt = float(cpu0.model.opt.timestep * cpu0.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)
    pnames, pgids = resolve_5_body_parts(morph)
    rhand_gid_local = int(pgids[list(pnames).index("r_hand")])

    # Settle Node 0 (initial supine state)
    for _ in range(25):
        cpu0.step(np.zeros(scale.act_dim, dtype=np.float32))
    q_home = cpu0.data.qpos.astype(np.float32).copy()
    v_home = cpu0.data.qvel.astype(np.float32).copy()
    a_home = cpu0._smoothed_action.astype(np.float32).copy()
    cpu0.close()

    L = float(scale.L_span)
    pos_tol = float(scale.pos_tol)
    v_calm = float(scale.v_calm)

    rng = np.random.default_rng(args.seed)
    pts_10 = np.stack(
        [
            rng.uniform(-0.5 * L, 0.5 * L, size=K_tgt),
            rng.uniform(-0.5 * L, 0.5 * L, size=K_tgt),
            rng.uniform(0.0, 1.0 * L, size=K_tgt),
        ],
        axis=-1,
    ).astype(np.float32)
    pts_10 = pts_10[np.argsort(pts_10[:, 2])]

    evaluator = PureTaskGpuBatchEvaluator(
        gpu_env=gpu_env,
        morph=morph,
        rhand_gid_local=rhand_gid_local,
        q_start=q_home,
        v_start=v_home,
        a_start=a_home,
        targets_xyz=pts_10,
        lanes_per_target=W,
        T_max=args.ep_ticks,
        K_knots=args.knots,
        pos_tol=pos_tol,
        v_calm=v_calm,
        dt=dt,
        hold_req=args.hold_req,
    )

    solver_names = [s.strip() for s in args.solvers.split(",") if s.strip()]
    log(
        f"=== UNMODIFIED GENERAL-PURPOSE GPU SOLVER BENCHMARK ===\n"
        f"  Targets: 10 in (1L)^3 (seed={args.seed}) | D={evaluator.D} ({args.knots} knots x {evaluator.A} acts over {args.ep_ticks*dt:.2f}s)\n"
        f"  Budget per solver: {args.gens} gens x ({args.restarts} restarts x {args.pop} pop = {W} lanes/tgt) = {args.gens*W:,} full rollouts/target ({args.gens*N_GPU:,} total)\n"
        f"  Solvers: {solver_names}"
    )

    all_solver_results: list[dict[str, Any]] = []
    playable_clips: list[dict[str, Any]] = []

    for s_name in solver_names:
        log(f"--- Running {s_name} ---")
        if s_name == "pycma_full":
            res = run_pycma_solver(evaluator, diagonal=False, n_restarts=args.restarts, pop_per_restart=args.pop, n_gens=args.gens, base_seed=1000 + args.seed, label=s_name)
        elif s_name == "pycma_sep":
            res = run_pycma_solver(evaluator, diagonal=True, n_restarts=args.restarts, pop_per_restart=args.pop, n_gens=args.gens, base_seed=1000 + args.seed, label=s_name)
        elif s_name == "scipy_de":
            res = run_scipy_de_solver(evaluator, n_restarts=args.restarts, pop_per_restart=args.pop, n_gens=args.gens, base_seed=1000 + args.seed, label=s_name)
        elif s_name == "nevergrad_pso":
            res = run_nevergrad_solver(evaluator, ng_name="PSO", n_restarts=args.restarts, pop_per_restart=args.pop, n_gens=args.gens, base_seed=1000 + args.seed, label=s_name)
        elif s_name == "nevergrad_ngopt":
            res = run_nevergrad_solver(evaluator, ng_name="NGOpt", n_restarts=args.restarts, pop_per_restart=args.pop, n_gens=args.gens, base_seed=1000 + args.seed, label=s_name)
        else:
            raise ValueError(f"Unknown solver: {s_name}")

        solved_rows = [r for r in res["per_target"] if r["solved"]]
        mean_t = round(float(np.mean([r["time_s"] for r in solved_rows])), 3) if solved_rows else None
        mean_min_err = round(float(np.mean([r["min_err_cm"] for r in res["per_target"]])), 2)
        res["n_cpu_solved"] = len(solved_rows)
        res["solved_nodes"] = [r["node"] for r in solved_rows]
        res["mean_solved_time_s"] = mean_t
        res["mean_min_err_cm_all10"] = mean_min_err
        log(
            f"  => [{s_name}] fp64 CPU VERIFIED: {len(solved_rows)}/10 solved ({res['solved_nodes']}) | "
            f"mean_time={mean_t}s | mean_min_err_all10={mean_min_err}cm | wall={res['wall_sec']}s"
        )
        for r in res["per_target"]:
            if r["solved"]:
                T_f = len(r["q_seq"])
                tgt_arr = np.asarray(r["target_xyz"], dtype=np.float32)[None, :].repeat(T_f, axis=0)
                playable_clips.append({
                    "qpos": r["q_seq"],
                    "tgt": tgt_arr,
                    "pt": r["pt_seq"],
                    "category": s_name,
                    "title": f"[{s_name}] Node 0 -> #{r['node']} (z={r['target_xyz'][2]:.2f}m) in {r['time_s']:.2f}s",
                    "subtitle": f"fp64 CPU verified | finalErr={r['final_err_cm']:.2f}cm | enter={r['enter_time_s']:.2f}s",
                })
        all_solver_results.append(res)

    save_playable_npz(out_dir / "unmodified_solvers_showcase.npz", args.robot, playable_clips)

    # Strip large trajectory arrays for clean JSON summary
    json_solvers = []
    for res in all_solver_results:
        pt_clean = [
            {k: v for k, v in r.items() if k not in ("q_seq", "pt_seq", "u_seq")}
            for r in res["per_target"]
        ]
        json_solvers.append({**{k: v for k, v in res.items() if k != "per_target"}, "per_target": pt_clean})

    summary = {
        "robot": args.robot,
        "seed": args.seed,
        "dimension_D": evaluator.D,
        "knots_K": args.knots,
        "ep_ticks": args.ep_ticks,
        "ep_duration_s": round(args.ep_ticks * dt, 3),
        "restarts_per_target": args.restarts,
        "pop_per_restart": args.pop,
        "generations": args.gens,
        "evals_per_target": args.gens * W,
        "pos_tol_m": round(pos_tol, 5),
        "v_calm_mps": round(v_calm, 5),
        "hold_req_ticks": args.hold_req,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "solvers": json_solvers,
    }
    (out_dir / "summary_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"summary": summary, "raw_results": all_solver_results}, out_dir / "results_comparison.pt")
    log(f"=== BENCHMARK COMPLETE in {time.perf_counter()-t_all:.1f}s -> {out_dir / 'summary_comparison.json'} ===")


if __name__ == "__main__":
    main()
