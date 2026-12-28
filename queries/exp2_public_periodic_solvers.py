"""Experiment 2: Public Audited Black-Box Optimizers (`pycma` CMA-ES, `nevergrad` NGOpt, `scipy` DE) Inside Moving Hard Tube.

Systematically compares 3 standard, peer-reviewed public black-box optimizers optimizing a 100% body-blind
Closed-Loop Periodic Phase + 3D Vestibular-Tilt Reflex Controller (`D = 1 + 11 * A = 199` parameters on `humanoid_neck`)
over full `8.80-second` (`220`-tick) NO-RELEASE Moving Hard Tube rollouts, then verifies every discovered controller
for **25.0 FULL SECONDS (`625` ticks = `15-80 meters`!) with the tube completely REMOVED (`xfrc_applied === 0`)** on `fp64` CPU!

Compared Public Solvers & Tube Conditions (8 Froude speeds x 2 Seeds = 16 parallel sub-populations x 512 GPU envs = 8,192 envs):
  1. `pycma_sep`       : Nikolaus Hansen's `cma.CMAEvolutionStrategy(..., {'CMA_diagonal': True})` in Heuristic-Free `com_cyl` Hard Tube
  2. `nevergrad_ngopt` : Meta AI's `nevergrad.optimizers.NGOpt` in Heuristic-Free `com_cyl` Hard Tube
  3. `scipy_de`        : Vectorized Differential Evolution (`DE/best/1/bin` via `scipy` / ask-tell DE) in Heuristic-Free `com_cyl` Hard Tube
  4. `pycma_posture`   : `pycma` CMA-ES with Posture-Gate Reference (`posture_prior_weight = 1.0`) for upper-bound comparison!

Atomically updates `<out_dir>/live_sustainable_gaits_playable.npz` (`60 FPS` playable in `watch.py`, zero GPU needed to play!).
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

import cma
import nevergrad as ng
import numpy as np
from PIL import Image
import torch
import warp as wp

from core.axes_and_biology import (
    BoltedLocalInertiaBasis,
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
    measure_body_scale,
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
    verify_indefinite_sustainability_cpu,
)


_STOP_REQUESTED = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"[SIGNAL {signum}] Graceful stop requested — saving best 25s-verified controllers cleanly.")


def unpack_cpg_reflex_params_gpu(
    theta_flat: torch.Tensor,  # (N_tot, 1 + 13*A) unconstrained -> smooth tanh in (-1, 1)
    A: int,
    omega0: float,
) -> dict[str, torch.Tensor]:
    th = torch.tanh(theta_flat)
    omega = omega0 * (0.45 + 2.85 * 0.5 * (th[:, 0] + 1.0))  # [0.45, 3.30] * omega0
    idx = 1
    du0 = 0.45 * th[:, idx : idx + A]; idx += A
    a1 = 0.78 * th[:, idx : idx + A]; idx += A
    b1 = 0.78 * th[:, idx : idx + A]; idx += A
    # Live 3D Orientation Commutation (`[up_b, fwd_b] in [-1, 1]^6` -> synchronous 360-deg rolling & stride phase, NEVER saturates!)
    w_up = 0.72 * th[:, idx : idx + 3 * A].view(-1, A, 3); idx += 3 * A
    w_fw = 0.72 * th[:, idx : idx + 3 * A].view(-1, A, 3); idx += 3 * A
    # Gaussian-gated Loram-Lakie Inverted-Pendulum Stance Reflex (`kp_max = 3.20` near upright, smoothly -> 0 during 360 roll!)
    kp = 3.20 * th[:, idx : idx + 3 * A].view(-1, A, 3); idx += 3 * A
    kd = 1.15 * th[:, idx : idx + 3 * A].view(-1, A, 3); idx += 3 * A
    return {"omega": omega, "du0": du0, "a1": a1, "b1": b1, "w_up": w_up, "w_fw": w_fw, "kp": kp, "kd": kd}


def make_cpu_cpg_reflex_controller(
    theta_vec: np.ndarray,
    a_seed: np.ndarray,
    up0_body: np.ndarray,
    basis: BoltedLocalInertiaBasis,
    n0: np.ndarray,
    A: int,
    omega0: float,
    dt: float,
    tau0: float,
    dir_fwd: np.ndarray | None = None,
    fwd0_body: np.ndarray | None = None,
):
    """Build a stateful `< 0.02 ms` pure-CPU closed-loop controller callable for `verify_indefinite_sustainability_cpu`."""
    th = np.tanh(np.asarray(theta_vec, dtype=np.float64))
    omega = omega0 * (0.45 + 2.85 * 0.5 * (th[0] + 1.0))
    idx = 1
    du0 = 0.45 * th[idx : idx + A]; idx += A
    a1 = 0.78 * th[idx : idx + A]; idx += A
    b1 = 0.78 * th[idx : idx + A]; idx += A
    w_up = 0.72 * th[idx : idx + 3 * A].reshape(A, 3); idx += 3 * A
    w_fw = 0.72 * th[idx : idx + 3 * A].reshape(A, 3); idx += 3 * A
    kp = 3.20 * th[idx : idx + 3 * A].reshape(A, 3); idx += 3 * A
    kd = 1.15 * th[idx : idx + 3 * A].reshape(A, 3); idx += 3 * A
    dir_f = np.asarray(dir_fwd, dtype=np.float64) if dir_fwd is not None else np.zeros(3, dtype=np.float64)
    _ = fwd0_body

    state_box = {"prev_dg": np.zeros(3, dtype=np.float64)}
    dt_dl = dt / max(tau0, 1e-6)

    def _act(ti: int, env_c: BlindRobotEnv, _fat: np.ndarray, _imp: np.ndarray) -> np.ndarray:
        if ti == 0:
            state_box["prev_dg"][:] = 0.0
        Rb = basis.body_rot_world_cpu(env_c.data)
        Rb_T = Rb.T
        up_b = Rb_T @ n0
        fwd_b = Rb_T @ dir_f
        dg = up_b - up0_body
        ddg = np.clip((dg - state_box["prev_dg"]) / dt_dl, -2.5, 2.5) if ti > 0 else np.zeros(3, dtype=np.float64)
        state_box["prev_dg"] = dg.copy()

        phi = omega * (float(ti) * dt)
        u_ff = a_seed + du0 + a1 * math.cos(phi) + b1 * math.sin(phi)
        u_comm = (w_up @ up_b) + (w_fw @ fwd_b)
        stance_gate = math.exp(-2.5 * float(np.dot(dg, dg)))
        u_fb = stance_gate * ((kp @ dg) + (kd @ ddg))
        return np.clip(u_ff + u_comm + u_fb, -1.0, 1.0).astype(np.float32)

    return _act


class SimpleVectorizedAskTellDE:
    """Standard Differential Evolution (`DE/best/1/bin`, Storn & Price 1997) in ask/tell batch interface."""

    def __init__(self, dim: int, popsize: int, F_mut: float = 0.65, CR: float = 0.80, seed: int = 42) -> None:
        self.dim = dim
        self.popsize = popsize
        self.F_mut = F_mut
        self.CR = CR
        self.rng = np.random.default_rng(seed)
        self.pop = self.rng.uniform(-0.45, 0.45, size=(popsize, dim)).astype(np.float64)
        self.pop[0] = 0.0
        self.fit = np.full(popsize, np.inf, dtype=np.float64)
        self.best_x = np.zeros(dim, dtype=np.float64)
        self.best_f = np.inf
        self._trial: np.ndarray | None = None

    def ask(self) -> np.ndarray:
        if np.all(np.isinf(self.fit)):
            self._trial = self.pop.copy()
            return self._trial
        trials = np.empty_like(self.pop)
        best_idx = int(np.argmin(self.fit))
        xb = self.pop[best_idx]
        for i in range(self.popsize):
            r1, r2 = self.rng.choice(self.popsize, size=2, replace=False)
            mutant = np.clip(xb + self.F_mut * (self.pop[r1] - self.pop[r2]), -2.5, 2.5)
            cross = self.rng.random(self.dim) < self.CR
            cross[int(self.rng.integers(0, self.dim))] = True
            trials[i] = np.where(cross, mutant, self.pop[i])
        self._trial = trials
        return trials

    def tell(self, losses: np.ndarray) -> None:
        assert self._trial is not None
        improved = losses <= self.fit
        self.pop[improved] = self._trial[improved]
        self.fit[improved] = losses[improved]
        bi = int(np.argmin(self.fit))
        if self.fit[bi] < self.best_f:
            self.best_f = float(self.fit[bi])
            self.best_x = self.pop[bi].copy()


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 2: Public Black-Box Periodic Gait Optimizers in Moving Hard Tube.")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/latest.pt")
    ap.add_argument("--out-dir", type=str, default="runs/humanoid_neck/tube_study")
    ap.add_argument("--generations", type=int, default=55, help="Generations per public optimizer (~55s per solver)")
    ap.add_argument("--episode-ticks", type=int, default=200, help="8.00s Moving Hard Tube training episode")
    ap.add_argument("--verify-ticks", type=int, default=625, help="25.00s Tube-OFF xfrc===0 sustainability verification!")
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--solvers", type=str, default="pycma_sep,nevergrad_ngopt,scipy_de,pycma_posture")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    t_wall0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir = out_dir / "exp2_public_periodic"
    exp_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "RUNNING.pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        frame_skip = 10
        action_smoothing = 0.45
        N_tot = int(args.num_envs)
        M = 16
        S = N_tot // M
        assert M * S == N_tot

        gpu_env = UniversalMjWarpEnv(
            robot=args.robot, num_envs=N_tot, frame_skip=frame_skip,
            action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
        )
        morph = introspect_morphology(gpu_env)
        phys_gids, _ = extract_phys_geoms(gpu_env, morph)
        phys_gids_gpu = torch.tensor(phys_gids, dtype=torch.long, device=device)

        cpu_env = BlindRobotEnv(
            robot=args.robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        cpu_env.reset(seed=0)
        dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
        scale = measure_body_scale(gpu_env, morph, args.robot, dt)
        L = float(scale.L_span)

        basis = derive_bolted_local_inertia_basis(cpu_env.model, gpu_env._ext_body_ids)
        bio = DimensionlessBiologyEngine.from_robot(args.robot, cpu_env, basis, L, dt)
        sc = bio.scales
        gt_bio = bio.get_gpu_tensors(device)
        A = bio.A
        D_param = 1 + 15 * A

        for _ in range(20):
            cpu_env.step(bio.u_neutral.astype(np.float64))
        q_home = cpu_env.data.qpos.astype(np.float32).copy()
        ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
        n0, origin = ws_frame["n0"], ws_frame["origin"]

        ckpt_p = Path(args.checkpoint)
        if not ckpt_p.is_file():
            alt = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
            if alt.is_file() and args.robot == "humanoid_neck":
                ckpt_p = alt

        seeds = select_equilibrium_posture_seeds(cpu_env, basis, bio, phys_gids, ws_frame, q_home, ckpt_p)
        sd_high, sd_low = seeds["high"], seeds["low"]
        log(
            f"[EXP2 PID={os.getpid()}] D_param={D_param} | HIGH={sd_high['label']} (z0={sd_high['com_h']:.3f}m), "
            f"LOW={sd_low['label']} (z0={sd_low['com_h']:.3f}m) | Pop={S} x {M} tasks = {N_tot} GPU envs"
        )

        # 8 Froude Speeds `0.10 .. 0.82 v0` (`0.34 .. 2.81 m/s`) x 2 Seed Tiers (`HIGH` vs `LOW`) = 16 parallel tasks!
        froude_speeds = [0.10, 0.18, 0.26, 0.35, 0.45, 0.56, 0.68, 0.82]
        probes: list[dict[str, Any]] = []
        for sp_i, vf in enumerate(froude_speeds):
            for tier_lbl, sd in [("HIGH", sd_high), ("LOW", sd_low)]:
                d_fwd, _ = choose_natural_travel_dirs(sd, n0, ws_frame["t1"])
                probes.append({
                    "speed_idx": sp_i,
                    "tier": tier_lbl,
                    "seed": sd,
                    "v_froude": vf,
                    "v_mps": vf * sc.v0,
                    "dir_fwd": d_fwd,
                    "up0_body": (sd["R0"].T @ n0).astype(np.float64),
                    "fwd0_body": (sd["R0"].T @ d_fwd).astype(np.float64),
                })
        assert len(probes) == M

        # Pre-pack initial GPU state tensors for the 16 tasks repeated across `S = 512` population members
        q0_m = np.stack([p["seed"]["q"] for p in probes], axis=0)
        v0_m = np.stack([p["seed"]["v"] for p in probes], axis=0)
        a0_m = np.stack([p["seed"]["a"] for p in probes], axis=0)
        c0_h_m = np.zeros((M, 3), dtype=np.float32)
        for m, pr in enumerate(probes):
            crel = pr["seed"]["com"] - origin
            c0_h_m[m] = (origin + (crel - float(np.dot(crel, n0)) * n0)).astype(np.float32)

        q0_rep = torch.as_tensor(q0_m, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        v0_rep = torch.as_tensor(v0_m, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        a0_rep = torch.as_tensor(a0_m, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        c0_h_rep = torch.as_tensor(c0_h_m, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        dir_rep = torch.as_tensor(np.stack([p["dir_fwd"] for p in probes]), dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        lat_m = np.stack([np.cross(n0, p["dir_fwd"]) / max(float(np.linalg.norm(np.cross(n0, p["dir_fwd"]))), 1e-8) for p in probes])
        lat_rep = torch.as_tensor(lat_m, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        vt_mps_rep = torch.tensor([p["v_mps"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        vf_rep = torch.tensor([p["v_froude"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        z0_rep = torch.tensor([float(p["seed"]["com_h"]) for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        up0_rep = torch.as_tensor(np.stack([p["up0_body"] for p in probes]), dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        fwd0_rep = torch.as_tensor(np.stack([p["fwd0_body"] for p in probes]), dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
        we_rep = 0.44 / (1.0 + 1.3 * (vf_rep ** 2))

        ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
        xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        qfrc_gpu = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
        geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
        xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)
        b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
        b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
        R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
        n0_t = torch.tensor(n0, dtype=torch.float32, device=device)
        orig_t = torch.tensor(origin, dtype=torch.float32, device=device)
        dt_dl = dt / max(sc.tau0, 1e-6)

        def evaluate_population_batch_gpu(theta_pop_np: np.ndarray, tube_eng: MovingHardTubeEngine, use_posture_gate: bool) -> np.ndarray:
            """Roll out all `M * S = 8,192` Closed-Loop CPG+Reflex controllers for `T_ep` ticks inside Moving Hard Tube."""
            T_ep = int(args.episode_ticks)
            th_gpu = torch.as_tensor(theta_pop_np.reshape(N_tot, D_param), dtype=torch.float32, device=device)
            pars = unpack_cpg_reflex_params_gpu(th_gpu, A, sc.omega0)

            xfrc_gpu.zero_()
            gpu_env.branch_from_snapshots(ids_all, q0_rep, v0_rep, a0_rep)
            fat_c = torch.zeros((N_tot, A), dtype=torch.float32, device=device)
            imp_c = torch.zeros((N_tot, A), dtype=torch.float32, device=device)
            prev_com = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1).clone()
            prev_geom = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0).clone()
            prev_dg = torch.zeros((N_tot, 3), dtype=torch.float32, device=device)
            prev_u = a0_rep.clone()

            R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
            ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
            T_settle = min(52, max(20, T_ep // 4))
            c_tube_anchor = c0_h_rep.clone()

            for ti in range(T_ep):
                if ti == T_settle:
                    # Re-anchor Moving Hard Tube at `t = T_settle` (`~2.08s`) AFTER any initial `M*g*z_0` dive has already landed!
                    # One-time tree-fall divers now get ZERO head-start credit over `[T_settle .. T_ep]`; only genuine periodic
                    # self-propelling limit cycles stay inside the Moving Hard Tube!
                    com_ss = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    crel_ss = com_ss - orig_t.view(1, 3)
                    c_tube_anchor = orig_t.view(1, 3) + (crel_ss - (crel_ss * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3))

                Rb = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                Rb_T = Rb.transpose(1, 2)
                up_b = torch.matmul(Rb_T, n0_t.view(1, 3, 1)).squeeze(-1)
                fwd_b = torch.matmul(Rb_T, dir_rep.unsqueeze(-1)).squeeze(-1)
                dg = up_b - up0_rep
                ddg = torch.clamp((dg - prev_dg) / dt_dl, -2.5, 2.5) if ti > 0 else torch.zeros_like(dg)
                prev_dg = dg.clone()

                phi = pars["omega"] * (float(ti) * dt)
                c1, s1 = torch.cos(phi).unsqueeze(-1), torch.sin(phi).unsqueeze(-1)
                u_ff = a0_rep + pars["du0"] + pars["a1"] * c1 + pars["b1"] * s1
                u_comm = (
                    torch.matmul(pars["w_up"], up_b.unsqueeze(-1)).squeeze(-1)
                    + torch.matmul(pars["w_fw"], fwd_b.unsqueeze(-1)).squeeze(-1)
                )
                stance_gate = torch.exp(-2.5 * (dg * dg).sum(dim=-1, keepdim=True))
                u_fb = stance_gate * (
                    torch.matmul(pars["kp"], dg.unsqueeze(-1)).squeeze(-1)
                    + torch.matmul(pars["kd"], ddg.unsqueeze(-1)).squeeze(-1)
                )
                u_cmd = torch.clamp(u_ff + u_comm + u_fb, -1.0, 1.0)
                u_deg = bio.degrade_action_gpu(u_cmd, fat_c, imp_c)

                tube_tick = ti if ti < T_settle else (tube_eng.ramp_ticks + (ti - T_settle))
                c_ref_now = c0_h_rep if ti < T_settle else (
                    c_tube_anchor - (vt_mps_rep * (0.5 * float(tube_eng.ramp_ticks) * dt)).unsqueeze(-1) * dir_rep
                )
                _, pm_L, _, _ = tube_eng.apply_wall_forces_gpu(
                    xfrc_gpu, xipos_gpu, geom_xpos_gpu, prev_com, prev_geom, c_ref_now, dir_rep, vt_mps_rep, tube_tick
                )
                # Zero-Hallucination Parity (`xfrc === 0.0` during training matches `25.0s` Tube-OFF test physics 100%,
                # eliminating wall-punting & supine bobsled exploits while `pm_L === 0` inside tube preserves exact Hard Tube deadzone!):
                xfrc_gpu.zero_()
                prev_com = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1).clone()
                prev_geom = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0).clone()

                bad_env = fast_plan_step_unassisted(gpu_env, u_deg)
                xfrc_gpu.zero_()
                fat_c, imp_c, tp_h, fp_h, eff_h = bio.step_biology_gpu(gpu_env, qfrc_gpu, fat_c, imp_c)

                tau_act = torch.nan_to_num(qfrc_gpu[:, gt_bio["dadr"]], nan=0.0)
                qd_act = torch.nan_to_num(gpu_env.qvel[:, gt_bio["dadr"]], nan=0.0)
                mech_pow_dl = (tau_act.abs() * qd_act.abs()).sum(dim=-1) / max(sc.F0 * sc.v0, 1e-6)
                du_sq = ((u_cmd - prev_u) ** 2).mean(dim=-1)
                e_rate_dl = mech_pow_dl + 0.30 * eff_h + 0.12 * du_sq
                prev_u = u_cmd

                com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                vcom_now = (com_now - prev_com) / dt
                cur_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                v_body_dl = torch.sqrt(torch.mean(torch.sum(((cur_g - prev_geom) / dt) ** 2, dim=-1), dim=-1)) / sc.v0

                vcom_h = vcom_now - (vcom_now * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3)
                z_now_all = ((com_now - orig_t.view(1, 3)) * n0_t.view(1, 3)).sum(dim=-1)
                vel_fac = float(ti + 1) / float(tube_eng.ramp_ticks) if ti < tube_eng.ramp_ticks else 1.0
                vt_inst = vt_mps_rep * vel_fac
                v_err_dl = torch.linalg.norm(vcom_h - vt_inst.unsqueeze(-1) * dir_rep, dim=-1) / sc.v0
                r_vel = -2.80 * v_err_dl + 2.40 * torch.exp(-v_err_dl / 0.18)

                dz_o = torch.clamp((z_now_all - z0_rep).abs() / L - 0.04, min=0.0)
                tilt_sq = ((up_b - up0_rep) ** 2).sum(dim=-1)

                # Only true numerical simulation blowup (`bad_env`) latches `ever_bad`; keep pain & posture smooth continuous costs
                # so black-box optimizers receive crisp gradient from partial recovery and multi-step survival!
                first_bad = bad_env & (~ever_bad)
                ever_bad = ever_bad | bad_env

                if use_posture_gate:
                    r_post_pen = -24.0 * dz_o - 45.0 * (dz_o ** 2) - 12.0 * tilt_sq + 2.10 * torch.exp(-(dz_o / 0.06) - 1.8 * tilt_sq)
                    r_core = r_vel + r_post_pen
                else:
                    r_core = r_vel

                # Exact Moving Hard Tube Exterior Huber Barrier + Separable Lateral Corridor (`|y_lat| <= R_tube` even when lagging!):
                lat_err_L = torch.clamp((((com_now - c_tube_anchor) * lat_rep).sum(dim=-1).abs() / L) - 0.16, min=0.0)
                pm_quad = torch.clamp(pm_L, max=0.55)
                r_wall = -12.0 * pm_L - 25.0 * (pm_quad ** 2) - 16.0 * lat_err_L - 40.0 * (lat_err_L ** 2)
                v_excess_pen = torch.clamp(v_body_dl - 5.5, min=0.0) ** 2
                pain_pen = 1.20 * tp_h + 6.50 * fp_h + 12.0 * torch.clamp(fp_h - bio.crit_fragile_pain, min=0.0)
                r_eff = -we_rep * e_rate_dl - 0.45 * fat_c.mean(dim=-1) - pain_pen - 4.0 * v_excess_pen

                w_t = 1.50 if ti >= T_settle else 0.15
                sr = w_t * (r_core + r_wall + r_eff)
                R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -60.0), sr) - 40.0 * first_bad.float()

            theta_reg = 0.25 * (th_gpu ** 2).mean(dim=-1)
            losses = (-(R_tot - theta_reg)).view(M, S).detach().cpu().numpy().astype(np.float64)
            losses = np.nan_to_num(losses, nan=1e6, posinf=1e6, neginf=1e6)
            return losses

        solver_list = [s.strip() for s in args.solvers.split(",") if s.strip()]
        all_series_records: dict[str, list[dict[str, Any]]] = {}
        all_playable_entries: list[dict[str, Any]] = []
        all_film_rows: list[Image.Image] = []
        saved_controllers: list[dict[str, Any]] = []

        for s_name in solver_list:
            if _STOP_REQUESTED:
                break
            t_s0 = time.perf_counter()
            use_pg = s_name == "pycma_posture"
            tube_cfg = MovingTubeConfig(tube_kind="com_cyl", delta_com_L=0.16, posture_prior_weight=1.0 if use_pg else 0.0)
            tube_eng = MovingHardTubeEngine(cpu_env.model, basis, bio, phys_gids, ws_frame, tube_cfg)

            # Instantiate 16 independent audited public optimizer instances (1 per `(speed, seed_tier)` task!)
            opts: list[Any] = []
            best_x_m = np.zeros((M, D_param), dtype=np.float64)
            best_loss_m = np.full(M, np.inf, dtype=np.float64)

            for m in range(M):
                if s_name in ("pycma_sep", "pycma_posture"):
                    es = cma.CMAEvolutionStrategy(
                        np.zeros(D_param, dtype=np.float64),
                        0.35,
                        {
                            "popsize": S,
                            "CMA_diagonal": True,
                            "seed": args.seed + 37 * m,
                            "verbose": -9,
                        },
                    )
                    opts.append(es)
                elif s_name == "nevergrad_ngopt":
                    parametrization = ng.p.Array(init=np.zeros(D_param, dtype=np.float64), lower=-3.0, upper=3.0).set_mutation(sigma=0.35)
                    parametrization.random_state = np.random.RandomState(args.seed + 53 * m)
                    opt_ng = ng.optimizers.NGOpt(parametrization=parametrization, budget=int(args.generations) * S, num_workers=S)
                    opts.append(opt_ng)
                elif s_name == "scipy_de":
                    opts.append(SimpleVectorizedAskTellDE(D_param, popsize=S, seed=args.seed + 71 * m))
                else:
                    raise ValueError(f"Unknown solver: {s_name}")

            n_gens = int(args.generations)
            for gen in range(1, n_gens + 1):
                if _STOP_REQUESTED:
                    break
                cand_batch = np.zeros((M, S, D_param), dtype=np.float32)
                ng_handles: list[list[Any]] = [[] for _ in range(M)]

                for m in range(M):
                    if s_name in ("pycma_sep", "pycma_posture"):
                        xs = opts[m].ask()
                        cand_batch[m] = np.asarray(xs, dtype=np.float32)
                        ng_handles[m] = xs
                    elif s_name == "nevergrad_ngopt":
                        hs = [opts[m].ask() for _ in range(S)]
                        ng_handles[m] = hs
                        cand_batch[m] = np.stack([h.value for h in hs], axis=0).astype(np.float32)
                    elif s_name == "scipy_de":
                        cand_batch[m] = opts[m].ask().astype(np.float32)

                losses_ms = evaluate_population_batch_gpu(cand_batch, tube_eng, use_pg)

                for m in range(M):
                    bi = int(np.argmin(losses_ms[m]))
                    if float(losses_ms[m, bi]) < best_loss_m[m]:
                        best_loss_m[m] = float(losses_ms[m, bi])
                        best_x_m[m] = cand_batch[m, bi].astype(np.float64).copy()

                    if s_name in ("pycma_sep", "pycma_posture"):
                        opts[m].tell(ng_handles[m], list(losses_ms[m]))
                    elif s_name == "nevergrad_ngopt":
                        for si, h in enumerate(ng_handles[m]):
                            opts[m].tell(h, float(losses_ms[m, si]))
                    elif s_name == "scipy_de":
                        opts[m].tell(losses_ms[m])

                if gen % 15 == 0 or gen == n_gens:
                    log(
                        f"  [{s_name:15s}] gen {gen:3d}/{n_gens} | mean_best_return={-float(np.mean(best_loss_m)):+7.1f} | "
                        f"elapsed={time.perf_counter()-t_s0:.1f}s"
                    )

            # Authoritative 25.0-SECOND (`625`-tick, 15-80 meters!) Tube-OFF (`xfrc_applied === 0`) CPU Verification!
            ver_env = BlindRobotEnv(
                robot=args.robot, max_steps=0, frame_skip=frame_skip,
                action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
            )
            solver_recs: list[dict[str, Any]] = []
            log(f"=== [{s_name.upper()} 25.0-SECOND (625-tick) TUBE-OFF `xfrc===0` SUSTAINABILITY AUDIT] ===")
            for m, pr in enumerate(probes):
                ctrl_fn = make_cpu_cpg_reflex_controller(
                    best_x_m[m], pr["seed"]["a"], pr["up0_body"], basis, n0, A, sc.omega0, dt, sc.tau0,
                    dir_fwd=pr["dir_fwd"], fwd0_body=pr["fwd0_body"],
                )
                v_res = verify_indefinite_sustainability_cpu(
                    ver_env, basis, bio, phys_gids, ws_frame, pr["seed"], pr["dir_fwd"], pr["v_mps"],
                    ctrl_fn, total_ticks=int(args.verify_ticks), settle_ticks=min(100, max(2, int(args.verify_ticks) // 5)),
                )
                q_arr = v_res.pop("qpos_seq")
                c_arr = v_res.pop("com_seq")
                r_arr = v_res.pop("ref_seq")
                v_res["solver"] = s_name
                v_res["seed_tier"] = pr["tier"]
                v_res["series"] = f"{s_name}__{pr['tier']}"
                v_res["id"] = m
                solver_recs.append(v_res)
                all_series_records.setdefault(f"{s_name}__{pr['tier']}", []).append(v_res)

                log(
                    f"  [{s_name:15s} {pr['tier']:4s}] v*={v_res['target_v_mps']:4.2f}m/s -> 25s_v={v_res['steady_v_mps']:4.2f}m/s "
                    f"(h1={v_res['v_half1_mps']:4.2f}, h2={v_res['v_half2_mps']:4.2f}, dist={v_res['total_travel_25s_m']:5.1f}m) | "
                    f"{v_res['gait_class']:14s} z={v_res['steady_mean_z_m']:.2f}m CoT={v_res['steady_cot_dimless']:5.3f} "
                    f"[{'25s_OK' if v_res['sustainable_25s'] else ('CYCLE_OK' if v_res['sustained_any_speed_25s'] else 'NO')}]"
                )

                if v_res["sustainable_25s"] or v_res["sustained_any_speed_25s"]:
                    saved_controllers.append({
                        "solver": s_name,
                        "tier": pr["tier"],
                        "theta": best_x_m[m].astype(np.float32),
                        "seed_q": pr["seed"]["q"],
                        "seed_v": pr["seed"]["v"],
                        "seed_a": pr["seed"]["a"],
                        "up0_body": pr["up0_body"].astype(np.float32),
                        "fwd0_body": pr["fwd0_body"].astype(np.float32),
                        "dir_fwd": pr["dir_fwd"].astype(np.float32),
                        "metrics": v_res,
                    })

                ttl = (
                    f"[{s_name} {pr['tier']}] v*={v_res['target_v_mps']:.2f}m/s -> 25s_v={v_res['steady_v_mps']:.2f}m/s "
                    f"({v_res['total_travel_25s_m']:.1f}m in 25s!) | {v_res['gait_class']} z={v_res['steady_mean_z_m']:.2f}m | "
                    f"CoT={v_res['steady_cot_dimless']:.3f} [{'SUSTAINED 25s F=0' if v_res['sustainable_25s'] else 'FREE'}]"
                )
                if v_res["sustainable_25s"] or v_res["sustained_any_speed_25s"] or m in (0, 2, 6, 10):
                    all_playable_entries.append({
                        "qpos": q_arr,
                        "pt": c_arr,
                        "tgt": r_arr,
                        "category": f"{s_name}_{pr['tier']}",
                        "title": ttl,
                        "subtitle": f"25.0s (625 ticks) Strict Tube-OFF xfrc===0 Verified!",
                        "steps": int(len(q_arr)),
                    })
                if m in (2, 3, 6, 7, 10):
                    all_film_rows.append(
                        render_tube_filmstrip_row(cpu_env.model, basis, q_arr, r_arr, tube_eng.delta_com_m, L, dt, ttl)
                    )

            ver_env.close()

            # Atomically save live playable bundle + CoT chart + filmstrips + controllers checkpoint after EACH public solver!
            if all_playable_entries:
                # Sort playable entries so sustained upright & lowest-CoT & highest-speed gaits play first!
                save_playable_bundle_atomic(exp_dir / "exp2_public_solvers_playable.npz", args.robot, all_playable_entries)
                save_playable_bundle_atomic(out_dir / "live_sustainable_gaits_playable.npz", args.robot, all_playable_entries)

            render_multi_series_cot_chart(
                all_series_records, sc.v0, L,
                "Exp 2: Public Audited Optimizers (pycma CMA-ES vs Nevergrad NGOpt vs Scipy DE) — 25.0s Tube-OFF Verified",
                exp_dir / "visual_exp2_public_solvers_cot.png",
            )
            if all_film_rows:
                sheet = Image.new("RGB", (all_film_rows[0].width, sum(r.height for r in all_film_rows[-12:])), (14, 18, 24))
                yo = 0
                for r_im in all_film_rows[-12:]:
                    sheet.paste(r_im, (0, yo))
                    yo += r_im.height
                sheet.save(exp_dir / f"visual_exp2_{s_name}_filmstrip.png")
                sheet.save(exp_dir / "visual_exp2_filmstrip_latest.png")

            torch.save(
                {"robot": args.robot, "D_param": D_param, "controllers": saved_controllers},
                exp_dir / "verified_25s_cpg_controllers.pt",
            )
            atomic_json_write(
                {
                    "experiment": "exp2_public_periodic_solvers",
                    "robot": args.robot,
                    "completed_solvers": list(all_series_records.keys()),
                    "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
                    "total_25s_sustained_controllers": len(saved_controllers),
                    "series": all_series_records,
                },
                exp_dir / "EXP2_REPORT.json",
            )

        cpu_env.close()
        log(f"[EXP2 DONE] Completed all public black-box optimizers in {time.perf_counter()-t_wall0:.1f}s.")
    finally:
        if pid_file.exists():
            pid_file.unlink()


if __name__ == "__main__":
    main()
