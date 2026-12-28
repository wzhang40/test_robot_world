"""Persistent Immortal `GPU-PPO` Velocity Scanner in the `R = 3.0 L` Physical Hard Tube + Matched `H4` Baseline.

Supports two clean modes sharing the exact same `< 0.25 ms` (`60 FPS` pure-CPU) `HardTube3LActorCritic` network
and 7-rung power-of-2 Froude speed ladder `v* / v_0 in {1/32, 1/16, 1/8, 1/4, 1/2, 1.0, 2.0}` (`Pain/Fatigue/Noise = OFF`):

  1. `--mode hard_tube_3L` (Branch 2.1 Main General-Purpose Solver — Zero Posture/Velocity Heuristics):
     - `8,190` persistent (NEVER-resetting!) GPU worlds (`1,170` persistent robots per speed rung).
     - `250 Hz` substep physical `R = 3.0 L` cylindrical inner wall (`F_wall === 0` inside, physical inward push at wall).
     - Pure tube reward: `r_t = 0.05 * log(max(m_t, 0.01)/0.01) - 0.01 * ||du_t||^2 - 5.0 * (Fw_bw + Fw_bw^2)`.
     - Directly reveals which speeds converge to `<||F_wall||> -> 0` (feasible) vs `<||F_wall||> > 0` (infeasible),
       and what sustainable gaits emerge naturally at each speed.

  2. `--mode h4_upright_baseline` (Branch 1.4 Matched Heuristic Baseline — Orientation-Free `High * Fast`):
     - Trains the exact same `< 0.25 ms` neural architecture on unconstrained open floor with `(z / z_ready)^2 * r_vel`,
       providing a closed-loop real-time upright/acrobatic baseline across the same 7 speeds.

Stop & Resume Ready (`AGENTS.md` Rule 4):
  - Saves an immediate `Update 0` checkpoint within seconds (`play/watch_hard_tube_3L.py` works immediately!).
  - Atomically updates `latest.pt`, `checkpoint_resume.pt`, playable `.npz`, feasibility chart, and visual filmstrip.
"""

from __future__ import annotations

import argparse
import json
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
import torch.nn as nn
import warp as wp

from core.axes_and_biology import derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.hang_mpc_core import fast_plan_step_unassisted
from core.kinematics import introspect_morphology
from core.universal_gpu_env import UniversalMjWarpEnv
from play.watch_hard_tube_3L import HardTube3LActorCritic
from queries.eval_option2_ready_24grid import (
    compute_com_cpu,
    derive_intrinsic_8_directions,
    load_canonical_ready_posture,
)
from queries.hard_tube_3L_core import (
    DYADIC_FROUDE_7,
    FINE_FROUDE_11,
    SubstepHardTube3LGpuStepper,
    build_hard_tube_obs_cpu,
    build_hard_tube_obs_gpu,
    compute_hard_tube_reward_gpu,
    compute_tube_radius_3L,
    compute_twozone_central_radius,
    compute_twozone_reward_gpu,
    compute_twozone_tube_geometry,
    introspect_effective_ground_friction,
    render_hard_tube_3L_filmstrip_row,
    step_cpu_with_hard_tube_3L,
)
from queries.run_3L_hard_tube_mjpc_7speeds import render_feasibility_scan_chart


_STOP_REQUESTED = False


def _on_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"[SIGNAL {signum}] Graceful stop requested — finishing current update & saving atomic checkpoint.")


def main() -> None:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument(
        "--mode",
        type=str,
        default="hard_tube_3L",
        choices=["hard_tube_3L", "twozone_ratchet", "h4_upright_baseline"],
    )
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--envs-per-speed", type=int, default=1170, help="7 * 1170 = 8,190 persistent parallel worlds")
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--updates", type=int, default=240)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--verify-ticks", type=int, default=750, help="30.0s continuous fp64 CPU evaluation")
    ap.add_argument("--lr", type=float, default=2.6e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_wall0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    default_sub = (
        "ppo_twozone_ratchet"
        if args.mode == "twozone_ratchet"
        else ("ppo_3L_tube" if args.mode == "hard_tube_3L" else "ppo_h4_upright_baseline")
    )
    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{args.robot}/hard_tube_3L/{default_sub}")
    save_dir.mkdir(parents=True, exist_ok=True)

    ckpt_r16_p = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck16 = torch.load(ckpt_r16_p, map_location="cpu", weights_only=False)
    frame_skip = int(ck16.get("frame_skip", 10))
    action_smoothing = float(ck16.get("action_smoothing", 0.55))
    L = float(ck16["L_span"])

    K_speeds = len(DYADIC_FROUDE_7)
    N = K_speeds * int(args.envs_per_speed)
    T_roll = int(args.rollout_steps)

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)

    cpu_ref = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_ref.reset(seed=0)
    dt = float(cpu_ref.model.opt.timestep * cpu_ref.frame_skip)
    g_mag = max(float(np.linalg.norm(cpu_ref.model.opt.gravity)), 9.81)
    v0 = math.sqrt(g_mag * L)

    q_home = np.asarray(ck16["q_home"], dtype=np.float32).copy()
    v_home = np.asarray(ck16["v_home"], dtype=np.float32).copy()
    a_home = np.asarray(ck16["a_home"], dtype=np.float32).copy()

    basis = derive_bolted_local_inertia_basis(cpu_ref.model)
    ws_frame = infer_coord_free_workspace_frame(cpu_ref.model, q_home, phys_gids)
    n0 = np.asarray(ws_frame["n0"], dtype=np.float64)
    r_tube_m = compute_tube_radius_3L(cpu_ref.model, q_home, phys_gids, n0, L, mult_L=3.0)
    mu_ground = introspect_effective_ground_friction(cpu_ref.model, phys_gids)
    r_center_m = compute_twozone_central_radius(cpu_ref.model, q_home, phys_gids, n0, L)
    stepper = SubstepHardTube3LGpuStepper(gpu_env, phys_gids, n0, L, r_tube_m)
    if args.mode == "twozone_ratchet":
        log(
            f"[Two-Zone R(v) + Smooth Speed Ratchet] mu_ground={mu_ground:.2f} | "
            f"R_center={r_center_m:.2f}m ({r_center_m/L:.2f}L free 0-penalty arena) | v0={v0:.2f}m/s"
        )

    ready = load_canonical_ready_posture(cpu_ref, basis, ck16, L, dt)
    d0_ready, _, _ = derive_intrinsic_8_directions(ready["R0"], n0, ws_frame["t1"])
    z_ready = float(ready["com0"][2])

    sync_cpu_state(cpu_ref, q_home, v_home, a_home)
    c_sup = compute_com_cpu(cpu_ref, basis.body_ids, basis.body_masses_norm).copy()
    R_sup = basis.body_rot_world_cpu(cpu_ref.data).copy()
    d0_sup, _, _ = derive_intrinsic_8_directions(R_sup, n0, ws_frame["t1"])

    seeds_meta = {
        "READY": {"q": ready["q"], "v": ready["v"], "a": ready["a"], "com0": ready["com0"], "u_dir": d0_ready},
        "SUPINE": {"q": q_home, "v": v_home, "a": a_home, "com0": c_sup, "u_dir": d0_sup},
    }

    obs_dim = int(gpu_env.obs_dim + 11)
    act_dim = int(gpu_env.act_dim)
    model_ac = HardTube3LActorCritic(obs_dim, act_dim, hidden=512).to(device)
    optimizer = torch.optim.AdamW(model_ac.parameters(), lr=float(args.lr), eps=1e-5)

    start_upd = 1
    total_steps = 0
    resumed_vt_mag_np: np.ndarray | None = None
    resume_p = save_dir / "checkpoint_resume.pt"
    if args.resume and resume_p.is_file():
        rck = torch.load(resume_p, map_location="cpu", weights_only=False)
        model_ac.load_state_dict(rck["model"])
        optimizer.load_state_dict(rck["optimizer"])
        start_upd = int(rck["update"]) + 1
        total_steps = int(rck["total_steps"])
        if "ratchet_vt_mag" in rck and rck["ratchet_vt_mag"] is not None:
            resumed_vt_mag_np = np.asarray(rck["ratchet_vt_mag"], dtype=np.float32)
        log(f"[RESUMED {args.mode}] Continuing from update {start_upd} ({total_steps:,} steps)")

    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)
    n0_t = stepper.n0_t

    n_ratchet = int(0.75 * N) if args.mode == "twozone_ratchet" else 0
    is_ratchet_world = torch.arange(N, dtype=torch.long, device=device) < n_ratchet
    if args.mode == "twozone_ratchet":
        if resumed_vt_mag_np is not None and len(resumed_vt_mag_np) == N:
            vt_mag_env = torch.as_tensor(resumed_vt_mag_np, dtype=torch.float32, device=device)
        else:
            # 75% Adaptive Ratchet Worlds start log-uniformly across easy/moderate `[1/16 v0 .. 3/8 v0]` (`0.21..1.29 m/s`);
            # 25% Full-Spectrum Anchor Worlds permanently cover all 11 reference speeds `{1/32 .. 2.0} v0`.
            log_u = torch.linspace(math.log(1.0 / 16.0), math.log(3.0 / 8.0), n_ratchet, device=device)
            vt_ratchet = torch.exp(log_u) * v0
            fine11_t = torch.tensor([fr for _, fr in FINE_FROUDE_11], dtype=torch.float32, device=device)
            anchor_idx = torch.arange(N - n_ratchet, dtype=torch.long, device=device) % len(FINE_FROUDE_11)
            vt_anchor = fine11_t[anchor_idx] * v0
            vt_mag_env = torch.cat([vt_ratchet, vt_anchor], dim=0)
        w_sig_env, r_tube_env = compute_twozone_tube_geometry(vt_mag_env, r_center_m, L, v0, mu_ground)
    else:
        # Assign each of the `K_speeds` blocks of `envs_per_speed` worlds to one power-of-2 speed rung forever!
        speed_idx_env = torch.arange(K_speeds, dtype=torch.long, device=device).repeat_interleave(int(args.envs_per_speed))
        froude_vals_t = torch.tensor([fr for _, fr in DYADIC_FROUDE_7], dtype=torch.float32, device=device)
        vt_mag_env = froude_vals_t[speed_idx_env] * v0  # (N,)
        r_tube_env = torch.full((N,), float(r_tube_m), dtype=torch.float32, device=device)
        w_sig_env = r_tube_env.clone()

    # Diverse equilibrium pool (Ready + elevated + supine holds from hold_pool)
    pool_states: list[dict[str, Any]] = [seeds_meta["READY"], seeds_meta["SUPINE"]]
    for h in ck16.get("hold_pool", [])[:40]:
        qh = np.asarray(h["q_hold"], dtype=np.float32).copy()
        if cpu_ref._root_freejoint_name is not None:
            qa = int(cpu_ref.model.joint(cpu_ref._root_freejoint_name).qposadr[0])
            qh[qa : qa + 2] = 0.0
        sync_cpu_state(cpu_ref, qh, h["v_hold"], h["a_hold"])
        Rb = basis.body_rot_world_cpu(cpu_ref.data)
        ud, _, _ = derive_intrinsic_8_directions(Rb, n0, ws_frame["t1"])
        pool_states.append({
            "q": qh,
            "v": np.asarray(h["v_hold"], dtype=np.float32).copy(),
            "a": np.asarray(h["a_hold"], dtype=np.float32).copy(),
            "u_dir": ud,
        })

    rng = np.random.default_rng(args.seed)

    def spawn_worlds(w_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cnt = int(w_ids.numel())
        qs = np.zeros((cnt, cpu_ref.model.nq), dtype=np.float32)
        vs = np.zeros((cnt, cpu_ref.model.nv), dtype=np.float32)
        as_ = np.zeros((cnt, act_dim), dtype=np.float32)
        udirs = np.zeros((cnt, 3), dtype=np.float32)
        lead_fracs = np.zeros(cnt, dtype=np.float32)

        for k_i in range(cnt):
            if args.mode == "h4_upright_baseline":
                st = seeds_meta["READY"]
            else:
                # 50% Ready upright, 30% Supine, 20% diverse hold_pool postures
                r_draw = rng.random()
                st = seeds_meta["READY"] if r_draw < 0.50 else (seeds_meta["SUPINE"] if r_draw < 0.80 else pool_states[int(rng.integers(0, len(pool_states)))])
            qs[k_i] = st["q"]
            vs[k_i] = st["v"]
            as_[k_i] = st["a"]
            ang = float(rng.uniform(-0.26, 0.26))
            u0 = st["u_dir"]
            ul = np.cross(n0, u0)
            ul /= max(float(np.linalg.norm(ul)), 1e-8)
            ud = math.cos(ang) * u0 + math.sin(ang) * ul
            udirs[k_i] = (ud / max(float(np.linalg.norm(ud)), 1e-8)).astype(np.float32)
            if args.mode == "twozone_ratchet":
                # Sample initial position from top of warning zone (`0.85 * w_sig`) all the way across the Central Arena
                # (`w_sig + 1.5 * R_center`) so the critic immediately sees both `+0.25` central states & warning states!
                lead_fracs[k_i] = float(rng.uniform(0.0, 1.0))
            else:
                lead_fracs[k_i] = float(rng.uniform(0.0, max(0.2, r_tube_m - 1.15 * L)))

        gpu_env.branch_from_snapshots(
            w_ids,
            torch.as_tensor(qs, device=device),
            torch.as_tensor(vs, device=device),
            torch.as_tensor(as_, device=device),
            q_jitter=0.015,
            v_jitter=0.03,
        )
        c_sp = (torch.nan_to_num(xipos_gpu[w_ids][:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
        c_sp_h = c_sp - (c_sp * n0_t).sum(dim=-1, keepdim=True) * n0_t
        ud_t = torch.as_tensor(udirs, device=device)
        vt_vec = vt_mag_env[w_ids].unsqueeze(-1) * ud_t

        if args.mode == "twozone_ratchet":
            ws_sub, rt_sub = compute_twozone_tube_geometry(vt_mag_env[w_ids], r_center_m, L, v0, mu_ground)
            w_sig_env[w_ids] = ws_sub
            r_tube_env[w_ids] = rt_sub
            g_sp = torch.nan_to_num(stepper.geom_xpos_torch[w_ids][:, stepper.phys_gids_gpu, :], nan=0.0)
            rel_back = ((c_sp_h.unsqueeze(1) - g_sp) * ud_t.unsqueeze(1)).sum(dim=-1) + stepper.rbounds_gpu
            rear_ext_t = rel_back.max(dim=1).values
            jw_t = torch.as_tensor(lead_fracs, device=device)
            # Clearances from rear wall spanning `[0.85 * w_sig .. w_sig + 1.5 * r_center_m]`
            d_wall_init = 0.85 * ws_sub + jw_t * (0.15 * ws_sub + 1.50 * r_center_m)
            lead_m = torch.clamp(rt_sub - rear_ext_t - d_wall_init, min=-0.50 * r_center_m).unsqueeze(-1)
            xt_init = c_sp_h + lead_m * ud_t
            stepper.reset_tube_state(w_ids, xt_init, vt_vec, rt_sub)
        else:
            lf_t = torch.as_tensor(lead_fracs, device=device).unsqueeze(-1)
            xt_init = c_sp_h + lf_t * ud_t
            stepper.reset_tube_state(w_ids, xt_init, vt_vec, float(r_tube_m))
        return c_sp, ud_t, vt_vec

    ids_all = torch.arange(N, dtype=torch.long, device=device)
    prev_com_env, u_dir_env, v_tube_env = spawn_worlds(ids_all)
    vcom_env = torch.zeros_like(prev_com_env)
    prev_u_env = gpu_env.smoothed_action.clone()
    ep_len_h4 = torch.zeros(N, dtype=torch.long, device=device)
    center_streak = torch.zeros(N, dtype=torch.long, device=device)
    battered_streak = torch.zeros(N, dtype=torch.long, device=device)

    if args.mode == "twozone_ratchet":
        # 80% of ratchet worlds are 100% IMMORTAL forever; 20% of ratchet worlds + anchor worlds do staggered 900-tick (`36s`)
        # infinite-horizon value-bootstrapped posture refreshes (preserving earned `vt_mag_env` & NEVER resetting on wall hit!)
        # so the policy continually tests fresh upright `READY` launches right at the climbing high-speed frontier!
        is_staggered_cohort = (~is_ratchet_world) | ((torch.arange(N, dtype=torch.long, device=device) % 5) == 0)
        cohort_horizon = 900
    else:
        local_in_rung = torch.arange(N, dtype=torch.long, device=device) % int(args.envs_per_speed)
        is_staggered_cohort = local_in_rung < max(1, int(0.20 * int(args.envs_per_speed)))
        cohort_horizon = 750
    cohort_timer = (torch.arange(N, dtype=torch.long, device=device) * 37) % cohort_horizon

    buf_obs = torch.zeros((T_roll, N, obs_dim), dtype=torch.float32, device=device)
    buf_araw = torch.zeros((T_roll, N, act_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T_roll, N), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T_roll, N), dtype=torch.float32, device=device)

    j_dadr_cpu = [int(cpu_ref.model.joint(jn).dofadr[0]) for jn in cpu_ref._joint_names]

    def save_checkpoints(upd_idx: int, eval_records: list[dict[str, Any]]) -> None:
        payload = {
            "mode": args.mode,
            "tube_schema": "twozone_v_scaled" if args.mode == "twozone_ratchet" else "fixed_3L",
            "robot": args.robot,
            "update": upd_idx,
            "total_steps": total_steps,
            "frame_skip": frame_skip,
            "action_smoothing": action_smoothing,
            "L_span": L,
            "v0": v0,
            "r_tube_m": r_tube_m,
            "r_center_m": r_center_m,
            "mu_ground": mu_ground,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden": 512,
            "phys_gids": phys_gids,
            "n0": n0.tolist(),
            "ratchet_vt_mag": vt_mag_env.detach().cpu().numpy() if args.mode == "twozone_ratchet" else None,
            "seeds": {
                k: {
                    "q": v["q"],
                    "v": v["v"],
                    "a": v["a"],
                    "u_dir": v["u_dir"],
                }
                for k, v in seeds_meta.items()
            },
            "model": model_ac.state_dict(),
            "optimizer": optimizer.state_dict(),
            "eval_records": eval_records,
        }
        tmp_l = save_dir / "latest.tmp.pt"
        torch.save(payload, tmp_l)
        os.replace(tmp_l, save_dir / "latest.pt")

        tmp_r = save_dir / "checkpoint_resume.tmp.pt"
        torch.save(payload, tmp_r)
        os.replace(tmp_r, save_dir / "checkpoint_resume.pt")

    @torch.no_grad()
    def run_30s_eval_and_save(upd_idx: int) -> list[dict[str, Any]]:
        model_ac.eval()
        ver_env = BlindRobotEnv(
            robot=args.robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        ver_env.reset(seed=0)
        T_ver = int(args.verify_ticks)
        T_settle = min(250, T_ver // 3)
        ss_dur = (T_ver - T_settle) * dt

        is_tz = args.mode == "twozone_ratchet"
        is_tube = args.mode in ("hard_tube_3L", "twozone_ratchet")
        eval_seeds = ["READY", "SUPINE"] if is_tube else ["READY"]
        eval_ladder = FINE_FROUDE_11 if is_tz else DYADIC_FROUDE_7
        film_indices = {1, 3, 5, 6, 7, 8, 9} if is_tz else {1, 2, 3, 4, 5, 6}
        records: list[dict[str, Any]] = []
        entries: list[dict[str, Any]] = []
        film_rows: list[Image.Image] = []

        for sd_name in eval_seeds:
            sd = seeds_meta[sd_name]
            u_d = sd["u_dir"]
            for sp_i, (fr_lbl, fr_val) in enumerate(eval_ladder):
                vm = fr_val * v0
                vt_v = vm * u_d
                if is_tz:
                    ws_cur, rt_cur = compute_twozone_tube_geometry(vm, r_center_m, L, v0, mu_ground)
                    ws_cur_f, rt_cur_f = float(ws_cur), float(rt_cur)
                else:
                    ws_cur_f, rt_cur_f = float(r_tube_m), float(r_tube_m)

                sync_cpu_state(ver_env, sd["q"], sd["v"], sd["a"])
                c0 = compute_com_cpu(ver_env, basis.body_ids, basis.body_masses_norm)
                c0_h = c0 - float(np.dot(c0, n0)) * n0
                g0 = ver_env.data.geom_xpos[phys_gids]
                rear_ext = float(np.max(((c0_h[None, :] - g0) @ u_d) + stepper.rbounds_np))
                # In `twozone_ratchet`: spawn right at the rear boundary of the Central Zero-Signal Arena
                # (`d_wall(0) = w_sig(v*) > 0.5 v*^2 / a`), giving full physical launch runway at every speed!
                lead_off = max(0.0, rt_cur_f - rear_ext - (ws_cur_f if is_tz else 0.65 * L))
                xt_b = [c0_h + lead_off * u_d]
                pg_b: list[np.ndarray | None] = [g0.copy()]
                prev_c = c0.copy()
                d_wall0 = rt_cur_f - (lead_off + rear_ext)
                mc_cur = float(np.clip(d_wall0 / max(ws_cur_f, 1e-4), -1.0, 1.0)) if is_tz else (1.0 - ((lead_off + rear_ext) / rt_cur_f))

                qs, cs, xts, fws, pens, mts = [], [], [], [], [], []
                mech_ss = 0.0
                for ti in range(T_ver):
                    c_cur = compute_com_cpu(ver_env, basis.body_ids, basis.body_masses_norm)
                    vc_cur = (c_cur - prev_c) / dt if ti > 0 else np.zeros(3, dtype=np.float64)
                    prev_c = c_cur.copy()

                    qs.append(ver_env.data.qpos.astype(np.float32).copy())
                    cs.append(c_cur.astype(np.float32).copy())
                    xts.append(xt_b[0].astype(np.float32).copy())

                    xt_obs = xt_b[0] if is_tube else (c_cur - float(np.dot(c_cur, n0)) * n0)
                    mc_obs = mc_cur if is_tube else 0.85
                    ob_np = build_hard_tube_obs_cpu(ver_env, basis, n0, c_cur, vc_cur, xt_obs, vt_v, mc_obs, rt_cur_f, L, v0)
                    act_np = model_ac.act_deterministic(torch.as_tensor(ob_np, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()

                    if is_tube:
                        fw_c, pen_L, m_raw = step_cpu_with_hard_tube_3L(
                            ver_env, act_np, xt_b, vt_v, pg_b, phys_gids, stepper.geom_bids, stepper.robot_bids,
                            stepper.rbounds_np, stepper.kp_np, stepper.kd_np, n0, rt_cur_f, stepper.F0, L,
                        )
                        mc_cur = float(np.clip((m_raw * rt_cur_f) / max(ws_cur_f, 1e-4), -1.0, 1.0)) if is_tz else m_raw
                    else:
                        ver_env.data.xfrc_applied[:] = 0.0
                        ver_env.step(act_np.astype(np.float64))
                        xt_b[0] = xt_b[0] + vt_v * dt
                        fw_c, pen_L, mc_cur = 0.0, 0.0, 0.85

                    fws.append(fw_c)
                    pens.append(pen_L)
                    mts.append(mc_cur)
                    if ti >= T_settle:
                        tau_j = ver_env.data.qfrc_actuator[j_dadr_cpu]
                        qd_j = ver_env.data.qvel[j_dadr_cpu]
                        mech_ss += float(np.sum(np.abs(tau_j) * np.abs(qd_j))) * dt

                qa, ca, xta = np.stack(qs), np.stack(cs), np.stack(xts)
                fwa, pena, mta = np.array(fws, dtype=np.float32), np.array(pens, dtype=np.float32), np.array(mts, dtype=np.float32)
                proj_ss = float(np.dot(ca[-1].astype(np.float64) - ca[T_settle].astype(np.float64), u_d))
                proj_tot = float(np.dot(ca[-1].astype(np.float64) - ca[0].astype(np.float64), u_d))
                v_ss = proj_ss / max(ss_dur, 1e-6)
                mean_fw_ss = float(np.mean(fwa[T_settle:]))
                zw_pct = float(100.0 * np.mean(fwa[T_settle:] <= 1e-4))
                center_pct = float(100.0 * np.mean(mta[T_settle:] >= 0.98)) if is_tz else 0.0
                mean_z_ss = float(np.mean(ca[T_settle:, 2]))
                max_z_ss = float(np.max(ca[T_settle:, 2]))
                cot_p = mech_ss / max(stepper.F0 * max(proj_ss, 0.05), 1e-6)
                tot_dur = T_ver * dt
                v_tot = proj_tot / max(tot_dur, 1e-6)
                v_ratio_req = 0.85 if is_tz else 0.75
                kept_pace = (v_ss >= v_ratio_req * vm) or (is_tz and v_tot >= 0.88 * vm and center_pct >= 50.0)
                feas = bool(mean_fw_ss <= 0.02 and zw_pct >= 95.0 and kept_pace)

                s_tag = (
                    f"PPO_TZ_{sd_name}"
                    if is_tz
                    else (f"PPO_3L_{sd_name}" if args.mode == "hard_tube_3L" else f"PPO_H4_{sd_name}")
                )
                rec = {
                    "update": upd_idx,
                    "seed_name": s_tag,
                    "froude_label": fr_lbl,
                    "target_v_froude": fr_val,
                    "target_v_mps": round(vm, 4),
                    "r_tube_m": round(rt_cur_f, 3),
                    "w_sig_m": round(ws_cur_f, 3),
                    "total_travel_m": round(proj_tot, 3),
                    "steady_v_mps": round(v_ss, 4),
                    "steady_mean_fwall_bw": round(mean_fw_ss, 4),
                    "steady_zero_wall_pct": round(zw_pct, 2),
                    "steady_center_zone_pct": round(center_pct, 2),
                    "max_wall_pen_cm": round(float(np.max(pena) * L * 100.0), 2),
                    "steady_mean_com_z_m": round(mean_z_ss, 3),
                    "steady_max_com_z_m": round(max_z_ss, 3),
                    "passive_mech_cot": round(cot_p, 3),
                    "feasible_self_propelled": feas,
                }
                records.append(rec)
                st_str = (
                    "SELF_PROPELLED"
                    if feas
                    else ("PARTIAL_ASSIST" if (mean_fw_ss <= 0.15 and zw_pct >= 50.0) else "WALL_PUSHED")
                )
                ttl = (
                    f"[Upd{upd_idx:03d} {s_tag} | {fr_lbl}={vm:.2f}m/s | R={rt_cur_f:.1f}m] "
                    f"v_ss={v_ss:.2f}m/s ({proj_tot:.1f}m/{T_ver*dt:.0f}s) | <Fw>={mean_fw_ss:.3f}BW ({zw_pct:.0f}% free) [{st_str}]"
                )
                subt = (
                    f"Two-Zone (R_c={r_center_m:.1f}m, w_sig={ws_cur_f:.1f}m, {center_pct:.0f}% in 0-sig center) | meanZ={mean_z_ss:.2f}m (maxZ={max_z_ss:.2f}m) | CoT={cot_p:.2f}"
                    if is_tz
                    else f"Closed-Loop Neural (<0.25ms CPU) | meanZ={mean_z_ss:.2f}m | CoT={cot_p:.2f}"
                )
                entries.append({
                    "id": len(entries),
                    "qpos": qa, "pt": ca, "tgt": xta,
                    "category": s_tag.lower(),
                    "title": ttl, "subtitle": subt, "steps": len(qa),
                })
                if sp_i in film_indices:
                    film_rows.append(
                        render_hard_tube_3L_filmstrip_row(
                            ver_env.model, qa, ca, xta, fwa, rt_cur_f, u_d, dt, ttl, subt, n_cols=8,
                            r_center_m=(r_center_m if is_tz else None),
                        )
                    )

        ver_env.close()
        npz_name = (
            "ppo_twozone_ratchet_11speeds.npz"
            if is_tz
            else ("ppo_3L_hard_tube_7speeds.npz" if args.mode == "hard_tube_3L" else "ppo_h4_baseline_7speeds.npz")
        )
        save_playable_bundle_atomic(save_dir / npz_name, args.robot, entries)
        render_feasibility_scan_chart(
            records, v0, r_center_m if is_tz else r_tube_m,
            f"GPU-PPO ({args.mode}, Upd {upd_idx:03d})",
            save_dir / "visual_ppo_feasibility_latest.png",
        )
        if film_rows:
            sh = Image.new("RGB", (film_rows[0].width, sum(r.height for r in film_rows)), (12, 15, 20))
            yo = 0
            for r_im in film_rows:
                sh.paste(r_im, (0, yo))
                yo += r_im.height
            sh.save(save_dir / f"visual_ppo_upd{upd_idx:03d}.png")
            sh.save(save_dir / "visual_ppo_filmstrip_latest.png")

        save_checkpoints(upd_idx, records)
        ratchet_summary: dict[str, float] = {}
        if is_tz and n_ratchet > 0:
            vr_np = vt_mag_env[:n_ratchet].detach().cpu().numpy()
            ratchet_summary = {
                "ratchet_v_p10_mps": round(float(np.percentile(vr_np, 10)), 3),
                "ratchet_v_p50_mps": round(float(np.percentile(vr_np, 50)), 3),
                "ratchet_v_p90_mps": round(float(np.percentile(vr_np, 90)), 3),
                "ratchet_v_max_mps": round(float(np.max(vr_np)), 3),
            }
        rep = {
            "mode": args.mode,
            "robot": args.robot,
            "latest_update": upd_idx,
            "total_steps": total_steps,
            "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
            "mu_ground": round(mu_ground, 3),
            "r_center_m": round(r_center_m, 4),
            "ratchet_frontier": ratchet_summary,
            "feasible_self_propelled_count": sum(1 for r in records if r["feasible_self_propelled"]),
            "records": records,
        }
        (save_dir / "PPO_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        feas_spds = [f"{r['froude_label']}({r['steady_v_mps']:.2f}m/s)" for r in records if r["feasible_self_propelled"]]
        log(
            f"=== [{args.mode} EVAL Upd {upd_idx:03d} | {total_steps/1e6:.1f}M steps] "
            f"Self-Propelled={rep['feasible_self_propelled_count']}/{len(records)}: {feas_spds} | ratchet={ratchet_summary} ==="
        )
        model_ac.train()
        return records

    # Warm-initialize obs normalizer on live batch & save immediate Update 0 checkpoint (`Rule 4`)!
    is_tz_mode = args.mode == "twozone_ratchet"
    is_tube_mode = args.mode in ("hard_tube_3L", "twozone_ratchet")
    with torch.no_grad():
        mc0, _ = stepper.compute_twozone_clearance_gpu(w_sig_env) if is_tz_mode else stepper.compute_clearance_gpu()
        ob0 = build_hard_tube_obs_gpu(
            gpu_env, basis, b_ids_gpu, b_mass_gpu, R_b2c_gpu, n0_t,
            prev_com_env, vcom_env, stepper.x_tube_torch, v_tube_env, mc0, r_tube_env, L, v0,
        )
        if start_upd == 1:
            model_ac.update_obs_stats(ob0)
            run_30s_eval_and_save(0)

    gamma, gae_lam, clip_eps = 0.994, 0.95, 0.20
    minibatch_size = 8192
    ppo_epochs = 4

    for upd in range(start_upd, int(args.updates) + 1):
        if _STOP_REQUESTED:
            break
        t_u0 = time.perf_counter()
        fw_rung_acc = torch.zeros(K_speeds, dtype=torch.float32, device=device)
        zw_rung_acc = torch.zeros(K_speeds, dtype=torch.float32, device=device)
        v_rung_acc = torch.zeros(K_speeds, dtype=torch.float32, device=device)

        roll_fw_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_zw_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_mt_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_had_done = torch.zeros(N, dtype=torch.bool, device=device)
        n_ratcheted_up = 0
        n_eased_dn = 0

        with torch.no_grad():
            if is_tube_mode:
                shift_xy = stepper.recenter_horizontal_coordinates_if_far(45.0)
                prev_com_env = prev_com_env - shift_xy

            mc_cur, _ = stepper.compute_twozone_clearance_gpu(w_sig_env) if is_tz_mode else stepper.compute_clearance_gpu()
            for step_i in range(T_roll):
                com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                xt_for_obs = stepper.x_tube_torch if is_tube_mode else (com_now - (com_now * n0_t).sum(dim=-1, keepdim=True) * n0_t)
                mc_for_obs = mc_cur if is_tube_mode else torch.full_like(mc_cur, 0.85)

                obs_t = build_hard_tube_obs_gpu(
                    gpu_env, basis, b_ids_gpu, b_mass_gpu, R_b2c_gpu, n0_t,
                    com_now, vcom_env, xt_for_obs, v_tube_env, mc_for_obs, r_tube_env, L, v0,
                )
                if step_i % 8 == 0:
                    model_ac.update_obs_stats(obs_t)

                act_tanh, act_raw, logp, _, val = model_ac.get_action_and_value(obs_t)
                buf_obs[step_i] = obs_t
                buf_araw[step_i] = act_raw
                buf_logp[step_i] = logp
                buf_val[step_i] = val

                prev_com_env = com_now.clone()
                du_sq = torch.mean((act_tanh - prev_u_env) ** 2, dim=-1)
                prev_u_env = act_tanh.clone()

                if is_tube_mode:
                    bad_env, fw_bw, _, m_raw_after = stepper.step(act_tanh)
                    if is_tz_mode:
                        mc_cur, _ = stepper.compute_twozone_clearance_gpu(w_sig_env)
                        rew = compute_twozone_reward_gpu(mc_cur, fw_bw, du_sq)
                    else:
                        mc_cur = m_raw_after
                        rew = compute_hard_tube_reward_gpu(mc_cur, fw_bw, du_sq)
                    com_next = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    vcom_env = (com_next - prev_com_env) / dt
                    rew = torch.where(bad_env, torch.full_like(rew, -25.0), rew)
                    cohort_timer += 1
                    tout_3L = is_staggered_cohort & (cohort_timer >= cohort_horizon) & (~bad_env)
                    if bool(tout_3L.any()):
                        ob_tr3 = build_hard_tube_obs_gpu(
                            gpu_env, basis, b_ids_gpu, b_mass_gpu, R_b2c_gpu, n0_t,
                            com_next, vcom_env, stepper.x_tube_torch, v_tube_env, mc_cur, r_tube_env, L, v0,
                        )
                        rew = rew.clone()
                        rew[tout_3L] += gamma * model_ac.get_value(ob_tr3[tout_3L])
                    done = bad_env | tout_3L
                else:
                    bad_env = fast_plan_step_unassisted(gpu_env, act_tanh)
                    com_next = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    vcom_env = (com_next - prev_com_env) / dt
                    z_next = ((com_next * n0_t).sum(dim=-1))
                    vcom_h = vcom_env - (vcom_env * n0_t).sum(dim=-1, keepdim=True) * n0_t
                    v_proj = (vcom_h * u_dir_env).sum(dim=-1)
                    v_err = torch.linalg.norm(vcom_h - v_tube_env, dim=-1)
                    r_high = torch.clamp(z_next / max(z_ready, 1e-4), 0.0, 1.20) ** 2
                    r_vel = torch.clamp(v_proj / torch.clamp(vt_mag_env, min=0.05), 0.0, 1.15) * (
                        0.45 + 0.75 * torch.exp(-v_err / (0.25 * vt_mag_env + 0.08 * v0))
                    )
                    ep_len_h4 += 1
                    fell_h4 = z_next < 0.28 * z_ready
                    tout_h4 = ep_len_h4 >= 300
                    failed_h4 = bad_env | fell_h4
                    rew = torch.where(failed_h4, torch.full_like(r_vel, -18.0), 0.40 * r_high * r_vel - 0.010 * du_sq)
                    if bool((tout_h4 & (~failed_h4)).any()):
                        tr_m = tout_h4 & (~failed_h4)
                        xt_tr = com_next - (com_next * n0_t).sum(dim=-1, keepdim=True) * n0_t
                        ob_tr = build_hard_tube_obs_gpu(
                            gpu_env, basis, b_ids_gpu, b_mass_gpu, R_b2c_gpu, n0_t,
                            com_next, vcom_env, xt_tr, v_tube_env, torch.full_like(mc_cur, 0.85), r_tube_env, L, v0,
                        )
                        rew = rew.clone()
                        rew[tr_m] += gamma * model_ac.get_value(ob_tr[tr_m])
                    done = failed_h4 | tout_h4
                    fw_bw = torch.zeros_like(rew)

                buf_rew[step_i] = rew
                buf_done[step_i] = done.float()

                roll_fw_sum += fw_bw
                roll_zw_sum += (fw_bw <= 1e-4).float()
                roll_mt_sum += mc_cur
                roll_had_done = roll_had_done | done

                v_p_now = ((vcom_env - (vcom_env * n0_t).sum(dim=-1, keepdim=True) * n0_t) * u_dir_env).sum(dim=-1)
                if not is_tz_mode:
                    fw_rung_acc += fw_bw.view(K_speeds, -1).mean(dim=1) / float(T_roll)
                    zw_rung_acc += (fw_bw <= 1e-4).float().view(K_speeds, -1).mean(dim=1) / float(T_roll)
                    v_rung_acc += v_p_now.view(K_speeds, -1).mean(dim=1) / float(T_roll)

                if bool(done.any()):
                    d_ids = torch.where(done)[0]
                    c_sp, ud_sp, vt_sp = spawn_worlds(d_ids)
                    prev_com_env[d_ids] = c_sp
                    vcom_env[d_ids] = 0.0
                    u_dir_env[d_ids] = ud_sp
                    v_tube_env[d_ids] = vt_sp
                    prev_u_env[d_ids] = gpu_env.smoothed_action[d_ids]
                    ep_len_h4[d_ids] = 0
                    cohort_timer[d_ids] = 0
                    center_streak[d_ids] = 0
                    battered_streak[d_ids] = 0
                    mc_cur, _ = stepper.compute_twozone_clearance_gpu(w_sig_env) if is_tz_mode else stepper.compute_clearance_gpu()

            # Bootstrap value at end of window `T_roll` BEFORE updating speed ratchet (prevents sandbagging!)
            com_end = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
            xt_end = stepper.x_tube_torch if is_tube_mode else (com_end - (com_end * n0_t).sum(dim=-1, keepdim=True) * n0_t)
            mc_end = mc_cur if is_tube_mode else torch.full_like(mc_cur, 0.85)
            obs_end = build_hard_tube_obs_gpu(
                gpu_env, basis, b_ids_gpu, b_mass_gpu, R_b2c_gpu, n0_t,
                com_end, vcom_env, xt_end, v_tube_env, mc_end, r_tube_env, L, v0,
            )
            next_val = model_ac.get_value(obs_end)

            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            for t in reversed(range(T_roll)):
                nonterm = 1.0 - buf_done[t]
                nv_t = next_val if t == T_roll - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv_t * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lam * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            # Speed-quantile bucket sorting (works for both fixed 7-rung blocks AND continuous speed-ratchet populations!)
            order_v = torch.argsort(vt_mag_env)

            # --- Between-Rollouts Center-Gated Smooth Speed Ratchet (`twozone_ratchet`) ---
            if is_tz_mode:
                roll_fw_mean = roll_fw_sum / float(T_roll)
                roll_zw_frac = roll_zw_sum / float(T_roll)
                roll_mt_mean = roll_mt_sum / float(T_roll)
                elig = is_ratchet_world & (~roll_had_done)

                settled_in_center = elig & (roll_zw_frac >= 0.98) & (roll_fw_mean <= 0.005) & (roll_mt_mean >= 0.88)
                battered_by_wall = elig & (roll_fw_mean > 0.12)

                center_streak = torch.where(settled_in_center, center_streak + 1, torch.where(elig, torch.zeros_like(center_streak), center_streak))
                battered_streak = torch.where(battered_by_wall, battered_streak + 1, torch.where(elig, torch.zeros_like(battered_streak), battered_streak))

                up_mask = is_ratchet_world & (center_streak >= 2)
                dn_mask = is_ratchet_world & (battered_streak >= 2) & (~up_mask)
                n_ratcheted_up = int(up_mask.sum().item())
                n_eased_dn = int(dn_mask.sum().item())

                if n_ratcheted_up > 0:
                    vt_mag_env[up_mask] = torch.clamp(vt_mag_env[up_mask] * 1.035 + 0.008 * v0, max=2.20 * v0)
                    center_streak[up_mask] = 1
                if n_eased_dn > 0:
                    r_old_dn = r_tube_env[dn_mask].clone()
                    vt_mag_env[dn_mask] = torch.clamp(vt_mag_env[dn_mask] * 0.980, min=(1.0 / 32.0) * v0)
                    battered_streak[dn_mask] = 0

                changed = up_mask | dn_mask
                if bool(changed.any()):
                    ws_chg, rt_chg = compute_twozone_tube_geometry(vt_mag_env[changed], r_center_m, L, v0, mu_ground)
                    w_sig_env[changed] = ws_chg
                    r_tube_env[changed] = rt_chg
                    stepper.r_tube_torch[changed] = rt_chg
                    v_tube_env[changed] = vt_mag_env[changed].unsqueeze(-1) * u_dir_env[changed]
                    stepper.v_tube_torch[changed] = v_tube_env[changed]
                    if n_eased_dn > 0:
                        delta_r_dn = (r_tube_env[dn_mask] - r_old_dn).unsqueeze(-1)
                        stepper.x_tube_torch[dn_mask] += delta_r_dn * u_dir_env[dn_mask]

        # Per-speed-quantile advantage normalization & critic variance scaling
        eps_per_rung = int(args.envs_per_speed)
        adv_sorted = adv[:, order_v].view(T_roll, K_speeds, eps_per_rung)
        adv_sorted = (adv_sorted - adv_sorted.mean(dim=(0, 2), keepdim=True)) / (adv_sorted.std(dim=(0, 2), keepdim=True) + 1e-5)
        adv_norm = torch.empty_like(adv)
        adv_norm[:, order_v] = adv_sorted.reshape(T_roll, N)

        ret_sorted = ret[:, order_v].view(T_roll, K_speeds, eps_per_rung)
        v_scale_sorted = (1.0 / (ret_sorted.var(dim=(0, 2), keepdim=True) + 1.0)).expand_as(ret_sorted).reshape(T_roll, N)
        v_weight_mat = torch.empty_like(ret)
        v_weight_mat[:, order_v] = v_scale_sorted
        v_weight = v_weight_mat.reshape(-1)

        # PPO Gradient Updates
        b_obs = buf_obs.reshape(-1, obs_dim)
        b_araw = buf_araw.reshape(-1, act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv_norm.reshape(-1)
        b_ret = ret.reshape(-1)
        b_val = buf_val.reshape(-1)

        tot_batch = b_obs.shape[0]
        for _ in range(ppo_epochs):
            perm = torch.randperm(tot_batch, device=device)
            for mb_s in range(0, tot_batch, minibatch_size):
                idx = perm[mb_s : mb_s + minibatch_size]
                _, _, new_lp, ent, new_v = model_ac.get_action_and_value(b_obs[idx], b_araw[idx])
                ratio = torch.exp(torch.clamp(new_lp - b_logp[idx], -10.0, 10.0))
                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()

                v_clip = b_val[idx] + torch.clamp(new_v - b_val[idx], -clip_eps, clip_eps)
                v_err_sq = torch.max((new_v - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2)
                v_loss = 0.5 * (v_weight[idx] * v_err_sq).mean()
                loss = pg_loss + 0.5 * v_loss - 0.0025 * ent.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model_ac.parameters(), 0.75)
                optimizer.step()

        total_steps += N * T_roll
        if upd % 5 == 0 or upd == 1:
            sps = int((N * T_roll) / max(time.perf_counter() - t_u0, 1e-4))
            if is_tz_mode:
                vr_t = vt_mag_env[:n_ratchet]
                p10 = float(torch.quantile(vr_t, 0.10).item())
                p50 = float(torch.quantile(vr_t, 0.50).item())
                p90 = float(torch.quantile(vr_t, 0.90).item())
                vmax_r = float(vr_t.max().item())
                cen_pct = float(100.0 * ((roll_mt_sum[:n_ratchet] / float(T_roll)) >= 0.95).float().mean().item())
                zw_r_pct = float(100.0 * ((roll_zw_sum[:n_ratchet] / float(T_roll)) >= 0.98).float().mean().item())
                log(
                    f"[twozone_ratchet Upd {upd:03d}/{args.updates} | {total_steps/1e6:5.1f}M | {sps:,} sps] "
                    f"v_ratchet p10/p50/p90/max = {p10:.2f}/{p50:.2f}/{p90:.2f}/{vmax_r:.2f} m/s | "
                    f"0-wall={zw_r_pct:.0f}% | in_center={cen_pct:.0f}% | +up={n_ratcheted_up} -dn={n_eased_dn}"
                )
            else:
                rung_str = " | ".join(
                    f"{DYADIC_FROUDE_7[k][0].split()[0]}:v={v_rung_acc[k].item():.2f},Fw={fw_rung_acc[k].item():.2f}({zw_rung_acc[k].item()*100:.0f}%)"
                    for k in range(K_speeds)
                )
                log(f"[{args.mode} Upd {upd:03d}/{args.updates} | {total_steps/1e6:5.1f}M | {sps:,} sps] {rung_str}")
            save_checkpoints(upd, [])

        if upd % int(args.eval_every) == 0 or upd == int(args.updates) or _STOP_REQUESTED:
            run_30s_eval_and_save(upd)

    cpu_ref.close()


if __name__ == "__main__":
    main()
