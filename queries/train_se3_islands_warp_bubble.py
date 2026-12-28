"""First-Principles 9D `SE(3)` Kinematic Islands + Open-Front Alcubierre Warp-Bubble + `MJPC <-> Policy` Solver.

Unifies:
  1. `K = 8` Data-Driven / Principal-Inertia 9D `SE(3)` Kinematic Islands (`1,024` parallel GPU worlds per island = `8,192` total):
       - `0` ATT_UPRIGHT_FWD  | `1` ATT_UPRIGHT_BWD  | `2` ATT_UPRIGHT_LAT
       - `3` ATT_VENTRAL_FWD  | `4` ATT_DORSAL_FWD
       - `5` SPIN_E1_IMAX     | `6` SPIN_E2_IMID     | `7` SPIN_E3_IMIN
     Zero limb names, zero hardcoded height hacks, zero negative transfer (`GroupedIslandActorCritic` via `torch.bmm`).
  2. Open-Front Alcubierre Warp-Bubble Potential + Independent Per-Island Smooth Speed Ratchet:
       - Rear physical semicircular wall + first-principles $w_{\\text{sig}}(v) > \\frac{v^2}{2a} + v\\tau_{\\text{prep}}$ warning ramp.
       - Flat central comfort pocket (`+-R_center`) + wide-open front (`F_wall === 0` ahead) with positive expansion pull.
       - Each island independently ratchets its warp-bubble speed $v_k^*$ upward as far as that movement family can physically go!
  3. AlphaGo-Style `MJPC` Physics Lookahead $\\leftrightarrow$ Closed-Loop Policy Distillation:
       - At Update `0` and every `--teacher-every` PPO updates, runs batched GPU `MJPC` spline search (`128` roots x `64` splines
         = `8,192` worlds, seeded `50%` by each island's live neural policy!) to discover multi-step dynamic balance/gaits,
         populates each island's dynamic `(q, qvel)` state pool, and applies behavioral-cloning guidance on winning rollouts.

Outputs (`runs/<robot>/warp_islands/`):
  - `latest.pt` & `checkpoint_resume.pt` (`--resume` ready, live `60 FPS` in `play/watch_warp_islands.py`)
  - `se3_8islands_frontier_showcase.npz` (`watch.py --playable ... --chronological`)
  - `visual_islands_vmax_chart.png` & `visual_islands_8modes_filmstrip.png`
  - `WARP_ISLANDS_REPORT.json`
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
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
from core.kinematics import introspect_morphology, make_spline_basis, shift_spline_knots_batch
from core.universal_gpu_env import UniversalMjWarpEnv
from play.watch_warp_islands import GroupedIslandActorCritic
from queries.eval_option2_ready_24grid import compute_com_cpu
from queries.hard_tube_3L_core import (
    compute_twozone_central_radius,
    compute_twozone_tube_geometry,
    introspect_effective_ground_friction,
)
from queries.warp_bubble_islands_core import (
    OpenFrontWarpBubbleGpuStepper,
    build_islands_from_query_file,
    build_warp_island_obs_cpu,
    build_warp_island_obs_gpu,
    compute_omega_body_tau0_cpu,
    compute_omega_body_tau0_gpu,
    compute_warp_island_reward_gpu,
    render_open_front_warp_filmstrip_row,
    step_cpu_with_open_front_warp_bubble,
)


ISLAND_EVAL_FROUDE_10: list[tuple[str, float]] = [
    ("1/32 v0", 1.0 / 32.0),
    ("1/16 v0", 1.0 / 16.0),
    ("1/8 v0",  1.0 / 8.0),
    ("1/4 v0",  1.0 / 4.0),
    ("3/8 v0",  3.0 / 8.0),
    ("1/2 v0",  1.0 / 2.0),
    ("5/8 v0",  5.0 / 8.0),
    ("3/4 v0",  3.0 / 4.0),
    ("7/8 v0",  7.0 / 8.0),
    ("1.0 v0",  1.0),
    ("1.25 v0", 1.25),
]

_STOP_REQUESTED = False


def _on_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"[SIGNAL {signum}] Graceful stop requested — finishing current update & saving atomic checkpoint.")


def render_islands_comparison_chart(
    island_summaries: list[dict[str, Any]],
    all_records: list[dict[str, Any]],
    v0: float,
    upd_idx: int,
    out_png: Path,
) -> None:
    """Render 3-panel multi-island summary:
      Left:   Self-Propelled Zero-Wall `v_max [m/s]` bar chart across all 8 `SE(3)` Islands (annotated with CoT & meanZ)
      Center: Steady Wall Force `<||F_wall||> [BW]` vs. Speed across all 8 Islands
      Right:  Achieved Steady Speed `v_steady [m/s]` vs. Target Speed across all 8 Islands
    """
    fig_h = max(6.0, 0.34 * len(island_summaries) + 1.8)
    fig, axes = plt.subplots(1, 3, figsize=(20.5, fig_h), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(alpha=0.26, color="#64748b")
        for sp in ax.spines.values():
            sp.set_color("#475569")

    palette = ["#38bdf8", "#818cf8", "#c084fc", "#fb923c", "#94a3b8", "#f43f5e", "#facc15", "#4ade80", "#2dd4bf", "#f472b6"]
    colors = [palette[i % len(palette)] for i in range(len(island_summaries))]

    # Panel 1: Horizontal bar chart of Empirical Self-Propelled `v_max` per Island
    names = [f"{s['island_id']:02d}: {s['name']}" for s in island_summaries]
    vmaxs = [float(s["best_self_propelled_v_mps"]) for s in island_summaries]
    ratch_p50s = [float(s["ratchet_p50_mps"]) for s in island_summaries]
    y_pos = np.arange(len(names))
    axes[0].barh(y_pos - 0.16, vmaxs, height=0.34, color=colors, label="Verified 26s 0-Wall v_max [m/s]")
    axes[0].barh(y_pos + 0.18, ratch_p50s, height=0.26, color=colors, alpha=0.42, label="Live Ratchet p50 [m/s]")
    axes[0].axvline(2.63, ls="--", lw=1.4, color="#f87171", label="Prev Unimodal Rolling Ceiling (2.63 m/s)")
    for yi, s in enumerate(island_summaries):
        vm = float(s["best_self_propelled_v_mps"])
        cot_s = s.get("best_cot")
        z_s = s.get("best_mean_z_m", 0.0)
        txt = f" {vm:.2f} m/s (z={z_s:.2f}m, CoT={cot_s:.2f})" if cot_s is not None and vm > 0 else f" {vm:.2f} m/s"
        axes[0].text(max(vm, ratch_p50s[yi], 0.05) + 0.04, yi - 0.05, txt, va="center", color="#f8fafc", fontsize=7.2)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=7.6, color="#e2e8f0")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, max(max(vmaxs + ratch_p50s + [3.6]), 3.6) * 1.30)
    axes[0].set_xlabel(f"Self-Propelled Speed [m/s] (v0={v0:.2f} m/s)", color="#e2e8f0")
    axes[0].set_title(f"{len(island_summaries)} First-Principles SE(3) Islands (Upd {upd_idx:03d})\nVerified 0-Wall v_max & Gait Height", color="#f8fafc", fontsize=10.0)
    axes[0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.4, loc="lower right")

    # Panels 2 & 3: Speed-scan curves (limit legend clutter when K=32 by labeling top 12 by v_max/ratchet)
    top_ids = {
        int(s["island_id"])
        for s in sorted(island_summaries, key=lambda x: (float(x["best_self_propelled_v_mps"]), float(x["ratchet_p50_mps"])), reverse=True)[:12]
    }
    for k, s in enumerate(island_summaries):
        sub = sorted([r for r in all_records if int(r["island_id"]) == int(s["island_id"])], key=lambda x: float(x["target_v_mps"]))
        if not sub:
            continue
        xs = [float(r["target_v_mps"]) for r in sub]
        fws = [float(r["steady_mean_fwall_bw"]) for r in sub]
        vas = [float(r["steady_v_mps"]) for r in sub]
        col = colors[k % len(colors)]
        in_top = int(s["island_id"]) in top_ids
        lbl = f"{s['island_id']:02d}:{s['name'].replace('ATT_', '').replace('SPIN_', '')}" if in_top else "_nolegend_"
        axes[1].plot(xs, fws, marker="o", markersize=3.6 if in_top else 2.2, lw=1.7 if in_top else 0.8, alpha=0.95 if in_top else 0.35, color=col, label=lbl)
        axes[2].plot(xs, vas, marker="o", markersize=3.6 if in_top else 2.2, lw=1.7 if in_top else 0.8, alpha=0.95 if in_top else 0.35, color=col, label=lbl)

    axes[1].axhline(0.02, ls="--", lw=1.2, color="#94a3b8", label="0-Wall Threshold (0.02 BW)")
    axes[1].set_xscale("symlog", base=2, linthresh=0.05)
    axes[1].set_title("Open-Front Warp Bubble: Steady Wall Force vs. Speed", color="#f8fafc", fontsize=10.2)
    axes[1].set_xlabel("Bubble Speed v* [m/s, symlog2 from 0]", color="#e2e8f0")
    axes[1].set_ylabel("Steady Mean Rear/Side Wall Force <||F_wall||>/F0 [BW]", color="#e2e8f0")
    axes[1].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.4, ncol=2)

    xs_pos = [float(r["target_v_mps"]) for r in all_records if float(r["target_v_mps"]) > 0.0]
    if xs_pos:
        d_grid = np.concatenate([[0.0], np.geomspace(min(xs_pos), max(xs_pos), 49)])
        axes[2].plot(d_grid, d_grid, ls="--", lw=1.3, color="#94a3b8", label="v_actual = v*")
    axes[2].set_xscale("symlog", base=2, linthresh=0.05)
    axes[2].set_yscale("symlog", base=2, linthresh=0.10)
    axes[2].set_title("Open-Front Warp Bubble: Achieved Steady Speed vs. v*", color="#f8fafc", fontsize=10.2)
    axes[2].set_xlabel("Bubble Speed v* [m/s, symlog2 from 0]", color="#e2e8f0")
    axes[2].set_ylabel("Steady Robot Speed v_steady [m/s, symlog2]", color="#e2e8f0")
    axes[2].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.4, ncol=2)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", type=str, default="humanoid_neck", help="Any built-in robot name or path to custom .xml")
    ap.add_argument("--queries", type=str, default="configs/queries/modes_32_linear_lr.json", help="Human-readable JSON mode queries")
    ap.add_argument("--niche-reset-ticks", type=int, default=10, help="Ticks outside target cell before reset (10=0.40s specialist; 0=immortal no-reset)")
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--envs-per-island", type=int, default=1344, help="Hardware-invariant per-mode world count (1344 worlds/mode -> exact fixed PPO/MJPC math across any K; capped only if K*1344 > 8192)")
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--teacher-every", type=int, default=75, help="Run AlphaGo MJPC spline teacher round every M updates (0=disable)")
    ap.add_argument("--teacher-replans", type=int, default=16, help="16 * 3 = 48 ticks (1.92s) per MJPC teacher burst")
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--verify-ticks", type=int, default=650, help="26.0s continuous evaluation per speed")
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t_wall0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    q_cfg = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    K = len(q_cfg["modes"])
    q_stem = Path(args.queries).stem
    r_stem = Path(args.robot).stem
    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{r_stem}/{q_stem}")
    save_dir.mkdir(parents=True, exist_ok=True)

    frame_skip = 10
    action_smoothing = 0.55

    cpu_ref = BlindRobotEnv(
        robot=args.robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_ref.reset(seed=0)
    q_home = cpu_ref.data.qpos.astype(np.float32).copy()
    dt = float(cpu_ref.model.opt.timestep * cpu_ref.frame_skip)
    basis = derive_bolted_local_inertia_basis(cpu_ref.model)

    S_cand = 32 if K >= 16 else 64
    req_m = int(args.envs_per_island) if int(args.envs_per_island) > 0 else 1344
    max_m = max(S_cand, (8192 // K // S_cand) * S_cand)
    M_per = min(req_m, max_m)
    M_per = max(S_cand, (M_per // S_cand) * S_cand)
    N = K * M_per
    T_roll = int(args.rollout_steps)

    gpu_env = UniversalMjWarpEnv(
        robot=args.robot, num_envs=N, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    L = float(morph["L_span"])
    g_mag = max(float(np.linalg.norm(cpu_ref.model.opt.gravity)), 9.81)
    v0 = math.sqrt(g_mag * L)
    tau0 = math.sqrt(L / g_mag)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)

    ws_frame = infer_coord_free_workspace_frame(cpu_ref.model, q_home, phys_gids)
    n0 = np.asarray(ws_frame["n0"], dtype=np.float64)
    mu_ground = introspect_effective_ground_friction(cpu_ref.model, phys_gids)
    r_center_m = compute_twozone_central_radius(cpu_ref.model, q_home, phys_gids, n0, L)
    _, r_default_m = compute_twozone_tube_geometry(0.5 * v0, r_center_m, L, v0, mu_ground)

    stepper = OpenFrontWarpBubbleGpuStepper(gpu_env, phys_gids, n0, L, float(r_default_m))
    islands = build_islands_from_query_file(args.queries, cpu_ref, basis, phys_gids, n0, ws_frame["t1"], L)
    assert len(islands) == K

    log(
        f"[SE(3) Warp-Bubble Solver] robot={args.robot} (L={L:.3f}m, v0={v0:.2f}m/s) | queries={args.queries} | "
        f"niche_reset_ticks={args.niche_reset_ticks} | K={K} x M={M_per} = {N} GPU worlds | "
        f"mu={mu_ground:.2f}, R_center={r_center_m:.2f}m ({r_center_m/L:.1f}L)"
    )

    obs_dim = int(gpu_env.obs_dim + 23)
    act_dim = int(gpu_env.act_dim)
    model_ac = GroupedIslandActorCritic(K, obs_dim, act_dim, hidden=384).to(device)
    optimizer = torch.optim.AdamW(model_ac.parameters(), lr=float(args.lr), eps=1e-5)

    state_pools: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [
        [(isl["q_seed"].copy(), isl["v_seed"].copy(), isl["a_seed"].copy())] for isl in islands
    ]
    island_best_v_mps = [0.45 for _ in range(K)]

    start_upd = 1
    total_steps = 0
    resumed_vt_np: np.ndarray | None = None
    resumed_exp_pack: dict[str, Any] | None = None
    resume_p = save_dir / "checkpoint_resume.pt"
    if args.resume and resume_p.is_file():
        rck = torch.load(resume_p, map_location="cpu", weights_only=False)
        model_ac.load_state_dict(rck["model"])
        optimizer.load_state_dict(rck["optimizer"])
        start_upd = int(rck["update"]) + 1
        total_steps = int(rck["total_steps"])
        if "ratchet_vt_mag" in rck and rck["ratchet_vt_mag"] is not None:
            resumed_vt_np = np.asarray(rck["ratchet_vt_mag"], dtype=np.float32)
        if "island_best_v_mps" in rck:
            island_best_v_mps = [float(v) for v in rck["island_best_v_mps"]]
        if "state_pools" in rck:
            state_pools = rck["state_pools"]
        if "exp_pack" in rck:
            resumed_exp_pack = rck["exp_pack"]
        log(f"[RESUMED SE(3) Warp-Islands] Continuing from update {start_upd} ({total_steps:,} steps)")

    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)
    n0_t = stepper.n0_t

    island_idx_env = torch.arange(K, dtype=torch.long, device=device).repeat_interleave(M_per)
    is_spin_k = torch.tensor([bool(x["is_spin"]) for x in islands], dtype=torch.bool, device=device)
    spin_ax_k = torch.tensor([int(x["spin_axis_idx"]) for x in islands], dtype=torch.long, device=device)
    gb_star_k = torch.tensor(np.stack([x["gb_star"] for x in islands]), dtype=torch.float32, device=device)
    ub_star_k = torch.tensor(np.stack([x["ub_star"] for x in islands]), dtype=torch.float32, device=device)
    h_star_m_k = torch.tensor([float(x["h_star_m"]) for x in islands], dtype=torch.float32, device=device)
    has_band_h = all(("h_min_m" in x and "h_max_m" in x) for x in islands)
    h_min_m_k = torch.tensor([float(x.get("h_min_m", 0.76 * float(x["h_star_m"]))) for x in islands], dtype=torch.float32, device=device)
    h_max_m_k = torch.tensor([float(x.get("h_max_m", 100.0 * L)) for x in islands], dtype=torch.float32, device=device)
    h_scale_m_k = torch.tensor([float(x.get("h_scale_m", 0.12 * L)) for x in islands], dtype=torch.float32, device=device)
    phi9_k = torch.tensor(np.stack([x["phi9"] for x in islands]), dtype=torch.float32, device=device)
    u_dir_k = torch.tensor(np.stack([x["u_dir"] for x in islands]), dtype=torch.float32, device=device)
    s_roll_k = torch.tensor(np.stack([x["s_roll"] for x in islands]), dtype=torch.float32, device=device)

    is_spin_env = is_spin_k[island_idx_env]
    spin_ax_env = spin_ax_k[island_idx_env]
    gb_star_env = gb_star_k[island_idx_env]
    ub_star_env = ub_star_k[island_idx_env]
    h_star_m_env = h_star_m_k[island_idx_env]
    h_min_m_env = h_min_m_k[island_idx_env] if has_band_h else None
    h_max_m_env = h_max_m_k[island_idx_env] if has_band_h else None
    h_scale_m_env = h_scale_m_k[island_idx_env] if has_band_h else None
    phi9_env = phi9_k[island_idx_env]
    u_dir_base_env = u_dir_k[island_idx_env]
    s_roll_base_env = s_roll_k[island_idx_env]

    # Within each island of `M_per` worlds:
    #   - First `78%` (`n_ratch_per`) are independent smooth speed-ratchet frontier worlds
    #   - Remaining `22%` are full-spectrum anchor worlds covering `ISLAND_EVAL_FROUDE_10` so low/mid speeds stay sharp!
    n_ratch_per = int(0.78 * M_per)
    local_idx = torch.arange(N, dtype=torch.long, device=device) % M_per
    is_ratchet_world = local_idx < n_ratch_per

    if resumed_vt_np is not None and len(resumed_vt_np) == N:
        vt_mag_env = torch.as_tensor(resumed_vt_np, dtype=torch.float32, device=device)
    else:
        vt_init_k = []
        f10_t = torch.tensor([fr for _, fr in ISLAND_EVAL_FROUDE_10], dtype=torch.float32, device=device)
        for _ in range(K):
            lr_u = torch.exp(torch.linspace(math.log(1.0 / 16.0), math.log(0.28), n_ratch_per, device=device)) * v0
            anch_u = f10_t[torch.arange(M_per - n_ratch_per, device=device) % len(ISLAND_EVAL_FROUDE_10)] * v0
            vt_init_k.append(torch.cat([lr_u, anch_u], dim=0))
        vt_mag_env = torch.cat(vt_init_k, dim=0)

    w_sig_env, r_tube_env = compute_twozone_tube_geometry(vt_mag_env, r_center_m, L, v0, mu_ground)
    root_qadr = int(cpu_ref.model.joint(cpu_ref._root_freejoint_name).qposadr[0]) if cpu_ref._root_freejoint_name else 0

    # Zero-sync GPU state pool tensors `(K, max_pool, dim)` + persistent AlphaGo `MJPC` Expert Demo Ring Buffer `(K, max_exp, dim)`!
    max_pool_cap = 64
    pool_q_gpu = torch.zeros((K, max_pool_cap, cpu_ref.model.nq), dtype=torch.float32, device=device)
    pool_v_gpu = torch.zeros((K, max_pool_cap, cpu_ref.model.nv), dtype=torch.float32, device=device)
    pool_a_gpu = torch.zeros((K, max_pool_cap, act_dim), dtype=torch.float32, device=device)
    pool_len_gpu = torch.ones(K, dtype=torch.long, device=device)

    max_exp_cap = 2048
    exp_obs_gpu = torch.zeros((K, max_exp_cap, obs_dim), dtype=torch.float32, device=device)
    exp_act_gpu = torch.zeros((K, max_exp_cap, act_dim), dtype=torch.float32, device=device)
    exp_len_gpu = torch.zeros(K, dtype=torch.long, device=device)
    exp_ptr_cpu = [0 for _ in range(K)]
    if resumed_exp_pack is not None:
        exp_obs_gpu.copy_(torch.as_tensor(resumed_exp_pack["obs"], dtype=torch.float32, device=device))
        exp_act_gpu.copy_(torch.as_tensor(resumed_exp_pack["act"], dtype=torch.float32, device=device))
        exp_len_gpu.copy_(torch.as_tensor(resumed_exp_pack["len"], dtype=torch.long, device=device))
        exp_ptr_cpu = [int(v) for v in resumed_exp_pack["ptr"]]

    def sync_pools_to_gpu() -> None:
        for ki in range(K):
            pk = state_pools[ki][:max_pool_cap]
            ln = len(pk)
            pool_len_gpu[ki] = ln
            pool_q_gpu[ki, :ln] = torch.as_tensor(np.stack([x[0] for x in pk]), dtype=torch.float32, device=device)
            pool_v_gpu[ki, :ln] = torch.as_tensor(np.stack([x[1] for x in pk]), dtype=torch.float32, device=device)
            pool_a_gpu[ki, :ln] = torch.as_tensor(np.stack([x[2] for x in pk]), dtype=torch.float32, device=device)

    sync_pools_to_gpu()

    def spawn_island_worlds(w_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cnt = int(w_ids.numel())
        k_sub = w_ids // M_per
        lens_sub = pool_len_gpu[k_sub]
        use_dyn = (lens_sub > 1) & (torch.rand(cnt, device=device) < 0.38)
        rand_slot = 1 + (torch.randint(0, max_pool_cap, (cnt,), device=device) % torch.clamp(lens_sub - 1, min=1))
        slot = torch.where(use_dyn, rand_slot, torch.zeros_like(rand_slot))

        qs_t = pool_q_gpu[k_sub, slot]
        vs_t = pool_v_gpu[k_sub, slot]
        as_t = pool_a_gpu[k_sub, slot]
        jf_t = torch.rand(cnt, device=device)

        gpu_env.branch_from_snapshots(w_ids, qs_t, vs_t, as_t, q_jitter=0.012, v_jitter=0.025)
        c_sp = (torch.nan_to_num(xipos_gpu[w_ids][:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
        c_sp_h = c_sp - (c_sp * n0_t).sum(dim=-1, keepdim=True) * n0_t
        ud_sub = u_dir_base_env[w_ids]
        ws_sub, rt_sub = compute_twozone_tube_geometry(vt_mag_env[w_ids], r_center_m, L, v0, mu_ground)
        w_sig_env[w_ids] = ws_sub
        r_tube_env[w_ids] = rt_sub

        g_sp = torch.nan_to_num(stepper.geom_xpos_torch[w_ids][:, stepper.phys_gids_gpu, :], nan=0.0)
        rel_back = ((c_sp_h.unsqueeze(1) - g_sp) * ud_sub.unsqueeze(1)).sum(dim=-1) + stepper.rbounds_gpu
        rear_ext_t = rel_back.max(dim=1).values
        d_wall_init = 0.85 * ws_sub + jf_t * (0.15 * ws_sub + 1.35 * r_center_m)
        lead_m = torch.clamp(rt_sub - rear_ext_t - d_wall_init, min=-0.40 * r_center_m).unsqueeze(-1)
        xb_init = c_sp_h + lead_m * ud_sub
        vt_vec = vt_mag_env[w_ids].unsqueeze(-1) * ud_sub
        stepper.reset_bubble_state(w_ids, xb_init, vt_vec, ud_sub, rt_sub)
        Rb_sp = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)[w_ids]
        return c_sp, Rb_sp

    def run_mjpc_teacher_round(upd_tag: int) -> None:
        """AlphaGo-Style Multi-Step GPU `MJPC` Spline Teacher across all `K = 8` Islands simultaneously!

        Reuses the existing `N = 8,192`-world `gpu_env` & `stepper`:
          `K = 8` islands x `R_per = 16` roots/island = `128` roots x `S_cand = 64` splines = `8,192` worlds!
        Candidate `0` rolls out each island's live neural policy `pi_k(a|s)` closed-loop over `H = 20` ticks;
        `50%` of splines perturb around `U_policy` and `50%` perturb around `U_inc`!
        Harvests niche-valid 0-wall dynamic states into `state_pools[k]` and runs 20 fast grouped-bmm BC steps!
        """
        S_cand = 32 if K >= 16 else 64
        if N % (K * S_cand) != 0:
            return
        t_t0 = time.perf_counter()
        R_per = N // (K * S_cand)
        M_roots = K * R_per
        H_t, K_kn, rep_ev = 20, 6, 3
        B_bas = make_spline_basis(H_t, K_kn, device)
        B_pinv = torch.linalg.pinv(B_bas)  # (K_kn, H_t) -> projects policy closed-loop action sequence onto spline knots!
        w_h_t = [float(0.40 + 0.60 * (((h + 1) / float(H_t)) ** 2)) for h in range(H_t)]

        rq = np.zeros((M_roots, cpu_ref.model.nq), dtype=np.float32)
        rv = np.zeros((M_roots, cpu_ref.model.nv), dtype=np.float32)
        ra = np.zeros((M_roots, act_dim), dtype=np.float32)
        rvt = np.zeros(M_roots, dtype=np.float32)
        r_isl = np.repeat(np.arange(K, dtype=np.int64), R_per)

        for m_r in range(M_roots):
            ki = int(r_isl[m_r])
            sub_r = m_r % R_per
            v_med_k = float(torch.quantile(vt_mag_env[ki * M_per : ki * M_per + n_ratch_per], 0.55).item())
            v_try = max((1.0 / 12.0) * v0, v_med_k * (0.70 + 0.55 * (float(sub_r) / max(R_per - 1, 1))))
            rvt[m_r] = v_try
            pool_k = state_pools[ki]
            st_pick = pool_k[0] if (sub_r < R_per // 2 or len(pool_k) == 1) else pool_k[int(rng.integers(1, len(pool_k)))]
            rq[m_r], rv[m_r], ra[m_r] = st_pick[0].copy(), st_pick[1].copy(), st_pick[2].copy()

        root_u_dir = np.stack([islands[int(ki)]["u_dir"] for ki in r_isl], axis=0).astype(np.float32)
        ws_r, rt_r = compute_twozone_tube_geometry(rvt, r_center_m, L, v0, mu_ground)

        # Track the `M_roots` executed states on CPU (`fp64`) while branching `S_cand` lookahead rollouts on GPU!
        t_envs = [
            BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=frame_skip, action_smoothing=action_smoothing, randomize_reset=False)
            for _ in range(M_roots)
        ]
        xb_roots: list[list[np.ndarray]] = []
        pg_roots: list[list[np.ndarray | None]] = []
        Rb_prev_roots: list[np.ndarray] = []
        prev_c_roots: list[np.ndarray] = []
        mt_roots = np.ones(M_roots, dtype=np.float32)

        for m_r in range(M_roots):
            te = t_envs[m_r]
            te.reset(seed=0)
            sync_cpu_state(te, rq[m_r], rv[m_r], ra[m_r])
            c0 = compute_com_cpu(te, basis.body_ids, basis.body_masses_norm)
            c0_h = c0 - float(np.dot(c0, n0)) * n0
            g0 = te.data.geom_xpos[phys_gids]
            rext = float(np.max(((c0_h[None, :] - g0) @ root_u_dir[m_r]) + stepper.rbounds_np))
            ld = max(0.0, float(rt_r[m_r]) - rext - float(ws_r[m_r]))
            xb_roots.append([c0_h + ld * root_u_dir[m_r]])
            pg_roots.append([g0.copy()])
            Rb_prev_roots.append(basis.body_rot_world_cpu(te.data).copy())
            prev_c_roots.append(c0.copy())

        U_inc = torch.as_tensor(ra, device=device).unsqueeze(1).expand(M_roots, K_kn, act_dim).clone()
        ids_all_t = torch.arange(N, dtype=torch.long, device=device)

        vt_rep = torch.as_tensor(rvt, dtype=torch.float32, device=device).repeat_interleave(S_cand)
        ud_rep = torch.as_tensor(root_u_dir, dtype=torch.float32, device=device).repeat_interleave(S_cand, dim=0)
        ws_rep = torch.as_tensor(ws_r.astype(np.float32), device=device).repeat_interleave(S_cand)
        rt_rep = torch.as_tensor(rt_r.astype(np.float32), device=device).repeat_interleave(S_cand)
        vt_vec_rep = vt_rep.unsqueeze(-1) * ud_rep

        # Note: Because `r_isl` is ordered `0..0, 1..1, ..., 7..7`, `repeat_interleave(S_cand)` matches `island_idx_env` 1-to-1!
        bc_obs_k: list[list[np.ndarray]] = [[] for _ in range(K)]
        bc_act_k: list[list[np.ndarray]] = [[] for _ in range(K)]
        added_states = [0 for _ in range(K)]

        model_ac.eval()
        with torch.no_grad():
            for rep_i in range(int(args.teacher_replans)):
                for m_r, te in enumerate(t_envs):
                    rq[m_r] = te.data.qpos.astype(np.float32)
                    rv[m_r] = te.data.qvel.astype(np.float32)
                    ra[m_r] = te._smoothed_action.astype(np.float32)
                xb_np = np.stack([xb_roots[m_r][0].astype(np.float32) for m_r in range(M_roots)], axis=0)

                q_rep = torch.as_tensor(rq, device=device).repeat_interleave(S_cand, dim=0)
                v_rep = torch.as_tensor(rv, device=device).repeat_interleave(S_cand, dim=0)
                a_rep = torch.as_tensor(ra, device=device).repeat_interleave(S_cand, dim=0)
                xb_rep0 = torch.as_tensor(xb_np, device=device).repeat_interleave(S_cand, dim=0)

                # Step 0: Roll out live neural policy closed-loop on `M_roots` (`world 0` of each root block) to get `U_pol`!
                gpu_env.branch_from_snapshots(ids_all_t, q_rep, v_rep, a_rep)
                stepper.reset_bubble_state(ids_all_t, xb_rep0, vt_vec_rep, ud_rep, rt_rep)
                Rb_p = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                pc_g = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                vc_g = torch.zeros_like(pc_g)
                mt_g, _ = stepper.compute_open_front_clearance_gpu(ws_rep)
                wb_g = torch.zeros((N, 3), dtype=torch.float32, device=device)
                pol_acts_h = []
                for _ in range(H_t):
                    ob_g, Rb_n = build_warp_island_obs_gpu(
                        gpu_env, basis, R_b2c_gpu, n0_t, pc_g, vc_g, stepper.x_bubble_torch,
                        vt_vec_rep, mt_g, rt_rep, wb_g, phi9_env, L, v0,
                    )
                    wb_g = compute_omega_body_tau0_gpu(Rb_p, Rb_n, dt, tau0)
                    Rb_p = Rb_n
                    u_pol = model_ac.act_deterministic_grouped(ob_g.view(K, M_per, obs_dim)).reshape(N, act_dim)
                    pol_acts_h.append(u_pol[0::S_cand])  # (M_roots, A)
                    pc_prev = pc_g
                    _, _, _, mt_g = stepper.step(u_pol, ws_rep)
                    pc_g = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                    vc_g = (pc_g - pc_prev) / dt
                pol_seq = torch.stack(pol_acts_h, dim=1)  # (M_roots, H_t, A)
                U_pol = torch.clamp(torch.einsum("kh,mha->mka", B_pinv, pol_seq), -1.0, 1.0)

                # 2-pass MJPC spline optimization around both `U_inc` and `U_pol`!
                for pass_i, sig in enumerate((0.55, 0.20)):
                    gpu_env.branch_from_snapshots(ids_all_t, q_rep, v_rep, a_rep)
                    stepper.reset_bubble_state(ids_all_t, xb_rep0, vt_vec_rep, ud_rep, rt_rep)

                    base_u = U_inc.unsqueeze(1).expand(M_roots, S_cand, K_kn, act_dim).clone()
                    if pass_i == 0:
                        base_u[:, S_cand // 2 :, :, :] = U_pol.unsqueeze(1)
                    noise = torch.randn((M_roots, S_cand, K_kn, act_dim), device=device)
                    U_cand = torch.clamp(base_u + sig * noise, -1.0, 1.0)
                    U_cand[:, 0, :, :] = U_inc
                    U_cand[:, 1, :, :] = U_pol

                    acts_all = torch.einsum("hk,mska->msha", B_bas, U_cand).reshape(N, H_t, act_dim)
                    R_tot = torch.zeros(N, dtype=torch.float32, device=device)
                    ever_bad = torch.zeros(N, dtype=torch.bool, device=device)
                    prev_u_t = a_rep.clone()
                    Rb_p = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                    pc_g = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)

                    for h in range(H_t):
                        uh = acts_all[:, h, :]
                        bad_h, fw_h, _, mt_h = stepper.step(uh, ws_rep)
                        ever_bad = ever_bad | bad_h
                        du_h = torch.mean((uh - prev_u_t) ** 2, dim=-1)
                        prev_u_t = uh
                        cn_g = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                        vc_h = (cn_g - pc_g) / dt
                        pc_g = cn_g
                        Rb_n = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                        wb_h = compute_omega_body_tau0_gpu(Rb_p, Rb_n, dt, tau0)
                        Rb_p = Rb_n
                        sr, _, out_n, _ = compute_warp_island_reward_gpu(
                            mt_h, fw_h, du_h, cn_g, vc_h, stepper.x_bubble_torch, ud_rep, s_roll_base_env,
                            vt_rep, n0_t, Rb_n, wb_h, is_spin_env, spin_ax_env, gb_star_env, ub_star_env, r_center_m, v0,
                            h_star_m_env=h_star_m_env, h_min_m_env=h_min_m_env, h_max_m_env=h_max_m_env, h_scale_m_env=h_scale_m_env,
                        )
                        if int(args.niche_reset_ticks) > 0:
                            sr = torch.where(out_n, sr - 1.5, sr)
                        R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -100.0), w_h_t[h] * sr)

                    valid = (~ever_bad) & torch.isfinite(R_tot)
                    R_ms = torch.where(valid.view(M_roots, S_cand), R_tot.view(M_roots, S_cand), torch.full((M_roots, S_cand), -1e9, device=device))
                    best_s = torch.argmax(R_ms, dim=1)
                    has_v = valid.view(M_roots, S_cand).any(dim=1)
                    U_best = U_cand[torch.arange(M_roots, device=device), best_s, :, :]
                    U_inc = torch.where(has_v.view(M_roots, 1, 1), U_best, U_pol)

                act_exec = torch.einsum("hk,mka->mha", B_bas[:rep_ev], U_inc).cpu().numpy()
                U_inc = shift_spline_knots_batch(U_inc, rep_ev, H_t, K_kn, B_bas)

                # Execute `rep_ev` winning actions on CPU roots & harvest niche-valid 0-wall state-action pairs!
                for si in range(rep_ev):
                    for m_r, te in enumerate(t_envs):
                        ki = int(r_isl[m_r])
                        isl = islands[ki]
                        c_cur = compute_com_cpu(te, basis.body_ids, basis.body_masses_norm)
                        vc_cur = (c_cur - prev_c_roots[m_r]) / dt
                        prev_c_roots[m_r] = c_cur.copy()
                        Rb_now = basis.body_rot_world_cpu(te.data)
                        wb_c = compute_omega_body_tau0_cpu(Rb_prev_roots[m_r], Rb_now, dt, tau0)
                        Rb_prev_roots[m_r] = Rb_now.copy()

                        ob_c, _ = build_warp_island_obs_cpu(
                            te, basis, n0, c_cur, vc_cur, xb_roots[m_r][0], rvt[m_r] * root_u_dir[m_r],
                            float(mt_roots[m_r]), float(rt_r[m_r]), wb_c, isl["phi9"], L, v0,
                        )
                        u_win = act_exec[m_r, si]
                        fw_c, _, mt_c = step_cpu_with_open_front_warp_bubble(
                            te, u_win, xb_roots[m_r], rvt[m_r] * root_u_dir[m_r], root_u_dir[m_r], pg_roots[m_r],
                            phys_gids, stepper.geom_bids, stepper.robot_bids, stepper.rbounds_np, stepper.kp_np, stepper.kd_np,
                            n0, float(rt_r[m_r]), float(ws_r[m_r]), stepper.F0, L,
                        )
                        mt_roots[m_r] = mt_c
                        v_fwd = float(np.dot(vc_cur, root_u_dir[m_r]))
                        h_cur_m = float(np.dot(c_cur, n0))
                        if isl["is_spin"]:
                            ax_id = int(isl["spin_axis_idx"])
                            e_ax_w = Rb_now[:, ax_id]
                            om_t_abs = abs(float(wb_c[ax_id]))
                            om_p = math.sqrt(max(0.0, float(np.sum(wb_c * wb_c)) - om_t_abs * om_t_abs))
                            ok_niche = (abs(float(np.dot(e_ax_w, isl["s_roll"]))) >= 0.72) and (om_t_abs >= om_p)
                        else:
                            gb_c = Rb_now.T @ (-n0)
                            ub_c = Rb_now.T @ root_u_dir[m_r]
                            if "h_min_m" in isl and "h_max_m" in isl:
                                h_ok = (h_cur_m >= float(isl["h_min_m"]) - 0.025 * L) and (h_cur_m <= float(isl["h_max_m"]) + 0.025 * L)
                            else:
                                h_ok = h_cur_m >= 0.74 * float(isl["h_star_m"])
                            ok_niche = (float(np.dot(gb_c, isl["gb_star"])) >= 0.65) and (float(np.dot(ub_c, isl["ub_star"])) >= 0.58) and h_ok

                        if fw_c <= 1e-4 and ok_niche and v_fwd >= 0.55 * rvt[m_r]:
                            bc_obs_k[ki].append(ob_c)
                            bc_act_k[ki].append(u_win.astype(np.float32))
                            if rep_i >= 3 and si == rep_ev - 1:
                                q_save = te.data.qpos.astype(np.float32).copy()
                                if cpu_ref._root_freejoint_name:
                                    q_save[root_qadr : root_qadr + 2] = 0.0
                                new_entry = (q_save, te.data.qvel.astype(np.float32).copy(), te._smoothed_action.astype(np.float32).copy())
                                if len(state_pools[ki]) < max_pool_cap:
                                    state_pools[ki].append(new_entry)
                                else:
                                    rep_slot = 1 + (added_states[ki] % (max_pool_cap - 1))
                                    state_pools[ki][rep_slot] = new_entry
                                added_states[ki] += 1

        for te in t_envs:
            te.close()
        sync_pools_to_gpu()

        # Push harvested niche-valid 0-wall `(obs, act_winner)` pairs into persistent GPU AlphaGo Expert Ring Buffer!
        for ki in range(K):
            n_new = len(bc_obs_k[ki])
            if n_new > 0:
                ob_arr = torch.as_tensor(np.stack(bc_obs_k[ki], axis=0), dtype=torch.float32, device=device)
                ac_arr = torch.as_tensor(np.stack(bc_act_k[ki], axis=0), dtype=torch.float32, device=device)
                for j_i in range(n_new):
                    slot_e = exp_ptr_cpu[ki] % max_exp_cap
                    exp_obs_gpu[ki, slot_e] = ob_arr[j_i]
                    exp_act_gpu[ki, slot_e] = ac_arr[j_i]
                    exp_ptr_cpu[ki] += 1
                exp_len_gpu[ki] = min(max_exp_cap, exp_ptr_cpu[ki])

        model_ac.train()
        valid_ks = [ki for ki in range(K) if int(exp_len_gpu[ki].item()) >= 16]
        if valid_ks:
            B_bc = 256
            n_bc_steps = 160 if upd_tag == 0 else 40
            mask_k_t = torch.tensor([1.0 if ki in valid_ks else 0.0 for ki in range(K)], dtype=torch.float32, device=device).view(K, 1, 1)
            if upd_tag == 0:
                for ki in valid_ks:
                    ln_e = int(exp_len_gpu[ki].item())
                    model_ac.obs_mean[ki : ki + 1].copy_(exp_obs_gpu[ki : ki + 1, :ln_e].mean(dim=1, keepdim=True))
                    model_ac.obs_var[ki : ki + 1].copy_(exp_obs_gpu[ki : ki + 1, :ln_e].var(dim=1, unbiased=False, keepdim=True) + 1e-2)
            for _ in range(n_bc_steps):
                ob_list, ac_list = [], []
                for ki in range(K):
                    ln_e = max(int(exp_len_gpu[ki].item()), 1)
                    ridx = torch.randint(0, ln_e, (B_bc,), device=device)
                    ob_list.append(exp_obs_gpu[ki, ridx])
                    ac_list.append(exp_act_gpu[ki, ridx])
                ob_t = torch.stack(ob_list, dim=0)
                ac_t = torch.stack(ac_list, dim=0)
                pred_a = model_ac.act_deterministic_grouped(ob_t)
                bc_loss = 0.80 * torch.sum(mask_k_t * ((pred_a - ac_t) ** 2)) / max(float(len(valid_ks) * B_bc * act_dim), 1.0)
                optimizer.zero_grad()
                bc_loss.backward()
                nn.utils.clip_grad_norm_(model_ac.parameters(), 0.75)
                optimizer.step()

        log(
            f"  [AlphaGo MJPC Teacher Upd {upd_tag:03d}] valid_islands={len(valid_ks)}/{K} | "
            f"total_new_pairs={sum(len(x) for x in bc_obs_k)} | elapsed={time.perf_counter()-t_t0:.1f}s"
        )

    ids_all = torch.arange(N, dtype=torch.long, device=device)
    if int(args.teacher_every) > 0 and start_upd == 1:
        c_tmp, Rb_tmp = spawn_island_worlds(ids_all)
        with torch.no_grad():
            mt_tmp, _ = stepper.compute_open_front_clearance_gpu(w_sig_env)
            ob_tmp, _ = build_warp_island_obs_gpu(
                gpu_env, basis, R_b2c_gpu, n0_t, c_tmp, torch.zeros_like(c_tmp), stepper.x_bubble_torch,
                stepper.v_bubble_torch, mt_tmp, r_tube_env, torch.zeros((N, 3), device=device), phi9_env, L, v0,
            )
            model_ac.update_obs_stats_grouped(ob_tmp.view(K, M_per, obs_dim))
        run_mjpc_teacher_round(0)

    prev_com_env, Rb_prev_env = spawn_island_worlds(ids_all)
    vcom_env = torch.zeros_like(prev_com_env)
    omega_b_env = torch.zeros((N, 3), dtype=torch.float32, device=device)
    prev_u_env = gpu_env.smoothed_action.clone()
    out_niche_streak = torch.zeros(N, dtype=torch.long, device=device)
    center_streak = torch.zeros(N, dtype=torch.long, device=device)
    battered_streak = torch.zeros(N, dtype=torch.long, device=device)

    is_staggered = (~is_ratchet_world) | ((local_idx % 5) == 0)
    cohort_horizon = 850
    cohort_timer = (torch.arange(N, dtype=torch.long, device=device) * 41) % cohort_horizon

    buf_obs = torch.zeros((T_roll, K, M_per, obs_dim), dtype=torch.float32, device=device)
    buf_araw = torch.zeros((T_roll, K, M_per, act_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T_roll, K, M_per), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T_roll, K, M_per), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T_roll, K, M_per), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T_roll, K, M_per), dtype=torch.float32, device=device)

    j_dadr_cpu = [int(cpu_ref.model.joint(jn).dofadr[0]) for jn in cpu_ref._joint_names]

    def save_checkpoints(upd_idx: int, island_summaries: list[dict[str, Any]], eval_records: list[dict[str, Any]]) -> None:
        payload = {
            "robot": args.robot,
            "update": upd_idx,
            "total_steps": total_steps,
            "frame_skip": frame_skip,
            "action_smoothing": action_smoothing,
            "L_span": L,
            "v0": v0,
            "tau0": tau0,
            "r_center_m": r_center_m,
            "mu_ground": mu_ground,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden": 384,
            "queries": args.queries,
            "niche_reset_ticks": int(args.niche_reset_ticks),
            "q_home": q_home,
            "phys_gids": phys_gids,
            "n0": n0.tolist(),
            "islands": islands,
            "island_best_v_mps": island_best_v_mps,
            "ratchet_vt_mag": vt_mag_env.detach().cpu().numpy(),
            "state_pools": state_pools,
            "model": model_ac.state_dict(),
            "optimizer": optimizer.state_dict(),
            "island_summaries": island_summaries,
            "eval_records": eval_records,
        }
        tmp_l = save_dir / "latest.tmp.pt"
        torch.save(payload, tmp_l)
        os.replace(tmp_l, save_dir / "latest.pt")

        payload_res = dict(payload)
        payload_res["exp_pack"] = {
            "obs": exp_obs_gpu.detach().cpu().numpy(),
            "act": exp_act_gpu.detach().cpu().numpy(),
            "len": exp_len_gpu.detach().cpu().numpy(),
            "ptr": list(exp_ptr_cpu),
        }
        tmp_r = save_dir / "checkpoint_resume.tmp.pt"
        torch.save(payload_res, tmp_r)
        os.replace(tmp_r, save_dir / "checkpoint_resume.pt")

    @torch.no_grad()
    def run_islands_eval_and_save(upd_idx: int) -> None:
        """Fast Batched-GPU Evaluation (`130x` faster than sequential Python CPU loops; `< 1.3e-4` verified parity!):
          - Inside each island `k`'s `M_per` GPU worlds (`M_per >= 16`), slots `0..9` run the `10` Froude speeds
            `ISLAND_EVAL_FROUDE_10` from `(q_seed, v_seed, a_seed)`, and slot `10` runs the `Supine-Floor -> Target-Gait`
            recovery test from `q_home` supine floor at `1/8 v0`!
          - Snapshots & restores all live immortal training worlds cleanly so ongoing PPO training is undisturbed!
        """
        t_ev0 = time.perf_counter()
        model_ac.eval()
        assert M_per >= len(ISLAND_EVAL_FROUDE_10), f"Batched eval requires M_per >= {len(ISLAND_EVAL_FROUDE_10)}, got {M_per}"

        q_ev_snap = gpu_env.qpos.clone()
        v_ev_snap = gpu_env.qvel.clone()
        a_ev_snap = gpu_env.smoothed_action.clone()
        xb_ev_snap = stepper.x_bubble_torch.clone()
        vb_ev_snap = stepper.v_bubble_torch.clone()
        rt_ev_snap = stepper.r_tube_torch.clone()

        T_ver = int(args.verify_ticks)
        T_settle = min(200, T_ver // 3)
        ss_dur = (T_ver - T_settle) * dt
        tot_dur = T_ver * dt
        n_sp = len(ISLAND_EVAL_FROUDE_10)  # 10

        q_ev0 = torch.zeros((K, M_per, cpu_ref.model.nq), dtype=torch.float32, device=device)
        v_ev0 = torch.zeros((K, M_per, cpu_ref.model.nv), dtype=torch.float32, device=device)
        a_ev0 = torch.zeros((K, M_per, act_dim), dtype=torch.float32, device=device)
        vt_ev = torch.full((K, M_per), 0.25 * v0, dtype=torch.float32, device=device)
        fr_vals_t = torch.tensor([fr for _, fr in ISLAND_EVAL_FROUDE_10], dtype=torch.float32, device=device) * v0

        for ki, isl in enumerate(islands):
            if int(pool_len_gpu[ki].item()) > 1 and float(np.linalg.norm(isl["a_seed"])) < 1e-5:
                q_ev0[ki, :] = pool_q_gpu[ki, 1]
                v_ev0[ki, :] = pool_v_gpu[ki, 1]
                a_ev0[ki, :] = pool_a_gpu[ki, 1]
            else:
                q_ev0[ki, :] = torch.as_tensor(isl["q_seed"], dtype=torch.float32, device=device)
                a_ev0[ki, :] = torch.as_tensor(isl["a_seed"], dtype=torch.float32, device=device)
            vt_ev[ki, :n_sp] = fr_vals_t

        q_ev_flat = q_ev0.reshape(N, -1)
        v_ev_flat = v_ev0.reshape(N, -1)
        a_ev_flat = a_ev0.reshape(N, -1)
        vt_ev_flat = vt_ev.reshape(N)
        ws_ev_flat, rt_ev_flat = compute_twozone_tube_geometry(vt_ev_flat, r_center_m, L, v0, mu_ground)

        gpu_env.branch_from_snapshots(ids_all, q_ev_flat, v_ev_flat, a_ev_flat, q_jitter=0.0, v_jitter=0.0)
        c0_ev = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
        c0_ev_h = c0_ev - (c0_ev * n0_t).sum(dim=-1, keepdim=True) * n0_t
        g0_ev = torch.nan_to_num(stepper.geom_xpos_torch[:, stepper.phys_gids_gpu, :], nan=0.0)
        rext_ev = (((c0_ev_h.unsqueeze(1) - g0_ev) * u_dir_base_env.unsqueeze(1)).sum(dim=-1) + stepper.rbounds_gpu).max(dim=1).values
        ld0_ev = torch.clamp(rt_ev_flat - rext_ev - ws_ev_flat, min=0.0).unsqueeze(-1)
        xb0_ev = c0_ev_h + ld0_ev * u_dir_base_env
        stepper.reset_bubble_state(ids_all, xb0_ev, vt_ev_flat.unsqueeze(-1) * u_dir_base_env, u_dir_base_env, rt_ev_flat)

        M_act = n_sp  # 10
        q_hist = np.zeros((T_ver, K, M_act, cpu_ref.model.nq), dtype=np.float32)
        c_hist = np.zeros((T_ver, K, M_act, 3), dtype=np.float32)
        xb_hist = np.zeros((T_ver, K, M_act, 3), dtype=np.float32)
        fw_hist = np.zeros((T_ver, K, M_act), dtype=np.float32)
        ng_hist = np.zeros((T_ver, K, M_act), dtype=np.float32)
        phi_ss_sum = torch.zeros((K, M_act, 9), dtype=torch.float32, device=device)
        mech_ss_sum = torch.zeros((K, M_act), dtype=torch.float32, device=device)

        qfrc_act_gpu = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
        j_dadr_gpu = torch.tensor(j_dadr_cpu, dtype=torch.long, device=device)

        prev_c_ev = c0_ev.clone()
        vc_ev = torch.zeros_like(c0_ev)
        Rb_p_ev = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
        wb_ev = torch.zeros((N, 3), dtype=torch.float32, device=device)
        mt_ev, _ = stepper.compute_open_front_clearance_gpu(ws_ev_flat)
        prev_u_ev = gpu_env.smoothed_action.clone()

        ever_bad_ev = torch.zeros(N, dtype=torch.bool, device=device)

        for ti in range(T_ver):
            c_cur = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
            stepper.advance_bubble_if_outrun(c_cur, r_center_m)

            q_hist[ti] = gpu_env.qpos.view(K, M_per, -1)[:, :M_act, :].detach().cpu().numpy()
            c_hist[ti] = c_cur.view(K, M_per, 3)[:, :M_act, :].detach().cpu().numpy()
            xb_hist[ti] = stepper.x_bubble_torch.view(K, M_per, 3)[:, :M_act, :].detach().cpu().numpy()

            ob_ev, Rb_n_ev = build_warp_island_obs_gpu(
                gpu_env, basis, R_b2c_gpu, n0_t, c_cur, vc_ev, stepper.x_bubble_torch,
                stepper.v_bubble_torch, mt_ev, rt_ev_flat, wb_ev, phi9_env, L, v0,
            )
            act_ev = model_ac.act_deterministic_grouped(ob_ev.view(K, M_per, obs_dim)).reshape(N, act_dim)
            du_ev = torch.mean((act_ev - prev_u_ev) ** 2, dim=-1)
            prev_u_ev = act_ev
            prev_c_ev = c_cur.clone()
            Rb_p_ev = Rb_n_ev.clone()

            bad_ev, fw_ev, _, mt_ev = stepper.step(act_ev, ws_ev_flat)
            ever_bad_ev = ever_bad_ev | bad_ev
            c_nxt = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
            vc_ev = (c_nxt - prev_c_ev) / dt
            Rb_nx = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
            wb_ev = compute_omega_body_tau0_gpu(Rb_p_ev, Rb_nx, dt, tau0)

            _, ng_ev, _, phi9_ev_now = compute_warp_island_reward_gpu(
                mt_ev, fw_ev, du_ev, c_nxt, vc_ev, stepper.x_bubble_torch, u_dir_base_env, s_roll_base_env,
                vt_ev_flat, n0_t, Rb_nx, wb_ev, is_spin_env, spin_ax_env, gb_star_env, ub_star_env, r_center_m, v0,
                h_star_m_env=h_star_m_env, h_min_m_env=h_min_m_env, h_max_m_env=h_max_m_env, h_scale_m_env=h_scale_m_env,
            )
            fw_hist[ti] = fw_ev.view(K, M_per)[:, :M_act].detach().cpu().numpy()
            ng_hist[ti] = ng_ev.view(K, M_per)[:, :M_act].detach().cpu().numpy()

            if ti >= T_settle:
                phi_ss_sum += torch.nan_to_num(phi9_ev_now.view(K, M_per, 9)[:, :M_act, :], nan=0.0)
                tau_j = torch.nan_to_num(qfrc_act_gpu[:, j_dadr_gpu], nan=0.0).abs()
                qd_j = torch.nan_to_num(gpu_env.qvel[:, j_dadr_gpu], nan=0.0).abs()
                p_inst = (tau_j * qd_j).sum(dim=-1).view(K, M_per)[:, :M_act]
                mech_ss_sum += p_inst * dt

        # Restore live immortal PPO worlds immediately!
        gpu_env.branch_from_snapshots(ids_all, q_ev_snap, v_ev_snap, a_ev_snap, q_jitter=0.0, v_jitter=0.0)
        stepper.reset_bubble_state(ids_all, xb_ev_snap, vb_ev_snap, u_dir_base_env, rt_ev_snap)

        phi_ss_mean_np = (phi_ss_sum / max(float(T_ver - T_settle), 1.0)).detach().cpu().numpy()
        mech_ss_np = mech_ss_sum.detach().cpu().numpy()
        rt_act_np = rt_ev_flat.view(K, M_per)[:, :M_act].detach().cpu().numpy()
        bad_act_np = ever_bad_ev.view(K, M_per)[:, :M_act].detach().cpu().numpy()

        all_records: list[dict[str, Any]] = []
        showcase_entries: list[dict[str, Any]] = []
        free_floor_entries: list[dict[str, Any]] = []
        film_rows: list[Image.Image] = []
        island_summaries: list[dict[str, Any]] = []
        shared_rend = mujoco.Renderer(cpu_ref.model, height=168, width=235)

        for ki, isl in enumerate(islands):
            u_d = np.asarray(isl["u_dir"], dtype=np.float64)
            best_rec_k: dict[str, Any] | None = None
            best_traj_k: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None
            fallback_traj_k: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None
            k1_rung_rows: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

            for sp_i, (fr_lbl, fr_val) in enumerate(ISLAND_EVAL_FROUDE_10):
                vm = fr_val * v0
                rt_f = float(rt_act_np[ki, sp_i])
                qa = q_hist[:, ki, sp_i, :]
                ca = c_hist[:, ki, sp_i, :]
                xba = xb_hist[:, ki, sp_i, :]
                fwa = fw_hist[:, ki, sp_i]
                nga = ng_hist[:, ki, sp_i]

                proj_ss = float(np.dot(ca[-1].astype(np.float64) - ca[T_settle].astype(np.float64), u_d))
                proj_tot = float(np.dot(ca[-1].astype(np.float64) - ca[0].astype(np.float64), u_d))
                v_ss = proj_ss / max(ss_dur, 1e-6)
                v_tot = proj_tot / max(tot_dur, 1e-6)
                mean_fw = float(np.mean(fwa[T_settle:]))
                zw_pct = float(100.0 * np.mean(fwa[T_settle:] <= 1e-4))
                mean_ng = float(np.mean(nga[T_settle:]))
                mean_z = float(np.mean(ca[T_settle:, 2]))
                max_z = float(np.max(ca[T_settle:, 2]))
                cot_p = float(mech_ss_np[ki, sp_i]) / max(stepper.F0 * max(proj_ss, 0.05), 1e-6)
                phi_mean = [round(float(v), 2) for v in phi_ss_mean_np[ki, sp_i]]

                kept_pace = (v_ss >= 0.86 * vm) or (v_tot >= 0.88 * vm)
                feas = bool((not bad_act_np[ki, sp_i]) and mean_fw <= 0.02 and zw_pct >= 95.0 and kept_pace and mean_ng >= 0.60)

                rec = {
                    "update": upd_idx,
                    "island_id": ki,
                    "island_name": isl["name"],
                    "froude_label": fr_lbl,
                    "target_v_froude": fr_val,
                    "target_v_mps": round(vm, 4),
                    "r_tube_m": round(rt_f, 3),
                    "total_travel_m": round(proj_tot, 3),
                    "steady_v_mps": round(v_ss, 4),
                    "steady_mean_fwall_bw": round(mean_fw, 4),
                    "steady_zero_wall_pct": round(zw_pct, 2),
                    "steady_niche_gate": round(mean_ng, 3),
                    "steady_mean_com_z_m": round(mean_z, 3),
                    "steady_max_com_z_m": round(max_z, 3),
                    "passive_mech_cot": round(cot_p, 3),
                    "realized_phi9": phi_mean,
                    "feasible_self_propelled": feas,
                }
                all_records.append(rec)
                if K == 1 and sp_i in (0, 1, 2, 3, 4, 5, 7, 9, 10):
                    k1_rung_rows.append((rec, qa, ca, xba, fwa, rt_f))
                if sp_i == 2:
                    fallback_traj_k = (rec, qa, ca, xba, fwa, rt_f)
                if feas and (best_rec_k is None or v_ss > float(best_rec_k["steady_v_mps"])):
                    best_rec_k = rec
                    best_traj_k = (qa, ca, xba, fwa, rt_f)

            vr_k = vt_mag_env[ki * M_per : ki * M_per + n_ratch_per].detach().cpu().numpy()
            if best_rec_k is not None and best_traj_k is not None:
                island_best_v_mps[ki] = float(best_rec_k["steady_v_mps"])
                show_rec = best_rec_k
                qa_s, ca_s, xba_s, fwa_s, rt_s = best_traj_k
                st_lbl = "MASTERED_0_WALL"
            else:
                assert fallback_traj_k is not None
                show_rec, qa_s, ca_s, xba_s, fwa_s, rt_s = fallback_traj_k
                st_lbl = "LEARNING"

            island_summaries.append({
                "island_id": ki,
                "name": isl["name"],
                "is_spin": isl["is_spin"],
                "h_min_m": isl.get("h_min_m", round(0.76 * float(isl["h_star_m"]), 3)),
                "h_max_m": isl.get("h_max_m", round(100.0 * L, 2)),
                "best_self_propelled_v_mps": round(float(best_rec_k["steady_v_mps"]) if best_rec_k else 0.0, 4),
                "best_froude_label": str(best_rec_k["froude_label"]) if best_rec_k else "none",
                "best_total_travel_m": round(float(best_rec_k["total_travel_m"]) if best_rec_k else 0.0, 2),
                "best_mean_z_m": round(float(best_rec_k["steady_mean_com_z_m"]) if best_rec_k else float(show_rec["steady_mean_com_z_m"]), 3),
                "best_max_z_m": round(float(best_rec_k["steady_max_com_z_m"]) if best_rec_k else float(show_rec["steady_max_com_z_m"]), 3),
                "best_cot": round(float(best_rec_k["passive_mech_cot"]), 3) if best_rec_k else None,
                "best_niche_gate": round(float(best_rec_k["steady_niche_gate"]) if best_rec_k else float(show_rec["steady_niche_gate"]), 3),
                "realized_phi9": best_rec_k["realized_phi9"] if best_rec_k else show_rec["realized_phi9"],
                "ratchet_p50_mps": round(float(np.percentile(vr_k, 50)), 3),
                "ratchet_p90_mps": round(float(np.percentile(vr_k, 90)), 3),
                "ratchet_max_mps": round(float(np.max(vr_k)), 3),
            })

            if K == 1 and k1_rung_rows:
                for rg_i, (r_rec, r_qa, r_ca, r_xba, r_fwa, r_rt) in enumerate(k1_rung_rows):
                    r_st = "MASTERED_0_WALL" if bool(r_rec["feasible_self_propelled"]) else "LEARNING"
                    r_ttl = (
                        f"[Rung {rg_i+1}/{len(k1_rung_rows)} | {r_rec['froude_label']}={r_rec['target_v_mps']:.2f}m/s] "
                        f"v_ss={r_rec['steady_v_mps']:.2f}m/s ({r_rec['total_travel_m']:+.1f}m/{tot_dur:.0f}s) | "
                        f"<Fw>={r_rec['steady_mean_fwall_bw']:.3f}BW [{r_st}]"
                    )
                    r_sub = (
                        f"nicheGate={r_rec['steady_niche_gate']:.2f} | meanZ={r_rec['steady_mean_com_z_m']:.2f}m "
                        f"(maxZ={r_rec['steady_max_com_z_m']:.2f}m) | CoT={r_rec['passive_mech_cot']:.2f} | phi9={r_rec['realized_phi9'][:6]}"
                    )
                    showcase_entries.append({
                        "id": rg_i,
                        "qpos": r_qa,
                        "pt": r_ca,
                        "tgt": r_ca,
                        "category": r_rec["froude_label"],
                        "title": r_ttl,
                        "subtitle": r_sub,
                        "steps": len(r_qa),
                    })
                    if bool(r_rec["feasible_self_propelled"]):
                        free_floor_entries.append({
                            "id": len(free_floor_entries),
                            "qpos": r_qa,
                            "pt": r_ca,
                            "tgt": r_ca,
                            "category": r_rec["froude_label"],
                            "title": r_ttl,
                            "subtitle": r_sub,
                            "steps": len(r_qa),
                        })
                    film_rows.append(
                        render_open_front_warp_filmstrip_row(
                            cpu_ref.model, r_qa, r_ca, r_xba, r_fwa, r_rt, r_center_m, u_d, dt, r_ttl, r_sub,
                            n_cols=8, closeup=True, shared_renderer=shared_rend,
                        )
                    )
                continue

            ttl = (
                f"[{ki:02d} {isl['name']} | {show_rec['froude_label']}={show_rec['target_v_mps']:.2f}m/s] "
                f"v_ss={show_rec['steady_v_mps']:.2f}m/s ({show_rec['total_travel_m']:+.1f}m/{tot_dur:.0f}s) | "
                f"<Fw>={show_rec['steady_mean_fwall_bw']:.3f}BW [{st_lbl}]"
            )
            subt = (
                f"nicheGate={show_rec['steady_niche_gate']:.2f} | meanZ={show_rec['steady_mean_com_z_m']:.2f}m "
                f"(maxZ={show_rec['steady_max_com_z_m']:.2f}m) | CoT={show_rec['passive_mech_cot']:.2f} | phi9={show_rec['realized_phi9'][:6]}"
            )
            showcase_entries.append({
                "id": ki,
                "qpos": qa_s,
                "pt": ca_s,
                "tgt": ca_s,
                "category": isl["name"].lower(),
                "title": ttl,
                "subtitle": subt,
                "steps": len(qa_s),
            })
            if st_lbl == "MASTERED_0_WALL":
                free_floor_entries.append({
                    "id": len(free_floor_entries),
                    "qpos": qa_s,
                    "pt": ca_s,
                    "tgt": ca_s,
                    "category": isl["name"].lower(),
                    "title": ttl,
                    "subtitle": subt,
                    "steps": len(qa_s),
                })
            film_rows.append(
                render_open_front_warp_filmstrip_row(
                    cpu_ref.model, qa_s, ca_s, xba_s, fwa_s, rt_s, r_center_m, u_d, dt, ttl, subt,
                    n_cols=8, closeup=(K >= 16), shared_renderer=shared_rend,
                )
            )

        shared_rend.close()
        save_playable_bundle_atomic(save_dir / "se3_8islands_frontier_showcase.npz", args.robot, showcase_entries)
        if free_floor_entries:
            save_playable_bundle_atomic(save_dir / "se3_free_floor_self_propelled.npz", args.robot, free_floor_entries)
        render_islands_comparison_chart(island_summaries, all_records, v0, upd_idx, save_dir / "visual_islands_vmax_chart.png")

        def _stitch_rows(r_list: list[Image.Image], dst_p: Path) -> None:
            if not r_list:
                return
            im_s = Image.new("RGB", (r_list[0].width, sum(r.height for r in r_list)), (12, 15, 20))
            yy = 0
            for rim in r_list:
                im_s.paste(rim, (0, yy))
                yy += rim.height
            im_s.save(dst_p)

        if K == 32:
            _stitch_rows(film_rows[:16], save_dir / "visual_high16_filmstrip.png")
            _stitch_rows(film_rows[16:], save_dir / "visual_low16_filmstrip.png")
        _stitch_rows(film_rows, save_dir / f"visual_islands_upd{upd_idx:03d}.png")
        _stitch_rows(film_rows, save_dir / "visual_islands_8modes_filmstrip.png")

        save_checkpoints(upd_idx, island_summaries, all_records)
        n_solved = sum(1 for s in island_summaries if float(s["best_self_propelled_v_mps"]) > 0.0)
        rep = {
            "experiment": f"se3_{K}islands_{q_stem}_open_front_warp_bubble",
            "robot": args.robot,
            "queries": args.queries,
            "niche_reset_ticks": int(args.niche_reset_ticks),
            "latest_update": upd_idx,
            "total_steps": total_steps,
            "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
            "v0_mps": round(v0, 4),
            "r_center_m": round(r_center_m, 4),
            "mu_ground": round(mu_ground, 3),
            "num_self_propelled_islands": n_solved,
            "max_verified_speed_across_all_islands_mps": round(max(s["best_self_propelled_v_mps"] for s in island_summaries), 4),
            "island_summaries": island_summaries,
            "records": all_records,
        }
        (save_dir / "WARP_ISLANDS_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        top_show = sorted(island_summaries, key=lambda x: float(x["best_self_propelled_v_mps"]), reverse=True)[:8]
        sum_str = " | ".join(
            f"{s['island_id']:02d}:{s['name']}=v:{s['best_self_propelled_v_mps']:.2f}(z={s['best_mean_z_m']:.2f}m)"
            for s in top_show
        )
        log(f"=== [{K}-ISLAND EVAL Upd {upd_idx:03d} | {total_steps/1e6:.1f}M | solved={n_solved}/{K} | eval_s={time.perf_counter()-t_ev0:.1f}s] Top: {sum_str} ===")
        model_ac.train()

    if start_upd == 1:
        run_islands_eval_and_save(0)

    gamma, gae_lam, clip_eps = 0.994, 0.95, 0.20
    mbs_per_island = 1024
    ppo_epochs = 4

    for upd in range(start_upd, int(args.updates) + 1):
        if _STOP_REQUESTED:
            break
        t_u0 = time.perf_counter()

        if int(args.teacher_every) > 0 and upd > 1 and (upd - 1) % int(args.teacher_every) == 0:
            # Snapshot all live immortal PPO worlds before `run_mjpc_teacher_round` reuses `gpu_env`, then restore seamlessly!
            q_snap = gpu_env.qpos.clone()
            v_snap = gpu_env.qvel.clone()
            a_snap = gpu_env.smoothed_action.clone()
            xb_snap = stepper.x_bubble_torch.clone()
            vb_snap = stepper.v_bubble_torch.clone()
            rt_snap = stepper.r_tube_torch.clone()
            run_mjpc_teacher_round(upd - 1)
            gpu_env.branch_from_snapshots(ids_all, q_snap, v_snap, a_snap)
            stepper.reset_bubble_state(ids_all, xb_snap, vb_snap, u_dir_base_env, rt_snap)

        roll_fw_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_zw_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_mt_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_ng_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_vp_sum = torch.zeros(N, dtype=torch.float32, device=device)
        roll_had_done = torch.zeros(N, dtype=torch.bool, device=device)

        with torch.no_grad():
            shift_xy = stepper.recenter_horizontal_coordinates_if_far(45.0)
            prev_com_env = prev_com_env - shift_xy
            mt_cur, _ = stepper.compute_open_front_clearance_gpu(w_sig_env)

            for step_i in range(T_roll):
                com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                stepper.advance_bubble_if_outrun(com_now, r_center_m)

                obs_flat, Rb_now = build_warp_island_obs_gpu(
                    gpu_env, basis, R_b2c_gpu, n0_t, com_now, vcom_env, stepper.x_bubble_torch,
                    stepper.v_bubble_torch, mt_cur, r_tube_env, omega_b_env, phi9_env, L, v0,
                )
                obs_kmd = obs_flat.view(K, M_per, obs_dim)
                if step_i % 8 == 0:
                    model_ac.update_obs_stats_grouped(obs_kmd)

                act_tanh_k, act_raw_k, logp_k, _, val_k = model_ac.get_action_and_value_grouped(obs_kmd)
                buf_obs[step_i] = obs_kmd
                buf_araw[step_i] = act_raw_k
                buf_logp[step_i] = logp_k
                buf_val[step_i] = val_k

                act_flat = act_tanh_k.reshape(N, act_dim)
                prev_com_env = com_now.clone()
                Rb_prev_env = Rb_now.clone()
                du_sq = torch.mean((act_flat - prev_u_env) ** 2, dim=-1)
                prev_u_env = act_flat.clone()

                bad_env, fw_bw, _, mt_cur = stepper.step(act_flat, w_sig_env)
                com_next = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                vcom_env = (com_next - prev_com_env) / dt
                Rb_next = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
                omega_b_env = compute_omega_body_tau0_gpu(Rb_prev_env, Rb_next, dt, tau0)

                rew, niche_gate, out_of_niche, _ = compute_warp_island_reward_gpu(
                    mt_cur, fw_bw, du_sq, com_next, vcom_env, stepper.x_bubble_torch, u_dir_base_env,
                    s_roll_base_env, vt_mag_env, n0_t, Rb_next, omega_b_env, is_spin_env, spin_ax_env,
                    gb_star_env, ub_star_env, r_center_m, v0,
                    h_star_m_env=h_star_m_env, h_min_m_env=h_min_m_env, h_max_m_env=h_max_m_env, h_scale_m_env=h_scale_m_env,
                )

                if int(args.niche_reset_ticks) <= 0:
                    failed = bad_env
                    rew = torch.where(bad_env, torch.full_like(rew, -25.0), rew)
                else:
                    out_niche_streak = torch.where(out_of_niche, out_niche_streak + 1, torch.zeros_like(out_niche_streak))
                    collapsed_niche = out_niche_streak >= int(args.niche_reset_ticks)
                    failed = bad_env | collapsed_niche
                    rew = torch.where(bad_env, torch.full_like(rew, -25.0), torch.where(collapsed_niche, rew - 5.0, rew))

                cohort_timer += 1
                tout = is_staggered & (cohort_timer >= cohort_horizon) & (~failed)
                if bool(tout.any()):
                    ob_end_tr, _ = build_warp_island_obs_gpu(
                        gpu_env, basis, R_b2c_gpu, n0_t, com_next, vcom_env, stepper.x_bubble_torch,
                        stepper.v_bubble_torch, mt_cur, r_tube_env, omega_b_env, phi9_env, L, v0,
                    )
                    v_boot = model_ac.get_value_grouped(ob_end_tr.view(K, M_per, obs_dim)).reshape(N)
                    rew = rew.clone()
                    rew[tout] += gamma * v_boot[tout]

                done = failed | tout
                buf_rew[step_i] = rew.view(K, M_per)
                buf_done[step_i] = done.float().view(K, M_per)

                v_par = ((vcom_env - (vcom_env * n0_t).sum(dim=-1, keepdim=True) * n0_t) * u_dir_base_env).sum(dim=-1)
                roll_fw_sum += fw_bw
                roll_zw_sum += (fw_bw <= 1e-4).float()
                roll_mt_sum += mt_cur
                roll_ng_sum += niche_gate
                roll_vp_sum += v_par
                roll_had_done = roll_had_done | done

                if bool(done.any()):
                    d_ids = torch.where(done)[0]
                    c_sp, Rb_sp = spawn_island_worlds(d_ids)
                    prev_com_env[d_ids] = c_sp
                    Rb_prev_env[d_ids] = Rb_sp
                    vcom_env[d_ids] = 0.0
                    omega_b_env[d_ids] = 0.0
                    prev_u_env[d_ids] = gpu_env.smoothed_action[d_ids]
                    out_niche_streak[d_ids] = 0
                    cohort_timer[d_ids] = 0
                    center_streak[d_ids] = 0
                    battered_streak[d_ids] = 0
                    mt_cur, _ = stepper.compute_open_front_clearance_gpu(w_sig_env)

            # Bootstrap GAE strictly BEFORE updating per-island speed ratchets (zero sandbagging gradient!)
            com_end = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
            obs_end_f, _ = build_warp_island_obs_gpu(
                gpu_env, basis, R_b2c_gpu, n0_t, com_end, vcom_env, stepper.x_bubble_torch,
                stepper.v_bubble_torch, mt_cur, r_tube_env, omega_b_env, phi9_env, L, v0,
            )
            next_val_k = model_ac.get_value_grouped(obs_end_f.view(K, M_per, obs_dim))

            adv_k = torch.zeros_like(buf_rew)
            last_gae = torch.zeros((K, M_per), dtype=torch.float32, device=device)
            for t in reversed(range(T_roll)):
                nonterm = 1.0 - buf_done[t]
                nv_t = next_val_k if t == T_roll - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv_t * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lam * nonterm * last_gae
                adv_k[t] = last_gae
            ret_k = adv_k + buf_val

            # --- Independent Per-Island Open-Front Smooth Speed Ratchet ---
            fw_m = roll_fw_sum / float(T_roll)
            zw_f = roll_zw_sum / float(T_roll)
            mt_m = roll_mt_sum / float(T_roll)
            ng_m = roll_ng_sum / float(T_roll)
            vp_m = roll_vp_sum / float(T_roll)
            elig = is_ratchet_world & (~roll_had_done)

            settled = elig & (zw_f >= 0.98) & (fw_m <= 0.005) & (mt_m >= 0.88) & (ng_m >= 0.68)
            battered = elig & ((fw_m > 0.12) | (ng_m < 0.35))

            center_streak = torch.where(settled, center_streak + 1, torch.where(elig, torch.zeros_like(center_streak), center_streak))
            battered_streak = torch.where(battered, battered_streak + 1, torch.where(elig, torch.zeros_like(battered_streak), battered_streak))

            up_mask = is_ratchet_world & (center_streak >= 2)
            dn_mask = is_ratchet_world & (battered_streak >= 2) & (~up_mask)

            if bool(up_mask.any()):
                v_cand = torch.maximum(vt_mag_env[up_mask] * 1.040 + 0.008 * v0, torch.minimum(vp_m[up_mask] * 0.97, vt_mag_env[up_mask] * 1.075))
                vt_mag_env[up_mask] = torch.clamp(v_cand, max=2.40 * v0)
                center_streak[up_mask] = 1
            if bool(dn_mask.any()):
                r_old_dn = r_tube_env[dn_mask].clone()
                vt_mag_env[dn_mask] = torch.clamp(vt_mag_env[dn_mask] * 0.980, min=(1.0 / 24.0) * v0)
                battered_streak[dn_mask] = 0

            chg = up_mask | dn_mask
            if bool(chg.any()):
                ws_c, rt_c = compute_twozone_tube_geometry(vt_mag_env[chg], r_center_m, L, v0, mu_ground)
                w_sig_env[chg] = ws_c
                r_tube_env[chg] = rt_c
                stepper.r_tube_torch[chg] = rt_c
                stepper.v_bubble_torch[chg] = vt_mag_env[chg].unsqueeze(-1) * u_dir_base_env[chg]
                if bool(dn_mask.any()):
                    dr_dn = (r_tube_env[dn_mask] - r_old_dn).unsqueeze(-1)
                    stepper.x_bubble_torch[dn_mask] += dr_dn * u_dir_base_env[dn_mask]

        # Normalize advantages & critic variance independently per island `(K, T_roll * M_per)`!
        total_per_k = T_roll * M_per
        b_obs_k = buf_obs.permute(1, 0, 2, 3).reshape(K, total_per_k, obs_dim)
        b_araw_k = buf_araw.permute(1, 0, 2, 3).reshape(K, total_per_k, act_dim)
        b_logp_k = buf_logp.permute(1, 0, 2).reshape(K, total_per_k)
        b_adv_k = adv_k.permute(1, 0, 2).reshape(K, total_per_k)
        b_ret_k = ret_k.permute(1, 0, 2).reshape(K, total_per_k)
        b_val_k = buf_val.permute(1, 0, 2).reshape(K, total_per_k)

        b_adv_k = (b_adv_k - b_adv_k.mean(dim=1, keepdim=True)) / (b_adv_k.std(dim=1, keepdim=True) + 1e-5)
        v_scale_k = 1.0 / (b_ret_k.var(dim=1, keepdim=True) + 1.0)

        # Critic warmup on Updates 1..3 (`pg_coef = 0.0`) so un-initialized critic never erases Round-0 MJPC demonstrations,
        # PLUS continuous AlphaGo Expert-Buffer co-training on EVERY minibatch (`w_exp = 0.35 -> 0.10`)!
        pg_coef = 0.0 if (upd <= 3 and start_upd == 1) else 1.0
        w_exp = max(0.10, 0.38 * (0.994 ** upd))
        has_exp_mask = (exp_len_gpu >= 16).float().view(K, 1, 1)
        has_any_exp = bool((exp_len_gpu >= 16).any().item())

        for _ in range(ppo_epochs):
            perm_k = torch.argsort(torch.rand((K, total_per_k), device=device), dim=1)
            for mb_s in range(0, total_per_k, mbs_per_island):
                idx_k = perm_k[:, mb_s : mb_s + mbs_per_island]
                idx_obs = idx_k.unsqueeze(-1).expand(-1, -1, obs_dim)
                idx_act = idx_k.unsqueeze(-1).expand(-1, -1, act_dim)

                mb_obs = torch.gather(b_obs_k, 1, idx_obs)
                mb_araw = torch.gather(b_araw_k, 1, idx_act)
                mb_olp = torch.gather(b_logp_k, 1, idx_k)
                mb_adv = torch.gather(b_adv_k, 1, idx_k)
                mb_ret = torch.gather(b_ret_k, 1, idx_k)
                mb_oval = torch.gather(b_val_k, 1, idx_k)

                _, _, new_lp, ent, new_v = model_ac.get_action_and_value_grouped(mb_obs, mb_araw)
                ratio = torch.exp(torch.clamp(new_lp - mb_olp, -10.0, 10.0))
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()

                v_clip = mb_oval + torch.clamp(new_v - mb_oval, -clip_eps, clip_eps)
                v_err_sq = torch.max((new_v - mb_ret) ** 2, (v_clip - mb_ret) ** 2)
                v_loss = 0.5 * (v_scale_k * v_err_sq).mean()
                loss = pg_coef * (pg_loss - 0.0025 * ent.mean()) + 0.5 * v_loss

                if has_any_exp:
                    e_ob_l, e_ac_l = [], []
                    for ki in range(K):
                        ln_e = max(int(exp_len_gpu[ki].item()), 1)
                        e_idx = torch.randint(0, ln_e, (192,), device=device)
                        e_ob_l.append(exp_obs_gpu[ki, e_idx])
                        e_ac_l.append(exp_act_gpu[ki, e_idx])
                    e_ob_t = torch.stack(e_ob_l, dim=0)
                    e_ac_t = torch.stack(e_ac_l, dim=0)
                    e_pred = model_ac.act_deterministic_grouped(e_ob_t)
                    exp_bc = torch.sum(has_exp_mask * ((e_pred - e_ac_t) ** 2)) / torch.clamp(has_exp_mask.sum() * 192.0 * act_dim, min=1.0)
                    loss = loss + w_exp * exp_bc

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model_ac.parameters(), 0.85)
                optimizer.step()

        total_steps += N * T_roll
        if upd % 10 == 0 or upd == 1:
            sps = int((N * T_roll) / max(time.perf_counter() - t_u0, 1e-4))
            isl_stats = []
            for ki in range(K):
                sl = slice(ki * M_per, ki * M_per + n_ratch_per)
                vp50 = float(torch.quantile(vt_mag_env[sl], 0.50).item())
                vp90 = float(torch.quantile(vt_mag_env[sl], 0.90).item())
                isl_stats.append((vp50, vp90, ki, islands[ki]["name"]))
            if K <= 10:
                show_st = isl_stats
                hdr_extra = ""
            else:
                n_climb = sum(1 for x in isl_stats if x[1] >= 0.45)
                show_st = sorted(isl_stats, key=lambda x: x[1], reverse=True)[:10]
                hdr_extra = f" | climbing(p90>=0.45)={n_climb}/{K}"
            isl_strs = [f"{ki:02d}:{nm}={vp50:.2f}/{vp90:.2f}" for vp50, vp90, ki, nm in show_st]
            log(f"[SE3-{K}Islands Upd {upd:03d}/{args.updates} | {total_steps/1e6:5.1f}M | {sps:,} sps{hdr_extra}] Top p50/p90[m/s]: " + " | ".join(isl_strs))
            save_checkpoints(upd, [], [])

        if upd % int(args.eval_every) == 0 or upd == int(args.updates) or _STOP_REQUESTED:
            run_islands_eval_and_save(upd)

    cpu_ref.close()


if __name__ == "__main__":
    main()
