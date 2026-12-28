"""Gate 2: Zero-Training 7-Speed `MJPC` (`argmax`) Scan Inside the Never-Released `R = 3.0 L` Physical Hard Tube.

Evaluates what receding-horizon `MJPC` predictive sampling (`H = 28`, `K = 7`, `S = 512`, `250 Hz` substep physical wall)
discovers on its own inside the `R = 3.0 L` (`3.59 m` radius = `7.18 m` diameter) Physical Hard Tube with ZERO posture
heuristics and ZERO `||v(t) - v*||` penalty (Pain = OFF, Fatigue = OFF, Noise = OFF), across all 7 dyadic Froude speeds:
    `v* / v_0 in {1/32, 1/16, 1/8, 1/4, 1/2, 1.0, 2.0}`  (`{0.11, 0.21, 0.43, 0.86, 1.71, 3.43, 6.85} m/s`)
starting from BOTH:
  - `READY` (`CALM_PRECISION_STANDBY#1`, upright `CoM_z = 0.645 m`)
  - `SUPINE` (`q_home`, resting on floor `CoM_z = 0.08 m`)
in ONE `14 x 512 = 7,168`-world parallel GPU batch over `30.0 full seconds` (`750` ticks, tube NEVER removed!).

Outputs:
  - `runs/humanoid_neck/hard_tube_3L/mjpc_3L_hard_tube_7speeds.npz` (`watch.py --playable ... --chronological`)
  - `runs/humanoid_neck/hard_tube_3L/visual_mjpc_3L_feasibility.png`
  - `runs/humanoid_neck/hard_tube_3L/visual_mjpc_3L_filmstrip.png`
  - `runs/humanoid_neck/hard_tube_3L/MJPC_3L_TUBE_REPORT.json`
"""

from __future__ import annotations

import json
import math
import os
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
import numpy as np
from PIL import Image
import torch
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
from queries.eval_option2_ready_24grid import (
    compute_com_cpu,
    derive_intrinsic_8_directions,
    load_canonical_ready_posture,
)
from queries.hard_tube_3L_core import (
    DYADIC_FROUDE_7,
    SubstepHardTube3LGpuStepper,
    compute_hard_tube_reward_gpu,
    compute_tube_radius_3L,
    render_hard_tube_3L_filmstrip_row,
    step_cpu_with_hard_tube_3L,
)


OUT_DIR = Path("runs/humanoid_neck/hard_tube_3L")


def render_feasibility_scan_chart(
    records: list[dict[str, Any]],
    v0: float,
    r_tube_m: float,
    title_prefix: str,
    out_png: Path,
) -> None:
    """Plot Steady Wall Push `<||F_wall||>/F0` (left), Achieved Speed `v_steady` (center), and Passive `CoT` & Height (right)."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(alpha=0.28, color="#64748b")
        for sp in ax.spines.values():
            sp.set_color("#475569")

    seeds = sorted(list({str(r["seed_name"]) for r in records}))
    palette = {
        "READY": "#38bdf8",
        "SUPINE": "#4ade80",
        "PPO_3L_READY": "#38bdf8",
        "PPO_3L_SUPINE": "#4ade80",
        "PPO_TZ_READY": "#38bdf8",
        "PPO_TZ_SUPINE": "#4ade80",
        "PPO_H4_READY": "#facc15",
    }

    for sd in seeds:
        sub = sorted([r for r in records if str(r["seed_name"]) == sd], key=lambda x: float(x["target_v_froude"]))
        xs = [float(r["target_v_mps"]) for r in sub]
        fws = [float(r["steady_mean_fwall_bw"]) for r in sub]
        zws = [float(r["steady_zero_wall_pct"]) for r in sub]
        vas = [float(r["steady_v_mps"]) for r in sub]
        cots = [min(float(r["passive_mech_cot"]), 25.0) for r in sub]
        zs = [float(r["steady_mean_com_z_m"]) for r in sub]
        col = palette.get(sd, "#f472b6")

        axes[0].plot(xs, fws, marker="o", lw=2.3, color=col, label=f"{sd}: <F_wall> [BW]")
        axes[1].plot(xs, vas, marker="o", lw=2.3, color=col, label=f"{sd}: v_steady [m/s]")
        axes[2].plot(xs, cots, marker="o", lw=2.1, color=col, label=f"{sd}: Passive CoT (capped 25)")
        axes[2].plot(xs, zs, marker="s", ls=":", lw=1.6, color=col, alpha=0.82, label=f"{sd}: Mean CoM z [m]")
        for xi, fwi, zwi in zip(xs, fws, zws):
            axes[0].annotate(
                f"{zwi:.0f}% free", (xi, fwi),
                textcoords="offset points", xytext=(0, 7), ha="center", color=col, fontsize=7.6,
            )

    min_x = min(float(r["target_v_mps"]) for r in records)
    max_x = max(float(r["target_v_mps"]) for r in records)
    xs_diag = np.geomspace(min_x, max_x, 64)

    is_twozone_chart = len(records) > 0 and ("w_sig_m" in records[0])
    r_desc = f"Two-Zone R(v)=R_c+w_sig(v), R_c={r_tube_m:.2f}m" if is_twozone_chart else f"R={r_tube_m:.2f}m=3.0L"
    axes[0].axhline(0.02, ls="--", lw=1.3, color="#94a3b8", label="Feasible (<F_wall> <= 0.02 BW)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_title(
        f"{title_prefix}\nSteady Wall Push vs. Speed ({r_desc})",
        color="#f8fafc", fontsize=10.2,
    )
    axes[0].set_xlabel(f"Tube Speed v* [m/s, log2] (v0={v0:.2f} m/s)", color="#e2e8f0")
    axes[0].set_ylabel("Steady Mean Wall Push <||F_wall||>/F0 [BW]", color="#e2e8f0")
    axes[0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.8)

    axes[1].plot(xs_diag, xs_diag, ls="--", lw=1.4, color="#94a3b8", label="v_actual = v*")
    axes[1].axhline(0.0, ls=":", lw=1.0, color="#64748b")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("symlog", base=2, linthresh=0.12)
    axes[1].set_title(f"{title_prefix}\nSteady Robot Speed (t=10..30s)", color="#f8fafc", fontsize=10.2)
    axes[1].set_xlabel("Target Speed v* [m/s, log2]", color="#e2e8f0")
    axes[1].set_ylabel("Steady Robot Speed v_avg [m/s, symlog2]", color="#e2e8f0")
    axes[1].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.8)

    axes[2].set_xscale("log", base=2)
    axes[2].set_title(f"{title_prefix}\nPassive Mechanical CoT & Mean CoM Height", color="#f8fafc", fontsize=10.2)
    axes[2].set_xlabel("Target Speed v* [m/s, log2]", color="#e2e8f0")
    axes[2].set_ylabel("Passive CoT [dimensionless] / CoM z [m]", color="#e2e8f0")
    axes[2].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    frame_skip = int(ck.get("frame_skip", 10))
    action_smoothing = float(ck.get("action_smoothing", 0.55))
    L = float(ck["L_span"])

    seed_names = ["READY", "SUPINE"]
    M = len(seed_names) * len(DYADIC_FROUDE_7)  # 2 * 7 = 14 parallel tasks
    S = 512                                     # 14 * 512 = 7,168 GPU worlds!
    N_tot = M * S

    gpu_env = UniversalMjWarpEnv(
        robot=robot, num_envs=N_tot, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=str(device),
    )
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)

    cpu_ref = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    dt = float(cpu_ref.model.opt.timestep * cpu_ref.frame_skip)
    g_mag = max(float(np.linalg.norm(cpu_ref.model.opt.gravity)), 9.81)
    v0 = math.sqrt(g_mag * L)

    q_home = np.asarray(ck["q_home"], dtype=np.float32).copy()
    v_home = np.asarray(ck["v_home"], dtype=np.float32).copy()
    a_home = np.asarray(ck["a_home"], dtype=np.float32).copy()

    basis = derive_bolted_local_inertia_basis(cpu_ref.model)
    ws_frame = infer_coord_free_workspace_frame(cpu_ref.model, q_home, phys_gids)
    n0 = np.asarray(ws_frame["n0"], dtype=np.float64)
    r_tube_m = compute_tube_radius_3L(cpu_ref.model, q_home, phys_gids, n0, L, mult_L=3.0)
    stepper = SubstepHardTube3LGpuStepper(gpu_env, phys_gids, n0, L, r_tube_m)

    ready = load_canonical_ready_posture(cpu_ref, basis, ck, L, dt)
    d0_ready, _, _ = derive_intrinsic_8_directions(ready["R0"], n0, ws_frame["t1"])

    sync_cpu_state(cpu_ref, q_home, v_home, a_home)
    c_sup = compute_com_cpu(cpu_ref, basis.body_ids, basis.body_masses_norm).copy()
    R_sup = basis.body_rot_world_cpu(cpu_ref.data).copy()
    d0_sup, _, _ = derive_intrinsic_8_directions(R_sup, n0, ws_frame["t1"])

    seed_dict = {
        "READY": {"q": ready["q"], "v": ready["v"], "a": ready["a"], "com0": ready["com0"], "u_dir": d0_ready},
        "SUPINE": {"q": q_home, "v": v_home, "a": a_home, "com0": c_sup, "u_dir": d0_sup},
    }

    tasks: list[dict[str, Any]] = []
    for sd_name in seed_names:
        sd = seed_dict[sd_name]
        for fr_lbl, fr_val in DYADIC_FROUDE_7:
            tasks.append({
                "task_id": len(tasks),
                "seed_name": sd_name,
                "froude_label": fr_lbl,
                "v_froude": fr_val,
                "v_mps": fr_val * v0,
                "seed": sd,
                "u_dir": sd["u_dir"].copy(),
            })
    assert len(tasks) == M

    cpu_envs = [
        BlindRobotEnv(
            robot=robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(M)
    ]
    xt_boxes: list[list[np.ndarray]] = []
    pg_boxes: list[list[np.ndarray | None]] = []

    for m, tk in enumerate(tasks):
        ce = cpu_envs[m]
        ce.reset(seed=0)
        sd = tk["seed"]
        sync_cpu_state(ce, sd["q"], sd["v"], sd["a"])
        c0 = compute_com_cpu(ce, basis.body_ids, basis.body_masses_norm)
        c0_h = c0 - float(np.dot(c0, n0)) * n0
        # Measure initial rear-most geom extent along `-u_dir` and spawn with `0.65 L` (`0.78 m`) free clearance
        # behind the rear-most body part (`5.35 L` = `6.4 m` free room ahead!) so even `1/32 v0` (`0.11 m/s`)
        # meets the rear wall by `t = 7.2 s`, giving `22.8 s` of true steady-state evaluation within `30.0 s`!
        g0 = ce.data.geom_xpos[phys_gids]
        rear_ext = float(np.max(((c0_h[None, :] - g0) @ tk["u_dir"]) + stepper.rbounds_np))
        lead_offset = max(0.0, r_tube_m - rear_ext - 0.65 * L)
        xt0 = c0_h + lead_offset * tk["u_dir"]
        xt_boxes.append([xt0.copy()])
        pg_boxes.append([g0.copy()])

    log(
        f"[Gate 2 MJPC 3L Hard Tube] R_tube={r_tube_m:.2f}m (3.0L) | M={M} tasks x S={S} splines = {N_tot} worlds | "
        f"speeds={[round(fr*v0, 2) for _, fr in DYADIC_FROUDE_7]} m/s | 30.0s (750 ticks)"
    )

    H, K_kn, replan_every = 28, 7, 3
    A = gpu_env.act_dim
    B_basis = make_spline_basis(H, K_kn, device)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=device)

    vt_vec_np = np.stack([tk["v_mps"] * tk["u_dir"] for tk in tasks], axis=0).astype(np.float32)
    vt_vec_rep = torch.as_tensor(vt_vec_np, device=device).repeat_interleave(S, dim=0)
    a_seed_knots = torch.as_tensor(
        np.stack([tk["seed"]["a"] for tk in tasks], axis=0), dtype=torch.float32, device=device
    ).unsqueeze(1).expand(M, K_kn, A).clone()
    U_inc = a_seed_knots.clone()

    q_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    com_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    xt_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
    fw_logs: list[list[float]] = [[] for _ in range(M)]
    pen_logs: list[list[float]] = [[] for _ in range(M)]
    mech_j_ss = [0.0 for _ in range(M)]

    total_ticks = 750   # 30.0 full seconds continuous!
    settle_ticks = 250  # First 10.0s transient; steady-state measured over `[10.0s .. 30.0s]` (`20.0s` window)!
    nq, nv = cpu_ref.model.nq, cpu_ref.model.nv
    w_h_list = [float(0.35 + 0.65 * (((h + 1) / float(H)) ** 2)) for h in range(H)]

    j_dadr = [int(cpu_ref.model.joint(jn).dofadr[0]) for jn in cpu_ref._joint_names]

    for t_tick in range(0, total_ticks, replan_every):
        q_np = np.zeros((M, nq), dtype=np.float32)
        v_np = np.zeros((M, nv), dtype=np.float32)
        a_np = np.zeros((M, A), dtype=np.float32)
        xt_np = np.zeros((M, 3), dtype=np.float32)
        for m in range(M):
            ce = cpu_envs[m]
            q_np[m] = ce.data.qpos.astype(np.float32)
            v_np[m] = ce.data.qvel.astype(np.float32)
            a_np[m] = ce._smoothed_action.astype(np.float32)
            xt_np[m] = xt_boxes[m][0].astype(np.float32)

        q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
        v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
        a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
        xt_rep0 = torch.as_tensor(xt_np, device=device).repeat_interleave(S, dim=0)

        with torch.no_grad():
            for pass_i, sig in enumerate((0.58, 0.20)):
                gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
                stepper.reset_tube_state(ids_all, xt_rep0, vt_vec_rep)

                base_u = U_inc.unsqueeze(1).expand(M, S, K_kn, A).clone()
                if pass_i == 0:
                    base_u[:, 1 : 1 + S // 5, :, :] = 0.0
                noise = torch.randn((M, S, K_kn, A), device=device)
                sig_mat = torch.full((M, S, 1, 1), sig, device=device)
                sig_mat[:, S // 2 :, :, :] = 0.45 * sig
                U_cand = torch.clamp(base_u + sig_mat * noise, -1.0, 1.0)
                U_cand[:, 0, :, :] = U_inc
                if pass_i == 0:
                    U_cand[:, 1, :, :] = a_seed_knots

                actions_all = torch.einsum("hk,nska->nsha", B_basis, U_cand).reshape(N_tot, H, A)
                R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
                ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
                prev_u = a_rep.clone()

                for h in range(H):
                    u_h = actions_all[:, h, :]
                    bad_h, fw_bw, _, m_clear = stepper.step(u_h)
                    ever_bad = ever_bad | bad_h
                    du_sq = torch.mean((u_h - prev_u) ** 2, dim=-1)
                    prev_u = u_h
                    sr = compute_hard_tube_reward_gpu(m_clear, fw_bw, du_sq)
                    R_tot = R_tot + torch.where(ever_bad, torch.full_like(sr, -120.0), w_h_list[h] * sr)

                valid = (~ever_bad) & torch.isfinite(R_tot)
                R_ms = torch.where(valid.view(M, S), R_tot.view(M, S), torch.full((M, S), -1e9, device=device))
                has_any = valid.view(M, S).any(dim=1)
                best_s = torch.argmax(R_ms, dim=1)
                U_best = U_cand[torch.arange(M, device=device), best_s, :, :]
                U_inc = torch.where(has_any.view(M, 1, 1), U_best, U_inc)

            act_chunk = torch.einsum("hk,mka->mha", B_basis[:replan_every], U_inc).cpu().numpy()
            U_inc = shift_spline_knots_batch(U_inc, replan_every, H, K_kn, B_basis)

        n_exec = min(replan_every, total_ticks - t_tick)
        for s_i in range(n_exec):
            cur_tick = t_tick + s_i
            for m, tk in enumerate(tasks):
                ce = cpu_envs[m]
                c_now = compute_com_cpu(ce, basis.body_ids, basis.body_masses_norm)
                q_logs[m].append(ce.data.qpos.astype(np.float32).copy())
                com_logs[m].append(c_now.astype(np.float32).copy())
                xt_logs[m].append(xt_boxes[m][0].astype(np.float32).copy())

                fw_c, pen_L, _ = step_cpu_with_hard_tube_3L(
                    ce, act_chunk[m, s_i], xt_boxes[m], tk["v_mps"] * tk["u_dir"], pg_boxes[m],
                    phys_gids, stepper.geom_bids, stepper.robot_bids,
                    stepper.rbounds_np, stepper.kp_np, stepper.kd_np, n0, r_tube_m, stepper.F0, L,
                )
                fw_logs[m].append(fw_c)
                pen_logs[m].append(pen_L)
                if cur_tick >= settle_ticks:
                    tau_j = ce.data.qfrc_actuator[j_dadr]
                    qd_j = ce.data.qvel[j_dadr]
                    mech_j_ss[m] += float(np.sum(np.abs(tau_j) * np.abs(qd_j))) * dt

        if (t_tick + n_exec) % 150 == 0 or (t_tick + n_exec) >= total_ticks:
            log(f"  [Gate 2 MJPC 3L] tick {t_tick + n_exec:3d}/{total_ticks} | elapsed={time.perf_counter()-t0:.1f}s")

    records: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    film_rows: list[Image.Image] = []
    ss_dur_s = (total_ticks - settle_ticks) * dt

    for m, tk in enumerate(tasks):
        qa = np.stack(q_logs[m], axis=0)
        ca = np.stack(com_logs[m], axis=0)
        xta = np.stack(xt_logs[m], axis=0)
        fwa = np.array(fw_logs[m], dtype=np.float32)
        pena = np.array(pen_logs[m], dtype=np.float32)

        disp_ss = ca[-1].astype(np.float64) - ca[settle_ticks].astype(np.float64)
        proj_ss_m = float(np.dot(disp_ss, tk["u_dir"]))
        proj_tot_m = float(np.dot(ca[-1].astype(np.float64) - ca[0].astype(np.float64), tk["u_dir"]))
        v_ss = proj_ss_m / max(ss_dur_s, 1e-6)

        fw_ss = fwa[settle_ticks:]
        mean_fw_ss = float(np.mean(fw_ss))
        zero_wall_pct_ss = float(100.0 * np.mean(fw_ss <= 1e-4))
        max_pen_cm = float(np.max(pena) * L * 100.0)
        mean_z_ss = float(np.mean(ca[settle_ticks:, 2]))
        cot_passive = mech_j_ss[m] / max(stepper.F0 * max(proj_ss_m, 0.05), 1e-6)

        # Speed is physically feasible & self-propelled if steady wall push `<F_wall> <= 0.02 BW` and `>= 95%` ticks have `F_wall == 0`!
        feasible_self_propelled = bool(mean_fw_ss <= 0.02 and zero_wall_pct_ss >= 95.0 and v_ss >= 0.75 * tk["v_mps"])

        rec = {
            "task_id": m,
            "seed_name": tk["seed_name"],
            "froude_label": tk["froude_label"],
            "target_v_froude": tk["v_froude"],
            "target_v_mps": round(tk["v_mps"], 4),
            "total_travel_30s_m": round(proj_tot_m, 3),
            "steady_travel_20s_m": round(proj_ss_m, 3),
            "steady_v_mps": round(v_ss, 4),
            "steady_mean_fwall_bw": round(mean_fw_ss, 4),
            "steady_zero_wall_pct": round(zero_wall_pct_ss, 2),
            "max_wall_pen_cm": round(max_pen_cm, 2),
            "steady_mean_com_z_m": round(mean_z_ss, 3),
            "passive_mech_cot": round(cot_passive, 3),
            "feasible_self_propelled": feasible_self_propelled,
        }
        records.append(rec)
        st = "SELF_PROPELLED_0_WALL" if feasible_self_propelled else ("PARTIAL_ASSIST" if zero_wall_pct_ss >= 50.0 else "PUSHED_BY_WALL")
        log(
            f"  [{m:02d} {tk['seed_name']:6s} | {tk['froude_label']:7s} ({tk['v_mps']:4.2f}m/s)] -> "
            f"v_ss={v_ss:4.2f}m/s ({proj_tot_m:5.1f}m/30s) | <Fw>={mean_fw_ss:.3f}BW ({zero_wall_pct_ss:5.1f}% 0-wall) | "
            f"z={mean_z_ss:.2f}m | CoT={cot_passive:.2f} [{st}]"
        )
        title = (
            f"[{tk['seed_name']} | {tk['froude_label']}={tk['v_mps']:.2f}m/s] "
            f"v_ss={v_ss:.2f}m/s ({proj_tot_m:.1f}m/30s) | <Fw>={mean_fw_ss:.3f}BW ({zero_wall_pct_ss:.0f}% free) [{st}]"
        )
        subt = f"R_tube={r_tube_m:.2f}m (3.0L) Never-Released Hard Tube | meanZ={mean_z_ss:.2f}m | maxPen={max_pen_cm:.1f}cm | CoT={cot_passive:.2f}"
        entries.append({
            "id": m,
            "qpos": qa,
            "pt": ca,
            "tgt": xta,
            "category": f"mjpc_3L_{tk['seed_name'].lower()}",
            "title": title,
            "subtitle": subt,
            "steps": len(qa),
        })
        film_rows.append(
            render_hard_tube_3L_filmstrip_row(
                cpu_ref.model, qa, ca, xta, fwa, r_tube_m, tk["u_dir"], dt, title, subt, n_cols=8
            )
        )

    save_playable_bundle_atomic(OUT_DIR / "mjpc_3L_hard_tube_7speeds.npz", robot, entries)
    render_feasibility_scan_chart(records, v0, r_tube_m, "Gate 2 MJPC (argmax) in R=3.0L Hard Tube", OUT_DIR / "visual_mjpc_3L_feasibility.png")

    sheet = Image.new("RGB", (film_rows[0].width, sum(r.height for r in film_rows)), (12, 15, 20))
    y = 0
    for r_im in film_rows:
        sheet.paste(r_im, (0, y))
        y += r_im.height
    sheet.save(OUT_DIR / "visual_mjpc_3L_filmstrip.png")

    rep = {
        "experiment": "gate2_mjpc_3L_hard_tube_7speeds",
        "robot": robot,
        "L_span_m": round(L, 4),
        "v0_mps": round(v0, 4),
        "r_tube_m": round(r_tube_m, 4),
        "r_tube_L": round(r_tube_m / L, 3),
        "pain_fatigue_noise": "OFF",
        "elapsed_wall_s": round(time.perf_counter() - t0, 2),
        "feasible_self_propelled_count": sum(1 for r in records if r["feasible_self_propelled"]),
        "records": records,
    }
    (OUT_DIR / "MJPC_3L_TUBE_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    log(f"[GATE 2 MJPC 3L COMPLETE] Self-propelled={rep['feasible_self_propelled_count']}/{M} in {rep['elapsed_wall_s']:.1f}s")

    for ce in cpu_envs:
        ce.close()
    cpu_ref.close()


if __name__ == "__main__":
    main()
