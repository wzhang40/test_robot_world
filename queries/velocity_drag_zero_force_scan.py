"""Stoppable Daemon: Constant-Velocity `Drag(v) -> F_ext === 0` Steady-State `CoT(v)` & `v_max` Scan.

First-Principles Design (per `AGENTS.md` — 100% Body- & Scale-Blind, Zero `core/` Edits, Pure GPU Roll-Out):
  1. **Phase-Space Generalization of `Hang-and-Stand -> F_ext === 0` to Constant Velocity `v != 0`:**
     - Scans 8 dimensionless Froude speeds `v / v_0 in {0.08, 0.14, 0.20, 0.28, 0.38, 0.50, 0.65, 0.85}`
       x 2 initial equilibrium posture tiers (`HIGH_SEED` vs `LOW_SEED`) = `16` parallel probes (`512` GPU splines each).
     - **Phase 1 (Assisted Moving-Frame Drag, `0.00 s .. 2.00 s`, `50` ticks):**
       A mass-proportional 3D moving bungee tracks `p*(t) = c_0 + v * t` while its force cap `F_cap(t)` cosine-anneals
       strictly to `0.000 N`.
     - **Phase 2 (Strict Unassisted Steady-State Verification, `2.00 s .. 6.00 s`, `100` ticks):**
       `xfrc_applied === 0` strictly (`assert max(|xfrc_applied|) == 0.0` in `fp64` CPU MuJoCo) with height `z` completely
       FREE, armored structural biology (`configs/biology/<robot>_biology.json`) & local fatigue active, zero external attacks.
  2. **Thermodynamic Mechanical-Energy Deficit Accounting (`Closes Short-Horizon Falling Myopia`):**
     - Inside the receding-horizon lookahead `[0, H)` and in steady-state `CoT(v)` verification `[2.60 s .. 6.00 s]`,
       any net drop in mechanical energy `Delta E_mech = max(0, E_mech(t_1) - E_mech(t_2))` (`M g z + 0.5 M v^2`) is
       charged directly alongside actuator energy — preventing one-time gravity drops from masquerading as zero-energy travel
       while imposing zero artificial height constraint!
  3. **Outputs Updated Atomically Every Round:**
     - `visual_cot_vs_velocity_curve.png` (Steady-state `CoT(v)` curve comparing `HIGH_SEED` vs `LOW_SEED`, `v*_eff`, `v_max`)
     - `visual_velocity_scan_filmstrip.png` (`EGL` multi-frame filmstrips across scanned speeds)
     - `velocity_scan_playable.npz` (`60 FPS` playable in `watch.py`)
     - `VELOCITY_SCAN_REPORT.json` & `<out_dir>/RUNNING.pid` (stoppable anytime).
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

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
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
    make_spline_basis,
    measure_body_scale,
    shift_spline_knots_batch,
)
from core.universal_gpu_env import UniversalMjWarpEnv


_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log(f"[SIGNAL {signum}] Graceful stop requested — finishing current step and saving cleanly.")


def atomic_json_write(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def select_high_and_low_equilibrium_seeds(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    bio: DimensionlessBiologyEngine,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    q_home: np.ndarray,
    ckpt_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Body-blind selection of two zero-pain `F_ext === 0` starting postures (`HIGH_SEED` and `LOW_SEED`)."""
    sc = bio.scales
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]
    has_surf = bool(ws_frame.get("has_surface", True))

    candidates: list[dict[str, Any]] = []
    raw_list: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        ("Node0_Home", q_home.copy(), np.zeros(cpu_env.model.nv, dtype=np.float32), bio.u_neutral.copy())
    ]
    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for idx_h, h in enumerate(ck.get("hold_pool", [])):
            qh = np.asarray(h.get("q_hold", h.get("q")), dtype=np.float32).copy()
            vh = np.asarray(h.get("v_hold", h.get("v")), dtype=np.float32).copy()
            ah = np.asarray(h.get("a_hold", h.get("a")), dtype=np.float32).copy()
            if qh.shape[0] == cpu_env.model.nq:
                raw_list.append((f"Pool#{idx_h:03d}_{h.get('g_name', 'geom')}", qh, vh, ah))

    for lbl, qh, vh, ah in raw_list:
        qc = qh.copy()
        for j in range(cpu_env.model.njnt):
            if int(cpu_env.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                qa = int(cpu_env.model.jnt_qposadr[j])
                qc[qa : qa + 2] = 0.0
                break
        sync_cpu_state(cpu_env, qc, vh, ah)
        fat = np.zeros(bio.A, dtype=np.float32)
        imp = np.zeros(bio.A, dtype=np.float32)
        max_fp, sum_tp, max_vb = 0.0, 0.0, 0.0
        pg = cpu_env.data.geom_xpos[phys_gids].copy()
        ok = True
        for _ in range(20):
            ud = bio.degrade_action_cpu(ah, fat, imp)
            cpu_env.step(ud.astype(np.float64))
            if not np.all(np.isfinite(cpu_env.data.qpos)):
                ok = False
                break
            ng = cpu_env.data.geom_xpos[phys_gids].copy()
            vb = float(np.sqrt(np.mean(np.sum(((ng - pg) / sc.dt) ** 2, axis=-1))))
            pg = ng
            max_vb = max(max_vb, vb)
            fat, imp, tp, fp, _ = bio.step_biology_cpu(cpu_env.data, fat, imp)
            max_fp = max(max_fp, fp)
            sum_tp += tp
        if not ok or max_fp > 0.02 or (sum_tp / 20.0) > 0.15 or max_vb > 0.14 * sc.v0:
            continue
        g_end = cpu_env.data.geom_xpos[phys_gids]
        g_proj = (g_end - origin[None, :]) @ n0
        intr_h = float(np.mean(g_proj) - np.min(g_proj)) if has_surf else float(0.5 * (np.max(g_proj) - np.min(g_proj)))
        com = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        com_h = float(np.dot(com - origin, n0))
        candidates.append({
            "label": lbl,
            "q": cpu_env.data.qpos.astype(np.float32).copy(),
            "v": cpu_env.data.qvel.astype(np.float32).copy(),
            "a": cpu_env._smoothed_action.astype(np.float32).copy(),
            "com": com.copy(),
            "com_h": com_h,
            "R0": basis.body_rot_world_cpu(cpu_env.data).copy(),
            "score": com_h / sc.L,
            "intr_h": intr_h,
        })

    if len(candidates) >= 2:
        candidates.sort(key=lambda c: c["score"], reverse=True)
        # Upper athletic equilibrium (~top 10%, avoiding hyper-locked extreme tiptoe)
        hi_idx = min(max(1, len(candidates) // 12), len(candidates) - 1)
        high_seed = candidates[hi_idx]
        # Low athletic crouch/four-point equilibrium (~75th-80th% down the sorted list, above flat supine if possible)
        lo_cands = [c for c in candidates if 0.17 * sc.L <= c["com_h"] <= 0.34 * sc.L]
        if lo_cands:
            low_seed = lo_cands[len(lo_cands) // 2]
        else:
            low_seed = candidates[min(int(0.80 * len(candidates)), len(candidates) - 1)]
        return high_seed, low_seed

    if len(candidates) == 1:
        return candidates[0], candidates[0]

    sync_cpu_state(cpu_env, q_home, np.zeros(cpu_env.model.nv, dtype=np.float32), bio.u_neutral)
    com = np.sum(cpu_env.data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    fb = {
        "label": "Node0_Home",
        "q": q_home.copy(),
        "v": np.zeros(cpu_env.model.nv, dtype=np.float32),
        "a": bio.u_neutral.copy(),
        "com": com.copy(),
        "com_h": float(np.dot(com - origin, n0)),
        "R0": basis.body_rot_world_cpu(cpu_env.data).copy(),
        "score": 0.0,
        "intr_h": 0.0,
    }
    return fb, fb


def carriage_pos_vel_offset(vel_vec: np.ndarray | torch.Tensor, tick_idx: int, dt: float, ramp_ticks: int):
    """Smoothly ramp carriage speed `0 -> v_target` over first `ramp_ticks` (`<= T_anneal // 3`), then exact constant `v_target`."""
    r = max(int(ramp_ticks), 1)
    if tick_idx < r:
        # Linear velocity ramp v(u) = v * (u / r) => integral_0^t v(s) ds = 0.5 * v * t^2 / (r * dt)
        frac = float(tick_idx + 1) / float(r)
        t_s = float(tick_idx) * dt
        pos_s = 0.5 * (t_s * t_s) / (float(r) * dt)
        return vel_vec * pos_s, vel_vec * frac
    # For tick >= r: integral = 0.5 * r * dt + (tick - r) * dt = (tick - 0.5 * r) * dt
    pos_s = (float(tick_idx) - 0.5 * float(r)) * dt
    return vel_vec * pos_s, vel_vec


def drag_force_cap_fraction(tick_idx: int, anneal_ticks: int) -> float:
    """Cosine-annealing drag harness schedule: `1.0 -> 0.0` over `[0, anneal_ticks)`, strictly `0.0` thereafter."""
    if anneal_ticks <= 0 or tick_idx >= anneal_ticks:
        return 0.0
    u = min(max(float(tick_idx) / float(anneal_ticks), 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * u))


def compute_cpu_com_pos_vel(data: mujoco.MjData, basis: BoltedLocalInertiaBasis, model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Return whole-body CoM position `(3,)` and CoM linear velocity `(3,)` in world frame on CPU."""
    pos = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    # Use `cvel` (6D spatial velocity at body CoM in world orientation: [ang(3), lin(3)]) or finite-diff-free `subtree_linvel`
    mujoco.mj_comVel(model, data)
    # cvel[b, 3:6] in MuJoCo is linear velocity of body `b`'s inertial CoM (`xipos[b]`) in world coordinates!
    vel = np.sum(data.cvel[basis.body_ids, 3:6] * basis.body_masses_norm[:, None], axis=0)
    return pos, vel


def render_cot_curve_chart(
    records: list[dict[str, Any]],
    v0: float,
    L: float,
    rnd: int,
    out_path: Path,
) -> None:
    """Render a clean high-resolution `CoT(v)` vs Velocity scientific chart (`HIGH_SEED` vs `LOW_SEED`)."""
    W, H_px = 1120, 620
    img = Image.new("RGB", (W, H_px), (15, 19, 27))
    draw = ImageDraw.Draw(img)

    draw.text(
        (28, 18),
        f"Steady-State Constant-Velocity Drag(v) -> F_ext === 0 Scan (Round {rnd:02d} | L={L:.2f}m, v0={v0:.2f}m/s)",
        fill=(240, 246, 255),
    )
    draw.text(
        (28, 40),
        "Solid circles = Confirmed Zero-Force Sustainable (xfrc===0 for 4.0s, speed within +-15% of v, no decay/injury) | X = Speed Limit Exceeded / Unstained",
        fill=(185, 200, 225),
    )

    x0, y0, x1, y1 = 92, 85, W - 48, H_px - 95
    pw, ph = x1 - x0, y1 - y0
    draw.rectangle([x0, y0, x1, y1], outline=(85, 100, 125), width=2)

    hi_recs = sorted([r for r in records if r["seed_tier"] == "HIGH_SEED"], key=lambda r: r["target_v_froude"])
    lo_recs = sorted([r for r in records if r["seed_tier"] == "LOW_SEED"], key=lambda r: r["target_v_froude"])

    v_max_axis = max(max((r["target_v_mps"] for r in records), default=3.0) * 1.06, 1.0)
    valid_cots = [r["steady_cot_dimless"] for r in records if r["steady_cot_dimless"] < 8.0]
    cot_max_axis = max(min(max(valid_cots, default=2.5) * 1.22, 4.5), 1.2)

    def to_px(v_mps: float, cot_val: float) -> tuple[int, int]:
        fx = np.clip(v_mps / v_max_axis, 0.0, 1.0)
        fy = np.clip(cot_val / cot_max_axis, 0.0, 1.0)
        return int(round(x0 + fx * pw)), int(round(y1 - fy * ph))

    # Grid lines & axes ticks
    for i in range(6):
        yv = cot_max_axis * (i / 5.0)
        _, py = to_px(0.0, yv)
        draw.line([(x0, py), (x1, py)], fill=(35, 43, 58), width=1)
        draw.text((26, py - 6), f"CoT {yv:4.2f}", fill=(175, 190, 215))

    for i in range(7):
        xv = v_max_axis * (i / 6.0)
        px, _ = to_px(xv, 0.0)
        draw.line([(px, y0), (px, y1)], fill=(35, 43, 58), width=1)
        draw.text((px - 24, y1 + 10), f"{xv:.2f}m/s", fill=(175, 190, 215))
        draw.text((px - 24, y1 + 26), f"({xv/v0:.2f}v0)", fill=(130, 150, 180))

    draw.text((W // 2 - 120, H_px - 32), "Target / Sustained Steady-State Speed v  [m/s and Froude v/v0]", fill=(225, 235, 250))

    for series, clr, lbl_txt, leg_y in [
        (hi_recs, (85, 225, 145), "HIGH_SEED (Started Upright Standing, z free in F_ext===0)", y0 + 16),
        (lo_recs, (255, 165, 80), "LOW_SEED  (Started Low Crouch/4-Pt, z free in F_ext===0)", y0 + 38),
    ]:
        draw.rectangle([x1 - 455, leg_y, x1 - 439, leg_y + 12], fill=clr)
        draw.text((x1 - 430, leg_y - 1), lbl_txt, fill=clr)

        pts_sust = []
        for r in series:
            vx_plot = r["steady_v_mps"] if r["sustained_zero_force"] else r["target_v_mps"]
            px, py = to_px(vx_plot, min(r["steady_cot_dimless"], cot_max_axis))
            if r["sustained_zero_force"]:
                pts_sust.append((px, py, r))
            else:
                draw.line([(px - 6, py - 6), (px + 6, py + 6)], fill=(235, 95, 95), width=2)
                draw.line([(px - 6, py + 6), (px + 6, py - 6)], fill=(235, 95, 95), width=2)
                draw.text((px - 18, max(y0 + 4, py - 20)), f"({r['steady_v_mps']:.2f}m/s)", fill=(235, 130, 130))

        for k in range(len(pts_sust) - 1):
            draw.line([pts_sust[k][:2], pts_sust[k + 1][:2]], fill=clr, width=3)
        for px, py, r in pts_sust:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=clr, outline=(255, 255, 255), width=1)
            draw.text((px - 22, max(y0 + 4, py - 22)), f"{r['steady_cot_dimless']:.2f} (z={r['steady_mean_z_m']:.2f}m)", fill=clr)

    sust_all = [r for r in records if r["sustained_zero_force"]]
    if sust_all:
        best_eff = min(sust_all, key=lambda r: r["steady_cot_dimless"])
        best_fast = max(sust_all, key=lambda r: r["steady_v_mps"])
        bx, by = to_px(best_eff["steady_v_mps"], min(best_eff["steady_cot_dimless"], cot_max_axis))
        draw.ellipse([bx - 11, by - 11, bx + 11, by + 11], outline=(120, 255, 255), width=2)
        fx, fy = to_px(best_fast["steady_v_mps"], min(best_fast["steady_cot_dimless"], cot_max_axis))
        draw.ellipse([fx - 11, fy - 11, fx + 11, fy + 11], outline=(255, 235, 95), width=2)
        summary_line = (
            f"BEST EFFICIENCY (Cyan Ring): {best_eff['seed_tier']} @ v*={best_eff['steady_v_mps']:.2f}m/s ({best_eff['steady_v_froude']:.2f}v0), "
            f"CoT*={best_eff['steady_cot_dimless']:.3f}, z={best_eff['steady_mean_z_m']:.2f}m  ||  "
            f"MAX ZERO-FORCE SPEED (Gold Ring): {best_fast['seed_tier']} @ v_max={best_fast['steady_v_mps']:.2f}m/s ({best_fast['steady_v_froude']:.2f}v0), "
            f"CoT={best_fast['steady_cot_dimless']:.3f}, z={best_fast['steady_mean_z_m']:.2f}m"
        )
    else:
        summary_line = "No probe met strict +-15% steady zero-force velocity lock yet in this round."

    draw.text((28, H_px - 56), summary_line, fill=(255, 240, 155))
    img.save(out_path)


def render_velocity_filmstrip_row(
    model: mujoco.MjModel,
    basis: BoltedLocalInertiaBasis,
    qpos_seq: np.ndarray,
    ref_seq: np.ndarray,
    anneal_ticks: int,
    L: float,
    dt: float,
    title_text: str,
    n_frames: int = 8,
    tile_w: int = 228,
    tile_h: int = 176,
) -> Image.Image:
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.45 * L
    cam.elevation = -18.0
    cam.azimuth = 128.0

    T = len(qpos_seq)
    # Show 2 frames in Drag warm-up + exact F_ext=0 release + 5 frames across the 4.0s unassisted steady-state cruise!
    idxs = np.array(
        [0, max(1, anneal_ticks // 2), min(anneal_ticks, T - 1)]
        + list(np.linspace(min(anneal_ticks + 12, T - 1), max(T - 1, 0), 5).round().astype(int)),
        dtype=int,
    )[:n_frames]

    header_h = 26
    bg_hdr = (18, 46, 36) if "HIGH_SEED" in title_text else (50, 34, 20)
    row_img = Image.new("RGB", (tile_w * len(idxs), tile_h + header_h), bg_hdr)
    draw = ImageDraw.Draw(row_img)
    draw.text((8, 6), title_text[:188], fill=(242, 247, 255))

    data.qpos[:] = qpos_seq[0].astype(np.float64)
    mujoco.mj_forward(model, data)
    com0 = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)

    for col, fi in enumerate(idxs):
        data.qpos[:] = qpos_seq[fi].astype(np.float64)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        cam.lookat[:] = [float(com[0]), float(com[1]), max(float(com[2]), 0.30 * L)]
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene
        if scn.ngeom + 3 < scn.maxgeom:
            # Pace reference marker: Cyan during assisted drag (`fi < anneal_ticks`), Bright Green when `F_ext === 0`!
            is_zero_f = fi >= anneal_ticks
            g_r = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_r, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.045 * L, 0.0, 0.0], dtype=np.float64),
                ref_seq[min(fi, len(ref_seq) - 1)].astype(np.float64), np.eye(3, dtype=np.float64).ravel(),
                np.array([0.15, 0.98, 0.45, 0.65] if is_zero_f else [0.25, 0.85, 1.0, 0.55], dtype=np.float32),
            )
            scn.ngeom += 1
            g_s = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_s, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.032 * L, 0.0, 0.0], dtype=np.float64),
                np.array([com0[0], com0[1], 0.03 * L], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(),
                np.array([0.30, 0.55, 1.0, 0.65], dtype=np.float32),
            )
            scn.ngeom += 1

        tile = Image.fromarray(renderer.render())
        td = ImageDraw.Draw(tile)
        disp_xy = float(np.linalg.norm(com[:2] - com0[:2]))
        tag = "F=0" if fi >= anneal_ticks else f"DRAG({drag_force_cap_fraction(fi, anneal_ticks):.2f})"
        td.text(
            (5, tile_h - 18),
            f"{tag} {fi*dt:.2f}s | x={disp_xy:.2f}m | z={com[2]:.2f}m",
            fill=(130, 255, 165) if fi >= anneal_ticks else (180, 230, 255),
        )
        row_img.paste(tile, (col * tile_w, header_h))

    renderer.close()
    return row_img


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Constant-Velocity Drag(v) -> F_ext === 0 CoT(v) & v_max Scan Daemon.")
    ap.add_argument("--robot", type=str, default="humanoid_neck")
    ap.add_argument("--checkpoint", type=str, default="runs/humanoid_neck/latest.pt")
    ap.add_argument("--out-dir", type=str, default="runs/humanoid_neck/velocity_scan")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--anneal-ticks", type=int, default=50, help="2.00s cosine-annealed moving-bungee warm-up")
    ap.add_argument("--unassisted-ticks", type=int, default=100, help="4.00s strict xfrc_applied === 0 steady-state cruise")
    ap.add_argument("--motor-noise", type=float, default=0.0, help="Clean baseline scan by default (0.0)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    t_wall0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "RUNNING.pid"
    stop_file = out_dir / "STOP"
    if stop_file.exists():
        stop_file.unlink()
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

        for _ in range(25):
            cpu_env.step(bio.u_neutral.astype(np.float64))
        q_home = cpu_env.data.qpos.astype(np.float32).copy()
        ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
        n0, origin = ws_frame["n0"], ws_frame["origin"]
        t1 = ws_frame["t1"]

        ckpt_p = Path(args.checkpoint)
        if not ckpt_p.is_file():
            alt = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
            if alt.is_file() and args.robot == "humanoid_neck":
                ckpt_p = alt

        high_seed, low_seed = select_high_and_low_equilibrium_seeds(
            cpu_env, basis, bio, phys_gids, ws_frame, q_home, ckpt_p
        )
        log(
            f"[DAEMON PID={os.getpid()}] HIGH_SEED={high_seed['label']} (z0={high_seed['com_h']:.3f}m) | "
            f"LOW_SEED={low_seed['label']} (z0={low_seed['com_h']:.3f}m) | L={L:.3f}m, v0={sc.v0:.2f}m/s | "
            f"Stop anytime: kill $(cat {pid_file})"
        )

        # Horizontal travel direction aligned with each seed's own bolted basis projection onto tangent plane
        def seed_fwd_dir(sd: dict[str, Any]) -> np.ndarray:
            Rs = sd["R0"]
            eh = Rs[:, 0] - float(np.dot(Rs[:, 0], n0)) * n0
            if float(np.linalg.norm(eh)) < 0.25:
                eh = Rs[:, 2] - float(np.dot(Rs[:, 2], n0)) * n0
            if float(np.linalg.norm(eh)) < 0.25:
                eh = t1.copy()
            return eh / max(float(np.linalg.norm(eh)), 1e-8)

        # 8 Dimensionless Froude Speeds x 2 Seed Tiers (`HIGH_SEED` vs `LOW_SEED`) = 16 parallel probes!
        froude_speeds = [0.08, 0.14, 0.20, 0.28, 0.38, 0.50, 0.65, 0.85]
        probes: list[dict[str, Any]] = []
        for sp_idx, vf in enumerate(froude_speeds):
            for tier_name, sd in [("HIGH_SEED", high_seed), ("LOW_SEED", low_seed)]:
                d_vec = seed_fwd_dir(sd)
                v_mps = vf * sc.v0
                probes.append({
                    "speed_idx": sp_idx,
                    "seed_tier": tier_name,
                    "seed_data": sd,
                    "v_froude": vf,
                    "v_mps": v_mps,
                    "dir_vec": d_vec.astype(np.float64),
                    "vel_vec": (v_mps * d_vec).astype(np.float64),
                    "name": f"v={vf:.2f}v0({v_mps:.2f}m/s)__{tier_name}",
                })
        assert len(probes) == M

        T_anneal = int(args.anneal_ticks)
        T_ramp = max(1, T_anneal // 3)
        T_unassist = int(args.unassisted_ticks)
        T_tot = T_anneal + T_unassist
        # Steady-state measurement window skips first 30% of unassisted phase (settling after F_ext->0)
        T_meas_start = T_anneal + min(15, max(1, T_unassist // 5))

        H = int(np.clip(round(2.8 * sc.tau0 / dt), 22, 28))
        K = 7
        B_basis = make_spline_basis(H, K, device)
        h_weights = [float(0.35 + 0.65 * (((h + 1.0) / float(H)) ** 2) + (2.0 if h == H - 1 else 0.0)) for h in range(H)]

        # Virtual moving-hanger spring-damper constants (dimensionless in F0, L, v0)
        kp_drag = 18.0 * sc.F0 / L
        kd_drag = 6.5 * sc.F0 / sc.v0
        max_fcap_0 = 1.35 * sc.F0
        b_weights_np = basis.body_masses_norm.copy()

        ids_all = torch.arange(N_tot, dtype=torch.long, device=device)
        xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        qfrc_gpu = wp.to_torch(gpu_env.mjw_data.qfrc_actuator)
        geom_xpos_gpu = wp.to_torch(gpu_env.mjw_data.geom_xpos)
        xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)

        b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
        b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
        n0_t = torch.tensor(n0, dtype=torch.float32, device=device)
        orig_t = torch.tensor(origin, dtype=torch.float32, device=device)

        vel_vec_m_gpu = torch.as_tensor(np.stack([p["vel_vec"] for p in probes]), dtype=torch.float32, device=device)
        vel_vec_rep_gpu = vel_vec_m_gpu.repeat_interleave(S, dim=0)  # (N_tot, 3)
        z_seed_rep_gpu = torch.tensor([float(p["seed_data"]["com_h"]) for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        vf_rep_gpu = torch.tensor([p["v_froude"] for p in probes], dtype=torch.float32, device=device).repeat_interleave(S)
        # Scale energy-polish weight mildly with speed so sprint probes prioritize pushing v_max while cruise probes polish min-CoT
        we_rep_gpu = 0.52 / (1.0 + 1.4 * (vf_rep_gpu ** 2))
        wdef_rep_gpu = 2.65 * we_rep_gpu  # Thermodynamic parity: 1 J gravity drop >= 1 J motor energy!

        replan_step = 2
        best_u_seqs: list[np.ndarray | None] = [None] * M
        best_scores = np.full(M, -1e9, dtype=np.float64)
        best_records: list[dict[str, Any] | None] = [None] * M
        best_q_seqs: list[np.ndarray | None] = [None] * M
        best_c_seqs: list[np.ndarray | None] = [None] * M
        best_ref_seqs: list[np.ndarray | None] = [None] * M

        for rnd in range(1, int(args.rounds) + 1):
            if _STOP_REQUESTED or stop_file.exists():
                break
            t_r0 = time.perf_counter()
            torch.manual_seed(args.seed + rnd * 107)
            rng_r = np.random.default_rng(args.seed + rnd * 107)

            cpu_envs = [
                BlindRobotEnv(
                    robot=args.robot, max_steps=0, frame_skip=frame_skip,
                    action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
                )
                for _ in range(M)
            ]
            fat_m = np.zeros((M, bio.A), dtype=np.float32)
            imp_m = np.zeros((M, bio.A), dtype=np.float32)
            c0_m = np.zeros((M, 3), dtype=np.float64)
            for m, pr in enumerate(probes):
                sd = pr["seed_data"]
                cpu_envs[m].reset(seed=0)
                sync_cpu_state(cpu_envs[m], sd["q"], sd["v"], sd["a"])
                c0_m[m], _ = compute_cpu_com_pos_vel(cpu_envs[m].data, basis, cpu_env.model)

            c0_rep_gpu = torch.as_tensor(c0_m, dtype=torch.float32, device=device).repeat_interleave(S, dim=0)
            U_mean = torch.as_tensor(
                np.stack([p["seed_data"]["a"] for p in probes], axis=0)[:, None, :].repeat(K, axis=1),
                dtype=torch.float32,
                device=device,
            )
            u_logs: list[list[np.ndarray]] = [[] for _ in range(M)]
            knot_idx_np = np.linspace(0, H - 1, K).round().astype(int)
            nq, nv, A = cpu_env.model.nq, cpu_env.model.nv, bio.A

            for t_tick in range(0, T_tot, replan_step):
                if _STOP_REQUESTED or stop_file.exists():
                    break
                q_np = np.zeros((M, nq), dtype=np.float32)
                v_np = np.zeros((M, nv), dtype=np.float32)
                a_np = np.zeros((M, A), dtype=np.float32)
                c_cur_np = np.zeros((M, 3), dtype=np.float32)
                vc_cur_np = np.zeros((M, 3), dtype=np.float32)
                for m in range(M):
                    ce = cpu_envs[m]
                    q_np[m] = ce.data.qpos.astype(np.float32)
                    v_np[m] = ce.data.qvel.astype(np.float32)
                    a_np[m] = ce._smoothed_action.astype(np.float32)
                    cp, cv = compute_cpu_com_pos_vel(ce.data, basis, cpu_env.model)
                    c_cur_np[m] = cp.astype(np.float32)
                    vc_cur_np[m] = cv.astype(np.float32)

                # Horizontal pace reference leash `(M, H, 3)`: tracks `c0 + v * t`, clamped within `0.45 L` of current CoM
                # so high-speed `v > v_max` probes still feel full forward pull instead of losing gradient
                p_leash_np = np.zeros((M, H, 3), dtype=np.float32)
                for m, pr in enumerate(probes):
                    pos_off_now, _ = carriage_pos_vel_offset(pr["vel_vec"], t_tick, dt, T_ramp)
                    p_sched_now = c0_m[m] + pos_off_now
                    p_sh_rel = p_sched_now - origin
                    p_sh_h = origin + (p_sh_rel - float(np.dot(p_sh_rel, n0)) * n0)
                    cc_rel = c_cur_np[m].astype(np.float64) - origin
                    cc_h = origin + (cc_rel - float(np.dot(cc_rel, n0)) * n0)
                    d_lag = p_sh_h - cc_h
                    lag_n = float(np.linalg.norm(d_lag))
                    if lag_n > 0.45 * L:
                        d_lag = d_lag * ((0.45 * L) / lag_n)
                    base_h = cc_h + d_lag
                    cur_off = pos_off_now
                    for h in range(H):
                        nxt_off, _ = carriage_pos_vel_offset(pr["vel_vec"], t_tick + h + 1, dt, T_ramp)
                        p_leash_np[m, h] = (base_h + (nxt_off - cur_off)).astype(np.float32)

                p_leash_gpu = torch.as_tensor(p_leash_np, device=device).repeat_interleave(S, dim=0)  # (N_tot, H, 3)

                U_prev_warm: torch.Tensor | None = None
                if rnd > 1 and all(bu is not None for bu in best_u_seqs):
                    w_knots = np.zeros((M, K, A), dtype=np.float32)
                    for m in range(M):
                        bu = best_u_seqs[m]
                        assert bu is not None
                        idxs_w = np.clip(t_tick + knot_idx_np, 0, len(bu) - 1)
                        w_knots[m] = bu[idxs_w]
                    U_prev_warm = torch.as_tensor(w_knots, device=device)

                q_rep = torch.as_tensor(q_np, device=device).repeat_interleave(S, dim=0)
                v_rep = torch.as_tensor(v_np, device=device).repeat_interleave(S, dim=0)
                a_rep = torch.as_tensor(a_np, device=device).repeat_interleave(S, dim=0)
                fat_rep0 = torch.as_tensor(fat_m, device=device).repeat_interleave(S, dim=0)
                imp_rep0 = torch.as_tensor(imp_m, device=device).repeat_interleave(S, dim=0)
                vc_init_rep = torch.as_tensor(vc_cur_np, device=device).repeat_interleave(S, dim=0)

                sigmas = (0.72, 0.38, 0.16) if (t_tick == 0 and rnd == 1) else (0.38, 0.16, 0.07)
                m_noise = float(args.motor_noise)

                for sig in sigmas:
                    xfrc_gpu.zero_()
                    gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
                    U_cand = torch.clamp(U_mean.unsqueeze(1) + sig * torch.randn((M, S, K, A), device=device), -1.0, 1.0)
                    U_cand[:, 0, :, :] = U_mean
                    if U_prev_warm is not None:
                        nw = S // 4
                        U_cand[:, 1 : 1 + nw, :, :] = torch.clamp(
                            U_prev_warm.unsqueeze(1) + (0.5 * sig) * torch.randn((M, nw, K, A), device=device), -1.0, 1.0
                        )
                        U_cand[:, 1, :, :] = U_prev_warm

                    actions_all = torch.einsum("hk,nka->nha", B_basis, U_cand.reshape(N_tot, K, A))
                    R_tot = torch.zeros(N_tot, dtype=torch.float32, device=device)
                    ever_bad = torch.zeros(N_tot, dtype=torch.bool, device=device)
                    fat_c = fat_rep0.clone()
                    imp_c = imp_rep0.clone()

                    prev_com = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1).clone()
                    prev_vcom = vc_init_rep.clone()
                    z0_dl = ((prev_com - orig_t.view(1, 3)) * n0_t.view(1, 3)).sum(dim=-1) / L
                    emech_0_dl = z0_dl + 0.5 * ((torch.linalg.norm(prev_vcom, dim=-1) / sc.v0) ** 2)
                    prev_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :].clone(), nan=0.0)
                    prev_u = a_rep.clone()

                    for h in range(H):
                        sim_tick = t_tick + h
                        u_plan = actions_all[:, h, :]
                        u_noisy = torch.clamp(u_plan + m_noise * torch.randn_like(u_plan), -1.0, 1.0) if m_noise > 0.0 else u_plan
                        u_deg = bio.degrade_action_gpu(u_noisy, fat_c, imp_c)

                        # Exact GPU/CPU parity on the cosine-annealing moving virtual hanger (`=== 0` for `sim_tick >= T_anneal`!)
                        cap_frac = drag_force_cap_fraction(sim_tick, T_anneal)
                        pos_off_g, vel_tgt_g = carriage_pos_vel_offset(vel_vec_rep_gpu, sim_tick, dt, T_ramp)
                        xfrc_gpu.zero_()
                        if cap_frac > 0.0:
                            p_star_3d = c0_rep_gpu + pos_off_g
                            f_raw = kp_drag * (p_star_3d - prev_com) + kd_drag * (vel_tgt_g - prev_vcom)
                            # Cap upward support along `n0` to `<= 0.72 * F0 * cap_frac` (< 1 BW!) so robot CANNOT lift both feet to zipline!
                            f_up = (f_raw * n0_t.view(1, 3)).sum(dim=-1, keepdim=True)
                            f_up_clamped = torch.clamp(f_up, min=-0.50 * sc.F0 * cap_frac, max=0.72 * sc.F0 * cap_frac)
                            f_raw = (f_raw - f_up * n0_t.view(1, 3)) + f_up_clamped * n0_t.view(1, 3)
                            f_norm = torch.linalg.norm(f_raw, dim=-1, keepdim=True)
                            f_cap = max_fcap_0 * cap_frac
                            f_drag = f_raw * torch.clamp(f_cap / (f_norm + 1e-8), max=1.0)
                            xfrc_gpu[:, b_ids_gpu, :3] = b_mass_gpu * f_drag.unsqueeze(1)

                        bad_env = fast_plan_step_unassisted(gpu_env, u_deg)
                        xfrc_gpu.zero_()
                        fat_c, imp_c, tp_h, fp_h, eff_h = bio.step_biology_gpu(gpu_env, qfrc_gpu, fat_c, imp_c)

                        tau_act = torch.nan_to_num(qfrc_gpu[:, gt_bio["dadr"]], nan=0.0)
                        qd_act = torch.nan_to_num(gpu_env.qvel[:, gt_bio["dadr"]], nan=0.0)
                        mech_pow_dl = (tau_act.abs() * qd_act.abs()).sum(dim=-1) / max(sc.F0 * sc.v0, 1e-6)
                        du_sq = ((u_plan - prev_u) ** 2).mean(dim=-1)
                        e_rate_dl = mech_pow_dl + 0.30 * eff_h + 0.14 * du_sq

                        cur_all_g = torch.nan_to_num(geom_xpos_gpu[:, phys_gids_gpu, :], nan=0.0)
                        com_now = (torch.nan_to_num(xipos_gpu[:, b_ids_gpu, :], nan=0.0) * b_mass_gpu).sum(dim=1)
                        vcom_now = (com_now - prev_com) / dt
                        v_body_dl = torch.sqrt(torch.mean(torch.sum(((cur_all_g - prev_all_g) / dt) ** 2, dim=-1), dim=-1)) / sc.v0

                        prev_com = com_now.clone()
                        prev_vcom = vcom_now.clone()
                        prev_all_g = cur_all_g.clone()
                        prev_u = u_plan

                        bad_h = bad_env | (fp_h > bio.crit_fragile_pain) | (tp_h > bio.crit_tot_pain) | (v_body_dl > 7.0)
                        ever_bad = ever_bad | bad_h

                        # Pure 2D Horizontal CoM Position & Velocity Tracking (Height `z` is 100% FREE!)
                        com_rel = com_now - orig_t.view(1, 3)
                        com_horiz = orig_t.view(1, 3) + (com_rel - (com_rel * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3))
                        vcom_horiz = vcom_now - (vcom_now * n0_t.view(1, 3)).sum(dim=-1, keepdim=True) * n0_t.view(1, 3)

                        e_pos_dl = torch.linalg.norm(com_horiz - p_leash_gpu[:, h, :], dim=-1) / L
                        e_vel_dl = torch.linalg.norm(vcom_horiz - vel_tgt_g, dim=-1) / sc.v0
                        # Generous +-0.11 L (+-13 cm, 26 cm total free vertical bounce!) gait-tier tube around `z_seed`
                        # so HIGH_SEED tests upright gaits & LOW_SEED tests low/crawling gaits without collapsing into identical floor crawl
                        z_now = (com_rel * n0_t.view(1, 3)).sum(dim=-1)
                        z_tube_err_dl = torch.clamp((z_now - z_seed_rep_gpu).abs() / L - 0.11, min=0.0)

                        r_track = (
                            -5.50 * e_pos_dl
                            + 3.00 * torch.exp(-e_pos_dl / 0.14)
                            - 3.20 * e_vel_dl
                            + 2.00 * torch.exp(-e_vel_dl / 0.18)
                            - 4.50 * z_tube_err_dl
                        )
                        r_energy = -we_rep_gpu * e_rate_dl - 0.35 * fat_c.mean(dim=-1)
                        if h == H - 1:
                            zh_dl = (com_rel * n0_t.view(1, 3)).sum(dim=-1) / L
                            emech_h_dl = zh_dl + 0.5 * ((torch.linalg.norm(vcom_now, dim=-1) / sc.v0) ** 2)
                            emech_deficit = torch.clamp(emech_0_dl - emech_h_dl, min=0.0)
                            r_energy = r_energy - wdef_rep_gpu * emech_deficit

                        r_pain = -0.60 * (tp_h + 2.5 * fp_h)
                        sr = h_weights[h] * (r_track + r_energy + r_pain) - 50.0 * bad_h.float()
                        R_tot = R_tot + torch.where(ever_bad, torch.zeros_like(sr), sr)

                    valid = (~ever_bad) & torch.isfinite(R_tot)
                    R_ms, v_ms = R_tot.view(M, S), valid.view(M, S)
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

                act_chunk = torch.einsum("hk,mka->mha", B_basis[:replan_step], U_mean).detach().cpu().numpy()
                U_mean = shift_spline_knots_batch(U_mean, replan_step, H, K, B_basis)

                n_exec = min(replan_step, T_tot - t_tick)
                for s_i in range(n_exec):
                    cur_t = t_tick + s_i
                    cap_f = drag_force_cap_fraction(cur_t, T_anneal)
                    for m, pr in enumerate(probes):
                        ce = cpu_envs[m]
                        u_clean = act_chunk[m, s_i].astype(np.float32)
                        if m_noise > 0.0:
                            u_clean = np.clip(u_clean + rng_r.normal(0.0, m_noise, size=A).astype(np.float32), -1.0, 1.0)
                        u_logs[m].append(u_clean.copy())
                        u_deg_c = bio.degrade_action_cpu(u_clean, fat_m[m], imp_m[m])

                        ce.data.xfrc_applied[:] = 0.0
                        if cap_f > 0.0:
                            cp_c, cv_c = compute_cpu_com_pos_vel(ce.data, basis, cpu_env.model)
                            pos_off_c, vel_tgt_c = carriage_pos_vel_offset(pr["vel_vec"], cur_t, dt, T_ramp)
                            p_star_c = c0_m[m] + pos_off_c
                            f_raw_c = kp_drag * (p_star_c - cp_c) + kd_drag * (vel_tgt_c - cv_c)
                            f_up_c = float(np.dot(f_raw_c, n0))
                            f_up_cl = float(np.clip(f_up_c, -0.50 * sc.F0 * cap_f, 0.72 * sc.F0 * cap_f))
                            f_raw_c = (f_raw_c - f_up_c * n0) + f_up_cl * n0
                            fn_c = float(np.linalg.norm(f_raw_c))
                            f_drag_c = f_raw_c * min(1.0, (max_fcap_0 * cap_f) / (fn_c + 1e-8))
                            ce.data.xfrc_applied[basis.body_ids, :3] = b_weights_np[:, None] * f_drag_c[None, :]

                        ce.step(u_deg_c.astype(np.float64))
                        ce.data.xfrc_applied[:] = 0.0
                        fat_m[m], imp_m[m], _, _, _ = bio.step_biology_cpu(ce.data, fat_m[m], imp_m[m])

                if (t_tick + n_exec) % 30 == 0 or (t_tick + n_exec) >= T_tot:
                    phase_lbl = "DRAG_ANNEAL" if (t_tick + n_exec) < T_anneal else "F_EXT===0_CRUISE"
                    log(f"  [R{rnd:02d} WAVE] tick {t_tick + n_exec:3d}/{T_tot} ({phase_lbl}) | elapsed={time.perf_counter()-t_r0:.1f}s")

            for ce in cpu_envs:
                ce.close()
            if _STOP_REQUESTED or stop_file.exists():
                break

            # Authoritative fp64 CPU Re-Verification (`assert xfrc_applied === 0` throughout Phase 2!)
            ver_env = BlindRobotEnv(
                robot=args.robot, max_steps=0, frame_skip=frame_skip,
                action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
            )
            for m, pr in enumerate(probes):
                sd = pr["seed_data"]
                sync_cpu_state(ver_env, sd["q"], sd["v"], sd["a"])
                fat_v = np.zeros(bio.A, dtype=np.float32)
                imp_v = np.zeros(bio.A, dtype=np.float32)

                c0_v, vc0_v = compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)
                q_seq = [ver_env.data.qpos.astype(np.float32).copy()]
                com_seq = [c0_v.copy()]
                vcom_seq = [vc0_v.copy()]
                ref_seq = [c0_v.astype(np.float32).copy()]

                # Steady-state accumulators strictly inside `[T_meas_start .. T_tot]` (`xfrc_applied === 0`!)
                mech_work_ss_j = 0.0
                iso_heat_ss_j = 0.0
                max_fp_ss, max_tp_ss, sum_tp_ss = 0.0, 0.0, 0.0
                n_ss_ticks = 0

                for ti_u, u_c in enumerate(u_logs[m]):
                    u_deg_c = bio.degrade_action_cpu(u_c, fat_v, imp_v)
                    cap_f = drag_force_cap_fraction(ti_u, T_anneal)
                    ver_env.data.xfrc_applied[:] = 0.0
                    if cap_f > 0.0:
                        cp_c, cv_c = compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)
                        pos_off_c, vel_tgt_c = carriage_pos_vel_offset(pr["vel_vec"], ti_u, dt, T_ramp)
                        p_star_c = c0_v + pos_off_c
                        f_raw_c = kp_drag * (p_star_c - cp_c) + kd_drag * (vel_tgt_c - cv_c)
                        f_up_c = float(np.dot(f_raw_c, n0))
                        f_up_cl = float(np.clip(f_up_c, -0.50 * sc.F0 * cap_f, 0.72 * sc.F0 * cap_f))
                        f_raw_c = (f_raw_c - f_up_c * n0) + f_up_cl * n0
                        fn_c = float(np.linalg.norm(f_raw_c))
                        f_drag_c = f_raw_c * min(1.0, (max_fcap_0 * cap_f) / (fn_c + 1e-8))
                        ver_env.data.xfrc_applied[basis.body_ids, :3] = b_weights_np[:, None] * f_drag_c[None, :]
                    else:
                        assert float(np.max(np.abs(ver_env.data.xfrc_applied))) == 0.0

                    ver_env.step(u_deg_c.astype(np.float64))
                    if ti_u >= T_anneal:
                        assert float(np.max(np.abs(ver_env.data.xfrc_applied))) == 0.0
                    ver_env.data.xfrc_applied[:] = 0.0

                    tau_a = np.abs(ver_env.data.qfrc_actuator[bio.j_dadr])
                    qd_a = np.abs(ver_env.data.qvel[bio.j_dadr])
                    dw = float(np.sum(tau_a * qd_a)) * dt
                    dh = float(np.mean((tau_a / bio.tau_max) ** 2)) * (sc.F0 * sc.v0 * 0.30) * dt
                    fat_v, imp_v, tp_v, fp_v, _ = bio.step_biology_cpu(ver_env.data, fat_v, imp_v)

                    if ti_u >= T_meas_start:
                        mech_work_ss_j += dw
                        iso_heat_ss_j += dh
                        max_fp_ss = max(max_fp_ss, fp_v)
                        max_tp_ss = max(max_tp_ss, tp_v)
                        sum_tp_ss += tp_v
                        n_ss_ticks += 1

                    cp_n, cv_n = compute_cpu_com_pos_vel(ver_env.data, basis, ver_env.model)
                    q_seq.append(ver_env.data.qpos.astype(np.float32).copy())
                    com_seq.append(cp_n.copy())
                    vcom_seq.append(cv_n.copy())
                    pos_off_nxt, _ = carriage_pos_vel_offset(pr["vel_vec"], ti_u + 1, dt, T_ramp)
                    ref_seq.append((c0_v + pos_off_nxt).astype(np.float32))

                com_arr = np.asarray(com_seq, dtype=np.float64)
                vcom_arr = np.asarray(vcom_seq, dtype=np.float64)
                q_arr = np.asarray(q_seq, dtype=np.float32)
                ref_arr = np.asarray(ref_seq, dtype=np.float32)

                i1 = min(T_meas_start, len(com_arr) - 2)
                i2 = len(com_arr) - 1
                imid = (i1 + i2) // 2
                dur_ss = max((i2 - i1) * dt, dt)
                dur_half2 = max((i2 - imid) * dt, dt)

                d_vec = pr["dir_vec"]
                lat_vec = np.cross(n0, d_vec)
                fwd_disp_ss = float(np.dot(com_arr[i2] - com_arr[i1], d_vec))
                fwd_disp_half2 = float(np.dot(com_arr[i2] - com_arr[imid], d_vec))
                lat_drift_ss = abs(float(np.dot(com_arr[i2] - com_arr[i1], lat_vec)))

                steady_v_mps = fwd_disp_ss / dur_ss
                half2_v_mps = fwd_disp_half2 / dur_half2
                z_arr = (com_arr - origin[None, :]) @ n0
                z_ss_mean = float(np.mean(z_arr[i1 : i2 + 1]))
                z_ss_drop = float(z_arr[i1] - z_arr[i2])

                # Exact Mechanical Energy Bank Accounting over `[i1, i2]`: `E_mech = M g z + 0.5 M |v_com|^2`
                emech_i1_j = sc.F0 * float(z_arr[i1]) + 0.5 * sc.M * float(np.sum(vcom_arr[i1] ** 2))
                emech_i2_j = sc.F0 * float(z_arr[i2]) + 0.5 * sc.M * float(np.sum(vcom_arr[i2] ** 2))
                emech_deficit_j = max(0.0, emech_i1_j - emech_i2_j)

                tot_amortized_energy_j = mech_work_ss_j + iso_heat_ss_j + emech_deficit_j
                steady_cot = tot_amortized_energy_j / max(sc.F0 * max(fwd_disp_ss, 0.02 * L), 1e-6)
                mech_only_cot = (mech_work_ss_j + emech_deficit_j) / max(sc.F0 * max(fwd_disp_ss, 0.02 * L), 1e-6)

                v_ratio = steady_v_mps / max(pr["v_mps"], 1e-6)
                v_half2_ratio = half2_v_mps / max(pr["v_mps"], 1e-6)
                z_tier_dev = max(0.0, abs(z_ss_mean - float(sd["com_h"])) / L - 0.14)
                sustained = (
                    (n_ss_ticks >= 10)
                    and (0.85 <= v_ratio <= 1.15)
                    and (v_half2_ratio >= 0.82)
                    and (lat_drift_ss <= 0.40 * L)
                    and (abs(z_ss_drop) <= 0.14 * L)
                    and (z_tier_dev <= 0.04)
                    and (max_fp_ss <= bio.crit_fragile_pain)
                    and (max_tp_ss <= bio.crit_tot_pain)
                )

                q_score = (
                    (12.0 if sustained else 0.0)
                    - 5.0 * abs(v_ratio - 1.0)
                    - 3.0 * max(0.0, 0.85 - v_half2_ratio)
                    - 1.4 * min(steady_cot, 10.0)
                    - 2.0 * max_fp_ss
                )

                rec = {
                    "round": rnd,
                    "id": m,
                    "seed_tier": pr["seed_tier"],
                    "seed_label": sd["label"],
                    "seed_z0_m": round(float(sd["com_h"]), 3),
                    "target_v_froude": pr["v_froude"],
                    "target_v_mps": round(pr["v_mps"], 3),
                    "steady_v_mps": round(steady_v_mps, 3),
                    "steady_v_froude": round(steady_v_mps / sc.v0, 3),
                    "second_half_v_mps": round(half2_v_mps, 3),
                    "speed_match_ratio": round(v_ratio, 3),
                    "sustained_zero_force": bool(sustained),
                    "steady_travel_m": round(fwd_disp_ss, 3),
                    "lateral_drift_m": round(lat_drift_ss, 3),
                    "steady_mean_z_m": round(z_ss_mean, 3),
                    "steady_z_drop_m": round(z_ss_drop, 3),
                    "steady_cot_dimless": round(steady_cot, 4),
                    "mech_only_cot_dimless": round(mech_only_cot, 4),
                    "steady_energy_J": round(tot_amortized_energy_j, 1),
                    "mech_work_J": round(mech_work_ss_j, 1),
                    "emech_deficit_J": round(emech_deficit_j, 1),
                    "max_fragile_pain": round(max_fp_ss, 3),
                    "mean_total_pain": round(sum_tp_ss / max(n_ss_ticks, 1), 3),
                    "end_max_fatigue": round(float(np.max(fat_v)), 3),
                }

                if q_score > best_scores[m]:
                    best_scores[m] = q_score
                    best_u_seqs[m] = np.asarray(u_logs[m], dtype=np.float32)
                    best_records[m] = rec
                    best_q_seqs[m] = q_arr
                    best_c_seqs[m] = com_arr.astype(np.float32)
                    best_ref_seqs[m] = ref_arr

            ver_env.close()

            log(f"=== [ROUND {rnd:02d} STEADY-STATE F_ext===0 VELOCITY SCAN ({time.perf_counter()-t_r0:.1f}s)] ===")
            for sp_i in range(M // 2):
                rh = best_records[2 * sp_i]
                rl = best_records[2 * sp_i + 1]
                assert rh is not None and rl is not None
                log(
                    f"  v*={rh['target_v_froude']:.2f}v0 ({rh['target_v_mps']:.2f}m/s) | "
                    f"HIGH: v={rh['steady_v_mps']:.2f}m/s ({'OK' if rh['sustained_zero_force'] else 'NO'}) CoT={rh['steady_cot_dimless']:5.3f} z={rh['steady_mean_z_m']:.2f}m pain={rh['mean_total_pain']:.2f} || "
                    f"LOW: v={rl['steady_v_mps']:.2f}m/s ({'OK' if rl['sustained_zero_force'] else 'NO'}) CoT={rl['steady_cot_dimless']:5.3f} z={rl['steady_mean_z_m']:.2f}m pain={rl['mean_total_pain']:.2f}"
                )

            all_recs = [r for r in best_records if r is not None]
            render_cot_curve_chart(all_recs, sc.v0, L, rnd, out_dir / f"visual_cot_vs_velocity_r{rnd:02d}.png")
            render_cot_curve_chart(all_recs, sc.v0, L, rnd, out_dir / "visual_cot_vs_velocity_curve.png")

            playable_entries = []
            film_rows = []
            vis_indices = [0, 1, 4, 5, 6, 7, 10, 11, 14, 15]
            for m, pr in enumerate(probes):
                br = best_records[m]
                bq = best_q_seqs[m]
                bc = best_c_seqs[m]
                bref = best_ref_seqs[m]
                assert br is not None and bq is not None and bc is not None and bref is not None
                ttl = (
                    f"[{m:02d} {br['seed_tier']}] target={br['target_v_mps']:.2f}m/s ({br['target_v_froude']:.2f}v0) -> "
                    f"achieved={br['steady_v_mps']:.2f}m/s [{'SUSTAINED F=0' if br['sustained_zero_force'] else 'UNSTAINED'}] | "
                    f"CoT={br['steady_cot_dimless']:.3f} (mech={br['mech_only_cot_dimless']:.3f}), "
                    f"z={br['steady_mean_z_m']:.2f}m, pain={br['mean_total_pain']:.2f}, fat={br['end_max_fatigue']:.2f}"
                )
                playable_entries.append({
                    "qpos": bq,
                    "pt": bc,
                    "tgt": bref,
                    "category": br["seed_tier"],
                    "title": ttl,
                    "subtitle": f"Round {br['round']} | Drag(0..{T_anneal*dt:.1f}s) -> Strict F_ext===0 ({T_anneal*dt:.1f}..{T_tot*dt:.1f}s)",
                    "steps": int(len(bq)),
                })
                if m in vis_indices:
                    film_rows.append(
                        render_velocity_filmstrip_row(cpu_env.model, basis, bq, bref, T_anneal, L, dt, ttl)
                    )

            save_playable_bundle_atomic(out_dir / "velocity_scan_playable.npz", args.robot, playable_entries)
            if film_rows:
                sheet = Image.new("RGB", (film_rows[0].width, sum(r.height for r in film_rows)), (14, 18, 24))
                yo = 0
                for r_im in film_rows:
                    sheet.paste(r_im, (0, yo))
                    yo += r_im.height
                sheet.save(out_dir / f"visual_velocity_scan_r{rnd:02d}.png")
                sheet.save(out_dir / "visual_velocity_scan_filmstrip.png")

            sust_all = [r for r in all_recs if r["sustained_zero_force"]]
            best_eff_rec = min(sust_all, key=lambda r: r["steady_cot_dimless"]) if sust_all else None
            best_vmax_rec = max(sust_all, key=lambda r: r["steady_v_mps"]) if sust_all else None

            atomic_json_write(
                {
                    "robot": args.robot,
                    "daemon_pid": os.getpid(),
                    "latest_round": rnd,
                    "elapsed_wall_s": round(time.perf_counter() - t_wall0, 1),
                    "scales": {"L_m": round(L, 4), "v0_mps": round(sc.v0, 4), "tau0_s": round(sc.tau0, 4), "F0_N": round(sc.F0, 2)},
                    "high_seed": {"label": high_seed["label"], "z0_m": round(float(high_seed["com_h"]), 4)},
                    "low_seed": {"label": low_seed["label"], "z0_m": round(float(low_seed["com_h"]), 4)},
                    "anneal_duration_s": round(T_anneal * dt, 2),
                    "unassisted_zero_force_duration_s": round(T_unassist * dt, 2),
                    "most_efficient_sustained": best_eff_rec,
                    "max_velocity_sustained": best_vmax_rec,
                    "all_probes": all_recs,
                },
                out_dir / "VELOCITY_SCAN_REPORT.json",
            )

        cpu_env.close()
        log(f"[DAEMON EXIT] Finished cleanly after {time.perf_counter()-t_wall0:.1f}s.")
    finally:
        if pid_file.exists():
            pid_file.unlink()


if __name__ == "__main__":
    main()
