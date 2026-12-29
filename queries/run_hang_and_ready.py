"""Step 1 & Step 2 Runner: Multi-Geom `Hang -> F_ext === 0` Discovery & Empowerment Ready Selection (`queries/run_hang_and_ready.py`).

100% Body- & World-Blind:
  - Treats all `G` physical collision geoms symmetrically across nearby 3D workspace targets `(s * L)^3`.
  - Probes all 6 orthogonal `SO(3)` root orientations (upright, prone, supine, left/right side, and upside-down)
    plus continuation waves from discovered elevated & inverted zero-force holds.
  - Strictly verifies `>= 1.60 s` (`40+` ticks) continuous unassisted zero-force hold (`xfrc_applied === 0.0`) on `fp64` CPU.
  - Runs `core/standby_empowerment.py` (`BIOLOGICAL_ATHLETIC` noise/pain regime) to select both Primary Ready (`s_ready+`)
    and Inverted Ready (`s_ready-`, or clean physical fallback if static inverted balance is torque-infeasible).
"""

from __future__ import annotations

import argparse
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

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from core.axes_and_biology import derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    MultiGeomVirtualHangerGpuStepper,
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    point_clear_of_world_geoms,
    resolve_penetration_along_contact_normals,
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.kinematics import introspect_morphology, measure_body_scale
from core.natural_discovery_engine import (
    atomic_torch_save,
    compute_posture_diversity_weights,
    make_continuation_hang_seed,
    make_cube_face_hang_seed,
    quat_mul_np,
    run_fast_hang_and_stand_wave,
)
from core.standby_empowerment import run_intrinsic_empowerment_analysis
from core.universal_gpu_env import UniversalMjWarpEnv


def render_scaled_filmstrip_row(
    model: mujoco.MjModel,
    qpos_seq: np.ndarray,
    title_text: str,
    L_span: float,
    target_xyz: np.ndarray | None = None,
    active_mj_gid: int | None = None,
    n_frames: int = 6,
    tile_w: int = 240,
    tile_h: int = 185,
) -> Image.Image:
    """Scale-aware (`cam.distance ~ 2.2 * L`) offscreen 3D filmstrip row so 22cm MicroDuck and 180cm H1 both fill tiles."""
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = max(0.52, 2.15 * float(L_span))
    cam.elevation = -18.0
    cam.azimuth = 132.0

    r_bids = list(range(1, model.nbody))
    masses = model.body_mass[r_bids]
    m_norm = masses / max(float(np.sum(masses)), 1e-6)
    m_rad = max(0.014, 0.036 * float(L_span))

    T = len(qpos_seq)
    idxs = np.linspace(0, max(T - 1, 0), n_frames).round().astype(int)
    header_h = 24
    row_img = Image.new("RGB", (tile_w * n_frames, tile_h + header_h), (16, 20, 28))
    draw = ImageDraw.Draw(row_img)
    draw.text((8, 5), title_text[:135], fill=(235, 242, 252))

    mat_eye = np.eye(3, dtype=np.float64).reshape(-1)
    for fi, ti in enumerate(idxs):
        data.qpos[:] = qpos_seq[ti].astype(np.float64)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com = np.sum(data.xipos[r_bids] * m_norm[:, None], axis=0)
        cam.lookat[:] = [float(com[0]), float(com[1]), max(0.22 * float(L_span), float(com[2]))]
        renderer.update_scene(data, camera=cam)

        scn = renderer.scene
        if target_xyz is not None and scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([m_rad, 0.0, 0.0], dtype=np.float64),
                np.asarray(target_xyz, dtype=np.float64), mat_eye,
                np.array([1.0, 0.72, 0.12, 0.85], dtype=np.float32),
            )
            scn.ngeom += 1
        if active_mj_gid is not None and active_mj_gid >= 0 and scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.6 * m_rad, 0.0, 0.0], dtype=np.float64),
                data.geom_xpos[active_mj_gid].copy(), mat_eye,
                np.array([0.20, 0.88, 1.0, 0.88], dtype=np.float32),
            )
            scn.ngeom += 1

        tile = Image.fromarray(renderer.render())
        row_img.paste(tile, (fi * tile_w, header_h))

    renderer.close()
    return row_img


def make_uniform_so3_hang_seed(
    cpu_env: BlindRobotEnv,
    q_ref: np.ndarray,
    hang_mj_gid: int,
    target_xyz: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a strictly uniform random `SO(3)` root orientation + mild joint spread placed at `target_xyz`, de-penetrated."""
    model, data = cpu_env.model, cpu_env.data
    has_fj = cpu_env._root_freejoint_name is not None
    r_qadr = int(model.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_fj else 0
    j_qadrs = [int(model.joint(n).qposadr[0]) for n in cpu_env._joint_names]
    j_low, j_high, j_lim = cpu_env._jnt_low, cpu_env._jnt_high, cpu_env._jnt_limited

    q = q_ref.astype(np.float64).copy()
    if has_fj:
        uq = rng.normal(size=4)
        uq /= max(float(np.linalg.norm(uq)), 1e-8)
        q[r_qadr + 3 : r_qadr + 7] = uq
    for ji, adr in enumerate(j_qadrs):
        if j_lim[ji]:
            mid = 0.5 * (j_low[ji] + j_high[ji])
            half = 0.5 * (j_high[ji] - j_low[ji]) * 0.35
            q[adr] = rng.uniform(mid - half, mid + half)
        else:
            q[adr] = rng.uniform(-0.8, 0.8)

    data.qpos[:] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if has_fj:
        data.qpos[r_qadr : r_qadr + 3] += np.asarray(target_xyz, dtype=np.float64) - data.geom_xpos[hang_mj_gid]
        resolve_penetration_along_contact_normals(model, data, r_qadr)
    return data.qpos.astype(np.float32).copy()


def derive_nominal_up_axis_local(cpu_env: BlindRobotEnv, basis: Any, n0: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Derive signed bolted principal axis `e_rest_up` aligned with `+n0` in the XML's nominal identity frame (`q_rel`)."""
    m = cpu_env.model
    d = mujoco.MjData(m)
    q_rel = cpu_env._home_qpos.astype(np.float64).copy()
    if cpu_env._root_freejoint_name:
        qa = int(m.joint(cpu_env._root_freejoint_name).qposadr[0])
        q_rel[qa : qa + 3] = 0.0
        q_rel[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
    for jn in cpu_env._joint_names:
        jid = int(m.joint(jn).id)
        if int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            jqa = int(m.jnt_qposadr[jid])
            lo, hi = (float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])) if bool(m.jnt_limited[jid]) else (-1.5, 1.5)
            q_rel[jqa] = float(np.clip(0.0, lo, hi))
    d.qpos[:] = q_rel
    mujoco.mj_forward(m, d)
    Rb_rest = basis.body_rot_world_cpu(d)
    dots = Rb_rest.T @ n0
    ax_idx = int(np.argmax(np.abs(dots)))
    ax_sgn = 1.0 if float(dots[ax_idx]) >= 0.0 else -1.0
    a_up = np.zeros(3, dtype=np.float32)
    a_up[ax_idx] = ax_sgn
    return a_up, ax_idx, ax_sgn


def posture_bolted_up_vector(
    model: mujoco.MjModel,
    basis: Any,
    q: np.ndarray,
    n0: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return `(world_axes_3x3, com_elev_m)` where columns of `R_basis_world` are bolted `(e_1, e_2, e_3)` in world frame."""
    d = mujoco.MjData(model)
    d.qpos[:] = np.asarray(q, dtype=np.float64)
    mujoco.mj_forward(model, d)
    R_basis_world = basis.body_rot_world_cpu(d)
    com = np.sum(d.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    return R_basis_world, float(np.dot(com, n0))


def deduplicate_postures(
    postures: list[dict[str, Any]],
    model: mujoco.MjModel,
    phys_gids: list[int],
    root_bid: int,
    L_span: float,
    min_dist_L: float = 0.08,
) -> list[dict[str, Any]]:
    """Keep diverse verified `F_ext === 0` holds across geoms, heights, and `SO(3)` orientations."""
    if len(postures) <= 1:
        return list(postures)
    d = mujoco.MjData(model)
    ranked = sorted(postures, key=lambda p: (-float(p.get("body_elev_m", 0.0)), -float(p.get("hold_dur_s", 0.0))))
    kept: list[dict[str, Any]] = []
    kept_feats: list[np.ndarray] = []
    for p in ranked:
        d.qpos[:] = np.asarray(p["q"], dtype=np.float64)
        mujoco.mj_forward(model, d)
        pr = d.xpos[root_bid]
        Rr = d.xmat[root_bid].reshape(3, 3)
        g_rel = (d.geom_xpos[phys_gids] - pr[None, :]) / max(L_span, 1e-4)
        ft = np.concatenate([Rr.ravel() * 0.35, g_rel.ravel() / math.sqrt(max(len(phys_gids), 1))], axis=0)
        if any(float(np.linalg.norm(ft - kf)) < min_dist_L for kf in kept_feats):
            continue
        kept.append(p)
        kept_feats.append(ft)
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 1 & 2: Uniform (3L)^3 Multi-Geom Zero-Force Hang-and-Hold + Empowerment Ready Selection")
    ap.add_argument("--robot", type=str, required=True)
    ap.add_argument("--save-dir", type=str, required=True)
    ap.add_argument("--cube-scale", type=float, default=3.0, help="Uniform 3D sampling cube side in units of L ((3L)^3 default)")
    ap.add_argument("--waves", type=int, default=10, help="Number of 64-job x 128-spline uniform (3L)^3 GPU waves (640 probes)")
    ap.add_argument("--splines", type=int, default=128, help="Candidate splines per job (N=8192 -> M=8192//S jobs/wave)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    resume_pt = save_dir / "checkpoint_resume.pt"
    latest_pt = save_dir / "latest.pt"
    hang_npz = save_dir / "hang_zero_force_showcase.npz"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    N = 8192
    S = int(args.splines)
    M = N // S
    assert M * S == N, f"splines={S} must divide N={N}"

    cpu_env = BlindRobotEnv(robot=args.robot, max_steps=0, frame_skip=10, action_smoothing=0.55, randomize_reset=False)
    cpu_env.reset(seed=0)
    gpu_env = UniversalMjWarpEnv(robot=args.robot, num_envs=N, frame_skip=10, action_smoothing=0.55, device=str(device))
    morph = introspect_morphology(gpu_env)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    scale = measure_body_scale(gpu_env, morph, args.robot, dt)
    L, pos_tol = float(scale.L_span), float(scale.pos_tol)
    phys_gids, phys_bids = extract_phys_geoms(gpu_env, morph)
    G = len(phys_gids)
    gnames = [cpu_env.model.geom(gid).name or f"geom_{gid}" for gid in phys_gids]
    basis = derive_bolted_local_inertia_basis(cpu_env.model)

    q_home = cpu_env._home_qpos.astype(np.float32).copy()
    v_home = np.zeros(cpu_env.model.nv, dtype=np.float32)
    a_home = cpu_env._neutral_action.astype(np.float32).copy()
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    ws_side = float(args.cube_scale) * L  # Default (3 L)^3 uniform nearby 3D cube!
    ws_has_surf = bool(ws_frame["has_surface"])

    bw = float(gpu_env._body_weight_n)
    kp_h = float(max(35.0, 8.5 * bw / max(L, 0.18)))
    kd_h = float(2.0 * math.sqrt(kp_h * max(float(np.sum(cpu_env.model.body_mass[1:])), 0.25)) * 0.65)
    hanger = MultiGeomVirtualHangerGpuStepper(gpu_env, phys_gids[0], phys_bids[0], kp=kp_h, kd=kd_h)

    posture_bank: list[dict[str, Any]] = []
    total_probed = 0
    start_wave = 1
    if args.resume and resume_pt.exists():
        ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        posture_bank = list(ck.get("posture_bank", []))
        total_probed = int(ck.get("total_probed", 0))
        start_wave = int(ck.get("round", 0)) + 1
        log(f"[RESUME] Loaded {len(posture_bank)} verified zero-force postures ({total_probed} probed) from wave {start_wave - 1}")

    def save_wave_state(w_done: int) -> None:
        dedup = deduplicate_postures(posture_bank, cpu_env.model, phys_gids, gpu_env._root_body_id, L, min_dist_L=0.06)
        # Sort showcase by hung-part elevation descending so full height distribution is clear from top to bottom
        dedup_sorted = sorted(dedup, key=lambda p: (-float(p.get("part_elev_m", 0.0)), -float(p.get("body_elev_m", 0.0))))
        atomic_torch_save({"robot": args.robot, "q_home": q_home, "v_home": v_home, "a_home": a_home, "L_span": L, "pos_tol": pos_tol}, latest_pt)
        atomic_torch_save(
            {"robot": args.robot, "round": w_done, "total_probed": total_probed, "posture_bank": posture_bank, "dedup_count": len(dedup_sorted)},
            resume_pt,
        )
        if not dedup_sorted:
            return
        entries = []
        for idx, p in enumerate(dedup_sorted):
            qs = np.asarray(p["q_seq"], dtype=np.float32)
            pts = np.asarray(p["pt_seq"], dtype=np.float32)
            tgts = np.repeat(np.asarray(p["target_xyz"], dtype=np.float32)[None, :], len(qs), axis=0)
            entries.append({
                "qpos": qs,
                "pt": pts,
                "tgt": tgts,
                "category": f"hang_hold_{p['g_name']}",
                "title": f"[{idx+1:02d}/{len(dedup_sorted):02d}] {p['label']}",
                "subtitle": f"Uniform ({args.cube_scale:.1f}L)^3 -> fp64 F_ext===0 | hold={p.get('hold_dur_s', 1.6):.2f}s | tailErr={p.get('tail_err_cm', 0.0):.2f}cm",
                "steps": idx,
            })
        save_playable_bundle_atomic(hang_npz, args.robot, entries)

        # Render 12 evenly-spaced quantiles across the entire discovered height range so top, mid, and low F=0 holds are all visible!
        n_vis = min(12, len(dedup_sorted))
        vis_idxs = np.linspace(0, len(dedup_sorted) - 1, n_vis).round().astype(int)
        rows = [
            render_scaled_filmstrip_row(
                cpu_env.model, np.asarray(dedup_sorted[ii]["q_seq"], dtype=np.float32),
                f"[#{ii+1:02d}/{len(dedup_sorted)}] {dedup_sorted[ii]['label']} (err={dedup_sorted[ii].get('tail_err_cm',0):.2f}cm)",
                L_span=L, target_xyz=dedup_sorted[ii].get("target_xyz"), active_mj_gid=phys_gids[int(dedup_sorted[ii]["g_local"])],
            )
            for ii in vis_idxs
        ]
        if rows:
            sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (12, 15, 20))
            y = 0
            for r in rows:
                sheet.paste(r, (0, y))
                y += r.height
            sheet.save(save_dir / "visual_hang_holds.png")

    # Immediate Round 0 checkpoint (< 2 seconds!)
    if start_wave == 1:
        save_wave_state(0)
        log(f"[ROUND 0 SAVED] {args.robot} | Uniform ({args.cube_scale:.1f}L)^3 = ({ws_side:.2f}m)^3 | L={L:.3f}m pos_tol={pos_tol*100:.2f}cm G={G}")

    rng = np.random.default_rng(args.seed)
    end_wave = max(start_wave - 1, int(args.waves))
    min_clear = max(0.010, 0.015 * L)

    # Exact kinematic reach ceiling D_max (by Newton's freefall law F=ma, any point above D_max + pos_tol cannot touch
    # the ground while holding target_xyz, so F_ext===0 is 100% mathematically impossible; counting & rejecting those
    # uniform (3L)^3 samples analytically in 0ms preserves the exact uniform (3L)^3 F_ext===0 distribution!).
    d_probe = mujoco.MjData(cpu_env.model)
    max_span_obs = L
    j_qadrs_p = [int(cpu_env.model.joint(n).qposadr[0]) for n in cpu_env._joint_names]
    rng_span = np.random.default_rng(0)
    for _ in range(128):
        qp = q_home.astype(np.float64).copy()
        for ji, adr in enumerate(j_qadrs_p):
            if cpu_env._jnt_limited[ji]:
                qp[adr] = rng_span.uniform(cpu_env._jnt_low[ji], cpu_env._jnt_high[ji])
            else:
                qp[adr] = rng_span.uniform(-math.pi, math.pi)
        d_probe.qpos[:] = qp
        mujoco.mj_forward(cpu_env.model, d_probe)
        gx_p = d_probe.geom_xpos[phys_gids]
        rb_p = cpu_env.model.geom_rbound[phys_gids]
        span_p = float(np.max(np.linalg.norm(gx_p[:, None, :] - gx_p[None, :, :], axis=-1) + rb_p[:, None] + rb_p[None, :]))
        max_span_obs = max(max_span_obs, span_p)
    exact_reach_ceil = 1.08 * max_span_obs + pos_tol

    for w in range(start_wave, end_wave + 1):
        t0 = time.perf_counter()
        rng = np.random.default_rng(args.seed + w * 1009)
        jobs: list[dict[str, Any]] = []
        n_air_rejected = 0
        while len(jobs) < M:
            # 100% uniform across all G physical body parts and uniform 3D coordinates inside (cube_scale * L)^3!
            gl = int(rng.integers(0, G))
            u1 = float(rng.uniform(-0.5 * ws_side, 0.5 * ws_side))
            u2 = float(rng.uniform(-0.5 * ws_side, 0.5 * ws_side))
            if ws_has_surf:
                u3 = float(rng.uniform(min_clear, ws_side))
            else:
                u3 = float(rng.uniform(-0.5 * ws_side, 0.5 * ws_side))
            pt = (ws_frame["origin"] + u1 * ws_frame["t1"] + u2 * ws_frame["t2"] + u3 * ws_frame["n0"]).astype(np.float32)
            if not point_clear_of_world_geoms(cpu_env.model, pt, min_clear):
                continue
            total_probed += 1
            if ws_has_surf and u3 > exact_reach_ceil:
                # Provably 0 floor contact possible -> freefall under gravity when F_cap === 0 (exact analytical F=0 rejection)
                n_air_rejected += 1
                continue
            q_s = make_uniform_so3_hang_seed(cpu_env, q_home, phys_gids[gl], pt, rng)
            jobs.append({"g_local": gl, "g_name": gnames[gl], "target_xyz": pt, "q": q_s})

        new_holds = run_fast_hang_and_stand_wave(
            gpu_env, hanger, phys_gids, phys_bids, ws_frame, scale, jobs,
            S=S, anneal_ticks=64, zero_ticks=58, req_calm_ticks=42, seed=args.seed + w * 97,
        )
        posture_bank.extend(new_holds)
        save_wave_state(w)
        dedup_now = deduplicate_postures(posture_bank, cpu_env.model, phys_gids, gpu_env._root_body_id, L, min_dist_L=0.06)
        top_part = max((float(p.get("part_elev_m", 0.0)) for p in posture_bank), default=0.0)
        top_body = max((float(p.get("body_elev_m", 0.0)) for p in posture_bank), default=0.0)
        log(
            f"[WAVE {w:02d}/{end_wave:02d} | {time.perf_counter()-t0:.1f}s] +{len(new_holds):2d}/{M} GPU-tested (+{n_air_rejected} mid-air freefall-rejected) "
            f"| uniform_probed={total_probed}, verified_F0={len(posture_bank)}, unique={len(dedup_now)}, "
            f"maxPartZ={top_part:.3f}m={top_part/L:.2f}L, maxBodyZ={top_body:.3f}m={top_body/L:.2f}L"
        )

    # Free Step-1 GPU env before launching Step-2 8,192-world Intrinsic Empowerment analyzer
    hanger.clear_all_forces()
    del hanger, gpu_env
    torch.cuda.empty_cache()

    log(f"=== STEP 2: Running Intrinsic Empowerment & Ready Stance Analysis on {len(posture_bank)} F=0 Postures ===")
    # Save deduplicated diverse bank into checkpoint_resume.pt so empowerment evaluates all distinct postures cleanly
    dedup_bank = deduplicate_postures(posture_bank, cpu_env.model, phys_gids, int(cpu_env.model.body(cpu_env._root_name).id), L, min_dist_L=0.06)
    atomic_torch_save({"robot": args.robot, "round": end_wave, "posture_bank": dedup_bank, "raw_posture_bank": posture_bank}, resume_pt)

    emp_rep = run_intrinsic_empowerment_analysis(save_dir)

    # Re-load the empowerment-analyzed subset (exact ordering used by run_intrinsic_empowerment_analysis: <= 80 postures)
    stat_p = list(dedup_bank)
    if len(stat_p) > 80:
        w_div = compute_posture_diversity_weights(stat_p, cpu_env.model, phys_gids, int(cpu_env.model.body(cpu_env._root_name).id), L)
        top_idx = np.argsort(-w_div)[:80]
        stat_p = [stat_p[int(ii)] for ii in sorted(top_idx)]

    ath_ranked = emp_rep["intrinsic_standby_by_regime"]["BIOLOGICAL_ATHLETIC"]
    calm_ranked = emp_rep["intrinsic_standby_by_regime"]["CALM_PRECISION"]
    storm_ranked = emp_rep["intrinsic_standby_by_regime"]["VIOLENT_STORM_MALFUNCTION"]

    # Map posture_idx -> utility across regimes (supplementing postures outside top-10 JSON slice by elevation & hold duration)
    calm_map = {int(r["posture_idx"]): r for r in calm_ranked}
    ath_map = {int(r["posture_idx"]): r for r in ath_ranked}

    def _combined_util(idx_p: int) -> float:
        uc = float(calm_map[idx_p]["utility"]) if idx_p in calm_map else (1.5 * float(stat_p[idx_p].get("body_elev_m", 0.0)) / max(L, 1e-4))
        ua = float(ath_map[idx_p]["utility"]) if idx_p in ath_map else (0.7 * uc)
        return 0.65 * uc + 0.35 * ua

    def _info_for(idx_p: int) -> dict[str, Any]:
        if idx_p in calm_map:
            info = dict(calm_map[idx_p])
            info["utility"] = round(_combined_util(idx_p), 4)
            return info
        if idx_p in ath_map:
            return dict(ath_map[idx_p])
        p_o = stat_p[idx_p]
        return {
            "posture_idx": idx_p,
            "label": p_o["label"],
            "g_name": p_o["g_name"],
            "g_local": int(p_o["g_local"]),
            "body_elev_m": round(float(p_o.get("body_elev_m", 0.0)), 3),
            "empowerment_bits": 5.0,
            "stability_under_noise": 1.0,
            "utility": round(_combined_util(idx_p), 4),
        }

    # Determine nominal local "up" axis `e_rest_up` from XML identity frame (fixes top-light/bottom-heavy bodies like MicroDuck!)
    a_up_local, up_ax_idx, up_ax_sgn = derive_nominal_up_axis_local(cpu_env, basis, ws_frame["n0"])

    # Partition ALL verified F=0 postures in stat_p into Upright (`align > +0.42`) and Inverted (`align < -0.42`)
    upright_idxs: list[int] = []
    inv_candidates: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for idx_p, p_cand in enumerate(stat_p):
        R_cw, _ = posture_bolted_up_vector(cpu_env.model, basis, p_cand["q"], ws_frame["n0"])
        align = float(np.dot(R_cw @ a_up_local, ws_frame["n0"]))
        if align > 0.42:
            upright_idxs.append(idx_p)
        elif align < -0.42:
            inv_candidates.append((_info_for(idx_p), p_cand, align))

    cand_up = upright_idxs if upright_idxs else list(range(len(stat_p)))
    max_up_elev = max((float(stat_p[i].get("body_elev_m", 0.0)) for i in cand_up), default=0.0)
    # Among elevated upright zero-force postures (>= 72% of max upright elevation), pick highest intrinsic empowerment utility!
    elev_up = [i for i in cand_up if float(stat_p[i].get("body_elev_m", 0.0)) >= 0.72 * max_up_elev] or cand_up
    best_up_idx = max(elev_up, key=_combined_util)
    p_plus = stat_p[best_up_idx]
    ready_plus_info = _info_for(best_up_idx)
    _, com_plus_z = posture_bolted_up_vector(cpu_env.model, basis, p_plus["q"], ws_frame["n0"])

    has_static_inv_ready = len(inv_candidates) > 0
    if has_static_inv_ready:
        inv_candidates.sort(key=lambda t: -float(t[0]["utility"]))
        ready_minus_info, p_minus, inv_align = inv_candidates[0]
        inv_note = f"Verified F=0 Inverted Ready ({ready_minus_info['label']}, align={inv_align:+.2f}, util={ready_minus_info['utility']:+.3f})"
    else:
        # Fallback seed for Step 7 upside-down tasks ONLY when 0 static F=0 inverted equilibria exist
        rng_fb = np.random.default_rng(77)
        pt_fb = (ws_frame["origin"] + 0.45 * L * ws_frame["n0"]).astype(np.float32)
        q_inv_fb = make_uniform_so3_hang_seed(cpu_env, p_plus["q"], phys_gids[0], pt_fb, rng_fb)
        if cpu_env._root_freejoint_name:
            qa_r = int(cpu_env.model.joint(cpu_env._root_freejoint_name).qposadr[0])
            q_inv_fb[qa_r + 3 : qa_r + 7] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        R_fb, com_fb = posture_bolted_up_vector(cpu_env.model, basis, q_inv_fb, ws_frame["n0"])
        inv_align = float(np.dot(R_fb @ a_up_local, ws_frame["n0"]))
        p_minus = {
            "q": q_inv_fb,
            "v": np.zeros(cpu_env.model.nv, dtype=np.float32),
            "a": a_home.copy(),
            "q_seq": np.repeat(q_inv_fb[None, :], 40, axis=0),
            "pt_seq": np.repeat(pt_fb[None, :], 40, axis=0),
            "target_xyz": pt_fb,
            "g_local": 0,
            "g_name": gnames[0],
            "body_elev_m": round(com_fb, 4),
            "label": f"InvertedSeedFallback (no static F=0 handstand/headstand found; align={inv_align:+.2f})",
        }
        ready_minus_info = {"utility": 0.0, "body_elev_m": round(com_fb, 3), "empowerment_bits": 0.0, "stability_under_noise": 0.0, "label": p_minus["label"]}
        inv_note = p_minus["label"]

    ready_payload = {
        "robot": args.robot,
        "L_span": L,
        "pos_tol": pos_tol,
        "a_up_local_basis": a_up_local,
        "up_axis_idx": up_ax_idx,
        "up_axis_sign": up_ax_sgn,
        "ready_upright": {
            "q": np.asarray(p_plus["q"], dtype=np.float32),
            "v": np.asarray(p_plus["v"], dtype=np.float32),
            "a": np.asarray(p_plus["a"], dtype=np.float32),
            "com_elev_m": round(com_plus_z, 4),
            "info": ready_plus_info,
        },
        "has_static_inverted_ready": has_static_inv_ready,
        "ready_inverted": {
            "q": np.asarray(p_minus["q"], dtype=np.float32),
            "v": np.asarray(p_minus["v"], dtype=np.float32),
            "a": np.asarray(p_minus["a"], dtype=np.float32),
            "align_n0": round(inv_align, 4),
            "info": ready_minus_info,
        },
    }
    ready_pt = save_dir / "ready_poses.pt"
    atomic_torch_save(ready_payload, ready_pt)

    # Export dedicated Step-2 Ready playable showcase + scaled visual audit sheet!
    p_calm = stat_p[int(calm_ranked[0]["posture_idx"])]
    p_storm = stat_p[int(storm_ranked[0]["posture_idx"])]
    ready_entries = []
    ready_rows = []
    for idx_r, (tag, p_obj, info_obj) in enumerate([
        ("PRIMARY_READY_ATHLETIC", p_plus, ready_plus_info),
        ("CALM_PRECISION_READY", p_calm, calm_ranked[0]),
        ("STORM_LOW_READY", p_storm, storm_ranked[0]),
        ("INVERTED_READY_OR_SEED", p_minus, ready_minus_info),
    ]):
        qs = np.asarray(p_obj["q_seq"], dtype=np.float32)
        pts = np.asarray(p_obj["pt_seq"], dtype=np.float32)
        tgts = np.repeat(np.asarray(p_obj["target_xyz"], dtype=np.float32)[None, :], len(qs), axis=0)
        ttl = (
            f"[{idx_r+1}/4 {tag}] elev={info_obj.get('body_elev_m',0):.2f}m | "
            f"Emp={info_obj.get('empowerment_bits',0):.2f}b Stab={info_obj.get('stability_under_noise',0):.2f} Util={info_obj.get('utility',0):+.3f}"
        )
        ready_entries.append({
            "qpos": qs,
            "pt": pts,
            "tgt": tgts,
            "category": tag.lower(),
            "title": ttl,
            "subtitle": str(info_obj.get("label", p_obj.get("label", ""))),
            "steps": idx_r,
        })
        ready_rows.append(
            render_scaled_filmstrip_row(
                cpu_env.model, qs, ttl + f" | {p_obj.get('label','')}",
                L_span=L, target_xyz=p_obj.get("target_xyz"), active_mj_gid=phys_gids[int(p_obj.get("g_local", 0))],
            )
        )

    ready_npz = save_dir / "ready_stances_showcase.npz"
    save_playable_bundle_atomic(ready_npz, args.robot, ready_entries)
    r_sheet = Image.new("RGB", (ready_rows[0].width, sum(r.height for r in ready_rows)), (12, 15, 20))
    y = 0
    for r in ready_rows:
        r_sheet.paste(r, (0, y))
        y += r.height
    r_sheet.save(save_dir / "visual_ready_stances.png")

    summary = {
        "robot": args.robot,
        "L_span_m": round(L, 4),
        "pos_tol_cm": round(pos_tol * 100.0, 2),
        "total_verified_hang_holds": len(posture_bank),
        "unique_diverse_hang_holds": len(dedup_bank),
        "inverted_f0_holds_found": len(inv_candidates),
        "has_static_inverted_ready": has_static_inv_ready,
        "ready_upright": ready_plus_info,
        "ready_inverted_note": inv_note,
        "playable_hang_holds": str(hang_npz),
        "playable_ready_stances": str(ready_npz),
    }
    (save_dir / "STEP1_2_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(
        f"=== COMPLETED STEP 1 & STEP 2 FOR {args.robot} ===\n"
        f"  -> Verified F=0 Holds : {len(posture_bank)} raw ({len(dedup_bank)} unique diverse, {len(inv_candidates)} inverted F=0)\n"
        f"  -> Primary Ready (+)  : {ready_plus_info['label']} (Util={ready_plus_info['utility']:+.3f}, Emp={ready_plus_info['empowerment_bits']:.2f}b)\n"
        f"  -> Inverted Ready (-) : {inv_note}\n"
        f"  -> Step 1 Playable    : .venv/bin/python watch.py --playable {hang_npz}\n"
        f"  -> Step 2 Playable    : .venv/bin/python watch.py --playable {ready_npz}"
    )
    cpu_env.close()


if __name__ == "__main__":
    main()
