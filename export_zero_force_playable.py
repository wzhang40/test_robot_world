"""Export playable 3D MuJoCo simulator bundles (.npz for `watch.py --playable`) of the Zero-Force Training Set.

Every exported clip is strictly verified on `fp64` CPU MuJoCo with `xfrc_applied === 0` on every frame.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from atlas_5k_core import all_geom_centers_world_cpu, measure_body_scale
from blind_env import BlindRobotEnv
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def replay_cpu_zero_force_with_hold_tail(
    env: BlindRobotEnv,
    morph: dict[str, Any],
    rhand_gid_local: int,
    clip: dict[str, Any],
    target_xyz: np.ndarray,
    pos_tol: float,
    v_calm: float,
    dt: float,
    min_display_steps: int = 38,
) -> dict[str, Any]:
    """Replay `(q_start, v_start, a_start, u_seq)` on `fp64` CPU with `xfrc_applied === 0`.
    If `len(u_seq) < min_display_steps`, extend with `a_end` only while calm hold (`d <= pos_tol`, `spd <= v_calm`) holds.
    """
    env.reset(seed=0)
    env.data.xfrc_applied[:] = 0.0
    env.data.qpos[:] = np.asarray(clip["q_start"], dtype=np.float64)
    env.data.qvel[:] = np.asarray(clip["v_start"], dtype=np.float64)
    env._smoothed_action[:] = np.asarray(clip["a_start"], dtype=np.float64)
    mujoco.mj_forward(env.model, env.data)

    r_bids = morph["robot_bids_list"]
    g_lidx = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos = morph["geom_pos"].detach().cpu().numpy()

    p0 = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
    q_hist = [env.data.qpos.astype(np.float32).copy()]
    pt_hist = [p0.astype(np.float32).copy()]
    p_prev = p0
    d_start = float(np.linalg.norm(p0 - target_xyz))
    v0_norm = float(np.linalg.norm(clip["v_start"]))

    u_seq = np.asarray(clip["u_seq"], dtype=np.float64)
    d_last = d_start
    spd_last = 0.0
    for t_i in range(len(u_seq)):
        assert float(np.max(np.abs(env.data.xfrc_applied))) == 0.0
        env.step(u_seq[t_i])
        p_now = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
        d_last = float(np.linalg.norm(p_now - target_xyz))
        spd_last = float(np.linalg.norm(p_now - p_prev) / dt)
        p_prev = p_now
        q_hist.append(env.data.qpos.astype(np.float32).copy())
        pt_hist.append(p_now.astype(np.float32).copy())

    # Optional sustained calm-hold tail for short post-hang clips so user can inspect posture clearly
    a_hold = np.asarray(clip["a_end"], dtype=np.float64)
    extra_needed = max(0, min_display_steps - len(u_seq))
    for _ in range(extra_needed):
        q_bak = env.data.qpos.copy()
        v_bak = env.data.qvel.copy()
        a_bak = env._smoothed_action.copy()
        assert float(np.max(np.abs(env.data.xfrc_applied))) == 0.0
        env.step(a_hold)
        p_now = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
        d_now = float(np.linalg.norm(p_now - target_xyz))
        spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
        if d_now <= pos_tol * 1.05 and spd_now <= v_calm * 1.05:
            p_prev = p_now
            d_last, spd_last = d_now, spd_now
            q_hist.append(env.data.qpos.astype(np.float32).copy())
            pt_hist.append(p_now.astype(np.float32).copy())
        else:
            env.data.qpos[:] = q_bak
            env.data.qvel[:] = v_bak
            env._smoothed_action[:] = a_bak
            break

    q_arr = np.asarray(q_hist, dtype=np.float32)
    pt_arr = np.asarray(pt_hist, dtype=np.float32)
    tgt_arr = np.repeat(target_xyz[None, :].astype(np.float32), len(q_arr), axis=0)
    return {
        "qpos": q_arr,
        "pt": pt_arr,
        "tgt": tgt_arr,
        "d_start_cm": round(d_start * 100.0, 1),
        "v0_norm": round(v0_norm, 2),
        "d_end_cm": round(d_last * 100.0, 2),
        "spd_end_mps": round(spd_last, 3),
        "dur_s": round((len(q_arr) - 1) * dt, 2),
    }


def save_playable_npz(out_path: Path, robot: str, entries: list[dict[str, Any]]) -> None:
    arrays: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    n_tot = len(entries)
    for idx, c in enumerate(entries):
        kq, kt, kp = f"qpos_{idx:03d}", f"tgt_{idx:03d}", f"pt_{idx:03d}"
        arrays[kq] = c["qpos"].astype(np.float32)
        arrays[kt] = c["tgt"].astype(np.float32)
        arrays[kp] = c["pt"].astype(np.float32)
        # Set descending `steps` so `watch.py --playable` default sort (-steps, -id) plays idx 0, 1, 2, ... in order!
        meta.append({
            "id": idx,
            "key": kq,
            "target_key": kt,
            "pt_key": kp,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "steps": n_tot - idx,
        })
    arrays["metadata_json"] = np.array(json.dumps(meta))
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_path)


def format_clip_entry(clip: dict[str, Any], rep: dict[str, Any], node_xyz: np.ndarray) -> dict[str, Any]:
    kind = str(clip["kind"])
    src = int(clip.get("src", clip["dst"]))
    dst = int(clip["dst"])
    tz = float(node_xyz[dst, 2])
    b_tag = f"Bench#{dst}" if 1 <= dst <= 10 else f"Dense#{dst}"

    if kind == "hang_hold":
        cat = "1_hang_zero_force"
        title = f"[HANG -> F=0] {b_tag} (z={tz:.2f}m) Unassisted Post-Release Equilibrium Hold"
    elif kind == "drop_recover":
        cat = "2_drop_zero_force"
        title = f"[DROP -> F=0] {b_tag} (z={tz:.2f}m) 3D Offset Drop (startErr={rep['d_start_cm']:.1f}cm) -> Unassisted Catch"
    elif kind == "throw_recover":
        cat = "3_throw_zero_force"
        src_lbl = "Node0" if src == 0 else f"Node#{src}"
        title = f"[THROW -> F=0] {src_lbl}->{b_tag} (z={tz:.2f}m, |v0|={rep['v0_norm']:.1f}) Momentum Arrest & Hold"
    elif kind == "drag_homotopy_unassisted":
        cat = "4_drag_homotopy_zero_force"
        src_lbl = "Supine Node0" if src == 0 else f"Node#{src}"
        title = f"[DRAG-HOMOTOPY -> F=0] {src_lbl} -> {b_tag} (z={tz:.2f}m) 100% Unassisted Replay"
    elif kind == "direct_unassisted":
        cat = "5_direct_zero_force"
        src_lbl = "Supine Node0" if src == 0 else f"Node#{src}"
        title = f"[DIRECT -> F=0] {src_lbl} -> {b_tag} (z={tz:.2f}m) Unassisted Trajectory"
    else:
        cat = "6_knn_bridge_zero_force"
        title = f"[k-NN BRIDGE -> F=0] Node#{src} (z={node_xyz[src,2]:.2f}m) -> {b_tag} (z={tz:.2f}m)"

    subtitle = (
        f"fp64 CPU verified xfrc_applied===0 | dur={rep['dur_s']:.2f}s | "
        f"startErr={rep['d_start_cm']:.1f}cm -> endErr={rep['d_end_cm']:.2f}cm (spd={rep['spd_end_mps']:.2f}m/s)"
    )
    return {
        "qpos": rep["qpos"],
        "pt": rep["pt"],
        "tgt": rep["tgt"],
        "category": cat,
        "title": title,
        "subtitle": subtitle,
        "kind": kind,
        "src": src,
        "dst": dst,
        "tz": tz,
        "d_start_cm": rep["d_start_cm"],
        "v0_norm": rep["v0_norm"],
    }


def main() -> None:
    bank_path = Path("zero_force_bank_1L/zero_force_bank.pt")
    bank = torch.load(bank_path, map_location="cpu", weights_only=False)
    b_sum = bank["summary"]
    robot = str(b_sum["robot"])
    node_xyz = np.asarray(bank["node_xyz"], dtype=np.float32)
    raw_clips: list[dict[str, Any]] = bank["clips"]
    rhand_gid_local = int(bank["rhand_gid_local"])

    frame_skip = 10
    action_smoothing = 0.55
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_ref = UniversalMjWarpEnv(
        robot=robot, num_envs=8, frame_skip=frame_skip,
        action_smoothing=action_smoothing, motor_noise=0.0, sensor_noise=0.0, device=device,
    )
    morph = introspect_morphology(gpu_ref)

    cpu_env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    scale = measure_body_scale(gpu_ref, morph, robot, dt)
    pos_tol = float(scale.pos_tol)
    v_calm = float(scale.v_calm)

    all_entries: list[dict[str, Any]] = []
    for c in raw_clips:
        dst = int(c["dst"])
        rep = replay_cpu_zero_force_with_hold_tail(
            cpu_env, morph, rhand_gid_local, c, node_xyz[dst], pos_tol, v_calm, dt, min_display_steps=40
        )
        all_entries.append(format_clip_entry(c, rep, node_xyz))
    cpu_env.close()

    # Order full 299-clip dataset cleanly by category, then highest target z / largest perturbation first
    kind_rank = {
        "hang_hold": 0,
        "drop_recover": 1,
        "throw_recover": 2,
        "drag_homotopy_unassisted": 3,
        "direct_unassisted": 4,
        "knn_bridge": 5,
    }
    all_entries.sort(key=lambda e: (kind_rank.get(e["kind"], 9), -e["tz"], -e["d_start_cm"], -e["v0_norm"]))

    # Build curated 30-clip showcase covering every zero-force primitive (highest/most dynamic examples first!)
    showcase: list[dict[str, Any]] = []
    used_dst_hang: set[int] = set()
    for e in all_entries:
        if e["kind"] == "hang_hold" and e["dst"] not in used_dst_hang:
            # Include high Bench targets (#10 bipedal, #9 tripod, #8/#7 planks, #6 lunge) + diverse low/mid holds
            if e["dst"] in (10, 9, 8, 7, 6, 4, 1) or len(used_dst_hang) < 8:
                showcase.append(e)
                used_dst_hang.add(e["dst"])
                if len(used_dst_hang) >= 8:
                    break

    drops = [e for e in all_entries if e["kind"] == "drop_recover"]
    drops.sort(key=lambda e: (-e["d_start_cm"], -e["tz"]))
    seen_drop_dst: set[int] = set()
    for e in drops:
        if e["dst"] not in seen_drop_dst:
            showcase.append(e)
            seen_drop_dst.add(e["dst"])
            if len(seen_drop_dst) >= 6:
                break

    throws = [e for e in all_entries if e["kind"] == "throw_recover"]
    throws.sort(key=lambda e: (-e["v0_norm"], -e["tz"]))
    seen_throw_dst: set[int] = set()
    for e in throws:
        if e["dst"] not in seen_throw_dst:
            showcase.append(e)
            seen_throw_dst.add(e["dst"])
            if len(seen_throw_dst) >= 6:
                break

    drags = [e for e in all_entries if e["kind"] == "drag_homotopy_unassisted"]
    drags.sort(key=lambda e: (0 if e["src"] == 0 else 1, -e["tz"]))
    seen_drag_dst: set[int] = set()
    for e in drags:
        if e["dst"] not in seen_drag_dst:
            showcase.append(e)
            seen_drag_dst.add(e["dst"])
            if len(seen_drag_dst) >= 6:
                break

    knns = [e for e in all_entries if e["kind"] == "knn_bridge"]
    knns.sort(key=lambda e: (-e["d_start_cm"], -e["tz"]))
    for e in knns[:4]:
        showcase.append(e)

    out_show = Path("zero_force_bank_1L/training_set_showcase_playable.npz")
    out_all = Path("zero_force_bank_1L/training_set_all299_playable.npz")
    save_playable_npz(out_show, robot, showcase)
    save_playable_npz(out_all, robot, all_entries)

    print(f"Saved curated showcase ({len(showcase)} clips) -> {out_show}")
    for i, e in enumerate(showcase):
        print(f"  #{i:02d}: {e['title']} | {e['subtitle']}")
    print(f"Saved full zero-force training set ({len(all_entries)} clips) -> {out_all}")


if __name__ == "__main__":
    main()
