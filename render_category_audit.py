"""Render one 7-frame visual audit row per discovered capability category from `checkpoint_resume.pt`."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from blind_env import BlindRobotEnv
from general_hang_rl_core import extract_phys_geoms
from natural_discovery_engine import render_clip_filmstrip_row
from PIL import Image
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-pt", type=str, default="checkpoints_natural_discovery/checkpoint_resume.pt")
    ap.add_argument("--out-png", type=str, default="checkpoints_natural_discovery/visual_all_categories.png")
    args = ap.parse_args()

    ck = torch.load(args.resume_pt, map_location="cpu", weights_only=False)
    robot = str(ck["robot"])
    skills = ck["skill_archive"]
    postures = ck["posture_bank"]

    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_tmp = UniversalMjWarpEnv(robot=robot, num_envs=4, frame_skip=10, action_smoothing=0.55, device=dev_str)
    morph = introspect_morphology(gpu_tmp)
    phys_gids, _ = extract_phys_geoms(gpu_tmp, morph)
    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, sensor_noise=0.0, randomize_reset=False)
    env.reset(seed=0)

    categories = [
        "HANG_AND_STAND",
        "EXTREME_STAND_OR_INVERT",
        "AIRBORNE_LEAP",
        "FAST_LOCOMOTION",
        "ACROBATIC_SPIN_OR_FLIP",
        "POINT_TRANSITION",
    ]

    rows = []
    # Also render tallest balanced posture by body_elev_m if available
    with_seq = [p for p in postures if "q_seq" in p]
    if with_seq:
        tallest_p = max(with_seq, key=lambda p: float(p.get("body_elev_m", 0.0)))
        rows.append(
            render_clip_filmstrip_row(
                env.model,
                tallest_p["q_seq"],
                f"[TALLEST_BALANCED_POSTURE] {tallest_p['label']}",
                target_xyz=tallest_p.get("target_xyz"),
                active_mj_gid=phys_gids[int(tallest_p["g_local"])],
                n_frames=7,
            )
        )

    for cat in categories:
        cand = sorted([s for s in skills if s["skill_type"] == cat], key=lambda s: -float(s.get("score", 0.0)))
        if not cand:
            continue
        top = cand[0]
        tgt = top.get("target_xyz") if cat in ("HANG_AND_STAND", "POINT_TRANSITION") else None
        mj_gid = phys_gids[int(top["g_local"])] if cat in ("HANG_AND_STAND", "POINT_TRANSITION", "EXTREME_STAND_OR_INVERT") else None
        rows.append(
            render_clip_filmstrip_row(
                env.model,
                top["q_seq"],
                f"[TOP {cat} (n={len(cand)})] {top['label']} | pen={top.get('metrics', {}).get('worst_pen_cm', '?')}",
                target_xyz=tgt,
                active_mj_gid=mj_gid,
                n_frames=7,
            )
        )

    if rows:
        tot_h = sum(r.height for r in rows)
        sheet = Image.new("RGB", (rows[0].width, tot_h), (12, 15, 20))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height
        out = Path(args.out_png)
        sheet.save(out)
        print(f"Saved {len(rows)}-row category visual audit -> {out}")
    env.close()


if __name__ == "__main__":
    main()
