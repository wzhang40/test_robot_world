"""Render `720p` `50 FPS` H.264 `.mp4` Showcase Videos from Curated Per-Body `.npz` Highlight Bundles.

Timing rule (`--clip-seconds 10.0` default):
  - Multi-skill continuous collections (`category == "immortal_continuous_show"`): rendered in full (`20.8s` / `25.6s`).
  - Long clips (`>= 10.0s`, e.g. `24s–44s` steady locomotion): trimmed cleanly to the first `10.0s` (`1.0x` real-time).
  - Short one-shot skills (`< 10.0s`, e.g. `1.6s–4.3s` strikes, catches, rises, holds): played at `1.0x` real-time
    with a `0.40s` end-pose hold and clean replay loop to fill `10.0s` (tagged `[REPLAY]` on repeat passes).

Usage:
  MUJOCO_GL=egl .venv/bin/python play/render_highlights_video.py \
      --playable milestones/highlights_by_body/scorpion_quad_highlights.npz \
      --out milestones/highlights_by_body/videos/scorpion_quad_highlights.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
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
from PIL import Image, ImageDraw, ImageFont

from core.blind_env import BlindRobotEnv
from play.watch import _load_playable_bundle


def _load_fonts() -> tuple[Any, Any, Any]:
    bold_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    reg_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    f_title = f_sub = f_badge = ImageFont.load_default()
    for p in bold_candidates:
        if Path(p).exists():
            f_title = ImageFont.truetype(p, 20)
            f_badge = ImageFont.truetype(p, 16)
            break
    for p in reg_candidates:
        if Path(p).exists():
            f_sub = ImageFont.truetype(p, 16)
            break
    return f_title, f_sub, f_badge


def _add_target_spheres(scn: mujoco.MjvScene, pt_pos: np.ndarray, tgt_pos: np.ndarray, radius: float) -> None:
    """Draw clean 3D target sphere (gold/emerald) + tracked body-point marker (cyan) for catch/strike/reach clips."""
    dist = float(np.linalg.norm(pt_pos - tgt_pos))
    hit = dist <= 2.2 * radius
    tgt_rgba = np.array([0.16, 0.92, 0.48, 0.86] if hit else [1.00, 0.72, 0.12, 0.84], dtype=np.float32)
    pt_rgba = np.array([0.22, 0.86, 1.00, 0.85], dtype=np.float32)
    mat_eye = np.eye(3, dtype=np.float64).reshape(-1)

    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0], dtype=np.float64),
            np.asarray(tgt_pos, dtype=np.float64), mat_eye, tgt_rgba,
        )
        scn.ngeom += 1

    if scn.ngeom < scn.maxgeom:
        g2 = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g2, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.55 * radius, 0.0, 0.0], dtype=np.float64),
            np.asarray(pt_pos, dtype=np.float64), mat_eye, pt_rgba,
        )
        scn.ngeom += 1


def _interp_qpos(model: mujoco.MjModel, q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate generalized coordinates `q0 -> q1` and re-normalize any free/ball joint quaternions."""
    if alpha <= 1e-6:
        return q0
    if alpha >= 1.0 - 1e-6:
        return q1
    q = ((1.0 - alpha) * q0 + alpha * q1).astype(np.float64)
    for j in range(model.njnt):
        jt = int(model.jnt_type[j])
        adr = int(model.jnt_qposadr[j])
        if jt == int(mujoco.mjtJoint.mjJNT_FREE):
            quat = q[adr + 3 : adr + 7]
            nrm = float(np.linalg.norm(quat))
            if nrm > 1e-8:
                if float(np.dot(q0[adr + 3 : adr + 7], quat)) < 0.0:
                    quat = (1.0 - alpha) * q0[adr + 3 : adr + 7] - alpha * q1[adr + 3 : adr + 7]
                    nrm = float(np.linalg.norm(quat))
                q[adr + 3 : adr + 7] = quat / max(nrm, 1e-8)
        elif jt == int(mujoco.mjtJoint.mjJNT_BALL):
            quat = q[adr : adr + 4]
            nrm = float(np.linalg.norm(quat))
            if nrm > 1e-8:
                q[adr : adr + 4] = quat / nrm
    return q


def render_bundle_to_mp4(
    npz_path: Path,
    out_mp4: Path,
    clip_seconds: float = 10.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 50,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    bundle, meta_all, robot = _load_playable_bundle(npz_path)
    meta_all = sorted(meta_all, key=lambda m: (int(m.get("steps", 0)), int(m["id"])))

    env = BlindRobotEnv(robot=robot, randomize_reset=False)
    env.reset(seed=0)
    dt_rec = float(env.model.opt.timestep * env.frame_skip)  # 0.04 s (25 Hz)
    sub_per_tick = max(1, int(round(fps * dt_rec)))          # 2 subframes -> 50 FPS
    eff_fps = int(round(sub_per_tick / dt_rec))

    robot_bids = [b for b in range(1, env.model.nbody) if b not in getattr(env, "_ext_body_ids", [])]
    b_masses = env.model.body_mass[robot_bids]
    b_mass_norm = b_masses / max(float(np.sum(b_masses)), 1e-6)
    g_rads = [
        float(np.linalg.norm(env.data.geom_xpos[g] - env.data.xpos[robot_bids[0]])) + float(env.model.geom_rbound[g])
        for g in range(env.model.ngeom)
        if int(env.model.geom_bodyid[g]) in robot_bids
    ]
    L_cam = max(0.24, 2.0 * max(g_rads, default=0.5))
    marker_rad = max(0.025, 0.038 * L_cam)

    # Offscreen framebuffer cap check
    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, cam)
    cam.distance = 2.05 if robot == "snake" else max(0.70, 2.25 * L_cam)
    cam.elevation = -20.0

    f_title, f_sub, f_badge = _load_fonts()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(eff_fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = 0
    robot_label = Path(robot).stem

    for ci, m in enumerate(meta_all):
        if "key" in m and m["key"] in bundle:
            q_seq = np.asarray(bundle[m["key"]], dtype=np.float64)
        else:
            c_idx = int(m.get("clip_idx", m["id"]))
            c_len = int(m.get("clip_len", bundle["clips_qpos"].shape[1]))
            q_seq = np.asarray(bundle["clips_qpos"][c_idx][:c_len], dtype=np.float64)

        t_seq = np.asarray(bundle[m["target_key"]], dtype=np.float64) if m.get("target_key") in bundle else None
        p_seq = np.asarray(bundle[m["pt_key"]], dtype=np.float64) if m.get("pt_key") in bundle else None

        cat = str(m.get("category", "skill"))
        ttl = str(m.get("title", cat))
        sub = str(m.get("subtitle", ""))
        is_collection = cat == "immortal_continuous_show"

        raw_dur_s = len(q_seq) * dt_rec
        target_dur_s = raw_dur_s if is_collection else float(clip_seconds)
        clip_out_frames = max(1, int(round(target_dur_s * eff_fps)))

        # Compute clean 3/4 profile camera azimuth from net horizontal CoM travel over first 10s
        n_probe = min(len(q_seq) - 1, max(1, int(round(min(raw_dur_s, 10.0) / dt_rec))))
        env.data.qpos[:] = q_seq[0]
        mujoco.mj_forward(env.model, env.data)
        c0 = np.sum(env.data.xipos[robot_bids] * b_mass_norm[:, None], axis=0).copy()
        env.data.qpos[:] = q_seq[n_probe]
        mujoco.mj_forward(env.model, env.data)
        c1 = np.sum(env.data.xipos[robot_bids] * b_mass_norm[:, None], axis=0).copy()
        dxy = c1[:2] - c0[:2]
        if float(np.linalg.norm(dxy)) > 0.35 * L_cam and not is_collection:
            travel_deg = math.degrees(math.atan2(float(dxy[1]), float(dxy[0])))
            cam.azimuth = travel_deg + 112.0
        else:
            cam.azimuth = 128.0

        # Build frame schedule `(tick_i, tick_j, alpha, pass_num, t_in_pass_s)`
        n_raw_sub = max(1, (len(q_seq) - 1) * sub_per_tick + 1)
        hold_sub = int(round(0.40 * eff_fps)) if (not is_collection and raw_dur_s < target_dur_s - 0.15) else 0
        cycle_len = n_raw_sub + hold_sub

        lookat_ema = c0.copy()
        prev_pass = -1

        for ofi in range(clip_out_frames):
            if is_collection or n_raw_sub >= clip_out_frames:
                pass_num = 1
                sub_pos = min(ofi, n_raw_sub - 1)
            else:
                pass_num = (ofi // cycle_len) + 1
                in_cyc = ofi % cycle_len
                sub_pos = min(in_cyc, n_raw_sub - 1)

            ti = min(sub_pos // sub_per_tick, len(q_seq) - 1)
            tj = min(ti + 1, len(q_seq) - 1)
            alpha = float(sub_pos - ti * sub_per_tick) / float(sub_per_tick) if tj > ti else 0.0

            q_interp = _interp_qpos(env.model, q_seq[ti], q_seq[tj], alpha)
            env.data.qpos[:] = q_interp
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)

            com = np.sum(env.data.xipos[robot_bids] * b_mass_norm[:, None], axis=0)
            target_look = np.array([float(com[0]), float(com[1]), max(0.20 * L_cam, float(com[2]))], dtype=np.float64)
            if pass_num != prev_pass:
                lookat_ema = target_look.copy()
                prev_pass = pass_num
            else:
                lookat_ema = 0.84 * lookat_ema + 0.16 * target_look
            cam.lookat[:] = lookat_ema

            renderer.update_scene(env.data, camera=cam)
            if t_seq is not None and p_seq is not None:
                t_int = (1.0 - alpha) * t_seq[ti] + alpha * t_seq[tj]
                p_int = (1.0 - alpha) * p_seq[ti] + alpha * p_seq[tj]
                _add_target_spheres(renderer.scene, p_int, t_int, marker_rad)

            rgb = renderer.render()
            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")

            # Semi-transparent top HUD bar + progress line
            draw.rectangle([(0, 0), (width, 68)], fill=(11, 17, 32, 212))
            prog = float(ofi + 1) / float(clip_out_frames)
            draw.rectangle([(0, 65), (int(width * prog), 68)], fill=(56, 189, 248, 255))

            t_pass_s = min(raw_dur_s, (sub_pos / float(eff_fps)))
            t_clip_s = (ofi + 1) / float(eff_fps)

            if is_collection:
                badge_txt = f"COLLECTION ({raw_dur_s:.1f}s)"
                badge_bg = (16, 185, 129, 225)
            elif pass_num > 1:
                badge_txt = f"REPLAY #{pass_num}"
                badge_bg = (245, 158, 11, 225)
            else:
                badge_txt = f"CLIP {ci+1:02d}/{len(meta_all):02d}"
                badge_bg = (37, 99, 235, 225)

            txt_w = int(math.ceil(draw.textlength(badge_txt, font=f_badge)))
            bw = txt_w + 24
            bx0 = width - bw - 16
            draw.rounded_rectangle([(bx0, 10), (width - 16, 40)], radius=6, fill=badge_bg)
            draw.text((bx0 + 12, 16), badge_txt, fill=(255, 255, 255, 255), font=f_badge)

            max_ttl_px = bx0 - 30
            ttl_disp = ttl
            while len(ttl_disp) > 12 and draw.textlength(ttl_disp, font=f_title) > max_ttl_px:
                ttl_disp = ttl_disp[:-4].rstrip() + "..."

            sub_disp = f"{robot_label}  |  t={t_pass_s:4.1f}s / {raw_dur_s:.1f}s  (slot {t_clip_s:4.1f}s / {target_dur_s:.1f}s)  |  {sub}"
            max_sub_px = width - 32
            while len(sub_disp) > 16 and draw.textlength(sub_disp, font=f_sub) > max_sub_px:
                sub_disp = sub_disp[:-4].rstrip() + "..."

            draw.text((16, 9), ttl_disp, fill=(248, 250, 252, 255), font=f_title)
            draw.text((16, 39), sub_disp, fill=(148, 163, 184, 255), font=f_sub)

            proc.stdin.write(img.tobytes())
            total_frames += 1

        print(f"  [{ci+1:02d}/{len(meta_all):02d}] rendered {cat} ({target_dur_s:.1f}s = {clip_out_frames} frames)", flush=True)

    proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    ret = proc.wait()
    renderer.close()
    env.close()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret}:\n{stderr_bytes.decode('utf-8', errors='replace')}")

    os.replace(tmp_mp4, out_mp4)
    sz_mb = round(out_mp4.stat().st_size / (1024.0 * 1024.0), 2)
    dur_tot = round(total_frames / float(eff_fps), 2)
    el = round(time.perf_counter() - t_wall0, 1)
    print(f"DONE: {out_mp4} | {dur_tot}s ({total_frames} frames @ {eff_fps} FPS) | {sz_mb} MB | wall={el}s", flush=True)
    return {"video": str(out_mp4), "duration_s": dur_tot, "frames": total_frames, "fps": eff_fps, "size_mb": sz_mb}


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 720p 50FPS MP4 showcase video from playable .npz bundle")
    ap.add_argument("--playable", type=str, required=True, help="Path to *_highlights.npz")
    ap.add_argument("--out", type=str, required=True, help="Output .mp4 path")
    ap.add_argument("--clip-seconds", type=float, default=10.0, help="Seconds per non-collection clip")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=50)
    args = ap.parse_args()
    render_bundle_to_mp4(Path(args.playable), Path(args.out), args.clip_seconds, args.width, args.height, args.fps)


if __name__ == "__main__":
    main()
