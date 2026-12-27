"""Renderer & Interactive HTML Explorer for the 5,001-Node Capability Atlas (`render_atlas_5k.py`).

Generates in `<save_dir>`:
  - `workspace_reachability_5parts.png`
  - `transition_matrix_and_apsp.png`
  - `empowerment_and_terminals_3d.png`
  - `noise_robustness_5k.png`
  - `cycles_tricks_and_journeys_filmstrip.png` (with 3D target spheres)
  - `videos/*.mp4` (H.264 via ffmpeg)
  - `atlas_5k_explorer.html`
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from atlas_5k_core import STATUS_HOLD, STATUS_TOUCH, build_5001_nodes
from blind_env import BlindRobotEnv
from spatial_keypoint_ppo import _add_3d_target_markers, introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def _encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()


def _render_frame(
    env: BlindRobotEnv,
    renderer: mujoco.Renderer,
    cam: mujoco.MjvCamera,
    qpos: np.ndarray,
    pt_pos: np.ndarray | None = None,
    tgt_pos: np.ndarray | None = None,
) -> np.ndarray:
    env.data.qpos[:] = qpos.astype(np.float64)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    r_xyz = env.data.body(env._root_name).xpos
    top_z = float(env.data.body(env._top_body_name).xpos[2])
    cam.lookat[0] = float(r_xyz[0])
    cam.lookat[1] = float(r_xyz[1])
    cam.lookat[2] = max(0.22, 0.48 * top_z)
    cam.distance = 2.65
    cam.elevation = -20.0
    cam.azimuth = 126.0
    renderer.update_scene(env.data, camera=cam)
    if pt_pos is not None and tgt_pos is not None:
        _add_3d_target_markers(renderer.scene, pt_pos, tgt_pos)
    return renderer.render().copy()


def plot_workspace_reachability(summary: dict[str, Any], nodes_info: dict[str, Any], node_status: np.ndarray, out_path: Path) -> None:
    part_names = nodes_info["part_names"]
    num_pts = nodes_info["num_pts"]
    pts = nodes_info["pts_xyz"]
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    zs = pts[:, 2]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor="#0e1218")
    for idx, pnm in enumerate(part_names):
        ax = axes[idx // 3, idx % 3]
        ax.set_facecolor("#151b24")
        st = node_status[1 + idx * num_pts : 1 + (idx + 1) * num_pts]
        u_m = st == 0
        t_m = st == STATUS_TOUCH
        h_m = st == STATUS_HOLD
        ax.scatter(r_xy[u_m], zs[u_m], s=14, c="#4b1f29", alpha=0.55, label=f"Unsolved ({int(u_m.sum())})")
        ax.scatter(r_xy[t_m], zs[t_m], s=20, c="#facc15", alpha=0.85, label=f"Touch ({int(t_m.sum())})")
        ax.scatter(r_xy[h_m], zs[h_m], s=22, c="#34d399", alpha=0.90, label=f"HOLD ({int(h_m.sum())})")
        ax.set_title(f"{pnm} (maxHoldZ={summary['phase1']['per_part'][pnm]['max_hold_z']:.2f}m)", color="#f8fafc", fontsize=10)
        ax.set_xlabel("Horizontal radius r_xy (m)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Height z (m)", color="#cbd5e1", fontsize=8)
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.grid(True, color="#263142", alpha=0.5)
        ax.legend(facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5, loc="upper right")

    # 6th panel: altitude survival histogram
    ax = axes[1, 2]
    ax.set_facecolor("#151b24")
    bins = np.linspace(0.0, float(zs.max()) + 0.01, 10)
    b_ctrs = 0.5 * (bins[:-1] + bins[1:])
    for idx, pnm in enumerate(part_names):
        st = node_status[1 + idx * num_pts : 1 + (idx + 1) * num_pts]
        rates = []
        for bi in range(len(bins) - 1):
            bm = (zs >= bins[bi]) & (zs < bins[bi + 1])
            rates.append(float((st[bm] == STATUS_HOLD).mean() * 100.0) if np.any(bm) else 0.0)
        ax.plot(b_ctrs, rates, "-o", lw=1.8, markersize=4, label=pnm)
    ax.set_title("HOLD Rate (%) vs Target Altitude z", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Altitude z (m)", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("HOLD success (%)", color="#cbd5e1", fontsize=8)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.grid(True, color="#263142", alpha=0.5)
    ax.legend(facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)

    p1 = summary["phase1"]
    fig.suptitle(
        f"Half-Cube (3L)^3 Workspace Reachability — {summary['robot']} ({summary['n_nodes']} nodes: "
        f"HOLD={p1['n_hold']}, TOUCH={p1['n_touch_only']}, UNSOLVED={p1['n_unsolved']})",
        color="#f8fafc", fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor="#0e1218")
    plt.close(fig)


def plot_transition_and_apsp(summary: dict[str, Any], d3: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), facecolor="#0e1218")
    for ax in axes.ravel():
        ax.set_facecolor("#151b24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#263142", alpha=0.5)

    # Panel 1: Sparse adjacency spy plot
    ax = axes[0, 0]
    es = d3["edge_src"]
    ed = d3["edge_dst"]
    ax.scatter(ed, es, s=0.35, c="#38bdf8", alpha=0.55, rasterized=True)
    ax.set_xlim(0, summary["n_nodes"])
    ax.set_ylim(summary["n_nodes"], 0)
    num_pts = summary["num_pts"]
    for b in range(5):
        ln = 1 + b * num_pts
        ax.axhline(ln, color="#475569", lw=0.6, alpha=0.7)
        ax.axvline(ln, color="#475569", lw=0.6, alpha=0.7)
    ax.set_title(f"Direct Transition Adjacency ({len(es):,} verified edges)", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Destination node ID (head|lh|rh|lf|rf)", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("Source node ID", color="#cbd5e1", fontsize=8)

    # Panel 2: APSP hop-count histogram
    ax = axes[0, 1]
    hh = summary["apsp"]["hop_hist"]
    if hh:
        xs = [int(k) for k in sorted(hh.keys(), key=lambda x: int(x))]
        ys = [hh[str(x)] / 1e6 for x in xs]
        ax.bar(xs, ys, color="#818cf8", width=0.75)
        ax.set_ylabel("Reachable pairs (millions)", color="#cbd5e1", fontsize=8)
    ax.set_title(f"Exact GPU APSP Hops ({summary['apsp']['reachable_pairs']:,} / {summary['apsp']['total_pairs']:,} pairs)", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Shortest-path hop count", color="#cbd5e1", fontsize=8)

    # Panel 3: Time vs pain Pareto scatter
    ax = axes[1, 0]
    pts = np.asarray(d3.get("pareto_pts", []), dtype=np.float32)
    if len(pts) > 0:
        ax.scatter(pts[:, 0], pts[:, 1], s=14, c="#fb923c", alpha=0.65)
    ax.set_title("Sampled Pairs: Fastest Time vs Min Pain (APSP)", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Fastest APSP time (s)", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("Min cumulative pain metric", color="#cbd5e1", fontsize=8)

    # Panel 4: 0-Teleport verification bar
    ax = axes[1, 1]
    v0 = summary["verify_0tp"]
    vals = [v0.get("rate", 0.0) * 100.0, v0.get("hop_rate", 0.0) * 100.0]
    bars = ax.bar(["Full Multi-Hop\n0-TP Success (%)", "Per-Hop\n0-TP Success (%)"], vals, color=["#34d399", "#38bdf8"], width=0.48)
    ax.set_ylim(0, 115)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"{b.get_height():.1f}%", ha="center", color="#f8fafc", fontsize=9)
    ax.set_title(f"Continuous 0-Teleport Verification (n={v0.get('n_tested', 0)} chains)", color="#f8fafc", fontsize=10)
    ax.set_ylabel("Success rate (%)", color="#cbd5e1", fontsize=8)

    fig.suptitle(f"Transition Map & Exact 25M-Pair APSP — {summary['robot']}", color="#f8fafc", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, facecolor="#0e1218")
    plt.close(fig)


def plot_empowerment_and_terminals(summary: dict[str, Any], nodes_info: dict[str, Any], d3: dict[str, Any], out_path: Path) -> None:
    pts = nodes_info["node_xyz"][1:]
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    zs = pts[:, 2]
    emp0 = d3["emp_bits"][0.0][1:]
    r4 = d3["ms_emp"]["4s"][1:]
    classes = d3["node_class"][1:]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), facecolor="#0e1218")
    for ax in axes.ravel():
        ax.set_facecolor("#151b24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#263142", alpha=0.5)

    # Panel 1: 1-step Blahut-Arimoto empowerment spatial scatter
    ax = axes[0, 0]
    sc = ax.scatter(r_xy, zs, c=emp0, s=8, cmap="plasma", alpha=0.8)
    cb = plt.colorbar(sc, ax=ax)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=7)
    ax.set_title("1-Step Blahut-Arimoto Empowerment E_0 (bits)", color="#f8fafc", fontsize=10)
    ax.set_xlabel("r_xy (m)", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("z (m)", color="#cbd5e1", fontsize=8)

    # Panel 2: 4s Multi-step reach empowerment
    ax = axes[0, 1]
    sc2 = ax.scatter(r_xy, zs, c=r4, s=8, cmap="viridis", alpha=0.8)
    cb2 = plt.colorbar(sc2, ax=ax)
    cb2.ax.tick_params(colors="#cbd5e1", labelsize=7)
    ax.set_title("4-Second Multi-Step Reach Empowerment (bits)", color="#f8fafc", fontsize=10)
    ax.set_xlabel("r_xy (m)", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("z (m)", color="#cbd5e1", fontsize=8)

    # Panel 3: Node class breakdown bar
    ax = axes[1, 0]
    cc = summary["class_counts"]
    names = list(cc.keys())
    vals = [cc[k] for k in names]
    colors = {"CORE_SCC": "#34d399", "TRANSIENT_TO_CORE": "#38bdf8", "TERMINAL_TRAP": "#f97316", "TOUCH_ONLY_DYNAMIC": "#facc15", "UNREACHABLE": "#64748b"}
    bars = ax.barh(names, vals, color=[colors.get(k, "#94a3b8") for k in names])
    for b in bars:
        ax.text(b.get_width() + max(vals, default=1) * 0.015, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", color="#f8fafc", fontsize=8.5)
    ax.set_xlim(0, max(vals, default=1) * 1.18)
    ax.set_title(f"Node Classification (Garden-of-Eden={summary['garden_of_eden_count']})", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Node count", color="#cbd5e1", fontsize=8)

    # Panel 4: Top-10 empowerment hubs
    ax = axes[1, 1]
    top = summary["top_emp_nodes_s0"][:10]
    tlbls = [f"#{t['id']} ({t['part']}, z={t['xyz'][2]:.2f})" for t in top]
    tvals = [t["emp0_bits"] for t in top]
    ax.barh(tlbls[::-1], tvals[::-1], color="#a78bfa")
    ax.set_title("Top-10 Highest-Empowerment Nodes (sigma=0)", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Channel capacity (bits)", color="#cbd5e1", fontsize=8)

    fig.suptitle(f"Empowerment & Terminal-State Structure — {summary['robot']}", color="#f8fafc", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, facecolor="#0e1218")
    plt.close(fig)


def plot_noise_robustness(summary: dict[str, Any], out_path: Path) -> None:
    filt = summary["filtration"]
    sigs = [r["sigma"] for r in filt]
    n_surv = [r["nodes_surv_50"] for r in filt]
    e_p = [r["edge_mean_p"] * 100.0 for r in filt]
    m_emp = [r["mean_emp_bits"] for r in filt]
    x_emp = [r["max_emp_bits"] for r in filt]
    m_pain = [r["mean_node_pain"] for r in filt]
    part_names = list(filt[0]["per_part_weighted_z"].keys()) if filt else []

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), facecolor="#0e1218")
    for ax in axes.ravel():
        ax.set_facecolor("#151b24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#263142", alpha=0.5)

    ax = axes[0, 0]
    ax.plot(sigs, n_surv, "-o", color="#34d399", lw=2.2, label="Surviving HOLD nodes (>=0.50)")
    ax.set_title("Surviving Nodes & Mean Edge Reliability vs sigma", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Noise/gust scale sigma", color="#cbd5e1")
    ax.set_ylabel("Surviving nodes", color="#34d399")
    ax2 = ax.twinx()
    ax2.plot(sigs, e_p, "--s", color="#38bdf8", lw=2.0, label="Mean edge survival (%)")
    ax2.set_ylabel("Edge survival (%)", color="#38bdf8")
    ax2.tick_params(colors="#38bdf8", labelsize=8)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax = axes[0, 1]
    for pnm in part_names:
        ax.plot(sigs, [r["per_part_weighted_z"][pnm] for r in filt], "-o", lw=1.8, markersize=4, label=pnm)
    ax.set_title("Survival-Weighted Mean Altitude z per Body Part", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Noise/gust scale sigma", color="#cbd5e1")
    ax.set_ylabel("Weighted mean target z (m)", color="#cbd5e1")
    ax.legend(facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)

    ax = axes[1, 0]
    ax.plot(sigs, x_emp, "-o", color="#a78bfa", lw=2.2, label="Max empowerment (bits)")
    ax.plot(sigs, m_emp, "-s", color="#f472b6", lw=2.0, label="Mean HOLD empowerment (bits)")
    ax.set_title("Blahut-Arimoto Empowerment Decay vs sigma", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Noise/gust scale sigma", color="#cbd5e1")
    ax.set_ylabel("Channel capacity (bits)", color="#cbd5e1")
    ax.legend(facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax = axes[1, 1]
    ax.plot(sigs, m_pain, "-^", color="#fb7185", lw=2.2)
    ax.set_title("Mean Node Destructive Pain vs sigma", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Noise/gust scale sigma", color="#cbd5e1")
    ax.set_ylabel("Mean destructive pain", color="#cbd5e1")

    fig.suptitle(f"5-Level Noise & Gust Robustness Hierarchy — {summary['robot']}", color="#f8fafc", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, facecolor="#0e1218")
    plt.close(fig)


def build_showcase_filmstrip(
    robot: str,
    frame_skip: int,
    action_smoothing: float,
    clips: list[dict[str, Any]],
    out_png: Path,
    vid_dir: Path,
    skip_videos: bool = False,
) -> None:
    if not clips:
        return
    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=frame_skip, action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False)
    env.reset(seed=0)
    n_cols = 6
    cw, ch, hh = 240, 180, 28
    renderer = mujoco.Renderer(env.model, height=ch, width=cw)
    cam = mujoco.MjvCamera()
    rows = []
    for cl in clips:
        qs = cl["qpos"]
        pts = cl.get("pt")
        tgts = cl.get("target")
        idxs = np.linspace(0, max(0, len(qs) - 1), n_cols).round().astype(int)
        row = Image.new("RGB", (n_cols * cw, ch + hh), (18, 22, 30))
        d = ImageDraw.Draw(row)
        d.text((8, 6), f"{cl['title']}   |   {cl['subtitle']}", fill=(235, 240, 248))
        for ci, fi in enumerate(idxs):
            fi = int(fi)
            fr = _render_frame(env, renderer, cam, qs[fi], pts[fi] if pts is not None else None, tgts[fi] if tgts is not None else None)
            pil = Image.fromarray(fr)
            d2 = ImageDraw.Draw(pil)
            d2.rectangle([0, ch - 18, 72, ch], fill=(0, 0, 0))
            d2.text((4, ch - 15), f"t={fi*0.04:.2f}s", fill=(255, 230, 120))
            row.paste(pil, (ci * cw, hh))
        rows.append(np.asarray(row))
    renderer.close()
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_png)

    if not skip_videos:
        rv = mujoco.Renderer(env.model, height=360, width=480)
        cam_v = mujoco.MjvCamera()
        for idx, cl in enumerate(clips[:6]):
            qs = cl["qpos"]
            pts = cl.get("pt")
            tgts = cl.get("target")
            frames = [_render_frame(env, rv, cam_v, qs[fi], pts[fi] if pts is not None else None, tgts[fi] if tgts is not None else None) for fi in range(len(qs))]
            safe_nm = cl["category"] + f"_{idx}"
            _encode_mp4(frames, vid_dir / f"{safe_nm}.mp4", fps=25)
        rv.close()
    env.close()


def write_html_explorer(summary: dict[str, Any], out_path: Path) -> None:
    p_rows = "".join(
        f"<tr><td><code>{pnm}</code></td><td>{d['hold']}</td><td>{d['touch_only']}</td><td>{d['unsolved']}</td><td>{d['max_hold_z']:.3f} m</td><td>{d['max_touch_z']:.3f} m</td></tr>"
        for pnm, d in summary["phase1"]["per_part"].items()
    )
    f_rows = "".join(
        f"<tr><td>{r['sigma']:.2f}</td><td>{r['nodes_surv_50']}/{r['total_hold_nodes']}</td><td>{r['mean_node_surv']:.3f}</td>"
        f"<td>{r['edge_mean_p']*100:.1f}%</td><td>{r['weighted_mean_z']:.3f} m</td><td>{r['mean_emp_bits']:.2f}</td><td>{r['max_emp_bits']:.2f}</td><td>{r['mean_node_pain']:.3f}</td></tr>"
        for r in summary["filtration"]
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>5,001-Node Half-Cube Transition Map — {summary['robot']}</title>
<style>
body{{background:#0d1117;color:#e6edf3;font-family:system-ui,-apple-system,sans-serif;margin:0;padding:24px 32px;line-height:1.45}}
h1,h2{{color:#f0f6fc;border-bottom:1px solid #30363d;padding-bottom:6px}}
.kpi{{display:flex;gap:14px;flex-wrap:wrap;margin:16px 0 24px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:12px 16px;min-width:155px}}
.card .v{{font-size:22px;font-weight:700;color:#58a6ff}}.card .l{{font-size:12px;color:#8b949e}}
img{{max-width:100%;border-radius:8px;border:1px solid #30363d;margin:10px 0 24px}}
table{{width:100%;border-collapse:collapse;margin:12px 0 26px;font-size:13px}}
th,td{{border:1px solid #30363d;padding:7px 10px;text-align:left}}th{{background:#161b22;color:#79c0ff}}
code{{background:#1f2937;padding:2px 5px;border-radius:4px;color:#d2a8ff}}
</style></head><body>
<h1>5,001-Node Half-Cube Transition Map: <code>{summary['robot']}</code></h1>
<p>Preset: <code>{summary['preset']}</code> | Nodes: <code>{summary['n_nodes']}</code> | Parity: <code>{summary['parity_max_qpos_diff']:.2e}</code> | APSP nx err: <code>{summary['apsp']['networkx_max_err']:.2e}</code> | Wall: <code>{summary['total_wall_sec']:.1f}s</code></p>
<div class="kpi">
  <div class="card"><div class="v">{summary['phase1']['n_hold']}</div><div class="l">HOLD Nodes</div></div>
  <div class="card"><div class="v">{summary['phase1']['n_touch_only']}</div><div class="l">TOUCH-Only Nodes</div></div>
  <div class="card"><div class="v">{summary['phase2']['unique_edges_total']:,}</div><div class="l">Verified Direct Edges</div></div>
  <div class="card"><div class="v">{summary['apsp']['reachable_pairs']:,}</div><div class="l">Reachable APSP Pairs</div></div>
  <div class="card"><div class="v">{summary['verify_0tp']['rate']*100:.1f}%</div><div class="l">0-TP Multi-Hop Rate</div></div>
  <div class="card"><div class="v">{summary['filtration'][0]['max_emp_bits']:.2f} b</div><div class="l">Max Empowerment</div></div>
</div>
<h2>1. Half-Cube (3L)^3 Reachability (5 Body Parts)</h2>
<table><tr><th>Part</th><th>HOLD</th><th>TOUCH-Only</th><th>UNSOLVED</th><th>Max HOLD Z</th><th>Max TOUCH Z</th></tr>{p_rows}</table>
<img src="workspace_reachability_5parts.png"/>
<h2>2. Transition Matrix &amp; Exact 25M-Pair APSP</h2>
<img src="transition_matrix_and_apsp.png"/>
<h2>3. Empowerment &amp; Terminal-State Classification</h2>
<img src="empowerment_and_terminals_3d.png"/>
<h2>4. 5-Level Noise &amp; Gust Robustness Hierarchy</h2>
<table><tr><th>sigma</th><th>Surv Nodes (>=0.5)</th><th>Mean Node Surv</th><th>Mean Edge Surv</th><th>Weighted Z</th><th>Mean Emp (bits)</th><th>Max Emp (bits)</th><th>Mean Pain</th></tr>{f_rows}</table>
<img src="noise_robustness_5k.png"/>
<h2>5. CPU-Verified 0-Teleport Showcase Filmstrip</h2>
<img src="cycles_tricks_and_journeys_filmstrip.png"/>
</body></html>"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Render 5,001-node capability atlas plots, filmstrips, videos & HTML.")
    p.add_argument("--save-dir", type=str, required=True)
    p.add_argument("--skip-videos", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.save_dir)
    summary = json.loads((out_dir / "atlas_5k_summary.json").read_text(encoding="utf-8"))
    d1 = torch.load(out_dir / "phase1_nodes.pt", weights_only=False)
    d3 = torch.load(out_dir / "phase3_analysis.pt", weights_only=False)

    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_env = UniversalMjWarpEnv(robot=summary["robot"], num_envs=1, frame_skip=summary["frame_skip"], action_smoothing=summary["action_smoothing"], device=dev_str)
    morph = introspect_morphology(gpu_env)
    nodes_info = build_5001_nodes(morph, num_pts=summary["num_pts"], grid_seed=202608)
    del gpu_env

    print(f"Rendering 5K Atlas in {out_dir} ({summary['robot']}, {summary['n_nodes']} nodes)...", flush=True)
    plot_workspace_reachability(summary, nodes_info, d1["node_status"], out_dir / "workspace_reachability_5parts.png")
    plot_transition_and_apsp(summary, d3, out_dir / "transition_matrix_and_apsp.png")
    plot_empowerment_and_terminals(summary, nodes_info, d3, out_dir / "empowerment_and_terminals_3d.png")
    plot_noise_robustness(summary, out_dir / "noise_robustness_5k.png")
    build_showcase_filmstrip(
        summary["robot"], summary["frame_skip"], summary["action_smoothing"],
        d3.get("showcase_clips", []),
        out_dir / "cycles_tricks_and_journeys_filmstrip.png",
        out_dir / "videos",
        skip_videos=args.skip_videos,
    )
    write_html_explorer(summary, out_dir / "atlas_5k_explorer.html")
    print(f"Rendered all 5K plots, filmstrip, videos, and HTML explorer in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
