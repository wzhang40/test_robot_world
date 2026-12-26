"""Renderer & Interactive Explorer Builder for Non-ML Capability Atlas (`render_non_ml_atlas.py`).

Generates from a completed `<save_dir>` (created by `discover_body_atlas.py`):
  - `state_transition_graph.png`
  - `noise_hierarchy_and_empowerment.png`
  - `recursive_abstraction_map.png`
  - `extremes_and_tricks_filmstrip.png`
  - `composed_journeys_filmstrip.png`
  - `highlights_extremes_and_tricks.npz`, `highlights_composed_journeys.npz`, `highlights_hubs_by_noise.npz`
  - `videos/*.mp4` (via ffmpeg H.264)
  - `atlas_explorer.html` (self-contained interactive report)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mujoco
import networkx as nx
import numpy as np
from PIL import Image, ImageDraw
import torch

from blind_env import BlindRobotEnv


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
    robot: str,
) -> np.ndarray:
    env.data.qpos[:] = qpos.astype(np.float64)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    root_xyz = env.data.body(env._root_name).xpos
    top_z = float(env.data.body(env._top_body_name).xpos[2])
    cam.lookat[0] = float(root_xyz[0])
    cam.lookat[1] = float(root_xyz[1])
    cam.lookat[2] = max(0.18 if robot != "snake" else 0.08, 0.45 * top_z)
    cam.distance = 1.9 if robot == "snake" else 2.55
    cam.elevation = -20.0
    cam.azimuth = 126.0
    renderer.update_scene(env.data, camera=cam)
    return renderer.render().copy()


def _build_filmstrip_rows(
    env: BlindRobotEnv,
    robot: str,
    entries: list[tuple[str, str, np.ndarray]],
    out_png: Path,
    n_cols: int = 6,
    cell_w: int = 240,
    cell_h: int = 180,
) -> None:
    if not entries:
        return
    renderer = mujoco.Renderer(env.model, height=cell_h, width=cell_w)
    cam = mujoco.MjvCamera()
    rows: list[np.ndarray] = []
    header_h = 28

    for title, subtitle, q_seq in entries:
        T = len(q_seq)
        idxs = np.linspace(0, max(0, T - 1), n_cols).round().astype(int)
        row_img = Image.new("RGB", (n_cols * cell_w, cell_h + header_h), (18, 22, 30))
        draw = ImageDraw.Draw(row_img)
        draw.text((8, 6), f"{title}   |   {subtitle}", fill=(235, 240, 248))
        for ci, fi in enumerate(idxs):
            fr = _render_frame(env, renderer, cam, q_seq[int(fi)], robot)
            pil = Image.fromarray(fr)
            d2 = ImageDraw.Draw(pil)
            d2.rectangle([0, cell_h - 18, 72, cell_h], fill=(0, 0, 0))
            d2.text((4, cell_h - 15), f"t={fi*0.04:.2f}s", fill=(255, 230, 120))
            row_img.paste(pil, (ci * cell_w, header_h))
        rows.append(np.asarray(row_img))
    renderer.close()
    full = np.concatenate(rows, axis=0)
    Image.fromarray(full).save(out_png)


def _save_npz_bundle(out_path: Path, robot: str, clips: list[dict[str, Any]]) -> None:
    if not clips:
        return
    bundle: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    for idx, c in enumerate(clips):
        key = f"qpos_{idx:03d}"
        bundle[key] = np.asarray(c["qpos"], dtype=np.float32)
        meta.append({
            "id": idx,
            "key": key,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "steps": idx,
        })
    bundle["metadata_json"] = np.array(json.dumps(meta))
    np.savez_compressed(out_path, **bundle)


def plot_transition_graph(summary: dict[str, Any], out_path: Path) -> None:
    hubs = summary["hubs"]
    edges = summary["edges_summary"]
    nh = len(hubs)
    emp0 = summary["empowerment_bits"].get("0.0", [0.0] * nh)
    macros = summary["abstraction"]["hub_to_macro"]
    viab_set = set()

    G = nx.DiGraph()
    for h in hubs:
        G.add_node(int(h["id"]))
    for e in edges:
        if int(e["src"]) != int(e["dst"]):
            G.add_edge(int(e["src"]), int(e["dst"]), weight=float(e.get("p_succ", 1.0)))

    fig, ax = plt.subplots(figsize=(11, 8.2), facecolor="#0e1218")
    ax.set_facecolor("#0e1218")
    pos = nx.spring_layout(G, seed=7, k=1.25 / math.sqrt(max(nh, 2)), iterations=80)

    cmap = plt.get_cmap("tab10")
    node_colors = [cmap(int(macros[i]) % 10) for i in range(nh)]
    node_sizes = [160.0 + 260.0 * float(emp0[i]) for i in range(nh)]

    nx.draw_networkx_edges(
        G, pos, ax=ax, edge_color="#6b7a90", alpha=0.38, width=0.9,
        arrows=True, arrowsize=8, connectionstyle="arc3,rad=0.06",
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors, node_size=node_sizes,
        edgecolors="#f1f5f9", linewidths=1.0, alpha=0.92,
    )
    labels = {i: f"{i}" for i in range(nh)}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=7, font_color="#ffffff", font_weight="bold")

    # Mark hub 0 and highest-CoM hub
    hi_id = max(hubs, key=lambda h: h["com_z"])["id"]
    top_emp = int(summary["top_emp_hubs_s0"][0]) if summary["top_emp_hubs_s0"] else 0
    ax.set_title(
        f"Non-ML Capability Transition Graph — {summary['robot']} ({nh} hubs, {len(edges)} verified edges)\n"
        f"Color = Macro-Capability | Size = Empowerment E_0(u) (max {max(emp0):.2f} bits @ #{top_emp}) | Highest CoM = #{hi_id}",
        color="#f1f5f9", fontsize=11, pad=12,
    )
    n_macros = summary["abstraction"]["n_macros"]
    patches = [mpatches.Patch(color=cmap(mi % 10), label=f"Macro {mi}") for mi in range(n_macros)]
    ax.legend(handles=patches, loc="upper right", facecolor="#171d27", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#0e1218")
    plt.close(fig)


def plot_noise_hierarchy(summary: dict[str, Any], out_path: Path) -> None:
    filt = summary["filtration"]
    sigs = [r["sigma"] for r in filt]
    surv_h = [r["surviving_hubs"] for r in filt]
    surv_e = [r["surviving_edges"] for r in filt]
    viab = [r["viability_kernel"] for r in filt]
    scc = [r["largest_scc"] for r in filt]
    mean_emp = [r["mean_emp_bits"] for r in filt]
    max_emp = [r["max_emp_bits"] for r in filt]
    mean_com = [r.get("weighted_mean_com_z", r["mean_surviving_com_z"]) for r in filt]
    mean_pain = [r["mean_hub_pain"] for r in filt]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), facecolor="#0e1218")
    for ax in axes.ravel():
        ax.set_facecolor("#151b24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#263142", alpha=0.6, linewidth=0.6)

    # Panel 1: Surviving Hubs & Viability & Largest SCC
    ax = axes[0, 0]
    ax.plot(sigs, surv_h, "-o", color="#38bdf8", lw=2.2, label="Surviving hubs (>=0.70)")
    ax.plot(sigs, viab, "-s", color="#34d399", lw=2.0, label="Viability kernel")
    ax.plot(sigs, scc, "--^", color="#fbbf24", lw=1.8, label="Largest SCC")
    ax.set_title("Structural Survival vs Noise/Gust sigma", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Disturbance scale sigma", color="#cbd5e1")
    ax.set_ylabel("Node count", color="#cbd5e1")
    ax.legend(facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Panel 2: Empowerment in Bits vs sigma
    ax = axes[0, 1]
    ax.plot(sigs, max_emp, "-o", color="#a78bfa", lw=2.2, label="Max hub empowerment (bits)")
    ax.plot(sigs, mean_emp, "-s", color="#f472b6", lw=2.0, label="Mean hub empowerment (bits)")
    ax.set_title("Blahut-Arimoto Empowerment vs Noise sigma", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Disturbance scale sigma", color="#cbd5e1")
    ax.set_ylabel("Channel capacity (bits)", color="#cbd5e1")
    ax.legend(facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Panel 3: Surviving Edge Count & Mean Surviving CoM Height
    ax = axes[1, 0]
    ax.plot(sigs, surv_e, "-o", color="#60a5fa", lw=2.2, label="Surviving edges (>=0.60)")
    ax.set_title("Mean Surviving Height & Edges vs Noise sigma", color="#f8fafc", fontsize=10)
    ax.set_xlabel("Disturbance scale sigma", color="#cbd5e1")
    ax.set_ylabel("Surviving edges", color="#60a5fa")
    ax2 = ax.twinx()
    ax2.plot(sigs, mean_com, "--d", color="#facc15", lw=2.0, label="Survival-weighted CoM_z (m)")
    ax2.set_ylabel("Survival-weighted CoM_z (m)", color="#facc15")
    ax2.tick_params(colors="#facc15", labelsize=8)
    ax2.spines["right"].set_color("#334155")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, facecolor="#151b24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Panel 4: Storm Pain Shield vs Naive Stand in Storm
    ax = axes[1, 1]
    ext = summary.get("extremes", {})
    p_shield = ext.get("storm_pain_shield", {}).get("mean_pain", 0.0)
    p_naive = ext.get("naive_stand_in_storm", {}).get("mean_pain", 0.0)
    p_vals = [p_shield, p_naive, mean_pain[-1] if mean_pain else 0.0]
    bars = ax.bar(
        ["Storm Pain Shield\n(sigma=0.55)", "Naive Upright Stand\n(sigma=0.55)", "Mean Hub Pain\n(sigma=0.55)"],
        p_vals,
        color=["#34d399", "#f87171", "#fbbf24"],
        width=0.55,
    )
    ax.set_ylim(0.0, max(max(p_vals, default=0.1) * 1.24, 0.2))
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(p_vals, default=0.1) * 0.025, f"{b.get_height():.2f}", ha="center", va="bottom", color="#f8fafc", fontsize=9)
    ax.set_title("Storm Protective Behavior vs Naive Stand", color="#f8fafc", fontsize=10)
    ax.set_ylabel("Mean destructive pain", color="#cbd5e1")

    fig.suptitle(f"Noise-Robustness Hierarchy & Empowerment — {summary['robot']}", color="#f8fafc", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160, facecolor="#0e1218")
    plt.close(fig)


def plot_recursive_abstraction(summary: dict[str, Any], out_path: Path) -> None:
    ab = summary["abstraction"]
    hubs = summary["hubs"]
    nh = len(hubs)
    n_b = ab["n_basins"]
    n_m = ab["n_macros"]
    h2b = ab["hub_to_basin"]
    b2m = ab["basin_to_macro"]
    eigvals = ab.get("eigvals", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.8, 1.0]}, facecolor="#0e1218")
    for ax in (ax1, ax2):
        ax.set_facecolor("#151b24")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    cmap = plt.get_cmap("tab10")
    # Tier Y coordinates: Macros at 2.0, Basins at 1.0, Hubs at 0.0
    x_m = np.linspace(0.1, 0.9, max(n_m, 1)) if n_m > 1 else np.array([0.5])
    x_b = np.linspace(0.06, 0.94, max(n_b, 1)) if n_b > 1 else np.array([0.5])
    x_h = np.linspace(0.03, 0.97, max(nh, 1)) if nh > 1 else np.array([0.5])

    # Order hubs by (macro, basin, com_z) for clean non-crossing tree layout
    h_order = sorted(range(nh), key=lambda i: (b2m[h2b[i]], h2b[i], -hubs[i]["com_z"]))
    hx_map = {hid: x_h[pos_i] for pos_i, hid in enumerate(h_order)}
    b_order = sorted(range(n_b), key=lambda bi: (b2m[bi], bi))
    bx_map = {bid: x_b[pos_i] for pos_i, bid in enumerate(b_order)}

    for hid in range(nh):
        bi = h2b[hid]
        mi = b2m[bi]
        ax1.plot([hx_map[hid], bx_map[bi]], [0.0, 1.0], color=cmap(mi % 10), alpha=0.35, lw=0.9)
    for bi in range(n_b):
        mi = b2m[bi]
        ax1.plot([bx_map[bi], x_m[mi]], [1.0, 2.0], color=cmap(mi % 10), alpha=0.70, lw=2.0)

    for mi in range(n_m):
        ax1.scatter([x_m[mi]], [2.0], s=420, color=cmap(mi % 10), edgecolors="#fff", zorder=5)
        ax1.text(x_m[mi], 2.13, f"Macro {mi}", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
    for bi in range(n_b):
        mi = b2m[bi]
        ax1.scatter([bx_map[bi]], [1.0], s=210, color=cmap(mi % 10), edgecolors="#e2e8f0", zorder=4)
        ax1.text(bx_map[bi], 1.11, f"B{bi}", ha="center", color="#cbd5e1", fontsize=7)
    for hid in range(nh):
        mi = b2m[h2b[hid]]
        ax1.scatter([hx_map[hid]], [0.0], s=48, color=cmap(mi % 10), zorder=3)

    ax1.text(-0.06, 2.0, "L2\nMacro", color="#94a3b8", fontsize=8, va="center", ha="right")
    ax1.text(-0.06, 1.0, "L1\nBasins", color="#94a3b8", fontsize=8, va="center", ha="right")
    ax1.text(-0.06, 0.0, "L0\nHubs", color="#94a3b8", fontsize=8, va="center", ha="right")
    ax1.set_xlim(-0.18, 1.03)
    ax1.set_ylim(-0.22, 2.35)
    ax1.axis("off")
    ax1.set_title(f"Recursive Spectral Abstraction ({nh} Hubs -> {n_b} Basins -> {n_m} Macros)", color="#f8fafc", fontsize=10.5)

    if eigvals:
        ax2.plot(range(len(eigvals)), eigvals, "-o", color="#38bdf8", lw=2.2)
    ax2.set_title("Normalized Graph Laplacian Spectrum", color="#f8fafc", fontsize=10.5)
    ax2.set_xlabel("Eigenvalue index", color="#cbd5e1")
    ax2.set_ylabel("Eigenvalue lambda_k", color="#cbd5e1")
    ax2.tick_params(colors="#cbd5e1", labelsize=8)
    ax2.grid(True, color="#263142", alpha=0.6)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#0e1218")
    plt.close(fig)


def write_html_explorer(summary: dict[str, Any], param_reg: dict[str, Any], out_path: Path) -> None:
    ext_rows = "".join(
        f"<tr><td><code>{nm}</code></td><td>{r['src_hub']}</td><td>{r['peak_com_z']:.3f} m</td>"
        f"<td>{r['peak_geom_z']:.3f} m</td><td>{r['airborne_ticks']}</td><td>{r['max_disp_m']:.2f} m</td>"
        f"<td>{r['cum_flip_deg']:.0f}&deg;</td><td>{r['cum_yaw_deg']:.0f}&deg;</td><td>{r['mean_pain']:.2f}</td></tr>"
        for nm, r in summary.get("extremes", {}).items()
    )
    filt_rows = "".join(
        f"<tr><td>{r['sigma']:.2f}</td><td>{r['surviving_hubs']}/{r['total_hubs']}</td><td>{r['surviving_edges']}</td>"
        f"<td>{r['viability_kernel']}</td><td>{r['largest_scc']}</td><td>{r['mean_emp_bits']:.2f}</td>"
        f"<td>{r['max_emp_bits']:.2f}</td><td>{r['mean_surviving_com_z']:.3f} m</td><td>{r['mean_hub_pain']:.2f}</td></tr>"
        for r in summary.get("filtration", [])
    )
    param_rows = "".join(
        f"<tr><td><code>{p['symbol']}</code></td><td>{p['value']}</td><td>{p['category']}</td>"
        f"<td><code>{p['formula']}</code></td><td>{p['meaning']}</td></tr>"
        for p in param_reg.get("parameters", [])
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Non-ML Capability Atlas — {summary['robot']}</title>
<style>
  body {{ background:#0d1117; color:#e6edf3; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:24px 32px; line-height:1.45; }}
  h1,h2 {{ color:#f0f6fc; border-bottom:1px solid #30363d; padding-bottom:6px; }}
  .kpi {{ display:flex; gap:16px; flex-wrap:wrap; margin:16px 0 24px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px 18px; min-width:160px; }}
  .card .v {{ font-size:24px; font-weight:700; color:#58a6ff; }}
  .card .l {{ font-size:12px; color:#8b949e; }}
  img {{ max-width:100%; border-radius:8px; border:1px solid #30363d; margin:10px 0 24px; }}
  table {{ width:100%; border-collapse:collapse; margin:12px 0 28px; font-size:13px; }}
  th,td {{ border:1px solid #30363d; padding:7px 10px; text-align:left; }}
  th {{ background:#161b22; color:#79c0ff; }}
  code {{ background:#1f2937; padding:2px 5px; border-radius:4px; color:#d2a8ff; }}
</style>
</head>
<body>
<h1>Non-ML Body-World Capability Atlas: <code>{summary['robot']}</code></h1>
<p>Preset: <code>{summary['preset']}</code> | GPU/CPU 1-step parity: <code>{summary['parity_max_qpos_diff']:.2e}</code> | Zero ML/DL/RL | Zero Upright Heuristics | Wall time: <code>{summary['total_wall_sec']:.1f}s</code></p>
<div class="kpi">
  <div class="card"><div class="v">{summary['stage1']['n_hubs']}</div><div class="l">Discovered Hubs ({summary['stage1']['n_stable_hubs']} stable)</div></div>
  <div class="card"><div class="v">{summary['stage2']['verified_edges']}</div><div class="l">Verified Transitions</div></div>
  <div class="card"><div class="v">{summary['stage1']['unique_contact_modes']}</div><div class="l">Contact Topologies</div></div>
  <div class="card"><div class="v">{summary['stage1']['max_geom_z']:.2f} m</div><div class="l">Max Hub Geom Z</div></div>
  <div class="card"><div class="v">{summary['viability_kernel_size']}</div><div class="l">Viability Kernel</div></div>
  <div class="card"><div class="v">{summary['cycles']['total_found']}</div><div class="l">Discovered Cycles</div></div>
</div>
<h2>1. State Transition Graph</h2>
<img src="state_transition_graph.png"/>
<h2>2. Noise-Robustness Hierarchy &amp; Blahut-Arimoto Empowerment</h2>
<img src="noise_hierarchy_and_empowerment.png"/>
<table><tr><th>sigma</th><th>Surviving Hubs</th><th>Surviving Edges</th><th>Viability</th><th>Largest SCC</th><th>Mean Emp (bits)</th><th>Max Emp (bits)</th><th>Mean CoM_z</th><th>Mean Pain</th></tr>{filt_rows}</table>
<h2>3. Recursive Spectral Abstraction</h2>
<img src="recursive_abstraction_map.png"/>
<h2>4. Guinness / Olympic / Red-Bull Extremes &amp; Storm Shield</h2>
<img src="extremes_and_tricks_filmstrip.png"/>
<table><tr><th>Extreme</th><th>Src Hub</th><th>Peak CoM</th><th>Peak Geom Z</th><th>Airborne</th><th>Max Disp</th><th>Flip</th><th>Yaw</th><th>Mean Pain</th></tr>{ext_rows}</table>
<h2>5. Continuous 0-Teleport Multi-Hop Journeys</h2>
<img src="composed_journeys_filmstrip.png"/>
<h2>6. Parameter &amp; Magic-Number Audit Registry</h2>
<table><tr><th>Symbol</th><th>Value</th><th>Category</th><th>Formula / Origin</th><th>Meaning</th></tr>{param_rows}</table>
</body></html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Render plots, filmstrips, videos, bundles & HTML explorer for Non-ML Atlas.")
    p.add_argument("--save-dir", type=str, required=True)
    p.add_argument("--skip-videos", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.save_dir)
    summary = json.loads((out_dir / "atlas_summary.json").read_text(encoding="utf-8"))
    param_reg = json.loads((out_dir / "parameter_registry.json").read_text(encoding="utf-8")) if (out_dir / "parameter_registry.json").exists() else {}
    robot = summary["robot"]

    d1 = torch.load(out_dir / "stage1_hubs.pt", weights_only=False)
    d3 = torch.load(out_dir / "stage3_extremes.pt", weights_only=False)
    d4 = torch.load(out_dir / "stage4_hierarchy.pt", weights_only=False)
    hubs = d1["hubs"]
    ext_champs = d3["extremes"]["champions"]
    hier = d4["hierarchy"]
    journeys = hier["journeys"]

    print(f"Rendering Non-ML Atlas in {out_dir} ({robot})...", flush=True)
    plot_transition_graph(summary, out_dir / "state_transition_graph.png")
    plot_noise_hierarchy(summary, out_dir / "noise_hierarchy_and_empowerment.png")
    plot_recursive_abstraction(summary, out_dir / "recursive_abstraction_map.png")

    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=summary["frame_skip"], action_smoothing=summary["action_smoothing"], sensor_noise=0.0, randomize_reset=False)
    env.reset(seed=0)

    # Extremes filmstrip + NPZ bundle
    ext_entries = []
    ext_clips = []
    for nm, r in ext_champs.items():
        sub = f"hub#{r['src_hub']} | CoM={r['peak_com_z']:.2f}m | peakG={r['peak_geom_z']:.2f}m | air={r['airborne_ticks']} | disp={r['max_disp_m']:.2f}m | pain={r['mean_pain']:.2f}"
        ext_entries.append((nm, sub, r["qpos"]))
        ext_clips.append({"category": "extreme", "title": nm, "subtitle": sub, "qpos": r["qpos"]})
    _build_filmstrip_rows(env, robot, ext_entries, out_dir / "extremes_and_tricks_filmstrip.png")
    _save_npz_bundle(out_dir / "highlights_extremes_and_tricks.npz", robot, ext_clips)

    # Journeys filmstrip + NPZ bundle
    j_entries = []
    j_clips = []
    for j in journeys:
        sub = f"0-TP path={j['node_path']} | {len(j['qpos'])*summary['scale']['dt']:.1f}s | meanPain={j['mean_pain']:.2f}"
        j_entries.append((j["title"], sub, j["qpos"]))
        j_clips.append({"category": "journey", "title": j["title"], "subtitle": sub, "qpos": j["qpos"]})
    _build_filmstrip_rows(env, robot, j_entries, out_dir / "composed_journeys_filmstrip.png")
    _save_npz_bundle(out_dir / "highlights_composed_journeys.npz", robot, j_clips)

    # Hubs-by-noise NPZ bundle (static hold pose repeated 25 frames for watch.py viewer)
    hub_clips = []
    hs_55 = hier["hub_survive"].get("0.55", [0.0] * len(hubs))
    emp_0 = hier["empowerment_bits"].get("0.0", [0.0] * len(hubs))
    for i in np.argsort(-np.array(hs_55)):
        h = hubs[int(i)]
        q_rep = np.repeat(h["qpos"][None, :], 25, axis=0)
        hub_clips.append({
            "category": "hub_by_noise",
            "title": f"Hub #{h['id']} ({h['contact_sig']})",
            "subtitle": f"surv@0.55={hs_55[int(i)]:.2f} | E0={emp_0[int(i)]:.2f} bits | CoM={h['com_z']:.2f}m",
            "qpos": q_rep,
        })
    _save_npz_bundle(out_dir / "highlights_hubs_by_noise.npz", robot, hub_clips)

    # Key MP4 videos
    if not args.skip_videos:
        vid_dir = out_dir / "videos"
        renderer = mujoco.Renderer(env.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        for nm in ("high_jump_airborne", "high_reach_peak", "sprint_distance", "inverted_handstand", "storm_pain_shield", "naive_stand_in_storm"):
            if nm in ext_champs:
                frames = [_render_frame(env, renderer, cam, q, robot) for q in ext_champs[nm]["qpos"]]
                _encode_mp4(frames, vid_dir / f"{nm}.mp4", fps=25)
        for j in journeys[:3]:
            frames = [_render_frame(env, renderer, cam, q, robot) for q in j["qpos"]]
            _encode_mp4(frames, vid_dir / f"journey_{j['id']}_{j['type']}.mp4", fps=25)
        renderer.close()

    env.close()
    write_html_explorer(summary, param_reg, out_dir / "atlas_explorer.html")
    print(f"Rendered all plots, bundles, and HTML explorer in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
