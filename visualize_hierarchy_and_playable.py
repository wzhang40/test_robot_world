"""Generate Top-10 Important State Transition Graphs, Recursive Hierarchy Maps, MP4 Videos,
Playable 3D Bundles (`playable_trajectories.npz`), and Interactive Self-Contained HTML Explorer (`atlas_explorer.html`).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from ams_atlas import (
    ScaleFreeExafferentMetric,
    apply_hub_reflex,
    build_commute_medoid_hierarchy,
    classify_concept_role,
    execute_path_noisy_continuous,
    extract_natural_cycles,
    extract_path,
    query_apsp_custom_weight,
)
from blind_env import BlindRobotEnv


def load_contraction_atlas(ckpt_path: Path) -> tuple[dict[str, Any], ScaleFreeExafferentMetric]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hubs = ckpt["hubs"]
    metric = ScaleFreeExafferentMetric(ckpt["exaff_weights"].numel(), hubs[0]["hold_act"].numel(), device)
    metric.sigma_1 = float(ckpt["sigma_1"])
    metric.weights.copy_(ckpt["exaff_weights"].to(device))
    metric.rms.load_state_dict(ckpt["obs_rms"])
    # Ensure hierarchy uses latest multi-layer Top-10 schema
    hier = ckpt.get("hierarchy", {})
    if "top_important_states" not in hier or "top_macro_edges" not in hier or len(hier.get("top_concepts", [])) < min(10, len(hubs)):
        ckpt["hierarchy"] = build_commute_medoid_hierarchy(hubs, ckpt["edges"], metric, max_top_concepts=10)
    return ckpt, metric


def classical_mds_2d(dist_mat: np.ndarray) -> np.ndarray:
    """Classical metric MDS into 2D with gentle overlap repulsion so Top-10 node cards never collide."""
    K = dist_mat.shape[0]
    if K <= 1:
        return np.zeros((K, 2), dtype=np.float64)
    if K == 2:
        return np.array([[-0.6, 0.0], [0.6, 0.0]], dtype=np.float64)
    D = 0.5 * (dist_mat + dist_mat.T)
    D = np.clip(D, 0.0, np.percentile(D, 95) * 1.15 + 1e-3)
    np.fill_diagonal(D, 0.0)
    J = np.eye(K) - np.ones((K, K)) / float(K)
    B = -0.5 * (J @ (D ** 2) @ J)
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    vals = np.maximum(eigvals[idx[:2]], 1e-4)
    coords = eigvecs[:, idx[:2]] * np.sqrt(vals)[None, :]
    span = np.maximum(coords.max(axis=0) - coords.min(axis=0), 1e-4)
    coords = 2.0 * (coords - 0.5 * (coords.max(axis=0) + coords.min(axis=0))) / span

    # Anisotropic box-repulsion relaxation so wide thumbnail+badge cards never overlap
    rx, ry = 0.80, 0.74
    for _ in range(240):
        for i in range(K):
            for j in range(i + 1, K):
                dx = float(coords[i, 0] - coords[j, 0])
                dy = float(coords[i, 1] - coords[j, 1])
                ell = math.hypot(dx / rx, dy / ry)
                if ell < 1.0:
                    if ell < 1e-4:
                        ang = 0.618 * (i * 7 + j + 1)
                        ux, uy = math.cos(ang), math.sin(ang)
                    else:
                        ux, uy = (dx / rx) / ell, (dy / ry) / ell
                    push = 0.52 * (1.0 - ell)
                    coords[i, 0] += push * ux * rx
                    coords[i, 1] += push * uy * ry
                    coords[j, 0] -= push * ux * rx
                    coords[j, 1] -= push * uy * ry
        coords[:, 0] = np.clip(coords[:, 0], -1.42, 1.42)
        coords[:, 1] = np.clip(coords[:, 1], -1.30, 1.36)
    return coords


def render_state_thumbnail(env: BlindRobotEnv, renderer: mujoco.Renderer, qpos: np.ndarray, top_z: float) -> np.ndarray:
    m, d = env.model, env.data
    d.qpos[:] = qpos.astype(np.float64)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    robot = env.robot
    cam.distance = 1.45 if robot == "snake" else (2.40 if robot == "rover" else 2.10)
    cam.elevation = -22.0
    cam.azimuth = 128.0
    cam.lookat[:] = d.body(env._root_name).xpos
    cam.lookat[2] = max(0.18 if robot != "humanoid_open" else 0.24, top_z * 0.52)
    renderer.update_scene(d, cam)
    return renderer.render().copy()


def encode_qpos_trace_to_mp4(
    robot: str,
    qpos_trace: np.ndarray,
    out_mp4: Path,
    banner_text: str = "",
    width: int = 320,
    height: int = 240,
    fps: int = 25,
    max_frames: int = 125,
) -> tuple[Path, list[dict[str, float]]]:
    """Render a continuous `qpos` trajectory to an H.264 `.mp4` clip and collect per-frame telemetry."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    T = len(qpos_trace)
    if T > max_frames:
        idxs = np.linspace(0, T - 1, max_frames).round().astype(int)
        q_sub = qpos_trace[idxs]
    else:
        q_sub = qpos_trace

    env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = env.model, env.data
    h_render = height - 24 if banner_text else height
    renderer = mujoco.Renderer(m, h_render, width)
    cam = mujoco.MjvCamera()
    cam.distance = 1.55 if robot == "snake" else (2.55 if robot == "rover" else 2.18)
    cam.elevation = -22.0
    cam.azimuth = 128.0

    telemetry: list[dict[str, float]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tdir = Path(tmpdir)
        for fi, q in enumerate(q_sub):
            d.qpos[:] = q.astype(np.float64)
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            tz = float(d.body(env._top_body_name).xpos[2])
            rx, ry = float(d.body(env._root_name).xpos[0]), float(d.body(env._root_name).xpos[1])
            n_con = int(d.ncon)
            telemetry.append({"t": round(fi / float(fps), 2), "z": round(tz, 3), "x": round(rx, 3), "y": round(ry, 3), "contacts": n_con})

            cam.lookat[:] = d.body(env._root_name).xpos
            cam.lookat[2] = max(0.18 if robot != "humanoid_open" else 0.24, tz * 0.50)
            renderer.update_scene(d, cam)
            rgb = renderer.render()
            if banner_text:
                frame = Image.new("RGB", (width, height), (18, 22, 30))
                frame.paste(Image.fromarray(rgb), (0, 24))
                dr = ImageDraw.Draw(frame)
                dr.text((8, 5), banner_text[:52], fill=(245, 220, 125))
                dr.text((width - 96, 5), f"z={tz:.2f}m c={n_con}", fill=(165, 243, 252))
            else:
                frame = Image.fromarray(rgb)
            frame.save(tdir / f"f_{fi:04d}.png")

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(tdir / "f_%04d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "27",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

    renderer.close()
    env.close()
    return out_mp4, telemetry


def simulate_state_hold_and_recovery(
    robot: str,
    hub: dict[str, Any],
    metric: ScaleFreeExafferentMetric,
    steps: int = 56,
    motor_noise: float = 0.03,
    sensor_noise: float = 0.02,
    seed: int = 101,
) -> dict[str, Any]:
    """Simulate a playable clip of a Top-10 state: noisy arrival perturbation + closed-loop reflex stabilization."""
    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=sensor_noise, randomize_reset=False)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    q0 = hub["qpos"].numpy().astype(np.float64).copy()
    v0 = hub["qvel"].numpy().astype(np.float64).copy()
    # Apply noticeable initial perturbation at t=0 and a second live push at t=22 to show active basin recovery!
    for jn in env._joint_names:
        qa = int(env.model.joint(jn).qposadr[0])
        da = int(env.model.joint(jn).dofadr[0])
        q0[qa] += float(rng.normal(0.0, 0.045))
        v0[da] += float(rng.normal(0.0, 0.18))
    env.data.qpos[:] = q0
    env.data.qvel[:] = v0
    env._smoothed_action[:] = hub["sact"].numpy().copy()
    ctrl = env._ctrl_low + 0.5 * (env._smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
    act_ids = [int(env.model.actuator(n).id) for n in env._act_names]
    env.data.ctrl[act_ids] = ctrl
    mujoco.mj_forward(env.model, env.data)
    obs = env._get_obs()

    q_trace = [env.data.qpos.astype(np.float32).copy()]
    z_trace = [float(env.data.body(env._top_body_name).xpos[2])]
    xy0 = env.data.body(env._root_name).xpos[:2].copy()
    ref_o = hub["o_sym"].to(metric.device).unsqueeze(0)
    r_fin = max(float(hub["r_funnel"]) * 1.35, 2.2)
    in_basin = 0

    for t in range(steps):
        if t == 20 and not hub.get("is_moving", False):
            # Mid-clip external velocity nudge to demonstrate closed-loop reflex righting!
            env.data.qvel[:] += rng.normal(0.0, 0.22, size=env.model.nv)
        o_t = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
        cmd = apply_hub_reflex(hub, o_t, metric.device).squeeze(0).cpu().numpy()
        noisy = np.clip(cmd + motor_noise * rng.standard_normal(cmd.shape).astype(np.float32), -1.0, 1.0)
        obs, _, _, _, info = env.step(noisy)
        q_trace.append(info["qpos"].copy())
        z_trace.append(float(info["observer"]["top_z"]))
        o_post = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=metric.device))
        if float(metric.paired_dist(o_post, ref_o).item()) <= r_fin:
            in_basin += 1

    xy_disp = float(np.linalg.norm(env.data.body(env._root_name).xpos[:2] - xy0))
    env.close()
    return {
        "qpos_trace": np.stack(q_trace, axis=0),
        "hold_pct": 100.0 * in_basin / max(1, steps),
        "peak_z": float(max(z_trace)),
        "final_z": float(np.mean(z_trace[-8:])),
        "xy_disp": xy_disp,
    }


def plot_top10_transition_network(
    robot: str,
    hubs: list[dict[str, Any]],
    hier: dict[str, Any],
    coords_2d: np.ndarray,
    thumbs: list[np.ndarray],
    out_png: Path,
) -> None:
    """Plot the Top-10 Most Important States as 3D pose thumbnails with curved directed transition arrows."""
    top_ids = hier.get("top_important_states", hier["top_concepts"])[: len(coords_2d)]
    clusters = hier["clusters"]
    macro_edges = hier.get("top_macro_edges", [])
    id_to_idx = { int(hid): i for i, hid in enumerate(top_ids) }
    max_lev = max((float(h["active_leverage"]) for h in hubs), default=1.0)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(14.5, 10.2), dpi=155)
    fig.patch.set_facecolor("#0f131a")
    ax.set_facecolor("#141923")

    # Draw directed transition arrows between Top-10 states
    shown_edges = [
        me for me in macro_edges
        if int(me["src"]) in id_to_idx and int(me["dst"]) in id_to_idx and (me["medoid_reachable"] or me["direct_family_edges"] > 0)
    ]
    max_flux = max((float(me["family_flux"]) for me in shown_edges), default=1.0)
    for rank_e, me in enumerate(shown_edges[:28]):
        i, j = id_to_idx[int(me["src"])], id_to_idx[int(me["dst"])]
        p_a, p_b = coords_2d[i], coords_2d[j]
        flux_norm = float(me["family_flux"]) / max(max_flux, 1e-4)
        is_direct = me["direct_family_edges"] > 0
        col = "#38bdf8" if (me["medoid_reachable"] and is_direct) else ("#a78bfa" if me["medoid_reachable"] else "#64748b")
        lw = 1.2 + 2.4 * min(1.0, flux_norm + 0.35 * float(me.get("cum_prob", 0.0)))
        rad = 0.19 if i < j else 0.24
        arr = FancyArrowPatch(
            posA=(float(p_a[0]), float(p_a[1])),
            posB=(float(p_b[0]), float(p_b[1])),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=8,head_width=5",
            linewidth=lw,
            color=col,
            alpha=0.78 if me["medoid_reachable"] else 0.40,
            shrinkA=38,
            shrinkB=40,
            zorder=2,
        )
        ax.add_patch(arr)
        if rank_e < 14 and me["medoid_reachable"]:
            mid = 0.5 * (p_a + p_b)
            perp = np.array([-(p_b[1] - p_a[1]), p_b[0] - p_a[0]])
            pn = float(np.linalg.norm(perp))
            if pn > 1e-5:
                perp = perp / pn
            lbl_xy = mid + (0.14 if i < j else -0.16) * perp
            ax.text(
                float(lbl_xy[0]),
                float(lbl_xy[1]),
                f"{me['n_hops']}h / {me['time_s']:.1f}s ({100*me['cum_prob']:.0f}%)",
                fontsize=7.3,
                color="#e2e8f0",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor=col, alpha=0.82, lw=0.7),
                zorder=4,
            )

    # Place 3D pose thumbnail cards + metadata badges at each Top-10 node
    for idx, hid in enumerate(top_ids):
        h = hubs[hid]
        x, y = float(coords_2d[idx, 0]), float(coords_2d[idx, 1])
        reach = bool(h["reachable_from_origin"])
        border_col = "#22c55e" if (hid == 0) else ("#38bdf8" if reach else "#f59e0b")
        im_box = OffsetImage(thumbs[idx], zoom=0.52)
        ab = AnnotationBbox(
            im_box,
            (x, y),
            frameon=True,
            pad=0.22,
            bboxprops=dict(facecolor="#1e293b", edgecolor=border_col, linewidth=2.3, boxstyle="round,pad=0.18"),
            zorder=5,
        )
        ax.add_artist(ab)

        fam_pct = 100.0 * len(clusters.get(hid, [hid])) / max(1, len(hubs))
        role_short = classify_concept_role(h, max_lev).replace(" Medoid", "").replace("Balance ", "")
        stab = f"Tube {100*h.get('tube_coherence',0.8):.0f}%" if h.get("is_moving") else f"Hold {100*h['p_stay']:.0f}%"
        badge = (
            f"C{idx} (#{hid}) [{'ORIGIN' if hid==0 else ('REACH' if reach else 'ISLAND')}]\n"
            f"{role_short}\n"
            f"Lev={h['active_leverage']:.1f} | {stab} | Fam={fam_pct:.0f}% | z={h['observer']['top_z']:.2f}m"
        )
        ax.text(
            x,
            y - 0.255,
            badge,
            fontsize=7.7,
             ha="center",
            va="top",
            color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#0f172a", edgecolor=border_col, alpha=0.92, lw=1.1),
            zorder=6,
        )

    ax.set_xlim(-1.68, 1.68)
    ax.set_ylim(-1.76, 1.58)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"Top-{len(top_ids)} Most Important States & Verified Directed Transitions — {robot.upper()} "
        f"({len(hubs)} Error Balls, {len(hier['layers'])} Recursive Hierarchy Layers)",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        color="#fde68a",
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_recursive_hierarchy_and_percolation(
    robot: str,
    ckpt: dict[str, Any],
    out_png: Path,
) -> None:
    """Plot the learned multi-layer recursive abstraction tree (`L_top -> ... -> L0`) + percolation history."""
    hier = ckpt["hierarchy"]
    layers = hier["layers"]
    hubs = ckpt["hubs"]
    ph = ckpt.get("percolation_history", [])

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=155, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#0f131a")
    for ax in axes:
        ax.set_facecolor("#141923")

    # Panel A: Non-Crossing Top-Down DFS Recursive Abstraction Tree (`L_top -> ... -> L0`)
    ax = axes[0]
    L = len(layers)
    ordered_nodes: list[list[int]] = [[] for _ in range(L)]
    ordered_nodes[L - 1] = [int(n) for n in layers[L - 1]["nodes"]]
    for li in range(L - 1, 0, -1):
        ch_map = layers[li].get("children_of", {})
        seen_c: set[int] = set()
        lvl_ord: list[int] = []
        for p_id in ordered_nodes[li]:
            kids = [int(c) for c in ch_map.get(p_id, ch_map.get(str(p_id), []))]
            for k_id in kids:
                if k_id not in seen_c:
                    seen_c.add(k_id)
                    lvl_ord.append(k_id)
        for rem_id in layers[li - 1]["nodes"]:
            if int(rem_id) not in seen_c:
                seen_c.add(int(rem_id))
                lvl_ord.append(int(rem_id))
        ordered_nodes[li - 1] = lvl_ord

    pos_by_lvl: list[dict[int, tuple[float, float]]] = []
    for li in range(L):
        nodes = ordered_nodes[li]
        y = float(li) / max(1, L - 1)
        K_n = len(nodes)
        xs = np.linspace(0.04, 0.96, K_n) if K_n > 1 else np.array([0.5])
        pos_by_lvl.append({int(nid): (float(xs[idx]), y) for idx, nid in enumerate(nodes)})

    # Align upper medoid x-positions smoothly (blending even spacing with children mean so top labels never collide!)
    for li in range(1, L):
        ch_map = layers[li].get("children_of", {})
        y = float(li) / max(1, L - 1)
        blend = 0.30 if li == L - 1 else 0.72
        for p_id in ordered_nodes[li]:
            even_x = pos_by_lvl[li][p_id][0]
            kids = [int(c) for c in ch_map.get(p_id, []) if int(c) in pos_by_lvl[li - 1]]
            if kids:
                mean_kx = float(np.mean([pos_by_lvl[li - 1][k][0] for k in kids]))
                pos_by_lvl[li][p_id] = ((1.0 - blend) * even_x + blend * mean_kx, y)

    # Draw parent-child tree links between adjacent recursive layers
    for li in range(1, L):
        p_map = layers[li].get("parent_of_prev", {})
        for child_id, par_id in p_map.items():
            c_int, p_int = int(child_id), int(par_id)
            if c_int in pos_by_lvl[li - 1] and p_int in pos_by_lvl[li]:
                x0, y0 = pos_by_lvl[li - 1][c_int]
                x1, y1 = pos_by_lvl[li][p_int]
                alpha = 0.16 if li == 1 and len(layers[0]["nodes"]) > 180 else 0.48
                ax.plot([x0, x1], [y0, y1], color="#64748b", linewidth=0.75 if li == 1 else 1.25, alpha=alpha, zorder=1)

    for li, ldict in enumerate(layers):
        nodes = ordered_nodes[li]
        y = float(li) / max(1, L - 1)
        xs = [pos_by_lvl[li][int(n)][0] for n in nodes]
        cols = ["#22c55e" if int(n) == 0 else ("#38bdf8" if hubs[int(n)]["reachable_from_origin"] else "#f59e0b") for n in nodes]
        sz = 14 if (li == 0 and len(nodes) > 160) else (36 if li == 0 else 65 + 24 * li)
        ax.scatter(xs, [y] * len(nodes), s=sz, c=cols, edgecolors="#0f172a", linewidths=0.7, zorder=3)
        ax.text(
            -0.02,
            y,
            f"L{li}\n({len(nodes)})",
            fontsize=8.6,
            fontweight="bold",
            color="#e2e8f0",
            ha="right",
            va="center",
        )
        if li == L - 1:
            for rank_i, nid in enumerate(nodes):
                x_n = pos_by_lvl[li][int(nid)][0]
                mcnt = ldict.get("member_counts", {}).get(nid, len(hier["clusters"].get(nid, [nid])))
                ax.text(
                    x_n,
                    y + 0.055,
                    f"C{rank_i}(#{nid})\n{mcnt}b",
                    fontsize=7.3,
                    ha="center",
                    va="bottom",
                    color="#fde68a",
                )

    ax.set_xlim(-0.11, 1.02)
    ax.set_ylim(-0.08, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"A. Learned Recursive Commute k-Medoids Hierarchy ({' -> '.join(str(len(l['nodes'])) for l in layers)} balls)",
        fontsize=11.4,
        fontweight="bold",
        color="#f8fafc",
    )

    # Panel B: State-Space Percolation & Edge Growth over Exploration Time
    ax = axes[1]
    ax.grid(True, alpha=0.22, linestyle="--")
    if ph:
        t_min = [float(r["elapsed_s"]) / 60.0 for r in ph]
        ax.plot(t_min, [100.0 * r["largest_wcc_frac"] for r in ph], color="#4ade80", lw=2.2, label="Giant WCC %")
        ax.plot(t_min, [100.0 * r["origin_reach_frac"] for r in ph], color="#38bdf8", lw=2.1, label="Origin-Reachable %")
        ax.plot(t_min, [100.0 * r["largest_scc_frac"] for r in ph], color="#f472b6", lw=1.9, label="Giant Ergodic SCC %")
        ax.set_ylim(0, 104)
        ax.set_xlabel("GPU Exploration Time (minutes)")
        ax.set_ylabel("Graph Component Coverage (%)")
        ax2 = ax.twinx()
        ax2.plot(t_min, [r["n_balls"] for r in ph], color="#facc15", linestyle="--", lw=1.6, label="Error Balls |V|")
        ax2.plot(t_min, [r["n_unique_edges"] for r in ph], color="#a78bfa", linestyle=":", lw=1.8, label="Verified Edges |E|")
        ax2.set_ylabel("Balls |V| & Verified Edges |E|", color="#cbd5e1")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="lower right", framealpha=0.45)
    ax.set_title(f"B. {robot.upper()} State-Space Percolation Dynamics", fontsize=11.4, fontweight="bold", color="#f8fafc")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def process_single_robot_atlas(atlas_dir: Path, max_videos: int = 20) -> dict[str, Any]:
    """Build Top-10 plots, playable MP4 videos, `playable_trajectories.npz`, and compact UI payload for one robot."""
    ckpt_path = atlas_dir / "contraction_atlas.pt"
    ckpt, metric = load_contraction_atlas(ckpt_path)
    robot = str(ckpt["robot"])
    hubs = ckpt["hubs"]
    edges = ckpt["edges"]
    hier = ckpt["hierarchy"]
    top_ids = [int(x) for x in hier.get("top_important_states", hier["top_concepts"])[:10]]
    clusters = hier["clusters"]
    max_lev = max((float(h["active_leverage"]) for h in hubs), default=1.0)

    # 1. 2D MDS Layout & 3D Pose Thumbnails for Top-10 Important States
    d_comm = hier["d_comm"]
    sub_comm = d_comm[np.ix_(top_ids, top_ids)]
    coords_2d = classical_mds_2d(sub_comm)

    env_th = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    rend_th = mujoco.Renderer(env_th.model, 170, 190)
    thumbs: list[np.ndarray] = []
    thumbs_b64: list[str] = []
    for hid in top_ids:
        rgb = render_state_thumbnail(env_th, rend_th, hubs[hid]["qpos"].numpy(), float(hubs[hid]["observer"]["top_z"]))
        thumbs.append(rgb)
        with tempfile.NamedTemporaryFile(suffix=".jpg") as tf:
            Image.fromarray(rgb).save(tf.name, format="JPEG", quality=84)
            thumbs_b64.append("data:image/jpeg;base64," + base64.b64encode(Path(tf.name).read_bytes()).decode("ascii"))
    rend_th.close()
    env_th.close()

    plot_top10_transition_network(robot, hubs, hier, coords_2d, thumbs, atlas_dir / "top10_transition_graph.png")
    plot_recursive_hierarchy_and_percolation(robot, ckpt, atlas_dir / "recursive_hierarchy_tree.png")

    # 2. Synthesize Playable Trajectories & MP4 Video Clips
    vid_dir = atlas_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    playable_clips: list[dict[str, Any]] = []
    npz_arrays: dict[str, Any] = {"robot": np.array(robot)}

    def _register_clip(
        category: str,
        title: str,
        subtitle: str,
        q_trace: np.ndarray,
        watch_cmd: str,
        src_state: int = -1,
        dst_state: int = -1,
        embed_video: bool = True,
    ) -> int:
        cid = len(playable_clips)
        key = f"qpos_{cid:02d}"
        mp4_path = vid_dir / f"clip_{cid:02d}_{category}.mp4"
        _, telem = encode_qpos_trace_to_mp4(robot, q_trace, mp4_path, banner_text=title)
        b64_mp4 = ""
        if embed_video and cid < max_videos:
            b64_mp4 = "data:video/mp4;base64," + base64.b64encode(mp4_path.read_bytes()).decode("ascii")
        npz_arrays[key] = q_trace.astype(np.float32)
        playable_clips.append(
            {
                "id": cid,
                "key": key,
                "category": category,
                "title": title,
                "subtitle": subtitle,
                "mp4_file": str(mp4_path.relative_to(atlas_dir)),
                "video_b64": b64_mp4,
                "n_frames": int(len(q_trace)),
                "duration_s": round(len(q_trace) * 0.04, 2),
                "src_ball": int(src_state),
                "dst_ball": int(dst_state),
                "watch_cmd": watch_cmd,
                "telemetry": telem,
            }
        )
        return cid

    # A. Top-10 Important State Active Stabilization & Perturbation-Recovery Clips
    state_clip_map: dict[int, int] = {}
    for rank_i, hid in enumerate(top_ids):
        h = hubs[hid]
        sim_h = simulate_state_hold_and_recovery(robot, h, metric, steps=54, seed=100 + rank_i)
        role = classify_concept_role(h, max_lev)
        fam_pct = 100.0 * len(clusters.get(hid, [hid])) / max(1, len(hubs))
        cid = _register_clip(
            category="top_state",
            title=f"C{rank_i} (Ball #{hid}): {role}",
            subtitle=(
                f"{'Origin-Reachable' if h['reachable_from_origin'] else 'Unbridged Island'} | "
                f"Lev={h['active_leverage']:.2f} | Noisy Recovery Hold={sim_h['hold_pct']:.0f}% | "
                f"Family={fam_pct:.1f}% | z={sim_h['final_z']:.2f}m"
            ),
            q_trace=sim_h["qpos_trace"],
            watch_cmd=f".venv/bin/python watch.py --checkpoint {atlas_dir}/contraction_atlas.pt --concept {rank_i}",
            src_state=hid,
            dst_state=hid,
        )
        state_clip_map[hid] = cid

    # B. Multi-Criteria Shortest Paths & Top Inter-Concept Transitions (0 Teleports!)
    _, nxt_risk, be_risk = query_apsp_custom_weight(len(hubs), edges, mode="risk")
    _, nxt_time, be_time = query_apsp_custom_weight(len(hubs), edges, mode="time")
    _, nxt_eff, be_eff = query_apsp_custom_weight(len(hubs), edges, mode="effort")

    reach_summits = sorted(
        [h for h in hubs if h["reachable_from_origin"] and h["id"] != 0 and not h.get("is_moving", False)],
        key=lambda h: (float(h["active_leverage"]) + 1.5 * float(h["observer"]["top_z"]) + 0.8 * float(h["observer"].get("ext_obj_disp", 0.0))),
        reverse=True,
    )
    if reach_summits:
        g_hub = reach_summits[0]
        gid = int(g_hub["id"])
        for mode_lbl, nxt_m, be_m in [("Safest Climb", nxt_risk, be_risk), ("Fastest Transit", nxt_time, be_time), ("Min-Effort Path", nxt_eff, be_eff)]:
            pe = extract_path(nxt_m, be_m, 0, gid)
            if pe:
                ex = execute_path_noisy_continuous(robot, hubs, pe, metric, nxt_mat=nxt_m, best_edge_map=be_m)
                _register_clip(
                    category="transition",
                    title=f"{mode_lbl}: #0 -> Ball #{gid}",
                    subtitle=(
                        f"0-Teleport Noisy Closed-Loop: {ex['hops_hit']}/{ex['total_hops']} hops | "
                        f"peakZ={ex['peak_z']:.2f}m, finalZ={ex['final_z']:.2f}m, hold={ex['hold_pct']:.0f}%, xy={ex['xy_disp']:.2f}m"
                    ),
                    q_trace=ex["qpos_trace"],
                    watch_cmd=f".venv/bin/python watch.py --checkpoint {atlas_dir}/contraction_atlas.pt --skill {gid}",
                    src_state=0,
                    dst_state=gid,
                )
                break

    # Top 3 distinct Inter-Concept Macro-Transitions (`C_a -> C_b`)
    added_macro = 0
    for me in hier.get("top_macro_edges", []):
        if added_macro >= 3:
            break
        sa, sb = int(me["src"]), int(me["dst"])
        if not me["medoid_reachable"] or sa == 0 and reach_summits and sb == int(reach_summits[0]["id"]):
            continue
        pe = extract_path(nxt_risk, be_risk, sa, sb)
        if not pe:
            continue
        ex = execute_path_noisy_continuous(robot, hubs, pe, metric, start_hub_id=sa, nxt_mat=nxt_risk, best_edge_map=be_risk)
        ca_idx = top_ids.index(sa) if sa in top_ids else -1
        cb_idx = top_ids.index(sb) if sb in top_ids else -1
        tag_a = f"C{ca_idx}(#{sa})" if ca_idx >= 0 else f"#{sa}"
        tag_b = f"C{cb_idx}(#{sb})" if cb_idx >= 0 else f"#{sb}"
        _register_clip(
            category="transition",
            title=f"Macro-Transition {tag_a} -> {tag_b}",
            subtitle=(
                f"{ex['hops_hit']}/{ex['total_hops']} noisy hops (flux={me['family_flux']:.1f}) | "
                f"peakZ={ex['peak_z']:.2f}m, hold={ex['hold_pct']:.0f}%, xy={ex['xy_disp']:.2f}m"
            ),
            q_trace=ex["qpos_trace"],
            watch_cmd=f".venv/bin/python watch.py --playable {atlas_dir}/playable_trajectories.npz --clip {len(playable_clips)}",
            src_state=sa,
            dst_state=sb,
        )
        added_macro += 1

    # C. Emergent Natural Periodic Cycles (2 Continuous Laps, 0 Teleports!)
    cycs = ckpt.get("natural_cycles") or extract_natural_cycles(hubs, edges, metric, top_k=3)
    for ci, cyc in enumerate(cycs[:2], start=1):
        sn = int(cyc["start_node"])
        pre = extract_path(nxt_time, be_time, 0, sn) if (cyc.get("origin_reachable") and sn != 0) else []
        start_c = 0 if (cyc.get("origin_reachable") and pre) else sn
        two_laps = (pre if start_c == 0 else []) + cyc["edges"] + cyc["edges"]
        ex_c = execute_path_noisy_continuous(robot, hubs, two_laps, metric, start_hub_id=start_c, hold_steps=14)
        chain_s = "->".join(str(x) for x in cyc["nodes"])
        _register_clip(
            category="cycle",
            title=f"Natural 2-Lap Gait Cycle #{ci} [{chain_s}]",
            subtitle=(
                f"0-Teleport Noisy 2-Lap: {ex_c['hops_hit']}/{ex_c['total_hops']} hops | "
                f"xy={ex_c['xy_disp']:.2f}m, peakZ={ex_c['peak_z']:.2f}m, T={0.04*cyc['period_steps']:.2f}s"
            ),
            q_trace=ex_c["qpos_trace"],
            watch_cmd=f".venv/bin/python watch.py --playable {atlas_dir}/playable_trajectories.npz --clip {len(playable_clips)}",
            src_state=sn,
            dst_state=sn,
        )

    # D. High-Virtuosity Dynamic Excursions / Tricks (`KL-Precision * Excursion * Recovery`)
    tricks = sorted([e for e in edges if float(e.get("trick_score", 0.0)) > 0.4], key=lambda e: float(e["trick_score"]), reverse=True)
    seen_tp: set[tuple[int, int]] = set()
    for te in tricks:
        if len(seen_tp) >= 2:
            break
        pair = (int(te["src"]), int(te["dst"]))
        if pair in seen_tp:
            continue
        seen_tp.add(pair)
        is_r = bool(hubs[pair[0]]["reachable_from_origin"])
        pre_t = extract_path(nxt_risk, be_risk, 0, pair[0]) if (is_r and pair[0] != 0) else []
        st_h = 0 if (is_r and (pair[0] == 0 or pre_t)) else pair[0]
        full_t = (pre_t if st_h == 0 else []) + [te]
        ex_t = execute_path_noisy_continuous(robot, hubs, full_t, metric, start_hub_id=st_h)
        _register_clip(
            category="trick",
            title=f"High-Virtuosity Trick #{len(seen_tp)} (#{pair[0]} -> #{pair[1]})",
            subtitle=(
                f"Virtuosity KL={te['kl_precision']:.2f} nats (p={100*te['p_skill']:.0f}% vs rand={100*te['p_rand']:.0f}%) | "
                f"peakZ={ex_t['peak_z']:.2f}m, air={ex_t['airborne_ticks']} ticks, hold={ex_t['hold_pct']:.0f}%"
            ),
            q_trace=ex_t["qpos_trace"],
            watch_cmd=f".venv/bin/python watch.py --playable {atlas_dir}/playable_trajectories.npz --clip {len(playable_clips)}",
            src_state=pair[0],
            dst_state=pair[1],
        )

    # Save `playable_trajectories.npz` for `watch.py --playable`
    meta_slim = [{k: v for k, v in c.items() if k != "video_b64"} for c in playable_clips]
    npz_arrays["metadata_json"] = np.array(json.dumps(meta_slim))
    np.savez_compressed(atlas_dir / "playable_trajectories.npz", **npz_arrays)

    # Build JSON summary for interactive HTML UI
    top_nodes_ui = []
    for rank_i, hid in enumerate(top_ids):
        h = hubs[hid]
        fam_mems = clusters.get(hid, [hid])
        top_nodes_ui.append(
            {
                "rank": rank_i,
                "label": f"C{rank_i}",
                "ball_id": hid,
                "x": round(float(coords_2d[rank_i, 0]), 4),
                "y": round(float(coords_2d[rank_i, 1]), 4),
                "role": classify_concept_role(h, max_lev),
                "reachable": bool(h["reachable_from_origin"]),
                "is_moving": bool(h.get("is_moving", False)),
                "leverage": round(float(h["active_leverage"]), 2),
                "stability_pct": round(100.0 * float(h.get("tube_coherence", 0.8) if h.get("is_moving") else h["p_stay"]), 0),
                "family_size": len(fam_mems),
                "family_pct": round(100.0 * len(fam_mems) / max(1, len(hubs)), 1),
                "commute_radius": round(float(h.get("commute_radius", 0.0)), 1),
                "top_z": round(float(h["observer"]["top_z"]), 3),
                "contacts": int(h["observer"]["active_contacts"]),
                "ext_obj_disp": round(float(h["observer"].get("ext_obj_disp", 0.0)), 3),
                "importance": round(float(h.get("importance_score", h.get("hourglass_centrality", 0.0))), 2),
                "thumb_b64": thumbs_b64[rank_i],
                "clip_id": state_clip_map[hid],
                "watch_cmd": f".venv/bin/python watch.py --checkpoint {atlas_dir}/contraction_atlas.pt --concept {rank_i}",
            }
        )

    id_set = set(top_ids)
    edges_ui = []
    for me in hier.get("top_macro_edges", []):
        sa, sb = int(me["src"]), int(me["dst"])
        if sa in id_set and sb in id_set and (me["medoid_reachable"] or me["direct_family_edges"] > 0):
            match_clip = next(
                (c["id"] for c in playable_clips if c["category"] == "transition" and c["src_ball"] == sa and c["dst_ball"] == sb),
                state_clip_map.get(sb, 0),
            )
            edges_ui.append(
                {
                    "src_rank": top_ids.index(sa),
                    "dst_rank": top_ids.index(sb),
                    "src_ball": sa,
                    "dst_ball": sb,
                    "direct_edges": int(me["direct_family_edges"]),
                    "flux": round(float(me["family_flux"]), 2),
                    "reachable": bool(me["medoid_reachable"]),
                    "hops": int(me["n_hops"]),
                    "time_s": round(float(me["time_s"]), 2),
                    "prob_pct": round(100.0 * float(me["cum_prob"]), 0),
                    "path_balls": me.get("path_balls", []),
                    "clip_id": match_clip,
                }
            )

    layers_ui = []
    for ldict in hier["layers"]:
        lvl = int(ldict["level"])
        lnodes = [int(x) for x in ldict["nodes"]]
        mc = ldict.get("member_counts", {})
        ch = ldict.get("children_of", {})
        layers_ui.append(
            {
                "level": lvl,
                "n_nodes": len(lnodes),
                "medoids": [
                    {
                        "ball_id": nid,
                        "members": int(mc.get(nid, 1)),
                        "children_count": len(ch.get(nid, [nid])),
                        "leverage": round(float(hubs[nid]["active_leverage"]), 2),
                        "top_z": round(float(hubs[nid]["observer"]["top_z"]), 2),
                        "reachable": bool(hubs[nid]["reachable_from_origin"]),
                    }
                    for nid in lnodes[:24]
                ],
            }
        )

    ph = ckpt.get("percolation_history", [])
    last_p = ph[-1] if ph else {}
    summary = {
        "robot": robot,
        "atlas_dir": str(atlas_dir),
        "n_balls": len(hubs),
        "n_stationary": sum(1 for h in hubs if not h.get("is_moving", False)),
        "n_moving": sum(1 for h in hubs if h.get("is_moving", False)),
        "n_edges": int(last_p.get("n_unique_edges", len(edges))),
        "wcc_pct": round(100.0 * float(last_p.get("largest_wcc_frac", 0.0)), 1),
        "scc_pct": round(100.0 * float(last_p.get("largest_scc_frac", 0.0)), 1),
        "origin_reach_pct": round(100.0 * float(last_p.get("origin_reach_frac", 0.0)), 1),
        "elapsed_min": round(float(last_p.get("elapsed_s", 0.0)) / 60.0, 1),
        "sim_steps_m": round(float(last_p.get("sim_steps", 0)) / 1e6, 1),
        "hierarchy_counts": [len(l["nodes"]) for l in hier["layers"]],
        "layers": layers_ui,
        "top_nodes": top_nodes_ui,
        "top_edges": edges_ui,
        "clips": playable_clips,
    }
    (atlas_dir / "atlas_summary.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[{robot}] Visualized {len(top_nodes_ui)} Top States, {len(edges_ui)} macro-transitions, "
        f"{len(playable_clips)} playable MP4 clips -> {atlas_dir}",
        flush=True,
    )
    return summary


def build_interactive_html(robot_payloads: list[dict[str, Any]], out_html: Path) -> None:
    """Create a self-contained responsive HTML explorer (`atlas_explorer.html`) with embedded H.264 `<video>` playback."""
    data_json = json.dumps(robot_payloads)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Universal State-Space Capabilities & Recursive Hierarchy Explorer</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-3 sm:p-5 space-y-4">
  <div class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div class="min-w-0">
      <h1 class="text-base sm:text-lg font-semibold tracking-tight">Universal State-Space Capabilities &amp; Recursive Hierarchy Explorer</h1>
      <p class="text-xs text-[var(--muted-foreground)]">Click any Top-10 state node, directed transition arrow, or trajectory card to play its verified noisy MuJoCo simulation.</p>
    </div>
    <div id="robotTabs" class="flex gap-1.5 overflow-x-auto whitespace-nowrap"></div>
  </div>

  <div id="kpiStrip" class="grid grid-cols-2 sm:grid-cols-6 gap-2 text-xs"></div>

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
    <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="text-xs font-semibold">Top-10 Most Important States &amp; Directed Transitions (2D Commute MDS)</span>
        <span class="text-xs text-[var(--muted-foreground)]">Green=Origin &bull; Cyan=Reachable &bull; Amber=Island</span>
      </div>
      <div class="w-full overflow-x-auto">
        <canvas id="graphCanvas" width="680" height="440" class="w-full rounded border border-[var(--card-border)] cursor-pointer"></canvas>
      </div>
      <div class="pt-1 border-t border-[var(--card-border)] space-y-1.5">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold">Learned Recursive Commute k-Medoids Hierarchy</span>
          <div id="layerBtns" class="flex gap-1 overflow-x-auto"></div>
        </div>
        <div id="layerDetail" class="grid grid-cols-2 sm:grid-cols-4 gap-1.5 text-xs"></div>
      </div>
    </div>

    <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-3 min-w-0">
      <div class="flex items-start justify-between gap-2">
        <div class="min-w-0">
          <div id="clipBadge" class="text-xs font-mono uppercase text-[var(--primary)]">TOP STATE</div>
          <h2 id="clipTitle" class="text-sm font-semibold truncate">Select a State or Trajectory</h2>
          <p id="clipSub" class="text-xs text-[var(--muted-foreground)] break-words"></p>
        </div>
      </div>

      <div class="rounded overflow-hidden border border-[var(--card-border)] bg-black/80 flex flex-col items-center">
        <video id="vidPlayer" controls autoplay loop muted playsinline class="w-full max-h-[260px] object-contain"></video>
      </div>

      <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div class="flex items-center gap-1.5">
          <span class="text-[var(--muted-foreground)]">Speed:</span>
          <button onclick="setSpeed(0.35)" class="px-2 py-0.5 rounded border border-[var(--border)] hover:bg-[var(--secondary)]">0.35x</button>
          <button onclick="setSpeed(0.7)" class="px-2 py-0.5 rounded border border-[var(--border)] hover:bg-[var(--secondary)]">0.7x</button>
          <button onclick="setSpeed(1.0)" class="px-2 py-0.5 rounded border border-[var(--border)] hover:bg-[var(--secondary)]">1x</button>
          <button onclick="setSpeed(1.75)" class="px-2 py-0.5 rounded border border-[var(--border)] hover:bg-[var(--secondary)]">1.75x</button>
        </div>
        <span id="telemReadout" class="font-mono text-xs text-[var(--muted-foreground)]"></span>
      </div>

      <div class="p-2 rounded border border-[var(--card-border)] text-xs space-y-1">
        <div class="text-[var(--muted-foreground)]">Interactive 3D MuJoCo Command (poke/push live with Ctrl+Right-drag):</div>
        <code id="watchCmd" class="block font-mono text-xs break-all select-all text-[var(--code-foreground)]"></code>
      </div>

      <div class="space-y-1.5">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold">Playable States, Transitions, Cycles &amp; Tricks</span>
          <select id="catFilter" onchange="renderClipList()" class="bg-[var(--card)] border border-[var(--border)] rounded px-1.5 py-0.5 text-xs">
            <option value="all">All Playable Clips</option>
            <option value="top_state">Top-10 Important States</option>
            <option value="transition">Transitions &amp; Climbs</option>
            <option value="cycle">Natural Periodic Cycles</option>
            <option value="trick">High-Virtuosity Tricks</option>
          </select>
        </div>
        <div id="clipList" class="grid grid-cols-1 gap-1.5 max-h-[230px] overflow-y-auto pr-1"></div>
      </div>
    </div>
  </div>

<script>
const DATA = {data_json};
let curRobotIdx = 0;
let curClipId = 0;
let curLayerIdx = 0;
let selectedNodeRank = 0;
const thumbImgs = {{}};

function preloadThumbs() {{
  DATA.forEach((rob, ri) => {{
    rob.top_nodes.forEach(n => {{
      const im = new Image();
      im.onload = () => {{ if (ri === curRobotIdx) drawGraph(); }};
      im.src = n.thumb_b64;
      thumbImgs[ri + '_' + n.rank] = im;
    }});
  }});
}}

function selectRobot(idx) {{
  curRobotIdx = idx;
  const rob = DATA[idx];
  curLayerIdx = rob.layers.length - 1;
  selectedNodeRank = 0;
  renderTabs();
  renderKPIs();
  renderLayers();
  renderClipList();
  playClip(rob.top_nodes.length > 0 ? rob.top_nodes[0].clip_id : 0);
  drawGraph();
}}

function renderTabs() {{
  const el = document.getElementById('robotTabs');
  el.innerHTML = DATA.map((r, i) => {{
    const active = i === curRobotIdx;
    return `<button onclick="selectRobot(${{i}})" class="px-3 py-1 rounded text-xs font-medium border ${{active ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]' : 'bg-[var(--card)] border-[var(--border)]'}}">${{r.robot.toUpperCase()}} (${{r.n_balls}}b)</button>`;
  }}).join('');
}}

function renderKPIs() {{
  const r = DATA[curRobotIdx];
  const items = [
    ['Error Balls |V|', `${{r.n_balls}} (${{r.n_stationary}}S / ${{r.n_moving}}M)`],
    ['Verified Edges |E|', `${{r.n_edges}}`],
    ['Giant WCC', `${{r.wcc_pct}}%`],
    ['Origin-Reachable', `${{r.origin_reach_pct}}% (SCC ${{r.scc_pct}}%)`],
    ['Recursive Layers', r.hierarchy_counts.join(' → ')],
    ['GPU Budget', `${{r.elapsed_min}} min (${{r.sim_steps_m}}M steps)`],
  ];
  document.getElementById('kpiStrip').innerHTML = items.map(([k, v]) => `
    <div class="bg-[var(--card)] border border-[var(--border)] rounded p-2">
      <div class="text-[var(--muted-foreground)] truncate">${{k}}</div>
      <div class="font-semibold font-mono truncate">${{v}}</div>
    </div>`).join('');
}}

function renderLayers() {{
  const r = DATA[curRobotIdx];
  document.getElementById('layerBtns').innerHTML = r.layers.map((l, idx) => {{
    const act = idx === curLayerIdx;
    return `<button onclick="curLayerIdx=${{idx}};renderLayers()" class="px-2 py-0.5 rounded text-xs border ${{act ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]' : 'border-[var(--border)]'}}">L${{l.level}} (${{l.n_nodes}})</button>`;
  }}).join('');
  const lay = r.layers[curLayerIdx];
  document.getElementById('layerDetail').innerHTML = lay.medoids.slice(0, 12).map(m => `
    <div class="p-1.5 rounded border border-[var(--card-border)] flex flex-col">
      <span class="font-mono font-semibold">#${{m.ball_id}} ${{m.reachable ? '●' : '○'}} (${{m.members}} balls)</span>
      <span class="text-[var(--muted-foreground)]">Lev=${{m.leverage}} &bull; z=${{m.top_z}}m &bull; ch=${{m.children_count}}</span>
    </div>`).join('');
}}

function setSpeed(rate) {{
  const v = document.getElementById('vidPlayer');
  v.playbackRate = rate;
}}

function playClip(cid) {{
  const r = DATA[curRobotIdx];
  const clip = r.clips.find(c => c.id === cid) || r.clips[0];
  if (!clip) return;
  curClipId = clip.id;
  document.getElementById('clipBadge').textContent = clip.category.replace('_', ' ').toUpperCase() + ` (${{clip.duration_s}}s)`;
  document.getElementById('clipTitle').textContent = clip.title;
  document.getElementById('clipSub').textContent = clip.subtitle;
  document.getElementById('watchCmd').textContent = clip.watch_cmd;
  const v = document.getElementById('vidPlayer');
  if (clip.video_b64) {{
    v.src = clip.video_b64;
    v.play().catch(() => {{}});
  }}
  const matchedNode = r.top_nodes.find(n => n.ball_id === clip.dst_ball || n.ball_id === clip.src_ball);
  if (matchedNode) selectedNodeRank = matchedNode.rank;
  renderClipList();
  drawGraph();
}}

function renderClipList() {{
  const r = DATA[curRobotIdx];
  const filt = document.getElementById('catFilter').value;
  const list = r.clips.filter(c => filt === 'all' || c.category === filt);
  document.getElementById('clipList').innerHTML = list.map(c => {{
    const act = c.id === curClipId;
    return `<button onclick="playClip(${{c.id}})" class="text-left p-2 rounded border text-xs transition ${{act ? 'border-[var(--primary)] bg-[var(--secondary)]' : 'border-[var(--card-border)] hover:bg-[var(--secondary)]'}}">
      <div class="flex items-center justify-between gap-2">
        <span class="font-semibold truncate">▶ ${{c.title}}</span>
        <span class="font-mono text-[var(--muted-foreground)]">${{c.duration_s}}s</span>
      </div>
      <div class="text-[var(--muted-foreground)] truncate">${{c.subtitle}}</div>
    </button>`;
  }}).join('');
}}

function toCanvasXY(n, W, H) {{
  const padX = 64, padY = 56;
  const cx = padX + ((n.x + 1.45) / 2.90) * (W - 2 * padX);
  const cy = H - (padY + ((n.y + 1.45) / 2.90) * (H - 2 * padY));
  return [cx, cy];
}}

function drawGraph() {{
  const canvas = document.getElementById('graphCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const isLight = document.documentElement.classList.contains('light');
  ctx.fillStyle = isLight ? '#f8fafc' : '#111622';
  ctx.fillRect(0, 0, W, H);

  const r = DATA[curRobotIdx];
  const nodes = r.top_nodes;
  const pos = nodes.map(n => toCanvasXY(n, W, H));

  // Draw directed macro-transition curves
  r.top_edges.slice(0, 26).forEach(e => {{
    const [x1, y1] = pos[e.src_rank];
    const [x2, y2] = pos[e.dst_rank];
    const dx = x2 - x1, dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len, ny = dx / len;
    const bend = e.src_rank < e.dst_rank ? 26 : -30;
    const mx = 0.5 * (x1 + x2) + bend * nx;
    const my = 0.5 * (y1 + y2) + bend * ny;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.quadraticCurveTo(mx, my, x2, y2);
    ctx.strokeStyle = e.reachable ? (e.direct_edges > 0 ? '#38bdf8' : '#a78bfa') : '#64748b';
    ctx.globalAlpha = e.reachable ? 0.78 : 0.35;
    ctx.lineWidth = Math.min(3.4, 1.1 + 0.35 * e.flux);
    ctx.stroke();

    // Arrowhead near destination border
    const t = 0.80;
    const ax = (1-t)*(1-t)*x1 + 2*(1-t)*t*mx + t*t*x2;
    const ay = (1-t)*(1-t)*y1 + 2*(1-t)*t*my + t*t*y2;
    const tx = 2*(1-t)*(mx - x1) + 2*t*(x2 - mx);
    const ty = 2*(1-t)*(my - y1) + 2*t*(y2 - my);
    const ang = Math.atan2(ty, tx);
    ctx.translate(ax, ay);
    ctx.rotate(ang);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-8, -4.2);
    ctx.lineTo(-8, 4.2);
    ctx.closePath();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fill();
    ctx.restore();
  }});

  // Draw Top-10 state thumbnail nodes
  const bw = 54, bh = 46;
  nodes.forEach((n, idx) => {{
    const [cx, cy] = pos[idx];
    const col = n.ball_id === 0 ? '#22c55e' : (n.reachable ? '#38bdf8' : '#f59e0b');
    const isSel = idx === selectedNodeRank;

    ctx.save();
    if (isSel) {{
      ctx.shadowColor = col;
      ctx.shadowBlur = 14;
    }}
    ctx.fillStyle = isLight ? '#ffffff' : '#1e293b';
    ctx.strokeStyle = col;
    ctx.lineWidth = isSel ? 3.0 : 1.8;
    ctx.beginPath();
    ctx.roundRect(cx - bw/2 - 2, cy - bh/2 - 2, bw + 4, bh + 4, 6);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    const im = thumbImgs[curRobotIdx + '_' + n.rank];
    if (im && im.complete) {{
      ctx.drawImage(im, cx - bw/2, cy - bh/2, bw, bh);
    }}

    ctx.font = 'bold 12px monospace';
    ctx.textAlign = 'center';
    ctx.fillStyle = isLight ? '#0f172a' : '#fef08a';
    ctx.fillText(`${{n.label}}(#${{n.ball_id}})`, cx, cy + bh/2 + 14);
    ctx.font = '12px sans-serif';
    ctx.fillStyle = isLight ? '#334155' : '#cbd5e1';
    ctx.fillText(`L=${{n.leverage}} ${'{'}n.family_pct{'}'}%`, cx, cy + bh/2 + 27);
  }});
}}

document.getElementById('graphCanvas').addEventListener('click', (ev) => {{
  const canvas = ev.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * (canvas.width / rect.width);
  const sy = (ev.clientY - rect.top) * (canvas.height / rect.height);
  const r = DATA[curRobotIdx];
  const pos = r.top_nodes.map(n => toCanvasXY(n, canvas.width, canvas.height));
  let bestIdx = -1, bestD = 42;
  pos.forEach(([cx, cy], idx) => {{
    const d = Math.hypot(sx - cx, sy - cy);
    if (d < bestD) {{ bestD = d; bestIdx = idx; }}
  }});
  if (bestIdx >= 0) {{
    selectedNodeRank = bestIdx;
    playClip(r.top_nodes[bestIdx].clip_id);
  }}
}});

document.getElementById('vidPlayer').addEventListener('timeupdate', (ev) => {{
  const r = DATA[curRobotIdx];
  const clip = r.clips.find(c => c.id === curClipId);
  if (!clip || !clip.telemetry || !clip.telemetry.length) return;
  const v = ev.currentTarget;
  const fi = Math.min(clip.telemetry.length - 1, Math.max(0, Math.floor((v.currentTime / Math.max(v.duration || 1, 0.05)) * clip.telemetry.length)));
  const tm = clip.telemetry[fi];
  document.getElementById('telemReadout').textContent = `t=${{tm.t}}s | z=${{tm.z}}m | xy=(${{tm.x}},${{tm.y}}) | contacts=${{tm.contacts}}`;
}});

window.addEventListener('themechange', drawGraph);
preloadThumbs();
selectRobot(0);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained interactive HTML explorer -> {out_html} ({out_html.stat().st_size / 1024:.0f} KB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build Playable Top-10 State Transition Visuals, MP4s, & Interactive HTML")
    p.add_argument("--atlas-dirs", nargs="+", required=True, help="One or more contraction_atlas directories")
    p.add_argument("--out-html", type=str, default="docs/atlas_explorer.html")
    p.add_argument("--max-videos-per-robot", type=int, default=24)
    args = p.parse_args()

    payloads: list[dict[str, Any]] = []
    for d_str in args.atlas_dirs:
        d_path = Path(d_str)
        if (d_path / "contraction_atlas.pt").exists():
            payloads.append(process_single_robot_atlas(d_path, max_videos=args.max_videos_per_robot))
        else:
            print(f"Skipping {d_path} (no contraction_atlas.pt yet)")

    if payloads:
        build_interactive_html(payloads, Path(args.out_html))


if __name__ == "__main__":
    main()
