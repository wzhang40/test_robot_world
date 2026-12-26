"""Plot the 11-Node (1L)^3 Right-Hand Transition Graph with 3D State Thumbnails.

Plots:
  1. `shortest_path_graph_thumbnails.png`:
     - All 11 nodes rendered as 3D MuJoCo state thumbnails (with glowing 3D target sphere on `r_hand`).
     - ONLY directed edges that lie on at least one all-pairs shortest path (`W(u->v) == D(u,v)`).
     - Curved border-to-border arrows routed around intermediate thumbnails, colored by transition time `w(u->v)`
       and weighted by shortest-path usage count, plus node centrality `C(i)` badges.
  2. `matrices_and_centrality.png`:
     - Companion `11 x 11` Direct Time Matrix vs APSP Shortest-Path Matrix + Node Centrality ranking bar chart.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import mujoco
import numpy as np
import torch

from atlas_5k_core import all_geom_centers_world_cpu
from blind_env import BlindRobotEnv
from spatial_keypoint_ppo import _add_3d_target_markers, introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def render_node_thumbnails(
    robot: str,
    node_q: np.ndarray,
    node_xyz: np.ndarray,
    node_solved: np.ndarray,
    rhand_gid_local: int,
    size: int = 300,
) -> list[np.ndarray]:
    """Render 3D RGB thumbnails for each of the 11 nodes with target sphere marker."""
    gpu_tmp = UniversalMjWarpEnv(robot=robot, num_envs=4, frame_skip=10, action_smoothing=0.55)
    morph = introspect_morphology(gpu_tmp)
    r_bids = morph["robot_bids_list"]
    g_lidx = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos = morph["geom_pos"].detach().cpu().numpy()
    del gpu_tmp

    env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=10, action_smoothing=0.55, sensor_noise=0.0, randomize_reset=False)
    env.reset(seed=0)
    renderer = mujoco.Renderer(env.model, height=size, width=size)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)

    thumbs: list[np.ndarray] = []
    for i in range(len(node_q)):
        q = node_q[i] if node_solved[i] else node_q[0]
        env.data.qpos[:] = q.astype(np.float64)
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)

        p_rh = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local]
        root_p = env.data.body(env._root_name).xpos.copy()
        tgt_p = node_xyz[i].astype(np.float64)

        mid = 0.55 * root_p + 0.45 * tgt_p
        cam.lookat[0] = float(mid[0])
        cam.lookat[1] = float(mid[1])
        cam.lookat[2] = float(max(0.24, mid[2]))
        span = float(np.linalg.norm(root_p - tgt_p))
        cam.distance = max(1.65, min(2.35, 1.55 + 0.45 * span))
        cam.elevation = -21.0
        cam.azimuth = 132.0

        renderer.update_scene(env.data, camera=cam)
        rgba = (0.15, 0.95, 0.55, 0.82) if node_solved[i] else (0.95, 0.25, 0.25, 0.85)
        if i == 0:
            rgba = (0.25, 0.80, 1.00, 0.82)
        _add_3d_target_markers(renderer.scene, p_rh, tgt_p, rgba_sphere=rgba, radius=0.055)
        img = renderer.render().copy()
        if not node_solved[i]:
            img = (img.astype(np.float32) * 0.45).astype(np.uint8)
        thumbs.append(img)

    renderer.close()
    env.close()
    return thumbs


def compute_non_overlapping_layout(
    node_xyz: np.ndarray,
    centrality_s: list[float | None],
    hw: float = 0.056,
    hh: float = 0.072,
) -> np.ndarray:
    """Place 11 nodes using horizontal projection (X) and target altitude z (Y), then repel boxes cleanly."""
    n = len(node_xyz)
    # Project horizontal (x, y) along diagonal viewing axis + altitude z on Y
    horiz = 0.78 * node_xyz[:, 0] - 0.62 * node_xyz[:, 1]
    z = node_xyz[:, 2]

    def _norm(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
        amin, amax = float(arr.min()), float(arr.max())
        if amax - amin < 1e-6:
            return np.full_like(arr, 0.5 * (lo + hi))
        return lo + (hi - lo) * (arr - amin) / (amax - amin)

    pos = np.stack([_norm(horiz, 0.14, 0.86), _norm(z, 0.16, 0.86)], axis=-1).astype(np.float64)

    # Deterministic rectangular repulsion with generous padding for labels & bottom caption plates
    req_dx = 2.0 * hw + 0.088
    req_dy = 2.0 * hh + 0.118
    anchor = pos.copy()

    for it in range(450):
        forces = np.zeros_like(pos)
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                # Elliptical normalized distance wrt box dimensions
                nx_d = dx / req_dx
                ny_d = dy / req_dy
                d_norm = math.hypot(nx_d, ny_d)
                if d_norm < 1.08:
                    if d_norm < 1e-5:
                        ang = 0.57 * (i + 1) + 1.13 * j
                        ux, uy = math.cos(ang), math.sin(ang)
                    else:
                        ux, uy = nx_d / d_norm, ny_d / d_norm
                    mag = 0.035 * (1.08 - d_norm)
                    fx = ux * req_dx * mag
                    fy = uy * req_dy * mag
                    forces[i, 0] += fx
                    forces[i, 1] += fy
                    forces[j, 0] -= fx
                    forces[j, 1] -= fy
        # Gentle spring toward initial physical (horiz, z) layout
        forces += 0.015 * (anchor - pos)
        pos += forces
        pos[:, 0] = np.clip(pos[:, 0], hw + 0.040, 1.0 - hw - 0.040)
        pos[:, 1] = np.clip(pos[:, 1], hh + 0.078, 1.0 - hh - 0.042)

    return pos


def clip_ray_to_box(cx: float, cy: float, tx: float, ty: float, hw: float, hh: float, pad: float = 0.004) -> tuple[float, float]:
    """Return intersection point on border of box `[cx - hw - pad, cx + hw + pad] x [cy - hh - pad, cy + hh + pad]` toward `(tx, ty)`."""
    dx = tx - cx
    dy = ty - cy
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return cx, cy
    rx = hw + pad
    ry = hh + pad
    sx = rx / abs(dx) if abs(dx) > 1e-9 else 1e9
    sy = ry / abs(dy) if abs(dy) > 1e-9 else 1e9
    s = min(sx, sy)
    return cx + dx * s, cy + dy * s


def arc_ctrl_and_mid(p0: tuple[float, float], p1: tuple[float, float], rad: float, t: float = 0.52) -> tuple[float, float]:
    """Approximate point at fraction `t` along matplotlib `arc3,rad=...` quadratic Bezier curve."""
    x0, y0 = p0
    x1, y1 = p1
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = x1 - x0, y1 - y0
    # Matplotlib arc3 control point: midpoint + rad * [dy, -dx] (wait: check sign convention!)
    # In matplotlib ConnectionStyle.Arc3: cx = mx + rad * dy, cy = my - rad * dx
    cx = mx + rad * dy
    cy = my - rad * dx
    om = 1.0 - t
    px = om * om * x0 + 2.0 * om * t * cx + t * t * x1
    py = om * om * y0 + 2.0 * om * t * cy + t * t * y1
    return px, py


def choose_best_rad(u: int, v: int, pos: np.ndarray, sp_set: set[tuple[int, int]], hw: float = 0.050, hh: float = 0.065) -> float:
    """Pick arc curvature `rad` that separates bidirectional pairs and routes around third-party node+caption boxes."""
    p0 = (float(pos[u, 0]), float(pos[u, 1]))
    p1 = (float(pos[v, 0]), float(pos[v, 1]))
    is_bidir = (v, u) in sp_set

    if is_bidir:
        cands = [0.16, 0.25, 0.33]
    else:
        cands = [0.09, -0.09, 0.19, -0.19, 0.29, -0.29]

    others = [k for k in range(len(pos)) if k != u and k != v]
    best_r = cands[0]
    best_clear = -1e9
    for r in cands:
        pts_arc = [arc_ctrl_and_mid(p0, p1, r, t) for t in (0.25, 0.40, 0.50, 0.60, 0.75)]
        min_d = 999.0
        for ax_p, ay_p in pts_arc:
            for k in others:
                # Account for bottom caption extending ~0.048 below y0 = pos[k,1] - hh
                cy_box = float(pos[k, 1]) - 0.022
                rx_box = hw + 0.015
                ry_box = hh + 0.036
                dx_b = max(0.0, abs(ax_p - float(pos[k, 0])) - rx_box)
                dy_b = max(0.0, abs(ay_p - cy_box) - ry_box)
                d = math.hypot(dx_b, dy_b)
                if d < min_d:
                    min_d = d
        score = min(min_d, 0.08) - 0.025 * abs(r)
        if score > best_clear:
            best_clear = score
            best_r = r
    return best_r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-dir", type=str, default="test_11node_rhand")
    args = ap.parse_args()

    out_dir = Path(args.save_dir)
    data = torch.load(out_dir / "results_11node.pt", map_location="cpu", weights_only=False)
    summary = data["summary"]
    node_xyz = np.asarray(data["node_xyz"], dtype=np.float32)
    node_q = np.asarray(data["node_q"], dtype=np.float32)
    node_solved = np.asarray(data["node_solved"], dtype=bool)
    W_direct = np.asarray(data["W_direct"], dtype=np.float64)
    D_apsp = np.asarray(data["D_apsp"], dtype=np.float64)
    sp_edges: list[tuple[int, int]] = [tuple(x) for x in data["sp_edges"]]
    pruned_edges: list[tuple[int, int]] = [tuple(x) for x in data["pruned_edges"]]
    edge_sp_cnt: dict[tuple[int, int], int] = {tuple(k): int(v) for k, v in data["edge_sp_pair_count"].items()}
    rhand_gid_local = int(data["rhand_gid_local"])
    cent_rows = summary["centrality_by_node"]
    cent_map = {int(r["node"]): r["centrality_avg_min_time_s"] for r in cent_rows}
    reach_map = {int(r["node"]): int(r["reachable_out_count"]) for r in cent_rows}

    n_nodes = len(node_xyz)
    thumbs = render_node_thumbnails(summary["robot"], node_q, node_xyz, node_solved, rhand_gid_local, size=300)

    # Identify best (minimum average time) centrality node among nodes reaching the maximum number of targets
    valid_c = [(i, cent_map[i], reach_map[i]) for i in range(n_nodes) if cent_map[i] is not None and reach_map[i] > 0]
    max_r = max((r for _, _, r in valid_c), default=0)
    top_candidates = [(i, c) for (i, c, r) in valid_c if r == max_r]
    best_node = min(top_candidates, key=lambda x: x[1])[0] if top_candidates else 0

    hw, hh = 0.052, 0.068
    pos = compute_non_overlapping_layout(node_xyz, [cent_map[i] for i in range(n_nodes)], hw=hw, hh=hh)

    # ==================================================================
    # FIGURE 1: 11-Node Shortest-Path Directed Graph with State Thumbnails
    # ==================================================================
    fig = plt.figure(figsize=(18.5, 13.0), facecolor="#0b101b")
    ax = fig.add_axes([0.02, 0.05, 0.90, 0.87], facecolor="#0b101b")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Subtle altitude guide lines in background
    for frac, lbl in [(0.16, "low z"), (0.51, "mid z"), (0.86, "high z (~1L)")]:
        ax.axhline(frac, color="#1e293b", lw=0.9, ls="--", zorder=1)
        ax.text(0.008, frac + 0.008, lbl, color="#475569", fontsize=8.5, zorder=1)

    sp_set = set(sp_edges)
    sp_times = [float(W_direct[u, v]) for (u, v) in sp_edges]
    tmin = min(sp_times) if sp_times else 0.4
    tmax = max(sp_times) if sp_times else 3.0
    cmap_e = plt.cm.plasma_r
    norm_e = matplotlib.colors.Normalize(vmin=max(0.35, tmin * 0.95), vmax=max(tmin + 0.2, tmax * 1.02))
    max_use = max(edge_sp_cnt.values(), default=1)

    # Draw ONLY shortest-path edges
    label_positions: list[tuple[float, float]] = []
    for (u, v) in sorted(sp_edges, key=lambda uv: W_direct[uv[0], uv[1]], reverse=True):
        w_uv = float(W_direct[u, v])
        use_c = edge_sp_cnt.get((u, v), 1)
        rad = choose_best_rad(u, v, pos, sp_set, hw=hw, hh=hh)

        # Compute tangent direction at endpoints to clip cleanly to thumbnail border boxes
        ctrl_near_u = arc_ctrl_and_mid((pos[u, 0], pos[u, 1]), (pos[v, 0], pos[v, 1]), rad, t=0.18)
        ctrl_near_v = arc_ctrl_and_mid((pos[u, 0], pos[u, 1]), (pos[v, 0], pos[v, 1]), rad, t=0.82)
        sx, sy = clip_ray_to_box(float(pos[u, 0]), float(pos[u, 1]), ctrl_near_u[0], ctrl_near_u[1], hw, hh, pad=0.003)
        ex, ey = clip_ray_to_box(float(pos[v, 0]), float(pos[v, 1]), ctrl_near_v[0], ctrl_near_v[1], hw, hh, pad=0.005)

        col = cmap_e(norm_e(w_uv))
        lw = 1.45 + 2.35 * (use_c / max(max_use, 1))
        arr = FancyArrowPatch(
            (sx, sy),
            (ex, ey),
            connectionstyle=f"arc3,rad={rad:.3f}",
            arrowstyle="-|>,head_length=9.5,head_width=5.8",
            linewidth=lw,
            color=col,
            alpha=0.90,
            zorder=4,
        )
        ax.add_patch(arr)

        # Edge weight label: pick (t, normal_offset) maximizing clearance from all node+caption boxes and prior labels
        best_pos = arc_ctrl_and_mid((sx, sy), (ex, ey), rad, t=0.52)
        best_score = -1e9
        for cand_t in (0.50, 0.42, 0.58, 0.34, 0.66, 0.27, 0.73, 0.21, 0.79):
            bx_t, by_t = arc_ctrl_and_mid((sx, sy), (ex, ey), rad, t=cand_t)
            # Tangent approx for small perpendicular offset options
            bx_dt, by_dt = arc_ctrl_and_mid((sx, sy), (ex, ey), rad, t=min(0.95, cand_t + 0.03))
            tx_d, ty_d = bx_dt - bx_t, by_dt - by_t
            tlen = max(math.hypot(tx_d, ty_d), 1e-6)
            nx_d, ny_d = -ty_d / tlen, tx_d / tlen
            for n_off in (0.0, 0.016, -0.016):
                cx_t = bx_t + n_off * nx_d
                cy_t = by_t + n_off * ny_d
                min_box_cl = 999.0
                for k in range(n_nodes):
                    dx_k = max(0.0, abs(cx_t - float(pos[k, 0])) - (hw + 0.024))
                    # Box spans [pos[k,1] - hh - 0.056, pos[k,1] + hh + 0.016]
                    y_mid_k = float(pos[k, 1]) - 0.020
                    ry_k = hh + 0.038
                    dy_k = max(0.0, abs(cy_t - y_mid_k) - ry_k)
                    if dx_k == 0.0 and dy_k == 0.0:
                        cl_k = -0.10
                    else:
                        cl_k = math.hypot(dx_k, dy_k)
                    if cl_k < min_box_cl:
                        min_box_cl = cl_k
                min_lbl_cl = min((math.hypot(cx_t - px, cy_t - py) for (px, py) in label_positions), default=0.20)
                sc = 2.5 * min(min_box_cl, 0.05) + 1.5 * min(min_lbl_cl, 0.042) - 0.04 * abs(cand_t - 0.50) - 0.2 * abs(n_off)
                if sc > best_score:
                    best_score = sc
                    best_pos = (cx_t, cy_t)
        lx, ly = best_pos
        label_positions.append((lx, ly))
        txt = ax.text(
            lx, ly, f"{w_uv:.2f}s",
            fontsize=7.6, fontweight="bold", color="#f8fafc",
            ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#0f172a", edgecolor=col, lw=0.9, alpha=0.88),
        )
        txt.set_path_effects([pe.withStroke(linewidth=1.2, foreground="#0f172a")])

    # Draw the 11 Node State Thumbnails & Centrality Badges
    c_vals_finite = [c for c in cent_map.values() if c is not None]
    c_min = min(c_vals_finite) if c_vals_finite else 1.0
    c_max = max(c_vals_finite) if c_vals_finite else 3.0

    for i in range(n_nodes):
        cx, cy = float(pos[i, 0]), float(pos[i, 1])
        x0, x1 = cx - hw, cx + hw
        y0, y1 = cy - hh, cy + hh

        ax.imshow(thumbs[i], extent=(x0, x1, y0, y1), aspect="auto", zorder=7)

        if i == best_node:
            b_col, b_lw = "#fbbf24", 3.4
        elif i == 0:
            b_col, b_lw = "#38bdf8", 2.7
        elif not node_solved[i]:
            b_col, b_lw = "#ef4444", 2.4
        else:
            b_col, b_lw = "#34d399", 2.0

        rect = FancyBboxPatch(
            (x0, y0), 2 * hw, 2 * hh,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            linewidth=b_lw, edgecolor=b_col, facecolor="none", zorder=8,
        )
        ax.add_patch(rect)

        # Top corner ID pill
        role_tag = "★ MOST CENTRAL " if i == best_node else ("INIT " if i == 0 else ("UNSOLVED " if not node_solved[i] else ""))
        ax.text(
            x0 + 0.004, y1 - 0.006, f"{role_tag}#{i}",
            fontsize=8.6, fontweight="bold", color="#0b101b" if i == best_node else "#f8fafc",
            ha="left", va="top", zorder=9,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="#fbbf24" if i == best_node else ("#0284c7" if i == 0 else "#1e293b"),
                edgecolor=b_col, lw=1.0, alpha=0.94,
            ),
        )

        # Bottom caption: Centrality C(i) & 3D coordinates
        c_v = cent_map[i]
        r_cnt = reach_map[i]
        c_str = f"C={c_v:.2f}s ({r_cnt}/10)" if c_v is not None else "C=inf (0/10)"
        xyz_str = f"({node_xyz[i,0]:+.2f},{node_xyz[i,1]:+.2f},{node_xyz[i,2]:.2f}m)"
        ax.text(
            cx, y0 - 0.007, f"{c_str}\n{xyz_str}",
            fontsize=7.8, fontweight="bold", color="#e2e8f0",
            ha="center", va="top", zorder=9,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#0f172a", edgecolor=b_col, lw=0.95, alpha=0.93),
        )

    # Colorbar for edge transition time w(u -> v)
    cax = fig.add_axes([0.93, 0.18, 0.016, 0.62])
    sm = plt.cm.ScalarMappable(cmap=cmap_e, norm=norm_e)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Directed Shortest-Path Edge Time w(u → v) [seconds]", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1")

    fig.suptitle(
        f"11-Node (1L)³ Right-Hand Shortest-Path Transition Backbone — {summary['robot']} (L = {summary['L_span_m']:.3f} m)",
        color="#f8fafc", fontsize=15.0, fontweight="bold", y=0.972,
    )
    fig.text(
        0.5, 0.938,
        f"Exhaustive All-Pairs Tested: {summary['n_pairs_tested']} | Solved Direct Edges: {summary['n_direct_edges_solved']} "
        f"→ Plotted Shortest-Path Edges ONLY: {summary['n_shortest_path_edges']} ({summary['n_pruned_direct_edges']} slower direct edges pruned) | "
        f"Centrality C(i) = avg min time to all reachable nodes (★ Best: #{best_node}, C={cent_map[best_node]:.2f}s)",
        color="#94a3b8", fontsize=10.2, ha="center", va="center",
    )

    out_main = out_dir / "shortest_path_graph_thumbnails.png"
    fig.savefig(out_main, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    # ==================================================================
    # FIGURE 2: Companion Direct Time vs APSP Matrix & Centrality Ranking
    # ==================================================================
    fig2, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), facecolor="#0b101b")
    for a in axes:
        a.set_facecolor("#111827")

    # Panel 1: Direct transition times W(i -> j)
    W_plot = np.where(np.isfinite(W_direct), W_direct, np.nan)
    np.fill_diagonal(W_plot, np.nan)
    im0 = axes[0].imshow(W_plot, cmap="plasma_r", vmin=tmin, vmax=max(tmax, tmin + 0.5))
    axes[0].set_title(f"Direct Edge Time W(i→j) [s]\n(Bold box = on SP [{len(sp_edges)}], × = pruned [{len(pruned_edges)}])", color="#f8fafc", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(range(n_nodes))
    axes[0].set_yticks(range(n_nodes))
    axes[0].set_xticklabels([f"#{i}" for i in range(n_nodes)], color="#cbd5e1", fontsize=8.5)
    axes[0].set_yticklabels([f"#{i}" for i in range(n_nodes)], color="#cbd5e1", fontsize=8.5)
    axes[0].set_xlabel("Destination j", color="#94a3b8")
    axes[0].set_ylabel("Source i", color="#94a3b8")
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                axes[0].text(j, i, "—", ha="center", va="center", color="#64748b", fontsize=8)
            elif np.isfinite(W_direct[i, j]):
                on_s = (i, j) in sp_set
                lbl = f"{W_direct[i,j]:.2f}" if on_s else f"×{W_direct[i,j]:.1f}"
                axes[0].text(j, i, lbl, ha="center", va="center", color="#ffffff" if on_s else "#94a3b8", fontsize=7.0, fontweight="bold" if on_s else "normal")

    # Panel 2: APSP D(i, j)
    D_plot = np.where(np.isfinite(D_apsp), D_apsp, np.nan)
    np.fill_diagonal(D_plot, np.nan)
    dmax = float(np.nanmax(D_plot)) if np.any(np.isfinite(D_plot)) else 3.0
    axes[1].imshow(D_plot, cmap="viridis_r", vmin=tmin, vmax=max(dmax, tmin + 0.5))
    axes[1].set_title(f"APSP Minimum Time D(i, j) [s]\n({summary['n_apsp_reachable_pairs']}/{n_nodes*(n_nodes-1)} pairs reachable)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(range(n_nodes))
    axes[1].set_yticks(range(n_nodes))
    axes[1].set_xticklabels([f"#{i}" for i in range(n_nodes)], color="#cbd5e1", fontsize=8.5)
    axes[1].set_yticklabels([f"#{i}" for i in range(n_nodes)], color="#cbd5e1", fontsize=8.5)
    axes[1].set_xlabel("Destination j", color="#94a3b8")
    axes[1].set_ylabel("Source i", color="#94a3b8")
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                axes[1].text(j, i, "0", ha="center", va="center", color="#64748b", fontsize=8)
            elif np.isfinite(D_apsp[i, j]):
                axes[1].text(j, i, f"{D_apsp[i,j]:.2f}", ha="center", va="center", color="#f8fafc", fontsize=7.2, fontweight="bold")

    # Panel 3: Node Centrality Bar Chart (sorted fastest -> slowest)
    ranked = sorted(cent_rows, key=lambda r: (r["centrality_avg_min_time_s"] is None, r["centrality_avg_min_time_s"] or 1e9))
    y_pos = np.arange(len(ranked))
    vals = [r["centrality_avg_min_time_s"] or 0.0 for r in ranked]
    cols = ["#fbbf24" if r["node"] == best_node else ("#38bdf8" if r["node"] == 0 else "#34d399") for r in ranked]
    axes[2].barh(y_pos, vals, color=cols, edgecolor="#0f172a")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([f"#{r['node']} (z={r['xyz'][2]:.2f}m, {r['reachable_out_count']}/10)" for r in ranked], color="#e2e8f0", fontsize=8.8)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Centrality C(i) = Avg Min Time to Reachable Nodes [s] (lower = faster)", color="#cbd5e1", fontsize=9.2)
    axes[2].set_title("Node Centrality Ranking", color="#f8fafc", fontsize=10.5, fontweight="bold")
    axes[2].tick_params(colors="#cbd5e1")
    for yi, r in enumerate(ranked):
        v = r["centrality_avg_min_time_s"]
        txt_v = f" {v:.2f}s" if v is not None else " unsolved (0/10)"
        axes[2].text(v or 0.05, yi, txt_v, va="center", ha="left", color="#f8fafc", fontsize=8.5, fontweight="bold")
    axes[2].set_xlim(0, max(vals + [1.0]) * 1.18)

    fig2.tight_layout()
    out_mat = out_dir / "matrices_and_centrality.png"
    fig2.savefig(out_mat, dpi=150, facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print(f"Saved:\n  {out_main}\n  {out_mat}")


if __name__ == "__main__":
    main()
