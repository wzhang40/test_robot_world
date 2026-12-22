"""Autonomous 8-Hour Multi-Robot State-Space Exploration & Playable Hierarchy Campaign Manager.

Manages GPU exploration across all 4 morphologies/worlds (`snake`, `rover`, `humanoid_open`, `humanoid` 4-toy room)
with zero body-specific tuning, periodic atomic checkpoints, adaptive frontier time allocation, and automatic
playable visualization synthesis (`top10_transition_graph.png`, `recursive_hierarchy_tree.png`, `.mp4` videos,
`playable_trajectories.npz`, and `docs/atlas_explorer.html`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROBOT_CONFIGS = [
    {"robot": "snake", "dir": "atlas_8h_snake", "max_balls": 950, "w1_sec": 1800, "w2_sec": 1800},
    {"robot": "rover", "dir": "atlas_8h_rover", "max_balls": 950, "w1_sec": 1800, "w2_sec": 1800},
    {"robot": "humanoid_open", "dir": "atlas_8h_humanoid_open", "max_balls": 1400, "w1_sec": 2700, "w2_sec": 5400},
    {"robot": "humanoid", "dir": "atlas_8h_humanoid_toys", "max_balls": 1250, "w1_sec": 1800, "w2_sec": 3600},
]


def read_live_status(atlas_dir: Path) -> dict[str, Any]:
    p = atlas_dir / "live_status.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def write_campaign_status(status_path: Path, state: dict[str, Any]) -> None:
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)


def run_wave(
    py_bin: str,
    robot: str,
    save_dir: str,
    max_balls: int,
    budget_sec: float,
    max_rounds: int = 999,
    knn_pairs: int = 80,
    seed: int = 42,
) -> int:
    ckpt_file = Path(save_dir) / "contraction_atlas.pt"
    cmd = [
        py_bin,
        "ams_atlas.py",
        "--robot",
        robot,
        "--mode",
        "kinodynamic_prm",
        "--num-envs",
        "1024",
        "--rounds",
        str(max_rounds),
        "--max-balls",
        str(max_balls),
        "--top-k-concepts",
        "10",
        "--knn-pairs",
        str(knn_pairs),
        "--time-budget-sec",
        f"{budget_sec:.1f}",
        "--checkpoint-every",
        "8",
        "--save-dir",
        save_dir,
        "--seed",
        str(seed),
    ]
    if ckpt_file.exists():
        cmd.extend(["--resume", str(ckpt_file)])
    print(f"\n>>> [CAMPAIGN WAVE] Launching {robot} ({budget_sec/60.0:.1f} min budget) -> {save_dir}", flush=True)
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


def refresh_visuals(py_bin: str, dirs: list[str], out_html: str) -> None:
    existing = [d for d in dirs if (Path(d) / "contraction_atlas.pt").exists()]
    if not existing:
        return
    cmd = [
        py_bin,
        "visualize_hierarchy_and_playable.py",
        "--atlas-dirs",
        *existing,
        "--out-html",
        out_html,
    ]
    print(f"\n>>> [VISUALIZER] Refreshing playable videos, Top-10 graphs & HTML for {existing}", flush=True)
    subprocess.run(cmd, check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Manage multi-hour 4-robot state-space exploration campaign")
    ap.add_argument("--total-hours", type=float, default=7.55, help="Total GPU exploration hours before final synthesis")
    ap.add_argument("--scale", type=float, default=1.0, help="Scale factor on wave durations (e.g. 0.01 for smoke test)")
    ap.add_argument("--out-html", type=str, default="docs/atlas_explorer.html")
    ap.add_argument("--status-file", type=str, default="atlas_8h_campaign_status.json")
    args = ap.parse_args()

    py_bin = sys.executable
    t0 = time.perf_counter()
    total_budget_s = args.total_hours * 3600.0 * args.scale
    status_path = Path(args.status_file)
    all_dirs = [c["dir"] for c in ROBOT_CONFIGS]

    campaign_state: dict[str, Any] = {
        "started_unix": time.time(),
        "target_budget_s": total_budget_s,
        "phase": "wave1_foundation",
        "completed_waves": [],
        "robots": {},
    }
    write_campaign_status(status_path, campaign_state)

    # Wave 1: Foundation Atlas across all 4 morphologies/worlds
    for cfg in ROBOT_CONFIGS:
        rem = total_budget_s - (time.perf_counter() - t0)
        if rem <= 15.0:
            break
        dur = min(rem, cfg["w1_sec"] * args.scale)
        rc = run_wave(py_bin, cfg["robot"], cfg["dir"], cfg["max_balls"], dur)
        campaign_state["completed_waves"].append({"wave": 1, "robot": cfg["robot"], "dur_s": round(dur, 1), "rc": rc})
        campaign_state["robots"][cfg["robot"]] = read_live_status(Path(cfg["dir"]))
        campaign_state["elapsed_s"] = round(time.perf_counter() - t0, 1)
        write_campaign_status(status_path, campaign_state)

    # Build V1 playable visuals across all 4 robots right after Wave 1!
    refresh_visuals(py_bin, all_dirs, args.out_html)

    # Wave 2: Deep Multi-Hour Frontier & Narrow-Passage Expansion across all 4 robots
    campaign_state["phase"] = "wave2_deep_expansion"
    write_campaign_status(status_path, campaign_state)
    for cfg in ROBOT_CONFIGS:
        rem = total_budget_s - (time.perf_counter() - t0)
        if rem <= 20.0:
            break
        dur = min(rem, cfg["w2_sec"] * args.scale)
        rc = run_wave(py_bin, cfg["robot"], cfg["dir"], cfg["max_balls"], dur)
        campaign_state["completed_waves"].append({"wave": 2, "robot": cfg["robot"], "dur_s": round(dur, 1), "rc": rc})
        campaign_state["robots"][cfg["robot"]] = read_live_status(Path(cfg["dir"]))
        campaign_state["elapsed_s"] = round(time.perf_counter() - t0, 1)
        write_campaign_status(status_path, campaign_state)

    refresh_visuals(py_bin, all_dirs, args.out_html)

    # Wave 3+: Adaptive Frontier Re-Allocation using remaining time budget!
    campaign_state["phase"] = "wave3_adaptive_frontier_allocation"
    wave_num = 3
    while (total_budget_s - (time.perf_counter() - t0)) > max(45.0, 600.0 * args.scale):
        rem = total_budget_s - (time.perf_counter() - t0)
        # Score each robot by remaining unbridged state-space potential + ball growth headroom (100% morphology-agnostic!)
        weights: list[tuple[float, dict[str, Any]]] = []
        for cfg in ROBOT_CONFIGS:
            st = read_live_status(Path(cfg["dir"]))
            orig_frac = float(st.get("origin_reach_frac", 0.3))
            wcc_frac = float(st.get("largest_wcc_frac", 0.5))
            n_b = int(st.get("n_balls", 100))
            headroom = max(0.15, 1.0 - float(n_b) / float(cfg["max_balls"]))
            unbridged_pot = (1.0 - 0.5 * orig_frac - 0.5 * wcc_frac) + 0.45 * headroom + 0.20
            weights.append((unbridged_pot, cfg))
        tot_w = sum(w for w, _ in weights)
        slice_budget = min(rem, max(60.0, 3600.0 * args.scale))
        for w_val, cfg in sorted(weights, key=lambda x: x[0], reverse=True):
            rem_now = total_budget_s - (time.perf_counter() - t0)
            if rem_now <= 20.0:
                break
            dur = min(rem_now, slice_budget * (w_val / max(tot_w, 1e-6)))
            if dur < 15.0:
                continue
            rc = run_wave(py_bin, cfg["robot"], cfg["dir"], cfg["max_balls"], dur)
            campaign_state["completed_waves"].append(
                {"wave": wave_num, "robot": cfg["robot"], "dur_s": round(dur, 1), "rc": rc}
            )
            campaign_state["robots"][cfg["robot"]] = read_live_status(Path(cfg["dir"]))
            campaign_state["elapsed_s"] = round(time.perf_counter() - t0, 1)
            write_campaign_status(status_path, campaign_state)
        wave_num += 1

    # Final Playable Synthesis across all 4 robots
    campaign_state["phase"] = "final_visualization"
    write_campaign_status(status_path, campaign_state)
    refresh_visuals(py_bin, all_dirs, args.out_html)

    campaign_state["phase"] = "completed"
    campaign_state["elapsed_s"] = round(time.perf_counter() - t0, 1)
    write_campaign_status(status_path, campaign_state)
    print(f"\n=== 8-HOUR MULTI-ROBOT CAMPAIGN COMPLETED IN {(time.perf_counter() - t0)/3600.0:.2f} HOURS ===", flush=True)


if __name__ == "__main__":
    main()
