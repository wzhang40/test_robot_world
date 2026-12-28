"""Aggregate All `25.0-Second` Verified Moving-Tube Gaits Into One Master Comparison Chart & `60 FPS` Playable Bundle."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from core.general_hang_rl_core import log, save_playable_bundle_atomic
from queries.moving_tube_core import atomic_json_write, render_multi_series_cot_chart


def load_npz_entries(npz_path: Path) -> list[dict[str, Any]]:
    if not npz_path.is_file():
        return []
    b = np.load(npz_path, allow_pickle=True)
    if "metadata_json" in b.files:
        raw_m = b["metadata_json"]
        entries = json.loads(str(raw_m.item() if hasattr(raw_m, "item") else raw_m))
    elif "manifest_json" in b.files:
        raw_m = b["manifest_json"]
        meta = json.loads(str(raw_m.item() if hasattr(raw_m, "item") else raw_m))
        entries = meta.get("entries", [])
    elif "skills_json" in b.files:
        raw_m = b["skills_json"]
        entries = json.loads(str(raw_m.item() if hasattr(raw_m, "item") else raw_m))
    else:
        entries = []
    out = []
    for idx_e, e in enumerate(entries):
        i = int(e.get("id", idx_e))
        qk = f"qpos_{i:03d}" if f"qpos_{i:03d}" in b.files else f"qpos_{i}"
        pk = f"pt_{i:03d}" if f"pt_{i:03d}" in b.files else f"pt_{i}"
        tk = f"tgt_{i:03d}" if f"tgt_{i:03d}" in b.files else f"tgt_{i}"
        if qk not in b.files:
            continue
        q_arr = b[qk]
        p_arr = b[pk] if pk in b.files else np.zeros((len(q_arr), 3), dtype=np.float32)
        t_arr = b[tk] if tk in b.files else p_arr.copy()
        out.append({
            "qpos": q_arr,
            "pt": p_arr,
            "tgt": t_arr,
            "category": e.get("category", "gait"),
            "title": e.get("title", ""),
            "subtitle": e.get("subtitle", ""),
            "steps": int(e.get("steps", len(q_arr))),
        })
    return out


def main() -> None:
    out_dir = Path("runs/humanoid_neck/tube_study")
    L, v0 = 1.197, 3.4268

    master_series: dict[str, list[dict[str, Any]]] = {}

    e1_p = out_dir / "exp1_planner_matrix" / "EXP1_REPORT.json"
    if e1_p.is_file():
        d1 = json.loads(e1_p.read_text(encoding="utf-8"))
        for r in d1.get("results", []):
            master_series.setdefault(f"Exp1_{r['series']}", []).append(r)

    e2_p = out_dir / "exp2_public_periodic" / "EXP2_REPORT.json"
    if e2_p.is_file():
        d2 = json.loads(e2_p.read_text(encoding="utf-8"))
        for sk, lst in d2.get("series", {}).items():
            master_series[f"Exp2_{sk}"] = lst

    for e3_dir in sorted(out_dir.glob("exp3_*")):
        e3_p = e3_dir / "EXP3_REPORT.json"
        if e3_p.is_file():
            d3 = json.loads(e3_p.read_text(encoding="utf-8"))
            for r in d3.get("records", []):
                master_series.setdefault(f"{e3_dir.name}_{r['series']}", []).append(r)

    e4_p = out_dir / "exp4_fine_and_height_tubes" / "EXP4_REPORT.json"
    if e4_p.is_file():
        d4 = json.loads(e4_p.read_text(encoding="utf-8"))
        for r in d4.get("part_a_fine_scan", []) + d4.get("part_b_height_tubes", []):
            master_series.setdefault(f"Exp4_{r['series']}", []).append(r)

    # Filter top clean representative series for master Pareto plot
    key_picks = {}
    for k, lst in master_series.items():
        if any(r.get("sustainable_25s") or r.get("sustained_any_speed_25s") for r in lst):
            key_picks[k] = lst
    if len(key_picks) > 6:
        # Keep top 6 most informative distinct solver/height families
        preferred = [k for k in key_picks if any(tag in k for tag in ("UNCONSTRAINED_FINE", "RL_HIGH", "pycma_posture__HIGH", "pycma_sep__HIGH", "APEX_MIN_0.76L", "CEIL_MAX_0.40L"))]
        if len(preferred) >= 4:
            key_picks = {k: key_picks[k] for k in preferred[:6]}

    if key_picks:
        render_multi_series_cot_chart(
            key_picks, v0, L,
            "Master Multi-Solver Moving Hard Tube Study: Sustainable Constant-Velocity Gaits (25.0s Tube-OFF Verified)",
            out_dir / "visual_master_cot_pareto.png",
        )

    all_entries = []
    sub_npzs = [
        out_dir / "exp4_fine_and_height_tubes" / "exp4_height_and_fine_playable.npz",
        *[d / "exp3_tube_rl_playable.npz" for d in sorted(out_dir.glob("exp3_*"))],
        out_dir / "exp2_public_periodic" / "exp2_public_solvers_playable.npz",
        out_dir / "exp1_planner_matrix" / "exp1_matrix_playable.npz",
    ]
    for sub in sub_npzs:
        all_entries.extend(load_npz_entries(sub))

    # Prioritize longest-distance & highest-speed 25s-verified sustainable gaits at the top of the playable playlist!
    def _entry_rank(e: dict[str, Any]) -> tuple[int, float]:
        pt_a = np.asarray(e.get("pt", np.zeros((2, 3))), dtype=np.float64)
        dist_xy = float(np.linalg.norm(pt_a[-1, :2] - pt_a[0, :2])) if len(pt_a) >= 2 else 0.0
        t_str = e.get("title", "")
        is_top = 0 if (dist_xy >= 8.0 or "25s_OK" in t_str or "SUSTAINED" in t_str or "UPRIGHT" in t_str) else 1
        return (is_top, -dist_xy)

    all_entries.sort(key=_entry_rank)

    if all_entries:
        save_playable_bundle_atomic(out_dir / "master_all_sustainable_gaits_playable.npz", "humanoid_neck", all_entries[:64])
        save_playable_bundle_atomic(out_dir / "live_sustainable_gaits_playable.npz", "humanoid_neck", all_entries[:64])

    # Compute summary leaderboard across all 25s-verified sustainable gaits
    all_sust = [
        {**r, "family": fam}
        for fam, lst in master_series.items()
        for r in lst
        if r.get("sustainable_25s") or r.get("sustained_any_speed_25s")
    ]
    upright_sust = [r for r in all_sust if "UPRIGHT" in r.get("gait_class", "")]
    low_sust = [r for r in all_sust if "LOW" in r.get("gait_class", "") or "CROUCH" in r.get("gait_class", "")]

    summary = {
        "total_series_evaluated": len(master_series),
        "total_25s_sustained_gaits": len(all_sust),
        "upright_25s_sustained_count": len(upright_sust),
        "low_or_crouch_25s_sustained_count": len(low_sust),
        "global_most_efficient": min(all_sust, key=lambda r: r["steady_cot_dimless"]) if all_sust else None,
        "global_fastest_sustained": max(all_sust, key=lambda r: r["steady_v_mps"]) if all_sust else None,
        "upright_most_efficient": min(upright_sust, key=lambda r: r["steady_cot_dimless"]) if upright_sust else None,
        "upright_fastest_sustained": max(upright_sust, key=lambda r: r["steady_v_mps"]) if upright_sust else None,
        "low_most_efficient": min(low_sust, key=lambda r: r["steady_cot_dimless"]) if low_sust else None,
        "low_fastest_sustained": max(low_sust, key=lambda r: r["steady_v_mps"]) if low_sust else None,
    }
    atomic_json_write(summary, out_dir / "MASTER_STUDY_SUMMARY.json")
    log(f"[MASTER COMPILED] {len(all_sust)} sustainable 25s gaits -> {out_dir / 'MASTER_STUDY_SUMMARY.json'}")


if __name__ == "__main__":
    main()
