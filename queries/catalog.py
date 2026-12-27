"""Pluggable Body-Blind Movement Query Catalog (`queries/catalog.py`).

Separates *what moves we ask the general solver to select, isolate, or generate* from the frozen solver in `core/`.
All speeds and tolerances are dimensionless in `(L, tau_0, v_0, omega_0)`:
  - `READY_STANCE`     : Hold a viable equilibrium posture (`v = 0, omega = 0`) across feasible heights/attitudes.
  - `STATE_TRANSITION` : Transition from any state `A` (including `Node 0`) to a target posture `B` (e.g., Ready).
  - `PURE_TRANSLATION` : Translate CoM along unit direction `d_hat` (`v = v_dl * v_0 * d_hat`) with `omega = 0`,
                         preserving the starting viable posture's attitude `R_0` (works for walking, crawling, or wheeled driving).
  - `PURE_ROTATION`    : Rotate around unit axis `a_hat` (`omega = w_dl * omega_0 * a_hat`) with `v_CoM = 0`.
  - `COUPLED_TWIST`    : Simultaneous translation & rotation (`v != 0, omega != 0`, e.g. curved steering or moving spins).
  - `STOP_TO_READY`    : Decelerate from an active twist back into a calm, zero-force Ready posture.
  - `EXTREME_PROBE`    : Single-axis or combined empirical extreme within sustainable local pain/fatigue limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


QueryKind = Literal[
    "READY_STANCE",
    "STATE_TRANSITION",
    "PURE_TRANSLATION",
    "PURE_ROTATION",
    "COUPLED_TWIST",
    "STOP_TO_READY",
    "EXTREME_PROBE",
]


@dataclass(frozen=True)
class MovementQuerySpec:
    name: str
    kind: QueryKind
    lin_dir_body: tuple[float, float, float] = (0.0, 0.0, 0.0)   # Direction in bolted local basis `(e_1, e_2, e_3)`
    ang_axis_body: tuple[float, float, float] = (0.0, 0.0, 0.0)  # Rotation axis in bolted local basis `(e_1, e_2, e_3)`
    target_speed_froude: float = 0.0                             # Dimensionless `v / v_0`
    target_ang_rate_dimless: float = 0.0                         # Dimensionless `omega / omega_0`
    preserve_initial_attitude: bool = True                       # Preserve starting viable stance attitude `R_0`


def build_7x7_fundamental_query_grid(
    speed_froude: float = 0.18,
    ang_rate_dimless: float = 0.38,
) -> list[MovementQuerySpec]:
    """Construct the axis-labeled `7 x 7` (`{0, +-e_1, +-e_2, +-e_3}_lin x {0, +-e_1, +-e_2, +-e_3}_ang`) query grid.

    Note: `(e_1, e_2, e_3)` is simply the body's bolted local inertia basis (`core/axes_and_biology.py`).
    Which subset of the 49 cells is physically sustainable depends solely on the body & world physics
    (e.g. a car only sustains cells aligned with its rolling/steering kinematics; a humanoid sustains
    multi-directional walking, crawling, in-place turning, and combined twists).
    """
    lin_dirs: list[tuple[str, tuple[float, float, float]]] = [
        ("0", (0.0, 0.0, 0.0)),
        ("+e1", (1.0, 0.0, 0.0)),
        ("-e1", (-1.0, 0.0, 0.0)),
        ("+e2", (0.0, 1.0, 0.0)),
        ("-e2", (0.0, -1.0, 0.0)),
        ("+e3", (0.0, 0.0, 1.0)),
        ("-e3", (0.0, 0.0, -1.0)),
    ]
    ang_axes: list[tuple[str, tuple[float, float, float]]] = [
        ("0", (0.0, 0.0, 0.0)),
        ("+w1", (1.0, 0.0, 0.0)),
        ("-w1", (-1.0, 0.0, 0.0)),
        ("+w2", (0.0, 1.0, 0.0)),
        ("-w2", (0.0, -1.0, 0.0)),
        ("+w3", (0.0, 0.0, 1.0)),
        ("-w3", (0.0, 0.0, -1.0)),
    ]

    specs: list[MovementQuerySpec] = []
    for l_tag, l_vec in lin_dirs:
        for a_tag, a_vec in ang_axes:
            has_l = np.linalg.norm(l_vec) > 0.5
            has_a = np.linalg.norm(a_vec) > 0.5
            if not has_l and not has_a:
                specs.append(MovementQuerySpec(name="READY_0_0", kind="READY_STANCE"))
            elif has_l and not has_a:
                specs.append(
                    MovementQuerySpec(
                        name=f"PURE_MOVE_{l_tag}",
                        kind="PURE_TRANSLATION",
                        lin_dir_body=l_vec,
                        target_speed_froude=speed_froude,
                    )
                )
            elif has_a and not has_l:
                specs.append(
                    MovementQuerySpec(
                        name=f"PURE_ROT_{a_tag}",
                        kind="PURE_ROTATION",
                        ang_axis_body=a_vec,
                        target_ang_rate_dimless=ang_rate_dimless,
                    )
                )
            else:
                specs.append(
                    MovementQuerySpec(
                        name=f"TWIST_{l_tag}_{a_tag}",
                        kind="COUPLED_TWIST",
                        lin_dir_body=l_vec,
                        ang_axis_body=a_vec,
                        target_speed_froude=speed_froude,
                        target_ang_rate_dimless=ang_rate_dimless,
                    )
                )
    return specs
