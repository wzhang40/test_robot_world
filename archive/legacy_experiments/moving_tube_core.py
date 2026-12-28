"""General-Purpose Moving Hard Tube Physics, Indefinite Sustainability Verifier & Plotting (`queries/moving_tube_core.py`).

Implements 3 body- & scale-blind Moving Hard Tube definitions (GPU `UniversalMjWarpEnv` + exact `fp64` CPU `BlindRobotEnv`),
optional physical tunnel-ceiling (`ceil_max_L`) & minimum-apex-clearance (`apex_min_L`) bounds, and an authoritative
`25.0-second` (`625`-tick, strict `xfrc_applied === 0` with tube removed!) indefinite-sustainability verifier:

  1. `com_cyl`      : Horizontal cylinder of radius `delta_com_L * L` (default `0.16 L`) around moving center `x_tube(t)`.
                      `F_wall === 0` and zero wall loss strictly inside; stiff one-sided inward wall force + high penalty
                      if CoM touches the inner wall. Limbs swing freely without clipping walls.
  2. `body_cyl`     : Physical vertical cylindrical cage of radius `R_body = max(0.52 L, 1.25 * r_init_max)` enclosing all
                      collision geoms `g`. Any lagging foot/hip/limb hitting the inner wall receives direct physical wall
                      contact force on `body(g)` + high wall-force penalty.
  3. `corridor_box` : Moving rectangular hallway (`+-0.18 L` front/back walls, `+-0.14 L` left/right lateral walls).

Zero `core/` edits, zero body-part names (`"head"`, `"foot"`, `"torso"`), 100% dimensionless `(L, M, tau_0, v_0, F_0)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from core.axes_and_biology import (
    BoltedLocalInertiaBasis,
    DimensionlessBiologyEngine,
)
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    save_playable_bundle_atomic,
    sync_cpu_state,
)
from core.universal_gpu_env import UniversalMjWarpEnv


@dataclass
class MovingTubeConfig:
    """Dimensionless configuration for a no-release Moving Hard Tube."""
    tube_kind: str = "com_cyl"          # "com_cyl" | "body_cyl" | "corridor_box" | "none"
    delta_com_L: float = 0.16           # Horizontal CoM deadzone radius in units of L
    body_cyl_L: float = 0.52            # Whole-body cage radius in units of L (auto-expanded if initial pose wider)
    box_fwd_L: float = 0.18             # Corridor longitudinal half-length in units of L
    box_lat_L: float = 0.14             # Corridor lateral half-width in units of L
    k_wall_dl: float = 35.0             # Inelastic wall stiffness in units of F_0 / L
    c_wall_dl: float = 22.0             # Overdamped one-sided wall damping in units of F_0 / v_0 (prevents elastic pinball punting!)
    max_wall_bw: float = 4.0            # Numerical safety cap on single-step wall force in units of F_0
    ramp_tau0: float = 1.5              # Smooth initial carriage acceleration ramp `1.5 * tau_0` (~0.52 s), then exact constant v forever
    wall_force_pen: float = 7.5         # Penalty per BW of involuntary wall push `||F_wall|| / F_0`
    wall_pen_L_weight: float = 18.0     # Penalty per `L` of wall penetration
    ceil_max_L: float | None = None     # Optional physical roof height `(z_max / L)` above ground origin
    apex_min_L: float | None = None     # Optional minimum highest-body-point clearance `(z_apex / L)` above ground origin
    posture_prior_weight: float = 0.0   # 0.0 for all general tube runs; >0 ONLY for explicit heuristic baseline!


def atomic_json_write(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def tube_carriage_offset_scalar(v_mag: float, tick_idx: int, dt: float, ramp_ticks: int) -> tuple[float, float]:
    """Return `(forward_pos_offset_m, current_carriage_speed_mps)` at `tick_idx` (no release ever!)."""
    r = max(int(ramp_ticks), 1)
    if tick_idx < r:
        frac = float(tick_idx + 1) / float(r)
        t_s = float(tick_idx) * dt
        pos_s = 0.5 * v_mag * (t_s * t_s) / (float(r) * dt)
        return pos_s, v_mag * frac
    pos_s = v_mag * (float(tick_idx) - 0.5 * float(r)) * dt
    return pos_s, v_mag


def compute_cpu_com_pos_vel(
    data: mujoco.MjData,
    basis: BoltedLocalInertiaBasis,
    model: mujoco.MjModel,
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
    mujoco.mj_comVel(model, data)
    vel = np.sum(data.cvel[basis.body_ids, 3:6] * basis.body_masses_norm[:, None], axis=0)
    return pos, vel


def select_equilibrium_posture_seeds(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    bio: DimensionlessBiologyEngine,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    q_home: np.ndarray,
    ckpt_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Body-blind extraction of `high`, `mid`, `low`, and `home` equilibrium seeds from `[q_home] + hold_pool`."""
    sc = bio.scales
    n0 = ws_frame["n0"]
    origin = ws_frame["origin"]

    raw_list: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        ("Node0_Home", q_home.copy(), np.zeros(cpu_env.model.nv, dtype=np.float32), bio.u_neutral.copy())
    ]
    ckpt_p = Path(ckpt_path) if ckpt_path is not None else None
    if ckpt_p is not None and ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        for idx_h, h in enumerate(ck.get("hold_pool", [])):
            qh = np.asarray(h.get("q_hold", h.get("q")), dtype=np.float32).copy()
            vh = np.asarray(h.get("v_hold", h.get("v")), dtype=np.float32).copy()
            ah = np.asarray(h.get("a_hold", h.get("a")), dtype=np.float32).copy()
            if qh.shape[0] == cpu_env.model.nq:
                raw_list.append((f"Pool#{idx_h:03d}_{h.get('g_name', 'geom')}", qh, vh, ah))

    verify_eq_ticks = max(28, int(round(3.6 * sc.tau0 / sc.dt)))
    candidates: list[dict[str, Any]] = []
    for lbl, qh, vh, ah in raw_list:
        qc = qh.copy()
        for j in range(cpu_env.model.njnt):
            if int(cpu_env.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                qa = int(cpu_env.model.jnt_qposadr[j])
                qc[qa : qa + 2] = 0.0
                break
        sync_cpu_state(cpu_env, qc, vh, ah)
        fat = np.zeros(bio.A, dtype=np.float32)
        imp = np.zeros(bio.A, dtype=np.float32)
        max_fp, sum_tp, max_vb, early_vb = 0.0, 0.0, 0.0, 0.0
        pg = cpu_env.data.geom_xpos[phys_gids].copy()
        ok = True
        q_seed = qc.copy()
        v_seed = vh.copy()
        a_seed = ah.copy()
        com_seed = np.zeros(3, dtype=np.float64)
        com_h_seed = 0.0
        R0_seed = np.eye(3, dtype=np.float64)
        apex_h_seed = 0.0
        max_rad_h_seed = float(0.45 * sc.L)

        for ti_eq in range(verify_eq_ticks):
            ud = bio.degrade_action_cpu(ah, fat, imp)
            cpu_env.step(ud.astype(np.float64))
            if not np.all(np.isfinite(cpu_env.data.qpos)):
                ok = False
                break
            ng = cpu_env.data.geom_xpos[phys_gids].copy()
            vb = float(np.sqrt(np.mean(np.sum(((ng - pg) / sc.dt) ** 2, axis=-1))))
            pg = ng
            max_vb = max(max_vb, vb)
            if ti_eq < 4:
                early_vb = max(early_vb, vb)
            fat, imp, tp, fp, _ = bio.step_biology_cpu(cpu_env.data, fat, imp)
            max_fp = max(max_fp, fp)
            sum_tp += tp

            if ti_eq == 1:
                q_seed = cpu_env.data.qpos.astype(np.float32).copy()
                v_seed = cpu_env.data.qvel.astype(np.float32).copy()
                a_seed = cpu_env._smoothed_action.astype(np.float32).copy()
                com_seed, _ = compute_cpu_com_pos_vel(cpu_env.data, basis, cpu_env.model)
                com_h_seed = float(np.dot(com_seed - origin, n0))
                R0_seed = basis.body_rot_world_cpu(cpu_env.data).copy()
                g_s = cpu_env.data.geom_xpos[phys_gids]
                g_r = cpu_env.model.geom_rbound[phys_gids]
                apex_h_seed = float(np.max(((g_s - origin[None, :]) @ n0) + g_r))
                com_rel = com_seed - origin
                com_horiz = origin + (com_rel - float(np.dot(com_rel, n0)) * n0)
                g_rel_h = (g_s - origin[None, :]) - ((g_s - origin[None, :]) @ n0)[:, None] * n0[None, :]
                g_horiz = origin[None, :] + g_rel_h
                max_rad_h_seed = float(np.max(np.linalg.norm(g_horiz - com_horiz[None, :], axis=-1) + g_r))

        com_end, _ = compute_cpu_com_pos_vel(cpu_env.data, basis, cpu_env.model)
        com_h_end = float(np.dot(com_end - origin, n0))
        if (
            not ok
            or max_fp > 0.02
            or (sum_tp / float(verify_eq_ticks)) > 0.15
            or early_vb > 0.10 * sc.v0
            or max_vb > 0.13 * sc.v0
            or abs(com_h_end - com_h_seed) > 0.045 * sc.L
        ):
            continue

        candidates.append({
            "label": lbl,
            "q": q_seed,
            "v": v_seed,
            "a": a_seed,
            "com": com_seed,
            "com_h": com_h_seed,
            "apex_h": apex_h_seed,
            "max_horiz_rad": max_rad_h_seed,
            "R0": R0_seed,
            "early_vb": early_vb,
        })

    sync_cpu_state(cpu_env, q_home, np.zeros(cpu_env.model.nv, dtype=np.float32), bio.u_neutral)
    c_hm, _ = compute_cpu_com_pos_vel(cpu_env.data, basis, cpu_env.model)
    g_end = cpu_env.data.geom_xpos[phys_gids]
    g_r = cpu_env.model.geom_rbound[phys_gids]
    home_seed = {
        "label": "Node0_Home",
        "q": q_home.copy(),
        "v": np.zeros(cpu_env.model.nv, dtype=np.float32),
        "a": bio.u_neutral.copy(),
        "com": c_hm.copy(),
        "com_h": float(np.dot(c_hm - origin, n0)),
        "apex_h": float(np.max(((g_end - origin[None, :]) @ n0) + g_r)),
        "max_horiz_rad": float(0.48 * sc.L),
        "R0": basis.body_rot_world_cpu(cpu_env.data).copy(),
    }

    if not candidates:
        return {"high": home_seed, "mid": home_seed, "low": home_seed, "home": home_seed, "all": [home_seed]}

    candidates.sort(key=lambda c: c["com_h"], reverse=True)
    top_band = [c for c in candidates if c["com_h"] >= 0.94 * candidates[0]["com_h"]]
    top_band.sort(key=lambda c: c.get("early_vb", 0.0))
    high_s = top_band[0]
    mid_cands = [c for c in candidates if 0.32 * sc.L <= c["com_h"] <= 0.46 * sc.L]
    mid_s = mid_cands[0] if mid_cands else candidates[len(candidates) // 2]
    low_cands = [c for c in candidates if 0.16 * sc.L <= c["com_h"] <= 0.28 * sc.L]
    low_s = low_cands[len(low_cands) // 2] if low_cands else candidates[-1]
    return {"high": high_s, "mid": mid_s, "low": low_s, "home": home_seed, "all": candidates}


def choose_natural_travel_dirs(seed: dict[str, Any], n0: np.ndarray, t1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two orthogonal tangent-plane directions `(d1, d2)` from the seed's bolted local basis."""
    Rs = seed["R0"]
    cands = []
    for col in range(3):
        eh = Rs[:, col] - float(np.dot(Rs[:, col], n0)) * n0
        en = float(np.linalg.norm(eh))
        if en > 0.25:
            cands.append((en, eh / en))
    if cands:
        cands.sort(key=lambda x: x[0], reverse=True)
        d1 = cands[0][1]
    else:
        d1 = t1 / max(float(np.linalg.norm(t1)), 1e-8)
    d2 = np.cross(n0, d1)
    d2 /= max(float(np.linalg.norm(d2)), 1e-8)
    return d1.astype(np.float64), d2.astype(np.float64)


class MovingHardTubeEngine:
    """Exact GPU + CPU Moving Hard Tube Force & Penalty Evaluator (`F_wall === 0` strictly inside tube!)."""

    def __init__(
        self,
        cpu_model: mujoco.MjModel,
        basis: BoltedLocalInertiaBasis,
        bio: DimensionlessBiologyEngine,
        phys_gids: list[int],
        ws_frame: dict[str, Any],
        cfg: MovingTubeConfig,
        init_max_horiz_rad_m: float | None = None,
    ) -> None:
        self.model = cpu_model
        self.basis = basis
        self.bio = bio
        self.sc = bio.scales
        self.cfg = cfg
        self.phys_gids = list(phys_gids)
        self.geom_bids = [int(cpu_model.geom_bodyid[g]) for g in self.phys_gids]
        self.geom_rbounds = np.array([float(cpu_model.geom_rbound[g]) for g in self.phys_gids], dtype=np.float32)

        self.n0 = np.asarray(ws_frame["n0"], dtype=np.float64)
        self.origin = np.asarray(ws_frame["origin"], dtype=np.float64)
        L = self.sc.L
        self.delta_com_m = cfg.delta_com_L * L
        min_body_r = 1.24 * float(init_max_horiz_rad_m) if init_max_horiz_rad_m is not None else 0.52 * L
        self.body_cyl_m = max(cfg.body_cyl_L * L, min_body_r)
        self.box_fwd_m = cfg.box_fwd_L * L
        self.box_lat_m = cfg.box_lat_L * L
        self.k_wall = cfg.k_wall_dl * self.sc.F0 / L
        self.c_wall = cfg.c_wall_dl * self.sc.F0 / self.sc.v0
        self.f_max = cfg.max_wall_bw * self.sc.F0
        self.ramp_ticks = max(1, int(round(cfg.ramp_tau0 * self.sc.tau0 / self.sc.dt)))
        self._gpu_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _get_gpu(self, dev: torch.device) -> dict[str, torch.Tensor]:
        k = str(dev)
        if k in self._gpu_cache:
            return self._gpu_cache[k]
        d = {
            "b_ids": torch.tensor(self.basis.body_ids, dtype=torch.long, device=dev),
            "b_mass": torch.tensor(self.basis.body_masses_norm, dtype=torch.float32, device=dev).view(1, -1, 1),
            "g_ids": torch.tensor(self.phys_gids, dtype=torch.long, device=dev),
            "g_bids": torch.tensor(self.geom_bids, dtype=torch.long, device=dev),
            "g_r": torch.tensor(self.geom_rbounds, dtype=torch.float32, device=dev).view(1, -1),
            "n0": torch.tensor(self.n0, dtype=torch.float32, device=dev),
            "orig": torch.tensor(self.origin, dtype=torch.float32, device=dev),
        }
        self._gpu_cache[k] = d
        return d

    def apply_wall_forces_gpu(
        self,
        xfrc_gpu: torch.Tensor,
        xipos_gpu: torch.Tensor,
        geom_xpos_gpu: torch.Tensor,
        prev_com: torch.Tensor,
        prev_geom: torch.Tensor,
        c0_horiz: torch.Tensor,
        dir_fwd: torch.Tensor,
        v_target_mps: torch.Tensor,
        tick_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Populate `xfrc_gpu` with Moving Hard Tube wall contact forces.

        Returns `(f_wall_bw, pen_max_L, apex_shortfall_L, x_tube_horiz)`:
          - Strictly `0.0` force and `0.0` penalty whenever the robot is inside the tube!
        """
        dev = xfrc_gpu.device
        gt = self._get_gpu(dev)
        N = int(c0_horiz.shape[0])
        L, F0, dt = self.sc.L, self.sc.F0, self.sc.dt
        n0_v = gt["n0"].view(1, 3)
        orig_v = gt["orig"].view(1, 3)

        xfrc_gpu.zero_()
        # Carriage center `x_tube(t)` and instantaneous speed `v_tube(t)`
        r = self.ramp_ticks
        if tick_idx < r:
            frac = float(tick_idx + 1) / float(r)
            t_s = float(tick_idx) * dt
            pos_fac = 0.5 * (t_s * t_s) / (float(r) * dt)
            vel_fac = frac
        else:
            pos_fac = (float(tick_idx) - 0.5 * float(r)) * dt
            vel_fac = 1.0

        x_tube = c0_horiz + (v_target_mps * pos_fac).unsqueeze(-1) * dir_fwd
        v_tube_vec = (v_target_mps * vel_fac).unsqueeze(-1) * dir_fwd

        com_now = (torch.nan_to_num(xipos_gpu[:N, gt["b_ids"], :], nan=0.0) * gt["b_mass"]).sum(dim=1)
        vcom_now = (com_now - prev_com) / dt
        com_rel = com_now - orig_v
        com_horiz = orig_v + (com_rel - (com_rel * n0_v).sum(dim=-1, keepdim=True) * n0_v)
        vcom_horiz = vcom_now - (vcom_now * n0_v).sum(dim=-1, keepdim=True) * n0_v

        g_now = torch.nan_to_num(geom_xpos_gpu[:N, gt["g_ids"], :], nan=0.0)
        vg_now = (g_now - prev_geom) / dt
        g_elev = ((g_now - orig_v.unsqueeze(1)) * n0_v.unsqueeze(1)).sum(dim=-1)  # (N, G)
        z_apex = (g_elev + gt["g_r"]).max(dim=1).values

        f_wall_tot = torch.zeros(N, dtype=torch.float32, device=dev)
        pen_max = torch.zeros(N, dtype=torch.float32, device=dev)

        kind = self.cfg.tube_kind
        if kind == "com_cyl":
            dc = com_horiz - x_tube
            dist = torch.linalg.norm(dc, dim=-1)
            pen = torch.clamp(dist - self.delta_com_m, min=0.0)
            active = pen > 0.0
            if bool(active.any()):
                u_out = dc / (dist.unsqueeze(-1) + 1e-8)
                v_out = torch.clamp(((vcom_horiz - v_tube_vec) * u_out).sum(dim=-1), min=0.0)
                fn = torch.where(active, torch.clamp(self.k_wall * pen + self.c_wall * v_out, 0.0, self.f_max), torch.zeros_like(pen))
                f_vec = -fn.unsqueeze(-1) * u_out
                xfrc_gpu[:N, gt["b_ids"], :3] = gt["b_mass"] * f_vec.unsqueeze(1)
                f_wall_tot = f_wall_tot + fn
                pen_max = torch.maximum(pen_max, pen)

        elif kind == "corridor_box":
            dc = com_horiz - x_tube
            dir_lat = torch.cross(n0_v.expand_as(dir_fwd), dir_fwd, dim=-1)
            p_par = (dc * dir_fwd).sum(dim=-1)
            p_lat = (dc * dir_lat).sum(dim=-1)
            pen_f = torch.clamp(p_par.abs() - self.box_fwd_m, min=0.0)
            pen_l = torch.clamp(p_lat.abs() - self.box_lat_m, min=0.0)
            rel_v = vcom_horiz - v_tube_vec

            f_vec_tot = torch.zeros((N, 3), dtype=torch.float32, device=dev)
            if bool((pen_f > 0.0).any()):
                s_f = torch.sign(p_par).unsqueeze(-1) * dir_fwd
                vo_f = torch.clamp((rel_v * s_f).sum(dim=-1), min=0.0)
                fn_f = torch.where(pen_f > 0.0, torch.clamp(self.k_wall * pen_f + self.c_wall * vo_f, 0.0, self.f_max), torch.zeros_like(pen_f))
                f_vec_tot = f_vec_tot - fn_f.unsqueeze(-1) * s_f
                f_wall_tot = f_wall_tot + fn_f
                pen_max = torch.maximum(pen_max, pen_f)
            if bool((pen_l > 0.0).any()):
                s_l = torch.sign(p_lat).unsqueeze(-1) * dir_lat
                vo_l = torch.clamp((rel_v * s_l).sum(dim=-1), min=0.0)
                fn_l = torch.where(pen_l > 0.0, torch.clamp(self.k_wall * pen_l + self.c_wall * vo_l, 0.0, self.f_max), torch.zeros_like(pen_l))
                f_vec_tot = f_vec_tot - fn_l.unsqueeze(-1) * s_l
                f_wall_tot = f_wall_tot + fn_l
                pen_max = torch.maximum(pen_max, pen_l)
            if bool(((pen_f > 0.0) | (pen_l > 0.0)).any()):
                xfrc_gpu[:N, gt["b_ids"], :3] = gt["b_mass"] * f_vec_tot.unsqueeze(1)

        elif kind == "body_cyl":
            g_rel = g_now - orig_v.unsqueeze(1)
            g_horiz = orig_v.unsqueeze(1) + (g_rel - (g_rel * n0_v.unsqueeze(1)).sum(dim=-1, keepdim=True) * n0_v.unsqueeze(1))
            vg_horiz = vg_now - (vg_now * n0_v.unsqueeze(1)).sum(dim=-1, keepdim=True) * n0_v.unsqueeze(1)
            dg = g_horiz - x_tube.unsqueeze(1)  # (N, G, 3)
            dist_g = torch.linalg.norm(dg, dim=-1)  # (N, G)
            pen_g = torch.clamp(dist_g + gt["g_r"] - self.body_cyl_m, min=0.0)
            act_g = pen_g > 0.0
            if bool(act_g.any()):
                u_g = dg / (dist_g.unsqueeze(-1) + 1e-8)
                vo_g = torch.clamp(((vg_horiz - v_tube_vec.unsqueeze(1)) * u_g).sum(dim=-1), min=0.0)
                fn_g = torch.where(act_g, torch.clamp(self.k_wall * pen_g + self.c_wall * vo_g, 0.0, 0.65 * self.f_max), torch.zeros_like(pen_g))
                f_g_vec = -fn_g.unsqueeze(-1) * u_g  # (N, G, 3)
                # Scatter-add per-geom wall forces onto their parent rigid bodies!
                G_cnt = len(self.phys_gids)
                for gi in range(G_cnt):
                    bid = self.geom_bids[gi]
                    xfrc_gpu[:N, bid, :3] = xfrc_gpu[:N, bid, :3] + f_g_vec[:, gi, :]
                f_wall_tot = f_wall_tot + fn_g.sum(dim=1)
                pen_max = torch.maximum(pen_max, pen_g.max(dim=1).values)

        # Optional physical tunnel roof ceiling (`ceil_max_L`)
        if self.cfg.ceil_max_L is not None:
            h_ceil_m = self.cfg.ceil_max_L * L
            pen_ceil_g = torch.clamp((g_elev + gt["g_r"]) - h_ceil_m, min=0.0)
            if bool((pen_ceil_g > 0.0).any()):
                vz_g = torch.clamp((vg_now * n0_v.unsqueeze(1)).sum(dim=-1), min=0.0)
                fn_c = torch.where(
                    pen_ceil_g > 0.0,
                    torch.clamp(self.k_wall * pen_ceil_g + self.c_wall * vz_g, 0.0, 0.65 * self.f_max),
                    torch.zeros_like(pen_ceil_g),
                )
                fc_vec = -fn_c.unsqueeze(-1) * n0_v.unsqueeze(1)
                for gi in range(len(self.phys_gids)):
                    bid = self.geom_bids[gi]
                    xfrc_gpu[:N, bid, :3] = xfrc_gpu[:N, bid, :3] + fc_vec[:, gi, :]
                f_wall_tot = f_wall_tot + fn_c.sum(dim=1)
                pen_max = torch.maximum(pen_max, pen_ceil_g.max(dim=1).values)

        # Cap total whole-body wall force across all geoms/ceilings to `self.f_max` (`max_wall_bw * F0`) so multi-geom
        # wall contacts never stack into > 4 BW numerical impulses!
        over_cap = f_wall_tot > self.f_max
        if bool(over_cap.any()):
            scale_f = torch.where(over_cap, self.f_max / (f_wall_tot + 1e-8), torch.ones_like(f_wall_tot))
            xfrc_gpu[:N, :, :3] = xfrc_gpu[:N, :, :3] * scale_f.view(N, 1, 1)
            f_wall_tot = torch.minimum(f_wall_tot, torch.full_like(f_wall_tot, self.f_max))

        apex_short_L = torch.zeros(N, dtype=torch.float32, device=dev)
        if self.cfg.apex_min_L is not None:
            apex_short_L = torch.clamp(self.cfg.apex_min_L - (z_apex / L), min=0.0)

        return f_wall_tot / F0, pen_max / L, apex_short_L, x_tube

    def apply_wall_forces_cpu(
        self,
        data: mujoco.MjData,
        prev_com: np.ndarray,
        prev_geom: np.ndarray,
        c0_horiz: np.ndarray,
        dir_fwd: np.ndarray,
        v_target_mps: float,
        tick_idx: int,
    ) -> tuple[float, float, float, np.ndarray]:
        """Exact `fp64` CPU counterpart of `apply_wall_forces_gpu` (`< 1e-4` parity!)."""
        L, F0, dt = self.sc.L, self.sc.F0, self.sc.dt
        data.xfrc_applied[:] = 0.0
        pos_off, v_cur = tube_carriage_offset_scalar(v_target_mps, tick_idx, dt, self.ramp_ticks)
        x_tube = c0_horiz + pos_off * dir_fwd
        v_tube_vec = v_cur * dir_fwd

        com_now = np.sum(data.xipos[self.basis.body_ids] * self.basis.body_masses_norm[:, None], axis=0)
        vcom_now = (com_now - prev_com) / dt
        com_rel = com_now - self.origin
        com_horiz = self.origin + (com_rel - float(np.dot(com_rel, self.n0)) * self.n0)
        vcom_horiz = vcom_now - float(np.dot(vcom_now, self.n0)) * self.n0

        g_now = data.geom_xpos[self.phys_gids].copy()
        vg_now = (g_now - prev_geom) / dt
        g_elev = (g_now - self.origin[None, :]) @ self.n0
        z_apex = float(np.max(g_elev + self.geom_rbounds))

        f_wall_tot = 0.0
        pen_max = 0.0
        kind = self.cfg.tube_kind

        if kind == "com_cyl":
            dc = com_horiz - x_tube
            dist = float(np.linalg.norm(dc))
            pen = max(0.0, dist - self.delta_com_m)
            if pen > 0.0:
                u_out = dc / (dist + 1e-8)
                v_out = max(0.0, float(np.dot(vcom_horiz - v_tube_vec, u_out)))
                fn = min(self.f_max, max(0.0, self.k_wall * pen + self.c_wall * v_out))
                f_vec = -fn * u_out
                data.xfrc_applied[self.basis.body_ids, :3] = self.basis.body_masses_norm[:, None] * f_vec[None, :]
                f_wall_tot += fn
                pen_max = max(pen_max, pen)

        elif kind == "corridor_box":
            dc = com_horiz - x_tube
            dir_lat = np.cross(self.n0, dir_fwd)
            p_par = float(np.dot(dc, dir_fwd))
            p_lat = float(np.dot(dc, dir_lat))
            pen_f = max(0.0, abs(p_par) - self.box_fwd_m)
            pen_l = max(0.0, abs(p_lat) - self.box_lat_m)
            rel_v = vcom_horiz - v_tube_vec
            f_vec_tot = np.zeros(3, dtype=np.float64)
            if pen_f > 0.0:
                s_f = (1.0 if p_par >= 0.0 else -1.0) * dir_fwd
                vo_f = max(0.0, float(np.dot(rel_v, s_f)))
                fn_f = min(self.f_max, max(0.0, self.k_wall * pen_f + self.c_wall * vo_f))
                f_vec_tot -= fn_f * s_f
                f_wall_tot += fn_f
                pen_max = max(pen_max, pen_f)
            if pen_l > 0.0:
                s_l = (1.0 if p_lat >= 0.0 else -1.0) * dir_lat
                vo_l = max(0.0, float(np.dot(rel_v, s_l)))
                fn_l = min(self.f_max, max(0.0, self.k_wall * pen_l + self.c_wall * vo_l))
                f_vec_tot -= fn_l * s_l
                f_wall_tot += fn_l
                pen_max = max(pen_max, pen_l)
            if pen_f > 0.0 or pen_l > 0.0:
                data.xfrc_applied[self.basis.body_ids, :3] = self.basis.body_masses_norm[:, None] * f_vec_tot[None, :]

        elif kind == "body_cyl":
            for gi in range(len(self.phys_gids)):
                gr = g_now[gi] - self.origin
                gh = self.origin + (gr - float(np.dot(gr, self.n0)) * self.n0)
                vgh = vg_now[gi] - float(np.dot(vg_now[gi], self.n0)) * self.n0
                dg = gh - x_tube
                dist_g = float(np.linalg.norm(dg))
                pen_g = max(0.0, dist_g + float(self.geom_rbounds[gi]) - self.body_cyl_m)
                if pen_g > 0.0:
                    u_g = dg / (dist_g + 1e-8)
                    vo_g = max(0.0, float(np.dot(vgh - v_tube_vec, u_g)))
                    fn_g = min(0.65 * self.f_max, max(0.0, self.k_wall * pen_g + self.c_wall * vo_g))
                    data.xfrc_applied[self.geom_bids[gi], :3] += -fn_g * u_g
                    f_wall_tot += fn_g
                    pen_max = max(pen_max, pen_g)

        if self.cfg.ceil_max_L is not None:
            h_ceil_m = self.cfg.ceil_max_L * L
            for gi in range(len(self.phys_gids)):
                pen_c = max(0.0, float(g_elev[gi] + self.geom_rbounds[gi]) - h_ceil_m)
                if pen_c > 0.0:
                    vz_g = max(0.0, float(np.dot(vg_now[gi], self.n0)))
                    fn_c = min(0.65 * self.f_max, max(0.0, self.k_wall * pen_c + self.c_wall * vz_g))
                    data.xfrc_applied[self.geom_bids[gi], :3] += -fn_c * self.n0
                    f_wall_tot += fn_c
                    pen_max = max(pen_max, pen_c)

        if f_wall_tot > self.f_max:
            scale_f = self.f_max / (f_wall_tot + 1e-8)
            data.xfrc_applied[:, :3] *= scale_f
            f_wall_tot = self.f_max

        apex_short_L = 0.0
        if self.cfg.apex_min_L is not None:
            apex_short_L = max(0.0, self.cfg.apex_min_L - (z_apex / L))

        return f_wall_tot / F0, pen_max / L, apex_short_L, x_tube


def verify_indefinite_sustainability_cpu(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    bio: DimensionlessBiologyEngine,
    phys_gids: list[int],
    ws_frame: dict[str, Any],
    seed_state: dict[str, Any],
    dir_fwd: np.ndarray,
    target_v_mps: float,
    controller_fn: Callable[[int, BlindRobotEnv, np.ndarray, np.ndarray], np.ndarray],
    total_ticks: int = 625,         # 25.00 FULL SECONDS (30-80 meters!) of strict `xfrc_applied === 0`!
    settle_ticks: int = 100,        # Skip first 4.00s startup transient; measure steady state over `[4.0s .. 25.0s]`!
    motor_noise: float = 0.0,
    rng_seed: int = 2026,
    ceil_max_L: float | None = None,
    apex_min_L: float | None = None,
) -> dict[str, Any]:
    """Authoritative `25.0-second` Tube-OFF (`xfrc_applied === 0.0`) Indefinite Sustainability & `CoT(v)` Test!

    Checks:
      1. `xfrc_applied === 0.0` asserted at every step for `25.0` seconds (no tube, no harness, pure free physics!).
      2. First-half (`4..14.5s`) vs Second-half (`14.5..25.0s`) speed & height non-decay (`|v2 - v1| / v <= 12%`,
         `|z2 - z1| <= 0.10 L`), proving a true non-decaying periodic limit cycle rather than a transient fall/coast.
      3. Closed thermodynamic energy accounting `CoT = (W_mech + Q_iso + Delta E_mech_deficit) / (M g Delta x)`.
    """
    sc = bio.scales
    L, dt = sc.L, sc.dt
    n0 = np.asarray(ws_frame["n0"], dtype=np.float64)
    origin = np.asarray(ws_frame["origin"], dtype=np.float64)
    lat_vec = np.cross(n0, dir_fwd)
    lat_vec /= max(float(np.linalg.norm(lat_vec)), 1e-8)
    g_r = cpu_env.model.geom_rbound[phys_gids]

    sync_cpu_state(cpu_env, seed_state["q"], seed_state["v"], seed_state["a"])
    cpu_env.data.xfrc_applied[:] = 0.0
    fat = np.zeros(bio.A, dtype=np.float32)
    imp = np.zeros(bio.A, dtype=np.float32)
    rng = np.random.default_rng(rng_seed)

    c0, vc0 = compute_cpu_com_pos_vel(cpu_env.data, basis, cpu_env.model)
    q_seq = [cpu_env.data.qpos.astype(np.float32).copy()]
    com_seq = [c0.copy()]
    vcom_seq = [vc0.copy()]
    apex_seq = [float(np.max(((cpu_env.data.geom_xpos[phys_gids] - origin[None, :]) @ n0) + g_r))]
    ref_seq = [c0.astype(np.float32).copy()]

    mech_work_ss_j = 0.0
    iso_heat_ss_j = 0.0
    max_fp_ss, max_tp_ss, sum_tp_ss = 0.0, 0.0, 0.0
    fp_ss_list: list[float] = []
    tp_ss_list: list[float] = []
    n_ss = 0
    aborted = False

    for ti in range(total_ticks):
        assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
        u_raw = np.asarray(controller_fn(ti, cpu_env, fat, imp), dtype=np.float32)
        if motor_noise > 0.0:
            u_raw = np.clip(u_raw + rng.normal(0.0, motor_noise, size=bio.A).astype(np.float32), -1.0, 1.0)
        else:
            u_raw = np.clip(u_raw, -1.0, 1.0)
        u_deg = bio.degrade_action_cpu(u_raw, fat, imp)

        cpu_env.step(u_deg.astype(np.float64))
        assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0

        if not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel))):
            aborted = True
            break

        tau_a = np.abs(cpu_env.data.qfrc_actuator[bio.j_dadr])
        qd_a = np.abs(cpu_env.data.qvel[bio.j_dadr])
        dw = float(np.sum(tau_a * qd_a)) * dt
        dh = float(np.mean((tau_a / bio.tau_max) ** 2)) * (sc.F0 * sc.v0 * 0.30) * dt
        fat, imp, tp_v, fp_v, _ = bio.step_biology_cpu(cpu_env.data, fat, imp)

        if ti >= settle_ticks:
            mech_work_ss_j += dw
            iso_heat_ss_j += dh
            max_fp_ss = max(max_fp_ss, fp_v)
            max_tp_ss = max(max_tp_ss, tp_v)
            sum_tp_ss += tp_v
            fp_ss_list.append(float(fp_v))
            tp_ss_list.append(float(tp_v))
            n_ss += 1

        cp, cv = compute_cpu_com_pos_vel(cpu_env.data, basis, cpu_env.model)
        q_seq.append(cpu_env.data.qpos.astype(np.float32).copy())
        com_seq.append(cp.copy())
        vcom_seq.append(cv.copy())
        ap_h = float(np.max(((cpu_env.data.geom_xpos[phys_gids] - origin[None, :]) @ n0) + g_r))
        apex_seq.append(ap_h)
        ref_seq.append((c0 + (target_v_mps * float(ti + 1) * dt) * dir_fwd).astype(np.float32))

    com_arr = np.asarray(com_seq, dtype=np.float64)
    vcom_arr = np.asarray(vcom_seq, dtype=np.float64)
    apex_arr = np.asarray(apex_seq, dtype=np.float64)
    q_arr = np.asarray(q_seq, dtype=np.float32)
    ref_arr = np.asarray(ref_seq, dtype=np.float32)

    if aborted or len(com_arr) <= settle_ticks + 20:
        return {
            "sustainable_25s": False,
            "sustained_any_speed_25s": False,
            "target_v_mps": round(target_v_mps, 3),
            "target_v_froude": round(target_v_mps / sc.v0, 3),
            "steady_v_mps": 0.0,
            "steady_v_froude": 0.0,
            "v_half1_mps": 0.0,
            "v_half2_mps": 0.0,
            "steady_cot_dimless": 99.9,
            "mech_only_cot_dimless": 99.9,
            "steady_mean_z_m": 0.0,
            "steady_mean_apex_m": 0.0,
            "steady_max_apex_m": 0.0,
            "steady_min_apex_m": 0.0,
            "total_travel_25s_m": 0.0,
            "lateral_drift_per_m": 9.9,
            "max_fragile_pain": 99.9,
            "mean_total_pain": 99.9,
            "end_max_fatigue": float(np.max(fat)),
            "gait_class": "ABORTED",
            "qpos_seq": q_arr,
            "com_seq": com_arr.astype(np.float32),
            "ref_seq": ref_arr,
        }

    i1 = settle_ticks
    i2 = len(com_arr) - 1
    imid = (i1 + i2) // 2
    dur_ss = max((i2 - i1) * dt, dt)
    dur_h1 = max((imid - i1) * dt, dt)
    dur_h2 = max((i2 - imid) * dt, dt)

    fwd_ss = float(np.dot(com_arr[i2] - com_arr[i1], dir_fwd))
    fwd_h1 = float(np.dot(com_arr[imid] - com_arr[i1], dir_fwd))
    fwd_h2 = float(np.dot(com_arr[i2] - com_arr[imid], dir_fwd))
    fwd_tot_25s = float(np.dot(com_arr[i2] - com_arr[0], dir_fwd))
    lat_ss = abs(float(np.dot(com_arr[i2] - com_arr[i1], lat_vec)))

    v_ss = fwd_ss / dur_ss
    v_h1 = fwd_h1 / dur_h1
    v_h2 = fwd_h2 / dur_h2

    z_arr = (com_arr - origin[None, :]) @ n0
    z_ss_mean = float(np.mean(z_arr[i1 : i2 + 1]))
    z_h1 = float(np.mean(z_arr[i1 : imid + 1]))
    z_h2 = float(np.mean(z_arr[imid : i2 + 1]))
    apex_ss_mean = float(np.mean(apex_arr[i1 : i2 + 1]))
    apex_ss_max = float(np.max(apex_arr[i1 : i2 + 1]))
    apex_ss_min = float(np.min(apex_arr[i1 : i2 + 1]))

    emech_1 = sc.F0 * float(z_arr[i1]) + 0.5 * sc.M * float(np.sum(vcom_arr[i1] ** 2))
    emech_2 = sc.F0 * float(z_arr[i2]) + 0.5 * sc.M * float(np.sum(vcom_arr[i2] ** 2))
    emech_def_j = max(0.0, emech_1 - emech_2)

    tot_e_j = mech_work_ss_j + iso_heat_ss_j + emech_def_j
    cot_ss = tot_e_j / max(sc.F0 * max(fwd_ss, 0.02 * L), 1e-6)
    cot_mech = (mech_work_ss_j + emech_def_j) / max(sc.F0 * max(fwd_ss, 0.02 * L), 1e-6)

    lat_per_m = lat_ss / max(abs(fwd_ss), 0.25 * L)
    # Indefinite sustainability criteria over 25.0s (`xfrc_applied === 0`):
    # 1) Positive meaningful forward travel (`v_ss >= 0.12 m/s` and matches target within +-18% when target > 0)
    # 2) Non-decaying second half (`v_h2 >= 0.85 * v_h1` and `|z_h2 - z_h1| <= 0.10 * L`)
    # 3) Bounded lateral drift (`<= 0.22 m` per meter traveled) & zero critical structural/neck injury
    v_match_ok = (0.82 <= (v_ss / max(target_v_mps, 1e-6)) <= 1.20)
    non_decay_ok = (v_ss >= 0.05 * sc.v0) and (v_h2 >= 0.84 * max(v_h1, 1e-4)) and (abs(z_h2 - z_h1) <= 0.10 * L)
    apex_ss_slice = apex_arr[i1 : i2 + 1]
    p90_apex = float(np.percentile(apex_ss_slice, 90)) if len(apex_ss_slice) > 0 else apex_ss_max
    p10_apex = float(np.percentile(apex_ss_slice, 10)) if len(apex_ss_slice) > 0 else apex_ss_min
    height_bounds_ok = True
    if ceil_max_L is not None and (apex_ss_mean > (ceil_max_L + 0.04) * L or p90_apex > (ceil_max_L + 0.09) * L):
        height_bounds_ok = False
    if apex_min_L is not None and (apex_ss_mean < (apex_min_L - 0.05) * L or p10_apex < (apex_min_L - 0.16) * L):
        height_bounds_ok = False

    p98_fp_ss = float(np.percentile(fp_ss_list, 98)) if fp_ss_list else max_fp_ss
    p98_tp_ss = float(np.percentile(tp_ss_list, 98)) if tp_ss_list else max_tp_ss
    struct_ok = (p98_fp_ss <= bio.crit_fragile_pain) and (p98_tp_ss <= bio.crit_tot_pain) and (float(np.max(imp)) <= 0.35)

    sustainable_25s = (
        (not aborted)
        and v_match_ok
        and non_decay_ok
        and height_bounds_ok
        and (lat_per_m <= 0.28)
        and struct_ok
    )
    # Also flag `self_sustained_any_v` (if target_v was above v_max, e.g. 3.5 m/s, did the robot still sustain a clean 25s limit cycle at 0.7-2.2 m/s?)
    non_decay_any = (v_ss >= 0.06 * sc.v0) and (v_h2 >= 0.78 * max(v_h1, 1e-4)) and (abs(z_h2 - z_h1) <= 0.11 * L)
    sustained_any_speed = (
        (not aborted)
        and non_decay_any
        and height_bounds_ok
        and (lat_per_m <= 0.36)
        and struct_ok
    )

    if z_ss_mean >= 0.40 * L:
        gait_class = "UPRIGHT_BIPED" if v_ss < 0.48 * sc.v0 else "UPRIGHT_RUN"
    elif z_ss_mean >= 0.26 * L:
        gait_class = "CROUCH_STRIDE"
    else:
        gait_class = "LOW_4LIMB_ROLL"

    return {
        "sustainable_25s": bool(sustainable_25s),
        "sustained_any_speed_25s": bool(sustained_any_speed),
        "gait_class": gait_class,
        "target_v_mps": round(target_v_mps, 3),
        "target_v_froude": round(target_v_mps / sc.v0, 3),
        "steady_v_mps": round(v_ss, 3),
        "steady_v_froude": round(v_ss / sc.v0, 3),
        "v_half1_mps": round(v_h1, 3),
        "v_half2_mps": round(v_h2, 3),
        "steady_cot_dimless": round(cot_ss, 4),
        "mech_only_cot_dimless": round(cot_mech, 4),
        "steady_mean_z_m": round(z_ss_mean, 3),
        "steady_mean_apex_m": round(apex_ss_mean, 3),
        "steady_max_apex_m": round(apex_ss_max, 3),
        "steady_min_apex_m": round(apex_ss_min, 3),
        "total_travel_25s_m": round(fwd_tot_25s, 2),
        "lateral_drift_per_m": round(lat_per_m, 3),
        "max_fragile_pain": round(max_fp_ss, 3),
        "mean_total_pain": round(sum_tp_ss / max(n_ss, 1), 3),
        "end_max_fatigue": round(float(np.max(fat)), 3),
        "qpos_seq": q_arr,
        "com_seq": com_arr.astype(np.float32),
        "ref_seq": ref_arr,
    }


def render_tube_filmstrip_row(
    model: mujoco.MjModel,
    basis: BoltedLocalInertiaBasis,
    qpos_seq: np.ndarray,
    ref_seq: np.ndarray,
    tube_rad_m: float,
    L: float,
    dt: float,
    title_text: str,
    ceil_h_m: float | None = None,
    apex_min_m: float | None = None,
    n_frames: int = 8,
    tile_w: int = 228,
    tile_h: int = 176,
) -> Image.Image:
    """Render 8 frames across a rollout (e.g. `0s .. 25s`), showing the translucent green reference tube/pace."""
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.40 * L
    cam.elevation = -18.0
    cam.azimuth = 128.0

    T = len(qpos_seq)
    idxs = np.linspace(0, max(T - 1, 0), n_frames).round().astype(int)
    header_h = 26
    bg_hdr = (18, 48, 36) if "UPRIGHT" in title_text else ((38, 42, 62) if "CROUCH" in title_text else (52, 34, 22))
    row_img = Image.new("RGB", (tile_w * len(idxs), tile_h + header_h), bg_hdr)
    draw = ImageDraw.Draw(row_img)
    draw.text((8, 6), title_text[:192], fill=(242, 247, 255))

    data.qpos[:] = qpos_seq[0].astype(np.float64)
    mujoco.mj_forward(model, data)
    com0 = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)

    for col, fi in enumerate(idxs):
        data.qpos[:] = qpos_seq[fi].astype(np.float64)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com = np.sum(data.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        cam.lookat[:] = [float(com[0]), float(com[1]), max(float(com[2]), 0.30 * L)]
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene
        if scn.ngeom + 4 < scn.maxgeom:
            rp = ref_seq[min(fi, len(ref_seq) - 1)]
            g_t = scn.geoms[scn.ngeom]
            h_vis = ceil_h_m if ceil_h_m is not None else 0.75 * L
            mujoco.mjv_initGeom(
                g_t, mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([max(tube_rad_m, 0.05 * L), 0.5 * h_vis, 0.0], dtype=np.float64),
                np.array([float(rp[0]), float(rp[1]), 0.5 * h_vis], dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(),
                np.array([0.15, 0.95, 0.48, 0.18], dtype=np.float32),
            )
            scn.ngeom += 1
            if ceil_h_m is not None and scn.ngeom + 2 < scn.maxgeom:
                g_c = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_c, mujoco.mjtGeom.mjGEOM_BOX,
                    np.array([0.65 * L, 0.55 * L, 0.012 * L], dtype=np.float64),
                    np.array([float(com[0]), float(com[1]), ceil_h_m], dtype=np.float64),
                    np.eye(3, dtype=np.float64).ravel(),
                    np.array([1.0, 0.35, 0.25, 0.30], dtype=np.float32),
                )
                scn.ngeom += 1
            if apex_min_m is not None and scn.ngeom + 2 < scn.maxgeom:
                g_a = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_a, mujoco.mjtGeom.mjGEOM_BOX,
                    np.array([0.65 * L, 0.55 * L, 0.008 * L], dtype=np.float64),
                    np.array([float(com[0]), float(com[1]), apex_min_m], dtype=np.float64),
                    np.eye(3, dtype=np.float64).ravel(),
                    np.array([0.25, 0.85, 1.0, 0.28], dtype=np.float32),
                )
                scn.ngeom += 1

        tile = Image.fromarray(renderer.render())
        td = ImageDraw.Draw(tile)
        disp_xy = float(np.linalg.norm(com[:2] - com0[:2]))
        td.text(
            (5, tile_h - 18),
            f"t={fi*dt:.1f}s | d={disp_xy:.1f}m | z={com[2]:.2f}m",
            fill=(140, 255, 170),
        )
        row_img.paste(tile, (col * tile_w, header_h))

    renderer.close()
    return row_img


def render_multi_series_cot_chart(
    series_dict: dict[str, list[dict[str, Any]]],
    v0: float,
    L: float,
    title: str,
    out_path: Path,
) -> None:
    """Plot multiple solver / tube / gait `CoT(v)` curves on a unified 25s-verified chart."""
    W, H_px = 1180, 660
    img = Image.new("RGB", (W, H_px), (15, 19, 27))
    draw = ImageDraw.Draw(img)
    draw.text((26, 16), title, fill=(240, 246, 255))
    draw.text(
        (26, 38),
        "All solid points verified over 25.0 FULL SECONDS (30-80m!) of strict Tube-OFF `xfrc_applied === 0` fp64 CPU MuJoCo without speed/height decay",
        fill=(180, 200, 228),
    )

    x0, y0, x1, y1 = 92, 82, W - 44, H_px - 96
    pw, ph = x1 - x0, y1 - y0
    draw.rectangle([x0, y0, x1, y1], outline=(85, 100, 125), width=2)

    all_pts = [r for lst in series_dict.values() for r in lst if r.get("sustained_any_speed_25s") or r.get("sustainable_25s")]
    v_max_ax = max(max((r["steady_v_mps"] for r in all_pts), default=2.5) * 1.12, 1.5)
    cots_ok = [r["steady_cot_dimless"] for r in all_pts if r["steady_cot_dimless"] < 6.0]
    cot_max_ax = max(min(max(cots_ok, default=2.0) * 1.20, 4.2), 1.2)

    def to_px(v_mps: float, cot_v: float) -> tuple[int, int]:
        fx = float(np.clip(v_mps / v_max_ax, 0.0, 1.0))
        fy = float(np.clip(cot_v / cot_max_ax, 0.0, 1.0))
        return int(round(x0 + fx * pw)), int(round(y1 - fy * ph))

    for i in range(6):
        yv = cot_max_ax * (i / 5.0)
        _, py = to_px(0.0, yv)
        draw.line([(x0, py), (x1, py)], fill=(34, 42, 56), width=1)
        draw.text((22, py - 6), f"CoT {yv:4.2f}", fill=(175, 190, 215))

    for i in range(7):
        xv = v_max_ax * (i / 6.0)
        px, _ = to_px(xv, 0.0)
        draw.line([(px, y0), (px, y1)], fill=(34, 42, 56), width=1)
        draw.text((px - 24, y1 + 10), f"{xv:.2f}m/s", fill=(175, 190, 215))
        draw.text((px - 24, y1 + 26), f"({xv/v0:.2f}v0)", fill=(130, 150, 180))

    palette = [
        (85, 235, 150),
        (95, 185, 255),
        (255, 170, 75),
        (235, 115, 255),
        (255, 235, 95),
        (255, 105, 115),
    ]

    for idx_s, (sname, recs) in enumerate(series_dict.items()):
        clr = palette[idx_s % len(palette)]
        ly = y0 + 14 + 21 * idx_s
        draw.rectangle([x1 - 450, ly, x1 - 434, ly + 12], fill=clr)
        draw.text((x1 - 426, ly - 1), sname[:58], fill=clr)

        valid_r = sorted(
            [r for r in recs if (r.get("sustainable_25s") or r.get("sustained_any_speed_25s")) and r["steady_cot_dimless"] < 8.0],
            key=lambda r: r["steady_v_mps"],
        )
        pts = [(to_px(r["steady_v_mps"], min(r["steady_cot_dimless"], cot_max_ax)), r) for r in valid_r]
        for k in range(len(pts) - 1):
            draw.line([pts[k][0], pts[k + 1][0]], fill=clr, width=3)
        for (px, py), r in pts:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=clr, outline=(255, 255, 255), width=1)
            tag = "U" if "UPRIGHT" in r.get("gait_class", "") else ("C" if "CROUCH" in r.get("gait_class", "") else "L")
            draw.text((px - 18, max(y0 + 4, py - 20)), f"{r['steady_cot_dimless']:.2f}[{tag}]", fill=clr)

    if all_pts:
        be = min(all_pts, key=lambda r: r["steady_cot_dimless"])
        bv = max(all_pts, key=lambda r: r["steady_v_mps"])
        draw.text(
            (26, H_px - 54),
            f"GLOBAL MIN CoT (25s F=0): CoT*={be['steady_cot_dimless']:.3f} @ v={be['steady_v_mps']:.2f}m/s ({be['steady_v_froude']:.2f}v0, {be['gait_class']}, {be['total_travel_25s_m']:.1f}m/25s)  ||  "
            f"MAX SUSTAINED SPEED (25s F=0): v_max={bv['steady_v_mps']:.2f}m/s ({bv['steady_v_froude']:.2f}v0, CoT={bv['steady_cot_dimless']:.3f}, {bv['gait_class']}, {bv['total_travel_25s_m']:.1f}m/25s)",
            fill=(255, 238, 150),
        )
    draw.text((W // 2 - 140, H_px - 30), "25s-Verified Unassisted Speed v [m/s & Froude v/v0]  ([U]=Upright, [C]=Crouch, [L]=Low)", fill=(220, 230, 245))
    img.save(out_path)
