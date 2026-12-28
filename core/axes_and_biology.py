"""Dimensionless Unit Scaling, Bolted Principal-Inertia Local Basis & Config-Loaded Biology (`core/axes_and_biology.py`).

Design Invariants (from `AGENTS.md`):
  1. `BoltedLocalInertiaBasis`:
     - Computes whole-body principal moments of inertia `I_1 <= I_2 <= I_3` + 3rd-order mass skewness at relaxed
       neutral joint configuration and bolts the resulting orthonormal triad `(e_1, e_2, e_3)` rigidly to the heaviest
       core link.
     - `(e_1, e_2, e_3)` is strictly an arbitrary, reproducible local coordinate basis for user-facing direction
       indexing — NEVER assumed to align `e_3` with world vertical `+Z` (works identically on a car, snake, or humanoid).
  2. `DimensionlessScales`:
     - Pure change of units: `(L, M, tau_0, v_0, omega_0, F_0)` from Ant (`L = 1 cm`) to Elephant (`L = 4 m`) to `0-g`.
  3. `DimensionlessBiologyEngine`:
     - Loads optional local physical limits from `configs/biology/<robot>_biology.json` (falling back to dimensionless
       `.xml` `forcerange / (r_lever * F_0)` defaults when absent), physically derating per-joint torque authority
       under local fatigue `f_a(t)` and local overload impairment `d_a(t)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from core.blind_env import BlindRobotEnv
from core.universal_gpu_env import UniversalMjWarpEnv


def quat_to_rotmat_gpu(q: torch.Tensor) -> torch.Tensor:
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1),
            torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1),
            torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1),
        ],
        dim=-2,
    )


@dataclass
class BoltedLocalInertiaBasis:
    """Reproducible local coordinate basis `(e_1, e_2, e_3)` bolted to the heaviest core link."""
    bolt_body_id: int
    bolt_body_name: str
    principal_moments: np.ndarray       # (3,) ascending [I_min, I_mid, I_max]
    R_bolt_to_basis: np.ndarray         # (3, 3) columns = [e_1, e_2, e_3] in bolt body's local xmat frame
    total_mass: float
    body_ids: list[int]
    body_masses_norm: np.ndarray        # (B_r,) summing to 1.0

    def body_rot_world_cpu(self, data: mujoco.MjData) -> np.ndarray:
        R_bolt = data.xmat[self.bolt_body_id].reshape(3, 3)
        return (R_bolt @ self.R_bolt_to_basis).astype(np.float64)

    def body_rot_world_gpu(self, gpu_env: UniversalMjWarpEnv, R_b2c_gpu: torch.Tensor) -> torch.Tensor:
        q_bolt = torch.nan_to_num(gpu_env.xquat[:, self.bolt_body_id, :], nan=0.0)
        R_bolt = quat_to_rotmat_gpu(q_bolt)
        return torch.matmul(R_bolt, R_b2c_gpu.unsqueeze(0))


def derive_bolted_local_inertia_basis(
    model: mujoco.MjModel,
    ext_body_ids: list[int] | None = None,
) -> BoltedLocalInertiaBasis:
    """Compute principal-inertia eigenvectors at neutral relaxed configuration and bolt to heaviest core link."""
    ext_set = set(ext_body_ids or [])
    bids = [b for b in range(1, model.nbody) if b not in ext_set and float(model.body_mass[b]) > 1e-8]
    masses = np.array([float(model.body_mass[b]) for b in bids], dtype=np.float64)
    M_tot = float(np.sum(masses))
    masses_norm = masses / max(M_tot, 1e-9)

    bolt_bid = int(bids[int(np.argmax(masses))])
    bolt_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bolt_bid) or f"body_{bolt_bid}"

    d = mujoco.MjData(model)
    q_rel = np.zeros(model.nq, dtype=np.float64)
    for j in range(model.njnt):
        jt = int(model.jnt_type[j])
        qa = int(model.jnt_qposadr[j])
        if jt == int(mujoco.mjtJoint.mjJNT_FREE):
            q_rel[qa : qa + 3] = [0.0, 0.0, 0.0]
            q_rel[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        elif jt == int(mujoco.mjtJoint.mjJNT_BALL):
            q_rel[qa : qa + 4] = [1.0, 0.0, 0.0, 0.0]
        elif bool(model.jnt_limited[j]):
            q_rel[qa] = float(np.clip(0.0, model.jnt_range[j, 0], model.jnt_range[j, 1]))
    d.qpos[:] = q_rel
    mujoco.mj_forward(model, d)

    com = np.sum(d.xipos[bids] * masses[:, None], axis=0) / M_tot
    I_com = np.zeros((3, 3), dtype=np.float64)
    for idx_b, b in enumerate(bids):
        mb = masses[idx_b]
        r = d.xipos[b] - com
        Rb = d.ximat[b].reshape(3, 3)
        Ib = np.diag(model.body_inertia[b])
        I_com += mb * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r)) + Rb @ Ib @ Rb.T

    evals, evecs = np.linalg.eigh(I_com)  # ascending I_1 <= I_2 <= I_3
    rel_pos = d.xipos[bids] - com[None, :]

    e3 = evecs[:, 0].copy()
    mu3_3 = float(np.sum(masses * ((rel_pos @ e3) ** 3)))
    if abs(mu3_3) > 1e-9 and mu3_3 > 0.0:
        e3 = -e3
    elif abs(mu3_3) <= 1e-9 and float(np.dot(d.xipos[bolt_bid] - com, e3)) < 0.0:
        e3 = -e3

    e1 = evecs[:, 2].copy()
    e1 = e1 - float(np.dot(e1, e3)) * e3
    e1 /= max(float(np.linalg.norm(e1)), 1e-9)
    mu3_1 = float(np.sum(masses * ((rel_pos @ e1) ** 3)))
    if abs(mu3_1) > 1e-9 and mu3_1 < 0.0:
        e1 = -e1

    e2 = np.cross(e3, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-9)

    R_world_basis = np.column_stack([e1, e2, e3])
    R_bolt_0 = d.xmat[bolt_bid].reshape(3, 3)
    R_bolt_to_basis = (R_bolt_0.T @ R_world_basis).astype(np.float64)

    return BoltedLocalInertiaBasis(
        bolt_body_id=bolt_bid,
        bolt_body_name=bolt_name,
        principal_moments=evals.astype(np.float64),
        R_bolt_to_basis=R_bolt_to_basis,
        total_mass=M_tot,
        body_ids=bids,
        body_masses_norm=masses_norm,
    )


@dataclass
class DimensionlessScales:
    L: float
    M: float
    g_eff: float
    tau0: float
    v0: float
    omega0: float
    F0: float
    dt: float
    dt_dimless: float


def compute_dimensionless_scales(
    model: mujoco.MjModel,
    basis: BoltedLocalInertiaBasis,
    L_span: float,
    act_ids: list[int],
    dt: float,
) -> DimensionlessScales:
    L = max(float(L_span), 1e-5)
    M = max(float(basis.total_mass), 1e-6)
    g_mag = float(np.linalg.norm(model.opt.gravity))
    sum_tau = sum(max(float(max(abs(model.actuator_forcerange[a, 0]), abs(model.actuator_forcerange[a, 1]))), 1e-5) for a in act_ids)
    if g_mag > 1e-3:
        g_eff = g_mag
        tau0 = math.sqrt(L / g_eff)
        F0 = M * g_eff
    else:
        I_max = max(float(np.max(basis.principal_moments)), M * (0.25 * L) ** 2)
        tau0 = math.sqrt(I_max / max(sum_tau, 1e-5))
        g_eff = L / max(tau0 * tau0, 1e-9)
        F0 = max(sum_tau / L, 1e-4)
    return DimensionlessScales(
        L=L, M=M, g_eff=g_eff, tau0=tau0,
        v0=L / max(tau0, 1e-7), omega0=1.0 / max(tau0, 1e-7),
        F0=F0, dt=float(dt), dt_dimless=float(dt) / max(tau0, 1e-7),
    )


def resolve_biology_config_path(robot: str) -> Path | None:
    p = Path(robot)
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "configs" / "biology" / f"{p.stem}_biology.json",
        repo_root / "configs" / "robots" / f"{p.stem}_biology.json",
        p.with_name(f"{p.stem}_biology.json"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


class DimensionlessBiologyEngine:
    """Scale-invariant local per-joint fatigue & per-part structural pain engine loaded from `configs/biology/`."""

    def __init__(
        self,
        model: mujoco.MjModel,
        act_ids: list[int],
        scales: DimensionlessScales,
        bio_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.act_ids = list(act_ids)
        self.A = len(self.act_ids)
        self.scales = scales
        cfg = bio_cfg or {}

        self.endure_ratio = float(cfg.get("endurance_effort_ratio", 0.30))
        exhaust_tau0 = max(float(cfg.get("fatigue_exhaust_tau0", 8.5)), 1.0)
        recover_tau0 = max(float(cfg.get("fatigue_recover_tau0", 12.0)), 1.0)
        self.alpha_dimless = 1.0 / exhaust_tau0
        self.beta_dimless = 1.0 / recover_tau0
        self.max_fatigue_derate = float(cfg.get("max_fatigue_torque_derate", 0.70))
        self.max_pain_derate = float(cfg.get("max_pain_torque_derate", 0.85))
        self.impair_thresh = float(cfg.get("impairment_pain_threshold", 0.45))
        self.crit_fragile_pain = float(cfg.get("critical_injury_head_pain", 2.20))
        self.crit_tot_pain = float(cfg.get("critical_injury_total_pain", 4.50))

        self.tau_max = np.zeros(self.A, dtype=np.float32)
        self.u_neutral = np.zeros(self.A, dtype=np.float32)
        self.j_qadr = np.zeros(self.A, dtype=np.int32)
        self.j_dadr = np.zeros(self.A, dtype=np.int32)
        self.j_low = np.zeros(self.A, dtype=np.float32)
        self.j_high = np.zeros(self.A, dtype=np.float32)
        self.j_limited = np.zeros(self.A, dtype=np.float32)
        act_jids: list[int] = []
        body_tau: dict[int, float] = {}

        for ia, aid in enumerate(self.act_ids):
            fr = model.actuator_forcerange[aid]
            cr = model.actuator_ctrlrange[aid]
            fr_max = float(max(abs(fr[0]), abs(fr[1])))
            if fr_max <= 1e-5:
                gear0 = abs(float(model.actuator_gear[aid, 0]))
                cr_span = float(max(abs(cr[0]), abs(cr[1]), 1.0))
                fr_max = max(gear0 * cr_span, 0.25 * scales.F0 * scales.L)
            tmax = max(fr_max, 1e-5)
            self.tau_max[ia] = tmax
            cmid = float(np.clip(0.0, cr[0], cr[1]))
            self.u_neutral[ia] = float(2.0 * (cmid - cr[0]) / max(cr[1] - cr[0], 1e-6) - 1.0)

            jid = int(model.actuator_trnid[aid, 0])
            act_jids.append(jid)
            self.j_qadr[ia] = int(model.jnt_qposadr[jid])
            self.j_dadr[ia] = int(model.jnt_dofadr[jid])
            is_lim = bool(model.jnt_limited[jid])
            self.j_limited[ia] = 1.0 if is_lim else 0.0
            self.j_low[ia] = float(model.jnt_range[jid, 0]) if is_lim else -math.pi
            self.j_high[ia] = float(model.jnt_range[jid, 1]) if is_lim else math.pi
            bid = int(model.jnt_bodyid[jid])
            body_tau[bid] = body_tau.get(bid, 0.0) + tmax

        med_tau = float(np.median(self.tau_max)) if self.A > 0 else 1.0
        self.joint_fragility = np.clip(med_tau / np.maximum(self.tau_max, 1e-6), 0.6, 5.5).astype(np.float32)
        j_overrides = cfg.get("joint_fragility_overrides", {})
        for ia, jid in enumerate(act_jids):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if jname in j_overrides:
                self.joint_fragility[ia] = float(j_overrides[jname].get("fragility_mult", self.joint_fragility[ia]))

        self.touch_adrs: list[int] = []
        touch_bids: list[int] = []
        seen_bids: set[int] = set()
        for sid in range(model.nsensor):
            if int(model.sensor_type[sid]) == int(mujoco.mjtSensor.mjSENS_TOUCH):
                site_id = int(model.sensor_objid[sid])
                bs = int(model.site_bodyid[site_id])
                if bs in seen_bids:
                    continue
                seen_bids.add(bs)
                self.touch_adrs.append(int(model.sensor_adr[sid]))
                touch_bids.append(bs)

        S_t = len(self.touch_adrs)
        self.touch_safe_force = np.zeros(S_t, dtype=np.float32)
        self.touch_fragility = np.ones(S_t, dtype=np.float32)
        self.touch_act_mask = np.zeros((S_t, self.A), dtype=np.float32)
        self._gpu_cache: dict[str, dict[str, torch.Tensor]] = {}

        part_cfg = cfg.get("part_contact_limits_bw", {})
        def_cfg = cfg.get("default_part_contact", {})

        for it, bs in enumerate(touch_bids):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bs) or ""
            bpar = int(model.body_parentid[bs])
            if bname in part_cfg:
                sf_bw = float(part_cfg[bname]["safe_force_bw"])
                fm = float(part_cfg[bname].get("fragility_mult", 1.0))
            elif def_cfg:
                sf_bw = float(def_cfg.get("safe_force_bw", 2.4))
                fm = float(def_cfg.get("fragility_mult", 1.0))
            else:
                t_loc = body_tau.get(bs, 0.0)
                t_par = body_tau.get(bpar, 0.0)
                if 0.0 < t_loc < 0.25 * med_tau:
                    t_eff = t_loc
                elif t_loc == 0.0 and 0.0 < t_par < 0.25 * med_tau:
                    t_eff = t_par
                elif t_loc > 0.0:
                    t_eff = t_loc + 0.65 * t_par
                else:
                    t_eff = t_par if t_par > 0.0 else med_tau
                bgids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == bs and (model.geom_contype[g] or model.geom_conaffinity[g])]
                r_lev = max(float(np.mean([model.geom_rbound[g] for g in bgids])) if bgids else 0.07 * scales.L, 0.05 * scales.L)
                sf_bw = float(np.clip(t_eff / max(r_lev * scales.F0, 1e-6), 0.28, 3.80))
                fm = 4.0 if sf_bw < 0.45 else 1.0

            self.touch_safe_force[it] = max(sf_bw * scales.F0, 1e-5)
            self.touch_fragility[it] = fm
            for ia, jid in enumerate(act_jids):
                jb = int(model.jnt_bodyid[jid])
                if jb == bs or jb == bpar:
                    self.touch_act_mask[it, ia] = 1.0

    @classmethod
    def from_robot(
        cls,
        robot: str,
        cpu_env: BlindRobotEnv,
        basis: BoltedLocalInertiaBasis,
        L_span: float,
        dt: float,
    ) -> "DimensionlessBiologyEngine":
        m = cpu_env.model
        act_ids = [int(m.actuator(an).id) for an in cpu_env._act_names]
        scales = compute_dimensionless_scales(m, basis, L_span, act_ids, dt)
        cfg_path = resolve_biology_config_path(robot)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path is not None else None
        return cls(m, act_ids, scales, cfg)

    def get_gpu_tensors(self, dev: torch.device) -> dict[str, torch.Tensor]:
        key = str(dev)
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached
        t_dict = {
            "u_neut": torch.as_tensor(self.u_neutral, dtype=torch.float32, device=dev).unsqueeze(0),
            "dadr": torch.as_tensor(self.j_dadr, dtype=torch.long, device=dev),
            "qadr": torch.as_tensor(self.j_qadr, dtype=torch.long, device=dev),
            "tmax": torch.as_tensor(self.tau_max, dtype=torch.float32, device=dev).unsqueeze(0),
            "jlo": torch.as_tensor(self.j_low, dtype=torch.float32, device=dev).unsqueeze(0),
            "jhi": torch.as_tensor(self.j_high, dtype=torch.float32, device=dev).unsqueeze(0),
            "jspan": torch.clamp(torch.as_tensor(self.j_high - self.j_low, dtype=torch.float32, device=dev).unsqueeze(0), min=1e-4),
            "jlim": torch.as_tensor(self.j_limited, dtype=torch.float32, device=dev).unsqueeze(0),
            "jfrag": torch.as_tensor(self.joint_fragility, dtype=torch.float32, device=dev).unsqueeze(0),
            "jfrag_sqrt": torch.sqrt(torch.as_tensor(self.joint_fragility, dtype=torch.float32, device=dev)).unsqueeze(0),
            "jfrag_mask": (torch.as_tensor(self.joint_fragility, dtype=torch.float32, device=dev).unsqueeze(0) > 2.5).float(),
            "tadrs": torch.tensor(self.touch_adrs, dtype=torch.long, device=dev) if self.touch_adrs else torch.zeros(0, dtype=torch.long, device=dev),
            "fsafe": torch.as_tensor(self.touch_safe_force, dtype=torch.float32, device=dev).unsqueeze(0),
            "tfrag": torch.as_tensor(self.touch_fragility, dtype=torch.float32, device=dev).unsqueeze(0),
            "tfrag_mask": (torch.as_tensor(self.touch_fragility, dtype=torch.float32, device=dev).unsqueeze(0) > 2.0).float(),
            "tmask": torch.as_tensor(self.touch_act_mask, dtype=torch.float32, device=dev),
        }
        self._gpu_cache[key] = t_dict
        return t_dict

    def degrade_action_gpu(self, u_raw: torch.Tensor, fatigue: torch.Tensor, impairment: torch.Tensor) -> torch.Tensor:
        gt = self.get_gpu_tensors(u_raw.device)
        auth = torch.clamp((1.0 - self.max_fatigue_derate * fatigue) * (1.0 - self.max_pain_derate * impairment), 0.12, 1.0)
        return gt["u_neut"] + auth * (torch.clamp(u_raw, -1.0, 1.0) - gt["u_neut"])

    def degrade_action_cpu(self, u_raw: np.ndarray, fatigue: np.ndarray, impairment: np.ndarray) -> np.ndarray:
        auth = np.clip((1.0 - self.max_fatigue_derate * fatigue) * (1.0 - self.max_pain_derate * impairment), 0.12, 1.0)
        return (self.u_neutral + auth * (np.clip(u_raw, -1.0, 1.0) - self.u_neutral)).astype(np.float32)

    def step_biology_gpu(
        self,
        gpu_env: UniversalMjWarpEnv,
        qfrc_act_torch: torch.Tensor,
        fatigue: torch.Tensor,
        impairment: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = fatigue.device
        gt = self.get_gpu_tensors(dev)
        N_b = int(fatigue.shape[0])
        dt_dl = self.scales.dt_dimless
        tau0 = self.scales.tau0

        tau_abs = torch.nan_to_num(qfrc_act_torch[:N_b, gt["dadr"]].abs(), nan=0.0)
        effort = torch.clamp(tau_abs / gt["tmax"], 0.0, 1.5)
        mean_eff_sq = effort.pow(2).mean(dim=-1)

        df = dt_dl * (
            self.alpha_dimless * torch.clamp(effort.pow(2) - (self.endure_ratio ** 2), min=0.0)
            - self.beta_dimless * torch.clamp(1.0 - effort, min=0.0) * fatigue
        )
        new_fatigue = torch.clamp(fatigue + df, 0.0, 1.0)

        jv = torch.nan_to_num(gpu_env.qpos[:N_b, gt["qadr"]], nan=0.0)
        qd_dl = torch.nan_to_num(gpu_env.qvel[:N_b, gt["dadr"]], nan=0.0) * tau0
        margin = 0.04 * gt["jspan"]
        pen_lo = torch.clamp((gt["jlo"] + margin - jv) / margin, 0.0, 1.5) * torch.clamp(-qd_dl - 0.65, min=0.0)
        pen_hi = torch.clamp((jv - (gt["jhi"] - margin)) / margin, 0.0, 1.5) * torch.clamp(qd_dl - 0.65, min=0.0)
        joint_pain = 0.25 * gt["jlim"] * gt["jfrag_sqrt"] * (pen_lo + pen_hi)

        whip_lo = torch.clamp((gt["jlo"] + margin - jv) / margin, 0.0, 1.5) * torch.clamp(-qd_dl - 1.45, min=0.0)
        whip_hi = torch.clamp((jv - (gt["jhi"] - margin)) / margin, 0.0, 1.5) * torch.clamp(qd_dl - 1.45, min=0.0)
        fragile_pain = (0.35 * gt["jlim"] * gt["jfrag"] * (whip_lo + whip_hi) * gt["jfrag_mask"]).sum(dim=-1)

        touch_pain_tot = torch.zeros(N_b, dtype=torch.float32, device=dev)
        touch_per_act = torch.zeros_like(joint_pain)
        if len(gt["tadrs"]) > 0:
            ft = torch.clamp(torch.nan_to_num(gpu_env.sensordata[:N_b, gt["tadrs"]], nan=0.0), min=0.0)
            over = torch.clamp((ft - gt["fsafe"]) / gt["fsafe"], min=0.0)
            tp = gt["tfrag"] * over.pow(1.35)
            touch_pain_tot = tp.sum(dim=-1)
            fragile_pain = fragile_pain + (tp * gt["tfrag_mask"]).sum(dim=-1)
            touch_per_act = torch.matmul(tp, gt["tmask"])

        loc_pain = joint_pain + 0.5 * touch_per_act
        d_imp = dt_dl * (0.50 * torch.clamp(loc_pain - self.impair_thresh, min=0.0) - 0.045 * impairment)
        new_imp = torch.clamp(impairment + d_imp, 0.0, 1.0)
        tot_pain = joint_pain.sum(dim=-1) + touch_pain_tot
        return new_fatigue, new_imp, tot_pain, fragile_pain, mean_eff_sq

    def step_biology_cpu(
        self,
        data: mujoco.MjData,
        fatigue: np.ndarray,
        impairment: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        dt_dl = self.scales.dt_dimless
        tau0 = self.scales.tau0
        tau_abs = np.abs(data.qfrc_actuator[self.j_dadr]).astype(np.float32)
        effort = np.clip(tau_abs / self.tau_max, 0.0, 1.5)
        mean_eff_sq = float(np.mean(effort ** 2))

        df = dt_dl * (
            self.alpha_dimless * np.maximum(effort ** 2 - (self.endure_ratio ** 2), 0.0)
            - self.beta_dimless * np.maximum(1.0 - effort, 0.0) * fatigue
        )
        new_fat = np.clip(fatigue + df, 0.0, 1.0).astype(np.float32)

        jv = data.qpos[self.j_qadr].astype(np.float32)
        qd_dl = data.qvel[self.j_dadr].astype(np.float32) * tau0
        span = np.maximum(self.j_high - self.j_low, 1e-4)
        margin = 0.04 * span
        pen_lo = np.clip((self.j_low + margin - jv) / margin, 0.0, 1.5) * np.maximum(-qd_dl - 0.65, 0.0)
        pen_hi = np.clip((jv - (self.j_high - margin)) / margin, 0.0, 1.5) * np.maximum(qd_dl - 0.65, 0.0)
        joint_pain = 0.25 * self.j_limited * np.sqrt(self.joint_fragility) * (pen_lo + pen_hi)

        whip_lo = np.clip((self.j_low + margin - jv) / margin, 0.0, 1.5) * np.maximum(-qd_dl - 1.45, 0.0)
        whip_hi = np.clip((jv - (self.j_high - margin)) / margin, 0.0, 1.5) * np.maximum(qd_dl - 1.45, 0.0)
        fragile_pain = float(np.sum((0.35 * self.j_limited * self.joint_fragility * (whip_lo + whip_hi))[self.joint_fragility > 2.5]))

        touch_tot = 0.0
        touch_per_act = np.zeros(self.A, dtype=np.float32)
        if self.touch_adrs:
            ft = np.maximum(data.sensordata[self.touch_adrs].astype(np.float32), 0.0)
            over = np.maximum((ft - self.touch_safe_force) / self.touch_safe_force, 0.0)
            tp = self.touch_fragility * (over ** 1.35)
            touch_tot = float(np.sum(tp))
            fragile_pain += float(np.sum(tp[self.touch_fragility > 2.0]))
            touch_per_act = (tp[None, :] @ self.touch_act_mask)[0]

        loc_pain = joint_pain + 0.5 * touch_per_act
        d_imp = dt_dl * (0.50 * np.maximum(loc_pain - self.impair_thresh, 0.0) - 0.045 * impairment)
        new_imp = np.clip(impairment + d_imp, 0.0, 1.0).astype(np.float32)
        tot_pain = float(np.sum(joint_pain) + touch_tot)
        return new_fat, new_imp, tot_pain, fragile_pain, mean_eff_sq
