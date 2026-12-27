"""General Body- & World-Agnostic Multi-Geom Static-Hang + Two-Stage SE(3) RL Core (`general_hang_rl_core.py`).

Design Principles (Zero Special Body Parts, Zero Coordinate-Axis Priors, Strictly Reliable Holds):
  1. Treats ALL `G` physical body geoms (`0 .. G-1`) identically — `r_hand` is never privileged.
  2. Uses ONLY dense static `Hang -> F_ext === 0` (zero moving targets, zero moving hang, zero Drop/Throw/Drag/k-NN).
  3. Strict `fp64` CPU Hold Verification (`xfrc_applied === 0` on 100% of saved frames):
     - Active closed-loop zero-force hold for `>= 50` consecutive ticks (`2.00 s` at `dt = 0.04 s`).
     - Tracked geom error `<= pos_tol` on every tick AND tail mean error `<= 0.80 * pos_tol`.
     - Tracked geom speed `<= v_calm_strict` (`0.20 m/s`) AND whole-body `||qvel|| / sqrt(nv) <= qvel_calm_strict` (`0.42 rad/s`).
     - Non-drifting check: `mean_err(last 20 ticks) <= mean_err(prev 20 ticks) + 0.004 m` (eliminates slow tipping!).
     - Zero open-loop constant-action (`a_end`) padding.
  4. 100% Coordinate-Axis-Free Workspace & SE(3) Bolted-Root-Frame Observation:
     - Workspace `(s * L)^3` oriented purely by `Node 0` 3D world contact normals `n_0` + world-geom non-penetration.
     - Policy observes bolted-root `SE(3)` kinematics + `one_hot(g_local, G)` + active geom bolted-frame 3D position,
       velocity, and multi-scale target error.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from atlas_5k_core import make_spline_basis, measure_body_scale
from blind_env import BlindRobotEnv
from non_ml_atlas_core import shift_spline_knots_batch
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ======================================================================
# 1. Per-World Multi-Geom CUDA-Graph Virtual Hanger (250 Hz Substeps)
# ======================================================================

@wp.kernel
def _multi_geom_hanger_substep_kernel(
    geom_xpos: wp.array2d(dtype=wp.vec3f),
    xipos: wp.array2d(dtype=wp.vec3f),
    prev_pt: wp.array(dtype=wp.vec3f),
    has_prev: wp.array(dtype=wp.int32),
    target_xyz: wp.array(dtype=wp.vec3f),
    f_cap: wp.array(dtype=wp.float32),
    f_des_norm_acc: wp.array(dtype=wp.float32),
    hang_gids: wp.array(dtype=wp.int32),
    hang_bids: wp.array(dtype=wp.int32),
    kp: float,
    kd: float,
    inv_dt_sub: float,
    xfrc_applied: wp.array2d(dtype=wp.spatial_vectorf),
):
    tid = wp.tid()
    gid = hang_gids[tid]
    bid = hang_bids[tid]
    p = geom_xpos[tid, gid]
    v = wp.vec3f(0.0, 0.0, 0.0)
    if has_prev[tid] != 0:
        v = (p - prev_pt[tid]) * inv_dt_sub
    prev_pt[tid] = p
    has_prev[tid] = 1

    f_des = (target_xyz[tid] - p) * kp - v * kd
    fn = wp.length(f_des)
    f_des_norm_acc[tid] = f_des_norm_acc[tid] + fn

    cap = f_cap[tid]
    if cap <= 0.0:
        xfrc_applied[tid, bid] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        f_ext = f_des
        if fn > cap and fn > 1e-8:
            f_ext = f_des * (cap / fn)
        r = p - xipos[tid, bid]
        tau = wp.cross(r, f_ext)
        xfrc_applied[tid, bid] = wp.spatial_vectorf(
            f_ext[0], f_ext[1], f_ext[2], tau[0], tau[1], tau[2]
        )


class MultiGeomVirtualHangerGpuStepper:
    """CUDA-Graph substep virtual hanger supporting per-world `(hang_mj_gid, hang_mj_bid, target_xyz)`."""

    def __init__(
        self,
        gpu_env: UniversalMjWarpEnv,
        default_mj_gid: int,
        default_mj_bid: int,
        kp: float,
        kd: float,
    ) -> None:
        self.gpu_env = gpu_env
        self.N = gpu_env.num_envs
        self.device = gpu_env.device
        self.wp_device = str(self.device)
        self.kp = float(kp)
        self.kd = float(kd)
        self.dt_sub = float(gpu_env.model.opt.timestep)
        self.inv_dt_sub = float(1.0 / self.dt_sub)

        self.prev_pt_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.has_prev_torch = torch.zeros((self.N,), dtype=torch.int32, device=self.device)
        self.target_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.f_cap_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.f_des_acc_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.hang_gids_torch = torch.full((self.N,), int(default_mj_gid), dtype=torch.int32, device=self.device)
        self.hang_bids_torch = torch.full((self.N,), int(default_mj_bid), dtype=torch.int32, device=self.device)
        self.xfrc_torch = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        self.geom_xpos_torch = wp.to_torch(gpu_env.mjw_data.geom_xpos)

        self._prev_pt_wp = wp.from_torch(self.prev_pt_torch, dtype=wp.vec3f)
        self._has_prev_wp = wp.from_torch(self.has_prev_torch, dtype=wp.int32)
        self._target_wp = wp.from_torch(self.target_torch, dtype=wp.vec3f)
        self._f_cap_wp = wp.from_torch(self.f_cap_torch, dtype=wp.float32)
        self._f_des_acc_wp = wp.from_torch(self.f_des_acc_torch, dtype=wp.float32)
        self._hang_gids_wp = wp.from_torch(self.hang_gids_torch, dtype=wp.int32)
        self._hang_bids_wp = wp.from_torch(self.hang_bids_torch, dtype=wp.int32)

        self.xfrc_torch.zero_()
        self._run_substeps_eager()
        with wp.ScopedCapture(device=self.wp_device) as cap:
            self._run_substeps_eager()
        self._hang_graph = cap.graph
        self.clear_all_forces()
        self.gpu_env.reset_all()

    def _run_substeps_eager(self) -> None:
        for _ in range(self.gpu_env.frame_skip):
            wp.launch(
                kernel=_multi_geom_hanger_substep_kernel,
                dim=self.N,
                inputs=[
                    self.gpu_env.mjw_data.geom_xpos,
                    self.gpu_env.mjw_data.xipos,
                    self._prev_pt_wp,
                    self._has_prev_wp,
                    self._target_wp,
                    self._f_cap_wp,
                    self._f_des_acc_wp,
                    self._hang_gids_wp,
                    self._hang_bids_wp,
                    self.kp,
                    self.kd,
                    self.inv_dt_sub,
                    self.gpu_env.mjw_data.xfrc_applied,
                ],
                device=self.wp_device,
            )
            mjw.step(self.gpu_env.mjw_model, self.gpu_env.mjw_data)

    def clear_all_forces(self) -> None:
        self.f_cap_torch.zero_()
        self.xfrc_torch.zero_()

    def configure_wave(
        self,
        mj_gids_vec: torch.Tensor,
        mj_bids_vec: torch.Tensor,
        targets_vec: torch.Tensor,
    ) -> None:
        self.clear_all_forces()
        n = mj_gids_vec.shape[0]
        self.hang_gids_torch[:n].copy_(mj_gids_vec.to(self.device, dtype=torch.int32))
        self.hang_bids_torch[:n].copy_(mj_bids_vec.to(self.device, dtype=torch.int32))
        self.target_torch[:n].copy_(targets_vec.to(self.device, dtype=torch.float32))
        self.has_prev_torch.zero_()
        self.prev_pt_torch.zero_()

    def step(self, action: torch.Tensor, f_cap_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        env = self.gpu_env
        act = torch.clamp(action.to(self.device, dtype=torch.float32), -1.0, 1.0)
        alpha = env.action_smoothing
        env.smoothed_action = (1.0 - alpha) * env.smoothed_action + alpha * act
        ctrl_vals = env._ctrl_low + 0.5 * (env.smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
        env.ctrl[:, env._act_ids] = ctrl_vals

        self.f_cap_torch.copy_(f_cap_vec)
        self.f_des_acc_torch.zero_()
        wp.capture_launch(self._hang_graph)

        bad = (
            ~torch.isfinite(env.qpos).all(dim=-1)
            | ~torch.isfinite(env.qvel).all(dim=-1)
            | ~torch.isfinite(env.qacc).all(dim=-1)
            | ~torch.isfinite(env.sensordata).all(dim=-1)
            | (env.qpos.abs().max(dim=-1).values > 250.0)
            | (env.xpos.abs().amax(dim=(1, 2)) > 25.0)
            | (env.qvel.abs().max(dim=-1).values > 55.0)
            | (env.qacc.abs().max(dim=-1).values > 4000.0)
        )
        if bool(bad.any()):
            bad_ids = torch.where(bad)[0]
            self.xfrc_torch[bad_ids] = 0.0
            env.reset_worlds(bad_ids)
        return bad, self.f_des_acc_torch / float(env.frame_skip)


def step_cpu_with_hanger(
    cpu_env: BlindRobotEnv,
    u_act: np.ndarray,
    hang_mj_gid: int,
    hang_mj_bid: int,
    target_xyz: np.ndarray,
    f_cap: float,
    kp: float,
    kd: float,
    prev_pt_box: list[np.ndarray | None],
) -> tuple[float, float]:
    act = np.clip(np.asarray(u_act, dtype=np.float64), -1.0, 1.0)
    alpha = float(cpu_env.action_smoothing)
    cpu_env._smoothed_action[:] = (1.0 - alpha) * cpu_env._smoothed_action + alpha * act
    ctrl_vals = cpu_env._ctrl_low + 0.5 * (cpu_env._smoothed_action + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
    for idx_a, a_name in enumerate(cpu_env._act_names):
        mj_aid = int(cpu_env.model.actuator(a_name).id)
        cpu_env.data.ctrl[mj_aid] = ctrl_vals[idx_a]

    dt_sub = float(cpu_env.model.opt.timestep)
    tgt = np.asarray(target_xyz, dtype=np.float64)
    f_des_acc = 0.0
    max_f_app = 0.0

    for _ in range(cpu_env.frame_skip):
        p = cpu_env.data.geom_xpos[hang_mj_gid].copy()
        v = (p - prev_pt_box[0]) / dt_sub if prev_pt_box[0] is not None else np.zeros(3, dtype=np.float64)
        prev_pt_box[0] = p

        f_des = kp * (tgt - p) - kd * v
        fn = float(np.linalg.norm(f_des))
        f_des_acc += fn

        cpu_env.data.xfrc_applied[:] = 0.0
        if f_cap > 0.0:
            f_ext = f_des * (f_cap / fn) if (fn > f_cap and fn > 1e-8) else f_des
            f_app_n = float(np.linalg.norm(f_ext))
            if f_app_n > max_f_app:
                max_f_app = f_app_n
            tau = np.cross(p - cpu_env.data.xipos[hang_mj_bid], f_ext)
            cpu_env.data.xfrc_applied[hang_mj_bid, :3] = f_ext
            cpu_env.data.xfrc_applied[hang_mj_bid, 3:] = tau
        mujoco.mj_step(cpu_env.model, cpu_env.data)

    return f_des_acc / float(cpu_env.frame_skip), max_f_app


def extract_phys_geoms(env: UniversalMjWarpEnv, morph: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Return `(phys_mj_gids, phys_mj_bids)` aligned 1-to-1 with `0 .. morph['G']-1`."""
    m = env.model
    r_bids = morph["robot_bids_list"]
    phys_gids: list[int] = []
    phys_bids: list[int] = []
    for gid in range(m.ngeom):
        g_bid = int(m.geom_bodyid[gid])
        if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if g_bid not in r_bids:
            continue
        if int(m.geom_contype[gid]) == 0 and int(m.geom_conaffinity[gid]) == 0:
            continue
        phys_gids.append(gid)
        phys_bids.append(g_bid)
    assert len(phys_gids) == int(morph["G"]), f"Geom count mismatch: {len(phys_gids)} vs {morph['G']}"
    return phys_gids, phys_bids


@torch.no_grad()
def verify_multi_geom_hanger_parity(
    gpu_env: UniversalMjWarpEnv,
    hanger: MultiGeomVirtualHangerGpuStepper,
    robot: str,
    phys_gids: list[int],
    phys_bids: list[int],
) -> float:
    """Verify multi-geom CUDA-Graph hanger vs `fp64` CPU simultaneously across multiple distinct body geoms."""
    dev = gpu_env.device
    N = gpu_env.num_envs
    G = len(phys_gids)
    test_geoms = [0, G // 3, (2 * G) // 3, G - 1]
    K = len(test_geoms)

    cpu_envs = [
        BlindRobotEnv(
            robot=robot, max_steps=0, frame_skip=gpu_env.frame_skip,
            action_smoothing=gpu_env.action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(K)
    ]
    gids_vec = torch.full((N,), phys_gids[0], dtype=torch.int32, device=dev)
    bids_vec = torch.full((N,), phys_bids[0], dtype=torch.int32, device=dev)
    tgts_vec = torch.zeros((N, 3), dtype=torch.float32, device=dev)

    q_init = torch.zeros((N, gpu_env.model.nq), dtype=torch.float32, device=dev)
    v_init = torch.zeros((N, gpu_env.model.nv), dtype=torch.float32, device=dev)
    a_init = torch.zeros((N, gpu_env.act_dim), dtype=torch.float32, device=dev)
    prev_boxes: list[list[np.ndarray | None]] = [[None] for _ in range(K)]
    tgts_np: list[np.ndarray] = []

    for i, gl in enumerate(test_geoms):
        ce = cpu_envs[i]
        ce.reset(seed=0)
        ce.data.xfrc_applied[:] = 0.0
        # Displace slightly into free space along 3D contact normal (if any) to test pure hanger dynamics (<5e-5 over 70 substeps)
        mujoco.mj_forward(ce.model, ce.data)
        if ce._root_freejoint_name is not None and ce.data.ncon > 0:
            r_qa = int(ce.model.joint(ce._root_freejoint_name).qposadr[0])
            c0 = ce.data.contact[0]
            n_dir = np.asarray(c0.frame[:3], dtype=np.float64) * (1.0 if int(ce.model.geom_bodyid[c0.geom1]) == 0 else -1.0)
            ce.data.qpos[r_qa : r_qa + 3] += 0.55 * n_dir
            mujoco.mj_forward(ce.model, ce.data)
        p0 = ce.data.geom_xpos[phys_gids[gl]].copy()
        tgt = (p0 + np.array([0.08, -0.06, 0.14], dtype=np.float64)).astype(np.float32)
        tgts_np.append(tgt)
        gids_vec[i] = phys_gids[gl]
        bids_vec[i] = phys_bids[gl]
        tgts_vec[i] = torch.as_tensor(tgt, device=dev)
        q_init[i] = torch.as_tensor(ce.data.qpos.astype(np.float32), device=dev)
        v_init[i] = torch.as_tensor(ce.data.qvel.astype(np.float32), device=dev)
        a_init[i] = torch.as_tensor(ce._smoothed_action.astype(np.float32), device=dev)

    q_init[K:] = q_init[0]
    gpu_env.branch_from_snapshots(torch.arange(N, device=dev), q_init, v_init, a_init)
    hanger.configure_wave(gids_vec, bids_vec, tgts_vec)

    rng = np.random.default_rng(123)
    max_diff = 0.0
    f_caps = torch.zeros((N,), dtype=torch.float32, device=dev)
    for t in range(7):
        cap = 220.0 if t < 4 else 0.0
        f_caps.fill_(cap)
        u_np = rng.uniform(-0.6, 0.6, size=(K, gpu_env.act_dim)).astype(np.float32)
        u_gpu = torch.zeros((N, gpu_env.act_dim), dtype=torch.float32, device=dev)
        u_gpu[:K] = torch.as_tensor(u_np, device=dev)
        hanger.step(u_gpu, f_caps)
        for i, gl in enumerate(test_geoms):
            step_cpu_with_hanger(
                cpu_envs[i], u_np[i], phys_gids[gl], phys_bids[gl],
                tgts_np[i], cap, hanger.kp, hanger.kd, prev_boxes[i],
            )
            diff = float(np.max(np.abs(gpu_env.qpos[i].detach().cpu().numpy() - cpu_envs[i].data.qpos)))
            max_diff = max(max_diff, diff)

    for ce in cpu_envs:
        ce.close()
    hanger.clear_all_forces()
    assert max_diff < 1e-4, f"MultiGeomVirtualHanger parity failed: {max_diff}"
    return max_diff


# ======================================================================
# 2. 100% Coordinate-Axis-Free Workspace Sampling & Contact De-Penetration
# ======================================================================

def resolve_penetration_along_contact_normals(model: mujoco.MjModel, data: mujoco.MjData, r_qadr: int) -> None:
    """De-penetrate free-floating robot along 3D world contact normals (zero z-axis assumption)."""
    for _ in range(8):
        mujoco.mj_forward(model, data)
        worst_pen = 0.0
        push_vec = np.zeros(3, dtype=np.float64)
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1_world = int(model.geom_bodyid[c.geom1]) == 0
            g2_world = int(model.geom_bodyid[c.geom2]) == 0
            if (g1_world ^ g2_world) and c.dist < -0.001:
                normal = np.asarray(c.frame[:3], dtype=np.float64)
                sign = 1.0 if g1_world else -1.0
                depth = -float(c.dist) + 0.010
                if depth > worst_pen:
                    worst_pen = depth
                    push_vec = sign * normal * depth
        if worst_pen <= 0.0:
            break
        data.qpos[r_qadr : r_qadr + 3] += push_vec
    mujoco.mj_forward(model, data)


def point_clear_of_world_geoms(model: mujoco.MjModel, pt: np.ndarray, clearance: float) -> bool:
    """Check 3D point `pt` has `>= clearance` signed distance outside all static world geoms (`bodyid == 0`)."""
    p = np.asarray(pt, dtype=np.float64)
    d_tmp = mujoco.MjData(model)
    mujoco.mj_forward(model, d_tmp)
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != 0:
            continue
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        gtype = int(model.geom_type[gid])
        gpos = d_tmp.geom_xpos[gid]
        gmat = d_tmp.geom_xmat[gid].reshape(3, 3)
        gsize = model.geom_size[gid]
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            normal = gmat[:, 2]
            if float(np.dot(p - gpos, normal)) < clearance:
                return False
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            rel = gmat.T @ (p - gpos)
            outside = np.maximum(np.abs(rel) - gsize[:3], 0.0)
            inside_max = float(np.max(np.abs(rel) - gsize[:3]))
            sdist = float(np.linalg.norm(outside)) if inside_max > 0.0 else inside_max
            if sdist < clearance:
                return False
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            if float(np.linalg.norm(p - gpos)) - float(gsize[0]) < clearance:
                return False
    return True


def extract_world_solid_obstacles(model: mujoco.MjModel) -> list[dict[str, Any]]:
    """Extract all static solid `<worldbody>` geoms (`bodyid == 0`, non-plane, collision-enabled) in a coordinate-free format."""
    d_tmp = mujoco.MjData(model)
    mujoco.mj_forward(model, d_tmp)
    obs_list: list[dict[str, Any]] = []
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != 0:
            continue
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        gtype = int(model.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        gpos = d_tmp.geom_xpos[gid].astype(np.float32).copy()
        gmat = d_tmp.geom_xmat[gid].reshape(3, 3).astype(np.float32).copy()
        gsize = model.geom_size[gid].astype(np.float32).copy()
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            obs_list.append({"kind": "box", "pos": gpos, "mat": gmat, "size": gsize[:3].copy()})
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            obs_list.append({"kind": "sphere", "pos": gpos, "mat": gmat, "rad": float(gsize[0])})
        elif gtype in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            # Bounding oriented box fallback `(r, r, half_len + r)`
            r_c, hl_c = float(gsize[0]), float(gsize[1])
            ext = np.array([r_c, r_c, hl_c + (r_c if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)], dtype=np.float32)
            obs_list.append({"kind": "box", "pos": gpos, "mat": gmat, "size": ext})
    return obs_list


def project_points_outside_world_obstacles_gpu(
    pts: torch.Tensor,
    world_obs: list[dict[str, Any]],
    ws_n0_t: torch.Tensor | None = None,
    has_surf: bool = False,
    clearance: float = 0.038,
) -> torch.Tensor:
    """Push any 3D target points `(K, 3)` that fall inside static solid `<worldbody>` obstacles out to the nearest exposed surface."""
    if not world_obs:
        return pts
    out = pts.clone()
    dev = out.device
    for _ in range(2):
        for ob in world_obs:
            c = torch.as_tensor(ob["pos"], dtype=torch.float32, device=dev)
            if ob["kind"] == "sphere":
                r_exp = float(ob["rad"]) + clearance
                dv = out - c.unsqueeze(0)
                dn = torch.linalg.norm(dv, dim=-1, keepdim=True)
                inside = dn < r_exp
                safe_dir = torch.where(dn > 1e-6, dv / torch.clamp(dn, min=1e-6), (ws_n0_t.unsqueeze(0) if ws_n0_t is not None else torch.tensor([[0.0, 0.0, 1.0]], device=dev)))
                out = torch.where(inside, c.unsqueeze(0) + r_exp * safe_dir, out)
            elif ob["kind"] == "box":
                R = torch.as_tensor(ob["mat"], dtype=torch.float32, device=dev)  # columns are local axes in world frame
                s_exp = torch.as_tensor(ob["size"], dtype=torch.float32, device=dev) + clearance  # (3,)
                rel = (out - c.unsqueeze(0)) @ R  # (K, 3)
                inside = (rel.abs() < s_exp.unsqueeze(0)).all(dim=-1)
                if not bool(inside.any()):
                    continue
                # Distances to the 6 faces: [+x, -x, +y, -y, +z, -z] in local coordinates
                d_pos = s_exp.unsqueeze(0) - rel       # (K, 3)
                d_neg = s_exp.unsqueeze(0) + rel       # (K, 3)
                d6 = torch.stack([d_pos[:, 0], d_neg[:, 0], d_pos[:, 1], d_neg[:, 1], d_pos[:, 2], d_neg[:, 2]], dim=-1)  # (K, 6)
                if has_surf and ws_n0_t is not None:
                    # Forbid pushing underground through buried underside faces (`dot(face_normal, n0) < -0.5`)
                    f_normals = torch.stack([R[:, 0], -R[:, 0], R[:, 1], -R[:, 1], R[:, 2], -R[:, 2]], dim=0)  # (6, 3)
                    buried = (f_normals @ ws_n0_t) < -0.5
                    d6 = torch.where(buried.unsqueeze(0), torch.full_like(d6, 1e6), d6)
                best_f = torch.argmin(d6, dim=-1)  # (K,)
                ax_idx = best_f // 2               # 0, 1, or 2
                f_sgn = torch.where((best_f % 2) == 0, 1.0, -1.0)
                rel_pushed = rel.clone()
                ar_k = torch.arange(out.shape[0], device=dev)
                rel_pushed[ar_k, ax_idx] = f_sgn * s_exp[ax_idx]
                pushed_world = c.unsqueeze(0) + (rel_pushed @ R.T)
                out = torch.where(inside.unsqueeze(-1), pushed_world, out)
    return out


def project_point_outside_world_obstacles_cpu(
    pt: np.ndarray,
    world_obs: list[dict[str, Any]],
    ws_n0: np.ndarray | None = None,
    has_surf: bool = False,
    clearance: float = 0.042,
) -> np.ndarray:
    """Single-point CPU counterpart of `project_points_outside_world_obstacles_gpu`."""
    if not world_obs:
        return np.asarray(pt, dtype=np.float32)
    t_in = torch.as_tensor(np.asarray(pt, dtype=np.float32), dtype=torch.float32).unsqueeze(0)
    n0_t = torch.as_tensor(np.asarray(ws_n0, dtype=np.float32), dtype=torch.float32) if ws_n0 is not None else None
    return project_points_outside_world_obstacles_gpu(t_in, world_obs, n0_t, has_surf=has_surf, clearance=clearance)[0].numpy().astype(np.float32)


def infer_coord_free_workspace_frame(
    model: mujoco.MjModel,
    q_home: np.ndarray,
    phys_gids: list[int],
) -> dict[str, Any]:
    """Infer 3D workspace origin & orthonormal basis `(t1, t2, n0)` purely from `Node 0` world contacts!
    - If resting on a surface (floor, ramp, cave wall): `n0` is mean outward world contact normal,
      `origin` is `c_home` projected onto the contact plane (`0 .. s*L` along `n0`, `[-0.5 s*L, +0.5 s*L]` along `t1, t2`).
    - If floating in 0-g (zero world contacts): `has_surface = False`, symmetric `[-0.5 s*L, +0.5 s*L]^3` around `c_home`.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = q_home.astype(np.float64)
    mujoco.mj_forward(model, data)

    c_home = np.mean(data.geom_xpos[phys_gids], axis=0).astype(np.float64)
    normals: list[np.ndarray] = []
    c_pts: list[np.ndarray] = []
    for ci in range(data.ncon):
        c = data.contact[ci]
        g1_w = int(model.geom_bodyid[c.geom1]) == 0
        g2_w = int(model.geom_bodyid[c.geom2]) == 0
        if g1_w ^ g2_w:
            n = np.asarray(c.frame[:3], dtype=np.float64) * (1.0 if g1_w else -1.0)
            normals.append(n)
            c_pts.append(np.asarray(c.pos, dtype=np.float64))

    if normals:
        n_sum = np.mean(normals, axis=0)
        n_norm = float(np.linalg.norm(n_sum))
    else:
        n_sum = np.zeros(3, dtype=np.float64)
        n_norm = 0.0

    if n_norm > 1e-3:
        n0 = n_sum / n_norm
        c_surf = np.mean(c_pts, axis=0)
        origin = c_home - float(np.dot(c_home - c_surf, n0)) * n0
        # Arbitrary tangent vector orthogonal to n0 (SVD / Gram-Schmidt, zero axis preference)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n0[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        t1 = ref - float(np.dot(ref, n0)) * n0
        t1 /= float(np.linalg.norm(t1))
        t2 = np.cross(n0, t1)
        return {"has_surface": True, "origin": origin, "t1": t1, "t2": t2, "n0": n0, "c_home": c_home}
    else:
        return {
            "has_surface": False,
            "origin": c_home,
            "t1": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "t2": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "n0": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "c_home": c_home,
        }


def sample_uniform_multigeom_tasks(
    model: mujoco.MjModel,
    morph: dict[str, Any],
    ws_frame: dict[str, Any],
    L_span: float,
    cube_scale: float,
    targets_per_geom: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample `G * targets_per_geom` uniform `(g_local, p_world)` tasks in `(cube_scale * L_span)^3` free space."""
    rng = np.random.default_rng(seed)
    G = int(morph["G"])
    gnames = morph["geom_names"]
    rbounds = morph["geom_rbounds"].detach().cpu().numpy() if hasattr(morph["geom_rbounds"], "detach") else np.asarray(morph["geom_rbounds"])
    side = float(cube_scale * L_span)
    origin = ws_frame["origin"]
    t1, t2, n0 = ws_frame["t1"], ws_frame["t2"], ws_frame["n0"]
    has_surf = bool(ws_frame["has_surface"])

    tasks: list[dict[str, Any]] = []
    tid = 0
    for gl in range(G):
        clr = max(0.020, min(0.055, 0.45 * float(rbounds[gl])))
        collected = 0
        tries = 0
        while collected < targets_per_geom and tries < targets_per_geom * 50:
            tries += 1
            u1 = rng.uniform(-0.5 * side, 0.5 * side)
            u2 = rng.uniform(-0.5 * side, 0.5 * side)
            u3 = rng.uniform(clr, side) if has_surf else rng.uniform(-0.5 * side, 0.5 * side)
            pt = origin + u1 * t1 + u2 * t2 + u3 * n0
            if point_clear_of_world_geoms(model, pt, clr):
                elev = float(np.dot(pt - origin, n0))
                tasks.append({
                    "task_id": tid,
                    "g_local": int(gl),
                    "g_name": str(gnames[gl]),
                    "target_xyz": pt.astype(np.float32),
                    "elev_along_n0_m": round(elev, 4),
                })
                tid += 1
                collected += 1
    return tasks


def make_hang_seed_qpos(
    cpu_env: BlindRobotEnv,
    q_template: np.ndarray,
    hang_mj_gid: int,
    target_xyz: np.ndarray,
    randomize_orientation: bool,
    joint_spread: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Translate & optionally diversify `q_template` so `hang_mj_gid` starts at `target_xyz`, de-penetrated along 3D normals."""
    model, data = cpu_env.model, cpu_env.data
    has_fj = cpu_env._root_freejoint_name is not None
    r_qadr = int(model.joint(cpu_env._root_freejoint_name).qposadr[0]) if has_fj else 0
    j_qadrs = [int(model.joint(n).qposadr[0]) for n in cpu_env._joint_names]
    j_low, j_high, j_lim = cpu_env._jnt_low, cpu_env._jnt_high, cpu_env._jnt_limited

    q = q_template.astype(np.float64).copy()
    if randomize_orientation and has_fj:
        uq = rng.normal(size=4)
        uq /= max(float(np.linalg.norm(uq)), 1e-8)
        q[r_qadr + 3 : r_qadr + 7] = uq
    if joint_spread > 0.0:
        for ji, adr in enumerate(j_qadrs):
            if j_lim[ji]:
                span = j_high[ji] - j_low[ji]
                q[adr] = np.clip(q[adr] + rng.uniform(-0.5, 0.5) * span * joint_spread, j_low[ji], j_high[ji])
            else:
                q[adr] += rng.uniform(-math.pi, math.pi) * joint_spread

    data.qpos[:] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if has_fj:
        data.qpos[r_qadr : r_qadr + 3] += np.asarray(target_xyz, dtype=np.float64) - data.geom_xpos[hang_mj_gid]
        resolve_penetration_along_contact_normals(model, data, r_qadr)
    return data.qpos.astype(np.float32).copy()


# ======================================================================
# 3. Strict Reliable Zero-Force Hold Verifier & Batched Static Hang Solver
# ======================================================================

V_CALM_STRICT = 0.20       # m/s tracked-geom stillness (vs old 0.343 m/s)
V_BODY_CALM_STRICT = 0.22  # m/s pure 3D whole-body RMS geom speed (unit-consistent across all morphologies!)
QVEL_CALM_STRICT = 0.42    # rad/s whole-body qvel RMS used inside deterministic static-Hang MPC verification
STRICT_HOLD_TICKS = 50     # 2.00 s continuous unassisted zero-force hold required!


def hang_fcap_schedule(tick: int, bw: float, anneal_ticks: int = 58) -> float:
    """Smooth static Hang force decay: `1.85 W -> 0.0 N` over `0 .. anneal_ticks-1`, strictly `0.0 N` thereafter."""
    if tick >= anneal_ticks:
        return 0.0
    frac = tick / float(anneal_ticks)
    if frac < 0.40:
        return float(bw * (1.85 - 1.05 * (frac / 0.40)))
    rem = (frac - 0.40) / 0.60
    return float(max(0.0, bw * 0.80 * (1.0 - rem)))


def verify_strict_zero_force_hold_cpu(
    env: BlindRobotEnv,
    phys_gids: list[int],
    g_local: int,
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    u_seq: np.ndarray,
    target_xyz: np.ndarray,
    pos_tol: float,
    dt: float,
    min_hold_ticks: int = STRICT_HOLD_TICKS,
) -> dict[str, Any] | None:
    """Verify on `fp64` CPU (`xfrc_applied === 0`) that `u_seq` achieves a rock-solid, non-drifting hold for `>= min_hold_ticks`."""
    if len(u_seq) < min_hold_ticks:
        return None
    mj_gid = phys_gids[g_local]
    nv = int(env.model.nv)
    sqrt_nv = math.sqrt(float(max(nv, 1)))

    env.reset(seed=0)
    env.data.xfrc_applied[:] = 0.0
    env.data.qpos[:] = q_start.astype(np.float64)
    env.data.qvel[:] = v_start.astype(np.float64)
    env._smoothed_action[:] = a_start.astype(np.float64)
    mujoco.mj_forward(env.model, env.data)

    p_prev = env.data.geom_xpos[mj_gid].copy()
    q_hist = [env.data.qpos.astype(np.float32).copy()]
    v_hist = [env.data.qvel.astype(np.float32).copy()]
    a_hist = [env._smoothed_action.astype(np.float32).copy()]
    pt_hist = [p_prev.astype(np.float32).copy()]
    d_hist: list[float] = []
    spd_hist: list[float] = []
    qv_hist: list[float] = []

    streak = 0
    best_end_idx = -1
    best_streak = 0

    for t_i in range(len(u_seq)):
        assert float(np.max(np.abs(env.data.xfrc_applied))) == 0.0
        env.step(u_seq[t_i].astype(np.float64))
        q_now, v_now = env.data.qpos, env.data.qvel
        if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))):
            return None
        if np.max(np.abs(q_now)) > 18.0 or np.max(np.abs(v_now)) > 55.0:
            return None

        p_now = env.data.geom_xpos[mj_gid].copy()
        d_now = float(np.linalg.norm(p_now - target_xyz))
        spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
        qv_rms = float(np.linalg.norm(v_now) / sqrt_nv)
        p_prev = p_now

        q_hist.append(q_now.astype(np.float32).copy())
        v_hist.append(v_now.astype(np.float32).copy())
        a_hist.append(env._smoothed_action.astype(np.float32).copy())
        pt_hist.append(p_now.astype(np.float32).copy())
        d_hist.append(d_now)
        spd_hist.append(spd_now)
        qv_hist.append(qv_rms)

        if d_now <= pos_tol and spd_now <= V_CALM_STRICT and qv_rms <= QVEL_CALM_STRICT:
            streak += 1
            if streak >= min_hold_ticks and streak >= best_streak:
                best_streak = streak
                best_end_idx = t_i + 1
        else:
            streak = 0

    if best_streak < min_hold_ticks or best_end_idx < min_hold_ticks:
        return None

    # Trim right at `best_end_idx` so the clip ends inside the verified calm hold!
    d_tail = np.asarray(d_hist[best_end_idx - min_hold_ticks : best_end_idx], dtype=np.float64)
    spd_tail = np.asarray(spd_hist[best_end_idx - min_hold_ticks : best_end_idx], dtype=np.float64)
    qv_tail = np.asarray(qv_hist[best_end_idx - min_hold_ticks : best_end_idx], dtype=np.float64)

    # Anti-drift check: reject slowly-leaning postures whose error is creeping outward toward pos_tol!
    mean_first_20 = float(np.mean(d_tail[-40:-20])) if len(d_tail) >= 40 else float(np.mean(d_tail[: len(d_tail) // 2]))
    mean_last_20 = float(np.mean(d_tail[-20:]))
    final_d = float(d_tail[-1])
    if mean_last_20 > mean_first_20 + 0.0045:
        return None
    if mean_last_20 > 0.80 * pos_tol or final_d > 0.85 * pos_tol:
        return None

    # Slice ONLY the clean active hold segment (up to 64 frames ending at best_end_idx)
    seg_start = max(0, best_end_idx - min(best_streak + 6, 62))
    q_seg = np.asarray(q_hist[seg_start : best_end_idx + 1], dtype=np.float32)
    v_seg = np.asarray(v_hist[seg_start : best_end_idx + 1], dtype=np.float32)
    a_seg = np.asarray(a_hist[seg_start : best_end_idx + 1], dtype=np.float32)
    pt_seg = np.asarray(pt_hist[seg_start : best_end_idx + 1], dtype=np.float32)
    u_seg = np.asarray(u_seq[seg_start:best_end_idx], dtype=np.float32)

    # Canonical hold snapshot = settled frame 15 ticks before end (so plenty of future demonstration remains too)
    snap_idx = max(0, len(u_seg) - 25)
    c_body_z = float(np.mean(env.data.geom_xpos[phys_gids, 2]))

    return {
        "n_steps": int(len(u_seg)),
        "hold_streak_ticks": int(best_streak),
        "hold_dur_s": round(best_streak * dt, 2),
        "mean_tail_err_cm": round(mean_last_20 * 100.0, 2),
        "final_err_cm": round(final_d * 100.0, 2),
        "mean_tail_spd_mps": round(float(np.mean(spd_tail[-20:])), 4),
        "mean_tail_qvel_rms": round(float(np.mean(qv_tail[-20:])), 4),
        "mean_body_z_m": round(c_body_z, 4),
        "q_hold": q_seg[snap_idx].copy(),
        "v_hold": v_seg[snap_idx].copy(),
        "a_hold": a_seg[snap_idx].copy(),
        "q_start": q_seg[0].copy(),
        "v_start": v_seg[0].copy(),
        "a_start": a_seg[0].copy(),
        "q_seq": q_seg,
        "v_seq": v_seg,
        "a_seq": a_seg,
        "pt_seq": pt_seg,
        "u_seq": u_seg,
    }


@torch.no_grad()
def run_static_hang_jobs_gpu(
    gpu_env: UniversalMjWarpEnv,
    hanger: MultiGeomVirtualHangerGpuStepper,
    phys_gids: list[int],
    phys_bids: list[int],
    scale: Any,
    jobs: list[dict[str, Any]],
    # Each job: {"task_id": int, "g_local": int, "g_name": str, "target_xyz": np.ndarray, "q": q0, "tag": str}
    S: int = 128,
    H: int = 24,
    K: int = 7,
    replan_every: int = 2,
    anneal_ticks: int = 56,
    post_zero_ticks: int = 66,
    min_hold_ticks: int = STRICT_HOLD_TICKS,
    base_seed: int = 100,
    tag_prefix: str = "HANG",
) -> list[dict[str, Any]]:
    """Run batched multi-geom static `Hang -> F_ext === 0` and verify strict holds on `fp64` CPU."""
    if not jobs:
        return []
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    M = N_tot // S
    N_act = M * S
    robot = gpu_env.robot
    frame_skip = gpu_env.frame_skip
    action_smoothing = gpu_env.action_smoothing
    dt = float(scale.dt)
    pos_tol = float(scale.pos_tol)
    bw = float(gpu_env._body_weight_n)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim
    sqrt_nv = math.sqrt(float(max(nv, 1)))
    total_ticks = anneal_ticks + post_zero_ticks

    B = make_spline_basis(H, K, dev)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)
    ar_n = torch.arange(N_act, dtype=torch.long, device=dev)
    verified: list[dict[str, Any]] = []

    cpu_ver = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )

    n_waves = math.ceil(len(jobs) / M)
    for w_idx, b_start in enumerate(range(0, len(jobs), M)):
        t_w = time.perf_counter()
        chunk = jobs[b_start : b_start + M]
        B_cur = len(chunk)
        torch.manual_seed(base_seed + w_idx * 137)

        cpu_envs = [
            BlindRobotEnv(
                robot=robot, max_steps=0, frame_skip=frame_skip,
                action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
            )
            for _ in range(B_cur)
        ]
        prev_boxes: list[list[np.ndarray | None]] = [[None] for _ in range(B_cur)]

        mj_gids_m = np.full((M,), phys_gids[0], dtype=np.int32)
        mj_bids_m = np.full((M,), phys_bids[0], dtype=np.int32)
        tgt_m_np = np.zeros((M, 3), dtype=np.float32)

        for m in range(B_cur):
            jb = chunk[m]
            gl = int(jb["g_local"])
            mj_gids_m[m] = phys_gids[gl]
            mj_bids_m[m] = phys_bids[gl]
            tgt_m_np[m] = jb["target_xyz"]
            ce = cpu_envs[m]
            ce.reset(seed=0)
            ce.data.xfrc_applied[:] = 0.0
            ce.data.qpos[:] = jb["q"].astype(np.float64)
            ce.data.qvel[:] = 0.0
            ce._smoothed_action[:] = 0.0
            mujoco.mj_forward(ce.model, ce.data)
        for m in range(B_cur, M):
            tgt_m_np[m] = chunk[0]["target_xyz"]

        gids_w = torch.as_tensor(mj_gids_m, dtype=torch.long, device=dev).repeat_interleave(S)
        bids_w = torch.as_tensor(mj_bids_m, dtype=torch.int32, device=dev).repeat_interleave(S)
        tgt_w = torch.as_tensor(tgt_m_np, dtype=torch.float32, device=dev).repeat_interleave(S, dim=0)
        hanger.configure_wave(gids_w.to(torch.int32), bids_w, tgt_w)

        U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
        q_rep = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
        v_rep = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
        a_rep = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
        f_cap_vec = torch.zeros((N_tot,), dtype=torch.float32, device=dev)

        active = [True] * B_cur
        streak_cpu = [0] * B_cur
        zero_q0: list[np.ndarray | None] = [None] * B_cur
        zero_v0: list[np.ndarray | None] = [None] * B_cur
        zero_a0: list[np.ndarray | None] = [None] * B_cur
        zero_u: list[list[np.ndarray]] = [[] for _ in range(B_cur)]
        prev_pt_cpu = [cpu_envs[m].data.geom_xpos[mj_gids_m[m]].copy() for m in range(B_cur)]

        t_tick = 0
        while t_tick < total_ticks and any(active):
            q_m_np = np.zeros((M, nq), dtype=np.float32)
            v_m_np = np.zeros((M, nv), dtype=np.float32)
            a_m_np = np.zeros((M, A), dtype=np.float32)
            prev_m_np = np.zeros((M, 3), dtype=np.float32)
            has_prev_np = np.zeros((M,), dtype=np.int32)
            cur_d_np = np.full((M,), 9.9, dtype=np.float32)

            for m in range(B_cur):
                ce = cpu_envs[m]
                q_m_np[m] = ce.data.qpos.astype(np.float32)
                v_m_np[m] = ce.data.qvel.astype(np.float32)
                a_m_np[m] = ce._smoothed_action.astype(np.float32)
                cur_d_np[m] = float(np.linalg.norm(ce.data.geom_xpos[mj_gids_m[m]] - tgt_m_np[m]))
                if prev_boxes[m][0] is not None:
                    prev_m_np[m] = prev_boxes[m][0].astype(np.float32)
                    has_prev_np[m] = 1
            for m in range(B_cur, M):
                q_m_np[m] = chunk[0]["q"]

            q_rep[:N_act] = torch.as_tensor(q_m_np, device=dev).repeat_interleave(S, dim=0)
            v_rep[:N_act] = torch.as_tensor(v_m_np, device=dev).repeat_interleave(S, dim=0)
            a_rep[:N_act] = torch.as_tensor(a_m_np, device=dev).repeat_interleave(S, dim=0)
            prev_m_t = torch.as_tensor(prev_m_np, device=dev)
            has_prev_t = torch.as_tensor(has_prev_np, device=dev)
            cur_d_t = torch.as_tensor(cur_d_np, device=dev)

            cap_now = hang_fcap_schedule(t_tick, bw, anneal_ticks)
            fine_m = (cur_d_t <= 0.065) & (cap_now <= 0.0)
            sigmas = (0.75, 0.32, 0.10) if t_tick == 0 else (0.40, 0.085)

            for r_idx, sig_base in enumerate(sigmas):
                gpu_env.branch_from_snapshots(ids_all, q_rep, v_rep, a_rep)
                hanger.prev_pt_torch[:N_act] = prev_m_t.repeat_interleave(S, dim=0)
                hanger.has_prev_torch[:N_act] = has_prev_t.repeat_interleave(S)

                if t_tick == 0:
                    sig_m = torch.full((M,), sig_base, device=dev)
                else:
                    sig_f = 0.15 if r_idx == 0 else 0.032
                    sig_m = torch.where(fine_m, torch.full((M,), sig_f, device=dev), torch.full((M,), sig_base, device=dev))

                noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
                U_cand = torch.clamp(U_mean.unsqueeze(1) + noise, -1.0, 1.0)
                U_cand[:, 0, :, :] = U_mean
                actions_all = torch.einsum("hk,nka->nha", B, U_cand.reshape(N_act, K, A))

                R = torch.zeros(N_act, dtype=torch.float32, device=dev)
                ever_bad = torch.zeros(N_act, dtype=torch.bool, device=dev)
                prev_pt_roll = torch.nan_to_num(hanger.geom_xpos_torch[ar_n, gids_w, :], nan=0.0)
                prev_u = a_rep[:N_act].clone()

                for h in range(H):
                    u_h = actions_all[:, h, :]
                    cap_h = hang_fcap_schedule(t_tick + h, bw, anneal_ticks)
                    f_cap_vec.fill_(cap_h)
                    bad_env, f_des_n = hanger.step(u_h, f_cap_vec)
                    bad_h = (
                        bad_env[:N_act]
                        | (~torch.isfinite(gpu_env.qpos[:N_act]).all(dim=-1))
                        | (~torch.isfinite(gpu_env.qvel[:N_act]).all(dim=-1))
                        | (gpu_env.qpos[:N_act].abs().max(dim=-1).values > 18.0)
                        | (gpu_env.qvel[:N_act].abs().max(dim=-1).values > 55.0)
                    )
                    ever_bad = ever_bad | bad_h

                    pt_h = torch.nan_to_num(hanger.geom_xpos_torch[ar_n, gids_w, :], nan=0.0, posinf=0.0, neginf=0.0)
                    d_h = torch.linalg.norm(pt_h - tgt_w, dim=-1)
                    v_h = torch.linalg.norm((pt_h - prev_pt_roll) / dt, dim=-1)
                    qvel_rms = torch.linalg.norm(
                        torch.nan_to_num(gpu_env.qvel[:N_act], nan=0.0, posinf=0.0, neginf=0.0), dim=-1
                    ) / sqrt_nv
                    du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                    prev_pt_roll = pt_h
                    prev_u = u_h

                    f_norm = torch.clamp(torch.nan_to_num(f_des_n[:N_act], nan=999.0) / bw, 0.0, 10.0)
                    in_strict_calm = ((d_h <= 0.80 * pos_tol) & (v_h <= V_CALM_STRICT) & (qvel_rms <= QVEL_CALM_STRICT)).float()
                    in_near = (d_h <= pos_tol).float() * torch.exp(-v_h / 0.16) * torch.exp(-qvel_rms / 0.35)

                    if cap_h > 0.0:
                        step_r = (
                            -1.35 * f_norm - 2.40 * d_h - 0.14 * v_h - 0.06 * qvel_rms
                            - 0.012 * du_sq + 0.50 * in_strict_calm - 50.0 * bad_h.float()
                        )
                    else:
                        step_r = (
                            -3.50 * d_h - 0.30 * v_h - 0.14 * qvel_rms - 0.018 * du_sq
                            + 2.30 * in_strict_calm + 0.90 * in_near - 50.0 * bad_h.float()
                        )
                    if h == H - 1:
                        step_r = step_r - 6.5 * d_h - 0.45 * v_h - 0.25 * qvel_rms + 1.8 * in_strict_calm
                    R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

                valid = (~ever_bad) & torch.isfinite(R)
                R_ms, v_ms = R.view(M, S), valid.view(M, S)
                has_any = v_ms.any(dim=1)
                if bool(has_any.any()):
                    R_neg = torch.where(v_ms, R_ms, torch.full_like(R_ms, -1e6))
                    R_max = R_neg.max(dim=1, keepdim=True).values
                    cnt = v_ms.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                    R_mean = torch.where(v_ms, R_ms, torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                    R_var = torch.where(v_ms, (R_ms - R_mean).pow(2), torch.zeros_like(R_ms)).sum(dim=1, keepdim=True) / cnt
                    temp = torch.clamp(torch.sqrt(R_var) * 0.08, min=1e-4)
                    logits = torch.where(v_ms, (R_neg - R_max) / temp, torch.full_like(R_ms, -1e9))
                    w = F.softmax(logits, dim=1)
                    U_new = torch.clamp((w[:, :, None, None] * U_cand).sum(dim=1), -1.0, 1.0)
                    U_mean = torch.where(has_any.view(M, 1, 1), U_new, U_mean)

            act_chunk = torch.einsum("hk,mka->mha", B[:replan_every], U_mean).detach().cpu().numpy()
            U_mean = shift_spline_knots_batch(U_mean, replan_every, H, K, B)

            for si in range(replan_every):
                if t_tick + si >= total_ticks:
                    break
                cap_step = hang_fcap_schedule(t_tick + si, bw, anneal_ticks)
                for m in range(B_cur):
                    if not active[m]:
                        continue
                    ce = cpu_envs[m]
                    if cap_step <= 0.0 and zero_q0[m] is None:
                        ce.data.xfrc_applied[:] = 0.0
                        zero_q0[m] = ce.data.qpos.astype(np.float32).copy()
                        zero_v0[m] = ce.data.qvel.astype(np.float32).copy()
                        zero_a0[m] = ce._smoothed_action.astype(np.float32).copy()

                    u_act = act_chunk[m, si].astype(np.float32)
                    _, max_f_app = step_cpu_with_hanger(
                        ce, u_act, int(mj_gids_m[m]), int(mj_bids_m[m]),
                        tgt_m_np[m], cap_step, hanger.kp, hanger.kd, prev_boxes[m],
                    )
                    q_now, v_now = ce.data.qpos, ce.data.qvel
                    if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))) or np.max(np.abs(q_now)) > 18.0 or np.max(np.abs(v_now)) > 55.0:
                        active[m] = False
                        continue

                    p_now = ce.data.geom_xpos[mj_gids_m[m]].copy()
                    d_now = float(np.linalg.norm(p_now - tgt_m_np[m]))
                    spd_now = float(np.linalg.norm(p_now - prev_pt_cpu[m]) / dt)
                    qv_rms = float(np.linalg.norm(v_now) / sqrt_nv)
                    prev_pt_cpu[m] = p_now

                    if cap_step <= 0.0:
                        assert max_f_app == 0.0 and float(np.max(np.abs(ce.data.xfrc_applied))) == 0.0
                        zero_u[m].append(u_act.copy())
                        if d_now <= pos_tol and spd_now <= V_CALM_STRICT and qv_rms <= QVEL_CALM_STRICT:
                            streak_cpu[m] += 1
                            if streak_cpu[m] >= min_hold_ticks + 4:
                                jb = chunk[m]
                                ver = verify_strict_zero_force_hold_cpu(
                                    cpu_ver, phys_gids, int(jb["g_local"]),
                                    zero_q0[m], zero_v0[m], zero_a0[m],  # type: ignore[arg-type]
                                    np.asarray(zero_u[m], dtype=np.float32),
                                    tgt_m_np[m], pos_tol, dt, min_hold_ticks=min_hold_ticks,
                                )
                                if ver is not None:
                                    verified.append({
                                        **ver,
                                        "task_id": int(jb["task_id"]),
                                        "g_local": int(jb["g_local"]),
                                        "g_name": str(jb["g_name"]),
                                        "target_xyz": tgt_m_np[m].copy(),
                                        "elev_along_n0_m": float(jb.get("elev_along_n0_m", 0.0)),
                                        "tag": str(jb["tag"]),
                                    })
                                    active[m] = False
                        else:
                            streak_cpu[m] = 0

            t_tick += replan_every

        # Also check any active job that finished right at `total_ticks` with `streak >= min_hold_ticks`
        for m in range(B_cur):
            if active[m] and zero_q0[m] is not None and len(zero_u[m]) >= min_hold_ticks:
                jb = chunk[m]
                ver = verify_strict_zero_force_hold_cpu(
                    cpu_ver, phys_gids, int(jb["g_local"]),
                    zero_q0[m], zero_v0[m], zero_a0[m],  # type: ignore[arg-type]
                    np.asarray(zero_u[m], dtype=np.float32),
                    tgt_m_np[m], pos_tol, dt, min_hold_ticks=min_hold_ticks,
                )
                if ver is not None:
                    verified.append({
                        **ver,
                        "task_id": int(jb["task_id"]),
                        "g_local": int(jb["g_local"]),
                        "g_name": str(jb["g_name"]),
                        "target_xyz": tgt_m_np[m].copy(),
                        "elev_along_n0_m": float(jb.get("elev_along_n0_m", 0.0)),
                        "tag": str(jb["tag"]),
                    })

        for ce in cpu_envs:
            ce.close()
        log(
            f"  [{tag_prefix}] wave {w_idx + 1}/{n_waves} ({time.perf_counter()-t_w:.1f}s) | "
            f"strict_2s_verified_holds={len(verified)}/{min((w_idx + 1) * M, len(jobs))} jobs"
        )

    hanger.clear_all_forces()
    cpu_ver.close()
    return verified


# ======================================================================
# 4. General Multi-Geom SE(3) Bolted-Frame Observation & Policy
# ======================================================================

def quat_to_rotmat_gpu(q: torch.Tensor) -> torch.Tensor:
    q_u = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
    w, x, y, z = q_u[:, 0], q_u[:, 1], q_u[:, 2], q_u[:, 3]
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


def quat_to_rotmat_cpu(q: np.ndarray) -> np.ndarray:
    q_u = q / max(float(np.linalg.norm(q)), 1e-8)
    w, x, y, z = float(q_u[0]), float(q_u[1]), float(q_u[2]), float(q_u[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def build_se3_multigeom_obs_gpu(
    gpu_env: UniversalMjWarpEnv,
    phys_gids_gpu: torch.Tensor,  # (G,)
    prev_g_pts_w: torch.Tensor,   # (N, G, 3)
    cmd_g_local: torch.Tensor,    # (N,) in 0..G-1
    target_xyz: torch.Tensor,     # (N, 3)
    L_span: float,
    pos_tol: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 100% coordinate-axis-free multi-geom SE(3) obs -> `(obs, cur_g_pts_w, active_spd, dist)`."""
    N = gpu_env.num_envs
    G = int(phys_gids_gpu.numel())
    dev = gpu_env.device
    root_bid = gpu_env._root_body_id
    v_scale = max(L_span, 0.35)

    p_root = gpu_env.xpos[:, root_bid]
    R_root = quat_to_rotmat_gpu(gpu_env.xquat[:, root_bid])
    r6d = R_root[:, :, :2].reshape(N, 6)

    if gpu_env._has_freejoint:
        r0 = gpu_env._root_dof_adr
        v_root_w = gpu_env.qvel[:, r0 : r0 + 3]
        v_root_b = torch.clamp(torch.einsum("nij,ni->nj", R_root, v_root_w) / v_scale, -4.0, 4.0)
        w_root_b = torch.clamp(gpu_env.qvel[:, r0 + 3 : r0 + 6] * (25.0 * dt) / 4.0, -4.0, 4.0)
    else:
        v_root_b = torch.zeros((N, 3), dtype=torch.float32, device=dev)
        w_root_b = torch.zeros((N, 3), dtype=torch.float32, device=dev)

    q_j = gpu_env.qpos[:, gpu_env._j_qpos_adrs]
    qd_j = torch.clamp(gpu_env.qvel[:, gpu_env._j_dof_adrs] / 7.5, -2.5, 2.5)
    span = torch.clamp(gpu_env._jnt_high - gpu_env._jnt_low, min=1e-6)
    j_pos_norm = torch.clamp(2.0 * (q_j - gpu_env._jnt_low) / span - 1.0, -1.5, 1.5)

    raw_touch = torch.clamp(gpu_env.sensordata[:, gpu_env._touch_idx], min=0.0)
    tact_gate = torch.tanh(raw_touch / 5.0)
    tact_load = torch.log1p(raw_touch) / 5.0

    geom_xpos_all = wp.to_torch(gpu_env.mjw_data.geom_xpos)
    cur_g_pts_w = geom_xpos_all[:, phys_gids_gpu, :]  # (N, G, 3)
    g_rel_b_3d = torch.einsum("nij,ngi->ngj", R_root, cur_g_pts_w - p_root.unsqueeze(1)) / L_span
    g_rel_b = torch.clamp(g_rel_b_3d.reshape(N, 3 * G), -2.5, 2.5)

    ar_n = torch.arange(N, dtype=torch.long, device=dev)
    part_w = cur_g_pts_w[ar_n, cmd_g_local, :]
    prev_part_w = prev_g_pts_w[ar_n, cmd_g_local, :]
    part_vel_w = (part_w - prev_part_w) / dt
    active_spd = torch.linalg.norm(part_vel_w, dim=-1)

    part_rel_b = torch.clamp(g_rel_b_3d[ar_n, cmd_g_local, :], -2.5, 2.5)
    part_vel_b = torch.clamp(torch.einsum("nij,ni->nj", R_root, part_vel_w) / v_scale, -4.0, 4.0)
    g_onehot = F.one_hot(cmd_g_local, num_classes=G).float()

    err_w = target_xyz - part_w
    dist = torch.linalg.norm(err_w, dim=-1)
    err_b = torch.einsum("nij,ni->nj", R_root, err_w)
    err_coarse_b = torch.clamp(err_b / L_span, -3.5, 3.5)
    err_fine_b = torch.clamp(err_b / pos_tol, -3.0, 3.0)
    err_dir_b = err_b / (dist.unsqueeze(-1) + 0.04)
    tgt_root_b = torch.clamp(torch.einsum("nij,ni->nj", R_root, target_xyz - p_root) / L_span, -3.5, 3.5)

    obs = torch.cat(
        [
            torch.clamp(p_root / L_span, -4.0, 4.0),
            r6d,
            v_root_b,
            w_root_b,
            j_pos_norm,
            qd_j,
            gpu_env.smoothed_action,
            tact_gate,
            tact_load,
            g_rel_b,
            g_onehot,
            part_rel_b,
            part_vel_b,
            err_coarse_b,
            err_fine_b,
            err_dir_b,
            tgt_root_b,
            torch.clamp(dist.unsqueeze(-1) / L_span, 0.0, 5.0),
            torch.exp(-dist.unsqueeze(-1) / pos_tol),
        ],
        dim=-1,
    )
    obs = torch.nan_to_num(obs, nan=0.0, posinf=4.0, neginf=-4.0)
    return obs, cur_g_pts_w.clone(), active_spd, dist


def build_se3_multigeom_obs_cpu(
    env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    phys_gids: list[int],
    prev_g_pts_w: np.ndarray,  # (G, 3)
    cmd_g_local: int,
    target_xyz: np.ndarray,
    L_span: float,
    pos_tol: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Exact `fp64` CPU twin of `build_se3_multigeom_obs_gpu` -> `(obs, cur_g_pts_w, active_spd, dist)`."""
    G = len(phys_gids)
    root_bid = gpu_ref._root_body_id
    v_scale = max(L_span, 0.35)

    p_root = env.data.xpos[root_bid].astype(np.float32)
    R_root = quat_to_rotmat_cpu(env.data.xquat[root_bid].astype(np.float32))
    r6d = R_root[:, :2].reshape(6)

    if gpu_ref._has_freejoint:
        r0 = gpu_ref._root_dof_adr
        v_root_w = env.data.qvel[r0 : r0 + 3].astype(np.float32)
        v_root_b = np.clip((R_root.T @ v_root_w) / v_scale, -4.0, 4.0)
        w_root_b = np.clip(env.data.qvel[r0 + 3 : r0 + 6].astype(np.float32) * (25.0 * dt) / 4.0, -4.0, 4.0)
    else:
        v_root_b = np.zeros(3, dtype=np.float32)
        w_root_b = np.zeros(3, dtype=np.float32)

    j_qadrs = gpu_ref._j_qpos_adrs.detach().cpu().numpy()
    j_dadrs = gpu_ref._j_dof_adrs.detach().cpu().numpy()
    q_j = env.data.qpos[j_qadrs].astype(np.float32)
    qd_j = np.clip(env.data.qvel[j_dadrs].astype(np.float32) / 7.5, -2.5, 2.5)
    lo = gpu_ref._jnt_low.detach().cpu().numpy()
    hi = gpu_ref._jnt_high.detach().cpu().numpy()
    j_pos_norm = np.clip(2.0 * (q_j - lo) / np.maximum(hi - lo, 1e-6) - 1.0, -1.5, 1.5)

    t_idx = gpu_ref._touch_idx.detach().cpu().numpy()
    raw_touch = np.maximum(env.data.sensordata[t_idx].astype(np.float32), 0.0)
    tact_gate = np.tanh(raw_touch / 5.0)
    tact_load = np.log1p(raw_touch) / 5.0

    cur_g_pts_w = env.data.geom_xpos[phys_gids].astype(np.float32).copy()
    g_rel_b_3d = ((cur_g_pts_w - p_root[None, :]) @ R_root) / L_span
    g_rel_b = np.clip(g_rel_b_3d.reshape(3 * G), -2.5, 2.5)

    part_w = cur_g_pts_w[cmd_g_local]
    part_vel_w = (part_w - prev_g_pts_w[cmd_g_local]) / dt
    active_spd = float(np.linalg.norm(part_vel_w))

    part_rel_b = np.clip(g_rel_b_3d[cmd_g_local], -2.5, 2.5)
    part_vel_b = np.clip((R_root.T @ part_vel_w) / v_scale, -4.0, 4.0)
    g_onehot = np.zeros(G, dtype=np.float32)
    g_onehot[cmd_g_local] = 1.0

    tgt = np.asarray(target_xyz, dtype=np.float32)
    err_w = tgt - part_w
    dist = float(np.linalg.norm(err_w))
    err_b = R_root.T @ err_w
    err_coarse_b = np.clip(err_b / L_span, -3.5, 3.5)
    err_fine_b = np.clip(err_b / pos_tol, -3.0, 3.0)
    err_dir_b = err_b / (dist + 0.04)
    tgt_root_b = np.clip((R_root.T @ (tgt - p_root)) / L_span, -3.5, 3.5)

    obs = np.concatenate(
        [
            np.clip(p_root / L_span, -4.0, 4.0),
            r6d,
            v_root_b,
            w_root_b,
            j_pos_norm,
            qd_j,
            env._smoothed_action.astype(np.float32),
            tact_gate,
            tact_load,
            g_rel_b,
            g_onehot,
            part_rel_b,
            part_vel_b,
            err_coarse_b,
            err_fine_b,
            err_dir_b,
            tgt_root_b,
            np.array([min(dist / L_span, 5.0)], dtype=np.float32),
            np.array([math.exp(-dist / pos_tol)], dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    obs = np.nan_to_num(obs, nan=0.0, posinf=4.0, neginf=-4.0)
    return obs, cur_g_pts_w, active_spd, dist


class SE3MultiGeomActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.15))

    def set_obs_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(torch.clamp(std, min=1e-2))

    def norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std, -8.0, 8.0)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor(self.norm_obs(obs)), -1.0, 1.0)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm_obs(obs)).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, raw_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm_obs(obs)
        mean = torch.clamp(self.actor(x), -1.35, 1.35)
        std = torch.exp(torch.clamp(self.log_std, -3.0, -0.35)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if raw_action is None:
            raw_action = dist.sample()
        return raw_action, dist.log_prob(raw_action).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic(x).squeeze(-1)

    def demo_log_prob(self, obs: torch.Tensor, demo_act: torch.Tensor) -> torch.Tensor:
        x = self.norm_obs(obs)
        mean = torch.clamp(self.actor(x), -1.35, 1.35)
        std = torch.exp(torch.clamp(self.log_std, -3.0, -0.35)).expand_as(mean)
        return torch.distributions.Normal(mean, std).log_prob(demo_act).sum(dim=-1)


def compute_multigeom_step_reward_gpu(
    dist_next: torch.Tensor,
    prev_dist: torch.Tensor,
    part_spd: torch.Tensor,
    qvel_rms: torch.Tensor,
    hold_streak: torch.Tensor,
    act_clamped: torch.Tensor,
    prev_act: torch.Tensor,
    bad_mask: torch.Tensor,
    L_span: float,
    pos_tol: float,
    hold_milestone_req: int = 20,
) -> torch.Tensor:
    """100% coordinate-axis-free 3D reward with strict whole-body calm hold inside `pos_tol`."""
    prog = torch.clamp(prev_dist - dist_next, -0.15, 0.15)
    in_tol = (~bad_mask) & (dist_next <= pos_tol)
    in_calm = in_tol & (part_spd <= V_CALM_STRICT) & (qvel_rms <= QVEL_CALM_STRICT)
    hit_milestone = in_calm & (hold_streak == hold_milestone_req)
    act_rate = torch.mean((act_clamped - prev_act) ** 2, dim=-1)

    r = (
        -0.75 * (dist_next / L_span)
        + 1.30 * torch.exp(-dist_next / (0.22 * L_span))
        + 1.75 * torch.exp(-dist_next / pos_tol)
        + 4.60 * (prog / L_span)
        + 1.15 * in_tol.float()
        + 3.35 * in_calm.float()
        + 10.0 * hit_milestone.float()
        - 0.030 * part_spd * in_tol.float()
        - 0.045 * qvel_rms * in_tol.float()
        - 0.006 * act_rate
    )
    return torch.where(bad_mask, torch.full_like(r, -6.0), r)


# ======================================================================
# 5. Exact fp64 CPU Evaluators (Stage-1 Hold Survival, Node0->MultiGeom, & 0-TP Chains)
# ======================================================================

def sync_cpu_state(cpu_env: BlindRobotEnv, q: np.ndarray, v: np.ndarray, a: np.ndarray) -> None:
    cpu_env.data.xfrc_applied[:] = 0.0
    cpu_env.data.qpos[:] = q.astype(np.float64)
    cpu_env.data.qvel[:] = v.astype(np.float64)
    cpu_env._smoothed_action[:] = a.astype(np.float64)
    ctrl_v = cpu_env._ctrl_low + 0.5 * (cpu_env._smoothed_action + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
    for ia, an in enumerate(cpu_env._act_names):
        cpu_env.data.actuator(an).ctrl = ctrl_v[ia]
    mujoco.mj_forward(cpu_env.model, cpu_env.data)


@torch.no_grad()
def eval_stage1_holds_gpu_fast(
    policy: SE3MultiGeomActorCritic,
    gpu_env: UniversalMjWarpEnv,
    phys_gids_gpu: torch.Tensor,
    hold_q_t: torch.Tensor,    # (M_h, nq)
    hold_v_t: torch.Tensor,    # (M_h, nv)
    hold_a_t: torch.Tensor,    # (M_h, A)
    hold_g_t: torch.Tensor,    # (M_h,)
    hold_tgt_t: torch.Tensor,  # (M_h, 3)
    L_span: float,
    pos_tol: float,
    dt: float,
    eval_ticks: int = 75,      # 3.00 s survival!
    req_calm_ticks: int = 50,  # >= 2.00 s continuous strict calm hold!
) -> dict[str, Any]:
    """Evaluate deterministic Stage-1 survival across all `M_h` discovered Hang holds simultaneously on GPU."""
    dev = gpu_env.device
    N = gpu_env.num_envs
    M_h = int(hold_q_t.shape[0])
    assert M_h <= N
    sqrt_nv = math.sqrt(float(max(gpu_env.model.nv, 1)))

    q_f = hold_q_t[0:1].expand(N, -1).clone()
    v_f = hold_v_t[0:1].expand(N, -1).clone()
    a_f = hold_a_t[0:1].expand(N, -1).clone()
    g_f = torch.zeros(N, dtype=torch.long, device=dev)
    t_f = torch.zeros((N, 3), dtype=torch.float32, device=dev)

    q_f[:M_h], v_f[:M_h], a_f[:M_h] = hold_q_t, hold_v_t, hold_a_t
    g_f[:M_h], t_f[:M_h] = hold_g_t, hold_tgt_t
    gpu_env.branch_from_snapshots(torch.arange(N, device=dev), q_f, v_f, a_f)

    prev_g = wp.to_torch(gpu_env.mjw_data.geom_xpos)[:, phys_gids_gpu, :].clone()
    obs, prev_g, _, _ = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, prev_g, g_f, t_f, L_span, pos_tol, dt)

    streak = torch.zeros(M_h, dtype=torch.long, device=dev)
    max_streak = torch.zeros(M_h, dtype=torch.long, device=dev)
    last_d = torch.zeros(M_h, dtype=torch.float32, device=dev)

    for _ in range(eval_ticks):
        act = policy.act_deterministic(obs)
        _, _, bad = gpu_env.step(act, motor_noise_override=0.0, apply_sensor_noise=False)
        obs, prev_g, spd, dist = build_se3_multigeom_obs_gpu(gpu_env, phys_gids_gpu, prev_g, g_f, t_f, L_span, pos_tol, dt)
        qv_rms = torch.linalg.norm(torch.nan_to_num(gpu_env.qvel[:M_h], nan=99.0), dim=-1) / sqrt_nv
        ok = (~bad[:M_h]) & (dist[:M_h] <= pos_tol) & (spd[:M_h] <= V_CALM_STRICT) & (qv_rms <= QVEL_CALM_STRICT)
        streak = torch.where(ok, streak + 1, torch.zeros_like(streak))
        max_streak = torch.maximum(max_streak, streak)
        last_d = dist[:M_h]

    # Must BOTH achieve >= req_calm_ticks AND STILL be calmly holding at the very end of the 3.0s window!
    survived = (max_streak >= req_calm_ticks) & (streak >= 20)
    return {
        "n_survived": int(survived.sum().item()),
        "n_total": M_h,
        "survival_rate": round(float(survived.float().mean().item()), 4),
        "survived_mask": survived,
        "median_final_err_cm": round(float(torch.median(last_d).item() * 100.0), 2),
    }


@torch.no_grad()
def eval_tasks_from_node0_cpu(
    policy: SE3MultiGeomActorCritic,
    cpu_env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    phys_gids: list[int],
    q_home: np.ndarray,
    v_home: np.ndarray,
    a_home: np.ndarray,
    tasks: list[dict[str, Any]],
    L_span: float,
    pos_tol: float,
    dt: float,
    max_ticks: int = 190,
    hold_req: int = 25,  # 1.00 s strict whole-body calm hold on fp64 CPU!
    record_max_clips: int = 0,
) -> dict[str, Any]:
    """Evaluate closed-loop policy from `Node 0` across general `(g_local, target_xyz)` tasks on `fp64` CPU (`F_ext === 0`)."""
    dev = next(policy.parameters()).device
    sqrt_nv = math.sqrt(float(max(cpu_env.model.nv, 1)))
    results: list[dict[str, Any]] = []
    clips: list[dict[str, Any]] = []

    for idx, tk in enumerate(tasks):
        gl = int(tk["g_local"])
        gname = str(tk["g_name"])
        tgt = np.asarray(tk["target_xyz"], dtype=np.float32)
        cpu_env.reset(seed=0)
        sync_cpu_state(cpu_env, q_home, v_home, a_home)
        prev_g = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()
        obs_c, prev_g, _, d0 = build_se3_multigeom_obs_cpu(cpu_env, gpu_ref, phys_gids, prev_g, gl, tgt, L_span, pos_tol, dt)

        rec_this = len(clips) < record_max_clips
        q_hist = [cpu_env.data.qpos.astype(np.float32).copy()] if rec_this else []
        pt_hist = [prev_g[gl].copy()] if rec_this else []

        streak = 0
        solved = False
        solve_time_s: float | None = None
        min_err = d0

        for t in range(max_ticks):
            assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
            u = policy.act_deterministic(torch.as_tensor(obs_c, dtype=torch.float32, device=dev).unsqueeze(0))[0].cpu().numpy()
            cpu_env.step(u.astype(np.float64))
            if not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel))):
                break

            obs_c, prev_g, spd_now, d_now = build_se3_multigeom_obs_cpu(
                cpu_env, gpu_ref, phys_gids, prev_g, gl, tgt, L_span, pos_tol, dt
            )
            qv_rms = float(np.linalg.norm(cpu_env.data.qvel) / sqrt_nv)
            min_err = min(min_err, d_now)

            if rec_this:
                q_hist.append(cpu_env.data.qpos.astype(np.float32).copy())
                pt_hist.append(prev_g[gl].copy())

            if d_now <= pos_tol and spd_now <= V_CALM_STRICT and qv_rms <= QVEL_CALM_STRICT:
                streak += 1
                if streak >= hold_req and not solved:
                    solved = True
                    solve_time_s = round((t + 1) * dt, 2)
                    if not rec_this:
                        break
                if solved and streak >= hold_req + 12:
                    break
            else:
                streak = 0

        results.append({
            "task_id": int(tk.get("task_id", idx)),
            "g_local": gl,
            "g_name": gname,
            "target_xyz": [round(float(x), 4) for x in tgt],
            "elev_m": float(tk.get("elev_along_n0_m", tgt[2])),
            "solved": solved,
            "time_s": solve_time_s,
            "min_err_cm": round(min_err * 100.0, 2),
        })
        if rec_this and len(q_hist) > 2:
            clips.append({
                "qpos": np.asarray(q_hist, dtype=np.float32),
                "pt": np.asarray(pt_hist, dtype=np.float32),
                "tgt": np.repeat(tgt[None, :], len(q_hist), axis=0),
                "g_name": gname,
                "elev_m": float(tk.get("elev_along_n0_m", tgt[2])),
                "solved": solved,
                "time_s": solve_time_s,
                "min_err_cm": round(min_err * 100.0, 2),
            })

    n_sol = sum(1 for r in results if r["solved"])
    n_tot = max(len(results), 1)
    by_geom: dict[str, dict[str, Any]] = {}
    for r in results:
        gn = r["g_name"]
        st = by_geom.setdefault(gn, {"solved": 0, "total": 0})
        st["total"] += 1
        st["solved"] += int(r["solved"])
    for st in by_geom.values():
        st["rate"] = round(st["solved"] / max(st["total"], 1), 3)

    return {
        "n_solved": n_sol,
        "n_total": len(results),
        "hold_rate": round(n_sol / n_tot, 4),
        "median_min_err_cm": round(float(np.median([r["min_err_cm"] for r in results])) if results else 99.0, 2),
        "by_geom": by_geom,
        "per_task": results,
        "clips": clips,
    }


@torch.no_grad()
def eval_continuous_multihop_chain_cpu(
    policy: SE3MultiGeomActorCritic,
    cpu_env: BlindRobotEnv,
    gpu_ref: UniversalMjWarpEnv,
    phys_gids: list[int],
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    waypoints: list[dict[str, Any]],  # [{"g_local": int, "g_name": str, "target_xyz": np.ndarray}, ...]
    L_span: float,
    pos_tol: float,
    dt: float,
    ticks_per_hop: int = 150,
    hold_req: int = 20,
) -> dict[str, Any]:
    """Run one zero-teleport continuous life switching across diverse `(body_geom, target_xyz)` goals on `fp64` CPU."""
    dev = next(policy.parameters()).device
    sqrt_nv = math.sqrt(float(max(cpu_env.model.nv, 1)))
    cpu_env.reset(seed=0)
    sync_cpu_state(cpu_env, q_start, v_start, a_start)
    prev_g = cpu_env.data.geom_xpos[phys_gids].astype(np.float32).copy()

    hop_idx = 0
    wp0 = waypoints[0]
    cur_gl = int(wp0["g_local"])
    cur_tgt = np.asarray(wp0["target_xyz"], dtype=np.float32)
    obs_c, prev_g, _, _ = build_se3_multigeom_obs_cpu(cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt)

    q_hist = [cpu_env.data.qpos.astype(np.float32).copy()]
    pt_hist = [prev_g[cur_gl].copy()]
    tgt_hist = [cur_tgt.copy()]

    streak = 0
    hop_ticks = 0
    hops_solved = 0
    hold_body_heights: list[float] = []

    for _ in range(ticks_per_hop * len(waypoints)):
        assert float(np.max(np.abs(cpu_env.data.xfrc_applied))) == 0.0
        u = policy.act_deterministic(torch.as_tensor(obs_c, dtype=torch.float32, device=dev).unsqueeze(0))[0].cpu().numpy()
        cpu_env.step(u.astype(np.float64))
        hop_ticks += 1
        if not (np.all(np.isfinite(cpu_env.data.qpos)) and np.all(np.isfinite(cpu_env.data.qvel))):
            break

        obs_c, prev_g, spd_now, d_now = build_se3_multigeom_obs_cpu(
            cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt
        )
        qv_rms = float(np.linalg.norm(cpu_env.data.qvel) / sqrt_nv)
        q_hist.append(cpu_env.data.qpos.astype(np.float32).copy())
        pt_hist.append(prev_g[cur_gl].copy())
        tgt_hist.append(cur_tgt.copy())

        if d_now <= pos_tol and spd_now <= V_CALM_STRICT and qv_rms <= QVEL_CALM_STRICT:
            streak += 1
            if streak >= hold_req:
                hops_solved += 1
                hold_body_heights.append(float(np.mean(prev_g[:, 2])))
                hop_idx += 1
                if hop_idx >= len(waypoints):
                    break
                cur_gl = int(waypoints[hop_idx]["g_local"])
                cur_tgt = np.asarray(waypoints[hop_idx]["target_xyz"], dtype=np.float32)
                streak = 0
                hop_ticks = 0
                obs_c, _, _, _ = build_se3_multigeom_obs_cpu(
                    cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt
                )
        else:
            streak = 0
            if hop_ticks >= ticks_per_hop:
                hop_idx += 1
                if hop_idx >= len(waypoints):
                    break
                cur_gl = int(waypoints[hop_idx]["g_local"])
                cur_tgt = np.asarray(waypoints[hop_idx]["target_xyz"], dtype=np.float32)
                streak = 0
                hop_ticks = 0
                obs_c, _, _, _ = build_se3_multigeom_obs_cpu(
                    cpu_env, gpu_ref, phys_gids, prev_g, cur_gl, cur_tgt, L_span, pos_tol, dt
                )

    return {
        "qpos": np.asarray(q_hist, dtype=np.float32),
        "pt": np.asarray(pt_hist, dtype=np.float32),
        "tgt": np.asarray(tgt_hist, dtype=np.float32),
        "hops_solved": hops_solved,
        "hops_total": len(waypoints),
        "mean_hold_body_z_m": round(float(np.mean(hold_body_heights)) if hold_body_heights else 0.0, 3),
    }


def save_playable_bundle_atomic(out_path: Path, robot: str, entries: list[dict[str, Any]]) -> None:
    if not entries:
        return
    arrays: dict[str, Any] = {"robot": np.array(robot)}
    meta = []
    n_tot = len(entries)
    for idx, c in enumerate(entries):
        kq, kt, kp = f"qpos_{idx:03d}", f"tgt_{idx:03d}", f"pt_{idx:03d}"
        arrays[kq] = c["qpos"].astype(np.float32)
        arrays[kt] = c["tgt"].astype(np.float32)
        arrays[kp] = c["pt"].astype(np.float32)
        meta.append({
            "id": idx,
            "key": kq,
            "target_key": kt,
            "pt_key": kp,
            "category": c["category"],
            "title": c["title"],
            "subtitle": c["subtitle"],
            "steps": int(c.get("steps", n_tot - idx)),
        })
    arrays["metadata_json"] = np.array(json.dumps(meta))
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_path)
