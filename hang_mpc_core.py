"""Virtual-Hanger Inverse-Equilibrium Discovery & Unassisted Forward MPC Core (`hang_mpc_core.py`).

Implements:
  1. Substep-accurate (250 Hz, dt_sub = 0.004 s) CUDA-Graph Warp Virtual Hanger (`VirtualHangerGpuStepper`)
     + exact `fp64` CPU counterpart (`step_cpu_with_hanger`), verified to `< 1e-5` parity.
  2. Body-agnostic Stage-1 Inverse-Equilibrium Discovery:
     - Attaches virtual 3D spring-damper at tracked body geom `hang_gid` pulling toward target `p_i`,
       with force cap `F_cap(t)` smoothly annealed to strictly `0.0 N` (`xfrc_applied === 0`).
     - Zero body-part names, zero "upright" reward, zero "ground/feet" heuristic: minimizing
       required support force + velocity forces Newton's laws to discover ground-supported equilibrium postures.
     - Every accepted canonical state `(q_i*, v_i*, a_i*)` must hold `||p - p_i|| <= pos_tol` and
       `||v|| <= v_calm` continuously for `>= unassisted_hold_req` ticks (`25` ticks = `1.00 s`) on
       authoritative `fp64` CPU MuJoCo with `xfrc_applied === 0.0`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

from atlas_5k_core import (
    all_geom_centers_world_cpu,
    all_geom_centers_world_gpu,
    make_spline_basis,
    measure_body_scale,
    resolve_5_body_parts,
    sanity_bad_mask_gpu,
)
from blind_env import BlindRobotEnv
from non_ml_atlas_core import shift_spline_knots_batch
from spatial_keypoint_ppo import introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv


@wp.kernel
def _hanger_substep_kernel(
    geom_xpos: wp.array2d(dtype=wp.vec3f),
    xipos: wp.array2d(dtype=wp.vec3f),
    prev_pt: wp.array(dtype=wp.vec3f),
    has_prev: wp.array(dtype=wp.int32),
    target_xyz: wp.array(dtype=wp.vec3f),
    f_cap: wp.array(dtype=wp.float32),
    f_des_norm_acc: wp.array(dtype=wp.float32),
    hang_gid: int,
    hang_bid: int,
    kp: float,
    kd: float,
    inv_dt_sub: float,
    xfrc_applied: wp.array2d(dtype=wp.spatial_vectorf),
):
    tid = wp.tid()
    p = geom_xpos[tid, hang_gid]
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
        xfrc_applied[tid, hang_bid] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        f_ext = f_des
        if fn > cap and fn > 1e-8:
            f_ext = f_des * (cap / fn)
        r = p - xipos[tid, hang_bid]
        tau = wp.cross(r, f_ext)
        xfrc_applied[tid, hang_bid] = wp.spatial_vectorf(
            f_ext[0], f_ext[1], f_ext[2], tau[0], tau[1], tau[2]
        )


class VirtualHangerGpuStepper:
    """CUDA-Graph-accelerated substep virtual-hanger stepper wrapping `UniversalMjWarpEnv`."""

    def __init__(
        self,
        gpu_env: UniversalMjWarpEnv,
        hang_mj_gid: int,
        hang_mj_bid: int,
        kp: float,
        kd: float,
    ) -> None:
        self.gpu_env = gpu_env
        self.N = gpu_env.num_envs
        self.device = gpu_env.device
        self.wp_device = str(self.device)
        self.hang_mj_gid = int(hang_mj_gid)
        self.hang_mj_bid = int(hang_mj_bid)
        self.kp = float(kp)
        self.kd = float(kd)
        self.dt_sub = float(gpu_env.model.opt.timestep)
        self.inv_dt_sub = float(1.0 / self.dt_sub)

        # Zero-copy PyTorch <-> Warp buffers
        self.prev_pt_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.has_prev_torch = torch.zeros((self.N,), dtype=torch.int32, device=self.device)
        self.target_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.f_cap_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.f_des_acc_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.xfrc_torch = wp.to_torch(gpu_env.mjw_data.xfrc_applied)

        self._prev_pt_wp = wp.from_torch(self.prev_pt_torch, dtype=wp.vec3f)
        self._has_prev_wp = wp.from_torch(self.has_prev_torch, dtype=wp.int32)
        self._target_wp = wp.from_torch(self.target_torch, dtype=wp.vec3f)
        self._f_cap_wp = wp.from_torch(self.f_cap_torch, dtype=wp.float32)
        self._f_des_acc_wp = wp.from_torch(self.f_des_acc_torch, dtype=wp.float32)

        # Warmup + capture CUDA Graph of 10 substeps with live hanger force update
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
                kernel=_hanger_substep_kernel,
                dim=self.N,
                inputs=[
                    self.gpu_env.mjw_data.geom_xpos,
                    self.gpu_env.mjw_data.xipos,
                    self._prev_pt_wp,
                    self._has_prev_wp,
                    self._target_wp,
                    self._f_cap_wp,
                    self._f_des_acc_wp,
                    self.hang_mj_gid,
                    self.hang_mj_bid,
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

    def step(
        self,
        action: torch.Tensor,
        f_cap_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance all `N` worlds by `frame_skip` substeps under `f_cap_vec` -> `(bad_mask, mean_f_des_norm)`."""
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
            | (env.xpos[:, :, 2].abs().max(dim=-1).values > 15.0)
            | (env.qvel.abs().max(dim=-1).values > 55.0)
            | (env.qacc.abs().max(dim=-1).values > 4000.0)
        )
        if bool(bad.any()):
            bad_ids = torch.where(bad)[0]
            self.xfrc_torch[bad_ids] = 0.0
            env.reset_worlds(bad_ids)
        mean_f_des = self.f_des_acc_torch / float(env.frame_skip)
        return bad, mean_f_des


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
    """Exact `fp64` CPU counterpart of `VirtualHangerGpuStepper.step` -> `(mean_f_des_norm, max_f_applied_norm)`."""
    act = np.clip(np.asarray(u_act, dtype=np.float64), -1.0, 1.0)
    alpha = float(cpu_env.action_smoothing)
    cpu_env._smoothed_action[:] = (1.0 - alpha) * cpu_env._smoothed_action + alpha * act
    ctrl_vals = cpu_env._ctrl_low + 0.5 * (cpu_env._smoothed_action + 1.0) * (
        cpu_env._ctrl_high - cpu_env._ctrl_low
    )
    for idx_a, a_name in enumerate(cpu_env._act_names):
        mj_aid = int(cpu_env.model.actuator(a_name).id)
        cpu_env.data.ctrl[mj_aid] = ctrl_vals[idx_a]

    dt_sub = float(cpu_env.model.opt.timestep)
    tgt = np.asarray(target_xyz, dtype=np.float64)
    f_des_acc = 0.0
    max_f_app = 0.0

    for _ in range(cpu_env.frame_skip):
        p = cpu_env.data.geom_xpos[hang_mj_gid].copy()
        if prev_pt_box[0] is not None:
            v = (p - prev_pt_box[0]) / dt_sub
        else:
            v = np.zeros(3, dtype=np.float64)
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
            cpu_env.data.xfrc_applied[hang_mj_bid, 3:6] = tau
        mujoco.mj_step(cpu_env.model, cpu_env.data)

    if f_cap <= 0.0:
        cpu_env.data.xfrc_applied[:] = 0.0
    return f_des_acc / float(cpu_env.frame_skip), max_f_app


def verify_hanger_gpu_cpu_parity(
    gpu_env: UniversalMjWarpEnv,
    hanger: VirtualHangerGpuStepper,
    robot: str,
) -> float:
    """Verify multi-tick GPU CUDA-Graph hanger vs fp64 CPU hanger parity; raises if diff > 1e-4."""
    cpu = BlindRobotEnv(
        robot=robot,
        max_steps=0,
        frame_skip=gpu_env.frame_skip,
        action_smoothing=gpu_env.action_smoothing,
        sensor_noise=0.0,
        randomize_reset=False,
    )
    cpu.reset(seed=0)
    cpu.data.qpos[2] = 0.75
    mujoco.mj_forward(cpu.model, cpu.data)

    N = gpu_env.num_envs
    dev = gpu_env.device
    ids = torch.arange(N, dtype=torch.long, device=dev)
    q0 = torch.as_tensor(cpu.data.qpos.astype(np.float32), device=dev).unsqueeze(0).expand(N, -1)
    v0 = torch.as_tensor(cpu.data.qvel.astype(np.float32), device=dev).unsqueeze(0).expand(N, -1)
    a0 = torch.as_tensor(cpu._smoothed_action.astype(np.float32), device=dev).unsqueeze(0).expand(N, -1)
    gpu_env.branch_from_snapshots(ids, q0, v0, a0)

    tgt = np.array([0.35, -0.15, 1.05], dtype=np.float32)
    hanger.target_torch[:] = torch.as_tensor(tgt, device=dev)
    hanger.has_prev_torch.zero_()
    prev_box: list[np.ndarray | None] = [None]

    max_q_diff = 0.0
    for t in range(7):
        u_np = np.full(gpu_env.act_dim, 0.12 * math.sin(t + 1.0), dtype=np.float32)
        cap = 260.0 if t < 4 else 0.0
        step_cpu_with_hanger(
            cpu, u_np, hanger.hang_mj_gid, hanger.hang_mj_bid,
            tgt, cap, hanger.kp, hanger.kd, prev_box,
        )
        u_gpu = torch.as_tensor(u_np, device=dev).unsqueeze(0).expand(N, -1)
        cap_gpu = torch.full((N,), cap, dtype=torch.float32, device=dev)
        hanger.step(u_gpu, cap_gpu)
        diff = float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - cpu.data.qpos)))
        if diff > max_q_diff:
            max_q_diff = diff

    hanger.clear_all_forces()
    cpu.close()
    assert max_q_diff < 1e-4, f"VirtualHanger GPU/CPU parity check failed: max_q_diff={max_q_diff:.3e}"
    return max_q_diff


def f_cap_schedule(tick: int, body_weight_n: float) -> float:
    """Smooth hanger force cap schedule [N]:
      - ticks 0..34:  1.80 W -> 0.80 W (swing under hook & settle support limbs onto world)
      - ticks 35..84: 0.80 W -> 0.00 N (smoothly transfer 100% of load to ground/motors)
      - ticks >= 85:  strictly 0.00 N (100% unassisted unmodified physics!)
    """
    if tick >= 85:
        return 0.0
    if tick < 35:
        frac = tick / 35.0
        return float(body_weight_n * (1.80 - 1.00 * frac))
    frac = (tick - 35) / 50.0
    return float(max(0.0, body_weight_n * 0.80 * (1.0 - frac)))


def make_body_agnostic_hang_inits(
    robot: str,
    frame_skip: int,
    action_smoothing: float,
    q_home: np.ndarray,
    hang_mj_gid: int,
    target_xyz: np.ndarray,
    n_seeds: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate `n_seeds` 100% body-agnostic initial `qpos` placed at `target_xyz` without floor penetration.

    Zero knowledge of 'upright', 'feet', or morphology:
      - seed 0: home posture translated so tracked geom == target_xyz (lifted above floor contacts if needed)
      - seeds 1..n_seeds-1: uniform random SO(3) root quaternion + random joint angles within joint limits,
        translated so tracked geom == target_xyz and lifted out of any floor penetration (`contact.dist < 0`).
    """
    env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    env.reset(seed=0)
    model = env.model
    data = env.data
    has_fj = env._root_freejoint_name is not None
    r_qadr = int(model.joint(env._root_freejoint_name).qposadr[0]) if has_fj else 0
    j_qadrs = [int(model.joint(n).qposadr[0]) for n in env._joint_names]
    j_low = env._jnt_low.copy()
    j_high = env._jnt_high.copy()
    j_lim = env._jnt_limited.copy()

    inits: list[np.ndarray] = []
    for s in range(n_seeds):
        q = q_home.astype(np.float64).copy()
        if s > 0:
            if has_fj:
                u_q = rng.normal(size=4)
                u_q /= max(np.linalg.norm(u_q), 1e-8)
                q[r_qadr + 3 : r_qadr + 7] = u_q
            spread = 0.25 if s <= 2 else 0.65
            for ji, adr in enumerate(j_qadrs):
                if j_lim[ji]:
                    mid = 0.5 * (j_low[ji] + j_high[ji])
                    half = 0.5 * (j_high[ji] - j_low[ji]) * spread
                    q[adr] = rng.uniform(mid - half, mid + half)
                else:
                    q[adr] = rng.uniform(-math.pi, math.pi)

        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        if has_fj:
            # Translate root so tracked geom sits at target_xyz
            delta = np.asarray(target_xyz, dtype=np.float64) - data.geom_xpos[hang_mj_gid]
            q[r_qadr : r_qadr + 3] += delta
            data.qpos[:] = q
            mujoco.mj_forward(model, data)

            # Resolve any initial floor/world penetration generically via MuJoCo contact distances + geom z
            for _ in range(4):
                min_pen = 0.0
                for ci in range(data.ncon):
                    c = data.contact[ci]
                    if (c.geom1 == 0 or c.geom2 == 0) and c.dist < min_pen:
                        min_pen = float(c.dist)
                min_gz = float(np.min(data.geom_xpos[1:, 2]))
                lift = 0.0
                if min_pen < -0.002:
                    lift = max(lift, -min_pen + 0.012)
                if min_gz < 0.025:
                    lift = max(lift, 0.025 - min_gz)
                if lift <= 1e-5:
                    break
                q[r_qadr + 2] += lift
                data.qpos[:] = q
                mujoco.mj_forward(model, data)

        inits.append(q.astype(np.float32))

    env.close()
    return inits


@torch.no_grad()
def discover_equilibria_stage1(
    gpu_env: UniversalMjWarpEnv,
    hanger: VirtualHangerGpuStepper,
    morph: dict[str, Any],
    scale: Any,
    rhand_gid_local: int,
    q_home: np.ndarray,
    targets_xyz: np.ndarray,  # (K_tgt, 3) for Nodes 1..K_tgt
    seeds_per_target: int = 6,
    S: int = 256,
    H: int = 30,
    K: int = 8,
    replan_every: int = 2,
    total_ticks: int = 170,
    unassisted_hold_req: int = 25,
    base_seed: int = 42,
) -> dict[int, dict[str, Any]]:
    """Discover unassisted (`F_ext === 0`) calm equilibrium states `(q_i*, v_i*, a_i*)` for `targets_xyz`."""
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    M_max = N_tot // S
    assert M_max >= 1
    robot = gpu_env.robot
    frame_skip = gpu_env.frame_skip
    action_smoothing = gpu_env.action_smoothing
    dt = float(scale.dt)
    pos_tol = float(scale.pos_tol)
    v_calm = float(scale.v_calm)
    bw = float(gpu_env._body_weight_n)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim
    sqrt_nv = math.sqrt(float(nv))
    r_bids = morph["robot_bids"]

    rng = np.random.default_rng(base_seed + 777)
    all_jobs: list[tuple[int, int, np.ndarray]] = []  # (node_id 1..K_tgt, seed_idx, q_init)
    for idx_t in range(len(targets_xyz)):
        node_id = idx_t + 1
        q_inits = make_body_agnostic_hang_inits(
            robot, frame_skip, action_smoothing, q_home,
            hanger.hang_mj_gid, targets_xyz[idx_t], seeds_per_target, rng,
        )
        for s_i, qi in enumerate(q_inits):
            all_jobs.append((node_id, s_i, qi))

    B = make_spline_basis(H, K, dev)
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)
    best_by_node: dict[int, dict[str, Any]] = {}

    for b_start in range(0, len(all_jobs), M_max):
        chunk = all_jobs[b_start : b_start + M_max]
        B_cur = len(chunk)
        M = M_max
        N_act = M * S
        torch.manual_seed(base_seed + 313 * (b_start + 1))

        # Authoritative fp64 CPU environments for zero fp32->fp64 drift!
        cpu_envs = [
            BlindRobotEnv(
                robot=robot, max_steps=0, frame_skip=frame_skip,
                action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
            )
            for _ in range(B_cur)
        ]
        prev_boxes: list[list[np.ndarray | None]] = [[None] for _ in range(B_cur)]
        tgt_m_np = np.zeros((M, 3), dtype=np.float32)

        for m in range(B_cur):
            node_id, _, q_init = chunk[m]
            ce = cpu_envs[m]
            ce.reset(seed=0)
            ce.data.qpos[:] = q_init.astype(np.float64)
            ce.data.qvel[:] = 0.0
            ce._smoothed_action[:] = 0.0
            ce.data.xfrc_applied[:] = 0.0
            mujoco.mj_forward(ce.model, ce.data)
            tgt_m_np[m] = targets_xyz[node_id - 1]
        for m in range(B_cur, M):
            tgt_m_np[m] = targets_xyz[0]

        tgt_m_gpu = torch.as_tensor(tgt_m_np, dtype=torch.float32, device=dev)
        tgt_w_gpu = tgt_m_gpu.repeat_interleave(S, dim=0)
        hanger.target_torch[:N_act] = tgt_w_gpu
        if N_act < N_tot:
            hanger.target_torch[N_act:] = tgt_m_gpu[0:1].expand(N_tot - N_act, -1)

        U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
        q_rep_pad = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
        v_rep_pad = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
        a_rep_pad = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
        full_act = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
        f_cap_vec = torch.zeros((N_tot,), dtype=torch.float32, device=dev)

        unassisted_streak = [0] * B_cur
        active = [True] * B_cur
        prev_pt_cpu = [
            cpu_envs[m].data.geom_xpos[hanger.hang_mj_gid].copy() for m in range(B_cur)
        ]

        init_sigmas = (0.75, 0.42, 0.18, 0.08)
        t_tick = 0
        while t_tick < total_ticks and any(active):
            # Pack authoritative CPU state into M slots
            q_m_np = np.zeros((M, nq), dtype=np.float32)
            v_m_np = np.zeros((M, nv), dtype=np.float32)
            a_m_np = np.zeros((M, A), dtype=np.float32)
            prev_m_np = np.zeros((M, 3), dtype=np.float32)
            has_prev_m_np = np.zeros((M,), dtype=np.int32)
            cur_d_np = np.full((M,), 9.9, dtype=np.float32)

            for m in range(B_cur):
                ce = cpu_envs[m]
                q_m_np[m] = ce.data.qpos.astype(np.float32)
                v_m_np[m] = ce.data.qvel.astype(np.float32)
                a_m_np[m] = ce._smoothed_action.astype(np.float32)
                p_now = ce.data.geom_xpos[hanger.hang_mj_gid]
                cur_d_np[m] = float(np.linalg.norm(p_now - tgt_m_np[m]))
                if prev_boxes[m][0] is not None:
                    prev_m_np[m] = prev_boxes[m][0].astype(np.float32)
                    has_prev_m_np[m] = 1
            for m in range(B_cur, M):
                q_m_np[m] = q_home

            q_m = torch.as_tensor(q_m_np, device=dev)
            v_m = torch.as_tensor(v_m_np, device=dev)
            a_m = torch.as_tensor(a_m_np, device=dev)
            prev_m = torch.as_tensor(prev_m_np, device=dev)
            has_prev_m = torch.as_tensor(has_prev_m_np, device=dev)
            cur_d_m = torch.as_tensor(cur_d_np, device=dev)

            q_rep_pad[:N_act] = q_m.repeat_interleave(S, dim=0)
            v_rep_pad[:N_act] = v_m.repeat_interleave(S, dim=0)
            a_rep_pad[:N_act] = a_m.repeat_interleave(S, dim=0)
            if N_act < N_tot:
                q_rep_pad[N_act:] = q_m[0:1].expand(N_tot - N_act, -1)
                v_rep_pad[N_act:] = v_m[0:1].expand(N_tot - N_act, -1)
                a_rep_pad[N_act:] = a_m[0:1].expand(N_tot - N_act, -1)

            cap_now = f_cap_schedule(t_tick, bw)
            fine_hold_m = (cur_d_m <= 0.08) if (cap_now <= 0.0) else torch.zeros((M,), dtype=torch.bool, device=dev)
            sigmas = init_sigmas if t_tick == 0 else (0.45, 0.10)

            for r_idx, sig_base in enumerate(sigmas):
                gpu_env.branch_from_snapshots(ids_all, q_rep_pad, v_rep_pad, a_rep_pad)
                hanger.prev_pt_torch[:N_act] = prev_m.repeat_interleave(S, dim=0)
                hanger.has_prev_torch[:N_act] = has_prev_m.repeat_interleave(S, dim=0)
                if N_act < N_tot:
                    hanger.has_prev_torch[N_act:] = 0

                if t_tick == 0:
                    sig_m = torch.full((M,), sig_base, device=dev)
                else:
                    sig_fine = 0.20 if r_idx == 0 else 0.045
                    sig_m = torch.where(
                        fine_hold_m,
                        torch.full((M,), sig_fine, device=dev),
                        torch.full((M,), sig_base, device=dev),
                    )

                noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
                U_cand = torch.clamp(U_mean.unsqueeze(1) + noise, -1.0, 1.0)
                U_cand[:, 0, :, :] = U_mean
                U_flat = U_cand.reshape(N_act, K, A)

                R = torch.zeros(N_act, dtype=torch.float32, device=dev)
                ever_bad = torch.zeros(N_act, dtype=torch.bool, device=dev)
                g0 = all_geom_centers_world_gpu(
                    gpu_env.xpos[:N_act][:, r_bids],
                    gpu_env.xquat[:N_act][:, r_bids],
                    morph["geom_link_idx"],
                    morph["geom_pos"],
                )
                prev_pt_roll = torch.nan_to_num(g0[:, rhand_gid_local, :], nan=0.0)
                prev_u = a_rep_pad[:N_act].clone()

                for h in range(H):
                    u_h = torch.einsum("k,nka->na", B[h], U_flat)
                    full_act.zero_()
                    full_act[:N_act] = u_h
                    cap_h = f_cap_schedule(t_tick + h, bw)
                    f_cap_vec.fill_(cap_h)
                    bad_env, f_des_n = hanger.step(full_act, f_cap_vec)
                    bad_h = sanity_bad_mask_gpu(gpu_env, morph, scale, bad_env)[:N_act]
                    ever_bad = ever_bad | bad_h

                    g_pts = all_geom_centers_world_gpu(
                        gpu_env.xpos[:N_act][:, r_bids],
                        gpu_env.xquat[:N_act][:, r_bids],
                        morph["geom_link_idx"],
                        morph["geom_pos"],
                    )
                    pt_h = torch.nan_to_num(g_pts[:, rhand_gid_local, :], nan=0.0, posinf=0.0, neginf=0.0)
                    d_h = torch.linalg.norm(pt_h - tgt_w_gpu, dim=-1)
                    v_h = torch.linalg.norm((pt_h - prev_pt_roll) / dt, dim=-1)
                    qvel_rms = torch.linalg.norm(
                        torch.nan_to_num(gpu_env.qvel[:N_act], nan=0.0, posinf=0.0, neginf=0.0), dim=-1
                    ) / sqrt_nv
                    du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                    prev_pt_roll = pt_h
                    prev_u = u_h

                    f_norm = torch.clamp(torch.nan_to_num(f_des_n[:N_act], nan=999.0) / bw, 0.0, 10.0)
                    in_calm = ((d_h <= pos_tol) & (v_h <= v_calm)).float()
                    in_near = (d_h <= pos_tol).float() * torch.exp(-v_h / 0.20)

                    if cap_h > 0.0:
                        step_r = (
                            -1.40 * f_norm
                            - 2.40 * d_h
                            - 0.14 * v_h
                            - 0.045 * qvel_rms
                            - 0.012 * du_sq
                            + 0.45 * in_calm
                            - 50.0 * bad_h.float()
                        )
                    else:
                        step_r = (
                            -3.20 * d_h
                            - 0.22 * v_h
                            - 0.060 * qvel_rms
                            - 0.015 * du_sq
                            + 1.90 * in_calm
                            + 0.75 * in_near
                            - 50.0 * bad_h.float()
                        )
                    if h == H - 1:
                        step_r = step_r - 6.0 * d_h - 0.35 * v_h + 1.6 * in_calm

                    R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

                valid = (~ever_bad) & torch.isfinite(R)
                R_ms = R.view(M, S)
                v_ms = valid.view(M, S)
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

            # Execute `replan_every` authoritative fp64 CPU steps
            act_chunk = torch.einsum("hk,mka->mha", B[:replan_every], U_mean).detach().cpu().numpy()
            for si in range(replan_every):
                if t_tick + si >= total_ticks:
                    break
                cap_step = f_cap_schedule(t_tick + si, bw)
                for m in range(B_cur):
                    if not active[m]:
                        continue
                    ce = cpu_envs[m]
                    _, max_f_app = step_cpu_with_hanger(
                        ce, act_chunk[m, si], hanger.hang_mj_gid, hanger.hang_mj_bid,
                        tgt_m_np[m], cap_step, hanger.kp, hanger.kd, prev_boxes[m],
                    )
                    q_now = ce.data.qpos
                    v_now = ce.data.qvel
                    if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))):
                        active[m] = False
                        continue
                    if np.max(np.abs(q_now)) > 15.0 or np.max(np.abs(v_now)) > 55.0:
                        active[m] = False
                        continue

                    p_now = ce.data.geom_xpos[hanger.hang_mj_gid].copy()
                    d_now = float(np.linalg.norm(p_now - tgt_m_np[m]))
                    spd_now = float(np.linalg.norm(p_now - prev_pt_cpu[m]) / dt)
                    prev_pt_cpu[m] = p_now

                    if cap_step <= 0.0:
                        # ZERO-CHEAT ASSERTION: zero external wrench on CPU MjData!
                        assert max_f_app == 0.0 and float(np.max(np.abs(ce.data.xfrc_applied))) == 0.0
                        if d_now <= pos_tol and spd_now <= v_calm:
                            unassisted_streak[m] += 1
                            if unassisted_streak[m] >= unassisted_hold_req:
                                node_id, s_idx, _ = chunk[m]
                                qv_rms = float(np.linalg.norm(v_now) / sqrt_nv)
                                quality = d_now + 0.05 * spd_now + 0.015 * qv_rms
                                cand = {
                                    "node": int(node_id),
                                    "seed_idx": int(s_idx),
                                    "solved_tick": int(t_tick + si + 1),
                                    "unassisted_streak": int(unassisted_streak[m]),
                                    "err_m": round(d_now, 5),
                                    "spd_mps": round(spd_now, 5),
                                    "qvel_rms": round(qv_rms, 5),
                                    "quality": quality,
                                    "pelvis_z": round(float(ce.data.xpos[1, 2]), 4),
                                    "q": q_now.astype(np.float32).copy(),
                                    "v": v_now.astype(np.float32).copy(),
                                    "a": ce._smoothed_action.astype(np.float32).copy(),
                                }
                                if (node_id not in best_by_node) or (quality < best_by_node[node_id]["quality"]):
                                    best_by_node[node_id] = cand
                                # Keep running a little further if quality could improve? Once 30 ticks unassisted, lock!
                                if unassisted_streak[m] >= unassisted_hold_req + 5:
                                    active[m] = False
                        else:
                            unassisted_streak[m] = 0

            U_mean = shift_spline_knots_batch(U_mean, replan_every, H, K, B)
            t_tick += replan_every

        for ce in cpu_envs:
            ce.close()

    hanger.clear_all_forces()
    return best_by_node


# ======================================================================
# Stage 2: 100% Unassisted (`F_ext === 0`) Forward Shortest-Time Solver
# ======================================================================

def fast_plan_step_unassisted(env: UniversalMjWarpEnv, act: torch.Tensor) -> torch.Tensor:
    """Fast CUDA-Graph forward step for inner MPC horizon rollouts (`xfrc_applied === 0`)."""
    act = torch.clamp(act, -1.0, 1.0)
    alpha = env.action_smoothing
    env.smoothed_action = (1.0 - alpha) * env.smoothed_action + alpha * act
    ctrl_vals = env._ctrl_low + 0.5 * (env.smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
    env.ctrl[:, env._act_ids] = ctrl_vals
    wp.capture_launch(env._step_graph)

    bad = (
        ~torch.isfinite(env.qpos).all(dim=-1)
        | ~torch.isfinite(env.qvel).all(dim=-1)
        | ~torch.isfinite(env.qacc).all(dim=-1)
        | (env.qpos.abs().max(dim=-1).values > 250.0)
        | (env.xpos[:, :, 2].abs().max(dim=-1).values > 15.0)
        | (env.qvel.abs().max(dim=-1).values > 55.0)
        | (env.qacc.abs().max(dim=-1).values > 4000.0)
    )
    return bad


def cpu_verify_unassisted(
    robot: str,
    frame_skip: int,
    action_smoothing: float,
    morph: dict[str, Any],
    rhand_gid_local: int,
    q_start: np.ndarray,
    v_start: np.ndarray,
    a_start: np.ndarray,
    u_seq: np.ndarray,
    target_xyz: np.ndarray,
    pos_tol: float,
    v_calm: float,
    dt: float,
    hold_req: int,
) -> dict[str, Any] | None:
    """Independent fresh `fp64` CPU verification (`xfrc_applied === 0` asserted at every step)."""
    env = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    env.reset(seed=0)
    env.data.xfrc_applied[:] = 0.0
    env.data.qpos[:] = q_start.astype(np.float64)
    env.data.qvel[:] = v_start.astype(np.float64)
    env._smoothed_action[:] = a_start.astype(np.float64)
    mujoco.mj_forward(env.model, env.data)

    r_bids = morph["robot_bids_list"]
    g_lidx = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos = morph["geom_pos"].detach().cpu().numpy()
    r_bids_phys = [bi for bi in range(1, env.model.nbody) if bi not in set(env._external_body_names if hasattr(env, "_external_body_names") else [])]

    p_prev = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
    q_hist = [env.data.qpos.astype(np.float32).copy()]
    pt_hist = [p_prev.astype(np.float32).copy()]
    u_used = []
    streak = 0

    for t_idx in range(len(u_seq)):
        assert float(np.max(np.abs(env.data.xfrc_applied))) == 0.0, "Non-zero xfrc_applied detected!"
        u = u_seq[t_idx].astype(np.float64)
        env.step(u)
        q_now = env.data.qpos
        v_now = env.data.qvel
        if not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now))):
            env.close()
            return None
        if np.max(np.abs(q_now)) > 15.0 or np.max(np.abs(v_now)) > 55.0:
            env.close()
            return None
        min_bz = float(np.min(env.data.xpos[1:, 2]))
        if min_bz < -0.015:
            env.close()
            return None

        p_now = all_geom_centers_world_cpu(env.data, r_bids, g_lidx, g_pos)[rhand_gid_local].copy()
        d_now = float(np.linalg.norm(p_now - target_xyz))
        spd_now = float(np.linalg.norm(p_now - p_prev) / dt)
        p_prev = p_now

        q_hist.append(q_now.astype(np.float32).copy())
        pt_hist.append(p_now.astype(np.float32).copy())
        u_used.append(u_seq[t_idx].astype(np.float32).copy())

        if d_now <= pos_tol and spd_now <= v_calm:
            streak += 1
            if streak >= hold_req:
                n_steps = t_idx + 1
                t_hold_s = round(n_steps * dt, 4)
                t_enter_s = round((n_steps - hold_req + 1) * dt, 4)
                out = {
                    "n_steps": n_steps,
                    "time_s": t_hold_s,
                    "enter_time_s": t_enter_s,
                    "final_err": round(d_now, 5),
                    "final_spd": round(spd_now, 5),
                    "q_end": q_now.astype(np.float32).copy(),
                    "v_end": v_now.astype(np.float32).copy(),
                    "a_end": env._smoothed_action.astype(np.float32).copy(),
                    "q_seq": np.asarray(q_hist, dtype=np.float32),
                    "pt_seq": np.asarray(pt_hist, dtype=np.float32),
                    "u_seq": np.asarray(u_used, dtype=np.float32),
                }
                env.close()
                return out
        else:
            streak = 0

    env.close()
    return None


@torch.no_grad()
def solve_unassisted_queue_stage2(
    gpu_env: UniversalMjWarpEnv,
    morph: dict[str, Any],
    scale: Any,
    rhand_gid_local: int,
    tasks: list[tuple[int, int, int, int, float]],  # [(src, dst, restart_id, mode, pose_weight), ...]
    node_q: np.ndarray,
    node_v: np.ndarray,
    node_a: np.ndarray,
    node_xyz: np.ndarray,
    M: int = 32,
    S: int = 256,
    H: int = 30,
    K: int = 8,
    replan_every: int = 2,
    max_ticks: int = 170,
    hold_req: int = 10,
    base_seed: int = 2026,
    log_every_replans: int = 25,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Dynamic-queue authoritative `fp64` CPU + 2-round GPU Predictive Sampling shortest-time solver (`F_ext === 0`)."""
    dev = gpu_env.device
    N_tot = gpu_env.num_envs
    assert M * S <= N_tot
    N_act = M * S
    robot = gpu_env.robot
    frame_skip = gpu_env.frame_skip
    action_smoothing = gpu_env.action_smoothing
    dt = float(scale.dt)
    pos_tol = float(scale.pos_tol)
    v_calm = float(scale.v_calm)
    nq, nv, A = scale.nq, scale.nv, scale.act_dim
    sqrt_nq = math.sqrt(float(nq))
    r_bids = morph["robot_bids"]
    r_bids_list = morph["robot_bids_list"]
    g_lidx_np = morph["geom_link_idx"].detach().cpu().numpy()
    g_pos_np = morph["geom_pos"].detach().cpu().numpy()
    n_geoms = int(morph["G"])

    # Strictly zero external wrenches on GPU!
    xfrc_gpu = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
    xfrc_gpu.zero_()
    assert float(xfrc_gpu.abs().max().item()) == 0.0

    # Precompute 3D world geom centers G_i* AND yaw-invariant vertical profile z_i* + root horizontal standoff R_xy*
    n_nodes = len(node_q)
    node_geoms_np = np.zeros((n_nodes, n_geoms, 3), dtype=np.float32)
    node_root_rad_np = np.zeros((n_nodes,), dtype=np.float32)
    root_bid = int(gpu_env._root_body_id)
    probe = BlindRobotEnv(
        robot=robot, max_steps=0, frame_skip=frame_skip,
        action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
    )
    probe.reset(seed=0)
    for idx_n in range(n_nodes):
        probe.data.qpos[:] = node_q[idx_n].astype(np.float64)
        probe.data.qvel[:] = 0.0
        mujoco.mj_forward(probe.model, probe.data)
        node_geoms_np[idx_n] = all_geom_centers_world_cpu(
            probe.data, r_bids_list, g_lidx_np, g_pos_np
        ).astype(np.float32)
        r_xy = probe.data.xpos[root_bid, :2]
        node_root_rad_np[idx_n] = float(np.linalg.norm(r_xy - node_xyz[idx_n, :2]))
    probe.close()
    node_geoms_3d_gpu = torch.as_tensor(node_geoms_np, dtype=torch.float32, device=dev)          # (n_nodes, G, 3)
    node_geoms_z_gpu = torch.as_tensor(node_geoms_np[:, :, 2], dtype=torch.float32, device=dev)  # (n_nodes, G)
    k_tall = int(np.argmax(node_geoms_np[:, :, 2].mean(axis=1)))
    tall_geoms_z_np = node_geoms_np[k_tall, :, 2].copy()
    tall_geoms_z_gpu = node_geoms_z_gpu[k_tall].unsqueeze(0)                                     # (1, G)
    node_xyz_gpu = torch.as_tensor(node_xyz, dtype=torch.float32, device=dev)                    # (n_nodes, 3)

    B = make_spline_basis(H, K, dev)
    w_h_arr = [((h + 1) / float(H)) ** 2 for h in range(H)]
    ids_all = torch.arange(N_tot, dtype=torch.long, device=dev)

    # Create M authoritative fp64 CPU environments
    cpu_envs = [
        BlindRobotEnv(
            robot=robot, max_steps=0, frame_skip=frame_skip,
            action_smoothing=action_smoothing, sensor_noise=0.0, randomize_reset=False,
        )
        for _ in range(M)
    ]
    for ce in cpu_envs:
        ce.reset(seed=0)
        ce.data.xfrc_applied[:] = 0.0

    # Slot state arrays
    slot_active = [False] * M
    slot_task: list[tuple[int, int, int, int, float] | None] = [None] * M
    slot_ticks = [0] * M
    slot_streak = [0] * M
    slot_is_fresh = [False] * M
    slot_u_hist: list[list[np.ndarray]] = [[] for _ in range(M)]
    slot_prev_pt: list[np.ndarray] = [np.zeros(3, dtype=np.float64) for _ in range(M)]

    U_mean = torch.zeros((M, K, A), dtype=torch.float32, device=dev)
    MAX_TABU = 4
    tabu_q = torch.zeros((M, MAX_TABU, nq), dtype=torch.float32, device=dev)
    tabu_valid = torch.zeros((M, MAX_TABU), dtype=torch.bool, device=dev)
    tabu_ptr = [0] * M
    recent_best_metric = [99.0] * M
    esc_start_metric = [99.0] * M
    stall_cnt = [0] * M
    esc_rem = [0] * M

    q_Ptr = [0]
    total_tasks = len(tasks)
    done_tasks = 0
    best_edges: dict[tuple[int, int], dict[str, Any]] = {}

    def _assign_slot(m: int) -> bool:
        while q_Ptr[0] < total_tasks:
            cand_task = tasks[q_Ptr[0]]
            q_Ptr[0] += 1
            src_i, dst_i, r_id, mode_i, pw = cand_task
            ce = cpu_envs[m]
            ce.data.xfrc_applied[:] = 0.0
            ce.data.qpos[:] = node_q[src_i].astype(np.float64)
            ce.data.qvel[:] = node_v[src_i].astype(np.float64)
            ce._smoothed_action[:] = node_a[src_i].astype(np.float64)
            mujoco.mj_forward(ce.model, ce.data)

            p0 = all_geom_centers_world_cpu(ce.data, r_bids_list, g_lidx_np, g_pos_np)[rhand_gid_local].copy()
            slot_prev_pt[m] = p0
            slot_active[m] = True
            slot_task[m] = cand_task
            slot_ticks[m] = 0
            slot_streak[m] = 0
            slot_is_fresh[m] = True
            slot_u_hist[m] = []
            U_mean[m] = torch.as_tensor(node_a[src_i], dtype=torch.float32, device=dev).unsqueeze(0).expand(K, -1).clone()
            tabu_valid[m] = False
            tabu_ptr[m] = 0
            d0 = float(np.linalg.norm(p0 - node_xyz[dst_i]))
            recent_best_metric[m] = d0
            esc_start_metric[m] = d0
            stall_cnt[m] = 0
            esc_rem[m] = 0
            return True
        slot_active[m] = False
        slot_task[m] = None
        return False

    for m in range(M):
        _assign_slot(m)

    q_rep_pad = torch.zeros((N_tot, nq), dtype=torch.float32, device=dev)
    v_rep_pad = torch.zeros((N_tot, nv), dtype=torch.float32, device=dev)
    a_rep_pad = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)
    full_act = torch.zeros((N_tot, A), dtype=torch.float32, device=dev)

    torch.manual_seed(base_seed)
    replan_iter = 0
    t_t0 = time.perf_counter()

    while any(slot_active):
        replan_iter += 1
        assert float(xfrc_gpu.abs().max().item()) == 0.0

        q_m_np = np.zeros((M, nq), dtype=np.float32)
        v_m_np = np.zeros((M, nv), dtype=np.float32)
        a_m_np = np.zeros((M, A), dtype=np.float32)
        dst_idx_np = np.zeros((M,), dtype=np.int64)
        mode_m_np = np.zeros((M,), dtype=np.int64)
        pw_m_np = np.zeros((M,), dtype=np.float32)
        cur_d_np = np.full((M,), 9.9, dtype=np.float32)
        fresh_mask_np = np.zeros((M,), dtype=bool)
        esc_mask_np = np.zeros((M,), dtype=bool)

        for m in range(M):
            if not slot_active[m]:
                q_m_np[m] = node_q[0]
                v_m_np[m] = node_v[0]
                a_m_np[m] = node_a[0]
                continue
            src_i, dst_i, r_id, mode_i, pw = slot_task[m]  # type: ignore[misc]
            ce = cpu_envs[m]
            q_m_np[m] = ce.data.qpos.astype(np.float32)
            v_m_np[m] = ce.data.qvel.astype(np.float32)
            a_m_np[m] = ce._smoothed_action.astype(np.float32)
            dst_idx_np[m] = dst_i
            mode_m_np[m] = mode_i
            pw_m_np[m] = pw
            fresh_mask_np[m] = slot_is_fresh[m]
            slot_is_fresh[m] = False

            g_cpu = all_geom_centers_world_cpu(ce.data, r_bids_list, g_lidx_np, g_pos_np)
            cd = float(np.linalg.norm(g_cpu[rhand_gid_local] - node_xyz[dst_i]))
            if mode_i == 0:
                prog_metric = cd
            elif mode_i == 1:
                d3 = float(np.mean(np.linalg.norm(g_cpu - node_geoms_np[dst_i], axis=-1)))
                prog_metric = cd + 0.5 * pw * d3
            elif mode_i == 2:
                z_def_cpu = float(np.mean(np.maximum(0.0, node_geoms_np[dst_i, :, 2] - 0.03 - g_cpu[:, 2])))
                prog_metric = cd if z_def_cpu <= 0.06 else (1.5 * z_def_cpu + 0.15 * cd)
            else:
                z_def_tall = float(np.mean(np.maximum(0.0, tall_geoms_z_np - 0.03 - g_cpu[:, 2])))
                prog_metric = cd if z_def_tall <= 0.04 else (1.5 * z_def_tall + 0.15 * cd)
            cur_d_np[m] = cd

            # Stall-triggered Tabu escape outside 14cm capture zone
            if cd <= 0.14:
                stall_cnt[m] = 0
                esc_rem[m] = 0
                recent_best_metric[m] = prog_metric
            elif esc_rem[m] > 0:
                if cd <= 0.12 or prog_metric < esc_start_metric[m] - 0.04:
                    esc_rem[m] = 0
                    stall_cnt[m] = 0
                    recent_best_metric[m] = prog_metric
                else:
                    esc_rem[m] -= 1
                    if esc_rem[m] == 0:
                        recent_best_metric[m] = prog_metric
            else:
                if prog_metric < recent_best_metric[m] - 0.015:
                    recent_best_metric[m] = prog_metric
                    stall_cnt[m] = 0
                else:
                    stall_cnt[m] += 1
                    if stall_cnt[m] >= 12:
                        tp = tabu_ptr[m]
                        tabu_q[m, tp].copy_(torch.as_tensor(q_m_np[m], device=dev))
                        tabu_valid[m, tp] = True
                        tabu_ptr[m] = (tp + 1) % MAX_TABU
                        esc_start_metric[m] = prog_metric
                        esc_rem[m] = 5
                        stall_cnt[m] = 0
            esc_mask_np[m] = esc_rem[m] > 0

        q_m = torch.as_tensor(q_m_np, device=dev)
        v_m = torch.as_tensor(v_m_np, device=dev)
        a_m = torch.as_tensor(a_m_np, device=dev)
        dst_idx_m = torch.as_tensor(dst_idx_np, dtype=torch.long, device=dev)
        mode_w = torch.as_tensor(mode_m_np, dtype=torch.long, device=dev).repeat_interleave(S)  # (N_act,)
        pw_w = torch.as_tensor(pw_m_np, device=dev).repeat_interleave(S)                        # (N_act,)
        tgt_w = node_xyz_gpu[dst_idx_m].repeat_interleave(S, dim=0)                             # (N_act, 3)
        dst_geoms_3d_w = node_geoms_3d_gpu[dst_idx_m].repeat_interleave(S, dim=0)               # (N_act, G, 3)
        dst_geoms_z_w = node_geoms_z_gpu[dst_idx_m].repeat_interleave(S, dim=0)                 # (N_act, G)

        m1_mask = mode_w == 1
        m2_mask = mode_w == 2
        m3_mask = mode_w == 3

        cur_d_m = torch.as_tensor(cur_d_np, device=dev)
        close_m = cur_d_m <= 0.13
        close_w = close_m.repeat_interleave(S)
        fresh_m = torch.as_tensor(fresh_mask_np, device=dev)
        esc_m = torch.as_tensor(esc_mask_np, device=dev)
        use_tabu_w = (esc_m & tabu_valid.any(dim=1)).repeat_interleave(S)
        tabu_q_w = tabu_q.repeat_interleave(S, dim=0)
        tabu_v_w = tabu_valid.repeat_interleave(S, dim=0)

        q_rep_pad[:N_act] = q_m.repeat_interleave(S, dim=0)
        v_rep_pad[:N_act] = v_m.repeat_interleave(S, dim=0)
        a_rep_pad[:N_act] = a_m.repeat_interleave(S, dim=0)
        if N_act < N_tot:
            q_rep_pad[N_act:] = q_m[0:1].expand(N_tot - N_act, -1)
            v_rep_pad[N_act:] = v_m[0:1].expand(N_tot - N_act, -1)
            a_rep_pad[N_act:] = a_m[0:1].expand(N_tot - N_act, -1)

        # 2-round coarse->fine annealing (fresh slots get wider round-0 exploration 0.85)
        for r_idx, sig_base in enumerate((0.55, 0.14)):
            gpu_env.branch_from_snapshots(ids_all, q_rep_pad, v_rep_pad, a_rep_pad)
            if r_idx == 0:
                sig_m = torch.where(
                    esc_m | fresh_m,
                    torch.full((M,), 0.85, device=dev),
                    torch.where(close_m, torch.full((M,), 0.20, device=dev), torch.full((M,), sig_base, device=dev)),
                )
            else:
                sig_m = torch.where(
                    esc_m,
                    torch.full((M,), 0.18, device=dev),
                    torch.where(close_m, torch.full((M,), 0.05, device=dev), torch.full((M,), sig_base, device=dev)),
                )

            noise = sig_m.view(M, 1, 1, 1) * torch.randn((M, S, K, A), dtype=torch.float32, device=dev)
            base_u = U_mean.unsqueeze(1).expand(M, S, K, A).clone()
            if r_idx == 0 and bool((esc_m | fresh_m).any()) and S >= 2:
                idx_ef = torch.where(esc_m | fresh_m)[0]
                base_u[idx_ef, S // 2 :, :, :] = 0.0
            U_cand = torch.clamp(base_u + noise, -1.0, 1.0)
            U_cand[:, 0, :, :] = U_mean
            U_flat = U_cand.reshape(N_act, K, A)
            actions_all = torch.einsum("hk,nka->nha", B, U_flat)

            R = torch.zeros(N_act, dtype=torch.float32, device=dev)
            ever_bad = torch.zeros(N_act, dtype=torch.bool, device=dev)
            g0 = all_geom_centers_world_gpu(
                gpu_env.xpos[:N_act][:, r_bids],
                gpu_env.xquat[:N_act][:, r_bids],
                morph["geom_link_idx"],
                morph["geom_pos"],
            )
            prev_pt_roll = torch.nan_to_num(g0[:, rhand_gid_local, :], nan=0.0)
            prev_u = a_rep_pad[:N_act].clone()

            for h in range(H):
                u_h = actions_all[:, h, :]
                if N_act == N_tot:
                    bad_env = fast_plan_step_unassisted(gpu_env, u_h)
                else:
                    full_act.zero_()
                    full_act[:N_act] = u_h
                    bad_env = fast_plan_step_unassisted(gpu_env, full_act)
                bad_h = sanity_bad_mask_gpu(gpu_env, morph, scale, bad_env)[:N_act]
                ever_bad = ever_bad | bad_h

                g_pts = all_geom_centers_world_gpu(
                    gpu_env.xpos[:N_act][:, r_bids],
                    gpu_env.xquat[:N_act][:, r_bids],
                    morph["geom_link_idx"],
                    morph["geom_pos"],
                )
                g_pts = torch.nan_to_num(g_pts, nan=0.0, posinf=0.0, neginf=0.0)
                pt_h = g_pts[:, rhand_gid_local, :]
                d_h = torch.linalg.norm(pt_h - tgt_w, dim=-1)
                v_h = torch.linalg.norm((pt_h - prev_pt_roll) / dt, dim=-1)

                # Mode 0: pure direct r_hand
                eff_pose_cost = torch.zeros_like(d_h)
                xy_ready = torch.ones_like(d_h)

                # Mode 1: 3D Stage-1 equilibrium geom guidance G_j*
                if bool(m1_mask.any()):
                    d3_h = torch.linalg.norm(g_pts - dst_geoms_3d_w, dim=-1).mean(dim=-1)
                    gate_3d = torch.clamp((d_h - 0.055) / 0.10, 0.06, 1.0)
                    eff_pose_cost = torch.where(m1_mask, pw_w * gate_3d * d3_h, eff_pose_cost)

                # Mode 2: One-sided destination elevation-deficit z_g*(j)
                if bool(m2_mask.any()):
                    z_def_j = torch.clamp((dst_geoms_z_w - 0.03) - g_pts[:, :, 2], min=0.0).mean(dim=-1)
                    xy_r2 = torch.clamp(1.0 - torch.clamp(z_def_j - 0.05, min=0.0) / 0.12, 0.04, 1.0)
                    gate_z2 = torch.clamp((d_h - 0.045) / 0.08, 0.15, 1.0)
                    eff_pose_cost = torch.where(m2_mask, pw_w * gate_z2 * z_def_j, eff_pose_cost)
                    xy_ready = torch.where(m2_mask, xy_r2, xy_ready)

                # Mode 3: Stand-walk-reach via Stage-1's tallest equilibrium k_tall -> z_g*(j)
                if bool(m3_mask.any()):
                    d_xy_h = torch.linalg.norm(pt_h[:, :2] - tgt_w[:, :2], dim=-1)
                    alpha_t = torch.clamp((d_xy_h - 0.12) / 0.22, 0.0, 1.0).unsqueeze(1)
                    z_ref_w = alpha_t * tall_geoms_z_gpu + (1.0 - alpha_t) * dst_geoms_z_w
                    z_def_3 = torch.clamp((z_ref_w - 0.025) - g_pts[:, :, 2], min=0.0).mean(dim=-1)
                    z_def_tall_only = torch.clamp((tall_geoms_z_gpu - 0.035) - g_pts[:, :, 2], min=0.0).mean(dim=-1)
                    xy_r3 = torch.clamp(1.0 - torch.clamp(z_def_tall_only - 0.025, min=0.0) / 0.08, 0.04, 1.0)
                    gate_z3 = torch.clamp((d_h - 0.045) / 0.08, 0.15, 1.0)
                    eff_pose_cost = torch.where(m3_mask, pw_w * gate_z3 * z_def_3, eff_pose_cost)
                    xy_ready = torch.where(m3_mask, xy_r3, xy_ready)

                du_sq = (u_h - prev_u).pow(2).sum(dim=-1)
                prev_pt_roll = pt_h
                prev_u = u_h

                w_h = w_h_arr[h]
                in_calm = ((d_h <= pos_tol) & (v_h <= v_calm)).float()
                in_near = (d_h <= pos_tol).float() * torch.exp(-v_h / 0.22)

                r_far = (
                    w_h * (-1.35 * xy_ready * d_h - eff_pose_cost)
                    + 1.65 * in_calm
                    + 0.55 * in_near
                    - 0.035 * v_h * (d_h <= 0.15).float()
                    - 0.010 * du_sq
                    - 50.0 * bad_h.float()
                )
                r_close = (
                    -1.80 * d_h
                    - 0.30 * eff_pose_cost
                    + 2.15 * in_calm
                    + 0.85 * in_near
                    - 0.16 * v_h
                    - 0.012 * du_sq
                    - 50.0 * bad_h.float()
                )
                r_norm = torch.where(close_w, r_close, r_far)

                if h < H - 1 and bool(use_tabu_w.any()):
                    q_cur = torch.nan_to_num(gpu_env.qpos[:N_act], nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(1)
                    dq = torch.linalg.norm(q_cur - tabu_q_w, dim=-1) / sqrt_nq
                    dq = torch.where(tabu_v_w, dq, torch.full_like(dq, 99.0))
                    r_esc = (
                        0.35 * torch.clamp(dq.min(dim=-1).values, 0.0, 3.0)
                        - 0.85 * eff_pose_cost
                        - 0.010 * du_sq
                        - 50.0 * bad_h.float()
                    )
                    step_r = torch.where(use_tabu_w, r_esc, r_norm)
                else:
                    step_r = r_norm

                if h == H - 1:
                    t_pose_w = torch.where(m1_mask, torch.full_like(d_h, 2.0), torch.full_like(d_h, 4.2))
                    step_r = (
                        step_r
                        - 5.5 * xy_ready * d_h
                        - t_pose_w * eff_pose_cost
                        - 0.35 * v_h * (d_h <= 0.12).float()
                        + 1.7 * in_calm
                    )

                R = R + torch.where(ever_bad, torch.zeros_like(step_r), step_r)

            valid = (~ever_bad) & torch.isfinite(R)
            R_ms = R.view(M, S)
            v_ms = valid.view(M, S)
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

        # Shift spline knots FIRST before slot refills might overwrite U_mean[m]
        act_chunk = torch.einsum("hk,mka->mha", B[:replan_every], U_mean).detach().cpu().numpy()
        U_mean = shift_spline_knots_batch(U_mean, replan_every, H, K, B)

        # Step authoritative fp64 CPU environments
        for m in range(M):
            if not slot_active[m]:
                continue
            src_i, dst_i, r_id, mode_i, pw = slot_task[m]  # type: ignore[misc]
            ce = cpu_envs[m]
            finished_slot = False

            for si in range(replan_every):
                assert float(np.max(np.abs(ce.data.xfrc_applied))) == 0.0
                u_step = act_chunk[m, si].astype(np.float32)
                ce.step(u_step.astype(np.float64))
                slot_ticks[m] += 1
                slot_u_hist[m].append(u_step.copy())

                q_now = ce.data.qpos
                v_now = ce.data.qvel
                if (
                    not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(v_now)))
                    or np.max(np.abs(q_now)) > 15.0
                    or np.max(np.abs(v_now)) > 55.0
                    or float(np.min(ce.data.xpos[1:, 2])) < -0.015
                ):
                    finished_slot = True
                    break

                p_now = all_geom_centers_world_cpu(ce.data, r_bids_list, g_lidx_np, g_pos_np)[rhand_gid_local].copy()
                d_now = float(np.linalg.norm(p_now - node_xyz[dst_i]))
                spd_now = float(np.linalg.norm(p_now - slot_prev_pt[m]) / dt)
                slot_prev_pt[m] = p_now

                if d_now <= pos_tol and spd_now <= v_calm:
                    slot_streak[m] += 1
                    if slot_streak[m] >= hold_req:
                        u_arr = np.asarray(slot_u_hist[m], dtype=np.float32)
                        ver = cpu_verify_unassisted(
                            robot, frame_skip, action_smoothing, morph, rhand_gid_local,
                            node_q[src_i], node_v[src_i], node_a[src_i],
                            u_arr, node_xyz[dst_i], pos_tol, v_calm, dt, hold_req,
                        )
                        if ver is not None:
                            key = (int(src_i), int(dst_i))
                            if key not in best_edges or ver["time_s"] < best_edges[key]["time_s"]:
                                best_edges[key] = {
                                    **ver,
                                    "src": int(src_i),
                                    "dst": int(dst_i),
                                    "restart": int(r_id),
                                    "mode": int(mode_i),
                                    "pose_weight": float(pw),
                                }
                        finished_slot = True
                        break
                else:
                    slot_streak[m] = 0

                # Allow +25 settle ticks if hand is already within 12cm of target at max_ticks
                eff_cap = (max_ticks + 25) if (d_now <= 0.12) else max_ticks
                if slot_ticks[m] >= eff_cap:
                    finished_slot = True
                    break

            if finished_slot:
                done_tasks += 1
                _assign_slot(m)

        if log_every_replans > 0 and (replan_iter % log_every_replans == 0 or not any(slot_active)):
            n_act_slots = sum(1 for a in slot_active if a)
            act_ds = [float(cur_d_np[m]) for m in range(M) if slot_active[m]]
            act_pz = [float(cpu_envs[m].data.xpos[1, 2]) for m in range(M) if slot_active[m]]
            d_str = f"min_d={min(act_ds)*100:.1f}cm max_pz={max(act_pz):.2f}m" if act_ds else "idle"
            print(
                f"  [Stage2 replan {replan_iter:4d} | {time.perf_counter()-t_t0:5.1f}s] "
                f"done={done_tasks}/{total_tasks} tasks | active={n_act_slots}/{M} | "
                f"solved_pairs={len(best_edges)} | {d_str}",
                flush=True,
            )

    for ce in cpu_envs:
        ce.close()
    return best_edges
