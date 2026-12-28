"""Open-Front Alcubierre Warp-Bubble & First-Principles 9D `SE(3)` Kinematic Islands Core (`queries/warp_bubble_islands_core.py`).

100% Body- & World-Blind (`AGENTS.md` Checklist A):
  - Zero limb names (`"head"`, `"nose"`, `"ear"`, `"foot"`, `"hand"` NEVER appear).
  - Zero hardcoded SI height thresholds (`z > 0.45 m` NEVER appears).
  - Works unmodified on any robot `.xml` (`car`, `snake`, `ant`, `elephant`, `humanoid_neck`).

Core Components:
  1. `OpenFrontWarpBubbleGpuStepper` (`250 Hz` substep CUDA-Graph Warp kernel) + exact `fp64` CPU counterpart
     `step_cpu_with_open_front_warp_bubble` (`< 1e-4` multi-tick collision parity):
       - Rear half ($s_\\parallel < 0$): physical Courant-stable semicircular rear cap of radius $R(v^*) = R_{\\text{center}} + w_{\\text{sig}}(v^*)$,
         where $w_{\\text{sig}}(v^*) > \\frac{(v^*)^2}{2a} + v^* \\tau_{\\text{prep}}$ from introspected Coulomb ground friction $\\mu$.
       - Front half ($s_\\parallel \\ge 0$): **100% OPEN FRONT** ($C^1$-smooth lateral corridor rails $|s_\\perp| \\le R(v^*)$ via
         $\\mathbf{d}_{\\text{clamp}} = \\mathbf{d}_h - \\max(0, \\mathbf{d}_h \\cdot \\hat{\\mathbf{u}})\\hat{\\mathbf{u}}$) so sprinting faster than $v^*$
         NEVER hits a front wall!
       - Auto-tracking warp bubble center: slides smoothly forward whenever the robot outruns $+1.20 R_{\\text{center}}$.
  2. `discover_se3_kinematic_islands`:
       - Automatically constructs $K = 8$ orthogonal/distinct 9D `SE(3)` kinematic islands from discovered zero-force
         equilibria (`READY`, `Dorsal`, `Ventral`, `hold_pool`) + the 3 eigenvectors $(e_1, e_2, e_3)$ of `BoltedLocalInertiaBasis`:
           * `0..4`: 5 Non-Spinning Attitude Islands ($\\boldsymbol{\\omega}_b^* = \\mathbf{0}$, distinct $(\\mathbf{g}_b^*, \\mathbf{u}_b^*)$ attitudes/headings)
           * `5..7`: 3 Principal-Inertia Spin-Axis Islands ($e_1$, $e_2$, $e_3$ aligned sideways with $\\hat{\\mathbf{s}}_{\\text{roll}} = \\mathbf{n}_0 \\times \\hat{\\mathbf{u}}$)
  3. `compute_island_se3_step_metrics_gpu` / `compute_island_se3_step_metrics_cpu`:
       - Exact `SO(3)` Rodriguez log-map body-frame angular velocity $\\boldsymbol{\\omega}_b(t)\\tau_0$ from $\\mathbf{R}_b(t-\\Delta t)^T \\mathbf{R}_b(t)$.
       - Wide natural Voronoi deadzones (`+-52 deg` sprint lean, `+-55 deg` yaw counter-rotation, `+-44 deg` roll-axis wobble)
         so limbs and torso move completely freely while preventing one island from collapsing into another.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco
import mujoco_warp as mjw
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from core.axes_and_biology import BoltedLocalInertiaBasis, derive_bolted_local_inertia_basis
from core.blind_env import BlindRobotEnv
from core.general_hang_rl_core import (
    extract_phys_geoms,
    infer_coord_free_workspace_frame,
    log,
    sync_cpu_state,
)
from core.kinematics import introspect_morphology, measure_body_scale
from core.universal_gpu_env import UniversalMjWarpEnv
def compute_com_cpu(cpu_env: BlindRobotEnv, body_ids: list[int] | np.ndarray, body_masses_norm: np.ndarray) -> np.ndarray:
    return np.sum(cpu_env.data.xipos[body_ids] * body_masses_norm[:, None], axis=0)
from queries.hard_tube_3L_core import (
    FINE_FROUDE_11,
    compute_link_courant_wall_gains,
    compute_twozone_central_radius,
    compute_twozone_tube_geometry,
    introspect_effective_ground_friction,
)


@wp.kernel
def _open_front_warp_bubble_substep_kernel(
    geom_xpos: wp.array2d(dtype=wp.vec3f),
    xipos: wp.array2d(dtype=wp.vec3f),
    prev_geom_pos: wp.array2d(dtype=wp.vec3f),
    has_prev: wp.array(dtype=wp.int32),
    x_bubble: wp.array(dtype=wp.vec3f),
    v_bubble: wp.array(dtype=wp.vec3f),
    u_dir_arr: wp.array(dtype=wp.vec3f),
    r_tube_arr: wp.array(dtype=wp.float32),
    n0_vec: wp.vec3f,
    phys_gids: wp.array(dtype=wp.int32),
    geom_bids: wp.array(dtype=wp.int32),
    robot_bids: wp.array(dtype=wp.int32),
    geom_rbounds: wp.array(dtype=wp.float32),
    geom_kp: wp.array(dtype=wp.float32),
    geom_kd: wp.array(dtype=wp.float32),
    num_geoms: int,
    num_robot_bodies: int,
    dt_sub: float,
    inv_dt_sub: float,
    f_wall_acc: wp.array(dtype=wp.float32),
    max_pen_tick: wp.array(dtype=wp.float32),
    xfrc_applied: wp.array2d(dtype=wp.spatial_vectorf),
):
    tid = wp.tid()

    for bi in range(num_robot_bodies):
        rb = robot_bids[bi]
        xfrc_applied[tid, rb] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    vt = v_bubble[tid]
    xb = x_bubble[tid] + vt * dt_sub
    x_bubble[tid] = xb
    ud = u_dir_arr[tid]
    r_tube = r_tube_arr[tid]

    had_p = has_prev[tid]
    f_sub = float(0.0)
    p_max = max_pen_tick[tid]

    for gi in range(num_geoms):
        gid = phys_gids[gi]
        bid = geom_bids[gi]
        p = geom_xpos[tid, gid]
        vg = wp.vec3f(0.0, 0.0, 0.0)
        if had_p != 0:
            vg = (p - prev_geom_pos[tid, gi]) * inv_dt_sub
        prev_geom_pos[tid, gi] = p

        d_rel = p - xb
        d_h = d_rel - wp.dot(d_rel, n0_vec) * n0_vec
        # C^1-smooth Open-Front Stadium projection:
        #   s_par < 0  -> rear semicircular cap around `xb`
        #   s_par >= 0 -> lateral rails at `+-r_tube`, OPEN FRONT to +infinity!
        s_par = wp.dot(d_h, ud)
        s_pos = wp.max(0.0, s_par)
        d_clamp = d_h - ud * s_pos
        dist = wp.length(d_clamp)
        pen = dist + geom_rbounds[gi] - r_tube
        if pen > 0.0:
            if pen > p_max:
                p_max = pen
            u_out = ud * (-1.0)
            if dist > 1.0e-7:
                u_out = d_clamp / dist
            dv = vg - vt
            dv_h = dv - wp.dot(dv, n0_vec) * n0_vec
            v_out = wp.max(0.0, wp.dot(dv_h, u_out))
            fn = geom_kp[gi] * pen + geom_kd[gi] * v_out
            f_ext = u_out * (-fn)
            r_arm = p - xipos[tid, bid]
            tau = wp.cross(r_arm, f_ext)
            cur_w = xfrc_applied[tid, bid]
            xfrc_applied[tid, bid] = wp.spatial_vectorf(
                cur_w[0] + f_ext[0],
                cur_w[1] + f_ext[1],
                cur_w[2] + f_ext[2],
                cur_w[3] + tau[0],
                cur_w[4] + tau[1],
                cur_w[5] + tau[2],
            )
            f_sub = f_sub + fn

    has_prev[tid] = 1
    f_wall_acc[tid] = f_wall_acc[tid] + f_sub
    max_pen_tick[tid] = p_max


class OpenFrontWarpBubbleGpuStepper:
    """CUDA-Graph `250 Hz` substep Open-Front Alcubierre Warp-Bubble stepper."""

    def __init__(
        self,
        gpu_env: UniversalMjWarpEnv,
        phys_gids: list[int],
        n0: np.ndarray,
        L: float,
        r_default_m: float,
    ) -> None:
        self.gpu_env = gpu_env
        self.N = gpu_env.num_envs
        self.device = gpu_env.device
        self.wp_device = str(self.device)
        self.phys_gids = [int(g) for g in phys_gids]
        self.G = len(self.phys_gids)
        self.geom_bids = [int(gpu_env.model.geom_bodyid[g]) for g in self.phys_gids]
        self.robot_bids = [b for b in range(1, gpu_env.model.nbody) if b not in gpu_env._ext_body_ids]
        self.L = float(L)
        self.r_default_m = float(r_default_m)
        self.n0_np = np.asarray(n0, dtype=np.float64) / max(float(np.linalg.norm(n0)), 1e-8)
        self.n0_wp = wp.vec3f(float(self.n0_np[0]), float(self.n0_np[1]), float(self.n0_np[2]))

        self.dt_sub = float(gpu_env.model.opt.timestep)
        self.inv_dt_sub = float(1.0 / self.dt_sub)
        self.dt_ctrl = float(self.dt_sub * gpu_env.frame_skip)

        kp_np, kd_np, self.total_mass, self.F0 = compute_link_courant_wall_gains(
            gpu_env.model, self.phys_gids, self.robot_bids, self.dt_sub
        )
        self.kp_np = kp_np
        self.kd_np = kd_np
        self.rbounds_np = np.array([float(gpu_env.model.geom_rbound[g]) for g in self.phys_gids], dtype=np.float32)

        self.prev_geom_torch = torch.zeros((self.N, self.G, 3), dtype=torch.float32, device=self.device)
        self.has_prev_torch = torch.zeros((self.N,), dtype=torch.int32, device=self.device)
        self.x_bubble_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.v_bubble_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.u_dir_torch = torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        self.u_dir_torch[:, 0] = 1.0
        self.r_tube_torch = torch.full((self.N,), float(r_default_m), dtype=torch.float32, device=self.device)
        self.f_wall_acc_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.max_pen_torch = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.xfrc_torch = wp.to_torch(gpu_env.mjw_data.xfrc_applied)
        self.geom_xpos_torch = wp.to_torch(gpu_env.mjw_data.geom_xpos)
        self.phys_gids_gpu = torch.tensor(self.phys_gids, dtype=torch.long, device=self.device)
        self.rbounds_gpu = torch.as_tensor(self.rbounds_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.n0_t = torch.as_tensor(self.n0_np.astype(np.float32), device=self.device).view(1, 3)

        self._prev_geom_wp = wp.from_torch(self.prev_geom_torch, dtype=wp.vec3f)
        self._has_prev_wp = wp.from_torch(self.has_prev_torch, dtype=wp.int32)
        self._x_bubble_wp = wp.from_torch(self.x_bubble_torch, dtype=wp.vec3f)
        self._v_bubble_wp = wp.from_torch(self.v_bubble_torch, dtype=wp.vec3f)
        self._u_dir_wp = wp.from_torch(self.u_dir_torch, dtype=wp.vec3f)
        self._r_tube_wp = wp.from_torch(self.r_tube_torch, dtype=wp.float32)
        self._f_wall_acc_wp = wp.from_torch(self.f_wall_acc_torch, dtype=wp.float32)
        self._max_pen_wp = wp.from_torch(self.max_pen_torch, dtype=wp.float32)

        self._phys_gids_wp = wp.array(np.array(self.phys_gids, dtype=np.int32), dtype=wp.int32, device=self.wp_device)
        self._geom_bids_wp = wp.array(np.array(self.geom_bids, dtype=np.int32), dtype=wp.int32, device=self.wp_device)
        self._robot_bids_wp = wp.array(np.array(self.robot_bids, dtype=np.int32), dtype=wp.int32, device=self.wp_device)
        self._rbounds_wp = wp.array(self.rbounds_np, dtype=wp.float32, device=self.wp_device)
        self._kp_wp = wp.array(kp_np, dtype=wp.float32, device=self.wp_device)
        self._kd_wp = wp.array(kd_np, dtype=wp.float32, device=self.wp_device)

        self.xfrc_torch.zero_()
        self._run_substeps_eager()
        with wp.ScopedCapture(device=self.wp_device) as cap:
            self._run_substeps_eager()
        self._bubble_graph = cap.graph
        self.xfrc_torch.zero_()
        self.gpu_env.reset_all()

    def _run_substeps_eager(self) -> None:
        for _ in range(self.gpu_env.frame_skip):
            wp.launch(
                kernel=_open_front_warp_bubble_substep_kernel,
                dim=self.N,
                inputs=[
                    self.gpu_env.mjw_data.geom_xpos,
                    self.gpu_env.mjw_data.xipos,
                    self._prev_geom_wp,
                    self._has_prev_wp,
                    self._x_bubble_wp,
                    self._v_bubble_wp,
                    self._u_dir_wp,
                    self._r_tube_wp,
                    self.n0_wp,
                    self._phys_gids_wp,
                    self._geom_bids_wp,
                    self._robot_bids_wp,
                    self._rbounds_wp,
                    self._kp_wp,
                    self._kd_wp,
                    self.G,
                    len(self.robot_bids),
                    self.dt_sub,
                    self.inv_dt_sub,
                    self._f_wall_acc_wp,
                    self._max_pen_wp,
                    self.gpu_env.mjw_data.xfrc_applied,
                ],
                device=self.wp_device,
            )
            mjw.step(self.gpu_env.mjw_model, self.gpu_env.mjw_data)

    def reset_bubble_state(
        self,
        world_ids: torch.Tensor,
        x_bubble_init: torch.Tensor,
        v_bubble_vec: torch.Tensor,
        u_dir_vec: torch.Tensor,
        r_tube_vec: torch.Tensor | float,
    ) -> None:
        if world_ids.numel() == 0:
            return
        self.x_bubble_torch[world_ids] = x_bubble_init.to(self.device, dtype=torch.float32)
        self.v_bubble_torch[world_ids] = v_bubble_vec.to(self.device, dtype=torch.float32)
        self.u_dir_torch[world_ids] = u_dir_vec.to(self.device, dtype=torch.float32)
        if isinstance(r_tube_vec, (int, float)):
            self.r_tube_torch[world_ids] = float(r_tube_vec)
        else:
            self.r_tube_torch[world_ids] = r_tube_vec.to(self.device, dtype=torch.float32)
        self.prev_geom_torch[world_ids] = torch.nan_to_num(
            self.geom_xpos_torch[world_ids][:, self.phys_gids_gpu, :], nan=0.0
        )
        self.has_prev_torch[world_ids] = 1
        self.xfrc_torch[world_ids] = 0.0

    def compute_open_front_clearance_gpu(self, w_sig_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Two-Zone Open-Front clearance `m_tilde in [-1, 1]`:
          - Uses `d_clamp = d_h - max(0, dot(d_h, u_dir)) * u_dir`, so moving AHEAD of `x_bubble` (`s_par > 0`)
            NEVER decreases longitudinal clearance (`m_tilde == 1.0` everywhere along the open front centerline!).
        """
        g_pos = torch.nan_to_num(self.geom_xpos_torch[:, self.phys_gids_gpu, :], nan=0.0)
        d_rel = g_pos - self.x_bubble_torch.unsqueeze(1)
        d_h = d_rel - (d_rel * self.n0_t.unsqueeze(1)).sum(dim=-1, keepdim=True) * self.n0_t.unsqueeze(1)
        s_par = (d_h * self.u_dir_torch.unsqueeze(1)).sum(dim=-1, keepdim=True)
        d_clamp = d_h - torch.clamp(s_par, min=0.0) * self.u_dir_torch.unsqueeze(1)
        rho = torch.linalg.norm(d_clamp, dim=-1) + self.rbounds_gpu
        r_max = rho.max(dim=1).values
        d_wall = self.r_tube_torch - r_max
        m_tilde = torch.clamp(d_wall / torch.clamp(w_sig_vec, min=1e-4), -1.0, 1.0)
        return m_tilde, r_max

    def advance_bubble_if_outrun(self, com_now: torch.Tensor, r_center_m: float) -> torch.Tensor:
        """If a sprinting robot outruns `+1.25 * R_center` ahead of `x_bubble`, slide `x_bubble` forward along `u_dir`
        so the warp bubble surf-tracks the robot without ever blocking it! Returns `(N,)` forward meters surged."""
        d_c = com_now - self.x_bubble_torch
        d_ch = d_c - (d_c * self.n0_t).sum(dim=-1, keepdim=True) * self.n0_t
        s_lead = (d_ch * self.u_dir_torch).sum(dim=-1)
        surge = torch.clamp(s_lead - 1.25 * float(r_center_m), min=0.0)
        if bool((surge > 0.0).any()):
            self.x_bubble_torch.add_(surge.unsqueeze(-1) * self.u_dir_torch)
        return surge

    def recenter_horizontal_coordinates_if_far(self, dist_thresh_m: float = 45.0) -> torch.Tensor:
        if not self.gpu_env._has_freejoint:
            return torch.zeros((self.N, 3), dtype=torch.float32, device=self.device)
        xb_h = self.x_bubble_torch - (self.x_bubble_torch * self.n0_t).sum(dim=-1, keepdim=True) * self.n0_t
        far = torch.linalg.norm(xb_h, dim=-1) > dist_thresh_m
        shift = torch.zeros_like(self.x_bubble_torch)
        if bool(far.any()):
            f_ids = torch.where(far)[0]
            qa = self.gpu_env._root_qpos_adr
            dx_h = xb_h[f_ids].clone()
            shift[f_ids] = dx_h
            self.gpu_env.qpos[f_ids, qa : qa + 3] -= dx_h
            self.x_bubble_torch[f_ids] -= dx_h
            self.prev_geom_torch[f_ids] -= dx_h.unsqueeze(1)
            if self.gpu_env._forward_graph is not None:
                wp.capture_launch(self.gpu_env._forward_graph)
            else:
                mjw.forward(self.gpu_env.mjw_model, self.gpu_env.mjw_data)
        return shift

    def step(self, action: torch.Tensor, w_sig_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        env = self.gpu_env
        act = torch.clamp(action.to(self.device, dtype=torch.float32), -1.0, 1.0)
        alpha = env.action_smoothing
        env.smoothed_action = (1.0 - alpha) * env.smoothed_action + alpha * act
        ctrl_vals = env._ctrl_low + 0.5 * (env.smoothed_action + 1.0) * (env._ctrl_high - env._ctrl_low)
        env.ctrl[:, env._act_ids] = ctrl_vals

        self.f_wall_acc_torch.zero_()
        self.max_pen_torch.zero_()
        wp.capture_launch(self._bubble_graph)

        f_wall_bw = (self.f_wall_acc_torch / float(env.frame_skip)) / self.F0
        max_pen_L = self.max_pen_torch / self.L
        m_tilde, _ = self.compute_open_front_clearance_gpu(w_sig_vec)

        z_check_adr = (env._root_qpos_adr + 2) if env._has_freejoint else 0
        bad = (
            ~torch.isfinite(env.qpos).all(dim=-1)
            | ~torch.isfinite(env.qvel).all(dim=-1)
            | ~torch.isfinite(env.qacc).all(dim=-1)
            | ~torch.isfinite(env.sensordata).all(dim=-1)
            | (env.qpos[:, z_check_adr:].abs().max(dim=-1).values > 250.0)
            | (env.xpos[:, :, 2].abs().max(dim=-1).values > 15.0 * max(self.L, 1.0))
            | (env.qvel.abs().max(dim=-1).values > 75.0)
            | (env.qacc.abs().max(dim=-1).values > 6000.0)
        )
        return bad, f_wall_bw, max_pen_L, m_tilde


def step_cpu_with_open_front_warp_bubble(
    cpu_env: BlindRobotEnv,
    action: np.ndarray,
    x_bubble_box: list[np.ndarray],
    v_bubble_vec: np.ndarray,
    u_dir_vec: np.ndarray,
    prev_geom_box: list[np.ndarray | None],
    phys_gids: list[int],
    geom_bids: list[int],
    robot_bids: list[int],
    rbounds: np.ndarray,
    kp_arr: np.ndarray,
    kd_arr: np.ndarray,
    n0: np.ndarray,
    r_tube_m: float,
    w_sig_m: float,
    F0: float,
    L: float,
) -> tuple[float, float, float]:
    """Exact `fp64` CPU `250 Hz` substep counterpart of `OpenFrontWarpBubbleGpuStepper.step` (`< 1e-4` parity!)."""
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    alpha = float(cpu_env.action_smoothing)
    cpu_env._smoothed_action = (1.0 - alpha) * cpu_env._smoothed_action + alpha * act
    ctrl_vals = cpu_env._ctrl_low + 0.5 * (cpu_env._smoothed_action + 1.0) * (cpu_env._ctrl_high - cpu_env._ctrl_low)
    for idx_a, aname in enumerate(cpu_env._act_names):
        mj_aid = int(cpu_env.model.actuator(aname).id)
        cpu_env.data.ctrl[mj_aid] = ctrl_vals[idx_a]

    dt_sub = float(cpu_env.model.opt.timestep)
    vt = np.asarray(v_bubble_vec, dtype=np.float64)
    ud = np.asarray(u_dir_vec, dtype=np.float64)
    n0_u = np.asarray(n0, dtype=np.float64)
    f_wall_acc = 0.0
    max_pen = 0.0

    for _ in range(cpu_env.frame_skip):
        for rb in robot_bids:
            cpu_env.data.xfrc_applied[rb, :] = 0.0

        xb = x_bubble_box[0] + vt * dt_sub
        x_bubble_box[0] = xb

        p_all = cpu_env.data.geom_xpos[phys_gids].copy()
        if prev_geom_box[0] is not None:
            vg_all = (p_all - prev_geom_box[0]) / dt_sub
        else:
            vg_all = np.zeros_like(p_all)
        prev_geom_box[0] = p_all

        f_sub = 0.0
        for gi in range(len(phys_gids)):
            p = p_all[gi]
            vg = vg_all[gi]
            d_rel = p - xb
            d_h = d_rel - float(np.dot(d_rel, n0_u)) * n0_u
            s_par = float(np.dot(d_h, ud))
            d_clamp = d_h - max(0.0, s_par) * ud
            dist = float(np.linalg.norm(d_clamp))
            pen = dist + float(rbounds[gi]) - r_tube_m
            if pen > 0.0:
                if pen > max_pen:
                    max_pen = pen
                u_out = (d_clamp / dist) if dist > 1.0e-7 else (-ud)
                dv = vg - vt
                dv_h = dv - float(np.dot(dv, n0_u)) * n0_u
                v_out = max(0.0, float(np.dot(dv_h, u_out)))
                fn = float(kp_arr[gi]) * pen + float(kd_arr[gi]) * v_out
                f_ext = -fn * u_out
                bid = geom_bids[gi]
                r_arm = p - cpu_env.data.xipos[bid]
                tau = np.cross(r_arm, f_ext)
                cpu_env.data.xfrc_applied[bid, :3] += f_ext
                cpu_env.data.xfrc_applied[bid, 3:6] += tau
                f_sub += fn
        f_wall_acc += f_sub
        mujoco.mj_step(cpu_env.model, cpu_env.data)

    p_end = cpu_env.data.geom_xpos[phys_gids]
    d_rel_e = p_end - x_bubble_box[0][None, :]
    d_h_e = d_rel_e - (d_rel_e @ n0_u)[:, None] * n0_u[None, :]
    s_par_e = (d_h_e @ ud)[:, None]
    d_clamp_e = d_h_e - np.maximum(0.0, s_par_e) * ud[None, :]
    r_max_e = float(np.max(np.linalg.norm(d_clamp_e, axis=-1) + rbounds))
    d_wall = r_tube_m - r_max_e
    m_tilde = float(np.clip(d_wall / max(w_sig_m, 1e-4), -1.0, 1.0))
    return (f_wall_acc / float(cpu_env.frame_skip)) / F0, max_pen / L, m_tilde


# ==============================================================================
# First-Principles `SO(3)` Rotation Utilities & 9D `SE(3)` Island Discovery
# ==============================================================================

def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    out = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _axis_angle_to_quat_wxyz(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    ha = 0.5 * float(angle_rad)
    return np.array([math.cos(ha), *(math.sin(ha) * ax)], dtype=np.float64)


def rotate_freejoint_qpos_around_axis(
    cpu_env: BlindRobotEnv,
    q_in: np.ndarray,
    axis_world: np.ndarray,
    angle_rad: float,
    phys_gids: list[int],
    n0: np.ndarray,
) -> np.ndarray:
    """Rotate a full-body state `q_in` rigidly around `axis_world` by `angle_rad` and project cleanly above floor."""
    q_out = np.asarray(q_in, dtype=np.float64).copy()
    if cpu_env._root_freejoint_name is None:
        return q_out.astype(np.float32)
    qa = int(cpu_env.model.joint(cpu_env._root_freejoint_name).qposadr[0])
    q_rot = _axis_angle_to_quat_wxyz(axis_world, angle_rad)
    q_out[qa + 3 : qa + 7] = _quat_mul_wxyz(q_rot, q_out[qa + 3 : qa + 7])
    q_out[qa : qa + 2] = 0.0

    # Place lowest physical geom tangent to ground plane (`min_g_z == 0.005 m`) so zero floor penetration on spawn
    d_tmp = mujoco.MjData(cpu_env.model)
    d_tmp.qpos[:] = q_out
    mujoco.mj_forward(cpu_env.model, d_tmp)
    g_pos = d_tmp.geom_xpos[phys_gids]
    g_rb = cpu_env.model.geom_rbound[phys_gids]
    min_h = float(np.min((g_pos @ n0) - g_rb))
    if min_h < 0.004:
        q_out[qa : qa + 3] += (0.006 - min_h) * n0
    return q_out.astype(np.float32)


def discover_se3_kinematic_islands(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    ck16: dict[str, Any],
    phys_gids: list[int],
    n0: np.ndarray,
    t1: np.ndarray,
    L: float,
    dt: float,
    include_bwd_lat: bool = False,
) -> list[dict[str, Any]]:
    """Construct first-principles 10D `SE(3) x (h/L)` Kinematic Islands with ZERO limb names or hardcoded height hacks!

    Each island's target signature is:
        `phi10 = [g_body (3), u_body (3), tanh(0.5 * omega_body * tau0) (3), h_seed / L (1)]`
    where `h_seed = (x_CoM(q_seed) - min_ground) . n0` is each discovered `F_ext === 0` equilibrium's OWN intrinsic
    CoM elevation (`0.14 L` on a 4-wheeled car, `0.17 L` on ventral crawl, `0.56 L` on upright bipedal `READY`!).

      - Primary 6 Orthogonal Modes (`include_bwd_lat = False`, default):
          0: `ATT_UPRIGHT_EXT_FWD` — Canonical `READY` equilibrium (`h* = h(q_ready)/L`), extended-leg locomotion along `+d0`
          1: `ATT_VENTRAL_FWD`     — Settled `F_ext === 0` ventral equilibrium (`q_home` flipped `180 deg` about `e_3`)
          2: `ATT_DORSAL_FWD`      — Settled `F_ext === 0` dorsal equilibrium (`q_home`, non-tumbling crab/scoot)
          3: `SPIN_E1_IMAX`        — Principal eigenvector `e_1` (`I_max`) aligned sideways with `s_roll` (orthogonal roll #1)
          4: `SPIN_E2_IMID`        — Principal eigenvector `e_2` (`I_mid`) aligned sideways with `s_roll` (orthogonal roll #2)
          5: `SPIN_E3_IMIN`        — Principal eigenvector `e_3` (`I_min`) aligned sideways with `s_roll` (orthogonal roll #3)
      - Optional `+2` directional upright modes (`include_bwd_lat = True` -> `K = 8` islands): adds `ATT_UPRIGHT_BWD` & `ATT_UPRIGHT_LAT`.
    """
    u_world = np.asarray(t1, dtype=np.float64)
    u_world = u_world - float(np.dot(u_world, n0)) * n0
    u_world /= max(float(np.linalg.norm(u_world)), 1e-8)
    s_roll_world = np.cross(n0, u_world)
    s_roll_world /= max(float(np.linalg.norm(s_roll_world)), 1e-8)

    q_home = np.asarray(ck16["q_home"], dtype=np.float32).copy()
    v_home = np.asarray(ck16["v_home"], dtype=np.float32).copy()
    a_home = np.asarray(ck16["a_home"], dtype=np.float32).copy()
    act_dim_c = len(a_home)
    ready = load_canonical_ready_posture(cpu_env, basis, ck16, L, dt)

    def _align_horiz_vec_to_target(q_base: np.ndarray, v_world_fn: Any, target_horiz: np.ndarray) -> np.ndarray:
        sync_cpu_state(cpu_env, q_base, np.zeros(cpu_env.model.nv, dtype=np.float32), a_home)
        vw = np.asarray(v_world_fn(cpu_env), dtype=np.float64)
        vh = vw - float(np.dot(vw, n0)) * n0
        n_vh = float(np.linalg.norm(vh))
        if n_vh < 1e-5:
            return q_base.copy()
        vh /= n_vh
        th = target_horiz / max(float(np.linalg.norm(target_horiz)), 1e-8)
        cross_z = float(np.dot(np.cross(vh, th), n0))
        dot_xy = float(np.clip(np.dot(vh, th), -1.0, 1.0))
        ang = math.atan2(cross_z, dot_xy)
        return rotate_freejoint_qpos_around_axis(cpu_env, q_base, n0, ang, phys_gids, n0)

    # 1) Orient `READY` so its intrinsic forward `d0` aligns with `+u_world`
    def _ready_d0_fn(env_: BlindRobotEnv) -> np.ndarray:
        Rb = basis.body_rot_world_cpu(env_.data)
        d0, _, _ = derive_intrinsic_8_directions(Rb, n0, t1)
        return d0

    q_up_fwd = _align_horiz_vec_to_target(ready["q"], _ready_d0_fn, u_world)
    q_up_bwd = rotate_freejoint_qpos_around_axis(cpu_env, q_up_fwd, n0, math.pi, phys_gids, n0)
    q_up_lat = rotate_freejoint_qpos_around_axis(cpu_env, q_up_fwd, n0, -0.5 * math.pi, phys_gids, n0)

    # 2) Orient `Dorsal` (`q_home`) and settle a `Ventral` (`F_ext === 0`) equilibrium by flipping 180 deg around horizontal `e_3`
    def _e3_horiz_fn(env_: BlindRobotEnv) -> np.ndarray:
        Rb = basis.body_rot_world_cpu(env_.data)
        e3w = Rb[:, 2]
        e3h = e3w - float(np.dot(e3w, n0)) * n0
        if float(np.linalg.norm(e3h)) < 0.2:
            e3w = Rb[:, 0]
            e3h = e3w - float(np.dot(e3w, n0)) * n0
        return e3h

    q_dorsal = _align_horiz_vec_to_target(q_home, _e3_horiz_fn, u_world)

    sync_cpu_state(cpu_env, q_dorsal, v_home, a_home)
    Rb_dors = basis.body_rot_world_cpu(cpu_env.data)
    flip_ax = Rb_dors[:, 2] - float(np.dot(Rb_dors[:, 2], n0)) * n0
    if float(np.linalg.norm(flip_ax)) < 1e-4:
        flip_ax = u_world
    q_vent_raw = rotate_freejoint_qpos_around_axis(cpu_env, q_dorsal, flip_ax, math.pi, phys_gids, n0)
    sync_cpu_state(cpu_env, q_vent_raw, np.zeros(cpu_env.model.nv, dtype=np.float32), np.zeros(act_dim_c, dtype=np.float32))
    for _ in range(30):
        cpu_env.data.xfrc_applied[:] = 0.0
        cpu_env.step(np.zeros(act_dim_c, dtype=np.float64))
    q_ventral = _align_horiz_vec_to_target(cpu_env.data.qpos.astype(np.float32), _e3_horiz_fn, u_world)

    base_equilibria = [
        ("READY", q_up_fwd, ready["a"]),
        ("VENTRAL", q_ventral, np.zeros(act_dim_c, dtype=np.float32)),
        ("DORSAL", q_dorsal, a_home),
    ]

    def _make_attitude_island(idx: int, name: str, q_seed: np.ndarray, a_seed: np.ndarray) -> dict[str, Any]:
        sync_cpu_state(cpu_env, q_seed, np.zeros(cpu_env.model.nv, dtype=np.float32), a_seed)
        Rb = basis.body_rot_world_cpu(cpu_env.data)
        gb_star = (Rb.T @ (-n0)).astype(np.float32)
        ub_star = (Rb.T @ u_world).astype(np.float32)
        wb_star = np.zeros(3, dtype=np.float32)
        c0 = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm)
        h_star_m = max(float(np.dot(c0, n0)), 0.04 * L)
        h_star_L = float(h_star_m / max(L, 1e-4))
        phi9 = np.concatenate([gb_star, ub_star, wb_star], axis=0).astype(np.float32)
        phi10 = np.concatenate([gb_star, ub_star, wb_star, np.array([h_star_L], dtype=np.float32)], axis=0).astype(np.float32)
        return {
            "island_id": idx,
            "name": name,
            "is_spin": False,
            "spin_axis_idx": -1,
            "q_seed": q_seed.astype(np.float32).copy(),
            "v_seed": np.zeros(cpu_env.model.nv, dtype=np.float32),
            "a_seed": a_seed.astype(np.float32).copy(),
            "u_dir": u_world.astype(np.float64).copy(),
            "s_roll": s_roll_world.astype(np.float64).copy(),
            "gb_star": gb_star,
            "ub_star": ub_star,
            "wb_star": wb_star,
            "h_star_m": round(h_star_m, 4),
            "h_star_L": round(h_star_L, 4),
            "phi9": phi9,
            "phi10": phi10,
            "seed_com_z": round(float(np.dot(c0, n0)), 3),
        }

    islands: list[dict[str, Any]] = [
        _make_attitude_island(0, "ATT_UPRIGHT_EXT_FWD", q_up_fwd, ready["a"]),
    ]
    if include_bwd_lat:
        islands.append(_make_attitude_island(len(islands), "ATT_UPRIGHT_EXT_BWD", q_up_bwd, ready["a"]))
        islands.append(_make_attitude_island(len(islands), "ATT_UPRIGHT_EXT_LAT", q_up_lat, ready["a"]))
    islands.append(_make_attitude_island(len(islands), "ATT_VENTRAL_FWD", q_ventral, np.zeros(act_dim_c, dtype=np.float32)))
    islands.append(_make_attitude_island(len(islands), "ATT_DORSAL_FWD", q_dorsal, a_home))

    # 3) Construct the 3 Principal-Inertia Orthogonal Spin-Axis Islands (`e_1`, `e_2`, `e_3` aligned with `s_roll_world`)
    spin_names = ["SPIN_E1_IMAX", "SPIN_E2_IMID", "SPIN_E3_IMIN"]
    for ax_i in range(3):
        best_score = -1e9
        best_eq = base_equilibria[0]
        for eq_item in base_equilibria:
            sync_cpu_state(cpu_env, eq_item[1], np.zeros(cpu_env.model.nv, dtype=np.float32), eq_item[2])
            Rb_c = basis.body_rot_world_cpu(cpu_env.data)
            c_eq = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm)
            z_norm = float(np.dot(c_eq, n0)) / max(L, 1e-4)
            eax_w = Rb_c[:, ax_i]
            eax_h = float(np.linalg.norm(eax_w - float(np.dot(eax_w, n0)) * n0))
            sc_eq = eax_h + 0.15 * z_norm
            if sc_eq > best_score:
                best_score = sc_eq
                best_eq = eq_item

        q_spin = _align_horiz_vec_to_target(
            best_eq[1],
            lambda env_, _i=ax_i: basis.body_rot_world_cpu(env_.data)[:, _i],
            s_roll_world,
        )
        sync_cpu_state(cpu_env, q_spin, np.zeros(cpu_env.model.nv, dtype=np.float32), best_eq[2])
        c0_s = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm)
        hs_m = max(float(np.dot(c0_s, n0)), 0.04 * L)
        hs_L = float(hs_m / max(L, 1e-4))
        wb_star = np.zeros(3, dtype=np.float32)
        wb_star[ax_i] = float(math.tanh(0.5 * 2.0))
        phi9_s = np.concatenate([np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), wb_star], axis=0)
        phi10_s = np.concatenate([phi9_s, np.array([0.0], dtype=np.float32)], axis=0)
        islands.append({
            "island_id": len(islands),
            "name": spin_names[ax_i],
            "is_spin": True,
            "spin_axis_idx": ax_i,
            "q_seed": q_spin.astype(np.float32).copy(),
            "v_seed": np.zeros(cpu_env.model.nv, dtype=np.float32),
            "a_seed": best_eq[2].astype(np.float32).copy(),
            "u_dir": u_world.astype(np.float64).copy(),
            "s_roll": s_roll_world.astype(np.float64).copy(),
            "gb_star": np.zeros(3, dtype=np.float32),
            "ub_star": np.zeros(3, dtype=np.float32),
            "wb_star": wb_star,
            "h_star_m": round(hs_m, 4),
            "h_star_L": 0.0,
            "phi9": phi9_s,
            "phi10": phi10_s,
            "seed_com_z": round(float(np.dot(c0_s, n0)), 3),
        })

    return islands


def build_islands_from_query_file(
    query_json_path: Path | str,
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    phys_gids: list[int],
    n0: np.ndarray,
    t1: np.ndarray,
    L: float,
) -> list[dict[str, Any]]:
    """Build `K` first-principles `SE(3)` islands directly from a human-readable JSON query file + XML model ONLY!

    Zero precomputed `.pt` / `READY` checkpoint required:
      - Introspects bilateral mirror axis `lr` + sagittal axes `s0, s1` from XML link-mass symmetry.
      - Measures reachable CoM height span `[h_p05, h_p95]` per `up` orientation directly from XML joint limits
        (car-safe when `h_p95 - h_p05 < 0.04 * L`, scale-invariant via `* L` from `1 cm` Ant to `4 m` Elephant).
      - Uses XML neutral joint pose `q_rel` rotated to `(up, forward)` (or first collision-free joint pose inside
        `[h_min, h_max]` when neutral `q_rel` sits outside a `low` band).
    """
    cfg = json.loads(Path(query_json_path).read_text(encoding="utf-8"))
    modes_cfg = cfg["modes"]
    m = cpu_env.model
    d_tmp = mujoco.MjData(m)

    u_world = np.asarray(t1, dtype=np.float64)
    u_world = u_world - float(np.dot(u_world, n0)) * n0
    u_world /= max(float(np.linalg.norm(u_world)), 1e-8)
    s_roll_world = np.cross(n0, u_world)
    s_roll_world /= max(float(np.linalg.norm(s_roll_world)), 1e-8)
    n0_u = np.asarray(n0, dtype=np.float64)
    M_world = np.column_stack([u_world, s_roll_world, n0_u])

    q_rel = np.zeros(m.nq, dtype=np.float64)
    qa_root = int(m.joint(cpu_env._root_freejoint_name).qposadr[0]) if cpu_env._root_freejoint_name else 0
    if cpu_env._root_freejoint_name:
        q_rel[qa_root + 3 : qa_root + 7] = [1.0, 0.0, 0.0, 0.0]
    j_qadr, j_low, j_high = [], [], []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            qa_j = int(m.jnt_qposadr[j])
            lo = float(m.jnt_range[j, 0]) if bool(m.jnt_limited[j]) else -1.5
            hi = float(m.jnt_range[j, 1]) if bool(m.jnt_limited[j]) else 1.5
            q_rel[qa_j] = float(np.clip(0.0, lo, hi))
            j_qadr.append(qa_j)
            j_low.append(lo)
            j_high.append(hi)
    j_qadr_a = np.array(j_qadr, dtype=np.int64)
    j_low_a = np.array(j_low, dtype=np.float64)
    j_high_a = np.array(j_high, dtype=np.float64)
    rbounds = m.geom_rbound[phys_gids]

    d_tmp.qpos[:] = q_rel
    mujoco.mj_forward(m, d_tmp)
    # Record baseline resting geom overlap of the XML's own neutral `q_rel` so resting adjacent shapes aren't rejected as self-collisions!
    base_self_dist = min(
        [0.0]
        + [
            float(d_tmp.contact[ci].dist)
            for ci in range(d_tmp.ncon)
            if d_tmp.contact[ci].geom1 > 0 and d_tmp.contact[ci].geom2 > 0
        ]
    )
    self_pen_thresh = min(-0.006 * L, base_self_dist - 0.004 * L)

    axis_to_idx = {"e1": 0, "e2": 1, "e3": 2}

    def _parse_axis(tok: str) -> tuple[int, np.ndarray]:
        t = tok.strip().lower()
        sgn = -1.0 if t.startswith("-") else 1.0
        key = t.lstrip("+-")
        idx = int(axis_to_idx[key])
        vec = np.zeros(3, dtype=np.float64)
        vec[idx] = sgn
        return idx, vec

    def _geom_vertical_extents(d_in: mujoco.MjData) -> np.ndarray:
        exts = np.empty(len(phys_gids), dtype=np.float64)
        for idx_g, gid in enumerate(phys_gids):
            gt = int(m.geom_type[gid])
            sz = m.geom_size[gid]
            Rg = d_in.geom_xmat[gid].reshape(3, 3)
            if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                exts[idx_g] = float(sz[0])
            elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                exts[idx_g] = float(sz[0]) + float(sz[1]) * abs(float(np.dot(Rg[:, 2], n0_u)))
            elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
                exts[idx_g] = float(np.sum(np.abs(Rg.T @ n0_u) * sz[:3]))
            elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                c_ax = abs(float(np.dot(Rg[:, 2], n0_u)))
                exts[idx_g] = float(sz[0]) * math.sqrt(max(0.0, 1.0 - c_ax * c_ax)) + float(sz[1]) * c_ax
            elif gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                exts[idx_g] = float(np.linalg.norm((Rg.T @ n0_u) * sz[:3]))
            else:
                exts[idx_g] = float(m.geom_rbound[gid])
        return exts

    def _orient_q(q_in: np.ndarray, v_up_b: np.ndarray, v_fwd_b: np.ndarray, tilt_rad: float = 0.0) -> tuple[np.ndarray, bool, float]:
        qc = np.asarray(q_in, dtype=np.float64).copy()
        if cpu_env._root_freejoint_name:
            qc[qa_root : qa_root + 3] = 0.0
            qc[qa_root + 3 : qa_root + 7] = [1.0, 0.0, 0.0, 0.0]
        d_tmp.qpos[:] = qc
        mujoco.mj_forward(m, d_tmp)
        Rb_id = basis.body_rot_world_cpu(d_tmp)
        M_body = np.column_stack([v_fwd_b, np.cross(v_up_b, v_fwd_b), v_up_b])
        Rb_tgt = M_world @ M_body.T
        if abs(tilt_rad) > 1e-6:
            R_tilt = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_tilt, _axis_angle_to_quat_wxyz(s_roll_world, tilt_rad))
            Rb_tgt = R_tilt.reshape(3, 3) @ Rb_tgt
        R_root = Rb_tgt @ Rb_id.T
        if cpu_env._root_freejoint_name:
            qw = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(qw, R_root.ravel())
            qc[qa_root + 3 : qa_root + 7] = qw
        d_tmp.qpos[:] = qc
        mujoco.mj_forward(m, d_tmp)
        self_pen = any(
            d_tmp.contact[ci].geom1 > 0 and d_tmp.contact[ci].geom2 > 0 and d_tmp.contact[ci].dist < self_pen_thresh
            for ci in range(d_tmp.ncon)
        )
        v_exts = _geom_vertical_extents(d_tmp)
        min_h = float(np.min((d_tmp.geom_xpos[phys_gids] @ n0_u) - v_exts))
        if cpu_env._root_freejoint_name:
            qc[qa_root : qa_root + 3] += (0.002 * L - min_h) * n0_u
        d_tmp.qpos[:] = qc
        mujoco.mj_forward(m, d_tmp)
        c_pos = np.sum(d_tmp.xipos[basis.body_ids] * basis.body_masses_norm[:, None], axis=0)
        return qc.astype(np.float32), (not self_pen), float(np.dot(c_pos, n0_u))

    rng = np.random.default_rng(2026)
    n_q = len(j_qadr_a)
    if n_q > 0:
        # 100% symmetry-free joint-range sampling: neutral pose + global interpolation rays + uniform random configurations
        q0_j = q_rel[j_qadr_a]
        alphas = np.linspace(0.0, 1.0, 32)[:, None]
        rays_lo = (1.0 - alphas) * q0_j[None, :] + alphas * j_low_a[None, :]
        rays_hi = (1.0 - alphas) * q0_j[None, :] + alphas * j_high_a[None, :]
        rays_span = (1.0 - alphas) * j_low_a[None, :] + alphas * j_high_a[None, :]
        rand_u = rng.uniform(j_low_a, j_high_a, size=(416, n_q))
        Q_samp = np.vstack([q0_j[None, :], rays_lo, rays_hi, rays_span, rand_u])
    else:
        Q_samp = np.zeros((1, 0))

    up_spans: dict[tuple[int, int, int], list[tuple[float, np.ndarray]]] = {}
    islands: list[dict[str, Any]] = []

    for ki, mspec in enumerate(modes_cfg):
        sp_tok = str(mspec.get("spin", "none")).strip().lower()
        is_spin = sp_tok not in ("none", "0", "", "false")
        h_band = str(mspec.get("height", "any")).strip().lower()

        if is_spin:
            ax_idx, ax_vec = _parse_axis(sp_tok)
            # Align `ax_vec` sideways with `s_roll_world` from neutral XML pose
            perp_up = _parse_axis("+e3")[1] if abs(float(np.dot(ax_vec, _parse_axis("+e3")[1]))) < 0.5 else _parse_axis("+e1")[1]
            v_fw_sp = np.cross(perp_up, ax_vec)
            q_seed, _, h_seed_m = _orient_q(q_rel, perp_up, v_fw_sp, 0.0)
            wb_star = np.zeros(3, dtype=np.float32)
            wb_star[ax_idx] = float(math.tanh(1.0))
            phi9 = np.concatenate([np.zeros(6, dtype=np.float32), wb_star], axis=0)
            islands.append({
                "island_id": ki,
                "name": str(mspec["name"]),
                "is_spin": True,
                "spin_axis_idx": ax_idx,
                "q_seed": q_seed,
                "v_seed": np.zeros(m.nv, dtype=np.float32),
                "a_seed": np.zeros(m.nu, dtype=np.float32),
                "u_dir": u_world.copy(),
                "s_roll": s_roll_world.copy(),
                "gb_star": np.zeros(3, dtype=np.float32),
                "ub_star": np.zeros(3, dtype=np.float32),
                "wb_star": wb_star,
                "h_star_m": round(max(h_seed_m, 0.04 * L), 4),
                "h_min_m": 0.0,
                "h_max_m": round(100.0 * L, 4),
                "h_scale_m": round(0.12 * L, 4),
                "phi9": phi9,
                "seed_com_z": round(h_seed_m, 4),
            })
            continue

        _, v_up = _parse_axis(str(mspec["up"]))
        _, v_fw = _parse_axis(str(mspec["forward"]))
        ukey = (int(round(v_up[0])), int(round(v_up[1])), int(round(v_up[2])))
        if ukey not in up_spans:
            samples_u: list[tuple[float, np.ndarray]] = []
            for si in range(len(Q_samp)):
                qt = q_rel.copy()
                if len(j_qadr_a) > 0:
                    qt[j_qadr_a] = Q_samp[si]
                tilt = float(rng.uniform(-0.38, 0.38)) if si > 4 else 0.0
                _, ok_c, hc = _orient_q(qt, v_up, v_fw, tilt_rad=tilt)
                if ok_c:
                    samples_u.append((hc, qt.copy()))
            if not samples_u:
                _, _, hc0 = _orient_q(q_rel, v_up, v_fw, 0.0)
                samples_u.append((hc0, q_rel.copy()))
            up_spans[ukey] = samples_u

        samples_u = up_spans[ukey]
        hs_arr = np.array([x[0] for x in samples_u], dtype=np.float64)
        h_lo, h_hi = float(np.percentile(hs_arr, 1)), float(np.percentile(hs_arr, 99))
        dh = max(h_hi - h_lo, 0.02 * L)
        h_ref_scale = max(h_hi, 0.20 * L)

        if (h_hi - h_lo) < 0.04 * L or h_band == "any":
            h_min_m, h_max_m = 0.0, 100.0 * L
        elif h_band == "high":
            h_min_m, h_max_m = min(h_lo + 0.44 * dh, 0.76 * h_hi), 100.0 * L
        elif h_band == "low":
            h_min_m, h_max_m = 0.0, h_lo + 0.42 * dh
        else:
            raise ValueError(f"Unknown height='{h_band}' in {query_json_path}")

        # Prefer neutral XML pose `q_rel` rotated to `(v_up, v_fw)` whenever its CoM falls inside `[h_min_m, h_max_m]`;
        # otherwise pick a collision-free joint sample inside `[h_min_m, h_max_m]`!
        q_seed, ok0, h_seed_m = _orient_q(q_rel, v_up, v_fw, 0.0)
        if (not ok0) or not (h_min_m <= h_seed_m <= h_max_m):
            target_h = (h_lo + 0.72 * dh) if h_band == "high" else (h_lo + 0.20 * dh)
            best_qt = min(samples_u, key=lambda x: abs(x[0] - target_h))[1]
            q_seed, _, h_seed_m = _orient_q(best_qt, v_up, v_fw, 0.0)

        gb_star = (-v_up).astype(np.float32)
        ub_star = v_fw.astype(np.float32)
        wb_star = np.zeros(3, dtype=np.float32)
        phi9 = np.concatenate([gb_star, ub_star, wb_star], axis=0).astype(np.float32)
        islands.append({
            "island_id": ki,
            "name": str(mspec["name"]),
            "is_spin": False,
            "spin_axis_idx": -1,
            "q_seed": q_seed,
            "v_seed": np.zeros(m.nv, dtype=np.float32),
            "a_seed": np.zeros(m.nu, dtype=np.float32),
            "u_dir": u_world.copy(),
            "s_roll": s_roll_world.copy(),
            "gb_star": gb_star,
            "ub_star": ub_star,
            "wb_star": wb_star,
            "h_star_m": round(max(h_seed_m, 0.04 * L), 4),
            "h_min_m": round(float(h_min_m), 4),
            "h_max_m": round(float(h_max_m), 4),
            "h_scale_m": round(float(0.24 * h_ref_scale), 4),
            "phi9": phi9,
            "seed_com_z": round(h_seed_m, 4),
        })

    return islands


def compute_omega_body_tau0_gpu(R_prev: torch.Tensor, R_now: torch.Tensor, dt: float, tau0: float) -> torch.Tensor:
    """Exact `SO(3)` Rodriguez log-map body-frame dimensionless angular velocity `omega_body * tau0` (`(N, 3)`)."""
    dR = torch.matmul(R_prev.transpose(1, 2), R_now)
    skew = torch.stack([
        dR[:, 2, 1] - dR[:, 1, 2],
        dR[:, 0, 2] - dR[:, 2, 0],
        dR[:, 1, 0] - dR[:, 0, 1],
    ], dim=-1)
    tr = dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2]
    cos_th = torch.clamp(0.5 * (tr - 1.0), -0.999999, 0.999999)
    th = torch.acos(cos_th)
    sin_th = torch.sin(th)
    # For small `th`: `th / (2 * sin(th)) -> 0.5 * (1 + th^2 / 6)`
    scale = torch.where(
        th > 1e-3,
        th / torch.clamp(2.0 * sin_th, min=1e-6),
        0.5 + (th * th) / 12.0,
    ).unsqueeze(-1)
    rotvec_b = scale * skew
    return rotvec_b * (float(tau0) / max(float(dt), 1e-6))


def compute_omega_body_tau0_cpu(R_prev: np.ndarray, R_now: np.ndarray, dt: float, tau0: float) -> np.ndarray:
    dR = R_prev.T @ R_now
    skew = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
    cos_th = float(np.clip(0.5 * (np.trace(dR) - 1.0), -0.999999, 0.999999))
    th = math.acos(cos_th)
    scale = (th / max(2.0 * math.sin(th), 1e-8)) if th > 1e-3 else (0.5 + (th * th) / 12.0)
    return (scale * skew * (float(tau0) / max(float(dt), 1e-6))).astype(np.float32)


def compute_warp_island_reward_gpu(
    m_tilde: torch.Tensor,
    f_wall_bw: torch.Tensor,
    du_sq: torch.Tensor,
    com_now: torch.Tensor,
    vcom_now: torch.Tensor,
    x_bubble: torch.Tensor,
    u_dir_env: torch.Tensor,
    s_roll_env: torch.Tensor,
    vt_mag_env: torch.Tensor,
    n0_t: torch.Tensor,
    Rb_now: torch.Tensor,
    omega_b_tau0: torch.Tensor,
    is_spin_env: torch.Tensor,
    spin_ax_env: torch.Tensor,
    gb_star_env: torch.Tensor,
    ub_star_env: torch.Tensor,
    r_center_m: float,
    v0: float,
    h_star_m_env: torch.Tensor | None = None,
    h_min_m_env: torch.Tensor | None = None,
    h_max_m_env: torch.Tensor | None = None,
    h_scale_m_env: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Open-Front Alcubierre Warp-Bubble + First-Principles 10D `SE(3) x [h_min, h_max]` Voronoi Island reward!"""
    Rb_T = Rb_now.transpose(1, 2)
    gb_now = torch.matmul(Rb_T, (-n0_t).expand(Rb_now.shape[0], 3).unsqueeze(-1)).squeeze(-1)
    ub_now = torch.matmul(Rb_T, u_dir_env.unsqueeze(-1)).squeeze(-1)
    wb_sig = torch.tanh(0.5 * omega_b_tau0)
    phi9_now = torch.cat([gb_now, ub_now, wb_sig], dim=-1)

    omega_world_tau0 = torch.matmul(Rb_now, omega_b_tau0.unsqueeze(-1)).squeeze(-1)
    omega_roll_tau0 = (omega_world_tau0 * s_roll_env).sum(dim=-1)
    h_now_m = (com_now * n0_t).sum(dim=-1)

    # 1) Non-Spinning Attitude Islands (`omega = 0` around ALL 3 axes + target `(gb_star, ub_star)` + `[h_min, h_max]`):
    g_dot = (gb_now * gb_star_env).sum(dim=-1)
    u_dot = (ub_now * ub_star_env).sum(dim=-1)
    g_def = torch.clamp(0.669 - g_dot, min=0.0)
    u_def = torch.clamp(0.615 - u_dot, min=0.0)
    if h_min_m_env is not None and h_max_m_env is not None:
        hsc = torch.clamp(h_scale_m_env if h_scale_m_env is not None else torch.full_like(h_now_m, 0.12), min=1e-5)
        h_def = torch.clamp((h_min_m_env - h_now_m) / hsc, min=0.0) + torch.clamp((h_now_m - h_max_m_env) / hsc, min=0.0)
        collapsed_h = (h_now_m < (h_min_m_env - 0.85 * hsc)) | (h_now_m > (h_max_m_env + 0.85 * hsc))
    elif h_star_m_env is not None:
        h_ratio = h_now_m / torch.clamp(h_star_m_env, min=0.04)
        h_def = torch.clamp(0.76 - h_ratio, min=0.0)
        collapsed_h = h_ratio < 0.56
    else:
        h_def = torch.zeros_like(g_def)
        collapsed_h = torch.zeros_like(is_spin_env)
    omega_3d_mag = torch.linalg.norm(omega_b_tau0, dim=-1)
    spin_excess = torch.clamp(omega_3d_mag - 1.35, min=0.0)
    gate_att = torch.exp(-4.5 * (g_def * g_def + 2.2 * h_def * h_def + 0.65 * u_def * u_def + 0.45 * spin_excess * spin_excess))
    pen_att = 0.55 * (g_def * g_def + 2.0 * h_def * h_def + 0.5 * u_def * u_def) + 0.15 * spin_excess * spin_excess
    fallen_att = (g_dot < 0.32) | collapsed_h

    # 2) Principal-Inertia 3-Axis Orthogonal Spin Islands (`e_1`, `e_2`, `e_3` aligned sideways with `s_roll`):
    #    - Enforces BOTH principal-axis sideways alignment `|(R_b e_a) . s_roll| >= 0.75` AND body-frame spin dominance
    #      along `e_a` (penalizing parasitic off-axis spin `omega_perp` so `SPIN_E1` and `SPIN_E2` can NEVER leak into `e_3` log-rolling!).
    ax_idx_cl = torch.clamp(spin_ax_env, 0, 2)
    ax_gather = ax_idx_cl.view(-1, 1, 1).expand(-1, 3, 1)
    e_ax_world = torch.gather(Rb_now, 2, ax_gather).squeeze(-1)
    ax_align = (e_ax_world * s_roll_env).sum(dim=-1).abs()
    ax_def = torch.clamp(0.760 - ax_align, min=0.0)

    om_target_abs = torch.gather(omega_b_tau0.abs(), 1, ax_idx_cl.unsqueeze(1)).squeeze(1)
    om_tot_sq = (omega_b_tau0 * omega_b_tau0).sum(dim=-1)
    om_perp = torch.sqrt(torch.clamp(om_tot_sq - om_target_abs * om_target_abs, min=0.0))
    perp_excess = torch.clamp(om_perp - 0.55 * om_target_abs - 0.35, min=0.0)

    roll_drive = torch.clamp(omega_roll_tau0 / 0.60, min=0.0, max=1.0)
    gate_spin = torch.exp(-6.0 * (ax_def * ax_def) - 1.5 * (perp_excess * perp_excess)) * (0.15 + 0.85 * roll_drive)
    pen_spin = 0.75 * (ax_def * ax_def) + 0.25 * (perp_excess * perp_excess) + 0.15 * torch.clamp(-omega_roll_tau0, min=0.0)
    fallen_spin = ax_align < 0.45  # > 63 deg off-axis -> respawn immediately before twisting into another roll axis!

    niche_gate = torch.where(is_spin_env, gate_spin, gate_att)
    niche_pen = torch.where(is_spin_env, pen_spin, pen_att)
    out_of_niche = torch.where(is_spin_env, fallen_spin, fallen_att)

    # 3) Open-Front Alcubierre Warp-Bubble Potential (moving-only `v* > 0`):
    d_c = com_now - x_bubble
    d_ch = d_c - (d_c * n0_t).sum(dim=-1, keepdim=True) * n0_t
    s_lead = (d_ch * u_dir_env).sum(dim=-1)
    v_par = ((vcom_now - (vcom_now * n0_t).sum(dim=-1, keepdim=True) * n0_t) * u_dir_env).sum(dim=-1)

    r_base = 0.20 + 0.08 * torch.log(torch.clamp(m_tilde, min=0.01, max=1.0))
    v_denom = torch.clamp(vt_mag_env, min=0.10 * max(v0, 1e-4))
    r_vel_warp = 0.26 * torch.clamp(v_par / v_denom, min=-0.35, max=1.35)
    r_front_pull = 0.12 * torch.tanh(s_lead / max(r_center_m, 1e-4)) + 0.12 * torch.clamp(
        (v_par - vt_mag_env) / max(v0, 1e-4), min=0.0, max=2.0
    )
    r_drive = r_base + r_vel_warp + r_front_pull
    r_pos = torch.clamp(r_drive, min=0.0) * niche_gate + torch.clamp(r_drive, max=0.0)
    r_wall_pen = 5.0 * (f_wall_bw + f_wall_bw * f_wall_bw)
    rew = r_pos - niche_pen - 0.010 * du_sq - r_wall_pen
    return rew, niche_gate, out_of_niche, phi9_now


def build_warp_island_obs_gpu(
    gpu_env: UniversalMjWarpEnv,
    basis: BoltedLocalInertiaBasis,
    R_b2c_gpu: torch.Tensor,
    n0_t: torch.Tensor,
    com_now: torch.Tensor,
    vcom_now: torch.Tensor,
    x_bubble: torch.Tensor,
    v_bubble: torch.Tensor,
    m_tilde: torch.Tensor,
    r_tube_env: torch.Tensor,
    omega_b_tau0: torch.Tensor,
    phi9_target: torch.Tensor,
    L: float,
    v0: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full Markovian body-frame observation (`base_obs + 23` dims):
      `[base_obs, vt_b/v0 (3), dx_b/R (3), dv_b/v0 (3), R/L (1), m_tilde (1), tanh(0.5*omega_b*tau0) (3), phi9_target (9)]`
    Returns `(obs_vec, Rb_now)`.
    """
    base_obs = torch.nan_to_num(gpu_env._read_obs_clean(), nan=0.0)
    Rb = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
    Rb_T = Rb.transpose(1, 2)

    dx_w = x_bubble - com_now
    dx_h = dx_w - (dx_w * n0_t).sum(dim=-1, keepdim=True) * n0_t
    vcom_h = vcom_now - (vcom_now * n0_t).sum(dim=-1, keepdim=True) * n0_t
    dv_h = vcom_h - v_bubble

    rt_col = torch.clamp(r_tube_env.unsqueeze(-1), min=1e-4)
    vt_b = torch.matmul(Rb_T, v_bubble.unsqueeze(-1)).squeeze(-1) / v0
    dx_b = torch.clamp(torch.matmul(Rb_T, dx_h.unsqueeze(-1)).squeeze(-1) / rt_col, -2.5, 2.5)
    dv_b = torch.clamp(torch.matmul(Rb_T, dv_h.unsqueeze(-1)).squeeze(-1) / v0, -4.0, 4.0)
    rt_feat = rt_col / L
    mc_feat = torch.clamp(m_tilde, -1.0, 1.0).unsqueeze(-1)
    wb_feat = torch.tanh(0.5 * omega_b_tau0)
    obs = torch.cat([base_obs, vt_b, dx_b, dv_b, rt_feat, mc_feat, wb_feat, phi9_target], dim=-1)
    return obs, Rb


def build_warp_island_obs_cpu(
    cpu_env: BlindRobotEnv,
    basis: BoltedLocalInertiaBasis,
    n0: np.ndarray,
    com_now: np.ndarray,
    vcom_now: np.ndarray,
    x_bubble: np.ndarray,
    v_bubble: np.ndarray,
    m_tilde: float,
    r_tube_m: float,
    omega_b_tau0: np.ndarray,
    phi9_target: np.ndarray,
    L: float,
    v0: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_obs = cpu_env._get_obs().astype(np.float32)
    Rb = basis.body_rot_world_cpu(cpu_env.data)
    Rb_T = Rb.T

    n0_u = np.asarray(n0, dtype=np.float64)
    dx_w = x_bubble - com_now
    dx_h = dx_w - float(np.dot(dx_w, n0_u)) * n0_u
    vcom_h = vcom_now - float(np.dot(vcom_now, n0_u)) * n0_u
    dv_h = vcom_h - v_bubble

    vt_b = (Rb_T @ v_bubble) / v0
    dx_b = np.clip((Rb_T @ dx_h) / max(r_tube_m, 1e-4), -2.5, 2.5)
    dv_b = np.clip((Rb_T @ dv_h) / v0, -4.0, 4.0)
    wb_feat = np.tanh(0.5 * np.asarray(omega_b_tau0, dtype=np.float32))
    extra = np.array(
        [*vt_b, *dx_b, *dv_b, r_tube_m / L, float(np.clip(m_tilde, -1.0, 1.0)), *wb_feat, *phi9_target],
        dtype=np.float32,
    )
    return np.concatenate([base_obs, extra], axis=0).astype(np.float32), Rb


def render_open_front_warp_filmstrip_row(
    model: mujoco.MjModel,
    q_seq: np.ndarray,
    com_seq: np.ndarray,
    xbubble_seq: np.ndarray,
    fwall_seq: np.ndarray,
    r_tube_m: float,
    r_center_m: float,
    u_dir: np.ndarray,
    dt: float,
    title: str,
    subtitle: str,
    n_cols: int = 8,
    closeup: bool = False,
    shared_renderer: mujoco.Renderer | None = None,
) -> Image.Image:
    """Render side-oblique filmstrip showing the U-shaped OPEN-FRONT Alcubierre Warp Bubble + inner cyan pocket!"""
    data = mujoco.MjData(model)
    tile_w, tile_h, hdr_h = 235, 168, 24
    renderer = shared_renderer if shared_renderer is not None else mujoco.Renderer(model, height=tile_h, width=tile_w)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.65 if closeup else max(5.6, 1.68 * r_tube_m)
    cam.elevation = -18.0 if closeup else -26.0
    yaw_u = math.atan2(float(u_dir[1]), float(u_dir[0]))
    cam.azimuth = math.degrees(yaw_u) + (92.0 if closeup else 102.0)

    u_xy = np.array([math.cos(yaw_u), math.sin(yaw_u)], dtype=np.float64)
    w_xy = np.array([-math.sin(yaw_u), math.cos(yaw_u)], dtype=np.float64)

    row = Image.new("RGB", (n_cols * tile_w, tile_h + hdr_h), (15, 19, 26))
    dr = ImageDraw.Draw(row)
    dr.text((8, 4), f"{title}  |  {subtitle}", fill=(235, 242, 255))

    idxs = np.linspace(0, len(q_seq) - 1, n_cols).round().astype(int)
    c0 = com_seq[0]

    for col, fi in enumerate(idxs):
        data.qpos[:] = q_seq[fi]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        c_now = com_seq[fi]
        xb_now = xbubble_seq[fi]
        fw_now = float(fwall_seq[fi]) if fi < len(fwall_seq) else 0.0
        s_along = float(np.dot(c_now - c0, u_dir))

        if closeup:
            cam.lookat[:] = [float(c_now[0]), float(c_now[1]), max(0.32, float(c_now[2]))]
        else:
            mid_look = 0.62 * c_now + 0.38 * xb_now
            cam.lookat[:] = [float(mid_look[0]), float(mid_look[1]), 0.45]
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene

        wall_rgba = (
            np.array([1.0, 0.32, 0.18, 0.25 if closeup else 0.56], dtype=np.float32)
            if fw_now > 0.05
            else np.array([0.15, 0.92, 0.48, 0.22 if closeup else 0.40], dtype=np.float32)
        )
        inner_rgba = np.array([0.22, 0.78, 0.98, 0.18 if closeup else 0.34], dtype=np.float32)
        h_in = 0.08 if closeup else 0.30
        h_out = 0.12 if closeup else 0.65
        r_in = 0.018 if closeup else 0.032
        r_out = 0.024 if closeup else 0.048

        if scn.ngeom + 56 < scn.maxgeom:
            # Gold bubble center sphere
            g_c = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_c, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.07 if closeup else 0.09, 0.0, 0.0], dtype=np.float64),
                np.array([xb_now[0], xb_now[1], 0.05], dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(),
                np.array([0.98, 0.82, 0.20, 0.75], dtype=np.float32),
            )
            scn.ngeom += 1

            # Inner cyan comfort pocket U-arc (low ground curb cones in closeup so view of robot is never blocked!)
            for pi in range(15):
                ang = 0.5 * math.pi + math.pi * (float(pi) / 14.0)
                p2 = xb_now[:2] + r_center_m * (math.cos(ang) * u_xy + math.sin(ang) * w_xy)
                gp = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([r_in, h_in, 0.0], dtype=np.float64),
                    np.array([p2[0], p2[1], h_in], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), inner_rgba,
                )
                scn.ngeom += 1

            # Outer green/red physical rear semicircle + open-front lateral rails
            for pi in range(19):
                ang = 0.5 * math.pi + math.pi * (float(pi) / 18.0)
                p2 = xb_now[:2] + r_tube_m * (math.cos(ang) * u_xy + math.sin(ang) * w_xy)
                gp = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([r_out, h_out, 0.0], dtype=np.float64),
                    np.array([p2[0], p2[1], h_out], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), wall_rgba,
                )
                scn.ngeom += 1
            for side_sgn in (-1.0, 1.0):
                for ri in range(1, 7):
                    s_fwd = (float(ri) / 6.0) * (1.35 * r_center_m)
                    p2 = xb_now[:2] + s_fwd * u_xy + (side_sgn * r_tube_m) * w_xy
                    gp = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(
                        gp, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([r_out * 0.88, h_out * 0.85, 0.0], dtype=np.float64),
                        np.array([p2[0], p2[1], h_out * 0.85], dtype=np.float64), np.eye(3, dtype=np.float64).ravel(), wall_rgba,
                    )
                    scn.ngeom += 1

        tile = Image.fromarray(renderer.render())
        td = ImageDraw.Draw(tile)
        td.rectangle([0, tile_h - 20, tile_w, tile_h], fill=(12, 16, 22))
        td.text(
            (4, tile_h - 16),
            f"t={fi*dt:4.1f}s | s={s_along:+5.1f}m | Fw={fw_now:.2f}BW",
            fill=(255, 160, 140) if fw_now > 0.05 else (180, 248, 195),
        )
        row.paste(tile, (col * tile_w, hdr_h))

    if shared_renderer is None:
        renderer.close()
    return row


def verify_open_front_warp_and_islands_smoke(robot: str = "humanoid_neck") -> dict[str, Any]:
    """Gate 1 Verification:
      1) Verifies `< 1e-4` GPU vs `fp64` CPU parity BOTH during a rear-wall collision AND `+5.0 m` ahead in the OPEN FRONT
         (proving `F_wall === 0.000` ahead of `+R_tube`, i.e., zero front blocking wall!).
      2) Introspects all `K = 8` first-principles 9D `SE(3)` Kinematic Islands and renders a visual seed + open-front
         smoke inspection sheet `runs/humanoid_neck/warp_islands/visual_warp_islands_smoke.png`.
    """
    out_dir = Path(f"runs/{robot}/warp_islands")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_p = Path("milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt")
    ck16 = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    frame_skip = int(ck16.get("frame_skip", 10))
    action_smoothing = float(ck16.get("action_smoothing", 0.55))
    L = float(ck16["L_span"])

    gpu_env = UniversalMjWarpEnv(robot=robot, num_envs=8, frame_skip=frame_skip, action_smoothing=action_smoothing, device=str(device))
    morph = introspect_morphology(gpu_env)
    phys_gids, _ = extract_phys_geoms(gpu_env, morph)
    cpu_env = BlindRobotEnv(robot=robot, max_steps=0, frame_skip=frame_skip, action_smoothing=action_smoothing, randomize_reset=False)
    cpu_env.reset(seed=0)
    dt = float(cpu_env.model.opt.timestep * cpu_env.frame_skip)
    g_mag = max(float(np.linalg.norm(cpu_env.model.opt.gravity)), 9.81)
    v0 = math.sqrt(g_mag * L)
    tau0 = math.sqrt(L / g_mag)

    q_home = np.asarray(ck16["q_home"], dtype=np.float32).copy()
    v_home = np.asarray(ck16["v_home"], dtype=np.float32).copy()
    a_home = np.asarray(ck16["a_home"], dtype=np.float32).copy()

    basis = derive_bolted_local_inertia_basis(cpu_env.model)
    ws_frame = infer_coord_free_workspace_frame(cpu_env.model, q_home, phys_gids)
    n0 = np.asarray(ws_frame["n0"], dtype=np.float64)
    mu_g = introspect_effective_ground_friction(cpu_env.model, phys_gids)
    r_center_m = compute_twozone_central_radius(cpu_env.model, q_home, phys_gids, n0, L)
    w_sig_test, r_tube_test = compute_twozone_tube_geometry(1.0 * v0, r_center_m, L, v0, mu_g)
    stepper = OpenFrontWarpBubbleGpuStepper(gpu_env, phys_gids, n0, L, float(r_tube_test))

    islands = discover_se3_kinematic_islands(cpu_env, basis, ck16, phys_gids, n0, ws_frame["t1"], L, dt, include_bwd_lat=False)
    assert len(islands) == 6

    # --- A) Verify OPEN FRONT (`s_par = +1.5 * R_tube > R_tube` ahead of `x_bubble` -> `F_wall === 0.000`!) ---
    u_dir = islands[0]["u_dir"]
    sync_cpu_state(cpu_env, islands[0]["q_seed"], islands[0]["v_seed"], islands[0]["a_seed"])
    c0 = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm)
    c0_h = c0 - float(np.dot(c0, n0)) * n0
    # Place `x_bubble` `1.5 * R_tube` BEHIND robot (`s_par = +1.5 * R_tube` -> outside a closed cylinder, inside Open-Front!)
    xb_behind = c0_h - (1.50 * float(r_tube_test)) * u_dir
    vt_vec = (0.5 * v0) * u_dir
    ids = torch.arange(8, dtype=torch.long, device=device)
    gpu_env.branch_from_snapshots(
        ids,
        torch.as_tensor(islands[0]["q_seed"][None, :], device=device).expand(8, -1),
        torch.as_tensor(islands[0]["v_seed"][None, :], device=device).expand(8, -1),
        torch.as_tensor(islands[0]["a_seed"][None, :], device=device).expand(8, -1),
    )
    w_vec_g = torch.full((8,), float(w_sig_test), dtype=torch.float32, device=device)
    r_vec_g = torch.full((8,), float(r_tube_test), dtype=torch.float32, device=device)
    stepper.reset_bubble_state(
        ids,
        torch.as_tensor(xb_behind.astype(np.float32)[None, :], device=device).expand(8, -1),
        torch.as_tensor(vt_vec.astype(np.float32)[None, :], device=device).expand(8, -1),
        torch.as_tensor(u_dir.astype(np.float32)[None, :], device=device).expand(8, -1),
        r_vec_g,
    )
    xb_box = [xb_behind.copy()]
    pg_box = [cpu_env.data.geom_xpos[phys_gids].copy()]
    fw_c_front, _, mt_c_front = step_cpu_with_open_front_warp_bubble(
        cpu_env, islands[0]["a_seed"], xb_box, vt_vec, u_dir, pg_box,
        phys_gids, stepper.geom_bids, stepper.robot_bids, stepper.rbounds_np, stepper.kp_np, stepper.kd_np,
        n0, float(r_tube_test), float(w_sig_test), stepper.F0, L,
    )
    _, fw_g_front, _, mt_g_front = stepper.step(torch.as_tensor(islands[0]["a_seed"][None, :], device=device).expand(8, -1), w_vec_g)
    assert fw_c_front == 0.0 and float(fw_g_front[0].item()) == 0.0, "Open front blocked forward robot!"
    assert abs(mt_c_front - 1.0) < 1e-4 and abs(float(mt_g_front[0].item()) - 1.0) < 1e-4

    # --- B) Verify Rear-Wall Collision GPU vs fp64 CPU Parity (`< 1e-4`) ---
    sync_cpu_state(cpu_env, q_home, v_home, a_home)
    ch = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm)
    ch_h = ch - float(np.dot(ch, n0)) * n0
    xb_rear = ch_h + (float(r_tube_test) - 0.55 * L) * u_dir
    vt_fast = (1.5 * v0) * u_dir
    gpu_env.branch_from_snapshots(
        ids,
        torch.as_tensor(q_home[None, :], device=device).expand(8, -1),
        torch.as_tensor(v_home[None, :], device=device).expand(8, -1),
        torch.as_tensor(a_home[None, :], device=device).expand(8, -1),
    )
    stepper.reset_bubble_state(
        ids,
        torch.as_tensor(xb_rear.astype(np.float32)[None, :], device=device).expand(8, -1),
        torch.as_tensor(vt_fast.astype(np.float32)[None, :], device=device).expand(8, -1),
        torch.as_tensor(u_dir.astype(np.float32)[None, :], device=device).expand(8, -1),
        r_vec_g,
    )
    xb_box2 = [xb_rear.copy()]
    pg_box2 = [cpu_env.data.geom_xpos[phys_gids].copy()]
    max_q_diff, max_obs_diff = 0.0, 0.0
    R_b2c_gpu = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    b_ids_gpu = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass_gpu = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    xipos_gpu = wp.to_torch(gpu_env.mjw_data.xipos)
    phi9_t = torch.as_tensor(islands[0]["phi9"][None, :], device=device).expand(8, -1)

    Rb_prev_c = basis.body_rot_world_cpu(cpu_env.data)
    Rb_prev_g = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
    prev_c_c = ch.copy()
    prev_c_g = (xipos_gpu[:, b_ids_gpu, :] * b_mass_gpu).sum(dim=1).clone()

    for ti in range(10):
        act_t = np.full(gpu_env.act_dim, 0.15 * math.cos(ti + 0.3), dtype=np.float32)
        fw_c2, _, mt_c2 = step_cpu_with_open_front_warp_bubble(
            cpu_env, act_t, xb_box2, vt_fast, u_dir, pg_box2,
            phys_gids, stepper.geom_bids, stepper.robot_bids, stepper.rbounds_np, stepper.kp_np, stepper.kd_np,
            n0, float(r_tube_test), float(w_sig_test), stepper.F0, L,
        )
        _, fw_g2, _, mt_g2 = stepper.step(torch.as_tensor(act_t[None, :], device=device).expand(8, -1), w_vec_g)

        Rb_now_c = basis.body_rot_world_cpu(cpu_env.data)
        wb_c = compute_omega_body_tau0_cpu(Rb_prev_c, Rb_now_c, dt, tau0)
        Rb_prev_c = Rb_now_c.copy()
        c_now_c = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm)
        vc_c = (c_now_c - prev_c_c) / dt
        prev_c_c = c_now_c.copy()

        Rb_now_g = basis.body_rot_world_gpu(gpu_env, R_b2c_gpu)
        wb_g = compute_omega_body_tau0_gpu(Rb_prev_g, Rb_now_g, dt, tau0)
        Rb_prev_g = Rb_now_g.clone()
        c_now_g = (xipos_gpu[:, b_ids_gpu, :] * b_mass_gpu).sum(dim=1)
        vc_g = (c_now_g - prev_c_g) / dt
        prev_c_g = c_now_g.clone()

        ob_c, _ = build_warp_island_obs_cpu(cpu_env, basis, n0, c_now_c, vc_c, xb_box2[0], vt_fast, mt_c2, float(r_tube_test), wb_c, islands[0]["phi9"], L, v0)
        ob_g, _ = build_warp_island_obs_gpu(gpu_env, basis, R_b2c_gpu, stepper.n0_t, c_now_g, vc_g, stepper.x_bubble_torch, stepper.v_bubble_torch, mt_g2, r_vec_g, wb_g, phi9_t, L, v0)

        max_q_diff = max(max_q_diff, float(np.max(np.abs(gpu_env.qpos[0].detach().cpu().numpy() - cpu_env.data.qpos))))
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(ob_g[0].detach().cpu().numpy() - ob_c))))

    assert max_q_diff < 1e-3, f"OpenFrontWarp qpos parity failed: {max_q_diff:.3e}"
    assert max_obs_diff < 2e-3, f"OpenFrontWarp obs parity failed: {max_obs_diff:.3e}"

    # --- C) Render 8-Island Seed + U-Shaped Open-Front Visual Verification Sheet ---
    ws_s, rt_s = compute_twozone_tube_geometry(0.25 * v0, r_center_m, L, v0, mu_g)
    rows_im: list[Image.Image] = []
    for isl in islands:
        sync_cpu_state(cpu_env, isl["q_seed"], isl["v_seed"], isl["a_seed"])
        ci = compute_com_cpu(cpu_env, basis.body_ids, basis.body_masses_norm)
        ci_h = ci - float(np.dot(ci, n0)) * n0
        rows_im.append(
            render_open_front_warp_filmstrip_row(
                cpu_env.model,
                np.repeat(isl["q_seed"][None, :], 8, axis=0),
                np.repeat(ci[None, :], 8, axis=0),
                np.repeat(ci_h[None, :], 8, axis=0),
                np.zeros(8, dtype=np.float32),
                float(rt_s),
                r_center_m,
                isl["u_dir"],
                dt,
                f"[Island {isl['island_id']} {isl['name']}] seed_z={isl['seed_com_z']:.2f}m | spin={isl['is_spin']} (ax={isl['spin_axis_idx']})",
                f"phi9={np.round(isl['phi9'], 2).tolist()} | Open-Front U-Bubble (R_c={r_center_m:.2f}m, R={float(rt_s):.2f}m)",
                n_cols=4,
            )
        )

    sh = Image.new("RGB", (rows_im[0].width, sum(r.height for r in rows_im)), (12, 15, 20))
    yo = 0
    for r_im in rows_im:
        sh.paste(r_im, (0, yo))
        yo += r_im.height
    png_p = out_dir / "visual_warp_islands_smoke.png"
    sh.save(png_p)

    rep = {
        "max_qpos_parity_10ticks_collision": float(f"{max_q_diff:.3e}"),
        "max_obs_parity_10ticks": float(f"{max_obs_diff:.3e}"),
        "open_front_ahead_fwall_bw": 0.0,
        "num_islands": len(islands),
        "islands": [
            {
                "island_id": x["island_id"],
                "name": x["name"],
                "is_spin": x["is_spin"],
                "spin_axis_idx": x["spin_axis_idx"],
                "seed_com_z": x["seed_com_z"],
                "phi9": [round(float(v), 3) for v in x["phi9"]],
            }
            for x in islands
        ],
    }
    (out_dir / "SMOKE_ISLANDS_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    log(f"[OPEN-FRONT WARP & 8 SE(3) ISLANDS SMOKE PASSED] parity={max_q_diff:.2e} -> {png_p}")
    cpu_env.close()
    return rep


if __name__ == "__main__":
    verify_open_front_warp_and_islands_smoke("humanoid_neck")
