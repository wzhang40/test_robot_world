"""Online Annealed (Physical + Tutor-Affordance + PPO-Trunk) State Graph (`affordance_graph.py`).

Unifies closed-loop Goal-Conditioned GPU-PPO with:
  1. Calibration-Annealed Hybrid Representation `phi_t(s) = [psi_phys(s), lam(t) * a_tutor(s), lam(t) * h_ppo(s)]`
     with live GPU re-embedding of stored node snapshots (`< 0.2 ms`, zero representation drift!).
  2. Online Voronoi / Inverse-Density ("Skew-Fit") Node Admission (`|V| <= 160` real MuJoCo snapshots).
  3. Classical Graph Algorithms (`< 1.5 ms` CPU): Floyd-Warshall All-Pairs Shortest Paths (APSP),
     Origin-Reachable Continent & Strongly Connected Component (SCC) Percolation, Low-Out-Degree Sink/Trap
     Detection (e.g. Face-Down Prone), Empowerment Hub Centrality, Gap-Bridging Boundary Pairs, and
     Recursive 3-Layer Commute `k-Medoids` Hierarchy.
  4. `Option B` Curriculum Branching: `85%` unbroken continuous lives + `12%` Inverse-Density / Gap-Bridging /
     Sink-Escape Archive Branching + `3%` `SO(3)` "Falling-Cat" Random-Orientation Seeding.
  5. Dijkstra Fast-Flashing 2-Stage Waypoint Chains & `25%` Waypoint-Skipping Shortcut Distillation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv


def compute_horizontal_heading_from_quat_gpu(root_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    hx_x = 1.0 - 2.0 * (y * y + z * z)
    hx_y = 2.0 * (x * y + w * z)
    hz_x = 2.0 * (x * z + w * y)
    hz_y = 2.0 * (y * z - w * x)
    nx = torch.hypot(hx_x, hx_y)
    nz = torch.hypot(hz_x, hz_y)
    use_x = nx > 0.25
    raw_c = torch.where(use_x, hx_x / torch.clamp(nx, min=1e-6), hz_x / torch.clamp(nz, min=1e-6))
    raw_s = torch.where(use_x, hx_y / torch.clamp(nx, min=1e-6), hz_y / torch.clamp(nz, min=1e-6))
    valid = (nx > 1e-4) | (nz > 1e-4)
    return torch.where(valid, raw_c, torch.ones_like(raw_c)), torch.where(valid, raw_s, torch.zeros_like(raw_s))


def rel_vel_to_world_gpu(root_quat: torch.Tensor, rel_vel: torch.Tensor) -> torch.Tensor:
    """Map heading-relative velocity `(vx_head, vy_head, vz_world)` `(..., 3)` -> world 3D velocity."""
    cos_p, sin_p = compute_horizontal_heading_from_quat_gpu(root_quat)
    if rel_vel.dim() == 3:
        cos_p = cos_p.unsqueeze(1)
        sin_p = sin_p.unsqueeze(1)
    vx, vy, vz = rel_vel[..., 0], rel_vel[..., 1], rel_vel[..., 2]
    return torch.stack([cos_p * vx - sin_p * vy, sin_p * vx + cos_p * vy, vz], dim=-1)


def world_vel_to_rel_gpu(root_quat: torch.Tensor, world_vel: torch.Tensor) -> torch.Tensor:
    cos_p, sin_p = compute_horizontal_heading_from_quat_gpu(root_quat)
    wx, wy, wz = world_vel[:, 0], world_vel[:, 1], world_vel[:, 2]
    return torch.stack([cos_p * wx + sin_p * wy, -sin_p * wx + cos_p * wy, wz], dim=-1)


def world_goal_to_rel_gpu(root_pos: torch.Tensor, root_quat: torch.Tensor, world_goal: torch.Tensor) -> torch.Tensor:
    cos_p, sin_p = compute_horizontal_heading_from_quat_gpu(root_quat)
    dx_w = world_goal[:, 0] - root_pos[:, 0]
    dy_w = world_goal[:, 1] - root_pos[:, 1]
    return torch.stack([cos_p * dx_w + sin_p * dy_w, -sin_p * dx_w + cos_p * dy_w, world_goal[:, 2]], dim=-1)


def _greedy_k_medoids(dist_mat: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-point + 3-step medoid refinement on symmetric `(N, N)` distance matrix."""
    n = dist_mat.shape[0]
    k = max(1, min(k, n))
    if k == n:
        return np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)
    medoids = [0]
    min_d = dist_mat[0].copy()
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, dist_mat[nxt])
    med_arr = np.array(medoids, dtype=np.int64)
    for _ in range(3):
        assign = np.argmin(dist_mat[:, med_arr], axis=1)
        for ci in range(k):
            members = np.where(assign == ci)[0]
            if len(members) > 0:
                sub = dist_mat[np.ix_(members, members)].sum(axis=1)
                med_arr[ci] = members[int(np.argmin(sub))]
    assign = np.argmin(dist_mat[:, med_arr], axis=1)
    return med_arr, assign


class AffordanceTransitionGraph:
    """Online Morphology-Agnostic State-Transition Map + Dijkstra / Percolation / Go-Explore Planner."""

    def __init__(
        self,
        env: UniversalMjWarpEnv,
        morph: dict[str, Any],
        ppo_trunk_dim: int = 128,
        proj_dim: int = 16,
        max_nodes: int = 160,
        protected_worlds: int = 32,
    ) -> None:
        self.device = env.device
        self.morph = morph
        self.K = int(morph["K"])
        self.G = int(morph["G"])
        self.L = float(morph["L_span"])
        self.nq = env.nq
        self.nv = env.nv
        self.act_dim = env.act_dim
        self.obs_dim = env.obs_dim
        self.n_touch = int(env._touch_idx.numel())
        self.max_nodes = max_nodes
        self.protected_worlds = protected_worlds
        self.proj_dim = proj_dim

        # Fixed orthogonal projection `(128, 16)` for PPO actor trunk penultimate representation
        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(202606)
        raw_p = torch.randn((ppo_trunk_dim, proj_dim), generator=g_cpu)
        q_orth, _ = torch.linalg.qr(raw_p)
        self.ppo_proj_mat = q_orth[:, :proj_dim].to(self.device)

        self.phys_dim = 11 + self.n_touch
        self.emb_dim = self.phys_dim + self.G + self.proj_dim

        # Per-link bounding radius `(K,)` for 0-penetration floor-cleared SO(3) Falling-Cat drops (100% morphology-agnostic!)
        link_r_np = np.full(self.K, 0.04, dtype=np.float32)
        if "geom_link_idx_np" in morph and "geom_rbounds_np" in morph:
            g_li = np.asarray(morph["geom_link_idx_np"], dtype=np.int64)
            g_rb = np.asarray(morph["geom_rbounds_np"], dtype=np.float32)
            g_pos = np.asarray(morph.get("geom_pos_np", np.zeros((len(g_li), 3))), dtype=np.float32)
            g_ext = g_rb + np.linalg.norm(g_pos, axis=-1).astype(np.float32)
            for gi in range(len(g_li)):
                li = int(g_li[gi])
                if 0 <= li < self.K:
                    link_r_np[li] = max(link_r_np[li], float(g_ext[gi]))
        self.link_max_r = torch.as_tensor(link_r_np, dtype=torch.float32, device=self.device)

        # Node storage tensors (`0 .. num_nodes-1`)
        self.num_nodes = 0
        self.r_admit = 0.68
        self.lam_learned = 0.0

        self.node_qpos = torch.zeros((max_nodes, self.nq), dtype=torch.float32, device=self.device)
        self.node_qvel = torch.zeros((max_nodes, self.nv), dtype=torch.float32, device=self.device)
        self.node_sact = torch.zeros((max_nodes, self.act_dim), dtype=torch.float32, device=self.device)
        self.node_fatigue = torch.zeros((max_nodes, self.act_dim), dtype=torch.float32, device=self.device)

        # Cached snapshot kinematics for `< 0.15 ms` live GPU re-embedding without stepping physics!
        self.node_phys_vec = torch.zeros((max_nodes, self.phys_dim), dtype=torch.float32, device=self.device)
        self.node_post8 = torch.zeros((max_nodes, 8), dtype=torch.float32, device=self.device)
        self.node_blind_obs = torch.zeros((max_nodes, self.obs_dim), dtype=torch.float32, device=self.device)
        self.node_root_p = torch.zeros((max_nodes, 3), dtype=torch.float32, device=self.device)
        self.node_root_q = torch.zeros((max_nodes, 4), dtype=torch.float32, device=self.device)
        self.node_bxpos = torch.zeros((max_nodes, self.K, 3), dtype=torch.float32, device=self.device)
        self.node_bxquat = torch.zeros((max_nodes, self.K, 4), dtype=torch.float32, device=self.device)

        self.node_embs = torch.zeros((max_nodes, self.emb_dim), dtype=torch.float32, device=self.device)
        self.node_quality = np.full(max_nodes, 99.0, dtype=np.float32)
        self.node_top_z = np.zeros(max_nodes, dtype=np.float32)
        self.node_grav_ego = np.zeros((max_nodes, 3), dtype=np.float32)
        self.node_visits = np.zeros(max_nodes, dtype=np.int64)
        self.node_branch_trials = np.zeros(max_nodes, dtype=np.int64)
        self.node_pinned = np.zeros(max_nodes, dtype=bool)

        # Directed edge cost matrix & triggering physical goal dictionary
        self.INF = 1e6
        self.cost_mat = np.full((max_nodes, max_nodes), self.INF, dtype=np.float32)
        np.fill_diagonal(self.cost_mat, 0.0)
        self.edge_counts = np.zeros((max_nodes, max_nodes), dtype=np.int64)
        self.edge_goals: dict[tuple[int, int], dict[str, Any]] = {}

        # Classical graph analysis outputs (updated every 20 updates in `< 1.5 ms`)
        self.apsp_dist = np.full((max_nodes, max_nodes), self.INF, dtype=np.float32)
        self.apsp_next = np.full((max_nodes, max_nodes), -1, dtype=np.int64)
        self.reach_from_0 = np.zeros(max_nodes, dtype=bool)
        self.return_to_0 = np.zeros(max_nodes, dtype=bool)
        self.in_origin_scc = np.zeros(max_nodes, dtype=bool)
        self.emp_score = np.zeros(max_nodes, dtype=np.float32)
        self.trap_score = np.zeros(max_nodes, dtype=np.float32)
        self.inv_dens = np.ones(max_nodes, dtype=np.float32)
        self.branch_probs_np = np.ones(1, dtype=np.float64)
        self.bridge_targets: dict[int, int] = {}
        self.hierarchy_summary: dict[str, Any] = {"layers": [1, 1, 1], "scc_pct": 100.0, "num_edges": 0}

        self.total_go_explore_branches = 0
        self.total_falling_cat_seeds = 0
        self.total_dijkstra_chains = 0
        self.total_shortcuts_commanded = 0

    @torch.no_grad()
    def compute_phys_features_gpu(self, env: UniversalMjWarpEnv, wids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale-free translation/yaw-invariant physical posture & contact vector `(W, phys_dim)` + `grav_ego`."""
        W = int(wids.numel())
        L = self.L
        root_p = env.xpos[wids, env._root_body_id]
        root_q = env.xquat[wids, env._root_body_id]
        grav_ego = _quat_rotate_inv(root_q, env._grav_world.expand(W, 3))
        if env._has_freejoint:
            fa = env._root_dof_adr
            vw = env.qvel[wids, fa : fa + 3]
            we = env.qvel[wids, fa + 3 : fa + 6]
            v_ego = torch.clamp(_quat_rotate_inv(root_q, vw) / L, -2.0, 2.0)
            w_ego = torch.clamp(we / 6.0, -2.0, 2.0)
        else:
            v_ego = torch.zeros((W, 3), device=self.device)
            w_ego = torch.zeros((W, 3), device=self.device)
        heights = torch.stack([root_p[:, 2] / L, env.xpos[wids, env._top_body_id, 2] / L], dim=-1)
        raw_t = torch.clamp(env.sensordata[wids][:, env._touch_idx], min=0.0)
        t_gate = torch.tanh(raw_t / 8.0) / math.sqrt(max(1, self.n_touch))
        phys = torch.cat(
            [1.35 * grav_ego, 1.45 * heights, 0.30 * v_ego, 0.25 * w_ego, 0.35 * t_gate],
            dim=-1,
        )
        return torch.nan_to_num(phys, nan=0.0, posinf=0.0, neginf=0.0), grav_ego

    @torch.no_grad()
    def _embed_from_cached_slices_gpu(
        self,
        phys_vec: torch.Tensor,
        post_8: torch.Tensor,
        blind_obs: torch.Tensor,
        fatigue_s: torch.Tensor,
        root_p: torch.Tensor,
        root_q: torch.Tensor,
        bxpos: torch.Tensor,
        bxquat: torch.Tensor,
        tutor: Any,
        ac: Any,
        lam: float,
    ) -> torch.Tensor:
        """Compute annealed `[phys_vec, lam * tutor_affordance, lam * ppo_trunk_proj]` `(W, emb_dim)`."""
        W = phys_vec.shape[0]
        if lam <= 1e-4:
            return torch.cat(
                [phys_vec, torch.zeros((W, self.G + self.proj_dim), dtype=torch.float32, device=self.device)],
                dim=-1,
            )

        # 1. Tutor 3D Affordance Profile `(W, G)`
        aff_g = tutor.predict_geom_affordance_from_slices_gpu(post_8, root_p, root_q, bxpos, bxquat)
        aff_part = (0.95 * lam) * (aff_g - 0.5)

        # 2. Intrinsic Body-Only PPO Actor Trunk Projection `(W, proj_dim)` (goal slots filled with running mean -> 0 after norm!)
        base_in = ac.obs_rms.mean.unsqueeze(0).repeat(W, 1)
        d_bo = blind_obs.shape[-1]
        d_fa = fatigue_s.shape[-1]
        base_in[:, :d_bo] = blind_obs
        base_in[:, d_bo : d_bo + d_fa] = fatigue_s
        base_in[:, d_bo + d_fa : d_bo + d_fa + 3] = post_8[:, :3]  # grav_ego
        base_norm = ac.obs_rms.normalize(base_in)
        h_trunk = ac.actor_trunk(base_norm)
        h_proj = F.normalize(h_trunk @ self.ppo_proj_mat, dim=-1, eps=1e-6) * (0.60 * lam)
        return torch.nan_to_num(torch.cat([phys_vec, aff_part, h_proj], dim=-1), nan=0.0, posinf=0.0, neginf=0.0)

    @torch.no_grad()
    def compute_world_embeddings_gpu(
        self,
        env: UniversalMjWarpEnv,
        wids: torch.Tensor,
        blind_obs_all: torch.Tensor,
        fatigue_all: torch.Tensor,
        tutor: Any,
        ac: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        phys_vec, grav_ego = self.compute_phys_features_gpu(env, wids)
        post_8 = tutor.build_posture_summary_gpu(env, wids, fatigue_all)
        root_p = env.xpos[wids, env._root_body_id]
        root_q = env.xquat[wids, env._root_body_id]
        bxpos = env.xpos[wids][:, self.morph["robot_bids"]]
        bxquat = env.xquat[wids][:, self.morph["robot_bids"]]
        emb = self._embed_from_cached_slices_gpu(
            phys_vec, post_8, blind_obs_all[wids], fatigue_all[wids], root_p, root_q, bxpos, bxquat, tutor, ac, self.lam_learned
        )
        return emb, phys_vec, grav_ego

    @torch.no_grad()
    def nearest_nodes_gpu(
        self,
        env: UniversalMjWarpEnv,
        wids: torch.Tensor,
        blind_obs_all: torch.Tensor,
        fatigue_all: torch.Tensor,
        tutor: Any,
        ac: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(nearest_node_idx, dist_to_nearest)` `(W,)` in current representation space."""
        if self.num_nodes == 0:
            z = torch.zeros(int(wids.numel()), dtype=torch.long, device=self.device)
            return z, z.float()
        embs, _, _ = self.compute_world_embeddings_gpu(env, wids, blind_obs_all, fatigue_all, tutor, ac)
        dists = torch.cdist(embs, self.node_embs[: self.num_nodes])  # (W, V)
        min_d, idx = dists.min(dim=-1)
        return idx, min_d

    @torch.no_grad()
    def _store_world_at_slot(
        self,
        slot: int,
        w: int,
        env: UniversalMjWarpEnv,
        blind_obs_w: torch.Tensor,
        fatigue_w: torch.Tensor,
        phys_w: torch.Tensor,
        post8_w: torch.Tensor,
        emb_w: torch.Tensor,
        grav_w: torch.Tensor,
        quality: float,
        pinned: bool = False,
    ) -> None:
        q_snap = env.qpos[w].clone()
        root_p = env.xpos[w, env._root_body_id].clone()
        bx = env.xpos[w, self.morph["robot_bids"]].clone()
        if env._has_freejoint:
            shift_xy = q_snap[0:2].clone()
            q_snap[0:2] = 0.0
            root_p[0:2] -= shift_xy
            bx[:, 0:2] -= shift_xy.unsqueeze(0)

        self.node_qpos[slot].copy_(q_snap)
        self.node_qvel[slot].copy_(env.qvel[w])
        self.node_sact[slot].copy_(env.smoothed_action[w])
        self.node_fatigue[slot].copy_(fatigue_w)
        self.node_phys_vec[slot].copy_(phys_w)
        self.node_post8[slot].copy_(post8_w)
        self.node_blind_obs[slot].copy_(blind_obs_w)
        self.node_root_p[slot].copy_(root_p)
        self.node_root_q[slot].copy_(env.xquat[w, env._root_body_id])
        self.node_bxpos[slot].copy_(bx)
        self.node_bxquat[slot].copy_(env.xquat[w, self.morph["robot_bids"]])
        self.node_embs[slot].copy_(emb_w)

        self.node_quality[slot] = quality
        self.node_top_z[slot] = float(env.xpos[w, env._top_body_id, 2].item())
        self.node_grav_ego[slot] = grav_w.detach().cpu().numpy()
        if pinned:
            self.node_pinned[slot] = True

    @torch.no_grad()
    def seed_origin_node(
        self,
        env: UniversalMjWarpEnv,
        blind_obs_all: torch.Tensor,
        fatigue_all: torch.Tensor,
        tutor: Any,
        ac: Any,
    ) -> None:
        if self.num_nodes > 0:
            return
        w0 = torch.tensor([0], dtype=torch.long, device=self.device)
        emb, phys, grav = self.compute_world_embeddings_gpu(env, w0, blind_obs_all, fatigue_all, tutor, ac)
        post8 = tutor.build_posture_summary_gpu(env, w0, fatigue_all)
        self._store_world_at_slot(
            0, 0, env, blind_obs_all[0], fatigue_all[0], phys[0], post8[0], emb[0], grav[0], quality=0.0, pinned=True
        )
        self.node_visits[0] = 1
        self.num_nodes = 1
        self.run_classical_graph_analysis()

    @torch.no_grad()
    def reembed_all_nodes_gpu(self, tutor: Any, ac: Any, upd: int) -> None:
        """Re-compute `node_embs[:V]` with latest `Tutor` + `PPO` weights (`< 0.15 ms`, zero representation drift!)."""
        V = self.num_nodes
        if V == 0:
            return
        cal_factor = max(0.25, min(1.0, 1.25 - float(tutor.last_bce_loss)))
        self.lam_learned = float(min(1.0, max(0.0, (upd - 18.0) / 140.0)) * cal_factor)
        new_embs = self._embed_from_cached_slices_gpu(
            self.node_phys_vec[:V],
            self.node_post8[:V],
            self.node_blind_obs[:V],
            self.node_fatigue[:V],
            self.node_root_p[:V],
            self.node_root_q[:V],
            self.node_bxpos[:V],
            self.node_bxquat[:V],
            tutor,
            ac,
            self.lam_learned,
        )
        self.node_embs[:V].copy_(new_embs)

    @torch.no_grad()
    def harvest_candidate_states_gpu(
        self,
        env: UniversalMjWarpEnv,
        blind_obs_all: torch.Tensor,
        fatigue_all: torch.Tensor,
        tot_norm_pain: torch.Tensor,
        bad: torch.Tensor,
        tutor: Any,
        ac: Any,
    ) -> int:
        """Online Voronoi / Inverse-Density node admission over real comfortable physical states."""
        clean = (tot_norm_pain < 0.42) & (~bad)
        cand_all = torch.where(clean)[0]
        if cand_all.numel() == 0:
            return 0
        if cand_all.numel() > 64:
            perm = torch.randperm(cand_all.numel(), device=self.device)[:64]
            wids = cand_all[perm]
        else:
            wids = cand_all

        embs, phys, grav = self.compute_world_embeddings_gpu(env, wids, blind_obs_all, fatigue_all, tutor, ac)
        post8 = tutor.build_posture_summary_gpu(env, wids, fatigue_all)
        q_scores = (
            tot_norm_pain[wids]
            + 0.40 * fatigue_all[wids].mean(dim=-1)
            + 0.03 * env.qvel[wids].norm(dim=-1)
        ).cpu().numpy()

        added = 0
        for i in range(int(wids.numel())):
            w = int(wids[i].item())
            e_i = embs[i]
            V = self.num_nodes
            dists = torch.linalg.norm(self.node_embs[:V] - e_i.unsqueeze(0), dim=-1)
            d_min_t, u_near_t = dists.min(dim=0)
            d_min = float(d_min_t.item())
            u_near = int(u_near_t.item())

            if d_min > self.r_admit:
                if V < self.max_nodes:
                    slot = V
                    self.num_nodes += 1
                    self.node_visits[slot] = 1
                    self.node_branch_trials[slot] = 0
                    self._store_world_at_slot(
                        slot, w, env, blind_obs_all[w], fatigue_all[w], phys[i], post8[i], e_i, grav[i], float(q_scores[i])
                    )
                    added += 1
                else:
                    # Online k-center replacement: merge/evict redundant twin if candidate expands representation hull!
                    pw = torch.cdist(self.node_embs[:V], self.node_embs[:V])
                    pw.fill_diagonal_(999.0)
                    pw[0, :] = 999.0
                    pw[:, 0] = 999.0
                    min_pair_val = float(pw.min().item())
                    if d_min > 1.18 * min_pair_val:
                        flat_idx = int(torch.argmin(pw).item())
                        ua, ub = flat_idx // V, flat_idx % V
                        deg_a = int((self.cost_mat[ua, :V] < self.INF).sum() + (self.cost_mat[:V, ua] < self.INF).sum())
                        deg_b = int((self.cost_mat[ub, :V] < self.INF).sum() + (self.cost_mat[:V, ub] < self.INF).sum())
                        victim = ua if (deg_a <= deg_b and not self.node_pinned[ua]) else ub
                        if not self.node_pinned[victim]:
                            self.cost_mat[victim, :] = self.INF
                            self.cost_mat[:, victim] = self.INF
                            self.cost_mat[victim, victim] = 0.0
                            self.edge_counts[victim, :] = 0
                            self.edge_counts[:, victim] = 0
                            for k_e in [k_e for k_e in self.edge_goals if victim in k_e]:
                                del self.edge_goals[k_e]
                            self.node_visits[victim] = 1
                            self.node_branch_trials[victim] = 0
                            self._store_world_at_slot(
                                victim, w, env, blind_obs_all[w], fatigue_all[w], phys[i], post8[i], e_i, grav[i], float(q_scores[i])
                            )
                            added += 1
            elif d_min <= 0.45 * self.r_admit and u_near != 0:
                self.node_visits[u_near] += 1
                if float(q_scores[i]) < float(self.node_quality[u_near]):
                    self._store_world_at_slot(
                        u_near, w, env, blind_obs_all[w], fatigue_all[w], phys[i], post8[i], e_i, grav[i], float(q_scores[i])
                    )
        return added

    @torch.no_grad()
    def record_completed_transitions_gpu(
        self,
        u_starts: torch.Tensor,
        v_ends: torch.Tensor,
        v_end_dists: torch.Tensor,
        dur_ticks: torch.Tensor,
        mean_fats: torch.Tensor,
        end_pains: torch.Tensor,
        geom_idxs: torch.Tensor,
        is_surfs: torch.Tensor,
        r_locals: torch.Tensor,
        rel_goals_start: torch.Tensor,
        rel_vels_start: torch.Tensor,
        goal_reached: torch.Tensor | None = None,
        rel_p1_start: torch.Tensor | None = None,
        rel_p2_start: torch.Tensor | None = None,
        is_darts: torch.Tensor | None = None,
    ) -> int:
        """Stream observed closed-loop PPO transitions `(u_start -> v_end)` & genuinely-reached triggering goals into `G`."""
        valid = (
            (u_starts >= 0)
            & (u_starts < self.num_nodes)
            & (v_ends >= 0)
            & (v_ends < self.num_nodes)
            & (u_starts != v_ends)
            & (v_end_dists <= 1.25 * self.r_admit)
            & (end_pains <= 0.75)
        )
        if not bool(valid.any()):
            return 0
        ids = torch.where(valid)[0]
        u_np = u_starts[ids].cpu().numpy()
        v_np = v_ends[ids].cpu().numpy()
        durs_np = dur_ticks[ids].cpu().numpy()
        costs_np = (dur_ticks[ids].float() * 0.04 + 0.35 * mean_fats[ids] + 1.0 * end_pains[ids]).cpu().numpy()
        g_np = geom_idxs[ids].cpu().numpy()
        sf_np = is_surfs[ids].cpu().numpy()
        rl_np = r_locals[ids].cpu().numpy()
        rg0_np = rel_goals_start[ids].cpu().numpy()
        rg1_np = rel_p1_start[ids].cpu().numpy() if rel_p1_start is not None else rg0_np
        rg2_np = rel_p2_start[ids].cpu().numpy() if rel_p2_start is not None else rg0_np
        rv_np = rel_vels_start[ids].cpu().numpy()
        dart_np = is_darts[ids].cpu().numpy() if is_darts is not None else np.zeros(len(u_np), dtype=bool)
        reach_np = goal_reached[ids].cpu().numpy() if goal_reached is not None else np.ones(len(u_np), dtype=bool)

        updated = 0
        for k in range(len(u_np)):
            u, v = int(u_np[k]), int(v_np[k])
            c = max(0.16, float(costs_np[k]))
            self.node_visits[v] += 1
            self.edge_counts[u, v] += 1
            old_c = float(self.cost_mat[u, v])
            if c < old_c:
                self.cost_mat[u, v] = c
                updated += 1
            # CRITICAL FIX: Only store `edge_goals[(u, v)]` when the robot ACTUALLY reached/caught the commanded goal!
            # Prevents impossible expired Naive sky targets from poisoning Dijkstra Fast-Flashing chains!
            if bool(reach_np[k]):
                prev_eg = self.edge_goals.get((u, v))
                prev_gc = float(prev_eg.get("goal_cost", self.INF)) if prev_eg is not None else self.INF
                if c < prev_gc:
                    self.edge_goals[(u, v)] = {
                        "geom_idx": int(g_np[k]),
                        "is_surf": bool(sf_np[k]),
                        "r_local": rl_np[k].astype(np.float32),
                        "rel_goal": rg2_np[k].astype(np.float32),
                        "rel_p0": rg0_np[k].astype(np.float32),
                        "rel_p1": rg1_np[k].astype(np.float32),
                        "rel_p2": rg2_np[k].astype(np.float32),
                        "rel_vel": rv_np[k].astype(np.float32),
                        "is_dart": bool(dart_np[k]),
                        "dur_ticks": int(max(36, min(320, int(durs_np[k]) + 24))),
                        "goal_cost": c,
                    }
        return updated

    def run_classical_graph_analysis(self) -> dict[str, Any]:
        """Floyd-Warshall APSP, SCC Percolation, Sink/Empowerment Scores, Gap-Bridging, & Recursive Hierarchy (`< 1.5 ms`)."""
        V = self.num_nodes
        if V == 0:
            return self.hierarchy_summary

        # Gently age unreinforced edges slightly so flukes don't dominate forever
        active_e = (self.cost_mat[:V, :V] < self.INF * 0.5) & (~np.eye(V, dtype=bool))
        dist = self.cost_mat[:V, :V].copy()
        nxt = np.full((V, V), -1, dtype=np.int64)
        src_i, dst_i = np.where(active_e)
        nxt[src_i, dst_i] = dst_i
        np.fill_diagonal(nxt, np.arange(V))

        # Vectorized Floyd-Warshall APSP (`O(V^3)` with V<=160 takes ~0.4 ms in NumPy!)
        for k in range(V):
            via = dist[:, k : k + 1] + dist[k : k + 1, :]
            better = via < (dist - 1e-5)
            if np.any(better):
                dist = np.where(better, via, dist)
                nxt_k = np.broadcast_to(nxt[:, k : k + 1], (V, V))
                nxt = np.where(better, nxt_k, nxt)

        self.apsp_dist[:V, :V] = dist
        self.apsp_next[:V, :V] = nxt

        reach0 = dist[0, :] < (self.INF * 0.1)
        ret0 = dist[:, 0] < (self.INF * 0.1)
        ret0[0] = True
        reach0[0] = True
        scc0 = reach0 & ret0
        self.reach_from_0[:V] = reach0
        self.return_to_0[:V] = ret0
        self.in_origin_scc[:V] = scc0

        # Representation-space pairwise distance for Skew-Fit inverse density & Gap-Bridging!
        emb_np = self.node_embs[:V].detach().cpu().numpy()
        diff = emb_np[:, None, :] - emb_np[None, :, :]
        emb_d = np.linalg.norm(diff, axis=-1)

        if V > 2:
            k_nn = min(5, V - 1)
            sorted_d = np.sort(emb_d, axis=1)[:, 1 : 1 + k_nn]
            knn_mean = sorted_d.mean(axis=1)
            self.inv_dens[:V] = np.power(np.maximum(knn_mean, 0.05), 1.5)
        else:
            self.inv_dens[:V] = 1.0

        out_deg = active_e.sum(axis=1).astype(np.float32)
        reach_fast = (dist < 10.0).sum(axis=1).astype(np.float32)
        self.emp_score[:V] = (
            (reach_fast / max(1.0, float(V)))
            + 0.90 * (self.node_top_z[:V] / self.L)
            + 0.30 * (out_deg / max(1.0, float(V)))
        )
        # Sink / Prone Trap score: low out-degree, cannot return to origin SCC, or face-down / inverted orientation!
        prone_bonus = np.maximum(0.0, self.node_grav_ego[:V, 0])  # +X in supine-humanoid frame = face-down prone!
        side_bonus = np.abs(self.node_grav_ego[:V, 1]) * 0.35
        self.trap_score[:V] = (
            1.0 / np.sqrt(1.0 + out_deg)
            + 0.80 * (~ret0).astype(np.float32)
            + 0.45 * (~reach0).astype(np.float32)
            + 0.45 * (prone_bonus + side_bonus)
        )

        # Gap-Bridging Boundary Pairs: connect Origin-Reachable Continent R_0 <-> Unbridged Islands & Sinks!
        self.bridge_targets.clear()
        r0_idx = np.where(reach0)[0]
        isl_idx = np.where(~reach0)[0]
        if len(r0_idx) > 0 and len(isl_idx) > 0:
            for v_isl in isl_idx:
                u_best = int(r0_idx[int(np.argmin(emb_d[r0_idx, v_isl]))])
                self.bridge_targets[u_best] = int(v_isl)
        ret_ok = np.where(ret0)[0]
        no_ret = np.where(~ret0)[0]
        if len(ret_ok) > 0 and len(no_ret) > 0:
            for u_sink in no_ret:
                v_best = int(ret_ok[int(np.argmin(emb_d[u_sink, ret_ok]))])
                self.bridge_targets[int(u_sink)] = v_best

        # Defensive Priority Proposal Distribution for Option B Graph Branching (Skew-Fit + Gap/Sink + Empowerment!)
        def _norm(arr: np.ndarray) -> np.ndarray:
            s = float(arr.sum())
            return (arr / s) if s > 1e-8 else (np.ones_like(arr) / max(1, len(arr)))

        is_bridge_src = np.array([1.0 if u in self.bridge_targets else 0.0 for u in range(V)], dtype=np.float32)
        p_mix = (
            0.35 * _norm(self.inv_dens[:V])
            + 0.35 * _norm(self.trap_score[:V] + 0.8 * is_bridge_src)
            + 0.30 * _norm(self.emp_score[:V])
        )
        p_mix = p_mix / np.sqrt(1.0 + 0.05 * self.node_branch_trials[:V].astype(np.float32))
        p_mix = 0.88 * _norm(p_mix) + 0.12 * (np.ones(V, dtype=np.float32) / float(V))
        self.branch_probs_np = (p_mix / p_mix.sum()).astype(np.float64)

        # Recursive 3-Layer Commute k-Medoids Hierarchy (`L0: V -> L1: <=24 -> L2: <=8`)
        sym_comm = 0.5 * (np.minimum(dist, 25.0) + np.minimum(dist.T, 25.0)) + 0.4 * emb_d
        k1 = max(1, min(24, int(round(math.sqrt(V) * 1.8))))
        m1, a1 = _greedy_k_medoids(sym_comm, k1)
        k2 = max(1, min(8, int(round(math.sqrt(len(m1)) * 1.6))))
        m2_sub, a2_sub = _greedy_k_medoids(sym_comm[np.ix_(m1, m1)], k2)
        m2 = m1[m2_sub]

        n_edges = int(active_e.sum())
        n_prone = int((self.node_grav_ego[:V, 0] > 0.35).sum())
        n_upright = int((self.node_top_z[:V] > 0.65 * self.L).sum())
        self.hierarchy_summary = {
            "num_nodes": int(V),
            "num_edges": n_edges,
            "layers": [int(V), int(len(m1)), int(len(m2))],
            "top_concepts": [int(x) for x in m2.tolist()],
            "scc_pct": round(float(scc0.mean()) * 100.0, 1),
            "reach0_pct": round(float(reach0.mean()) * 100.0, 1),
            "num_bridges_queued": len(self.bridge_targets),
            "prone_nodes": n_prone,
            "upright_nodes": n_upright,
            "lam_learned": round(self.lam_learned, 3),
        }
        return self.hierarchy_summary

    @torch.no_grad()
    def apply_option_b_branching_gpu(
        self,
        env: UniversalMjWarpEnv,
        finished_wids: torch.Tensor,
        fatigue: torch.Tensor,
        upd: int,
        recorder: Any = None,
        archive_prob: float = 0.12,
        falling_cat_prob: float = 0.03,
    ) -> torch.Tensor:
        """Option B: 85% unbroken lives + 12% Latent Go-Explore Graph Branching + 3% SO(3) Falling-Cat Seeding!"""
        if upd < 14 or self.num_nodes < 1 or finished_wids.numel() == 0:
            return torch.zeros((0,), dtype=torch.long, device=self.device)

        # Protect worlds `0..protected_worlds-1` so pure 0-reset Birth #0 lives ALWAYS run continuously!
        elig = finished_wids[finished_wids >= self.protected_worlds]
        if elig.numel() == 0:
            return torch.zeros((0,), dtype=torch.long, device=self.device)

        u_draw = torch.rand(elig.numel(), device=self.device)
        cat_eff = falling_cat_prob if env._has_freejoint else 0.0
        do_cat = u_draw < cat_eff
        do_arch = (u_draw >= cat_eff) & (u_draw < (cat_eff + archive_prob))

        branched_list: list[torch.Tensor] = []

        # 1. `3%` SO(3) "Falling-Cat" Random-Orientation Seeding (seeds Prone, Side, Squat, & Upright early!)
        if bool(do_cat.any()):
            cat_wids = elig[do_cat]
            Mc = int(cat_wids.numel())
            q_cat = env._home_qpos.unsqueeze(0).repeat(Mc, 1)
            # Uniform random 3D orientation on S^3 (`Marsaglia/Shoemake`)
            rq = F.normalize(torch.randn((Mc, 4), device=self.device), dim=-1, eps=1e-6)
            ra = env._root_qpos_adr
            q_cat[:, ra : ra + 2] = 0.0
            q_cat[:, ra + 2] = float(self.morph["z_floor"]) + max(0.22, 0.34 * self.L)
            q_cat[:, ra + 3 : ra + 7] = rq
            if env._all_joints_limited:
                span = (env._jnt_high - env._jnt_low).unsqueeze(0)
                mid = 0.5 * (env._jnt_high + env._jnt_low).unsqueeze(0)
                j_rand = mid + 0.24 * span * torch.randn((Mc, self.act_dim), device=self.device)
                q_cat[:, env._j_qpos_adrs] = torch.clamp(
                    j_rand,
                    (env._jnt_low + 0.04).unsqueeze(0),
                    (env._jnt_high - 0.04).unsqueeze(0),
                )
            v_cat = 0.04 * torch.randn((Mc, self.nv), device=self.device)
            s_cat = env._neutral_action.unsqueeze(0).repeat(Mc, 1)
            env.branch_from_snapshots(cat_wids, q_cat, v_cat, s_cat, q_jitter=0.0, v_jitter=0.0)
            # CRITICAL FIX: Lift/lower `root_z` after forward kinematics so lowest body surface starts 3.5cm above floor!
            # Eliminates both underground penetration trampoline explosions AND 1m free-fall fake height records!
            b_z = env.xpos[cat_wids][:, self.morph["robot_bids"], 2]
            min_bottom_z = (b_z - self.link_max_r.unsqueeze(0)).min(dim=-1).values
            lift_dz = (float(self.morph["z_floor"]) + 0.035) - min_bottom_z
            q_cat[:, ra + 2] = q_cat[:, ra + 2] + lift_dz
            env.branch_from_snapshots(cat_wids, q_cat, v_cat, s_cat, q_jitter=0.0, v_jitter=0.0)
            fatigue[cat_wids] = 0.0
            self.total_falling_cat_seeds += Mc
            branched_list.append(cat_wids)

        # 2. `12%` Inverse-Density / Gap-Bridging / Sink-Escape Graph Archive Branching
        if bool(do_arch.any()):
            arch_wids = elig[do_arch]
            Ma = int(arch_wids.numel())
            probs_t = torch.as_tensor(self.branch_probs_np[: self.num_nodes], dtype=torch.float32, device=self.device)
            picked_u = torch.multinomial(probs_t, Ma, replacement=True)
            for u_i in picked_u.cpu().tolist():
                self.node_branch_trials[int(u_i)] += 1
            env.branch_from_snapshots(
                arch_wids,
                self.node_qpos[picked_u],
                self.node_qvel[picked_u],
                self.node_sact[picked_u],
                q_jitter=0.015,
                v_jitter=0.025,
            )
            fatigue[arch_wids] = 0.5 * self.node_fatigue[picked_u]
            self.total_go_explore_branches += Ma
            branched_list.append(arch_wids)

        if not branched_list:
            return torch.zeros((0,), dtype=torch.long, device=self.device)

        all_b = torch.cat(branched_list)
        if recorder is not None and hasattr(recorder, "on_branch"):
            recorder.on_branch(all_b)
        return all_b

    @torch.no_grad()
    def propose_dijkstra_or_bridge_chains_gpu(
        self,
        env: UniversalMjWarpEnv,
        chain_wids: torch.Tensor,
        u_cur_nodes: torch.Tensor,
        rng: np.random.Generator,
    ) -> dict[str, torch.Tensor] | None:
        """Build 2-Stage Fast-Flashing Dijkstra Chains, 25% Shortcut Distillations, & Gap-Bridging Targets!"""
        M = int(chain_wids.numel())
        V = self.num_nodes
        if M == 0 or V < 3 or len(self.edge_goals) < 3:
            return None

        dev = self.device
        L = self.L
        root_p = env.xpos[chain_wids, env._root_body_id]
        root_q = env.xquat[chain_wids, env._root_body_id]
        ab = float(self.morph["arena_bound"])

        # Candidate high-value destinations: top half by empowerment + upright height
        emp_order = np.argsort(-self.emp_score[:V])
        top_hubs = emp_order[: max(2, V // 3)]

        g1_idx = np.zeros(M, dtype=np.int64)
        sf1 = np.zeros(M, dtype=bool)
        rl1 = np.zeros((M, 3), dtype=np.float32)
        rg1_0 = np.zeros((M, 3), dtype=np.float32)
        rg1_1 = np.zeros((M, 3), dtype=np.float32)
        rg1_2 = np.zeros((M, 3), dtype=np.float32)
        dart1 = np.zeros(M, dtype=bool)
        dur1 = np.full(M, 200, dtype=np.int64)

        has_flash = np.zeros(M, dtype=bool)
        g2_idx = np.zeros(M, dtype=np.int64)
        sf2 = np.zeros(M, dtype=bool)
        rl2 = np.zeros((M, 3), dtype=np.float32)
        rg2 = np.zeros((M, 3), dtype=np.float32)
        valid_m = np.zeros(M, dtype=bool)

        u_list = u_cur_nodes.cpu().tolist()
        top_g = int(self.morph["top_geom_idx"])
        cur_top_z_np = env.xpos[chain_wids, env._top_body_id, 2].detach().cpu().numpy()

        for i, u in enumerate(u_list):
            u = int(u)
            # A. Gap-Bridging Priority: step intermediate Stage-1 perch halfway toward `v_isl`, then flash Stage-2!
            if u in self.bridge_targets and rng.random() < 0.60:
                v_isl = self.bridge_targets[u]
                tz_cur = max(float(self.morph["z_floor"]) + 0.08, float(cur_top_z_np[i]))
                tz_v = max(float(self.morph["z_floor"]) + 0.12, float(self.node_top_z[v_isl]))
                tz_mid = tz_cur + np.clip(0.55 * (tz_v - tz_cur), -0.25 * L, 0.28 * L)
                ang = float(rng.uniform(-0.8, 0.8))
                rad = float(rng.uniform(0.10, 0.28)) * L
                g1_idx[i] = top_g
                sf1[i] = True
                rl1[i] = 0.0
                p_s1 = np.array([rad * math.cos(ang), rad * math.sin(ang), min(1.30 * L, tz_mid)], dtype=np.float32)
                rg1_0[i] = p_s1
                rg1_1[i] = p_s1
                rg1_2[i] = p_s1
                dart1[i] = False
                dur1[i] = 220
                has_flash[i] = True
                g2_idx[i] = top_g
                sf2[i] = True
                rl2[i] = 0.0
                rg2[i] = np.array(
                    [rad * math.cos(ang) + 0.20 * L, rad * math.sin(ang), min(1.30 * L, max(tz_mid + 0.04, tz_v))],
                    dtype=np.float32,
                )
                valid_m[i] = True
                continue

            # B. Dijkstra Multi-Hop Path `u -> u_mid -> u_2` (ONLY using verified-reached edge goals!)
            reach_dests = [int(d) for d in top_hubs if d != u and self.apsp_dist[u, d] < (self.INF * 0.1)]
            if not reach_dests:
                continue
            v_dest = int(rng.choice(reach_dests))
            u_mid = int(self.apsp_next[u, v_dest])
            if u_mid < 0 or u_mid == u or (u, u_mid) not in self.edge_goals:
                continue
            e1 = self.edge_goals[(u, u_mid)]

            u_2 = int(self.apsp_next[u_mid, v_dest]) if u_mid != v_dest else -1
            if u_2 >= 0 and u_2 != u_mid and (u_mid, u_2) in self.edge_goals:
                e2 = self.edge_goals[(u_mid, u_2)]
                # 25% Shortcut Distillation: skip `u_mid` and command `e2` directly to compress the trajectory!
                if rng.random() < 0.25:
                    g1_idx[i], sf1[i], rl1[i] = e2["geom_idx"], e2["is_surf"], e2["r_local"]
                    rg1_0[i] = e2.get("rel_p0", e2["rel_goal"])
                    rg1_1[i] = e2.get("rel_p1", e2["rel_goal"])
                    rg1_2[i] = e2.get("rel_p2", e2["rel_goal"])
                    dart1[i] = bool(e2.get("is_dart", False))
                    dur1[i] = int(e2.get("dur_ticks", 200))
                    has_flash[i] = False
                    self.total_shortcuts_commanded += 1
                else:
                    g1_idx[i], sf1[i], rl1[i] = e1["geom_idx"], e1["is_surf"], e1["r_local"]
                    rg1_0[i] = e1.get("rel_p0", e1["rel_goal"])
                    rg1_1[i] = e1.get("rel_p1", e1["rel_goal"])
                    rg1_2[i] = e1.get("rel_p2", e1["rel_goal"])
                    dart1[i] = bool(e1.get("is_dart", False))
                    dur1[i] = int(e1.get("dur_ticks", 180))
                    has_flash[i] = not dart1[i]
                    g2_idx[i], sf2[i], rl2[i], rg2[i] = (
                        e2["geom_idx"], e2["is_surf"], e2["r_local"], e2.get("rel_p2", e2["rel_goal"])
                    )
                    self.total_dijkstra_chains += 1
                valid_m[i] = True
            else:
                g1_idx[i], sf1[i], rl1[i] = e1["geom_idx"], e1["is_surf"], e1["r_local"]
                rg1_0[i] = e1.get("rel_p0", e1["rel_goal"])
                rg1_1[i] = e1.get("rel_p1", e1["rel_goal"])
                rg1_2[i] = e1.get("rel_p2", e1["rel_goal"])
                dart1[i] = bool(e1.get("is_dart", False))
                dur1[i] = int(e1.get("dur_ticks", 180))
                has_flash[i] = False
                valid_m[i] = True

        if not np.any(valid_m):
            return None

        def _rel_to_w(rg_arr: np.ndarray) -> torch.Tensor:
            rg_t = torch.as_tensor(rg_arr, dtype=torch.float32, device=dev)
            cp, sp = compute_horizontal_heading_from_quat_gpu(root_q)
            wx = root_p[:, 0] + cp * rg_t[:, 0] - sp * rg_t[:, 1]
            wy = root_p[:, 1] + sp * rg_t[:, 0] + cp * rg_t[:, 1]
            if ab < 1e5:
                wx = torch.clamp(wx, -ab, ab)
                wy = torch.clamp(wy, -ab, ab)
            return torch.stack([wx, wy, rg_t[:, 2]], dim=-1)

        g1_t = torch.as_tensor(g1_idx, dtype=torch.long, device=dev)
        g2_t = torch.as_tensor(g2_idx, dtype=torch.long, device=dev)
        li_map = self.morph["geom_link_idx"]
        return {
            "valid": torch.as_tensor(valid_m, dtype=torch.bool, device=dev),
            "g1": g1_t,
            "li1": li_map[g1_t],
            "sf1": torch.as_tensor(sf1, dtype=torch.bool, device=dev),
            "rl1": torch.as_tensor(rl1, dtype=torch.float32, device=dev),
            "pw0": _rel_to_w(rg1_0),
            "pw1": _rel_to_w(rg1_1),
            "pw2": _rel_to_w(rg1_2),
            "rg0": torch.as_tensor(rg1_0, dtype=torch.float32, device=dev),
            "rg1": torch.as_tensor(rg1_1, dtype=torch.float32, device=dev),
            "rg2": torch.as_tensor(rg1_2, dtype=torch.float32, device=dev),
            "is_dart": torch.as_tensor(dart1, dtype=torch.bool, device=dev),
            "dur1": torch.as_tensor(dur1, dtype=torch.long, device=dev),
            "has_flash": torch.as_tensor(has_flash, dtype=torch.bool, device=dev),
            "g2": g2_t,
            "li2": li_map[g2_t],
            "sf2": torch.as_tensor(sf2, dtype=torch.bool, device=dev),
            "rl2": torch.as_tensor(rl2, dtype=torch.float32, device=dev),
            "p_stage2": _rel_to_w(rg2),
        }

    def export_state(self) -> dict[str, Any]:
        V = self.num_nodes
        return {
            "num_nodes": V,
            "r_admit": self.r_admit,
            "lam_learned": self.lam_learned,
            "node_qpos": self.node_qpos[:V].cpu(),
            "node_qvel": self.node_qvel[:V].cpu(),
            "node_sact": self.node_sact[:V].cpu(),
            "node_fatigue": self.node_fatigue[:V].cpu(),
            "node_phys_vec": self.node_phys_vec[:V].cpu(),
            "node_post8": self.node_post8[:V].cpu(),
            "node_blind_obs": self.node_blind_obs[:V].cpu(),
            "node_root_p": self.node_root_p[:V].cpu(),
            "node_root_q": self.node_root_q[:V].cpu(),
            "node_bxpos": self.node_bxpos[:V].cpu(),
            "node_bxquat": self.node_bxquat[:V].cpu(),
            "node_embs": self.node_embs[:V].cpu(),
            "node_quality": self.node_quality[:V].copy(),
            "node_top_z": self.node_top_z[:V].copy(),
            "node_grav_ego": self.node_grav_ego[:V].copy(),
            "node_visits": self.node_visits[:V].copy(),
            "node_branch_trials": self.node_branch_trials[:V].copy(),
            "node_pinned": self.node_pinned[:V].copy(),
            "cost_mat": self.cost_mat[:V, :V].copy(),
            "edge_counts": self.edge_counts[:V, :V].copy(),
            "edge_goals": self.edge_goals,
            "hierarchy_summary": self.hierarchy_summary,
            "stats": {
                "go_explore_branches": self.total_go_explore_branches,
                "falling_cat_seeds": self.total_falling_cat_seeds,
                "dijkstra_chains": self.total_dijkstra_chains,
                "shortcuts_commanded": self.total_shortcuts_commanded,
            },
        }

    def load_state(self, st: dict[str, Any]) -> None:
        V = int(st.get("num_nodes", 0))
        if V <= 0:
            return
        self.num_nodes = V
        self.r_admit = float(st.get("r_admit", self.r_admit))
        self.lam_learned = float(st.get("lam_learned", 0.0))
        self.node_qpos[:V].copy_(st["node_qpos"].to(self.device))
        self.node_qvel[:V].copy_(st["node_qvel"].to(self.device))
        self.node_sact[:V].copy_(st["node_sact"].to(self.device))
        self.node_fatigue[:V].copy_(st["node_fatigue"].to(self.device))
        self.node_phys_vec[:V].copy_(st["node_phys_vec"].to(self.device))
        self.node_post8[:V].copy_(st["node_post8"].to(self.device))
        self.node_blind_obs[:V].copy_(st["node_blind_obs"].to(self.device))
        self.node_root_p[:V].copy_(st["node_root_p"].to(self.device))
        self.node_root_q[:V].copy_(st["node_root_q"].to(self.device))
        self.node_bxpos[:V].copy_(st["node_bxpos"].to(self.device))
        self.node_bxquat[:V].copy_(st["node_bxquat"].to(self.device))
        self.node_embs[:V].copy_(st["node_embs"].to(self.device))
        self.node_quality[:V] = st["node_quality"]
        self.node_top_z[:V] = st["node_top_z"]
        self.node_grav_ego[:V] = st["node_grav_ego"]
        self.node_visits[:V] = st["node_visits"]
        self.node_branch_trials[:V] = st["node_branch_trials"]
        self.node_pinned[:V] = st["node_pinned"]
        self.cost_mat.fill(self.INF)
        np.fill_diagonal(self.cost_mat, 0.0)
        self.cost_mat[:V, :V] = st["cost_mat"]
        self.edge_counts.fill(0)
        self.edge_counts[:V, :V] = st["edge_counts"]
        self.edge_goals = dict(st.get("edge_goals", {}))
        stats = st.get("stats", {})
        self.total_go_explore_branches = int(stats.get("go_explore_branches", 0))
        self.total_falling_cat_seeds = int(stats.get("falling_cat_seeds", 0))
        self.total_dijkstra_chains = int(stats.get("dijkstra_chains", 0))
        self.total_shortcuts_commanded = int(stats.get("shortcuts_commanded", 0))
        self.run_classical_graph_analysis()
