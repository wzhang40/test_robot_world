"""Archived optional batched-GPU unassisted (`xfrc === 0`) static seed-posture settler.

Parked here per Section 3.2 discussion (2026-12-28) in case static initial-pose settling is ever needed separately;
not imported or required by active `queries/` discovery scripts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import warp as wp

from core.axes_and_biology import BoltedLocalInertiaBasis
from core.universal_gpu_env import UniversalMjWarpEnv


def settle_candidate_seeds_on_gpu(
    gpu_env: UniversalMjWarpEnv,
    basis: BoltedLocalInertiaBasis,
    cand_q: np.ndarray,
    cand_a: np.ndarray,
    gb_stars: np.ndarray,
    ub_stars: np.ndarray,
    h_mins: np.ndarray,
    h_maxs: np.ndarray,
    n0: np.ndarray,
    u_world: np.ndarray,
    L: float,
    v0: float,
    settle_ticks: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step `(K, C_per)` candidate poses under unassisted gravity (`xfrc_applied === 0`) and return settled poses."""
    K, C_per, nq = cand_q.shape
    M_tot = K * C_per
    device = gpu_env.device
    ids = torch.arange(M_tot, dtype=torch.long, device=device)
    q_g = torch.as_tensor(cand_q.reshape(M_tot, nq), dtype=torch.float32, device=device)
    v_g = torch.zeros((M_tot, gpu_env.model.nv), dtype=torch.float32, device=device)
    a_g = torch.as_tensor(cand_a.reshape(M_tot, -1), dtype=torch.float32, device=device)

    wp.to_torch(gpu_env.mjw_data.xfrc_applied).zero_()
    gpu_env.branch_from_snapshots(ids, q_g, v_g, a_g)
    R_b2c = torch.tensor(basis.R_bolt_to_basis, dtype=torch.float32, device=device)
    b_ids = torch.tensor(basis.body_ids, dtype=torch.long, device=device)
    b_mass = torch.tensor(basis.body_masses_norm, dtype=torch.float32, device=device).view(1, -1, 1)
    xipos = wp.to_torch(gpu_env.mjw_data.xipos)
    n0_t = torch.tensor(n0, dtype=torch.float32, device=device)
    uw_t = torch.tensor(u_world, dtype=torch.float32, device=device)

    gb_rep = torch.tensor(gb_stars, dtype=torch.float32, device=device).repeat_interleave(C_per, dim=0)
    ub_rep = torch.tensor(ub_stars, dtype=torch.float32, device=device).repeat_interleave(C_per, dim=0)
    hmin_rep = torch.tensor(h_mins, dtype=torch.float32, device=device).repeat_interleave(C_per)
    hmax_rep = torch.tensor(h_maxs, dtype=torch.float32, device=device).repeat_interleave(C_per)

    hold_ok = torch.zeros(M_tot, dtype=torch.float32, device=device)
    for _ in range(settle_ticks):
        gpu_env.step(a_g)
        c_g = (torch.nan_to_num(xipos[:M_tot][:, b_ids, :], nan=0.0) * b_mass).sum(dim=1)
        Rb = basis.body_rot_world_gpu(gpu_env, R_b2c)[:M_tot]
        gb = torch.matmul(Rb.transpose(1, 2), (-n0_t).expand(M_tot, 3).unsqueeze(-1)).squeeze(-1)
        ub = torch.matmul(Rb.transpose(1, 2), uw_t.expand(M_tot, 3).unsqueeze(-1)).squeeze(-1)
        hg = (c_g * n0_t).sum(dim=-1)
        ok = ((gb * gb_rep).sum(-1) >= 0.68) & ((ub * ub_rep).sum(-1) >= 0.62) & (hg >= hmin_rep) & (hg <= hmax_rep)
        hold_ok += ok.float()

    return (
        gpu_env.qpos[:M_tot].view(K, C_per, nq).detach().cpu().numpy(),
        hold_ok.view(K, C_per).detach().cpu().numpy(),
        (torch.linalg.norm(gpu_env.qvel[:M_tot], dim=-1) / max(v0, 1e-4)).view(K, C_per).detach().cpu().numpy(),
    )
