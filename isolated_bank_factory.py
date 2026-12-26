"""Vectorized Isolated-Until-Reliable Factory (`256` Fixed 3D Targets Across All `15` Body Parts).

Scales the proven Isolated-Until-Reliable + Certified 0-Teleport Handoff architecture to a full
multi-body-part 3D target bank:
  1. `P = 32` concurrent private-policy slots x `W = 256` GPU worlds/slot = `8,192` parallel worlds,
     executed in ONE batched `torch.bmm` kernel per step (zero cross-task blurring, full GPU speed!).
  2. Each slot works privately with per-slot Simulated Annealing temperature & state novelty when stuck.
  3. Strict 0-Teleport Birth #0 Reliability Gate (`>= 80%` calm hold `>= 1.0 s` within `5 cm` at `<= 0.30 m/s`
     across 10 independent noisy Birth #0 trials on exact CPU MuJoCo).
  4. Upon certification:
       - Freeze & archive Certified Skill `S_k` (never forgotten!).
       - Save verified 0-teleport calm-hold clip live to `<save_dir>/highlights.npz` (`watch.py` live reload!).
       - Harvest repeatable 0-teleport launchpads along `S_k` into the GPU Certified Handoff Pool so other
         unsolved targets can build on `S_k` via 0-teleport Temporary Control Handoff.
       - Immediately rotate the next unsolved target from the `256`-target bank into the freed slot!
  5. Stuck-slot rotation (saves private weights to CPU RAM and rotates to back of queue) prevents
     physically impossible / ultra-hard targets from ever deadlocking the 32 active slots.
  6. Final Closed-Loop GPU DAgger distills ONLY certified skills into ONE unified Shared Brain `Pi_shared`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_anneal_hold import (
    EP_LEN_DEFAULT,
    HOLD_DIST_M,
    HOLD_SPEED_MPS,
    HOLD_TICKS_REQ,
    HoldActorCritic,
    build_features_cpu,
    build_features_gpu,
)
from bench_isolated_share import (
    SinglePrivateAC,
    capture_certified_handoff_snaps_cpu,
    run_skill_chain_cpu,
)
from blind_env import BlindRobotEnv
from fixed_cube_her_ppo import all_geom_centers_world_cpu, all_geom_centers_world_gpu
from spatial_keypoint_ppo import _add_3d_target_markers, introspect_morphology
from universal_gpu_env import UniversalMjWarpEnv, _quat_rotate_inv


def build_target_bank(
    morph: dict[str, Any],
    num_targets: int = 256,
    seed: int = 202612,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build `num_targets` uniform 3D half-cube targets across all `G` body parts (random order, zero curriculum)."""
    rng = np.random.default_rng(seed)
    G = int(morph["G"])
    L = float(morph["L_span"])
    z_fl = float(morph["z_floor"])
    gnames: list[str] = morph["geom_names"]

    # Equal allocation across all G body parts, shuffled randomly
    part_ids = np.array([i % G for i in range(num_targets)], dtype=np.int64)
    rng.shuffle(part_ids)

    half_xy = 1.0 * L
    z_lo = z_fl + 0.05
    z_hi = z_fl + 1.10 * L
    dx = rng.uniform(-half_xy, half_xy, size=(num_targets,)).astype(np.float32)
    dy = rng.uniform(-half_xy, half_xy, size=(num_targets,)).astype(np.float32)
    tz = rng.uniform(z_lo, z_hi, size=(num_targets,)).astype(np.float32)
    pts = np.stack([dx, dy, tz], axis=-1)
    labels = [f"T{i:03d}_{gnames[part_ids[i]]}_z{tz[i]:.2f}" for i in range(num_targets)]
    return part_ids, pts, labels


class PureBatchedPrivateAC(nn.Module):
    """`P` completely isolated Actor-Critic policies run in ONE `torch.bmm` CUDA kernel (zero Python loops!)."""

    def __init__(self, P: int, in_dim: int, intr_dim: int, act_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.P = P
        self.in_dim = in_dim
        self.intr_dim = intr_dim
        self.act_dim = act_dim
        self.H = hidden

        self.register_buffer("rms_mean", torch.zeros(P, 1, intr_dim))
        self.register_buffer("rms_var", torch.ones(P, 1, intr_dim))
        self.register_buffer("rms_count", torch.full((P, 1, 1), 1e-4))

        def _mw(d_in: int, d_out: int, gain: float) -> tuple[nn.Parameter, nn.Parameter]:
            w = torch.empty(P, d_in, d_out)
            for p in range(P):
                t = torch.empty(d_out, d_in)
                nn.init.orthogonal_(t, gain=gain)
                w[p].copy_(t.t())
            b = torch.zeros(P, 1, d_out)
            return nn.Parameter(w), nn.Parameter(b)

        self.a_w1, self.a_b1 = _mw(in_dim, hidden, math.sqrt(2.0))
        self.a_ln1_g = nn.Parameter(torch.ones(P, 1, hidden))
        self.a_ln1_b = nn.Parameter(torch.zeros(P, 1, hidden))
        self.a_w2, self.a_b2 = _mw(hidden, hidden, math.sqrt(2.0))
        self.a_ln2_g = nn.Parameter(torch.ones(P, 1, hidden))
        self.a_ln2_b = nn.Parameter(torch.zeros(P, 1, hidden))
        self.a_wmu, self.a_bmu = _mw(hidden, act_dim, 0.02)
        self.a_wls, self.a_bls = _mw(hidden, act_dim, 0.02)
        with torch.no_grad():
            self.a_bls.fill_(-0.55)

        self.c_w1, self.c_b1 = _mw(in_dim, hidden, math.sqrt(2.0))
        self.c_ln1_g = nn.Parameter(torch.ones(P, 1, hidden))
        self.c_ln1_b = nn.Parameter(torch.zeros(P, 1, hidden))
        self.c_w2, self.c_b2 = _mw(hidden, hidden, math.sqrt(2.0))
        self.c_ln2_g = nn.Parameter(torch.ones(P, 1, hidden))
        self.c_ln2_b = nn.Parameter(torch.zeros(P, 1, hidden))
        self.c_wv, self.c_bv = _mw(hidden, 1, 1.0)

    @torch.no_grad()
    def update_rms_batched(self, intr_pw: torch.Tensor) -> None:
        """Vectorized per-slot RMS update on `(P, W, intr_dim)`."""
        bm = intr_pw.mean(dim=1, keepdim=True)
        bv = intr_pw.var(dim=1, unbiased=False, keepdim=True)
        bc = float(intr_pw.shape[1])
        tot = self.rms_count + bc
        delta = bm - self.rms_mean
        new_m = self.rms_mean + delta * (bc / tot)
        new_v = (self.rms_var * self.rms_count + bv * bc + delta.pow(2) * (self.rms_count * bc / tot)) / tot
        self.rms_mean.copy_(new_m)
        self.rms_var.copy_(torch.clamp(new_v, min=1e-6))
        self.rms_count.copy_(tot)

    @staticmethod
    def _ln(x: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True)
        v = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - m) / torch.sqrt(v + 1e-5) * g + b

    def forward_batched(self, raw_pw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for `(P, B, in_dim)` -> `mu (P,B,A), std (P,B,A), v (P,B)` in ONE CUDA batch!"""
        intr = torch.clamp(
            (raw_pw[:, :, : self.intr_dim] - self.rms_mean) / torch.sqrt(self.rms_var + 1e-6), -8.0, 8.0
        )
        goal = torch.clamp(raw_pw[:, :, self.intr_dim :], -6.0, 6.0)
        x = torch.cat([intr, goal], dim=-1)

        ha = F.elu(self._ln(torch.bmm(x, self.a_w1) + self.a_b1, self.a_ln1_g, self.a_ln1_b))
        ha = F.elu(self._ln(torch.bmm(ha, self.a_w2) + self.a_b2, self.a_ln2_g, self.a_ln2_b))
        mu = torch.tanh(torch.bmm(ha, self.a_wmu) + self.a_bmu)
        ls = torch.clamp(torch.bmm(ha, self.a_wls) + self.a_bls, math.log(0.02), math.log(0.85))
        std = ls.exp()

        hc = F.elu(self._ln(torch.bmm(x, self.c_w1) + self.c_b1, self.c_ln1_g, self.c_ln1_b))
        hc = F.elu(self._ln(torch.bmm(hc, self.c_w2) + self.c_b2, self.c_ln2_g, self.c_ln2_b))
        v = (torch.bmm(hc, self.c_wv) + self.c_bv).squeeze(-1)
        return mu, std, v

    @torch.no_grad()
    def save_slot_cpu(self, s: int) -> dict[str, torch.Tensor]:
        out = {
            "rms_mean": self.rms_mean[s].detach().cpu().clone(),
            "rms_var": self.rms_var[s].detach().cpu().clone(),
            "rms_count": self.rms_count[s].detach().cpu().clone(),
        }
        for name, p in self.named_parameters():
            out[name] = p.data[s].detach().cpu().clone()
        return out

    @torch.no_grad()
    def load_slot_cpu(self, s: int, state: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer) -> None:
        dev = self.a_w1.device
        self.rms_mean[s].copy_(state["rms_mean"].to(dev))
        self.rms_var[s].copy_(state["rms_var"].to(dev))
        self.rms_count[s].copy_(state["rms_count"].to(dev))
        for name, p in self.named_parameters():
            p.data[s].copy_(state[name].to(dev))
            if p in optimizer.state:
                st = optimizer.state[p]
                if "exp_avg" in st:
                    st["exp_avg"][s].zero_()
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"][s].zero_()

    @torch.no_grad()
    def reset_slot_fresh(self, s: int, optimizer: torch.optim.Optimizer) -> None:
        dev = self.a_w1.device
        self.rms_mean[s].zero_()
        self.rms_var[s].fill_(1.0)
        self.rms_count[s].fill_(1e-4)

        def _reinit(p: nn.Parameter, gain: float) -> None:
            d_in, d_out = p.shape[1], p.shape[2]
            t = torch.empty(d_out, d_in, device=dev)
            nn.init.orthogonal_(t, gain=gain)
            p.data[s].copy_(t.t())

        _reinit(self.a_w1, math.sqrt(2.0)); self.a_b1.data[s].zero_()
        self.a_ln1_g.data[s].fill_(1.0); self.a_ln1_b.data[s].zero_()
        _reinit(self.a_w2, math.sqrt(2.0)); self.a_b2.data[s].zero_()
        self.a_ln2_g.data[s].fill_(1.0); self.a_ln2_b.data[s].zero_()
        _reinit(self.a_wmu, 0.02); self.a_bmu.data[s].zero_()
        _reinit(self.a_wls, 0.02); self.a_bls.data[s].fill_(-0.55)

        _reinit(self.c_w1, math.sqrt(2.0)); self.c_b1.data[s].zero_()
        self.c_ln1_g.data[s].fill_(1.0); self.c_ln1_b.data[s].zero_()
        _reinit(self.c_w2, math.sqrt(2.0)); self.c_b2.data[s].zero_()
        self.c_ln2_g.data[s].fill_(1.0); self.c_ln2_b.data[s].zero_()
        _reinit(self.c_wv, 1.0); self.c_bv.data[s].zero_()

        for p in self.parameters():
            if p in optimizer.state:
                st = optimizer.state[p]
                if "exp_avg" in st:
                    st["exp_avg"][s].zero_()
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"][s].zero_()

    @torch.no_grad()
    def export_single(self, s: int) -> SinglePrivateAC:
        net = SinglePrivateAC(self.in_dim, self.intr_dim, self.act_dim, self.H).to(self.a_w1.device)
        net.rms_mean.copy_(self.rms_mean[s, 0])
        net.rms_var.copy_(self.rms_var[s, 0])
        net.a_fc1.weight.copy_(self.a_w1[s].t()); net.a_fc1.bias.copy_(self.a_b1[s, 0])
        net.a_ln1.weight.copy_(self.a_ln1_g[s, 0]); net.a_ln1.bias.copy_(self.a_ln1_b[s, 0])
        net.a_fc2.weight.copy_(self.a_w2[s].t()); net.a_fc2.bias.copy_(self.a_b2[s, 0])
        net.a_ln2.weight.copy_(self.a_ln2_g[s, 0]); net.a_ln2.bias.copy_(self.a_ln2_b[s, 0])
        net.a_mu.weight.copy_(self.a_wmu[s].t()); net.a_mu.bias.copy_(self.a_bmu[s, 0])
        net.a_ls.weight.copy_(self.a_wls[s].t()); net.a_ls.bias.copy_(self.a_bls[s, 0])
        net.eval()
        return net


class LiveCertifiedHighlights:
    """Atomic playable `highlights.npz` writer storing ONLY verified 0-teleport certified calm holds!"""

    def __init__(self, path: Path, max_clips: int = 80) -> None:
        self.path = path
        self.max_clips = max_clips
        self.clips: list[dict[str, Any]] = []

    def add_certified(
        self,
        tid: int,
        label: str,
        part: str,
        hops: int,
        rel_pct: float,
        hold_sec: float,
        final_err_cm: float,
        z_tgt: float,
        steps_done: int,
        q_trace: np.ndarray,
        t_trace: np.ndarray,
        pt_trace: np.ndarray,
    ) -> None:
        self.clips.append(
            {
                "tid": int(tid),
                "category": f"certified_{hops}hop",
                "title": f"Step {steps_done/1e6:.1f}M: CERTIFIED #{tid:03d} ({part} z*={z_tgt:.2f}m, {hops}h, {rel_pct:.0f}%)",
                "subtitle": f"{label} | held {hold_sec:.2f}s | final_err={final_err_cm:.1f}cm",
                "steps": int(steps_done),
                "z_tgt": float(z_tgt),
                "qpos": q_trace.astype(np.float32),
                "target": t_trace.astype(np.float32),
                "pt": pt_trace.astype(np.float32),
                "temp": np.zeros(len(q_trace), dtype=np.float32),
            }
        )
        # If over cap, keep highest-z and newest certified holds so highlights always showcase best progress
        if len(self.clips) > self.max_clips:
            by_z = sorted(range(len(self.clips)), key=lambda i: (-self.clips[i]["z_tgt"], -self.clips[i]["steps"]))
            keep = set(by_z[: self.max_clips // 2])
            for i in range(len(self.clips) - 1, -1, -1):
                if len(keep) >= self.max_clips:
                    break
                keep.add(i)
            self.clips = [self.clips[i] for i in sorted(keep)]

    def save_atomic(self) -> None:
        if not self.clips:
            return
        bundle: dict[str, Any] = {"robot": np.array("humanoid_neck")}
        meta = []
        for idx, c in enumerate(self.clips):
            qk, tk, pk, bk = f"qpos_{idx:03d}", f"target_{idx:03d}", f"pt_{idx:03d}", f"temp_{idx:03d}"
            bundle[qk] = c["qpos"]
            bundle[tk] = c["target"]
            bundle[pk] = c["pt"]
            bundle[bk] = c["temp"]
            meta.append(
                {
                    "id": idx, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                    "category": c["category"], "title": c["title"], "subtitle": c["subtitle"],
                    "steps": c["steps"],
                }
            )
        bundle["metadata_json"] = np.array(json.dumps(meta))
        tmp = self.path.parent / f".{self.path.name}.tmp.npz"
        np.savez_compressed(tmp, **bundle)
        os.replace(tmp, self.path)


def plot_factory_dashboard(
    history: list[dict[str, Any]],
    part_ids_np: np.ndarray,
    targets_np: np.ndarray,
    certified: list[bool],
    morph: dict[str, Any],
    out_dir: Path,
) -> None:
    if not history:
        return
    L = float(morph["L_span"])
    z_fl = float(morph["z_floor"])
    gnames = morph["geom_names"]
    G = len(gnames)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=140)
    fig.patch.set_facecolor("#10141d")
    for ax in axes.ravel():
        ax.set_facecolor("#161b26")
        ax.grid(True, alpha=0.22, linestyle="--")

    st = [r["steps"] / 1e6 for r in history]
    axes[0, 0].plot(st, [r["certified_total"] for r in history], color="#22c55e", lw=2.3, label="Certified Targets (Total)")
    axes[0, 0].plot(st, [r["certified_handoff"] for r in history], color="#38bdf8", ls="--", lw=1.9, label="Certified via 0-TP Handoff")
    axes[0, 0].legend(fontsize=8.5)
    axes[0, 0].set_title("A. Certified Reliable Calm-Hold Targets (>=80% Noisy Birth #0)")
    axes[0, 0].set_xlabel("GPU Physics Steps (Millions)")
    axes[0, 0].set_ylabel("Certified Targets")

    axes[0, 1].plot(st, [r["max_cert_z"] for r in history], color="#facc15", lw=2.2, label="Max Certified Target Z* (m)")
    axes[0, 1].plot(st, [r["mean_cert_z"] for r in history], color="#60a5fa", lw=1.8, label="Mean Certified Target Z* (m)")
    axes[0, 1].axhline(0.80 * L, color="#f472b6", ls=":", label=f"Standing Scale (0.80L={0.80*L:.2f}m)")
    axes[0, 1].legend(fontsize=8.5)
    axes[0, 1].set_title("B. Certified Target Height Wavefront (m)")
    axes[0, 1].set_xlabel("GPU Physics Steps (Millions)")

    # C. Certified % by Body Part
    cert_arr = np.array(certified, dtype=np.float32)
    pct_part = []
    for g in range(G):
        m = part_ids_np == g
        pct_part.append(100.0 * float(cert_arr[m].mean()) if np.any(m) else 0.0)
    y = np.arange(G)
    axes[1, 0].barh(y, pct_part, color="#22c55e", alpha=0.88)
    axes[1, 0].set_yticks(y)
    axes[1, 0].set_yticklabels(gnames, fontsize=8)
    axes[1, 0].set_xlim(0, 100)
    axes[1, 0].set_title("C. Certified Reliable Coverage per Body Part (%)")

    # D. Certified % by Height Band
    tz = targets_np[:, 2] - z_fl
    edges = [0.0, 0.25 * L, 0.50 * L, 0.75 * L, 1.00 * L, 1.20 * L]
    blbls = ["0-.25L", ".25-.50L", ".50-.75L", ".75-1.0L", "1.0-1.1L"]
    bpcts = []
    for bi in range(5):
        m = (tz >= edges[bi]) & (tz < edges[bi + 1])
        bpcts.append(100.0 * float(cert_arr[m].mean()) if np.any(m) else 0.0)
    axes[1, 1].bar(blbls, bpcts, color=["#4ade80", "#38bdf8", "#818cf8", "#facc15", "#f472b6"])
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].set_title("D. Certified Reliable Coverage by Height Band (%)")
    axes[1, 1].set_ylabel("Certified (%)")

    plt.tight_layout()
    tmp = out_dir / "training_curves.tmp.png"
    fig.savefig(tmp, facecolor=fig.get_facecolor())
    plt.close(fig)
    os.replace(tmp, out_dir / "training_curves.png")


def run_gpu_dagger_distillation(
    env: UniversalMjWarpEnv,
    cpu_eval_env: BlindRobotEnv,
    certified_skills: dict[int, dict[str, Any]],
    morph: dict[str, Any],
    part_ids_np: np.ndarray,
    targets_np: np.ndarray,
    labels: list[str],
    in_dim: int,
    intr_dim: int,
    ep_len: int,
    action_smoothing: float,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    """Closed-Loop DAgger: distill ONLY certified 0-teleport skills into ONE unified Shared Brain `Pi_shared`!"""
    cert_ids = sorted(certified_skills.keys())
    if not cert_ids:
        return {"n_certified_teachers": 0, "shared_held": 0, "retention_pct": 0.0}

    print(f"\n=== CLOSED-LOOP DAGGER DISTILLATION ({len(cert_ids)} Certified Skills -> 1 Shared Brain) ===", flush=True)
    L = float(morph["L_span"])
    G = int(morph["G"])
    dt = float(cpu_eval_env.model.opt.timestep * cpu_eval_env.frame_skip)
    r_bids = morph["robot_bids_list"]
    g_link_np = morph["geom_link_idx_np"]
    g_pos_np = morph["geom_pos_np"]

    shared_ac = HoldActorCritic(in_dim=in_dim, intr_dim=intr_dim, act_dim=env.act_dim, hidden=(512, 512, 256)).to(device)
    opt_s = torch.optim.Adam(shared_ac.parameters(), lr=1.2e-3)

    all_X: list[np.ndarray] = []
    all_Y: list[np.ndarray] = []

    # Round 0: pure teacher Birth #0 rollouts (3 jittered trials per certified skill)
    for k in cert_ids:
        ch = certified_skills[k]["chain"]
        for tr in range(3):
            ev = run_skill_chain_cpu(
                cpu_eval_env, ch, k, morph, part_ids_np, targets_np, device, ep_len,
                n_trials=1, stochastic_noise=(0.0 if tr == 0 else 0.015), record_first=True
            )
            if ev["solved"]:
                all_X.append(ev["demo_in"])
                all_Y.append(ev["demo_act"])

    def _fit_shared(epochs: int) -> float:
        X = torch.as_tensor(np.concatenate(all_X, axis=0), dtype=torch.float32, device=device)
        Y = torch.as_tensor(np.concatenate(all_Y, axis=0), dtype=torch.float32, device=device)
        with torch.no_grad():
            shared_ac.obs_rms.mean.zero_()
            shared_ac.obs_rms.var.fill_(1.0)
            shared_ac.obs_rms.count.fill_(1e-4)
            shared_ac.obs_rms.update(X[:, :intr_dim])
        M = X.shape[0]
        last_l = 0.0
        for _ in range(epochs):
            perm = torch.randperm(M, device=device)
            for s in range(0, M, 2048):
                idx = perm[s : s + 2048]
                mu_s, _, _ = shared_ac.forward_dist(X[idx])
                loss = F.mse_loss(mu_s, Y[idx])
                opt_s.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(shared_ac.parameters(), 2.0)
                opt_s.step()
                last_l = float(loss.item())
        return last_l

    l0 = _fit_shared(epochs=35)
    print(f"  [DAgger Rd 0] Teacher demos={sum(len(a) for a in all_X):,} | MSE={l0:.5f}", flush=True)

    # Rounds 1 & 2: Closed-loop DAgger (roll out Pi_shared in real MuJoCo, query frozen certified teacher on visited states!)
    for rd in (1, 2):
        added = 0
        for k in cert_ids:
            ch = certified_skills[k]["chain"]
            final_pid = int(part_ids_np[k])
            final_tgt = targets_np[k].astype(np.float64)
            obs, _ = cpu_eval_env.reset(seed=500 + rd * 100 + k)
            cur_gpts = all_geom_centers_world_cpu(cpu_eval_env.data, r_bids, g_link_np, g_pos_np)
            prev_gpts = cur_gpts.copy()
            hold_s = 0
            xs, ys = [], []

            t_g = 0
            for st_idx, (net, st_tid, st_dur) in enumerate(ch):
                st_pid = int(part_ids_np[st_tid])
                st_tgt = targets_np[st_tid].astype(np.float64)
                is_last = st_idx == (len(ch) - 1)
                steps_this = (ep_len - t_g) if is_last else min(st_dur, ep_len - t_g)
                for _ in range(steps_this):
                    x_f = cur_gpts[final_pid]
                    v_f = (x_f - prev_gpts[final_pid]) / dt if t_g > 0 else np.zeros(3, dtype=np.float64)
                    feat_f, _, _ = build_features_cpu(cpu_eval_env, obs, x_f, v_f, final_pid, final_tgt, hold_s, G, L, device)

                    # Query certified teacher on the exact state visited by Pi_shared!
                    x_st = cur_gpts[st_pid]
                    v_st = (x_st - prev_gpts[st_pid]) / dt if t_g > 0 else np.zeros(3, dtype=np.float64)
                    feat_st, _, _ = build_features_cpu(cpu_eval_env, obs, x_st, v_st, st_pid, st_tgt, (hold_s if is_last else 0), G, L, device)
                    a_teach = net.act_deterministic(feat_st).squeeze(0).cpu().numpy()
                    a_stud = shared_ac.act_deterministic(feat_f).squeeze(0).cpu().numpy()

                    xs.append(feat_f.squeeze(0).cpu().numpy())
                    ys.append(a_teach.astype(np.float32))

                    # Mix teacher + student (rd=1: 30% teacher, rd=2: 100% student rollout!)
                    a_exec = a_teach if (rd == 1 and np.random.random() < 0.30) else a_stud
                    obs, _, _, _, _ = cpu_eval_env.step(a_exec)
                    prev_gpts = cur_gpts.copy()
                    cur_gpts = all_geom_centers_world_cpu(cpu_eval_env.data, r_bids, g_link_np, g_pos_np)
                    x_fn = cur_gpts[final_pid]
                    v_fn = (x_fn - prev_gpts[final_pid]) / dt
                    in_h = (float(np.linalg.norm(final_tgt - x_fn)) <= HOLD_DIST_M) and (float(np.linalg.norm(v_fn)) <= HOLD_SPEED_MPS)
                    hold_s = (hold_s + 1) if in_h else 0
                    t_g += 1
            all_X.append(np.stack(xs, axis=0))
            all_Y.append(np.stack(ys, axis=0))
            added += len(xs)
        lr_d = 8e-4 if rd == 1 else 4e-4
        for pg in opt_s.param_groups:
            pg["lr"] = lr_d
        l_rd = _fit_shared(epochs=30)
        print(f"  [DAgger Rd {rd}] +{added:,} closed-loop corrections (total {sum(len(a) for a in all_X):,}) | MSE={l_rd:.5f}", flush=True)

    # Exact deterministic 0-teleport CPU eval of the single Shared Brain across ALL certified targets!
    shared_held = 0
    shared_errs = []
    sh_bundle: dict[str, Any] = {"robot": np.array("humanoid_neck")}
    sh_meta: list[dict[str, Any]] = []
    for k in cert_ids:
        pid = int(part_ids_np[k])
        tgt = targets_np[k].astype(np.float64)
        obs, _ = cpu_eval_env.reset(seed=0)
        cur_gpts = all_geom_centers_world_cpu(cpu_eval_env.data, r_bids, g_link_np, g_pos_np)
        prev_pt = cur_gpts[pid].copy()
        hs, max_hs = 0, 0
        dists, qs, pts, ts = [], [], [], []
        for t in range(ep_len):
            x_pt = cur_gpts[pid]
            v_pt = (x_pt - prev_pt) / dt if t > 0 else np.zeros(3, dtype=np.float64)
            feat, _, _ = build_features_cpu(cpu_eval_env, obs, x_pt, v_pt, pid, tgt, hs, G, L, device)
            act = shared_ac.act_deterministic(feat).squeeze(0).cpu().numpy()
            obs, _, _, _, _ = cpu_eval_env.step(act)
            prev_pt = x_pt.copy()
            cur_gpts = all_geom_centers_world_cpu(cpu_eval_env.data, r_bids, g_link_np, g_pos_np)
            xn = cur_gpts[pid]
            vn = (xn - prev_pt) / dt
            dn = float(np.linalg.norm(tgt - xn))
            sn = float(np.linalg.norm(vn))
            hs = (hs + 1) if (dn <= HOLD_DIST_M and sn <= HOLD_SPEED_MPS) else 0
            max_hs = max(max_hs, hs)
            dists.append(dn)
            qs.append(cpu_eval_env.data.qpos.astype(np.float32).copy())
            pts.append(xn.astype(np.float32).copy())
            ts.append(tgt.astype(np.float32).copy())
        ok = max_hs >= HOLD_TICKS_REQ
        if ok:
            shared_held += 1
            idx_s = len(sh_meta)
            if idx_s < 40:
                qk, tk, pk, bk = f"qpos_{idx_s:02d}", f"target_{idx_s:02d}", f"pt_{idx_s:02d}", f"temp_{idx_s:02d}"
                sh_bundle[qk] = np.stack(qs, axis=0)
                sh_bundle[tk] = np.stack(ts, axis=0)
                sh_bundle[pk] = np.stack(pts, axis=0)
                sh_bundle[bk] = np.zeros(len(qs), dtype=np.float32)
                sh_meta.append(
                    {
                        "id": idx_s, "key": qk, "target_key": tk, "pt_key": pk, "temp_key": bk,
                        "category": "shared_brain_hold",
                        "title": f"SHARED BRAIN #{k:03d} ({morph['geom_names'][pid]} z*={tgt[2]:.2f}m) HELD {max_hs*dt:.2f}s",
                        "subtitle": f"final_err={np.mean(dists[-25:])*100:.1f}cm | 1 unified network, 0 teleports",
                        "steps": k,
                    }
                )
        shared_errs.append(float(np.mean(dists[-25:])) * 100.0)

    if sh_meta:
        sh_bundle["metadata_json"] = np.array(json.dumps(sh_meta))
        np.savez_compressed(out_dir / "shared_brain_holds.npz", **sh_bundle)
    torch.save({"ac_state": shared_ac.state_dict(), "cert_ids": cert_ids}, out_dir / "shared_policy.pt")
    ret_pct = 100.0 * shared_held / max(1, len(cert_ids))
    print(
        f"  >>> SHARED BRAIN RESULT: Held {shared_held}/{len(cert_ids)} certified targets ({ret_pct:.1f}% retention!) | "
        f"mean_final_err={np.mean(shared_errs):.1f}cm",
        flush=True,
    )
    return {
        "n_certified_teachers": len(cert_ids),
        "shared_held": shared_held,
        "retention_pct": round(ret_pct, 1),
        "mean_final_err_cm": round(float(np.mean(shared_errs)), 2),
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    P = args.num_slots
    W = args.worlds_per_slot
    N = P * W
    assert N == args.num_slots * args.worlds_per_slot

    env = UniversalMjWarpEnv(
        robot="humanoid_neck",
        num_envs=N,
        action_smoothing=args.action_smoothing,
        motor_noise=0.0,
        sensor_noise=0.01,
        device=str(device),
    )
    cpu_eval_env = BlindRobotEnv(
        robot="humanoid_neck", max_steps=0, action_smoothing=args.action_smoothing, sensor_noise=0.0, randomize_reset=False
    )
    dt = float(env.model.opt.timestep * env.frame_skip)
    morph = introspect_morphology(env)
    G, L = int(morph["G"]), float(morph["L_span"])
    r_bids = morph["robot_bids"]
    g_link = morph["geom_link_idx"]
    g_pos = morph["geom_pos"]
    ext_set = set(env._ext_body_ids)
    r_bids_phys = torch.tensor([bi for bi in range(1, env.model.nbody) if bi not in ext_set], dtype=torch.long, device=device)

    B_TOTAL = args.bank_size
    part_ids_np, targets_np, labels = build_target_bank(morph, num_targets=B_TOTAL, seed=args.bank_seed)
    part_ids_gpu = torch.as_tensor(part_ids_np, dtype=torch.long, device=device)
    targets_gpu = torch.as_tensor(targets_np, dtype=torch.float32, device=device)

    # Bank state: queue of uncertified target IDs + paused CPU weights for rotated targets
    certified = [False] * B_TOTAL
    certified_skills: dict[int, dict[str, Any]] = {}
    paused_weights: dict[int, dict[str, torch.Tensor]] = {}
    queue: deque[int] = deque(range(B_TOTAL))
    slot_tid = [queue.popleft() for _ in range(P)]
    slot_age_upds = [0] * P
    slot_temp = torch.zeros(P, dtype=torch.long, device=device)
    slot_sr_ema = torch.zeros(P, device=device)
    slot_best_d = torch.full((P,), 9.9, device=device)
    slot_no_prog = torch.zeros(P, dtype=torch.long, device=device)

    # Certified 0-teleport Handoff Pool (stored BOTH as CPU metadata + contiguous GPU tensors!)
    handoff_meta: list[dict[str, Any]] = []
    ho_qpos_gpu: torch.Tensor | None = None
    ho_qvel_gpu: torch.Tensor | None = None
    ho_sact_gpu: torch.Tensor | None = None
    ho_gpts_gpu: torch.Tensor | None = None
    # Per-(target_id, handoff_idx) training solve counts so certification tests the winning handoff
    handoff_solve_counts: dict[tuple[int, int], int] = {}

    def _sync_handoff_tensors() -> None:
        nonlocal ho_qpos_gpu, ho_qvel_gpu, ho_sact_gpu, ho_gpts_gpu
        if not handoff_meta:
            return
        ho_qpos_gpu = torch.as_tensor(np.stack([h["qpos"] for h in handoff_meta]), dtype=torch.float32, device=device)
        ho_qvel_gpu = torch.as_tensor(np.stack([h["qvel"] for h in handoff_meta]), dtype=torch.float32, device=device)
        ho_sact_gpu = torch.as_tensor(np.stack([h["sact"] for h in handoff_meta]), dtype=torch.float32, device=device)
        ho_gpts_gpu = torch.as_tensor(np.stack([h["gpts"] for h in handoff_meta]), dtype=torch.float32, device=device)

    # Fixed slot mapping: world `w` ALWAYS belongs to slot `w // W`, lane `w % W`
    ar_n = torch.arange(N, device=device)
    w_slot = ar_n // W
    w_lane = ar_n % W
    is_exp_lane = w_lane >= (W // 2)
    is_ho_lane = (w_lane % 5) < 2  # 40% of lanes try certified handoffs when pool is non-empty!

    slot_tid_gpu = torch.tensor(slot_tid, dtype=torch.long, device=device)
    w_tid = slot_tid_gpu[w_slot]
    w_part = part_ids_gpu[w_tid]
    w_tgt = targets_gpu[w_tid]
    w_handoff_idx = torch.full((N,), -1, dtype=torch.long, device=device)

    obs = env.reset_all(q_jitter=0.015)
    cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link, g_pos)
    cur_pt = cur_gpts[ar_n, w_part]
    prev_pt = cur_pt.clone()
    hold_ticks = torch.zeros(N, dtype=torch.long, device=device)
    ep_step = torch.zeros(N, dtype=torch.long, device=device)
    ep_solved = torch.zeros(N, dtype=torch.bool, device=device)
    stall_ticks = torch.zeros(N, dtype=torch.long, device=device)
    best_d_ep = torch.linalg.norm(w_tgt - cur_pt, dim=-1)

    sample_in, _, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)
    in_dim = int(sample_in.shape[-1])
    intr_dim = int(obs.shape[-1]) + 9

    ac = PureBatchedPrivateAC(P=P, in_dim=in_dim, intr_dim=intr_dim, act_dim=env.act_dim, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)

    burst_rem = torch.zeros(N, dtype=torch.long, device=device)
    burst_dur = torch.ones(N, dtype=torch.long, device=device)
    burst_mode = torch.zeros(N, dtype=torch.long, device=device)
    burst_target = torch.zeros((N, env.act_dim), device=device)
    burst_freq = torch.ones((N, env.act_dim), device=device)
    cool_rem = torch.zeros(N, dtype=torch.long, device=device)

    R_STEPS = args.rollout_steps
    EP_LEN = args.ep_len
    steps_per_upd = R_STEPS * N
    total_updates = max(1, int(args.total_steps // steps_per_upd))

    buf_in = torch.empty((R_STEPS, P, W, in_dim), device=device)
    buf_act = torch.empty((R_STEPS, P, W, env.act_dim), device=device)
    buf_logp = torch.empty((R_STEPS, P, W), device=device)
    buf_rew = torch.empty((R_STEPS, P, W), device=device)
    buf_val = torch.empty((R_STEPS, P, W), device=device)
    buf_done = torch.empty((R_STEPS, P, W), device=device)
    buf_onpol = torch.empty((R_STEPS, P, W), dtype=torch.bool, device=device)
    buf_adv = torch.empty((R_STEPS, P, W), device=device)

    highlights = LiveCertifiedHighlights(out_dir / "highlights.npz", max_clips=80)
    history: list[dict[str, Any]] = []
    cert_via_handoff = 0
    rotations_total = 0

    cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)
    t_start = time.perf_counter()

    def _assign_slot_target(s: int, new_tid: int, save_old_tid: int | None = None) -> None:
        nonlocal w_tid, w_part, w_tgt
        if save_old_tid is not None:
            paused_weights[save_old_tid] = ac.save_slot_cpu(s)
        slot_tid[s] = new_tid
        slot_tid_gpu[s] = new_tid
        slot_age_upds[s] = 0
        slot_temp[s] = 0
        slot_sr_ema[s] = 0.0
        slot_best_d[s] = 9.9
        slot_no_prog[s] = 0

        if new_tid in paused_weights:
            ac.load_slot_cpu(s, paused_weights[new_tid], optimizer)
        else:
            # Optional clean warm-start from nearest certified SAME-PART skill if within 0.30m!
            pid_new = int(part_ids_np[new_tid])
            tgt_new = targets_np[new_tid]
            best_near_state = None
            best_near_d = 0.30
            for cid, cinfo in certified_skills.items():
                if int(part_ids_np[cid]) == pid_new and "slot_state" in cinfo:
                    dn = float(np.linalg.norm(targets_np[cid] - tgt_new))
                    if dn < best_near_d:
                        best_near_d = dn
                        best_near_state = cinfo["slot_state"]
            if best_near_state is not None:
                ac.load_slot_cpu(s, best_near_state, optimizer)
            else:
                ac.reset_slot_fresh(s, optimizer)

        w_tid = slot_tid_gpu[w_slot]
        w_part = part_ids_gpu[w_tid]
        w_tgt = targets_gpu[w_tid]

        # Reset slot `s`'s `W` worlds cleanly to Birth #0
        s_wids = torch.arange(s * W, (s + 1) * W, device=device)
        env.reset_worlds(s_wids, q_jitter=0.015)
        w_handoff_idx[s_wids] = -1
        gpts_s = all_geom_centers_world_gpu(
            env.xpos[s_wids][:, r_bids], env.xquat[s_wids][:, r_bids], g_link, g_pos
        )
        cur_pt[s_wids] = gpts_s[torch.arange(W, device=device), w_part[s_wids]]
        prev_pt[s_wids] = cur_pt[s_wids].clone()
        hold_ticks[s_wids] = 0
        ep_step[s_wids] = 0
        ep_solved[s_wids] = False
        best_d_ep[s_wids] = torch.linalg.norm(w_tgt[s_wids] - cur_pt[s_wids], dim=-1)
        burst_rem[s_wids] = 0
        cool_rem[s_wids] = 0
        stall_ticks[s_wids] = 0

    print(
        f"=== VECTORIZED ISOLATED-UNTIL-RELIABLE FACTORY | Bank={B_TOTAL} Targets ({G} Body Parts) | "
        f"Arena={P} Slots x {W} Worlds = {N:,} GPU Envs | total={args.total_steps/1e6:.1f}M steps ({total_updates} upds) ===\n"
        f"  Live Certified Calm Holds: watch.py --playable {out_dir / 'highlights.npz'}",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        with torch.no_grad():
            for t in range(R_STEPS):
                cur_pw = cur_in.view(P, W, in_dim)
                if t % 4 == 0:
                    ac.update_rms_batched(cur_pw[:, :, :intr_dim])

                mu_pw, std_pw, val_pw = ac.forward_batched(cur_pw)
                mu_c = mu_pw.reshape(N, env.act_dim)
                std_c = std_pw.reshape(N, env.act_dim)
                val = val_pw.reshape(N)

                w_temp = slot_temp[w_slot]
                std_eff = torch.where(
                    (is_exp_lane & (w_temp > 0)).unsqueeze(-1),
                    torch.clamp(std_c * (1.0 + 0.30 * w_temp.float().unsqueeze(-1)), max=1.0),
                    std_c,
                )
                act_raw = torch.distributions.Normal(mu_c, std_eff).sample()
                logp = torch.distributions.Normal(mu_c, std_c).log_prob(act_raw).sum(dim=-1)

                # Private exploratory bursts ONLY on explorer half of stuck slots (`temp >= 2`)
                can_b = is_exp_lane & (w_temp >= 2) & (burst_rem == 0) & (cool_rem == 0) & (hold_ticks == 0) & (~ep_solved) & (stall_ticks >= 20)
                start_b = can_b & (torch.rand(N, device=device) < (0.04 * w_temp.float()))
                if bool(start_b.any()):
                    sb = torch.where(start_b)[0]
                    nb = int(sb.numel())
                    durs = torch.randint(8, 22, (nb,), device=device)
                    burst_rem[sb] = durs
                    burst_dur[sb] = durs
                    burst_mode[sb] = torch.randint(0, 3, (nb,), device=device)
                    raw_u = torch.empty((nb, env.act_dim), device=device).uniform_(-1.0, 1.0)
                    burst_target[sb] = torch.tanh(raw_u * 2.5)
                    burst_freq[sb] = torch.empty((nb, env.act_dim), device=device).uniform_(0.6, 2.8) * math.pi

                in_burst = burst_rem > 0
                if bool(in_burst.any()):
                    bi = torch.where(in_burst)[0]
                    ph = 1.0 - (burst_rem[bi].float() / burst_dur[bi].float().clamp(min=1.0))
                    a_h = burst_target[bi]
                    a_o = torch.sin(ph.unsqueeze(-1) * burst_freq[bi] + burst_target[bi] * math.pi)
                    fs = torch.where(ph < 0.45, torch.full_like(ph, 1.0), torch.full_like(ph, -1.0)).unsqueeze(-1)
                    a_w = torch.sign(burst_target[bi]) * fs
                    a_cr = torch.where((burst_mode[bi] == 0).unsqueeze(-1), a_h, a_o)
                    a_cr = torch.where((burst_mode[bi] == 2).unsqueeze(-1), a_w, a_cr)
                    act_raw = act_raw.clone()
                    act_raw[bi] = torch.clamp(a_cr, -1.0, 1.0)
                    burst_rem[bi] -= 1
                    just_ended = bi[burst_rem[bi] == 0]
                    if just_ended.numel() > 0:
                        cool_rem[just_ended] = 60
                        stall_ticks[just_ended] = 0
                cool_rem = torch.clamp(cool_rem - 1, min=0)

                act_exec = torch.clamp(act_raw, -1.0, 1.0)
                obs_next, _, bad_env = env.step(act_exec)

                min_bz = env.xpos[:, r_bids_phys, 2].min(dim=-1).values
                root_spd = torch.linalg.norm(env.qvel[:, env._root_dof_adr : env._root_dof_adr + 3], dim=-1)
                bad = bad_env | (min_bz < -0.005) | (root_spd > 10.0)

                prev_pt = cur_pt
                cur_gpts = all_geom_centers_world_gpu(env.xpos[:, r_bids], env.xquat[:, r_bids], g_link, g_pos)
                cur_pt = cur_gpts[ar_n, w_part]
                v_pt = (cur_pt - prev_pt) / dt
                d_pos = torch.linalg.norm(w_tgt - cur_pt, dim=-1)
                pt_spd = torch.linalg.norm(v_pt, dim=-1)

                r_close = 0.60 * torch.exp(-d_pos / 0.35) + 1.40 * torch.exp(-d_pos / 0.10)
                r_prog = 2.50 * torch.clamp(prev_d_pos - d_pos, -0.06, 0.06) / 0.06
                in_zone = (d_pos <= HOLD_DIST_M) & (~bad)
                in_calm_hold = in_zone & (pt_spd <= HOLD_SPEED_MPS)
                r_calm = 2.20 * in_zone.float() * torch.exp(-pt_spd / 0.25)

                hold_ticks = torch.where(in_calm_hold, hold_ticks + 1, torch.zeros_like(hold_ticks))
                just_solved = (hold_ticks == HOLD_TICKS_REQ) & (~ep_solved)
                ep_solved = ep_solved | just_solved

                r_streak = 0.20 * torch.clamp(hold_ticks.float(), max=float(HOLD_TICKS_REQ)) * in_calm_hold.float()
                r_sust = 2.50 * (ep_solved & in_calm_hold).float()

                # Vectorized batched state-novelty ONLY on explorer half of stuck slots (`temp >= 2`)!
                r_nov = torch.zeros(N, device=device)
                if (t % 4 == 0) and bool((slot_temp >= 2).any()):
                    rq = env.xquat[:, env._root_body_id]
                    ge = _quat_rotate_inv(rq, env._grav_world.expand(N, 3))
                    rp_z = env.xpos[:, env._root_body_id, 2:3] / L
                    rp_xy = torch.clamp(env.xpos[:, env._root_body_id, 0:2] / L, -2.0, 2.0)
                    p_desc = torch.cat([ge, 1.5 * rp_z, rp_xy], dim=-1).view(P, W, 6)
                    # Batched cdist over explorer half `(P, W//2, 6)` vs 64 subsampled refs `(P, 64, 6)` -> ONE GPU op!
                    p_exp = p_desc[:, W // 2 :, :]
                    p_ref = p_exp[:, :: max(1, (W // 2) // 64), :]
                    dm = torch.cdist(p_exp, p_ref)  # (P, W//2, <=64)
                    kd = torch.topk(dm, k=min(5, p_ref.shape[1]), largest=False, dim=-1).values.mean(dim=-1)  # (P, W//2)
                    nov_pw = torch.zeros((P, W), device=device)
                    nov_pw[:, W // 2 :] = 0.25 * torch.clamp(kd, 0.0, 2.0) * (slot_temp >= 2).float().unsqueeze(-1)
                    r_nov = nov_pw.reshape(N)

                rew = r_close + r_prog + r_calm + r_streak + 15.0 * just_solved.float() + r_sust + r_nov - 5.0 * bad.float()

                imp = (d_pos < best_d_ep - 0.015) | in_zone
                best_d_ep = torch.minimum(best_d_ep, d_pos)
                stall_ticks = torch.where(imp | in_burst, torch.zeros_like(stall_ticks), stall_ticks + 1)

                ep_step += 1
                timeout = ep_step >= EP_LEN
                done = bad | timeout

                if bool(done.any()):
                    done_pw = done.view(P, W)
                    sol_pw = ep_solved.view(P, W)
                    bd_pw = best_d_ep.view(P, W)
                    has_d = done_pw.any(dim=1)
                    if bool(has_d.any()):
                        # Vectorized per-slot EMA update
                        cnt_d = done_pw.float().sum(dim=1).clamp(min=1.0)
                        sr_d = (sol_pw & done_pw).float().sum(dim=1) / cnt_d
                        slot_sr_ema = torch.where(has_d, 0.85 * slot_sr_ema + 0.15 * sr_d, slot_sr_ema)
                        md_d = torch.where(done_pw, bd_pw, torch.full_like(bd_pw, 9.9)).min(dim=1).values
                        imp_s = has_d & (md_d < slot_best_d - 0.015)
                        slot_best_d = torch.where(imp_s, md_d, slot_best_d)
                        slot_no_prog = torch.where(imp_s, torch.zeros_like(slot_no_prog), slot_no_prog)
                        # Record winning handoff counts ONLY for solved worlds (tiny set)
                        sol_done = done & ep_solved & (w_handoff_idx >= 0)
                        if bool(sol_done.any()):
                            sd_ids = torch.where(sol_done)[0]
                            t_list = w_tid[sd_ids].tolist()
                            h_list = w_handoff_idx[sd_ids].tolist()
                            for tk_v, hi_v in zip(t_list, h_list):
                                handoff_solve_counts[(tk_v, hi_v)] = handoff_solve_counts.get((tk_v, hi_v), 0) + 1

                next_in_pre, _, _ = build_features_gpu(env, obs_next, cur_pt, v_pt, w_part, w_tgt, hold_ticks, G, L)
                if bool((timeout & (~bad)).any()):
                    _, _, nv_pw = ac.forward_batched(next_in_pre.view(P, W, in_dim))
                    nv_flat = nv_pw.reshape(N)
                    to_m = timeout & (~bad)
                    rew = torch.where(to_m, rew + args.gamma * nv_flat, rew)

                buf_in[t] = cur_pw
                buf_act[t] = act_raw.view(P, W, env.act_dim)
                buf_logp[t] = logp.view(P, W)
                buf_rew[t] = rew.view(P, W)
                buf_val[t] = val_pw
                buf_done[t] = done.float().view(P, W)
                buf_onpol[t] = ((~in_burst) & (~(is_exp_lane & (w_temp > 0)))).view(P, W)

                # Fully vectorized reset + certified 0-teleport handoff branching!
                if bool(done.any()):
                    d_ids = torch.where(done)[0]
                    use_ho = torch.zeros(d_ids.numel(), dtype=torch.bool, device=device)
                    if ho_qpos_gpu is not None and ho_qpos_gpu.shape[0] > 0:
                        d_slots = w_slot[d_ids]
                        use_ho = is_ho_lane[d_ids] & (slot_sr_ema[d_slots] < 0.70)

                    b0_ids = d_ids[~use_ho]
                    ho_ids = d_ids[use_ho]
                    if b0_ids.numel() > 0:
                        env.reset_worlds(b0_ids, q_jitter=0.015)
                        w_handoff_idx[b0_ids] = -1
                    if ho_ids.numel() > 0 and ho_qpos_gpu is not None and ho_gpts_gpu is not None:
                        M_hp = ho_qpos_gpu.shape[0]
                        n_ho = int(ho_ids.numel())
                        # Vectorized: 50% nearest certified handoff for each world's (part, target), 50% uniform!
                        # Compute `(P, M_hp)` distance matrix once for the 32 active slots (< 0.05 ms!)
                        p_parts = part_ids_gpu[slot_tid_gpu]         # (P,)
                        p_tgts = targets_gpu[slot_tid_gpu]           # (P, 3)
                        slot_ho_pts = ho_gpts_gpu[:, p_parts, :].permute(1, 0, 2)  # (P, M_hp, 3)
                        slot_dmat = torch.linalg.norm(slot_ho_pts - p_tgts.unsqueeze(1), dim=-1)  # (P, M_hp)
                        top_k = min(3, M_hp)
                        slot_top = torch.topk(slot_dmat, k=top_k, largest=False, dim=-1).indices  # (P, top_k)

                        h_slots = w_slot[ho_ids]
                        rand_k = torch.randint(0, top_k, (n_ho,), device=device)
                        best_hi = slot_top[h_slots, rand_k]
                        unif_hi = torch.randint(0, M_hp, (n_ho,), device=device)
                        chosen_hi = torch.where(torch.rand(n_ho, device=device) < 0.55, best_hi, unif_hi)

                        env.branch_from_snapshots(
                            ho_ids, ho_qpos_gpu[chosen_hi], ho_qvel_gpu[chosen_hi], ho_sact_gpu[chosen_hi],
                            q_jitter=0.015, v_jitter=0.02,
                        )
                        w_handoff_idx[ho_ids] = chosen_hi

                    cur_gpts_d = all_geom_centers_world_gpu(
                        env.xpos[d_ids][:, r_bids], env.xquat[d_ids][:, r_bids], g_link, g_pos
                    )
                    cur_pt[d_ids] = cur_gpts_d[torch.arange(d_ids.numel(), device=device), w_part[d_ids]]
                    prev_pt[d_ids] = cur_pt[d_ids].clone()
                    hold_ticks[d_ids] = 0
                    ep_step[d_ids] = 0
                    ep_solved[d_ids] = False
                    best_d_ep[d_ids] = torch.linalg.norm(w_tgt[d_ids] - cur_pt[d_ids], dim=-1)
                    burst_rem[d_ids] = 0
                    cool_rem[d_ids] = 0
                    stall_ticks[d_ids] = 0
                    obs_next = env.get_obs(apply_noise=True)
                    v_pt[d_ids] = 0.0

                obs = obs_next
                cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, v_pt, w_part, w_tgt, hold_ticks, G, L)

            # Vectorized GAE over `(R_STEPS, P, W)`
            _, _, next_v_pw = ac.forward_batched(cur_in.view(P, W, in_dim))
            last_gae = torch.zeros((P, W), device=device)
            for t in reversed(range(R_STEPS)):
                nv = next_v_pw if t == R_STEPS - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                buf_adv[t] = last_gae
            buf_ret = buf_adv + buf_val

        # Pure Batched Per-Slot PPO Update (`ONE torch.bmm` updates all 32 isolated policies simultaneously!)
        B_slot = R_STEPS * W
        s_in = buf_in.permute(1, 0, 2, 3).reshape(P, B_slot, in_dim)
        s_act = buf_act.permute(1, 0, 2, 3).reshape(P, B_slot, env.act_dim)
        s_logp = buf_logp.permute(1, 0, 2).reshape(P, B_slot)
        s_adv = buf_adv.permute(1, 0, 2).reshape(P, B_slot)
        s_ret = buf_ret.permute(1, 0, 2).reshape(P, B_slot)
        s_on = buf_onpol.permute(1, 0, 2).reshape(P, B_slot)

        # Normalize advantage independently per slot `s` over its own calm ticks
        on_f = s_on.float()
        on_cnt = on_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        adv_m = (s_adv * on_f).sum(dim=1, keepdim=True) / on_cnt
        adv_v = (((s_adv - adv_m).pow(2) * on_f).sum(dim=1, keepdim=True) / on_cnt).clamp(min=1e-6)
        s_adv = (s_adv - adv_m) / torch.sqrt(adv_v)

        mb_slot = B_slot // 4  # 4 minibatches per epoch (`2048` transitions per slot per minibatch)
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_slot, device=device)
            for st_i in range(0, B_slot, mb_slot):
                mb = perm[st_i : st_i + mb_slot]
                mu_b, std_b, v_b = ac.forward_batched(s_in[:, mb, :])
                dist_b = torch.distributions.Normal(mu_b, std_b)
                new_lp = dist_b.log_prob(s_act[:, mb, :]).sum(dim=-1)
                ent_b = dist_b.entropy().sum(dim=-1)

                v_loss = 0.5 * (v_b - s_ret[:, mb]).pow(2).mean(dim=1)  # (P,)
                on_b = s_on[:, mb].float()
                on_denom = on_b.sum(dim=1).clamp(min=1.0)
                lr_b = torch.clamp(new_lp - s_logp[:, mb], -6.0, 6.0)
                rat_b = torch.exp(lr_b)
                pg1 = -s_adv[:, mb] * rat_b
                pg2 = -s_adv[:, mb] * torch.clamp(rat_b, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = (torch.maximum(pg1, pg2) * on_b).sum(dim=1) / on_denom
                ent_loss = (ent_b * on_b).sum(dim=1) / on_denom

                # Sum across independent slots `P` -> exact independent gradient per slot!
                loss = (pg_loss + args.vf_coef * v_loss - args.ent_coef * ent_loss).sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # TRUE per-slot independent gradient clipping (ZERO coupling between slots!)
                with torch.no_grad():
                    gn2 = torch.zeros(P, device=device)
                    for p in ac.parameters():
                        if p.grad is not None:
                            gn2 += p.grad.reshape(P, -1).pow(2).sum(dim=1)
                    gn = torch.sqrt(gn2 + 1e-12)
                    scale = torch.clamp(1.0 / gn, max=1.0)
                    for p in ac.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale.view(P, *([1] * (p.grad.ndim - 1))))
                optimizer.step()

        # Per-slot age + private temperature thermostat
        for s in range(P):
            slot_age_upds[s] += 1
        if upd % 5 == 0:
            for s in range(P):
                if float(slot_sr_ema[s].item()) >= 0.40:
                    slot_temp[s] = 0
                    slot_no_prog[s] = 0
                else:
                    slot_no_prog[s] += 1
                    if int(slot_no_prog[s].item()) % 2 == 0:
                        slot_temp[s] = min(3, int(slot_temp[s].item()) + 1)

        # Periodic Certification Gate + Dynamic Slot Rotation!
        steps_done = upd * steps_per_upd
        if upd % args.eval_every == 0 or upd == total_updates:
            newly_cert = 0
            any_slot_changed = False
            for s in range(P):
                k = slot_tid[s]
                if certified[k]:
                    continue
                # Fast pre-filter: only run CPU certification when slot shows real solving signal OR every 3rd check
                if float(slot_sr_ema[s].item()) < 0.08 and (upd % (args.eval_every * 3) != 0) and upd != total_updates:
                    continue

                net_s = ac.export_single(s)
                cands: list[tuple[int, list[tuple[SinglePrivateAC, int, int]]]] = [(-1, [(net_s, k, EP_LEN)])]
                ho_cands = sorted(
                    [(cnt, hi) for (tk, hi), cnt in handoff_solve_counts.items() if tk == k and hi >= 0],
                    reverse=True,
                )[:2]
                for _, hi in ho_cands:
                    h = handoff_meta[hi]
                    rem_t = max(40, EP_LEN - int(h["tick"]))
                    cands.append((hi, list(h["prefix_chain"]) + [(net_s, k, rem_t)]))

                win_cand = None
                for hi, ch in cands:
                    ev1 = run_skill_chain_cpu(
                        cpu_eval_env, ch, k, morph, part_ids_np, targets_np, device, EP_LEN, n_trials=1, stochastic_noise=0.0
                    )
                    if ev1["solved"]:
                        # Run STRICT 10-trial noisy Birth #0 Reliability Gate (>= 80%!)
                        rel = run_skill_chain_cpu(
                            cpu_eval_env, ch, k, morph, part_ids_np, targets_np, device, EP_LEN,
                            n_trials=10, stochastic_noise=0.02, record_first=True
                        )
                        if rel["solve_rate"] >= 0.80:
                            win_cand = (hi, ch, rel)
                            break

                if win_cand is not None:
                    hi_w, ch_w, rel_w = win_cand
                    certified[k] = True
                    newly_cert += 1
                    if hi_w >= 0:
                        cert_via_handoff += 1
                    certified_skills[k] = {
                        "chain": ch_w,
                        "handoff_src": hi_w,
                        "reliability": rel_w["solve_rate"],
                        "hold_sec": rel_w["max_hold_sec"],
                        "final_err_cm": rel_w["final_err_cm"],
                        "slot_state": ac.save_slot_cpu(s),
                    }
                    # Save verified 0-teleport calm hold to live highlights.npz!
                    highlights.add_certified(
                        tid=k, label=labels[k], part=morph["geom_names"][int(part_ids_np[k])],
                        hops=len(ch_w), rel_pct=100.0 * rel_w["solve_rate"],
                        hold_sec=rel_w["max_hold_sec"], final_err_cm=rel_w["final_err_cm"],
                        z_tgt=float(targets_np[k, 2]), steps_done=steps_done,
                        q_trace=rel_w["q_trace"], t_trace=rel_w["t_trace"], pt_trace=rel_w["pt_trace"],
                    )
                    # Add 0-teleport handoff launchpads (cap pool at 120 diverse launchpads!)
                    if len(ch_w) <= 2 and len(handoff_meta) < 120:
                        snaps = capture_certified_handoff_snaps_cpu(
                            cpu_eval_env, ch_w, morph, part_ids_np, targets_np, device, sample_ticks=(50, 100)
                        )
                        handoff_meta.extend(snaps)
                        _sync_handoff_tensors()

                    # IMMEDIATELY rotate next uncertified target from queue into freed slot `s`!
                    while queue and certified[queue[0]]:
                        queue.popleft()
                    if queue:
                        nxt_k = queue.popleft()
                        _assign_slot_target(s, nxt_k, save_old_tid=None)
                        any_slot_changed = True

            # Stuck-slot rotation: NEVER kick out a slot that is still improving or near holding!
            # Only rotate if slot has worked >= `rotate_after` updates AND made zero recent progress AND low solve rate.
            if queue and upd < total_updates:
                for s in range(P):
                    k = slot_tid[s]
                    if (
                        (not certified[k])
                        and slot_age_upds[s] >= args.rotate_after
                        and int(slot_no_prog[s].item()) >= 8
                        and float(slot_sr_ema[s].item()) < 0.05
                    ):
                        while queue and certified[queue[0]]:
                            queue.popleft()
                        if queue:
                            nxt_k = queue.popleft()
                            queue.append(k)
                            _assign_slot_target(s, nxt_k, save_old_tid=k)
                            rotations_total += 1
                            any_slot_changed = True

            if any_slot_changed:
                obs = env.get_obs(apply_noise=True)
                cur_in, prev_d_pos, _ = build_features_gpu(env, obs, cur_pt, torch.zeros_like(cur_pt), w_part, w_tgt, hold_ticks, G, L)

            if newly_cert > 0:
                highlights.save_atomic()

            n_cert = sum(certified)
            cert_zs = [float(targets_np[k, 2]) for k in range(B_TOTAL) if certified[k]]
            max_cz = max(cert_zs) if cert_zs else 0.0
            mean_cz = float(np.mean(cert_zs)) if cert_zs else 0.0
            sps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            n_near = int((slot_best_d < 0.10).sum().item())
            max_sr = float(slot_sr_ema.max().item())
            med_d = float(slot_best_d.median().item()) * 100.0
            rec = {
                "upd": upd,
                "steps": steps_done,
                "sps": round(sps, 0),
                "certified_total": n_cert,
                "certified_pct": round(100.0 * n_cert / B_TOTAL, 1),
                "certified_handoff": cert_via_handoff,
                "max_cert_z": round(max_cz, 3),
                "mean_cert_z": round(mean_cz, 3),
                "handoff_pool": len(handoff_meta),
                "rotations": rotations_total,
            }
            history.append(rec)
            print(
                f"upd {upd:3d}/{total_updates} | {steps_done/1e6:5.1f}M ({sps/1e3:5.1f}k/s) | "
                f"CERT={n_cert:3d}/{B_TOTAL} ({rec['certified_pct']:4.1f}%) [+{newly_cert:2d}, ho={cert_via_handoff}] | "
                f"maxZ*={max_cz:.2f}m | active:<10cm={n_near:2d}/32 maxSR={max_sr:.2f} medD={med_d:4.1f}cm | pool={len(handoff_meta):3d} rot={rotations_total:2d}",
                flush=True,
            )
            if upd % (args.eval_every * 2) == 0 or upd == total_updates:
                plot_factory_dashboard(history, part_ids_np, targets_np, certified, morph, out_dir)
            if n_cert == B_TOTAL:
                print(f"  >>> ALL {B_TOTAL} TARGETS CERTIFIED RELIABLE!", flush=True)
                break

    # Finalize highlights + Dashboard + Closed-Loop DAgger Shared Brain!
    highlights.save_atomic()
    plot_factory_dashboard(history, part_ids_np, targets_np, certified, morph, out_dir)

    dagger_summary = run_gpu_dagger_distillation(
        env=env,
        cpu_eval_env=cpu_eval_env,
        certified_skills=certified_skills,
        morph=morph,
        part_ids_np=part_ids_np,
        targets_np=targets_np,
        labels=labels,
        in_dim=in_dim,
        intr_dim=intr_dim,
        ep_len=EP_LEN,
        action_smoothing=args.action_smoothing,
        device=device,
        out_dir=out_dir,
    )

    # Render a clean 8-row filmstrip of the HIGHEST-Z certified calm holds!
    top_cert = sorted(certified_skills.keys(), key=lambda k: -float(targets_np[k, 2]))[:8]
    if top_cert:
        renderer = mujoco.Renderer(cpu_eval_env.model, height=200, width=260)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(cpu_eval_env.model, cam)
        cam.distance = 2.45
        cam.elevation = -20.0
        cam.azimuth = 125.0
        root_bid = int(cpu_eval_env.model.body(cpu_eval_env._root_name).id)
        top_bid = int(cpu_eval_env.model.body(cpu_eval_env._top_body_name).id)
        strip_rows = []
        for k in top_cert:
            ch = certified_skills[k]["chain"]
            ev = run_skill_chain_cpu(
                cpu_eval_env, ch, k, morph, part_ids_np, targets_np, device, EP_LEN,
                n_trials=1, stochastic_noise=0.0, record_first=True
            )
            hs = max(0, ev["hold_end_t"] - ev["max_hold_ticks"] + 1) if ev["hold_end_t"] >= HOLD_TICKS_REQ else 0
            f_idxs = [0, max(1, hs // 2), max(1, hs - 10), hs, (hs + max(hs, ev["hold_end_t"])) // 2, max(hs, ev["hold_end_t"])]
            d_vis = mujoco.MjData(cpu_eval_env.model)
            tiles = []
            for fi in f_idxs:
                fi = min(fi, len(ev["q_trace"]) - 1)
                d_vis.qpos[:] = ev["q_trace"][fi].astype(np.float64)
                mujoco.mj_forward(cpu_eval_env.model, d_vis)
                cam.lookat[0] = float(d_vis.xpos[root_bid, 0])
                cam.lookat[1] = float(d_vis.xpos[root_bid, 1])
                cam.lookat[2] = max(0.22, min(0.78, float(d_vis.xpos[top_bid, 2]) * 0.50))
                renderer.update_scene(d_vis, camera=cam)
                _add_3d_target_markers(renderer.scene, ev["pt_trace"][fi], ev["t_trace"][fi], boredom_temp=0.0)
                im = Image.fromarray(renderer.render().copy())
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, 260, 20], fill=(12, 16, 24))
                col = (110, 245, 150) if ev["dists"][fi] <= HOLD_DIST_M else (220, 230, 245)
                dr.text((5, 4), f"t={fi*dt:.2f}s err={ev['dists'][fi]*100:.1f}cm v={ev['spds'][fi]:.2f}", fill=col)
                tiles.append(np.asarray(im))
            row = np.concatenate(tiles, axis=1)
            hdr = Image.new("RGB", (row.shape[1], 26), (16, 20, 30))
            dh = ImageDraw.Draw(hdr)
            dh.text(
                (8, 6),
                f"CERTIFIED #{k:03d} ({morph['geom_names'][int(part_ids_np[k])]} z*={targets_np[k,2]:.2f}m, {len(ch)}h, "
                f"{certified_skills[k]['reliability']*100:.0f}%) | held {ev['max_hold_sec']:.2f}s | final={ev['final_err_cm']:.1f}cm",
                fill=(100, 250, 145),
            )
            strip_rows.append(np.concatenate([np.asarray(hdr), row], axis=0))
        renderer.close()
        Image.fromarray(np.concatenate(strip_rows, axis=0)).save(out_dir / "top_certified_filmstrip.png")

    cpu_eval_env.close()

    # Per-height-band final breakdown
    tz = targets_np[:, 2] - float(morph["z_floor"])
    edges = [0.0, 0.25 * L, 0.50 * L, 0.75 * L, 1.00 * L, 1.20 * L]
    blbls = ["0-.25L", ".25-.50L", ".50-.75L", ".75-1.0L", "1.0-1.1L"]
    cert_arr = np.array(certified, dtype=np.bool_)
    band_stats = {}
    for bi in range(5):
        m = (tz >= edges[bi]) & (tz < edges[bi + 1])
        band_stats[blbls[bi]] = {
            "certified": int(cert_arr[m].sum()),
            "total": int(m.sum()),
            "pct": round(100.0 * float(cert_arr[m].mean()), 1) if np.any(m) else 0.0,
        }

    summary = {
        "bank_size": B_TOTAL,
        "certified_total": int(sum(certified)),
        "certified_pct": round(100.0 * sum(certified) / B_TOTAL, 1),
        "certified_via_handoff": cert_via_handoff,
        "max_certified_z": round(max((float(targets_np[k, 2]) for k in certified_skills), default=0.0), 3),
        "band_stats": band_stats,
        "dagger_shared_brain": dagger_summary,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FINAL 256-TARGET ISOLATED FACTORY SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, default="checkpoints_bank256_isolated")
    p.add_argument("--bank-size", type=int, default=256)
    p.add_argument("--bank-seed", type=int, default=202612)
    p.add_argument("--num-slots", type=int, default=32)
    p.add_argument("--worlds-per-slot", type=int, default=256)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--ep-len", type=int, default=EP_LEN_DEFAULT)
    p.add_argument("--total-steps", type=int, default=80_000_000)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.20)
    p.add_argument("--vf-coef", type=float, default=0.50)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--action-smoothing", type=float, default=0.55)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--rotate-after", type=int, default=35)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
