"""Unified Modular Discovery CLI (`queries/run_modular.py`).

Mix and match ANY robot `.xml`, ANY task plug-in (`jumps`, `locomotion`, or `recovery`), and ANY exploration strategy
(`white`, `pink_adaptive`, `rnd_pink`, `levy_quench`, `domino_diverse`, `layer_craziness`) with optional Ready posture
initialization (`--init-posture`) and datasheet hardware noise/limits (`--respect-hardware`).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from queries.exploration_strategies import EXPLORER_CHOICES, ExplorationController
from queries.ppo_solver import run_modular_ppo
from queries.task_biped_clean import CleanBipedTask
from queries.task_locomotion import LocomotionTask
from queries.task_physics_jumps import PhysicsJumpsTask
from queries.task_recovery import RecoveryTask

_STOP = False


def _on_sig(signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True
    print(f"[SIGNAL {signum}] Graceful stop requested — saving atomic checkpoint.", flush=True)


def _resolve_hardware_specs(robot: str, respect_hw: bool, mn: float | None, sn: float | None, pw: float | None) -> tuple[float, float, float]:
    stem = Path(robot).stem
    bio_path = _REPO_ROOT / "configs" / "biology" / f"{stem}_biology.json"
    def_mn, def_sn, def_pw = (0.02, 0.015, 0.25) if respect_hw else (0.0, 0.0, 0.0)
    if respect_hw and bio_path.is_file():
        bio = json.loads(bio_path.read_text(encoding="utf-8"))
        def_mn = float(bio.get("motor_noise", def_mn))
        def_sn = float(bio.get("sensor_noise", def_sn))
        def_pw = float(bio.get("pain_weight", def_pw))
    return (
        float(mn) if mn is not None else def_mn,
        float(sn) if sn is not None else def_sn,
        float(pw) if pw is not None else def_pw,
    )


def main() -> None:
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    ap = argparse.ArgumentParser(description="Modular Robot Capability Solver (Task x Exploration x Body)")
    ap.add_argument("--robot", type=str, default="humanoid_neck", help="Built-in robot name or path to any MuJoCo .xml")
    ap.add_argument("--task", choices=["stand", "walk", "jumps", "locomotion", "recovery"], required=True)
    ap.add_argument("--explorer", choices=list(EXPLORER_CHOICES), default="pink_adaptive")
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--init-weights", type=str, default=None, help="Warm-start actor weights from solved prerequisite task")
    ap.add_argument("--max-temp", type=float, default=None, help="Optional upper bound on adaptive exploration temperature")

    # Ready initialization & hardware noise/limit options
    ap.add_argument("--init-posture", type=str, default=None, help="Path to ready_poses.pt from Step 2")
    ap.add_argument("--ready-key", type=str, default="ready_upright", choices=["ready_upright", "ready_inverted"])
    ap.add_argument("--hang-bank", type=str, default=None, help="Optional checkpoint_resume.pt with posture_bank")
    ap.add_argument("--respect-hardware", action="store_true", help="Enable datasheet motor/sensor noise & structural overload pain")
    ap.add_argument("--motor-noise", type=float, default=None)
    ap.add_argument("--sensor-noise", type=float, default=None)
    ap.add_argument("--pain-weight", type=float, default=None)

    # Task options
    ap.add_argument("--focus-jump", type=int, default=None, help="Optional single jump index 0..5 (2 = 03_highest_lowest_point)")
    ap.add_argument("--unconstrained", action="store_true", help="Zero-prior unconstrained max-v locomotion (gate === 1.0)")
    ap.add_argument("--start-from-home", action="store_true", help="Start unconstrained locomotion from resting floor pose")
    ap.add_argument("--queries", type=str, default="configs/queries/mode_1_upright_front_high.json")
    ap.add_argument("--num-branches", type=int, default=6, help="Parallel branches K when unconstrained or focus-jump is set")
    ap.add_argument("--cot-weight", type=float, default=0.0)

    # Solver options
    ap.add_argument("--envs-per-mode", type=int, default=1344)
    ap.add_argument("--episode-steps", type=int, default=None)
    ap.add_argument("--verify-ticks", type=int, default=750)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--mbs", type=int, default=1024)
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    mn, sn, pw = _resolve_hardware_specs(args.robot, bool(args.respect_hardware), args.motor_noise, args.sensor_noise, args.pain_weight)

    if args.task in ("stand", "walk"):
        ep_s = int(args.episode_steps) if args.episode_steps is not None else 500
        task: Any = CleanBipedTask(
            robot=args.robot,
            mode=args.task,
            envs_per_mode=args.envs_per_mode,
            episode_steps=ep_s,
            verify_ticks=args.verify_ticks,
            motor_noise=mn,
            sensor_noise=sn,
            pain_weight=pw,
            device=device,
        )
        tag = f"clean_{args.task}"
    elif args.task == "recovery":
        assert args.init_posture is not None, "--task recovery requires --init-posture <ready_poses.pt>"
        ep_s = int(args.episode_steps) if args.episode_steps is not None else 225
        task = RecoveryTask(
            robot=args.robot,
            init_posture_path=args.init_posture,
            ready_key=args.ready_key,
            hang_bank_path=args.hang_bank,
            envs_per_mode=args.envs_per_mode,
            episode_steps=ep_s,
            motor_noise=mn,
            sensor_noise=sn,
            pain_weight=pw,
            device=device,
        )
        tag = f"recovery_{args.ready_key}"
    elif args.task == "jumps":
        ep_s = int(args.episode_steps) if args.episode_steps is not None else 200
        task = PhysicsJumpsTask(
            robot=args.robot,
            envs_per_mode=args.envs_per_mode,
            episode_steps=ep_s,
            focus_jump=args.focus_jump,
            num_branches=args.num_branches,
            init_posture_path=args.init_posture,
            ready_key=args.ready_key,
            motor_noise=mn,
            sensor_noise=sn,
            pain_weight=pw,
            device=device,
        )
        tag = f"jumps_f{args.focus_jump}" if args.focus_jump is not None else "jumps6"
    else:
        ep_s = int(args.episode_steps) if args.episode_steps is not None else 500
        task = LocomotionTask(
            robot=args.robot,
            unconstrained=bool(args.unconstrained),
            queries_path=args.queries,
            num_branches=args.num_branches,
            envs_per_mode=args.envs_per_mode,
            episode_steps=ep_s,
            verify_ticks=args.verify_ticks,
            cot_weight=args.cot_weight,
            start_from_home=bool(args.start_from_home),
            init_posture_path=args.init_posture,
            ready_key=args.ready_key,
            motor_noise=mn,
            sensor_noise=sn,
            pain_weight=pw,
            device=device,
        )
        tag = f"loco_unconstrained_k{args.num_branches}" if args.unconstrained else f"loco_{Path(args.queries).stem}"

    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{Path(args.robot).stem}/mod_{tag}_{args.explorer}")
    default_max_t = 0.35 if args.task in ("stand", "walk") else 1.65
    max_t = float(args.max_temp) if args.max_temp is not None else default_max_t
    init_t = 0.16 if args.task in ("stand", "walk") else 0.45
    explorer = ExplorationController(
        kind=args.explorer,
        num_modes=task.num_modes,
        envs_per_mode=task.envs_per_mode,
        act_dim=task.act_dim,
        episode_steps=task.episode_steps,
        dt=task.dt,
        tau0=task.tau0,
        device=device,
        gamma=task.gamma,
        task_obs_dim=task.base_task_obs_dim,
        max_temp=max_t,
        init_temp=init_t,
    )

    try:
        run_modular_ppo(
            task=task,
            explorer=explorer,
            save_dir=save_dir,
            updates=args.updates,
            rollout_steps=args.rollout_steps,
            mbs=args.mbs,
            lr=args.lr,
            eval_every=args.eval_every,
            resume=args.resume,
            init_weights=args.init_weights,
            stop_flag_fn=lambda: _STOP,
        )
    finally:
        task.close()


if __name__ == "__main__":
    main()
