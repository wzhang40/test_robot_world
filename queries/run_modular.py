"""Unified Modular Discovery CLI (`queries/run_modular.py`).

Mix and match ANY robot `.xml`, ANY task plug-in (`jumps` or `locomotion`), and ANY exploration / craziness strategy
(`white`, `pink_adaptive`, `levy_quench`, `domino_diverse`, `layer_craziness`) with zero code edits!

Examples:
  # 1. All 6 pure-physics jumps with scale-free 1/f adaptive pink noise + stagnation heat/cool
  .venv/bin/python queries/run_modular.py --robot humanoid_neck --task jumps --explorer pink_adaptive

  # 2. Focused single jump (0 = 01_highest_point tiptoe-trap acid test) with Levy kick + quench or layer craziness
  .venv/bin/python queries/run_modular.py --robot humanoid_neck --task jumps --focus-jump 0 --num-branches 4 --explorer layer_craziness

  # 3. Zero-prior unconstrained fastest locomotion (gate === 1.0, K=6 DOMiNO diverse branches)
  .venv/bin/python queries/run_modular.py --robot humanoid_neck --task locomotion --unconstrained --num-branches 6 --explorer domino_diverse
"""

from __future__ import annotations

import argparse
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
from queries.task_locomotion import LocomotionTask
from queries.task_physics_jumps import PhysicsJumpsTask

_STOP = False


def _on_sig(signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True
    print(f"[SIGNAL {signum}] Graceful stop requested — saving atomic checkpoint.", flush=True)


def main() -> None:
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    ap = argparse.ArgumentParser(description="Modular Robot Capability Solver (Task x Exploration x Body)")
    ap.add_argument("--robot", type=str, default="humanoid_neck", help="Built-in robot name or path to any MuJoCo .xml")
    ap.add_argument("--task", choices=["jumps", "locomotion"], required=True)
    ap.add_argument("--explorer", choices=list(EXPLORER_CHOICES), default="pink_adaptive")
    ap.add_argument("--save-dir", type=str, default=None)

    # Task options
    ap.add_argument("--focus-jump", type=int, default=None, help="Optional single jump index 0..5 for multi-branch study")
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

    if args.task == "jumps":
        ep_s = int(args.episode_steps) if args.episode_steps is not None else 200
        task: Any = PhysicsJumpsTask(
            robot=args.robot,
            envs_per_mode=args.envs_per_mode,
            episode_steps=ep_s,
            focus_jump=args.focus_jump,
            num_branches=args.num_branches,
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
            device=device,
        )
        tag = f"loco_unconstrained_k{args.num_branches}" if args.unconstrained else f"loco_{Path(args.queries).stem}"

    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{Path(args.robot).stem}/mod_{tag}_{args.explorer}")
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
            stop_flag_fn=lambda: _STOP,
        )
    finally:
        task.close()


if __name__ == "__main__":
    main()
