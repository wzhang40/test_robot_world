"""Watch the robot play live, trigger discovered skills, or replay recorded movements."""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import sys
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _REPO_ROOT,
    _REPO_ROOT / "archive" / "legacy_experiments",
    _REPO_ROOT / "core",
    _REPO_ROOT / "configs" / "envs",
):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from core.blind_env import BlindRobotEnv
from dreamer_bald import DiscreteWorldModel, LatentActorCritic, SkillActorCritic
from env import make_playpen_env
from immortal_shout import (
    AdaptiveRecursiveWorldModel,
    ClosedLoopGoalActor,
    InfoValueCritic,
    LifelongFlashbackMemory,
    LiveHierarchyState,
    QuasimetricCritic,
    plan_recursive_hierarchy,
)
from metra import SquashedGaussianActor, make_canonical_skills
from open_ended_mpc import (
    GoalActorCritic,
    RecurrentEnsembleWM,
    SkillLibrary,
    cosine_dist,
    plan_mppi_cem,
    symlog,
)
from train import ActorCritic, RunningMeanStd


def replay_museum(
    museum_dir: Path,
    speed: float = 1.0,
    clip_filter: int | None = None,
) -> None:
    """Replay permanently archived movement clips from `<save_dir>/movements/`."""
    index_path = museum_dir / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Movement Museum index not found: {index_path}")

    catalog = json.loads(index_path.read_text(encoding="utf-8"))
    robot = catalog.get("robot", "humanoid_open")
    entries = catalog.get("entries", [])
    if clip_filter is not None:
        entries = [e for e in entries if e["clip_id"] == clip_filter]
    if not entries:
        raise ValueError(f"No movement clips found in {museum_dir}")

    env = BlindRobotEnv(robot=robot, randomize_reset=False)
    root_name = env._root_name
    dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, speed)

    print(
        f"Loaded Movement Museum from {museum_dir} ({len(entries)} clips, "
        f"records={catalog.get('records', {})})"
    )

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.15]
        viewer.cam.distance = 3.4
        viewer.cam.elevation = -28.0
        viewer.cam.azimuth = 90.0

        idx = 0
        while viewer.is_running():
            e = entries[idx]
            clip_data = np.load(museum_dir / e["file"], allow_pickle=False)
            qpos_seq = clip_data["qpos"]
            m = e.get("metrics", {})
            print(
                f"\n=== Museum Clip #{e['clip_id']} ({idx + 1}/{len(entries)}) | "
                f"{e['reason']} | step {e['step']:,} | mode={e['mode']} ===\n"
                f"    frames={len(qpos_seq)} | metrics={m}"
            )
            for frame_qpos in qpos_seq:
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                env.data.qpos[:] = frame_qpos
                env.data.qvel[:] = 0.0
                mujoco.mj_forward(env.model, env.data)
                viewer.cam.lookat[0] = float(env.data.body(root_name).xpos[0])
                viewer.cam.lookat[1] = float(env.data.body(root_name).xpos[1])
                viewer.sync()
                elapsed = time.perf_counter() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)

            pause_end = time.perf_counter() + 0.6
            while viewer.is_running() and time.perf_counter() < pause_end:
                viewer.sync()
                time.sleep(0.05)

            idx = (idx + 1) % len(entries)


def replay_highlights(
    highlights_path: Path,
    speed: float = 1.0,
    chronological: bool = False,
) -> None:
    """Replay recorded historical training highlight trajectories in the 3D viewer."""
    if not highlights_path.exists():
        raise FileNotFoundError(f"Highlights file not found: {highlights_path}")

    bundle = np.load(highlights_path, allow_pickle=False)
    meta = json.loads(str(bundle["metadata_json"]))
    robot = meta[0].get("robot", "rover") if meta else "humanoid"
    clips = [(m, bundle[f"qpos_{m['index']}"]) for m in meta]
    if chronological:
        clips.sort(key=lambda c: c[0]["step"])

    env = make_playpen_env(robot=robot, randomize_reset=False)
    dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, speed)

    print(
        f"Loaded {len(clips)} training highlights from {highlights_path} "
        f"({'chronological' if chronological else 'best-first'}, {speed:.2f}x speed)"
    )

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.1]
        viewer.cam.distance = 3.8
        viewer.cam.elevation = -32.0
        viewer.cam.azimuth = 90.0

        clip_idx = 0
        while viewer.is_running():
            m, qpos_seq = clips[clip_idx]
            if "max_head_z" in m:
                stats = (
                    f"pain={m.get('ep_pain', 0):.1f} | headZ={m.get('max_head_z', 0):.2f}m | "
                    f"dist={m.get('travel_dist', 0):.2f}m | spd={m.get('max_speed', 0):.2f}m/s | "
                    f"rolled={int(m.get('rolled_over', 0))} | air={int(m.get('air_steps', 0))}"
                )
            else:
                stats = (
                    f"pain={m.get('ep_pain', 0):.2f} | toys={int(m.get('ep_toy_interactions', 0))} | "
                    f"ball={m.get('ball_disp', 0):.2f}m | cube={m.get('cube_disp', 0):.2f}m | "
                    f"tipped={int(m.get('pillar_tipped', 0))} | lever={m.get('lever_max_angle', 0):.2f}r"
                )
            print(
                f"\n=== Highlight #{clip_idx + 1}/{len(clips)} | "
                f"train step {m['step']:,} | score {m['score']:.2f} ===\n"
                f"    {stats}"
            )

            for frame_qpos in qpos_seq:
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                env.data.qpos[:] = frame_qpos
                env.data.qvel[:] = 0.0
                mujoco.mj_forward(env.model, env.data)
                if robot == "humanoid_open":
                    viewer.cam.lookat[0] = float(env.data.body("pelvis").xpos[0])
                    viewer.cam.lookat[1] = float(env.data.body("pelvis").xpos[1])
                viewer.sync()
                elapsed = time.perf_counter() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)

            pause_end = time.perf_counter() + 0.6
            while viewer.is_running() and time.perf_counter() < pause_end:
                viewer.sync()
                time.sleep(0.05)

            clip_idx = (clip_idx + 1) % len(clips)


def run_live_open_ended(args: argparse.Namespace, ckpt: dict) -> None:
    """Interactive live viewer for `open_ended_mpc` (supports poking, skill triggering, & live GPU-MPC)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    robot = args.robot or ckpt.get("robot", "humanoid_open")
    noise = args.sensor_noise if args.sensor_noise is not None else float(ckpt.get("sensor_noise", 0.0))
    pain_limit = ckpt.get("pain_limit", None)

    env = BlindRobotEnv(robot=robot, max_steps=args.max_steps, sensor_noise=noise, randomize_reset=True)
    wm = RecurrentEnsembleWM(
        obs_dim=ckpt["obs_dim"],
        act_dim=ckpt["act_dim"],
        modality_slices=env.modality_slices,
        deter_dim=ckpt["deter_dim"],
        hidden=ckpt["hidden"],
        num_models=ckpt["ensemble_size"],
    ).to(device)
    wm.load_state_dict(ckpt["wm"])
    wm.eval()

    goal_dim = ckpt["obs_dim"] - ckpt["act_dim"]
    goal_ac = GoalActorCritic(ckpt["deter_dim"], goal_dim, ckpt["act_dim"], hidden=ckpt["hidden"]).to(device)
    goal_ac.load_state_dict(ckpt["goal_ac"])
    goal_ac.eval()

    obs_rms = RunningMeanStd(shape=(ckpt["obs_dim"],))
    obs_rms.load_state_dict(ckpt["obs_rms"])

    skill_lib = SkillLibrary(modality_slices=env.modality_slices)
    skill_lib.load_state_dict(ckpt.get("skills", []))
    if len(skill_lib) > 0:
        skill_lib.refresh_goal_embeddings(wm, obs_rms, device)
    n_skills = len(skill_lib)

    print(
        f"Loaded Open-Ended Blind Explorer ({robot}) on {device} | step={ckpt.get('step', '?'):,} | "
        f"discovered_skills={n_skills} (graph_conn={skill_lib.graph_connectivity_pct():.0f}%) | "
        f"noise={noise} | pain_limit={pain_limit}"
    )
    for s in skill_lib.skills:
        bc = s.get("best_cost", 1e6)
        cost_str = f"{bc:.0f}" if bc < 5e5 else "unlinked"
        print(
            f"  Skill #{s['id']:2d} (step {s['discovered_step']:,}): "
            f"att={s['attempts']} succ={s['successes']} comp={s['competence']:.2f} cost={cost_str} | "
            f"obs={s.get('observer', {})}"
        )

    obs, _ = env.reset()
    dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)

    def _pick_skill(ep_num: int) -> int | None:
        if args.explore or n_skills <= 1:
            return None
        if args.skill is not None:
            return max(0, min(args.skill, n_skills - 1))
        # Cycle discovered skills 1..M-1 by default
        return 1 + ((ep_num - 1) % (n_skills - 1))

    ep = 1
    active_sk = _pick_skill(ep)
    h_cur = wm.init_hidden(1, device)
    prev_act = torch.zeros(1, env.action_space.shape[0], device=device)
    prev_knots = None
    queued: list[np.ndarray] = []
    leg_visited: set[int] = {0}
    cur_wp: int | None = None
    hop_steps = 0

    if active_sk is not None:
        print(f"\n>>> Live GPU-MPC targeting Skill #{active_sk}/{n_skills - 1}")
    else:
        print("\n>>> Live GPU-MPC in Pure BALD Scientist Mode (poke/push robot with Ctrl+Right-drag!)")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.15]
        viewer.cam.distance = 3.4
        viewer.cam.elevation = -28.0
        viewer.cam.azimuth = 90.0

        while viewer.is_running():
            t0 = time.perf_counter()
            obs_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None, :]), dtype=torch.float32, device=device))
            with torch.no_grad():
                h_cur = wm.advance_hidden(h_cur, obs_sym, prev_act)
                if active_sk is not None and n_skills > 1:
                    g_cur = wm.belief_descriptor(h_cur)
                    dists = cosine_dist(g_cur, skill_lib.goal_embeddings()).cpu().numpy()
                    newly = {
                        k for k in range(n_skills)
                        if dists[k] <= skill_lib.reach_radius(k) and k not in leg_visited
                    }
                    if newly:
                        leg_visited |= newly
                        queued.clear()
                    hop_steps += 1
                    if hop_steps > 60 and active_sk not in leg_visited:
                        leg_visited = {int(np.argmin(dists))}
                        hop_steps = 0
                        queued.clear()

                if not queued:
                    if active_sk is None:
                        p_mode, t_goal = "bald", None
                    else:
                        p_mode = "skill"
                        g_cur = wm.belief_descriptor(h_cur)
                        wp_sk = skill_lib.current_waypoint(
                            g_cur[0], active_sk, shortcut_probe=False, visited=leg_visited
                        )
                        if wp_sk != cur_wp:
                            cur_wp = wp_sk
                            hop_steps = 0
                            if wp_sk != active_sk:
                                print(f"  [multi-hop] Waypoint Skill #{wp_sk} -> Target Skill #{active_sk}")
                        t_goal = skill_lib.goal_embeddings()[wp_sk : wp_sk + 1]
                    hold_a = torch.as_tensor(obs[-env._n_act :][None, :], dtype=torch.float32, device=device)
                    plan_seq, prev_knots, _, _ = plan_mppi_cem(
                        wm=wm,
                        goal_ac=goal_ac,
                        h_cur=h_cur,
                        obs_cur_symlog=obs_sym,
                        mode=p_mode,
                        target_goal=t_goal,
                        pain_limit=pain_limit,
                        prev_knots=prev_knots,
                        n_plan=512,
                        horizon=20,
                        cem_iters=2,
                        hold_action=hold_a,
                    )
                    queued.extend([plan_seq[0].cpu().numpy(), plan_seq[1].cpu().numpy()])
                action = queued.pop(0)

            obs, _, terminated, truncated, info = env.step(action)
            prev_act = torch.as_tensor(action, dtype=torch.float32, device=device).unsqueeze(0)
            viewer.cam.lookat[0] = float(env.data.body(env._root_name).xpos[0])
            viewer.cam.lookat[1] = float(env.data.body(env._root_name).xpos[1])
            viewer.sync()

            if terminated or truncated:
                m = info.get("episode_metrics", {})
                print(
                    f"Episode {ep} | rot={m.get('max_rot_deg', 0):.0f}d | "
                    f"headZ={m.get('max_head_z', 0):.2f}m | dist={m.get('travel_dist', 0):.2f}m | "
                    f"rolled={int(m.get('rolled_over', 0))} | pkPain={m.get('ep_peak_pain', 0):.2f}"
                )
                ep += 1
                obs, _ = env.reset()
                h_cur = wm.init_hidden(1, device)
                prev_act.zero_()
                prev_knots = None
                queued.clear()
                leg_visited = {0}
                cur_wp = None
                hop_steps = 0
                active_sk = _pick_skill(ep)
                if active_sk is not None:
                    print(f"\n>>> Live GPU-MPC targeting Skill #{active_sk}/{n_skills - 1}")

            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)


def run_live_immortal(args: argparse.Namespace, ckpt: dict) -> None:
    """Interactive zero-reset live viewer for `immortal_shout` (wakes up mid-motion from hibernation!)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    robot = args.robot or ckpt.get("robot", "humanoid_open")
    noise = args.sensor_noise if args.sensor_noise is not None else float(ckpt.get("sensor_noise", 0.0))

    env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=noise, randomize_reset=False)
    wm = AdaptiveRecursiveWorldModel(
        obs_dim=ckpt["obs_dim"],
        act_dim=ckpt["act_dim"],
        modality_slices=env.modality_slices,
        d_model=ckpt["d_model"],
        d_shout=ckpt["d_shout"],
        num_models=ckpt["ensemble_size"],
        max_higher_levels=ckpt.get("max_higher_levels", 6),
    ).to(device)
    wm.ensure_num_higher_levels(int(ckpt.get("num_higher_levels", 1)), device)
    wm.load_state_dict(ckpt["wm"], strict=False)
    wm.eval()

    q_critic = QuasimetricCritic(d_model=ckpt["d_model"]).to(device)
    q_critic.load_state_dict(ckpt["q_critic"], strict=False)
    q_critic.eval()

    info_critic = InfoValueCritic(d_model=ckpt["d_model"]).to(device)
    if "info_critic" in ckpt:
        info_critic.load_state_dict(ckpt["info_critic"], strict=False)
    info_critic.eval()

    actor = ClosedLoopGoalActor(d_model=ckpt["d_model"], act_dim=ckpt["act_dim"], hidden=ckpt["d_model"]).to(device)
    actor.load_state_dict(ckpt["actor"], strict=False)
    actor.eval()

    obs_rms = RunningMeanStd(shape=(ckpt["obs_dim"],))
    obs_rms.load_state_dict(ckpt["obs_rms"])

    memory = LifelongFlashbackMemory(obs_dim=ckpt["obs_dim"], act_dim=ckpt["act_dim"], d_model=ckpt["d_model"])
    memory.load_state_dict(ckpt["memory"])
    live_hier = LiveHierarchyState(wm, device)
    if "live_hier" in ckpt:
        live_hier.load_state_dict(ckpt["live_hier"], wm)

    obs_perm = np.asarray(ckpt.get("obs_perm", np.arange(ckpt["obs_dim"])), dtype=np.int64)
    act_perm = np.asarray(ckpt.get("act_perm", np.arange(ckpt["act_dim"])), dtype=np.int64)
    act_inv_perm = np.argsort(act_perm).astype(np.int64)

    if "physics_snapshot" in ckpt:
        obs = env.set_physics_snapshot(ckpt["physics_snapshot"])[obs_perm]
        h0_cur = ckpt.get("h0_cur", ckpt["z_cur"]).to(device)
        z_cur = ckpt["z_cur"].to(device)
        prev_act = ckpt["prev_act"].to(device)
    else:
        obs_raw, _ = env.reset()
        obs = obs_raw[obs_perm]
        h0_cur = wm.init_level0(1, device)
        z_cur = torch.nn.functional.layer_norm(h0_cur, (ckpt["d_model"],))
        prev_act = torch.zeros(1, ckpt["act_dim"], device=device)

    n_fb = len(memory.flashbacks)
    cov_fb = sum(1 for fb in memory.flashbacks if fb.get("covered", False))
    print(
        f"Woke IMMORTAL Explorer ({robot}) on {device} at step {ckpt.get('step', '?'):,} (0 reset!) | "
        f"recursive_levels={wm.total_levels} | flashbacks={n_fb} (covered={cov_fb}) | "
        f"regimes={len(ckpt.get('discovered_regimes', []))}"
    )
    for i, fb in enumerate(memory.flashbacks[:20]):
        print(
            f"  Flashback #{i:2d} (step {fb['step']:,}): "
            f"cov={fb.get('covered', False)} u={fb.get('unresolved_u', 0):.3f} | obs={fb.get('observer', {})}"
        )

    dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)
    queued: list[np.ndarray] = []
    prev_plan = None
    z_hist: deque[torch.Tensor] = deque(maxlen=64)
    active_idx: int | None = (
        max(0, min(args.skill, n_fb - 1)) if (args.skill is not None and n_fb > 0) else None
    )
    hold_counter = 0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = env.data.body(env._root_name).xpos
        viewer.cam.lookat[2] = 0.20
        viewer.cam.distance = 3.2
        viewer.cam.elevation = -25.0
        viewer.cam.azimuth = 90.0

        while viewer.is_running():
            t0 = time.perf_counter()
            obs_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
            with torch.no_grad():
                h0_cur, z_cur = wm.advance_level0_raw(h0_cur, obs_sym, prev_act)
                z_hist.append(z_cur.squeeze(0))
                hold_counter += 1
                if not queued:
                    _, fb_acts = memory.query_precursor_flashbacks(z_cur, 18, top_k=3)
                    user_goal = (
                        memory.flashbacks[active_idx]["target_z"].to(device).unsqueeze(0)
                        if (args.skill is not None and active_idx is not None and active_idx < n_fb)
                        else None
                    )
                    mem_goal = None
                    mem_pot = 0.0
                    if user_goal is None and not args.explore and n_fb > 0:
                        if hold_counter >= 90 or active_idx is None:
                            hold_counter = 0
                            uncov = [i for i, fb in enumerate(memory.flashbacks) if not fb.get("covered", False)]
                            pool = uncov if uncov else list(range(n_fb))
                            active_idx = int(np.random.choice(pool))
                        fb_t = memory.flashbacks[active_idx]
                        mem_goal = fb_t["target_z"].to(device).unsqueeze(0)
                        d_fb = float(q_critic(z_cur, mem_goal).item())
                        mem_pot = (
                            (fb_t.get("v_info", 0.5) + fb_t.get("unresolved_u", 0.2))
                            * fb_t.get("rarity", 1.0)
                            * float(np.exp(-0.03 * min(d_fb, 65.0)))
                        )
                    cov_ts = [fb["target_z"] for fb in memory.flashbacks if fb.get("covered", False)]
                    cov_bank = torch.stack(cov_ts[:64], dim=0).to(device) if len(cov_ts) >= 4 else None
                    plan_h, _, _ = plan_recursive_hierarchy(
                        wm=wm,
                        live_hier=live_hier,
                        q_critic=q_critic,
                        info_critic=info_critic,
                        actor=actor,
                        z_cur=z_cur,
                        obs_cur_sym=obs_sym,
                        hold_action=prev_act,
                        memory_frontier_goal=mem_goal,
                        memory_frontier_pot=mem_pot,
                        flashback_acts=fb_acts,
                        prev_plan=prev_plan,
                        user_override_goal=user_goal,
                        cov_z_bank=cov_bank,
                        n_plan=384,
                        horizon=18,
                    )
                    prev_plan = plan_h
                    queued.extend([plan_h[0].cpu().numpy(), plan_h[1].cpu().numpy()])
                action = queued.pop(0)
                act_t = torch.as_tensor(action[None], dtype=torch.float32, device=device)
                K = wm.num_models
                _, p_next_k = wm.predict_level0_ensemble(
                    z_cur.unsqueeze(0).expand(K, 1, ckpt["d_model"]),
                    act_t.unsqueeze(0).expand(K, 1, ckpt["act_dim"]),
                    obs_sym.unsqueeze(0).expand(K, 1, ckpt["obs_dim"]),
                )
                p_next_m = (wm.level0_posterior().view(K, 1, 1) * p_next_k.float()).sum(dim=0)

            obs_raw, _, _, _, _ = env.step(action[act_inv_perm])
            obs = obs_raw[obs_perm]
            with torch.no_grad():
                n_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
                s0_v, s0_m = wm.compute_level0_shout(p_next_m, n_sym, update_ema=False)
                live_hier.step_live(wm, z_cur, s0_v, float(s0_m.item()), act_t)
            prev_act = act_t
            viewer.cam.lookat[0] = float(env.data.body(env._root_name).xpos[0])
            viewer.cam.lookat[1] = float(env.data.body(env._root_name).xpos[1])
            viewer.sync()

            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)


def _load_playable_bundle(npz_path: Path) -> tuple[Any, list[dict[str, Any]], str]:
    """Load either `metadata_json`-style or `clips_qpos`-style (`free_floor_showcase.npz`) 3D trajectory bundles."""
    bundle = np.load(npz_path, allow_pickle=False)
    robot = str(bundle["robot"].item() if bundle["robot"].ndim == 0 else bundle["robot"])
    if "metadata_json" in bundle:
        raw_m = bundle["metadata_json"]
        meta_str = str(raw_m.item() if getattr(raw_m, "ndim", 0) == 0 else raw_m)
        meta_all = json.loads(meta_str)
    elif "clips_qpos" in bundle:
        n_clips = int(bundle["clips_qpos"].shape[0])
        T_max = int(bundle["clips_qpos"].shape[1])
        lens = bundle["clip_lengths"] if "clip_lengths" in bundle else np.full(n_clips, T_max, dtype=np.int32)
        cats = bundle["clip_categories"] if "clip_categories" in bundle else np.array([f"mode_{i:02d}" for i in range(n_clips)])
        ttls = bundle["clip_titles"] if "clip_titles" in bundle else cats
        subs = bundle["clip_subtitles"] if "clip_subtitles" in bundle else np.array(["" for _ in range(n_clips)])
        meta_all = [
            {
                "id": i,
                "steps": i,
                "clip_idx": i,
                "clip_len": int(lens[i]),
                "category": str(cats[i]),
                "title": str(ttls[i]),
                "subtitle": str(subs[i]),
            }
            for i in range(n_clips)
        ]
    else:
        raise KeyError(f"Unsupported playable .npz archive (keys={list(bundle.keys())}): {npz_path}")
    return bundle, meta_all, robot


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch the robot live, trigger skills, or replay movements.")
    parser.add_argument("--robot", type=str, default=None, help="Built-in robot name or path to any MuJoCo .xml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints_open_ended_v2/latest.pt")
    parser.add_argument("--museum", type=str, default=None, help="Path to movements/ directory to replay archived discoveries")
    parser.add_argument("--clip", type=int, default=None, help="Replay a single clip_id from Movement Museum")
    parser.add_argument("--highlights", type=str, default=None, help="Path to legacy highlights.npz")
    parser.add_argument("--playable", "--bundle", dest="playable", type=str, default=None, help="Path to playable .npz trajectory bundle")
    parser.add_argument("--concept", type=int, default=None, help="Target Top-Level Concept index C0..C9")
    parser.add_argument("--chronological", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--skill", type=int, default=None, help="Trigger a specific discovered skill ID")
    parser.add_argument("--cycle-skills", action="store_true", help="Cycle through all discovered skills")
    parser.add_argument("--explore", action="store_true", help="Run live BALD Scientist exploration mode")
    parser.add_argument("--sensor-noise", type=float, default=None, help="Override sensor noise during live watch")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument(
        "--goal-seconds",
        type=float,
        default=30.0,
        help="Max seconds allowed to solve each live target before switching (switches early in 1.0s once solved!)",
    )
    args = parser.parse_args()

    # Allow either `--playable <bundle.npz>` or `--highlights <highlights.npz>` for 3D simulator trajectory bundles!
    playable_npz_arg = args.playable
    if playable_npz_arg is None and args.highlights is not None and Path(args.highlights).exists():
        try:
            _probe = np.load(args.highlights, allow_pickle=False)
            if "metadata_json" in _probe or "clips_qpos" in _probe:
                playable_npz_arg = args.highlights
        except Exception:
            pass

    if playable_npz_arg is not None:
        npz_path = Path(playable_npz_arg)
        last_mtime = npz_path.stat().st_mtime if npz_path.exists() else 0.0
        bundle, meta_all, bundle_robot = _load_playable_bundle(npz_path)
        robot = args.robot or bundle_robot
        env = BlindRobotEnv(robot=robot, randomize_reset=False)
        dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)

        robot_bids = [b for b in range(1, env.model.nbody) if b not in getattr(env, "_ext_body_ids", [])]
        b_masses = env.model.body_mass[robot_bids]
        b_mass_norm = b_masses / max(float(np.sum(b_masses)), 1e-6)
        g_rads = [
            float(np.linalg.norm(env.data.geom_xpos[g] - env.data.xpos[robot_bids[0]])) + float(env.model.geom_rbound[g])
            for g in range(env.model.ngeom)
            if int(env.model.geom_bodyid[g]) in robot_bids
        ]
        L_cam = max(0.20, 2.0 * max(g_rads, default=0.6))
        _marker_fn = None

        def _filter_and_sort(m_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = list(m_list)
            if args.clip is not None:
                out = [m for m in out if int(m["id"]) == int(args.clip)]
            else:
                max_st = max((int(m.get("steps", 0)) for m in out), default=0)
                is_indexed_catalog = max_st <= len(out) + 1
                if args.chronological or is_indexed_catalog:
                    out.sort(key=lambda m: (int(m.get("steps", 0)), int(m["id"])))
                else:
                    # Show newest discoveries first during live training replay, then walk through history!
                    out.sort(key=lambda m: (-int(m.get("steps", 0)), -int(m["id"])))
            return out

        meta = _filter_and_sort(meta_all)
        nav = {"step": 0, "jump": None, "restart": False, "paused": False}

        def _on_key(keycode: int) -> None:
            ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
            if ch in ("]", ".", ">") or keycode == 262:      # ']', '.', or Right Arrow -> Next clip
                nav["step"] = 1
            elif ch in ("[", ",", "<") or keycode == 263:    # '[', ',', or Left Arrow  -> Previous clip
                nav["step"] = -1
            elif ch == "R":
                nav["restart"] = True
            elif ch == "P":
                nav["paused"] = not nav["paused"]
            elif ch in "123456789":
                nav["jump"] = int(ch) - 1
            elif ch == "0":
                nav["jump"] = 9

        print(
            f"Loaded {len(meta)} playable 3D simulator clips for {robot} from {npz_path}\n"
            f"  Controls        : '[' or Left-Arrow (prev) | ']' or Right-Arrow (next) | '1..9,0' jump | 'P' pause | 'R' restart\n"
            f"  Live Auto-Reload: ON (automatically picks up newly saved training highlights!)\n"
            f"  Order           : {'Clip #1 -> #' + str(len(meta)) if (args.chronological or len(meta) >= max((int(m.get('steps', 0)) for m in meta), default=0)) else 'Newest Highlights First (pass --chronological for Clip #0 -> Latest)'}"
        )
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=_on_key) as viewer:
            viewer.cam.distance = 2.0 if robot == "snake" else max(0.55, 2.30 * L_cam)
            viewer.cam.elevation = -21.0
            viewer.cam.azimuth = 126.0
            idx = 0
            while viewer.is_running() and meta:
                if npz_path.exists():
                    try:
                        cur_mt = npz_path.stat().st_mtime
                        if cur_mt > last_mtime:
                            bundle, meta_all, _ = _load_playable_bundle(npz_path)
                            meta = _filter_and_sort(meta_all)
                            last_mtime = cur_mt
                            idx = 0
                            print(f"\n  [LIVE HIGHLIGHTS RELOADED] Now {len(meta)} playable 3D clips in {npz_path}!")
                    except Exception:
                        pass

                m = meta[idx % len(meta)]
                if "key" in m and m["key"] in bundle:
                    q_seq = bundle[m["key"]]
                else:
                    ci_k = int(m.get("clip_idx", m["id"]))
                    cl_k = int(m.get("clip_len", bundle["clips_qpos"].shape[1]))
                    q_seq = bundle["clips_qpos"][ci_k][:cl_k]
                t_seq = bundle[m["target_key"]] if m.get("target_key") in bundle else None
                nt_seq = bundle[m["next_target_key"]] if m.get("next_target_key") in bundle else None
                p_seq = bundle[m["pt_key"]] if m.get("pt_key") in bundle else None
                b_seq = bundle[m["temp_key"]] if m.get("temp_key") in bundle else None
                if t_seq is not None and p_seq is not None and _marker_fn is None:
                    from spatial_keypoint_ppo import _add_3d_target_markers as _mfn
                    _marker_fn = _mfn

                print(
                    f"\n=== [Clip #{m['id']:02d} ({(idx % len(meta)) + 1}/{len(meta)}) | {m['category'].upper()}] {m['title']} ===\n"
                    f"    {m['subtitle']} ({len(q_seq)} frames = {len(q_seq)*0.04:.1f}s)"
                )
                interrupted = False
                for fi, fq in enumerate(q_seq):
                    while viewer.is_running() and nav["paused"] and nav["step"] == 0 and nav["jump"] is None and not nav["restart"]:
                        viewer.sync()
                        time.sleep(0.04)
                    if not viewer.is_running() or nav["step"] != 0 or nav["jump"] is not None or nav["restart"]:
                        interrupted = True
                        break
                    t0 = time.perf_counter()
                    env.data.qpos[:] = fq
                    env.data.qvel[:] = 0.0
                    mujoco.mj_forward(env.model, env.data)
                    viewer.user_scn.ngeom = 0
                    if t_seq is not None and p_seq is not None and _marker_fn is not None:
                        tb = float(b_seq[fi]) if b_seq is not None else 0.0
                        nxt_p = nt_seq[fi] if nt_seq is not None else None
                        _marker_fn(viewer.user_scn, p_seq[fi], t_seq[fi], boredom_temp=tb, next_target_pos=nxt_p)
                    com = np.sum(env.data.xipos[robot_bids] * b_mass_norm[:, None], axis=0)
                    viewer.cam.lookat[0] = float(com[0])
                    viewer.cam.lookat[1] = float(com[1])
                    viewer.cam.lookat[2] = max(0.18 * L_cam, float(com[2]))
                    viewer.sync()
                    rem = dt - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
                if not interrupted:
                    pause_end = time.perf_counter() + 0.60
                    while viewer.is_running() and time.perf_counter() < pause_end:
                        if nav["step"] != 0 or nav["jump"] is not None or nav["restart"]:
                            break
                        viewer.sync()
                        time.sleep(0.05)
                if nav["jump"] is not None:
                    idx = nav["jump"] % max(1, len(meta))
                    nav["jump"] = None
                    nav["step"] = 0
                    nav["restart"] = False
                elif nav["restart"]:
                    nav["restart"] = False
                elif nav["step"] != 0:
                    idx = (idx + nav["step"]) % max(1, len(meta))
                    nav["step"] = 0
                else:
                    idx = (idx + 1) % max(1, len(meta))
        return

    if args.museum is not None:
        replay_museum(Path(args.museum), speed=args.speed, clip_filter=args.clip)
        return

    if args.highlights is not None:
        replay_highlights(Path(args.highlights), speed=args.speed, chronological=args.chronological)
        return

    ckpt = None
    if not args.random and Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    if ckpt is not None and ckpt.get("solver") in (
        "minimal_se3_modes_v1", "minimal_physics_jumps_v1", "modular_jumps_v1", "modular_locomotion_v1"
    ):
        sys.argv = ["watch_minimal_modes.py", "--checkpoint", str(args.checkpoint)]
        if args.skill is not None:
            sys.argv += ["--mode", str(int(args.skill))]
        from play.watch_minimal_modes import main as _watch_minimal_main
        _watch_minimal_main()
        return

    if ckpt is not None and ckpt.get("algo") == "fixed_cube_her_ppo_v8":
        from fixed_cube_her_ppo import (
            FixedCubeActorCritic,
            SOLVE_HOLD_TICKS,
            SOLVE_TOL_V8,
            all_geom_centers_world_cpu,
            anchor_rel_to_world_cpu,
            build_v8_input_cpu,
            compute_hybrid_phi_cpu,
        )
        from spatial_keypoint_ppo import (
            Z_TRY_DIM,
            _add_3d_target_markers,
            compute_horizontal_heading_cpu,
            step_basin_hopping_levy_cpu,
            update_muscle_fatigue_cpu,
            update_pid_integral_cpu,
        )
        from universal_gpu_env import _quat_rotate_inv

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = Path(args.checkpoint)
        last_mtime = ckpt_path.stat().st_mtime if ckpt_path.exists() else 0.0
        last_reload_check = time.perf_counter()

        robot = args.robot or ckpt.get("robot", "humanoid_neck")
        noise = args.sensor_noise if args.sensor_noise is not None else 0.01
        env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=noise, randomize_reset=False)
        dt_sim = float(env.model.opt.timestep * env.frame_skip)

        ac = FixedCubeActorCritic(
            in_dim=int(ckpt["in_dim"]),
            intr_dim=int(ckpt["intr_dim"]),
            act_dim=int(ckpt["act_dim"]),
            z_dim=int(ckpt.get("z_dim", Z_TRY_DIM)),
        ).to(device)
        ac.load_state_dict(ckpt["ac_state"])
        ac.eval()

        L = float(ckpt["L_span"])
        K = int(ckpt["K"])
        G = int(ckpt["G"])
        r_bids = list(ckpt["robot_bids_list"])
        gnames = list(ckpt["geom_names"])
        target_grid_np = ckpt["target_grid_np"]
        K_T = len(target_grid_np)

        sb = ckpt.get("scoreboard", {})
        cmd_solves_np = sb.get("task_cmd_solves", torch.zeros((G, K_T), dtype=torch.int32)).numpy()
        any_solves_np = sb.get("task_any_solves", torch.zeros((G, K_T), dtype=torch.int32)).numpy()
        tmap_st = ckpt.get("transition_map", {})

        morph_cpu = {
            "K": K,
            "G": G,
            "L_span": L,
            "robot_bids_list": r_bids,
            "link_names": list(ckpt["link_names"]),
            "geom_names": gnames,
            "geom_link_idx_np": ckpt["geom_link_idx_np"],
            "geom_pos_np": ckpt["geom_pos_np"],
            "z_floor": float(ckpt["z_floor"]),
            "arena_bound": float(ckpt["arena_bound"]),
            "top_geom_idx": int(ckpt["top_geom_idx"]),
            "ext_geom_idx": int(ckpt["ext_geom_idx"]),
        }

        def _unpack_map(tms: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, int], dict[str, Any]], list[int], dict[str, Any]]:
            vn = int(tms.get("num_nodes", 0))
            if vn <= 0 or "node_psi" not in tms:
                return np.zeros((0, 3 * K + 10), dtype=np.float32), np.zeros((0, 0)), np.zeros((0, 0), dtype=np.int32), {}, [], {}
            n_psi = tms["node_psi"].numpy() if hasattr(tms["node_psi"], "numpy") else np.asarray(tms["node_psi"])
            ad = np.asarray(tms.get("apsp_dist", np.full((vn, vn), np.inf)))
            an = np.asarray(tms.get("apsp_next", np.full((vn, vn), -1, dtype=np.int32)))
            eh: dict[tuple[int, int], dict[str, Any]] = {}
            for it in tms.get("edge_handles", []):
                eh[(int(it["u"]), int(it["v"]))] = {
                    "geom_idx": int(it["geom_idx"]),
                    "rel_target": np.asarray(it["rel_target"], dtype=np.float32),
                    "dur_ticks": int(it["dur_ticks"]),
                    "from_solved": bool(it.get("from_solved", False)),
                }
            hs = dict(tms.get("hierarchy_summary", {}))
            tc = [int(x) for x in hs.get("top_concepts", [])]
            return n_psi, ad, an, eh, tc, hs

        node_psi_np, apsp_dist_np, apsp_next_np, edge_handles, top_concepts, map_sum = _unpack_map(tmap_st)

        obs, _ = env.reset()
        act_dim = len(env._act_names)
        root_bid = int(env.model.body(env._root_name).id)
        top_bid = int(env.model.body(env._top_body_name).id)
        cp_cur, lp_cur = env.compute_normal_pain()
        fatigue_np = np.zeros(act_dim, dtype=np.float32)
        cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, morph_cpu["geom_link_idx_np"], morph_cpu["geom_pos_np"])
        prev_gpts = cur_gpts.copy()
        rng = np.random.default_rng(42)
        tour_idx = 0
        concept_ptr = 0
        goal_node = 0
        cloud_sub_idx = np.linspace(0, K_T - 1, min(44, K_T)).astype(int)

        def _live_psi_cpu() -> np.ndarray:
            rp = torch.as_tensor(env.data.xpos[root_bid].copy(), dtype=torch.float32).unsqueeze(0)
            rq = torch.as_tensor(env.data.xquat[root_bid].copy(), dtype=torch.float32).unsqueeze(0)
            bx = torch.as_tensor(env.data.xpos[r_bids].copy(), dtype=torch.float32).unsqueeze(0)
            grav_ego = _quat_rotate_inv(rq, torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32))
            link_z = (bx[:, :, 2] - morph_cpu["z_floor"]) / L
            rel_w = bx - rp.unsqueeze(1)
            rel_ego = _quat_rotate_inv(rq.expand(K, 4), rel_w.squeeze(0)).unsqueeze(0)
            link_xy = torch.clamp(rel_ego[:, :, :2].reshape(1, 2 * K) / L, -1.5, 1.5)
            if env._root_freejoint_name is not None:
                fa = int(env.model.joint(env._root_freejoint_name).dofadr[0])
                vw = torch.as_tensor(env.data.qvel[fa : fa + 3].copy(), dtype=torch.float32).unsqueeze(0)
                we = torch.as_tensor(env.data.qvel[fa + 3 : fa + 6].copy(), dtype=torch.float32).unsqueeze(0)
                v_ego = torch.clamp(_quat_rotate_inv(rq, vw) / (1.5 * L), -2.0, 2.0)
                w_ego = torch.clamp(we / 6.0, -2.0, 2.0)
            else:
                v_ego = torch.zeros((1, 3), dtype=torch.float32)
                w_ego = torch.zeros((1, 3), dtype=torch.float32)
            touch_sum = sum(max(0.0, float(env.data.sensor(s).data[0])) for s in env._sensor_groups["touch"])
            air = torch.tensor([[0.40 if touch_sum <= 1e-3 else 0.0]], dtype=torch.float32)
            return torch.cat([1.35 * grav_ego, 1.60 * link_z, 0.75 * link_xy, 0.45 * v_ego, 0.30 * w_ego, air], dim=-1).squeeze(0).numpy()

        def _next_v8_command() -> tuple[int, np.ndarray, np.ndarray, float, float, int, str]:
            nonlocal tour_idx, concept_ptr, goal_node
            anch_xy = env.data.xpos[root_bid, :2].copy()
            c0, s0 = compute_horizontal_heading_cpu(env.data.xquat[root_bid])

            # Route on the learned State Transition Map via closed-loop Dijkstra when available!
            use_map = (len(node_psi_np) >= 3 and len(edge_handles) >= 2) and (
                args.concept is not None or (args.explore and (tour_idx % 3 != 2))
            )
            tour_idx += 1
            if use_map:
                psi_c = _live_psi_cpu()
                u_cur = int(np.argmin(np.linalg.norm(node_psi_np - psi_c[None, :], axis=-1)))
                if args.concept is not None and top_concepts:
                    goal_node = int(top_concepts[int(args.concept) % len(top_concepts)])
                elif u_cur == goal_node or goal_node >= len(node_psi_np) or not np.isfinite(apsp_dist_np[u_cur, goal_node]):
                    if top_concepts:
                        goal_node = int(top_concepts[concept_ptr % len(top_concepts)])
                        concept_ptr += 1
                    else:
                        goal_node = int(rng.integers(0, len(node_psi_np)))
                v_hop = int(apsp_next_np[u_cur, goal_node]) if u_cur != goal_node else -1
                if (u_cur, v_hop) in edge_handles:
                    h = edge_handles[(u_cur, v_hop)]
                    gi = int(h["geom_idx"])
                    pw = anchor_rel_to_world_cpu(anch_xy, c0, s0, h["rel_target"], morph_cpu["arena_bound"])
                    kind = "SOLVED-HANDLE" if h["from_solved"] else "EXTERIOR-PUPPET"
                    lbl = f"MAP u={u_cur}->v={v_hop} (Goal={goal_node}, {kind})"
                    return gi, pw, anch_xy, c0, s0, max(32, int(h["dur_ticks"]) * 2), lbl

            if args.explore:
                gi = int(rng.integers(0, G))
                ki = int(rng.integers(0, K_T))
                lbl = f"HALF-CUBE #{ki:04d}"
            else:
                gi = int((morph_cpu["top_geom_idx"] + tour_idx) % G)
                row_c, row_a = cmd_solves_np[gi], any_solves_np[gi]
                if np.any(row_c > 0):
                    cands = np.where(row_c > 0)[0]
                    ki = int(cands[int(np.argmax(target_grid_np[cands, 2]))])
                elif np.any(row_a > 0):
                    cands = np.where(row_a > 0)[0]
                    ki = int(cands[int(np.argmax(target_grid_np[cands, 2]))])
                else:
                    ki = int(rng.integers(0, K_T))
                lbl = f"BEST-SOLVED #{ki:04d}"
            pw = anchor_rel_to_world_cpu(anch_xy, c0, s0, target_grid_np[ki], morph_cpu["arena_bound"])
            return gi, pw, anch_xy, c0, s0, 180, lbl

        g_cur, p_cur, anch_xy, anch_c, anch_s, hop_dur, mode_lbl = _next_v8_command()
        d0 = float(np.linalg.norm(p_cur - cur_gpts[g_cur]))
        max_phi = compute_hybrid_phi_cpu(d0, L)
        pid_int = np.zeros(3, dtype=np.float32)
        stall, z_try, z_rem, quench_rem, T_cur = 0, np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
        g_t, fine_dwell = 0, 0
        dt = dt_sim / max(0.1, args.speed)

        cmd_n = int((cmd_solves_np > 0).sum())
        any_n = int((any_solves_np > 0).sum())
        tot_t = G * K_T
        print(
            f"\nLoaded v8 Zero-Timeout Persistent Bank ({G}x{K_T:,} = {tot_t:,} Worlds) + Transition Map ({robot}) | steps={ckpt.get('steps', 0):,}\n"
            f"  Bank Scoreboard : Commanded={cmd_n:,}/{tot_t:,} ({100*cmd_n/tot_t:.1f}%) | Discovered (Cmd+HER)={any_n:,}/{tot_t:,} ({100*any_n/tot_t:.1f}%)\n"
            f"  Transition Map  : |V|={map_sum.get('num_nodes', len(node_psi_np))} nodes | |E|={map_sum.get('num_edges', len(edge_handles))} edges "
            f"(unsolvable-driven={map_sum.get('unsolvable_assisted_edges', 0)}) | SCC={map_sum.get('scc_pct', 100):.0f}%\n"
            f"  Live Auto-Reload: ON (hot-reloads Policy, {tot_t:,}-World Scoreboard, & State Transition Map live!)\n"
            f"  Interactive     : Push/flip the robot anytime with Ctrl+Right-drag; Dijkstra re-localizes & re-routes!"
        )
        print(f"  [{mode_lbl}] body={gnames[g_cur]:10s} -> ({p_cur[0]:+.2f}, {p_cur[1]:+.2f}, z*={p_cur[2]:.2f}m)")

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = 1.95 if robot == "snake" else 2.75
            viewer.cam.elevation = -21.0
            viewer.cam.azimuth = 126.0
            while viewer.is_running():
                t0 = time.perf_counter()
                if (t0 - last_reload_check) >= 1.0 and ckpt_path.exists():
                    last_reload_check = t0
                    try:
                        cur_mtime = ckpt_path.stat().st_mtime
                        if cur_mtime > last_mtime:
                            new_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                            ac.load_state_dict(new_ckpt["ac_state"])
                            ac.eval()
                            nsb = new_ckpt.get("scoreboard", {})
                            if "task_cmd_solves" in nsb:
                                cmd_solves_np = nsb["task_cmd_solves"].numpy()
                                any_solves_np = nsb["task_any_solves"].numpy()
                            if "transition_map" in new_ckpt:
                                node_psi_np, apsp_dist_np, apsp_next_np, edge_handles, top_concepts, map_sum = _unpack_map(
                                    new_ckpt["transition_map"]
                                )
                            last_mtime = cur_mtime
                            cn = int((cmd_solves_np > 0).sum())
                            an = int((any_solves_np > 0).sum())
                            print(
                                f"  [LIVE HOT-RELOAD] steps={new_ckpt.get('steps', 0):,} | "
                                f"Cmd={cn:,}/{tot_t:,} ({100*cn/tot_t:.1f}%) +HER={an:,} ({100*an/tot_t:.1f}%) | "
                                f"Map={map_sum.get('num_nodes', len(node_psi_np))}V/{map_sum.get('num_edges', len(edge_handles))}E "
                                f"(SCC={map_sum.get('scc_pct', 100):.0f}%) | cmdZ*={nsb.get('max_cmd_z', 0.0):.2f}m"
                            )
                    except Exception:
                        pass

                feat, d_pos, d_phase, dp_ego_np, _ = build_v8_input_cpu(
                    env, morph_cpu, obs, fatigue_np, cp_cur, lp_cur, prev_gpts, cur_gpts,
                    g_cur, p_cur, pid_int, max_phi, T_cur, z_try, device,
                )
                prev_gpts = cur_gpts.copy()
                act = ac.act_deterministic(feat).squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act)
                cur_gpts = all_geom_centers_world_cpu(env.data, r_bids, morph_cpu["geom_link_idx_np"], morph_cpu["geom_pos_np"])
                cp_cur, lp_cur = env.compute_normal_pain()
                fatigue_np = update_muscle_fatigue_cpu(fatigue_np, obs, act_dim)
                pid_int = update_pid_integral_cpu(pid_int, dp_ego_np)

                phi_now = compute_hybrid_phi_cpu(d_phase, L)
                if phi_now > max_phi + 0.015 or d_phase <= 0.045 * L:
                    stall, quench_rem = 0, 0
                else:
                    stall += 1
                max_phi = max(max_phi, phi_now)
                z_try, z_rem, quench_rem, T_cur = step_basin_hopping_levy_cpu(stall, d_phase, L, z_try, z_rem, quench_rem, rng)

                g_t += 1
                comf_ok = (cp_cur + lp_cur) <= 0.68
                fine_dwell = (fine_dwell + 1) if (d_phase <= SOLVE_TOL_V8 * L and comf_ok) else 0
                solved_now = fine_dwell >= SOLVE_HOLD_TICKS

                if solved_now or g_t >= hop_dur:
                    tag = "SOLVED!" if solved_now else "HOP-DONE"
                    g_cur, p_cur, anch_xy, anch_c, anch_s, hop_dur, mode_lbl = _next_v8_command()
                    d0 = float(np.linalg.norm(p_cur - cur_gpts[g_cur]))
                    max_phi = compute_hybrid_phi_cpu(d0, L)
                    pid_int[:] = 0.0
                    stall, z_try[:], z_rem, quench_rem, T_cur, g_t, fine_dwell = 0, 0.0, 0, 0, 0.0, 0, 0
                    print(
                        f"  [{tag:8s} -> {mode_lbl}] body={gnames[g_cur]:10s} -> "
                        f"({p_cur[0]:+.2f}, {p_cur[1]:+.2f}, z*={p_cur[2]:.2f}m) | pain=({cp_cur:.2f},{lp_cur:.2f})"
                    )

                viewer.user_scn.ngeom = 0
                _add_3d_target_markers(viewer.user_scn, cur_gpts[g_cur], p_cur, boredom_temp=T_cur)
                for ci in cloud_sub_idx:
                    if viewer.user_scn.ngeom + 1 >= viewer.user_scn.maxgeom:
                        break
                    cw = anchor_rel_to_world_cpu(anch_xy, anch_c, anch_s, target_grid_np[ci], morph_cpu["arena_bound"])
                    is_cmd = cmd_solves_np[g_cur, ci] > 0
                    is_any = any_solves_np[g_cur, ci] > 0
                    rgba_c = np.array(
                        [0.15, 0.95, 0.50, 0.42] if is_cmd else ([0.25, 0.78, 0.98, 0.30] if is_any else [0.55, 0.65, 0.80, 0.13]),
                        dtype=np.float32,
                    )
                    rad_c = 0.023 if (is_cmd or is_any) else 0.013
                    g_dot = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(
                        g_dot, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad_c, 0.0, 0.0], dtype=np.float64),
                        cw, np.eye(3, dtype=np.float64).ravel(), rgba_c,
                    )
                    viewer.user_scn.ngeom += 1

                viewer.cam.lookat[0] = float(env.data.xpos[root_bid, 0])
                viewer.cam.lookat[1] = float(env.data.xpos[root_bid, 1])
                viewer.cam.lookat[2] = max(0.20, float(env.data.xpos[top_bid, 2]) * 0.48)
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return

    if ckpt is not None and ckpt.get("algo") in ("spatial_keypoint_ppo_v4", "spatial_keypoint_ppo_v5", "spatial_keypoint_ppo_v6"):
        algo_ver = ckpt.get("algo")
        is_v6 = algo_ver == "spatial_keypoint_ppo_v6"
        is_v5 = algo_ver in ("spatial_keypoint_ppo_v5", "spatial_keypoint_ppo_v6")
        from spatial_keypoint_ppo import (
            AdaptiveTutorAI,
            BoredomReheatingActorCritic,
            FLASH_PASS_FRAC,
            LOG_EPS,
            MAX_OVERTIMES,
            OVERTIME_MIN_GAIN,
            OVERTIME_TICKS,
            SOLVE_DWELL_TICKS,
            SOLVE_TOL_FRAC,
            TUTOR_TARGET_SUCC,
            TUTOR_V5_BASE_C,
            Z_TRY_DIM,
            _add_3d_target_markers,
            active_point_world_cpu,
            build_v4_input_cpu,
            build_v5_input_cpu,
            build_v6_input_cpu,
            evaluate_bezier_dragonfly_cpu,
            step_basin_hopping_levy_cpu,
            update_muscle_fatigue_cpu,
            update_pid_integral_cpu,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = Path(args.checkpoint)
        last_mtime = ckpt_path.stat().st_mtime if ckpt_path.exists() else 0.0
        last_reload_check = time.perf_counter()

        robot = args.robot or ckpt.get("robot", "humanoid_open")
        noise = args.sensor_noise if args.sensor_noise is not None else 0.01
        env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=noise, randomize_reset=False)
        dt_sim = float(env.model.opt.timestep * env.frame_skip)
        ac = BoredomReheatingActorCritic(
            int(ckpt["in_dim"]), int(ckpt["act_dim"]), z_dim=int(ckpt.get("z_dim", Z_TRY_DIM))
        ).to(device)
        ac.load_state_dict(ckpt["ac_state"])
        ac.eval()

        morph_cpu = {
            "K": int(ckpt["K"]),
            "G": int(ckpt["G"]),
            "L_span": float(ckpt["L_span"]),
            "robot_bids_list": list(ckpt["robot_bids_list"]),
            "link_names": list(ckpt["link_names"]),
            "geom_names": list(ckpt["geom_names"]),
            "geom_link_idx": torch.as_tensor(ckpt["geom_link_idx_np"], dtype=torch.long, device=device),
            "geom_link_idx_np": ckpt["geom_link_idx_np"],
            "geom_types_np": ckpt["geom_types_np"],
            "geom_sizes_np": ckpt["geom_sizes_np"],
            "geom_rbounds_np": ckpt["geom_rbounds_np"],
            "geom_pos_np": ckpt["geom_pos_np"],
            "geom_quat_np": ckpt["geom_quat_np"],
            "geom_base_prior": torch.as_tensor(ckpt["geom_base_prior_np"], dtype=torch.float32, device=device),
            "geom_base_prior_np": ckpt["geom_base_prior_np"],
            "z_floor": float(ckpt["z_floor"]),
            "arena_bound": float(ckpt["arena_bound"]),
            "max_pair_dist": ckpt["max_pair_dist"],
            "extremity_idx": int(ckpt["extremity_idx"]),
            "top_link_idx": int(ckpt["top_link_idx"]),
            "top_geom_idx": int(ckpt["top_geom_idx"]),
            "ext_geom_idx": int(ckpt["ext_geom_idx"]),
        }
        tutor = AdaptiveTutorAI(morph_cpu, device=device, use_vel=is_v6)
        tutor.load_state(ckpt["tutor"])
        tutor.eval()
        graph_info = ckpt.get("graph", {}).get("hierarchy_summary", {}) if is_v6 else {}

        L = morph_cpu["L_span"]
        G = morph_cpu["G"]
        r_bids = morph_cpu["robot_bids_list"]
        act_dim = int(ckpt["act_dim"])
        root_bid = int(env.model.body(env._root_name).id)
        top_bid = int(env.model.body(env._top_body_name).id)

        obs, _ = env.reset()
        cp_cur, lp_cur = env.compute_normal_pain()
        fatigue_np = np.zeros(act_dim, dtype=np.float32)
        prev_bx = env.data.xpos[r_bids].copy()
        prev_bq = env.data.xquat[r_bids].copy()
        rng = np.random.default_rng(42)
        tour_cycle = 0
        chain_streak = 0

        def _next_tutor_goal(keep_current: dict[str, Any] | None = None) -> dict[str, Any]:
            nonlocal tour_cycle
            forced_g = None
            tsucc: float | None = TUTOR_V5_BASE_C if is_v6 else (None if is_v5 else TUTOR_TARGET_SUCC)
            if not args.explore and keep_current is None:
                if tour_cycle % 2 == 0:
                    forced_g = morph_cpu["top_geom_idx"]
                    tsucc = 0.55 if is_v6 else (min(0.55, float(tutor.cur_target_c)) if is_v5 else 0.60)
                tour_cycle += 1
            prop = tutor.propose_goal_cpu(
                env, morph_cpu, fatigue_np, rng, device,
                forced_geom_idx=forced_g, target_succ=tsucc, allow_moving=is_v6, keep_current=keep_current,
            )
            # Keep short reactive clocks (`1.6-2.9s`) for Dragonfly flight darts so missed darts blink back promptly!
            if not prop.get("is_dart", False) and not is_v6:
                min_user_ticks = int(round(args.goal_seconds / dt_sim))
                prop["dur_ticks"] = max(prop["dur_ticks"], min_user_ticks)
            return prop

        cur_g = _next_tutor_goal()
        link_idx, r_loc, is_surf, g_dur = (
            cur_g["link_idx"], cur_g["r_local"], cur_g["is_surface"], int(cur_g["dur_ticks"])
        )
        p0_w = cur_g.get("p0_world", cur_g["p_world"]).copy()
        p1_w = cur_g.get("p1_world", cur_g["p_world"]).copy()
        p2_w = cur_g.get("p2_world", cur_g["p_world"]).copy()
        is_dart_cur = bool(cur_g.get("is_dart", False))
        min_z_cur = float(cur_g.get("min_z", morph_cpu["z_floor"] + 0.02))
        p1, v1, p_preview = evaluate_bezier_dragonfly_cpu(p0_w, p1_w, p2_w, 0, g_dur, is_dart_cur, dt_sim)

        x0 = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
        d0_init = float(np.linalg.norm(p1 - x0))
        max_phi = -math.log(d0_init / L + LOG_EPS)
        dart_err_ema = d0_init
        last_ot_phi, ot_used = max_phi, 0
        pid_int = np.zeros(3, dtype=np.float32)
        stall, z_try, z_rem, quench_rem, T_cur = 0, np.zeros(Z_TRY_DIM, dtype=np.float32), 0, 0, 0.0
        g_t, fine_dwell = 0, 0
        dt = dt_sim / max(0.1, args.speed)

        ver_tag = (
            "v6 Closed-Loop Reactive 'Dragonfly Judge' + Affordance Graph"
            if is_v6
            else ("v5 Weak-Neck + Normal-Pain + Excitement Tutor" if is_v5 else "v4 Immortal Continuous-Point Tutor")
        )
        g_str = (
            f" | z68*={tutor.z68_star:.2f}m v68*={tutor.v68_star:.2f}m/s | Graph={graph_info.get('num_nodes', 1)}n/{graph_info.get('num_edges', 0)}e (SCC={graph_info.get('scc_pct', 100):.0f}%)"
            if is_v6 else ""
        )
        print(
            f"\nLoaded {ver_tag} ({robot}) | steps={ckpt.get('steps', 0):,} | "
            f"G={G} geoms | solZ*={tutor.max_solved_z:.2f}m | c_target={tutor.cur_target_c*100:.0f}%{g_str}\n"
            f"  Live Auto-Reload: ON (hot-reloads Robot, Dragonfly Judge, & Affordance State Graph whenever `latest.pt` updates!)\n"
            f"  3D Visual Cues  : Green Sphere (+ curve tangent arrow) = Live Dragonfly | Gold Sphere = Curved Dart Landing Preview!\n"
            f"  Interactive     : Push/flip the robot face-down or sideways anytime with Ctrl+Right-drag!"
        )
        arc_len = float(np.linalg.norm(p1_w - p0_w) + np.linalg.norm(p2_w - p1_w))
        m_tag = f"CURVED DART {arc_len / max(0.2, g_dur * dt_sim):.2f}m/s" if is_dart_cur else "PERCH HOLD"
        print(
            f"  [DRAGONFLY | {m_tag}] pt={cur_g['label']:16s} -> ({p2_w[0]:+.2f}, {p2_w[1]:+.2f}, z*={p2_w[2]:.2f}m) | "
            f"pred_comp={cur_g['pred_succ']*100:4.0f}% | bout={g_dur*dt_sim:.1f}s"
        )

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = 1.95 if robot == "snake" else 2.65
            viewer.cam.elevation = -21.0
            viewer.cam.azimuth = 126.0
            while viewer.is_running():
                t0 = time.perf_counter()
                if (t0 - last_reload_check) >= 1.0 and ckpt_path.exists():
                    last_reload_check = t0
                    try:
                        cur_mtime = ckpt_path.stat().st_mtime
                        if cur_mtime > last_mtime:
                            new_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                            ac.load_state_dict(new_ckpt["ac_state"])
                            ac.eval()
                            tutor.load_state(new_ckpt["tutor"])
                            tutor.eval()
                            graph_info = new_ckpt.get("graph", {}).get("hierarchy_summary", {}) if is_v6 else {}
                            last_mtime = cur_mtime
                            weak_i = int(torch.argmin(tutor.geom_competence).item())
                            gs = (
                                f" | z68*={tutor.z68_star:.2f}m v68*={tutor.v68_star:.2f}m/s | G={graph_info.get('num_nodes',1)}n/{graph_info.get('num_edges',0)}e SCC={graph_info.get('scc_pct',100):.0f}%"
                                if is_v6 else ""
                            )
                            print(
                                f"  [LIVE HOT-RELOAD] steps={new_ckpt.get('steps', 0):,} | "
                                f"solZ*={tutor.max_solved_z:.2f}m | c*={tutor.cur_target_c*100:.0f}%{gs} | "
                                f"weakest={morph_cpu['geom_names'][weak_i]}({float(tutor.geom_competence[weak_i].item())*100:.0f}%)"
                            )
                    except Exception:
                        pass

                if is_v6:
                    p1, v1, p_preview = evaluate_bezier_dragonfly_cpu(p0_w, p1_w, p2_w, g_t, g_dur, is_dart_cur, dt_sim)
                    p1[2] = float(np.clip(p1[2], min_z_cur, 1.85 * L))
                    if morph_cpu["arena_bound"] < 1e5:
                        p1[:2] = np.clip(p1[:2], -morph_cpu["arena_bound"], morph_cpu["arena_bound"])
                else:
                    p1 = p0_w
                    v1 = np.zeros(3, dtype=np.float64)
                    p_preview = p0_w

                rem_f = max(0.0, 1.0 - g_t / max(1.0, float(g_dur)))
                if is_v6:
                    feat, d_pos, d_phase, dp_ego_np, _ = build_v6_input_cpu(
                        env, morph_cpu, obs, fatigue_np, cp_cur, lp_cur, prev_bx, prev_bq,
                        link_idx, r_loc, is_surf, p1, v1, p_preview, False,
                        pid_int, max_phi, T_cur, z_try, rem_f, device, is_dart=is_dart_cur,
                    )
                elif is_v5:
                    feat, d_pos, d_phase, dp_ego_np, _ = build_v5_input_cpu(
                        env, morph_cpu, obs, fatigue_np, cp_cur, lp_cur, prev_bx, prev_bq,
                        link_idx, r_loc, is_surf, p1, pid_int, max_phi, T_cur, z_try, rem_f, device,
                    )
                else:
                    feat, d_pos, d_phase, dp_ego_np, _ = build_v4_input_cpu(
                        env, morph_cpu, obs, fatigue_np, prev_bx, prev_bq, link_idx, r_loc, is_surf,
                        p1, pid_int, max_phi, T_cur, z_try, rem_f, device,
                    )
                prev_bx = env.data.xpos[r_bids].copy()
                prev_bq = env.data.xquat[r_bids].copy()

                act = ac.act_deterministic(feat).squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act)
                cp_cur, lp_cur = env.compute_normal_pain()
                fatigue_np = update_muscle_fatigue_cpu(fatigue_np, obs, act_dim)
                pid_int = update_pid_integral_cpu(pid_int, dp_ego_np)
                dart_err_ema = 0.85 * dart_err_ema + 0.15 * d_pos

                phi_now = -math.log(d_phase / L + LOG_EPS)
                if phi_now > max_phi + 0.015 or d_phase <= (0.09 * L if (is_v6 and is_dart_cur) else 0.042 * L):
                    stall = 0
                    quench_rem = 0
                else:
                    stall += 1
                max_phi = max(max_phi, phi_now)

                if (not is_dart_cur) and ot_used < MAX_OVERTIMES and (max_phi - last_ot_phi) >= OVERTIME_MIN_GAIN and (g_dur - g_t) < 100:
                    g_dur += OVERTIME_TICKS
                    ot_used += 1
                    last_ot_phi = max_phi
                    print(f"    [+4.0s OVERTIME] Breakthrough to err={d_pos*100:.1f}cm! Extended perch clock -> {g_dur*dt_sim:.1f}s")

                z_try, z_rem, quench_rem, T_cur = step_basin_hopping_levy_cpu(
                    stall, d_phase, L, z_try, z_rem, quench_rem, rng
                )

                g_t += 1
                comf_ok = (not is_v5) or ((cp_cur + lp_cur) <= 0.68)
                if is_v6 and is_dart_cur:
                    caught_now = (g_t >= int(0.65 * g_dur)) and (d_pos <= 0.062 * L) and (dart_err_ema <= 0.072 * L) and comf_ok
                else:
                    fine_dwell = (fine_dwell + 1) if (d_phase <= SOLVE_TOL_FRAC * L and comf_ok) else 0
                    caught_now = fine_dwell >= SOLVE_DWELL_TICKS

                if caught_now or g_t >= g_dur:
                    keep_c = None
                    if is_v6 and caught_now and chain_streak < 4 and rng.random() < 0.55:
                        keep_c = cur_g
                        chain_streak += 1
                        tag = "CAUGHT! -> DART ONWARD"
                    else:
                        chain_streak = 0
                        tag = ("CAUGHT! -> BLINK" if is_v6 else "SOLVED!") if caught_now else ("MISSED -> BLINK BACK" if is_v6 else "EXPIRED")

                    cur_g = _next_tutor_goal(keep_current=keep_c)
                    link_idx, r_loc, is_surf, g_dur = (
                        cur_g["link_idx"], cur_g["r_local"], cur_g["is_surface"], int(cur_g["dur_ticks"])
                    )
                    p0_w = cur_g.get("p0_world", cur_g["p_world"]).copy()
                    p1_w = cur_g.get("p1_world", cur_g["p_world"]).copy()
                    p2_w = cur_g.get("p2_world", cur_g["p_world"]).copy()
                    is_dart_cur = bool(cur_g.get("is_dart", False))
                    min_z_cur = float(cur_g.get("min_z", morph_cpu["z_floor"] + 0.02))
                    x0 = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
                    d0_init = float(np.linalg.norm(p0_w - x0))
                    max_phi = -math.log(d0_init / L + LOG_EPS)
                    dart_err_ema = d0_init
                    last_ot_phi, ot_used = max_phi, 0
                    pid_int[:] = 0.0
                    stall, z_try[:], z_rem, quench_rem, T_cur, g_t, fine_dwell = 0, 0.0, 0, 0, 0.0, 0, 0
                    arc_l = float(np.linalg.norm(p1_w - p0_w) + np.linalg.norm(p2_w - p1_w))
                    mt = f"DART {arc_l / max(0.2, g_dur * dt_sim):.2f}m/s" if is_dart_cur else "PERCH"
                    print(
                        f"  [{tag:22s} ({mt})] pt={cur_g['label']:16s} -> ({p2_w[0]:+.2f}, {p2_w[1]:+.2f}, z*={p2_w[2]:.2f}m) | "
                        f"pred={cur_g['pred_succ']*100:3.0f}% | bout={g_dur*dt_sim:.1f}s | pain=({cp_cur:.2f},{lp_cur:.2f})"
                    )

                viewer.user_scn.ngeom = 0
                pt_draw = active_point_world_cpu(env.data, r_bids, link_idx, r_loc)
                _add_3d_target_markers(
                    viewer.user_scn, pt_draw, p1,
                    boredom_temp=T_cur,
                    next_target_pos=(p2_w if (is_v6 and is_dart_cur) else None),
                    target_vel=(v1 if is_v6 else None),
                )
                viewer.cam.lookat[0] = float(env.data.xpos[root_bid, 0])
                viewer.cam.lookat[1] = float(env.data.xpos[root_bid, 1])
                viewer.cam.lookat[2] = max(0.20, float(env.data.xpos[top_bid, 2]) * 0.48)
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return

    if ckpt is not None and ckpt.get("algo") == "spatial_keypoint_ppo_v3":
        from spatial_keypoint_ppo import (
            BoredomReheatingActorCritic,
             LOG_EPS,
            Z_TRY_DIM,
            _add_3d_target_markers,
            build_v3_input_cpu,
            compute_all_body_points_cpu,
            compute_boredom_temp_cpu,
            rel_goal_to_world_cpu,
            select_frontier_showcase_goals,
            step_levy_boredom_macro_cpu,
            update_muscle_fatigue_cpu,
            update_pid_integral_cpu,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = Path(args.checkpoint)
        last_mtime = ckpt_path.stat().st_mtime if ckpt_path.exists() else 0.0
        last_reload_check = time.perf_counter()

        robot = args.robot or ckpt.get("robot", "humanoid_open")
        noise = args.sensor_noise if args.sensor_noise is not None else 0.01
        env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=noise, randomize_reset=False)
        ac = BoredomReheatingActorCritic(
            int(ckpt["in_dim"]), int(ckpt["act_dim"]), z_dim=int(ckpt.get("z_dim", Z_TRY_DIM))
        ).to(device)
        ac.load_state_dict(ckpt["ac_state"])
        ac.eval()

        morph_cpu = {
            "K": int(ckpt["K"]),
            "P": int(ckpt["P"]),
            "L_span": float(ckpt["L_span"]),
            "robot_bids_list": list(ckpt["robot_bids_list"]),
            "link_names": list(ckpt["link_names"]),
            "pt_link_np": ckpt["pt_link_np"],
            "pt_local_np": ckpt["pt_local_np"],
            "pt_is_surface_np": ckpt["pt_is_surface_np"],
            "pt_labels": list(ckpt["pt_labels"]),
            "arena_bound": float(ckpt["arena_bound"]),
            "max_pair_dist": ckpt["max_pair_dist"],
            "extremity_idx": int(ckpt["extremity_idx"]),
            "top_link_idx": int(ckpt.get("top_link_idx", 0)),
        }
        L = morph_cpu["L_span"]
        P = morph_cpu["P"]
        pt_labels = morph_cpu["pt_labels"]
        act_dim = int(ckpt["act_dim"])
        root_bid = int(env.model.body(env._root_name).id)
        top_bid = int(env.model.body(env._top_body_name).id)

        tree_state = ckpt["goal_tree"]
        m_pts_np = tree_state["mastered_pts"].numpy()
        m_rel_np = tree_state["mastered_rel_targets"].numpy()
        picks = select_frontier_showcase_goals(tree_state, morph_cpu)
        tour_seq = [picks["stand"], picks["walk"], picks["walk"], picks["apex"], picks["extremity"]]

        obs, _ = env.reset()
        fatigue_np = np.zeros(act_dim, dtype=np.float32)
        prev_pts_np = compute_all_body_points_cpu(env.data, morph_cpu)
        rng = np.random.default_rng(42)

        def _spawn_v3_goal(pt_i: int, rel_i: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, float, int, np.ndarray, int]:
            pw = rel_goal_to_world_cpu(
                env.data.xpos[root_bid], env.data.xquat[root_bid], rel_i, morph_cpu["arena_bound"]
            )
            cur_p = compute_all_body_points_cpu(env.data, morph_cpu)[pt_i]
            d0 = float(np.linalg.norm(pw - cur_p))
            phi0 = -math.log(d0 / L + LOG_EPS)
            return (
                pt_i,
                pw,
                np.zeros(3, dtype=np.float32),
                phi0,
                0,
                np.zeros(Z_TRY_DIM, dtype=np.float32),
                0,
            )

        def _sample_balanced_explore_goal() -> tuple[int, np.ndarray]:
            # Stratify across body links FIRST (so feet/hands with higher max z* never drown out head/torso/pelvis!),
            # then pick from the outer top-half frontier (`z* + 0.5 * horiz`) of THAT chosen body link!
            m_links_cur = tree_state["mastered_links"].numpy()
            present_links = np.unique(m_links_cur)
            chosen_b = int(rng.choice(present_links))
            b_idx_pool = np.where(m_links_cur == chosen_b)[0]
            scores_b = m_rel_np[b_idx_pool, 2] + 0.5 * np.hypot(m_rel_np[b_idx_pool, 0], m_rel_np[b_idx_pool, 1])
            ord_b = b_idx_pool[np.argsort(-scores_b)]
            top_b = ord_b[: max(1, (len(ord_b) + 1) // 2)]
            pm_i = int(rng.choice(top_b))
            return int(m_pts_np[pm_i]), m_rel_np[pm_i]

        wp_stage = 0
        if args.explore:
            sel_pt, sel_rel = _sample_balanced_explore_goal()
            pt_id, p1, pid_int, max_phi, stall, z_try, z_rem = _spawn_v3_goal(sel_pt, sel_rel)
        else:
            pt_id, p1, pid_int, max_phi, stall, z_try, z_rem = _spawn_v3_goal(*tour_seq[0])

        g_dur = max(50, int(round(args.goal_seconds / (env.model.opt.timestep * env.frame_skip))))
        g_t, fine_dwell, quench_rem = 0, 0, 0
        dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)

        print(
            f"\nLoaded v3 64-Point Body-Cloud + PID + Lévy-Reheating PPO ({robot}) | steps={ckpt.get('steps', 0):,} | "
            f"P={P} interior+surface pts | mastered_nodes={len(m_pts_np)}\n"
            f"  Target Budget  : {args.goal_seconds:.1f}s max per unsolved target ({g_dur} steps; switches in 1.0s once solved!)\n"
            f"  Live Auto-Reload: ON (automatically loads newer `latest.pt` while training runs!)\n"
            f"  Beam Color Cue : Cyan = calm PID exploitation | Fiery Orange = bored/stalled -> Lévy macro-kick!\n"
            f"  Mode           : {'Continuous Frontier-Tree Play (--explore)' if args.explore else 'Frontier Stand, Walk, Jump & Surface-Point Tour'} "
            f"(Poke/push live with Ctrl+Right-drag!)"
        )
        print(f"  -> Target: point={pt_labels[pt_id]} -> ({p1[0]:.2f}, {p1[1]:.2f}, z*={p1[2]:.2f}m)")

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = 1.95 if robot == "snake" else 2.65
            viewer.cam.elevation = -21.0
            viewer.cam.azimuth = 126.0
            while viewer.is_running():
                t0 = time.perf_counter()
                # Check once per second if background training atomically swapped a newer `latest.pt`
                if (t0 - last_reload_check) >= 1.0 and ckpt_path.exists():
                    last_reload_check = t0
                    try:
                        cur_mtime = ckpt_path.stat().st_mtime
                        if cur_mtime > last_mtime:
                            new_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                            ac.load_state_dict(new_ckpt["ac_state"])
                            ac.eval()
                            tree_state = new_ckpt["goal_tree"]
                            m_pts_np = tree_state["mastered_pts"].numpy()
                            m_rel_np = tree_state["mastered_rel_targets"].numpy()
                            picks = select_frontier_showcase_goals(tree_state, morph_cpu)
                            tour_seq = [picks["stand"], picks["walk"], picks["walk"], picks["apex"], picks["extremity"]]
                            last_mtime = cur_mtime
                            print(
                                f"  [LIVE HOT-RELOAD] steps={new_ckpt.get('steps', 0):,} | "
                                f"mastered={len(m_pts_np)} | max_Z*={float(m_rel_np[:, 2].max()):.2f}m"
                            )
                    except Exception:
                        pass

                cur_pts_np = compute_all_body_points_cpu(env.data, morph_cpu)
                rem_f = max(0.0, 1.0 - g_t / float(g_dur))
                feat, d_pos, d_phase, dp_ego_np, T_bored = build_v3_input_cpu(
                    env, morph_cpu, obs, fatigue_np, prev_pts_np, cur_pts_np, pt_id, p1,
                    pid_int, max_phi, stall, z_try, rem_f, device,
                )
                prev_pts_np = cur_pts_np
                act = ac.act_deterministic(feat).squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act)
                fatigue_np = update_muscle_fatigue_cpu(fatigue_np, obs, act_dim)
                pid_int = update_pid_integral_cpu(pid_int, dp_ego_np)

                phi_now = -math.log(d_phase / L + LOG_EPS)
                if phi_now > max_phi + 0.015 or d_phase <= 0.040 * L:
                    stall = 0
                    quench_rem = 0
                else:
                    stall += 1
                max_phi = max(max_phi, phi_now)

                # Basin-Hopping (Kick -> Cold Quench): after each hot Lévy macro-kick finishes (`z_rem == 1 -> 0`),
                # give 50 ticks (2.0s) of cold `T=0` PID exploitation from the new posture before kicking again!
                if quench_rem > 0:
                    quench_rem -= 1
                    T_next = 0.0
                    z_try[:] = 0.0
                    z_rem = 0
                else:
                    prev_z_rem = z_rem
                    T_next = compute_boredom_temp_cpu(stall, d_phase, L)
                    z_try, z_rem = step_levy_boredom_macro_cpu(T_next, z_try, z_rem, rng)
                    if prev_z_rem == 1 and T_next >= 0.05:
                        quench_rem = 50
                        z_try[:] = 0.0
                        z_rem = 0

                fine_dwell = (fine_dwell + 1) if (d_phase <= 0.032 * L) else 0
                g_t += 1
                if fine_dwell >= 25 or g_t >= g_dur:
                    if args.explore:
                        sel_pt, sel_rel = _sample_balanced_explore_goal()
                        pt_id, p1, pid_int, max_phi, stall, z_try, z_rem = _spawn_v3_goal(sel_pt, sel_rel)
                    else:
                        wp_stage = (wp_stage + 1) % len(tour_seq)
                        pt_id, p1, pid_int, max_phi, stall, z_try, z_rem = _spawn_v3_goal(*tour_seq[wp_stage])
                    g_t, fine_dwell, quench_rem = 0, 0, 0
                    print(f"  -> Target: point={pt_labels[pt_id]} -> ({p1[0]:.2f}, {p1[1]:.2f}, z*={p1[2]:.2f}m)")

                viewer.user_scn.ngeom = 0
                cur_pts_draw = compute_all_body_points_cpu(env.data, morph_cpu)
                _add_3d_target_markers(viewer.user_scn, cur_pts_draw[pt_id], p1, boredom_temp=T_bored)
                viewer.cam.lookat[0] = float(env.data.xpos[root_bid, 0])
                viewer.cam.lookat[1] = float(env.data.xpos[root_bid, 1])
                viewer.cam.lookat[2] = max(0.20, float(env.data.xpos[top_bid, 2]) * 0.48)
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return

    if ckpt is not None and ckpt.get("algo") == "spatial_keypoint_ppo_v2":
        from spatial_keypoint_ppo import (
            SpatialKeypointActorCritic,
            _add_3d_target_markers,
            build_single_target_input_cpu,
            rel_goal_to_world_cpu,
            select_frontier_showcase_goals,
            update_muscle_fatigue_cpu,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        robot = args.robot or ckpt.get("robot", "humanoid_open")
        noise = args.sensor_noise if args.sensor_noise is not None else 0.01
        env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=noise, randomize_reset=False)
        ac = SpatialKeypointActorCritic(int(ckpt["in_dim"]), int(ckpt["act_dim"])).to(device)
        ac.load_state_dict(ckpt["ac_state"])
        ac.eval()

        morph_cpu = {
            "K": int(ckpt["K"]),
            "L_span": float(ckpt["L_span"]),
            "robot_bids_list": list(ckpt["robot_bids_list"]),
            "link_names": list(ckpt["link_names"]),
            "arena_bound": float(ckpt["arena_bound"]),
            "max_pair_dist": ckpt["max_pair_dist"],
            "extremity_idx": int(ckpt["extremity_idx"]),
            "top_link_idx": int(ckpt.get("top_link_idx", 0)),
        }
        L = morph_cpu["L_span"]
        K = morph_cpu["K"]
        r_bids = morph_cpu["robot_bids_list"]
        lnames = morph_cpu["link_names"]
        act_dim = int(ckpt["act_dim"])
        root_bid = int(env.model.body(env._root_name).id)
        top_bid = int(env.model.body(env._top_body_name).id)

        tree_state = ckpt["goal_tree"]
        m_links_np = tree_state["mastered_links"].numpy()
        m_rel_np = tree_state["mastered_rel_targets"].numpy()
        picks = select_frontier_showcase_goals(tree_state, morph_cpu)
        tour_seq = [picks["stand"], picks["walk"], picks["walk"], picks["apex"], picks["extremity"]]

        obs, _ = env.reset()
        fatigue_np = np.zeros(act_dim, dtype=np.float32)
        prev_all_np = env.data.xpos[r_bids].copy()
        rng = np.random.default_rng(42)

        def _spawn_from_rel(b_i: int, rel_i: np.ndarray) -> tuple[int, np.ndarray]:
            pw = rel_goal_to_world_cpu(
                env.data.xpos[root_bid], env.data.xquat[root_bid], rel_i, morph_cpu["arena_bound"]
            )
            return b_i, pw

        wp_stage = 0
        if args.explore:
            order = np.argsort(-(m_rel_np[:, 2] + 0.5 * np.hypot(m_rel_np[:, 0], m_rel_np[:, 1])))
            top_pool = order[: max(1, min(64, max(4, len(order) // 2)))]
            pm = int(rng.choice(top_pool))
            b1, p1 = _spawn_from_rel(int(m_links_np[pm]), m_rel_np[pm])
        else:
            b1, p1 = _spawn_from_rel(*tour_seq[0])

        g_t, g_dur, fine_dwell = 0, 95, 0
        dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)

        print(
            f"\nLoaded Single-Target LP Goal-Tree GPU-PPO ({robot}) | steps={ckpt.get('steps', 0):,} | "
            f"mastered_branches={len(m_links_np)} | L_span={L:.2f}m\n"
            f"  Mode: {'Continuous Learned Frontier-Tree Play (--explore)' if args.explore else 'Learned Frontier Stand, Walk, Jump & Extremity Tour'} "
            f"(Poke/push live with Ctrl+Right-drag!)"
        )
        print(f"  -> Target: link={lnames[b1]} -> ({p1[0]:.2f}, {p1[1]:.2f}, z*={p1[2]:.2f}m)")

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = 1.95 if robot == "snake" else 2.65
            viewer.cam.elevation = -21.0
            viewer.cam.azimuth = 126.0
            while viewer.is_running():
                t0 = time.perf_counter()
                rem_f = max(0.0, 1.0 - g_t / float(g_dur))
                feat, d_pos, d_phase, cur_all_np = build_single_target_input_cpu(
                    env, morph_cpu, obs, fatigue_np, prev_all_np, b1, p1, rem_f, device
                )
                prev_all_np = cur_all_np
                act = ac.act_deterministic(feat).squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act)
                fatigue_np = update_muscle_fatigue_cpu(fatigue_np, obs, act_dim)

                fine_dwell = (fine_dwell + 1) if (d_phase <= 0.035 * L) else 0
                g_t += 1
                if fine_dwell >= 25 or g_t >= g_dur:
                    if args.explore:
                        order = np.argsort(-(m_rel_np[:, 2] + 0.5 * np.hypot(m_rel_np[:, 0], m_rel_np[:, 1])))
                        top_pool = order[: max(1, min(64, max(4, len(order) // 2)))]
                        pm = int(rng.choice(top_pool))
                        b1, p1 = _spawn_from_rel(int(m_links_np[pm]), m_rel_np[pm])
                    else:
                        wp_stage = (wp_stage + 1) % len(tour_seq)
                        b1, p1 = _spawn_from_rel(*tour_seq[wp_stage])
                    g_t, fine_dwell = 0, 0
                    print(f"  -> Target: link={lnames[b1]} -> ({p1[0]:.2f}, {p1[1]:.2f}, z*={p1[2]:.2f}m)")

                viewer.user_scn.ngeom = 0
                _add_3d_target_markers(viewer.user_scn, env.data.xpos[r_bids[b1]], p1)
                viewer.cam.lookat[0] = float(env.data.xpos[root_bid, 0])
                viewer.cam.lookat[1] = float(env.data.xpos[root_bid, 1])
                viewer.cam.lookat[2] = max(0.20, float(env.data.xpos[top_bid, 2]) * 0.48)
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return

    if ckpt is not None and ckpt.get("algo") == "spatial_keypoint_ppo":
        from spatial_keypoint_ppo import (
            SpatialKeypointActorCritic,
            _add_3d_target_markers,
            build_policy_input_cpu,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        robot = args.robot or ckpt.get("robot", "humanoid_open")
        env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=0.01, randomize_reset=False)
        ac = SpatialKeypointActorCritic(int(ckpt["in_dim"]), int(ckpt["act_dim"])).to(device)
        ac.load_state_dict(ckpt["ac_state"])
        ac.eval()

        morph_cpu = {
            "K": int(ckpt["K"]),
            "L_span": float(ckpt["L_span"]),
            "robot_bids_list": list(ckpt["robot_bids_list"]),
            "link_names": list(ckpt["link_names"]),
            "arena_bound": float(ckpt["arena_bound"]),
            "max_pair_dist": ckpt["max_pair_dist"],
            "extremity_idx": int(ckpt["extremity_idx"]),
            "top_link_idx": int(ckpt.get("top_link_idx", 0)),
        }
        K = morph_cpu["K"]
        L = morph_cpu["L_span"]
        r_bids = morph_cpu["robot_bids_list"]
        lnames = morph_cpu["link_names"]
        top_bid = int(env.model.body(env._top_body_name).id)
        top_idx = r_bids.index(top_bid) if top_bid in r_bids else 0

        obs, _ = env.reset()
        rng = np.random.default_rng(42)
        b1 = top_idx if not args.explore else int(rng.integers(0, K))
        p1 = np.array([0.0, 0.0, 0.94 * L], dtype=np.float64)
        g_t, g_dur, dwell = 0, 90, 0
        dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)

        print(
            f"\nLoaded Universal Spatial-Keypoint PPO ({robot}) | steps={ckpt.get('steps', 0):,} | "
            f"L_span={L:.2f}m | K={K} links\n"
            f"  Mode: {'Chained Random Body-Point Play (--explore)' if args.explore else 'Stand, Walk & Jump Tour'} "
            f"(Poke/push live with Ctrl+Right-drag!)"
        )

        wp_stage = 0
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = 1.9 if robot == "snake" else 2.6
            viewer.cam.elevation = -22.0
            viewer.cam.azimuth = 125.0
            while viewer.is_running():
                t0 = time.perf_counter()
                rem_f = max(0.0, 1.0 - g_t / float(g_dur))
                feat, d1, _ = build_policy_input_cpu(env, morph_cpu, obs, b1, p1, 0, None, 0.0, rem_f, device)
                act = ac.act_deterministic(feat).squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act)

                dwell = (dwell + 1) if d1 <= 0.15 * L else 0
                g_t += 1
                if dwell >= 10 or g_t >= g_dur:
                    if args.explore:
                        if dwell < 10 or rng.random() >= 0.55:
                            b1 = int(rng.integers(0, K))
                        cx = env.data.xpos[r_bids[b1]].copy()
                        ang = float(rng.uniform(0.0, 2.0 * math.pi))
                        rad = float(rng.uniform(0.30, 0.80)) * L
                        p1 = np.array(
                            [
                                cx[0] + 0.7 * rad * math.cos(ang),
                                cx[1] + 0.7 * rad * math.sin(ang),
                                np.clip(cx[2] + rng.uniform(-0.1, 0.75) * rad, 0.06 * L, 1.24 * L),
                            ]
                        )
                    else:
                        wp_stage = (wp_stage + 1) % 5
                        b1 = top_idx if wp_stage != 4 else morph_cpu["extremity_idx"]
                        rx, ry = float(env.data.xpos[int(env.model.body(env._root_name).id), 0]), float(env.data.xpos[int(env.model.body(env._root_name).id), 1])
                        if wp_stage in (0, 1, 2):
                            ang = wp_stage * 1.1
                            p1 = np.array([rx + 0.75 * L * math.cos(ang), ry + 0.75 * L * math.sin(ang), 0.92 * L])
                        elif wp_stage == 3:
                            p1 = np.array([rx + 0.15 * L, ry, 1.24 * L])
                        else:
                            p1 = np.array([rx + 0.35 * L, ry, 0.78 * L])
                    if morph_cpu["arena_bound"] < 1e5:
                        p1[:2] = np.clip(p1[:2], -morph_cpu["arena_bound"], morph_cpu["arena_bound"])
                    g_t, dwell = 0, 0
                    print(f"  -> Target: link={lnames[b1]} -> ({p1[0]:.2f}, {p1[1]:.2f}, z={p1[2]:.2f}m)")

                viewer.user_scn.ngeom = 0
                _add_3d_target_markers(viewer.user_scn, env.data.xpos[r_bids[b1]], p1)
                viewer.cam.lookat[0] = float(env.data.body(env._root_name).xpos[0])
                viewer.cam.lookat[1] = float(env.data.body(env._root_name).xpos[1])
                viewer.cam.lookat[2] = max(0.20, float(env.data.body(env._top_body_name).xpos[2]) * 0.48)
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return

    if ckpt is not None and ckpt.get("algo") == "scale_free_contraction_atlas":
        from ams_atlas import (
            ScaleFreeExafferentMetric,
            apply_hub_reflex,
            classify_concept_role,
            extract_natural_cycles,
            extract_path,
            paired_delay_dist,
            query_apsp_custom_weight,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        robot = args.robot or ckpt.get("robot", "humanoid_open")
        noise = args.sensor_noise if args.sensor_noise is not None else 0.02
        env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=noise, randomize_reset=False)

        hubs = ckpt["hubs"]
        edges = ckpt["edges"]
        hier = ckpt["hierarchy"]
        metric = ScaleFreeExafferentMetric(ckpt["exaff_weights"].numel(), hubs[0]["hold_act"].numel(), device)
        metric.sigma_1 = float(ckpt["sigma_1"])
        metric.weights.copy_(ckpt["exaff_weights"].to(device))
        metric.rms.load_state_dict(ckpt["obs_rms"])

        top_states = hier.get("top_important_states", hier["top_concepts"])
        max_lev = max((float(h["active_leverage"]) for h in hubs), default=1.0)
        print(
            f"\nLoaded Kinodynamic PRM Contraction Atlas ({robot}) | balls={len(hubs)} | edges={len(edges)} | "
            f"recursive_layers={[len(l['nodes']) for l in hier['layers']]}"
        )
        for ci, hid in enumerate(top_states):
            h = hubs[hid]
            fam_pct = 100.0 * len(hier["clusters"].get(hid, [hid])) / max(1, len(hubs))
            print(
                f"  Top-{ci:2d} State (Ball #{hid:4d}, {'REACH' if h['reachable_from_origin'] else 'ISLND'}): "
                f"{classify_concept_role(h, max_lev):26s} | Lev={h['active_leverage']:5.2f} | "
                f"Fam={fam_pct:4.1f}% | z={h['observer']['top_z']:.2f}m"
            )

        _, nxt_m, be_m = query_apsp_custom_weight(len(hubs), edges, mode="risk")
        cycs = ckpt.get("natural_cycles") or extract_natural_cycles(hubs, edges, metric, top_k=4)
        reach_targets = [hid for hid in top_states if hid != 0 and hubs[hid]["reachable_from_origin"]]
        if not reach_targets:
            reach_targets = [h["id"] for h in hubs if h["id"] != 0 and h["reachable_from_origin"]]

        if args.concept is not None and len(top_states) > 0:
            target_id = int(top_states[max(0, min(args.concept, len(top_states) - 1))])
        elif args.skill is not None:
            target_id = max(0, min(args.skill, len(hubs) - 1))
        else:
            target_id = int(reach_targets[0]) if reach_targets else 0

        obs, _ = env.reset()
        # If user explicitly picked an unbridged island state/concept, spawn directly in its funnel to play with its reflex!
        if not args.explore and not hubs[target_id]["reachable_from_origin"]:
            th = hubs[target_id]
            env.data.qpos[:] = th["qpos"].numpy().astype(np.float64)
            env.data.qvel[:] = th["qvel"].numpy().astype(np.float64)
            env._smoothed_action[:] = th["sact"].numpy().copy()
            mujoco.mj_forward(env.model, env.data)
            obs = env._get_obs()
            queue_edges: list[dict] = []
        else:
            queue_edges = extract_path(nxt_m, be_m, 0, target_id)

        tour_goals = list(reach_targets)
        for cyc in cycs:
            if cyc.get("origin_reachable"):
                tour_goals.append(-1 - len(tour_goals))
        tour_ptr = 0

        all_ho = torch.stack([h["o_sym"] for h in hubs], 0).to(device)
        all_hp = torch.stack([h.get("o_prev2", h["o_sym"]) for h in hubs], 0).to(device)
        mov_vec = torch.tensor([bool(h.get("is_moving", False)) for h in hubs], dtype=torch.bool, device=device)

        o_cur = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=device))
        o_prev2 = o_cur.clone()
        o_prev1 = o_cur.clone()
        dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)
        cur_edge = queue_edges.pop(0) if queue_edges else None
        edge_t = 0
        hold_ticks = 0

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = 1.8 if robot == "snake" else 2.6
            viewer.cam.elevation = -24.0
            viewer.cam.azimuth = 125.0
            while viewer.is_running():
                t0 = time.perf_counter()
                o_cur = metric.encode_obs(torch.as_tensor(obs[None], dtype=torch.float32, device=device))
                if cur_edge is not None:
                    dst = hubs[int(cur_edge["dst"])]
                    aseq = cur_edge["act_seq"]
                    is_mov = bool(dst.get("is_moving", False))
                    r_mac = min(float(dst["r_funnel"]) * 1.15, 2.15) if is_mov else max(float(dst["r_funnel"]) * 1.15, 1.85)
                    if edge_t < len(aseq):
                        act_np = aseq[edge_t].numpy()
                    else:
                        act_np = apply_hub_reflex(dst, o_cur, device).squeeze(0).cpu().numpy()
                    edge_t += 1
                    d_dst = float(
                        paired_delay_dist(
                            metric,
                            o_cur,
                            o_prev2,
                            dst["o_sym"].to(device).unsqueeze(0),
                            dst.get("o_prev2", dst["o_sym"]).to(device).unsqueeze(0),
                            torch.tensor([is_mov], dtype=torch.bool, device=device),
                        ).item()
                    )
                    if (d_dst <= r_mac and edge_t >= (3 if is_mov else len(aseq))) or edge_t >= len(aseq) + 14:
                        cur_edge = queue_edges.pop(0) if queue_edges else None
                        edge_t = 0
                        hold_ticks = 0
                else:
                    th = hubs[target_id]
                    act_np = apply_hub_reflex(th, o_cur, device).squeeze(0).cpu().numpy()
                    hold_ticks += 1
                    d_th = float(metric.paired_dist(o_cur, th["o_sym"].to(device).unsqueeze(0)).item())
                    # Re-route automatically if user pokes/pushes robot out of basin, or advance tour in --explore mode!
                    if args.explore and hold_ticks >= 45 and reach_targets:
                        tour_ptr = (tour_ptr + 1) % max(1, len(reach_targets))
                        target_id = int(reach_targets[tour_ptr])
                        d_balls = paired_delay_dist(
                            metric, o_cur.expand(len(hubs), -1), o_prev2.expand(len(hubs), -1), all_ho, all_hp, mov_vec
                        ).cpu().numpy()
                        valid_bs = [b for b in range(len(hubs)) if b == target_id or nxt_m[b, target_id] >= 0]
                        if valid_bs:
                            cur_b = min(valid_bs, key=lambda b: float(d_balls[b]))
                            queue_edges = extract_path(nxt_m, be_m, cur_b, target_id)
                            cur_edge = queue_edges.pop(0) if queue_edges else None
                            edge_t = 0
                            hold_ticks = 0
                    elif d_th > max(float(th["r_funnel"]) * 2.1, 3.2) and th["reachable_from_origin"]:
                        d_balls = paired_delay_dist(
                            metric, o_cur.expand(len(hubs), -1), o_prev2.expand(len(hubs), -1), all_ho, all_hp, mov_vec
                        ).cpu().numpy()
                        valid_bs = [b for b in range(len(hubs)) if b == target_id or nxt_m[b, target_id] >= 0]
                        if valid_bs:
                            cur_b = min(valid_bs, key=lambda b: float(d_balls[b]))
                            queue_edges = extract_path(nxt_m, be_m, cur_b, target_id)
                            cur_edge = queue_edges.pop(0) if queue_edges else None
                            edge_t = 0

                obs, _, _, _, _ = env.step(act_np)
                o_prev2 = o_prev1
                o_prev1 = o_cur
                viewer.cam.lookat[0] = float(env.data.body(env._root_name).xpos[0])
                viewer.cam.lookat[1] = float(env.data.body(env._root_name).xpos[1])
                viewer.cam.lookat[2] = max(0.18, float(env.data.body(env._top_body_name).xpos[2]) * 0.45)
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return

    if ckpt is not None and ckpt.get("algo") == "funnel_hnsw_atlas":
        from atlas_builder import AtlasBrain
        from compose_trajectories import compose_fun_routine, print_atlas_summary, route_hnsw_shortest_path

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        robot = args.robot or ckpt.get("robot", "humanoid_open")
        noise = args.sensor_noise if args.sensor_noise is not None else float(ckpt.get("sensor_noise", 0.02))
        env = BlindRobotEnv(robot=robot, max_steps=0, sensor_noise=noise, randomize_reset=False)

        brain = AtlasBrain(ckpt["obs_dim"], ckpt["act_dim"], ckpt["d_model"]).to(device)
        brain.load_state_dict(ckpt["brain"])
        brain.eval()
        rms = RunningMeanStd((ckpt["obs_dim"],))
        rms.load_state_dict(ckpt["obs_rms"])
        bundle = {"ckpt": ckpt, "brain": brain, "obs_rms": rms}
        print_atlas_summary(ckpt)

        nodes = ckpt["nodes"]
        funnels = [n for n in nodes if n["kind"] == "funnel"]
        f_ids = [n["id"] for n in funnels]
        f_z = torch.stack([n["z"] for n in funnels], dim=0).to(device)
        f_o = torch.stack([n["obs_sym"] for n in funnels], dim=0).to(device)
        r_cap = float(ckpt.get("r_cap", 2.2))

        top_hub_id = int(max(funnels, key=lambda n: n["empowerment"])["id"])
        target_id = (
            max(0, min(args.skill, len(nodes) - 1))
            if args.skill is not None
            else top_hub_id
        )
        routine = (
            compose_fun_routine(bundle, start_node=0, num_skills=8, device=device)
            if args.explore
            else route_hnsw_shortest_path(ckpt, 0, target_id)
        )
        mode_desc = "High-Virtuosity FUN Routine (--explore)" if args.explore else f"Max-Control Hub #{target_id}"
        print(f"\n>>> Live Closed-Loop Funnel-HNSW Mode: {mode_desc} ({len(routine)} initial hops)")

        obs, _ = env.reset()
        h_cur = brain.init_hidden(1, device)
        prev_act = torch.as_tensor(env._neutral_action[None], dtype=torch.float32, device=device)
        dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)

        edge_idx = 0
        edge_tau = 0
        sp_cur = None

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = 2.9
            viewer.cam.elevation = -25.0
            viewer.cam.azimuth = 120.0
            while viewer.is_running():
                t0 = time.perf_counter()
                obs_sym = symlog(torch.as_tensor(rms.normalize(obs[None]), dtype=torch.float32, device=device))
                with torch.no_grad():
                    h_cur, z_cur = brain.step_belief(h_cur, obs_sym, prev_act)
                    if edge_idx < len(routine):
                        e = routine[edge_idx]
                        if edge_tau == 0:
                            sp_cur = (
                                torch.as_tensor(
                                    np.asarray(e["knots"]), dtype=torch.float32, device=device
                                ).unsqueeze(0)
                                if e["knots"] is not None
                                else None
                            )
                            if sp_cur is not None:
                                from open_ended_mpc import knots_to_horizon
                                sp_cur = knots_to_horizon(sp_cur, int(e["horizon"])).squeeze(0)
                        dst = nodes[e["dst"]]
                        dst_z = dst["z"].to(device).unsqueeze(0)
                        dst_o = dst["obs_sym"].to(device).unsqueeze(0)
                        dst_h = dst["hold_act"].to(device).unsqueeze(0)
                        fb = brain.stabilizer(z_cur, dst_z)
                        tr, _ = brain.transit_actor(z_cur, dst_z)
                        if sp_cur is not None:
                            if edge_tau < len(sp_cur):
                                act_t = torch.clamp(sp_cur[edge_tau : edge_tau + 1] + 0.6 * fb, -1.0, 1.0)
                            else:
                                act_t = torch.clamp(dst_h + 0.6 * fb, -1.0, 1.0)
                        else:
                            d_q_now = float(brain.q_critic(z_cur, dst_z).item())
                            act_t = torch.clamp(dst_h + fb, -1.0, 1.0) if d_q_now <= r_cap * 1.6 else tr
                        edge_tau += 1
                        max_edge_t = max(18, int(e["horizon"]) + 10) if sp_cur is None else int(e["horizon"]) + 14
                        d_hyb = float(brain.hybrid_sym_distance_matrix(z_cur, obs_sym, dst_z, dst_o, 0.72).item())
                        if d_hyb <= r_cap * 1.25 or edge_tau >= max_edge_t:
                            edge_idx += 1
                            edge_tau = 0
                            if args.explore and edge_idx >= len(routine):
                                # Localize current funnel and compose next fun loop continuously!
                                d_all = brain.hybrid_sym_distance_matrix(z_cur, obs_sym, f_z, f_o, 0.7).squeeze(0)
                                cur_fid = f_ids[int(torch.argmin(d_all).item())]
                                routine = compose_fun_routine(bundle, start_node=cur_fid, num_skills=6, device=device)
                                edge_idx = 0
                    else:
                        # Actively hold target hub — and if user pushes robot out of basin, re-route automatically!
                        hub = nodes[target_id]
                        hz_t = hub["z"].to(device).unsqueeze(0)
                        ho_t = hub["obs_sym"].to(device).unsqueeze(0)
                        hh_t = hub["hold_act"].to(device).unsqueeze(0)
                        d_hub = float(brain.hybrid_sym_distance_matrix(z_cur, obs_sym, hz_t, ho_t, 0.7).item())
                        if d_hub > r_cap * 2.2:
                            d_all = brain.hybrid_sym_distance_matrix(z_cur, obs_sym, f_z, f_o, 0.7).squeeze(0)
                            cur_fid = f_ids[int(torch.argmin(d_all).item())]
                            routine = route_hnsw_shortest_path(ckpt, cur_fid, target_id)
                            edge_idx = 0
                            edge_tau = 0
                        act_t = torch.clamp(hh_t + brain.stabilizer(z_cur, hz_t), -1.0, 1.0)

                act_np = act_t.squeeze(0).cpu().numpy()
                obs, _, _, _, _ = env.step(act_np)
                prev_act = torch.as_tensor(act_np[None], dtype=torch.float32, device=device)
                viewer.cam.lookat[0] = float(env.data.body(env._root_name).xpos[0])
                viewer.cam.lookat[1] = float(env.data.body(env._root_name).xpos[1])
                viewer.cam.lookat[2] = 0.22
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        return

    if ckpt is not None and ckpt.get("algo") == "immortal_shout":
        run_live_immortal(args, ckpt)
        return

    if ckpt is not None and ckpt.get("algo") in ("open_ended_mpc", "open_ended_mpc_v2"):
        run_live_open_ended(args, ckpt)
        return

    robot = args.robot or (ckpt.get("robot", "rover") if ckpt is not None else "humanoid_open")
    env = make_playpen_env(robot=robot, max_steps=args.max_steps, randomize_reset=True)
    obs_dim = int(env.observation_space.shape[0])

    policy = None
    wm = None
    latent_ac = None
    skill_ac = None
    metra_actor = None
    metra_skills = None
    num_skills = 0
    obs_rms = None
    if ckpt is not None:
        obs_rms = RunningMeanStd(shape=(obs_dim,))
        obs_rms.load_state_dict(ckpt["obs_rms"])
        if ckpt.get("algo") == "metra":
            skill_dim = int(ckpt["skill_dim"])
            metra_actor = SquashedGaussianActor(
                ckpt["obs_dim"], skill_dim, ckpt["act_dim"], hidden=ckpt["hidden"]
            )
            metra_actor.load_state_dict(ckpt["actor"])
            metra_actor.eval()
            metra_skills = ckpt.get("canonical_skills", make_canonical_skills(skill_dim))
            num_skills = len(metra_skills)
            print(f"Loaded METRA {robot} checkpoint ({num_skills} canonical skills)")
        elif ckpt.get("algo") == "dreamer_bald":
            wm = DiscreteWorldModel(
                obs_dim=ckpt["obs_dim"],
                act_dim=ckpt["act_dim"],
                deter_dim=ckpt["deter_dim"],
                n_stoch=ckpt["n_stoch"],
                n_classes=ckpt["n_classes"],
                num_models=ckpt["ensemble_size"],
                hidden=ckpt["hidden"],
            )
            wm.load_state_dict(ckpt["wm"])
            wm.eval()
            latent_ac = LatentActorCritic(wm.feat_dim, ckpt["act_dim"], hidden=ckpt["hidden"])
            latent_ac.load_state_dict(ckpt["ac"])
            latent_ac.eval()
            if "skill_ac" in ckpt and ckpt["skill_ac"] is not None:
                num_skills = int(ckpt["num_skills"])
                skill_ac = SkillActorCritic(wm.feat_dim, num_skills, ckpt["act_dim"], hidden=ckpt["hidden"])
                skill_ac.load_state_dict(ckpt["skill_ac"])
                skill_ac.eval()
        else:
            policy = ActorCritic(ckpt["obs_dim"], ckpt["act_dim"], hidden=ckpt["hidden"])
            policy.load_state_dict(ckpt["policy"])
            policy.eval()
    else:
        print(f"Running random {robot} exploration policy.")

    obs, _ = env.reset()
    dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, args.speed)

    h_cur = z_cur = prev_act_cur = None
    if wm is not None:
        h_cur, z_cur = wm.init_state(1, torch.device("cpu"))
        prev_act_cur = torch.zeros(1, env.action_space.shape[0])

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.1]
        viewer.cam.distance = 3.8
        viewer.cam.elevation = -32.0
        viewer.cam.azimuth = 90.0

        ep = 1
        active_skill = (
            (args.skill % num_skills)
            if (args.skill is not None and num_skills > 0)
            else (0 if ((args.cycle_skills or metra_actor is not None) and num_skills > 0) else None)
        )
        while viewer.is_running():
            t0 = time.perf_counter()
            if metra_actor is not None and metra_skills is not None:
                obs_n = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
                z_t = torch.as_tensor(metra_skills[active_skill], dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    act_t, _ = metra_actor.sample(obs_n, z_t, deterministic=not args.stochastic)
                action = np.clip(act_t.squeeze(0).numpy(), -1.0, 1.0)
            elif wm is not None and latent_ac is not None:
                obs_n = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    h_cur, z_cur, _, _ = wm.observe_step(h_cur, z_cur, prev_act_cur, obs_n)
                    feat = torch.cat([h_cur, z_cur], dim=-1)
                    if active_skill is not None and skill_ac is not None:
                        sk_t = torch.tensor([active_skill], dtype=torch.long)
                        act_t, _, _ = skill_ac.act(feat, sk_t, deterministic=not args.stochastic)
                    else:
                        act_t, _, _ = latent_ac.act(feat, deterministic=not args.stochastic)
                    prev_act_cur = act_t
                action = np.clip(act_t.squeeze(0).numpy(), -1.0, 1.0)
            elif policy is None:
                action = env.action_space.sample()
            else:
                obs_n = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    if args.stochastic:
                        act_t, _, _, _, _ = policy.get_action_and_value(obs_n)
                    else:
                        act_t = policy.act_deterministic(obs_n)
                action = np.clip(act_t.squeeze(0).numpy(), -1.0, 1.0)

            obs, _, terminated, truncated, info = env.step(action)
            if robot == "humanoid_open":
                viewer.cam.lookat[0] = float(env.data.body("pelvis").xpos[0])
                viewer.cam.lookat[1] = float(env.data.body("pelvis").xpos[1])
            viewer.sync()

            if terminated or truncated:
                ep += 1
                obs, _ = env.reset()
                if wm is not None:
                    h_cur, z_cur = wm.init_state(1, torch.device("cpu"))
                    prev_act_cur.zero_()
                if (args.cycle_skills or (metra_actor is not None and args.skill is None)) and num_skills > 0:
                    active_skill = (ep - 1) % num_skills

            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)


if __name__ == "__main__":
    main()
