"""Program 2: Trajectory & High-Virtuosity ('Fun') Routine Composer (`compose_trajectories.py`).

Queries a pre-built Directed Funnel-HNSW Capabilities Atlas (`atlas.pt`) in milliseconds and
executes the composed multi-hop routine continuously from birth in forward noisy physics (zero
state-teleporting at execution time!) using only closed-loop egocentric sensorimotor controllers.

Supported Modes (`--mode`):
  - `fun`         : Prize-collecting beam search maximizing Virtuosity `log(p_skill / p_rand)` +
                    state-space excursion diversity + smooth junction flow, ending in a high-control hub.
  - `max-control` : Hierarchical HNSW route to the global highest-empowerment tipping-point hub and
                    active closed-loop balance maintenance.
  - `transit`     : Hierarchical HNSW shortest expected-time route (`Layer L -> ... -> Layer 0`)
                    between `--start` and `--goal` (defaults to farthest reachable node).
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image
import torch

from atlas_builder import AtlasBrain
from blind_env import BlindRobotEnv
from open_ended_mpc import knots_to_horizon, symlog
from train import RunningMeanStd


# ----------------------------------------------------------------------
# Hierarchical HNSW Routing & Prize-Collecting "Fun" Beam Search
# ----------------------------------------------------------------------

def load_atlas_bundle(atlas_path: Path, device: torch.device) -> dict[str, Any]:
    ck = torch.load(atlas_path, map_location="cpu", weights_only=False)
    brain = AtlasBrain(obs_dim=ck["obs_dim"], act_dim=ck["act_dim"], d_model=ck["d_model"]).to(device)
    brain.load_state_dict(ck["brain"])
    brain.eval()

    obs_rms = RunningMeanStd(shape=(ck["obs_dim"],))
    obs_rms.load_state_dict(ck["obs_rms"])
    return {"ckpt": ck, "brain": brain, "obs_rms": obs_rms}


def print_atlas_summary(ck: dict[str, Any]) -> None:
    nodes = ck["nodes"]
    edges = ck["edges"]
    layers = ck.get("hnsw_layers", [])
    funnels = [n for n in nodes if n["kind"] == "funnel"]
    dyns = [n for n in nodes if n["kind"] == "dynamic"]

    print(
        f"=== Directed Funnel-HNSW Atlas ({ck['robot']}) ===\n"
        f"  waves={ck.get('waves', '?')} | sim_steps={ck.get('total_sim_steps', 0):,} | "
        f"noise=({ck.get('motor_noise', 0)}, {ck.get('sensor_noise', 0)}) | regimes={len(ck.get('discovered_regimes', []))}\n"
        f"  funnels={len(funnels)} | dynamic_landmarks={len(dyns)} | verified_edges={len(edges)} | HNSW_layers={len(layers)}"
    )
    for ly in layers:
        print(f"    Layer {ly['level']} (tau={ly['tau']}): {len(ly['hubs'])} hubs -> {ly['hubs'][:12]}")

    top_hubs = sorted(funnels, key=lambda n: n["empowerment"], reverse=True)[:5]
    print("  Top 5 Maximum-Control (Macro-Empowerment) Tipping-Point Hubs:")
    for h in top_hubs:
        ob = h.get("observer", {})
        print(
            f"    Hub #{h['id']:3d} (L{h.get('hnsw_level', 0)}): E={h['empowerment']:6.2f} p_stay={h['p_stay']:.2f} | "
            f"top_z={ob.get('top_z', 0):.3f}m contacts={int(ob.get('active_contacts', 0))} "
            f"spd={ob.get('speed', 0):.2f}m/s obj_disp={ob.get('ext_obj_disp', 0):.2f}m"
        )

    top_virt = sorted(edges, key=lambda e: (e["virtuosity"], e["p_skill"]), reverse=True)[:5]
    print("  Top 5 Highest-Virtuosity Verified Edges:")
    for e in top_virt:
        v_tag = f" via_dyn=#{e['via_dyn']}" if e["via_dyn"] >= 0 else ""
        dst_z = nodes[e["dst"]]["observer"].get("top_z", 0.0)
        dyn_z = nodes[e["via_dyn"]]["observer"].get("top_z", 0.0) if e["via_dyn"] >= 0 else dst_z
        print(
            f"    Edge ({e['src']:3d} -> {e['dst']:3d}{v_tag}): virt={e['virtuosity']:.2f} nats "
            f"(p_skill={e['p_skill']:.2f} vs p_rand={e['p_rand']:.2f}) | T={e['t_mean']:.1f} peak_z={max(dst_z, dyn_z):.3f}m"
        )


def find_direct_edge(edges: list[dict[str, Any]], u: int, v: int) -> dict[str, Any] | None:
    cands = [e for e in edges if e["src"] == u and e["dst"] == v]
    if not cands:
        return None
    return min(cands, key=lambda e: e["t_eff"])


def route_hnsw_shortest_path(ck: dict[str, Any], start: int, goal: int) -> list[dict[str, Any]]:
    """Hierarchical HNSW zoom-in routing (`Layer L -> ... -> Layer 0`) returning edge sequence."""
    if start == goal:
        return []
    edges = ck["edges"]
    nxt = np.asarray(ck["next_hop"], dtype=np.int32)
    dist = np.asarray(ck["dist_matrix"], dtype=np.float32)
    if start >= len(dist) or goal >= len(dist) or dist[start, goal] >= 5e5:
        return []

    # Zoom-in through HNSW layers: identify coarse highway waypoints first, then refine to Layer-0 hops
    layers = ck.get("hnsw_layers", [])
    waypoints = [start]
    for ly in reversed(layers[1:]):
        hubs = ly["hubs"]
        # Pick highest-layer hub on or near the optimal shortest path `dist[start, h] + dist[h, goal] <= 1.15 * dist[start, goal]`
        cur = waypoints[-1]
        best_h = None
        best_rem = dist[cur, goal]
        for h in hubs:
            if h != cur and dist[cur, h] + dist[h, goal] <= 1.12 * dist[cur, goal] and dist[h, goal] < best_rem:
                best_rem = dist[h, goal]
                best_h = h
        if best_h is not None and best_h not in waypoints:
            waypoints.append(best_h)
    if waypoints[-1] != goal:
        waypoints.append(goal)

    # Expand each coarse waypoint segment `(wp_a -> wp_b)` along exact Layer-0 `next_hop`
    route_edges: list[dict[str, Any]] = []
    for wp_a, wp_b in zip(waypoints[:-1], waypoints[1:]):
        cur = wp_a
        guard = 0
        while cur != wp_b and guard < 64:
            guard += 1
            nh = int(nxt[cur, wp_b])
            if nh < 0 or nh == cur:
                break
            e = find_direct_edge(edges, cur, nh)
            if e is None:
                break
            route_edges.append(e)
            cur = nh
    return route_edges


@torch.no_grad()
def compose_fun_routine(
    bundle: dict[str, Any],
    start_node: int = 0,
    num_skills: int = 6,
    p_chain_min: float = 0.35,
    beam_width: int = 64,
    device: torch.device = torch.device("cpu"),
) -> list[dict[str, Any]]:
    """Prize-collecting beam search maximizing Virtuosity + State-Space Diversity + Smooth Flow."""
    ck = bundle["ckpt"]
    brain: AtlasBrain = bundle["brain"]
    nodes = ck["nodes"]
    edges = ck["edges"]
    if not edges:
        return []

    V = len(nodes)
    all_z = torch.stack([n["z"] for n in nodes], dim=0).to(device)
    all_o = torch.stack([n["obs_sym"] for n in nodes], dim=0).to(device)
    d_exaff_mat = brain.ego_obs_distance_matrix(all_o, all_o).cpu().numpy()
    d_sym_mat = brain.hybrid_sym_distance_matrix(all_z, all_o, all_z, all_o, alpha_q=0.70).cpu().numpy()

    funnels = [n for n in nodes if n["kind"] == "funnel"]
    # Identify passive low-drift floor sinks purely from egocentric Monte-Carlo potential drift + resting birth #0
    low_drift = sorted(funnels, key=lambda n: float(n.get("mc_pot_drift", 0.0)))[: max(1, min(3, len(funnels) // 16 + 1))]
    sink_ids = sorted({0} | {int(s["id"]) for s in low_drift})
    d_from_sink = d_exaff_mat[sink_ids].min(axis=0)  # (V,) pure exafferent escape from passive rest!
    pot_drift = np.array([float(n.get("mc_pot_drift", 0.0)) for n in nodes], dtype=np.float32)
    causal_h = np.array([max(0.0, float(n.get("causal_height", 0.0))) for n in nodes], dtype=np.float32)

    emp_vals = np.array([n.get("empowerment", 0.0) for n in nodes], dtype=np.float32)
    emp_ref = float(np.percentile(emp_vals[emp_vals > 0], 70)) if np.any(emp_vals > 0) else 0.0

    # Downstream excursion potential Phi(w) over verified shortest-path graph so early hops unlock high frontiers!
    dist_mat = np.asarray(ck.get("dist_matrix", np.full((V, V), 1e6)), dtype=np.float32)
    node_prize = 0.35 * emp_vals + 1.35 * d_from_sink + 0.85 * pot_drift + 0.30 * np.minimum(causal_h, 15.0)
    phi_downstream = node_prize.copy()
    if dist_mat.shape == (V, V):
        for w in range(V):
            reach_m = dist_mat[w] < 5e5
            if np.any(reach_m):
                phi_downstream[w] = float(np.max(node_prize[reach_m] / (1.0 + 0.025 * dist_mat[w, reach_m])))

    adj: dict[int, list[dict[str, Any]]] = {i: [] for i in range(V)}
    for e in edges:
        adj[e["src"]].append(e)

    # Beam state: (score, cum_log_p, cur_node, visited_landmarks_tuple, edge_list)
    beams: list[tuple[float, float, int, tuple[int, ...], list[dict[str, Any]]]] = [
        (0.0, 0.0, int(start_node), (int(start_node),), [])
    ]
    best_completed: tuple[float, list[dict[str, Any]]] | None = None

    for step_k in range(num_skills):
        next_beams: list[tuple[float, float, float, int, tuple[int, ...], list[dict[str, Any]]]] = []
        for sc, log_p, cur, visited, elist in beams:
            out_es = adj.get(cur, [])
            if not out_es:
                continue
            prev_end_act = (
                elist[-1]["knots"][-1]
                if (elist and elist[-1]["knots"] is not None)
                else nodes[cur]["hold_act"]
            )
            has_unvisited = any((e["via_dyn"] if e["via_dyn"] >= 0 else e["dst"]) not in visited for e in out_es)
            has_skilled = any(e["virtuosity"] >= 0.45 for e in out_es)
            for e in out_es:
                lm = e["via_dyn"] if e["via_dyn"] >= 0 else e["dst"]
                if has_unvisited and lm in visited:
                    continue
                if has_skilled and e["virtuosity"] < 0.25:
                    continue
                new_log_p = log_p + math.log(max(e["p_skill"], 1e-3))
                if math.exp(new_log_p) < p_chain_min and len(out_es) > 2:
                    continue
                min_d_prev = min(float(d_exaff_mat[lm, v_prev]) for v_prev in visited)
                exaff_jump = float(d_exaff_mat[cur, lm])
                repeat_pen = 12.0 if lm in visited else 0.0
                up_pot = float(d_from_sink[lm]) + 0.70 * float(pot_drift[lm]) + 0.20 * min(float(causal_h[lm]), 15.0)
                dyn_bonus = (3.5 + 0.95 * up_pot) if e["via_dyn"] >= 0 else 0.75 * up_pot
                spline_bonus = 0.45 if e["knots"] is not None else 0.0

                start_act = e["knots"][0] if e["knots"] is not None else nodes[e["dst"]]["hold_act"]
                jerk = float((start_act - prev_end_act).pow(2).mean().item())

                step_gain = (
                    0.95 * e["virtuosity"]
                    + spline_bonus
                    + 0.45 * min(exaff_jump, 12.0)
                    + 0.55 * min(min_d_prev, 12.0)
                    + dyn_bonus
                    - 0.30 * jerk
                    - repeat_pen
                )
                new_sc = sc + step_gain
                new_elist = elist + [e]
                new_vis = visited + (int(lm), int(e["dst"]))
                rem_frac = float((num_skills - 1 - step_k) / max(1, num_skills))
                beam_rank_sc = new_sc + 0.35 * rem_frac * float(phi_downstream[e["dst"]])
                next_beams.append((beam_rank_sc, new_sc, new_log_p, int(e["dst"]), new_vis, new_elist))

                hub_bonus = 0.35 * float(emp_vals[e["dst"]]) if emp_vals[e["dst"]] >= emp_ref else 0.0
                fin_sc = new_sc + hub_bonus
                if best_completed is None or fin_sc > best_completed[0]:
                    best_completed = (fin_sc, new_elist)

        if not next_beams:
            break
        next_beams.sort(key=lambda x: x[0], reverse=True)
        kept: list[tuple[float, float, int, tuple[int, ...], list[dict[str, Any]]]] = []
        per_end: dict[int, int] = {}
        for _, raw_sc, lp, c_end, vis_t, el_t in next_beams:
            if per_end.get(c_end, 0) < 6:
                kept.append((raw_sc, lp, c_end, vis_t, el_t))
                per_end[c_end] = per_end.get(c_end, 0) + 1
                if len(kept) >= beam_width:
                    break
        beams = kept

    if best_completed is not None:
        return best_completed[1]
    return beams[0][4] if beams else []


# ----------------------------------------------------------------------
# Continuous Forward Noisy Closed-Loop Execution & Coarticulation
# ----------------------------------------------------------------------

@torch.no_grad()
def execute_routine_closed_loop(
    bundle: dict[str, Any],
    routine: list[dict[str, Any]],
    hold_final_hub_id: int | None = None,
    hold_steps: int = 35,
    switch_radius_scale: float = 1.25,
    settle_steps: int = 4,
    motor_noise: float | None = None,
    sensor_noise: float | None = None,
    seed: int = 123,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Execute `routine` continuously from birth in noisy `BlindRobotEnv` (ZERO state-teleporting!)."""
    ck = bundle["ckpt"]
    brain: AtlasBrain = bundle["brain"]
    obs_rms: RunningMeanStd = bundle["obs_rms"]
    nodes = ck["nodes"]
    r_cap = float(ck.get("r_cap", 2.45))
    alpha_q = float(np.clip((int(ck.get("waves", 60)) - 2) / 14.0, 0.0, 0.72))

    funnels = [n for n in nodes if n["kind"] == "funnel"]
    f_ids = [int(n["id"]) for n in funnels]
    f_z = torch.stack([n["z"] for n in funnels], dim=0).to(device)
    f_o = torch.stack([n["obs_sym"] for n in funnels], dim=0).to(device)

    m_noise = float(ck.get("motor_noise", 0.03)) if motor_noise is None else float(motor_noise)
    s_noise = float(ck.get("sensor_noise", 0.02)) if sensor_noise is None else float(sensor_noise)
    rng = np.random.default_rng(seed)

    env = BlindRobotEnv(robot=ck["robot"], max_steps=0, sensor_noise=s_noise, randomize_reset=False)
    obs, _ = env.reset(seed=seed)

    h_cur = brain.init_hidden(1, device)
    prev_act = torch.zeros((1, ck["act_dim"]), dtype=torch.float32, device=device)
    neut_t = torch.as_tensor(env._neutral_action[None], dtype=torch.float32, device=device)

    # Settle 11 neutral steps matching Node 0 warmup (`L_hist = 12`: step 0 prev_act=0, steps 1..11 prev_act=neutral)
    qpos_trace = [env.data.qpos.astype(np.float32).copy()]
    top_z_trace = [float(env.data.body(env._top_body_name).xpos[2])]
    for w_step in range(11):
        obs_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
        h_cur, z_cur = brain.step_belief(h_cur, obs_sym, prev_act)
        obs, _, _, _, info = env.step(env._neutral_action)
        prev_act = neut_t
        qpos_trace.append(info["qpos"].copy())
        top_z_trace.append(float(info["observer"]["top_z"]))

    hops_reached = 0
    max_obj_disp = 0.0
    zero_contact_ticks = 0
    start_xy = env.data.body(env._root_name).xpos[:2].copy()

    # Closed-loop waypoint queue with automatic HNSW re-localization & re-routing under noise!
    target_waypoints = [int(e["dst"]) for e in routine]
    active_queue = list(routine)
    wp_cursor = 0
    reroutes_used = 0

    while active_queue:
        e = active_queue.pop(0)
        dst_node = nodes[e["dst"]]
        dst_z = dst_node["z"].to(device).unsqueeze(0)
        dst_o = dst_node["obs_sym"].to(device).unsqueeze(0)
        dst_hold = dst_node["hold_act"].to(device).unsqueeze(0)
        has_dyn = e["via_dyn"] >= 0
        dyn_o = nodes[e["via_dyn"]]["obs_sym"].to(device).unsqueeze(0) if has_dyn else dst_o
        visited_dyn = not has_dyn

        if e["knots"] is None:
            max_t = max(18, int(e["horizon"]) + 10)
            sp_h = None
        else:
            max_t = int(e["horizon"]) + (18 if has_dyn else 14)
            sp_h = knots_to_horizon(e["knots"].unsqueeze(0).to(device), int(e["horizon"])).squeeze(0)

        reached_this = False
        obs_n_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
        for tau in range(max_t):
            obs_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
            h_cur, z_cur = brain.step_belief(h_cur, obs_sym, prev_act)

            fb = brain.stabilizer(z_cur, dst_z)
            tr, _ = brain.transit_actor(z_cur, dst_z)
            if sp_h is not None:
                if has_dyn and visited_dyn:
                    act_t = torch.clamp(0.55 * tr + 0.45 * (dst_hold + fb), -1.0, 1.0)
                elif tau < len(sp_h):
                    act_t = torch.clamp(sp_h[tau : tau + 1] + 0.6 * fb, -1.0, 1.0)
                else:
                    act_t = torch.clamp(dst_hold + 0.6 * fb, -1.0, 1.0)
            else:
                # Exact Stage-C shortcut verification controller law!
                d_q_now = float(brain.q_critic(z_cur, dst_z).item())
                if d_q_now <= r_cap * 1.6:
                    act_t = torch.clamp(dst_hold + fb, -1.0, 1.0)
                else:
                    act_t = tr

            cmd_np = act_t.squeeze(0).cpu().numpy()
            noisy_np = (
                np.clip(cmd_np + m_noise * rng.standard_normal(cmd_np.shape).astype(np.float32), -1.0, 1.0)
                if m_noise > 0.0
                else cmd_np
            )
            obs, _, _, _, info = env.step(noisy_np)
            prev_act = act_t  # Belief updates on commanded efference copy, matching GPU verification!

            qpos_trace.append(info["qpos"].copy())
            ob_i = info["observer"]
            top_z_trace.append(float(ob_i["top_z"]))
            max_obj_disp = max(max_obj_disp, float(ob_i.get("ext_obj_disp", 0.0)))
            if int(ob_i["active_contacts"]) == 0:
                zero_contact_ticks += 1

            obs_n_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
            if has_dyn and not visited_dyn:
                dd = float(brain.ego_obs_distance_matrix(obs_n_sym, dyn_o).item())
                if dd <= r_cap * 1.40:
                    visited_dyn = True

            d_hyb = float(brain.hybrid_sym_distance_matrix(z_cur, obs_n_sym, dst_z, dst_o, alpha_q=alpha_q).item())
            if visited_dyn and d_hyb <= r_cap * switch_radius_scale:
                reached_this = True
                # Damp velocity briefly inside destination funnel before launching next edge
                for _ in range(settle_steps):
                    o_s = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
                    h_cur, z_cur = brain.step_belief(h_cur, o_s, prev_act)
                    a_s = torch.clamp(dst_hold + brain.stabilizer(z_cur, dst_z), -1.0, 1.0)
                    c_s = a_s.squeeze(0).cpu().numpy()
                    n_s = (
                        np.clip(c_s + m_noise * rng.standard_normal(c_s.shape).astype(np.float32), -1.0, 1.0)
                        if m_noise > 0.0
                        else c_s
                    )
                    obs, _, _, _, info = env.step(n_s)
                    prev_act = a_s
                    qpos_trace.append(info["qpos"].copy())
                    top_z_trace.append(float(info["observer"]["top_z"]))
                    max_obj_disp = max(max_obj_disp, float(info["observer"].get("ext_obj_disp", 0.0)))
                break

        if not reached_this and visited_dyn:
            d_end = float(brain.hybrid_sym_distance_matrix(z_cur, obs_n_sym, dst_z, dst_o, alpha_q=alpha_q).item())
            if d_end <= r_cap * 1.55:
                reached_this = True

        if reached_this:
            if wp_cursor < len(target_waypoints) and int(e["dst"]) == target_waypoints[wp_cursor]:
                hops_reached += 1
                wp_cursor += 1
        else:
            # Closed-loop HNSW re-localization: find actual nearest funnel and re-route to target waypoint!
            if wp_cursor < len(target_waypoints) and reroutes_used < 6:
                reroutes_used += 1
                obs_n_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
                d_all = brain.hybrid_sym_distance_matrix(z_cur, obs_n_sym, f_z, f_o, alpha_q=alpha_q).squeeze(0)
                cur_fid = f_ids[int(torch.argmin(d_all).item())]
                desired_wp = target_waypoints[wp_cursor]
                if cur_fid == desired_wp:
                    hops_reached += 1
                    wp_cursor += 1
                    if wp_cursor < len(target_waypoints):
                        active_queue = route_hnsw_shortest_path(ck, cur_fid, target_waypoints[wp_cursor]) + [
                            rem_e for rem_e in routine[wp_cursor:]
                        ]
                else:
                    re_path = route_hnsw_shortest_path(ck, cur_fid, desired_wp)
                    if re_path:
                        active_queue = re_path + list(routine[wp_cursor + 1 :])
                    else:
                        wp_cursor += 1
                        if wp_cursor < len(target_waypoints):
                            nxt_p = route_hnsw_shortest_path(ck, cur_fid, target_waypoints[wp_cursor])
                            active_queue = nxt_p + list(routine[wp_cursor + 1 :])
                        else:
                            active_queue = []

    # Final active hub stabilization dwell!
    fin_id = hold_final_hub_id if hold_final_hub_id is not None else (routine[-1]["dst"] if routine else 0)
    fin_node = nodes[fin_id]
    fin_z = fin_node["z"].to(device).unsqueeze(0)
    fin_o = fin_node["obs_sym"].to(device).unsqueeze(0)
    fin_hold = fin_node["hold_act"].to(device).unsqueeze(0)
    dwell_in_basin = 0
    for _ in range(hold_steps):
        obs_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
        h_cur, z_cur = brain.step_belief(h_cur, obs_sym, prev_act)
        act_t = torch.clamp(fin_hold + brain.stabilizer(z_cur, fin_z), -1.0, 1.0)
        act_np = act_t.squeeze(0).cpu().numpy()
        if m_noise > 0.0:
            act_np = np.clip(act_np + m_noise * rng.standard_normal(act_np.shape).astype(np.float32), -1.0, 1.0)
        obs, _, _, _, info = env.step(act_np)
        prev_act = act_t
        qpos_trace.append(info["qpos"].copy())
        top_z_trace.append(float(info["observer"]["top_z"]))
        max_obj_disp = max(max_obj_disp, float(info["observer"].get("ext_obj_disp", 0.0)))
        obs_n_sym = symlog(torch.as_tensor(obs_rms.normalize(obs[None]), dtype=torch.float32, device=device))
        if float(brain.hybrid_sym_distance_matrix(z_cur, obs_n_sym, fin_z, fin_o, alpha_q=alpha_q).item()) <= r_cap * 1.35:
            dwell_in_basin += 1

    end_xy = env.data.body(env._root_name).xpos[:2].copy()
    env.close()

    return {
        "qpos_trace": np.stack(qpos_trace, axis=0),
        "top_z_trace": np.array(top_z_trace, dtype=np.float32),
        "hops_reached": hops_reached,
        "total_hops": len(routine),
        "peak_top_z": float(max(top_z_trace)),
        "final_top_z": float(np.mean(top_z_trace[-max(1, hold_steps // 2) :])),
        "dwell_hold_pct": 100.0 * dwell_in_basin / max(1, hold_steps),
        "net_xy_disp": float(np.linalg.norm(end_xy - start_xy)),
        "max_obj_disp": max_obj_disp,
        "zero_contact_ticks": zero_contact_ticks,
    }


def render_routine_filmstrip(robot: str, qpos_trace: np.ndarray, out_path: Path, n_frames: int = 6) -> None:
    env = BlindRobotEnv(robot=robot, max_steps=0, randomize_reset=False)
    m, d = env.model, env.data
    T = len(qpos_trace)
    hz = []
    for q in qpos_trace:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        hz.append(float(d.body(env._top_body_name).xpos[2]))
    pk = int(np.argmax(hz))
    grid = [int(round(i * (T - 1) / max(1, n_frames - 1))) for i in range(n_frames)]
    if pk not in grid:
        nearest_slot = int(np.argmin([abs(g - pk) for g in grid[1:-1]])) + 1
        grid[nearest_slot] = pk
    picks = sorted(grid)

    renderer = mujoco.Renderer(m, 260, 340)
    cam = mujoco.MjvCamera()
    cam.distance = 2.8 if robot in ("humanoid", "rover") else 2.2
    cam.elevation = -26.0 if robot in ("humanoid", "rover") else -22.0
    cam.azimuth = 125.0

    tiles = []
    for fi in picks:
        d.qpos[:] = qpos_trace[fi]
        mujoco.mj_forward(m, d)
        if robot in ("humanoid", "rover"):
            cam.lookat[:] = [0.0, 0.0, 0.18]
        else:
            cam.lookat[:] = d.body(env._root_name).xpos
            cam.lookat[2] = 0.24 if "humanoid" in robot else 0.16
        renderer.update_scene(d, cam)
        tiles.append(renderer.render())
    renderer.close()
    env.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out_path)
    print(f"Rendered {n_frames}-frame continuous closed-loop execution filmstrip to {out_path}")


def run_live_viewer(bundle: dict[str, Any], routine: list[dict[str, Any]], speed: float = 1.0) -> None:
    import mujoco.viewer

    ck = bundle["ckpt"]
    res = execute_routine_closed_loop(bundle, routine, hold_steps=60)
    q_seq = res["qpos_trace"]
    env = BlindRobotEnv(robot=ck["robot"], max_steps=0, randomize_reset=False)
    dt = (env.model.opt.timestep * env.frame_skip) / max(0.1, speed)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 2.8
        viewer.cam.elevation = -25.0
        viewer.cam.azimuth = 120.0
        while viewer.is_running():
            for q in q_seq:
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                env.data.qpos[:] = q
                mujoco.mj_forward(env.model, env.data)
                viewer.cam.lookat[0] = float(env.data.body(env._root_name).xpos[0])
                viewer.cam.lookat[1] = float(env.data.body(env._root_name).xpos[1])
                viewer.cam.lookat[2] = 0.20
                viewer.sync()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)


def main() -> None:
    p = argparse.ArgumentParser(description="Program 2: Trajectory & High-Virtuosity ('Fun') Routine Composer")
    p.add_argument("--atlas", type=str, required=True, help="Path to saved atlas.pt")
    p.add_argument("--mode", choices=["fun", "max-control", "transit"], default="fun")
    p.add_argument("--start", type=int, default=0, help="Start funnel node ID (default 0 = resting birth)")
    p.add_argument("--goal", type=int, default=None, help="Target node ID for --mode transit")
    p.add_argument("--steps", type=int, default=6, help="Number of chained skills for --mode fun")
    p.add_argument("--coarticulate", action="store_true", help="Sweep momentum-handoff radii for smoother flow")
    p.add_argument("--render-filmstrip", type=str, default=None, help="Optional PNG path to render execution")
    p.add_argument("--live", action="store_true", help="Replay composed noisy execution in 3D MuJoCo viewer")
    p.add_argument("--speed", type=float, default=1.0)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bundle = load_atlas_bundle(Path(args.atlas), device)
    ck = bundle["ckpt"]
    print_atlas_summary(ck)

    nodes = ck["nodes"]
    funnels = [n for n in nodes if n["kind"] == "funnel"]

    t0 = time.perf_counter()
    hold_hub_id: int | None = None
    if args.mode == "fun":
        routine = compose_fun_routine(bundle, start_node=args.start, num_skills=args.steps, device=device)
    elif args.mode == "max-control":
        top_hub = max(funnels, key=lambda n: n["empowerment"])
        hold_hub_id = int(top_hub["id"])
        routine = route_hnsw_shortest_path(ck, args.start, hold_hub_id)
    else:
        if args.goal is not None:
            goal_id = args.goal
        else:
            dist = np.asarray(ck["dist_matrix"], dtype=np.float32)
            reach = [n["id"] for n in funnels if dist[args.start, n["id"]] < 5e5]
            goal_id = max(reach, key=lambda nid: float(dist[args.start, nid])) if reach else 0
        hold_hub_id = int(goal_id)
        routine = route_hnsw_shortest_path(ck, args.start, hold_hub_id)
    plan_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\nComposed `{args.mode}` trajectory ({len(routine)} hops) in {plan_ms:.1f} ms:")
    cum_p = 1.0
    tot_virt = 0.0
    for idx, e in enumerate(routine, start=1):
        cum_p *= e["p_skill"]
        tot_virt += e["virtuosity"]
        dyn_str = f" [via dynamic landmark #{e['via_dyn']}]" if e["via_dyn"] >= 0 else ""
        ob_dst = nodes[e["dst"]].get("observer", {})
        print(
            f"  Hop {idx}: #{e['src']} -> #{e['dst']}{dyn_str} | "
            f"p_skill={e['p_skill']:.2f} (p_rand={e['p_rand']:.2f}, virt={e['virtuosity']:.2f} nats) | "
            f"dst_z={ob_dst.get('top_z', 0):.3f}m E={nodes[e['dst']].get('empowerment', 0):.1f}"
        )
    print(f"  Expected chain survival={100.0 * cum_p:.1f}% | Total Virtuosity={tot_virt:.2f} nats")

    if args.coarticulate and routine:
        best_res = None
        best_cfg = (1.25, 4)
        for sw, st_steps in ((0.90, 0), (1.15, 2), (1.25, 4), (1.50, 6)):
            r_try = execute_routine_closed_loop(
                bundle,
                routine,
                hold_final_hub_id=hold_hub_id,
                switch_radius_scale=sw,
                settle_steps=st_steps,
                device=device,
            )
            sc = r_try["hops_reached"] * 3.0 + 0.03 * r_try["dwell_hold_pct"] - 0.004 * len(r_try["qpos_trace"])
            if best_res is None or sc > (
                best_res["hops_reached"] * 3.0 + 0.03 * best_res["dwell_hold_pct"] - 0.004 * len(best_res["qpos_trace"])
            ):
                best_res = r_try
                best_cfg = (sw, st_steps)
        res = best_res
        print(
            f"  [Coarticulation sweep] Optimal momentum-handoff radius = {best_cfg[0]:.2f}x r_cap, "
            f"settle = {best_cfg[1]} steps"
        )
    else:
        res = execute_routine_closed_loop(bundle, routine, hold_final_hub_id=hold_hub_id, device=device)

    print(
        f"\nContinuous Forward Noisy Closed-Loop Verification (0 state-teleports, {len(res['qpos_trace'])} steps):\n"
        f"  hops_reached={res['hops_reached']}/{res['total_hops']} | peak_top_z={res['peak_top_z']:.3f}m | "
        f"final_dwell_z={res['final_top_z']:.3f}m (basin_hold={res['dwell_hold_pct']:.0f}%) | "
        f"net_xy={res['net_xy_disp']:.2f}m | obj_disp={res['max_obj_disp']:.2f}m | airborne_0c={res['zero_contact_ticks']} ticks"
    )

    if args.render_filmstrip:
        render_routine_filmstrip(ck["robot"], res["qpos_trace"], Path(args.render_filmstrip))

    if args.live:
        run_live_viewer(bundle, routine, speed=args.speed)


if __name__ == "__main__":
    main()
