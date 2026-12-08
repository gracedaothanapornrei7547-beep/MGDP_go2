"""Comprehensive Multi-Terrain & Speed Generalization Auditor for Unitree Go2 MGDP in MuJoCo.

Grades one unified TorchScript deploy policy across 4 Generalization Gates:
  G1: Full-speed 15cm 5-step Up-Stairs (0.15, 0.20, 0.40, 0.60, 0.80, 1.00 m/s)
  G2: Pure Blind-Fallback Up-Stairs (mem_tok forced to 0.0 every step; 0.30, 0.60, 0.80 m/s)
  G3: Dynamic & Multi-Terrain (Turning stairs, Mid-stairs dynamic speed switch, Down-Stairs, Discrete Boxes)
  G4: Wide-Speed Robocon Stepping Stones (0.10m & 0.50m pits across 0.30..0.90 m/s, zero floor touch)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

MGDP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MGDP_ROOT / "scripts"))

from deploy_mujoco import (  # noqa: E402
    ACTION_SCALE,
    DEFAULT_ANGLES,
    KD,
    KP,
    build_phase_vec,
    build_scene_model,
    gravity_from_quat_wxyz,
    infer_hist_len,
    infer_memory_dim,
    infer_obs_dim,
    normalize_depth,
    render_d435_depth_m,
)

LEG_NAMES = ("FL", "FR", "RL", "RR")


def _compute_stone_gate(policy: torch.jit.ScriptModule, mem_tok: torch.Tensor) -> float:
    if not hasattr(policy, "stone_gate"):
        return 0.0
    try:
        return float(torch.sigmoid(policy.stone_gate(mem_tok)).item())
    except Exception:
        return 0.0


def run_episode(
    policy: torch.jit.ScriptModule,
    mem_dim: int,
    obs_dim: int,
    scene: str,
    cmd_fn,
    init_xyz: tuple[float, float, float] | None = None,
    pit_depth: float = 0.10,
    foot_contact: str = "rigid",
    duration: float = 10.0,
    heading_hold: bool = False,
    blind: bool = False,
    early_stop_x: float | None = None,
    init_yaw_deg: float = 0.0,
    hist_len: int | None = None,
) -> dict:
    """Run one MuJoCo episode collecting body, independent 4-leg, saturation, and gate telemetry."""
    model, init_pos, surf_z = build_scene_model(scene, pit_depth=pit_depth, foot_contact=foot_contact)
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    pos0 = np.array(init_xyz, dtype=np.float64) if init_xyz is not None else init_pos.copy()
    yaw0 = math.radians(init_yaw_deg)
    data.qpos[0:3] = pos0
    data.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
    data.qpos[7:19] = DEFAULT_ANGLES
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=32, width=56)
    renderer.enable_depth_rendering()

    stone_gids: dict[int, int] = {}
    floor_gids: set[int] = set()
    if scene == "robocon_stones":
        stone_names = [
            "rc27_stone_0_0",
            "rc27_stone_1_0",
            "rc27_stone_0_1",
            "rc27_stone_1_1",
            "rc27_stone_0_2",
            "rc27_stone_1_2",
        ]
        stone_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n): i for i, n in enumerate(stone_names)}
        p0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rc27_plat_0")
        p1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rc27_plat_1")
        floor_gids = {i for i in range(model.ngeom) if model.geom_bodyid[i] == 0 and i not in stone_gids and i not in (p0, p1)}

    foot_gids = {l: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, l) for l in LEG_NAMES}
    foot_gid_to_leg = {gid: l for l, gid in foot_gids.items() if gid >= 0}
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    hip_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_hip") for l in LEG_NAMES}
    thigh_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh") for l in LEG_NAMES}
    calf_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_calf") for l in LEG_NAMES}

    stones_top: set[int] = set()
    floor_1foot_steps = 0
    floor_2foot_steps = 0
    reach_t: float | None = None
    top_reached = False
    top_t: float | None = None

    base_hit = hip_hit = thigh_hit = calf_hit = 0
    fell = False
    max_roll = max_pitch = max_yaw = 0.0
    vx_samples: list[float] = []
    gates: list[float] = []
    max_dy = 0.0

    leg_con_steps = {l: 0 for l in LEG_NAMES}
    leg_air_cur = {l: 0.0 for l in LEG_NAMES}
    leg_air_list: dict[str, list[float]] = {l: [] for l in LEG_NAMES}
    leg_prev_con = {l: True for l in LEG_NAMES}
    diag_steps = 0
    eval_steps = 0

    x_hist: deque[tuple[float, float]] = deque()
    stagnation_cur = 0.0
    max_stall = 0.0

    q_clip_tot = tau_sat_tot = dq_sat_tot = 0
    act_cnt = sub_cnt = 0
    max_dq_all = 0.0

    if hist_len is None:
        hist_len = infer_hist_len(policy)
    last_action = np.zeros(12, dtype=np.float32)
    hist_queue: deque[np.ndarray] = deque(maxlen=hist_len)
    gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
    mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)
    steps_run = 0

    try:
        init_norm = normalize_depth(render_d435_depth_m(renderer, data))
        depth_stack = np.stack([init_norm, init_norm], axis=0)
        total_steps = int(round(duration / 0.02))

        for pstep in range(total_steps):
            steps_run = pstep + 1
            t_s = pstep * 0.02
            w, x, y, z = data.qpos[3:7]
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            step_cmd = np.asarray(cmd_fn(t_s), dtype=np.float32).copy()
            if heading_hold:
                step_cmd[2] = float(np.clip(-0.5 * yaw, -0.60, 0.60))

            ang_vel = data.qvel[3:6].astype(np.float32) * 0.25
            gravity = gravity_from_quat_wxyz(data.qpos[3:7])
            q_rel = data.qpos[7:19].astype(np.float32) - DEFAULT_ANGLES
            dq_obs = data.qvel[6:18].astype(np.float32) * 0.05
            obs45 = np.concatenate([ang_vel, gravity, step_cmd, q_rel, dq_obs, last_action], axis=0)

            if not hist_queue:
                for _ in range(hist_len):
                    hist_queue.append(obs45.copy())
            else:
                hist_queue.append(obs45.copy())
            proprio_hist = np.concatenate(list(hist_queue), axis=0)
            obs_in = np.concatenate([obs45, build_phase_vec(pstep, step_cmd, q_rel)], axis=0) if obs_dim == 47 else obs45

            do_vis = (pstep % 5 == 0) and (not blind)
            if do_vis:
                d_norm = normalize_depth(render_d435_depth_m(renderer, data))
                depth_stack[0] = depth_stack[1]
                depth_stack[1] = d_norm
            upd = torch.ones((1, 1), dtype=torch.float32) if do_vis else torch.zeros((1, 1), dtype=torch.float32)
            if blind:
                gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
                mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)

            with torch.inference_mode():
                act_t, gru_hidden, mem_tok, _ = policy(
                    torch.from_numpy(obs_in).unsqueeze(0),
                    torch.from_numpy(proprio_hist).unsqueeze(0),
                    torch.from_numpy(depth_stack).unsqueeze(0),
                    gru_hidden,
                    mem_tok,
                    upd,
                )
                if blind:
                    gates.append(_compute_stone_gate(policy, torch.zeros((1, mem_dim), dtype=torch.float32)))
                else:
                    gates.append(_compute_stone_gate(policy, mem_tok))

            act = act_t[0].numpy().astype(np.float32)
            last_action = act
            q_target = DEFAULT_ANGLES + act * ACTION_SCALE

            if model.njnt >= 13:
                lim = model.jnt_limited[1:13].astype(bool)
                q_clip_tot += int(np.sum(lim & ((q_target < model.jnt_range[1:13, 0]) | (q_target > model.jnt_range[1:13, 1]))))
            act_cnt += 12

            step_con_legs: set[str] = set()
            step_flr_legs: set[str] = set()
            s_base = s_hip = s_thigh = s_calf = False

            for _ in range(10):
                q_cur = data.qpos[7:19].astype(np.float32)
                dq_cur = data.qvel[6:18].astype(np.float32)
                tau_raw = KP * (q_target - q_cur) - KD * dq_cur
                tau_sat_tot += int(np.sum(np.abs(tau_raw) >= 23.6))
                abs_dq = np.abs(dq_cur)
                dq_sat_tot += int(np.sum(abs_dq >= 20.0))
                max_dq_all = max(max_dq_all, float(np.max(abs_dq)))
                data.ctrl[0:12] = np.clip(tau_raw, -23.5, 23.5)
                mujoco.mj_step(model, data)

                for ci in range(data.ncon):
                    c = data.contact[ci]
                    g1, g2 = c.geom1, c.geom2
                    b1, b2 = model.geom_bodyid[g1], model.geom_bodyid[g2]
                    if b1 == 0 and b2 != 0:
                        eg, rg, rb, nz = g1, g2, b2, c.frame[2]
                    elif b2 == 0 and b1 != 0:
                        eg, rg, rb, nz = g2, g1, b1, -c.frame[2]
                    else:
                        continue
                    if rg in foot_gid_to_leg:
                        leg = foot_gid_to_leg[rg]
                        step_con_legs.add(leg)
                        if scene == "robocon_stones":
                            if eg in floor_gids:
                                step_flr_legs.add(leg)
                            elif eg in stone_gids and nz > 0.7 and c.pos[2] > surf_z - 0.015:
                                stones_top.add(stone_gids[eg])
                    elif rb == base_bid or rb in hip_bids or rb in thigh_bids or rb in calf_bids:
                        cf = np.zeros(6, dtype=np.float64)
                        mujoco.mj_contactForce(model, data, ci, cf)
                        if float(np.linalg.norm(cf[:3])) > 0.5:
                            if rb == base_bid:
                                s_base = True
                            elif rb in hip_bids:
                                s_hip = True
                            elif rb in thigh_bids:
                                s_thigh = True
                            elif rb in calf_bids:
                                s_calf = True

            sub_cnt += 120
            bx, by, bz = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
            if scene == "robocon_stones" and reach_t is None and bx >= 2.95:
                reach_t = round(t_s, 2)
            if scene == "stairs" and (not top_reached) and bx >= 3.20 and bz >= 0.95:
                top_reached = True
                top_t = round(t_s, 2)

            if pstep >= 25:
                eval_steps += 1
                vx_samples.append(float(data.qvel[0]))
                max_dy = max(max_dy, abs(by - float(pos0[1])))
                w, x, y, z = data.qpos[3:7]
                roll_d = abs(math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))))
                pitch_d = abs(math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))))
                yaw_d = abs(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
                max_roll = max(max_roll, roll_d)
                max_pitch = max(max_pitch, pitch_d)
                max_yaw = max(max_yaw, yaw_d)

                if scene == "robocon_stones":
                    if (bz - surf_z) < 0.14 or roll_d > 65.0 or pitch_d > 65.0:
                        fell = True
                    nf = len(step_flr_legs)
                    if nf >= 1:
                        floor_1foot_steps += 1
                    if nf >= 2:
                        floor_2foot_steps += 1
                else:
                    if bz < 0.14 or roll_d > 65.0 or pitch_d > 65.0:
                        fell = True

                if s_base:
                    base_hit += 1
                if s_hip:
                    hip_hit += 1
                if s_thigh:
                    thigh_hit += 1
                if s_calf:
                    calf_hit += 1

                c_fl, c_fr, c_rl, c_rr = ("FL" in step_con_legs), ("FR" in step_con_legs), ("RL" in step_con_legs), ("RR" in step_con_legs)
                if (c_fl and c_rr and not c_fr and not c_rl) or (c_fr and c_rl and not c_fl and not c_rr):
                    diag_steps += 1
                for l in LEG_NAMES:
                    in_c = l in step_con_legs
                    if in_c:
                        leg_con_steps[l] += 1
                    if not in_c:
                        leg_air_cur[l] += 0.02
                    elif not leg_prev_con[l] and leg_air_cur[l] >= 0.04:
                        leg_air_list[l].append(leg_air_cur[l])
                        leg_air_cur[l] = 0.0
                    else:
                        leg_air_cur[l] = 0.0
                    leg_prev_con[l] = in_c

            if scene == "stairs" and pstep >= 50 and (not top_reached) and float(step_cmd[0]) > 0.12:
                x_hist.append((t_s, bx))
                while x_hist and (t_s - x_hist[0][0]) > 1.0001:
                    x_hist.popleft()
                min_step_move = max(0.03, 0.25 * float(step_cmd[0]))
                if x_hist and (t_s - x_hist[0][0]) >= 0.98 and (bx - x_hist[0][1]) < min_step_move:
                    stagnation_cur += 0.02
                    max_stall = max(max_stall, stagnation_cur)
                else:
                    stagnation_cur = 0.0

            if early_stop_x is not None and bx >= early_stop_x:
                break
    finally:
        renderer.close()

    leg_summary = {
        l: {
            "duty": 100.0 * leg_con_steps[l] / max(1, eval_steps),
            "air": float(np.mean(leg_air_list[l])) if leg_air_list[l] else 0.0,
        }
        for l in LEG_NAMES
    }
    return {
        "dx": float(data.qpos[0] - pos0[0]),
        "dy": float(data.qpos[1] - pos0[1]),
        "final_x": float(data.qpos[0]),
        "final_z": float(data.qpos[2]),
        "rel_z": float(data.qpos[2]) - surf_z,
        "avg_vx": float(np.mean(vx_samples)) if vx_samples else 0.0,
        "dur": steps_run * 0.02,
        "max_dy": max_dy,
        "max_rpy": (max_roll, max_pitch, max_yaw),
        "fell": fell,
        "top_reached": top_reached,
        "top_t": top_t,
        "max_stall": max_stall,
        "hits": (base_hit, hip_hit, thigh_hit, calf_hit),
        "stones_top": len(stones_top),
        "reached": reach_t is not None,
        "reach_t": reach_t,
        "flr1": floor_1foot_steps,
        "flr2": floor_2foot_steps,
        "diag_pct": 100.0 * diag_steps / max(1, eval_steps),
        "legs": leg_summary,
        "q_clip": 100.0 * q_clip_tot / max(1, act_cnt),
        "tau_sat": 100.0 * tau_sat_tot / max(1, sub_cnt),
        "dq_sat": 100.0 * dq_sat_tot / max(1, sub_cnt),
        "max_dq": max_dq_all,
        "gate_max": float(np.max(gates)) if gates else 0.0,
        "gate_mean": float(np.mean(gates)) if gates else 0.0,
    }


def _fmt_legs(res: dict) -> str:
    return " ".join(f"{l}=({res['legs'][l]['duty']:.0f}%|{res['legs'][l]['air']:.2f}s)" for l in LEG_NAMES)


def _record(group: str, name: str, ok: bool, res: dict, detail: str, fails: list[str]) -> None:
    tag = "PASS" if ok else "FAIL"
    h = res["hits"]
    print(
        f"  [{tag}] {group}/{name}: dx={res['dx']:+.2f}m z={res['final_z']:.2f}m vx={res['avg_vx']:.2f} "
        f"rpy=({res['max_rpy'][0]:.1f},{res['max_rpy'][1]:.1f},{res['max_rpy'][2]:.1f}) "
        f"hits=({h[0]}/{h[1]}/{h[2]}/{h[3]}) gate=({res['gate_mean']:.2f}/{res['gate_max']:.2f}) "
        f"sat=({res['q_clip']:.2f}%/{res['tau_sat']:.2f}%/{res['dq_sat']:.2f}% dq={res['max_dq']:.1f}) | "
        f"{_fmt_legs(res)} | {detail}"
    )
    if not ok:
        fails.append(f"{group}/{name}: {detail}")


def main():
    parser = argparse.ArgumentParser(description="Quantitative Generalization Auditor in MuJoCo.")
    parser.add_argument("--policy", type=str, required=True)
    parser.add_argument("--foot_contact", type=str, default="rigid", choices=["rigid", "rubber"])
    parser.add_argument("--groups", type=str, nargs="+", default=["G1", "G2", "G3", "G4", "G5"])
    args = parser.parse_args()

    policy = torch.jit.load(args.policy, map_location="cpu").eval()
    mem_dim = infer_memory_dim(policy)
    obs_dim = infer_obs_dim(policy, mem_dim)
    hist_len = infer_hist_len(policy)
    has_gate = hasattr(policy, "stone_gate")
    groups = set(args.groups)
    fails: list[str] = []

    print("==========================================================================")
    print(f"GENERALIZATION AUDIT: {args.policy}")
    print(
        f"obs_dim={obs_dim}, hist_len={hist_len}, mem_dim={mem_dim}, has_gate={has_gate}, "
        f"foot_contact={args.foot_contact}, groups={sorted(groups)}"
    )
    print("==========================================================================")

    if "G1" in groups:
        print("\n--- G1: FULL-SPEED 15cm 5-STEP UP-STAIRS ---")
        for vx, dur in ((0.15, 22.0), (0.20, 18.0), (0.40, 14.0), (0.60, 10.0), (0.80, 10.0), (1.00, 10.0)):
            res = run_episode(
                policy, mem_dim, obs_dim, "stairs", lambda t, v=vx: [v, 0.0, 0.0],
                foot_contact=args.foot_contact, duration=dur, heading_hold=True, early_stop_x=6.0, hist_len=hist_len,
            )
            h = res["hits"]
            calf_ok = (h[3] <= 5) if abs(vx - 1.00) < 1e-6 else (h[3] == 0)
            ok = (
                (not res["fell"])
                and res["top_reached"]
                and res["max_stall"] < 2.0
                and h[0] == 0 and h[1] == 0 and h[2] == 0 and calf_ok
                and (not has_gate or res["gate_max"] < 0.25)
            )
            _record("G1", f"stairs_vx={vx:.2f}", ok, res, f"top={res['top_reached']}(t={res['top_t']}s) stall={res['max_stall']:.2f}s", fails)

    if "G2" in groups:
        print("\n--- G2: PURE BLIND-FALLBACK UP-STAIRS (mem_tok=0) ---")
        for vx, dur in ((0.30, 16.0), (0.60, 10.0), (0.80, 10.0), (1.00, 10.0)):
            res = run_episode(
                policy, mem_dim, obs_dim, "stairs", lambda t, v=vx: [v, 0.0, 0.0],
                foot_contact=args.foot_contact, duration=dur, heading_hold=True, blind=True, early_stop_x=6.0, hist_len=hist_len,
            )
            h = res["hits"]
            ok = (
                (not res["fell"])
                and res["top_reached"]
                and h[0] == 0 and h[1] == 0
                and (not has_gate or res["gate_max"] < 0.15)
            )
            _record("G2", f"blind_stairs_vx={vx:.2f}", ok, res, f"top={res['top_reached']}(t={res['top_t']}s)", fails)

    if "G3" in groups:
        print("\n--- G3: DYNAMIC & MULTI-TERRAIN MANEUVERS ---")
        for wz in (0.30, -0.30):
            res = run_episode(
                policy, mem_dim, obs_dim, "stairs", lambda t, w=wz: [0.50, 0.0, w],
                foot_contact=args.foot_contact, duration=7.0, heading_hold=False, hist_len=hist_len,
            )
            ok = (not res["fell"]) and res["hits"][0] == 0 and (not has_gate or res["gate_max"] < 0.25)
            _record("G3", f"turn_stairs_wz={wz:+.2f}", ok, res, "turning climb", fails)

        def dyn_cmd(t: float) -> list[float]:
            if t < 3.0:
                return [0.25, 0.0, 0.0]
            if t < 5.5:
                return [0.90, 0.0, 0.0]
            if t < 7.0:
                return [0.00, 0.0, 0.0]
            return [0.55, 0.0, 0.0]

        res = run_episode(
            policy, mem_dim, obs_dim, "stairs", dyn_cmd,
            foot_contact=args.foot_contact, duration=11.0, heading_hold=True, hist_len=hist_len,
        )
        ok = (not res["fell"]) and res["top_reached"] and res["hits"][0] == 0 and (not has_gate or res["gate_max"] < 0.25)
        _record("G3", "dynamic_speed_switch", ok, res, f"top={res['top_reached']}(t={res['top_t']}s)", fails)

        for vx, dur in ((0.25, 13.0), (0.50, 8.0), (0.75, 6.0)):
            res = run_episode(
                policy, mem_dim, obs_dim, "mixed", lambda t, v=vx: [v, 0.0, 0.0],
                init_xyz=(4.5, 0.0, 1.11), foot_contact=args.foot_contact, duration=dur, heading_hold=True, hist_len=hist_len,
            )
            ok = (not res["fell"]) and res["dx"] >= 2.60 and res["hits"][0] == 0 and (not has_gate or res["gate_max"] < 0.25)
            _record("G3", f"down_stairs_vx={vx:.2f}", ok, res, "req dx>=2.60m", fails)

        for vx, dur in ((0.20, 12.0), (0.50, 9.0), (0.80, 7.0)):
            res = run_episode(
                policy, mem_dim, obs_dim, "mixed", lambda t, v=vx: [v, 0.0, 0.0],
                init_xyz=(0.6, -3.4, 0.36), foot_contact=args.foot_contact, duration=dur, heading_hold=True, hist_len=hist_len,
            )
            req_dx = 0.75 * vx * dur
            ok = (not res["fell"]) and res["dx"] >= req_dx and res["hits"][0] == 0 and (not has_gate or res["gate_max"] < 0.25)
            _record("G3", f"boxes_vx={vx:.2f}", ok, res, f"req dx>={req_dx:.2f}m", fails)

    if "G4" in groups:
        print("\n--- G4: WIDE-SPEED ROBOCON STEPPING STONES ---")
        for pit in (0.10, 0.50):
            for vx, dur in ((0.30, 18.0), (0.45, 12.0), (0.65, 8.0), (0.85, 6.5), (0.90, 6.0)):
                res = run_episode(
                    policy, mem_dim, obs_dim, "robocon_stones", lambda t, v=vx: [v, 0.0, 0.0],
                    pit_depth=pit, foot_contact=args.foot_contact, duration=dur, heading_hold=True, early_stop_x=4.2, hist_len=hist_len,
                )
                h = res["hits"]
                ok = (
                    (res["stones_top"] == 6)
                    and res["reached"]
                    and res["flr1"] == 0 and res["flr2"] == 0
                    and h[0] == 0 and h[1] == 0 and h[2] == 0 and h[3] == 0
                    and (not res["fell"])
                    and (not has_gate or res["gate_mean"] > 0.85)
                )
                _record(
                    "G4",
                    f"stones_{pit:.2f}m_vx={vx:.2f}",
                    ok,
                    res,
                    f"top={res['stones_top']}/6 reach={res['reached']}(t={res['reach_t']}s) flr1={res['flr1']} flr2={res['flr2']}",
                    fails,
                )

    if "G5" in groups:
        print("\n--- G5: FAST STAIRS (1.20m/s, YAW+10d, UP->DN) & 10cm PLATFORM DROP-OFF ---")
        for fc_fast in ("rigid", "rubber"):
            res = run_episode(
                policy, mem_dim, obs_dim, "stairs", lambda t: [1.20, 0.0, 0.0],
                foot_contact=fc_fast, duration=5.5, heading_hold=True, early_stop_x=6.0, hist_len=hist_len,
            )
            h = res["hits"]
            ok = (not res["fell"]) and res["top_reached"] and h[0] == 0 and res["tau_sat"] <= 1.0
            _record(
                "G5",
                f"fast_stairs_1.20_{fc_fast}",
                ok,
                res,
                f"top={res['top_reached']}(t={res['top_t']}s) tau_sat={res['tau_sat']:.2f}%",
                fails,
            )

        for vx in (0.80, 1.00):
            res = run_episode(
                policy, mem_dim, obs_dim, "stairs", lambda t, v=vx: [v, 0.0, 0.0],
                foot_contact=args.foot_contact, duration=6.0, heading_hold=False, early_stop_x=6.0,
                init_yaw_deg=10.0, hist_len=hist_len,
            )
            h = res["hits"]
            ok = (not res["fell"]) and res["top_reached"] and h[0] == 0
            _record(
                "G5",
                f"stairs_yaw10_{vx:.2f}",
                ok,
                res,
                f"top={res['top_reached']}(t={res['top_t']}s) yaw0=+10d open-loop",
                fails,
            )

        res = run_episode(
            policy, mem_dim, obs_dim, "mixed", lambda t: [1.20, 0.0, 0.0],
            init_xyz=(-0.6, 0.0, 0.36), foot_contact=args.foot_contact, duration=9.0,
            heading_hold=True, early_stop_x=9.5, hist_len=hist_len,
        )
        ok = (not res["fell"]) and res["dx"] >= 7.5 and res["hits"][0] == 0
        _record("G5", "mixed_z2_updown_1.20", ok, res, "req dx>=7.50m (up->top->dn)", fails)

        for vx in (0.60, 0.80, 1.00, 1.20):
            res = run_episode(
                policy, mem_dim, obs_dim, "mixed", lambda t, v=vx: [v, 0.0, 0.0],
                init_xyz=(5.0, 3.2, 0.46), foot_contact=args.foot_contact, duration=4.5,
                heading_hold=True, hist_len=hist_len,
            )
            ok = (
                (not res["fell"])
                and res["final_x"] >= 7.20
                and res["hits"][0] == 0
                and res["max_rpy"][0] <= 15.0
                and res["max_rpy"][1] <= 20.0
            )
            _record(
                "G5",
                f"plat10_dropoff_vx={vx:.2f}",
                ok,
                res,
                f"final_x={res['final_x']:.2f}m (req >=7.20m, rpy<=15/20)",
                fails,
            )

    print("\n==========================================================================")
    if not fails:
        print("OVERALL GENERALIZATION VERDICT: ALL PASS (0 FAIL)")
    else:
        print(f"OVERALL GENERALIZATION VERDICT: FAIL ({len(fails)} failed checks)")
        for f in fails:
            print(f"  * {f}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
