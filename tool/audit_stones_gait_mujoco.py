"""Stepping-Stone Gait Integrity & Robocon Compliance Auditor for Unitree Go2 MGDP in MuJoCo."""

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


def _check(name: str, ok: bool, detail: str, fails: list[str]) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"    [{tag}] {name}: {detail}")
    if not ok:
        fails.append(f"{name} ({detail})")


def run_stone_gait_case(
    policy: torch.jit.ScriptModule,
    mem_dim: int,
    obs_dim: int,
    pit_depth: float,
    mirror_stones: bool = False,
    foot_contact: str = "rigid",
    cmd_vx: float = 0.65,
    duration: float = 7.0,
    hist_len: int | None = None,
) -> dict:
    """Run one MuJoCo Robocon stepping-stone episode and collect full body + 4-leg telemetry."""
    if hist_len is None:
        hist_len = infer_hist_len(policy)
    model, init_pos, surface_z = build_scene_model(
        "robocon_stones", pit_depth=pit_depth, foot_contact=foot_contact, mirror_stones=mirror_stones
    )
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    data.qpos[0:3] = init_pos
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:19] = DEFAULT_ANGLES
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=32, width=56)
    renderer.enable_depth_rendering()

    stone_names = [
        "rc27_stone_0_0",
        "rc27_stone_1_0",
        "rc27_stone_0_1",
        "rc27_stone_1_1",
        "rc27_stone_0_2",
        "rc27_stone_1_2",
    ]
    stone_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n): i for i, n in enumerate(stone_names)}
    plat0_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rc27_plat_0")
    plat1_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rc27_plat_1")
    floor_gids = {
        i for i in range(model.ngeom) if model.geom_bodyid[i] == 0 and i not in stone_gids and i not in (plat0_gid, plat1_gid)
    }

    foot_gids = {l: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, l) for l in LEG_NAMES}
    foot_gid_to_leg = {gid: l for l, gid in foot_gids.items() if gid >= 0}
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    hip_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_hip") for l in LEG_NAMES}
    thigh_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh") for l in LEG_NAMES}
    calf_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_calf") for l in LEG_NAMES}

    stones_top: set[int] = set()
    floor_1foot_steps = 0
    floor_2foot_steps = 0
    leg_floor_steps = {l: 0 for l in LEG_NAMES}
    base_hit_steps = hip_hit_steps = thigh_hit_steps = calf_hit_steps = 0
    reach_t: float | None = None
    fell = False

    q_clip_total = tau_sat_total = dq_sat_total = 0
    act_step_cnt = sub_step_cnt = 0
    max_dq_all = 0.0

    last_action = np.zeros(12, dtype=np.float32)
    hist_queue: deque[np.ndarray] = deque(maxlen=hist_len)
    gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
    mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)
    rows: list[dict] = []

    try:
        init_norm = normalize_depth(render_d435_depth_m(renderer, data))
        depth_stack = np.stack([init_norm, init_norm], axis=0)
        total_steps = int(round(duration / 0.02))

        for pstep in range(total_steps):
            w, x, y, z = data.qpos[3:7]
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            step_cmd = np.array([cmd_vx, 0.0, float(np.clip(-0.5 * yaw, -0.60, 0.60))], dtype=np.float32)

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

            do_vis = pstep % 5 == 0
            if do_vis:
                d_norm = normalize_depth(render_d435_depth_m(renderer, data))
                depth_stack[0] = depth_stack[1]
                depth_stack[1] = d_norm
            upd = torch.ones((1, 1), dtype=torch.float32) if do_vis else torch.zeros((1, 1), dtype=torch.float32)

            with torch.inference_mode():
                act_t, gru_hidden, mem_tok, _ = policy(
                    torch.from_numpy(obs_in).unsqueeze(0),
                    torch.from_numpy(proprio_hist).unsqueeze(0),
                    torch.from_numpy(depth_stack).unsqueeze(0),
                    gru_hidden,
                    mem_tok,
                    upd,
                )
            act = act_t[0].numpy().astype(np.float32)
            da_mean = float(np.abs(act - last_action).mean())
            last_action = act
            q_target = DEFAULT_ANGLES + act * ACTION_SCALE

            q_clip_step = 0
            if model.njnt >= 13:
                lim = model.jnt_limited[1:13].astype(bool)
                q_clip_step = int(np.sum(lim & ((q_target < model.jnt_range[1:13, 0]) | (q_target > model.jnt_range[1:13, 1]))))
                q_clip_total += q_clip_step
            act_step_cnt += 12

            step_contact_legs: set[str] = set()
            step_floor_legs: set[str] = set()
            step_base_hit = step_hip_hit = step_thigh_hit = step_calf_hit = False
            step_tau_sat = step_dq_sat = 0
            step_dq_max = 0.0

            for _ in range(10):
                q_cur = data.qpos[7:19].astype(np.float32)
                dq_cur = data.qvel[6:18].astype(np.float32)
                tau_raw = KP * (q_target - q_cur) - KD * dq_cur
                step_tau_sat += int(np.sum(np.abs(tau_raw) >= 23.6))
                abs_dq = np.abs(dq_cur)
                step_dq_sat += int(np.sum(abs_dq >= 20.0))
                step_dq_max = max(step_dq_max, float(np.max(abs_dq)))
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
                        step_contact_legs.add(leg)
                        if eg in floor_gids:
                            step_floor_legs.add(leg)
                        elif eg in stone_gids and nz > 0.7 and c.pos[2] > surface_z - 0.015:
                            stones_top.add(stone_gids[eg])
                    elif rb == base_bid or rb in hip_bids or rb in thigh_bids or rb in calf_bids:
                        cf = np.zeros(6, dtype=np.float64)
                        mujoco.mj_contactForce(model, data, ci, cf)
                        if float(np.linalg.norm(cf[:3])) > 0.5:
                            if rb == base_bid:
                                step_base_hit = True
                            elif rb in hip_bids:
                                step_hip_hit = True
                            elif rb in thigh_bids:
                                step_thigh_hit = True
                            elif rb in calf_bids:
                                step_calf_hit = True

            tau_sat_total += step_tau_sat
            dq_sat_total += step_dq_sat
            sub_step_cnt += 120
            max_dq_all = max(max_dq_all, step_dq_max)

            bx = float(data.qpos[0])
            if reach_t is None and bx >= 2.95:
                reach_t = round(pstep * 0.02, 2)

            w, x, y, z = data.qpos[3:7]
            roll_d = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
            pitch_d = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
            wy_d = math.degrees(float(data.qvel[4]))
            rel_z = float(data.qpos[2]) - surface_z

            if pstep >= 25:
                if rel_z < 0.14 or abs(roll_d) > 60.0 or abs(pitch_d) > 60.0:
                    fell = True
                nf = len(step_floor_legs)
                if nf >= 1:
                    floor_1foot_steps += 1
                if nf >= 2:
                    floor_2foot_steps += 1
                for lg in step_floor_legs:
                    leg_floor_steps[lg] += 1
                if step_base_hit:
                    base_hit_steps += 1
                if step_hip_hit:
                    hip_hit_steps += 1
                if step_thigh_hit:
                    thigh_hit_steps += 1
                if step_calf_hit:
                    calf_hit_steps += 1

            rot_mat = np.zeros(9)
            mujoco.mju_quat2Mat(rot_mat, data.qpos[3:7])
            R = rot_mat.reshape(3, 3)
            base_pos = data.qpos[0:3].copy()
            foot_w = {l: data.geom_xpos[foot_gids[l]].copy() for l in LEG_NAMES}
            foot_b = {l: R.T @ (foot_w[l] - base_pos) for l in LEG_NAMES}

            rows.append(
                {
                    "x": bx,
                    "rel_z": rel_z,
                    "roll": roll_d,
                    "pitch": pitch_d,
                    "wy": wy_d,
                    "vx": float(data.qvel[0]),
                    "q": data.qpos[7:19].astype(np.float32).copy(),
                    "da": da_mean,
                    "dq_max": step_dq_max,
                    "tau_sat": step_tau_sat,
                    "q_clip": q_clip_step,
                    "dq_sat": step_dq_sat,
                    "c": [1 if l in step_contact_legs else 0 for l in LEG_NAMES],
                    "foot_w": foot_w,
                    "foot_b": foot_b,
                }
            )
    finally:
        renderer.close()

    reached = reach_t is not None
    robocon_pass = (
        (len(stones_top) == 6)
        and reached
        and (floor_2foot_steps == 0)
        and (base_hit_steps == 0)
        and (hip_hit_steps == 0)
        and (thigh_hit_steps == 0)
        and (calf_hit_steps == 0)
        and (not fell)
    )
    zero_floor_pass = robocon_pass and (floor_1foot_steps == 0)

    stone_rows = [r for r in rows if 0.60 <= r["x"] <= 2.95]
    end_rows = [r for r in rows if r["x"] >= 3.20]

    def _summarize(seg: list[dict]) -> dict | None:
        if not seg:
            return None
        q_arr = np.array([r["q"] for r in seg])
        c_arr = np.array([r["c"] for r in seg])
        rel_z = np.array([r["rel_z"] for r in seg])
        pitch = np.array([r["pitch"] for r in seg])
        roll = np.array([r["roll"] for r in seg])
        wy = np.array([r["wy"] for r in seg])
        da = np.array([r["da"] for r in seg])
        wf = np.array([r["foot_b"]["FL"][1] - r["foot_b"]["FR"][1] for r in seg])
        wr = np.array([r["foot_b"]["RL"][1] - r["foot_b"]["RR"][1] for r in seg])
        gap_l = np.array([r["foot_b"]["FL"][0] - r["foot_b"]["RL"][0] for r in seg])
        gap_r = np.array([r["foot_b"]["FR"][0] - r["foot_b"]["RR"][0] for r in seg])
        dist3d_l = np.array([np.linalg.norm(r["foot_w"]["FL"] - r["foot_w"]["RL"]) for r in seg])
        dist3d_r = np.array([np.linalg.norm(r["foot_w"]["FR"] - r["foot_w"]["RR"]) for r in seg])
        n_c = c_arr.sum(axis=1)
        d1 = float(((c_arr[:, 0] == 1) & (c_arr[:, 3] == 1) & (c_arr[:, 1] == 0) & (c_arr[:, 2] == 0)).mean() * 100.0)
        d2 = float(((c_arr[:, 1] == 1) & (c_arr[:, 2] == 1) & (c_arr[:, 0] == 0) & (c_arr[:, 3] == 0)).mean() * 100.0)
        c3 = float((n_c == 3).mean() * 100.0)
        c4 = float((n_c == 4).mean() * 100.0)
        legs = {}
        for i, l in enumerate(LEG_NAMES):
            fz_rel = np.array([r["foot_w"][l][2] - surface_z for r in seg])
            legs[l] = {
                "duty": float(c_arr[:, i].mean() * 100.0),
                "hip_abs_mean": float(np.abs(q_arr[:, i * 3]).mean()),
                "hip_abs_max": float(np.abs(q_arr[:, i * 3]).max()),
                "thigh_min": float(q_arr[:, i * 3 + 1].min()),
                "calf_min": float(q_arr[:, i * 3 + 2].min()),
                "fz_rel_max": float(fz_rel.max()),
            }
        return {
            "n": len(seg),
            "rel_z_mean": float(rel_z.mean()),
            "rel_z_min": float(rel_z.min()),
            "pitch_mean": float(pitch.mean()),
            "pitch_abs_max": float(np.abs(pitch).max()),
            "roll_abs_max": float(np.abs(roll).max()),
            "wy_rms": float(np.sqrt(np.mean(wy**2))),
            "wf_mean": float(wf.mean()),
            "wr_mean": float(wr.mean()),
            "wr_max": float(wr.max()),
            "gap_l_min": float(gap_l.min()),
            "gap_r_min": float(gap_r.min()),
            "dist3d_l_min": float(dist3d_l.min()),
            "dist3d_r_min": float(dist3d_r.min()),
            "d1": d1,
            "d2": d2,
            "trot_sum": d1 + d2,
            "c3": c3,
            "c4": c4,
            "da_mean": float(da.mean()),
            "dq_max": float(max(r["dq_max"] for r in seg)),
            "tau_sat_pct": float(100.0 * sum(r["tau_sat"] for r in seg) / (len(seg) * 120)),
            "q_clip_pct": float(100.0 * sum(r["q_clip"] for r in seg) / (len(seg) * 12)),
            "dq_sat_pct": float(100.0 * sum(r["dq_sat"] for r in seg) / (len(seg) * 120)),
            "legs": legs,
        }

    return {
        "pit_depth": pit_depth,
        "mirror": mirror_stones,
        "stones_top": sorted(stones_top),
        "reached": reached,
        "reach_t": reach_t,
        "flr1": floor_1foot_steps,
        "flr2": floor_2foot_steps,
        "leg_flr": leg_floor_steps,
        "hits": (base_hit_steps, hip_hit_steps, thigh_hit_steps, calf_hit_steps),
        "fell": fell,
        "robocon_pass": robocon_pass,
        "zero_floor": zero_floor_pass,
        "q_clip_pct": float(100.0 * q_clip_total / max(1, act_step_cnt)),
        "tau_sat_pct": float(100.0 * tau_sat_total / max(1, sub_step_cnt)),
        "dq_sat_pct": float(100.0 * dq_sat_total / max(1, sub_step_cnt)),
        "max_dq": max_dq_all,
        "stone": _summarize(stone_rows),
        "end": _summarize(end_rows),
    }


def grade_stone_gait(res: dict) -> list[str]:
    """Print full telemetry and grade both Stone Crossing and Landing Platform windows."""
    fails: list[str] = []
    hits = res["hits"]
    leg_flr_str = "/".join(str(res["leg_flr"][l]) for l in LEG_NAMES)
    print(
        f"  ROBOCON: stones={len(res['stones_top'])}/6 reached={res['reached']}(t={res['reach_t']}s) "
        f"flr1={res['flr1']} flr2={res['flr2']} leg_flr=({leg_flr_str}) "
        f"hits=({hits[0]}/{hits[1]}/{hits[2]}/{hits[3]}) fell={res['fell']} "
        f"| q_clip={res['q_clip_pct']:.2f}% tau_sat={res['tau_sat_pct']:.2f}% dq_sat={res['dq_sat_pct']:.2f}% max_|dq|={res['max_dq']:.1f}"
    )
    _check(
        "robocon_zero_floor",
        res["robocon_pass"] and res["zero_floor"],
        f"ROBOCON_PASS={res['robocon_pass']} ZERO_FLOOR={res['zero_floor']}",
        fails,
    )

    st = res["stone"]
    if st is None or st["n"] < 20:
        _check("stone_window_valid", False, f"insufficient stone steps={0 if st is None else st['n']}", fails)
    else:
        print(
            f"  STONE BODY (N={st['n']}): rel_z={st['rel_z_mean']:.3f}m(min={st['rel_z_min']:.3f}) "
            f"pitch={st['pitch_mean']:+.1f}°(max|p|={st['pitch_abs_max']:.1f}°) roll_max={st['roll_abs_max']:.1f}° "
            f"wy_rms={st['wy_rms']:.1f}°/s | W_F={st['wf_mean']:.3f}m W_R={st['wr_mean']:.3f}m(max={st['wr_max']:.3f})"
        )
        print(
            f"  STONE GAIT: diag=({st['d1']:.1f}%/{st['d2']:.1f}% sum={st['trot_sum']:.1f}%) "
            f"3leg={st['c3']:.1f}% 4leg={st['c4']:.1f}% | L/R_fx-rx_min=({st['gap_l_min']:.3f},{st['gap_r_min']:.3f})m "
            f"3D=({st['dist3d_l_min']:.3f},{st['dist3d_r_min']:.3f})m "
            f"| |da|={st['da_mean']:.3f} max_|dq|={st['dq_max']:.1f} tau_sat={st['tau_sat_pct']:.2f}% q_clip={st['q_clip_pct']:.2f}%"
        )
        print(
            "  STONE LEGS (duty | hip_abs mean/max | thigh_min | calf_min | fz_rel_max): "
            + " ; ".join(
                f"{l}=({st['legs'][l]['duty']:.1f}% | {st['legs'][l]['hip_abs_mean']:.2f}/{st['legs'][l]['hip_abs_max']:.2f} "
                f"| {st['legs'][l]['thigh_min']:+.2f} | {st['legs'][l]['calf_min']:+.2f} | {st['legs'][l]['fz_rel_max']:.3f}m)"
                for l in LEG_NAMES
            )
        )
        _check("rel_z_mean", 0.300 <= st["rel_z_mean"] <= 0.345, f"{st['rel_z_mean']:.3f}m (req [0.300,0.345])", fails)
        _check("rel_z_min", st["rel_z_min"] >= 0.275, f"{st['rel_z_min']:.3f}m (req >=0.275)", fails)
        _check("pitch_mean", abs(st["pitch_mean"]) <= 3.5, f"{st['pitch_mean']:+.1f}° (req |.|<=3.5°)", fails)
        _check("pitch_max", st["pitch_abs_max"] <= 7.5, f"{st['pitch_abs_max']:.1f}° (req <=7.5°)", fails)
        _check("roll_max", st["roll_abs_max"] <= 4.5, f"{st['roll_abs_max']:.1f}° (req <=4.5°)", fails)
        _check("wy_rms", st["wy_rms"] <= 18.0, f"{st['wy_rms']:.1f}°/s (req <=18.0)", fails)
        _check("track_width_F", 0.27 <= st["wf_mean"] <= 0.39, f"W_F={st['wf_mean']:.3f}m (req [0.27,0.39])", fails)
        _check(
            "track_width_R",
            (0.27 <= st["wr_mean"] <= 0.39) and (st["wr_max"] <= 0.42),
            f"W_R={st['wr_mean']:.3f}m max={st['wr_max']:.3f}m (req mean [0.27,0.39], max<=0.42)",
            fails,
        )
        hip_m = {l: st["legs"][l]["hip_abs_mean"] for l in LEG_NAMES}
        hip_x = {l: st["legs"][l]["hip_abs_max"] for l in LEG_NAMES}
        _check(
            "hip_abs_mean",
            all(v <= 0.24 for v in hip_m.values()),
            ", ".join(f"{l}={hip_m[l]:.2f}" for l in LEG_NAMES) + " (req <=0.24)",
            fails,
        )
        _check(
            "hip_abs_max",
            all(v <= 0.36 for v in hip_x.values()),
            ", ".join(f"{l}={hip_x[l]:.2f}" for l in LEG_NAMES) + " (req <=0.36)",
            fails,
        )
        calf_m = {l: st["legs"][l]["calf_min"] for l in LEG_NAMES}
        _check(
            "calf_min",
            all(v >= -2.42 for v in calf_m.values()),
            ", ".join(f"{l}={calf_m[l]:+.2f}" for l in LEG_NAMES) + " (req >=-2.42)",
            fails,
        )
        _check(
            "rear_thigh_min",
            st["legs"]["RL"]["thigh_min"] >= 0.15 and st["legs"]["RR"]["thigh_min"] >= 0.15,
            f"RL={st['legs']['RL']['thigh_min']:+.2f}, RR={st['legs']['RR']['thigh_min']:+.2f} (req >=+0.15)",
            fails,
        )
        _check(
            "front_rear_gap",
            st["gap_l_min"] >= 0.015
            and st["gap_r_min"] >= 0.015
            and st["dist3d_l_min"] >= 0.045
            and st["dist3d_r_min"] >= 0.045,
            f"L={st['gap_l_min']:.3f}m(3D={st['dist3d_l_min']:.3f}m) "
            f"R={st['gap_r_min']:.3f}m(3D={st['dist3d_r_min']:.3f}m) (req gap>=0.015, 3D>=0.045)",
            fails,
        )
        fz_x = {l: st["legs"][l]["fz_rel_max"] for l in LEG_NAMES}
        _check(
            "foot_clear_max",
            all(v <= 0.20 for v in fz_x.values()),
            ", ".join(f"{l}={fz_x[l]:.3f}" for l in LEG_NAMES) + " (req <=0.20m)",
            fails,
        )
        _check(
            "trot_diag_sum",
            st["trot_sum"] >= 65.0 and abs(st["d1"] - st["d2"]) <= 12.0,
            f"sum={st['trot_sum']:.1f}% (d1={st['d1']:.1f}%, d2={st['d2']:.1f}%, req sum>=65%, |d1-d2|<=12%)",
            fails,
        )
        _check(
            "drag_3leg",
            st["c3"] <= 25.0 and st["c4"] <= 18.0,
            f"3leg={st['c3']:.1f}% 4leg={st['c4']:.1f}% (req <=25% / <=18%)",
            fails,
        )
        duties = {l: st["legs"][l]["duty"] for l in LEG_NAMES}
        _check(
            "duty_4leg",
            all(46.0 <= v <= 63.0 for v in duties.values()),
            ", ".join(f"{l}={duties[l]:.1f}%" for l in LEG_NAMES) + " (req [46,63]%)",
            fails,
        )
        _check(
            "smoothness",
            st["da_mean"] <= 0.24 and st["dq_max"] <= 16.5 and st["tau_sat_pct"] <= 1.0,
            f"|da|={st['da_mean']:.3f}(<=0.24) max_|dq|={st['dq_max']:.1f}(<=16.5) tau_sat={st['tau_sat_pct']:.2f}%(<=1.0%)",
            fails,
        )

    ed = res["end"]
    if ed is None or ed["n"] < 20:
        _check("end_window_valid", False, f"insufficient end platform steps={0 if ed is None else ed['n']}", fails)
    else:
        end_hm = {l: ed["legs"][l]["hip_abs_max"] for l in LEG_NAMES}
        end_hip_str = ", ".join(f"{l}={end_hm[l]:.2f}" for l in LEG_NAMES)
        print(
            f"  END PLAT (N={ed['n']}): rel_z={ed['rel_z_mean']:.3f}m pitch={ed['pitch_mean']:+.1f}° "
            f"trot=({ed['d1']:.1f}%/{ed['d2']:.1f}% sum={ed['trot_sum']:.1f}%) "
            f"hip_max=({end_hip_str})"
        )
        _check("end_rel_z_mean", ed["rel_z_mean"] >= 0.305, f"{ed['rel_z_mean']:.3f}m (req >=0.305)", fails)
        _check("end_pitch_mean", abs(ed["pitch_mean"]) <= 2.5, f"{ed['pitch_mean']:+.1f}° (req |.|<=2.5°)", fails)
        _check("end_trot_sum", ed["trot_sum"] >= 65.0, f"{ed['trot_sum']:.1f}% (req >=65%)", fails)
        _check(
            "end_hip_max",
            all(v <= 0.25 for v in end_hm.values()),
            end_hip_str + " (req <=0.25)",
            fails,
        )

    return fails


def main():
    parser = argparse.ArgumentParser(description="Stepping-Stone Gait Integrity Auditor in MuJoCo.")
    parser.add_argument("--policy", type=str, required=True)
    parser.add_argument("--pit_depths", type=float, nargs="+", default=[0.10, 0.50])
    parser.add_argument("--mirror", action="store_true", help="Also evaluate --mirror_stones for each pit depth.")
    parser.add_argument("--foot_contact", type=str, default="rigid", choices=["rigid", "rubber", "xml"])
    parser.add_argument("--cmd_vx", type=float, default=0.65)
    parser.add_argument("--duration", type=float, default=7.0)
    args = parser.parse_args()

    policy = torch.jit.load(args.policy, map_location="cpu").eval()
    mem_dim = infer_memory_dim(policy)
    obs_dim = infer_obs_dim(policy, mem_dim)
    hist_len = infer_hist_len(policy)

    print("==========================================================================")
    print(f"STEPPING-STONE GAIT INTEGRITY AUDIT: {args.policy}")
    print(f"obs_dim={obs_dim}, hist_len={hist_len}, mem_dim={mem_dim}, foot_contact={args.foot_contact}, cmd_vx={args.cmd_vx:.2f}")
    print("==========================================================================")

    mirror_opts = (False, True) if args.mirror else (False,)
    all_fails: dict[str, list[str]] = {}
    for pit in args.pit_depths:
        for mir in mirror_opts:
            tag = f"pit={pit:.2f}m_mirror={mir}"
            print(f"\n--- CASE: {tag} ---")
            res = run_stone_gait_case(
                policy,
                mem_dim,
                obs_dim,
                pit_depth=pit,
                mirror_stones=mir,
                foot_contact=args.foot_contact,
                cmd_vx=args.cmd_vx,
                duration=args.duration,
                hist_len=hist_len,
            )
            all_fails[tag] = grade_stone_gait(res)

    total_fail = sum(len(v) for v in all_fails.values())
    print("\n==========================================================================")
    if total_fail == 0:
        print("OVERALL STONE GAIT VERDICT: ALL PASS (0 FAIL)")
    else:
        print(f"OVERALL STONE GAIT VERDICT: FAIL ({total_fail} failed checks)")
        for k, flist in all_fails.items():
            if flist:
                print(f"  * {k}: {len(flist)} FAIL -> " + " ; ".join(flist))
    print("==========================================================================")


if __name__ == "__main__":
    main()
