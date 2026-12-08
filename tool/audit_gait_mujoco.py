"""Per-leg 4-foot + Body MuJoCo Gate Auditor for Unitree Go2 MGDP (rl-locomotion v2.2)."""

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


def _init_flat_sim(foot_contact: str):
    model, init_pos, _ = build_scene_model("flat", foot_contact=foot_contact)
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    data.qpos[0:3] = init_pos
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:19] = DEFAULT_ANGLES
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=32, width=56)
    renderer.enable_depth_rendering()
    init_norm = normalize_depth(render_d435_depth_m(renderer, data))
    depth_stack = np.stack([init_norm, init_norm], axis=0)
    return model, data, renderer, depth_stack


def _step_policy_physics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    depth_stack: np.ndarray,
    policy: torch.jit.ScriptModule,
    obs_dim: int,
    pstep: int,
    cmd: np.ndarray,
    last_action: np.ndarray,
    hist_queue: deque[np.ndarray],
    gru_hidden: torch.Tensor,
    mem_tok: torch.Tensor,
    cam_interval: int = 5,
    decimation: int = 10,
    foot_gid_to_leg: dict[int, str] | None = None,
    hist_len: int | None = None,
):
    if hist_len is None:
        hist_len = infer_hist_len(policy)
    ang_vel = data.qvel[3:6].astype(np.float32) * 0.25
    gravity = gravity_from_quat_wxyz(data.qpos[3:7])
    q_rel = data.qpos[7:19].astype(np.float32) - DEFAULT_ANGLES
    dq = data.qvel[6:18].astype(np.float32) * 0.05
    obs45 = np.concatenate([ang_vel, gravity, cmd, q_rel, dq, last_action], axis=0)
    if not hist_queue:
        for _ in range(hist_len):
            hist_queue.append(obs45.copy())
    else:
        hist_queue.append(obs45.copy())
    proprio_hist = np.concatenate(list(hist_queue), axis=0)
    obs = np.concatenate([obs45, build_phase_vec(pstep, cmd, q_rel=q_rel)], axis=0) if obs_dim == 47 else obs45

    do_vis = (pstep % cam_interval == 0)
    if do_vis:
        d_norm = normalize_depth(render_d435_depth_m(renderer, data))
        depth_stack[0] = depth_stack[1]
        depth_stack[1] = d_norm
    upd = torch.ones((1, 1), dtype=torch.float32) if do_vis else torch.zeros((1, 1), dtype=torch.float32)

    with torch.inference_mode():
        act_t, gru_hidden, mem_tok, _ = policy(
            torch.from_numpy(obs).unsqueeze(0),
            torch.from_numpy(proprio_hist).unsqueeze(0),
            torch.from_numpy(depth_stack).unsqueeze(0),
            gru_hidden,
            mem_tok,
            upd,
        )
    prev_action = last_action.copy()
    last_action = act_t[0].numpy().astype(np.float32)
    q_target = DEFAULT_ANGLES + last_action * ACTION_SCALE

    q_clip_count = 0
    if model.njnt >= 13:
        lim = model.jnt_limited[1:13].astype(bool)
        q_clip_count = int(np.sum(lim & ((q_target < model.jnt_range[1:13, 0]) | (q_target > model.jnt_range[1:13, 1]))))

    sub_contacts: list[set[str]] = []
    step_taus = []
    tau_sat_count = 0
    dq_sat_count = 0
    dq_max = 0.0
    for _ in range(decimation):
        q_cur = data.qpos[7:19].astype(np.float32)
        dq_cur = data.qvel[6:18].astype(np.float32)
        tau_raw = KP * (q_target - q_cur) - KD * dq_cur
        tau_sat_count += int(np.sum(np.abs(tau_raw) >= 23.5))
        abs_dq = np.abs(dq_cur)
        dq_sat_count += int(np.sum(abs_dq >= 13.5))
        dq_max = max(dq_max, float(np.max(abs_dq)))
        tau = np.clip(tau_raw, -23.5, 23.5)
        data.ctrl[0:12] = tau
        step_taus.append(tau)
        mujoco.mj_step(model, data)
        if foot_gid_to_leg is not None:
            sc: set[str] = set()
            for ci in range(data.ncon):
                c = data.contact[ci]
                b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
                rg = c.geom2 if b1 == 0 else (c.geom1 if b2 == 0 else -1)
                if rg in foot_gid_to_leg:
                    sc.add(foot_gid_to_leg[rg])
            sub_contacts.append(sc)

    act_stats = (q_clip_count, tau_sat_count, dq_sat_count, dq_max)
    return prev_action, last_action, gru_hidden, mem_tok, sub_contacts, step_taus, act_stats


def run_flat_case(
    policy: torch.jit.ScriptModule,
    mem_dim: int,
    obs_dim: int = 45,
    cmd_vx: float = 0.0,
    cmd_vy: float = 0.0,
    cmd_wz: float = 0.0,
    duration: float = 6.0,
    warmup_s: float = 1.0,
    foot_contact: str = "rigid",
    hist_len: int | None = None,
) -> dict:
    model, data, renderer, depth_stack = _init_flat_sim(foot_contact)
    if hist_len is None:
        hist_len = infer_hist_len(policy)

    foot_gids = {l: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, l) for l in LEG_NAMES}
    foot_gid_to_leg = {gid: l for l, gid in foot_gids.items() if gid >= 0}
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

    cmd = np.array([cmd_vx, cmd_vy, cmd_wz], dtype=np.float32)
    last_action = np.zeros(12, dtype=np.float32)
    hist_queue: deque[np.ndarray] = deque(maxlen=hist_len)
    gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
    mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)

    total_steps = int(round((duration + warmup_s) / 0.02))
    warmup = int(round(warmup_s / 0.02))

    vx_list, vy_list, wz_list, z_list = [], [], [], []
    roll_abs, pitch_abs, pitch_signed, yaw_abs, wy_deg_list = [], [], [], [], []
    hip_asym_list, da_list, tau_sq_list = [], [], []
    q_hip_list, track_f_all, track_r_all, x_center_list = [], [], [], []
    stance_y = {l: [] for l in LEG_NAMES}
    q_clip_events = tau_sat_events = dq_sat_events = 0
    dq_max = 0.0
    diag1_steps = diag2_steps = all4_steps = eval_steps = eval_substeps = 0
    dt_sub = float(model.opt.timestep)
    contact_counts = {l: 0 for l in LEG_NAMES}
    air_timer = {l: 0.0 for l in LEG_NAMES}
    stance_timer = {l: 0.0 for l in LEG_NAMES}
    prev_c = {l: True for l in LEG_NAMES}
    air_durs = {l: [] for l in LEG_NAMES}
    stance_durs = {l: [] for l in LEG_NAMES}
    swing_z = {l: [] for l in LEG_NAMES}
    slide_v = {l: [] for l in LEG_NAMES}
    touchdown_count = {l: 0 for l in LEG_NAMES}
    fell = False
    x0, y0 = float(data.qpos[0]), float(data.qpos[1])
    xy_drift_max = 0.0

    for pstep in range(total_steps):
        prev_action, last_action, gru_hidden, mem_tok, sub_contacts, step_taus, act_stats = _step_policy_physics(
            model, data, renderer, depth_stack, policy, obs_dim, pstep, cmd,
            last_action, hist_queue, gru_hidden, mem_tok, foot_gid_to_leg=foot_gid_to_leg, hist_len=hist_len,
        )

        if pstep < warmup:
            for sc in sub_contacts:
                for l in LEG_NAMES:
                    in_c = l in sc
                    if in_c:
                        if not prev_c[l]:
                            air_timer[l] = 0.0
                        stance_timer[l] += dt_sub
                    else:
                        if prev_c[l]:
                            stance_timer[l] = 0.0
                        air_timer[l] += dt_sub
                    prev_c[l] = in_c

        if pstep == warmup:
            x0, y0 = float(data.qpos[0]), float(data.qpos[1])

        if pstep >= warmup:
            eval_steps += 1
            q_clip_events += act_stats[0]
            tau_sat_events += act_stats[1]
            dq_sat_events += act_stats[2]
            dq_max = max(dq_max, act_stats[3])
            # Body-frame linear velocity
            w, x, y, z = data.qpos[3:7]
            yaw_rad = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
            vx_b = cy * float(data.qvel[0]) + sy * float(data.qvel[1])
            vy_b = -sy * float(data.qvel[0]) + cy * float(data.qvel[1])
            vx_list.append(vx_b)
            vy_list.append(vy_b)
            wz_list.append(float(data.qvel[5]))
            z_list.append(float(data.qpos[2]))

            roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
            yaw_deg = math.degrees(yaw_rad)
            roll_abs.append(abs(roll))
            pitch_abs.append(abs(pitch))
            pitch_signed.append(pitch)
            yaw_abs.append(abs(yaw_deg))
            wy_deg_list.append(math.degrees(float(data.qvel[4])))
            xy_drift_max = max(xy_drift_max, math.hypot(float(data.qpos[0]) - x0, float(data.qpos[1]) - y0))
            if data.qpos[2] < 0.14 or abs(roll) > 65 or abs(pitch) > 65:
                fell = True

            q = data.qpos[7:19]
            q_hip_list.append(q[[0, 3, 6, 9]].copy())
            hip_asym_list.append(0.5 * (abs(q[0] + q[3]) + abs(q[6] + q[9])))
            da_list.append(float(np.mean(np.abs(last_action - prev_action))))
            tau_sq_list.append(float(np.mean(np.square(step_taus))))

            for sc in sub_contacts:
                eval_substeps += 1
                c_fl, c_fr, c_rl, c_rr = ("FL" in sc, "FR" in sc, "RL" in sc, "RR" in sc)
                if c_fl and c_rr and not c_fr and not c_rl:
                    diag1_steps += 1
                if c_fr and c_rl and not c_fl and not c_rr:
                    diag2_steps += 1
                if c_fl and c_fr and c_rl and c_rr:
                    all4_steps += 1

                for l in LEG_NAMES:
                    in_c = l in sc
                    if in_c:
                        contact_counts[l] += 1
                        if not prev_c[l]:
                            if air_timer[l] >= 0.04:
                                touchdown_count[l] += 1
                                air_durs[l].append(air_timer[l])
                            air_timer[l] = 0.0
                        stance_timer[l] += dt_sub
                    else:
                        if prev_c[l]:
                            if stance_timer[l] >= 0.04:
                                stance_durs[l].append(stance_timer[l])
                            stance_timer[l] = 0.0
                        air_timer[l] += dt_sub
                    prev_c[l] = in_c

            end_c = sub_contacts[-1] if sub_contacts else set()
            R_wb = data.xmat[base_bid].reshape(3, 3)
            bp = data.qpos[0:3]
            p_b = {l: R_wb.T @ (data.geom_xpos[foot_gids[l]] - bp) for l in LEG_NAMES}
            track_f_all.append(float(p_b["FL"][1] - p_b["FR"][1]))
            track_r_all.append(float(p_b["RL"][1] - p_b["RR"][1]))
            x_center_list.append(0.25 * sum(float(p_b[l][0]) for l in LEG_NAMES))

            for l in LEG_NAMES:
                gid = foot_gids[l]
                pos_z = float(data.geom_xpos[gid, 2]) - 0.022
                vel6 = np.zeros(6, dtype=np.float64)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, gid, vel6, 0)
                v_xy = math.hypot(vel6[3], vel6[4])

                if l in end_c:
                    slide_v[l].append(v_xy)
                    stance_y[l].append(float(p_b[l][1]))
                else:
                    swing_z[l].append(max(0.0, pos_z))

    renderer.close()
    eval_sec = eval_steps * 0.02
    vx_mean = float(np.mean(vx_list))
    vy_mean = float(np.mean(vy_list))
    wz_mean = float(np.mean(wz_list))
    v_norm = math.hypot(vx_mean, vy_mean)
    freqs = [touchdown_count[l] / max(eval_sec, 1e-6) for l in LEG_NAMES]
    mean_freq = float(np.mean(freqs))
    strides_cm = [(abs(vx_mean) / f * 100.0) if f > 0.2 else 0.0 for f in freqs]
    mean_stride_cm = (abs(vx_mean) / mean_freq * 100.0) if mean_freq > 0.2 else 0.0
    q_hip_mean = np.mean(q_hip_list, axis=0).tolist()
    hip_inward = [-q_hip_mean[0], +q_hip_mean[1], -q_hip_mean[2], +q_hip_mean[3]]
    track_w_f = (
        float(np.mean(stance_y["FL"]) - np.mean(stance_y["FR"]))
        if stance_y["FL"] and stance_y["FR"]
        else float(np.mean(track_f_all))
    )
    track_w_r = (
        float(np.mean(stance_y["RL"]) - np.mean(stance_y["RR"]))
        if stance_y["RL"] and stance_y["RR"]
        else float(np.mean(track_r_all))
    )
    x_center = float(np.mean(x_center_list))

    return {
        "cmd": (cmd_vx, cmd_vy, cmd_wz),
        "vx": vx_mean,
        "vy": vy_mean,
        "v_norm": v_norm,
        "wz": wz_mean,
        "dx": float(data.qpos[0]) - x0,
        "dy": float(data.qpos[1]) - y0,
        "xy_drift_max": xy_drift_max,
        "z_mean": float(np.mean(z_list)),
        "z_p2p": float(np.max(z_list) - np.min(z_list)),
        "roll_max": float(np.max(roll_abs)),
        "pitch_max": float(np.max(pitch_abs)),
        "pitch_mean": float(np.mean(pitch_signed)),
        "pitch_p2p": float(np.max(pitch_signed) - np.min(pitch_signed)),
        "wy_rms": math.sqrt(float(np.mean(np.square(wy_deg_list)))),
        "yaw_max": float(np.max(yaw_abs)),
        "d1_pct": 100.0 * diag1_steps / max(eval_substeps, 1),
        "d2_pct": 100.0 * diag2_steps / max(eval_substeps, 1),
        "all4_pct": 100.0 * all4_steps / max(eval_substeps, 1),
        "duty": [100.0 * contact_counts[l] / max(eval_substeps, 1) for l in LEG_NAMES],
        "air": [float(np.mean(air_durs[l])) if air_durs[l] else 0.0 for l in LEG_NAMES],
        "stance": [float(np.mean(stance_durs[l])) if stance_durs[l] else 0.0 for l in LEG_NAMES],
        "freq": freqs,
        "mean_freq": mean_freq,
        "stride": strides_cm,
        "mean_stride_cm": mean_stride_cm,
        "clear_p95": [float(np.percentile(swing_z[l], 95)) * 100.0 if swing_z[l] else 0.0 for l in LEG_NAMES],
        "slide": [float(np.mean(slide_v[l])) if slide_v[l] else 0.0 for l in LEG_NAMES],
        "hip_asym": float(np.mean(hip_asym_list)),
        "q_hip_mean": q_hip_mean,
        "hip_inward": hip_inward,
        "track_w_f": track_w_f,
        "track_w_r": track_w_r,
        "x_center": x_center,
        "da": float(np.mean(da_list)),
        "tau_rms": math.sqrt(float(np.mean(tau_sq_list))),
        "q_clip_pct": 100.0 * q_clip_events / max(eval_steps * 12, 1),
        "tau_sat_pct": 100.0 * tau_sat_events / max(eval_steps * 10 * 12, 1),
        "dq_sat_pct": 100.0 * dq_sat_events / max(eval_steps * 10 * 12, 1),
        "dq_max": dq_max,
        "fell": fell,
    }


def _fmt_leg(vals: list[float], fmt: str = ".2f") -> str:
    return ", ".join(f"{LEG_NAMES[i]}={vals[i]:{fmt}}" for i in range(4))


def _check(name: str, ok: bool, detail: str, fails: list[str]) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"    [{tag}] {name}: {detail}")
    if not ok:
        fails.append(f"{name} ({detail})")


def grade_still(r: dict) -> list[str]:
    fails: list[str] = []
    _check("fell", not r["fell"], f"{r['fell']}", fails)
    _check("all4%", r["all4_pct"] >= 99.9, f"{r['all4_pct']:.1f}% (req ==100%)", fails)
    _check("|v|", r["v_norm"] < 0.01, f"{r['v_norm']:.4f} m/s (req <0.01)", fails)
    _check("|da|", r["da"] < 0.02, f"{r['da']:.4f} (req <0.02)", fails)
    _check("yaw_max", r["yaw_max"] <= 0.5, f"{r['yaw_max']:.2f}° (req <=0.5°)", fails)
    _check("hip_asym", r["hip_asym"] <= 0.04, f"{r['hip_asym']:.4f} rad (req <=0.04)", fails)
    track_ok = 0.24 <= r["track_w_f"] <= 0.36 and 0.24 <= r["track_w_r"] <= 0.36
    _check("track_width", track_ok, f"W_F={r['track_w_f']:.3f}m W_R={r['track_w_r']:.3f}m (req both in [0.24,0.36]m, nom=0.284m)", fails)
    _check("hip_inward", max(r["hip_inward"]) <= 0.06, f"{_fmt_leg(r['hip_inward'], '+.3f')} rad (req all <=0.06 rad)", fails)
    return fails


def grade_straight(r: dict, cmd_vx: float, h0: float = 0.32) -> list[str]:
    fails: list[str] = []
    min_stride = 28.0 if abs(cmd_vx - 0.6) < 0.05 else (38.0 if abs(cmd_vx - 0.8) < 0.05 else 0.0)
    _check("fell", not r["fell"], f"{r['fell']}", fails)
    _check("vx_err", abs(r["vx"] - cmd_vx) <= 0.06, f"act={r['vx']:.3f} cmd={cmd_vx:.2f} err={r['vx']-cmd_vx:+.3f} (req |err|<=0.06)", fails)
    _check("|dy|", abs(r["dy"]) <= 0.08, f"{r['dy']:+.3f} m (req <=0.08)", fails)
    _check("yaw_max", r["yaw_max"] <= 2.5, f"{r['yaw_max']:.2f}° (req <=2.5°)", fails)
    _check("roll_max", r["roll_max"] <= 2.5, f"{r['roll_max']:.2f}° (req <=2.5°)", fails)
    _check("pitch_max", r["pitch_max"] <= 3.5, f"{r['pitch_max']:.2f}° (req <=3.5°)", fails)
    _check("|mean_pitch|", abs(r["pitch_mean"]) <= 2.0, f"{r['pitch_mean']:+.2f}° (req <=2.0°)", fails)
    _check("pitch_p2p", r["pitch_p2p"] <= 2.0, f"{r['pitch_p2p']:.2f}° (req <=2.0°)", fails)
    _check("wy_rms", r["wy_rms"] <= 15.0, f"{r['wy_rms']:.1f} °/s (req <=15.0)", fails)
    _check("z_mean", (h0 - 0.02) <= r["z_mean"] <= (h0 + 0.02), f"{r['z_mean']:.3f} m (req [{h0-0.02:.2f},{h0+0.02:.2f}])", fails)
    _check("z_p2p", r["z_p2p"] <= 0.04, f"{r['z_p2p']:.3f} m (req <=0.04)", fails)

    freq_ok = all(1.6 <= f <= 2.1 for f in r["freq"])
    _check("freq_4leg", freq_ok, f"{_fmt_leg(r['freq'], '.2f')} Hz (req all in [1.6,2.1])", fails)
    if min_stride > 0:
        _check("stride", r["mean_stride_cm"] >= min_stride, f"{r['mean_stride_cm']:.1f} cm (req >={min_stride:.0f})", fails)
    duty_ok = all(50.0 <= d <= 60.0 for d in r["duty"])
    _check("duty_4leg", duty_ok, f"{_fmt_leg(r['duty'], '.1f')}% (req all in [50,60]%)", fails)
    _check("|d1-d2|", abs(r["d1_pct"] - r["d2_pct"]) <= 4.0, f"d1={r['d1_pct']:.1f}% d2={r['d2_pct']:.1f}% diff={abs(r['d1_pct']-r['d2_pct']):.1f}% (req <=4%)", fails)
    duty_rng = max(r["duty"]) - min(r["duty"])
    _check("duty_range", duty_rng <= 6.0, f"{duty_rng:.1f}% (req <=6%)", fails)
    air_lr_f = abs(r["air"][0] - r["air"][1])
    air_lr_r = abs(r["air"][2] - r["air"][3])
    _check("air_LR_diff", max(air_lr_f, air_lr_r) <= 0.025, f"|FL-FR|={air_lr_f:.3f}s |RL-RR|={air_lr_r:.3f}s (req <=0.025s)", fails)
    _check("hip_asym", r["hip_asym"] <= 0.06, f"{r['hip_asym']:.4f} rad (req <=0.06)", fails)
    track_ok = 0.24 <= r["track_w_f"] <= 0.36 and 0.24 <= r["track_w_r"] <= 0.36
    _check("track_width", track_ok, f"W_F={r['track_w_f']:.3f}m W_R={r['track_w_r']:.3f}m (req both in [0.24,0.36]m, nom=0.284m)", fails)
    _check("hip_inward", max(r["hip_inward"]) <= 0.06, f"{_fmt_leg(r['hip_inward'], '+.3f')} rad (req all <=0.06 rad)", fails)
    clr_ok = all(7.0 <= c <= 14.0 for c in r["clear_p95"]) and max(abs(r["clear_p95"][0] - r["clear_p95"][1]), abs(r["clear_p95"][2] - r["clear_p95"][3])) <= 2.5
    _check("clear_p95", clr_ok, f"{_fmt_leg(r['clear_p95'], '.1f')} cm (req [7,14] & LR<=2.5)", fails)
    slide_ok = all(s <= 0.22 for s in r["slide"])
    _check("slide_vel", slide_ok, f"{_fmt_leg(r['slide'], '.2f')} m/s (req all <=0.22)", fails)
    return fails


def grade_yaw(r: dict, cmd_wz: float) -> list[str]:
    fails: list[str] = []
    _check("fell", not r["fell"], f"{r['fell']}", fails)
    _check("all4%", r["all4_pct"] <= 25.0, f"{r['all4_pct']:.1f}% (req <=25% — NO twisting/scuffing!)", fails)
    clr_ok = all(c >= 6.0 for c in r["clear_p95"])
    _check("clear_p95", clr_ok, f"{_fmt_leg(r['clear_p95'], '.1f')} cm (req all >=6.0)", fails)
    freq_ok = all(1.5 <= f <= 2.3 for f in r["freq"])
    _check("freq_4leg", freq_ok, f"{_fmt_leg(r['freq'], '.2f')} Hz (req all in [1.5,2.3])", fails)
    _check("|d1-d2|", abs(r["d1_pct"] - r["d2_pct"]) <= 5.0, f"d1={r['d1_pct']:.1f}% d2={r['d2_pct']:.1f}% diff={abs(r['d1_pct']-r['d2_pct']):.1f}% (req <=5%)", fails)
    slide_ok = all(s <= 0.20 for s in r["slide"])
    _check("slide_vel", slide_ok, f"{_fmt_leg(r['slide'], '.2f')} m/s (req all <=0.20)", fails)
    _check("wz_err", abs(r["wz"] - cmd_wz) <= 0.10, f"act={r['wz']:+.3f} cmd={cmd_wz:+.2f} err={r['wz']-cmd_wz:+.3f} (req |err|<=0.10)", fails)
    _check("xy_drift", r["xy_drift_max"] <= 0.10, f"{r['xy_drift_max']:.3f} m (req <=0.10)", fails)
    _check("roll/pitch", max(r["roll_max"], r["pitch_max"]) <= 3.0, f"roll={r['roll_max']:.2f}° pitch={r['pitch_max']:.2f}° (req <=3.0°)", fails)
    return fails


def run_transition_case(
    policy: torch.jit.ScriptModule,
    mem_dim: int,
    obs_dim: int = 45,
    foot_contact: str = "rigid",
    hist_len: int | None = None,
) -> dict:
    """Measure transient Pitch/Roll/wy stability across abrupt command step transitions."""
    if hist_len is None:
        hist_len = infer_hist_len(policy)
    schedule = [
        ("still_init", 1.5, (0.0, 0.0, 0.0)),
        ("0->0.8", 3.0, (0.8, 0.0, 0.0)),
        ("0.8->0", 2.0, (0.0, 0.0, 0.0)),
        ("0->+0.8w", 3.0, (0.0, 0.0, +0.8)),
        ("+0.8w->0", 2.0, (0.0, 0.0, 0.0)),
        ("0->-0.8w", 3.0, (0.0, 0.0, -0.8)),
        ("-0.8w->0", 2.0, (0.0, 0.0, 0.0)),
    ]
    model, data, renderer, depth_stack = _init_flat_sim(foot_contact)
    last_action = np.zeros(12, dtype=np.float32)
    hist_queue: deque[np.ndarray] = deque(maxlen=hist_len)
    gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
    mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)

    cum: list[tuple[int, int, int, str, np.ndarray]] = []
    acc = 0
    for idx, (label, dur, cmd_tup) in enumerate(schedule):
        n = int(round(dur / 0.02))
        cum.append((acc, acc + n, idx, label, np.array(cmd_tup, dtype=np.float32)))
        acc += n

    seg_data: dict[int, dict[str, list[float]]] = {
        idx: {"roll_abs": [], "pitch_abs": [], "pitch_signed": [], "wy_abs": []}
        for idx in range(len(schedule))
    }
    fell = False
    for pstep in range(acc):
        seg_idx = 0
        cmd = cum[0][4]
        for s0, s1, idx, _, c in cum:
            if s0 <= pstep < s1:
                seg_idx = idx
                cmd = c
                break
        _, last_action, gru_hidden, mem_tok, _, _, _ = _step_policy_physics(
            model, data, renderer, depth_stack, policy, obs_dim, pstep, cmd,
            last_action, hist_queue, gru_hidden, mem_tok, hist_len=hist_len,
        )
        if pstep < 50:  # skip initial 1.0 s settle inside still_init
            continue
        w, x, y, z = data.qpos[3:7]
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        wy_deg = abs(math.degrees(float(data.qvel[4])))
        if seg_idx >= 1:
            sd = seg_data[seg_idx]
            sd["roll_abs"].append(abs(roll))
            sd["pitch_abs"].append(abs(pitch))
            sd["pitch_signed"].append(pitch)
            sd["wy_abs"].append(wy_deg)
        if data.qpos[2] < 0.14 or abs(roll) > 65 or abs(pitch) > 65:
            fell = True

    renderer.close()
    segs = []
    all_pitch_signed: list[float] = []
    all_roll_max = 0.0
    all_pitch_max = 0.0
    all_wy_max = 0.0
    for idx in range(1, len(schedule)):
        label = schedule[idx][0]
        sd = seg_data[idx]
        rmax = float(np.max(sd["roll_abs"]))
        pmax = float(np.max(sd["pitch_abs"]))
        pp2p = float(np.max(sd["pitch_signed"]) - np.min(sd["pitch_signed"]))
        wymax = float(np.max(sd["wy_abs"]))
        segs.append({"label": label, "roll_max": rmax, "pitch_max": pmax, "pitch_p2p": pp2p, "wy_max": wymax})
        all_roll_max = max(all_roll_max, rmax)
        all_pitch_max = max(all_pitch_max, pmax)
        all_wy_max = max(all_wy_max, wymax)
        all_pitch_signed.extend(sd["pitch_signed"])

    return {
        "segs": segs,
        "roll_max": all_roll_max,
        "pitch_max": all_pitch_max,
        "pitch_p2p": float(np.max(all_pitch_signed) - np.min(all_pitch_signed)),
        "wy_max": all_wy_max,
        "fell": fell,
    }


def grade_transition(r: dict, max_pitch: float = 4.0, max_roll: float = 4.0) -> list[str]:
    fails: list[str] = []
    seg_summary = " | ".join(
        f"{s['label']}(p={s['pitch_max']:.2f}°/p2p={s['pitch_p2p']:.2f}°,r={s['roll_max']:.2f}°,wy={s['wy_max']:.0f}°/s)"
        for s in r["segs"]
    )
    print(f"  TRANS SEGS: {seg_summary}")
    print(
        f"  TRANS PEAK: roll_max={r['roll_max']:.2f}° pitch_max={r['pitch_max']:.2f}° "
        f"pitch_p2p={r['pitch_p2p']:.2f}° wy_max={r['wy_max']:.1f}°/s fell={r['fell']}"
    )
    _check("fell", not r["fell"], f"{r['fell']}", fails)
    _check("trans_pitch_max", r["pitch_max"] <= max_pitch, f"{r['pitch_max']:.2f}° (req <={max_pitch:.1f}°)", fails)
    _check("trans_roll_max", r["roll_max"] <= max_roll, f"{r['roll_max']:.2f}° (req <={max_roll:.1f}°)", fails)
    return fails


def grade_still_natural(r: dict) -> list[str]:
    fails: list[str] = []
    _check("fell", not r["fell"], f"{r['fell']}", fails)
    _check("all4%", r["all4_pct"] >= 99.9, f"{r['all4_pct']:.1f}% (req ==100%)", fails)
    _check("|v|", r["v_norm"] < 0.01, f"{r['v_norm']:.4f} m/s (req <0.01)", fails)
    _check("|da|", r["da"] < 0.02, f"{r['da']:.4f} (req <0.02)", fails)
    _check("yaw_max", r["yaw_max"] <= 0.5, f"{r['yaw_max']:.2f}° (req <=0.5°)", fails)
    _check("hip_asym", r["hip_asym"] <= 0.05, f"{r['hip_asym']:.4f} rad (req <=0.05)", fails)
    track_ok = 0.22 <= r["track_w_f"] <= 0.38 and 0.22 <= r["track_w_r"] <= 0.38
    _check("track_width", track_ok, f"W_F={r['track_w_f']:.3f}m W_R={r['track_w_r']:.3f}m (req both in [0.22,0.38]m)", fails)
    _check("tau_sat", r["tau_sat_pct"] <= 0.5, f"{r['tau_sat_pct']:.2f}% (req <=0.5%)", fails)
    return fails


def grade_straight_natural(r: dict, cmd_vx: float) -> list[str]:
    fails: list[str] = []
    max_vx_err = 0.12 if abs(cmd_vx - 1.2) < 0.05 else 0.08
    max_dq_lim = 24.0 if abs(cmd_vx - 1.2) < 0.05 else 18.0
    _check("fell", not r["fell"], f"{r['fell']}", fails)
    _check("vx_err", abs(r["vx"] - cmd_vx) <= max_vx_err, f"act={r['vx']:.3f} cmd={cmd_vx:.2f} err={r['vx']-cmd_vx:+.3f} (req |err|<={max_vx_err:.2f})", fails)
    _check("|dy|", abs(r["dy"]) <= 0.12, f"{r['dy']:+.3f} m (req <=0.12)", fails)
    _check("yaw_max", r["yaw_max"] <= 3.5, f"{r['yaw_max']:.2f}° (req <=3.5°)", fails)
    _check("roll_max", r["roll_max"] <= 4.0, f"{r['roll_max']:.2f}° (req <=4.0°)", fails)
    _check("pitch_max", r["pitch_max"] <= 6.0, f"{r['pitch_max']:.2f}° (req <=6.0°)", fails)
    _check("|mean_pitch|", abs(r["pitch_mean"]) <= 3.5, f"{r['pitch_mean']:+.2f}° (req <=3.5°)", fails)
    _check("z_mean", 0.30 <= r["z_mean"] <= 0.36, f"{r['z_mean']:.3f} m (req [0.30,0.36])", fails)
    _check("z_p2p", r["z_p2p"] <= 0.05, f"{r['z_p2p']:.3f} m (req <=0.05)", fails)

    freq_ok = all(1.4 <= f <= 2.8 for f in r["freq"])
    freq_rng = max(r["freq"]) - min(r["freq"])
    _check("freq_4leg", freq_ok, f"{_fmt_leg(r['freq'], '.2f')} Hz (req all in [1.4,2.8])", fails)
    _check("freq_range", freq_rng <= 0.35, f"{freq_rng:.2f} Hz (req <=0.35)", fails)
    duty_ok = all(45.0 <= d <= 75.0 for d in r["duty"])
    duty_rng = max(r["duty"]) - min(r["duty"])
    _check("duty_4leg", duty_ok, f"{_fmt_leg(r['duty'], '.1f')}% (req all in [45,75]%)", fails)
    _check("duty_range", duty_rng <= 10.0, f"{duty_rng:.1f}% (req <=10%)", fails)
    _check("|d1-d2|", abs(r["d1_pct"] - r["d2_pct"]) <= 8.0, f"d1={r['d1_pct']:.1f}% d2={r['d2_pct']:.1f}% diff={abs(r['d1_pct']-r['d2_pct']):.1f}% (req <=8%)", fails)
    air_lr_f = abs(r["air"][0] - r["air"][1])
    air_lr_r = abs(r["air"][2] - r["air"][3])
    _check("air_LR_diff", max(air_lr_f, air_lr_r) <= 0.035, f"|FL-FR|={air_lr_f:.3f}s |RL-RR|={air_lr_r:.3f}s (req <=0.035s)", fails)
    clr_ok = all(2.5 <= c <= 14.0 for c in r["clear_p95"]) and max(abs(r["clear_p95"][0] - r["clear_p95"][1]), abs(r["clear_p95"][2] - r["clear_p95"][3])) <= 3.0
    _check("clear_p95", clr_ok, f"{_fmt_leg(r['clear_p95'], '.1f')} cm (req [2.5,14.0] & LR<=3.0)", fails)
    slide_ok = all(s <= 0.25 for s in r["slide"])
    _check("slide_vel", slide_ok, f"{_fmt_leg(r['slide'], '.2f')} m/s (req all <=0.25)", fails)
    _check("tau_sat", r["tau_sat_pct"] <= 0.5, f"{r['tau_sat_pct']:.2f}% (req <=0.5%)", fails)
    _check("q_clip", r["q_clip_pct"] <= 0.5, f"{r['q_clip_pct']:.2f}% (req <=0.5%)", fails)
    _check("dq_max", r["dq_max"] <= max_dq_lim, f"{r['dq_max']:.2f} rad/s (req <={max_dq_lim:.1f})", fails)
    return fails


def grade_yaw_natural(r: dict, cmd_wz: float) -> list[str]:
    fails: list[str] = []
    _check("fell", not r["fell"], f"{r['fell']}", fails)
    _check("all4%", r["all4_pct"] <= 35.0, f"{r['all4_pct']:.1f}% (req <=35%)", fails)
    clr_ok = all(c >= 2.5 for c in r["clear_p95"])
    _check("clear_p95", clr_ok, f"{_fmt_leg(r['clear_p95'], '.1f')} cm (req all >=2.5)", fails)
    freq_ok = all(1.3 <= f <= 2.8 for f in r["freq"])
    _check("freq_4leg", freq_ok, f"{_fmt_leg(r['freq'], '.2f')} Hz (req all in [1.3,2.8])", fails)
    _check("|d1-d2|", abs(r["d1_pct"] - r["d2_pct"]) <= 10.0, f"d1={r['d1_pct']:.1f}% d2={r['d2_pct']:.1f}% diff={abs(r['d1_pct']-r['d2_pct']):.1f}% (req <=10%)", fails)
    slide_ok = all(s <= 0.25 for s in r["slide"])
    _check("slide_vel", slide_ok, f"{_fmt_leg(r['slide'], '.2f')} m/s (req all <=0.25)", fails)
    _check("wz_err", abs(r["wz"] - cmd_wz) <= 0.12, f"act={r['wz']:+.3f} cmd={cmd_wz:+.2f} err={r['wz']-cmd_wz:+.3f} (req |err|<=0.12)", fails)
    _check("xy_drift", r["xy_drift_max"] <= 0.15, f"{r['xy_drift_max']:.3f} m (req <=0.15)", fails)
    _check("roll/pitch", max(r["roll_max"], r["pitch_max"]) <= 5.0, f"roll={r['roll_max']:.2f}° pitch={r['pitch_max']:.2f}° (req <=5.0°)", fails)
    return fails


def print_raw(label: str, r: dict) -> None:
    print(f"\n--- {label} ---")
    print(
        f"  BODY: vx={r['vx']:+.3f} vy={r['vy']:+.3f} wz={r['wz']:+.3f} | dx={r['dx']:+.2f}m dy={r['dy']:+.3f}m xy_drift={r['xy_drift_max']:.3f}m | "
        f"z={r['z_mean']:.3f}m(p2p={r['z_p2p']:.3f}m) | rpy_max=({r['roll_max']:.1f},{r['pitch_max']:.1f},{r['yaw_max']:.1f})° pitch_avg={r['pitch_mean']:+.1f}° | "
        f"diag=({r['d1_pct']:.1f}%/{r['d2_pct']:.1f}%) all4={r['all4_pct']:.1f}% | hip_asym={r['hip_asym']:.3f} |da|={r['da']:.3f} tau={r['tau_rms']:.1f}Nm "
        f"pitch_p2p={r['pitch_p2p']:.2f}° wy_rms={r['wy_rms']:.1f}°/s"
    )
    print(
        f"  POSTURE       : q_hip=({_fmt_leg(r['q_hip_mean'], '+.3f')}) rad | "
        f"W_F={r['track_w_f']:.3f}m W_R={r['track_w_r']:.3f}m X_ctr={r['x_center']:+.3f}m"
    )
    print(f"  LEGS freq(Hz) : {_fmt_leg(r['freq'], '.2f')} | mean_stride={r['mean_stride_cm']:.1f}cm")
    print(f"  LEGS duty(%)  : {_fmt_leg(r['duty'], '.1f')}")
    print(f"  LEGS air(s)   : {_fmt_leg(r['air'], '.3f')}")
    print(f"  LEGS stance(s): {_fmt_leg(r['stance'], '.3f')}")
    print(f"  LEGS clr95(cm): {_fmt_leg(r['clear_p95'], '.1f')}")
    print(f"  LEGS slide(ms): {_fmt_leg(r['slide'], '.2f')}")
    print(
        f"  ACT           : q_clip={r['q_clip_pct']:.2f}% tau_sat={r['tau_sat_pct']:.2f}% "
        f"dq_sat={r['dq_sat_pct']:.2f}% max_|dq|={r['dq_max']:.2f} rad/s"
    )


def main():
    parser = argparse.ArgumentParser(description="Strict 4-leg + Body MuJoCo Flat Gate Auditor (rl-locomotion).")
    parser.add_argument("--policy", type=str, required=True)
    parser.add_argument("--foot_contact", type=str, default="rigid", choices=["rigid", "rubber", "xml"])
    parser.add_argument("--profile", type=str, default=None, choices=["natural", "march"])
    parser.add_argument("--extra_speeds", type=float, nargs="*", default=[0.4, 1.0])
    args = parser.parse_args()

    policy = torch.jit.load(args.policy, map_location="cpu").eval()
    mem_dim = infer_memory_dim(policy)
    obs_dim = infer_obs_dim(policy, mem_dim)
    hist_len = infer_hist_len(policy)
    profile = args.profile if args.profile is not None else ("natural" if obs_dim == 45 else "march")
    print(f"==========================================================================")
    print(
        f"STRICT 4-LEG + BODY MUJOCO GATE AUDIT: {args.policy} "
        f"(obs_dim={obs_dim}, hist_len={hist_len}, mem_dim={mem_dim}, foot_contact={args.foot_contact}, profile={profile})"
    )
    print(f"==========================================================================")

    all_fails: dict[str, list[str]] = {}
    fc = args.foot_contact

    r_still = run_flat_case(policy, mem_dim, obs_dim, 0.0, 0.0, 0.0, duration=4.0, warmup_s=1.0, foot_contact=fc, hist_len=hist_len)
    print_raw("CASE 1: STILL [0.0, 0.0, 0.0] (4s)", r_still)
    all_fails["still_0.0"] = grade_still_natural(r_still) if profile == "natural" else grade_still(r_still)

    r_06 = run_flat_case(policy, mem_dim, obs_dim, 0.6, 0.0, 0.0, duration=5.0, warmup_s=1.0, foot_contact=fc, hist_len=hist_len)
    print_raw("CASE 2A: STRAIGHT [0.6, 0.0, 0.0] (5s)", r_06)
    all_fails["straight_0.6"] = grade_straight_natural(r_06, 0.6) if profile == "natural" else grade_straight(r_06, 0.6)

    r_08 = run_flat_case(policy, mem_dim, obs_dim, 0.8, 0.0, 0.0, duration=5.0, warmup_s=1.0, foot_contact=fc, hist_len=hist_len)
    print_raw("CASE 2B: STRAIGHT [0.8, 0.0, 0.0] (5s)", r_08)
    all_fails["straight_0.8"] = grade_straight_natural(r_08, 0.8) if profile == "natural" else grade_straight(r_08, 0.8)

    if profile == "natural":
        r_12 = run_flat_case(policy, mem_dim, obs_dim, 1.2, 0.0, 0.0, duration=5.0, warmup_s=1.0, foot_contact=fc, hist_len=hist_len)
        print_raw("CASE 2C: STRAIGHT [1.2, 0.0, 0.0] (5s)", r_12)
        all_fails["straight_1.2"] = grade_straight_natural(r_12, 1.2)
        print(
            f"\n  [Cadence Scaling] f(0.6)={r_06['mean_freq']:.2f}Hz -> f(0.8)={r_08['mean_freq']:.2f}Hz -> f(1.2)={r_12['mean_freq']:.2f}Hz"
        )

    r_yp = run_flat_case(policy, mem_dim, obs_dim, 0.0, 0.0, +0.8, duration=4.5, warmup_s=1.0, foot_contact=fc, hist_len=hist_len)
    print_raw("CASE 3A: YAW LEFT [0.0, 0.0, +0.8] (4.5s)", r_yp)
    all_fails["yaw_+0.8"] = grade_yaw_natural(r_yp, +0.8) if profile == "natural" else grade_yaw(r_yp, +0.8)

    r_yn = run_flat_case(policy, mem_dim, obs_dim, 0.0, 0.0, -0.8, duration=4.5, warmup_s=1.0, foot_contact=fc, hist_len=hist_len)
    print_raw("CASE 3B: YAW RIGHT [0.0, 0.0, -0.8] (4.5s)", r_yn)
    all_fails["yaw_-0.8"] = grade_yaw_natural(r_yn, -0.8) if profile == "natural" else grade_yaw(r_yn, -0.8)

    yaw_sym_fails: list[str] = []
    wz_sym_lim = 0.10 if profile == "natural" else 0.08
    _check("yaw_LR_wz_sym", abs(abs(r_yp["wz"]) - abs(r_yn["wz"])) <= wz_sym_lim, f"|+0.8|={abs(r_yp['wz']):.3f} |-0.8|={abs(r_yn['wz']):.3f} (req <={wz_sym_lim:.2f})", yaw_sym_fails)
    _check("yaw_LR_freq_sym", abs(r_yp["mean_freq"] - r_yn["mean_freq"]) <= 0.25, f"+0.8={r_yp['mean_freq']:.2f}Hz -0.8={r_yn['mean_freq']:.2f}Hz", yaw_sym_fails)
    all_fails["yaw_LR_sym"] = yaw_sym_fails

    r_trans = run_transition_case(policy, mem_dim, obs_dim, foot_contact=fc, hist_len=hist_len)
    print("\n--- CASE 4: STEP TRANSITIONS (0 -> 0.8 -> 0 -> +0.8w -> 0 -> -0.8w -> 0) ---")
    all_fails["transitions"] = grade_transition(
        r_trans,
        max_pitch=8.0 if profile == "natural" else 4.0,
        max_roll=6.0 if profile == "natural" else 4.0,
    )

    for spd in args.extra_speeds:
        rx = run_flat_case(policy, mem_dim, obs_dim, spd, 0.0, 0.0, duration=4.0, warmup_s=1.0, foot_contact=fc, hist_len=hist_len)
        print_raw(f"INFO EXTRA: STRAIGHT [{spd:.2f}, 0.0, 0.0] (4s)", rx)

    total_fail_cnt = sum(len(v) for v in all_fails.values())
    print("\n==========================================================================")
    if total_fail_cnt == 0:
        print("OVERALL FLAT GATE VERDICT: ALL PASS (0 FAIL)")
    else:
        print(f"OVERALL FLAT GATE VERDICT: FAIL ({total_fail_cnt} failed checks)")
        for k, flist in all_fails.items():
            if flist:
                print(f"  * {k}: {len(flist)} FAIL -> " + " ; ".join(flist))
    print("==========================================================================")


if __name__ == "__main__":
    main()
