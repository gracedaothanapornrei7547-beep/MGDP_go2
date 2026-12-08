"""Offscreen MuJoCo Sim2Sim HD Video & GitHub GIF Recorder for Unitree Go2 MGDP.

Reuses physics, D435i offscreen depth rendering, observation construction, TorchScript policy rollout,
and strict Robocon contact auditing directly from `scripts/deploy_mujoco.py`, while rendering a
cinematic 3/4 oblique tracking camera + semi-transparent HUD & Depth/Elevation PiP via dual EGL renderers.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

MGDP_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = MGDP_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from deploy_mujoco import (  # noqa: E402
    ACTION_SCALE,
    DEFAULT_ANGLES,
    KD,
    KP,
    _colorize_image_u8,
    _make_turbo_lut,
    build_phase_vec,
    build_scene_model,
    gravity_from_quat_wxyz,
    infer_hist_len,
    infer_memory_dim,
    infer_obs_dim,
    normalize_depth,
    render_d435_depth_m,
)


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.load_default()


def _compose_hud_and_pip(
    frame_rgb: np.ndarray,
    depth_m: np.ndarray,
    pred_h: np.ndarray | None,
    turbo_lut: np.ndarray,
    scene: str,
    pit_depth: float,
    t_s: float,
    vx_now: float,
    stones_count: int,
    floor_steps: int,
    gate_val: float,
    fonts: tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont],
) -> np.ndarray:
    """Composite top-left telemetry card and top-right Depth + Predicted Elevation PiP panels."""
    h_img, w_img, _ = frame_rgb.shape
    font_title, font_sub, font_mono = fonts

    base_rgba = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w_img, h_img), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-left compact telemetry card
    title_str = "Unitree Go2 · MGDP-Lab (Stage 2 v4)"
    if scene == "robocon_stones":
        sub_str = f"Robocon 20×20 cm Stones · {pit_depth:.2f} m Pit · 500 Hz Sim2Sim"
    else:
        sub_str = f"Scene: {scene} · 500 Hz Sim2Sim"
    stat_str = (
        f"t={t_s:4.2f}s  vx={vx_now:+.2f} m/s  "
        f"stones={stones_count}/6  flr={floor_steps}  gate={gate_val:.2f}"
    )

    tl_x, tl_y = 20, 18
    tl_pad_x, tl_pad_y = 14, 10
    w1 = draw.textlength(title_str, font=font_title)
    w2 = draw.textlength(sub_str, font=font_sub)
    w3 = draw.textlength(stat_str, font=font_mono)
    tl_w = int(math_ceil_even(max(w1, w2, w3) + 2 * tl_pad_x))
    tl_h = 84
    draw.rounded_rectangle(
        [tl_x, tl_y, tl_x + tl_w, tl_y + tl_h],
        radius=10,
        fill=(14, 18, 24, 195),
        outline=(255, 255, 255, 50),
        width=1,
    )
    draw.text((tl_x + tl_pad_x, tl_y + tl_pad_y), title_str, font=font_title, fill=(248, 250, 252, 255))
    draw.text((tl_x + tl_pad_x, tl_y + tl_pad_y + 24), sub_str, font=font_sub, fill=(147, 197, 253, 255))
    stat_color = (134, 239, 172, 255) if (floor_steps == 0 and stones_count == 6) else (
        (252, 165, 165, 255) if floor_steps > 0 else (226, 232, 240, 255)
    )
    draw.text((tl_x + tl_pad_x, tl_y + tl_pad_y + 46), stat_str, font=font_mono, fill=stat_color)

    # Top-right compact dual PiP card (D435 Depth 32x56 scale=3 + Pred Elev 33x21 scale=4)
    d_vis = _colorize_image_u8(1.0 - normalize_depth(depth_m), turbo_lut, scale=3, border_rgb=(220, 228, 238))
    d_h, d_w = d_vis.shape[0], d_vis.shape[1]  # 96 x 168

    h_vis: np.ndarray | None = None
    h_h, h_w = 0, 0
    if pred_h is not None:
        h_oriented = np.flipud(np.fliplr(pred_h))
        h_norm = np.clip((h_oriented - (-0.85)) / (0.25 - (-0.85)), 0.0, 1.0)
        h_vis = _colorize_image_u8(h_norm, turbo_lut, scale=4, border_rgb=(220, 228, 238))
        nx, ny = pred_h.shape
        ix0 = int(round((0.0 - (-0.45)) / (1.15 - (-0.45)) * max(1, nx - 1)))
        iy0 = int(round((0.0 - (-0.50)) / (0.50 - (-0.50)) * max(1, ny - 1)))
        mr = (nx - 1 - ix0) * 4 + 2
        mc = (ny - 1 - iy0) * 4 + 2
        r0, r1 = max(0, mr - 1), min(h_vis.shape[0], mr + 2)
        c0, c1 = max(0, mc - 1), min(h_vis.shape[1], mc + 2)
        h_vis[r0:r1, c0:c1] = np.array([255, 45, 45], dtype=np.uint8)
        h_h, h_w = h_vis.shape[0], h_vis.shape[1]  # 132 x 84

    d_lbl = "D435 Depth (32×56)"
    d_lbl_w = draw.textlength(d_lbl, font=font_sub)
    d_col_w = max(d_w, math_ceil_even(d_lbl_w + 4))

    h_lbl = "Pred Elev (33×21)"
    h_lbl_w = draw.textlength(h_lbl, font=font_sub) if h_vis is not None else 0.0
    h_col_w = max(h_w, math_ceil_even(h_lbl_w + 4)) if h_vis is not None else 0

    pip_pad = 14
    pip_gap = 16 if h_vis is not None else 0
    label_h = 22
    content_h = max(d_h, h_h)
    card_w = pip_pad * 2 + d_col_w + pip_gap + h_col_w
    card_h = pip_pad * 2 + label_h + content_h
    tr_x = w_img - card_w - 20
    tr_y = 18

    draw.rounded_rectangle(
        [tr_x, tr_y, tr_x + card_w, tr_y + card_h],
        radius=10,
        fill=(14, 18, 24, 195),
        outline=(255, 255, 255, 50),
        width=1,
    )

    d_col_x = tr_x + pip_pad
    d_x = d_col_x + (d_col_w - d_w) // 2
    d_y = tr_y + pip_pad + label_h + (content_h - d_h) // 2
    draw.text(
        (d_col_x + 0.5 * (d_col_w - d_lbl_w), tr_y + pip_pad - 2),
        d_lbl,
        font=font_sub,
        fill=(241, 245, 249, 255),
    )

    if h_vis is not None:
        h_col_x = d_col_x + d_col_w + pip_gap
        h_x = h_col_x + (h_col_w - h_w) // 2
        h_y = tr_y + pip_pad + label_h + (content_h - h_h) // 2
        draw.text(
            (h_col_x + 0.5 * (h_col_w - h_lbl_w), tr_y + pip_pad - 2),
            h_lbl,
            font=font_sub,
            fill=(241, 245, 249, 255),
        )

    composited = Image.alpha_composite(base_rgba, overlay).convert("RGB")
    out_arr = np.asarray(composited, dtype=np.uint8).copy()
    out_arr[d_y : d_y + d_h, d_x : d_x + d_w] = d_vis
    if h_vis is not None:
        out_arr[h_y : h_y + h_h, h_x : h_x + h_w] = h_vis
    return out_arr


def math_ceil_even(x: float) -> int:
    v = int(np.ceil(x))
    return v + (v & 1)


def _encode_gif_2pass(
    mp4_path: Path,
    gif_path: Path,
    gif_fps: int,
    gif_width: int,
    max_colors: int = 160,
) -> None:
    """Encode a crisp, size-efficient animated GIF from the MP4 using 2-pass ffmpeg palettegen/paletteuse."""
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    vf_base = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos"
    with tempfile.NamedTemporaryFile(suffix=".png", dir=str(gif_path.parent), delete=False) as tmp_pal:
        palette_path = Path(tmp_pal.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-vf",
                f"{vf_base},palettegen=max_colors={max_colors}:stats_mode=diff",
                str(palette_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-i",
                str(palette_path),
                "-lavfi",
                f"{vf_base} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                str(gif_path),
            ],
            check=True,
        )
    finally:
        if palette_path.exists():
            palette_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record MuJoCo Sim2Sim demo video + GitHub GIF for Go2 MGDP.")
    parser.add_argument("--policy", type=str, required=True, help="Path to exported TorchScript policy_deploy.pt.")
    parser.add_argument(
        "--scene",
        type=str,
        default="robocon_stones",
        choices=["flat", "stairs", "robocon_stones", "mixed"],
    )
    parser.add_argument("--pit_depth", type=float, default=0.50)
    parser.add_argument("--cmd_vx", type=float, default=0.65)
    parser.add_argument("--cmd_vy", type=float, default=0.0)
    parser.add_argument("--cmd_wz", type=float, default=0.0)
    parser.add_argument("--heading_hold", action="store_true")
    parser.add_argument("--foot_contact", type=str, default="rigid", choices=["rigid", "rubber", "xml"])
    parser.add_argument("--mirror_stones", action="store_true")
    parser.add_argument("--duration", type=float, default=5.2)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=56)
    parser.add_argument("--video_width", type=int, default=1280)
    parser.add_argument("--video_height", type=int, default=720)
    parser.add_argument("--azimuth", type=float, default=128.0)
    parser.add_argument("--elevation", type=float, default=-21.0)
    parser.add_argument("--distance", type=float, default=2.35)
    parser.add_argument("--out_mp4", type=str, required=True)
    parser.add_argument("--out_gif", type=str, default="")
    parser.add_argument("--gif_fps", type=int, default=18)
    parser.add_argument("--gif_width", type=int, default=720)
    parser.add_argument("--no_hud", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    model, init_pos, surface_z = build_scene_model(
        args.scene, pit_depth=args.pit_depth, foot_contact=args.foot_contact, mirror_stones=args.mirror_stones
    )
    model.opt.timestep = 0.002
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(args.video_width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(args.video_height))

    data = mujoco.MjData(model)
    data.qpos[0:3] = init_pos
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:19] = DEFAULT_ANGLES
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    depth_renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    depth_renderer.enable_depth_rendering()
    rgb_renderer = mujoco.Renderer(model, height=args.video_height, width=args.video_width)

    out_mp4 = Path(args.out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{args.video_width}x{args.video_height}",
        "-r",
        "50",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    ffmpeg_proc: subprocess.Popen[bytes] | None = None

    try:
        init_depth = render_d435_depth_m(depth_renderer, data)
        last_depth_m = init_depth.copy()
        turbo_lut = _make_turbo_lut()

        policy = torch.jit.load(args.policy, map_location="cpu").eval()
        mem_dim = infer_memory_dim(policy)
        obs_dim = infer_obs_dim(policy, mem_dim)
        hist_len = infer_hist_len(policy)
        has_gate = hasattr(policy, "stone_gate")
        cmd = np.array([args.cmd_vx, args.cmd_vy, args.cmd_wz], dtype=np.float32)

        decimation = 10  # 500 Hz -> 50 Hz
        cam_interval = 5  # 10 Hz
        total_policy_steps = int(round(args.duration / 0.02))

        last_action = np.zeros(12, dtype=np.float32)
        hist_queue: deque[np.ndarray] = deque(maxlen=hist_len)
        init_norm = normalize_depth(init_depth)
        depth_stack = np.stack([init_norm, init_norm], axis=0)
        gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
        mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)
        last_pred_h: np.ndarray | None = None

        leg_names = ("FL", "FR", "RL", "RR")
        foot_gids = {l: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, l) for l in leg_names}
        foot_gid_to_leg = {gid: l for l, gid in foot_gids.items() if gid >= 0}
        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        hip_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_hip") for l in leg_names}
        thigh_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh") for l in leg_names}
        calf_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_calf") for l in leg_names}

        stone_gids: dict[int, int] = {}
        floor_gids: set[int] = set()
        if args.scene == "robocon_stones":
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
                i
                for i in range(model.ngeom)
                if model.geom_bodyid[i] == 0 and i not in stone_gids and i not in (plat0_gid, plat1_gid)
            }

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = float(args.azimuth)
        cam.elevation = float(args.elevation)
        cam.distance = float(args.distance)
        if args.scene == "robocon_stones":
            lookat_cur = np.array(
                [float(np.clip(init_pos[0] + 0.35, 0.90, 3.25)), 0.40, surface_z + 0.16],
                dtype=np.float64,
            )
        else:
            lookat_cur = np.array([float(init_pos[0] + 0.30), float(init_pos[1]), float(surface_z + 0.18)], dtype=np.float64)
        cam.lookat[:] = lookat_cur

        fonts = (
            _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17),
            _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12),
            _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 13),
        )

        stones_top: set[int] = set()
        stones_any: set[int] = set()
        floor_1foot_steps = 0
        floor_2foot_steps = 0
        leg_floor_steps = {l: 0 for l in leg_names}
        base_hit_steps = 0
        hip_hit_steps = 0
        thigh_hit_steps = 0
        calf_hit_steps = 0
        tau_sat_count = 0
        tau_total_count = 0
        reach_t: float | None = None
        fell = False
        pitch_samples: list[float] = []
        vx_samples: list[float] = []

        ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert ffmpeg_proc.stdin is not None

        for pstep in range(total_policy_steps):
            w, x, y, z = data.qpos[3:7]
            yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            step_cmd = cmd.copy()
            if args.heading_hold:
                step_cmd[2] = float(np.clip(-0.5 * yaw, -0.60, 0.60))

            ang_vel = data.qvel[3:6].astype(np.float32) * 0.25
            gravity = gravity_from_quat_wxyz(data.qpos[3:7])
            q_rel = data.qpos[7:19].astype(np.float32) - DEFAULT_ANGLES
            dq = data.qvel[6:18].astype(np.float32) * 0.05
            obs45 = np.concatenate([ang_vel, gravity, step_cmd, q_rel, dq, last_action], axis=0)

            if len(hist_queue) == 0:
                for _ in range(hist_len):
                    hist_queue.append(obs45.copy())
            else:
                hist_queue.append(obs45.copy())
            proprio_hist = np.concatenate(list(hist_queue), axis=0)
            obs = np.concatenate([obs45, build_phase_vec(pstep, step_cmd, q_rel=q_rel)], axis=0) if obs_dim == 47 else obs45

            do_vis = pstep % cam_interval == 0
            if do_vis:
                d_m = render_d435_depth_m(depth_renderer, data)
                last_depth_m = d_m
                d_norm = normalize_depth(d_m)
                depth_stack[0] = depth_stack[1]
                depth_stack[1] = d_norm

            upd_flag = torch.ones((1, 1), dtype=torch.float32) if do_vis else torch.zeros((1, 1), dtype=torch.float32)
            with torch.inference_mode():
                act_t, gru_hidden, mem_tok, pred_h = policy(
                    torch.from_numpy(obs).unsqueeze(0),
                    torch.from_numpy(proprio_hist).unsqueeze(0),
                    torch.from_numpy(depth_stack).unsqueeze(0),
                    gru_hidden,
                    mem_tok,
                    upd_flag,
                )
                gate_val = float(torch.sigmoid(policy.stone_gate(mem_tok)).item()) if has_gate else 0.0
            if do_vis:
                last_pred_h = pred_h[0, 0].numpy()

            last_action = act_t[0].numpy().astype(np.float32)
            q_target = DEFAULT_ANGLES + last_action * ACTION_SCALE

            step_floor_legs: set[str] = set()
            step_base_hit = False
            step_hip_hit = False
            step_thigh_hit = False
            step_calf_hit = False

            for _ in range(decimation):
                q_cur = data.qpos[7:19].astype(np.float32)
                dq_cur = data.qvel[6:18].astype(np.float32)
                tau = KP * (q_target - q_cur) - KD * dq_cur
                tau_sat_count += int(np.sum(np.abs(tau) >= 23.45))
                tau_total_count += 12
                data.ctrl[0:12] = np.clip(tau, -23.5, 23.5)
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
                        if args.scene == "robocon_stones":
                            if eg in floor_gids:
                                step_floor_legs.add(leg)
                            elif eg in stone_gids:
                                sidx = stone_gids[eg]
                                stones_any.add(sidx)
                                if nz > 0.7 and c.pos[2] > surface_z - 0.015:
                                    stones_top.add(sidx)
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

            if pstep >= 25:
                vx_samples.append(float(data.qvel[0]))
                w, x, y, z = data.qpos[3:7]
                roll = float(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
                pitch = float(np.arcsin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
                pitch_samples.append(abs(float(np.degrees(pitch))))
                if (data.qpos[2] - surface_z) < 0.14 or abs(np.degrees(roll)) > 65.0 or abs(np.degrees(pitch)) > 65.0:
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

            if args.scene == "robocon_stones" and reach_t is None and float(data.qpos[0]) >= 2.95:
                reach_t = round((pstep + 1) * 0.02, 2)

            if args.scene == "robocon_stones":
                lookat_tgt = np.array(
                    [float(np.clip(data.qpos[0] + 0.18, 0.90, 3.25)), 0.40, surface_z + 0.16],
                    dtype=np.float64,
                )
            else:
                lookat_tgt = np.array(
                    [float(data.qpos[0] + 0.18), float(data.qpos[1]), float(data.qpos[2] - 0.15)],
                    dtype=np.float64,
                )
            lookat_cur = 0.90 * lookat_cur + 0.10 * lookat_tgt
            cam.lookat[:] = lookat_cur

            rgb_renderer.update_scene(data, camera=cam)
            frame_rgb = rgb_renderer.render()
            if not args.no_hud:
                frame_rgb = _compose_hud_and_pip(
                    frame_rgb=frame_rgb,
                    depth_m=last_depth_m,
                    pred_h=last_pred_h,
                    turbo_lut=turbo_lut,
                    scene=args.scene,
                    pit_depth=args.pit_depth,
                    t_s=(pstep + 1) * 0.02,
                    vx_now=float(data.qvel[0]),
                    stones_count=len(stones_top),
                    floor_steps=floor_1foot_steps,
                    gate_val=gate_val,
                    fonts=fonts,
                )
            ffmpeg_proc.stdin.write(frame_rgb.tobytes())

        ffmpeg_proc.stdin.close()
        ret = ffmpeg_proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg MP4 encoding failed with return code {ret}")
        ffmpeg_proc = None

        if args.out_gif:
            _encode_gif_2pass(
                mp4_path=out_mp4,
                gif_path=Path(args.out_gif).resolve(),
                gif_fps=args.gif_fps,
                gif_width=args.gif_width,
            )

        reached_end = reach_t is not None
        robocon_pass = (
            (len(stones_top) == 6)
            and reached_end
            and (floor_2foot_steps == 0)
            and (base_hit_steps == 0)
            and (hip_hit_steps == 0)
            and (thigh_hit_steps == 0)
            and (calf_hit_steps == 0)
            and (not fell)
        )
        zero_floor_pass = robocon_pass and (floor_1foot_steps == 0)
        tau_sat_pct = 100.0 * tau_sat_count / max(1, tau_total_count)
        avg_vx = float(np.mean(vx_samples)) if vx_samples else 0.0
        max_pitch = float(np.max(pitch_samples)) if pitch_samples else 0.0
        leg_flr_str = "/".join(str(leg_floor_steps[l]) for l in leg_names)
        dx = float(data.qpos[0] - init_pos[0])
        dy = float(data.qpos[1] - init_pos[1])
        print(
            f"[MuJoCo Demo Audit] scene={args.scene} pit={args.pit_depth:.2f}m | steps={total_policy_steps} "
            f"({total_policy_steps * 0.02:.2f}s) | dx={dx:+.3f}m dy={dy:+.3f}m avg_vx={avg_vx:.3f}m/s "
            f"max_pitch={max_pitch:.1f}deg fell={fell} | stones_top={len(stones_top)}/6({sorted(stones_top)}) "
            f"reached={reached_end}(t={reach_t}s) flr1={floor_1foot_steps} flr2={floor_2foot_steps} "
            f"leg_flr=({leg_flr_str}) hits=({base_hit_steps}/{hip_hit_steps}/{thigh_hit_steps}/{calf_hit_steps}) "
            f"tau_sat={tau_sat_pct:.2f}% | ROBOCON_PASS={robocon_pass} ZERO_FLOOR={zero_floor_pass}",
            flush=True,
        )
        mp4_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
        print(f"[Saved MP4] {out_mp4} ({mp4_mb:.2f} MB)", flush=True)
        if args.out_gif:
            gif_p = Path(args.out_gif).resolve()
            gif_mb = gif_p.stat().st_size / (1024.0 * 1024.0)
            print(f"[Saved GIF] {gif_p} ({gif_mb:.2f} MB)", flush=True)
    finally:
        if ffmpeg_proc is not None:
            if ffmpeg_proc.stdin is not None and not ffmpeg_proc.stdin.closed:
                ffmpeg_proc.stdin.close()
            ffmpeg_proc.wait()
        depth_renderer.close()
        rgb_renderer.close()


if __name__ == "__main__":
    main()
