"""MuJoCo Sim2Sim Closed-Loop Depth Deployment & Strict Robocon 2027 Auditor for Unitree Go2 MGDP.

Renders an offscreen Intel RealSense D435 depth camera rigidly mounted on Go2 `base`
at official MGDP pose pos=(0.34, 0, 0.07), pitch=30 deg down, VFOV=58 deg
(default 32x56 square pixels -> HFOV=88.26 deg, 0.00-deg ray parity with Isaac Lab),
runs the exported TorchScript `policy_deploy.pt` at 50 Hz (depth refreshed at 10 Hz),
and grades both:
  1. Flat diagonal trot gait quality (trot_diag_ratio, mean_air_time, upright base_z, RPY)
  2. Strict Robocon 2027 1:1 20x20cm stepping stones compliance via real MuJoCo `data.contact`:
     - `stones_top` (nz > 0.7 top-surface contact on all 6 stones)
     - `floor_1foot_steps` / `floor_2foot_steps` (Robocon DQ rule: >=2 feet on floor)
     - `base_hit` / `thigh_hit`
     - `ROBOCON_PASS` & `ZERO_FLOOR_PASS` verdicts.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import math
import os
import threading
import time
from collections import deque
from pathlib import Path

# Always default offscreen D435i Renderer to headless EGL so GUI mode never creates a conflicting
# second GLFW/GLX window on the main thread alongside launch_passive's render thread.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

MGDP_ROOT = Path(__file__).resolve().parents[1]
GO2_RES_DIR = Path("/home/rum/go2_rl_robotlab/resources/go2")

DEFAULT_ANGLES = np.array(
    [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=np.float32
)
KP = np.full(12, 25.0, dtype=np.float32)
KD = np.full(12, 0.5, dtype=np.float32)
ACTION_SCALE = 0.25
NEAR_CLIP = 0.18
FAR_CLIP = 3.00

MIXED_ZONES: tuple[tuple[int, str, tuple[float, float, float], float], ...] = (
    (1, "Flat Plaza", (0.0, 0.0, 0.36), 0.0),
    (2, "15cm Stairs", (0.6, 0.0, 0.36), 0.0),
    (3, "Robocon Stones 0.10m", (2.0, 3.2, 0.46), 0.10),
    (4, "Deep Stones 0.50m", (2.0, 5.6, 0.86), 0.50),
    (5, "Discrete Boxes", (0.6, -3.4, 0.36), 0.0),
)


def gravity_from_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    """Project world gravity (0, 0, -1) into body frame given wxyz quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.array([gx, gy, gz], dtype=np.float32)


def build_scene_model(
    scene_name: str, pit_depth: float = 0.10, foot_contact: str = "rigid", mirror_stones: bool = False
) -> tuple[mujoco.MjModel, np.ndarray, float]:
    """Compose a MuJoCo model with Unitree Go2 + official D435 camera + chosen scene.

    foot_contact:
      - 'rigid': realistic hard-floor rubber contact (~1.6mm compression, condim=3, matches PhysX & real concrete)
      - 'xml': unmodified go2.xml (solimp=0.015 1 0.022, condim=6, sinks ~27mm into floor)
    Returns (model, init_pos, surface_height_z).
    """
    surface_z = 0.0
    if scene_name == "flat":
        base_xml = GO2_RES_DIR / "flat.xml"
        init_pos = np.array([0.0, 0.0, 0.36], dtype=np.float64)
        spec = mujoco.MjSpec.from_file(str(base_xml))
    elif scene_name == "stairs":
        base_xml = GO2_RES_DIR / "scene_stairs_5steps_15cm.xml"
        init_pos = np.array([0.0, 0.0, 0.36], dtype=np.float64)
        spec = mujoco.MjSpec.from_file(str(base_xml))
    elif scene_name == "robocon_stones":
        base_xml = GO2_RES_DIR / "flat.xml"
        spec = mujoco.MjSpec.from_file(str(base_xml))
        wb = spec.worldbody
        ph = float(pit_depth)
        surface_z = ph

        def add_box(name: str, pos: list[float], half_size: list[float], rgba: list[float]):
            g = wb.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos
            g.size = half_size
            g.rgba = rgba
            g.friction = [1.0, 0.01, 0.001]

        add_box("rc27_plat_0", [0.4, 0.4, 0.5 * ph], [0.4, 0.4, 0.5 * ph], [0.20, 0.65, 0.30, 1.0])
        add_box("rc27_plat_1", [4.1, 0.4, 0.5 * ph], [1.4, 0.4, 0.5 * ph], [0.20, 0.65, 0.30, 1.0])
        stones = [
            ("rc27_stone_0_0", [1.0, 0.6, 0.5 * ph]),
            ("rc27_stone_1_0", [1.3, 0.2, 0.5 * ph]),
            ("rc27_stone_0_1", [1.6, 0.6, 0.5 * ph]),
            ("rc27_stone_1_1", [1.9, 0.2, 0.5 * ph]),
            ("rc27_stone_0_2", [2.2, 0.6, 0.5 * ph]),
            ("rc27_stone_1_2", [2.5, 0.2, 0.5 * ph]),
        ]
        for sname, spos in stones:
            y_pos = (0.80 - spos[1]) if mirror_stones else spos[1]
            add_box(sname, [spos[0], y_pos, spos[2]], [0.10, 0.10, 0.5 * ph], [0.15, 0.75, 0.25, 1.0])
        init_pos = np.array([0.4, 0.4, ph + 0.36], dtype=np.float64)
    elif scene_name == "mixed":
        base_xml = GO2_RES_DIR / "flat.xml"
        spec = mujoco.MjSpec.from_file(str(base_xml))
        wb = spec.worldbody
        init_pos = np.array([0.0, 0.0, 0.36], dtype=np.float64)

        def add_box(
            name: str,
            pos: list[float],
            half_size: list[float],
            rgba: list[float],
            friction: tuple[float, float, float] = (0.8, 0.02, 0.01),
        ) -> None:
            g = wb.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos
            g.size = half_size
            g.rgba = rgba
            g.friction = list(friction)

        # Zone 2 (center lane, y in [-1.4, +1.4]): 15cm 5-step stairs up -> top platform -> 4-step down
        for i in range(5):
            h = 0.15 * (i + 1)
            x_c = 1.95 + 0.30 * i
            rgba = [0.45, 0.55, 0.62, 1.0] if (i % 2 == 0) else [0.38, 0.48, 0.54, 1.0]
            add_box(f"mix_stair_up_{i}", [x_c, 0.0, 0.5 * h], [0.15, 1.4, 0.5 * h], rgba)
        add_box("mix_stair_top", [4.50, 0.0, 0.375], [1.20, 1.4, 0.375], [0.38, 0.48, 0.54, 1.0])
        for i in range(4):
            h = 0.60 - 0.15 * i
            x_c = 5.85 + 0.30 * i
            rgba = [0.45, 0.55, 0.62, 1.0] if (i % 2 == 0) else [0.38, 0.48, 0.54, 1.0]
            add_box(f"mix_stair_dn_{i}", [x_c, 0.0, 0.5 * h], [0.15, 1.4, 0.5 * h], rgba)

        # Zone 3 (left lane, y_c = 3.2): 1:1 Robocon 0.10m stepping stones
        ph10 = 0.10
        add_box("mix_s10_plat0", [1.8, 3.2, 0.5 * ph10], [0.6, 0.4, 0.5 * ph10], [0.20, 0.65, 0.30, 1.0], (1.0, 0.01, 0.001))
        add_box("mix_s10_plat1", [5.5, 3.2, 0.5 * ph10], [1.2, 0.4, 0.5 * ph10], [0.20, 0.65, 0.30, 1.0], (1.0, 0.01, 0.001))
        for idx, (sx, sy) in enumerate(((2.6, 3.4), (2.9, 3.0), (3.2, 3.4), (3.5, 3.0), (3.8, 3.4), (4.1, 3.0))):
            y_pos = (6.4 - sy) if mirror_stones else sy
            add_box(
                f"mix_s10_{idx}",
                [sx, y_pos, 0.5 * ph10],
                [0.10, 0.10, 0.5 * ph10],
                [0.15, 0.75, 0.25, 1.0],
                (1.0, 0.01, 0.001),
            )

        # Zone 4 (far-left lane, y_c = 5.6): 0.50m deep stepping stones with 3-step entry/exit stairs
        ph50 = 0.50
        for i in range(3):
            h_step = 0.125 * (i + 1)
            add_box(f"mix_s50_entry_{i}", [0.45 + 0.30 * i, 5.6, 0.5 * h_step], [0.15, 0.4, 0.5 * h_step], [0.25, 0.55, 0.35, 1.0])
        add_box("mix_s50_plat0", [1.8, 5.6, 0.5 * ph50], [0.6, 0.4, 0.5 * ph50], [0.18, 0.58, 0.36, 1.0], (1.0, 0.01, 0.001))
        add_box("mix_s50_plat1", [5.3, 5.6, 0.5 * ph50], [1.0, 0.4, 0.5 * ph50], [0.18, 0.58, 0.36, 1.0], (1.0, 0.01, 0.001))
        for idx, (sx, sy) in enumerate(((2.6, 5.8), (2.9, 5.4), (3.2, 5.8), (3.5, 5.4), (3.8, 5.8), (4.1, 5.4))):
            y_pos = (11.2 - sy) if mirror_stones else sy
            add_box(
                f"mix_s50_{idx}",
                [sx, y_pos, 0.5 * ph50],
                [0.10, 0.10, 0.5 * ph50],
                [0.12, 0.72, 0.32, 1.0],
                (1.0, 0.01, 0.001),
            )
        for i in range(3):
            h_step = 0.375 - 0.125 * i
            add_box(f"mix_s50_exit_{i}", [6.45 + 0.30 * i, 5.6, 0.5 * h_step], [0.15, 0.4, 0.5 * h_step], [0.25, 0.55, 0.35, 1.0])

        # Zone 5 (right lane, y_c = -3.4): 10 x 5 deterministic discrete random-height boxes
        rng = np.random.default_rng(42)
        for ix in range(10):
            for iy in range(5):
                x_c = 1.8 + 0.225 + 0.45 * ix
                y_c_box = -4.525 + 0.225 + 0.45 * iy
                h_box = float(rng.uniform(0.03, 0.10))
                rgba = [0.72, 0.52, 0.36, 1.0] if ((ix + iy) % 2 == 0) else [0.62, 0.44, 0.30, 1.0]
                add_box(f"mix_box_{ix}_{iy}", [x_c, y_c_box, 0.5 * h_box], [0.225, 0.225, 0.5 * h_box], rgba)
    else:
        raise ValueError(f"Unknown scene: {scene_name}")

    base_body = spec.body("base")
    cam = base_body.add_camera()
    cam.name = "d435_depth"
    cam.pos = [0.34, 0.0, 0.07]
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    s30, c30 = math.sin(math.radians(30.0)), math.cos(math.radians(30.0))
    rot_mat = np.array(
        [
            [0.0, s30, -c30],
            [-1.0, 0.0, 0.0],
            [0.0, c30, s30],
        ],
        dtype=np.float64,
    ).reshape(-1)
    q_cam = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_cam, rot_mat)
    cam.quat = q_cam.tolist()
    cam.fovy = 58.0

    # Zero out 4x MSAA bias so MuJoCo OpenGL depth matches Isaac Lab RayCasterCamera ray-for-ray (0.0000m err)
    spec.visual.quality.offsamples = 0
    spec.visual.map.znear = 0.002
    model = spec.compile()
    if foot_contact in ("rigid", "rubber"):
        for l in ("FL", "FR", "RL", "RR"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, l)
            if gid >= 0:
                if foot_contact == "rigid":
                    model.geom_solimp[gid, :3] = [0.9, 0.95, 0.001]
                    model.geom_solref[gid, :2] = [0.005, 1.0]
                else:
                    model.geom_solimp[gid, :3] = [0.85, 0.95, 0.004]
                    model.geom_solref[gid, :2] = [0.012, 0.85]
                model.geom_condim[gid] = 3
                model.geom_margin[gid] = 0.0
                model.geom_priority[gid] = 0
        if foot_contact == "rubber":
            model.opt.impratio = 10.0
    return model, init_pos, surface_z


def render_d435_depth_m(renderer: mujoco.Renderer, data: mujoco.MjData) -> np.ndarray:
    renderer.update_scene(data, camera="d435_depth")
    depth_m = renderer.render()
    return depth_m.astype(np.float32, copy=False)


def normalize_depth(depth_m: np.ndarray) -> np.ndarray:
    d = np.nan_to_num(depth_m, nan=FAR_CLIP, posinf=FAR_CLIP, neginf=0.0)
    d = np.clip(d, NEAR_CLIP, FAR_CLIP)
    return np.clip((d - NEAR_CLIP) / (FAR_CLIP - NEAR_CLIP), 0.0, 1.0).astype(np.float32)


DEPTH_VIS_MODE_LABELS: tuple[str, ...] = (
    "OFF",
    "D435 3D Scan+Frustum+PiP",
    "D435 Scan+3D Heightmap+PiP",
    "3D Heightmap+Frustum+PiP",
)


def _make_turbo_lut() -> np.ndarray:
    """Precompute a (256, 3) uint8 RGB LUT (deep blue -> cyan -> green -> yellow -> red/orange)."""
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    r_vals = np.array([24.0, 0.0, 40.0, 250.0, 225.0], dtype=np.float64)
    g_vals = np.array([38.0, 175.0, 210.0, 215.0, 45.0], dtype=np.float64)
    b_vals = np.array([120.0, 225.0, 105.0, 40.0, 30.0], dtype=np.float64)
    t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    lut = np.stack(
        [np.interp(t, stops, r_vals), np.interp(t, stops, g_vals), np.interp(t, stops, b_vals)],
        axis=-1,
    )
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


def _colorize_image_u8(
    norm01: np.ndarray,
    lut: np.ndarray,
    scale: int,
    border_rgb: tuple[int, int, int] = (235, 235, 235),
) -> np.ndarray:
    """Map [0, 1] image through uint8 LUT, nearest-upscale, and draw a 2px border."""
    idx = np.clip(np.round(np.clip(norm01, 0.0, 1.0) * 255.0), 0, 255).astype(np.int32)
    rgb = lut[idx]
    up = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1).copy()
    if up.shape[0] >= 4 and up.shape[1] >= 4:
        b_col = np.asarray(border_rgb, dtype=np.uint8)
        up[:2, :, :] = b_col
        up[-2:, :, :] = b_col
        up[:, :2, :] = b_col
        up[:, -2:, :] = b_col
    return up


def _update_depth_vis_3d(
    viewer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    depth_m: np.ndarray,
    pred_h: np.ndarray | None,
    vis_mode: int,
    yaw: float,
) -> None:
    """Populate viewer.user_scn with D435 camera frustum, 3D depth hits, and 3D neural heightmap.

    Caller must hold viewer.lock() when viewer is active.
    """
    scn = getattr(viewer, "user_scn", viewer)
    if scn is None:
        return
    if vis_mode == 0 or cam_id < 0 or depth_m is None:
        scn.ngeom = 0
        return

    n = 0
    max_n = int(scn.maxgeom)
    eye3 = np.eye(3, dtype=np.float64).reshape(-1)

    def add_line(p0: np.ndarray, p1: np.ndarray, rgba: tuple[float, float, float, float], width: float = 2.5) -> None:
        nonlocal n
        if n >= max_n:
            return
        g = scn.geoms[n]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_LINE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            eye3,
            np.asarray(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_LINE,
            float(width),
            np.asarray(p0, dtype=np.float64),
            np.asarray(p1, dtype=np.float64),
        )
        n += 1

    def add_sphere(pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
        nonlocal n
        if n >= max_n:
            return
        g = scn.geoms[n]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([float(radius), 0.0, 0.0], dtype=np.float64),
            np.asarray(pos, dtype=np.float64),
            eye3,
            np.asarray(rgba, dtype=np.float32),
        )
        n += 1

    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()
    h_img, w_img = depth_m.shape
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * h_img / math.tan(0.5 * fovy_rad)
    fx = fy

    if vis_mode in (1, 2, 3):
        corners_uv = ((0.0, 0.0), (float(w_img), 0.0), (float(w_img), float(h_img)), (0.0, float(h_img)))
        rays_w = [
            np.array([(u - 0.5 * w_img) / fx, -(v - 0.5 * h_img) / fy, -1.0], dtype=np.float64) @ cam_rot.T
            for u, v in corners_uv
        ]
        near_pts = [cam_pos + 0.18 * r for r in rays_w]
        far_pts = [cam_pos + 1.80 * r for r in rays_w]
        for k in range(4):
            add_line(cam_pos, far_pts[k], (0.0, 0.95, 1.0, 1.0), width=2.0)
            add_line(far_pts[k], far_pts[(k + 1) % 4], (0.0, 0.95, 1.0, 1.0), width=2.0)
            add_line(near_pts[k], near_pts[(k + 1) % 4], (1.0, 0.45, 0.2, 1.0), width=2.0)

    if vis_mode in (1, 2):
        u_idx = np.arange(0, w_img, 3, dtype=np.float64)[None, :]
        v_idx = np.arange(0, h_img, 3, dtype=np.float64)[:, None]
        d_sub = depth_m[::3, ::3].astype(np.float64)
        x_cam = (u_idx + 0.5 - 0.5 * w_img) / fx * d_sub
        y_cam = -(v_idx + 0.5 - 0.5 * h_img) / fy * d_sub
        z_cam = -d_sub
        pts_w = cam_pos + np.stack([x_cam, y_cam, z_cam], axis=-1) @ cam_rot.T
        valid = np.isfinite(d_sub) & (d_sub >= NEAR_CLIP) & (d_sub <= 2.40)
        ys_v, xs_v = np.nonzero(valid)
        for vi, ui in zip(ys_v, xs_v):
            t_d = float(np.clip((d_sub[vi, ui] - 0.25) / 1.80, 0.0, 1.0))
            if t_d < 0.5:
                s = t_d * 2.0
                rgba = (1.0 - s, 0.85 + 0.10 * s, 0.10 + 0.90 * s, 1.0)
            else:
                s = (t_d - 0.5) * 2.0
                rgba = (0.15 * s, 0.95 - 0.50 * s, 1.0, 1.0)
            add_sphere(pts_w[vi, ui], 0.012, rgba)

    if vis_mode in (2, 3) and pred_h is not None:
        nx, ny = pred_h.shape
        xs_loc = np.linspace(-0.45, 1.15, nx, dtype=np.float64)
        ys_loc = np.linspace(-0.50, 0.50, ny, dtype=np.float64)
        xg, yg = np.meshgrid(xs_loc, ys_loc, indexing="ij")
        bx, by, bz = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
        cy, sy = math.cos(yaw), math.sin(yaw)
        wx = bx + cy * xg - sy * yg
        wy = by + sy * xg + cy * yg
        ph_arr = pred_h.astype(np.float64)
        wz = bz + ph_arr
        for ix in range(nx):
            for iy in range(ny):
                val = ph_arr[ix, iy]
                if not math.isfinite(val):
                    continue
                if val > -0.22:
                    rgba = (1.0, 0.78, 0.15, 1.0)
                elif val >= -0.42:
                    rgba = (0.15, 0.95, 0.35, 1.0)
                else:
                    rgba = (0.95, 0.20, 0.45, 1.0)
                add_sphere(np.array([wx[ix, iy], wy[ix, iy], wz[ix, iy]], dtype=np.float64), 0.010, rgba)

    scn.ngeom = n


def _update_depth_vis_2d_pip(
    viewer,
    depth_m: np.ndarray,
    pred_h: np.ndarray | None,
    lut: np.ndarray,
    vis_mode: int,
) -> None:
    """Update top-right D435 depth & reconstructed local heightmap 2D PiP panels outside viewer.lock()."""
    try:
        if vis_mode == 0 or depth_m is None:
            viewer.clear_images()
            return
        vp = viewer.viewport
        if vp is None or vp.width < 320 or vp.height < 360:
            return

        d_vis = _colorize_image_u8(1.0 - normalize_depth(depth_m), lut, scale=4)
        d_h, d_w = d_vis.shape[0], d_vis.shape[1]
        d_rect = mujoco.MjrRect(int(vp.width) - d_w - 16, int(vp.height) - d_h - 16, d_w, d_h)
        images = [(d_rect, d_vis)]

        if pred_h is not None:
            h_oriented = np.flipud(np.fliplr(pred_h))
            h_norm = np.clip((h_oriented - (-0.85)) / (0.25 - (-0.85)), 0.0, 1.0)
            h_vis = _colorize_image_u8(h_norm, lut, scale=5)
            nx, ny = pred_h.shape
            ix0 = int(round((0.0 - (-0.45)) / (1.15 - (-0.45)) * max(1, nx - 1)))
            iy0 = int(round((0.0 - (-0.50)) / (0.50 - (-0.50)) * max(1, ny - 1)))
            mr = (nx - 1 - ix0) * 5 + 2
            mc = (ny - 1 - iy0) * 5 + 2
            r0, r1 = max(0, mr - 1), min(h_vis.shape[0], mr + 2)
            c0, c1 = max(0, mc - 1), min(h_vis.shape[1], mc + 2)
            h_vis[r0:r1, c0:c1] = np.array([255, 40, 40], dtype=np.uint8)
            p_h, p_w = h_vis.shape[0], h_vis.shape[1]
            p_rect = mujoco.MjrRect(int(vp.width) - p_w - 16, int(vp.height) - d_h - 16 - 12 - p_h, p_w, p_h)
            images.append((p_rect, h_vis))

        viewer.set_images(images)
    except Exception:
        pass


def infer_memory_dim(policy: torch.jit.ScriptModule) -> int:
    try:
        return int(policy.memory_gru.weight_hh_l0.shape[1])
    except Exception:
        return 96


def infer_hist_len(policy: torch.jit.ScriptModule) -> int:
    try:
        hist_len_attr = getattr(policy, "hist_len", None)
        if hist_len_attr is not None:
            return max(1, int(hist_len_attr))
    except Exception:
        pass
    try:
        hist_dim = int(next(iter(policy.proprio_estimator.parameters())).shape[1])
        if hist_dim >= 45 and hist_dim % 45 == 0:
            return hist_dim // 45
    except Exception:
        pass
    return 4


def infer_obs_dim(policy: torch.jit.ScriptModule, mem_dim: int) -> int:
    try:
        obs_dim_attr = getattr(policy, "obs_dim", None)
        if obs_dim_attr is not None and int(obs_dim_attr) in (45, 47):
            return int(obs_dim_attr)
    except Exception:
        pass
    try:
        in_dim = int(next(iter(policy.actor.parameters())).shape[1])
        prop_lat_dim = 0
        if hasattr(policy, "proprio_encoder"):
            try:
                prop_lat_dim = int(list(policy.proprio_encoder.parameters())[-1].shape[0])
            except Exception:
                prop_lat_dim = 0
        obs_dim = in_dim - 7 - prop_lat_dim - mem_dim
        if obs_dim in (45, 47):
            return obs_dim
    except Exception:
        pass
    return 45


def _ramp_cmd_step(cur_cmd: np.ndarray, tgt_cmd: np.ndarray, dt: float = 0.02) -> np.ndarray:
    is_stop = (abs(float(tgt_cmd[0])) < 1e-4) and (abs(float(tgt_cmd[1])) < 1e-4) and (abs(float(tgt_cmd[2])) < 1e-4)
    rates = np.array([4.0, 4.0, 4.0], dtype=np.float32) if is_stop else np.array([2.5, 2.0, 3.0], dtype=np.float32)
    max_d = rates * float(dt)
    return cur_cmd + np.clip(tgt_cmd - cur_cmd, -max_d, max_d)


def build_phase_vec(
    pstep: int,
    cmd: np.ndarray,
    q_rel: np.ndarray | None = None,
    freq: float = 1.85,
    dt: float = 0.02,
    thigh_dev_thr: float = 0.35,
) -> np.ndarray:
    moving = (math.hypot(float(cmd[0]), float(cmd[1])) > 0.08) or (abs(float(cmd[2])) > 0.10)
    split_hold = (
        q_rel is not None
        and float(abs(q_rel[1]) + abs(q_rel[4]) + abs(q_rel[7]) + abs(q_rel[10])) > thigh_dev_thr
    )
    if not (moving or split_hold):
        return np.zeros(2, dtype=np.float32)
    phi = (2.0 * math.pi * freq * (pstep * dt)) % (2.0 * math.pi)
    return np.array([math.sin(phi), math.cos(phi)], dtype=np.float32)


FLAT_SHOWCASE_SCHEDULE: tuple[tuple[float, float, tuple[float, float, float], str], ...] = (
    (0.0, 3.0, (0.0, 0.0, 0.0), "STILL [0.0, 0.0, 0.0]"),
    (3.0, 9.0, (0.6, 0.0, 0.0), "STRAIGHT 0.6 m/s [0.6, 0.0, 0.0]"),
    (9.0, 15.0, (0.8, 0.0, 0.0), "STRAIGHT 0.8 m/s [0.8, 0.0, 0.0]"),
    (15.0, 17.0, (0.0, 0.0, 0.0), "STILL [0.0, 0.0, 0.0]"),
    (17.0, 23.0, (0.0, 0.0, 0.8), "YAW LEFT +0.8 rad/s [0.0, 0.0, +0.8]"),
    (23.0, 25.0, (0.0, 0.0, 0.0), "STILL [0.0, 0.0, 0.0]"),
    (25.0, 31.0, (0.0, 0.0, -0.8), "YAW RIGHT -0.8 rad/s [0.0, 0.0, -0.8]"),
    (31.0, 34.0, (0.0, 0.0, 0.0), "STILL [0.0, 0.0, 0.0]"),
)


def showcase_cmd_for_step(step_rel: int, dt: float = 0.02) -> tuple[np.ndarray, str]:
    """Return the flat showcase command and phase label for a relative policy step."""
    cycle_steps = int(round(34.0 / dt))
    t = ((step_rel % cycle_steps) * dt) + 1e-9
    for t_start, t_end, cmd_xyz, label in FLAT_SHOWCASE_SCHEDULE:
        if t_start <= t < t_end:
            return np.array(cmd_xyz, dtype=np.float32), label
    return np.zeros(3, dtype=np.float32), "STILL [0.0, 0.0, 0.0]"


def main():
    parser = argparse.ArgumentParser(description="MuJoCo D435 Depth Sim2Sim & Strict Auditor for Go2 MGDP.")
    parser.add_argument("--policy", type=str, required=True, help="Path to exported TorchScript policy_deploy.pt.")
    parser.add_argument("--scene", type=str, default="robocon_stones", choices=["flat", "stairs", "robocon_stones", "mixed"])
    parser.add_argument("--duration", type=float, default=6.0, help="Simulation duration in seconds (<=0 for unlimited in GUI).")
    parser.add_argument("--cmd_vx", type=float, default=0.5, help="Forward velocity command (m/s).")
    parser.add_argument("--cmd_vy", type=float, default=0.0, help="Lateral velocity command (m/s).")
    parser.add_argument("--cmd_wz", type=float, default=0.0, help="Yaw rate command (rad/s).")
    parser.add_argument("--heading_hold", action="store_true", help="Close yaw loop toward heading=0.")
    parser.add_argument("--pit_depth", type=float, default=0.10, help="Robocon stone/pit height in meters (0.10=1:1, 0.50=deep anti-cheat).")
    parser.add_argument("--mirror_stones", action="store_true", help="Mirror robocon_stones Y layout (0.80 - y) to verify left-right symmetry.")
    parser.add_argument("--init_dx", type=float, default=0.0, help="Initial X offset (m) for robustness testing.")
    parser.add_argument("--init_dy", type=float, default=0.0, help="Initial Y offset (m) for robustness testing.")
    parser.add_argument("--init_yaw_deg", type=float, default=0.0, help="Initial yaw offset (deg) for robustness testing.")
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=56)
    parser.add_argument("--headless", action="store_true", help="Run without interactive MuJoCo viewer.")
    parser.add_argument(
        "--keyboard",
        action="store_true",
        help="Start in interactive keyboard teleop mode (standstill start, unlimited duration until window closed, conflict-free keys, on-screen HUD).",
    )
    parser.add_argument(
        "--vis_depth",
        action="store_true",
        help="Enable real-time 3D D435 depth scan, camera FOV frustum, and 2D depth+heightmap PiP overlay in MuJoCo GUI.",
    )
    parser.add_argument(
        "--vis_depth_mode",
        type=int,
        default=-1,
        choices=[-1, 0, 1, 2, 3],
        help="Initial depth vis mode: 0=OFF, 1=D435 3D Scan+Frustum+PiP, 2=D435 Scan+3D Heightmap+PiP, 3=3D Heightmap+Frustum+PiP (-1: 1 if --vis_depth else 0).",
    )
    parser.add_argument("--foot_contact", type=str, default="rigid", choices=["rigid", "rubber", "xml"], help="Foot contact model: rigid (~1.6mm concrete), rubber (~3mm elastomer), xml (legacy go2.xml 14mm soft sink).")
    parser.add_argument("--flat_showcase", action="store_true", help="Loop through flat verification sequence (0.0 -> 0.6 -> 0.8 -> +0.8 -> -0.8) continuously in GUI.")
    parser.add_argument("--no_cmd_ramp", action="store_true", help="Disable smooth acceleration ramp in manual keyboard teleop.")
    parser.add_argument("--save_panel", type=str, default="", help="Optional prefix to save MuJoCo depth/height PNG.")
    parser.add_argument(
        "--keep_shadows",
        action="store_true",
        help="Keep 4096 shadow maps and ground reflections in MuJoCo GUI (disabled by default in GUI for ~3x faster Intel Mesa 2K rendering).",
    )
    parser.add_argument(
        "--keep_nv_offload",
        action="store_true",
        help="Keep __NV_PRIME_RENDER_OFFLOAD / __GLX_VENDOR_LIBRARY_NAME for GUI viewer (disabled by default to avoid Xorg Reverse PRIME HDMI freezes).",
    )
    args = parser.parse_args()

    model, init_pos, surface_z = build_scene_model(
        args.scene, pit_depth=args.pit_depth, foot_contact=args.foot_contact, mirror_stones=args.mirror_stones
    )
    if not args.headless and not args.keep_shadows:
        model.mat_reflectance[:] = 0.0
        model.light_castshadow[:] = 0
    if not args.headless and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)

    init_pos = init_pos + np.array([args.init_dx, args.init_dy, 0.0], dtype=np.float64)
    yaw0 = math.radians(args.init_yaw_deg)
    data.qpos[0:3] = init_pos
    data.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
    data.qpos[7:19] = DEFAULT_ANGLES
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    renderer.enable_depth_rendering()

    init_depth = render_d435_depth_m(renderer, data)
    ch, cw = args.height // 2, args.width // 2
    print(
        f"[MuJoCo D435 Check] scene={args.scene} | shape={init_depth.shape} | "
        f"top={init_depth[0, cw]:.3f}m center={init_depth[ch, cw]:.3f}m bot={init_depth[-1, cw]:.3f}m"
    )
    d435_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth")
    last_depth_m = init_depth.copy()
    turbo_lut = _make_turbo_lut()

    policy = torch.jit.load(args.policy, map_location="cpu").eval()
    mem_dim = infer_memory_dim(policy)
    obs_dim = infer_obs_dim(policy, mem_dim)
    hist_len = infer_hist_len(policy)
    cmd = np.array([args.cmd_vx, args.cmd_vy, args.cmd_wz], dtype=np.float32)

    decimation = 10  # 0.002 * 10 = 0.02 s (50 Hz)
    cam_interval = 5  # 10 Hz
    total_policy_steps = int(args.duration / 0.02)

    last_action = np.zeros(12, dtype=np.float32)
    hist_queue: deque[np.ndarray] = deque(maxlen=hist_len)
    ramped_manual_cmd = np.zeros(3, dtype=np.float32)
    init_norm = normalize_depth(init_depth)
    depth_stack = np.stack([init_norm, init_norm], axis=0)
    gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
    mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)
    last_pred_h: np.ndarray | None = None

    # Real MuJoCo contact ID mappings for strict Robocon & Trot gait auditing (exact foot sphere geoms!)
    leg_names = ("FL", "FR", "RL", "RR")
    foot_gids = {l: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, l) for l in leg_names}
    foot_gid_to_leg = {gid: l for l, gid in foot_gids.items() if gid >= 0}
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    hip_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_hip") for l in leg_names}
    thigh_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh") for l in leg_names}
    calf_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_calf") for l in leg_names}

    init_manual = bool(args.keyboard and not args.headless)
    init_manual_cmd = np.zeros(3, dtype=np.float32) if init_manual else cmd.copy()
    init_vis_mode = args.vis_depth_mode if args.vis_depth_mode >= 0 else (1 if args.vis_depth else 0)
    ctrl_lock = threading.Lock()
    ctrl_state = {
        "manual": init_manual,
        "manual_cmd": init_manual_cmd,
        "active_cmd": init_manual_cmd.copy(),
        "reset_showcase": False,
        "reset_req": False,
        "cur_zone_idx": 0,
        "heading_assist": False,
        "heading_target": 0.0,
        "current_yaw": 0.0,
        "vis_mode": init_vis_mode,
        "vis_dirty": True,
        "cur_step": 0,
        "showcase_start_step": 0,
    }

    zone_key_map = {54: 0, 296: 0, 55: 1, 297: 1, 56: 2, 298: 2, 57: 3, 299: 3, 300: 4}
    wz_step = 0.25 if args.keyboard else 0.4
    wz_max = 1.0 if args.keyboard else 1.2

    def on_key(keycode: int) -> None:
        with ctrl_lock:
            if keycode == 257:  # Enter
                if args.keyboard:
                    ctrl_state["manual"] = True
                    ctrl_state["manual_cmd"][:] = 0.0
                    print("[Manual] STOP -> cmd=[+0.00, +0.00, +0.00]", flush=True)
                else:
                    ctrl_state["manual"] = False
                    ctrl_state["reset_showcase"] = True
                    if args.flat_showcase:
                        print("[Control] Enter pressed -> resumed auto --flat_showcase loop", flush=True)
                    else:
                        print(
                            f"[Control] Enter pressed -> restored CLI cmd [{cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f}]",
                            flush=True,
                        )
                return

            if keycode in (260, 295):  # Insert / F6
                ctrl_state["reset_req"] = True
                ctrl_state["manual"] = True
                ctrl_state["manual_cmd"][:] = 0.0
                zname = MIXED_ZONES[int(ctrl_state["cur_zone_idx"])][1] if args.scene == "mixed" else args.scene
                print(f"[Reset] Teleporting to zone start: {zname}", flush=True)
                return

            if keycode in zone_key_map:
                if args.scene != "mixed":
                    return
                zidx = zone_key_map[keycode]
                ctrl_state["cur_zone_idx"] = zidx
                ctrl_state["reset_req"] = True
                ctrl_state["manual"] = True
                ctrl_state["manual_cmd"][:] = 0.0
                zid, zname, _, _ = MIXED_ZONES[zidx]
                print(f"[Warp] Zone {zid}: {zname}", flush=True)
                return

            if keycode == 301:  # F12
                ctrl_state["heading_assist"] = not bool(ctrl_state["heading_assist"])
                ctrl_state["heading_target"] = float(ctrl_state["current_yaw"])
                state_s = "ON" if ctrl_state["heading_assist"] else "OFF"
                print(
                    f"[HeadingAssist] {state_s} (target_yaw={math.degrees(ctrl_state['heading_target']):+.1f} deg)",
                    flush=True,
                )
                return

            if keycode in (267, 332):  # PageDown / KP_*
                next_mode = (int(ctrl_state["vis_mode"]) + 1) % len(DEPTH_VIS_MODE_LABELS)
                ctrl_state["vis_mode"] = next_mode
                ctrl_state["vis_dirty"] = True
                print(f"[DepthVis] Mode {next_mode}: {DEPTH_VIS_MODE_LABELS[next_mode]}", flush=True)
                return

            vel_keys = (265, 328, 264, 322, 263, 324, 262, 326, 268, 327, 269, 329, 261, 320, 325)
            if (not args.keyboard) and keycode == 48:
                vel_keys = vel_keys + (48,)
            if keycode not in vel_keys:
                return

            if not ctrl_state["manual"]:
                ctrl_state["manual_cmd"] = ctrl_state["active_cmd"].copy()
                ctrl_state["manual"] = True

            mc = ctrl_state["manual_cmd"]
            if keycode in (265, 328):  # Up / KP_8
                mc[0] = float(np.clip(round(float(mc[0]) + 0.2, 2), -0.8, 1.3))
            elif keycode in (264, 322):  # Down / KP_2
                mc[0] = float(np.clip(round(float(mc[0]) - 0.2, 2), -0.8, 1.3))
            elif keycode in (263, 324):  # Left / KP_4
                mc[2] = float(np.clip(round(float(mc[2]) + wz_step, 2), -wz_max, wz_max))
            elif keycode in (262, 326):  # Right / KP_6
                mc[2] = float(np.clip(round(float(mc[2]) - wz_step, 2), -wz_max, wz_max))
            elif keycode in (268, 327):  # Home / KP_7
                mc[1] = float(np.clip(round(float(mc[1]) + 0.2, 2), -0.4, 0.4))
            elif keycode in (269, 329):  # End / KP_9
                mc[1] = float(np.clip(round(float(mc[1]) - 0.2, 2), -0.4, 0.4))
            elif keycode in (261, 320, 325, 48):  # Delete / KP_0 / KP_5 / '0'(legacy)
                mc[:] = 0.0
            print(f"[Manual] cmd=[{mc[0]:+.2f}, {mc[1]:+.2f}, {mc[2]:+.2f}]", flush=True)

    viewer = None
    if not args.headless:
        if not args.keep_nv_offload and os.environ.get("MGDP_KEEP_NV_OFFLOAD") != "1":
            removed = [
                k for k in ("__NV_PRIME_RENDER_OFFLOAD", "__GLX_VENDOR_LIBRARY_NAME") if os.environ.pop(k, None) is not None
            ]
            if removed:
                print(
                    f"[Display Guard] Unset {','.join(removed)} for MuJoCo GUI viewer to prevent Xorg Reverse PRIME HDMI freeze "
                    "(pass --keep_nv_offload to override).",
                    flush=True,
                )
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(
            model,
            data,
            key_callback=on_key,
            show_left_ui=not args.keyboard,
            show_right_ui=not args.keyboard,
        )
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = base_bid
        viewer.cam.distance = 2.6 if args.keyboard else 2.0
        viewer.cam.elevation = -22.0 if args.keyboard else -18.0
        viewer.cam.azimuth = 0.0 if args.keyboard else 135.0
        if args.keyboard:
            print(
                "[Keyboard Teleop] Up/Down(KP8/2): vx +-0.2 | Left/Right(KP4/6): wz +-0.25 | "
                "Home/End(KP7/9): vy +-0.2 | Enter/Del/KP0/KP5: STOP | Ins/F6: Reset | "
                f"6/7/8/9/F11 (F7-F11): Zones | F12: HeadingAssist | PgDn(KP*): DepthVis={DEPTH_VIS_MODE_LABELS[init_vis_mode]}",
                flush=True,
            )
        else:
            print(
                "[Controls] Arrow Up/Down: vx +-0.2 | Left/Right: wz +-0.4 | 0/KP0: standstill | "
                f"Enter: resume auto showcase | PgDn: DepthVis={DEPTH_VIS_MODE_LABELS[init_vis_mode]}",
                flush=True,
            )

    stone_gids: dict[int, int] = {}
    plat0_gid, plat1_gid = -1, -1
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

    # Telemetry accumulators
    vx_samples: list[float] = []
    z_samples: list[float] = []
    roll_samples: list[float] = []
    pitch_samples: list[float] = []
    yaw_samples: list[float] = []
    trot_diag_steps = 0
    all4_steps = 0
    gait_eval_steps = 0
    air_timers = {l: 0.0 for l in leg_names}
    completed_air_times: list[float] = []
    prev_in_contact = {l: True for l in leg_names}
    last_vis_mode_pip = -1

    # Robocon & Stairs strict non-foot contact and progress counters
    stones_top: set[int] = set()
    stones_any: set[int] = set()
    zone_steps = 0
    floor_1foot_steps = 0
    floor_2foot_steps = 0
    leg_floor_steps = {l: 0 for l in leg_names}
    leg_air_times = {l: [] for l in leg_names}
    tau_sat_count = 0
    tau_total_count = 0
    base_hit_steps = 0
    hip_hit_steps = 0
    thigh_hit_steps = 0
    calf_hit_steps = 0
    ghost_nonfoot_steps = 0
    reach_t: float | None = None
    stairs_top_reached = False
    stairs_top_t: float | None = None
    stairs_max_x = float(init_pos[0])
    stairs_max_z = float(init_pos[2])
    stairs_max_dy = 0.0
    stairs_x_hist: deque[tuple[float, float]] = deque()
    stagnation_cur_s = 0.0
    max_stagnation_s = 0.0
    fell = False

    base_surface_z = float(surface_z)
    steps_run = 0
    last_showcase_label = ""
    next_wall_t = time.perf_counter()
    unlimited = (args.flat_showcase or args.keyboard or args.duration <= 0.0) and (not args.headless)
    step_iter = itertools.count(0) if unlimited else range(total_policy_steps)

    try:
        for pstep in step_iter:
            if viewer is not None and not viewer.is_running():
                break
            steps_run = pstep + 1

            with ctrl_lock:
                reset_req = bool(ctrl_state["reset_req"])
                cur_zone_idx = int(ctrl_state["cur_zone_idx"])
                if reset_req:
                    ctrl_state["reset_req"] = False
                    ctrl_state["heading_target"] = 0.0
                    ctrl_state["current_yaw"] = 0.0

            if reset_req:
                if args.scene == "mixed":
                    _, _, t_pos, target_sz = MIXED_ZONES[cur_zone_idx]
                    target_pos = np.array(t_pos, dtype=np.float64)
                else:
                    target_pos = init_pos.copy()
                    target_sz = base_surface_z
                lock_ctx = viewer.lock() if viewer is not None else contextlib.nullcontext()
                with lock_ctx:
                    data.qpos[0:3] = target_pos
                    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                    data.qpos[7:19] = DEFAULT_ANGLES
                    data.qvel[:] = 0.0
                    data.ctrl[:] = 0.0
                    mujoco.mj_forward(model, data)
                    if viewer is not None and args.keyboard:
                        viewer.cam.azimuth = 0.0
                last_action = np.zeros(12, dtype=np.float32)
                hist_queue.clear()
                ramped_manual_cmd[:] = 0.0
                gru_hidden = torch.zeros((1, 1, mem_dim), dtype=torch.float32)
                mem_tok = torch.zeros((1, mem_dim), dtype=torch.float32)
                last_pred_h = None
                d_m_reset = render_d435_depth_m(renderer, data)
                last_depth_m = d_m_reset
                d_reset = normalize_depth(d_m_reset)
                depth_stack[0] = d_reset
                depth_stack[1] = d_reset
                surface_z = float(target_sz)
                fell = False
                next_wall_t = time.perf_counter()
                with ctrl_lock:
                    ctrl_state["vis_dirty"] = True

            w, x, y, z = data.qpos[3:7]
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            with ctrl_lock:
                ctrl_state["current_yaw"] = yaw
                if ctrl_state["reset_showcase"]:
                    ctrl_state["showcase_start_step"] = pstep
                    ctrl_state["reset_showcase"] = False
                    last_showcase_label = ""
                is_manual = bool(ctrl_state["manual"])
                manual_cmd_snap = ctrl_state["manual_cmd"].copy()
                showcase_start = int(ctrl_state["showcase_start_step"])
                heading_assist = bool(ctrl_state["heading_assist"])
                heading_target = float(ctrl_state["heading_target"])
                cur_zone_idx = int(ctrl_state["cur_zone_idx"])

            if is_manual:
                if args.no_cmd_ramp:
                    ramped_manual_cmd = manual_cmd_snap.copy()
                else:
                    ramped_manual_cmd = _ramp_cmd_step(ramped_manual_cmd, manual_cmd_snap, dt=0.02)
                step_cmd = ramped_manual_cmd.copy()
                if heading_assist:
                    if abs(float(manual_cmd_snap[2])) > 1e-3:
                        heading_target = yaw
                        with ctrl_lock:
                            ctrl_state["heading_target"] = yaw
                    elif abs(float(step_cmd[0])) > 0.05 or abs(float(step_cmd[1])) > 0.05:
                        yaw_err = math.atan2(math.sin(yaw - heading_target), math.cos(yaw - heading_target))
                        step_cmd[2] = float(np.clip(-0.6 * yaw_err, -0.6, 0.6))
                last_showcase_label = ""
            elif args.flat_showcase:
                step_cmd, showcase_label = showcase_cmd_for_step(pstep - showcase_start)
                if showcase_label != last_showcase_label:
                    print(f"[Showcase] t={pstep * 0.02:.2f}s -> {showcase_label}", flush=True)
                    last_showcase_label = showcase_label
            else:
                step_cmd = cmd.copy()
                if args.heading_hold:
                    step_cmd[2] = float(np.clip(-0.5 * yaw, -0.60, 0.60))

            with ctrl_lock:
                ctrl_state["active_cmd"] = step_cmd.copy()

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
            if obs_dim == 47:
                obs = np.concatenate([obs45, build_phase_vec(pstep, step_cmd, q_rel=q_rel)], axis=0)
            else:
                obs = obs45

            do_vis = (pstep % cam_interval == 0)
            if do_vis:
                d_m = render_d435_depth_m(renderer, data)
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
            if do_vis:
                last_pred_h = pred_h[0, 0].numpy()

            last_action = act_t[0].numpy().astype(np.float32)
            q_target = DEFAULT_ANGLES + last_action * ACTION_SCALE

            step_contact_legs: set[str] = set()
            step_floor_legs: set[str] = set()
            step_base_hit = False
            step_hip_hit = False
            step_thigh_hit = False
            step_calf_hit = False
            step_ghost_nonfoot = False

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
                        step_contact_legs.add(leg)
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
                        else:
                            step_ghost_nonfoot = True

            if pstep >= 25:
                vx_samples.append(float(data.qvel[0]))
                z_samples.append(float(data.qpos[2]))
                w, x, y, z = data.qpos[3:7]
                roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
                yaw_now = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                roll_samples.append(abs(math.degrees(roll)))
                pitch_samples.append(abs(math.degrees(pitch)))
                yaw_samples.append(abs(math.degrees(yaw_now)))
                if (data.qpos[2] - surface_z) < 0.14 or abs(math.degrees(roll)) > 65.0 or abs(math.degrees(pitch)) > 65.0:
                    fell = True

                # Trot gait telemetry
                gait_eval_steps += 1
                c_fl = "FL" in step_contact_legs
                c_fr = "FR" in step_contact_legs
                c_rl = "RL" in step_contact_legs
                c_rr = "RR" in step_contact_legs
                if (c_fl and c_rr and not c_fr and not c_rl) or (c_fr and c_rl and not c_fl and not c_rr):
                    trot_diag_steps += 1
                if c_fl and c_fr and c_rl and c_rr:
                    all4_steps += 1
                for l in leg_names:
                    in_c = l in step_contact_legs
                    if not in_c:
                        air_timers[l] += 0.02
                    elif not prev_in_contact[l] and air_timers[l] >= 0.04:
                        completed_air_times.append(air_timers[l])
                        leg_air_times[l].append(air_timers[l])
                        air_timers[l] = 0.0
                    else:
                        air_timers[l] = 0.0
                    prev_in_contact[l] = in_c

            if args.scene == "robocon_stones":
                bx = float(data.qpos[0])
                if reach_t is None and bx >= 2.95:
                    reach_t = round(pstep * 0.02, 2)
                if pstep >= 25:
                    zone_steps += 1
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
                    if step_ghost_nonfoot:
                        ghost_nonfoot_steps += 1
            elif args.scene == "stairs":
                bx = float(data.qpos[0])
                by = float(data.qpos[1])
                bz = float(data.qpos[2])
                t_s = pstep * 0.02
                stairs_max_x = max(stairs_max_x, bx)
                stairs_max_z = max(stairs_max_z, bz)
                stairs_max_dy = max(stairs_max_dy, abs(by - init_pos[1]))
                if step_base_hit:
                    base_hit_steps += 1
                if step_hip_hit:
                    hip_hit_steps += 1
                if step_thigh_hit:
                    thigh_hit_steps += 1
                if step_calf_hit:
                    calf_hit_steps += 1
                if step_ghost_nonfoot:
                    ghost_nonfoot_steps += 1
                if (not stairs_top_reached) and bx >= 3.20 and bz >= 0.95:
                    stairs_top_reached = True
                    stairs_top_t = round(t_s, 2)
                if pstep >= 50 and (not stairs_top_reached) and float(step_cmd[0]) > 0.25:
                    stairs_x_hist.append((t_s, bx))
                    while stairs_x_hist and (t_s - stairs_x_hist[0][0]) > 1.0001:
                        stairs_x_hist.popleft()
                    if stairs_x_hist and (t_s - stairs_x_hist[0][0]) >= 0.98 and (bx - stairs_x_hist[0][1]) < 0.08:
                        stagnation_cur_s += 0.02
                        max_stagnation_s = max(max_stagnation_s, stagnation_cur_s)
                    else:
                        stagnation_cur_s = 0.0

            if viewer is not None:
                with ctrl_lock:
                    vis_mode_now = int(ctrl_state["vis_mode"])
                    vis_dirty_now = bool(ctrl_state["vis_dirty"])
                    if vis_dirty_now:
                        ctrl_state["vis_dirty"] = False
                if (do_vis and vis_mode_now > 0) or vis_dirty_now:
                    with viewer.lock():
                        _update_depth_vis_3d(
                            viewer,
                            model,
                            data,
                            d435_cam_id,
                            last_depth_m,
                            last_pred_h,
                            vis_mode_now,
                            yaw,
                        )
                if (vis_mode_now > 0 and (do_vis or vis_dirty_now)) or (
                    vis_mode_now == 0 and last_vis_mode_pip != 0
                ):
                    _update_depth_vis_2d_pip(viewer, last_depth_m, last_pred_h, turbo_lut, vis_mode_now)
                    last_vis_mode_pip = vis_mode_now
                if args.keyboard and (pstep % 5 == 0):
                    try:
                        zone_label = MIXED_ZONES[cur_zone_idx][1] if args.scene == "mixed" else args.scene
                        rel_z_now = float(data.qpos[2]) - surface_z
                        v_fwd = math.cos(yaw) * float(data.qvel[0]) + math.sin(yaw) * float(data.qvel[1])
                        ha_str = f"ON ({math.degrees(heading_target):+.0f}d)" if heading_assist else "OFF"
                        dv_str = f"{vis_mode_now}:{DEPTH_VIS_MODE_LABELS[vis_mode_now]}"
                        viewer.set_texts(
                            [
                                (
                                    mujoco.mjtFontScale.mjFONTSCALE_150,
                                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                    "CMD (vx, vy, wz)\nBODY (v_fwd, yaw, rel_z)\nPOS (x, y, z)\nZONE / HEADING_LOCK\nDEPTH_VIS (PgDn)",
                                    f"[{step_cmd[0]:+.2f}, {step_cmd[1]:+.2f}, {step_cmd[2]:+.2f}]\n"
                                    f"{v_fwd:+.2f} m/s | {math.degrees(yaw):+.1f} deg | {rel_z_now:.3f} m\n"
                                    f"({data.qpos[0]:+.2f}, {data.qpos[1]:+.2f}, {data.qpos[2]:.2f})\n"
                                    f"{zone_label} | F12={ha_str}\n"
                                    f"{dv_str}",
                                ),
                                (
                                    mujoco.mjtFontScale.mjFONTSCALE_100,
                                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                    "TELEOP\nSCENE / VIS",
                                    "Up/Dn(KP8/2): vx | Lt/Rt(KP4/6): wz | Home/End(KP7/9): vy | Enter/Del: STOP\n"
                                    "Ins/F6: Reset | 6/7/8/9/F11: Zones | F12: HeadingLock | PgDn: DepthVis | [/]: Cam",
                                ),
                            ]
                        )
                    except Exception:
                        pass
                if pstep == 0 or reset_req:
                    viewer.sync(state_only=False)
                elif vis_mode_now == 0:
                    viewer.sync(state_only=True)
                elif pstep % 2 == 0 or vis_dirty_now:
                    viewer.sync(state_only=True)
                next_wall_t += 0.02
                rem = next_wall_t - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)
                else:
                    next_wall_t = time.perf_counter()

        final_pos = data.qpos[0:3].copy()
        avg_vx = float(np.mean(vx_samples)) if vx_samples else 0.0
        mean_z = float(np.mean(z_samples)) if z_samples else float(final_pos[2])
        max_roll = float(np.max(roll_samples)) if roll_samples else 0.0
        max_pitch = float(np.max(pitch_samples)) if pitch_samples else 0.0
        max_yaw = float(np.max(yaw_samples)) if yaw_samples else 0.0
        trot_ratio = 100.0 * trot_diag_steps / max(1, gait_eval_steps)
        all4_ratio = 100.0 * all4_steps / max(1, gait_eval_steps)
        mean_air = float(np.mean(completed_air_times)) if completed_air_times else 0.0

        tau_sat_pct = 100.0 * tau_sat_count / max(1, tau_total_count)
        extra = f" | trot_diag={trot_ratio:.1f}% all4={all4_ratio:.1f}% air={mean_air:.2f}s(n={len(completed_air_times)}) tau_sat={tau_sat_pct:.2f}%"
        if args.scene == "robocon_stones":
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
            leg_flr_str = "/".join(str(leg_floor_steps[l]) for l in leg_names)
            leg_air_str = "/".join(
                f"{np.mean(leg_air_times[l]):.2f}s" if leg_air_times[l] else "n/a" for l in leg_names
            )
            extra = (
                f" | stones_top={len(stones_top)}/6({sorted(stones_top)}) reached={reached_end}(t={reach_t}s) "
                f"flr1={floor_1foot_steps} flr2={floor_2foot_steps} leg_flr(FL/FR/RL/RR)=({leg_flr_str}) "
                f"leg_air=({leg_air_str}) hits(base/hip/thigh/calf)=({base_hit_steps}/{hip_hit_steps}/{thigh_hit_steps}/{calf_hit_steps}) "
                f"tau_sat={tau_sat_pct:.2f}% mirror={args.mirror_stones} | ROBOCON_PASS={robocon_pass} ZERO_FLOOR={zero_floor_pass}"
            )
        elif args.scene == "stairs":
            stairs_pass = (
                (not fell)
                and stairs_top_reached
                and (base_hit_steps == 0)
                and (hip_hit_steps == 0)
                and (thigh_hit_steps == 0)
                and (calf_hit_steps == 0)
                and (max_stagnation_s < 2.0)
                and (stairs_max_dy <= 0.35)
            )
            extra = (
                f" | top_reached={stairs_top_reached}(t={stairs_top_t}s) max_xz=({stairs_max_x:.2f},{stairs_max_z:.2f})m "
                f"max_|dy|={stairs_max_dy:.3f}m stall={max_stagnation_s:.2f}s "
                f"hits(base/hip/thigh/calf)=({base_hit_steps}/{hip_hit_steps}/{thigh_hit_steps}/{calf_hit_steps}) "
                f"| STAIRS_PASS={stairs_pass}"
            )
        print(
            f"[MuJoCo Sim2Sim] scene={args.scene} | steps={steps_run} ({steps_run * 0.02:.1f}s) | "
            f"dx={final_pos[0]-init_pos[0]:+.3f}m dy={final_pos[1]-init_pos[1]:+.3f}m "
            f"avg_vx={avg_vx:.3f}m/s (cmd={args.cmd_vx:.2f}) "
            f"rel_z={final_pos[2]-surface_z:.3f}m(avg={mean_z-surface_z:.3f}m) "
            f"max_rpy=({max_roll:.1f},{max_pitch:.1f},{max_yaw:.1f})deg fell={fell}{extra}"
        )
        if args.scene == "stairs":
            print(
                f"[MuJoCo Stairs Audit] foot_contact={args.foot_contact} cmd_vx={args.cmd_vx:.2f} | "
                f"top_reached={stairs_top_reached}(t={stairs_top_t}s) max_x={stairs_max_x:.2f}m max_z={stairs_max_z:.2f}m "
                f"max_|dy|={stairs_max_dy:.3f}m max_stall={max_stagnation_s:.2f}s | "
                f"nonfoot_hits=(base:{base_hit_steps}, hip:{hip_hit_steps}, thigh:{thigh_hit_steps}, calf:{calf_hit_steps}) "
                f"ghost_0N={ghost_nonfoot_steps} | fell={fell} STAIRS_PASS={stairs_pass}"
            )

        if args.save_panel and last_pred_h is not None:
            from PIL import Image

            out_p = Path(args.save_panel)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            prefix = str(out_p)
            if prefix.endswith(".png"):
                prefix = prefix[:-4]
            d_u8 = (np.clip(depth_stack[-1], 0, 1) * 255).astype(np.uint8)
            Image.fromarray(d_u8).resize((args.width * 6, args.height * 6), Image.NEAREST).save(f"{prefix}_depth.png")
            nx, ny = last_pred_h.shape
            h_u8 = np.flipud(((np.clip(last_pred_h, -1, 1) + 1.0) * 0.5 * 255).astype(np.uint8))
            scale = max(8, 240 // max(nx, ny))
            Image.fromarray(h_u8).resize((ny * scale, nx * scale), Image.NEAREST).save(f"{prefix}_pred_height.png")
    finally:
        if viewer is not None:
            viewer.close()
            time.sleep(0.25)
        renderer.close()


if __name__ == "__main__":
    main()
