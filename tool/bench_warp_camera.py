"""Stage 0 Benchmark: Verify official Go2 D435 Warp RayCasterCamera geometry, VRAM, and FPS on RTX 4060 8GB.

Usage:
    /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/tool/bench_warp_camera.py --num_envs 512 --height 32 --width 48
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

MGDP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MGDP_ROOT / "source"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Benchmark Warp RayCasterCamera D435 on Unitree Go2.")
parser.add_argument("--num_envs", type=int, default=512, help="Number of parallel Go2 environments.")
parser.add_argument("--height", type=int, default=32, help="Depth image height.")
parser.add_argument("--width", type=int, default=48, help="Depth image width.")
parser.add_argument("--steps", type=int, default=100, help="Number of 50Hz policy steps to time.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from mgdp_lab.assets.go2 import GO2_CFG
from mgdp_lab.sensors.d435_depth import make_go2_d435_camera_cfg


@configclass
class BenchSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
    )
    robot = GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.45, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="yx"),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    d435_camera = make_go2_d435_camera_cfg(
        height=args_cli.height,
        width=args_cli.width,
        update_period=0.10,
    )


def main():
    torch.cuda.reset_peak_memory_stats()
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, render_interval=4, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)

    scene_cfg = BenchSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    # Step once to populate sensor buffers
    robot = scene["robot"]
    cam = scene["d435_camera"]
    hscan = scene["height_scanner"]

    default_pos = robot.data.default_joint_pos.clone()
    robot.set_joint_position_target(default_pos)
    scene.write_data_to_sim()
    sim.step()
    scene.update(dt=0.005)

    # Geometric sanity check on flat floor (z=0)
    depth = cam.data.output["distance_to_image_plane"]  # (N, H, W, 1)
    base_z = robot.data.root_pos_w[:, 2].mean().item()
    cam_z = base_z + 0.07
    expected_center = cam_z / math.sin(math.radians(30.0))
    ch, cw = args_cli.height // 2, args_cli.width // 2
    center_depth = depth[:, ch, cw, 0].mean().item()
    top_depth = depth[:, 0, cw, 0].mean().item()
    bot_depth = depth[:, -1, cw, 0].mean().item()
    # Check height_scanner grid shape
    hs_pts = hscan.data.ray_hits_w.shape[1]

    print("=" * 72)
    print(f"[Geometry Check] base_z={base_z:.3f}m, cam_z={cam_z:.3f}m, pitch=30deg down")
    print(f"  expected_center_depth = {expected_center:.3f} m | measured = {center_depth:.3f} m")
    print(f"  top_row_depth         = {top_depth:.3f} m (should be > center)")
    print(f"  bottom_row_depth      = {bot_depth:.3f} m (should be < center)")
    print(f"  depth_shape={tuple(depth.shape)}, height_scanner_rays={hs_pts}")
    assert abs(center_depth - expected_center) < 0.08, (
        f"Camera pitch check FAILED! expected ~{expected_center:.3f}m, got {center_depth:.3f}m"
    )
    assert top_depth > center_depth > bot_depth, (
        f"Camera vertical orientation FAILED! top={top_depth:.3f}, mid={center_depth:.3f}, bot={bot_depth:.3f}"
    )
    print("  [PASS] D435 camera pitch & frame orientation verified!")

    # Warmup 10 policy steps
    for _ in range(10):
        for _ in range(4):
            robot.set_joint_position_target(default_pos)
            scene.write_data_to_sim()
            sim.step()
        scene.update(dt=0.02)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args_cli.steps):
        for _ in range(4):
            robot.set_joint_position_target(default_pos)
            scene.write_data_to_sim()
            sim.step()
        scene.update(dt=0.02)
        _ = cam.data.output["distance_to_image_plane"]
        _ = hscan.data.ray_hits_w
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    alloc_mb = torch.cuda.memory_allocated() / (1024**2)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    free_b, total_b = torch.cuda.mem_get_info()
    used_gpu_mb = (total_b - free_b) / (1024**2)
    env_steps_per_s = (args_cli.num_envs * args_cli.steps) / dt

    print(
        f"[Perf] num_envs={args_cli.num_envs}, res={args_cli.height}x{args_cli.width}, "
        f"steps={args_cli.steps} in {dt:.2f}s -> {env_steps_per_s:,.0f} env-steps/s "
        f"({args_cli.steps/dt:.1f} policy-iter/s)"
    )
    print(
        f"[VRAM] torch_alloc={alloc_mb:.0f} MB, torch_peak={peak_mb:.0f} MB, "
        f"total_GPU_used={used_gpu_mb:.0f} / {total_b/(1024**2):.0f} MB"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
    os._exit(0)
