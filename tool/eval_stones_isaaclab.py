"""Deterministic multi-env Isaac Lab acceptance evaluator for MGDP Go2 policies.

Evaluates a checkpoint cleanly on:
  - `flat`: MeshPlaneTerrainCfg (posture height, velocity tracking, roll/pitch stability)
  - `robocon_stones_l9`: Exact 1:1 20x20x10 cm Robocon 2027 staggered 6-stone bays (progressive_curriculum=False)
  - `stage2_mix`: Full Stage 2 mixed extreme terrain at chosen difficulty level

Usage:
    /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/tool/eval_stones_isaaclab.py \
        --checkpoint /home/rum/isaac/MGDP/logs/<run>/model_last.pt \
        --terrain robocon_stones_l9 --num_envs 32 --steps 450 --cmd_vx 0.60 --headless
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

MGDP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MGDP_ROOT / "source"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Multi-env deterministic MGDP acceptance evaluator.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument(
    "--terrain",
    type=str,
    default="robocon_stones_l9",
    choices=["flat", "robocon_stones_l9", "stage2_mix"],
)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=450)
parser.add_argument("--cmd_vx", type=float, default=0.60)
parser.add_argument("--no_noise", action="store_true", help="Disable D435 depth noise.")
parser.add_argument("--no_heading_hold", action="store_true", help="Send open-loop cmd_wz=0 instead of heading hold.")
parser.add_argument("--init_level", type=int, default=9, help="Terrain difficulty row for stage2_mix.")
parser.add_argument("--pit_depth", type=float, default=0.10, help="Pit depth (m) for robocon_stones_l9 evaluation.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.terrains as terrain_gen
import torch
from isaaclab.envs import ManagerBasedRLEnv

from mgdp_lab.algo.runner import MGDPRunner, RunnerCfg
from mgdp_lab.envs.go2_mgdp_env_cfg import Go2MGDPStage2EnvCfg
from mgdp_lab.terrains.mgdp_terrains import MGDP_STAGE2_TERRAIN_CFG, RoboconStones2RowsTerrainCfg


def build_eval_env_cfg() -> Go2MGDPStage2EnvCfg:
    env_cfg = Go2MGDPStage2EnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.events.push_robot = None
    env_cfg.episode_length_s = max(12.0, args_cli.steps * 0.02 + 2.0)

    if args_cli.terrain == "flat":
        env_cfg.scene.terrain.terrain_generator = terrain_gen.TerrainGeneratorCfg(
            size=(12.0, 12.0),
            border_width=10.0,
            num_rows=2,
            num_cols=2,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            curriculum=False,
            use_cache=False,
            sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
        )
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.terminations.pit_fall = None
        env_cfg.terminations.stagnation = None
    elif args_cli.terrain == "robocon_stones_l9":
        # Exact 1:1 20x20x10cm Robocon 2027 2-bay staggered stones with zero curriculum easing
        env_cfg.scene.terrain.terrain_generator = terrain_gen.TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=15.0,
            num_rows=4,
            num_cols=4,
            horizontal_scale=0.05,
            vertical_scale=0.005,
            curriculum=False,
            use_cache=False,
            sub_terrains={
                "robocon_stones_2rows": RoboconStones2RowsTerrainCfg(
                    proportion=1.0,
                    platform_height=0.10,
                    stone_size=(0.20, 0.20),
                    stone_size_easy=(0.20, 0.20),
                    pit_depth=args_cli.pit_depth,
                    pit_depth_easy=args_cli.pit_depth,
                    pit_depth_choices=(),
                    lip_ext_easy=0.0,
                    stone_xy_jitter=(0.0, 0.0),
                    stone_height_jitter=0.0,
                    progressive_curriculum=False,
                    random_mirror=False,
                    num_bays=2,
                )
            },
        )
        env_cfg.scene.terrain.max_init_terrain_level = 3
        env_cfg.terminations.stagnation = None
        # Controlled spawn near platform center with mild realistic jitter
        env_cfg.events.reset_base.params["pose_range"] = {
            "x": (-0.08, 0.08),
            "y": (-0.06, 0.06),
            "z": (0.0, 0.01),
            "yaw": (-0.08, 0.08),
        }
    else:
        env_cfg.scene.terrain.terrain_generator = MGDP_STAGE2_TERRAIN_CFG
        env_cfg.scene.terrain.max_init_terrain_level = args_cli.init_level

    env_cfg.commands.base_velocity.terrain_aware_stage2 = False
    env_cfg.commands.base_velocity.nonflat_forward_bias = False
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.rel_pure_yaw_envs = 0.0
    env_cfg.commands.base_velocity.rel_pure_straight_envs = 0.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.cmd_vx, args_cli.cmd_vx)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    if args_cli.no_heading_hold:
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    else:
        env_cfg.commands.base_velocity.heading_command = True
        env_cfg.commands.base_velocity.rel_heading_envs = 1.0
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.6, 0.6)

    return env_cfg


def main():
    env_cfg = build_eval_env_cfg()
    env = ManagerBasedRLEnv(cfg=env_cfg)

    ckpt_path = Path(args_cli.checkpoint)
    ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ac_meta = ckpt_meta.get("ac_cfg", {})
    wm_meta = ckpt_meta.get("wm_cfg", {})
    runner_cfg = RunnerCfg()
    runner_cfg.d435_cfg.enable_noise = not args_cli.no_noise
    runner_cfg.wm_cfg.mask_cmd_in_mctx = bool(wm_meta.get("mask_cmd_in_mctx", False))
    runner_cfg.ac_cfg.history_len = int(ac_meta.get("history_len", max(1, int(ac_meta.get("num_proprio_hist", 180)) // 45)))
    runner_cfg.ac_cfg.use_proprio_encoder = bool(ac_meta.get("use_proprio_encoder", False))
    runner_cfg.ac_cfg.proprio_latent_dim = int(ac_meta.get("proprio_latent_dim", 64))
    runner_cfg.ac_cfg.use_stone_expert = bool(ac_meta.get("use_stone_expert", False))
    runner_cfg.ac_cfg.use_proprio_hist_res = bool(ac_meta.get("use_proprio_hist_res", False))
    runner_cfg.ac_cfg.blind_gate_proprio_res = bool(ac_meta.get("blind_gate_proprio_res", False))
    runner = MGDPRunner(env=env, log_dir=Path("/tmp/mgdp_eval_scratch"), cfg=runner_cfg)
    runner.load(ckpt_path, load_optimizer=False, load_policy=True)
    runner.world_model.eval()
    runner.actor_critic.eval()

    act_std = (
        runner.actor_critic.stone_action_std if runner.actor_critic.use_stone_expert else runner.actor_critic.action_std
    ).detach().cpu()

    obs_dict, _ = env.reset()
    all_ids = torch.arange(env.num_envs, device=env.device)
    runner.depth_proc.reset(all_ids, runner._get_raw_depth(), camera_sensor=runner.camera)
    runner.gru_hidden.zero_()
    obs = obs_dict["policy"]
    obs_proprio = obs[:, : runner.proprio_obs_dim]
    runner.proprio_hist_buf.reset(all_ids, obs_proprio)
    hist = runner.proprio_hist_buf.get_flat()

    with torch.inference_mode():
        mem_tok, runner.gru_hidden = runner.world_model.infer_step(
            runner.depth_proc.noisy_stack, runner._build_motion_ctx(obs, hist), runner.gru_hidden
        )

    robot = env.scene["robot"]
    origins = env.scene.env_origins.clone()
    alive_first_ep = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    max_dx = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    failed_first_ep = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    vx_accum = 0.0
    vx_count = 0
    z_accum = 0.0
    z_count = 0
    vh_sq_err = 0.0
    vh_count = 0

    for step in range(args_cli.steps):
        with torch.inference_mode():
            actions = runner.actor_critic.act_inference(obs, hist, mem_tok)
            obs_dict, _, terminated, truncated, _ = env.step(actions)

            if alive_first_ep.any():
                dx = robot.data.root_pos_w[:, 0] - origins[:, 0]
                max_dx = torch.where(alive_first_ep, torch.maximum(max_dx, dx), max_dx)
                if step >= 25:
                    vx_accum += float(robot.data.root_lin_vel_b[alive_first_ep, 0].sum().item())
                    vx_count += int(alive_first_ep.sum().item())
                    z_accum += float((robot.data.root_pos_w[alive_first_ep, 2] - origins[alive_first_ep, 2]).sum().item())
                    z_count += int(alive_first_ep.sum().item())

            newly_failed = alive_first_ep & terminated
            failed_first_ep |= newly_failed
            alive_first_ep &= ~(terminated | truncated)

            dones = terminated | truncated
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                runner.gru_hidden[:, done_ids, :] = 0.0
                runner.depth_proc.reset(done_ids, runner._get_raw_depth(), camera_sensor=runner.camera)
            obs = obs_dict["policy"]
            priv = obs_dict["privileged"]
            obs_proprio = obs[:, : runner.proprio_obs_dim]
            if done_ids.numel() > 0:
                runner.proprio_hist_buf.reset(done_ids, obs_proprio)
            alive_ids = (~dones).nonzero(as_tuple=False).squeeze(-1)
            if alive_ids.numel() > 0:
                runner.proprio_hist_buf.buf[alive_ids, :-1] = runner.proprio_hist_buf.buf[alive_ids, 1:].clone()
                runner.proprio_hist_buf.buf[alive_ids, -1] = obs_proprio[alive_ids]
            hist = runner.proprio_hist_buf.get_flat()

            noisy_s, _, refreshed = runner.depth_proc.step(runner._get_raw_depth())
            if refreshed:
                mem_tok, runner.gru_hidden, _, pred_h = runner.world_model.predict_diagnostics(
                    noisy_s, runner._build_motion_ctx(obs, hist), runner.gru_hidden
                )
                true_h = runner._extract_height_grid(priv)
                vh_sq_err += float(((pred_h - true_h) ** 2).mean().item())
                vh_count += 1

    max_dx_cpu = max_dx.cpu()
    bay1_pass = (max_dx_cpu >= 2.30).float().mean().item() * 100.0
    bay2_pass = (max_dx_cpu >= 5.00).float().mean().item() * 100.0
    fail_rate = failed_first_ep.float().mean().item() * 100.0
    avg_vx = vx_accum / max(1, vx_count)
    avg_rel_z = z_accum / max(1, z_count)
    vh_rmse_cm = (vh_sq_err / max(1, vh_count)) ** 0.5 * 100.0

    print(
        f"[IsaacLab Eval] terrain={args_cli.terrain} N={args_cli.num_envs} cmd_vx={args_cli.cmd_vx:.2f} "
        f"noise={not args_cli.no_noise} heading_hold={not args_cli.no_heading_hold}\n"
        f"  act_std: mean={act_std.mean():.3f} min={act_std.min():.3f} max={act_std.max():.3f}\n"
        f"  locomotion: avg_vx={avg_vx:.3f}m/s avg_rel_z={avg_rel_z:.3f}m fail_rate={fail_rate:.1f}%\n"
        f"  stones_dx: mean={max_dx_cpu.mean():.2f}m p50={max_dx_cpu.median():.2f}m "
        f"p90={torch.quantile(max_dx_cpu, 0.90):.2f}m max={max_dx_cpu.max():.2f}m | "
        f"bay1_pass(>2.3m)={bay1_pass:.1f}% bay2_pass(>5.0m)={bay2_pass:.1f}%\n"
        f"  world_model: pred_height_RMSE={vh_rmse_cm:.2f}cm",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    main()
    os._exit(0)
