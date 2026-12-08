"""Evaluate a trained MGDP policy in Isaac Lab, export TorchScript deploy model, and save depth/height panels.

Usage:
    /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/scripts/play.py \
        --stage 2 --checkpoint /home/rum/isaac/MGDP/logs/<run>/model_best.pt --num_envs 4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

MGDP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MGDP_ROOT / "source"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play & evaluate MGDP policy in Isaac Lab 2.3.2.")
parser.add_argument("--stage", type=int, default=2, choices=[0, 1, 2])
parser.add_argument("--checkpoint", type=str, required=True, help="Path to MGDP checkpoint (.pt).")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=500, help="Number of 50Hz rollout steps (0 = infinite in GUI).")
parser.add_argument("--export_deploy", action="store_true", help="Export TorchScript policy_deploy.pt beside checkpoint.")
parser.add_argument("--no_noise", action="store_true", help="Disable D435 stereo noise for clean ablation.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv

from mgdp_lab.algo.runner import MGDPRunner, RunnerCfg, _save_diagnostic_panels
from mgdp_lab.envs.go2_mgdp_env_cfg import Go2MGDPStage0EnvCfg, Go2MGDPStage1EnvCfg, Go2MGDPStage2EnvCfg


def main():
    if args_cli.stage == 0:
        env_cfg = Go2MGDPStage0EnvCfg()
    elif args_cli.stage == 1:
        env_cfg = Go2MGDPStage1EnvCfg()
    else:
        env_cfg = Go2MGDPStage2EnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.events.push_robot = None
    env_cfg.scene.terrain.max_init_terrain_level = 0 if args_cli.stage == 0 else (8 if args_cli.stage == 2 else 5)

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
    runner = MGDPRunner(env=env, log_dir=ckpt_path.parent / "play_eval", cfg=runner_cfg)
    runner.load(ckpt_path, load_optimizer=False, load_policy=True)
    runner.world_model.eval()
    runner.actor_critic.eval()

    if args_cli.export_deploy:
        out_pt = runner.export_deploy_policy(ckpt_path.parent / "policy_deploy.pt")
        print(f"[MGDP] Exported TorchScript deploy module -> {out_pt}")

    obs_dict, _ = env.reset()
    all_ids = torch.arange(env.num_envs, device=env.device)
    runner.depth_proc.reset(all_ids, runner._get_raw_depth(), camera_sensor=runner.camera)
    runner.gru_hidden.zero_()

    obs = obs_dict["policy"]
    runner.proprio_hist_buf.reset(all_ids, obs[:, : runner.proprio_obs_dim])
    hist = runner.proprio_hist_buf.get_flat()
    priv = obs_dict["privileged"]

    with torch.inference_mode():
        mem_tok, runner.gru_hidden = runner.world_model.infer_step(
            runner.depth_proc.noisy_stack, runner._build_motion_ctx(obs, hist), runner.gru_hidden
        )

    step = 0
    total_rew = 0.0
    while simulation_app.is_running() and (args_cli.steps <= 0 or step < args_cli.steps):
        with torch.inference_mode():
            actions = runner.actor_critic.act_inference(obs, hist, mem_tok)
            obs_dict, rewards, terminated, truncated, _ = env.step(actions)
            total_rew += float(rewards.mean().item())
            dones = terminated | truncated
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                runner.gru_hidden[:, done_ids, :] = 0.0
                runner.depth_proc.reset(done_ids, runner._get_raw_depth(), camera_sensor=runner.camera)
            obs = obs_dict["policy"]
            priv = obs_dict["privileged"]
            if done_ids.numel() > 0:
                runner.proprio_hist_buf.reset(done_ids, obs[:, : runner.proprio_obs_dim])
            alive_ids = (~dones).nonzero(as_tuple=False).squeeze(-1)
            if alive_ids.numel() > 0:
                runner.proprio_hist_buf.buf[alive_ids, :-1] = runner.proprio_hist_buf.buf[alive_ids, 1:].clone()
                runner.proprio_hist_buf.buf[alive_ids, -1] = obs[alive_ids, : runner.proprio_obs_dim]
            hist = runner.proprio_hist_buf.get_flat()
            noisy_s, clean_s, refreshed = runner.depth_proc.step(runner._get_raw_depth())
            if refreshed:
                mem_tok, runner.gru_hidden, den_d, pred_h = runner.world_model.predict_diagnostics(
                    noisy_s, runner._build_motion_ctx(obs, hist), runner.gru_hidden
                )
                if step % 25 == 0:
                    true_h = runner._extract_height_grid(priv)
                    _save_diagnostic_panels(
                        ckpt_path.parent / "play_eval",
                        noisy_s[:1],
                        den_d[:1],
                        clean_s[:1],
                        pred_h[:1],
                        true_h[:1],
                    )
        step += 1

    print(f"[MGDP Play] Completed {step} steps | avg_step_reward={total_rew/max(1,step):.4f}")
    env.close()


if __name__ == "__main__":
    main()
    os._exit(0)
