"""Unified MGDP Training Entrypoint (Stage 1 General / Stage 2 Robocon Stepping Stones).

Usage:
  Stage 1 (General Multi-Terrain Perception & Locomotion):
    /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/scripts/train.py --stage 1 --num_envs 1024 --max_iterations 2000 --headless

  Stage 2 (Resume from Stage 1 onto Robocon 20cm Stepping Stones / Beams / Gaps / Hurdles):
    /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/scripts/train.py --stage 2 --num_envs 1024 --max_iterations 2000 --resume /home/rum/isaac/MGDP/logs/<stage1_run>/model_best.pt --headless
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

MGDP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MGDP_ROOT / "source"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train MGDP depth-perceptive quadruped policy in Isaac Lab 2.3.2.")
parser.add_argument("--stage", type=int, default=1, choices=[0, 1, 2], help="0: Pure flat gate lock, 1: General multi-terrain, 2: Robocon stepping stones.")
parser.add_argument("--num_envs", type=int, default=1024, help="Number of parallel environments (1024 fits RTX 4060 8GB).")
parser.add_argument("--max_iterations", type=int, default=2000, help="Number of PPO + World Model iterations.")
parser.add_argument("--save_interval", type=int, default=100, help="Checkpoint save period.")
parser.add_argument("--vis_interval", type=int, default=50, help="Depth/height compare PNG save period.")
parser.add_argument("--log_interval", type=int, default=10, help="Console log period.")
parser.add_argument("--run_name", type=str, default="", help="Optional suffix for log directory.")
parser.add_argument("--resume", type=str, default="", help="Checkpoint path (.pt) to resume / initialize from.")
parser.add_argument("--wm_only_resume", action="store_true", help="Only load World Model weights from --resume (reset PPO policy).")
parser.add_argument("--policy_only_resume", action="store_true", help="Only load Actor-Critic weights from --resume (keep freshly initialized World Model).")
parser.add_argument("--freeze_wm", action="store_true", help="Freeze World Model weights during fine-tuning.")
parser.add_argument("--freeze_actor", action="store_true", help="Freeze Actor-Critic/Estimator while warming up D435i World Model.")
parser.add_argument("--lr", type=float, default=-1.0, help="Override PPO learning rate if > 0.")
parser.add_argument("--max_lr", type=float, default=-1.0, help="Upper bound for adaptive LR scheduler if > 0.")
parser.add_argument("--wm_lr", type=float, default=-1.0, help="Override World Model learning rate if > 0.")
parser.add_argument("--schedule", type=str, default="adaptive", choices=["adaptive", "fixed"], help="PPO learning rate schedule.")
parser.add_argument("--desired_kl", type=float, default=-1.0, help="Override PPO desired_kl target if > 0.")
parser.add_argument("--anchor_ckpt", type=str, default="", help="Frozen golden teacher checkpoint for non-pit behavioral anchoring.")
parser.add_argument("--anchor_coef", type=float, default=0.0, help="MSE behavioral anchor weight on non-pit envs (flat + stairs).")
parser.add_argument("--stone_expert", action="store_true", help="Enable Clock-Free Gated Visual Stone Expert (Stage 2A/2B).")
parser.add_argument(
    "--freeze_base_ppo",
    action="store_true",
    help="Detach Stage-1 base from PPO/sym, freeze proprio_estimator+log_std at anchor, and train base actor/visual_norm purely via anchor distillation.",
)
parser.add_argument("--min_lr", type=float, default=-1.0, help="Lower bound for adaptive LR scheduler if > 0.")
parser.add_argument("--load_optimizer", action="store_true", help="Restore PPO/WM optimizer states and iter/best_reward when resuming.")
parser.add_argument("--entropy_coef", type=float, default=-1.0, help="Override PPO entropy_coef if >= 0.")
parser.add_argument("--reset_std", type=float, default=-1.0, help="Reset actor action_std to this value after resume if > 0.")
parser.add_argument(
    "--strict_single_foot",
    action="store_true",
    help="Stage 2B zero-floor polish: terminate on ANY single foot touching pit floor (min_feet_failed=1) and focus L6-L9.",
)
parser.add_argument(
    "--wm_sharp_stones",
    action="store_true",
    help="Configure Stage 2 L6..L9 high-difficulty stones (40/20/40 pit depths) & boosted World Model edge/heightmap refit.",
)
parser.add_argument(
    "--stage2_pit_min_feet",
    type=int,
    default=-1,
    help="Override pit_fall termination min_feet_failed (>=1) after --strict_single_foot if > 0.",
)
parser.add_argument(
    "--stage2_clearance_polish",
    action="store_true",
    help="Stage 2E polish: raise pit base-height compliance, undesired_contacts (-28), and joint_pos_limits (-8) to eliminate start-platform crouch thigh/calf scrapes.",
)
parser.add_argument(
    "--stage2_gait_polish",
    action="store_true",
    help="Stage 2F gait-integrity polish: restore tall level diagonal trot on stepping stones while preserving flat & stairs.",
)
parser.add_argument(
    "--stage2_gait_polish_v2",
    action="store_true",
    help="Stage 2G fine polish: +1.5cm pit height offset, tighter max_hip_abs=0.20, and pit joint velocity envelope.",
)
parser.add_argument(
    "--stage2_generalize",
    action="store_true",
    help="Stage 2H generalized multi-terrain (flat+up/down stairs+slope+boxes+stones), wide speeds, and non-pit L2..L9 init.",
)
parser.add_argument("--mask_cmd_in_mctx", action="store_true", help="Zero velocity cmd slice in WorldModel motion_ctx.")
parser.add_argument("--vis_dropout_rough", type=float, default=0.0, help="Visual token dropout probability on non-pit rough terrains.")
parser.add_argument("--vis_dropout_flat", type=float, default=0.0, help="Visual token dropout probability on flat terrain.")
parser.add_argument("--persistent_blind_frac", type=float, default=0.0, help="Fraction of non-pit non-flat envs held permanently blind for proprioceptive rough-terrain curriculum.")
parser.add_argument("--proprio_hist_res", action="store_true", help="Enable zero-init residual path from 4-step proprio_hist into base actor visual_norm features.")
parser.add_argument("--blind_gate_proprio_res", action="store_true", help="Gate proprio_hist_res by exp(-mean(mem_tok^2)/5e-4) so sighted vision is never double-counted.")
parser.add_argument("--freeze_stone_ppo", action="store_true", help="Freeze stone_visual_norm, stone_expert, stone_gate, and stone_log_std during Phase A base training.")
parser.add_argument("--freeze_base_exact", action="store_true", help="Freeze proprio_estimator, visual_norm, proprio_hist_res, actor, log_std, and stone_gate during Phase B stone training.")
parser.add_argument("--train_stone_gate", action="store_true", help="Keep stone_gate trainable under --freeze_base_exact during Phase A expert discovery.")
parser.add_argument("--freeze_proprio_estimator", action="store_true", help="Freeze proprio_estimator weights during fine-tuning.")
parser.add_argument("--freeze_proprio_hist_res", action="store_true", help="Freeze proprio_hist_res weights during sighted-only base training.")
parser.add_argument("--freeze_all_except_blind_res", action="store_true", help="Stage A2: freeze all ActorCritic weights except proprio_hist_res and critic.")
parser.add_argument("--freeze_all_except_stone_gate", action="store_true", help="Track 1 Gate calib: freeze all ActorCritic weights except stone_gate.")
parser.add_argument("--reset_stone_std", type=float, default=-1.0, help="Reset ONLY stone_expert action_std to this value after resume if > 0.")
parser.add_argument(
    "--stage2_gen_polish",
    action="store_true",
    help="Stage 2H v3 surgical polish: undesired_contacts=-18, stone_joint_posture=-2.8/max_hip=0.18, blind init L4..L8.",
)
parser.add_argument(
    "--stage2_base_gen_only",
    action="store_true",
    help="Phase A Stage 2H: non-pit MGDP_STAGE2_BASE_GEN_TERRAIN_CFG with blind L4..L8 and undesired_contacts=-12.",
)
parser.add_argument(
    "--stage2_stone_only",
    action="store_true",
    help="Phase B Stage 2H: pit-only MGDP_STAGE2_STONE_ONLY_TERRAIN_CFG (85% robocon, 15% random stones).",
)
parser.add_argument(
    "--stage2_blind_only",
    action="store_true",
    help="Stage A2: 100% blind rough terrain MGDP_STAGE2_BLIND_ONLY_TERRAIN_CFG (stairs up/down + boxes, L4..L8).",
)
parser.add_argument(
    "--stage2_stone_sep_polish",
    action="store_true",
    help="Phase B Stone polish: stone_joint_posture=-2.2 @ max_hip=0.19, min_ipsi_foot_dist=0.085.",
)
parser.add_argument(
    "--stage2_deep_pit_polish",
    action="store_true",
    help="Track 2 Option A: exact-20cm L8..L9, 57% 0.50m pit, bimodal boundary latency (0ms/60-80ms), high-speed stone cmds, +8mm ipsi sep.",
)
parser.add_argument(
    "--stage2_sighted_polish",
    action="store_true",
    help="Stage A1 v2 sighted base polish: scan_radius=0.24 (Stage-1 pitch), action_rate_l2=-0.02, undesired_contacts=-20.0 (down_stairs_scale=0.50).",
)
parser.add_argument(
    "--stage2_gate_calib",
    action="store_true",
    help="Track 1 Gate calibration: MGDP_STAGE2_GATE_CALIB_TERRAIN_CFG with 20% raised platform drop-off negatives.",
)
parser.add_argument(
    "--anchor_flat_only",
    action="store_true",
    help="Apply behavioral anchor loss only on flat terrain (leaving stairs/boxes/slope free to generalize).",
)
parser.add_argument("--base_lr_scale", type=float, default=-1.0, help="Override PPOCfg base_lr_scale if > 0.")
parser.add_argument("--base_lr_cap", type=float, default=-1.0, help="Override PPOCfg base_lr_cap if > 0.")
parser.add_argument("--history_len", type=int, default=10, help="Proprioception history frames (default 10 = 200ms @ 50Hz).")
parser.add_argument("--no_proprio_encoder", action="store_true", help="Disable end-to-end proprio_encoder (legacy ablation).")
parser.add_argument("--symmetry_coef", type=float, default=-1.0, help="Override PPOCfg symmetry_loss_coef if >= 0.")
parser.add_argument("--no_symmetry_aug", action="store_true", help="Disable Mittal-2024 left-right mirror PPO data augmentation.")
parser.add_argument("--init_level", type=int, default=-1, help="Override max_init_terrain_level if >= 0.")
parser.add_argument(
    "--blind_min_level",
    type=int,
    default=-1,
    help="Override min_level_blind and blind_init_level_range lower bound if >= 0.",
)
parser.add_argument(
    "--pit_min_level",
    type=int,
    default=-1,
    help="Override Stage 2 curriculum min_level (and min_level_nonpit=0 when 0) if >= 0.",
)
parser.add_argument("--seed", type=int, default=42, help="Random seed.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv

from mgdp_lab.algo.runner import MGDPRunner, RunnerCfg
from mgdp_lab.envs.go2_mgdp_env_cfg import Go2MGDPStage0EnvCfg, Go2MGDPStage1EnvCfg, Go2MGDPStage2EnvCfg


def main():
    torch.manual_seed(args_cli.seed)
    torch.cuda.manual_seed_all(args_cli.seed)

    if args_cli.stage == 0:
        env_cfg = Go2MGDPStage0EnvCfg()
    elif args_cli.stage == 1:
        env_cfg = Go2MGDPStage1EnvCfg()
    else:
        env_cfg = Go2MGDPStage2EnvCfg()
    if args_cli.stage == 2 and args_cli.stage2_generalize:
        from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm
        from mgdp_lab.envs import mdp
        from mgdp_lab.terrains.mgdp_terrains import MGDP_STAGE2_GEN_TERRAIN_CFG

        env_cfg.episode_length_s = 14.0
        env_cfg.scene.terrain.terrain_generator = MGDP_STAGE2_GEN_TERRAIN_CFG
        env_cfg.commands.base_velocity.resampling_time_range = (2.0, 4.0)
        env_cfg.commands.base_velocity.generalize_commands = True
        env_cfg.rewards.track_lin_vel_xy_exp.params["std_rough"] = 0.25
        env_cfg.rewards.track_lin_vel_xy_exp.params["std_pit"] = 0.40
        env_cfg.rewards.terrain_foot_clearance.params["scan_radius"] = 0.30
        env_cfg.rewards.stone_foothold.params["command_name"] = "base_velocity"
        env_cfg.terminations.stagnation.params["speed_ratio"] = 0.40
        env_cfg.terminations.base_deep_fall = DoneTerm(
            func=mdp.base_deep_fall_termination,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("height_scanner_small"),
                "min_rel_z": -0.18,
            },
        )
        if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels.params["min_level"] = 6
            env_cfg.curriculum.terrain_levels.params["min_level_nonpit"] = 2
            env_cfg.curriculum.terrain_levels.params["min_level_blind"] = 0
            env_cfg.curriculum.terrain_levels.params["nonpit_demote_dist"] = 1.35
        print(
            "[MGDP] Stage 2H GENERALIZE enabled "
            "(MGDP_STAGE2_GEN_TERRAIN_CFG, ep=14s, gen_cmds=True, std_rough=0.25/std_pit=0.40, scan_radius=0.30, base_deep_fall, pit=L6..L9, nonpit=L2..L9, demote=1.35m)"
        )
    if args_cli.stage == 2 and args_cli.stage2_gate_calib:
        from mgdp_lab.terrains.mgdp_terrains import MGDP_STAGE2_GATE_CALIB_TERRAIN_CFG

        env_cfg.episode_length_s = 12.0
        env_cfg.scene.terrain.terrain_generator = MGDP_STAGE2_GATE_CALIB_TERRAIN_CFG
        env_cfg.commands.base_velocity.generalize_commands = True
        env_cfg.commands.base_velocity.terrain_aware_stage2 = True
        env_cfg.curriculum = None
        print(
            "[MGDP] Stage 2 GATE CALIBRATION enabled "
            "(MGDP_STAGE2_GATE_CALIB_TERRAIN_CFG: 20% platform_dropoff + flat/stairs/boxes/stones, ep=12s, gen_cmds=True, pit=L6..L9, nonpit=L2..L9)"
        )
    if args_cli.stage in (1, 2) and args_cli.stage2_base_gen_only:
        from mgdp_lab.terrains.mgdp_terrains import MGDP_STAGE2_BASE_GEN_TERRAIN_CFG

        env_cfg.scene.terrain.terrain_generator = MGDP_STAGE2_BASE_GEN_TERRAIN_CFG
        env_cfg.commands.base_velocity.generalize_commands = True
        if args_cli.stage == 1:
            from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
            from mgdp_lab.envs import mdp

            env_cfg.episode_length_s = 16.0
            env_cfg.scene.terrain.max_init_terrain_level = 2
            env_cfg.commands.base_velocity.nonflat_forward_bias = True
            env_cfg.commands.base_velocity.resampling_time_range = (4.0, 6.5)
            env_cfg.rewards.track_lin_vel_xy_exp.params["std_rough"] = 0.22
            env_cfg.rewards.track_lin_vel_xy_l1_rough = RewTerm(
                func=mdp.track_lin_vel_xy_l1,
                weight=-1.0,
                params={
                    "command_name": "base_velocity",
                    "asset_cfg": SceneEntityCfg("robot"),
                    "height_sensor_cfg": SceneEntityCfg("height_scanner"),
                    "rough_or_low_speed_only": True,
                    "low_speed_thr": 0.28,
                },
            )
            env_cfg.rewards.rel_vel_deficit_rough = RewTerm(
                func=mdp.relative_vel_deficit_penalty,
                weight=-2.5,
                params={
                    "command_name": "base_velocity",
                    "asset_cfg": SceneEntityCfg("robot"),
                    "height_sensor_cfg": SceneEntityCfg("height_scanner"),
                    "low_speed_thr": 0.30,
                },
            )
            min_lvl_b = int(args_cli.blind_min_level) if args_cli.blind_min_level >= 0 else 0
            if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
                env_cfg.curriculum.terrain_levels.params = {
                    "require_distance_only": True,
                    "distance_threshold": 2.35,
                    "min_level": 0,
                    "min_level_nonpit": 0,
                    "min_level_blind": min_lvl_b,
                    "nonpit_demote_dist": 1.15,
                }
            print(
                f"[MGDP] Phase 1 Clock-Free BASE_GEN_ONLY enabled "
                f"(MGDP_STAGE2_BASE_GEN_TERRAIN_CFG: ep=16s, gen_cmds=True, std_rough=0.22, l1_rough=-1.0, rel_def=-2.5, nonpit=L0..L9, init=0..2, min_level_blind={min_lvl_b}, demote=1.15m)"
            )
        else:
            if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
                env_cfg.curriculum.terrain_levels.params["min_level_blind"] = 4
            print(
                "[MGDP] Phase A Stage 2H BASE_GEN_ONLY enabled "
                "(MGDP_STAGE2_BASE_GEN_TERRAIN_CFG: 0% pit, blind_levels=L4..L8)"
            )
    if args_cli.stage == 2 and args_cli.stage2_stone_only:
        from mgdp_lab.terrains.mgdp_terrains import MGDP_STAGE2_STONE_ONLY_TERRAIN_CFG

        env_cfg.scene.terrain.terrain_generator = MGDP_STAGE2_STONE_ONLY_TERRAIN_CFG
        print("[MGDP] Phase B Stage 2H STONE_ONLY enabled (MGDP_STAGE2_STONE_ONLY_TERRAIN_CFG: 85% robocon, 15% random stones)")
    if args_cli.stage in (1, 2) and args_cli.stage2_blind_only:
        from mgdp_lab.terrains.mgdp_terrains import MGDP_STAGE2_BLIND_ONLY_TERRAIN_CFG

        env_cfg.scene.terrain.terrain_generator = MGDP_STAGE2_BLIND_ONLY_TERRAIN_CFG
        if args_cli.stage == 1:
            env_cfg.episode_length_s = 16.0
            env_cfg.commands.base_velocity.generalize_commands = True
            env_cfg.commands.base_velocity.nonflat_forward_bias = True
            env_cfg.commands.base_velocity.resampling_time_range = (4.0, 6.5)
            env_cfg.rewards.track_lin_vel_xy_exp.params["std_rough"] = 0.22
            env_cfg.rewards.terrain_foot_clearance.weight = -2.2
            env_cfg.rewards.feet_stumble.weight = -2.5
            env_cfg.rewards.undesired_contacts.weight = -5.5
            min_lvl_b = int(args_cli.blind_min_level) if args_cli.blind_min_level >= 0 else 5
            if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
                env_cfg.curriculum.terrain_levels.params = {
                    "require_distance_only": True,
                    "distance_threshold": 2.35,
                    "min_level": 0,
                    "min_level_nonpit": min_lvl_b,
                    "min_level_blind": min_lvl_b,
                    "nonpit_demote_dist": 1.15,
                }
            print(
                f"[MGDP] Stage A2 Clock-Free BLIND_ONLY enabled "
                f"(MGDP_STAGE2_BLIND_ONLY_TERRAIN_CFG: 70% up_stairs, 15% down_stairs, 15% boxes, blind_levels=L{min_lvl_b}..L9, stumble=-2.5, clear=-2.2)"
            )
        else:
            if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
                env_cfg.curriculum.terrain_levels.params["min_level_blind"] = 4
            print(
                "[MGDP] Stage A2 BLIND_ONLY enabled "
                "(MGDP_STAGE2_BLIND_ONLY_TERRAIN_CFG: 70% up_stairs, 15% down_stairs, 15% boxes, blind_levels=L4..L8)"
            )
    if args_cli.stage == 2 and args_cli.strict_single_foot:
        env_cfg.terminations.pit_fall.params["min_feet_failed"] = 1
        env_cfg.terminations.pit_fall.params["foot_drop_threshold"] = 0.055
        env_cfg.rewards.foot_gap_drop.weight = -16.0
        env_cfg.rewards.foot_gap_drop.params["foot_drop_threshold"] = 0.030
        sub_t = env_cfg.scene.terrain.terrain_generator.sub_terrains
        if "robocon_stones_2rows" in sub_t:
            sub_t["robocon_stones_2rows"].pit_depth_choices = (0.10, 0.10, 0.25, 0.50, 0.50)
        if "random_stones" in sub_t:
            sub_t["random_stones"].pit_depth_choices = (0.10, 0.25, 0.50)
        env_cfg.scene.terrain.max_init_terrain_level = 9
        if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels.params["min_level"] = 6
        print(
            "[MGDP] Stage 2B STRICT ZERO-FLOOR mode enabled (min_feet_failed=1, drop_thr=0.055m, foot_gap_drop=-16.0, init_lvl=6..9, min_level=6, pit_choices=(0.10x2,0.25,0.50x2))"
        )
    if args_cli.stage == 2 and args_cli.wm_sharp_stones:
        sub_t = env_cfg.scene.terrain.terrain_generator.sub_terrains
        if "robocon_stones_2rows" in sub_t:
            sub_t["robocon_stones_2rows"].pit_depth_choices = (0.10, 0.10, 0.25, 0.50, 0.50)
        if "random_stones" in sub_t:
            sub_t["random_stones"].pit_depth_choices = (0.10, 0.25, 0.50)
        env_cfg.scene.terrain.max_init_terrain_level = 9
        print(
            "[MGDP] --wm_sharp_stones enabled (L6..L9, pit_choices=(0.10x2,0.25,0.50x2), wm updates=10, mb=32, vh_mse=4.0, vh_edge=1.2)"
        )
    if args_cli.stage == 2 and args_cli.stage2_pit_min_feet >= 1:
        env_cfg.terminations.pit_fall.params["min_feet_failed"] = int(args_cli.stage2_pit_min_feet)
        print(f"[MGDP] Override Stage 2 pit_fall min_feet_failed={int(args_cli.stage2_pit_min_feet)}")
    if args_cli.stage == 2 and args_cli.stage2_clearance_polish:
        env_cfg.rewards.undesired_contacts.weight = -28.0
        env_cfg.rewards.joint_pos_limits.weight = -8.0
        env_cfg.rewards.base_height_l2.weight = -18.0
        env_cfg.rewards.base_height_l2.params["flat_scale"] = 1.3333
        env_cfg.rewards.base_height_l2.params["rough_target_offset"] = 0.0
        if getattr(env_cfg.rewards, "base_height_l1", None) is not None:
            env_cfg.rewards.base_height_l1.weight = -7.5
            env_cfg.rewards.base_height_l1.params["flat_scale"] = 1.6
            env_cfg.rewards.base_height_l1.params["rough_target_offset"] = 0.0
        print(
            "[MGDP] Stage 2E CLEARANCE POLISH enabled "
            "(undesired_contacts=-28.0, joint_pos_limits=-8.0, base_height_l2=-18.0, target=0.33m)"
        )
    if args_cli.stage == 2 and args_cli.stage2_gait_polish:
        from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
        from mgdp_lab.assets.go2 import GO2_FOOT_LINK_REGEX
        from mgdp_lab.envs import mdp

        env_cfg.rewards.base_height_l2.params["pit_scale"] = 9.6
        env_cfg.rewards.base_height_l2.params["pit_target_offset"] = 0.008
        base_h_tgt = float(env_cfg.rewards.base_height_l2.params.get("target_height", 0.330))
        if getattr(env_cfg.rewards, "base_height_l1", None) is None:
            env_cfg.rewards.base_height_l1 = RewTerm(
                func=mdp.base_height_rel_terrain_l1,
                weight=-3.0,
                params={
                    "target_height": base_h_tgt,
                    "asset_cfg": SceneEntityCfg("robot"),
                    "sensor_cfg": SceneEntityCfg("height_scanner_small"),
                    "height_quantile": 0.50,
                    "pit_height_quantile": 0.95,
                    "height_sensor_cfg": SceneEntityCfg("height_scanner"),
                    "flat_scale": 1.0,
                    "rough_target_offset": 0.0,
                    "pit_scale": 4.0,
                    "pit_target_offset": 0.008,
                },
            )
        else:
            env_cfg.rewards.base_height_l1.weight = -3.0
            env_cfg.rewards.base_height_l1.params["pit_scale"] = 4.0
            env_cfg.rewards.base_height_l1.params["pit_target_offset"] = 0.008
        env_cfg.rewards.flat_orientation_l2.params["pit_pitch_scale"] = 1.5
        env_cfg.rewards.flat_orientation_l2.params["pit_roll_scale"] = 1.5
        if getattr(env_cfg.rewards, "flat_orientation_l1", None) is None:
            env_cfg.rewards.flat_orientation_l1 = RewTerm(
                func=mdp.flat_orientation_l1_terrain_aware,
                weight=-3.0,
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "height_sensor_cfg": SceneEntityCfg("height_scanner"),
                    "rough_pitch_scale": 0.20,
                    "rough_roll_scale": 0.80,
                    "flat_scale": 1.0,
                    "pit_pitch_scale": 1.0,
                    "pit_roll_scale": 1.0,
                    "pit_amp": 2.0,
                },
            )
        else:
            env_cfg.rewards.flat_orientation_l1.params["pit_pitch_scale"] = 1.0
            env_cfg.rewards.flat_orientation_l1.params["pit_roll_scale"] = 1.0
            env_cfg.rewards.flat_orientation_l1.params["pit_amp"] = 2.0
        env_cfg.rewards.ang_vel_xy_l2 = RewTerm(
            func=mdp.ang_vel_xy_l2_terrain_aware,
            weight=-3.2,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "height_sensor_cfg": SceneEntityCfg("height_scanner"),
                "rough_wx_scale": 0.125,
                "rough_wy_scale": 0.125,
                "pit_wx_scale": 0.75,
                "pit_wy_scale": 0.75,
            },
        )
        env_cfg.rewards.terrain_foot_clearance.params["pit_scale"] = 0.0
        env_cfg.rewards.stone_foothold.params["max_feet"] = 2.0
        env_cfg.rewards.undesired_contacts.weight = -12.0
        env_cfg.rewards.joint_pos_limits.weight = -4.0
        env_cfg.rewards.action_rate_l2.weight = -0.04
        if args_cli.stage2_stone_only:
            env_cfg.rewards.track_lin_vel_xy_exp.weight = 6.0
            env_cfg.rewards.track_lin_vel_xy_exp.params["std_pit"] = 0.28
            env_cfg.rewards.track_ang_vel_z_exp.weight = 4.0
            env_cfg.rewards.track_lin_vel_xy_l1 = RewTerm(
                func=mdp.track_lin_vel_xy_l1,
                weight=-1.0,
                params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
            )
            env_cfg.rewards.straight_yaw_l1 = RewTerm(
                func=mdp.straight_yaw_rate_l1,
                weight=-2.0,
                params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
            )
            env_cfg.rewards.feet_slide.weight = -0.8
        env_cfg.rewards.stone_trot_gait = RewTerm(
            func=mdp.stone_trot_gait_reward,
            weight=2.5,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces"),
                "target_air": 0.20,
                "max_air": 0.55,
                "max_handover": 0.08,
            },
        )
        env_cfg.rewards.stone_swing_clear = RewTerm(
            func=mdp.stone_swing_clearance_exp,
            weight=1.2,
            params={
                "command_name": "base_velocity",
                "target_clearance": 0.11,
                "std": 0.055,
                "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
                "sensor_cfg": SceneEntityCfg("height_scanner_small"),
                "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
            },
        )
        env_cfg.rewards.stone_joint_posture = RewTerm(
            func=mdp.stone_joint_posture_penalty,
            weight=-2.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("height_scanner_small"),
                "max_hip_abs": 0.24,
                "min_calf": -2.25,
                "min_rear_thigh": 0.35,
                "max_front_thigh": 1.45,
                "max_foot_clear": 0.17,
            },
        )
        env_cfg.rewards.stone_air_time_var = RewTerm(
            func=mdp.feet_air_time_variance,
            weight=-1.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
                "command_name": "base_velocity",
                "pit_only": True,
            },
        )
        print(
            "[MGDP] Stage 2F GAIT POLISH enabled "
            "(pit_height_scale=4.0@0.32m, pit_ori_scale=1.0, foothold max_feet=2, "
            "stone_trot_gait=+2.5, stone_swing_clear=+1.2, stone_joint_posture=-2.0, stone_air_time_var=-1.5)"
        )
        if args_cli.stage2_gait_polish_v2:
            base_h = float(env_cfg.rewards.base_height_l2.params.get("target_height", 0.330))
            pit_off = max(0.008, round(0.338 - base_h, 4))
            env_cfg.rewards.base_height_l2.params["pit_target_offset"] = pit_off
            if getattr(env_cfg.rewards, "base_height_l1", None) is not None:
                env_cfg.rewards.base_height_l1.params["pit_target_offset"] = pit_off
            env_cfg.rewards.stone_joint_posture.params["max_hip_abs"] = 0.20
            env_cfg.rewards.stone_joint_posture.params["max_joint_vel"] = 11.5
            print(
                f"[MGDP] Stage 2G GAIT POLISH v2 enabled "
                f"(pit_target_offset={pit_off:+.4f}m, max_hip_abs=0.20, max_joint_vel=11.5)"
            )
    if args_cli.stage == 2 and args_cli.stage2_gen_polish:
        env_cfg.rewards.undesired_contacts.weight = -18.0
        if hasattr(env_cfg.rewards, "stone_joint_posture") and env_cfg.rewards.stone_joint_posture is not None:
            env_cfg.rewards.stone_joint_posture.weight = -2.8
            env_cfg.rewards.stone_joint_posture.params["max_hip_abs"] = 0.18
        if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels.params["min_level_blind"] = 4
        print(
            "[MGDP] Stage 2H v3 GEN POLISH enabled "
            "(undesired_contacts=-18.0, stone_joint_posture=-2.8@max_hip=0.18, blind_levels=L4..L8)"
        )
    if args_cli.stage == 2 and args_cli.stage2_stone_sep_polish:
        from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
        from mgdp_lab.assets.go2 import GO2_FOOT_LINK_REGEX
        from mgdp_lab.envs import mdp

        if hasattr(env_cfg.rewards, "stone_joint_posture") and env_cfg.rewards.stone_joint_posture is not None:
            env_cfg.rewards.stone_joint_posture.weight = -2.2
            env_cfg.rewards.stone_joint_posture.params["max_hip_abs"] = 0.19
            env_cfg.rewards.stone_joint_posture.params["max_foot_clear"] = 0.168
            env_cfg.rewards.stone_joint_posture.params["min_rear_thigh"] = 0.36
            env_cfg.rewards.stone_joint_posture.params["rear_thigh_gain"] = 2.2
            env_cfg.rewards.stone_joint_posture.params["min_front_thigh"] = 0.35
            env_cfg.rewards.stone_joint_posture.params["front_thigh_gain"] = 1.2
            env_cfg.rewards.stone_joint_posture.params["min_ipsi_foot_dist"] = 0.110
            env_cfg.rewards.stone_joint_posture.params["ipsi_sep_gain"] = 2.0
        if getattr(env_cfg.rewards, "stone_swing_clear", None) is not None:
            env_cfg.rewards.stone_swing_clear.params["target_clearance"] = 0.110
            env_cfg.rewards.stone_swing_clear.params["std"] = 0.055
        if getattr(env_cfg.rewards, "stone_trot_gait", None) is not None:
            env_cfg.rewards.stone_trot_gait.params["target_air"] = 0.24
            env_cfg.rewards.stone_trot_gait.params["three_leg_penalty"] = 0.0
            env_cfg.rewards.stone_trot_gait.params["diag_sync_penalty"] = 0.75
            env_cfg.rewards.stone_trot_gait.params["handover_bonus"] = 0.75
            env_cfg.rewards.stone_trot_gait.params["flight_penalty"] = 1.0
        env_cfg.rewards.stone_edge_margin = RewTerm(
            func=mdp.stone_edge_margin_penalty,
            weight=-8.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
                "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
                "height_sensor_cfg": SceneEntityCfg("height_scanner"),
                "min_forward_offset": 0.42,
                "margin_x_rear": 0.115,
                "margin_x_fwd": 0.055,
                "margin_y": 0.045,
                "pit_z_thr": 0.045,
            },
        )
        if args_cli.stage2_stone_only:
            sub_t = env_cfg.scene.terrain.terrain_generator.sub_terrains
            if "robocon_stones_2rows" in sub_t:
                sub_t["robocon_stones_2rows"].pit_depth_choices = (0.10, 0.10, 0.25, 0.50, 0.50, 0.50)
        base_h = float(env_cfg.rewards.base_height_l2.params.get("target_height", 0.330))
        pit_off = max(0.012, round(0.342 - base_h, 4))
        env_cfg.rewards.base_height_l2.params["pit_scale"] = 28.0
        env_cfg.rewards.base_height_l2.params["pit_target_offset"] = pit_off
        if getattr(env_cfg.rewards, "base_height_l1", None) is not None:
            env_cfg.rewards.base_height_l1.params["pit_scale"] = 8.5
            env_cfg.rewards.base_height_l1.params["pit_target_offset"] = pit_off
        env_cfg.rewards.flat_orientation_l2.params["pit_pitch_scale"] = 4.0
        if getattr(env_cfg.rewards, "flat_orientation_l1", None) is not None:
            env_cfg.rewards.flat_orientation_l1.params["pit_amp"] = 3.5
        print(
            f"[MGDP] Phase B STONE SEP POLISH enabled "
            f"(stone_joint_posture=-2.2@max_hip=0.19/clear=0.168/rth=0.36x2.2/fth=0.35x1.2, min_ipsi_foot_dist=0.110 x2.0, "
            f"stone_edge_margin=-8.0@(-0.115,+0.055,0.045), stone_swing_clear=0.110/0.055, "
            f"stone_trot_gait air=0.24/sync=0.75/ho=0.75/fly=1.0, "
            f"pit_h_l1=8.5/l2=28.0@{pit_off:+.4f}m, pit_ori_l1_amp=3.5/l2_p=4.0, undesired_contacts=-12.0)"
        )
    if args_cli.stage == 2 and args_cli.stage2_deep_pit_polish:
        env_cfg.commands.base_velocity.stone_high_speed_bias = True
        sub_t = env_cfg.scene.terrain.terrain_generator.sub_terrains
        if "robocon_stones_2rows" in sub_t:
            sub_t["robocon_stones_2rows"].pit_depth_choices = (0.10, 0.10, 0.10, 0.25, 0.50, 0.50, 0.50)
        if "random_stones" in sub_t:
            sub_t["random_stones"].pit_depth_choices = (0.10, 0.25, 0.50)
        if env_cfg.curriculum is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels.params["min_level"] = 7
        print(
            "[MGDP] Track 2 Option A-v2 DEEP_PIT_POLISH enabled "
            "(min_level=7, pit_choices=(0.10x3,0.25,0.50x3), "
            "stone_high_speed_bias=True, latency_probs=(0.30,0.10,0.20,0.10,0.30), ipsi/edge=P2J_exact)"
        )
    if args_cli.stage == 2 and args_cli.stage2_sighted_polish:
        from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
        from mgdp_lab.envs import mdp

        env_cfg.rewards.terrain_foot_clearance.params["scan_radius"] = 0.24
        env_cfg.rewards.action_rate_l2.weight = -0.02
        env_cfg.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts_terrain_aware,
            weight=-20.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_hip|.*_thigh|.*_calf"),
                "threshold": 0.5,
                "down_stairs_scale": 0.50,
            },
        )
        print(
            "[MGDP] Stage A1 v2 SIGHTED POLISH enabled "
            "(scan_radius=0.24, action_rate_l2=-0.02, undesired_contacts_terrain_aware=-20.0 @ down_stairs_scale=0.50)"
        )
    if (
        args_cli.stage == 2
        and args_cli.pit_min_level >= 0
        and env_cfg.curriculum is not None
        and hasattr(env_cfg.curriculum, "terrain_levels")
    ):
        env_cfg.curriculum.terrain_levels.params["min_level"] = int(args_cli.pit_min_level)
        if args_cli.pit_min_level == 0:
            env_cfg.curriculum.terrain_levels.params["min_level_nonpit"] = 0
        print(
            f"[MGDP] Override Stage 2 pit_min_level={int(args_cli.pit_min_level)} "
            f"(min_level={env_cfg.curriculum.terrain_levels.params['min_level']}, "
            f"min_level_nonpit={env_cfg.curriculum.terrain_levels.params.get('min_level_nonpit')})"
        )
    if args_cli.init_level >= 0:
        env_cfg.scene.terrain.max_init_terrain_level = args_cli.init_level
    if args_cli.freeze_actor:
        env_cfg.curriculum = None
        print("[MGDP] --freeze_actor enabled: disabled terrain curriculum so WM warmup covers uniform init levels")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed

    env = ManagerBasedRLEnv(cfg=env_cfg)
    if args_cli.stage == 2 and args_cli.init_level < 0 and (
        args_cli.stage2_generalize
        or args_cli.strict_single_foot
        or args_cli.wm_sharp_stones
        or args_cli.stage2_gate_calib
        or args_cli.stage2_deep_pit_polish
    ):
        terrain = env.scene.terrain
        if getattr(terrain, "terrain_origins", None) is not None:
            max_lvl = int(getattr(terrain, "max_terrain_level", 10))
            pit_floor = 7 if args_cli.stage2_deep_pit_polish else 6
            if args_cli.stage2_generalize or args_cli.stage2_gate_calib:
                from mgdp_lab.envs import mdp

                is_pit_e = mdp._is_pit_env(env)
                lo_pit = min(pit_floor, max_lvl - 1)
                lo_np = min(2, max_lvl - 1)
                terrain.terrain_levels[:] = torch.where(
                    is_pit_e,
                    torch.randint(lo_pit, max_lvl, (env.num_envs,), device=env.device),
                    torch.randint(lo_np, max_lvl, (env.num_envs,), device=env.device),
                )
            else:
                lo = min(pit_floor, max_lvl - 1)
                terrain.terrain_levels[:] = torch.randint(lo, max_lvl, (env.num_envs,), device=env.device)
            terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            env.reset()

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = f"_{args_cli.run_name}" if args_cli.run_name else ""
    log_dir = MGDP_ROOT / "logs" / f"go2_mgdp_stage{args_cli.stage}" / f"{stamp}{suffix}"

    runner_cfg = RunnerCfg(
        max_iterations=args_cli.max_iterations,
        save_interval=args_cli.save_interval,
        vis_interval=args_cli.vis_interval,
        log_interval=args_cli.log_interval,
        freeze_wm=args_cli.freeze_wm,
        freeze_actor=args_cli.freeze_actor,
        vis_dropout_rough=args_cli.vis_dropout_rough,
        vis_dropout_flat=args_cli.vis_dropout_flat,
        persistent_blind_frac=args_cli.persistent_blind_frac,
        anchor_flat_only=args_cli.anchor_flat_only,
    )
    if args_cli.stage2_gen_polish or args_cli.stage2_blind_only or (args_cli.stage == 2 and args_cli.stage2_base_gen_only):
        runner_cfg.blind_init_level_range = (5, 10) if (args_cli.stage == 1 and args_cli.stage2_blind_only) else (4, 9)
    elif args_cli.stage == 1 and args_cli.stage2_base_gen_only:
        runner_cfg.blind_init_level_range = (0, 3)
    if args_cli.blind_min_level >= 0:
        runner_cfg.blind_init_level_range = (int(args_cli.blind_min_level), 10)
    runner_cfg.ac_cfg.history_len = max(1, int(args_cli.history_len))
    runner_cfg.ac_cfg.use_proprio_encoder = not bool(args_cli.no_proprio_encoder)
    if args_cli.symmetry_coef >= 0.0:
        runner_cfg.ppo_cfg.symmetry_loss_coef = float(args_cli.symmetry_coef)
    runner_cfg.ppo_cfg.use_symmetry_aug = not bool(args_cli.no_symmetry_aug)
    runner_cfg.ppo_cfg.schedule = args_cli.schedule
    if args_cli.mask_cmd_in_mctx:
        runner_cfg.wm_cfg.mask_cmd_in_mctx = True
    if args_cli.proprio_hist_res:
        runner_cfg.ac_cfg.use_proprio_hist_res = True
    if args_cli.blind_gate_proprio_res:
        runner_cfg.ac_cfg.blind_gate_proprio_res = True
    if args_cli.freeze_stone_ppo:
        runner_cfg.ac_cfg.freeze_stone_from_ppo = True
    if args_cli.freeze_base_exact:
        runner_cfg.ac_cfg.freeze_base_exact = True
    if args_cli.train_stone_gate:
        runner_cfg.ac_cfg.train_stone_gate = True
    if args_cli.freeze_proprio_estimator:
        runner_cfg.ac_cfg.freeze_proprio_estimator = True
    if args_cli.freeze_proprio_hist_res:
        runner_cfg.ac_cfg.freeze_proprio_hist_res = True
    if args_cli.freeze_all_except_blind_res:
        runner_cfg.ac_cfg.freeze_all_except_blind_res = True
    if args_cli.freeze_all_except_stone_gate:
        runner_cfg.ac_cfg.freeze_all_except_stone_gate = True
    if args_cli.base_lr_scale > 0.0:
        runner_cfg.ppo_cfg.base_lr_scale = args_cli.base_lr_scale
    if args_cli.base_lr_cap > 0.0:
        runner_cfg.ppo_cfg.base_lr_cap = args_cli.base_lr_cap
    if args_cli.lr > 0.0:
        runner_cfg.ppo_cfg.learning_rate = args_cli.lr
    if args_cli.max_lr > 0.0:
        runner_cfg.ppo_cfg.max_learning_rate = args_cli.max_lr
    if args_cli.wm_lr > 0.0:
        runner_cfg.wm_cfg.lr = args_cli.wm_lr
    if args_cli.entropy_coef >= 0.0:
        runner_cfg.ppo_cfg.entropy_coef = args_cli.entropy_coef
    if args_cli.desired_kl > 0.0:
        runner_cfg.ppo_cfg.desired_kl = args_cli.desired_kl
    if args_cli.anchor_coef > 0.0:
        runner_cfg.ppo_cfg.anchor_loss_coef = args_cli.anchor_coef
    if args_cli.stone_expert:
        runner_cfg.ac_cfg.use_stone_expert = True
    if args_cli.freeze_base_ppo:
        runner_cfg.ac_cfg.detach_base_from_ppo = True
    if args_cli.min_lr > 0.0:
        runner_cfg.ppo_cfg.min_learning_rate = args_cli.min_lr
    if args_cli.wm_sharp_stones:
        runner_cfg.wm_cfg.updates_per_iter = 10
        runner_cfg.wm_cfg.mini_batch_size = 32
        runner_cfg.wm_cfg.w_visual_height_mse = 4.0
        runner_cfg.wm_cfg.w_visual_height_edge = 1.2
    if args_cli.stage2_deep_pit_polish:
        runner_cfg.d435_cfg.latency_probs = (0.30, 0.10, 0.20, 0.10, 0.30)
    runner = MGDPRunner(env=env, log_dir=log_dir, cfg=runner_cfg)

    if args_cli.resume:
        print(
            f"[MGDP] Loading checkpoint: {args_cli.resume} "
            f"(wm_only={args_cli.wm_only_resume}, policy_only={args_cli.policy_only_resume}, freeze_wm={args_cli.freeze_wm})"
        )
        runner.load(
            args_cli.resume,
            load_optimizer=args_cli.load_optimizer and not args_cli.wm_only_resume and not args_cli.policy_only_resume,
            load_policy=not args_cli.wm_only_resume,
            load_wm=not args_cli.policy_only_resume,
        )
        if args_cli.reset_std > 0.0:
            import math

            with torch.no_grad():
                if runner.actor_critic.use_stone_expert and runner.actor_critic.stone_log_std is not None:
                    runner.actor_critic.stone_log_std.fill_(math.log(args_cli.reset_std))
                    print(f"[MGDP] Reset stone_expert action_std -> {args_cli.reset_std:.3f}")
                if not args_cli.freeze_base_ppo:
                    runner.actor_critic.log_std.fill_(math.log(args_cli.reset_std))
                    print(f"[MGDP] Reset base actor action_std -> {args_cli.reset_std:.3f}")
        elif args_cli.reset_stone_std > 0.0:
            import math

            with torch.no_grad():
                if runner.actor_critic.use_stone_expert and runner.actor_critic.stone_log_std is not None:
                    runner.actor_critic.stone_log_std.fill_(math.log(args_cli.reset_stone_std))
                    print(f"[MGDP] Reset ONLY stone_expert action_std -> {args_cli.reset_stone_std:.3f} (base untouched)")

    if args_cli.anchor_ckpt and args_cli.anchor_coef > 0.0:
        runner.load_anchor(args_cli.anchor_ckpt)
        print(f"[MGDP] Loaded frozen behavioral anchor: {args_cli.anchor_ckpt} (anchor_coef={args_cli.anchor_coef:.2f})")
        if args_cli.freeze_base_ppo and not args_cli.freeze_base_exact:
            runner.reset_base_from_anchor()

    print(f"[MGDP] Starting Stage {args_cli.stage} | num_envs={args_cli.num_envs} | log_dir={log_dir}")
    runner.learn(num_iterations=args_cli.max_iterations)

    free_b, total_b = torch.cuda.mem_get_info()
    print(
        f"[MGDP] Done. Peak torch VRAM={torch.cuda.max_memory_allocated()/(1024**2):.0f} MB | "
        f"GPU used={(total_b-free_b)/(1024**2):.0f}/{total_b/(1024**2):.0f} MB | "
        f"Deploy policy exported to {log_dir / 'policy_deploy.pt'}"
    )
    env.close()


if __name__ == "__main__":
    import traceback

    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
