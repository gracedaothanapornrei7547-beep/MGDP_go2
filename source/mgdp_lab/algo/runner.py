"""Unified MGDP Training Runner for Isaac Lab 2.3.2.

Coordinates:
  - D435DepthProcessor (10 Hz latency ring + realistic stereo noise + per-episode extrinsics jitter)
  - Online World Model K-step BPTT ring buffer (float16 depth storage -> ~50 MB for 1024 envs!)
  - Decoupled MGDP PPO + Proprioceptive Estimator updates
  - TensorBoard logging, best/periodic checkpointing, and depth/heightmap diagnostic PNG panels
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from mgdp_lab.algo.actor_critic import ActorCriticCfg, MGDPActorCritic, MGDPDeployModule
from mgdp_lab.algo.ppo import MGDPPPO, PPOCfg, RolloutStorage
from mgdp_lab.algo.symmetry import mirror_depth, mirror_motion_ctx
from mgdp_lab.algo.world_model import MGDPWorldModel, WorldModelCfg
from mgdp_lab.sensors.d435_depth import D435DepthProcessor, D435NoiseCfg


def _save_diagnostic_panels(
    out_dir: Path,
    noisy_depth: torch.Tensor,
    denoised_depth: torch.Tensor,
    clean_depth: torch.Tensor,
    pred_height: torch.Tensor,
    true_height: torch.Tensor,
) -> None:
    """Save side-by-side PNG panels: (Noisy | Denoised | Clean) depth & (Pred | True) heightmap."""
    try:
        from PIL import Image
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    # Take env 0 latest depth frame (H, W) in [0, 1]
    n_img = (noisy_depth[0, -1].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    d_img = (denoised_depth[0, -1].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    c_img = (clean_depth[0, -1].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    sep = np.full((n_img.shape[0], 2), 128, dtype=np.uint8)
    depth_panel = np.concatenate([n_img, sep, d_img, sep, c_img], axis=1)
    Image.fromarray(depth_panel).resize(
        (depth_panel.shape[1] * 4, depth_panel.shape[0] * 4), resample=Image.NEAREST
    ).save(out_dir / "depth_compare.png")

    # Heightmap: [-1, 1] -> [0, 255], flip row 0 (rear) to bottom so top = robot forward (+X)
    ph = np.flipud(((pred_height[0, 0].clamp(-1, 1).cpu().numpy() + 1.0) * 0.5 * 255).astype(np.uint8))
    th = np.flipud(((true_height[0, 0].clamp(-1, 1).cpu().numpy() + 1.0) * 0.5 * 255).astype(np.uint8))
    hsep = np.full((ph.shape[0], 2), 128, dtype=np.uint8)
    h_panel = np.concatenate([ph, hsep, th], axis=1)
    Image.fromarray(h_panel).resize(
        (h_panel.shape[1] * 12, h_panel.shape[0] * 12), resample=Image.NEAREST
    ).save(out_dir / "height_compare.png")


class ProprioHistoryBuffer:
    """Canonical time-major 4-frame proprioception FIFO buffer: [obs(t-3), obs(t-2), obs(t-1), obs(t)].

    Guarantees 100% bit-exact layout parity between Isaac Lab training, play.py, MuJoCo Sim2Sim, and C++ SDK.
    """

    def __init__(self, num_envs: int, history_len: int, obs_dim: int, device: torch.device | str):
        self.history_len = history_len
        self.obs_dim = obs_dim
        self.buf = torch.zeros((num_envs, history_len, obs_dim), device=device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor, obs: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.buf[env_ids] = obs[env_ids].unsqueeze(1).expand(-1, self.history_len, -1)

    def push(self, obs: torch.Tensor) -> torch.Tensor:
        self.buf[:, :-1] = self.buf[:, 1:].clone()
        self.buf[:, -1] = obs
        return self.get_flat()

    def get_flat(self) -> torch.Tensor:
        return self.buf.reshape(self.buf.shape[0], -1)


class WorldModelSeqBuffer:
    """Compact GPU ring buffer storing T consecutive 10 Hz camera ticks for K-step GRU BPTT.

    At num_envs=1024, T=8, C=2, H=32, W=48, float16 depth takes only ~50 MB VRAM.
    """

    def __init__(
        self,
        num_envs: int,
        seq_len: int,
        c: int,
        h: int,
        w: int,
        nx: int,
        ny: int,
        motion_dim: int,
        mem_dim: int,
        device: torch.device | str,
    ):
        self.num_envs = num_envs
        self.seq_len = seq_len
        self.device = torch.device(device)

        self.noisy_depth = torch.zeros((seq_len, num_envs, c, h, w), dtype=torch.float16, device=self.device)
        self.clean_depth = torch.zeros((seq_len, num_envs, c, h, w), dtype=torch.float16, device=self.device)
        self.height = torch.zeros((seq_len, num_envs, 1, nx, ny), dtype=torch.float16, device=self.device)
        self.motion_ctx = torch.zeros((seq_len, num_envs, motion_dim), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((seq_len, num_envs), dtype=torch.bool, device=self.device)
        self.hidden_in = torch.zeros((seq_len, num_envs, mem_dim), dtype=torch.float32, device=self.device)

        self.ptr = 0
        self.filled = 0

    def push(
        self,
        noisy_depth: torch.Tensor,
        clean_depth: torch.Tensor,
        height: torch.Tensor,
        motion_ctx: torch.Tensor,
        dones: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> None:
        i = self.ptr
        self.noisy_depth[i].copy_(noisy_depth.half())
        self.clean_depth[i].copy_(clean_depth.half())
        self.height[i].copy_(height.half())
        self.motion_ctx[i].copy_(motion_ctx)
        self.dones[i].copy_(dones)
        self.hidden_in[i].copy_(hidden_in.squeeze(0))
        self.ptr = (self.ptr + 1) % self.seq_len
        self.filled = min(self.seq_len, self.filled + 1)

    @property
    def ready(self) -> bool:
        return self.filled >= self.seq_len

    def sample_batch(self, batch_size: int):
        b = min(batch_size, self.num_envs)
        env_idx = torch.randperm(self.num_envs, device=self.device)[:b]
        # Reorder chronological indices from oldest -> newest
        t_order = (torch.arange(self.seq_len, device=self.device) + self.ptr) % self.seq_len
        nd = self.noisy_depth[t_order][:, env_idx].transpose(0, 1).float()  # (B, T, C, H, W)
        cd = self.clean_depth[t_order][:, env_idx].transpose(0, 1).float()
        hm = self.height[t_order][:, env_idx].transpose(0, 1).float()
        mc = self.motion_ctx[t_order][:, env_idx].transpose(0, 1)
        dn = self.dones[t_order][:, env_idx].transpose(0, 1)
        h0 = self.hidden_in[t_order[0], env_idx].unsqueeze(0)  # (1, B, D_mem)
        return nd, cd, hm, mc, dn, h0


@dataclass
class RunnerCfg:
    max_iterations: int = 3000
    save_interval: int = 100
    vis_interval: int = 50
    log_interval: int = 10
    freeze_wm: bool = False
    freeze_actor: bool = False
    vis_dropout_rough: float = 0.0
    vis_dropout_flat: float = 0.0
    persistent_blind_frac: float = 0.0
    blind_init_level_range: tuple[int, int] = (0, 4)
    anchor_flat_only: bool = False
    wm_cfg: WorldModelCfg = field(default_factory=WorldModelCfg)
    ac_cfg: ActorCriticCfg = field(default_factory=ActorCriticCfg)
    ppo_cfg: PPOCfg = field(default_factory=PPOCfg)
    d435_cfg: D435NoiseCfg = field(default_factory=D435NoiseCfg)


class MGDPRunner:
    """Unified Isaac Lab 2.3.2 MGDP Trainer."""

    def __init__(self, env, log_dir: str | Path, cfg: RunnerCfg | None = None):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.cfg = cfg if cfg is not None else RunnerCfg()
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.vis_dir = self.log_dir / "vis"
        self.writer = SummaryWriter(log_dir=str(self.log_dir / "tb"), flush_secs=10)

        self.camera = env.scene["d435_camera"]
        cam_h, cam_w = self.camera.image_shape
        self.cfg.wm_cfg.depth_height = cam_h
        self.cfg.wm_cfg.depth_width = cam_w

        # Auto-sync heightmap & privileged dimensions from live Isaac Lab env
        h_scanner = env.scene.sensors["height_scanner"]
        n_rays = int(h_scanner.num_rays)
        if n_rays == 33 * 21:
            self.cfg.wm_cfg.height_nx, self.cfg.wm_cfg.height_ny = 33, 21
        elif n_rays == 17 * 11:
            self.cfg.wm_cfg.height_nx, self.cfg.wm_cfg.height_ny = 17, 11
        self.cfg.ac_cfg.num_obs = int(env.observation_manager.group_obs_dim["policy"][0])
        self.proprio_obs_dim = 45
        history_len = int(getattr(self.cfg.ac_cfg, "history_len", 10))
        self.cfg.ac_cfg.num_proprio_hist = history_len * self.proprio_obs_dim
        self.cfg.ac_cfg.num_privileged = 7 + self.cfg.wm_cfg.height_nx * self.cfg.wm_cfg.height_ny
        self.cfg.ac_cfg.visual_mem_dim = self.cfg.wm_cfg.memory_dim

        self.depth_proc = D435DepthProcessor(
            num_envs=self.num_envs,
            height=cam_h,
            width=cam_w,
            device=self.device,
            cfg=self.cfg.d435_cfg,
        )

        self.world_model = MGDPWorldModel(self.cfg.wm_cfg).to(self.device)
        self.wm_optimizer = optim.AdamW(
            self.world_model.parameters(),
            lr=self.cfg.wm_cfg.lr,
            weight_decay=self.cfg.wm_cfg.weight_decay,
        )
        if self.cfg.freeze_wm:
            self.set_wm_trainable(False)

        self.actor_critic = MGDPActorCritic(self.cfg.ac_cfg).to(self.device)
        self.ppo = MGDPPPO(self.actor_critic, self.cfg.ppo_cfg)
        if self.cfg.freeze_actor:
            self.set_actor_trainable(False)

        self.storage = RolloutStorage(
            num_envs=self.num_envs,
            num_steps=self.cfg.ppo_cfg.num_steps_per_env,
            obs_dim=self.cfg.ac_cfg.num_obs,
            hist_dim=self.cfg.ac_cfg.num_proprio_hist,
            priv_dim=self.cfg.ac_cfg.num_privileged,
            vis_dim=self.cfg.ac_cfg.visual_mem_dim,
            act_dim=self.cfg.ac_cfg.num_actions,
            device=self.device,
        )

        self.wm_buffer = WorldModelSeqBuffer(
            num_envs=self.num_envs,
            seq_len=self.cfg.wm_cfg.bptt_seq_len,
            c=self.cfg.wm_cfg.depth_channels,
            h=cam_h,
            w=cam_w,
            nx=self.cfg.wm_cfg.height_nx,
            ny=self.cfg.wm_cfg.height_ny,
            motion_dim=self.cfg.wm_cfg.motion_ctx_dim,
            mem_dim=self.cfg.wm_cfg.memory_dim,
            device=self.device,
        )

        self.gru_hidden = self.world_model.init_hidden(self.num_envs, self.device)
        self.gru_hidden_m = self.world_model.init_hidden(self.num_envs, self.device)
        self.current_mem_token = torch.zeros((self.num_envs, self.cfg.wm_cfg.memory_dim), device=self.device)
        self.current_mem_token_m = torch.zeros((self.num_envs, self.cfg.wm_cfg.memory_dim), device=self.device)
        self.anchor_wm: MGDPWorldModel | None = None
        self.anchor_ac: MGDPActorCritic | None = None
        self.anchor_gru_hidden: torch.Tensor | None = None
        self.anchor_mem_token: torch.Tensor | None = None
        self._pending_reset_since_cam = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.proprio_hist_buf = ProprioHistoryBuffer(
            num_envs=self.num_envs,
            history_len=history_len,
            obs_dim=self.proprio_obs_dim,
            device=self.device,
        )

        self.current_iter = 0
        self.best_reward = -float("inf")
        self.best_wm_loss = float("inf")
        self._wm_vh_ema: float | None = None
        self._sub_terrain_env_masks: dict[str, torch.Tensor] = {}
        terrain = getattr(self.env.scene, "terrain", None)
        gen_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        if (
            terrain is not None
            and getattr(terrain, "terrain_types", None) is not None
            and gen_cfg is not None
            and getattr(gen_cfg, "sub_terrains", None) is not None
        ):
            sub_names = list(gen_cfg.sub_terrains.keys())
            props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=np.float64)
            if props.sum() > 0.0:
                props /= props.sum()
                cum = np.cumsum(props)
                num_cols = int(gen_cfg.num_cols)
                col_to_name = [
                    sub_names[int(np.min(np.where(col / num_cols + 0.001 < cum)[0]))] for col in range(num_cols)
                ]
                ttypes = terrain.terrain_types
                for name in sub_names:
                    cols_for_name = [c for c, cname in enumerate(col_to_name) if cname == name]
                    if cols_for_name:
                        c_t = torch.tensor(cols_for_name, dtype=torch.long, device=self.device)
                        self._sub_terrain_env_masks[name] = torch.isin(ttypes, c_t)
        pit_mask = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        if "robocon_stones_2rows" in self._sub_terrain_env_masks:
            pit_mask |= self._sub_terrain_env_masks["robocon_stones_2rows"]
        if "random_stones" in self._sub_terrain_env_masks:
            pit_mask |= self._sub_terrain_env_masks["random_stones"]
        if not self._sub_terrain_env_masks:
            origin_z = self.env.scene.env_origins[:, 2]
            pit_mask = (origin_z >= 0.08) & (origin_z <= 0.15)
        self._is_pit_mask = pit_mask
        self._is_flat_mask = self._sub_terrain_env_masks.get(
            "flat", torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        )
        self._is_stairs_up_mask = self._sub_terrain_env_masks.get(
            "stairs_climb_up", torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        )
        self._is_stairs_down_mask = self._sub_terrain_env_masks.get(
            "stairs_walk_down", torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        )
        self._is_dropoff_mask = self._sub_terrain_env_masks.get(
            "platform_dropoff", torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        )
        self._is_deep_cliff_mask = self._sub_terrain_env_masks.get(
            "platform_cliff_deep", torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        )
        self._is_robocon_mask = self._sub_terrain_env_masks.get(
            "robocon_stones_2rows", torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        )
        self._persistent_blind_mask = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        if self.cfg.persistent_blind_frac > 0.0:
            for tname, tmask in self._sub_terrain_env_masks.items():
                if tname in ("flat", "robocon_stones_2rows", "random_stones"):
                    continue
                tids = tmask.nonzero(as_tuple=False).squeeze(-1)
                n_b = int(round(tids.numel() * float(self.cfg.persistent_blind_frac)))
                if n_b > 0:
                    self._persistent_blind_mask[tids[:n_b]] = True
        self.env._mgdp_persistent_blind_mask = self._persistent_blind_mask
        if (
            torch.any(self._persistent_blind_mask)
            and terrain is not None
            and getattr(terrain, "terrain_origins", None) is not None
            and getattr(terrain, "terrain_levels", None) is not None
        ):
            max_lvl = int(getattr(terrain, "max_terrain_level", 10))
            b_ids = self._persistent_blind_mask.nonzero(as_tuple=False).squeeze(-1)
            lo_b = min(int(self.cfg.blind_init_level_range[0]), max_lvl - 1)
            hi_b = min(max(lo_b + 1, int(self.cfg.blind_init_level_range[1])), max_lvl)
            terrain.terrain_levels[b_ids] = torch.randint(lo_b, hi_b, (b_ids.numel(),), device=self.device)
            terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            print(
                f"[MGDP] Persistent Blind Cohort: {b_ids.numel()}/{self.num_envs} rough envs "
                f"(frac={self.cfg.persistent_blind_frac:.2f}, init levels {lo_b}..{hi_b - 1})"
            )
        self._env_vis_drop = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._vis_drop_step = 0
        self._vis_env_id = self._pick_vis_env_id()

    def _sample_vis_drop(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self._env_vis_drop[env_ids] = False
        excl = self._is_pit_mask[env_ids] | self._is_deep_cliff_mask[env_ids]
        non_pit = ~excl
        if not torch.any(non_pit):
            return
        is_flat = self._is_flat_mask[env_ids]
        p_flat = float(self.cfg.vis_dropout_flat)
        p_rough = float(self.cfg.vis_dropout_rough)
        if p_flat > 0.0:
            flat_m = non_pit & is_flat
            if torch.any(flat_m):
                f_ids = env_ids[flat_m]
                self._env_vis_drop[f_ids] = torch.rand((f_ids.numel(),), device=self.device) < p_flat
        if p_rough > 0.0:
            rough_m = non_pit & (~is_flat)
            if torch.any(rough_m):
                r_ids = env_ids[rough_m]
                self._env_vis_drop[r_ids] = torch.rand((r_ids.numel(),), device=self.device) < p_rough
        self._env_vis_drop[env_ids] |= self._persistent_blind_mask[env_ids]
        self._env_vis_drop[env_ids] &= ~excl

    def _pick_vis_env_id(self) -> int:
        origin_z = self.env.scene.env_origins[:, 2]
        pit_ids = ((origin_z >= 0.08) & (origin_z <= 0.15)).nonzero(as_tuple=False).squeeze(-1)
        if pit_ids.numel() > 0:
            return int(pit_ids[0].item())
        stairs_mask = self._sub_terrain_env_masks.get("stairs_climb_up")
        if stairs_mask is not None and torch.any(stairs_mask):
            cand = stairs_mask.nonzero(as_tuple=False).squeeze(-1)
            terrain = self.env.scene.terrain
            if getattr(terrain, "terrain_levels", None) is not None:
                best = int(torch.argmax(terrain.terrain_levels[cand]).item())
                return int(cand[best].item())
            return int(cand[0].item())
        return 0

    def set_wm_trainable(self, trainable: bool) -> None:
        self.cfg.freeze_wm = not trainable
        self.world_model.train(trainable)
        for p in self.world_model.parameters():
            p.requires_grad = trainable

    def set_actor_trainable(self, trainable: bool) -> None:
        self.cfg.freeze_actor = not trainable
        self.actor_critic.train(trainable)
        for p in self.actor_critic.parameters():
            p.requires_grad = trainable

    def _extract_height_grid(self, privileged: torch.Tensor) -> torch.Tensor:
        nx, ny = self.cfg.wm_cfg.height_nx, self.cfg.wm_cfg.height_ny
        return privileged[:, 7 : 7 + nx * ny].view(self.num_envs, 1, nx, ny)

    def _compute_gate_target_and_weight(self, privileged: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pit_target = self._is_pit_mask.float()
        gw = torch.ones((self.num_envs,), device=self.device)
        if not getattr(self.actor_critic, "freeze_all_except_stone_gate", False):
            return pit_target, gw
        h_grid = self._extract_height_grid(privileged)[:, 0]  # (N, 33, 21): x in [-0.45,+1.15], y in [-0.50,+0.50]
        h_ref = h_grid[:, 7:12, 8:13].median(dim=-1).values.median(dim=-1).values
        left_min = h_grid[:, 7:15, :2].amin(dim=(1, 2))
        right_min = h_grid[:, 7:15, -2:].amin(dim=(1, 2))
        side_drop = (left_min < (h_ref - 0.05)) | (right_min < (h_ref - 0.05))
        both_deep_side = (left_min < (h_ref - 0.25)) & (right_min < (h_ref - 0.25))
        fwd_center_drop = (h_grid[:, 11:, 5:16] < (h_ref[:, None, None] - 0.05)).float().mean(dim=(1, 2)) >= 0.08
        fwd_deep_drop = (h_grid[:, 11:, 5:16] < (h_ref[:, None, None] - 0.25)).float().mean(dim=(1, 2)) >= 0.08

        # Anchor stairs (especially wide down-stairs top edge where ~both_deep_side & fwd_deep_drop) firmly at 0.0
        if torch.any(self._is_stairs_up_mask):
            gw = torch.where(self._is_stairs_up_mask, torch.full_like(gw, 1.5), gw)
        if torch.any(self._is_stairs_down_mask):
            gw = torch.where(self._is_stairs_down_mask, torch.full_like(gw, 1.5), gw)
            gw = torch.where(self._is_stairs_down_mask & fwd_deep_drop, torch.full_like(gw, 3.0), gw)

        # Shallow platform_dropoff (0.08-0.18m, pit_target=0): mask narrow mid-slab, emphasize drop-off edge (2.0*2=4.0)
        if torch.any(self._is_dropoff_mask):
            gw = torch.where(self._is_dropoff_mask & side_drop & (~fwd_center_drop), torch.zeros_like(gw), gw)
            gw = torch.where(self._is_dropoff_mask & side_drop & fwd_center_drop, torch.full_like(gw, 2.0), gw)

        # Deep narrow platform_cliff_deep (0.80m wide, 0.40-0.50m, pit_target=1 ONLY at narrow deep cliff edge)
        if torch.any(self._is_deep_cliff_mask):
            rel_z = self.env.scene["robot"].data.root_pos_w[:, 2] - self.env.scene.env_origins[:, 2]
            on_deep_plat = self._is_deep_cliff_mask & (rel_z > 0.15)
            deep_cliff_edge = on_deep_plat & both_deep_side & fwd_deep_drop
            pit_target = torch.where(on_deep_plat, torch.ones_like(pit_target), pit_target)
            # Default mask ALL deep-cliff frames (fallen, mid-slab, wide) so only genuine narrow deep cliff edges supervise 1.0
            gw = torch.where(self._is_deep_cliff_mask, torch.zeros_like(gw), gw)
            gw = torch.where(deep_cliff_edge, torch.full_like(gw, 3.0), gw)

        # Preserve robocon_stones_2rows g=0.999+ (2.5 weight, masked past Bay 2 tile boundary)
        if torch.any(self._is_robocon_mask):
            dx = self.env.scene["robot"].data.root_pos_w[:, 0] - self.env.scene.env_origins[:, 0]
            gw = torch.where(self._is_robocon_mask, torch.full_like(gw, 2.5), gw)
            gw = torch.where(self._is_robocon_mask & (dx > 5.80), torch.zeros_like(gw), gw)

        # Explicit blind guard: mem_tok=0 must always target 0.0
        pit_target = torch.where(self._env_vis_drop, torch.zeros_like(pit_target), pit_target)
        gw = torch.where(self._env_vis_drop, torch.ones_like(gw), gw)
        return pit_target, gw

    def _get_raw_depth(self) -> torch.Tensor:
        return self.camera.data.output["distance_to_image_plane"]

    def _build_motion_ctx(self, obs: torch.Tensor, proprio_hist: torch.Tensor) -> torch.Tensor:
        """Build 12-dim visual-inertial odometry context: [ang_vel(3), gravity(3), cmd(3), est_lin_vel(3)]."""
        est_vel = self.actor_critic.estimate_proprio(proprio_hist)[:, 0:3].detach()
        obs_head = obs[:, 0:9]
        if self.cfg.wm_cfg.mask_cmd_in_mctx:
            obs_head = torch.cat([obs[:, 0:6], torch.zeros_like(obs[:, 6:9])], dim=-1)
        return torch.cat([obs_head, est_vel], dim=-1)

    def save(self, path: Path, include_deploy: bool = False) -> None:
        ckpt = {
            "iter": self.current_iter,
            "world_model": self.world_model.state_dict(),
            "wm_optimizer": self.wm_optimizer.state_dict(),
            "actor_critic": self.actor_critic.state_dict(),
            "ppo_optimizer": self.ppo.optimizer.state_dict(),
            "best_reward": self.best_reward,
            "best_wm_loss": self.best_wm_loss,
            "wm_cfg": self.cfg.wm_cfg.__dict__,
            "ac_cfg": self.cfg.ac_cfg.__dict__,
        }
        torch.save(ckpt, path)
        if include_deploy:
            self.export_deploy_policy(path.parent / "policy_deploy.pt")

    def export_deploy_policy(self, out_path: Path) -> Path:
        """Export self-contained TorchScript deploy policy (runs in MuJoCo & real Go2+D435)."""
        self.world_model.eval()
        self.actor_critic.eval()
        deploy = MGDPDeployModule(self.world_model, self.actor_critic).to("cpu").eval()
        dummy_obs = torch.zeros(1, self.cfg.ac_cfg.num_obs)
        dummy_hist = torch.zeros(1, self.cfg.ac_cfg.num_proprio_hist)
        dummy_depth = torch.zeros(
            1, self.cfg.wm_cfg.depth_channels, self.cfg.wm_cfg.depth_height, self.cfg.wm_cfg.depth_width
        )
        dummy_h = torch.zeros(1, 1, self.cfg.wm_cfg.memory_dim)
        dummy_mem = torch.zeros(1, self.cfg.wm_cfg.memory_dim)
        dummy_upd = torch.ones(1, 1)
        traced = torch.jit.trace(deploy, (dummy_obs, dummy_hist, dummy_depth, dummy_h, dummy_mem, dummy_upd))
        traced.save(str(out_path))
        self.world_model.to(self.device)
        self.actor_critic.to(self.device)
        if not self.cfg.freeze_wm:
            self.world_model.train()
        self.actor_critic.train()
        return out_path

    def load(
        self, path: str | Path, load_optimizer: bool = True, load_policy: bool = True, load_wm: bool = True
    ) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        wm_shape_adapted = False
        if load_wm and "world_model" in ckpt:
            wm_sd = dict(ckpt["world_model"])
            gru_key = "memory_gru.weight_ih_l0"
            if gru_key in wm_sd:
                cur_w = self.world_model.state_dict()[gru_key]
                src_w = wm_sd[gru_key]
                if src_w.shape[0] == cur_w.shape[0] and src_w.shape[1] < cur_w.shape[1]:
                    padded = torch.zeros_like(cur_w)
                    padded[:, : src_w.shape[1]] = src_w.to(cur_w.device, cur_w.dtype)
                    wm_sd[gru_key] = padded
                    wm_shape_adapted = True
                    print(
                        f"[MGDP] Adapted {gru_key} {tuple(src_w.shape)} -> {tuple(cur_w.shape)} "
                        f"(zero-init new odometry inputs)"
                    )
            self.world_model.load_state_dict(wm_sd)
        src_use_expert = bool(ckpt.get("ac_cfg", {}).get("use_stone_expert", False))
        src_use_hist_res = bool(ckpt.get("ac_cfg", {}).get("use_proprio_hist_res", False))
        hist_res_upgraded = False
        if load_policy and "actor_critic" in ckpt:
            if self.actor_critic.use_stone_expert and not src_use_expert:
                missing, _ = self.actor_critic.load_state_dict(ckpt["actor_critic"], strict=False)
                self.actor_critic.init_stone_expert_from_base()
                print(
                    f"[MGDP] Upgraded base policy -> Clock-Free Gated Stone Expert "
                    f"(initialized from Stage-1 weights; {len(missing)} new stone tensors)"
                )
            elif self.actor_critic.use_proprio_hist_res and not src_use_hist_res:
                missing, unexpected = self.actor_critic.load_state_dict(ckpt["actor_critic"], strict=False)
                assert len(unexpected) == 0, f"Unexpected keys during proprio_hist_res upgrade: {unexpected}"
                assert all(k.startswith("proprio_hist_res.") for k in missing), (
                    f"Non-proprio_hist_res missing keys during upgrade: {missing}"
                )
                hist_res_upgraded = True
                print(
                    f"[MGDP] Upgraded ActorCritic -> Proprio-Hist Residual Blind Bypass "
                    f"(zero-init; {len(missing)} new tensors, 0 unexpected)"
                )
            else:
                self.actor_critic.load_state_dict(ckpt["actor_critic"], strict=True)
        if load_optimizer:
            if load_wm and "wm_optimizer" in ckpt and not self.cfg.freeze_wm and not wm_shape_adapted:
                self.wm_optimizer.load_state_dict(ckpt["wm_optimizer"])
            if (
                load_policy
                and "ppo_optimizer" in ckpt
                and not (self.actor_critic.use_stone_expert and not src_use_expert)
                and not hist_res_upgraded
            ):
                self.ppo.optimizer.load_state_dict(ckpt["ppo_optimizer"])
                self.ppo.learning_rate = float(self.ppo.optimizer.param_groups[-1]["lr"])
            self.current_iter = int(ckpt.get("iter", 0))
            self.best_reward = float(ckpt.get("best_reward", -float("inf")))
            self.best_wm_loss = float(ckpt.get("best_wm_loss", float("inf")))

    def _build_anchor_motion_ctx(self, obs: torch.Tensor, proprio_hist: torch.Tensor) -> torch.Tensor:
        est_vel = self.anchor_ac.estimate_proprio(proprio_hist)[:, 0:3].detach()
        return torch.cat([obs[:, 0:9], est_vel], dim=-1)

    def load_anchor(self, path: str | Path) -> None:
        """Load frozen golden teacher checkpoint for non-pit behavioral anchoring."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        src_ac = ckpt.get("ac_cfg", {})
        self.anchor_wm = MGDPWorldModel(self.cfg.wm_cfg).to(self.device)
        anchor_ac_cfg = replace(
            self.cfg.ac_cfg,
            history_len=int(src_ac.get("history_len", self.cfg.ac_cfg.history_len)),
            num_proprio_hist=int(src_ac.get("num_proprio_hist", self.cfg.ac_cfg.num_proprio_hist)),
            use_proprio_encoder=bool(src_ac.get("use_proprio_encoder", self.cfg.ac_cfg.use_proprio_encoder)),
            proprio_latent_dim=int(src_ac.get("proprio_latent_dim", self.cfg.ac_cfg.proprio_latent_dim)),
            use_stone_expert=False,
            detach_base_from_ppo=False,
            use_proprio_hist_res=bool(src_ac.get("use_proprio_hist_res", False)),
            blind_gate_proprio_res=bool(src_ac.get("blind_gate_proprio_res", False)),
            freeze_stone_from_ppo=False,
            freeze_base_exact=False,
            freeze_proprio_estimator=False,
            freeze_proprio_hist_res=False,
            freeze_all_except_blind_res=False,
            freeze_all_except_stone_gate=False,
            train_stone_gate=False,
        )
        self.anchor_ac = MGDPActorCritic(anchor_ac_cfg).to(self.device)
        self.anchor_wm.load_state_dict(ckpt["world_model"], strict=True)
        self.anchor_ac.load_state_dict(ckpt["actor_critic"], strict=True)
        self.anchor_wm.eval()
        self.anchor_ac.eval()
        for p in self.anchor_wm.parameters():
            p.requires_grad = False
        for p in self.anchor_ac.parameters():
            p.requires_grad = False
        self.anchor_gru_hidden = self.anchor_wm.init_hidden(self.num_envs, self.device)
        self.anchor_mem_token = torch.zeros((self.num_envs, self.cfg.wm_cfg.memory_dim), device=self.device)

    @torch.no_grad()
    def reset_base_from_anchor(self) -> None:
        """Reset Stage-1 base modules (proprio_estimator, visual_norm, actor, log_std) from loaded anchor_ac."""
        if self.anchor_ac is None:
            raise RuntimeError("reset_base_from_anchor requires load_anchor() first.")
        self.actor_critic.proprio_estimator.load_state_dict(self.anchor_ac.proprio_estimator.state_dict())
        self.actor_critic.visual_norm.load_state_dict(self.anchor_ac.visual_norm.state_dict())
        self.actor_critic.actor.load_state_dict(self.anchor_ac.actor.state_dict())
        self.actor_critic.log_std.copy_(self.anchor_ac.log_std)
        if self.actor_critic.detach_base_from_ppo:
            for p in self.actor_critic.proprio_estimator.parameters():
                p.requires_grad = False
            self.actor_critic.log_std.requires_grad = False
        print("[MGDP] Reset base (proprio_estimator, visual_norm, actor, log_std) verbatim from Stage-1 locked anchor")

    def learn(self, num_iterations: int | None = None) -> dict[str, float]:
        iters = num_iterations if num_iterations is not None else self.cfg.max_iterations
        obs_dict, _ = self.env.reset()
        if getattr(self.actor_critic, "freeze_all_except_stone_gate", False):
            base_env = getattr(self.env, "unwrapped", self.env)
            max_ep_len = int(getattr(base_env, "max_episode_length", 0))
            if max_ep_len > 1 and hasattr(base_env, "episode_length_buf"):
                base_env.episode_length_buf.random_(0, max_ep_len)
        all_ids = torch.arange(self.num_envs, device=self.device)
        self._sample_vis_drop(all_ids)
        self.depth_proc.reset(all_ids, self._get_raw_depth(), camera_sensor=self.camera)
        self.gru_hidden.zero_()
        self.gru_hidden_m.zero_()
        if self.anchor_gru_hidden is not None:
            self.anchor_gru_hidden.zero_()
        self._pending_reset_since_cam.zero_()

        obs = obs_dict["policy"]
        self.proprio_hist_buf.reset(all_ids, obs[:, : self.proprio_obs_dim])
        proprio_hist = self.proprio_hist_buf.get_flat()
        privileged = obs_dict["privileged"]

        # Prime initial memory token (original + left-right mirrored twin for exact PPO symmetry)
        self.world_model.eval()
        self.actor_critic.eval()
        with torch.inference_mode():
            init_mctx = self._build_motion_ctx(obs, proprio_hist)
            self.current_mem_token, self.gru_hidden = self.world_model.infer_step(
                self.depth_proc.noisy_stack, init_mctx, self.gru_hidden
            )
            self.current_mem_token_m, self.gru_hidden_m = self.world_model.infer_step(
                mirror_depth(self.depth_proc.noisy_stack), mirror_motion_ctx(init_mctx), self.gru_hidden_m
            )
            if self.anchor_wm is not None:
                anc_mctx = self._build_anchor_motion_ctx(obs, proprio_hist)
                self.anchor_mem_token, self.anchor_gru_hidden = self.anchor_wm.infer_step(
                    self.depth_proc.noisy_stack, anc_mctx, self.anchor_gru_hidden
                )

        rew_buf = deque(maxlen=100)
        len_buf = deque(maxlen=100)
        cur_rew = torch.zeros(self.num_envs, device=self.device)
        cur_len = torch.zeros(self.num_envs, device=self.device)
        last_metrics: dict[str, float] = {}

        start_iter = self.current_iter
        end_iter = start_iter + iters

        for it in range(start_iter, end_iter):
            t0 = time.perf_counter()
            self.world_model.eval()
            self.actor_critic.eval()
            ep_log_sum: dict[str, float] = {}
            ep_log_cnt: dict[str, int] = {}
            last_ep_log: dict[str, float] = {}

            with torch.inference_mode():
                for _ in range(self.cfg.ppo_cfg.num_steps_per_env):
                    self._vis_drop_step += 1
                    if (self.cfg.vis_dropout_rough > 0.0 or self.cfg.vis_dropout_flat > 0.0) and (
                        self._vis_drop_step % 100 == 0
                    ):
                        sub_ids = (
                            (torch.rand((self.num_envs,), device=self.device) < 0.15)
                            .nonzero(as_tuple=False)
                            .squeeze(-1)
                        )
                        self._sample_vis_drop(sub_ids)
                    drop_col = self._env_vis_drop.unsqueeze(-1)
                    actor_vis = torch.where(drop_col, torch.zeros_like(self.current_mem_token), self.current_mem_token)
                    actor_vis_m = torch.where(
                        drop_col, torch.zeros_like(self.current_mem_token_m), self.current_mem_token_m
                    )
                    actions, log_probs, mu, sigma = self.actor_critic.act(obs, proprio_hist, actor_vis)
                    values = self.actor_critic.evaluate(obs, privileged)
                    anc_act = None
                    anc_mask = None
                    if self.anchor_ac is not None or self.actor_critic.use_stone_expert:
                        if self.cfg.anchor_flat_only:
                            cmd_xy = torch.norm(obs[:, 6:8], dim=-1)
                            cmd_wz = torch.abs(obs[:, 8])
                            anchor_cmd_ok = (cmd_xy < 0.05) | (cmd_xy >= 0.22) | (cmd_wz >= 0.15)
                            anc_mask = (self._is_flat_mask & (~self._env_vis_drop) & anchor_cmd_ok).float()
                        else:
                            anc_mask = (~self._is_pit_mask).float()
                        if self.anchor_ac is not None:
                            anc_vis = torch.where(drop_col, torch.zeros_like(self.anchor_mem_token), self.anchor_mem_token)
                            anc_act = self.anchor_ac.act_inference(obs, proprio_hist, anc_vis)
                        else:
                            anc_act = torch.zeros((self.num_envs, self.cfg.ac_cfg.num_actions), device=self.device)

                    next_obs_dict, rewards, terminated, truncated, extras = self.env.step(actions)
                    dones = terminated | truncated

                    # Timeout bootstrapping
                    if torch.any(truncated):
                        next_v = self.actor_critic.evaluate(
                            next_obs_dict["policy"], next_obs_dict["privileged"]
                        )
                        rewards = rewards + self.cfg.ppo_cfg.gamma * next_v * truncated.float()

                    self.storage.add(
                        obs=obs,
                        proprio_hist=proprio_hist,
                        privileged=privileged,
                        visual_mem=actor_vis,
                        visual_mem_mirror=actor_vis_m,
                        actions=actions,
                        rewards=rewards,
                        dones=dones,
                        values=values,
                        log_probs=log_probs,
                        mu=mu,
                        sigma=sigma,
                        anchor_actions=anc_act,
                        anchor_mask=anc_mask,
                        pit_mask=(gtw := self._compute_gate_target_and_weight(privileged))[0],
                        gate_weight=gtw[1],
                    )

                    cur_rew += rewards
                    cur_len += 1
                    done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                    has_resets = done_ids.numel() > 0
                    if (has_resets or not last_ep_log) and isinstance(extras, dict) and isinstance(extras.get("log"), dict):
                        for k, v in extras["log"].items():
                            val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                            if np.isfinite(val):
                                last_ep_log[k] = val
                                if has_resets:
                                    ep_log_sum[k] = ep_log_sum.get(k, 0.0) + val
                                    ep_log_cnt[k] = ep_log_cnt.get(k, 0) + 1
                    if done_ids.numel() > 0:
                        rew_buf.extend(cur_rew[done_ids].cpu().tolist())
                        len_buf.extend(cur_len[done_ids].cpu().tolist())
                        cur_rew[done_ids] = 0.0
                        cur_len[done_ids] = 0.0
                        self.gru_hidden[:, done_ids, :] = 0.0
                        self.gru_hidden_m[:, done_ids, :] = 0.0
                        if self.anchor_gru_hidden is not None:
                            self.anchor_gru_hidden[:, done_ids, :] = 0.0
                        self._pending_reset_since_cam[done_ids] = True
                        self._sample_vis_drop(done_ids)
                        self.depth_proc.reset(done_ids, self._get_raw_depth(), camera_sensor=self.camera)

                    obs = next_obs_dict["policy"]
                    privileged = next_obs_dict["privileged"]
                    if done_ids.numel() > 0:
                        self.proprio_hist_buf.reset(done_ids, obs[:, : self.proprio_obs_dim])
                    alive_ids = (~dones).nonzero(as_tuple=False).squeeze(-1)
                    if alive_ids.numel() > 0:
                        self.proprio_hist_buf.buf[alive_ids, :-1] = self.proprio_hist_buf.buf[alive_ids, 1:].clone()
                        self.proprio_hist_buf.buf[alive_ids, -1] = obs[alive_ids, : self.proprio_obs_dim]
                    proprio_hist = self.proprio_hist_buf.get_flat()

                    noisy_stack, clean_stack, refreshed = self.depth_proc.step(self._get_raw_depth())
                    if refreshed:
                        hidden_before = self.gru_hidden.clone()
                        motion_ctx = self._build_motion_ctx(obs, proprio_hist)
                        self.current_mem_token, self.gru_hidden = self.world_model.infer_step(
                            noisy_stack, motion_ctx, self.gru_hidden
                        )
                        self.current_mem_token_m, self.gru_hidden_m = self.world_model.infer_step(
                            mirror_depth(noisy_stack), mirror_motion_ctx(motion_ctx), self.gru_hidden_m
                        )
                        if self.anchor_wm is not None:
                            anc_mctx = self._build_anchor_motion_ctx(obs, proprio_hist)
                            self.anchor_mem_token, self.anchor_gru_hidden = self.anchor_wm.infer_step(
                                noisy_stack, anc_mctx, self.anchor_gru_hidden
                            )
                        height_grid = self._extract_height_grid(privileged)
                        self.wm_buffer.push(
                            noisy_depth=noisy_stack,
                            clean_depth=clean_stack,
                            height=height_grid,
                            motion_ctx=motion_ctx,
                            dones=self._pending_reset_since_cam,
                            hidden_in=hidden_before,
                        )
                        self._pending_reset_since_cam.zero_()
                    elif done_ids.numel() > 0:
                        ns_d = self.depth_proc.noisy_stack[done_ids]
                        mc_d = self._build_motion_ctx(obs[done_ids], proprio_hist[done_ids])
                        tok_d, h_d = self.world_model.infer_step(ns_d, mc_d, self.gru_hidden[:, done_ids, :])
                        tok_dm, h_dm = self.world_model.infer_step(
                            mirror_depth(ns_d), mirror_motion_ctx(mc_d), self.gru_hidden_m[:, done_ids, :]
                        )
                        self.current_mem_token[done_ids] = tok_d
                        self.gru_hidden[:, done_ids, :] = h_d
                        self.current_mem_token_m[done_ids] = tok_dm
                        self.gru_hidden_m[:, done_ids, :] = h_dm
                        if self.anchor_wm is not None:
                            amc_d = self._build_anchor_motion_ctx(obs[done_ids], proprio_hist[done_ids])
                            atok_d, ah_d = self.anchor_wm.infer_step(
                                ns_d, amc_d, self.anchor_gru_hidden[:, done_ids, :]
                            )
                            self.anchor_mem_token[done_ids] = atok_d
                            self.anchor_gru_hidden[:, done_ids, :] = ah_d

                last_values = self.actor_critic.evaluate(obs, privileged)
                self.storage.compute_returns(last_values, self.cfg.ppo_cfg.gamma, self.cfg.ppo_cfg.lam)

            t_collect = time.perf_counter() - t0

            # 1. PPO + Proprio Estimator update (skipped cleanly during --freeze_actor WM warmup)
            t1 = time.perf_counter()
            if self.cfg.freeze_actor:
                self.actor_critic.eval()
                self.storage.clear()
                ppo_metrics = {
                    "ppo/surrogate": 0.0,
                    "ppo/value": 0.0,
                    "ppo/entropy": 0.0,
                    "ppo/est_vel_mse": 0.0,
                    "ppo/est_foot_mse": 0.0,
                    "ppo/sym_loss": 0.0,
                    "ppo/anchor_loss": 0.0,
                    "ppo/gate_loss": 0.0,
                    "ppo/kl": 0.0,
                    "ppo/lr": self.ppo.learning_rate,
                }
            else:
                self.actor_critic.train()
                ppo_metrics = self.ppo.update(self.storage)

            # 2. World Model K-step BPTT update
            wm_metrics: dict[str, float] = {}
            if not self.cfg.freeze_wm and self.wm_buffer.ready:
                self.world_model.train()
                accum: dict[str, float] = {}
                for _ in range(self.cfg.wm_cfg.updates_per_iter):
                    nd, cd, hm, mc, dn, h0 = self.wm_buffer.sample_batch(self.cfg.wm_cfg.mini_batch_size)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        wm_loss, m = self.world_model.compute_sequence_loss(nd, cd, hm, mc, dn, h0)
                    self.wm_optimizer.zero_grad()
                    wm_loss.backward()
                    nn.utils.clip_grad_norm_(self.world_model.parameters(), self.cfg.wm_cfg.grad_clip)
                    self.wm_optimizer.step()
                    for k, v in m.items():
                        accum[k] = accum.get(k, 0.0) + v
                wm_metrics = {k: v / self.cfg.wm_cfg.updates_per_iter for k, v in accum.items()}
            t_learn = time.perf_counter() - t1

            self.current_iter = it + 1
            mean_rew = float(np.mean(rew_buf)) if len(rew_buf) > 0 else float(cur_rew.mean().item())
            mean_len = float(np.mean(len_buf)) if len(len_buf) > 0 else float(cur_len.mean().item())
            terrain_obj = getattr(self.env.scene, "terrain", None)
            has_levels = (
                terrain_obj is not None
                and hasattr(terrain_obj, "terrain_levels")
                and terrain_obj.terrain_levels is not None
            )
            terrain_lvl = float(terrain_obj.terrain_levels.float().mean().item()) if has_levels else 0.0
            sub_lvl_metrics: dict[str, float] = {}
            s_up_str = ""
            st2_str = ""
            if has_levels and self._sub_terrain_env_masks:
                lvls_f = terrain_obj.terrain_levels.float()
                for tname, tmask in self._sub_terrain_env_masks.items():
                    if torch.any(tmask):
                        m_val = float(lvls_f[tmask].mean().item())
                        sub_lvl_metrics[f"Curriculum/level_{tname}"] = m_val
                        if tname == "stairs_climb_up":
                            s_up_str = f" s_up={m_val:.2f}"
                        elif tname == "robocon_stones_2rows":
                            st2_str = f" st2={m_val:.2f}"
                stairs_mask = self._sub_terrain_env_masks.get("stairs_climb_up")
                if stairs_mask is not None and torch.any(self._persistent_blind_mask):
                    bs_m = stairs_mask & self._persistent_blind_mask
                    ss_m = stairs_mask & (~self._persistent_blind_mask)
                    if torch.any(bs_m) and torch.any(ss_m):
                        bs_lvl = float(lvls_f[bs_m].mean().item())
                        ss_lvl = float(lvls_f[ss_m].mean().item())
                        sub_lvl_metrics["Curriculum/level_blind_stairs_up"] = bs_lvl
                        sub_lvl_metrics["Curriculum/level_sighted_stairs_up"] = ss_lvl
                        s_up_str = f" bs_up={bs_lvl:.2f} ss_up={ss_lvl:.2f}"
            # Live velocity tracking telemetry (actual vs commanded |vx|)
            act_speed = float(torch.norm(self.storage.privileged[:, :, 0:2], dim=-1).mean().item())
            cmd_speed = float(torch.norm(self.storage.obs[:, :, 6:8], dim=-1).mean().item())
            vel_err = float(
                torch.norm(self.storage.privileged[:, :, 0:2] - self.storage.obs[:, :, 6:8], dim=-1).mean().item()
            )
            fps = (self.num_envs * self.cfg.ppo_cfg.num_steps_per_env) / max(t_collect + t_learn, 1e-6)
            w0 = self.actor_critic.actor[0].weight.detach()
            prop_dim = self.cfg.ac_cfg.proprio_latent_dim if self.actor_critic.use_proprio_encoder else 0
            prop_start = self.cfg.ac_cfg.num_obs + self.cfg.ac_cfg.proprio_est_dim
            vis_start = prop_start + prop_dim
            w_prop_norm = float(w0[:, prop_start:vis_start].norm().item()) if prop_dim > 0 else 0.0
            w_vis_norm = float(w0[:, vis_start:].norm().item())
            w_clk_norm = float(w0[:, 45:47].norm().item()) if self.cfg.ac_cfg.num_obs >= 47 else 0.0
            act_std_mean = float(self.actor_critic.action_std.mean().item())
            stone_extras: dict[str, float] = {}
            stone_str = ""
            if self.actor_critic.use_stone_expert:
                with torch.no_grad():
                    sw0 = self.actor_critic.stone_expert[0].weight.detach()
                    s_obs_dim = min(45, self.cfg.ac_cfg.num_obs)
                    s_vis_start = s_obs_dim + self.cfg.ac_cfg.proprio_est_dim + prop_dim
                    sw_vis_norm = float(sw0[:, s_vis_start:].norm().item())
                    s_act_std = float(self.actor_critic.stone_action_std.mean().item())
                    g_all = (
                        torch.sigmoid(
                            self.actor_critic.stone_gate_logit(self.storage.visual_mem.flatten(0, 1)).squeeze(-1)
                        )
                        .view(self.cfg.ppo_cfg.num_steps_per_env, self.num_envs)
                        .mean(dim=0)
                    )

                    def _sub_gate(name: str, fallback: float = 0.0) -> float:
                        m = self._sub_terrain_env_masks.get(name)
                        return float(g_all[m].mean().item()) if (m is not None and torch.any(m)) else fallback

                    gf = _sub_gate("flat")
                    gs = _sub_gate("stairs_climb_up")
                    gs_dn = _sub_gate("stairs_walk_down")
                    gbox = _sub_gate("discrete_boxes")
                    gslp = _sub_gate("rough_slope")
                    gdrop = _sub_gate("platform_dropoff")
                    gdeep = _sub_gate("platform_cliff_deep")
                    gst = _sub_gate("robocon_stones_2rows")
                    grand = _sub_gate("random_stones")
                    gblind = float(
                        torch.sigmoid(
                            self.actor_critic.stone_gate_logit(
                                torch.zeros((1, self.cfg.wm_cfg.memory_dim), device=self.device)
                            )
                        ).item()
                    )
                    stone_extras = {
                        "policy/stone_w_vis_norm": sw_vis_norm,
                        "policy/stone_action_std": s_act_std,
                        "gate/g_flat": gf,
                        "gate/g_stairs": gs,
                        "gate/g_stairs_down": gs_dn,
                        "gate/g_boxes": gbox,
                        "gate/g_slope": gslp,
                        "gate/g_dropoff": gdrop,
                        "gate/g_deep_cliff": gdeep,
                        "gate/g_blind": gblind,
                        "gate/g_stones": gst,
                        "gate/g_rand": grand,
                    }
                    drop_log = (
                        f" gdrop={gdrop:.2f} gdeep={gdeep:.2f} gl={ppo_metrics.get('ppo/gate_loss', 0.0):.4f}"
                        if (torch.any(self._is_dropoff_mask) or torch.any(self._is_deep_cliff_mask))
                        else ""
                    )
                    stone_str = (
                        f" swvis={sw_vis_norm:.2f} g(f/s/dn/b/st)={gf:.2f}/{gs:.2f}/{gs_dn:.2f}/{gblind:.2f}/{gst:.2f}"
                        f"{drop_log}"
                    )

            last_metrics = {
                "train/mean_reward": mean_rew,
                "train/mean_ep_len": mean_len,
                "train/terrain_level": terrain_lvl,
                "train/act_speed": act_speed,
                "train/cmd_speed": cmd_speed,
                "train/vel_err": vel_err,
                "perf/fps": fps,
                "policy/w_prop_norm": w_prop_norm,
                "policy/w_vis_norm": w_vis_norm,
                "policy/w_clk_norm": w_clk_norm,
                "policy/action_std": act_std_mean,
                **stone_extras,
                **sub_lvl_metrics,
                **ppo_metrics,
                **wm_metrics,
            }
            for k, v in last_metrics.items():
                self.writer.add_scalar(k, v, self.current_iter)
            ep_log_avg = (
                {k: ep_log_sum[k] / ep_log_cnt[k] for k in ep_log_sum if ep_log_cnt.get(k, 0) > 0}
                if ep_log_sum
                else last_ep_log
            )
            for k, v in ep_log_avg.items():
                self.writer.add_scalar(k, v, self.current_iter)

            if self.current_iter % self.cfg.log_interval == 0 or self.current_iter == end_iter:
                wm_str = (
                    f"wm={wm_metrics.get('wm/total', 0.0):.4f} "
                    f"(d={wm_metrics.get('wm/depth_mse', 0.0):.4f}, "
                    f"vh={wm_metrics.get('wm/visual_height_mse', 0.0):.4f}, "
                    f"nce={wm_metrics.get('wm/contrastive', 0.0):.3f})"
                    if wm_metrics
                    else "wm=warming_up"
                )
                anc_val = float(ppo_metrics.get("ppo/anchor_loss", 0.0))
                anc_str = f" anc={anc_val:.4f}" if self.anchor_ac is not None else ""
                prop_str = f" wprop={w_prop_norm:.2f}" if self.actor_critic.use_proprio_encoder else ""
                print(
                    f"[Iter {self.current_iter:5d}/{end_iter}] "
                    f"rew={mean_rew:6.2f} len={mean_len:5.1f} lvl={terrain_lvl:.2f}{s_up_str}{st2_str} "
                    f"spd={act_speed:.2f}/{cmd_speed:.2f}(err={vel_err:.2f}) | "
                    f"lr={ppo_metrics['ppo/lr']:.1e} kl={ppo_metrics['ppo/kl']:.4f} "
                    f"val={ppo_metrics['ppo/value']:.4f} sym={ppo_metrics.get('ppo/sym_loss', 0.0):.4f}{anc_str}"
                    f"{prop_str} wvis={w_vis_norm:.2f}{stone_str} vel_est={ppo_metrics['ppo/est_vel_mse']:.4f} | {wm_str} | "
                    f"fps={fps:,.0f}"
                )

            if self.current_iter % self.cfg.vis_interval == 0 or self.current_iter == end_iter:
                self.world_model.eval()
                self.actor_critic.eval()
                with torch.inference_mode():
                    vid = self._pick_vis_env_id()
                    self._vis_env_id = vid
                    vis_mctx = self._build_motion_ctx(obs[vid : vid + 1], proprio_hist[vid : vid + 1])
                    _, _, den_d, pred_h = self.world_model.predict_diagnostics(
                        self.depth_proc.noisy_stack[vid : vid + 1], vis_mctx, self.gru_hidden[:, vid : vid + 1, :]
                    )
                    true_h = self._extract_height_grid(privileged)[vid : vid + 1]
                    _save_diagnostic_panels(
                        self.vis_dir,
                        self.depth_proc.noisy_stack[vid : vid + 1],
                        den_d,
                        self.depth_proc.clean_stack[vid : vid + 1],
                        pred_h,
                        true_h,
                    )

            if mean_rew > self.best_reward and len(rew_buf) >= 10:
                self.best_reward = mean_rew
                self.save(self.log_dir / "model_best.pt", include_deploy=True)
                self.export_deploy_policy(self.log_dir / "policy_deploy_best.pt")

            if wm_metrics:
                vh_cur = float(wm_metrics["wm/visual_height_mse"])
                self._wm_vh_ema = vh_cur if self._wm_vh_ema is None else (0.85 * self._wm_vh_ema + 0.15 * vh_cur)
                if self.current_iter >= start_iter + 25 and self._wm_vh_ema < self.best_wm_loss:
                    self.best_wm_loss = self._wm_vh_ema
                    self.save(self.log_dir / "wm_best.pt", include_deploy=False)

            if self.current_iter % self.cfg.save_interval == 0 or self.current_iter == end_iter:
                self.save(self.log_dir / f"model_{self.current_iter}.pt", include_deploy=False)
                self.export_deploy_policy(self.log_dir / f"policy_deploy_{self.current_iter}.pt")
                self.save(self.log_dir / "model_last.pt", include_deploy=True)

        self.writer.close()
        return last_metrics
