"""MGDP Asymmetric Actor-Critic, Proprioceptive State Estimator, and Deployable Export Wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Normal

from mgdp_lab.algo.world_model import MGDPWorldModel


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int, act=nn.ELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(act())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


@dataclass
class ActorCriticCfg:
    num_obs: int = 45  # 45 pure clock-free proprioception
    history_len: int = 10
    num_proprio_hist: int = 450  # history_len * 45
    num_privileged: int = 700  # lin_vel(3) + foot_h(4) + height_scan(33*21=693)
    num_actions: int = 12
    proprio_est_dim: int = 7  # est_lin_vel(3) + est_foot_h(4)
    use_proprio_encoder: bool = True
    proprio_latent_dim: int = 64
    proprio_encoder_hidden_dims: tuple[int, ...] = (256, 128)
    visual_mem_dim: int = 96
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
    estimator_hidden_dims: tuple[int, ...] = (256, 128)
    init_noise_std: float = 0.8
    use_stone_expert: bool = False
    stone_init_noise_std: float = 0.5
    detach_base_from_ppo: bool = False
    use_proprio_hist_res: bool = False
    blind_gate_proprio_res: bool = False
    freeze_stone_from_ppo: bool = False
    freeze_base_exact: bool = False
    freeze_proprio_estimator: bool = False
    freeze_proprio_hist_res: bool = False
    freeze_all_except_blind_res: bool = False
    freeze_all_except_stone_gate: bool = False
    train_stone_gate: bool = False


class MGDPActorCritic(nn.Module):
    """MGDP Asymmetric Actor-Critic.

    - Deployable Actor receives: [obs (45), proprio_estimator(proprio_hist) (7), LayerNorm(proprio_encoder(proprio_hist)) (64), LayerNorm(visual_mem) (96)] = 212 dim
      (or legacy without proprio_encoder / with optional stone_expert).
    - Training-only Critic receives:  [obs (45), privileged (700)] = 745 dim
    """

    def __init__(self, cfg: ActorCriticCfg | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else ActorCriticCfg()
        self.use_stone_expert = bool(self.cfg.use_stone_expert)
        self.freeze_stone_from_ppo = bool(self.cfg.freeze_stone_from_ppo and self.use_stone_expert)
        self.freeze_base_exact = bool(self.cfg.freeze_base_exact and self.use_stone_expert)
        self.freeze_proprio_estimator = bool(self.cfg.freeze_proprio_estimator)
        self.freeze_proprio_hist_res = bool(self.cfg.freeze_proprio_hist_res)
        self.freeze_all_except_blind_res = bool(self.cfg.freeze_all_except_blind_res)
        self.freeze_all_except_stone_gate = bool(self.cfg.freeze_all_except_stone_gate)
        assert (
            sum(
                [
                    self.freeze_stone_from_ppo,
                    self.freeze_base_exact,
                    self.freeze_all_except_blind_res,
                    self.freeze_all_except_stone_gate,
                ]
            )
            <= 1
        ), "freeze_stone_from_ppo, freeze_base_exact, freeze_all_except_blind_res, and freeze_all_except_stone_gate are mutually exclusive"
        self.detach_base_from_ppo = bool((self.cfg.detach_base_from_ppo or self.freeze_base_exact) and self.use_stone_expert)
        self.use_proprio_hist_res = bool(self.cfg.use_proprio_hist_res)
        self.blind_gate_proprio_res = bool(self.cfg.blind_gate_proprio_res and self.use_proprio_hist_res)
        if self.freeze_all_except_blind_res:
            assert self.use_proprio_hist_res and self.blind_gate_proprio_res, (
                "freeze_all_except_blind_res requires use_proprio_hist_res=True and blind_gate_proprio_res=True"
            )
        self.use_proprio_encoder = bool(self.cfg.use_proprio_encoder)

        self.proprio_estimator = _build_mlp(
            self.cfg.num_proprio_hist,
            self.cfg.estimator_hidden_dims,
            self.cfg.proprio_est_dim,
            act=nn.ELU,
        )
        if self.use_proprio_encoder:
            self.proprio_encoder = _build_mlp(
                self.cfg.num_proprio_hist,
                self.cfg.proprio_encoder_hidden_dims,
                self.cfg.proprio_latent_dim,
                act=nn.ELU,
            )
            self.proprio_latent_norm = nn.LayerNorm(self.cfg.proprio_latent_dim)
        else:
            self.proprio_encoder = None
            self.proprio_latent_norm = None
        self.visual_norm = nn.LayerNorm(self.cfg.visual_mem_dim)
        if self.use_proprio_hist_res:
            self.proprio_hist_res = nn.Sequential(
                nn.Linear(self.cfg.num_proprio_hist, 128),
                nn.ELU(),
                nn.Linear(128, self.cfg.visual_mem_dim),
            )
            nn.init.zeros_(self.proprio_hist_res[-1].weight)
            nn.init.zeros_(self.proprio_hist_res[-1].bias)
        else:
            self.proprio_hist_res = None
        prop_lat_dim = self.cfg.proprio_latent_dim if self.use_proprio_encoder else 0
        actor_in_dim = self.cfg.num_obs + self.cfg.proprio_est_dim + prop_lat_dim + self.cfg.visual_mem_dim
        critic_in_dim = self.cfg.num_obs + self.cfg.num_privileged

        self.actor = _build_mlp(actor_in_dim, self.cfg.actor_hidden_dims, self.cfg.num_actions, act=nn.ELU)
        self.critic = _build_mlp(critic_in_dim, self.cfg.critic_hidden_dims, 1, act=nn.ELU)
        self.log_std = nn.Parameter(torch.full((self.cfg.num_actions,), float(torch.tensor(self.cfg.init_noise_std).log())))

        if self.use_stone_expert:
            stone_obs_dim = min(45, self.cfg.num_obs)
            stone_in_dim = stone_obs_dim + self.cfg.proprio_est_dim + prop_lat_dim + self.cfg.visual_mem_dim
            self.stone_visual_norm = nn.LayerNorm(self.cfg.visual_mem_dim)
            self.stone_expert = _build_mlp(
                stone_in_dim, self.cfg.actor_hidden_dims, self.cfg.num_actions, act=nn.ELU
            )
            self.stone_gate = _build_mlp(self.cfg.visual_mem_dim, (64,), 1, act=nn.ELU)
            nn.init.normal_(self.stone_gate[-1].weight, std=1e-2)
            nn.init.constant_(self.stone_gate[-1].bias, -1.5)
            self.stone_log_std = nn.Parameter(
                torch.full((self.cfg.num_actions,), float(torch.tensor(self.cfg.stone_init_noise_std).log()))
            )

        if self.freeze_proprio_estimator or self.detach_base_from_ppo:
            for p in self.proprio_estimator.parameters():
                p.requires_grad = False
        if self.detach_base_from_ppo:
            self.log_std.requires_grad = False
        if self.freeze_stone_from_ppo and self.use_stone_expert:
            for mod in (self.stone_visual_norm, self.stone_expert, self.stone_gate):
                for p in mod.parameters():
                    p.requires_grad = False
            self.stone_log_std.requires_grad = False
        if self.freeze_base_exact and self.use_stone_expert:
            mods_to_freeze = [self.proprio_estimator, self.visual_norm, self.actor]
            if not bool(getattr(self.cfg, "train_stone_gate", False)):
                mods_to_freeze.append(self.stone_gate)
            if self.proprio_encoder is not None and self.proprio_latent_norm is not None:
                mods_to_freeze.extend([self.proprio_encoder, self.proprio_latent_norm])
            if self.proprio_hist_res is not None:
                mods_to_freeze.append(self.proprio_hist_res)
            for mod in mods_to_freeze:
                for p in mod.parameters():
                    p.requires_grad = False
            self.log_std.requires_grad = False
        if self.freeze_proprio_hist_res and self.proprio_hist_res is not None:
            for p in self.proprio_hist_res.parameters():
                p.requires_grad = False
        if self.freeze_all_except_blind_res:
            mods_to_freeze = [self.proprio_estimator, self.visual_norm, self.actor]
            if self.proprio_encoder is not None and self.proprio_latent_norm is not None:
                mods_to_freeze.extend([self.proprio_encoder, self.proprio_latent_norm])
            if self.use_stone_expert:
                mods_to_freeze.extend([self.stone_visual_norm, self.stone_expert, self.stone_gate])
            for mod in mods_to_freeze:
                for p in mod.parameters():
                    p.requires_grad = False
            self.log_std.requires_grad = False
            if self.use_stone_expert:
                self.stone_log_std.requires_grad = False
        if self.freeze_all_except_stone_gate:
            assert self.use_stone_expert, "freeze_all_except_stone_gate requires use_stone_expert=True"
            for p in self.parameters():
                p.requires_grad = False
            for p in self.stone_gate.parameters():
                p.requires_grad = True

        self.distribution: Normal | None = None

    @property
    def action_std(self) -> torch.Tensor:
        return torch.exp(self.log_std.clamp(-3.5, 0.0))

    @property
    def stone_action_std(self) -> torch.Tensor:
        if not self.use_stone_expert:
            return self.action_std
        return torch.exp(self.stone_log_std.clamp(-3.5, 0.0))

    @torch.no_grad()
    def init_stone_expert_from_base(self) -> None:
        """Warm-start clock-free stone expert from loaded Stage-1 base actor (dropping clock cols 45:47)."""
        if not self.use_stone_expert:
            return
        self.stone_visual_norm.weight.copy_(self.visual_norm.weight)
        self.stone_visual_norm.bias.copy_(self.visual_norm.bias)
        stone_obs_dim = min(45, self.cfg.num_obs)
        base_w0 = self.actor[0].weight
        stone_w0 = self.stone_expert[0].weight
        stone_w0[:, :stone_obs_dim].copy_(base_w0[:, :stone_obs_dim])
        prop_lat_dim = self.cfg.proprio_latent_dim if self.use_proprio_encoder else 0
        tail_dim = self.cfg.proprio_est_dim + prop_lat_dim + self.cfg.visual_mem_dim
        stone_w0[:, stone_obs_dim : stone_obs_dim + tail_dim].copy_(
            base_w0[:, self.cfg.num_obs : self.cfg.num_obs + tail_dim]
        )
        self.stone_expert[0].bias.copy_(self.actor[0].bias)
        for src_layer, dst_layer in zip(self.actor[1:], self.stone_expert[1:]):
            if isinstance(src_layer, nn.Linear) and isinstance(dst_layer, nn.Linear):
                dst_layer.weight.copy_(src_layer.weight)
                dst_layer.bias.copy_(src_layer.bias)
        self.stone_log_std.fill_(float(torch.tensor(self.cfg.stone_init_noise_std).log()))
        nn.init.normal_(self.stone_gate[-1].weight, std=1e-2)
        nn.init.constant_(self.stone_gate[-1].bias, -1.5)

    def stone_gate_logit(self, visual_mem: torch.Tensor) -> torch.Tensor:
        if not self.use_stone_expert:
            return torch.zeros((visual_mem.shape[0], 1), device=visual_mem.device, dtype=visual_mem.dtype)
        return self.stone_gate(visual_mem)

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return (base_params, stone_and_critic_params) filtered to requires_grad parameters."""
        hist_res_params = (
            list(self.proprio_hist_res.parameters())
            if (self.use_proprio_hist_res and self.proprio_hist_res is not None)
            else []
        )
        prop_enc_params = (
            list(self.proprio_encoder.parameters()) + list(self.proprio_latent_norm.parameters())
            if (self.use_proprio_encoder and self.proprio_encoder is not None and self.proprio_latent_norm is not None)
            else []
        )
        base_all = (
            list(self.proprio_estimator.parameters())
            + prop_enc_params
            + list(self.visual_norm.parameters())
            + hist_res_params
            + list(self.actor.parameters())
            + [self.log_std]
        )
        base_params = [p for p in base_all if p.requires_grad]
        if not self.use_stone_expert:
            return base_params, [p for p in self.critic.parameters() if p.requires_grad]
        stone_all = (
            list(self.stone_visual_norm.parameters())
            + list(self.stone_expert.parameters())
            + list(self.stone_gate.parameters())
            + [self.stone_log_std]
            + list(self.critic.parameters())
        )
        stone_params = [p for p in stone_all if p.requires_grad]
        return base_params, stone_params

    def estimate_proprio(self, proprio_hist: torch.Tensor) -> torch.Tensor:
        return self.proprio_estimator(proprio_hist)

    def _compute_vis_feat(self, proprio_hist: torch.Tensor, visual_mem: torch.Tensor) -> torch.Tensor:
        vis_norm = self.visual_norm(visual_mem)
        if self.use_proprio_hist_res and self.proprio_hist_res is not None:
            res = self.proprio_hist_res(proprio_hist)
            if self.blind_gate_proprio_res:
                vis_energy = (visual_mem * visual_mem).mean(dim=-1, keepdim=True)
                blind_gate = torch.exp(-vis_energy / 5.0e-4)
                vis_norm = vis_norm + blind_gate * res
            else:
                vis_norm = vis_norm + res
        return vis_norm

    def _build_actor_in(
        self,
        obs: torch.Tensor,
        proprio_hist: torch.Tensor,
        est_proprio: torch.Tensor,
        visual_mem: torch.Tensor,
    ) -> torch.Tensor:
        vis_norm = self._compute_vis_feat(proprio_hist, visual_mem)
        if self.use_proprio_encoder and self.proprio_encoder is not None and self.proprio_latent_norm is not None:
            prop_lat = self.proprio_latent_norm(self.proprio_encoder(proprio_hist))
            return torch.cat([obs, est_proprio.detach(), prop_lat, vis_norm], dim=-1)
        return torch.cat([obs, est_proprio.detach(), vis_norm], dim=-1)

    def base_actor_mean(
        self, obs: torch.Tensor, proprio_hist: torch.Tensor, visual_mem: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            est_proprio = self.proprio_estimator(proprio_hist)
        actor_in = self._build_actor_in(obs, proprio_hist, est_proprio, visual_mem)
        return self.actor(actor_in)

    def _blended_mean_and_gate(
        self, obs: torch.Tensor, proprio_hist: torch.Tensor, visual_mem: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        est_proprio = self.proprio_estimator(proprio_hist)
        actor_in = self._build_actor_in(obs, proprio_hist, est_proprio, visual_mem)
        base_mean = self.actor(actor_in)
        if not self.use_stone_expert:
            g = torch.zeros((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)
            return base_mean, est_proprio, g
        stone_obs_dim = min(45, obs.shape[-1])
        stone_vis = self.stone_visual_norm(visual_mem)
        if self.use_proprio_encoder and self.proprio_encoder is not None and self.proprio_latent_norm is not None:
            prop_lat = self.proprio_latent_norm(self.proprio_encoder(proprio_hist))
            stone_in = torch.cat([obs[:, :stone_obs_dim], est_proprio.detach(), prop_lat.detach(), stone_vis], dim=-1)
        else:
            stone_in = torch.cat([obs[:, :stone_obs_dim], est_proprio.detach(), stone_vis], dim=-1)
        stone_mean = self.stone_expert(stone_in)
        g = torch.clamp((torch.sigmoid(self.stone_gate(visual_mem)) - 0.05) / 0.90, 0.0, 1.0).detach()
        base_branch = base_mean.detach() if self.detach_base_from_ppo else base_mean
        mean = (1.0 - g) * base_branch + g * stone_mean
        return mean, est_proprio, g

    def _blended_std(self, g: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        if not self.use_stone_expert:
            return self.action_std.expand_as(mean)
        return (1.0 - g) * self.action_std.unsqueeze(0) + g * self.stone_action_std.unsqueeze(0)

    def actor_mean(
        self, obs: torch.Tensor, proprio_hist: torch.Tensor, visual_mem: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, est_proprio, _ = self._blended_mean_and_gate(obs, proprio_hist, visual_mem)
        return mean, est_proprio

    def act(
        self, obs: torch.Tensor, proprio_hist: torch.Tensor, visual_mem: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, _, g = self._blended_mean_and_gate(obs, proprio_hist, visual_mem)
        std = self._blended_std(g, mean)
        self.distribution = Normal(mean, std)
        actions = self.distribution.sample()
        log_prob = self.distribution.log_prob(actions).sum(dim=-1)
        return actions, log_prob, mean, std

    @torch.no_grad()
    def act_inference(self, obs: torch.Tensor, proprio_hist: torch.Tensor, visual_mem: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self._blended_mean_and_gate(obs, proprio_hist, visual_mem)
        return mean

    def evaluate(self, obs: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        critic_in = torch.cat([obs, privileged], dim=-1)
        return self.critic(critic_in).squeeze(-1)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        proprio_hist: torch.Tensor,
        privileged: torch.Tensor,
        visual_mem: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, est_proprio, g = self._blended_mean_and_gate(obs, proprio_hist, visual_mem)
        std = self._blended_std(g, mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.evaluate(obs, privileged)
        return log_prob, entropy, values, mean, std, est_proprio


class MGDPDeployModule(nn.Module):
    """Self-contained deployable policy module for MuJoCo Sim2Sim & Real Go2+D435 (TorchScript / ONNX).

    Inputs:
      - obs:          (B, 45) single-step clock-free proprioception (or legacy 47-dim)
      - proprio_hist: (B, K*45) K-step time-major 45-dim proprioception history
      - depth_stack:  (B, 2, H, W) normalized D435 depth in [0, 1]
      - gru_hidden:   (1, B, 96) persistent temporal memory state
      - prev_mem_tok: (B, 96) held visual memory token between 10 Hz camera ticks
      - update_vis:   (B, 1) float mask (1.0 on 10 Hz depth refresh, 0.0 on intermediate 50 Hz ticks)
    Outputs:
      - action:       (B, 12) normalized joint action
      - next_hidden:  (1, B, 96) updated/held temporal memory state
      - next_mem_tok: (B, 96) updated/held visual memory token
      - pred_height:  (B, 1, 33, 21) predicted ego-centric local elevation map in [-1, 1] m
    """

    def __init__(self, world_model: MGDPWorldModel, actor_critic: MGDPActorCritic):
        super().__init__()
        self.image_encoder = world_model.image_encoder
        self.memory_gru = world_model.memory_gru
        self.visual_height_decoder = world_model.visual_height_decoder
        self.mask_cmd_in_mctx = bool(getattr(world_model.cfg, "mask_cmd_in_mctx", False))
        self.proprio_estimator = actor_critic.proprio_estimator
        self.use_proprio_encoder = bool(getattr(actor_critic, "use_proprio_encoder", False))
        if self.use_proprio_encoder and actor_critic.proprio_encoder is not None and actor_critic.proprio_latent_norm is not None:
            self.proprio_encoder = actor_critic.proprio_encoder
            self.proprio_latent_norm = actor_critic.proprio_latent_norm
        else:
            self.proprio_encoder = None
            self.proprio_latent_norm = None
        self.visual_norm = actor_critic.visual_norm
        self.use_proprio_hist_res = bool(getattr(actor_critic, "use_proprio_hist_res", False))
        self.blind_gate_proprio_res = bool(getattr(actor_critic, "blind_gate_proprio_res", False)) and self.use_proprio_hist_res
        self.proprio_hist_res = actor_critic.proprio_hist_res if self.use_proprio_hist_res else None
        self.actor = actor_critic.actor
        self.use_stone_expert = bool(actor_critic.use_stone_expert)
        if self.use_stone_expert:
            self.stone_visual_norm = actor_critic.stone_visual_norm
            self.stone_expert = actor_critic.stone_expert
            self.stone_gate = actor_critic.stone_gate
        else:
            self.stone_visual_norm = None
            self.stone_expert = None
            self.stone_gate = None

    def forward(
        self,
        obs: torch.Tensor,
        proprio_hist: torch.Tensor,
        depth_stack: torch.Tensor,
        gru_hidden: torch.Tensor,
        prev_mem_tok: torch.Tensor,
        update_vis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vis_token = self.image_encoder(depth_stack)
        est_proprio = self.proprio_estimator(proprio_hist)
        # Visual-inertial odometry ctx: [base_ang_vel(0:3), projected_gravity(3:6), cmd(6:9), est_lin_vel(3)]
        if self.mask_cmd_in_mctx:
            motion_ctx = torch.cat(
                [obs[:, 0:6], torch.zeros_like(obs[:, 6:9]), est_proprio[:, 0:3]], dim=-1
            )
        else:
            motion_ctx = torch.cat([obs[:, 0:9], est_proprio[:, 0:3]], dim=-1)
        gru_in = torch.cat([vis_token, motion_ctx], dim=-1).unsqueeze(1)
        mem_out, cand_hidden = self.memory_gru(gru_in, gru_hidden)
        cand_mem = mem_out.squeeze(1)

        # Exact parity with training: update GRU & visual token ONLY on 10 Hz camera ticks
        u = update_vis.view(-1, 1)
        u3 = u.unsqueeze(0)
        mem_tok = u * cand_mem + (1.0 - u) * prev_mem_tok
        next_hidden = u3 * cand_hidden + (1.0 - u3) * gru_hidden

        vis_feat = self.visual_norm(mem_tok)
        if self.use_proprio_hist_res and self.proprio_hist_res is not None:
            res = self.proprio_hist_res(proprio_hist)
            if self.blind_gate_proprio_res:
                vis_energy = (mem_tok * mem_tok).mean(dim=-1, keepdim=True)
                blind_gate = torch.exp(-vis_energy / 5.0e-4)
                vis_feat = vis_feat + blind_gate * res
            else:
                vis_feat = vis_feat + res
        if (
            self.use_proprio_encoder
            and self.proprio_encoder is not None
            and self.proprio_latent_norm is not None
        ):
            prop_lat = self.proprio_latent_norm(self.proprio_encoder(proprio_hist))
            actor_in = torch.cat([obs, est_proprio, prop_lat, vis_feat], dim=-1)
        else:
            actor_in = torch.cat([obs, est_proprio, vis_feat], dim=-1)
        action = self.actor(actor_in)
        if (
            self.use_stone_expert
            and self.stone_expert is not None
            and self.stone_visual_norm is not None
            and self.stone_gate is not None
        ):
            if (
                self.use_proprio_encoder
                and self.proprio_encoder is not None
                and self.proprio_latent_norm is not None
            ):
                stone_in = torch.cat([obs[:, :45], est_proprio, prop_lat, self.stone_visual_norm(mem_tok)], dim=-1)
            else:
                stone_in = torch.cat([obs[:, :45], est_proprio, self.stone_visual_norm(mem_tok)], dim=-1)
            stone_action = self.stone_expert(stone_in)
            gate = torch.clamp((torch.sigmoid(self.stone_gate(mem_tok)) - 0.05) / 0.90, 0.0, 1.0)
            action = (1.0 - gate) * action + gate * stone_action
        pred_height = self.visual_height_decoder(mem_tok)
        return action, next_hidden, mem_tok, pred_height
