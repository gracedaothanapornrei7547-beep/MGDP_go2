"""MGDP PPO + Proprioceptive Estimator + Compact RolloutStorage."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from mgdp_lab.algo.actor_critic import MGDPActorCritic
from mgdp_lab.algo.symmetry import (
    mirror_actions,
    mirror_est_proprio,
    mirror_obs,
    mirror_privileged,
    mirror_proprio_hist,
)


@dataclass
class PPOCfg:
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    estimator_loss_coef: float = 1.0
    symmetry_loss_coef: float = 0.0
    use_symmetry_aug: bool = True
    anchor_loss_coef: float = 0.0
    gate_loss_coef: float = 2.0
    base_lr_scale: float = 0.15
    base_lr_cap: float = 5.0e-5
    learning_rate: float = 1.0e-3
    min_learning_rate: float = 1.0e-5
    max_learning_rate: float = 2.0e-3
    desired_kl: float = 0.01
    schedule: str = "adaptive"
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True


class RolloutStorage:
    def __init__(
        self,
        num_envs: int,
        num_steps: int,
        obs_dim: int,
        hist_dim: int,
        priv_dim: int,
        vis_dim: int,
        act_dim: int,
        device: torch.device | str,
    ):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.device = torch.device(device)

        self.obs = torch.zeros((num_steps, num_envs, obs_dim), device=self.device)
        self.proprio_hist = torch.zeros((num_steps, num_envs, hist_dim), device=self.device)
        self.privileged = torch.zeros((num_steps, num_envs, priv_dim), device=self.device)
        self.visual_mem = torch.zeros((num_steps, num_envs, vis_dim), device=self.device)
        self.visual_mem_mirror = torch.zeros((num_steps, num_envs, vis_dim), device=self.device)
        self.actions = torch.zeros((num_steps, num_envs, act_dim), device=self.device)
        self.rewards = torch.zeros((num_steps, num_envs), device=self.device)
        self.dones = torch.zeros((num_steps, num_envs), dtype=torch.bool, device=self.device)
        self.values = torch.zeros((num_steps, num_envs), device=self.device)
        self.log_probs = torch.zeros((num_steps, num_envs), device=self.device)
        self.mu = torch.zeros((num_steps, num_envs, act_dim), device=self.device)
        self.sigma = torch.zeros((num_steps, num_envs, act_dim), device=self.device)
        self.anchor_actions = torch.zeros((num_steps, num_envs, act_dim), device=self.device)
        self.anchor_mask = torch.zeros((num_steps, num_envs), device=self.device)
        self.pit_mask = torch.zeros((num_steps, num_envs), device=self.device)
        self.gate_weight = torch.ones((num_steps, num_envs), device=self.device)

        self.returns = torch.zeros((num_steps, num_envs), device=self.device)
        self.advantages = torch.zeros((num_steps, num_envs), device=self.device)
        self.step = 0

    def add(
        self,
        obs: torch.Tensor,
        proprio_hist: torch.Tensor,
        privileged: torch.Tensor,
        visual_mem: torch.Tensor,
        visual_mem_mirror: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        values: torch.Tensor,
        log_probs: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        anchor_actions: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        pit_mask: torch.Tensor | None = None,
        gate_weight: torch.Tensor | None = None,
    ) -> None:
        s = self.step
        self.obs[s].copy_(obs)
        self.proprio_hist[s].copy_(proprio_hist)
        self.privileged[s].copy_(privileged)
        self.visual_mem[s].copy_(visual_mem)
        self.visual_mem_mirror[s].copy_(visual_mem_mirror)
        self.actions[s].copy_(actions)
        self.rewards[s].copy_(rewards)
        self.dones[s].copy_(dones)
        self.values[s].copy_(values)
        self.log_probs[s].copy_(log_probs)
        self.mu[s].copy_(mu)
        self.sigma[s].copy_(sigma)
        if anchor_actions is not None and anchor_mask is not None:
            self.anchor_actions[s].copy_(anchor_actions)
            self.anchor_mask[s].copy_(anchor_mask)
            self.pit_mask[s].copy_(pit_mask if pit_mask is not None else (1.0 - anchor_mask))
        else:
            self.anchor_actions[s].zero_()
            self.anchor_mask[s].zero_()
            self.pit_mask[s].copy_(pit_mask) if pit_mask is not None else self.pit_mask[s].zero_()
        if gate_weight is not None:
            self.gate_weight[s].copy_(gate_weight)
        else:
            self.gate_weight[s].fill_(1.0)
        self.step += 1

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        gae = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.num_steps)):
            next_val = last_values if t == self.num_steps - 1 else self.values[t + 1]
            not_done = (~self.dones[t]).float()
            delta = self.rewards[t] + gamma * not_done * next_val - self.values[t]
            gae = delta + gamma * lam * not_done * gae
            self.returns[t] = gae + self.values[t]
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def clear(self) -> None:
        self.step = 0

    def mini_batches(self, num_mini_batches: int, num_epochs: int):
        batch_size = self.num_envs * self.num_steps
        mini_size = batch_size // num_mini_batches
        obs = self.obs.flatten(0, 1)
        hist = self.proprio_hist.flatten(0, 1)
        priv = self.privileged.flatten(0, 1)
        vis = self.visual_mem.flatten(0, 1)
        vis_m = self.visual_mem_mirror.flatten(0, 1)
        acts = self.actions.flatten(0, 1)
        vals = self.values.flatten(0, 1)
        rets = self.returns.flatten(0, 1)
        advs = self.advantages.flatten(0, 1)
        old_lp = self.log_probs.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sig = self.sigma.flatten(0, 1)
        anc_act = self.anchor_actions.flatten(0, 1)
        anc_msk = self.anchor_mask.flatten(0, 1)
        pit_msk = self.pit_mask.flatten(0, 1)
        gate_w = self.gate_weight.flatten(0, 1)

        for _ in range(num_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            for i in range(num_mini_batches):
                idx = perm[i * mini_size : (i + 1) * mini_size]
                yield (
                    obs[idx],
                    hist[idx],
                    priv[idx],
                    vis[idx],
                    vis_m[idx],
                    acts[idx],
                    vals[idx],
                    rets[idx],
                    advs[idx],
                    old_lp[idx],
                    old_mu[idx],
                    old_sig[idx],
                    anc_act[idx],
                    anc_msk[idx],
                    pit_msk[idx],
                    gate_w[idx],
                )


class MGDPPPO:
    """PPO + Proprioceptive Estimator optimizer."""

    def __init__(self, actor_critic: MGDPActorCritic, cfg: PPOCfg | None = None):
        self.actor_critic = actor_critic
        self.cfg = cfg if cfg is not None else PPOCfg()
        self.learning_rate = self.cfg.learning_rate
        if self.actor_critic.use_stone_expert:
            base_params, stone_params = self.actor_critic.param_groups()
            base_lr = (
                min(6.0e-5, self.learning_rate * 0.25)
                if self.actor_critic.detach_base_from_ppo
                else min(self.cfg.base_lr_cap, self.learning_rate * self.cfg.base_lr_scale)
            )
            groups = []
            if base_params:
                groups.append({"params": base_params, "lr": base_lr, "role": "base"})
            if stone_params:
                groups.append({"params": stone_params, "lr": self.learning_rate, "role": "stone"})
            assert groups, "MGDPPPO requires at least one trainable parameter group"
            self.optimizer = optim.Adam(groups, lr=self.learning_rate)
        else:
            trainable = [p for p in self.actor_critic.parameters() if p.requires_grad]
            self.optimizer = optim.Adam(trainable, lr=self.learning_rate)

    def update(self, storage: RolloutStorage) -> dict[str, float]:
        tot_surr = 0.0
        tot_val = 0.0
        tot_ent = 0.0
        tot_vel = 0.0
        tot_foot = 0.0
        tot_sym = 0.0
        tot_anc = 0.0
        tot_gate = 0.0
        tot_kl = 0.0
        n_upd = 0

        gate_only = bool(getattr(self.actor_critic, "freeze_all_except_stone_gate", False))

        for (
            obs_b,
            hist_b,
            priv_b,
            vis_b,
            vis_m_b,
            act_b,
            old_val_b,
            ret_b,
            adv_b,
            old_lp_b,
            old_mu_b,
            old_sig_b,
            anc_act_b,
            anc_msk_b,
            pit_msk_b,
            gate_w_b,
        ) in storage.mini_batches(self.cfg.num_mini_batches, self.cfg.num_learning_epochs):
            if gate_only:
                pit_target = pit_msk_b
                gate_logit = self.actor_critic.stone_gate_logit(vis_b).squeeze(-1)
                gate_logit_m = self.actor_critic.stone_gate_logit(vis_m_b).squeeze(-1)
                fp_w = torch.where(pit_target < 0.5, 2.0, 1.0)
                eff_w = gate_w_b * fp_w
                w_sum = eff_w.sum().clamp(min=1.0)
                bce_o = F.binary_cross_entropy_with_logits(gate_logit, pit_target, reduction="none")
                bce_m = F.binary_cross_entropy_with_logits(gate_logit_m, pit_target, reduction="none")
                gate_bce = (0.5 * (bce_o + bce_m) * eff_w).sum() / w_sum
                sym_per = (torch.sigmoid(gate_logit_m) - torch.sigmoid(gate_logit).detach()).pow(2)
                gw_sum = gate_w_b.sum().clamp(min=1.0)
                gate_sym = (sym_per * gate_w_b).sum() / gw_sum
                gate_loss = gate_bce + 0.5 * gate_sym
                loss = self.cfg.gate_loss_coef * gate_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [p for p in self.actor_critic.parameters() if p.requires_grad],
                    self.cfg.max_grad_norm,
                )
                self.optimizer.step()
                tot_gate += float(gate_loss.item())
                n_upd += 1
                continue
            orig_bs = obs_b.shape[0]
            obs_dim = obs_b.shape[-1]
            if self.cfg.use_symmetry_aug:
                obs_in = torch.cat([obs_b, mirror_obs(obs_b)], dim=0)
                hist_in = torch.cat([hist_b, mirror_proprio_hist(hist_b, obs_dim=obs_dim)], dim=0)
                priv_in = torch.cat([priv_b, mirror_privileged(priv_b)], dim=0)
                vis_in = torch.cat([vis_b, vis_m_b], dim=0)
                act_in = torch.cat([act_b, mirror_actions(act_b)], dim=0)
                old_lp_in = torch.cat([old_lp_b, old_lp_b], dim=0)
                old_val_in = torch.cat([old_val_b, old_val_b], dim=0)
                ret_in = torch.cat([ret_b, ret_b], dim=0)
                adv_in = torch.cat([adv_b, adv_b], dim=0)
                est_tgt_in = torch.cat([priv_b[:, 0:7], mirror_est_proprio(priv_b[:, 0:7])], dim=0)
            else:
                obs_in = obs_b
                hist_in = hist_b
                priv_in = priv_b
                vis_in = vis_b
                act_in = act_b
                old_lp_in = old_lp_b
                old_val_in = old_val_b
                ret_in = ret_b
                adv_in = adv_b
                est_tgt_in = priv_b[:, 0:7]

            new_lp, entropy, val, mu, sig, est_proprio = self.actor_critic.evaluate_actions(
                obs_in, hist_in, priv_in, vis_in, act_in
            )
            mu_orig = mu[:orig_bs]
            sig_orig = sig[:orig_bs]
            val_orig = val[:orig_bs]

            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(sig_orig / (old_sig_b + 1e-6) + 1e-6)
                    + (old_sig_b.pow(2) + (old_mu_b - mu_orig).pow(2)) / (2.0 * sig_orig.pow(2) + 1e-6)
                    - 0.5,
                    dim=-1,
                ).mean()
                tot_kl += float(kl.item())

            ratio = torch.exp((new_lp - old_lp_in).clamp(-20.0, 20.0))
            surr1 = -adv_in * ratio
            surr2 = -adv_in * ratio.clamp(1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param)
            surr_loss = torch.max(surr1, surr2).mean()

            if self.cfg.use_clipped_value_loss:
                val_clipped = old_val_in + (val - old_val_in).clamp(-self.cfg.clip_param, self.cfg.clip_param)
                val_loss = torch.max((val - ret_in).pow(2), (val_clipped - ret_in).pow(2)).mean()
            else:
                val_loss = (val - ret_in).pow(2).mean()

            ent_loss = entropy[:orig_bs].mean()

            # MGDP proprioceptive estimator supervision: lin_vel (0:3) + foot_heights (3:7)
            vel_loss = F.mse_loss(est_proprio[:, 0:3], est_tgt_in[:, 0:3])
            foot_loss = F.mse_loss(est_proprio[:, 3:7], est_tgt_in[:, 3:7])
            est_loss = vel_loss + foot_loss
            est_trainable = any(p.requires_grad for p in self.actor_critic.proprio_estimator.parameters())

            # Exact Left-Right Mirror Symmetry Consistency (Mittal et al. ICRA 2024):
            # Enforces actor(mirror(s)) == mirror(actor(s)), critic(mirror(s)) == critic(s),
            # and estimator(mirror(hist)) == mirror(est_target), eliminating limping & crabbing!
            sym_loss = torch.zeros((), device=obs_b.device)
            if self.cfg.symmetry_loss_coef > 0.0:
                obs_m = mirror_obs(obs_b)
                hist_m = mirror_proprio_hist(hist_b, obs_dim=obs_dim)
                priv_m = mirror_privileged(priv_b)
                mu_m, est_m = self.actor_critic.actor_mean(obs_m, hist_m, vis_m_b)
                val_m = self.actor_critic.evaluate(obs_m, priv_m)
                sym_act = F.mse_loss(mu_m, mirror_actions(mu_orig))
                sym_val = F.mse_loss(val_m, val_orig.detach())
                sym_est = F.mse_loss(est_m, mirror_est_proprio(priv_b[:, 0:7]))
                sym_loss = sym_act + 0.25 * sym_val + (0.5 * sym_est if est_trainable else 0.0)

            anchor_loss = torch.zeros((), device=obs_b.device)
            if (
                self.cfg.anchor_loss_coef > 0.0
                and not getattr(self.actor_critic, "freeze_base_exact", False)
                and not getattr(self.actor_critic, "freeze_all_except_blind_res", False)
            ):
                msk_sum = anc_msk_b.sum()
                if msk_sum > 0.5:
                    if self.actor_critic.detach_base_from_ppo:
                        base_mu = self.actor_critic.base_actor_mean(obs_b, hist_b, vis_b)
                        obs_m_a = mirror_obs(obs_b)
                        hist_m_a = mirror_proprio_hist(hist_b, obs_dim=obs_dim)
                        base_mu_m = self.actor_critic.base_actor_mean(obs_m_a, hist_m_a, vis_m_b)
                        anc_orig = F.mse_loss(base_mu, anc_act_b, reduction="none").mean(dim=-1)
                        anc_mirr = F.mse_loss(base_mu_m, mirror_actions(anc_act_b), reduction="none").mean(dim=-1)
                        anc_sym = F.mse_loss(base_mu_m, mirror_actions(base_mu.detach()), reduction="none").mean(dim=-1)
                        per_step = anc_orig + anc_mirr + 0.5 * anc_sym
                    else:
                        per_step = F.mse_loss(mu_orig, anc_act_b, reduction="none").mean(dim=-1)
                    anchor_loss = (per_step * anc_msk_b).sum() / msk_sum

            gate_loss = torch.zeros((), device=obs_b.device)
            gate_trainable = (
                self.actor_critic.use_stone_expert
                and any(p.requires_grad for p in self.actor_critic.stone_gate.parameters())
            )
            if gate_trainable and self.cfg.gate_loss_coef > 0.0:
                pit_target = pit_msk_b
                gate_logit = self.actor_critic.stone_gate_logit(vis_b).squeeze(-1)
                fp_w = torch.where(pit_target < 0.5, 2.0, 1.0) * gate_w_b
                gate_bce = (F.binary_cross_entropy_with_logits(gate_logit, pit_target, reduction="none") * fp_w).mean()
                gate_m_prob = torch.sigmoid(self.actor_critic.stone_gate_logit(vis_m_b).squeeze(-1))
                gate_sym = ((gate_m_prob - torch.sigmoid(gate_logit).detach()).pow(2) * gate_w_b).mean()
                gate_loss = gate_bce + 0.5 * gate_sym

            loss = (
                surr_loss
                + self.cfg.value_loss_coef * val_loss
                - self.cfg.entropy_coef * ent_loss
                + (self.cfg.estimator_loss_coef * est_loss if est_trainable else 0.0)
                + self.cfg.symmetry_loss_coef * sym_loss
                + self.cfg.anchor_loss_coef * anchor_loss
                + self.cfg.gate_loss_coef * gate_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in self.actor_critic.parameters() if p.requires_grad],
                self.cfg.max_grad_norm,
            )
            self.optimizer.step()

            tot_surr += float(surr_loss.item())
            tot_val += float(val_loss.item())
            tot_ent += float(ent_loss.item())
            tot_vel += float(vel_loss.item())
            tot_foot += float(foot_loss.item())
            tot_sym += float(sym_loss.item())
            tot_anc += float(anchor_loss.item())
            tot_gate += float(gate_loss.item())
            n_upd += 1

        storage.clear()
        inv = 1.0 / max(1, n_upd)
        mean_kl = tot_kl * inv
        if (not gate_only) and self.cfg.schedule == "adaptive" and self.cfg.desired_kl > 0.0:
            if mean_kl > self.cfg.desired_kl * 2.0:
                self.learning_rate = max(self.cfg.min_learning_rate, self.learning_rate / 1.5)
            elif 0.0 < mean_kl < self.cfg.desired_kl / 2.0:
                self.learning_rate = min(self.cfg.max_learning_rate, self.learning_rate * 1.5)
            for g in self.optimizer.param_groups:
                if g.get("role") == "base":
                    g["lr"] = (
                        min(6.0e-5, self.learning_rate * 0.25)
                        if self.actor_critic.detach_base_from_ppo
                        else min(self.cfg.base_lr_cap, self.learning_rate * self.cfg.base_lr_scale)
                    )
                else:
                    g["lr"] = self.learning_rate
        return {
            "ppo/surrogate": tot_surr * inv,
            "ppo/value": tot_val * inv,
            "ppo/entropy": tot_ent * inv,
            "ppo/est_vel_mse": tot_vel * inv,
            "ppo/est_foot_mse": tot_foot * inv,
            "ppo/sym_loss": tot_sym * inv,
            "ppo/anchor_loss": tot_anc * inv,
            "ppo/gate_loss": tot_gate * inv,
            "ppo/kl": mean_kl,
            "ppo/lr": self.learning_rate,
        }
