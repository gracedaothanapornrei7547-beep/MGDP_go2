"""MDP observation, reward, termination, and curriculum terms for MGDP-Lab."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
import isaaclab.envs.mdp as isaac_mdp
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _is_moving_cmd(cmd: torch.Tensor, lin_thr: float = 0.08, ang_thr: float = 0.10) -> torch.Tensor:
    """Unified moving-command mask shared by ALL locomotion/standstill rewards (zero deadzone mismatch)."""
    return (torch.norm(cmd[:, :2], dim=1) > lin_thr) | (torch.abs(cmd[:, 2]) > ang_thr)


class StructuredVelocityCommand(isaac_mdp.UniformVelocityCommand):
    """Velocity command generator with explicit standing, pure in-place yaw, and pure straight slices."""

    cfg: "StructuredVelocityCommandCfg"

    def _get_flat_col_mask(self) -> torch.Tensor | None:
        if not self.cfg.nonflat_forward_bias:
            return None
        cached = getattr(self, "_flat_col_mask_cache", None)
        if cached is not None:
            return cached
        terrain = getattr(self._env.scene, "terrain", None)
        gen_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        if (
            terrain is None
            or getattr(terrain, "terrain_types", None) is None
            or gen_cfg is None
            or getattr(gen_cfg, "sub_terrains", None) is None
        ):
            return None
        sub_names = list(gen_cfg.sub_terrains.keys())
        props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=np.float64)
        if props.sum() <= 0.0:
            return None
        props /= props.sum()
        cum = np.cumsum(props)
        num_cols = int(gen_cfg.num_cols)
        col_is_flat = [
            "flat" in sub_names[int(np.min(np.where(col / num_cols + 0.001 < cum)[0]))]
            for col in range(num_cols)
        ]
        mask = torch.tensor(col_is_flat, dtype=torch.bool, device=self.device)
        self._flat_col_mask_cache = mask
        return mask

    def _resample_flat_slice(self, flat_ids: torch.Tensor) -> None:
        n = flat_ids.numel()
        if n == 0:
            return
        u = torch.rand(n, device=self.device)
        p_stand = float(self.cfg.rel_standing_envs)
        p_yaw = float(self.cfg.rel_pure_yaw_envs)
        p_str = float(self.cfg.rel_pure_straight_envs)

        stand_m = u < p_stand
        yaw_m = (u >= p_stand) & (u < p_stand + p_yaw)
        str_m = (u >= p_stand + p_yaw) & (u < p_stand + p_yaw + p_str)

        self.is_standing_env[flat_ids] = stand_m
        if not (self.cfg.heading_command and self.cfg.rel_heading_envs > 0.0):
            self.is_heading_env[flat_ids] = False

        if yaw_m.any():
            yids = flat_ids[yaw_m]
            self.is_heading_env[yids] = False
            self.vel_command_b[yids, 0] = 0.0
            self.vel_command_b[yids, 1] = 0.0
            signs = torch.where(torch.rand(yids.numel(), device=self.device) < 0.5, -1.0, 1.0)
            mags = torch.empty(yids.numel(), device=self.device).uniform_(*self.cfg.pure_yaw_range)
            self.vel_command_b[yids, 2] = signs * mags

        if str_m.any():
            sids = flat_ids[str_m]
            self.is_heading_env[sids] = False
            self.vel_command_b[sids, 1] = 0.0
            self.vel_command_b[sids, 2] = 0.0
            fwd = torch.rand(sids.numel(), device=self.device) < 0.75
            vx_f = torch.empty(sids.numel(), device=self.device).uniform_(0.12, 1.35)
            vx_b = torch.empty(sids.numel(), device=self.device).uniform_(-0.90, -0.15)
            self.vel_command_b[sids, 0] = torch.where(fwd, vx_f, vx_b)

    def _resample_nonflat_slice(self, nf_ids: torch.Tensor) -> None:
        n = nf_ids.numel()
        if n == 0:
            return
        u = torch.rand(n, device=self.device)
        self.is_heading_env[nf_ids] = False

        if self.cfg.generalize_commands:
            m_stand = u < 0.05
            m_yaw = (u >= 0.05) & (u < 0.10)
            m_low_str = (u >= 0.10) & (u < 0.26)
            m_low = (u >= 0.26) & (u < 0.34)
            m_mid_str = (u >= 0.34) & (u < 0.62)
            m_curve = (u >= 0.62) & (u < 0.85)
            m_omni = u >= 0.85

            self.is_standing_env[nf_ids] = m_stand
            if m_stand.any():
                self.vel_command_b[nf_ids[m_stand]] = 0.0
            if m_yaw.any():
                yids = nf_ids[m_yaw]
                self.vel_command_b[yids, 0] = 0.0
                self.vel_command_b[yids, 1] = 0.0
                signs = torch.where(torch.rand(yids.numel(), device=self.device) < 0.5, -1.0, 1.0)
                self.vel_command_b[yids, 2] = signs * torch.empty(yids.numel(), device=self.device).uniform_(0.35, 0.90)
            if m_low_str.any():
                lsids = nf_ids[m_low_str]
                self.vel_command_b[lsids, 0] = torch.empty(lsids.numel(), device=self.device).uniform_(0.12, 0.35)
                self.vel_command_b[lsids, 1] = 0.0
                self.vel_command_b[lsids, 2] = 0.0
            if m_low.any():
                lids = nf_ids[m_low]
                self.vel_command_b[lids, 0] = torch.empty(lids.numel(), device=self.device).uniform_(0.15, 0.45)
                self.vel_command_b[lids, 1] = torch.empty(lids.numel(), device=self.device).uniform_(-0.15, 0.15)
                self.vel_command_b[lids, 2] = torch.empty(lids.numel(), device=self.device).uniform_(-0.45, 0.45)
            if m_mid_str.any():
                sids = nf_ids[m_mid_str]
                self.vel_command_b[sids, 0] = torch.empty(sids.numel(), device=self.device).uniform_(0.35, 1.35)
                self.vel_command_b[sids, 1] = 0.0
                self.vel_command_b[sids, 2] = 0.0
            if m_curve.any():
                cids = nf_ids[m_curve]
                self.vel_command_b[cids, 0] = torch.empty(cids.numel(), device=self.device).uniform_(0.25, 1.15)
                self.vel_command_b[cids, 1] = torch.empty(cids.numel(), device=self.device).uniform_(-0.20, 0.20)
                self.vel_command_b[cids, 2] = torch.empty(cids.numel(), device=self.device).uniform_(-0.60, 0.60)
            if m_omni.any():
                oids = nf_ids[m_omni]
                self.vel_command_b[oids, 0] = torch.empty(oids.numel(), device=self.device).uniform_(-0.50, 1.20)
                self.vel_command_b[oids, 1] = torch.empty(oids.numel(), device=self.device).uniform_(-0.40, 0.40)
                self.vel_command_b[oids, 2] = torch.empty(oids.numel(), device=self.device).uniform_(-0.80, 0.80)
            return

        m_stand = u < 0.05
        m_yaw = (u >= 0.05) & (u < 0.10)
        m_str = (u >= 0.10) & (u < 0.40)
        m_curve = (u >= 0.40) & (u < 0.70)
        m_omni = u >= 0.70

        self.is_standing_env[nf_ids] = m_stand
        if m_stand.any():
            self.vel_command_b[nf_ids[m_stand]] = 0.0
        if m_yaw.any():
            yids = nf_ids[m_yaw]
            self.vel_command_b[yids, 0] = 0.0
            self.vel_command_b[yids, 1] = 0.0
            signs = torch.where(torch.rand(yids.numel(), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[yids, 2] = signs * torch.empty(yids.numel(), device=self.device).uniform_(0.40, 0.80)
        if m_str.any():
            sids = nf_ids[m_str]
            self.vel_command_b[sids, 0] = torch.empty(sids.numel(), device=self.device).uniform_(0.40, 1.30)
            self.vel_command_b[sids, 1] = 0.0
            self.vel_command_b[sids, 2] = 0.0
        if m_curve.any():
            cids = nf_ids[m_curve]
            self.vel_command_b[cids, 0] = torch.empty(cids.numel(), device=self.device).uniform_(0.30, 1.10)
            self.vel_command_b[cids, 1] = torch.empty(cids.numel(), device=self.device).uniform_(-0.15, 0.15)
            self.vel_command_b[cids, 2] = torch.empty(cids.numel(), device=self.device).uniform_(-0.40, 0.40)
        if m_omni.any():
            oids = nf_ids[m_omni]
            self.vel_command_b[oids, 0] = torch.empty(oids.numel(), device=self.device).uniform_(-0.45, 1.15)
            self.vel_command_b[oids, 1] = torch.empty(oids.numel(), device=self.device).uniform_(-0.35, 0.35)
            self.vel_command_b[oids, 2] = torch.empty(oids.numel(), device=self.device).uniform_(-0.75, 0.75)

    def _get_stage2_col_types(self) -> torch.Tensor | None:
        cached = getattr(self, "_stage2_col_types_cache", None)
        if cached is not None:
            return cached
        terrain = getattr(self._env.scene, "terrain", None)
        gen_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        if (
            terrain is None
            or getattr(terrain, "terrain_types", None) is None
            or gen_cfg is None
            or getattr(gen_cfg, "sub_terrains", None) is None
        ):
            return None
        sub_names = list(gen_cfg.sub_terrains.keys())
        props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=np.float64)
        if props.sum() <= 0.0:
            return None
        props /= props.sum()
        cum = np.cumsum(props)
        num_cols = int(gen_cfg.num_cols)
        col_types: list[int] = []
        for col in range(num_cols):
            cname = sub_names[int(np.min(np.where(col / num_cols + 0.001 < cum)[0]))]
            if "flat" in cname:
                col_types.append(0)
            elif "robocon" in cname:
                col_types.append(2)
            elif "stone" in cname:
                col_types.append(3)
            else:
                col_types.append(1)
        t_out = torch.tensor(col_types, dtype=torch.long, device=self.device)
        self._stage2_col_types_cache = t_out
        return t_out

    def _resample_robocon_stones_slice(self, r_ids: torch.Tensor) -> None:
        n = r_ids.numel()
        if n == 0:
            return
        u = torch.rand(n, device=self.device)
        if self.cfg.generalize_commands:
            if self.cfg.stone_high_speed_bias:
                m_stand = u < 0.05
                m_head_slow = (u >= 0.05) & (u < 0.25)
                m_head_fast = (u >= 0.25) & (u < 0.75)
                m_open = u >= 0.75

                self.is_standing_env[r_ids] = m_stand
                self.is_heading_env[r_ids] = m_head_slow | m_head_fast
                if m_stand.any():
                    self.vel_command_b[r_ids[m_stand]] = 0.0
                if m_head_slow.any():
                    hids = r_ids[m_head_slow]
                    self.vel_command_b[hids, 0] = torch.empty(hids.numel(), device=self.device).uniform_(0.25, 0.55)
                    self.vel_command_b[hids, 1] = torch.empty(hids.numel(), device=self.device).uniform_(-0.06, 0.06)
                    self.vel_command_b[hids, 2] = 0.0
                    self.heading_target[hids] = torch.empty(hids.numel(), device=self.device).uniform_(-0.10, 0.10)
                if m_head_fast.any():
                    hids = r_ids[m_head_fast]
                    self.vel_command_b[hids, 0] = torch.empty(hids.numel(), device=self.device).uniform_(0.55, 0.92)
                    self.vel_command_b[hids, 1] = torch.empty(hids.numel(), device=self.device).uniform_(-0.06, 0.06)
                    self.vel_command_b[hids, 2] = 0.0
                    self.heading_target[hids] = torch.empty(hids.numel(), device=self.device).uniform_(-0.10, 0.10)
                if m_open.any():
                    oids = r_ids[m_open]
                    self.vel_command_b[oids, 0] = torch.empty(oids.numel(), device=self.device).uniform_(0.35, 0.92)
                    self.vel_command_b[oids, 1] = torch.empty(oids.numel(), device=self.device).uniform_(-0.08, 0.08)
                    self.vel_command_b[oids, 2] = torch.empty(oids.numel(), device=self.device).uniform_(-0.22, 0.22)
                return
            m_stand = u < 0.05
            m_head_slow = (u >= 0.05) & (u < 0.30)
            m_head_fast = (u >= 0.30) & (u < 0.70)
            m_open = u >= 0.70

            self.is_standing_env[r_ids] = m_stand
            self.is_heading_env[r_ids] = m_head_slow | m_head_fast
            if m_stand.any():
                self.vel_command_b[r_ids[m_stand]] = 0.0
            if m_head_slow.any():
                hids = r_ids[m_head_slow]
                self.vel_command_b[hids, 0] = torch.empty(hids.numel(), device=self.device).uniform_(0.25, 0.50)
                self.vel_command_b[hids, 1] = torch.empty(hids.numel(), device=self.device).uniform_(-0.06, 0.06)
                self.vel_command_b[hids, 2] = 0.0
                self.heading_target[hids] = torch.empty(hids.numel(), device=self.device).uniform_(-0.10, 0.10)
            if m_head_fast.any():
                hids = r_ids[m_head_fast]
                self.vel_command_b[hids, 0] = torch.empty(hids.numel(), device=self.device).uniform_(0.50, 0.95)
                self.vel_command_b[hids, 1] = torch.empty(hids.numel(), device=self.device).uniform_(-0.06, 0.06)
                self.vel_command_b[hids, 2] = 0.0
                self.heading_target[hids] = torch.empty(hids.numel(), device=self.device).uniform_(-0.10, 0.10)
            if m_open.any():
                oids = r_ids[m_open]
                self.vel_command_b[oids, 0] = torch.empty(oids.numel(), device=self.device).uniform_(0.25, 0.95)
                self.vel_command_b[oids, 1] = torch.empty(oids.numel(), device=self.device).uniform_(-0.10, 0.10)
                self.vel_command_b[oids, 2] = torch.empty(oids.numel(), device=self.device).uniform_(-0.25, 0.25)
            return

        m_stand = u < 0.05
        m_heading = (u >= 0.05) & (u < 0.75)
        m_open = u >= 0.75

        self.is_standing_env[r_ids] = m_stand
        self.is_heading_env[r_ids] = m_heading

        if m_stand.any():
            self.vel_command_b[r_ids[m_stand]] = 0.0
        if m_heading.any():
            hids = r_ids[m_heading]
            self.vel_command_b[hids, 0] = torch.empty(hids.numel(), device=self.device).uniform_(0.45, 0.90)
            self.vel_command_b[hids, 1] = torch.empty(hids.numel(), device=self.device).uniform_(-0.05, 0.05)
            self.vel_command_b[hids, 2] = 0.0
            self.heading_target[hids] = torch.empty(hids.numel(), device=self.device).uniform_(-0.08, 0.08)
        if m_open.any():
            oids = r_ids[m_open]
            self.vel_command_b[oids, 0] = torch.empty(oids.numel(), device=self.device).uniform_(0.45, 0.90)
            self.vel_command_b[oids, 1] = torch.empty(oids.numel(), device=self.device).uniform_(-0.08, 0.08)
            self.vel_command_b[oids, 2] = torch.empty(oids.numel(), device=self.device).uniform_(-0.20, 0.20)

    def _resample_random_stones_slice(self, rs_ids: torch.Tensor) -> None:
        n = rs_ids.numel()
        if n == 0:
            return
        u = torch.rand(n, device=self.device)
        m_stand = u < 0.05
        self.is_standing_env[rs_ids] = m_stand
        self.is_heading_env[rs_ids] = False

        if self.cfg.generalize_commands:
            m_curve = (u >= 0.05) & (u < 0.65)
            m_omni = u >= 0.65
            if m_stand.any():
                self.vel_command_b[rs_ids[m_stand]] = 0.0
            if m_curve.any():
                cids = rs_ids[m_curve]
                self.vel_command_b[cids, 0] = torch.empty(cids.numel(), device=self.device).uniform_(0.25, 0.95)
                self.vel_command_b[cids, 1] = torch.empty(cids.numel(), device=self.device).uniform_(-0.18, 0.18)
                self.vel_command_b[cids, 2] = torch.empty(cids.numel(), device=self.device).uniform_(-0.45, 0.45)
            if m_omni.any():
                oids = rs_ids[m_omni]
                self.vel_command_b[oids, 0] = torch.empty(oids.numel(), device=self.device).uniform_(-0.30, 0.90)
                self.vel_command_b[oids, 1] = torch.empty(oids.numel(), device=self.device).uniform_(-0.35, 0.35)
                self.vel_command_b[oids, 2] = torch.empty(oids.numel(), device=self.device).uniform_(-0.65, 0.65)
            return

        m_curve = (u >= 0.05) & (u < 0.60)
        m_omni = u >= 0.60
        if m_stand.any():
            self.vel_command_b[rs_ids[m_stand]] = 0.0
        if m_curve.any():
            cids = rs_ids[m_curve]
            self.vel_command_b[cids, 0] = torch.empty(cids.numel(), device=self.device).uniform_(0.40, 0.85)
            self.vel_command_b[cids, 1] = torch.empty(cids.numel(), device=self.device).uniform_(-0.15, 0.15)
            self.vel_command_b[cids, 2] = torch.empty(cids.numel(), device=self.device).uniform_(-0.40, 0.40)
        if m_omni.any():
            oids = rs_ids[m_omni]
            self.vel_command_b[oids, 0] = torch.empty(oids.numel(), device=self.device).uniform_(-0.30, 0.85)
            self.vel_command_b[oids, 1] = torch.empty(oids.numel(), device=self.device).uniform_(-0.35, 0.35)
            self.vel_command_b[oids, 2] = torch.empty(oids.numel(), device=self.device).uniform_(-0.60, 0.60)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        if self.cfg.terrain_aware_stage2:
            col_types = self._get_stage2_col_types()
            if col_types is not None:
                ctypes = col_types[self._env.scene.terrain.terrain_types[ids]]
                self._resample_flat_slice(ids[ctypes == 0])
                self._resample_nonflat_slice(ids[ctypes == 1])
                self._resample_robocon_stones_slice(ids[ctypes == 2])
                self._resample_random_stones_slice(ids[ctypes == 3])
                return
        flat_col_mask = self._get_flat_col_mask()
        if flat_col_mask is None:
            self._resample_flat_slice(ids)
        else:
            is_flat = flat_col_mask[self._env.scene.terrain.terrain_types[ids]]
            self._resample_flat_slice(ids[is_flat])
            self._resample_nonflat_slice(ids[~is_flat])


@configclass
class StructuredVelocityCommandCfg(isaac_mdp.UniformVelocityCommandCfg):
    class_type: type = StructuredVelocityCommand
    rel_pure_yaw_envs: float = 0.15
    rel_pure_straight_envs: float = 0.25
    pure_yaw_range: tuple[float, float] = (0.40, 1.00)
    nonflat_forward_bias: bool = False
    terrain_aware_stage2: bool = False
    generalize_commands: bool = False
    stone_high_speed_bias: bool = False


# -----------------------------------------------------------------------------
# Observations
# -----------------------------------------------------------------------------
def rel_height_scan(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    clip_range: tuple[float, float] = (-1.0, 1.0),
) -> torch.Tensor:
    """Ego-centric relative terrain elevation: (terrain_z - base_z) clipped to [-1, 1] m.

    Uses GridPatternCfg(ordering='yx') so reshaping (N, Nx*Ny) -> (N, 1, Nx, Ny)
    directly aligns axis 2 with +X (rear->front) and axis 3 with +Y (right->left).
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene["robot"]
    base_z = robot.data.root_pos_w[:, 2:3]
    hit_z = sensor.data.ray_hits_w[..., 2]
    rel_h = torch.nan_to_num(hit_z - base_z, nan=-1.0, posinf=1.0, neginf=-1.0)
    return rel_h.clamp(clip_range[0], clip_range[1])


def foot_heights_rel_base(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
) -> torch.Tensor:
    """Foot vertical height relative to robot base Z (N, 4), used as privileged estimator target (MGDP)."""
    robot: Articulation = env.scene[asset_cfg.name]
    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    base_z = robot.data.root_pos_w[:, 2:3]
    return (foot_z - base_z).clamp(-0.6, 0.6)


def foot_contact_force_norm(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return torch.norm(forces, dim=-1)


# -----------------------------------------------------------------------------
# Rewards (3:1 positive/negative balance, physics-driven, zero rigid world-Z lock)
# -----------------------------------------------------------------------------
def _is_pit_env(env: ManagerBasedRLEnv) -> torch.Tensor:
    terrain = getattr(env.scene, "terrain", None)
    gen_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    ttypes = getattr(terrain, "terrain_types", None)
    if terrain is not None and ttypes is not None and gen_cfg is not None and getattr(gen_cfg, "sub_terrains", None) is not None:
        cached = getattr(env, "_mgdp_pit_col_mask", None)
        if cached is None:
            sub_names = list(gen_cfg.sub_terrains.keys())
            props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=np.float64)
            if props.sum() > 0.0:
                props /= props.sum()
                cum = np.cumsum(props)
                num_cols = int(gen_cfg.num_cols)
                col_pit = [
                    "stones" in sub_names[int(np.min(np.where(col / num_cols + 0.001 < cum)[0]))]
                    for col in range(num_cols)
                ]
                cached = torch.tensor(col_pit, dtype=torch.bool, device=env.device)
                env._mgdp_pit_col_mask = cached
        if cached is not None:
            return cached[ttypes]
    origin_z = env.scene.env_origins[:, 2]
    return (origin_z >= 0.08) & (origin_z <= 0.15)


def _is_down_stairs_env(env: ManagerBasedRLEnv) -> torch.Tensor:
    terrain = getattr(env.scene, "terrain", None)
    gen_cfg = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    ttypes = getattr(terrain, "terrain_types", None)
    if terrain is not None and ttypes is not None and gen_cfg is not None and getattr(gen_cfg, "sub_terrains", None) is not None:
        cached = getattr(env, "_mgdp_down_stairs_col_mask", None)
        if cached is None:
            sub_names = list(gen_cfg.sub_terrains.keys())
            props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=np.float64)
            if props.sum() > 0.0:
                props /= props.sum()
                cum = np.cumsum(props)
                num_cols = int(gen_cfg.num_cols)
                col_dn = [
                    sub_names[int(np.min(np.where(col / num_cols + 0.001 < cum)[0]))] == "stairs_walk_down"
                    for col in range(num_cols)
                ]
                cached = torch.tensor(col_dn, dtype=torch.bool, device=env.device)
                env._mgdp_down_stairs_col_mask = cached
        if cached is not None:
            return cached[ttypes]
    return torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)


def undesired_contacts_terrain_aware(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    down_stairs_scale: float = 1.0,
) -> torch.Tensor:
    """Terrain-aware undesired_contacts wrapping Isaac Lab built-in term with optional down_stairs attenuation."""
    base = isaac_mdp.undesired_contacts(env, threshold=threshold, sensor_cfg=sensor_cfg)
    if down_stairs_scale == 1.0:
        return base
    is_dn = _is_down_stairs_env(env)
    if torch.any(is_dn):
        return torch.where(is_dn, base * float(down_stairs_scale), base)
    return base


def _base_height_rel_err(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    height_quantile: float,
    pit_height_quantile: float | None,
    height_sensor_cfg: SceneEntityCfg,
    flat_scale: float,
    rough_target_offset: float,
    pit_scale: float | None,
    pit_target_offset: float | None,
    squared: bool,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hit_z = torch.nan_to_num(sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=-1.0)
    support_z = torch.quantile(hit_z, height_quantile, dim=1)
    is_pit = _is_pit_env(env)
    if pit_height_quantile is not None and torch.any(is_pit):
        pit_sup = torch.maximum(torch.quantile(hit_z, pit_height_quantile, dim=1), env.scene.env_origins[:, 2] - 0.04)
        support_z = torch.where(is_pit, pit_sup, support_z)
    rel_h = robot.data.root_pos_w[:, 2] - support_z
    g_flat = (
        _flat_terrain_gate(env, height_sensor_cfg) if (flat_scale != 1.0 or rough_target_offset != 0.0) else None
    )
    eff_target: torch.Tensor | float = (
        (target_height + rough_target_offset * (1.0 - g_flat)) if rough_target_offset != 0.0 else target_height
    )
    if pit_target_offset is not None and torch.any(is_pit):
        base_t = eff_target if isinstance(eff_target, torch.Tensor) else torch.full_like(rel_h, eff_target)
        eff_target = torch.where(is_pit, torch.full_like(rel_h, target_height + pit_target_offset), base_t)
    diff = rel_h - eff_target
    err = torch.square(diff) if squared else torch.abs(diff)
    scale = (1.0 + (flat_scale - 1.0) * g_flat) if flat_scale != 1.0 else None
    if pit_scale is not None and torch.any(is_pit):
        base_s = scale if scale is not None else torch.ones_like(err)
        scale = torch.where(is_pit, torch.full_like(base_s, pit_scale), base_s)
    if scale is not None:
        err = err * scale
    return err


def base_height_rel_terrain_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    height_quantile: float = 0.50,
    pit_height_quantile: float | None = None,
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    flat_scale: float = 1.0,
    rough_target_offset: float = 0.0,
    pit_scale: float | None = None,
    pit_target_offset: float | None = None,
) -> torch.Tensor:
    """Penalize squared deviation of base height above local supporting surface."""
    return _base_height_rel_err(
        env, target_height, asset_cfg, sensor_cfg, height_quantile, pit_height_quantile,
        height_sensor_cfg, flat_scale, rough_target_offset, pit_scale, pit_target_offset, squared=True,
    )


def base_height_rel_terrain_l1(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    height_quantile: float = 0.50,
    pit_height_quantile: float | None = None,
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    flat_scale: float = 1.0,
    rough_target_offset: float = 0.0,
    pit_scale: float | None = None,
    pit_target_offset: float | None = None,
) -> torch.Tensor:
    """Non-vanishing L1 height deviation above local supporting surface (eliminates L2 deadzone near +/-2 cm)."""
    return _base_height_rel_err(
        env, target_height, asset_cfg, sensor_cfg, height_quantile, pit_height_quantile,
        height_sensor_cfg, flat_scale, rough_target_offset, pit_scale, pit_target_offset, squared=False,
    )


def feet_clearance_regulation(
    env: ManagerBasedRLEnv,
    base_height_target: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    height_quantile: float = 0.50,
    pit_height_quantile: float | None = None,
) -> torch.Tensor:
    """CTS-style exponential swing-foot clearance regularization (penalizes foot scuffing while moving)."""
    robot: Articulation = env.scene[asset_cfg.name]
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    foot_vel_xy = torch.sum(torch.square(robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]), dim=-1)
    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    hit_z = torch.nan_to_num(sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=-1.0)
    sup_1d = torch.quantile(hit_z, height_quantile, dim=1)
    if pit_height_quantile is not None:
        is_pit = _is_pit_env(env)
        if torch.any(is_pit):
            sup_1d = torch.where(is_pit, torch.quantile(hit_z, pit_height_quantile, dim=1), sup_1d)
    support_z = sup_1d.unsqueeze(1)
    clearance = (foot_z - support_z - 0.022).clamp(min=0.0)
    scale = 0.025 * base_height_target
    return torch.sum(foot_vel_xy * torch.exp(-clearance / scale), dim=1)


def terrain_foot_clearance_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    clearance_margin: float = 0.065,
    foot_radius: float = 0.022,
    scan_radius: float = 0.22,
    contact_threshold: float = 2.0,
    pit_scale: float = 1.0,
) -> torch.Tensor:
    """Penalize airborne swing feet below local+ahead terrain max elevation (zero on flat floor)."""
    robot: Articulation = env.scene[asset_cfg.name]
    c_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    h_sensor: RayCaster = env.scene.sensors[height_sensor_cfg.name]
    rough_gate = 1.0 - _flat_terrain_gate(env, height_sensor_cfg)

    rfl, rfr, rrl, rrr = _get_robot_foot_ids(robot, asset_cfg.name, env.device)
    sfl, sfr, srl, srr = _get_sensor_foot_ids(c_sensor, contact_sensor_cfg.name, env.device)

    cmd = env.command_manager.get_command(command_name)
    cmd_xy_norm = torch.norm(cmd[:, :2], dim=1)
    has_lin_cmd = (cmd_xy_norm > 0.08).float()
    cmd_dir_b = cmd[:, :2] / cmd_xy_norm.clamp(min=1e-4).unsqueeze(-1)
    q = robot.data.root_quat_w
    yaw = torch.atan2(
        2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
        1.0 - 2.0 * (q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3]),
    )
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    cmd_dir_w = torch.stack(
        [cy * cmd_dir_b[:, 0] - sy * cmd_dir_b[:, 1], sy * cmd_dir_b[:, 0] + cy * cmd_dir_b[:, 1]],
        dim=-1,
    )

    ray_w = h_sensor.data.ray_hits_w
    finite = torch.isfinite(ray_w).all(dim=-1)
    ray_xy = torch.where(finite.unsqueeze(-1), ray_w[..., :2], torch.zeros_like(ray_w[..., :2]))
    ray_z = torch.where(finite, ray_w[..., 2], torch.zeros_like(ray_w[..., 2]))

    foot_pos = robot.data.body_pos_w[:, [rfl, rfr, rrl, rrr], :]
    diff = ray_xy[:, None, :, :] - foot_pos[:, :, None, :2]
    dist_sq = (diff * diff).sum(dim=-1)
    proj = (diff * cmd_dir_w[:, None, None, :]).sum(dim=-1)
    mask = finite[:, None, :] & (dist_sq <= scan_radius * scan_radius) & (proj >= -0.04)

    safe_z = torch.where(mask, ray_z[:, None, :], torch.full_like(dist_sq, -10.0))
    z_local_max = safe_z.max(dim=-1).values
    fallback_z = foot_pos[:, :, 2] - foot_radius - clearance_margin
    z_local_max = torch.where(mask.any(dim=-1), z_local_max, fallback_z)

    forces = torch.norm(c_sensor.data.net_forces_w[:, [sfl, sfr, srl, srr], :], dim=-1)
    airborne = (forces < contact_threshold).float()
    shortfall = (z_local_max + foot_radius + clearance_margin - foot_pos[:, :, 2]).clamp(min=0.0, max=0.30)
    ret = (shortfall * airborne).sum(dim=1) * rough_gate * has_lin_cmd
    if pit_scale != 1.0:
        ret = torch.where(_is_pit_env(env), ret * pit_scale, ret)
    return ret


def joint_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 joint deviation from default pose (used lightly on hips to prevent asymmetric splay/crabbing)."""
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.abs(robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]),
        dim=1,
    )


def feet_air_time_moving(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.21,
) -> torch.Tensor:
    """Signed air-time floor reward: penalizes short <threshold tapping while capping bonus above threshold."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    valid_swing = (last_air_time < 0.50).float()
    air_reward = torch.sum((last_air_time - threshold).clamp(-threshold, 0.01) * valid_swing * first_contact, dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return air_reward * moving.float() * upright


def feet_swing_clearance_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_clearance: float = 0.10,
    std: float = 0.045,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
) -> torch.Tensor:
    """Positive Gaussian reward for lifting airborne feet cleanly to ~10cm clearance without penalizing swing speed."""
    robot: Articulation = env.scene[asset_cfg.name]
    h_sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    c_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    hit_z = torch.nan_to_num(h_sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=-1.0)
    support_z = torch.quantile(hit_z, 0.95, dim=1).unsqueeze(1)
    foot_clear = (foot_z - support_z - 0.022).clamp(min=0.0)
    airborne = (torch.norm(c_sensor.data.net_forces_w[:, contact_sensor_cfg.body_ids, :], dim=-1) < 2.0).float()
    clear_score = torch.exp(-torch.square((foot_clear - target_clearance) / std)) * airborne
    # Normalize by 2 airborne trot legs; clamp so flying with all 4 feet off ground does not exceed 2-leg trot
    rew = torch.clamp(clear_score.sum(dim=1) * 0.5, max=1.0)
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return rew * moving.float() * upright


def feet_air_time_variance(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    pit_only: bool = False,
) -> torch.Tensor:
    """Penalize L1 asymmetry in swing/stance timing across all 4 feet (catches both completed & live single-diagonal hangs)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_eff = torch.maximum(
        sensor.data.last_air_time[:, sensor_cfg.body_ids],
        sensor.data.current_air_time[:, sensor_cfg.body_ids],
    ).clamp(max=0.8)
    con_eff = torch.maximum(
        sensor.data.last_contact_time[:, sensor_cfg.body_ids],
        sensor.data.current_contact_time[:, sensor_cfg.body_ids],
    ).clamp(max=0.8)
    air_dev = torch.abs(air_eff - air_eff.mean(dim=1, keepdim=True)).mean(dim=1)
    con_dev = torch.abs(con_eff - con_eff.mean(dim=1, keepdim=True)).mean(dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    ret = (air_dev + con_dev) * moving.float()
    if pit_only:
        ret = ret * _is_pit_env(env).float()
    return ret


_FOOT_ORDER_CACHE: dict[tuple[str, str], tuple[int, int, int, int]] = {}
_ROBOT_FOOT_ORDER_CACHE: dict[tuple[str, str], tuple[int, int, int, int]] = {}


def _get_sensor_foot_ids(sensor: ContactSensor, sensor_name: str, device: torch.device) -> tuple[int, int, int, int]:
    key = (sensor_name, str(device))
    if key not in _FOOT_ORDER_CACHE:
        fl = sensor.find_bodies("FL_foot")[0][0]
        fr = sensor.find_bodies("FR_foot")[0][0]
        rl = sensor.find_bodies("RL_foot")[0][0]
        rr = sensor.find_bodies("RR_foot")[0][0]
        _FOOT_ORDER_CACHE[key] = (fl, fr, rl, rr)
    return _FOOT_ORDER_CACHE[key]


def _get_robot_foot_ids(robot: Articulation, asset_name: str, device: torch.device) -> tuple[int, int, int, int]:
    key = (asset_name, str(device))
    if key not in _ROBOT_FOOT_ORDER_CACHE:
        fl = robot.find_bodies("FL_foot")[0][0]
        fr = robot.find_bodies("FR_foot")[0][0]
        rl = robot.find_bodies("RL_foot")[0][0]
        rr = robot.find_bodies("RR_foot")[0][0]
        _ROBOT_FOOT_ORDER_CACHE[key] = (fl, fr, rl, rr)
    return _ROBOT_FOOT_ORDER_CACHE[key]


_THIGH_JOINT_CACHE: dict[tuple[str, str], tuple[int, int, int, int]] = {}


def _get_thigh_joint_ids(robot: Articulation, asset_name: str, device: torch.device) -> tuple[int, int, int, int]:
    key = (asset_name, str(device))
    if key not in _THIGH_JOINT_CACHE:
        fl = robot.find_joints("FL_thigh_joint")[0][0]
        fr = robot.find_joints("FR_thigh_joint")[0][0]
        rl = robot.find_joints("RL_thigh_joint")[0][0]
        rr = robot.find_joints("RR_thigh_joint")[0][0]
        _THIGH_JOINT_CACHE[key] = (fl, fr, rl, rr)
    return _THIGH_JOINT_CACHE[key]


def _thigh_pos_dev(env: ManagerBasedRLEnv) -> torch.Tensor:
    """L1 sum of thigh joint deviations from default pose (pure encoder signal, mirror-invariant)."""
    robot: Articulation = env.scene["robot"]
    thigh_ids = list(_get_thigh_joint_ids(robot, "robot", env.device))
    return torch.abs(robot.data.joint_pos[:, thigh_ids] - robot.data.default_joint_pos[:, thigh_ids]).sum(dim=1)


def _is_clock_active(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    thigh_dev_thr: float = 0.35,
) -> torch.Tensor:
    """Phase clock stays active while moving OR while legs remain split after braking (pure encoder)."""
    cmd = env.command_manager.get_command(command_name)
    return _is_moving_cmd(cmd) | (_thigh_pos_dev(env) > thigh_dev_thr)


def reset_gait_phase(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Sample per-episode random initial trot phase offset phi_0 ~ U(0, 2*pi)."""
    if not hasattr(env, "_mgdp_phase_offset") or env._mgdp_phase_offset.shape[0] != env.num_envs:
        env._mgdp_phase_offset = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    if env_ids.numel() > 0:
        env._mgdp_phase_offset[env_ids] = torch.rand(env_ids.numel(), device=env.device) * (2.0 * math.pi)


def _get_gait_phase(env: ManagerBasedRLEnv, freq: float = 1.85) -> torch.Tensor:
    if not hasattr(env, "_mgdp_phase_offset") or env._mgdp_phase_offset.shape[0] != env.num_envs:
        env._mgdp_phase_offset = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    return (
        env._mgdp_phase_offset + (2.0 * math.pi * freq) * (env.episode_length_buf.float() * env.step_dt)
    ) % (2.0 * math.pi)


def gait_phase_clock(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    freq: float = 1.85,
    thigh_dev_thr: float = 0.35,
) -> torch.Tensor:
    """2-dim gait phase clock [sin(phi), cos(phi)] while moving or re-squaring split thighs; [0, 0] once squared."""
    phi = _get_gait_phase(env, freq=freq)
    active = _is_clock_active(env, command_name=command_name, thigh_dev_thr=thigh_dev_thr).float().unsqueeze(-1)
    return torch.stack([torch.sin(phi), torch.cos(phi)], dim=-1) * active


def _flat_terrain_gate(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    flat_ptp: float = 0.025,
    rough_ptp: float = 0.08,
) -> torch.Tensor:
    """Training-only terrain flatness gate in [0, 1] (1.0 on flat floor, 0.0 on stairs/stones)."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hit_z = torch.nan_to_num(sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    ptp = hit_z.max(dim=1).values - hit_z.min(dim=1).values
    return ((rough_ptp - ptp) / max(rough_ptp - flat_ptp, 1e-4)).clamp(0.0, 1.0)


def gait_phase_contact_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    freq: float = 1.85,
    duty: float = 0.56,
    transition: float = 0.03,
    contact_threshold: float = 2.0,
) -> torch.Tensor:
    """Option C phase-locked diagonal trot contact reward (gated off on non-flat terrain)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fl, fr, rl, rr = _get_sensor_foot_ids(sensor, sensor_cfg.name, env.device)
    forces_c = torch.norm(sensor.data.net_forces_w[:, [fl, fr, rl, rr], :], dim=-1)
    in_c = forces_c > contact_threshold

    u = _get_gait_phase(env, freq=freq) / (2.0 * math.pi)
    u_opp = (u + 0.5) % 1.0
    p = torch.stack([u, u_opp, u_opp, u], dim=-1)  # canonical (FL, FR, RL, RR)

    des_stance = (p >= transition) & (p < duty - transition)
    des_swing = (p >= duty + transition) & (p < 1.0 - transition)
    match = (des_stance & in_c) | (des_swing & (~in_c))
    mismatch = (des_stance & (~in_c)) | (des_swing & in_c)
    leg_score = match.float() - 0.5 * mismatch.float()

    moving_score = leg_score.mean(dim=1) * _flat_terrain_gate(env, height_sensor_cfg)
    thigh_dev = _thigh_pos_dev(env)
    settled = thigh_dev <= 0.35
    all4_settled = in_c.all(dim=1).float()
    still_score = torch.where(settled, all4_settled, 0.50 * moving_score)
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return torch.where(moving, moving_score, still_score) * upright


def gait_phase_swing_clearance_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    freq: float = 1.85,
    duty: float = 0.56,
    peak_clearance: float = 0.105,
    std: float = 0.045,
    min_blend: float = 0.0,
    yaw_boost: float = 1.0,
) -> torch.Tensor:
    """Option C phase-locked swing arc clearance reward (gated off on non-flat terrain)."""
    robot: Articulation = env.scene[asset_cfg.name]
    h_sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    rfl, rfr, rrl, rrr = _get_robot_foot_ids(robot, asset_cfg.name, env.device)
    foot_z_canon = robot.data.body_pos_w[:, [rfl, rfr, rrl, rrr], 2]
    hit_z = torch.nan_to_num(h_sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=-1.0)
    support_z = torch.quantile(hit_z, 0.50, dim=1).unsqueeze(1)
    foot_clear = (foot_z_canon - support_z - 0.022).clamp(min=0.0)

    u = _get_gait_phase(env, freq=freq) / (2.0 * math.pi)
    u_opp = (u + 0.5) % 1.0
    p = torch.stack([u, u_opp, u_opp, u], dim=-1)  # canonical (FL, FR, RL, RR)
    is_swing = p >= duty
    s = ((p - duty) / max(1.0 - duty, 1e-4)).clamp(0.0, 1.0)
    target_z = peak_clearance * torch.sin(math.pi * s)
    score = torch.exp(-torch.square((foot_clear - target_z) / std)) * is_swing.float()
    swing_cnt = is_swing.float().sum(dim=1)
    mean_score = score.sum(dim=1) / swing_cnt.clamp(min=1.0)
    if min_blend > 0.0:
        min_score = torch.where(is_swing, score, torch.ones_like(score)).min(dim=1).values
        min_score = torch.where(swing_cnt > 0.5, min_score, torch.zeros_like(min_score))
        rew = (1.0 - min_blend) * mean_score + min_blend * min_score
    else:
        rew = mean_score

    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    if yaw_boost != 1.0:
        is_pure_yaw = (torch.norm(cmd[:, :2], dim=1) < 0.08) & (torch.abs(cmd[:, 2]) > 0.15)
        rew = rew * torch.where(is_pure_yaw, torch.full_like(rew, yaw_boost), torch.ones_like(rew))
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return rew * moving.float() * _flat_terrain_gate(env, height_sensor_cfg) * upright


def track_lin_vel_xy_exp_terrain_aware(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    std_flat: float = 0.16,
    std_rough: float = 0.40,
    std_pit: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """Exponential XY velocity tracking: sharp sigma=0.16 on flat, climbing-friendly sigma=0.40 on rough terrain."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    g_flat = _flat_terrain_gate(env, height_sensor_cfg)
    std = std_rough + (std_flat - std_rough) * g_flat
    if std_pit is not None:
        is_pit = _is_pit_env(env)
        if torch.any(is_pit):
            std = torch.where(is_pit, torch.full_like(std, float(std_pit)), std)
    lin_vel_error = torch.sum(torch.square(cmd[:, :2] - robot.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / torch.square(std))


def track_lin_vel_xy_l1(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg | None = None,
    rough_or_low_speed_only: bool = False,
    low_speed_thr: float = 0.28,
) -> torch.Tensor:
    """Non-vanishing L1 linear velocity tracking penalty during moving commands."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = torch.norm(robot.data.root_lin_vel_b[:, :2] - cmd[:, :2], dim=1)
    if rough_or_low_speed_only and height_sensor_cfg is not None:
        g_rough = 1.0 - _flat_terrain_gate(env, height_sensor_cfg)
        cmd_xy = torch.norm(cmd[:, :2], dim=1)
        low_lin = ((cmd_xy > 0.08) & (cmd_xy < float(low_speed_thr))).float()
        gate = torch.maximum(g_rough, low_lin)
        return err * _is_moving_cmd(cmd).float() * gate
    return err * _is_moving_cmd(cmd).float()


def relative_vel_deficit_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    low_speed_thr: float = 0.30,
) -> torch.Tensor:
    """Scale-invariant relative speed deficit on rough terrain & low-speed linear commands (0 on flat >=low_speed_thr, STILL, YAW)."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    cmd_spd = torch.norm(cmd_xy, dim=1)
    has_lin = cmd_spd > 0.10
    cmd_dir = cmd_xy / cmd_spd.clamp(min=1e-4).unsqueeze(-1)
    v_along = torch.sum(robot.data.root_lin_vel_b[:, :2] * cmd_dir, dim=1)
    deficit = torch.clamp(1.0 - v_along / cmd_spd.clamp(min=0.12), min=0.0, max=1.0)
    g_rough = 1.0 - _flat_terrain_gate(env, height_sensor_cfg)
    low_lin = (cmd_spd < float(low_speed_thr)).float()
    gate = torch.maximum(g_rough, low_lin) * has_lin.float()
    return deficit * gate


def pure_yaw_lin_vel_l1(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Non-vanishing L1 horizontal speed penalty during pure in-place yaw (centers pivot at base origin)."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_pure_yaw = (torch.norm(cmd[:, :2], dim=1) < 0.08) & (torch.abs(cmd[:, 2]) > 0.15)
    return torch.norm(robot.data.root_lin_vel_b[:, :2], dim=1) * is_pure_yaw.float()


def flat_orientation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Non-vanishing L1 body tilt penalty (eliminates quadratic deadzone near 0-3 deg)."""
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.norm(robot.data.projected_gravity_b[:, :2], dim=1)


def ang_vel_xy_l2_terrain_aware(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    rough_wx_scale: float = 0.125,
    rough_wy_scale: float = 0.125,
    pit_wx_scale: float | None = None,
    pit_wy_scale: float | None = None,
) -> torch.Tensor:
    """Roll/Pitch angular velocity penalty: full damping on flat (g_flat=1), relaxed roll+pitch rate on stairs/boxes."""
    robot: Articulation = env.scene[asset_cfg.name]
    w_xy = robot.data.root_ang_vel_b[:, :2]
    g_flat = _flat_terrain_gate(env, height_sensor_cfg)
    wx_scale = rough_wx_scale + (1.0 - rough_wx_scale) * g_flat
    wy_scale = rough_wy_scale + (1.0 - rough_wy_scale) * g_flat
    if pit_wx_scale is not None or pit_wy_scale is not None:
        is_pit = _is_pit_env(env)
        if torch.any(is_pit):
            if pit_wx_scale is not None:
                wx_scale = torch.where(is_pit, torch.full_like(wx_scale, pit_wx_scale), wx_scale)
            if pit_wy_scale is not None:
                wy_scale = torch.where(is_pit, torch.full_like(wy_scale, pit_wy_scale), wy_scale)
    return wx_scale * torch.square(w_xy[:, 0]) + wy_scale * torch.square(w_xy[:, 1])


def flat_orientation_l2_terrain_aware(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    rough_pitch_scale: float = 0.20,
    rough_roll_scale: float = 0.60,
    pit_pitch_scale: float | None = None,
    pit_roll_scale: float | None = None,
) -> torch.Tensor:
    """Roll/Pitch tilt L2: rigid on flat (g_flat=1), relaxes Pitch and slightly relaxes Roll on stairs."""
    robot: Articulation = env.scene[asset_cfg.name]
    g_xy = robot.data.projected_gravity_b[:, :2]
    g_flat = _flat_terrain_gate(env, height_sensor_cfg)
    p_scale = rough_pitch_scale + (1.0 - rough_pitch_scale) * g_flat
    r_scale = rough_roll_scale + (1.0 - rough_roll_scale) * g_flat
    if pit_pitch_scale is not None or pit_roll_scale is not None:
        is_pit = _is_pit_env(env)
        if torch.any(is_pit):
            if pit_pitch_scale is not None:
                p_scale = torch.where(is_pit, torch.full_like(p_scale, pit_pitch_scale), p_scale)
            if pit_roll_scale is not None:
                r_scale = torch.where(is_pit, torch.full_like(r_scale, pit_roll_scale), r_scale)
    return p_scale * torch.square(g_xy[:, 0]) + r_scale * torch.square(g_xy[:, 1])


def flat_orientation_l1_terrain_aware(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    rough_pitch_scale: float = 0.20,
    rough_roll_scale: float = 0.80,
    flat_scale: float = 1.0,
    pit_pitch_scale: float | None = None,
    pit_roll_scale: float | None = None,
    pit_amp: float | None = None,
) -> torch.Tensor:
    """Roll/Pitch tilt L1: amplified flat-terrain protection on g_flat=1, relaxed pitch/roll compliance on rough terrain."""
    robot: Articulation = env.scene[asset_cfg.name]
    g_xy = robot.data.projected_gravity_b[:, :2]
    g_flat = _flat_terrain_gate(env, height_sensor_cfg)
    p_scale = rough_pitch_scale + (1.0 - rough_pitch_scale) * g_flat
    r_scale = rough_roll_scale + (1.0 - rough_roll_scale) * g_flat
    amp = 1.0 + (flat_scale - 1.0) * g_flat
    if pit_pitch_scale is not None or pit_roll_scale is not None or pit_amp is not None:
        is_pit = _is_pit_env(env)
        if torch.any(is_pit):
            if pit_pitch_scale is not None:
                p_scale = torch.where(is_pit, torch.full_like(p_scale, pit_pitch_scale), p_scale)
            if pit_roll_scale is not None:
                r_scale = torch.where(is_pit, torch.full_like(r_scale, pit_roll_scale), r_scale)
            if pit_amp is not None:
                amp = torch.where(is_pit, torch.full_like(amp, pit_amp), amp)
    return amp * torch.sqrt(torch.square(p_scale * g_xy[:, 0]) + torch.square(r_scale * g_xy[:, 1]) + 1e-8)


def hip_pos_penalty_non_yaw(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_hip_joint"),
) -> torch.Tensor:
    """L1 hip deviation masked to 0 during yaw turns so inward-adducting diagonal is not penalized 4.6x harder."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    dev = torch.sum(
        torch.abs(robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]),
        dim=1,
    )
    non_yaw = (torch.abs(cmd[:, 2]) <= 0.15).float()
    return dev * non_yaw


def trot_gait_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    contact_threshold: float = 2.0,
    target_air: float = 0.22,
) -> torch.Tensor:
    """Duration-weighted diagonal trot reward: pulls 5.5Hz pitter-patter into textbook ~2.2Hz (0.20-0.26s) Go2 trot."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fl, fr, rl, rr = _get_sensor_foot_ids(sensor, sensor_cfg.name, env.device)

    forces = torch.norm(sensor.data.net_forces_w, dim=-1)
    c_fl = forces[:, fl] > contact_threshold
    c_fr = forces[:, fr] > contact_threshold
    c_rl = forces[:, rl] > contact_threshold
    c_rr = forces[:, rr] > contact_threshold

    diag1 = c_fl & c_rr & (~c_fr) & (~c_rl)
    diag2 = c_fr & c_rl & (~c_fl) & (~c_rr)
    all4 = c_fl & c_fr & c_rl & c_rr

    air_t = sensor.data.current_air_time
    con_t = sensor.data.current_contact_time
    sw1 = 0.5 * (air_t[:, fr] + air_t[:, rl])
    st1 = 0.5 * (con_t[:, fl] + con_t[:, rr])
    sw2 = 0.5 * (air_t[:, fl] + air_t[:, rr])
    st2 = 0.5 * (con_t[:, fr] + con_t[:, rl])

    t_pair = torch.where(diag1, torch.minimum(sw1, st1), torch.where(diag2, torch.minimum(sw2, st2), torch.zeros_like(sw1)))
    t_sw = torch.where(diag1, sw1, torch.where(diag2, sw2, torch.zeros_like(sw1)))
    # Smooth quadratic curve (zero deadzone!): rewards crisp ~0.20-0.25s diagonal trot and cuts off >0.32s single-diagonal hangs
    dur_mult = torch.square(torch.clamp(t_pair / max(target_air, 0.05), 0.0, 1.0)) * (t_sw < 0.32).float()
    # Allow brief <=0.06s 4-foot double-support handover so duty naturally sits in [53%, 58%] without blocking trot
    min_con_all4 = torch.minimum(torch.minimum(con_t[:, fl], con_t[:, fr]), torch.minimum(con_t[:, rl], con_t[:, rr]))
    brief_handover = all4 & (min_con_all4 <= 0.06)

    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    moving_rew = (diag1 | diag2).float() * dur_mult + 0.80 * brief_handover.float()
    rew = torch.where(moving, moving_rew, all4.float())
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return rew * upright


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    thigh_dev_thr: float = 0.35,
) -> torch.Tensor:
    """Penalize lifting feet on zero command once body speed has decelerated below 0.20 m/s."""
    del thigh_dev_thr
    robot: Articulation = env.scene["robot"]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    airborne = (forces < 2.0).float().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)
    body_speed = torch.norm(robot.data.root_lin_vel_b[:, :2], dim=-1)
    still_slow = (~_is_moving_cmd(cmd)) & (body_speed < 0.20)
    return airborne * still_slow.float()


def gait_cadence_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    target_air: float = 0.23,
    target_stance: float = 0.29,
    air_std: float = 0.075,
    stance_std: float = 0.095,
) -> torch.Tensor:
    """Continuous 50Hz Gaussian reward locking slow, steady ~1.9Hz long-stride trot (air~0.23s, stance~0.29s).

    Evaluates completed per-leg swing & stance durations at every step (no sparse 1-tick dt attenuation,
    no zero-gradient deadzone), pulling hurried 3-5Hz steps cleanly down to calm ~1.8-2.0Hz big strides.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_con = sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    air_ok = torch.exp(-torch.square((last_air - target_air) / air_std))
    con_ok = torch.exp(-torch.square((last_con - target_stance) / stance_std))
    # Require the foot to actually have taken a non-trivial swing (last_air > 0.03s) so frozen feet earn 0
    active_step = (last_air > 0.03).float()
    score = (air_ok * con_ok * active_step).mean(dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return score * moving.float() * upright


def gait_cadence_l1_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    target_air: float = 0.225,
    target_stance: float = 0.295,
) -> torch.Tensor:
    """Non-vanishing L1 penalty on per-leg air & stance deviation + live overtime hangs (eliminates Gaussian deadzone)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air = sensor.data.last_air_time[:, sensor_cfg.body_ids].clamp(max=1.0)
    last_con = sensor.data.last_contact_time[:, sensor_cfg.body_ids].clamp(max=1.0)
    cur_air = sensor.data.current_air_time[:, sensor_cfg.body_ids].clamp(max=1.0)
    cur_con = sensor.data.current_contact_time[:, sensor_cfg.body_ids].clamp(max=1.0)
    air_err = torch.abs(last_air - target_air) + 2.5 * (cur_air - (target_air + 0.04)).clamp(min=0.0)
    con_err = torch.abs(last_con - target_stance) + 2.5 * (cur_con - (target_stance + 0.05)).clamp(min=0.0)
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    return (air_err + con_err).mean(dim=1) * moving.float()


def straight_yaw_rate_l1(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Non-vanishing L1 yaw-rate penalty when commanded wz==0 (eliminates 0.006 rad/s steady straight-line drift)."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_zero_yaw = _is_moving_cmd(cmd) & (torch.abs(cmd[:, 2]) < 0.05)
    return torch.abs(robot.data.root_ang_vel_b[:, 2]) * is_zero_yaw.float()


def feet_slide_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
) -> torch.Tensor:
    """Penalize horizontal foot velocity while the foot is in ground contact (eliminates shuffling/scuffing)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene[asset_cfg.name]
    contacts = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    foot_vel_xy = torch.norm(robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    return torch.sum(foot_vel_xy * contacts.float(), dim=1)


def feet_stumble_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
) -> torch.Tensor:
    """Penalize feet kicking vertical faces (stairs risers or 10cm stepping-stone sidewalls)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fz = torch.abs(sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    fxy = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=-1)
    return torch.any(fxy > 3.0 * fz, dim=1).float()


_HIP_SYM_CACHE: dict[tuple[str, str], tuple[int, int, int, int]] = {}


def x_command_hip_regular(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pit_scale: float = 1.0,
) -> torch.Tensor:
    """Official go2_rl_robotlab hip symmetry regularizer: |FL_hip+FR_hip| + |RL_hip+RR_hip| during straight walking."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    key = (asset_cfg.name, str(env.device))
    if key not in _HIP_SYM_CACHE:
        fl = robot.find_joints("FL_hip_joint")[0][0]
        fr = robot.find_joints("FR_hip_joint")[0][0]
        rl = robot.find_joints("RL_hip_joint")[0][0]
        rr = robot.find_joints("RR_hip_joint")[0][0]
        _HIP_SYM_CACHE[key] = (fl, fr, rl, rr)
    fl, fr, rl, rr = _HIP_SYM_CACHE[key]
    q = robot.data.joint_pos
    asym = torch.abs(q[:, fl] + q[:, fr]) + torch.abs(q[:, rl] + q[:, rr])
    is_straight = (torch.abs(cmd[:, 1]) < 0.10) & (torch.abs(cmd[:, 2]) < 0.15)
    x_ratio = torch.where(is_straight, torch.abs(cmd[:, 0]) / (torch.norm(cmd[:, :3], dim=1) + 1e-5), torch.zeros_like(asym))
    ret = asym * x_ratio
    if pit_scale != 1.0:
        is_pit = _is_pit_env(env)
        ret = torch.where(is_pit, ret * pit_scale, ret)
    return ret


def hip_inward_adduction_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_abduction: float = 0.02,
    quad_scale: float = 3.0,
    pit_scale: float = 1.0,
) -> torch.Tensor:
    """Mirror-invariant anti-pigeon-toe penalty preventing narrow catwalk / inward hip adduction.

    Uses pair-averaged inward adduction `0.5 * (-q_L + q_R)` (immune to yaw & lateral side-stepping)
    across ALL commands, plus per-leg inward excess during straight locomotion.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    key = (asset_cfg.name, str(env.device))
    if key not in _HIP_SYM_CACHE:
        fl = robot.find_joints("FL_hip_joint")[0][0]
        fr = robot.find_joints("FR_hip_joint")[0][0]
        rl = robot.find_joints("RL_hip_joint")[0][0]
        rr = robot.find_joints("RR_hip_joint")[0][0]
        _HIP_SYM_CACHE[key] = (fl, fr, rl, rr)
    fl, fr, rl, rr = _HIP_SYM_CACHE[key]
    q = robot.data.joint_pos
    narrow_f = torch.clamp(0.5 * (-q[:, fl] + q[:, fr]) + target_abduction, min=0.0)
    narrow_r = torch.clamp(0.5 * (-q[:, rl] + q[:, rr]) + target_abduction, min=0.0)
    pair_pen = (narrow_f + narrow_r) + quad_scale * (torch.square(narrow_f) + torch.square(narrow_r))
    inw_legs = torch.stack([-q[:, fl], q[:, fr], -q[:, rl], q[:, rr]], dim=-1)
    leg_excess = torch.clamp(inw_legs + target_abduction, min=0.0)
    is_straight = ((torch.abs(cmd[:, 1]) < 0.10) & (torch.abs(cmd[:, 2]) < 0.15)).float()
    leg_pen = (leg_excess.sum(dim=1) + quad_scale * torch.square(leg_excess).sum(dim=1)) * is_straight
    ret = pair_pen + 0.5 * leg_pen
    if pit_scale != 1.0:
        is_pit = _is_pit_env(env)
        ret = torch.where(is_pit, ret * pit_scale, ret)
    return ret


def foothold_on_top_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    min_forward_offset: float = 0.42,
    max_feet: float = 4.0,
    command_name: str | None = None,
) -> torch.Tensor:
    """Dense reward for stance feet cleanly bearing vertical load ON TOP of stones BEYOND the start platform.

    Requires BOTH forward body motion AND foot_x > origin_x + min_forward_offset
    so camping on the start platform earns strictly 0.0!
    """
    robot: Articulation = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    origin_z = env.scene.env_origins[:, 2]
    is_pit_env = _is_pit_env(env)
    if not torch.any(is_pit_env):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    fz = forces[:, :, 2]
    fxy = torch.norm(forces[:, :, :2], dim=-1)
    foot_pos = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    foot_z = foot_pos[:, :, 2]
    foot_dx = foot_pos[:, :, 0] - env.scene.env_origins[:, 0:1]
    if command_name is not None:
        cmd_vx = env.command_manager.get_command(command_name)[:, 0].clamp(min=0.12)
        v_thr = torch.minimum(torch.full_like(cmd_vx, 0.15), 0.45 * cmd_vx)
        moving_fwd = (robot.data.root_lin_vel_b[:, 0] > v_thr).float()
    else:
        moving_fwd = (robot.data.root_lin_vel_b[:, 0] > 0.15).float()
    # Only reward feet cleanly on top of stones/end-platform beyond start platform edge (dx > 0.42m)
    clean_on_stone = (fz > 8.0) & (fxy < 2.0 * fz) & (foot_z >= (origin_z.unsqueeze(1) + 0.010)) & (foot_dx > min_forward_offset)
    cnt = clean_on_stone.float().sum(dim=1)
    score = (cnt.clamp(max=max_feet) / max(max_feet, 1.0)) if max_feet < 4.0 else (cnt * 0.35)
    return score * moving_fwd * is_pit_env.float()


def stone_edge_margin_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    min_forward_offset: float = 0.42,
    margin_x_rear: float = 0.115,
    margin_x_fwd: float = 0.055,
    margin_y: float = 0.045,
    pit_z_thr: float = 0.045,
) -> torch.Tensor:
    """Pit-only stance-foot edge-proximity penalty using 5cm height_scanner rays.

    Penalizes the fraction of local height_scanner rays inside an asymmetric yaw-aligned box
    (-margin_x_rear <= dx_b <= margin_x_fwd, |dy_b| <= margin_y) around each stance foot
    (beyond P0) that drop below stone top (origin_z - pit_z_thr). Shifts Isaac Lab
    foothold center equilibrium forward by ~3cm to absorb the measured Sim2Sim + latency
    shift so MuJoCo rigid/rubber touchdowns stay safely inside stone & P1 edges, without
    inducing lateral hip splay.
    """
    is_pit = _is_pit_env(env)
    if not torch.any(is_pit):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    robot: Articulation = env.scene[asset_cfg.name]
    c_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    h_sensor: RayCaster = env.scene.sensors[height_sensor_cfg.name]

    rfl, rfr, rrl, rrr = _get_robot_foot_ids(robot, asset_cfg.name, env.device)
    sfl, sfr, srl, srr = _get_sensor_foot_ids(c_sensor, sensor_cfg.name, env.device)

    foot_pos = robot.data.body_pos_w[:, [rfl, rfr, rrl, rrr], :]  # (N, 4, 3)
    forces = c_sensor.data.net_forces_w[:, [sfl, sfr, srl, srr], :]  # (N, 4, 3)
    fz = forces[:, :, 2]
    origin_z = env.scene.env_origins[:, 2:3]  # (N, 1)
    foot_dx = foot_pos[:, :, 0] - env.scene.env_origins[:, 0:1]
    on_stone = (fz > 8.0) & (foot_pos[:, :, 2] >= (origin_z + 0.010)) & (foot_dx > float(min_forward_offset))

    ray_w = h_sensor.data.ray_hits_w  # (N, R, 3)
    finite = torch.isfinite(ray_w).all(dim=-1)
    ray_xy = torch.where(finite.unsqueeze(-1), ray_w[..., :2], torch.zeros_like(ray_w[..., :2]))
    ray_z = torch.where(finite, ray_w[..., 2], origin_z - 1.0)

    q = robot.data.root_quat_w  # (N, 4) wxyz
    yaw = torch.atan2(
        2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
        1.0 - 2.0 * (q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3]),
    )
    cy = torch.cos(yaw)[:, None, None]
    sy = torch.sin(yaw)[:, None, None]

    diff_xy = ray_xy[:, None, :, :] - foot_pos[:, :, None, :2]  # (N, 4, R, 2)
    dx_b = diff_xy[..., 0] * cy + diff_xy[..., 1] * sy
    dy_b = -diff_xy[..., 0] * sy + diff_xy[..., 1] * cy

    in_win = (
        finite[:, None, :]
        & (dx_b >= -float(margin_x_rear))
        & (dx_b <= float(margin_x_fwd))
        & (torch.abs(dy_b) <= float(margin_y))
    )
    is_pit_ray = ray_z[:, None, :] < (origin_z[:, :, None] - float(pit_z_thr))
    pit_frac = (in_win & is_pit_ray).float().sum(dim=-1) / in_win.float().sum(dim=-1).clamp(min=1.0)

    return (pit_frac * on_stone.float()).sum(dim=1) * is_pit.float()


_STONE_BIN_CENTERS: dict[str, torch.Tensor] = {}


def robocon_stone_progress_bonus(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
) -> torch.Tensor:
    """One-time per-stone progressive top-contact bonus (ROBOCON_STEPPING_STONES_SPEC pile_contact_reward).

    Tracks the 12 staggered stone X-bands (6 in Bay 1 + 6 in Bay 2) relative to spawn origin_x.
    Awards +1.0 the FIRST time each stone band receives a clean vertical top-surface foot contact.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    origin_z = env.scene.env_origins[:, 2]
    is_pit_env = _is_pit_env(env)
    if not torch.any(is_pit_env):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    dev_key = str(env.device)
    if dev_key not in _STONE_BIN_CENTERS:
        # Spawn is at ox + 0.40; Bay 1 stones at [1.0,1.3,1.6,1.9,2.2,2.5], Bay 2 at [3.7,4.0,4.3,4.6,4.9,5.2]
        _STONE_BIN_CENTERS[dev_key] = torch.tensor(
            [0.60, 0.90, 1.20, 1.50, 1.80, 2.10, 3.30, 3.60, 3.90, 4.20, 4.50, 4.80],
            dtype=torch.float32,
            device=env.device,
        )
    bins = _STONE_BIN_CENTERS[dev_key]  # (12,)

    if not hasattr(env, "_mgdp_stone_visited") or env._mgdp_stone_visited.shape[0] != env.num_envs:
        env._mgdp_stone_visited = torch.zeros((env.num_envs, 12), dtype=torch.bool, device=env.device)
    reset_mask = env.episode_length_buf <= 1
    if torch.any(reset_mask):
        env._mgdp_stone_visited[reset_mask] = False

    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    fz = forces[:, :, 2]
    fxy = torch.norm(forces[:, :, :2], dim=-1)
    foot_pos = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    foot_z = foot_pos[:, :, 2]
    foot_dx = foot_pos[:, :, 0] - env.scene.env_origins[:, 0:1]  # (N, 4)

    clean_top = (fz > 10.0) & (fxy < 1.5 * fz) & (foot_z >= (origin_z.unsqueeze(1) + 0.012))  # (N, 4)
    # Match each foot to any stone X-bin within +-0.14m
    in_bin = (torch.abs(foot_dx.unsqueeze(2) - bins.view(1, 1, 12)) < 0.14) & clean_top.unsqueeze(2)  # (N, 4, 12)
    hit_bin = in_bin.any(dim=1)  # (N, 12)
    newly_hit = hit_bin & (~env._mgdp_stone_visited) & is_pit_env.unsqueeze(1)
    env._mgdp_stone_visited |= newly_hit
    return newly_hit.float().sum(dim=1)


def stand_still_joint_deviation(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    rough_scale: float = 1.0,
) -> torch.Tensor:
    """Smooth L1 standstill pose deviation across all joints whenever cmd==0."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    still = ~_is_moving_cmd(cmd)
    dev = torch.sum(
        torch.abs(robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]),
        dim=1,
    )
    if rough_scale != 1.0:
        dev = dev * (rough_scale + (1.0 - rough_scale) * _flat_terrain_gate(env, height_sensor_cfg))
    return dev * still.float()


def joint_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.abs(robot.data.applied_torque[:, asset_cfg.joint_ids] * robot.data.joint_vel[:, asset_cfg.joint_ids]),
        dim=1,
    )


def action_smoothness_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """2nd-order action smoothness L2 penalty: sum((a_t - 2*a_{t-1} + a_{t-2})^2) per step."""
    act = env.action_manager.action
    prev = env.action_manager.prev_action
    if not hasattr(env, "_mgdp_prev2_action") or env._mgdp_prev2_action.shape != act.shape:
        env._mgdp_prev2_action = torch.zeros_like(act)
        env._mgdp_prev2_step = -1
        env._mgdp_prev2_val = torch.zeros(act.shape[0], dtype=act.dtype, device=act.device)
    step_now = int(env.common_step_counter)
    if step_now != int(env._mgdp_prev2_step):
        reset_m = env.episode_length_buf <= 1
        if torch.any(reset_m):
            env._mgdp_prev2_action[reset_m] = 0.0
        diff = torch.square(act - 2.0 * prev + env._mgdp_prev2_action)
        valid = (env.episode_length_buf > 2).to(dtype=act.dtype).unsqueeze(-1)
        env._mgdp_prev2_val = torch.sum(diff * valid, dim=1)
        env._mgdp_prev2_action.copy_(prev)
        env._mgdp_prev2_step = step_now
    return env._mgdp_prev2_val


def lin_vel_z_l2_terrain_aware(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    rough_scale: float = 0.0,
) -> torch.Tensor:
    """Vertical velocity L2 penalty active on flat ground, relaxed/zeroed on stairs/boxes/stones."""
    robot: Articulation = env.scene[asset_cfg.name]
    g_flat = _flat_terrain_gate(env, height_sensor_cfg)
    scale = float(rough_scale) + (1.0 - float(rough_scale)) * g_flat
    return scale * torch.square(robot.data.root_lin_vel_b[:, 2])


def flat_diagonal_trot_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    contact_threshold: float = 1.0,
    non_diag_penalty: float = 1.0,
    flight_penalty: float = 1.5,
    single_foot_penalty: float = 0.5,
    all4_penalty: float = 0.25,
) -> torch.Tensor:
    """Clock-free diagonal trot preference on flat ground (rewards FL+RR / FR+RL stance, penalizes flight/bound/pace/all4)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fl, fr, rl, rr = _get_sensor_foot_ids(sensor, sensor_cfg.name, env.device)
    forces_c = torch.norm(sensor.data.net_forces_w[:, [fl, fr, rl, rr], :], dim=-1)
    in_c = forces_c > float(contact_threshold)
    c_fl, c_fr, c_rl, c_rr = in_c[:, 0], in_c[:, 1], in_c[:, 2], in_c[:, 3]
    num_c = in_c.sum(dim=1)

    diag_a = c_fl & c_rr & (~c_fr) & (~c_rl)
    diag_b = c_fr & c_rl & (~c_fl) & (~c_rr)
    diag_trot = (diag_a | diag_b).float()

    bound_f = c_fl & c_fr & (~c_rl) & (~c_rr)
    bound_r = c_rl & c_rr & (~c_fl) & (~c_fr)
    pace_l = c_fl & c_rl & (~c_fr) & (~c_rr)
    pace_r = c_fr & c_rr & (~c_fl) & (~c_rl)
    non_diag_2foot = (bound_f | bound_r | pace_l | pace_r).float()

    fly0 = (num_c == 0).float()
    one_foot = (num_c == 1).float()
    all4 = (num_c == 4).float()

    raw = (
        diag_trot
        - float(flight_penalty) * fly0
        - float(non_diag_penalty) * non_diag_2foot
        - float(single_foot_penalty) * one_foot
        - float(all4_penalty) * all4
    )
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd).float()
    g_flat = _flat_terrain_gate(env, height_sensor_cfg)
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return raw * moving * g_flat * upright


def flat_natural_air_time_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    target_air: float = 0.23,
    air_std: float = 0.080,
    min_air: float = 0.05,
    short_air_thr: float = 0.17,
    short_air_penalty: float = 0.70,
    min_cycle: float = 0.39,
    cycle_penalty: float = 1.2,
    min_contact: float = 0.08,
    max_contact: float = 0.60,
    max_cur_air: float = 0.36,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Biomechanical swing-duration & cycle-floor shaping on flat ground excluding pronk/bound/pace."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fl, fr, rl, rr = _get_sensor_foot_ids(sensor, sensor_cfg.name, env.device)
    foot_ids = [fl, fr, rl, rr]
    forces_c = torch.norm(sensor.data.net_forces_w[:, foot_ids, :], dim=-1)
    in_c = forces_c > float(contact_threshold)
    c_fl, c_fr, c_rl, c_rr = in_c[:, 0], in_c[:, 1], in_c[:, 2], in_c[:, 3]
    num_c = in_c.sum(dim=1)
    diag_a = c_fl & c_rr & (~c_fr) & (~c_rl)
    diag_b = c_fr & c_rl & (~c_fl) & (~c_rr)
    trot_support = (diag_a | diag_b | (num_c == 3)).float().unsqueeze(-1)

    last_air = sensor.data.last_air_time[:, foot_ids]
    last_con = sensor.data.last_contact_time[:, foot_ids]
    cur_air = sensor.data.current_air_time[:, foot_ids]
    cur_con = sensor.data.current_contact_time[:, foot_ids]

    air_score = torch.exp(-torch.square((last_air - float(target_air)) / float(air_std)))
    valid_step = (
        (last_air > float(min_air))
        & (last_con > float(min_contact))
        & (last_con < float(max_contact))
        & (cur_air < float(max_cur_air))
        & (cur_con < float(max_contact))
    ).float()
    short_pen = torch.where(
        (last_air > 0.01) & (last_air < float(short_air_thr)),
        (float(short_air_thr) - last_air) / float(short_air_thr),
        torch.zeros_like(last_air),
    )
    cycle = last_air + last_con
    cycle_pen = torch.where(
        (last_air > 0.01) & (last_con > 0.01) & (cycle < float(min_cycle)),
        (float(min_cycle) - cycle) / float(min_cycle),
        torch.zeros_like(cycle),
    )
    per_leg = (
        air_score * valid_step * trot_support
        - float(short_air_penalty) * short_pen
        - float(cycle_penalty) * cycle_pen
    )

    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd).float()
    g_flat = _flat_terrain_gate(env, height_sensor_cfg)
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return per_leg.mean(dim=1) * moving * g_flat * upright


def foot_gap_drop_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    foot_drop_threshold: float = 0.050,
) -> torch.Tensor:
    """Dense penalty counting how many feet dropped below elevated 0.10m stones/beams/gaps."""
    robot: Articulation = env.scene[asset_cfg.name]
    origin_z = env.scene.env_origins[:, 2]
    is_pit_env = _is_pit_env(env)
    if not torch.any(is_pit_env):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    dropped = (foot_z < (origin_z.unsqueeze(1) - foot_drop_threshold)).float().sum(dim=1)
    return dropped * is_pit_env.float()


def forward_progress_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pit_only: bool = False,
) -> torch.Tensor:
    """Reward forward body velocity up to commanded vx (prevents zero-speed edge camping)."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd_vx = env.command_manager.get_command(command_name)[:, 0].clamp(min=0.0)
    vx_b = robot.data.root_lin_vel_b[:, 0]
    ret = torch.minimum(vx_b, cmd_vx).clamp(min=-0.2)
    if pit_only:
        ret = ret * _is_pit_env(env).float()
    return ret


_STONE_POSTURE_JOINT_CACHE: dict[tuple[str, str], tuple[list[int], list[int], list[int], list[int]]] = {}


def stone_trot_gait_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    contact_threshold: float = 2.0,
    target_air: float = 0.20,
    max_air: float = 0.55,
    max_handover: float = 0.08,
    three_leg_penalty: float = 0.0,
    diag_sync_penalty: float = 0.0,
    handover_bonus: float = 0.60,
    flight_penalty: float = 0.0,
) -> torch.Tensor:
    """Pit-only clock-free diagonal trot reward adapted for wide stepping-stone strides."""
    is_pit = _is_pit_env(env)
    if not torch.any(is_pit):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fl, fr, rl, rr = _get_sensor_foot_ids(sensor, sensor_cfg.name, env.device)

    forces = torch.norm(sensor.data.net_forces_w, dim=-1)
    c_fl = forces[:, fl] > contact_threshold
    c_fr = forces[:, fr] > contact_threshold
    c_rl = forces[:, rl] > contact_threshold
    c_rr = forces[:, rr] > contact_threshold

    diag1 = c_fl & c_rr & (~c_fr) & (~c_rl)
    diag2 = c_fr & c_rl & (~c_fl) & (~c_rr)
    all4 = c_fl & c_fr & c_rl & c_rr

    air_t = sensor.data.current_air_time
    con_t = sensor.data.current_contact_time
    sw1 = 0.5 * (air_t[:, fr] + air_t[:, rl])
    st1 = 0.5 * (con_t[:, fl] + con_t[:, rr])
    sw2 = 0.5 * (air_t[:, fl] + air_t[:, rr])
    st2 = 0.5 * (con_t[:, fr] + con_t[:, rl])

    t_pair = torch.where(diag1, torch.minimum(sw1, st1), torch.where(diag2, torch.minimum(sw2, st2), torch.zeros_like(sw1)))
    t_sw = torch.where(diag1, sw1, torch.where(diag2, sw2, torch.zeros_like(sw1)))
    dur_mult = (0.35 + 0.65 * torch.clamp(t_pair / max(target_air, 0.05), 0.0, 1.0)) * (t_sw < max_air).float()
    min_con_all4 = torch.minimum(torch.minimum(con_t[:, fl], con_t[:, fr]), torch.minimum(con_t[:, rl], con_t[:, rr]))
    brief_handover = all4 & (min_con_all4 <= max_handover)

    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    n_c = c_fl.int() + c_fr.int() + c_rl.int() + c_rr.int()
    three_leg = (n_c == 3).float()
    m_diag_u = torch.zeros_like(three_leg)
    fly0_u = torch.zeros_like(three_leg)
    if diag_sync_penalty > 0.0 or flight_penalty > 0.0:
        hist = getattr(sensor.data, "net_forces_w_history", None)
        if hist is not None:
            hist_f = hist[:, :, [fl, fr, rl, rr], :].norm(dim=-1).max(dim=1).values
            u_c = hist_f > 1.0
        else:
            u_c = torch.stack([c_fl, c_fr, c_rl, c_rr], dim=-1)
        m_diag_u = (u_c[:, 0] ^ u_c[:, 3]).float() + (u_c[:, 1] ^ u_c[:, 2]).float()
        fly0_u = (~u_c.any(dim=1)).float()
    moving_rew = (
        (diag1 | diag2).float() * dur_mult
        + float(handover_bonus) * brief_handover.float()
        - float(three_leg_penalty) * three_leg
        - float(diag_sync_penalty) * m_diag_u
        - float(flight_penalty) * fly0_u
    )
    rew = torch.where(moving, moving_rew, all4.float())
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return rew * upright * is_pit.float()


def stone_swing_clearance_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    target_clearance: float = 0.11,
    std: float = 0.055,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
) -> torch.Tensor:
    """Pit-only Gaussian clearance reward centering swing arcs around target_clearance above stone tops."""
    is_pit = _is_pit_env(env)
    if not torch.any(is_pit):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    h_sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    c_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    hit_z = torch.nan_to_num(h_sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=-1.0)
    support_z = torch.maximum(torch.quantile(hit_z, 0.95, dim=1), env.scene.env_origins[:, 2] - 0.04).unsqueeze(1)
    foot_clear = (foot_z - support_z - 0.022).clamp(min=0.0)
    airborne = (torch.norm(c_sensor.data.net_forces_w[:, contact_sensor_cfg.body_ids, :], dim=-1) < 2.0).float()
    clear_score = torch.exp(-torch.square((foot_clear - target_clearance) / std)) * airborne
    rew = torch.clamp(clear_score.sum(dim=1) * 0.5, max=1.0)
    cmd = env.command_manager.get_command(command_name)
    moving = _is_moving_cmd(cmd)
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return rew * moving.float() * upright * is_pit.float()


def stone_joint_posture_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    max_hip_abs: float = 0.24,
    min_calf: float = -2.25,
    min_rear_thigh: float = 0.35,
    max_front_thigh: float = 1.45,
    max_foot_clear: float = 0.17,
    max_joint_vel: float | None = None,
    min_ipsi_foot_dist: float | None = None,
    ipsi_sep_gain: float = 1.0,
    rear_thigh_gain: float = 1.0,
    min_front_thigh: float | None = None,
    front_thigh_gain: float = 1.0,
) -> torch.Tensor:
    """Pit-only deadzone posture penalty stopping frog-leg splay, calf-stop cramming, and scorpion kicks."""
    is_pit = _is_pit_env(env)
    if not torch.any(is_pit):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    key = (asset_cfg.name, str(env.device))
    if key not in _STONE_POSTURE_JOINT_CACHE:
        hip_ids = robot.find_joints(".*_hip_joint")[0]
        front_thigh_ids = robot.find_joints("F[L,R]_thigh_joint")[0]
        rear_thigh_ids = robot.find_joints("R[L,R]_thigh_joint")[0]
        calf_ids = robot.find_joints(".*_calf_joint")[0]
        _STONE_POSTURE_JOINT_CACHE[key] = (hip_ids, front_thigh_ids, rear_thigh_ids, calf_ids)
    hip_ids, front_thigh_ids, rear_thigh_ids, calf_ids = _STONE_POSTURE_JOINT_CACHE[key]

    q = robot.data.joint_pos
    hip_ex = (torch.abs(q[:, hip_ids]) - max_hip_abs).clamp(min=0.0)
    hip_pen = (hip_ex + 3.0 * torch.square(hip_ex)).sum(dim=1)
    calf_ex = (min_calf - q[:, calf_ids]).clamp(min=0.0)
    calf_pen = (calf_ex + 4.0 * torch.square(calf_ex)).sum(dim=1)
    rth_ex = (min_rear_thigh - q[:, rear_thigh_ids]).clamp(min=0.0)
    rth_pen = float(rear_thigh_gain) * (rth_ex + 3.0 * torch.square(rth_ex)).sum(dim=1)
    fth_ex = (q[:, front_thigh_ids] - max_front_thigh).clamp(min=0.0)
    fth_pen = (fth_ex + 3.0 * torch.square(fth_ex)).sum(dim=1)

    h_sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    rfl, rfr, rrl, rrr = _get_robot_foot_ids(robot, asset_cfg.name, env.device)
    foot_z = robot.data.body_pos_w[:, [rfl, rfr, rrl, rrr], 2]
    hit_z = torch.nan_to_num(h_sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=-1.0)
    support_z = torch.maximum(torch.quantile(hit_z, 0.95, dim=1), env.scene.env_origins[:, 2] - 0.04).unsqueeze(1)
    foot_clear = (foot_z - support_z - 0.022).clamp(min=0.0)
    lift_ex = (foot_clear - max_foot_clear).clamp(min=0.0)
    lift_pen = (5.0 * lift_ex + 20.0 * torch.square(lift_ex)).sum(dim=1)
    total = hip_pen + calf_pen + rth_pen + fth_pen + lift_pen
    if max_joint_vel is not None:
        dq_ex = (torch.abs(robot.data.joint_vel) - max_joint_vel).clamp(min=0.0)
        total = total + (0.08 * torch.square(dq_ex)).sum(dim=1)
    if min_ipsi_foot_dist is not None:
        foot_pos_w = robot.data.body_pos_w[:, [rfl, rfr, rrl, rrr], :]
        d_left = torch.norm(foot_pos_w[:, 0, :] - foot_pos_w[:, 2, :], dim=-1)
        d_right = torch.norm(foot_pos_w[:, 1, :] - foot_pos_w[:, 3, :], dim=-1)
        sep_ex = (float(min_ipsi_foot_dist) - d_left).clamp(min=0.0) + (
            float(min_ipsi_foot_dist) - d_right
        ).clamp(min=0.0)
        total = total + float(ipsi_sep_gain) * (8.0 * sep_ex + 40.0 * torch.square(sep_ex))
    if min_front_thigh is not None:
        fth_min_ex = (float(min_front_thigh) - q[:, front_thigh_ids]).clamp(min=0.0)
        total = total + float(front_thigh_gain) * (fth_min_ex + 3.0 * torch.square(fth_min_ex)).sum(dim=1)
    return total * is_pit.float()


# -----------------------------------------------------------------------------
# Terminations (Pure physical & competition boundaries)
# -----------------------------------------------------------------------------
def base_deep_fall_termination(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_small"),
    min_rel_z: float = -0.15,
    min_origin_drop: float = -2.50,
) -> torch.Tensor:
    """Stage 1 safe fall termination relative to local terrain (zero false-kills on inverted-pyramid stairs)."""
    robot: Articulation = env.scene[asset_cfg.name]
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hit_z = sensor.data.ray_hits_w[..., 2]
    origin_z = env.scene.env_origins[:, 2]
    safe_hit = torch.where(torch.isfinite(hit_z), hit_z, origin_z.unsqueeze(1).expand_as(hit_z))
    local_z = torch.quantile(safe_hit, 0.50, dim=1)
    base_z = robot.data.root_pos_w[:, 2]
    return (base_z < (local_z + min_rel_z)) | (base_z < (origin_z + min_origin_drop))


def pit_fall_termination(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    foot_drop_threshold: float = 0.050,
    base_drop_threshold: float = 0.04,
    min_feet_failed: int = 2,
) -> torch.Tensor:
    """Terminate on official Robocon 2027 fail condition: >=2 feet off stone/on floor or base dropped."""
    robot: Articulation = env.scene[asset_cfg.name]
    origin_z = env.scene.env_origins[:, 2]
    is_pit_env = _is_pit_env(env)
    if not torch.any(is_pit_env):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    n_feet_dropped = (foot_z < (origin_z.unsqueeze(1) - foot_drop_threshold)).sum(dim=1)
    base_z = robot.data.root_pos_w[:, 2]
    foot_fell = n_feet_dropped >= min_feet_failed
    base_fell = base_z < (origin_z - base_drop_threshold)
    return is_pit_env & (foot_fell | base_fell)


def stagnation_termination(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    grace_steps: int = 150,
    min_avg_speed: float = 0.18,
    pit_only: bool = False,
    speed_ratio: float | None = None,
) -> torch.Tensor:
    """Terminate directional lane envs that camp on the start platform instead of advancing."""
    robot: Articulation = env.scene[asset_cfg.name]
    cmd_vx = env.command_manager.get_command(command_name)[:, 0]
    ep_steps = env.episode_length_buf
    elapsed_s = ep_steps.float() * env.step_dt
    disp_xy = torch.norm(robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2], dim=1)
    if speed_ratio is not None:
        req_spd = (speed_ratio * cmd_vx).clamp(min=0.08, max=min_avg_speed)
        required_disp = req_spd * (elapsed_s - 1.5).clamp(min=0.0)
        cmd_active = cmd_vx > 0.20
    else:
        required_disp = min_avg_speed * (elapsed_s - 1.5).clamp(min=0.0)
        cmd_active = cmd_vx > 0.25
    term = (ep_steps > grace_steps) & cmd_active & (disp_xy < required_disp)
    if pit_only:
        term = term & _is_pit_env(env)
    return term


# -----------------------------------------------------------------------------
# Curriculum
# -----------------------------------------------------------------------------
def terrain_levels_vel(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    require_distance_only: bool = False,
    distance_threshold: float = 3.0,
    min_level: int = 0,
    min_level_nonpit: int | None = None,
    min_level_blind: int | None = None,
    nonpit_demote_dist: float | None = None,
) -> torch.Tensor:
    """Curriculum promotion using displacement (and tracking ratio for omnidirectional Stage 1)."""
    robot: Articulation = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    if env.common_step_counter == 0:
        return torch.mean(terrain.terrain_levels.float())

    valid_ep = env.episode_length_buf[env_ids] > 5
    distance = torch.norm(robot.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)

    if require_distance_only:
        cmd = env.command_manager.get_command("base_velocity")[env_ids]
        has_lin_cmd = torch.norm(cmd[:, :2], dim=1) > 0.15
        is_pit = _is_pit_env(env)[env_ids]
        if "foot_gap_drop" in env.reward_manager._episode_sums and torch.any(is_pit):
            ep_len_s = (env.episode_length_buf[env_ids].float() * env.step_dt).clamp(min=0.5)
            fg_weight = abs(float(env.reward_manager.get_term_cfg("foot_gap_drop").weight))
            fg_sum = env.reward_manager._episode_sums["foot_gap_drop"][env_ids]
            avg_dropped_feet = (-fg_sum) / max(fg_weight, 1e-6) / ep_len_s
            clean_pit_pass = (~is_pit) | (avg_dropped_feet < 0.65)
            bad_pit_drop = is_pit & (avg_dropped_feet > 1.35)
            move_up = valid_ep & (distance > distance_threshold) & clean_pit_pass
            if nonpit_demote_dist is not None:
                demote_thr = torch.where(
                    is_pit, torch.full_like(distance, 0.85), torch.full_like(distance, float(nonpit_demote_dist))
                )
                fell_early_np = (
                    (~is_pit)
                    & (env.episode_length_buf[env_ids] < int(0.60 * env.max_episode_length))
                    & (distance <= distance_threshold)
                )
                move_down = (
                    valid_ep
                    & ((has_lin_cmd & ((distance < demote_thr) | bad_pit_drop)) | fell_early_np)
                    & (~move_up)
                )
            else:
                move_down = valid_ep & has_lin_cmd & ((distance < 0.85) | bad_pit_drop) & (~move_up)
        else:
            move_up = valid_ep & (distance > distance_threshold)
            if nonpit_demote_dist is not None:
                demote_thr = torch.where(
                    is_pit, torch.full_like(distance, 0.85), torch.full_like(distance, float(nonpit_demote_dist))
                )
                fell_early_np = (
                    (~is_pit)
                    & (env.episode_length_buf[env_ids] < int(0.60 * env.max_episode_length))
                    & (distance <= distance_threshold)
                )
                move_down = valid_ep & ((has_lin_cmd & (distance < demote_thr)) | fell_early_np) & (~move_up)
            else:
                move_down = valid_ep & has_lin_cmd & (distance < 0.85) & (~move_up)
    else:
        ep_sums = env.reward_manager._episode_sums["track_lin_vel_xy_exp"][env_ids]
        weight = env.reward_manager.get_term_cfg("track_lin_vel_xy_exp").weight
        track_ratio = ep_sums / max(weight * env.max_episode_length_s, 1e-6)
        fell_early = env.episode_length_buf[env_ids] < int(0.60 * env.max_episode_length)
        # Must physically leave the 2.0m central spawn platform and traverse obstacles (>= 2.4m) while tracking
        move_up = valid_ep & (distance > 2.4) & (~fell_early) & (track_ratio > 0.35)
        move_down = valid_ep & (fell_early | ((distance < 1.2) & (track_ratio < 0.35))) & (~move_up)

    move_down = move_down & (~move_up)
    terrain.update_env_origins(env_ids, move_up, move_down)
    if (min_level > 0 or min_level_nonpit is not None) and getattr(terrain, "terrain_origins", None) is not None:
        if min_level_nonpit is not None:
            is_pit_e = _is_pit_env(env)[env_ids]
            min_lvl_env = torch.where(
                is_pit_e,
                torch.full((env_ids.numel(),), int(min_level), dtype=torch.long, device=env.device),
                torch.full((env_ids.numel(),), int(min_level_nonpit), dtype=torch.long, device=env.device),
            )
            if min_level_blind is not None and getattr(env, "_mgdp_persistent_blind_mask", None) is not None:
                blind_e = env._mgdp_persistent_blind_mask[env_ids]
                min_lvl_env = torch.where(
                    blind_e,
                    torch.full_like(min_lvl_env, int(min_level_blind)),
                    min_lvl_env,
                )
            below = terrain.terrain_levels[env_ids] < min_lvl_env
        else:
            min_lvl_env = None
            below = terrain.terrain_levels[env_ids] < min_level
        if torch.any(below):
            b_ids = env_ids[below]
            max_lvl = int(getattr(terrain, "max_terrain_level", 10))
            if min_lvl_env is not None:
                lo_vec = torch.clamp(min_lvl_env[below], max=max_lvl - 1)
                rand_u = torch.rand((b_ids.numel(),), device=env.device)
                terrain.terrain_levels[b_ids] = torch.clamp(
                    lo_vec + (rand_u * (max_lvl - lo_vec).float()).long(), max=max_lvl - 1
                )
            else:
                lo = min(int(min_level), max_lvl - 1)
                terrain.terrain_levels[b_ids] = torch.randint(lo, max_lvl, (b_ids.numel(),), device=env.device)
            terrain.env_origins[b_ids] = terrain.terrain_origins[
                terrain.terrain_levels[b_ids], terrain.terrain_types[b_ids]
            ]
    return torch.mean(terrain.terrain_levels.float())


# Re-export standard Isaac Lab MDP helpers for single-file EnvCfg clarity
base_lin_vel = isaac_mdp.base_lin_vel
base_ang_vel = isaac_mdp.base_ang_vel
projected_gravity = isaac_mdp.projected_gravity
generated_commands = isaac_mdp.generated_commands
joint_pos_rel = isaac_mdp.joint_pos_rel
joint_vel_rel = isaac_mdp.joint_vel_rel
last_action = isaac_mdp.last_action
track_lin_vel_xy_exp = isaac_mdp.track_lin_vel_xy_exp
track_ang_vel_z_exp = isaac_mdp.track_ang_vel_z_exp
lin_vel_z_l2 = isaac_mdp.lin_vel_z_l2
ang_vel_xy_l2 = isaac_mdp.ang_vel_xy_l2
flat_orientation_l2 = isaac_mdp.flat_orientation_l2
joint_torques_l2 = isaac_mdp.joint_torques_l2
joint_acc_l2 = isaac_mdp.joint_acc_l2
action_rate_l2 = isaac_mdp.action_rate_l2
joint_pos_limits = isaac_mdp.joint_pos_limits
undesired_contacts = isaac_mdp.undesired_contacts
time_out = isaac_mdp.time_out
illegal_contact = isaac_mdp.illegal_contact
randomize_rigid_body_mass = isaac_mdp.randomize_rigid_body_mass
randomize_rigid_body_com = isaac_mdp.randomize_rigid_body_com
randomize_rigid_body_material = isaac_mdp.randomize_rigid_body_material
randomize_actuator_gains = isaac_mdp.randomize_actuator_gains
reset_joints_by_scale = isaac_mdp.reset_joints_by_scale
reset_root_state_uniform = isaac_mdp.reset_root_state_uniform
push_by_setting_velocity = isaac_mdp.push_by_setting_velocity
JointPositionActionCfg = isaac_mdp.JointPositionActionCfg
UniformVelocityCommandCfg = isaac_mdp.UniformVelocityCommandCfg
