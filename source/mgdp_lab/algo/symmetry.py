"""Exact Left-Right (Sagittal XZ Plane) Mirror Symmetry Transforms for Unitree Go2 + Official D435.

Joint ordering (canonical across Isaac Lab URDF & MuJoCo go2.xml):
  [FL_hip(0), FL_thigh(1), FL_calf(2),
   FR_hip(3), FR_thigh(4), FR_calf(5),
   RL_hip(6), RL_thigh(7), RL_calf(8),
   RR_hip(9), RR_thigh(10), RR_calf(11)]

Under reflection y -> -y (Left <-> Right):
  - Hip joints swap L<->R and FLIP sign (FL_hip=+0.1 <-> FR_hip=-0.1).
  - Thigh & calf joints swap L<->R and KEEP sign.
  - Angular velocity [wx, wy, wz] -> [-wx, +wy, -wz].
  - Linear velocity / gravity [x, y, z] -> [+x, -y, +z].
  - Velocity command [vx, vy, wz] -> [+vx, -vy, -wz].
  - D435 depth (mounted at y=0, roll=0, yaw=0) flips horizontally along width (dim=-1).
  - Ego-centric heightmap (ordering='yx', axis -1 = Y) flips horizontally along Y (dim=-1).
"""

from __future__ import annotations

import torch

_JOINT_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
_JOINT_SIGN = (-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0)
_FOOT_PERM = (1, 0, 3, 2)  # FL<->FR, RL<->RR

# 45-dim single-step obs: ang_vel(3) + gravity(3) + cmd(3) + q_rel(12) + dq(12) + last_act(12)
_OBS_PERM = (
    0, 1, 2,
    3, 4, 5,
    6, 7, 8,
    *(9 + i for i in _JOINT_PERM),
    *(21 + i for i in _JOINT_PERM),
    *(33 + i for i in _JOINT_PERM),
)
_OBS_SIGN = (
    -1.0, 1.0, -1.0,   # base_ang_vel
    1.0, -1.0, 1.0,    # projected_gravity
    1.0, -1.0, -1.0,   # velocity_commands [vx, vy, wz]
    *_JOINT_SIGN,      # joint_pos_rel
    *_JOINT_SIGN,      # joint_vel_rel
    *_JOINT_SIGN,      # last_action
)
_OBS47_PERM = (*_OBS_PERM, 45, 46)
_OBS47_SIGN = (*_OBS_SIGN, -1.0, -1.0)  # phi -> phi + pi negates [sin(phi), cos(phi)]; [0,0] fixed

# 12-dim motion_ctx: [ang_vel(3), gravity(3), cmd(3), est_lin_vel(3)]
_MCTX_SIGN = (
    -1.0, 1.0, -1.0,
    1.0, -1.0, 1.0,
    1.0, -1.0, -1.0,
    1.0, -1.0, 1.0,
)

# 7-dim proprio estimator output: [lin_vel(3), foot_heights(4)]
_EST_PERM = (0, 1, 2, 4, 3, 6, 5)
_EST_SIGN = (1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

_CACHE: dict[tuple[str, str, str], torch.Tensor] = {}


def _get_tensor(name: str, data: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (name, str(dtype), str(device))
    t = _CACHE.get(key)
    if t is None:
        t = torch.tensor(data, dtype=dtype, device=device)
        _CACHE[key] = t
    return t


def mirror_actions(act: torch.Tensor) -> torch.Tensor:
    """Mirror (..., 12) joint action or joint-space vector."""
    perm = _get_tensor("j_perm", _JOINT_PERM, torch.long, act.device)
    sign = _get_tensor("j_sign", _JOINT_SIGN, act.dtype, act.device)
    return act.index_select(-1, perm) * sign


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror (..., 45) or (..., 47) single-step policy observation."""
    if obs.shape[-1] == 47:
        perm = _get_tensor("o47_perm", _OBS47_PERM, torch.long, obs.device)
        sign = _get_tensor("o47_sign", _OBS47_SIGN, obs.dtype, obs.device)
    else:
        perm = _get_tensor("o_perm", _OBS_PERM, torch.long, obs.device)
        sign = _get_tensor("o_sign", _OBS_SIGN, obs.dtype, obs.device)
    return obs.index_select(-1, perm) * sign


def mirror_proprio_hist(hist: torch.Tensor, obs_dim: int = 45) -> torch.Tensor:
    """Mirror (..., K*45) stacked proprioception history."""
    orig_shape = hist.shape
    k = orig_shape[-1] // obs_dim
    reshaped = hist.view(*orig_shape[:-1], k, obs_dim)
    return mirror_obs(reshaped).reshape(orig_shape)


def mirror_motion_ctx(mctx: torch.Tensor) -> torch.Tensor:
    """Mirror (..., 12) visual-inertial GRU motion context."""
    sign = _get_tensor("mc_sign", _MCTX_SIGN, mctx.dtype, mctx.device)
    return mctx * sign


def mirror_est_proprio(est: torch.Tensor) -> torch.Tensor:
    """Mirror (..., 7) proprioceptive estimator output [lin_vel(3), foot_h(4)]."""
    perm = _get_tensor("e_perm", _EST_PERM, torch.long, est.device)
    sign = _get_tensor("e_sign", _EST_SIGN, est.dtype, est.device)
    return est.index_select(-1, perm) * sign


def mirror_depth(depth: torch.Tensor) -> torch.Tensor:
    """Mirror (..., H, W) D435 depth horizontally along W."""
    return torch.flip(depth, dims=(-1,))


def mirror_height_grid(height: torch.Tensor) -> torch.Tensor:
    """Mirror (..., Nx, Ny) ego-centric heightmap horizontally along Y."""
    return torch.flip(height, dims=(-1,))


def mirror_privileged(priv: torch.Tensor, height_nx: int = 33, height_ny: int = 21) -> torch.Tensor:
    """Mirror (..., 7 + Nx*Ny) privileged critic observation."""
    est_m = mirror_est_proprio(priv[..., :7])
    n_h = priv.shape[-1] - 7
    if n_h == 17 * 11:
        height_nx, height_ny = 17, 11
    hm = priv[..., 7 : 7 + height_nx * height_ny]
    hm_m = torch.flip(hm.view(*priv.shape[:-1], height_nx, height_ny), dims=(-1,)).reshape_as(hm)
    return torch.cat([est_m, hm_m], dim=-1)
