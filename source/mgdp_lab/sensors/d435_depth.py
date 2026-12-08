"""Official Go2 Intel RealSense D435 Warp RayCasterCamera config & realistic noise/latency simulator.

Mount pose aligns with official arclab-hku/MGDP Go2 configuration:
  - Position w.r.t. Go2 `base`: (0.34, 0.0, 0.07) m (directly above Head_upper nose)
  - Pitch: +30.0 deg downward (around +Y left axis in robotics world/base frame: +X fwd, +Y left, +Z up)
  - RealSense D435 depth FOV: HFOV = 87.0 deg, VFOV = 58.0 deg
  - Refresh rate: 10 Hz (update_period = 0.10 s = every 5 policy steps at 50 Hz)

Noise & latency combine MGDP (Gaussian + dropout + extrinsics jitter) with
ZiwenZhuang/parkour real-robot Go2/D435i calibration (near blind cutoff, stereo artifacts, 80-140 ms latency).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import isaaclab.utils.math as math_utils
from isaaclab.sensors import RayCasterCameraCfg, patterns


def euler_deg_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """Convert ZYX intrinsic Euler angles in degrees to (w, x, y, z) quaternion."""
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y_q = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, y_q, z)


def make_go2_d435_camera_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot/base",
    mesh_prim_paths: list[str] | None = None,
    height: int = 32,
    width: int = 56,
    hfov_deg: float | None = None,
    vfov_deg: float = 58.0,
    pos: tuple[float, float, float] = (0.34, 0.0, 0.07),
    pitch_down_deg: float = 30.0,
    update_period: float = 0.10,
    max_distance: float = 3.5,
    debug_vis: bool = False,
) -> RayCasterCameraCfg:
    """Create a Warp RayCasterCameraCfg matching Intel RealSense D435 mounted on Unitree Go2.

    Uses exact square pixels (default 32x56, aspect=1.75 -> VFOV=58.0 deg, HFOV=88.26 deg) so
    Isaac Lab RayCasterCamera and MuJoCo OpenGL Renderer match ray-for-ray to 0.00 deg!
    """
    if mesh_prim_paths is None:
        mesh_prim_paths = ["/World/ground"]

    focal_length = 1.93  # cm (Isaac Lab pinhole uses ratio aperture / focal_length)
    vertical_aperture = 2.0 * focal_length * math.tan(math.radians(vfov_deg) * 0.5)
    if hfov_deg is None:
        horizontal_aperture = vertical_aperture * (float(width) / float(height))
    else:
        horizontal_aperture = 2.0 * focal_length * math.tan(math.radians(hfov_deg) * 0.5)
    rot_wxyz = euler_deg_to_quat_wxyz(0.0, pitch_down_deg, 0.0)

    return RayCasterCameraCfg(
        prim_path=prim_path,
        update_period=update_period,
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=pos,
            rot=rot_wxyz,
            convention="world",
        ),
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        max_distance=max_distance,
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
            vertical_aperture=vertical_aperture,
            width=width,
            height=height,
        ),
        mesh_prim_paths=mesh_prim_paths,
        debug_vis=debug_vis,
    )


@dataclass
class D435NoiseCfg:
    """Realistic Intel RealSense D435 depth noise, blind-zone, and latency configuration."""

    # Metric depth range [m] mapped to [0, 1]
    near_clip: float = 0.18
    far_clip: float = 3.00
    # Stereo minimum distance cutoff (closer pixels drop to 0)
    stereo_min_distance: float = 0.18
    # Distance-dependent Gaussian noise: sigma(d) = near_std + far_std * (d / far_clip)^2
    gaussian_near_std: float = 0.015
    gaussian_far_std: float = 0.060
    # Random pixel dropout (zero-fill holes, MGDP default 0.10)
    dropout_prob: float = 0.08
    # Stereo vertical stripe / block artifact probability per frame (ZiwenZhuang/parkour)
    block_artifact_prob: float = 0.04
    # Stereo spark (outlier) pixel probability
    spark_prob: float = 0.005
    # Frame stack size (MGDP uses 2 consecutive depth frames)
    num_stack_frames: int = 2
    # Camera refresh interval in policy steps (50 Hz / 10 Hz = 5 steps)
    update_interval_steps: int = 5
    # Latency in policy steps (0..4 steps @ 50 Hz = 0..80 ms: covers 0ms MuJoCo Sim2Sim & real USB3 D435i)
    latency_min_steps: int = 0
    latency_max_steps: int = 4
    # Optional non-uniform sampling weights over latency_min_steps..latency_max_steps (None = uniform)
    latency_probs: tuple[float, ...] | None = None
    # Per-episode extrinsics randomization (MGDP + parkour)
    pos_rand_range: tuple[float, float, float] = (0.015, 0.010, 0.015)
    pitch_rand_deg: float = 2.5
    roll_rand_deg: float = 1.5
    yaw_rand_deg: float = 1.5
    enable_noise: bool = True
    # Fraction of envs receiving bit-exact clean depth (bridges MuJoCo Sim2Sim & filtered hardware depth)
    clean_env_prob: float = 0.25
    noise_scale_range: tuple[float, float] = (0.30, 1.00)


class D435DepthProcessor:
    """Maintains clean & noisy normalized D435 depth stacks with realistic delay & artifacts.

    Output tensors:
      - clean_stack: (N, num_stack_frames, H, W) in [0, 1]
      - noisy_stack: (N, num_stack_frames, H, W) in [0, 1]
    """

    def __init__(
        self,
        num_envs: int,
        height: int,
        width: int,
        device: torch.device | str,
        cfg: D435NoiseCfg | None = None,
        nominal_pos: tuple[float, float, float] = (0.34, 0.0, 0.07),
        nominal_pitch_deg: float = 30.0,
    ):
        self.num_envs = num_envs
        self.height = height
        self.width = width
        self.device = torch.device(device)
        self.cfg = cfg if cfg is not None else D435NoiseCfg()
        self.nominal_pos = torch.tensor(nominal_pos, dtype=torch.float32, device=self.device)
        self.nominal_pitch_deg = nominal_pitch_deg

        # Ring buffer for latency simulation (stores normalized noisy & clean single frames)
        self.max_delay = max(1, self.cfg.latency_max_steps) + 1
        self._noisy_delay_ring = torch.zeros((self.max_delay, num_envs, height, width), device=self.device)
        self._clean_delay_ring = torch.zeros((self.max_delay, num_envs, height, width), device=self.device)
        self._ring_ptr = 0

        # Per-env sampled latency in policy steps
        n_lat = self.cfg.latency_max_steps - self.cfg.latency_min_steps + 1
        if self.cfg.latency_probs is not None:
            assert len(self.cfg.latency_probs) == n_lat, (
                f"latency_probs len {len(self.cfg.latency_probs)} != latency range {n_lat}"
            )
            lp = torch.tensor(self.cfg.latency_probs, dtype=torch.float32, device=self.device)
            assert float(lp.sum().item()) > 0.0 and bool((lp >= 0.0).all().item()), "Invalid latency_probs"
            self._latency_probs: torch.Tensor | None = lp / lp.sum()
        else:
            self._latency_probs = None
        self._env_latency = self._sample_latency(num_envs)

        # Output stacks [N, C, H, W]
        k = self.cfg.num_stack_frames
        self.clean_stack = torch.zeros((num_envs, k, height, width), device=self.device)
        self.noisy_stack = torch.zeros((num_envs, k, height, width), device=self.device)

        # Global 10 Hz camera clock (guarantees exact 0.10 s GRU tick & BPTT horizon even with async env resets!)
        self._global_step = 0
        self._env_indices = torch.arange(num_envs, device=self.device)
        self._env_noise_scale = torch.ones((num_envs,), device=self.device, dtype=torch.float32)
        self._sample_noise_scales(self._env_indices)

    def _sample_latency(self, n: int) -> torch.Tensor:
        if self._latency_probs is not None:
            return torch.multinomial(self._latency_probs, num_samples=n, replacement=True) + self.cfg.latency_min_steps
        return torch.randint(
            self.cfg.latency_min_steps,
            self.cfg.latency_max_steps + 1,
            (n,),
            device=self.device,
        )

    def _sample_noise_scales(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        n = env_ids.numel()
        if not self.cfg.enable_noise:
            self._env_noise_scale[env_ids] = 0.0
            return
        is_clean = torch.rand((n,), device=self.device) < self.cfg.clean_env_prob
        lo, hi = self.cfg.noise_scale_range
        rand_scale = torch.empty((n,), device=self.device).uniform_(lo, hi)
        self._env_noise_scale[env_ids] = torch.where(is_clean, torch.zeros_like(rand_scale), rand_scale)

    def _normalize_clean(self, raw_depth_m: torch.Tensor) -> torch.Tensor:
        """Map raw metric depth (N, H, W) to [0, 1] without stereo noise."""
        d = torch.nan_to_num(raw_depth_m, nan=self.cfg.far_clip, posinf=self.cfg.far_clip, neginf=0.0)
        d = d.clamp(self.cfg.near_clip, self.cfg.far_clip)
        span = max(self.cfg.far_clip - self.cfg.near_clip, 1e-6)
        return ((d - self.cfg.near_clip) / span).clamp(0.0, 1.0)

    def _corrupt_and_normalize(
        self, raw_depth_m: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply realistic D435 stereo blind-zone, distance-quadratic Gaussian noise, dropout & artifacts."""
        clean_norm = self._normalize_clean(raw_depth_m)
        if not self.cfg.enable_noise:
            return clean_norm

        ns_1d = self._env_noise_scale if env_ids is None else self._env_noise_scale[env_ids]
        ns = ns_1d.view(-1, 1, 1)
        d = torch.nan_to_num(raw_depth_m, nan=self.cfg.far_clip, posinf=self.cfg.far_clip, neginf=0.0).clone()

        # 1. Near stereo blind zone (< stereo_min_distance -> invalid 0)
        near_mask = d < self.cfg.stereo_min_distance
        d = d.clamp(0.0, self.cfg.far_clip)

        # 2. Distance-dependent Gaussian noise (stereo disparity variance scales as d^2)
        d_ratio = (d / self.cfg.far_clip).clamp(0.0, 1.0)
        sigma = (self.cfg.gaussian_near_std + self.cfg.gaussian_far_std * (d_ratio * d_ratio)) * ns
        d = d + torch.randn_like(d) * sigma

        # 3. Random dropout holes -> 0
        if self.cfg.dropout_prob > 0.0:
            drop_mask = torch.rand_like(d) < (self.cfg.dropout_prob * ns)
            d = torch.where(drop_mask | near_mask, torch.zeros_like(d), d)
        else:
            d = torch.where(near_mask, torch.zeros_like(d), d)

        # 4. Random stereo spark outliers -> far_clip
        if self.cfg.spark_prob > 0.0:
            spark_mask = torch.rand_like(d) < (self.cfg.spark_prob * ns)
            d = torch.where(spark_mask, torch.full_like(d, self.cfg.far_clip), d)

        # 5. Stereo vertical/patch block artifact on a small fraction of envs
        if self.cfg.block_artifact_prob > 0.0:
            n_batch = d.shape[0]
            trig = torch.rand((n_batch,), device=self.device) < (self.cfg.block_artifact_prob * ns_1d)
            trig_ids = trig.nonzero(as_tuple=False).squeeze(-1)
            if trig_ids.numel() > 0:
                c0 = torch.randint(0, max(1, self.width - 3), (trig_ids.numel(),), device=self.device)
                fill_val = torch.rand((trig_ids.numel(), 1, 1), device=self.device) * self.cfg.far_clip
                w_idx = torch.arange(self.width, device=self.device).view(1, 1, self.width)
                mask = (w_idx >= c0.view(-1, 1, 1)) & (w_idx < (c0 + 2).view(-1, 1, 1))
                d[trig_ids] = torch.where(mask, fill_val, d[trig_ids])

        span = max(self.cfg.far_clip - self.cfg.near_clip, 1e-6)
        norm = ((d - self.cfg.near_clip) / span).clamp(0.0, 1.0)
        # Preserve exact 0 for invalid/dropped pixels
        norm = torch.where(d <= 1e-5, torch.zeros_like(norm), norm)
        return torch.where(ns > 1e-4, norm, clean_norm)

    def randomize_camera_extrinsics(self, camera_sensor, env_ids: torch.Tensor) -> None:
        """Apply per-episode D435 mount translation/rotation randomization directly on RayCasterCamera."""
        if not self.cfg.enable_noise or env_ids.numel() == 0:
            return
        n = env_ids.numel()
        pos_jitter = (torch.rand((n, 3), device=self.device) * 2.0 - 1.0) * torch.tensor(
            self.cfg.pos_rand_range, device=self.device
        )
        camera_sensor._offset_pos[env_ids] = self.nominal_pos.unsqueeze(0) + pos_jitter

        roll = (torch.rand((n,), device=self.device) * 2.0 - 1.0) * math.radians(self.cfg.roll_rand_deg)
        pitch = math.radians(self.nominal_pitch_deg) + (
            torch.rand((n,), device=self.device) * 2.0 - 1.0
        ) * math.radians(self.cfg.pitch_rand_deg)
        yaw = (torch.rand((n,), device=self.device) * 2.0 - 1.0) * math.radians(self.cfg.yaw_rand_deg)
        quat = math_utils.quat_from_euler_xyz(roll, pitch, yaw)
        camera_sensor._offset_quat[env_ids] = quat

    def reset(self, env_ids: torch.Tensor, raw_depth_m: torch.Tensor, camera_sensor=None) -> None:
        """Reset delay ring and stacks for reset environments."""
        if env_ids.numel() == 0:
            return
        if camera_sensor is not None:
            self.randomize_camera_extrinsics(camera_sensor, env_ids)

        self._env_latency[env_ids] = self._sample_latency(env_ids.numel())

        self._sample_noise_scales(env_ids)
        if raw_depth_m.ndim == 4:
            raw_depth_m = raw_depth_m.squeeze(-1)
        raw_sub = raw_depth_m[env_ids]
        clean_sub = self._normalize_clean(raw_sub)
        noisy_sub = self._corrupt_and_normalize(raw_sub, env_ids=env_ids)

        self._clean_delay_ring[:, env_ids] = clean_sub.unsqueeze(0)
        self._noisy_delay_ring[:, env_ids] = noisy_sub.unsqueeze(0)
        self.clean_stack[env_ids] = clean_sub.unsqueeze(1).expand(-1, self.cfg.num_stack_frames, -1, -1)
        self.noisy_stack[env_ids] = noisy_sub.unsqueeze(1).expand(-1, self.cfg.num_stack_frames, -1, -1)

    def step(self, raw_depth_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Ingest current Warp camera frame, advance delay queue, and update 10 Hz stacked depth buffers.

        Returns:
            (noisy_stack, clean_stack, camera_refreshed_any)
        """
        if raw_depth_m.ndim == 4:
            raw_depth_m = raw_depth_m.squeeze(-1)

        clean_now = self._normalize_clean(raw_depth_m)
        noisy_now = self._corrupt_and_normalize(raw_depth_m)

        self._ring_ptr = (self._ring_ptr + 1) % self.max_delay
        self._clean_delay_ring[self._ring_ptr] = clean_now
        self._noisy_delay_ring[self._ring_ptr] = noisy_now

        self._global_step += 1
        refreshed = (self._global_step % self.cfg.update_interval_steps) == 0
        if refreshed:
            delayed_slot = (self._ring_ptr - self._env_latency) % self.max_delay
            delayed_noisy = self._noisy_delay_ring[delayed_slot, self._env_indices]
            # Ground-truth denoising target uses the matching delayed clean depth frame!
            delayed_clean = self._clean_delay_ring[delayed_slot, self._env_indices]

            if self.cfg.num_stack_frames > 1:
                self.noisy_stack[:, :-1] = self.noisy_stack[:, 1:].clone()
                self.clean_stack[:, :-1] = self.clean_stack[:, 1:].clone()
            self.noisy_stack[:, -1] = delayed_noisy
            self.clean_stack[:, -1] = delayed_clean

        return self.noisy_stack, self.clean_stack, refreshed
