"""MGDP Contrastive Depth Denoising World Model with GRU Temporal Elevation Memory.

Faithfully implements the arclab-hku/MGDP perception modules (GroupNorm+SiLU DoubleConv
ImageEncoder, UNet ImageDecoder with Sobel edge loss, MapEncoder/MapDecoder, InfoNCE
cross-modal contrastive alignment) and upgrades the temporal memory branch with:
  1. Motion-conditioned GRU memory over [visual_token, ang_vel, gravity, cmd]
  2. Cross-modal VisualHeightDecoder predicting the 17x11 ego-centric local elevation map
     (x in [-0.35, +1.25] m, covering under & behind rear feet!) purely from the GRU
     memory state — with zero ground-truth MapEncoder skip leaks — trained via K-step BPTT.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mgdp_lab.algo.symmetry import mirror_depth, mirror_height_grid, mirror_motion_ctx


def create_norm2d(num_channels: int) -> nn.GroupNorm:
    """GroupNorm preserves absolute metric depth statistics better than BatchNorm/InstanceNorm."""
    num_groups = min(8, num_channels)
    while num_groups > 1 and num_channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)


def compute_sobel_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sobel gradient L1 loss preserving sharp terrain edges (stone edges, curbs, gaps)."""
    sobel_x = torch.tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
        dtype=pred.dtype,
        device=pred.device,
    )
    sobel_y = torch.tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
        dtype=pred.dtype,
        device=pred.device,
    )
    c = pred.shape[1]
    kx = sobel_x.unsqueeze(1).repeat(c, 1, 1, 1)
    ky = sobel_y.unsqueeze(1).repeat(c, 1, 1, 1)
    gx_p = F.conv2d(pred, kx, padding=1, groups=c)
    gy_p = F.conv2d(pred, ky, padding=1, groups=c)
    gx_t = F.conv2d(target, kx, padding=1, groups=c)
    gy_t = F.conv2d(target, ky, padding=1, groups=c)
    return torch.abs(gx_p - gx_t).mean() + torch.abs(gy_p - gy_t).mean()


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_norm: bool = True):
        super().__init__()
        if use_norm:
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                create_norm2d(out_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                create_norm2d(out_ch),
                nn.SiLU(inplace=True),
            )
        else:
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
                nn.SiLU(inplace=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpFuseBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.fuse = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        if x.shape[-2:] != target_size:
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=True)
        if skip.shape[-2:] != target_size:
            skip = F.interpolate(skip, size=target_size, mode="bilinear", align_corners=True)
        return self.fuse(torch.cat([x, skip], dim=1))


class ImageEncoder(nn.Module):
    """MGDP Depth Encoder: (B, 2, H, W) -> (token [B, D], [x1, x2, x3] skips)."""

    def __init__(
        self,
        in_channels: int = 2,
        hidden_channels: tuple[int, int, int] = (32, 64, 96),
        out_dim: int = 64,
        pool: int = 4,
        stat_mode: str = "depth",
    ):
        super().__init__()
        self.pool = pool
        self.hidden_channels = hidden_channels
        self.stat_mode = stat_mode
        # Unnormalized metric-preserving stem so absolute depth/elevation scale survives into skips & latent
        self.conv1 = DoubleConv(in_channels, hidden_channels[0], use_norm=False)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = DoubleConv(hidden_channels[0], hidden_channels[1])
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = DoubleConv(hidden_channels[1], hidden_channels[2])
        self.bottleneck = DoubleConv(hidden_channels[2], hidden_channels[2])
        self.global_pool = nn.AdaptiveAvgPool2d((pool, pool))
        proj_hidden = hidden_channels[2] * 2
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels[2] * pool * pool + 8, proj_hidden),
            nn.LayerNorm(proj_hidden),
            nn.SiLU(inplace=True),
            nn.Linear(proj_hidden, out_dim),
        )

    def _extract_band_stats(self, x: torch.Tensor) -> torch.Tensor:
        """Exact mirror-invariant 8-dim horizontal-band metric summary."""
        latest = x[:, -1]
        bands = torch.chunk(latest, 4, dim=-2)
        feats: list[torch.Tensor] = []
        for b_i in bands:
            raw_m = b_i.mean(dim=(-2, -1))
            if self.stat_mode == "depth":
                vmask = ((b_i > 0.001) & (b_i < 0.995)).float()
                cnt = vmask.sum(dim=(-2, -1))
                clean_m = (b_i * vmask).sum(dim=(-2, -1)) / cnt.clamp(min=1.0)
                clean_m = torch.where(cnt > 0.5, clean_m, raw_m)
            else:
                clean_m = b_i.amax(dim=(-2, -1))
            feats.append(raw_m)
            feats.append(clean_m)
        return torch.stack(feats, dim=-1)

    def forward_with_skips(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x1 = self.conv1(x)
        x2 = self.conv2(self.pool1(x1))
        x3 = self.bottleneck(self.conv3(self.pool2(x2)))
        pooled = self.global_pool(x3).flatten(start_dim=1)
        band_stats = self._extract_band_stats(x)
        token = self.fc(torch.cat([pooled, band_stats], dim=-1))
        return token, [x1, x2, x3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token, _ = self.forward_with_skips(x)
        return token


class ImageDecoder(nn.Module):
    """MGDP UNet Depth Denoising Decoder: reconstructs clean 2-frame depth in [0, 1]."""

    def __init__(
        self,
        in_dim: int = 64,
        out_channels: int = 2,
        hidden_channels: tuple[int, int, int] = (96, 64, 32),
        pool: int = 4,
    ):
        super().__init__()
        self.pool = pool
        self.hidden_channels = hidden_channels
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_channels[0] * pool * pool),
            nn.LayerNorm(hidden_channels[0] * pool * pool),
            nn.SiLU(inplace=True),
        )
        self.input_refine = DoubleConv(hidden_channels[0], hidden_channels[0])
        self.up1 = UpFuseBlock(hidden_channels[0], hidden_channels[0], hidden_channels[0])
        self.up2 = UpFuseBlock(hidden_channels[0], hidden_channels[1], hidden_channels[1])
        self.up3 = UpFuseBlock(hidden_channels[1], hidden_channels[2], hidden_channels[2])
        self.refine = DoubleConv(hidden_channels[2], hidden_channels[2], use_norm=False)
        self.out_conv = nn.Conv2d(hidden_channels[2], out_channels, kernel_size=1)

    def forward(
        self, token: torch.Tensor, skips: list[torch.Tensor], target_size: tuple[int, int]
    ) -> torch.Tensor:
        b = token.size(0)
        x = self.fc(token).view(b, self.hidden_channels[0], self.pool, self.pool)
        x = self.input_refine(x)
        x = self.up1(x, skips[2], (skips[2].shape[-2], skips[2].shape[-1]))
        x = self.up2(x, skips[1], (skips[1].shape[-2], skips[1].shape[-1]))
        x = self.up3(x, skips[0], (skips[0].shape[-2], skips[0].shape[-1]))
        if x.shape[-2:] != target_size:
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=True)
        x = self.refine(x)
        return torch.sigmoid(self.out_conv(x))


class MapEncoder(ImageEncoder):
    """Training-only Privileged Elevation Map Encoder: (B, 1, 33, 21) -> height_token (B, 32)."""

    def __init__(self, out_dim: int = 32):
        super().__init__(in_channels=1, hidden_channels=(16, 32, 64), out_dim=out_dim, pool=4, stat_mode="map")


class MapDecoder(ImageDecoder):
    """Training-only Privileged Elevation Map Autoencoder Decoder."""

    def __init__(self, in_dim: int = 32):
        super().__init__(in_dim=in_dim, out_channels=1, hidden_channels=(64, 32, 16), pool=4)

    def forward(
        self, token: torch.Tensor, skips: list[torch.Tensor], target_size: tuple[int, int]
    ) -> torch.Tensor:
        b = token.size(0)
        x = self.fc(token).view(b, self.hidden_channels[0], self.pool, self.pool)
        x = self.input_refine(x)
        x = self.up1(x, skips[2], (skips[2].shape[-2], skips[2].shape[-1]))
        x = self.up2(x, skips[1], (skips[1].shape[-2], skips[1].shape[-1]))
        x = self.up3(x, skips[0], (skips[0].shape[-2], skips[0].shape[-1]))
        if x.shape[-2:] != target_size:
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=True)
        x = self.refine(x)
        return torch.tanh(self.out_conv(x))


class VisualHeightDecoder(nn.Module):
    """Cross-modal Ego-Centric Elevation Predictor: GRU memory token (B, D) -> (B, 1, Nx, Ny) in [-1, 1].

    Uses ZERO privileged skip connections so the GRU memory is forced to remember 5cm-resolution
    stepping-stone geometry all the way back under the rear feet after leaving the front D435 FOV.
    """

    def __init__(self, in_dim: int = 96, grid_nx: int = 33, grid_ny: int = 21):
        super().__init__()
        self.grid_nx = grid_nx
        self.grid_ny = grid_ny
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 64 * 4 * 3),
            nn.LayerNorm(64 * 4 * 3),
            nn.SiLU(inplace=True),
        )
        self.deconv = nn.Sequential(
            nn.Upsample(size=(9, 6), mode="bilinear", align_corners=True),
            DoubleConv(64, 64),
            nn.Upsample(size=(17, 11), mode="bilinear", align_corners=True),
            DoubleConv(64, 48),
            nn.Upsample(size=(grid_nx, grid_ny), mode="bilinear", align_corners=True),
            DoubleConv(48, 24),
            nn.Conv2d(24, 1, kernel_size=1),
        )

    def forward(self, memory_token: torch.Tensor) -> torch.Tensor:
        x = self.fc(memory_token).view(memory_token.size(0), 64, 4, 3)
        return torch.tanh(self.deconv(x))


@dataclass
class WorldModelCfg:
    depth_channels: int = 2
    depth_height: int = 32
    depth_width: int = 56
    height_nx: int = 33
    height_ny: int = 21
    visual_dim: int = 64
    height_dim: int = 32
    motion_ctx_dim: int = 12  # base_ang_vel(3) + projected_gravity(3) + cmd(3) + est_lin_vel(3)
    memory_dim: int = 96
    contrastive_temp: float = 0.10
    # Loss weights (MGDP + explicit visual-to-heightmap memory supervision)
    w_depth_mse: float = 1.2
    w_depth_edge: float = 0.3
    w_map_ae_mse: float = 0.6
    w_contrastive: float = 0.3
    w_visual_height_mse: float = 1.8
    w_visual_height_edge: float = 0.4
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-5
    grad_clip: float = 1.0
    bptt_seq_len: int = 14  # 14 camera ticks @ exact 10 Hz = 1.40 s rear-foot temporal memory horizon!
    mini_batch_size: int = 20  # 20 * 14 = 280 frames/batch (fits RTX 4060 8GB comfortably)
    updates_per_iter: int = 4
    mask_cmd_in_mctx: bool = False


class MGDPWorldModel(nn.Module):
    """Complete MGDP World Model with online inference state and K-step BPTT training."""

    def __init__(self, cfg: WorldModelCfg | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else WorldModelCfg()
        self.image_encoder = ImageEncoder(
            in_channels=self.cfg.depth_channels,
            hidden_channels=(32, 64, 96),
            out_dim=self.cfg.visual_dim,
            pool=4,
        )
        self.image_decoder = ImageDecoder(
            in_dim=self.cfg.visual_dim,
            out_channels=self.cfg.depth_channels,
            hidden_channels=(96, 64, 32),
            pool=4,
        )
        self.map_encoder = MapEncoder(out_dim=self.cfg.height_dim)
        self.map_decoder = MapDecoder(in_dim=self.cfg.height_dim)
        self.memory_gru = nn.GRU(
            input_size=self.cfg.visual_dim + self.cfg.motion_ctx_dim,
            hidden_size=self.cfg.memory_dim,
            num_layers=1,
            batch_first=True,
        )
        self.visual_height_decoder = VisualHeightDecoder(
            in_dim=self.cfg.memory_dim,
            grid_nx=self.cfg.height_nx,
            grid_ny=self.cfg.height_ny,
        )

    def init_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.cfg.memory_dim), device=device, dtype=torch.float32)

    @torch.no_grad()
    def infer_step(
        self,
        noisy_depth: torch.Tensor,
        motion_ctx: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step deployable inference: (noisy_depth, motion_ctx, h) -> (memory_token, next_h)."""
        vis_token = self.image_encoder(noisy_depth)
        gru_in = torch.cat([vis_token, motion_ctx], dim=-1).unsqueeze(1)  # (B, 1, D)
        out, next_h = self.memory_gru(gru_in, hidden)
        return out.squeeze(1), next_h

    @torch.no_grad()
    def predict_diagnostics(
        self,
        noisy_depth: torch.Tensor,
        motion_ctx: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (memory_token, next_h, denoised_depth, pred_heightmap) for visualization."""
        vis_token, skips = self.image_encoder.forward_with_skips(noisy_depth)
        denoised = self.image_decoder(vis_token, skips, (noisy_depth.shape[-2], noisy_depth.shape[-1]))
        gru_in = torch.cat([vis_token, motion_ctx], dim=-1).unsqueeze(1)
        out, next_h = self.memory_gru(gru_in, hidden)
        mem_tok = out.squeeze(1)
        pred_height = self.visual_height_decoder(mem_tok)
        return mem_tok, next_h, denoised, pred_height

    def compute_sequence_loss(
        self,
        noisy_depth_seq: torch.Tensor,
        clean_depth_seq: torch.Tensor,
        height_seq: torch.Tensor,
        motion_ctx_seq: torch.Tensor,
        done_seq: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """K-step BPTT loss over camera-tick sequences.

        Shapes:
          - noisy_depth_seq: (B, T, C, H, W)
          - clean_depth_seq: (B, T, C, H, W)
          - height_seq:      (B, T, 1, Nx, Ny)
          - motion_ctx_seq:  (B, T, M)
          - done_seq:        (B, T) bool (True if episode reset BEFORE step t)
          - init_hidden:     (1, B, D_mem)
        """
        b, t_len, c, h, w = noisy_depth_seq.shape
        bt = b * t_len

        # Random 50% horizontal mirror augmentation during training (exact L/R symmetry for D435 & heightmap)
        if self.training and b >= 2:
            flip_mask = (torch.rand((b,), device=noisy_depth_seq.device) < 0.5)
            if flip_mask.any():
                noisy_depth_seq = torch.where(flip_mask.view(b, 1, 1, 1, 1), mirror_depth(noisy_depth_seq), noisy_depth_seq)
                clean_depth_seq = torch.where(flip_mask.view(b, 1, 1, 1, 1), mirror_depth(clean_depth_seq), clean_depth_seq)
                height_seq = torch.where(flip_mask.view(b, 1, 1, 1, 1), mirror_height_grid(height_seq), height_seq)
                motion_ctx_seq = torch.where(flip_mask.view(b, 1, 1), mirror_motion_ctx(motion_ctx_seq), motion_ctx_seq)
                # Reset initial hidden for flipped sequences so stale unflipped h0 does not bleed into mirrored sample
                init_hidden = torch.where(flip_mask.view(1, b, 1), torch.zeros_like(init_hidden), init_hidden)

        # 1. Parallel spatial encoding & denoising across B*T
        noisy_flat = noisy_depth_seq.reshape(bt, c, h, w)
        clean_flat = clean_depth_seq.reshape(bt, c, h, w)
        height_flat = height_seq.reshape(bt, 1, self.cfg.height_nx, self.cfg.height_ny)

        vis_tok_flat, vis_skips = self.image_encoder.forward_with_skips(noisy_flat)
        denoised_flat = self.image_decoder(vis_tok_flat, vis_skips, (h, w))

        loss_depth_mse = F.mse_loss(denoised_flat, clean_flat)
        loss_depth_edge = compute_sobel_edge_loss(denoised_flat, clean_flat)

        # 2. Privileged heightmap AE + InfoNCE contrastive alignment (exact MGDP)
        h_tok_flat, h_skips = self.map_encoder.forward_with_skips(height_flat)
        h_ae_flat = self.map_decoder(h_tok_flat, h_skips, (self.cfg.height_nx, self.cfg.height_ny))
        loss_map_ae = F.mse_loss(h_ae_flat, height_flat)

        shared_d = min(h_tok_flat.size(1), vis_tok_flat.size(1))
        # Compute InfoNCE per timestep across batch B (avoids false negatives across consecutive frames of same env!)
        h_norm = F.normalize(h_tok_flat[:, :shared_d].view(b, t_len, shared_d), p=2, dim=-1, eps=1e-8)
        v_norm = F.normalize(vis_tok_flat[:, :shared_d].view(b, t_len, shared_d), p=2, dim=-1, eps=1e-8)
        if b >= 2:
            # (T, B, D) @ (T, D, B) -> (T, B, B)
            sim = torch.bmm(h_norm.transpose(0, 1), v_norm.permute(1, 2, 0)) / self.cfg.contrastive_temp
            labels = torch.arange(b, device=sim.device).unsqueeze(0).expand(t_len, -1)
            loss_contrastive = F.cross_entropy(sim.reshape(t_len * b, b), labels.reshape(t_len * b))
        else:
            loss_contrastive = torch.zeros((), device=noisy_flat.device)

        # 3. Unroll GRU with per-step episode done resets -> explicit visual-to-heightmap prediction!
        vis_seq = vis_tok_flat.view(b, t_len, self.cfg.visual_dim)
        h_state = init_hidden.detach()
        mem_outs = []
        for t in range(t_len):
            if t > 0:
                keep = (~done_seq[:, t]).float().view(1, b, 1)
                h_state = h_state * keep
            step_in = torch.cat([vis_seq[:, t], motion_ctx_seq[:, t]], dim=-1).unsqueeze(1)
            out_t, h_state = self.memory_gru(step_in, h_state)
            mem_outs.append(out_t.squeeze(1))

        mem_seq = torch.stack(mem_outs, dim=1)  # (B, T, D_mem)
        pred_h_flat = self.visual_height_decoder(mem_seq.reshape(bt, self.cfg.memory_dim))
        loss_vh_mse = F.mse_loss(pred_h_flat, height_flat)
        loss_vh_edge = compute_sobel_edge_loss(pred_h_flat, height_flat)

        total = (
            self.cfg.w_depth_mse * loss_depth_mse
            + self.cfg.w_depth_edge * loss_depth_edge
            + self.cfg.w_map_ae_mse * loss_map_ae
            + self.cfg.w_contrastive * loss_contrastive
            + self.cfg.w_visual_height_mse * loss_vh_mse
            + self.cfg.w_visual_height_edge * loss_vh_edge
        )
        metrics = {
            "wm/total": float(total.item()),
            "wm/depth_mse": float(loss_depth_mse.item()),
            "wm/depth_edge": float(loss_depth_edge.item()),
            "wm/map_ae_mse": float(loss_map_ae.item()),
            "wm/contrastive": float(loss_contrastive.item()),
            "wm/visual_height_mse": float(loss_vh_mse.item()),
            "wm/visual_height_edge": float(loss_vh_edge.item()),
        }
        return total, metrics
