from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.cond = nn.Linear(cond_dim, channels * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.cond(cond).chunk(2, dim=-1)
        gamma = gamma[:, :, None]
        beta = beta[:, :, None]
        h = self.norm1(x)
        h = h * (1.0 + gamma) + beta
        h = F.silu(h)
        h = self.conv1(h)
        h = self.dropout(h)
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return x + h


class RateRestorationDenoiser(nn.Module):
    """TCN clean-rate predictor.

    Input channels are usually [noisy_rate, degraded_rate, endpoint_mask, phase].
    The network predicts clean smoothed firing rate, not diffusion noise.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden: int = 128,
        num_blocks: int = 6,
        time_dim: int = 128,
        cond_dim: int = 0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(time_dim + int(cond_dim), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.input = nn.Conv1d(int(in_channels), int(hidden), kernel_size=1)
        blocks = []
        for i in range(int(num_blocks)):
            blocks.append(ResidualTCNBlock(int(hidden), int(hidden), dilation=2 ** (i % 5), dropout=dropout))
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Sequential(
            nn.GroupNorm(num_groups=min(8, int(hidden)), num_channels=int(hidden)),
            nn.SiLU(),
            nn.Conv1d(int(hidden), int(out_channels), kernel_size=1),
            nn.Softplus(),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        temb = self.time_embed(t)
        if cond is None:
            cond = torch.zeros((x.shape[0], 0), device=x.device, dtype=x.dtype)
        c = self.cond_mlp(torch.cat([temb, cond], dim=-1))
        h = self.input(x)
        for block in self.blocks:
            h = block(h, c)
        out = self.output(h)
        if return_features:
            return out, h
        return out
