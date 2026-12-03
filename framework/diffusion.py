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
    def __init__(self, channels: int, cond_dim: int, dilation: int = 1) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.conv = nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.cond = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.cond(cond).chunk(2, dim=-1)
        h = self.norm(x) * (1.0 + gamma[:, :, None]) + beta[:, :, None]
        return x + self.conv(F.silu(h))


class RateRestorationDenoiser(nn.Module):
    """TCN clean-rate predictor.

    Predict clean log firing rates from noisy rates, degraded rates, and trajectory conditions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden: int = 176,
        num_blocks: int = 7,
        time_dim: int = 128,
        cond_dim: int = 2,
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
            blocks.append(ResidualTCNBlock(int(hidden), int(hidden), dilation=2 ** (i % 5)))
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
        cond: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        temb = self.time_embed(t)
        c = self.cond_mlp(torch.cat([temb, cond], dim=-1))
        h = self.input(x)
        for block in self.blocks:
            h = block(h, c)
        out = self.output(h)
        if return_features:
            return out, h
        return out


class DiffusionSchedule:
    def __init__(
        self,
        num_steps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_steps = int(num_steps)
        betas = torch.linspace(float(beta_start), float(beta_end), self.num_steps, device=device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar

    def to(self, device: str | torch.device) -> "DiffusionSchedule":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        ab = self.alpha_bar[t].view(-1, 1, 1)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise
