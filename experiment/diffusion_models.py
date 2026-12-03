from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tcn import RateRestorationDenoiser
from .trajectory import TRAJECTORY_COND_CHANNELS_V2


EXAM06_METHODS = (
    "ours_trajcond_v2",
    "ldns_style",
    "csdi_style",
    "diffusion_ts_style",
    "sssd_s4_style",
)


def method_input_channels(method: str, n_channels: int, traj_channels: int = TRAJECTORY_COND_CHANNELS_V2) -> int:
    if method == "csdi_style":
        return 3 * int(n_channels) + int(traj_channels)
    return 2 * int(n_channels) + int(traj_channels)


def make_method_input(
    method: str,
    noisy_log: torch.Tensor,
    degraded_log: torch.Tensor,
    traj_cond: torch.Tensor,
) -> torch.Tensor:
    """Build method-specific diffusion inputs.

    All tensors use channel-first shape [B, C, T].  The restored target is the
    clean log-rate.  The style baselines differ only in how they expose
    conditioning to their architecture; this keeps the data protocol identical.
    """
    method = str(method)
    if method == "csdi_style":
        observed_mask = torch.isfinite(degraded_log).float()
        return torch.cat([noisy_log, degraded_log.nan_to_num(0.0), observed_mask, traj_cond], dim=1)
    return torch.cat([noisy_log, degraded_log.nan_to_num(0.0), traj_cond], dim=1)


class PositionalEncoding1D(nn.Module):
    def __init__(self, dim: int, max_len: int = 512) -> None:
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe[None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]].to(device=x.device, dtype=x.dtype)



#其中一种扩散模型变体
class DiffusionTSStyleDenoiser(nn.Module):
    """Protocol-matched Diffusion-TS-style clean predictor.

    It uses a Transformer encoder over time and a smooth trend branch.  This is
    intentionally lightweight so it can run on the existing JS8 chunks without
    pulling in the external Diffusion-TS repository.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden: int = 160,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.05,
        cond_dim: int = 2,
    ) -> None:
        super().__init__()
        self.input = nn.Conv1d(int(in_channels), int(hidden), kernel_size=1)
        self.cond = nn.Sequential(nn.Linear(int(cond_dim) + 1, int(hidden)), nn.SiLU(), nn.Linear(int(hidden), int(hidden)))
        self.pos = PositionalEncoding1D(int(hidden), max_len=512)
        layer = nn.TransformerEncoderLayer(
            d_model=int(hidden),
            nhead=int(heads),
            dim_feedforward=int(hidden) * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(layers))
        self.trend = nn.Sequential(
            nn.Conv1d(int(hidden), int(hidden), kernel_size=17, padding=8, groups=max(1, min(16, int(hidden)))),
            nn.SiLU(),
            nn.Conv1d(int(hidden), int(hidden), kernel_size=1),
        )
        self.head = nn.Sequential(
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
    ):
        h = self.input(x)
        if cond is None:
            cond = torch.zeros((x.shape[0], 0), device=x.device, dtype=x.dtype)
        t_scaled = t.float().unsqueeze(-1) / max(float(t.max().item() + 1.0), 1.0)
        c = self.cond(torch.cat([t_scaled, cond], dim=-1))[:, :, None]
        h = h + c
        token = self.pos(h.transpose(1, 2))
        h_tf = self.encoder(token).transpose(1, 2)
        h = h_tf + self.trend(h_tf)
        out = self.head(h)
        if return_features:
            return out, h
        return out


class S4LiteBlock(nn.Module):
    """S4-inspired long-convolution block without an external S4 dependency."""

    def __init__(self, channels: int, kernel_size: int = 25, dropout: float = 0.05) -> None:
        super().__init__()
        pad = int(kernel_size) // 2
        self.norm = nn.GroupNorm(num_groups=min(8, int(channels)), num_channels=int(channels))
        self.depthwise = nn.Conv1d(int(channels), int(channels), kernel_size=int(kernel_size), padding=pad, groups=int(channels))
        self.gate = nn.Conv1d(int(channels), int(channels) * 2, kernel_size=1)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.depthwise(F.silu(self.norm(x)))
        v, g = self.gate(h).chunk(2, dim=1)
        return x + self.drop(v * torch.sigmoid(g))

#另外一种模型变体
class SSSDS4StyleDenoiser(nn.Module):
    """Protocol-matched SSSD-S4-style conditional diffusion predictor."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden: int = 160,
        blocks: int = 6,
        dropout: float = 0.05,
        cond_dim: int = 2,
    ) -> None:
        super().__init__()
        self.input = nn.Conv1d(int(in_channels), int(hidden), kernel_size=1)
        self.cond = nn.Sequential(nn.Linear(int(cond_dim) + 1, int(hidden)), nn.SiLU(), nn.Linear(int(hidden), int(hidden)))
        self.blocks = nn.ModuleList([S4LiteBlock(int(hidden), kernel_size=25, dropout=dropout) for _ in range(int(blocks))])
        self.head = nn.Sequential(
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
    ):
        if cond is None:
            cond = torch.zeros((x.shape[0], 0), device=x.device, dtype=x.dtype)
        t_scaled = t.float().unsqueeze(-1) / max(float(t.max().item() + 1.0), 1.0)
        c = self.cond(torch.cat([t_scaled, cond], dim=-1))[:, :, None]
        h = self.input(x) + c
        for block in self.blocks:
            h = block(h)
        out = self.head(h)
        if return_features:
            return out, h
        return out

#另外一种模型变体
class LDNSStyleLatentDenoiser(nn.Module):
    """LDNS-style latent restoration model.

    High-dimensional log firing rate is encoded to a time-aligned latent, the
    diffusion predictor operates in latent space, and a decoder maps latent
    trajectories back to firing-rate space.
    """

    def __init__(
        self,
        n_channels: int,
        traj_channels: int,
        latent_dim: int = 64,
        hidden: int = 128,
        blocks: int = 5,
        cond_dim: int = 2,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.traj_channels = int(traj_channels)
        self.latent_dim = int(latent_dim)
        self.encoder = nn.Sequential(
            nn.Conv1d(self.n_channels, int(hidden), kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(int(hidden), self.latent_dim, kernel_size=1),
        )
        self.latent_denoiser = RateRestorationDenoiser(
            in_channels=2 * self.latent_dim + self.traj_channels,
            out_channels=self.latent_dim,
            hidden=int(hidden),
            num_blocks=int(blocks),
            cond_dim=int(cond_dim),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(self.latent_dim, int(hidden), kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(int(hidden), self.n_channels, kernel_size=1),
            nn.Softplus(),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor | None = None,
        return_features: bool = False,
    ):
        noisy = x[:, : self.n_channels]
        degraded = x[:, self.n_channels : 2 * self.n_channels]
        traj = x[:, 2 * self.n_channels :]
        noisy_z = self.encoder(noisy)
        degraded_z = self.encoder(degraded)
        z_in = torch.cat([noisy_z, degraded_z, traj], dim=1)
        z_hat, hidden = self.latent_denoiser(z_in, t, cond=cond, return_features=True)
        out = self.decoder(z_hat)
        if return_features:
            return out, hidden
        return out


def build_exam06_diffusion_model(
    method: str,
    n_channels: int,
    traj_channels: int = TRAJECTORY_COND_CHANNELS_V2,
    hidden: int = 160,
    num_blocks: int = 6,
    latent_dim: int = 64,
    dropout: float = 0.05,
):
    method = str(method)
    if method not in EXAM06_METHODS:
        raise ValueError(f"Unknown Exam06 method: {method!r}")
    in_channels = method_input_channels(method, n_channels, traj_channels)
    if method in {"ours_trajcond_v2", "csdi_style"}:
        return RateRestorationDenoiser(
            in_channels=in_channels,
            out_channels=int(n_channels),
            hidden=int(hidden),
            num_blocks=int(num_blocks),
            cond_dim=2,
            dropout=float(dropout),
        )
    if method == "ldns_style":
        return LDNSStyleLatentDenoiser(
            n_channels=int(n_channels),
            traj_channels=int(traj_channels),
            latent_dim=int(latent_dim),
            hidden=int(hidden),
            blocks=max(3, int(num_blocks) - 1),
            cond_dim=2,
        )
    if method == "diffusion_ts_style":
        return DiffusionTSStyleDenoiser(
            in_channels=in_channels,
            out_channels=int(n_channels),
            hidden=int(hidden),
            layers=max(2, int(num_blocks) // 2),
            heads=4,
            cond_dim=2,
            dropout=float(dropout),
        )
    if method == "sssd_s4_style":
        return SSSDS4StyleDenoiser(
            in_channels=in_channels,
            out_channels=int(n_channels),
            hidden=int(hidden),
            blocks=int(num_blocks),
            cond_dim=2,
            dropout=float(dropout),
        )
    raise AssertionError(method)
