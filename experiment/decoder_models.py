from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_auxiliary(phase: torch.Tensor, direction: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
    """Build the shared decoder auxiliary input [phase, direction one-hot, quality]."""
    direction = direction.long().clamp(0, 7)
    direction_oh = F.one_hot(direction, num_classes=8).float()
    return torch.cat(
        [phase[..., None], direction_oh, quality[:, None, None].expand(-1, phase.shape[1], 1)],
        dim=-1,
    )


class BaselineLSTMDecoder(nn.Module):
    """Plain session-specific LSTM decoder used as the neural baseline."""

    def __init__(
        self,
        n_channels: int,
        hidden: int = 160,
        out_dim: int = 2,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=int(n_channels) + 10,
            hidden_size=int(hidden),
            num_layers=int(num_layers),
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(out_dim)),
        )

    def forward(self, rate: torch.Tensor, phase: torch.Tensor, direction: torch.Tensor, quality: torch.Tensor):
        aux = build_auxiliary(phase, direction, quality)
        h, _ = self.lstm(torch.cat([rate, aux], dim=-1))
        return self.head(h)


class QualityRecoverabilityLSTMDecoder(nn.Module):
    """Decoder-only ablation with quality/recoverability modulation, no diffusion features.

    This keeps the non-generative parts of the full decoder that are available at
    inference time: session quality, recoverability, and a learned channel gate.
    It deliberately excludes restored samples, diffusion teacher features, and
    student distillation so it can isolate the backend decoder contribution.
    """

    uses_recoverability = True

    def __init__(
        self,
        n_channels: int,
        hidden: int = 160,
        out_dim: int = 2,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.channel_gate = nn.Sequential(
            nn.Linear(2, max(32, int(hidden) // 2)),
            nn.SiLU(),
            nn.Linear(max(32, int(hidden) // 2), self.n_channels),
            nn.Sigmoid(),
        )
        self.lstm = nn.LSTM(
            input_size=self.n_channels + 11,
            hidden_size=int(hidden),
            num_layers=int(num_layers),
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
            batch_first=True,
        )
        self.film = nn.Sequential(
            nn.Linear(2, int(hidden) * 2),
            nn.SiLU(),
            nn.Linear(int(hidden) * 2, int(hidden) * 2),
        )
        self.head = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(out_dim)),
        )

    def forward(
        self,
        rate: torch.Tensor,
        phase: torch.Tensor,
        direction: torch.Tensor,
        quality: torch.Tensor,
        recoverability: torch.Tensor,
    ):
        qr = torch.stack([quality, recoverability], dim=-1)
        gate = 0.5 + self.channel_gate(qr)
        x = rate * gate[:, None, :]

        direction = direction.long().clamp(0, 7)
        direction_oh = F.one_hot(direction, num_classes=8).float()
        aux = torch.cat(
            [
                phase[..., None],
                direction_oh,
                quality[:, None, None].expand(-1, x.shape[1], 1),
                recoverability[:, None, None].expand(-1, x.shape[1], 1),
            ],
            dim=-1,
        )
        h, _ = self.lstm(torch.cat([x, aux], dim=-1))
        gamma, beta = self.film(qr).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, None, :]) + beta[:, None, :]
        return self.head(h)


class BaselineRNNDecoder(nn.Module):
    """Vanilla RNN decoder. This is intentionally simpler than the LSTM baseline."""

    def __init__(
        self,
        n_channels: int,
        hidden: int = 160,
        out_dim: int = 2,
        num_layers: int = 1,
        dropout: float = 0.1,
        nonlinearity: str = "tanh",
    ) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=int(n_channels) + 10,
            hidden_size=int(hidden),
            num_layers=int(num_layers),
            nonlinearity=nonlinearity,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(out_dim)),
        )

    def forward(self, rate: torch.Tensor, phase: torch.Tensor, direction: torch.Tensor, quality: torch.Tensor):
        aux = build_auxiliary(phase, direction, quality)
        h, _ = self.rnn(torch.cat([rate, aux], dim=-1))
        return self.head(h)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512) -> None:
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe[None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]].to(dtype=x.dtype)


class NDT2StyleTransformerDecoder(nn.Module):
    """NDT/NDT2-style non-recurrent transformer decoder for binned population activity.

    This is a practical approximation for the present dense firing-rate windows:
    rate vectors are projected into temporal tokens, processed by a Transformer
    encoder, then read out as x/y behavior at every time bin.
    """

    def __init__(
        self,
        n_channels: int,
        hidden: int = 160,
        out_dim: int = 2,
        num_layers: int = 3,
        nhead: int = 4,
        dropout: float = 0.1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = bool(causal)
        self.input = nn.Sequential(
            nn.LayerNorm(int(n_channels) + 10),
            nn.Linear(int(n_channels) + 10, int(hidden)),
            nn.GELU(),
        )
        self.pos = PositionalEncoding(int(hidden), max_len=512)
        layer = nn.TransformerEncoderLayer(
            d_model=int(hidden),
            nhead=int(nhead),
            dim_feedforward=int(hidden) * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers))
        self.head = nn.Sequential(
            nn.LayerNorm(int(hidden)),
            nn.Linear(int(hidden), int(hidden)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(out_dim)),
        )

    def forward(self, rate: torch.Tensor, phase: torch.Tensor, direction: torch.Tensor, quality: torch.Tensor):
        aux = build_auxiliary(phase, direction, quality)
        h = self.pos(self.input(torch.cat([rate, aux], dim=-1)))
        mask = None
        if self.causal:
            length = h.shape[1]
            mask = torch.triu(torch.ones(length, length, device=h.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=mask)
        return self.head(h)


class DPADStyleDecoder(nn.Module):
    """DPAD-style behavior-prioritized latent dynamics decoder.

    The first latent branch is directly optimized for behavior. A second residual
    branch helps reconstruct neural rates, mimicking DPAD's idea of separating
    behavior-relevant and behavior-irrelevant neural dynamics.
    """

    def __init__(
        self,
        n_channels: int,
        hidden: int = 128,
        latent: int = 96,
        out_dim: int = 2,
        dropout: float = 0.1,
        recon_channels: int = 64,
    ) -> None:
        super().__init__()
        self.recon_channels = int(min(recon_channels, n_channels))
        self.input = nn.Sequential(
            nn.LayerNorm(int(n_channels) + 10),
            nn.Linear(int(n_channels) + 10, int(hidden)),
            nn.SiLU(),
        )
        self.behavior_gru = nn.GRU(int(hidden), int(latent), batch_first=True)
        self.residual_gru = nn.GRU(int(hidden) + int(latent), int(latent), batch_first=True)
        self.behavior_head = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(int(latent), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(out_dim)),
        )
        self.rate_head = nn.Sequential(
            nn.Linear(int(latent) * 2, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.recon_channels),
        )

    def forward(self, rate: torch.Tensor, phase: torch.Tensor, direction: torch.Tensor, quality: torch.Tensor):
        aux = build_auxiliary(phase, direction, quality)
        x = self.input(torch.cat([rate, aux], dim=-1))
        z_beh, _ = self.behavior_gru(x)
        z_res, _ = self.residual_gru(torch.cat([x, z_beh], dim=-1))
        pred = self.behavior_head(z_beh)
        rate_recon = self.rate_head(torch.cat([z_beh, z_res], dim=-1))
        return {
            "pred": pred,
            "rate_recon": rate_recon,
            "rate_recon_target": rate[..., : self.recon_channels],
            "latent": z_beh,
            "residual_latent": z_res,
        }


class POYOStyleDecoder(nn.Module):
    """POYO-1-style latent-token readout for dense binned spikes/rates.

    POYO-like models tokenize neural observations and use latent arrays for
    flexible readout. For this project's fixed dense windows, we approximate
    that design with learnable latent tokens, cross-attention from latents to
    time tokens, then time-token readout from the latent summary.
    """

    def __init__(
        self,
        n_channels: int,
        hidden: int = 128,
        out_dim: int = 2,
        num_latents: int = 16,
        num_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(int(n_channels) + 10),
            nn.Linear(int(n_channels) + 10, int(hidden)),
            nn.GELU(),
        )
        self.pos = PositionalEncoding(int(hidden), max_len=512)
        self.latents = nn.Parameter(torch.randn(1, int(num_latents), int(hidden)) * 0.02)
        self.cross_in = nn.MultiheadAttention(int(hidden), int(nhead), dropout=float(dropout), batch_first=True)
        self.latent_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=int(hidden),
                    nhead=int(nhead),
                    dim_feedforward=int(hidden) * 4,
                    dropout=float(dropout),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.cross_out = nn.MultiheadAttention(int(hidden), int(nhead), dropout=float(dropout), batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(int(hidden)),
            nn.Linear(int(hidden), int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), int(out_dim)),
        )

    def forward(self, rate: torch.Tensor, phase: torch.Tensor, direction: torch.Tensor, quality: torch.Tensor):
        aux = build_auxiliary(phase, direction, quality)
        tokens = self.pos(self.input(torch.cat([rate, aux], dim=-1)))
        latents = self.latents.expand(tokens.shape[0], -1, -1)
        latents, _ = self.cross_in(latents, tokens, tokens, need_weights=False)
        for block in self.latent_blocks:
            latents = block(latents)
        h, _ = self.cross_out(tokens, latents, latents, need_weights=False)
        return self.head(h)


class BRAIDStyleDecoder(nn.Module):
    """BRAID-style input-driven nonlinear latent dynamics decoder.

    This approximation uses a learned input drive and a recurrent latent state.
    A small latent smoothness penalty can be applied by the training script.
    """

    def __init__(
        self,
        n_channels: int,
        hidden: int = 128,
        latent: int = 128,
        out_dim: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_drive = nn.Sequential(
            nn.LayerNorm(int(n_channels) + 10),
            nn.Linear(int(n_channels) + 10, int(hidden)),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
        )
        self.dynamics = nn.GRU(int(hidden), int(latent), batch_first=True)
        self.readout = nn.Sequential(
            nn.LayerNorm(int(latent)),
            nn.Linear(int(latent), int(hidden)),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(out_dim)),
        )
        self.next_latent = nn.Linear(int(latent), int(latent))

    def forward(self, rate: torch.Tensor, phase: torch.Tensor, direction: torch.Tensor, quality: torch.Tensor):
        aux = build_auxiliary(phase, direction, quality)
        drive = self.input_drive(torch.cat([rate, aux], dim=-1))
        z, _ = self.dynamics(drive)
        pred = self.readout(z)
        z_next_pred = self.next_latent(z[:, :-1]) if z.shape[1] > 1 else None
        return {"pred": pred, "latent": z, "latent_next_pred": z_next_pred}


def build_baseline_model(
    name: str,
    n_channels: int,
    hidden: int = 160,
    out_dim: int = 2,
    dropout: float = 0.1,
    transformer_layers: int = 3,
    transformer_heads: int = 4,
    poyo_latents: int = 16,
) -> nn.Module:
    name = name.lower()
    if name == "lstm":
        return BaselineLSTMDecoder(n_channels=n_channels, hidden=hidden, out_dim=out_dim, dropout=dropout)
    if name == "qaware_lstm":
        return QualityRecoverabilityLSTMDecoder(n_channels=n_channels, hidden=hidden, out_dim=out_dim, dropout=dropout)
    if name == "rnn":
        return BaselineRNNDecoder(n_channels=n_channels, hidden=hidden, out_dim=out_dim, dropout=dropout)
    if name == "ndt2":
        return NDT2StyleTransformerDecoder(
            n_channels=n_channels,
            hidden=hidden,
            out_dim=out_dim,
            num_layers=transformer_layers,
            nhead=transformer_heads,
            dropout=dropout,
        )
    if name == "dpad":
        return DPADStyleDecoder(n_channels=n_channels, hidden=hidden, latent=max(64, hidden // 2), out_dim=out_dim, dropout=dropout)
    if name == "poyo":
        return POYOStyleDecoder(
            n_channels=n_channels,
            hidden=hidden,
            out_dim=out_dim,
            num_latents=poyo_latents,
            num_layers=max(1, transformer_layers - 1),
            nhead=transformer_heads,
            dropout=dropout,
        )
    if name == "braid":
        return BRAIDStyleDecoder(n_channels=n_channels, hidden=hidden, latent=hidden, out_dim=out_dim, dropout=dropout)
    raise ValueError(f"Unknown baseline model: {name}")
