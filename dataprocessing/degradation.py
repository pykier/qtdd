from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DegradationConfig:
    thinning_min: float = 0.55
    thinning_max: float = 0.95
    dropout_prob: float = 0.08
    scale_sigma: float = 0.25
    noise_std_frac: float = 0.08
    mask_prob: float = 0.20
    max_mask_frac: float = 0.18
    jitter_max_bins: int = 2
    drift_sigma: float = 0.15


def degrade_rate(rate_hz: np.ndarray, rng: np.random.Generator, cfg: DegradationConfig) -> tuple[np.ndarray, dict[str, float]]:
    rate = np.asarray(rate_hz, dtype=np.float32)
    deg = rate.copy()
    c, t = deg.shape

    thinning = float(rng.uniform(cfg.thinning_min, cfg.thinning_max))
    deg *= thinning

    dropout_mask = rng.random(c) < float(cfg.dropout_prob)
    if dropout_mask.any():
        deg[dropout_mask] *= rng.uniform(0.0, 0.15, size=int(dropout_mask.sum())).astype(np.float32)[:, None]

    scale = rng.lognormal(mean=0.0, sigma=float(cfg.scale_sigma), size=c).astype(np.float32)
    deg *= scale[:, None]

    if int(cfg.jitter_max_bins) > 0:
        for i in range(c):
            shift = int(rng.integers(-int(cfg.jitter_max_bins), int(cfg.jitter_max_bins) + 1))
            if shift:
                deg[i] = np.roll(deg[i], shift)

    if rng.random() < float(cfg.mask_prob):
        max_len = max(1, int(round(float(cfg.max_mask_frac) * t)))
        length = int(rng.integers(1, max_len + 1))
        start = int(rng.integers(0, max(1, t - length + 1)))
        deg[:, start : start + length] *= rng.uniform(0.0, 0.2)
        mask_length = length
    else:
        mask_length = 0

    time = np.linspace(-0.5, 0.5, t, dtype=np.float32)
    drift = rng.normal(0.0, float(cfg.drift_sigma), size=(c, 1)).astype(np.float32) * time[None, :]
    deg *= np.exp(drift).astype(np.float32)

    noise_std = float(cfg.noise_std_frac) * float(np.nanstd(rate))
    if noise_std > 0:
        deg += rng.normal(0.0, noise_std, size=deg.shape).astype(np.float32)
    deg = np.clip(deg, 0.0, None).astype(np.float32)

    meta = {
        "thinning": thinning,
        "dropout_fraction": float(dropout_mask.mean()),
        "mask_length_bins": float(mask_length),
        "noise_std": noise_std,
    }
    return deg, meta


def poisson_counts_from_rate(rate_hz: np.ndarray, bin_size_s: float, rng: np.random.Generator) -> np.ndarray:
    lam = np.clip(np.asarray(rate_hz, dtype=np.float32) * float(bin_size_s), 0.0, 1e6)
    return rng.poisson(lam).astype(np.float32)

