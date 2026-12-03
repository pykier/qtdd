from __future__ import annotations

import numpy as np


def gaussian_kernel1d(sigma_bins: float, truncate: float = 4.0) -> np.ndarray:
    sigma_bins = float(sigma_bins)
    if sigma_bins <= 0:
        return np.asarray([1.0], dtype=np.float32)
    radius = max(1, int(round(truncate * sigma_bins)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma_bins) ** 2)
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def smooth_counts(
    spikes: np.ndarray,
    sigma_ms: float = 60.0,
    bin_size_s: float = 0.02,
    truncate: float = 4.0,
) -> np.ndarray:
    """Smooth spike counts over time and keep shape [C, T]."""
    spikes = np.asarray(spikes, dtype=np.float32)
    sigma_bins = float(sigma_ms) / 1000.0 / float(bin_size_s)
    kernel = gaussian_kernel1d(sigma_bins, truncate=truncate)
    if kernel.size == 1:
        return spikes.copy()
    out = np.empty_like(spikes, dtype=np.float32)
    pad = kernel.size // 2
    padded = np.pad(spikes, ((0, 0), (pad, pad)), mode="edge")
    for i in range(spikes.shape[0]):
        out[i] = np.convolve(padded[i], kernel, mode="valid")
    return out


def counts_to_rate_hz(
    spikes: np.ndarray,
    sigma_ms: float = 60.0,
    bin_size_s: float = 0.02,
) -> np.ndarray:
    return smooth_counts(spikes, sigma_ms=sigma_ms, bin_size_s=bin_size_s) / float(bin_size_s)


def coo_to_cm_relative(coo: np.ndarray, coo_scale: float = 0.1) -> np.ndarray:
    coo_cm = np.asarray(coo[:, :2], dtype=np.float32) * float(coo_scale)
    return coo_cm - coo_cm[0:1]


def label_to_velocity_cms(label: np.ndarray, velocity_scale: float = 100.0) -> np.ndarray:
    return np.asarray(label[:, :2], dtype=np.float32) * float(velocity_scale)


def robust_normalize(values: np.ndarray, p_low: float = 5.0, p_high: float = 95.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.full_like(values, np.nan, dtype=np.float64)
    ok = np.isfinite(values)
    if ok.sum() == 0:
        return out
    lo = np.nanpercentile(values[ok], p_low)
    hi = np.nanpercentile(values[ok], p_high)
    if not np.isfinite(hi - lo) or abs(hi - lo) < 1e-12:
        out[ok] = 0.5
    else:
        out[ok] = (values[ok] - lo) / (hi - lo)
        out[ok] = np.clip(out[ok], 0.0, 1.0)
    return out


def zscore_train_apply(train: np.ndarray, *others: np.ndarray, eps: float = 1e-6):
    mean = np.nanmean(train, axis=0, keepdims=True)
    std = np.nanstd(train, axis=0, keepdims=True)
    std = np.maximum(std, eps)
    outs = [(train - mean) / std]
    outs.extend((x - mean) / std for x in others)
    return outs, mean, std


def resample_time(x: np.ndarray, new_len: int) -> np.ndarray:
    """Linear time resampling for arrays [C, T] or [T, D]."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] == 0:
        raise ValueError("cannot resample empty array")
    old_len = x.shape[-1]
    if old_len == new_len:
        return x.copy()
    old_t = np.linspace(0.0, 1.0, old_len, dtype=np.float32)
    new_t = np.linspace(0.0, 1.0, int(new_len), dtype=np.float32)
    flat = x.reshape(-1, old_len)
    out = np.empty((flat.shape[0], int(new_len)), dtype=np.float32)
    for i in range(flat.shape[0]):
        out[i] = np.interp(new_t, old_t, flat[i]).astype(np.float32)
    return out.reshape(*x.shape[:-1], int(new_len))

