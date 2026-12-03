from __future__ import annotations

from collections import defaultdict

import numpy as np

from experiment.metrics import ridge_regression_predict, r2_per_dim, safe_corr
from .preprocessing import label_to_velocity_cms, resample_time


def fr_stability(rate_hz: np.ndarray) -> float:
    rate_hz = np.asarray(rate_hz, dtype=np.float32)
    t = rate_hz.shape[1]
    if t < 4:
        return float("nan")
    first = np.nanmean(rate_hz[:, : t // 2], axis=1)
    second = np.nanmean(rate_hz[:, t // 2 :], axis=1)
    score = 1.0 - np.abs(first - second) / (first + second + 1e-6)
    return float(np.nanmean(np.clip(score, 0.0, 1.0)))


def psth_repeatability(
    rate_hz: np.ndarray,
    trial_rows: list[dict[str, object]],
    n_directions: int = 8,
    align_bins: int = 80,
    min_trials_per_dir: int = 4,
) -> tuple[float, dict[int, float]]:
    by_dir: dict[int, list[np.ndarray]] = defaultdict(list)
    for row in trial_rows:
        direction = int(row["direction_id"])
        if direction < 0 or direction >= n_directions:
            continue
        start = int(row["start_bin"])
        end = int(row["end_bin"])
        if end <= start + 2 or end >= rate_hz.shape[1]:
            continue
        aligned = resample_time(rate_hz[:, start : end + 1], int(align_bins))
        by_dir[direction].append(aligned)

    scores: dict[int, float] = {}
    for direction, trials in by_dir.items():
        if len(trials) < min_trials_per_dir:
            continue
        arr = np.stack(trials, axis=0)
        a = np.nanmean(arr[0::2], axis=0)
        b = np.nanmean(arr[1::2], axis=0)
        scores[direction] = safe_corr(a, b)
    if not scores:
        return float("nan"), scores
    return float(np.nanmean(list(scores.values()))), scores


def tuning_strength(
    rate_hz: np.ndarray,
    trial_rows: list[dict[str, object]],
    n_directions: int = 8,
    min_trials_total: int = 12,
) -> dict[str, float]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    for row in trial_rows:
        start = int(row["start_bin"])
        end = int(row["end_bin"])
        direction = int(row["direction_id"])
        if direction < 0 or direction >= n_directions or end <= start:
            continue
        features.append(np.nanmean(rate_hz[:, start : end + 1], axis=1))
        labels.append(direction)
    if len(features) < min_trials_total:
        return {"tuning_eta2_mean": float("nan"), "tuning_eta2_top20": float("nan"), "tuned_fraction_eta005": float("nan")}
    x = np.stack(features, axis=0)
    y = np.asarray(labels, dtype=np.int16)
    grand = np.nanmean(x, axis=0)
    ss_total = np.nansum((x - grand[None, :]) ** 2, axis=0) + 1e-8
    ss_between = np.zeros((x.shape[1],), dtype=np.float64)
    for d in range(n_directions):
        m = y == d
        if m.sum() == 0:
            continue
        mean_d = np.nanmean(x[m], axis=0)
        ss_between += float(m.sum()) * (mean_d - grand) ** 2
    eta2 = np.clip(ss_between / ss_total, 0.0, 1.0)
    top_n = max(1, int(round(0.2 * eta2.size)))
    top20 = np.sort(eta2)[-top_n:]
    return {
        "tuning_eta2_mean": float(np.nanmean(eta2)),
        "tuning_eta2_top20": float(np.nanmean(top20)),
        "tuned_fraction_eta005": float(np.nanmean(eta2 > 0.05)),
    }


def baseline_decoder_r2(
    rate_hz: np.ndarray,
    label: np.ndarray,
    stride_bins: int = 5,
    alpha: float = 100.0,
    min_points: int = 200,
) -> dict[str, float]:
    x = np.asarray(rate_hz[:, :: int(stride_bins)], dtype=np.float32).T
    y = label_to_velocity_cms(label)[:: int(stride_bins)]
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    x = x[ok]
    y = y[ok]
    if x.shape[0] < int(min_points):
        return {"baseline_r2_x": float("nan"), "baseline_r2_y": float("nan"), "baseline_r2_mean": float("nan")}
    split = int(round(0.7 * x.shape[0]))
    split = min(max(split, 10), x.shape[0] - 10)
    pred = ridge_regression_predict(x[:split], y[:split], x[split:], alpha=alpha)
    r2 = r2_per_dim(y[split:], pred)
    return {
        "baseline_r2_x": float(r2[0]),
        "baseline_r2_y": float(r2[1]),
        "baseline_r2_mean": float(np.nanmean(r2)),
    }


def session_quality_raw_metrics(
    rate_hz: np.ndarray,
    label: np.ndarray,
    trial_rows: list[dict[str, object]],
    n_directions: int = 8,
) -> dict[str, float]:
    s_fr = fr_stability(rate_hz)
    psth, per_dir = psth_repeatability(rate_hz, trial_rows, n_directions=n_directions)
    tuning = tuning_strength(rate_hz, trial_rows, n_directions=n_directions)
    decoder = baseline_decoder_r2(rate_hz, label)
    direction_counts = {f"n_trials_dir_{d}": 0 for d in range(n_directions)}
    for row in trial_rows:
        d = int(row["direction_id"])
        if 0 <= d < n_directions:
            direction_counts[f"n_trials_dir_{d}"] += 1
    out: dict[str, float] = {
        "s_fr_raw": float(s_fr),
        "psth_corr_raw": float(psth),
        "psth_n_dirs": float(len(per_dir)),
        "n_trials": float(len(trial_rows)),
    }
    out.update(tuning)
    out.update(decoder)
    out.update({k: float(v) for k, v in direction_counts.items()})
    return out

