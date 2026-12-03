from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentationConfig:
    bin_size_s: float = 0.02
    coo_scale: float = 0.1
    velocity_scale: float = 100.0
    n_directions: int = 8
    center_quantile: float = 20.0
    target_quantile: float = 90.0
    low_speed_percentile: float = 40.0
    min_endpoint_speed_cms: float = 1.0
    min_trial_bins: int = 15
    max_trial_bins: int = 350
    min_hold_bins: int = 5
    merge_gap_bins: int = 25
    endpoint_delta: float = 0.2


def _contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask).astype(bool)
    if mask.size == 0:
        return []
    starts: list[int] = []
    ends: list[int] = []
    in_region = False
    for i, value in enumerate(mask):
        if value and not in_region:
            starts.append(i)
            in_region = True
        elif not value and in_region:
            ends.append(i)
            in_region = False
    if in_region:
        ends.append(mask.size)
    return list(zip(starts, ends))


def _merge_regions(regions: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    if not regions:
        return []
    merged = [regions[0]]
    for start, end in regions[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= gap:
            merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged


def direction_id_from_xy(xy: np.ndarray, n_directions: int = 8) -> np.ndarray:
    angle = np.arctan2(xy[..., 1], xy[..., 0])
    bins = np.floor(((angle + np.pi) / (2 * np.pi)) * n_directions).astype(int)
    return np.mod(bins, n_directions)


def infer_trials(
    coo: np.ndarray,
    cfg: SegmentationConfig,
    label: np.ndarray | None = None,
) -> tuple[dict[str, float], list[dict[str, object]], np.ndarray]:
    coo_cm = np.asarray(coo[:, :2], dtype=np.float32) * float(cfg.coo_scale)
    center = np.nanmedian(coo_cm, axis=0)
    rel = coo_cm - center
    radius = np.linalg.norm(rel, axis=1)
    r95 = float(np.nanpercentile(radius, 95.0))
    if not np.isfinite(r95) or r95 <= 1e-6:
        r95 = float(np.nanmax(radius) + 1e-6)
    center_thr = float(np.nanpercentile(radius, cfg.center_quantile))
    target_thr = float(np.nanpercentile(radius, cfg.target_quantile))
    target_thr = max(target_thr, 0.45 * r95)

    outer_mask = radius >= target_thr
    speed_thr = float("nan")
    if label is not None:
        velocity = np.asarray(label[:, :2], dtype=np.float32) * float(cfg.velocity_scale)
        speed = np.linalg.norm(velocity, axis=1)
        finite_speed = speed[np.isfinite(speed)]
        if finite_speed.size:
            speed_thr = max(
                float(cfg.min_endpoint_speed_cms),
                float(np.nanpercentile(finite_speed, cfg.low_speed_percentile)),
            )
            outer_mask = outer_mask & (speed <= speed_thr)
    regions = _merge_regions(_contiguous_regions(outer_mask), int(cfg.merge_gap_bins))
    regions = [(s, e) for s, e in regions if e - s >= int(cfg.min_hold_bins)]

    target_xy_by_time = np.full((len(radius), 2), np.nan, dtype=np.float32)
    direction_by_time = np.full((len(radius),), -1, dtype=np.int16)
    endpoint_mask = np.zeros((len(radius),), dtype=bool)

    rows: list[dict[str, object]] = []
    for trial_id, (hold_start, hold_end) in enumerate(regions):
        search_start = max(0, hold_start - int(cfg.max_trial_bins))
        center_candidates = np.flatnonzero(radius[search_start:hold_start] <= center_thr)
        if center_candidates.size:
            start_bin = int(search_start + center_candidates[-1] + 1)
        else:
            start_bin = int(search_start)
        end_bin = int(hold_start)
        if end_bin - start_bin < int(cfg.min_trial_bins):
            continue

        target_xy = np.nanmedian(coo_cm[hold_start:hold_end], axis=0)
        start_xy = coo_cm[start_bin]
        direction = int(direction_id_from_xy(target_xy - center, cfg.n_directions))
        trial_dist0 = float(np.linalg.norm(start_xy - target_xy))
        if not np.isfinite(trial_dist0) or trial_dist0 < 1e-6:
            trial_dist0 = float(np.linalg.norm(target_xy - center) + 1e-6)
        trial_slice = slice(start_bin, max(end_bin + 1, start_bin + 1))
        d_norm = np.linalg.norm(coo_cm[trial_slice] - target_xy, axis=1) / trial_dist0
        local_endpoint = d_norm < float(cfg.endpoint_delta)

        target_xy_by_time[trial_slice] = target_xy.astype(np.float32)
        direction_by_time[trial_slice] = direction
        endpoint_mask[trial_slice] |= local_endpoint

        rows.append(
            {
                "trial_id": len(rows),
                "direction_id": direction,
                "start_bin": start_bin,
                "end_bin": end_bin,
                "hold_start": int(hold_start),
                "hold_end": int(hold_end),
                "duration_bins": int(end_bin - start_bin + 1),
                "duration_s": float((end_bin - start_bin + 1) * cfg.bin_size_s),
                "target_x_cm": float(target_xy[0] - center[0]),
                "target_y_cm": float(target_xy[1] - center[1]),
                "start_x_cm": float(start_xy[0] - center[0]),
                "start_y_cm": float(start_xy[1] - center[1]),
                "center_x_cm": float(center[0]),
                "center_y_cm": float(center[1]),
                "target_radius_cm": float(np.linalg.norm(target_xy - center)),
                "valid": 1,
            }
        )

    meta = {
        "center_x_cm": float(center[0]),
        "center_y_cm": float(center[1]),
        "radius_p95_cm": float(r95),
        "center_threshold_cm": float(center_thr),
        "target_threshold_cm": float(target_thr),
        "endpoint_speed_threshold_cms": float(speed_thr),
        "n_trials": int(len(rows)),
        "endpoint_fraction": float(endpoint_mask.mean()) if endpoint_mask.size else float("nan"),
    }
    arrays = np.column_stack(
        [
            target_xy_by_time[:, 0],
            target_xy_by_time[:, 1],
            direction_by_time.astype(np.float32),
            endpoint_mask.astype(np.float32),
        ]
    )
    return meta, rows, arrays


def build_time_annotations(
    n_time: int,
    trial_rows: list[dict[str, object]],
    endpoint_delta: float = 0.2,
) -> dict[str, np.ndarray]:
    target = np.full((n_time, 2), np.nan, dtype=np.float32)
    direction = np.full((n_time,), -1, dtype=np.int16)
    phase = np.zeros((n_time,), dtype=np.float32)
    endpoint = np.zeros((n_time,), dtype=bool)
    for row in trial_rows:
        start = int(row["start_bin"])
        end = int(row["end_bin"])
        if end < start:
            continue
        sl = slice(start, min(end + 1, n_time))
        length = max(1, sl.stop - sl.start)
        target[sl, 0] = float(row["target_x_cm"])
        target[sl, 1] = float(row["target_y_cm"])
        direction[sl] = int(row["direction_id"])
        phase[sl] = np.linspace(0.0, 1.0, length, dtype=np.float32)
        endpoint[sl] = phase[sl] >= (1.0 - float(endpoint_delta))
    return {"target": target, "direction": direction, "phase": phase, "endpoint": endpoint}
