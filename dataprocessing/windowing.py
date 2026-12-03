from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import read_csv


SPLITS = ("train", "val", "test")


def split_slices(length):
    """Chronological 80/10/10 partition of bins or complete simulation trials."""
    train_end = int(0.8 * length)
    val_end = int(0.9 * length)
    return (slice(0, train_end), slice(train_end, val_end), slice(val_end, length))


def window_array(values, starts, length, channel_first=False):
    if channel_first:
        return np.stack([values[:, start:start + length] for start in starts])
    return np.stack([values[start:start + length] for start in starts])


def trial_annotations(position, trials):
    target = np.full_like(position, np.nan)
    phase = np.zeros(len(position), dtype=np.float32)
    direction = np.zeros(len(position), dtype=np.int64)
    endpoint = np.zeros(len(position), dtype=bool)
    for row in trials:
        start, end = int(row["start_bin"]), int(row["end_bin"]) + 1
        time = slice(start, end)
        target[time] = (row["target_x_cm"], row["target_y_cm"])
        phase[time] = np.linspace(0, 1, end - start, dtype=np.float32)
        direction[time] = int(row["direction_id"])
        endpoint[time] = phase[time] >= 0.8
    return {"target": target, "phase": phase, "direction": direction, "endpoint": endpoint}


def save_windows(folder, split, starts, length, scores, signals, annotations):
    folder.mkdir(parents=True, exist_ok=True)
    windows = {
        key: window_array(value, starts, length, channel_first=True)
        for key, value in signals.items()
    }
    windows.update({
        key: window_array(value, starts, length)
        for key, value in annotations.items()
    })
    windows["scores"] = np.broadcast_to(np.asarray(scores, dtype=np.float32), (len(starts), 2))
    np.savez_compressed(folder / f"{split}.npz", **windows)


def session_manifest(prepared_dir: Path):
    rows = read_csv(prepared_dir / "manifest.csv")
    if not rows:
        raise ValueError(f"No sessions in {prepared_dir / 'manifest.csv'}")
    return rows
