from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs"


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\s]+', "_", name).strip("_")


def list_npz(data_dir: str | Path, pattern: str = "*.npz", max_sessions: int | None = None) -> list[Path]:
    paths = sorted(Path(data_dir).glob(pattern))
    if max_sessions is not None:
        paths = paths[: int(max_sessions)]
    if not paths:
        raise FileNotFoundError(f"No npz files found in {data_dir} with pattern {pattern!r}")
    return paths


def check_shapes(
    path: str | Path,
    spikes: np.ndarray,
    coo: np.ndarray,
    label: np.ndarray,
    timestamp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = Path(path)
    if spikes.ndim != 2:
        raise ValueError(f"{path.name}: spikes should be 2D, got {spikes.shape}")
    if coo.ndim != 2 or coo.shape[1] < 2:
        raise ValueError(f"{path.name}: coo should be [T, >=2], got {coo.shape}")
    if label.ndim != 2 or label.shape[1] < 2:
        raise ValueError(f"{path.name}: label should be [T, >=2], got {label.shape}")
    if timestamp.ndim != 1:
        raise ValueError(f"{path.name}: timestamp should be [T], got {timestamp.shape}")

    t = int(timestamp.shape[0])
    if spikes.shape[1] != t and spikes.shape[0] == t:
        spikes = spikes.T
    if spikes.shape[1] != t:
        raise ValueError(f"{path.name}: spikes/time mismatch, spikes={spikes.shape}, timestamp={timestamp.shape}")
    if coo.shape[0] != t or label.shape[0] != t:
        raise ValueError(f"{path.name}: coo/label/time mismatch, coo={coo.shape}, label={label.shape}, timestamp={timestamp.shape}")
    return spikes, coo, label, timestamp


def load_npz(path: str | Path, channel_limit: int | None = None) -> dict[str, np.ndarray]:
    path = Path(path)
    with np.load(path) as data:
        spikes = np.asarray(data["spikes"])
        coo = np.asarray(data["coo"])
        label = np.asarray(data["label"])
        timestamp = np.asarray(data["timestamp"])
    spikes, coo, label, timestamp = check_shapes(path, spikes, coo, label, timestamp)
    if channel_limit is not None:
        spikes = spikes[: int(channel_limit)]
    return {
        "spikes": spikes.astype(np.float32, copy=False),
        "coo": coo[:, :2].astype(np.float32, copy=False),
        "label": label[:, :2].astype(np.float32, copy=False),
        "timestamp": timestamp.astype(np.float64, copy=False),
        "session": path.stem,
        "path": str(path),
    }


def write_csv(path: str | Path, rows: Iterable[dict[str, object]], fieldnames: list[str] | None = None) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    rows = list(rows)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_json(path: str | Path, obj: object) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def load_json(path: str | Path) -> object:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_float(value: object, default: float = float("nan")) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value: object, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default

