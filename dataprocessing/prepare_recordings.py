

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .degradation import DegradationConfig, degrade_rate
from .io import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, list_npz, load_npz, write_csv
from .preprocessing import counts_to_rate_hz, robust_normalize
from .quality import session_quality_raw_metrics
from .segmentation import SegmentationConfig, infer_trials
from .windowing import SPLITS, save_windows, split_slices, trial_annotations


def calibration(data, config, trial_limit):
    train, _, _ = split_slices(len(data["coo"]))
    coo, label = data["coo"][train], data["label"][train]
    meta, trials, _ = infer_trials(coo, config, label)
    trials = trials[:trial_limit]
    if not trials:
        return meta, (np.nan,) * 4
    stop = int(trials[-1]["end_bin"]) + 1
    rate = counts_to_rate_hz(data["spikes"][:, :stop])
    raw = session_quality_raw_metrics(rate, label[:stop], trials)
    return meta, (
        raw["s_fr_raw"], raw["psth_corr_raw"], raw["tuning_eta2_mean"], raw["baseline_r2_mean"],
    )


def prepare_session(data, folder, scores, center, config, window_length, max_windows, quality_class, rng):
    positions = data["coo"] * config.coo_scale - center
    degradation = DegradationConfig()
    for split, time in zip(SPLITS, split_slices(len(positions))):
        coo = positions[time]
        label = data["label"][time]
        counts = data["spikes"][:, time]
        _, trials, _ = infer_trials(data["coo"][time], config, label)
        for row in trials:
            row["target_x_cm"] += row["center_x_cm"] - float(center[0])
            row["target_y_cm"] += row["center_y_cm"] - float(center[1])
        annotations = trial_annotations(coo, trials)
        annotations.update(coo=coo, velocity=label * config.velocity_scale)
        rate = counts_to_rate_hz(counts)
        starts = np.arange(0, len(coo) - window_length + 1, window_length)
        if len(starts) > max_windows:
            starts = starts[np.linspace(0, len(starts) - 1, max_windows, dtype=int)]
        signals = {"rate": rate, "counts": counts}
        if split != "test" and quality_class == "high_quality_reference":
            degraded = rate.copy()
            for start in starts:
                window = slice(start, start + window_length)
                degraded[:, window], _ = degrade_rate(rate[:, window], rng, degradation)
            signals["degraded_rate"] = degraded
        save_windows(folder, split, starts, window_length, scores, signals, annotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "recordings")
    parser.add_argument("--pattern", default="*.npz")
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--channels", type=int, default=512)
    parser.add_argument("--coo-scale", type=float, default=0.1)
    parser.add_argument("--velocity-scale", type=float, default=100.0)
    parser.add_argument("--calibration-trials", type=int, default=40)
    parser.add_argument("--window-length", type=int, default=128)
    parser.add_argument("--max-windows-per-split", type=int, default=180)
    args = parser.parse_args()
    if min(args.channels, args.calibration_trials, args.max_windows_per_split) < 1 or args.window_length < 3:
        parser.error("Use positive sizes and a window length of at least three bins.")

    config = SegmentationConfig(coo_scale=args.coo_scale, velocity_scale=args.velocity_scale)
    paths = list_npz(args.data_dir, args.pattern, args.max_sessions)
    eligible, centers, raw = [], [], []
    for path in paths:
        data = load_npz(path, channel_limit=args.channels)
        if data["spikes"].shape[0] != args.channels or len(data["coo"]) < 10 * args.window_length:
            print(f"Skipping {path.name}: insufficient channels or bins.")
            continue
        meta, components = calibration(data, config, args.calibration_trials)
        if not np.isfinite(components).all():
            print(f"Skipping {path.name}: insufficient calibration trials for quality scores.")
            continue
        eligible.append(path)
        centers.append(np.array([meta["center_x_cm"], meta["center_y_cm"]], dtype=np.float32))
        raw.append(components)
    if not eligible:
        raise ValueError("No recordings with enough data and finite training calibration scores.")

    fr, psth, tuning, linear_readout = np.array(raw).T
    tuning, linear_readout = robust_normalize(tuning), robust_normalize(linear_readout)
    quality = (fr + psth + (tuning + linear_readout) / 2) / 3
    recoverability = (psth + tuning + linear_readout) / 3
    q_low, q_high = np.percentile(quality, [30, 70])
    a_low = np.percentile(recoverability, 20)
    rng = np.random.default_rng(42)
    manifest = []
    quality_rows = []
    for path, center, q, a in zip(eligible, centers, quality, recoverability):
        if a < a_low:
            quality_class = "non_recoverable"
        elif q >= q_high:
            quality_class = "high_quality_reference"
        elif q <= q_low:
            quality_class = "low_quality_recoverable"
        else:
            quality_class = "medium_quality_recoverable"
        row = {"session": path.stem, "quality_class": quality_class, "Q_s": float(q), "A_s": float(a)}
        quality_rows.append(row)
        if quality_class == "non_recoverable":
            continue
        data = load_npz(path, channel_limit=args.channels)
        prepare_session(
            data, args.output_dir / path.stem, (q, a), center, config,
            args.window_length, args.max_windows_per_split, quality_class, rng,
        )
        manifest.append(row)
        print(f"{path.stem}: {quality_class}")
    write_csv(args.output_dir / "manifest.csv", manifest)
    write_csv(args.output_dir / "quality.csv", quality_rows)


if __name__ == "__main__":
    main()
