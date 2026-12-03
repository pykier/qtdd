"""Prepare synthetic windows without partitioning individual trials."""

import argparse
from pathlib import Path

import numpy as np

from dataprocessing.io import DEFAULT_OUTPUT_DIR, write_csv
from dataprocessing.windowing import SPLITS, save_windows, session_manifest, split_slices


def prepare_session(path, folder):
    with np.load(path) as data:
        trials = data["trial_table"]
        starts = trials["start_bin"]
        if len(starts) < 10:
            raise ValueError(f"{path}: at least 10 complete trials are needed.")
        length = int(trials["end_bin"][0] - starts[0] + 1)
        signals = {
            "rate": data["true_rate"],
            "degraded_rate": data["degraded_rate"],
            "counts": data["clean_spikes"],
        }
        annotations = {
            "coo": data["coo_cm"], "velocity": data["velocity"], "target": data["target"],
            "phase": data["phase"], "direction": data["direction"], "endpoint": data["endpoint"],
        }
        scores = (float(data["quality"]), float(data["recoverability"]))
        for split, trial_slice in zip(SPLITS, split_slices(len(starts))):
            save_windows(folder, split, starts[trial_slice], length, scores, signals, annotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "synthetic")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "synthetic_windows")
    args = parser.parse_args()
    rows = session_manifest(args.synthetic_dir)
    for row in rows:
        session = row["session"]
        prepare_session(args.synthetic_dir / f"{session}.npz", args.output_dir / session)
        print(session, flush=True)
    write_csv(args.output_dir / "manifest.csv", rows)


if __name__ == "__main__":
    main()
