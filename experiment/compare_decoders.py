"""Summarize paired per-session differences with and without distillation."""

import argparse
from pathlib import Path

import numpy as np

from dataprocessing.io import DEFAULT_OUTPUT_DIR, read_csv, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_OUTPUT_DIR / "decoder" / "test_metrics.csv")
    parser.add_argument("--control", type=Path, default=DEFAULT_OUTPUT_DIR / "no_distillation" / "test_metrics.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "decoder_comparison.csv")
    args = parser.parse_args()
    model = {row["session"]: row for row in read_csv(args.model)}
    control = {row["session"]: row for row in read_csv(args.control)}
    if not model or model.keys() != control.keys():
        raise ValueError("Both metric files must cover the same sessions.")
    rows = []
    for metric, sign in (("correlation", 1), ("r2", 1), ("rmse", -1), ("endpoint_rmse", -1)):
        model_values = np.array([float(model[s][metric]) for s in model])
        control_values = np.array([float(control[s][metric]) for s in model])
        finite = np.isfinite(model_values) & np.isfinite(control_values)
        differences = sign * (model_values[finite] - control_values[finite])
        rows.append({
            "metric": metric, "n_sessions": len(differences),
            "mean_model": model_values[finite].mean() if finite.any() else np.nan,
            "mean_control": control_values[finite].mean() if finite.any() else np.nan,
            "mean_advantage": differences.mean() if finite.any() else np.nan,
        })
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
