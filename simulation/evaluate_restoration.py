"""Evaluate teacher restoration and sensitivity to endpoint conditions on synthetic test trials."""

import argparse
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader

from dataprocessing.io import DEFAULT_OUTPUT_DIR, write_csv
from dataprocessing.preprocessing import smooth_counts
from dataprocessing.windowing import session_manifest
from framework.train_teacher import TEACHER_KEYS, load_teacher
from framework.train_utils import WindowDataset, batch_to_device, get_device
from framework.trajectory import batch_trajectory


@torch.no_grad()
def evaluate(dataset, model, schedule, batch_size, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    errors = {"degraded": 0.0, "gaussian_60_ms": 0.0, "restored": 0.0, "endpoint_conditions_masked": 0.0}
    size = 0
    for raw in DataLoader(dataset, batch_size=batch_size):
        batch = batch_to_device(raw, device)
        degraded = batch["degraded_rate"]
        logged = torch.log1p(degraded)
        steps = torch.full((len(logged),), schedule.num_steps // 2, device=device, dtype=torch.long)
        noise = torch.randn(logged.shape, generator=generator, device=device)
        noisy = schedule.q_sample(logged, steps, noise)
        condition = batch_trajectory(batch)
        masked = condition.clone()
        # Endpoint mask, target vector, distance, proximity and target heading.
        masked[:, [0, 8, 9, 12, 13, 17, 18], :] = 0

        def restore(features):
            return model(torch.cat((noisy, logged, features), dim=1), steps, batch["scores"]).expm1()

        gaussian = smooth_counts(raw["degraded_rate"].numpy().reshape(-1, degraded.shape[-1]))
        smoothed = torch.from_numpy(gaussian.reshape(degraded.shape)).to(device)
        predictions = (degraded, smoothed, restore(condition), restore(masked))
        truth = batch["rate"]
        for key, values in zip(errors, predictions):
            errors[key] += (values - truth).square().sum().item()
        size += truth.numel()
    return {key: float(np.sqrt(value / size)) for key, value in errors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "synthetic_windows")
    parser.add_argument("--teacher", type=Path, default=DEFAULT_OUTPUT_DIR / "synthetic_teacher" / "teacher.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "synthetic_restoration.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    device = get_device(args.device)
    model, schedule = load_teacher(args.teacher, device)
    rows = []
    for row in session_manifest(args.prepared_dir):
        name = row["session"]
        data = WindowDataset(args.prepared_dir / name / "test.npz", TEACHER_KEYS)
        metrics = evaluate(data, model, schedule, args.batch_size, device, args.seed)
        rows.append({"session": name, "quality_class": row["quality_class"], **metrics})
        print(f"{name}: {metrics}", flush=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
