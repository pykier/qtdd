

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import ConcatDataset, DataLoader

from dataprocessing.io import DEFAULT_OUTPUT_DIR, ensure_dir, write_csv
from dataprocessing.windowing import session_manifest
from .diffusion import DiffusionSchedule, RateRestorationDenoiser
from .objectives import restoration_loss
from .train_utils import WindowDataset, batch_to_device, get_device, set_seed
from .trajectory import TRAJECTORY_CHANNELS, batch_trajectory, endpoint_weights


TEACHER_KEYS = ("rate", "counts", "degraded_rate", "coo", "velocity", "target",
                "phase", "direction", "endpoint", "scores")


def load_teacher(checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    channels = state["channels"]
    model = RateRestorationDenoiser(2 * channels + TRAJECTORY_CHANNELS, channels).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    return model, DiffusionSchedule(state["diffusion_steps"], device=device)


def run_epoch(model, loader, schedule, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for raw in loader:
            batch = batch_to_device(raw, device)
            clean = torch.log1p(batch["rate"])
            degraded = torch.log1p(batch["degraded_rate"])
            steps = torch.randint(schedule.num_steps, (len(clean),), device=device)
            noisy = schedule.q_sample(clean, steps)
            x = torch.cat((noisy, degraded, batch_trajectory(batch)), dim=1)
            prediction = model(x, steps, batch["scores"])
            weights = endpoint_weights(batch, 1.8)
            loss = restoration_loss(prediction, clean, batch["counts"], weights)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(clean)
    return total / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "recordings")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "teacher")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--diffusion-steps", type=int, default=200)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.diffusion_steps) < 1:
        parser.error("Epochs, batch size, and diffusion steps must be positive.")

    set_seed(args.seed)
    device = get_device(args.device)
    rows = session_manifest(args.prepared_dir)
    references = [row["session"] for row in rows if row["quality_class"] == "high_quality_reference"]
    if not references:
        raise ValueError("No high-quality training references in the prepared data.")
    loaders = {}
    for split in ("train", "val"):
        datasets = [
            WindowDataset(args.prepared_dir / session / f"{split}.npz", TEACHER_KEYS)
            for session in references
        ]
        loaders[split] = DataLoader(
            ConcatDataset(datasets), batch_size=args.batch_size, shuffle=split == "train",
        )
    channels = loaders["train"].dataset[0]["rate"].shape[0]
    model = RateRestorationDenoiser(2 * channels + TRAJECTORY_CHANNELS, channels).to(device)
    schedule = DiffusionSchedule(args.diffusion_steps, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    out = ensure_dir(args.output_dir)
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, loaders["train"], schedule, device, optimizer)
        val = run_epoch(model, loaders["val"], schedule, device)
        if val < best:
            best = val
            torch.save(
                {"model": model.state_dict(), "channels": channels, "diffusion_steps": args.diffusion_steps},
                out / "teacher.pt",
            )
        history.append({"epoch": epoch, "train_loss": train, "val_loss": val})
        print(f"{epoch:03d}: train={train:.5f} val={val:.5f}", flush=True)
    write_csv(out / "training.csv", history)


if __name__ == "__main__":
    main()
