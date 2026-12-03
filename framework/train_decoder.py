"""Train and evaluate session-specific trajectory decoders."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader

from dataprocessing.io import DEFAULT_OUTPUT_DIR, ensure_dir, write_csv
from dataprocessing.windowing import session_manifest
from experiment.metrics import corr_per_dim, endpoint_metrics, r2_per_dim
from .decoder import DiffusionGuidedLSTM, TeacherProjection
from .objectives import decoding_loss, distillation_loss
from .train_teacher import load_teacher
from .train_utils import WindowDataset, batch_to_device, get_device, set_seed
from .trajectory import batch_trajectory, endpoint_weights


DECODER_KEYS = ("rate", "coo", "target", "endpoint", "scores")


@torch.no_grad()
def extract_teacher_features(dataset, teacher, schedule, batch_size, device, seed):
    projection = TeacherProjection().to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    features = []
    for raw in DataLoader(dataset, batch_size=batch_size):
        batch = batch_to_device(raw, device)
        observed = torch.log1p(batch["rate"])
        degraded = torch.log1p(batch["degraded_rate"]) if "degraded_rate" in batch else observed
        steps = torch.full((len(observed),), schedule.num_steps // 2, device=device, dtype=torch.long)
        noise = torch.randn(degraded.shape, generator=generator, device=device)
        x = torch.cat((schedule.q_sample(degraded, steps, noise), degraded, batch_trajectory(batch)), dim=1)
        _, hidden = teacher(x, steps, batch["scores"], return_features=True)
        features.append(projection(hidden).cpu())
    return torch.cat(features)


def run_epoch(model, loader, device, mean, scale, args, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for raw in loader:
            batch = batch_to_device(raw, device)
            rates = (torch.log1p(batch["rate"].transpose(1, 2)) - mean) / scale
            weights = endpoint_weights(batch, args.endpoint_weight)
            if training and "teacher" in batch:
                pred, student = model(rates, batch["scores"], return_features=True)
                transfer = args.distill_weight * distillation_loss(student, batch["teacher"], weights)
            else:
                pred = model(rates, batch["scores"])
                transfer = 0.0
            loss = decoding_loss(pred, batch["coo"] / 40.0, weights) + transfer
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(rates)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device, mean, scale):
    model.eval()
    predictions, positions, endpoints = [], [], []
    for raw in loader:
        batch = batch_to_device(raw, device)
        rates = (torch.log1p(batch["rate"].transpose(1, 2)) - mean) / scale
        predictions.append((40.0 * model(rates, batch["scores"])).cpu().numpy().reshape(-1, 2))
        positions.append(raw["coo"].numpy().reshape(-1, 2))
        endpoints.append(raw["endpoint"].numpy().reshape(-1))
    target, predicted = np.concatenate(positions), np.concatenate(predictions)
    errors = endpoint_metrics(target, predicted, np.concatenate(endpoints))
    return {
        "correlation": float(np.mean(corr_per_dim(target, predicted))),
        "r2": float(np.mean(r2_per_dim(target, predicted))),
        "rmse": errors["rmse_all"],
        "endpoint_rmse": errors["rmse_endpoint"],
    }


def train_session(session_dir, output_dir, teacher, schedule, args, device):
    train = WindowDataset(session_dir / "train.npz", DECODER_KEYS)
    if teacher is not None:
        keys = DECODER_KEYS + ("velocity", "phase", "direction")
        with np.load(session_dir / "train.npz") as archive:
            if "degraded_rate" in archive.files:
                keys += ("degraded_rate",)
        source = WindowDataset(session_dir / "train.npz", keys)
        train.arrays["teacher"] = extract_teacher_features(source, teacher, schedule, args.batch_size, device, args.seed)
    val = WindowDataset(session_dir / "val.npz", DECODER_KEYS)
    test = WindowDataset(session_dir / "test.npz", ("rate", "coo", "endpoint", "scores"))
    logged = torch.log1p(train.arrays["rate"].transpose(1, 2))
    mean = logged.mean(dim=(0, 1)).to(device)
    scale = logged.std(dim=(0, 1), correction=0).clamp_min(1e-6).to(device)
    channels = len(mean)
    model = DiffusionGuidedLSTM(channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    model_path = ensure_dir(output_dir) / "decoder.pt"
    best, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, mean, scale, args, optimizer)
        val_loss = run_epoch(model, val_loader, device, mean, scale, args)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save(
                {"model": model.state_dict(), "channels": channels, "rate_mean": mean,
                 "rate_scale": scale, "position_scale": 40.0, "scores": train.arrays["scores"][0]},
                model_path,
            )
        if epoch - best_epoch >= args.patience:
            break
    write_csv(output_dir / "training.csv", history)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True)["model"])
    return evaluate(model, DataLoader(test, batch_size=args.batch_size), device, mean, scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "recordings")
    parser.add_argument("--teacher", type=Path, default=DEFAULT_OUTPUT_DIR / "teacher" / "teacher.pt")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-distillation", action="store_true")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--distill-weight", type=float, default=0.05)
    parser.add_argument("--endpoint-weight", type=float, default=0.5)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("Epochs, patience, and batch size must be positive.")

    device = get_device(args.device)
    teacher, schedule = (None, None) if args.no_distillation else load_teacher(args.teacher, device)
    run = "no_distillation" if args.no_distillation else "decoder"
    out = ensure_dir(args.output_dir or DEFAULT_OUTPUT_DIR / run)
    rows = []
    for row in session_manifest(args.prepared_dir):
        set_seed(args.seed)
        name = row["session"]
        metrics = train_session(args.prepared_dir / name, out / name, teacher, schedule, args, device)
        rows.append({"session": name, **metrics})
        print(f"{name}: {metrics}", flush=True)
    write_csv(out / "test_metrics.csv", rows)


if __name__ == "__main__":
    main()
