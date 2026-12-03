from __future__ import annotations

import random

import torch
import numpy as np


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def get_device(text: str | None = None) -> str:
    if text:
        if text == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return text
    return "cuda" if torch.cuda.is_available() else "cpu"


def batch_to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, path, keys):
        with np.load(path) as archive:
            self.arrays = {key: torch.from_numpy(archive[key]) for key in keys}
        if not len(self):
            raise ValueError(f"No windows at {path}")

    def __len__(self):
        return len(self.arrays["rate"])

    def __getitem__(self, index):
        return {key: value[index] for key, value in self.arrays.items()}
