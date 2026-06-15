from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class SignManifestDataset(Dataset):
    def __init__(self, manifest: str | Path, data_root: str | Path | None = None):
        self.manifest = Path(manifest)
        self.data_root = Path(data_root) if data_root else self.manifest.parent
        with self.manifest.open("r", encoding="utf-8") as handle:
            self.items = [json.loads(line) for line in handle if line.strip()]

    def __len__(self) -> int:
        return len(self.items)

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.data_root / path

    def _load_array(self, item: dict[str, Any], key: str) -> Tensor:
        array = np.load(self._resolve(item[key]))
        return torch.from_numpy(array).float()

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        item = self.items[index]
        manual = self._load_array(item, "manual")
        head = self._load_array(item, "head")
        gloss = torch.tensor(item["gloss"], dtype=torch.long)
        if manual.ndim != 4 or head.ndim != 4:
            raise ValueError("Expected manual and head arrays with shape [T,C,H,W]")
        return {
            "manual": manual,
            "head": head,
            "gloss": gloss,
            "input_length": torch.tensor(min(manual.shape[0], head.shape[0]), dtype=torch.long),
            "target_length": torch.tensor(gloss.numel(), dtype=torch.long),
        }


def collate_sign_batch(samples: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    batch_size = len(samples)
    max_time = max(int(sample["input_length"]) for sample in samples)
    manual_shape = samples[0]["manual"].shape[1:]
    head_shape = samples[0]["head"].shape[1:]
    manual = samples[0]["manual"].new_zeros((batch_size, max_time, *manual_shape))
    head = samples[0]["head"].new_zeros((batch_size, max_time, *head_shape))
    input_lengths = torch.zeros(batch_size, dtype=torch.long)
    target_lengths = torch.zeros(batch_size, dtype=torch.long)
    targets = []
    for idx, sample in enumerate(samples):
        length = int(sample["input_length"])
        manual[idx, :length] = sample["manual"][:length]
        head[idx, :length] = sample["head"][:length]
        input_lengths[idx] = length
        target_lengths[idx] = sample["target_length"]
        targets.append(sample["gloss"])
    return {
        "manual": manual,
        "head": head,
        "input_lengths": input_lengths,
        "targets": torch.cat(targets),
        "target_lengths": target_lengths,
    }

