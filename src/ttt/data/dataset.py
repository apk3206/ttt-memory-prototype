"""Token dataset utilities (non-overlapping fixed-length chunks for clean train/val splits)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _load_tokens(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        tokens = np.load(path, mmap_mode="r")
    else:
        tokens = np.memmap(path, dtype=np.uint16, mode="r")
    if tokens.ndim != 1:
        raise ValueError(f"{path} must be a 1-D token array")
    return tokens


class EpochChunks(Dataset):
    """Non-overlapping token windows. One pass = one epoch, no leaked overlap."""

    def __init__(self, path: str | Path, seq_len: int):
        self.seq_len = seq_len
        self.tokens = _load_tokens(Path(path))
        self.n = len(self.tokens) // seq_len
        if self.n < 1:
            raise ValueError(f"{path} is shorter than seq_len={seq_len}")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> torch.Tensor:
        start = index * self.seq_len
        window = np.asarray(self.tokens[start : start + self.seq_len], dtype=np.int64)
        return torch.from_numpy(window)


class TokenStream(Dataset):
    """Overlapping sliding windows from a 1-D token file."""

    def __init__(self, path: str | Path, seq_len: int):
        self.seq_len = seq_len
        self.tokens = _load_tokens(Path(path))
        if len(self.tokens) <= seq_len:
            raise ValueError(f"{path} is shorter than seq_len={seq_len}")

    def __len__(self) -> int:
        return len(self.tokens) - self.seq_len

    def __getitem__(self, index: int) -> torch.Tensor:
        window = np.asarray(self.tokens[index : index + self.seq_len], dtype=np.int64)
        return torch.from_numpy(window)


def build_dataloader(
    path: str | Path,
    seq_len: int,
    batch_size: int,
    *,
    shuffle: bool = True,
    num_workers: int = 0,
    seed: int = 42,
) -> DataLoader:
    dataset = EpochChunks(path, seq_len)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        num_workers=num_workers,
        generator=generator if shuffle else None,
    )
