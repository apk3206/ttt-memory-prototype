"""Versioned, atomic, Windows-safe checkpoint save/load/resume with full RNG & dataloader state."""

from __future__ import annotations

import os
import random
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

CHECKPOINT_FORMAT_VERSION = "2.0"


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(rng_state: dict[str, Any] | None) -> None:
    if not rng_state:
        return
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state:
        cpu_state = rng_state["torch_cpu"]
        if not isinstance(cpu_state, torch.ByteTensor):
            cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state.cpu())
    if "torch_cuda" in rng_state and torch.cuda.is_available():
        cuda_states = [
            (s.cpu() if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8))
            for s in rng_state["torch_cuda"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def resolve_ckpt(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    if (p / "data.pkl").is_file():
        return p
    nested = p / "last"
    if (nested / "data.pkl").is_file():
        return nested
    pt = p / "last.pt"
    if pt.is_file():
        return pt
    raise FileNotFoundError(f"{p} has no data.pkl or last.pt")


def pack_unpacked_ckpt(src: Path, dest: Path) -> Path:
    src = resolve_ckpt(src)
    if src.is_file():
        return src
    dest.parent.mkdir(parents=True, exist_ok=True)
    prefix = dest.stem
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zf:
        for file in src.rglob("*"):
            if not file.is_file():
                continue
            rel = file.relative_to(src)
            if any(part.startswith(".") for part in rel.parts):
                continue
            zf.write(file, f"{prefix}/{rel.as_posix()}")
    return dest


def save_ckpt(
    path: str | Path,
    model,
    optimizer,
    step: int,
    epoch: int,
    extra: dict[str, Any] | None = None,
    *,
    scaler=None,
    batch_idx: int = 0,
    epoch_perm: list[int] | None = None,
    world_size: int = 1,
    batch_size: int | None = None,
    grad_accum: int | None = None,
) -> None:
    """Atomically save a versioned training checkpoint including RNG, scaler, and data position."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_suffix(p.suffix + ".tmp")
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "epoch": int(epoch),
        "batch_idx": int(batch_idx),
        "epoch_perm": epoch_perm,
        "world_size": int(world_size),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "rng_state": capture_rng_state(),
        "config": model.cfg,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, tmp_path)
    os.replace(tmp_path, p)


def load_ckpt(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    src = resolve_ckpt(path)
    if src.is_dir():
        packed = src.parent / "last.pt"
        if not packed.is_file():
            pack_unpacked_ckpt(src, packed)
        src = packed
    return torch.load(src, map_location=map_location, weights_only=False)


def find_run_ckpt(ckpt_dir: str | Path) -> Path | None:
    d = Path(ckpt_dir)
    pt = d / "last.pt"
    if pt.is_file():
        return pt
    folder = d / "last"
    if folder.exists():
        try:
            resolved = resolve_ckpt(folder)
        except FileNotFoundError:
            return None
        if resolved.is_file():
            return resolved
        packed = d / "last.pt"
        return pack_unpacked_ckpt(resolved, packed)
    return None
