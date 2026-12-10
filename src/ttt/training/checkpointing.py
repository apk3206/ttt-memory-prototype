"""Windows-safe checkpoint save/load/resume utilities."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import torch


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
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
        "config": model.cfg,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, p)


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
