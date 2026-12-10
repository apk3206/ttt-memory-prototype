"""Week 3 (Day 18): Loss by token position for long-context evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..data.dataset import EpochChunks
from ..models.attention_baseline import build_model
from ..training.checkpointing import load_ckpt
from ..utils.config import load_config


@torch.no_grad()
def loss_by_position(model, loader: DataLoader, device: torch.device, batches: int = 32) -> torch.Tensor:
    """Return mean cross-entropy loss at each token position [0 .. seq_len-2]."""
    model.eval()
    total_loss = None
    count = 0
    for i, batch in enumerate(loader):
        if i >= batches:
            break
        batch = batch.to(device)
        logits = model(batch)[:, :-1]
        targets = batch[:, 1:]
        per_tok = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).view(targets.shape)
        mean_pos = per_tok.mean(dim=0)
        total_loss = mean_pos if total_loss is None else (total_loss + mean_pos)
        count += 1
    if count == 0 or total_loss is None:
        raise RuntimeError("loss_by_position() received no batches")
    return total_loss / count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batches", type=int, default=32)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seq_len = args.seq_len or cfg.train.seq_len
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model).to(device)
    if args.ckpt is not None:
        model.load_state_dict(load_ckpt(args.ckpt, map_location=device)["model"])

    ds = EpochChunks(cfg.data.val_path, seq_len)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False, drop_last=True)
    pos_losses = loss_by_position(model, loader, device, args.batches)
    for idx in (0, len(pos_losses) // 4, len(pos_losses) // 2, len(pos_losses) - 1):
        print(f"pos={idx:4d} loss={pos_losses[idx].item():.4f}")


if __name__ == "__main__":
    main()
