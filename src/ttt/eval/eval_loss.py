"""Deterministic causal language modeling evaluation (val loss, PPL, entropy, collapse check)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..data.dataset import EpochChunks
from ..models.attention_baseline import build_model
from ..training.checkpointing import load_ckpt
from ..utils.config import load_config
from ..utils.seed import set_seed


@torch.no_grad()
def batch_report(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    vocab = logits.size(-1)
    loss = F.cross_entropy(logits.float(), targets)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1).mean().item()
    pred = logits.argmax(dim=-1)
    unique = int(pred.unique().numel())
    top1_mass = probs.max(dim=-1).values.mean().item()
    token_match = (pred == targets).float().mean().item()
    collapsed = entropy < 1.2 and (top1_mass > 0.9 or token_match > 0.85)
    return {
        "loss": float(loss.item()),
        "ppl": float(math.exp(min(loss.item(), 20.0))),
        "entropy": float(entropy),
        "unique_preds": unique,
        "unique_frac": unique / vocab,
        "top1_mass": float(top1_mass),
        "token_match": float(token_match),
        "collapsed": float(collapsed),
    }


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, batches: int) -> dict[str, float]:
    was_training = model.training
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for i, batch in enumerate(loader):
        if i >= batches:
            break
        batch = batch.to(device)
        logits = model(batch)[:, :-1].reshape(-1, model.cfg.vocab_size)
        targets = batch[:, 1:].reshape(-1)
        report = batch_report(logits, targets)
        for key, value in report.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1
    if was_training:
        model.train()
    if count == 0:
        raise RuntimeError("evaluate() received no batches")
    out = {key: value / count for key, value in totals.items()}
    # Perplexity is the exponential of aggregate mean NLL, not mean batch PPL.
    out["ppl"] = float(math.exp(min(out["loss"], 20.0)))
    out["collapsed"] = 1.0 if out["collapsed"] >= 0.5 else 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model = build_model(cfg.model).to(device)
    blob = load_ckpt(args.ckpt, map_location=device)
    model.load_state_dict(blob["model"])

    val_set = EpochChunks(cfg.data.val_path, cfg.train.seq_len)
    val_loader = DataLoader(val_set, batch_size=cfg.train.batch_size, shuffle=False, drop_last=True)
    report = evaluate(model, val_loader, device, args.batches)
    print(
        f"val_loss={report['loss']:.4f} val_ppl={report['ppl']:.2f} "
        f"entropy={report['entropy']:.3f} token_match={report['token_match']:.3f} "
        f"collapsed={int(report['collapsed'])}"
    )


if __name__ == "__main__":
    main()
