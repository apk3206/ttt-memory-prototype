"""Post-G3 Starter Prototype: 4 GCTT inner-loop self-supervised loss functions."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def gctt_inner_loss(pred: torch.Tensor, target: torch.Tensor, kind: str = "mse") -> torch.Tensor:
    """Compute one of 4 GCTT inner-loop losses on (batch, heads, len, dim) representations."""
    if kind == "mse":
        return 0.5 * F.mse_loss(pred, target)
    if kind == "huber":
        return F.smooth_l1_loss(pred, target, beta=0.5)
    if kind == "cosine":
        return (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
    if kind == "contrastive":
        # InfoNCE across tokens in the mini-batch
        p = F.normalize(pred.reshape(-1, pred.size(-1)), dim=-1)
        t = F.normalize(target.reshape(-1, target.size(-1)), dim=-1)
        logits = (p @ t.transpose(-2, -1)) / 0.1
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)
    raise ValueError(f"Unknown GCTT loss kind {kind!r}; choose mse | huber | cosine | contrastive")


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 32, requires_grad=True)
    y = torch.randn(2, 4, 16, 32)
    for k in ("mse", "huber", "cosine", "contrastive"):
        loss = gctt_inner_loss(x, y, kind=k)
        loss.backward(retain_graph=True)
        print(f"GCTT loss={k:12s} value={loss.item():.4f} grad_norm={x.grad.norm().item():.4f}")
        x.grad.zero_()
