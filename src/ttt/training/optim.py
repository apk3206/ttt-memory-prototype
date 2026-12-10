"""Optimizer builder with decoupled weight decay on 2D+ weight matrices only."""

from __future__ import annotations

from torch.optim import Adam, AdamW


def build_optimizer(
    model,
    name: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
):
    decay, no_decay = [], []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param_name.endswith("bias") or "norm" in param_name.lower() or param.ndim == 1:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kind = name.lower()
    if kind == "adamw":
        return AdamW(groups, lr=lr, betas=betas, eps=eps)
    if kind == "adam":
        return Adam(groups, lr=lr, betas=betas, eps=eps)
    raise ValueError(f"Unknown optimizer {name!r}; expected 'adamw' or 'adam'")
