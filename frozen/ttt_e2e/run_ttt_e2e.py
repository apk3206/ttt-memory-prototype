"""Post-G3 Starter Prototype: TTT-E2E meta-learned outer initialization via bi-level adaptation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.nn import functional as F

from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig


def meta_adapt_loss(
    model: torch.nn.Module,
    support_ids: torch.Tensor,
    query_ids: torch.Tensor,
    inner_lr: float = 1e-2,
    inner_steps: int = 1,
) -> torch.Tensor:
    """Adapt model parameters on support_ids (inner loop) and evaluate on query_ids (outer loss)."""
    params = dict(model.named_parameters())
    adapted = {name: p for name, p in params.items()}

    for _ in range(inner_steps):
        logits = torch.func.functional_call(model, adapted, (support_ids,))
        inner_loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            support_ids[:, 1:].reshape(-1),
        )
        grads = torch.autograd.grad(inner_loss, tuple(adapted.values()), create_graph=True, allow_unused=True)
        adapted = {
            name: (p - inner_lr * g if g is not None else p)
            for (name, p), g in zip(adapted.items(), grads)
        }

    query_logits = torch.func.functional_call(model, adapted, (query_ids,))
    return F.cross_entropy(
        query_logits[:, :-1].float().reshape(-1, query_logits.size(-1)),
        query_ids[:, 1:].reshape(-1),
    )


def main() -> None:
    cfg = ModelConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_layers=2, num_heads=4, mixer="ttt_linear", ttt_mini_batch=8)
    model = build_model(cfg)
    tokens = torch.randint(0, 128, (2, 32))
    loss = meta_adapt_loss(model, tokens[:, :16], tokens[:, 15:])
    loss.backward()
    print(f"TTT-E2E meta_adapt_loss={loss.item():.4f} (outer backward OK)")


if __name__ == "__main__":
    main()
