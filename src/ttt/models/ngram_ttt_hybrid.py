"""Phase 2 (Week 4): n-gram + Vanilla TTT-Linear hybrid via gated logit interpolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..utils.config import ModelConfig


class NgramTTTHybrid(nn.Module):
    """Combines a CausalLM (TTT-Linear) backbone with a static bigram log-prob table via a learned token gate."""

    def __init__(self, cfg: ModelConfig, backbone: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone
        # Learned scalar gate per token: initialized negative so training starts near pure TTT-Linear
        self.mix_gate = nn.Linear(cfg.hidden_size, 1, bias=True)
        nn.init.zeros_(self.mix_gate.weight)
        nn.init.constant_(self.mix_gate.bias, -2.0)

        table = self._load_or_init_table(cfg)
        self.register_buffer("ngram_log_probs", table, persistent=False)

    @staticmethod
    def _load_or_init_table(cfg: ModelConfig) -> torch.Tensor:
        path = Path(cfg.ngram_table_path) if cfg.ngram_table_path else None
        if path is not None and path.is_file():
            arr = np.load(path)
            if arr.shape != (cfg.vocab_size, cfg.vocab_size):
                raise ValueError(f"n-gram table shape {arr.shape} != ({cfg.vocab_size}, {cfg.vocab_size})")
            return torch.from_numpy(arr)
        # Uniform fallback for unit tests / uninitialized runs
        uniform = torch.full((cfg.vocab_size, cfg.vocab_size), -float(np.log(cfg.vocab_size)), dtype=torch.float16)
        return uniform

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.backbone.embed(input_ids)
        if self.backbone.pos_enc is not None:
            x = self.backbone.pos_enc(x)
        for block in self.backbone.blocks:
            x = block(x)
        hidden = self.backbone.norm(x)
        ttt_logits = self.backbone.lm_head(hidden)

        # Bigram prior predicts token[t+1] from token[t], so it aligns directly with logits[:, t]
        ngram_logits = self.ngram_log_probs[input_ids.clamp(0, self.cfg.vocab_size - 1)].to(ttt_logits.dtype)
        gate = torch.sigmoid(self.mix_gate(hidden))
        return (1.0 - gate) * ttt_logits + gate * ngram_logits

    def loss(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits = self(input_ids)
        return F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            input_ids[:, 1:].reshape(-1),
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
