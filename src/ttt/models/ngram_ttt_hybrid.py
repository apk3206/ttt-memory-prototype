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
        return torch.full((cfg.vocab_size, cfg.vocab_size), -float(np.log(cfg.vocab_size)), dtype=torch.float16)

    def init_state(self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        return self.backbone.init_state(batch_size, device=device, dtype=dtype)

    def detach_state(self, state):
        return self.backbone.detach_state(state)

    def reset_state(self, state, reset_mask: torch.Tensor | None = None):
        return self.backbone.reset_state(state, reset_mask=reset_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        state=None,
        return_state: bool = False,
        pos_offset: int = 0,
        update_memory: bool = True,
    ):
        x = self.backbone.embed(input_ids)
        if self.backbone.pos_enc is not None:
            x = self.backbone.pos_enc(x, pos_offset=pos_offset)
        next_states = []
        for idx, block in enumerate(self.backbone.blocks):
            layer_state = state[idx] if state is not None else None
            out = block(
                x,
                token_ids=input_ids,
                state=layer_state,
                return_state=return_state,
                pos_offset=pos_offset,
                update_memory=update_memory,
            )
            if return_state:
                x, next_layer_state = out
                next_states.append(next_layer_state)
            else:
                x = out
        hidden = self.backbone.norm(x)
        ttt_logits = self.backbone.lm_head(hidden)
        ngram_logits = self.ngram_log_probs[input_ids.clamp(0, self.cfg.vocab_size - 1)].to(ttt_logits.dtype)
        gate = torch.sigmoid(self.mix_gate(hidden))
        logits = (1.0 - gate) * ttt_logits + gate * ngram_logits
        if return_state:
            return logits, next_states
        return logits

    def loss(
        self,
        input_ids: torch.Tensor,
        state=None,
        return_state: bool = False,
        pos_offset: int = 0,
        update_memory: bool = True,
    ):
        out = self(
            input_ids,
            state=state,
            return_state=return_state,
            pos_offset=pos_offset,
            update_memory=update_memory,
        )
        if return_state:
            logits, next_state = out
        else:
            logits, next_state = out, None
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            input_ids[:, 1:].reshape(-1),
        )
        if return_state:
            return loss, next_state
        return loss

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
