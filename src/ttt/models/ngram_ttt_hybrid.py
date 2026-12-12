"""Phase 2/3: n-gram + Vanilla TTT-Linear hybrid with persistent state and persistent checkpoint table."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.ngram_builder import compute_array_sha256, load_ngram_table
from ..utils.config import ModelConfig


class NgramTTTHybrid(nn.Module):
    """Combines a persistent-state CausalLM (TTT-Linear) backbone with a persistent bigram table."""

    def __init__(self, cfg: ModelConfig, backbone: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone
        self.mix_gate = nn.Linear(cfg.hidden_size, 1, bias=True)
        nn.init.zeros_(self.mix_gate.weight)
        nn.init.constant_(self.mix_gate.bias, -2.0)

        table, metadata = self._load_table_strict(cfg)
        self.ngram_metadata: dict[str, Any] = metadata
        self.register_buffer("ngram_log_probs", table, persistent=True)

    @staticmethod
    def _load_table_strict(cfg: ModelConfig) -> tuple[torch.Tensor, dict[str, Any]]:
        path = Path(cfg.ngram_table_path) if cfg.ngram_table_path else None
        if path is not None and path.is_file():
            arr, manifest = load_ngram_table(
                path,
                expected_vocab_size=cfg.vocab_size,
                expected_tokenizer_hash=cfg.tokenizer_hash,
                require_manifest=True,
            )
            return torch.from_numpy(arr), manifest

        if cfg.allow_uniform_ngram_fallback:
            warnings.warn(
                f"n-gram table missing ({path}); using explicit uniform fallback as configured.",
                RuntimeWarning,
                stacklevel=2,
            )
            uniform = torch.full((cfg.vocab_size, cfg.vocab_size), -float(np.log(cfg.vocab_size)), dtype=torch.float16)
            meta = {
                "format_version": "1.0",
                "order": cfg.ngram_order,
                "vocab_size": cfg.vocab_size,
                "smoothing": cfg.ngram_smoothing,
                "backoff": cfg.ngram_backoff,
                "tokenizer_hash": cfg.tokenizer_hash,
                "sha256": compute_array_sha256(uniform.numpy()),
                "fallback": "uniform",
            }
            return uniform, meta

        raise FileNotFoundError(
            f"n-gram table missing or unset (ngram_table_path={cfg.ngram_table_path!r}). "
            "Refusing to silently fall back to a uniform distribution; build the table with "
            "src.ttt.data.ngram_builder or set allow_uniform_ngram_fallback=True explicitly."
        )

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
