"""Shared Transformer backbone, CausalAttention baseline, and persistent-state CausalLM."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..utils.config import ModelConfig
from .positional_encoding import RotaryEmbedding, SinusoidalPositionalEncoding
from .ttt_linear import TTTLinearLayer, TTTState


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class CausalAttention(nn.Module):
    """Multi-head causal self-attention baseline."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.hidden_size % cfg.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.qkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.out = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.max_seq_len, cfg.rope_theta) if cfg.pos_encoding == "rope" else None
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, length, self.heads, self.head_dim)
        q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
        if self.rope is not None:
            q, k = self.rope(q, k, pos_offset=pos_offset)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(batch, length, width))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w3 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.mixer == "attn":
            self.mixer: nn.Module = CausalAttention(cfg)
        elif cfg.mixer == "ttt_linear":
            self.mixer = TTTLinearLayer(cfg)
        else:
            raise ValueError(f"Unsupported mixer {cfg.mixer!r} (use 'attn' or 'ttt_linear')")
        self.norm2 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        state: TTTState | None = None,
        return_state: bool = False,
        pos_offset: int = 0,
        update_memory: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, TTTState | None]:
        next_state: TTTState | None = None
        if isinstance(self.mixer, TTTLinearLayer):
            mixed = self.mixer(
                self.norm1(x),
                token_ids=token_ids,
                state=state,
                return_state=return_state,
                pos_offset=pos_offset,
                update_memory=update_memory,
            )
            if return_state:
                m_out, next_state = mixed
            else:
                m_out = mixed
        else:
            m_out = self.mixer(self.norm1(x), pos_offset=pos_offset)
        x = x + self.drop(m_out)
        x = x + self.drop(self.mlp(self.norm2(x)))
        if return_state:
            return x, next_state
        return x


class CausalLM(nn.Module):
    """Unified Causal Language Model supporting Attention baseline and persistent-state TTT-Linear."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.pos_enc = (
            SinusoidalPositionalEncoding(cfg.hidden_size, cfg.max_seq_len)
            if cfg.pos_encoding == "sincos"
            else None
        )
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.apply(self._init_weights)
        if cfg.keep_prior_path and Path(cfg.keep_prior_path).is_file():
            self.load_keep_prior(cfg.keep_prior_path)

    def load_keep_prior(self, path: str | Path) -> None:
        import numpy as np

        prior = torch.from_numpy(np.load(path)).float()
        for block in self.blocks:
            if hasattr(block.mixer, "keep_prior"):
                block.mixer.keep_prior.copy_(prior.to(block.mixer.keep_prior.device))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def init_state(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> list[TTTState | None]:
        return [
            block.mixer.init_state(batch_size, device=device, dtype=dtype)
            if isinstance(block.mixer, TTTLinearLayer)
            else None
            for block in self.blocks
        ]

    def detach_state(self, state: list[TTTState | None] | None) -> list[TTTState | None] | None:
        if state is None:
            return None
        return [
            TTTLinearLayer.detach_state(s) if s is not None else None
            for s in state
        ]

    def reset_state(
        self, state: list[TTTState | None] | None, reset_mask: torch.Tensor | None = None
    ) -> list[TTTState | None] | None:
        if state is None:
            return None
        return [
            block.mixer.reset_state(s, reset_mask=reset_mask)
            if isinstance(block.mixer, TTTLinearLayer) and s is not None
            else None
            for block, s in zip(self.blocks, state)
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        state: list[TTTState | None] | None = None,
        return_state: bool = False,
        pos_offset: int = 0,
        update_memory: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, list[TTTState | None]]:
        x = self.embed(input_ids)
        if self.pos_enc is not None:
            x = self.pos_enc(x, pos_offset=pos_offset)
        next_states: list[TTTState | None] = []
        for idx, block in enumerate(self.blocks):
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
        logits = self.lm_head(self.norm(x))
        if return_state:
            return logits, next_states
        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        use_state: bool = True,
    ) -> tuple[torch.Tensor, list[TTTState | None] | None]:
        """Greedy autoregressive generation carrying TTT state between tokens when use_state=True."""
        was_training = self.training
        self.eval()
        generated = prompt_ids
        state = None
        if use_state and any(isinstance(b.mixer, TTTLinearLayer) for b in self.blocks):
            logits, state = self(prompt_ids, state=None, return_state=True, pos_offset=0)
            next_tok = logits[:, -1:].argmax(dim=-1)
            generated = torch.cat([generated, next_tok], dim=1)
            for step in range(1, max_new_tokens):
                pos = prompt_ids.shape[1] + step - 1
                logits, state = self(next_tok, state=state, return_state=True, pos_offset=pos)
                next_tok = logits[:, -1:].argmax(dim=-1)
                generated = torch.cat([generated, next_tok], dim=1)
        else:
            for _ in range(max_new_tokens):
                ctx = generated[:, -self.cfg.max_seq_len :]
                logits = self(ctx)
                next_tok = logits[:, -1:].argmax(dim=-1)
                generated = torch.cat([generated, next_tok], dim=1)
        if was_training:
            self.train()
        return generated, state

    def loss(
        self,
        input_ids: torch.Tensor,
        state: list[TTTState | None] | None = None,
        return_state: bool = False,
        pos_offset: int = 0,
        update_memory: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, list[TTTState | None]]:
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


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.mixer == "ngram_ttt_hybrid":
        from dataclasses import replace
        from .ngram_ttt_hybrid import NgramTTTHybrid

        backbone_cfg = replace(cfg, mixer="ttt_linear")
        return NgramTTTHybrid(cfg, CausalLM(backbone_cfg))
    return CausalLM(cfg)
