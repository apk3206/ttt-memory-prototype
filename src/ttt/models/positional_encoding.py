"""Shared positional encodings: Sinusoidal (sin/cos) and Rotary (RoPE) with offset support."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """Standard Vaswani et al. additive sin/cos positional encoding."""

    def __init__(self, dim: int, max_seq_len: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("SinusoidalPositionalEncoding requires even dim")
        position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_seq_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        """Add positional encoding to (batch, seq_len, dim) embeddings starting at pos_offset."""
        length = x.shape[1]
        end = pos_offset + length
        if pos_offset < 0 or end > self.pe.shape[0]:
            raise ValueError(f"Position range [{pos_offset}, {end}) exceeds max_seq_len={self.pe.shape[0]}")
        return x + self.pe[pos_offset:end].to(device=x.device, dtype=x.dtype).unsqueeze(0)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) applied to (batch, heads, seq_len, head_dim) Q/K."""

    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("RotaryEmbedding requires even head_dim")
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        length = q.shape[-2]
        end = pos_offset + length
        if pos_offset < 0 or end > self.cos.shape[0]:
            raise ValueError(f"Position range [{pos_offset}, {end}) exceeds max_seq_len={self.cos.shape[0]}")
        cos = self.cos[pos_offset:end].to(device=q.device, dtype=q.dtype)[None, None]
        sin = self.sin[pos_offset:end].to(device=q.device, dtype=q.dtype)[None, None]

        def rotate(t: torch.Tensor) -> torch.Tensor:
            t1, t2 = t[..., ::2], t[..., 1::2]
            return torch.stack((t1 * cos - t2 * sin, t1 * sin + t2 * cos), dim=-1).flatten(-2)

        return rotate(q), rotate(k)
