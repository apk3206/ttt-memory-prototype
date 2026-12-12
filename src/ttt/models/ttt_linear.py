"""Standard Vanilla TTT-Linear layer (MSE inner-loop reconstruction loss + SGD dual-form updates)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..utils.config import ModelConfig
from .positional_encoding import RotaryEmbedding


def _ln_fwd(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return gamma * (x - mu) / torch.sqrt(var + eps) + beta


def _ln_fused_l2_bwd(
    x: torch.Tensor, target: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Exact gradient of 0.5 * ||LN(x) - target||_2^2 with respect to x."""
    dim = x.shape[-1]
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    std = torch.sqrt(var + eps)
    x_hat = (x - mu) / std
    y = gamma * x_hat + beta
    grad_x_hat = (y - target) * gamma
    return (
        (1.0 / dim)
        * (
            dim * grad_x_hat
            - grad_x_hat.sum(dim=-1, keepdim=True)
            - x_hat * (grad_x_hat * x_hat).sum(dim=-1, keepdim=True)
        )
        / std
    )


class TTTLinearLayer(nn.Module):
    """Vanilla TTT-Linear: per-head linear fast weights updated by mini-batch SGD on MSE loss.

    Reference: Sun et al. (2024), 'Learning to (Learn at Test Time): RNNs with Expressive Hidden States'.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.hidden_size % cfg.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.mini_batch = cfg.ttt_mini_batch
        self.ttt_base_lr = cfg.ttt_base_lr

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.max_seq_len, cfg.rope_theta) if cfg.pos_encoding == "rope" else None

        # Inner-loop fast-weight initialization (shared across batch, adapted per sequence)
        self.W1 = nn.Parameter(torch.normal(0.0, 0.02, size=(self.heads, self.head_dim, self.head_dim)))
        self.b1 = nn.Parameter(torch.zeros(self.heads, 1, self.head_dim))
        self.ttt_norm_weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.ttt_norm_bias = nn.Parameter(torch.zeros(cfg.hidden_size))

        # Learnable per-token, per-head inner SGD learning rate
        self.learnable_ttt_lr = nn.Linear(cfg.hidden_size, self.heads, bias=True)
        token_idx = 1.0 / torch.arange(1, self.mini_batch + 1, dtype=torch.float32)
        self.register_buffer("token_idx", token_idx, persistent=False)
        self.learnable_token_idx = nn.Parameter(torch.zeros(self.mini_batch))

        # Optional post-G1 Gensim selective-write ablation (disabled for Vanilla TTT-Linear)
        self.selective = cfg.ttt_selective
        if self.selective:
            self.importance = nn.Linear(cfg.hidden_size, 1, bias=True)
            nn.init.zeros_(self.importance.weight)
            nn.init.zeros_(self.importance.bias)
            self.keep_logit = nn.Parameter(torch.full((self.heads,), 3.0))
            self.register_buffer("keep_prior", torch.ones(cfg.vocab_size), persistent=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def inner_mse_loss(self, xk: torch.Tensor, xv: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute inner-loop MSE reconstruction loss 0.5 * mean((LN(xk @ w + b) - (xv - xk))^2)."""
        gamma = self.ttt_norm_weight.view(self.heads, 1, self.head_dim)
        beta = self.ttt_norm_bias.view(self.heads, 1, self.head_dim)
        pred = _ln_fwd(xk @ w + b, gamma, beta)
        target = xv - xk
        return 0.5 * F.mse_loss(pred, target)

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, length, width = x.shape
        scores = None
        if self.selective:
            scores = self.importance(x).squeeze(-1)
            if token_ids is not None:
                prior = self.keep_prior[token_ids.clamp(min=0, max=self.keep_prior.numel() - 1)]
                scores = scores + prior.clamp_min(0.05).log().to(scores.dtype)
        pad = (self.mini_batch - length % self.mini_batch) % self.mini_batch
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
            if scores is not None:
                scores = F.pad(scores, (0, pad), value=torch.finfo(scores.dtype).min)
        chunks = x.shape[1] // self.mini_batch

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        if self.rope is not None:
            q, k = self.rope(q, k)

        # Inner SGD step size: eta = token_scale * (base_lr * sigmoid(gate) / head_dim)
        gate = torch.sigmoid(self.learnable_ttt_lr(x)).transpose(1, 2)
        ttt_lr_eta = (self.ttt_base_lr * gate / self.head_dim).unsqueeze(-2)
        token_scale = (self.token_idx + self.learnable_token_idx).clamp_min(0.0).view(1, 1, self.mini_batch, 1)
        gamma = self.ttt_norm_weight.view(self.heads, 1, self.head_dim)
        beta = self.ttt_norm_bias.view(self.heads, 1, self.head_dim)

        w = self.W1.unsqueeze(0).expand(batch, -1, -1, -1)
        b = self.b1.unsqueeze(0).expand(batch, -1, -1, -1)
        outputs = []

        for i in range(chunks):
            sl = slice(i * self.mini_batch, (i + 1) * self.mini_batch)
            xq = q[:, :, sl]
            xk = k[:, :, sl]
            xv = v[:, :, sl]
            if self.selective:
                keep = torch.sigmoid(self.keep_logit).to(dtype=w.dtype).view(1, self.heads, 1, 1)
                w = keep * w + (1.0 - keep) * self.W1.unsqueeze(0)
                b = keep * b + (1.0 - keep) * self.b1.unsqueeze(0)
            eta = token_scale * ttt_lr_eta[:, :, :, sl]

            # Inner-loop forward & MSE gradient wrt z1 = xk @ w + b
            z1 = xk @ w + b
            target = xv - xk
            grad_z = _ln_fused_l2_bwd(z1, target, gamma, beta)
            if self.selective and scores is not None:
                write = torch.softmax(scores[:, sl].float(), dim=-1).to(grad_z.dtype)
                grad_z = grad_z * (write * self.mini_batch)[:, None, :, None]

            # Dual-form parallel output within the mini-batch
            attn = torch.tril(xq @ xk.transpose(-2, -1))
            b_bar = b - torch.tril(eta) @ grad_z
            z_bar = xq @ w - (eta * attn) @ grad_z + b_bar

            # Outer-chunk SGD update of fast weights (w, b) for the next mini-batch
            last_eta = eta[:, :, -1, :, None]
            w = w - (last_eta * xk).transpose(-1, -2) @ grad_z
            b = b - torch.sum(last_eta * grad_z, dim=-2, keepdim=True)

            z_bar = _ln_fwd(z_bar, gamma, beta)
            outputs.append(xq + z_bar)

        y = torch.cat(outputs, dim=2)[:, :, :length]
        y = y.transpose(1, 2).reshape(batch, length, width)
        out = self.o_proj(y)
        if return_state:
            return out, (w, b)
        return out
