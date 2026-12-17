"""Standard Vanilla TTT-Linear layer with explicit persistent fast-weight state support."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..utils.config import ModelConfig
from .positional_encoding import RotaryEmbedding

TTTState = tuple[torch.Tensor, torch.Tensor]


def _ln_fwd(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return gamma * (x - mu) / torch.sqrt(var + eps) + beta


def _ln_fused_l2_bwd(
    x: torch.Tensor, target: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Exact gradient of 0.5 * ||LN(x) - target||_2^2 with respect to x (computed in float32)."""
    x_f = x.float()
    target_f = target.float()
    gamma_f = gamma.float()
    beta_f = beta.float()
    dim = x_f.shape[-1]
    mu = x_f.mean(dim=-1, keepdim=True)
    var = x_f.var(dim=-1, keepdim=True, unbiased=False)
    std = torch.sqrt(var + eps)
    x_hat = (x_f - mu) / std
    y = gamma_f * x_hat + beta_f
    grad_x_hat = (y - target_f) * gamma_f
    grad = (
        (1.0 / dim)
        * (
            dim * grad_x_hat
            - grad_x_hat.sum(dim=-1, keepdim=True)
            - x_hat * (grad_x_hat * x_hat).sum(dim=-1, keepdim=True)
        )
        / std
    )
    return grad.to(x.dtype)


class TTTLinearLayer(nn.Module):
    """Vanilla TTT-Linear: per-head linear fast weights updated by mini-batch SGD on MSE loss.

    Supports explicit persistent state=(W, b) across sequential windows, per-batch resets
    at document boundaries, truncated-BPTT detachment, and update_memory=False ablations.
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

        self.W1 = nn.Parameter(torch.normal(0.0, 0.02, size=(self.heads, self.head_dim, self.head_dim)))
        self.b1 = nn.Parameter(torch.zeros(self.heads, 1, self.head_dim))
        self.ttt_norm_weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.ttt_norm_bias = nn.Parameter(torch.zeros(cfg.hidden_size))

        self.learnable_ttt_lr = nn.Linear(cfg.hidden_size, self.heads, bias=True)
        token_idx = 1.0 / torch.arange(1, self.mini_batch + 1, dtype=torch.float32)
        self.register_buffer("token_idx", token_idx, persistent=False)
        self.learnable_token_idx = nn.Parameter(torch.zeros(self.mini_batch))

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

    def init_state(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> TTTState:
        """Create fresh per-batch fast weights (w, b) initialized from (W1, b1)."""
        target_device = device or self.W1.device
        target_dtype = dtype or self.W1.dtype
        w = self.W1.to(device=target_device, dtype=target_dtype).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        b = self.b1.to(device=target_device, dtype=target_dtype).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        return w, b

    @staticmethod
    def detach_state(state: TTTState | None) -> TTTState | None:
        if state is None:
            return None
        return state[0].detach(), state[1].detach()

    def reset_state(self, state: TTTState | None, reset_mask: torch.Tensor | None = None) -> TTTState | None:
        """Reset fast weights for all batch elements (reset_mask=None) or selected True rows."""
        if state is None:
            return None
        w, b = state
        if reset_mask is None:
            return self.init_state(w.shape[0], device=w.device, dtype=w.dtype)
        mask = reset_mask.to(device=w.device, dtype=torch.bool).view(-1, 1, 1, 1)
        w0 = self.W1.to(device=w.device, dtype=w.dtype).unsqueeze(0).expand_as(w)
        b0 = self.b1.to(device=b.device, dtype=b.dtype).unsqueeze(0).expand_as(b)
        return torch.where(mask, w0, w), torch.where(mask, b0, b)

    def inner_mse_loss(self, xk: torch.Tensor, xv: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute inner-loop MSE reconstruction loss 0.5 * mean((LN(xk @ w + b) - (xv - xk))^2)."""
        gamma = self.ttt_norm_weight.view(self.heads, 1, self.head_dim)
        beta = self.ttt_norm_bias.view(self.heads, 1, self.head_dim)
        pred = _ln_fwd((xk @ w + b).float(), gamma.float(), beta.float())
        target = (xv - xk).float()
        return 0.5 * F.mse_loss(pred, target)

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        state: TTTState | None = None,
        return_state: bool = False,
        pos_offset: int = 0,
        update_memory: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, TTTState]:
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
            # Slice RoPE over [pos_offset, pos_offset + padded_len) safely by clamping if padded
            end = pos_offset + x.shape[1]
            if end <= self.rope.cos.shape[0]:
                q, k = self.rope(q, k, pos_offset=pos_offset)
            else:
                q_real, k_real = self.rope(q[:, :, :length], k[:, :, :length], pos_offset=pos_offset)
                q = torch.cat([q_real, q[:, :, length:]], dim=2)
                k = torch.cat([k_real, k[:, :, length:]], dim=2)

        gate = torch.sigmoid(self.learnable_ttt_lr(x)).transpose(1, 2)
        ttt_lr_eta = (self.ttt_base_lr * gate / self.head_dim).unsqueeze(-2)
        token_scale = (self.token_idx + self.learnable_token_idx).clamp_min(0.0).view(1, 1, self.mini_batch, 1)
        gamma = self.ttt_norm_weight.view(self.heads, 1, self.head_dim)
        beta = self.ttt_norm_bias.view(self.heads, 1, self.head_dim)

        if state is None:
            w = self.W1.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(batch, -1, -1, -1)
            b = self.b1.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(batch, -1, -1, -1)
        else:
            w = state[0].to(device=x.device, dtype=x.dtype)
            b = state[1].to(device=x.device, dtype=x.dtype)
            if w.shape[0] != batch:
                raise ValueError(f"State batch size {w.shape[0]} != input batch size {batch}")

        outputs = []
        for i in range(chunks):
            sl = slice(i * self.mini_batch, (i + 1) * self.mini_batch)
            xq = q[:, :, sl]
            xk = k[:, :, sl]
            xv = v[:, :, sl]

            if not update_memory:
                z_bar = _ln_fwd((xq @ w + b).float(), gamma.float(), beta.float()).to(x.dtype)
                outputs.append(xq + z_bar)
                continue

            if self.selective:
                keep = torch.sigmoid(self.keep_logit).to(dtype=w.dtype).view(1, self.heads, 1, 1)
                w = keep * w + (1.0 - keep) * self.W1.to(dtype=w.dtype).unsqueeze(0)
                b = keep * b + (1.0 - keep) * self.b1.to(dtype=b.dtype).unsqueeze(0)

            eta = token_scale * ttt_lr_eta[:, :, :, sl]
            z1 = xk @ w + b
            target = xv - xk
            grad_z = _ln_fused_l2_bwd(z1, target, gamma, beta)
            if self.selective and scores is not None:
                # Each write depends only on its own token. Normalizing across
                # the chunk would expose future scores to earlier predictions.
                write = (2.0 * torch.sigmoid(scores[:, sl].float())).to(grad_z.dtype)
                grad_z = grad_z * write[:, None, :, None]

            attn = torch.tril(xq @ xk.transpose(-2, -1))
            b_bar = b - torch.tril(eta.to(grad_z.dtype)) @ grad_z
            z_bar = xq @ w - (eta.to(grad_z.dtype) * attn) @ grad_z + b_bar

            # Update fast weights using only real (unpadded) tokens on the final chunk
            real_len = min(self.mini_batch, max(length - i * self.mini_batch, 0))
            if real_len > 0:
                xk_r = xk[:, :, :real_len]
                gz_r = grad_z[:, :, :real_len]
                last_eta = eta[:, :, real_len - 1, :real_len, None].to(gz_r.dtype)
                w = w - (last_eta * xk_r).transpose(-1, -2) @ gz_r
                b = b - torch.sum(last_eta * gz_r, dim=-2, keepdim=True)

            z_bar = _ln_fwd(z_bar.float(), gamma.float(), beta.float()).to(x.dtype)
            outputs.append(xq + z_bar)

        y = torch.cat(outputs, dim=2)[:, :, :length]
        y = y.transpose(1, 2).reshape(batch, length, width)
        out = self.o_proj(y)
        if return_state:
            return out, (w, b)
        return out
