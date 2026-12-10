import unittest
from pathlib import Path

import torch

from src.ttt.models.attention_baseline import build_model
from src.ttt.models.ttt_linear import TTTLinearLayer, _ln_fused_l2_bwd
from src.ttt.utils.config import ModelConfig, load_config


class TestVanillaTTTLinear(unittest.TestCase):
    def _small_cfg(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_heads=4,
            max_seq_len=64,
            dropout=0.0,
            mixer="ttt_linear",
            ttt_mini_batch=8,
            ttt_base_lr=1.0,
        )

    def test_fast_weights_update_and_inner_mse_decreases(self):
        torch.manual_seed(0)
        cfg = self._small_cfg()
        layer = TTTLinearLayer(cfg)
        layer.eval()
        x = torch.randn(1, 8, cfg.hidden_size)

        with torch.no_grad():
            _, (w_after, b_after) = layer(x, return_state=True)
            self.assertFalse(torch.allclose(w_after[0], layer.W1))
            self.assertFalse(torch.allclose(b_after[0], layer.b1))

            # Verify inner-loop SGD step reduces MSE reconstruction loss on the same chunk
            xk = layer._split_heads(layer.k_proj(x))
            xv = layer._split_heads(layer.v_proj(x))
            if layer.rope is not None:
                _, xk = layer.rope(xk, xk)
            w0 = layer.W1.unsqueeze(0)
            b0 = layer.b1.unsqueeze(0)
            loss_before = layer.inner_mse_loss(xk, xv, w0, b0)

            gamma = layer.ttt_norm_weight.view(layer.heads, 1, layer.head_dim)
            beta = layer.ttt_norm_bias.view(layer.heads, 1, layer.head_dim)
            grad_z = _ln_fused_l2_bwd(xk @ w0 + b0, xv - xk, gamma, beta)
            eta = 0.05
            w1 = w0 - eta * xk.transpose(-1, -2) @ grad_z
            b1 = b0 - eta * grad_z.sum(dim=-2, keepdim=True)
            loss_after = layer.inner_mse_loss(xk, xv, w1, b1)
            self.assertLess(loss_after.item(), loss_before.item())

    def test_outer_backward_no_nan(self):
        torch.manual_seed(1)
        model = build_model(self._small_cfg())
        tokens = torch.randint(0, 64, (2, 24))
        loss = model.loss(tokens)
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing grad for {name}")
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")

    def test_overfit_single_batch(self):
        torch.manual_seed(2)
        model = build_model(self._small_cfg())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        tokens = torch.randint(0, 64, (2, 16))
        initial_loss = model.loss(tokens).item()
        for _ in range(80):
            opt.zero_grad()
            loss = model.loss(tokens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        final_loss = model.loss(tokens).item()
        self.assertLess(final_loss, initial_loss * 0.20)

    def test_ttt_linear_matches_baseline_param_count(self):
        attn_path = Path("configs/baseline_attn.yaml")
        ttt_path = Path("configs/ttt_linear.yaml")
        if attn_path.exists() and ttt_path.exists():
            attn_params = build_model(load_config(attn_path).model).param_count()
            ttt_params = build_model(load_config(ttt_path).model).param_count()
            rel_diff = abs(ttt_params - attn_params) / attn_params
            self.assertLess(rel_diff, 0.05)


if __name__ == "__main__":
    unittest.main()
