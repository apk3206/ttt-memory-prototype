import unittest
from pathlib import Path

import torch

from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig, load_config


class TestAttentionBaseline(unittest.TestCase):
    def test_causal_masking_and_backward(self):
        cfg = ModelConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=2, num_heads=4, max_seq_len=32, mixer="attn"
        )
        model = build_model(cfg)
        model.eval()
        tokens = torch.randint(0, 64, (2, 12))
        logits1 = model(tokens)
        tokens_modified = tokens.clone()
        tokens_modified[:, -1] = (tokens_modified[:, -1] + 1) % 64
        logits2 = model(tokens_modified)
        self.assertTrue(torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-5))

        model.train()
        loss = model.loss(tokens)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_baseline_config_30m_params(self):
        cfg_path = Path("configs/baseline_attn.yaml")
        if cfg_path.exists():
            cfg = load_config(cfg_path)
            model = build_model(cfg.model)
            self.assertGreaterEqual(model.param_count(), 30_000_000)


if __name__ == "__main__":
    unittest.main()
