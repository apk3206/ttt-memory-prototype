import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.ttt.data.gensim_prior import build_gensim_keep_prior
from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig, load_config


class TestGensimAblation(unittest.TestCase):
    def test_selective_ttt_forward_backward(self):
        cfg = ModelConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_heads=4,
            max_seq_len=32,
            dropout=0.0,
            mixer="ttt_linear",
            ttt_mini_batch=8,
            ttt_selective=True,
        )
        model = build_model(cfg)
        tokens = torch.randint(0, 64, (2, 16))
        loss = model.loss(tokens)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.blocks[0].mixer.keep_logit.grad)

    def test_gensim_prior_builder_if_installed(self):
        try:
            import gensim  # noqa: F401
        except ImportError:
            self.skipTest("gensim not installed")
        tok_path = Path("prototype/data/tokenizer/tokenizer.json")
        if not tok_path.is_file():
            self.skipTest("local tokenizer.json not present")
        tokens = np.random.default_rng(0).integers(0, 8000, size=20_000, dtype=np.uint16)
        prior = build_gensim_keep_prior(tokens, tok_path, sample_tokens=20_000, epochs=2)
        self.assertEqual(prior.shape, (8000,))
        self.assertTrue(np.all((prior >= 0.2) & (prior <= 1.0)))

    def test_gensim_config_loads(self):
        cfg_path = Path("configs/ttt_linear_gensim.yaml")
        if cfg_path.exists():
            cfg = load_config(cfg_path)
            self.assertTrue(cfg.model.ttt_selective)


if __name__ == "__main__":
    unittest.main()
