import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.ttt.data.ngram_builder import build_bigram_log_probs, ngram_only_loss, save_ngram_table
from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig, load_config


class TestNgramHybrid(unittest.TestCase):
    def test_bigram_builder_and_sanity_floor(self):
        rng = np.random.default_rng(42)
        # Skewed pattern (0 -> 1 -> 2 -> 0...) so bigram loss beats uniform ln(32)
        seq = np.array([i % 32 for i in range(4000)], dtype=np.uint16)
        seq[::7] = rng.integers(0, 32, size=len(seq[::7]), dtype=np.uint16)
        table = build_bigram_log_probs(seq, vocab_size=32, smoothing=0.1)
        self.assertEqual(table.shape, (32, 32))
        row_sums = np.exp(table.astype(np.float32)).sum(axis=-1)
        self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-2))

        floor = ngram_only_loss(table, seq[:500])
        self.assertLess(floor["loss"], math.log(32))

    def test_hybrid_forward_backward_and_gate_grad(self):
        with tempfile.TemporaryDirectory() as tmp:
            seq = np.arange(512, dtype=np.uint16) % 64
            table_path = save_ngram_table(Path(tmp) / "bigram.npy", build_bigram_log_probs(seq, vocab_size=64))
            cfg = ModelConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_layers=2,
                num_heads=4,
                max_seq_len=32,
                dropout=0.0,
                mixer="ngram_ttt_hybrid",
                ttt_mini_batch=8,
                ngram_table_path=str(table_path),
            )
            model = build_model(cfg)
            tokens = torch.randint(0, 64, (2, 16))
            loss = model.loss(tokens)
            loss.backward()
            self.assertIsNotNone(model.mix_gate.weight.grad)
            self.assertTrue(torch.isfinite(model.mix_gate.weight.grad).all())

    def test_hybrid_config_loads(self):
        cfg_path = Path("configs/ngram_ttt_hybrid.yaml")
        if cfg_path.exists():
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.model.mixer, "ngram_ttt_hybrid")


if __name__ == "__main__":
    unittest.main()
