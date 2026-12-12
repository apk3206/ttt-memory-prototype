import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

from src.ttt.data.ngram_builder import (
    build_bigram_log_probs,
    load_ngram_table,
    manifest_path_for,
    ngram_only_loss,
    save_ngram_table,
)
from src.ttt.models.attention_baseline import build_model
from src.ttt.training.checkpointing import load_ckpt, save_ckpt
from src.ttt.training.optim import build_optimizer
from src.ttt.utils.config import ModelConfig, load_config


class TestNgramHybrid(unittest.TestCase):
    def test_bigram_builder_and_sanity_floor(self):
        rng = np.random.default_rng(42)
        seq = np.array([i % 32 for i in range(4000)], dtype=np.uint16)
        seq[::7] = rng.integers(0, 32, size=len(seq[::7]), dtype=np.uint16)
        table = build_bigram_log_probs(seq, vocab_size=32, smoothing=0.1)
        self.assertEqual(table.shape, (32, 32))
        row_sums = np.exp(table.astype(np.float32)).sum(axis=-1)
        self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-2))
        floor = ngram_only_loss(table, seq[:500])
        self.assertLess(floor["loss"], math.log(32))

    def test_save_reload_and_checkpoint_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            seq = np.arange(512, dtype=np.uint16) % 64
            table = build_bigram_log_probs(seq, vocab_size=64, smoothing=0.1)
            table_path = save_ngram_table(Path(tmp) / "bigram.npy", table, tokenizer_hash="tok_abc")
            loaded_arr, manifest = load_ngram_table(table_path, expected_vocab_size=64, expected_tokenizer_hash="tok_abc")
            self.assertTrue(np.array_equal(table, loaded_arr))
            self.assertEqual(manifest["order"], 2)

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
                tokenizer_hash="tok_abc",
            )
            model = build_model(cfg)
            self.assertIn("ngram_log_probs", model.state_dict())

            tokens = torch.randint(0, 64, (2, 16))
            with torch.no_grad():
                out_before = model(tokens)

            opt = build_optimizer(model)
            ckpt_path = Path(tmp) / "hybrid.pt"
            save_ckpt(ckpt_path, model, opt, step=5, epoch=1)

            # Even if external .npy is deleted, checkpoint still holds the exact embedded table!
            table_path.unlink()
            manifest_path_for(table_path).unlink()
            cfg_reload = ModelConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_layers=2,
                num_heads=4,
                max_seq_len=32,
                dropout=0.0,
                mixer="ngram_ttt_hybrid",
                ttt_mini_batch=8,
                allow_uniform_ngram_fallback=True,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                model2 = build_model(cfg_reload)
            blob = load_ckpt(ckpt_path, map_location="cpu")
            model2.load_state_dict(blob["model"])
            with torch.no_grad():
                out_after = model2(tokens)
            self.assertTrue(torch.allclose(out_before, out_after, atol=1e-6))

    def test_detects_missing_corrupted_and_incompatible_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_cfg = ModelConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=1, num_heads=4,
                mixer="ngram_ttt_hybrid", ttt_mini_batch=8, ngram_table_path=str(Path(tmp) / "missing.npy"),
            )
            with self.assertRaises(FileNotFoundError):
                build_model(missing_cfg)

            seq = np.arange(256, dtype=np.uint16) % 64
            table_path = save_ngram_table(Path(tmp) / "bigram.npy", build_bigram_log_probs(seq, vocab_size=64), tokenizer_hash="tok_v1")

            # Incompatible tokenizer hash
            with self.assertRaises(ValueError):
                load_ngram_table(table_path, expected_vocab_size=64, expected_tokenizer_hash="tok_v2")

            # Incompatible vocab size
            with self.assertRaises(ValueError):
                load_ngram_table(table_path, expected_vocab_size=128)

            # Corrupted array bytes
            corrupted = np.load(table_path)
            corrupted[0, 0] = np.float16(-9.99)
            np.save(table_path, corrupted)
            with self.assertRaises(ValueError):
                load_ngram_table(table_path, expected_vocab_size=64)

    def test_hybrid_config_loads(self):
        cfg_path = Path("configs/ngram_ttt_hybrid.yaml")
        if cfg_path.exists():
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.model.mixer, "ngram_ttt_hybrid")


if __name__ == "__main__":
    unittest.main()
