import unittest
import warnings

import torch

from src.ttt.eval.benchmark_suite import run_benchmark_suite
from src.ttt.utils.config import ModelConfig


class TestBenchmarkSuite(unittest.TestCase):
    def test_benchmark_suite_runs_all_variants(self):
        cfg = ModelConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_heads=4,
            max_seq_len=256,
            dropout=0.0,
            ttt_mini_batch=8,
        )
        tokens = torch.randint(0, 64, (1, 65))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rows = run_benchmark_suite(cfg, tokens, chunk_len=16, distractor_len=32)
        names = [r["variant"] for r in rows]
        self.assertEqual(
            names,
            [
                "transformer_baseline",
                "ttt_linear_stateful",
                "ttt_linear_no_update",
                "ttt_linear_stateless",
                "ngram_ttt_hybrid",
            ],
        )


if __name__ == "__main__":
    unittest.main()
