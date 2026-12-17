import unittest
from dataclasses import replace

import torch

from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig


class TestCausality(unittest.TestCase):
    def test_future_tokens_do_not_change_prefix(self):
        torch.set_num_threads(2)
        cfg = ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                          num_layers=2, num_heads=4, max_seq_len=64, dropout=0.0,
                          mixer="ttt_linear", ttt_mini_batch=8)
        torch.manual_seed(123)
        tokens = torch.randint(0, 64, (2, 24))
        for selective in (False, True):
            with self.subTest(selective=selective):
                torch.manual_seed(42)
                model = build_model(replace(cfg, ttt_selective=selective)).eval()
                changed = tokens.clone()
                changed[:, 5:] = (changed[:, 5:] + 17) % 64
                with torch.no_grad():
                    original = model(tokens)
                    modified = model(changed)
                torch.testing.assert_close(original[:, :5], modified[:, :5],
                                           rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
