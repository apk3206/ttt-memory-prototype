import unittest

import torch

from src.ttt.eval.long_context_eval import associative_recall_eval, evaluate_long_sequence
from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig


class TestLongContextEval(unittest.TestCase):
    def _cfg(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_heads=4,
            max_seq_len=1024,
            dropout=0.0,
            mixer="ttt_linear",
            ttt_mini_batch=8,
        )

    def test_stateful_vs_stateless_and_no_update_ablation(self):
        torch.manual_seed(0)
        model = build_model(self._cfg())
        tokens = torch.randint(0, 64, (2, 129))
        rep_stateful = evaluate_long_sequence(model, tokens, chunk_len=32, stateful=True, update_memory=True)
        rep_stateless = evaluate_long_sequence(model, tokens, chunk_len=32, stateful=False, update_memory=True)
        rep_no_upd = evaluate_long_sequence(model, tokens, chunk_len=32, stateful=True, update_memory=False)

        self.assertEqual(rep_stateful["total_tokens"], 2 * 128)
        self.assertNotAlmostEqual(rep_stateful["val_loss"], rep_stateless["val_loss"], places=5)
        self.assertNotAlmostEqual(rep_stateful["val_loss"], rep_no_upd["val_loss"], places=5)

    def test_eos_document_boundary_resets_state(self):
        model = build_model(self._cfg())
        # Two segments separated by EOS=1: 33 tokens = 32 targets = 2 chunks of 16
        seg = torch.randint(4, 64, (1, 16))
        eos = torch.tensor([[1]])
        tokens = torch.cat([seg, eos, seg], dim=1)
        rep = evaluate_long_sequence(model, tokens, chunk_len=16, stateful=True, eos_id=1)
        self.assertEqual(len(rep["chunks"]), 2)
        self.assertEqual(rep["total_tokens"], 32)

    def test_associative_recall_runs_cleanly(self):
        model = build_model(self._cfg())
        res = associative_recall_eval(model, vocab_size=64, distractor_len=64, chunk_len=16, trials=3, stateful=True)
        self.assertIn("mean_target_prob", res)
        self.assertIn("top1_accuracy", res)


if __name__ == "__main__":
    unittest.main()
