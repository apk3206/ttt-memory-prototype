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

    def test_stateful_chunked_matches_unchunked_over_512_tokens(self):
        torch.manual_seed(0)
        model = build_model(self._cfg())
        model.eval()
        tokens = torch.randint(0, 64, (2, 512))
        with torch.no_grad():
            unchunked_loss = float(model.loss(tokens).item())
        rep_stateful = evaluate_long_sequence(model, tokens, chunk_len=64, stateful=True, update_memory=True)
        rep_stateless = evaluate_long_sequence(model, tokens, chunk_len=64, stateful=False, update_memory=True)
        rep_no_upd = evaluate_long_sequence(model, tokens, chunk_len=64, stateful=True, update_memory=False)

        self.assertEqual(rep_stateful["total_tokens"], 2 * 511)
        self.assertAlmostEqual(rep_stateful["val_loss"], unchunked_loss, places=5)
        self.assertNotAlmostEqual(rep_stateful["val_loss"], rep_stateless["val_loss"], places=5)
        self.assertNotAlmostEqual(rep_stateful["val_loss"], rep_no_upd["val_loss"], places=5)

    def test_eos_document_boundary_isolates_second_document(self):
        torch.manual_seed(1)
        model = build_model(self._cfg())
        doc_a = torch.randint(4, 64, (1, 15))
        doc_c = torch.randint(4, 64, (1, 15))
        doc_b = torch.randint(4, 64, (1, 16))
        eos = torch.tensor([[1]])
        seq1 = torch.cat([doc_a, eos, doc_b], dim=1)  # 32 tokens -> 2 chunks of 16
        seq2 = torch.cat([doc_c, eos, doc_b], dim=1)
        rep1 = evaluate_long_sequence(model, seq1, chunk_len=16, stateful=True, eos_id=1)
        rep2 = evaluate_long_sequence(model, seq2, chunk_len=16, stateful=True, eos_id=1)
        # Second chunk (doc_b) must have identical loss because EOS reset state at chunk 0 boundary
        self.assertAlmostEqual(rep1["chunks"][1]["loss"], rep2["chunks"][1]["loss"], places=5)

    def test_associative_recall_runs_cleanly(self):
        model = build_model(self._cfg())
        res = associative_recall_eval(model, vocab_size=64, distractor_len=64, chunk_len=16, trials=3, stateful=True)
        self.assertGreaterEqual(res["mean_target_prob"], 0.0)
        self.assertLessEqual(res["mean_target_prob"], 1.0)


if __name__ == "__main__":
    unittest.main()
