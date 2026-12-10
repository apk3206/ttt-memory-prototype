import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.ttt.eval.eval_loss import evaluate
from src.ttt.eval.long_context_eval import loss_by_position
from src.ttt.models.attention_baseline import build_model
from src.ttt.training.checkpointing import load_ckpt, save_ckpt
from src.ttt.training.optim import build_optimizer
from src.ttt.utils.config import ModelConfig


class TestEvalAndCheckpointing(unittest.TestCase):
    def test_eval_deterministic_and_pos_loss(self):
        cfg = ModelConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=2, num_heads=4, max_seq_len=32, mixer="attn"
        )
        model = build_model(cfg)
        data = torch.randint(0, 64, (4, 16))
        loader = DataLoader(data, batch_size=2, shuffle=False)
        r1 = evaluate(model, loader, torch.device("cpu"), batches=2)
        r2 = evaluate(model, loader, torch.device("cpu"), batches=2)
        self.assertAlmostEqual(r1["loss"], r2["loss"], places=6)

        pos = loss_by_position(model, loader, torch.device("cpu"), batches=2)
        self.assertEqual(pos.shape, (15,))

    def test_ckpt_save_and_load_roundtrip(self):
        cfg = ModelConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=1, num_heads=4, max_seq_len=16, mixer="ttt_linear", ttt_mini_batch=8
        )
        model = build_model(cfg)
        opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "last.pt"
            save_ckpt(ckpt_path, model, opt, step=10, epoch=1)
            blob = load_ckpt(ckpt_path, map_location="cpu")
            self.assertEqual(blob["step"], 10)
            self.assertEqual(blob["epoch"], 1)
            model2 = build_model(blob["config"])
            model2.load_state_dict(blob["model"])


if __name__ == "__main__":
    unittest.main()
