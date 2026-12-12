import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.ttt.training.train import run_training
from src.ttt.utils.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig


class TestReproducibleResume(unittest.TestCase):
    def _make_cfg(self, train_path: Path, val_path: Path, out_dir: Path) -> ExperimentConfig:
        return ExperimentConfig(
            model=ModelConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_layers=2,
                num_heads=4,
                max_seq_len=32,
                dropout=0.0,
                mixer="ttt_linear",
                ttt_mini_batch=8,
            ),
            train=TrainConfig(
                seq_len=16,
                batch_size=2,
                grad_accum=1,
                epochs=2,
                lr=1e-3,
                amp="off",
                seed=123,
                eval_batches=2,
                num_workers=0,
            ),
            data=DataConfig(train_path=str(train_path), val_path=str(val_path), tokenizer_path=""),
            out_dir=str(out_dir),
        )

    def test_experiment_a_continuous_vs_experiment_b_interrupt_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rng = np.random.default_rng(7)
            train_tokens = rng.integers(0, 64, size=640, dtype=np.uint16)
            val_tokens = rng.integers(0, 64, size=128, dtype=np.uint16)
            train_npy = tmp_path / "train.npy"
            val_npy = tmp_path / "val.npy"
            np.save(train_npy, train_tokens)
            np.save(val_npy, val_tokens)

            # Experiment A: Continuous 6 optimizer steps
            out_a = tmp_path / "run_a"
            cfg_a = self._make_cfg(train_npy, val_npy, out_a)
            res_a = run_training(
                cfg_a,
                out_dir=out_a,
                device_name="cpu",
                log_csv=None,
                max_steps=6,
                ckpt_every=0,
                record_trace=True,
            )
            rng_draw_a = float(torch.rand(1).item())

            # Experiment B: Train 3 steps -> save -> reload -> continue to 6 steps
            out_b = tmp_path / "run_b"
            cfg_b1 = self._make_cfg(train_npy, val_npy, out_b)
            res_b1 = run_training(
                cfg_b1,
                out_dir=out_b,
                device_name="cpu",
                log_csv=None,
                max_steps=3,
                ckpt_every=3,
                record_trace=True,
            )
            self.assertTrue((out_b / "last.pt").is_file())

            cfg_b2 = self._make_cfg(train_npy, val_npy, out_b)
            res_b2 = run_training(
                cfg_b2,
                out_dir=out_b,
                resume=out_b / "last.pt",
                device_name="cpu",
                log_csv=None,
                max_steps=6,
                ckpt_every=0,
                record_trace=True,
            )
            rng_draw_b = float(torch.rand(1).item())

            # Compare consumed sample IDs, global step, loss trajectory, LRs, weights, optimizer state, and RNG
            samples_b = res_b1["trace"]["sample_ids"] + res_b2["trace"]["sample_ids"]
            losses_b = res_b1["trace"]["losses"] + res_b2["trace"]["losses"]
            lrs_b = res_b1["trace"]["lrs"] + res_b2["trace"]["lrs"]

            self.assertEqual(res_a["global_step"], 6)
            self.assertEqual(res_b2["global_step"], 6)
            self.assertEqual(res_a["trace"]["sample_ids"], samples_b)
            self.assertEqual(res_a["trace"]["lrs"], lrs_b)
            for la, lb in zip(res_a["trace"]["losses"], losses_b):
                self.assertAlmostEqual(la, lb, places=6)

            for (na, pa), (nb, pb) in zip(res_a["model"].named_parameters(), res_b2["model"].named_parameters()):
                self.assertEqual(na, nb)
                self.assertTrue(torch.allclose(pa, pb, atol=1e-6), f"Weight mismatch for {na}")

            # Verify optimizer moments match
            opt_a_state = list(res_a["optimizer"].state.values())[0]
            opt_b_state = list(res_b2["optimizer"].state.values())[0]
            self.assertTrue(torch.allclose(opt_a_state["exp_avg"], opt_b_state["exp_avg"], atol=1e-6))
            self.assertEqual(rng_draw_a, rng_draw_b)


if __name__ == "__main__":
    unittest.main()
