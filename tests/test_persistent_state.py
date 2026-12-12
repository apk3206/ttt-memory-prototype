import unittest

import torch

from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig


class TestPersistentTTTState(unittest.TestCase):
    def _cfg(self, **overrides) -> ModelConfig:
        base = dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_heads=4,
            max_seq_len=128,
            dropout=0.0,
            mixer="ttt_linear",
            ttt_mini_batch=8,
        )
        base.update(overrides)
        return ModelConfig(**base)

    def test_1_state_changes_after_sequence(self):
        model = build_model(self._cfg())
        model.eval()
        init = model.init_state(2)
        tokens = torch.randint(0, 64, (2, 16))
        with torch.no_grad():
            _, next_state = model(tokens, state=init, return_state=True)
        for (w0, b0), (w1, b1) in zip(init, next_state):
            self.assertFalse(torch.allclose(w0, w1))
            self.assertFalse(torch.allclose(b0, b1))

    def test_2_state_persists_across_sequential_calls(self):
        torch.manual_seed(0)
        model = build_model(self._cfg())
        model.eval()
        w1 = torch.randint(0, 64, (1, 16))
        w2 = torch.randint(0, 64, (1, 16))
        with torch.no_grad():
            _, s1 = model(w1, return_state=True, pos_offset=0)
            out_stateful, _ = model(w2, state=s1, return_state=True, pos_offset=16)
            out_reset, _ = model(w2, state=None, return_state=True, pos_offset=16)
        self.assertFalse(torch.allclose(out_stateful, out_reset))

    def test_3_reset_restores_initial_behavior(self):
        model = build_model(self._cfg())
        model.eval()
        tokens = torch.randint(0, 64, (2, 16))
        with torch.no_grad():
            out_fresh, s1 = model(tokens, state=None, return_state=True)
            s_reset = model.reset_state(s1)
            out_after_reset, _ = model(tokens, state=s_reset, return_state=True)
        self.assertTrue(torch.allclose(out_fresh, out_after_reset, atol=1e-6))

    def test_4_batch_elements_isolated(self):
        model = build_model(self._cfg())
        model.eval()
        t_a = torch.randint(0, 64, (1, 16))
        t_b = torch.randint(0, 64, (1, 16))
        t_b2 = torch.randint(0, 64, (1, 16))
        with torch.no_grad():
            _, s_ab = model(torch.cat([t_a, t_b], dim=0), return_state=True)
            _, s_ab2 = model(torch.cat([t_a, t_b2], dim=0), return_state=True)
        self.assertTrue(torch.allclose(s_ab[0][0][0], s_ab2[0][0][0], atol=1e-6))
        self.assertFalse(torch.allclose(s_ab[0][0][1], s_ab2[0][0][1]))

    def test_5_unrelated_documents_reset_mask(self):
        model = build_model(self._cfg())
        model.eval()
        tokens = torch.randint(0, 64, (2, 16))
        with torch.no_grad():
            _, s1 = model(tokens, return_state=True)
            # Reset only batch element 0 (document boundary), keep element 1
            mask = torch.tensor([True, False])
            s_masked = model.reset_state(s1, reset_mask=mask)
            init = model.init_state(2)
        self.assertTrue(torch.allclose(s_masked[0][0][0], init[0][0][0], atol=1e-6))
        self.assertTrue(torch.allclose(s_masked[0][0][1], s1[0][0][1], atol=1e-6))

    def test_6_gradients_valid_across_detached_windows(self):
        model = build_model(self._cfg())
        w1 = torch.randint(0, 64, (2, 16))
        w2 = torch.randint(0, 64, (2, 16))
        loss1, s1 = model.loss(w1, return_state=True, pos_offset=0)
        s1_det = model.detach_state(s1)
        loss2, _ = model.loss(w2, state=s1_det, return_state=True, pos_offset=16)
        (loss1 + loss2).backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Missing grad for {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")

    def test_7_memory_bounded_across_many_windows(self):
        model = build_model(self._cfg())
        state = model.init_state(1)
        for step in range(10):
            toks = torch.randint(0, 64, (1, 16))
            loss, state = model.loss(toks, state=state, return_state=True, pos_offset=0)
            loss.backward()
            state = model.detach_state(state)
            model.zero_grad(set_to_none=True)
        # Detached state tensors must have no grad_fn history
        self.assertIsNone(state[0][0].grad_fn)

    def test_8_chunked_matches_unchunked_within_tolerance(self):
        torch.manual_seed(7)
        model = build_model(self._cfg())
        model.eval()
        full = torch.randint(0, 64, (2, 32))
        with torch.no_grad():
            out_full, s_full = model(full, return_state=True, pos_offset=0)
            out_c1, s1 = model(full[:, :16], return_state=True, pos_offset=0)
            out_c2, s_c2 = model(full[:, 16:], state=s1, return_state=True, pos_offset=16)
            out_chunked = torch.cat([out_c1, out_c2], dim=1)
        self.assertTrue(torch.allclose(out_full, out_chunked, atol=1e-5))
        self.assertTrue(torch.allclose(s_full[0][0], s_c2[0][0], atol=1e-5))

    def test_9_generation_carries_state_between_tokens(self):
        model = build_model(self._cfg())
        prompt = torch.randint(0, 64, (1, 8))
        gen_stateful, final_state = model.generate(prompt, max_new_tokens=6, use_state=True)
        self.assertEqual(gen_stateful.shape, (1, 14))
        self.assertIsNotNone(final_state)

    def test_10_stateless_mode_and_fp16_compatible(self):
        model = build_model(self._cfg())
        tokens = torch.randint(0, 64, (2, 16))
        out = model(tokens)
        self.assertEqual(out.shape, (2, 16, 64))
        if torch.cuda.is_available():
            m_gpu = build_model(self._cfg()).cuda().half()
            t_gpu = tokens.cuda()
            with torch.no_grad():
                out_fp16, st_fp16 = m_gpu(t_gpu, return_state=True)
            self.assertEqual(out_fp16.dtype, torch.float16)
            self.assertTrue(torch.isfinite(out_fp16).all())
            self.assertTrue(torch.isfinite(st_fp16[0][0]).all())


if __name__ == "__main__":
    unittest.main()
