import unittest

import torch

from src.ttt.models.positional_encoding import RotaryEmbedding, SinusoidalPositionalEncoding


class TestPositionalEncoding(unittest.TestCase):
    def test_sincos_shape_and_determinism(self):
        pe = SinusoidalPositionalEncoding(dim=32, max_seq_len=64)
        x = torch.zeros(2, 16, 32)
        y1 = pe(x)
        y2 = pe(x)
        self.assertEqual(y1.shape, (2, 16, 32))
        self.assertTrue(torch.allclose(y1, y2))
        self.assertFalse(torch.allclose(y1[:, 0], y1[:, 1]))

    def test_rope_preserves_norm(self):
        rope = RotaryEmbedding(dim=16, max_seq_len=64)
        q = torch.randn(2, 4, 16, 16)
        k = torch.randn(2, 4, 16, 16)
        qr, kr = rope(q, k)
        self.assertEqual(qr.shape, q.shape)
        self.assertTrue(torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5))
        self.assertTrue(torch.allclose(kr.norm(dim=-1), k.norm(dim=-1), atol=1e-5))

    def test_exceeding_max_len_raises(self):
        pe = SinusoidalPositionalEncoding(dim=16, max_seq_len=8)
        with self.assertRaises(ValueError):
            pe(torch.zeros(1, 10, 16))


if __name__ == "__main__":
    unittest.main()
