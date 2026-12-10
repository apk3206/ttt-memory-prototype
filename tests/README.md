# Tests

Run all unit and smoke tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

Covers:
- `test_positional_encoding.py` — Sin/cos & RoPE shapes, norm preservation, bounds checks
- `test_attention_baseline.py` — Causal masking, ~31M config parameter count, backward pass
- `test_ttt_linear.py` — Vanilla TTT-Linear fast-weight updates, inner MSE loss reduction on toy input, no-NaN outer backward, single-batch overfit, ~31M parameter match
- `test_eval_and_ckpt.py` — Deterministic eval, loss-by-position, checkpoint save/load roundtrip
