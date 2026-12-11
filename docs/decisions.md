# Architecture & Project Decisions

## 2026-12-07 — Project Skeleton Created
- Created the `ttt-llm-project` directory layout (`configs/`, `src/ttt/`, `tests/`, `experiments/`, `frozen/`, `demo/`, `docs/`).

## 2026-12-10 — Entry 1 (Gate G0): Baseline Yardstick, Positional Encoding, and Vanilla TTT-Linear Scope
1. **Attention Baseline Yardstick:** Locked `configs/baseline_attn.yaml` (~31M params: 512d, 8 layers, 8 heads, SwiGLU 1536, vocab 8000, seq_len 256, AdamW wd=0.1). Existing TinyStories-v2 checkpoint achieved **val_loss 1.646 / val_ppl 5.23** (better than the initial ~2.25–2.35 estimate).
2. **Positional Encoding:** `src/ttt/models/positional_encoding.py` provides both `RotaryEmbedding` (RoPE) and `SinusoidalPositionalEncoding` (sin/cos). Default for 30M runs is `rope` to stay directly comparable with the existing `baseline-30m` checkpoint; `sincos` is available via `pos_encoding: sincos`.
3. **Vanilla TTT-Linear First (Weeks 1–3):** `src/ttt/models/ttt_linear.py` implements standard TTT-Linear (per-head linear fast weights `W1, b1`, LayerNorm + MSE inner-loop reconstruction loss, dual-form mini-batch SGD updates, learnable inner LR). Experimental selective write/keep priors are excluded from the vanilla reference so Gate G1 (Dec 27) tests a clean, bug-free baseline.
4. **Frozen Scope:** `frozen/ttt_e2e/` and `frozen/gctt/` remain untouched until after Gate G3 (Jan 15).

## 2026-12-11 — Entry 2 (Gate G1 Passed): Vanilla TTT-Linear 30M Reference Locked
- **Result:** 10 epochs (`31,320` steps) on Kaggle 2×T4 (`bs=16/GPU`, `lr=6e-4`, `fp16`) reached **`val_loss=1.3894` / `val_ppl=4.02`** (`token_match=64.5%`, `collapsed=0`), beating the Attention baseline (`val_loss=1.6460` / `val_ppl=5.23`).
- **Decision:** Gate G1 is passed; proceed to **Phase 2 (Week 4: n-gram + TTT hybrid)** while keeping `ttt_linear_30m` as the Phase 1 reference.
