# Experiment Log

## 2026-12-07 (Week 1, Day 1)
- **Tried:** Created `ttt-llm-project` repository skeleton aligned with the 6-week plan.
- **What happened:** Skeleton pushed to `main`; existing 30M attention & TTT prototype remained in `prototype/`.
- **Next:** Port baseline and vanilla TTT-Linear into `src/ttt/` and lock Gate G0.

## 2026-12-10 (Week 1, Day 4)
- **Tried:** Audited repo against the 6-week plan. Migrated core modules into `src/ttt/` with YAML configs (`configs/baseline_attn.yaml`, `configs/ttt_linear.yaml`).
- **What happened:** Locked Attention 30M yardstick from `prototype/RESULTS.md` (`val_loss=1.646`, `val_ppl=5.23` on TinyStories-v2). Implemented strict vanilla TTT-Linear (MSE inner loss + SGD dual-form mini-batch updates, without selective write/keep heuristics) in `src/ttt/models/ttt_linear.py`.
- **Next:** Run unit tests (`tests/`), measure baseline GPU-hours/1M tokens on Kaggle 2xT4, and start Week 2 TTT-Linear validation.

## 2026-12-11 (Gate G1 Passed Early)
- **Tried:** Trained 30M Vanilla TTT-Linear (`configs/ttt_linear.yaml` + `configs/kaggle_2xT4.yaml`, `batch_size=16/GPU x 2 T4`, `lr=6e-4`, `fp16`) for 10 epochs (`31,320` optimizer steps) on TinyStories-v2.
- **What happened:** Trained stably with zero collapse (`collapsed=0.0`). Best val loss **`1.3894`** (`val_ppl=4.02`) at step 31,000; final epoch 10 val loss **`1.3899`** (`val_ppl=4.02`, `token_match=64.5%`). Beats Attention baseline (`val_loss=1.6460`, `val_ppl=5.23`).
- **Next:** Run `long_context_eval` & `memory_bench`, then begin Week 4 (Phase 2: `ngram_builder.py` + `ngram_ttt_hybrid.py`).
