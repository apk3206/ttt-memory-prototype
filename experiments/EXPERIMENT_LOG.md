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
- **What happened:** Trained stably with zero collapse (`collapsed=0`). Full Kaggle eval (`kaggle_eval_and_bench.ipynb`): **`val_loss=1.3526`**, **`val_ppl=3.90`**, **`token_match=65.2%`**, **`entropy=1.158`**. Long-context adaptation across sequence positions: `pos=0: 3.8495` → `pos=63: 1.4201` → `pos=127: 1.8116` → `pos=254: 1.0095`. Clearly beats Attention baseline (`val_loss=1.6460`, `val_ppl=5.23`).
- **Next:** Implement Phase 2 (`ngram_builder.py` + `ngram_ttt_hybrid.py`) and run Gate G2 hybrid training.

## 2026-12-12 (Gate G2 Recorded — Phase 2 Hybrid)
- **Tried:** Built static 8k bigram table (`val_loss=3.7665`, `val_ppl=43.23` sanity floor) and trained `configs/ngram_ttt_hybrid.yaml` + `configs/kaggle_2xT4.yaml` on Kaggle 2×T4 for 10 epochs (`~31k` steps).
- **What happened:** Hybrid trained stably without collapse; best observed val loss **`1.3843` (`val_ppl=4.00`)** at step 25,000 and **`1.3994` (`val_ppl=4.06`)** at step 31,000. Beats Attention (`5.23` PPL) and stays close to pure Vanilla TTT-Linear (`3.90` PPL).
- **Next:** Generate report figures, build long-context/memory demo, and finalize report for Gate G3.
