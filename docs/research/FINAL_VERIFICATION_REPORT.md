# Final Verification Report (Phase 8)

**Baseline Commit:** `4d4fbdedf898eedd5950beb3c80e863ebdc92a00` (`main`, untouched)  
**Verified Integration Branch:** `integration/verified-ttt-research`

---

## Summary of Collaborator Observations & Task Classifications

| Task / Observation | Verdict on Claim | Classification | Branch & SHA |
| :--- | :--- | :--- | :--- |
| **Phase 0:** Repository inspection & protection | N/A | **VERIFIED AND FIXED** | `audit/repository-verification` (`1617eb4`) |
| **Phase 1:** "TTT state is not persistent across `forward()` calls" | **Confirmed** | **VERIFIED AND FIXED** | `fix/ttt-persistent-state` (`6ee0ded`) |
| **Phase 2:** "Long-context evaluation uses independent 256-token windows" | **Confirmed** | **VERIFIED AND FIXED** | `fix/long-context-evaluation` (`83d8cb5`) |
| **Phase 3:** "n-gram table not saved in checkpoints; silent uniform fallback" | **Confirmed** | **VERIFIED AND FIXED** | `fix/ngram-checkpoint-persistence` (`5fd0fd8`) |
| **Phase 4:** "Checkpoint resume is not exact (dataloader & RNG missing)" | **Confirmed** | **VERIFIED AND FIXED** | `fix/reproducible-training-resume` (`96f792c`) |
| **Phase 5-6:** Git branch isolation & controlled benchmarking | N/A | **VERIFIED AND FIXED** | `integration/verified-ttt-research` (`b7035be`+) |
| **Phase 7:** Gensim integration feasibility | N/A | **VERIFIED AND FIXED** *(isolated optional ablation; not in core)* | `experiment/gensim-integration` |

---

## Tests Executed (`integration/verified-ttt-research`)
- Command: `python -m unittest discover -s tests -v`
- Result: **33 tests ran in 102.113s — OK (0 failures, 0 errors)**
  - `test_persistent_state.py` (10 tests): state persistence, isolation, reset mask, detached grads, bounded memory, chunked vs unchunked equivalence, stateful generation, stateless & `fp16` CUDA.
  - `test_long_context_eval.py` (3 tests): stateful vs stateless vs `update_memory=False`, EOS boundary reset, associative recall.
  - `test_ngram_hybrid.py` (4 tests): bigram builder, embedded `state_dict` persistence, missing/corrupted/incompatible detection.
  - `test_reproducible_resume.py` (1 test): Experiment A (continuous 6 steps) vs Experiment B (3 + resume 3) exact equality.
  - `test_benchmark_suite.py` (1 test) + `test_ttt_linear.py` (4 tests) + `test_attention_baseline.py` (2 tests) + `test_positional_encoding.py` (3 tests) + `test_eval_and_ckpt.py` (2 tests) + `test_gensim_ablation.py` (3 tests).

## Remaining Limitations & Backward Compatibility
1. **Backward compatibility with pre-Phase-3 hybrid checkpoints:** Old hybrid checkpoints saved with `persistent=False` lack `ngram_log_probs` in `state_dict`; load them with `strict=False` after building the matching table via `src.ttt.data.ngram_builder`.
2. **CUDA bitwise determinism:** Exact resume is verified on CPU (`amp="off"`). CUDA `fp16` runs may exhibit minor ULP differences unless deterministic CuBLAS/cuDNN flags are enabled.
3. **Resuming with changed `world_size` or `batch_size`:** Explicitly blocked by `run_training()` to prevent silent data-order corruption.
4. **Trained 30M checkpoints vs synthetic recall:** Trained 30M TinyStories-v2 models (`val_ppl=3.90`) were not re-trained with cross-window state; associative recall on trained weights should be evaluated next on `experiment/ttt-linear`.
