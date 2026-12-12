# TTT State Verification Report (Phase 1)

**Branch:** `fix/ttt-persistent-state` (`6ee0ded`, parent: `4d4fbde`)  
**Status:** `VERIFIED AND FIXED`

## Root Cause
`TTTLinearLayer.forward()` initialized `w, b` from `(self.W1, self.b1)` on every call, and neither `Block` nor `CausalLM` / `NgramTTTHybrid` accepted `state=` or `pos_offset=`. While fast weights propagated *within* a single `forward()` across `mini_batch=16` chunks, no state persisted *across* windows or generation steps.

## Implemented Solution
- `src/ttt/models/positional_encoding.py`: Added `pos_offset: int = 0` to `SinusoidalPositionalEncoding.forward()` and `RotaryEmbedding.forward()`.
- `src/ttt/models/ttt_linear.py`: Added `init_state()`, `detach_state()`, `reset_state(reset_mask=...)`, `state=`, `pos_offset=`, `update_memory=`, float32 inner-loop LayerNorm backward precision, and unpadded real-token-only state updates on partial chunks (`real_len`).
- `src/ttt/models/attention_baseline.py` & `ngram_ttt_hybrid.py`: Propagated `state=`, `return_state=`, `pos_offset=`, `update_memory=`, plus stateful `CausalLM.generate(..., use_state=True)`.

## Test Evidence (`tests/test_persistent_state.py`)
All 10 required tests passed:
1. State changes after sequence (`test_1_state_changes_after_sequence`)
2. State persists across sequential calls (`test_2_state_persists_across_sequential_calls`)
3. Reset restores initial behavior (`test_3_reset_restores_initial_behavior`)
4. Independent batch elements isolated (`test_4_batch_elements_isolated`)
5. Unrelated documents isolated via `reset_mask` (`test_5_unrelated_documents_reset_mask`)
6. Gradients valid across detached windows (`test_6_gradients_valid_across_detached_windows`)
7. Memory bounded across 10 detached windows (`grad_fn is None`, `test_7_memory_bounded_across_many_windows`)
8. Chunked (`16+16`) matches unchunked (`32`) within `atol=1e-5` (`test_8_chunked_matches_unchunked_within_tolerance`)
9. Stateful autoregressive generation (`test_9_generation_carries_state_between_tokens`)
10. Stateless mode & CUDA `fp16` compatibility (`test_10_stateless_mode_and_fp16_compatible`)
