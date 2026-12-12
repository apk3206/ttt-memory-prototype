# Long-Context Evaluation Report (Phase 2)

**Branch:** `fix/long-context-evaluation` (`83d8cb5`, parent: `fix/ttt-persistent-state` `6ee0ded`)  
**Status:** `VERIFIED AND FIXED`

## Root Cause
`src/ttt/eval/long_context_eval.py` previously evaluated independent `256`-token windows via `EpochChunks` without carrying TTT state or `pos_offset`, and without testing long-distance retrieval.

## Implemented Solution
- `evaluate_long_sequence()` in `src/ttt/eval/long_context_eval.py`:
  - Evaluates both **stateless** (`stateful=False`) and **stateful** (`stateful=True`) sequential chunked streams with `pos_offset`.
  - Resets per-batch state at `eos_id` document boundaries (`reset_state(state, reset_mask=hit_eos)`).
  - Computes **token-weighted aggregate cross-entropy NLL** and `val_ppl = exp(total_nll / total_tokens)`, latency (`ms`), throughput (`tokens_per_s`), and `peak_gb`.
  - Supports `update_memory=False` (inner-loop disabled ablation) while keeping outer parameters frozen (`@torch.no_grad()`).
- `associative_recall_eval()`: Controlled synthetic key-value retrieval across configurable `distractor_len`.

## Test Evidence (`tests/test_long_context_eval.py`)
- `test_stateful_vs_stateless_and_no_update_ablation` (`ok`)
- `test_eos_document_boundary_resets_state` (`ok`)
- `test_associative_recall_runs_cleanly` (`ok`)
