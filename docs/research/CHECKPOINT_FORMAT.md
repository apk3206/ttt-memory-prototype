# Checkpoint & n-gram Persistence Format (Phase 3 & 4)

**Branches:** `fix/ngram-checkpoint-persistence` (`5fd0fd8`), `fix/reproducible-training-resume` (`96f792c`)  
**Status:** `VERIFIED AND FIXED`

## 1. n-gram Persistence (`src/ttt/data/ngram_builder.py`, `src/ttt/models/ngram_ttt_hybrid.py`)
- `NgramTTTHybrid` now registers `ngram_log_probs` with **`persistent=True`**, embedding the exact `(vocab_size, vocab_size)` `float16` table in `model.state_dict()`.
- Companion external tables write `.manifest.json` containing: `format_version` (`1.0`), `order`, `vocab_size`, `shape`, `dtype`, `smoothing`, `backoff`, `tokenizer_hash` (SHA-256), and `sha256` checksum of the array bytes.
- Missing, corrupted, or incompatible tables raise `FileNotFoundError` / `ValueError` by default. Uniform fallback requires explicit `allow_uniform_ngram_fallback=True` and emits a `RuntimeWarning`.

## 2. Training Checkpoint Format v2.0 (`src/ttt/training/checkpointing.py`)
- Atomic writes via `last.pt.tmp -> os.replace(..., last.pt)`.
- Payload fields: `format_version` (`2.0`), `model`, `optimizer`, `scaler`, `step`, `epoch`, `batch_idx`, `epoch_perm`, `world_size`, `batch_size`, `grad_accum`, `rng_state` (`python`, `numpy`, `torch_cpu`, `torch_cuda`), `config`.
- **Resume Restrictions:** Exact deterministic resume validates matching `world_size` and `batch_size` (raising `RuntimeError` if changed mid-run).
