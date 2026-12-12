# Repository Audit Report (Phase 0)

**Baseline Commit SHA:** `4d4fbdedf898eedd5950beb3c80e863ebdc92a00`  
**Audit Branch:** `audit/repository-verification` (`1617eb4`)  
**Remote Origin:** `https://github.com/apk3206/ttt-memory-prototype.git` (`main`, `develop`)  

---

## Verification of Collaborator (Salva) Observations

| # | Observation | Verdict | Original Code Evidence |
| :--- | :--- | :--- | :--- |
| **1** | TTT state is not persistent across `forward()` calls | **CONFIRMED** | `TTTLinearLayer.forward()` (`src/ttt/models/ttt_linear.py:128-129`) reset `w, b` from `self.W1, self.b1` on every call; `Block.forward()` (`attention_baseline.py:78`) and `CausalLM.forward()` (`attention_baseline.py:121`) had no `state` argument. |
| **2** | Long-context eval uses independent 256-token windows without state | **CONFIRMED** | `loss_by_position()` (`src/ttt/eval/long_context_eval.py:18-35`) evaluated independent `EpochChunks` (`seq_len=256`) without state; `RotaryEmbedding.forward()` (`positional_encoding.py:39-44`) always sliced from `0`. |
| **3** | n-gram table is not saved in checkpoints; missing table silently falls back to uniform | **CONFIRMED** | `NgramTTTHybrid.__init__` registered `ngram_log_probs` with `persistent=False` (`ngram_ttt_hybrid.py:26`); `_load_or_init_table` (`ngram_ttt_hybrid.py:29-38`) silently returned a uniform `-log(vocab_size)` tensor. |
| **4** | Checkpoint resume is not exact (dataloader position & RNG states missing) | **CONFIRMED** | `save_ckpt()` (`checkpointing.py:48-68`) omitted `GradScaler`, Python/NumPy/PyTorch/CUDA RNG states, `batch_idx`, and sampler shuffle state; `train.py` restarted `DataLoader(..., shuffle=True)` from batch `0`. |
