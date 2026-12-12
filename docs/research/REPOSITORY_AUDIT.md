# Repository Audit Report (Phase 0)

**Baseline Commit SHA:** `4d4fbdedf898eedd5950beb3c80e863ebdc92a00`  
**Audit Branch:** `audit/repository-verification`  
**Remote Origin:** `https://github.com/apk3206/ttt-memory-prototype.git` (`main`, `develop`)  
**Working Tree at Audit Start:** Clean (`nothing to commit, working tree clean` on `main`)

---

## 1. Repository Structure & Active Components

| Component | Path | Purpose |
| :--- | :--- | :--- |
| **Configs** | `configs/baseline_attn.yaml`, `ttt_linear.yaml`, `ngram_ttt_hybrid.yaml`, `ttt_linear_gensim.yaml`, `kaggle_2xT4.yaml` | YAML experiment and hardware configs (`ExperimentConfig`). |
| **Models** | `src/ttt/models/positional_encoding.py`, `attention_baseline.py`, `ttt_linear.py`, `ngram_ttt_hybrid.py` | `SinusoidalPositionalEncoding`, `RotaryEmbedding`, `CausalAttention`, `TTTLinearLayer`, `CausalLM`, `NgramTTTHybrid`. |
| **Data** | `src/ttt/data/dataset.py`, `tokenizer.py`, `ngram_builder.py`, `gensim_prior.py` | `EpochChunks`, `TokenStream`, BPE tokenizer loader, static bigram table builder, Gensim Word2Vec prior. |
| **Training** | `src/ttt/training/train.py`, `optim.py`, `checkpointing.py` | DDP-capable `train.py`, `AdamW`/`Adam` matrix-only decay, `save_ckpt`/`load_ckpt`. |
| **Evaluation** | `src/ttt/eval/eval_loss.py`, `long_context_eval.py`, `memory_bench.py`, `generate_report_figures.py` | Validation loss/PPL/collapse check, per-position loss, peak VRAM/throughput, report plots. |
| **Frozen Prototypes** | `frozen/ttt_e2e/run_ttt_e2e.py`, `frozen/gctt/losses.py` | Bi-level MAML-style `meta_adapt_loss` and 4 GCTT inner-loop loss functions. |
| **Tests** | `tests/test_positional_encoding.py`, `test_attention_baseline.py`, `test_ttt_linear.py`, `test_ngram_hybrid.py`, `test_eval_and_ckpt.py`, `test_gensim_ablation.py` | 17 unit tests (`unittest`). |

---

## 2. How Architectures Currently Work

1. **TTT-Linear (`src/ttt/models/ttt_linear.py:49-169`):**
   - Per-head fast weights `W1` (`heads, head_dim, head_dim`) and `b1` (`heads, 1, head_dim`).
   - Processes sequence in chunks of `mini_batch=16` using dual-form parallel updates of LayerNorm + MSE reconstruction loss (`target = xv - xk`, `_ln_fused_l2_bwd`).
   - Learnable inner-loop step size `eta` via `learnable_ttt_lr` and `learnable_token_idx`.
2. **TTT-E2E (`frozen/ttt_e2e/run_ttt_e2e.py:17-40`):**
   - Functional inner-loop SGD on `support_ids` via `torch.func.functional_call` + `torch.autograd.grad(..., create_graph=True)`, evaluated on `query_ids`.
3. **n-gram + TTT Hybrid (`src/ttt/models/ngram_ttt_hybrid.py:15-57`):**
   - Wraps a `CausalLM(mixer="ttt_linear")` backbone and mixes `ttt_logits` with a static `(vocab_size, vocab_size)` `float16` bigram log-prob table (`ngram_log_probs`) via a learned per-token scalar gate `mix_gate`.

---

## 3. Verification of Collaborator (Salva) Observations

| # | Observation | Verdict | Code Evidence |
| :--- | :--- | :--- | :--- |
| **1** | TTT state is not persistent across `forward()` calls | **CONFIRMED** | `TTTLinearLayer.forward()` (`src/ttt/models/ttt_linear.py:128-129`) resets `w, b` from `self.W1, self.b1` on every call; `Block.forward()` (`attention_baseline.py:78`) and `CausalLM.forward()` (`attention_baseline.py:121`) have no `state` argument or return path. Within a single `forward()`, `w, b` propagate across `mini_batch=16` chunks (`ttt_linear.py:132-162`). |
| **2** | Long-context eval uses independent 256-token windows without state | **CONFIRMED** | `loss_by_position()` (`src/ttt/eval/long_context_eval.py:18-35`) iterates over `EpochChunks` (`seq_len=256`) independently, calls `model(batch)` without passing state, and `RotaryEmbedding.forward()` (`positional_encoding.py:39-44`) always indexes from position `0` (no `pos_offset`). |
| **3** | n-gram table is not saved in checkpoints; missing table silently falls back to uniform | **CONFIRMED** | `NgramTTTHybrid.__init__` registers `ngram_log_probs` with `persistent=False` (`ngram_ttt_hybrid.py:26`), excluding it from `state_dict()`. `_load_or_init_table` (`ngram_ttt_hybrid.py:29-38`) silently returns a uniform `-log(vocab_size)` tensor when the file is missing or `None`. |
| **4** | Checkpoint resume is not exact (dataloader position & RNG states missing) | **CONFIRMED** | `save_ckpt()` (`checkpointing.py:48-68`) saves only `model`, `optimizer`, `step`, `epoch`, `config`. It omits `GradScaler` state, Python/NumPy/PyTorch/CUDA RNG states, dataloader batch index, and sampler shuffle state. `train.py:129-145` restarts `DataLoader(..., shuffle=True)` from batch `0` of `start_epoch`. |
