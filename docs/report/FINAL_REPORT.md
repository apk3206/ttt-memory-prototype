# TTT LLM Architecture — Final Project Report (Gate G3)

## 1. Overview & Goal
This project compares three ~31M-parameter causal language models on **TinyStories-v2** (`8,000`-token BPE vocabulary, `seq_len=256`) using **Kaggle 2× T4** GPUs:
1. **Causal Attention Baseline** (Gate G0 yardstick)
2. **Vanilla TTT-Linear** (MSE inner-loop reconstruction loss + mini-batch SGD updates, Gate G1)
3. **n-gram + TTT-Linear Hybrid** (gated logit interpolation with a static 8k bigram table, Gate G2)

---

## 2. Experimental Setup
- **Backbone:** `512` hidden size, `8` layers, `8` heads, SwiGLU (`1536` intermediate), RMSNorm, RoPE (`theta=10000`), tied embeddings (`~31.0M–31.7M` parameters).
- **Optimizer & Precision:** AdamW (`betas=(0.9, 0.95)`, decoupled `weight_decay=0.1` on 2D+ matrices only), cosine LR schedule with warmup (`min_lr_ratio=0.1`), gradient clipping `1.0`, `fp16` mixed precision on T4.
- **Data:** Non-overlapping `TinyStories-v2` chunks (`EpochChunks`), preventing train/val overlap leakage.

---

## 3. Method Summary
### 3.1 Vanilla TTT-Linear (`src/ttt/models/ttt_linear.py`)
Each attention head maintains fast weights $(W_1, b_1)$ updated inside the forward pass over mini-batches of size $K=16$ using the dual-form parallel formulation of LayerNorm + MSE reconstruction loss:
$$\ell(W, b; x_k, x_v) = \frac{1}{2} \|\text{LN}(x_k W + b) - (x_v - x_k)\|_2^2$$
with learnable per-token, per-head inner SGD step sizes $\eta$.

### 3.2 n-gram + TTT-Linear Hybrid (`src/ttt/models/ngram_ttt_hybrid.py`)
Combines the Vanilla TTT-Linear backbone logits with a static smoothed 8k bigram log-probability table (`data/ngram_tables/bigram_8k.npy`, `128 MB` `float16`) via a learned per-token scalar gate $\alpha = \sigma(W_g h + b_g)$:
$$\text{logits}_{\text{hybrid}} = (1 - \alpha)\,\text{logits}_{\text{TTT}} + \alpha\,\log P_{\text{bigram}}(x_{t+1} \mid x_t)$$

---

## 4. Results (`experiments/results.csv`)

| Model | Config | Params | Best Val Loss | Best Val PPL | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Static Bigram Floor** | `ngram_builder.py` | — | `3.7665` | `43.23` | Unigram/bigram sanity floor |
| **Attention Baseline** | `configs/baseline_attn.yaml` | `31,000,000` | `1.6460` | `5.23` | Step 47,750 (`token_match=60.0%`) |
| **Vanilla TTT-Linear** | `configs/ttt_linear.yaml` | `31,675,072` | **`1.3526`** | **`3.90`** | Step 31,320 (`token_match=65.2%`, `collapsed=0`) |
| **n-gram + TTT Hybrid** | `configs/ngram_ttt_hybrid.yaml` | `31,675,585` | `1.3843` | `4.00` | Step 25,000 (`4.06` PPL at step 31,000) |

### Test-Time Adaptation Across Sequence Position (`Vanilla TTT-Linear`)
Evaluated via `src/ttt/eval/long_context_eval.py` on TinyStories-v2 validation chunks (`seq_len=256`):
- `pos=  0`: `loss = 3.8495`
- `pos= 63`: `loss = 1.4201`
- `pos=127`: `loss = 1.8116`
- `pos=254`: **`loss = 1.0095`**

Loss drops sharply from token 0 to token 254 as the inner-loop fast weights adapt to the ongoing story context.

---

## 5. Figures
- `docs/report/val_loss_curves.png` — Validation loss curves across training steps.
- `docs/report/model_comparison_ppl.png` — Final validation perplexity comparison across all architectures.

---

## 6. Reproducibility & Demo
Run all unit tests, the memory/throughput demo, and figure generation from the repo root:
```bash
python -m unittest discover -s tests -v
python demo/long_context_demo.py --seq-lens 128 256 512 1024 --batch-size 1
python -m src.ttt.eval.generate_report_figures
```

---

## 7. Limitations & Future Work
- **Throughput vs. Attention:** At short sequences (`128–512`), the Python chunk loop in `TTTLinearLayer` has higher kernel-launch overhead than `F.scaled_dot_product_attention`; Triton/CUDA fused kernels or `torch.compile` would close this gap.
- **Frozen Scope (`frozen/`):** **TTT-E2E** (meta-learned outer initialization) and **GCTT** (4 inner-loop loss variants) remain intentionally frozen for post-G3 exploration.
