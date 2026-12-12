# Gensim Integration Feasibility Study (Phase 7)

**Experimental Branch:** `experiment/gensim-integration` (`b7035be`)  
**Implementation:** `src/ttt/data/gensim_prior.py`, `configs/ttt_linear_gensim.yaml`, `tests/test_gensim_ablation.py`

## Scientific Assessment
1. **Static Word2Vec/FastText Embeddings for Contextual LM:** **Not recommended** for replacing subword embeddings in causal language modeling; static embeddings do not model BPE subword composition or contextual polysemy and break apples-to-apples comparison with the 8k BPE Attention baseline.
2. **Gensim Word2Vec + Stopword Selective Write Prior (`keep_prior_8k.npy`):**
   - Trained `gensim.models.Word2Vec` on `400,000` training-only TinyStories-v2 tokens (`data/ngram_tables/keep_prior_8k.npy`: `shape=(8000,)`, `min=0.200`, `mean=0.767`, `max=1.000`).
   - **Additional Cost:** `+32,832` parameters across 8 layers (`importance` projection + `keep_logit`), `+32 KB` buffer (`keep_prior`), plus softmax write weighting per mini-batch.
   - **Limitation & Conclusion:** Selective write gating (`ttt_selective=True`) introduces extra hyperparameters (`importance`, `keep_logit`, `keep_prior`) and departs from standard Vanilla TTT-Linear. Keeping `ttt_selective=False` as the default control group preserves scientific clarity; `ttt_linear_gensim.yaml` remains isolated as an optional ablation.
