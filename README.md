# TTT Memory Prototype (`ttt-llm-project`)

6-week benchmarked comparison of **Causal Attention Baseline** vs **Vanilla TTT-Linear (MSE inner loss + SGD inner updates)** vs **n-gram + TTT Hybrid** on TinyStories-v2 (~31M parameters, Kaggle 2× T4).

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Train or Evaluate (Config-Driven)

```bash
# Attention Baseline (Gate G0 yardstick)
python -m src.ttt.training.train --config configs/baseline_attn.yaml --override configs/kaggle_2xT4.yaml

# Vanilla TTT-Linear (Gate G1 target)
python -m src.ttt.training.train --config configs/ttt_linear.yaml --override configs/kaggle_2xT4.yaml

# Evaluate a checkpoint
python -m src.ttt.eval.eval_loss --config configs/baseline_attn.yaml --ckpt checkpoints/baseline_attn_30m/last.pt
```

## Project Structure

- `configs/` — Experiment YAML configs (`baseline_attn.yaml`, `ttt_linear.yaml`, `kaggle_2xT4.yaml`, `ngram_ttt_hybrid.yaml`)
- `src/ttt/` — Canonical modular implementation (`models/`, `data/`, `training/`, `eval/`, `utils/`)
- `tests/` — Unit & smoke tests (positional encoding, causal attention, vanilla TTT-Linear inner MSE & outer backward, eval/ckpt)
- `experiments/` — `results.csv` and `EXPERIMENT_LOG.md`
- `notebooks/` — `kaggle_train.ipynb` and `analysis.ipynb`
- `frozen/` — Scope-frozen concepts (`ttt_e2e/`, `gctt/`) untouched until after Gate G3
- `docs/` — `decisions.md` and `report/`
- `prototype/` — Earlier standalone prototype & `baseline-30m` TinyStories-v2 logs (**val_loss 1.646 / val_ppl 5.23**)
