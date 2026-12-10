# Attention 30M results (teammate brief)

Causal LM on TinyStories-v2. **Do not read `token_match` as classification accuracy.** ~55–60% next-token match is healthy; ~99% would be collapse.

## What is on disk now

Real run log: `D:\new_llm_architecture-main\checkpoints\baseline-30m\metrics.jsonl`  
Weights: unzipped PyTorch zip at `checkpoints/baseline-30m/last/last/` (pack to `last.pt` before `torch.load` on Windows).

| Metric | Step 31k (old laptop) | This folder (epoch 8 / step 53,250) |
|---|---|---|
| Val loss | ~2.29 | **~1.69** |
| Val PPL | ~10.5 | **~5.45** |
| Token match | ~51% | **~59%** |
| Collapse | off | off |

Best val in this log: **loss 1.646 / PPL 5.23 / token_match 0.60** at step 47,750 (epoch 7). Epoch-mean train loss at epoch 7 is **1.56** vs val **~1.72**. That is a **small gap**, not a collapsed model and not a “need 99% accuracy” problem.

Raising L2 above 0.1 would usually **worsen** val PPL here. L2 is already AdamW `--weight-decay 0.1` on matrices only.

## Fit recipe (continue from this checkpoint)

Plateau after epoch 7–8 is mostly **cosine LR dying** plus **dropout 0.1**, not missing L2.

Resume **20 epochs** (same AdamW, same L2 0.1, **dropout 0.05**, cosine floor 10% of peak):

```bash
cd prototype
python scripts/pack_ckpt.py --src ../../checkpoints/baseline-30m/last --dest ../../checkpoints/baseline-30m/last.pt
python scripts/train.py --epochs 20 --optimizer adamw --weight-decay 0.1 --dropout 0.05 --min-lr-ratio 0.1 --beta2 0.95 --batch-size 2 --grad-accum 2 --out checkpoints/baseline-30m --resume ../../checkpoints/baseline-30m/last.pt
```

On Kaggle use `notebooks/kaggle_train_30m.ipynb` cell 2 with `--epochs 20 --dropout 0.05`.

Do **not** resume this attention `last.pt` into TTT-Linear.

## GitHub

Push code (`prototype/` scripts, `tttmem`, notebooks, this file). **Do not** git-add `last.pt` (~376 MB; GitHub limit 100 MB). Share weights via Kaggle Output or Drive.
