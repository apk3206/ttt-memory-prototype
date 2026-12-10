# TTT Memory Prototype

Causal language modeling on TinyStories (not classification). A 99% one-class score is a **collapsed** model, not a success.

## Status (5 Sep 2026)

See `RESULTS.md`. The folder `checkpoints/baseline-30m` (workspace root) is the **epoch-8** attention run: val PPL **~5.45**, token match **~59%**, not collapsed. Weights may be an unzipped folder `last/last/`; pack with `scripts/pack_ckpt.py` before loading on Windows.

**Do next:** resume that checkpoint with `--epochs 20 --dropout 0.05 --weight-decay 0.1` (AdamW L2 stays 0.1). Then matched **TTT-Linear 30M**. Do not resume attention weights into TTT.

## 30M attention baseline

| Setting | Value |
|---|---|
| Size | ~31M (512d, 8 layers, 8 heads, SwiGLU 1536, vocab 8k, dropout 0.1) |
| Optimizer | **AdamW** (β1=0.9, β2=0.95) + decoupled L2 `--weight-decay 0.1` / `--l2`. Cosine floor `--min-lr-ratio 0.1` |
| Regularization | Dropout `--dropout 0.1` from scratch; **0.05** when resuming a plateaued run. Do not stack a second L2 on the loss. |
| Schedule | cosine + warmup, gradient clip 1.0 |
| Data | non-overlapping TinyStories-v2 chunks; 10 epochs |
| Metrics | loss, perplexity, entropy, unique next-tokens, token match. Collapse is flagged |

```bash
python scripts/smoke_test.py
python scripts/train.py --epochs 10 --optimizer adamw --out checkpoints/baseline-30m
python scripts/compare_metrics.py
python -m streamlit run app.py
```

Open the Streamlit app to generate text and watch val curves. Sidebar switches attention vs TTT-Linear folders.

Old 17M checkpoints in `checkpoints/baseline/` and `checkpoints/ttt-linear/` are a different shape. Do not resume them into the 30M runs.

## Next task: TTT-Linear 30M (Colab T4)

Same width/depth/vocab as the attention run. Writes to `checkpoints/ttt-linear-30m`.

```bash
python scripts/train.py --mixer ttt_linear --epochs 10 --optimizer adamw --out checkpoints/ttt-linear-30m
```

On Colab T4 open `notebooks/colab_train_ttt_30m.ipynb` (T4 GPU). Copy the new folder back next to `baseline-30m`. Then `python scripts/compare_metrics.py`.

## Cloud GPU: Kaggle (use this, not Colab Drive)

Kaggle notebooks: `notebooks/kaggle_train_30m.ipynb` (resume attention) and `notebooks/kaggle_train_ttt_30m.ipynb` (new TTT run).

1. Create a Kaggle **Dataset** and upload `colab_upload.zip` + `checkpoints.zip` (the same two files already on Drive).
2. New Notebook → upload `kaggle_train_30m.ipynb` → **Add Input** that dataset.
3. Settings: **GPU T4**, **Internet ON**.
4. Run all. Expect `READY` then `Resumed ... step 31001`.
5. **Save Version** with output so you can download `last.pt` from `/kaggle/working/checkpoints/baseline-30m/`.

Do not use `notebooks/colab_train_30m.ipynb` on Kaggle (it mounts Google Drive).

Cursor Cloud Agents are CPU VMs. They cannot take over this CUDA training job.

Attention resume notebook: `notebooks/colab_train_30m.ipynb`.

1. Runtime → Change runtime type → **T4 GPU**.
2. Copy laptop `checkpoints/baseline-30m/last.pt` to Drive `MyDrive/ttt-prototype/checkpoints/baseline-30m/`.
3. Zip current `prototype/` to `MyDrive/ttt-prototype/prototype.zip` (needed for `--weight-decay`).
4. Run the notebook. Confirm resume of `last.pt`, `--epochs 10 --batch-size 2 --weight-decay 0.1`.
5. After Colab prints `epoch=... step=...`, stop any laptop trainer.

L2 is AdamW weight decay **0.1**. Raising it a lot makes weights smoother but **less** flexible and usually **worse** val loss while underfitting. Do not add a second L2 term on the logits.
