# TTT Memory Prototype (`ttt-llm-project`)

Benchmarked comparison of **Causal Attention Baseline** vs **Vanilla TTT-Linear (MSE inner loss + SGD inner updates)** vs **n-gram + TTT Hybrid** on TinyStories-v2 (~31M parameters, Kaggle 2× T4).

## Results Summary (`experiments/results.csv`)

| Model | Params | Best Val Loss | Best Val PPL | Status |
| :--- | ---: | ---: | ---: | :--- |
| **Attention Baseline** | 31,000,000 | 1.6460 | 5.23 | Gate G0 Locked |
| **Vanilla TTT-Linear** | 31,675,072 | **1.3526** | **3.90** | **Gate G1 Passed** |
| **n-gram + TTT Hybrid** | 31,675,585 | 1.3843 | 4.00 | Gate G2 Recorded |

Full report: [docs/report/FINAL_REPORT.md](docs/report/FINAL_REPORT.md)

## Quickstart & Exact Reproduce Commands

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v

# 1. Attention Baseline (Gate G0)
torchrun --standalone --nproc_per_node=2 -m src.ttt.training.train --config configs/baseline_attn.yaml --override configs/kaggle_2xT4.yaml

# 2. Vanilla TTT-Linear (Gate G1)
torchrun --standalone --nproc_per_node=2 -m src.ttt.training.train --config configs/ttt_linear.yaml --override configs/kaggle_2xT4.yaml

# 3. n-gram + TTT Hybrid (Gate G2)
python -m src.ttt.data.ngram_builder --train-data prototype/data/tinystories-v2/train.npy --val-data prototype/data/tinystories-v2/validation.npy --out data/ngram_tables/bigram_8k.npy
torchrun --standalone --nproc_per_node=2 -m src.ttt.training.train --config configs/ngram_ttt_hybrid.yaml --override configs/kaggle_2xT4.yaml

# 4. Evaluate, Demo & Report Figures (Gate G3)
python -m src.ttt.eval.eval_loss --config configs/ttt_linear.yaml --ckpt checkpoints/ttt_linear_30m/last.pt
python demo/long_context_demo.py --seq-lens 128 256 512 1024 --batch-size 1
python -m src.ttt.eval.generate_report_figures
```

## Project Structure

- `configs/` — `baseline_attn.yaml`, `ttt_linear.yaml`, `ngram_ttt_hybrid.yaml`, `kaggle_2xT4.yaml`
- `src/ttt/` — Canonical modular package (`models/`, `data/`, `training/`, `eval/`, `utils/`)
- `tests/` — 14 unit & smoke tests (`test_positional_encoding`, `test_attention_baseline`, `test_ttt_linear`, `test_ngram_hybrid`, `test_eval_and_ckpt`)
- `notebooks/` — Kaggle & analysis notebooks (`kaggle_data_prep`, `kaggle_train_baseline`, `kaggle_train_ttt_linear`, `kaggle_train_hybrid`, `kaggle_eval_and_bench`, `analysis`)
- `demo/` — `long_context_demo.py` (memory & throughput scaling across all 3 models)
- `experiments/` — `results.csv` and `EXPERIMENT_LOG.md`
- `docs/` — `decisions.md`, `project_plan.docx`, `report/FINAL_REPORT.md`, and generated PNG figures
- `frozen/` — Scope-frozen concepts (`ttt_e2e/`, `gctt/`) untouched until after Gate G3

## Kaggle experiments

- [Stage 1 review](docs/research/STAGE1_REVIEW.md)
- [Stage 1 notebook](notebooks/kaggle_stage1.ipynb)
- [Stage 2 multi-seed notebook](notebooks/kaggle_stage2.ipynb)

Attach the Stage 1 dataset bundle to the Stage 2 notebook. Set `RUN_TRAINING` to `True` after reviewing the GPU budget.

## Teacher demo

See the [Stage 2 review and demo guide](docs/research/STAGE2_REVIEW_AND_DEMO.md) for the results, checkpoint setup and Stage 3 tasks. Launch the live app from the repository root with `python -m streamlit run demo/teacher_demo.py` after installing `requirements-demo.txt` and placing the Stage 2 checkpoints and tokenizer as described in the guide.

The [additional evaluation and training plan](docs/research/STAGE3_ACCURACY_PLAN.md) includes the larger validation study and the [Stage 3 Kaggle notebook](notebooks/kaggle_stage3_learning_rate.ipynb).
