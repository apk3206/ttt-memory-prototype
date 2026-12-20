# TTT Memory Lab

A PyTorch research prototype comparing Transformer attention and Test-Time Training (TTT-Linear) on TinyStories. The project includes training scripts, reproducible evaluations and an interactive story generation demo.

The current study uses approximately 5.5M parameters per model. Attention achieved lower validation loss across all three seeds. The results cover a small training budget and a development dataset. A separate test set, learning rate study and delayed recall experiments remain future work.

## Results

Each model trained on 4.096 million target tokens per seed, using the same data and training settings across seeds 42, 123 and 2026.

| Metric | Attention | TTT-Linear |
| --- | ---: | ---: |
| Mean validation NLL | 3.2772 | 3.4539 |
| Additional validation NLL | 3.2869 | 3.4623 |
| Additional validation accuracy | 38.51% | 35.91% |
| Mean recorded training time | 94.9 s | 1,130.7 s |

The additional evaluation covers 524,288 targets per checkpoint. Windows may share stories. Training times include evaluation and checkpoint overhead and depend on the implementation and hardware.

See the [Stage 2 review](docs/research/STAGE2_REVIEW_AND_DEMO.md), [extended evaluation](docs/research/STAGE3_ACCURACY_PLAN.md) and [recorded results](experiments/stage2/). Earlier 31M results used different training recipes and are historical observations. They cannot establish a matched comparison.

## Run the demo

Install dependencies with `pip install -r requirements-demo.txt`, then place the tokenizer and checkpoint archives as described in the [demo guide](docs/research/STAGE2_REVIEW_AND_DEMO.md).

```bash
python -m streamlit run demo/teacher_demo.py
```

The demo generates stories with both checkpoints and displays token probabilities. Checkpoints and tokenized datasets are distributed separately. The [Stage 1 setup guide](docs/research/KAGGLE_STAGE1_README.md) explains the dataset bundle.

## Reproduce the study

- [Stage 1 notebook](notebooks/kaggle_stage1.ipynb) runs the initial pilot.
- [Stage 2 notebook](notebooks/kaggle_stage2.ipynb) runs the three seed comparison.
- [Stage 3 notebook](notebooks/kaggle_stage3_learning_rate.ipynb) prepares a learning rate study. Set `RUN_TRAINING` to `True` to start.
- `python -m tools.analyze_stage1` checks the recorded pilot metrics.
- `python -m tools.recheck_stage2` reloads the saved checkpoints and evaluates their original validation windows.
- `python -m unittest discover -s tests -v` runs the unit tests.

## Project files

`src/ttt/` contains models, training and evaluation code. `tools/` contains experiment runners and analysis tools. `experiments/` stores metrics and configurations. `docs/` contains the research reports and demo guide.

## Credits

TTT-Linear follows the work of Sun and colleagues. See [NOTICE.md](NOTICE.md) for references and attribution. The project adds its own training, evaluation and demonstration workflow.
