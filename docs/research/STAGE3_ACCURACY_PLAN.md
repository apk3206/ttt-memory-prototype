# Additional evaluation and the next training study

## What changed

The live demo now displays token IDs, vocabulary pieces, visible spaces and probabilities from the model's full distribution. Generation excludes padding, unknown and start tokens, and stops at the end token. The displayed probability is measured before sampling or temperature scaling.

The six Stage 2 checkpoints were evaluated in float32 on 2,048 additional validation windows. The evaluation uses 524,288 targets per checkpoint and excludes the 128 windows used for Stage 2 selection. The windows can share stories, so this remains a development evaluation.

| Metric, mean across three seeds | Attention | TTT |
| --- | ---: | ---: |
| NLL | 3.2869 | 3.4623 |
| Perplexity | 26.76 | 31.89 |
| Next token accuracy | 38.51% | 35.91% |
| Expected calibration error, 10 bins | 0.0082 | 0.0069 |

TTT minus attention NLL was +0.1754. The exploratory paired bootstrap interval was [0.1621, 0.1837]. The interval resamples three seeds and shared windows. It does not account for stories shared across windows or provide a final test estimate.

Results and individual window measurements are in `experiments/stage2/extended/`. The evaluation used a GTX 1650 Ti. To repeat it from the repository root, use the project's Python environment.

```powershell
& './prototype/.venv-data/Scripts/python.exe' -m tools.evaluate_stage2_extended --windows 2048 --device cuda --output experiments/stage2/extended_repeat
```

## Next training task

Run `notebooks/kaggle_stage3_learning_rate.ipynb` with the existing Stage 1 dataset and a GPU. Set `RUN_TRAINING` to `True` when ready. It compares learning rates 0.00015, 0.0003 and 0.0006 for each model, with 500 steps per trial and seed 42. The notebook records the configuration, loss and runtime for each trial.

Choose a learning rate for each model using the pilot validation results. Repeat the selected settings with seeds 42, 123 and 2026 at the same 1,000 step budget. Record the complete search and compare the paired results. The pilot has not been run yet, so a quality improvement remains a hypothesis.

Then evaluate the selected models on fresh documents with a recorded source revision and a check for overlap with training and validation. Add the delayed recall experiment and repair streaming across partial mini-batches before making long context memory claims.
