# Stage 1 review and Stage 2 decision

## Result

Both runs completed 250 steps and 1,024,000 target tokens with seed 42. They used the same reported training configuration, data hashes and 128 validation windows. The model sizes differ slightly.

| Step | Attention NLL | TTT NLL |
| --- | ---: | ---: |
| 50 | 5.9282 | 5.7425 |
| 100 | 5.0940 | 4.9931 |
| 150 | 4.6891 | 4.6573 |
| 200 | 4.5089 | 4.5138 |
| 250 | 4.4316 | 4.4530 |

Final attention PPL was 84.07 and TTT PPL was 85.88. TTT minus attention NLL was +0.02134. TTT led early and attention finished slightly ahead. One seed and a short training horizon cannot establish a reliable advantage.

Recorded elapsed time was 26.82 s for attention and 308.69 s for TTT, about 11.51 times as long. These timings include validation and some checkpoint overhead. They are not isolated kernel benchmarks. GPU model and peak VRAM were not recorded in the supplied metrics. The last-step skip flag is not a count of all skipped updates.

## Evidence

The JSON specs agree on training settings, seed, budget and data hashes. The train, validation and tokenizer hashes match the local files. The supplied checkpoint archives contain matching mixer names and best-loss metadata when inspected using pickle opcodes without executing the pickle. A fresh checkpoint evaluation is still needed to verify the predictions independently. The code and GPU environment of the exact Kaggle run were not independently captured.

The versioned evidence is in experiments/stage1/attention and experiments/stage1/ttt. The older experiments/pilot_results.csv is a separate local pilot and should not be used as Stage 1 evidence.

Run the evidence checks from the repository root.

```bash
python -m tools.analyze_stage1
```

Optional local checkpoint archive inspection accepts --checkpoint-dir PATH. Archive names can have browser-added suffixes and should be identified by their metadata.

## Next task

Run the matched Stage 2 study using notebooks/kaggle_stage2.ipynb. Attach the same Stage 1 Kaggle dataset, enable one GPU and review the notebook settings. Set RUN_TRAINING to True to start. Defaults are 1,000 steps, seeds 42, 123 and 2026, and 4,096,000 target tokens per model per seed. This is six runs. The notebook resumes from saved run folders when available.

The schedule restarts from initialization for the longer budget. Keep the same hardware and precision across pairs. Save the notebook version with outputs and download final_by_seed.csv, paired_nll.csv, and each run's spec.json and metrics.jsonl. Preserve checkpoints in Kaggle outputs or an artifact store. Do not commit large checkpoints or raw datasets to Git.

At the observed Stage 1 rate, a rough linear extrapolation gives about 21 minutes per TTT run and 2 minutes per attention run. Actual time depends on GPU, load, evaluation frequency and checkpointing. Monitor the first pair before committing the full quota.

Compare final-step paired NLL across seeds and report mean and standard deviation. Three seeds give limited uncertainty estimates. The validation subset has been used for development. Reserve a separate document-level test set before any final performance claim. This experiment measures language modeling quality. Delayed recall, streaming equivalence and selective-write ablations remain subsequent work.

## Reproducibility limits

The runner reports consumed target tokens, including attempts where mixed-precision updates might have been skipped. It records only the last skip flag at each evaluation. Add a cumulative skipped-update counter, hardware and software metadata before the final study. Stage 2 reuses the fixed validation windows and is exploratory.
