# Stage 2 review and teacher demo

## Verified results

Six runs completed 1,000 steps and 4,096,000 target tokens each. Attention and TTT used the same reported training settings, data hashes and validation sample. The model sizes were 5,458,176 and 5,530,960 parameters.

| Seed | Attention NLL | TTT NLL | TTT minus attention |
| --- | ---: | ---: | ---: |
| 42 | 3.2853 | 3.4475 | 0.1621 |
| 123 | 3.2708 | 3.4538 | 0.1829 |
| 2026 | 3.2753 | 3.4605 | 0.1852 |
| Mean | 3.2772 | 3.4539 | 0.1768 |

Sample standard deviation of NLL across seeds was 0.0074 for attention and 0.0065 for TTT. Mean recorded elapsed time was 94.9 seconds and 1,130.7 seconds respectively. These times include evaluation and checkpoint work. The timing ratio was approximately 11.9 on the recorded runs.

The six checkpoint archives were matched to their model and loss metadata, and their SHA256 hashes were recorded. Local CUDA evaluation of each saved best checkpoint on the original 32,768 validation targets differed from its recorded NLL by at most 0.000042. See `experiments/stage2/recheck.json` and `manifest.json`.

Attention had lower validation loss for every seed in this experiment. The validation sample was used during development and checkpoint selection. A separate test split is still needed for a final quality claim. These runs measure language modeling and do not establish delayed recall performance.

## Live demonstration

From the repository root on the original computer, run

```powershell
& './prototype/.venv-data/Scripts/python.exe' -m streamlit run demo/teacher_demo.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. Show the experiment results, select Live generation, enter a story prompt, and generate with both models. The app loads the Stage 2 checkpoints and shows next token probabilities and elapsed generation time. Each step recomputes the prefix within 256 tokens. Generation timings include sampling and are not a controlled speed benchmark.

The checkpoints must be in the sibling `stage_2` directory, or set `TTT_STAGE2_CHECKPOINT_DIR` to their directory. Archive names and hashes are in `experiments/stage2/manifest.json`. The tokenizer must be at `prototype/data/tokenizer/tokenizer.json`. These files are available in the original workspace. On another computer, install `requirements-demo.txt`, obtain the tokenizer from the Stage 1 dataset and download the matching checkpoint archives from the Stage 2 Kaggle outputs. Load only checkpoints from the project's trusted training runs.

## Suggested presentation

1. Explain the goal of comparing attention with a model that updates its internal weights as it reads a sequence.
2. Show the validation curves and the three paired results. Explain the token budget and the difference in runtime.
3. Generate a story from a new prompt using both models. Point out the actual next token probabilities.
4. Explain the next experiment on delayed recall and the current limits of streaming inference.

## Stage 3 tasks

1. Fix streaming across partial mini-batches. Preserve the pending tokens and mini-batch phase, then compare full prefix and streamed logits at several split points. Deliver a documented state format and matching measurements.
2. Build a synthetic recall dataset with random key and value pairs, multiple associations and varying delays. Use disjoint training and test seeds and report chance accuracy. Train both models with the same task and token budget. Deliver accuracy by delay with uncertainty across seeds.
3. Compare vanilla TTT, a causal write gate, and a forgetting gate. Match data and training budgets. Record validation loss, recall accuracy, runtime and memory use.
4. Reserve a document level test split and evaluate selected checkpoints once. Record data hashes, software versions, hardware and skipped updates. Prepare the final report with limitations and negative results.
