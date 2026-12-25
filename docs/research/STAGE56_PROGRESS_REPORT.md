# Progress through Stage 6

The uploaded Stage 5 summary contains four completed 500-step trials. Stage 6 contains six completed 1,000-step trials, with 4,096,000 target tokens per run. These are development validation results. Independent checkpoint re-evaluation and a held-out document test remain outstanding.

| Stage 5 base learning rate | Attention NLL | TTT NLL |
| --- | ---: | ---: |
| 0.0009 | 3.38045 | 3.39619 |
| 0.0012 | 3.48691 | 3.30347 |

Across the recorded Stage 3 and 5 search, attention's best 500-step result uses 0.0009 and TTT's uses 0.0012. Stage 6 instead uses 0.0006 for attention and 0.0015 for TTT. The supplied pilot summaries do not document that selection. Learning-rate preferences can change with training duration, so the 500-step optimum need not be the 1,000-step optimum. A comparison at the final training budget is needed.

| Stage 6 seed | Attention NLL | TTT NLL |
| --- | ---: | ---: |
| 42 | 3.00554 | 2.88105 |
| 123 | 3.00219 | 2.90982 |
| 2026 | 3.00969 | 2.90641 |
| Mean | 3.00580 | 2.89909 |

TTT is lower by approximately 0.10671 nats under these selected recipes. This corresponds to about 10.1% lower geometric-mean perplexity. Mean recorded elapsed time is approximately 97.1 seconds for attention and 1,110.9 seconds for TTT, a ratio of 11.4. These timings include evaluation and checkpoint writes and are not isolated GPU throughput measurements.

## Why speed remains poor

The attention layer calls PyTorch scaled_dot_product_attention. Its backend can use optimized GPU kernels, depending on hardware, dtype and inputs. The actual backend has not been profiled in the supplied experiments.

TTT processes a 256-token sequence in 16-token chunks. Its forward method loops through 16 dependent updates per layer, or 64 chunk iterations across four layers. Each chunk performs several matrix multiplications, triangular masks, normalization, reduction operations and fast-weight updates. This produces many small GPU operations. Later chunks depend on earlier fast weights, limiting parallel execution along the sequence.

The inner normalization-gradient calculation explicitly converts tensors to float32. This supports numerical stability but adds arithmetic, conversions and memory traffic. Outer training also differentiates through the update computation. These code properties are plausible bottlenecks. A GPU profile is needed to quantify their contributions.

At 256 tokens, attention's quadratic sequence cost is relatively small. Linear sequence scaling does not guarantee lower latency at this length. The project has not measured a context length at which this TTT implementation becomes faster.

The browser and teacher demos recompute prefixes. They do not establish the latency of a production incremental decoder. Efficient comparisons require both correct persistent TTT state and an attention KV cache.

## Remaining weaknesses and remedies

1. Complete the tuning record. At the same 1,000-step budget, compare both models across 0.0006, 0.0009, 0.0012 and 0.0015 with one development seed. Preserve every trial. Then lock one rate per model and confirm with fresh seeds. Existing matching trials can be retained with their provenance.
2. Reserve a document-level test set. Pin its source revision, exclude training and validation duplicates, and retain document identities. Existing validation windows may share stories. Stop tuning against the final test set.
3. Independently reload the selected checkpoints and recompute losses. Archive exact code revision, data and checkpoint hashes, GPU model, package versions and full notebook outputs. Stage 4 reused Stage 2 checkpoint hashes, so file provenance deserves particular attention.
4. Profile computation. Measure forward, backward and optimizer time separately from validation and disk writes. Warm up kernels, synchronize CUDA around measurements, report medians over repeated trials and record peak GPU memory. Compare identical batch sizes, lengths and precision.
5. Verify streaming semantics before relying on them. The current state contains fast weights and bias, while each forward call restarts the within-chunk schedule. Arbitrary token-by-token calls can differ from full-sequence processing. Test splits at 1, 7, 15, 16 and 17 tokens, including document resets, before implementing a buffered partial-chunk state.
6. Optimize only after profiling. Evaluate torch.compile, reduce repeated mask construction, and examine opportunities to fuse normalization and update operations. Check output and gradient parity after each change. Increasing the TTT chunk size changes the learning computation and requires a new controlled experiment.
7. Add a synthetic delayed-recall study with distractors and variable distances. Include attention and simple baselines, separate generated train and test examples, and report retrieval accuracy by distance. This can test memory behavior directly. It does not guarantee a TTT advantage.

## Current completion level

Completed work includes a functioning small-model training pipeline, attention and TTT implementations, multi-seed development runs, an initial learning-rate search, saved checkpoints and demonstrations. The major remaining work packages are final-budget tuning, independent evaluation on held-out documents, speed profiling and optimization, and validated memory experiments. A meaningful percentage cannot be assigned until the thesis acceptance criteria are fixed.

The immediate priority is the controlled final-budget comparison and the GPU profile. Further scaling before these checks would consume GPU time without resolving the main uncertainties. The present evidence supports a working research prototype with promising TTT validation quality under selected settings. It does not establish a general quality or speed advantage.
