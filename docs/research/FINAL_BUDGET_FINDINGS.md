# Final-budget tuning and GPU profile review

The exports were located in the workspace folder finalstage. The tuning summary records eight seed-42 runs at 1,000 steps and 4,096,000 target tokens per run.

| Base learning rate | Attention NLL | TTT NLL |
| --- | ---: | ---: |
| 0.0006 | 3.00554 | 3.13278 |
| 0.0009 | 2.89692 | 2.99709 |
| 0.0012 | 2.85832 | 2.93434 |
| 0.0015 | 2.93123 | 2.88105 |

Attention's best observed setting is 0.0012. TTT's is 0.0015. The difference between their best validation NLLs is 0.02273 nats, equivalent to approximately 2.3% higher perplexity for TTT. These are selected single-seed development results. The earlier Stage 6 advantage compared TTT against attention at 0.0006. It does not survive comparison with the stronger attention setting in this search.

Both models improved relative to the original 0.0003 recipe. TTT has improved in loss, but no implementation speed improvement was included in these notebooks. TTT's best rate is still at the upper boundary. A short additional bracket at 0.0018 and 0.0021 for both models, at the same 1,000-step budget, is a reasonable optional search extension. Record unstable runs too. Freeze selected rates and confirm on fresh seeds before making comparative claims. There is no guarantee further tuning will reverse the result.

## Measured speed

| Tesla T4 profile | Attention | TTT |
| --- | ---: | ---: |
| Median optimizer step including accumulation | 0.05938 s | 1.06657 s |
| Training targets per second | 68,978 | 3,840 |
| Forward and loss, separately measured | 0.02413 s | 0.33768 s |
| Backward, separately measured | 0.03396 s | 0.71711 s |
| Optimizer, separately measured | 0.00321 s | 0.00457 s |
| Peak allocated GPU memory | 270.8 MiB | 338.2 MiB |

The isolated step ratio is about 17.96. Backward accounts for about 68% of TTT's separately measured phase total. Phase times use extra synchronization and should not be equated exactly with the independent whole-step measurement. Training-run elapsed times include evaluation and checkpoint I/O, so their approximately 11-fold ratio measures a different workload.

The profiler used random initial weights, repeated real-data batches resident on the GPU, batch size 4, accumulation 4, length 256 and fp16 autocast. It measures training computation. It does not establish trained-model generation latency or total production throughput.

The attention operator table includes efficient-attention backward and a CUTLASS attention kernel. TTT's two-step instrumented capture contains 21,762 aten::mul calls, 10,929 aten::sum calls, 20,344 aten::copy_ calls and 9,152 aten::bmm calls. This is consistent with many small operations and costly differentiation through the recurrent fast-weight updates. The code processes 16 dependent chunks per layer. Profiling changes timing substantially, and operator tables include overlapping annotations and kernel rows. Percentages above 100% in annotation rows must not be interpreted as a valid allocation of runtime.

## Changes to prioritize

1. Benchmark torch.compile on the unchanged computation, beginning with default mode. Measure compilation separately and inspect graph breaks. Compare eager and compiled outputs, loss and gradients before trusting a speed result. Then evaluate reduce-overhead mode if compatible. Kernel fusion and lower Python overhead directly address the observed operation pattern. Apply the same options to attention for fair comparison.
2. Benchmark batch/accumulation pairs 4/4, 8/2 and 16/1. The effective batch remains 16. Larger operations can improve utilization and reduce repeated launches. Preserve optimizer-step token budgets. Dropout and numerical reduction order can change trajectories, so establish loss behavior as well as throughput. The measured memory usage suggests this experiment is worth trying, but actual peak use must be checked.
3. If compilation leaves the main cost intact, implement a fused TTT chunk operation with a verified backward pass. Prioritize normalization, its inner-loss gradient and the fast-weight update. Preserve float32 reductions where necessary and test against the current implementation. This is substantial engineering work, with no guaranteed speedup.
4. Treat cached masks and removal of redundant casts as secondary optimizations. The optimizer phase is below 1% of the TTT phase total, so changing optimizers cannot resolve the main gap. Dropping precision indiscriminately or detaching fast weights changes numerical behavior or the learning objective.
5. Keep chunk size 16 while measuring semantics-preserving optimizations. Testing 32 or 64 is an architecture/training ablation requiring fresh quality evaluation. Validate partial-chunk state and token-by-token generation before claiming efficient streaming.

Accuracy work should use the tuned attention baseline, fresh-seed confirmation and a document-level held-out test. A longer matched training budget and delayed-recall evaluation can follow. Neither speed optimizations nor a different learning rate establish a general TTT advantage.

PyTorch describes compiler fusion and its tradeoffs in the [performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) and [torch.compile reference](https://docs.pytorch.org/docs/stable/generated/torch.compile.html). Compatibility and performance must be checked on the recorded Kaggle environment.

This review checks exported metadata and reported metrics. Validation NLL has not been independently recomputed in this turn. No speed improvement has yet been implemented or measured.
