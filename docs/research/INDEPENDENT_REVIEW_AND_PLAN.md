# TTT research review and execution plan

## Decision

Keep the existing TTT-Linear implementation as a small-scale replication candidate. Establish a reproducible, matched comparison before claiming a memory advantage. The next research question is whether a causal learned write gate improves delayed associative recall at a fixed token and parameter budget. Treat this as an empirical hypothesis. Related selective-memory methods already exist.

## Scope and evidence

Reviewed the linked GitHub main page, the local checkout at 3d016bb94400fbb9c44c6588eef22c772dfb22b2 on integration/verified-ttt-research, the supplied plan and four papers plus the Russian Titans translation, and the pasted review and code inventories. Local origin/main is 4d4fbdedf898eedd5950beb3c80e863ebdc92a00. The public main README and local integration branch differ. Remote refs were not freshly fetched. No push or merge was performed.

The pasted reviews are hypotheses. Their percentages of originality are not measurements. Their statements about completed training and historical results are not independently reproduced here. Existing checkpoints and original training logs need provenance checks before they can support a paper.

## Findings and corrections

| Priority | Evidence | Action |
| --- | --- | --- |
| P0 | ttt_linear.py normalized selective writes with softmax across a complete mini-batch. Future token scores affected earlier outputs. | Replaced with independent 2*sigmoid scores. Prefix perturbation diagnostic changed from 8.97e-5 maximum difference to zero on the seeded CPU example. Added test_causality.py. Retrain selective models after this change. |
| P0 | Streaming state contains only W,b. Calls restart mini-batch phase and commit partial chunks. | Diagnostic with split at 13 and mini-batch 8 differs from full pass by 0.00747 vanilla and 0.00358 selective. Aligned split at 16 matched in the same test. Restrict comparisons to aligned boundaries until pending tokens, phase and gradients are implemented and tested. |
| P0 | eval_loss.py averaged batch perplexities. | Changed to exp(mean loss), with equal-size batches. Use summed NLL divided by valid target count for variable lengths and masks. |
| P0 | results.csv mixes an old attention snapshot, a reported TTT full evaluation and a hybrid best step. GPU hours are zero. | Mark as historical. Recover checkpoint hashes, exact code/config, split hashes, token counts and selection rules. Re-evaluate all checkpoints with one evaluator and retrain matched models. |
| P0 | long_context_eval.associative_recall_eval uses the same fixed key and value every trial. | Replace with random held-out key-value pairs and multiple associations. Exclude keys and values from distractors. Evaluate query accuracy over many trials and include chance and no-memory controls. |
| P0 | EOS reset occurs after the entire window if any EOS is present. | This does not isolate boundaries inside windows and can discard later document state. Split per document or per row at EOS and mask cross-document targets. Test interior boundaries and heterogeneous batches. |
| P0 | Attention has no KV cache in stateful evaluation. update_memory=False disables TTT writes and changes its read computation. | Use full-prefix or properly cached attention and explicitly describe context available to each model. Treat no-update as an intervention, not a separately trained baseline. |
| P1 | train.py saves RNG from rank zero only, restores only some run settings, and uses local rank for sharding. CPU DDP is not wrapped. | Limit exact-resume claims to tested single-process CPU conditions. Add per-rank RNG, global rank, config/data fingerprints and distributed resume tests. |
| P1 | generate() feeds one token per call and restarts mini-batch phase. max_new_tokens=0 still emits a token in the TTT path. | Fix streaming semantics and zero-token edge case before using generated samples as evidence. Check RoPE bounds beyond max_seq_len. |
| P1 | keep_prior is nonpersistent and missing prior files are silently ignored. | Save the prior and its hash in checkpoint metadata. Fail on missing or incompatible required artifacts. Verify prior and tokenizer provenance. |
| P1 | Hybrid mixes logits with bigram log probabilities and stores a dense 8k by 8k table. | Compare probability mixtures and gate statistics only after the core study. Report the roughly 128 MB fp16 table and smoothing. Keep counts train-only. |
| P1 | benchmark_suite builds random models and may allow a uniform bigram fallback. | Label as a smoke benchmark. Load trained checkpoints for quality claims and require a real table for hybrid experiments. |

## Paper map

- Titans, arXiv 2501.00663, introduces neural memory with surprise-based updates, forgetting and attention integration. The Russian attachment is a translation of the same work. Selective writing overlaps this research family.
- Sun et al., arXiv 2407.04620, is the closest source for TTT-Linear. The repository uses learned projections, normalized reconstruction and mini-batch updates. Check numerical parity with the official implementation before calling it a faithful replication.
- Sun et al., arXiv 2310.13807, develops the nested learning interpretation and connections to attention. The linear-attention equivalence requires specific assumptions.
- Tandon et al., arXiv 2512.23675, uses next-token adaptation with sliding-window attention and meta-learning. The frozen stub does not implement or validate the full method.
- The original six-week plan targets a baseline, TTT and a hybrid. Retain that deliverable as the minimum project. Add the selective-write study after the evaluation is trustworthy.

## Research protocol

1. Freeze data and environment. Record the TinyStories source revision, tokenizer hash, document splits, token counts, duplicate checks, package versions and Git SHA. Reserve a test split at document level. Existing manifest uses revision main, so pin a revision for future preparation.
2. Validate causality, padding, inner gradients against autograd, alignment and checkpoint round trips. Add training-mode causality with dropout controlled. Add selective tests with nonuniform prior. Compare against upstream on a tiny deterministic example.
3. Train attention and vanilla TTT with identical data order, tokenizer, sequence length, effective batch, tokens, optimizer schedule and evaluation. Record parameter counts, actual tokens and wall-clock GPU hours. Equal tokens and equal compute are separate comparisons.
4. Use validation for checkpoint selection. Evaluate the selected checkpoint once on held-out test. Report NLL, exp(NLL), uncertainty over at least three seeds if resources permit, and per-document bootstrap intervals separately from seed variability.
5. Add a learned write gate with keep fixed at one. Compare vanilla, write-only, keep-only and combined variants. Compare learned gate to a constant gate with matched average write magnitude and to a parameter-matched control. Start without Gensim. Test whether gains survive seeds and held-out data.
6. Evaluate delayed recall with randomly sampled distinct keys and values, variable distractor lengths and multiple pairs. Report accuracy by delay, confidence intervals and chance. Evaluate natural text length extrapolation at 256, 512, 1024 and 2048 with identical target tokens. TinyStories concatenations alone do not prove long-document memory. Compare real long documents where available.
7. Measure throughput and peak allocated VRAM with warm-up and CUDA synchronization on the same GPU and precision. Separate prefill, decoding and training. Include state size and any attention cache. Report failures and negative results.
8. Write a thesis-style report with question, related work, exact protocol, limitations, results and reproducibility instructions. Keep E2E and GCTT for later work unless the core study succeeds.

## First execution

From the inner repository root on Windows PowerShell:

```powershell
$python = "./prototype/.venv-data/Scripts/python.exe"
& $python -m unittest discover -s tests -v
& $python -m tools.audit_invariants
```

The local environment was used for verification. On a fresh machine create a Python environment and install requirements first. The audit tool prints differences and does not assert unaligned equivalence.

Run a short single-GPU pilot with fresh output folders. The trainer automatically resumes if last.pt exists. Change the output names for each new run.

```powershell
& $python -m src.ttt.training.train --config configs/baseline_attn.yaml --override configs/pilot_single_gpu.yaml --device cuda --max-steps 100 --ckpt-every 100 --out checkpoints/pilot_attn_s42 --log-csv experiments/pilot_results.csv
& $python -m src.ttt.training.train --config configs/ttt_linear.yaml --override configs/pilot_single_gpu.yaml --device cuda --max-steps 100 --ckpt-every 100 --out checkpoints/pilot_ttt_s42 --log-csv experiments/pilot_results.csv
```

These commands are smoke pilots. For a full study remove max-steps and set a common explicit budget and schedule. The current trainer computes schedule length from epochs even with max-steps, logs the config as runtime and evaluates a small validation subset. Fix those before producing headline results. Pilot results are not selected-checkpoint test metrics.

## Hardware

Local CUDA detection reported GTX 1650 Ti, 4 GiB, PyTorch 2.6.0+cu124. Use the local card for unit tests and short small models. Start with batch 4, accumulation 4, length 256 and the shared 4-layer pilot override. Reduce batch and increase accumulation proportionally on out-of-memory. Use one T4 on Colab or Kaggle for straightforward runs; use two only after validating DDP and effective batch. Measure memory and time before committing to 30M runs. T4 uses fp16 with scaling; do not assume native bf16. Store large artifacts outside Git and record hashes.

## Suggested six-week sequence

- Week 1: preserve historical artifacts, fix causal and streaming tests, repair evaluator and pin data.
- Week 2: run matched short pilots, check loss curves and resource costs, freeze protocol.
- Week 3: run matched baselines across seeds within the measured budget.
- Week 4: train write-only and keep-only variants and constant-gate controls.
- Week 5: evaluate delayed recall and length extrapolation, measure speed and memory.
- Week 6: run the held-out test once, assemble figures and report, leave time for reruns.

## Verification performed

The original 33 CPU tests passed. After the two code changes, 34 tests passed. The new causality test covers vanilla and selective TTT in evaluation mode. A two-step CPU smoke run completed for both architectures using the existing tokenized data. Its losses near 9 are initialization smoke results and carry no research significance. The full historical training runs and paper-level results have not been reproduced.

## Additional GPU pilot evidence

A 10-step run on the local GTX 1650 Ti completed for both models with configs/pilot_single_gpu.yaml. Attention had 5,458,176 parameters and validation loss 8.9186. TTT had 5,530,960 parameters and validation loss 8.9548. These are early smoke values over the configured validation subset. They provide no evidence of a quality advantage. Each step uses four microbatches of four sequences of length 256. Full checkpoints and logs are in the sibling review_work directory.

## References

- [TTT-Linear paper](https://arxiv.org/abs/2407.04620)
- [Official PyTorch implementation](https://github.com/test-time-training/ttt-lm-pytorch)
- [Nested learning formulation](https://arxiv.org/abs/2310.13807)
- [Titans](https://arxiv.org/abs/2501.00663)
- [TTT-E2E](https://arxiv.org/abs/2512.23675)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791)

Review these related mechanisms before making an originality claim. A complete numerical parity audit against upstream and a systematic novelty search remain open.
