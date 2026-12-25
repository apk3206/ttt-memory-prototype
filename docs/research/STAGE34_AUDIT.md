# Stage 3 and 4 audit

The local Kaggle exports in `stage3inpt` and `stage4` contain six runs each.
The audit matched checkpoint metadata to the exported specifications and
metrics, using restricted PyTorch checkpoint loading. It recorded SHA-256
hashes in `experiments/stage34_audit/`. The model outputs were not independently
re-evaluated during this audit.

## Stage 3 pilot

Seed 42, 500 steps and 2,048,000 target tokens per run.

| Base learning rate | Attention NLL | TTT NLL | TTT minus attention |
| --- | ---: | ---: | ---: |
| 0.00015 | 4.2248 | 4.3572 | +0.1325 |
| 0.00030 | 3.7641 | 3.8986 | +0.1344 |
| 0.00060 | 3.4609 | 3.5605 | +0.0996 |

Both models improved at the highest tested rate. This is a single-seed
pilot, and the best rate may lie outside the tested range. The original
learning_rate_results.txt contains the final scheduled learning rate in its
lr column. The audited CSV uses the base rate from the checkpoint spec.

## Stage 4 confirmation

The six specs use base rate 0.0003, 1,000 steps and seeds 42, 123 and 2026.
Mean validation NLL is 3.2772 for attention and 3.4539 for TTT. Mean recorded
elapsed times are 98.9 s and 1,199.1 s respectively.

All six Stage 4 best checkpoint hashes match the corresponding Stage 2
manifest entries exactly. These artifacts provide no independent confirmation
of new training. The exported timing fields differ from Stage 2, so their
origin needs clarification. Do not count Stage 4 as additional independent
seeds or use it to claim confirmation at the Stage 3 best rate.

## Next study

Run Stage 5 at 0.0009 and 0.0012 for both models, using the same 500-step
pilot settings, seed and validation windows. Compare with the audited
0.0006 result. Check for instability and record every trial. If the best
rate remains on the boundary, consider extending the grid before locking
the protocol. Run Stage 6 at the selected rates with three seeds and
1,000 steps. Save the full outputs and hashes. The validation windows are
development data, so a separate document-level test set is still needed.
Delayed recall and streaming correctness remain separate future studies.
