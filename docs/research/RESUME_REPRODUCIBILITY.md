# Resume Reproducibility Report (Phase 4)

**Branch:** `fix/reproducible-training-resume` (`96f792c`, parent: `4d4fbde`)  
**Status:** `VERIFIED AND FIXED`

## Controlled Reproducibility Experiment (`tests/test_reproducible_resume.py`)
- **Dataset:** Deterministic synthetic `uint16` dataset (`640` train tokens, `128` val tokens, `seq_len=16`, `batch_size=2`, `grad_accum=1`, `seed=123`).
- **Experiment A (Continuous):** Trained continuously for `N = 6` optimizer steps.
- **Experiment B (Interrupt & Resume):** Trained `K = 3` optimizer steps, atomically saved `last.pt` (`step=3, epoch=0, batch_idx=3`), instantiated fresh model/optimizer/scaler/dataloader, resumed from `last.pt`, and trained steps `3..6`.

## Observed Results
- `global_step`: `6 == 6`
- `consumed_sample_ids`: Exact list equality across all 6 steps
- `learning_rates`: Exact equality across all 6 steps
- `loss_trajectory`: Equal within `1e-6` (`assertAlmostEqual(..., places=6)`)
- `model.parameters()`: All parameter tensors equal within `atol=1e-6`
- `optimizer.state` (`exp_avg`): Equal within `atol=1e-6`
- `post_resume_torch_rng_draw`: Exact equality (`rng_draw_a == rng_draw_b`)

## Hardware Caveat
Exact bitwise equality is verified on CPU (`amp="off"`). On CUDA with `fp16` / non-deterministic cuBLAS kernels, minor floating-point ULP drift can occur across restarts unless `torch.use_deterministic_algorithms(True)` is enabled.
