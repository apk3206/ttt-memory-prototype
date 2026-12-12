# Controlled Benchmarking Protocol (Phase 6)

**Branch:** `integration/verified-ttt-research` (`b7035be`)  
**Implementation:** `src/ttt/eval/benchmark_suite.py` (`tests/test_benchmark_suite.py`)

## Controlled Variables
All variants share identical `vocab_size=8000`, `hidden_size=512`, `intermediate_size=1536`, `num_layers=8`, `num_heads=8`, `pos_encoding=rope`, `seed=42`, `chunk_len=64`, and evaluation sequence (`seq_len=257`).

## Observed 31M CUDA Benchmark (`python -m src.ttt.eval.benchmark_suite --config configs/ttt_linear.yaml --seq-len 257 --chunk-len 64`)
*(Untrained random-init smoke benchmark verifying matched scale, throughput, and memory; trained TinyStories-v2 results are in `experiments/results.csv`.)*

| Variant | Params | Tok/s | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: |
| `transformer_baseline` | `31,367,680` | `395.6` | `0.1303` |
| `ttt_linear_stateful` | `31,675,072` | `447.2` | `0.1334` |
| `ttt_linear_no_update` | `31,675,072` | `1275.0` | `0.1324` |
| `ttt_linear_stateless` | `31,675,072` | `498.4` | `0.1314` |
| `ngram_ttt_hybrid` | `31,675,585` | `601.5` | `0.2613` |
