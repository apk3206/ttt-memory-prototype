"""Phase 3 (Week 5) Demo: Memory & throughput scaling + test-time adaptation showcase."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.ttt.eval.memory_bench import bench_sequence_length
from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TTT Memory Prototype Demo (device={device}) ===")

    configs = [
        ("Attention Baseline", Path("configs/baseline_attn.yaml")),
        ("Vanilla TTT-Linear", Path("configs/ttt_linear.yaml")),
        ("n-gram + TTT Hybrid", Path("configs/ngram_ttt_hybrid.yaml")),
    ]

    for label, cfg_path in configs:
        cfg = load_config(cfg_path)
        cfg.model.max_seq_len = max(cfg.model.max_seq_len, max(args.seq_lens))
        # Use uniform fallback if local bigram table is absent
        if cfg.model.ngram_table_path and not Path(cfg.model.ngram_table_path).exists():
            cfg.model.ngram_table_path = None
        model = build_model(cfg.model).to(device)
        print(f"\n[{label}] params={model.param_count():,}")
        for sl in args.seq_lens:
            res = bench_sequence_length(model, sl, args.batch_size, device, steps=3)
            print(f"  seq_len={int(res['seq_len']):4d} | tok/s={res['tokens_per_s']:9.1f} | peak_gb={res['peak_gb']:.3f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
