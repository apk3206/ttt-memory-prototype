"""Week 3 (Day 18): Peak memory and tokens/s benchmark across sequence lengths."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from ..models.attention_baseline import build_model
from ..utils.config import load_config


def bench_sequence_length(model, seq_len: int, batch_size: int, device: torch.device, steps: int = 5) -> dict[str, float]:
    model.eval()
    tokens = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    with torch.no_grad():
        _ = model(tokens)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(steps):
            _ = model(tokens)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    tok_per_s = (batch_size * seq_len * steps) / elapsed
    return {"seq_len": float(seq_len), "tokens_per_s": tok_per_s, "peak_gb": peak_gb}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.model.max_seq_len = max(cfg.model.max_seq_len, max(args.seq_lens))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model).to(device)
    for sl in args.seq_lens:
        res = bench_sequence_length(model, sl, args.batch_size, device)
        print(f"seq_len={int(res['seq_len']):4d} tok/s={res['tokens_per_s']:10.1f} peak_gb={res['peak_gb']:.3f}")


if __name__ == "__main__":
    main()
