"""Phase 6: Controlled benchmarking framework across all 6 architecture/ablation configurations."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ..eval.long_context_eval import associative_recall_eval, evaluate_long_sequence
from ..models.attention_baseline import build_model
from ..utils.config import ModelConfig, load_config
from ..utils.seed import set_seed


def run_benchmark_suite(
    base_cfg: ModelConfig,
    tokens: torch.Tensor,
    *,
    chunk_len: int = 32,
    distractor_len: int = 64,
    seed: int = 42,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Run controlled comparison across Transformer, TTT-Linear, Hybrid, and TTT ablations."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = [
        ("transformer_baseline", replace(base_cfg, mixer="attn"), True, True),
        ("ttt_linear_stateful", replace(base_cfg, mixer="ttt_linear"), True, True),
        ("ttt_linear_no_update", replace(base_cfg, mixer="ttt_linear"), True, False),
        ("ttt_linear_stateless", replace(base_cfg, mixer="ttt_linear"), False, True),
        (
            "ngram_ttt_hybrid",
            replace(base_cfg, mixer="ngram_ttt_hybrid", allow_uniform_ngram_fallback=(base_cfg.ngram_table_path is None)),
            True,
            True,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, cfg, stateful, upd in variants:
        set_seed(seed)
        model = build_model(cfg).to(device)
        rep = evaluate_long_sequence(
            model,
            tokens,
            chunk_len=chunk_len,
            stateful=stateful,
            update_memory=upd,
            device=device,
        )
        rec = associative_recall_eval(
            model,
            vocab_size=cfg.vocab_size,
            distractor_len=distractor_len,
            chunk_len=chunk_len,
            trials=3,
            stateful=stateful,
            update_memory=upd,
            device=device,
            seed=seed,
        )
        rows.append({
            "variant": name,
            "params": model.param_count(),
            "val_loss": round(rep["val_loss"], 4),
            "val_ppl": round(rep["val_ppl"], 2),
            "tokens_per_s": round(rep["tokens_per_s"], 1),
            "peak_gb": round(rep["peak_gb"], 4),
            "recall_prob": round(rec["mean_target_prob"], 4),
            "recall_acc": round(rec["top1_accuracy"], 3),
        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ttt_linear.yaml"))
    parser.add_argument("--seq-len", type=int, default=257)
    parser.add_argument("--chunk-len", type=int, default=64)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config).model
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len + 16)
    tokens = torch.randint(0, cfg.vocab_size, (1, args.seq_len))
    rows = run_benchmark_suite(cfg, tokens, chunk_len=args.chunk_len)
    for r in rows:
        print(
            f"{r['variant']:22s} params={r['params']:10,d} loss={r['val_loss']:.4f} "
            f"ppl={r['val_ppl']:.2f} tok/s={r['tokens_per_s']:8.1f} peak_gb={r['peak_gb']:.4f}"
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
