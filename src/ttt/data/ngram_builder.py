"""Phase 2 (Week 4): Static bigram/n-gram table builder and sanity-floor evaluator."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


def build_bigram_log_probs(
    tokens: np.ndarray,
    vocab_size: int = 8000,
    smoothing: float = 0.1,
) -> np.ndarray:
    """Build a smoothed bigram log-probability table of shape (vocab_size, vocab_size) in float16."""
    if tokens.ndim != 1 or len(tokens) < 2:
        raise ValueError("tokens must be a 1-D array with at least 2 tokens")
    prev_ids = np.clip(tokens[:-1].astype(np.int64), 0, vocab_size - 1)
    next_ids = np.clip(tokens[1:].astype(np.int64), 0, vocab_size - 1)

    counts = np.zeros((vocab_size, vocab_size), dtype=np.float32)
    np.add.at(counts, (prev_ids, next_ids), 1.0)
    counts += smoothing
    probs = counts / counts.sum(axis=-1, keepdims=True)
    return np.log(probs).astype(np.float16)


def ngram_only_loss(log_probs: np.ndarray, val_tokens: np.ndarray, max_tokens: int = 200_000) -> dict[str, float]:
    """Compute cross-entropy loss and PPL of the static bigram table alone (sanity floor)."""
    take = min(len(val_tokens), max_tokens)
    prev_ids = np.clip(val_tokens[: take - 1].astype(np.int64), 0, log_probs.shape[0] - 1)
    next_ids = np.clip(val_tokens[1:take].astype(np.int64), 0, log_probs.shape[1] - 1)
    nll = -float(np.mean(log_probs[prev_ids, next_ids].astype(np.float32)))
    return {"loss": nll, "ppl": float(math.exp(min(nll, 20.0)))}


def save_ngram_table(path: str | Path, log_probs: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, log_probs)
    return p


def load_ngram_table(path: str | Path) -> np.ndarray:
    return np.load(Path(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=Path("prototype/data/tinystories-v2/train.npy"))
    parser.add_argument("--val-data", type=Path, default=Path("prototype/data/tinystories-v2/validation.npy"))
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=Path("data/ngram_tables/bigram_8k.npy"))
    args = parser.parse_args()

    train_tokens = np.load(args.train_data, mmap_mode="r")
    log_probs = build_bigram_log_probs(train_tokens, vocab_size=args.vocab_size, smoothing=args.smoothing)
    save_ngram_table(args.out, log_probs)
    size_mb = args.out.stat().st_size / 1e6
    print(f"Saved {args.out} shape={log_probs.shape} dtype={log_probs.dtype} ({size_mb:.1f} MB)")

    if args.val_data.exists():
        val_tokens = np.load(args.val_data, mmap_mode="r")
        floor = ngram_only_loss(log_probs, val_tokens)
        print(f"n-gram-only floor: val_loss={floor['loss']:.4f} val_ppl={floor['ppl']:.2f}")


if __name__ == "__main__":
    main()
