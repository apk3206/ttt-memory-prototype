"""Phase 2/3: Static bigram/n-gram table builder with versioned manifest and integrity checksum."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = "1.0"


def compute_array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compute_tokenizer_hash(tokenizer_path: str | Path | None) -> str | None:
    if tokenizer_path is None:
        return None
    p = Path(tokenizer_path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest_path_for(table_path: str | Path) -> Path:
    p = Path(table_path)
    return p.with_suffix(p.suffix + ".manifest.json")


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


def save_ngram_table(
    path: str | Path,
    log_probs: np.ndarray,
    *,
    order: int = 2,
    smoothing: float = 0.1,
    backoff: str = "none",
    tokenizer_hash: str | None = None,
) -> Path:
    """Save n-gram table (.npy) alongside a versioned integrity manifest (.manifest.json)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, log_probs)
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "order": order,
        "vocab_size": int(log_probs.shape[0]),
        "shape": list(log_probs.shape),
        "dtype": str(log_probs.dtype),
        "smoothing": float(smoothing),
        "backoff": backoff,
        "tokenizer_hash": tokenizer_hash,
        "sha256": compute_array_sha256(log_probs),
    }
    manifest_path_for(p).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return p


def load_ngram_table(
    path: str | Path,
    *,
    expected_vocab_size: int | None = None,
    expected_tokenizer_hash: str | None = None,
    require_manifest: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load n-gram table with strict existence, checksum, vocab, and tokenizer validation."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"n-gram table not found: {p}")
    arr = np.load(p)
    m_path = manifest_path_for(p)
    manifest: dict[str, Any] = {}
    if m_path.is_file():
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        actual_sha = compute_array_sha256(arr)
        if manifest.get("sha256") != actual_sha:
            raise ValueError(
                f"Corrupted n-gram table {p}: checksum mismatch "
                f"(expected {manifest.get('sha256')}, got {actual_sha})"
            )
    elif require_manifest:
        raise FileNotFoundError(f"Missing n-gram integrity manifest: {m_path}")

    if expected_vocab_size is not None and arr.shape != (expected_vocab_size, expected_vocab_size):
        raise ValueError(
            f"Incompatible n-gram table shape {arr.shape}; expected ({expected_vocab_size}, {expected_vocab_size})"
        )
    if (
        expected_tokenizer_hash is not None
        and manifest.get("tokenizer_hash") is not None
        and manifest["tokenizer_hash"] != expected_tokenizer_hash
    ):
        raise ValueError(
            f"Incompatible tokenizer hash in {m_path}: "
            f"expected {expected_tokenizer_hash}, got {manifest['tokenizer_hash']}"
        )
    return arr, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=Path("prototype/data/tinystories-v2/train.npy"))
    parser.add_argument("--val-data", type=Path, default=Path("prototype/data/tinystories-v2/validation.npy"))
    parser.add_argument("--tokenizer", type=Path, default=Path("prototype/data/tokenizer/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=Path("data/ngram_tables/bigram_8k.npy"))
    args = parser.parse_args()

    train_tokens = np.load(args.train_data, mmap_mode="r")
    tok_hash = compute_tokenizer_hash(args.tokenizer)
    log_probs = build_bigram_log_probs(train_tokens, vocab_size=args.vocab_size, smoothing=args.smoothing)
    save_ngram_table(
        args.out,
        log_probs,
        order=2,
        smoothing=args.smoothing,
        backoff="none",
        tokenizer_hash=tok_hash,
    )
    size_mb = args.out.stat().st_size / 1e6
    print(f"Saved {args.out} + manifest shape={log_probs.shape} dtype={log_probs.dtype} ({size_mb:.1f} MB)")

    if args.val_data.exists():
        val_tokens = np.load(args.val_data, mmap_mode="r")
        floor = ngram_only_loss(log_probs, val_tokens)
        print(f"n-gram-only floor: val_loss={floor['loss']:.4f} val_ppl={floor['ppl']:.2f}")


if __name__ == "__main__":
    main()
