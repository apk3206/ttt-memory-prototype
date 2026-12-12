"""Optional Post-G1 Ablation: Build a per-token write prior using Gensim Word2Vec + stopwords."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from .tokenizer import load_tokenizer

DEFAULT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "hers", "him", "his", "i", "in", "is", "it",
    "its", "me", "my", "no", "not", "of", "on", "or", "our", "she", "so", "that",
    "the", "their", "them", "they", "this", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "will", "with", "you", "your",
})


def _piece_word(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def build_gensim_keep_prior(
    tokens: np.ndarray,
    tokenizer_path: str | Path,
    *,
    sample_tokens: int = 400_000,
    stop_prior: float = 0.2,
    vector_size: int = 64,
    epochs: int = 5,
) -> np.ndarray:
    """Train Gensim Word2Vec on BPE tokens and score content vs. stopword write priority."""
    from gensim.models import Word2Vec

    tok = load_tokenizer(tokenizer_path)
    vocab = tok.get_vocab_size()
    prior = np.ones(vocab, dtype=np.float32)

    words = [_piece_word(tok.decode([i])) for i in range(vocab)]
    stop_ids = [i for i, w in enumerate(words) if w in DEFAULT_STOPWORDS]
    for i in stop_ids:
        prior[i] = stop_prior

    take = min(len(tokens), sample_tokens)
    raw = np.asarray(tokens[:take], dtype=np.int64)
    chunk = 64
    sentences = [[str(int(x)) for x in raw[i : i + chunk]] for i in range(0, len(raw) - chunk + 1, chunk)]
    if sentences:
        w2v = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=5,
            min_count=2,
            workers=2,
            epochs=epochs,
            seed=42,
        )
        stop_vecs = [w2v.wv[str(i)] for i in stop_ids if str(i) in w2v.wv]
        if stop_vecs:
            centroid = np.mean(stop_vecs, axis=0)
            centroid_norm = float(np.linalg.norm(centroid)) + 1e-8
            for i in range(vocab):
                key = str(i)
                if key in w2v.wv and i not in stop_ids:
                    vec = w2v.wv[key]
                    cos_sim = float(np.dot(vec, centroid) / ((np.linalg.norm(vec) + 1e-8) * centroid_norm))
                    # Tokens further from the stopword centroid get higher write priority in [0.25, 1.0]
                    prior[i] = float(np.clip(0.5 + 0.5 * (1.0 - cos_sim), 0.25, 1.0))

    return prior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, default=Path("prototype/data/tinystories-v2/train.npy"))
    parser.add_argument("--tokenizer", type=Path, default=Path("prototype/data/tokenizer/tokenizer.json"))
    parser.add_argument("--out", type=Path, default=Path("data/ngram_tables/keep_prior_8k.npy"))
    parser.add_argument("--sample-tokens", type=int, default=400_000)
    args = parser.parse_args()

    tokens = np.load(args.tokens, mmap_mode="r")
    prior = build_gensim_keep_prior(tokens, args.tokenizer, sample_tokens=args.sample_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, prior)
    print(f"Saved {args.out} shape={prior.shape} min={prior.min():.3f} mean={prior.mean():.3f} max={prior.max():.3f}")


if __name__ == "__main__":
    main()
