"""Build a per-token keep prior with NLTK stopwords and a Gensim Word2Vec.

NLTK marks function words (the, a, is, and). Those should barely write into
TTT memory. Gensim embeds the remaining words; words far from the stopword
cloud are treated as content and get a higher write prior.

This does not replace the language model. It only biases which tokens the
TTT-Linear mixer is allowed to store.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tokenizers import Tokenizer


def english_stopwords() -> set[str]:
    import nltk

    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def piece_word(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--tokens", type=Path, default=Path("data/tinystories-v2/train.npy"))
    parser.add_argument("--out", type=Path, default=Path("data/tokenizer/keep_prior.npy"))
    parser.add_argument("--sample-tokens", type=int, default=400_000)
    parser.add_argument("--stop-prior", type=float, default=0.2)
    args = parser.parse_args()

    stops = english_stopwords()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    vocab = tokenizer.get_vocab_size()
    prior = np.ones(vocab, dtype=np.float32)

    words = [piece_word(tokenizer.decode([i])) for i in range(vocab)]
    for i, word in enumerate(words):
        if word in stops:
            prior[i] = args.stop_prior

    tokens = np.load(args.tokens, mmap_mode="r")
    take = min(len(tokens), args.sample_tokens)
    raw = np.asarray(tokens[:take], dtype=np.int64)
    sentences: list[list[str]] = []
    step = 64
    for start in range(0, len(raw) - step, step):
        text = tokenizer.decode(raw[start : start + step].tolist())
        sent = [w for w in re.findall(r"[a-zA-Z']+", text.lower()) if w]
        if len(sent) >= 4:
            sentences.append(sent)

    from gensim.models import Word2Vec

    model = Word2Vec(
        sentences,
        vector_size=32,
        window=5,
        min_count=5,
        workers=1,
        epochs=3,
        seed=42,
        sg=1,
    )
    stop_vecs = [model.wv[w] for w in stops if w in model.wv]
    if not stop_vecs:
        raise RuntimeError("Gensim model has none of the NLTK stopwords. Sample is too small.")
    centroid = np.mean(np.stack(stop_vecs), axis=0)
    centroid = centroid / max(np.linalg.norm(centroid), 1e-8)

    boosted = 0
    for i, word in enumerate(words):
        if not word or word in stops or word not in model.wv:
            continue
        vec = model.wv[word]
        vec = vec / max(np.linalg.norm(vec), 1e-8)
        distance = 1.0 - float(np.dot(vec, centroid))
        prior[i] = np.float32(0.4 + 1.6 * min(max(distance, 0.0), 1.0))
        boosted += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, prior)
    print(
        f"wrote {args.out} vocab={vocab} stopwords={int((prior == args.stop_prior).sum())} "
        f"gensim_boosted={boosted} sentences={len(sentences)}"
    )


if __name__ == "__main__":
    main()
