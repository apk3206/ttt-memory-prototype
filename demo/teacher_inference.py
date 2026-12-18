"""Inference for the Stage 2 checkpoints produced by the project's Kaggle runner."""
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from tokenizers import Tokenizer

from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig

ROOT = Path(__file__).resolve().parents[1]


def checkpoint_dir():
    return Path(os.environ.get('TTT_STAGE2_CHECKPOINT_DIR', ROOT.parent / 'stage_2'))


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_teacher_model(kind, seed, device):
    folder = ROOT / 'experiments/stage2'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8-sig'))
    entry = next(r for r in manifest if r['model'] == kind and r['seed'] == seed)
    path = checkpoint_dir() / entry['best_archive']
    if file_sha256(path) != entry['best_archive_sha256']:
        raise ValueError('Checkpoint checksum differs from the Stage 2 manifest.')
    spec = json.loads((folder / f'{kind}_s{seed}' / 'spec.json').read_text(encoding='utf-8-sig'))
    # These archives were produced by the project's own training runner and include RNG state.
    blob = torch.load(path, map_location='cpu', weights_only=False)
    if blob['spec'] != spec:
        raise ValueError('Checkpoint configuration differs from the recorded specification.')
    model = build_model(ModelConfig(**spec['model']))
    model.load_state_dict(blob['model'], strict=True)
    return model.to(device).eval()


def load_tokenizer():
    path = ROOT / 'prototype/data/tokenizer/tokenizer.json'
    return Tokenizer.from_file(str(path))


@torch.inference_mode()
def generate(model, tokenizer, prompt, count, temperature, seed, device):
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        raise ValueError('Enter a prompt with at least one token.')
    # Training used 256 input tokens. Keep the entire generation within that length.
    limit = 256 - count
    truncated = len(ids) > limit
    ids = ids[-limit:]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    generated, candidates = [], []
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for index in range(count):
        logits = model(x)[0, -1].float()
        if index == 0:
            probs = logits.softmax(-1)
            values, indices = probs.topk(5)
            candidates = [(tokenizer.decode([int(i)]), float(v)) for v, i in zip(values, indices)]
        if temperature == 0:
            token = logits.argmax().view(1, 1)
        else:
            values, indices = (logits / temperature).topk(40)
            pick = torch.multinomial(values.softmax(-1), 1, generator=generator)
            token = indices[pick].view(1, 1)
        generated.append(int(token.item()))
        x = torch.cat((x, token), dim=1)
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    return tokenizer.decode(generated), candidates, time.perf_counter() - start, truncated
