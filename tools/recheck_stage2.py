"""Re-evaluate the six saved Stage 2 models on the original validation windows."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from demo.teacher_inference import ROOT, file_sha256, load_teacher_model
from tools.kaggle_stage1 import windows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    val_path = ROOT / 'prototype/data/tinystories-v2/validation.npy'
    tokens = np.load(val_path, mmap_mode='r')
    manifest = json.loads((ROOT / 'experiments/stage2/manifest.json').read_text())
    reports = []
    for entry in manifest:
        kind, seed = entry['model'], entry['seed']
        spec = json.loads((ROOT / f'experiments/stage2/{kind}_s{seed}/spec.json').read_text())
        if file_sha256(val_path) != spec['val_sha256']:
            raise ValueError('Validation data hash differs from the training run.')
        length, batch = spec['train']['seq_len'], spec['train']['batch_size']
        nval = (len(tokens) - 1) // length
        ids = np.random.default_rng(12345).choice(nval, min(nval, spec['eval_windows']), replace=False)
        model = load_teacher_model(kind, seed, str(device))
        use_amp = device.type == 'cuda'
        dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
        total, count = 0.0, 0
        start = time.perf_counter()
        for j in range(0, len(ids), batch):
            x = windows(tokens, ids[j:j + batch], length, device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                logits = model(x[:, :-1])
            total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                     x[:, 1:].reshape(-1), reduction='sum').item()
            count += x[:, 1:].numel()
        nll = total / count
        row = dict(model=kind, seed=seed, rechecked_nll=nll,
                   recorded_nll=entry['final']['val_loss'],
                   difference=nll - entry['final']['val_loss'],
                   seconds=time.perf_counter() - start, targets=count)
        reports.append(row)
        print(json.dumps(row), flush=True)
        del model
    out = ROOT / 'experiments/stage2/recheck.json'
    out.write_text(json.dumps(reports, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
