"""Evaluate paired checkpoints on additional validation windows in float32."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from demo.teacher_inference import ROOT, file_sha256, load_teacher_model
from tools.kaggle_stage1 import windows


def paired_interval(differences, seed=917, repetitions=2000):
    """Resample paired seeds and shared windows for an exploratory interval."""
    rng = np.random.default_rng(seed)
    nseeds, nwindow = differences.shape
    draws = np.empty(repetitions)
    for i in range(repetitions):
        seeds = rng.integers(0, nseeds, nseeds)
        window_ids = rng.integers(0, nwindow, nwindow)
        draws[i] = differences[seeds[:, None], window_ids].mean()
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


@torch.inference_mode()
def evaluate(model, tokens, ids, length, batch, device):
    records = []
    bin_count = np.zeros(10, dtype=np.int64)
    bin_conf = np.zeros(10)
    bin_correct = np.zeros(10)
    for start in range(0, len(ids), batch):
        selected = ids[start:start + batch]
        x = windows(tokens, selected, length, device)
        logits = model(x[:, :-1]).float()
        targets = x[:, 1:]
        log_z = torch.logsumexp(logits, dim=-1)
        nll = log_z - logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        max_logit, predicted = logits.max(dim=-1)
        confidence = (max_logit - log_z).exp()
        correct = predicted == targets
        for wid, loss, hits in zip(selected, nll.mean(-1).cpu().tolist(), correct.sum(-1).cpu().tolist()):
            records.append({'window': int(wid), 'nll': loss, 'correct': hits})
        conf = confidence.flatten().cpu().numpy()
        hits = correct.flatten().cpu().numpy()
        bins = np.minimum((conf * 10).astype(np.int64), 9)
        bin_count += np.bincount(bins, minlength=10)
        bin_conf += np.bincount(bins, weights=conf, minlength=10)
        bin_correct += np.bincount(bins, weights=hits, minlength=10)
    count = int(bin_count.sum())
    ece = float(np.abs(bin_correct - bin_conf).sum() / count)
    return records, {'targets': count, 'accuracy': float(bin_correct.sum() / count),
                     'mean_confidence': float(bin_conf.sum() / count), 'ece_10_bins': ece,
                     'bin_count': bin_count.tolist(), 'bin_confidence_sum': bin_conf.tolist(),
                     'bin_correct': bin_correct.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--windows', type=int, default=2048)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/stage2/extended')
    args = parser.parse_args()
    if args.windows < 1 or args.batch_size < 1:
        parser.error('Window count and batch size must be positive')
    if (args.output / 'summary.json').exists():
        parser.error('Output already exists. Choose a new output directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    manifest = json.loads((ROOT / 'experiments/stage2/manifest.json').read_text())
    spec = json.loads((ROOT / 'experiments/stage2/attn_s42/spec.json').read_text())
    path = ROOT / 'prototype/data/tinystories-v2/validation.npy'
    if file_sha256(path) != spec['val_sha256']:
        raise ValueError('Validation data hash mismatch')
    tokens = np.load(path, mmap_mode='r')
    length = spec['train']['seq_len']
    nval = (len(tokens) - 1) // length
    used = np.random.default_rng(12345).choice(nval, min(nval, spec['eval_windows']), replace=False)
    pool = np.setdiff1d(np.arange(nval), used)
    if args.windows > len(pool):
        parser.error(f'Only {len(pool)} additional windows are available')
    ids = np.sort(np.random.default_rng(20261217).choice(pool, args.windows, replace=False))
    scores, summaries, all_rows = {}, [], []
    for entry in manifest:
        kind, seed = entry['model'], entry['seed']
        run_spec = json.loads((ROOT / f'experiments/stage2/{kind}_s{seed}/spec.json').read_text())
        if any(run_spec[k] != spec[k] for k in ('val_sha256', 'eval_windows', 'train')):
            raise ValueError('Runs have different evaluation settings')
        model = load_teacher_model(kind, seed, str(device))
        start = time.perf_counter()
        records, calibration = evaluate(model, tokens, ids, length, args.batch_size, device)
        losses = np.array([r['nll'] for r in records])
        scores[kind, seed] = losses
        mean = float(losses.mean())
        row = dict(model=kind, seed=seed, nll=mean, ppl=math.exp(mean),
                   seconds=time.perf_counter() - start, **calibration)
        summaries.append(row)
        all_rows.extend(dict(model=kind, seed=seed, **r) for r in records)
        print(json.dumps({k: row[k] for k in ('model', 'seed', 'nll', 'ppl', 'accuracy', 'seconds')}), flush=True)
        del model
    seeds = sorted({r['seed'] for r in manifest})
    delta = np.stack([scores['ttt', s] - scores['attn', s] for s in seeds])
    report = dict(description='Additional validation windows, excluding the Stage 2 selection windows',
                  windows=len(ids), length=length, targets_per_run=len(ids) * length,
                  sampling_seed=20261217, bootstrap_seed=917, bootstrap_repetitions=2000,
                  precision='float32', device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  torch_version=torch.__version__, numpy_version=np.__version__,
                  python_version=platform.python_version(), val_sha256=spec['val_sha256'],
                  ttt_minus_attn_nll=float(delta.mean()),
                  paired_bootstrap_95_interval=paired_interval(delta),
                  interval_note='Exploratory resampling of three seeds and windows; windows may share documents.',
                  runs=summaries)
    with gzip.open(args.output / 'per_window.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'seed', 'window', 'nll', 'correct'])
        writer.writeheader()
        writer.writerows(all_rows)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Paired NLL difference', report['ttt_minus_attn_nll'], report['paired_bootstrap_95_interval'], flush=True)


if __name__ == '__main__':
    main()
