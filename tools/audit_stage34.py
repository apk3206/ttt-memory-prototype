"""Audit local Kaggle exports without executing unrestricted checkpoint pickle."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from numpy._core.multiarray import _reconstruct

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return path.read_text(encoding='utf-8-sig')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit(folder):
    specs = []
    for p in folder.glob('*.txt'):
        try:
            candidate = json.loads(read(p))
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and 'model' in candidate and 'train' in candidate:
            specs.append(candidate)
    metrics = [(p, [json.loads(line) for line in read(p).splitlines() if line.strip()])
               for p in folder.glob('metrics*.txt')]
    checkpoints = []
    safe = [_reconstruct, np.ndarray, np.dtype, type(np.dtype('uint32'))]
    with torch.serialization.safe_globals(safe):
        for path in sorted(folder.glob('*.zip')):
            with zipfile.ZipFile(path) as archive:
                if not any(name.endswith('/data.pkl') for name in archive.namelist()):
                    continue
            blob = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            spec = blob['spec']
            if spec not in specs:
                raise ValueError(f'No matching exported spec: {path}')
            matches = [(p, rows) for p, rows in metrics if rows
                       and rows[-1]['step'] == spec['steps']
                       and abs(min(r['val_loss'] for r in rows) - blob['best_val_loss']) < 1e-7]
            if len(matches) != 1:
                raise ValueError(f'Expected one matching metrics file for {path}, got {len(matches)}')
            mp, rows = matches[0]
            checkpoints.append(dict(file=path.name, sha256=sha(path), step=blob['step'],
                mixer=spec['model']['mixer'], seed=spec['seed'], base_lr=spec['train']['lr'],
                best_nll=blob['best_val_loss'], metrics_file=mp.name, final=rows[-1],
                spec=spec))
            del blob
    runs = {}
    for c in checkpoints:
        key = (c['mixer'], c['seed'], c['base_lr'])
        runs.setdefault(key, []).append(c)
    result = []
    for (mixer, seed, lr), files in sorted(runs.items()):
        spec = files[0]['spec']
        if any(c['spec'] != spec for c in files):
            raise ValueError(f'Conflicting specs for {mixer}, {seed}, {lr}')
        final = files[0]['final']
        result.append(dict(model=mixer, seed=seed, base_lr=lr, steps=spec['steps'],
            tokens=final['tokens_seen'], final_nll=final['val_loss'],
            final_ppl=final['val_ppl'], seconds=final['elapsed_seconds'],
            metrics_file=files[0]['metrics_file'], checkpoints=files))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage3', type=Path, default=ROOT.parent / 'stage3inpt')
    p.add_argument('--stage4', type=Path, default=ROOT.parent / 'stage4')
    p.add_argument('--out', type=Path, default=ROOT / 'experiments/stage34_audit')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, folder in [('stage3', args.stage3), ('stage4', args.stage4)]:
        rows = audit(folder)
        (args.out / f'{name}.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        cols = ['model', 'seed', 'base_lr', 'steps', 'tokens', 'final_nll', 'final_ppl', 'seconds', 'metrics_file']
        with (args.out / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows), 'runs', flush=True)


if __name__ == '__main__':
    main()
