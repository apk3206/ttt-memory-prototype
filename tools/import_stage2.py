"""Import the supplied Stage 2 records and identify checkpoint archives by metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics

from tools.analyze_stage1 import checkpoint_fields


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    args = p.parse_args()
    source = args.source
    out = Path('experiments/stage2')
    out.mkdir(parents=True, exist_ok=True)
    specs = [json.loads(f.read_text(encoding='utf-8-sig')) for f in source.glob('spec*.txt')]
    runs = []
    for f in source.glob('metrics*.txt'):
        rows = [json.loads(s) for s in f.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        assert [r['step'] for r in rows] == list(range(100, 1001, 100))
        matches = [s for s in specs if s['steps'] == 1000 and
                   s['model']['mixer'] in ('attn', 'ttt_linear') and
                   any(s['seed'] == int(seed) and model == ('attn' if s['model']['mixer'] == 'attn' else 'ttt')
                       and abs(loss - rows[-1]['val_loss']) < 1e-8
                       for model, seed, loss in paired(source))]
        assert len(matches) == 1, f
        spec = matches[0]
        model = 'attn' if spec['model']['mixer'] == 'attn' else 'ttt'
        seed = spec['seed']
        best_loss = min(r['val_loss'] for r in rows)
        ckpts = []
        for path in source.glob('*.zip'):
            fields = checkpoint_fields(path)
            if fields.get('mixer') == spec['model']['mixer'] and abs(fields.get('best_val_loss', -1) - best_loss) < 1e-8:
                ckpts.append(path)
        assert any(p.name.startswith('best') for p in ckpts), (model, seed)
        checkpoint = sorted(p for p in ckpts if p.name.startswith('best'))[0]
        dest = out / f'{model}_s{seed}'
        dest.mkdir(exist_ok=True)
        (dest / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        (dest / 'spec.json').write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
        runs.append(dict(model=model, seed=seed, best_archive=checkpoint.name,
                         best_archive_sha256=sha256(checkpoint), final=rows[-1]))
    assert len(runs) == 6
    (out / 'manifest.json').write_text(json.dumps(sorted(runs, key=lambda r: (r['seed'], r['model'])), indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(source / 'final_by_seed.txt', out / 'final_by_seed.csv')
    shutil.copyfile(source / 'paired_nll.txt', out / 'paired_nll.csv')
    for model in ('attn', 'ttt'):
        group = [r['final']['val_loss'] for r in runs if r['model'] == model]
        print(model, statistics.mean(group), statistics.stdev(group))


def paired(source):
    import csv
    with (source / 'final_by_seed.txt').open(encoding='utf-8-sig', newline='') as f:
        return [(r['model'], r['seed'], float(r['val_loss'])) for r in csv.DictReader(f)]


if __name__ == '__main__':
    main()
