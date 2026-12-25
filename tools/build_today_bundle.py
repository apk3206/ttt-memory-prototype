"""Build the self-contained Kaggle input and notebooks for the next study."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = [
    'prototype/data/tinystories-v2/train.npy',
    'prototype/data/tinystories-v2/validation.npy',
    'prototype/data/tinystories-v2/manifest.json',
    'prototype/data/tokenizer/tokenizer.json',
]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def cell(kind, source, index):
    result = dict(cell_type=kind, id=f'today-{index}', metadata={}, source=source.splitlines(True))
    if kind == 'code':
        compile(source, f'cell-{index}', 'exec')
        result.update(execution_count=None, outputs=[])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT.parent / 'stage3_today')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ROOT / 'experiments/stage2/attn_s42/spec.json').read_text(encoding='utf-8-sig'))
    hashes = dict(zip(DATA[:2] + DATA[3:], [spec['train_sha256'], spec['val_sha256'], spec['tokenizer_sha256']]))
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Stage 2 data hash mismatch: {name}')
    files = list((ROOT / 'src').rglob('*.py'))
    files += [ROOT / p for p in DATA + ['tools/kaggle_stage1.py', 'configs/baseline_attn.yaml',
              'configs/ttt_linear.yaml', 'configs/pilot_single_gpu.yaml']]
    with zipfile.ZipFile(out / 'ttt_stage3_bundle.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in files:
            z.write(path, 'ttt_stage3/' + path.relative_to(ROOT).as_posix())
        z.writestr('ttt_stage3/data_hashes.json', json.dumps(hashes, indent=2))
    bootstrap = """from pathlib import Path
import os, shutil, sys, subprocess, zipfile, json, hashlib
import torch
assert torch.cuda.is_available(), 'Enable a GPU in Kaggle notebook settings.'
print(torch.cuda.get_device_name(0))
work = Path('/kaggle/working')
inputs = Path('/kaggle/input')
roots = [p.parent for p in inputs.rglob('data_hashes.json')
         if (p.parent / 'tools/kaggle_stage1.py').is_file()]
if roots:
    root = work / 'stage3_extracted_code'
    shutil.copytree(roots[0], root, dirs_exist_ok=True)
else:
    archives = []
    for path in (p for p in inputs.rglob('*') if p.is_file() and p.suffix.lower() == '.zip'):
        try:
            with zipfile.ZipFile(path) as z:
                if 'ttt_stage3/data_hashes.json' in z.namelist():
                    archives.append(path)
        except zipfile.BadZipFile:
            pass
    if not archives:
        visible = [str(p) for p in inputs.rglob('*') if p.is_file()][:30]
        raise FileNotFoundError('Attach the Stage 3 dataset using Add Input. '
                                f'Files visible under /kaggle/input: {visible}')
    with zipfile.ZipFile(archives[0]) as z:
        z.extractall(work / 'stage3_input')
    root = work / 'stage3_input' / 'ttt_stage3'
os.chdir(root)
for name, expected in json.loads(Path('data_hashes.json').read_text()).items():
    h = hashlib.sha256()
    with open(name, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    assert h.hexdigest() == expected, f'Hash mismatch: {name}'
print('Data hashes verified', root)
"""
    original = json.loads((ROOT / 'notebooks/kaggle_stage3_learning_rate.ipynb').read_text(encoding='utf-8-sig'))
    items = []
    for c in original['cells']:
        source = ''.join(c['source'])
        if c['cell_type'] == 'code' and 'candidates = list' in source:
            source = bootstrap
        items.append(cell(c['cell_type'], source, len(items)))
    nb = dict(cells=items, metadata=original['metadata'], nbformat=4, nbformat_minor=5)
    (out / '01_learning_rate.ipynb').write_text(json.dumps(nb, indent=1), encoding='utf-8')
    confirm = [
        ('markdown', '# Stage 4 confirmation\nRun after selecting each model’s learning rate from Stage 3. Same data and 1,000 steps per run. Validation is for development.\n'),
        ('code', bootstrap),
        ('code', """# Fill in the selected rates before enabling training.
RATES = {'attn': None, 'ttt': None}
RUN_TRAINING = False
STEPS = 1000
SEEDS = [42, 123, 2026]
RUNS = Path('/kaggle/working/stage4_runs')
RUNS.mkdir(exist_ok=True)
"""),
        ('code', """import yaml
def run(model, seed, lr):
    config = yaml.safe_load(Path('configs/pilot_single_gpu.yaml').read_text())
    config['train']['lr'] = lr
    override = Path('configs') / f'stage4_{model}_{lr:g}.yaml'
    override.write_text(yaml.safe_dump(config))
    out = RUNS / f'{model}_s{seed}_lr{lr:g}_steps{STEPS}'
    cmd = [sys.executable, '-u', '-m', 'tools.kaggle_stage1', '--model', model,
           '--override', str(override), '--steps', str(STEPS), '--seed', str(seed),
           '--eval-every', '100', '--eval-windows', '128', '--device', 'cuda', '--out', str(out)]
    if (out / 'last.pt').exists():
        cmd.append('--resume')
    subprocess.run(cmd, check=True)
if RUN_TRAINING:
    assert all(isinstance(v, (int, float)) and v > 0 for v in RATES.values()), 'Set both selected rates.'
    for seed in SEEDS:
        for model in ('attn', 'ttt'):
            run(model, seed, RATES[model])
else:
    print('Set the selected rates and RUN_TRAINING=True after Stage 3.')
"""),
        ('code', """import pandas as pd
rows = []
for path in RUNS.glob('*/metrics.jsonl'):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    final = [r for r in records if r['step'] == STEPS]
    if final:
        rows.append({'run': path.parent.name, **final[-1]})
if rows:
    df = pd.DataFrame(rows)
    display(df)
    df.to_csv(RUNS / 'confirmation_results.csv', index=False)
else:
    print('No completed runs yet.')
"""),
    ]
    nb['cells'] = [cell(k, s, i) for i, (k, s) in enumerate(confirm)]
    (out / '02_confirmation.ipynb').write_text(json.dumps(nb, indent=1), encoding='utf-8')
    print('Created', out)


if __name__ == '__main__':
    main()
