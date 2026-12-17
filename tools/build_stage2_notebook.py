"""Generate the Stage 2 Kaggle notebook without notebook dependencies."""
import json
from pathlib import Path


def main():
    cells = [
        ("markdown", """# Stage 2 — matched multi-seed comparison
Attach the same TTT Stage 1 dataset and enable a single GPU. Review the budget below before setting RUN_TRAINING to True. Each model sees 4,096,000 target tokens per seed at 1,000 steps. Six runs are planned. This is a validation study, with no held-out test split.
"""),
        ("code", """from pathlib import Path
import os, shutil, sys, subprocess, zipfile, json
import torch
assert torch.cuda.is_available(), 'Enable GPU in Kaggle settings.'
print(torch.cuda.get_device_name(0))
work = Path('/kaggle/working')
candidates = list(Path('/kaggle/input').rglob('tools/kaggle_stage1.py'))
if not candidates:
    archives = list(Path('/kaggle/input').rglob('ttt_kaggle_stage1.zip'))
    assert archives, 'Attach the Stage 1 dataset using Add Input.'
    with zipfile.ZipFile(archives[0]) as z:
        z.extractall(work / 'stage2_unpack')
    candidates = list((work / 'stage2_unpack').rglob('tools/kaggle_stage1.py'))
assert candidates
root = work / 'stage2_code'
if not root.exists():
    shutil.copytree(candidates[0].parents[1], root)
os.chdir(root)
"""),
        ("code", """RUN_TRAINING = False  # Set True when ready for the six runs.
STEPS = 1000
SEEDS = [42, 123, 2026]
RUNS = Path('/kaggle/working/stage2_runs')
RUNS.mkdir(exist_ok=True)
"""),
        ("code", """def train_one(model, seed):
    out = RUNS / f'{model}_s{seed}_steps{STEPS}'
    cmd = [sys.executable, '-u', '-m', 'tools.kaggle_stage1',
           '--model', model, '--seed', str(seed), '--steps', str(STEPS),
           '--eval-every', '100', '--eval-windows', '128',
           '--device', 'cuda', '--out', str(out)]
    if (out / 'last.pt').exists():
        cmd.append('--resume')
    print(' '.join(cmd), flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
        if proc.wait():
            raise RuntimeError(f'{model} seed {seed} failed')
if RUN_TRAINING:
    for seed in SEEDS:
        for model in ('attn', 'ttt'):
            train_one(model, seed)
else:
    print('Training disabled. Set RUN_TRAINING = True to start.')
"""),
        ("code", """import pandas as pd
rows = []
for seed in SEEDS:
    for model in ('attn', 'ttt'):
        folder = RUNS / f'{model}_s{seed}_steps{STEPS}'
        metrics = folder / 'metrics.jsonl'
        if not metrics.exists():
            continue
        records = [json.loads(s) for s in metrics.read_text().splitlines() if s.strip()]
        final = [r for r in records if r['step'] == STEPS]
        if final:
            rows.append({'model': model, 'seed': seed, **final[-1]})
if rows:
    df = pd.DataFrame(rows)
    display(df)
    df.to_csv(RUNS / 'final_by_seed.csv', index=False)
    display(df.groupby('model')['val_loss'].agg(['count', 'mean', 'std']))
    paired = df.pivot(index='seed', columns='model', values='val_loss')
    if {'attn', 'ttt'}.issubset(paired.columns):
        paired['ttt_minus_attn'] = paired['ttt'] - paired['attn']
        display(paired)
        paired.to_csv(RUNS / 'paired_nll.csv')
else:
    print('No completed runs yet.')
"""),
        ("markdown", """Save a notebook version with outputs. Download final_by_seed.csv, paired_nll.csv, and each run's spec.json and metrics.jsonl. Keep checkpoints in Kaggle outputs or another artifact store. Resume requires restoring the run folders into stage2_runs. Compare only completed paired seeds. Three seeds give limited uncertainty estimates. This study does not test delayed recall or establish novelty.
""")
    ]
    out = []
    for i, (kind, text) in enumerate(cells):
        c = {"cell_type": kind, "id": f"stage2-{i}", "metadata": {},
             "source": text.splitlines(keepends=True)}
        if kind == "code":
            compile(text, f"cell-{i}", "exec")
            c.update(execution_count=None, outputs=[])
        out.append(c)
    nb = {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3",
          "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    Path("notebooks/kaggle_stage2.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
