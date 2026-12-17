"""Build the Kaggle upload archive from the local tokenized dataset."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def cell(kind, text):
    item = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def notebook():
    cells = [
        cell("markdown", """# TTT Stage 1 — matched pilot
Add the uploaded TTT dataset through **Add Input**. Enable a GPU under notebook settings. Run all cells. This pilot compares attention and TTT with the same token budget and validation windows. It does not establish a research result.
"""),
        cell("code", """from pathlib import Path
import os, shutil, subprocess, sys, zipfile
import torch
assert torch.cuda.is_available(), "Enable GPU in Kaggle notebook settings."
print(torch.cuda.get_device_name(0))
inputs = Path('/kaggle/input')
work = Path('/kaggle/working')
candidates = list(inputs.rglob('tools/kaggle_stage1.py'))
if not candidates:
    archives = list(inputs.rglob('ttt_kaggle_stage1.zip'))
    assert archives, "Add the uploaded ttt_kaggle_stage1 dataset through Add Input."
    with zipfile.ZipFile(archives[0]) as z:
        z.extractall(work / 'unpacked_ttt')
    candidates = list((work / 'unpacked_ttt').rglob('tools/kaggle_stage1.py'))
assert candidates, "Bundle code not found."
source = candidates[0].parents[1]
root = work / 'ttt_stage1_code'
if not root.exists():
    shutil.copytree(source, root)
os.chdir(root)
print(root)
"""),
        cell("code", """# Start small. 250 steps = 1,024,000 target tokens per model with the default config.
STEPS = 250
SEED = 42
RUNS = Path('/kaggle/working/ttt_runs')
RUNS.mkdir(exist_ok=True)
def run_model(model):
    out = RUNS / f'{model}_s{SEED}_steps{STEPS}'
    cmd = [sys.executable, '-u', '-m', 'tools.kaggle_stage1',
           '--model', model, '--steps', str(STEPS), '--seed', str(SEED),
           '--device', 'cuda', '--eval-every', '50', '--eval-windows', '128',
           '--out', str(out)]
    if (out / 'last.pt').exists():
        cmd.append('--resume')
    print(' '.join(cmd), flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
        if proc.wait():
            raise RuntimeError(f'{model} failed with exit code {proc.returncode}')
    return out
"""),
        cell("code", """attn_out = run_model('attn')
"""),
        cell("code", """ttt_out = run_model('ttt')
"""),
        cell("code", """import json, pandas as pd
rows = []
for label, folder in [('attention', attn_out), ('TTT', ttt_out)]:
    for line in (folder / 'metrics.jsonl').read_text().splitlines():
        rows.append({'model': label, **json.loads(line)})
df = pd.DataFrame(rows)
display(df)
df.to_csv(RUNS / 'comparison.csv', index=False)
df.pivot_table(index='step', columns='model', values='val_loss').plot(title='Validation NLL')
"""),
        cell("markdown", """Save a notebook version with outputs to retain /kaggle/working/ttt_runs. Download comparison.csv, each spec.json and metrics.jsonl, and best.pt/last.pt if needed. Re-run with new seeds only after checking runtime and results. If a session expires, restore saved run folders before resuming. The pilot uses a fixed validation subset and has no held-out test evaluation.
""")
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("../ttt_kaggle_stage1.zip"))
    args = parser.parse_args()
    root = Path.cwd()
    nb = root / "notebooks/kaggle_stage1.ipynb"
    nb.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    files = list((root / "src").rglob("*.py"))
    files += [root / p for p in [
        "tools/kaggle_stage1.py", "tools/audit_invariants.py",
        "configs/baseline_attn.yaml", "configs/ttt_linear.yaml",
        "configs/pilot_single_gpu.yaml", "configs/smoke_single_device.yaml",
        "prototype/data/tinystories-v2/train.npy",
        "prototype/data/tinystories-v2/validation.npy",
        "prototype/data/tinystories-v2/manifest.json",
        "prototype/data/tokenizer/tokenizer.json"]]
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for path in files:
            z.write(path, "ttt_kaggle_stage1/" + path.relative_to(root).as_posix())
        z.write(nb, "ttt_kaggle_stage1/kaggle_stage1.ipynb")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
