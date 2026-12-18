"""Create the Kaggle notebook for a matched learning rate study."""
import json
from pathlib import Path


def main():
    stage2 = json.loads(Path('notebooks/kaggle_stage2.ipynb').read_text(encoding='utf-8-sig'))
    def cell(kind, source, number):
        item = dict(cell_type=kind, id=f'stage3-{number}', metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            compile(source, f'cell-{number}', 'exec')
            item.update(execution_count=None, outputs=[])
        return item

    bootstrap = ''.join(stage2['cells'][1]['source']).replace('stage2_code', 'stage3_code').replace('stage2_unpack', 'stage3_unpack')
    items = [
        ('markdown', '# Stage 3 learning rate study\nRun the same number of trials for attention and TTT. Attach the Stage 1 dataset and enable one GPU. This is a pilot for choosing a learning rate. Confirm the chosen settings across seeds afterward.\n'),
        ('code', bootstrap),
        ('code', '''import yaml
RUN_TRAINING = False
STEPS = 500
SEED = 42
RATES = [0.00015, 0.0003, 0.0006]
RUNS = Path('/kaggle/working/stage3_runs')
RUNS.mkdir(exist_ok=True)
'''),
        ('code', '''def train_candidate(model, lr):
    config = yaml.safe_load(Path('configs/pilot_single_gpu.yaml').read_text(encoding='utf-8-sig'))
    config['train']['lr'] = lr
    override = Path('configs') / f'stage3_lr_{lr:g}.yaml'
    override.write_text(yaml.safe_dump(config), encoding='utf-8')
    out = RUNS / f'{model}_s{SEED}_lr{lr:g}_steps{STEPS}'
    cmd = [sys.executable, '-u', '-m', 'tools.kaggle_stage1', '--model', model,
           '--override', str(override), '--steps', str(STEPS), '--seed', str(SEED),
           '--eval-every', '100', '--eval-windows', '128', '--device', 'cuda', '--out', str(out)]
    if (out / 'last.pt').exists():
        cmd.append('--resume')
    print(' '.join(cmd), flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
        if proc.wait():
            raise RuntimeError(f'{model} at {lr} failed')

if RUN_TRAINING:
    for lr in RATES:
        for model in ('attn', 'ttt'):
            train_candidate(model, lr)
else:
    print('Set RUN_TRAINING to True to start the six runs.')
'''),
        ('code', '''import pandas as pd
rows = []
for lr in RATES:
    for model in ('attn', 'ttt'):
        path = RUNS / f'{model}_s{SEED}_lr{lr:g}_steps{STEPS}' / 'metrics.jsonl'
        if path.exists():
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            final = [r for r in records if r['step'] == STEPS]
            if final:
                rows.append({'model': model, 'lr': lr, 'seed': SEED, **final[-1]})
if rows:
    df = pd.DataFrame(rows)
    display(df)
    df.to_csv(RUNS / 'learning_rate_results.csv', index=False)
    df.pivot(index='lr', columns='model', values='val_loss').plot(title='Final validation NLL')
else:
    print('No completed runs yet.')
'''),
        ('markdown', 'Save the notebook version with outputs and download learning_rate_results.csv and each spec.json. Repeat selected settings across at least three seeds. Reserve a fresh document level test set for final evaluation.\n')
    ]
    nb = dict(cells=[cell(kind, source, i) for i, (kind, source) in enumerate(items)],
              metadata=stage2['metadata'], nbformat=4, nbformat_minor=5)
    Path('notebooks/kaggle_stage3_learning_rate.ipynb').write_text(json.dumps(nb, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
