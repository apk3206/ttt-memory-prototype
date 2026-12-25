"""Prepare a wider, matched learning-rate pilot and a fresh confirmation."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'stage5_next'
SOURCE = ROOT.parent / 'stage3_today'


def main():
    OUT.mkdir(exist_ok=True)
    pilot = json.loads((SOURCE / '01_learning_rate.ipynb').read_text(encoding='utf-8'))
    for c in pilot['cells']:
        s = ''.join(c['source'])
        s = (s.replace('# Stage 3 learning rate study', '# Stage 5 learning rate extension')
             .replace('stage3_runs', 'stage5_runs').replace('stage3_lr_', 'stage5_lr_')
             .replace('[0.00015, 0.0003, 0.0006]', '[0.0009, 0.0012]')
             .replace("'lr': lr, 'seed': SEED, **final[-1]", "'base_lr': lr, 'seed': SEED, **final[-1]")
             .replace("pivot(index='lr'", "pivot(index='base_lr'")
             .replace('start the six runs', 'start the four runs'))
        c['source'] = s.splitlines(True)
    pilot['cells'][0]['source'] = [
        '# Stage 5 learning-rate extension\n',
        'Run four new trials at 0.0009 and 0.0012 for both models. Compare against the Stage 3 0.0006 pilot. '
        'Use the same dataset, seed 42, 500 steps and validation windows. '
        'Set RUN_TRAINING=True to start.\n']
    pilot['cells'][-1]['source'] = [
        'Save outputs and stage5_runs. Compare base_lr and final val_loss with the audited Stage 3 results. '
        'Choose rates for confirmation only after reviewing all trials.\n']
    confirm = json.loads((SOURCE / '02_confirmation.ipynb').read_text(encoding='utf-8'))
    for c in confirm['cells']:
        s = ''.join(c['source']).replace('Stage 4', 'Stage 6').replace('Stage 3', 'Stage 5')
        s = s.replace('stage4_runs', 'stage6_runs').replace('stage4_', 'stage6_')
        c['source'] = s.splitlines(True)
    for name, nb in [('kaggle_stage5_lr_extension.ipynb', pilot),
                     ('kaggle_stage6_confirmation.ipynb', confirm)]:
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), name, 'exec')
        content = json.dumps(nb, indent=1)
        (OUT / name).write_text(content, encoding='utf-8')
        (ROOT / 'notebooks' / name).write_text(content, encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
