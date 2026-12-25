"""Package the final-budget study and independent GPU profiler for Kaggle."""
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'final_budget_kaggle'


def main():
    OUT.mkdir(exist_ok=True)
    original = ROOT.parent / 'stage3_today/ttt_stage3_bundle.zip'
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(OUT / 'ttt_final_budget_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as dest:
        for item in src.infolist():
            dest.writestr(item.filename, src.read(item.filename))
        dest.write(ROOT / 'tools/profile_training.py', 'ttt_stage3/tools/profile_training.py')
    nb = json.loads((ROOT / 'notebooks/kaggle_stage5_lr_extension.ipynb').read_text())
    for c in nb['cells']:
        s = ''.join(c['source'])
        s = s.replace('STEPS = 500', 'STEPS = 1000').replace('[0.0009, 0.0012]', '[0.0006, 0.0009, 0.0012, 0.0015]')
        s = s.replace('stage5_runs', 'final_budget_runs').replace('four runs', 'eight runs')
        c['source'] = s.splitlines(True)
    nb['cells'][0]['source'] = ['# Final-budget tuning\nEight trials, seed 42, 1,000 steps and 4,096,000 targets each. Both models receive the same rate grid. Attach the new final-budget dataset bundle. Set RUN_TRAINING=True.\n']
    nb['cells'][-1]['source'] = ['Save the complete final_budget_runs directory. Select one rate per model using final validation NLL, then confirm with fresh seeds. Validation remains development data.\n']
    def cell(s, i):
        return dict(cell_type='code', id=f'profile-{i}', source=s.splitlines(True), metadata={}, execution_count=None, outputs=[])
    bootstrap = ''.join(nb['cells'][1]['source'])
    # Require the new profiler bundle even if older Stage 3 datasets are also attached.
    bootstrap = bootstrap.replace("if (p.parent / 'tools/kaggle_stage1.py').is_file()", "if (p.parent / 'tools/profile_training.py').is_file()")
    bootstrap = bootstrap.replace("if 'ttt_stage3/data_hashes.json' in z.namelist():", "if 'ttt_stage3/tools/profile_training.py' in z.namelist():")
    bootstrap = bootstrap.replace('stage3_extracted_code', 'final_budget_code').replace('stage3_input', 'final_budget_input')
    bootstrap = bootstrap.replace('Attach the Stage 3 dataset', 'Attach the final-budget dataset')
    nb['cells'][1]['source'] = bootstrap.splitlines(True)
    profile = dict(metadata=nb['metadata'], nbformat=4, nbformat_minor=5, cells=[
        dict(cell_type='markdown', metadata={}, source=['# GPU training profile\nUse the new final-budget bundle and one GPU. Run separately from training. Timings exclude validation and checkpoint saving. Models start from random weights.\n']),
        cell(bootstrap, 1),
        cell("""PROFILE_OUT = Path('/kaggle/working/gpu_profiles')
for model in ('attn', 'ttt'):
    subprocess.run([sys.executable, '-u', '-m', 'tools.profile_training', '--model', model,
                    '--out', str(PROFILE_OUT / model)], check=True)
""", 2),
        cell("""import pandas as pd
rows = [json.loads(p.read_text()) for p in PROFILE_OUT.glob('*/summary.json')]
display(pd.DataFrame(rows)[['model', 'median_step_seconds', 'tokens_per_second', 'peak_allocated_bytes']])
shutil.make_archive('/kaggle/working/gpu_profiles', 'zip', PROFILE_OUT)
print('Download gpu_profiles.zip. Inspect operators.txt and the Chrome trace in each model folder.')
""", 3)])
    for name, content in [('01_final_budget_tuning.ipynb', nb), ('02_gpu_profiling.ipynb', profile)]:
        for c in content['cells']:
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), name, 'exec')
        (OUT / name).write_text(json.dumps(content, indent=1), encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
