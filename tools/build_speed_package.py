"""Build the compiler and microbatch experiments for Kaggle."""
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'speed_compile_kaggle'


def main():
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT.parent / 'stage3_today/ttt_stage3_bundle.zip') as src, zipfile.ZipFile(OUT / 'ttt_speed_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as dst:
        replacements = ['tools/kaggle_stage1.py', 'tools/profile_training.py', 'tools/check_speed_parity.py']
        for item in src.infolist():
            if item.filename not in ['ttt_stage3/'+p for p in replacements]:
                dst.writestr(item.filename, src.read(item.filename))
        for name in replacements:
            dst.write(ROOT / name, 'ttt_stage3/'+name)
    source = json.loads((ROOT.parent / 'final_budget_kaggle/02_gpu_profiling.ipynb').read_text())
    bootstrap = ''.join(source['cells'][1]['source']).replace('tools/profile_training.py', 'tools/check_speed_parity.py').replace('final_budget', 'speed_compile').replace('final-budget', 'speed experiment')
    def code(text):
        compile(text, '<notebook>', 'exec')
        return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.splitlines(True))
    settings = """import itertools, yaml
VARIANTS = [(b, 16//b, mode) for b in (4,8,16) for mode in ('none','default')]
# reduce-overhead can be added later as a separate experiment.
"""
    bench = """OUT = Path('/kaggle/working/speed_results')
OUT.mkdir(exist_ok=True)
statuses = []
for model in ('attn','ttt'):
    for batch, accum, mode in VARIANTS:
        tag = f'{model}_b{batch}_a{accum}_{mode}'
        folder = OUT / tag
        folder.mkdir(exist_ok=True)
        common = ['--model',model,'--batch',str(batch),'--compile-mode',mode]
        commands = [
            [sys.executable,'-u','-m','tools.check_speed_parity',*common,'--out',str(folder/'parity.json')],
            [sys.executable,'-u','-m','tools.profile_training',*common,'--accumulation',str(accum),'--out',str(folder)]]
        try:
            for i, cmd in enumerate(commands):
                print(tag, 'parity' if i==0 else 'profile', flush=True)
                with (folder/f'process_{i}.log').open('w') as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
            statuses.append({'run':tag,'status':'passed'})
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            statuses.append({'run':tag,'status':'failed','error':str(exc)})
            print('Failed; inspect log',folder)
        (OUT/'status.json').write_text(json.dumps(statuses,indent=2))
import pandas as pd
rows = [json.loads((OUT/r['run']/'summary.json').read_text()) for r in statuses if r['status']=='passed']
if rows:
    df = pd.DataFrame(rows)
    display(df[['model','batch','compile_mode','median_step_seconds','tokens_per_second','warmup_including_compile_seconds']])
    df.to_csv(OUT/'speed_results.csv',index=False)
shutil.make_archive('/kaggle/working/speed_results','zip',OUT)
"""
    training = """RUN_TRAINING = False
SEEDS = [42] # Add fresh seeds after choosing a promising variant.
RATES = {'attn':0.0012, 'ttt':0.0015}
OUT = Path('/kaggle/working/speed_accuracy_runs')
OUT.mkdir(exist_ok=True)
if RUN_TRAINING:
    for seed in SEEDS:
        for model in ('attn','ttt'):
            for batch, accum, mode in VARIANTS:
                tag = f'{model}_s{seed}_b{batch}_a{accum}_{mode}'
                config = yaml.safe_load(Path('configs/pilot_single_gpu.yaml').read_text())
                config['train'].update(batch_size=batch,grad_accum=accum,lr=RATES[model])
                override = Path('configs') / (tag+'.yaml')
                override.write_text(yaml.safe_dump(config))
                folder = OUT / tag
                cmd = [sys.executable,'-u','-m','tools.kaggle_stage1','--model',model,
                       '--override',str(override),'--steps','1000','--seed',str(seed),
                       '--eval-every','100','--eval-windows','128','--device','cuda',
                       '--compile-mode',mode,'--out',str(folder)]
                if (folder/'last.pt').exists(): cmd.append('--resume')
                subprocess.run(cmd,check=True)
else:
    print('Review the profiling parity results, select VARIANTS, then set RUN_TRAINING=True.')
"""
    analysis = """from pathlib import Path
import json
OUT = Path('/kaggle/working/speed_accuracy_runs')
import pandas as pd
rows=[]
for p in OUT.glob('*/metrics.jsonl'):
    spec=json.loads((p.parent/'spec.json').read_text())
    records=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    final=[r for r in records if r['step']==1000]
    if final:
        rows.append(dict(run=p.parent.name,model=spec['model']['mixer'],seed=spec['seed'],
                    batch=spec['train']['batch_size'],compile_mode=spec.get('compile_mode','none'),**final[-1]))
if rows:
    df=pd.DataFrame(rows)
    reference=df[(df.batch==4)&(df.compile_mode=='none')][['model','seed','val_loss']].rename(columns={'val_loss':'reference_nll'})
    df=df.merge(reference,on=['model','seed'],how='left')
    df['nll_change']=df.val_loss-df.reference_nll
    display(df[['run','val_loss','reference_nll','nll_change']])
    df.to_csv(OUT/'accuracy_comparison.csv',index=False)
print('Save the notebook version with all outputs and download speed_accuracy_runs.')
"""
    for name,title,cells in [('01_compile_batch_benchmark.ipynb','Compiler and microbatch speed study',[code(bootstrap),code(settings),code(bench)]),
                             ('02_accuracy_verification.ipynb','Training quality verification',[code(bootstrap),code(settings),code(training),code(analysis)])]:
        nb=dict(nbformat=4,nbformat_minor=5,metadata=source['metadata'],cells=[dict(cell_type='markdown',metadata={},source=['# '+title+'\nAttach ttt_speed_bundle.zip as a Kaggle dataset. Enable one GPU. Read the supplied guide before running.\n'])]+cells)
        for i,c in enumerate(nb['cells']): c['id']=f'cell-{i}'
        text=json.dumps(nb,indent=1)
        (OUT/name).write_text(text,encoding='utf-8')
        (ROOT/'notebooks'/name).write_text(text,encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
