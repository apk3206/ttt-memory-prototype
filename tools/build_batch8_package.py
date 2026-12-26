"""Build the five-seed batch-8 confirmation package."""
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'batch8_confirmation_kaggle'


def main():
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT.parent/'speed_compile_kaggle/ttt_speed_bundle.zip') as src, zipfile.ZipFile(OUT/'ttt_batch8_bundle.zip','w',zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist(): dst.writestr(item.filename,src.read(item.filename))
        dst.write(ROOT/'tools/analyze_batch8.py','ttt_stage3/tools/analyze_batch8.py')
    old=json.loads((ROOT/'notebooks/02_accuracy_verification.ipynb').read_text())
    bootstrap=''.join(old['cells'][1]['source']).replace('tools/check_speed_parity.py','tools/analyze_batch8.py').replace('speed_compile','batch8_confirmation')
    def code(s):
        compile(s,'cell','exec')
        return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True))
    train="""import yaml, time
RUN_TRAINING = False
SEEDS = [7,11,13,17,19]
OUT = Path('/kaggle/working/batch8_confirmation_runs')
OUT.mkdir(exist_ok=True)
if RUN_TRAINING:
    for index, seed in enumerate(SEEDS):
        for batch in ((4,8) if index%2==0 else (8,4)):
            folder=OUT/f'ttt_s{seed}_b{batch}'
            metrics=folder/'metrics.jsonl'
            if metrics.exists() and any(json.loads(l)['step']==1000 for l in metrics.read_text().splitlines() if l.strip()):
                print('Already completed',folder); continue
            cfg=yaml.safe_load(Path('configs/pilot_single_gpu.yaml').read_text())
            cfg['train'].update(batch_size=batch,grad_accum=16//batch,lr=0.0015)
            override=Path('configs')/f'batch8_{batch}.yaml'
            override.write_text(yaml.safe_dump(cfg))
            resumed=(folder/'last.pt').exists()
            cmd=[sys.executable,'-u','-m','tools.kaggle_stage1','--model','ttt','--override',str(override),
                 '--steps','1000','--seed',str(seed),'--eval-every','100','--eval-windows','128',
                 '--device','cuda','--out',str(folder)]
            if resumed: cmd.append('--resume')
            start=time.perf_counter()
            subprocess.run(cmd,check=True)
            (folder/'timing.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,resumed=resumed,
                gpu=torch.cuda.get_device_name(0),torch=torch.__version__),indent=2))
else: print('Set RUN_TRAINING=True to start ten paired runs.')
"""
    analysis="""# This cell can run independently after a kernel restart.
from pathlib import Path
import json, sys, subprocess, shutil
OUT=Path('/kaggle/working/batch8_confirmation_runs')
code_root=Path('/kaggle/working/batch8_confirmation_input/ttt_stage3')
if not (code_root/'tools/analyze_batch8.py').exists():
    code_root=Path('/kaggle/working/batch8_confirmation_code')
if not (code_root/'tools/analyze_batch8.py').exists():
    raise RuntimeError('Run the setup cell to restore analysis code. Training does not need to be repeated.')
subprocess.run([sys.executable,str(code_root/'tools/analyze_batch8.py'),'--root',str(OUT)],check=True)
shutil.make_archive('/kaggle/working/batch8_confirmation_runs','zip',OUT)
print('Download batch8_confirmation_runs.zip and save the notebook outputs.')
"""
    nb=dict(nbformat=4,nbformat_minor=5,metadata=old['metadata'],cells=[dict(cell_type='markdown',metadata={},source=['# TTT batch-8 confirmation\nFive fresh seeds, paired eager batch 4/accumulation 4 and batch 8/accumulation 2. Same 1,000-step budget and learning rate 0.0015. Read START_HERE.md.\n']),code(bootstrap),code(train),code(analysis)])
    for i,c in enumerate(nb['cells']): c['id']=f'batch8-{i}'
    text=json.dumps(nb,indent=1)
    (OUT/'batch8_multiseed_confirmation.ipynb').write_text(text)
    (ROOT/'notebooks/batch8_multiseed_confirmation.ipynb').write_text(text)
    # Fix the earlier analysis cell's missing OUT after restart.
    cell=old['cells'][-1]
    s=''.join(cell['source'])
    if "OUT = Path('/kaggle/working/speed_accuracy_runs')" not in s:
        cell['source']=("from pathlib import Path\nimport json\nOUT = Path('/kaggle/working/speed_accuracy_runs')\n"+s).splitlines(True)
    (ROOT/'notebooks/02_accuracy_verification.ipynb').write_text(json.dumps(old,indent=1))
    (OUT/'previous_accuracy_analysis_fixed.ipynb').write_text(json.dumps(old,indent=1))
    print(OUT)


if __name__=='__main__': main()
