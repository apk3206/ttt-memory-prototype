"""Paired analysis of the TTT batch-size confirmation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t


def analyze(root):
    rows=[]
    for path in root.glob('ttt_s*_b*/metrics.jsonl'):
        spec=json.loads((path.parent/'spec.json').read_text())
        records=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        final=[r for r in records if r['step']==1000]
        if not final: continue
        batch=spec['train']['batch_size']
        assert batch in (4,8) and batch*spec['train']['grad_accum']==16
        assert spec['model']['mixer']=='ttt_linear' and spec['train']['lr']==0.0015
        assert spec.get('compile_mode','none')=='none'
        timing_path=path.parent/'timing.json'
        timing=json.loads(timing_path.read_text()) if timing_path.exists() else {}
        rows.append(dict(seed=spec['seed'],batch=batch,nll=final[-1]['val_loss'],
                         seconds=timing.get('seconds') if not timing.get('resumed',True) else None,
                         train_hash=spec['train_sha256'],val_hash=spec['val_sha256'],
                         tokenizer_hash=spec['tokenizer_sha256']))
    if not rows: raise RuntimeError(f'No completed runs in {root}. Restore saved run folders first.')
    df=pd.DataFrame(rows)
    for name in ('train_hash','val_hash','tokenizer_hash'):
        assert df[name].nunique()==1, 'Data hashes differ'
    df.to_csv(root/'runs.csv',index=False)
    paired=df.pivot(index='seed',columns='batch',values='nll').dropna()
    if not {4,8}.issubset(paired.columns): raise RuntimeError('Both batch sizes are required')
    delta=paired[8]-paired[4]
    report=dict(paired_seeds=list(map(int,paired.index)),pairs=len(delta),
                mean_nll_change=float(delta.mean()),margin_nats=0.01,
                note='Positive change means worse batch-8 NLL. The 0.01 margin is a chosen practical tolerance. Student-t interval assumes approximately normal independent seed differences; five seeds provide limited evidence.')
    if len(delta)>1:
        se=float(delta.std(ddof=1)/np.sqrt(len(delta)))
        upper=float(delta.mean()+t.ppf(.95,len(delta)-1)*se)
        report.update(upper_one_sided_95_nll_change=upper,
                      within_proposed_margin=bool(len(delta)>=5 and upper<.01))
    speed=df.pivot(index='seed',columns='batch',values='seconds').dropna()
    report['runtime_pairs']=len(speed)
    if len(speed) and {4,8}.issubset(speed.columns):
        report['median_runtime_speedup']=float((speed[4]/speed[8]).median())
    paired['batch8_minus_batch4']=delta
    paired.to_csv(root/'paired_nll.csv')
    (root/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True)
    analyze(p.parse_args().root)
