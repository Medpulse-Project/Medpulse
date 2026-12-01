#!/usr/bin/env python3
"""Experiment 9: prefix-fraction sensitivity; no patient records in output package.
Reuses unmodified modelling code; changes exactly the native-prefix fraction in
copied generator via an environment variable. No external data used.
"""
from pathlib import Path
import os, shutil, subprocess, sys, time, json
import pandas as pd
import numpy as np

ROOT=Path(os.environ.get('MEDPULSE_PREFIX_WORKSPACE', str(Path(__file__).resolve().parent/'private_work'))).expanduser().resolve()
SOURCE=Path(os.environ['MEDPULSE_EXP6_SOURCE']).expanduser().resolve()
LEVELS=[0.55,0.65,0.73,0.85,0.90]
ROOT.mkdir(parents=True,exist_ok=True)
log=ROOT/'experiment9_master.log'

for frac in LEVELS:
    pct=int(round(frac*100));dest=ROOT/f'prefix_{pct:02d}'
    code=dest/'code'; results=dest/'results';inp=dest/'input'
    dest.mkdir(exist_ok=True);results.mkdir(exist_ok=True)
    if not code.exists():
        shutil.copytree(SOURCE/'code',code)
        gen=code/'02_trajectory_generator.py'
        s=gen.read_text()
        assert 'n=max(8,int(len(s)*.73))' in s
        s=s.replace('import hashlib','import hashlib\nimport os')
        s=s.replace("FAMILIES=['reference'", "PREFIX_FRACTION=float(os.environ.get('MEDPULSE_PREFIX_FRACTION','0.73'))\nassert 0.0<PREFIX_FRACTION<=1.0\nFAMILIES=['reference'")
        s=s.replace('n=max(8,int(len(s)*.73))', 'n=max(8,int(len(s)*PREFIX_FRACTION))')
        gen.write_text(s)
    if not inp.exists():
        inp.symlink_to(SOURCE/'input',target_is_directory=True)
    datafile=results/'episode_features_base_rep0.csv'
    resultsfile=results/'primary_model_comparison.csv'
    env={**os.environ,'MEDPULSE_PREFIX_FRACTION':str(frac),'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1', 'NUMEXPR_NUM_THREADS':'1'}
    def run(args):
        with log.open('a') as f:
            f.write(f'\nSTART fraction={frac} {time.strftime("%F %T")} : {args}\n');f.flush()
            start=time.monotonic()
            p=subprocess.run([sys.executable,*args],cwd=dest,env=env,stdout=f,stderr=subprocess.STDOUT)
            f.write(f'END {frac} code={p.returncode} elapsed={time.monotonic()-start:.1f}s\n');f.flush()
            if p.returncode:raise RuntimeError(f'Command failed; inspect {log}')
    if not datafile.exists():
        run(['code/03_generate_parallel.py','--regime','base','--replicate','0','--workers','6'])
    if not resultsfile.exists():
        run(['code/04_train_evaluate.py'])
    print('DONE',pct,'nrecords',len(pd.read_csv(datafile,usecols=['patient_id'])),'models',len(pd.read_csv(resultsfile)),flush=True)

# Verify exact parity for baseline 73, all sources sorted by episode id
ref=pd.read_csv(SOURCE/'results'/'episode_features_base_rep0.csv',dtype={'patient_id':str})
new=pd.read_csv(ROOT/'prefix_73/results/episode_features_base_rep0.csv',dtype={'patient_id':str})
assert list(new.columns)==list(ref.columns)
assert new.shape==ref.shape
assert new.episode_id.equals(ref.episode_id)
numeric=new.select_dtypes(include=np.number).columns
maxdiff=max(float(np.nanmax(abs(new[k].to_numpy()-ref[k].to_numpy()))) for k in numeric)
assert maxdiff<1e-8, maxdiff
op=pd.read_csv(SOURCE/'results'/'primary_model_comparison.csv')
np_=pd.read_csv(ROOT/'prefix_73/results/primary_model_comparison.csv')
m=op.merge(np_,on='model',suffixes=('_original','_reproduced'))
for k in ['AUROC','AUPRC','F1','FAR']:
    assert max(abs(m[f'{k}_original']-m[f'{k}_reproduced']))<1e-9,(k,max(abs(m[f'{k}_original']-m[f'{k}_reproduced'])))
(ROOT/'baseline_parity.json').write_text(json.dumps({'episode_feature_numeric_max_abs_error':maxdiff,'models_metrics_error_max':max([float(max(abs(m[f'{k}_original']-m[f'{k}_reproduced']))) for k in ['AUROC','AUPRC','F1','FAR']]),'n_worlds':len(new)},indent=2))
print('BASELINE PARITY PASS',maxdiff,flush=True)
