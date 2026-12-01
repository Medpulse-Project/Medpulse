#!/usr/bin/env python3
"""Experiment 10: E6 event-count sensitivity, not a clinical validation.

Run with MEDPULSE_EXP6_SOURCE=/path/to/authorized/MedPulse_Experiment6,
MEDPULSE_E10_WORKDIR=/path/to/private/work, E10_WORKERS (default 4).
Copies and minimally patches the original generator to add adjustable counts.
Patient-level records/predictions stay in a private workspace.
"""
from __future__ import annotations
import os,shutil,subprocess,sys,time,json,argparse,hashlib
from pathlib import Path
import pandas as pd, numpy as np
ROOT=Path(os.environ.get('MEDPULSE_E10_WORKDIR',str(Path(__file__).resolve().parent/'private_work'))).resolve()
SOURCE=Path(os.environ['MEDPULSE_EXP6_SOURCE']).resolve()
WORKERS=int(os.environ.get('E10_WORKERS','4'))
ROOT.mkdir(parents=True,exist_ok=True)

def patch_generator(source:str)->str:
    changes=[
        ('import hashlib','import hashlib\nimport os'),
        ("FAMILIES=['reference'", "TARGET_EVENT_COUNT=int(os.environ.get('MEDPULSE_TARGET_EVENT_COUNT','5'))\nBACKGROUND_EVENT_COUNT=int(os.environ.get('MEDPULSE_BACKGROUND_EVENT_COUNT','0'))  # 0: original 3+Poisson\nassert TARGET_EVENT_COUNT>=5 and TARGET_EVENT_COUNT<=15\nassert BACKGROUND_EVENT_COUNT==0 or BACKGROUND_EVENT_COUNT>=3\nFAMILIES=['reference'"),
        ('for j in range(5):','for j in range(TARGET_EVENT_COUNT):'),
        ('progressive=(0.6+0.4*j/4)','progressive=(0.6+0.4*j/(TARGET_EVENT_COUNT-1))'),
        ('z*0.22*(j/4)','z*0.22*(j/(TARGET_EVENT_COUNT-1))'),
        ('background_count=3+additional','background_count=(3+additional) if BACKGROUND_EVENT_COUNT==0 else BACKGROUND_EVENT_COUNT'),
        ("index_id=f'EXP6_{pid}_{family}_04'", "index_id=f'EXP6_{pid}_{family}_{TARGET_EVENT_COUNT-1:02d}'"),
        ("'same_drug_refill_count':int(5+np.sum(native['codes']==str(targets.iloc[-1].PROD_SRVC_ID)))", "'same_drug_refill_count':int(len(targets)+np.sum(native['codes']==str(targets.iloc[-1].PROD_SRVC_ID)))"),
    ]
    for before,after in changes:
        n=source.count(before)
        assert n==1,(before,n)
        source=source.replace(before,after)
    return source

def prepare(name,target_count=5,background_count=0):
    dest=ROOT/name; code=dest/'code';inp=dest/'input';res=dest/'results'
    dest.mkdir(exist_ok=True);res.mkdir(exist_ok=True)
    if not code.exists():
        shutil.copytree(SOURCE/'code',code)
        g=code/'02_trajectory_generator.py'
        g.write_text(patch_generator(g.read_text()))
    if not inp.exists():inp.symlink_to(SOURCE/'input',target_is_directory=True)
    (dest/'experimental_configuration.json').write_text(json.dumps({'name':name,'target_event_count':target_count,'background_event_count':background_count,'base_seed':20261018,'original_split':{'train':600,'validation':200,'test':200},'original_source':'CMS DE-SynPUF synthetic'},indent=2))
    return dest

def execute(dest,count,bg):
    logs=dest/'execution.log'
    env={**os.environ,'MEDPULSE_TARGET_EVENT_COUNT':str(count),'MEDPULSE_BACKGROUND_EVENT_COUNT':str(bg),'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
    calls=[['code/03_generate_parallel.py','--regime','base','--replicate','0','--workers',str(WORKERS)],['code/04_train_evaluate.py']]
    for args,output in zip(calls,['episode_features_base_rep0.csv','primary_model_comparison.csv']):
        if (dest/'results'/output).exists():continue
        t=time.time()
        with logs.open('a') as log:
            log.write('COMMAND '+' '.join(args)+'\n');log.flush()
            p=subprocess.run([sys.executable,*args],cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT)
            log.write(f'END exit={p.returncode} elapsed={time.time()-t:.1f}s\n');log.flush()
        if p.returncode:raise RuntimeError(f'Error {args} see {logs}')
        print(f'{dest.name}: {output} {time.time()-t:.1f}s',flush=True)
    data=pd.read_csv(dest/'results'/'episode_features_base_rep0.csv',dtype={'patient_id':str})
    assert len(data)==6000 and data.patient_id.nunique()==1000 and data.episode_id.is_unique
    assert len(data.query("split=='test'"))==1200 and int(data.query("split=='test'").latent_label.sum())==399
    assert data.groupby('patient_id').size().eq(6).all()
    assert not data[data.select_dtypes(include=np.number).columns].isna().any().any()
    return data

def baseline_parity(dest):
    orig=pd.read_csv(SOURCE/'results'/'episode_features_base_rep0.csv',dtype={'patient_id':str}).sort_values('episode_id').reset_index(drop=True)
    new=pd.read_csv(dest/'results'/'episode_features_base_rep0.csv',dtype={'patient_id':str}).sort_values('episode_id').reset_index(drop=True)
    assert orig.shape==new.shape and list(orig.columns)==list(new.columns)
    assert orig.episode_id.equals(new.episode_id)
    num=orig.select_dtypes(include=np.number).columns
    d=max(float(np.nanmax(np.abs(orig[c].to_numpy()-new[c].to_numpy()))) for c in num)
    assert d<1e-8,d
    a=pd.read_csv(SOURCE/'results'/'primary_model_comparison.csv').sort_values('model').reset_index(drop=True)
    b=pd.read_csv(dest/'results'/'primary_model_comparison.csv').sort_values('model').reset_index(drop=True)
    assert a.model.equals(b.model)
    delta=max(float((a[m]-b[m]).abs().max()) for m in ['AUROC','AUPRC','F1','FAR'])
    assert delta<1e-9,delta
    meta={'baseline_count':5,'derived_numeric_max_abs_error':d,'model_metrics_max_abs_error':delta,'source_result_rows':len(orig),'pass':True}
    (ROOT/'baseline_parity.json').write_text(json.dumps(meta,indent=2))
    print('PASS original E6 parity',meta,flush=True)

def run_b_control():
    """E10B fixed 9-event suffix + 3 or 5 or 7 or 9 retained target events, same suffix background and index."""
    source=ROOT/'target_9'
    dataset=pd.read_csv(source/'results/episode_features_base_rep0.csv',dtype={'patient_id':str})
    events=pd.read_csv(source/'results/generated_chronological_events_base.csv',dtype={'DESYNPUF_ID':str,'PROD_SRVC_ID':str},parse_dates=['date'])
    assert len(dataset)==6000
    assert len(set(events.episode_id))==6000
    import importlib.util
    spec=importlib.util.spec_from_file_location('mod_E10traj',source/'code/02_trajectory_generator.py')
    t=importlib.util.module_from_spec(spec);sys.modules[spec.name]=t;spec.loader.exec_module(t)
    orig=t.get_original_sequences()
    events_dict={name:g.sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True) for name,g in events.groupby('episode_id',sort=False)}
    native_cache={}; ref=[]
    for pid,g in orig.groupby('DESYNPUF_ID',sort=False):
        prefix,*_=t.get_anchor(g)
        native_cache[pid]=t.build_native_cache(prefix)
    assert len(native_cache)==1000
    for n in (5,7,9):
        dst=prepare(f'fixed_index_{n}',target_count=n,background_count=0)
        output=dst/'results/episode_features_base_rep0.csv'
        if not output.exists():
            rows=[]; mismatch=0
            for k,r in enumerate(dataset.itertuples(index=False)):
                suffix=events_dict[r.episode_id]
                target=suffix[suffix.target_fill==1].sort_values('date',kind='stable')
                assert len(target)==9
                index_id=f'EXP6_{r.patient_id}_{r.family}_08'
                selected=target.tail(n)
                bg=suffix[suffix.target_fill==0]
                s=pd.concat([selected,bg],ignore_index=True).sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True)
                assert s.iloc[-1].PDE_ID==index_id
                feat=t.compute_features_fast(native_cache[r.patient_id],s,index_id)
                rr=r._asdict()
                for col,val in feat.items():rr[col]=val
                rows.append(rr)
                if n==9 and k<30:
                    for col,val in feat.items():
                        if not np.isclose(val,getattr(r,col),atol=1e-9,rtol=1e-9): mismatch+=1
            assert mismatch==0, mismatch
            out=pd.DataFrame(rows)
            assert out.patient_id.equals(dataset.patient_id) and out.episode_id.equals(dataset.episode_id)
            assert out.latent_label.equals(dataset.latent_label) and out.index_date.equals(dataset.index_date)
            out.to_csv(output,index=False)
        # reference features are invariant and the source's 9-event original reference is reused
        shutil.copy2(source/'results/original_prefix_reference_features.csv',dst/'results/original_prefix_reference_features.csv')
        execute(dst,n,0)
        if n==9:
            a=pd.read_csv(source/'results/primary_model_comparison.csv');b=pd.read_csv(dst/'results/primary_model_comparison.csv')
            assert max((a.set_index('model').AUROC-b.set_index('model').AUROC).abs())<1e-9
        print('10B fixed index done',n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['generate','fixed','all'],default='all');args=p.parse_args()
    if args.stage in ('generate','all'):
        for name,count,bg in [('target_5',5,0),('target_7',7,0),('target_9',9,0),('background_3',5,3),('background_5',5,5),('background_7',5,7)]:
            dest=prepare(name,count,bg); execute(dest,count,bg)
            if name=='target_5':baseline_parity(dest)
    if args.stage in ('fixed','all'):run_b_control()
    print('ALL REQUESTED E10 PRIVATE TRAINING COMPLETE',flush=True)
