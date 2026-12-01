#!/usr/bin/env python3
"""Controlled Experiment 9B: retain progressively more pre-index native events,
while holding the prediction timestamp, target drug, synthetic suffix events,
patient split and synthetic labels fixed. This is a history-availability control,
not a true prospective clinical validation or a direct fraction-of-original-prefix test.
"""
from pathlib import Path
import sys,os,json,time,shutil,subprocess
import pandas as pd
import numpy as np

ROOT=Path(os.environ.get('MEDPULSE_PREFIX_WORKSPACE', str(Path(__file__).resolve().parent/'private_work'))).expanduser().resolve()
HOME=ROOT/'fixed_index_control'
HOME.mkdir(exist_ok=True)
BASE=ROOT/'prefix_90'
# 90% is the fixed native anchor; alternatives use the most recent n events ending there.
PCTS=[55,65,73,85,90]
code_path=BASE/'code'
sys.path.insert(0,str(code_path))
import importlib.util
spec=importlib.util.spec_from_file_location('anchortraj',code_path/'02_trajectory_generator.py')
t=importlib.util.module_from_spec(spec);sys.modules[spec.name]=t;spec.loader.exec_module(t)
splits=t.get_splits()
src=t.get_original_sequences()
worlds=pd.read_csv(BASE/'results'/'episode_features_base_rep0.csv',dtype={'patient_id':str})
events=pd.read_csv(BASE/'results'/'generated_chronological_events_base.csv',dtype={'DESYNPUF_ID':str,'PROD_SRVC_ID':str},parse_dates=['date'])
by_world={k:v.sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True) for k,v in events.groupby('episode_id',sort=False)}
# Avoid loading or publishing any historical private-insurer data; this is CMS synthetic only.
assert len(by_world)==6000
world_rows={r.episode_id:r for r in worlds.itertuples(index=False)}
assert set(by_world)==set(world_rows)
all_native={k:g.reset_index(drop=True) for k,g in src.groupby('DESYNPUF_ID',sort=False)}
assert len(all_native)==1000

# Build compact numerical replacements, preserving all world metadata as supplied by 90%-anchor.
metrics=[];references={pct:[] for pct in PCTS};changes={pct:{} for pct in PCTS}
start=time.monotonic()
for i,(pid,orig) in enumerate(all_native.items()):
 n90=min(len(orig),max(8,int(len(orig)*.90)))
 native90=orig.iloc[:n90].copy()
 for pct in PCTS:
  n=min(n90,max(8,int(len(orig)*pct/100)))
  trimmed=native90.iloc[-n:].copy()
  cache=t.build_native_cache(trimmed)
  references[pct].append({'patient_id':pid,'split':splits[pid],**t.as_reference_prefix_features(trimmed)})
  for fam in t.FAMILIES:
   episodeid=f'{pid}_{fam}_base_0'
   suffix=by_world[episodeid]
   indexid=f'EXP6_{pid}_{fam}_04'
   x=t.compute_features_fast(cache,suffix,indexid)
   changes[pct][episodeid]=x
   if pct==90 and i<6:
    origrow=world_rows[episodeid]
    for key,value in x.items():
     assert np.isclose(value,getattr(origrow,key),atol=1e-9,rtol=1e-9),(key,value,getattr(origrow,key))
 if i%150==0:print('processed',i+1,'patients elapsed',round(time.monotonic()-start,1),flush=True)

for pct in PCTS:
 if pct==90:continue
 dst=HOME/f'history_{pct}'
 (dst/'results').mkdir(parents=True,exist_ok=True)
 if not (dst/'code').exists():shutil.copytree(BASE/'code',dst/'code')
 if not (dst/'input').exists(): (dst/'input').symlink_to(BASE/'input',target_is_directory=True)
 out=worlds.copy()
 for k in t.LONGITUDINAL_FEATURES+['all_fills_last60','same_drug_refill_count']:
  out[k]=[changes[pct][id][k] for id in out.episode_id]
 # All feature keys are modeled; assert all 24 numeric computed components were replaced.
 for k in list(next(iter(changes[pct].values())).keys()):
  assert k in out.columns
  out[k]=[changes[pct][id][k] for id in out.episode_id]
 assert set(out.episode_id)==set(worlds.episode_id)
 assert out.patient_id.equals(worlds.patient_id)
 assert out.latent_label.equals(worlds.latent_label)
 assert out.index_date.equals(worlds.index_date)
 assert len(out)==6000
 out.to_csv(dst/'results'/'episode_features_base_rep0.csv',index=False)
 pd.DataFrame(references[pct]).sort_values('patient_id').to_csv(dst/'results'/'original_prefix_reference_features.csv',index=False)
 print('saved',pct,'seconds',round(time.monotonic()-start,1),flush=True)

for pct in PCTS:
 if pct==90:continue
 dst=HOME/f'history_{pct}'
 out=dst/'results'/'primary_model_comparison.csv'
 if out.exists():continue
 env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
 print('Training fixed-index recent native-history',pct,flush=True)
 with (HOME/'fixed_index_training.log').open('a') as f:
  f.write('RUN '+str(pct)+'\n')
  f.flush()
  p=subprocess.run([sys.executable,'code/04_train_evaluate.py'],cwd=dst,env=env,stdout=f,stderr=subprocess.STDOUT)
  if p.returncode:raise RuntimeError('Training failed; see '+str(HOME/'fixed_index_training.log'))
 print('trained',pct,'elapsed',round(time.monotonic()-start,1),flush=True)

(HOME/'fixed_index_metadata.json').write_text(json.dumps({'label':'9B', 'fixed_source_prefix_fraction':.90,'retained_event_fractions':PCTS,
     'history_intervention':'keep the most recent floor(fraction * all source events) from fixed 90%-prefix; no changes to last source date or simulated suffix',
     'synthetic_label_worlds_constant':True,'index_target_fixed':True,
     'parity_checks_90_baseline_patient_worlds':6*6,
     'all_inputs_CMS_DE_SynPUF_synthetic':True,'elapsed_sec':round(time.monotonic()-start,1)},indent=2))
print('DONE FIXED-INDEX E9B',round(time.monotonic()-start,1),flush=True)
