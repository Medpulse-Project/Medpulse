"""Parallel reproducible generated-trajectories experiment runner.

Uses patient-level sharding; no patient is split between workers.
"""
import argparse,sys,time,importlib.util
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('trajectory_gen',Path(__file__).parent/'02_trajectory_generator.py')
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)

def run_one(args):
    regime,replicate,ids,write_events,shard_id=args
    t=time.time()
    df,refs,events=module.make_dataset(regime,replicate,only_ids=ids,write_events=write_events)
    print(f'shard={shard_id},regime={regime},rep={replicate},patients={len(ids)},records={len(df)},seconds={time.time()-t:.1f}',flush=True)
    return df,refs,events

def generate(regime,replicate,nworkers,write_events=False,only_splits=None):
    splits=module.get_splits()
    ids=sorted([k for k,v in splits.items() if only_splits is None or v in only_splits])
    partitions=[ids[i::nworkers] for i in range(nworkers)]
    items=[(regime,replicate,part,write_events,i) for i,part in enumerate(partitions)]
    data=[]; refs=[]; ev=[]
    with ProcessPoolExecutor(max_workers=nworkers) as pool:
        futures=[pool.submit(run_one,item) for item in items]
        for fut in as_completed(futures):
            a,b,c=fut.result()
            data.append(a)
            if len(b):refs.append(b)
            if len(c):ev.append(c)
    all_df=pd.concat(data,ignore_index=True).sort_values('episode_id').reset_index(drop=True)
    assert len(all_df)==len(ids)*6 and all_df.patient_id.nunique()==len(ids)
    all_df.to_csv(ROOT/'results'/f'episode_features_{regime}_rep{replicate}.csv',index=False)
    if refs:
        pd.concat(refs,ignore_index=True).sort_values('patient_id').to_csv(ROOT/'results'/'original_prefix_reference_features.csv',index=False)
    if ev:
        pd.concat(ev,ignore_index=True).sort_values(['episode_id','date','PDE_ID']).to_csv(ROOT/'results'/'generated_chronological_events_base.csv',index=False)
    print('Done',regime,replicate,all_df.shape,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--regime',default='base',choices=list(module.REGIMES))
    parser.add_argument('--replicate',type=int,default=0)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--splits',default='all')
    args=parser.parse_args()
    generate(args.regime,args.replicate,args.workers,write_events=(args.regime=='base' and args.replicate==0),only_splits=None if args.splits=='all' else set(args.splits.split(',')))
