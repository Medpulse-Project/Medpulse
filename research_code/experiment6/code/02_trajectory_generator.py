"""Experiment 6: time-ordered event extension and strictly retrospective feature extraction.

Important: derived outcomes are *simulation assignments*, not clinical misuse labels.
All simulated scenarios begin with a patient-specific historical DE-SynPUF prefix;
all medication IDs in the generated suffix are synthetic or copies of synthetic CMS
codes. All features at the final simulated event use events dated <= index time.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SEED=20261018
FAMILIES=['reference','benign_mimic','timing','intensity','diversification','combined']
POS_FAMILIES=set(FAMILIES)-{'reference','benign_mimic'}

@dataclass(frozen=True)
class Regime:
    name:str
    strength:float=1.0
    noise:float=0.12
    mimic:float=1.0

REGIMES={
 'base':Regime('base',1.0,0.13,1.0),
 'attenuated':Regime('attenuated',0.65,0.15,1.0),
 'amplified':Regime('amplified',1.35,0.13,1.0),
 'shifted':Regime('shifted',0.90,0.21,1.30),
}

def stable_seed(*parts):
    data='|'.join(map(str,parts)).encode('utf8')
    return int.from_bytes(hashlib.sha256(data).digest()[:8],'little') % (2**32-1)


def get_splits():
    splits={}
    for s in ('Train','Validation','Test'):
        p=ROOT/'input'/f'MedPulse_Experiment2_{s}_Features.csv'
        df=pd.read_csv(p,usecols=['DESYNPUF_ID'],dtype={'DESYNPUF_ID':str})
        ids=set(df['DESYNPUF_ID'].dropna())
        splits.update({i:s.lower() for i in ids})
    assert len(splits)==1000
    return splits


def get_original_sequences():
    p=ROOT/'input'/'cms_1000_original_event_sequences.csv'
    df=pd.read_csv(p,dtype={'DESYNPUF_ID':str,'PDE_ID':str,'PROD_SRVC_ID':str},parse_dates=['date'])
    df=df[df.supply.gt(0) & df.date.notna() & df.PROD_SRVC_ID.notna()].copy()
    df['qty']=df['qty'].clip(lower=0)
    assert df.DESYNPUF_ID.nunique()==1000
    assert len(df)==82764
    return df.sort_values(['DESYNPUF_ID','date','PDE_ID'],kind='stable')


def get_anchor(sequence):
    s=sequence.sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True)
    n=max(8,int(len(s)*.73))
    n=min(n,len(s))
    prefix=s.iloc[:n].copy()
    candidates=prefix[(prefix.supply.between(14,60))&(prefix.qty>0)]
    if len(candidates)==0:
        candidates=prefix[(prefix.supply>0)&(prefix.qty>0)]
    if len(candidates)==0: candidates=prefix
    chosen=candidates.iloc[-1]
    target=str(chosen.PROD_SRVC_ID)
    supply=int(np.clip(chosen.supply,7,60))
    qty=float(max(chosen.qty,1.0))
    date=pd.Timestamp(prefix.date.iloc[-1]);
    # Retain original prefix, but assign a prediction event entirely after the prefix.
    return prefix,target,supply,qty,date


def latent_assignment(pid,family):
    if family not in POS_FAMILIES:return 0
    r=np.random.default_rng(stable_seed('label',SEED,pid,family))
    return int(r.uniform()<0.53)


def generate_episode(prefix,pid,family,regime:Regime,replicate=0):
    """Return chronologically consistent future synthetic PDE events and index event ID."""
    # The incoming prefix was selected ONCE in get_anchor. Do not re-truncate it.
    candidates=prefix[(prefix.supply.between(14,60)) & (prefix.qty>0)]
    if len(candidates)==0: candidates=prefix[(prefix.supply>0)&(prefix.qty>0)]
    if len(candidates)==0: candidates=prefix
    chosen=candidates.iloc[-1]
    target=str(chosen.PROD_SRVC_ID)
    supply=int(np.clip(chosen.supply,7,60))
    qty=float(max(chosen.qty,1))
    index_date=pd.Timestamp(prefix.date.iloc[-1])
    label=latent_assignment(pid,family)
    rng=np.random.default_rng(stable_seed('events',SEED,pid,family,regime.name,replicate))
    # Class-conditional activations have strongly overlapping continuous distributions.
    z=max(0.0,rng.normal(1.0 if label else 0.38,0.66 if label else 0.75))
    if family=='benign_mimic': z=max(0.0,rng.normal(0.60*regime.mimic,0.70))
    activity={'timing':(1.0,0.0,0.0),'intensity':(0.0,1.0,0.0),
              'diversification':(0.0,0.0,1.0),'combined':(0.56,0.56,0.56),
              'benign_mimic':(0.65,0.50,0.55),'reference':(0.0,0.0,0.0)}[family]
    clock=index_date+pd.Timedelta(days=3)
    suffix=[]
    base_qty_day=max(qty/max(supply,1),0.01)
    for j in range(5):
        if j>0:
            progressive=(0.6+0.4*j/4)
            drop=regime.strength*activity[0]*z*0.16*progressive
            ratio=float(np.clip(1.045-drop+rng.normal(0,regime.noise),0.52,1.35))
            clock=clock+pd.Timedelta(days=max(4,round(ratio*supply)))
        else:
            ratio=np.nan
        increase=regime.strength*activity[1]*z*0.22*(j/4)
        noise=rng.normal(0,regime.noise*.45)
        new_q=max(1.0,round(qty*(1+increase+noise)))
        suffix.append({
            'DESYNPUF_ID':pid,'PDE_ID':f'EXP6_{pid}_{family}_{j:02d}',
            'date':clock,'PROD_SRVC_ID':target,'qty':float(new_q),'supply':int(supply),
            'generated':1,'target_fill':1,'family':family,'latent_label':label
        })
    last=clock
    first=suffix[0]['date']
    other_codes=[str(x) for x in prefix.PROD_SRVC_ID.unique() if str(x)!=target]
    # Background medication events are present in *every* scenario; new codes can
    # also occur in benign/negative worlds so presence of a new NDC isn't a label.
    additional=int(min(6,rng.poisson(0.80+regime.strength*activity[2]*z*1.65)))
    background_count=3+additional
    for k in range(background_count):
        if k<3 and len(other_codes):
            code=str(rng.choice(other_codes))
        else:
            code=f'SIM_NDC_{pid}_{family}_{k}'
        # Keep background dates in the final 60-day window, but strictly before
        # the prediction target event so chronological feature extraction is valid.
        maxback=min(58,max(2,(last-first).days-1))
        offset=int(rng.integers(1,maxback+1))
        event_date=last-pd.Timedelta(days=offset)
        if event_date<=first:event_date=first+pd.Timedelta(days=1)
        if event_date>=last:event_date=last-pd.Timedelta(days=1)
        a=float(rng.choice(prefix.supply[(prefix.supply>0)].values))
        q=float(rng.choice(prefix.qty[(prefix.qty>0)].values)) if (prefix.qty>0).any() else qty
        suffix.append({
           'DESYNPUF_ID':pid,'PDE_ID':f'EXP6_{pid}_{family}_bg{k:02d}',
           'date':event_date,'PROD_SRVC_ID':code,'qty':max(1,round(q)),
           'supply':int(np.clip(a,7,90)),
           'generated':1,'target_fill':0,'family':family,'latent_label':label
        })
    suffix=pd.DataFrame(suffix).sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True)
    # Original source is immutable; all new events must occur after last native date.
    assert suffix.date.min()>prefix.date.max()
    assert suffix.date.max()==last
    assert suffix.PDE_ID.nunique()==len(suffix)
    assert (suffix.supply>0).all() and (suffix.qty>0).all()
    index_id=f'EXP6_{pid}_{family}_04'
    assert index_id==suffix.iloc[-1].PDE_ID,(index_id,suffix.iloc[-1].PDE_ID)
    return suffix,index_id,label


def compute_features(prefix,suffix,index_id):
    """Strict as-of-index features calculated from chronological dispensing events."""
    p=prefix[['date','PROD_SRVC_ID','qty','supply','PDE_ID']].copy()
    p['generated']=0
    events=pd.concat([p,suffix[['date','PROD_SRVC_ID','qty','supply','PDE_ID','generated']]],ignore_index=True)
    events=events.sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True)
    idx=int(np.flatnonzero(events.PDE_ID.to_numpy()==index_id)[0])
    current=events.iloc[idx]
    history=events.iloc[:idx+1].copy()
    prior=history.iloc[:-1]
    # No future events can contribute to the index prediction.
    assert (history.date<=current.date).all()
    assert idx==len(events)-1
    drug=str(current.PROD_SRVC_ID)
    same=history[history.PROD_SRVC_ID.astype(str)==drug].copy()
    assert len(same)>=5
    supply=same.supply.to_numpy(dtype=float)
    qty=same.qty.to_numpy(dtype=float)
    dt=(same.date.diff().dt.days).to_numpy(dtype=float)
    refill=dt[1:]/np.clip(supply[:-1],1,None)
    refill_recent=refill[-3:]
    # Use the start of the new simulated target-drug episode as the dose baseline;
    # original same-NDC fills may be temporally remote and are not valid here.
    sim_same=same[same.generated==1]
    dose=sim_same.qty.to_numpy(dtype=float)/np.clip(sim_same.supply.to_numpy(dtype=float),1,None)
    qtyrat=dose[-1]/max(dose[0],.01)
    # Temporal context from the prior *native* CMS prefix, not future/other worlds.
    native=history[history.generated==0]
    baseline_qty=np.median(native.qty.to_numpy(dtype=float)/np.clip(native.supply.to_numpy(dtype=float),1,None))
    native_gaps=native.date.diff().dt.days.dropna().to_numpy(dtype=float)
    median_gap=float(np.median(native_gaps)) if len(native_gaps) else 30.0
    prior_gaps=history.date.diff().dt.days.dropna().to_numpy(dtype=float)
    current_t=current.date
    last_30=history[history.date>current_t-pd.Timedelta(days=30)]
    last_60=history[history.date>current_t-pd.Timedelta(days=60)]
    old_codes=set(native.PROD_SRVC_ID.astype(str))
    new_codes=set(last_60.PROD_SRVC_ID.astype(str))-old_codes
    cnt60=len(last_60)
    # same-drug refill overlap is valid for SIMULATED repeats; original synthetic
    # histories barely contain natural repeated NDC sequences (reported separately).
    overlap=np.maximum(0,supply[:-1]-dt[1:])
    trend=float(np.polyfit(np.arange(5),dose[-5:],1)[0]) /max(dose[0],.01)
    gaptrend=float(np.polyfit(np.arange(len(refill_recent)),refill_recent,1)[0])
    baseline_distinct=int(native[native.date>native.date.max()-pd.Timedelta(days=60)].PROD_SRVC_ID.nunique())
    x={
        'index_date':current_t,'target_drug_id':drug,
        'current_qty_per_day':float(dose[-1]),
        'current_days_supply':float(supply[-1]),
        'current_qty':float(qty[-1]),
        'last_refill_ratio':float(refill[-1]),
        'last_days_early':float(overlap[-1]),
        'same_drug_refill_count':int(len(same)),
        'all_fills_last30':int(len(last_30)),
        'all_fills_last60':int(cnt60),
        'distinct_drugs_last60':int(last_60.PROD_SRVC_ID.nunique()),
        'new_drugs_last60':int(len(new_codes)),
        'reference_qtyday_median':float(baseline_qty),
        'reference_interevent_gap_median':float(median_gap),
        'reference_drug_diversity_last60':float(baseline_distinct),
        'ratio_mean_last3':float(np.mean(refill_recent)),
        'ratio_min_last3':float(np.min(refill_recent)),
        'ratio_slope_last3':gaptrend,
        'early_refills_last3':int(np.sum(refill_recent<0.9)),
        'overlap_days_sum_last3':float(np.sum(overlap[-3:])),
        'qty_per_day_change':float(qtyrat),
        'qty_per_day_slope':trend,
        'qty_per_day_cv_last5':float(np.std(dose[-5:])/max(np.mean(dose[-5:]),.01)),
        'recent_medication_diversity_delta':float(last_60.PROD_SRVC_ID.nunique()-baseline_distinct),
        'recent_fill_intensity_ratio':float(cnt60/max(1,len(native[native.date>native.date.max()-pd.Timedelta(days=60)]))),
        'recent_all_event_gap_median':float(np.median(prior_gaps[-5:])) if len(prior_gaps) else 0,
    }
    assert len(x)==26, len(x)
    return x



def build_native_cache(prefix):
    """Pre-compute the immutable native prefix used by all six patient-worlds."""
    date_days=prefix.date.values.astype('datetime64[D]').astype('int64')
    codes=prefix.PROD_SRVC_ID.astype(str).to_numpy()
    supply=prefix.supply.to_numpy(dtype=float)
    qty=prefix.qty.to_numpy(dtype=float)
    gaps=np.diff(date_days)
    qd=qty/np.maximum(supply,1)
    t=int(date_days[-1])
    return {
       'date_days':date_days,'codes':codes,'supply':supply,'qty':qty,
       'old_codes':set(codes),'baseline_qty':float(np.median(qd)),
       'baseline_gap':float(np.median(gaps)) if len(gaps) else 30.0,
       'last60_distinct':int(len(set(codes[date_days>t-60]))),
       'last60_count':int(np.sum(date_days>t-60)),
    }


def compute_features_fast(native,suffix,index_id):
    """Vectorized as-of-date equivalent of compute_features on the full history.

    Native events are strictly before simulated extension; suffix is date-ordered.
    Features are computed through, and including, the index target dispensing event.
    """
    assert suffix.iloc[-1].PDE_ID==index_id
    suffix_dates=suffix.date.values.astype('datetime64[D]').astype('int64')
    dates=np.concatenate([native['date_days'],suffix_dates])
    codes=np.concatenate([native['codes'],suffix.PROD_SRVC_ID.astype(str).to_numpy()])
    now=int(dates[-1])
    recent30=dates>now-30
    recent60=dates>now-60
    targets=suffix[suffix.target_fill==1].sort_values('date',kind='stable')
    # The same target NDC may occur naturally in the prefix; for the most recent
    # three simulated repeat intervals, that older history cannot alter results.
    target_dates=targets.date.values.astype('datetime64[D]').astype('int64')
    supply=targets.supply.to_numpy(dtype=float)
    qty=targets.qty.to_numpy(dtype=float)
    dose=qty/np.maximum(supply,1)
    refill=np.diff(target_dates)/np.maximum(supply[:-1],1)
    recent=refill[-3:]
    overlap=np.maximum(0,supply[:-1]-np.diff(target_dates))
    gap=np.diff(dates)
    last60_codes=set(codes[recent60])
    return {
        'current_qty_per_day':float(dose[-1]),
        'current_days_supply':float(supply[-1]),
        'current_qty':float(qty[-1]),
        'last_refill_ratio':float(refill[-1]),
        'last_days_early':float(overlap[-1]),
        'same_drug_refill_count':int(5+np.sum(native['codes']==str(targets.iloc[-1].PROD_SRVC_ID))),
        'all_fills_last30':int(recent30.sum()),
        'all_fills_last60':int(recent60.sum()),
        'distinct_drugs_last60':int(len(last60_codes)),
        'new_drugs_last60':int(len(last60_codes-native['old_codes'])),
        'reference_qtyday_median':native['baseline_qty'],
        'reference_interevent_gap_median':native['baseline_gap'],
        'reference_drug_diversity_last60':float(native['last60_distinct']),
        'ratio_mean_last3':float(np.mean(recent)),
        'ratio_min_last3':float(np.min(recent)),
        'ratio_slope_last3':float(np.polyfit(np.arange(3),recent,1)[0]),
        'early_refills_last3':int(np.sum(recent<0.9)),
        'overlap_days_sum_last3':float(np.sum(overlap[-3:])),
        'qty_per_day_change':float(dose[-1]/max(dose[0],.01)),
        'qty_per_day_slope':float(np.polyfit(np.arange(5),dose[-5:],1)[0])/max(dose[0],.01),
        'qty_per_day_cv_last5':float(np.std(dose[-5:])/max(np.mean(dose[-5:]),.01)),
        'recent_medication_diversity_delta':float(len(last60_codes)-native['last60_distinct']),
        'recent_fill_intensity_ratio':float(recent60.sum()/max(1,native['last60_count'])),
        'recent_all_event_gap_median':float(np.median(gap[-5:])) if len(gap) else 0,
    }

SNAPSHOT_FEATURES=[
 'current_qty_per_day','current_days_supply','current_qty',
 'last_refill_ratio','last_days_early','all_fills_last30','distinct_drugs_last60',
 'reference_qtyday_median','reference_interevent_gap_median'
]
LONGITUDINAL_FEATURES=SNAPSHOT_FEATURES+[
 'new_drugs_last60','reference_drug_diversity_last60',
 'ratio_mean_last3','ratio_min_last3','ratio_slope_last3',
 'early_refills_last3','overlap_days_sum_last3','qty_per_day_change',
 'qty_per_day_slope','qty_per_day_cv_last5','recent_medication_diversity_delta',
 'recent_fill_intensity_ratio','recent_all_event_gap_median'
]
ANOMALY_FEATURES=['last_refill_ratio','last_days_early','all_fills_last30',
 'all_fills_last60','distinct_drugs_last60','current_qty_per_day',
 'reference_qtyday_median','reference_interevent_gap_median',
 'recent_all_event_gap_median']

def as_reference_prefix_features(prefix):
    # Reference-only features (no later synthetic outcome or scenario membership).
    from datetime import timedelta
    native=prefix.sort_values(['date','PDE_ID'],kind='stable')
    current=native.iloc[-1]; t=current.date
    recent=native[native.date>t-pd.Timedelta(days=60)]
    m30=native[native.date>t-pd.Timedelta(days=30)]
    gaps=native.date.diff().dt.days.dropna().to_numpy(dtype=float)
    qd=native.qty.to_numpy(dtype=float)/np.clip(native.supply.to_numpy(dtype=float),1,None)
    same=native[native.PROD_SRVC_ID==current.PROD_SRVC_ID]
    refill=float((same.date.iloc[-1]-same.date.iloc[-2]).days/same.supply.iloc[-2]) if len(same)>=2 else 1.0
    return {
     'last_refill_ratio':refill,
     'last_days_early':max(0,(1-refill)*float(current.supply)),
     'all_fills_last30':int(len(m30)),
     'all_fills_last60':int(len(recent)),
     'distinct_drugs_last60':int(recent.PROD_SRVC_ID.nunique()),
     'current_qty_per_day':float(qd[-1]),
     'reference_qtyday_median':float(np.median(qd)),
     'reference_interevent_gap_median':float(np.median(gaps)) if len(gaps) else 30.0,
     'recent_all_event_gap_median':float(np.median(gaps[-5:])) if len(gaps) else 30.0
    }

def make_dataset(regime='base',replicate=0,splits=None,only_splits=None,only_ids=None,write_events=False):
    if isinstance(regime,str):regime=REGIMES[regime]
    if splits is None:splits=get_splits()
    if only_splits is not None:only_splits=set(only_splits)
    if only_ids is not None:only_ids=set(only_ids)
    cohorts=get_original_sequences()
    rows=[]; refrows=[]; eventrows=[]
    for counter,(pid,g) in enumerate(cohorts.groupby('DESYNPUF_ID',sort=False)):
        split=splits[pid]
        if only_ids is not None and pid not in only_ids:continue
        if only_splits is not None and split not in only_splits:continue
        prefix,target,supply,qty,index_date=get_anchor(g)
        native=build_native_cache(prefix)
        if regime.name=='base' and replicate==0:
            refrows.append({'patient_id':pid,'split':split,**as_reference_prefix_features(prefix)})
        for family in FAMILIES:
            suffix,index_id,y=generate_episode(prefix,pid,family,regime,replicate)
            features=compute_features_fast(native,suffix,index_id)
            # Full vs optimized chronology audit for a reproducible patient-world.
            if counter<3 and family in ('timing','intensity') and regime.name=='base' and replicate==0:
                full=compute_features(prefix,suffix,index_id)
                for k,v in features.items():
                    if not np.isclose(float(v),float(full[k]),atol=1e-9,rtol=1e-9):
                        raise AssertionError((k,v,full[k]))
            rows.append({
              'patient_id':pid,'split':split,'family':family,'latent_label':y,
              'episode_id':f'{pid}_{family}_{regime.name}_{replicate}',
              'index_date':suffix.date.iloc[-1],'regime':regime.name,'replicate':replicate,
              **features
            })
            if write_events:
                add=suffix[['DESYNPUF_ID','PDE_ID','date','PROD_SRVC_ID','qty','supply','generated','target_fill']].copy()
                add['episode_id']=rows[-1]['episode_id']; add['family']=family; add['latent_label']=y; add['split']=split
                eventrows.extend(add.to_dict('records'))
        if counter%150==0 and counter:print(f'{regime.name},rep={replicate}: processed {counter} patients',flush=True)
    df=pd.DataFrame(rows)
    assert df.episode_id.is_unique
    assert not df[LONGITUDINAL_FEATURES].isna().any().any()
    assert (df.groupby('patient_id').size()==6).all()
    refs=pd.DataFrame(refrows)
    events=pd.DataFrame(eventrows) if write_events else pd.DataFrame()
    return df,refs,events

if __name__=='__main__':
    import sys
    regime=sys.argv[1] if len(sys.argv)>1 else 'base'
    df,ref,events=make_dataset(regime,write_events=(regime=='base'))
    out=ROOT/'results';out.mkdir(exist_ok=True)
    df.to_csv(out/f'episode_features_{regime}.csv',index=False)
    if len(ref):ref.to_csv(out/'original_prefix_reference_features.csv',index=False)
    if len(events):events.to_csv(out/'generated_chronological_events_base.csv',index=False)
    print(df.groupby(['split','family']).latent_label.agg(['size','sum']).to_string())
    print('saved',regime,len(df),'patients',df.patient_id.nunique(),'positive',round(df.latent_label.mean(),4))
