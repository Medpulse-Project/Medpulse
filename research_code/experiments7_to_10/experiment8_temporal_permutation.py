#!/usr/bin/env python3
"""EXPERIMENT 8 — Permuting order of synthetic target-drug refill intervals
and pre-index quantities, recomputing all 22 model predictors as of index.

Key design safeguards:
  * Patient partitions (600/100/100/200), 6 worlds/patient, latent labels, and
    the index medication event/date are fixed from Experiment 6.
  * The 4 inter-target refill gaps are PERMUTED, preserving their multiset,
    total duration, first target and final index dates, while moving 3 intermediate
    dated events. The 4 preindex target quantities are separately permuted,
    preserving the quantity multiset and holding the index quantity fixed.
  * Medication identities, days' supply, background events, and original prefix
    histories are unchanged. All modified events remain chronological/as-of index.
  * Full feature recomputation; all 22 predictors kept, including implicit order.
  * Model refit on perturbed train and freshly calibrated using only respective
    validation patients; separate original-model frozen perturbation check.

NOTE: This is NOT a literal full-event-order shuffle preserving exact dated
records: the refill-gap permutation changes intermediate dates, and quantity
permutation reallocates quantities to date slots. A loss of accuracy DOES NOT
by itself establish causal temporal order. Synthetic labels remain unchanged
and are assigned by the same generator that creates temporal patterns.
"""
from __future__ import annotations
import sys, os, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,average_precision_score

SOURCE=Path(os.environ.get('MEDPULSE_EXP6_SOURCE',str(Path(__file__).resolve().parents[1]/'original_Experiment6_not_included')))
OUT=Path(os.environ.get('MEDPULSE_REVIEW_OUT',str(Path(__file__).resolve().parent/'private_E7_E8_out')))
(OUT/'results').mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(SOURCE/'code'))
import importlib.util
sp=importlib.util.spec_from_file_location('experiment6_train',SOURCE/'code'/'04_train_evaluate.py')
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
t=m.traj
F=list(t.LONGITUDINAL_FEATURES)
assert len(F)==22


def build_caches():
    seq=t.get_original_sequences()
    print('Native original event data:',len(seq),'rows',flush=True)
    native={}
    for pid,g in seq.groupby('DESYNPUF_ID',sort=False):
        prefix,_,_,_,_=t.get_anchor(g)
        native[pid]=t.build_native_cache(prefix)
    ev=pd.read_csv(SOURCE/'results'/'generated_chronological_events_base.csv',
                   dtype={'DESYNPUF_ID':str,'PDE_ID':str,'PROD_SRVC_ID':str,'episode_id':str},
                   parse_dates=['date'])
    ev['target_fill']=ev.target_fill.astype(int)
    groups={eid:g.sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True)
            for eid,g in ev.groupby('episode_id',sort=False)}
    print('Generated base:',len(ev),'events',len(groups),'episode worlds',flush=True)
    return native,groups


def permute_episode(g,eid,mode,seed):
    suffix=g.copy()
    target_idx=np.flatnonzero(suffix.target_fill.to_numpy()==1)
    assert len(target_idx)==5,(eid,len(target_idx))
    # These target rows are in canonical _00..._04 chronological order.
    ids=suffix.PDE_ID.iloc[target_idx].astype(str).tolist()
    assert [x[-2:] for x in ids]==['00','01','02','03','04'],(eid,ids)
    assert int(target_idx[-1])==len(suffix)-1
    rng=np.random.default_rng(t.stable_seed('experiment8',seed,eid,mode))
    changes={'qty_changed':False,'gap_changed':False}
    if mode in ['quantity','both']:
        q=suffix.loc[target_idx[:4],'qty'].to_numpy(dtype=float).copy()
        pq=q[rng.permutation(4)]
        suffix.loc[target_idx[:4],'qty']=pq
        changes['qty_changed']=not np.array_equal(q,pq)
    if mode in ['gap','both']:
        dd=suffix.loc[target_idx,'date'].values.astype('datetime64[D]').astype('int64')
        gaps=np.diff(dd)
        assert len(gaps)==4 and (gaps>0).all()
        pgaps=gaps[rng.permutation(4)]
        new_dates=dd[0]+np.r_[0,np.cumsum(pgaps)]
        assert new_dates[0]==dd[0] and new_dates[-1]==dd[-1]
        assert np.array_equal(np.sort(pgaps),np.sort(gaps))
        suffix.loc[target_idx,'date']=pd.to_datetime(new_dates,unit='D')
        changes['gap_changed']=not np.array_equal(pgaps,gaps)
    # Background events retain every original attribute; index event pinned.
    suffix=suffix.sort_values(['date','PDE_ID'],kind='stable').reset_index(drop=True)
    assert suffix.iloc[-1].PDE_ID==ids[-1]
    assert suffix.date.is_monotonic_increasing
    assert suffix['date'].notna().all()
    return suffix,changes


def rebuild(base, native, groups, mode, seed):
    rows=[]; count_q=0;count_gap=0
    for i,rec in enumerate(base.itertuples(index=False)):
        eid=rec.episode_id
        g=groups[eid]
        pid=rec.patient_id
        assert pid==str(g.DESYNPUF_ID.iloc[0])
        suffix,chg=permute_episode(g,eid,mode,seed)
        count_q+=chg['qty_changed'];count_gap+=chg['gap_changed']
        index_id=f'EXP6_{pid}_{rec.family}_04'
        feats=t.compute_features_fast(native[pid],suffix,index_id)
        rows.append(feats)
        if (i+1)%1200==0:print('  ',mode,seed,'recomputed',i+1,'/',len(base),flush=True)
    features=pd.DataFrame(rows,index=base.index)
    assert len(features)==len(base) and set(features.columns)==set(F).union({'all_fills_last60','same_drug_refill_count'})
    out=base.copy()
    for f in F:
        out[f]=features[f].to_numpy()
    assert np.array_equal(out.latent_label.to_numpy(),base.latent_label.to_numpy())
    assert out.episode_id.equals(base.episode_id)
    assert (out[F].notna().all()).all()
    counts={c: int((~np.isclose(out[c],base[c],rtol=1e-9,atol=1e-10)).sum()) for c in F}
    return out,{'mode':mode,'seed':seed,'quantity_order_changed_worlds':count_q,
                'gap_order_changed_worlds':count_gap,
                'worlds_total':len(base),'feature_change_counts':counts}


def split_new(df,calids,valids):
    train=df[df.split=='train'].copy().reset_index(drop=True)
    calib=df[(df.split=='validation') & (df.patient_id.isin(calids))].copy().reset_index(drop=True)
    policy=df[(df.split=='validation') & (df.patient_id.isin(valids))].copy().reset_index(drop=True)
    test=df[df.split=='test'].copy().reset_index(drop=True)
    assert len(train)==3600 and len(calib)==len(policy)==600 and len(test)==1200
    return train,calib,policy,test


def train_xgb(tr,ca,va,te,name):
    model=clone(m.models()['XGB'])
    model.fit(tr[F],tr.latent_label.to_numpy())
    calib=m.fit_sigmoid(model.predict_proba(ca[F])[:,1],ca.latent_label.to_numpy())
    val=m.calibrate(calib,model.predict_proba(va[F])[:,1])
    thr=m.control_budget_threshold(val,va.latent_label.to_numpy())
    testscore=m.calibrate(calib,model.predict_proba(te[F])[:,1])
    row=m.metrics(te,testscore,thr,name,policy='perturbed_validation_5pct_control')
    row['n_features']=len(F)
    row['validation_FAR']=float(np.mean(val[va.latent_label==0]>=thr))
    return row,testscore


def make_pairs_bootstrap(base_test, pred, rows, B=1250):
    pats=np.sort(base_test.patient_id.unique());pid=base_test.patient_id.to_numpy()
    index={x:np.flatnonzero(pid==x) for x in pats}
    y=base_test.latent_label.to_numpy(dtype=int)
    refs='original_full_22'
    names=[n for n in pred if n!=refs]
    arrays={n:{'AUROC':[],'AUPRC':[],'F1':[]} for n in names}
    rng=np.random.default_rng(8102026)
    for iteration in range(B):
        sample=rng.choice(pats,size=len(pats),replace=True)
        ix=np.concatenate([index[x] for x in sample]);yy=y[ix]
        if len(set(yy))!=2:continue
        scores={}
        for n in pred:
            p=pred[n][ix];thr=rows[n]['threshold']
            z=p>=thr
            tp=np.count_nonzero((yy==1)&z)
            fp=np.count_nonzero((yy==0)&z)
            fn=np.count_nonzero((yy==1)&(~z))
            scores[n]=(roc_auc_score(yy,p),average_precision_score(yy,p),2*tp/max(2*tp+fp+fn,1))
        for n in names:
            for j,metric in enumerate(['AUROC','AUPRC','F1']):
                arrays[n][metric].append(scores[refs][j]-scores[n][j])
        if iteration%300==0:print('Bootstrap',iteration,'/',B,flush=True)
    result=[]
    for n in names:
        row={'contrast':refs+' minus '+n,'comparator':n,'n_bootstrap':len(arrays[n]['AUROC'])}
        for metric in ['AUROC','AUPRC','F1']:
            row['delta_'+metric]=rows[refs][metric]-rows[n][metric]
            row[metric+'_ci_low'],row[metric+'_ci_high']=np.quantile(arrays[n][metric],[.025,.975])
        result.append(row)
    return pd.DataFrame(result)


def main():
    started=time.perf_counter()
    base=pd.read_csv(SOURCE/'results'/'episode_features_base_rep0.csv',dtype={'patient_id':str})
    base_test=base[base.split=='test'].copy().reset_index(drop=True)
    original=pd.read_csv(SOURCE/'results'/'heldout_episode_predictions.csv',dtype={'patient_id':str})
    assert np.array_equal(base_test.episode_id.to_numpy(),original.episode_id.to_numpy())
    calids,valids=m.split_val_patients(base)
    original_scores=original.XGB_score.to_numpy()
    bundle=joblib.load(SOURCE/'results'/'experiment6_model_bundle.joblib')
    assert set(calids)==bundle['calibration_patient_ids']
    assert set(valids)==bundle['policy_patient_ids']
    row=m.metrics(base_test,original_scores,bundle['thresholds']['XGB'],'original_full_22')
    rows={'original_full_22':row}
    pred={'original_full_22':original_scores}
    cache,groups=build_caches()
    assert len(groups)==6000 and len(cache)==1000
    specs=[('quantity',0),('gap',0),('both',0),('both',1),('both',2)]
    audit=[]
    for mode,seed in specs:
        name=f'{mode}_order_shuffle_rep{seed}'
        print('\nRECOMPUTE',name,flush=True)
        perturbed,meta=rebuild(base,cache,groups,mode,seed)
        audit.append(meta)
        tr,ca,va,te=split_new(perturbed,calids,valids)
        assert (te.patient_id.to_numpy()==base_test.patient_id.to_numpy()).all()
        assert (te.latent_label.to_numpy()==base_test.latent_label.to_numpy()).all()
        # Input distribution intervention without refitting (original pipeline and
        # original validation calibration/threshold frozen).
        p_frozen=m.calibrate(bundle['calibrators']['XGB'],bundle['fitted']['XGB'].predict_proba(te[F])[:,1])
        frozen_name='original_frozen_on_'+name
        fr=m.metrics(te,p_frozen,bundle['thresholds']['XGB'],frozen_name,policy='original_threshold_frozen')
        fr['n_features']=22
        rows[frozen_name]=fr;pred[frozen_name]=p_frozen
        # Separate identical-hyperparameter model trained/calibrated on altered
        # train+validation episodes, and then scored on altered held-out episodes.
        newrow,pr=train_xgb(tr,ca,va,te,'refitted_'+name)
        rows[newrow['model']]=newrow
        pred[newrow['model']]=pr
        print('REFIT',name,'AUROC',round(newrow['AUROC'],5),
              'AUPRC',round(newrow['AUPRC'],5),'F1',round(newrow['F1'],5),flush=True)
        print('FROZEN',name,'AUROC',round(fr['AUROC'],5),flush=True)
        del perturbed,tr,ca,va,te
    dfrows=pd.DataFrame(list(rows.values()))
    dfrows.to_csv(OUT/'results'/'E8_order_permutation_performance.csv',index=False)
    boots=make_pairs_bootstrap(base_test,pred,rows,B=1250)
    boots.to_csv(OUT/'results'/'E8_paired_patient_bootstrap.csv',index=False)
    auditout=[]
    for meta in audit:
        for feat,nchanged in meta['feature_change_counts'].items():
            auditout.append({'mode':meta['mode'],'replicate':meta['seed'],'feature':feat,
               'changed_worlds':nchanged,'total_worlds':meta['worlds_total'],
               'quantity_order_changed_worlds':meta['quantity_order_changed_worlds'],
               'gap_order_changed_worlds':meta['gap_order_changed_worlds']})
    pd.DataFrame(auditout).to_csv(OUT/'results'/'E8_feature_recalculation_audit.csv',index=False)
    metadata={'experiment':'8','synthetic_only':True,'source':'Experiment 6 prepared native prefixes and generated base chronologies',
      'patients':{'train':600,'calibration':100,'threshold':100,'test':200},
      'seed_base':20261018,'controls':specs,'all_22_predictors_recalculated':True,
      'data_integrity':'patient labels, index event and date, original historical prefix preserved; no post-index predictors',
      'multiple_comparison_adjustment':'none — exploratory',
      'bootstrap_replicates':1250,'elapsed_seconds':time.perf_counter()-started}
    (OUT/'results'/'E8_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('\nMETRICS\n',dfrows[['model','AUROC','AUPRC','recall','F1','FAR']].to_string(index=False))
    print('\nCONTRASTS\n',boots[['contrast','delta_AUROC','AUROC_ci_low','AUROC_ci_high']].to_string(index=False))
    print('Elapsed',metadata['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
