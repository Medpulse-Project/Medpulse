#!/usr/bin/env python3
"""EXPERIMENT 7 — Prespecified history-block and dimensionality controls.

Source: archived Experiment 6 (no source files are modified).
Data: CMS DE-SynPUF-derived SYNTHETIC events + simulated latent labels.
Data partition: 600 train, 100 calibration, 100 threshold, 200 test patients.
Main learner identical to archive Experiment 6 XGBoost (same hyperparameters/seed).
Exploratory comparisons. No test-set feature selection or multiple-test correction.
Distribute only aggregate outputs — derived patient-level predictions are internal.
"""
from __future__ import annotations
import sys, os, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score

SOURCE = Path(os.environ.get('MEDPULSE_EXP6_SOURCE', str(Path(__file__).resolve().parents[1]/'original_Experiment6_not_included')))
OUT = Path(os.environ.get('MEDPULSE_REVIEW_OUT', str(Path(__file__).resolve().parent/'private_E7_E8_out')))
(OUT / 'results').mkdir(parents=True, exist_ok=True)
(OUT / 'internal').mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SOURCE / 'code'))
import importlib.util
sp=importlib.util.spec_from_file_location('experiment6_train',SOURCE / 'code' / '04_train_evaluate.py')
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
t=m.traj
SEED = 20261018
BASE=list(t.SNAPSHOT_FEATURES)
# Prespecification by content, not test-set feature importance.
BLOCKS={
    'utilization_diversity': [
        'new_drugs_last60','reference_drug_diversity_last60',
        'recent_medication_diversity_delta','recent_fill_intensity_ratio',
        'recent_all_event_gap_median'],
    'refill_history': ['ratio_mean_last3','ratio_min_last3','early_refills_last3','overlap_days_sum_last3'],
    'dose_history': ['qty_per_day_change','qty_per_day_cv_last5'],
    'explicit_order_slopes': ['ratio_slope_last3','qty_per_day_slope'],
}
ALL=list(t.LONGITUDINAL_FEATURES)
assert len(BASE)==9 and len(ALL)==22 and set(ALL)==set(t.LONGITUDINAL_FEATURES)
HISTORY9 = ['new_drugs_last60','ratio_mean_last3','ratio_min_last3','ratio_slope_last3',
            'early_refills_last3','overlap_days_sum_last3','qty_per_day_change',
            'qty_per_day_slope','qty_per_day_cv_last5']
assert len(HISTORY9)==9


def feature_configs():
    d={'limited_9':BASE}
    order=['utilization_diversity','refill_history','dose_history','explicit_order_slopes']
    f=BASE.copy()
    for b in order:
        f=f+BLOCKS[b]
        d['add_through_'+b+'_'+str(len(f))]=f.copy()
    d['full_22']=ALL
    for b, cols in BLOCKS.items():
        d['leave_out_'+b+'_'+str(22-len(cols))]=[f for f in ALL if f not in cols]
    d['history_only_9']=HISTORY9
    assert set(d['add_through_explicit_order_slopes_22'])==set(d['full_22'])
    del d['add_through_explicit_order_slopes_22']
    return d


def evaluate_set(fits,df,cols, label):
    model,cal = fits
    raw=model.predict_proba(df[cols])[:,1]
    return m.calibrate(cal,raw)


def train_config(train,calib,policy,test,cols,name):
    model=clone(m.models()['XGB'])
    model.fit(train[cols],train.latent_label.to_numpy())
    cal=m.fit_sigmoid(model.predict_proba(calib[cols])[:,1],calib.latent_label.to_numpy())
    val_pred=evaluate_set((model,cal),policy,cols,name)
    thr=m.control_budget_threshold(val_pred,policy.latent_label.to_numpy())
    tst_pred=evaluate_set((model,cal),test,cols,name)
    row=m.metrics(test,tst_pred,thr,name,policy='validation_5pct_control')
    row['n_features']=len(cols)
    row['validation_FAR']=float(np.mean(val_pred[policy.latent_label.to_numpy()==0]>=thr))
    return row,tst_pred,model


def placebo_datasets(dfs,seed):
    # Feature-count-matched 22 predictor negative control: 13 synthetic columns
    # created by independently permuting the 13 original extra feature columns
    # within each patient-disjoint partition. No access to labels at any step.
    # As a negative control this breaks the added columns' outcome association;
    # it does NOT match their generative joint distribution or clinical meaning.
    rng=np.random.default_rng(seed)
    extras=[x for x in ALL if x not in BASE]
    cols=BASE+['placebo_'+x for x in extras]
    retval=[]
    for df in dfs:
        new=df[BASE+['latent_label','patient_id','episode_id']].copy()
        for x in extras:
            v=df[x].to_numpy()
            new['placebo_'+x]=v[rng.permutation(len(v))]
        retval.append(new)
    return retval,cols


def bootstrap_contrasts(test,predictions,rows,B=1250):
    pats=np.sort(test.patient_id.unique())
    idxs={p:np.flatnonzero(test.patient_id.to_numpy()==p) for p in pats}
    yy=test.latent_label.to_numpy(dtype=int)
    p_full=predictions['full_22']
    p_base=predictions['limited_9']
    entries=[]
    main=['limited_9','history_only_9','add_through_utilization_diversity_14',
          'add_through_refill_history_18','add_through_dose_history_20']
    main+=[x for x in rows if x.startswith('leave_out_')]
    main+=[x for x in rows if x.startswith('placebo_')]
    targets=[('full_22',name) for name in main]+[('history_only_9','limited_9')]
    metrics={name:rows[name] for name in rows}
    rng=np.random.default_rng(78127)
    auroc_samples={pair:[] for pair in targets}
    auprc_samples={pair:[] for pair in targets}
    f1_samples={pair:[] for pair in targets}
    for i in range(B):
        chosen=rng.choice(pats,size=len(pats),replace=True)
        ii=np.concatenate([idxs[p] for p in chosen]);y=yy[ii]
        if y.min()==y.max():continue
        scores={}
        ap={}
        fs={}
        for k in rows:
            p=predictions[k][ii]
            scores[k]=roc_auc_score(y,p)
            ap[k]=average_precision_score(y,p)
            pred=(p>=metrics[k]['threshold'])
            tp=np.count_nonzero((y==1)&pred)
            fp=np.count_nonzero((y==0)&pred)
            fn=np.count_nonzero((y==1)&(~pred))
            fs[k]=2*tp/max(2*tp+fp+fn,1)
        for pair in targets:
            a,b=pair
            auroc_samples[pair].append(scores[a]-scores[b])
            auprc_samples[pair].append(ap[a]-ap[b])
            f1_samples[pair].append(fs[a]-fs[b])
        if i%250==0:print('Bootstrap',i,'/',B,flush=True)
    for a,b in targets:
        v={
          'contrast':a+' minus '+b,'model_1':a,'model_2':b,'n_bootstrap':len(auroc_samples[(a,b)])
        }
        for key,func,arr in [('AUROC',lambda k:metrics[k]['AUROC'],auroc_samples[(a,b)]),
                             ('AUPRC',lambda k:metrics[k]['AUPRC'],auprc_samples[(a,b)]),
                             ('F1',lambda k:metrics[k]['F1'],f1_samples[(a,b)])]:
            v['delta_'+key]=func(a)-func(b)
            v[key+'_ci_low'],v[key+'_ci_high']=np.quantile(arr,[.025,.975])
        entries.append(v)
    return pd.DataFrame(entries)


def main():
    start=time.perf_counter()
    train,calib,policy,test,_=m.prep()
    archived=pd.read_csv(SOURCE/'results'/'heldout_episode_predictions.csv',dtype={'patient_id':str})
    assert np.array_equal(test.episode_id.to_numpy(),archived.episode_id.to_numpy())
    assert 200==test.patient_id.nunique()==policy.patient_id.nunique()*2==calib.patient_id.nunique()*2
    rows={}; predictions={};features={}
    for name,cols in feature_configs().items():
        print('Fitting',name,'nfeat',len(cols),flush=True)
        row,p,model=train_config(train,calib,policy,test,cols,name)
        rows[name]=row;predictions[name]=p;features[name]=cols
        print(' ->',round(row['AUROC'],5),round(row['AUPRC'],5),'F1',round(row['F1'],5),'FAR',round(row['FAR'],5),flush=True)
    # preserve a clean parity check with original 22-feature model
    orig=archived.XGB_score.to_numpy()
    difference=np.max(abs(predictions['full_22']-orig))
    print('Full model archived score max abs difference:',difference,flush=True)
    assert difference<1e-9, 'Reproduced full-history XGB differs from original archive'
    for k in range(3):
        name='placebo_22_seed'+str(k)
        ds,cols=placebo_datasets([train,calib,policy,test],seed=52017+k)
        print('Fitting',name,flush=True)
        row,p,model=train_config(*ds,cols,name)
        rows[name]=row;predictions[name]=p;features[name]=cols
        print(' ->',round(row['AUROC'],5),flush=True)
    report=pd.DataFrame(list(rows.values()))
    report.to_csv(OUT/'results'/'E7_feature_block_performance.csv',index=False)
    bootstrap=bootstrap_contrasts(test,predictions,rows,B=1250)
    bootstrap.to_csv(OUT/'results'/'E7_paired_patient_bootstrap.csv',index=False)
    pd.DataFrame([{'model':k,'n_features':len(v),'features':' | '.join(v)} for k,v in features.items()]).to_csv(OUT/'results'/'E7_feature_dictionary.csv',index=False)
    meta={'experiment':'7','synthetic_only':True,'seed':SEED,'benchmark':'archived Experiment 6 base replication 0',
          'patients':{'train':600,'calibration':100,'threshold':100,'test':200},
          'n_predictors_from_actual_code':len(ALL),'archive_full_22_score_max_abs_error':float(difference),
          'bootstrap_replicates':1250, 'multiple_comparison_adjustment':'none, exploratory',
          'feature_selection':'prespecified from code; no selection on test patients',
          'elapsed_seconds':float(time.perf_counter()-start)}
    (OUT/'results'/'E7_metadata.json').write_text(json.dumps(meta,indent=2))
    print('\nRESULTS\n',report[['model','n_features','AUROC','AUPRC','F1','FAR']].to_string(index=False))
    print('\nCONTRASTS\n',bootstrap[['contrast','delta_AUROC','AUROC_ci_low','AUROC_ci_high']].to_string(index=False))
    print('Elapsed',meta['elapsed_seconds'],flush=True)
    return rows,predictions

if __name__=='__main__':main()
