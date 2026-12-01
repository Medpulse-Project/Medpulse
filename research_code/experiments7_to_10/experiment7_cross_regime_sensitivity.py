#!/usr/bin/env python3
"""Exploratory stress generalization of E7: freeze models+calibrators+policy
trained on original base rep0, score previously generated alternate test draws.
No training, recalibration, model/threshold selection on alternate tests.
"""
from pathlib import Path
import sys, os, importlib.util
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,average_precision_score
SOURCE=Path(os.environ.get('MEDPULSE_EXP6_SOURCE',str(Path(__file__).resolve().parents[1]/'original_Experiment6_not_included')))
OUT=Path(os.environ.get('MEDPULSE_REVIEW_OUT',str(Path(__file__).resolve().parent/'private_E7_E8_out')))
sys.path.insert(0,str(SOURCE/'code'))
sp=importlib.util.spec_from_file_location('e6',SOURCE/'code'/'04_train_evaluate.py')
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
t=m.traj
CFG={
 'limited_9':list(t.SNAPSHOT_FEATURES),
 'history_only_9':['new_drugs_last60','ratio_mean_last3','ratio_min_last3','ratio_slope_last3',
            'early_refills_last3','overlap_days_sum_last3','qty_per_day_change',
            'qty_per_day_slope','qty_per_day_cv_last5'],
 'full_22':list(t.LONGITUDINAL_FEATURES),
}
FILES={
 'base_0':'episode_features_base_rep0.csv',
 'base_1':'episode_features_base_rep1.csv',
 'base_2':'episode_features_base_rep2.csv',
 'attenuated':'episode_features_attenuated_rep0.csv',
 'amplified':'episode_features_amplified_rep0.csv',
 'shifted':'episode_features_shifted_rep0.csv',
}

def main():
 tr,cal,policy,ts0,_=m.prep()
 fitted={}
 for key,features in CFG.items():
    mo=clone(m.models()['XGB']);mo.fit(tr[features],tr.latent_label.to_numpy())
    c=m.fit_sigmoid(mo.predict_proba(cal[features])[:,1],cal.latent_label.to_numpy())
    v=m.calibrate(c,mo.predict_proba(policy[features])[:,1])
    thr=m.control_budget_threshold(v,policy.latent_label.to_numpy())
    fitted[key]=(mo,c,thr)
 rows=[];cis=[]
 for name,fname in FILES.items():
    df=pd.read_csv(SOURCE/'results'/fname,dtype={'patient_id':str})
    test=df[df.split=='test'].copy().reset_index(drop=True)
    assert len(test)==1200 and set(test.patient_id)==set(ts0.patient_id)
    ref_index=pd.MultiIndex.from_frame(ts0[['patient_id','family']])
    test=test.set_index(['patient_id','family']).loc[ref_index].reset_index()
    assert np.array_equal(test.latent_label.to_numpy(),ts0.latent_label.to_numpy())
    prob={}
    for key,features in CFG.items():
        mo,c,thr=fitted[key]
        p=m.calibrate(c,mo.predict_proba(test[features])[:,1]);prob[key]=p
        row=m.metrics(test,p,thr,key,regime=name,policy='base_validation_frozen')
        rows.append(row)
    group={pid:np.flatnonzero(test.patient_id.to_numpy()==pid) for pid in test.patient_id.unique()}
    patients=np.array(sorted(group));y=test.latent_label.to_numpy(dtype=int)
    rng=np.random.default_rng(7033)
    contrasts=[('history_only_9','limited_9'),('full_22','history_only_9'),('full_22','limited_9')]
    for a,b in contrasts:
        bs_a=[];bs_ap=[]
        for _ in range(600):
            idx=np.concatenate([group[pid] for pid in rng.choice(patients,size=len(patients),replace=True)])
            bs_a.append(roc_auc_score(y[idx],prob[a][idx])-roc_auc_score(y[idx],prob[b][idx]))
            bs_ap.append(average_precision_score(y[idx],prob[a][idx])-average_precision_score(y[idx],prob[b][idx]))
        cis.append({'regime':name,'contrast':a+' minus '+b,
            'delta_AUROC':roc_auc_score(y,prob[a])-roc_auc_score(y,prob[b]),
            'AUROC_CI_low':np.quantile(bs_a,.025),'AUROC_CI_high':np.quantile(bs_a,.975),
            'delta_AUPRC':average_precision_score(y,prob[a])-average_precision_score(y,prob[b]),
            'AUPRC_CI_low':np.quantile(bs_ap,.025),'AUPRC_CI_high':np.quantile(bs_ap,.975),
            'n_cluster_bootstrap':600})
 pd.DataFrame(rows).to_csv(OUT/'results'/'E7_cross_generator_test_performance.csv',index=False)
 pd.DataFrame(cis).to_csv(OUT/'results'/'E7_cross_generator_paired_intervals.csv',index=False)
 print(pd.DataFrame(rows).pivot(index='regime',columns='model',values='AUROC').round(5).to_string())
 print(pd.DataFrame(cis)[['regime','contrast','delta_AUROC','AUROC_CI_low','AUROC_CI_high']].to_string(index=False))

if __name__=='__main__':main()
