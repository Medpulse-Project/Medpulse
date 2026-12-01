#!/usr/bin/env python3
"""MedPulse independent synthetic stress-test and leakage-resistant stacking.

All source rows are CMS DE-SynPUF synthetic claim-feature anchors; labels are
freshly simulated latent assignments, never real medication-misuse diagnoses.
Synthetic snapshots are NOT actual longitudinal episodes and should not be
interpreted as externally validated claims histories.

Run: python medpulse_revision_experiments.py --source /path/to/extracted/archive --output /path/out
"""
from __future__ import annotations
import argparse, json, time, warnings, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, confusion_matrix
from scipy.special import expit, logit
from xgboost import XGBClassifier
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RANDOM_SEED=436
FAMILIES=['EARLY_REFILL','INTENSITY','MEDICATION_EXPANSION','PROVIDER_DISPERSION','COMBINED']
META=['RF_probability','XGB_probability','IsolationForest_score','OneClassSVM_score','Autoencoder_score','PatientAnomaly_any_alert','PatientAnomaly_2of3_alert','rule_count','rule_alert']
BASE_FIVE=['refill_ratio','intensity_escalation_ratio','drug_count_delta','distinct_prescribers_30d','distinct_pharmacies_30d']
WEIGHTS={
 'REFERENCE':np.array([0.05,0.05,0.05,0.05,0.05]),
 'BENIGN_MIMIC':np.array([0.80,0.65,0.65,0.70,0.70]),
 'EARLY_REFILL':np.array([1.00,0.20,0.18,0.12,0.13]),
 'INTENSITY':np.array([0.20,1.00,0.35,0.12,0.12]),
 'MEDICATION_EXPANSION':np.array([0.20,0.34,1.00,0.20,0.20]),
 'PROVIDER_DISPERSION':np.array([0.22,0.20,0.26,0.95,0.95]),
 'COMBINED':np.array([0.80,0.78,0.78,0.75,0.75]),
}
SLOTS=['REFERENCE','EARLY_REFILL','INTENSITY','MEDICATION_EXPANSION','PROVIDER_DISPERSION','COMBINED','BENIGN_MIMIC']


def corrected_label(df):
 s=df['scenario_type'].astype(str); sev=df['scenario_severity'].astype(str)
 return (s.isin(['S01_EARLY_REFILL','S02_REPEATED_OVERLAP','S03_INTENSITY_ESCALATION','S06_MULTI_DRUG','S07_COMBINED']) | (s.isin(['S04_PRESCRIBER_SWITCH','S05_PHARMACY_SWITCH']) & sev.isin(['moderate','high']))).astype('int8')


def build_counterfactual_stress(df, env, seed):
 """Create overlapping feature perturbations with latent, pre-generated labels.

 Two replicas per each original seven reference anchors. Scenario family is
 metadata only; it is never input to a supervised model. Positive and benign
 controls can occupy overlapping feature values; no exact feature rule defines y.
 """
 rng=np.random.default_rng(seed)
 base=df[df['scenario_type']=='REFERENCE'].copy()
 if len(base)==0: raise ValueError('reference rows missing')
 if not (base['DESYNPUF_ID'].notna().all() and base.groupby('DESYNPUF_ID').size().eq(7).all()):
  raise ValueError('Reference anchors must have seven rows and patient IDs per beneficiary')
 arr=[]
 # Two replicates of 7 anchors, cyclic family pattern per patient keeps counts balanced
 for pid,g in base.groupby('DESYNPUF_ID',sort=True):
  g=g.sort_values('PDE_ID').reset_index(drop=True)
  for rep in range(2):
   order=rng.permutation(SLOTS)
   for k in range(7):
    row=g.iloc[k].copy()
    fam=order[k]
    # Assignment precedes feature perturbation and is not a deterministic function of any feature.
    y=0 if fam in ['REFERENCE','BENIGN_MIMIC'] else int(rng.uniform()<0.48)
    row['simulated_latent_label']=y
    row['stress_family']=fam
    row['stress_environment']=env
    row['snapshot_replica']=rep
    row['anchor_pde_id']=str(row['PDE_ID'])
    # Covariates have intentionally overlapping class-conditional distributions.
    if env=='development':
     base_mu={0:0.42,1:1.25}[y]
     scale=0.80
     mimic_boost=0.42
    elif env=='shifted':
     base_mu={0:0.70,1:1.05}[y]
     scale=0.97
     mimic_boost=0.35
    else: raise ValueError(env)
    latent=float(rng.normal(base_mu,scale))
    if fam=='BENIGN_MIMIC': latent+=mimic_boost
    if fam=='REFERENCE': latent-=0.40
    strengths=np.maximum(0, np.asarray(WEIGHTS[fam])*max(0,latent) + rng.normal(0,0.31,5))
    # Cross-family mixing; accidental benign mimics and weak positives occur naturally.
    if rng.uniform()<0.20: strengths += rng.uniform(0.05,0.38,5)
    timing, intensity, expansion, prescriber, pharmacy=strengths
    jitter = 0.065 if env=='development' else 0.095
    refill=float(np.clip(1-0.21*timing+rng.normal(0,jitter),0.48,1.20))
    escal=float(np.clip(1+0.21*intensity+rng.normal(0,0.07 if env=='development' else 0.10),0.78,1.80))
    n_drug=int(np.clip(rng.poisson(0.24+0.77*expansion),0,5))
    n_pres=int(np.clip(1+rng.poisson(0.16+0.68*prescriber),1,6))
    n_pharm=int(np.clip(1+rng.poisson(0.16+0.68*pharmacy),1,6))
    ds=float(row['DAYS_SUPLY_NUM']) if pd.notna(row['DAYS_SUPLY_NUM']) else 30.
    ds=max(1.,ds)
    gap=max(0.,ds*refill+rng.normal(0,2.5))
    early=max(0.,ds-gap)
    overlap=max(0.,early*(1+rng.integers(0,3)))
    old_qpd=float(row['qty_per_day']) if pd.notna(row['qty_per_day']) else 1.
    old_qpd=max(0.1,old_qpd)
    qpd=old_qpd*escal
    row['inter_event_gap_days']=gap
    row['QTY_DSPNSD_NUM']=qpd*ds
    row['qty_per_day']=qpd
    row['refill_ratio']=refill
    row['days_early']=early
    row['supply_overlap_days']=overlap
    row['repeated_early_refill_count']=int(rng.binomial(2,min(0.9, max(0,(1-refill)*2.7))))
    row['same_drug_fills_30d']=max(1,int(row['same_drug_fills_30d']) if pd.notna(row['same_drug_fills_30d']) else 1)
    row['intensity_escalation_ratio']=escal
    row['drug_count_delta']=n_drug
    row['distinct_drugs_30d']=max(1,int(row['distinct_drugs_30d'])+n_drug)
    row['distinct_prescribers_30d']=n_pres
    row['distinct_pharmacies_30d']=n_pharm
    row['prescriber_switch_flag']=int(n_pres>=2)
    row['pharmacy_switch_flag']=int(n_pharm>=2)
    row['inter_event_gap_drift_ratio']=gap/max(1.,float(row['baseline_inter_event_gap_median']) if pd.notna(row['baseline_inter_event_gap_median']) else 7.)
    row['qty_day_drift_ratio']=qpd/max(.1,float(row['baseline_qty_day_median']) if pd.notna(row['baseline_qty_day_median']) else 1.)
    # Recompute explicit rules from observed feature values only, not scenario/label.
    triggers=[refill<.78,early>=8,escal>1.28,n_drug>=2,n_pres>=3,n_pharm>=3,overlap>15]
    row['rule_count']=int(sum(triggers))
    row['rule_alert']=int((sum(triggers)>=2) or (refill<0.69))
    arr.append(row)
 return pd.DataFrame(arr).reset_index(drop=True)


def anomaly_scores(df,bundle):
 features=bundle['features']; z=df[features].replace([np.inf,-np.inf],np.nan).copy()
 missing=z.isna().astype(np.float32)
 for f in features: z[f]=z[f].fillna(bundle['medians'][f])
 mat=np.hstack([z.to_numpy(np.float32),missing.to_numpy(np.float32)])
 X=bundle['scaler'].transform(mat)
 iso=-bundle['iso'].score_samples(X)
 oc=-bundle['oc'].decision_function(X).ravel()
 ae=np.empty(len(X))
 for i in range(0,len(X),2500):
  pred=bundle['ae'].predict(X[i:i+2500]);ae[i:i+2500]=np.mean((X[i:i+2500]-pred)**2,axis=1)
 res=df.copy()
 for name,arr in [('IsolationForest',iso),('OneClassSVM',oc),('Autoencoder',ae)]:
  res[name+'_score']=arr
  res[name+'_alert']=(arr>=bundle['thresholds'][name]).astype('int8')
 count=sum(res[n+'_alert'] for n in ['IsolationForest','OneClassSVM','Autoencoder'])
 res['PatientAnomaly_any_alert']=(count>=1).astype('int8')
 res['PatientAnomaly_2of3_alert']=(count>=2).astype('int8')
 res['anomaly_votes']=count.astype('int8')
 return res


def models(seed=436,quick=False):
 rf=make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=100 if quick else 150,max_depth=9,min_samples_leaf=5,max_features='sqrt',random_state=seed,n_jobs=2))
 xgb=make_pipeline(SimpleImputer(strategy='median'),XGBClassifier(n_estimators=110 if quick else 160,max_depth=3,learning_rate=.055,subsample=.82,colsample_bytree=.83,min_child_weight=5,reg_lambda=5,objective='binary:logistic',eval_metric='logloss',random_state=seed,n_jobs=2,tree_method='hist'))
 tree=make_pipeline(SimpleImputer(strategy='median'),DecisionTreeClassifier(max_depth=5,min_samples_leaf=20,random_state=seed))
 return {'Decision tree':tree,'Random Forest':rf,'XGBoost':xgb}


def stacked_fit(train,features,seed=436,quick=False,folds=4):
 """All level-1 training predictions are genuinely out-of-fold by patient."""
 group=train['DESYNPUF_ID'].to_numpy(); X=train[features];y=train.simulated_latent_label.to_numpy()
 oof=np.full((len(train),2),np.nan)
 gkf=GroupKFold(n_splits=folds)
 for fold,(itr,iva) in enumerate(gkf.split(X,y,group)):
  for col,model_name in enumerate(['Random Forest','XGBoost']):
   m=models(seed+fold,quick=quick)[model_name]
   m.fit(X.iloc[itr],y[itr]);oof[iva,col]=m.predict_proba(X.iloc[iva])[:,1]
 assert np.isfinite(oof).all()
 meta=train[[c for c in META if c in train.columns]].copy()
 meta['RF_probability']=oof[:,0];meta['XGB_probability']=oof[:,1]
 stack=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=0.6,max_iter=2000,random_state=seed))
 stack.fit(meta[META],y)
 return stack,oof


def stack_apply(df,fitted,stack,features):
 meta=df[[c for c in META if c in df.columns]].copy()
 meta['RF_probability']=fitted['Random Forest'].predict_proba(df[features])[:,1]
 meta['XGB_probability']=fitted['XGBoost'].predict_proba(df[features])[:,1]
 return stack.predict_proba(meta[META])[:,1],meta


def fit_systems(train,validation,test,features,seed=436,quick=False,folds=4):
 stack,oof=stacked_fit(train,features,seed,quick,folds)
 fitted=models(seed,quick)
 for name,m in fitted.items():m.fit(train[features],train.simulated_latent_label)
 base={}
 for split,d in [('validation',validation),('test',test)]:
  pred={name:m.predict_proba(d[features])[:,1] for name,m in fitted.items()}
  pred['OOF hybrid'],_=stack_apply(d,fitted,stack,features)
  pred['Rules']=d['rule_alert'].to_numpy().astype(float)
  pred['Frozen anomaly votes']=d['anomaly_votes'].to_numpy().astype(float)
  base[split]=pred
 return fitted,stack,oof,base


def platt_fit(p,y):
 pp=np.clip(np.asarray(p),1e-5,1-1e-5);X=logit(pp).reshape(-1,1)
 calibrator=LogisticRegression(C=3.,max_iter=1500,random_state=RANDOM_SEED)
 calibrator.fit(X,np.asarray(y));return calibrator


def platt_apply(cal,p):
 pp=np.clip(np.asarray(p),1e-5,1-1e-5)
 return cal.predict_proba(logit(pp).reshape(-1,1))[:,1]


def quantile_control_budget(pval,yval,budget=.05):
 neg=np.asarray(pval)[np.asarray(yval)==0]
 allowed=int(np.floor(len(neg)*budget))
 if allowed==len(neg): return 0.
 indexed=np.sort(neg)
 # threshold just above the last disallowed score; controls tied with that value
 # will be excluded, so realized budget is <= requested budget.
 th=float(np.nextafter(indexed[-(allowed+1)],np.inf))
 return th


def calc_metrics(y,p,thr):
 y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
 pred=(p>=thr).astype(int)
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return dict(n=int(len(y)),positive=int(y.sum()),accuracy=float((pred==y).mean()),precision=float(tp/(tp+fp)) if tp+fp else 0.,recall=float(tp/(tp+fn)) if tp+fn else 0.,specificity=float(tn/(tn+fp)) if tn+fp else 0.,f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,auroc=float(roc_auc_score(y,p)) if y.min()!=y.max() else np.nan,auprc=float(average_precision_score(y,p)) if y.min()!=y.max() else np.nan,brier=float(brier_score_loss(y,np.clip(p,0,1))) if p.min()>=0 and p.max()<=1 else np.nan,false_alert_rate=float(fp/(fp+tn)) if tn+fp else np.nan,TP=int(tp),FP=int(fp),TN=int(tn),FN=int(fn))


def reliability(y,p,nbins=10):
 pp=np.asarray(p);yy=np.asarray(y)
 edges=np.linspace(0,1,nbins+1); rows=[]
 for i in range(nbins):
  mask=(pp>=edges[i]) & (pp<=edges[i+1] if i==nbins-1 else pp<edges[i+1])
  if mask.sum():rows.append(dict(bin=i+1,n=int(mask.sum()),mean_pred=float(pp[mask].mean()),observed_positive_rate=float(yy[mask].mean())))
 return pd.DataFrame(rows)


def savefig(path):
 plt.tight_layout();plt.savefig(path,dpi=175,bbox_inches='tight');plt.close()


def run(args):
 src=Path(args.source);out=Path(args.output);(out/'results').mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
 start=time.time();rng=np.random.default_rng(RANDOM_SEED)
 archive={s:pd.read_csv(src/f'MedPulse_Experiment4_{s}.csv') for s in ['Train','Validation','Test']}
 # Confirm original corrected deterministic baseline exactly, including 5-feature rule
 original_rows=[]
 tr=archive['Train']; labels=corrected_label(tr)
 decision=DecisionTreeClassifier(max_depth=5,random_state=RANDOM_SEED).fit(tr[BASE_FIVE],labels)
 for split,d in archive.items():
  original_rows.append(dict(split=split,**calc_metrics(corrected_label(d),decision.predict_proba(d[BASE_FIVE])[:,1],.5)))
 pd.DataFrame(original_rows).to_csv(out/'results'/'audit_original_deterministic_baseline.csv',index=False)
 # Synthetic anchor selection 600/200/200 independent patients
 orig_ids=[set(df[df.scenario_type=='REFERENCE'].DESYNPUF_ID.dropna().astype(str)) for df in archive.values()]
 assert all(orig_ids[i].isdisjoint(orig_ids[j]) for i in range(3) for j in range(i+1,3))
 # Generate development and two independently seeded test environments.
 data={}
 for split,seed in [('Train',10101),('Validation',20202),('Test',30303)]:
  data[split]=build_counterfactual_stress(archive[split], 'development',seed)
 data['TestShifted']=build_counterfactual_stress(archive['Test'],'shifted',40404)
 exp2=joblib.load(src/'MedPulse_Experiment2_ModelBundle.joblib')
 for name in data:
  data[name]=anomaly_scores(data[name],exp2)
  data[name].to_csv(out/'results'/f'stress_{name.lower()}_cohort.csv',index=False)
  print(f'Generated {name}: {len(data[name])} rows, {data[name].DESYNPUF_ID.nunique()} patients, positive={data[name].simulated_latent_label.mean():.3f}',flush=True)
 # Inspect label-feature overlap; show conditional distributions.
 overlap=[]
 for spl in ['Train','Test','TestShifted']:
  d=data[spl]
  for feat in BASE_FIVE:
   for y in [0,1]:
    v=d.loc[d.simulated_latent_label==y,feat]
    overlap.append(dict(split=spl,feature=feat,latent_label=y,n=len(v),mean=float(v.mean()),median=float(v.median()),q10=float(v.quantile(.1)),q90=float(v.quantile(.9))))
 pd.DataFrame(overlap).to_csv(out/'results'/'stress_feature_overlap.csv',index=False)
 # A checksum-like baseline to show the new benchmark is not deterministic.
 features=list(joblib.load(src/'MedPulse_Experiment4_Corrected_ModelBundle.joblib')['features'])
 assert len(features)==22
 # PRIMARY MODELS
 print('Training OOF hybrid and baselines...',flush=True)
 fitted,stack,oof,preds=fit_systems(data['Train'],data['Validation'],data['Test'],features,quick=args.quick,folds=4)
 primary_meta=[]
 for j,nm in enumerate(['RF_probability','XGB_probability']):
  primary_meta.append(dict(meta_feature=nm,train_oof_nan=int(np.isnan(oof[:,j]).sum()),train_oof_mean=float(oof[:,j].mean())))
 pd.DataFrame(primary_meta).to_csv(out/'results'/'oof_audit.csv',index=False)
 # out-of-generator shift prediction from same fit
 shifted_preds={name:m.predict_proba(data['TestShifted'][features])[:,1] for name,m in fitted.items()}
 shifted_preds['OOF hybrid'],_=stack_apply(data['TestShifted'],fitted,stack,features)
 shifted_preds['Rules']=data['TestShifted'].rule_alert.to_numpy().astype(float)
 shifted_preds['Frozen anomaly votes']=data['TestShifted'].anomaly_votes.to_numpy().astype(float)
 preds['shifted']=shifted_preds
 # Training-only re-fit; calibration uses held-out validation (no test information).
 systems=list(preds['validation'])
 calibrators={}
 for system in systems:
  if system not in ['Rules','Frozen anomaly votes']:
   calibrators[system]=platt_fit(preds['validation'][system],data['Validation'].simulated_latent_label)
 rows=[]
 thresholds={}
 cal_table=[]
 for sysname in systems:
  v_raw=preds['validation'][sysname]
  vprob=platt_apply(calibrators[sysname],v_raw) if sysname in calibrators else v_raw
  thr=.5 if sysname=='Rules' else quantile_control_budget(vprob,data['Validation'].simulated_latent_label,.05)
  thresholds[sysname]=thr
  for spl,tag in [('test','in_distribution'),('shifted','parameter_shift')]:
   d=data['Test'] if spl=='test' else data['TestShifted']
   p_raw=preds[spl][sysname]
   p=platt_apply(calibrators[sysname],p_raw) if sysname in calibrators else p_raw
   stats=calc_metrics(d.simulated_latent_label,p,thr)
   rows.append(dict(study='new_stochastic_overlap',environment=tag,system=sysname,threshold=float(thr),**stats))
   if sysname in calibrators:
    cal_table.append(dict(environment=tag,system=sysname,brier_raw=brier_score_loss(d.simulated_latent_label,p_raw),brier_platt=brier_score_loss(d.simulated_latent_label,p),auroc_raw=roc_auc_score(d.simulated_latent_label,p_raw),auroc_platt=roc_auc_score(d.simulated_latent_label,p)))
    if spl=='test':reliability(d.simulated_latent_label,p).to_csv(out/'results'/f'calibration_{sysname.replace(" ","_")}.csv',index=False)
 score_df=pd.DataFrame(rows)
 score_df.to_csv(out/'results'/'primary_and_shifted_model_comparison.csv',index=False)
 pd.DataFrame(cal_table).to_csv(out/'results'/'platt_calibration_audit.csv',index=False)
 # Save in-distribution predictions to support independent review.
 saved=data['Test'][['DESYNPUF_ID','anchor_pde_id','stress_family','simulated_latent_label']].copy()
 for sysname in systems:
  raw=preds['test'][sysname]
  saved[sysname.replace(' ','_')+'_score']=platt_apply(calibrators[sysname],raw) if sysname in calibrators else raw
 saved.to_csv(out/'results'/'heldout_test_predictions.csv',index=False)
 # Held-out patient cluster bootstrap (rebuild model fixed, selection fixed)
 keys=data['Test']['DESYNPUF_ID'].astype(str).to_numpy();unique=np.unique(keys)
 id_idxs={i:np.flatnonzero(keys==i) for i in unique}
 bdata=[]
 for sysname in ['Decision tree','XGBoost','OOF hybrid']:
  raw=preds['test'][sysname];p=platt_apply(calibrators[sysname],raw)
  y=data['Test'].simulated_latent_label.to_numpy(); thr=thresholds[sysname]
  rand=np.random.default_rng(5583)
  for itr in range(1000):
   chosen=rand.choice(unique,size=len(unique),replace=True)
   ii=np.concatenate([id_idxs[i] for i in chosen])
   st=calc_metrics(y[ii],p[ii],thr)
   bdata.append(dict(system=sysname,bootstrap_iter=itr,**{k:st[k] for k in ['accuracy','precision','recall','specificity','f1','auroc','auprc','false_alert_rate']}))
 bootstrap=pd.DataFrame(bdata)
 ci=[]
 for sysname,g in bootstrap.groupby('system'):
  for metric in ['accuracy','precision','recall','specificity','f1','auroc','auprc','false_alert_rate']:
   v=g[metric].dropna().to_numpy()
   ci.append(dict(system=sysname,metric=metric,bootstrap_ci_lower=float(np.quantile(v,.025)),bootstrap_ci_upper=float(np.quantile(v,.975))))
 pd.DataFrame(ci).to_csv(out/'results'/'patient_cluster_bootstrap_ci.csv',index=False)
 # Leave-one-family-out (LOFO) unseen mechanism testing: remove ALL rows of family
 # from train + validation, then evaluate only the unseen-family positives and
 # controls held out from development. Patient disjointness persists.
 if not args.skip_lofo:
  print('Running leave-one-scenario-family-out generalization...',flush=True)
  lofo=[]
  for fam_i,fam in enumerate(FAMILIES):
   tr=data['Train'][data['Train'].stress_family!=fam].copy().reset_index(drop=True)
   va=data['Validation'][data['Validation'].stress_family!=fam].copy().reset_index(drop=True)
   # The evaluation controls are REFERENCE and BENIGN_MIMIC only: no hidden-family
   # negative rows in calibration or training. Unknown-positive rows are fam positive.
   testfam=data['Test'][(data['Test'].stress_family==fam)&(data['Test'].simulated_latent_label==1)]
   neg=data['Test'][data['Test'].stress_family.isin(['REFERENCE','BENIGN_MIMIC'])]
   tt=pd.concat([testfam,neg],ignore_index=True)
   assert len(testfam)>0
   fits,ss,oo,pr=fit_systems(tr,va,tt,features,seed=RANDOM_SEED+fam_i+1,quick=True,folds=3)
   for system in ['Decision tree','Random Forest','XGBoost','OOF hybrid','Frozen anomaly votes','Rules']:
    pva=pr['validation'][system]
    pte=pr['test'][system]
    if system not in ['Frozen anomaly votes','Rules']:
     cal=platt_fit(pva,va.simulated_latent_label)
     pva=platt_apply(cal,pva);pte=platt_apply(cal,pte)
    threshold=.5 if system=='Rules' else quantile_control_budget(pva,va.simulated_latent_label,.05)
    result=calc_metrics(tt.simulated_latent_label,pte,threshold)
    lofo.append(dict(withheld_family=fam,system=system,training_patients=int(tr.DESYNPUF_ID.nunique()),training_rows=len(tr),test_unseen_positives=int(len(testfam)),test_controls=int(len(neg)),threshold=float(threshold),**result))
   print('  ',fam,'positive=',len(testfam),flush=True)
  lofo_df=pd.DataFrame(lofo)
  lofo_df.to_csv(out/'results'/'leave_one_family_out.csv',index=False)
 else:
  lofo_df=pd.DataFrame()
 # Unsupervised contribution at fixed threshold; ablate stacked inputs (NOT retraining, caution)
 # To be fair, refit hybrid stack with OOF meta, held-out base model probabilities unchanged.
 meta_tr=data['Train'][[c for c in META if c in data['Train'].columns]].copy();meta_tr['RF_probability']=oof[:,0];meta_tr['XGB_probability']=oof[:,1]
 if not args.skip_lofo:
  ablation=[]
  subsets={
   'OOF hybrid (all)':META,
   'OOF hybrid without anomaly':['RF_probability','XGB_probability','rule_count','rule_alert'],
   'OOF hybrid without rules':['RF_probability','XGB_probability','IsolationForest_score','OneClassSVM_score','Autoencoder_score','PatientAnomaly_any_alert','PatientAnomaly_2of3_alert'],
   'OOF supervised probabilities only':['RF_probability','XGB_probability'],
   'OOF anomaly and rules only':['IsolationForest_score','OneClassSVM_score','Autoencoder_score','PatientAnomaly_any_alert','PatientAnomaly_2of3_alert','rule_count','rule_alert']
  }
  vmeta=data['Validation'][[c for c in META if c in data['Validation'].columns]].copy();tmeta=data['Test'][[c for c in META if c in data['Test'].columns]].copy();
  for vname,df,split in [('v',vmeta,'validation'),('t',tmeta,'test')]:
   df['RF_probability']=preds[split]['Random Forest'];df['XGB_probability']=preds[split]['XGBoost']
  for name,cols in subsets.items():
   mm=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=2000,random_state=RANDOM_SEED,C=.6))
   mm.fit(meta_tr[cols],data['Train'].simulated_latent_label)
   ppv=mm.predict_proba(vmeta[cols])[:,1];ppt=mm.predict_proba(tmeta[cols])[:,1]
   cal=platt_fit(ppv,data['Validation'].simulated_latent_label)
   pcv=platt_apply(cal,ppv);pct=platt_apply(cal,ppt)
   thr=quantile_control_budget(pcv,data['Validation'].simulated_latent_label,.05)
   ablation.append(dict(variant=name,**calc_metrics(data['Test'].simulated_latent_label,pct,thr)))
  pd.DataFrame(ablation).to_csv(out/'results'/'oof_stack_retrained_ablation.csv',index=False)
 # FIGURES
 plot=score_df.pivot(index='system',columns='environment',values='auroc')
 fig,ax=plt.subplots(figsize=(9,4.6));order=['Rules','Frozen anomaly votes','Decision tree','Random Forest','XGBoost','OOF hybrid']
 plot=plot.reindex(order)
 x=np.arange(len(plot));ax.bar(x-.19,plot['in_distribution'],.38,label='In distribution');ax.bar(x+.19,plot['parameter_shift'],.38,label='Shifted generator')
 ax.set_xticks(x);ax.set_xticklabels(order,rotation=25,ha='right');ax.set_ylim(0,1);ax.set_ylabel('AUROC');ax.set_title('Revised stochastic stress test: discrimination and shift');ax.legend();savefig(out/'figures'/'Figure1_Stress_AUROC.png')
 fig,ax=plt.subplots(figsize=(8,4.6)); pos=data['Test'].loc[data['Test'].simulated_latent_label==1,'refill_ratio'];neg=data['Test'].loc[data['Test'].simulated_latent_label==0,'refill_ratio'];ax.hist(neg,bins=25,density=True,alpha=.55,label='Latent negative');ax.hist(pos,bins=25,density=True,alpha=.55,label='Latent positive');ax.set_xlabel('Refill ratio (synthetic feature)');ax.set_ylabel('Density');ax.set_title('Overlapping refill-ratio distributions: not a deterministic label');ax.legend();savefig(out/'figures'/'Figure2_Overlapping_Refill_Ratios.png')
 if not lofo_df.empty:
  df=lofo_df.pivot(index='withheld_family',columns='system',values='recall').reindex(FAMILIES)
  fig,ax=plt.subplots(figsize=(9.6,4.6));
  for system in ['Frozen anomaly votes','Decision tree','XGBoost','OOF hybrid']:
   ax.plot(np.arange(len(df)),df[system],marker='o',label=system)
  ax.set_xticks(np.arange(len(df)));ax.set_xticklabels(FAMILIES,rotation=20,ha='right');ax.set_ylabel('Recall on unseen-family positives');ax.set_ylim(0,.18);ax.set_title('Unseen-family sensitivity (0–18%; fixed validation-control budget)');ax.legend();savefig(out/'figures'/'Figure3_Unseen_Family_Recall.png')
  abd=pd.read_csv(out/'results'/'oof_stack_retrained_ablation.csv')
  fig,ax=plt.subplots(figsize=(9,4.4));ax.barh(abd.variant,abd.f1);ax.invert_yaxis();ax.set_xlabel('F1 score');ax.set_xlim(0,1);ax.set_title('Leakage-resistant OOF stacking: retrained feature-group ablation');savefig(out/'figures'/'Figure4_OOF_Ablation.png')
 fig,ax=plt.subplots(figsize=(6.3,5));
 for sysname in ['Decision tree','XGBoost','OOF hybrid']:
  v=platt_apply(calibrators[sysname],preds['test'][sysname]); rr=reliability(data['Test'].simulated_latent_label,v)
  ax.plot(rr.mean_pred,rr.observed_positive_rate,'o-',label=sysname)
 ax.plot([0,1],[0,1],'k--',linewidth=1,label='Ideal');ax.set_xlabel('Mean predicted probability');ax.set_ylabel('Observed latent-positive frequency');ax.set_title('Calibration diagnostic on held-out synthetic snapshots');ax.legend();savefig(out/'figures'/'Figure5_Reliability.png')
 # machine-readable metadata + validation boundaries
 metadata={
  'seed':RANDOM_SEED,'cohort_source':'CMS DE-SynPUF reference rows from archived Experiment 4','data_origin':'Synthetic CMS data; new counterfactual feature snapshots and latent labels',
  'patient_split':{'train':600,'validation':200,'test':200},'reference_anchors_per_patient':7,'replicas':2,
  'new_primary_generator':'stochastic overlapping latent-positive and benign-feature mimic perturbations',
  'new_shift_generator':'weaker latent signal, stronger negatives, larger noise',
  'feature_count':len(features),'train_group_kfold_splits':4,'lofo_group_kfold_splits':3,
  'calibration':'sigmoid Platt logistic calibration fit on validation only','threshold':'largest validation-control score boundary maintaining <=5% control alerts',
  'scenarios_withheld_for_LOFO':FAMILIES, 'bootstrap_resamples':1000,
  'no_clinical_ground_truth':True,'no_external_clinical_validation':True,
  'stacking_training_prediction_method':'patient-group out-of-fold; no in-sample RF/XGB probabilities used to train meta model',
  'features':features,'negative_mimics':'BENIGN_MIMIC and negative assignments from all mechanism families',
  'summary_caveat':'Self-generated feature-level snapshots, not medically adjudicated misuse or coherent replayed clinical trajectories',
  'experiment_duration_seconds':round(time.time()-start,2),
 }
 (out/'results'/'experiment_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
 joblib.dump(dict(models=fitted,stack=stack,calibrators=calibrators,thresholds=thresholds,features=features,meta_features=META,experimental_only=True),out/'results'/'revised_stress_model_bundle.joblib',compress=3)
 print('\n--- Primary/shifted model comparison ---\n',score_df[['environment','system','accuracy','precision','recall','specificity','f1','auroc','auprc','brier','FP','FN']].to_string(index=False),flush=True)
 if not lofo_df.empty:
  print('\n--- LOFO ---\n',lofo_df[['withheld_family','system','recall','specificity','auroc','auprc']].to_string(index=False),flush=True)
 print('elapsed seconds=',time.time()-start,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--source',default='/mnt/data/medpulse_revision/source');ap.add_argument('--output',default='/mnt/data/MedPulse_Revised_Study');ap.add_argument('--quick',action='store_true');ap.add_argument('--skip-lofo',action='store_true'); args=ap.parse_args();run(args)
