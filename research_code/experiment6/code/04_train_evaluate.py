"""Experiment 6 model evaluation on event-level generated longitudinal trajectories.

Split: 600 train patients; validation 200 disjoint patients subdivided into
100 calibration / 100 threshold policy; 200 held-out test patients.
The original CMS synthetic data have no clinical misuse outcomes; labels reflect
pre-draw simulator assignments only. No test patients are used for training.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import sys,json,joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,f1_score,brier_score_loss,confusion_matrix
from scipy.special import expit,logit
from importlib.util import spec_from_file_location,module_from_spec

ROOT=Path(__file__).resolve().parents[1]
spec=spec_from_file_location('traj',Path(__file__).parent/'02_trajectory_generator.py')
traj=module_from_spec(spec);sys.modules[spec.name]=traj;spec.loader.exec_module(traj)
OUT=ROOT/'results'
SEED=20261018


def models():
    return {
     'tree': make_pipeline(SimpleImputer(strategy='median'),DecisionTreeClassifier(max_depth=4,min_samples_leaf=35,random_state=SEED)),
     'RF': make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=130,max_depth=8,min_samples_leaf=6,n_jobs=2,random_state=SEED)),
     'XGB': make_pipeline(SimpleImputer(strategy='median'),__import__('xgboost').XGBClassifier(n_estimators=180,max_depth=3,learning_rate=0.055,subsample=0.85,colsample_bytree=0.85,min_child_weight=5,reg_lambda=3,n_jobs=2,tree_method='hist',eval_metric='logloss',random_state=SEED)),
     'XGB_snapshot': make_pipeline(SimpleImputer(strategy='median'),__import__('xgboost').XGBClassifier(n_estimators=180,max_depth=3,learning_rate=0.055,subsample=0.85,colsample_bytree=0.85,min_child_weight=5,reg_lambda=3,n_jobs=2,tree_method='hist',eval_metric='logloss',random_state=SEED)),
    }


def model_proba(model,df,features):
    return model.predict_proba(df[features])[:,1]


def rules(df):
    a=(df['last_refill_ratio'].to_numpy() < 0.85).astype(int)
    b=(df['early_refills_last3'].to_numpy() >= 2).astype(int)
    c=(df['qty_per_day_change'].to_numpy() > 1.24).astype(int)
    d=(df['new_drugs_last60'].to_numpy() >= 3).astype(int)
    return (a+b+c+d).astype(float)


from model_types import FrozenReferenceDetectors


def split_val_patients(df):
    ids=sorted(set(df[df.split=='validation'].patient_id))
    assert len(ids)==200
    r=np.random.default_rng(SEED)
    r.shuffle(ids)
    return set(ids[:100]),set(ids[100:])


def cross_fit_predict(train,base_models,feature_sets,folds=4):
    groups=train.patient_id.to_numpy();y=train.latent_label.to_numpy()
    gkf=GroupKFold(n_splits=folds)
    predictions={k:np.full(len(train),np.nan) for k in base_models}
    fold_info=[]
    for k,(tr,held) in enumerate(gkf.split(train,y,groups)):
        assert set(groups[tr]).isdisjoint(set(groups[held]))
        for name in base_models:
            clf=clone(base_models[name])
            clf.fit(train.iloc[tr][feature_sets[name]],y[tr])
            predictions[name][held]=model_proba(clf,train.iloc[held],feature_sets[name])
        fold_info.append({'fold':k+1,'train_patients':len(set(groups[tr])),'oof_patients':len(set(groups[held])),'train_records':len(tr),'oof_records':len(held),'overlapping_patient_count':0})
    for p in predictions.values():assert np.isfinite(p).all()
    return predictions,pd.DataFrame(fold_info)


def get_meta(df,pred,detector):
    a=detector.transform(df)
    m=pd.DataFrame({
       'RF_p':pred['RF'],
       'XGB_p':pred['XGB'],
       'IF_score':a['isolation_score'].to_numpy(),
       'MD_score':a['mahalanobis_distance'].to_numpy(),
       'Zscore':a['robust_max_z'].to_numpy(),
       'rule_count':rules(df),
    })
    assert np.isfinite(m).all().all()
    return m


def fit_sigmoid(raw_p,y):
    p=np.clip(raw_p,1e-5,1-1e-5)
    calibrator=LogisticRegression(solver='lbfgs',max_iter=1000,random_state=SEED)
    calibrator.fit(logit(p).reshape(-1,1),y)
    return calibrator


def calibrate(cal,p):
    return cal.predict_proba(logit(np.clip(p,1e-5,1-1e-5)).reshape(-1,1))[:,1]


def control_budget_threshold(p,y,budget=0.05):
    neg=np.sort(p[y==0]); n=len(neg); allow=int(np.floor(budget*n))
    if allow==0:thr=np.nextafter(float(neg[-1]),np.inf)
    else:
        # Strictly above rank n_allow+1 allows at most n_allow negatives.
        thr=np.nextafter(float(neg[-(allow+1)]),np.inf)
    assert np.mean(neg>=thr)<=budget+1e-12
    return thr


def metrics(df,p,threshold,name,regime='base',policy='5pct-control'):
    y=df.latent_label.to_numpy(dtype=int); pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'model':name,'regime':regime,'policy':policy,'n':len(y),'positives':int(y.sum()),'prevalence':float(y.mean()),
       'threshold':float(threshold),'AUROC':roc_auc_score(y,p),'AUPRC':average_precision_score(y,p),
       'recall':recall_score(y,pred,zero_division=0),'specificity':tn/max(tn+fp,1),
       'precision':precision_score(y,pred,zero_division=0),'F1':f1_score(y,pred,zero_division=0),
       'brier':brier_score_loss(y,p) if (np.min(p)>=0 and np.max(p)<=1) else np.nan,'FAR':fp/max(tn+fp,1),
       'TP':int(tp),'FP':int(fp),'TN':int(tn),'FN':int(fn)}


def prep():
    all_df=pd.read_csv(OUT/'episode_features_base_rep0.csv',dtype={'patient_id':str})
    train=all_df[all_df.split=='train'].copy().reset_index(drop=True)
    val=all_df[all_df.split=='validation'].copy()
    test=all_df[all_df.split=='test'].copy().reset_index(drop=True)
    calids,thids=split_val_patients(all_df)
    calib=val[val.patient_id.isin(calids)].copy().reset_index(drop=True)
    vthr=val[val.patient_id.isin(thids)].copy().reset_index(drop=True)
    assert set(train.patient_id).isdisjoint(set(val.patient_id))
    assert set(train.patient_id).isdisjoint(set(test.patient_id))
    assert set(val.patient_id).isdisjoint(set(test.patient_id))
    refs=pd.read_csv(OUT/'original_prefix_reference_features.csv',dtype={'patient_id':str})
    refs=refs[refs.split=='train'].copy().reset_index(drop=True)
    return train,calib,vthr,test,refs


def run_primary(save=True):
    train,calib,val,test,refs=prep()
    base=models()
    features={name:(traj.SNAPSHOT_FEATURES if name=='XGB_snapshot' else traj.LONGITUDINAL_FEATURES) for name in base}
    detector=FrozenReferenceDetectors().fit(refs)
    print('Cross-fitting (patient groups)...',flush=True)
    preds_oof,folds=cross_fit_predict(train,{'RF':base['RF'],'XGB':base['XGB']},features,folds=4)
    if save:folds.to_csv(OUT/'patient_group_oof_audit.csv',index=False)
    meta_train=get_meta(train,preds_oof,detector)
    stack=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1.0,max_iter=3000,random_state=SEED))
    stack.fit(meta_train,train.latent_label.to_numpy())
    print('Fitting complete-data supervised base models...',flush=True)
    fitted={}
    for name,model in base.items():
        m=clone(model);m.fit(train[features[name]],train.latent_label.to_numpy());fitted[name]=m
    def raw_predict(df):
        p={n:model_proba(model,df,features[n]) for n,model in fitted.items()}
        p['rule_score']=rules(df)
        p['hybrid']=stack.predict_proba(get_meta(df,p,detector))[:,1]
        a=detector.transform(df)
        p['IF_score']=a.isolation_score.to_numpy()
        p['MD_score']=a.mahalanobis_distance.to_numpy()
        p['Z_score']=a.robust_max_z.to_numpy()
        return p
    cal_raw=raw_predict(calib);val_raw=raw_predict(val);test_raw=raw_predict(test)
    calibrators={name:fit_sigmoid(cal_raw[name],calib.latent_label.to_numpy()) for name in ['tree','RF','XGB','XGB_snapshot','hybrid']}
    threshold={}
    result=[]
    val_scores={}; test_scores={}
    for name in ['tree','RF','XGB','XGB_snapshot','hybrid']:
        vcal=calibrate(calibrators[name],val_raw[name]);tcal=calibrate(calibrators[name],test_raw[name]);
        val_scores[name]=vcal;test_scores[name]=tcal
        thr=control_budget_threshold(vcal,val.latent_label.to_numpy())
        threshold[name]=thr
        result.append(metrics(test,tcal,thr,name))
    for name in ['IF_score','MD_score','Z_score','rule_score']:
        vs=val_raw[name]; ts=test_raw[name]
        # Anomalies/rules are non-probability ranking scores; brier is inapplicable.
        thr=control_budget_threshold(vs,val.latent_label.to_numpy())
        threshold[name]=thr
        r=metrics(test,np.clip(ts,0,1) if name=='rule_score' else ts,thr,name)
        r['AUROC']=roc_auc_score(test.latent_label,ts)
        r['AUPRC']=average_precision_score(test.latent_label,ts)
        r['brier']=np.nan
        # Use real scores rather than clipped predictions, including thresholding.
        truepred=(ts>=thr).astype(int)
        tn,fp,fn,tp=confusion_matrix(test.latent_label,truepred,labels=[0,1]).ravel()
        r.update({'TP':int(tp),'FP':int(fp),'TN':int(tn),'FN':int(fn),'recall':tp/max(tp+fn,1),'specificity':tn/max(tn+fp,1),'FAR':fp/max(tn+fp,1),'precision':tp/max(tp+fp,1),'F1':2*tp/max(2*tp+fp+fn,1)})
        result.append(r)
        test_scores[name]=ts
    # The rule baseline should also be interpreted at its predeclared binary rule: >=2 triggers.
    rr=metrics(test,np.clip(test_raw['rule_score']/4,0,1),2/4,'rules_fixed_2of4',policy='fixed')
    rr['AUROC']=roc_auc_score(test.latent_label,test_raw['rule_score'])
    rr['AUPRC']=average_precision_score(test.latent_label,test_raw['rule_score'])
    rr['brier']=np.nan
    result.append(rr)
    tab=pd.DataFrame(result)
    if save: tab.to_csv(OUT/'primary_model_comparison.csv',index=False)
    predictions=test[['patient_id','family','latent_label','episode_id']].copy()
    for name,p in test_scores.items():predictions[name+'_score']=p
    if save:predictions.to_csv(OUT/'heldout_episode_predictions.csv',index=False)
    # Inspect calibration with score distributions; sigmoid fitting uses calibration patients ONLY.
    audit=pd.DataFrame([
     {'model':name,'calibration_patients':len(set(calib.patient_id)),
      'policy_patients':len(set(val.patient_id)),
      'test_patients':len(set(test.patient_id)),
      'calibrated_validation_neg_alert_pct':100*np.mean(val_scores[name][val.latent_label==0]>=threshold[name]),
      'raw_test_brier':brier_score_loss(test.latent_label,test_raw[name]),
      'calibrated_test_brier':brier_score_loss(test.latent_label,test_scores[name]),
      'calibration_intercept':float(calibrators[name].intercept_[0]),
      'calibration_coefficient':float(calibrators[name].coef_[0,0])}
     for name in calibrators
    ])
    if save:audit.to_csv(OUT/'calibration_and_threshold_audit.csv',index=False)
    obj={'fitted':fitted,'stack':stack,'detector':detector,'calibrators':calibrators,
        'thresholds':threshold,'features':features,'seed':SEED,
        'calibration_patient_ids':set(calib.patient_id), 'policy_patient_ids':set(val.patient_id)}
    if save:joblib.dump(obj,OUT/'experiment6_model_bundle.joblib',compress=3)
    print(tab[['model','AUROC','AUPRC','recall','specificity','F1','FAR']].to_string(index=False),flush=True)
    print('Calibration/policy cohorts are patient-disjoint?',set(calib.patient_id).isdisjoint(set(val.patient_id)),flush=True)
    return obj,tab,predictions

if __name__=='__main__':run_primary()
