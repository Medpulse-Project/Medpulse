"""Sensitivity to explicitly order-dependent slope features in longitudinal XGBoost."""
from pathlib import Path
import sys,importlib.util,joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';CODE=ROOT/'code'
sys.path.insert(0,str(CODE))
spec=importlib.util.spec_from_file_location('run_primary_mod',CODE/'04_train_evaluate.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
spec2=importlib.util.spec_from_file_location('traj_mod2',CODE/'02_trajectory_generator.py')
t=importlib.util.module_from_spec(spec2);sys.modules[spec2.name]=t;spec2.loader.exec_module(t)
train,calib,valid,test,refs=m.prep()
full=joblib.load(OUT/'experiment6_model_bundle.joblib')
base_X=full['fitted']['XGB'];fs=t.LONGITUDINAL_FEATURES
config={
 'no_order_slopes':[x for x in fs if x not in ['qty_per_day_slope','ratio_slope_last3']],
 'order_slopes_plus_snapshot':t.SNAPSHOT_FEATURES+['qty_per_day_slope','ratio_slope_last3'],
}
rows=[]; preds={}
for name,cols in config.items():
 model=clone(base_X)
 model.fit(train[cols],train.latent_label.to_numpy())
 ca=m.model_proba(model,calib,cols)
 cl=m.fit_sigmoid(ca,calib.latent_label.to_numpy())
 va=m.calibrate(cl,m.model_proba(model,valid,cols))
 thr=m.control_budget_threshold(va,valid.latent_label.to_numpy())
 te=m.calibrate(cl,m.model_proba(model,test,cols))
 rows.append(m.metrics(test,te,thr,name,policy='5pct_validation_control'))
 preds[name]=te
print(pd.DataFrame(rows)[['model','AUROC','recall','specificity','F1','FAR']].to_string(index=False))
# Paired patient bootstrap direct comparison of slope-ablated vs full, same heldout patients
mainpred=pd.read_csv(OUT/'heldout_episode_predictions.csv',dtype={'patient_id':str})
assert mainpred.episode_id.eq(test.episode_id).all()
fullp=mainpred.XGB_score.to_numpy();y=test.latent_label.to_numpy()
pid=test.patient_id.to_numpy();unique=np.unique(pid)
mapidx={p:np.flatnonzero(pid==p) for p in unique}
rng=np.random.default_rng(48012)
for name,p in preds.items():
 delta=[]
 for _ in range(1250):
  chosen=rng.choice(unique,size=len(unique),replace=True)
  ix=np.concatenate([mapidx[a] for a in chosen])
  delta.append(roc_auc_score(y[ix],fullp[ix])-roc_auc_score(y[ix],p[ix]))
 rows.append({'model':'XGB_full_minus_'+name,
    'AUROC':roc_auc_score(y,fullp)-roc_auc_score(y,p),
    'ci95_lower':float(np.quantile(delta,.025)),
    'ci95_upper':float(np.quantile(delta,.975)),
    'interpretation':'paired patient bootstrap of order-feature control'})
pd.DataFrame(rows).to_csv(OUT/'temporal_order_feature_ablation.csv',index=False)
print(pd.DataFrame(rows)[['model','AUROC']].to_string(index=False))
