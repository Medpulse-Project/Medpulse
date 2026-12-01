"""Supplemental, pre-specified synthetic Monte Carlo and continuous anomaly-score audit.
Does not retrain or tune on held-out data. Uses the stored OOF-trained stack.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd,joblib
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from medpulse_revision_experiments import (build_counterfactual_stress,anomaly_scores,stack_apply,platt_apply,calc_metrics,quantile_control_budget,FAMILIES,META)

root=Path(__file__).resolve().parents[1];src=root/'source';res=root/'results'
original=pd.read_csv(src/'MedPulse_Experiment4_Test.csv')
train=pd.read_csv(res/'stress_train_cohort.csv'); val=pd.read_csv(res/'stress_validation_cohort.csv'); test=pd.read_csv(res/'stress_test_cohort.csv');shift=pd.read_csv(res/'stress_testshifted_cohort.csv')
exp2=joblib.load(src/'MedPulse_Experiment2_ModelBundle.joblib')
bundle=joblib.load(res/'revised_stress_model_bundle.joblib')
features=bundle['features']; fitted=bundle['models'];stack=bundle['stack'];cal=bundle['calibrators'];thresholds=bundle['thresholds']
cs=['IsolationForest_score','OneClassSVM_score','Autoencoder_score']
ref=train[train.stress_family=='REFERENCE']
center=ref[cs].median().to_numpy()
scale=(ref[cs].quantile(.75)-ref[cs].quantile(.25)).to_numpy();scale=np.maximum(scale,1e-5)

def continuous_score(df):
 z=np.clip((df[cs].to_numpy()-center)/scale,-6,6)
 return expit(z.mean(axis=1))

rows=[]
for split,d in [('test',test),('shifted',shift)]:
 score=continuous_score(d)
 vs=continuous_score(val)
 thr=quantile_control_budget(vs,val.simulated_latent_label,.05)
 rows.append(dict(environment=split,system='Frozen anomaly continuous (untrained fusion)',threshold=thr,**calc_metrics(d.simulated_latent_label,score,thr)))
 rows.append(dict(environment=split,system='Frozen anomaly any (original)',threshold=1.,**calc_metrics(d.simulated_latent_label,d.anomaly_votes.to_numpy(),1.)))
pd.DataFrame(rows).to_csv(res/'anomaly_continuous_vs_votes.csv',index=False)

# In each leave-one-family-out comparison the anomaly combiner is unchanged;
# validation thresholds exclude that family, respecting the holdout.
lofo=[]
for fam in FAMILIES:
 v=val[val.stress_family!=fam]
 tt=pd.concat([test[(test.stress_family==fam)&(test.simulated_latent_label==1)],test[test.stress_family.isin(['REFERENCE','BENIGN_MIMIC'])]],ignore_index=True)
 ppv=continuous_score(v);ppt=continuous_score(tt)
 thr=quantile_control_budget(ppv,v.simulated_latent_label,.05)
 lofo.append(dict(withheld_family=fam,system='Frozen anomaly continuous',threshold=thr,**calc_metrics(tt.simulated_latent_label,ppt,thr)))
pd.DataFrame(lofo).to_csv(res/'leave_one_family_out_continuous_anomaly.csv',index=False)

# Independent generator draws using *fixed* fitted models/calibration & validation thresholds.
# This measures randomness in synthetic evaluation, not independent patient cohorts.
reps=[]
for environment,seeds in [('development',[50505,60606,70707]),('shifted',[80808,90909,100010])]:
 for replicate,seed in enumerate(seeds,1):
  d=anomaly_scores(build_counterfactual_stress(original,environment,seed),exp2)
  for system in ['Decision tree','XGBoost','OOF hybrid']:
   if system=='OOF hybrid': raw,_=stack_apply(d,fitted,stack,features)
   else:raw=fitted[system].predict_proba(d[features])[:,1]
   prob=platt_apply(cal[system],raw)
   result=calc_metrics(d.simulated_latent_label,prob,thresholds[system])
   reps.append(dict(generator_environment=environment,replicate=replicate,seed=seed,system=system,threshold=thresholds[system],**result))
  print(environment,replicate,'complete',flush=True)
pd.DataFrame(reps).to_csv(res/'independent_generator_replication.csv',index=False)
print('\nANOMALY:\n',pd.DataFrame(rows)[['environment','system','recall','specificity','auroc','auprc','false_alert_rate']].to_string(index=False))
print('\nLOFO ANOMALY:\n',pd.DataFrame(lofo)[['withheld_family','recall','specificity','auroc','auprc']].to_string(index=False))
print('\nMC REPLICATE SUMMARY:\n',pd.DataFrame(reps).groupby(['generator_environment','system'])[['auroc','f1','recall','specificity']].agg(['mean','min','max']).to_string())
