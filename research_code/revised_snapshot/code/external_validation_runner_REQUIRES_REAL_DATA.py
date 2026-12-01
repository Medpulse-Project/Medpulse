#!/usr/bin/env python3
"""Exploratory external evaluation ONLY; requires independent, adjudicated real cohort.

Never use the stress-trained MedPulse research models as clinical decision tools.
This code does not supply data, outcomes, authorization, or clinical validation.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np,pandas as pd,joblib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from medpulse_revision_experiments import anomaly_scores,stack_apply,platt_apply,calc_metrics


def run(input_csv:str,root:str,outfile:str):
 root=Path(root);df=pd.read_csv(input_csv)
 b=joblib.load(root/'results/revised_stress_model_bundle.joblib')
 e2=joblib.load(root/'source/MedPulse_Experiment2_ModelBundle.joblib')
 required=['patient_id','index_date','adjudicated_outcome_label','cohort_source','site_id']+list(b['features'])
 missing=[c for c in required if c not in df.columns]
 if missing:raise ValueError('Missing required columns: '+', '.join(missing))
 if len(df)<1:raise ValueError('No external records supplied. The schema-only file is intentionally empty.')
 if df['patient_id'].isna().any():raise ValueError('Missing patient IDs')
 if set(df.adjudicated_outcome_label.dropna().unique())!={0,1}:raise ValueError('Require independent binary clinical labels with both classes represented.')
 if df.adjudicated_outcome_label.isna().any():raise ValueError('Missing adjudicated outcome labels')
 sources=' '.join(df.cohort_source.astype(str).str.lower().unique())
 if any(s in sources for s in ['synpuf','synthetic','simulated','benchmark','de-syn']):
  raise ValueError('This is NOT an independent real clinical cohort. Do not relabel synthetic data as external validation.')
 if df['site_id'].nunique()==0:raise ValueError('Institution/site provenance required')
 if pd.to_datetime(df.index_date,errors='coerce').isna().any():raise ValueError('Invalid index_date values')
 # No fitting or calibration is performed in this script. All scores and thresholds frozen.
 temp=df.copy();
 temp['rule_count']=(
  (temp.refill_ratio<.78).astype(int)+(temp.days_early>=8).astype(int)+
  (temp.intensity_escalation_ratio>1.28).astype(int)+(temp.drug_count_delta>=2).astype(int)+
  (temp.distinct_prescribers_30d>=3).astype(int)+(temp.distinct_pharmacies_30d>=3).astype(int)+
  (temp.supply_overlap_days>15).astype(int))
 temp['rule_alert']=((temp.rule_count>=2)|(temp.refill_ratio<.69)).astype(int)
 temp=anomaly_scores(temp,e2)
 raw,meta=stack_apply(temp,b['models'],b['stack'],b['features'])
 probs=platt_apply(b['calibrators']['OOF hybrid'],raw)
 y=df.adjudicated_outcome_label.to_numpy(int)
 thr=b['thresholds']['OOF hybrid'];m=calc_metrics(y,probs,thr)
 # Honest patient-cluster CI for the external *observations* (not adjudication uncertainty).
 ids=df.patient_id.astype(str).to_numpy(); uniq=np.unique(ids);idx={i:np.flatnonzero(ids==i) for i in uniq};rng=np.random.default_rng(20261017)
 draws=[]
 for i in range(1000):
  sampled=rng.choice(uniq,size=len(uniq),replace=True);xx=np.concatenate([idx[p] for p in sampled])
  if len(np.unique(y[xx]))!=2:continue
  mm=calc_metrics(y[xx],probs[xx],thr);draws.append(mm)
 boot=pd.DataFrame(draws)
 cis={col:{'lower':float(boot[col].quantile(.025)),'upper':float(boot[col].quantile(.975))} for col in ['auroc','auprc','precision','recall','specificity','f1']}
 result={'status':'exploratory external research evaluation; NOT a clinical product','independent_adjudication_user_attested':True,'models_retrained':False,'calibration_retrained':False,'threshold_reselected':False,'n_records':len(df),'n_patients':len(uniq),'site_count':int(df.site_id.nunique()),'source_asserted':df.cohort_source.astype(str).unique().tolist(),'outcome_prevalence':float(y.mean()),'threshold':float(thr),'event_level_metrics':m,'patient_cluster_ci95':cis,'limitations':'Cannot independently verify outcome adjudication quality, timeline leakage, patient inclusion/exclusion or ethics compliance. Must be reviewed by study team.'}
 Path(outfile).write_text(json.dumps(result,indent=2),encoding='utf-8')
 print('Aggregate metrics saved:',outfile,'No individual predictions exported.')

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--external-csv',required=True);ap.add_argument('--study-root',default=str(Path(__file__).resolve().parents[1]));ap.add_argument('--output',required=True);ap.add_argument('--confirm-independent-clinical-data',action='store_true');a=ap.parse_args()
 if not a.confirm_independent_clinical_data:
  ap.error('Explicit --confirm-independent-clinical-data flag required; do not substitute synthetic records.')
 run(a.external_csv,a.study_root,a.output)
