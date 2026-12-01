#!/usr/bin/env python3
"""Patient-cluster comparison across native-prefix fractions in Experiment 9.
No patient-level output is published in the user-facing scientific revision package.
"""
from pathlib import Path
import os,json, sys, time
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(os.environ.get('MEDPULSE_PREFIX_WORKSPACE', str(Path(__file__).resolve().parent/'private_work'))).expanduser().resolve()
OUT=Path(os.environ.get('MEDPULSE_MDPI_SOURCE', str(Path(__file__).resolve().parents[1]))).expanduser().resolve()
SUPP=OUT/'supplementary';FIG=OUT/'figures'
SUPP.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
PCTS=[55,65,73,85,90];MODELS=['XGB_snapshot','XGB','RF','hybrid']
base=None;pm={};pdct={};y=None;patients=None
for pct in PCTS:
 d=pd.read_csv(ROOT/f'prefix_{pct}/results/primary_model_comparison.csv')
 d['prefix_pct']=pct; pm[pct]=d
 p=pd.read_csv(ROOT/f'prefix_{pct}/results/heldout_episode_predictions.csv',dtype={'patient_id':str})
 assert len(p)==1200 and p.patient_id.nunique()==200
 p=p.sort_values(['patient_id','family']).reset_index(drop=True)
 if base is None:base=p[['patient_id','family','latent_label']].copy()
 else:assert p[['patient_id','family','latent_label']].equals(base)
 pdct[pct]=p

allperf=pd.concat(pm.values(),ignore_index=True)
allperf[['prefix_pct','model','n','positives','AUROC','AUPRC','recall','specificity','precision','F1','FAR','brier','threshold','TP','FP','TN','FN']].to_csv(SUPP/'S19_E9_Prefix_Fraction_Model_Performance.csv',index=False)
models_lookup={(int(row['prefix_pct']),row['model']):row for _,row in allperf.iterrows()}
y=base.latent_label.to_numpy(dtype=int)
assert y.sum()==399
pat=base.patient_id.to_numpy();pats=np.sort(base.patient_id.unique())
groupindex=[np.where(pat==id)[0] for id in pats]
assert all(len(ix)==6 for ix in groupindex)
preds={(pct,model):pdct[pct][model+'_score'].to_numpy(dtype=float) for pct in PCTS for model in MODELS}

# Paired statistical contrasts. All displayed 95% percentile intervals are unadjusted.
comparisons=[]
for pct in PCTS:
 for model in MODELS:
  if pct!=73:comparisons.append(((pct,model),(73,model),f'{pct}% - 73% [{model}]'))
 comparisons.append(((pct,'XGB'),(pct,'XGB_snapshot'),f'History 22 - limited 9 at {pct}%'))
 comparisons.append(((pct,'hybrid'),(pct,'RF'),f'Hybrid - RF at {pct}%'))

B=1250; RNG=np.random.default_rng(20261021)
roc_samples={k:np.empty(B) for k in preds}
aucpr_samples={k:np.empty(B) for k in preds}
f1_samples={k:np.empty(B) for k in preds}
start=time.perf_counter()
for b in range(B):
 ids=RNG.integers(0,200,size=200)
 ix=np.concatenate([groupindex[i] for i in ids])
 yy=y[ix]
 assert yy.min()!=yy.max()
 for key,fullpred in preds.items():
  p=fullpred[ix];thr=float(models_lookup[key]['threshold']);z=(p>=thr)
  roc_samples[key][b]=roc_auc_score(yy,p)
  aucpr_samples[key][b]=average_precision_score(yy,p)
  tp=np.count_nonzero((yy==1)&z); fp=np.count_nonzero((yy==0)&z);fn=np.count_nonzero((yy==1)&~z)
  f1_samples[key][b]=2*tp/max(2*tp+fp+fn,1)
 if b%250==0:print('bootstrap',b,'/',B,'elapsed',round(time.perf_counter()-start,1),flush=True)

rows=[]
for (a,b,label) in comparisons:
 ra=models_lookup[a]; rb=models_lookup[b]
 row={'contrast':label,'prefix_a':a[0],'model_a':a[1],'prefix_b':b[0],'model_b':b[1],'bootstrap_replicates':B}
 for measure,samples in [('AUROC',roc_samples),('AUPRC',aucpr_samples),('F1',f1_samples)]:
  d=samples[a]-samples[b]
  row['delta_'+measure]=float(ra[measure]-rb[measure])
  row[measure+'_ci_low'],row[measure+'_ci_high']=[float(x) for x in np.quantile(d,[.025,.975])]
 rows.append(row)
contrast=pd.DataFrame(rows)
contrast.to_csv(SUPP/'S20_E9_Paired_Patient_Bootstrap_Contrasts.csv',index=False)
level_ci=[]
for pct in PCTS:
 for model in MODELS:
  d={'prefix_pct':pct,'model':model}
  r=models_lookup[pct,model]
  for met,arr in [('AUROC',roc_samples),('AUPRC',aucpr_samples),('F1',f1_samples)]:
   d[met]=float(r[met]);d[met+'_ci_low'],d[met+'_ci_high']=[float(x) for x in np.quantile(arr[(pct,model)],[.025,.975])]
  level_ci.append(d)
pd.DataFrame(level_ci).to_csv(SUPP/'S21_E9_Patient_Cluster_Performance_Intervals.csv',index=False)
print('bootstrap finished',round(time.perf_counter()-start,1),'s',flush=True)

# Prefix index-date/target-change audit. Count is by source valid-supply events, not calendar time.
SRC=Path(os.environ['MEDPULSE_EXP6_SOURCE']).expanduser().resolve()/'input'/'cms_1000_original_event_sequences.csv'
src=pd.read_csv(SRC,dtype={'DESYNPUF_ID':str,'PDE_ID':str,'PROD_SRVC_ID':str},parse_dates=['date'])
src=src[src.supply.gt(0)&src.date.notna()&src.PROD_SRVC_ID.notna()].copy().sort_values(['DESYNPUF_ID','date','PDE_ID'],kind='stable')
records=[]
for pid,g in src.groupby('DESYNPUF_ID',sort=False):
 n_all=len(g); chosen={}
 for pct in PCTS:
  n=max(8,int(n_all*pct/100));n=min(n,n_all)
  prefix=g.iloc[:n]
  c=prefix[(prefix.supply.between(14,60))&(prefix.qty>0)]
  if len(c)==0:c=prefix[(prefix.supply>0)&(prefix.qty>0)]
  if len(c)==0:c=prefix
  v=c.iloc[-1]
  chosen[pct]=(n,str(v.PROD_SRVC_ID),pd.Timestamp(prefix.date.iloc[-1]))
 for pct in PCTS:
  n,tgt,date=chosen[pct]
  _,basetgt,basedate=chosen[73]
  records.append({'prefix_pct':pct,'n_events':n,'target_unchanged_vs73':int(tgt==basetgt),'index_days_from_73':(date-basedate).days})
r=pd.DataFrame(records)
summ=r.groupby('prefix_pct').agg(n_patients=('n_events','count'),median_prefix_events=('n_events','median'),min_prefix_events=('n_events','min'),max_prefix_events=('n_events','max'),target_unchanged_pct=('target_unchanged_vs73',lambda x:100*x.mean()),median_index_days_vs73=('index_days_from_73','median'),p10_days_vs73=('index_days_from_73',lambda x:x.quantile(.10)),p90_days_vs73=('index_days_from_73',lambda x:x.quantile(.90))).reset_index()
summ.to_csv(SUPP/'S22_E9_Prefix_Index_Target_Audit_Aggregated.csv',index=False)

# Additional balance checks in public aggregate form
qa=[]
for pct in PCTS:
 d=pd.read_csv(ROOT/f'prefix_{pct}/results/episode_features_base_rep0.csv',dtype={'patient_id':str})
 ids={k:set(d.loc[d.split==k,'patient_id']) for k in ['train','validation','test']}
 qa.append({'prefix_pct':pct,'n_rows':len(d),'n_patients':d.patient_id.nunique(),
            'train_patients':len(ids['train']),'validation_patients':len(ids['validation']),'test_patients':len(ids['test']),
            'n_test_positive':int(d.loc[d.split=='test','latent_label'].sum()),
            'no_shared_patients':len(ids['train']&ids['validation']|ids['train']&ids['test']|ids['validation']&ids['test'])==0,
            'no_duplicate_episode_ids':d.episode_id.is_unique,
            'no_missing_predictors':bool(d.iloc[:,9:].select_dtypes(include=np.number).notna().all().all()),
            'six_worlds_each':bool(d.groupby('patient_id').size().eq(6).all())})
qa_df=pd.DataFrame(qa)
assert qa_df.no_shared_patients.all() and qa_df.no_duplicate_episode_ids.all() and qa_df.six_worlds_each.all()
assert (qa_df.n_test_positive==399).all()
qa_df.to_csv(SUPP/'S23_E9_Quality_Checks_Aggregated.csv',index=False)

# Figure: two panels in one scientific figure, no arbitrary color palette.
p=pd.DataFrame(level_ci)
fig,axs=plt.subplots(1,2,figsize=(11,4.25),sharex=True)
for model,label in [('XGB_snapshot','Limited-window XGB (9)'),('XGB','History XGB (22)'),('RF','History RF'),('hybrid','OOF hybrid')]:
 t=p[p.model==model].sort_values('prefix_pct')
 x=t.prefix_pct.to_numpy();v=t.AUROC.to_numpy();er=np.vstack([v-t.AUROC_ci_low.to_numpy(),t.AUROC_ci_high.to_numpy()-v])
 axs[0].errorbar(x,v,yerr=er,marker='o',capsize=2,linewidth=1.3,label=label)
axs[0].set_ylim(.57,.82);axs[0].set_xticks(PCTS);axs[0].set_xlabel('Retained native-event prefix (%)');axs[0].set_ylabel('Held-out AUROC (patient cluster 95% CI)')
axs[0].axvline(73,linestyle='--',color='0.6',linewidth=1)
axs[0].legend(fontsize=8,loc='upper left')
for kind,title in [('History 22 - limited 9 at','History minus limited window'),('Hybrid - RF at','Hybrid minus Random Forest')]:
 t=contrast[contrast.contrast.str.startswith(kind)].sort_values('prefix_a')
 x=t.prefix_a.to_numpy();v=t.delta_AUROC.to_numpy();er=np.vstack([v-t.AUROC_ci_low.to_numpy(),t.AUROC_ci_high.to_numpy()-v])
 axs[1].errorbar(x,v,yerr=er,marker='o',capsize=2,linewidth=1.3,label=title)
axs[1].set_xticks(PCTS);axs[1].set_xlabel('Retained native-event prefix (%)');axs[1].set_ylabel('Paired AUROC difference (95% CI)')
axs[1].axhline(0,linestyle='--',color='0.6',linewidth=1)
axs[1].legend(fontsize=8)
for ax in axs:ax.grid(alpha=.18)
fig.suptitle('Experiment 9: exploratory synthetic native-prefix sensitivity',fontsize=12)
fig.tight_layout()
fig.savefig(FIG/'Fig13_E9_Prefix_Sensitivity.png',dpi=210,bbox_inches='tight')
plt.close(fig)

meta={'experiment':'9','study_status':'exploratory synthetic-only','fractions':[f/100 for f in PCTS], 'seed':20261018,
      'bootstrap_seed':20261021,'bootstrap_n':B,'patients':{'train':600,'calibration':100,'validation_policy':100,'test':200},
      'n_worlds_per_fraction':6000,'test_worlds':1200,'test_latent_positive_worlds':399,
      'per_fraction_models':'independent refit: RF, XGB 22, XGB limited 9, stacked hybrid and original controls',
      'source_generator_change':'native history prefix fraction only: original .73 replaced by environment-defined fractions; all other model/generator code fixed',
      'fraction_alters_index_time_and_target_drug':True,'multiple_testing':'exploratory unadjusted percentile confidence intervals',
      'baseline_parity':json.loads((ROOT/'baseline_parity.json').read_text()),'software':{'python':sys.version.split()[0], 'numpy':np.__version__, 'pandas':pd.__version__},
      'data_privacy':'no row-level patient history or predictions included in supplement; generated from public synthetic CMS cohort'}
(SUPP/'S24_E9_Reproducibility_Metadata.json').write_text(json.dumps(meta,indent=2))
print('summary\n',allperf[allperf.model.isin(MODELS)][['prefix_pct','model','AUROC','AUPRC','F1','FAR']].to_string(index=False))
print('\nindex audit\n',summ.to_string(index=False))
print('\npaired CIs\n',contrast[contrast.contrast.str.contains(r'XGB\]|Hybrid|History')][['contrast','delta_AUROC','AUROC_ci_low','AUROC_ci_high']].to_string(index=False))
print('DONE: generated supplement S19-S24 and Fig13')
