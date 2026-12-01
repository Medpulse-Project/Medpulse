"""Experiment 9B statistical analysis and privacy-preserving aggregate supplementary files."""
from pathlib import Path
import json,os,time
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(os.environ.get('MEDPULSE_PREFIX_WORKSPACE', str(Path(__file__).resolve().parent/'private_work'))).expanduser().resolve()
SRC=ROOT/'fixed_index_control'
OUT=Path(os.environ.get('MEDPULSE_MDPI_SOURCE', str(Path(__file__).resolve().parents[1]))).expanduser().resolve()
SUPP=OUT/'supplementary';F=OUT/'figures';PCTS=[55,65,73,85,90]
MODELS=['XGB_snapshot','XGB','RF','hybrid']
results={};preds={};base=None
for pct in PCTS:
 wd=ROOT/'prefix_90/results' if pct==90 else SRC/f'history_{pct}/results'
 result=pd.read_csv(wd/'primary_model_comparison.csv').assign(history_pct=pct,control_type='fixed_index_recent_native_history')
 results[pct]=result
 pd_=pd.read_csv(wd/'heldout_episode_predictions.csv',dtype={'patient_id':str}).sort_values(['patient_id','family']).reset_index(drop=True)
 assert len(pd_)==1200
 if base is None:base=pd_[['patient_id','family','latent_label']]
 else:assert pd_[['patient_id','family','latent_label']].equals(base)
 preds[pct]=pd_
pd.concat(results.values()).to_csv(SUPP/'S25_E9B_Fixed_Index_Lookback_Model_Performance.csv',index=False)
y=base.latent_label.to_numpy();ids=base.patient_id.to_numpy();pats=sorted(set(ids));index=[np.flatnonzero(ids==pid) for pid in pats];assert len(index)==200
pred={(pct,m):preds[pct][m+'_score'].to_numpy() for pct in PCTS for m in MODELS}
records={(pct,m):results[pct].set_index('model').loc[m] for pct in PCTS for m in MODELS}
B=1250;rng=np.random.default_rng(92815)
aud={k:np.empty(B) for k in pred};apd={k:np.empty(B) for k in pred};f1d={k:np.empty(B) for k in pred}
start=time.perf_counter()
for b in range(B):
 ix=np.concatenate([index[j] for j in rng.integers(0,200,size=200)]);yy=y[ix]
 assert yy.min()!=yy.max()
 for key in pred:
  v=pred[key][ix];z=v>=records[key]['threshold']
  aud[key][b]=roc_auc_score(yy,v);apd[key][b]=average_precision_score(yy,v)
  tp=np.sum((yy==1)&z);fp=np.sum((yy==0)&z);fn=np.sum((yy==1)&(~z))
  f1d[key][b]=2*tp/max(2*tp+fp+fn,1)
 if b%250==0:print('fixed bootstrap',b,'elapsed',round(time.perf_counter()-start,1),flush=True)
rows=[]
for pct in PCTS:
 for model in MODELS:
  if pct==90:continue
  a=(pct,model);bb=(90,model)
  row={'contrast':f'{pct}% minus 90% fixed-index ({model})','history_pct_a':pct,'model_a':model,'history_pct_b':90,'model_b':model,'n_bootstrap':B}
  for metric,dat in [('AUROC',aud),('AUPRC',apd),('F1',f1d)]:
   dif=dat[a]-dat[bb];row['delta_'+metric]=records[a][metric]-records[bb][metric]
   row[metric+'_ci_low'],row[metric+'_ci_high']=[float(v) for v in np.quantile(dif,[.025,.975])]
  rows.append(row)
stat=pd.DataFrame(rows);stat.to_csv(SUPP/'S26_E9B_Fixed_Index_Paired_Bootstrap.csv',index=False)

# aggregate invariants for test worlds and index dates
qa=[]
worlds90=pd.read_csv(ROOT/'prefix_90/results/episode_features_base_rep0.csv',dtype={'patient_id':str})
for pct in PCTS:
 p=worlds90 if pct==90 else pd.read_csv(SRC/f'history_{pct}/results/episode_features_base_rep0.csv',dtype={'patient_id':str})
 assert len(p)==6000
 qa.append({'history_pct':pct,'worlds':len(p),'patients':p.patient_id.nunique(),'index_dates_identical':p.index_date.equals(worlds90.index_date),
           'world_identifiers_identical':p.episode_id.equals(worlds90.episode_id), 'labels_identical':p.latent_label.equals(worlds90.latent_label),
           'retained_worlds_per_patient':int(p.groupby('patient_id').size().min()), 'test_positive_worlds':int(p[p.split=='test'].latent_label.sum()),
           'latent_source':'simulation only'})
qa=pd.DataFrame(qa);assert qa.index_dates_identical.all() and qa.labels_identical.all() and qa.world_identifiers_identical.all()
qa.to_csv(SUPP/'S27_E9B_Fixed_Index_Invariance_Audit.csv',index=False)

fig,ax=plt.subplots(figsize=(8.5,4.4))
for model,label in [('XGB_snapshot','Limited-window XGB'),('XGB','22-feature XGB'),('RF','Random Forest'),('hybrid','Hybrid')]:
 d=pd.concat(results.values());d=d[d.model==model].sort_values('history_pct')
 xs=d.history_pct.to_numpy();ys=d.AUROC.to_numpy()
 err=[]
 for pct in PCTS:
  v=np.quantile(aud[(pct,model)],[.025,.975]);err.append(v)
 lo=np.array([x[0] for x in err]);hi=np.array([x[1] for x in err])
 ax.errorbar(xs,ys,yerr=np.array([ys-lo,hi-ys]),marker='o',label=label,capsize=2,linewidth=1.2)
ax.set_ylim(.57,.82);ax.set_xticks(PCTS)
ax.set_xlabel('Retained older-history availability, fixed index (%)');ax.set_ylabel('Held-out AUROC (cluster 95% CI)')
ax.set_title('Experiment 9B: fixed-date, fixed-target retrospective history availability')
ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(F/'Fig14_E9B_Fixed_Index_Sensitivity.png',dpi=205,bbox_inches='tight');plt.close(fig)
(SUPP/'S28_E9B_Method_Metadata.json').write_text(json.dumps({'experiment':'9B','synthetic_only':True,
 'frozen_90pct_source_anchor':True,'fixed_index_event_and_target_for_all_compared_history_fracs':True,
 'retained_history_intervention':'for each fraction q, use latest max(8,floor(q * original-valid-source-event-count)) events drawn from the 90%-original-prefix; keep simulated suffix, target code, index date and labels unchanged',
 'label_and_split_invariant':True,'fit_all_models_independently':True, 'bootstrap_clusters':'200 beneficiary IDs','bootstrap_replications':1250, 'unadjusted_intervals':True,
 'not_primary':'post-review exploratory robustness analysis', 'clinical_validation':False},indent=2))
print('performance\n',pd.concat(results.values()).query('model in @MODELS')[['history_pct','model','AUROC','AUPRC','F1','FAR']].to_string(index=False))
print('paired XGB and hybrid\n',stat[stat.model_a.isin(['XGB','hybrid'])][['contrast','delta_AUROC','AUROC_ci_low','AUROC_ci_high']].to_string(index=False))
print('all checks\n',qa.to_string(index=False))
print('DONE',round(time.perf_counter()-start,1))
