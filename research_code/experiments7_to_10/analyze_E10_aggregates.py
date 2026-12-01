#!/usr/bin/env python3
"""E10 aggregate uncertainty/event density diagnostics: no patient-level output published."""
from pathlib import Path
import os,json,sys,time,hashlib,collections
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
W=Path(os.environ.get('MEDPULSE_E10_WORKDIR',str(Path(__file__).resolve().parent/'private_work')))
OUT=Path(os.environ.get('MEDPULSE_E10_OUTPUT',str(Path(__file__).resolve().parents[1])))
S=OUT/'supplementary';F=OUT/'figures';S.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
CONF=[('10A','target_5','Target events 5, varying background'),('10A','target_7','Target events 7, varying background'),('10A','target_9','Target events 9, varying background'),
 ('10B','fixed_index_5','Retain last 5 target events, fixed index'),('10B','fixed_index_7','Retain last 7 target events, fixed index'),('10B','fixed_index_9','Retain last 9 target events, fixed index'),
 ('10C','background_3','Fixed 3 background events'),('10C','background_5','Fixed 5 background events'),('10C','background_7','Fixed 7 background events')]
MODELS=['XGB_snapshot','XGB','RF','hybrid']
meta={}; baseline=None; predictions={}; metrics={}; features={}
for exp,key,description in CONF:
    res=W/key/'results'
    assert (res/'primary_model_comparison.csv').exists(),key
    m=pd.read_csv(res/'primary_model_comparison.csv');m['experiment']=exp;m['setting']=key;m['design']=description
    metrics[key]=m
    p=pd.read_csv(res/'heldout_episode_predictions.csv',dtype={'patient_id':str}).sort_values(['patient_id','family']).reset_index(drop=True)
    if baseline is None:baseline=p[['patient_id','family','latent_label','episode_id']].copy()
    else:assert p[['patient_id','family','latent_label','episode_id']].equals(baseline),key
    predictions[key]=p
    feat=pd.read_csv(res/'episode_features_base_rep0.csv',usecols=['patient_id','split','family','latent_label','episode_id','index_date','same_drug_refill_count'],dtype={'patient_id':str})
    # Target NDC is not a modeled feature; recover it from the same synthetic-event source, never infer it from a row label.
    event_source=('target_9' if key.startswith('fixed_index_') else key)
    ev=pd.read_csv(W/event_source/'results/generated_chronological_events_base.csv',usecols=['episode_id','PDE_ID','target_fill','PROD_SRVC_ID'],dtype={'PROD_SRVC_ID':str})
    target=(ev[ev.target_fill==1].sort_values(['episode_id','PDE_ID']).groupby('episode_id',sort=False).tail(1)
            [['episode_id','PROD_SRVC_ID']].rename(columns={'PROD_SRVC_ID':'target_drug_id'}))
    feat=feat.merge(target,on='episode_id',how='left',validate='one_to_one')
    assert feat.target_drug_id.notna().all()
    features[key]=feat.sort_values('episode_id').reset_index(drop=True)
assert len(baseline)==1200 and baseline.patient_id.nunique()==200 and baseline.latent_label.sum()==399

perf=pd.concat(metrics.values(),ignore_index=True)
cols=['experiment','setting','design','model','n','positives','AUROC','AUPRC','F1','recall','specificity','FAR','threshold','TP','FP','TN','FN']
perf[cols].to_csv(S/'S34_E10_Model_Performance.csv',index=False)
rec={(key,model):metrics[key].set_index('model').loc[model] for exp,key,_ in CONF for model in MODELS}
all_preds={(key,model):predictions[key][model+'_score'].to_numpy(dtype=float) for _,key,_ in CONF for model in MODELS}
base_pat=baseline.patient_id.to_numpy(); y=baseline.latent_label.to_numpy()
pids=np.unique(base_pat);idx=[np.flatnonzero(base_pat==pid) for pid in pids]
assert len(idx)==200 and all(len(a)==6 for a in idx)

# Patient-cluster bootstrap, using the SAME sampled beneficiary IDs for every experimental arm.
B=int(os.environ.get('E10_BOOTSTRAP','1000'));rng=np.random.default_rng(20261022)
modelsamples={a:np.empty((3,B)) for a in all_preds}
t0=time.perf_counter()
for b in range(B):
    ii=np.concatenate([idx[j] for j in rng.integers(0,len(idx),size=len(idx))]);yy=y[ii]
    if not np.any(yy==1) or not np.any(yy==0):raise RuntimeError('single-class bootstrap')
    for k,p in all_preds.items():
        scores=p[ii];thr=float(rec[k]['threshold']);z=scores>=thr
        modelsamples[k][0,b]=roc_auc_score(yy,scores)
        modelsamples[k][1,b]=average_precision_score(yy,scores)
        tp=np.sum((yy==1)&z);fp=np.sum((yy==0)&z);fn=np.sum((yy==1)&(~z))
        modelsamples[k][2,b]=2*tp/max(2*tp+fp+fn,1)
    if b%200==0:print('bootstrap',b,'of',B,'elapsed',round(time.perf_counter()-t0,1),flush=True)

contrasts=[];single=[]
for a in all_preds:
    row={'setting':a[0],'model':a[1],'n_bootstrap':B}
    for i,metric in enumerate(['AUROC','AUPRC','F1']):
        vals=modelsamples[a][i];row[metric]=float(rec[a][metric]);row[metric+'_CI_low'],row[metric+'_CI_high']=[float(t) for t in np.quantile(vals,[.025,.975])]
    single.append(row)
for exp,key,_ in CONF:
    refkey={'10A':'target_5','10B':'fixed_index_9','10C':'target_5'}[exp]
    if key==refkey:continue
    for model in MODELS:
        a=(key,model);bb=(refkey,model);rr={'experiment':exp,'setting':key,'reference':refkey,'model':model,'n_bootstrap':B}
        for i,met in enumerate(['AUROC','AUPRC','F1']):
            diff=modelsamples[a][i]-modelsamples[bb][i]
            rr['delta_'+met]=float(rec[a][met]-rec[bb][met]);rr[met+'_CI_low'],rr[met+'_CI_high']=[float(t) for t in np.quantile(diff,[.025,.975])]
        contrasts.append(rr)
pd.DataFrame(single).to_csv(S/'S35_E10_Individual_Model_Bootstrap.csv',index=False)
pd.DataFrame(contrasts).to_csv(S/'S36_E10_Paired_Cluster_Bootstrap.csv',index=False)

# Labels, patients & index/target invariance compared with the first arm of each design.
audit=[]
base_features=features['target_5'].set_index('episode_id')
fixed_features=features['fixed_index_9'].set_index('episode_id')
for exp,key,d in CONF:
    df=features[key].set_index('episode_id')
    ref=base_features if exp in ['10A','10C'] else fixed_features
    assert df.index.equals(ref.index),key
    same_date=(pd.to_datetime(df.index_date)==pd.to_datetime(ref.index_date)).mean()
    same_target=(df.target_drug_id==ref.target_drug_id).mean()
    same_labels=(df.latent_label==ref.latent_label).all()
    tt=df[df.split=='test']
    audit.append({'experiment':exp,'setting':key,'worlds':len(df),'n_patients':df.patient_id.nunique(),'heldout_worlds':len(tt),'heldout_positive_worlds':int(tt.latent_label.sum()),'unchanged_labels':bool(same_labels),'same_index_date_fraction_vs_control':float(same_date),'same_target_drug_fraction_vs_control':float(same_target),'min_worlds_per_patient':int(df.groupby('patient_id').size().min()), 'training_patients':df.loc[df.split=='train','patient_id'].nunique(),'validation_patients':df.loc[df.split=='validation','patient_id'].nunique(),'test_patients':df.loc[df.split=='test','patient_id'].nunique()})
audit=pd.DataFrame(audit);assert audit.unchanged_labels.all()
assert np.all(audit.loc[audit.experiment=='10B','same_index_date_fraction_vs_control']==1.0)
audit.to_csv(S/'S37_E10_Invariance_Audit.csv',index=False)

# Count association diagnostic on the 5-target original generator: generated background count depends on activity z.
evt=pd.read_csv(W/'target_5/results/generated_chronological_events_base.csv',usecols=['episode_id','target_fill','latent_label','family','split'])
bg=evt[evt.target_fill==0].groupby('episode_id').size().rename('bg_n').reset_index()
world=pd.read_csv(W/'target_5/results/episode_features_base_rep0.csv',usecols=['episode_id','split','family','latent_label'])
world=world.merge(bg,on='episode_id',validate='one_to_one')
counts=world.groupby(['split','family','latent_label']).bg_n.agg(['size','mean','median','std']).reset_index()
counts.to_csv(S/'S38_E10_Background_Count_Conditional_Summary.csv',index=False)
# Diagnostic models with count only; within eligible drift families as well as all worlds.
count_diag=[]
for eligible_only in (False,True):
    data=world[world.family.isin(['timing','intensity','diversification','combined'])] if eligible_only else world
    tr=data.query("split=='train'");te=data.query("split=='test'")
    model=LogisticRegression(solver='lbfgs',max_iter=1000).fit(tr[['bg_n']],tr.latent_label)
    p=model.predict_proba(te[['bg_n']])[:,1]
    count_diag.append({'subpopulation':'eligible_drift_families_only' if eligible_only else 'all_six_scenario_families','train_n':len(tr),'test_n':len(te),'test_prevalence':float(te.latent_label.mean()),'count_min':int(te.bg_n.min()),'count_max':int(te.bg_n.max()),'coefficient':float(model.coef_[0][0]),'test_AUROC':float(roc_auc_score(te.latent_label,p)),'test_AUPRC':float(average_precision_score(te.latent_label,p))})
pd.DataFrame(count_diag).to_csv(S/'S39_E10_Background_Count_Only_Diagnostic.csv',index=False)

# 10C target event invariance: verify generated 5 target fill events identical across background count choices.
original_evt=pd.read_csv(W/'target_5/results/generated_chronological_events_base.csv',usecols=['episode_id','PDE_ID','target_fill','date','qty','supply','PROD_SRVC_ID'],dtype={'PROD_SRVC_ID':str})
orig_target=original_evt[original_evt.target_fill==1].sort_values(['episode_id','PDE_ID']).reset_index(drop=True)
ident=[]
for key in ['background_3','background_5','background_7']:
    z=pd.read_csv(W/key/'results/generated_chronological_events_base.csv',usecols=['episode_id','PDE_ID','target_fill','date','qty','supply','PROD_SRVC_ID'],dtype={'PROD_SRVC_ID':str})
    t=z[z.target_fill==1].sort_values(['episode_id','PDE_ID']).reset_index(drop=True)
    equals=t.equals(orig_target)
    assert equals,key
    cnt=z[z.target_fill==0].groupby('episode_id').size()
    assert cnt.eq(int(key.split('_')[1])).all()
    ident.append({'setting':key,'target_event_sequences_equal_to_original':equals,'background_events_per_world':int(cnt.iloc[0]),'worlds':len(cnt)})
pd.DataFrame(ident).to_csv(S/'S40_E10_Target_Event_Invariance_and_Balance.csv',index=False)

metainfo={'study':'Experiment 10 synthetic medication-event count sensitivity','substudies':{
    '10A':{'target_fills':[5,7,9],'background':'original latent-activity-conditioned 3+Poisson (capped at +6)','index_time_changes_with_target_count':True,'independently_refitted':True},
    '10B':{'fixed_source':'9-target-event simulation','target_suffixes_considered':[5,7,9],'same_patient_world_suffix_last_event':True,'same_background_events':True,'fixed_labels_target_index':True,'independently_refitted':True,'interpretation':'retained target-history information, not generated-event-count effect'},
    '10C':{'target_fills':5,'background_fills':[3,5,7],'world_level_background_counts_balanced':True,'same_target_suffix_dates_and_amounts':True,'independently_refitted':True}},
 'source':'CMS DE-SynPUF; simulated derived events and outcomes only','patient_split':{'train':600,'calibration':100,'threshold_validation':100,'test':200},'test_worlds':1200,'positives':399,'random_seed':20261018,'bootstrap_seed':20261022,'bootstrap_replicates':B,'exploratory':True,'multiplicity_adjustment':'None; unadjusted 95% percentile intervals','no_clinical_validation':True,'limits':['generator-conditioned labels','unvalidated dispensing realism','single synthetic source cohort','10A changes the evaluation date and generated sequence','10B changes visible event history with fixed index','10C modifies background generation and cannot eliminate all other generator cues'],'software':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__}}
(S/'S41_E10_Reproducibility_Metadata.json').write_text(json.dumps(metainfo,indent=2))

# Single-panel per scientific graph, default Matplotlib palette.
fig,ax=plt.subplots(figsize=(9.3,5.1))
for model,label in [('XGB_snapshot','XGB limited-window'),('XGB','XGB full history'),('RF','Random Forest'),('hybrid','OOF hybrid')]:
    series=[]
    for val in [5,7,9]:
        key=f'target_{val}';row=rec[(key,model)];series.append(row['AUROC'])
    ax.plot([5,7,9],series,marker='o',label=label)
ax.set_xticks([5,7,9]);ax.set_ylim(0.5,0.84);ax.set_ylabel('Test AUROC');ax.set_xlabel('Simulated target-drug fills');ax.set_title('Experiment 10A: target-event count, independently refitted models');ax.legend(fontsize=9);ax.grid(alpha=.18);fig.tight_layout();fig.savefig(F/'Fig15_E10A_Target_Event_Count.png',dpi=200,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(9.3,5.1))
for model,label in [('XGB_snapshot','XGB limited-window'),('XGB','XGB full history'),('RF','Random Forest'),('hybrid','OOF hybrid')]:
    series=[]
    for val in [5,7,9]:
        key=f'fixed_index_{val}';row=rec[(key,model)];series.append(row['AUROC'])
    ax.plot([5,7,9],series,marker='o',label=label)
ax.set_xticks([5,7,9]);ax.set_ylim(0.5,0.84);ax.set_ylabel('Test AUROC');ax.set_xlabel('Number of target fills retained before fixed evaluation date');ax.set_title('Experiment 10B: fixed-index target-history availability');ax.legend(fontsize=9);ax.grid(alpha=.18);fig.tight_layout();fig.savefig(F/'Fig16_E10B_Fixed_Index_Target_History.png',dpi=200,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(9.3,5.1))
for model,label in [('XGB_snapshot','XGB limited-window'),('XGB','XGB full history'),('RF','Random Forest'),('hybrid','OOF hybrid')]:
    series=[]
    for val in [3,5,7]:
        key=f'background_{val}';row=rec[(key,model)];series.append(row['AUROC'])
    ax.plot([3,5,7],series,marker='o',label=label)
ax.axhline(float(rec[('target_5','XGB')]['AUROC']),linestyle=':',color='0.5',label='Original XGB with varying bg count')
ax.set_xticks([3,5,7]);ax.set_ylim(0.5,0.84);ax.set_ylabel('Test AUROC');ax.set_xlabel('Balanced background events per simulated world');ax.set_title('Experiment 10C: fixed background event density');ax.legend(fontsize=8);ax.grid(alpha=.18);fig.tight_layout();fig.savefig(F/'Fig17_E10C_Balanced_Background_Events.png',dpi=200,bbox_inches='tight');plt.close(fig)

print('PERFORMANCE SUMMARY')
print(perf[(perf.model.isin(MODELS))][['experiment','setting','model','AUROC','AUPRC','F1','FAR']].to_string(index=False))
print('PAIRED XGB/HYBRID')
print(pd.DataFrame(contrasts).query("model in ['XGB','hybrid']")[['experiment','setting','model','delta_AUROC','AUROC_CI_low','AUROC_CI_high']].to_string(index=False))
print('COUNT ONLY DIAGNOSTIC')
print(pd.DataFrame(count_diag).to_string(index=False))
print('AUDIT')
print(audit.to_string(index=False))
print('DONE E10 aggregates runtime',round(time.perf_counter()-t0,1))
