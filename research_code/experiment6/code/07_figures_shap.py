"""Figures and TreeSHAP for the revised trajectory-level proof of concept."""
from pathlib import Path
import sys,joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
import shap
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'code'))
b=joblib.load(OUT/'experiment6_model_bundle.joblib')
episodes=pd.read_csv(OUT/'episode_features_base_rep0.csv',dtype={'patient_id':str})
test=episodes[episodes.split=='test'].copy().reset_index(drop=True)
pred=pd.read_csv(OUT/'heldout_episode_predictions.csv',dtype={'patient_id':str})
assert test.episode_id.eq(pred.episode_id).all()

# Figure 1: actual chronological event sequences generated after observed patient prefix
raw=pd.read_csv(OUT/'generated_chronological_events_base.csv',parse_dates=['date'],dtype={'DESYNPUF_ID':str})
good=test[(test.family=='timing')&(test.latent_label==1)].iloc[1]
pid=str(good.patient_id)
selection=raw[(raw.DESYNPUF_ID==pid)&(raw.family.isin(['timing','benign_mimic']))]
fig, ax=plt.subplots(figsize=(10,4.2))
for yi,family in enumerate(['benign_mimic','timing']):
    sdf=selection[selection.family==family].sort_values('date')
    dayzero=sdf.date.min(); x=(sdf.date-dayzero).dt.days
    t=sdf.target_fill==1
    ax.scatter(x[t],[yi]*t.sum(),s=95,marker='o',label='Repeated simulated drug' if yi==0 else None)
    ax.scatter(x[~t],[yi]* (~t).sum(),s=65,marker='|',label='Other simulated medications' if yi==0 else None)
    targets=x[t].to_numpy()
    for v in targets:ax.vlines(v,yi-.13,yi+.13,alpha=.35)
ax.set_yticks([0,1],['Benign mimic (control)','Timing drift (assigned positive)'])
ax.set_xlabel('Days since first simulated target fill')
ax.set_title('Example: complete dated dispensing extensions for one held-out beneficiary')
ax.legend(loc='upper left',ncol=2,fontsize=8)
plt.tight_layout();plt.savefig(FIG/'Figure1_Chronological_Example.png',dpi=240,bbox_inches='tight');plt.close()

# Figure 2: audit / baseline comparison with patient-cluster CI
ci=pd.read_csv(OUT/'patient_cluster_bootstrap_95ci.csv')
sel=ci[ci.model.isin(['XGB_snapshot','XGB','RF','hybrid','tree'])].copy()
order=['XGB_snapshot','tree','XGB','RF','hybrid']
sel=sel.set_index('model').loc[order].reset_index()
labels=['XGBoost\nlimited-window','Shallow tree','XGBoost\nlongitudinal','Random Forest\nlongitudinal','Hybrid\nOOF']
fig,ax=plt.subplots(figsize=(9.5,5.1))
x=np.arange(len(sel))
y=sel.AUROC.to_numpy()
yerr=np.vstack([y-sel.ci95_low.to_numpy(),sel.ci95_high.to_numpy()-y])
ax.bar(x,y,yerr=yerr,capsize=4)
ax.set_ylim(0.49,0.82);ax.set_xticks(x,labels)
ax.set_ylabel('Held-out AUROC (95% patient-cluster bootstrap CI)')
ax.set_title('Experiment 6: trajectory features vs limited-window and hybrid baselines')
for i,v in enumerate(y):ax.text(i,v+0.035,f'{v:.3f}',ha='center',fontsize=10)
plt.tight_layout();plt.savefig(FIG/'Figure2_Main_Comparisons.png',dpi=240,bbox_inches='tight');plt.close()

# Figure 3: generator sensitivity, same held-out patients and latent assignments
sens=pd.read_csv(OUT/'generator_parameter_sensitivity.csv')
models=['XGB_snapshot','XGB','RF','hybrid']
items=[('base',0,'Base seed 0'),('base',1,'Base seed 1'),('base',2,'Base seed 2'),('attenuated',0,'Attenuated'),('amplified',0,'Amplified'),('shifted',0,'Higher-noise shift')]
fig,ax=plt.subplots(figsize=(10.5,5.1))
for n in models:
    ys=[sens[(sens.model==n)&(sens.regime==reg)&(sens.replicate==rep)].AUROC.iloc[0] for reg,rep,_ in items]
    ax.plot(range(len(items)),ys,marker='o',linewidth=1.8,label=n)
ax.set_xticks(range(len(items)),[t[2] for t in items],rotation=15)
ax.set_ylabel('AUROC');ax.set_ylim(0.50,0.78)
ax.set_title('Generator sensitivity — frozen models and policies')
ax.legend(ncol=4,fontsize=8)
plt.tight_layout();plt.savefig(FIG/'Figure3_Generator_Sensitivity.png',dpi=240,bbox_inches='tight');plt.close()

# Figure 4: leave-one-family-out recurrence, transparent method names
lofo=pd.read_csv(OUT/'leave_one_mechanism_family_out.csv')
fig,ax=plt.subplots(figsize=(9.4,4.7))
order=['timing','intensity','diversification','combined']
for model in ['XGB','hybrid','IF_score']:
    ss=lofo[lofo.model==model].set_index('withheld_family').loc[order]
    ax.plot(range(4),ss.recall*100,marker='o',label=model)
ax.set_xticks(range(4),['Refill timing','Dose intensity','Medication diversity','Combined'])
ax.set_ylabel('Recall on withheld-family simulated positives (%)')
ax.set_ylim(0,20)
ax.set_title('Leave-one-mechanism-family-out: novelty remains hard')
ax.legend()
plt.tight_layout();plt.savefig(FIG/'Figure4_LOFO_Recall.png',dpi=240,bbox_inches='tight');plt.close()

# Figure 5: binwise calibration (post-hoc sigmoid trained on 100 validation patients)
fig,ax=plt.subplots(figsize=(6.1,5.7))
y=test.latent_label.to_numpy()
for n in ['XGB_snapshot','XGB','RF','hybrid']:
    p=pred[n+'_score'].to_numpy()
    obs,mean=calibration_curve(y,p,n_bins=7,strategy='quantile')
    ax.plot(mean,obs,marker='o',label=n)
ax.plot([0,1],[0,1],linestyle='--',linewidth=1,label='Ideal')
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_aspect('equal')
ax.set_xlabel('Mean predicted simulation-assignment probability')
ax.set_ylabel('Observed simulated positive fraction')
ax.set_title('Held-out calibration: simulation labels only')
ax.legend(fontsize=8)
plt.tight_layout();plt.savefig(FIG/'Figure5_Calibration.png',dpi=240,bbox_inches='tight');plt.close()

# Figure 6: features in original source vs simulated same-drug follow-ons
orig=pd.read_csv(ROOT/'input'/'cms_1000_original_event_sequences.csv',dtype={'DESYNPUF_ID':str,'PROD_SRVC_ID':str})
n=orig.groupby(['DESYNPUF_ID','PROD_SRVC_ID']).size().reset_index(name='n')
counts=[int((n.n>=k).sum()) for k in [2,3,4,5]]
fig,ax=plt.subplots(figsize=(7.5,4.5))
ax.bar(['At least 2','At least 3','At least 4','At least 5'],counts)
ax.set_ylabel('Unique patient–drug pairs in the 1,000-patient raw cohort')
ax.set_title('Sparse natural same-drug repetition: why simulated repeat events are not validation')
for i,xv in enumerate(counts):ax.text(i,xv+max(counts)*.015,f'{xv:,}',ha='center')
plt.tight_layout();plt.savefig(FIG/'Figure6_Source_Repeat_Sparsity.png',dpi=240,bbox_inches='tight');plt.close()

# Figure 7: TreeSHAP on fitted longitudinal XGBoost (not legacy Experiment 4)
features=b['features']['XGB']
model=b['fitted']['XGB'];imp=model.named_steps['simpleimputer'];xgb=model.named_steps['xgbclassifier']
Xs=test[features].sample(n=min(1000,len(test)),random_state=20261018)
Xin=pd.DataFrame(imp.transform(Xs),columns=features)
exp=shap.TreeExplainer(xgb)(Xin)
vals=np.asarray(exp.values)
rank=pd.DataFrame({'feature':features,'mean_abs_shap':np.abs(vals).mean(axis=0),'mean_signed_shap':vals.mean(axis=0)}).sort_values('mean_abs_shap',ascending=False)
rank['importance_share_pct']=100*rank.mean_abs_shap/rank.mean_abs_shap.sum()
rank.to_csv(OUT/'experiment6_xgboost_shap_global.csv',index=False)
shap.plots.beeswarm(exp,max_display=15,show=False)
plt.title('Experiment 6 — XGBoost SHAP (simulated trajectory outcomes)')
plt.tight_layout()
plt.savefig(FIG/'Figure7_Trajectory_XGB_SHAP.png',dpi=240,bbox_inches='tight');plt.close()

print('Natural repeated drug counts >= 2,3,4,5:',counts)
print('Top XGB SHAP features:')
print(rank.head(12).to_string(index=False))
print('Saved figures:', len(list(FIG.glob('*.png'))))
