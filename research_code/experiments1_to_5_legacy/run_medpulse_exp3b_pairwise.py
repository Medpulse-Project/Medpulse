import sqlite3, pandas as pd, numpy as np, json, os
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from joblib import dump

DB='/mnt/data/medpulse_exp3b_pairs.sqlite'
EXP2='/mnt/data/MedPulse_Experiment2_ActualCMS_PatientLevel'
EXP3='/mnt/data/MedPulse_Experiment3_ActualCMS'
OUT='/mnt/data/MedPulse_Experiment3B_ActualCMS'
os.makedirs(OUT,exist_ok=True)
seed=436

# Exclude all Experiment-2 cohort IDs to ensure independence of drug-layer training.
cohort=set()
for fn in ['MedPulse_Experiment2_Train_Features.csv','MedPulse_Experiment2_Validation_Features.csv','MedPulse_Experiment2_Test_Features.csv']:
    cohort.update(pd.read_csv(os.path.join(EXP2,fn),usecols=['DESYNPUF_ID'])['DESYNPUF_ID'].astype(str).unique())

con=sqlite3.connect(DB)
# Extract all patient-drug groups with exactly/at least two events and get first two chronological events.
q='''
WITH ranked AS (
 SELECT pid,drug,dt,days,qty,
        ROW_NUMBER() OVER(PARTITION BY pid,drug ORDER BY dt) rn,
        COUNT(*) OVER(PARTITION BY pid,drug) cnt
 FROM p
), pairs AS (
 SELECT a.pid,a.drug,a.cnt,
        a.dt prev_dt,b.dt cur_dt,
        a.days prev_days,b.days cur_days,
        a.qty prev_qty,b.qty cur_qty
 FROM ranked a JOIN ranked b
   ON a.pid=b.pid AND a.drug=b.drug AND a.rn=1 AND b.rn=2
 WHERE a.cnt>=2
)
SELECT * FROM pairs
'''
pairs=pd.read_sql_query(q,con)
con.close()
pairs=pairs[~pairs.pid.astype(str).isin(cohort)].copy()

# Features for a repeat event.
pairs['refill_gap_days']=(pd.to_datetime(pairs.cur_dt.astype(str),format='%Y%m%d')-pd.to_datetime(pairs.prev_dt.astype(str),format='%Y%m%d')).dt.days
pairs['refill_ratio']=pairs.refill_gap_days/pairs.prev_days.replace(0,np.nan)
pairs['days_early']=(pairs.prev_days-pairs.refill_gap_days).clip(lower=0)
pairs['supply_overlap_days']=pairs.days_early
pairs['qty_change_ratio']=pairs.cur_qty/pairs.prev_qty.replace(0,np.nan)
pairs['days_supply_change_ratio']=pairs.cur_days/pairs.prev_days.replace(0,np.nan)
features=['refill_gap_days','refill_ratio','days_early','supply_overlap_days','qty_change_ratio','days_supply_change_ratio']
for c in features:
    pairs[c]=pd.to_numeric(pairs[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
pairs=pairs.dropna(subset=['refill_gap_days','refill_ratio']).copy()

# patient-level split of repeat pairs
rng=np.random.default_rng(seed)
ids=np.array(sorted(pairs.pid.unique()))
rng.shuffle(ids)
n=len(ids); ntr=int(.6*n); nv=int(.2*n)
trids=set(ids[:ntr]); vids=set(ids[ntr:ntr+nv]); teids=set(ids[ntr+nv:])
tr=pairs[pairs.pid.isin(trids)].copy(); va=pairs[pairs.pid.isin(vids)].copy(); te=pairs[pairs.pid.isin(teids)].copy()
med={c:(float(tr[c].median()) if tr[c].notna().any() else 0.0) for c in features}
def mat(df):
    z=df[features].copy()
    for c in features: z[c]=z[c].fillna(med[c])
    return z.values.astype(float)
sc=RobustScaler(); Xtr=sc.fit_transform(mat(tr)); Xv=sc.transform(mat(va)); Xt=sc.transform(mat(te))

iso=IsolationForest(n_estimators=300,random_state=seed,n_jobs=-1,contamination='auto').fit(Xtr)
svm=OneClassSVM(kernel='rbf',gamma='scale',nu=.05).fit(Xtr)
d=Xtr.shape[1]
ae=MLPRegressor(hidden_layer_sizes=(12,3,12),activation='relu',max_iter=400,random_state=seed,early_stopping=True,validation_fraction=.1,n_iter_no_change=20).fit(Xtr,Xtr)

def scores(X):
    si=-iso.score_samples(X)
    ss=-svm.decision_function(X).ravel()
    rec=ae.predict(X); sa=((X-rec)**2).mean(axis=1)
    return si,ss,sa
str_,stv,stt=scores(Xtr),scores(Xv),scores(Xt)
ths=[float(np.quantile(stv[i],.95)) for i in range(3)]
models=['DrugIsolationForest','DrugOneClassSVM','DrugAutoencoder']
ref=[]
for mi,m in enumerate(models):
    for split,vals,df in [('Train',str_[mi],tr),('Validation',stv[mi],va),('Test',stt[mi],te)]:
        alert=vals>=ths[mi]
        ref.append({'model':m,'split':split,'rows':len(df),'patients':df.pid.nunique(),'threshold':ths[mi],'alert_count':int(alert.sum()),'alert_rate_pct':float(alert.mean()*100),'alerts_per_1000':float(alert.mean()*1000)})
ref=pd.DataFrame(ref)
ref.to_csv(os.path.join(OUT,'MedPulse_Experiment3B_DrugLayer_Reference_Summary.csv'),index=False)
pairs.to_csv(os.path.join(OUT,'MedPulse_Experiment3B_Natural_Repeat_Pairs.csv'),index=False)

# Score Experiment 3 injected events. Their controlled same-drug construction provides designed refill ratio.
inj=pd.read_csv(os.path.join(EXP3,'MedPulse_Experiment3_Injected_Events_Scored.csv'))
inj['refill_gap_days']=inj['designed_refill_ratio']*inj['DAYS_SUPLY_NUM']
inj['refill_ratio']=inj['designed_refill_ratio']
inj['days_early']=(inj['DAYS_SUPLY_NUM']-inj['refill_gap_days']).clip(lower=0)
inj['supply_overlap_days']=inj['days_early']
inj['qty_change_ratio']=1.0
inj['days_supply_change_ratio']=1.0
Xi=sc.transform(mat(inj))
ssi=scores(Xi)
for i,m in enumerate(models):
    inj[m+'_score']=ssi[i]
    inj[m+'_alert']=(ssi[i]>=ths[i]).astype(int)
alertcols=[m+'_alert' for m in models]
inj['DrugLayer_any_alert']=(inj[alertcols].sum(axis=1)>=1).astype(int)
inj['DrugLayer_2of3_alert']=(inj[alertcols].sum(axis=1)>=2).astype(int)
# Existing patient layer alert and rule are already in file
inj['Hybrid_no_rule_alert']=((inj['MedPulse_any_alert']==1)|(inj['DrugLayer_any_alert']==1)).astype(int)
inj['Hybrid_with_rule_alert']=((inj['Hybrid_no_rule_alert']==1)|(inj['rule_alert']==1)).astype(int)
inj.to_csv(os.path.join(OUT,'MedPulse_Experiment3B_Injected_Events_Scored.csv'),index=False)

# Aggregate comparison
systems=['rule_alert','MedPulse_any_alert','DrugLayer_any_alert','Hybrid_no_rule_alert','Hybrid_with_rule_alert']
agg=[]
for (sc,sev),g in inj.groupby(['scenario_type','scenario_severity']):
    for sy in systems:
        agg.append({'scenario_type':sc,'scenario_severity':sev,'system':sy,'n_events':len(g),'detection_rate_pct':float(g[sy].mean()*100),'detected':int(g[sy].sum())})
agg=pd.DataFrame(agg)
# ordered severity
order={'subtle':0,'moderate':1,'high':2}; agg['severity_order']=agg.scenario_severity.map(order)
agg=agg.sort_values(['scenario_type','severity_order','system']).drop(columns='severity_order')
agg.to_csv(os.path.join(OUT,'MedPulse_Experiment3B_System_Comparison.csv'),index=False)

# Patient/run-level pre-rule and time/event lead analysis for S01 progressive only.
run=[]
for rid,g in inj[inj.scenario_type=='S01_PROGRESSIVE_EARLY_REFILL'].sort_values('scenario_step').groupby('run_id'):
    row={'run_id':rid,'patient_id':g.DESYNPUF_ID.iloc[0]}
    for sy in systems:
        det=g[g[sy]==1]
        row[sy+'_first_step']=int(det.scenario_step.min()) if len(det) else np.nan
    # lead in events relative to rule; positive means system earlier
    rule=row['rule_alert_first_step']
    for sy in systems[1:]:
        st=row[sy+'_first_step']
        row[sy+'_lead_events_vs_rule']=(rule-st) if pd.notna(rule) and pd.notna(st) else np.nan
        row[sy+'_pre_rule_detected']=int(pd.notna(st) and pd.notna(rule) and st<rule)
    run.append(row)
run=pd.DataFrame(run)
run.to_csv(os.path.join(OUT,'MedPulse_Experiment3B_S01_RunLevel_LeadTime.csv'),index=False)

lead=[]
for sy in systems[1:]:
    lead.append({'system':sy,'runs':len(run),'any_detection_pct':float(run[sy+'_first_step'].notna().mean()*100),'pre_rule_detection_pct':float(run[sy+'_pre_rule_detected'].mean()*100),'mean_lead_events_vs_rule_among_detected':float(run[sy+'_lead_events_vs_rule'].dropna().mean()) if run[sy+'_lead_events_vs_rule'].notna().any() else np.nan})
pd.DataFrame(lead).to_csv(os.path.join(OUT,'MedPulse_Experiment3B_S01_LeadTime_Summary.csv'),index=False)

meta={'full_sample_repeat_pairs_before_exclusion':3263,'repeat_pairs_after_excluding_exp2_cohort':int(len(pairs)),'repeat_patients_after_exclusion':int(pairs.pid.nunique()),'groups_with_3_or_more_full_sample':7,'groups_with_4_or_more_full_sample':0,'features':features,'threshold_quantile':.95,'seed':seed,'limitation':'DE-SynPUF same-NDC histories are overwhelmingly only two fills; this layer is pairwise refill anomaly detection, not a patient-specific multi-refill drug baseline.'}
json.dump(meta,open(os.path.join(OUT,'MedPulse_Experiment3B_Metadata.json'),'w'),indent=2)
dump({'scaler':sc,'features':features,'medians':med,'models':(iso,svm,ae),'thresholds':dict(zip(models,ths))},os.path.join(OUT,'MedPulse_Experiment3B_DrugLayer_ModelBundle.joblib'))
print('pairs',len(pairs),'patients',pairs.pid.nunique())
print('\nReference summary\n',ref.to_string(index=False))
print('\nSystem comparison\n',agg.to_string(index=False))
print('\nLead summary\n',pd.DataFrame(lead).to_string(index=False))
