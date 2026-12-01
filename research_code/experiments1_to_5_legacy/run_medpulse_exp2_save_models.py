from pathlib import Path
import pandas as pd, numpy as np, json, warnings, zipfile
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
import joblib

ZIP=Path('/mnt/data/DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip')
OUT=Path('/mnt/data/MedPulse_Experiment2_ActualCMS_PatientLevel')
OUT.mkdir(exist_ok=True)
SEED=436; RNG=np.random.default_rng(SEED); N_PAT=1000; MIN_EVENTS=12; CHUNK=500000

# Full-file beneficiary census
counts={}; total=0
for ch in pd.read_csv(ZIP,compression='zip',usecols=['DESYNPUF_ID'],dtype={'DESYNPUF_ID':'string'},chunksize=CHUNK):
    total+=len(ch); vc=ch['DESYNPUF_ID'].value_counts()
    for k,v in vc.items(): counts[k]=counts.get(k,0)+int(v)
elig=np.array(sorted([k for k,v in counts.items() if v>=MIN_EVENTS])); chosen=np.sort(RNG.choice(elig,size=min(N_PAT,len(elig)),replace=False)); chosen_set=set(chosen.tolist())
use=['DESYNPUF_ID','PDE_ID','SRVC_DT','PROD_SRVC_ID','QTY_DSPNSD_NUM','DAYS_SUPLY_NUM']
parts=[]
for ch in pd.read_csv(ZIP,compression='zip',usecols=use,dtype={'DESYNPUF_ID':'string','PDE_ID':'string','PROD_SRVC_ID':'string'},chunksize=CHUNK):
    q=ch[ch['DESYNPUF_ID'].isin(chosen_set)]
    if len(q): parts.append(q)
df=pd.concat(parts,ignore_index=True)
df['event_date']=pd.to_datetime(df['SRVC_DT'].astype('string').str.replace(r'\.0$','',regex=True),format='%Y%m%d',errors='coerce')
df['PROD_SRVC_ID']=df['PROD_SRVC_ID'].astype('string').str.replace(r'\.0$','',regex=True).str.zfill(11)
for c in ['QTY_DSPNSD_NUM','DAYS_SUPLY_NUM']: df[c]=pd.to_numeric(df[c],errors='coerce')
df=df.dropna(subset=['DESYNPUF_ID','PDE_ID','event_date','PROD_SRVC_ID','DAYS_SUPLY_NUM']).drop_duplicates('PDE_ID')
df=df[df['DAYS_SUPLY_NUM']>0].sort_values(['DESYNPUF_ID','event_date','PDE_ID']).reset_index(drop=True)
# Patient-event features
pg=df.groupby('DESYNPUF_ID',sort=False)
df['prev_any_rx_date']=pg['event_date'].shift(1)
df['inter_event_gap_days']=(df['event_date']-df['prev_any_rx_date']).dt.days
df['qty_per_day']=df['QTY_DSPNSD_NUM']/df['DAYS_SUPLY_NUM'].replace(0,np.nan)
# prior-5 rolling medians within patient (no current/future leakage)
def prior5med(s):
    return s.shift(1).rolling(window=5,min_periods=2).median()
df['baseline_inter_event_gap_median']=pg['inter_event_gap_days'].transform(prior5med)
df['baseline_qty_day_median']=pg['qty_per_day'].transform(prior5med)
df['inter_event_gap_drift_ratio']=df['inter_event_gap_days']/df['baseline_inter_event_gap_median'].replace(0,np.nan)
df['qty_day_drift_ratio']=df['qty_per_day']/df['baseline_qty_day_median'].replace(0,np.nan)
# efficient rolling counts per patient
f30=np.zeros(len(df),dtype=np.int16); f60=np.zeros(len(df),dtype=np.int16); d30=np.zeros(len(df),dtype=np.int16)
for pid,idxs in df.groupby('DESYNPUF_ID',sort=False).groups.items():
    idx=np.array(list(idxs)); dates=df.loc[idx,'event_date'].values.astype('datetime64[D]').astype('int64'); drugs=df.loc[idx,'PROD_SRVC_ID'].astype(str).to_numpy(); n=len(idx)
    l30=np.searchsorted(dates,dates-30,side='left'); l60=np.searchsorted(dates,dates-60,side='left')
    f30[idx]=np.arange(n)-l30+1; f60[idx]=np.arange(n)-l60+1
    for j in range(n): d30[idx[j]]=len(set(drugs[l30[j]:j+1]))
df['fills_30d']=f30; df['fills_60d']=f60; df['distinct_drugs_30d']=d30
FEATURES=['inter_event_gap_days','DAYS_SUPLY_NUM','QTY_DSPNSD_NUM','qty_per_day','fills_30d','fills_60d','distinct_drugs_30d','baseline_inter_event_gap_median','baseline_qty_day_median','inter_event_gap_drift_ratio','qty_day_drift_ratio']
model=df[df[FEATURES].notna().sum(axis=1)>=8][['DESYNPUF_ID','PDE_ID','event_date','PROD_SRVC_ID']+FEATURES].copy()
# patient split 60/20/20
pids=np.array(sorted(model.DESYNPUF_ID.unique())); RNG.shuffle(pids); a=int(.6*len(pids)); b=int(.8*len(pids)); sets=[set(pids[:a]),set(pids[a:b]),set(pids[b:])]
train=model[model.DESYNPUF_ID.isin(sets[0])].copy(); val=model[model.DESYNPUF_ID.isin(sets[1])].copy(); test=model[model.DESYNPUF_ID.isin(sets[2])].copy()
med={c:float(train[c].median()) for c in FEATURES}
def mat(part):
    z=part[FEATURES].replace([np.inf,-np.inf],np.nan).copy(); miss=z.isna().astype(np.float32)
    for c in FEATURES:z[c]=z[c].fillna(med[c])
    return np.hstack([z.to_numpy(np.float32),miss.to_numpy(np.float32)])
Xtr0,Xv0,Xt0=mat(train),mat(val),mat(test); sc=RobustScaler(); Xtr=sc.fit_transform(Xtr0); Xv=sc.transform(Xv0); Xt=sc.transform(Xt0)
def samp(A,n):
    return A if len(A)<=n else A[RNG.choice(len(A),size=n,replace=False)]
iso=IsolationForest(n_estimators=200,max_samples=min(20000,len(Xtr)),random_state=SEED,n_jobs=-1).fit(samp(Xtr,50000)); iso_s=(-iso.score_samples(Xtr),-iso.score_samples(Xv),-iso.score_samples(Xt))
oc=OneClassSVM(kernel='rbf',gamma='scale',nu=.05,cache_size=1024).fit(samp(Xtr,4000)); oc_s=(-oc.decision_function(Xtr).ravel(),-oc.decision_function(Xv).ravel(),-oc.decision_function(Xt).ravel())
Xa=samp(Xtr,20000); ae=MLPRegressor(hidden_layer_sizes=(24,6,24),activation='relu',solver='adam',batch_size=256,max_iter=100,early_stopping=True,validation_fraction=.1,n_iter_no_change=10,random_state=SEED)
with warnings.catch_warnings(): warnings.simplefilter('ignore'); ae.fit(Xa,Xa)
def aes(A):
    out=[]
    for i in range(0,len(A),30000):
        q=A[i:i+30000]; r=ae.predict(q); out.append(np.mean((q-r)**2,axis=1))
    return np.concatenate(out)
ae_s=(aes(Xtr),aes(Xv),aes(Xt)); scores={'IsolationForest':iso_s,'OneClassSVM':oc_s,'Autoencoder':ae_s}; thresholds={k:float(np.quantile(v[1],.95)) for k,v in scores.items()}
rows=[]
for name,(st,sv,ss) in scores.items():
    thr=thresholds[name]
    for split,s,part in [('Train',st,train),('Validation',sv,val),('Test',ss,test)]:
        alert=s>=thr; rows.append({'model':name,'split':split,'rows':len(part),'patients':part.DESYNPUF_ID.nunique(),'score_mean':float(np.mean(s)),'score_median':float(np.median(s)),'score_sd':float(np.std(s)),'threshold':thr,'alert_count':int(alert.sum()),'alert_rate_pct':float(alert.mean()*100),'alerts_per_1000_events':float(alert.mean()*1000)})
summary=pd.DataFrame(rows); summary.to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Model_Summary.csv',index=False)
scored=test.copy()
for name,(_,_,ss) in scores.items():scored[name+'_score']=ss; scored[name+'_alert']=(ss>=thresholds[name]).astype(np.int8)
scored['reference_model_alert_count']=sum(scored[n+'_alert'] for n in scores); scored.to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Test_Scored.csv',index=False)
meta={'source_file':ZIP.name,'source_total_rows':int(total),'source_unique_patients':len(counts),'eligible_patients_min_12_events':len(elig),'selected_patient_cohort':len(chosen),'selected_cohort_rows':len(df),'modeling_rows':len(model),'modeling_patients':model.DESYNPUF_ID.nunique(),'train_rows':len(train),'validation_rows':len(val),'test_rows':len(test),'train_patients':train.DESYNPUF_ID.nunique(),'validation_patients':val.DESYNPUF_ID.nunique(),'test_patients':test.DESYNPUF_ID.nunique(),'experiment2_feature_scope':'patient-level longitudinal medication-utilization reference behavior; same-drug refill acceleration reserved for Experiment 3','baseline_history':'median of previous 5 patient medication events, minimum 2','threshold_rule':'95th percentile of validation reference scores','thresholds':thresholds,'seed':SEED,'interpretation':'Reference alert burden/stability only. No clinical false-positive rate or misuse prevalence can be inferred.'}
(OUT/'MedPulse_Experiment2_ActualCMS_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
pd.DataFrame({'feature':FEATURES,'train_median':[med[c] for c in FEATURES]}).to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Imputation_Medians.csv',index=False)
joblib.dump({'iso':iso,'oc':oc,'ae':ae,'scaler':sc,'features':FEATURES,'medians':med,'thresholds':thresholds},OUT/'MedPulse_Experiment2_ModelBundle.joblib')
train.to_csv(OUT/'MedPulse_Experiment2_Train_Features.csv',index=False)
val.to_csv(OUT/'MedPulse_Experiment2_Validation_Features.csv',index=False)
test.to_csv(OUT/'MedPulse_Experiment2_Test_Features.csv',index=False)
print(summary.to_string(index=False)); print(json.dumps(meta,indent=2))
