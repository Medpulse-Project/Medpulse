from pathlib import Path
import pandas as pd, numpy as np, json, warnings
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor

ZIP=Path('/mnt/data/DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip')
OUT=Path('/mnt/data/MedPulse_Experiment2_ActualCMS')
OUT.mkdir(exist_ok=True)
SEED=436; RNG=np.random.default_rng(SEED); COHORT_PATIENTS=4000; MIN_EVENTS=12; CHUNK=500000
# patient counts full file
counts={}; total=0
for ch in pd.read_csv(ZIP,compression='zip',usecols=['DESYNPUF_ID'],dtype={'DESYNPUF_ID':'string'},chunksize=CHUNK):
    total+=len(ch); vc=ch['DESYNPUF_ID'].value_counts()
    for k,v in vc.items(): counts[k]=counts.get(k,0)+int(v)
elig=np.array(sorted([k for k,v in counts.items() if v>=MIN_EVENTS]))
chosen=np.sort(RNG.choice(elig,size=min(COHORT_PATIENTS,len(elig)),replace=False)); chosen_set=set(chosen.tolist())
# load complete histories for selected patients
use=['DESYNPUF_ID','PDE_ID','SRVC_DT','PROD_SRVC_ID','QTY_DSPNSD_NUM','DAYS_SUPLY_NUM']
parts=[]
for ch in pd.read_csv(ZIP,compression='zip',usecols=use,dtype={'DESYNPUF_ID':'string','PDE_ID':'string','PROD_SRVC_ID':'string'},chunksize=CHUNK):
    q=ch[ch['DESYNPUF_ID'].isin(chosen_set)]
    if len(q): parts.append(q)
df=pd.concat(parts,ignore_index=True)
df['event_date']=pd.to_datetime(df['SRVC_DT'].astype('string').str.replace(r'\.0$','',regex=True),format='%Y%m%d',errors='coerce')
df['PROD_SRVC_ID']=df['PROD_SRVC_ID'].astype('string').str.replace(r'\.0$','',regex=True).str.zfill(11)
for c in ['QTY_DSPNSD_NUM','DAYS_SUPLY_NUM']: df[c]=pd.to_numeric(df[c],errors='coerce')
df=df.dropna(subset=['DESYNPUF_ID','PDE_ID','event_date','PROD_SRVC_ID','DAYS_SUPLY_NUM'])
df=df[df['DAYS_SUPLY_NUM']>0].drop_duplicates('PDE_ID')
# drug-group temporal features
sortcols=['DESYNPUF_ID','PROD_SRVC_ID','event_date','PDE_ID']; df=df.sort_values(sortcols).reset_index(drop=True)
g=df.groupby(['DESYNPUF_ID','PROD_SRVC_ID'],sort=False)
df['previous_event_date']=g['event_date'].shift(1); df['previous_days_supply']=g['DAYS_SUPLY_NUM'].shift(1)
df['refill_gap_days']=(df['event_date']-df['previous_event_date']).dt.days
df['expected_end_date']=df['previous_event_date']+pd.to_timedelta(df['previous_days_supply'],unit='D')
df['days_early']=(df['expected_end_date']-df['event_date']).dt.days.clip(lower=0)
df['supply_overlap_days']=df['days_early']; df['refill_ratio']=df['refill_gap_days']/df['previous_days_supply'].replace(0,np.nan)
df['qty_per_day']=df['QTY_DSPNSD_NUM']/df['DAYS_SUPLY_NUM'].replace(0,np.nan)
# fixed-history baseline: median of previous up to 3 same-drug observations, no future leakage
def lag3_median(s):
    a=s.to_numpy(dtype=float); out=np.full(len(a),np.nan)
    for i in range(len(a)):
        hist=a[max(0,i-3):i]; hist=hist[np.isfinite(hist)]
        if len(hist)>=2: out[i]=np.median(hist)
    return pd.Series(out,index=s.index)
df['baseline_refill_gap_median']=g['refill_gap_days'].transform(lag3_median)
df['baseline_qty_day_median']=g['qty_per_day'].transform(lag3_median)
df['refill_gap_drift_ratio']=df['refill_gap_days']/df['baseline_refill_gap_median'].replace(0,np.nan)
df['dose_intensity_drift_ratio']=df['qty_per_day']/df['baseline_qty_day_median'].replace(0,np.nan)
# rolling patient features, efficient searchsorted + small-window distinct drug
patient_sorted=df.sort_values(['DESYNPUF_ID','event_date','PDE_ID']).copy()
f30=np.zeros(len(patient_sorted),dtype=np.int16); f60=np.zeros(len(patient_sorted),dtype=np.int16); d30=np.zeros(len(patient_sorted),dtype=np.int16)
pos=0
for pid,sub in patient_sorted.groupby('DESYNPUF_ID',sort=False):
    n=len(sub); dates=sub['event_date'].values.astype('datetime64[D]').astype('int64'); drugs=sub['PROD_SRVC_ID'].astype(str).to_numpy()
    left30=np.searchsorted(dates,dates-30,side='left'); left60=np.searchsorted(dates,dates-60,side='left')
    f30[pos:pos+n]=np.arange(n)-left30+1; f60[pos:pos+n]=np.arange(n)-left60+1
    for j in range(n): d30[pos+j]=len(set(drugs[left30[j]:j+1]))
    pos+=n
patient_sorted['fills_30d']=f30; patient_sorted['fills_60d']=f60; patient_sorted['distinct_drugs_30d']=d30
roll=patient_sorted[['PDE_ID','fills_30d','fills_60d','distinct_drugs_30d']]
df=df.merge(roll,on='PDE_ID',how='left')
FEATURES=['refill_gap_days','days_early','refill_ratio','supply_overlap_days','qty_per_day','fills_30d','fills_60d','distinct_drugs_30d','baseline_refill_gap_median','baseline_qty_day_median','refill_gap_drift_ratio','dose_intensity_drift_ratio']
model=df.loc[df[FEATURES].notna().sum(axis=1)>=5,['DESYNPUF_ID','PDE_ID','event_date']+FEATURES].copy()
# split patient-level
pids=np.array(sorted(model.DESYNPUF_ID.unique())); RNG.shuffle(pids); a=int(.6*len(pids)); b=int(.8*len(pids)); s0,s1,s2=set(pids[:a]),set(pids[a:b]),set(pids[b:])
train=model[model.DESYNPUF_ID.isin(s0)].copy(); val=model[model.DESYNPUF_ID.isin(s1)].copy(); test=model[model.DESYNPUF_ID.isin(s2)].copy()
med={c:(float(train[c].median()) if train[c].notna().any() else 0.0) for c in FEATURES}
def X(part):
    z=part[FEATURES].copy(); miss=z.isna().astype(np.float32)
    for c in FEATURES: z[c]=z[c].replace([np.inf,-np.inf],np.nan).fillna(med[c])
    return np.hstack([z.to_numpy(np.float32),miss.to_numpy(np.float32)])
Xtr0,Xv0,Xt0=X(train),X(val),X(test); scaler=RobustScaler(); Xtr=scaler.fit_transform(Xtr0); Xv=scaler.transform(Xv0); Xt=scaler.transform(Xt0)
def samp(A,n):
    if len(A)<=n:return A
    return A[RNG.choice(len(A),size=n,replace=False)]
iso=IsolationForest(n_estimators=250,max_samples=30000,random_state=SEED,n_jobs=-1).fit(samp(Xtr,100000))
iso_s=(-iso.score_samples(Xtr),-iso.score_samples(Xv),-iso.score_samples(Xt))
oc=OneClassSVM(kernel='rbf',gamma='scale',nu=.05,cache_size=1536).fit(samp(Xtr,8000))
oc_s=(-oc.decision_function(Xtr).ravel(),-oc.decision_function(Xv).ravel(),-oc.decision_function(Xt).ravel())
Xa=samp(Xtr,50000); ae=MLPRegressor(hidden_layer_sizes=(32,8,32),activation='relu',solver='adam',alpha=1e-4,batch_size=256,max_iter=120,early_stopping=True,validation_fraction=.1,n_iter_no_change=10,random_state=SEED)
with warnings.catch_warnings(): warnings.simplefilter('ignore'); ae.fit(Xa,Xa)
def aes(A):
    out=[]
    for i in range(0,len(A),50000):
        q=A[i:i+50000]; r=ae.predict(q); out.append(np.mean((q-r)**2,axis=1))
    return np.concatenate(out)
ae_s=(aes(Xtr),aes(Xv),aes(Xt))
scores={'IsolationForest':iso_s,'OneClassSVM':oc_s,'Autoencoder':ae_s}; thresholds={k:float(np.quantile(v[1],.95)) for k,v in scores.items()}
rows=[]
for name,(st,sv,ss) in scores.items():
    thr=thresholds[name]
    for split,s,part in [('Train',st,train),('Validation',sv,val),('Test',ss,test)]:
        alert=s>=thr; rows.append({'model':name,'split':split,'rows':len(part),'patients':part.DESYNPUF_ID.nunique(),'score_mean':float(np.mean(s)),'score_median':float(np.median(s)),'score_sd':float(np.std(s)),'threshold':thr,'alert_count':int(alert.sum()),'alert_rate_pct':float(alert.mean()*100),'alerts_per_1000_events':float(alert.mean()*1000)})
summary=pd.DataFrame(rows); summary.to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Model_Summary.csv',index=False)
scored=test[['DESYNPUF_ID','PDE_ID','event_date']+FEATURES].copy()
for name,(_,_,ss) in scores.items(): scored[name+'_score']=ss; scored[name+'_alert']=(ss>=thresholds[name]).astype(np.int8)
scored['reference_model_alert_count']=sum(scored[n+'_alert'] for n in scores); scored.to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Test_Scored.csv',index=False)
meta={'source_file':ZIP.name,'source_total_rows':int(total),'source_unique_patients':len(counts),'eligible_patients_min_12_events':len(elig),'cohort_sampling':'reproducible random patient-level cohort retaining complete selected beneficiary histories','selected_cohort_patients':len(chosen),'selected_cohort_rows':len(df),'modeling_rows':len(model),'modeling_patients':model.DESYNPUF_ID.nunique(),'train_patients':train.DESYNPUF_ID.nunique(),'validation_patients':val.DESYNPUF_ID.nunique(),'test_patients':test.DESYNPUF_ID.nunique(),'baseline_history':'median of previous up to 3 same-drug observations; minimum 2 prior values','threshold_rule':'95th percentile of validation reference scores','thresholds':thresholds,'seed':SEED,'interpretation':'Reference alert burden only; not clinical false-positive rate because DE-SynPUF has no confirmed misuse ground truth.'}
(OUT/'MedPulse_Experiment2_ActualCMS_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
pd.DataFrame({'feature':FEATURES,'train_median':[med[c] for c in FEATURES]}).to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Imputation_Medians.csv',index=False)
print(summary.to_string(index=False)); print(json.dumps(meta,indent=2))
