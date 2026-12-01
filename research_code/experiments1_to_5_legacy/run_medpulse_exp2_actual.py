from pathlib import Path
import pandas as pd, numpy as np, json, time, warnings
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor

ZIP=Path('/mnt/data/DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip')
OUT=Path('/mnt/data/MedPulse_Experiment2_ActualCMS')
OUT.mkdir(exist_ok=True)
SEED=436
RNG=np.random.default_rng(SEED)
COHORT_PATIENTS=12000
MIN_EVENTS=12
CHUNK=400000

# Pass 1: patient counts from entire official Sample 1 file
counts={}
rows_total=0
for ch in pd.read_csv(ZIP, compression='zip', usecols=['DESYNPUF_ID'], dtype={'DESYNPUF_ID':'string'}, chunksize=CHUNK):
    rows_total += len(ch)
    vc=ch['DESYNPUF_ID'].value_counts()
    for k,v in vc.items(): counts[k]=counts.get(k,0)+int(v)
print('total rows',rows_total,'patients',len(counts), flush=True)
elig=np.array(sorted([k for k,v in counts.items() if v>=MIN_EVENTS]))
if len(elig)>COHORT_PATIENTS:
    chosen=np.sort(RNG.choice(elig,size=COHORT_PATIENTS,replace=False))
else:
    chosen=elig
chosen_set=set(chosen.tolist())
print('eligible',len(elig),'chosen',len(chosen), flush=True)

# Pass 2: load all events for cohort
use=['DESYNPUF_ID','PDE_ID','SRVC_DT','PROD_SRVC_ID','QTY_DSPNSD_NUM','DAYS_SUPLY_NUM']
parts=[]
for i,ch in enumerate(pd.read_csv(ZIP,compression='zip',usecols=use,dtype={'DESYNPUF_ID':'string','PDE_ID':'string','PROD_SRVC_ID':'string'},chunksize=CHUNK)):
    sub=ch[ch['DESYNPUF_ID'].isin(chosen_set)].copy()
    if len(sub): parts.append(sub)
    if i%4==0: print('chunk',i,'kept',sum(len(x) for x in parts), flush=True)
df=pd.concat(parts,ignore_index=True)
print('cohort rows',len(df), flush=True)

# Clean
rawdate=df['SRVC_DT'].astype('string').str.replace(r'\.0$','',regex=True)
df['event_date']=pd.to_datetime(rawdate,format='%Y%m%d',errors='coerce')
df['QTY_DSPNSD_NUM']=pd.to_numeric(df['QTY_DSPNSD_NUM'],errors='coerce')
df['DAYS_SUPLY_NUM']=pd.to_numeric(df['DAYS_SUPLY_NUM'],errors='coerce')
df['PROD_SRVC_ID']=df['PROD_SRVC_ID'].astype('string').str.replace(r'\.0$','',regex=True).str.zfill(11)
df=df.dropna(subset=['DESYNPUF_ID','PDE_ID','event_date','PROD_SRVC_ID','DAYS_SUPLY_NUM'])
df=df[df['DAYS_SUPLY_NUM']>0].drop_duplicates('PDE_ID')

# Drug-level refill features
df=df.sort_values(['DESYNPUF_ID','PROD_SRVC_ID','event_date','PDE_ID']).reset_index(drop=True)
g=df.groupby(['DESYNPUF_ID','PROD_SRVC_ID'],sort=False)
df['previous_event_date']=g['event_date'].shift(1)
df['previous_days_supply']=g['DAYS_SUPLY_NUM'].shift(1)
df['refill_gap_days']=(df['event_date']-df['previous_event_date']).dt.days
df['expected_end_date']=df['previous_event_date']+pd.to_timedelta(df['previous_days_supply'],unit='D')
df['days_early']=(df['expected_end_date']-df['event_date']).dt.days.clip(lower=0)
df['supply_overlap_days']=df['days_early']
df['refill_ratio']=df['refill_gap_days']/df['previous_days_supply'].replace(0,np.nan)
df['qty_per_day']=df['QTY_DSPNSD_NUM']/df['DAYS_SUPLY_NUM'].replace(0,np.nan)
# expanding historical medians, shifted
# transform can be expensive but manageable cohort
for src,new in [('refill_gap_days','baseline_refill_gap_median'),('qty_per_day','baseline_qty_day_median')]:
    df[new]=g[src].transform(lambda s: s.shift(1).expanding(min_periods=2).median())
df['refill_gap_drift_ratio']=df['refill_gap_days']/df['baseline_refill_gap_median'].replace(0,np.nan)
df['dose_intensity_drift_ratio']=df['qty_per_day']/df['baseline_qty_day_median'].replace(0,np.nan)

# Patient rolling counts using efficient two-pointer loops
# Sort by patient/date once
by=df.sort_values(['DESYNPUF_ID','event_date','PDE_ID']).copy()
by['fills_30d']=0; by['fills_60d']=0; by['distinct_drugs_30d']=0
for n,(pid,idxs) in enumerate(by.groupby('DESYNPUF_ID',sort=False).groups.items()):
    idx=np.array(list(idxs))
    dates=by.loc[idx,'event_date'].values.astype('datetime64[D]').astype('int64')
    drugs=by.loc[idx,'PROD_SRVC_ID'].astype(str).to_numpy()
    f30=np.empty(len(idx),dtype=np.int16); f60=np.empty(len(idx),dtype=np.int16); dd=np.empty(len(idx),dtype=np.int16)
    l30=l60=0
    for j,d in enumerate(dates):
        while dates[l30] < d-30: l30+=1
        while dates[l60] < d-60: l60+=1
        f30[j]=j-l30+1; f60[j]=j-l60+1
        dd[j]=len(set(drugs[l30:j+1]))
    by.loc[idx,'fills_30d']=f30; by.loc[idx,'fills_60d']=f60; by.loc[idx,'distinct_drugs_30d']=dd
    if n and n%3000==0: print('rolling patients',n,flush=True)
# merge rolling columns back on PDE_ID
roll=by[['PDE_ID','fills_30d','fills_60d','distinct_drugs_30d']]
df=df.drop(columns=['fills_30d','fills_60d','distinct_drugs_30d'],errors='ignore').merge(roll,on='PDE_ID',how='left')

FEATURES=['refill_gap_days','days_early','refill_ratio','supply_overlap_days','qty_per_day','fills_30d','fills_60d','distinct_drugs_30d','baseline_refill_gap_median','baseline_qty_day_median','refill_gap_drift_ratio','dose_intensity_drift_ratio']
# Keep events with useful longitudinal content
mask=df[FEATURES].notna().sum(axis=1)>=5
model=df.loc[mask,['DESYNPUF_ID','PDE_ID','event_date']+FEATURES].copy()
print('model rows',len(model),'model patients',model.DESYNPUF_ID.nunique(),flush=True)

# split by patient 60/20/20
pids=np.array(sorted(model['DESYNPUF_ID'].unique()))
RNG.shuffle(pids)
n=len(pids); a=int(.6*n); b=int(.8*n)
sets=[set(pids[:a]),set(pids[a:b]),set(pids[b:])]
train=model[model.DESYNPUF_ID.isin(sets[0])].copy(); val=model[model.DESYNPUF_ID.isin(sets[1])].copy(); test=model[model.DESYNPUF_ID.isin(sets[2])].copy()

# impute + missing indicators + scale
med={c:(float(train[c].median()) if train[c].notna().any() else 0.0) for c in FEATURES}
def mat(part):
    z=part[FEATURES].copy()
    miss=z.isna().astype(np.int8); miss.columns=[c+'_missing' for c in FEATURES]
    for c in FEATURES:
        z[c]=z[c].replace([np.inf,-np.inf],np.nan).fillna(med[c])
    return np.hstack([z.to_numpy(dtype=np.float32),miss.to_numpy(dtype=np.float32)])
Xtr0,Xv0,Xt0=mat(train),mat(val),mat(test)
sc=RobustScaler(); Xtr=sc.fit_transform(Xtr0); Xv=sc.transform(Xv0); Xt=sc.transform(Xt0)

# Sample train rows for computational feasibility but score all validation/test
# Fixed random seeds make this reproducible.
def sample_rows(X,nmax):
    if len(X)<=nmax:return X
    ix=RNG.choice(len(X),size=nmax,replace=False); return X[ix]

iso=IsolationForest(n_estimators=300,max_samples=50000,contamination='auto',random_state=SEED,n_jobs=-1)
iso.fit(sample_rows(Xtr,150000))
iso_tr=-iso.score_samples(Xtr); iso_v=-iso.score_samples(Xv); iso_t=-iso.score_samples(Xt)
print('iso done',flush=True)

oc=OneClassSVM(kernel='rbf',gamma='scale',nu=.05,cache_size=2048)
oc.fit(sample_rows(Xtr,12000))
oc_tr=-oc.decision_function(Xtr).ravel(); oc_v=-oc.decision_function(Xv).ravel(); oc_t=-oc.decision_function(Xt).ravel()
print('ocsvm done',flush=True)

# Autoencoder via MLP bottleneck. Fit to capped training sample.
Xa=sample_rows(Xtr,80000)
d=Xtr.shape[1]; ae=MLPRegressor(hidden_layer_sizes=(32,8,32),activation='relu',solver='adam',alpha=1e-4,batch_size=256,learning_rate_init=1e-3,max_iter=150,early_stopping=True,validation_fraction=.1,n_iter_no_change=12,random_state=SEED)
with warnings.catch_warnings():
    warnings.simplefilter('ignore'); ae.fit(Xa,Xa)
def aes(X,batch=100000):
    out=[]
    for i in range(0,len(X),batch):
        q=X[i:i+batch]; r=ae.predict(q); out.append(np.mean((q-r)**2,axis=1))
    return np.concatenate(out)
ae_tr=aes(Xtr); ae_v=aes(Xv); ae_t=aes(Xt)
print('ae done',flush=True)

scores={'IsolationForest':(iso_tr,iso_v,iso_t),'OneClassSVM':(oc_tr,oc_v,oc_t),'Autoencoder':(ae_tr,ae_v,ae_t)}
thresholds={k:float(np.quantile(v[1],.95)) for k,v in scores.items()}
rows=[]
for name,(st,sv,ss) in scores.items():
    thr=thresholds[name]
    for split,scoreset,part in [('Train',st,train),('Validation',sv,val),('Test',ss,test)]:
        alert=scoreset>=thr
        rows.append({'model':name,'split':split,'rows':len(part),'patients':part.DESYNPUF_ID.nunique(),'score_mean':float(np.mean(scoreset)),'score_median':float(np.median(scoreset)),'score_sd':float(np.std(scoreset)),'threshold':thr,'alert_count':int(alert.sum()),'alert_rate_pct':float(alert.mean()*100),'alerts_per_1000_events':float(alert.mean()*1000)})
summary=pd.DataFrame(rows)
summary.to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Model_Summary.csv',index=False)

scored=test[['DESYNPUF_ID','PDE_ID','event_date']+FEATURES].copy()
for name,(_,_,ss) in scores.items():
    scored[name+'_score']=ss; scored[name+'_alert']=(ss>=thresholds[name]).astype(np.int8)
scored['reference_model_alert_count']=sum(scored[n+'_alert'] for n in scores)
scored.to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Test_Scored.csv',index=False)

# Cohort info
meta={'source_file':ZIP.name,'source_total_rows':int(rows_total),'source_unique_patients':int(len(counts)),'eligible_patients_min_12_events':int(len(elig)),'selected_cohort_patients':int(len(chosen)),'selected_cohort_rows_after_cleaning':int(len(df)),'modeling_rows':int(len(model)),'modeling_patients':int(model.DESYNPUF_ID.nunique()),'split_train_patients':int(train.DESYNPUF_ID.nunique()),'split_validation_patients':int(val.DESYNPUF_ID.nunique()),'split_test_patients':int(test.DESYNPUF_ID.nunique()),'threshold_rule':'95th percentile of validation reference score','thresholds':thresholds,'seed':SEED,'terminology':'Unmodified/reference behavior; not clinically proven normal. Alert rate is baseline alert burden, not false-positive rate.'}
(OUT/'MedPulse_Experiment2_ActualCMS_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
model[['DESYNPUF_ID','PDE_ID','event_date']+FEATURES].to_csv(OUT/'MedPulse_Experiment2_ActualCMS_Feature_Cohort.csv',index=False)
summary.to_string(open(OUT/'summary.txt','w'),index=False)
print(summary.to_string(index=False),flush=True)
print(json.dumps(meta,indent=2),flush=True)
