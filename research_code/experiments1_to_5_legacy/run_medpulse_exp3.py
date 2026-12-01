from pathlib import Path
import pandas as pd, numpy as np, json, warnings
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor

ZIP=Path('/mnt/data/DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip')
OUT=Path('/mnt/data/MedPulse_Experiment3_ActualCMS')
OUT.mkdir(exist_ok=True)
SEED=436; RNG=np.random.default_rng(SEED); N_PAT=1000; MIN_EVENTS=12; CHUNK=500000

# --- reproduce Experiment 2 cohort ---
counts={}; total=0
for ch in pd.read_csv(ZIP,compression='zip',usecols=['DESYNPUF_ID'],dtype={'DESYNPUF_ID':'string'},chunksize=CHUNK):
    total += len(ch)
    vc=ch['DESYNPUF_ID'].value_counts()
    for k,v in vc.items(): counts[k]=counts.get(k,0)+int(v)
elig=np.array(sorted([k for k,v in counts.items() if v>=MIN_EVENTS]))
chosen=np.sort(RNG.choice(elig,size=min(N_PAT,len(elig)),replace=False)); chosen_set=set(chosen.tolist())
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

# --- feature engineering identical to Experiment 2 ---
def engineer(d):
    d=d.sort_values(['DESYNPUF_ID','event_date','PDE_ID']).copy().reset_index(drop=True)
    pg=d.groupby('DESYNPUF_ID',sort=False)
    d['prev_any_rx_date']=pg['event_date'].shift(1)
    d['inter_event_gap_days']=(d['event_date']-d['prev_any_rx_date']).dt.days
    d['qty_per_day']=d['QTY_DSPNSD_NUM']/d['DAYS_SUPLY_NUM'].replace(0,np.nan)
    def prior5med(s): return s.shift(1).rolling(window=5,min_periods=2).median()
    d['baseline_inter_event_gap_median']=pg['inter_event_gap_days'].transform(prior5med)
    d['baseline_qty_day_median']=pg['qty_per_day'].transform(prior5med)
    d['inter_event_gap_drift_ratio']=d['inter_event_gap_days']/d['baseline_inter_event_gap_median'].replace(0,np.nan)
    d['qty_day_drift_ratio']=d['qty_per_day']/d['baseline_qty_day_median'].replace(0,np.nan)
    f30=np.zeros(len(d),dtype=np.int16); f60=np.zeros(len(d),dtype=np.int16); d30=np.zeros(len(d),dtype=np.int16)
    for pid,idxs in d.groupby('DESYNPUF_ID',sort=False).groups.items():
        idx=np.array(list(idxs)); dates=d.loc[idx,'event_date'].values.astype('datetime64[D]').astype('int64'); drugs=d.loc[idx,'PROD_SRVC_ID'].astype(str).to_numpy(); n=len(idx)
        l30=np.searchsorted(dates,dates-30,side='left'); l60=np.searchsorted(dates,dates-60,side='left')
        f30[idx]=np.arange(n)-l30+1; f60[idx]=np.arange(n)-l60+1
        for j in range(n): d30[idx[j]]=len(set(drugs[l30[j]:j+1]))
    d['fills_30d']=f30; d['fills_60d']=f60; d['distinct_drugs_30d']=d30
    return d

base=engineer(df)
FEATURES=['inter_event_gap_days','DAYS_SUPLY_NUM','QTY_DSPNSD_NUM','qty_per_day','fills_30d','fills_60d','distinct_drugs_30d','baseline_inter_event_gap_median','baseline_qty_day_median','inter_event_gap_drift_ratio','qty_day_drift_ratio']
model=base[base[FEATURES].notna().sum(axis=1)>=8][['DESYNPUF_ID','PDE_ID','event_date','PROD_SRVC_ID']+FEATURES].copy()

# exact split from exp2
pids=np.array(sorted(model.DESYNPUF_ID.unique())); RNG.shuffle(pids); a=int(.6*len(pids)); b=int(.8*len(pids)); train_ids=set(pids[:a]); val_ids=set(pids[a:b]); test_ids=set(pids[b:])
train=model[model.DESYNPUF_ID.isin(train_ids)].copy(); val=model[model.DESYNPUF_ID.isin(val_ids)].copy(); test=model[model.DESYNPUF_ID.isin(test_ids)].copy()
med={c:float(train[c].median()) for c in FEATURES}
def mat(part):
    z=part[FEATURES].replace([np.inf,-np.inf],np.nan).copy(); miss=z.isna().astype(np.float32)
    for c in FEATURES: z[c]=z[c].fillna(med[c])
    return np.hstack([z.to_numpy(np.float32),miss.to_numpy(np.float32)])
Xtr0,Xv0=mat(train),mat(val); sc=RobustScaler(); Xtr=sc.fit_transform(Xtr0); Xv=sc.transform(Xv0)
def samp(A,n): return A if len(A)<=n else A[RNG.choice(len(A),size=n,replace=False)]
iso=IsolationForest(n_estimators=200,max_samples=min(20000,len(Xtr)),random_state=SEED,n_jobs=-1).fit(samp(Xtr,50000))
oc=OneClassSVM(kernel='rbf',gamma='scale',nu=.05,cache_size=1024).fit(samp(Xtr,4000))
Xa=samp(Xtr,20000); ae=MLPRegressor(hidden_layer_sizes=(24,6,24),activation='relu',solver='adam',batch_size=256,max_iter=100,early_stopping=True,validation_fraction=.1,n_iter_no_change=10,random_state=SEED)
with warnings.catch_warnings(): warnings.simplefilter('ignore'); ae.fit(Xa,Xa)
def aes(A):
    out=[]
    for i in range(0,len(A),30000):
        q=A[i:i+30000]; r=ae.predict(q); out.append(np.mean((q-r)**2,axis=1))
    return np.concatenate(out)
thresholds={
    'IsolationForest':float(np.quantile(-iso.score_samples(Xv),.95)),
    'OneClassSVM':float(np.quantile(-oc.decision_function(Xv).ravel(),.95)),
    'Autoencoder':float(np.quantile(aes(Xv),.95)),
}

# --- Scenario injection ---
# Use test beneficiaries with sufficient history. For each patient, select a medication event after >=8 prior events.
raw_test=base[base.DESYNPUF_ID.isin(test_ids)].copy()
scenario_rows=[]
scenario_event_rows=[]

# severity: first scenario refill at 90%, 80%, 70% of days supply.
severity_map={'subtle':0.90,'moderate':0.80,'high':0.70}
# S02 uses repeated overlap with same ratios, but preserves original event and adds a second same-medication event.

# choose up to 120 test patients with >=12 raw events
eligible_test=[]
for pid,g in raw_test.groupby('DESYNPUF_ID'):
    g=g.sort_values('event_date')
    if len(g)>=12:
        eligible_test.append(pid)
eligible_test=sorted(eligible_test)[:120]


def score_events(feat_rows):
    z=feat_rows.copy()
    X=sc.transform(mat(z))
    scores={
        'IsolationForest':-iso.score_samples(X),
        'OneClassSVM':-oc.decision_function(X).ravel(),
        'Autoencoder':aes(X),
    }
    out=z.copy()
    for name,s in scores.items():
        out[name+'_score']=s
        out[name+'_alert']=(s>=thresholds[name]).astype(int)
    out['MedPulse_any_alert']=out[[n+'_alert' for n in scores]].max(axis=1)
    return out

for pid in eligible_test:
    orig=raw_test[raw_test.DESYNPUF_ID==pid].sort_values('event_date').copy().reset_index(drop=True)
    # anchor after 8 historical events, choose event with practical days supply
    candidates=orig.iloc[8:].copy()
    candidates=candidates[(candidates.DAYS_SUPLY_NUM>=7)&(candidates.DAYS_SUPLY_NUM<=90)]
    if candidates.empty: continue
    anchor=candidates.iloc[0]
    hist=orig[orig.event_date<=anchor.event_date].copy()
    base_date=anchor.event_date
    drug=anchor.PROD_SRVC_ID
    days=float(anchor.DAYS_SUPLY_NUM)
    qty=float(anchor.QTY_DSPNSD_NUM) if pd.notna(anchor.QTY_DSPNSD_NUM) else 30.0

    for scn in ['S01_PROGRESSIVE_EARLY_REFILL','S02_REPEATED_SUPPLY_OVERLAP']:
        for sev,ratio in severity_map.items():
            syn=hist.copy()
            injected=[]
            prev=base_date
            # progression length: subtle 1 refill, moderate 2, high 3; for S02 always 3 repeated overlap events at the chosen severity
            n_inj={'subtle':1,'moderate':2,'high':3}[sev] if scn.startswith('S01') else 3
            for k in range(1,n_inj+1):
                if scn.startswith('S01'):
                    # progressively stronger within scenario; cap at target severity ratio
                    start_ratio=0.90
                    if n_inj==1: r=ratio
                    else: r=start_ratio - (start_ratio-ratio)*(k/n_inj)
                else:
                    r=ratio
                gap=max(1,int(round(days*r)))
                ev_date=prev+pd.Timedelta(days=gap)
                row=anchor.copy()
                row['PDE_ID']=f'SYN_{pid}_{scn}_{sev}_{k}'
                row['event_date']=ev_date
                row['SRVC_DT']=int(ev_date.strftime('%Y%m%d')) if 'SRVC_DT' in row else np.nan
                row['PROD_SRVC_ID']=drug
                row['QTY_DSPNSD_NUM']=qty
                row['DAYS_SUPLY_NUM']=days
                row['synthetic_injected']=1
                row['scenario_type']=scn
                row['scenario_severity']=sev
                row['scenario_step']=k
                row['target_refill_ratio']=r
                syn=pd.concat([syn,pd.DataFrame([row])],ignore_index=True)
                injected.append(row['PDE_ID'])
                prev=ev_date
            feat=engineer(syn)
            feat['synthetic_injected']=feat['PDE_ID'].astype(str).str.startswith('SYN_').astype(int)
            inj=feat[feat.synthetic_injected==1].copy()
            inj=inj[inj[FEATURES].notna().sum(axis=1)>=8]
            if inj.empty: continue
            scored=score_events(inj[['DESYNPUF_ID','PDE_ID','event_date','PROD_SRVC_ID']+FEATURES])
            # exact refill ratio based on injected design; rule triggers < .75
            scored['designed_refill_ratio']=[float(str(x).split('_')[-1]) if False else np.nan for x in scored.PDE_ID]
            # map by step from original construction
            if scn.startswith('S01'):
                ratios=[]
                for k in range(1,n_inj+1):
                    if n_inj==1: r=ratio
                    else: r=0.90-(0.90-ratio)*(k/n_inj)
                    ratios.append(r)
            else: ratios=[ratio]*n_inj
            scored=scored.sort_values('event_date').reset_index(drop=True)
            scored['designed_refill_ratio']=ratios[:len(scored)]
            scored['rule_alert']=(scored.designed_refill_ratio<0.75).astype(int)
            scored['scenario_type']=scn; scored['scenario_severity']=sev; scored['patient_id']=pid; scored['scenario_step']=np.arange(1,len(scored)+1)
            scenario_event_rows.append(scored)

            # summary per model + rule
            for detector in ['IsolationForest','OneClassSVM','Autoencoder','MedPulse_any','RuleBaseline']:
                if detector=='RuleBaseline': arr=scored['rule_alert'].to_numpy()
                elif detector=='MedPulse_any': arr=scored['MedPulse_any_alert'].to_numpy()
                else: arr=scored[detector+'_alert'].to_numpy()
                hit=np.where(arr==1)[0]
                detected=len(hit)>0
                first_step=int(hit[0]+1) if detected else np.nan
                first_date=scored.loc[hit[0],'event_date'] if detected else pd.NaT
                scenario_rows.append({
                    'patient_id':pid,'scenario_type':scn,'severity':sev,'detector':detector,
                    'detected':int(detected),'first_detection_step':first_step,'first_detection_date':first_date,
                    'scenario_start_date':scored.event_date.min(),'scenario_end_date':scored.event_date.max(),
                    'n_injected_events':len(scored),'target_refill_ratio_final':ratio,
                })

summary_detail=pd.DataFrame(scenario_rows)
events=pd.concat(scenario_event_rows,ignore_index=True) if scenario_event_rows else pd.DataFrame()
# aggregate detection rate and time-to-detection
agg=summary_detail.groupby(['scenario_type','severity','detector']).agg(
    patients=('patient_id','nunique'),
    detection_rate_pct=('detected',lambda s:100*s.mean()),
    median_first_detection_step=('first_detection_step','median'),
).reset_index()

# MedPulse lead time vs rule within same patient/scenario
wide=summary_detail.pivot_table(index=['patient_id','scenario_type','severity'],columns='detector',values=['detected','first_detection_step'],aggfunc='first')
lead_rows=[]
for idx,row in wide.iterrows():
    pid,scn,sev=idx
    rule_det=row.get(('detected','RuleBaseline'),0)
    rule_step=row.get(('first_detection_step','RuleBaseline'),np.nan)
    med_det=row.get(('detected','MedPulse_any'),0)
    med_step=row.get(('first_detection_step','MedPulse_any'),np.nan)
    lead=np.nan
    if med_det==1 and rule_det==1 and pd.notna(rule_step) and pd.notna(med_step): lead=float(rule_step-med_step)
    elif med_det==1 and rule_det==0: lead=np.inf
    lead_rows.append({'patient_id':pid,'scenario_type':scn,'severity':sev,'medpulse_detected':med_det,'rule_detected':rule_det,'medpulse_first_step':med_step,'rule_first_step':rule_step,'lead_events':lead})
lead=pd.DataFrame(lead_rows)

# export
summary_detail.to_csv(OUT/'MedPulse_Experiment3_Detection_Detail.csv',index=False)
agg.to_csv(OUT/'MedPulse_Experiment3_Aggregated_Results.csv',index=False)
events.to_csv(OUT/'MedPulse_Experiment3_Injected_Events_Scored.csv',index=False)
lead.to_csv(OUT/'MedPulse_Experiment3_LeadTime_vs_Rule.csv',index=False)
meta={
    'source_file':ZIP.name,'source_total_rows':int(total),'cohort_patients':len(chosen),'test_patients':len(test_ids),
    'scenario_patients_attempted':len(eligible_test),'scenario_patient_runs':int(summary_detail.patient_id.nunique()),
    'scenarios':['S01_PROGRESSIVE_EARLY_REFILL','S02_REPEATED_SUPPLY_OVERLAP'],
    'severity_refill_ratios':severity_map,'rule_baseline':'designed refill ratio < 0.75',
    'models':['IsolationForest','OneClassSVM','Autoencoder'],'ensemble_rule':'MedPulse_any_alert = any of three model alerts',
    'experiment2_thresholds':thresholds,'seed':SEED,
    'interpretation':'Controlled synthetic injection into held-out CMS DE-SynPUF beneficiary histories; not clinical misuse labels.'
}
(OUT/'MedPulse_Experiment3_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print('\nAGGREGATED RESULTS\n',agg.to_string(index=False))
print('\nLEAD SUMMARY\n',lead.replace(np.inf,np.nan).groupby(['scenario_type','severity']).agg(medpulse_detection_rate=('medpulse_detected','mean'),rule_detection_rate=('rule_detected','mean'),median_finite_lead_events=('lead_events','median')).reset_index().to_string(index=False))
print('\nMETA\n',json.dumps(meta,indent=2))
