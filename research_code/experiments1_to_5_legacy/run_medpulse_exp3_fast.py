from pathlib import Path
import pandas as pd, numpy as np, json, joblib
E2=Path('/mnt/data/MedPulse_Experiment2_ActualCMS_PatientLevel'); OUT=Path('/mnt/data/MedPulse_Experiment3_ActualCMS'); OUT.mkdir(exist_ok=True)
b=joblib.load(E2/'MedPulse_Experiment2_ModelBundle.joblib'); iso,oc,ae,sc=b['iso'],b['oc'],b['ae'],b['scaler']; FEATURES=b['features']; med=b['medians']; thresholds=b['thresholds']
test=pd.read_csv(E2/'MedPulse_Experiment2_Test_Features.csv',parse_dates=['event_date'])

def matrix(df):
    z=df[FEATURES].replace([np.inf,-np.inf],np.nan).copy(); miss=z.isna().astype(np.float32)
    for c in FEATURES: z[c]=z[c].fillna(med[c])
    return sc.transform(np.hstack([z.to_numpy(np.float32),miss.to_numpy(np.float32)]))

def make_event(history,ratio,pde_id,scenario,severity,step,run_id):
    h=history.sort_values('event_date'); a=h.iloc[-1]; days=float(a.DAYS_SUPLY_NUM); qty=float(a.QTY_DSPNSD_NUM); gap=max(1,int(round(days*ratio))); dt=a.event_date+pd.Timedelta(days=gap)
    w30=h[(h.event_date>=dt-pd.Timedelta(days=30))&(h.event_date<=dt)]; w60=h[(h.event_date>=dt-pd.Timedelta(days=60))&(h.event_date<=dt)]
    rg=pd.to_numeric(h.inter_event_gap_days,errors='coerce').dropna().tail(5); rq=pd.to_numeric(h.qty_per_day,errors='coerce').dropna().tail(5)
    qpd=qty/days; bg=float(rg.median()) if len(rg)>=2 else np.nan; bq=float(rq.median()) if len(rq)>=2 else np.nan
    return {'DESYNPUF_ID':a.DESYNPUF_ID,'PDE_ID':pde_id,'event_date':dt,'PROD_SRVC_ID':a.PROD_SRVC_ID,'inter_event_gap_days':gap,'DAYS_SUPLY_NUM':days,'QTY_DSPNSD_NUM':qty,'qty_per_day':qpd,'fills_30d':len(w30)+1,'fills_60d':len(w60)+1,'distinct_drugs_30d':len(set(w30.PROD_SRVC_ID.astype(str).tolist()+[str(a.PROD_SRVC_ID)])),'baseline_inter_event_gap_median':bg,'baseline_qty_day_median':bq,'inter_event_gap_drift_ratio':gap/bgap if (bgap:=bg)==bgap and bgap!=0 else np.nan,'qty_day_drift_ratio':qpd/bq if bq==bq and bq!=0 else np.nan,'designed_refill_ratio':ratio,'rule_alert':int(ratio<.75),'scenario_type':scenario,'scenario_severity':severity,'scenario_step':step,'run_id':run_id,'synthetic_event_flag':1}

def append_hist(h,row):
    cols=['DESYNPUF_ID','PDE_ID','event_date','PROD_SRVC_ID']+FEATURES
    return pd.concat([h[cols],pd.DataFrame([{c:row.get(c,np.nan) for c in cols}])],ignore_index=True)

patients=sorted(test.DESYNPUF_ID.unique()); rows=[]
# S01 progressive
for pid in patients:
    base=test[test.DESYNPUF_ID==pid].sort_values('event_date').copy()
    if len(base)<5: continue
    h=base.copy(); run=f'{pid}_S01';
    for k,(sev,r) in enumerate([('subtle',.90),('moderate',.80),('high',.70)],1):
        row=make_event(h,r,f'SYN_S01_{pid}_{k}','S01_PROGRESSIVE_EARLY_REFILL',sev,k,run); rows.append(row); h=append_hist(h,row)
# S02 repeated fixed overlap
for pid in patients:
    base=test[test.DESYNPUF_ID==pid].sort_values('event_date').copy()
    if len(base)<5: continue
    for sev,r in [('subtle',.90),('moderate',.80),('high',.70)]:
        h=base.copy(); run=f'{pid}_S02_{sev}'
        for k in range(1,4):
            row=make_event(h,r,f'SYN_S02_{pid}_{sev}_{k}','S02_REPEATED_SUPPLY_OVERLAP',sev,k,run); rows.append(row); h=append_hist(h,row)

events=pd.DataFrame(rows)
X=matrix(events)
scoremap={'IsolationForest':-iso.score_samples(X),'OneClassSVM':-oc.decision_function(X).ravel()}
r=ae.predict(X); scoremap['Autoencoder']=np.mean((X-r)**2,axis=1)
for n,s in scoremap.items(): events[n+'_score']=s; events[n+'_alert']=(s>=thresholds[n]).astype(int)
events['MedPulse_any_alert']=events[[n+'_alert' for n in scoremap]].max(axis=1); events['MedPulse_2of3_alert']=(events[[n+'_alert' for n in scoremap]].sum(axis=1)>=2).astype(int)

# Detection summaries
runs=[]
# S01 cumulative by stage
for pid,g in events[events.scenario_type=='S01_PROGRESSIVE_EARLY_REFILL'].groupby('DESYNPUF_ID'):
    g=g.sort_values('scenario_step')
    for stage,(sev,_) in enumerate([('subtle',.90),('moderate',.80),('high',.70)],1):
        sub=g[g.scenario_step<=stage]
        for det,col in [('IsolationForest','IsolationForest_alert'),('OneClassSVM','OneClassSVM_alert'),('Autoencoder','Autoencoder_alert'),('MedPulse_any','MedPulse_any_alert'),('MedPulse_2of3','MedPulse_2of3_alert'),('RuleBaseline','rule_alert')]:
            arr=sub[col].to_numpy(); hit=np.where(arr==1)[0]
            runs.append({'patient_id':pid,'scenario_type':'S01_PROGRESSIVE_EARLY_REFILL','severity':sev,'detector':det,'detected':int(len(hit)>0),'first_detection_step':int(hit[0]+1) if len(hit) else np.nan})
# S02 all 3 events per severity
for (pid,sev),g in events[events.scenario_type=='S02_REPEATED_SUPPLY_OVERLAP'].groupby(['DESYNPUF_ID','scenario_severity']):
    g=g.sort_values('scenario_step')
    for det,col in [('IsolationForest','IsolationForest_alert'),('OneClassSVM','OneClassSVM_alert'),('Autoencoder','Autoencoder_alert'),('MedPulse_any','MedPulse_any_alert'),('MedPulse_2of3','MedPulse_2of3_alert'),('RuleBaseline','rule_alert')]:
        arr=g[col].to_numpy(); hit=np.where(arr==1)[0]
        runs.append({'patient_id':pid,'scenario_type':'S02_REPEATED_SUPPLY_OVERLAP','severity':sev,'detector':det,'detected':int(len(hit)>0),'first_detection_step':int(hit[0]+1) if len(hit) else np.nan})
runs=pd.DataFrame(runs)
agg=runs.groupby(['scenario_type','severity','detector']).agg(patients=('patient_id','nunique'),detection_rate_pct=('detected',lambda s:100*s.mean()),median_first_detection_step=('first_detection_step','median')).reset_index()
# Compare ensembles vs rule
comp=[]
for (pid,scn,sev),g in runs.groupby(['patient_id','scenario_type','severity']):
    d={x.detector:x for x in g.itertuples()}; rule=d['RuleBaseline']
    for name in ['MedPulse_any','MedPulse_2of3']:
        m=d[name]
        if m.detected and rule.detected:
            lead=rule.first_detection_step-m.first_detection_step; rel='earlier' if lead>0 else ('same' if lead==0 else 'later')
        elif m.detected and not rule.detected: lead=np.nan; rel='model_only_no_rule_alert'
        elif not m.detected and rule.detected: lead=np.nan; rel='rule_only'
        else: lead=np.nan; rel='neither'
        comp.append({'patient_id':pid,'scenario_type':scn,'severity':sev,'medpulse_definition':name,'medpulse_detected':m.detected,'rule_detected':rule.detected,'medpulse_first_step':m.first_detection_step,'rule_first_step':rule.first_detection_step,'lead_events_if_both':lead,'comparison':rel})
comp=pd.DataFrame(comp)
compagg=comp.groupby(['scenario_type','severity','medpulse_definition']).agg(patients=('patient_id','nunique'),medpulse_detection_rate_pct=('medpulse_detected',lambda s:100*s.mean()),rule_detection_rate_pct=('rule_detected',lambda s:100*s.mean()),model_only_no_rule_pct=('comparison',lambda s:100*(s=='model_only_no_rule_alert').mean()),earlier_when_both_pct=('comparison',lambda s:100*(s=='earlier').mean()),same_when_both_pct=('comparison',lambda s:100*(s=='same').mean()),rule_only_pct=('comparison',lambda s:100*(s=='rule_only').mean())).reset_index()

events.to_csv(OUT/'MedPulse_Experiment3_Injected_Events_Scored.csv',index=False); runs.to_csv(OUT/'MedPulse_Experiment3_Detection_Detail.csv',index=False); agg.to_csv(OUT/'MedPulse_Experiment3_Aggregated_Results.csv',index=False); comp.to_csv(OUT/'MedPulse_Experiment3_vs_Rule_Detail.csv',index=False); compagg.to_csv(OUT/'MedPulse_Experiment3_vs_Rule_Summary.csv',index=False)
meta={'source':'Held-out 200-beneficiary CMS DE-SynPUF Experiment 2 test cohort','frozen_thresholds':thresholds,'S01':'progressive refill ratios 0.90, 0.80, 0.70','S02':'3 repeated fills at ratio 0.90, 0.80, or 0.70','rule_baseline':'refill ratio < 0.75','primary_ensemble':'any of three anomaly models','sensitivity_ensemble':'2 of 3 anomaly models','interpretation':'controlled synthetic injection; not clinical misuse'}
(OUT/'MedPulse_Experiment3_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(agg.to_string(index=False)); print('\nVS RULE\n'); print(compagg.to_string(index=False))
