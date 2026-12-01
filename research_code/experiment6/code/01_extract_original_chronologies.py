"""Extract true (synthetic CMS) dated PDE histories for the exact archived 1,000 beneficiaries."""
from pathlib import Path
import zipfile,io
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
FILES=ROOT/'input'
ids=set()
for s in ['Train','Validation','Test']:
 p=ROOT/'input'/f'MedPulse_Experiment2_{s}_Features.csv'
 if not p.exists():
  with zipfile.ZipFile('/mnt/data/MedPulse_Complete_Research_Archive(1).zip') as z:
   member=f'MedPulse_All_Files/03_Experiment_2/MedPulse_Experiment2_{s}_Features.csv'
   p.write_bytes(z.read(member))
 df=pd.read_csv(p,usecols=['DESYNPUF_ID'],dtype={'DESYNPUF_ID':'string'})
 print(s,df['DESYNPUF_ID'].nunique(),len(df),flush=True)
 ids |= set(df['DESYNPUF_ID'].dropna().astype(str))
assert len(ids)==1000,len(ids)
rawzip='/mnt/data/MedPulse_Complete_Research_Archive(1).zip'
rawpath='MedPulse_All_Files/00_Raw_Data/DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip'
chunks=[]; scanned=0
with zipfile.ZipFile(rawzip) as zouter:
 with zipfile.ZipFile(io.BytesIO(zouter.read(rawpath))) as z:
  with z.open(z.namelist()[0]) as f:
   for i,chunk in enumerate(pd.read_csv(f, chunksize=250000,dtype={'DESYNPUF_ID':'string','PDE_ID':'string','PROD_SRVC_ID':'string'},low_memory=False)):
    scanned += len(chunk)
    x=chunk[chunk.DESYNPUF_ID.isin(ids)].copy()
    if len(x): chunks.append(x)
    if i%4==0: print(f'{scanned:,} scanned, {sum(len(x) for x in chunks):,} retained',flush=True)
cohort=pd.concat(chunks,ignore_index=True)
cohort['date']=pd.to_datetime(cohort['SRVC_DT'].astype(str),format='%Y%m%d',errors='coerce')
cohort['qty']=pd.to_numeric(cohort.QTY_DSPNSD_NUM,errors='coerce')
cohort['supply']=pd.to_numeric(cohort.DAYS_SUPLY_NUM,errors='coerce')
cohort=cohort.sort_values(['DESYNPUF_ID','date','PDE_ID'],kind='stable').reset_index(drop=True)
cohort[['DESYNPUF_ID','PDE_ID','date','PROD_SRVC_ID','qty','supply']].to_csv(ROOT/'input'/'cms_1000_original_event_sequences.csv',index=False)
print('ROWS',len(cohort),'PATIENTS',cohort.DESYNPUF_ID.nunique(),'RANGE',cohort.date.min(),cohort.date.max())
print('events/patient',cohort.groupby('DESYNPUF_ID').size().describe(percentiles=[.1,.25,.5,.75,.9]).to_string())
print('supply summary',cohort.supply.describe(percentiles=[.05,.25,.5,.75,.95]).to_string())
print('qty summary',cohort.qty.describe(percentiles=[.05,.25,.5,.75,.95]).to_string())
print('drug distinct/patient',cohort.groupby('DESYNPUF_ID').PROD_SRVC_ID.nunique().describe().to_string())
print('supply positive', (cohort.supply>0).mean(),'qty positive',(cohort.qty>0).mean())
assert cohort.DESYNPUF_ID.nunique()==1000
