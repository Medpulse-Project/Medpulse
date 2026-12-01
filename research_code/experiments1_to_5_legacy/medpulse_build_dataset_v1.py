
"""
MedPulse Dataset v1.0 pipeline
- Loads the real Tawuniya harmonized file.
- Downloads or reads CMS DE-SynPUF Sample 1 PDE.
- Harmonizes CMS into MedPulse schema.
- Engineers longitudinal refill/drift features.
- Generates controlled synthetic scenarios S01-S10 with strict provenance.
- Exports integrated Dataset v1.0.

IMPORTANT:
Synthetic scenario labels are experimental/proxy labels, NOT confirmed medication misuse.
"""
from pathlib import Path
import argparse, zipfile, io, re, uuid, hashlib
import numpy as np
import pandas as pd
import requests

CMS_URL = "https://downloads.cms.gov/files/DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip"
CMS_ZIP_NAME = "DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip"

PDE_EXPECTED = [
    "DESYNPUF_ID","PDE_ID","SRVC_DT","PROD_SRVC_ID",
    "QTY_DSPNSD_NUM","DAYS_SUPLY_NUM","PTNT_PAY_AMT","TOT_RX_CST_AMT"
]

def download_cms(dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / CMS_ZIP_NAME
    if out.exists():
        return out
    print("Downloading official CMS DE-SynPUF PDE Sample 1...")
    r = requests.get(CMS_URL, timeout=180)
    r.raise_for_status()
    out.write_bytes(r.content)
    return out

def load_cms_pde(zip_path: Path, max_rows=None):
    with zipfile.ZipFile(zip_path, "r") as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csvs:
            raise ValueError("No CSV found inside CMS archive.")
        with z.open(csvs[0]) as f:
            pde = pd.read_csv(
                f,
                dtype={"DESYNPUF_ID":"string","PDE_ID":"string","PROD_SRVC_ID":"string"},
                nrows=max_rows,
                low_memory=False
            )
    missing = [c for c in PDE_EXPECTED if c not in pde.columns]
    if missing:
        raise ValueError(f"CMS PDE missing expected columns: {missing}")
    return pde

def clean_cms(pde):
    p = pde[PDE_EXPECTED].copy()
    p["DESYNPUF_ID"] = p["DESYNPUF_ID"].astype("string").str.strip()
    p["PDE_ID"] = p["PDE_ID"].astype("string").str.strip()
    p["PROD_SRVC_ID"] = (
        p["PROD_SRVC_ID"].astype("string").str.strip()
        .str.replace(r"\.0$", "", regex=True).str.zfill(11)
    )
    raw_date = p["SRVC_DT"].astype("string").str.replace(r"\.0$", "", regex=True)
    p["event_date"] = pd.to_datetime(raw_date, format="%Y%m%d", errors="coerce")
    for c in ["QTY_DSPNSD_NUM","DAYS_SUPLY_NUM","PTNT_PAY_AMT","TOT_RX_CST_AMT"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["DESYNPUF_ID","PDE_ID","event_date","PROD_SRVC_ID"])
    p = p[p["DAYS_SUPLY_NUM"] > 0].drop_duplicates("PDE_ID")
    return p

def add_longitudinal_features(p):
    p = p.sort_values(["DESYNPUF_ID","PROD_SRVC_ID","event_date","PDE_ID"]).copy()
    gp = p.groupby(["DESYNPUF_ID","PROD_SRVC_ID"], sort=False)
    p["previous_event_date"] = gp["event_date"].shift(1)
    p["previous_days_supply"] = gp["DAYS_SUPLY_NUM"].shift(1)
    p["refill_gap_days"] = (p["event_date"] - p["previous_event_date"]).dt.days
    p["expected_end_date"] = p["previous_event_date"] + pd.to_timedelta(p["previous_days_supply"], unit="D")
    p["days_early"] = (p["expected_end_date"] - p["event_date"]).dt.days.clip(lower=0)
    p["supply_overlap_days"] = p["days_early"]
    p["refill_ratio"] = p["refill_gap_days"] / p["previous_days_supply"].replace(0,np.nan)
    p["early_refill_flag"] = ((p["refill_ratio"] < 0.75) & p["refill_ratio"].notna()).astype(int)
    p["qty_per_day"] = p["QTY_DSPNSD_NUM"] / p["DAYS_SUPLY_NUM"].replace(0,np.nan)

    # Patient rolling features (time windows)
    parts = []
    for pid, sub in p.groupby("DESYNPUF_ID", sort=False):
        sub = sub.sort_values("event_date").copy()
        vals_30=[]; vals_60=[]; drugs_30=[]
        dates=sub["event_date"]
        for idx,row in sub.iterrows():
            d=row["event_date"]
            m30=(dates >= d-pd.Timedelta(days=30)) & (dates <= d)
            m60=(dates >= d-pd.Timedelta(days=60)) & (dates <= d)
            vals_30.append(int(m30.sum()))
            vals_60.append(int(m60.sum()))
            drugs_30.append(int(sub.loc[m30,"PROD_SRVC_ID"].nunique()))
        sub["fills_30d"]=vals_30
        sub["fills_60d"]=vals_60
        sub["distinct_drugs_30d"]=drugs_30
        parts.append(sub)
    p = pd.concat(parts, ignore_index=True)

    # Baseline: prior-event expanding median by patient+drug.
    p = p.sort_values(["DESYNPUF_ID","PROD_SRVC_ID","event_date"]).copy()
    p["baseline_refill_gap_median"] = (
        p.groupby(["DESYNPUF_ID","PROD_SRVC_ID"])["refill_gap_days"]
         .transform(lambda s: s.shift(1).expanding(min_periods=2).median())
    )
    p["baseline_qty_day_median"] = (
        p.groupby(["DESYNPUF_ID","PROD_SRVC_ID"])["qty_per_day"]
         .transform(lambda s: s.shift(1).expanding(min_periods=2).median())
    )
    p["refill_gap_drift_ratio"] = p["refill_gap_days"] / p["baseline_refill_gap_median"].replace(0,np.nan)
    p["dose_intensity_drift_ratio"] = p["qty_per_day"] / p["baseline_qty_day_median"].replace(0,np.nan)
    return p

def cms_to_schema(p):
    out = pd.DataFrame()
    out["record_id"] = "CMS_" + p["PDE_ID"].astype(str)
    out["dataset_origin"] = "CMS"
    out["source_record_id"] = p["PDE_ID"]
    out["patient_id"] = p["DESYNPUF_ID"]
    out["event_date"] = p["event_date"].dt.strftime("%Y-%m-%d")
    out["claim_year"] = p["event_date"].dt.year
    for c in ["member_age","gender","country_code","city_code","region_code","provider_id",
              "physician_id","pharmacy_id","prescriber_id","claim_status","finish_processing",
              "processing_lag_days","st_code"]:
        out[c] = pd.NA
    out["drug_code"] = p["PROD_SRVC_ID"]
    out["drug_description"] = pd.NA
    out["ndc11"] = p["PROD_SRVC_ID"]
    out["active_ingredient"] = pd.NA
    out["drug_class"] = pd.NA
    out["strength_value"] = np.nan
    out["strength_unit"] = pd.NA
    out["quantity"] = p["QTY_DSPNSD_NUM"]
    out["days_supply"] = p["DAYS_SUPLY_NUM"]
    for c in ["qty_per_day","refill_gap_days","days_early","refill_ratio","early_refill_flag",
              "supply_overlap_days","fills_30d","fills_60d","distinct_drugs_30d",
              "baseline_refill_gap_median","baseline_qty_day_median",
              "refill_gap_drift_ratio","dose_intensity_drift_ratio"]:
        out[c] = p[c].values
    out["previous_event_date"] = p["previous_event_date"].dt.strftime("%Y-%m-%d")
    out["expected_end_date"] = p["expected_end_date"].dt.strftime("%Y-%m-%d")
    for c in ["distinct_prescribers_30d","distinct_pharmacies_30d",
              "prescriber_switch_flag","pharmacy_switch_flag","drift_feature_count"]:
        out[c] = np.nan
    for c in ["scenario_id","scenario_type","scenario_severity","scenario_start_date"]:
        out[c] = pd.NA
    out["synthetic_event_flag"] = 0
    out["proxy_label"] = pd.NA
    out["label_source"] = "CMS_UNLABELED_SYNTHETIC_SOURCE"
    out["label_confidence"] = pd.NA
    return out

def eligible_patient_sequences(cms, min_events=6):
    counts = cms.groupby("patient_id").size()
    ids = counts[counts >= min_events].index
    return cms[cms["patient_id"].isin(ids)].copy()

def inject_scenario(patient_df, scenario, severity, rng):
    x = patient_df.sort_values("event_date").copy()
    if len(x) < 6:
        return None
    x["event_date"] = pd.to_datetime(x["event_date"])
    start_idx = max(3, int(len(x)*0.6))
    start_idx = min(start_idx, len(x)-2)
    rows = x.index[start_idx:]
    sid = f"{scenario}_{severity}_{uuid.uuid4().hex[:8]}"
    x["scenario_id"] = sid
    x["scenario_type"] = scenario
    x["scenario_severity"] = severity
    x["scenario_start_date"] = x.loc[rows[0],"event_date"].strftime("%Y-%m-%d")
    x["synthetic_event_flag"] = 0
    x["proxy_label"] = "safe"
    x["label_source"] = "synthetic_scenario"
    x["label_confidence"] = "high"

    sev = {"subtle":0.10,"moderate":0.20,"high":0.35}[severity]

    if scenario == "S01_EARLY_REFILL":
        # Pull post-start dates closer together.
        prev = x.loc[rows[0],"event_date"]
        for j,idx in enumerate(rows):
            if j==0: continue
            gap = max(3, int(float(x.loc[idx,"days_supply"] or 30)*(1-sev)))
            prev = prev + pd.Timedelta(days=gap)
            x.loc[idx,"event_date"] = prev
        x.loc[rows,"proxy_label"] = "drift"

    elif scenario == "S02_SUPPLY_OVERLAP":
        x.loc[rows,"days_early"] = np.maximum(x.loc[rows,"days_supply"].fillna(30)*sev, 1).round()
        x.loc[rows,"supply_overlap_days"] = x.loc[rows,"days_early"]
        x.loc[rows,"proxy_label"] = "drift"

    elif scenario == "S03_INTENSITY_ESCALATION":
        x.loc[rows,"quantity"] = x.loc[rows,"quantity"].astype(float) * (1+sev)
        x.loc[rows,"qty_per_day"] = x.loc[rows,"quantity"] / x.loc[rows,"days_supply"].replace(0,np.nan)
        x.loc[rows,"proxy_label"] = "drift"

    elif scenario == "S04_PRESCRIBER_SWITCH":
        x["prescriber_id"] = "SYN_PRESCRIBER_BASE"
        n = {"subtle":1,"moderate":2,"high":3}[severity]
        for k,idx in enumerate(rows):
            if k < n:
                x.loc[idx,"prescriber_id"] = f"SYN_PRESCRIBER_{k+1}"
        x.loc[rows,"prescriber_switch_flag"] = (x.loc[rows,"prescriber_id"]!="SYN_PRESCRIBER_BASE").astype(int)
        x.loc[rows,"proxy_label"] = "drift"

    elif scenario == "S05_PHARMACY_SWITCH":
        x["pharmacy_id"] = "SYN_PHARMACY_BASE"
        n = {"subtle":1,"moderate":2,"high":3}[severity]
        for k,idx in enumerate(rows):
            if k < n:
                x.loc[idx,"pharmacy_id"] = f"SYN_PHARMACY_{k+1}"
        x.loc[rows,"pharmacy_switch_flag"] = (x.loc[rows,"pharmacy_id"]!="SYN_PHARMACY_BASE").astype(int)
        x.loc[rows,"proxy_label"] = "drift"

    elif scenario == "S06_MULTI_DRUG":
        # Mark scenario; controlled extra drug events are generated by duplicating a few events.
        extras=[]
        n={"subtle":1,"moderate":2,"high":3}[severity]
        for k in range(n):
            r=x.loc[rows[min(k,len(rows)-1)]].copy()
            r["record_id"]=str(r["record_id"])+f"_EXTRA{k+1}"
            r["drug_code"]="SYN_EXTRA_DRUG_"+str(k+1)
            r["synthetic_event_flag"]=1
            r["proxy_label"]="drift"
            extras.append(r)
        if extras:
            x=pd.concat([x,pd.DataFrame(extras)],ignore_index=True)

    elif scenario == "S07_COMBINED":
        # Combined: earlier refill + intensity + prescriber + pharmacy.
        x.loc[rows,"quantity"] = x.loc[rows,"quantity"].astype(float)*(1+sev)
        x["prescriber_id"]="SYN_PRESCRIBER_BASE"
        x["pharmacy_id"]="SYN_PHARMACY_BASE"
        x.loc[rows,"prescriber_id"]="SYN_PRESCRIBER_ALT"
        x.loc[rows,"pharmacy_id"]="SYN_PHARMACY_ALT"
        x.loc[rows,"prescriber_switch_flag"]=1
        x.loc[rows,"pharmacy_switch_flag"]=1
        x.loc[rows,"proxy_label"]="high-risk proxy"

    elif scenario == "S08_BENIGN_PRESCRIBER":
        x["prescriber_id"]="SYN_PRESCRIBER_BASE"
        x.loc[rows,"prescriber_id"]="SYN_PRESCRIBER_LEGIT_CHANGE"
        x.loc[rows,"prescriber_switch_flag"]=1
        x.loc[rows,"proxy_label"]="safe"

    elif scenario == "S09_BENIGN_PHARMACY":
        x["pharmacy_id"]="SYN_PHARMACY_BASE"
        x.loc[rows,"pharmacy_id"]="SYN_PHARMACY_LEGIT_CHANGE"
        x.loc[rows,"pharmacy_switch_flag"]=1
        x.loc[rows,"proxy_label"]="safe"

    elif scenario == "S10_COLD_START":
        # Keep only very limited prior history.
        keep_start=max(0,start_idx-2)
        x=x.iloc[keep_start:].copy()
        x["proxy_label"]="safe"
        if len(x)>2:
            x.iloc[2:, x.columns.get_loc("proxy_label")] = "drift"

    x.loc[rows.intersection(x.index) if hasattr(rows,'intersection') else rows, "synthetic_event_flag"] = 1
    x["dataset_origin"] = "SYNTHETIC"
    x["patient_id"] = "SYN_" + x["patient_id"].astype(str)
    x["event_date"] = pd.to_datetime(x["event_date"]).dt.strftime("%Y-%m-%d")
    return x

def generate_scenarios(cms_schema, n_patients_per_scenario=30, seed=436):
    rng=np.random.default_rng(seed)
    eligible=eligible_patient_sequences(cms_schema,6)
    pids=np.array(eligible["patient_id"].unique())
    if len(pids)==0:
        raise ValueError("No CMS patients with >=6 events in selected sample.")
    scenarios=[
        "S01_EARLY_REFILL","S02_SUPPLY_OVERLAP","S03_INTENSITY_ESCALATION",
        "S04_PRESCRIBER_SWITCH","S05_PHARMACY_SWITCH","S06_MULTI_DRUG",
        "S07_COMBINED","S08_BENIGN_PRESCRIBER","S09_BENIGN_PHARMACY","S10_COLD_START"
    ]
    out=[]
    for sc in scenarios:
        for severity in ["subtle","moderate","high"]:
            chosen=rng.choice(pids,size=min(n_patients_per_scenario,len(pids)),replace=False)
            for pid in chosen:
                one=eligible[eligible["patient_id"]==pid].copy()
                z=inject_scenario(one,sc,severity,rng)
                if z is not None:
                    out.append(z)
    return pd.concat(out,ignore_index=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workdir",default=".")
    ap.add_argument("--cms-zip",default=None)
    ap.add_argument("--max-cms-rows",type=int,default=500000,
                    help="Development cap. Set 0 for all rows.")
    ap.add_argument("--scenario-patients",type=int,default=20)
    args=ap.parse_args()
    wd=Path(args.workdir)
    wd.mkdir(parents=True,exist_ok=True)

    taw=wd/"MedPulse_Dataset_v1_Tawuniya_Harmonized.csv"
    if not taw.exists():
        raise FileNotFoundError(f"Place {taw.name} in {wd}")

    zip_path=Path(args.cms_zip) if args.cms_zip else download_cms(wd)
    pde=load_cms_pde(zip_path, None if args.max_cms_rows==0 else args.max_cms_rows)
    pde=clean_cms(pde)
    pde=add_longitudinal_features(pde)
    cms=cms_to_schema(pde)
    cms.to_csv(wd/"MedPulse_Dataset_v1_CMS_Harmonized.csv",index=False)

    scenarios=generate_scenarios(cms,args.scenario_patients)
    scenarios.to_csv(wd/"MedPulse_Dataset_v1_Controlled_Scenarios.csv",index=False)

    taw_df=pd.read_csv(taw,low_memory=False)
    all_cols=sorted(set(taw_df.columns)|set(cms.columns)|set(scenarios.columns))
    for frame in (taw_df,cms,scenarios):
        for c in all_cols:
            if c not in frame.columns: frame[c]=pd.NA
    integrated=pd.concat([taw_df[all_cols],cms[all_cols],scenarios[all_cols]],ignore_index=True)
    integrated.to_csv(wd/"MedPulse_Dataset_v1_Integrated.csv",index=False)

    print("DONE")
    print("Tawuniya rows:",len(taw_df))
    print("CMS rows:",len(cms))
    print("Controlled scenario rows:",len(scenarios))
    print("Integrated rows:",len(integrated))

if __name__=="__main__":
    main()
