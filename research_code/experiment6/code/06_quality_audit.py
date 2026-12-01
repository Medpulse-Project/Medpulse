"""Quality gates for Experiment 6 chronology, labels, split, features, artifacts."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import sys,json,joblib,hashlib
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1];CODE=ROOT/'code';OUT=ROOT/'results'
sys.path.insert(0,str(CODE))
spec=spec_from_file_location('trajectory_audit',CODE/'02_trajectory_generator.py')
traj=module_from_spec(spec);sys.modules[spec.name]=traj;spec.loader.exec_module(traj)

checks=[]
def check(name,value,expected=True,details=''):
    checks.append({'quality_gate':name,'passed':bool(value==expected),'details':str(details)})
    if value != expected:raise AssertionError((name,details))

splits=traj.get_splits();original=traj.get_original_sequences();counts=original.groupby('DESYNPUF_ID').size()
check('exact original patient count',len(counts)==1000,details=f'{len(counts)}')
check('original valid supply event count',len(original)==82764,details=f'{len(original)}')
check('source valid supply for each event',(original.supply>0).all())
check('source IDs match historic study',len(splits)==1000 and set(original.DESYNPUF_ID)==set(splits))
cohort=pd.read_csv(OUT/'episode_features_base_rep0.csv',dtype={'patient_id':str})
check('200 heldout patients',cohort[cohort.split=='test'].patient_id.nunique()==200)
check('600 training patients',cohort[cohort.split=='train'].patient_id.nunique()==600)
check('200 validation patients',cohort[cohort.split=='validation'].patient_id.nunique()==200)
check('6 episodes per patient',cohort.groupby('patient_id').size().eq(6).all())
check('one unique episode id each',cohort.episode_id.is_unique)
check('no feature NA/inf',np.isfinite(cohort[traj.LONGITUDINAL_FEATURES].to_numpy(dtype=float)).all())
train=set(cohort[cohort.split=='train'].patient_id);val=set(cohort[cohort.split=='validation'].patient_id);test=set(cohort[cohort.split=='test'].patient_id)
check('pairwise patient split disjoint',not(train&val or train&test or val&test))
check('latents preassigned and controls negative',(cohort[cohort.family.isin(['reference','benign_mimic'])].latent_label==0).all())
check('latent target excludes identifiers and family',not(set(['patient_id','episode_id','family','latent_label','index_date']) & set(traj.LONGITUDINAL_FEATURES)))
# audit full slow vs fast across 18 patient-worlds (slow is independent row-based implementation)
subset=list(original.groupby('DESYNPUF_ID',sort=False))
np_rng=np.random.default_rng(77)
selected=np_rng.choice(len(subset),size=22,replace=False)
comparisons=0
for ix in selected:
    pid,g=subset[int(ix)]
    prefix,*_=traj.get_anchor(g)
    cache=traj.build_native_cache(prefix)
    for fam in ['reference','timing','intensity','diversification','combined','benign_mimic']:
        suf,idx,label=traj.generate_episode(prefix,pid,fam,traj.REGIMES['base'])
        fast=traj.compute_features_fast(cache,suf,idx)
        slow=traj.compute_features(prefix,suf,idx)
        for name,value in fast.items():
            if not np.isclose(float(value),float(slow[name]),atol=1e-9,rtol=1e-9):
                raise AssertionError(('fast vs full mismatch',pid,fam,name,value,slow[name]))
        comparisons += 1
        check(f'chronology_{comparisons}',suf.date.is_monotonic_increasing and suf.date.min()>prefix.date.max() and suf.iloc[-1].PDE_ID==idx,details=f'{pid},{fam}')
check('vectorized features match full chronological recomputation',comparisons==132,details=f'{comparisons} independent audits')
# Cross-regime label identity preserved independent of scenario-strength/noise
base=cohort[cohort.split=='test'][['patient_id','family','latent_label']]
for regime,rep in [('base',1),('base',2),('shifted',0),('attenuated',0),('amplified',0)]:
    x=pd.read_csv(OUT/f'episode_features_{regime}_rep{rep}.csv',dtype={'patient_id':str})
    merged=base.merge(x[['patient_id','family','latent_label']],on=['patient_id','family'],suffixes=('_base','_variant'),validate='one_to_one')
    check(f'fixed latent labels across {regime} replicate {rep}',merged.latent_label_base.eq(merged.latent_label_variant).all(),details=f'{len(merged)} matched episode worlds')
# verify saved model is loadable outside training script, using reusable class module
bundle=joblib.load(OUT/'experiment6_model_bundle.joblib')
check('saved model loads in fresh module',set(bundle['fitted'])=={'tree','RF','XGB','XGB_snapshot'})
check('calibration / threshold patients disjoint',set(bundle['calibration_patient_ids']).isdisjoint(set(bundle['policy_patient_ids'])))
check('calibration/test patients disjoint',set(bundle['calibration_patient_ids']).isdisjoint(test))
check('threshold/test patients disjoint',set(bundle['policy_patient_ids']).isdisjoint(test))
assert pd.read_csv(OUT/'patient_group_oof_audit.csv').overlapping_patient_count.eq(0).all()
check('OOF training fold patient disjoint',True,details='0 overlapping patients in each GroupKFold')
# output
path=OUT/'quality_gate_audit.csv'
pd.DataFrame(checks).to_csv(path,index=False)
summary={'passed':all(x['passed'] for x in checks),'quality_gate_count':len(checks),
         'full_recomputation_checks':comparisons,
         'raw_valid_events':82764,'patients':1000,
         'episode_rows':len(cohort),'test_rows':len(cohort[cohort.split=='test']),
         'independent_clinical_validation':False,
         'clinical_misuse_labels':False,
         'data_format':'original synthetic CMS histories + simulated prospective dispense events',
         'model_target':'simulation-generated latent assignment, not clinical diagnosis'}
(OUT/'quality_gate_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
