from pathlib import Path
import importlib.util,sys
ROOT=Path(__file__).resolve().parents[1]/'research_code/experiment6'
spec=importlib.util.spec_from_file_location('medpulse_generator',ROOT/'code/02_trajectory_generator.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
splits=m.get_splits(); seq=m.get_original_sequences()
assert len(splits)==1000,len(splits)
assert len(seq)==82764,len(seq)
id_=sorted(splits)[0]
features,refs,events=m.make_dataset('base',0,only_ids=[id_],write_events=False)
assert len(features)==6 and features.patient_id.nunique()==1
print('PASS E6 generator smoke: 1000 synthetic patients, 82764 events, 6 worlds generated')
