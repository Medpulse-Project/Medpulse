from pathlib import Path
import pandas as pd, math
ROOT=Path(__file__).resolve().parents[1]
a=pd.read_csv(ROOT/'research_code/experiment6/results/primary_model_comparison.csv',float_precision='round_trip')
b=pd.read_csv(ROOT/'supplementary/S5_Experiment6_Main_Comparison.csv',float_precision='round_trip')
assert len(a)>0 and len(b)>0
joined=a.merge(b,on=['model','regime','policy'],suffixes=('_r','_s'),validate='one_to_one')
assert len(joined)==len(a)==len(b)
for col in ['AUROC','AUPRC','F1','FAR','threshold']:
    assert max(abs(joined[f'{col}_r']-joined[f'{col}_s']))<1e-12,col
n=a.set_index('model')
for name,value in {'RF':0.7161317776338474,'XGB':0.7115009746588694,'XGB_snapshot':0.661865337501056,'hybrid':0.716417}.items():
    x=float(n.loc[name,'AUROC'])
    assert abs(x-value)<2e-5,(name,x)
print('PASS archived E6 aggregate table parity with S5; this does not rerun model fitting')
