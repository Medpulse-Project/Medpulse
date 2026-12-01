"""Independent review diagnostic for the MedPulse controlled Experiment 4 benchmark.

No target/scenario label is included in predictors. This script trains a 5-feature
DecisionTreeClassifier on the archived Train data, then evaluates it on held-out
Validation and Test partitions. The audit is specific to the constructed scenario
benchmark, and does NOT validate clinical medication misuse detection.
"""
import io
import zipfile
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ARCHIVE = '/mnt/data/MedPulse_Complete_Research_Archive(1).zip'
FEATURES = [
    'refill_ratio', 'intensity_escalation_ratio', 'drug_count_delta',
    'distinct_prescribers_30d', 'distinct_pharmacies_30d'
]
POSITIVE = {'S01_EARLY_REFILL', 'S02_REPEATED_OVERLAP',
            'S03_INTENSITY_ESCALATION', 'S06_MULTI_DRUG', 'S07_COMBINED'}
SWITCHING = {'S04_PRESCRIBER_SWITCH', 'S05_PHARMACY_SWITCH'}

def corrected_label(df):
    s = df['scenario_type']
    severity = df['scenario_severity']
    return (s.isin(POSITIVE) | (s.isin(SWITCHING) & severity.isin(['moderate','high']))).astype(int)

with zipfile.ZipFile(ARCHIVE) as archive:
    data = {
        split: pd.read_csv(io.BytesIO(archive.read(
            f'MedPulse_All_Files/06_Experiment_4/MedPulse_Experiment4_{split}.csv')))
        for split in ('Train', 'Validation', 'Test')
    }

model = DecisionTreeClassifier(max_depth=5,random_state=436)
model.fit(data['Train'][FEATURES],corrected_label(data['Train']))
results=[]
for split, frame in data.items():
    y=corrected_label(frame)
    pred=model.predict(frame[FEATURES])
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    results.append({
        'split': split, 'n': len(y), 'positive': int(y.sum()),
        'tree_depth': model.get_depth(), 'tree_leaves': model.get_n_leaves(),
        'accuracy': accuracy_score(y,pred),
        'precision': precision_score(y,pred,zero_division=0),
        'recall': recall_score(y,pred,zero_division=0),
        'f1': f1_score(y,pred,zero_division=0),
        'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)
    })
result_df=pd.DataFrame(results)
result_df.to_csv('/mnt/data/MedPulse_Independent_Baseline_Audit_Results.csv',index=False)
with open('/mnt/data/MedPulse_Independent_Baseline_Tree.txt','w',encoding='utf-8') as out:
    out.write(export_text(model,feature_names=FEATURES))
print(result_df.to_string(index=False))
print(export_text(model,feature_names=FEATURES))
