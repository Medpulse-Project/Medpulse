"""Re-explain revised stochastic stress-test models, not the legacy deterministic benchmark."""
from pathlib import Path
import joblib,pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
ROOT=Path(__file__).resolve().parents[1];res=ROOT/'results';fig=ROOT/'figures';fig.mkdir(exist_ok=True)
b=joblib.load(res/'revised_stress_model_bundle.joblib')
tr=pd.read_csv(res/'stress_train_cohort.csv');va=pd.read_csv(res/'stress_validation_cohort.csv');test=pd.read_csv(res/'stress_test_cohort.csv')
features=b['features'];meta_features=b['meta_features'];models=b['models']; xgb=models['XGBoost']; stack=b['stack']
rng=np.random.default_rng(187);idx=rng.choice(len(test),size=min(1250,len(test)),replace=False)
Xim=xgb.named_steps['simpleimputer'].transform(test[features].iloc[idx]);X=pd.DataFrame(Xim,columns=features)
ex=shap.TreeExplainer(xgb.named_steps['xgbclassifier']);sv=ex(X)
vals=np.asarray(sv.values);rank=pd.DataFrame({'feature':features,'mean_abs_shap':np.mean(abs(vals),axis=0)}).sort_values('mean_abs_shap',ascending=False);rank['relative_importance_pct']=100*rank.mean_abs_shap/rank.mean_abs_shap.sum();rank.to_csv(res/'revised_XGBoost_SHAP_importance.csv',index=False)
exp=shap.Explanation(values=sv.values,base_values=sv.base_values,data=Xim,feature_names=features)
shap.plots.beeswarm(exp,max_display=12,show=False);plt.title('Revised XGBoost: SHAP under overlapping scenarios');plt.tight_layout();plt.savefig(fig/'Figure6_Revised_XGB_SHAP.png',dpi=175,bbox_inches='tight');plt.close()

def make_meta(d):
 m=d[[c for c in meta_features if c in d.columns]].copy()
 m['RF_probability']=models['Random Forest'].predict_proba(d[features])[:,1]
 m['XGB_probability']=models['XGBoost'].predict_proba(d[features])[:,1]
 return m[meta_features]
meta_val=make_meta(va);meta_test=make_meta(test)
imp=stack.named_steps['simpleimputer'];sc=stack.named_steps['standardscaler'];lm=stack.named_steps['logisticregression']
background=sc.transform(imp.transform(meta_val.iloc[:750]));XX=sc.transform(imp.transform(meta_test.iloc[idx]))
lin=shap.LinearExplainer(lm,shap.maskers.Independent(background,max_samples=500));sl=lin(XX)
vv=np.asarray(sl.values);rank2=pd.DataFrame({'meta_feature':meta_features,'mean_abs_shap':np.mean(abs(vv),axis=0)}).sort_values('mean_abs_shap',ascending=False);rank2['relative_importance_pct']=100*rank2.mean_abs_shap/rank2.mean_abs_shap.sum();rank2.to_csv(res/'revised_OOF_Hybrid_SHAP_importance.csv',index=False)
ex2=shap.Explanation(values=sl.values,base_values=sl.base_values,data=XX,feature_names=meta_features)
shap.plots.beeswarm(ex2,max_display=9,show=False);plt.title('Revised OOF hybrid: SHAP on stacking inputs');plt.tight_layout();plt.savefig(fig/'Figure7_Revised_Hybrid_SHAP.png',dpi=175,bbox_inches='tight');plt.close()
print('XGB\n',rank.head(8).to_string(index=False));print('\nSTACK\n',rank2.to_string(index=False));
