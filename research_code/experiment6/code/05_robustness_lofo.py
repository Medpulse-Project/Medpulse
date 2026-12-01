"""Independent sensitivity grid, grouped bootstrap, calibration, LOFO, and OR fusion.

No test outcomes influence model fitting or operational thresholds.
Any calibration-slope estimation on test is descriptive only (not fed back).
"""
from pathlib import Path
import importlib.util,sys,joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix
from scipy.special import logit,expit
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[1]; CODE=ROOT/'code'; OUT=ROOT/'results'
sys.path.insert(0,str(CODE))
def load(name,fn):
 spec=importlib.util.spec_from_file_location(name,CODE/fn)
 mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 return mod
traj=load('traj2','02_trajectory_generator.py')
evalm=load('primary_eval','04_train_evaluate.py')


def bundle_predictions(df,bundle):
    features=bundle['features']
    fitted=bundle['fitted']; detector=bundle['detector'];stack=bundle['stack']
    raw={name:evalm.model_proba(m,df,features[name]) for name,m in fitted.items()}
    raw['hybrid']=stack.predict_proba(evalm.get_meta(df,raw,detector))[:,1]
    s=detector.transform(df)
    raw['IF_score']=s.isolation_score.to_numpy()
    raw['MD_score']=s.mahalanobis_distance.to_numpy()
    raw['Z_score']=s.robust_max_z.to_numpy()
    raw['rule_score']=evalm.rules(df)
    return {name:(evalm.calibrate(bundle['calibrators'][name],v) if name in bundle['calibrators'] else v) for name,v in raw.items()}


def cluster_bootstrap(test,pred,B=1250):
    rng=np.random.default_rng(44061)
    uid=sorted(test.patient_id.unique())
    pid=test.patient_id.to_numpy()
    idxmap={p:np.flatnonzero(pid==p) for p in uid}
    y=test.latent_label.to_numpy(dtype=int)
    keys=['tree','RF','XGB','XGB_snapshot','hybrid','IF_score','MD_score']
    obs={name:roc_auc_score(y,pred[name]) for name in keys}
    rows=[]
    for _ in range(B):
        draw=rng.choice(uid,size=len(uid),replace=True)
        ix=np.concatenate([idxmap[p] for p in draw])
        yt=y[ix]
        if np.unique(yt).size!=2:continue
        record={name:roc_auc_score(yt,pred[name][ix]) for name in keys}
        rows.append(record)
    boot=pd.DataFrame(rows)
    tab=[]
    for name in keys:
        vals=boot[name]
        tab.append({'model':name,'AUROC':obs[name],'ci95_low':vals.quantile(.025),
                    'ci95_high':vals.quantile(.975),'bootstrap_resamples':len(vals),'unit':'patient'})
    pairs=[]
    for a,b in [('XGB','XGB_snapshot'),('hybrid','XGB'),('hybrid','RF'),('RF','XGB'),('XGB','tree')]:
        delta=boot[a]-boot[b]
        pairs.append({'contrast':f'{a} minus {b}','delta_AUROC':obs[a]-obs[b],
          'ci95_low':delta.quantile(.025),'ci95_high':delta.quantile(.975),
          'fraction_leq_zero':float((delta<=0).mean()),'bootstrap_resamples':len(delta)})
    t=pd.DataFrame(tab);q=pd.DataFrame(pairs)
    t.to_csv(OUT/'patient_cluster_bootstrap_95ci.csv',index=False)
    q.to_csv(OUT/'paired_patient_cluster_auroc_contrasts.csv',index=False)
    return t,q


def descriptive_calibration(test,pred):
    y=test.latent_label.to_numpy(dtype=int)
    rows=[]
    for name in ['tree','RF','XGB','XGB_snapshot','hybrid']:
        p=np.clip(pred[name],1e-6,1-1e-6); l=logit(p)
        # Logistic calibration slope/intercept (descriptive fit on untouched test)
        model=LogisticRegression(penalty=None,max_iter=2000)
        model.fit(l.reshape(-1,1),y)
        # CITL: intercept adjustment with slope fixed to 1
        try:citl=brentq(lambda a:float(np.mean(expit(l+a))-np.mean(y)),-15,15)
        except ValueError:citl=np.nan
        rows.append({'model':name,'Brier':brier_score_loss(y,p),'mean_prediction':float(np.mean(p)),
           'event_fraction':float(np.mean(y)),'calibration_in_the_large':citl,
           'calibration_intercept':float(model.intercept_[0]),
           'calibration_slope':float(model.coef_[0][0]),
           'source':'test descriptive; not used to select models or thresholds'})
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'test_descriptive_calibration.csv',index=False)
    return out


def regime_tests(bundle):
    rows=[];scores=[]
    for regime,rep in [('base',0),('base',1),('base',2),('attenuated',0),('amplified',0),('shifted',0)]:
        test=pd.read_csv(OUT/f'episode_features_{regime}_rep{rep}.csv',dtype={'patient_id':str})
        test=test[test.split=='test'].copy().reset_index(drop=True)
        assert test.split.eq('test').all()
        ps=bundle_predictions(test,bundle)
        for name in ['tree','RF','XGB','XGB_snapshot','hybrid','IF_score','MD_score']:
            r=evalm.metrics(test,ps[name],bundle['thresholds'][name],name,regime,policy='frozen_base_5pct')
            r['replicate']=rep
            r['brier']=r['brier'] if name in bundle['calibrators'] else np.nan
            rows.append(r)
        scores.append(test[['patient_id','family','latent_label','episode_id']].assign(
          regime=regime,replicate=rep,
          XGB=ps['XGB'],RF=ps['RF'],hybrid=ps['hybrid'],XGB_snapshot=ps['XGB_snapshot']))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'generator_parameter_sensitivity.csv',index=False)
    pd.concat(scores,ignore_index=True).to_csv(OUT/'sensitivity_heldout_predictions.csv',index=False)
    return tab


def percent_rank(cal_controls,scores):
    a=np.sort(np.asarray(cal_controls));return np.searchsorted(a,np.asarray(scores),side='right')/max(len(a),1)


def or_fusion(bundle):
    train,calib,val,test,_=evalm.prep()
    ps_cal=bundle_predictions(calib,bundle)
    ps_val=bundle_predictions(val,bundle)
    ps_test=bundle_predictions(test,bundle)
    c=calib.latent_label.to_numpy()==0
    def combined(p):
        return np.maximum(percent_rank(ps_cal['XGB'][c],p['XGB']),percent_rank(ps_cal['IF_score'][c],p['IF_score']))
    v=combined(ps_val); t=combined(ps_test)
    thr=evalm.control_budget_threshold(v,val.latent_label.to_numpy())
    row=evalm.metrics(test,t,thr,'XGB_OR_IF_percentile',policy='rank_OR_5pct')
    pd.DataFrame([row]).to_csv(OUT/'alternative_fusion_or_results.csv',index=False)
    return row


def lofo(bundle):
    train,calib,val,test,refs=evalm.prep()
    detector=bundle['detector']
    base=evalm.models()
    features={name:traj.LONGITUDINAL_FEATURES for name in ('RF','XGB')}
    rows=[]
    for withheld in ['timing','intensity','diversification','combined']:
        tr=train[train.family!=withheld].copy().reset_index(drop=True)
        ca=calib[calib.family!=withheld].copy().reset_index(drop=True)
        va=val[val.family!=withheld].copy().reset_index(drop=True)
        te=test[((test.family==withheld)&(test.latent_label==1)) | (test.family.isin(['reference','benign_mimic']))].copy().reset_index(drop=True)
        assert withheld not in set(tr.family) and withheld not in set(ca.family) and withheld not in set(va.family)
        oof,_=evalm.cross_fit_predict(tr,{'RF':base['RF'],'XGB':base['XGB']},features,folds=3)
        mt=evalm.get_meta(tr,oof,detector)
        stack=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=evalm.SEED))
        stack.fit(mt,tr.latent_label.to_numpy())
        fitted={}
        for n in features:
            m=clone(base[n]);m.fit(tr[features[n]],tr.latent_label.to_numpy());fitted[n]=m
        def pred(df):
            ps={n:evalm.model_proba(m,df,features[n]) for n,m in fitted.items()}
            ps['hybrid']=stack.predict_proba(evalm.get_meta(df,ps,detector))[:,1]
            ps['IF_score']=detector.transform(df).isolation_score.to_numpy()
            return ps
        pca=pred(ca); pva=pred(va); pte=pred(te)
        for name in ['XGB','hybrid','IF_score']:
            if name=='IF_score':
                v=pva[name];t=pte[name]
            else:
                cc=evalm.fit_sigmoid(pca[name],ca.latent_label.to_numpy())
                v=evalm.calibrate(cc,pva[name]);t=evalm.calibrate(cc,pte[name])
            thr=evalm.control_budget_threshold(v,va.latent_label.to_numpy())
            rr=evalm.metrics(te,t,thr,name,regime=f'withhold_{withheld}',policy='lofo_5pct')
            rr['withheld_family']=withheld
            rr['test_withheld_positives']=int(((te.family==withheld)&(te.latent_label==1)).sum())
            rr['n_eval_negative_controls']=int((te.latent_label==0).sum())
            rr['brier']=np.nan if name=='IF_score' else rr['brier']
            rows.append(rr)
        print('LOFO complete',withheld,[(r['model'],round(r['recall'],3)) for r in rows[-3:]],flush=True)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'leave_one_mechanism_family_out.csv',index=False)
    return tab

if __name__=='__main__':
    b=joblib.load(OUT/'experiment6_model_bundle.joblib')
    test=pd.read_csv(OUT/'episode_features_base_rep0.csv',dtype={'patient_id':str})
    test=test[test.split=='test'].copy().reset_index(drop=True)
    ps=bundle_predictions(test,b)
    print('bootstrap...',flush=True)
    ci,pairs=cluster_bootstrap(test,ps)
    print(ci.to_string(index=False),flush=True)
    print(pairs.to_string(index=False),flush=True)
    print('calibration...',flush=True)
    cal=descriptive_calibration(test,ps)
    print(cal.to_string(index=False),flush=True)
    print('regime testing...',flush=True)
    tab=regime_tests(b)
    print(tab[tab.model.isin(['XGB','XGB_snapshot','hybrid'])][['model','regime','replicate','AUROC','recall','specificity','FAR']].to_string(index=False),flush=True)
    print('OR fusion...',flush=True)
    print(or_fusion(b),flush=True)
    print('LOFO...',flush=True)
    lofo_tab=lofo(b)
    print(lofo_tab[['withheld_family','model','n','AUROC','recall','specificity','FAR']].to_string(index=False),flush=True)
