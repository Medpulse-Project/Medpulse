"""Reusable unpicklable learned anomaly detector, fit ONLY to historical prefixes."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.covariance import LedoitWolf

class FrozenReferenceDetectors:
    """Fit only to patient historical native prefixes from training patients."""
    def fit(self,reference):
        features=['last_refill_ratio','last_days_early','all_fills_last30','all_fills_last60','distinct_drugs_last60','current_qty_per_day','reference_qtyday_median','reference_interevent_gap_median','recent_all_event_gap_median']
        self.features=features
        self.preprocessing=make_pipeline(SimpleImputer(strategy='median'),RobustScaler())
        x=self.preprocessing.fit_transform(reference[features])
        self.isolation=IsolationForest(n_estimators=160,max_samples=min(256,len(x)),random_state=20261018,n_jobs=2).fit(x)
        self.location=np.mean(x,axis=0)
        cov=LedoitWolf().fit(x)
        self.precision=cov.precision_
        self.median=np.median(x,axis=0)
        self.mad=np.maximum(np.median(np.abs(x-self.median),axis=0),0.08)
        return self
    def transform(self,df):
        x=self.preprocessing.transform(df[self.features])
        delta=x-self.location
        return pd.DataFrame({
            'isolation_score':-self.isolation.score_samples(x),
            'mahalanobis_distance':np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',delta,self.precision,delta))),
            'robust_max_z':np.max(np.abs((x-self.median)/self.mad),axis=1)
        },index=df.index)


