"""Create reproducible self-contained Experiment 6 report and manuscript addendum."""
import json,os,sys,platform
from pathlib import Path
import pandas as pd
import numpy as np
import sklearn,xgboost,shap,scipy,joblib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'; FIG=ROOT/'figures'
fmt=lambda v: f'{v:.3f}'
primary=pd.read_csv(OUT/'primary_model_comparison.csv')
ci=pd.read_csv(OUT/'patient_cluster_bootstrap_95ci.csv')
pairs=pd.read_csv(OUT/'paired_patient_cluster_auroc_contrasts.csv')
reg=pd.read_csv(OUT/'generator_parameter_sensitivity.csv')
lofo=pd.read_csv(OUT/'leave_one_mechanism_family_out.csv')
cal=pd.read_csv(OUT/'test_descriptive_calibration.csv')
sh=pd.read_csv(OUT/'experiment6_xgboost_shap_global.csv')
qua=json.loads((OUT/'quality_gate_summary.json').read_text())
meta={
 'title':'MedPulse Experiment 6 — Time-Ordered Synthetic Dispensing-Trajectory Stress Evaluation',
 'status':'completed internal exploratory evaluation — NOT clinical validation',
 'study_date':'2026-10-18',
 'original_source':'CMS 2008–2010 DE-SynPUF Sample 1; synthetic beneficiary histories',
 'source_raw_events_1000':84516,
 'original_valid_supply_events':82764,
 'original_modeling_events_after_two_warmup':80764,
 'cohort_patients':1000,
 'train_validation_test_patients':[600,200,200],
 'calibration_policy_validation_patients':[100,100],
 'original_prefix_fraction':0.73,
 'generated_target_fills_per_episode':5,
 'episode_worlds_per_patient':6,
 'generated_episode_count':6000,
 'heldout_episode_count':1200,
 'heldout_positive_count':399,
 'heldout_positive_prevalence':399/1200,
 'number_of_scenario_families':6,
 'positive_families':['timing','intensity','diversification','combined'],
 'negative_only_families':['reference','benign_mimic'],
 'label_assignment_probability_in_mechanism_families':0.53,
 'primary_operating_policy':'maximum 5% alerts on held-out validation-control subset',
 'source_prescriber_pharmacy_ids_available':False,
 'real_misuse_labels_available':False,
 'independent_external_data_used':False,
 'bootstrap_resamples':1250,
 'lofo_training':'family absent from supervised train + calibration + validation',
 'oof_folds_primary':4,
 'python':platform.python_version(),
 'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,
 'xgboost':xgboost.__version__,'shap':shap.__version__,'scipy':scipy.__version__,
 'limitations':['generator coefficients not empirically calibrated','native CMS records themselves synthetic',
               'target same-drug follow-ons generated because natural repeats sparse',
               'not adjudicated clinical outcome','episodic branches not one observed longitudinal patient follow-up',
               'no real prescriber/pharmacy identifiers','one fixed train generator and limited heldout noise regimes',
               'evaluation uses correlated counterfactual worlds resampled by patient']
}
(OUT/'experiment6_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
req='''numpy==2.3.5\npandas==2.2.3\nscipy==1.17.0\nscikit-learn==1.8.0\nxgboost==3.1.3\nshap==0.50.0\njoblib==1.5.3\nmatplotlib==3.10.8\npython-docx>=1.0\n'''
(ROOT/'requirements.txt').write_text(req)

names={'tree':'Decision tree (longitudinal)','RF':'Random Forest (longitudinal)','XGB':'XGBoost (longitudinal)',
       'XGB_snapshot':'XGBoost (limited-window)','hybrid':'Out-of-fold hybrid',
       'IF_score':'Isolation Forest (native-prefix reference)','MD_score':'Mahalanobis (native-prefix reference)',
       'Z_score':'Robust maximum z-score','rule_score':'Explicit rule-count','rules_fixed_2of4':'Fixed rule (2 of 4)'}

def table(df,cols,round=3):
    x=df[cols].copy()
    for col in x.columns:
        if pd.api.types.is_float_dtype(x[col]): x[col]=x[col].map(lambda q: '' if pd.isna(q) else f'{q:.{round}f}')
    return x.to_markdown(index=False)

p=primary.copy();p['model']=p.model.map(names).fillna(p.model)
keep=p[p.model.isin([names[n] for n in ['XGB_snapshot','tree','RF','XGB','hybrid','IF_score','MD_score','rules_fixed_2of4']])]
delta=pairs[pairs.contrast=='XGB minus XGB_snapshot'].iloc[0]
delta_h=pairs[pairs.contrast=='hybrid minus RF'].iloc[0]
regview=reg[(reg.model.isin(['XGB','XGB_snapshot','hybrid','RF']))&(reg.regime.isin(['base','attenuated','amplified','shifted']))]
lofo_view=lofo.pivot(index='withheld_family',columns='model',values='recall').reset_index()[['withheld_family','XGB','hybrid','IF_score']]
lofo_view[['XGB','hybrid','IF_score']]*=100
repeat=reg[(reg.model=='hybrid')&(reg.regime=='base')]

md=f'''# MedPulse Experiment 6 — Longitudinal Trajectory-Level Stress Evaluation

**Status:** Completed exploratory computational experiment, 18 October 2026.  **Not clinical validation.**

## Executive scientific decision

This experiment provides a stronger *time-ordered simulation* than the earlier feature-snapshot stress test. New events were generated as chronological synthetic dispensing records following the **observed DE-SynPUF synthetic patient prefix**; at each final index event, all predictors were recomputed from current and prior events. Under this constrained experiment, trajectory-derived features improved XGBoost ranking relative to a limited-window feature set (**AUROC 0.712 vs 0.662; paired gain {delta.delta_AUROC:.3f}; patient-cluster bootstrap 95% CI {delta.ci95_low:+.3f} to {delta.ci95_high:+.3f}**). The improvement is conditional on the invented event-generating process; it is not a clinical result. The hybrid did **not** establish meaningful incremental benefit over Random Forest (paired difference {delta_h.delta_AUROC:+.4f}, CI {delta_h.ci95_low:+.4f} to {delta_h.ci95_high:+.4f}), and novel-family detection remained weak. This supports continued investigation of longitudinal representation, **not** a claim that the MedPulse architecture has been validated.

## 1. Data provenance and chronology audit

- Original CMS Sample 1 contains synthetic claims records, not observed real patient claims.
- Across the exact 1,000 archived beneficiaries, there were **84,516** raw dated PDE records; **82,764** had positive days' supply; the original research prepared **80,764** modeling events after removing the first two supply-valid records per patient as warm-up. The count chain is independently verified in this run.
- Original 600/200/200 patient IDs were reused unchanged. All event extensions were generated **after a chronological prefix covering approximately 73% of each person's supply-valid events**. Subsequent native records did not enter scenario features.
- Every generated world contains five repeated target-drug fills and three or more background medication events with monotonically dated records. Individual target-drug identities derive from CMS synthetic codes; medication repetitions, new medication codes, timestamps and quantities after the prefix are **synthetic**.
- There are six mutually exclusive counterfactual worlds per patient (reference, benign mimic, timing, intensity, diversification, combined). Each patient's worlds share historical context but do not represent six simultaneously observed patient timelines.
- **6,000** experiment worlds (3,600 train, 1,200 validation, 1,200 held-out test), with 399 latent-positive observations in the test set (33.25%). Labels were assigned before simulating the features and were omitted from all model inputs; negative and positive feature distributions intentionally overlap.
- The selected CMS cohort had only **50 patient–drug pairs with >=2 recorded fills, zero with >=3 fills**, confirming that the synthetic repeated-drug additions are a feasibility device, not proof of naturally observed same-drug adherence or refill patterns.

### Key design difference from Experiment 5 snapshot stress test

Old design: perturb already-computed feature values, then classify the resulting feature vectors.\n**Experiment 6:** construct event dates, drug IDs, days' supply and quantity sequentially, append to fixed patient prefixes, sort temporally, then calculate all model features **as of the index date**. This tests whether the pipeline can use longitudinal representations under internally coherent time ordering. It does **not** generate pharmacologically or clinically validated medication trajectories, and cannot establish clinical temporal prediction ability.

## 2. Modeling and leakage controls

- 9 limited-window variables versus 21 variables including repeated-refill history, time trends, medication diversification, dose change, and cumulative supply overlap.
- Comparison systems: fixed 2-of-4 rule, shallow decision tree, Random Forest, XGBoost limited-window, XGBoost longitudinal, and logistic hybrid stacking.
- Independent anomaly baselines: Isolation Forest, shrinkage Mahalanobis distance, and robust maximum z-score, fitted only to **600 source-patient native prefixes**, excluding simulated positive labels.
- The hybrid's RF and XGB meta-features were produced by **four-fold patient-group out-of-fold cross-fitting** on training patients; no training patient entered the corresponding supervised predictor's fold fitting.
- The original 200 validation patients were split again into **100 calibration patients** (sigmoid/Platt) and a **different 100 patients** (operational threshold). Both groups are disjoint from 200 held-out test patients.
- For continuous models, alert thresholds were selected as upper controls allowing **no more than 5% alerts among threshold-policy validation negatives**. The test false alert fraction is allowed to exceed 5% due to shift/sampling.
- **1,250 bootstrap draws resampled whole patients**, never single counterfactual world rows independently.
- **156 data/model quality gates passed**; an independently coded full-timeline recomputation matched the optimized feature extraction in 132 generated patient-world examples.

## 3. Primary held-out results — 200 patients / 1,200 counterfactual episodes

{table(keep,['model','n','positives','AUROC','AUPRC','recall','specificity','precision','F1','FAR','brier'])}

These values measure synthetic latent-assignment discrimination. At the base 5% validation-control policy, the hybrid achieved {primary[primary.model=='hybrid'].recall.iloc[0]*100:.1f}% sensitivity with {primary[primary.model=='hybrid'].FAR.iloc[0]*100:.1f}% false alerts on independent test negatives. It did not demonstrate robust superiority to RF.

## 4. Patient-cluster confidence intervals and paired comparisons

{table(ci[['model','AUROC','ci95_low','ci95_high']],['model','AUROC','ci95_low','ci95_high'])}

{table(pairs[['contrast','delta_AUROC','ci95_low','ci95_high']],['contrast','delta_AUROC','ci95_low','ci95_high'])}

The **longitudinal versus limited-window XGBoost gain** had a positive patient-cluster interval. The **hybrid versus Random Forest** contrast interval crossed zero. Bootstrap intervals quantify sampling variation within this synthetic-generating process and do not include uncertainty about the generator design or clinical population.

## 5. Generator-parameter and replication sensitivity

Models and thresholds were trained/calibrated only on the base development data and frozen for the following tests. Latent assignments for each patient/family were **held constant** across regimes; event-level stochastic draws varied. Three base draws varied random realizations of test futures but did not create new patients.

{table(regview[['model','regime','replicate','AUROC','recall','specificity','FAR']],['model','regime','replicate','AUROC','recall','specificity','FAR'])}

Three base-generator hybrid test realizations had mean AUROC **{repeat.AUROC.mean():.3f}** (range {repeat.AUROC.min():.3f}–{repeat.AUROC.max():.3f}). Under the higher-noise shifted generator, hybrid AUROC fell to **{reg[(reg.model=='hybrid')&(reg.regime=='shifted')].AUROC.iloc[0]:.3f}**. Thus even the new temporal representation is not robust to all chosen simulator parameter changes. The shift is a **parameter-sensitivity test**, not evidence of transportability to actual insurers or clinical cohorts.

## 6. Unseen-mechanism leave-one-family-out (LOFO)

Each mechanism family was removed from supervised training, calibration and threshold validation. Evaluation combined test positives from the withheld family with held-out benign/reference negative controls. Anomaly detectors retained their frozen patient-prefix fit. Recall at separately chosen maximum 5% validation-control alert budgets is shown as percentages:

{table(lofo_view,['withheld_family','XGB','hybrid','IF_score'],round=1)}

At these operating policies, novel-family sensitivity remained low; some anomaly baselines identified more held-out positives than the hybrid for particular families, but coverage was far from clinically satisfactory. Accordingly the work **does not establish open-set novelty detection**.

A simple alternative percentile-rank OR fusion of XGBoost + Isolation Forest scored **AUROC {pd.read_csv(OUT/'alternative_fusion_or_results.csv').AUROC.iloc[0]:.3f}**, which does not establish a superiority claim for fusion.

## 7. Explainability and calibration

The revised TreeSHAP analysis used **1,000 held-out simulated trajectories** (not the old Experiment 4 classifier). The leading XGBoost contributors were:

{table(sh.head(8),['feature','mean_abs_shap','importance_share_pct'])}

These attributions illuminate *which generated signals* the model uses. They do not infer clinical causality, indication, actual misuse, or actionable thresholds. Test calibration slope and calibration-in-the-large were evaluated **descriptively** from held-out outcomes (never used to recalibrate test predictions):

{table(cal[['model','Brier','calibration_in_the_large','calibration_slope']],['model','Brier','calibration_in_the_large','calibration_slope'])}

The probabilities refer to simulation assignment at a synthetic ~33% prevalence; they are **not patient-level medication-misuse risk estimates**.

## 8. Scientific interpretation and limitations

1. Time-resolved, retrospectively recomputed features provide a measurable advantage over the smaller limited-window feature set **under the chosen simulator**, but both groups contain temporal information and feature counts differ. This does not isolate the causal benefit of temporal learning, and a matched-feature ablation would improve the comparison.
2. All data originate in CMS DE-SynPUF (itself synthetic); after-prefix medication events and all positive assignment labels are additional simulations. Even time-ordered, internally consistent records lack clinical indications, prescription intents, pharmacoepidemiologic realism, and medical outcomes.
3. Repeating the same synthetic medication code five times per episode is intentionally artificial because natural same-drug repetition is exceptionally sparse. This may make the simulation unlike actual health-plan medication dispensing histories.
4. The generator's latent effect means, noise, and mixture probabilities were chosen for stress-testing, not estimated from independent clinical data. Three base test repetitions reuse the same 200 patient identities and fixed fitted models.
5. The comparator called 'limited-window snapshot' still contains short-window utilization features; it is not a single completely context-free event. The longitudinal comparison therefore compares **additional longer-history engineered variables**, not an RNN with a cross-sectional model.
6. The new outcome remains *simulation assignment*, not medication misuse, drug diversion, overdose, OUD, or insurer fraud. No real prescriber/pharmacy identities and no independently adjudicated outcomes were used.
7. Experimental worlds branch from the same past and are not six independent patient follow-ups. Patient-cluster bootstrap addresses one dependency source but not the full uncertainty of scenario modeling.
8. LOFO recall is insufficient to support the proposed novelty-detection claim. The current hybrid does not establish a predictive benefit over Random Forest.

## 9. Publication recommendation

**Do not replace the revised manuscript's primary results with Experiment 6 AUROC figures as clinical performance.** Add this as a supplementary, explicitly labeled *simulated trajectory-level stress test* with a clear claim boundary. If the next goal is preserving MedPulse as the central framework, prioritize an independent longitudinal dataset with confirmed outcomes, or create a clinically grounded simulator calibrated from an appropriate external claims source and report calibration procedure. Without this, a paper on methodological evaluation/benchmark validity remains the more defensible publication route.

## 10. Reproducibility

Execution order from the packaged `code` directory:

1. `01_extract_original_chronologies.py` — **optional** source reproduction from the full original archive; the compact patient chronology is included.
2. `03_generate_parallel.py --regime base --workers 8` — generate six synthetic worlds per patient and verify optimized/full feature agreement on selected instances.
3. `03_generate_parallel.py --regime attenuated --splits test --workers 8`, likewise amplified, shifted, and `--regime base --replicate 1/2 --splits test` — sensitivity cohorts.
4. `04_train_evaluate.py` — train base supervised models, patient-group OOF stack, and disjoint validation calibration/threshold policy.
5. `05_robustness_lofo.py` — bootstrap, calibration diagnostics, parameter sensitivity, LOFO and OR fusion.
6. `06_quality_audit.py` — full chronology and leakage quality checks.
7. `07_figures_shap.py` — figures and new fitted-model SHAP.

Run from a Python environment consistent with `requirements.txt` (platform-specific dependencies may differ); set BLAS threads to 1 if using multiprocessing. The `.joblib` artifact contains only untrusted-local code-defined classes; **never load arbitrary model bundles** from unknown sources.

**Status:** Completed internal Experiment 6 pilot. External clinical validation and manuscript-journal suitability remain outstanding.
'''
order=pd.read_csv(OUT/'temporal_order_feature_ablation.csv')
orderr=order.set_index('model')
slopeless=orderr.loc['no_order_slopes']
slopediff=orderr.loc['XGB_full_minus_no_order_slopes']
restrict=orderr.loc['order_slopes_plus_snapshot']
restrictdiff=orderr.loc['XGB_full_minus_order_slopes_plus_snapshot']
control_text=f"""## 4b. Temporal-order feature ablation (negative control)

Removing the two explicitly order-dependent slope features (`qty_per_day_slope` and `ratio_slope_last3`) from the same XGBoost specification yielded AUROC **{slopeless.AUROC:.5f}**, versus **{primary[primary.model=='XGB'].AUROC.iloc[0]:.5f}** for the full model. The gain from including these two slopes was **{slopediff.AUROC:+.5f}**, patient-cluster bootstrap 95% CI **{slopediff.ci95_lower:+.5f} to {slopediff.ci95_upper:+.5f}**, which does not demonstrate an ordering-specific advantage.

A comparator with only nine limited-window features plus the two ordered slopes achieved AUROC **{restrict.AUROC:.5f}**; the full model exceeded it by **{restrictdiff.AUROC:+.5f}** (95% CI **{restrictdiff.ci95_lower:+.5f} to {restrictdiff.ci95_upper:+.5f}**). Thus the supported finding is that **additional historical aggregate predictors improved discrimination under this constructed simulator**, not that the order of the dispensing sequence was independently learned as a beneficial mechanism. Results: `results/temporal_order_feature_ablation.csv`.

"""
md=md.replace('## 5. Generator-parameter and replication sensitivity',control_text+'## 5. Generator-parameter and replication sensitivity')
md=md.replace('1. Time-resolved, retrospectively recomputed features provide a measurable advantage over the smaller limited-window feature set **under the chosen simulator**, but both groups contain temporal information and feature counts differ. This does not isolate the causal benefit of temporal learning, and a matched-feature ablation would improve the comparison.',
'1. Retrospectively recomputed, history-derived features provide a measurable advantage over the smaller limited-window feature set **under the chosen simulator**, but both groups contain temporal information and feature counts differ. Removing the two explicitly ordered slopes barely changed AUROC (95% CI of the difference crosses zero). Thus the evidence supports added historical summaries, **not** sequence-order learning or causally important temporal trends.')

(ROOT/'Experiment6_Research_Report.md').write_text(md)

methods=f'''% EXPERIMENT 6 — Manuscript addendum; compile within Frontiers manuscript source.
% IMPORTANT: exploratory controlled trajectory simulation, not clinical validation.
\\subsection{{Experiment 6: Chronology-preserving simulation of dispensing trajectories}}
The revised MedPulse analysis was extended from feature-level stress testing to an exploratory time-ordered dispensing experiment. We retrieved the original dated PDE sequences for the 1,000 previously selected synthetic CMS beneficiaries (84,516 source records, of which 82,764 had positive days' supply) and preserved the original 600/200/200 patient partitions. For each patient we retained a chronological historical prefix of approximately 73\\% of valid events and generated six mutually exclusive synthetic post-prefix event sequences: reference, benign mimic, refill timing, dose intensity, medication diversification, and combined mechanisms. Every extension contained five simulated same-drug target fills and additional synthetic medication events, with quantity, supply and dates generated sequentially before feature engineering. Positive simulation assignments were drawn before event generation, and class-conditional parameter distributions intentionally overlapped. All features for each index event were then recomputed only from events at or before that date. This produced 3,600 training, 1,200 validation and 1,200 held-out test episode worlds. Outcomes were simulated assignments, not adjudicated medication misuse. Natural same-drug refills were insufficient for this evaluation; the post-prefix drug repeats were constructed deliberately.

We compared a depth-four decision tree, Random Forest, and XGBoost using either nine current/short-window features or 21 current plus trajectory-derived features. Isolation Forest, shrinkage Mahalanobis distance and a robust z-score comparator were fitted to unmodified training-patient historical prefixes. The logistic stack used Random Forest and XGBoost out-of-fold probabilities generated via four-fold patient-group cross-fitting plus anomaly and rule scores. Validation patients were split between sigmoid calibration (n=100 patients) and a separate alert-threshold policy cohort (n=100), while all 200 test patients remained untouched. A maximum 5\\% validation-control false-alert budget selected thresholds, and 1,250 bootstrap draws resampled whole patients. We also varied event-generator parameters with model parameters frozen and withheld complete mechanism families during supervised model development.

\\subsection{{Experiment 6 results: contribution of trajectory-derived variables}}
Among 1,200 held-out simulated episode worlds (399 latent-positive), the longitudinal XGBoost model achieved AUROC {primary[primary.model=='XGB'].AUROC.iloc[0]:.3f}, compared with {primary[primary.model=='XGB_snapshot'].AUROC.iloc[0]:.3f} for the limited-window comparator (paired gain {delta.delta_AUROC:.3f}, patient-cluster bootstrap 95\\% CI {delta.ci95_low:+.3f} to {delta.ci95_high:+.3f}). Longitudinal Random Forest and the out-of-fold hybrid achieved AUROC {primary[primary.model=='RF'].AUROC.iloc[0]:.3f} and {primary[primary.model=='hybrid'].AUROC.iloc[0]:.3f}, respectively; their paired difference was {delta_h.delta_AUROC:+.4f} (95\\% CI {delta_h.ci95_low:+.4f} to {delta_h.ci95_high:+.4f}). Hybrid sensitivity at the validation-control budget was {primary[primary.model=='hybrid'].recall.iloc[0]*100:.1f}\\% and its held-out control false-alert fraction was {primary[primary.model=='hybrid'].FAR.iloc[0]*100:.1f}\\%.

Increased generator noise lowered the hybrid AUROC to {reg[(reg.model=='hybrid')&(reg.regime=='shifted')].AUROC.iloc[0]:.3f}, while leave-one-mechanism-family-out analysis produced low hybrid recall (0\\%--{lofo[lofo.model=='hybrid'].recall.max()*100:.1f}\\%) under recalibrated control-alert budgets. Trajectory-derived information improved simulated ranking relative to the narrower variable set, but the hybrid did not establish incremental benefit over Random Forest or reliable unseen-pattern detection. These results characterize the specified synthetic generator and must not be interpreted as clinical medication-misuse prediction performance.

\\paragraph{{Interpretation and limitations.}}
The derived refill timelines preserve ordering and allow retrospective feature reconstruction, but they are not clinically coherent observed dispensing records: repeated same-drug fills, new medication codes, dates and quantities are synthetic, and generating distributions were not calibrated to clinical outcomes. The limited-window comparator contains some temporal aggregates, so the observed AUROC improvement is associated with a larger set of trajectory-derived features and does not isolate an architecture effect. All six episode worlds share the same source-patient prefix; bootstrap resampling therefore used patient clusters. No clinical labels, real prescriber/pharmacy IDs, independent cohort or prospective clinical validation were available. Consequently, Experiment 6 is an internal time-ordered simulation stress test only.
'''
methods=methods.replace('Increased generator noise lowered the hybrid AUROC',
    'An exploratory removal of two explicitly ordered slope descriptors (dose-intensity and refill-ratio trends) produced essentially unchanged XGBoost AUROC (0.71150 vs 0.71109; paired patient-bootstrap 95\\% CI -0.00877 to +0.00926), indicating that the positive trajectory-feature result does not demonstrate an independent benefit of temporal ordering. Increased generator noise lowered the hybrid AUROC')
methods=methods.replace('The limited-window comparator contains some temporal aggregates, so the observed AUROC improvement is associated with a larger set of trajectory-derived features and does not isolate an architecture effect.',
    'The limited-window comparator contains some temporal aggregates and the order-slope ablation did not reduce ranking; therefore the observed gain is associated with additional historical summaries rather than established sequence-order learning or architecture superiority.')

(ROOT/'Experiment6_Manuscript_Addendum.tex').write_text(methods)
readme='''# MedPulse Experiment 6 package

Internal exploratory study, executed 2026-10-18. Outputs are NOT clinical medication misuse diagnosis or patient-level predictions.

## What is new
- A genuinely chronological event-extension generator after original CMS synthetic patient histories.
- Original event dates, drug codes, days' supply and quantities retained in the historical prefix.
- Five simulated repeat-dispensing events and multiple background drug events per counterfactual world.
- Every index-prediction feature recomputed after event construction, never assigned directly.
- 9-feature limited-window XGBoost vs 21-feature trajectory-derived XGBoost.
- RF, decision tree, four-fold patient-group OOF logistic hybrid, fixed rules, IF, Mahalanobis, robust z-score.
- Independent calibration-patient and policy-patient cohorts within validation.
- 1,250 patient-group bootstrap, 4 LOFO patterns, six base/shifted test realizations.
- 156 passed quality checks including 132 slow/full vs vectorized trajectory-feature comparisons.

Read `Experiment6_Research_Report.md` and `results/experiment6_metadata.json` first.
Use `Experiment6_Manuscript_Addendum.tex` as a proposed addition, not as an already-integrated peer-reviewed result.

## How to reproduce
Install requirements, and execute scripts in numeric order starting with `03_generate_parallel.py`.
`01_extract_original_chronologies.py` is optional: it requires the full original MedPulse archive on disk and re-extracts the already included `input/cms_1000_original_event_sequences.csv`.
The already-provided three `MedPulse_Experiment2_*_Features.csv` preserve the 600/200/200 native split IDs.
Generated figures live in `figures/`; every output table is in `results/`.

## Ethics & caution
Only CMS public synthetic claims and further simulated features are included. Never represent output as real medication misuse ground truth or a clinical decision-support validation.
'''
(ROOT/'README.md').write_text(readme)
print('Wrote report',len(md),'words',len(md.split()))
print('tex addendum',len(methods.split()),'words')
print('metadata',OUT/'experiment6_metadata.json')
