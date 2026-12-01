# MedPulse Experiment 6 — Longitudinal Trajectory-Level Stress Evaluation

**Status:** Completed exploratory computational experiment, 18 October 2026.  **Not clinical validation.**

## Executive scientific decision

This experiment provides a stronger *time-ordered simulation* than the earlier feature-snapshot stress test. New events were generated as chronological synthetic dispensing records following the **observed DE-SynPUF synthetic patient prefix**; at each final index event, all predictors were recomputed from current and prior events. Under this constrained experiment, trajectory-derived features improved XGBoost ranking relative to a limited-window feature set (**AUROC 0.712 vs 0.662; paired gain 0.050; patient-cluster bootstrap 95% CI +0.021 to +0.078**). The improvement is conditional on the invented event-generating process; it is not a clinical result. The hybrid did **not** establish meaningful incremental benefit over Random Forest (paired difference +0.0003, CI -0.0042 to +0.0048), and novel-family detection remained weak. This supports continued investigation of longitudinal representation, **not** a claim that the MedPulse architecture has been validated.

## 1. Data provenance and chronology audit

- Original CMS Sample 1 contains synthetic claims records, not observed real patient claims.
- Across the exact 1,000 archived beneficiaries, there were **84,516** raw dated PDE records; **82,764** had positive days' supply; the original research prepared **80,764** modeling events after removing the first two supply-valid records per patient as warm-up. The count chain is independently verified in this run.
- Original 600/200/200 patient IDs were reused unchanged. All event extensions were generated **after a chronological prefix covering approximately 73% of each person's supply-valid events**. Subsequent native records did not enter scenario features.
- Every generated world contains five repeated target-drug fills and three or more background medication events with monotonically dated records. Individual target-drug identities derive from CMS synthetic codes; medication repetitions, new medication codes, timestamps and quantities after the prefix are **synthetic**.
- There are six mutually exclusive counterfactual worlds per patient (reference, benign mimic, timing, intensity, diversification, combined). Each patient's worlds share historical context but do not represent six simultaneously observed patient timelines.
- **6,000** experiment worlds (3,600 train, 1,200 validation, 1,200 held-out test), with 399 latent-positive observations in the test set (33.25%). Labels were assigned before simulating the features and were omitted from all model inputs; negative and positive feature distributions intentionally overlap.
- The selected CMS cohort had only **50 patient–drug pairs with >=2 recorded fills, zero with >=3 fills**, confirming that the synthetic repeated-drug additions are a feasibility device, not proof of naturally observed same-drug adherence or refill patterns.

### Key design difference from Experiment 5 snapshot stress test

Old design: perturb already-computed feature values, then classify the resulting feature vectors.
**Experiment 6:** construct event dates, drug IDs, days' supply and quantity sequentially, append to fixed patient prefixes, sort temporally, then calculate all model features **as of the index date**. This tests whether the pipeline can use longitudinal representations under internally coherent time ordering. It does **not** generate pharmacologically or clinically validated medication trajectories, and cannot establish clinical temporal prediction ability.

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

| model                                      |    n |   positives |   AUROC |   AUPRC |   recall |   specificity |   precision |    F1 |   FAR |   brier |
|:-------------------------------------------|-----:|------------:|--------:|--------:|---------:|--------------:|------------:|------:|------:|--------:|
| Decision tree (longitudinal)               | 1200 |         399 |   0.678 |   0.505 |    0.17  |         0.954 |       0.648 | 0.27  | 0.046 |   0.201 |
| Random Forest (longitudinal)               | 1200 |         399 |   0.716 |   0.554 |    0.281 |         0.925 |       0.651 | 0.392 | 0.075 |   0.194 |
| XGBoost (longitudinal)                     | 1200 |         399 |   0.712 |   0.554 |    0.226 |         0.946 |       0.677 | 0.338 | 0.054 |   0.195 |
| XGBoost (limited-window)                   | 1200 |         399 |   0.662 |   0.467 |    0.185 |         0.899 |       0.477 | 0.267 | 0.101 |   0.209 |
| Out-of-fold hybrid                         | 1200 |         399 |   0.716 |   0.56  |    0.266 |         0.938 |       0.679 | 0.382 | 0.062 |   0.194 |
| Isolation Forest (native-prefix reference) | 1200 |         399 |   0.571 |   0.388 |    0.053 |         0.955 |       0.368 | 0.092 | 0.045 |         |
| Mahalanobis (native-prefix reference)      | 1200 |         399 |   0.575 |   0.408 |    0.073 |         0.966 |       0.518 | 0.127 | 0.034 |         |
| Fixed rule (2 of 4)                        | 1200 |         399 |   0.652 |   0.441 |    0.19  |         0.928 |       0.567 | 0.285 | 0.072 |         |

These values measure synthetic latent-assignment discrimination. At the base 5% validation-control policy, the hybrid achieved 26.6% sensitivity with 6.2% false alerts on independent test negatives. It did not demonstrate robust superiority to RF.

## 4. Patient-cluster confidence intervals and paired comparisons

| model        |   AUROC |   ci95_low |   ci95_high |
|:-------------|--------:|-----------:|------------:|
| tree         |   0.678 |      0.648 |       0.706 |
| RF           |   0.716 |      0.687 |       0.743 |
| XGB          |   0.712 |      0.68  |       0.739 |
| XGB_snapshot |   0.662 |      0.632 |       0.691 |
| hybrid       |   0.716 |      0.686 |       0.743 |
| IF_score     |   0.571 |      0.542 |       0.599 |
| MD_score     |   0.575 |      0.539 |       0.61  |

| contrast               |   delta_AUROC |   ci95_low |   ci95_high |
|:-----------------------|--------------:|-----------:|------------:|
| XGB minus XGB_snapshot |         0.05  |      0.021 |       0.078 |
| hybrid minus XGB       |         0.005 |     -0.001 |       0.011 |
| hybrid minus RF        |         0     |     -0.004 |       0.005 |
| RF minus XGB           |         0.005 |     -0.006 |       0.014 |
| XGB minus tree         |         0.034 |      0.013 |       0.052 |

The **longitudinal versus limited-window XGBoost gain** had a positive patient-cluster interval. The **hybrid versus Random Forest** contrast interval crossed zero. Bootstrap intervals quantify sampling variation within this synthetic-generating process and do not include uncertainty about the generator design or clinical population.

## 4b. Temporal-order feature ablation (negative control)

Removing the two explicitly order-dependent slope features (`qty_per_day_slope` and `ratio_slope_last3`) from the same XGBoost specification yielded AUROC **0.71109**, versus **0.71150** for the full model. The gain from including these two slopes was **+0.00041**, patient-cluster bootstrap 95% CI **-0.00877 to +0.00926**, which does not demonstrate an ordering-specific advantage.

A comparator with only nine limited-window features plus the two ordered slopes achieved AUROC **0.68639**; the full model exceeded it by **+0.02511** (95% CI **+0.00948 to +0.04199**). Thus the supported finding is that **additional historical aggregate predictors improved discrimination under this constructed simulator**, not that the order of the dispensing sequence was independently learned as a beneficial mechanism. Results: `results/temporal_order_feature_ablation.csv`.

## 5. Generator-parameter and replication sensitivity

Models and thresholds were trained/calibrated only on the base development data and frozen for the following tests. Latent assignments for each patient/family were **held constant** across regimes; event-level stochastic draws varied. Three base draws varied random realizations of test futures but did not create new patients.

| model        | regime     |   replicate |   AUROC |   recall |   specificity |   FAR |
|:-------------|:-----------|------------:|--------:|---------:|--------------:|------:|
| RF           | base       |           0 |   0.716 |    0.281 |         0.925 | 0.075 |
| XGB          | base       |           0 |   0.712 |    0.226 |         0.946 | 0.054 |
| XGB_snapshot | base       |           0 |   0.662 |    0.185 |         0.899 | 0.101 |
| hybrid       | base       |           0 |   0.716 |    0.266 |         0.938 | 0.062 |
| RF           | base       |           1 |   0.67  |    0.19  |         0.936 | 0.064 |
| XGB          | base       |           1 |   0.658 |    0.145 |         0.948 | 0.052 |
| XGB_snapshot | base       |           1 |   0.62  |    0.158 |         0.921 | 0.079 |
| hybrid       | base       |           1 |   0.666 |    0.17  |         0.941 | 0.059 |
| RF           | base       |           2 |   0.701 |    0.228 |         0.941 | 0.059 |
| XGB          | base       |           2 |   0.694 |    0.193 |         0.96  | 0.04  |
| XGB_snapshot | base       |           2 |   0.652 |    0.201 |         0.924 | 0.076 |
| hybrid       | base       |           2 |   0.701 |    0.226 |         0.948 | 0.052 |
| RF           | attenuated |           0 |   0.639 |    0.13  |         0.96  | 0.04  |
| XGB          | attenuated |           0 |   0.632 |    0.088 |         0.975 | 0.025 |
| XGB_snapshot | attenuated |           0 |   0.603 |    0.123 |         0.933 | 0.067 |
| hybrid       | attenuated |           0 |   0.638 |    0.105 |         0.968 | 0.032 |
| RF           | amplified  |           0 |   0.689 |    0.316 |         0.885 | 0.115 |
| XGB          | amplified  |           0 |   0.685 |    0.271 |         0.909 | 0.091 |
| XGB_snapshot | amplified  |           0 |   0.633 |    0.268 |         0.875 | 0.125 |
| hybrid       | amplified  |           0 |   0.689 |    0.308 |         0.9   | 0.1   |
| RF           | shifted    |           0 |   0.599 |    0.241 |         0.865 | 0.135 |
| XGB          | shifted    |           0 |   0.591 |    0.153 |         0.92  | 0.08  |
| XGB_snapshot | shifted    |           0 |   0.606 |    0.258 |         0.853 | 0.147 |
| hybrid       | shifted    |           0 |   0.599 |    0.216 |         0.89  | 0.11  |

Three base-generator hybrid test realizations had mean AUROC **0.695** (range 0.666–0.716). Under the higher-noise shifted generator, hybrid AUROC fell to **0.599**. Thus even the new temporal representation is not robust to all chosen simulator parameter changes. The shift is a **parameter-sensitivity test**, not evidence of transportability to actual insurers or clinical cohorts.

## 6. Unseen-mechanism leave-one-family-out (LOFO)

Each mechanism family was removed from supervised training, calibration and threshold validation. Evaluation combined test positives from the withheld family with held-out benign/reference negative controls. Anomaly detectors retained their frozen patient-prefix fit. Recall at separately chosen maximum 5% validation-control alert budgets is shown as percentages:

| withheld_family   |   XGB |   hybrid |   IF_score |
|:------------------|------:|---------:|-----------:|
| combined          |   5.8 |      2.9 |        3.9 |
| diversification   |   0   |      0   |       10.6 |
| intensity         |   0   |      0   |        6.9 |
| timing            |   1   |      0   |        1   |

At these operating policies, novel-family sensitivity remained low; some anomaly baselines identified more held-out positives than the hybrid for particular families, but coverage was far from clinically satisfactory. Accordingly the work **does not establish open-set novelty detection**.

A simple alternative percentile-rank OR fusion of XGBoost + Isolation Forest scored **AUROC 0.687**, which does not establish a superiority claim for fusion.

## 7. Explainability and calibration

The revised TreeSHAP analysis used **1,000 held-out simulated trajectories** (not the old Experiment 4 classifier). The leading XGBoost contributors were:

| feature                     |   mean_abs_shap |   importance_share_pct |
|:----------------------------|----------------:|-----------------------:|
| qty_per_day_slope           |           0.219 |                 17.594 |
| new_drugs_last60            |           0.148 |                 11.895 |
| ratio_mean_last3            |           0.147 |                 11.826 |
| qty_per_day_change          |           0.079 |                  6.316 |
| distinct_drugs_last60       |           0.067 |                  5.353 |
| qty_per_day_cv_last5        |           0.064 |                  5.156 |
| ratio_slope_last3           |           0.057 |                  4.615 |
| recent_all_event_gap_median |           0.056 |                  4.51  |

These attributions illuminate *which generated signals* the model uses. They do not infer clinical causality, indication, actual misuse, or actionable thresholds. Test calibration slope and calibration-in-the-large were evaluated **descriptively** from held-out outcomes (never used to recalibrate test predictions):

| model        |   Brier |   calibration_in_the_large |   calibration_slope |
|:-------------|--------:|---------------------------:|--------------------:|
| tree         |   0.201 |                     -0.13  |               1.001 |
| RF           |   0.194 |                     -0.155 |               0.992 |
| XGB          |   0.195 |                     -0.176 |               1.03  |
| XGB_snapshot |   0.209 |                     -0.118 |               0.982 |
| hybrid       |   0.194 |                     -0.168 |               1.008 |

The probabilities refer to simulation assignment at a synthetic ~33% prevalence; they are **not patient-level medication-misuse risk estimates**.

## 8. Scientific interpretation and limitations

1. Retrospectively recomputed, history-derived features provide a measurable advantage over the smaller limited-window feature set **under the chosen simulator**, but both groups contain temporal information and feature counts differ. Removing the two explicitly ordered slopes barely changed AUROC (95% CI of the difference crosses zero). Thus the evidence supports added historical summaries, **not** sequence-order learning or causally important temporal trends.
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
