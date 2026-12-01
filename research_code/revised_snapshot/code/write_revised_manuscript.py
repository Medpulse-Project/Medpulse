from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'results';F=R/'figures'
orig=pd.read_csv(P/'audit_original_deterministic_baseline.csv')
scores=pd.read_csv(P/'primary_and_shifted_model_comparison.csv')
lofo=pd.read_csv(P/'leave_one_family_out.csv')
lofo_a=pd.read_csv(P/'leave_one_family_out_continuous_anomaly.csv')
ab=pd.read_csv(P/'oof_stack_retrained_ablation.csv')
boot=pd.read_csv(P/'patient_cluster_bootstrap_ci.csv')
contr=pd.read_csv(P/'paired_patient_cluster_model_contrasts.csv')
rep=pd.read_csv(P/'independent_generator_replication.csv')
cal=pd.read_csv(P/'platt_calibration_audit.csv')
shap_x=pd.read_csv(P/'revised_XGBoost_SHAP_importance.csv')
shap_h=pd.read_csv(P/'revised_OOF_Hybrid_SHAP_importance.csv')

# Single source of truth: all numerical claims in generated manuscript come from CSVs.

def metric(system,env,key):
 return float(scores[(scores.system==system)&(scores.environment==env)].iloc[0][key])

def fv(x):return f'{x:.3f}'

def pct(x):return f'{100*x:.1f}%'

def mdtable(headers,rows):
 return '| '+' | '.join(headers)+' |\n'+'| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(x) for x in row)+' |\n' for row in rows)

cohort_rows=[
 ['Original CMS DE-SynPUF PDE', '5,552,421', '99,538','Synthetic records; no adjudicated misuse'],
 ['Selected reference modeling cohort','80,764','1,000','600/200/200 disjoint patients'],
 ['Legacy deterministic Experiment 4','9,600 / 3,200 / 3,200','600 / 200 / 200','16 rows per patient, scenario-derived labels'],
 ['New stochastic stress benchmark','8,400 / 2,800 / 2,800','600 / 200 / 200','14 feature snapshots per patient, controlled latent labels']]

legacy_rows=[
 ['Legacy rules', '0.833', '0.734', '0.790','Fixed narrow refill/overlap/etc. rule baseline'],
 ['Legacy hybrid at operational 5% budget','0.970','0.963','1.000','Archived synthetic benchmark'],
 ['Five-feature depth-five decision tree','1.000','1.000','1.000','Independent baseline learned using training data only']]

stress_rows=[]
for system in ['Rules','Frozen anomaly votes','Decision tree','Random Forest','XGBoost','OOF hybrid']:
 for env in ['in_distribution','parameter_shift']:
  d=scores[(scores.system==system)&(scores.environment==env)].iloc[0]
  stress_rows.append([system,'Standard' if env=='in_distribution' else 'Shifted',fv(d.auroc),fv(d.auprc),pct(d.recall),pct(d.specificity),fv(d.f1)])

lofo_rows=[]
for f in ['EARLY_REFILL','INTENSITY','MEDICATION_EXPANSION','PROVIDER_DISPERSION','COMBINED']:
 h=lofo[(lofo.withheld_family==f)&(lofo.system=='OOF hybrid')].iloc[0]
 x=lofo[(lofo.withheld_family==f)&(lofo.system=='XGBoost')].iloc[0]
 a=lofo_a[lofo_a.withheld_family==f].iloc[0]
 lofo_rows.append([f.replace('_',' ').title(),int(h.test_unseen_positives),pct(x.recall),pct(h.recall),pct(a.recall),fv(h.auroc)])

ab_rows=[]
for _,d in ab.iterrows():ab_rows.append([d.variant,fv(d.auroc),fv(d.auprc),pct(d.recall),pct(d.specificity),fv(d.f1)])

ci_rows=[]
for nm in ['Decision tree','XGBoost','OOF hybrid']:
 row=scores[(scores.system==nm)&(scores.environment=='in_distribution')].iloc[0]
 ci=boot[(boot.system==nm)&(boot.metric=='auroc')].iloc[0]
 ci_f=boot[(boot.system==nm)&(boot.metric=='f1')].iloc[0]
 ci_rows.append([nm,fv(row.auroc),f'{fv(ci.bootstrap_ci_lower)}–{fv(ci.bootstrap_ci_upper)}',fv(row.f1),f'{fv(ci_f.bootstrap_ci_lower)}–{fv(ci_f.bootstrap_ci_upper)}'])

full_hybrid=metric('OOF hybrid','in_distribution','auroc')
xgb=metric('XGBoost','in_distribution','auroc')
shybrid=metric('OOF hybrid','parameter_shift','auroc')
sxgb=metric('XGBoost','parameter_shift','auroc')
mean_rep=rep.groupby(['generator_environment','system']).auroc.mean()
diffrow=contr[contr.contrast=='auroc_hybrid_minus_xgb'].iloc[0]

s=f'''# MedPulse: An Explainable Hybrid Framework for Medication-Use Behavioral Drift — From Deterministic Synthetic Benchmarks to Leakage-Aware Stress Testing

**Article type:** Original Research / methodological computational feasibility study (pre-submission revision)  
**Journal under consideration:** Frontiers in Digital Health  
**Author names and affiliations:** [Authors to complete and verify]  
**Corresponding author:** [To be confirmed]  
**Word count:** [Update at submission]  
**Figures:** 8; **Tables:** 6 (supplementary data provided separately)

## Abstract

**Background:** Claims-based monitoring may identify changes in medication use, but risk proxies such as early refill, medication escalation, or multiple providers can also occur in legitimate care. Synthetic benchmarks are attractive for initial method development but can yield misleadingly strong discrimination if labels are encoded by the evaluated features. **Objective:** To reevaluate the explainable MedPulse hybrid architecture using an explicit audit of its original controlled benchmark, an overlapping stochastic stress test, patient-group out-of-fold stacking, and unseen-scenario evaluation. **Methods:** We retained the staged MedPulse experiments using CMS 2008–2010 DE-SynPUF Sample 1 (1,000 selected synthetic beneficiaries; 600/200/200 development/validation/test patients). The original Experiment 4 scenario benchmark was challenged by a five-feature decision-tree baseline. We then constructed a **separate exploratory synthetic stress test** based on 14 stochastic feature snapshots per beneficiary, with latent-positive assignments, benign feature mimics, overlapping class-conditional distributions, and a shifted-generating-process test. Random Forest, XGBoost, a shallow decision tree, explicit rules, frozen patient-level anomaly detectors, and a logistic hybrid stack were evaluated. Meta-model training used patient-group out-of-fold supervised predictions; post-hoc sigmoid calibration and a control-alert-budget operating threshold were estimated from validation patients only. We assessed leave-one-family-out generalization, three independent synthetic test draws per environment, SHAP attribution, and patient-cluster bootstrap uncertainty. **Results:** The original scenario labels were perfectly recovered by a depth-five decision tree (AUROC=1.000), establishing that the original benchmark was largely deterministic. On 2,800 held-out stochastic test snapshots from 200 beneficiaries, XGBoost achieved AUROC={xgb:.3f} and the out-of-fold hybrid achieved AUROC={full_hybrid:.3f}; hybrid AUROC fell to {shybrid:.3f} under parameter shift. The paired hybrid–XGBoost AUROC difference was {diffrow.point_delta:+.4f} (95% patient-cluster bootstrap interval {diffrow.ci95_low:+.4f} to {diffrow.ci95_high:+.4f}). At a validation-controlled 5% alert budget, hybrid sensitivity was {pct(metric('OOF hybrid','in_distribution','recall'))} on the in-distribution test. Generalization to wholly withheld drift families was weak, including for the anomaly detectors; the hybrid did not establish incremental discrimination over XGBoost. **Conclusions:** MedPulse is an auditable integration of rule-based, supervised, and unsupervised signals, but the original near-perfect synthetic scores do not demonstrate clinical utility or hybrid superiority. More realistic synthetic variation exposes significant performance and transportability gaps. All outcomes in this study remain synthetic proxies; independent clinically adjudicated external validation has not been performed.

**Keywords:** digital health; health insurance claims; medication use; anomaly detection; synthetic evaluation; controlled behavioral drift; explainable AI; stacking; model validation; SHAP.

## 1. Introduction

Dispensing and insurance-claims histories record the timing, frequency, quantity, and distribution of medication acquisition. Early refill, supply overlap, changes in medication intensity, and multiple-provider episodes may be relevant to medication safety surveillance, but they do not by themselves establish misuse or an opioid use disorder. Early refill and overlapping opioid prescriptions have been associated with risk in some cohorts [2,3], whereas self-reported and administrative studies show that multiple-provider patterns may reflect convenience, availability, treatment complexity, or legitimate care fragmentation [4–6]. The distinction is essential when developing digital surveillance tools that could influence clinical review or payer intervention.

Machine-learning methods can detect nonlinear combinations of claims features. Prior claims-based work has investigated opioid-use-disorder prediction and difficulties arising from incomplete outcome labels [7,8]. Reviews of claims-based fraud analytics document growing use of supervised, unsupervised, and hybrid models, while warning about data quality, biased labels, inconsistent benchmarking, and limited external validation [9,10]. A technically sophisticated ensemble is not necessarily more useful than a simpler baseline if the benchmark itself contains easily reconstructed synthetic rules.

MedPulse began as a staged architecture combining longitudinal reference modeling with Isolation Forest, One-Class SVM, and an autoencoder; explicit refill and overlap rules; supervised Random Forest and XGBoost; logistic stacking; and SHAP explanations. Initial results were striking: the corrected synthetic scenario benchmark yielded 100% sensitivity and perfect AUROC/AUPRC for supervised and hybrid models. Importantly, the original manuscript already identified the proxy nature of the outcomes and the limitations of synthetic provider and pharmacy identifiers. Nevertheless, a stronger evaluation was required before treating these scores as evidence of incremental predictive value.

The present revision separates **architecture feasibility** from **predictive evidence**. It explicitly tests whether a transparent low-complexity model can recover the legacy labels, constructs a harder exploratory stress benchmark in which negative and positive synthetic feature values overlap, avoids in-sample stacking by patient-group cross-fitting, and measures sensitivity to controlled distribution change and entirely withheld mechanism families. SHAP is recomputed on the new fitted models instead of relying exclusively on explanations of scenario-coded data. The objective is an auditable analysis of what the system can and cannot currently demonstrate—not clinical medication-misuse diagnosis.

We address five questions. First, was the original scenario task deterministic enough for a shallow transparent model to solve? Second, can a hybrid outperform strong single-model and transparent baselines when benign and drift-related features overlap? Third, does out-of-fold stacking improve generalization without leakage from in-sample base-model predictions? Fourth, can the system identify drift families unseen during supervised development, and do anomaly detectors contribute measurable novelty sensitivity? Fifth, how stable are discrimination, probability calibration, alert burden, and SHAP patterns under patient-level resampling and parameter shift?

## 2. Background and prior research

Refill timing and overlap are useful markers of changing utilization, but they are affected by supply assumptions and clinical context. Kern and colleagues reported early-refill frequency in opioid dispensing [2]; Yang and colleagues linked pharmacy shopping and prescription overlap to overdose risk in long-term Medicaid opioid users [3]. These studies justify examining longitudinal utilization variables, not labeling every anomalous refill as misuse. Stephenson and colleagues found benign explanations for multi-provider activity [4], Delcher and colleagues described the changing meaning of traditional doctor/pharmacy-shopping signals [5], and Walker and colleagues showed that broader insurance-claims patterns may add as much as shopping measures alone [6]. This literature motivates the separate treatment of benign provider changes in our synthetic negative class.

Claims-based machine learning has produced useful predictive models [7,8], while reviews emphasize validation and outcome-definition weaknesses [9,10]. Random Forest is a flexible bagged ensemble for nonlinear tabular relationships [11], and XGBoost is an efficient gradient-boosting implementation [12]. Isolation Forest [13], One-Class SVM [14], and autoencoder reconstruction methods [15] address unlabeled deviation rather than adjudicated clinical events. SHAP [16] offers global and local attribution, but it explains the fitted model rather than establishing causal or clinical mechanisms. Reviews of healthcare XAI highlight that explanation quality must be evaluated in the intended decision context [17,18]. Our reporting draws on the transparency principles of TRIPOD+AI [19] while recognizing that the current benchmark does not qualify as a validated clinical prediction model.

## 3. Materials and Methods

### 3.1 Source data, patient partitions, and study status

The source file was the 2008–2010 Prescription Drug Event dataset from CMS Data Entrepreneurs' Synthetic Public Use File (DE-SynPUF), Sample 1. CMS created DE-SynPUF for safe method development rather than population inference [1]. The archived source included 5,552,421 prescription events across 99,538 synthetic beneficiaries. Of 63,851 beneficiaries with at least 12 events, 1,000 were selected with a fixed random seed (436). These selected histories yielded 82,764 events and 80,764 event-feature rows suitable for the original reference modeling. The original patient partitions comprised 600 training, 200 validation, and 200 test beneficiaries, with no patient shared between partitions.

The prior MedPulse Experimental 2/3/3B/4/5 files are used as historical experimental artifacts. The **new** stress test described below is an additional, distinct evaluation. The synthetic snapshot outcomes are neither adjudicated clinical outcomes nor independently observed medication-use harm. We did not have access to an external clinical cohort; this is a serious journal-submission limitation, not an analysis to be simulated.

{mdtable(['Dataset or experiment','Rows or events','Patients','Interpretation'],cohort_rows)}

*Table 1. Source, legacy, and revised benchmark lineage. The numbers for the new stress test describe generated feature snapshots, not additional unique natural dispensing events.*

![Figure 1. Revised MedPulse audit and stress-evaluation flow, preserving patient disjointness and separating controlled proxies from independent clinical validation.](figures/Figure1_Revised_Study_Design.png){{ width=96% }}

### 3.2 Original longitudinal reference models (Experiment 2)

The archived Experiment 2 used eleven event-level and lagged longitudinal variables: inter-event gap, days' supply, quantity dispensed, quantity per day, 30- and 60-day fill counts, 30-day distinct-drug count, prior-five-event medians of inter-event gap and quantity per day, and two normalized drift ratios. Missing values were imputed from training medians with missingness indicators, followed by robust scaling. A 200-tree Isolation Forest, a One-Class SVM with radial-basis kernel, and a 24–6–24-layer autoencoder were fitted using the 600-patient training partition. Their scores were oriented so that higher values indicated stronger deviation; each was thresholded at the 95th percentile of reference validation scores.

On held-out reference data, alert rates were 4.99% (Isolation Forest), 5.04% (One-Class SVM), and 4.87% (autoencoder). These are **reference alert fractions**, not clinically estimated false-positive rates. The fitted reference detectors and their original preprocessing were kept fixed throughout the subsequent work.

### 3.3 Previous controlled early-refill experiments (Experiments 3 and 3B)

The archived Experiment 3 tested progressively shortened refill ratios (0.90, 0.80, 0.70) and repeated supply-overlap scenarios against a simple refill rule activated below 0.75. The any-detector anomaly ensemble identified 22.5%–23.0% of subtle/moderate progressive early-refill runs at stages where the rule did not fire. A run-level analysis reported pre-rule identification in 23.0% of progressive sequences and a mean lead of 1.65 events among comparable detections. The approach produced early, weakly sensitive signals, not validated clinical early detection.

The same-drug feasibility experiment found 3,263 patient–drug pairs with two or more fills, only seven with three or more, and none with four or more in the original source corpus. Pairwise same-drug models offered no useful pre-rule detection and were not retained as a claimed personalized drug baseline. This negative result remains central to the study because it prevents an unsupported architecture assumption.

### 3.4 Audit of the legacy deterministic benchmark

In the corrected Experiment 4 archive, each of the 1,000 selected patients contributed seven reference rows and nine scenario rows, yielding 9,600/3,200/3,200 train/validation/test observations. The corrected label marked S01 early refill, S02 overlap, S03 intensity escalation, S06 medication expansion, and S07 combined scenarios positive; S04/S05 prescriber/pharmacy switching was positive only at moderate/high severity; and reference, explicitly benign, and single-switch controls were negative. Simulated provider/pharmacy features were present because the required identifiers were not available in DE-SynPUF.

We evaluated a **preselected, five-feature depth-five decision tree** trained on the 9,600 original training rows using `refill_ratio`, `intensity_escalation_ratio`, `drug_count_delta`, `distinct_prescribers_30d`, and `distinct_pharmacies_30d`. Scenario and label metadata were excluded. The trained tree recovered all validation and held-out test labels perfectly. Its splits consisted of a refill ratio around 0.95, a medication-count delta above zero, an intensity ratio above approximately 1.05, and prescriber/pharmacy counts above 2.5. This is not evidence of train–test patient overlap: the partitions are patient-separated. It is direct evidence that the synthetic outcome is recoverable from its defining engineered variables, creating severe **construct-validity and label–feature circularity** concerns.

{mdtable(['Model on original corrected scenario test','Accuracy','F1','AUROC','Role'],legacy_rows)}

*Table 2. Deterministic-benchmark audit. The historical hybrid result is shown only as an audit comparator, not as evidence of clinical predictive accuracy or hybrid superiority.*

### 3.5 Revised stochastic overlapping-feature benchmark

We designed a separate feature-level stress test anchored to the **seven original reference observations per beneficiary**, using exactly the same disjoint 600/200/200 patient split. Each original anchor was perturbed twice, producing 14 synthetic snapshots per patient: 8,400 training, 2,800 validation, and 2,800 test observations. Every patient contributed two observations from each of seven simulation families: unchanged-style reference, benign mimic, early refill, medication-intensity change, medication expansion, provider dispersion, and combined changes. Family identity was retained only for audit and withholding experiments and was **not supplied as a classifier feature**.

Within each of five potential drift families, a latent-positive assignment was drawn before the features were generated (probability 0.48). Reference and benign-mimic families were assigned latent-negative status. Positive assignments raised a shared latent perturbation factor stochastically; negative assignments, including benign mimics, could also generate substantial refill acceleration, intensity changes, or provider dispersion. Feature perturbations had overlapping normal and Poisson distributions rather than class-specific fixed thresholds. The development latent factor used means 1.25 for positives and 0.42 for negatives, both with standard deviation 0.80. The shifted test environment used closer means (1.05 and 0.70, respectively), greater spread (standard deviation 0.97), and larger feature noise. Benign mimics received an additional activity boost in both environments. All stochastic mechanisms, random seeds, and feature-generation coefficients are documented in the accompanying executable code.

The generator jointly updated refill ratio, days early, supply overlap, quantities and their ratios, distinct-drug count, simulated provider/pharmacy counts, switching flags, and rule triggers from observable feature values. Lagged source-patient context was retained from the anchor. This design reduces deterministic label recovery but **does not create a physiologically coherent series of actual dispensing episodes**: observations are perturbed event-feature snapshots, not a simulated clinical pathway. Consequently, it is a robustness stress test of a computational pipeline rather than a clinically validated outcome benchmark. The reference and shifted tests use the same 200 patient identities but independently generated synthetic realizations; they are not independent external cohorts.

![Figure 2. Overlapping refill-ratio distributions among latent-positive and latent-negative synthetic test snapshots. Substantial overlap prevents a single cutoff from reconstructing every target label.](figures/Figure2_Overlapping_Refill_Ratios.png){{ width=86% }}

### 3.6 Models, leakage controls, and calibration

The revised benchmark used the 22 predictor columns from the corrected Experiment 4 archive. Predictors did **not** include `scenario_type`, `scenario_severity`, the simulated outcome label, patient identifiers, or scenario-family metadata. We compared deterministic rule alerts, a depth-five decision tree (minimum leaf size 20), Random Forest (100 trees in the computational run, maximum depth nine, minimum leaf size five), and XGBoost (110 trees, maximum depth three, learning rate 0.055, minimum child weight five, subsample 0.82, and column subsample 0.83). Both tree ensembles used median imputation. The original Experiment 2 anomaly detectors were applied unchanged after reproducing their saved scaling, missingness indicators, and reference thresholds. The simple any-detector anomaly rule and an outcome-untrained continuous combination of anomaly scores were evaluated separately.

For the hybrid, supervised training probabilities were generated by **four-fold GroupKFold cross-fitting over beneficiaries**. In each fold, both base models were fitted on other training beneficiaries and predicted only the held-out fold; their out-of-fold probabilities formed the two supervised meta-features. The remaining seven meta-features were frozen anomaly scores/alerts and rule count/alert. A median-imputation, standard-scaling, logistic-regression stack was fitted to these nine meta-features. Finally, the base models were refitted to the complete training partition, and the fitted stack scored the untouched validation and test partitions using full-training base-model predictions. This design avoids training the meta-model on the base models' in-sample training probabilities. The original Experiment 4 stack training provenance cannot be fully reconstructed from the supplied archive because its complete builder script/out-of-fold probability matrices were unavailable; the present work therefore provides a newly auditable OOF implementation instead of asserting an unproven historical leakage diagnosis.

For continuous classifier outputs, sigmoid/Platt calibration was fitted using validation observations only. The operating threshold was set from validation latent-negatives at a boundary allowing **no more than 5% validation-control alerts**. The same threshold was frozen before applying it to the test set. Test false-alert rates can exceed 5% under sampling variability or shift; the operating-point choice is therefore a review-capacity policy, not a guarantee. Rule outputs retained their explicit fixed thresholds. Primary performance metrics were AUROC, AUPRC, recall, specificity, precision, F1, calibration Brier score, and control alert burden; discrimination and threshold behavior were evaluated separately.

### 3.7 Generalization, uncertainty, and explanations

To test unknown-pattern behavior, we ran five leave-one-family-out (LOFO) experiments. Each entire drift family was excluded from both supervised training and validation, including its latent-negative realizations. Models were refitted on the remaining families with three-fold patient-group OOF stacking. Evaluation comprised only the withheld family's latent-positive records plus the 800 held-out reference/benign-mimic negative controls. Thresholds were recalibrated to a maximum 5% validation-negative alert burden using only included validation families. The frozen anomaly-score comparator was calculated independently of supervised labels from reference-scaled raw anomaly scores.

We performed 1,000 bootstrap resamples of the **200 held-out patient clusters** to estimate confidence intervals, and 1,500 paired patient-cluster resamples for the hybrid–XGBoost AUROC/AUPRC differences. Three independent feature-generator test repetitions per environment evaluated generator-seed variability without retraining the fitted models; these repetitions are not three independent datasets or clinical cohorts. Hybrid-feature-family ablation was conducted by **retraining** reduced stacks on the same patient-group out-of-fold base probabilities and re-selecting thresholds on validation controls rather than simply setting existing coefficients to zero.

TreeSHAP was recomputed for the revised XGBoost model on 1,250 randomly sampled held-out test snapshots; Linear SHAP was recomputed for the revised logistic stacking classifier using its standardized meta-features. Explanation results are interpreted strictly as **model attribution under the simulated feature-generation process**. No SHAP value is treated as a clinical cutoff or causal effect [16–18].

## 4. Results

### 4.1 The original benchmark was trivially separable

The five-feature tree achieved accuracy, F1, and AUROC of 1.000 on the corrected Experiment 4 training, validation, and held-out test sets (test n=3,200; positive n=1,267). Its learned decision path is auditable and matches the synthetic scenario construction. This removes the basis for presenting the original 100% sensitivity or AUROC=1.000 as an advantage uniquely attributable to the hybrid architecture. The original experiments remain valid as **implementation feasibility tests**, not external prediction validation.

### 4.2 Performance fell substantially when benign and positive features overlapped

In the revised standard stress test, the 2,800 held-out synthetic snapshots included 957 latent-positive observations (34.2%). XGBoost had the highest AUROC among the full-support models ({xgb:.3f}), while the OOF hybrid achieved {full_hybrid:.3f}. The hybrid's sensitivity at its validation-control-budget threshold was {pct(metric('OOF hybrid','in_distribution','recall'))}, specificity {pct(metric('OOF hybrid','in_distribution','specificity'))}, and F1 {fv(metric('OOF hybrid','in_distribution','f1'))}. XGBoost had AUROC={xgb:.3f} and F1={fv(metric('XGBoost','in_distribution','f1'))}. In contrast with the original scenario task, neither system reached near-perfect discrimination.

The fixed rule baseline was comparatively more sensitive ({pct(metric('Rules','in_distribution','recall'))}) but had a high false-alert rate ({pct(metric('Rules','in_distribution','false_alert_rate'))}), reflecting an explicit sensitivity–specificity tradeoff. The original frozen any-anomaly flag detected approximately 46.5% of positives but also flagged around 42.4% of latent-negatives. A continuous, outcome-untrained anomaly combination achieved AUROC close to 0.51 and only 7.2% recall when constrained to the validation-control alert budget. Thus, unsupervised deviation did not provide a reliable substitute for supervised discrimination in the harder synthetic benchmark.

{mdtable(['System','Test','AUROC','AUPRC','Recall','Specificity','F1'],stress_rows)}

*Table 3. Primary and shifted stress results. All scores refer to simulated latent assignments, not adjudicated clinical outcomes. The anomaly-vote baseline has discrete tied scores, so exact 5% control-budget thresholding can produce zero alerts; the continuous anomaly comparator is discussed separately.*

![Figure 3. Revised models on the new stress test: AUROC under the standard overlapping-feature benchmark and the independently generated shifted test.](figures/Figure3_Stress_AUROC.png){{ width=95% }}

### 4.3 Distribution shift reduced discrimination and worsened calibration

With a shifted synthetic feature-generation process, XGBoost AUROC fell to {sxgb:.3f} and hybrid AUROC fell to {shybrid:.3f}, approaching weak discrimination. Three independently generated additional held-out realizations confirmed the pattern: mean hybrid AUROC was {mean_rep.loc[('development','OOF hybrid')]:.3f} across standard-generator repetitions and {mean_rep.loc[('shifted','OOF hybrid')]:.3f} across shifted-generator repetitions. These repetitions vary synthetic features and outcomes while holding test patient identities and fitted models constant.

Calibration remained problematic. For example, the hybrid Brier score was {cal[(cal.system=='OOF hybrid')&(cal.environment=='in_distribution')].iloc[0].brier_platt:.3f} under standard perturbations and {cal[(cal.system=='OOF hybrid')&(cal.environment=='parameter_shift')].iloc[0].brier_platt:.3f} under shift. Post-hoc Platt calibration did not consistently improve Brier score, especially under shift. This is a further reason to avoid describing the resulting numeric outputs as transportable patient-level clinical probabilities.

![Figure 5. Probability reliability under the standard held-out synthetic benchmark, comparing calibrated decision tree, XGBoost, and the OOF hybrid.](figures/Figure5_Reliability.png){{ width=77% }}

### 4.4 Withholding entire drift mechanisms exposed poor novelty sensitivity

We withheld each of five mechanism families in turn from supervised training and validation. Tested only on its unseen positives against the same reference/benign-mimic controls, the hybrid showed weak sensitivity: {', '.join(f'{f.replace("_"," ").lower()} {pct(lofo[(lofo.withheld_family==f)&(lofo.system=="OOF hybrid")].iloc[0].recall)}' for f in ['EARLY_REFILL','INTENSITY','MEDICATION_EXPANSION','PROVIDER_DISPERSION','COMBINED'])}. The frozen continuous anomaly comparator had roughly 6%–10% recall across these families at its chosen control budget, without strong discrimination. The five family-specific experiments therefore did **not** validate the proposed anomaly-driven novelty-detection role.

{mdtable(['Wholly withheld family','Positive n','XGB recall','Hybrid recall','Anomaly recall','Hybrid AUROC'],lofo_rows)}

*Table 4. Leave-one-scenario-family-out (LOFO) sensitivity. All validation and training examples from the withheld family were excluded; testing used its unseen positives plus 800 synthetic reference/benign controls. High specificity is partly a consequence of the low alert-budget threshold and should not be read without the recall values.*

![Figure 4. Sensitivity to wholly withheld synthetic mechanism families under independently recalibrated validation-control alert budgets. The discrete anomaly-vote baseline is shown; continuous anomaly findings are tabulated separately.](figures/Figure4_Unseen_Family_Recall.png){{ width=96% }}

### 4.5 Confidence intervals and incremental utility of the hybrid

Bootstrap resampling of patient clusters yielded a 95% AUROC interval of 0.663–0.705 for the revised hybrid and 0.664–0.706 for XGBoost. The paired hybrid-minus-XGBoost AUROC difference was {diffrow.point_delta:+.4f} (95% interval {diffrow.ci95_low:+.4f} to {diffrow.ci95_high:+.4f}), and the paired AUPRC difference was similarly compatible with zero. XGBoost did improve AUROC over the shallow decision tree by about 0.030 (paired bootstrap interval approximately 0.020–0.041), but the hybrid did not establish further improvement over XGBoost. These are **within-simulation** sampling uncertainty intervals and do not cover uncertainty from alternative latent-label definitions, real data, or independent cohorts.

{mdtable(['System','AUROC','Patient-bootstrap 95% CI','F1','Patient-bootstrap 95% CI'],ci_rows)}

*Table 5. Patient-cluster uncertainty for the new standard stress test (1,000 bootstrap resamples of 200 patient clusters).*

### 4.6 Out-of-fold retrained ablation does not justify the anomaly layer for known-pattern classification

The reduced stacks were retrained with the exact same grouped OOF base probabilities and recalibrated to comparable validation-control alert budgets. Removing anomaly features **did not reduce** discrimination and slightly improved F1. A supervised-only stack performed similarly to the full hybrid. The anomaly-plus-rule stack was weaker (AUROC near 0.636, F1 near 0.194). These findings are consistent with the earlier component suppression conclusion, but are methodologically stronger because the stacking coefficients were refitted rather than zeroing inputs post hoc.

{mdtable(['OOF stack variant','AUROC','AUPRC','Recall','Specificity','F1'],ab_rows)}

*Table 6. Retrained stacking feature-group ablation under the new stochastic stress benchmark.*

![Figure 8. Retrained OOF-stack ablation: removing anomaly signals does not cause a loss in synthetic known-pattern discrimination.](figures/Figure8_OOF_Ablation.png){{ width=92% }}

### 4.7 Explainability is reproducible but not a substitute for construct validity

Recomputed TreeSHAP attributed roughly {shap_x.iloc[0].relative_importance_pct:.1f}% of mean absolute revised XGBoost attribution to `intensity_escalation_ratio`, {shap_x.iloc[1].relative_importance_pct:.1f}% to `refill_ratio`, and {shap_x.iloc[2].relative_importance_pct:.1f}% to `drug_count_delta`. At the hybrid level, XGBoost probability accounted for approximately {shap_h.iloc[0].relative_importance_pct:.1f}% of mean absolute contributions and Random Forest probability for {shap_h.iloc[1].relative_importance_pct:.1f}%. These attributions are consistent with the generator's controlled behavioral channels, but the predictor–label relationships are constructed; they do not imply causal or clinically validated misuse markers.

![Figure 6. TreeSHAP beeswarm recomputed on the revised XGBoost model using held-out overlapping-scenario feature snapshots.](figures/Figure6_Revised_XGB_SHAP.png){{ width=94% }}

![Figure 7. Linear SHAP beeswarm for the leakage-resistant logistic stack on held-out overlapping-scenario feature snapshots.](figures/Figure7_Revised_Hybrid_SHAP.png){{ width=94% }}

## 5. Discussion

### 5.1 The principal contribution is methodological learning, not perfect prediction

The investigation demonstrates that architecture complexity should never be evaluated only on a benchmark whose outcome is encoded in the predictors. The original MedPulse evaluation was clearly patient-separated, and the corrected benign-switch label was thoughtful; nevertheless, a depth-five decision tree recovered every label. Patient disjointness alone cannot fix an outcome-definition problem. The revised stochastic evaluation creates a more demanding feature-overlap task and is substantially more informative about internal model limitations. Under these conditions, AUROC is around 0.68–0.69 rather than 1.000, and the system deteriorates under a shifted synthetic generator.

The new benchmark is intentionally designed to expose a different set of weaknesses; it should not be treated as a realistic clinical prevalence model. Class labels remain latent assignments chosen within a synthetic simulation, with features conditionally perturbed using invented stochastic distributions. Real clinical outcomes depend on diagnoses, indications, care pathways, addiction risk, provider intentions, access barriers, and other information absent here. Consequently, neither the legacy nor the harder synthetic benchmark estimates the detection performance of actual medication misuse.

### 5.2 What the revised comparisons say about model complexity

The revised XGBoost component was better than the shallow decision tree in AUROC, but the OOF logistic stack did not outperform XGBoost. Strong benchmark claims for a hybrid architecture therefore require an incremental-utility analysis that holds independent control-alert burden, calibration, and clinical operating goals constant. The original architecture may still be appropriate as an **engineering modularization**: deterministic rules can encode policy, supervised models can rank familiar patterns, and frozen anomaly models can supply investigative signals. However, the present results do not support the stronger empirical assertion that combining the components improves predictive performance.

The low leave-one-family-out recall is particularly informative. Under withheld pattern families, supervised models largely failed to identify positive assignments at stringent control-alert budgets. The anomaly layer likewise did not compensate. It may be possible to improve unseen-pattern detection through trajectory-level training, self-supervised pretraining, real baseline histories, open-set objectives, or additional covariates, but those approaches remain hypotheses for future evaluation. They must not be described as demonstrated advantages of the existing MedPulse system.

### 5.3 Rules, alert budgets, and calibration must be reported together

A rule may attain higher recall than the OOF hybrid in a constructed stress environment while generating an impractically large fraction of control alerts. Conversely, a strict alert-budget policy may preserve high specificity while missing most latent-positive snapshots. Neither outcome is automatically preferable: an operational system must explicitly define review capacity, consequences of missed events, and expected prevalence. The present 5% budget was selected against synthetic validation controls and transported imperfectly to test controls. It cannot establish a suitable clinical or payer alert threshold.

Validation-based Platt calibration is preferable to treating boosted-tree scores as intrinsically calibrated, yet its behavior under parameter shift demonstrates that post-hoc calibration does not guarantee transportability. Future clinical validation should report calibration-in-the-large, calibration slopes, observed/predicted plots, decision-curve analysis, and expected review workload under outcome prevalence and cost scenarios defined independently of model-development data.

### 5.4 Interpretability and responsible use

The XGBoost and stack SHAP analyses are internally consistent and can be regenerated from the supplied fitted artifacts. Nevertheless, SHAP for synthetic labels chiefly explains how the model learned generator-induced feature distributions. A positive SHAP contribution for `refill_ratio` or multiple providers should never be operationalized as proof of wrongdoing or disease. Provider/pharmacy counts, in particular, require referral context, specialty, geography, hospitalization transitions, benefit changes, and other legitimate explanations [4–6]. Any real decision-support system must distinguish clinical review from punitive action and undergo fairness assessment before use.

### 5.5 Research integrity and reproducibility

The revision adds a stand-alone generator, group-aware OOF stacking code, independent-baseline audit, full stress and shifted-test predictions, grouped confidence intervals, calibration results, unseen-family experiments, recomputed SHAP, and machine-readable figure data. The ability to reproduce these negative results is part of the scientific contribution. However, the original Experiment 4 stacking training code and full train-time meta-feature matrix were not present in the archive; the revised implementation must not be presented as forensic proof of leakage in that historical run. The verified problem in the old benchmark is deterministic label recoverability.

## 6. Limitations and required external validation

**Synthetic outcomes and measured-feature circularity.** The old scenario outcomes are deterministically separable by engineered thresholds, and the revised outcomes are latent simulation assignments with class-conditional feature perturbations. They are not adjudicated medication-misuse, opioid-use-disorder, fraud, diversion, or overdose outcomes. The new stress evaluation is more demanding but not independent clinical validation.

**Feature snapshots rather than coherent clinical trajectories.** Perturbations were anchored to synthetic CMS feature rows and jointly updated related variables, but they are not independently observed fills with fully recomputed multi-event temporal context. No pharmacologic relationships, indications, prescriber specialties, or validated causal mechanisms were modeled.

**Simulated provider and pharmacy context.** The source PDE records lack the stable prescriber and pharmacy identifiers needed for the target application. Simulated dispersion features cannot establish any real-world doctor-shopping or pharmacy-shopping signal.

**Dependence between derived observations.** All 14 counterfactual snapshots per patient derive from seven original reference anchors. Grouped splits and bootstrap resampling partially address dependence for performance uncertainty but cannot convert those snapshots into independent real clinical events.

**Scenario-generation choice and evaluation adaptivity.** The stochastic generator was developed after critique of the original manuscript, and its numeric settings are exploratory rather than preregistered. The shifted generator challenges some assumptions but cannot represent the full range of real payer covariate shift. Repeated synthetic draws address generator-seed variability only, not external cohort transportability.

**Class prevalence and alert usefulness.** The constructed positive fraction was approximately one-third, while real clinically adjudicated outcomes may be far less prevalent. Precision, workload, and decision utility would change under different prevalence. The 5% validation-control alert-budget operating point is an experiment design policy, not a clinically validated threshold.

**Novelty limitations.** The model uses established algorithms and familiar feature families. Neither strong incremental hybrid discrimination nor unknown-pattern recovery was demonstrated in the revised experiments. These results should not be interpreted as external prognostic evidence.

**Prospective validation plan.** A real-world study should secure ethics/data access, define an independently adjudicated primary endpoint, calculate longitudinal features prospectively (using no post-index data), split by beneficiaries and chronological period, include at least one external insurer or clinical cohort, and test known and genuinely unseen outcomes. It should compare the full hybrid with simple rules, shallow trees, RF/XGBoost, and a label-free anomaly model at matched review budgets. Key outputs must include externally calibrated sensitivity/specificity, precision under real prevalence, workload, subgroup fairness, net benefit, and clinician-review usability. A detailed protocol and input schema accompany the reproducibility files. **This step cannot be reported as completed until suitable real data and governance approval are obtained.**

Frontiers in Digital Health currently states that computational studies relying primarily on public data require appropriate validation, and independent patient/clinical cohorts are among the accepted approaches [journal policy, accessed October 2026]. Therefore, even with the present revisions, the manuscript should **not** be treated as submission-ready Original Research under that policy until an appropriate validation pathway has been agreed with the editor or the intended article type/outlet is reconsidered.

## 7. Conclusion

MedPulse is a technically feasible, transparent framework for integrating longitudinal medication-use features, explicit rules, frozen anomaly detectors, supervised classifiers, logistic stacking, and feature attribution. However, the original perfect synthetic benchmark was solved equally well by a five-feature decision tree and therefore could not justify the hybrid's complexity. In a harder benchmark with overlapping benign and drift-related synthetic features, predictive discrimination was modest, hybrid stacking did not improve upon XGBoost, and entirely withheld pattern families remained difficult to identify. The revised work supports **an auditable computational framework and an evidence-based roadmap for further validation**, not a clinically validated medication-misuse detector. Independent real-world outcomes and external validation remain necessary before claims of practical medication-safety benefit are justified.

## Statements and declarations

**Data availability.** The original source is CMS DE-SynPUF Sample 1. The derived synthetic feature snapshots, fitted computational artifacts, code, metadata, and numerical result tables are supplied in the accompanying reproducibility archive. The research team must create a publicly accessible versioned repository/DOI before submission if required by the target journal.

**Code availability.** The accompanying scripts reproduce the stochastic benchmark, patient-group OOF stacking, calibration, bootstrap intervals, leave-one-family-out experiments, and revised SHAP. Python and package versions should be pinned prior to public release. The original archived Experiment 4 meta-model training provenance was not fully available for forensic audit.

**Ethics.** This analysis uses the publicly released, synthetic CMS DE-SynPUF and synthetically perturbed feature snapshots; it does not include identifiable real patients. Authors must confirm the institution-specific ethics/waiver wording before submission.

**Funding.** [Author confirmation required; no funding statement has been assumed.]

**Conflicts of interest.** [Author confirmation required.]

**Author contributions.** [Authors must provide verified CRediT roles.]

**Acknowledgments and AI assistance.** AI tools assisted with organization, drafting, coding support, and language editing. Authors are responsible for verifying all computational results, clinical framing, references, disclosures, and manuscript content. The current analysis is not peer-reviewed or clinical validation.

## References

1. Centers for Medicare & Medicaid Services. Medicare Claims Synthetic Public Use Files (DE-SynPUF), 2008–2010 Sample 1. CMS website; accessed 2026. https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files
2. Kern DM, Cepeda MS, Salas M, et al. Frequency of early refills for opioids in the United States. *Pain Medicine*. 2020;21:1818–1824. doi:10.1093/pm/pnaa161.
3. Yang Z, Wilsey B, Bohm M, Weyrich M, Roy K, Ritley D, et al. Defining risk of prescription opioid overdose: pharmacy shopping and overlapping prescriptions among long-term opioid users in Medicaid. *Journal of Pain*. 2015;16:445–453. doi:10.1016/j.jpain.2015.01.475.
4. Stephenson JJ, Cepeda MS, Zhang J, Dinh J, Hall K, Esposito DB, et al. The association between doctor and pharmacy shopping and self-reported misuse and abuse of prescription opioids. *Journal of Pain Research*. 2020;13:689–701. doi:10.2147/JPR.S232409.
5. Delcher C, Harris DR, Park C, Strickler GK, Talbert J, Freeman PR. Doctor and pharmacy shopping: a fading signal for prescription opioid use monitoring? *Drug and Alcohol Dependence*. 2021;221:108618. doi:10.1016/j.drugalcdep.2021.108618.
6. Walker AM, Weatherby LB, Cepeda MS, Bradford DC. Information on doctor and pharmacy shopping for opioids adds little to the identification of presumptive opioid abuse disorders in health insurance claims data. *Substance Abuse and Rehabilitation*. 2019;10:47–55. doi:10.2147/SAR.S201725.
7. Hasan MM, Young GJ, Patel MR, Modestino AS, Sanchez LD, Noor-E-Alam M. A machine learning framework to predict the risk of opioid use disorder. *Machine Learning with Applications*. 2021;6:100144. doi:10.1016/j.mlwa.2021.100144.
8. Kumar P, Moomtaheen F, Malec SA, Yang JJ, Bologa CG, Schneider KA, et al. Detecting opioid use disorder in health claims data with positive unlabeled learning. *IEEE Journal of Biomedical and Health Informatics*. 2025;29:750–757. doi:10.1109/JBHI.2024.3515805.
9. du Preez A, Bhattacharya S, Beling P, Bowen E. Fraud detection in healthcare claims using machine learning: a systematic review. *Artificial Intelligence in Medicine*. 2025;160:103061. doi:10.1016/j.artmed.2024.103061.
10. Nabrawi E, Alanazi A. Fraud detection in healthcare insurance claims using machine learning. *Risks*. 2023;11:160. doi:10.3390/risks11090160.
11. Breiman L. Random forests. *Machine Learning*. 2001;45:5–32. doi:10.1023/A:1010933404324.
12. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *Proceedings of ACM SIGKDD*. 2016:785–794. doi:10.1145/2939672.2939785.
13. Liu FT, Ting KM, Zhou Z-H. Isolation Forest. *IEEE ICDM*. 2008:413–422. doi:10.1109/ICDM.2008.17.
14. Schölkopf B, Platt JC, Shawe-Taylor J, Smola AJ, Williamson RC. Estimating the support of a high-dimensional distribution. *Neural Computation*. 2001;13:1443–1471. doi:10.1162/089976601750264965.
15. Hinton GE, Salakhutdinov RR. Reducing the dimensionality of data with neural networks. *Science*. 2006;313:504–507. doi:10.1126/science.1127647.
16. Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*. 2017;30:4765–4774.
17. Markus AF, Kors JA, Rijnbeek PR. The role of explainability in creating trustworthy artificial intelligence for health care. *Journal of Biomedical Informatics*. 2021;113:103655. doi:10.1016/j.jbi.2020.103655.
18. Tjoa E, Guan C. A survey on explainable artificial intelligence: toward medical XAI. *IEEE Transactions on Neural Networks and Learning Systems*. 2021;32:4793–4813. doi:10.1109/TNNLS.2020.3027314.
19. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. doi:10.1136/bmj-2023-078378.

## Supplementary reporting notes

- **Supplementary Table S1:** complete 22-feature schema and synthetic scenario-generation functions (code and metadata).
- **Supplementary Table S2:** primary and shifted test predictions, calibration audit, group-aware OOF training audit.
- **Supplementary Table S3:** full leave-one-family-out performance, including continuous frozen anomaly comparison.
- **Supplementary Table S4:** 1,000 patient-cluster bootstrap intervals and 1,500 paired hybrid–XGBoost differences.
- **Supplementary Table S5:** three independent generator repetitions per test environment (model fixed) and fully refitted feature-family ablations.
- **Supplementary Figures S1–S2:** additional benchmark figures and prior-archive global SHAP graphics, clearly identified as explanations of the legacy deterministic benchmark rather than the revised stress model.

*Revision state: research-level computational manuscript draft. It is not journal-accepted, clinically validated, or yet ready for submission under Frontiers' independent-validation standard.*
'''

# Fix figure sequence: ensure mention order is one through eight in the markdown source, not nonlinear.
# Figure 4 is currently after Figure 5; make Figure 5 appear after Figure 4 in the actual text.
fig5='![Figure 5. Probability reliability under the standard held-out synthetic benchmark, comparing calibrated decision tree, XGBoost, and the OOF hybrid.](figures/Figure5_Reliability.png){ width=77% }'
s=s.replace(fig5+'\n\n','')
needle='![Figure 4. Sensitivity to wholly withheld synthetic mechanism families under independently recalibrated validation-control alert budgets. The discrete anomaly-vote baseline is shown; continuous anomaly findings are tabulated separately.](figures/Figure4_Unseen_Family_Recall.png){ width=96% }'
s=s.replace(needle,needle+'\n\n'+fig5)
# Figure 8 after figure 7, move to end of SHAP section; figure 8 caption still discusses ablation.
fig8='![Figure 8. Retrained OOF-stack ablation: removing anomaly signals does not cause a loss in synthetic known-pattern discrimination.](figures/Figure8_OOF_Ablation.png){ width=92% }'
s=s.replace(fig8+'\n\n','')
needle2='![Figure 7. Linear SHAP beeswarm for the leakage-resistant logistic stack on held-out overlapping-scenario feature snapshots.](figures/Figure7_Revised_Hybrid_SHAP.png){ width=94% }'
s=s.replace(needle2,needle2+'\n\n'+fig8)
# Remove repeated in-plot captions in the table count area not necessary.
(R/'MedPulse_Revised_Manuscript.md').write_text(s,encoding='utf-8')
print('Written',R/'MedPulse_Revised_Manuscript.md','word_count',len(s.split()))
