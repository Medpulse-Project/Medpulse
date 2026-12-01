# MedPulse supplementary methods: computational reproducibility and experimental boundaries

**Scope:** This supplement accompanies the BioMedInformatics pre-submission scientific revision. All analyzed CMS DE-SynPUF records and generated outcomes are synthetic. No private insurer claims or adjudicated medication-misuse events were included in modeling or validation. Post-review experiments 7--9B were devised after examining original study results and a structured external AI-generated critique; they are exploratory.

## A. Data lineage, grouped partitions, and code provenance

- Original source: CMS 2008--2010 DE-SynPUF Prescription Drug Event file, Sample 1. The selected 1,000 synthetic beneficiaries had 82,764 valid-supply records after filtering. The earlier event-feature pipeline used 80,764 rows after two warm-up events per person; Experiment 6 used the 82,764 dated, supply-valid events as its historical source.
- Patient-group train/validation/test: 600/200/200 beneficiary IDs, reused in every evaluation. The 200 validation IDs were randomly but deterministically split into 100 probability-calibration and 100 threshold-policy IDs. The test IDs were not used for model fitting, calibration, or control-alert threshold selection.
- Each person generated six alternative worlds (reference, benign mimic, timing, intensity, diversification, combined). Worlds sharing a person are not independent clinical observations. There were 6,000 worlds, including 1,200 test worlds with 399 preassigned synthetic positives (33.25%).
- The original 73% historical event-prefix convention selected approximately the first floor(0.73 × source-event count) records, minimum eight, in date/PDE-ID order, with all later originally recorded source events excluded from the simulated continuation.
- Generator seed 20261018. SHA-256-based patient/family/run seed derivation ensures that label assignment is stable across anchor variants and is independent of generated features. The label assignment probability was 0.53 for each of four eligible drift mechanisms; reference and benign mimic were always negative.

## B. Event simulator pseudocode (Experiment 6, reproduced in Experiments 9A/9B)

```text
FOR each synthetic beneficiary (ordered historical PDE records):
    prefix = earliest max(8, floor(fraction * number_of_valid_source_records))
    choose last suitable prefix medication (14–60 days supply and quantity >0)
    set target drug, baseline supply, quantity, and native anchor date
    FOR each of six mutually exclusive synthetic worlds:
        sample synthetic latent label first (fixed by beneficiary/family seed)
        sample truncated Gaussian activation with overlapping positive/negative supports
        synthesize five repeated target-drug events with increasing dates
        synthesize at least three background-medication events
        ensure all generated events occur AFTER native anchor and <= final index
        recompute features using only native+generated events through final target fill
    END
END
Train models on 600 patient groups; OOF stack uses GroupKFold(4)
Fit Platt calibration using 100 separate validation patients
Select <=5% false-alert threshold on the other 100 validation patient controls
Evaluate the same original 200 held-out patient identities
```

Base regime: `strength = 1.0`, `noise = 0.13`, `mimic = 1.0`. Latent activation was truncated at zero after normal draws (`positive mean=1.0, sd=0.66`; `negative mean=0.38, sd=0.75`, or benign mimic `mean=0.60, sd=0.70`). Four world families could be positive; reference and benign mimic were strictly negative. The timing/intensity/diversity channel activities were world-dependent (`timing=(1,0,0)`, `intensity=(0,1,0)`, `diversification=(0,0,1)`, `combined=(0.56,0.56,0.56)`, `benign_mimic=(0.65,0.50,0.55)`, `reference=(0,0,0)`).

For target fill `j=1..4`, the unrounded interfill supply ratio was `clip(1.045 − strength × timing_activity × activation × 0.16 × (0.6 + 0.4*j/4) + Normal(0,noise),0.52,1.35)`; the calendar increment was `max(4, round(ratio × target_days_supply))`. Each target quantity was the baseline quantity multiplied by `1 + strength × intensity_activity × activation × 0.22 × j/4 + Normal(0,noise × 0.45)`, rounded and bounded below by one. Background-medication count was `3 + min(6, Poisson(0.80 + strength × diversity_activity × activation × 1.65))`; event dates were placed in the final ~60-day window strictly before the index. All generator coefficients were exploratory design choices, not estimated clinical parameters.

## C. Feature representations, models and operating points

The executed limited-window model uses **9** predictors, and the executed full-history model uses **22** predictors (not 21 as stated in an earlier manuscript draft). See `S29_E7_Full_Feature_Dictionary.csv` for all fitted predictor lists. `S14` contains the exact E7 numerical performance; `S15` contains paired uncertainty. The underlying code uses the same median-imputation and XGBoost model family for the main representation comparisons.

XGBoost: `n_estimators=180`, `max_depth=3`, `learning_rate=0.055`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=5`, `reg_lambda=3`, `tree_method=hist`, seed `20261018`. Random Forest: 130 trees, maximum depth eight, minimum leaf size six. Shallow decision tree: maximum depth four, minimum leaf size 35. Logistic stack: median imputation, standard scaling, logistic regression with `C=1.0`, maximum 3000 iterations. The saved Experiment 6 metadata records Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, scipy 1.17.0, SHAP 0.50.0; these version strings were checked against the reproduction environment.

The threshold budget was specified among the *negative simulated validation worlds*, permitting at most 5% false alerts on that policy subset. It is **not** a promise of <=5% false alerts on held-out worlds or in clinical use. For the original 73%-anchor test, the hybrid threshold was 0.6081 and test FAR 6.24%; full-history XGBoost threshold was 0.6063 and FAR 5.37%; Random Forest threshold was 0.5854 and FAR 7.49%. These control-defined operating points are distinct from clinical decision thresholds.

## D. Post-review Experiment 7: matched count and nested block controls

The feature blocks were defined by feature semantics before this supplemental run; they were chosen *after* reviewing original results. Restricted feature lists contained 9, 14, 18, 20 and 22 predictors. A separate history-only nine-feature comparator matched the restricted model's **column count only**, not mutual information or temporal depth. Shuffled synthetic predictor placebo controls were used for contextualization, but do not preserve joint predictor distributions. Original full 22-feature refit outputs matched archived Experiment 6 test predictions to maximum error 9.7e−17. See S14--S16, S29, S31.

## E. Post-review Experiment 8: constructed order interventions

The first four **pre-index** synthetic target fill quantities and the four inter-target refill gaps were permuted independently or together. Total inter-target elapsed time, final index event and quantity, native prefix, background fills, target medication, latent label and patient grouping were retained. All 22 event-derived features were recomputed; perturbed model refits used fresh training/calibration/thresholding, and the original model was also scored on perturbed worlds unchanged as a separate frozen-transfer diagnostic. Three combined re-ordering seeds were used. Neither diagnostic is a true prospective randomized study of temporal causation. See S17, S18, S30, S32.

## F. Experiment 9A: native-prefix anchor reselection

For each fraction q in `{0.55,0.65,0.73,0.85,0.90}`, the original generator's native source-history cutoff was replaced by `max(8,floor(q*N_source_events))`. Every patient/world was regenerated and every primary model, anomaly baseline, logistic stack, Platt calibration, and validation policy was refitted; all other code, seeds, and patient-group assignments were unchanged. The 73% regenerated source-feature file and primary model metrics matched the archived Experiment 6 baseline exactly. **Important:** 9A also changes native index date and usually the target medication. Compared with the 73% reference, the target remained unchanged in just 0.2%--2.2% of beneficiaries for the four alternative cutoffs; the median native index shift ranged approximately −163 to +156 days. Thus 9A tests robustness to *anchor choice*, not a controlled dose-response relationship with amount of historical information.

- S19: all 10 primary model comparisons by anchor, including AUPRC, thresholds, FAR, and confusion counts.
- S20: paired bootstrap intervals for anchor-vs-73% and within-anchor contrasts.
- S21: per-model patient-cluster intervals.
- S22: **aggregate only** prefix-event counts and target/index-change audit; patient IDs are deliberately not included.
- S23, S24: aggregate quality checks and execution metadata.

## G. Experiment 9B: controlled fixed-index recent-native-history visibility

To distinguish changing the native anchor from changing what historical information the model can see, an independent intervention first generated six worlds per beneficiary at the original 90% native-source cutoff. For each visibility fraction q, only the **most recent** `max(8,floor(q*N_source_events))` original native records ending at that *same* 90% cutoff were supplied as predictors' native past. The source index date, target drug, final generated event, simulated suffix events and latent label remained identical within each world, and every model was separately fitted under the same validation-only protocol. At q=90%, the baseline is the unmodified 90% anchor-reselection run. The fixed-index intervention does not simulate a change in actual medication dispensing or disease; it simulates a change in available native history.

- S25: all model performances at each fixed-index history visibility fraction.
- S26: paired patient-cluster 95% intervals for shorter native visibility minus 90%.
- S27, S28: fixed-index invariance audit and execution metadata.

## H. Bootstrap and multiplicity interpretation

All new inferential tables in Experiments 7--9B report 1,250 bootstrap draws of entire held-out patient clusters (200 IDs), comparing aligned person-family worlds and using the respective validation-defined fixed thresholds for F1. These are percentile intervals, not clinically validated generalization intervals. Analyses were selected after scrutiny of prior results; **there was no correction for multiple testing**, so numerical differences and exclusion of zero are exploratory evidence conditional on synthetic generator design. A common synthetic population underlies all tests; changing generator realizations does not supply an independent insurer or external cohort.

## I. Quality checks and restricted material

Experiment 6's original code recorded 156 successful quality gates, including 132 paired feature-extraction comparisons. The de-identified gate labels (excluding the 132 patient-specific chronology entries) are preserved in `S33_Experiment6_Quality_Gate_Checklist_Deidentified.csv`; the full audit with patient keys remains in the research archive. Experiment 9A aggregate checks cover row counts, split disjointness, six-world balance, fixed synthetic-positive test count and missing predictor values. Experiment 9B checks also verify exact equality of episode IDs, labels and index dates across native-history visibility settings. These automated checks verify consistency of code and synthetic labeling, not clinical realism or cohort validity.

No identifiable or proprietary insurer-patient rows, real patient records, patient-level CMS history sequences, episode-level predictions, or model bundle files are included in this supplementary public-facing package. The complete internally held source archives may contain third-party data requiring separate governance review. A public, versioned reproducibility release should be audited for licensing, access permissions, and accidental identifiers before submission.

## J. Publication caveats

Clinical medication misuse, opioid-use disorder, fraud and overdose were **not** externally adjudicated. Model SHAP values explain fitted associations to generator assignments, not causal medication safety risk. Results do not support autonomous screening or punitive action, hybrid superiority, generalizable temporal-order benefit, or claims of real-world workload. Authors must independently verify all scientific artifacts and complete authorship/IRB/funding/conflict statements. A public DOI/repository is not yet provided in this draft.

## K. Experiment 10: generated medication-event-count sensitivity (post-review)

This exploratory experiment investigates reliance on the arbitrary number of artificially generated medication events. The native historical anchor is fixed at the original first 73% of dated CMS synthetic records, with patient-disjoint groups (600 development / 100 calibration / 100 policy-validation / 200 final test IDs), six mutually exclusive simulated scenario families per patient, and SHA-256-derived latent-label seeds. All studies use the original four-fold patient-group OOF stacking workflow, refit the original models, select validation-only calibration and a 5% validation-negative alert policy, and evaluate the same 1,200 held-out worlds (399 simulated latent positives). Every test model is independently refitted unless explicitly described as a frozen comparison. The generated positive assignments are not medically validated outcomes.

**10A: End-to-end target-fill-count change.** Each simulated target-drug suffix contains N=5, 7, or 9 fills, with the original base-regime activation/overlap/noise formulas. The timing and intensity terms use relative progression `j/(N-1)` rather than the original `j/4`, preserving the endpoints' nominal perturbation scale. The original random streams remain seeded by patient, scenario family, regime and replicate; the default N=5 reproduces the original Experiment 6 records and model results exactly. The original activity-dependent background count is retained. Because longer target trajectories change the final assessment date and stochastic random-number consumption, 10A is an *end-to-end generator sensitivity* test, not an isolated intervention on the number of events available to an unchanged target.

**10B: Fixed-index target-history visibility.** A common nine-target-fill generator is used to create alternative patient worlds. The last 5, 7 or all 9 simulated target fills are retained along with the *same* native prefix, all background fills, final target event, assessment date, target drug and latent label. The 22 predictor values and frozen-reference-detector inputs are calculated strictly from the retained events, and all model families are re-fitted and recalibrated. This deliberately removes earlier simulated target fills rather than changing the synthetic generation process. It tests dependence on how much generated target history is visible at a fixed index; it cannot provide independent evidence that generating more medication events improves clinical prediction.

**10C: Background-event-density control.** The target drug's five generated fill events are identical to the default N=5 world in all compared arms. The background count is replaced by precisely 3, 5 or 7 events for *every* scenario world, decoupling the *count* from the simulator's latent-activation and scenario-family activities. Other generator formulas, seeds and all patient splits/labels remain unchanged. The default original case used `3 + min(6, Poisson(0.80 + strength * diversity_activity * activation * 1.65))` background events; this creates a possible route for synthetic-label shortcuts even though the source model does not receive scenario-family metadata. A diagnostic count-only logistic regression is additionally fitted on training worlds, separately across all scenarios and within the four eligible drift families, and evaluated on untouched test patients. This is a negative-control diagnostic, not a new clinical outcome predictor. Balancing event *count* does not fully balance which synthetic drug codes are created or the event interval features.

**Quality safeguards and statistical treatment.** Each experimental world is joined by exact `episode_id`, patient ID and family to ensure patient-group disjointness and label invariance; event-index and target-drug invariance are checked where required. All new comparisons are post-hoc exploratory, use paired resampling of the same 200 synthetic test-beneficiary clusters, and report unadjusted percentile 95% confidence intervals for AUROC/AUPRC/F1 and test false-alert fractions under separately determined validation thresholds. No multiplicity correction is applied. Interpret any observed changes as conditional on this invented generator and constructed label distribution, not as performance against real patient harms.

See aggregate supplementary files S34--S41 and the reproduction scripts added to `analysis_code` for the exact experimental configuration and checks. Patient-level CMS records, synthetic worlds, and predictions are purposefully excluded from the distributed results bundle.
