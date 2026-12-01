# MedPulse Experiment 6 — Independent Reproduction Audit

**Date:** 20 October 2026  
**Status:** **SUCCESS — all reported core results reproduced.**  
**Scope:** Archived Experiment 6, *synthetic computational feasibility and stress evaluation*. No clinical medication-misuse outcomes were used.

## 1. What was executed

The original `run_experiment6.sh` was executed without modifying the archived experiment scripts or input files. The run rebuilt:

1. The six source-based, time-ordered simulated episode datasets (base replications 0/1/2, attenuated, amplified, shifted), associated simulated event chronologies, and native-prefix reference features.
2. The primary patient-group out-of-fold model training and validation-only calibration / threshold selection.
3. Patient-cluster bootstrap confidence intervals, paired AUROC contrasts, generator-parameter sensitivity, leave-one-mechanism-family-out tests, and alternative fusion evaluation.
4. The existing two-slope temporal-feature ablation.
5. The quality-gate audit, model explanations (SHAP), summary figures, research report and generated technical-report DOCX.

The original inputs were the packaged 1,000 synthetic CMS DE-SynPUF beneficiary event histories and archived patient-split identifiers. **The full original 5.55-million-event CMS archive was not re-extracted or reprocessed.** The input split remained 600 training, 200 validation (divided into 100 calibration and 100 policy-selection patients), and 200 test patients.

## 2. Exact reproducibility checks

- **25/25** archived result files were rebuilt/present.
- **17/25** results were **byte-identical** to their original archived counterparts (SHA-256).
- **22/22 CSV** outputs were **numerically equivalent**, using a tolerance of `1e-12` for differences attributable to floating-point calculations/serialization; the largest absolute difference was **1.78 × 10⁻¹⁵**.
- All **8 regenerated feature/event data files** were **byte-identical** to their archived copies.
- **9/9** model score outputs independently reproduced the published AUROC, AUPRC, confusion matrices, recall, specificity, precision, F1 and false-alert rates from serialized held-out scores.
- **156/156** internal quality gates passed, including **132** fast-versus-full retrospective feature-recomputation comparisons.

The serialized fitted-model bundle (`.joblib`) was not byte-identical; this is **not** a substantive discrepancy in this audit because its downstream predictions were numerically reproduced, and the model results and bootstrapped estimates were equivalent.

**Numerical-parsing detail:** The archived `Z_score` threshold was set to `nextafter(100.0, +∞)`, serialized as `100.00000000000001`. Pandas' default floating-point CSV parser can round this back to `100.0`, changing ties and classification counts for that particular comparator. Recomputing metrics with `pd.read_csv(..., float_precision='round_trip')` retained the original threshold and reproduced all 9 model metrics. This precision sensitivity is important when publishing executable replication checks.

## 3. Main held-out results (n = 1,200 generated worlds; 200 test patients; 399 latent positives)

| Model | AUROC | AUPRC | Recall | Specificity | F1 | False-alert rate |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest (history) | 0.716132 | 0.554433 | 0.280702 | 0.925094 | 0.392294 | 0.074906 |
| MedPulse OOF hybrid | 0.716417 | 0.560311 | 0.265664 | 0.937578 | 0.381982 | 0.062422 |
| XGBoost (history) | 0.711501 | 0.554115 | 0.225564 | 0.946317 | 0.338346 | 0.053683 |
| XGBoost (limited-window) | 0.661865 | 0.467341 | 0.185464 | 0.898876 | 0.267148 | 0.101124 |
| Shallow decision tree | 0.677651 | 0.504659 | 0.170426 | 0.953808 | 0.269841 | 0.046192 |

All values match the archived published result tables to manuscript precision.

**Reproduced paired patient-bootstrap (1,250 resamples):**

- XGBoost full history minus limited window: **ΔAUROC +0.049636**, 95% CI **[+0.021281, +0.077888]**.
- Hybrid minus Random Forest: **ΔAUROC +0.000285**, 95% CI **[−0.004153, +0.004776]**.
- Hybrid minus history XGBoost: **ΔAUROC +0.004916**, 95% CI **[−0.000930, +0.010799]**.

**Existing temporal-feature ablation:** History XGBoost **0.711501 AUROC** compared with **0.711094** without two order-dependent slope predictors; effect **+0.000407**, 95% CI **[−0.008766, +0.009257]**. This does **not** establish that event order is unnecessary: other features may still encode chronology.

**Synthetic distribution shift:** Hybrid AUROC declined from **0.716417** (base) to **0.598569** (shifted generator). Leave-one-family-out recall remained weak. None of the simulated performance values constitutes clinical prediction accuracy.

## 4. Environment and repeatability

- Python: **3.13.5**
- NumPy: **2.3.5**
- pandas: **2.2.3**
- SciPy: **1.17.0**
- scikit-learn: **1.8.0**
- XGBoost: **3.1.3**
- SHAP: **0.50.0**
- joblib: **1.5.3**
- matplotlib: **3.10.8**
- Experiment primary seed: **20261018**, with per-patient deterministic hashed generator seeds.

## 5. What this audit does and does not resolve

**Resolved:** The supplied Experiment 6 pipeline is executable in the recorded software environment and reproduces its existing synthetic experimental results, patient-cluster uncertainty, chronology checks, calibration, SHAP and tests of mechanism families.

**Not yet resolved:** This rerun does not address the reviewer's methodological concerns about confounding by feature count/information content, the need for order-permutation controls, sensitivity to historical-prefix length, clinical outcome validity, or completeness of public deposition and author metadata. **Experiments 7 and 8 were not run.** All synthetic results remain exploratory and conditional on the generator.

## 6. Suggested manuscript-ready reproducibility statement (English)

> We independently re-executed the archived Experiment 6 analysis workflow using the provided CMS DE-SynPUF-derived synthetic patient event sequences, preserved patient partitions, fixed model configurations, and recorded software environment. All six simulated evaluation datasets were regenerated, including three base realizations and the attenuated, amplified, and shifted sensitivity settings. All eight generated feature/event data artifacts were SHA-256 identical to the archived originals. Across 22 CSV result artifacts, reproduced values were numerically equivalent to the archived outputs (maximum absolute difference below 1.8 × 10⁻¹⁵). Recalculation of held-out model metrics from serialized predictions reproduced the reported values, and all 156 internal quality gates passed. This verification confirms computational repeatability under the same synthetic data-generation assumptions; it does not establish external clinical validity or robustness to alternative generators.

## 7. Contents of the accompanying audit package

The audit package intentionally excludes native patient-event histories, record-level generated trajectories, patient-level predictions, and the original 254-file project archive. It includes aggregate metrics, checksums/equivalence flags, independent prediction-metric checks, bootstrap contrasts, temporal-feature ablation, generator sensitivity, LOFO, SHAP importance, calibration, reproducibility script and execution log.
