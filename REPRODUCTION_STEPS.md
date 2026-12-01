# MedPulse Reproduction Steps — Tawuniya handoff

## Step 1. Prepare a controlled workspace

Do not use a public GitHub repository for this ZIP. Extract it into a folder with adequate free disk space. Use Linux, macOS, or Windows Subsystem for Linux (WSL); E9A and E9B use symlinks. Save the original ZIP and do not edit source/input files.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r research_code/experiment6/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

The archived test environment was Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, SciPy 1.17.0, SHAP 0.50.0. Other versions may produce different numerical results. On Windows/WSL, activate with `.venv/bin/activate` from the Linux shell.

## Step 2. Preflight and smoke tests

From the ZIP root:

```bash
python tooling/preflight.py
python verification/smoke_e6.py
python verification/verify_e6_archived_metrics.py
```

These verify data readability, E6 generator, matching patient splits, the 41 supplements and basic numerical consistency of archived outputs. They do NOT train all models.

## Step 3. Re-run Experiment 6

**Expected significant CPU time and disk use.** Prefer a separate copy to preserve the reference outputs.

```bash
cd research_code/experiment6
bash run_experiment6.sh
cd ../..
python verification/verify_e6_archived_metrics.py
```

The runner regenerates three base replicates, three additional generator conditions, supervised and anomaly baselines, calibration, OOF stacking, bootstrap, LOFO, SHAP and quality audits. Original input includes the selected **82,764** positive-supply CMS synthetic events, not the full 5.55M-event dataset. The validation split of 200 patients is further split 100/100 for calibration and alert-policy selection.

To compare rebuilt outputs with their frozen original values, preserve the original ZIP or copy `research_code/experiment6/results/` before rerunning. The separate 2026-10-20 audit previously verified full E6 numerical equivalence.

## Step 4. Experiments 7–8

Return to the project root:

```bash
export MEDPULSE_EXP6_SOURCE="$(pwd)/research_code/experiment6"
export MEDPULSE_REVIEW_OUT="$(pwd)/private_work/experiments7_8"
export MEDPULSE_MDPI_SOURCE="$(pwd)"
mkdir -p private_work/experiments7_8
python research_code/experiments7_to_10/experiment7_feature_controls.py
python research_code/experiments7_to_10/experiment7_cross_regime_sensitivity.py
python research_code/experiments7_to_10/experiment8_temporal_permutation.py
```

These scripts compare features/order perturbations under the same patient groups. They may rely on the E6 saved model bundle and stored event-feature tables. Work under `private_work/` must not be uploaded publicly.

## Step 5. Experiments 9A and 9B

```bash
export MEDPULSE_PREFIX_WORKSPACE="$(pwd)/private_work/experiment9"
python research_code/experiments7_to_10/run_E9A_regenerate_and_fit.py
python research_code/experiments7_to_10/analyze_E9A_aggregates.py
python research_code/experiments7_to_10/run_E9B_fixed_index_history.py
python research_code/experiments7_to_10/analyze_E9B_aggregates.py
```

E9A regenerates 55/65/73/85/90% native prefixes and checks the 73% rerun against archived E6 output. E9B uses E9A's 90% generated world as fixed-index reference. Symlink support required. Outputs may be written to `private_work/` and aggregate report paths; inspect scripts before executing.

## Step 6. Experiment 10

```bash
export MEDPULSE_E10_WORKDIR="$(pwd)/private_work/experiment10"
export MEDPULSE_E10_OUTPUT="$(pwd)"
python research_code/experiments7_to_10/run_E10_generate_fit.py --stage generate
python research_code/experiments7_to_10/run_E10_generate_fit.py --stage fixed
python research_code/experiments7_to_10/analyze_E10_aggregates.py
```

These are exploratory synthetic sensitivity analyses, and may use more storage/CPU. Do not interpret differences as clinical benefit.

## Step 7. Review claims and source alignment

- `supplementary/S1`–`S41` provide aggregate support for original and additional experiments.
- `docs/SUPPLEMENTARY_METHODS_original_v4.md` provides definitions/generator description; check it against the manuscript.
- `verification/Experiment6_Independent_Reproduction_Audit_2026-10-20.md` documents the verified older E6 rerun.
- `manuscript_reference_2026-11-08.pdf` is the provided manuscript at the time of handoff, not proof of journal submission.

## Limitations and next verification

This package is a reproducibility handoff (code + synthetic inputs + results + instructions). The original archived 5.55M-event CMS extraction and legacy experiment environments have not been fully rerun from scratch here, and E7–E10 have not been end-to-end clean-rerun in the assembled ZIP. Clinical outcome validation has not been performed. Before claiming full end-to-end reproducibility, rerun E6–E10 in a fresh clean environment and record checksums, logs, software versions and output parity.
