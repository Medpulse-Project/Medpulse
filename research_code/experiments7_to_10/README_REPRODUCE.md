# Reproduction scripts — Experiments 7, 8, 9A and 9B

All results are for **CMS DE-SynPUF-derived synthetic beneficiaries and simulated labels only**. These scripts intentionally do **not** distribute patient-level histories, generated individual episode records, fitted model bundles, or prediction outputs. You must supply your own governed copy of the original Experiment 6 source folder (including `code/`, `input/` and `results/`), as provided in the authorized research archive.

## Environment

Tested reproduction environment: Python 3.13.5, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, XGBoost 3.1.3, scipy 1.17.0, SHAP 0.50.0, plus the dependencies in the original Experiment 6 `requirements.txt`. Use Linux or WSL for symlinks in the prefix regeneration wrapper. Define the paths explicitly before running:

```bash
export MEDPULSE_EXP6_SOURCE=/path/to/authorized/MedPulse_Experiment6
export MEDPULSE_PREFIX_WORKSPACE=/path/to/private/reproduction_workspace
export MEDPULSE_MDPI_SOURCE=/path/to/this_mdpi_source_folder
export MEDPULSE_REVIEW_OUT=/path/to/private/E7_E8_workdir
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Procedure

```bash
python analysis_code/experiment7_feature_controls.py
python analysis_code/experiment7_cross_regime_sensitivity.py
python analysis_code/experiment8_temporal_permutation.py

python analysis_code/run_E9A_regenerate_and_fit.py
python analysis_code/analyze_E9A_aggregates.py
python analysis_code/run_E9B_fixed_index_history.py
python analysis_code/analyze_E9B_aggregates.py
```

The E7/E8 files use the archived Experiment 6 source and preexisting generated-suffix tables. E9A copies the generator and model scripts into private workdirs, adjusting **only** the native source-prefix fraction from the original 0.73; E9B uses the generated suffix of E9A's 0.90 anchor while withholding progressively older native history and keeping the prediction event fixed. E9A's own base 0.73 features and metrics must reproduce the archived experiment exactly before interpretation; the runtime script asserts this parity.

`analyze_*` scripts write the public aggregate S19--S28 tables and Figures 13--14 into the manuscript source directory and never export world-level prediction CSVs to the manuscript. All latent assignment outcomes are simulator constructs; none are clinical annotations. These analyses are exploratory, with no multiplicity correction. Full control of private copies, ethics/data licensing, source-code provenance and institutional review remains the authors' responsibility.

## Files and prerequisites

- `experiment7_feature_controls.py`, `experiment7_cross_regime_sensitivity.py`, `experiment8_temporal_permutation.py` — reproducible post-review E7/E8 code from prior internal revision (inputs from original Experiment 6 archives).
- `run_E9A_regenerate_and_fit.py` — five native-anchor cases with independent calibration, model refits and parity assertions.
- `analyze_E9A_aggregates.py` — 1,250 patient-cluster bootstrap contrasts, index/target aggregated audit and figure.
- `run_E9B_fixed_index_history.py` — fixed-90%-anchor suffix events, 55--90% retrospective native-history availability, model refits.
- `analyze_E9B_aggregates.py` — 1,250 patient-cluster bootstrap contrasts, invariance checks and figure.

No publication DOI or external clinical validation can be created from these computations.

## Experiment 10 — target/background event-count robustness

Supply the existing authorized Experiment 6 code/input/results directory, which is **not** included in the published package. Then run (private data directory):

```bash
export MEDPULSE_EXP6_SOURCE=/path/to/authorized/MedPulse_Experiment6
export MEDPULSE_E10_WORKDIR=/path/to/private/experiment10_workspace
export MEDPULSE_E10_OUTPUT=/path/to/this_mdpi_source
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python analysis_code/run_E10_generate_fit.py --stage generate
python analysis_code/run_E10_generate_fit.py --stage fixed
python analysis_code/analyze_E10_aggregates.py
```

E10A and E10C generate their own patient-level synthetic worlds; E10B derives fixed-index controls from the nine-fill event archive. The script asserts exact original 5-event parity and internal 9-event fixed-index parity. The analysis script exports S34–S41 aggregate results and Figures 15–17, and keeps world-level predictions inside the private workspace. Do not publish original CMS row-level exports or any private insurer data without governance review.
