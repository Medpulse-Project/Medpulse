# MedPulse Experiment 6 package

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

### Additional diagnostic: temporal ordering
`code/10_order_ablation.py` retrains XGBoost after excluding the two ordered slope features. This guards against interpreting an added-history feature benefit as proof of order-based sequence learning. Include it **before** regenerating the report with `code/08_write_report.py`.

### One-command rerun
`bash run_experiment6.sh` rebuilds the derived simulation, models, confidence intervals, figures and manuscript report from the packaged compact source histories. Run with sufficient memory and 8 worker processes, or reduce `--workers` in the script. This rerun does not recreate the PDF; use the Word renderer after generating `MedPulse_Experiment6_Technical_Report.docx`.
