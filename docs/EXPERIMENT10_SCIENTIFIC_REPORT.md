# MedPulse Experiment 10 — Synthetic medication-event-count sensitivity

**Study scope.** This is a post-review exploratory analysis of constructed CMS DE-SynPUF synthetic event continuations. No independently verified medication harm outcomes or real insurer member claims were evaluated.

## Main model performance

| Design | Parameter | Full-history XGBoost AUROC | Hybrid AUROC | Hybrid F1 |
|---|---|---:|---:|---:|
| 10A | 5 target fills | 0.712 | 0.716 | 0.382 |
| 10A | 7 target fills | 0.700 | 0.701 | 0.375 |
| 10A | 9 target fills | 0.692 | 0.691 | 0.313 |
| 10B | last 5 of 9; fixed index | 0.655 | 0.661 | 0.209 |
| 10B | last 7 of 9; fixed index | 0.670 | 0.674 | 0.242 |
| 10B | all 9; fixed index | 0.692 | 0.691 | 0.313 |
| 10C | 3 fixed background events | 0.678 | 0.683 | 0.352 |
| 10C | 5 fixed background events | 0.676 | 0.683 | 0.354 |
| 10C | 7 fixed background events | 0.663 | 0.673 | 0.355 |

## Prespecified-in-analysis paired contrasts

- 10A hybrid, nine vs five target events: **-0.026 (95\% CI -0.061 to +0.011)** in AUROC.
- 10B hybrid, last five vs all nine at the fixed index: **-0.030 (95\% CI -0.044 to -0.015)** in AUROC.
- 10C hybrid, fixed three background events vs original variable count: **-0.033 (95\% CI -0.053 to -0.013)** in AUROC.

- Original background-count-only diagnostic: held-out AUROC **0.544** (all worlds); **0.559** (eligible worlds).

These percentile confidence intervals are unadjusted, exploratory and conditional on this synthetic generator and 200 test patient IDs.

## Interpretation and limitations

- 10A includes index-date movement, background repositioning and changes in the joint stochastic feature process. It cannot isolate event count.
- 10B holds index and generated backgrounds fixed but simulates restricted visibility of past generated target-drug fills; this is not longitudinal clinical follow-up.
- 10C balances the count of background events, not all background code identities and feature distributions; changes in AUROC cannot be ascribed solely to removal of count-based shortcut.
- All worlds are synthetic. The outcomes are controlled simulator assignments, not adjudicated medication misuse.
- Multiplicity corrections were not applied; patient-level source rows and predictions are excluded from this distribution.

## Reproduction and resources

- `analysis_code/run_E10_generate_fit.py`: parameterized generator and independently refitted model workflow, baseline exact-parity assertions.
- `analysis_code/analyze_E10_aggregates.py`: patient-cluster bootstrap and aggregate tables/figures.
- `supplementary/S34_...` through `S41_...`: performance, intervals, invariance and metadata.
- Figures 15–17 illustrate target-count, fixed-index and balanced-background comparisons.
- Original governed Experiment 6 `code/`, `input/`, and `results/` are required to reproduce all analyses.
- Metadata/authorship/IRB/funding/conflicts and a public repo remain pending institutional/author review.
