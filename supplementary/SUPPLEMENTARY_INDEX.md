# MedPulse supplementary file index — Prepublication review draft

**Status:** 41 of 41 expected files present; file-level hashes verified against the October 2026 v4 source archive. **This is not a confirmation of scientific correctness or publication permission.**

## Experimental group mapping

- **S1–S4:** Legacy benchmark & overlapping-feature stress tests
- **S5–S13:** Experiment 6 (chronological simulation, tests, uncertainty, SHAP)
- **S14–S16:** Experiment 7 (feature blocks and shift)
- **S17–S18:** Experiment 8 (temporal-order permutation)
- **S19–S24:** Experiment 9A (native-prefix anchor selection)
- **S25–S28:** Experiment 9B (fixed-index history availability)
- **S29–S33:** Feature dictionary and quality/reproducibility audit
- **S34–S41:** Experiment 10 (event-count sensitivity and audit)

## Complete inventory

| ID | File | Format | Data rows | SHA-256 (first 12) |
|:--|:--|:--:|--:|:--|
| S1 | `S1_Original_Benchmark_Audit.csv` | CSV | 3 | `67f7d62d03ad` |
| S2 | `S2_Snapshot_Performance_and_Shift.csv` | CSV | 12 | `3c4daf9c702a` |
| S3 | `S3_Snapshot_LOFO.csv` | CSV | 30 | `2d00818f4748` |
| S4 | `S4_Snapshot_Stacking_Ablation.csv` | CSV | 5 | `0147e57fdc02` |
| S5 | `S5_Experiment6_Main_Comparison.csv` | CSV | 10 | `22c1530f44d7` |
| S6 | `S6_Experiment6_Cluster_Bootstrap_CIs.csv` | CSV | 7 | `d572dae71863` |
| S7 | `S7_Experiment6_Paired_Differences.csv` | CSV | 5 | `025d3078513f` |
| S8 | `S8_Experiment6_Temporal_Order_Ablation.csv` | CSV | 4 | `0dc352913b49` |
| S9 | `S9_Experiment6_LOFO.csv` | CSV | 12 | `34431d354af8` |
| S10 | `S10_Experiment6_Generator_Sensitivity.csv` | CSV | 42 | `30778b09c15b` |
| S11 | `S11_Experiment6_Calibration.csv` | CSV | 5 | `94ebf7dcdb75` |
| S12 | `S12_Experiment6_Quality_Gate_Summary.json` | JSON | — | `a92153257eae` |
| S13 | `S13_Experiment6_SHAP_Importance.csv` | CSV | 22 | `f85b3ae606dd` |
| S14 | `S14_E7_Feature_Blocks_Performance.csv` | CSV | 13 | `4ef19472d18d` |
| S15 | `S15_E7_Paired_Bootstrap.csv` | CSV | 13 | `14d7cc905412` |
| S16 | `S16_E7_Generator_Shift.csv` | CSV | 18 | `26752acd2df9` |
| S17 | `S17_E8_Order_Permutation_Performance.csv` | CSV | 11 | `4f739ff29764` |
| S18 | `S18_E8_Order_Paired_Bootstrap.csv` | CSV | 10 | `630d6d324388` |
| S19 | `S19_E9_Prefix_Fraction_Model_Performance.csv` | CSV | 50 | `46bd52a5e31f` |
| S20 | `S20_E9_Paired_Patient_Bootstrap_Contrasts.csv` | CSV | 26 | `e776555473d7` |
| S21 | `S21_E9_Patient_Cluster_Performance_Intervals.csv` | CSV | 20 | `af963d3c82e9` |
| S22 | `S22_E9_Prefix_Index_Target_Audit_Aggregated.csv` | CSV | 5 | `2a95bd855b4f` |
| S23 | `S23_E9_Quality_Checks_Aggregated.csv` | CSV | 5 | `941e1d4dc0cd` |
| S24 | `S24_E9_Reproducibility_Metadata.json` | JSON | — | `c2b8d9cc9de1` |
| S25 | `S25_E9B_Fixed_Index_Lookback_Model_Performance.csv` | CSV | 50 | `ae05ae3ddd67` |
| S26 | `S26_E9B_Fixed_Index_Paired_Bootstrap.csv` | CSV | 16 | `2c117a24ffb2` |
| S27 | `S27_E9B_Fixed_Index_Invariance_Audit.csv` | CSV | 5 | `4cfa7d8e1e1a` |
| S28 | `S28_E9B_Method_Metadata.json` | JSON | — | `95cd04731cf8` |
| S29 | `S29_E7_Full_Feature_Dictionary.csv` | CSV | 13 | `0a483de7b2a5` |
| S30 | `S30_E8_Feature_Recalculation_Audit.csv` | CSV | 110 | `7dcff9ac822a` |
| S31 | `S31_E7_Metadata.json` | JSON | — | `0ca3d4b96c15` |
| S32 | `S32_E8_Metadata.json` | JSON | — | `bc4d85cbe216` |
| S33 | `S33_Experiment6_Quality_Gate_Checklist_Deidentified.csv` | CSV | 24 | `a94e709b177a` |
| S34 | `S34_E10_Model_Performance.csv` | CSV | 90 | `fe2d1e011b9f` |
| S35 | `S35_E10_Individual_Model_Bootstrap.csv` | CSV | 36 | `2d85e7e660fd` |
| S36 | `S36_E10_Paired_Cluster_Bootstrap.csv` | CSV | 28 | `74b1f1a5036d` |
| S37 | `S37_E10_Invariance_Audit.csv` | CSV | 9 | `4a5ae866d652` |
| S38 | `S38_E10_Background_Count_Conditional_Summary.csv` | CSV | 30 | `18d95d553680` |
| S39 | `S39_E10_Background_Count_Only_Diagnostic.csv` | CSV | 2 | `4ed2e1d739e9` |
| S40 | `S40_E10_Target_Event_Invariance_and_Balance.csv` | CSV | 3 | `e72066b37bf7` |
| S41 | `S41_E10_Reproducibility_Metadata.json` | JSON | — | `a0efafd4d619` |

*CSV row counts exclude the header. The SHA-256 prefix is for convenient comparison; see `SHA256SUMS.txt` for full checksums.*

**Important:** Documents inherited from the October v4 revision need to be reconciled with the November 7, 2026 manuscript prepared in Overleaf. In particular, the v4 manuscript title and some descriptions are stale.
