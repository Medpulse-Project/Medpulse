# MedPulse — Tawuniya Controlled Reproducibility Handoff

**Scope:** Synthetic-claims benchmark audit and robustness study, Experiments 1–10.  **Distribution:** controlled sharing with Tawuniya reviewers; NOT for public GitHub release as-is.

## Start here

This package includes:

- `manuscript_reference_2026-11-08.pdf` — latest provided manuscript preview for scientific cross-checking.
- `supplementary/S1_...` through `supplementary/S41_...` and `docs/SUPPLEMENTARY_METHODS_original_v4.md` — aggregate outputs and supplementary methods.
- `research_code/experiment6/` — E6 code, archived input extracts from the public **synthetic** CMS DE-SynPUF resource (1,000 beneficiaries), saved original patient splits, reference results and fitted model archive.
- `research_code/experiments7_to_10/` — scripts for controlled feature, order, prefix, and event-count experiments.
- `research_code/revised_snapshot/`, `research_code/legacy_audit/`, `research_code/experiments1_to_5_legacy/` — prior-stage code for methods audit; some older components are **not** turnkey without their historical inputs and environment fixes.
- `verification/Experiment6_Independent_Reproduction_Audit_2026-10-20.md` — previous E6 full rerun evidence (not independent clinical validation).

## What is verified vs not verified

**Previously confirmed:** A complete E6 rerun on 20 October 2026 reproduced 22/22 CSV result files numerically, regenerated eight feature/event artifacts byte-for-byte and passed 156/156 quality checks. This used the selected CMS synthetic cohort, NOT the original 5.55-million-event raw extract. See the attached audit.

**This delivery:** A package-level structural test, a one-person simulation smoke test, and internal numeric consistency checks of archived E6 tables are included under `verification/` and must be run by the recipient. These checks **do not amount to a new full clean E6 rerun**.

**Experiments 7–10:** Executable scripts and aggregate S14–S41 results are included, but a full clean rerun of E7–E10 from this assembled package has **not been independently verified in this delivery**. Their scripts create private intermediate workspaces and some require Linux/WSL symlinks; follow `REPRODUCTION_STEPS.md`.

**Legacy benchmark and Experiments 1–5:** Methods and aggregate tables are supplied, but the source archives and original historical environments are not fully self-contained in this handoff. Do not describe them as independently reproduced from raw CMS in this handoff.

## Critical research claims boundary

All source beneficiary event records in the executable E6 input are **CMS DE-SynPUF synthetic**; later events and positive labels are **simulated**. No clinical medication-misuse outcomes or Tawuniya real member-level claims were used to measure the reported performance. AUROC and related scores measure agreement with constructed synthetic assignments, NOT clinical detection accuracy.

## Governance

Do not upload this private handoff to a public repository: it includes row-level synthetic records, simulated worlds, archived fitted model binaries and research code subject to release review. A separate, tested public distribution must be assembled and approved. `*.joblib` is a serialized model binary; load only in a trusted environment.

## Quick checks

```bash
python tooling/preflight.py
python verification/smoke_e6.py
python verification/verify_e6_archived_metrics.py
```

See `REPRODUCTION_STEPS.md` for complete commands and limitations. Verify the SHA-256 manifest before distributing.
