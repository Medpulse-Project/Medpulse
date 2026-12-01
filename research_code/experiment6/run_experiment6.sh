#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
PYTHON="${PYTHON:-python}"
# The exact 1,000 native CMS synthetic patient-event histories and original split
# ID files are already in input/. The raw 5.55M-event archive is not required.
"$PYTHON" code/03_generate_parallel.py --regime base --workers 8
"$PYTHON" code/03_generate_parallel.py --regime base --replicate 1 --workers 8 --splits test
"$PYTHON" code/03_generate_parallel.py --regime base --replicate 2 --workers 8 --splits test
for regime in attenuated amplified shifted; do
  "$PYTHON" code/03_generate_parallel.py --regime "$regime" --workers 8 --splits test
done
"$PYTHON" code/04_train_evaluate.py
"$PYTHON" code/05_robustness_lofo.py
"$PYTHON" code/10_order_ablation.py
"$PYTHON" code/06_quality_audit.py
"$PYTHON" code/07_figures_shap.py
"$PYTHON" code/08_write_report.py
"$PYTHON" code/09_build_report_docx.py
printf '\nExperiment 6 reproducibility run complete. Render DOCX separately for PDF.\n'
