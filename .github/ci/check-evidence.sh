#!/usr/bin/env bash
set -euo pipefail

# CPU validation of archived evidence and deterministic exhibit generators.
export RMSNORM_RUN_CUDA_TESTS=0
for pattern in '*showcase.py' test_compare_sm75.py test_windows_capture.py test_kernel_candidate.py; do
  python -B -m unittest discover -s tests -p "$pattern" -v
done

python -B showcase/build.py
python -B showcase/build.py --capture evidence/rtx2070-2026-12-03
python -B showcase/build_crossover.py
python -B showcase/build_warp.py
git diff --exit-code -- showcase/index.html showcase/measured.html \
  showcase/fusion-crossover.html showcase/dispatch-holdout.html showcase/warp-intervention.html
