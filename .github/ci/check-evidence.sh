#!/usr/bin/env bash
set -euo pipefail

# CPU validation of archived evidence and deterministic exhibit generators.
export RMSNORM_RUN_CUDA_TESTS=0
shasum -a 256 -c evidence/legacy-rtx2070-sha256.txt
(cd evidence/tesla-t4-colab-2026-12-06 && shasum -a 256 -c SHA256SUMS)
for capture in evidence/*-colab-2026-12-07; do
  (cd "$capture" && shasum -a 256 -c SHA256SUMS)
done
python -B -m bench.third_party.vllm_rmsnorm.check source
python -B -m production.plot_roofline
for pattern in '*showcase.py' test_windows_capture.py test_kernel_candidate.py; do
  python -B -m unittest discover -s tests -p "$pattern" -v
done

python -B showcase/build.py
python -B showcase/build.py --capture evidence/rtx2070-2026-12-03
python -B showcase/build_crossover.py
python -B showcase/build_warp.py
git diff --exit-code -- showcase/index.html showcase/measured.html \
  showcase/fusion-crossover.html showcase/dispatch-holdout.html showcase/warp-intervention.html
