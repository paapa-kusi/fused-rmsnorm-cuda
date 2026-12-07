# CUDA benchmark

Use `python3 -B production/bench_roofline.py --print-plan` to inspect the active protocol.
The [published T4 evidence](../evidence/tesla-t4-colab-2026-12-06/README.md) provides the original pinned hardware command, raw samples, parity checks and Nsight counters.
Run `bash .github/ci/check-evidence.sh` to verify archived fingerprints and reproduce the published results and showcase outputs on a CPU.

The separate L4 preflight and the earlier SM75 runner were retired from the active benchmark tree.
Their exact CLI contracts, verification tests and documentation remain available in the [pinned historical revision](https://github.com/paapa-kusi/fused-rmsnorm-cuda/tree/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production).
The L4 preflight produced no performance measurements.

## External comparators and BF16 storage

On an authenticated **free Linux Tesla T4** with CUDA-enabled PyTorch and nvcc, run the preflight in one cell and retain its stderr:

```sh
nvidia-smi
which ninja nvcc
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
python -m pip install vllm liger-kernel ninja > comparator-install.log 2>&1
install_status=$?
cat comparator-install.log
printf 'pip exit status: %s\n' "$install_status"
```

Record the installation exit status, exact package versions and any resolver errors. Inspect the active interpreter again after dependency resolution. Start with the FP16 run. Use a fresh output directory for each command. The vLLM adapter records the installed version and wrapper source hash, requires CUDA registration, and invokes the installed wrapper directly. Liger uses separate add and copy with its FP32 `gemma` cast mode and zero weight offset. Both must pass seeded and exact changed-input parity before they enter the timings. If a package is missing or rejected, preserve its diagnostic and omit that arm when timing the others.

```sh
LIGER_VERSION="$(python -c 'import importlib.metadata as m; print(m.version("liger-kernel"))')"
python -B production/bench_roofline.py --device t4 --check-runtime
python -B production/bench_roofline.py --device t4 --run --output t4-fp16 \
  --optional-arm vllm_cuda --optional-arm liger_rms --liger-version "$LIGER_VERSION"
RMSNORM_RUN_CUDA_TESTS=1 python -B -m unittest discover -s tests -p test_kernel_candidate.py -v
python -B production/bench_roofline.py --device t4 --storage bfloat16 --run --output t4-bf16 \
  --optional-arm vllm_cuda --optional-arm liger_rms --liger-version "$LIGER_VERSION"
```

The BF16 runner compares the scalar shuffle kernel against PyTorch eager add, RMSNorm and output copy. It reuses the ten-shape matrix, shuffled event rounds, cache eviction and graph readbacks. The seeded BF16 reference uses FP32, exact BF16 residual rounding, `atol=0.008` and `rtol=0.005`. The CUDA test covers odd widths, including 4097. Nsight collection currently validates FP16 kernel signatures only.
