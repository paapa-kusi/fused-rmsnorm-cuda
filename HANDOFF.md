# Reproduction handoff

The candidate adds opt-in FP16 forward ablations, a gated RTX 2070 benchmark, a functional PyTorch training path, and local CI checks. [Design](DESIGN.md) · [Findings](FINDINGS.md) · [Benchmark plan](docs/kernel-main-plan.md)

## Verified locally

- `python3 -B -m unittest discover -s tests -q` exercises the CPU and synthetic-fixture suite. With an existing CPU PyTorch interpreter, run `python3 -B -m unittest discover -s tests -p test_training.py -v` for CPU gradcheck and backward parity.
- `bash .github/ci/check-evidence.sh` verifies capture hashes and reproduces all five generated showcase pages exactly. `node tests/showcase_interaction.cjs` exercises browser interactions through a DOM fixture. [Archived UX audit](docs/ux-audit/README.md)
- `c++ -std=c++17 -Wall -Wextra -Werror tests/cpu_smoke.cpp -o /tmp/cuda-rmsnorm-cpu-smoke` then `/tmp/cuda-rmsnorm-cpu-smoke` checks three synthetic CPU rows. [Local CI commands and branch coverage](.github/ci/README.md)

## Next hardware gate

In the x64 Visual Studio Developer shell on the approved Windows RTX 2070 host, start from the reviewed checkout with CUDA PyTorch, a matching nvcc, the host compiler, Ninja and Nsight Compute already provisioned. Run each command in order and retain diagnostics if any fails. The last local runtime gate returned exit 2 on Darwin before importing Torch. The physical capture remains pending.

```bat
python -B production/bench_roofline.py --check-runtime
ncu --version
ncu --query-metrics --query-metrics-mode all
python -B production/bench_roofline.py --run --profile --output "NEW_PRIVATE_LOCAL_OUTPUT_DIRECTORY"
```

Replace the final argument with a new private local output directory. Profiling requires driver counter access. The planned hardware capture is a single invocation. Keep `runtime.json`, extension build logs and ptxas output, `parity.jsonl`, `timings.jsonl`, the `ncu/` exports and `receipt.json` or `failure.txt`. Preserve partial evidence on failure. The optional framework arms have separate version, platform and arithmetic gates in the plan. CUDA training and the untimed decode-layer check have a separate opt-in test gate documented in `tests/test_training.py`.

## Archived evidence

The public snapshot includes [raw capture archives](evidence/) and [exhibit rebuild tools](showcase/). The earlier handoff and project workflows are retained in the separate local development archive.
