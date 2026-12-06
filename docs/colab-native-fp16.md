# Colab FP16 residual add and RMSNorm

The source-only bundles compare stock CUDA PyTorch, custom split CUDA, and custom fused CUDA on one GPU in one Colab VM. The preferred manifest names exactly one Linux-visible NVIDIA L4 (8.9). The separately packaged T4 manifest names exactly one Tesla T4 (7.5). Interpret T4 and L4 measurements independently. Windows RTX 2070 measurements have their own protocol and evidence.

## Bundle and checksums

The ZIP root contains only `manifest.json`, `compare_colab_native.py`, `compare_sm75.py` and `kernel.cu`. The last two files are unchanged from base `2dbe76f15131530da321eb8bc18abc2bb2de6d69`. The target manifest freezes the compile flags and all three source hashes. This bundle needs neither vLLM nor a dataset.

| Artifact | SHA-256 |
| --- | --- |
| `colab-native-fp16-l4.zip` | `e848aa6e4d76eb1ca3fa8ab1a66663d4eb5bee2580961bcfe22d9e1871f16ab4` |
| `colab-native-fp16-t4.zip` | `eff6b677f16a661278d54c66049dda0b65c6ba53cdfa2e45107d1be55927edc8` |
| L4 `manifest.json` | `da1ace5479729a6dc5259f2e5e4fa7fc4b1a360e827fac5e2966e9563919224c` |
| T4 `manifest.json` | `91f6eaea994a18997ffdf542ac0232286e39e821dba3b7ca08992fd1f67d4432` |
| `compare_colab_native.py` | `7647763c8c393c301ef043d8607c9944ded5b888e4b229bceffa1f76bec96a35` |
| `compare_sm75.py` | `94f3fc59cdc7005613f20c14cebac9a4889f19b4b986db27ac9a6e4066b7b906` |
| `kernel.cu` | `a6b3efa1bf341a5cdb69b14f9b75c449625ee34e8576302f37248b0ab49f08e3` |

The published hashes identify earlier bundles built at local revision `08db260e013c5a86a8d1bf153849362b9853c687`. The historical source tree and ZIPs are outside this public snapshot. The packager uses sorted entry names and fixed ZIP timestamps. Compression library versions can affect ZIP bytes. Verify source digests independently when repackaging and record new artifact checksums.

## Colab VM protocol

Use the VM's temporary filesystem with stock CUDA-enabled PyTorch, nvcc, Ninja and a C++ compiler. Leave Drive unmounted. Stop if any preflight or execution command fails. A mismatched GPU, missing dependency, incompatible compiler or failed parity leaves the comparison unmeasured.

Example in a Colab `%%bash` cell after the L4 ZIP has been placed at the indicated VM-local path. For a separately approved T4 session, select the T4 ZIP and checksum before preflight and use a distinct output directory. Run the experiment once per approved allocation.

```bash
set -eu
zip=/content/colab-native-fp16-l4.zip
printf '%s  %s\n' e848aa6e4d76eb1ca3fa8ab1a66663d4eb5bee2580961bcfe22d9e1871f16ab4 "$zip" | sha256sum -c -
work=$(mktemp -d /content/colab-native-fp16.XXXXXX)
printf 'Working directory %s\n' "$work"
python3 -B -m zipfile -e "$zip" "$work"
cd "$work"
python3 -B compare_colab_native.py --print-plan > plan.json
timeout 60s python3 -B compare_colab_native.py --check-runtime > runtime.json
cat runtime.json
```

Inspect the device and toolchain before running. In a separate cell, use the exact printed work directory from the same VM. The benchmark repeats preflight and requires it to match `runtime.json`. The time limit covers the extension build and benchmark together.

```bash
set -eu
cd /content/colab-native-fp16.REPLACE_WITH_PRINTED_DIRECTORY
MAX_JOBS=2 timeout --kill-after=15s 600s python3 -B compare_colab_native.py \
  --run --runtime-lock runtime.json --output receipt.json
python3 -B compare_colab_native.py --verify-report receipt.json
sha256sum plan.json runtime.json receipt.json
```

Keep the original receipt, preflight, plan, checksums and exit output for a raw-row audit. A fresh process and output filename are needed for a repeat. Offline verification recomputes the medians, nearest-rank p50/p90/p95, and within-round ratios from the 720 raw rows. It also requires all 24 seeded parity checks and 12 changed-input graph probe records. Receipt validation checks internal integrity. Hardware origin should be corroborated with same-run VM evidence.

## Measurement scope

Four fixed shapes include the odd-width `7×4097` case. Each arm gets the same FP16 input bytes within a run. All arms overwrite the residual with the rounded FP16 sum before FP32 RMSNorm arithmetic, then overwrite the input with the normalized FP16 result. The timed PyTorch arm performs `r.add_(x)` followed by `x.copy_(torch.nn.functional.rms_norm(...))`. Eager CUDA event intervals include the effects of host-fed launches. Graph replays use fixed addresses and precede timing with seeded and changed-input readback of both buffers. Each case and mode has 30 paired rounds across the six balanced arm orders. Each latency is an event interval divided by 16 calls. Keep eager and graph results separate. Identify the exact stock Torch build in any result and use an on-device trace before naming its internal RMSNorm implementation. The study measures the operator and leaves model latency and throughput unmeasured.

Build and execution on Colab still require a compatible VM. See [PyTorch C++ extension documentation](https://docs.pytorch.org/docs/2.15/cpp_extension.html), [PyTorch CUDA graphs](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs), and [NVIDIA GPU compute capability](https://developer.nvidia.com/cuda/gpus).
