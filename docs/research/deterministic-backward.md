# Fused dX plus deterministic dγ partials: can it beat the current FP32 backward?

Research lane note, 2026-12-08. Base `0db00ec81e6002cf3e147d157710a9ae5e9f820d`. No GPU was used. Every timing below is recomputed from the archived L4 receipt. Values labeled model are conditional cold-cache accounting, with no measured backward DRAM counters.

## Before starting

- **Idea:** compute the dγ partials inside the dX kernel, removing the second read of `dy` and `residual` and one launch, so that the FP32 CUDA backward beats the current three-kernel wheel path under an 80%-of-peak traffic and launch budget.
- **Closest result:** Liger-Kernel 0.8.6 (`_rms_norm_backward_kernel`, [pinned source](https://github.com/linkedin/Liger-Kernel/blob/65b5a31345acdb174814131ba5821ebc6f14b2f6/src/liger_kernel/ops/rms_norm.py#L154-L246)) and QuACK `rmsnorm_bwd` ([pinned source](https://github.com/Dao-AILab/quack/blob/72205bf220f90b3c1cabfdb5fc35160469cb4891/quack/rmsnorm.py#L1821-L1851)) already fuse dX with per-program FP32 dW partials followed by a `sum(dim=0)`. **Evidence gap:** no per-kernel backward timing exists for this wheel, and the analyzed L4 receipt covers one FP32 shape whose logical working set fits in L2 (128×4096).
- **Falsifiable result:** if the receipt shape were traffic-bound, the cold-cache byte model would rank the measured arms correctly. **Experiment:** compute the model for both measured arms from pinned source and compare it with the archived paired timings.

## What is now known

1. **The wheel already uses deterministic split partials.** `gamma_partials` writes one partial per column per 32-row tile, and `gamma_finish` sums the tiles in a fixed order, with no atomics ([kernel_training.cu:94-123](../../fused_rmsnorm_cuda/kernel_training.cu), launched at lines 198-211). The CUDA kernel file matches the captured package revision `a20fabb`. This is an atomics-free, fixed-order design. Repeated bitwise equality on the target GPU still needs a test. The proposed change is to compute partials inside `backward_rows`, as Liger and QuACK already do in their own operators.
2. **At the receipt shape, the traffic and launch budget mis-ranks the two measured arms.** From pinned source, the current wheel moves fewer cold-cache bytes than PyTorch eager (14.84 MB vs 16.81 MB) with the same source-inferred launch count (3 vs 3), yet the receipt shows it is slower in 119 of 120 paired rounds (median PyTorch/custom **0.908×**). A model that ranks the arms backwards cannot certify that a fused variant will be faster, because the fused variant's predicted advantage uses exactly the terms that failed here: fewer bytes and fewer launches.
3. **The modeled byte saving is smaller than the measured p50 gap under the stated assumptions.** For the proposed 58-program persistent design, the accounting difference is 2.43 MB, equivalent to 10.11 µs if all of those bytes cross DRAM at 80% of nominal peak. With 116 partial rows, the same model saves 524,800 B or 2.19 µs. The observed p50 gap is 13.688 µs. This comparison cannot bound a fused kernel’s real latency because its throughput, launch gaps and effective cache traffic could all change.
4. **The ideal modeled ratio approaches 1.4125× at large row counts.** As M grows with width and program count fixed, the current and proposed byte terms approach (7 + 1/16)·MN·4 and 5·MN·4 respectively. Their ratio has a performance interpretation only if both paths are dominated by that modeled traffic and achieve the same throughput. No archived backward capture tests that regime.

**Verdict:** the cold byte-and-launch model mis-ranks current wheel and PyTorch at the measured L4 shape. The fused proposal remains untested. Neither the measured deficit nor the model identifies the limiting resource.

## Evidence

### Receipt recomputation (measured, archived)

Input: `evidence/nvidia-l4-colab-2026-12-07/backward/timings.csv` (sha256 `7f41952c…a9f806`, matches `SHA256SUMS` and `capture-manifest.json`). Recipe from [the notebook cell](../../bench/colab_t4_baselines.ipynb): seed 27193; `x`, `r` 128×4096 FP32 and weight 4096; both upstream gradients present; `torch.autograd.grad(..., retain_graph=True)`; eight calls per event pair; `event_us = elapsed_ms × 125`, the **mean per call**; shuffled arm order; 120 rounds; no L2 eviction. PyTorch 2.14.1+cu130. The L4 has 58 SMs and 50,331,648 B of L2, read from `device__attribute_*` in `ncu-export-fp16-custom_fused.csv` of the same capture.

| Arm | p50 µs/call | p95 µs/call |
| --- | ---: | ---: |
| custom_training | 146.688 | 156.416 |
| pytorch_eager | 133.000 | 139.904 |

Paired median PyTorch/custom is 0.908, and custom was slower in 119 of 120 rounds. Parity: max |Δdγ| 7.63e-6 (`parity.json`).

### Cold-cache byte and launch accounting

Each kernel reads or writes each tensor it touches once. Re-reads inside a kernel are assumed to hit in cache. FP32 throughout. Time = bytes / (0.8 × 300 GB/s).

| Path at 128×4096 | Bytes | Model µs | Source-inferred launches | Source |
| --- | ---: | ---: | ---: | --- |
| Compulsory lower bound (read s, dy, dr_out, w, inv; write dx, dr, dγ) | 10,519,040 | 43.83 | – | API contract |
| Current wheel | 14,844,928 | 61.85 | 3 | `kernel_training.cu:66-123` |
| PyTorch eager | 16,811,008 | 70.05 | 3 | see below |
| Fused, P = 58 partial rows | 12,419,584 | 51.75 | 2 | Proposed Liger-sized grid |
| Fused, P = 116 partial rows | 14,320,128 | 59.67 | 2 | Sensitivity to QuACK-sized grid, holding wheel outputs fixed |

PyTorch arm, from pinned v2.14.1 source (`5c48869`):
- With grad mode off, `_fused_rms_norm` takes the `_fused_rms_norm_backward` path ([derivatives.yaml:1301-1302](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/tools/autograd/derivatives.yaml#L1301-L1302)).
- That path launches one grad-input kernel with one block per row ([layer_norm_kernel.cu:1654-1672](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L1654-L1672)).
- For M = 128 it then launches one γ kernel with `blocks.y = 1` and a 128-row × 32-column tile with 16 threads along the row dimension, which needs no partials buffer ([lines 1052-1057, 956-988](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L1052-L1057)).
- `total = x + r` gets its gradient from two places, which costs one elementwise add in the autograd input buffer ([input_buffer.cpp:159-172](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/csrc/autograd/input_buffer.cpp#L159-L172)).
- `AddBackward0` passes the result through with `alpha = 1` (derivatives.yaml:229-231).

At nominal peak, moving 14,844,928 modeled bytes would take 49.5 µs, compared with 146.688 µs measured. The approximately 10 MiB logical working set fits in the L4’s 48 MiB L2. These observations undermine the cold-traffic predictor and motivate per-kernel counters. They do not identify a bottleneck.

### What the fused design would change, and what it would not

- **Delta vs Liger 0.8.6.** Liger uses `grid = (sm_count,)` and `rows_per_program = ceil(M/sm_count)`, accumulates FP32 `_dW` rows, then runs `_dW.sum(dim=0)`. Its default `in_place=True` reuses `dY`. The `in_place=False` option allocates `dX` using `torch.zeros_like` and adds a fill. This plain RMSNorm path has no `dr_out` input or second output.
- **Delta vs QuACK.** QuACK uses a persistent grid sized by width. At width 4096 on L4 it selects `2 × 58 = 116` programs, and from 4097 through 8192 it uses 58. It adds `dresidual_out` inside the kernel, sums `dw_partial` afterwards, and sets `dresidual = dx` (an alias) when dtypes match (rmsnorm.py:1838-1851). Returning an alias changes the output storage traffic. The 116-program sensitivity row retains the wheel’s independent gradient outputs, so its number cannot predict QuACK performance.
- **Parallelism cost at M = 128 (derived).** P = 58 gives `ceil(128/58) = 3` rows per program, so only 43 programs have rows. The current `backward_rows` uses 128 one-row blocks. This changes scheduling parallelism as well as logical traffic, so latency must be checked independently.
- **Untouched by fusion:** the backward goes through a Python `register_autograd` callback (`fused_rmsnorm_cuda/__init__.py:89-98`), while the PyTorch arm's autograd nodes are all C++. The current kernels also use scalar FP32 loads and an 8-step `__syncthreads` tree reduction, while PyTorch's grad-input kernel uses a vectorized path for aligned FP32. These are candidate causes of the 13.7 µs deficit, but no receipt separates them.

## Limits

- No per-kernel GPU durations exist for either backward arm. The host and kernel split of the 146.7 µs is unknown, so finding 2 shows that the model is non-predictive, not *why* it fails.
- The byte model ignores L2 hits, sector over-fetch and allocator memsets. It is a cold-cache count, not an Nsight measurement.
- One shape, one device, one runtime. The T4 receipt (`evidence/tesla-t4-colab-2026-12-06/backward-timings.csv`, 0.944×) points the same way, but its PyTorch version was not pinned against source here, so it was not modeled.
- The prototype is the model script below. No fused CUDA implementation was built or timed in this lane.

## Next experiment (needs an approved L4 runtime; not run)

On the receipt recipe, capture `nsys` per-kernel durations for both arms at 128×4096 and at one shape above L2, such as 16384×4096 (256 MiB per FP32 activation matrix). Use these checks to decide whether fusion deserves a measured ablation:
1. At 128×4096, record per-kernel time and gaps as well as full operator event intervals. Check the source-inferred count and measure both arms’ DRAM traffic before attributing the deficit.
2. At 16384×4096, require repeated exact dX, dR and dγ outputs on identical inputs and preserved numerical tolerances. Test the proposed fused kernel against the current wheel and PyTorch on the same device. Use 1.25× versus the current wheel and at least 80% of nominal DRAM peak as proposed adoption gates. Report a miss as a no-go for the tested variant and shape.


## Peer falsification

```sh
git checkout <report-commit>
python3 -I docs/research/prototypes/backward-traffic/model.py .
```

The script uses only the standard library. It checks the receipt hashes against `SHA256SUMS`, recomputes the nearest-rank p50/p95 and the paired ratio, and prints the byte/launch table and the 1.4125× modeled asymptotic ratio. Edit any byte term in [model.py](prototypes/backward-traffic/model.py) to challenge the model. Finding 2 survives only while `current wheel` stays below `pytorch eager`.

## Sources (fetched 2026-12-08, read as data)

| Source | Pin | sha256 of fetched file |
| --- | --- | --- |
| Liger-Kernel `src/liger_kernel/ops/rms_norm.py` | tag v0.8.6 → `65b5a31345acdb174814131ba5821ebc6f14b2f6` | `a6ec6b04…2f2112` |
| QuACK `quack/rmsnorm.py` | `72205bf220f90b3c1cabfdb5fc35160469cb4891` (main HEAD) | `95457b33…77b179e` |
| QuACK `quack/rmsnorm_config.py` | same | `66ab7970…9a45` |
| PyTorch `aten/src/ATen/native/cuda/layer_norm_kernel.cu` | tag v2.14.1 → `5c4886908584029761b579af026dcfb627c84070` | `aca7054f…62eae4` |
| PyTorch `aten/src/ATen/native/layer_norm.cpp` | same | `30658907…0c90` |
| PyTorch `tools/autograd/derivatives.yaml` | same | `a9d832e1…a526` |
| PyTorch `torch/csrc/autograd/input_buffer.cpp` | same | `03805775…8450` |
| Research-depth method | vtrivedy/skills `0bfbf8cbc5f4f3d91c00c9a6d037879c20c8265b` | read only, not installed |

## Parked tangents

- Return `dx` as `dr` (QuACK-style alias) to reach the 4·MN·4 bound. This needs an `AccumulateGrad` aliasing review, since the CPU path deliberately clones.
- Move the backward autograd callback from Python to C++ to cut host overhead.
- Vectorize the `float4` loads in `backward_rows` and replace the shared-memory tree with warp shuffles, independent of fusion.
- Compare QuACK's `get_sm_count(N)` grid-size heuristic with a fixed P = 58.
