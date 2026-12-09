# SM75 RMSNorm with Dynamic Per-Token Symmetric INT8 Epilogue

The pinned vLLM CUDA source already implements fused residual-add, RMSNorm and rowwise INT8 quantization. The existing fused and separate paths disagree on the INT8 output of explicit arithmetic counterexamples. A register-staged path that matches the separate CUDA contract remains an untested proposal.

## Before starting

- **One-sentence idea:** A single-load, register-staged SM75 fused residual-add + RMSNorm + dynamic per-token symmetric INT8 epilogue can eliminate FP16 normalization materialization while matching the exact rounding and scaling semantics of vLLM's unfused `fused_add_rms_norm` + `dynamic_scaled_int8_quant` path.
- **Closest actual result and evidence gap:**
  - **Pinned primary vLLM source ([`v0.20.1` at `132765e3560659ff63ebd236203672e991b70e08`](https://github.com/vllm-project/vllm/tree/132765e3560659ff63ebd236203672e991b70e08)):** vLLM **already implements** a CUDA kernel [`rms_norm_dynamic_per_token_quant_kernel`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu#L12-L91) that supports `torch.int8` and `residual`, **but** (1) vLLM's Inductor pass [`RMSNormQuantFusionPass`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/compilation/passes/fusion/rms_quant_fusion.py#L593-L652) and W8A8 INT8 linear runner [`CutlassInt8ScaledMMLinearKernel`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/model_executor/kernels/linear/scaled_mm/cutlass.py#L117-L150) do not wire INT8 to it, (2) the CUDA kernel performs **three** global reads of `(input, residual)` in 64-bit `vec4_t` loads with 1024-thread blocks, and (3) its FP32 residual sum, pre-weight FP16 rounding, `FLT_EPSILON` scale floor, and double-division `1.0f / (absmax / 127.0f)` diverge from the unfused composite.
  - **Archived SM75 baseline ([`evidence/tesla-t4-colab-2026-12-07/README.md`](../../evidence/tesla-t4-colab-2026-12-07/README.md)):** On Tesla T4 (`4096×8192`, FP16, unquantized), [`vector_rms<8192>`](../../production/kernel_candidate.cu#L107-L148) measured `266.58 GB/s` (`83.31%` of `320 GB/s`, `155,059,424` B read + `150,915,616` B write, `1,147,776 ns` active duration; earlier [`2026-12-06`](../../evidence/tesla-t4-colab-2026-12-06/ncu/summary.json): `269.00 GB/s`, `84.06%`, `1,137,664 ns`).
  - **Evidence gap:** Neither vLLM's `rms_norm_dynamic_per_token_quant` (in `int8` mode) nor a register-staged matched-semantics SM75 fused norm+INT8 kernel has been benchmarked or profiled with Nsight Compute here (Colab session cap spent; no GPU on this macOS host).
- **One falsifiable result and experiment:** At FP16 4096×8192 on T4, test whether the single-load epilogue matches the direct separate-CUDA residual, scale and INT8 outputs, records less than 285 MB of measured DRAM traffic, and wins the paired latency comparison against that parity-qualified path. Record the existing fused vLLM operation separately if its different contract fails parity. Use 64 registers/thread and zero spilling as proposed compiler targets.

---

## 1. Exact Pinned vLLM CUDA Path and Novelty Check

All vLLM citations target the repository's pinned tag `v0.20.1` ([`bench/third_party/vllm_rmsnorm/README.md`](../../bench/third_party/vllm_rmsnorm/README.md)), commit `132765e3560659ff63ebd236203672e991b70e08`.

| Path in vLLM `v0.20.1` | Exact CUDA / Python Symbols | Status for SM75 W8A8 INT8 | Global Activation Passes |
| --- | --- | --- | --- |
| **Active unfused W8A8 INT8 path** | [`RMSNorm.forward_cuda`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/model_executor/layers/layernorm.py#L312-L315) → [`fused_add_rms_norm_kernel<scalar_t, 8>`](../../bench/third_party/vllm_rmsnorm/upstream/csrc/layernorm_kernels.cu#L91-L150) → [`CutlassInt8ScaledMMLinearKernel.apply_weights`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/model_executor/kernels/linear/scaled_mm/cutlass.py#L129-L149) → [`dynamic_scaled_int8_quant_kernel`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/w8a8/int8/scaled_quant.cu#L144-L179) → [`cutlass_scaled_mm_sm75`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_c2x.cu#L40-L60) | **Active in runtime** (`CompressedTensorsW8A8Int8.get_min_capability() == 75`) | Norm: `3` reads (`x`, `r`, `r` re-read), `2` writes (`r`, `y_norm`); Quant: `2` reads (`y_norm` × 2), `1` write (`q`) |
| **Existing fused CUDA op (unwired for INT8)** | [`torch.ops._C.rms_norm_dynamic_per_token_quant`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/torch_bindings.cpp#L242-L247) → [`rms_norm_dynamic_per_token_quant_kernel`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu#L12-L91) → [`layernorm_utils.cuh`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/fused_kernels/layernorm_utils.cuh#L234-L559) + [`quant_conversions.cuh`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/fused_kernels/quant_conversions.cuh#L15-L62) | **Implemented in C++/CUDA** (`VLLM_DISPATCH_QUANT_TYPES` includes `Char`/`int8_t`; compiled unconditionally in [`CMakeLists.txt`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/CMakeLists.txt#L304)), **omitted from the examined Inductor matcher** | `3` reads of `(x, r)` (`compute_rms`, `compute_dynamic_per_token_scales`, `norm_and_quant`) in 64-bit `vec4_t`, `2` writes (`r`, `q`) |
| **Inductor norm+quant fusion pass** | [`RMSNormQuantFusionPass`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/compilation/passes/fusion/rms_quant_fusion.py#L609-L650) + [`MatcherQuantFP8`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/compilation/passes/fusion/matcher_utils.py#L33-L45) | Registers **only `FP8_DTYPE`**; `kInt8DynamicTokenSym` ([`quant_utils.py#L182`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/model_executor/layers/quantization/utils/quant_utils.py#L182)) is omitted from `FUSED_OPS` and `QUANT_OPS` | N/A (does not match INT8) |

**Where the pinned implementation stops.**
1. **Existing primitive.** Calling a single CUDA kernel for `RMSNorm + residual + dynamic per-token int8` already exists in [`fused_layernorm_dynamic_per_token_quant.cu`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu#L136-L198) and contains a Turing-compatible INT8 conversion (`cvt.rni.sat.s8.f32` in [`quant_conversions.cuh#L35`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/fused_kernels/quant_conversions.cuh#L35) is native Turing PTX).
2. **Candidate gap in the pinned source path.**
   - `rms_norm_dynamic_per_token_quant_vec` performs **3 passes** over `(input, residual)` (`compute_rms`, `compute_dynamic_per_token_scales`, `norm_and_quant`) using 64-bit `vec4_t<__half>` loads (`8 B`) and launches `min(hidden_size, 1024)` = `1024` threads/block (`1` block/SM max on SM75), replacing `2N` of normalized-output writes, `4N` of quantizer reads and `2N` of residual rereads with `8N` of extra `(x, r)` reads, tying at `15N` logical activation bytes. Block-local repeated accesses can hit cache.
   - Its rounding and scale arithmetic disagree with vLLM's active unfused composite (`fused_add_rms_norm` + `dynamic_scaled_int8_quant`) on three independent mechanisms proven in Section 2.

---

## 2. Semantic Analysis and Analytical Counterexamples

No matching pretrained-model activations were used. The CPU examples below are arithmetic counterexamples constructed to distinguish the pinned source formulas. They provide no latency or model-accuracy measurement.

### Exact Contract Comparison

Let `x, r, w` be FP16 row inputs and `inv = rsqrtf(mean(s^2) + eps)`.

| Stage | Contract U: Unfused Composite (`fused_add_rms_norm` + `dynamic_scaled_int8_quant`) | Contract V: vLLM Existing Fused (`rms_norm_dynamic_per_token_quant`) | Contract M: Matched Fused Epilogue (Proposed SM75) |
| --- | --- | --- | --- |
| Residual sum `s` | `__half2` add = `fp16(fp32(x) + fp32(r))` before squaring | `fp32(x) + fp32(r)` (unrounded for RMS & norm; rounded only on final `r` store) | `fp16(fp32(x) + fp32(r))` before squaring (in registers) |
| Norm × weight `y` | `fp16(fp32(s) * inv * fp32(w))` (single FP16 cast) | `fp16(fp32_sum * inv) * w` (FP16 cast **before** `__hmul` with `w`) | `fp16(fp32(s) * inv * fp32(w))` (single FP16 cast, retained in registers) |
| Scale `scale` | `absmax / 127.0f` (`0.0f` if `absmax == 0`) | `fmaxf(absmax / 127.0f, FLT_EPSILON)` (`1.1920929e-7f`) | `absmax / 127.0f` |
| Inverse scale `inv_s` | `(absmax == 0.0f) ? 0.0f : (127.0f / absmax)` | `1.0f / scale` (two FP32 divisions) | `(absmax == 0.0f) ? 0.0f : (127.0f / absmax)` |
| Quantization `q` | `cvt.rni.sat.s8.f32(fp32(y) * inv_s)` | `cvt.rni.sat.s8.f32(fp32(y) * inv_s)` | `cvt.rni.sat.s8.f32(fp32(y) * inv_s)` |

*Note on FP16 addition exactness:* Because FP16 has an 11-bit significand, any second FP16 summand whose LSB reaches bit `exp(a) - 24` has magnitude `< 2^(exp(a)-13) = 0.25 * ulp_fp16(a) < 0.5 * ulp_fp16(a)`, so `fp16(fp32(a) + fp32(b))` never double-rounds relative to `__hadd(a, b)` or `fp16(fp64(a) + fp64(b))` (matching [`kernel_candidate.cu#L21-L23`](../../production/kernel_candidate.cu#L21-L23)).

### Minimal Verified Counterexamples (`eps = 1e-5`, IEEE-754 FP16/FP32)

1. **Repo canary (`check.py` `CANARY`):** On [`bench/third_party/vllm_rmsnorm/check.py#L22-L26`](../../bench/third_party/vllm_rmsnorm/check.py#L22-L26), Contract U yields `y_u = [-1.845703125, -0.09014892578125, 0.45947265625, -1.47265625]` (`scale = 0.014533095061779022`), whereas Contract V yields `y_v = [-1.8447265625, -0.09014892578125, 0.459716796875, -1.4736328125]` (`scale = 0.014525406062602997`). Even `y` and `scales` diverge on the project's existing 4-element canary.
2. **Contract U vs Contract V `int8` flip:**
   - `x = [-1.3583984375, 2.849609375, 3.9296875, 1.5361328125]`
   - `r = [3.98046875, 1.4365234375, -0.9931640625, 2.619140625]`
   - `w = [1.0986328125, 1.0224609375, 0.9580078125, 0.8818359375]`
   - Contract U gives `scale = 0.009650282561779022`, `q = [83, 127, 82, 106]`.
   - Contract V gives `scale = 0.009657972492277622`, `q = [83, 127, 81, 106]` (element 2 flips `82 -> 81`).
3. **Why Contract M MUST keep the FP16 cast of `y` in registers (Contract U vs unrounded-FP32 `y`):**
   - `x = [-5.53515625, -2.47265625, -1.021484375, -1.529296875]`
   - `r = [-0.007659912109375, -3.14453125, 0.0016393661499023438, -0.340087890625]`
   - `w = [0.63525390625, 0.425537109375, 1.1123046875, 1.134765625]`
   - Contract U (`y` rounded to FP16 before `absmax`/`quant`) gives `scale = 0.006785955745726824`, `q = [-127, -86, -41, -76]`.
   - Skipping the FP16 round on `y` gives `scale = 0.006784123834222555`, `q = [-127, -86, -41, -77]` (element 3 flips `-76 -> -77`).
   - Cost to preserve Contract U in registers: `1` `__float2half_rn` + `__half2float` per element (`0` global memory bytes).
4. **Why Contract M MUST use `127.0f / absmax` without `FLT_EPSILON` floor:**
   - **Double-division 1-ULP tie flip:** For `y = [-1.029296875, 0.257568359375, -1.9833984375, 0.99169921875]`, `absmax = 1.9833984375` and `y[3] = absmax / 2`, whose exact quotient is `63.5`. Single division `127.0f / absmax = 64.03150939941406f` gives `63.499996f -> 63`; double division `1.0f / (absmax / 127.0f) = 64.0315170288086f` gives `63.500004f -> 64`, flipping `q = [-66, 16, -127, 63]` vs `[-66, 16, -127, 64]`.
   - **Small-magnitude clamp divergence:** For `x = [1.0, 1.0, 1.0, 1.0]`, `r = [0.0, 0.0, 0.0, 0.0]`, `w = [2^-20, 2^-20, 2^-20, 2^-20]` (`y = [9.536743e-7, ...]`), Contract U gives `scale = 7.5092466e-9`, `q = [127, 127, 127, 127]`, whereas `FLT_EPSILON` clamping gives `scale = 1.1920929e-7`, `q = [8, 8, 8, 8]`.

**Accumulation-order counterexample.** The pinned vLLM norm adds an eight-element pack subtotal to the lane sum and reduces through CUB. The project's packed kernel adds individual squares and uses a separate shuffle tree. At width 8192 and 256 threads, a row with 4096 at column 0 and ones at columns 2048–2055 puts both packs on the same lane. The resulting FP32 lane totals are 16,777,224 and 16,777,216 respectively before block reduction. Equal block sizes or matching high-level formulas therefore cannot establish exact scale or INT8 parity. Freeze vector dispatch, pack arithmetic, block reduction and compiler flags before using the direct separate CUDA implementation as the exact oracle. The standalone candidate must reproduce that path on each admitted shape. [vLLM pack accumulation](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/type_convert.cuh#L176-L192) · [Project vector path](../../production/kernel_candidate.cu#L108-L147)

---

## 3. Logical access accounting and archived DRAM baseline (`4096 × 8192`, Tesla T4)

Workload: `M = 4096`, `K = 8192`, `N = 33,554,432` elements, FP16 inputs.
- Tensor sizes: `x` = `2N = 67,108,864 B` (`64.00 MiB`), `r` = `2N = 67,108,864 B` (`64.00 MiB`), `y_norm` (if materialized) = `2N = 67,108,864 B`, `q` = `1N = 33,554,432 B` (`32.00 MiB`), `w` = `2K = 16,384 B` (`16 KiB`), `scales` = `4M = 16,384 B` (`16 KiB`).
- T4 hardware limits (verified in [`ncu-export-candidate_vector.csv`](../../evidence/tesla-t4-colab-2026-12-07/ncu-export-candidate_vector.csv)): `40` SMs, `4 MiB` (`4,194,304 B`) L2 cache, `320 GB/s` nominal DRAM peak. Each 64 MiB activation buffer exceeds L2 capacity. This does not determine how many intra-kernel global loads hit L2, particularly for repeated accesses to an active block’s row.

### Archived Measured T4 Nsight Compute Baseline (`4096×8192`, Eager, Unquantized FP16)

From [`evidence/tesla-t4-colab-2026-12-07/ncu-export-*.csv`](../../evidence/tesla-t4-colab-2026-12-07/README.md#fp16-nsight-ablation) (and [`2026-12-06`](../../evidence/tesla-t4-colab-2026-12-06/ncu/summary.json)):
- `custom_fused` (source rereads `r`): `263,949,824 B` read + `156,169,504 B` write = `420,119,328 B`, `1,744,576 ns` (`240.81 GB/s`, `75.25%` peak), `28` regs/thread.
- `candidate_vector` (`8N + 2K = 268,451,840 B` logical): `155,059,424 B` read (`1.1551×` logical `4N+2K`) + `150,915,616 B` write (`1.1244×` logical `4N`) = `305,975,040 B` (`1.1398×` logical), `1,147,776 ns` (`266.58 GB/s`, `83.31%` peak), `48` regs/thread, `256 B` SMEM, `25.60` waves/SM (`2026-12-06`: `306,028,896 B`, `1,137,664 ns`, `269.00 GB/s`, `84.06%`).

### Logical access accounting

The first byte total counts each logical weight access. The last column assumes one weight-vector fetch per call, with cache reuse. Neither is a DRAM measurement. Transaction rounding, spills and activation cache behavior are outside this arithmetic.

| Path | Activation read + write terms | Weight terms | Scale terms | Source bytes | Weight-once model bytes |
| --- | --- | --- | --- | ---: | ---: |
| vLLM separate norm and INT8 quant | `10N + 5N` | `2N` | `4M` | 570,441,728 | 503,349,248 |
| Project packed norm + same quantizer | `8N + 5N` | `2N` | `4M` | 503,332,864 | 436,240,384 |
| Existing vLLM fused CUDA path | `12N + 3N` | `4N` | `4M` | 637,550,592 | 503,349,248 |
| Proposed register-staged epilogue | `4N + 3N` | `2N` | `4M` | 302,006,272 | 234,913,792 |

The existing fused CUDA path removes a `2N` normalized write, its `4N` of quantizer reads, and `2N` in residual rereads. It adds `8N` in input and residual reads, tying the separate path at `15N` activation-access bytes under this model. The staged proposal reduces the logical weight-once total by 53.33%. The 285 MB measured-DRAM threshold is an experimental gate. The unquantized archived Nsight counters cannot predict its outcome.

---

## 4. Register vs Shared-Memory Staging and GEMM Consumer Boundary

### Register vs Shared-Memory Staging on SM75 (`threads = 256`, `8` warps/block)

SM75 limits ([`ncu-export-candidate_vector.csv`](../../evidence/tesla-t4-colab-2026-12-07/ncu-export-candidate_vector.csv)): `65,536` 32-bit registers/SM, `65,536 B` SMEM/SM (`49,152 B` max/block), `1,024` threads/SM (`4` blocks/SM at `256` threads/block). Reaching `4` blocks/SM (`100%` warp occupancy) requires **`<= 64` registers/thread** and **`<= 16,384 B` SMEM/block**.

| Staging Choice (at `W = 8192`, `32` elems/thread) | State Held Across Barriers | Per-Thread Regs / Block SMEM | Max SM75 Occupancy | Verdict |
| --- | --- | --- | --- | --- |
| **Register staging with in-place `y` overwrite (recommended)** | Phase 1→2: `s` (FP16, `16` regs). Phase 2: load `w` once per 8-half pack, compute `y = fp16(fp32(s)*inv*fp32(w))`, **overwrite `s` in-place** with `y`, reduce `absmax`. Phase 3: quantize `y` from the same `16` regs, pack `4×int8` (`st.global.v4.u32` every `16` elems). | Projected `~50–56` regs/thread (`candidate_vector<8192>` uses `48`), `<= 256 B` SMEM | **`4` blocks/SM (`100%`)** if `ptxas <= 64` regs & `0` spills | **Candidate for `W <= 8192`**; `ptxas -v` gate required |
| **Shared-memory staging of `s` (FP16)** | `8192 × 2 B = 16,384 B` + `256 B` reduction = `16,640 B`/block | Lower regs (`~32–40`), `16,640 B` SMEM (`4 × 16,640 = 66,560 B > 65,536 B`) | **`3` blocks/SM (`75%`)** at `W=8192`; `4` blocks/SM at `W=4096` (`8,448 B`) | Fallback if register staging exceeds `64` regs/thread or `W > 8192` |

### GEMM Consumer Boundary (`cutlass_scaled_mm_sm75`)

- **Constraint for the existing tiled W8A8 INT8 consumer.** Both `inv_rms` and `absmax_m = max_k |y_{m,k}|` depend on the entire `K`-dimension (`4096` or `8192`) of token `m` before the first `K`-tile (`TileShape<128,128,64>`, [`scaled_mm_c2x_sm75_dispatch.cuh#L22`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_c2x_sm75_dispatch.cuh#L22)) can execute `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`. Because each output-channel tile (`N_tile = 128`) consumes the same quantized row `m`, fusing norm+quant into the GEMM prologue would replicate the full `K`-row norm+quant read traffic `ceil(N_out / 128)` times (`32×` at output width `N_out=4096`).
- **Consumer ABI boundary:** `cutlass_scaled_mm_sm75` ([`scaled_mm_c2x.cu#L40-L60`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_c2x.cu#L40-L60), [`scaled_mm_epilogues_c2x.hpp#L98-L100`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/libtorch_stable/cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp#L98-L100)) requires contiguous `A: int8[M, K]` (`16`-byte aligned, `K % 16 == 0`) and `a_scales: float[M, 1]`, dequantizing `D = (a_scales * b_scales) * (A_q @ B_q)` inside the GEMM epilogue. Emitting `(q, scales)` directly from the RMSNorm epilogue satisfies this ABI with zero glue kernels or layout transposes.

---

## 5. Pinned Same-Input GPU Experiment

When an approved SM75 Tesla T4 runtime is available (note [`bench/third_party/vllm_rmsnorm/README.md`](../../bench/third_party/vllm_rmsnorm/README.md) Linux SM75 acceptance):
1. **Inputs & protocol:** Reuse [`production/bench_roofline.py`](../../production/bench_roofline.py) deterministic 10-shape matrix (`rows ∈ {1, 16, 128, 1024, 4096}`, `width ∈ {4096, 8192}`, seeds `207575 + i`), `eps = 1e-5`, FP16 contiguous 16-byte-aligned buffers, `120` paired shuffled rounds per mode (`eager` and CUDA `graph` replay separately), `16 MiB` L2 eviction before each timed call.
2. **Same-input arms:**
   - `vllm_unfused`: [`vllm::fused_add_rms_norm`](../../bench/third_party/vllm_rmsnorm/upstream/csrc/layernorm_kernels.cu#L91-L150) + [`vllm::dynamic_scaled_int8_quant`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/w8a8/int8/scaled_quant.cu#L144-L179).
   - `candidate_plus_vllm_quant`: [`vector_rms`](../../production/kernel_candidate.cu#L108-L148) + `vllm::dynamic_scaled_int8_quant`.
   - `vllm_fused_int8`: [`vllm::rms_norm_dynamic_per_token_quant`](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu#L136-L198) (`out.dtype = torch.int8`, `residual` passed; parity reported separately because of Section 2's 3 semantic differences).
   - `candidate_int8_epilogue`: lane-namespaced SM75 single-load register-staged prototype implementing Contract M (with 128-bit `uint4` INT8 stores).
   - Optional consumer-boundary verification: feed `(q, scales)` from each arm into `cutlass_scaled_mm_sm75` at `[M, 8192] × [8192, 8192]` to verify end-to-end FP16 GEMM output parity and latency.
3. **Gates & Nsight counters:**
   - Compiler gate: `nvcc -O3 -gencode=arch=compute_75,code=sm_75 -Xptxas=-v` must report `0` spill bytes and `<= 64` regs/thread for `4096` and `8192`.
   - Parity gate: compare the direct separate CUDA path on each admitted shape using the same aligned contiguous `q[M,K]` and FP32 `scales[M,1]`, and restore fresh inputs before each call or replay. Require exact residual, scale and INT8 outputs in both modes and use an FP64 check for the mathematical contract. Limit the comparison to consumers of `(residual,q,scales)` that do not observe the separate path’s overwritten FP16 `x`. Include the same allocation and copy work on both sides, or preallocate both paths.
   - Profiler gate (`4096×8192` eager, `--replay-mode application --cache-control none --clock-control none --profile-from-start off`): verify `dram__bytes_read.sum + dram__bytes_write.sum`, `gpu__time_duration.sum`, `sm__cycles_elapsed.avg.per_second`, and `launch__waves_per_multiprocessor` against the proposed 285 MB experimental gate.

---

## 6. Peer-Falsification Commands

Run locally to verify the repository baseline and reproduce the arithmetic counterexamples and the logical-access totals:

```sh
python3 -B -m unittest discover -s tests -q && bash .github/ci/check-evidence.sh
python3 -c '
import torch
def f32(t): return t.to(torch.float32)
def rni_s8(v): return torch.clamp(torch.round(v), -128, 127).to(torch.int8)
def run_u(x, r, w, eps=1e-5):
    s = (f32(x) + f32(r)).half()
    inv = torch.rsqrt((f32(s) ** 2).mean() + eps)
    y = (f32(s) * inv * f32(w)).half()
    am = f32(y).abs().max()
    inv_s = torch.tensor(0.0) if am == 0 else torch.tensor(127.0) / am
    return y, (am / 127.0).item(), rni_s8(f32(y) * inv_s).tolist()
def run_v(x, r, w, eps=1e-5):
    xf = f32(x) + f32(r)
    inv = torch.rsqrt((xf ** 2).mean() + eps)
    y = ((xf * inv).half() * w)
    am = f32(y).abs().max()
    sc = torch.maximum(am / 127.0, torch.tensor(torch.finfo(torch.float32).eps))
    return y, sc.item(), rni_s8(f32(y) * (torch.tensor(1.0) / sc)).tolist()

# 1. U vs V int8 flip
x = torch.tensor([-1.3583984375, 2.849609375, 3.9296875, 1.5361328125], dtype=torch.float16)
r = torch.tensor([3.98046875, 1.4365234375, -0.9931640625, 2.619140625], dtype=torch.float16)
w = torch.tensor([1.0986328125, 1.0224609375, 0.9580078125, 0.8818359375], dtype=torch.float16)
_, scu, qu = run_u(x, r, w); _, scv, qv = run_v(x, r, w)
assert qu == [83, 127, 82, 106] and qv == [83, 127, 81, 106] and scu != scv

# 2. Double-division 1-ULP tie flip at absmax/2
y = torch.tensor([-1.029296875, 0.257568359375, -1.9833984375, 0.99169921875], dtype=torch.float16)
am = f32(y).abs().max()
q1 = rni_s8(f32(y) * (torch.tensor(127.0) / am)).tolist()
q2 = rni_s8(f32(y) * (torch.tensor(1.0) / (am / 127.0))).tolist()
assert q1 == [-66, 16, -127, 63] and q2 == [-66, 16, -127, 64]

# 3. Sub-FLT_EPSILON clamp divergence
_, sc0, q0 = run_u(torch.ones(4, dtype=torch.float16), torch.zeros(4, dtype=torch.float16), torch.full((4,), 2.0**-20, dtype=torch.float16))
_, sc1, q1c = run_v(torch.ones(4, dtype=torch.float16), torch.zeros(4, dtype=torch.float16), torch.full((4,), 2.0**-20, dtype=torch.float16))
assert q0 == [127, 127, 127, 127] and q1c == [8, 8, 8, 8] and sc0 < sc1
# 4. Pack subtotal versus sequential FP32 accumulation
acc = torch.tensor(float(4096 ** 2), dtype=torch.float32)
pack = acc + 8
for _ in range(8):
    acc = acc + 1
assert (pack.item(), acc.item()) == (16777224, 16777216)

# 5. Logical-access totals, with and without weight-cache reuse
m, k = 4096, 8192
n = m * k
assert [(a + w) * n + 4*m for a, w in ((15, 2), (13, 2), (15, 4), (7, 2))] == [
    570441728, 503332864, 637550592, 302006272]
assert [a*n + 2*k + 4*m for a in (15, 13, 15, 7)] == [503349248, 436240384, 503349248, 234913792]
print("PASS arithmetic witnesses and logical-access totals")
'
```

The existing T4 commands below exercise FP16 RMSNorm only. A measured INT8 comparison requires implementing the new epilogue and adding matched quantization arms before timing.

```sh
python3 -B -m bench.third_party.vllm_rmsnorm.check smoke --output /tmp/rmsnorm-vllm-sm75-smoke
python3 -B production/bench_roofline.py --device t4 --run --output /tmp/rmsnorm-t4-vendored-run --optional-arm vllm_vendored_sm75
```

---

## 7. Parked Tangents and Uncertainty

- **Parked tangents (not pursued here):**
  1. Wiring `kInt8DynamicTokenSym` into upstream vLLM's `RMSNormQuantFusionPass` (`rms_quant_fusion.py`) and `CutlassInt8ScaledMMLinearKernel`.
  2. Asymmetric per-token INT8 quantization (`azp` / `cutlass_scaled_mm_azp_sm75`, which adds a row-sum reduction and `int32` zero-point offset).
  3. Blockwise FP8 / INT8 (`group_size=64/128`) or SM89 Ada (`L4`) hardware comparisons.
- **Acquisition status & uncertainty:**
  - **Acquired:** Exact pinned vLLM `v0.20.1` (`132765e3560659ff63ebd236203672e991b70e08`) CUDA & Python source proof, archived T4 (`2026-12-06`, `2026-12-07`) and L4 (`2026-12-07`) Nsight Compute and CUDA-event measurements, exact IEEE-754 semantic counterexamples, and a logical access model.
  - **Unmeasured / uncertain:** Exact `ptxas` register count of the INT8-epilogue variant on SM75 (`~50–56` regs/thread is projected; exceeding `64` would drop occupancy from `4` to `3` blocks/SM and alter achieved DRAM efficiency), and actual T4 latency of vLLM's `rms_norm_dynamic_per_token_quant` in `int8` mode (blocked by Colab session cap; no GPU on local host).
