# Fusion crossover

**Idea.** Predict when one fused residual-add/RMSNorm launch beats two split launches from launch mode, the saved logical intermediate read, and the fraction of SMs the normalization grid can reach.

**Closest result and gap.** The archived RTX 2070 graph row gate failed at 24×3072, where split was 10.2% slower than fused. The record leaves open whether using width and block coverage reduces selection regret. [Primary result and protocol](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/0db00ec81e6002cf3e147d157710a9ae5e9f820d/FINDINGS.md)

**Falsifiable result.** The candidate passed only if the calibrated model brought every held-out graph process/shape to within 3% of the better constant policy and reduced worst-cell regret versus the existing row gate. Score archived within-pair ratios with no holdout refit. Report median gains as well, including against the original 1.02× median gate.

This is retrospective. The published 24×3072 failure motivated the width feature. The author reported writing the analysis choices before the replay. This sequence has no independent timestamp. Research procedure follows the [pinned research-depth skill](https://raw.githubusercontent.com/vtrivedy/skills/0bfbf8cbc5f4f3d91c00c9a6d037879c20c8265b/skills/research-depth/SKILL.md).

## Model and membership

Let B = storage bytes × rows × width and U = max(0, 1 − rows/36). The RTX 2070 reference is 36 SMs. U estimates the fraction unreachable by a one-block-per-row normalization grid in the underfilled regime. Both paths normalize with such a grid, while split uses a separate flat add grid. The fused first pass reads input and residual and writes the sum while accumulating squares. Split writes the same sum but loads it again to accumulate squares. Both reread the sum for output. B counts the eliminated source-level read. Effective traffic can differ due to caching, instruction generation and alignment. See [native FP32 kernel](../../src/rmsnorm.cu) and [extension kernel](../../production/kernel.cu).

Predict split minus fused time as L(mode) + kB − pU, and choose fused at zero or above. Set graph L to zero as a modeling assumption. Estimate k from the graph delta at 128×4096 divided by B, then solve p from the graph delta at 1×4096. Estimate eager L from the eager-minus-graph delta at 1×4096. Each delta is the median of three process-level medians of paired differences in µs. k and p absorb other differences and have no independent bandwidth or occupancy interpretation.

Calibration runs 2027–2029 contain shapes 1×4096, 7×4097, 16×4096 and 128×4096 in both modes. The two middle shapes are calibration-cohort checks without influence on the fit. Holdout processes 2141–2143 contain 3×3072, 12×4097, 24×3072, 48×4097, 64×2048 and 96×3072 in both modes. Every process/shape/mode has 12 pairs of 80-call batches. The script reuses the checked-in fingerprint and pairing verifier. Controls are always split, always fused and the published gate (split for graph rows <32, fused otherwise).

Transfer reuses coefficients and the fixed reference of 36 for both GPUs to test the portability of this exact selector. Only original custom split and original custom fused in each December 7 FP16 capture are paired. The same extension arms produce a storage-rounded residual and normalized output under the capture's parity protocol. This changes dtype, implementation and stack from the RTX NVRTC capture. Compare the matched arms within each GPU as a separate transfer test. The RTX traces alternate 80-call batches. The T4 and L4 comparisons match methods within randomized six-arm rounds, with one call or replay per event sample. Reset and cache eviction occur outside the timed interval. Both FP16 captures contain rows 1, 16, 128, 1024 and 4096 crossed with widths 4096 and 8192 in both modes, 120 pairs per cell, one process each. [T4 receipt](../../evidence/tesla-t4-colab-2026-12-07/README.md) · [L4 receipt](../../evidence/nvidia-l4-colab-2026-12-07/README.md)

## Results

The rule reproduced the row gate in all **100 process/shape/mode cells** across the four cohorts. The archive has no shape in the decision region where the width term changes the row gate, so the replay cannot rank the policies relative to each other. On RTX graph replay it failed the 3% criterion and the original median criterion. At 24×3072, split cost 9.92–10.25% more across the three processes. The selector predicts −0.107 µs there. Its analytical decision boundary at 24 rows is about 4,070 columns, so 3,072 falls on the split side. At 12×4097, split really was faster in all three processes, with split/fused ratios of 0.916–0.922. The calibration shapes leave the change of sign between 16 and 128 rows poorly constrained.

The fitted coefficients were k = 1.1200e−6 µs/byte, p = 1.3128 µs and eager L = 13.6810 µs. For each process/shape/mode, take the median of the per-pair baseline/selected ratios in each direction. The table gives medians across those groups and the maximum across groups of the reciprocal ratios minus one. Each row compares policies within one cohort and mode.

| Capture and mode | Groups | Split/model | Fused/model | Worst model or row gate | Worst always split | Worst always fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX calibration eager | 12 | 1.8895 | 1.0000 | 0.00% | 110.69% | 0.00% |
| RTX calibration graph | 12 | 1.0000 | 1.0757 | 0.00% | 7.35% | 15.58% |
| RTX holdout eager | 18 | 1.8581 | 1.0000 | 0.00% | 116.88% | 0.00% |
| RTX holdout graph | 18 | 1.0631 | 1.0000 | 10.25% | 35.01% | 9.12% |
| T4 FP16 eager | 10 | 0.9679 | 1.0000 | 23.80% | 13.47% | 23.80% |
| T4 FP16 graph | 10 | 1.0000 | 1.0000 | 7.00% | 13.49% | 34.56% |
| L4 FP16 eager | 10 | 1.0915 | 1.0000 | 11.90% | 23.50% | 11.90% |
| L4 FP16 graph | 10 | 1.0000 | 1.0000 | 12.16% | 23.65% | 17.65% |

The transferred eager model picked fused at 1×8192 on T4. Split won 112 of 120 paired rounds and the fused selection cost 23.80% at that cell by the reported regret measure. The calibration launch term therefore failed to transfer to this extension stack. The graph transfer test supplies another failure regime. At full grid coverage, the graph model must choose fused for any positive B because k is positive and U is zero. But split beat fused at 4096×8192 on T4 and at 1024×8192 on L4 by the paired regret measure above. Changing the underfill penalty alone cannot correct those full-coverage graph decisions. The original fused and split FP16 arms use the same scalar storage rounding. Timing alone cannot identify whether the reversals come from cache behavior, achieved bandwidth, or other differences between the kernels. T4 and L4 each contribute one timing process, so the shape groups give descriptive comparisons without establishing process-to-process repeatability.

## Reproduction and next test

Local HEAD and the local origin/main ref both resolved to `0db00ec81e6002cf3e147d157710a9ae5e9f820d`. The analysis used checked-in timing receipts only. No new hardware capture was acquired. From the repository root, run:

```sh
python3 -B docs/research/prototypes/crossover-replay.py
python3 -B -m unittest discover -s tests -q
bash .github/ci/check-evidence.sh
```

The first command is the peer falsification command. It prints coefficients, counts, both baseline comparisons and the worst process/shape for each policy. The CPU suite ran 80 tests with five skips, and the evidence check exited successfully. Archived event replays estimate the selected arm's latency. They do not measure decision overhead.

Parked: packed and shuffle variants, framework arms, BF16 and model throughput. On an approved future runtime, use fresh graph processes at 24 rows on both sides of the predicted boundary, with a parity-checked fixed-buffer split/fused pair and cache/DRAM counters on both arms. This probes the width term while holding the block grid fixed.
