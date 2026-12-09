# Research round finding

## Headline candidate

The analytic launch, traffic and grid-coverage selector made the same decisions as the existing row threshold in all 100 archived process/shape/mode cells. It inherited the original RTX 2070 holdout failure. At FP32 24×3072 under CUDA Graph replay, it selected split and lost all 36 paired batches to fused, with up to 10.25% higher paired-median latency in an individual capture. Transfer also failed when the normalization grid fully covered the GPU. At FP16 4096×8192 on T4 and 1024×8192 on L4, the selected fused arm lost all 120 graph rounds in each capture to split, with 7.00% and 12.16% paired-median regrets. The evidence rules out deploying this selector on the observed workloads. There was no archived case where the width term changed its decision relative to the row threshold, so that term still needs a discriminating experiment. [Replay and peer defense](fusion-crossover.md)

**Résumé bullet.** Falsified a portable CUDA fusion selector across RTX 2070, T4 and L4 by replaying 100 archived process/shape/mode cells, finding 12.16% higher paired-median latency than split for FP16 1024×8192 CUDA Graph replay on L4.

Keep the README performance headline. The new finding is strongest as a dispatch limitation and an interview example of rejecting an optimization on real evidence. The replay measures the selected arms from prior runs. It does not measure selector execution overhead.
