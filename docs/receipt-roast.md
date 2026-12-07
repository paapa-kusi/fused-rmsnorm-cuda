# Staff review of Kernel Lab

This historical review compares local development revisions `128a96b051c9120701e8f68ec3833ace56807e61` and `d0c9dfb230c14958391ab1d30ab8fa7e573472fe`. The revisions and original CPU timing harness are held in the separate local archive.

| Rank | What would fail review | Disposition |
| --- | --- | --- |
| 1 | The earlier README led with a launch-count slogan. The same shape wins eager and loses under replay. [The CUDA timing loop](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production/compare_sm75.py#L828) reports operator latency. The failed L4 preflight leaves PyTorch and model-level outcomes open. | Put the reversal, comparator, failed gates and scope at the top. A real matched run and separate model experiment need an authorized ready GPU. |
| 2 | [Receipt validation](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production/compare_sm75.py#L239) accepted JSON booleans as timing or parity values and float aliases for integer coordinates. A resealed null plan crashed the verification CLI with exit 1 and a traceback. A checksum simply seals the supplied fields. | Require numeric timing/parity types and integral coordinates, reject malformed plans, and fail closed at the CLI. The independent audit also surfaced mutable arithmetic, empty source digest maps and invalid sequence fields. The v2 verifier now binds arithmetic, digest structure and capture order. Keep offline origin unverified. |
| 3 | [Receipt matrix validation](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production/compare_sm75.py#L239) rebuilt the same six seeded launch orders for every round and stored a hash-set key per sample. The [writer](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production/compare_sm75.py#L703) also paid for indentation on raw timing rows. | Build one schedule per case/mode, use one byte per required slot, and serialize compact JSON. Coverage, original order within each round, both modes, graph probe requirements, and every raw row are preserved. |
| 4 | [The FP16 timing ring](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production/compare_sm75.py#L751) and CPU oracle coexist across shapes. Sharing slots or reducing batch size could save memory and also change addresses, cache behavior, timing resolution, or clock exposure. | Defer resident GPU memory tuning. Establish baseline memory and event distributions on the physical device before changing the contract. |
| 5 | [The diagnostic wrapper](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production/colab_l4_preflight.py#L105) can return unavailable after a bounded inventory attempt. [The FP32 capture provenance](sm75-replay-decision.md#L10) cannot recover the exact retained runner seed substitution. | Keep both limits visible. A new, structured runtime receipt and exact invoked capture are the acceptance artifacts. Preserve existing audit files. |

## Before and after

Synthetic fixture only. Both revisions read the identical 720-row Python object, recomputed the same latency summaries and paired ratios, and wrote JSON that decoded to the same object. Wall-clock medians are 31 blocks of 30 calls per revision, with seeded within-block order. Memory is peak additional Python allocation under tracemalloc after garbage collection. Disk is logical receipt bytes and excludes filesystem allocation overhead.

| Metric | Before | After |
| --- | ---: | ---: |
| Timing-row validation, median µs | 2720.8918 | 796.9847 |
| Full in-memory verification, median µs | 6289.4768 | 4360.4219 |
| Timing-row validation, peak traced bytes | 154112 | 9191 |
| Full verification, peak traced bytes | 983005 | 983005 |
| Serialized receipt bytes | 154743 | 97567 |
| Comparator LOC | 972 | 1006 |
| Project source and test LOC outside evidence | 5261 | 5336 |
| Unit tests | 112 | 116 |

LOC counts physical lines in tracked `.py`, `.js`, `.cu`, `.cpp` and `.hpp` files outside evidence. Source and test bytes went from 264198 to 268046. The raw CPU samples and harness remain in the local archive. The initial regression tests first failed on six assertions and the independent-review follow-up reproduced three more. The C++ CPU smoke check and Node showcase interaction check also passed. Results are local to the measured Mac, Python build and fixture. Test counts measure exercise of the implementation. Bug prevalence and satisfaction have no measured denominator.

## Physical and experimental limits

For the FP32 operation, even an ideal implementation must process both inputs and write two outputs. Counting one read of each weight per width, the logical floor is `16 × rows × width + 4 × width` bytes at the program interface. The existing split/fused logical-traffic model is 28/24, or about 1.17× at equal effective bandwidth if those transfers dominate. Launch and on-chip costs can move observed latency in either direction. This model supplies no measured DRAM throughput or universal speedup ceiling. In a model with operator fraction `f`, eliminating this operator entirely would bound speedup at `1 / (1 − f)`. A 100× model gain from the operator alone requires it to account for at least 99% of baseline time. That fraction remains unmeasured. [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#bandwidth)

The fixed output buffers and audited receipt fields put floors under memory and byte counts. The scope retains every experiment and audit record, so cutting 99% of disk or 50% of code is unsupported. The actual code grew to cover the invalid inputs. The next GPU acceptance test is a paired split/fused/PyTorch receipt with matching input hashes, both-buffer graph replay readback, and an independent raw-row recomputation. Run repetition and profiling separately from collection. Random interleaving limits order effects and process-level repetition addresses a different source of variability. [Google Benchmark random interleaving](https://github.com/google/benchmark/blob/main/docs/random_interleaving.md) · [Kalibera and Jones](https://doi.org/10.1145/2491894.2464160)

The historical Colab bundle hashes identify the original artifacts. Record checksums for newly generated bundles. [Colab bundle provenance](colab-native-fp16.md)
