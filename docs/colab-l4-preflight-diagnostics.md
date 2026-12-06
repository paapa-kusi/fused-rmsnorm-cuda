# Colab L4 preflight diagnostic handoff

The authorized L4 allocation reached READY and terminated after the comparator's `--check-runtime` exited 2. The retained CLI log has the child exit at line 21 and contains no child `STOP:` diagnostic. That exit code covers device and toolchain refusals as well as exceptions such as failed Torch imports or failed version queries. The specific L4 blocker is unknown. Benchmark timing and receipt creation did not run.

The diagnostic wrapper is a separate Python file. It checks the original L4 ZIP against its pinned SHA-256, extracts it to a private temporary directory, and invokes the original `--check-runtime` unchanged. On failure it emits one JSON object with phase, child exit, an allowlisted reason, GPU model, compute capability, driver, and Torch and toolchain availability where observable. Raw process output, paths, environment values and device UUIDs are excluded. If an error does not match a known guard, the reason is `unclassified_preflight_failure`. The secondary inventory probes availability and cannot prove extension compilation or parity.

Use only within a separately authorized allocation. Invoke the wrapper directly or have the caller publish its JSON stdout even when the process exits nonzero.

```bash
python3 -B colab_l4_preflight.py --bundle colab-native-fp16-l4.zip
```

- Wrapper SHA-256 is `f2673cf027660cb52d08c1577fdb2f3c289b07dc1929bce9d5b6417c2f9fe7f1`.
- Original L4 ZIP SHA-256 is `e848aa6e4d76eb1ca3fa8ab1a66663d4eb5bee2580961bcfe22d9e1871f16ab4`.

Local verification launched a simulated child that exited 2 with a missing-nvcc error. The wrapper returned exit 2 and `nvcc_missing` with fixture GPU facts, and suppressed deliberately seeded private text from both child streams. With the exact original ZIP on macOS it returned exit 2 and `os_mismatch` through the real command path. These checks exercise the diagnostics only. The CUDA benchmark triage skill drove the split between guard failure and measurement. The independent-review skill drove the raw-output suppression, bundle integrity, and diff checks.

No allocation, transfer, installation, or GPU measurement occurred while preparing this wrapper.
