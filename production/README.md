# Same-L4 FP16 production comparator

This is a **preflight-tested harness, not an L4 result**. It leaves the recorded RTX 2070 FP32 protocol and raw artifacts intact. Four contenders run the same in-place FP16 operation: custom two-kernel, custom fused, PyTorch composed, and pinned vLLM 0.20.1 CUDA. Both buffers are outputs. The composed PyTorch baseline includes operator temporaries, so its comparison describes the composed operation, not an isolated kernel. No model weights are used.

## Preview without a GPU

```sh
python3 -B production/compare.py --print-plan
python3 -B -m unittest discover -s tests -v
```

Ten shape/epsilon profiles use real widths from the [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) and [Mistral](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/blob/main/config.json) configs. Token counts 1/16/64 and 256/1024 are decode and prefill proxies, not captured traffic. The [vLLM CUDA kernel](https://github.com/vllm-project/vllm/blob/v0.20.1/csrc/layernorm_kernels.cu) and [wrapper](https://github.com/vllm-project/vllm/blob/v0.20.1/vllm/_custom_ops.py) file blobs are pinned in the plan; the distribution version is enforced at runtime. Record the actual wheel digest alongside the capture when supplying the environment; the package version alone does not authenticate the binary.

The oracle emulates rounding the residual to FP16 before FP64 mean-square and normalization, then rounds the final output to FP16. Each contender must match both outputs in eager mode and after graph replay before timings for its shape. On a contract mismatch, retain the error and stop before reporting a comparison. The protocol uses the same seeded eight-slot input ring for each contender and resets outside each sample. Graph capture occurs outside timing; one graph replay processes the ring once, without repeatedly mutating the same inputs. Timings are randomized by deterministic block and kept separate by mode.

## Run only on an explicitly authorized L4 runtime

Prerequisites: Linux NVIDIA L4, CUDA compiler targeting sm_89, compatible PyTorch/CUDA and vLLM 0.20.1 wheel, compiler and Ninja. The harness does not install anything. Record the chosen wheel and dependency digests and independently validate the platform/driver lock. An official Colab CLI job would require separate approval of the exact source-only payload, runtime, dependency provisioning and compute-unit cap; do not mount Drive, use weights, auto-fallback, or retain the runtime. The current standalone FP32 `prepare_colab.py` is a different protocol and does **not** run this comparison.

After provisioning intentionally, from the source root:

```sh
python3 -B production/compare.py --check-runtime
python3 -B production/compare.py --run --output l4-fp16-run-1.json
```

Before a portfolio performance claim, obtain at least one more separate same-device process capture under matched conditions, preserve raw artifacts and checksums, and report losses/instability. Don't equate twenty sample blocks with twenty independent servers or per-request latency; this is an operator benchmark. Build, CUDA parity, true framework dispatch, and performance are not verified locally.

### Official Colab CLI package

A local self-contained package embeds just `compare.py` and `kernel.cu`, with source SHA-256 and a finite execution wall-time limit. Manifest display verifies both sources and compiles the Python text without invoking torch or an external service:

```sh
python3 -B production/package_colab.py /tmp/rmsnorm-l4-preflight.py --wall-seconds 180
python3 -B /tmp/rmsnorm-l4-preflight.py --manifest
```

A separately approved `colab run --gpu L4 --timeout 210 /tmp/rmsnorm-l4-preflight.py` would check an **already provisioned** stack. It does not install missing vLLM or any dependencies. To build a timing payload, copy the verified exact `torch`, `torch_cuda`, `ninja` and `vllm` versions to the dependency JSON and use `--mode run --dependency-lock <path> --wall-seconds 600`. Subprocess wall time and Colab's idle timeout are separate; neither establishes account quota or cost. Use no `--keep` and approve each external job and any provisioning separately. The complete timing JSON is emitted between `RMSNORM_RESULT_GZIP_BASE64_BEGIN` / `_END` markers with the uncompressed SHA-256; decode, decompress and verify before interpreting it.

After an approved timing job, save its **complete** CLI output and the local timing-package manifest. Do not publish a partial log. Check and summarize the raw receipt locally:

```sh
python3 -B production/validate_colab.py l4-run-1.log \
  --manifest l4-run-1-manifest.json --output l4-run-1-validated.json
```

The validator checks the checksum envelope, exact staged source hashes and version lock, native dispatch schema, reported device/toolchain, 80 output-parity records and 1,600 timing records, and recomputes summaries and paired ratios. This verifies integrity and internal consistency; it does not independently prove a log came from Colab. Keep the CLI capture provenance and obtain another matched process run before performance claims.

For provisioning, consult the [pinned vLLM GPU installation guide](https://docs.vllm.ai/en/v0.20.1/getting_started/installation/gpu/) and [official Colab CLI job documentation](https://github.com/googlecolab/google-colab-cli/blob/main/docs/05_run_command.md). Do not silently replace Colab's PyTorch, use a floating nightly, or claim the package works until preflight passes. A fresh Colab VM may not have the pinned package. Dependency download or installation, source transfer, runtime allocation, and any compute-unit consumption need separately scoped approval. First confirm account entitlement and the displayed L4 unit rate; bound the approved job and cost, and stop if a cap cannot be honored. The script wall limit is not a billing limit and does not cover provisioning.
