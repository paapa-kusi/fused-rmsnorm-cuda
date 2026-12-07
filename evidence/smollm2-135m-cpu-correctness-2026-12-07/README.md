# SmolLM2 decoder correctness with the installed wheel

This CPU FP32 check used the public pretrained [SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2), PyTorch 2.5.1 and Transformers 4.48.3. The installed package source matches repository revision `b39337ebe30f7bfb0ffd5f23c3080f9bdc85afd3`. The check used one model instance and replaced the attention residual add and subsequent RMSNorm in all 30 decoder layers. The same attention, MLP, weights, inputs and greedy decoding settings were used for both paths.

Two prompts matched all prefill logits exactly and all 16 greedy token IDs, with KV caching enabled during generation. The same teacher-forced loss matched exactly on one prompt. Weight gradients of the first and last post-attention RMSNorm passed the preset tolerances, with maximum absolute errors of `6.91414e-6` and zero. [Receipt](receipt.json) · [Probe](probe.py)

This receipt covers CPU correctness for two prompts and two selected gradients. The adapter is pinned to this Transformers decoder contract. CUDA model throughput, other checkpoints and mixed-precision training remain unmeasured.

## Reproduce

Use Python 3.13 with CPU PyTorch 2.5.1 available. From the checked-out repository root, install the wheel source and the probe's pinned dependencies into a fresh environment. Download only the pinned safetensors, configuration and tokenizer files, then validate their digests before loading them.

```sh
python -m pip install . 'transformers==4.48.3' 'tokenizers==0.21.4' 'safetensors==0.6.2'
evidence_dir="$PWD/evidence/smollm2-135m-cpu-correctness-2026-12-07"
checkpoint="$(mktemp -d)"
base=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2
for name in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
    curl -fsSL "$base/$name" -o "$checkpoint/$name" || exit 1
done
(cd "$checkpoint" && shasum -a 256 -c "$evidence_dir/CHECKPOINT_SHA256SUMS") || exit 1
python -I "$evidence_dir/probe.py" "$checkpoint"
```
