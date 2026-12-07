"""Validate the installed fused operator in a pinned pretrained decoder, CPU FP32."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from types import MethodType

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from fused_rmsnorm_cuda import forward

REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
PROMPTS = ("The capital of France is", "A GPU executes many work items")
ATOL, RTOL = 2e-4, 1e-4
GRAD_ATOL, GRAD_RTOL = 1e-5, 5e-3


def fused_decoder(layer, hidden_states, output_attentions=False, **attention):
    residual = hidden_states
    attention_output, scores = layer.self_attn(
        hidden_states=layer.input_layernorm(hidden_states),
        output_attentions=output_attentions, **attention,
    )
    norm = layer.post_attention_layernorm
    width = residual.shape[-1]
    normalized, total = forward(
        attention_output.reshape(-1, width), residual.reshape(-1, width), norm.weight, norm.variance_epsilon,
    )
    updated = total.reshape_as(residual) + layer.mlp(normalized.reshape_as(residual))
    return (updated, scores) if output_attentions else (updated,)


@contextmanager
def fused_layers(model):
    layers = list(model.model.layers)
    original = [layer.forward for layer in layers]
    try:
        for layer in layers:
            layer.forward = MethodType(fused_decoder, layer)
        yield
    finally:
        for layer, method in zip(layers, original, strict=True):
            layer.forward = method


@torch.no_grad()
def inference_rows(model, inputs):
    return [
        (
            model(ids, use_cache=False).logits,
            model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, use_cache=True,
                           max_new_tokens=8, pad_token_id=model.config.eos_token_id),
        )
        for ids in inputs
    ]


def gradients(model, ids):
    model.requires_grad_(False)
    weights = tuple(model.model.layers[i].post_attention_layernorm.weight for i in (0, -1))
    for w in weights:
        w.requires_grad_(True)
    loss = model(ids, labels=ids, use_cache=False).loss
    return loss.detach(), torch.autograd.grad(loss, weights)


def max_abs(a, b):
    return (a-b).abs().max().item()


def main(checkpoint):
    if transformers.__version__ != "4.48.3":
        raise RuntimeError("Expected Transformers 4.48.3 decoder contract")
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.float32, attn_implementation="eager",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    inputs = [tokenizer.encode(prompt, return_tensors="pt") for prompt in PROMPTS]
    baseline = inference_rows(model, inputs)
    baseline_loss, baseline_grad = gradients(model, inputs[0])
    with fused_layers(model):
        candidate = inference_rows(model, inputs)
        candidate_loss, candidate_grad = gradients(model, inputs[0])
    rows = []
    for ids, (a, a_tokens), (b, b_tokens) in zip(inputs, baseline, candidate, strict=True):
        torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(a_tokens, b_tokens, atol=0, rtol=0)
        rows.append({"input_ids": ids.tolist()[0], "generated_ids": a_tokens.tolist()[0][ids.shape[-1]:],
                     "logit_shape": list(a.shape), "max_logit_abs_error": max_abs(a, b)})
    torch.testing.assert_close(baseline_loss, candidate_loss, atol=ATOL, rtol=RTOL)
    for a, b in zip(baseline_grad, candidate_grad, strict=True):
        torch.testing.assert_close(a, b, atol=GRAD_ATOL, rtol=GRAD_RTOL)
    weights = Path(checkpoint) / "model.safetensors"
    with weights.open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps({
        "model": "HuggingFaceTB/SmolLM2-135M", "checkpoint_revision": REVISION, "safetensors_sha256": model_hash,
        "device": "CPU", "dtype": "float32", "torch": torch.__version__, "transformers": transformers.__version__,
        "layers": len(model.model.layers), "scope": "correctness only", "prompts": list(PROMPTS), "compared": rows,
        "logit_atol": ATOL, "logit_rtol": RTOL, "gradient_atol": GRAD_ATOL, "gradient_rtol": GRAD_RTOL,
        "gradient_layers": [0, len(model.model.layers) - 1],
        "baseline_loss": baseline_loss.item(), "candidate_loss": candidate_loss.item(),
        "max_weight_gradient_abs_error": [max_abs(a, b) for a, b in zip(baseline_grad, candidate_grad, strict=True)],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
