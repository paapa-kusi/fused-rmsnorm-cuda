"""PyTorch entry points for functional training and separately loaded FP16 inference."""

import hashlib
import math
from pathlib import Path
from threading import Lock
from typing import NamedTuple

import torch
from torch.nn.functional import linear


_TRAINING = torch.library.Library("rmsnorm_training", "DEF")
_TRAINING.define("forward(Tensor x, Tensor residual, Tensor weight, float epsilon) -> (Tensor, Tensor, Tensor)")
_TRAINING.define("backward(Tensor residual, Tensor inverse, Tensor weight, Tensor? dy, Tensor? dr_out)"
                 " -> (Tensor, Tensor, Tensor)")
_INFERENCE = torch.library.Library("rmsnorm_inference", "DEF")
_INFERENCE.define("forward_(Tensor(a!) x, Tensor(b!) residual, Tensor weight, float epsilon, bool fused=True) -> ()")

_BUILD_LOCK = Lock()
_cuda_training_loaded = False
_cuda_inference_extension = None


def _validate_forward(x, residual, weight, epsilon):
    if x.dtype not in (torch.float32, torch.float64):
        raise RuntimeError("training requires float32 or float64")
    if residual.dtype != x.dtype or weight.dtype != x.dtype:
        raise RuntimeError("expected all inputs to have the same dtype")
    if residual.device != x.device or weight.device != x.device:
        raise RuntimeError("expected one common device")
    if (x.ndim != 2 or residual.shape != x.shape or weight.ndim != 1 or weight.shape[0] != x.shape[1]
            or not 0 < x.numel() <= 2**31 - 1 - 256):
        raise RuntimeError("expected compatible nonempty tensors within the index limit")
    if not all(tensor.is_contiguous() for tensor in (x, residual, weight)):
        raise RuntimeError("expected contiguous tensors")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise RuntimeError("invalid epsilon")
    if x.dtype == torch.float32 and not 2**-150 < epsilon <= torch.finfo(x.dtype).max:
        raise RuntimeError("invalid epsilon")


def _cpu_forward(x, residual, weight, epsilon):
    _validate_forward(x, residual, weight, epsilon)
    result = x + residual
    inverse = (result.square().mean(dim=1, keepdim=True) + epsilon).rsqrt()
    return result * inverse * weight, result, inverse


def _cpu_backward(residual, inverse, weight, dy, dr_out):
    ds = torch.zeros_like(residual)
    dweight = torch.zeros_like(weight)
    if dy is not None:
        normalized = residual * inverse
        weighted = dy * weight
        ds = inverse * (weighted - normalized * (normalized * weighted).mean(dim=1, keepdim=True))
        dweight = (dy * normalized).sum(dim=0)
    if dr_out is not None:
        ds = ds + dr_out
    return ds, ds.clone(), dweight


_TRAINING.impl("forward", _cpu_forward, "CPU")
_TRAINING.impl("backward", _cpu_backward, "CPU")


def _setup_context(ctx, inputs, output):
    _, _, weight, _ = inputs
    _, residual, inverse = output
    ctx.save_for_backward(residual, inverse, weight)
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        ctx.mark_non_differentiable(inverse)
    else:
        ctx.mark_non_differentiable(residual, inverse)
    ctx.set_materialize_grads(False)


def _backward(ctx, dy, dr_out, _d_inverse):
    if torch.is_grad_enabled():
        raise RuntimeError("RMSNorm training supports first-order gradients only")
    if dy is None:
        return dr_out, dr_out, None, None
    dx, dr, dweight = torch.ops.rmsnorm_training.backward(*ctx.saved_tensors, dy, dr_out)
    return dx, dr, dweight, None


torch.library.register_autograd("rmsnorm_training::forward", _backward, setup_context=_setup_context)


def forward(x, residual, weight, epsilon):
    """Return normalized activations and the residual sum, with first-order autograd.

    Use contiguous float32 or float64 matrices and a matching channel weight vector on one device.
    CPU implements the reference. CUDA requires load_cuda_training before eager use or graph capture.
    CUDA graphs use static shape/device/storage during replay. Inputs are read-only in both modes.
    """
    normalized, result, _inverse = torch.ops.rmsnorm_training.forward(x, residual, weight, epsilon)
    return normalized, result


def _load_extension(filename, build_directory, *, is_python_module):
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name(filename)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    return load(name=f"rmsnorm_{source.stem}_{digest}", sources=[str(source)], extra_cuda_cflags=["-O3"],
                build_directory=build_directory, is_python_module=is_python_module)


def load_cuda_training(build_directory=None):
    """Build and register CUDA training on an already provisioned PyTorch/CUDA system."""
    global _cuda_training_loaded
    with _BUILD_LOCK:
        if not _cuda_training_loaded:
            _load_extension("kernel_training.cu", build_directory, is_python_module=False)
            _cuda_training_loaded = True


def _inference_cuda(x, residual, weight, epsilon, fused=True):
    if any(tensor.requires_grad for tensor in (x, residual, weight)):
        raise RuntimeError("the mutating FP16 operator is inference-only")
    if _cuda_inference_extension is None:
        raise RuntimeError("load_cuda_inference must be called before CUDA inference")
    tensors = (x, residual, weight)
    if any(t.device != x.device for t in tensors):
        raise RuntimeError("expected one common CUDA device")
    if not all(t.is_contiguous() for t in tensors):
        raise RuntimeError("expected contiguous tensors")
    # DLPack can give overlapping buffers independent PyTorch storage identities.
    spans = sorted((t.data_ptr(), t.numel() * t.element_size()) for t in tensors)
    for (start, size), (next_start, _) in zip(spans, spans[1:]):
        if start + size > next_start:
            raise RuntimeError("expected nonoverlapping CUDA address spans")
    _cuda_inference_extension.run(x, residual, weight, epsilon, fused)
    # The retained extension writes through native pointers, outside PyTorch's mutation tracking.
    torch.autograd.graph.increment_version((x, residual))


_INFERENCE.impl("forward_", _inference_cuda, "CUDA")


def load_cuda_inference(build_directory=None):
    """Build the original in-place FP16 inference extension before eager use or graph capture."""
    global _cuda_inference_extension
    with _BUILD_LOCK:
        if _cuda_inference_extension is None:
            _cuda_inference_extension = _load_extension("kernel.cu", build_directory, is_python_module=True)


@torch.no_grad()
def inference_(x, residual, weight, epsilon, fused=True):
    """Write normalized FP16 values to x and the FP16 residual sum to residual.

    Graph replay uses the same buffers. Reset x and residual outside the captured operation
    before each replay when comparing against a fixed input.
    """
    torch.ops.rmsnorm_inference.forward_(x, residual, weight, epsilon, fused)


class DecodeOutput(NamedTuple):
    normalized: torch.Tensor
    residual: torch.Tensor
    projected: torch.Tensor


@torch.no_grad()
def decode_layer_pair(x, residual, weight, projection, epsilon, *, forward_inplace=inference_):
    """Return composed and candidate outputs for one FP16 residual-RMSNorm and linear layer."""
    if any(tensor.dtype != torch.float16 for tensor in (x, residual, weight, projection)):
        raise RuntimeError("decode comparison requires FP16 inputs and weights")
    composed_residual = (x.float() + residual.float()).half()
    values = composed_residual.float()
    inverse = (values.square().mean(dim=1, keepdim=True) + epsilon).rsqrt()
    composed_y = (values * inverse * weight.float()).half()
    candidate_y, candidate_residual = x.clone(), residual.clone()
    forward_inplace(candidate_y, candidate_residual, weight, epsilon)
    return (DecodeOutput(composed_y, composed_residual, linear(composed_y, projection)),
            DecodeOutput(candidate_y, candidate_residual, linear(candidate_y, projection)))
