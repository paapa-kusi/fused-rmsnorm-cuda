"""FP16 inference and synthetic decoder helpers for the benchmarks."""

from pathlib import Path
from threading import Lock
from typing import NamedTuple

import torch
from torch.nn.functional import linear

from fused_rmsnorm_cuda import _load_extension, forward as forward, load_cuda_training as load_cuda_training

_INFERENCE = torch.library.Library("rmsnorm_inference", "DEF")
_INFERENCE.define("forward_(Tensor(a!) x, Tensor(b!) residual, Tensor weight, float epsilon, bool fused=True) -> ()")

_BUILD_LOCK = Lock()
_cuda_inference_extension = None


def _validate_address_spans(tensors):
    # DLPack can give overlapping buffers independent PyTorch storage identities.
    spans = sorted((t.data_ptr(), t.numel() * t.element_size()) for t in tensors)
    for (start, size), (next_start, _) in zip(spans, spans[1:]):
        if start + size > next_start:
            raise RuntimeError("expected nonoverlapping CUDA address spans")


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
    _validate_address_spans(tensors)
    _cuda_inference_extension.run(x, residual, weight, epsilon, fused)
    # The retained extension writes through native pointers, outside PyTorch's mutation tracking.
    torch.autograd.graph.increment_version((x, residual))


_INFERENCE.impl("forward_", _inference_cuda, "CUDA")


def load_cuda_inference(build_directory=None):
    """Build the original in-place FP16 inference extension before eager use or graph capture."""
    global _cuda_inference_extension
    with _BUILD_LOCK:
        if _cuda_inference_extension is None:
            _cuda_inference_extension = _load_extension(Path(__file__).with_name("kernel.cu"), build_directory, is_python_module=True)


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
