"""Functional residual add and RMSNorm with first-order PyTorch autograd."""

import enum
import hashlib
import math
import os
from pathlib import Path
from threading import Lock

import torch

__all__ = ("forward", "load_cuda_training")

_BUILD_LOCK = Lock()
_cuda_training_loaded = False

_TRAINING = torch.library.Library("rmsnorm_training", "DEF")
_TRAINING.define("forward(Tensor x, Tensor residual, Tensor weight, float epsilon) -> (Tensor, Tensor, Tensor)")
_TRAINING.define("backward(Tensor residual, Tensor inverse, Tensor weight, Tensor? dy, Tensor? dr_out)"
                 " -> (Tensor, Tensor, Tensor)")
# Benchmark-only candidate: same contract as backward, never used by autograd before measured acceptance.
_TRAINING.define("backward_fused(Tensor residual, Tensor inverse, Tensor weight, Tensor? dy, Tensor? dr_out)"
                 " -> (Tensor, Tensor, Tensor)")
_TRAINING.define("backward_fused_eligible(Tensor residual, Tensor weight, Tensor? dy, Tensor? dr_out) -> bool")


class BackwardKernel(enum.Enum):
    """Benchmark-only selector between the default backward op and the fused candidate.

    CUDA backward_fused runs the fused kernel only where backward_fused_eligible is true and
    otherwise calls the unchanged legacy kernels. CPU always runs the reference.
    """

    LEGACY = "backward"
    FUSED_CANDIDATE = "backward_fused"

    @property
    def op(self):
        return getattr(torch.ops.rmsnorm_training, self.value)


def _validate_layout(x, residual, weight):
    if (x.ndim != 2 or residual.shape != x.shape or weight.ndim != 1 or weight.shape[0] != x.shape[1]
            or not 0 < x.numel() <= 2**31 - 1 - 256):
        raise RuntimeError("expected compatible nonempty tensors within the index limit")
    if not all(tensor.is_contiguous() for tensor in (x, residual, weight)):
        raise RuntimeError("expected contiguous tensors")


def _validate_forward(x, residual, weight, epsilon):
    if x.dtype not in (torch.float32, torch.float64):
        raise RuntimeError("training requires float32 or float64")
    if residual.dtype != x.dtype or weight.dtype != x.dtype:
        raise RuntimeError("expected all inputs to have the same dtype")
    if residual.device != x.device or weight.device != x.device:
        raise RuntimeError("expected one common device")
    _validate_layout(x, residual, weight)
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
_TRAINING.impl("backward_fused", _cpu_backward, "CPU")
_TRAINING.impl("backward_fused_eligible", lambda *_: False, "CPU")


@torch.library.register_fake("rmsnorm_training::forward")
def _fake_forward(x, residual, weight, epsilon):
    _validate_forward(x, residual, weight, epsilon)
    return torch.empty_like(x), torch.empty_like(residual), x.new_empty((x.shape[0], 1))


@torch.library.register_fake("rmsnorm_training::backward")
@torch.library.register_fake("rmsnorm_training::backward_fused")
def _fake_backward(residual, inverse, weight, dy, dr_out):
    return torch.empty_like(residual), torch.empty_like(residual), torch.empty_like(weight)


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


def forward(x, residual, weight, epsilon=1e-5):
    """Return normalized activations and the residual sum, with first-order autograd.

    Use contiguous float32 or float64 matrices and a matching channel weight vector on one device.
    CPU implements the reference. CUDA requires load_cuda_training before eager use or graph capture.
    CUDA graphs use static shape/device/storage during replay. Inputs are read-only in both modes.
    """
    if x.is_cuda and not _cuda_training_loaded:
        raise RuntimeError("Call load_cuda_training() before using CUDA inputs")
    normalized, result, _inverse = torch.ops.rmsnorm_training.forward(x, residual, weight, epsilon)
    return normalized, result


def _require_cuda_build():
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("CUDA training requires CUDA-enabled PyTorch and a visible NVIDIA GPU")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Call load_cuda_training() before starting CUDA Graph capture")
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available

    nvcc = "nvcc.exe" if os.name == "nt" else "nvcc"
    if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin" / nvcc).is_file():
        raise RuntimeError("CUDA training requires a matching CUDA toolkit with nvcc")
    if not is_ninja_available():
        raise RuntimeError("CUDA training requires Ninja on PATH")


def _load_extension(source, build_directory, *, is_python_module):
    from torch.utils.cpp_extension import load

    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    return load(name=f"rmsnorm_{source.stem}_{digest}", sources=[str(source)], extra_cuda_cflags=["-O3"],
                build_directory=build_directory, is_python_module=is_python_module)


def load_cuda_training(build_directory=None):
    """Build and register CUDA training once in the current process."""
    global _cuda_training_loaded
    with _BUILD_LOCK:
        if _cuda_training_loaded:
            return
        _require_cuda_build()
        _load_extension(Path(__file__).with_name("kernel_training.cu"), build_directory, is_python_module=False)
        _cuda_training_loaded = True
