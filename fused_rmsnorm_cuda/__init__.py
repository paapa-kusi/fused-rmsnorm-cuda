"""Fused residual-add + RMSNorm for PyTorch: FP32 / FP16 / BF16 CUDA kernels with autograd.

    import fused_rmsnorm_cuda as frn
    frn.patch_rms_norm(model)                      # Llama-3 / Qwen2.5 / SmolLM2 from Hugging Face
    y, s = frn.add_rms_norm(x, residual, weight)   # y = rmsnorm(x + residual) * weight, s = x + residual
    y = frn.rms_norm(x, weight)

Rounding follows Hugging Face / vLLM: s = round(x + residual), inverse RMS in FP32, y = round(w * round(s * inv)).
The CUDA extension compiles on first CUDA use (needs nvcc and Ninja) and must exist before CUDA Graph capture:
run one eager call or `frn.load_cuda()` first. CPU and FP64 use the same math in plain PyTorch / the scalar kernel.
"""

import hashlib
import inspect
import math
import os
from pathlib import Path
from threading import Lock
from types import MethodType

import torch

__all__ = ("add_rms_norm", "add_rms_norm_", "rms_norm", "patch_rms_norm", "load_cuda")

_LIB = torch.library.Library("fused_rmsnorm", "DEF")
_LIB.define("add_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)")
_LIB.define("rms_norm(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)")
_LIB.define("add_rms_norm_(Tensor(a!) x, Tensor(b!) residual, Tensor weight, float eps) -> ()")
_LIB.define("backward(Tensor s, Tensor inv, Tensor weight, Tensor dy, Tensor? dr, bool need_gamma)"
            " -> (Tensor, Tensor)")

_ext = None
_lock = Lock()


def load_cuda(build_directory=None):
    """Compile (once) and load the CUDA extension. Call before CUDA Graph capture."""
    global _ext
    with _lock:
        if _ext is not None:
            return _ext
        if not torch.version.cuda or not torch.cuda.is_available():
            raise RuntimeError("CUDA requires a CUDA-enabled PyTorch and a visible NVIDIA GPU")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Run one eager CUDA call (or load_cuda()) before starting CUDA Graph capture")
        from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

        nvcc = "nvcc.exe" if os.name == "nt" else "nvcc"
        if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin" / nvcc).is_file():
            raise RuntimeError("CUDA support needs a matching CUDA toolkit with nvcc")
        if not is_ninja_available():
            raise RuntimeError("CUDA support needs Ninja on PATH")
        source = Path(__file__).with_name("kernels.cu")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        _ext = load(name=f"fused_rmsnorm_{digest}", sources=[str(source)], extra_cuda_cflags=["-O3", "-lineinfo"],
                    build_directory=build_directory)
        return _ext


def _acc(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def _check(x, weight, eps, residual=None):
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        raise RuntimeError("supported dtypes: float32, float16, bfloat16, float64")
    if weight.dtype != x.dtype or (residual is not None and (residual.dtype != x.dtype or residual.shape != x.shape)):
        raise RuntimeError("expected x, residual and weight to share one dtype and x/residual one shape")
    if x.ndim != 2 or weight.shape != (x.shape[1],) or x.numel() == 0:
        raise RuntimeError("expected a nonempty 2-D x and a matching 1-D weight")
    if not (math.isfinite(eps) and eps > 0):
        raise RuntimeError("invalid epsilon")


# ------------------------------------------------------------------ reference implementation (CPU, any dtype)
def _norm_math(s, weight, eps):
    acc = _acc(s.dtype)
    inv = (s.to(acc).square().mean(dim=1) + eps).rsqrt()
    n = (s.to(acc) * inv[:, None]).to(s.dtype)
    return (n.to(acc) * weight.to(acc)).to(s.dtype), inv


def _cpu_add_rms_norm(x, residual, weight, eps):
    _check(x, weight, eps, residual)
    s = x + residual
    y, inv = _norm_math(s, weight, eps)
    return y, s, inv


def _cpu_rms_norm(x, weight, eps):
    _check(x, weight, eps)
    return _norm_math(x, weight, eps)


def _cpu_backward(s, inv, weight, dy, dr, need_gamma):
    acc = _acc(s.dtype)
    n = s.to(acc) * inv[:, None]
    wdy = dy.to(acc) * weight.to(acc)
    ds = inv[:, None] * (wdy - n * (n * wdy).mean(dim=1, keepdim=True))
    if dr is not None:
        ds = ds + dr.to(acc)
    dgamma = (dy.to(acc) * n).sum(dim=0).to(s.dtype) if need_gamma else s.new_empty(0)
    return ds.to(s.dtype), dgamma


def _cpu_add_rms_norm_(x, residual, weight, eps):
    spans = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in (x, residual, weight))
    if not (x.is_contiguous() and residual.is_contiguous()) or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise RuntimeError("add_rms_norm_ needs contiguous, non-overlapping x, residual and weight")
    y, s, _ = _cpu_add_rms_norm(x, residual, weight, eps)
    x.copy_(y)
    residual.copy_(s)


_LIB.impl("add_rms_norm", _cpu_add_rms_norm, "CPU")
_LIB.impl("add_rms_norm_", _cpu_add_rms_norm_, "CPU")
_LIB.impl("rms_norm", _cpu_rms_norm, "CPU")
_LIB.impl("backward", _cpu_backward, "CPU")


# ------------------------------------------------------------------ CUDA dispatch
def _cuda_add_rms_norm(x, residual, weight, eps):
    return load_cuda().add_rms_norm_fwd(x, residual, weight, eps)


def _cuda_rms_norm(x, weight, eps):
    return load_cuda().rms_norm_fwd(x, weight, eps)


def _cuda_backward(s, inv, weight, dy, dr, need_gamma):
    return load_cuda().rms_norm_bwd(s, inv, weight, dy, dr, need_gamma)


def _cuda_add_rms_norm_(x, residual, weight, eps):
    load_cuda().add_rms_norm_inplace(x, residual, weight, eps)


_LIB.impl("add_rms_norm", _cuda_add_rms_norm, "CUDA")
_LIB.impl("add_rms_norm_", _cuda_add_rms_norm_, "CUDA")
_LIB.impl("rms_norm", _cuda_rms_norm, "CUDA")
_LIB.impl("backward", _cuda_backward, "CUDA")


# ------------------------------------------------------------------ fake (meta) kernels
def _inv_like(x):
    return x.new_empty((x.shape[0],), dtype=_acc(x.dtype))


@torch.library.register_fake("fused_rmsnorm::add_rms_norm")
def _fake_add_rms_norm(x, residual, weight, eps):
    _check(x, weight, eps, residual)
    return torch.empty_like(x), torch.empty_like(x), _inv_like(x)


@torch.library.register_fake("fused_rmsnorm::add_rms_norm_")
def _fake_add_rms_norm_(x, residual, weight, eps):
    _check(x, weight, eps, residual)


@torch.library.register_fake("fused_rmsnorm::rms_norm")
def _fake_rms_norm(x, weight, eps):
    _check(x, weight, eps)
    return torch.empty_like(x), _inv_like(x)


@torch.library.register_fake("fused_rmsnorm::backward")
def _fake_backward(s, inv, weight, dy, dr, need_gamma):
    return torch.empty_like(s), (torch.empty_like(weight) if need_gamma else s.new_empty(0))


# ------------------------------------------------------------------ autograd
def _backward_common(ctx, dy, dr):
    if torch.is_grad_enabled():
        raise RuntimeError("fused_rmsnorm supports first-order gradients only")
    s, inv, weight = ctx.saved_tensors
    if dy is None:  # only the residual-sum output was used
        return dr, None
    ds, dgamma = torch.ops.fused_rmsnorm.backward(s, inv, weight, dy.contiguous(), dr, ctx.needs_input_grad[-2])
    return ds, dgamma


def _add_setup(ctx, inputs, output):
    ctx.save_for_backward(output[1], output[2], inputs[2])
    ctx.mark_non_differentiable(output[2])
    ctx.set_materialize_grads(False)


def _add_backward(ctx, dy, ds_out, _dinv):
    ds, dgamma = _backward_common(ctx, dy, ds_out)
    return ds, ds, (dgamma if dgamma is not None and dgamma.numel() else None), None


def _norm_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], output[1], inputs[1])
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _norm_backward(ctx, dy, _dinv):
    ds, dgamma = _backward_common(ctx, dy, None)
    return ds, (dgamma if dgamma is not None and dgamma.numel() else None), None


torch.library.register_autograd("fused_rmsnorm::add_rms_norm", _add_backward, setup_context=_add_setup)
torch.library.register_autograd("fused_rmsnorm::rms_norm", _norm_backward, setup_context=_norm_setup)


# ------------------------------------------------------------------ public API
def _prepare(x, weight, dtype=None):
    if x.ndim < 1:
        raise RuntimeError("expected x with at least 1 dimension")
    shape = x.shape
    dtype = dtype or x.dtype
    # Mixed dtypes (e.g. FP32 residual stream with BF16 branch output under autocast) promote like PyTorch;
    # FP32 master weights are cast to the activation dtype and autograd casts dgamma back.
    return shape, x.reshape(-1, shape[-1]).to(dtype).contiguous(), weight.to(dtype)


def add_rms_norm(x, residual, weight, eps=1e-6):
    """Return (rmsnorm(x + residual) * weight, x + residual). Last dim is normalized; first-order autograd."""
    if x.ndim < 1 or residual.shape != x.shape:
        raise RuntimeError("expected x (at least 1-D) and residual to have the same shape")
    shape, x2, weight = _prepare(x, weight, torch.promote_types(x.dtype, residual.dtype))
    residual = residual.reshape(x2.shape).to(x2.dtype).contiguous()
    y, s, _ = torch.ops.fused_rmsnorm.add_rms_norm(x2, residual, weight, eps)
    return y.view(shape), s.view(shape)


def add_rms_norm_(x, residual, weight, eps=1e-6):
    """Inference only, in place: x <- rmsnorm(x + residual) * weight and residual <- x + residual (the vLLM
    contract). Contiguous, non-overlapping 2-D x/residual and 1-D weight of one dtype; no autograd. CPU rejects
    any overlap; CUDA rejects only identical x/residual buffers, so partial overlap there is undefined."""
    if torch.is_grad_enabled() and (x.requires_grad or residual.requires_grad or weight.requires_grad):
        raise RuntimeError("add_rms_norm_ has no autograd; use add_rms_norm or torch.no_grad()")
    torch.ops.fused_rmsnorm.add_rms_norm_(x, residual, weight, eps)


def rms_norm(x, weight, eps=1e-6):
    """Return rmsnorm(x) * weight over the last dim, with first-order autograd."""
    shape, x2, weight = _prepare(x, weight)
    y, _ = torch.ops.fused_rmsnorm.rms_norm(x2, weight, eps)
    return y.view(shape)


# ------------------------------------------------------------------ Hugging Face patcher
_NORMS = {"LlamaRMSNorm", "Qwen2RMSNorm"}
_LAYERS = {"LlamaDecoderLayer", "Qwen2DecoderLayer"}


def _norm_forward(self, hidden_states):
    return rms_norm(hidden_states, self.weight, self.variance_epsilon)


def _layer_forward(self, hidden_states, **kwargs):
    residual = hidden_states
    out = self.self_attn(hidden_states=self.input_layernorm(hidden_states), **kwargs)
    attn, extra = (out[0], tuple(out[1:])) if isinstance(out, tuple) else (out, ())
    norm = self.post_attention_layernorm
    hidden_states, residual = add_rms_norm(attn, residual, norm.weight, norm.variance_epsilon)
    hidden_states = residual + self.mlp(hidden_states)
    if not self._frn_tuple_output:
        return hidden_states
    outputs = (hidden_states,)
    if kwargs.get("output_attentions"):
        outputs += extra[:1]
    return outputs


def patch_rms_norm(model):
    """Swap every Llama/Qwen2 RMSNorm for the fused kernel and fuse each decoder layer's residual add into
    post_attention_layernorm. In place; returns the model. SmolLM2 and Llama-3 use the Llama classes."""
    patched = 0
    for module in model.modules():
        name = type(module).__name__
        if name in _NORMS:
            module.forward = MethodType(_norm_forward, module)
            patched += 1
        elif name in _LAYERS:
            module._frn_tuple_output = "outputs = (hidden_states,)" in inspect.getsource(type(module).forward)
            module.forward = MethodType(_layer_forward, module)
    if not patched:
        raise ValueError("no supported RMSNorm module (LlamaRMSNorm / Qwen2RMSNorm) found in this model")
    return model
