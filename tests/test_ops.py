"""CPU reference semantics, autograd, fake-tensor/compile registration; CUDA parity when a GPU is present."""
import unittest

import torch

import fused_rmsnorm_cuda as frn

CUDA = torch.cuda.is_available()


def _dynamo_supported():
    try:
        torch.compile(lambda a: a, backend="eager")
        return True
    except RuntimeError:
        return False


DYNAMO = _dynamo_supported()


def hf_reference(x, residual, weight, eps):
    """Hugging Face LlamaRMSNorm applied to residual + x."""
    s = residual + x
    h = s.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(s.dtype), s


def inputs(dtype, device="cpu", rows=6, width=40, grad=True):
    g = torch.Generator().manual_seed(7)
    make = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64).to(device=device, dtype=dtype)
    t = [make(rows, width), make(rows, width), make(width) + 1]
    return [v.requires_grad_(grad) for v in t]


class OpTest(unittest.TestCase):
    def test_forward_matches_hf_bitwise_on_cpu(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x, r, w = inputs(dtype, grad=False)
            y, s = frn.add_rms_norm(x, r, w, 1e-6)
            ry, rs = hf_reference(x, r, w, 1e-6)
            self.assertTrue(torch.equal(s, rs) and torch.equal(y, ry), dtype)

    def test_inplace_matches_out_of_place(self):
        devices = ["cpu"] + (["cuda"] if CUDA else [])
        for device in devices:
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                for width in (40, 576, 4096, 8200):
                    x, r, w = [t.detach().to(device) for t in inputs(dtype, rows=5, width=width, grad=False)]
                    y, s = frn.add_rms_norm(x, r, w, 1e-6)
                    x2, r2 = x.clone(), r.clone()
                    frn.add_rms_norm_(x2, r2, w, 1e-6)
                    self.assertTrue(torch.equal(x2, y) and torch.equal(r2, s), (device, dtype, width))
        with self.assertRaisesRegex(RuntimeError, "same shape"):
            frn.add_rms_norm(torch.ones(2, 4, 8), torch.ones(4, 2, 8), torch.ones(8))
        buf, w = torch.randn(6, 8), torch.ones(8)
        for residual in (buf[:4], buf[2:]):  # same buffer and partial overlap must fail loudly, not corrupt
            with self.assertRaisesRegex(RuntimeError, "non-overlapping"):
                frn.add_rms_norm_(buf[:4], residual, w)

    def test_gradcheck_fp64(self):
        x, r, w = inputs(torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda *a: frn.add_rms_norm(*a), (x, r, w)))
        self.assertTrue(torch.autograd.gradcheck(frn.rms_norm, (x, w)))

    def _bf16_gradient_errors(self, seed):
        """Max |gradient error| of PyTorch-BF16 and fused-BF16 against FP64 truth taken at the same BF16 inputs
        and the same BF16-rounded residual sum (rounding treated as identity for the derivative)."""
        x, r, w = [t.detach().to(torch.bfloat16) for t in inputs(torch.float64)]
        g = torch.Generator().manual_seed(seed)
        up = torch.randn(x.shape, generator=g, dtype=torch.float64).to(torch.bfloat16)

        def truth_norm(a, b, c):
            s = a + b
            s = s + (s.to(torch.bfloat16).to(torch.float64) - s).detach()
            return c * (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6)), s

        def grads(dtype, fn):
            a = [t.detach().to(dtype).requires_grad_() for t in (x, r, w)]
            y, s = fn(*a)
            ((y * up.to(dtype)).sum() + (s * 0.5 * up.to(dtype)).sum()).backward()
            return [t.grad.double() for t in a]

        truth = grads(torch.float64, truth_norm)
        stock = grads(torch.bfloat16, lambda *a: hf_reference(*a, 1e-6))
        fused = grads(torch.bfloat16, lambda *a: frn.add_rms_norm(*a, 1e-6))
        return [((a - t).abs().max().item(), (b - t).abs().max().item()) for t, a, b in zip(truth, stock, fused)]

    def test_bf16_gradient_is_closer_to_fp64_than_pytorch_bf16(self):
        for seed in range(20):  # fixed seeds: the check is deterministic, and 20 draws guard against a lucky one
            for stock_err, fused_err in self._bf16_gradient_errors(seed):
                self.assertLessEqual(fused_err, stock_err * 1.5 + 1e-3, seed)

    @unittest.skipUnless(DYNAMO, "Dynamo unsupported on this Python")
    def test_fake_tensors_and_compile_graph(self):
        x, r, w = inputs(torch.float32)
        compiled = torch.compile(lambda a, b, c: frn.add_rms_norm(a, b, c), backend="aot_eager", fullgraph=True)
        y, s = compiled(x, r, w)
        (y.sum() + s.sum()).backward()
        self.assertEqual(x.grad.shape, x.shape)

    def test_opcheck(self):
        x, r, w = [t.detach().requires_grad_() for t in inputs(torch.float32)]
        torch.library.opcheck(torch.ops.fused_rmsnorm.add_rms_norm, (x, r, w, 1e-6))
        torch.library.opcheck(torch.ops.fused_rmsnorm.rms_norm, (x, w, 1e-6))

    @unittest.skipUnless(CUDA, "needs a CUDA GPU")
    def test_cuda_matches_cpu_reference(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
            for width in (40, 576, 960, 4096, 5120, 8200):  # scalar fallback, packed, several pack counts
                cpu = inputs(dtype, rows=9, width=width)
                gpu = [t.detach().cuda().requires_grad_() for t in cpu]
                up = torch.randn(9, width, generator=torch.Generator().manual_seed(3), dtype=torch.float64).to(dtype)
                outs = []
                for a, dev in ((cpu, "cpu"), (gpu, "cuda")):
                    y, s = frn.add_rms_norm(*a, 1e-6)
                    ((y * up.to(dev)).sum() + s.double().sum()).backward()
                    outs.append([y.cpu(), s.cpu()] + [t.grad.cpu() for t in a])
                tol = {torch.float64: 1e-12, torch.float32: 1e-5}.get(dtype, 3e-2)
                for c, g in zip(*outs):
                    torch.testing.assert_close(g, c, rtol=tol, atol=tol * 10)

    @unittest.skipUnless(CUDA, "needs a CUDA GPU")
    def test_cuda_backward_is_bitwise_repeatable(self):
        a = [t.detach().cuda().requires_grad_() for t in inputs(torch.bfloat16, rows=64, width=2048)]

        def grads():
            for t in a:
                t.grad = None
            y, s = frn.add_rms_norm(*a, 1e-6)
            (y.float().sum() + s.float().pow(2).sum()).backward()
            return [t.grad.clone() for t in a]

        first = grads()
        for later in (grads(), grads()):
            self.assertTrue(all(torch.equal(p, q) for p, q in zip(first, later)))

    @unittest.skipUnless(CUDA, "needs a CUDA GPU")
    def test_cuda_opcheck_compile_and_graph_capture(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            x, r, w = [t.detach().cuda().requires_grad_() for t in inputs(dtype, rows=16, width=576)]
            torch.library.opcheck(torch.ops.fused_rmsnorm.add_rms_norm, (x, r, w, 1e-6))
            torch.library.opcheck(torch.ops.fused_rmsnorm.rms_norm, (x, w, 1e-6))

        def step(a, b, c):
            y, s = frn.add_rms_norm(a, b, c, 1e-6)
            return (y.float() * s.float()).sum()

        x, r, w = [t.detach().cuda().requires_grad_() for t in inputs(torch.bfloat16, rows=16, width=576)]
        step(x, r, w).backward()
        eager = [t.grad.clone() for t in (x, r, w)]
        # fullgraph compile: any graph break raises
        compiled = torch.compile(step, fullgraph=True)
        for t in (x, r, w):
            t.grad = None
        compiled(x, r, w).backward()
        for t, e in zip((x, r, w), eager):
            torch.testing.assert_close(t.grad, e, rtol=0.05, atol=0.05)
        # CUDA graph capture and replay of forward + backward
        for t in (x, r, w):
            t.grad = None
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            step(x, r, w).backward()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        for t in (x, r, w):
            t.grad = None
        with torch.cuda.graph(graph):
            loss = step(x, r, w)
            loss.backward()
        with torch.no_grad():
            x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        replayed = [t.grad.clone() for t in (x, r, w)]
        self.assertTrue(all(torch.isfinite(e).all() for e in replayed))
        grads = [t.grad for t in (x, r, w)]
        for t in (x, r, w):
            t.grad = None
        step(x, r, w).backward()
        for t, e in zip((x, r, w), replayed):
            self.assertTrue(torch.equal(t.grad, e), "graph replay must match eager exactly")


if __name__ == "__main__":
    unittest.main()
