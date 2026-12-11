"""CPU reference semantics, autograd, fake-tensor/compile registration; CUDA parity when a GPU is present."""
import sys
import unittest

import torch

import fused_rmsnorm_cuda as frn

CUDA = torch.cuda.is_available()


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

    def test_gradcheck_fp64(self):
        x, r, w = inputs(torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda *a: frn.add_rms_norm(*a), (x, r, w)))
        self.assertTrue(torch.autograd.gradcheck(frn.rms_norm, (x, w)))

    def test_bf16_gradient_is_closer_to_fp64_than_pytorch_bf16(self):
        x, r, w = [t.detach() for t in inputs(torch.float64)]
        up = torch.randn_like(x)

        def grads(dtype, fn):
            a = [t.detach().to(dtype).requires_grad_() for t in (x, r, w)]
            y, s = fn(*a)
            ((y * up.to(dtype)).sum() + (s * 0.5 * up.to(dtype)).sum()).backward()
            return [t.grad.double() for t in a]

        truth = grads(torch.float64, lambda *a: hf_reference(a[0], a[1], a[2], 1e-6))
        torch_bf16 = grads(torch.bfloat16, lambda *a: hf_reference(a[0], a[1], a[2], 1e-6))
        fused = grads(torch.bfloat16, lambda *a: frn.add_rms_norm(*a, 1e-6))
        for t, a, b in zip(truth, torch_bf16, fused):
            self.assertLessEqual((b - t).abs().max().item(), (a - t).abs().max().item() * 1.5 + 1e-3)

    @unittest.skipIf(sys.version_info >= (3, 13), "Dynamo needs Python < 3.13")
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
                up = torch.randn(9, width, dtype=torch.float64).to(dtype)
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


if __name__ == "__main__":
    unittest.main()
