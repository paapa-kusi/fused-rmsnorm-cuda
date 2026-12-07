"""Functional RMSNorm training and opt-in native CUDA checks on synthetic inputs."""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    import fused_rmsnorm_cuda as public_op
    from production import training


def inputs(rows=5, width=7, dtype=None, device="cpu"):
    generator = torch.Generator().manual_seed(0x726D73)
    return tuple(torch.randn(shape, generator=generator, dtype=torch.float64)
                 .to(device=device, dtype=dtype or torch.float64).requires_grad_()
                 for shape in ((rows, width), (rows, width), (width,)))


def dlpack_inference_inputs(offsets, device):
    backing = torch.zeros(20, dtype=torch.float16, device=device)
    x, residual, weight = offsets
    views = backing[x:x + 8].view(2, 4), backing[residual:residual + 8].view(2, 4), backing[weight:weight + 4]
    return tuple(torch.from_dlpack(view) for view in views)


def reference(x, residual, weight, epsilon):
    result = x + residual
    scale = torch.sqrt(result.square().mean(dim=1, keepdim=True) + epsilon)
    return (result / scale) * weight, result


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class TrainingTest(unittest.TestCase):
    def test_public_entry_point_and_cpu_only_build_guard(self):
        self.assertIs(public_op.forward, training.forward)
        self.assertIs(public_op.load_cuda_training, training.load_cuda_training)
        x, r, w = inputs()
        y, updated = public_op.forward(x, r, w)
        for actual, expected in zip((y, updated), reference(x, r, w, 1e-5)):
            torch.testing.assert_close(actual, expected)
        with (patch.object(public_op, "_cuda_training_loaded", False),
              patch.object(torch.cuda, "is_available", return_value=False)):
            with self.assertRaisesRegex(RuntimeError, "CUDA-enabled PyTorch"):
                public_op.load_cuda_training()

    def test_fake_forward_and_backward_preserve_tensor_metadata(self):
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        with FakeTensorMode():
            x = torch.empty((2, 7), dtype=torch.float64, requires_grad=True)
            residual = torch.empty_like(x, requires_grad=True)
            weight = torch.empty(7, dtype=x.dtype, requires_grad=True)
            y, updated = public_op.forward(x, residual, weight)
            gradients = torch.autograd.grad(y.sum() + updated.sum(), (x, residual, weight))

        expected = (x, residual, x, residual, weight)
        for actual, original in zip((y, updated, *gradients), expected, strict=True):
            self.assertIsInstance(actual, FakeTensor)
            self.assertEqual(actual.shape, original.shape)
            self.assertEqual(actual.dtype, original.dtype)
            self.assertEqual(actual.device, original.device)
            self.assertTrue(actual.is_contiguous())

    def test_cpu_aot_forward_and_backward_match_eager(self):
        from torch._functorch.aot_autograd import aot_function, make_boxed_func

        graphs = []

        def capture(graph, _):
            graphs.append(graph)
            return make_boxed_func(graph.forward)

        args = inputs(rows=2, width=7)
        compiled = aot_function(public_op.forward, fw_compiler=capture)
        expected, actual = public_op.forward(*args), compiled(*args)
        for lhs, rhs in zip(actual, expected, strict=True):
            torch.testing.assert_close(lhs, rhs)
        expected_grad = torch.autograd.grad(sum(t.square().sum() for t in expected), args)
        actual_grad = torch.autograd.grad(sum(t.square().sum() for t in actual), args)
        for lhs, rhs in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(lhs, rhs)
        self.assertEqual(len(graphs), 2)

    def test_gradcheck_registered_operator(self):
        self.assertTrue(torch.autograd.gradcheck(
            lambda *args: training.forward(*args, 1e-4), inputs()
        ))

    def test_both_and_individual_output_gradients(self):
        epsilon = 1e-4
        args = inputs(rows=65, width=33)
        with torch.no_grad():
            args[1][0].copy_(-args[0][0])

        for output_indices in ((0,), (1,), (0, 1)):
            with self.subTest(output_indices=output_indices):
                actual = training.forward(*args, epsilon)
                expected = reference(*args, epsilon)
                upstream = (torch.linspace(-1, 1, 33, dtype=args[0].dtype).expand_as(args[0]),
                            torch.full_like(args[0], 0.25))
                for a, e in zip(actual, expected):
                    torch.testing.assert_close(a, e)
                actual_grad = torch.autograd.grad(tuple(actual[i] for i in output_indices), args,
                                                 tuple(upstream[i] for i in output_indices), allow_unused=True)
                expected_grad = torch.autograd.grad(tuple(expected[i] for i in output_indices), args,
                                                   tuple(upstream[i] for i in output_indices), allow_unused=True)
                for a, e in zip(actual_grad, expected_grad):
                    torch.testing.assert_close(a, e)
                torch.testing.assert_close(actual_grad[0], actual_grad[1], rtol=0, atol=0)

    def test_residual_only_loss_skips_weight_decay_and_allows_residual_update(self):
        for scale_residual in (False, True):
            with self.subTest(scale_residual=scale_residual):
                args = inputs()
                oracle_args = tuple(value.detach().clone().requires_grad_() for value in args)
                _, actual = training.forward(*args, 1e-5)
                _, expected = reference(*oracle_args, 1e-5)
                if scale_residual:
                    actual.mul_(2)
                    expected.mul_(2)
                actual.sum().backward()
                expected.sum().backward()
                for a, e in zip(args, oracle_args):
                    torch.testing.assert_close(a.grad, e.grad)
                weight = args[2]
                original_weight = weight.detach().clone()
                torch.optim.AdamW([weight], lr=0.1, weight_decay=0.1).step()
                torch.testing.assert_close(weight, original_weight, rtol=0, atol=0)

    def test_gamma_only_training_marks_residual_nondifferentiable(self):
        x, residual, weight = inputs()
        args = x.detach(), residual.detach(), weight
        normalized, result = training.forward(*args, 1e-5)
        expected_y, expected_r = reference(*args, 1e-5)
        self.assertEqual(result.requires_grad, expected_r.requires_grad)
        torch.testing.assert_close(torch.autograd.grad(normalized.sum(), weight)[0],
                                   torch.autograd.grad(expected_y.sum(), weight)[0])

    def test_fp32_parity_from_rounded_fp16_and_bfloat16_inputs(self):
        epsilon = 1e-5
        for rounded in (torch.float16, torch.bfloat16):
            with self.subTest(rounded=rounded):
                args = tuple(value.detach().to(rounded).float().requires_grad_()
                             for value in inputs(rows=37, width=257))
                oracle_args = tuple(value.detach().double().requires_grad_() for value in args)
                actual = training.forward(*args, epsilon)
                expected = reference(*oracle_args, epsilon)
                upstream = (args[0].detach().cos(), args[1].detach().sin())
                actual_grad = torch.autograd.grad(actual, args, upstream)
                expected_grad = torch.autograd.grad(expected, oracle_args,
                                                    tuple(value.double() for value in upstream))
                for a, e in zip(actual + actual_grad, expected + expected_grad):
                    self.assertEqual(a.dtype, torch.float32)
                    torch.testing.assert_close(a, e.float(), rtol=1e-5, atol=2e-6)

    def test_rejects_unsupported_dtype_shape_stride_and_epsilon(self):
        x, residual, weight = inputs(dtype=torch.float32)
        for args, match in (
            ((x.half(), residual.half(), weight.half(), 1e-5), "float32 or float64"),
            ((x.bfloat16(), residual.bfloat16(), weight.bfloat16(), 1e-5), "float32 or float64"),
            ((x, residual.double(), weight, 1e-5), "same dtype"),
            ((x[:, :0], residual[:, :0], weight[:0], 1e-5), "nonempty"),
            ((x, residual[:1].contiguous(), weight, 1e-5), "compatible"),
            ((x.t().contiguous().t(), residual, weight, 1e-5), "contiguous"),
        ):
            with self.subTest(match=match):
                with self.assertRaisesRegex(RuntimeError, match):
                    training.forward(*args)
        for epsilon in (0.0, -1.0, 2**-150, 1e300, float("inf"), float("nan")):
            with self.subTest(epsilon=epsilon):
                with self.assertRaisesRegex(RuntimeError, "invalid epsilon"):
                    training.forward(x, residual, weight, epsilon)

    def test_functional_when_inputs_share_storage_and_first_order_only(self):
        x, _, weight = inputs()
        initial = x.detach().clone()
        y, residual = training.forward(x, x, weight, 1e-5)
        self.assertNotEqual(y.data_ptr(), x.data_ptr())
        self.assertNotEqual(residual.data_ptr(), x.data_ptr())
        torch.testing.assert_close(x, initial, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(residual.sum(), x, retain_graph=True)[0],
                                   torch.full_like(x, 2))
        with self.assertRaisesRegex(RuntimeError, "first-order"):
            torch.autograd.grad(y.sum(), x, create_graph=True)

    def test_inference_checks_address_spans_before_native_dispatch(self):
        library = torch.library.Library("rmsnorm_inference", "IMPL", "CPU")
        self.addCleanup(library._destroy)
        library.impl("forward_", training._inference_cuda)
        with patch.object(training, "_cuda_inference_extension") as extension:
            for offsets in ((7, 0, 16), (4, 12, 1), (0, 8, 15)):
                with self.subTest(offsets=offsets):
                    x, r, w = dlpack_inference_inputs(offsets, "cpu")
                    for left, right in ((x, r), (x, w), (r, w)):
                        self.assertFalse(torch._C._is_alias_of(left, right))
                    with self.assertRaisesRegex(RuntimeError, "nonoverlapping"):
                        training.inference_(x, r, w, 1e-5)
            extension.run.assert_not_called()
            adjacent = dlpack_inference_inputs((0, 8, 16), "cpu")
            training.inference_(*adjacent, 1e-5)
            extension.run.assert_called_once_with(*adjacent, 1e-5, True)

    def test_decode_pair_uses_same_fp16_inputs_and_projection(self):
        x = torch.tensor([[1 + 2**-10, 1, -1]], dtype=torch.float16)
        residual = torch.tensor([[2**-11, 2**-11, 0]], dtype=torch.float16)
        weight = torch.tensor([1.25, -0.5, 1.5], dtype=torch.float16)
        projection = torch.tensor([[2, 1, 1], [-1, -1, 1]], dtype=torch.float16)
        original = x.clone(), residual.clone()

        def fixture_forward(work_x, work_r, gamma, eps):
            torch.testing.assert_close(work_x, original[0], rtol=0, atol=0)
            torch.testing.assert_close(work_r, original[1], rtol=0, atol=0)
            work_r.copy_((work_x.double() + work_r.double()).half())
            values = work_r.double()
            work_x.copy_(values * gamma.double() / (values.square().mean(1, keepdim=True) + eps).sqrt())

        composed, candidate = training.decode_layer_pair(
            x, residual, weight, projection, 1e-5, forward_inplace=fixture_forward
        )
        for a, e in zip(candidate, composed):
            torch.testing.assert_close(a, e, rtol=1e-3, atol=2**-14)
        torch.testing.assert_close(candidate.residual, torch.tensor([[1 + 2**-9, 1, -1]]).half(),
                                   rtol=0, atol=0)
        torch.testing.assert_close(candidate.projected, candidate.normalized @ projection.T)
        for a, e in zip((x, residual), original):
            torch.testing.assert_close(a, e, rtol=0, atol=0)


@unittest.skipIf(torch is None, "PyTorch is unavailable")
@unittest.skipIf(sys.platform == "darwin" or os.environ.get("RMSNORM_RUN_CUDA_TESTS") != "1",
                 "physical CUDA tests require a supported platform and RMSNORM_RUN_CUDA_TESTS=1")
class TrainingCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.version.cuda or not torch.cuda.is_available():
            raise unittest.SkipTest("PyTorch has no physical NVIDIA CUDA device")
        build = tempfile.TemporaryDirectory(prefix="rmsnorm-training-test-")
        cls.addClassCleanup(build.cleanup)
        training.load_cuda_training(build.name)
        training.load_cuda_inference(build.name)

    def test_native_gradcheck_and_gamma_across_tiles(self):
        epsilon = 1e-5
        self.assertTrue(torch.autograd.gradcheck(
            lambda *args: training.forward(*args, epsilon), inputs(rows=2, width=3, device="cuda")
        ))
        args = inputs(rows=65, width=257, dtype=torch.float32, device="cuda")
        outputs = training.forward(*args, epsilon)
        upstream = (torch.ones_like(outputs[0]).T.contiguous().T, torch.full_like(outputs[1], 0.125))
        grads = torch.autograd.grad(outputs, args, upstream)
        expected = reference(*args, epsilon)
        expected_grads = torch.autograd.grad(expected, args, upstream)
        for a, e in zip(outputs + grads, expected + expected_grads):
            torch.testing.assert_close(a, e, rtol=2e-5, atol=3e-5)

    def test_training_graph_replays_on_current_stream(self):
        epsilon = 1e-5
        args = inputs(rows=65, width=31, dtype=torch.float32, device="cuda")
        upstream = (torch.full_like(args[0], 0.5), torch.ones_like(args[1]))

        def operation():
            result = training.forward(*args, epsilon)
            return result + torch.autograd.grad(result, args, upstream)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            operation()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = operation()
        with torch.no_grad(), torch.cuda.stream(stream):
            args[0].mul_(0.75)
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        for actual, expected in zip(captured, operation()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_inference_rejects_dlpack_overlap_on_cuda(self):
        with self.assertRaisesRegex(RuntimeError, "nonoverlapping"):
            training.inference_(*dlpack_inference_inputs((7, 0, 16), "cuda"), 1e-5)
        training.inference_(*dlpack_inference_inputs((0, 8, 16), "cuda"), 1e-5)

    def test_native_inference_schema_and_decode_layer(self):
        args = tuple(value.detach() for value in inputs(rows=1, width=257, dtype=torch.float16, device="cuda"))
        projection = torch.eye(257, dtype=torch.float16, device="cuda")[:16].contiguous()
        composed, candidate = training.decode_layer_pair(*args, projection, 1e-5)
        torch.testing.assert_close(candidate.residual, composed.residual, rtol=0, atol=0)
        torch.testing.assert_close(candidate.normalized, composed.normalized, rtol=1e-3, atol=2**-24)
        torch.testing.assert_close(candidate.projected, composed.projected, rtol=1e-3, atol=2**-24)
        with self.assertRaisesRegex(RuntimeError, "inference-only"):
            training.inference_(args[0].requires_grad_(), args[1], args[2], 1e-5)


if __name__ == "__main__":
    unittest.main()
