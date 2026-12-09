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
            ((x, residual.to("meta"), weight, 1e-5), "common device"),
            ((x, residual, weight.unsqueeze(0), 1e-5), "compatible"),
            ((x, residual, weight[:-1], 1e-5), "compatible"),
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


def backward_inputs(rows, width, dtype=torch.float32 if torch else None, device="cpu", seed=0x6267):
    """Saved forward state plus upstream gradients for direct backward-op calls (synthetic fixture)."""
    generator = torch.Generator().manual_seed(seed)

    def sample(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float64).to(device=device, dtype=dtype)

    x, residual, weight = sample(rows, width), sample(rows, width), sample(width)
    _, summed, inverse = torch.ops.rmsnorm_training.forward(x, residual, weight, 1e-5)
    return summed, inverse, weight, sample(rows, width), sample(rows, width)


def float64_backward(residual, inverse, weight, dy, dr_out):
    """FP64 oracle with the CPU reference formula on the tensors' own device."""
    as64 = (None if t is None else t.double() for t in (residual, inverse, weight, dy, dr_out))
    return public_op._cpu_backward(*as64)


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class FusedBackwardCandidateTest(unittest.TestCase):
    """Contract of the benchmark-only fused backward candidate that runs without a GPU."""

    def test_candidate_op_has_the_legacy_signature(self):
        legacy = torch.ops.rmsnorm_training.backward.default._schema
        candidate = torch.ops.rmsnorm_training.backward_fused.default._schema
        self.assertEqual([(a.name, str(a.type)) for a in candidate.arguments],
                         [(a.name, str(a.type)) for a in legacy.arguments])
        self.assertEqual([str(r.type) for r in candidate.returns], [str(r.type) for r in legacy.returns])

    def test_selector_names_both_ops_and_defaults_to_legacy(self):
        kernels = public_op.BackwardKernel
        self.assertIs(kernels.LEGACY.op, torch.ops.rmsnorm_training.backward)
        self.assertIs(kernels.FUSED_CANDIDATE.op, torch.ops.rmsnorm_training.backward_fused)
        self.assertNotIn("BackwardKernel", public_op.__all__)

    def test_cpu_candidate_matches_legacy_bitwise_for_optional_gradients(self):
        for dtype in (torch.float32, torch.float64):
            residual, inverse, weight, dy, dr_out = backward_inputs(9, 12, dtype)
            for grads in ((dy, dr_out), (dy, None), (None, dr_out), (None, None)):
                with self.subTest(dtype=dtype, dy=grads[0] is not None, dr_out=grads[1] is not None):
                    legacy = torch.ops.rmsnorm_training.backward(residual, inverse, weight, *grads)
                    candidate = torch.ops.rmsnorm_training.backward_fused(residual, inverse, weight, *grads)
                    for a, e in zip(candidate, legacy, strict=True):
                        torch.testing.assert_close(a, e, rtol=0, atol=0)
                    self.assertNotEqual(candidate[0].data_ptr(), candidate[1].data_ptr())

    def test_cpu_candidate_is_never_reported_eligible(self):
        residual, _, weight, dy, dr_out = backward_inputs(4, 8)
        self.assertFalse(torch.ops.rmsnorm_training.backward_fused_eligible(residual, weight, dy, dr_out))

    def test_fake_candidate_preserves_tensor_metadata(self):
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        with FakeTensorMode():
            residual = torch.empty((3, 8), dtype=torch.float32)
            inverse = torch.empty((3, 1), dtype=torch.float32)
            weight = torch.empty(8, dtype=torch.float32)
            outputs = torch.ops.rmsnorm_training.backward_fused(residual, inverse, weight, residual, None)
        for actual, original in zip(outputs, (residual, residual, weight), strict=True):
            self.assertIsInstance(actual, FakeTensor)
            self.assertEqual((actual.shape, actual.dtype), (original.shape, original.dtype))

    def test_autograd_still_dispatches_only_the_legacy_backward(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class Recorder(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.names = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.names.append(str(func))
                return func(*args, **(kwargs or {}))

        args = inputs(rows=3, width=8)
        outputs = training.forward(*args, 1e-5)
        with Recorder() as recorder:
            torch.autograd.grad(outputs, args, tuple(torch.ones_like(t) for t in outputs))
        self.assertIn("rmsnorm_training.backward.default", recorder.names)
        self.assertFalse(any("backward_fused" in name for name in recorder.names))


@unittest.skipIf(torch is None, "PyTorch is unavailable")
@unittest.skipIf(sys.platform == "darwin" or os.environ.get("RMSNORM_RUN_CUDA_TESTS") != "1",
                 "physical CUDA tests require a supported platform and RMSNORM_RUN_CUDA_TESTS=1")
class FusedBackwardCudaTest(unittest.TestCase):
    """Candidate parity, fallback, determinism and stream checks on a physical NVIDIA GPU."""

    @classmethod
    def setUpClass(cls):
        if not torch.version.cuda or not torch.cuda.is_available():
            raise unittest.SkipTest("PyTorch has no physical NVIDIA CUDA device")
        # Windows keeps the loaded extension mapped until this process exits.
        build = tempfile.TemporaryDirectory(prefix="rmsnorm-fused-backward-test-",
                                            ignore_cleanup_errors=sys.platform == "win32")
        cls.addClassCleanup(build.cleanup)
        training.load_cuda_training(build.name)

    # Eligible: FP32, width % 4 == 0 and <= 4096. Shapes cover one row, a partial final vector
    # group, the 128x4096 receipt shape, more rows than the persistent grid, and a 64 MiB matrix.
    ELIGIBLE_SHAPES = ((1, 4), (3, 1028), (65, 256), (128, 4096), (1031, 2052), (4096, 4096))

    def assert_comparable_to_legacy(self, args):
        legacy = torch.ops.rmsnorm_training.backward(*args)
        candidate = torch.ops.rmsnorm_training.backward_fused(*args)
        oracle = float64_backward(*args)
        for name, c, l, o in zip(("dx", "dr", "dgamma"), candidate, legacy, oracle, strict=True):
            self.assertEqual((c.dtype, c.shape, c.device), (l.dtype, l.shape, l.device), name)
            self.assertTrue(c.is_contiguous(), name)
            scale = max(1.0, o.abs().max().item())
            candidate_error = (c.double() - o).abs().max().item()
            legacy_error = (l.double() - o).abs().max().item()
            # Different FP32 summation orders: the candidate may not be more than 2x worse than legacy.
            self.assertLessEqual(candidate_error, 2 * legacy_error + 1e-6 * scale, name)
            torch.testing.assert_close(c, l, rtol=1e-4, atol=1e-4 * scale)
        return candidate

    def test_eligible_candidate_matches_legacy_and_fp64_oracle(self):
        for rows, width in self.ELIGIBLE_SHAPES:
            residual, inverse, weight, dy, dr_out = backward_inputs(rows, width, device="cuda")
            for residual_grad in (dr_out, None):
                with self.subTest(rows=rows, width=width, dr_out=residual_grad is not None):
                    args = (residual, inverse, weight, dy, residual_grad)
                    self.assertTrue(torch.ops.rmsnorm_training.backward_fused_eligible(
                        residual, weight, dy, residual_grad))
                    dx, dr, _ = self.assert_comparable_to_legacy(args)
                    self.assertNotEqual(dx.data_ptr(), dr.data_ptr())
                    torch.testing.assert_close(dx, dr, rtol=0, atol=0)

    def test_repeated_calls_return_identical_bits(self):
        for rows, width in ((128, 4096), (4096, 4096)):
            with self.subTest(rows=rows, width=width):
                args = backward_inputs(rows, width, device="cuda")
                first = torch.ops.rmsnorm_training.backward_fused(*args)
                for _ in range(5):
                    for a, e in zip(torch.ops.rmsnorm_training.backward_fused(*args), first, strict=True):
                        self.assertTrue(torch.equal(a, e))

    def test_ineligible_inputs_run_the_unchanged_legacy_kernels(self):
        residual, inverse, weight, dy, dr_out = backward_inputs(65, 4096, device="cuda")
        offset = torch.empty(65 * 4096 + 1, device="cuda")[1:].view(65, 4096).copy_(dy)
        cases = {
            "float64": tuple(t.double() for t in backward_inputs(65, 256, device="cuda")),
            "odd width": backward_inputs(65, 257, device="cuda"),
            "width above 4096": backward_inputs(3, 4100, device="cuda"),
            "misaligned dy": (residual, inverse, weight, offset, dr_out),
            "no dy": (residual, inverse, weight, None, dr_out),
        }
        for name, args in cases.items():
            with self.subTest(name):
                self.assertFalse(torch.ops.rmsnorm_training.backward_fused_eligible(
                    args[0], args[2], args[3], args[4]))
                legacy = torch.ops.rmsnorm_training.backward(*args)
                candidate = torch.ops.rmsnorm_training.backward_fused(*args)
                for a, e in zip(candidate, legacy, strict=True):
                    self.assertTrue(torch.equal(a, e))

    def test_noncontiguous_dy_is_copied_and_stays_eligible(self):
        residual, inverse, weight, dy, dr_out = backward_inputs(65, 512, device="cuda")
        column_major = dy.T.contiguous().T
        self.assertFalse(column_major.is_contiguous())
        self.assertTrue(torch.ops.rmsnorm_training.backward_fused_eligible(residual, weight, column_major, dr_out))
        expected = torch.ops.rmsnorm_training.backward_fused(residual, inverse, weight, dy, dr_out)
        actual = torch.ops.rmsnorm_training.backward_fused(residual, inverse, weight, column_major, dr_out)
        for a, e in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(a, e))

    def test_candidate_launches_the_fused_kernel_without_legacy_kernels(self):
        from torch.profiler import ProfilerActivity, profile

        args = backward_inputs(128, 4096, device="cuda")
        torch.ops.rmsnorm_training.backward_fused(*args)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            torch.ops.rmsnorm_training.backward_fused(*args)
            torch.cuda.synchronize()
        names = [event.name for event in trace.events() if event.device_type.name == "CUDA"]
        self.assertTrue(any("fused_backward_rows_fp32" in name for name in names), names)
        self.assertTrue(any("gamma_finish_ordered" in name for name in names), names)
        self.assertFalse(any("gamma_partials" in name or "backward_rows<" in name for name in names), names)

    def test_candidate_runs_on_current_stream_and_replays_in_a_graph(self):
        args = backward_inputs(130, 1024, device="cuda")
        expected = torch.ops.rmsnorm_training.backward_fused(*args)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.ops.rmsnorm_training.backward_fused(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = torch.ops.rmsnorm_training.backward_fused(*args)
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        for a, e in zip(captured, expected, strict=True):
            self.assertTrue(torch.equal(a, e))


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
