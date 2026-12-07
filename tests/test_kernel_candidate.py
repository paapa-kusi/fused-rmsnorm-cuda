"""Local opt-in boundary and synthetic forward parity on an explicitly enabled CUDA GPU."""

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "production"
CANDIDATE = PRODUCTION / "kernel_candidate.cu"
VARIANTS = ("shuffle", "vector")


class CandidateOptInTest(unittest.TestCase):
    def test_candidate_is_separate_from_frozen_production_sources(self):
        self.assertTrue(CANDIDATE.is_file(), "the opt-in extension is missing")
        self.assertEqual(hashlib.sha256((PRODUCTION / "kernel.cu").read_bytes()).hexdigest(),
                         "a6b3efa1bf341a5cdb69b14f9b75c449625ee34e8576302f37248b0ab49f08e3")


class CandidateCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform == "darwin":
            raise unittest.SkipTest("native NVIDIA CUDA is unavailable on macOS")
        if os.environ.get("RMSNORM_RUN_CUDA_TESTS") != "1":
            raise unittest.SkipTest("physical CUDA test requires RMSNORM_RUN_CUDA_TESTS=1")
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise unittest.SkipTest("PyTorch is unavailable") from exc
        if not torch.version.cuda or not torch.cuda.is_available():
            raise unittest.SkipTest("PyTorch has no physical NVIDIA CUDA device")

        from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

        nvcc = "nvcc.exe" if sys.platform == "win32" else "nvcc"
        if not CUDA_HOME or not os.access(Path(CUDA_HOME) / "bin" / nvcc, os.X_OK):
            raise unittest.SkipTest("the CUDA toolkit used by PyTorch has no executable nvcc")
        if not is_ninja_available():
            raise unittest.SkipTest("the PyTorch extension builder requires Ninja")

        build = tempfile.TemporaryDirectory(prefix="rmsnorm-candidate-test-")
        cls.addClassCleanup(build.cleanup)
        digest = hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()[:12]
        cls.torch = torch
        cls.extension = load(name=f"rmsnorm_candidate_test_{digest}", sources=[str(CANDIDATE)],
                             extra_cuda_cflags=["-O3"], build_directory=build.name)

    def inputs(self, width):
        torch = self.torch
        generator = torch.Generator().manual_seed(0x726D73 + width)
        x = torch.randn((8, width), generator=generator).half()
        residual = torch.randn((8, width), generator=generator).half()
        weight = torch.randn(width, generator=generator).half()

        x[1].fill_(1 + 2**-10)
        residual[1].fill_(2**-11)  # Exact halfway sum rounds up to an even significand.
        residual[2].copy_(-x[2])
        x[2, 0] = residual[2, 0] = -0.0
        x[3].zero_()
        residual[3].zero_()
        x[3, 0] = 2**-24  # Smallest FP16 subnormal survives the residual add.
        x[4, 0] = residual[4, 0] = 65504  # Finite inputs overflow during the FP16 add.
        x[5, 0] = residual[5, 0] = -65504
        x[6, 0] = residual[6, 0] = float("inf")
        x[7, 0], residual[7, 0] = float("inf"), -float("inf")

        if width >= 8:
            # The unchanged numerator exposes whether the other entries were rounded before the mean.
            x[1, 2], residual[1, 2], weight[2] = 1, 0, 1
            x[3, 1] = 4
            weight[1] = 65504  # Finite inputs overflow only on the final FP16 conversion.
            weight[3:6] = torch.tensor([float("inf"), -float("inf"), float("nan")])
            x[7, 7] = float("nan")
            residual[7, 7] = 0
        return x, residual, weight

    def oracle(self, x, residual, weight, epsilon):
        # Compute independently on CPU. Round the residual before using it in RMSNorm.
        rounded = (x.double() + residual.double()).half()
        values = rounded.double()
        epsilon = self.torch.tensor(epsilon, dtype=self.torch.float32).item()
        inv = (values.square().mean(dim=1, keepdim=True) + epsilon).rsqrt()
        return (values * inv * weight.double()).half(), rounded

    def assert_output(self, actual_x, actual_r, expected_x, expected_r):
        torch = self.torch
        actual_x, actual_r = actual_x.cpu(), actual_r.cpu()
        for actual, expected in ((actual_x, expected_x), (actual_r, expected_r)):
            for classify in (torch.isnan, torch.isposinf, torch.isneginf):
                self.assertTrue(torch.equal(classify(actual), classify(expected)))

        # Include signed zero and signed infinities in bit-exact residual parity.
        comparable = ~expected_r.isnan()
        torch.testing.assert_close(actual_r.view(torch.int16)[comparable],
                                   expected_r.view(torch.int16)[comparable], rtol=0, atol=0)
        finite = expected_x.isfinite()
        torch.testing.assert_close(actual_x[finite], expected_x[finite], rtol=1e-3, atol=2**-24)
        zeros = (actual_x == 0) & (expected_x == 0)
        self.assertTrue(torch.equal(actual_x[zeros].signbit(), expected_x[zeros].signbit()))

    def test_seeded_fp16_adversarial_parity_and_deterministic_repeat(self):
        torch = self.torch
        for width, epsilon in ((1, 1e-3), (31, 1e-6), (257, 1e-5), (4096, 1e-5),
                               (4097, 1e-5), (8192, 1e-6)):
            cpu_x, cpu_r, cpu_weight = self.inputs(width)
            expected_x, expected_r = self.oracle(cpu_x, cpu_r, cpu_weight, epsilon)
            if width >= 8:
                self.assertTrue(expected_x[3, 1].isposinf() and expected_r[3, 1].isfinite())
            for variant in VARIANTS:
                with self.subTest(width=width, variant=variant):
                    selected = "vector" if variant == "vector" and width in (4096, 8192) else "shuffle"
                    weight = cpu_weight.cuda()
                    first_result = None
                    for _ in range(2):
                        x, residual = cpu_x.cuda(), cpu_r.cuda()
                        self.assertEqual(self.extension.run(x, residual, weight, epsilon, variant), selected)
                        self.assert_output(x, residual, expected_x, expected_r)
                        bits = (x.cpu().view(torch.int16), residual.cpu().view(torch.int16))
                        if width >= 8:
                            self.assertEqual(bits[0][1, 2].item(), expected_x.view(torch.int16)[1, 2].item())
                        if first_result is None:
                            first_result = bits
                        else:
                            self.assertTrue(all(torch.equal(a, b) for a, b in zip(bits, first_result)))
                    self.assertTrue(torch.equal(weight.cpu().view(torch.int16), cpu_weight.view(torch.int16)))

    def test_bf16_storage_fp32_math_handles_odd_tails(self):
        torch = self.torch
        generator = torch.Generator().manual_seed(753)
        for width in (1, 31, 257, 4097):
            with self.subTest(width=width):
                x, r = (torch.randn((7, width), generator=generator).bfloat16() for _ in range(2))
                w = torch.randn(width, generator=generator).bfloat16()
                x[0].fill_(1 + 2**-7)
                r[0].fill_(2**-8)
                expected_r = (x.float() + r.float()).bfloat16()
                z = expected_r.float()
                expected_x = z * (z.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w.float()
                actual_x, actual_r = x.cuda(), r.cuda()
                self.assertEqual(self.extension.run(actual_x, actual_r, w.cuda(), 1e-5, "shuffle"), "shuffle")
                self.assertTrue(torch.equal(actual_r.cpu(), expected_r))
                torch.testing.assert_close(actual_x.cpu().float(), expected_x, atol=.008, rtol=.005)

    def test_vector_falls_back_for_each_independently_misaligned_buffer(self):
        torch = self.torch
        width, epsilon = 4096, 1e-5
        inputs = self.inputs(width)
        expected_x, expected_r = self.oracle(*inputs, epsilon)
        for index in range(len(inputs)):
            with self.subTest(misaligned_buffer=index):
                buffers = [tensor.cuda() for tensor in inputs]
                initial = buffers[index]
                offset = torch.empty(initial.numel() + 1, device=initial.device, dtype=initial.dtype)[1:]
                buffers[index] = offset.view_as(initial).copy_(initial)
                self.assertTrue(buffers[index].is_contiguous())
                self.assertNotEqual(buffers[index].data_ptr() % 16, 0)
                self.assertEqual(self.extension.run(*buffers, epsilon, "vector"), "shuffle")
                self.assert_output(*buffers[:2], expected_x, expected_r)

    def test_current_stream_records_candidate_for_graph_replay(self):
        torch = self.torch
        cpu_x, cpu_r, cpu_weight = self.inputs(4096)
        epsilon = 1e-5
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                x_in, r_in = cpu_x[:2], cpu_r[:2]
                weight_in = cpu_weight.nan_to_num(nan=1.0, posinf=1.0, neginf=1.0).clamp(-2, 2)
                expected_x, expected_r = self.oracle(x_in, r_in, weight_in, epsilon)
                source_x, source_r, weight = (tensor.cuda() for tensor in (x_in, r_in, weight_in))
                x, residual = torch.zeros_like(source_x), torch.zeros_like(source_r)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.assertEqual(self.extension.run(x, residual, weight, epsilon, variant), variant)
                with torch.cuda.stream(stream):
                    x.copy_(source_x)
                    residual.copy_(source_r)
                    graph.replay()
                stream.synchronize()
                self.assert_output(x, residual, expected_x, expected_r)

    def test_rejects_dtype_storage_shape_stride_variant_and_epsilon(self):
        torch = self.torch
        x = torch.zeros((2, 32), dtype=torch.float16, device="cuda")
        r = torch.zeros_like(x)
        weight = torch.ones_like(x[0])
        epsilon = 1e-5
        for variant in VARIANTS:
            for inputs, error in (
                ((torch.empty_like(x, dtype=torch.bfloat16), r, weight), "FP16"),
                ((x, r, weight.cpu()), "common CUDA device"),
                ((x, x, weight), "independent"),
                ((x, r, x[0]), "independent"),
                ((x, r, r[0]), "independent"),
                ((x[:, :0], r[:, :0], weight[:0]), "compatible nonempty"),
                ((x, r[:, :31].contiguous(), weight), "compatible nonempty"),
                ((x.T.contiguous().T, r, weight), "contiguous"),
                ((x, r.T.contiguous().T, weight), "contiguous"),
                ((x, r, weight.repeat_interleave(2)[::2]), "contiguous"),
            ):
                with self.subTest(variant=variant, error=error):
                    with self.assertRaisesRegex(RuntimeError, error):
                        self.extension.run(*inputs, epsilon, variant)
            for invalid in (0.0, -1.0, 1e-80, 1e300, float("inf"), float("nan")):
                with self.subTest(variant=variant, epsilon=invalid):
                    with self.assertRaisesRegex(RuntimeError, "invalid epsilon"):
                        self.extension.run(x, r, weight, invalid, variant)
        with self.assertRaisesRegex(RuntimeError, "expected variant 'shuffle' or 'vector'"):
            self.extension.run(x, r, weight, epsilon, "auto")

    def test_rejects_overlap_between_independent_dlpack_storage_wrappers(self):
        torch = self.torch
        from torch.utils.dlpack import from_dlpack, to_dlpack

        backing = torch.zeros(160, dtype=torch.float16, device="cuda")

        def wrapped_views(offsets):
            x = backing[offsets[0]:offsets[0] + 64].view(2, 32)
            residual = backing[offsets[1]:offsets[1] + 64].view(2, 32)
            weight = backing[offsets[2]:offsets[2] + 32]
            wrapped = tuple(from_dlpack(to_dlpack(view)) for view in (x, residual, weight))
            for actual, view in zip(wrapped, (x, residual, weight)):
                self.assertEqual(actual.data_ptr(), view.data_ptr())
            a, b, c = wrapped
            for left, right in ((a, b), (a, c), (b, c)):
                self.assertFalse(torch._C._is_alias_of(left, right))
            return wrapped

        for variant in VARIANTS:
            for pair, offsets in (("x and residual", (63, 0, 128)),
                                  ("x and weight", (32, 96, 1)),
                                  ("residual and weight", (0, 64, 127))):
                with self.subTest(variant=variant, pair=pair):
                    with self.assertRaisesRegex(RuntimeError, "nonoverlapping CUDA address spans"):
                        self.extension.run(*wrapped_views(offsets), 1e-5, variant)
            adjacent = wrapped_views((0, 64, 128))
            self.assertEqual(self.extension.run(*adjacent, 1e-5, variant), "shuffle")


if __name__ == "__main__":
    unittest.main()
