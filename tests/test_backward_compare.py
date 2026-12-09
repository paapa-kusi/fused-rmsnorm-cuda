import contextlib
import hashlib
import io
import json
import subprocess
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

from bench import backward_compare as bench


class BackwardCompareTest(unittest.TestCase):
    def test_offline_plan_identifies_both_timing_and_profiler_contracts(self):
        script = Path(bench.__file__).resolve()
        result = subprocess.run(
            [sys.executable, "-S", str(script), "--print-plan"],
            check=True, capture_output=True, text=True,
        )
        plan = json.loads(result.stdout)
        self.assertEqual(plan["shapes"], [[128, 4096], [16384, 4096]])
        self.assertEqual(plan["rounds"], 120)
        self.assertEqual(plan["batch"], 8)
        self.assertEqual(plan["upstream"], ["dy", "dr_out"])
        self.assertEqual(set(plan["devices"]), {"l4", "rtx2070"})
        self.assertIn("dram__bytes_read.sum", plan["ncu"]["metrics"])
        self.assertEqual(len(plan["ncu"]["commands"]), 24)
        for command in plan["ncu"]["commands"]:
            runner_args = command[command.index("bench.backward_compare") + 1:]
            args = bench.parse_args(runner_args)
            self.assertIn(args.shape, bench.SHAPES)
            self.assertIn("backward_compare/", command)
            self.assertNotIn("--launch-count", command)

    def test_device_gate(self):
        bench.validate_device("l4", "NVIDIA L4", (8, 9), "Linux")
        bench.validate_device("rtx2070", "NVIDIA GeForce RTX 2070", (7, 5), "Windows")
        with self.assertRaisesRegex(ValueError, "expected"):
            bench.validate_device("l4", "Tesla T4", (7, 5), "Linux")
        with self.assertRaisesRegex(ValueError, "Windows"):
            bench.validate_device("rtx2070", "NVIDIA GeForce RTX 2070", (7, 5), "Linux")

    def test_seeded_order_interleaves_all_arms(self):
        orders = list(bench.round_orders(120))
        self.assertEqual(orders, list(bench.round_orders(120)))
        self.assertTrue(all(set(order) == set(bench.ARMS) for order in orders))
        self.assertEqual(len(set(orders)), 24)

    def test_summary_pairs_each_round_before_taking_the_median(self):
        rows = [
            {"round": index, "arm": arm, "event_us": us}
            for index, (baseline, fused) in enumerate(((8, 2), (9, 9), (90, 30), (10, 1)))
            for arm, us in (("custom_original", baseline), ("custom_fused", fused))
        ]
        summary = bench.summarize(rows)
        self.assertEqual(summary["custom_original"]["p50_us"], 9)
        self.assertEqual(summary["custom_original"]["p95_us"], 90)
        self.assertEqual(summary["custom_original"]["paired_median_vs_fused"], 3.5)
        self.assertNotIn("liger_eager", summary)

    def test_offline_plan_never_imports_torch(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(["--print-plan"]), 0)


    def test_original_dispatcher_parity_with_missing_liger_on_cpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU Torch parity check")
        import fused_rmsnorm_cuda  # noqa: F401  # Registers the CPU dispatcher.

        shape = (4, 16)
        inputs, upstream = bench.make_tensors(torch, shape, "cpu")
        # Reuse the original CPU op to exercise the matched callbacks and repeat gate.
        op = torch.ops.rmsnorm_training.backward.default
        ops = dict.fromkeys(bench.CUSTOM, op)
        with patch.object(bench, "liger_outputs", side_effect=ImportError("fixture")), \
                patch.object(torch.cuda, "synchronize"), \
                patch.object(torch.Tensor, "numpy", side_effect=RuntimeError("Numpy is not available")):
            steps, parity = bench.prepare_autograd(
                torch, inputs, upstream, ops, shape, include_liger=True,
            )
        self.assertEqual(set(steps), set(bench.ARMS) - {"liger_eager"})
        self.assertIn("fixture", parity["liger_eager"]["reason"])
        self.assertEqual(parity["custom_fused"]["bitwise_evaluations"], bench.REPEATS)
        expected = (hashlib.sha256(bytes(tensor.detach().view(torch.uint8).flatten().tolist())).hexdigest()
                    for tensor in steps["custom_fused"]())
        self.assertEqual(parity["custom_fused"]["gradient_sha256"], dict(zip(("dx", "dr", "dgamma"), expected)))
        self.assertEqual(set(parity["custom_fused"]["gradient_max_abs"]), {"dx", "dr", "dgamma"})

    def test_bitwise_gate_rejects_changed_zero_sign(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU Torch bitwise check")
        zero = torch.tensor([0.0])
        negative_zero = torch.tensor([-0.0])
        evaluations = iter([(zero, zero, zero), (negative_zero, zero, zero)])
        with self.assertRaisesRegex(AssertionError, "dx varied"):
            bench.check_gradients(torch, lambda: next(evaluations), (zero, zero, zero), bench.SHAPES[0],
                                  bitwise=True)
