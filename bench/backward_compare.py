"""Paired FP32 retained backward benchmark.

From the repository root, inspect the plan and generated Nsight commands:
    python -m bench.backward_compare --print-plan

On the approved GPU, run both shapes into a new output directory:
    python -m bench.backward_compare --device l4 --output backward-l4
"""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
from functools import partial
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys


DEVICES = {
    "l4": {"name": "NVIDIA L4", "capability": (8, 9), "nominal_dram_gb_s": 300,
           "spec": "https://www.nvidia.com/en-us/data-center/l4/"},
    "rtx2070": {"name": "NVIDIA GeForce RTX 2070", "capability": (7, 5), "os": "Windows",
                "nominal_dram_gb_s": 448,
                "spec": "https://www.nvidia.com/content/nvidiaGDC/gb/en_GB/geforce/graphics-cards/rtx-2070.html"},
}
SHAPES = ((128, 4096), (16384, 4096))  # 2 MiB and 256 MiB per FP32 matrix
CUSTOM = {"custom_original": "backward", "custom_fused": "backward_fused"}
ARMS = ("pytorch_eager", *CUSTOM, "liger_eager")
SEED, ROUNDS, BATCH, WARMUP, REPEATS = 27193, 120, 8, 20, 10
EPSILON = 1e-5
NVTX = "backward_compare"
METRICS = "dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum"


def ncu_command(device, shape, mode, arm):
    rows, width = shape
    slug = f"{device}-{rows}x{width}-{mode}-{arm}"
    return [
        "ncu", "--nvtx", "--nvtx-include", f"{NVTX}/", "--nvtx-push-pop-scope", "process",
        "--replay-mode", "kernel", "--cache-control", "all", "--clock-control", "none",
        "--metrics", METRICS, "--page", "raw", "--csv", "--print-units", "base",
        "--log-file", f"{slug}.ncu.csv",
        "python", "-m", "bench.backward_compare", "--device", device,
        "--output", slug, "--profile", mode, "--shape", f"{rows}x{width}", "--arm", arm,
    ]


def plan():
    return {
        "devices": DEVICES, "shapes": SHAPES, "arms": ARMS, "dtype": "float32",
        "upstream": ["dy", "dr_out"], "gradients": ["dx", "dr", "dgamma"],
        "seed": SEED, "epsilon": EPSILON, "rounds": ROUNDS, "batch": BATCH, "warmup": WARMUP,
        "mode": "eager retained autograd", "candidate_bitwise_evaluations": REPEATS,
        "minimum_tensor_alignment_bytes": 16, "forward_atol_rtol": [3e-5, 3e-5],
        "gradient_atol_rtol": [1e-4, 1e-4], "large_shape_dgamma_atol": 1e-3,
        "order": "seeded shuffle of all arms each round, then omit unavailable arms",
        "p50_p95": "nearest rank of per-batch mean CUDA event microseconds per call",
        "paired_median": "median of within-round baseline event time divided by fused event time",
        "ncu": {
            "metrics": METRICS.split(","),
            "source": "https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html",
            "reduction": "Sum read and write bytes and kernel durations across all launches in the named range. "
                         "With durations in ns, bytes / ns gives GB/s. Divide by nominal device GB/s for fraction "
                         "of peak. Kernel replay flushes caches before passes. These are profiler counters and "
                         "kernel durations.",
            "commands": [
                ncu_command(device, shape, mode, arm)
                for device in DEVICES for shape in SHAPES
                for mode, arms in (("autograd", ARMS), ("direct", CUSTOM)) for arm in arms
            ],
        },
    }


def validate_device(device, name, capability, system):
    expected = DEVICES[device]
    if (name, capability) != (expected["name"], expected["capability"]):
        raise ValueError(f"expected {expected['name']} SM {expected['capability']}, got {name} SM {capability}")
    if system != expected.get("os", system):
        raise ValueError(f"expected {expected['os']} for {device}, got {system}")


def round_orders(count):
    rng = random.Random(SEED)
    for _ in range(count):
        order = list(ARMS)
        rng.shuffle(order)
        yield tuple(order)


def summarize(rows):
    by_arm = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[row["round"]] = row["event_us"]
    fused = by_arm["custom_fused"]
    result = {}
    for arm, rounds in by_arm.items():
        values = sorted(rounds.values())
        result[arm] = {
            "samples": len(values),
            "p50_us": values[math.ceil(0.5 * len(values)) - 1],
            "p95_us": values[math.ceil(0.95 * len(values)) - 1],
            "paired_median_vs_fused": statistics.median(value / fused[index] for index, value in rounds.items()),
        }
    return result


def make_tensors(torch, shape, device):
    rng = torch.Generator(device=device).manual_seed(SEED)
    kwargs = {"device": device, "dtype": torch.float32, "generator": rng}
    inputs = tuple(torch.randn(size, **kwargs).requires_grad_() for size in (shape, shape, (shape[1],)))
    upstream = tuple(torch.randn(shape, **kwargs) for _ in range(2))
    if any(not t.is_contiguous() or t.data_ptr() % 16 for t in inputs + upstream):
        raise RuntimeError("expected contiguous tensors aligned to at least 16 bytes")
    return inputs, upstream


def custom_outputs(torch, inputs, op):
    # Use the same forward dispatcher and saved tensors as the package autograd registration.
    # Bind each backward operator before timing and use the same callback for both arms.
    class TrainingBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, r, weight, backward_op):
            y, total, inverse = torch.ops.rmsnorm_training.forward(x, r, weight, EPSILON)
            ctx.save_for_backward(total, inverse, weight)
            ctx.backward_op = backward_op
            ctx.set_materialize_grads(False)
            return y, total

        @staticmethod
        def backward(ctx, dy, dr_out):
            return (*ctx.backward_op(*ctx.saved_tensors, dy, dr_out), None)

    return TrainingBackward.apply(*inputs, op)


def grad_step(torch, inputs, upstream, outputs):
    return partial(torch.autograd.grad, outputs, inputs, grad_outputs=upstream, retain_graph=True)


def reference_outputs(torch, inputs):
    x, r, weight = inputs
    total = x + r
    y = torch.nn.functional.rms_norm(total, (total.shape[-1],), weight=weight, eps=EPSILON)
    return y, total


def liger_outputs(inputs):
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction

    x, r, weight = inputs
    total = x + r
    # Offset zero, Gemma casting performs FP32 math, and in_place=False preserves shared dy.
    return LigerRMSNormFunction.apply(total, weight, EPSILON, 0.0, "gemma", False), total


def compare(torch, actual, expected, labels, atol, rtol, *, large_gamma=False):
    errors = {}
    for label, value, reference in zip(labels, actual, expected, strict=True):
        tolerance = 1e-3 if large_gamma and label == "dgamma" else atol
        torch.testing.assert_close(value, reference, atol=tolerance, rtol=rtol)
        errors[label] = (value.detach() - reference.detach()).abs().max().item()
    return errors


def gradient_digest(byte_tensor):
    cpu_bytes = byte_tensor.cpu()
    # Keep the contiguous uint8 tensor alive while hashlib reads its host buffer.
    buffer = (ctypes.c_ubyte * cpu_bytes.numel()).from_address(cpu_bytes.data_ptr())
    return hashlib.sha256(buffer).hexdigest()


def check_gradients(torch, step, reference, shape, *, bitwise=False):
    gradients = step()
    errors = compare(torch, gradients, reference, ("dx", "dr", "dgamma"), 1e-4, 1e-4,
                     large_gamma=shape != SHAPES[0])
    if bitwise:
        initial = [value.contiguous().view(torch.uint8) for value in gradients]
        for _ in range(REPEATS - 1):
            repeated = step()
            for name, value, original in zip(("dx", "dr", "dgamma"), repeated, initial, strict=True):
                if not torch.equal(value.contiguous().view(torch.uint8), original):
                    raise AssertionError(f"custom_fused {name} varied between repeated calls")
        digests = {name: gradient_digest(value)
                   for name, value in zip(("dx", "dr", "dgamma"), initial, strict=True)}
        return {"gradient_max_abs": errors, "bitwise_evaluations": REPEATS, "gradient_sha256": digests}
    return {"gradient_max_abs": errors, "bitwise_evaluations": None}


def add_liger(torch, steps, parity, inputs, upstream, outputs, reference, shape):
    try:
        actual = liger_outputs(inputs)
        step = grad_step(torch, inputs, upstream, actual)
        # Preserve the shared upstream buffers even if an installed Liger build changes them.
        saved = [value.clone() for value in upstream]
        try:
            checks = check_gradients(torch, step, reference, shape)
            if any(not torch.equal(value, prior) for value, prior in zip(upstream, saved, strict=True)):
                raise AssertionError("Liger mutated an upstream gradient")
        finally:
            for value, prior in zip(upstream, saved, strict=True):
                value.copy_(prior)
        checks["forward_max_abs"] = compare(torch, actual, outputs, ("y", "total"), 3e-5, 3e-5)
    except Exception as exc:
        torch.cuda.synchronize()
        parity["liger_eager"] = {"status": "unavailable_or_failed", "reason": f"{type(exc).__name__}: {exc}"}
        return
    steps["liger_eager"] = step
    parity["liger_eager"] = {"status": "passed", **checks}


def prepare_autograd(torch, inputs, upstream, ops, shape, *, include_liger):
    outputs = reference_outputs(torch, inputs)
    steps = {"pytorch_eager": grad_step(torch, inputs, upstream, outputs)}
    reference = steps["pytorch_eager"]()
    parity = {"pytorch_eager": {"status": "reference"}}
    for arm, op in ops.items():
        actual = custom_outputs(torch, inputs, op)
        steps[arm] = grad_step(torch, inputs, upstream, actual)
        try:
            forward = compare(torch, actual, outputs, ("y", "total"), 3e-5, 3e-5)
            checks = check_gradients(torch, steps[arm], reference, shape, bitwise=arm == "custom_fused")
        except AssertionError as exc:
            raise AssertionError(f"{arm} parity failed for {shape}: {exc}") from exc
        parity[arm] = {"status": "passed", "forward_max_abs": forward, **checks}
    if include_liger:
        add_liger(torch, steps, parity, inputs, upstream, outputs, reference, shape)
    return steps, parity


def prepare_direct(torch, inputs, upstream, op, shape, arm):
    reference = grad_step(torch, inputs, upstream, reference_outputs(torch, inputs))()
    with torch.no_grad():
        _, total, inverse = torch.ops.rmsnorm_training.forward(*inputs, EPSILON)
        step = partial(op, total, inverse, inputs[-1].detach(), *upstream)
        checks = check_gradients(torch, step, reference, shape, bitwise=arm == "custom_fused")
    return {arm: step}, {arm: {"status": "passed", **checks}}


def warm_steps(torch, steps):
    for _ in range(WARMUP):
        for step in steps:
            step()
    torch.cuda.synchronize()


def time_steps(torch, steps, shape, stream):
    warm_steps(torch, steps.values())
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    writer = csv.DictWriter(stream, fieldnames=("rows", "width", "round", "position", "arm", "event_us"))
    writer.writeheader()
    raw = []
    for index, order in enumerate(round_orders(ROUNDS)):
        available = (arm for arm in order if arm in steps)
        for position, arm in enumerate(available):
            step = steps[arm]
            start.record()
            for _ in range(BATCH):
                step()
            stop.record()
            stop.synchronize()
            event_us = start.elapsed_time(stop) * 1000 / BATCH
            if not math.isfinite(event_us) or event_us <= 0:
                raise RuntimeError(f"invalid CUDA event interval for {arm} in round {index}: {event_us}")
            row = dict(rows=shape[0], width=shape[1], round=index, position=position, arm=arm, event_us=event_us)
            writer.writerow(row)
            raw.append(row)
    return summarize(raw)


def profile_step(torch, step):
    warm_steps(torch, (step,))
    with torch.cuda.nvtx.range(NVTX):
        step()
    torch.cuda.synchronize()


def command_version(*argv):
    try:
        result = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def distribution_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def device_metadata(torch, args, source):
    from torch.utils.cpp_extension import CUDA_HOME

    props = torch.cuda.get_device_properties(args.cuda_index)
    nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if platform.system() == "Windows" else "nvcc") if CUDA_HOME else "nvcc"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": props.name, "cuda_index": args.cuda_index, "capability": [props.major, props.minor],
        "memory_bytes": props.total_memory, "multiprocessors": props.multi_processor_count,
        "nominal_dram_gb_s": DEVICES[args.device]["nominal_dram_gb_s"],
        "driver_inventory": command_version("nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv"),
        "platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "nvcc": command_version(str(nvcc), "--version"),
        "ncu": command_version("ncu", "--version") if args.profile else None,
        "liger_kernel": distribution_version("liger-kernel"),
        "triton": distribution_version("triton") or distribution_version("triton-windows"),
        "git_commit": command_version("git", "rev-parse", "HEAD"),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), source, source.with_name("kernel_training.cu"))
        },
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require_fused_path(torch, inputs, upstream, shape):
    with torch.no_grad():
        _, total, _ = torch.ops.rmsnorm_training.forward(*inputs, EPSILON)
        if not torch.ops.rmsnorm_training.backward_fused_eligible(total, inputs[-1], *upstream):
            raise RuntimeError(f"custom_fused would fall back at {shape}; refusing measurement")


def run_shape(torch, args, ops, device, shape):
    folder = args.output / f"{shape[0]}x{shape[1]}"
    folder.mkdir()
    inputs, upstream = make_tensors(torch, shape, device)
    require_fused_path(torch, inputs, upstream, shape)
    if args.profile == "direct":
        steps, parity = prepare_direct(torch, inputs, upstream, ops[args.arm], shape, args.arm)
    else:
        steps, parity = prepare_autograd(
            torch, inputs, upstream, ops, shape, include_liger=args.arm in (None, "liger_eager"),
        )
    write_json(folder / "parity.json", parity)
    if args.profile:
        if args.arm not in steps:
            raise RuntimeError(f"{args.arm}: {parity[args.arm]['reason']}")
        profile_step(torch, steps[args.arm])
    elif args.execution_mode != "parity_only":
        with (folder / "timings.csv").open("x", newline="", encoding="utf-8") as stream:
            summary = time_steps(torch, steps, shape, stream)
        write_json(folder / "summary.json", summary)


def run(args):
    import torch

    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("requires CUDA-enabled PyTorch and a visible NVIDIA GPU")
    if not 0 <= args.cuda_index < torch.cuda.device_count():
        raise ValueError(f"CUDA index {args.cuda_index} is not visible")
    props = torch.cuda.get_device_properties(args.cuda_index)
    validate_device(args.device, props.name, (props.major, props.minor), platform.system())
    torch.cuda.set_device(args.cuda_index)
    device = torch.device("cuda", args.cuda_index)

    import fused_rmsnorm_cuda as training

    args.output.mkdir()
    build = args.build_dir or args.output / "build"
    build.mkdir(exist_ok=args.build_dir is not None)
    capture = {
        "status": "in_progress", "protocol": plan(), "mode": args.profile or args.execution_mode,
        "profile_arm": args.arm, "shapes": [args.shape] if args.shape else SHAPES,
        "software_and_device": device_metadata(torch, args, Path(training.__file__)),
    }
    receipt = args.output / "capture.json"
    write_json(receipt, capture)
    try:
        training.load_cuda_training(str(build.resolve()))
        ops = {arm: getattr(torch.ops.rmsnorm_training, op).default for arm, op in CUSTOM.items()}
        for shape in capture["shapes"]:
            run_shape(torch, args, ops, device, shape)
    except Exception as exc:
        write_json(receipt, {**capture, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    write_json(receipt, {**capture, "status": "completed"})


def validate_args(parser, args):
    if not args.output or not args.device:
        parser.error("--device and --output are required")
    if args.profile and (not args.arm or not args.shape):
        parser.error("profiling requires --arm and --shape")
    if args.arm and not args.profile:
        parser.error("--arm requires --profile")
    if args.profile == "direct" and args.arm not in CUSTOM:
        parser.error("direct profiling requires a custom arm")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-plan", action="store_true", help="emit the protocol and Nsight argv as JSON")
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--cuda-index", type=int, default=0)
    parser.add_argument("--output", type=Path, help="new capture directory")
    parser.add_argument("--build-dir", type=Path, help="reuse a local extension build directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=("autograd", "direct"), help="mark one warmed backward call with NVTX")
    mode.add_argument("--parity-only", dest="execution_mode", action="store_const",
                      const="parity_only", default="eager_retained_autograd",
                      help="recompute backward gradients in a fresh process")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--shape", choices=[f"{rows}x{width}" for rows, width in SHAPES])
    args = parser.parse_args(argv)
    if args.print_plan:
        return args
    validate_args(parser, args)
    if args.shape:
        args.shape = tuple(map(int, args.shape.split("x")))
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.print_plan:
        print(json.dumps(plan(), indent=2))
        return 0
    try:
        run(args)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError, AssertionError) as exc:
        print(f"backward comparison: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
