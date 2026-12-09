"""Standalone L4 SM89 FP16 forward comparison for vendored vLLM v0.20.1 vs custom/PyTorch."""

import argparse
import csv
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = REPO_ROOT / "bench/third_party/vllm_rmsnorm"
PROTOCOL = "nvidia-l4-fp16-vllm-vendored-sm89-v1"
TARGET = "l4"
STORAGE = "float16"
ARM_NAME = "vllm_vendored_sm89"
BUILD_NAME = "rmsnorm_vllm_0201_sm89"
VLLM_OP_QUALIFIED = "rmsnorm_vllm_0201_sm75::fused_add_rms_norm"
EXPECTED_RUNNER_REV = "b33a78f02777308d3da3570ac56cdcb0dba553e1"
EXPECTED_RUNNER_SHA256 = "cbe22daa0154f0e839d0e4d4cee065bca0e2420b6537b4e71230d215318dbc2c"
PINNED_RUNNER_SOURCES = {
    "bench_roofline.py": EXPECTED_RUNNER_SHA256,
    "kernel.cu": "a6b3efa1bf341a5cdb69b14f9b75c449625ee34e8576302f37248b0ab49f08e3",
    "kernel_candidate.cu": "d9158c3c1a83b8193c1731ade5a1052514d17b707cdafe38a4c118b0ed0781c6",
}
DISTINCTION_NOTE = (
    "Separately labeled SM89 source build of vendored vLLM v0.20.1 CUDA kernels "
    "against the project's runtime PyTorch; distinct from vllm==0.20.1 wheel rows (vllm_cuda)."
)
CUDA_FLAGS_SM89 = (
    "-O3",
    "-gencode=arch=compute_89,code=sm_89",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-Xptxas=-v",
)
SHAPES = tuple((r, w) for r in (1, 16, 128, 1024, 4096) for w in (4096, 8192))


class StandaloneGuardError(RuntimeError):
    """Raised when L4 standalone vLLM preflight or provenance guards fail."""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise StandaloneGuardError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_vllm_check():
    return load_module("vllm_rmsnorm_check", VENDOR_DIR / "check.py")


def load_runner(runner_root, *, require_pin=False):
    root = (runner_root or REPO_ROOT).resolve()
    runner_path = root / "production/bench_roofline.py"
    if not runner_path.is_file():
        raise StandaloneGuardError(f"Missing runner script: {runner_path}")
    if require_pin:
        for filename, digest in PINNED_RUNNER_SOURCES.items():
            path = runner_path.with_name(filename)
            if not path.is_file() or sha256(path) != digest:
                raise StandaloneGuardError(f"{path} does not match pinned L4 runner {EXPECTED_RUNNER_REV}")
    runner = load_module("l4_bench_roofline", runner_path)
    if TARGET not in getattr(runner, "DEVICES", {}):
        raise StandaloneGuardError(
            f"{runner_path} lacks {TARGET!r} target; pass --runner-root pointing to {EXPECTED_RUNNER_REV}"
        )
    if require_pin and runner.SHAPES != SHAPES:
        raise StandaloneGuardError("Pinned L4 shape matrix differs")
    return root, runner, runner_path


def vendor_source_hashes(vllm_check):
    hashes = {
        "bench/l4_vllm_standalone.py": sha256(Path(__file__).resolve()),
        "bench/third_party/vllm_rmsnorm/check.py": sha256(VENDOR_DIR / "check.py"),
        "bench/third_party/vllm_rmsnorm/binding.cpp": sha256(VENDOR_DIR / "binding.cpp"),
        "bench/third_party/vllm_rmsnorm/UPSTREAM.sha256": sha256(VENDOR_DIR / "UPSTREAM.sha256"),
    }
    for rel, digest in vllm_check.verify_sources().items():
        hashes[f"bench/third_party/vllm_rmsnorm/upstream/{rel}"] = digest
    return hashes


def parse_cases(raw_cases):
    if not raw_cases:
        return list(range(len(SHAPES)))
    seen = set()
    selected = []
    for index in raw_cases:
        if not 0 <= index < len(SHAPES):
            raise StandaloneGuardError(f"Case index {index} out of range 0..{len(SHAPES) - 1}")
        if index in seen:
            raise StandaloneGuardError(f"Duplicate case index {index}")
        seen.add(index)
        selected.append(index)
    return selected


def installed_vllm_version():
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def standalone_plan(cases, runner_root=None):
    vllm_check = load_vllm_check()
    hashes = vendor_source_hashes(vllm_check)
    runner_meta = None
    runner_plan = None
    if runner_root is not None or _repo_supports_l4():
        root, runner, runner_path = load_runner(runner_root)
        runner_sha = sha256(runner_path)
        runner_meta = {
            "runner_root": str(root),
            "runner_bench_roofline_sha256": runner_sha,
            "matches_pinned_b33a78f": runner_sha == EXPECTED_RUNNER_SHA256,
            "runner_source_sha256": runner.source_hashes(),
        }
        runner_plan = runner.plan(TARGET, STORAGE)
    return {
        "protocol": PROTOCOL,
        "status": "plan only",
        "target": TARGET,
        "dtype": STORAGE,
        "arm_label": ARM_NAME,
        "build_name": BUILD_NAME,
        "build_origin": "vendored_v0.20.1_source_sm89",
        "distinction": DISTINCTION_NOTE,
        "vllm_wheel_install_permitted": False,
        "expected_runner_revision": EXPECTED_RUNNER_REV,
        "expected_runner_bench_roofline_sha256": EXPECTED_RUNNER_SHA256,
        "selected_cases": [
            {"case": i, "rows": SHAPES[i][0], "width": SHAPES[i][1]} for i in cases
        ],
        "cuda_flags_vllm_sm89": list(CUDA_FLAGS_SM89),
        "op_name": VLLM_OP_QUALIFIED,
        "source_sha256": hashes,
        "runner": runner_meta,
        "runner_plan": runner_plan,
    }


def _repo_supports_l4():
    runner_path = REPO_ROOT / "production/bench_roofline.py"
    if not runner_path.is_file():
        return False
    runner = load_module("l4_bench_roofline_probe", runner_path)
    return TARGET in getattr(runner, "DEVICES", {})


def _assert_vllm_wheel_unused():
    if os.getenv("VLLM_BATCH_INVARIANT") not in (None, "0"):
        raise StandaloneGuardError("VLLM_BATCH_INVARIANT must be unset or 0 for the matched vector arm")
    if "vllm" in sys.modules:
        raise StandaloneGuardError("vllm Python module must not be imported in standalone vendored runs")


def _has_cuda_kernel(torch):
    try:
        return torch._C._dispatch_has_kernel_for_dispatch_key(VLLM_OP_QUALIFIED, "CUDA")
    except RuntimeError as error:
        if str(error) == f"operator {VLLM_OP_QUALIFIED} does not exist":
            return False
        raise


def _require_cuobjdump(toolchain):
    nvcc_dir = Path(toolchain["nvcc"]).parent
    tool = shutil.which("cuobjdump", path=str(nvcc_dir)) or shutil.which("cuobjdump")
    if not tool:
        raise StandaloneGuardError("cuobjdump is required to verify the SM89 binary")
    return tool


def _check_cuobjdump(binary, toolchain, output_dir, runner):
    tool = _require_cuobjdump(toolchain)
    _, stdout = runner.command([tool, "--list-elf", str(binary)], output=output_dir / "cuobjdump-elf")
    elf_lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if any("sm_75" in line for line in elf_lines):
        raise StandaloneGuardError(f"Unexpected sm_75 cubin in {binary}: {elf_lines}")
    if not any("sm_89" in line for line in elf_lines):
        raise StandaloneGuardError(f"Expected sm_89 cubin in {binary}: {elf_lines}")
    return elf_lines


def build_vllm_sm89(output, runner_root):
    _, runner, _ = load_runner(runner_root, require_pin=True)
    import torch
    from torch.utils.cpp_extension import include_paths, load

    _assert_vllm_wheel_unused()
    runner.require_device(TARGET)
    toolchain = runner.require_toolchain(torch, target=TARGET)
    vllm_check = load_vllm_check()
    hashes = vllm_check.verify_sources()
    binding = VENDOR_DIR / "binding.cpp"
    binding_hash = sha256(binding)
    vllm_check._require_headers(include_paths())
    if _has_cuda_kernel(torch):
        raise StandaloneGuardError(f"{VLLM_OP_QUALIFIED} is already registered before standalone build")
    build_dir = output / "vllm-vendored-sm89-build"
    build_dir.mkdir()
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
    binary_path = load(
        name=BUILD_NAME,
        sources=[str(binding), str(VENDOR_DIR / "upstream/csrc/layernorm_kernels.cu")],
        build_directory=str(build_dir),
        with_cuda=True,
        extra_cflags=["-O3"],
        extra_cuda_cflags=list(CUDA_FLAGS_SM89),
        is_python_module=False,
        verbose=True,
    )
    binary = Path(binary_path).resolve()
    if vllm_check.verify_sources() != hashes or sha256(binding) != binding_hash:
        raise StandaloneGuardError("Vendored vLLM sources changed during build")
    if not _has_cuda_kernel(torch):
        raise StandaloneGuardError(f"{VLLM_OP_QUALIFIED} has no CUDA kernel registered after build")
    if not callable(torch.ops.rmsnorm_vllm_0201_sm75.fused_add_rms_norm.default):
        raise StandaloneGuardError(f"{VLLM_OP_QUALIFIED} default overload is not callable")
    elf_lines = _check_cuobjdump(binary, toolchain, build_dir, runner)
    identity = {
        "arm": ARM_NAME,
        "build_name": BUILD_NAME,
        "build_origin": "vendored_v0.20.1_source_sm89",
        "wheel_vllm_0201_used": False,
        "op_name": VLLM_OP_QUALIFIED,
        "op_namespace_note": (
            "Built from unchanged bench/third_party/vllm_rmsnorm/binding.cpp "
            "(TORCH_LIBRARY rmsnorm_vllm_0201_sm75) with sm_89 flags into rmsnorm_vllm_0201_sm89.so."
        ),
        "registered_cuda_kernel": True,
        "version": "0.20.1",
        "upstream_commit": vllm_check.REVISION,
        "upstream_sha256": hashes,
        "binding_sha256": binding_hash,
        "validation_sha256": sha256(VENDOR_DIR / "check.py"),
        "standalone_sha256": sha256(Path(__file__).resolve()),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_git_version": torch.version.git_version,
        "nvcc": toolchain["nvcc"],
        "nvcc_version": toolchain["nvcc_version"],
        "host_compiler": toolchain["host_compiler"],
        "host_compiler_version": toolchain["host_compiler_version"],
        "ninja": toolchain["ninja"],
        "ninja_version": toolchain["ninja_version"],
        "cuda_flags": list(CUDA_FLAGS_SM89),
        "torch_cuda_arch_list": "8.9",
        "batch_invariant_env": os.getenv("VLLM_BATCH_INVARIANT"),
        "binary": str(binary),
        "binary_sha256": sha256(binary),
        "cuobjdump_elf": elf_lines,
    }
    runner.write_json(build_dir / "module.json", identity)
    return identity


def load_and_verify_vllm_sm89(torch, output, runner, vllm_check):
    build_dir = (output / "vllm-vendored-sm89-build").resolve()
    identity = json.loads((build_dir / "module.json").read_text(encoding="utf-8"))
    binary = Path(identity["binary"]).resolve()
    if identity.get("build_name") != BUILD_NAME or binary.parent != build_dir or sha256(binary) != identity["binary_sha256"]:
        raise StandaloneGuardError("Standalone vendored vLLM SM89 binary provenance mismatch")
    _assert_vllm_wheel_unused()
    if _has_cuda_kernel(torch):
        raise StandaloneGuardError(f"{VLLM_OP_QUALIFIED} is already registered before loading {binary}")
    torch.ops.load_library(str(binary))
    if not _has_cuda_kernel(torch):
        raise StandaloneGuardError(f"{VLLM_OP_QUALIFIED} has no registered CUDA kernel after loading {binary}")
    op = torch.ops.rmsnorm_vllm_0201_sm75.fused_add_rms_norm.default
    if not callable(op):
        raise StandaloneGuardError(f"{VLLM_OP_QUALIFIED} default overload is not callable")
    report = vllm_check.smoke(torch, op, runner.Case)
    runner.write_json(output / "vllm-vendored-sm89-parity.json", report)
    if not report or not all(row["rounded_gate"] for row in report):
        raise StandaloneGuardError("Standalone vendored vLLM SM89 failed rounded eager/graph parity; see vllm-vendored-sm89-parity.json")
    return lambda x, r, w: op(x, r, w, runner.EPSILON), identity


def _run_selected_timings(torch, output, arms, eligibility, runner, cases):
    if cases == list(range(len(runner.SHAPES))):
        return runner.run_timings(torch, output, arms, eligibility, target=TARGET, storage=STORAGE)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    all_records, exclusions = [], []
    with (
        (output / "timings.jsonl").open("x", encoding="utf-8") as timing_log,
        torch.inference_mode(),
        torch.cuda.stream(stream),
    ):
        eviction = torch.arange(runner.eviction_bytes(TARGET) // 4, device="cuda", dtype=torch.int32)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record(stream)
        end.record(stream)
        stream.synchronize()
        for index in cases:
            rows, width = runner.SHAPES[index]
            case = runner.Case(torch, index, rows, width, stream, eviction, storage=STORAGE)
            identity = {"case": index, "rows": rows, "width": width}
            runner.append_jsonl(output / "inputs.jsonl", [{**identity, "seed": runner.SEED + index, "sha256": case.inputs()}])
            actions = runner._verified_actions(case, identity, arms, eligibility, output, exclusions)
            all_records.extend(runner._case_samples(case, identity, actions, stream, start, end, output, timing_log))
            del actions, case
    return runner.summarize(all_records), exclusions


def _standalone_parity_cases(parity_path):
    if not parity_path.is_file():
        return set()
    records = (json.loads(line) for line in parity_path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {row["case"] for row in records if row["method"] == ARM_NAME}


def _record_standalone_shape_eligibility(output, eligibility, exclusions, cases):
    passed = _standalone_parity_cases(output / "parity.jsonl")
    excluded = {row["case"]: row for row in exclusions if row["method"] == ARM_NAME}
    observations = {
        index: {"case": index, "rows": SHAPES[index][0], "width": SHAPES[index][1],
                "method": ARM_NAME, "status": "eligible_in_both_modes"} for index in passed
    }
    observations.update(excluded)
    shape_rows = [observations[index] for index in cases if index in observations]
    arm = eligibility[ARM_NAME]
    arm["shape_eligibility"] = shape_rows
    if shape_rows:
        (output / "arm-shape-eligibility.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in shape_rows),
            encoding="utf-8",
        )
    if passed:
        arm["status"] = "partially_evaluated" if excluded else "evaluated"
    else:
        arm["status"] = "excluded_all_shapes"


def _validate_timed_cases(output, summary, cases):
    path = output / "parity.jsonl"
    records = path.read_text(encoding="utf-8").splitlines() if path.is_file() else ()
    tested = {(row["case"], row["mode"]) for row in map(json.loads, records) if row["method"] == ARM_NAME}
    timed = {(row["case"], row["mode"]) for row in summary if row["method"] == ARM_NAME}
    complete = {(case, mode) for case in cases for mode in ("eager", "graph")}
    if timed != tested or not timed <= complete:
        raise StandaloneGuardError("vLLM timing coverage disagrees with parity coverage")
    return timed == complete


def _build_origin_label(method):
    if method == ARM_NAME:
        return "vendored_v0.20.1_source_sm89"
    if method == "torch_native":
        return "pytorch_runtime_native"
    return f"project_custom_sm89@{EXPECTED_RUNNER_REV}"


def _export_csvs(output, summary):
    timings_jsonl = output / "timings.jsonl"
    if timings_jsonl.is_file():
        rows = [json.loads(line) for line in timings_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            with (output / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    fields = (
        "protocol", "case", "rows", "width", "mode", "method", "build_origin",
        "samples", "unresolved", "p50_us", "p95_us", "p99_us", "estimated_interface_gb_s_at_p50",
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            rows, width = SHAPES[row["case"]]
            writer.writerow({
                "protocol": PROTOCOL, "rows": rows, "width": width,
                "build_origin": _build_origin_label(row["method"]), **row,
            })


def check_runtime(runner_root):
    root, runner, runner_path = load_runner(runner_root, require_pin=True)
    vllm_check = load_vllm_check()
    hashes = vendor_source_hashes(vllm_check)
    torch, device = runner.require_device(TARGET)
    toolchain = runner.require_toolchain(torch, target=TARGET)
    _require_cuobjdump(toolchain)
    from torch.utils.cpp_extension import include_paths

    vllm_check._require_headers(include_paths())
    _assert_vllm_wheel_unused()
    runner_sha = sha256(runner_path)
    return {
        "status": "runtime metadata checked",
        "protocol": PROTOCOL,
        "runner_root": str(root),
        "runner_bench_roofline_sha256": runner_sha,
        "matches_pinned_b33a78f": runner_sha == EXPECTED_RUNNER_SHA256,
        "device": device,
        "toolchain": toolchain,
        "cuda_flags_vllm_sm89": list(CUDA_FLAGS_SM89),
        "batch_invariant_env": os.getenv("VLLM_BATCH_INVARIANT"),
        "installed_vllm_wheel": installed_vllm_version(),
        "vllm_wheel_imported": False,
        "source_sha256": hashes,
    }


def _native_arm(torch, runner):
    def native(x, r, w):
        r.add_(x)
        y = torch.nn.functional.rms_norm(r, (x.shape[-1],), weight=w, eps=runner.EPSILON)
        if y.dtype != x.dtype:
            raise runner.ParityError(f"Torch RMSNorm returned {y.dtype}; expected {x.dtype}")
        x.copy_(y)

    return native


def _build_extensions(output, root, runner, runner_path, env):
    for source in ("kernel.cu", "kernel_candidate.cu"):
        name = runner.BUILD_NAMES[source]
        runner.command(
            [sys.executable, "-B", str(runner_path), "--_build-extension", source, "--output", output, "--device", TARGET],
            output=output / f"{name}-build", env=env, timeout=600,
        )
    runner.command(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--_build-vllm-sm89", "--output", output, "--runner-root", root],
        output=output / "vllm-vendored-sm89-build", env=env, timeout=600,
    )


def run_live(output, runner_root, cases):
    root, runner, runner_path = load_runner(runner_root, require_pin=True)
    vllm_check = load_vllm_check()
    output.mkdir()
    frozen_runner = runner.plan(TARGET, STORAGE)
    frozen_standalone = standalone_plan(cases, root)
    runner_hashes_before = runner.source_hashes()
    standalone_hashes_before = vendor_source_hashes(vllm_check)
    runner.write_json(output / "invocation.json", {
        "pid": os.getpid(), "argv": list(sys.orig_argv), "cwd": str(Path.cwd()),
        "utc": runner.utc_now(), "plan": frozen_runner, "standalone_plan": frozen_standalone,
    })
    try:
        torch, device = runner.require_device(TARGET)
        toolchain = runner.require_toolchain(torch, logs=output, target=TARGET)
        _assert_vllm_wheel_unused()
        runner_sha = sha256(runner_path)
        runner.write_json(output / "runtime.json", {
            "protocol": PROTOCOL, "runner_root": str(root),
            "runner_bench_roofline_sha256": runner_sha, "matches_pinned_b33a78f": runner_sha == EXPECTED_RUNNER_SHA256,
            "device": device, "toolchain": toolchain, "cuda_flags_vllm_sm89": list(CUDA_FLAGS_SM89),
            "batch_invariant_env": os.getenv("VLLM_BATCH_INVARIANT"),
            "installed_vllm_wheel": installed_vllm_version(), "vllm_wheel_imported": False,
        })
        before = runner.telemetry(device, output / "nvidia-smi-before")
        env = {**os.environ, "TORCH_CUDA_ARCH_LIST": "8.9"}
        _build_extensions(output, root, runner, runner_path, env)
        arms = runner.custom_arms(output)
        arms["torch_native"] = _native_arm(torch, runner)
        vllm_arm, identity = load_and_verify_vllm_sm89(torch, output, runner, vllm_check)
        arms[ARM_NAME] = vllm_arm
        eligibility = {
            ARM_NAME: {
                "status": "preflight_passed", "build_origin": "vendored_v0.20.1_source_sm89",
                "wheel_vllm_0201_used": False, "distinction": DISTINCTION_NOTE,
                "identity": identity, "reference": "rounded direct CUDA contract; Python-native gate recorded separately",
            }
        }
        runner.write_json(output / "arm-eligibility.json", eligibility)
        summary, exclusions = _run_selected_timings(torch, output, arms, eligibility, runner, cases)
        _record_standalone_shape_eligibility(output, eligibility, exclusions, cases)
        after = runner.telemetry(device, output / "nvidia-smi-after")
        if runner.source_hashes() != runner_hashes_before or vendor_source_hashes(vllm_check) != standalone_hashes_before:
            raise StandaloneGuardError("Benchmark or vendored vLLM sources changed while timing")
        complete = _validate_timed_cases(output, summary, cases)
        _export_csvs(output, summary)
        receipt = {
            "status": "completed" if complete and not exclusions else "incomplete",
            "protocol": PROTOCOL, "runner_protocol": frozen_runner["protocol"],
            "origin": "physical-run", "build_origin": "vendored_v0.20.1_source_sm89",
            "distinction": DISTINCTION_NOTE, "vllm_wheel_imported": False,
            "installed_vllm_wheel": installed_vllm_version(), "selected_cases": cases, "pid": os.getpid(),
            "runner_root": str(root), "runner_bench_roofline_sha256": runner_sha,
            "matches_pinned_b33a78f": runner_sha == EXPECTED_RUNNER_SHA256,
            "device": device, "toolchain": toolchain, "clock_snapshots": {"before": before, "after": after},
            "arm_eligibility": eligibility, "parity_exclusions": exclusions,
            "timing_summary": summary, "source_sha256": {**standalone_hashes_before, "runner": runner_hashes_before},
        }
        runner.write_json(output / "receipt.json", receipt)
        return receipt
    except Exception:
        (output / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-plan", action="store_true", help="print protocol JSON without importing Torch (default)")
    mode.add_argument("--check-runtime", action="store_true", help="verify L4 SM89 device, compiler, and vendored source state")
    mode.add_argument("--run", action="store_true", help="build sm_89 extensions, verify parity, and run L4 FP16 forward timings")
    mode.add_argument("--_build-vllm-sm89", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--runner-root", type=Path, help=f"checkout of verified L4 runner ({EXPECTED_RUNNER_REV})")
    parser.add_argument("--output", type=Path, help="new output directory, required for --run")
    parser.add_argument("--cases", type=int, nargs="+", help="optional subset of shape indices (0..9, e.g. 9 for 4096x8192)")
    args = parser.parse_args(argv)
    if bool(args.output) != bool(args.run or args._build_vllm_sm89):
        parser.error("--run requires --output and --output requires --run")
    if args.cases and (args.check_runtime or args._build_vllm_sm89):
        parser.error("--cases applies to --print-plan or --run")
    if args.output:
        args.output = args.output.absolute()
    if args.run and args.output.exists():
        parser.error(f"refusing to reuse output directory that already exists: {args.output}")
    return args


def main(argv=None):
    args = _parse_args(argv)
    try:
        cases = parse_cases(args.cases)
        if args._build_vllm_sm89:
            result = build_vllm_sm89(args.output, args.runner_root)
        elif args.check_runtime:
            result = check_runtime(args.runner_root)
        elif args.run:
            receipt = run_live(args.output, args.runner_root, cases)
            result = {
                "status": receipt["status"], "protocol": receipt["protocol"],
                "receipt": str(args.output / "receipt.json"),
                "parity_exclusions": len(receipt["parity_exclusions"]),
                "arm_status": receipt["arm_eligibility"][ARM_NAME]["status"],
            }
        else:
            result = standalone_plan(cases, args.runner_root)
        print(json.dumps(result, indent=2, allow_nan=False))
        return {"incomplete": 4}.get(result.get("status"), 0)
    except StandaloneGuardError as error:
        print(f"runtime gate: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        if type(error).__name__ == "GuardError":
            print(f"runtime gate: {error}", file=sys.stderr)
            return 2
        if type(error).__name__ == "ParityError":
            print(f"parity gate: {error}", file=sys.stderr)
            return 4
        print(f"benchmark failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
