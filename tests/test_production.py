"""Protocol tests without torch, CUDA, third-party installs or network."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("production_compare", ROOT/"production"/"compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def fixture():
    return [{"case": case, "mode": mode, "method": method, "order": pos, "round": rd,
             "us_per_call": {"vllm_cuda": 2, "custom_fused": 1.5,
                             "custom_split": 3, "torch_composed": 4}[method]}
            for case in range(len(compare.shapes())) for mode in compare.MODES for rd in range(compare.ROUNDS)
            for pos, method in enumerate(compare.order(case, mode, rd))]


class ProtocolTest(unittest.TestCase):
    def test_preflight_cli_needs_no_packages(self):
        command = [sys.executable, "-B", str(ROOT/"production"/"compare.py"), "--print-plan"]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout), json.loads(json.dumps(compare.plan())))
        plan = json.loads(result.stdout)
        self.assertEqual({case["width"] for case in plan["matrix"]}, {3584, 4096})
        self.assertEqual({case["epsilon"] for case in plan["matrix"]}, {1e-5, 1e-6})
        self.assertEqual(plan["vllm"]["version"], "0.20.1")
        self.assertEqual(plan["source_sha256"]["kernel.cu"], compare.fingerprint(ROOT/"production"/"kernel.cu"))

    def test_records_fail_closed_and_do_not_pool_modes(self):
        data = fixture()
        compare.validate_records(reversed(data))
        self.assertEqual(len(data), 1600)
        self.assertEqual(len(compare.summarize(data)), 80)
        self.assertEqual(len(compare.paired_comparison(data)), 60)
        for row in compare.paired_comparison(data):
            if row["method"] == "custom_fused":
                self.assertAlmostEqual(row["median_vllm_over_method"], 4/3)
                self.assertEqual(row["batches_faster_than_vllm"], 20)
        for records in (data[:-1], data+[data[0]],
                        [{**data[0], "us_per_call":float("nan")}]+data[1:],
                        [{**data[0], "order":-1}]+data[1:]):
            with self.assertRaises(ValueError):
                compare.validate_records(records)

class ExtensionNvccTest(unittest.TestCase):
    """CPU-only: fake CUDA_HOME and a stub runner; no torch, nvcc or GPU is invoked."""

    def setUp(self):
        import tempfile
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name)/"cuda"
        self.nvcc = self.home/"bin"/"nvcc"
        self.nvcc.parent.mkdir(parents=True)
        self.nvcc.write_text("#!/bin/sh\nexit 1\n")  # placeholder; never executed
        self.nvcc.chmod(0o755)

    def runner(self, release="12.4", codes="sm_80\nsm_86\nsm_89\nsm_90"):
        calls = []
        def run(args):
            calls.append(args)
            if args[0] == str(self.nvcc):
                return {"--version": f"Cuda compilation tools, release {release}, V{release}.131",
                        "--list-gpu-code": codes}[args[1]]
            if args[0] == "nvidia-smi":
                return "TEST_ONLY"
            raise AssertionError(f"unexpected executable: {args}")
        return run, calls

    def test_accepts_matching_extension_nvcc(self):
        run, calls = self.runner()
        result = compare.extension_nvcc(str(self.home), "12.4", run)
        self.assertEqual(result["nvcc_path"], str(self.nvcc))
        self.assertTrue(calls and all(call[0] == str(self.nvcc) for call in calls))

    def test_fails_closed_before_compile(self):
        cases = [
            (None, "12.4", self.runner()[0], "CUDA_HOME is unset"),
            (str(self.home/"absent"), "12.4", self.runner()[0], "missing or not executable"),
            (str(self.home), "12.1", self.runner()[0], "does not match torch.version.cuda"),
            (str(self.home), "12.4", self.runner(release="11.8")[0], "does not match torch.version.cuda"),
            (str(self.home), None, self.runner()[0], "does not match torch.version.cuda"),
            (str(self.home), "12.4", self.runner(codes="sm_80\nsm_86\nsm_890")[0], "cannot target sm_89"),
        ]
        for home, torch_cuda, run, error in cases:
            with self.subTest(error=error, home=home, torch_cuda=torch_cuda):
                with self.assertRaisesRegex(ValueError, error):
                    compare.extension_nvcc(home, torch_cuda, run)
        self.nvcc.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "missing or not executable"):
            compare.extension_nvcc(str(self.home), "12.4", self.runner()[0])

    def test_runtime_uses_cpp_extension_cuda_home_not_path_nvcc(self):
        import types
        from unittest import mock
        extension = types.ModuleType("torch.utils.cpp_extension")
        extension.CUDA_HOME = str(self.home)
        utils = types.ModuleType("torch.utils")
        utils.cpp_extension = extension
        torch = types.ModuleType("torch")
        torch.utils, torch.__version__ = utils, "TEST_ONLY"
        torch.version = types.SimpleNamespace(cuda="12.4")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                           get_device_name=lambda i: "NVIDIA L4",
                                           get_device_capability=lambda i: (8, 9))
        versions = types.SimpleNamespace(version=lambda name: {"vllm": "0.20.1"}.get(name, "TEST_ONLY"))
        run, calls = self.runner()
        modules = {"torch": torch, "torch.utils": utils, "torch.utils.cpp_extension": extension}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(compare, "packages", versions), \
                mock.patch.object(compare, "command", run):
            report = compare.runtime(torch)
            self.assertEqual(report["nvcc_path"], str(self.nvcc))
            self.assertNotIn(["nvcc", "--list-gpu-code"], calls)
            torch.version.cuda = "12.1"
            with self.assertRaisesRegex(ValueError, "does not match torch.version.cuda"):
                compare.runtime(torch)


class ColabPackageTest(unittest.TestCase):
    def test_exact_source_manifest_and_run_lock(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder)/"preflight.py"
            command = [sys.executable, "-B", str(ROOT/"production"/"package_colab.py")]
            staging = json.loads(subprocess.check_output(command+[str(package)], text=True))
            printed = json.loads(subprocess.check_output([sys.executable, "-B", str(package), "--manifest"], text=True))
            self.assertEqual(staging, printed)
            self.assertEqual(staging["source_sha256"], compare.plan()["source_sha256"])
            self.assertEqual(staging["uploads"], ["compare.py","kernel.cu"])
            self.assertEqual(staging["required_gpu"], "NVIDIA L4 sm_89")
            no_lock = subprocess.run(command+[str(Path(folder)/"run.py"),"--mode","run"], capture_output=True, text=True)
            self.assertNotEqual(no_lock.returncode, 0)
            self.assertIn("requires --dependency-lock", no_lock.stderr)
            lock = Path(folder)/"lock.json"
            versions = {"torch":"TEST_ONLY", "torch_cuda":"TEST_ONLY", "ninja":"TEST_ONLY", "vllm":"0.20.1"}
            lock.write_text(json.dumps(versions))
            task = Path(folder)/"run.py"
            supplied = json.loads(subprocess.check_output(command+[str(task),"--mode","run","--dependency-lock",str(lock)],text=True))
            self.assertEqual(versions, supplied["versions"])
            self.assertEqual(compile(task.read_text(),str(task),"exec").co_filename, str(task))

class CapturedResultTest(unittest.TestCase):
    """Explicitly fabricated envelope; never a Colab performance result."""

    def setUp(self):
        import base64
        from hashlib import sha256
        import gzip
        self.base64 = base64
        self.sha256 = sha256
        self.gzip = gzip
        self.plan = compare.normalize(compare.plan()) if hasattr(compare,"normalize") else json.loads(json.dumps(compare.plan()))
        self.versions = {"torch":"test-only", "torch_cuda":"test-only",
                         "vllm":compare.VLLM["version"], "ninja":"test-only"}
        self.manifest = {"mode":"run", "required_gpu":"NVIDIA L4 sm_89", "versions":self.versions,
                         "execution_wall_seconds":600, "uploads":["compare.py","kernel.cu"],
                         "source_sha256":self.plan["source_sha256"]}
        hardware = {**self.versions, "name":"NVIDIA L4", "capability":[8,9],
                    "nvcc":"test-only", "gpu_record":"test-only","python":"test-only","platform":"test-only"}
        self.preflight = {**hardware,"operator_schema":"_C::fused_add_rms_norm(Tensor(a!) input)"}
        records = fixture()
        self.receipt = {"status":"completed","plan":self.plan,"hardware":hardware,"records":records,
                        "summary":compare.summarize(records),"versus_vllm":compare.paired_comparison(records),
                        "parity":[{"case":case,"method":method,"mode":mode,"max_abs":0.0,
                                   "max_tolerance_fraction":0.0,"residual_exact":True}
                                  for case in range(len(compare.shapes())) for method in compare.METHODS
                                  for mode in compare.MODES]}

    def transcript(self,digest=None):
        raw = json.dumps(self.receipt).encode()
        encoded = self.base64.b64encode(self.gzip.compress(raw,mtime=0)).decode()
        return "\n".join(("PREFLIGHT="+json.dumps(self.preflight),
                          "RMSNORM_RESULT_SHA256="+(digest or self.sha256(raw).hexdigest()),
                          "RMSNORM_RESULT_GZIP_BASE64_BEGIN",encoded,"RMSNORM_RESULT_GZIP_BASE64_END"))

    def run_validator(self,text):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            log,manifest = (Path(folder)/name for name in ("log.txt","manifest.json"))
            log.write_text(text)
            manifest.write_text(json.dumps(self.manifest))
            return subprocess.run([sys.executable,"-B",str(ROOT/"production"/"validate_colab.py"),
                                   str(log),"--manifest",str(manifest)],text=True,capture_output=True)

    def test_validates_and_labels_fabricated_protocol_receipt(self):
        result = self.run_validator(self.transcript())
        self.assertEqual(result.returncode,0,result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"],"validated_supplied_l4_capture")
        self.assertEqual(report["timing_samples"],1600)
        self.assertEqual(report["parity_records"],80)
        self.assertEqual(len(report["versus_vllm"]),60)
        self.assertIn("does not authenticate",report["limitations"][0])

    def test_fails_closed_on_checksum_parity_summary_and_hardware(self):
        checks = [
            (self.transcript("0"*64),"checksum mismatch"),
            (self.transcript()+self.transcript(),"Expected one preflight"),
        ]
        self.receipt["parity"][0]["max_tolerance_fraction"]=1.2
        checks.append((self.transcript(),"Normalized error"))
        self.receipt["parity"][0]["max_tolerance_fraction"]=0.0
        self.receipt["summary"][0]["median_us"]=0.01
        checks.append((self.transcript(),"summary disagrees"))
        self.receipt["summary"]=compare.summarize(self.receipt["records"])
        self.preflight["torch"]="mismatched"
        checks.append((self.transcript(),"disagree with preflight"))
        for text,error in checks:
            with self.subTest(error=error):
                result = self.run_validator(text)
                self.assertEqual(result.returncode,2,result.stderr)
                self.assertFalse(result.stdout)
                self.assertIn(error,result.stderr)
