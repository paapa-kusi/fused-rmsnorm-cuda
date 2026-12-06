"""Generate an auditable source-only file for a separately approved Colab job."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK_KEYS = frozenset({"torch", "torch_cuda", "vllm", "ninja"})
SOURCES = ("compare.py", "kernel.cu")
WRAPPER = r'''
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import textwrap
import time


def verify_bundle():
    for name, contents in SOURCE.items():
        if hashlib.sha256(contents).hexdigest() != MANIFEST["source_sha256"][name]:
            raise SystemExit("STOP: embedded source fingerprint mismatch: " + name)
    compile(SOURCE["compare.py"], "compare.py", "exec")


def run(argv, root, deadline):
    with subprocess.Popen(argv, cwd=root, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=max(0.01, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise SystemExit("STOP: local wall-time cap exceeded.") from None
        if process.returncode:
            raise SystemExit(f"STOP: comparison exited {process.returncode}: {stderr[-4000:]}")
        return stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", action="store_true", help="verify source and print manifest without any runtime calls")
    args = parser.parse_args()
    verify_bundle()
    if args.manifest:
        print(json.dumps(MANIFEST, sort_keys=True))
        return
    deadline = time.monotonic() + MANIFEST["execution_wall_seconds"]
    with tempfile.TemporaryDirectory(prefix="rmsnorm-production-") as folder:
        root = Path(folder)
        for name, contents in SOURCE.items():
            (root/name).write_bytes(contents)
        check = json.loads(run([sys.executable, "-B", "compare.py", "--check-runtime"], root, deadline))
        lock = MANIFEST["versions"]
        mismatch = [key for key, version in lock.items() if check.get(key) != version]
        if mismatch:
            raise SystemExit("STOP: approved dependency versions do not match runtime: " + ", ".join(mismatch))
        print("PREFLIGHT=" + json.dumps(check, sort_keys=True), flush=True)
        if MANIFEST["mode"] == "preflight":
            return
        result = run([sys.executable, "-B", "compare.py", "--run"], root, deadline)
        payload = result.encode("utf-8")
        print("RMSNORM_RESULT_SHA256=" + hashlib.sha256(payload).hexdigest())
        print("RMSNORM_RESULT_GZIP_BASE64_BEGIN")
        print("\n".join(textwrap.wrap(base64.b64encode(gzip.compress(payload, mtime=0)).decode("ascii"), 1024)))
        print("RMSNORM_RESULT_GZIP_BASE64_END")


if __name__ == "__main__":
    main()
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("preflight", "run"), default="preflight")
    parser.add_argument("--dependency-lock", type=Path)
    parser.add_argument("--wall-seconds", default=600, type=int, choices=range(60,901), metavar="60..900")
    args = parser.parse_args()
    if args.mode == "run" and not args.dependency_lock:
        parser.error("--mode run requires --dependency-lock with preflight-verified versions")
    versions = {"vllm": "0.20.1"}
    if args.dependency_lock:
        versions = json.loads(args.dependency_lock.read_text())
        if (not isinstance(versions, dict) or versions.keys() != LOCK_KEYS
                or any(not isinstance(v,str) or not v.strip() for v in versions.values())
                or versions["vllm"] != "0.20.1"):
            parser.error("dependency lock requires exact nonempty torch, torch_cuda, ninja and vllm=0.20.1")
    source = {name:(HERE/name).read_bytes() for name in SOURCES}
    manifest = {
        "mode": args.mode, "required_gpu": "NVIDIA L4 sm_89", "versions": versions,
        "execution_wall_seconds": args.wall_seconds, "uploads": sorted(SOURCES),
        "source_sha256": {name: hashlib.sha256(contents).hexdigest() for name,contents in source.items()},
    }
    payload = f"SOURCE = {source!r}\nMANIFEST = {manifest!r}\n{WRAPPER}"
    compile(payload, str(args.output), "exec")
    with args.output.open("x", encoding="utf-8") as output:
        output.write(payload)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
