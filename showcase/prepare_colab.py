"""Create a source-only, auditable Colab CLI task without contacting Colab."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("rmsnorm.cu", "reference.hpp")
CAPABILITIES = {"T4": "7.5", "L4": "8.9", "A100": "8.0", "H100": "9.0"}
RUNNER = """
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile

def run(argv, cwd):
    result = subprocess.run(argv, cwd=cwd, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise SystemExit(f"{argv[0]} exited {result.returncode}: {result.stderr[-5000:]}")
    return result

def checked_device(output):
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 3:
        raise SystemExit("STOP: expected one GPU with name, driver and capability.")
    name, driver, capability = (value.strip() for value in rows[0])
    if EXPECTED_GPU not in re.split(r"[^A-Za-z0-9]+", name) or capability != EXPECTED_CAPABILITY or not driver:
        raise SystemExit(f"STOP: expected {EXPECTED_GPU} ({EXPECTED_CAPABILITY}), got {rows[0]!r}.")
    return {"name": name, "driver": driver, "capability": capability}

def fields(metadata, key):
    return [line.split("=", 1)[1] for line in metadata.splitlines() if line.startswith(key+"=")]

def check_parity(metadata, device, sm):
    if fields(metadata, "parity") != ["passed"] or fields(metadata, "device") != [device["name"]] or fields(metadata, "sm") != [sm]:
        raise SystemExit("STOP: harness parity or device metadata disagrees with preflight.")

def main():
    if not shutil.which("nvcc") or not shutil.which("nvidia-smi"):
        raise SystemExit("STOP: GPU or CUDA compiler missing.")
    with tempfile.TemporaryDirectory(prefix="rmsnorm-") as directory:
        root = Path(directory)
        device = checked_device(run(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"], root).stdout)
        sm = device["capability"].replace(".", "")
        arch = f"sm_{sm}"
        nvcc = run(["nvcc", "--version"], root).stdout
        if arch not in run(["nvcc", "--list-gpu-code"], root).stdout.split():
            raise SystemExit(f"STOP: installed nvcc cannot generate {arch}.")
        for filename, payload in SOURCES.items():
            if hashlib.sha256(payload).hexdigest() != HASHES[filename]:
                raise SystemExit(f"STOP: source fingerprint mismatch: {filename}")
            (root / filename).write_bytes(payload)
        run(["nvcc", "-std=c++17", "-O3", "-arch="+arch, "rmsnorm.cu", "-o", "rmsnorm"], root)
        parity = run([str(root / "rmsnorm")], root)
        check_parity(parity.stderr, device, sm)
        output = run([str(root / "rmsnorm"), "--bench"], root)
        check_parity(output.stderr, device, sm)
        if fields(output.stderr, "benchmark") != ["complete"] or len(output.stdout.splitlines()) != 241:
            raise SystemExit("STOP: expected a complete benchmark and 240 raw timing samples.")
        print("RMSNORM_RESULT=" + json.dumps({"device": device, "architecture": arch, "nvcc": nvcc,
             "source_sha256": HASHES, "parity_stdout": parity.stdout, "parity_stderr": parity.stderr,
             "timing_csv": output.stdout, "metadata": output.stderr}, sort_keys=True))


if __name__ == "__main__":
    main()
"""

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", choices=tuple(CAPABILITIES), required=True)
    args = parser.parse_args()
    source = {name: (ROOT / "src" / name).read_bytes() for name in SOURCES}
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in source.items()}
    module = (f"SOURCES = {source!r}\nHASHES = {hashes!r}\n"
              f"EXPECTED_GPU = {args.gpu!r}\nEXPECTED_CAPABILITY = {CAPABILITIES[args.gpu]!r}\n{RUNNER}")
    compile(module, str(args.output), "exec")
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(module)
    print(hashes)

if __name__ == "__main__":
    main()
