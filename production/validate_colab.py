"""Decode a captured Colab timing receipt and validate before summarizing."""
import argparse
import base64
from hashlib import sha256
import io
import gzip
import json
from math import isfinite
from pathlib import Path
import re

import compare

START = "RMSNORM_RESULT_GZIP_BASE64_BEGIN"
STOP = "RMSNORM_RESULT_GZIP_BASE64_END"
DIGEST = "RMSNORM_RESULT_SHA256="
PREFLIGHT = "PREFLIGHT="
MAX_COMPRESSED = 500_000
MAX_JSON = 2_000_000
LOCK_KEYS = {"torch","torch_cuda","vllm","ninja"}
RECORD_FIELDS = {"case","mode","round","order","method","us_per_call"}
PARITY_FIELDS = {"case","method","mode","max_abs","max_tolerance_fraction","residual_exact"}


def normalize(value):
    return json.loads(json.dumps(value, allow_nan=False))


def strict_json(value):
    def dictionary(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = item
        return result

    def invalid(_):
        raise ValueError("Invalid non-finite JSON value")

    return json.loads(value, object_pairs_hook=dictionary, parse_constant=invalid)


def parity_records(entries):
    if not isinstance(entries, list):
        raise ValueError("Expected parity records list")
    expected = {(i,m,d) for i in range(len(compare.shapes())) for m in compare.METHODS for d in compare.MODES}
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() != PARITY_FIELDS:
            raise ValueError("Unexpected parity record fields")
        key = (entry["case"],entry["method"],entry["mode"])
        if type(key[0]) is not int or key not in expected:
            raise ValueError(f"Unexpected or duplicate parity record: {key}")
        expected.remove(key)
        err, fraction = entry["max_abs"], entry["max_tolerance_fraction"]
        if entry["residual_exact"] is not True or type(err) not in (int,float) or not isfinite(err) or err < 0:
            raise ValueError(f"Bad residual or absolute parity record: {key}")
        # Float rounding in the FP32 diagnostic fraction can be just above one.
        if type(fraction) not in (int,float) or not isfinite(fraction) or not 0 <= fraction <= 1.000001:
            raise ValueError(f"Normalized error exceeds reported tolerance: {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} parity records")


def evidence_lines(text):
    lines = text.splitlines()
    preflight = [line[len(PREFLIGHT):] for line in lines if line.startswith(PREFLIGHT)]
    digest = [line[len(DIGEST):] for line in lines if line.startswith(DIGEST)]
    if len(preflight) != 1 or len(digest) != 1 or not re.fullmatch(r"[0-9a-f]{64}", digest[0]) or lines.count(START) != 1 or lines.count(STOP) != 1:
        raise ValueError("Expected one preflight, manifest checksum and timing envelope")
    start,end = lines.index(START),lines.index(STOP)
    if start >= end - 1:
        raise ValueError("Empty or reversed timing envelope")
    encoded = "".join(lines[start+1:end])
    if len(encoded) > MAX_COMPRESSED * 4 // 3 or not re.fullmatch(r"[A-Za-z0-9+/=]+", encoded):
        raise ValueError("Invalid or oversized compressed timing envelope")
    with gzip.GzipFile(fileobj=io.BytesIO(base64.b64decode(encoded,validate=True))) as stream:
        data = stream.read(MAX_JSON+1)
    if len(data) > MAX_JSON or sha256(data).hexdigest() != digest[0]:
        raise ValueError("Timing payload checksum mismatch or oversized payload")
    return strict_json(preflight[0]), strict_json(data), digest[0]


def validate(text, manifest):
    expected_plan = normalize(compare.plan())
    versions = manifest.get("versions", {})
    if (manifest.get("mode") != "run" or manifest.get("required_gpu") != "NVIDIA L4 sm_89"
            or manifest.get("source_sha256") != expected_plan["source_sha256"]
            or manifest.get("uploads") != ["compare.py","kernel.cu"]
            or type(manifest.get("execution_wall_seconds")) is not int
            or not 60 <= manifest["execution_wall_seconds"] <= 900
            or not isinstance(versions,dict) or versions.keys() != LOCK_KEYS
            or any(not isinstance(v,str) or not v.strip() for v in versions.values())
            or versions["vllm"] != compare.VLLM["version"]):
        raise ValueError("Expected exact staged run manifest and dependency lock")
    preflight, receipt, digest = evidence_lines(text)
    if not isinstance(preflight,dict) or not isinstance(receipt,dict) or receipt.get("status") != "completed" or receipt.get("plan") != expected_plan:
        raise ValueError("Wrong protocol, source, or completion state")
    hardware = receipt.get("hardware")
    if (not isinstance(hardware,dict) or hardware.get("name") != "NVIDIA L4" or hardware.get("capability") != [8,9]
            or any(hardware.get(k) != v for k,v in versions.items())
            or any(not hardware.get(k) for k in ("gpu_record","nvcc","python","platform"))
            or any(preflight.get(field) != value for field,value in hardware.items())
            or "_C::fused_add_rms_norm(" not in str(preflight.get("operator_schema",""))):
        raise ValueError("GPU, environment, or verified CUDA dispatch disagree with preflight and lock")
    parity_records(receipt.get("parity"))
    entries = receipt.get("records")
    if not isinstance(entries,list):
        raise ValueError("Expected raw timing records list")
    for row in entries:
        if (not isinstance(row,dict) or row.keys() != RECORD_FIELDS
                or any(type(row[k]) is not int for k in ("case","round","order"))
                or type(row["us_per_call"]) not in (int,float) or not isinstance(row["method"],str)
                or not isinstance(row["mode"],str)):
            raise ValueError("Malformed timing record")
    compare.validate_records(entries)
    summary = compare.summarize(entries)
    comparison = compare.paired_comparison(entries)
    if receipt.get("summary") != summary or receipt.get("versus_vllm") != comparison:
        raise ValueError("Submitted summary disagrees with recomputed raw timings")
    return {"status":"validated_supplied_l4_capture", "checksum_sha256":digest,
            "hardware":hardware,"protocol":expected_plan["protocol"],
            "source_sha256":expected_plan["source_sha256"],"timing_samples":len(entries),
            "parity_records":len(receipt["parity"]),"summary":summary,"versus_vllm":comparison,
            "limitations":["One supplied same-device process capture. This consistency check does not authenticate where it ran.",
                           "No publication claim before same-stack rerun and comparison. No end-to-end latency claim."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript",type=Path)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    try:
        if args.transcript.stat().st_size > MAX_JSON*4:
            raise ValueError("Oversized Colab transcript")
        manifest = strict_json(args.manifest.read_text())
        if not isinstance(manifest,dict):
            raise ValueError("Expected staged manifest JSON object")
        result = validate(args.transcript.read_text(),manifest)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x",encoding="utf-8") as stream:
                stream.write(output+"\n")
        else:
            print(output)
    except (OSError,ValueError,TypeError,KeyError,EOFError) as exc:
        parser.exit(2,f"STOP: {exc}\n")


if __name__ == "__main__":
    main()
