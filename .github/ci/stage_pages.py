"""Stage the static exhibit plus its explicitly allowlisted raw evidence."""

import argparse
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from posixpath import normpath
from shutil import copyfile, rmtree
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_FILES = (
    "brand-assets/favicon.svg",
    "brand-assets/fonts/OFL-InstrumentSans.txt",
    "brand-assets/fonts/OFL-JetBrainsMono.txt",
    "brand-assets/fonts/instrument-sans-var.subset.woff2",
    "brand-assets/fonts/jetbrains-mono-var.subset.woff2",
    "brand-assets/lockup.svg",
    "brand-assets/mark-mono.svg",
    "brand-assets/mark.svg",
    "brand-motion.css",
    "brand-motion.js",
    "brand.css",
    "brand/index.html",
    "dispatch-holdout.html",
    "explorer.html",
    "explorer.css",
    "explorer.js",
    "fusion-crossover.html",
    "index.html",
    "lab.js",
    "measured.html",
    "styles.css",
    "warp-intervention.html",
)
EVIDENCE_FILES = {
    "tesla-t4-colab-2026-12-06": (
        "backward-timings.csv",
        "decoder-timings.csv",
        "ncu/4096x8192-candidate_shuffle-eager-counters.csv",
        "ncu/4096x8192-candidate_vector-eager-counters.csv",
        "ncu/4096x8192-custom_fused-eager-counters.csv",
        "parity-exclusions.jsonl",
        "parity.jsonl",
        "receipt.json",
        "summary.csv",
        "timings.csv",
    ),
    "rtx2070-2026-12-03": (
        "capture.json",
        "timings-1.csv",
        "timings-2.csv",
        "timings-3.csv",
    ),
    "rtx2070-fp32-crossover-2026-12-06": (
        "run-2027.jsonl",
        "run-2028.jsonl",
        "run-2029.jsonl",
    ),
    "rtx2070-fp32-holdout-2026-12-06": (
        "dispatch-holdout-protocol.md",
        "holdout-2141.jsonl",
        "holdout-2142.jsonl",
        "holdout-2143.jsonl",
    ),
    "rtx2070-fp32-warp-2026-12-06": (
        "warp-variant-protocol.md",
        "warp-2211.jsonl",
        "warp-2212.jsonl",
        "warp-2213.jsonl",
    ),
}


class LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.urls.extend(
            value for name, value in attrs if name in {"href", "src"} and value
        )


def _collect_files() -> dict[str, Path]:
    files = {
        "index.html": ROOT / ".github/ci/pages-index.html",
        "brand/index.html": ROOT / ".github/ci/brand-index.html",
    }
    for name in SHOWCASE_FILES:
        path = f"showcase/{name}"
        files[path] = ROOT / path
    for directory, names in EVIDENCE_FILES.items():
        for name in names:
            path = f"evidence/{directory}/{name}"
            files[path] = ROOT / path
    return files


def _validate_files(files: dict[str, Path], parser: argparse.ArgumentParser) -> None:
    for name, source in files.items():
        if not source.is_file() or source.resolve() != source:
            parser.error(f"missing file or symlink in Pages allowlist: {source}")
        if not name.endswith(".html"):
            continue
        links = LinkCollector()
        links.feed(source.read_text(encoding="utf-8"))
        for url in links.urls:
            parsed = urlsplit(url)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            path = normpath(str(PurePosixPath(name).parent / unquote(parsed.path)))
            if path not in files:
                parser.error(f"{name} links outside the Pages allowlist: {url}")


def _copy_files(destination: Path, files: dict[str, Path]) -> None:
    # Keep creation outside the rollback so existing destinations stay untouched.
    destination.mkdir(parents=True)
    try:
        for name, source in files.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
    except BaseException:
        rmtree(destination)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    files = _collect_files()
    _validate_files(files, parser)
    check = subprocess.run(
        [sys.executable, "-B", ROOT / "showcase/build_explorer.py", "--check"],
        check=False,
    )
    if check.returncode:
        parser.error("benchmark explorer generation check failed")
    _copy_files(destination, files)


if __name__ == "__main__":
    main()
