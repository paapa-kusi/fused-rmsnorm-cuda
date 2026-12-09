"""Stage the static exhibit plus its explicitly allowlisted raw evidence."""

import argparse
import base64
import hashlib
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from posixpath import normpath
from shutil import copyfile, rmtree
from urllib.parse import SplitResult, unquote, urlsplit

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


def _parse_url(url: str) -> SplitResult:
    if "\\" in url or any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError("invalid URL characters")
    try:
        return urlsplit(url)
    except ValueError:
        raise ValueError("invalid URL") from None


def _check_url(
    name: str, url: str, files: dict[str, Path], *, navigation: bool = False
) -> None:
    url = url.strip()
    parsed = _parse_url(url)
    if navigation and parsed.scheme == "https" and parsed.hostname:
        return
    if parsed.scheme or parsed.netloc or url.startswith("//"):
        raise ValueError("URL must be local or an HTTPS navigation link")
    if parsed.path:
        path = normpath(str(PurePosixPath(name).parent / unquote(parsed.path)))
        if path not in files:
            raise ValueError("local URL points outside the Pages allowlist")


def _check_css(name: str, css: str, files: dict[str, Path]) -> None:
    # The published styles use literal url() references and no imports or escapes.
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    if "\\" in css or re.search(r"@import\b|(?:image-set|image)\s*\(", css, re.I):
        raise ValueError("unsupported CSS resource syntax")
    for match in re.finditer(r"url\s*\(([^)]*)\)", css, re.I):
        _check_url(name, match[1].strip().strip("\"'"), files)


def _hash_sources(bodies: set[str]) -> list[str]:
    sources = []
    for body in bodies:
        digest = hashlib.sha256(body.encode("utf-8")).digest()
        sources.append(f"'sha256-{base64.b64encode(digest).decode('ascii')}'")
    return sorted(sources)


class PagePolicy(HTMLParser):
    def __init__(self, name: str, source: str, files: dict[str, Path]) -> None:
        super().__init__()
        self.name = name
        self.source = source
        self.files = files
        self.style_body: list[str] | None = None
        self.styles: set[str] = set()
        self.style_attributes: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        if len(values) != len(attrs):
            raise ValueError("duplicate HTML attribute")
        self._check_tag(tag, values)
        for name, value in values.items():
            self._check_attribute(tag, name, value)

    def _check_tag(self, tag: str, values: dict[str, str]) -> None:
        if tag in {"base", "embed", "frame", "iframe", "object"}:
            raise ValueError(f"unsupported HTML element: {tag}")
        if tag == "script" and not values.get("src"):
            if values.get("type", "").lower() != "application/json":
                raise ValueError("inline executable scripts are unsupported")
        if tag == "style":
            self.style_body = []
        if tag == "meta":
            self._check_meta(values)

    def _check_meta(self, values: dict[str, str]) -> None:
        if values.get("name", "").strip().lower() == "referrer":
            raise ValueError("referrer policy is generated during staging")
        directive = values.get("http-equiv", "").strip().lower()
        if not directive:
            return
        if directive != "refresh":
            raise ValueError("unsupported source http-equiv directive")
        redirect = re.fullmatch(r"0;\s*url=(\S+)", values.get("content", ""), re.I)
        if not redirect:
            raise ValueError("expected an immediate local redirect")
        _check_url(self.name, redirect[1], self.files)

    def _check_attribute(self, tag: str, name: str, value: str) -> None:
        if name.startswith("on") or name in {"srcdoc", "srcset", "imagesrcset", "ping"}:
            raise ValueError(f"unsupported HTML attribute: {name}")
        if name in {
            "href",
            "xlink:href",
            "src",
            "poster",
            "action",
            "formaction",
            "data",
            "background",
        }:
            _check_url(
                self.name, value, self.files, navigation=tag == "a" and name == "href"
            )
        if name == "style":
            _check_css(self.name, value, self.files)
            self.style_attributes.add(value)

    def handle_data(self, data: str) -> None:
        if self.style_body is not None:
            self.style_body.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "style" and self.style_body is not None:
            css = "".join(self.style_body)
            _check_css(self.name, css, self.files)
            self.styles.add(css)
            self.style_body = None

    def staged_html(self) -> str:
        # These pages start with a charset declaration in an explicit or implied head.
        head = re.match(
            r"<!doctype html>\s*<html(?:\s+[^<>]*)?>\s*(?:<head>\s*)?"
            r'<meta charset="utf-8">',
            self.source,
            re.I,
        )
        if head is None:
            raise ValueError("expected UTF-8 charset first in the page head")
        self.feed(self.source)
        self.close()
        style_sources = " ".join(["'self'", *_hash_sources(self.styles)])
        attribute_sources = "'none'"
        if self.style_attributes:
            attribute_sources = " ".join(
                ["'unsafe-hashes'", *_hash_sources(self.style_attributes)]
            )
        policy = (
            "default-src 'none'; base-uri 'none'; form-action 'none'; "
            "script-src 'self'; script-src-attr 'none'; "
            f"style-src {style_sources}; style-src-attr {attribute_sources}; "
            "img-src 'self'; font-src 'self'; connect-src 'none'"
        )
        meta = (
            f'\n<meta http-equiv="Content-Security-Policy" content="{policy}">\n'
            '<meta name="referrer" content="no-referrer">\n'
        )
        return self.source[: head.end()] + meta + self.source[head.end() :]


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


def _validate_files(
    files: dict[str, Path], parser: argparse.ArgumentParser
) -> dict[str, str]:
    html = {}
    for name, source in files.items():
        if not source.is_file() or source.resolve() != source:
            parser.error(f"missing file or symlink in Pages allowlist: {source}")
        try:
            if name.endswith(".html"):
                html[name] = PagePolicy(
                    name, source.read_text(encoding="utf-8"), files
                ).staged_html()
            elif name.endswith(".css"):
                _check_css(name, source.read_text(encoding="utf-8"), files)
        except ValueError as error:
            parser.error(f"{name}: {error}")
    return html


def _copy_files(
    destination: Path, files: dict[str, Path], html: dict[str, str]
) -> None:
    # Keep creation outside the rollback so existing destinations stay untouched.
    destination.mkdir(parents=True)
    try:
        for name, source in files.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in html:
                target.write_bytes(html[name].encode("utf-8"))
            else:
                copyfile(source, target)
    except BaseException:
        rmtree(destination)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    files = _collect_files()
    html = _validate_files(files, parser)
    check = subprocess.run(
        [sys.executable, "-B", ROOT / "showcase/build_explorer.py", "--check"],
        check=False,
    )
    if check.returncode:
        parser.error("benchmark explorer generation check failed")
    _copy_files(destination, files, html)


if __name__ == "__main__":
    main()
