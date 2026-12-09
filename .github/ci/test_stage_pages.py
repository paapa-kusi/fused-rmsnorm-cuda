"""Verify Pages staging cleanup and destination ownership."""

import base64
import hashlib
import re
import sys
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import stage_pages


class StagePagesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.parent = Path(self.workspace.name) / "existing"
        self.parent.mkdir()
        self.destination = self.parent / "site"
        self.marker = self.parent / "keep.txt"
        self.marker.write_text("existing parent", encoding="utf-8")
        argv = patch.object(sys, "argv", ["stage_pages.py", str(self.destination)])
        argv.start()
        self.addCleanup(argv.stop)

    def test_failed_copy_removes_partial_site_and_allows_retry(self) -> None:
        with patch.object(stage_pages, "copyfile") as copy:

            def fail_second_copy(source: Path, target: Path) -> Path:
                copied = copyfile(source, target)
                if copy.call_count == 2:
                    raise OSError("injected copy failure")
                return copied

            copy.side_effect = fail_second_copy
            with self.assertRaisesRegex(OSError, "injected copy failure"):
                stage_pages.main()
            self.assertEqual(copy.call_count, 2)

        self.assertFalse(self.destination.exists())
        self.assertEqual(self.marker.read_text(encoding="utf-8"), "existing parent")
        stage_pages.main()
        self.assertTrue((self.destination / "index.html").is_file())
        self.assertTrue((self.destination / "showcase/dispatch-holdout.html").is_file())
        self.assertTrue((self.destination / "brand/index.html").is_file())
        self.assertTrue((self.destination / "showcase/brand/index.html").is_file())
        self.assertTrue(
            (
                self.destination
                / "showcase/brand-assets/fonts/instrument-sans-var.subset.woff2"
            ).is_file()
        )
        self.assertTrue((self.destination / "showcase/brand-motion.js").is_file())

    def test_published_html_has_early_policy_and_preserves_source(self) -> None:
        stage_pages.main()
        for name, source in stage_pages._collect_files().items():
            with self.subTest(name=name):
                target = self.destination / name
                if target.suffix != ".html":
                    self.assertEqual(target.read_bytes(), source.read_bytes())
                    continue
                staged = target.read_text(encoding="utf-8")
                inserted = re.search(
                    r'\n<meta http-equiv="Content-Security-Policy" content="([^"]+)">\n'
                    r'<meta name="referrer" content="no-referrer">\n',
                    staged,
                )
                assert inserted is not None
                policy = inserted[1]
                self.assertRegex(staged[: inserted.start()], r'<meta charset="utf-8">$')
                self.assertEqual(
                    staged[: inserted.start()] + staged[inserted.end() :],
                    source.read_text(encoding="utf-8"),
                )
                self.assertNotIn("'unsafe-inline'", policy)
                self.assertIn("connect-src 'none'", policy)
                self.assertIn("script-src-attr 'none'", policy)

        study = (self.destination / "showcase/fusion-crossover.html").read_text(
            encoding="utf-8"
        )
        for pattern in (r"<style>(.*?)</style>", r'style="([^"]+)"'):
            bodies = re.findall(pattern, study, re.S)
            self.assertTrue(bodies)
            for body in bodies:
                digest = base64.b64encode(hashlib.sha256(body.encode()).digest())
                self.assertIn(f"'sha256-{digest.decode()}'", study)
        self.assertIn("style-src-attr 'unsafe-hashes'", study)

    def test_staging_rejects_unsupported_resource_urls_before_copy(self) -> None:
        fixtures = (
            '<script src="http://example.test/library.js"></script>',
            '<link rel="stylesheet" href="https://example.test/base.css">',
            '<img src="//example.test/chart.png">',
            '<a href="ftp://example.test/report.csv">Report</a>',
            '<meta http-equiv="refresh" content="0; url=missing.html">',
            '<style>p { background: url("http://example.test/chart.png") }</style>',
        )
        page = self.parent / "fixture.html"
        for fixture in fixtures:
            with self.subTest(fixture=fixture):
                page.write_text(
                    '<!doctype html><html><head><meta charset="utf-8">' + fixture,
                    encoding="utf-8",
                )
                with (
                    patch.object(
                        stage_pages, "_collect_files", return_value={"index.html": page}
                    ),
                    patch.object(sys, "stderr"),
                    self.assertRaises(SystemExit) as failure,
                ):
                    stage_pages.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertFalse(self.destination.exists())

    def test_existing_destination_is_refused_without_copy_or_cleanup(self) -> None:
        self.destination.mkdir()
        index = self.destination / "index.html"
        index.write_text("existing index", encoding="utf-8")

        with patch.object(stage_pages, "copyfile") as copy:
            with self.assertRaises(FileExistsError):
                stage_pages.main()
            copy.assert_not_called()

        self.assertEqual(index.read_text(encoding="utf-8"), "existing index")
        self.assertEqual(list(self.destination.iterdir()), [index])
