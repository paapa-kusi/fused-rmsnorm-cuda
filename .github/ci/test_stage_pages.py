"""Verify Pages staging cleanup and destination ownership."""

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
