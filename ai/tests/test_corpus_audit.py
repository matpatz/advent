"""Tests for the read-only corpus audit."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path
from uuid import uuid4

AI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_ROOT / "src"))

from advent_ai.corpus.audit import main, scan_source, summarize, write_report  # noqa: E402


class CorpusAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        # Keep scratch files in the workspace; some sandboxes deny the system temp dir.
        # Avoid tempfile.mkdtemp here: its restrictive Windows ACL is rejected by the
        # same sandbox that permits ordinary directories under the workspace.
        self._scratch = AI_ROOT / "tests" / f"_audit_tmp_{uuid4().hex}"
        self._scratch.mkdir()
        self.addCleanup(shutil.rmtree, self._scratch, ignore_errors=True)
        self.root = self._scratch / "corpus"
        (self.root / "nested").mkdir(parents=True)
        (self.root / "a.lua").write_bytes(b"local x = 1\nprint(x)\n")
        (self.root / "nested" / "same.lua").write_bytes(b"local x = 1\nprint(x)\n")
        (self.root / "other.luau").write_bytes(b"local y = 2\r\n")
        (self.root / "invalid.lua").write_bytes(b"\xff\xfe")
        (self.root / "ignored.txt").write_text("not source", encoding="utf-8")

    def test_scan_is_sorted_and_reads_only_requested_extensions(self) -> None:
        records = scan_source(self.root)
        self.assertEqual(
            [record.path for record in records],
            ["a.lua", "invalid.lua", "nested/same.lua", "other.luau"],
        )
        by_path = {record.path: record for record in records}
        self.assertEqual(by_path["a.lua"].lines, 2)
        self.assertEqual(by_path["other.luau"].lines, 1)
        self.assertFalse(by_path["invalid.lua"].valid_utf8)
        self.assertEqual(by_path["a.lua"].sha256, by_path["nested/same.lua"].sha256)

    def test_summary_finds_duplicate_content(self) -> None:
        summary = summarize(scan_source(self.root))
        self.assertEqual(summary["file_count"], 4)
        self.assertEqual(summary["unique_content_hashes"], 3)
        self.assertEqual(len(summary["duplicate_groups"]), 1)
        self.assertEqual(summary["flags"]["invalid_utf8"], 1)
        self.assertEqual(summary["flags"]["with_crlf"], 1)

    def test_cli_writes_manifest_and_summary(self) -> None:
        output = self._scratch / "report"
        self.assertEqual(main([str(self.root), "--out", str(output)]), 0)
        manifest_lines = (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(manifest_lines), 4)
        self.assertEqual(json.loads(manifest_lines[0])["path"], "a.lua")
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["file_count"], 4)

    def test_write_report_returns_both_paths(self) -> None:
        records = scan_source(self.root, (".lua",))
        output = self._scratch / "report"
        manifest, summary = write_report(records, summarize(records, (".lua",)), output)
        self.assertEqual(manifest, output / "manifest.jsonl")
        self.assertEqual(summary, output / "summary.json")

    def test_missing_source_is_an_error(self) -> None:
        with self.assertRaises(NotADirectoryError):
            scan_source(self.root / "missing")


if __name__ == "__main__":
    unittest.main()
