"""Integration checks for the Python -> Lune -> parser binding bridge."""

from __future__ import annotations

import os
import shutil
import sys
import unittest
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(AI_ROOT / "src"))

from advent_ai.luau_bridge import LuneBridgeError, analyze_paths  # noqa: E402


@unittest.skipUnless(os.environ.get("ADVENT_LUNE") or shutil.which("lune"), "Lune is not installed")
class LuauBridgeTests(unittest.TestCase):
    def test_valid_source_returns_bindings_and_occurrences(self) -> None:
        path = FIXTURES / "luau_bridge_sample.lua"
        [record] = analyze_paths([path])
        self.assertTrue(record["ok"], record.get("error"))
        analysis = record["analysis"]
        self.assertEqual(analysis["bindingCount"], 3)
        self.assertEqual(analysis["occurrenceCount"], 7)
        names = sorted(binding["name"] for binding in analysis["bindings"])
        self.assertEqual(names, ["double", "v0", "v1"])
        self.assertTrue(all(binding["renamable"] for binding in analysis["bindings"]))

    def test_invalid_source_is_a_record_not_an_exception(self) -> None:
        [record] = analyze_paths([FIXTURES / "luau_bridge_invalid.lua"])
        self.assertFalse(record["ok"])
        self.assertEqual(record["stage"], "parse")
        self.assertIn("Parser.Parse failed", record["error"])

    def test_batching_preserves_order(self) -> None:
        paths = [
            FIXTURES / "luau_bridge_sample.lua",
            FIXTURES / "luau_bridge_invalid.lua",
            FIXTURES / "luau_bridge_sample.lua",
        ]
        records = analyze_paths(paths, batch_size=2)
        self.assertEqual([record["path"] for record in records], [str(path) for path in paths])
        self.assertEqual([record["ok"] for record in records], [True, False, True])

    def test_missing_lune_executable_is_reported(self) -> None:
        with self.assertRaises(LuneBridgeError):
            analyze_paths([FIXTURES / "luau_bridge_sample.lua"], lune="definitely-not-a-real-lune")


if __name__ == "__main__":
    unittest.main()

