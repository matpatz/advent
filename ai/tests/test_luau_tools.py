from __future__ import annotations

import os
import shutil
import sys
import unittest
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "luau_bridge_sample.lua"
sys.path.insert(0, str(AI_ROOT / "src"))

from advent_ai.luau_tools import (  # noqa: E402
    anonymize_paths, apply_suggestion_jobs, safe_apply_suggestion_jobs,
)


@unittest.skipUnless(os.environ.get("ADVENT_LUNE") or shutil.which("lune"), "Lune is not installed")
class LuauToolsTests(unittest.TestCase):
    def test_anonymize_avoids_existing_names_and_roundtrips_safely(self) -> None:
        [record] = list(anonymize_paths([FIXTURE]))
        self.assertTrue(record["ok"], record.get("error"))
        placeholders = [m["placeholder"] for m in record["mappings"]]
        self.assertEqual(len(placeholders), len(set(placeholders)))
        self.assertNotIn("v0", placeholders)  # fixture already contains v0
        self.assertIn("local v2 = 1", record["source"])
        # Map every original local back to its original spelling through Rename.
        suggestions = {
            m["bindingId"]: m["original"] for m in record["mappings"] if m.get("placeholder")
        }
        result = apply_suggestion_jobs([{"path": FIXTURE, "suggestions": suggestions}])[0]
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["source"], FIXTURE.read_text(encoding="utf-8"))

    def test_apply_rejects_invalid_identifier_and_collisions(self) -> None:
        invalid = apply_suggestion_jobs([{"path": FIXTURE, "suggestions": {"l1": "end"}}])[0]
        self.assertFalse(invalid["ok"])
        self.assertEqual(invalid["stage"], "plan")
        collision = apply_suggestion_jobs([{
            "path": FIXTURE, "suggestions": {"l1": "same", "l2": "same", "l3": "same"},
        }])[0]
        self.assertFalse(collision["ok"])
        self.assertIn(collision["stage"], {"plan", "validate"})
        self.assertEqual(collision["source"], FIXTURE.read_text(encoding="utf-8"))

    def test_only_renamable_bindings_get_placeholders(self) -> None:
        [record] = list(anonymize_paths([FIXTURE]))
        self.assertTrue(all("placeholder" in m for m in record["mappings"] if m["renamable"]))
        self.assertTrue(all("placeholder" not in m for m in record["mappings"] if not m["renamable"]))

    def test_safe_apply_keeps_a_validated_subset_of_colliding_names(self) -> None:
        result = safe_apply_suggestion_jobs([{
            "path": FIXTURE, "suggestions": {"l1": "same", "l2": "same", "l3": "same"},
        }])[0]
        self.assertTrue(result["ok"], result.get("error"))
        self.assertTrue(result["conflictResolutionUsed"])
        self.assertGreaterEqual(result["acceptedCount"], 1)
        self.assertLess(result["acceptedCount"], 3)
        self.assertEqual(len(result["changes"]), result["acceptedCount"])
        self.assertEqual(set(result["rejectedIds"]) | {c["bindingId"] for c in result["changes"]},
                         {"l1", "l2", "l3"})
        # The returned source must still parse under the authoritative pipeline.
        check = apply_suggestion_jobs([{"path": FIXTURE, "suggestions": {
            c["bindingId"]: c["to"] for c in result["changes"]}}])[0]
        self.assertTrue(check["ok"], check.get("error"))


if __name__ == "__main__":
    unittest.main()
