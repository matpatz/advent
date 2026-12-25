from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advent_ai.review import ReviewRecord, append_review, make_review  # noqa: E402
from advent_ai.review.records import load_reviews  # noqa: E402


class ReviewRecordTests(unittest.TestCase):
    def test_accept_replace_require_chosen_name_and_reject_rejects_one(self) -> None:
        base = dict(source_sha256="abc", binding_id="l1", predicted_name="value")
        with self.assertRaises(ValueError):
            ReviewRecord(decision="accept", **base)
        with self.assertRaises(ValueError):
            ReviewRecord(decision="replace", **base)
        with self.assertRaises(ValueError):
            ReviewRecord(decision="reject", chosen_name="value", **base)
        record = make_review(decision="accept", chosen_name="value", **base)
        self.assertEqual(record.style, "auto")

    def test_append_roundtrip_keeps_version_fields(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp_dir:
            path = Path(temp_dir) / "reviews.jsonl"
            record = make_review(
                source_sha256="abc", binding_id="l1", predicted_name="value",
                decision="replace", chosen_name="item", reason="more concrete",
                checkpoint_sha256="checkpoint-hash", reviewed_at="2026-12-23T00:00:00+00:00",
            )
            append_review(path, record)
            [loaded] = load_reviews(path)
            self.assertEqual(loaded["decision"], "replace")
            self.assertEqual(loaded["chosen_name"], "item")
            self.assertEqual(loaded["checkpoint_sha256"], "checkpoint-hash")
            self.assertEqual(loaded["reviewed_at"], "2026-12-23T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
