from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advent_ai.dataset.curate import curate  # noqa: E402


class CurationTests(unittest.TestCase):
    def test_grouped_splits_keep_renamed_copies_together(self) -> None:
        scratch = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=scratch) as temp_dir:
            root = Path(temp_dir)
            sources = {
                "same_a.lua": "local player = 1\nprint(player + 2)\n",
                "same_b.lua": "local q = 1\nprint(q + 2)\n",  # identifier-renamed copy
                "other_c.lua": "local a, b = 1, 2\nreturn a * b\n",
                "other_d.lua": "local item = 10\nlocal total = item + 5\nprint(total)\n",
                "other_e.lua": "local cfg = {x = 1}\nfor i = 1, 3 do cfg.x += i end\nreturn cfg\n",
                "other_f.lua": "print('hello world')\nlocal msg = 'bye'\nreturn msg\n",
            }
            rows = []
            for name, source in sources.items():
                path = root / name
                path.write_text(source, encoding="utf-8")
                rows.append({
                    "ok": True, "hash_mismatch": False, "candidate_path": str(path),
                    "sha256_actual": hashlib.sha256(source.encode()).hexdigest(),
                    "final_url": "https://example.test/" + name, "source_url": "https://example.test/" + name,
                    "host": "example.test", "bytes": len(source.encode()), "quality": 9,
                    "renamable_count": 4, "binding_count": 4, "occurrence_count": 8, "file": name,
                })
            manifest = root / "audit.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            out = root / "out"
            summary = curate(manifest, out, salt="test", train_limit=10, val_files=10, test_files=10,
                             min_bindings=2, max_train_bindings=100)
            output = [json.loads(line) for line in (out / "splits.jsonl").read_text().splitlines()]
            by_name = {row["file"]: row for row in output}
            self.assertEqual(by_name["same_a.lua"]["group_id"], by_name["same_b.lua"]["group_id"])
            self.assertEqual(by_name["same_a.lua"]["assigned_split"],
                             by_name["same_b.lua"]["assigned_split"])
            # No group appears in more than one assigned split.
            group_splits: dict[str, set[str]] = {}
            for row in output:
                if row.get("group_id"):
                    group_splits.setdefault(row["group_id"], set()).add(row["assigned_split"])
            self.assertTrue(all(len(splits) == 1 for splits in group_splits.values()))
            self.assertEqual(summary["selected"]["train"]["files"]
                             + summary["selected"]["val"]["files"]
                             + summary["selected"]["test"]["files"], 6)


if __name__ == "__main__":
    unittest.main()
