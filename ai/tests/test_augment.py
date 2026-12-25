from __future__ import annotations

import gzip
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advent_ai.dataset.augment import augment_training_windows  # noqa: E402


class AugmentServiceDatasetTests(unittest.TestCase):
    def test_appends_only_service_train_windows_with_base_vocab(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            service = root / "service"
            out = root / "out"
            base.mkdir()
            service.mkdir()

            labels = ["DataStoreService", "store"]
            char_vocab = ["<pad>", "<bos>", "<eos>"] + sorted(set("".join(labels)))
            meta = {
                "format": "advent-windows-v0",
                "window_size": 64,
                "max_label_len": 48,
                "token_vocab": ["<pad>", "<unk>", "<mask>", "local", "=", "game", "getservice"],
                "char_vocab": char_vocab,
                "pad_id": 0, "unk_id": 1, "mask_id": 2,
                "pad_role": 7, "mask_role": 8,
                "identity_count": 255, "hash_buckets": 2048, "hash_dimensions": 4,
                "summary": {"splits": {"train": {"build": {
                    "files": 1, "windows": 1, "targets": 0, "tokens": 10,
                }}}},
            }
            (base / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with gzip.open(base / "train.pkl.gz", "wb") as handle:
                pickle.dump({"windows": [{"split": "train", "marker": "base"}], "split": "train"}, handle)
            (base / "val.pkl.gz").write_bytes(b"base-val")
            (base / "test.pkl.gz").write_bytes(b"base-test")

            train_sample = service / "train_sample.luau"
            val_sample = service / "val_sample.luau"
            train_sample.write_text("local DataStoreService = nil\n", encoding="utf-8")
            val_sample.write_text("local store = nil\n", encoding="utf-8")

            def record(path: Path) -> dict:
                return {
                    "ok": True,
                    "path": str(path.resolve()),
                    "source": (
                        'local v0 = game:GetService("DataStoreService")\n'
                        'local v1 = v0:GetDataStore("Players")\n'
                        "print(v1)\n"
                    ),
                    "mappings": [
                        {"bindingId": "l1", "original": "DataStoreService", "placeholder": "v0",
                         "renamable": True, "referenceCount": 2},
                        {"bindingId": "l2", "original": "store", "placeholder": "v1",
                         "renamable": True, "referenceCount": 1},
                    ],
                }

            with gzip.open(service / "cache.jsonl.gz", "wt", encoding="utf-8") as handle:
                handle.write(json.dumps(record(train_sample)) + "\n")
                handle.write(json.dumps(record(val_sample)) + "\n")
            splits = service / "splits.jsonl"
            splits.write_text(
                "\n".join(
                    [
                        json.dumps({"candidate_path": str(train_sample.resolve()), "selected": True, "split": "train"}),
                        json.dumps({"candidate_path": str(val_sample.resolve()), "selected": True, "split": "val"}),
                    ]
                ) + "\n",
                encoding="utf-8",
            )

            summary = augment_training_windows(base, splits, service / "cache.jsonl.gz", out)

            self.assertEqual(summary["service_files"], 1)
            self.assertEqual(summary["service_windows"], 1)
            self.assertEqual(summary["service_targets"], 2)
            self.assertEqual(summary["base_train_windows"], 1)
            self.assertEqual(summary["base_val_sha256"], summary["output_val_sha256"])
            self.assertEqual(summary["base_test_sha256"], summary["output_test_sha256"])
            self.assertEqual((out / "val.pkl.gz").read_bytes(), b"base-val")
            self.assertEqual((out / "test.pkl.gz").read_bytes(), b"base-test")

            with gzip.open(out / "train.pkl.gz", "rb") as handle:
                train = pickle.load(handle)
            self.assertEqual(len(train["windows"]), 2)
            self.assertEqual(train["windows"][0]["marker"], "base")
            targets = train["windows"][1]["targets"]
            self.assertEqual([target["label"] for target in targets], labels)
            self.assertTrue(all(target["in_char_vocab"] for target in targets))

            out_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            build = out_meta["summary"]["splits"]["train"]["build"]
            self.assertEqual(build["files"], 2)
            self.assertEqual(build["windows"], 2)
            self.assertEqual(build["targets"], 2)
            self.assertEqual(build["tokens"], 10 + summary["service_tokens"])
            self.assertIn("service_augmentation", out_meta["summary"])
            self.assertTrue((out / "augmentation_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
