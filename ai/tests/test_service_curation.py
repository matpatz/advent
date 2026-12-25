from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advent_ai.corpus.service_curation import (  # noqa: E402
    ServiceCurationError,
    assign_group_splits,
    build_service_samples,
    collect_markdown_candidates,
    ensure_service_train_coverage,
    extract_lua_blocks,
    load_api_signatures,
    service_member_usage,
    service_names_in,
)


class ServiceCurationExtractionTests(unittest.TestCase):
    def test_extract_reads_labeled_fences_and_heading_context(self) -> None:
        text = "\n".join(
            [
                "# Saving data",
                "",
                "## First example",
                "```lua title=\"Server script\"",
                "local DataStoreService = game:GetService(\"DataStoreService\")",
                "```",
                "",
                "```python",
                "not = lua",
                "```",
                "",
                "## Second example",
                "```luau",
                "local MemoryStoreService = game:GetService(\"MemoryStoreService\")",
                "```",
            ]
        )
        blocks = extract_lua_blocks(
            text,
            source_kind="guide_docs",
            source_file="cloud/save.md",
            source_url="https://example.test/save",
        )
        self.assertEqual(len(blocks), 2)
        self.assertEqual([block["doc_title"] for block in blocks], ["Saving data", "Saving data"])
        self.assertEqual([block["section"] for block in blocks], ["First example", "Second example"])
        self.assertIn('GetService("DataStoreService")', blocks[0]["code"])
        self.assertTrue(blocks[0]["code"].endswith("\n"))

    def test_service_names_support_get_and_find_service(self) -> None:
        code = "\n".join(
            [
                "local A = game:GetService('Players')",
                'local B = game:FindService("MemoryStoreService")',
                'local text = "GetService(\\"NotAService\\")"',
            ]
        )
        self.assertEqual(service_names_in(code), ["MemoryStoreService", "Players"])

    def test_member_usage_captures_properties_events_and_methods(self) -> None:
        code = "\n".join(
            [
                'local RunService = game:GetService("RunService")',
                'local Lighting = game:GetService("Lighting")',
                "RunService.Heartbeat:Connect(function(dt)",
                "    Lighting.ClockTime = Lighting.ClockTime + dt",
                "end)",
                "RunService:IsServer()",
                'game:GetService("PointsService").PointsAwarded:Connect(function() end)',
                'local Player = game:GetService("Players").LocalPlayer',
                "-- Players.PlayerRemoving:Connect(function() end)",
            ]
        )
        usage = service_member_usage(code)
        self.assertEqual(usage["RunService"]["connected_events"], ["Heartbeat"])
        self.assertEqual(usage["RunService"]["methods"], ["IsServer"])
        self.assertEqual(usage["Lighting"]["properties"], ["ClockTime"])
        self.assertEqual(usage["PointsService"]["connected_events"], ["PointsAwarded"])
        self.assertEqual(usage["Players"]["properties"], ["LocalPlayer"])
        # The local returning LocalPlayer is not a Players alias, and the
        # commented-out connection must not count.
        self.assertNotIn("Player", usage)
        self.assertEqual(usage["Players"]["connected_events"], [])
        self.assertNotIn("PlayerRemoving", usage["Players"]["connected_events"])

    def test_member_usage_omits_services_with_no_direct_member(self) -> None:
        usage = service_member_usage(
            'local DataStoreService = game:GetService("DataStoreService")\nprint("ready")\n'
        )
        self.assertEqual(usage, {})

    def test_api_signatures_disambiguate_method_references_from_properties(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            api = Path(temp) / "API-Dump.txt"
            api.write_text(
                "Class BadgeService : Instance [NotCreatable] [Service]\n"
                "\tFunction BadgeService:AwardBadgeAsync(userId: number): () [Yields]\n"
                "Class Players : Instance [NotCreatable] [Service]\n"
                "\tProperty Players.LocalPlayer: Player [ReadOnly]\n"
                "\tEvent Players.PlayerAdded(player: Player)\n"
                "\tEvent Players.PlayerRemoving(player: Player)\n",
                encoding="utf-8",
            )
            signatures = load_api_signatures(api)
        code = "\n".join(
            [
                'local BadgeService = game:GetService("BadgeService")',
                "pcall(BadgeService.AwardBadgeAsync, BadgeService, 1)",
                'local Players = game:GetService("Players")',
                "Players.PlayerAdded:Connect(function() end)",
                "-- Players.PlayerRemoving:Connect(function() end)",
                "local me = Players.LocalPlayer",
            ]
        )
        usage = service_member_usage(code, signatures)
        self.assertEqual(usage["BadgeService"]["methods"], ["AwardBadgeAsync"])
        self.assertEqual(usage["BadgeService"]["properties"], [])
        self.assertEqual(usage["Players"]["connected_events"], ["PlayerAdded"])
        self.assertEqual(usage["Players"]["properties"], ["LocalPlayer"])

    def test_class_docs_must_have_service_tag(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            classes = root / "classes"
            classes.mkdir()
            (classes / "GoodService.md").write_text(
                "---\nname: GoodService\ntags:\n  - Service\nsummary: \"x\"\n---\n"
                "# GoodService\n```lua\nlocal GoodService = game:GetService(\"GoodService\")\n```\n",
                encoding="utf-8",
            )
            (classes / "NotAService.md").write_text(
                "---\nname: NotAService\ntags:\n  - NotCreatable\nsummary: \"x\"\n---\n"
                "# NotAService\n```lua\nlocal NotAService = game:GetService(\"NotAService\")\n```\n",
                encoding="utf-8",
            )
            candidates, _ = collect_markdown_candidates(None, classes)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["service_class"], "GoodService")


class ServiceCurationBuildTests(unittest.TestCase):
    @staticmethod
    def _fake_analyzer(paths, **_kwargs):
        records = []
        for path in paths:
            code = Path(path).read_text(encoding="utf-8")
            if "BROKEN" in code:
                records.append({"ok": False, "stage": "parse", "error": "synthetic failure"})
            else:
                records.append(
                    {"ok": True, "analysis": {"bindings": [{"renamable": True}]}}
                )
        return records

    def test_build_deduplicates_validates_and_writes_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            classes = root / "classes"
            docs = root / "repo" / "content" / "en-us"
            classes.mkdir(parents=True)
            docs.mkdir(parents=True)
            (root / "repo" / "LICENSE-CODE").write_text(
                "Copyright (c) synthetic\n", encoding="utf-8"
            )
            (classes / "AlphaService.md").write_text(
                "---\nname: AlphaService\ntags:\n  - Service\nsummary: \"x\"\n---\n"
                "# AlphaService\n## Code Samples\n"
                "```lua\n"
                "local AlphaService = game:GetService(\"AlphaService\")\n"
                "local alphaThing = AlphaService:GetThing()\n"
                "print(alphaThing)\n"
                "```\n",
                encoding="utf-8",
            )
            (docs / "guide.md").write_text(
                "# Guide\n## Copy\n"
                "```lua\n"
                "local   AlphaService = game:GetService('AlphaService')\n"
                "local alphaThing = AlphaService:GetThing()\n"
                "print(alphaThing)\n"
                "```\n"
                "## Beta\n"
                "```lua\n"
                "local BetaService = game:GetService(\"BetaService\")\n"
                "local betaValue = BetaService:GetValue()\n"
                "print(betaValue)\n"
                "```\n"
                "## Failure\n"
                "```lua\n"
                "local BrokenService = game:GetService(\"BrokenService\")\n"
                "BROKEN\n```\n",
                encoding="utf-8",
            )
            out = root / "out"
            summary = build_service_samples(
                docs,
                classes,
                out,
                val_fraction=0.2,
                test_fraction=0.2,
                salt="test-salt",
                min_code_chars=10,
                analyzer=self._fake_analyzer,
            )

            self.assertEqual(summary["counts"]["accepted"], 2)
            self.assertEqual(summary["counts"]["normalized_duplicates"], 1)
            self.assertEqual(summary["counts"]["rejected"], {"parse_or_analyze_error": 1})
            self.assertEqual(summary["counts"]["distinct_services"], 2)
            self.assertIn("BetaService", summary["services"])
            self.assertEqual(
                (out / "LICENSE-CODE").read_text(encoding="utf-8"),
                "Copyright (c) synthetic\n",
            )

            samples = [
                json.loads(line)
                for line in (out / "samples.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(samples), 2)
            by_service = {row["services"][0]: row for row in samples}
            alpha = by_service["AlphaService"]
            self.assertTrue(alpha["also_at"])
            self.assertEqual(alpha["also_at"][0]["source_url"], "https://create.roblox.com/docs/en-us/guide.md")
            self.assertTrue(alpha["has_service_member"])
            self.assertEqual(
                alpha["service_members"]["AlphaService"]["methods"], ["GetThing"]
            )
            self.assertEqual(summary["member_usage"]["samples_with_service_member"], 2)
            for row in samples:
                code_path = out / row["code_path"]
                self.assertTrue(code_path.is_file())
                self.assertIn("game:GetService(", code_path.read_text(encoding="utf-8"))

            split_rows = [
                json.loads(line)
                for line in (out / "splits.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            group_splits = {}
            for row in split_rows:
                self.assertTrue(row["selected"])
                self.assertTrue(Path(row["candidate_path"]).is_file())
                group_splits.setdefault(row["group_id"], set()).add(row["split"])
            self.assertTrue(all(len(values) == 1 for values in group_splits.values()))
            self.assertTrue((out / "summary.json").is_file())

    def test_group_split_is_deterministic_and_never_crosses_shapes(self) -> None:
        records = [{"shape_sha256": f"shape-{index}"} for index in range(200)]
        first = assign_group_splits(
            records, salt="tests", val_fraction=0.2, test_fraction=0.2
        )
        second = assign_group_splits(
            records, salt="tests", val_fraction=0.2, test_fraction=0.2
        )
        self.assertEqual(first, second)
        self.assertEqual(set(first), {record["shape_sha256"] for record in records})
        self.assertTrue(all(split in {"train", "val", "test"} for split in first.values()))
        with self.assertRaises(ServiceCurationError):
            assign_group_splits(records, salt="tests", val_fraction=0.5, test_fraction=0.5)

    def test_train_coverage_rescue_keeps_whole_groups_together(self) -> None:
        records = [
            {"shape_sha256": "small", "services": ["RareService"]},
            {"shape_sha256": "shared", "services": ["RareService", "OtherService"]},
            {"shape_sha256": "other", "services": ["OtherService"]},
        ]
        original = {"small": "test", "shared": "val", "other": "train"}
        adjusted, rescues = ensure_service_train_coverage(records, original)
        self.assertEqual(adjusted["small"], "test")
        self.assertEqual(adjusted["shared"], "train")
        self.assertEqual(rescues, [
            {"service": "RareService", "group_id": "shared", "previous_split": "val"}
        ])
        self.assertEqual(len(adjusted), len(original))


if __name__ == "__main__":
    unittest.main()
