from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advent_ai.inference.composition import build_composition_proposals
from advent_ai.naming import is_machine_generated_name


def _anon(source: str, bindings: list[tuple[str, str, str]]) -> dict:
    return {
        "source": source,
        "mappings": [
            {"bindingId": binding, "placeholder": placeholder, "original": original}
            for binding, placeholder, original in bindings
        ],
    }


class CompositionTests(unittest.TestCase):
    def test_receiver_plus_get_children(self) -> None:
        anon = _anon(
            "local v1 = v0:GetChildren()\n",
            [("l1", "v1", "children"), ("l2", "v0", "viewportSize")],
        )
        proposals = build_composition_proposals(
            anon, {"l1": "children", "l2": "viewportSize"},
        )
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].candidate, "viewportSizeChildren")
        self.assertEqual(proposals[0].receiver_binding_id, "l2")

    def test_property_and_string_arg_compositions(self) -> None:
        anon = _anon(
            "local v1 = v0.Health\nlocal v2 = v3:FindFirstChildOfClass(\"Humanoid\")\n",
            [("l1", "v1", "health"), ("l2", "v2", "humanoid"),
             ("l3", "v0", "humanoid"), ("l4", "v3", "char")],
        )
        proposals = build_composition_proposals(
            anon, {"l1": "health", "l2": "humanoid", "l3": "humanoid", "l4": "char"},
        )
        self.assertEqual(
            [proposal.candidate for proposal in proposals],
            ["humanoidHealth", "charHumanoid"],
        )

    def test_events_verbs_and_function_references_are_skipped(self) -> None:
        anon = _anon(
            "local v1 = v0.PlayerAdded\n"
            "local v2 = v0:Connect(function() end)\n"
            "local v3 = v0.FindFirstChildOfClass\n",
            [("l1", "v1", "added"), ("l2", "v2", "connection"),
             ("l3", "v3", "fn"), ("l4", "v0", "player")],
        )
        proposals = build_composition_proposals(
            anon, {"l1": "added", "l2": "connection", "l3": "fn", "l4": "player"},
        )
        self.assertEqual(proposals, [])

    def test_predicate_isa_becomes_is_tool(self) -> None:
        anon = _anon(
            "local v1 = v0:IsA(\"Tool\")\n",
            [("l1", "v1", "tool"), ("l2", "v0", "v")],
        )
        proposals = build_composition_proposals(anon, {"l1": "tool", "l2": "v"})
        self.assertEqual([proposal.candidate for proposal in proposals], ["isTool"])

    def test_decompiler_placeholder_receiver_is_not_used(self) -> None:
        anon = _anon(
            "local v1 = v0.Backpack\nlocal v2 = v0.Character\nlocal v3 = v0.IsA\n",
            [("l1", "v1", "backpack"), ("l2", "v2", "character"),
             ("l3", "v3", "check"), ("l4", "v0", "p1_0")],
        )
        proposals = build_composition_proposals(
            anon, {"l1": "backpack", "l2": "character", "l3": "check", "l4": "p1_0"},
        )
        self.assertEqual(proposals, [])

    def test_machine_generated_name_filter(self) -> None:
        for name in ("A_1", "C_12", "v12", "V4", "_3"):
            self.assertTrue(is_machine_generated_name(name), name)
        for name in ("player", "viewportSizeChildren", "TextButton_2", "part1", "_"):
            self.assertFalse(is_machine_generated_name(name), name)

    def test_live_receiver_names_make_the_child_compose_from_the_compound(self) -> None:
        # Regression: the old pipeline built every proposal from a stale name
        # snapshot, so the child's receiver promotion overwrote playerBackpack.
        anon = _anon(
            "local v1 = v0.Backpack\nlocal v2 = v1:GetChildren()\n",
            [("l1", "v1", "backpack"), ("l2", "v2", "children"), ("l3", "v0", "player")],
        )
        compositions = build_composition_proposals(
            anon,
            {"l1": "v5", "l2": "v7", "l3": "player"},
            base_names={"l1": "v5", "l2": "v7", "l3": "player"},
        )
        self.assertEqual(
            [proposal.candidate for proposal in compositions],
            ["playerBackpack", "playerBackpackChildren"],
        )
        self.assertEqual(compositions[0].depends_on, (("l3", "player"),))
        self.assertEqual(compositions[1].receiver_name, "playerBackpack")
        self.assertEqual(compositions[1].depends_on, (("l1", "playerBackpack"),))


if __name__ == "__main__":
    unittest.main()
