"""Unit tests for the QLoRA SFT data planner (stdlib only, no GPU or tokenizers)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runpod"))
from sft_common import (  # noqa: E402
    answer_for,
    eligible_bindings,
    make_messages,
    parse_mapping,
    plan_inference_chunks,
    plan_sft_chunks,
    render_chat,
)


class CharTokenizer:
    """One 'token' per Unicode code point, enough to exercise budget splitting."""

    def encode(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(ids=list(range(len(text))))


def _record(source: str, mappings: list[dict]) -> dict:
    return {"source": source, "mappings": mappings}


class SftPlanningTests(unittest.TestCase):
    def test_eligible_bindings_ignores_fields_missing_and_long_labels(self) -> None:
        source = (
            "local v0 = 1\n"
            "print(v0, obj.v9)\n"
            "local v1 = 'player'\n"
            "print(v1)\n"
        )
        record = _record(source, [
            {"placeholder": "v0", "original": "health", "bindingId": "l1"},
            {"placeholder": "v1", "original": "player", "bindingId": "l2"},
            {"placeholder": "v9", "original": "fieldName", "bindingId": "l3"},
            {"placeholder": "v8", "original": "neverSeen", "bindingId": "l4"},
            {"placeholder": "v7", "original": "x" * 49, "bindingId": "l5"},
        ])
        bindings = eligible_bindings(record)
        self.assertEqual([(p, label) for _, p, label in bindings],
                         [("v0", "health"), ("v1", "player")])
        self.assertEqual(source[bindings[0][0]:].split()[0], "v0")

    def test_answers_are_compact_json_in_first_declaration_order(self) -> None:
        bindings = [(4, "v0", "health"), (20, "v1", "player"), (50, "v2", "parts")]
        answer = answer_for(bindings, 0, 30)
        self.assertEqual(answer, '{"v0":"health","v1":"player"}')
        self.assertEqual(json.loads(answer), {"v0": "health", "v1": "player"})
        self.assertEqual(answer_for(bindings, 40, 60), '{"v2":"parts"}')

    def test_chunking_covers_every_target_once_and_obeys_budget(self) -> None:
        tokenizer = CharTokenizer()
        lines = []
        mappings = []
        for i in range(24):
            lines.append(f"local v{i} = 'player{i % 4}'\nprint(v{i}, game:GetService('Players'))\n\n")
            mappings.append({"placeholder": f"v{i}", "original": f"value{i}", "bindingId": f"l{i}"})
        source = "".join(lines)
        record = _record(source, mappings)
        bindings = eligible_bindings(record)
        chunks = plan_sft_chunks(source, bindings, tokenizer, max_seq_len=1800)
        self.assertGreater(len(chunks), 1)
        seen = []
        for chunk in chunks:
            self.assertLessEqual(chunk["token_count"], 1800)
            self.assertEqual(chunk["messages"][0]["role"], "system")
            self.assertEqual(chunk["messages"][1]["role"], "user")
            self.assertEqual(chunk["messages"][2]["role"], "assistant")
            self.assertEqual(chunk["messages"][1]["content"], source[chunk["start"]:chunk["end"]])
            self.assertEqual(chunk["messages"][2]["content"], chunk["answer"])
            seen.extend(json.loads(chunk["answer"]))
        self.assertCountEqual(seen, [placeholder for _, placeholder, _ in bindings])
        self.assertEqual(len(seen), len(set(seen)))

    def test_whole_small_file_is_one_example(self) -> None:
        source = "local v0 = 1\nprint(v0)\n"
        bindings = eligible_bindings(_record(source, [
            {"placeholder": "v0", "original": "count", "bindingId": "l1"},
        ]))
        chunks = plan_sft_chunks(source, bindings, CharTokenizer(), max_seq_len=2000)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["messages"][1]["content"], source)

    def test_inference_ranges_cover_source_without_labels(self) -> None:
        source = "x" * 80 + "\n" + "y" * 80 + "\n"
        ranges = plan_inference_chunks(source, CharTokenizer(), max_prompt_tokens=1400)
        self.assertGreater(len(ranges), 1)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(source))
        for (_, end), (next_start, _) in zip(ranges, ranges[1:]):
            self.assertEqual(end, next_start)

    def test_parse_mapping_accepts_fence_and_rejects_non_objects(self) -> None:
        self.assertEqual(parse_mapping('```json\n{"v0":"player"}\n```'), {"v0": "player"})
        self.assertEqual(parse_mapping("not json"), {})
        self.assertEqual(parse_mapping("[1, 2]"), {})
        self.assertEqual(parse_mapping('{"v0": 7, "v1": "part"}'), {"v1": "part"})

    def test_chat_rendering_has_generation_prefix(self) -> None:
        messages = make_messages("local v0 = 1", '{"v0":"count"}')
        full = render_chat(messages)
        prompt = render_chat(messages[:2], add_generation_prompt=True)
        self.assertTrue(full.startswith(prompt))
        self.assertIn('{"v0":"count"}<|im_end|>\n', full)


if __name__ == "__main__":
    unittest.main()
