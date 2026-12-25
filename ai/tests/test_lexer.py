from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advent_ai.lexer import lex, normalized_fingerprint, token_hash_ids  # noqa: E402
from advent_ai.dataset.curate import shape_fingerprint  # noqa: E402


class LexerTests(unittest.TestCase):
    def test_comments_do_not_leak_and_newlines_are_collapsed(self) -> None:
        tokens = lex("local x = 1 -- secretPlayer\n\n--[[ moreSecret ]]\nreturn x")
        texts = [token.text for token in tokens]
        self.assertNotIn("secretPlayer", texts)
        self.assertNotIn("moreSecret", texts)
        kinds = [token.kind for token in tokens]
        self.assertNotIn("comment", kinds)
        # Blank lines and a line comment between statements collapse to one delimiter.
        self.assertEqual(sum(kind == "newline" for kind in kinds), 1)

    def test_strings_become_evidence_words_not_binding_masks(self) -> None:
        tokens = lex('local x = game:GetService("Players").LocalPlayer')
        string_words = [token.key for token in tokens if token.kind == "string"]
        self.assertEqual(string_words, ["players"])
        self.assertTrue(any(token.text == "LocalPlayer" and token.kind == "field" for token in tokens))

    def test_normalized_fingerprint_ignores_comments_whitespace_and_case(self) -> None:
        left = "local Foo = 1 -- hi\nprint(Foo)"
        right = "LOCAL foo=1\nprint( foo ) -- different"
        self.assertEqual(normalized_fingerprint(left), normalized_fingerprint(right))

    def test_shape_fingerprint_ignores_local_renames_but_keeps_fields(self) -> None:
        left = "local player = game:GetService('Players')\nprint(player.Name)"
        right = "local q = game:GetService('Players')\nprint(q.Name)"
        self.assertEqual(shape_fingerprint(lex(left)), shape_fingerprint(lex(right)))
        changed = "local player = game:GetService('Players')\nprint(player.Value)"
        self.assertNotEqual(shape_fingerprint(lex(left)), shape_fingerprint(lex(changed)))

    def test_hash_ids_are_stable_nonzero(self) -> None:
        first = token_hash_ids("player")
        self.assertEqual(first, token_hash_ids("player"))
        self.assertEqual(len(first), 4)
        self.assertTrue(all(0 < value < 2048 for value in first))


if __name__ == "__main__":
    unittest.main()
