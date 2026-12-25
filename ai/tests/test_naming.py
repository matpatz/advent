"""Tests for user-selectable naming conventions."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_ROOT / "src"))

from advent_ai.naming import (  # noqa: E402
    NamingStyle,
    is_valid_luau_identifier,
    render_identifier,
    restyle_identifier,
    split_identifier,
)


class NamingStyleTests(unittest.TestCase):
    def test_style_labels_are_the_ui_values(self) -> None:
        self.assertEqual(NamingStyle.CAMEL_CASE.value, "camelCase")
        self.assertEqual(NamingStyle.PASCAL_CASE.value, "PascalCase")
        self.assertEqual(NamingStyle("camelCase"), NamingStyle.CAMEL_CASE)
        with self.assertRaises(ValueError):
            restyle_identifier("playerHealth", "kebabCase")

    def test_split_handles_camel_pascal_snake_and_acronyms(self) -> None:
        self.assertEqual(split_identifier("playerHealth"), ["player", "Health"])
        self.assertEqual(split_identifier("PlayerHealth"), ["Player", "Health"])
        self.assertEqual(split_identifier("player_health"), ["player", "health"])
        self.assertEqual(split_identifier("HTTPServer"), ["HTTP", "Server"])
        self.assertEqual(split_identifier("get2FAKey"), ["get2", "FA", "Key"])
        self.assertEqual(split_identifier("__player-health__"), ["player", "health"])
        self.assertEqual(split_identifier("player2"), ["player2"])

    def test_render_canonical_words_in_each_style(self) -> None:
        words = ["player", "health"]
        self.assertEqual(render_identifier(words, "camelCase"), "playerHealth")
        self.assertEqual(render_identifier(words, "PascalCase"), "PlayerHealth")
        self.assertEqual(render_identifier(words, "snake_case"), "player_health")
        self.assertEqual(render_identifier(words, "SCREAMING_SNAKE_CASE"), "PLAYER_HEALTH")
        # Input case from a tokenizer does not matter.
        self.assertEqual(render_identifier(["PLAYER", "Health"], "camelCase"), "playerHealth")

    def test_restyle_existing_identifiers(self) -> None:
        self.assertEqual(restyle_identifier("get_http_response", "camelCase"), "getHttpResponse")
        self.assertEqual(restyle_identifier("get_http_response", "PascalCase"), "GetHttpResponse")
        self.assertEqual(restyle_identifier("HTTPServer", "camelCase"), "httpServer")
        self.assertEqual(restyle_identifier("HTTPServer", "PascalCase"), "HttpServer")
        self.assertEqual(restyle_identifier("PlayerHealth", "camelCase"), "playerHealth")
        self.assertEqual(restyle_identifier("playerHealth", "PascalCase"), "PlayerHealth")
        self.assertEqual(restyle_identifier("whatever_name", "auto"), "whatever_name")

    def test_invalid_styles_and_words_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_identifier([], "camelCase")
        with self.assertRaises(ValueError):
            render_identifier(["player", "health!"], "camelCase")
        with self.assertRaises(ValueError):
            render_identifier(["player"], "auto")
        with self.assertRaises(ValueError):
            split_identifier("café")
        with self.assertRaises(TypeError):
            split_identifier(None)  # type: ignore[arg-type]

    def test_result_still_needs_identifier_validation(self) -> None:
        self.assertFalse(is_valid_luau_identifier(render_identifier(["2fa"], "camelCase")))
        self.assertFalse(is_valid_luau_identifier(render_identifier(["end"], "camelCase")))
        self.assertTrue(is_valid_luau_identifier(render_identifier(["end"], "PascalCase")))
        self.assertTrue(is_valid_luau_identifier("playerHealth"))
        self.assertFalse(is_valid_luau_identifier("player-health"))
        self.assertFalse(is_valid_luau_identifier("continue"))
        self.assertFalse(is_valid_luau_identifier("x" * 256))
        self.assertTrue(is_valid_luau_identifier("_index2"))


if __name__ == "__main__":
    unittest.main()

