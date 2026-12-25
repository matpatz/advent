"""Checks that the initial package layout is importable and the key areas exist."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AI_ROOT.parent
sys.path.insert(0, str(AI_ROOT / "src"))

import advent_ai  # noqa: E402


class ScaffoldTests(unittest.TestCase):
    def test_package_imports(self) -> None:
        self.assertEqual(advent_ai.__version__, "0.0.0")

    def test_planned_subpackages_import(self) -> None:
        for name in ("corpus", "anonymize", "dataset", "model", "training", "inference", "evaluation"):
            with self.subTest(name=name):
                __import__(f"advent_ai.{name}")

    def test_existing_parser_is_still_here(self) -> None:
        for name in ("init.module.lua", "Raw.module.lua", "Syntax.module.lua"):
            self.assertTrue((REPO_ROOT / "Parser" / name).is_file(), name)

    def test_project_areas_exist(self) -> None:
        for relative in ("Renamer", "apps/cloudflare", "data", "artifacts", "docs"):
            self.assertTrue((REPO_ROOT / relative).is_dir(), relative)


if __name__ == "__main__":
    unittest.main()

