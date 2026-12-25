from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    import torch
    from advent_ai.model.context_bag import (
        ContextBagConfig, ContextBagRenamer, target_features, collate_bags,
    )
except ImportError:  # optional training dependency
    np = None
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class ContextBagTests(unittest.TestCase):
    def test_features_are_bounded_and_ignore_mask_neighbours(self) -> None:
        window = {
            "length": 8,
            "input_ids": np.asarray([10, 11, 2, 12, 13, 14, 15, 16]),
            "roles": np.asarray([1, 1, 8, 2, 1, 0, 4, 3]),
            "targets": [],
        }
        target = {"positions": [2], "reference_count": 2, "function_depth": 1,
                  "loop_depth": 0, "is_const": False}
        features = target_features(window, target, buckets=128)
        self.assertTrue(features)
        self.assertTrue(all(0 <= value < 128 for value in features))
        # Seven context tokens remain after ignoring the declaration position; + structural.
        self.assertEqual(len(features), 8)
        self.assertEqual(features, target_features(window, target, buckets=128))

    def test_model_forward_shapes(self) -> None:
        config = ContextBagConfig(buckets=128, dim=16, num_labels=7, dropout=0.0)
        model = ContextBagRenamer(config)
        indices, offsets = collate_bags([[1, 2, 3], [4, 5], [6]])
        logits = model(indices, offsets)
        self.assertEqual(tuple(logits.shape), (3, 7))
        self.assertTrue(torch.isfinite(logits).all())

    def test_feature_version_two_adds_mask_and_pair_evidence(self) -> None:
        window = {
            "length": 8,
            "input_ids": np.asarray([10, 11, 2, 12, 13, 14, 15, 16]),
            "roles": np.asarray([1, 1, 8, 2, 1, 0, 4, 3]),
            "targets": [],
        }
        target = {"positions": [2], "reference_count": 2, "function_depth": 1,
                  "loop_depth": 0, "is_const": False}
        v1 = target_features(window, target, buckets=512, feature_version=1)
        v2 = target_features(window, target, buckets=512, feature_version=2)
        self.assertGreater(len(v2), len(v1))
        self.assertTrue(all(0 <= value < 512 for value in v2))

    def test_target_kind_features_cover_function_and_loop_parameters(self) -> None:
        from advent_ai.model.context_bag import target_binding_kind, target_features

        vocab = [
            "<pad>", "<unk>", "<mask>", "function", "foo", "(", ")", "for",
            ",", "in", "do", "end",
        ]
        ids = np.asarray([3, 4, 5, 2, 8, 2, 6, 7, 2, 8, 2, 9, 2, 10, 11], dtype=np.int16)
        window = {
            "input_ids": ids, "roles": np.zeros(len(ids), dtype=np.int8),
            "length": len(ids), "targets": [],
        }
        cases = [
            (3, ("param", 0)), (5, ("param", 1)),
            (8, ("loop_key", 0)), (10, ("loop_val", 1)),
        ]
        for position, expected in cases:
            target = {"positions": [position], "reference_count": 1,
                      "function_depth": 1, "loop_depth": 0, "is_const": False}
            self.assertEqual(target_binding_kind(window, target, vocab), expected)
            v3 = target_features(window, target, buckets=512, feature_version=3,
                                 token_vocab=vocab)
            v4 = target_features(window, target, buckets=512, feature_version=4,
                                 token_vocab=vocab)
            self.assertGreater(len(v4), len(v3))
            self.assertTrue(all(0 <= value < 512 for value in v4))

    def test_topk_ensemble_with_scores_matches_names_and_is_a_distribution(self) -> None:
        from advent_ai.evaluation.candidate_resolution import (
            topk_ensemble, topk_ensemble_with_scores,
        )

        torch.manual_seed(7)
        config = ContextBagConfig(buckets=16, dim=4, num_labels=3, dropout=0.0)
        model = ContextBagRenamer(config)
        signatures = [(16, 1)]
        bags = {(16, 1): [[1, 2], [3], [4, 5, 6]]}
        labels = ["x", "y", "z"]
        scored = topk_ensemble_with_scores(
            [model], labels, bags, signatures, k=3, weights=[1.0],
        )
        plain = topk_ensemble(
            [model], labels, bags, signatures, k=3, weights=[1.0],
        )
        self.assertEqual(len(scored), 3)
        for row, names in zip(scored, plain):
            self.assertEqual([name for name, _ in row], names)
            self.assertEqual(len(row), 3)
            self.assertAlmostEqual(sum(probability for _, probability in row), 1.0, places=5)
            self.assertEqual(
                [probability for _, probability in row],
                sorted((probability for _, probability in row), reverse=True),
            )

    def test_negative_confidence_threshold_is_rejected(self) -> None:
        from advent_ai.inference.rename import suggest_source_file

        with self.assertRaises(ValueError):
            suggest_source_file(Path("missing.luau"), Path("missing.pt"), min_confidence=1.5)

    def test_multiview_mlp_forward_and_build_examples(self) -> None:
        from advent_ai.model.context_bag import build_examples

        vocab = ["<pad>", "<unk>", "<mask>", "local", "p", ".", "Backpack"]
        window = {
            "length": 7,
            "input_ids": np.asarray([3, 2, 4, 5, 6, 1, 1], dtype=np.int16),
            "roles": np.asarray([4, 8, 1, 5, 2, 1, 3], dtype=np.int8),
            "targets": [{
                "positions": [1], "label": "backpack", "reference_count": 1,
                "function_depth": 0, "loop_depth": 0, "is_const": False,
            }],
        }
        bags, labels, label_ids = build_examples(
            [window], buckets=128, label_to_id={"backpack": 0},
            feature_version=5, token_vocab=vocab,
        )
        self.assertEqual(labels, ["backpack"])
        self.assertEqual(label_ids, [0])
        self.assertEqual(len(bags), 1)
        self.assertIsInstance(bags[0], tuple)
        self.assertEqual(len(bags[0]), 3)
        config = ContextBagConfig(
            buckets=128, dim=8, num_labels=5, dropout=0.0,
            feature_version=5, hidden_dim=24, num_views=3,
        )
        model = ContextBagRenamer(config)
        indices, offsets = collate_bags(bags)
        self.assertEqual(tuple(offsets.shape), (3,))
        logits = model(indices, offsets)
        self.assertEqual(tuple(logits.shape), (1, 5))
        self.assertTrue(torch.isfinite(logits).all())

    def test_disambiguate_same_scope_prefers_used_binding_and_suffixes(self) -> None:
        from advent_ai.inference.rename import _disambiguate_same_scope

        mappings = [
            {"bindingId": "l1", "functionDepth": 1, "referenceCount": 0},
            {"bindingId": "l2", "functionDepth": 1, "referenceCount": 3},
            {"bindingId": "l3", "functionDepth": 1, "referenceCount": 0},
            {"bindingId": "l4", "functionDepth": 1, "referenceCount": 0},
        ]
        candidate_values = {
            "l1": [("char", 0.50)],
            "l2": [("char", 0.45)],
            "l3": [("_", 0.60)],
            "l4": [("_", 0.55)],
        }
        chosen_index = {"l1": 0, "l2": 0, "l3": 0, "l4": 0}
        trial = {"l1": "char", "l2": "char", "l3": "_", "l4": "_"}
        out = _disambiguate_same_scope(trial, mappings, candidate_values, chosen_index, 0.3)
        self.assertEqual(out["l2"], "char")
        self.assertEqual(out["l1"], "char2")
        self.assertEqual(out["l3"], "_")
        self.assertEqual(out["l4"], "_")

    def test_rhs_evidence_words_extracts_rhs_only(self) -> None:
        from advent_ai.inference.rename import _rhs_evidence_words

        vocab = ["<pad>", "ident:v0", "punct:=", "ident:Players", "punct:.", "field:PlayerAdded", "punct:;"]
        window = {
            "length": 7,
            "input_ids": np.asarray([1, 2, 3, 4, 5, 6, 0], dtype=np.int16),
            "roles": np.asarray([8, 5, 1, 5, 2, 5, 7], dtype=np.int8),
        }
        words = _rhs_evidence_words(window, 0, vocab)
        self.assertEqual(words, {"players", "playeradded"})


if __name__ == "__main__":
    unittest.main()
