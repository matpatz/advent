from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    import torch
    from advent_ai.model.tiny import (
        ModelConfig, TinyRenamer, collate_windows, count_parameters,
    )
    from advent_ai.training.train_tiny import forward_loss
except ImportError:  # optional training dependencies
    np = None
    torch = None


def _window() -> dict:
    return {
        "length": 4, "path": "synthetic", "sha256": "x", "split": "test",
        "input_ids": np.asarray([2, 10, 11, 2], dtype=np.int16),
        "roles": np.asarray([8, 1, 1, 8], dtype=np.int8),
        "identities": np.asarray([1, 0, 0, 1], dtype=np.int16),
        "hashes": np.ones((4, 4), dtype=np.int16),
        "targets": [{
            "binding_id": "l1", "label": "player", "placeholder": "v0",
            "positions": [0, 3], "reference_count": 1, "function_depth": 0,
            "loop_depth": 0, "is_const": False,
            "char_ids": [1, 17, 18, 13, 22, 16, 19, 2], "in_char_vocab": True,
        }],
    }


@unittest.skipIf(torch is None, "torch is not installed")
class TinyModelTests(unittest.TestCase):
    def test_collate_forward_and_greedy_shape(self) -> None:
        window = _window()
        batch = collate_windows([window], supervised_only=True)
        self.assertEqual(batch["labels"], ["player"])
        self.assertEqual(int(batch["target_mask"].sum()), 2)
        config = ModelConfig(vocab_size=32, char_vocab_size=30, d_model=32, layers=1,
                             heads=2, ffn=64, dropout=0.0, max_window=8, identity_count=8,
                             hash_buckets=32, dec_hidden=32, char_dim=16)
        model = TinyRenamer(config)
        self.assertGreater(count_parameters(model), 0)
        char_to_id = {chr(ord("a") + i): i + 3 for i in range(26)}
        loss, characters, targets = forward_loss(model, batch, char_to_id)
        self.assertEqual(targets, 1)
        self.assertEqual(characters, 7)  # six letters plus EOS
        self.assertTrue(float(loss) > 0)
        loss.backward()
        model.eval()
        with torch.no_grad():
            hidden = model.encode(batch["input_ids"], batch["roles"], batch["identities"],
                                  batch["hashes"], batch["attention_mask"])
            rep = model.pool_targets(hidden, batch["target_mask"], batch["target_valid"],
                                     batch["struct_features"])
        model.char_vocab = ["<pad>", "<bos>", "<eos>"] + [chr(ord("a") + i) for i in range(26)]
        decoded = model.greedy_decode(rep, max_length=6, invalid_first_ids=[3, 4, 5])
        self.assertEqual(len(decoded), 1)
        self.assertLessEqual(len(decoded[0]), 6)


if __name__ == "__main__":
    unittest.main()
