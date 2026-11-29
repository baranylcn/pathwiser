"""Tests for the trainable head on frozen embeddings."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pathwiser.evaluation.metrics import predictions, summarize
from pathwiser.scorers.embedding_head import EmbeddingHead
from pathwiser.scorers.registry import build
from tests.helpers import FakeEncoder, synth

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestEmbeddingHead(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.train, self.val = synth(300, 1), synth(80, 2)

    def head(self, **kw) -> EmbeddingHead:
        h = EmbeddingHead(cache_dir=self.tmp.name, epochs=4, hidden=32, batch_examples=32, threads=2, **kw)
        h._st = FakeEncoder()
        return h

    def test_learns_the_toy_task_and_scores_every_candidate(self):
        h = self.head()
        h.fit(self.train)
        scores = h.score(self.val)
        self.assertEqual([len(s) for s in scores], [len(r["input"]["conditions"]) for r in self.val])
        self.assertTrue(all(np.isfinite(s).all() for s in scores))
        top1 = summarize([p for p in predictions(self.val, scores) if not p.paired])["top1"]
        self.assertGreater(top1, 0.9)
        self.assertEqual(h.info["epochs"], 4)
        self.assertEqual(len(h.info["loss_curve"]), 4)
        self.assertLess(h.info["loss_curve"][-1], h.info["loss_curve"][0])

    def test_same_seed_gives_the_same_scores(self):
        a, b = self.head(), self.head()
        a.fit(self.train)
        b.fit(self.train)
        for x, y in zip(a.score(self.val), b.score(self.val)):
            np.testing.assert_allclose(x, y, atol=1e-6)

    def test_save_and_load_round_trip(self):
        h = self.head()
        h.fit(self.train)
        folder = Path(self.tmp.name) / "saved"
        h.save(folder)
        again = self.head()
        again.load(folder)
        for x, y in zip(h.score(self.val), again.score(self.val)):
            np.testing.assert_allclose(x, y, atol=1e-6)
        self.assertEqual(again.params["hidden"], 32)

    def test_refuses_to_score_before_fit_and_too_many_candidates(self):
        with self.assertRaises(RuntimeError):
            self.head().score(self.val)
        h = self.head()
        too_many = synth(5, 3)
        too_many[0]["input"]["conditions"] = too_many[0]["input"]["conditions"] * 3  # 12 candidates
        with self.assertRaises(ValueError):
            h.fit(too_many)

    def test_example_weights_change_what_is_learned(self):
        flat = self.head()
        flat.fit(self.train)
        skewed_records = [dict(r, weight=(50.0 if r["target"]["label"] < 0 else 1.0)) for r in self.train]
        skewed = self.head()
        skewed.fit(skewed_records)
        self.assertNotAlmostEqual(flat.none_logit, skewed.none_logit, places=2)

    def test_registry_builds_it_with_overrides(self):
        h = build("st_head", params={"epochs": 2, "hidden": 16})
        self.assertIsInstance(h, EmbeddingHead)
        self.assertEqual((h.params["epochs"], h.params["hidden"]), (2, 16))


if __name__ == "__main__":
    unittest.main()
