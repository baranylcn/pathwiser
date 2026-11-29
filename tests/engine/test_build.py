"""Tests for the pieces that build bundles: system labels, named scorer variants and scorer persistence."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pathwiser.decision.system import System
from pathwiser.scorers.embedding_pair import EmbeddingPairModel, embed_cached
from pathwiser.scorers.registry import VARIANTS, build_named
from tests.helpers import FakeEncoder, synth


class TestSystemLabel(unittest.TestCase):
    def test_label_round_trip(self):
        for system in (
            System(("st_lgbm",)),
            System(("st_lgbm", "st_lgbm__bge_small"), fuse=True),
            System(("st_lgbm",), abstention="full"),
        ):
            self.assertEqual(System.from_label(system.label), system)

    def test_unreadable_labels_are_refused(self):
        for bad in ("st_lgbm", "a+b|tau", "a|b|c|d"):
            with self.assertRaises(ValueError, msg=bad):
                System.from_label(bad)


class TestNamedVariants(unittest.TestCase):
    def test_plain_and_variant_names(self):
        self.assertEqual(build_named("st_lgbm").model_name, "sentence-transformers/all-MiniLM-L6-v2")
        bge = build_named("st_lgbm__bge_small")
        self.assertEqual(bge.model_name, VARIANTS["bge_small"]["st_model"])
        self.assertTrue(bge.query_prefix.startswith("Represent this sentence"))

    def test_unknown_variant_is_an_error(self):
        with self.assertRaises(KeyError):
            build_named("st_lgbm__nope")

    def test_variants_do_not_share_state(self):
        build_named("st_lgbm__bge_small").params["x"] = 1
        self.assertNotIn("x", VARIANTS["bge_small"]["params"])


class TestEmbeddingCache(unittest.TestCase):
    def test_no_cache_directory_means_nothing_is_written_and_values_are_the_same(self):
        texts = ["cancel my order", "where is my parcel"]
        with tempfile.TemporaryDirectory() as tmp:
            cached = embed_cached(FakeEncoder(), "toy", texts, Path(tmp))
            self.assertEqual(len(list(Path(tmp).glob("emb_*.npy"))), 1)
        with tempfile.TemporaryDirectory() as tmp:
            plain = embed_cached(FakeEncoder(), "toy", texts, None)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        np.testing.assert_array_equal(cached, plain)

    def test_scorers_loaded_for_serving_have_no_cache(self):
        from pathwiser.engine.bundle import _empty_scorer

        self.assertIsNone(_empty_scorer("embedding_pair:lr").cache_dir)
        self.assertIsNone(_empty_scorer("embedding_head").cache_dir)


class TestScorerPersistence(unittest.TestCase):
    def check(self, learner: str):
        with tempfile.TemporaryDirectory() as tmp:
            train, val = synth(300, 1), synth(60, 2)
            m = EmbeddingPairModel(learner, train_examples=200, cache_dir=tmp)
            m._st = FakeEncoder()
            m.fit(train)
            m.save(Path(tmp) / "saved")
            again = EmbeddingPairModel(learner, cache_dir=tmp)
            again.load(Path(tmp) / "saved")
            again._st = FakeEncoder()
            for x, y in zip(m.score(val), again.score(val)):
                np.testing.assert_allclose(x, y, atol=1e-9)
            self.assertEqual(again.params["train_examples"], 200)
            with self.assertRaises(ValueError):
                EmbeddingPairModel("lgbm" if learner == "lr" else "lr").load(Path(tmp) / "saved")

    def test_logistic_regression_round_trip(self):
        self.check("lr")

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "lightgbm is not installed")
    def test_lightgbm_round_trip(self):
        self.check("lgbm")

    def test_cannot_save_before_fit(self):
        with self.assertRaises(RuntimeError):
            EmbeddingPairModel("lr").save("nowhere")


if __name__ == "__main__":
    unittest.main()
