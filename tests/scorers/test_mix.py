"""Tests for mixing a synthetic training set into the benchmark training data."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pathwiser.scorers.fit import run
from pathwiser.scorers.training import mix_extra, pick_scenarios, sample_examples
from pathwiser.storage.dataset import load_split
from pathwiser.storage.scores import load_info, score_path
from tests.helpers import synth


def with_scenarios(records: list[dict], per_scenario: int = 5) -> list[dict]:
    out = []
    for i, r in enumerate(records):
        meta = dict(r["meta"], dialogue_id=f"toy:s{i // per_scenario:03d}")
        out.append(dict(r, meta=meta))
    return out


def write_split(dirpath: Path, name: str, records: list[dict]) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


class TestPickScenarios(unittest.TestCase):
    def setUp(self):
        self.records = with_scenarios(synth(100, 1))

    def test_fractions_are_nested_and_keep_whole_scenarios(self):
        small, large = pick_scenarios(self.records, 0.25), pick_scenarios(self.records, 0.5)
        ids = lambda recs: {r["meta"]["dialogue_id"] for r in recs}  # noqa: E731
        self.assertEqual(len(ids(small)), 5)
        self.assertEqual(len(ids(large)), 10)
        self.assertLess(ids(small), ids(large))
        for recs in (small, large):
            for sid in ids(recs):
                self.assertEqual(
                    sum(r["meta"]["dialogue_id"] == sid for r in recs),
                    sum(r["meta"]["dialogue_id"] == sid for r in self.records),
                )

    def test_deterministic_and_validated(self):
        a = [r["example_id"] for r in pick_scenarios(self.records, 0.3)]
        self.assertEqual(a, [r["example_id"] for r in pick_scenarios(list(reversed(self.records)), 0.3)][::-1])
        self.assertEqual(len(pick_scenarios(self.records, 1.0)), 100)
        with self.assertRaises(ValueError):
            pick_scenarios(self.records, 0)


class TestMixExtra(unittest.TestCase):
    def setUp(self):
        self.base = synth(400, 2)
        self.extra = with_scenarios(synth(40, 3))

    def test_weight_share_is_what_was_asked_for(self):
        for budget in (None, 300):
            mixed = mix_extra(self.base, self.extra, 0.25, budget)
            pinned = [r for r in mixed if r.get("pin")]
            self.assertEqual(len(pinned), 40)
            n_base = len(self.base) if budget is None else budget - len(self.extra)
            total_extra = sum(r["weight"] for r in pinned)
            self.assertAlmostEqual(total_extra / (total_extra + n_base * 1.0), 0.25, places=6)

    def test_inputs_are_not_modified_and_empty_extra_is_a_no_op(self):
        before = [r["weight"] for r in self.extra]
        mix_extra(self.base, self.extra, 0.2, 100)
        self.assertEqual([r["weight"] for r in self.extra], before)
        self.assertFalse(any("pin" in r for r in self.extra))
        self.assertEqual(mix_extra(self.base, [], 0.2, 100), self.base)
        with self.assertRaises(ValueError):
            mix_extra(self.base, self.extra, 1.0, 100)

    def test_sampling_always_keeps_the_pinned_records(self):
        mixed = mix_extra(self.base, self.extra, 0.3, 200)
        subset = sample_examples(mixed, 200, seed=7)
        self.assertEqual(len(subset), 200)
        self.assertEqual(sum(bool(r.get("pin")) for r in subset), 40)
        again = sample_examples(mixed, 200, seed=7)
        self.assertEqual([r["example_id"] for r in subset], [r["example_id"] for r in again])
        self.assertEqual(len(sample_examples(mixed, 30, seed=7)), 40)  # the budget cannot drop pinned records


class TestFitWithTrainExtra(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.data, self.syn, self.store = root / "data", root / "syn", root / "scores"
        for split, seed in (("train", 1), ("val", 2), ("test", 3)):
            write_split(self.data, split, synth(60, seed))
        (self.data / "manifest.json").write_text(json.dumps({"version": "toy-model", "source_version": "toy"}))
        write_split(self.syn, "train", with_scenarios(synth(30, 9)))
        (self.syn / "manifest.json").write_text(json.dumps({"version": "toy-synth"}))

    def test_extra_data_is_recorded_with_the_scores(self):
        paths = run(
            "tfidf_lr",
            ["val"],
            self.data,
            self.store,
            {},
            tag="mix",
            log=lambda s: None,
            train_extra=self.syn,
            train_extra_share=0.3,
            train_extra_fraction=0.5,
        )
        info = load_info(paths["val"])["train_extra"]
        self.assertEqual((info["version"], info["share"], info["fraction"]), ("toy-synth", 0.3, 0.5))
        self.assertEqual(info["scenarios"], 3)
        self.assertEqual(info["examples"], 15)
        self.assertTrue(score_path(self.store, "toy-model", "tfidf_lr__mix", "val").exists())
        self.assertEqual(len(load_split("train", self.syn)), 30)  # the source data is untouched

    def test_several_extra_sets_are_pooled(self):
        second = Path(self.tmp.name) / "syn2"
        write_split(second, "train", with_scenarios(synth(20, 11)))
        (second / "manifest.json").write_text(json.dumps({"version": "toy-synth-2"}))
        paths = run(
            "tfidf_lr",
            ["val"],
            self.data,
            self.store,
            {},
            tag="pool",
            log=lambda s: None,
            train_extra=[self.syn, second],
        )
        info = load_info(paths["val"])["train_extra"]
        self.assertEqual(info["version"], "toy-synth, toy-synth-2")
        self.assertEqual(info["examples"], 50)

    def test_fitted_weights_can_be_saved_and_reloaded(self):
        from unittest import mock

        from pathwiser.scorers.embedding_pair import EmbeddingPairModel
        from tests.helpers import FakeEncoder

        weights = Path(self.tmp.name) / "weights"
        params = {"train_examples": 40, "cache_dir": None}
        with mock.patch.object(EmbeddingPairModel, "_encoder", lambda self: FakeEncoder()):
            first = run("st_lr", ["val"], self.data, self.store, {}, params=params, save=weights, log=lambda s: None)
            self.assertTrue((weights / "model.joblib").exists())
            second = run(
                "st_lr",
                ["test"],
                self.data,
                self.store,
                {},
                final=True,
                params=params,
                load=weights,
                log=lambda s: None,
            )
        self.assertTrue(first["val"].exists() and second["test"].exists())
        with self.assertRaises(ValueError):
            run("tfidf_lr", ["val"], self.data, self.store, {}, save=weights, log=lambda s: None)

    def test_training_free_scorers_refuse_it(self):
        with self.assertRaises(ValueError):
            run("random", ["val"], self.data, self.store, {}, log=lambda s: None, train_extra=self.syn)


if __name__ == "__main__":
    unittest.main()
