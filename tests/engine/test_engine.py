"""Tests for the decision engine and its model bundles, on a toy task with a deterministic fake encoder."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from pathwiser.benchmark.records import ModelDataConfig
from pathwiser.decision.system import Pipeline, System
from pathwiser.engine import BundleError, Engine, InvalidRequestError
from pathwiser.engine import cli as engine_cli
from pathwiser.engine.bundle import MANIFEST, load_bundle, save_bundle
from pathwiser.scorers.embedding_head import EmbeddingHead
from pathwiser.scorers.embedding_pair import EmbeddingPairModel
from tests.helpers import MESSAGES, TOPICS, FakeEncoder, synth

CONDS = [{"id": t, "description": TOPICS[t]} for t in ("pizza", "bank", "flight")]


def request(message: str = MESSAGES["pizza"], conditions=CONDS, **over) -> dict:
    return {
        "conversation_context": [{"role": "assistant", "content": "How can I help you today?"}],
        "current_message": message,
        "current_node": {"name": "toy_router", "description": "Decide what the user wants."},
        "conditions": conditions,
        **over,
    }


def fit_toy(cache: str) -> tuple[dict, Pipeline]:
    train, val = synth(400, 1), synth(200, 2)
    scorers = {}
    for name, seed in (("a", 1), ("b", 2)):
        m = EmbeddingPairModel("lr", train_examples=300, seed=seed, cache_dir=cache)
        m._st = FakeEncoder()
        m.fit(train)
        scorers[name] = m
    by_model = {n: s.score(val) for n, s in scorers.items()}
    return scorers, Pipeline(System(("a", "b"), fuse=True)).fit(val, by_model)


def with_fake_encoder(engine: Engine) -> Engine:
    for s in engine.scorers.values():
        s._st = FakeEncoder()
    return engine


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.scorers, cls.pipeline = fit_toy(cls.tmp.name)
        cls.engine = Engine(cls.scorers, cls.pipeline, ModelDataConfig(), "toy@1")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_an_obvious_request_is_routed_to_the_right_condition(self):
        r = self.engine.route(request())
        self.assertEqual((r.decision, r.selected_condition), ("route", "pizza"))
        self.assertEqual(r.ranking[0], "pizza")
        self.assertEqual(set(r.condition_scores), {"pizza", "bank", "flight"})
        self.assertEqual(r.model_version, "toy@1")
        self.assertGreaterEqual(r.top_score, r.threshold)

    def test_keyword_form_equals_mapping_form(self):
        a = self.engine.route(request())
        b = self.engine.route(**request())
        self.assertEqual(a, b)

    def test_result_is_deterministic_and_batching_does_not_change_it(self):
        reqs = [request(MESSAGES[t], conditions=CONDS) for t in ("pizza", "bank", "flight", "hotel")]
        single = [self.engine.route(r) for r in reqs]
        self.assertEqual(single, [self.engine.route(r) for r in reqs])
        batch = self.engine.route_many(reqs)
        for s, b in zip(single, batch):
            self.assertEqual(s.ranking, b.ranking)
            self.assertEqual(s.decision, b.decision)
            for k in s.condition_scores:
                self.assertAlmostEqual(s.condition_scores[k], b.condition_scores[k], places=4)  # float32 batching
        self.assertEqual(self.engine.route_many([]), [])

    def test_ids_and_order_do_not_matter_only_descriptions_do(self):
        base = self.engine.route(request())
        renamed = [{"id": f"branch_{i}", "description": c["description"]} for i, c in enumerate(CONDS)]
        other = self.engine.route(request(conditions=list(reversed(renamed))))
        for i, c in enumerate(CONDS):
            self.assertAlmostEqual(base.condition_scores[c["id"]], other.condition_scores[f"branch_{i}"], places=4)
        self.assertEqual(base.selected_condition, "pizza")
        self.assertEqual(other.selected_condition, "branch_0")

    def test_below_the_threshold_the_engine_abstains(self):
        high = Engine(self.scorers, self.pipeline, ModelDataConfig(), "toy@1")
        high.pipeline = Pipeline(self.pipeline.system)
        high.pipeline.fusion, high.pipeline.tau = self.pipeline.fusion, 1e9
        r = high.route(request())
        self.assertEqual((r.decision, r.selected_condition), ("no_match", None))
        self.assertEqual(r.ranking[0], "pizza")  # the ranking and scores are still returned
        self.assertEqual(r.threshold, 1e9)

    def test_invalid_requests_raise_clear_errors(self):
        for bad in (
            request(conditions=CONDS[:1]),
            request(message=" "),
            request(conditions=[CONDS[0], {"id": "x", "description": "  " + CONDS[0]["description"].upper() + " "}]),
            request(conditions=[CONDS[0], CONDS[0]]),
        ):
            with self.assertRaises(InvalidRequestError):
                self.engine.route(bad)

    def test_unusual_but_valid_inputs_still_score(self):
        long_ctx = [{"role": "user" if i % 2 else "assistant", "content": f"turn {i} " * 40} for i in range(60)]
        r = self.engine.route(request(conversation_context=long_ctx))
        self.assertIn(r.decision, ("route", "no_match"))
        self.assertTrue(np.isfinite(list(r.condition_scores.values())).all())
        self.assertEqual(self.engine.route(request(conversation_context=[])).ranking[0], "pizza")
        many = [{"id": f"c{i}", "description": f"{TOPICS['hotel']} variant {i}"} for i in range(9)] + [CONDS[0]]
        self.assertEqual(len(self.engine.route(request(conditions=many)).condition_scores), 10)


class TestBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.scorers, cls.pipeline = fit_toy(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def save(self, name: str) -> Path:
        path = Path(self.tmp.name) / name
        save_bundle(
            path,
            name=name,
            scorers=self.scorers,
            pipeline=self.pipeline,
            preprocessing=ModelDataConfig(),
            data_version="toy",
            notes={"x": 1},
        )
        return path

    def test_a_saved_bundle_gives_the_same_decisions(self):
        path = self.save("round_trip")
        loaded = with_fake_encoder(Engine.load(path))
        original = Engine(self.scorers, self.pipeline, ModelDataConfig(), loaded.model_version)
        for topic in ("pizza", "bank", "flight", "hotel"):
            a, b = original.route(request(MESSAGES[topic])), loaded.route(request(MESSAGES[topic]))
            self.assertEqual(a.to_dict(), b.to_dict())
        self.assertTrue(loaded.model_version.startswith("round_trip@"))
        self.assertEqual(loaded.manifest["system"]["label"], self.pipeline.system.label)
        self.assertEqual(loaded.manifest["notes"], {"x": 1})
        self.assertAlmostEqual(loaded.threshold, self.pipeline.tau)

    def test_the_version_follows_the_content(self):
        a = json.loads((self.save("v_a") / MANIFEST).read_text())["model_version"]
        b = json.loads((self.save("v_b") / MANIFEST).read_text())["model_version"]
        self.assertEqual(a.split("@")[1], b.split("@")[1])  # identical files, identical digest

    def test_tampering_is_detected_and_can_be_skipped_explicitly(self):
        path = self.save("tampered")
        weights = next((path / "scorers" / "a").glob("*.joblib"))
        weights.write_bytes(weights.read_bytes() + b"x")
        with self.assertRaises(BundleError):
            Engine.load(path)
        scorers, *_ = load_bundle(path, verify=False)
        self.assertEqual(set(scorers), {"a", "b"})

    def test_refuses_to_overwrite_and_unsupported_input(self):
        path = self.save("once")
        with self.assertRaises(BundleError):
            save_bundle(
                path,
                name="x",
                scorers=self.scorers,
                pipeline=self.pipeline,
                preprocessing=ModelDataConfig(),
                data_version="t",
            )
        with self.assertRaises(BundleError):
            Engine.load(Path(self.tmp.name) / "nothing_here")
        data = json.loads((path / MANIFEST).read_text())
        data["format"] = 99
        (path / MANIFEST).write_text(json.dumps(data))
        with self.assertRaises(BundleError):
            Engine.load(path)
        learned = Pipeline(System(("a",), abstention="full"))
        with self.assertRaises(BundleError):
            save_bundle(
                Path(self.tmp.name) / "fancy",
                name="x",
                scorers={"a": self.scorers["a"]},
                pipeline=learned,
                preprocessing=ModelDataConfig(),
                data_version="t",
            )

    def test_head_scorers_can_be_bundled(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch is not installed")
        train, val = synth(200, 3), synth(100, 4)
        head = EmbeddingHead(cache_dir=self.tmp.name, epochs=2, hidden=16, threads=2)
        head._st = FakeEncoder()
        head.fit(train)
        pipe = Pipeline(System(("h",))).fit(val, {"h": head.score(val)})
        path = Path(self.tmp.name) / "with_head"
        save_bundle(
            path, name="h", scorers={"h": head}, pipeline=pipe, preprocessing=ModelDataConfig(), data_version="t"
        )
        engine = with_fake_encoder(Engine.load(path))
        self.assertEqual(engine.route(request()).ranking[0], "pizza")


class TestCommandLine(unittest.TestCase):
    def test_route_prints_json_and_reports_errors_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            scorers, pipeline = fit_toy(tmp)
            engine = Engine(scorers, pipeline, ModelDataConfig(), "toy@1")
            req = Path(tmp) / "request.json"
            req.write_text(json.dumps(request()), encoding="utf-8")
            out = io.StringIO()
            with mock.patch.object(Engine, "load", return_value=engine), redirect_stdout(out):
                code = engine_cli.main(["--bundle", tmp, "--request", str(req)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.getvalue())["selected_condition"], "pizza")
            req.write_text(json.dumps(request(conditions=CONDS[:1])), encoding="utf-8")
            err = io.StringIO()
            with (
                mock.patch.object(Engine, "load", return_value=engine),
                redirect_stdout(io.StringIO()),
                redirect_stderr(err),
            ):
                self.assertEqual(engine_cli.main(["--bundle", tmp, "--request", str(req)]), 2)
                self.assertEqual(engine_cli.main(["--bundle", tmp, "--request", str(Path(tmp) / "missing.json")]), 2)
            self.assertIn("invalid request", err.getvalue())


if __name__ == "__main__":
    unittest.main()
