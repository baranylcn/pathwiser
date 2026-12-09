"""Tests for the training-free engine."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from pathwiser.decision.system import Pipeline, System
from pathwiser.engine import Engine
from pathwiser.engine import cli as engine_cli
from pathwiser.engine.engine import ZERO_SHOT_THRESHOLD
from pathwiser.paths import REPORTS_DIR
from tests.helpers import MESSAGES, TOPICS, FakeEncoder

CONDS = [{"id": t, "description": TOPICS[t]} for t in ("pizza", "bank", "flight")]


REAL_ZERO_SHOT = Engine.zero_shot  # kept before any test patches it


def fake_zero_shot(**kw) -> Engine:
    engine = REAL_ZERO_SHOT(**kw)
    engine.scorers["st_message"]._model = FakeEncoder()
    return engine


class TestZeroShotEngine(unittest.TestCase):
    def test_default_threshold_is_the_one_in_the_baseline_report(self):
        report = json.loads((REPORTS_DIR / "baselines" / "v1" / "st_message.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(ZERO_SHOT_THRESHOLD, report["threshold"]["global"], places=6)

    def test_routes_an_obvious_request_and_abstains_when_nothing_is_close(self):
        engine = fake_zero_shot()
        hit = engine.route(current_message=MESSAGES["pizza"], conditions=CONDS)
        self.assertEqual((hit.decision, hit.selected_condition), ("route", "pizza"))
        self.assertTrue(hit.model_version.startswith("zero-shot@"))
        self.assertEqual(hit.threshold, engine.threshold)
        # the fake encoder hashes words into 64 buckets, so unrelated text still has some cosine; a stricter threshold models "nothing is close"
        none = fake_zero_shot(threshold=0.6).route(current_message="completely unrelated words here", conditions=CONDS)
        self.assertEqual((none.decision, none.selected_condition), ("no_match", None))
        self.assertEqual(len(none.condition_scores), 3)

    def test_threshold_and_model_can_be_changed(self):
        engine = fake_zero_shot(threshold=0.99)
        self.assertEqual(engine.threshold, 0.99)
        self.assertEqual(engine.route(current_message=MESSAGES["pizza"], conditions=CONDS).decision, "no_match")

    def test_the_conversation_is_ignored_by_design(self):
        engine = fake_zero_shot()
        plain = engine.route(current_message=MESSAGES["pizza"], conditions=CONDS)
        with_context = engine.route(
            conversation_context=[{"role": "user", "content": "i want to check my bank balance"}],
            current_message=MESSAGES["pizza"],
            conditions=CONDS,
        )
        self.assertEqual(plain.condition_scores, with_context.condition_scores)


class TestFixedThreshold(unittest.TestCase):
    def test_only_a_plain_single_model_system_is_allowed(self):
        self.assertEqual(Pipeline.with_threshold(System(("a",)), 0.5).tau, 0.5)
        for bad in (System(("a", "b"), fuse=True), System(("a",), abstention="full")):
            with self.assertRaises(ValueError):
                Pipeline.with_threshold(bad, 0.5)


class TestCommandLineSource(unittest.TestCase):
    def test_a_request_file_with_a_byte_order_mark_is_read(self):
        import tempfile
        from pathlib import Path

        request = json.dumps({"current_message": MESSAGES["pizza"], "conditions": CONDS})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            path.write_bytes(
                b"\xef\xbb\xbf" + request.encode("utf-8")
            )  # what PowerShell 5.1 writes with -Encoding utf8
            out = io.StringIO()
            with (
                mock.patch.object(Engine, "zero_shot", side_effect=lambda: fake_zero_shot()),
                redirect_stdout(out),
            ):
                self.assertEqual(engine_cli.main(["--zero-shot", "--request", str(path)]), 0)
        self.assertEqual(json.loads(out.getvalue())["selected_condition"], "pizza")

    def test_zero_shot_flag_works_without_a_bundle_and_excludes_a_bundle(self):
        request = json.dumps({"current_message": MESSAGES["pizza"], "conditions": CONDS})
        out = io.StringIO()
        with (
            mock.patch.object(Engine, "zero_shot", side_effect=lambda: fake_zero_shot()),
            mock.patch("sys.stdin", io.TextIOWrapper(io.BytesIO(request.encode("utf-8")))),
            redirect_stdout(out),
        ):
            code = engine_cli.main(["--zero-shot", "--request", "-"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["selected_condition"], "pizza")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            engine_cli.main(["--zero-shot", "--bundle", "x", "--request", "-"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            engine_cli.main(["--request", "-"])

    def test_stdin_request_uses_utf8_regardless_of_the_terminal_encoding(self):
        request = {"current_message": "café İstanbul", "conditions": CONDS}
        payload = json.dumps(request, ensure_ascii=False)
        for bom in ("", "\ufeff"):
            with self.subTest(bom=bool(bom)):
                stdin = io.TextIOWrapper(io.BytesIO((bom + payload).encode("utf-8")), encoding="cp1252")
                with (
                    mock.patch.object(Engine, "zero_shot") as zero_shot,
                    mock.patch("sys.stdin", stdin),
                    redirect_stdout(io.StringIO()),
                ):
                    zero_shot.return_value.route.return_value.to_dict.return_value = {}
                    self.assertEqual(engine_cli.main(["--zero-shot", "--request", "-"]), 0)
                zero_shot.return_value.route.assert_called_once_with(request)

    def test_invalid_utf8_on_stdin_returns_a_short_error(self):
        stdin = mock.Mock(buffer=io.BytesIO(b'{"current_message": "\xff"}'))
        err = io.StringIO()
        with (
            mock.patch.object(Engine, "zero_shot") as zero_shot,
            mock.patch("sys.stdin", stdin),
            redirect_stderr(err),
        ):
            self.assertEqual(engine_cli.main(["--zero-shot", "--request", "-"]), 2)
        zero_shot.assert_not_called()
        self.assertIn("request must be UTF-8", err.getvalue())


if __name__ == "__main__":
    unittest.main()
