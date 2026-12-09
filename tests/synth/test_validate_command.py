"""Tests for ``pathwiser sets validate`` and for the example in docs/contributing-data.md."""

from __future__ import annotations

import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from pathwiser.paths import REPO_ROOT
from pathwiser.synth import scenarios as S


def scenario(**over) -> dict:
    base = {
        "id": "s1",
        "domain": "pet_boarding",
        "node": {"name": "router", "description": "Decide what the owner wants."},
        "conditions": {"a": "book a stay", "b": "change the dates", "c": "cancel a stay"},
        "examples": [
            {"gold": "a", "ctx": [], "msg": "Our beagle needs somewhere to stay in August."},
            {"gold": "b", "ctx": [], "msg": "We got the flights wrong, can it start later?"},
            {"gold": "c", "ctx": [["a", "Hello"]], "msg": "We are staying home after all."},
            {"gold": None, "nm": "oos", "ctx": [], "msg": "What is a good name for a goldfish?"},
        ],
    }
    base.update(over)
    return base


def run(directory: Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = S.main([str(directory)])
    return code, out.getvalue(), err.getvalue()


class TestValidateCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, scenarios: list[dict], name: str = "scenarios_01.json") -> None:
        (self.dir / name).write_text(json.dumps(scenarios), encoding="utf-8")

    def test_a_good_directory_passes_and_is_summarised(self):
        self.write([scenario()])
        code, out, err = run(self.dir)
        self.assertEqual(code, 0, err)
        self.assertIn("1 scenarios, 4 examples (3 route, 1 no_match)", out)
        self.assertEqual(err, "")

    def test_structural_problems_fail_with_a_message_and_no_traceback(self):
        broken = scenario()
        broken["examples"][0]["gold"] = "z"
        self.write([broken])
        code, _, err = run(self.dir)
        self.assertEqual(code, 2)
        self.assertIn("gold", err)

    def test_a_missing_domain_is_an_error(self):
        bad = scenario()
        del bad["domain"]
        self.write([bad])
        code, _, err = run(self.dir)
        self.assertEqual(code, 2)
        self.assertIn("domain", err)

    def test_duplicate_messages_and_unreadable_input_fail(self):
        dup = scenario()
        dup["examples"][1]["msg"] = dup["examples"][0]["msg"]
        self.write([dup])
        self.assertEqual(run(self.dir)[0], 2)
        (self.dir / "scenarios_01.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(run(self.dir)[0], 2)
        self.assertEqual(run(self.dir / "missing")[0], 2)

    def test_small_or_one_sided_scenarios_only_warn(self):
        thin = scenario(
            examples=[{"gold": "a", "ctx": [], "msg": "book one"}, {"gold": "b", "ctx": [], "msg": "move it"}]
        )
        self.write([thin])
        code, out, err = run(self.dir)
        self.assertEqual(code, 0)
        self.assertIn("only 2 examples", err)
        self.assertIn("no no_match example", err)
        self.assertIn("2 warning(s)", out)


class TestDocumentedExample(unittest.TestCase):
    def test_the_json_example_in_the_data_guide_is_valid(self):
        text = (REPO_ROOT / "docs" / "contributing-data.md").read_text(encoding="utf-8")
        block = re.search(r"```json\n(.*?)```", text, re.S).group(1)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "scenarios_01.json").write_text(block, encoding="utf-8")
            code, out, err = run(Path(tmp))
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")


if __name__ == "__main__":
    unittest.main()
