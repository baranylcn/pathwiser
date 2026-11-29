import json
import sys
import unittest
from pathlib import Path

from pathwiser.paths import DATA_DIR, REPO_ROOT
from pathwiser.synth.prompts import build_annotation_prompt, build_prompt

SPECS = DATA_DIR / "curated" / "realistic_v2" / "specs.json"


class TestPrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = json.loads(SPECS.read_text(encoding="utf-8"))[:3]

    def test_prompt_names_output_and_check_command(self):
        text = build_prompt(self.specs, "specs.json", "out.json", workdir="/work", python="py")
        self.assertIn("out.json", text)
        self.assertIn("py -X utf8 -m pathwiser.synth.check --specs specs.json --scenarios out.json", text)
        self.assertIn("/work", text)

    def test_prompt_lists_every_spec_id(self):
        text = build_prompt(self.specs, "specs.json", "out.json")
        for spec in self.specs:
            self.assertIn(spec["id"], text)

    def test_train_profile_adds_variety_rules_only_for_training(self):
        train = build_prompt(self.specs, "specs.json", "out.json", profile="train")
        plain = build_prompt(self.specs, "specs.json", "out.json")
        self.assertIn("Variety", train)
        self.assertNotIn("Variety", plain)
        with self.assertRaises(ValueError):
            build_prompt(self.specs, "specs.json", "out.json", profile="nope")

    def test_annotation_prompts_hide_the_key_and_differ_between_passes(self):
        a = build_annotation_prompt("/w", "A1", "A")
        b = build_annotation_prompt("/w", "B2", "B")
        self.assertIn("/w/blind/A1.json", a)
        self.assertIn("/w/answers/B2.json", b)
        self.assertIn("never look in /w/key", a)
        self.assertNotEqual(a.split("\n")[0], b.split("\n")[0])
        with self.assertRaises(ValueError):
            build_annotation_prompt("/w", "A1", "C")

    def test_defaults_come_from_the_running_environment(self):
        text = build_prompt(self.specs, "specs.json", "out.json")
        self.assertIn(REPO_ROOT.as_posix(), text)
        self.assertIn(Path(sys.executable).as_posix(), text)


if __name__ == "__main__":
    unittest.main()
