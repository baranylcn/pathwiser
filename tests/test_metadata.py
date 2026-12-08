"""The version is the same everywhere, and the release files exist."""

from __future__ import annotations

import re
import unittest

import pathwiser
from pathwiser.paths import REPO_ROOT


def read(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


class TestMetadata(unittest.TestCase):
    def test_version_is_the_same_in_the_package_the_project_file_and_the_citation(self):
        project = re.search(r'^version = "([^"]+)"', read("pyproject.toml"), re.M).group(1)
        citation = re.search(r"^version: (\S+)", read("CITATION.cff"), re.M).group(1)
        self.assertEqual(pathwiser.__version__, project)
        self.assertEqual(citation, project)

    def test_the_changelog_has_an_entry_for_the_current_version(self):
        text = read("CHANGELOG.md")
        self.assertIn(f"## [{pathwiser.__version__}] - ", text)
        self.assertIn("## [Unreleased]", text)
        self.assertRegex(text, rf"\[{re.escape(pathwiser.__version__)}\]: https://github.com/")

    def test_release_and_community_files_exist(self):
        for name in (
            "LICENSE",
            "README.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
            "CITATION.cff",
            ".github/pull_request_template.md",
            ".github/ISSUE_TEMPLATE/bug_report.yml",
            ".github/ISSUE_TEMPLATE/feature_request.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
            ".github/dependabot.yml",
        ):
            self.assertTrue((REPO_ROOT / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
