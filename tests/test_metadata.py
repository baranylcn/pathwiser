"""The version is the same everywhere, and the release files exist."""

from __future__ import annotations

import re
import unittest

import pathwiser
from pathwiser.paths import REPO_ROOT


def read(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


class TestPaths(unittest.TestCase):
    def test_a_source_checkout_uses_its_own_directories(self):
        from pathwiser import paths

        self.assertEqual(paths.find_repo_root(), REPO_ROOT)
        self.assertTrue((paths.REPO_ROOT / "pyproject.toml").is_file())

    def test_without_a_checkout_the_current_directory_is_used(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock

        from pathwiser import paths

        with tempfile.TemporaryDirectory() as tmp:
            old = Path.cwd()
            os.chdir(tmp)
            try:
                with mock.patch.object(paths, "__file__", str(Path(tmp) / "site-packages" / "pathwiser" / "paths.py")):
                    self.assertEqual(paths.find_repo_root().resolve(), Path(tmp).resolve())
            finally:
                os.chdir(old)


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

    def test_package_metadata_is_ready_for_pypi(self):
        project = read("pyproject.toml")
        self.assertRegex(project, r'(?m)^license = "MIT"$')
        self.assertNotIn("License ::", project)  # a license expression and a license classifier cannot be combined
        self.assertRegex(project, r"(?m)^engine = \[")
        for key in ("Documentation", "Source", "Changelog", "Issues"):
            self.assertIn(f"{key} = ", project)

    def test_the_readme_has_no_relative_links_because_pypi_shows_it_without_the_repository(self):
        links = re.findall(r"\]\(([^)\s]+)\)", read("README.md"))
        relative = [x for x in links if not x.startswith(("http://", "https://", "#", "mailto:"))]
        self.assertEqual(relative, [])

    def test_release_and_community_files_exist(self):
        for name in (
            "LICENSE",
            "README.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
            "CODE_OF_CONDUCT.md",
            "docs/contributing-data.md",
            "CITATION.cff",
            ".github/pull_request_template.md",
            ".github/ISSUE_TEMPLATE/bug_report.yml",
            ".github/ISSUE_TEMPLATE/feature_request.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
            ".github/dependabot.yml",
            ".github/workflows/publish.yml",
            "MANIFEST.in",
        ):
            self.assertTrue((REPO_ROOT / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
