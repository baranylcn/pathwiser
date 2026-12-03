"""Tests for the raw-data download, on small local git repositories (no network)."""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from pathwiser.benchmark import fetch as F

HAS_GIT = shutil.which("git") is not None
TEXT = b"line one\nline two\n"
BINARY = bytes([0, 1, 2, 3, 255, 254, 0, 10, 13])


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def make_upstream(root: Path) -> tuple[str, str]:
    """A repository with a text file, a binary file, a file that is not listed and a root file. Returns (path, commit)."""
    repo = root / "upstream"
    (repo / "data").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "data" / "a.txt").write_bytes(TEXT)
    (repo / "data" / "b.bin").write_bytes(BINARY)
    (repo / "docs" / "skip.txt").write_bytes(b"not listed\n")
    (repo / "LICENSE").write_bytes(b"license\n")
    git(repo, "init", "-q")
    git(repo, "config", "uploadpack.allowFilter", "true")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    return repo.as_posix(), git(repo, "rev-parse", "HEAD")


# git turns the line endings of text files into CRLF under core.autocrlf=true and leaves binary files alone
EXPECTED = {
    "data/a.txt": sha(TEXT.replace(b"\n", b"\r\n")),
    "data/b.bin": sha(BINARY),
    "LICENSE": sha(b"license\r\n"),
}


@unittest.skipUnless(HAS_GIT, "git is not installed")
class TestFetch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.url, self.commit = make_upstream(self.root)
        self.dest = self.root / "raw"
        self.dest.mkdir()
        self.quiet = lambda s: None

    def write_sums(self, files: dict[str, str]) -> None:
        lines = [f"{d} *./toy/{rel}" for rel, d in files.items()]
        (self.dest / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_copies_exactly_the_listed_files_byte_for_byte(self):
        n = F.fetch_source("toy", self.url, self.commit, EXPECTED, self.dest, self.quiet)
        self.assertEqual(n, 3)
        out = self.dest / "toy"
        self.assertEqual(sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()), sorted(EXPECTED))
        self.assertEqual((out / "data" / "b.bin").read_bytes(), BINARY)
        self.assertTrue(F.is_complete(out, EXPECTED))

    def test_a_wrong_checksum_is_an_error_and_names_the_file(self):
        bad = dict(EXPECTED, **{"data/a.txt": "0" * 64})
        with self.assertRaises(F.FetchError) as cm:
            F.fetch_source("toy", self.url, self.commit, bad, self.dest, self.quiet)
        self.assertIn("data/a.txt", str(cm.exception))
        self.assertIn("checksum", str(cm.exception))

    def test_a_listed_file_that_is_not_in_the_commit_is_an_error(self):
        with self.assertRaises(F.FetchError):
            F.fetch_source(
                "toy", self.url, self.commit, dict(EXPECTED, **{"data/missing.txt": "0" * 64}), self.dest, self.quiet
            )

    def test_an_unknown_commit_or_url_fails_with_a_git_message(self):
        with self.assertRaises(F.FetchError):
            F.fetch_source("toy", self.url, "f" * 40, EXPECTED, self.dest, self.quiet)
        with self.assertRaises(F.FetchError):
            F.fetch_source("toy", (self.root / "nowhere").as_posix(), self.commit, EXPECTED, self.dest, self.quiet)

    def test_complete_datasets_are_skipped_until_forced(self):
        self.write_sums(EXPECTED)
        with mock.patch.dict(F.SOURCES, {"toy": {"url": self.url, "commit": self.commit}}):
            logs: list[str] = []
            self.assertEqual(F.fetch_raw(self.dest, ["toy"], log=logs.append), {"toy": 3})
            self.assertTrue(any("files fetched" in line for line in logs))
            logs.clear()
            F.fetch_raw(self.dest, ["toy"], log=logs.append)
            self.assertTrue(any("already complete" in line for line in logs))
            (self.dest / "toy" / "data" / "a.txt").write_bytes(b"damaged")
            logs.clear()
            F.fetch_raw(
                self.dest, ["toy"], log=logs.append
            )  # a damaged file makes the dataset incomplete, so it is fetched again
            self.assertTrue(any("files fetched" in line for line in logs))
            self.assertTrue(F.is_complete(self.dest / "toy", EXPECTED))
            logs.clear()
            F.fetch_raw(self.dest, ["toy"], force=True, log=logs.append)
            self.assertTrue(any("files fetched" in line for line in logs))

    def test_default_selection_leaves_out_unused_datasets(self):
        self.write_sums(EXPECTED)
        sums = {name: {"x": "0" * 64} for name in F.SOURCES}
        with (
            mock.patch.object(F, "expected_files", return_value=sums),
            mock.patch.object(F, "is_complete", return_value=True),
        ):
            self.assertNotIn("multiwoz", F.fetch_raw(self.dest, log=self.quiet))
            self.assertIn("multiwoz", F.fetch_raw(self.dest, with_unused=True, log=self.quiet))

    def test_unknown_dataset_names_are_refused(self):
        self.write_sums(EXPECTED)
        with self.assertRaises(F.FetchError):
            F.fetch_raw(self.dest, ["nope"], log=self.quiet)

    def test_command_line_reports_a_missing_checksum_file_without_a_traceback(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = F.main(["--dest", str(self.root / "empty")])
        self.assertEqual(code, 2)
        self.assertIn("SHA256SUMS.txt", err.getvalue())


class TestChecksumFile(unittest.TestCase):
    def test_parser_groups_by_dataset_and_ignores_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "SHA256SUMS.txt"
            p.write_text("aa *./sgd/train/x.json\n\nbb *./sgd/LICENSE\ncc *./star/a b.txt\n", encoding="utf-8")
            got = F.expected_files(p)
        self.assertEqual(got, {"sgd": {"train/x.json": "aa", "LICENSE": "bb"}, "star": {"a b.txt": "cc"}})

    def test_the_committed_checksums_cover_every_known_source(self):
        from pathwiser.paths import DATA_DIR

        got = F.expected_files(DATA_DIR / "raw" / "SHA256SUMS.txt")
        self.assertEqual(set(got), set(F.SOURCES))
        self.assertTrue(all(len(d) == 64 for files in got.values() for d in files.values()))

    def test_every_pinned_commit_is_a_full_hash(self):
        for name, src in F.SOURCES.items():
            self.assertRegex(src["commit"], r"^[0-9a-f]{40}$", name)
            self.assertTrue(src["url"].startswith("https://github.com/"), name)


if __name__ == "__main__":
    unittest.main()
