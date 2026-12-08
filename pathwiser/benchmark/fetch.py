"""Download the raw third-party datasets at the pinned commits and verify them against ``data/raw/SHA256SUMS.txt``.

    pathwiser data fetch                      # every dataset the benchmark uses (about 1 GB)
    pathwiser data fetch --source banking77   # only one
    pathwiser data fetch --with-multiwoz      # also the unused MultiWOZ files listed in the checksums

Needs ``git`` and network access. For each dataset the pinned commit is fetched with a partial, shallow, sparse checkout (only the
directories that the checksum file lists), the listed files are copied to ``data/raw/<name>/`` byte for byte (with the line endings of the recorded
checkout, see ``GIT_FLAGS``) and every file is checked against its recorded SHA-256. A dataset that is already complete and verified is skipped.
The data keeps the licenses of its sources (``data/raw/README.md``).
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from pathwiser.paths import DATA_DIR
from pathwiser.storage.hashing import sha256_file

SOURCES: dict[str, dict[str, str]] = {
    "sgd": {
        "url": "https://github.com/google-research-datasets/dstc8-schema-guided-dialogue",
        "commit": "e852981ae34990f4358979625854259302feaa78",
    },
    "star": {"url": "https://github.com/RasaHQ/STAR", "commit": "3058975092cdd09798e4a3a9e4ae135755824545"},
    "abcd": {"url": "https://github.com/asappresearch/abcd", "commit": "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"},
    "multiwoz": {
        "url": "https://github.com/budzianowski/multiwoz",
        "commit": "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b",
    },
    "banking77": {
        "url": "https://github.com/PolyAI-LDN/task-specific-datasets",
        "commit": "57ec275d8078af65b7731c2a98be812d844a6d6b",
    },
    "clinc150": {"url": "https://github.com/clinc/oos-eval", "commit": "828f8093932c8fe6ca7936c3d2e52903b1c523de"},
    "hwu64": {
        "url": "https://github.com/xliuhw/NLU-Evaluation-Data",
        "commit": "f6071b496b17d71e6eb43f543af0707f4ff30557",
    },
}
UNUSED = ("multiwoz",)  # kept in the checksums, not read by the benchmark
# The recorded checksums come from a checkout made with core.autocrlf=true (git turns the line endings of text files into CRLF). Git applies that
# setting by content on every platform, so using it again reproduces the recorded bytes exactly, also on Linux and macOS.
GIT_FLAGS = ["-c", "core.autocrlf=true", "-c", "core.longpaths=true", "-c", "core.safecrlf=false", "-c", "gc.auto=0"]


class FetchError(RuntimeError):
    pass


def expected_files(sums: Path) -> dict[str, dict[str, str]]:
    """``data/raw/SHA256SUMS.txt`` as ``{dataset: {path relative to the dataset directory: sha256}}``."""
    if not sums.exists():
        raise FetchError(
            f"{sums} not found; it lists the files to download and their checksums. "
            "Run this from a checkout of the repository (git clone https://github.com/baranylcn/pathwiser) or pass --dest."
        )
    out: dict[str, dict[str, str]] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.partition(" *./")
        if not rel:
            continue
        name, _, path = rel.partition("/")
        out.setdefault(name, {})[path] = digest
    return out


def is_complete(dest: Path, files: dict[str, str]) -> bool:
    """Every listed file exists and matches its checksum."""
    return all((dest / rel).is_file() and sha256_file(dest / rel) == digest for rel, digest in files.items())


def _git(args: list[str], cwd: Path) -> None:
    proc = subprocess.run(["git", *GIT_FLAGS, *args], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FetchError(f"git {' '.join(args[:2])} failed: {proc.stderr.strip() or proc.stdout.strip()}")


def _remove(path: Path) -> None:
    def writable(func, p, _):  # git object files are read-only on Windows
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onerror=writable)


def fetch_source(name: str, url: str, commit: str, files: dict[str, str], dest_raw: Path, log=print) -> int:
    """Fetch one dataset into ``dest_raw / name``; returns the number of files. Raises ``FetchError`` on any problem."""
    target = dest_raw / name
    top = sorted({rel.split("/", 1)[0] for rel in files if "/" in rel})
    with tempfile.TemporaryDirectory(prefix=f"pathwiser_fetch_{name}_") as tmp:
        work = Path(tmp) / "repo"
        work.mkdir()
        _git(["init", "-q"], work)
        _git(["remote", "add", "origin", url], work)
        if top:
            _git(["sparse-checkout", "set", "--cone", *top], work)
        _git(["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit], work)
        _git(["checkout", "-q", "FETCH_HEAD"], work)
        for rel, digest in files.items():
            src = work / rel
            if not src.is_file():
                raise FetchError(f"{name}: {rel} is not in commit {commit[:10]}")
            if sha256_file(src) != digest:
                raise FetchError(
                    f"{name}: {rel} does not match its recorded checksum (the upstream file or its line endings differ)"
                )
            out = target / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)
        _remove(work)
    log(f"  {name}: {len(files)} files fetched from {url.rsplit('/', 1)[-1]}@{commit[:10]}")
    return len(files)


def fetch_raw(
    dest_raw: Path, names: list[str] | None = None, with_unused: bool = False, force: bool = False, log=print
) -> dict[str, int]:
    """Fetch the requested datasets (default: every one the benchmark uses). Returns ``{dataset: files}``."""
    expected = expected_files(dest_raw / "SHA256SUMS.txt")
    chosen = names or [n for n in SOURCES if with_unused or n not in UNUSED]
    unknown = [n for n in chosen if n not in SOURCES or n not in expected]
    if unknown:
        raise FetchError(f"unknown dataset(s) {unknown}; known: {sorted(SOURCES)}")
    done: dict[str, int] = {}
    for name in chosen:
        files = expected[name]
        if not force and is_complete(dest_raw / name, files):
            log(f"  {name}: already complete ({len(files)} files verified), skipping")
            done[name] = len(files)
            continue
        done[name] = fetch_source(name, SOURCES[name]["url"], SOURCES[name]["commit"], files, dest_raw, log)
    return done


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description="Download the raw datasets at their pinned commits and verify them."
    )
    p.add_argument("--dest", type=Path, default=DATA_DIR / "raw", help="raw data directory (default: data/raw)")
    p.add_argument("--source", action="append", choices=sorted(SOURCES), help="only this dataset (repeatable)")
    p.add_argument("--with-multiwoz", action="store_true", help="also fetch MultiWOZ, which the benchmark does not use")
    p.add_argument("--force", action="store_true", help="download again even if a dataset is complete")
    a = p.parse_args(argv)
    if shutil.which("git") is None:
        p.error("git is required to fetch the raw datasets")
    try:
        done = fetch_raw(
            a.dest, a.source, a.with_multiwoz, a.force, log=lambda s: print(s, file=sys.stderr, flush=True)
        )
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{sum(done.values())} files in {len(done)} datasets verified against SHA256SUMS.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
