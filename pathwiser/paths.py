"""Locations of the repository directories.

In a source checkout they are the directories next to the package. When Pathwiser is installed from PyPI there is no checkout, and the research
commands (``benchmark``, ``data``, ``report`` ...) work on the current directory instead, so ``pathwiser data fetch`` and the like can be run in
a folder of your choice.
"""

from pathlib import Path


def find_repo_root() -> Path:
    package_parent = Path(__file__).resolve().parents[1]
    return package_parent if (package_parent / "pyproject.toml").is_file() else Path.cwd()


REPO_ROOT = find_repo_root()
DATA_DIR = REPO_ROOT / "data"
CONFIG_DIR = REPO_ROOT / "configs"
REPORTS_DIR = REPO_ROOT / "reports"
