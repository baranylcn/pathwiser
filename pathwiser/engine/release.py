"""Model cards, release archives and downloading of pretrained bundles.

    pathwiser engine pack --bundle models/engine-v1 --out dist/engine-v1.zip     # writes MODEL_CARD.md, then a reproducible zip
    pathwiser engine fetch engine-v1                                           # download, verify the SHA-256, unpack into models/

``Engine.pretrained()`` does the second step on first use. Archives are reproducible: sorted entries and fixed timestamps, so packing the same
bundle twice gives the same SHA-256, which is what ``KNOWN_BUNDLES`` pins. Bundles are pickles; fetch only bundles whose checksum you trust.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from pathwiser.engine.bundle import MANIFEST, read_manifest
from pathwiser.engine.errors import BundleError
from pathwiser.storage.hashing import sha256_file

RELEASES = "https://github.com/baranylcn/pathwiser/releases/download"
# name -> where the archive lives and its SHA-256 (made by `pathwiser engine pack`)
KNOWN_BUNDLES: dict[str, dict] = {
    "engine-v1": {
        "url": f"{RELEASES}/engine-v1/engine-v1.zip",
        "sha256": "1d1f553372a4ecfde3b083da78d7cff0e515d9c72e78f9ac6cb82e6c4e1cfb66",
        "size": 990220,
    }
}
ZIP_TIME = (2026, 1, 1, 0, 0, 0)
CARD = "MODEL_CARD.md"

SOURCES = (
    (
        "Schema-Guided Dialogue (SGD, SGD-X)",
        "CC BY-SA 4.0",
        "https://github.com/google-research-datasets/dstc8-schema-guided-dialogue",
    ),
    ("STAR", "MIT", "https://github.com/RasaHQ/STAR"),
    ("ABCD", "MIT", "https://github.com/asappresearch/abcd"),
    ("Banking77", "CC BY 4.0", "https://github.com/PolyAI-LDN/task-specific-datasets"),
    ("CLINC150", "CC BY 3.0", "https://github.com/clinc/oos-eval"),
    ("HWU64", "CC BY 4.0", "https://github.com/xliuhw/NLU-Evaluation-Data"),
)

# Measured results of the system in `engine-v1` (docs/decision-layer.md); other bundles get no table.
RESULTS = {
    "engine-v1": (
        ("benchmark test split (30,717 examples; held-out conditions and services)", 0.888, 0.802),
        ("`realistic-v1` (LLM-authored, new business contexts)", 0.792, 0.657),
        ("`realistic-v2` (LLM-authored, 36 unseen contexts, 14 styles)", 0.693, 0.523),
    )
}


def model_card(bundle: Path) -> str:
    """The text of ``MODEL_CARD.md`` for a bundle directory (facts from ``bundle.json`` and the scorer files)."""
    m = read_manifest(bundle)
    system = m["system"]
    encoders = []
    for name in system["models"]:
        for meta in ("scorer.json", "head.json"):
            f = bundle / "scorers" / name / meta
            if f.exists():
                params = json.loads(f.read_text(encoding="utf-8"))["params"]
                encoders.append(f"`{params['embedding_model']}` (in `{name}`)")
    lines = [
        f"# {m['name']}",
        "",
        f"Version `{m['model_version']}`, built with pathwiser {m['pathwiser_version']} from the dataset version `{m['data_version']}`.",
        "A research preview: it routes a message to one of several candidate branches, described in plain language at request time, or",
        "says that none fits (`no_match`). Load it with `pathwiser.Engine.load(...)`; see `docs/engine.md` in the repository.",
        "",
        "## How it works",
        "",
        f"System `{system['label']}`. Frozen pretrained sentence encoders ({', '.join(encoders)}) turn the message, the conversation and each",
        "condition description into vectors; a LightGBM model per encoder scores each (conversation, condition) pair from similarity features; a",
        f"logistic regression fuses the scores; the decision threshold is {m['threshold']:.4f}, tuned on a validation split. No large language model",
        "is called. Condition ids are never shown to the model, only their descriptions.",
        "",
        "## Measured results",
        "",
    ]
    rows = RESULTS.get(m["name"])
    if rows:
        lines += ["| Evaluation set | Top-1 | Decision accuracy |", "|---|---:|---:|"]
        lines += [f"| {label} | {top1:.3f} | {dec:.3f} |" for label, top1, dec in rows]
        lines += [
            "",
            "Decision accuracy counts a `no_match` example as correct when the system abstains. The two `realistic` sets were written by language",
            "models, checked by model annotators and **not audited by humans**. Details and intervals: `docs/decision-layer.md`.",
        ]
    else:
        lines.append("See `docs/decision-layer.md` in the repository.")
    lines += [
        "",
        "## Limits",
        "",
        "- Accuracy drops a lot on business contexts that differ from the training data (about 52% correct decisions on `realistic-v2`).",
        "- English only. Two to ten candidate conditions per request. Scores are relevance scores, not probabilities. No `ambiguous` outcome.",
        "- It is not a replacement for deterministic business rules where those are more reliable.",
        "",
        "## Training data and license",
        "",
        "Trained on a routing benchmark built from these public datasets (their licenses apply to the data):",
        "",
    ]
    lines += [f"- {name}, {lic}: {url}" for name, lic, url in SOURCES]
    lines += [
        "",
        "Condition descriptions other than SGD's are language-model drafts that were not reviewed by humans.",
        "The pathwiser code is MIT licensed. SGD is licensed CC BY-SA 4.0, which has a share-alike condition. Whether the weights of a model trained on such",
        "data are adapted material under that license is not settled, and the maintainers do not give legal advice: use the weights for research and",
        "evaluation with attribution to the sources above, and check the licenses yourself before any other use.",
        "",
        "## Security",
        "",
        "The weights of the tree and regression models are stored with joblib, which is pickle. Load only bundles whose SHA-256 you trust.",
        "Every file of the bundle is checksummed in `bundle.json` and verified on load.",
        "",
    ]
    return "\n".join(lines)


def write_model_card(bundle: str | Path) -> Path:
    path = Path(bundle) / CARD
    path.write_text(model_card(Path(bundle)), encoding="utf-8", newline="\n")
    return path


def pack_bundle(bundle: str | Path, out: str | Path) -> dict:
    """Write the model card and a reproducible zip (``<bundle name>/...``); returns its SHA-256 and size."""
    src, out = Path(bundle), Path(out)
    read_manifest(src)
    write_model_card(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    root = src.name
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted((p for p in src.rglob("*") if p.is_file()), key=lambda p: p.relative_to(src).as_posix()):
            info = zipfile.ZipInfo(f"{root}/{path.relative_to(src).as_posix()}", ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, path.read_bytes())
    return {"file": str(out), "sha256": sha256_file(out), "size": out.stat().st_size}


def _download(url: str, to: Path) -> None:
    if not url.startswith(("https://", "file://")):
        raise BundleError(f"refusing to download {url!r}: only https:// and file:// URLs are supported")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(to, "wb") as f:  # noqa: S310 - scheme checked above
            shutil.copyfileobj(response, f)
    except urllib.error.HTTPError as e:
        hint = " (the release asset does not exist yet; has the release been published?)" if e.code == 404 else ""
        raise BundleError(f"could not download {url}: HTTP {e.code}{hint}") from e
    except OSError as e:
        raise BundleError(f"could not download {url}: {e}") from e


def fetch_bundle(
    source: str, dest: str | Path = "models", sha256: str | None = None, force: bool = False, log=print
) -> Path:
    """Download a bundle archive (a name in ``KNOWN_BUNDLES`` or a URL with its ``sha256``), verify it and unpack it into ``dest``."""
    if source in KNOWN_BUNDLES:
        spec = KNOWN_BUNDLES[source]
        url, expected = spec["url"], sha256 or spec["sha256"]
    else:
        if sha256 is None:
            raise BundleError(
                f"{source!r} is not a known bundle ({sorted(KNOWN_BUNDLES)}); pass its SHA-256 to fetch from a URL"
            )
        url, expected = source, sha256
    dest = Path(dest)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "bundle.zip"
        log(f"  downloading {url}")
        _download(url, archive)
        got = sha256_file(archive)
        if got != expected:
            raise BundleError(f"checksum mismatch for {url}: expected {expected}, got {got}")
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            tops = {n.split("/", 1)[0] for n in names}
            if len(tops) != 1 or any(n.startswith(("/", "..")) or ".." in Path(n).parts for n in names):
                raise BundleError(
                    "unexpected archive layout (one top-level folder is required, no absolute or parent paths)"
                )
            target = dest / tops.pop()
            if target.exists():
                if not force:
                    raise BundleError(f"{target} already exists (use force to replace it)")
                shutil.rmtree(target)
            dest.mkdir(parents=True, exist_ok=True)
            for info in z.infolist():
                out = (dest / info.filename).resolve()
                if not out.is_relative_to(dest.resolve()):
                    raise BundleError(f"unsafe path in archive: {info.filename}")
            z.extractall(dest)
    if not (target / MANIFEST).exists():
        raise BundleError(f"{target} holds no {MANIFEST}")
    log(f"  unpacked to {target}")
    return target


def main_pack(argv: list[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description="Write the model card into a bundle and pack it as a reproducible zip."
    )
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="zip file to write, e.g. dist/engine-v1.zip")
    a = p.parse_args(argv)
    try:
        info = pack_bundle(a.bundle, a.out)
    except BundleError as e:
        p.error(str(e))
    print(json.dumps(info, indent=2))
    return 0


def main_fetch(argv: list[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description="Download a pretrained bundle, verify its SHA-256 and unpack it."
    )
    p.add_argument(
        "source", nargs="?", default="engine-v1", help=f"bundle name {sorted(KNOWN_BUNDLES)} or an https/file URL"
    )
    p.add_argument("--dest", type=Path, default=Path("models"), help="directory to unpack into (default: models)")
    p.add_argument("--sha256", help="expected SHA-256 (required for URLs)")
    p.add_argument("--force", action="store_true", help="replace an existing bundle of the same name")
    a = p.parse_args(argv)
    try:
        target = fetch_bundle(a.source, a.dest, a.sha256, a.force, log=lambda s: print(s, file=sys.stderr, flush=True))
    except BundleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(target)
    return 0
