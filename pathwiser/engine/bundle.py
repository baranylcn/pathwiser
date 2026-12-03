"""Model bundles: a directory that holds everything the engine needs to route (scorers, fusion, threshold) and a manifest.

Layout::

    bundle.json              format, system, thresholds, preprocessing options, file checksums
    scorers/<name>/...       one folder per scorer (``scorer.json`` / ``head.json`` plus the weights)
    decision/fusion.joblib   the score fusion, when the system fuses

The weights of tree and regression models are stored with joblib, which is pickle: load only bundles that you or someone you trust built.
Every file is checksummed in ``bundle.json`` and the checksums are verified on load, so a damaged or edited bundle is refused.
The frozen sentence encoders are not part of a bundle; they are referenced by name and fetched by ``sentence-transformers``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from pathwiser import __version__
from pathwiser.benchmark.records import ModelDataConfig
from pathwiser.decision.system import Pipeline, System
from pathwiser.engine.errors import BundleError
from pathwiser.scorers.embedding_head import EmbeddingHead
from pathwiser.scorers.embedding_pair import EmbeddingPairModel

FORMAT = 1
MANIFEST = "bundle.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scorer_kind(scorer) -> str:
    if isinstance(scorer, EmbeddingPairModel):
        return f"embedding_pair:{scorer.learner}"
    if isinstance(scorer, EmbeddingHead):
        return "embedding_head"
    raise BundleError(f"cannot save a scorer of type {type(scorer).__name__}")


def _empty_scorer(kind: str):
    if kind.startswith("embedding_pair:"):
        return EmbeddingPairModel(
            learner=kind.split(":", 1)[1], cache_dir=None
        )  # serving never writes embedding caches
    if kind == "embedding_head":
        return EmbeddingHead(cache_dir=None)
    raise BundleError(f"unsupported scorer kind {kind!r} (a newer bundle format?)")


def _files(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): _sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.name not in (MANIFEST, "MODEL_CARD.md")  # the card is documentation, written after the bundle
    }


def save_bundle(
    directory: str | Path,
    *,
    name: str,
    scorers: dict[str, object],
    pipeline: Pipeline,
    preprocessing: ModelDataConfig,
    data_version: str,
    notes: dict | None = None,
) -> dict:
    """Write a bundle and return its manifest."""
    import joblib

    system = pipeline.system
    if system.abstention != "tau":
        raise BundleError("bundles support the plain threshold rule only (abstention='tau')")
    if set(scorers) != set(system.models):
        raise BundleError(f"scorers {sorted(scorers)} do not match the system's models {sorted(system.models)}")
    root = Path(directory)
    if (root / MANIFEST).exists():
        raise BundleError(f"{root} already holds a bundle; choose a new directory")
    root.mkdir(parents=True, exist_ok=True)
    kinds = {}
    for model, scorer in scorers.items():
        kinds[model] = _scorer_kind(scorer)
        scorer.save(root / "scorers" / model)
    if system.fuse:
        (root / "decision").mkdir(exist_ok=True)
        joblib.dump(pipeline.fusion, root / "decision" / "fusion.joblib")
    files = _files(root)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    manifest = {
        "format": FORMAT,
        "name": name,
        "model_version": f"{name}@{digest[:12]}",
        "pathwiser_version": __version__,
        "data_version": data_version,
        "system": {"label": system.label, "models": list(system.models), "fuse": system.fuse, "abstention": "tau"},
        "scorers": {m: {"kind": kinds[m]} for m in system.models},
        "threshold": float(pipeline.tau),
        "preprocessing": asdict(preprocessing),
        "notes": notes or {},
        "files": files,
    }
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


def read_manifest(directory: str | Path) -> dict:
    path = Path(directory) / MANIFEST
    if not path.exists():
        raise BundleError(f"{directory} is not a bundle (no {MANIFEST})")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise BundleError(
            f"bundle format {manifest.get('format')!r} is not supported (this version reads format {FORMAT})"
        )
    return manifest


def load_bundle(
    directory: str | Path, verify: bool = True
) -> tuple[dict[str, object], Pipeline, ModelDataConfig, dict]:
    """Scorers, a ready pipeline, the preprocessing options and the manifest of a bundle."""
    import joblib

    root = Path(directory)
    manifest = read_manifest(root)
    if verify:
        now = _files(root)
        if now != manifest["files"]:
            changed = sorted(k for k in set(now) | set(manifest["files"]) if now.get(k) != manifest["files"].get(k))
            raise BundleError(f"bundle files differ from their recorded checksums: {changed[:5]}")
    info = manifest["system"]
    system = System(tuple(info["models"]), abstention=info["abstention"], fuse=info["fuse"], name=info["label"])
    scorers = {}
    for model, spec in manifest["scorers"].items():
        scorer = _empty_scorer(spec["kind"])
        scorer.load(root / "scorers" / model)
        scorers[model] = scorer
    pipeline = Pipeline(system)
    pipeline.tau = float(manifest["threshold"])
    if system.fuse:
        pipeline.fusion = joblib.load(root / "decision" / "fusion.joblib")
    return scorers, pipeline, ModelDataConfig(**manifest["preprocessing"]), manifest
