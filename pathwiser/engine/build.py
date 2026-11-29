"""Build a model bundle: fit the scorers on the training split, fit fusion and threshold on validation, save everything.

    pathwiser engine build --out models/engine-v1
    pathwiser engine build --out models/engine-v1 --system "st_lgbm|tau"

By default the system is the one that ``pathwiser report dev`` selected (``reports/decision/<version>/selection.json``). The test split and the
external sets are not read. Fitting follows the same protocol as the reports, so the threshold is the validation-tuned one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pathwiser.decision.system import Pipeline, System
from pathwiser.engine.bundle import save_bundle
from pathwiser.engine.errors import BundleError
from pathwiser.paths import REPORTS_DIR
from pathwiser.scorers.registry import build_named
from pathwiser.storage.dataset import DEFAULT_DATA_DIR, load_manifest, load_split, main_examples


def build_engine(
    out: str | Path, system_label: str, data_dir: Path = DEFAULT_DATA_DIR, name: str | None = None, log=print
) -> dict:
    system = System.from_label(system_label)
    if system.abstention != "tau":
        raise BundleError("bundles support the plain threshold rule only; pick a system that ends in |tau")
    manifest = load_manifest(data_dir)
    train = main_examples(load_split("train", data_dir))
    val = main_examples(load_split("val", data_dir))
    scorers, by_model = {}, {}
    for model in system.models:
        log(f"  fitting {model} on {len(train):,} training examples")
        scorer = build_named(model)
        scorer.fit(train)
        scorers[model] = scorer
        by_model[model] = scorer.score(val)
    pipeline = Pipeline(system).fit(val, by_model)
    log(f"  threshold {pipeline.tau:.4f} tuned on {len(val):,} validation examples")
    bundle = save_bundle(
        out,
        name=name or Path(out).name,
        scorers=scorers,
        pipeline=pipeline,
        preprocessing=_preprocessing(data_dir),
        data_version=manifest["version"],
        notes={
            "intended_use": "research preview: scores are relevance scores, not probabilities; see docs/decision-layer.md for measured accuracy",
            "fitted_on": f"{len(train)} training and {len(val)} validation examples of {manifest['version']}",
        },
    )
    log(f"  bundle {bundle['model_version']} written to {out}")
    return bundle


def _preprocessing(data_dir: Path):
    from pathwiser.benchmark.records import ModelDataConfig

    opts = load_manifest(data_dir).get("preprocessing", {})
    fields = ModelDataConfig.__dataclass_fields__
    return ModelDataConfig(**{k: v for k, v in opts.items() if k in fields})


def default_system(version: str) -> str:
    path = REPORTS_DIR / "decision" / version / "selection.json"
    if not path.exists():
        raise BundleError(f"{path} not found; run `pathwiser report dev` or pass --system")
    return json.loads(path.read_text(encoding="utf-8"))["chosen"]


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(prog=prog, description="Build a model bundle for the decision engine.")
    p.add_argument("--out", type=Path, required=True, help="directory to write (must not hold a bundle yet)")
    p.add_argument("--system", help="system label, e.g. 'st_lgbm|tau' (default: the selected system of the reports)")
    p.add_argument(
        "--data", type=Path, default=DEFAULT_DATA_DIR, help="model-ready data directory (default: data/model/v1)"
    )
    p.add_argument("--name", help="bundle name (default: the output directory name)")
    a = p.parse_args(argv)
    try:
        label = a.system or default_system(load_manifest(a.data)["source_version"])
        build_engine(a.out, label, a.data, a.name, log=lambda s: print(s, file=sys.stderr, flush=True))
    except (BundleError, ValueError) as e:
        p.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
