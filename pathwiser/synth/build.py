"""Build model-ready evaluation sets from authored scenarios.

A set is described by an entry of ``SETS``. The build checks the scenarios (against their specifications when the set has any), applies the
planned noise, converts to listwise records, attaches the blind-verification status, runs the leakage checks and writes
``data/model/<version>/{<split>.jsonl, manifest.json}``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from pathwiser.benchmark.records import ModelDataConfig
from pathwiser.paths import DATA_DIR
from pathwiser.storage.hashing import sha256_file
from pathwiser.synth import check, leakage
from pathwiser.synth import styles as S
from pathwiser.synth.prepare import apply_drops, prepare
from pathwiser.synth.scenarios import build_records, load_scenarios, validate_scenarios
from pathwiser.synth.verify import attach_verification

SETS = {
    "realistic_v1": {
        "src": DATA_DIR / "curated" / "realistic_v1",
        "out": DATA_DIR / "model" / "realistic-v1",
        "version": "realistic-v1",
        "id_prefix": "rl",
        "dataset": "realistic",
        "tier": "R",
        "model_split": "test",
        "specs": False,
        "criteria": False,
        "purpose": "external stress test; never used for training, tuning or threshold selection",
        "generator": "claude-sonnet-5-5",
        "references": ["v1"],
    },
    "realistic_v2": {
        "src": DATA_DIR / "curated" / "realistic_v2",
        "out": DATA_DIR / "model" / "realistic-v2",
        "version": "realistic-v2",
        "id_prefix": "r2",
        "dataset": "realistic_v2",
        "tier": "R2",
        "model_split": "test",
        "specs": True,
        "criteria": True,
        "purpose": "fresh external evaluation set; never used to fit, tune or select",
        "generator": "claude-opus (subagents)",
        "references": ["v1", "realistic-v1"],
    },
    "synth_val_v1": {
        "src": DATA_DIR / "curated" / "synth_val_v1",
        "out": DATA_DIR / "model" / "synth-val-v1",
        "version": "synth-val-v1",
        "id_prefix": "sv",
        "dataset": "synth_val",
        "tier": "S",
        "model_split": "test",
        "specs": True,
        "criteria": "synthetic",
        "min_scenarios": 30,
        "purpose": "validation set on held-out business groups, used to gate synthetic training data; never used to fit",
        "generator": "claude-sonnet-5-5 (subagents, one batch each)",
        "references": ["v1", "realistic-v1", "realistic-v2"],
        "leak_policy": "drop",
    },
    "synth_val_v2": {
        "src": DATA_DIR / "curated" / "synth_val_v2",
        "out": DATA_DIR / "model" / "synth-val-v2",
        "version": "synth-val-v2",
        "id_prefix": "sw",
        "dataset": "synth_val",
        "tier": "S",
        "model_split": "test",
        "specs": True,
        "criteria": "synthetic",
        "min_scenarios": 50,
        "purpose": "second validation set on the held-out `synth_val` groups, pooled with synth-val-v1 for development; never used to fit",
        "generator": "claude-sonnet-5-5 (subagents, one batch each)",
        "references": ["v1", "realistic-v1", "realistic-v2", "synth-val-v1", "synth-train-pilot-v1"],
        "reference_splits": {"v1": ["val", "test"]},
        "leak_policy": "drop",
    },
    "synth_test_v1": {
        "src": DATA_DIR / "curated" / "synth_test_v1",
        "out": DATA_DIR / "model" / "synth-test-v1",
        "version": "synth-test-v1",
        "id_prefix": "sz",
        "dataset": "synth_test",
        "tier": "S",
        "model_split": "test",
        "specs": True,
        "criteria": "synthetic",
        "min_scenarios": 70,
        "allow_held_out_styles": True,
        "purpose": "test set on the held-out `synth_test` groups, never read before the final confirmation of Phase A",
        "generator": "claude-sonnet-5-5 (subagents, one batch each)",
        "references": ["v1", "realistic-v1", "realistic-v2", "synth-val-v1", "synth-val-v2", "synth-train-pilot-v1"],
        "reference_splits": {"v1": ["val", "test"]},
        "leak_policy": "drop",
    },
    "synth_train_v2": {
        "src": DATA_DIR / "curated" / "synth_train_v2",
        "out": DATA_DIR / "model" / "synth-train-v2",
        "version": "synth-train-v2",
        "id_prefix": "t2",
        "dataset": "synth_train",
        "tier": "S",
        "model_split": "train",
        "specs": True,
        "criteria": "synthetic",
        "min_scenarios": 250,
        "purpose": "scale-up of the synthetic training data (diverse business contexts, seen styles only); training only",
        "generator": "claude-sonnet-5-5 (subagents, one batch each)",
        "references": ["v1", "realistic-v1", "realistic-v2", "synth-val-v1", "synth-val-v2", "synth-test-v1"],
        "reference_splits": {"v1": ["val", "test"]},
        "leak_policy": "drop",
    },
    "synth_train_pilot": {
        "src": DATA_DIR / "curated" / "synth_train_pilot",
        "out": DATA_DIR / "model" / "synth-train-pilot-v1",
        "version": "synth-train-pilot-v1",
        "id_prefix": "tp",
        "dataset": "synth_train",
        "tier": "S",
        "model_split": "train",
        "specs": True,
        "criteria": "synthetic",
        "min_scenarios": 140,
        "purpose": "pilot of the synthetic training data (diverse business contexts, seen styles only); training only",
        "generator": "claude-sonnet-5-5 (subagents, one batch each)",
        "references": ["v1", "realistic-v1", "realistic-v2", "synth-val-v1"],
        "reference_splits": {"v1": ["val", "test"]},
        "leak_policy": "drop",
    },
}


def acceptance(manifest: dict) -> dict:
    """The acceptance criteria of ``realistic-v2`` (fixed in docs/synthetic-data.md before the data was generated)."""
    verified = manifest["quality"]["blind_verified"]
    personas = manifest["persona_counts"]
    leak = manifest["leakage"]
    checks = {
        "at_least_75_scenarios": manifest["n_scenarios"] >= 75,
        "at_least_350_examples": manifest["n_examples"] >= 350,
        "heldout_personas_at_least_30_each": all(personas.get(p, 0) >= 30 for p in S.HELDOUT_PERSONAS),
        "no_exact_leakage": not (
            leak["exact_messages"] or leak["exact_conditions"] or leak["duplicate_messages_within"]
        ),
        "near_duplicate_flags_resolved": leak["near_messages_flagged"] == 0
        and leak["near_conditions_flagged"] in (0, None),
        "all_examples_blind_verified": verified["status_counts"].get("blind_verified", 0) == manifest["n_examples"],
        "every_disagreement_resolved": verified["blind_verified_examples"] > 0
        and verified["blind_verified_examples"] == verified["all_passes_agree_with_intended"],
    }
    checks["all"] = all(checks.values())
    return checks


def acceptance_synthetic(manifest: dict, min_scenarios: int, allow_held_out_styles: bool = False) -> dict:
    """Acceptance criteria of a synthetic training or validation set (same spirit as ``acceptance``, sized for its purpose)."""
    verified = manifest["quality"]["blind_verified"]
    leak = manifest["leakage"]
    n = manifest["n_examples"]
    heldout_noise = sum(manifest["noise_applied_counts"].get(x, 0) for x in S.NOISE_HELDOUT)
    heldout_personas = sum(manifest["persona_counts"].get(p, 0) for p in S.HELDOUT_PERSONAS)
    first_round = manifest["annotation"]["first_round_agreement"]
    checks = {
        "enough_scenarios": manifest["n_scenarios"] >= min_scenarios,
        "no_held_out_styles": allow_held_out_styles or (heldout_noise == 0 and heldout_personas == 0),
        "no_leakage_left": not (leak["exact_messages"] or leak["exact_conditions"] or leak["duplicate_messages_within"])
        and leak["near_messages_flagged"] == 0
        and leak["near_conditions_flagged"] in (0, None),
        "all_examples_blind_verified": verified["status_counts"].get("blind_verified", 0) == n,
        "all_passes_agree_with_intended": n > 0 and verified["all_passes_agree_with_intended"] == n,
        "first_round_agreement_at_least_95pct": first_round is not None and first_round >= 0.95,
    }
    checks["all"] = all(checks.values())
    return checks


def _leaky_ids(leak: dict) -> tuple[set[str], set[str]]:
    """Example ids and scenario ids that a leakage report flags (exact or near duplicates of protected reference texts)."""
    examples = {x["id"] for key in ("exact_messages", "near_messages", "duplicate_messages_within") for x in leak[key]}
    scenarios = {x["id"].split(".")[0] for key in ("exact_conditions", "near_conditions") for x in (leak[key] or [])}
    return examples, scenarios


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write_atomic(directory: Path, name: str, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False, newline="\n") as tmp:
        tmp.write(text)
    Path(tmp.name).replace(directory / name)


def _style_summary(meta: list[dict]) -> dict:
    return {
        "persona_counts": dict(Counter(m["persona"] for m in meta)),
        "style_split_counts": dict(Counter(m["style_split"] for m in meta)),
        "noise_planned_counts": dict(Counter(m["noise_planned"] for m in meta)),
        "noise_applied_counts": dict(Counter(m["noise_applied"] for m in meta)),
        "tag_counts": dict(Counter(t for m in meta for t in m["tags"])),
    }


def build_set(
    name: str, log=print, use_embeddings: bool = True, encoder=None, reference_dirs: list[Path] | None = None
) -> dict:
    cfg = SETS[name]
    src, out = Path(cfg["src"]), Path(cfg["out"])
    scenarios, hashes = load_scenarios(src)
    dropped_path, verification_path = src / "dropped.json", src / "blind_verification.json"
    dropped = _read_json(dropped_path, [])
    specs = None
    if cfg["specs"]:
        specs = json.loads((src / "specs.json").read_text(encoding="utf-8"))
        scenarios, specs = apply_drops(scenarios, specs, dropped)
        problems = check.validate_generated(scenarios, specs)
        if problems:
            raise ValueError("generated scenarios do not follow their specs:\n  " + "\n  ".join(problems[:30]))
        scenarios = prepare(
            scenarios,
            specs,
            id_prefix=cfg["id_prefix"],
            dataset=cfg["dataset"],
            tier=cfg["tier"],
            model_split=cfg["model_split"],
        )
    else:
        validate_scenarios(scenarios)
    model_cfg = ModelDataConfig()
    records = build_records(scenarios, model_cfg)
    verification = _read_json(verification_path, None)
    for f in (src / "specs.json", src / "generation.json", verification_path, dropped_path):
        if f.exists():
            hashes[f.name] = sha256_file(f)

    refs = (
        reference_dirs
        if reference_dirs is not None
        else [DATA_DIR / "model" / r for r in cfg["references"] if (DATA_DIR / "model" / r).exists()]
    )

    def check_leakage(recs: list[dict], scs: list[dict]) -> dict:
        messages = {r["example_id"]: r["meta"].get("clean_message", r["input"]["message"]) for r in recs}
        conditions = {f"{sc['id']}.{c}": t for sc in scs for c, t in sc["conditions"].items()}
        return leakage.leakage_report(
            messages,
            conditions,
            refs,
            encoder=encoder,
            use_embeddings=use_embeddings,
            reference_splits=cfg.get("reference_splits"),
        )

    leak = check_leakage(records, scenarios)
    leak_dropped = None
    if cfg.get("leak_policy") == "drop":
        # a training or validation set loses what resembles protected evaluation text instead of asking for a manual fix
        ex_ids, sc_ids = _leaky_ids(leak)
        scenario_of = {r["example_id"]: r["meta"]["dialogue_id"].split(":", 1)[1] for r in records}
        lost = {e for e in scenario_of if e in ex_ids or scenario_of[e] in sc_ids}
        leak_dropped = {
            "examples": len(lost),
            "scenarios_with_flagged_conditions": sorted(sc_ids),
            "examples_flagged_messages": len(ex_ids & set(scenario_of)),
            "first_pass": {
                "exact_messages": len(leak["exact_messages"]),
                "exact_conditions": len(leak["exact_conditions"]),
                "near_messages": len(leak["near_messages"]),
                "near_conditions": len(leak["near_conditions"] or []),
                "duplicate_messages_within": len(leak["duplicate_messages_within"]),
            },
        }
        if lost:
            records = [r for r in records if r["example_id"] not in lost]
            kept_scenarios = {scenario_of[r["example_id"]] for r in records}
            scenarios = [sc for sc in scenarios if sc["id"] in kept_scenarios]
            leak = check_leakage(records, scenarios)
    blind = attach_verification(records, verification)
    annotated = len((verification or {}).get("examples", {}))
    contested = sum(1 for d in dropped if str(d.get("reason", "")).startswith("annotator disagreement"))
    meta = [r["meta"] for r in records]
    manifest = {
        "version": cfg["version"],
        "purpose": cfg["purpose"],
        "quality": {
            "origin": "llm_generated",
            "generator": cfg["generator"],
            "human_audited": False,
            "blind_verified": blind,
            "note": "not 'gold' until audited by a human",
        },
        "source_files_sha256": hashes,
        "n_scenarios": len(scenarios),
        "n_examples": len(records),
        "dropped_examples": [{k: d[k] for k in ("scenario", "i", "reason")} for d in dropped],
        "label_counts": dict(Counter(m["label_type"] for m in meta)),
        "nm_kind_counts": dict(Counter(m["nm_kind"] for m in meta if m["nm_kind"])),
        "candidate_size_counts": dict(sorted(Counter(m["n_candidates"] for m in meta).items())),
        "context_counts": dict(Counter(next(s for s in m["slices"] if s.startswith("ctx:")) for m in meta)),
        "domains": sorted({sc["domain"] for sc in scenarios}),
        "options": {"preprocessing": model_cfg.__dict__},
        "annotation": {
            "annotated_examples": annotated,
            "dropped_for_disagreement": contested,
            "first_round_agreement": round((annotated - contested) / annotated, 4) if annotated else None,
        },
        "leakage_dropped": leak_dropped,
        "leakage": {
            "references": list(cfg["references"]),
            "reference_messages": leak["reference_messages"],
            "reference_conditions": leak["reference_conditions"],
            "exact_messages": leak["exact_messages"],
            "exact_conditions": leak["exact_conditions"],
            "duplicate_messages_within": leak["duplicate_messages_within"],
            "duplicate_conditions_within": leak["duplicate_conditions_within"],
            "near_messages_flagged": len(leak["near_messages"]),
            "near_messages": leak["near_messages"],
            "near_conditions_flagged": None if leak["near_conditions"] is None else len(leak["near_conditions"]),
            "near_conditions": leak["near_conditions"],
            "embeddings_checked": leak["embeddings_checked"],
        },
    }
    if specs is not None:
        generation = _read_json(src / "generation.json", {})
        kept = {sc["id"] for sc in scenarios}
        specs = [sp for sp in specs if sp["id"] in kept]
        manifest.update(
            _style_summary(meta),
            sampler_version=generation.get("sampler_version"),
            archetype_counts=dict(Counter(sp["archetype"] for sp in specs)),
            groups=sorted({sp["group"] for sp in specs}),
        )
    criteria = {True: "eval_v2", False: None}.get(cfg["criteria"], cfg["criteria"])
    if criteria == "eval_v2":
        manifest["acceptance"] = acceptance(manifest)
    elif criteria == "synthetic":
        manifest["acceptance"] = acceptance_synthetic(
            manifest, cfg["min_scenarios"], cfg.get("allow_held_out_styles", False)
        )
    out.mkdir(parents=True, exist_ok=True)
    _write_atomic(
        out,
        f"{cfg['model_split']}.jsonl",
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
    )
    _write_atomic(out, "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    status = f"  acceptance: {manifest['acceptance']['all']}" if criteria else ""
    log(f"{cfg['version']}: {len(records)} examples from {len(scenarios)} scenarios -> {out}{status}")
    return manifest


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=prog, description="Build an evaluation, validation or training set from authored scenarios."
    )
    parser.add_argument("--set", choices=sorted(SETS), required=True)
    parser.add_argument(
        "--no-embeddings", action="store_true", help="skip the condition embedding near-duplicate check"
    )
    args = parser.parse_args(argv)
    manifest = build_set(args.set, use_embeddings=not args.no_embeddings)
    print(json.dumps({"n_examples": manifest["n_examples"], "acceptance": manifest.get("acceptance")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
