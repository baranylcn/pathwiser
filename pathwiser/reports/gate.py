"""Gate for synthetic training data: does adding it help on unseen business groups without hurting the benchmark?

The candidates are the same scorer trained with growing amounts of synthetic data (smallest first); the reference is the scorer without
it. Evidence: the benchmark validation split (nothing may get worse) and the synthetic validation set on held-out business groups
(the gain). The benchmark test split and the external ``realistic`` sets are not read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pathwiser.evaluation.metrics import predictions, slice_groups, summarize, tune
from pathwiser.evaluation.stats import cluster_bootstrap
from pathwiser.reports.store import Store, ci, fmt, fmt_diff, write_json

GATE_RULE = {
    "statement": "Fixed before any synthetic training data was generated. The largest candidate passes the gate only if all of the following hold.",
    "synthetic_gain": "Top-1 on the synthetic validation set is above the reference (point estimate); the interval is reported",
    "learning_curve": "Top-1 on the synthetic validation set never falls by more than 0.005 from one candidate to the next larger one",
    "benchmark_not_worse": "benchmark validation Top-1 >= reference - 0.005",
    "unseen_service_not_worse": "benchmark validation unseen-service Top-1 >= reference - 0.01",
    "not_read": "benchmark test split and the realistic-v1 / realistic-v2 sets",
}


def gate_verdict(reference: dict, candidates: list[dict]) -> dict:
    """``reference`` / ``candidates``: {val_top1, val_svc_unseen_top1, ext_top1}; candidates ordered from least to most synthetic data."""
    last = candidates[-1]
    curve = [reference["ext_top1"]] + [c["ext_top1"] for c in candidates]
    monotone = all(b >= a - 0.005 for a, b in zip(curve, curve[1:]))
    svc_ok = (
        last["val_svc_unseen_top1"] is None
        or reference["val_svc_unseen_top1"] is None
        or last["val_svc_unseen_top1"] >= reference["val_svc_unseen_top1"] - 0.01
    )
    checks = {
        "synthetic_gain": bool(last["ext_top1"] > reference["ext_top1"]),
        "learning_curve": bool(monotone),
        "benchmark_not_worse": bool(last["val_top1"] >= reference["val_top1"] - 0.005),
        "unseen_service_not_worse": bool(svc_ok),
    }
    checks["pass"] = all(checks.values())
    return checks


def synthetic_gate(
    store: Store, reference: str, candidates: list[str], extra: str, n_boot: int, out_dir: Path, name: str = "gate"
) -> dict:
    models = [reference, *candidates]
    val_recs, val_sc = store.main("val", models)
    stats: dict[str, dict] = {}
    for m in models:
        preds = predictions(val_recs, val_sc[m])
        groups = slice_groups(preds)
        stats[m] = {
            "val_top1": summarize(preds)["top1"],
            "val_mrr": summarize(preds)["mrr"],
            "val_svc_unseen_top1": summarize(groups["svc:unseen"])["top1"] if "svc:unseen" in groups else None,
            "val_cond_unseen_top1": summarize(groups["cond:unseen"])["top1"] if "cond:unseen" in groups else None,
            "tau_val": tune(preds)["tau"],
        }
    ext = store.records(extra)
    systems = {}
    for m in models:
        ep = predictions(ext, store.scores(m, extra))
        systems[m] = (ep, np.array([p.top < stats[m]["tau_val"] for p in ep]))
    boot = cluster_bootstrap(systems, [r["meta"]["dialogue_id"] for r in ext], reference=reference, n_boot=n_boot)
    for m in models:
        stats[m]["ext_top1"] = boot["systems"][m]["top1"]["value"]
        stats[m]["ext_decision_accuracy"] = boot["systems"][m]["decision_accuracy"]["value"]
    verdict = gate_verdict(stats[reference], [stats[c] for c in candidates])
    result = {
        "reference": reference,
        "candidates": candidates,
        "rule": GATE_RULE,
        "validation": {
            m: {k: v for k, v in s.items() if k.startswith("val_") or k == "tau_val"} for m, s in stats.items()
        },
        extra: boot["systems"],
        f"{extra}_difference_to_reference": boot["vs_reference"],
        "verdict": verdict,
    }
    write_json(out_dir / f"{name}.json", result)
    L = [f"# Gate for synthetic training data: `{reference}` vs {', '.join(f'`{c}`' for c in candidates)}", ""]
    L += [GATE_RULE["statement"], ""]
    L += [f"- {k}: {v}" for k, v in GATE_RULE.items() if k != "statement"]
    L += [
        "",
        "## Benchmark validation (nothing may get worse)",
        "",
        "| | Top-1 | MRR | unseen-service Top-1 | unseen-condition Top-1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in models:
        s = stats[m]
        L.append(
            f"| `{m}` | {fmt(s['val_top1'])} | {fmt(s['val_mrr'])} | {fmt(s['val_svc_unseen_top1'])} | {fmt(s['val_cond_unseen_top1'])} |"
        )
    L += [
        "",
        f"## Synthetic validation set `{extra}` (95% scenario-bootstrap intervals; threshold from benchmark validation)",
        "",
        "| | Top-1 | Decision acc. | False routing | Top-1 difference to reference |",
        "|---|---|---|---|---|",
    ]
    for m in models:
        b = boot["systems"][m]
        d = "reference" if m == reference else fmt_diff(boot["vs_reference"][m]["top1"])
        L.append(f"| `{m}` | {ci(b['top1'])} | {ci(b['decision_accuracy'])} | {ci(b['false_routing_rate'])} | {d} |")
    L += ["", "## Verdict", ""] + [f"- {k}: **{v}**" for k, v in verdict.items()]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return result
