"""Shared helpers of the trained baselines: example sampling, listwise (relative) features, hardware record."""

from __future__ import annotations

import hashlib
import math
import os
import platform

import numpy as np


def sample_examples(records: list[dict], n: int | None, seed: int) -> list[dict]:
    """Deterministic subset of ``n`` examples, drawn without replacement with probability proportional to ``weight``.

    The training weights already balance the datasets, so sampling by weight keeps that balance in a smaller
    training set (used when a baseline cannot afford the full split). ``n=None`` or ``n >= len`` returns everything.
    Records with ``pin`` set (see ``mix_extra``) are always kept and count towards ``n``.
    """
    if n is None or n >= len(records):
        return list(records)
    pinned = [r for r in records if r.get("pin")]
    rest = [r for r in records if not r.get("pin")]
    take = n - len(pinned)
    if take <= 0:
        return pinned
    w = np.array([r["weight"] for r in rest], dtype=float)
    idx = np.random.default_rng(seed).choice(len(rest), size=min(take, len(rest)), replace=False, p=w / w.sum())
    return sorted(pinned + [rest[i] for i in idx], key=lambda r: r["example_id"])


def pick_scenarios(records: list[dict], fraction: float) -> list[dict]:
    """The first ``fraction`` of the scenarios (dialogues) of ``records`` in a fixed hash order, with all their examples.

    The order depends only on the scenario id, so a smaller fraction is always a subset of a larger one (nested learning-curve points).
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    ids = sorted({r["meta"]["dialogue_id"] for r in records}, key=lambda d: hashlib.sha256(d.encode()).hexdigest())
    keep = set(ids[: max(1, math.ceil(fraction * len(ids)))])
    return [r for r in records if r["meta"]["dialogue_id"] in keep]


def mix_extra(base: list[dict], extra: list[dict], share: float, budget: int | None) -> list[dict]:
    """``base`` plus ``extra`` records that are always used in training and carry ``share`` of the total training weight.

    ``budget`` is the number of training examples the scorer draws (``None``: it uses everything); the benchmark records fill what the
    extra records leave free. Weights of the extra records are set so that, in a training set of that size, their weight sum is
    ``share`` of the total. The input records are not modified.
    """
    if not extra:
        return list(base)
    if not 0 < share < 1:
        raise ValueError("share must be in (0, 1)")
    n_base = len(base) if budget is None else max(0, budget - len(extra))
    n_base = min(n_base, len(base))
    mean_w = float(np.mean([r["weight"] for r in base])) if base else 1.0
    weight = share / (1 - share) * n_base * mean_w / len(extra)
    tagged = [dict(r, weight=weight, pin=True) for r in extra]
    return list(base) + tagged


def relative_features(base: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Listwise context for pointwise models.

    ``base`` is (pairs, d), rows grouped by example (``sizes`` = candidates per example). For every column returns
    two more columns: the value minus the best OTHER candidate's value, and the within-example z-score.
    """
    diff = np.empty_like(base)
    z = np.empty_like(base)
    start = 0
    for k in sizes:
        blk = base[start : start + k]
        top = np.partition(blk, k - 2, axis=0)[k - 2 :]  # two largest per column (k >= 2)
        best, second = top[1], top[0]
        diff[start : start + k] = blk - np.where(blk >= best, second, best)
        z[start : start + k] = (blk - blk.mean(axis=0)) / (blk.std(axis=0) + 1e-6)
        start += k
    return np.hstack([diff, z])


def candidate_sizes(records: list[dict]) -> np.ndarray:
    return np.array([len(r["input"]["conditions"]) for r in records])


def pair_labels_and_weights(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """One row per (example, candidate): is_gold (0 for every candidate of a no_match example) and the example weight."""
    y, w = [], []
    for r in records:
        k, label = len(r["input"]["conditions"]), r["target"]["label"]
        y.extend(int(j == label) for j in range(k))
        w.extend([r["weight"]] * k)
    return np.array(y), np.array(w, dtype=float)


def split_flat(flat: np.ndarray, sizes: np.ndarray) -> list[np.ndarray]:
    return list(np.split(np.asarray(flat), np.cumsum(sizes)[:-1]))


def hardware() -> dict:
    info = {"cpu_count": os.cpu_count(), "processor": platform.processor(), "platform": platform.platform()}
    try:
        import torch

        info["torch_threads"] = torch.get_num_threads()
        info["cuda"] = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return info
