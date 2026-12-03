"""The decision engine: a request goes in, a route / no_match decision with candidate scores comes out."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pathwiser.benchmark.records import ModelDataConfig, Preprocessor
from pathwiser.decision.system import Pipeline, System
from pathwiser.engine.bundle import load_bundle
from pathwiser.engine.errors import InvalidRequestError
from pathwiser.engine.types import Node, RouteRequest, RouteResult, parse_request
from pathwiser.scorers.encoder import SentenceEncoder

ZERO_SHOT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# validation-tuned threshold of the zero-shot cosine scorer (reports/baselines/v1/st_message.json, key threshold.global)
ZERO_SHOT_THRESHOLD = 0.2781956


class Engine:
    """Scores the candidate conditions of a request with the bundled models and applies the decision threshold.

    Scoring and deciding are separate: the scorers return one relevance score per candidate, ``Pipeline`` fuses them and the threshold turns
    the best score into ``route`` or ``no_match``. The result is deterministic for equal inputs and equal bundles.
    """

    def __init__(
        self,
        scorers: Mapping[str, Any],
        pipeline: Pipeline,
        preprocessing: ModelDataConfig | None = None,
        model_version: str = "unversioned",
    ) -> None:
        missing = set(pipeline.system.models) - set(scorers)
        if missing:
            raise ValueError(f"no scorer for {sorted(missing)}")
        self.scorers = dict(scorers)
        self.pipeline = pipeline
        self.preprocessing = preprocessing or ModelDataConfig()
        self.model_version = model_version
        self.manifest: dict = {}

    @classmethod
    def load(cls, path: str | Path, verify: bool = True) -> Engine:
        """Load a bundle written by ``pathwiser engine build``. Only load bundles you trust (see ``pathwiser.engine.bundle``)."""
        scorers, pipeline, preprocessing, manifest = load_bundle(path, verify=verify)
        engine = cls(scorers, pipeline, preprocessing, manifest["model_version"])
        engine.manifest = manifest
        return engine

    @classmethod
    def pretrained(cls, name: str = "engine-v1", directory: str | Path = "models") -> Engine:
        """Load the pretrained bundle ``name`` from ``directory``, downloading it first if it is not there (see ``pathwiser.engine.release``)."""
        from pathwiser.engine.release import fetch_bundle

        path = Path(directory) / name
        if not (path / "bundle.json").exists():
            path = fetch_bundle(name, directory)
        return cls.load(path)

    @classmethod
    def zero_shot(cls, threshold: float = ZERO_SHOT_THRESHOLD, model_name: str = ZERO_SHOT_MODEL) -> Engine:
        """An engine that needs no training data and no bundle: the cosine similarity between the message and each condition description
        under a pretrained sentence encoder, and a fixed threshold.

        It is the quickest way to try the interface and a measured baseline, not the recommended model: it ignores the conversation context and
        the node, and on the benchmark test split its decision accuracy is 0.725 against 0.802 for the trained system (0.41 against 0.52 on
        ``realistic-v2``). Scores are cosine similarities, so the threshold is on that scale.
        """
        system = System(("st_message",))
        scorer = SentenceEncoder(model_name, "message")
        engine = cls(
            {"st_message": scorer},
            Pipeline.with_threshold(system, threshold),
            ModelDataConfig(),
            f"zero-shot@{model_name.rsplit('/', 1)[-1]}@tau{threshold:.4f}",
        )
        engine.manifest = {"system": {"label": system.label}, "notes": {"intended_use": "quick try-out, no training"}}
        return engine

    @property
    def threshold(self) -> float:
        return float(self.pipeline.tau)

    def _record(self, request: RouteRequest, pre: Preprocessor, index: int) -> dict:
        node = {"name": request.current_node.name, "description": request.current_node.description}
        turns = [{"role": t.role, "content": t.content} for t in request.conversation_context]
        block = pre.input_block(node, turns, request.current_message, [c.description for c in request.conditions])
        problems = []
        if not block["message"]:
            problems.append("current_message is empty after text normalisation")
        if not all(block["conditions"]):
            problems.append("a condition description is empty after text normalisation")
        keys = [c.casefold() for c in block["conditions"]]
        if len(set(keys)) != len(keys):
            problems.append("two conditions have the same description; the model cannot tell them apart")
        if problems:
            raise InvalidRequestError("invalid request:\n  " + "\n  ".join(problems))
        return {
            "example_id": f"request_{index}",
            "split": "serve",
            "input": block,
            "target": {"label": -1, "label_null": len(keys), "has_match": 0},
            "weight": 1.0,
            "meta": {"is_paired": False},
        }

    def route_many(self, requests: Sequence[RouteRequest | Mapping[str, Any]]) -> list[RouteResult]:
        """Decide several requests at once (the models score them in one pass)."""
        parsed = [parse_request(r) for r in requests]
        if not parsed:
            return []
        pre = Preprocessor(self.preprocessing)
        records = [self._record(r, pre, i) for i, r in enumerate(parsed)]
        by_model = {name: self.scorers[name].score(records) for name in self.pipeline.system.models}
        scores = self.pipeline.combine(by_model)
        out = []
        for request, s in zip(parsed, scores):
            s = np.asarray(s, dtype=float)
            order = [int(i) for i in np.argsort(-s, kind="stable")]
            ids = [c.id for c in request.conditions]
            top = float(s[order[0]])
            route = top >= self.threshold
            out.append(
                RouteResult(
                    decision="route" if route else "no_match",
                    selected_condition=ids[order[0]] if route else None,
                    condition_scores={cid: float(v) for cid, v in zip(ids, s)},
                    ranking=tuple(ids[i] for i in order),
                    top_score=top,
                    threshold=self.threshold,
                    model_version=self.model_version,
                )
            )
        return out

    def route(
        self,
        request: RouteRequest | Mapping[str, Any] | None = None,
        *,
        conversation_context: Iterable[Any] | None = None,
        current_message: Any = None,
        current_node: Node | Mapping[str, Any] | None = None,
        conditions: Iterable[Any] | None = None,
    ) -> RouteResult:
        """Decide one request, given as a ``RouteRequest``, a mapping in the documented JSON shape, or keyword fields."""
        parsed = parse_request(
            request,
            conversation_context=conversation_context,
            current_message=current_message,
            current_node=current_node,
            conditions=conditions,
        )
        return self.route_many([parsed])[0]
