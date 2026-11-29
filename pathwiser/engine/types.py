"""Typed request and result of the decision engine, and the validation that turns loose input into a ``RouteRequest``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pathwiser.engine.errors import InvalidRequestError

ROLES = ("user", "assistant")
MIN_CONDITIONS = 2
MAX_CONDITIONS = 10
MAX_MESSAGE_CHARS = 20_000
DEFAULT_NODE_NAME = "routing_decision"
DEFAULT_NODE_DESCRIPTION = "Choose the branch that matches what the user wants."

Decision = Literal["route", "no_match"]


@dataclass(frozen=True)
class Turn:
    """One earlier turn of the conversation. ``role`` is ``"user"`` or ``"assistant"``."""

    role: str
    content: str


@dataclass(frozen=True)
class Node:
    """The workflow node that has to decide (its name and a sentence about what it decides)."""

    name: str
    description: str = ""


@dataclass(frozen=True)
class Condition:
    """A candidate branch. ``id`` is returned to the caller and never shown to the model; ``description`` is what the model reads."""

    id: str
    description: str


@dataclass(frozen=True)
class RouteRequest:
    current_message: str
    conditions: tuple[Condition, ...]
    current_node: Node
    conversation_context: tuple[Turn, ...] = ()


@dataclass(frozen=True)
class RouteResult:
    """The decision. Scores are relevance scores on the scale of the decision threshold, not probabilities."""

    decision: Decision
    selected_condition: str | None
    condition_scores: dict[str, float]
    ranking: tuple[str, ...]
    top_score: float
    threshold: float
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "selected_condition": self.selected_condition,
            "condition_scores": {k: round(v, 6) for k, v in self.condition_scores.items()},
            "ranking": list(self.ranking),
            "top_score": round(self.top_score, 6),
            "threshold": round(self.threshold, 6),
            "model_version": self.model_version,
        }


def _turn(raw: Any, i: int, problems: list[str]) -> Turn | None:
    if isinstance(raw, Turn):
        role, content = raw.role, raw.content
    elif isinstance(raw, Mapping):
        role, content = raw.get("role"), raw.get("content")
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        role, content = raw
    else:
        problems.append(
            f"conversation_context[{i}]: expected a Turn, a {{'role', 'content'}} mapping or a (role, content) pair"
        )
        return None
    if not isinstance(role, str) or role.strip().lower() not in ROLES:
        problems.append(f"conversation_context[{i}]: role must be one of {ROLES}, got {role!r}")
        return None
    if not isinstance(content, str):
        problems.append(f"conversation_context[{i}]: content must be text")
        return None
    return Turn(role.strip().lower(), content)


def _condition(raw: Any, i: int, problems: list[str]) -> Condition | None:
    if isinstance(raw, Condition):
        cid, desc = raw.id, raw.description
    elif isinstance(raw, Mapping):
        cid, desc = raw.get("id"), raw.get("description")
    else:
        problems.append(f"conditions[{i}]: expected a Condition or an {{'id', 'description'}} mapping")
        return None
    if not isinstance(cid, str) or not cid.strip():
        problems.append(f"conditions[{i}]: id must be a non-empty string")
        return None
    if not isinstance(desc, str) or not desc.strip():
        problems.append(f"conditions[{i}] ({cid!r}): description must be non-empty text")
        return None
    return Condition(cid, desc)


def parse_request(
    request: RouteRequest | Mapping[str, Any] | None = None,
    *,
    conversation_context: Iterable[Any] | None = None,
    current_message: Any = None,
    current_node: Node | Mapping[str, Any] | None = None,
    conditions: Iterable[Any] | None = None,
) -> RouteRequest:
    """Validate loose input (a mapping in the documented JSON shape, or keyword fields) and return a ``RouteRequest``.

    Raises ``InvalidRequestError`` listing every problem found.
    """
    if isinstance(request, RouteRequest):
        return request
    if request is not None:
        if any(x is not None for x in (conversation_context, current_message, current_node, conditions)):
            raise InvalidRequestError("pass either a request or keyword fields, not both")
        if not isinstance(request, Mapping):
            raise InvalidRequestError("a request is a RouteRequest or a mapping")
        conversation_context = request.get("conversation_context")
        current_message = request.get("current_message")
        current_node = request.get("current_node")
        conditions = request.get("conditions")
    problems: list[str] = []

    if not isinstance(current_message, str) or not current_message.strip():
        problems.append("current_message must be non-empty text")
        current_message = ""
    elif len(current_message) > MAX_MESSAGE_CHARS:
        problems.append(f"current_message is longer than {MAX_MESSAGE_CHARS} characters")

    if current_node is None:
        node = Node(DEFAULT_NODE_NAME, DEFAULT_NODE_DESCRIPTION)
    elif isinstance(current_node, Node):
        node = current_node
    elif isinstance(current_node, Mapping):
        name, desc = current_node.get("name"), current_node.get("description", "")
        node = Node(name if isinstance(name, str) else "", desc if isinstance(desc, str) else "")
    else:
        node = Node("", "")
        problems.append("current_node must be a Node or a {'name', 'description'} mapping")
    if not node.name.strip():
        problems.append("current_node needs a name")

    turns: list[Turn] = []
    if conversation_context is not None:
        if isinstance(conversation_context, (str, bytes, Mapping)):
            problems.append("conversation_context must be a list of turns")
        else:
            for i, raw in enumerate(conversation_context):
                turn = _turn(raw, i, problems)
                if turn is not None:
                    turns.append(turn)

    conds: list[Condition] = []
    if conditions is None or isinstance(conditions, (str, bytes, Mapping)):
        problems.append("conditions must be a list of {'id', 'description'} entries")
    else:
        for i, raw in enumerate(conditions):
            cond = _condition(raw, i, problems)
            if cond is not None:
                conds.append(cond)
        ids = [c.id for c in conds]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            problems.append(f"duplicate condition ids: {dup}")
        if not problems and not MIN_CONDITIONS <= len(conds) <= MAX_CONDITIONS:
            problems.append(
                f"{len(conds)} conditions given; the engine needs between {MIN_CONDITIONS} and {MAX_CONDITIONS}. "
                "With a single branch there is nothing to rank (use a threshold or a rule); for more, split the node."
            )
    if problems:
        raise InvalidRequestError("invalid request:\n  " + "\n  ".join(problems))
    return RouteRequest(current_message, tuple(conds), node, tuple(turns))
