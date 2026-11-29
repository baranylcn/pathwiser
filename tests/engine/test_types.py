"""Tests for the engine's request validation and result types."""

from __future__ import annotations

import unittest

from pathwiser.engine.errors import InvalidRequestError, PathwiserError
from pathwiser.engine.types import (
    DEFAULT_NODE_NAME,
    MAX_CONDITIONS,
    Condition,
    Node,
    RouteRequest,
    RouteResult,
    Turn,
    parse_request,
)

COND = [{"id": "a", "description": "cancel the order"}, {"id": "b", "description": "track the parcel"}]


def good(**over) -> dict:
    return {
        "conversation_context": [{"role": "assistant", "content": "How can I help?"}],
        "current_message": "I do not want it any more",
        "current_node": {"name": "order_routing", "description": "What does the user want?"},
        "conditions": COND,
        **over,
    }


class TestParseRequest(unittest.TestCase):
    def test_a_mapping_in_the_documented_shape_is_accepted(self):
        r = parse_request(good())
        self.assertEqual(r.current_message, "I do not want it any more")
        self.assertEqual(r.conversation_context, (Turn("assistant", "How can I help?"),))
        self.assertEqual(r.current_node, Node("order_routing", "What does the user want?"))
        self.assertEqual(r.conditions, (Condition("a", "cancel the order"), Condition("b", "track the parcel")))

    def test_keyword_fields_and_typed_objects_give_the_same_request(self):
        by_kw = parse_request(**good())
        typed = RouteRequest(
            "I do not want it any more",
            (Condition("a", "cancel the order"), Condition("b", "track the parcel")),
            Node("order_routing", "What does the user want?"),
            (Turn("assistant", "How can I help?"),),
        )
        self.assertEqual(by_kw, parse_request(typed))
        self.assertEqual(by_kw, parse_request(good()))

    def test_context_and_node_are_optional(self):
        r = parse_request(current_message="hi", conditions=COND)
        self.assertEqual(r.conversation_context, ())
        self.assertEqual(r.current_node.name, DEFAULT_NODE_NAME)

    def test_context_accepts_pairs_and_any_letter_case_of_the_role(self):
        r = parse_request(good(conversation_context=[("User", "hello"), ["assistant", "hi"]]))
        self.assertEqual([t.role for t in r.conversation_context], ["user", "assistant"])

    def test_every_problem_is_reported_at_once(self):
        with self.assertRaises(InvalidRequestError) as cm:
            parse_request(
                {
                    "current_message": "  ",
                    "conversation_context": [{"role": "robot", "content": "x"}],
                    "conditions": [
                        {"id": "a", "description": "x"},
                        {"id": "a", "description": "y"},
                        {"id": "b", "description": ""},
                    ],
                }
            )
        text = str(cm.exception)
        for part in (
            "current_message",
            "role must be one of",
            "description must be non-empty",
            "duplicate condition ids",
        ):
            self.assertIn(part, text)
        self.assertIsInstance(cm.exception, ValueError)
        self.assertIsInstance(cm.exception, PathwiserError)

    def test_condition_count_must_be_within_limits(self):
        for n in (0, 1, MAX_CONDITIONS + 1):
            conds = [{"id": f"c{i}", "description": f"description {i}"} for i in range(n)]
            with self.assertRaises(InvalidRequestError, msg=f"{n} conditions"):
                parse_request(good(conditions=conds))
        ok = [{"id": f"c{i}", "description": f"description {i}"} for i in range(MAX_CONDITIONS)]
        self.assertEqual(len(parse_request(good(conditions=ok)).conditions), MAX_CONDITIONS)

    def test_wrong_shapes_are_refused_not_guessed(self):
        for bad in (
            good(conditions="cancel,track"),
            good(conditions=None),
            good(conversation_context="hello"),
            good(current_node=42),
            good(current_node={"name": "", "description": "x"}),
            good(current_message=None),
            good(current_message="x" * 20_001),
        ):
            with self.assertRaises(InvalidRequestError):
                parse_request(bad)
        with self.assertRaises(InvalidRequestError):
            parse_request(good(), current_message="and keywords")
        with self.assertRaises(InvalidRequestError):
            parse_request(["not", "a", "mapping"])


class TestRouteResult(unittest.TestCase):
    def test_to_dict_has_the_stable_contract_and_rounds_scores(self):
        r = RouteResult("route", "a", {"a": 1.23456789, "b": -0.5}, ("a", "b"), 1.23456789, 0.1, "v1@abc")
        d = r.to_dict()
        self.assertEqual(
            list(d),
            [
                "decision",
                "selected_condition",
                "condition_scores",
                "ranking",
                "top_score",
                "threshold",
                "model_version",
            ],
        )
        self.assertEqual(d["condition_scores"], {"a": 1.234568, "b": -0.5})
        self.assertEqual(d["ranking"], ["a", "b"])
        self.assertEqual(RouteResult("no_match", None, {}, (), 0.0, 0.1, "v").to_dict()["selected_condition"], None)


if __name__ == "__main__":
    unittest.main()
