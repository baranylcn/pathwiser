"""The decision engine: dynamic, context-aware selection of a workflow branch from natural-language conditions.

from pathwiser.engine import Engine

engine = Engine.load("models/engine-v1")
result = engine.route(
    conversation_context=[{"role": "assistant", "content": "How can I help you with your order?"}],
    current_message="I don't want this order anymore.",
    current_node={"name": "order_routing", "description": "Determine which operation the user wants on an existing order."},
    conditions=[
        {"id": "cancel_order", "description": "The user wants to cancel an existing order."},
        {"id": "track_order", "description": "The user wants to check the delivery status of an order."},
    ],
)
result.decision, result.selected_condition   # ("route", "cancel_order")
"""

from pathwiser.engine.engine import Engine
from pathwiser.engine.errors import BundleError, InvalidRequestError, PathwiserError
from pathwiser.engine.types import Condition, Node, RouteRequest, RouteResult, Turn, parse_request

__all__ = [
    "BundleError",
    "Condition",
    "Engine",
    "InvalidRequestError",
    "Node",
    "PathwiserError",
    "RouteRequest",
    "RouteResult",
    "Turn",
    "parse_request",
]
