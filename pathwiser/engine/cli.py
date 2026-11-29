"""``pathwiser engine route``: decide one request from the command line.

    pathwiser engine route --bundle models/engine-v1 --request request.json
    echo '{...}' | pathwiser engine route --bundle models/engine-v1 --request -

The request is the JSON shape of the documentation (``conversation_context``, ``current_message``, ``current_node``, ``conditions``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pathwiser.engine.engine import Engine
from pathwiser.engine.errors import PathwiserError


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description="Route one request with a model bundle and print the decision as JSON."
    )
    p.add_argument("--bundle", type=Path, required=True, help="bundle directory made by `pathwiser engine build`")
    p.add_argument("--request", required=True, help="JSON file with the request, or - for standard input")
    a = p.parse_args(argv)
    try:
        text = sys.stdin.read() if a.request == "-" else Path(a.request).read_text(encoding="utf-8")
        request = json.loads(text)
        result = Engine.load(a.bundle).route(request)
    except (PathwiserError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
