"""``pathwiser engine route``: decide one request from the command line.

    pathwiser engine route --bundle models/engine-v1 --request request.json
    pathwiser engine route --zero-shot --request request.json        # no bundle, no training data needed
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
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path, help="bundle directory made by `pathwiser engine build`")
    source.add_argument(
        "--zero-shot", action="store_true", help="pretrained sentence encoder and a fixed threshold, no bundle"
    )
    p.add_argument("--request", required=True, help="JSON file with the request, or - for standard input")
    a = p.parse_args(argv)
    try:
        if a.request == "-":
            text = sys.stdin.buffer.read().decode("utf-8-sig")
        else:
            text = Path(a.request).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        print(f"error: request must be UTF-8 ({e.reason})", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        request = json.loads(text.lstrip("\ufeff"))
        engine = Engine.zero_shot() if a.zero_shot else Engine.load(a.bundle)
        result = engine.route(request)
    except (PathwiserError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
