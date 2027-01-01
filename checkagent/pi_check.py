"""Live check for Pi: parse the current session without a synthetic submit,
and print the compact Snag answer. Used by examples/pi/snag.ts.

    python -m checkagent.pi_check [session.jsonl]
    PI_SESSION_FILE=... python -m checkagent.pi_check
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    path = argv[0] if argv else os.environ.get("PI_SESSION_FILE")
    if not path:
        print("no session file: pass a path or set PI_SESSION_FILE", file=sys.stderr)
        return 2
    from checkagent.adapters.pi import parse_events
    from checkagent.lights import light, load
    from checkagent.tools import check_steps, compact_check

    with open(path, encoding="utf-8") as f:
        steps, _ = parse_events(f, end_with_submit=False)
    if not steps:
        return 0
    table = load()
    v = check_steps(steps, "pi", look=lambda toks: light(toks, table))
    print(compact_check(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
