"""Pi adapter.

Reads Pi session logs, the JSONL files Pi keeps at
~/.pi/agent/sessions/--<cwd>--/<timestamp>_<session-id>.jsonl
(see docs/session-format.md in @earendil-works/pi-coding-agent).

Each line is a session entry. Only `type: "message"` entries carry a message,
and entries form a tree via `id` / `parentId`. The active branch is the
chain from the last entry back to the root, so a session that was forked
with /tree reports only the branch that is current, not the abandoned one.

Tool -> action:
  read, grep, find, ls      view / search
  edit                      edit, or edit_test for test files and files
                             the agent created itself (scratch scripts)
  write (to a file not seen yet) create
  write (to a known file)    edit, or edit_test for test files and files
                             the agent created itself
  bash                       run_tests (pytest, npm test, go test, ...),
                             run_repro (runs a script), view/search
                             (cat, grep, ...), else other
  end of session             submit
Other tools (MCP tools, tool_search, ...) are not environment actions and
are skipped, as are subagent calls and the agent's own mcp__checkagent calls
(counted as checks).

error = the toolResult has isError, or its text shows a traceback, failing
tests or another error the grammar recognises. A read, a search or an edit
that worked is never an error, whatever the text says. Same rules as the
Claude Code adapter, so the two agree on the same run.
"""
from __future__ import annotations

import json

from .base import (Adapter, Step, error_line, error_signature, fail_count,
                  failed_tests, output_error, relative_target)
from .claude_code import bash_action, is_test_file

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path

SEARCH_TOOLS = {"grep", "find", "ls"}
VIEW_TOOLS = {"read"}
EDIT_TOOLS = {"edit", "write"}


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


def _active_branch(entries: list[dict]) -> list[dict]:
    """The chain from the last entry back to the root, in file order.

    Entries without an id (the session header) have no parent. When the
    chain breaks, fall back to file order rather than dropping the run.
    """
    by_id = {e["id"]: e for e in entries if isinstance(e.get("id"), str)}
    if not by_id:
        return entries
    chain, seen = [], set()
    cur = next((e for e in reversed(entries) if isinstance(e.get("id"), str)), None)
    while cur is not None and cur["id"] not in seen:
        seen.add(cur["id"])
        chain.append(cur)
        cur = by_id.get(cur.get("parentId")) if cur.get("parentId") else None
    if not chain or len(chain) < len([e for e in entries if isinstance(e.get("id"), str)]):
        # A chain that does not reach the root is a broken tree; use file order.
        if chain and any(e.get("parentId") is None for e in chain):
            return list(reversed(chain))
        return entries
    return list(reversed(chain))


def parse_events(lines, initial_files=(), end_with_submit: bool = True) -> tuple[list[Step], dict]:
    """JSON lines -> (Steps, stats). `initial_files`: repo files known at the start, if any."""
    entries = []
    for line in lines:
        if isinstance(line, str):
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:          # the last line of a running session can be half written
                continue
        else:
            ev = line
        if isinstance(ev, dict):
            entries.append(ev)
    cwd = next((e.get("cwd") for e in entries if e.get("type") == "session" and e.get("cwd")), None)
    known = {str(f).replace("\\", "/") for f in initial_files}
    created: set[str] = set()
    pending: dict[str, Step] = {}
    order: list[str] = []
    seen_entries: set[str] = set()
    checks = 0
    for ev in _active_branch(entries):
        if ev.get("type") == "session":
            continue
        if ev.get("type") != "message":
            continue
        msg = ev.get("message") or {}
        role = msg.get("role")
        content = msg.get("content")
        if role == "assistant":
            usage = msg.get("usage") or {}
            tok = int(usage["output"]) if usage.get("output") is not None and ev.get("id") not in seen_entries else None
            if isinstance(ev.get("id"), str):
                seen_entries.add(ev["id"])
            if not isinstance(content, list):
                continue
            for b in content:
                if not isinstance(b, dict) or b.get("type") != "toolCall":
                    continue
                name, inp = b.get("name", ""), b.get("arguments") or {}
                if name.startswith("mcp__checkagent"):
                    checks += 1
                    continue
                act, target, cmd = "", "", ""
                if name in SEARCH_TOOLS:
                    act, target = "search", str(inp.get("pattern") or inp.get("path") or "")[:80]
                elif name in VIEW_TOOLS:
                    path = str(inp.get("path") or "").replace("\\", "/")
                    act, target = "view", relative_target(path, cwd)
                    known.add(path)
                elif name in EDIT_TOOLS:
                    path = str(inp.get("path") or "").replace("\\", "/")
                    if not path:
                        act = "other"
                    else:
                        rel = path.rsplit("/", 1)[-1]
                        is_known = any(f and (path == f or path.endswith("/" + f)) for f in known)
                        if name == "write" and not is_known and rel not in created:
                            created.add(rel)
                            act = "create"
                        elif is_test_file(path) or rel in created:
                            act = "edit_test"
                        else:
                            act = "edit"
                        target = relative_target(path, cwd)
                        known.add(path)
                elif name == "bash":
                    cmd = str(inp.get("command", ""))
                    act, target = bash_action(cmd), cmd.strip().split("\n", 1)[0][:80]
                if not act or b.get("id") in pending:
                    continue
                raw = f"{name} {json.dumps(inp, ensure_ascii=False)}"[:300]
                pending[b["id"]] = Step(action=act, target=target, raw=raw, tokens=tok, command=cmd)
                order.append(b["id"])
        elif role == "toolResult" and msg.get("toolCallId") in pending:
            s = pending[msg["toolCallId"]]
            txt = _result_text(msg.get("content"))
            if msg.get("isError"):
                s.error = True
            else:       # a read, a search or an edit that worked can show an error message; only a command can hide one
                s.error = s.action not in ("view", "search", "create", "edit", "edit_test") and output_error(txt)
            s.error_sig = error_signature(txt, cwd) if s.error else None
            s.error_line = error_line(txt, cwd) if s.error else None
            s.fails = fail_count(txt) if s.error else None
            s.failed_tests = failed_tests(txt) if s.error else ()
    steps = [pending[i] for i in order]
    if end_with_submit:
        steps.append(Step(action="submit", raw="(end of session)"))
    return steps, {"checks": checks, "cwd": cwd}


def sessions_dir() -> "Path":
    from pathlib import Path
    import os
    return Path(os.environ.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi" / "agent") / "sessions"


class PiAdapter(Adapter):
    name = "pi"

    def detect(self, path: Path) -> bool:
        from pathlib import Path
        path = Path(path)
        if path.suffix != ".jsonl":
            return False
        try:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        return False
                    return ev.get("type") == "session" and "version" in ev
        except OSError:
            return False
        return False

    def parse(self, path: Path, initial_files=()) -> list[Step]:
        with open(path, encoding="utf-8") as f:
            return parse_events(f, initial_files)[0]
