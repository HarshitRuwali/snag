"""Pi adapter.

Reads Pi logs, in two shapes, both JSONL:

* Session logs, the files Pi keeps at
  ~/.pi/agent/sessions/--<cwd>--/<timestamp>_<session-id>.jsonl
  (see docs/session-format.md in @earendil-works/pi-coding-agent).
* `--mode json` event streams, as `pi --print --mode json --no-session`
  writes to stdout (the shape `harness-bench` and `run-bench.sh` capture
  as `<run>.events.jsonl`). These have no `type: "message"` entries: the
  work is in `tool_execution_start` / `tool_execution_end` pairs, with
  the assistant message (and its `usage`) in the preceding `message_end`.
  `PiAdapter.parse` dispatches on that difference; `parse_events` alone
  only reads session logs.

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
  bash, powershell           run_tests (pytest, npm test, go test, ...),
                             run_repro (runs a script), view/search
                             (cat, grep, ...), else other. powershell
                             (Windows) reuses the bash schema: command, timeout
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

from .base import Adapter, Step, relative_target
from .claude_code import ShellCall, bash_action, is_test_file, mark

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path

SEARCH_TOOLS = {"grep", "find", "ls"}
VIEW_TOOLS = {"read"}
EDIT_TOOLS = {"edit", "write"}
SHELL_TOOLS = {"bash", "powershell"}


EVENT_TYPES = {"agent_start", "agent_end", "agent_settled", "turn_start", "turn_end",
              "message_start", "message_end", "message_update",
              "tool_execution_start", "tool_execution_end", "tool_execution_update"}


class _Calls:
    """Tool calls by id, in order, as steps. Both log formats fill one of these."""

    def __init__(self, cwd, initial_files):
        self.cwd, self.checks = cwd, 0
        self.known = {str(f).replace("\\", "/") for f in initial_files}
        self.created: set[str] = set()
        self.by_id: dict[str, list[Step] | ShellCall] = {}

    def start(self, call_id, name: str, inp: dict, tokens: int | None) -> bool:
        """True when the call is a step (or two: see ShellCall)."""
        if name.startswith("mcp__checkagent"):
            self.checks += 1
            return False
        if call_id in self.by_id:
            return False
        path = str(inp.get("path") or "").replace("\\", "/")
        if name in SHELL_TOOLS:
            call = ShellCall(str(inp.get("command", "")), self.cwd, self.known, self.created, bash_action)
            steps = call.steps
        elif name in SEARCH_TOOLS:
            call = steps = [Step(action="search", target=str(inp.get("pattern") or path)[:80])]
        elif name in VIEW_TOOLS:
            call = steps = [Step(action="view", target=relative_target(path, self.cwd))]
        elif name in EDIT_TOOLS:
            rel = path.rsplit("/", 1)[-1]
            is_known = any(f and (path == f or path.endswith("/" + f)) for f in self.known)
            act = "edit_test" if is_test_file(path) or rel in self.created else "edit"
            if not path:
                act = "other"
            elif name == "write" and not is_known and rel not in self.created:
                self.created.add(rel)
                act = "create"
            call = steps = [Step(action=act, target=relative_target(path, self.cwd))]
        else:
            return False
        if name not in SHELL_TOOLS and name not in SEARCH_TOOLS and path:
            self.known.add(path)
        steps[0].tokens = tokens
        for s in steps:
            s.raw = f"{name} {json.dumps(inp, ensure_ascii=False)}"[:300]
        self.by_id[call_id] = call
        return True

    def finish(self, call_id, text: str, failed: bool) -> None:
        call = self.by_id.get(call_id)
        if isinstance(call, ShellCall):
            raw = call.steps[0].raw
            call.finish(text, failed)
            for s in call.steps:
                s.raw = raw
        elif call:                  # a read, a search or an edit that worked can show any text
            mark(call[0], failed, text, self.cwd)

    def steps(self, end_with_submit: bool) -> list[Step]:
        out = [s for c in self.by_id.values() for s in (c.steps if isinstance(c, ShellCall) else c)]
        return out + [Step(action="submit", raw="(end of session)")] * end_with_submit


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


def _active_branch(entries: list[dict]) -> list[dict]:
    """The chain from the last entry back to the root. File order if the chain is broken."""
    by_id = {e["id"]: e for e in entries if isinstance(e.get("id"), str) and e.get("type") != "session"}
    cur, chain = next(reversed(by_id.values()), None), {}
    while cur and cur["id"] not in chain:
        chain[cur["id"]] = cur
        parent = cur.get("parentId")
        if not parent:
            return list(chain.values())[::-1]
        cur = by_id.get(parent)
    return entries


def _read(lines) -> list[dict]:
    out = []
    for line in lines:
        if isinstance(line, str):
            if not line.strip().startswith("{"):
                continue
            try:
                line = json.loads(line)
            except ValueError:          # the last line of a running session can be half written
                continue
        if isinstance(line, dict):
            out.append(line)
    return out


def parse_events(lines, initial_files=(), end_with_submit: bool = True) -> tuple[list[Step], dict]:
    """JSON lines -> (Steps, stats). `initial_files`: repo files known at the start, if any."""
    entries = _read(lines)
    cwd = next((e.get("cwd") for e in entries if e.get("type") == "session" and e.get("cwd")), None)
    calls = _Calls(cwd, initial_files)
    for ev in _active_branch(entries):
        if ev.get("type") != "message":
            continue
        msg = ev.get("message") or {}
        content = msg.get("content")
        if msg.get("role") == "assistant" and isinstance(content, list):
            tok = (msg.get("usage") or {}).get("output")
            for b in content:
                if isinstance(b, dict) and b.get("type") == "toolCall" and calls.start(b.get("id"), b.get("name", ""), b.get("arguments") or {}, tok):
                    tok = None          # one message's tokens count once, however many calls it makes
        elif msg.get("role") == "toolResult":
            calls.finish(msg.get("toolCallId"), _result_text(content), bool(msg.get("isError")))
    return calls.steps(end_with_submit), {"checks": calls.checks, "cwd": cwd}


def parse_json_events(lines, initial_files=(), end_with_submit: bool = True) -> tuple[list[Step], dict]:
    """`--mode json` event stream -> (Steps, stats). Only tool_execution_* pairs
    carry the work, so the duplicate toolResults in `message_end` / `turn_end`
    are ignored. Tokens come from the assistant `message_end` that precedes
    the tool calls, as in the session parser."""
    entries = _read(lines)
    cwd = next((e.get("cwd") for e in entries if e.get("type") == "session" and e.get("cwd")), None)
    calls = _Calls(cwd, initial_files)
    tok = None  # usage.output of the last assistant message_end
    for ev in entries:
        t = ev.get("type")
        if t == "message_end" and isinstance(ev.get("message"), dict) and ev["message"].get("role") == "assistant":
            tok = (ev["message"].get("usage") or {}).get("output")
        elif t == "tool_execution_start":
            if calls.start(ev.get("toolCallId"), ev.get("toolName", ""), ev.get("args") or {}, tok):
                tok = None
        elif t == "tool_execution_end":
            calls.finish(ev.get("toolCallId"), _result_text((ev.get("result") or {}).get("content")), bool(ev.get("isError")))
    return calls.steps(end_with_submit), {"checks": calls.checks, "cwd": cwd}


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

    def parse(self, path: Path, initial_files=(), end_with_submit: bool = True) -> list[Step]:
        with open(path, encoding="utf-8") as f:
            lines = list(f)         # not splitlines(): JSON strings may hold U+2028
        # A --mode json stream starts with a session header too, so detect()
        # cannot tell the two apart; the event types can.
        for line in lines:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("type") in EVENT_TYPES:
                return parse_json_events(lines, initial_files, end_with_submit=end_with_submit)[0]
        return parse_events(lines, initial_files, end_with_submit=end_with_submit)[0]
