"""What counts as an error, a test run and the same error, in Claude Code and Codex logs.

The graphs keep the grammar they were built with (checkagent/grammar.py). These rules are for live agents'
logs only, so they live in the adapters. site/parse.js must agree: every case here also runs through it.
"""
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from checkagent.adapters.claude_code import bash_action, parse_events
from checkagent.adapters.codex import command_action, to_steps
from checkagent.report import AtlasLights, run_report
from checkagent.rules import fire

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")


def log(*calls):
    """(tool, input, output, is_error) calls -> the events Claude Code writes."""
    out = []
    for i, (name, inp, text, err) in enumerate(calls):
        out += [{"type": "assistant", "cwd": "/r", "message": {"content": [{"type": "tool_use", "id": f"t{i}", "name": name, "input": inp}]}},
                {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": text, "is_error": err}]}}]
    return out


@lru_cache
def node():
    """One node process for the whole file: a line of events in, a line of action tokens out."""
    js = ("const P=require(process.argv[1]);require('readline').createInterface({input:process.stdin}).on('line',"
          "l=>console.log(JSON.stringify(P.tokens(P.claudeSteps(JSON.parse(l)).steps))))")
    return subprocess.Popen([NODE, "-e", js, str(ROOT / "site" / "parse.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")


def js_tokens(events):
    p = node()
    p.stdin.write(json.dumps(events) + "\n")
    p.stdin.flush()
    return json.loads(p.stdout.readline())[:-1]        # it adds the submit


def claude(*calls):
    events = log(*calls)
    steps = parse_events(events, end_with_submit=False)[0]
    if NODE:
        assert js_tokens(events) == [s.token for s in steps]
    return steps


def bash(cmd, text, err=False):
    return "Bash", {"command": cmd}, text, err


def codex(*calls):
    """(command, output, exit code) -> steps"""
    return to_steps([{"type": "start", "cwd": "/r"}] + [
        {"type": "command", "command": c, "output": o, "exit": x, "ok": x == 0} for c, o, x in calls], end_with_submit=False)


def loop(steps):
    """Is the run in a CA003 loop at its last step? The rule itself (`report`) and the live warning must say the same."""
    hit = next((h for h in fire(steps) if h["id"] == "CA003"), None)
    found = bool(hit) and hit["at_steps"][-1] == len(steps)
    assert found == bool(hit and hit["active"])
    return found


# ---- 1. a count of zero is not an error ----

@pytest.mark.parametrize("text,err", [
    ("12 passed, 0 failed", False), ("Found 0 errors", False), ("Found 0 errors. Watching for file changes.", False),
    ("Tests: 0 failed, 12 passed, 12 total", False), ("0 errors, 5 warnings", False),
    ("2 failed, 0 errors", True), ("0 failed, 1 error", True), ("10 errors", True), ("100 failed", True), ("Found 1 error", True),
    ("12 passed, 0 failed\nTraceback (most recent call last):", True)])
def test_a_count_of_zero_is_not_an_error(text, err):
    assert claude(bash("python check.py", text))[0].error == err
    assert codex(("python check.py", text, 0))[0].error == err


def test_a_clean_summary_is_not_what_failed():
    steps = claude(*[bash("python check.py", "Exit code 1\n12 passed, 0 failed\ncoverage check failed: 71%", True)] * 3)
    assert steps[0].error_line == "coverage check failed: 71%" and loop(steps)
    assert not loop(claude(*[bash("python check.py", "Exit code 1\n12 passed, 0 failed", True)] * 3))
