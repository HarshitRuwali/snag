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
from checkagent.adapters.codex import command_action, read_records, to_events, to_steps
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


# ---- 3. a failing Go test is an error with a name ----

GO = "=== RUN   TestAdd\n--- FAIL: TestAdd (0.0%ds)\n    add_test.go:9: got 3, want 4\nFAIL\nFAIL\texample.com/calc\t0.00%ds\n"


def test_the_same_go_failure_three_times_is_a_loop():
    steps = claude(*[bash("go test ./...", "Exit code 1\n" + GO % (i, i), True) for i in range(3)])
    assert steps[0].error_line == "--- FAIL: TestAdd (0.00s)" and loop(steps)
    assert loop(codex(*[("go test ./...", GO % (i, i), 1) for i in range(3)]))


def test_different_go_failures_are_not_a_loop():
    assert not loop(claude(*[bash("go test ./...", GO.replace("TestAdd", t) % (1, 1), True) for t in ("TestAdd", "TestSub", "TestMul")]))


def test_a_go_failure_behind_a_pipe_is_an_error():
    assert claude(bash("go test ./... | tail -5", GO % (1, 1)))[0].error
    assert codex(("go test ./... | tail -5", GO % (1, 1), 0))[0].error


# ---- 6. reads, searches and declined calls ----

BAD = "Traceback (most recent call last):\nValueError: 3 failed\nSyntaxError: x"
NO = ("The user doesn't want to proceed with this tool use. The tool use was rejected (eg. if it was a file edit, the new_string "
      "was NOT written to the file). STOP what you are doing and wait for the user to tell you how to proceed.")


@pytest.mark.parametrize("name,inp", [
    ("Read", {"file_path": "/r/errors.py"}), ("Grep", {"pattern": "Error"}), ("Glob", {"pattern": "*"}), ("LS", {"path": "/r"}),
    ("Bash", {"command": "cat build.log"}), ("Bash", {"command": "cd src && grep -rn Error ."}), ("Bash", {"command": "sed -n 1,9p a.py"})])
def test_a_successful_read_or_search_is_never_an_error(name, inp):
    assert not claude((name, inp, BAD, False))[0].error
    assert claude((name, inp, "File does not exist. Error: x", True))[0].error          # a failed one still is
    if name == "Bash":
        assert not codex((inp["command"], BAD, 0))[0].error


def test_a_script_that_prints_an_error_still_is():
    assert claude(bash("python a.py | tail", BAD))[0].error and codex(("python a.py | tail", BAD, 0))[0].error


@pytest.mark.parametrize("text", [NO, NO.replace("proceed with this tool use", "take this action right now"),
                                  "[Request interrupted by user for tool use]"])
def test_a_call_the_user_declined_is_not_an_error(text):
    edit = ("Edit", {"file_path": "/r/a.py", "old_string": "a", "new_string": "b"}, text, True)
    steps = claude(edit, edit, bash("npm publish", text, True))
    assert not any(s.error or s.error_sig or s.error_line for s in steps) and not fire(steps)


def test_an_error_that_quotes_a_refusal_is_still_an_error():
    assert claude(bash("python a.py", "Exit code 1\n" + NO, True))[0].error


def test_codex_calls_the_user_declined_are_not_errors():
    def item(i, **it):
        return json.dumps({"type": "event_msg", "payload": {"type": "item_completed", "item": {"id": f"i{i}", "status": "declined", **it}}})
    records = read_records([
        json.dumps({"type": "session_meta", "payload": {"cwd": "/r", "history_mode": "paginated"}}),
        item(1, type="CommandExecution", command="python a.py", aggregated_output="exec command rejected by user", exit_code=-1),
        item(2, type="FileChange", changes={"/r/a.py": {"type": "update"}}, stderr="patch rejected by user"),
        item(3, type="FileChange", changes={"/r/a.py": {"type": "update"}}, stderr="patch rejected by user")])
    steps = to_steps(records, end_with_submit=False)
    assert [s.token for s in steps] == ["run_repro", "edit", "edit"] and not fire(steps)
    assert len(to_events(records)[1]) == 1          # a declined patch changed nothing
