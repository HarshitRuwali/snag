"""Pi adapter: ~/.pi/agent/sessions JSONL -> Steps."""
import json
from pathlib import Path

from checkagent import adapters
from checkagent.adapters.pi import PiAdapter, parse_events

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"


def test_pi_session_fixture():
    steps = PiAdapter().parse(FIX / "pi_session.jsonl")
    assert [s.token for s in steps] == [
        "view", "run_tests!", "run_repro!", "edit!", "create", "search", "edit_test", "run_tests", "submit"]
    # targets are repo-relative, never absolute
    assert steps[0].target == "src/text.py"
    assert steps[4].target == "repro.py"
    assert steps[6].target == "tests/test_text.py"
    assert all(not s.target.startswith("/") for s in steps)
    assert steps[1].error_sig and steps[1].error_line == "KeyError: 'x'"
    assert steps[1].error_sig == steps[2].error_sig
    assert steps[0].error_sig is None and steps[0].tokens == 12
    assert steps[-1].tokens is None


def test_detect_picks_pi():
    assert adapters.detect(FIX / "pi_session.jsonl").name == "pi"
    assert adapters.detect(FIX / "claude_code_session.jsonl").name == "claude-code"


def test_detect_rejects_claude_and_codex():
    assert PiAdapter().detect(FIX / "claude_code_session.jsonl") is False
    assert PiAdapter().detect(ROOT / "site" / "samples" / "swe_failed.traj") is False


def _entry(eid, parent, msg):
    return {"type": "message", "id": eid, "parentId": parent,
            "timestamp": "2026-12-25T10:00:00.000Z", "message": msg}


def test_active_branch_only():
    """A /tree fork leaves the abandoned branch in the file; only the current one counts."""
    header = {"type": "session", "version": 3, "id": "s1", "timestamp": "2026-12-25T10:00:00.000Z",
              "cwd": "/home/dev/proj"}
    lines = [
        header,
        _entry("u1", None, {"role": "user", "content": "fix it", "timestamp": 1}),
        _entry("a1", "u1", {"role": "assistant", "content": [
            {"type": "toolCall", "id": "abandoned", "name": "read", "arguments": {"path": "/home/dev/proj/old.py"}}],
            "api": "test", "provider": "test", "model": "m", "usage": {"output": 1}, "stopReason": "toolUse", "timestamp": 2}),
        _entry("r1", "a1", {"role": "toolResult", "toolCallId": "abandoned", "toolName": "read",
                            "content": [{"type": "text", "text": "old"}], "isError": False, "timestamp": 3}),
        # current branch: forks straight off the user message
        _entry("a2", "u1", {"role": "assistant", "content": [
            {"type": "toolCall", "id": "current", "name": "bash", "arguments": {"command": "pytest -q"}}],
            "api": "test", "provider": "test", "model": "m", "usage": {"output": 2}, "stopReason": "toolUse", "timestamp": 4}),
        _entry("r2", "a2", {"role": "toolResult", "toolCallId": "current", "toolName": "bash",
                            "content": [{"type": "text", "text": "1 passed"}], "isError": False, "timestamp": 5}),
    ]
    steps, stats = parse_events([json.dumps(x) for x in lines])
    assert [s.token for s in steps] == ["run_tests", "submit"]
    assert stats["cwd"] == "/home/dev/proj"


def test_half_written_last_line_is_ignored():
    lines = (FIX / "pi_session.jsonl").read_text().splitlines()
    steps, _ = parse_events(lines + ['{"type":"message","id":"cut'])
    assert [s.token for s in steps][0] == "view"


def test_pi_check_prints_compact_answer(capsys):
    from checkagent.pi_check import main
    assert main([str(FIX / "pi_session.jsonl")]) == 0
    assert capsys.readouterr().out.startswith("light: green")


def test_no_submit_when_live():
    with open(FIX / "pi_session.jsonl", encoding="utf-8") as f:
        steps, _ = parse_events(f, end_with_submit=False)
    assert steps[-1].token == "run_tests"
