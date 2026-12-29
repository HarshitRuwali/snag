"""CA003: how far apart repeats may be, and what names an error. `loop` asks `report` and the live warning alike."""
import time

import pytest
from test_log_errors import bash, claude, codex, loop

from checkagent.adapters.base import error_line, error_signature, failed_tests
from checkagent.adapters.swe_agent import steps_from_pairs
from checkagent.rules import fire, load_rules

CA003 = next(r for r in load_rules() if r.ID == "CA003")
READ = ("Read", {"file_path": "/r/a.py"}, "x", False)
EDIT = ("Edit", {"file_path": "/r/a.py", "old_string": "a", "new_string": "b"}, "ok", False)


def fails(text, cmd="pytest"):
    return bash(cmd, "Exit code 1\n" + text, True)


def live(steps):
    hit = next((h for h in fire(steps) if h["id"] == "CA003"), None)
    return bool(hit and hit["active"])


# ---- 1. reads and searches are not distance ----

BAD = fails("TypeError: bad date")


def test_reads_between_tries_do_not_hide_a_loop():
    run = [BAD, READ, READ, EDIT] * 2 + [BAD]
    assert loop(claude(*run))
    assert not live(claude(*run[:5]))                                       # two failures: not yet
    assert "same error 3 times" in fire(claude(*run))[0]["now"]["say"][0]


def test_searches_and_shell_reads_do_not_count_either():
    look = [("Grep", {"pattern": "x"}, "x", False), bash("cat a.py", "x"), bash("grep -n x a.py", "x"), ("Glob", {"pattern": "*"}, "", False)]
    assert loop(claude(*([BAD, *look, *look, EDIT] * 2), BAD))
    assert loop(codex(*([("pytest", BAD[2], 1), ("cat a.py", "x", 0), ("rg x", "x", 0), ("cat b.py", "x", 0), ("cat c.py", "x", 0)] * 2), ("pytest", BAD[2], 1)))


def test_other_work_still_counts_as_distance():
    assert CA003.SPAN == 5
    assert live(claude(BAD, EDIT, BAD, EDIT, EDIT, BAD))                     # 5 steps apart
    assert not live(claude(BAD, EDIT, EDIT, BAD, EDIT, EDIT, BAD))           # 6


def test_the_repeats_count_even_when_they_are_reads():
    gone = ("Read", {"file_path": "/r/b.py"}, "File not found: b.py", True)
    assert loop(claude(gone, READ, gone, READ, gone))
    assert not live(claude(gone, EDIT, EDIT, gone, EDIT, EDIT, gone))


# ---- 2. what names an error ----

SPHINX = "Extension error:\nCould not import extension sphinx.builders.{} (exception: No module named '{}')\n"


@pytest.mark.parametrize("text,line", [
    (SPHINX.format("epub3", "imghdr"), "Extension error: Could not import extension sphinx.builders.epub3 (exception: No module named 'imghdr')"),
    ("ERRORS:\n\n- E999 IndentationError: unexpected indent", "- E999 IndentationError: unexpected indent"),
    ("Test Files  2 failed (2)\n     Tests  4 failed | 14 passed (18)\nError: cannot open the store", "Error: cannot open the store"),
    ("2 failed, 3 passed in 1.20s\nld: symbol not found", "ld: symbol not found"),
    ("AssertionError:\n  assert 'a' == 'b'", "AssertionError: assert 'a' == 'b'"),
    ("KeyError:", "KeyError:"), ("AssertionError", "AssertionError")])
def test_the_specific_line_names_the_error(text, line):
    assert error_line(text) == line and error_signature(text)


@pytest.mark.parametrize("text", [
    "Extension error:", "Error:", "Test Files  2 failed (2)", "Tests  4 failed | 14 passed (18)", "Tests:       1 failed, 2 passed, 3 total",
    "Test Suites: 1 failed, 1 total", "=== 2 failed, 3 passed, 1 warning in 1.20s ===", "Found 2 errors.", "FAILED (failures=2, errors=1)",
    "test result: FAILED. 3 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s", "!!! Interrupted: 1 error during collection !!!",
    "Tests run: 5, Failures: 2, Errors: 1, Skipped: 0", "npm ERR! Test failed.  See above for more details.",
    "error Command failed with exit code 1.", "make: *** [test] Error 1"])
def test_a_summary_or_a_bare_heading_names_nothing(text):
    assert error_line(text) is None and error_signature(text) is None
    assert not loop(claude(*[fails(text)] * 3)) and not loop(codex(*[("pytest", text, 1)] * 3))


def test_three_sphinx_extensions_are_three_errors():
    assert not loop(claude(*[fails(SPHINX.format(a, b)) for a, b in (("epub3", "imghdr"), ("latex", "roman"), ("html", "pipes"))]))
    assert loop(claude(*[fails(SPHINX.format("latex", "roman"))] * 3))


def test_the_whole_message_is_compared():
    long = "ValueError: " + "x" * 150
    a, b, c = (claude(fails(long + t))[0] for t in ("one", "two", "three"))
    assert a.error_line == b.error_line and len(a.error_line) <= 110        # shown short
    assert len({a.error_sig, b.error_sig, c.error_sig}) == 3
    assert not loop(claude(*[fails(long + t) for t in ("one", "two", "three")])) and loop(claude(*[fails(long)] * 3))


# one failing test, as each runner prints it; {} is the test's name
RUNNERS = {
    "pytest": "F\n____ test_{0} ____\nE   AssertionError: bad total\n==== short test summary info ====\nFAILED tests/test_a.py::test_{0} - AssertionError: bad total\n1 failed in 0.1s",
    "pytest --tb=no -q": "F\nFAILED tests/test_a.py::test_{0}\n1 failed in 0.1s",
    "python -m unittest": "FAIL: test_{0} (tests.T)\n----\nTraceback (most recent call last):\n  File \"a.py\", line 1\nAssertionError: 1 != 2\n\nFAILED (failures=1)",
    "npx vitest run": " FAIL  src/a.test.ts > calc > {0}\nAssertionError: expected 3 to be 4\n Test Files  1 failed (1)\n      Tests  1 failed | 4 passed (5)",
    "npx jest": "FAIL src/a.test.js\n  ● calc › {0}\n\n    expect(received).toBe(expected)\n\nTests:       1 failed, 4 passed, 5 total",
    "npm test": "FAIL src/a.test.js\n  calc\n    ✕ {0} (3 ms)\n\nTest Suites: 1 failed, 1 total\nTests:       1 failed, 4 passed, 5 total\nnpm ERR! Test failed.  See above for more details.",
    "bun test": "bun test v1.1\n(fail) calc > {0} [1.20ms]\n 4 pass\n 1 fail",
    "go test ./...": "--- FAIL: Test{0} (0.00s)\n    a_test.go:9: got 3, want 4\nFAIL\nFAIL\texample.com/calc\t0.002s",
    "cargo test": "test tests::{0} ... FAILED\n\nfailures:\n    tests::{0}\n\ntest result: FAILED. 4 passed; 1 failed; 0 ignored",
    "mvn test": "[ERROR] Tests run: 5, Failures: 1, Errors: 0, Skipped: 0, Time elapsed: 0.1 s <<< FAILURE! - in CalcTest\n[ERROR]   CalcTest.{0}:12 expected:<3> but was:<4>\n[ERROR] There are test failures."}


@pytest.mark.parametrize("cmd", RUNNERS)
def test_failing_tests_are_told_apart(cmd):
    for run in (lambda ns: claude(*[fails(RUNNERS[cmd].format(n), cmd) for n in ns]),
                lambda ns: codex(*[(cmd, RUNNERS[cmd].format(n), 1) for n in ns])):
        assert not loop(run(["adds", "subtracts", "divides"]))
        assert loop(run(["adds", "adds", "adds"]))


def names(*tests, line="E   AssertionError: bad total\n"):
    return fails(line + "".join(f"FAILED tests/test_a.py::test_{t} - AssertionError: bad total\n" for t in tests) + f"{len(tests)} failed in 1s")


def test_a_test_that_keeps_failing_among_others_is_a_loop():
    assert loop(claude(names("a"), names("a", "b"), names("0", "a", "b", "c")))              # more fail each time
    assert not loop(claude(names("a", "b", "c"), names("a", "b"), names("a")))               # fewer fail each time
    assert not loop(claude(names("a", "b"), names("c", "d"), names("e", "f")))


def test_the_message_names_the_failing_test():
    steps = claude(*[fails(RUNNERS["npx jest"].format("adds"), "npx jest")] * 3)
    assert next(h for h in fire(steps) if h["id"] == "CA003")["now"]["say"][0] == "same error 3 times: calc › adds failed"


def test_swe_agent_edit_errors_are_named_by_the_error_below():
    def reject(e):
        return ("edit 1:2\nx\nend_of_edit", "Your proposed edit has introduced new syntax error(s). Please read this error message carefully "
                f"and then retry editing the file.\n\nERRORS:\n- {e}\n\nThis is how your edit would have looked if applied")
    a, b = steps_from_pairs([reject("E999 IndentationError: unexpected indent"), reject("F821 undefined name 'x'")])
    assert a.error_line == "- E999 IndentationError: unexpected indent" and a.error_sig != b.error_sig


@pytest.mark.parametrize("text", [
    "[ERROR] " + "a.b." * 2000, "FAIL " + "x.test." * 5000, " " * 50000 + "x", "\n" * 50000, "____ " + "_ " * 20000, "Error:\n" * 2000,
    "error a\n" * 5000, "\u00d7 " + "1 " * 20000, "FAILED a::" + " - " * 15000 + "x", "Error: " + "a " * 50000])
def test_a_long_output_is_read_quickly(text):
    t = time.perf_counter()
    failed_tests(text), error_line(text), error_signature(text)
    assert time.perf_counter() - t < 2
