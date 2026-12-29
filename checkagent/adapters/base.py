"""One step schema for every agent.

An adapter turns an agent's log into a list of `Step`s. Everything downstream
(the state grammar, the atlas check, the rulebook, the report, the RL reward)
reads only `Step`s, so supporting a new agent means writing one adapter.

    action     one of checkagent.grammar.ACTIONS
    target     what the step acted on, repo-relative (a file, a script, a search
               pattern); never an absolute path
    error      the step's output showed an error (traceback, failing tests,
               rejected edit, tool error)
    raw        a short excerpt of the command or tool call, for display only
    tokens     tokens the agent spent on this step, if the log records them
    error_sig  a short stable hash of error_line (same error -> same sig), used by
               rules such as CA003 error echo; None when no error could be named
    error_line the line that names the error, readable: shortened, no absolute paths
    fails      how many tests failed, when the output says
    command    the whole shell command, when the step ran one. `raw` is cut short
               and can hold more than the command (Claude Code's description)
"""
from __future__ import annotations

import re

from ..grammar import ACTIONS, has_error, walk_actions

TYPE_CHECKING = False       # as in typing, without importing it
if TYPE_CHECKING:
    from pathlib import Path


class Step:
    def __init__(self, action: str, target: str = "", error: bool = False, raw: str = "", tokens: int | None = None,
                 error_sig: str | None = None, error_line: str | None = None, command: str = "", fails: int | None = None):
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        self.action, self.target, self.error, self.raw, self.tokens = action, target, error, raw, tokens
        self.error_sig, self.error_line, self.command, self.fails = error_sig, error_line, command, fails

    def __eq__(self, other):
        return vars(self) == vars(other) if isinstance(other, Step) else NotImplemented

    __hash__ = None         # mutable

    def __repr__(self) -> str:
        return f"Step({', '.join(f'{k}={v!r}' for k, v in vars(self).items())})"

    @property
    def token(self) -> str:
        """Compact form used by the grammar: action, plus "!" if it errored."""
        return self.action + ("!" if self.error else "")

    def to_dict(self) -> dict:
        return dict(vars(self))


class Adapter:
    """Interface: say whether a file is yours, and parse it into Steps."""
    name = "base"

    def detect(self, path: Path) -> bool:          # pragma: no cover - interface
        raise NotImplementedError

    def parse(self, path: Path) -> list[Step]:     # pragma: no cover - interface
        raise NotImplementedError


def tokens(steps: list[Step]) -> list[str]:
    return [s.token for s in steps]


def state_keys(steps: list[Step]) -> list[str]:
    return walk_actions(tokens(steps))


_ZERO = re.compile(r"(?<![\d.,])0 (?:failed|errors?)\b", re.I)
_GO_FAIL = re.compile(r"^\s*--- FAIL: ", re.M)


def output_error(text: str) -> bool:
    """The grammar's has_error, minus counts of zero ("12 passed, 0 failed"), plus Go's "--- FAIL: TestAdd". For live agents' logs only:
    the graphs were built with has_error, so the SWE-agent adapter keeps it."""
    return has_error(_ZERO.sub("", text or "")) or bool(_GO_FAIL.search(text or ""))


_FAILS = re.compile(r"\b(\d+) (?:failed|failing|fail|errors?)\b|\b(?:failures|errors)[=:] ?(\d+)", re.I)


def fail_count(text: str) -> int | None:
    """How many tests failed, from the last summary line that has failures. Go prints none: count its failed tests."""
    for line in reversed((text or "").splitlines()):
        n = sum(int(a or b) for a, b in _FAILS.findall(line))
        if n:
            return n
    return len(re.findall(r"^--- FAIL: ", text or "", re.M)) or None


_ERR_LINE = re.compile(r"^\s*(?:E\s+)?([\w.]*(?:Error|Exception|Failure|Warning)\b.*)$", re.M)
_ANY_ERR = re.compile(r"^.*(?:error|failed|not found|no such file|rejected|traceback|--- fail: ).*$", re.M | re.I)


def _pick_error_line(text: str) -> str | None:
    if not text:
        return None
    m = _ERR_LINE.findall(text)
    if m:
        return m[-1].strip()
    # "12 passed, 0 failed" is not what went wrong
    return next((x.group(0).strip() for x in _ANY_ERR.finditer(text) if _ANY_ERR.search(_ZERO.sub("", x.group(0)))), None)


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ABS_PATH = (        # compiled on first use (re caches it): most hook calls have no error
    r"(?P<url>\b(?!file:)[A-Za-z][\w+.-]+://[^\s'\"]+)"               # a URL is not a local path
    r"|(?P<q>['\"])(?:file://)?(?P<quoted>(?:[A-Za-z]:)?[\\/][^'\"\n]*)(?P=q)"  # quoted: may hold spaces
    r"|(?<![\w.])(?:file://)?(?P<win>[A-Za-z]:\\+(?:[^\\/:*?\"'<>|\n]+\\+)*[^\\/:*?\"'<>|\s]*)"
    r"|(?<![\w.])(?:file://)?(?P<plain>(?:[A-Za-z]:/|/|\\\\)[\w.@+~-]+(?:[\\/]+[\w.@+~-]+)*[\\/]?)")


def error_line(text: str, root: str | None = None, limit: int = 110) -> str | None:
    """The line that names the error: shown to the agent, and what error_signature hashes.

    Paths under `root` become repo-relative; any other absolute path is cut to the file name.
    """
    text = _ANSI.sub("", text or "")
    line = _pick_error_line(text)
    if line and "traceback (most recent call last)" in line.lower():
        # exceptions not named *Error (ImproperlyConfigured, SystemExit): take the line the traceback ends with
        tail = text[text.lower().rindex("traceback (most recent call last)"):].splitlines()[1:]
        line = next((x.strip() for x in tail if re.match(r"[A-Za-z_][\w.]*(?::\s|$)", x)), None)
    if not line:
        return None
    line = re.sub(r"</?tool_use_error>", "", line)
    if root:
        r = re.escape(str(root).replace("\\", "/").rstrip("/")).replace("/", r"[\\/]+")
        line = re.sub(r"(?<![\w.])" + r + r"[\\/]+(?=[\w.])", "", line, flags=re.I)

    def short(m):
        if m["url"]:
            return m["url"]
        p = m["quoted"] or m["win"] or m["plain"]
        name = re.split(r"[\\/]+", p.rstrip("\\/"))[-1] or p      # a bare "/" stays
        return f"{m['q']}{name}{m['q']}" if m["q"] else name

    line = " ".join(re.sub(_ABS_PATH, short, line).split())
    return line if len(line) <= limit else line[:limit - 3].rstrip() + "..."


def same_error(line: str | None) -> str:
    """What makes two errors the same: names and quoted values count, numbers and addresses don't."""
    return re.sub(r"0x[0-9a-f]+|\d+", "#", (line or "").lower())


def error_signature(text: str, root: str | None = None) -> str | None:
    """Stable short hash of error_line, the one definition of "the same error": `report`, the live hook and
    `rules eval` all match on it. No module named 'a' and No module named 'b' are two errors."""
    line = error_line(text, root)
    if not line:
        return None
    import hashlib
    return hashlib.sha1(same_error(line).encode()).hexdigest()[:10]


def relative_target(path: str, root: str | None = None) -> str:
    """Repo-relative form of a path; never absolute.

    With a known root (Claude Code's cwd), strip it. SWE-agent paths look like
    /<repo>/pkg/mod.py: drop the leading /<repo>/. Anything else absolute keeps
    only its last two parts.
    """
    p = str(path or "").strip().strip("'\"").replace("\\", "/")
    if not p:
        return ""
    if root:
        r = str(root).replace("\\", "/").rstrip("/") + "/"
        if p.lower().startswith(r.lower()):
            return p[len(r):]
    if re.match(r"^[A-Za-z]:/", p) or p.startswith("~"):
        return "/".join(p.split("/")[-2:])
    if p.startswith("/"):
        parts = [x for x in p.split("/") if x]
        return "/".join(parts[1:]) if len(parts) > 1 else (parts[0] if parts else "")
    return p
