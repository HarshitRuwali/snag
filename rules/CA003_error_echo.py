"""Hitting the same error over and over."""
from checkagent.rules import name_files

ID = "CA003"
NAME = "error echo"
SUMMARY = "the same error signature 3 or more times"
FIX_HINT = "This error has come back 3 times. Change approach: read the traceback's last frame and fix that, or revert."
NEEDS_ERROR = True          # fires only on a step that errored, so the hook can skip it after a clean one
SPEAK_AT = (3, 5, 8)         # repeats at which to speak; in between the rule still fires, silently
SPAN = 5                     # speak only if three repeats fall within this many steps (results/ca003_window.json)


def streak(at):
    """The newest repeats that came close together: every three in a row within SPAN steps."""
    i = len(at) - 1
    if i < 2 or at[i] - at[i - 2] > SPAN:
        return at[-1:]
    i -= 2
    while i > 0 and at[i + 1] - at[i - 1] <= SPAN:
        i -= 1
    return at[i:]


def repeats(steps):
    """(step, the steps with the same error so far) for each error. When fewer tests fail than ever before
    with this error, that is progress: the count starts again."""
    seen, fewest = {}, {}
    for i, s in enumerate(steps):
        sig = getattr(s, "error_sig", None)
        if not (s.error and sig):
            continue
        n = getattr(s, "fails", None)
        if n and n < fewest.get(sig, n + 1):
            if sig in fewest:
                seen[sig] = []
            fewest[sig] = n
        seen.setdefault(sig, []).append(i)
        yield i, seen[sig]


def detect(steps):
    return [i for i, at in repeats(steps) if len(at) >= 3]


_SETUP = ("no module named", "command not found", "no such file or directory", "improperlyconfigured",
          "importerror", "permission denied", "could not connect", "connection refused")


def describe(steps):
    """The loop in the agent's own terms: which error, how often, and what it already tried.

    Repeats spread over a long session are usually separate problems: return False and stay silent.
    """
    last = steps[-1]
    line = getattr(last, "error_line", None)
    at = []
    for _, at in repeats(steps):
        pass
    at = streak(at)
    if len(at) < 3:
        return False
    say = [f"same error {len(at)} times" + (f": {line}" if line else "")]
    since = steps[at[0]:]
    tries = [s for s in since if s.action in ("edit", "edit_test")]
    files = name_files(tries)
    cmds = {" ".join((s.command or s.raw).split()) for s in since if (s.command or s.raw) and s.action in ("run_repro", "run_tests", "other")}
    done = []
    if files:
        bad = sum(s.error for s in tries)
        done.append(f"{len(tries)} edit{'s' * (len(tries) > 1)} to {files}"
                    + ("" if not bad else " (all failed)" if bad == len(tries) else f" ({bad} failed)"))
    if len(cmds) > 1:
        done.append(f"{len(cmds)} different commands")
    if done:
        say.append("since the first one: " + ", ".join(done))
    if line and any(w in line.lower() for w in _SETUP):
        say.append("next: this looks like setup, not your fix. find how this repo runs its own tests or scripts")
    elif done:
        say.append("next: don't repeat those. re-read the line that fails, then try a different fix")
    else:
        say.append("next: re-read the line that fails, then change something before you run it again")
    return {"say": say, "count": len(at), "due": len(at) in SPEAK_AT, "key": last.error_sig}
