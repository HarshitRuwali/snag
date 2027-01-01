// Snag for Pi: warn mid-run, after each turn, not only at the end.
//
// Install, then just run pi:
//
//   pi install git:github.com/isthatananya/snag
//   pi
//
// `pi install` clones this repo and loads the extension declared in the
// root package.json. The first turn installs the Python side into
// ~/.snag/venv (relate-db only, from requirements.txt), so the end user
// never touches Python. SNAG_PYTHON and SNAG_HOME override that for
// development.
//
// `turn_end` fires after every assistant turn and its tool results have
// been persisted, and before the next model request. `tool_result` is too
// early: it fires before the result is written to the session file, so
// the check would see the previous state.
//
// Green and quiet: it only notifies when a proven rule fires (CA001, CA003)
// or the light is red, and only once per new state. In print/json mode
// notify is a no-op, so warnings are also appended to $SNAG_LOG
// (default ~/.snag/pi-warnings.log).
import { execFile } from "node:child_process";
import { appendFileSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const exec = promisify(execFile);
const LOG = process.env.SNAG_LOG ?? `${homedir()}/.snag/pi-warnings.log`;

// examples/pi/snag.ts -> repo root. `pi install` loads from its clone, so
// this tracks whichever checkout the user installed.
const ROOT = process.env.SNAG_HOME ?? resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const VENV = `${homedir()}/.snag/venv`;
const PYTHON = process.env.SNAG_PYTHON ?? `${VENV}/bin/python`;

let ready: Promise<boolean> | null = null;

/** True when PYTHON can already run the check. */
async function hasPython(): Promise<boolean> {
  try {
    await exec(PYTHON, ["-c", "import relate"], { timeout: 10000 });
    return true;
  } catch {
    return false;
  }
}

/** Install relate-db into ~/.snag/venv, once. uv first (no ensurepip needed), then python3 -m venv. */
async function installPython(): Promise<boolean> {
  const venv = `${VENV}/bin/python`;
  try {
    await exec("uv", ["venv", "--python", "3.14", VENV], { timeout: 120000 });
    await exec("uv", ["pip", "install", "--python", venv, "-r", `${ROOT}/requirements.txt`], { timeout: 300000 });
    return existsSync(venv);
  } catch {}
  try {
    await exec("python3", ["-m", "venv", VENV], { timeout: 120000 });
    await exec(venv, ["-m", "pip", "install", "-q", "-r", `${ROOT}/requirements.txt`], { timeout: 300000 });
    return existsSync(venv);
  } catch {
    return false;
  }
}

function ensurePython(): Promise<boolean> {
  ready ??= (async () => process.env.SNAG_PYTHON ? hasPython() : hasPython() || installPython())();
  return ready;
}

export default function (pi: ExtensionAPI) {
  let lastWarned = "";
  pi.on("turn_end", async (_event, ctx) => {
    const file = ctx.sessionManager.getSessionFile() ?? process.env.PI_SESSION_FILE;
    if (!file || !(await ensurePython())) return;
    try {
      const { stdout } = await exec(PYTHON, ["-m", "checkagent.pi_check", file], {
        cwd: ROOT,
        timeout: 20000,
        env: { ...process.env, PYTHONPATH: ROOT },
      });
      const first = stdout.trim().split("\n")[0] ?? "";
      const proven = /^light: red\b/.test(first) || /\((CA001|CA003)\)/.test(stdout);
      if (!proven || first === lastWarned) return;
      lastWarned = first;
      try {
        appendFileSync(LOG, stdout.trim() + "\n---\n");
      } catch {}
      ctx.ui.notify("Snag:\n" + stdout.trim(), "warning");
    } catch {
      // a hook must never break the agent
    }
  });
}
