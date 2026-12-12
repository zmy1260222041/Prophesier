"""What stops this machine from running Prophesier, and how to fix each thing.

Two kinds of callers:

- Every entry point (learning_state.py, both installers, the quickstart) calls `require()` before it imports anything
  that needs Python 3.9+ or SQLite. A missing or outdated dependency then ends in a sentence that says what to install,
  not in a traceback.
- The installers' `doctor` subcommands use the rest: they check this Python, the state database and every hook command
  registered in a workspace, and run each hook once, through the shell as the host would, against a throw-away
  database (the Claude Code end-of-turn check against a made-up transcript).

The hooks themselves stay silent on every error, because they must never block a message; `doctor` is where a broken
installation becomes visible. This module loads only the standard library, and sqlite3 only inside functions, so it can
still describe a Python that was built without SQLite.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from .state import DB_ENV, default_db_path

MIN_PYTHON = (3, 9)
# Every write uses INSERT ... ON CONFLICT ... DO UPDATE (UPSERT), which SQLite added in version 3.24.0 (2018-06-04).
MIN_SQLITE = (3, 24, 0)
# What a doctor run puts in its throw-away database: one concept that the probe message names, so that a working hook
# has something to say. The database lives in a temporary folder and is deleted with it.
PROBE_CONCEPTS = [{"id": "doctor-probe", "label": "Softmax (doctor probe)",
                   "definition": "Exists only in the throw-away database of a doctor run.", "aliases": ["softmax"]}]
PROBE_MESSAGE = "what is softmax"
BRIEF_HEADER = "学习状态清单"
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def environment_problems():
    """What stops this Python from running the tools: one message per problem, each with its fix. [] when nothing does."""
    problems = []
    if tuple(sys.version_info[:2]) < MIN_PYTHON:
        version = ".".join(str(part) for part in sys.version_info[:3])
        problems.append(
            f"Python {version} ({sys.executable}) is too old: Prophesier needs Python 3.9 or newer. Install a current "
            "Python (python.org, Homebrew or your system's package manager) and run the command with it.")
    try:
        import sqlite3
    except ImportError:
        problems.append(
            f"This Python ({sys.executable}) was built without its sqlite3 module, which stores the learning state. No "
            "database server is involved: SQLite is a library that ships inside Python. Use a Python that has it (the "
            "python.org installers, Homebrew and most Linux distribution packages do), or, if you built this one "
            "yourself (with pyenv, for example), install the SQLite development package first (libsqlite3-dev on "
            "Debian or Ubuntu, sqlite-devel on Fedora or RHEL) and build it again.")
        return problems
    if sqlite3.sqlite_version_info < MIN_SQLITE:
        problems.append(
            f"This Python ({sys.executable}) uses SQLite {sqlite3.sqlite_version}; Prophesier needs 3.24.0 or newer, "
            "because every write uses INSERT ... ON CONFLICT DO UPDATE, which older versions reject as a syntax error. "
            "Use a Python that comes with a newer SQLite, such as the python.org installers or Homebrew.")
    return problems


def require():
    """Exit with the problems and their fixes when this Python cannot run the tools. Call it before importing sqlite3."""
    problems = environment_problems()
    if problems:
        sys.exit("\n".join(problems))


def damaged_database(path, detail):
    """What to say when SQLite cannot read the state database file: which file it is, and the way out."""
    quoted = shlex.quote(str(path))
    return (f"{path} cannot be read as a state database ({detail}). Move it aside, for example "
            f"`mv {quoted} {quoted}.broken`; the next write creates a new, empty database, and the old file stays "
            f"where you put it. Or point ${DB_ENV} (or --db) at another file.")


def database_report(path):
    """(summary, problems) for the state database at `path`. Read-only: it never creates or changes the file."""
    if not path.exists():
        existing = next((folder for folder in path.parents if folder.exists()), None)
        if existing is not None and not os.access(existing, os.W_OK):
            return f"{path}: not created yet", [
                f"{existing} is not writable, so the first write cannot create {path}. Make it writable, or point "
                f"${DB_ENV} at a file in a folder you can write to."]
        return f"{path}: not created yet; the first write (the model's first `graph`) creates it", []
    try:
        import sqlite3
    except ImportError:
        return f"{path}: not checked (this Python has no sqlite3 module)", []
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
            verdict = db.execute("PRAGMA quick_check").fetchone()[0]
            counts = {}
            for table in ("topics", "concepts", "briefs"):
                try:
                    counts[table] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                except sqlite3.Error:
                    counts[table] = 0
    except sqlite3.Error as error:
        text = str(error)
        if "locked" in text or "busy" in text:
            return f"{path}: busy ({text}); another program is writing to it, run the check again in a moment", []
        if "unable to open" in text:
            return f"{path}: cannot be opened", [f"{path} cannot be opened ({text}). Check that you can read it."]
        return f"{path}: cannot be read", [damaged_database(path, text)]
    if verdict != "ok":
        return f"{path}: damaged", [damaged_database(path, f"integrity check: {verdict}")]
    return (f"{path}: {counts['topics']} topics, {counts['concepts']} concepts, {counts['briefs']} briefs logged; "
            "integrity check passed"), []


def command_words(command):
    """A registered hook command split the way the shell would; [] when it cannot be parsed."""
    try:
        return shlex.split(command) if isinstance(command, str) else []
    except ValueError:
        return []


def runs_script(command, script_name):
    """True when `command` runs a script named `script_name`, whatever Python or checkout it uses."""
    return any(Path(word).name == script_name for word in command_words(command))


def command_parts(command, script_name):
    """(leading VAR=value words, interpreter, script path) of a registered hook command; None for a missing part."""
    words = command_words(command)
    index = 0
    while index < len(words) and ASSIGNMENT.match(words[index]):
        index += 1
    interpreter = words[index] if index < len(words) else None
    script = next((word for word in words[index + 1:] if Path(word).name == script_name), None)
    return words[:index], interpreter, script


def command_problems(command, script_name):
    """What stops a registered hook command from running: its Python or its script is gone. [] when nothing does."""
    _, interpreter, script = command_parts(command, script_name)
    if interpreter is None:
        return ["the command cannot be read"]
    problems = []
    if not (Path(interpreter).exists() if os.sep in interpreter else shutil.which(interpreter)):
        problems.append(f"its Python no longer exists: {interpreter}")
    if script is None or not Path(script).exists():
        problems.append(f"its script no longer exists: {script} (was this checkout moved or deleted?)")
    return problems


def last_line(text):
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def try_hook(command, script_name, payload, injected_text):
    """Run a registered hook command once, through the shell as the host does, against a throw-away database.

    `payload` is the JSON the host would send on stdin; `injected_text(output)` digs the injected text out of the
    hook's parsed output. Returns None when a brief came back, otherwise what went wrong (a message starting with
    "not tested" when the run was not attempted). Nothing outside a temporary folder is read or written: the database
    and the hook's own bookkeeping both live there for the run.
    """
    assignments, interpreter, script = command_parts(command, script_name)
    if interpreter is None or script is None:
        return "not tested: the command does not name the hook script"
    if any(word.startswith("DIALOGUE_LEARNING_") for word in assignments):
        return "not tested: the command sets DIALOGUE_LEARNING_* itself, and a test run must not touch the real database"
    shell = shutil.which("sh")
    if shell is None:
        return "not tested: there is no POSIX shell (sh) to run it with; Windows is untested"
    tool = Path(script).resolve().parent.parent / "learning_state.py"
    prefix = " ".join(shlex.quote(word) for word in [*assignments, interpreter])
    with tempfile.TemporaryDirectory(prefix="prophesier-doctor-") as folder:
        probe = Path(folder) / "probe.sqlite3"
        env = {key: value for key, value in os.environ.items() if not key.startswith("DIALOGUE_LEARNING_")}
        env.update(DIALOGUE_LEARNING_DB=str(probe), DIALOGUE_LEARNING_STATE=str(Path(folder) / "brief-state.json"))
        try:
            # Seeded with the hook's own Python: if that Python cannot run the state tool, its error says why. `--db`
            # as well as the variable, so that the seed lands in the throw-away database whatever the tool reads.
            seed = subprocess.run(
                [shell, "-c", f"{prefix} {shlex.quote(str(tool))} --db {shlex.quote(str(probe))} concepts add"],
                input=json.dumps(PROBE_CONCEPTS), capture_output=True, text=True, timeout=60, env=env)
            if seed.returncode != 0:
                return f"its Python cannot run the state tool: {last_line(seed.stderr) or f'exit code {seed.returncode}'}"
            result = subprocess.run([shell, "-c", command], input=payload, capture_output=True, text=True,
                                    timeout=60, env=env)
        except (OSError, subprocess.SubprocessError) as error:
            return f"it could not be run: {error}"
    try:
        text = injected_text(json.loads(result.stdout))
    except (ValueError, LookupError, TypeError, AttributeError):
        text = None
    if isinstance(text, str) and BRIEF_HEADER in text:
        return None
    reason = last_line(result.stderr)
    return "it ran but returned no brief" + (f" ({reason})" if reason else "")


def probe_transcript():
    """The made-up session transcript (Claude Code's .jsonl format) that an end-of-turn check is test-run against: a
    teaching turn that ran `observe`, whose brief lists "A 当已知" and whose reply has no assumptions line. A working
    hook holds it."""
    stamp = "2026-01-01T00:00:{:02d}Z".format
    entries = [
        {"type": "user", "timestamp": stamp(0), "message": {"role": "user", "content": PROBE_MESSAGE}},
        {"type": "attachment", "timestamp": stamp(1), "attachment": {
            "type": "hook_additional_context", "hookEvent": "UserPromptSubmit",
            "content": [f"{BRIEF_HEADER}（learning_state.py brief）\n消息里提到的概念：\n"
                        "A 当已知：Softmax（doctor-probe）——doctor probe"]}},
        {"type": "assistant", "timestamp": stamp(2), "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "python3 learning_state.py observe doctor-probe e1"}}]}},
        {"type": "assistant", "timestamp": stamp(3), "message": {"role": "assistant", "content": [
            {"type": "text", "text": "An explanation written by a doctor test run. " * 10}]}},
    ]
    return "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)


def try_stop_hook(command, script_name, workspace):
    """Run a registered end-of-turn check (Claude Code Stop hook) once, through the shell as Claude Code does, against
    the made-up transcript.

    Returns None when it held the turn, otherwise what went wrong (a message starting with "not tested" when the run
    was not attempted). The transcript and the hook's record of held turns both live in a temporary folder;
    DIALOGUE_LEARNING_STOP_DEBUG makes the hook print the cause of an error to stderr.
    """
    assignments, interpreter, script = command_parts(command, script_name)
    if interpreter is None or script is None:
        return "not tested: the command does not name the hook script"
    if any(word.startswith("DIALOGUE_LEARNING_") for word in assignments):
        return "not tested: the command sets DIALOGUE_LEARNING_* itself, and a test run must not touch the real records"
    shell = shutil.which("sh")
    if shell is None:
        return "not tested: there is no POSIX shell (sh) to run it with; Windows is untested"
    with tempfile.TemporaryDirectory(prefix="prophesier-doctor-") as folder:
        transcript = Path(folder) / "probe.jsonl"
        transcript.write_text(probe_transcript(), encoding="utf-8")
        env = {key: value for key, value in os.environ.items() if not key.startswith("DIALOGUE_LEARNING_")}
        env.update(DIALOGUE_LEARNING_DB=str(Path(folder) / "probe.sqlite3"),
                   DIALOGUE_LEARNING_STOP_STATE=str(Path(folder) / "stop-check.json"), DIALOGUE_LEARNING_STOP_DEBUG="1")
        payload = json.dumps({"session_id": "prophesier-doctor", "transcript_path": str(transcript),
                              "cwd": str(workspace), "hook_event_name": "Stop", "stop_hook_active": False,
                              "last_assistant_message": ""})
        try:
            result = subprocess.run([shell, "-c", command], input=payload, capture_output=True, text=True,
                                    timeout=60, env=env)
        except (OSError, subprocess.SubprocessError) as error:
            return f"it could not be run: {error}"
    try:
        output = json.loads(result.stdout)
        held = output.get("decision") == "block" and "本轮当作已知" in output.get("reason", "")
    except (ValueError, AttributeError, TypeError):
        held = False
    if held:
        return None
    reason = last_line(result.stderr)
    return "it ran but did not hold the made-up turn that lacked the assumptions line" + (f" ({reason})" if reason else "")


class Report:
    """Prints a doctor run line by line and counts the problems."""

    def __init__(self):
        self.problems = 0

    def section(self, title):
        print(title)

    def ok(self, text):
        print(f"  ok       {text}")

    def note(self, text):
        print(f"  note     {text}")

    def problem(self, text):
        self.problems += 1
        print(f"  PROBLEM  {text}")

    def finish(self):
        """Print the verdict and return the exit code: 0 when nothing needs fixing, 1 otherwise."""
        if self.problems:
            print(f"\n{self.problems} problem(s) found; each PROBLEM line says how to fix it.")
            return 1
        print("\nAll checks passed.")
        return 0


def check_basics(report):
    """This Python, and the state database it would use."""
    report.section(f"Python ({sys.executable})")
    problems = environment_problems()
    for problem in problems:
        report.problem(problem)
    if not problems:
        import sqlite3
        report.ok(f"Python {sys.version.split()[0]} with SQLite {sqlite3.sqlite_version}")
    report.section("State database")
    summary, problems = database_report(default_db_path())
    for problem in problems:
        report.problem(problem)
    if not problems:
        report.ok(summary)
    if os.environ.get(DB_ENV):
        report.note(f"${DB_ENV} is set in this shell. The hooks see the environment of the program that runs them "
                    "(Claude Code, Antigravity), not this shell's: set it there too, or leave it unset everywhere.")


def check_hooks(report, commands, script_name, payload_for, injected_text, fix):
    """Check every command registered for one host's hook, and test-run each one that can run."""
    if not commands:
        report.problem(f"not installed. Fix: {fix}")
        return
    if len(commands) > 1:
        report.problem(f"registered {len(commands)} times, so every message gets {len(commands)} briefs. "
                       f"Fix: {fix} (it keeps one)")
    for command in commands:
        problems = command_problems(command, script_name)
        if problems:
            report.problem(f"{command}: {'; '.join(problems)}. Fix: {fix}")
            continue
        failure = try_hook(command, script_name, payload_for(command), injected_text)
        if failure is None:
            report.ok(f"{command}: a test run against a throw-away database returned a brief")
        elif failure.startswith("not tested"):
            report.note(f"{command}: {failure}")
        else:
            report.problem(f"{command}: {failure}. Fix: run install again with a Python that passes the checks "
                           f"above: {fix}")


def check_stop_hooks(report, commands, script_name, workspace, fix):
    """Check every registered end-of-turn check (Claude Code Stop hook), and test-run each one that can run against the
    made-up transcript.

    A missing one is only a note: the brief works without it, it just loses the reminder at the end of a turn.
    """
    if not commands:
        report.note(f"not installed (was this folder installed before the end-of-turn check existed?). To add it: {fix}")
        return
    if len(commands) > 1:
        report.problem(f"registered {len(commands)} times, so every turn is checked {len(commands)} times. "
                       f"Fix: {fix} (it keeps one)")
    for command in commands:
        problems = command_problems(command, script_name)
        if problems:
            report.problem(f"{command}: {'; '.join(problems)}. Fix: {fix}")
            continue
        failure = try_stop_hook(command, script_name, workspace)
        if failure is None:
            report.ok(f"{command}: a test run against a made-up transcript held the turn that lacked the assumptions line")
        elif failure.startswith("not tested"):
            report.note(f"{command}: {failure}")
        else:
            report.problem(f"{command}: {failure}. Fix: run install again with a Python that passes the checks "
                           f"above: {fix}")
