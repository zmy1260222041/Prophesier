#!/usr/bin/env python3
"""Install, remove, inspect or check the learning-brief hook for Antigravity in one workspace.

    python3 scripts/antigravity_hook.py install ~/path/to/workspace                # always on
    python3 scripts/antigravity_hook.py install ~/path/to/workspace --on-demand    # per conversation
    python3 scripts/antigravity_hook.py status  ~/path/to/workspace
    python3 scripts/antigravity_hook.py doctor  ~/path/to/workspace                # check everything, test-run the hook
    python3 scripts/antigravity_hook.py remove  ~/path/to/workspace

Antigravity loads the `.agents/` folder at the root of every workspace by itself, so everything installed here
applies to that workspace only:

- `.agents/hooks.json`: registers the PreInvocation hook (`hooks/antigravity_brief.py` runs before every model
  call) under the name `dialogue-learning`. Other hooks already in the file are preserved; if the file exists and has
  to change, a `.bak-<timestamp>` copy is left next to it first. Whatever command was registered under that name
  before (from another checkout, by another Python) is replaced, so running `install` again also repairs a hook whose
  checkout was moved.
- `.agents/rules/dialogue-learning.md`: the rule that tells the model how to use the brief and how to write back
  (template: rules/antigravity-rule.md, with the local tool path filled in).

Always on (default): every conversation in the workspace gets the brief, and the rule file is installed.
On demand (`--on-demand`): no rule file (it would be loaded by every conversation). A conversation in which the
user says "enable learning brief" (or 启用学习清单) gets a brief from that message on, together with the full
usage text once; "disable learning brief" (or 停用学习清单) switches it off again. Re-running `install` with or
without the flag switches between the two modes.

`install` refuses to register a hook that this Python could not run (Python older than 3.9, no sqlite3 module, SQLite
older than 3.24). The hook never blocks a message and says nothing when it fails; `doctor` checks this Python, the
state database and the registered command, test-runs the hook against a throw-away database the way Antigravity
would, and prints a fix for every problem (exit code 1 when there is one).

Mechanics (Antigravity 2.34 and later, as verified by the original author; check the current Antigravity docs
if the hook stops firing): hook commands run through `sh -c`, read a JSON event on stdin, write a JSON result to
stdout, and run synchronously. The `|| true` at the end of the command is essential: if the script or the
interpreter is missing, the command must still exit with 0.
"""

import argparse
import contextlib
import json
import shlex
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hooks"))

# All three load sqlite3 only when they need it, so this script still runs, and explains, on a Python built without it.
from antigravity_brief import ENABLED, RULE_TEMPLATE, fill  # noqa: E402
from dialogue_learning import doctor as checks  # noqa: E402
from dialogue_learning.state import database_summary  # noqa: E402

SCRIPT = ROOT / "hooks" / "antigravity_brief.py"
COMMAND = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT))} || true"
ON_DEMAND_COMMAND = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT))} --on-demand || true"
HOOK_NAME = "dialogue-learning"
RULE_NAME = "dialogue-learning.md"
THIS = shlex.quote(str(Path(__file__).resolve()))
PATHS_NOTE = ("Note: the files above contain absolute paths from this machine (your home folder, the Python interpreter).\n"
              "Do not commit .agents/ to a public repository; add it to .gitignore instead.")
ON_DEMAND_LABEL = "installed (on demand: only conversations that said \"enable learning brief\")"


def agents_dir(folder):
    return Path(folder).expanduser() / ".agents"


def load(path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise SystemExit(f"{path} is not valid JSON ({error}); left untouched")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def backup(path):
    if path.exists():
        copy = path.with_name(f"{path.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
        shutil.copy2(path, copy)
        print(f"previous file backed up: {copy}")


def registered_commands(data):
    """The commands registered under this project's hook name, normally exactly one, whoever registered them.

    Recognised by the name, not by comparing whole commands: the command holds absolute paths, which change when the
    checkout moves or another Python runs `install`, and a stale entry must still be found, reported and replaced.
    """
    hook = data.get(HOOK_NAME) if isinstance(data, dict) else None
    items = hook.get("PreInvocation", []) if isinstance(hook, dict) else []
    return [item["command"] for item in items if isinstance(item, dict) and isinstance(item.get("command"), str)]


def on_demand(command):
    return "--on-demand" in checks.command_words(command)


def install(folder, on_demand_mode=False):
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise SystemExit(f"folder does not exist: {folder}")
    problems = checks.environment_problems()
    if problems:
        raise SystemExit("\n".join(problems) + "\nNothing was installed: the hook would run with this Python "
                         f"({sys.executable}) and fail, silently, before every model call. Run install again with a "
                         "Python that has these fixed.")
    agents = agents_dir(folder)

    hooks = agents / "hooks.json"
    data = load(hooks)
    if not isinstance(data, dict):
        raise SystemExit(f"{hooks} is not a JSON object; left untouched")
    command = ON_DEMAND_COMMAND if on_demand_mode else COMMAND
    earlier = registered_commands(data)
    if earlier != [command]:
        backup(hooks)
        data[HOOK_NAME] = {"PreInvocation": [{"type": "command", "command": command, "timeout": 10}]}
        save(hooks, data)
        for old in earlier:
            print(f"replaced an earlier hook command: {old}")
    print(f"hook: {hooks}")

    rule = agents / "rules" / RULE_NAME
    check = f"To check the installation at any time, test run included: python3 {THIS} doctor {shlex.quote(str(folder))}"
    if on_demand_mode:
        if rule.exists():
            backup(rule)
            rule.unlink()
            print(f"removed the always-on rule: {rule}")
        print("on demand: in a conversation of this workspace, say \"enable learning brief\" (or 启用学习清单); that\n"
              "conversation gets a brief on every message from then on. Say \"disable learning brief\" to stop.\n"
              "Other conversations are not affected.")
        print(PATHS_NOTE)
        print(f"database: {database_summary()}")
        print(check)
        return
    text = fill(RULE_TEMPLATE.read_text(encoding="utf-8"))
    if rule.exists() and rule.read_text(encoding="utf-8") != text:
        backup(rule)
    rule.parent.mkdir(parents=True, exist_ok=True)
    rule.write_text(text, encoding="utf-8")
    print(f"rule: {rule}")
    print("Antigravity normally picks this up by itself. Once the database has concepts, a message in that workspace\n"
          "should show a system message starting with 学习状态清单; if it does not, open a new conversation or reload\n"
          "the window. The hook is silent until the first `graph` write has created the database.")
    print(PATHS_NOTE)
    print(f"database: {database_summary()}")
    print(check)


def remove(folder):
    agents = agents_dir(folder)
    hooks = agents / "hooks.json"
    data = load(hooks)
    if isinstance(data, dict) and HOOK_NAME in data:
        data.pop(HOOK_NAME)
        if data:
            save(hooks, data)
        else:
            hooks.unlink()
        print(f"hook removed: {hooks}")
    else:
        print(f"hook was not installed: {hooks}")
    rule = agents / "rules" / RULE_NAME
    if rule.exists():
        if rule.read_text(encoding="utf-8") == fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
            rule.unlink()
            print(f"rule removed: {rule}")
        else:
            print(f"rule left in place (it differs from what install wrote; delete it yourself if you want it gone): {rule}")
    for directory in (agents / "rules", agents):
        # Only empty folders go; if somebody else's files are in there, rmdir fails and they stay.
        with contextlib.suppress(OSError):
            directory.rmdir()


def status(folder):
    agents = agents_dir(folder)
    commands = registered_commands(load(agents / "hooks.json"))
    print(agents / "hooks.json")
    if not commands:
        print("  not installed")
    for command in commands:
        print(f"  {ON_DEMAND_LABEL if on_demand(command) else 'installed (always on)'}")
        print(f"  command: {command}")
        problems = checks.command_problems(command, SCRIPT.name)
        for problem in problems:
            print(f"    BROKEN: {problem}; run install again from this checkout")
        if not problems and command not in (COMMAND, ON_DEMAND_COMMAND):
            print("    registered by another Python or checkout; install again switches it to this one")
    if any(on_demand(command) for command in commands):
        count = len(list(ENABLED.iterdir())) if ENABLED.is_dir() else 0
        print(f"  enabled conversations (all on-demand workspaces together): {count}, recorded in {ENABLED}")
    rule = agents / "rules" / RULE_NAME
    print(f"{rule}\n  {'present' if rule.exists() else 'absent'}")
    print(f"database: {database_summary()}")
    print(f"A full check that also test-runs the hook: python3 {THIS} doctor {shlex.quote(str(Path(folder).expanduser()))}")


def probe_payload(command):
    """The PreInvocation event a doctor run sends. In on-demand mode the message also switches the brief on, as a user
    would; the switch is recorded in the run's temporary folder, not in the real one."""
    message = ("enable learning brief: " if on_demand(command) else "") + checks.PROBE_MESSAGE
    return json.dumps({"hookEventName": "PreInvocation", "conversationId": "prophesier-doctor", "lastUserInput": message,
                       "invocationNum": 1, "initialNumSteps": 0})


def doctor(folder=None):
    """Check this Python and the state database; with a folder, also the hook and the rule installed there."""
    report = checks.Report()
    checks.check_basics(report)
    if folder is None:
        return report.finish()
    root = Path(folder).expanduser()
    hooks = agents_dir(folder) / "hooks.json"
    report.section(f"Antigravity hook ({hooks})")
    if not root.is_dir():
        report.problem(f"folder does not exist: {root}")
        return report.finish()
    fix = f"python3 {THIS} install {shlex.quote(str(root))}"
    try:
        commands = registered_commands(load(hooks))
    except SystemExit as error:
        report.problem(f"{error}. Repair the file by hand, then run: {fix}")
        commands = None
    if commands is not None:
        checks.check_hooks(report, commands, SCRIPT.name, probe_payload,
                           lambda output: output["injectSteps"][0]["systemMessage"]["systemMessage"],
                           fix + (" --on-demand" if any(on_demand(command) for command in commands) else ""))
    if commands and not any(on_demand(command) for command in commands):
        rule = agents_dir(folder) / "rules" / RULE_NAME
        if not rule.exists():
            report.note(f"no rule file ({rule}): every brief still carries a short usage note, but the write-back "
                        f"instructions are missing. Add it with: {fix}")
        elif rule.read_text(encoding="utf-8") != fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
            report.note(f"{rule} differs from the current template (edited, or written by an older version)")
        else:
            report.ok(f"{rule}: installed and up to date")
    return report.finish()


def main():
    parser = argparse.ArgumentParser(description="Install the learning-brief hook for Antigravity in one workspace",
                                     epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    install_parser = actions.add_parser("install", help="register the hook (and the rule, in always-on mode)")
    install_parser.add_argument("folder")
    install_parser.add_argument("--on-demand", action="store_true",
                                help="inject only in conversations that ask for it, and install no rule file")
    for name, text in (("remove", "unregister the hook and delete the rule"),
                       ("status", "show what is installed in the workspace")):
        actions.add_parser(name, help=text).add_argument("folder")
    actions.add_parser("doctor", help="check Python, SQLite, the database and the workspace's hook (test-runs it); "
                                      "exit code 1 when something needs fixing").add_argument("folder", nargs="?")
    args = parser.parse_args()
    if args.action == "install":
        install(args.folder, args.on_demand)
    elif args.action == "doctor":
        sys.exit(doctor(args.folder))
    else:
        {"remove": remove, "status": status}[args.action](args.folder)


if __name__ == "__main__":
    main()
