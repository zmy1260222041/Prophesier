#!/usr/bin/env python3
"""Install, remove, inspect or check the two learning hooks for Claude Code in one workspace folder.

    python3 scripts/hook.py install ~/path/to/workspace                 # the hooks only
    python3 scripts/hook.py install ~/path/to/workspace --with-rules    # the hooks + the usage and write-back rule
    python3 scripts/hook.py status  ~/path/to/workspace
    python3 scripts/hook.py doctor  ~/path/to/workspace                 # check everything, test-run both hooks
    python3 scripts/hook.py remove  ~/path/to/workspace
    python3 scripts/hook.py rules                                       # print the rule with local paths filled in

The two hooks are installed and removed together:

- the brief hook (UserPromptSubmit, `hooks/claude_prompt_brief.py`) puts the learning-state brief into the model's
  context before it answers each message;
- the end-of-turn check (Stop, `hooks/claude_stop_check.py`) holds a teaching turn once when it ends without the
  assumptions line, or without an `observe` after the user answered a check question, so that the model adds it.
  To switch off only this one, add "env": {"DIALOGUE_LEARNING_STOP_CHECK": "0"} to the folder's
  `.claude/settings.local.json`: Claude Code passes `env` to the processes it starts, hooks included.

What `install` writes, all inside the workspace folder:

- `.claude/settings.local.json`: registers both hooks, run by the Python that ran `install` (each command holds its
  absolute path). Claude Code keeps this file out of git by default. Settings already in the file are preserved; if
  the file exists and has to change, a `.bak-<timestamp>` copy is left next to it first. A workspace gets exactly one
  registration of each hook: one registered earlier from another checkout or by another Python, and any duplicate, is
  replaced, and one that is already right stays where it is. Running `install` again therefore also repairs a hook
  whose checkout was moved or whose Python was removed, and adds the end-of-turn check to a workspace that was
  installed before it existed.
- with `--with-rules`: `.claude/rules/dialogue-learning.md`, the path-filled rule that tells the model how to use the
  brief and how to write back (see rules/learning-loop.md). Claude Code loads every `.claude/rules/*.md` file by
  itself. `CLAUDE.md` is never touched; an existing, different rule file is backed up before it is replaced.
  `remove` deletes the rule file only if it is still exactly what `install` wrote.

`install` refuses to register hooks that this Python could not run (Python older than 3.9, no sqlite3 module, SQLite
older than 3.24): the brief hook would fail, silently, on every message.

Without the rule file the hook still injects briefs, but nothing tells the model to write back, so a database
that starts empty stays empty. Use `--with-rules`, or put `python3 scripts/hook.py rules` into CLAUDE.md or AGENTS.md.

Claude Code usually picks the hooks up automatically; if it does not, check /hooks in a session started in that
folder, and restart the session if they are missing.

Neither hook says anything when it fails: the brief hook never blocks a message, and the end-of-turn check lets the
turn end. A broken installation therefore does not show in the chat. `doctor` shows it: it checks this Python, the
state database and every registered hook, runs the brief hook once against a throw-away database and the end-of-turn
check once against a made-up transcript, the way Claude Code would, and prints a fix for every problem (exit code 1
when there is one). Without a folder it checks only Python and the database.

The `|| true` at the end of each hook command is essential: if the script or the interpreter is missing the shell
reports exit code 2 or 127, and exit code 2 would block the user's message (on the Stop hook, it would hand the
error text to the model as a reason to carry on).
"""

import argparse
import json
import shlex
import shutil
import sys
from collections import namedtuple
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Both load sqlite3 only when they need it, so this script still runs, and explains, on a Python built without it.
from dialogue_learning import doctor as checks  # noqa: E402
from dialogue_learning.state import database_summary  # noqa: E402

# repeated: what `status` says happens when the hook is registered n times
Hook = namedtuple("Hook", "event script timeout name repeated")
BRIEF = Hook("UserPromptSubmit", ROOT / "hooks" / "claude_prompt_brief.py", 5, "brief hook",
             "every message gets {n} briefs")
STOP = Hook("Stop", ROOT / "hooks" / "claude_stop_check.py", 10, "end-of-turn check",
            "every turn is checked {n} times")
HOOKS = (BRIEF, STOP)
STATE_TOOL = ROOT / "learning_state.py"
RULE_TEMPLATE = ROOT / "rules" / "claude-md-snippet.md"
FULL_RULE = ROOT / "rules" / "learning-loop.md"
RULE_NAME = "dialogue-learning.md"
THIS = shlex.quote(str(Path(__file__).resolve()))


def command_for(hook):
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(hook.script))} || true"


def fill(text):
    """Replace the placeholders of a rule template with local values."""
    return text.replace("{{STATE_TOOL}}", shlex.quote(str(STATE_TOOL)))


def settings_path(folder):
    return Path(folder).expanduser() / ".claude" / "settings.local.json"


def rule_path(folder):
    return Path(folder).expanduser() / ".claude" / "rules" / RULE_NAME


def load(path):
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise SystemExit(f"{path} is not valid JSON ({error}); left untouched")
    if not isinstance(data, dict):
        raise SystemExit(f"{path} is not a JSON object; left untouched")
    if not isinstance(data.get("hooks", {}), dict):
        raise SystemExit(f"{path}: its \"hooks\" entry is not a JSON object; left untouched")
    return data


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def backup(path):
    copy = path.with_name(f"{path.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copy2(path, copy)
    print(f"previous file backed up: {copy}")


def hook_groups(data, event):
    groups = data.get("hooks", {}).get(event, [])
    return groups if isinstance(groups, list) else []


def is_ours(handler, hook):
    """True for a registered handler that runs this hook's script, from any checkout and with any Python.

    Recognised by the script's name, not by the whole command: the command holds absolute paths, which change when
    the checkout moves or another Python runs `install`, and a stale entry must still be found, reported and replaced.
    """
    return isinstance(handler, dict) and checks.runs_script(handler.get("command"), hook.script.name)


def commands_of(data, hook):
    """The command of every registered handler of this hook, in file order (normally exactly one)."""
    return [handler["command"] for group in hook_groups(data, hook.event) if isinstance(group, dict)
            for handler in group.get("hooks", []) if is_ours(handler, hook)]


def without(data, hook):
    """The settings with every handler of this hook taken out. Other handlers stay where they are; a group that held only
    this hook is dropped, and so is an event list or a hooks table that ends up empty."""
    groups = []
    for group in hook_groups(data, hook.event):
        handlers = group.get("hooks") if isinstance(group, dict) else None
        if not isinstance(handlers, list) or not any(is_ours(handler, hook) for handler in handlers):
            groups.append(group)
            continue
        kept = [handler for handler in handlers if not is_ours(handler, hook)]
        if kept:
            groups.append(dict(group, hooks=kept))
    result = dict(data)
    hooks = dict(result.get("hooks", {}))
    if groups:
        hooks[hook.event] = groups
    else:
        hooks.pop(hook.event, None)
    if hooks:
        result["hooks"] = hooks
    else:
        result.pop("hooks", None)
    return result


def install(folder, with_rules=False):
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise SystemExit(f"folder does not exist: {folder}")
    problems = checks.environment_problems()
    if problems:
        raise SystemExit("\n".join(problems) + "\nNothing was installed: the hooks would run with this Python "
                         f"({sys.executable}) and fail, silently, on every message. Run install again with a Python "
                         "that has these fixed.")
    path = settings_path(folder)
    data = load(path)
    changed = [hook for hook in HOOKS if commands_of(data, hook) != [command_for(hook)]]
    if not changed:
        print(f"hooks already installed: {path}")
    else:
        if path.exists():
            backup(path)
        earlier = [(hook, command) for hook in changed for command in commands_of(data, hook)]
        for hook in changed:
            data = without(data, hook)
            data.setdefault("hooks", {}).setdefault(hook.event, []).append(
                {"hooks": [{"type": "command", "command": command_for(hook), "timeout": hook.timeout}]})
        save(path, data)
        for hook, command in earlier:
            print(f"replaced an earlier {hook.name}: {command}")
        print(f"hooks installed: {path} ({', '.join(hook.name for hook in changed)})")
    print("To switch off only the end-of-turn check, add \"env\": {\"DIALOGUE_LEARNING_STOP_CHECK\": \"0\"} to that file.")

    if with_rules:
        text = fill(RULE_TEMPLATE.read_text(encoding="utf-8"))
        rule = rule_path(folder)
        if rule.exists() and rule.read_text(encoding="utf-8") == text:
            print(f"rule already installed: {rule}")
        else:
            if rule.exists():
                backup(rule)
            rule.parent.mkdir(parents=True, exist_ok=True)
            rule.write_text(text, encoding="utf-8")
            print(f"rule installed: {rule}")
        print("Claude Code loads .claude/rules/*.md by itself; CLAUDE.md was not touched.")
        print("Note: the rule file contains absolute paths from this machine. settings.local.json is git-ignored by Claude\n"
              "Code, the rule file is not: do not commit .claude/rules/dialogue-learning.md to a public repository.")
        print("Claude Code asks before it runs each learning_state.py command. To allow them without a prompt, add an allow\n"
              f"rule such as \"Bash(python3 {STATE_TOOL}:*)\" to permissions.allow in .claude/settings.local.json\n"
              "(check the permission syntax of your Claude Code version).")
    else:
        print("rule NOT installed: without it nothing tells the model to write back, so an empty database stays empty.\n"
              "  Re-run with --with-rules, or add the output of `python3 scripts/hook.py rules` to CLAUDE.md or AGENTS.md.")
    print("If Claude Code is already running in that folder, open /hooks in the session to confirm the hooks are listed,\n"
          "and restart the session if they are not.")
    print("The hook is silent until the database has concepts: the first `graph` write (done by the model, following the\n"
          f"rule) creates it. After that, `python3 {shlex.quote(str(STATE_TOOL))} measure` shows whether briefs are being injected.")
    print(f"To check the installation at any time, test run included: python3 {THIS} doctor {shlex.quote(str(root))}")


def remove(folder):
    path = settings_path(folder)
    data = load(path)
    counts = [(hook, len(commands_of(data, hook))) for hook in HOOKS]
    removed = False
    if not any(count for _, count in counts):
        print(f"hooks were not installed: {path}")
    else:
        for hook in HOOKS:
            data = without(data, hook)
        if data:
            save(path, data)
        else:
            path.unlink()
        removed = True
        detail = ", ".join(hook.name + (f": {count} registrations" if count > 1 else "")
                           for hook, count in counts if count)
        print(f"hooks removed: {path} ({detail})")

    rule = rule_path(folder)
    if rule.exists():
        if rule.read_text(encoding="utf-8") == fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
            rule.unlink()
            removed = True
            print(f"rule removed: {rule}")
        else:
            print(f"rule left in place (it differs from what install wrote; delete it yourself if you want it gone): {rule}")
    if removed:
        for directory in (rule.parent, path.parent):
            try:
                directory.rmdir()  # only empty folders; anything else in there is somebody else's
            except OSError:
                pass


def status(folder):
    path = settings_path(folder)
    data = load(path)
    print(path)
    for hook in HOOKS:
        commands = commands_of(data, hook)
        if not commands:
            state = "not installed"
        elif len(commands) == 1:
            state = "installed"
        else:
            state = (f"installed {len(commands)} times, so {hook.repeated.format(n=len(commands))} "
                     "(install again keeps one)")
        print(f"  {hook.name}: {state}")
        for command in commands:
            print(f"    command: {command}")
            problems = checks.command_problems(command, hook.script.name)
            for problem in problems:
                print(f"      BROKEN: {problem}; run install again from this checkout")
            if not problems and command != command_for(hook):
                print("      registered by another Python or checkout; install again switches it to this one")
    rule = rule_path(folder)
    if not rule.exists():
        state = "not installed (install --with-rules)"
    elif rule.read_text(encoding="utf-8") == fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
        state = "installed, up to date"
    else:
        state = "present but different from the current template (edited, or from an older version)"
    print(f"{rule}\n  rule: {state}")
    print(f"database: {database_summary()}")
    print(f"A full check that also test-runs the hooks: python3 {THIS} doctor "
          f"{shlex.quote(str(Path(folder).expanduser()))}")


def doctor(folder=None):
    """Check this Python and the state database; with a folder, also both hooks (each test-run once) and the rule
    installed there."""
    report = checks.Report()
    checks.check_basics(report)
    if folder is None:
        return report.finish()
    root = Path(folder).expanduser()
    path = settings_path(folder)
    report.section(f"Claude Code brief hook ({path})")
    if not root.is_dir():
        report.problem(f"folder does not exist: {root}")
        return report.finish()
    fix = f"python3 {THIS} install {shlex.quote(str(root))}"
    try:
        data = load(path)
    except SystemExit as error:
        report.problem(f"{error}. Repair the file by hand, then run: {fix}")
        data = None
    if data is not None:
        payload = json.dumps({"prompt": checks.PROBE_MESSAGE, "hook_event_name": "UserPromptSubmit", "cwd": str(root),
                              "session_id": "prophesier-doctor"})
        checks.check_hooks(report, commands_of(data, BRIEF), BRIEF.script.name, lambda command: payload,
                           lambda output: output["hookSpecificOutput"]["additionalContext"], fix)
    rule = rule_path(folder)
    if not rule.exists():
        report.note(f"no rule file ({rule}): unless CLAUDE.md or AGENTS.md carries the rule, nothing tells the model to "
                    f"write back, and an empty database stays empty. Add it with: {fix} --with-rules")
    elif rule.read_text(encoding="utf-8") != fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
        report.note(f"{rule} differs from the current template (edited, or written by an older version)")
    else:
        report.ok(f"{rule}: installed and up to date")
    if data is not None:
        report.section("Claude Code end-of-turn check (Stop hook)")
        checks.check_stop_hooks(report, commands_of(data, STOP), STOP.script.name, root, fix)
    return report.finish()


def print_rules():
    sys.stdout.write(fill(FULL_RULE.read_text(encoding="utf-8")))


def main():
    parser = argparse.ArgumentParser(description="Install the two learning hooks for Claude Code in one workspace folder",
                                     epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    install_parser = actions.add_parser("install", help="register both hooks in the folder's .claude/settings.local.json")
    install_parser.add_argument("folder")
    install_parser.add_argument("--with-rules", action="store_true",
                                help="also write .claude/rules/dialogue-learning.md (usage + write-back rule)")
    for name, text in (("remove", "unregister both hooks (and the rule file, if unedited)"),
                       ("status", "show what is installed in the folder")):
        actions.add_parser(name, help=text).add_argument("folder")
    actions.add_parser("doctor", help="check Python, SQLite, the database and the folder's hooks (test-runs them); "
                                      "exit code 1 when something needs fixing").add_argument("folder", nargs="?")
    actions.add_parser("rules", help="print the host-agnostic rule with the local tool path filled in")
    args = parser.parse_args()
    if args.action == "install":
        install(args.folder, args.with_rules)
    elif args.action == "remove":
        remove(args.folder)
    elif args.action == "status":
        status(args.folder)
    elif args.action == "doctor":
        sys.exit(doctor(args.folder))
    else:
        print_rules()


if __name__ == "__main__":
    main()
