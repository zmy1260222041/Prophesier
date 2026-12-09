#!/usr/bin/env python3
"""Install, remove, inspect or check the learning-brief hook for Claude Code in one workspace folder.

    python3 scripts/hook.py install ~/path/to/workspace                 # the hook only
    python3 scripts/hook.py install ~/path/to/workspace --with-rules    # the hook + the usage and write-back rule
    python3 scripts/hook.py status  ~/path/to/workspace
    python3 scripts/hook.py doctor  ~/path/to/workspace                 # check everything, test-run the hook
    python3 scripts/hook.py remove  ~/path/to/workspace
    python3 scripts/hook.py rules                                       # print the rule with local paths filled in

What `install` writes, all inside the workspace folder:

- `.claude/settings.local.json`: registers `hooks/claude_prompt_brief.py` as a UserPromptSubmit hook, run by the
  Python that ran `install` (the command holds its absolute path). Claude Code keeps this file out of git by default.
  Settings already in the file are preserved; if the file exists and has to change, a `.bak-<timestamp>` copy is left
  next to it first. A workspace gets exactly one brief hook: one registered earlier from another checkout or by
  another Python, and any duplicate, is replaced. Running `install` again therefore also repairs a hook whose checkout
  was moved or whose Python was removed.
- with `--with-rules`: `.claude/rules/dialogue-learning.md`, the path-filled rule that tells the model how to use the
  brief and how to write back (see rules/learning-loop.md). Claude Code loads every `.claude/rules/*.md` file by
  itself. `CLAUDE.md` is never touched; an existing, different rule file is backed up before it is replaced.
  `remove` deletes the rule file only if it is still exactly what `install` wrote.

`install` refuses to register a hook that this Python could not run (Python older than 3.9, no sqlite3 module, SQLite
older than 3.24): it would fail, silently, on every message.

Without the rule file the hook still injects briefs, but nothing tells the model to write back, so a database
that starts empty stays empty. Use `--with-rules`, or put `python3 scripts/hook.py rules` into CLAUDE.md or AGENTS.md.

Claude Code usually picks the hook up automatically; if it does not, check /hooks in a session started in that
folder, and restart the session if it is missing.

The hook never blocks a message and says nothing when it fails, so a broken installation does not show in the chat.
`doctor` shows it: it checks this Python, the state database and every registered brief hook, runs each hook once
against a throw-away database the way Claude Code would, and prints a fix for every problem (exit code 1 when there
is one). Without a folder it checks only Python and the database.

The `|| true` at the end of the hook command is essential: if the script or the interpreter is missing the shell
reports exit code 2 or 127, and exit code 2 would block the user's message.
"""

import argparse
import json
import shlex
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Both load sqlite3 only when they need it, so this script still runs, and explains, on a Python built without it.
from dialogue_learning import doctor as checks  # noqa: E402
from dialogue_learning.state import database_summary  # noqa: E402

SCRIPT = ROOT / "hooks" / "claude_prompt_brief.py"
COMMAND = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT))} || true"
STATE_TOOL = ROOT / "learning_state.py"
RULE_TEMPLATE = ROOT / "rules" / "claude-md-snippet.md"
FULL_RULE = ROOT / "rules" / "learning-loop.md"
RULE_NAME = "dialogue-learning.md"
THIS = shlex.quote(str(Path(__file__).resolve()))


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


def hook_groups(data):
    groups = data.get("hooks", {}).get("UserPromptSubmit", [])
    return groups if isinstance(groups, list) else []


def is_brief_hook(handler):
    """True for a registered handler that runs the brief hook script, from any checkout and with any Python.

    Recognised by the script's name, not by the whole command: the command holds absolute paths, which change when
    the checkout moves or another Python runs `install`, and a stale entry must still be found, reported and replaced.
    """
    return isinstance(handler, dict) and checks.runs_script(handler.get("command"), SCRIPT.name)


def brief_commands(data):
    """The command of every registered brief-hook handler, in file order (normally exactly one)."""
    return [handler["command"] for group in hook_groups(data) if isinstance(group, dict)
            for handler in group.get("hooks", []) if is_brief_hook(handler)]


def without_brief_hooks(data):
    """The settings with every brief-hook handler taken out. Other handlers stay where they are; a group that held only
    brief hooks is dropped, and so is a UserPromptSubmit list or a hooks table that ends up empty."""
    groups = []
    for group in hook_groups(data):
        handlers = group.get("hooks") if isinstance(group, dict) else None
        if not isinstance(handlers, list) or not any(is_brief_hook(handler) for handler in handlers):
            groups.append(group)
            continue
        kept = [handler for handler in handlers if not is_brief_hook(handler)]
        if kept:
            groups.append(dict(group, hooks=kept))
    result = dict(data)
    hooks = dict(result.get("hooks", {}))
    if groups:
        hooks["UserPromptSubmit"] = groups
    else:
        hooks.pop("UserPromptSubmit", None)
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
        raise SystemExit("\n".join(problems) + "\nNothing was installed: the hook would run with this Python "
                         f"({sys.executable}) and fail, silently, on every message. Run install again with a Python "
                         "that has these fixed.")
    path = settings_path(folder)
    data = load(path)
    earlier = brief_commands(data)
    if earlier == [COMMAND]:
        print(f"hook already installed: {path}")
    else:
        if path.exists():
            backup(path)
        data = without_brief_hooks(data)
        data.setdefault("hooks", {}).setdefault("UserPromptSubmit", []).append(
            {"hooks": [{"type": "command", "command": COMMAND, "timeout": 5}]})
        save(path, data)
        for command in earlier:
            print(f"replaced an earlier brief hook: {command}")
        print(f"hook installed: {path}")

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
    print("If Claude Code is already running in that folder, open /hooks in the session to confirm the hook is listed, and\n"
          "restart the session if it is not.")
    print("The hook is silent until the database has concepts: the first `graph` write (done by the model, following the\n"
          f"rule) creates it. After that, `python3 {shlex.quote(str(STATE_TOOL))} measure` shows whether briefs are being injected.")
    print(f"To check the installation at any time, test run included: python3 {THIS} doctor {shlex.quote(str(root))}")


def remove(folder):
    path = settings_path(folder)
    data = load(path)
    commands = brief_commands(data)
    removed = False
    if not commands:
        print(f"hook was not installed: {path}")
    else:
        data = without_brief_hooks(data)
        if data:
            save(path, data)
        else:
            path.unlink()
        removed = True
        print(f"hook removed: {path}" + (f" ({len(commands)} registrations)" if len(commands) > 1 else ""))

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
    commands = brief_commands(load(path))
    print(path)
    if not commands:
        print("  hook: not installed")
    elif len(commands) == 1:
        print("  hook: installed")
    else:
        print(f"  hook: installed {len(commands)} times, so every message gets {len(commands)} briefs "
              "(install again keeps one)")
    for command in commands:
        print(f"  command: {command}")
        problems = checks.command_problems(command, SCRIPT.name)
        for problem in problems:
            print(f"    BROKEN: {problem}; run install again from this checkout")
        if not problems and command != COMMAND:
            print("    registered by another Python or checkout; install again switches it to this one")
    rule = rule_path(folder)
    if not rule.exists():
        state = "not installed (install --with-rules)"
    elif rule.read_text(encoding="utf-8") == fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
        state = "installed, up to date"
    else:
        state = "present but different from the current template (edited, or from an older version)"
    print(f"{rule}\n  rule: {state}")
    print(f"database: {database_summary()}")
    print(f"A full check that also test-runs the hook: python3 {THIS} doctor {shlex.quote(str(Path(folder).expanduser()))}")


def doctor(folder=None):
    """Check this Python and the state database; with a folder, also the hook and the rule installed there."""
    report = checks.Report()
    checks.check_basics(report)
    if folder is None:
        return report.finish()
    root = Path(folder).expanduser()
    path = settings_path(folder)
    report.section(f"Claude Code hook ({path})")
    if not root.is_dir():
        report.problem(f"folder does not exist: {root}")
        return report.finish()
    fix = f"python3 {THIS} install {shlex.quote(str(root))}"
    try:
        commands = brief_commands(load(path))
    except SystemExit as error:
        report.problem(f"{error}. Repair the file by hand, then run: {fix}")
        commands = None
    if commands is not None:
        payload = json.dumps({"prompt": checks.PROBE_MESSAGE, "hook_event_name": "UserPromptSubmit", "cwd": str(root),
                              "session_id": "prophesier-doctor"})
        checks.check_hooks(report, commands, SCRIPT.name, lambda command: payload,
                           lambda output: output["hookSpecificOutput"]["additionalContext"], fix)
    rule = rule_path(folder)
    if not rule.exists():
        report.note(f"no rule file ({rule}): unless CLAUDE.md or AGENTS.md carries the rule, nothing tells the model to "
                    f"write back, and an empty database stays empty. Add it with: {fix} --with-rules")
    elif rule.read_text(encoding="utf-8") != fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
        report.note(f"{rule} differs from the current template (edited, or written by an older version)")
    else:
        report.ok(f"{rule}: installed and up to date")
    return report.finish()


def print_rules():
    sys.stdout.write(fill(FULL_RULE.read_text(encoding="utf-8")))


def main():
    parser = argparse.ArgumentParser(description="Install the learning-brief hook for Claude Code in one workspace folder",
                                     epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    install_parser = actions.add_parser("install", help="register the hook in the folder's .claude/settings.local.json")
    install_parser.add_argument("folder")
    install_parser.add_argument("--with-rules", action="store_true",
                                help="also write .claude/rules/dialogue-learning.md (usage + write-back rule)")
    for name, text in (("remove", "unregister the hook (and the rule file, if unedited)"),
                       ("status", "show what is installed in the folder")):
        actions.add_parser(name, help=text).add_argument("folder")
    actions.add_parser("doctor", help="check Python, SQLite, the database and the folder's hook (test-runs it); "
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
