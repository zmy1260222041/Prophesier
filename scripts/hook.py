#!/usr/bin/env python3
"""Install, remove or inspect the learning-brief hook for Claude Code in one workspace folder.

    python3 scripts/hook.py install ~/path/to/workspace                 # the hook only
    python3 scripts/hook.py install ~/path/to/workspace --with-rules    # the hook + the usage and write-back rule
    python3 scripts/hook.py status  ~/path/to/workspace
    python3 scripts/hook.py remove  ~/path/to/workspace
    python3 scripts/hook.py rules                                       # print the rule with local paths filled in

What `install` writes, all inside the workspace folder:

- `.claude/settings.local.json`: registers `hooks/claude_prompt_brief.py` as a UserPromptSubmit hook. Claude
  Code keeps this file out of git by default. Settings already in the file are preserved; if the file exists and
  has to change, a `.bak-<timestamp>` copy is left next to it first.
- with `--with-rules`: `.claude/rules/dialogue-learning.md`, the path-filled rule that tells the model how to use
  the brief and how to write back (see rules/learning-loop.md). Claude Code loads every `.claude/rules/*.md` file by
  itself. `CLAUDE.md` is never touched; an existing, different rule file is backed up before it is replaced.
  `remove` deletes the rule file only if it is still exactly what `install` wrote.

Without the rule file the hook still injects briefs, but nothing tells the model to write back, so a database
that starts empty stays empty. Use `--with-rules`, or put `python3 scripts/hook.py rules` into CLAUDE.md or AGENTS.md.

Claude Code usually picks the hook up automatically; if it does not, check /hooks in a session started in that
folder, and restart the session if it is missing.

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

from dialogue_learning.state import database_summary  # noqa: E402

SCRIPT = ROOT / "hooks" / "claude_prompt_brief.py"
COMMAND = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT))} || true"
STATE_TOOL = ROOT / "learning_state.py"
RULE_TEMPLATE = ROOT / "rules" / "claude-md-snippet.md"
FULL_RULE = ROOT / "rules" / "learning-loop.md"
RULE_NAME = "dialogue-learning.md"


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
    return data


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def backup(path):
    copy = path.with_name(f"{path.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copy2(path, copy)
    print(f"previous file backed up: {copy}")


def hook_groups(data):
    return data.get("hooks", {}).get("UserPromptSubmit", [])


def is_ours(group):
    return any(hook.get("command") == COMMAND for hook in group.get("hooks", []))


def install(folder, with_rules=False):
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise SystemExit(f"folder does not exist: {folder}")
    path = settings_path(folder)
    data = load(path)
    if any(is_ours(group) for group in hook_groups(data)):
        print(f"hook already installed: {path}")
    else:
        if path.exists():
            backup(path)
        data.setdefault("hooks", {}).setdefault("UserPromptSubmit", []).append(
            {"hooks": [{"type": "command", "command": COMMAND, "timeout": 5}]})
        save(path, data)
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


def remove(folder):
    path = settings_path(folder)
    data = load(path)
    removed = False
    groups = [group for group in hook_groups(data) if not is_ours(group)]
    if len(groups) == len(hook_groups(data)):
        print(f"hook was not installed: {path}")
    else:
        if groups:
            data["hooks"]["UserPromptSubmit"] = groups
        else:
            data.get("hooks", {}).pop("UserPromptSubmit", None)
            if not data.get("hooks"):
                data.pop("hooks", None)
        if data:
            save(path, data)
        else:
            path.unlink()
        removed = True
        print(f"hook removed: {path}")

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
    installed = any(is_ours(group) for group in hook_groups(load(path)))
    print(f"{path}\n  hook: {'installed' if installed else 'not installed'}")
    if installed:
        print(f"  command: {COMMAND}")
        print(f"  script: {'present' if SCRIPT.exists() else 'MISSING (moved or deleted this checkout?)'}")
    rule = rule_path(folder)
    if not rule.exists():
        state = "not installed (install --with-rules)"
    elif rule.read_text(encoding="utf-8") == fill(RULE_TEMPLATE.read_text(encoding="utf-8")):
        state = "installed, up to date"
    else:
        state = "present but different from the current template (edited, or from an older version)"
    print(f"{rule}\n  rule: {state}")
    print(f"database: {database_summary()}")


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
    actions.add_parser("rules", help="print the host-agnostic rule with the local tool path filled in")
    args = parser.parse_args()
    if args.action == "install":
        install(args.folder, args.with_rules)
    elif args.action == "remove":
        remove(args.folder)
    elif args.action == "status":
        status(args.folder)
    else:
        print_rules()


if __name__ == "__main__":
    main()
