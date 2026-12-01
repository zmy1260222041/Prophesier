#!/usr/bin/env python3
"""Install, remove or inspect the learning-brief hook for Antigravity in one workspace.

    python3 scripts/antigravity_hook.py install ~/path/to/workspace                # always on
    python3 scripts/antigravity_hook.py install ~/path/to/workspace --on-demand    # per conversation
    python3 scripts/antigravity_hook.py status  ~/path/to/workspace
    python3 scripts/antigravity_hook.py remove  ~/path/to/workspace

Antigravity loads the `.agents/` folder at the root of every workspace by itself, so everything installed here
applies to that workspace only:

- `.agents/hooks.json`: registers the PreInvocation hook (`hooks/antigravity_brief.py` runs before every model
  call). Other hooks already in the file are preserved; if the file exists and has to change, a `.bak-<timestamp>`
  copy is left next to it first.
- `.agents/rules/dialogue-learning.md`: the rule that tells the model how to use the brief and how to write back
  (template: rules/antigravity-rule.md, with the local tool path filled in).

Always on (default): every conversation in the workspace gets the brief, and the rule file is installed.
On demand (`--on-demand`): no rule file (it would be loaded by every conversation). A conversation in which the
user says "enable learning brief" (or 启用学习清单) gets a brief from that message on, together with the full
usage text once; "disable learning brief" (or 停用学习清单) switches it off again. Re-running `install` with or
without the flag switches between the two modes.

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

from antigravity_brief import ENABLED, RULE_TEMPLATE, fill  # noqa: E402
from dialogue_learning.state import database_summary  # noqa: E402

SCRIPT = ROOT / "hooks" / "antigravity_brief.py"
COMMAND = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT))} || true"
ON_DEMAND_COMMAND = f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT))} --on-demand || true"
HOOK_NAME = "dialogue-learning"
RULE_NAME = "dialogue-learning.md"
PATHS_NOTE = ("Note: the files above contain absolute paths from this machine (your home folder, the Python interpreter).\n"
              "Do not commit .agents/ to a public repository; add it to .gitignore instead.")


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


def installed_command(data):
    """Which hook command is installed (always-on or on-demand); None if neither."""
    hook = data.get(HOOK_NAME) or {}
    commands = [item.get("command") for item in hook.get("PreInvocation", [])]
    return next((command for command in (COMMAND, ON_DEMAND_COMMAND) if command in commands), None)


def install(folder, on_demand=False):
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise SystemExit(f"folder does not exist: {folder}")
    agents = agents_dir(folder)

    hooks = agents / "hooks.json"
    data = load(hooks)
    if not isinstance(data, dict):
        raise SystemExit(f"{hooks} is not a JSON object; left untouched")
    command = ON_DEMAND_COMMAND if on_demand else COMMAND
    if installed_command(data) != command:
        backup(hooks)
        data[HOOK_NAME] = {"PreInvocation": [{"type": "command", "command": command, "timeout": 10}]}
        save(hooks, data)
    print(f"hook: {hooks}")

    rule = agents / "rules" / RULE_NAME
    if on_demand:
        if rule.exists():
            backup(rule)
            rule.unlink()
            print(f"removed the always-on rule: {rule}")
        print("on demand: in a conversation of this workspace, say \"enable learning brief\" (or 启用学习清单); that\n"
              "conversation gets a brief on every message from then on. Say \"disable learning brief\" to stop.\n"
              "Other conversations are not affected.")
        print(PATHS_NOTE)
        print(f"database: {database_summary()}")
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
    command = installed_command(load(agents / "hooks.json"))
    mode = {COMMAND: "installed (always on)",
            ON_DEMAND_COMMAND: "installed (on demand: only conversations that said \"enable learning brief\")"}
    print(f"{agents / 'hooks.json'}\n  {mode.get(command, 'not installed')}")
    if command:
        print(f"  command: {command}")
        print(f"  script: {'present' if SCRIPT.exists() else 'MISSING (moved or deleted this checkout?)'}")
    if command == ON_DEMAND_COMMAND:
        count = len(list(ENABLED.iterdir())) if ENABLED.is_dir() else 0
        print(f"  enabled conversations (all on-demand workspaces together): {count}, recorded in {ENABLED}")
    rule = agents / "rules" / RULE_NAME
    print(f"{rule}\n  {'present' if rule.exists() else 'absent'}")
    print(f"database: {database_summary()}")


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
    args = parser.parse_args()
    if args.action == "install":
        install(args.folder, args.on_demand)
    else:
        {"remove": remove, "status": status}[args.action](args.folder)


if __name__ == "__main__":
    main()
