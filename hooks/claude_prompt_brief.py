#!/usr/bin/env python3
"""Claude Code UserPromptSubmit hook: hand the learning-state brief to the model before it answers.

When the user submits a message, Claude Code runs this script with a JSON payload on stdin
({"prompt": "...", "cwd": "...", "session_id": "...", ...}). If the brief has anything to say, the script
prints

    {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "..."}}

and Claude Code adds `additionalContext` to the model's context for this turn.

Exit code 2 would BLOCK the user's message, so this script exits 0 under every circumstance: bad input,
a missing database, a missing table, a locked file, any exception. Nothing to say means no output.
That includes a cold start: until the first `graph` write has created the database, the hook is silent.

The brief states facts only. How to use it (and how to write back what the conversation reveals) is in
the workspace rule installed by `scripts/hook.py install <folder> --with-rules`.

Environment:
    DIALOGUE_LEARNING_BRIEF=0     switch the hook off temporarily
    DIALOGUE_LEARNING_DB=PATH     use another state database
"""

import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Not things the user said: slash-command and local-command echoes.
NOT_A_MESSAGE = ("<command-name>", "<local-command", "<bash-", "<user-prompt-submit-hook")


def main():
    if os.environ.get("DIALOGUE_LEARNING_BRIEF") == "0":
        return 0
    try:
        sys.path.insert(0, str(ROOT))
        from dialogue_learning import brief
        from dialogue_learning.state import default_db_path

        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        prompt = ((payload.get("prompt") if isinstance(payload, dict) else None) or "").strip()
        if not prompt or prompt.startswith(NOT_A_MESSAGE):
            return 0
        path = default_db_path()
        if not path.exists():
            return 0
        now = datetime.now(timezone.utc).replace(microsecond=0)
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
            db.row_factory = sqlite3.Row
            record = brief.generate(db, now, message=prompt)
        if record["text"]:
            brief.log(path, now, record)
            print(json.dumps(
                {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                        "additionalContext": record["text"]}}, ensure_ascii=False))
    except Exception:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
