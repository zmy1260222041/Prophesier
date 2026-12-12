#!/usr/bin/env python3
"""Claude Code Stop hook: before a turn ends, check two steps of the dialogue-learning rule, and hold the turn once if
one is missing so that the model adds it.

The two checks are the ones in scripts/rule_violations.py, called directly, so this hook and the after-the-fact
statistics always agree on what counts as missing:

- known-line (rule section "State your assumptions"): the brief listed concepts assumed known (they carry letters),
  and the reply of a teaching turn has no assumptions line (`本轮当作已知：…`, or `Assumed known this turn: …`)
- observe-after (rule section "Record what the user showed"): the previous turn asked check questions, the user's
  message looks like an answer, and this turn never ran `learning_state.py observe`

A teaching turn is one that wrote to the learning state (`observe`, `ask` or `graph`). Every other turn, and every
session that does not use the learning state, passes untouched.

When the hook runs, the reply has already been shown to the user. The hook cannot change it; it can only make the model
carry on: add the line at the end, or record the answer. Both belong at the end of a reply anyway, so adding them does
not interrupt what the user has already read.

A turn is held at most once per user message. When the model carries on because it was held and then stops again
(`stop_hook_active` is true), it passes; when the model is woken later (a background task finished) and stops again, a
small record file recognises the message, and it passes too. The record is stop-check.json next to the state database;
$DIALOGUE_LEARNING_STOP_STATE moves it. DIALOGUE_LEARNING_STOP_CHECK=0 switches the hook off.

Any error lets the turn end silently (exit code 0, no output): the hook never stalls a session, and
`python3 scripts/hook.py doctor <folder>` is where a broken installation shows. A doctor run sets
DIALOGUE_LEARNING_STOP_DEBUG=1, which prints the cause of an error to stderr, so that doctor can say why nothing was
held. The hook reads only the session transcript and never the database, so it also runs on a Python built without
sqlite3.

Output, as Claude Code documents it for Stop hooks: {"decision": "block", "reason": "..."}; the reason goes to the
model. The JSON is written with ASCII escapes, so it survives any stdout encoding.
"""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEEP = 200  # how many held messages the record file remembers
# How a brief writes a concept assumed known: "A 当已知：Residual connection（residual）——reason" on a line of its own, or
# "B 当已知 K/V cache per layer" inside the line of prerequisite concepts.
KNOWN_ITEM = re.compile(r"([A-Z]) 当已知[：:\s]\s*([^—；;。\n（(]+)")
CHINESE = ("本轮当作已知：", "；", "。哪个不懂回字母。")
ENGLISH = ("Assumed known this turn: ", "; ", ". Reply with a letter if any is unclear.")


def state_path():
    from dialogue_learning.state import default_db_path
    override = os.environ.get("DIALOGUE_LEARNING_STOP_STATE")
    return Path(override).expanduser() if override else default_db_path().parent / "stop-check.json"


def held_before(path):
    try:
        keys = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return keys if isinstance(keys, list) else []


def remember(path, keys, key):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps((keys + [key])[-KEEP:], ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def known_items(brief):
    """["A <concept>", ...] for the lettered concepts of a brief, each letter once, in brief order."""
    items, seen = [], set()
    for letter, name in KNOWN_ITEM.findall(brief):
        if letter not in seen:
            seen.add(letter)
            items.append(f"{letter} {name.strip()}")
    return items


def known_line(brief, english=False):
    """The assumptions line built from the brief, for the model to copy; placeholders when no letter can be read."""
    head, joiner, tail = ENGLISH if english else CHINESE
    return head + joiner.join(known_items(brief) or ["<letter> <concept>"]) + tail


def missing(transcript, last_message):
    """The checks this turn fails, and the turn itself. ([], None) when the transcript holds no turn."""
    from rule_violations import check_known_line, check_observe_after_questions, turns
    items = turns(transcript)
    if not items:
        return [], None
    turn, previous = items[-1], (items[-2] if len(items) > 1 else None)
    # The end of the reply may not be in the transcript yet: the hook input's last_assistant_message fills it in.
    if last_message.strip() and last_message.strip() not in turn["text"]:
        turn["text"] += last_message + "\n"
    found = []
    for key, judge in (("known-line", check_known_line), ("observe-after", check_observe_after_questions)):
        verdict = judge(turn, previous)
        if verdict is not None and verdict[0]:
            found.append(key)
    return found, turn


def reason(found, turn):
    lines = ["Dialogue-learning check before the turn ends (the Stop hook installed by scripts/hook.py): this turn is "
             "still missing what is listed below. The reply has already been shown to the user, so do not rewrite it; "
             "add what is missing. If an item does not apply (the user's message was not an answer after all, say), "
             "end the turn without explaining. This reminder comes once per user message."]
    if "known-line" in found:
        placeholders = "" if known_items(turn["brief"]) else " (letters and concepts as on the brief's 当已知 lines)"
        lines.append("- State your assumptions: the brief lists concepts assumed known, and the reply has no assumptions "
                     "line yet. End the reply with it, listing only the concepts this turn assumed without explaining "
                     f"them: {known_line(turn['brief'])} (for an English-speaking user: "
                     f"{known_line(turn['brief'], english=True)}){placeholders}")
    if "observe-after" in found:
        lines.append("- Record what the user showed: the previous turn asked check questions, the user's message looks "
                     "like an answer, and `learning_state.py observe` has not run this turn. Record the answer per node, "
                     "with \"round\" set to the round of those questions.")
    return "\n".join(lines)


def main():
    if os.environ.get("DIALOGUE_LEARNING_STOP_CHECK") == "0":
        return 0
    try:
        sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
        raw = sys.stdin.read()
        event = json.loads(raw) if raw.strip() else {}
        if not isinstance(event, dict) or event.get("stop_hook_active"):
            return 0
        transcript = event.get("transcript_path")
        if not isinstance(transcript, str) or not transcript:
            return 0
        last_message = event.get("last_assistant_message")
        found, turn = missing(Path(transcript).expanduser(), last_message if isinstance(last_message, str) else "")
        if not found:
            return 0
        path = state_path()
        key = f"{event.get('session_id') or transcript}|{turn['at'].isoformat()}"
        keys = held_before(path)
        if key in keys:
            return 0
        # Out first, then the record: a reminder that never reached the model must not count as given.
        sys.stdout.write(json.dumps({"decision": "block", "reason": reason(found, turn)}) + "\n")
        sys.stdout.flush()
        remember(path, keys, key)
    except Exception as error:
        if os.environ.get("DIALOGUE_LEARNING_STOP_DEBUG"):
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
