#!/usr/bin/env python3
"""Antigravity hook: before each model invocation, inject the learning-state brief as a system message.

Antigravity reads `.agents/hooks.json` in a workspace (`scripts/antigravity_hook.py install` writes it).
The hook registered there is a PreInvocation hook: it runs before every model call and receives the
user's latest message as `lastUserInput`. One user turn can trigger several model calls (one more per
tool use), so the same message is injected only once.

Two install modes:

- always on: every conversation in the workspace gets the brief; the full usage instructions are
  installed separately as a workspace rule (`.agents/rules/dialogue-learning.md`).
- on demand (command carries `--on-demand`): does nothing by default. When the user says
  "enable learning brief" (or 启用学习清单) in a conversation, that conversation, and only that one,
  gets a brief on every message from then on, until the user says "disable learning brief" (停用学习清单).
  No rule file is installed; the full usage instructions are injected once, along with the first brief.

Output is the format Antigravity documents for PreInvocation hooks:

    {"injectSteps": [{"systemMessage": {"systemMessage": "..."}}]}

Nothing to say, or any error: `{}`. The exit code is always 0 so the user's message is never blocked, which
also means a broken installation is silent; `python3 scripts/antigravity_hook.py doctor <folder>` finds it.
The JSON is written with ASCII escapes, so it survives any stdout encoding, and a brief is logged only after it
has been written out: one that never reached the model must not count as injected.
Unlike the Claude Code hook, every injection here carries a short usage note: an injected system message
exists to give instructions, and the note guarantees that the model knows how to use the brief even when
the workspace rule did not load.

Environment:
    DIALOGUE_LEARNING_BRIEF=0       switch the hook off temporarily
    DIALOGUE_LEARNING_DB=PATH       use another state database
    DIALOGUE_LEARNING_STATE=PATH    where the once-per-message record lives (the on-demand markers
                                    are kept in a sibling folder named antigravity-enabled)
"""

import hashlib
import json
import os
import re
import shlex
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(os.environ.get("DIALOGUE_LEARNING_STATE")
             or Path.home() / ".local/share/dialogue-learning/antigravity-brief-state.json")
# Conversations that switched on-demand mode on: one empty file per conversation. Parallel conversations
# each write their own file, so they never overwrite each other, and the markers never expire.
ENABLED = STATE.parent / "antigravity-enabled"
STATE_TOOL = ROOT / "learning_state.py"
RULE_TEMPLATE = ROOT / "rules" / "antigravity-rule.md"
NOT_A_MESSAGE = ("<", "/")
SAME_MESSAGE_WINDOW = timedelta(minutes=30)
KEEP_CONVERSATIONS = 50
USAGE = (
    "Usage: the block above is what this user's local state store records for each concept; it is more "
    "reliable than your memory of the conversation.\n"
    "- Answer the user's actual question in full. Only the supporting concepts you pass through follow the "
    "tiers: 当已知 = assume it, do not explain; 一句带过 = one plain-language sentence, then move on; "
    "展开 = explain from scratch.\n"
    "- Use the 主题续接 (topic continuation) block only if this message really continues that topic. For "
    "coding, lookups and similar requests answer normally and do not mention pending questions.\n"
    "- End the reply with one line listing the concepts you treated as known: "
    "本轮当作已知：A …；B …。哪个不懂回字母。 "
    f"When the user answers with a letter, run python3 {shlex.quote(str(STATE_TOOL))} feedback A --outcome unclear; "
    "when they say they already know something or that you were too verbose, add --outcome verbose."
)
STARTED = (
    "The user asked to enable the learning brief for this conversation only: from this message on, a brief "
    "is injected before you write each reply. They can say \"disable learning brief\" (or 停用学习清单) to "
    "turn it off. Tell the user in one sentence at the start of your reply that it is now enabled."
)
NOTHING_YET = "This message names no concept with a record, and no topic has been active recently."
STILL_ON = (
    "The learning brief is still enabled in this conversation; nothing in the store matches this message. "
    "For concepts without a record, give a one-sentence plain-language definition and move on; answer the "
    "user's question itself in full."
)
STOPPED = (
    "The user asked to disable the learning brief in this conversation: nothing will be injected from now on, "
    "and the briefs and usage notes injected earlier no longer apply. Tell the user in one sentence that it "
    "is now disabled."
)

# On-demand switch phrases. Only phrases that carry the feature's name count: "enable the project" means
# something else in most folders.
NAME = (r"(?:学习状态清单|学习清单|学习状态驱动讲解|"
        r"learning[-_ ]?brief|learning[-_ ]?harness|dialogue[-_ ]?learning)")
# English verbs must end at a word boundary, so "is the learning brief enabled?" is not a request.
ON = r"启用|开启|激活|enable(?![a-z])|turn on(?![a-z])|switch on(?![a-z])"
OFF = r"停用|关闭|关掉|禁用|disable(?![a-z])|turn off(?![a-z])|switch off(?![a-z])"
# Characters that may sit between the verb and the name: no sentence punctuation, and no other verb.
GAP = rf"(?:(?!{ON}|{OFF})[^。！？!?，,；;：:\n])"
# Only these filler words may sit between a negation and its verb ("don't, in this conversation, enable"
# negates; "别忘了启用" does not).
FILLER = (r"(?:在|这个|这|个|对话|会话|里面|里|中|现在|目前|暂时|先|再|给我|帮我|我|你|马上|立刻|自动|主动|直接|默认|"
          r"每次|都|也|就|把|它|\s)")
# A bare 不 must sit right next to the verb, and is not part of a question like 能不能 or 要不.
NOT = (r"(?:(?:不要|不用|不需要|不想|不打算|不必|无需|没必要|先不|暂不|(?<![特分区类级个识性辨])别|don't|do not)"
       rf"{FILLER}{{0,8}}?|(?<![要用能是可])不)")
SWITCH = re.compile(
    rf"(?P<not1>{NOT})?(?P<verb1>{ON}|{OFF}){GAP}{{0,12}}?{NAME}"
    rf"|{NAME}{GAP}{{0,4}}?(?P<not2>{NOT})?(?P<verb2>{ON}|{OFF})",
    re.IGNORECASE)


def switch_requested(text):
    """True if this message asks to enable the brief for the conversation, False to disable it, None if it says nothing about it. The last mention wins."""
    wanted = None
    for match in SWITCH.finditer(text):
        verb = match["verb1"] or match["verb2"]
        negated = bool(match["not1"] or match["not2"])
        if re.fullmatch(ON, verb, re.IGNORECASE):
            wanted = not negated
        elif not negated:
            wanted = False
    return wanted


def fill(text, scope="this workspace"):
    """Replace the placeholders of a rule template with local values."""
    return text.replace("{{STATE_TOOL}}", shlex.quote(str(STATE_TOOL))).replace("{{SCOPE}}", scope)


def strip_frontmatter(text):
    """The rule template without its leading `---` ... `---` metadata block."""
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            return text[end + 5:]
    return text


def conversation_rules():
    """The full usage injected when on-demand mode is switched on: the rule template body, scoped to this conversation."""
    return fill(strip_frontmatter(RULE_TEMPLATE.read_text(encoding="utf-8")), "this conversation").strip()


def marker_path(conversation):
    name = re.sub(r"[^A-Za-z0-9_-]", "_", conversation)[:100]
    return ENABLED / name if name else None


def already_injected(conversation, digest, now):
    """True if this exact message was already injected in this conversation. State reads and writes are best effort."""
    try:
        state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    except (OSError, ValueError):
        state = {}
    record = state.get(conversation) if isinstance(state, dict) else None
    if isinstance(record, dict) and record.get("digest") == digest:
        try:
            at = datetime.fromisoformat(record["at"])
            if now - at < SAME_MESSAGE_WINDOW:
                return True
        except (KeyError, TypeError, ValueError):
            pass
    if not isinstance(state, dict):
        state = {}
    state[conversation] = {"digest": digest, "at": now.isoformat(timespec="seconds")}
    newest = sorted(state.items(), key=lambda item: item[1].get("at", ""), reverse=True)[:KEEP_CONVERSATIONS]
    try:
        STATE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        STATE.write_text(json.dumps(dict(newest)), encoding="utf-8")
    except (OSError, AttributeError, TypeError):
        pass
    return False


def read_brief(prompt, now):
    """The brief for this message as (text, entry). text is "" when there is nothing to say (or no database);
    entry is what `main` logs once the text has been written out, None when there is nothing to log."""
    import sqlite3  # here, not at the top: a Python built without it must still answer `{}`
    from dialogue_learning import brief
    from dialogue_learning.state import default_db_path

    path = default_db_path()
    if not path.exists():
        return "", None
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        record = brief.generate(db, now, message=prompt)
    return record["text"], ((path, now, record) if record["text"] else None)


def compose(payload, on_demand, now):
    """What to inject before this model call, as (text, entry): text is "" for nothing; entry is the brief to log once
    the text is out (see read_brief)."""
    if payload.get("hookEventName") != "PreInvocation":
        return "", None
    prompt = (payload.get("lastUserInput") or "").strip()
    if not prompt or prompt.startswith(NOT_A_MESSAGE):
        return "", None
    conversation = str(payload.get("conversationId") or "")
    if on_demand:
        marker, wanted = marker_path(conversation), switch_requested(prompt)
        # Not enabled and this message does not ask for it: do nothing, not even a de-duplication record.
        if marker is None or not (wanted or marker.exists()):
            return "", None
    if already_injected(conversation, hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16], now):
        return "", None
    if not on_demand:
        text, entry = read_brief(prompt, now)
        return (f"{text}\n\n{USAGE}", entry) if text else ("", None)
    if wanted is False:
        marker.unlink(missing_ok=True)
        return STOPPED, None
    if wanted:
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker.touch()
        text, entry = read_brief(prompt, now)
        return "\n\n".join([STARTED, conversation_rules(), text or NOTHING_YET]), entry
    text, entry = read_brief(prompt, now)
    return (f"{text}\n\n{USAGE}", entry) if text else (STILL_ON, None)


def main():
    if os.environ.get("DIALOGUE_LEARNING_BRIEF") == "0":
        return 0
    text, entry = "", None
    try:
        sys.path.insert(0, str(ROOT))
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        text, entry = compose(payload, "--on-demand" in sys.argv[1:], datetime.now(timezone.utc).replace(microsecond=0))
    except Exception:
        text, entry = "", None
    output = json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": text}}]}) if text else "{}"
    try:
        sys.stdout.write(output + "\n")
        sys.stdout.flush()
    except Exception:
        return 0
    if entry is not None:
        # Logged only now that the brief is out: one that never reached the model must not count as injected.
        try:
            from dialogue_learning import brief
            brief.log(*entry)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
