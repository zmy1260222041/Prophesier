#!/usr/bin/env python3
"""Measure how often the model skips the steps of the dialogue-learning rule that a program can judge, from Claude Code
session logs.

    python3 scripts/rule_violations.py                          every session folder under ~/.claude/projects
    python3 scripts/rule_violations.py <session folder> [...]
    python3 scripts/rule_violations.py --since 2026-11-24       only turns from that date on (no timezone means UTC)
    python3 scripts/rule_violations.py --examples 3             the first 3 violating turns per check, to spot misjudgements
    python3 scripts/rule_violations.py --json                   JSON, for other scripts

Each check names the section of the rule it comes from (rules/learning-loop.md; `install --with-rules` puts a copy in
the workspace as .claude/rules/dialogue-learning.md):

- known-line ("State your assumptions"): the brief listed concepts assumed known (they carry letters), and the reply
  of a teaching turn has no assumptions line (`本轮当作已知：…`, or `Assumed known this turn: …`)
- observe-after ("Record what the user showed"): the previous turn asked check questions, the user's message looks
  like an answer, and this turn never ran `observe`

For each check the output counts the turns it applies to and the turns that violate it. observe-after judges from the
wording whether the user was answering, so it can misjudge (a user who changed the subject, say): look at a few
--examples before drawing conclusions.

A turn is one user message up to the end of the AI's whole reply (cut the same way as conversation_stats.py). A
teaching turn is one in which the AI wrote to the learning state (`observe`, `ask` or `graph`). A learning question
that the model treated as an ordinary one, without any tool call, is not recognised.

The end-of-turn check (hooks/claude_stop_check.py) calls these same checks, so the hook and these statistics always
agree on what counts as missing.

Read-only: it changes nothing and stores no message text. --examples prints a short excerpt of each violation to the
terminal and writes nothing.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversation_stats import parse_since, typed_text, when  # noqa: E402

DEFAULT_ROOT = Path.home() / ".claude" / "projects"

# Three ways the learning-state tool gets called: the script path written out; the path kept in a variable
# (T=.../learning_state.py; python3 $T ask ...), options allowed in between; or wrapped in Python
# (subprocess.run(['python3', 'learning_state.py', 'observe', ...]) or run(['ask', ...])). Only tools with a shell
# `command` (Bash and the like) count: code that Edit or Write puts into a file can contain the same words. The Python
# form needs a quoted 'learning_state.py' in the command, so that code *about* the script is not taken for a call.
SUBCOMMANDS = "observe|ask|graph|show|topics|brief"
STATE_CALL = re.compile(r"(?:learning_state\.py|\$\{?\w+\}?)\"?(?:\s+--?[\w-]+(?:[ =][^\s-]\S*)?)*\s+(" + SUBCOMMANDS + r")\b")
QUOTED_CALL = re.compile(r"['\"](" + SUBCOMMANDS + r")['\"]")
STATE_WRITES = {"observe", "ask", "graph"}

BRIEF_MARK = "学习状态清单"
# A concept assumed known carries a letter: "A 当已知：…" on a line of its own, or "B 当已知 …" inside the line of
# prerequisite concepts. Only 当已知 concepts get letters.
BRIEF_LETTER = re.compile(r"(?<![A-Za-z0-9])[A-Z] 当已知")
# The assumptions line, in the rule's Chinese form or in its English form for an English-speaking user.
KNOWN_LINE = re.compile(r"本轮当作已知|assumed known this turn", re.I)

# A heading that introduces check questions, as models write it: "## 检查题", "**Check questions**".
QUESTION_HEADING = re.compile(r"^\s*(?:#{1,4}\s*|\*\*)\s*(?:检查题|check questions?\b)", re.M | re.I)
# The user's message looks like an answer: it carries a question number or a choice, or starts with yes / no /
# "got it" and the like. Only then does observe-after check for an `observe`.
ANSWER_LIKE = re.compile(r"\A\s*(?:第\s*)?\d+\s*(?:题)?\s*[.、:：)）]|\A\s*\d+\s+\S|第\s*\d+\s*题|题\s*\d+"
                         r"|选\s*[A-Da-d](?![A-Za-z])|\A\s*(?:是|否|对|不对|不是|懂了|清楚了|明白了|不懂|没懂|不清楚)"
                         r"|\b(?:question|q)\s*\d+\b|\A\s*(?:yes|no|true|false|got it|i (?:don'?t|do not) get it)\b",
                         re.I)

# The body of a heredoc is data fed to a command, not the command itself (the text of a script it writes, say,
# which may well mention "$T ask").
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2(?=\s|$)", re.S)
# A line that starts with a type other than user, assistant or attachment: request records, titles and other metadata.
METADATA_LINE = re.compile(r'\{"type":\s*"(?!user"|assistant"|attachment")')
QUOTED_SCRIPT = re.compile(r"['\"][^'\"\s]*learning_state\.py['\"]")


def state_calls(command):
    """The learning-state subcommands this shell command runs."""
    if "learning_state" not in command:
        return set()
    calls = set(STATE_CALL.findall(HEREDOC.sub("<<", command)))
    if QUOTED_SCRIPT.search(command):
        calls |= set(QUOTED_CALL.findall(command))
    return calls


# Every check gets a turn and the turn before it, and returns None when it does not apply to the turn, or
# (violated, a short excerpt) when it does.
def check_known_line(turn, _):
    if not turn["teaching"] or not BRIEF_LETTER.search(turn["brief"]):
        return None
    return not KNOWN_LINE.search(turn["text"]), turn["prompt"][:60]


def check_observe_after_questions(turn, previous):
    if previous is None or not (previous["asked"] or QUESTION_HEADING.search(previous["text"])):
        return None
    if not ANSWER_LIKE.search(turn["prompt_raw"]):
        return None
    return not turn["observed"], turn["prompt"][:60]


# (key, the rule section it comes from, what counts as a violation, check)
CHECKS = [
    ("known-line", "State your assumptions",
     "the brief listed lettered 当已知 concepts and the reply of a teaching turn has no assumptions line",
     check_known_line),
    ("observe-after", "Record what the user showed",
     "the previous turn asked check questions, the user's message looks like an answer (a question number, a choice, "
     "or yes / no / got it), and this turn never ran observe",
     check_observe_after_questions),
]


def turns(path):
    """Every turn of one session file, with its text, its learning-state calls and the brief injected for it.

    Only a turn that wrote to the learning state (observe, ask, graph) is a teaching turn. Reading it is not enough: the
    rule tells the model to look first (show, topics), and after looking it may decide the message is not a learning
    question at all.
    """
    result, current, last_prompt = [], None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            # Drop what cannot matter before parsing it: metadata, and tool results (the bulk of a session file).
            if METADATA_LINE.match(line) or ('"tool_result"' in line and '"role":"user"' in line):
                continue
            if '"assistant"' not in line and '"user"' not in line and "hook_additional_context" not in line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if "timestamp" not in entry or entry.get("isSidechain"):
                continue
            attachment = entry.get("attachment") or {}
            if attachment.get("type") == "hook_additional_context":
                # The brief a hook injected is logged after the user's message; it belongs to the current turn.
                content = attachment.get("content") or ""
                content = "\n".join(map(str, content)) if isinstance(content, list) else str(content)
                if current is not None and BRIEF_MARK in content:
                    current["brief"] += content + "\n"
                continue
            prompt = typed_text(entry)
            if prompt is not None:
                # The same message is sometimes logged twice; an identical one in the same minute is not a new turn.
                if current is not None and last_prompt == (entry["timestamp"][:16], prompt):
                    continue
                current = {"at": when(entry), "prompt": prompt.replace("\n", " "), "prompt_raw": prompt,
                           "brief": "", "text": "", "teaching": False, "asked": False, "observed": False}
                result.append(current)
                last_prompt = (entry["timestamp"][:16], prompt)
            elif entry.get("type") == "assistant" and current is not None:
                for block in (entry.get("message") or {}).get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" and block.get("text", "").strip():
                        current["text"] += block["text"] + "\n"
                    elif block.get("type") == "tool_use":
                        payload = block.get("input")
                        if isinstance(payload, dict) and isinstance(payload.get("command"), str):
                            calls = state_calls(payload["command"])
                            current["teaching"] |= bool(calls & STATE_WRITES)
                            current["asked"] |= "ask" in calls
                            current["observed"] |= "observe" in calls
    return result


def session_files(folders):
    return [file for folder in folders for file in sorted(Path(folder).expanduser().glob("*.jsonl"))]


def scan(folders, since=None, examples=0):
    totals = {key: {"applicable": 0, "violations": 0, "by_week": defaultdict(lambda: [0, 0]), "examples": []}
              for key, *_ in CHECKS}
    sessions, seen = 0, set()
    for file in session_files(folders):
        try:
            items = turns(file)
        except OSError:
            continue
        if items:
            sessions += 1
        previous = None
        for turn in items:
            # A forked session logs the turns of its parent again: one moment and one message count once.
            key = (turn["at"].isoformat(), turn["prompt"][:200])
            fresh = key not in seen
            seen.add(key)
            if fresh and (not since or turn["at"] >= since):
                year, week, _ = turn["at"].isocalendar()
                for name, _section, _desc, judge in CHECKS:
                    verdict = judge(turn, previous)
                    if verdict is None:
                        continue
                    violated, snippet = verdict
                    bucket = totals[name]
                    bucket["applicable"] += 1
                    bucket["by_week"][f"{year}-W{week:02d}"][0] += 1
                    if violated:
                        bucket["violations"] += 1
                        bucket["by_week"][f"{year}-W{week:02d}"][1] += 1
                        if len(bucket["examples"]) < examples:
                            bucket["examples"].append({
                                "session": file.stem[:8], "folder": file.parent.name,
                                "at": turn["at"].isoformat(timespec="minutes"), "snippet": (snippet or "")[:100]})
            previous = turn
    return sessions, totals


def report(sessions, totals, as_json):
    rows = []
    for key, section, desc, _ in CHECKS:
        bucket = totals[key]
        n, bad = bucket["applicable"], bucket["violations"]
        rows.append({"check": key, "rule_section": section, "description": desc,
                     "applicable": n, "violations": bad, "rate": round(bad / n, 3) if n else None,
                     "by_week": {week: {"applicable": a, "violations": v}
                                 for week, (a, v) in sorted(bucket["by_week"].items())},
                     "examples": bucket["examples"]})
    if as_json:
        print(json.dumps({"sessions": sessions, "checks": rows}, ensure_ascii=False, indent=2))
        return
    print(f"{sessions} session(s). Violation rate = violating turns / turns the check applies to.\n")
    print(f"{'check':<15}{'applies':>8}{'violated':>10}{'rate':>7}  rule section: what counts as a violation")
    for row in rows:
        rate = f"{row['rate']:.0%}" if row["rate"] is not None else "-"
        print(f"{row['check']:<15}{row['applicable']:>8}{row['violations']:>10}{rate:>7}  "
              f"\"{row['rule_section']}\": {row['description']}")
    if any(row["examples"] for row in rows):
        print("\nViolations (printed here only):")
        for row in rows:
            for item in row["examples"]:
                print(f"  [{row['check']}] {item['folder'][-24:]} {item['session']} {item['at']}  {item['snippet']}")


def main():
    parser = argparse.ArgumentParser(description="Measure how often the model skips the checkable steps of the "
                                                 "dialogue-learning rule, from Claude Code session logs")
    parser.add_argument("folders", nargs="*", help="Claude Code session folders; default: every folder under "
                                                   "~/.claude/projects")
    parser.add_argument("--since", help="only turns from this date or timestamp on, e.g. 2026-11-24 (no timezone means UTC)")
    parser.add_argument("--examples", type=int, default=0, help="list the first N violating turns of each check")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args()
    try:
        since = parse_since(args.since) if args.since else None
    except ValueError:
        parser.error(f"--since must be an ISO date or timestamp such as 2026-11-24, not {args.since!r}")
    if args.folders:
        folders = args.folders
    elif DEFAULT_ROOT.is_dir():
        folders = sorted(str(p) for p in DEFAULT_ROOT.iterdir() if p.is_dir())
    else:
        parser.error(f"{DEFAULT_ROOT} does not exist; name a session folder (Claude Code keeps them in "
                     "~/.claude/projects/<project folder>)")
    if not session_files(folders):
        parser.error(f"no *.jsonl session files in {', '.join(folders) or DEFAULT_ROOT}; Claude Code keeps them in "
                     "~/.claude/projects/<project folder>")
    sessions, totals = scan(folders, since, args.examples)
    report(sessions, totals, args.json)


if __name__ == "__main__":
    sys.exit(main())
