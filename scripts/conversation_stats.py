#!/usr/bin/env python3
"""Measure reply length, waiting time and tool use per turn, from Claude Code session logs.

    python3 scripts/conversation_stats.py ~/.claude/projects/-Users-me-project --all-sessions   # baseline, before installing
    python3 scripts/conversation_stats.py ~/.claude/projects/-Users-me-project                  # after: sessions that used the tool
    python3 scripts/conversation_stats.py <session folder> --since 2026-11-24                   # only turns from that date on

A turn is one user message up to the end of the AI's whole reply. Per turn it measures:

- chars: how much text the AI wrote for the user in this turn
- first text: seconds from the user's message to the AI's first piece of text (an upper bound on time to first token)
- turn duration: seconds from the user's message to the end of the reply
- tools: how many tool calls the AI made in this turn

By default only sessions that used the learning-state tool (the log mentions `learning_state`) are counted, which
is what you want once the hook is installed. Sessions from before the install never mention it, so for a baseline
use `--all-sessions`. Run it once before installing and again from time to time: the harness aims at shorter
replies at an unchanged rate of "I don't get it", and a first paragraph that does not get slower.
`--since` takes an ISO date or timestamp; one without a timezone is read as UTC.

Read-only: it changes nothing, stores no message text, and prints statistics only.
"""

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Entries that look like user messages but are not typed by the user.
META = ("<system-reminder>", "<task-notification>", "<local-command", "<command-name>", "Caveat:", "<bash-",
        "This session is being continued", "[Request interrupted", "<user-prompt-submit-hook>", "<ide_")
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)


def when(entry):
    return datetime.fromisoformat(entry["timestamp"].replace("Z", "+00:00"))


def parse_since(value):
    """--since as a timezone-aware datetime. A bare date or a timestamp without a zone is read as UTC.

    Session timestamps are timezone-aware, and Python refuses to compare aware with naive datetimes, so a
    naive value must be given a zone before it is used.
    """
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def typed_text(entry):
    """What the user typed themselves; tool results, command echoes and compaction summaries give None."""
    if entry.get("type") != "user" or entry.get("isMeta") or entry.get("isCompactSummary"):
        return None
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list) and not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
        text = "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    else:
        return None
    text = REMINDER.sub("", text).strip()
    return text if text and not text.startswith(META) else None


def rounds(path):
    """Every turn in one session file: {"at", "chars", "first_text", "duration", "tools"}."""
    result, current, last_prompt = [], None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if "timestamp" not in entry:
                continue
            prompt = typed_text(entry)
            if prompt is not None:
                # The same message is sometimes logged twice; an identical one in the same minute is not a new turn.
                if current is not None and last_prompt == (entry["timestamp"][:16], prompt):
                    continue
                current = {"at": when(entry), "chars": 0, "first_text": None, "duration": 0.0, "tools": 0}
                result.append(current)
                last_prompt = (entry["timestamp"][:16], prompt)
            elif entry.get("type") == "assistant" and current is not None:
                content = (entry.get("message") or {}).get("content") or []
                text = sum(len(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
                current["chars"] += text
                current["tools"] += sum(1 for b in content if isinstance(b, dict) and b.get("type") == "tool_use")
                elapsed = (when(entry) - current["at"]).total_seconds()
                if text and current["first_text"] is None:
                    current["first_text"] = elapsed
                current["duration"] = max(current["duration"], elapsed)
    return result


def summarize(items):
    if not items:
        return {"rounds": 0}

    def median(key):
        values = [item[key] for item in items if item[key] is not None]
        return round(statistics.median(values), 1) if values else None

    return {"rounds": len(items), "chars_median": median("chars"),
            "chars_mean": round(sum(item["chars"] for item in items) / len(items)),
            "first_text_seconds_median": median("first_text"), "round_seconds_median": median("duration"),
            "tools_per_round_median": median("tools")}


def main():
    parser = argparse.ArgumentParser(description="Measure reply length, waiting time and tool use per turn")
    parser.add_argument("folder", help="Claude Code session folder, e.g. ~/.claude/projects/-Users-me-project")
    parser.add_argument("--since", help="only turns from this date or timestamp on, e.g. 2026-11-24 (no timezone means UTC)")
    parser.add_argument("--all-sessions", action="store_true",
                        help="count every session, not only those that used the learning-state tool (for a baseline before installing)")
    args = parser.parse_args()
    try:
        since = parse_since(args.since) if args.since else None
    except ValueError:
        parser.error(f"--since must be an ISO date or timestamp such as 2026-11-24, not {args.since!r}")
    folder = Path(args.folder).expanduser()
    files = sorted(folder.glob("*.jsonl")) if folder.is_dir() else []
    if not files:
        parser.error(f"no *.jsonl session files in {folder}; Claude Code keeps them in ~/.claude/projects/<project folder>")

    by_week, per_session = defaultdict(list), []
    for file in files:
        try:
            body = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not args.all_sessions and "learning_state" not in body:   # only sessions that used the learning-state tool
            continue
        items = [item for item in rounds(file) if not since or item["at"] >= since]
        if items:
            per_session.append(summarize(items))
            for item in items:
                year, week, _ = item["at"].isocalendar()
                by_week[f"{year}-W{week:02d}"].append(item)
    everything = [item for items in by_week.values() for item in items]
    print(json.dumps({"folder": str(args.folder), "since": args.since, "session_files": len(files),
                      "all_sessions": args.all_sessions, "sessions": len(per_session),
                      "all": summarize(everything),
                      "by_week": {week: summarize(items) for week, items in sorted(by_week.items())}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
