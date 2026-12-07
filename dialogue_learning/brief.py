"""The pre-answer brief: what the model is told about this user's concepts before it writes.

A hook calls `generate` before the model starts writing: retrieve the concepts named in the message,
tier them, and render at most 15 declarative lines. The brief states facts only, never instructions:
how to use it lives in the rules (rules/learning-loop.md), and imperative text in injected context can
also trip a model's prompt-injection defences.

Three parts:

- Topic continuation: a topic updated within the last few hours, with its pending check questions and
  the state of its nodes. It does not depend on the message naming a concept, because replies to a
  check question or a bare "continue" contain no concept names.
- Concepts named in the message, one line each. Concepts tiered 当已知 get a letter (A, B, ...); the
  "assumed known this turn" line at the end of the reply and `feedback A` use the same letters.
- Prerequisites: the one-hop prerequisites of those concepts that already have a record, with their tier.

When there is nothing to say (no concept hit and no topic in progress) `text` is the empty string and
the hook injects nothing. Every non-empty brief is logged in the `briefs` table (matched aliases and
tier decisions, never the message text); hit rate, over-explanation and missed explanations are
computed from that log.

The rendered text is Chinese on purpose: the tier names are literal tokens that the rules refer to.
"""

import json
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

from learning_mastery import estimate_mastery

from . import belief
from . import concepts as concept_layer
from .state import evidence_by_node, get_topic, open_round, recently_updated_topic, timestamp

HEADER = "学习状态清单（learning_state.py brief）"
LETTERS = "ABCDEFGHIJKL"
MAX_LINES = 15
MAX_HITS = 8
MAX_LABELS = 6
MAX_TEXT = 2500
PARAMS_VERSION = "thin-1"
EMPTY = {"text": "", "id": None, "topic": None, "matched": [], "items": []}


def generate(db, now, message=None, topic=None, recent_hours=6):
    """Build a brief and return {"text", "id", "topic", "matched", "items"}. Read-only; does not log.

    `message` is the user's message verbatim. With `topic`, list only that topic's concepts by tier
    (used before writing the second half of an answer). Logging happens after the read connection is
    closed (see `log`): the database uses a rollback journal, and an open read transaction blocks writers.
    """
    if not concept_layer.has_extension(db):
        return dict(EMPTY)
    concepts = concept_layer.load_concepts(db)
    histories = evidence_by_node(db, now, include_retired=True)
    if topic is not None:
        return _for_topic(db, now, topic, concepts, histories)
    return _for_message(db, now, message, concepts, histories, recent_hours)


def _for_message(db, now, message, concepts, histories, recent_hours):
    active = recently_updated_topic(db, now, recent_hours) if recent_hours else None
    hits = _hits(concepts, message) if message else []
    if not hits and active is None:
        return dict(EMPTY)

    mentioned = [cid for cid, _ in hits]
    upstream = sorted({r for cid in mentioned for r in concepts[cid]["requires"]} - set(mentioned))
    mapping = concept_layer.node_concepts(db, active["id"]) if active is not None else {}
    tiers = belief.tiers(db, now, set(mentioned + upstream) | {c for pairs in mapping.values() for c, _ in pairs})

    lines = _topic_lines(db, now, active, mapping, histories, tiers) if active is not None else []
    letters, items = iter(LETTERS), []
    if hits:
        lines.append("消息里提到的概念：")
    for cid, _ in hits:
        tier = tiers[cid]
        letter = next(letters, None) if tier["tier"] == belief.KNOWN else None
        lines.append(_hit_line(cid, concepts[cid], tier, letter))
        items.append({"concept": cid, "tier": tier["tier"], "letter": letter, "via": "message"})
    if upstream:
        parts = []
        for cid in upstream:
            tier = tiers[cid]
            if tier["reason"] == belief.NO_RECORD:
                continue
            letter = next(letters, None) if tier["tier"] == belief.KNOWN else None
            parts.append(_item_text(cid, concepts[cid], tier, letter))
            items.append({"concept": cid, "tier": tier["tier"], "letter": letter, "via": "prereq"})
        rest = len(upstream) - len(parts)
        if rest:
            parts.append(f"另有 {rest} 个还没有作答记录" if parts else f"{rest} 个都还没有作答记录")
        lines.append("讲到它们会用到的前置概念：" + "；".join(parts) + "。")

    text = "\n".join([HEADER] + lines[:MAX_LINES])
    if len(text) > MAX_TEXT:
        # Too long: drop the definitions after 一句带过 first; the brief must be readable at a glance.
        text = "\n".join(line.split("；定义：")[0] if line.startswith("一句带过：") else line
                         for line in text.split("\n"))
    return {"text": text, "id": _brief_id(now), "topic": active["id"] if active is not None else None,
            "matched": [{"concept": cid, "alias": a} for cid, aliases in hits for a in aliases], "items": items}


def _for_topic(db, now, topic, concepts, histories):
    """Every concept a topic uses, grouped by tier. Run before the second half of an answer to decide where to start."""
    row = get_topic(db, topic)
    mapping = concept_layer.node_concepts(db, topic)
    ordered = []
    for (node_id,) in db.execute(
            "SELECT id FROM nodes WHERE topic = ? AND position IS NOT NULL ORDER BY position", (topic,)):
        ordered += [cid for cid, _ in mapping.get((topic, node_id), []) if cid not in ordered]
    head = f"{HEADER}\n主题 {topic}「{row['title']}」"
    if not ordered:
        return {**EMPTY, "topic": topic, "text": head + "的节点还没有映射到概念。"}

    tiers = belief.tiers(db, now, ordered)
    by_tier = {t: [c for c in ordered if tiers[c]["tier"] == t] for t in belief.TIERS}
    lines = [head + f"，共 {len(ordered)} 个概念"]
    letters, items = iter(LETTERS), []
    known = by_tier[belief.KNOWN]
    named = []
    for cid in known:
        if len(named) < len(LETTERS):
            named.append(f"{next(letters)} {concepts[cid]['label']}")
            items.append({"concept": cid, "tier": belief.KNOWN, "letter": named[-1][0], "via": "topic"})
    if known:
        lines.append(f"当已知（{len(known)} 个）：" + "；".join(named)
                     + (f"；等共 {len(known)} 个" if len(known) > len(named) else ""))
    passing = by_tier[belief.PASS]
    if passing:
        recorded = [f"{concepts[c]['label']}（{tiers[c]['reason']}）" for c in passing
                    if tiers[c]["reason"] != belief.NO_RECORD]
        rest = len(passing) - len(recorded)
        parts = []
        if recorded:
            parts.append("有记录的是 " + "、".join(recorded[:MAX_LABELS]) + (" 等" if len(recorded) > MAX_LABELS else ""))
        if rest:
            parts.append(f"其余 {rest} 个还没有作答记录" if recorded else "都还没有作答记录")
        lines.append(f"一句带过（{len(passing)} 个）：" + "；".join(parts) + "。")
    expanding = by_tier[belief.EXPAND]
    if expanding:
        lines.append(f"展开（{len(expanding)} 个）：")
        lines += [f"- {concepts[c]['label']}（{c}）——{tiers[c]['reason']}" for c in expanding[:MAX_LINES - len(lines) - 1]]
    return {"text": "\n".join(lines), "id": None, "topic": topic, "matched": [], "items": items}


def _hits(concepts, message):
    """Concepts named directly in the message, most specific first: [(concept, [matched aliases])]."""
    hits = concept_layer.match_message(concepts, message)
    return sorted(hits.items(), key=lambda item: (-max(len(concept_layer.canonical(a)) for a in item[1]), item[0]))[:MAX_HITS]


def _topic_lines(db, now, active, mapping, histories, tiers):
    topic = active["id"]
    lines = [f"主题续接（只在用户这条消息继续这个主题时相关）：{topic}「{_cut(active['title'], 40)}」，"
             f"{_ago(now, active['updated_at'])}更新"]
    pending = open_round(db, active, now)
    if pending:
        lines[0] += "。待答题：" + "；".join(
            f"第 {q['number']} 题（节点 {q['node']}）：{_cut(q['prompt'], 30)}" for q in pending["questions"][:2])
    scored = []
    for node_id, label in db.execute(
            "SELECT id, label FROM nodes WHERE topic = ? AND position IS NOT NULL", (topic,)):
        state = estimate_mastery(histories.get((topic, node_id), ()), now)
        scored.append((state["assessed_at"] or "", node_id, label, state["status"]))
    clear, stuck, unverified, elsewhere, due, blank = [], [], [], [], 0, 0
    # Newest answer first: the front of each list is the most relevant.
    for _, node_id, label, status in sorted(scored, reverse=True):
        if status == "verified":
            clear.append(_cut(label, 24))
        elif status in ("partial", "unclear"):
            stuck.append(_cut(label, 24))
        elif status == "self_reported":
            # "Got it" or a hinted answer is a record, only a weak one: it must not hide among the nodes with none.
            unverified.append(_cut(label, 24))
        elif status == "review_due":
            due += 1
        else:
            used = [c for c, _ in mapping.get((topic, node_id), [])]
            if used and all(tiers[c]["tier"] == belief.KNOWN for c in used):
                elsewhere.append(_cut(label, 24))
            else:
                blank += 1
    if clear:
        lines.append("已清楚：" + _join(clear))
    if stuck:
        lines.append("还不清楚：" + _join(stuck))
    if unverified:
        lines.append("待验证（仅自报/有提示）：" + _join(unverified))
    if elsewhere:
        lines.append("本主题没有记录、但用到的概念在别的主题独立答对过：" + _join(elsewhere))
    rest = [f"待复查 {due} 个" if due else "", f"没有任何记录 {blank} 个" if blank else ""]
    if any(rest):
        lines.append("其余节点：" + "，".join(part for part in rest if part) + "。")
    return lines


def _hit_line(cid, concept, tier, letter):
    name = f"{concept['label']}（{cid}）"
    if tier["tier"] == belief.KNOWN:
        return f"{letter} 当已知：{name}——{tier['reason']}"
    if tier["tier"] == belief.EXPAND:
        return f"展开：{name}——{tier['reason']}"
    definition = f"；定义：{first_sentence(concept['definition'])}" if tier["reason"] == belief.NO_RECORD else ""
    return f"一句带过：{name}——{tier['reason']}{definition}"


def _item_text(cid, concept, tier, letter):
    if tier["tier"] == belief.KNOWN:
        return f"{letter} 当已知 {concept['label']}"
    if tier["tier"] == belief.EXPAND:
        return f"展开 {concept['label']}——{tier['reason']}"
    return f"一句带过 {concept['label']}（{tier['reason']}）"


# A sentence ends at 。 or at .!? followed by whitespace and a capital letter, digit or opening bracket
# ("e.g. in" and "i.e. the" do not end a sentence).
SENTENCE_BREAK = re.compile(r"。|(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def first_sentence(definition):
    """A one-sentence gloss only needs the first sentence; cut it if even that is long."""
    return _cut(SENTENCE_BREAK.split(" ".join(definition.split()), maxsplit=1)[0], 70)


def _cut(text, limit):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip("，,、；;：: ") + "…"


def _join(labels):
    return "、".join(labels[:MAX_LABELS]) + f"（共 {len(labels)} 个）"


def _ago(now, at):
    minutes = max(0, int((now - datetime.fromisoformat(at)).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes} 分钟前"
    return f"{minutes // 60} 小时前"


def _brief_id(now):
    return f"b-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def log(path, now, record):
    """Append one row to the briefs table. Best effort: if the database is busy or lacks the table, give up silently.

    Call this after the read connection is closed, otherwise the read transaction blocks the write.
    """
    try:
        with closing(sqlite3.connect(path, timeout=1)) as db, db:
            db.execute(
                "INSERT INTO briefs (id, created_at, topic, matched, items, params_version) VALUES (?, ?, ?, ?, ?, ?)",
                (record["id"], timestamp(now), record["topic"],
                 json.dumps(record["matched"], ensure_ascii=False),
                 json.dumps(record["items"], ensure_ascii=False), PARAMS_VERSION))
    except sqlite3.Error:
        pass


def resolve_letter(db, letter, now, hours=48):
    """The concept ID behind `letter` in the most recent brief (within `hours`) that assigned that letter.

    "Most recent" is decided by time and then by insertion order (rowid): the brief id ends in a random
    suffix, so it cannot break a tie between two briefs written in the same second.
    """
    since = timestamp(now - timedelta(hours=hours))
    for (items,) in db.execute(
            "SELECT items FROM briefs WHERE created_at >= ? ORDER BY created_at DESC, rowid DESC", (since,)):
        for item in json.loads(items):
            if item.get("letter") == letter:
                return item["concept"]
    raise ValueError(f"no brief in the last {hours} hours used the letter {letter}")
