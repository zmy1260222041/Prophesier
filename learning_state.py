#!/usr/bin/env python3
"""Persist and query per-user learning state: topic graphs, check questions, evidence, concepts, briefs.

Standard library only. One SQLite file holds everything; the default path is
$DIALOGUE_LEARNING_DB or ~/.local/share/dialogue-learning/state.sqlite3, and --db overrides both.

Write commands (create the database on first use)
    graph TOPIC       register or revise a topic's prerequisite graph (JSON on stdin or --input);
                      nodes may carry `concepts`, and `new_concepts` registers concepts in the same transaction
    ask TOPIC ROUND   register the 1-3 check questions about to be sent
    observe TOPIC EVENT
                      record what the user showed on one message, per node; the program derives the status
    record TOPIC EVENT
                      legacy: write statuses directly (prefer observe)
    feedback X [Y..]  the user's one-letter correction of a brief (A) or a concept ID
    concepts add|map|import|merge|strict
                      concept layer maintenance

Read commands
    topics, show TOPIC [--summary], history TOPIC [NODE]
    brief [--prompt TEXT | --topic TOPIC | --hook]   the pre-answer status block (never creates a database)
    measure                                          brief hit rate, tier counts, feedback, first attempts
    concepts search|show|export                      (never creates a database)

See ARCHITECTURE.md for the data model and the evidence rules.
"""

import argparse
import difflib
import json
import re
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from dialogue_learning.doctor import damaged_database, require

# Before anything that needs Python 3.9+ (graphlib) or SQLite: a missing dependency ends in a sentence that says what
# to install, not in a traceback.
require()

import sqlite3  # noqa: E402
from graphlib import CycleError, TopologicalSorter  # noqa: E402

from learning_mastery import EVIDENCE_STATUSES, OBSERVATION_OUTCOMES, estimate_mastery, observation_status  # noqa: E402
from dialogue_learning import backtest, belief, brief as brief_layer, concepts as concept_layer  # noqa: E402
from dialogue_learning.schema import ensure_extension, has_extension  # noqa: E402
from dialogue_learning.state import default_db_path, evidence_by_node, get_topic, open_round, timestamp  # noqa: E402


# Display labels for node statuses. They are part of the `show` JSON that presentation layers render.
STATUS_LABELS = {
    "verified": "已清楚",
    "self_reported": "待确认",
    "partial": "不清楚",
    "unclear": "不清楚",
    "unknown": "待确认",
    "review_due": "待复查",
}
# Core schema. `user_version` stays 2 forever: extensions are tracked in the `meta` table (see schema.py).
SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS topics (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    goal TEXT,
    revision INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes (
    topic TEXT NOT NULL REFERENCES topics(id),
    id TEXT NOT NULL,
    label TEXT NOT NULL,
    prerequisites TEXT NOT NULL,
    position INTEGER,
    PRIMARY KEY (topic, id)
);
CREATE TABLE IF NOT EXISTS rounds (
    seq INTEGER PRIMARY KEY,
    topic TEXT NOT NULL REFERENCES topics(id),
    id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    questions TEXT NOT NULL,
    UNIQUE (topic, id)
);
CREATE TABLE IF NOT EXISTS assessments (
    seq INTEGER PRIMARY KEY,
    topic TEXT NOT NULL,
    node TEXT NOT NULL,
    event TEXT NOT NULL,
    round TEXT,
    status TEXT NOT NULL,
    evidence TEXT NOT NULL,
    next_check TEXT,
    assessed_at TEXT NOT NULL,
    observation TEXT,
    FOREIGN KEY (topic, node) REFERENCES nodes(topic, id),
    FOREIGN KEY (topic, round) REFERENCES rounds(topic, id),
    UNIQUE (topic, event, node)
);
CREATE INDEX IF NOT EXISTS assessments_by_node ON assessments(topic, node, seq);
CREATE INDEX IF NOT EXISTS assessments_by_round ON assessments(topic, round);
CREATE INDEX IF NOT EXISTS rounds_by_revision ON rounds(topic, revision, seq);
CREATE VIEW IF NOT EXISTS current_nodes AS
    SELECT n.*, COALESCE(a.status, 'unknown') AS status,
           a.evidence, a.next_check, a.assessed_at
    FROM nodes n
    LEFT JOIN assessments a ON a.seq = (
        SELECT seq FROM assessments WHERE topic = n.topic AND node = n.id
        ORDER BY seq DESC LIMIT 1
    );
PRAGMA user_version = 2;
COMMIT;
"""


def explain(error, path):
    """The message for a failed command. When the database file itself is the problem, name the file and the way out."""
    text = str(error)
    if isinstance(error, PermissionError) and error.filename and Path(error.filename) in (path, *path.parents):
        return (f"{error.filename} is not writable, so {path} cannot be created there. Make it writable, or point --db "
                "(or $DIALOGUE_LEARNING_DB) at a file in a folder you can write to.")
    if isinstance(error, sqlite3.DatabaseError) and ("not a database" in text or "malformed" in text):
        return damaged_database(path, text)
    if isinstance(error, sqlite3.OperationalError):
        if "unable to open" in text:
            return (f"{text}: {path}. Check that its folder exists and that you can write to it, or point --db "
                    "(or $DIALOGUE_LEARNING_DB) at another file.")
        if "locked" in text:
            return f"{text}: {path}. Another program is writing to it; try again in a moment."
    return text


def migrate(db):
    """Bring a version-1 database (no `observation` column) up to version 2; version 2 is left alone."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 2:
        return
    if version != 1:
        raise ValueError(f"cannot read database version {version}")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA user_version").fetchone()[0] == 1:
            db.execute("ALTER TABLE assessments ADD COLUMN observation TEXT")
            db.execute("PRAGMA user_version = 2")


def parse_time(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone(timezone.utc).replace(microsecond=0)
    except (ValueError, OverflowError):
        pass
    raise argparse.ArgumentTypeError("time must be ISO 8601 and include a timezone, e.g. 2026-11-24T10:00:00+00:00")


def nonempty(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def identifier(value, field):
    value = nonempty(value, field)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise ValueError(f"{field} must be an ID of lowercase letters, digits, hyphens or underscores: {value!r}")
    return value


def objects(value, field):
    if not isinstance(value, list) or not value or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{field} must be a JSON array with at least one object")
    return value


def describe(db, topic, now, summary=False):
    """The topic's current graph with each node's derived status, plus what to do next (ready / gaps / ...)."""
    result = get_topic(db, topic)
    has_goal = result["goal"] is not None
    counts = dict.fromkeys(STATUS_LABELS, 0)
    nodes = []
    prerequisites_met = set()
    unresolved = []
    gaps = []
    ready = []
    review_due = []
    goal_ready = None
    histories = evidence_by_node(db, now, topic)

    rows = db.execute(
        """SELECT id, label, prerequisites
           FROM nodes WHERE topic = ? AND position IS NOT NULL ORDER BY position""",
        (topic,),
    )
    for row in rows:
        node = dict(row)
        node_id = node["id"]
        node.update(estimate_mastery(histories.get((topic, node_id), ()), now))
        status = node["status"]
        prerequisites = json.loads(node.pop("prerequisites"))
        blocked_by = [dependency for dependency in prerequisites if dependency not in prerequisites_met]
        counts[status] += 1
        if status == "review_due":
            review_due.append(node_id)
        if status != "verified":
            unresolved.append(node_id)
            if status != "review_due":
                gaps.append(node_id)
            if has_goal and not blocked_by:
                ready.append(node_id)
        if status in ("verified", "review_due") and not blocked_by:
            prerequisites_met.add(node_id)
        if node_id == result["goal"]:
            goal_ready = not blocked_by
        nodes.append(dict(node, requires=prerequisites, blocked_by=blocked_by,
                          understood=status == "verified", display_status=STATUS_LABELS[status]))

    result.update(total=len(nodes), counts=counts, all_verified=has_goal and not unresolved,
                  can_advance=has_goal and not gaps,
                  goal_ready=goal_ready, unresolved=unresolved, ready=ready, review_due=review_due,
                  gaps=gaps,
                  open_round=open_round(db, result, now))
    if has_extension(db):
        result["mapping_revision"] = concept_layer.mapping_revision(db, topic)
    if not summary:
        result["nodes"] = nodes
        attach_concepts(db, result, now)
    return result


def attach_concepts(db, result, now):
    """Add the concept layer to a full `show`: each node's concepts, and the evidence those concepts have in other topics.

    `p_known` is explicitly null: no probability is estimated yet, and "not computed" must not read as "unknown".
    """
    if not has_extension(db):
        return
    topic = result["id"]
    concepts = concept_layer.load_concepts(db)
    mapping = concept_layer.node_concepts(db)
    used = set()
    for node in result["nodes"]:
        pairs = mapping.get((topic, node["id"]), [])
        node["concepts"] = [{"id": c, "label": concepts[c]["label"], "weight": w} for c, w in pairs]
        used.update(c for c, _ in pairs)
    # Evidence belongs to the concept: a source node that left its own graph keeps its history and
    # mapping, so it is still listed here, marked retired.
    retired = concept_layer.node_concepts(db, retired=True)
    histories = evidence_by_node(db, now, include_retired=True)
    elsewhere = {}
    for (other, node), pairs in sorted({**mapping, **retired}.items()):
        if other == topic:
            continue
        for concept, _ in pairs:
            if concept not in used or (other, node) not in histories:
                continue
            status = estimate_mastery(histories[(other, node)], now)["status"]
            if status != "unknown":
                elsewhere.setdefault(concept, []).append(
                    {"topic": other, "node": node, "status": status, "display_status": STATUS_LABELS[status],
                     "retired": (other, node) in retired})
    result["concepts"] = {
        cid: {"label": concepts[cid]["label"], "p_known": None, "evidence_elsewhere": elsewhere.get(cid, [])}
        for cid in sorted(used)
    }


def list_topics(db, args):
    topics = [dict(row, total=0, counts=dict.fromkeys(STATUS_LABELS, 0)) for row in db.execute(
        "SELECT * FROM topics ORDER BY updated_at DESC, id"
    )]
    by_id = {topic["id"]: topic for topic in topics}
    totals = dict.fromkeys(STATUS_LABELS, 0)
    histories = evidence_by_node(db, args.now)
    for topic, node in db.execute("SELECT topic, id FROM nodes WHERE position IS NOT NULL"):
        status = estimate_mastery(histories.get((topic, node), ()), args.now)["status"]
        by_id[topic]["counts"][status] += 1
        by_id[topic]["total"] += 1
        totals[status] += 1
    return {"total": sum(totals.values()), "counts": totals, "topics": topics}


def show_topic(db, args):
    return describe(db, args.topic, args.now, args.summary)


GRAPH_FIELDS = ("title", "goal", "nodes", "new_concepts")
NODE_FIELDS = ("id", "label", "requires", "concepts")


def describe_unknown(field, valid):
    """An unknown payload field, with the closest valid name when there is one."""
    close = difflib.get_close_matches(field, valid, n=1)
    return f"{field} (did you mean {close[0]}?)" if close else field


def save_graph(db, args):
    payload = args.data
    if not isinstance(payload, dict) or "goal" not in payload:
        raise ValueError("graph needs a JSON object with title, goal and nodes")
    title = nonempty(payload.get("title"), "title")
    goal = None if payload["goal"] is None else identifier(payload["goal"], "goal")
    labels = {}
    dependencies = {}
    node_concepts = {}
    ignored = {}
    new_concepts = payload.get("new_concepts", [])
    if not isinstance(new_concepts, list):
        raise ValueError("new_concepts must be an array of concept objects")
    if set(payload) - set(GRAPH_FIELDS):
        ignored["(graph)"] = sorted(set(payload) - set(GRAPH_FIELDS))
    for node in objects(payload.get("nodes"), "nodes"):
        node_id = identifier(node.get("id"), "node id")
        if node_id in labels:
            raise ValueError(f"duplicate node {node_id}")
        if set(node) - set(NODE_FIELDS):
            ignored[node_id] = sorted(set(node) - set(NODE_FIELDS))
        labels[node_id] = nonempty(node.get("label"), f"label of {node_id}")
        if "concepts" in node:
            node_concepts[node_id] = node["concepts"]
        prerequisites = node.get("requires", [])
        if not isinstance(prerequisites, list):
            raise ValueError(f"requires of {node_id} must be an array of IDs")
        prerequisites = [identifier(item, "requires") for item in prerequisites]
        if len(prerequisites) != len(set(prerequisites)):
            raise ValueError(f"{node_id} lists a prerequisite twice")
        dependencies[node_id] = prerequisites

    for node_id, prerequisites in dependencies.items():
        missing = set(prerequisites) - labels.keys()
        if missing:
            raise ValueError(f"{node_id} references prerequisite nodes that do not exist: {', '.join(sorted(missing))}")
    try:
        order = list(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise ValueError(f"prerequisites form a cycle: {' → '.join(error.args[1])}") from error

    if goal is not None:
        if goal not in labels:
            raise ValueError(f"goal node {goal} is not in the graph")
        ancestors = {goal}
        for node_id in reversed(order):
            if node_id in ancestors:
                ancestors.update(dependencies[node_id])
        if len(ancestors) != len(labels):
            raise ValueError(f"these nodes do not lead to the goal {goal}: {', '.join(sorted(labels.keys() - ancestors))}")

    if ignored:
        # A misspelt field (say "concept" for "concepts") would otherwise vanish silently and leave the node unmapped.
        args.ignored_fields = ignored
        print("learning_state: warning: ignored unknown fields: " + "; ".join(
            f"{where}: " + ", ".join(describe_unknown(field, GRAPH_FIELDS if where == "(graph)" else NODE_FIELDS)
                                     for field in fields)
            for where, fields in ignored.items()), file=sys.stderr)

    graph = [(node_id, labels[node_id], json.dumps(dependencies[node_id])) for node_id in order]
    previous = db.execute("SELECT title, goal, revision FROM topics WHERE id = ?", (args.topic,)).fetchone()
    revision = previous["revision"] if previous else 0
    old_labels = dict(db.execute("SELECT id, label FROM nodes WHERE topic = ?", (args.topic,)).fetchall())
    relabeled = [node for node, label in labels.items() if node in old_labels and old_labels[node] != label]
    stale = f"the graph is at revision {revision}; run `show` first and merge the current dependencies before writing"
    if previous and (title, goal) == (previous["title"], previous["goal"]):
        saved_graph = db.execute(
            "SELECT id, label, prerequisites FROM nodes WHERE topic = ? AND position IS NOT NULL ORDER BY position",
            (args.topic,),
        )
        if [tuple(row) for row in saved_graph] == graph:
            # Same graph structure: the revision does not move. A request that would still change the
            # mappings must carry the current revision (a stale replay cannot rewrite them); an
            # identical retry is idempotent.
            if args.revision != revision and would_write(db, args.topic, new_concepts, node_concepts):
                raise ValueError(stale)
            return graph_result(db, args, new_concepts, node_concepts, relabeled)
    if args.revision != revision:
        raise ValueError(stale)

    db.execute(
        """INSERT INTO topics (id, title, goal, revision, updated_at) VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET title = excluded.title, goal = excluded.goal,
               revision = excluded.revision, updated_at = excluded.updated_at""",
        (args.topic, title, goal, revision + 1, timestamp(args.now)),
    )
    db.execute("UPDATE nodes SET position = NULL WHERE topic = ? AND position IS NOT NULL", (args.topic,))
    db.executemany(
        """INSERT INTO nodes (topic, id, label, prerequisites, position) VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(topic, id) DO UPDATE SET label = excluded.label,
               prerequisites = excluded.prerequisites, position = excluded.position""",
        [(args.topic, node_id, label, requires, position) for position, (node_id, label, requires) in enumerate(graph)],
    )
    return graph_result(db, args, new_concepts, node_concepts, relabeled)


def graph_result(db, args, new_concepts, node_concepts, relabeled):
    """Register the new concepts and node mappings carried by a graph payload, in the same transaction as the graph.

    Any failure rolls the whole write back. `relabeled` lists nodes that kept their old ID but changed
    their label: their old mapping (and evidence) may no longer fit. If the payload does not re-confirm
    their concepts, strict mode fails and non-strict mode reports them in `relabeled_without_concepts`.
    """
    now = timestamp(args.now)
    current = concept_layer.mapping_revision(db, args.topic)
    expected = 0 if args.mapping_revision is None else args.mapping_revision
    if node_concepts and expected != current and concept_layer.mapping_overwrites(db, args.topic, node_concepts):
        raise ValueError(f"the mapping revision of this topic is {current}; run `show`, confirm the existing mappings, "
                         f"then write again with --mapping-revision {current}")
    added, _ = concept_layer.upsert_concepts(db, new_concepts, now) if new_concepts else ([], [])
    if node_concepts:
        concept_layer.set_node_concepts(db, args.topic, node_concepts)
    unmapped = [node for _, node in concept_layer.unmapped_nodes(db, args.topic)]
    unconfirmed = [node for node in relabeled if node not in node_concepts and node not in unmapped]
    if concept_layer.mapping_required(db):
        if unmapped:
            raise ValueError(
                f"these nodes are not mapped to any concept: {', '.join(unmapped)}. Search existing concepts with "
                "`concepts search`, put their IDs in the node's `concepts`; if none fits, register new ones in `new_concepts`"
            )
        if unconfirmed:
            raise ValueError(
                f"these nodes changed their label but kept the old ID: {', '.join(unconfirmed)}. Re-confirm their "
                "mapping in the node's `concepts`; if the knowledge being checked changed, use a new node ID"
            )
    result = describe(db, args.topic, args.now)
    result.update(concepts_added=added, unmapped_nodes=unmapped, relabeled_without_concepts=unconfirmed)
    if getattr(args, "ignored_fields", None):
        result["ignored_fields"] = args.ignored_fields
    return result


def would_write(db, topic, new_concepts, node_concepts):
    """Whether a graph request with an unchanged structure would still write: a changed mapping, or a concept the database lacks."""
    existing = concept_layer.load_concepts(db)
    if any(isinstance(c, dict) and c.get("id") not in existing for c in new_concepts):
        return True
    return bool(node_concepts) and concept_layer.mapping_differs(db, topic, node_concepts)


def ask_questions(db, args):
    topic = get_topic(db, args.topic)
    questions = [
        {"node": identifier(question.get("node"), "node"), "prompt": nonempty(question.get("prompt"), "prompt")}
        for question in objects(args.data, "check questions")
    ]
    node_ids = {question["node"] for question in questions}
    if len(questions) > 3 or len(node_ids) != len(questions):
        raise ValueError("a round needs 1-3 questions, each about a different node")

    payload = json.dumps(questions, ensure_ascii=False)
    previous = db.execute(
        "SELECT questions FROM rounds WHERE topic = ? AND id = ?", (args.topic, args.round)
    ).fetchone()
    if previous:
        if previous["questions"] != payload:
            raise ValueError(f"round {args.round} was already used for different questions")
        return describe(db, args.topic, args.now, summary=True)

    active = {row["id"] for row in db.execute(
        "SELECT id FROM nodes WHERE topic = ? AND position IS NOT NULL", (args.topic,)
    )}
    if node_ids - active:
        raise ValueError(f"questions reference nodes outside the current graph: {', '.join(sorted(node_ids - active))}")
    # Before the open-round check: when a question that is still open is sent again word for word, the model should
    # hear "list it again under its original number", not "add --replace".
    if not getattr(args, "user_requested", False):
        problems = unanswered_repeats(db, topic, questions, args.now) + verified_nodes(db, args.topic, questions, args.now)
        if problems:
            raise ValueError("\n".join(problems) + "\nIf the user explicitly asked for the same question again, or to be "
                             "quizzed on this node again, add --user-requested.")
    pending = open_round(db, topic, args.now)
    if pending and not args.replace:
        raise ValueError(f"round {pending['id']} still has unanswered questions; add --replace to check other nodes instead")

    db.execute(
        "INSERT INTO rounds (topic, id, revision, questions) VALUES (?, ?, ?, ?)",
        (args.topic, args.round, topic["revision"], payload),
    )
    db.execute("UPDATE topics SET updated_at = ? WHERE id = ?", (timestamp(args.now), args.topic))
    return describe(db, args.topic, args.now, summary=True)


# A question number at the start of a prompt: "题 1：", "第 2 题（节点 b）：", "Question 3 (node b):", "Q4.", "5. ".
# Two prompts are compared without it, so the same question under a new number is still recognised.
QUESTION_LABEL = re.compile(r"^(?:第\s*\d+\s*题|题\s*\d+|(?:[Qq]uestion|Q)\s*\d+|\d+\s*[.、)）])"
                            r"\s*(?:[（(][^）)]*[）)])?\s*[:：.]?")


def prompt_key(prompt):
    """What decides whether two questions are the same: the text without Markdown emphasis, the leading question number
    and any whitespace."""
    text = re.sub(r"[*_`]", "", prompt).strip()
    return re.sub(r"\s+", "", QUESTION_LABEL.sub("", text, count=1))


def unanswered_repeats(db, topic, questions, now):
    """A skipped question is not sent again word for word: one message per new question whose text matches a question
    registered earlier that the user never answered.

    "Never answered" is decided per question: no evidence for its node was recorded with its round. A question
    registered more than once is judged by its latest registration: once answered (wrongly counts too) it may be asked
    again; skipped again, it may not. Nodes answered correctly are `verified_nodes`' business.
    """
    answered = {(row["round"], row["node"]) for row in db.execute(
        "SELECT round, node FROM assessments WHERE topic = ? AND round IS NOT NULL AND assessed_at <= ?",
        (topic["id"], timestamp(now)))}
    latest = {}
    for row in db.execute("SELECT id, questions FROM rounds WHERE topic = ? ORDER BY seq", (topic["id"],)):
        for number, question in enumerate(json.loads(row["questions"]), start=1):
            latest[prompt_key(question["prompt"])] = (row["id"], number, (row["id"], question["node"]) in answered)
    pending = open_round(db, topic, now)
    problems = []
    for index, question in enumerate(questions, start=1):
        match = latest.get(prompt_key(question["prompt"]))
        if match is None or match[2]:
            continue
        round_id, number, _ = match
        still_open = pending is not None and pending["id"] == round_id
        problems.append(
            f"question {index} has the same text as question {number} of round {round_id}, which the user has not "
            "answered. A skipped question is not sent again word for word: "
            + ("that round is still open, so to keep asking it, list it again under its original number without "
               "registering it again. " if still_open else "")
            + "To ask it another way, add the missing conditions and definitions, shrink it to a ten-second "
              "single-step question, or ask the user where they are stuck.")
    return problems


def verified_nodes(db, topic_id, questions, now):
    """A node answered correctly is not quizzed again before its review: one message per new question about a node
    that is verified (answered independently and correctly, review not yet due).

    Only `verified` is refused: a node with a hinted answer or a bare "got it", or one whose review is due, can be
    asked about as usual.
    """
    histories = evidence_by_node(db, now, topic_id)
    problems = []
    for index, question in enumerate(questions, start=1):
        state = estimate_mastery(histories.get((topic_id, question["node"]), ()), now)
        if state["status"] != "verified":
            continue
        mastery = state["mastery"]
        verified_on, due_on = (datetime.fromisoformat(mastery[key]).astimezone().date()  # dates in local time
                               for key in ("last_verified_at", "review_due_at"))
        problems.append(
            f"question {index} checks node {question['node']}, which the user answered independently and correctly "
            f"on {verified_on}; its review is due on {due_on}, not yet. A node answered correctly is not quizzed "
            "again before its review: move on to the next related node, or register a new node to check a deeper "
            "layer (a new situation, say).")
    return problems


def read_observation(item, node, round_id):
    kind = nonempty(item.get("kind"), "kind")
    if kind not in OBSERVATION_OUTCOMES:
        raise ValueError(f"node {node}: invalid kind; valid values: {', '.join(OBSERVATION_OUTCOMES)}")
    source = item.get("source", "prompted" if round_id else "spontaneous")
    if source not in ("spontaneous", "prompted"):
        raise ValueError(f"node {node}: source must be spontaneous or prompted")
    if round_id and source != "prompted":
        raise ValueError(f"node {node}: source must be prompted when answering a check question")
    if kind == "mention" and round_id:
        raise ValueError(f"node {node}: a bare mention cannot be submitted as the answer to a check question")

    outcome = item.get("outcome")
    if outcome not in OBSERVATION_OUTCOMES[kind]:
        raise ValueError(f"node {node}: outcome does not match kind {kind}")
    assistance = item.get("assistance")
    if kind in ("mention", "self_report"):
        if assistance is not None:
            raise ValueError(f"node {node}: {kind} takes no assistance field")
    elif assistance not in ("none", "hinted", "shown"):
        raise ValueError(f"node {node}: an answer must state assistance as none, hinted or shown")
    return {"kind": kind, "source": source, "outcome": outcome, "assistance": assistance}


def record_assessments(db, args):
    get_topic(db, args.topic)
    assessments = {}
    observe = args.command == "observe"
    for item in objects(args.data, "user performance"):
        node = identifier(item.get("node"), "node")
        if node in assessments:
            raise ValueError(f"one user message can record node {node} only once")
        evidence = nonempty(item.get("evidence"), "evidence")
        next_check = item.get("next_check")
        round_id = item.get("round")
        if next_check is not None:
            next_check = nonempty(next_check, "next_check")
        if round_id is not None:
            round_id = identifier(round_id, "round")

        observation = None
        if observe:
            if "status" in item:
                raise ValueError("observe takes the user's performance; the program computes the status")
            observation = read_observation(item, node, round_id)
            status = observation_status(observation)
        else:
            status = nonempty(item.get("status"), "status")
            if status not in EVIDENCE_STATUSES:
                raise ValueError(f"invalid status {status}; valid values: {', '.join(EVIDENCE_STATUSES)}")
        assessments[node] = (status, evidence, next_check, round_id,
                             json.dumps(observation, sort_keys=True) if observation else None)

    occurred_at = timestamp(args.occurred_at or args.now) if observe else timestamp(args.now)
    previous = db.execute(
        """SELECT node, status, evidence, next_check, round, observation, assessed_at
           FROM assessments WHERE topic = ? AND event = ?""",
        (args.topic, args.event),
    ).fetchall()
    recorded = {row["node"]: tuple(row)[1:-1] for row in previous}
    if recorded:
        has_other_time = observe and args.occurred_at and any(row["assessed_at"] != occurred_at for row in previous)
        if recorded != assessments or has_other_time:
            raise ValueError(f"event {args.event} was already used for a different record")
        return describe(db, args.topic, args.now, summary=True)

    known = {row["id"] for row in db.execute("SELECT id FROM nodes WHERE topic = ?", (args.topic,))}
    missing = assessments.keys() - known
    if missing:
        raise ValueError(f"the record references nodes that are not registered: {', '.join(sorted(missing))}")
    for node, (_, _, _, round_id, _) in assessments.items():
        if round_id is None:
            continue
        row = db.execute(
            "SELECT questions FROM rounds WHERE topic = ? AND id = ?", (args.topic, round_id)
        ).fetchone()
        if row is None or node not in {question["node"] for question in json.loads(row["questions"])}:
            raise ValueError(f"round {round_id} has no question about node {node}")

    db.executemany(
        """INSERT INTO assessments (topic, node, event, status, evidence, next_check, round, observation, assessed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [(args.topic, node, args.event, *assessment, occurred_at) for node, assessment in assessments.items()],
    )
    db.execute("UPDATE topics SET updated_at = ? WHERE id = ?", (timestamp(args.now), args.topic))
    return describe(db, args.topic, args.now, summary=True)


def history(db, args):
    get_topic(db, args.topic)
    rows = db.execute(
        """SELECT a.node, n.label, a.event, a.round, a.status, a.evidence, a.next_check, a.assessed_at, a.observation
           FROM assessments a JOIN nodes n ON n.topic = a.topic AND n.id = a.node
           WHERE a.topic = ? AND (? IS NULL OR a.node = ?) ORDER BY a.assessed_at DESC, a.seq DESC""",
        (args.topic, args.node, args.node),
    )
    assessments = []
    for row in rows:
        event = dict(row)
        event["observation"] = json.loads(event["observation"]) if event["observation"] else None
        assessments.append(event)
    return {"topic": args.topic, "assessments": assessments}


CONCEPT_WRITES = ("add", "map", "import", "merge", "strict")


def concepts_command(db, args):
    """Concept layer: search, show, add, map, import, merge, export, strict."""
    now = timestamp(args.now)
    sub = args.concepts_command
    if sub == "search":
        return {"query": args.text, "concepts": concept_layer.search(db, args.text, args.limit)}
    if sub == "show":
        concepts = concept_layer.load_concepts(db)
        mapping = concept_layer.node_concepts(db)
        if args.concept is None:
            counts = {}
            for pairs in mapping.values():
                for concept, _ in pairs:
                    counts[concept] = counts.get(concept, 0) + 1
            unmapped = concept_layer.unmapped_nodes(db)
            return {"total": len(concepts), "unmapped_nodes": len(unmapped),
                    "require_node_concepts": concept_layer.mapping_required(db),
                    "concepts": [dict(c, nodes=counts.get(cid, 0)) for cid, c in concepts.items()]}
        if args.concept not in concepts:
            raise ValueError(f"concept {args.concept} not found; search with `concepts search`")
        nodes = [{"topic": t, "node": n, "weight": w}
                 for (t, n), pairs in sorted(mapping.items()) for c, w in pairs if c == args.concept]
        derived = sorted(concept_layer.derived_concept_prereqs(db).get(args.concept, ()))
        return dict(concepts[args.concept], nodes=nodes, derived_requires=derived)
    if sub == "add":
        added, updated = concept_layer.upsert_concepts(db, objects(args.data, "concepts"), now, args.update)
        return {"added": added, "updated": updated}
    if sub == "map":
        get_topic(db, args.topic)
        if not isinstance(args.data, dict) or not args.data:
            raise ValueError("concepts map needs an object of the form {node ID: [concept, ...]}")
        current = concept_layer.mapping_revision(db, args.topic)
        if args.mapping_revision is not None and args.mapping_revision != current:
            raise ValueError(f"the mapping revision of this topic is {current}; run `show` first")
        mapped = concept_layer.set_node_concepts(db, args.topic, args.data)
        return {"topic": args.topic, "nodes_mapped": mapped,
                "unmapped_nodes": [n for _, n in concept_layer.unmapped_nodes(db, args.topic)]}
    if sub == "import":
        result = concept_layer.import_proposal(db, args.data, now, args.update)
        result["unmapped_nodes"] = len(concept_layer.unmapped_nodes(db))
        return result
    if sub == "merge":
        return concept_layer.merge_concepts(db, args.source, args.target, now)
    if sub == "export":
        return concept_layer.export(db, include_retired=args.include_retired)
    if sub == "strict":
        concept_layer.set_mapping_required(db, args.state == "on")
        return {"require_node_concepts": args.state == "on",
                "unmapped_nodes": len(concept_layer.unmapped_nodes(db))}
    raise ValueError(f"unknown concepts subcommand {sub}")


def brief_command(db, args):
    """Generate the brief. Printing and logging happen after the connection closes (see print_brief)."""
    prompt = args.prompt
    if args.hook:
        payload = json.loads(sys.stdin.read() or "{}")
        prompt = payload.get("prompt") if isinstance(payload, dict) else None
        prompt = prompt if isinstance(prompt, str) else ""      # a non-text prompt is "nothing to say", not a crash
    return brief_layer.generate(db, args.now, message=prompt, topic=args.topic,
                                recent_hours=args.recent_hours)


def print_brief(args, record):
    """Plain text by default; --hook prints the JSON Claude Code expects; --json prints the full record."""
    if not record["text"]:
        return
    if args.hook:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                                 "additionalContext": record["text"]}}, ensure_ascii=False))
    elif args.json:
        print(json.dumps(record, ensure_ascii=False, indent=2))
    else:
        print(record["text"])


def give_feedback(db, args):
    """The user's correction of a brief. Targets are concept IDs, or the letters next to 当已知 in the brief."""
    concepts = concept_layer.load_concepts(db)
    resolved = []
    for name in args.targets:
        if len(name) == 1 and name.isalpha() and name.isupper():
            name = brief_layer.resolve_letter(db, name, args.now)
        if name not in concepts:
            raise ValueError(f"concept {name} not found; search with `concepts search`")
        resolved.append(name)
    detail = {"unclear": "用户回「不懂」", "verbose": "用户说「这个我知道」"}[args.outcome]
    results = []
    for cid in dict.fromkeys(resolved):
        db.execute(
            "INSERT INTO concept_evidence (concept, kind, outcome, detail, created_at) VALUES (?, 'feedback', ?, ?, ?)",
            (cid, args.outcome, args.note or detail, timestamp(args.now)))
        results.append({"concept": cid, "label": concepts[cid]["label"], "outcome": args.outcome,
                        **belief.tiers(db, args.now, [cid])[cid]})
    return {"feedback": results}


def _week(value):
    year, week, _ = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().isocalendar()
    return f"{year}-W{week:02d}"


def measure_state(db, args):
    """Efficiency measures: the evidence base, spontaneous "I don't get it" counts, and what the briefs did."""
    first, last = db.execute("SELECT min(assessed_at), max(assessed_at) FROM assessments").fetchone()
    attempts = backtest.first_independent_attempts(db)
    weeks = {}
    for assessed_at, observation in db.execute(
            "SELECT assessed_at, observation FROM assessments WHERE observation IS NOT NULL"):
        observation = json.loads(observation)
        # A spontaneous "I don't get it" is a ready-made signal of a missed explanation; once briefs
        # are in use this count should not grow.
        if (observation.get("kind"), observation.get("outcome"), observation.get("source")) == \
                ("self_report", "unclear", "spontaneous"):
            week = weeks.setdefault(_week(assessed_at), {})
            week["spontaneous_unclear"] = week.get("spontaneous_unclear", 0) + 1
    for attempt in attempts:
        week = weeks.setdefault(_week(attempt["assessed_at"]), {})
        week["first_attempts"] = week.get("first_attempts", 0) + 1
        week["first_attempts_correct"] = week.get("first_attempts_correct", 0) + attempt["correct"]
    result = {
        "evidence": {"rows": db.execute("SELECT count(*) FROM assessments").fetchone()[0], "from": first, "to": last},
        "first_attempts": backtest.summary(attempts),
        "by_week": [{"week": week, **counts} for week, counts in sorted(weeks.items())],
        "briefs": None,
    }
    if first and last:
        result["evidence"]["rows_per_day"] = round(result["evidence"]["rows"] / max(1.0, (
            parse_time(last) - parse_time(first)).total_seconds() / 86400), 1)
    if has_extension(db):
        rows = db.execute("SELECT id, created_at, topic, matched, items FROM briefs ORDER BY created_at").fetchall()
        tiers, feedback = {}, {"unclear": 0, "verbose": 0}
        known = hit = 0
        brief_weeks = {}
        for row in rows:
            matched, items = json.loads(row["matched"]), json.loads(row["items"])
            hit += bool(matched)
            known += sum(1 for item in items if item["letter"])
            for item in items:
                key = f"{item['via']}:{item['tier']}"
                tiers[key] = tiers.get(key, 0) + 1
            week = brief_weeks.setdefault(_week(row["created_at"]), {"briefs": 0, "with_concept_hits": 0, "treated_as_known": 0})
            week["briefs"] += 1
            week["with_concept_hits"] += bool(matched)
            week["treated_as_known"] += sum(1 for item in items if item["letter"])
        for created_at, outcome in db.execute(
                "SELECT created_at, outcome FROM concept_evidence WHERE kind = 'feedback'"):
            feedback[outcome] = feedback.get(outcome, 0) + 1
            week = brief_weeks.setdefault(_week(created_at), {})
            week[f"feedback_{outcome}"] = week.get(f"feedback_{outcome}", 0) + 1
        result["briefs"] = {
            "since": rows[0]["created_at"] if rows else None, "total": len(rows), "with_concept_hits": hit,
            "items_by_source_and_tier": tiers, "treated_as_known": known, "feedback": feedback,
            "missed_explanations_per_100_known": round(100 * feedback["unclear"] / known, 1) if known else None,
            "by_week": [{"week": week, **counts} for week, counts in sorted(brief_weeks.items())],
        }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Per-user learning state for AI conversations (topic graphs, evidence, concepts, briefs)")
    parser.add_argument("--db", type=Path, default=default_db_path(),
                        help="SQLite path (default: $DIALOGUE_LEARNING_DB or ~/.local/share/dialogue-learning/state.sqlite3)")
    parser.add_argument("--as-of", type=parse_time, help="evaluate state at this time (ISO 8601 with timezone); show/topics only")
    commands = parser.add_subparsers(dest="command", required=True)

    topics = commands.add_parser("topics", help="list topics with status counts (creates an empty database on first use)")
    topics.set_defaults(handler=list_topics)
    show = commands.add_parser("show", help="a topic's current graph, node statuses and pending questions")
    show.add_argument("topic")
    show.add_argument("--summary", action="store_true", help="counts, unverified nodes, entry points and pending questions only")
    show.set_defaults(handler=show_topic)
    audit = commands.add_parser("history", help="assessment history, including nodes that left the current graph")
    audit.add_argument("topic")
    audit.add_argument("node", nargs="?")
    audit.set_defaults(handler=history)

    graph = commands.add_parser("graph", help="register or revise a topic's full prerequisite graph")
    graph.add_argument("topic", metavar="TOPIC")
    graph.add_argument("--revision", type=int, default=0, help="the current revision from `show`; 0 for a new topic")
    graph.add_argument("--mapping-revision", type=int,
                       help="mapping_revision from `show`; required when the request changes an existing node mapping")
    graph.set_defaults(handler=save_graph)
    ask = commands.add_parser("ask", help="register the 1-3 check questions about to be sent")
    ask.add_argument("topic", metavar="TOPIC")
    ask.add_argument("round", metavar="ROUND")
    ask.add_argument("--replace", action="store_true", help="replace unanswered questions when the checking direction changed")
    ask.add_argument("--user-requested", action="store_true",
                     help="the user explicitly asked for an unanswered question again, or to be quizzed again on a node "
                          "they answered correctly; without it both are refused")
    ask.set_defaults(handler=ask_questions)
    record = commands.add_parser("record", help="legacy: write a batch of statuses by node (prefer observe)")
    record.add_argument("topic", metavar="TOPIC")
    record.add_argument("event", metavar="EVENT")
    record.set_defaults(handler=record_assessments)
    observe = commands.add_parser("observe", help="record what the user showed in one message, per node")
    observe.add_argument("topic", metavar="TOPIC")
    observe.add_argument("event", metavar="EVENT")
    observe.add_argument("--occurred-at", type=parse_time, help="time of a historical message (ISO 8601 with timezone)")
    observe.set_defaults(handler=record_assessments)

    concepts = commands.add_parser("concepts", help="concept layer: concepts shared across topics, and node mappings")
    concepts.set_defaults(handler=concepts_command)
    concept_commands = concepts.add_subparsers(dest="concepts_command", required=True)
    search = concept_commands.add_parser("search", help="find concepts by alias, ID and label")
    search.add_argument("text")
    search.add_argument("--limit", type=int, default=10)
    concept_show = concept_commands.add_parser("show", help="list all concepts, or one concept's nodes and prerequisites")
    concept_show.add_argument("concept", nargs="?")
    concept_add = concept_commands.add_parser("add", help="register concepts: [{id, label, definition, aliases, requires?}]")
    concept_map = concept_commands.add_parser("map", help="map nodes to concepts: {node ID: [concept ID or {id, weight}]}")
    concept_map.add_argument("topic", metavar="TOPIC")
    concept_map.add_argument("--mapping-revision", type=int, help="mapping_revision from `show`; checked when given")
    concept_import = concept_commands.add_parser("import", help="import {concepts, mappings} as produced by `concepts export`")
    concept_merge = concept_commands.add_parser("merge", help="merge SOURCE into TARGET")
    concept_merge.add_argument("source", metavar="SOURCE")
    concept_merge.add_argument("target", metavar="TARGET")
    concept_export = concept_commands.add_parser("export", help="export the concept table and the current graph's mappings")
    concept_export.add_argument("--include-retired", action="store_true",
                                help="also list mappings of nodes that left the current graph (retired_mappings)")
    concept_strict = concept_commands.add_parser(
        "strict", help="on: `graph` fails when the current graph has unmapped nodes; off: it only reports unmapped_nodes")
    concept_strict.add_argument("state", choices=("on", "off"))
    for command in (concept_add, concept_import):
        command.add_argument("--update", action="store_true", help="overwrite existing concepts whose content differs")

    for command in (graph, ask, record, observe, concept_add, concept_map, concept_import):
        command.add_argument("--input", type=Path, help="JSON file; read from stdin when omitted")

    brief = commands.add_parser("brief", help="the pre-answer status block: tiers for the concepts a message names, plus the active topic")
    brief.add_argument("--prompt", help="the user's message, verbatim")
    brief.add_argument("--topic", help="list only the tiers of the concepts this topic uses (before writing the second half of an answer)")
    brief.add_argument("--hook", action="store_true",
                       help="read a Claude Code hook JSON from stdin and print additionalContext; never exits 2 (which would block the prompt)")
    brief.add_argument("--json", action="store_true", help="print the full record: text, matched aliases and tier items")
    brief.add_argument("--recent-hours", type=float, default=6, help="a topic updated within this many hours counts as in progress; 0 disables topic continuation")
    brief.add_argument("--log", action="store_true",
                       help="write this brief to the briefs table, as a hook does, so that a later `feedback A` can find "
                            "its letter (a host without a hook needs this). Without --log or --hook the command is a preview")
    brief.add_argument("--no-log", action="store_true", help="never write to the briefs table (overrides --log and --hook)")
    brief.set_defaults(handler=brief_command)
    feedback = commands.add_parser("feedback", help="the user's correction of a brief: you assumed I knew this, or you over-explained")
    feedback.add_argument("targets", nargs="+", metavar="CONCEPT", help="concept IDs, or letters like A from the 当已知 lines of a brief")
    feedback.add_argument("--outcome", choices=("unclear", "verbose"), default="unclear",
                          help="unclear: it was assumed known but the user did not understand (default); verbose: it was explained but the user already knew it")
    feedback.add_argument("--note", help="the user's own words")
    feedback.set_defaults(handler=give_feedback)
    measure = commands.add_parser("measure", help="efficiency measures: evidence, spontaneous confusion, brief hits and feedback")
    measure.set_defaults(handler=measure_state)

    args, extra = parser.parse_known_args()
    if extra:
        hint = ""
        if any(token.split("=")[0] in ("--db", "--as-of") for token in extra):
            hint = " (--db and --as-of are global options: put them before the subcommand, e.g. `learning_state.py --db PATH show TOPIC`)"
        parser.error(f"unrecognized arguments: {' '.join(extra)}{hint}")
    concept_write = args.command == "concepts" and args.concepts_command in CONCEPT_WRITES
    write = args.command in ("graph", "ask", "record", "observe", "feedback") or concept_write
    args.now = datetime.now(timezone.utc).replace(microsecond=0)
    try:
        if args.as_of:
            if args.command not in ("show", "topics"):
                raise ValueError("--as-of applies to show and topics only")
            args.now = args.as_of
        if getattr(args, "topic", None) is not None:
            args.topic = identifier(args.topic, "topic ID")
        if args.command == "ask":
            args.round = identifier(args.round, "round ID")
        if args.command in ("record", "observe"):
            args.event = identifier(args.event, "event ID")
        if args.command == "observe" and args.occurred_at and args.occurred_at > args.now:
            raise ValueError("the answer time cannot be in the future")
        if write and hasattr(args, "input"):
            raw = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
            if not raw.strip():
                raise ValueError("expected a JSON payload on stdin or via --input")
            args.data = json.loads(raw)
        path = args.db.expanduser()
        # Read-only commands open the database read-only: they never create it, migrate it or add tables.
        # The brief log is written after the read connection closes (see the end of main); failing to log is fine.
        readonly = (args.command == "concepts" and not concept_write) or args.command in ("brief", "measure")
        if readonly:
            if not path.exists():
                raise ValueError(f"database does not exist: {path} "
                                 "(the first write command, such as `topics` or `graph`, creates it)")
            connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
        else:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            connection = sqlite3.connect(path, timeout=10)
        with closing(connection) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            if not readonly:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    db.executescript(SCHEMA)
                migrate(db)
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if write:
                    ensure_extension(db)
                result = args.handler(db, args)
    except Exception as error:
        if getattr(args, "hook", False):
            sys.exit(0)  # a hook must never block the user's message, and exit code 2 does exactly that
        if not isinstance(error, (OSError, ValueError, sqlite3.Error)):
            raise        # a genuine bug: keep the traceback
        parser.exit(2, f"learning_state: {explain(error, args.db.expanduser())}\n")
    if args.command == "brief":
        # Log only briefs that reach the model before an answer: hook mode, or --log from a host that fetches its own.
        # A plain --prompt is a preview and --topic a lookup. Logging them would inflate the hit-rate denominator and
        # could hand a later `feedback A` the letters of a brief the user never saw.
        if result["text"] and (args.log or args.hook) and not args.no_log and args.topic is None:
            brief_layer.log(args.db.expanduser(), args.now, result)
        print_brief(args, result)
    elif result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
