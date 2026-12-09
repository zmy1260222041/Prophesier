"""Shared read queries on the state database.

The CLI commands and the pre-answer brief both use these. They live in their own module to avoid a
circular import: `learning_state.py` is the entry point and needs `brief`, `brief` needs these queries.
"""

import json
import os
from contextlib import closing
from datetime import timedelta
from pathlib import Path

DB_ENV = "DIALOGUE_LEARNING_DB"
DEFAULT_DB_NAME = ".local/share/dialogue-learning/state.sqlite3"


def default_db_path():
    """Database used when no explicit path is given.

    `$DIALOGUE_LEARNING_DB` if set, else `~/.local/share/dialogue-learning/state.sqlite3`. The CLI and
    both hooks resolve the path the same way, so setting the variable once keeps them in agreement.
    """
    return Path(os.environ.get(DB_ENV) or Path.home() / DEFAULT_DB_NAME).expanduser()


def database_summary(path=None):
    """One line for installer `status` output: where the database is and what it holds (read-only; never creates it)."""
    path = Path(path) if path else default_db_path()
    if not path.exists():
        return (f"{path}: not created yet. The first write command (`topics`, `graph`, ...) creates it, "
                "and the hook stays silent until then.")
    try:
        # Imported here, not at the top: the installers and `doctor` import this module and must work, and explain,
        # on a Python that was built without SQLite.
        import sqlite3
    except ImportError:
        return f"{path}: cannot be read by this Python (it has no sqlite3 module; run `doctor` for the fix)"
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
            def count(table):
                try:
                    return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                except sqlite3.Error:
                    return 0
            return (f"{path}: {count('topics')} topics, {count('concepts')} concepts, "
                    f"{count('briefs')} briefs logged")
    except sqlite3.Error as error:
        return f"{path}: cannot be read ({error})"


def timestamp(now):
    return now.isoformat(timespec="seconds")


def get_topic(db, topic):
    row = db.execute("SELECT * FROM topics WHERE id = ?", (topic,)).fetchone()
    if row is None:
        raise ValueError(f"unknown topic {topic}; list topics with `topics`")
    return dict(row)


def open_round(db, topic, now):
    """The latest check round of the current graph revision that still has unanswered questions."""
    row = db.execute(
        "SELECT id, questions FROM rounds WHERE topic = ? AND revision = ? ORDER BY seq DESC LIMIT 1",
        (topic["id"], topic["revision"]),
    ).fetchone()
    if row is None:
        return None

    answered = {
        item["node"] for item in db.execute(
            "SELECT node FROM assessments WHERE topic = ? AND round = ? AND assessed_at <= ?",
            (topic["id"], row["id"], timestamp(now)),
        )
    }
    pending = [
        dict(question, number=number)
        for number, question in enumerate(json.loads(row["questions"]), start=1)
        if question["node"] not in answered
    ]
    return {"id": row["id"], "questions": pending} if pending else None


def evidence_by_node(db, now, topic=None, include_retired=False):
    """{(topic, node): [assessment events in time order]}, optionally including nodes retired from the graph."""
    query = """SELECT a.seq, a.topic, a.node, a.status, a.evidence, a.next_check, a.assessed_at, a.observation
               FROM assessments a JOIN nodes n ON n.topic = a.topic AND n.id = a.node
               WHERE """ + ("" if include_retired else "n.position IS NOT NULL AND ") + "a.assessed_at <= ?"
    params = (timestamp(now),)
    if topic is not None:
        query += " AND a.topic = ?"
        params += (topic,)
    histories = {}
    for row in db.execute(query + " ORDER BY a.assessed_at, a.seq", params):
        event = dict(row)
        event["observation"] = json.loads(event["observation"]) if event["observation"] else None
        histories.setdefault((event["topic"], event["node"]), []).append(event)
    return histories


def recently_updated_topic(db, now, hours):
    """The most recently updated topic, if it was updated within the last `hours` hours; else None."""
    row = db.execute("SELECT * FROM topics ORDER BY updated_at DESC, rowid DESC LIMIT 1").fetchone()
    if row is None:
        return None
    return dict(row) if timestamp(now - timedelta(hours=hours)) <= row["updated_at"] else None
