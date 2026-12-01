"""Shared test helpers: a sandboxed subprocess runner, CLI wrappers and a base TestCase.

Every subprocess runs with a throw-away HOME and without any DIALOGUE_LEARNING_* variable, so even a code
path that falls back to a default location lands in a temporary folder and never reaches a real state
directory. Tests never depend on a database snapshot or on anything outside the repository.
"""

import atexit
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / "learning_state.py"
CLAUDE_HOOK = ROOT / "hooks" / "claude_prompt_brief.py"
ANTIGRAVITY_HOOK = ROOT / "hooks" / "antigravity_brief.py"
CLAUDE_INSTALLER = ROOT / "scripts" / "hook.py"
ANTIGRAVITY_INSTALLER = ROOT / "scripts" / "antigravity_hook.py"
STATS = ROOT / "scripts" / "conversation_stats.py"
QUICKSTART = ROOT / "examples" / "quickstart.py"
RULES = ROOT / "rules"

# Generic concepts: a linear classifier, softmax and negative log-likelihood, plus a residual connection.
CONCEPTS = [
    {"id": "linear-score", "label": "A linear classifier scores each class",
     "definition": "s = Wx + b. One row of weights per class.",
     "aliases": ["linear classifier", "线性分类器"]},
    {"id": "softmax-normalize", "label": "Softmax turns scores into probabilities",
     "definition": "Exponentiate every score, then divide by the total.",
     "aliases": ["softmax", "归一化指数"], "requires": ["linear-score"]},
    {"id": "neg-log-likelihood", "label": "Negative log-likelihood",
     "definition": "-log p of the correct class.",
     "aliases": ["negative log-likelihood", "NLL", "cross-entropy", "交叉熵"], "requires": ["softmax-normalize"]},
]
RESIDUAL = {"id": "residual-addition", "label": "A residual adds the input back to the output",
            "definition": "y = x + F(x).",
            "aliases": ["residual connection", "skip connection", "残差连接"]}
TOPIC_T = {"title": "Softmax loss", "goal": "loss", "new_concepts": CONCEPTS, "nodes": [
    {"id": "scores", "label": "Linear scores", "requires": [], "concepts": ["linear-score"]},
    {"id": "softmax", "label": "Exponentiate, normalise", "requires": ["scores"], "concepts": ["softmax-normalize"]},
    {"id": "loss", "label": "Negative log loss", "requires": ["softmax"],
     "concepts": [{"id": "neg-log-likelihood", "weight": 0.7}, {"id": "softmax-normalize", "weight": 0.3}]},
]}
TOPIC_U = {"title": "Another topic", "goal": "z", "new_concepts": [RESIDUAL], "nodes": [
    {"id": "s", "label": "Softmax elsewhere", "requires": [], "concepts": ["softmax-normalize"]},
    {"id": "z", "label": "Residual addition", "requires": ["s"], "concepts": ["residual-addition"]},
]}

_HOME = tempfile.mkdtemp(prefix="dialogue-learning-test-home-")
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)


def sandbox_env(**extra):
    """The environment every subprocess gets: throw-away HOME, no DIALOGUE_LEARNING_* leftovers, no .pyc files."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("DIALOGUE_LEARNING_")}
    env.update(HOME=_HOME, PYTHONDONTWRITEBYTECODE="1")
    env.update(extra)
    return env


def run(script, *args, data=None, env=None):
    """Run a script and return the CompletedProcess (text mode, 60 s timeout)."""
    return subprocess.run([sys.executable, str(script), *args], input=data, capture_output=True, text=True,
                          timeout=60, env=sandbox_env(**(env or {})))


def cli(db, *args, payload=None):
    """Run learning_state.py against `db`; return its parsed JSON output (None when it prints nothing)."""
    result = run(SCRIPT, "--db", str(db), *args,
                 data=None if payload is None else json.dumps(payload, ensure_ascii=False))
    if result.returncode != 0:
        raise AssertionError(f"learning_state {' '.join(args)} exited {result.returncode}: {result.stderr}")
    return json.loads(result.stdout) if result.stdout.strip() else None


def cli_raw(db, *args, payload=None):
    """Like `cli`, but return the CompletedProcess so a test can assert on failures."""
    return run(SCRIPT, "--db", str(db), *args,
               data=None if payload is None else json.dumps(payload, ensure_ascii=False))


def observe(db, topic, event, items, at=None):
    return cli(db, "observe", topic, event, *(["--occurred-at", at] if at else []), payload=items)


def answer(node, kind, outcome, evidence, **extra):
    """One observation item. Self-reports carry no assistance field."""
    return dict({"node": node, "kind": kind, "source": "spontaneous", "outcome": outcome,
                 "assistance": "none" if kind != "self_report" else None, "evidence": evidence}, **extra)


def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def ago(**delta):
    """A UTC datetime `delta` before now, e.g. ago(days=3). Tests use relative times so they never depend on today's date."""
    return now() - timedelta(**delta)


def iso(moment):
    return moment.isoformat(timespec="seconds")


class TempDirTestCase(unittest.TestCase):
    """A test case with a fresh temporary directory per test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)


class Base(TempDirTestCase):
    """Two topics, `t` (softmax loss) and `u` (residual addition), sharing the concept `softmax-normalize`."""

    def setUp(self):
        super().setUp()
        self.db_path = self.dir / "s.sqlite3"
        cli(self.db_path, "graph", "t", "--revision", "0", payload=TOPIC_T)
        cli(self.db_path, "graph", "u", "--revision", "0", payload=TOPIC_U)
        self.touch("u", seconds_ago=3600)   # `t` is the topic in progress; tests that need `u` touch it themselves

    def touch(self, topic, seconds_ago=0):
        """Set a topic's update time `seconds_ago` seconds back; this decides which topic counts as in progress."""
        at = (now() - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")
        with closing(connect(self.db_path)) as db, db:
            db.execute("UPDATE topics SET updated_at = ? WHERE id = ?", (at, topic))

    def rows(self, sql):
        with closing(connect(self.db_path)) as db:
            return db.execute(sql).fetchall()

    def tiers(self, *ids, at=None):
        from dialogue_learning import belief
        with closing(connect(self.db_path)) as db:
            return belief.tiers(db, at or now(), list(ids))

    def brief(self, message=None, topic=None, at=None, recent_hours=0):
        from dialogue_learning import brief
        with closing(connect(self.db_path)) as db:
            return brief.generate(db, at or now(), message=message, topic=topic, recent_hours=recent_hours)
