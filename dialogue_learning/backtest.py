"""Backtest set: the first independent attempt at every node in the current graph.

A first independent attempt is the cleanest label for "did the user already know this?": nobody has
explained the node yet, so the outcome is not contaminated by the harness's own teaching. Any future
probability estimate of P(known) must predict each attempt using only the data from before it, and be
scored against these labels (Brier score). `learning_state.py measure` already reports the two trivial
baselines: always predict the observed correct rate, and the current rule "no evidence means unknown".

Standalone use (read-only): `python3 -m dialogue_learning.backtest --db path/to/state.sqlite3 --list`
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .state import default_db_path

EFFECTIVE_KINDS = ("explain", "apply", "transfer")


def first_independent_attempts(db):
    """Time-ordered records: seq, topic, node, event, assessed_at, kind, outcome, correct.

    Only nodes in the current graph count, and only structured observations whose kind is
    explain / apply / transfer with assistance == "none".
    """
    rows = db.execute(
        """SELECT a.seq, a.topic, a.node, a.event, a.assessed_at, a.observation
           FROM assessments a JOIN nodes n ON n.topic = a.topic AND n.id = a.node
           WHERE n.position IS NOT NULL AND a.observation IS NOT NULL
           ORDER BY a.assessed_at, a.seq"""
    )
    seen = set()
    attempts = []
    for seq, topic, node, event, assessed_at, observation in rows:
        observation = json.loads(observation)
        if observation.get("kind") not in EFFECTIVE_KINDS or observation.get("assistance") != "none":
            continue
        if (topic, node) in seen:
            continue
        seen.add((topic, node))
        attempts.append({
            "seq": seq, "topic": topic, "node": node, "event": event, "assessed_at": assessed_at,
            "kind": observation["kind"], "outcome": observation["outcome"],
            "correct": observation["outcome"] == "correct",
        })
    return attempts


def brier(predictions, outcomes):
    pairs = list(zip(predictions, outcomes))
    return sum((p - float(y)) ** 2 for p, y in pairs) / len(pairs) if pairs else None


def summary(attempts):
    outcomes = [a["correct"] for a in attempts]
    n = len(outcomes)
    rate = sum(outcomes) / n if n else None
    counts = {}
    for attempt in attempts:
        counts[attempt["outcome"]] = counts.get(attempt["outcome"], 0) + 1
    return {
        "attempts": n,
        "outcomes": counts,
        "correct_rate": round(rate, 4) if rate is not None else None,
        # Constant baseline: predict the same correct rate for every node (known only in hindsight,
        # so it is a lower bound to beat).
        "brier_constant_rate": round(brier([rate] * n, outcomes), 4) if n else None,
        # Current rule: no evidence means the user does not know, i.e. predict 0.
        "brier_assume_unknown": round(brier([0.0] * n, outcomes), 4) if n else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Extract the first-independent-attempt backtest set")
    parser.add_argument("--db", type=Path, default=default_db_path())
    parser.add_argument("--list", action="store_true", help="also print every record")
    args = parser.parse_args()
    uri = f"{args.db.expanduser().resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        attempts = first_independent_attempts(db)
    result = summary(attempts)
    if args.list:
        result["records"] = attempts
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
