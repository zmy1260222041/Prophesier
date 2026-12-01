"""Core state: schema compatibility, graphs, check questions, evidence, node status, mastery, backtest, paths."""

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import (ROOT, SCRIPT, TOPIC_T, TempDirTestCase, ago, answer, cli, cli_raw, connect, iso, observe, run,  # noqa: E402
                     sandbox_env)

from dialogue_learning import backtest  # noqa: E402
from dialogue_learning.state import default_db_path  # noqa: E402
from learning_mastery import DECAY, FACTOR, estimate_mastery, observation_status  # noqa: E402

CHAIN = {"title": "A chain", "goal": "c", "nodes": [
    {"id": "a", "label": "A", "requires": []},
    {"id": "b", "label": "B", "requires": ["a"]},
    {"id": "c", "label": "C", "requires": ["b"]},
]}
BASELINE_COLUMNS = {
    "topics": ("id", "title", "goal", "revision", "updated_at"),
    "nodes": ("topic", "id", "label", "prerequisites", "position"),
    "rounds": ("seq", "topic", "id", "revision", "questions"),
    "assessments": ("seq", "topic", "node", "event", "round", "status", "evidence", "next_check", "assessed_at",
                    "observation"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SchemaCompatTest(TempDirTestCase):
    """The extension must stay invisible to a reader that only knows the core schema (version 2)."""

    def test_extension_never_bumps_user_version(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        with closing(connect(db)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 2)
            self.assertEqual(conn.execute("SELECT value FROM meta WHERE key = 'ext_version'").fetchone()[0], "1")
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            views = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'view'")}
        self.assertTrue({"topics", "nodes", "rounds", "assessments", "meta", "concepts", "node_concepts",
                         "concept_prereqs", "concept_evidence", "briefs"} <= tables)
        self.assertIn("current_nodes", views)

    def test_core_tables_keep_every_baseline_column(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        with closing(connect(db)) as conn:
            for table, columns in BASELINE_COLUMNS.items():
                present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                self.assertTrue(set(columns) <= present, table)
                conn.execute(f"SELECT {', '.join(columns)} FROM {table}").fetchall()   # an old reader's query still works
            self.assertIn("assumed", {row["name"] for row in conn.execute("PRAGMA table_info(rounds)")})
            conn.execute("SELECT * FROM current_nodes").fetchall()

    def test_version_1_database_is_migrated_in_place(self):
        import learning_state
        path = self.dir / "old.sqlite3"
        v1 = learning_state.SCHEMA.replace("    observation TEXT,\n", "").replace("user_version = 2", "user_version = 1")
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript(v1)
            conn.execute("INSERT INTO topics VALUES ('old', 'Old topic', NULL, 1, '2026-01-01T00:00:00+00:00')")
            conn.execute("INSERT INTO nodes VALUES ('old', 'n', 'N', '[]', 0)")
            conn.execute("INSERT INTO assessments (topic, node, event, status, evidence, assessed_at) "
                         "VALUES ('old', 'n', 'e1', 'verified', 'kept', '2026-01-01T00:00:00+00:00')")
            conn.commit()
        topics = cli(path, "topics")
        self.assertEqual(topics["topics"][0]["id"], "old")
        with closing(connect(path)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 2)
            self.assertIn("observation", {row["name"] for row in conn.execute("PRAGMA table_info(assessments)")})
            self.assertEqual(conn.execute("SELECT evidence FROM assessments").fetchone()[0], "kept")

    def test_unknown_database_version_is_refused(self):
        path = self.dir / "future.sqlite3"
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA user_version = 7")
        result = cli_raw(path, "topics")
        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot read database version 7", result.stderr)

    def test_topics_creates_an_empty_database_on_first_use(self):
        db = self.dir / "nested" / "state.sqlite3"            # the folder does not exist yet either
        result = cli(db, "topics")
        self.assertEqual((result["total"], result["topics"]), (0, []))
        with closing(connect(db)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 2)
            self.assertIsNone(conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'concepts'").fetchone())

    def test_read_commands_never_create_a_database(self):
        missing = self.dir / "none.sqlite3"
        for args in (("brief", "--prompt", "softmax"), ("measure",), ("concepts", "search", "softmax"),
                     ("concepts", "show"), ("concepts", "export")):
            result = cli_raw(missing, *args)
            self.assertEqual(result.returncode, 2, args)
            self.assertIn("database does not exist", result.stderr)
        self.assertFalse(missing.exists())

    def test_read_commands_leave_an_existing_database_byte_identical(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        before = sha256(db)
        for args in (("concepts", "export"), ("concepts", "search", "softmax"), ("concepts", "show"), ("measure",)):
            cli(db, *args)
        self.assertEqual(cli_raw(db, "brief", "--prompt", "softmax", "--no-log").returncode, 0)
        self.assertEqual(sha256(db), before)

    def test_database_without_the_extension_reads_as_empty(self):
        import learning_state
        path = self.dir / "core-only.sqlite3"
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript(learning_state.SCHEMA)
            conn.execute("INSERT INTO topics VALUES ('t', 'T', NULL, 1, '2026-01-01T00:00:00+00:00')")
            conn.execute("INSERT INTO nodes VALUES ('t', 'a', 'A', '[]', 0)")
            conn.commit()
        self.assertEqual(cli(path, "concepts", "search", "softmax")["concepts"], [])
        self.assertEqual(cli(path, "concepts", "show")["unmapped_nodes"], 1)
        self.assertEqual(cli_raw(path, "brief", "--prompt", "softmax").stdout, "")
        with closing(connect(path)) as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'concepts'").fetchone())
        cli(path, "concepts", "add", payload=[{"id": "softmax-normalize", "label": "S", "definition": "d",
                                               "aliases": ["softmax"]}])            # a write command adds the tables
        self.assertEqual(cli(path, "show", "t")["total"], 1)                         # and the core still reads fine


class GraphTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.db = self.dir / "s.sqlite3"

    def graph(self, payload, *flags, topic="t"):
        return cli_raw(self.db, "graph", topic, *flags, payload=payload)

    def test_nodes_are_stored_prerequisites_first(self):
        shuffled = dict(CHAIN, nodes=list(reversed(CHAIN["nodes"])))
        shown = cli(self.db, "graph", "t", "--revision", "0", payload=shuffled)
        self.assertEqual([node["id"] for node in shown["nodes"]], ["a", "b", "c"])
        self.assertEqual(shown["revision"], 1)
        self.assertEqual(shown["nodes"][2]["requires"], ["b"])

    def test_invalid_graphs_are_rejected_with_a_reason(self):
        def nodes(*items):
            return [{"id": i, "label": i.upper(), "requires": list(r)} for i, r in items]

        cases = {
            "prerequisites form a cycle": {"title": "x", "goal": "a", "nodes": nodes(("a", ["b"]), ("b", ["a"]))},
            "do not exist": {"title": "x", "goal": "a", "nodes": nodes(("a", ["ghost"]))},
            "duplicate node a": {"title": "x", "goal": "a", "nodes": nodes(("a", []), ("a", []))},
            "must be an ID of lowercase": {"title": "x", "goal": None, "nodes": [{"id": "Bad ID", "label": "x"}]},
            "is not in the graph": {"title": "x", "goal": "zzz", "nodes": nodes(("a", []))},
            "do not lead to the goal a": {"title": "x", "goal": "a", "nodes": nodes(("a", []), ("lonely", []))},
            "graph needs a JSON object": {"title": "x", "nodes": nodes(("a", []))},
            "at least one object": {"title": "x", "goal": None, "nodes": []},
            "lists a prerequisite twice": {"title": "x", "goal": "b", "nodes": nodes(("a", []), ("b", ["a", "a"]))},
        }
        for reason, payload in cases.items():
            with self.subTest(reason=reason):
                result = self.graph(payload, "--revision", "0")
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn(reason, result.stderr)
        self.assertEqual(cli(self.db, "topics")["topics"], [], "a rejected graph leaves nothing behind")

    def test_empty_payload_gets_a_helpful_error(self):
        result = run(SCRIPT, "--db", str(self.db), "graph", "t", data="")
        self.assertEqual(result.returncode, 2)
        self.assertIn("expected a JSON payload", result.stderr)

    def test_a_misspelt_field_is_reported_and_the_repair_loop_works(self):
        concept = {"id": "softmax-normalize", "label": "Softmax", "definition": "Exponentiate, normalise.",
                   "aliases": ["softmax"]}
        typo = {"title": "T", "goal": "a", "new_concept": [concept],
                "nodes": [{"id": "a", "label": "A", "requires": [], "concept": ["softmax-normalize"]}]}
        first = self.graph(typo, "--revision", "0")
        self.assertEqual(first.returncode, 0, "unknown fields are tolerated, not fatal")
        self.assertIn("did you mean concepts?", first.stderr)
        self.assertIn("did you mean new_concepts?", first.stderr)
        result = json.loads(first.stdout)
        self.assertEqual(result["ignored_fields"], {"(graph)": ["new_concept"], "a": ["concept"]})
        self.assertEqual(result["unmapped_nodes"], ["a"], "the node was saved without concepts")
        fixed = {"title": "T", "goal": "a", "new_concepts": [concept],
                 "nodes": [{"id": "a", "label": "A", "requires": [], "concepts": ["softmax-normalize"]}]}
        repaired = self.graph(fixed, "--revision", str(result["revision"]))
        self.assertEqual(repaired.returncode, 0, repaired.stderr)
        again = json.loads(repaired.stdout)
        self.assertEqual((again["unmapped_nodes"], again["revision"]), ([], result["revision"]))
        self.assertNotIn("ignored_fields", again, "a clean payload reports nothing")
        self.assertEqual(repaired.stderr, "")

    def test_goal_null_is_open_ended_exploration(self):
        shown = cli(self.db, "graph", "t", "--revision", "0", payload=dict(CHAIN, goal=None))
        self.assertIsNone(shown["goal_ready"])
        self.assertEqual((shown["ready"], shown["can_advance"], shown["all_verified"]), ([], False, False))

    def test_revisions_make_stale_writes_fail_and_retries_idempotent(self):
        cli(self.db, "graph", "t", "--revision", "0", payload=CHAIN)
        retry = cli(self.db, "graph", "t", "--revision", "0", payload=CHAIN)    # identical, stale: harmless
        self.assertEqual(retry["revision"], 1)
        extended = dict(CHAIN, goal="d", nodes=CHAIN["nodes"] + [{"id": "d", "label": "D", "requires": ["c"]}])
        stale = self.graph(extended, "--revision", "0")
        self.assertEqual(stale.returncode, 2)
        self.assertIn("revision 1", stale.stderr)
        self.assertEqual(cli(self.db, "graph", "t", "--revision", "1", payload=extended)["revision"], 2)

    def test_dropping_a_node_retires_it_but_keeps_its_history(self):
        cli(self.db, "graph", "t", "--revision", "0", payload=CHAIN)
        observe(self.db, "t", "e1", [answer("a", "explain", "correct", "explained")])
        smaller = {"title": "A chain", "goal": "c", "nodes": [{"id": "b", "label": "B", "requires": []},
                                                              {"id": "c", "label": "C", "requires": ["b"]}]}
        shown = cli(self.db, "graph", "t", "--revision", "1", payload=smaller)
        self.assertEqual([node["id"] for node in shown["nodes"]], ["b", "c"])
        history = cli(self.db, "history", "t")["assessments"]
        self.assertEqual([item["node"] for item in history], ["a"])


class AskTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.db = self.dir / "s.sqlite3"
        cli(self.db, "graph", "t", "--revision", "0", payload=CHAIN)

    def ask(self, round_id, questions, *flags):
        return cli_raw(self.db, "ask", "t", round_id, *flags, payload=questions)

    def test_a_round_has_one_to_three_questions_about_distinct_nodes(self):
        q = lambda node: {"node": node, "prompt": f"Question about {node}?"}  # noqa: E731
        too_many = self.ask("r1", [q("a"), q("b"), q("c"), q("a")])
        same_node = self.ask("r1", [q("a"), q("a")])
        outside = self.ask("r1", [q("ghost")])
        for result, reason in ((too_many, "1-3 questions"), (same_node, "1-3 questions"), (outside, "outside the current graph")):
            self.assertEqual(result.returncode, 2)
            self.assertIn(reason, result.stderr)
        shown = json.loads(self.ask("r1", [q("a"), q("b")]).stdout)
        self.assertEqual([item["number"] for item in shown["open_round"]["questions"]], [1, 2])

    def test_same_round_is_idempotent_but_cannot_be_reused_for_other_questions(self):
        question = [{"node": "a", "prompt": "What is A?"}]
        self.assertEqual(self.ask("r1", question).returncode, 0)
        self.assertEqual(self.ask("r1", question).returncode, 0)
        reused = self.ask("r1", [{"node": "b", "prompt": "What is B?"}])
        self.assertEqual(reused.returncode, 2)
        self.assertIn("already used for different questions", reused.stderr)

    def test_unanswered_questions_block_a_new_round_unless_replaced(self):
        self.ask("r1", [{"node": "a", "prompt": "What is A?"}])
        blocked = self.ask("r2", [{"node": "b", "prompt": "What is B?"}])
        self.assertEqual(blocked.returncode, 2)
        self.assertIn("still has unanswered questions", blocked.stderr)
        self.assertEqual(self.ask("r2", [{"node": "b", "prompt": "What is B?"}], "--replace").returncode, 0)
        observe(self.db, "t", "m1", [dict(answer("b", "explain", "correct", "ok"), round="r2", source="prompted")])
        self.assertIsNone(cli(self.db, "show", "t", "--summary")["open_round"], "answered round is closed")
        self.assertEqual(self.ask("r3", [{"node": "c", "prompt": "What is C?"}]).returncode, 0)


class ObserveTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.db = self.dir / "s.sqlite3"
        cli(self.db, "graph", "t", "--revision", "0", payload=CHAIN)
        cli(self.db, "ask", "t", "r1", payload=[{"node": "a", "prompt": "What is A?"}])

    def post(self, event, items, *flags):
        return cli_raw(self.db, "observe", "t", event, *flags, payload=items)

    def status_of(self, node):
        return {n["id"]: n for n in cli(self.db, "show", "t")["nodes"]}[node]["status"]

    def test_status_is_derived_from_what_the_user_showed(self):
        cases = [("explain", "correct", "none", "verified"), ("apply", "correct", "none", "verified"),
                 ("transfer", "correct", "none", "verified"), ("explain", "correct", "hinted", "self_reported"),
                 ("apply", "correct", "shown", "self_reported"), ("explain", "partial", "none", "partial"),
                 ("apply", "incorrect", "none", "unclear"), ("self_report", "understood", None, "self_reported"),
                 ("self_report", "unclear", None, "unclear")]
        for kind, outcome, assistance, expected in cases:
            with self.subTest(kind=kind, outcome=outcome, assistance=assistance):
                self.assertEqual(observation_status({"kind": kind, "outcome": outcome, "assistance": assistance}), expected)
        self.assertEqual(observation_status({"kind": "mention", "outcome": None, "assistance": None}), "unknown")

    def test_cli_applies_the_same_rules_and_a_claim_never_verifies(self):
        self.assertEqual(self.post("e1", [answer("a", "self_report", "understood", "said got it")]).returncode, 0)
        self.assertEqual(self.status_of("a"), "self_reported")
        self.assertEqual(self.post("e2", [answer("a", "explain", "correct", "right after a hint", assistance="hinted")]).returncode, 0)
        self.assertEqual(self.status_of("a"), "self_reported")
        self.assertEqual(self.post("e3", [answer("a", "explain", "correct", "own words")]).returncode, 0)
        self.assertEqual(self.status_of("a"), "verified")
        self.assertEqual(self.post("e4", [answer("a", "explain", "partial", "missed one step")]).returncode, 0)
        self.assertEqual(self.status_of("a"), "partial")

    def test_malformed_observations_are_rejected_with_a_reason(self):
        base = {"node": "a", "evidence": "x"}
        cases = {
            "invalid kind": dict(base, kind="guess", outcome="correct", assistance="none"),
            "must state assistance": dict(base, kind="explain", outcome="correct"),
            "takes no assistance field": dict(base, kind="self_report", outcome="understood", assistance="none"),
            "does not match kind": dict(base, kind="self_report", outcome="correct"),
            "computes the status": dict(base, kind="explain", outcome="correct", assistance="none", status="verified"),
            "not registered": dict(base, node="ghost", kind="explain", outcome="correct", assistance="none"),
            "has no question about node": dict(base, node="b", kind="explain", outcome="correct", assistance="none",
                                               round="r1"),
            "must be prompted": dict(base, kind="explain", outcome="correct", assistance="none", round="r1",
                                     source="spontaneous"),
            "bare mention": dict(base, kind="mention", round="r1"),
        }
        for reason, item in cases.items():
            with self.subTest(reason=reason):
                result = self.post("bad", [item])
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn(reason, result.stderr)
        twice = self.post("bad", [answer("a", "explain", "correct", "x"), answer("a", "apply", "correct", "y")])
        self.assertIn("only once", twice.stderr)
        self.assertEqual(cli(self.db, "history", "t")["assessments"], [], "rejected messages leave no evidence")

    def test_an_event_can_be_retried_but_not_reused(self):
        item = [answer("a", "explain", "correct", "own words")]
        self.assertEqual(self.post("e1", item).returncode, 0)
        self.assertEqual(self.post("e1", item).returncode, 0)
        self.assertEqual(len(cli(self.db, "history", "t")["assessments"]), 1, "a retry writes nothing twice")
        other = self.post("e1", [answer("a", "explain", "partial", "different")])
        self.assertEqual(other.returncode, 2)
        self.assertIn("already used for a different record", other.stderr)
        shifted = self.post("e1", item, "--occurred-at", iso(ago(days=1)))
        self.assertEqual(shifted.returncode, 2)

    def test_occurred_at_must_be_a_past_time_with_a_timezone(self):
        item = [answer("a", "explain", "correct", "own words")]
        future = self.post("e1", item, "--occurred-at", iso(ago(days=-1)))
        self.assertEqual(future.returncode, 2)
        self.assertIn("cannot be in the future", future.stderr)
        naive = self.post("e1", item, "--occurred-at", "2020-01-01T00:00:00")
        self.assertEqual(naive.returncode, 2)
        self.assertIn("ISO 8601", naive.stderr)
        when = ago(days=5)
        self.assertEqual(self.post("e2", item, "--occurred-at", iso(when)).returncode, 0)
        self.assertEqual(cli(self.db, "history", "t")["assessments"][0]["assessed_at"], iso(when))

    def test_answering_a_round_attributes_the_answer_and_closes_it(self):
        self.assertEqual(cli(self.db, "show", "t", "--summary")["open_round"]["id"], "r1")
        done = self.post("m1", [dict(answer("a", "apply", "correct", "worked it"), round="r1", source="prompted")])
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIsNone(cli(self.db, "show", "t", "--summary")["open_round"])
        record = cli(self.db, "history", "t", "a")["assessments"][0]
        self.assertEqual((record["round"], record["observation"]["source"]), ("r1", "prompted"))

    def test_legacy_record_writes_a_status_directly(self):
        written = cli_raw(self.db, "record", "t", "e1", payload=[{"node": "a", "status": "verified", "evidence": "x"}])
        self.assertEqual(written.returncode, 0, written.stderr)
        self.assertEqual(self.status_of("a"), "verified")
        invalid = cli_raw(self.db, "record", "t", "e2", payload=[{"node": "a", "status": "mastered", "evidence": "x"}])
        self.assertIn("invalid status", invalid.stderr)


class DescribeTest(TempDirTestCase):
    """`show`: what is ready, what is a gap, when verified knowledge falls due."""

    def setUp(self):
        super().setUp()
        self.db = self.dir / "s.sqlite3"
        cli(self.db, "graph", "t", "--revision", "0", payload=CHAIN)

    def show(self, as_of=None):
        flags = ["--as-of", iso(as_of)] if as_of else []
        return cli(self.db, *flags, "show", "t")

    def test_next_steps_follow_the_prerequisite_chain(self):
        observe(self.db, "t", "e1", [answer("a", "explain", "correct", "own words")], at=iso(ago(days=1)))
        shown = self.show()
        self.assertEqual((shown["ready"], shown["gaps"], shown["unresolved"]), (["b"], ["b", "c"], ["b", "c"]))
        self.assertEqual((shown["goal_ready"], shown["can_advance"], shown["all_verified"]), (False, False, False))
        nodes = {node["id"]: node for node in shown["nodes"]}
        self.assertEqual(nodes["c"]["blocked_by"], ["b"])
        self.assertEqual((nodes["a"]["display_status"], nodes["a"]["understood"]), ("已清楚", True))
        self.assertEqual(shown["counts"]["verified"], 1)

    def test_everything_verified_makes_the_goal_ready_and_allows_advancing(self):
        for index, node in enumerate("abc"):
            observe(self.db, "t", f"e{index}", [answer(node, "explain", "correct", "own words")],
                    at=iso(ago(hours=3 - index)))
        shown = self.show()
        self.assertEqual((shown["goal_ready"], shown["can_advance"], shown["all_verified"]), (True, True, True))
        self.assertEqual((shown["ready"], shown["gaps"]), ([], []))

    def test_verified_knowledge_becomes_review_due_but_still_unblocks_what_depends_on_it(self):
        observe(self.db, "t", "e1", [answer("a", "explain", "correct", "own words")], at=iso(ago(days=2)))
        later = self.show(as_of=ago(days=2) + timedelta(days=30))
        self.assertEqual(later["review_due"], ["a"])
        self.assertEqual((later["gaps"], later["unresolved"]), (["b", "c"], ["a", "b", "c"]))
        self.assertEqual(later["ready"], ["a", "b"], "a due review is a candidate, and b is not blocked by it")
        node = {n["id"]: n for n in later["nodes"]}["a"]
        self.assertEqual((node["status"], node["display_status"]), ("review_due", "待复查"))

    def test_topics_lists_counts_per_topic(self):
        observe(self.db, "t", "e1", [answer("a", "explain", "correct", "own words")])
        listing = cli(self.db, "topics")
        self.assertEqual((listing["total"], listing["counts"]["verified"]), (3, 1))
        self.assertEqual(listing["topics"][0]["counts"]["verified"], 1)

    def test_as_of_is_limited_to_show_and_topics(self):
        result = cli_raw(self.db, "--as-of", iso(ago(days=1)), "history", "t")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--as-of applies to show and topics only", result.stderr)
        self.assertEqual(self.show(as_of=ago(days=3))["counts"]["unknown"], 3)


def event(status, at, kind="explain", outcome="correct", assistance="none", source="spontaneous", evidence="x"):
    observation = {"kind": kind, "outcome": outcome, "assistance": assistance, "source": source}
    return {"status": status, "assessed_at": at.isoformat(), "observation": observation, "evidence": evidence,
            "next_check": None, "seq": 1}


class MasteryTest(unittest.TestCase):
    """The memory model in learning_mastery: initial stability by evidence strength, spacing, resets, due dates."""

    T0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    def at(self, days=0.0, hours=0.0):
        return self.T0 + timedelta(days=days, hours=hours)

    def test_no_evidence_means_unknown(self):
        state = estimate_mastery([], self.at(1))
        self.assertEqual((state["status"], state["evidence"]), ("unknown", None))
        self.assertEqual(state["mastery"]["reason"], "no_evidence")

    def test_initial_stability_depends_on_the_kind_of_evidence(self):
        for kind, days in (("explain", 7.0), ("apply", 10.0), ("transfer", 14.0)):
            with self.subTest(kind=kind):
                mastery = estimate_mastery([event("verified", self.T0, kind=kind)], self.at(1))["mastery"]
                self.assertEqual(mastery["stability_days"], days)

    def test_verified_knowledge_is_due_after_its_stability(self):
        events = [event("verified", self.T0)]
        before = estimate_mastery(events, self.at(6.9))
        self.assertEqual(before["status"], "verified")
        self.assertTrue(0.9 < before["mastery"]["retrievability"] < 1)
        due = estimate_mastery(events, self.at(7))
        self.assertEqual((due["status"], due["mastery"]["reason"]), ("review_due", "review_due"))
        self.assertAlmostEqual(due["mastery"]["retrievability"], 0.9, places=4)   # R(S) = 90 % by construction

    def test_forgetting_curve_constants_match_fsrs6_shape(self):
        self.assertAlmostEqual((1 + FACTOR) ** (-DECAY), 0.9, places=9)

    def test_a_spaced_repeat_lengthens_the_interval_a_same_day_repeat_does_not(self):
        spaced = estimate_mastery([event("verified", self.T0), event("verified", self.at(7))], self.at(8))["mastery"]
        self.assertGreater(spaced["stability_days"], 7)
        self.assertEqual(spaced["independent_successes"], 2)
        same_day = estimate_mastery([event("verified", self.T0), event("verified", self.at(hours=2))], self.at(1))["mastery"]
        self.assertEqual(same_day["stability_days"], 7.0)

    def test_stronger_evidence_on_the_same_day_upgrades_the_interval(self):
        events = [event("verified", self.T0, kind="explain"), event("verified", self.at(hours=2), kind="transfer")]
        mastery = estimate_mastery(events, self.at(1))["mastery"]
        self.assertEqual((mastery["stability_days"], mastery["transfer_successes"]), (14.0, 1))

    def test_a_later_mistake_resets_the_memory_model(self):
        events = [event("verified", self.T0), event("partial", self.at(2), outcome="partial")]
        state = estimate_mastery(events, self.at(3))
        self.assertEqual((state["status"], state["mastery"]["reason"]), ("partial", "partial"))
        self.assertIsNone(state["mastery"]["review_due_at"])

    def test_weak_evidence_never_looks_like_verification(self):
        claim = estimate_mastery([event("self_reported", self.T0, kind="self_report", outcome="understood", assistance=None)], self.at(1))
        self.assertEqual((claim["status"], claim["mastery"]["reason"]), ("self_reported", "self_reported"))
        assisted = estimate_mastery([event("self_reported", self.T0, assistance="hinted")], self.at(1))
        self.assertEqual((assisted["status"], assisted["mastery"]["reason"]), ("self_reported", "assisted"))
        self.assertIsNone(assisted["mastery"]["stability_days"])

    def test_a_mention_alone_is_recorded_but_proves_nothing(self):
        mention = event("unknown", self.T0, kind="mention", outcome=None, assistance=None)
        state = estimate_mastery([mention], self.at(1))
        self.assertEqual((state["status"], state["mastery"]["reason"]), ("unknown", "mention_only"))
        self.assertEqual(state["mastery"]["spontaneous_mentions"], 1)


class BacktestTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.db = self.dir / "s.sqlite3"
        cli(self.db, "graph", "t", "--revision", "0", payload={"title": "T", "goal": "b", "nodes": [
            {"id": "a", "label": "A", "requires": []}, {"id": "b", "label": "B", "requires": ["a"]}]})
        steps = [("e1", 4, answer("a", "explain", "correct", "x", assistance="shown")),
                 ("e2", 3, answer("a", "apply", "partial", "x")),
                 ("e3", 2, answer("a", "explain", "correct", "x")),
                 ("e4", 1, answer("b", "transfer", "correct", "x"))]
        for event_id, days, item in steps:
            observe(self.db, "t", event_id, [item], at=iso(ago(days=days)))

    def test_only_the_first_independent_attempt_per_node_counts(self):
        with closing(connect(self.db)) as conn:
            attempts = backtest.first_independent_attempts(conn)
        self.assertEqual([(a["node"], a["outcome"]) for a in attempts], [("a", "partial"), ("b", "correct")])
        result = backtest.summary(attempts)
        self.assertEqual((result["correct_rate"], result["brier_constant_rate"], result["brier_assume_unknown"]),
                         (0.5, 0.25, 0.5))

    def test_brier_score(self):
        self.assertAlmostEqual(backtest.brier([0.7, 0.7], [True, False]), (0.09 + 0.49) / 2)
        self.assertIsNone(backtest.brier([], []))

    def test_measure_reports_the_same_attempts(self):
        self.assertEqual(cli(self.db, "measure")["first_attempts"]["attempts"], 2)

    def test_module_runs_standalone_and_read_only(self):
        before = sha256(self.db)
        result = subprocess.run([sys.executable, "-m", "dialogue_learning.backtest", "--db", str(self.db), "--list"],
                                capture_output=True, text=True, cwd=ROOT, env=sandbox_env(), timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)["records"]), 2)
        self.assertEqual(sha256(self.db), before)


class DatabasePathTest(TempDirTestCase):
    def test_environment_variable_beats_the_home_default(self):
        target = self.dir / "chosen.sqlite3"
        with mock.patch.dict(os.environ, {"DIALOGUE_LEARNING_DB": str(target)}):
            self.assertEqual(default_db_path(), target)
        environ = {key: value for key, value in os.environ.items() if key != "DIALOGUE_LEARNING_DB"}
        environ["HOME"] = str(self.dir)
        with mock.patch.dict(os.environ, environ, clear=True):
            self.assertEqual(default_db_path(), self.dir / ".local/share/dialogue-learning/state.sqlite3")

    def test_the_cli_follows_the_environment_variable(self):
        target = self.dir / "from-env.sqlite3"
        result = run(SCRIPT, "topics", env={"DIALOGUE_LEARNING_DB": str(target)})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(target.exists())

    def test_without_any_setting_the_cli_uses_the_home_default_and_nothing_else(self):
        result = run(SCRIPT, "topics", env={"HOME": str(self.dir)})
        self.assertEqual(result.returncode, 0, result.stderr)
        default = self.dir / ".local/share/dialogue-learning/state.sqlite3"
        self.assertTrue(default.exists())
        self.assertEqual(oct(default.parent.stat().st_mode & 0o777), "0o700", "the state folder is private")


class HookModeTest(TempDirTestCase):
    """`brief --hook` must never exit 2: in a hook, exit code 2 blocks the user's message."""

    def test_failures_exit_zero_and_print_nothing_in_hook_mode(self):
        missing = self.dir / "none.sqlite3"
        for stdin in ('{"prompt": "softmax"}', "not json", ""):
            result = run(SCRIPT, "--db", str(missing), "brief", "--hook", data=stdin)
            self.assertEqual((result.returncode, result.stdout), (0, ""), stdin)
        plain = run(SCRIPT, "--db", str(missing), "brief", "--prompt", "softmax")
        self.assertEqual(plain.returncode, 2, "outside hook mode a missing database is an error")

    def test_a_non_object_payload_is_treated_as_empty(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        result = run(SCRIPT, "--db", str(db), "brief", "--hook", "--recent-hours", "0", data="[1, 2]")
        self.assertEqual((result.returncode, result.stdout), (0, ""))

    def test_a_prompt_that_is_not_text_is_nothing_to_say_not_a_crash(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        for prompt in ("5", "null", '["softmax"]', '{"a": 1}', "true"):
            with self.subTest(prompt=prompt):
                result = run(SCRIPT, "--db", str(db), "brief", "--hook", "--recent-hours", "0",
                             data='{"prompt": %s}' % prompt)
                self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))

    def test_even_an_unexpected_exception_type_stays_silent_in_hook_mode_only(self):
        """A malformed alias row raises TypeError, which is neither an I/O, value nor database error."""
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("UPDATE concepts SET aliases = '[5]' WHERE id = 'softmax-normalize'")
        hooked = run(SCRIPT, "--db", str(db), "brief", "--hook", "--recent-hours", "0", data='{"prompt": "softmax"}')
        self.assertEqual((hooked.returncode, hooked.stdout, hooked.stderr), (0, "", ""))
        plain = run(SCRIPT, "--db", str(db), "brief", "--prompt", "softmax", "--recent-hours", "0")
        self.assertEqual(plain.returncode, 1, "outside hook mode a genuine bug keeps its traceback")
        self.assertIn("TypeError", plain.stderr)

    def test_any_failure_in_hook_mode_stays_silent_but_genuine_bugs_elsewhere_are_not_hidden(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        corrupt = self.dir / "corrupt.sqlite3"
        corrupt.write_bytes(b"not a database" * 50)
        result = run(SCRIPT, "--db", str(corrupt), "brief", "--hook", data='{"prompt": "softmax"}')
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        plain = run(SCRIPT, "--db", str(corrupt), "brief", "--prompt", "softmax")
        self.assertEqual(plain.returncode, 2, "outside hook mode a database error is reported")


class CommandLineHintsTest(TempDirTestCase):
    def test_global_options_after_the_subcommand_get_a_pointer(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        result = run(SCRIPT, "show", "t", "--db", str(db))
        self.assertEqual(result.returncode, 2)
        self.assertIn("put them before the subcommand", result.stderr)
        self.assertIn("unrecognized arguments", result.stderr)
        plain = run(SCRIPT, "show", "t", "--nope")
        self.assertEqual(plain.returncode, 2)
        self.assertNotIn("before the subcommand", plain.stderr)

    def test_a_missing_database_message_says_what_creates_it(self):
        result = cli_raw(self.dir / "none.sqlite3", "measure")
        self.assertEqual(result.returncode, 2)
        self.assertIn("database does not exist", result.stderr)
        self.assertIn("`topics` or `graph`", result.stderr)


if __name__ == "__main__":
    unittest.main()
