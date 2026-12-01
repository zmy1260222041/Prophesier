"""Concept layer: alias retrieval, registry, Q-matrix, strict mode, revisions, merge, export/import, CLI."""

import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import CONCEPTS, SCRIPT, TempDirTestCase, answer, cli, cli_raw, connect, observe, run  # noqa: E402

from dialogue_learning import concepts as cl  # noqa: E402
from dialogue_learning.schema import ensure_extension, has_extension  # noqa: E402

NOW = "2026-11-22T12:00:00+00:00"
GRAPH = {"title": "Softmax loss", "goal": "loss", "nodes": [
    {"id": "scores", "label": "Linear scores", "requires": []},
    {"id": "softmax", "label": "Exponentiate and normalise", "requires": ["scores"]},
    {"id": "loss", "label": "Negative log loss", "requires": ["softmax"]},
]}
FLAT = [
    {"id": "linear-score", "label": "A linear classifier scores each class", "definition": "s = Wx + b.",
     "aliases": ["linear classifier", "线性分类器"]},
    {"id": "softmax-normalize", "label": "Softmax turns scores into probabilities", "definition": "Exponentiate, normalise.",
     "aliases": ["softmax", "归一化指数"]},
    {"id": "neg-log-likelihood", "label": "Negative log-likelihood", "definition": "-log p.",
     "aliases": ["negative log-likelihood", "NLL", "cross-entropy", "交叉熵"]},
]
SOFTMAX, NLL = FLAT[1], FLAT[2]


def graph(*nodes, new_concepts=None, goal=None):
    payload = {"title": "t", "goal": goal or nodes[-1]["id"], "nodes": list(nodes)}
    if new_concepts is not None:
        payload["new_concepts"] = new_concepts
    return payload


class AliasMatchTest(unittest.TestCase):
    def concepts(self, items=CONCEPTS):
        return {c["id"]: c for c in map(cl.read_concept, items)}

    def test_boundaries_and_particles(self):
        concepts = self.concepts()
        self.assertEqual(set(cl.match_message(concepts, "Softmax的梯度怎么算？")), {"softmax-normalize"})
        self.assertEqual(cl.match_message(concepts, "softmaxes are"), {}, "a Latin alias needs a word boundary")
        self.assertEqual(set(cl.match_message(concepts, "why use Cross_Entropy")), {"neg-log-likelihood"})
        self.assertEqual(set(cl.match_message(concepts, "交叉熵和负对数似然一样吗")), {"neg-log-likelihood"})

    def test_particle_and_spacing_are_ignored(self):
        concept = cl.read_concept({"id": "softmax-ce-gradient", "label": "g", "definition": "d",
                                   "aliases": ["softmax 梯度", "交叉熵梯度"]})
        concepts = {"softmax-ce-gradient": concept}
        for message in ("softmax 的梯度为什么是 p 减 1", "Softmax梯度", "交叉熵的梯度"):
            self.assertEqual(set(cl.match_message(concepts, message)), {"softmax-ce-gradient"}, message)
        self.assertEqual(cl.match_message(concepts, "softmaxes 梯度"), {})

    def test_separators_between_latin_words_are_normalised(self):
        concept = cl.read_concept({"id": "kv-cache", "label": "KV cache", "definition": "Caches keys and values.",
                                   "aliases": ["KV cache", "KV 缓存"]})
        for message in ("where does the kv-cache live", "KV_cache size", "kv 缓存放哪里"):
            self.assertEqual(set(cl.match_message({"kv-cache": concept}, message)), {"kv-cache"}, message)

    def test_canonical_form(self):
        self.assertEqual(cl.canonical("Softmax 的梯度"), "softmax梯度")
        self.assertEqual(cl.canonical("KV-cache"), "kv cache")
        self.assertEqual(cl.canonical("ＫＶ　Ｃａｃｈｅ"), "kv cache", "NFKC folds full-width letters")

    def test_aliases_that_would_match_too_much_are_rejected(self):
        for aliases in (["损失", "交叉熵"], ["LN", "layernorm"], ["头", "多头"], ["模-型"], ["的的"], ["  "]):
            with self.subTest(aliases=aliases), self.assertRaises(ValueError):
                cl.read_concept({"id": "x", "label": "x", "definition": "x", "aliases": aliases})
        self.assertIsNone(cl.alias_problem("模型压缩"))
        self.assertIsNone(cl.alias_problem("KV 缓存"))
        self.assertIsNotNone(cl.alias_problem("weights"))

    def test_user_phrasing_is_what_retrieval_needs(self):
        concept = {"id": "residual-addition", "label": "Residual", "definition": "y = x + F(x).",
                   "aliases": ["residual connection", "skip connection", "残差连接"]}
        concepts = self.concepts([concept])
        for message in ("skip connection指的是什么，没看懂", "what does a skip-connection do?", "残差连接有什么用"):
            self.assertEqual(set(cl.match_message(concepts, message)), {"residual-addition"}, message)
        for message in ("权重矩阵", "层数", "分数", "the model's loss"):
            self.assertEqual(cl.match_message(concepts, message), {}, message)

    def test_concept_validation(self):
        base = {"id": "ok-id", "label": "L", "definition": "D", "aliases": ["some alias"]}
        for bad in (dict(base, id="Bad ID"), dict(base, label=" "), dict(base, aliases=[]), dict(base, aliases="x"),
                    dict(base, requires="x"), dict(base, requires=["ok-id"]), "not a dict"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cl.read_concept(bad)
        self.assertEqual(cl.read_concept(dict(base, aliases=["a b c", "a b c"], requires=["z", "y"])),
                         {"id": "ok-id", "label": "L", "definition": "D", "aliases": ["a b c"], "requires": ["y", "z"]})


class ConceptLayerTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.db_path = self.dir / "s.sqlite3"
        cli(self.db_path, "graph", "t", "--revision", "0", payload=GRAPH)
        self.db = sqlite3.connect(self.db_path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.addCleanup(self.db.close)
        ensure_extension(self.db)
        cl.upsert_concepts(self.db, FLAT, NOW)

    def test_upsert_conflicts_need_update_and_identical_retries_are_noops(self):
        changed = dict(FLAT[0], label="A changed label")
        with self.assertRaisesRegex(ValueError, "already exists with different content"):
            cl.upsert_concepts(self.db, [changed], NOW)
        self.assertEqual(cl.upsert_concepts(self.db, [changed], NOW, update=True), ([], ["linear-score"]))
        self.assertEqual(cl.upsert_concepts(self.db, [changed], NOW), ([], []))

    def test_mapping_rules(self):
        cl.set_node_concepts(self.db, "t", {"scores": ["linear-score"], "softmax": ["softmax-normalize"],
                                            "loss": [{"id": "neg-log-likelihood", "weight": 0.7},
                                                     {"id": "softmax-normalize", "weight": 0.3}]})
        mapping = cl.node_concepts(self.db, "t")
        self.assertEqual(mapping[("t", "loss")][0], ("neg-log-likelihood", 0.7), "heaviest first = primary concept")
        for bad, reason in (({"loss": [{"id": "softmax-normalize", "weight": 0.5}]}, "sum to"),
                            ({"loss": ["no-such-concept"]}, "unregistered concepts"),
                            ({"ghost": ["linear-score"]}, "has no node ghost"),
                            ({"loss": []}, "1-4 concepts"),
                            ({"loss": ["linear-score"] * 2 + ["softmax-normalize"]}, "twice"),
                            ({"loss": ["a-1", "a-2", "a-3", "a-4", "a-5"]}, "1-4 concepts")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, reason):
                cl.set_node_concepts(self.db, "t", bad)
        self.assertEqual(cl.unmapped_nodes(self.db, "t"), [])

    def test_equal_weights_for_a_plain_list_and_small_rounding_is_normalised(self):
        cl.set_node_concepts(self.db, "t", {"loss": ["neg-log-likelihood", "softmax-normalize"]})
        self.assertEqual({c: w for c, w in cl.node_concepts(self.db, "t")[("t", "loss")]},
                         {"neg-log-likelihood": 0.5, "softmax-normalize": 0.5})
        cl.set_node_concepts(self.db, "t", {"loss": [{"id": "neg-log-likelihood", "weight": 0.66},
                                                     {"id": "softmax-normalize", "weight": 0.34}]})
        self.assertAlmostEqual(sum(w for _, w in cl.node_concepts(self.db, "t")[("t", "loss")]), 1.0)

    def test_prerequisites_allow_forward_references_and_reject_cycles(self):
        later = [{"id": "ce-gradient", "label": "g", "definition": "d", "aliases": ["ce gradient", "softmax 梯度"],
                  "requires": ["lse-derivative"]},
                 {"id": "lse-derivative", "label": "l", "definition": "d",
                  "aliases": ["lse derivative", "logsumexp 梯度"], "requires": ["softmax-normalize"]}]
        self.assertEqual(cl.upsert_concepts(self.db, later, NOW)[0], ["ce-gradient", "lse-derivative"])
        self.assertEqual(cl.concept_prereqs(self.db)["ce-gradient"], {"lse-derivative"})
        with self.assertRaisesRegex(ValueError, "form a cycle"):
            cl.upsert_concepts(self.db, [dict(SOFTMAX, requires=["ce-gradient"])], NOW, update=True)
        with self.assertRaisesRegex(ValueError, "not registered"):
            cl.upsert_concepts(self.db, [dict(FLAT[0], id="x-new", requires=["missing"])], NOW)

    def test_derived_prerequisites_skip_the_nodes_own_concepts(self):
        cl.set_node_concepts(self.db, "t", {"scores": ["linear-score"], "softmax": ["softmax-normalize"],
                                            "loss": [{"id": "neg-log-likelihood", "weight": 0.6},
                                                     {"id": "softmax-normalize", "weight": 0.4}]})
        derived = cl.derived_concept_prereqs(self.db)
        self.assertEqual(derived["softmax-normalize"], {"linear-score"})
        self.assertEqual(derived["neg-log-likelihood"], set(), "the previous node's primary concept is the node's own")

    def test_merge_moves_mappings_evidence_aliases_and_prerequisites(self):
        cl.upsert_concepts(self.db, [{"id": "softmax-prob", "label": "Softmax probabilities", "definition": "Same idea.",
                                      "aliases": ["softmax 概率", "softmax"], "requires": ["linear-score"]},
                                     dict(NLL, requires=["softmax-prob"])], NOW, update=True)
        cl.set_node_concepts(self.db, "t", {"softmax": ["softmax-prob"], "loss": ["neg-log-likelihood", "softmax-prob"]})
        self.db.execute("INSERT INTO concept_evidence (concept, kind, outcome, detail, created_at) "
                        "VALUES ('softmax-prob', 'feedback', 'unclear', 'd', ?)", (NOW,))
        merged = cl.merge_concepts(self.db, "softmax-prob", "softmax-normalize", NOW)
        self.assertEqual(merged["aliases"], ["softmax", "归一化指数", "softmax 概率"])
        self.assertNotIn("softmax-prob", cl.load_concepts(self.db))
        self.assertEqual(dict(cl.node_concepts(self.db, "t")[("t", "loss")])["softmax-normalize"], 0.5)
        prereqs = cl.concept_prereqs(self.db)
        self.assertEqual(prereqs["neg-log-likelihood"], {"softmax-normalize"})
        self.assertEqual(prereqs["softmax-normalize"], {"linear-score"})
        self.assertEqual(self.db.execute("SELECT concept FROM concept_evidence").fetchone()[0], "softmax-normalize")
        for source, target, reason in (("softmax-normalize", "softmax-normalize", "into itself"), ("ghost", "linear-score", "not found")):
            with self.assertRaisesRegex(ValueError, reason):
                cl.merge_concepts(self.db, source, target, NOW)

    def test_export_then_import_round_trips(self):
        proposal = {"concepts": FLAT, "mappings": [
            {"topic": "t", "node": n, "concepts": [{"id": c, "weight": 1}]}
            for n, c in (("scores", "linear-score"), ("softmax", "softmax-normalize"), ("loss", "neg-log-likelihood"))]}
        self.assertEqual(cl.import_proposal(self.db, proposal, NOW)["nodes_mapped"], 3)
        exported = cl.export(self.db)
        self.assertEqual(len(exported["mappings"]), 3)
        self.assertEqual(sorted(c["id"] for c in exported["concepts"]), sorted(c["id"] for c in FLAT))

    def test_search_ranks_exact_aliases_first(self):
        self.assertEqual(cl.search(self.db, "softmax")[0]["id"], "softmax-normalize")
        self.assertEqual(cl.search(self.db, "交叉熵")[0]["id"], "neg-log-likelihood")
        self.assertEqual(cl.search(self.db, "  的  "), [], "a query that normalises to nothing finds nothing")
        self.assertEqual(cl.search(self.db, "Linear Classifier!")[0]["matched"], ["linear classifier"])


class ConceptCliTest(TempDirTestCase):
    def test_cli_flow(self):
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=GRAPH)
        with closing(sqlite3.connect(db)) as connection:
            self.assertTrue(has_extension(connection), "the first write command creates the extension tables")
        self.assertEqual(cli(db, "concepts", "add", payload=FLAT)["added"], [c["id"] for c in FLAT])
        mapped = cli(db, "concepts", "map", "t", payload={"scores": ["linear-score"]})
        self.assertEqual(mapped["unmapped_nodes"], ["softmax", "loss"])
        self.assertEqual(cli(db, "concepts", "search", "Softmax")["concepts"][0]["id"], "softmax-normalize")
        shown = cli(db, "concepts", "show", "linear-score")
        self.assertEqual(shown["nodes"], [{"topic": "t", "node": "scores", "weight": 1.0}])
        failed = cli_raw(db, "concepts", "map", "t", payload={"loss": ["nope"]})
        self.assertEqual(failed.returncode, 2)
        self.assertIn("unregistered concepts", failed.stderr)
        cli(db, "concepts", "add", payload=[{"id": "softmax-prob", "label": "S", "definition": "d",
                                             "aliases": ["softmax 概率", "softmax"]}])
        merged = cli(db, "concepts", "merge", "softmax-prob", "softmax-normalize")   # reads no stdin
        self.assertIn("softmax 概率", merged["aliases"])
        overview = cli(db, "concepts", "show")
        self.assertEqual((overview["total"], overview["unmapped_nodes"]), (3, 2))

    def test_alias_harvesting_flow_makes_the_users_own_phrase_retrievable(self):
        """The loop rules/learning-loop.md teaches: show the concept, send it back with one more alias."""
        db = self.dir / "s.sqlite3"
        cli(db, "graph", "t", "--revision", "0", payload=dict(GRAPH, new_concepts=FLAT))
        phrase = "概率归一化层"
        self.assertEqual(cli_raw(db, "brief", "--prompt", f"{phrase}是啥", "--recent-hours", "0").stdout, "")
        concept = cli(db, "concepts", "show", "softmax-normalize")
        updated = {key: concept[key] for key in ("id", "label", "definition", "aliases", "requires")}
        updated["aliases"] = updated["aliases"] + [phrase]
        self.assertEqual(cli(db, "concepts", "add", "--update", payload=[updated])["updated"], ["softmax-normalize"])
        brief = cli_raw(db, "brief", "--prompt", f"{phrase}是啥", "--recent-hours", "0", "--no-log")
        self.assertIn("softmax-normalize", brief.stdout)
        refused = cli_raw(db, "concepts", "add", payload=[dict(updated, label="Another label")])
        self.assertIn("concepts add --update", refused.stderr, "the error names the command that can overwrite")


class GraphConceptsTest(TempDirTestCase):
    """`graph` registers new_concepts and node concepts in the same transaction as the graph."""

    def setUp(self):
        super().setUp()
        self.db = self.dir / "s.sqlite3"

    def test_registers_concepts_and_mappings(self):
        result = cli(self.db, "graph", "t", "--revision", "0", payload=graph(
            {"id": "a", "label": "A", "requires": [], "concepts": ["softmax-normalize"]}, new_concepts=[SOFTMAX]))
        self.assertEqual(result["concepts_added"], ["softmax-normalize"])
        self.assertEqual(result["unmapped_nodes"], [])
        self.assertEqual(result["nodes"][0]["concepts"][0]["id"], "softmax-normalize")

    def test_unknown_concept_rolls_back_the_whole_graph(self):
        failed = cli_raw(self.db, "graph", "t", "--revision", "0",
                         payload=graph({"id": "a", "label": "A", "requires": [], "concepts": ["nope"]}))
        self.assertEqual(failed.returncode, 2)
        self.assertIn("unregistered concepts", failed.stderr)
        self.assertEqual(cli_raw(self.db, "show", "t").returncode, 2, "the graph was not saved either")

    def test_an_invalid_alias_rolls_back_too(self):
        generic = dict(SOFTMAX, id="generic-one", aliases=["model"])
        failed = cli_raw(self.db, "graph", "t", "--revision", "0",
                         payload=graph({"id": "a", "label": "A", "requires": []}, new_concepts=[generic]))
        self.assertEqual(failed.returncode, 2)
        self.assertIn("too generic", failed.stderr)
        self.assertEqual(cli(self.db, "topics")["topics"], [])

    def test_an_unchanged_graph_still_updates_the_mapping_without_a_new_revision(self):
        node = {"id": "a", "label": "A", "requires": []}
        cli(self.db, "graph", "t", "--revision", "0", payload=graph(node, new_concepts=[SOFTMAX, NLL]))
        again = cli(self.db, "graph", "t", "--revision", "1",
                    payload=graph(dict(node, concepts=["neg-log-likelihood"])))
        self.assertEqual(again["revision"], 1)
        self.assertEqual(again["nodes"][0]["concepts"][0]["id"], "neg-log-likelihood")

    def test_strict_mode_refuses_unmapped_nodes_and_rolls_back(self):
        node = {"id": "a", "label": "A", "requires": []}
        warned = cli(self.db, "graph", "t", "--revision", "0", payload=graph(node))
        self.assertEqual(warned["unmapped_nodes"], ["a"], "by default only a warning")
        cli(self.db, "concepts", "strict", "on")
        failed = cli_raw(self.db, "graph", "t", "--revision", "1",
                         payload=graph(node, {"id": "b", "label": "B", "requires": ["a"]}))
        self.assertEqual(failed.returncode, 2)
        self.assertIn("not mapped to any concept", failed.stderr)
        self.assertEqual(len(cli(self.db, "show", "t")["nodes"]), 1, "rolled back: b was not written")
        cli(self.db, "concepts", "strict", "off")
        self.assertEqual(cli(self.db, "graph", "t", "--revision", "1",
                             payload=graph(node, {"id": "b", "label": "B", "requires": ["a"]}))["unmapped_nodes"], ["a", "b"])


class ShowConceptsTest(TempDirTestCase):
    def test_show_lists_node_concepts_and_what_the_user_showed_in_other_topics(self):
        db = self.dir / "s.sqlite3"
        for topic in ("t1", "t2"):
            cli(db, "graph", topic, "--revision", "0", payload=graph(
                {"id": "s", "label": "Softmax", "requires": [], "concepts": ["softmax-normalize"]},
                new_concepts=[SOFTMAX] if topic == "t1" else []))
        observe(db, "t1", "e1", [answer("s", "explain", "correct", "explained it", source="spontaneous")])
        shown = cli(db, "show", "t2")
        self.assertEqual(shown["nodes"][0]["concepts"], [{"id": "softmax-normalize", "label": SOFTMAX["label"], "weight": 1.0}])
        info = shown["concepts"]["softmax-normalize"]
        self.assertIsNone(info["p_known"], "no probability is estimated; null must not read as 'unknown'")
        self.assertEqual(info["evidence_elsewhere"], [{"topic": "t1", "node": "s", "status": "verified",
                                                       "display_status": "已清楚", "retired": False}])
        self.assertEqual(shown["nodes"][0]["status"], "unknown", "the node's own status is unaffected")

    def test_retired_source_nodes_still_count(self):
        db = self.dir / "s.sqlite3"
        for topic in ("ta", "tb"):
            cli(db, "graph", topic, "--revision", "0", payload=graph(
                {"id": "s", "label": "S", "requires": [], "concepts": ["softmax-normalize"]},
                new_concepts=[SOFTMAX] if topic == "ta" else []))
        observe(db, "ta", "e1", [answer("s", "apply", "correct", "worked it")])
        cli(db, "graph", "ta", "--revision", "1",
            payload=graph({"id": "x", "label": "X", "requires": [], "concepts": ["softmax-normalize"]}))
        evidence = cli(db, "show", "tb")["concepts"]["softmax-normalize"]["evidence_elsewhere"]
        self.assertEqual([(e["topic"], e["node"], e["status"], e["retired"]) for e in evidence],
                         [("ta", "s", "verified", True)])

    def test_weights_are_not_rounded(self):
        db = self.dir / "s.sqlite3"
        node = {"id": "a", "label": "A", "requires": [],
                "concepts": [{"id": "softmax-normalize", "weight": 0.00001}, {"id": "neg-log-likelihood", "weight": 0.99999}]}
        shown = cli(db, "graph", "t", "--revision", "0", payload=graph(node, new_concepts=[SOFTMAX, NLL]))
        weights = {c["id"]: c["weight"] for c in shown["nodes"][0]["concepts"]}
        self.assertAlmostEqual(weights["softmax-normalize"], 0.00001)
        self.assertAlmostEqual(cli(db, "concepts", "show", "softmax-normalize")["nodes"][0]["weight"], 0.00001)


class ImportExportTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.path = self.dir / "s.sqlite3"
        cli(self.path, "graph", "t", "--revision", "0", payload=graph(
            {"id": "a", "label": "A", "requires": []}, {"id": "b", "label": "B", "requires": ["a"]}))
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.addCleanup(self.conn.close)
        ensure_extension(self.conn)

    def test_duplicate_mapping_rows_are_rejected(self):
        proposal = {"concepts": [SOFTMAX, NLL], "mappings": [
            {"topic": "t", "node": "a", "concepts": ["softmax-normalize"]},
            {"topic": "t", "node": "a", "concepts": ["neg-log-likelihood"]}]}
        with self.assertRaisesRegex(ValueError, "appears twice"):
            cl.import_proposal(self.conn, proposal, "now")

    def test_a_row_missing_a_field_is_an_input_error_not_a_crash(self):
        with self.assertRaisesRegex(ValueError, r"mappings\[0\]"):
            cl.import_proposal(self.conn, {"concepts": [SOFTMAX], "mappings": [{"topic": "t", "node": "a"}]}, "now")
        for bad in ("text", {"concepts": "x"}):
            with self.assertRaises(ValueError):
                cl.import_proposal(self.conn, bad, "now")

    def test_tiny_weights_survive_an_export_import_round_trip(self):
        cl.upsert_concepts(self.conn, [SOFTMAX, NLL], "now")
        cl.set_node_concepts(self.conn, "t", {"a": [{"id": "softmax-normalize", "weight": 0.00001},
                                                   {"id": "neg-log-likelihood", "weight": 0.99999}]})
        cl.import_proposal(self.conn, cl.export(self.conn), "now")
        self.assertAlmostEqual(dict(cl.node_concepts(self.conn)[("t", "a")])["softmax-normalize"], 0.00001)

    def test_retired_mappings_stay_out_of_export_unless_asked_for(self):
        cl.upsert_concepts(self.conn, [SOFTMAX], "now")
        cl.set_node_concepts(self.conn, "t", {"a": ["softmax-normalize"], "b": ["softmax-normalize"]})
        self.conn.commit()
        cli(self.path, "graph", "t", "--revision", "1", payload=graph({"id": "b", "label": "B", "requires": []}))
        exported = cli(self.path, "concepts", "export")
        self.assertEqual([(m["topic"], m["node"]) for m in exported["mappings"]], [("t", "b")])
        with_retired = cli(self.path, "concepts", "export", "--include-retired")
        retired = with_retired["retired_mappings"][0]
        self.assertEqual((retired["node"], retired["label"]), ("a", "A"))
        fresh = self.dir / "fresh.sqlite3"
        cli(fresh, "graph", "t", "--revision", "0", payload=graph({"id": "b", "label": "B", "requires": []}))
        self.assertEqual(cli(fresh, "concepts", "import", payload=with_retired)["nodes_mapped"], 1, "extra keys are ignored")


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.conn.executescript("CREATE TABLE rounds (seq INTEGER PRIMARY KEY); "
                                "CREATE TABLE nodes (topic TEXT, id TEXT, label TEXT, prerequisites TEXT, position INTEGER, "
                                "PRIMARY KEY (topic, id));")
        ensure_extension(self.conn)
        longer = [{"id": f"softmax-variant-{i}", "label": "variant", "definition": "d",
                   "aliases": [f"softmax variant number {i} with a long name", "other name"]} for i in range(12)]
        cl.upsert_concepts(self.conn, longer + [SOFTMAX], "now")

    def test_an_exact_alias_beats_longer_partial_matches(self):
        self.assertEqual(cl.search(self.conn, "softmax")[0]["id"], "softmax-normalize")
        self.assertEqual(cl.search(self.conn, "Softmax variant number 3 with a long name")[0]["id"], "softmax-variant-3")

    def test_limit_is_respected(self):
        self.assertEqual(len(cl.search(self.conn, "softmax", limit=3)), 3)


class StaleGraphTest(TempDirTestCase):
    """Revisions: stale requests cannot rewrite mappings; relabelled nodes must be re-confirmed."""

    AAA = {"id": "aaa-concept", "label": "A", "definition": "d", "aliases": ["aaa xx", "aaa yy"]}
    BBB = {"id": "bbb-concept", "label": "B", "definition": "d", "aliases": ["bbb xx", "bbb yy"]}

    def setUp(self):
        super().setUp()
        self.db = self.dir / "s.sqlite3"
        self.node = {"id": "a", "label": "A", "requires": []}
        cli(self.db, "graph", "t", "--revision", "0",
            payload=graph(dict(self.node, concepts=["aaa-concept"]), new_concepts=[self.AAA, self.BBB]))

    def mapping(self):
        return cli(self.db, "show", "t")["nodes"][0]["concepts"][0]["id"]

    def test_a_stale_replay_cannot_overwrite_a_newer_mapping(self):
        cli(self.db, "graph", "t", "--revision", "1", "--mapping-revision", "1",
            payload=graph(dict(self.node, concepts=["bbb-concept"])))
        stale = cli_raw(self.db, "graph", "t", "--revision", "0", payload=graph(dict(self.node, concepts=["aaa-concept"])))
        self.assertEqual(stale.returncode, 2)
        self.assertIn("revision 1", stale.stderr)
        self.assertEqual(self.mapping(), "bbb-concept")

    def test_a_late_request_with_the_same_graph_revision_is_caught_by_the_mapping_revision(self):
        first = cli(self.db, "graph", "t", "--revision", "1", "--mapping-revision", "1",
                    payload=graph(dict(self.node, concepts=["bbb-concept"])))
        self.assertEqual(first["mapping_revision"], 2)
        late = cli_raw(self.db, "graph", "t", "--revision", "1", "--mapping-revision", "1",
                       payload=graph(dict(self.node, concepts=["aaa-concept"])))
        self.assertEqual(late.returncode, 2)
        self.assertIn("mapping revision of this topic is 2", late.stderr)
        self.assertEqual(self.mapping(), "bbb-concept")

    def test_a_stale_request_cannot_sneak_in_new_concepts(self):
        cli(self.db, "graph", "t", "--revision", "1", "--mapping-revision", "1",
            payload=graph(dict(self.node, concepts=["bbb-concept"])))
        extra = {"id": "ccc-concept", "label": "C", "definition": "d", "aliases": ["ccc xx", "ccc yy"]}
        stale = cli_raw(self.db, "graph", "t", "--revision", "0",
                        payload=graph(dict(self.node, concepts=["bbb-concept"]), new_concepts=[extra]))
        self.assertEqual(stale.returncode, 2)
        self.assertNotIn("ccc-concept", [c["id"] for c in cli(self.db, "concepts", "export")["concepts"]])

    def test_an_identical_stale_retry_is_idempotent(self):
        retry = cli(self.db, "graph", "t", "--revision", "0", payload=graph(dict(self.node, concepts=["aaa-concept"])))
        self.assertEqual(retry["revision"], 1)

    def test_a_relabelled_node_must_be_reconfirmed_in_strict_mode(self):
        relabelled = dict(self.node, label="A, said differently")
        warned = cli(self.db, "graph", "t", "--revision", "1", payload=graph(relabelled))
        self.assertEqual(warned["relabeled_without_concepts"], ["a"])
        cli(self.db, "concepts", "strict", "on")
        failed = cli_raw(self.db, "graph", "t", "--revision", "2", payload=graph(dict(relabelled, label="A, again")))
        self.assertEqual(failed.returncode, 2)
        self.assertIn("changed their label but kept the old ID", failed.stderr)
        confirmed = cli(self.db, "graph", "t", "--revision", "2", "--mapping-revision", "1",
                        payload=graph(dict(relabelled, label="A, again", concepts=["bbb-concept"])))
        self.assertEqual(confirmed["relabeled_without_concepts"], [])

    def test_a_retired_node_that_returns_with_a_new_label_needs_confirmation(self):
        cli(self.db, "concepts", "strict", "on")
        other = {"id": "b", "label": "B", "requires": [], "concepts": ["bbb-concept"]}
        cli(self.db, "graph", "t", "--revision", "1", payload=graph(other))   # a leaves the current graph
        back = cli_raw(self.db, "graph", "t", "--revision", "2",
                       payload=graph(other, {"id": "a", "label": "A, now about something else", "requires": ["b"]}))
        self.assertEqual(back.returncode, 2)
        self.assertIn("changed their label but kept the old ID", back.stderr)

    def test_changing_an_existing_mapping_requires_the_current_mapping_revision(self):
        refused = cli_raw(self.db, "graph", "t", "--revision", "1", payload=graph(dict(self.node, concepts=["bbb-concept"])))
        self.assertEqual(refused.returncode, 2)
        self.assertIn("--mapping-revision 1", refused.stderr)
        mapped = cli_raw(self.db, "concepts", "map", "t", "--mapping-revision", "9", payload={"a": ["bbb-concept"]})
        self.assertEqual(mapped.returncode, 2)


if __name__ == "__main__":
    unittest.main()
