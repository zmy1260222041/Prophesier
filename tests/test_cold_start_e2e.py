"""Cold start end to end: from an empty database to a brief that targets this user's weak spots.

These tests drive the system exactly the way the rules tell an AI agent to drive it: the JSON payloads come
verbatim out of the rule files, the brief is produced by the real hook scripts, and nothing depends on a
database snapshot, on a particular date, or on anything outside the repository.
"""

import json
import re
import shlex
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import (CLAUDE_HOOK, QUICKSTART, ROOT, RULES, SCRIPT, TempDirTestCase, answer, cli, cli_raw, observe,  # noqa: E402
                     run)

from dialogue_learning import concepts as cl  # noqa: E402

RULE_FILES = ("learning-loop.md", "claude-md-snippet.md", "antigravity-rule.md")
EXAMPLE = re.compile(r"<!-- example:(\w+) -->\n```bash\npython3 \{\{STATE_TOOL\}\} (.+?) <<'JSON'\n(.*?)\nJSON\n```", re.S)
DELIMITERS = re.compile(r"`|<<|#|$", re.M)
SUBCOMMANDS = {"topics", "show", "history", "graph", "ask", "record", "observe", "concepts", "brief", "feedback", "measure"}


def examples(name):
    """The runnable examples of a rule file, in file order: [(name, argument list, parsed JSON payload)]."""
    text = (RULES / name).read_text(encoding="utf-8")
    return [(kind, shlex.split(args), json.loads(payload)) for kind, args, payload in EXAMPLE.findall(text)]


def play(db, name, only=None):
    """Run a rule file's examples against `db` the way an agent would; return {example name: CLI result}."""
    results = {}
    for kind, args, payload in examples(name):
        if only is None or kind in only:
            results[kind] = cli(db, *args, payload=payload)
    return results


def hook_context(db, prompt):
    """What the Claude Code hook injects for `prompt`: the additionalContext text, or None when it stays silent."""
    result = run(CLAUDE_HOOK, data=json.dumps({"prompt": prompt, "hook_event_name": "UserPromptSubmit"}),
                 env={"DIALOGUE_LEARNING_DB": str(db)})
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)["hookSpecificOutput"]["additionalContext"] if result.stdout else None


class RuleExamplesTest(TempDirTestCase):
    def test_every_rule_file_carries_the_three_write_back_examples(self):
        for name in RULE_FILES:
            self.assertEqual([kind for kind, _, _ in examples(name)], ["graph", "ask", "observe"], name)

    def test_the_examples_run_verbatim_on_an_empty_database(self):
        for name in RULE_FILES:
            with self.subTest(rule=name):
                db = self.dir / f"{name}.sqlite3"
                self.assertFalse(db.exists())
                graph = cli(db, "topics")                                # the very first command creates the database
                self.assertEqual(graph["total"], 0)
                results = play(db, name)
                self.assertEqual(results["graph"]["unmapped_nodes"], [], "every node is mapped to a concept")
                self.assertGreaterEqual(len(results["graph"]["concepts_added"]), 2)
                self.assertEqual(results["ask"]["open_round"]["id"], "r-001")
                self.assertEqual(results["observe"]["counts"]["verified"], 1, "an independent correct answer verifies the node")
                self.assertIsNone(results["observe"]["open_round"], "answering the round closes it")

    def test_every_command_and_flag_the_rules_mention_exists_in_the_cli(self):
        helps = {}

        def help_for(*path):
            if path not in helps:
                result = run(SCRIPT, *path, "--help")
                self.assertEqual(result.returncode, 0, f"{' '.join(path)}: {result.stderr}")
                helps[path] = result.stdout
            return helps[path]

        for name in RULE_FILES:
            text = (RULES / name).read_text(encoding="utf-8")
            for line in text.splitlines():
                for part in line.split("python3 {{STATE_TOOL}} ")[1:]:
                    command = part[:DELIMITERS.search(part).start()].replace("{{STATE_TOOL}}", "")
                    tokens = shlex.split(command)
                    if tokens[0].startswith("<"):
                        continue            # a generic descriptor such as `python3 {{STATE_TOOL}} <command>`
                    with self.subTest(rule=name, command=command):
                        self.assertIn(tokens[0], SUBCOMMANDS)
                        path = tuple(tokens[:2]) if tokens[0] == "concepts" and not tokens[1].startswith(("-", "<")) else (tokens[0],)
                        text_help = help_for(*path)
                        choices = {f"--{flag}": set(values.split(","))
                                   for flag, values in re.findall(r"--([\w-]+) \{([^}]*)\}", text_help)}
                        for index, token in enumerate(tokens):
                            if token.startswith("--"):
                                self.assertIn(token, text_help)
                                if token in choices:      # a flag with fixed values: the value in the rule must be one of them
                                    self.assertIn(tokens[index + 1], choices[token], f"{token} {tokens[index + 1]}")

    def test_the_rule_files_share_one_protocol(self):
        required = ("当已知", "一句带过", "展开", "主题续接", "本轮当作已知：", "哪个不懂回字母", "feedback", "--outcome unclear",
                    "--outcome verbose", "brief --topic", "topics", "concepts search", "new_concepts", "aliases", "--revision",
                    "observe", "ask", "graph", "partial", "incorrect", "hinted", "self_report", "database does not exist",
                    "`verified`", "round", "unmapped_nodes", "ignored_fields")
        for name in RULE_FILES:
            text = (RULES / name).read_text(encoding="utf-8")
            for needle in required:
                with self.subTest(rule=name, needle=needle):
                    self.assertIn(needle, text)
            self.assertTrue(re.search(r"never (write|delay)", text, re.I), f"{name}: keeps bookkeeping from blocking the answer")
            self.assertIn("actual question", text, f"{name}: tiers never skip what the user asked about")

    def test_the_rules_say_how_to_stay_honest_about_evidence(self):
        for name in RULE_FILES:
            text = (RULES / name).read_text(encoding="utf-8")
            with self.subTest(rule=name):
                self.assertRegex(text, r"[Gg]ot it")                       # a claim of understanding is not evidence
                self.assertRegex(text, r"do not use `record`")
                self.assertIn("Never write a status", text.replace("Never write a status yourself", "Never write a status"))

    def test_the_cold_start_claims_in_the_rules_are_true(self):
        missing = self.dir / "nothing-yet.sqlite3"
        for args in (("brief", "--prompt", "softmax"), ("measure",), ("concepts", "search", "softmax")):
            result = cli_raw(missing, *args)
            self.assertEqual(result.returncode, 2)
            self.assertIn("database does not exist", result.stderr)
        self.assertFalse(missing.exists())
        cli(missing, "topics")
        self.assertEqual(cli(missing, "concepts", "search", "softmax")["concepts"], [], "searching an empty store is fine")


class ColdStartLoopTest(TempDirTestCase):
    """Empty database -> the agent writes back -> the hook starts speaking -> weak spots become 展开."""

    def setUp(self):
        super().setUp()
        self.db = self.dir / "state.sqlite3"

    def test_the_hook_is_silent_then_personalises_then_flips_on_a_single_letter(self):
        # 1. Cold start: no database, nothing to say. The hook must be silent, not an error.
        self.assertIsNone(hook_context(self.db, "what is softmax"))
        self.assertFalse(self.db.exists(), "the hook never creates the database")

        # 2. The agent follows the rule: graph, then check questions, then it records the user's answer.
        results = play(self.db, "claude-md-snippet.md")
        self.assertEqual(results["observe"]["counts"]["verified"], 1)

        # 3. The softmax step was answered independently: next message, softmax is assumed known and lettered.
        context = hook_context(self.db, "what is softmax")
        self.assertIn("A 当已知：Softmax turns scores into probabilities that sum to 1（softmax-normalize）", context)

        # 4. The user then showed a weak spot on the attention step: only the primary concept is flagged.
        observe(self.db, "ml-attention", "m-002", [answer(
            "weighted-mix", "explain", "partial", "right weighted sum, but could not say why scores are scaled")])
        context = hook_context(self.db, "how do self-attention and softmax fit together?")
        self.assertIn("展开：Self-attention mixes value vectors with softmax weights（self-attention）——上次部分对：", context)
        self.assertIn("A 当已知：Softmax", context)
        self.assertLess(context.index("展开：Self-attention"), context.index("A 当已知：Softmax"), "most specific alias first")

        # 5. The user replies "A 不懂": one command, and the very next brief expands softmax too.
        feedback = cli(self.db, "feedback", "A", "--outcome", "unclear", "--note", "A 不懂")
        self.assertEqual((feedback["feedback"][0]["concept"], feedback["feedback"][0]["tier"]), ("softmax-normalize", "展开"))
        context = hook_context(self.db, "how do self-attention and softmax fit together?")
        self.assertIn("展开：Softmax turns scores into probabilities that sum to 1（softmax-normalize）——用户回过「不懂」：A 不懂", context)
        self.assertNotIn("当已知", context)

        # 6. The counters behind the claim.
        briefs = cli(self.db, "measure")["briefs"]
        self.assertEqual((briefs["total"], briefs["treated_as_known"], briefs["feedback"]["unclear"]), (3, 2, 1))

    def test_evidence_follows_the_concept_into_a_new_topic(self):
        play(self.db, "learning-loop.md")
        cli(self.db, "graph", "ml-gpt-block", "--revision", "0", payload={
            "title": "A GPT block", "goal": "block",
            "nodes": [{"id": "vocab-softmax", "label": "Softmax over the vocabulary", "requires": [],
                       "concepts": ["softmax-normalize"]},
                      {"id": "block", "label": "Attention then feed-forward", "requires": ["vocab-softmax"],
                       "concepts": ["self-attention"]}]})
        context = hook_context(self.db, "why softmax over the vocabulary?")
        self.assertIn("A 当已知：Softmax", context, "answered in another topic, known here")
        shown = cli(self.db, "show", "ml-gpt-block")
        self.assertEqual(shown["nodes"][0]["status"], "unknown", "the node itself has no answer yet")
        elsewhere = shown["concepts"]["softmax-normalize"]["evidence_elsewhere"]
        self.assertEqual([(e["topic"], e["node"], e["status"]) for e in elsewhere], [("ml-attention", "weights", "verified")])

    def test_an_assisted_or_claimed_answer_never_makes_a_concept_known(self):
        play(self.db, "learning-loop.md", only={"graph"})
        observe(self.db, "ml-attention", "m-1", [answer("weights", "self_report", "understood", "said 'got it'")])
        observe(self.db, "ml-attention", "m-2", [answer("weights", "explain", "correct", "repeated my sentence", assistance="shown")])
        context = hook_context(self.db, "what is softmax")
        self.assertIn("一句带过：Softmax", context)
        self.assertNotIn("当已知", context)

    def test_a_weak_spot_is_flagged_even_for_a_concept_no_one_asked_about(self):
        play(self.db, "learning-loop.md", only={"graph"})
        observe(self.db, "ml-attention", "m-1", [answer("scores", "apply", "incorrect", "used the sum instead of the product")])
        context = hook_context(self.db, "what is a dot product?")
        self.assertIn("展开：A dot product measures how aligned two vectors are（dot-product）——上次答错：", context)

    def test_the_readmes_hook_smoke_test_recipe_works_on_a_scratch_database(self):
        """The two scratch-database commands under 'Check that it works' in the README, run as written."""
        env = {"DIALOGUE_LEARNING_DB": str(self.db)}
        added = run(SCRIPT, "concepts", "add", "--input", str(ROOT / "examples" / "demo_concepts.json"), env=env)
        self.assertEqual(added.returncode, 0, added.stderr)
        hook = run(CLAUDE_HOOK, data='{"prompt": "what is softmax"}', env=env)
        context = json.loads(hook.stdout)["hookSpecificOutput"]["additionalContext"]
        self.assertIn("一句带过：Softmax turns scores into probabilities that sum to 1（softmax-normalize）——还没有作答记录；定义：", context)
        self.assertNotIn("当已知", context, "a seeded concept has a definition but no evidence yet")

    def test_the_demo_concepts_retrieve_in_both_languages(self):
        demo = json.loads((ROOT / "examples" / "demo_concepts.json").read_text(encoding="utf-8"))
        self.assertEqual(cli(self.db, "concepts", "add", payload=demo)["added"], [c["id"] for c in demo])
        for message, expected in (("自注意力里的点积和 softmax 是什么关系", {"self-attention", "dot-product", "softmax-normalize"}),
                                  ("how does a skip connection help backprop?", {"residual-connection", "backpropagation"}),
                                  ("KV 缓存为什么省算力", {"kv-cache"}),
                                  ("explain the chain rule", {"chain-rule"})):
            record = json.loads(run(SCRIPT, "--db", str(self.db), "brief", "--prompt", message, "--recent-hours", "0",
                                    "--no-log", "--json").stdout)
            self.assertEqual({m["concept"] for m in record["matched"]}, expected, message)


class DemoAssetsTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.demo = json.loads((ROOT / "examples" / "demo_concepts.json").read_text(encoding="utf-8"))

    def test_the_demo_set_is_small_generic_bilingual_and_a_valid_dag(self):
        self.assertTrue(8 <= len(self.demo) <= 12)
        ids = {c["id"] for c in self.demo}
        self.assertTrue({"dot-product", "softmax-normalize", "cross-entropy-loss", "gradient-descent", "backpropagation",
                         "residual-connection", "self-attention", "kv-cache"} <= ids)
        for concept in self.demo:
            with self.subTest(concept=concept["id"]):
                cl.read_concept(concept)                                  # id, definition, retrieval-safe aliases
                self.assertTrue(any(re.search(r"[A-Za-z]", a) and not re.search(r"[一-鿿]", a) for a in concept["aliases"]), "a Latin alias")
                self.assertTrue(any(re.search(r"[一-鿿]", a) for a in concept["aliases"]), "a CJK alias")
                self.assertTrue(set(concept["requires"]) <= ids)
        cl.check_acyclic({c["id"]: set(c["requires"]) for c in self.demo})

    def test_quickstart_runs_clean_and_leaves_no_trace(self):
        home = self.dir / "home"
        home.mkdir()
        before = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if ".git" not in p.parts)
        result = run(QUICKSTART, env={"HOME": str(home)})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for marker in ("[1/5]", "[5/5]", "A 当已知：Softmax", "展开：A residual connection", "Self-check passed"):
            self.assertIn(marker, result.stdout)
        self.assertEqual(list(home.iterdir()), [], "nothing was written to HOME (no ~/.local/share/dialogue-learning)")
        self.assertEqual(sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if ".git" not in p.parts), before,
                         "nothing was written into the repository either")
        temp_dbs = re.findall(r"database .*?: (\S+state\.sqlite3)", result.stdout)
        self.assertEqual(len(temp_dbs), 1)
        self.assertFalse(Path(temp_dbs[0]).exists(), "the temporary database is deleted afterwards")

    def test_quickstart_keep_leaves_a_database_you_can_explore(self):
        result = run(QUICKSTART, "--keep", env={"HOME": str(self.dir)})
        self.assertEqual(result.returncode, 0, result.stderr)
        kept = Path(re.search(r"Kept: (\S+state\.sqlite3)", result.stdout).group(1))
        try:
            self.assertEqual(cli(kept, "show", "ml-transformer-block", "--summary")["total"], 5)
        finally:
            shutil.rmtree(kept.parent, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
