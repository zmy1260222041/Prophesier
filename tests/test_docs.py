"""The documentation stays true: commands exist, links resolve, the README's example is the real output."""

import importlib.util
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import QUICKSTART, ROOT, cli, run  # noqa: E402

DOCS = ("README.md", "README.zh-CN.md", "ARCHITECTURE.md")
FENCE = re.compile(r"```(\w*)\n(.*?)```", re.S)

# Each README tells the turn in its own language: the question the user asks, then a table of the tier each concept
# in it gets. The table names concepts and tiers in that language.
QUESTION = {"README.md": r'You ask: \*"([^"]+)"\*', "README.zh-CN.md": r"你问：\*「([^」]+)」\*"}
TIER_WORD = {"README.md": {"当已知": "known", "一句带过": "gloss", "展开": "expand"},
             "README.zh-CN.md": {"当已知": "当已知", "一句带过": "一句带过", "展开": "展开"}}
CONCEPT_NAME = {"README.md": {"residual-connection": "Residual connection", "softmax-normalize": "Softmax"},
                "README.zh-CN.md": {"residual-connection": "残差连接", "softmax-normalize": "Softmax"}}


def load_quickstart():
    spec = importlib.util.spec_from_file_location("quickstart", QUICKSTART)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text_of(name):
    return (ROOT / name).read_text(encoding="utf-8")


def slug(heading):
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens (CJK letters are kept)."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def anchors(name):
    return {slug(m.group(1)) for m in re.finditer(r"^#{1,6} (.+)$", text_of(name), re.M)}


def commands(name):
    """The shell commands shown in a doc's code fences, with comments and quoted arguments normalised away."""
    found = set()
    for lang, body in FENCE.findall(text_of(name)):
        if lang not in ("bash", "sh", ""):
            continue
        for line in body.splitlines():
            line = line.strip()
            if line.startswith(("python3 ", "git clone")):
                line = re.sub(r"\s+#.*$", "", line)
                line = re.sub(r'"[^"]*"', '"..."', line)
                line = re.sub(r"<[^>]+>", "<x>", line)
                found.add(line)
    return found


class DocsTest(unittest.TestCase):
    def test_every_script_a_doc_tells_you_to_run_exists(self):
        for name in DOCS:
            for lang, body in FENCE.findall(text_of(name)):
                for match in re.finditer(r"python3 ((?:[\w./-]+/)?[\w-]+\.py)\b", body):
                    with self.subTest(doc=name, script=match.group(1)):
                        self.assertTrue((ROOT / match.group(1)).is_file())

    def test_relative_links_and_anchors_resolve(self):
        for name in DOCS:
            for target in re.findall(r"\]\(([^)\s]+)\)", text_of(name)):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                path, _, fragment = target.partition("#")
                with self.subTest(doc=name, link=target):
                    resolved = ROOT / path if path else ROOT / name
                    self.assertTrue(resolved.exists(), f"{target} does not exist")
                    if fragment:
                        self.assertIn(fragment, anchors(resolved.name), f"{target}: no such heading")

    def test_the_table_of_contents_matches_the_headings(self):
        headings = [m.group(1) for m in re.finditer(r"^## (\d+\. .+)$", text_of("ARCHITECTURE.md"), re.M)]
        self.assertEqual(len(headings), 9)
        toc = re.findall(r"^\d+\. \[[^\]]+\]\(#([^)]+)\)", text_of("ARCHITECTURE.md"), re.M)
        self.assertEqual(toc, [slug(h) for h in headings])

    def test_both_readmes_show_the_same_commands(self):
        self.assertEqual(commands("README.md"), commands("README.zh-CN.md"))
        self.assertTrue(len(commands("README.md")) >= 8)

    def test_both_readmes_have_the_same_sections(self):
        counts = [len(re.findall(r"^## ", text_of(name), re.M)) for name in ("README.md", "README.zh-CN.md")]
        self.assertEqual(counts[0], counts[1])
        for name in ("README.md", "README.zh-CN.md"):
            self.assertEqual(text_of(name).count("```mermaid"), 1, name)
            self.assertIn("ARCHITECTURE.md", text_of(name))
            self.assertIn("LICENSE", text_of(name))

    def test_the_readmes_example_brief_is_what_the_quickstart_really_prints(self):
        output = run(QUICKSTART).stdout
        printed = re.search(r"\[3/5\].*?\n  \$ .*\n((?:    \| .*\n)+)", output).group(1)
        real = [re.sub(r"\d\d-\d\d", "MM-DD", line[6:]) for line in printed.splitlines()]
        for name in ("README.md", "README.zh-CN.md"):
            block = next(body for lang, body in FENCE.findall(text_of(name)) if body.startswith("学习状态清单"))
            shown = [re.sub(r"\d\d-\d\d", "MM-DD", line) for line in block.splitlines()]
            with self.subTest(doc=name):
                self.assertEqual(shown, real)

    def test_each_readmes_question_gets_the_tiers_its_table_shows(self):
        """Asked at the quickstart's step 3, each README's question gets the same tiers as the quickstart's own message,
        and the README's table shows exactly those tiers. Retrieval is lexical, so a reworded question can silently
        lose a concept ("skip connections" does not match the alias "skip connection")."""
        quickstart = load_quickstart()
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "state.sqlite3"
            cli(db, "graph", quickstart.TOPIC, "--revision", "0", payload=quickstart.GRAPH)
            cli(db, "ask", quickstart.TOPIC, "r-demo-01", payload=quickstart.QUESTIONS)
            cli(db, "observe", quickstart.TOPIC, "m-demo-01", payload=quickstart.ANSWERS)

            def tiers(message):
                record = cli(db, "brief", "--prompt", message, "--recent-hours", "0", "--json")
                return {item["concept"]: item["tier"] for item in record["items"]}

            expected = tiers(quickstart.MESSAGE)
            self.assertEqual(set(expected), {"residual-connection", "softmax-normalize"})
            for name, pattern in QUESTION.items():
                question = re.search(pattern, text_of(name)).group(1)
                with self.subTest(doc=name, question=question):
                    self.assertEqual(tiers(question), expected)
                    for concept, tier in expected.items():
                        self.assertIn(f"| {CONCEPT_NAME[name][concept]} | **{TIER_WORD[name][tier]}**", text_of(name))

    def test_the_honest_framing_is_present_in_every_entry_point(self):
        english, chinese, architecture = (text_of(n) for n in DOCS)
        self.assertIn("Experimental lightweight middleware / reference architecture for cognitive-state-driven AI explanations", english)
        self.assertIn("has not been measured", english)
        self.assertIn("实验性的轻量中间件", chinese)
        self.assertIn("还没有被测量过", chinese)
        self.assertIn("Status: experimental", architecture)
        self.assertIn("Does it work out of the box from an empty database?", english)
        self.assertIn("从空数据库开始，开箱即用吗？", chinese)

    def test_architecture_covers_every_required_topic(self):
        text = re.sub(r"\n(?:> ?)?", " ", text_of("ARCHITECTURE.md"))   # sentences are hard-wrapped, some inside quotes
        for needle in ("```mermaid", "flowchart", "sequenceDiagram", "erDiagram", "UserPromptSubmit", "additionalContext",
                       "PreInvocation", "injectSteps", "--on-demand", "learning-graph", "TTS", "LearnHarness",
                       "DeepTutor", "Tutor MCP", "The Learning Harness", "AGPL-3.0", "closed beta", "Apache-2.0",
                       "E1", "E4", "calibrated", "extract-and-merge", "user_version", "meta", "concept_evidence",
                       "node_concepts", "FSRS-6", "not been measured", "unvalidated"):
            self.assertIn(needle, text)
        self.assertEqual(text.count("```mermaid"), 3)


if __name__ == "__main__":
    unittest.main()
