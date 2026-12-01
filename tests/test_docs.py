"""The documentation stays true: commands exist, links resolve, the README's example is the real output."""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import QUICKSTART, ROOT, run  # noqa: E402

DOCS = ("README.md", "README.zh-CN.md", "ARCHITECTURE.md")
FENCE = re.compile(r"```(\w*)\n(.*?)```", re.S)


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
