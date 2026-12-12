"""scripts/rule_violations.py: each check runs on made-up session transcripts, on both sides (violated and not).

The transcripts follow Claude Code's .jsonl format: the user's message and each content block of the assistant on a
line of their own, and the brief a hook injected as an attachment. test_stop_check.py builds its transcripts with the
helpers defined here.
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import ROOT, TempDirTestCase, run  # noqa: E402

SCRIPT = ROOT / "scripts" / "rule_violations.py"
sys.path.insert(0, str(ROOT / "scripts"))

from rule_violations import scan, state_calls  # noqa: E402

DAY = "2026-12-01T20:"


def user(minute, text):
    return {"type": "user", "timestamp": f"{DAY}{minute}Z", "message": {"role": "user", "content": text}}


def text(minute, body):
    return {"type": "assistant", "timestamp": f"{DAY}{minute}Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": body}]}}


def bash(minute, command):
    return {"type": "assistant", "timestamp": f"{DAY}{minute}Z", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}


def tool(minute, name, payload):
    return {"type": "assistant", "timestamp": f"{DAY}{minute}Z", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "name": name, "input": payload}]}}


def brief(minute, body):
    return {"type": "attachment", "timestamp": f"{DAY}{minute}Z", "parentUuid": "x",
            "attachment": {"type": "hook_additional_context", "content": [body], "hookEvent": "UserPromptSubmit"}}


OBSERVE = bash("00:05", "python3 ~/Prophesier/learning_state.py observe t e1 <<'EOF'\n{}\nEOF")
LONG = "An explanation. " * 30
HEADER = "学习状态清单（learning_state.py brief）\n"
KNOWN_A = HEADER + "消息里提到的概念：\nA 当已知：Softmax（softmax-normalize）——answered on 12-01"
QUESTIONS = "## Check questions\n\n**Question 1** (node a): first\n\n**Question 2** (node b): second\n"


class ScanCase(TempDirTestCase):
    def write(self, entries, name="s"):
        (self.dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in entries), encoding="utf-8")

    def result(self, check):
        _, totals = scan([str(self.dir)])
        bucket = totals[check]
        return bucket["applicable"], bucket["violations"]


class TeachingTurnTest(ScanCase):
    def test_reading_the_state_alone_is_not_a_teaching_turn(self):
        self.write([user("00:00", "fix my packaging script"), brief("00:00", KNOWN_A),
                    bash("00:02", "python3 learning_state.py topics"), text("00:40", "Done.")])
        self.assertEqual(self.result("known-line"), (0, 0))

    def test_state_calls_recognise_variables_and_python_wrappers(self):
        self.assertEqual(state_calls("T=/a/learning_state.py; python3 $T ask t r1 < q.json"), {"ask"})
        self.assertEqual(state_calls("python3 - <<'EOF'\nsubprocess.run(['python3','learning_state.py','observe'])\nEOF"),
                         {"observe"})

    def test_text_about_the_tool_is_not_a_call(self):
        self.assertEqual(state_calls("python3 - <<'EOF'\n# usage: python3 $T ask ..., learning_state\nEOF"), set())
        self.write([user("00:00", "edit the script"), brief("00:00", KNOWN_A),
                    tool("00:02", "Edit", {"new_string": "run(['python3', 'learning_state.py', 'observe'])"}),
                    text("00:40", "Edited.")])
        self.assertEqual(self.result("known-line"), (0, 0), "code that Edit writes into a file is not a call")


class KnownLineTest(ScanCase):
    def test_the_line_is_required_when_the_brief_has_letters(self):
        self.write([user("00:00", "q"), brief("00:00", KNOWN_A), OBSERVE,
                    text("00:20", "Explanation.\n本轮当作已知：A Softmax。哪个不懂回字母。"),
                    user("01:00", "q"), brief("01:00", KNOWN_A), bash("01:05", "python3 learning_state.py observe t e2"),
                    text("01:20", "Explanation.\nAssumed known this turn: A Softmax. Reply with a letter if any is unclear."),
                    user("02:00", "q"), brief("02:00", KNOWN_A), bash("02:05", "python3 learning_state.py observe t e3"),
                    text("02:20", "An explanation without the line"),
                    user("03:00", "q"), brief("03:00", HEADER + "主题续接（只在用户这条消息继续这个主题时相关）：t"),
                    bash("03:05", "python3 learning_state.py observe t e4"), text("03:20", "no letters, nothing to check")])
        self.assertEqual(self.result("known-line"), (3, 1), "either language of the line counts")

    def test_a_letter_inside_the_prerequisite_line_counts(self):
        """Only the prerequisites are assumed known: the brief's letter is not at the start of a line."""
        prerequisite = HEADER + "消息里提到的概念：\n一句带过：Attention（attention）——no record\n" \
                                "讲到它们会用到的前置概念：A 当已知 Softmax；一句带过 Dot product（no record）。"
        self.write([user("00:00", "q"), brief("00:00", prerequisite), OBSERVE, text("00:20", LONG)])
        self.assertEqual(self.result("known-line"), (1, 1))

    def test_unlettered_tiers_need_no_line(self):
        self.write([user("00:00", "q"), brief("00:00", HEADER + "消息里提到的概念：\n一句带过：Softmax（softmax）——no record"),
                    OBSERVE, text("00:20", LONG)])
        self.assertEqual(self.result("known-line"), (0, 0))


class ObserveAfterTest(ScanCase):
    def test_observe_is_checked_only_when_the_reply_looks_like_an_answer(self):
        self.write([user("00:00", "q"), text("00:10", QUESTIONS),
                    user("01:00", "1 yes, 2 no"), text("01:10", "Right."),
                    user("02:00", "q"), text("02:10", QUESTIONS.replace("Question 1", "Question 5")),
                    user("03:00", "your formula did not render"), text("03:10", "Sent again."),
                    user("04:00", "q"), text("04:10", QUESTIONS.replace("Question 1", "Question 6")),
                    user("05:00", "那应该是选C了"), bash("05:05", "python3 learning_state.py observe t e9"),
                    text("05:10", "Right.")])
        self.assertEqual(self.result("observe-after"), (2, 1), "the comment is not an answer")

    def test_english_and_chinese_answers_are_recognised(self):
        answers = ("Q1: yes. Q2: they stay the same", "yes, and the weights do not change", "Got it",
                   "第 1 题：不变", "是，权重不变")
        entries = []
        for hour, answer in enumerate(answers):
            entries += [user(f"{hour * 2:02d}:00", "q"), bash(f"{hour * 2:02d}:05", "python3 learning_state.py ask t r1 < q"),
                        text(f"{hour * 2:02d}:10", "Two questions for you."),
                        user(f"{hour * 2 + 1:02d}:00", answer), text(f"{hour * 2 + 1:02d}:10", "Right.")]
        self.write(entries)
        self.assertEqual(self.result("observe-after"), (len(answers), len(answers)))

    def test_questions_registered_with_ask_count_without_a_heading(self):
        self.write([user("00:00", "q"), bash("00:05", "python3 learning_state.py ask t r1 <<'EOF'\n[]\nEOF"),
                    text("00:10", "What happens to the weights?"),
                    user("01:00", "1. they stay the same"), bash("01:05", "python3 learning_state.py observe t e2"),
                    text("01:10", "Right.")])
        self.assertEqual(self.result("observe-after"), (1, 0))


class ScopeTest(ScanCase):
    def test_a_forked_session_is_not_counted_twice(self):
        entries = [user("00:00", "q"), brief("00:00", KNOWN_A), OBSERVE, text("00:10", LONG)]
        self.write(entries, "parent")
        self.write(entries + [user("01:00", "q again"), brief("01:00", KNOWN_A),
                              bash("01:05", "python3 learning_state.py observe t e2"),
                              text("01:10", "本轮当作已知：A Softmax。哪个不懂回字母。")], "fork")
        self.assertEqual(self.result("known-line"), (2, 1))

    def test_the_cli_prints_json_and_rejects_a_bad_since(self):
        self.write([user("00:00", "q"), brief("00:00", KNOWN_A), OBSERVE, text("00:10", LONG)])
        result = run(SCRIPT, str(self.dir), "--json", "--examples", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = {row["check"]: row for row in json.loads(result.stdout)["checks"]}
        self.assertEqual(set(rows), {"known-line", "observe-after"})
        self.assertEqual((rows["known-line"]["applicable"], rows["known-line"]["violations"]), (1, 1))
        self.assertEqual(len(rows["known-line"]["examples"]), 1)
        self.assertEqual(rows["known-line"]["rule_section"], "State your assumptions")
        table = run(SCRIPT, str(self.dir))
        self.assertIn("1 session(s)", table.stdout)
        self.assertIn('"Record what the user showed"', table.stdout)
        bad = run(SCRIPT, str(self.dir), "--since", "last week")
        self.assertEqual(bad.returncode, 2)
        self.assertNotIn("Traceback", bad.stderr)

    def test_a_folder_without_sessions_is_an_error_not_a_silent_zero(self):
        empty = run(SCRIPT, str(self.dir / "nothing-here"))
        self.assertEqual(empty.returncode, 2)
        self.assertIn("no *.jsonl session files", empty.stderr)
        default = run(SCRIPT)   # the sandbox HOME has no ~/.claude/projects
        self.assertEqual(default.returncode, 2)
        self.assertIn("does not exist", default.stderr)
        self.assertNotIn("Traceback", empty.stderr + default.stderr)


if __name__ == "__main__":
    unittest.main()
