"""The two questions `learning_state.py ask` refuses: a skipped question sent again word for word, and a question about a
node that was answered correctly and is not yet due for review.

Each rule is tested on both sides: refused, and accepted as usual. Times count back from now, because `observe
--occurred-at` refuses the future and `ask` uses the moment it runs: "just answered" is an hour ago, "long due for
review" thirty days ago (an independent correct explanation is first due for review after 7 days).
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import TempDirTestCase, ago, cli, cli_raw, iso  # noqa: E402

import learning_state  # noqa: E402

GRAPH = {"title": "t", "goal": "c", "nodes": [
    {"id": "a", "label": "A", "requires": []},
    {"id": "b", "label": "B", "requires": ["a"]},
    {"id": "c", "label": "C", "requires": ["b"]},
]}


class AskCase(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.db = self.dir / "state.sqlite3"
        cli(self.db, "graph", "t", "--revision", "0", payload=GRAPH)

    def ok(self, *args, data):
        return cli(self.db, *args, payload=data)

    def refused(self, *args, data):
        result = cli_raw(self.db, *args, payload=data)
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr

    def answer(self, event, node, when, outcome="correct", assistance="none", round_id=None):
        item = {"node": node, "kind": "explain", "outcome": outcome, "assistance": assistance, "evidence": "x"}
        if round_id:
            item["round"] = round_id
        self.ok("observe", "t", event, "--occurred-at", iso(when), data=[item])


class SkippedQuestionTest(AskCase):
    def test_a_skipped_question_is_not_sent_again_word_for_word(self):
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "Q1: What is A?"}])
        # A new number, bold and extra spaces: still the same question. Its round is still open, so the message says
        # to list it again under its original number.
        error = self.refused("ask", "t", "r2", "--replace", data=[{"node": "a", "prompt": "**Question 3**: What is  A?"}])
        self.assertIn("question 1 has the same text as question 1 of round r1", error)
        self.assertIn("list it again under its original number", error)
        self.assertIn("--user-requested", error)
        self.ok("ask", "t", "r2", "--replace", data=[{"node": "a", "prompt": "Question 3: What does A take as input?"}])
        # r2 replaced r1, which is no longer open: sending it again is still refused, without the original-number hint.
        error = self.refused("ask", "t", "r3", "--replace", data=[{"node": "a", "prompt": "Q1: What is A?"}])
        self.assertIn("question 1 of round r1", error)
        self.assertNotIn("original number", error)
        self.ok("ask", "t", "r3", "--replace", "--user-requested", data=[{"node": "a", "prompt": "Q1: What is A?"}])

    def test_chinese_question_numbers_are_recognised_too(self):
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "题 1：A 是什么？"}])
        error = self.refused("ask", "t", "r2", "--replace", data=[{"node": "a", "prompt": "**第 3 题**（节点 a）：A 是 什么？"}])
        self.assertIn("question 1 of round r1", error)

    def test_the_question_left_open_in_a_half_answered_round_counts(self):
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "A?"}, {"node": "b", "prompt": "B?"}])
        self.answer("e1", "a", ago(minutes=5), outcome="partial", round_id="r1")
        error = self.refused("ask", "t", "r2", "--replace", data=[{"node": "b", "prompt": "B?"}])
        self.assertIn("question 2 of round r1", error)
        self.assertIn("list it again under its original number", error)

    def test_a_question_the_user_answered_can_be_asked_again(self):
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "What is A?"}])
        self.answer("e1", "a", ago(minutes=5), outcome="incorrect", round_id="r1")
        self.ok("ask", "t", "r2", data=[{"node": "a", "prompt": "What is A?"}])
        # Asked again, then skipped: the latest registration decides, and it may not be sent again word for word.
        error = self.refused("ask", "t", "r3", "--replace", data=[{"node": "a", "prompt": "What is A?"}])
        self.assertIn("question 1 of round r2", error)

    def test_a_skipped_question_answered_later_can_be_asked_again(self):
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "What is A?"}])
        self.ok("ask", "t", "r2", "--replace", "--user-requested", data=[{"node": "a", "prompt": "What is A?"}])
        self.answer("e1", "a", ago(minutes=5), outcome="partial", round_id="r2")
        self.ok("ask", "t", "r3", data=[{"node": "a", "prompt": "What is A?"}])

    def test_retrying_the_same_registration_still_succeeds(self):
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "What is A?"}])
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "What is A?"}])


class AnsweredNodeTest(AskCase):
    def test_a_node_just_answered_independently_is_not_asked_again(self):
        self.answer("e1", "a", ago(hours=1))
        error = self.refused("ask", "t", "r1", data=[{"node": "a", "prompt": "What is A?"}])
        self.assertIn("question 1 checks node a, which the user answered independently and correctly on", error)
        self.assertIn("not quizzed again before its review", error)
        self.assertIn("--user-requested", error)
        self.ok("ask", "t", "r1", "--user-requested", data=[{"node": "a", "prompt": "What is A?"}])

    def test_nodes_that_still_need_checking_are_asked_as_usual(self):
        self.answer("e1", "a", ago(days=30))                         # long due for review
        self.answer("e2", "b", ago(hours=1), assistance="hinted")    # right only after a hint: not verified
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "A?"}, {"node": "b", "prompt": "B?"},
                                         {"node": "c", "prompt": "C?"}])

    def test_a_later_mistake_reopens_the_node(self):
        self.answer("e1", "a", ago(hours=2))
        self.answer("e2", "a", ago(hours=1), outcome="partial")
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "A?"}])

    def test_retrying_a_registration_made_before_the_answer_still_succeeds(self):
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "A?"}])
        self.answer("e1", "a", ago(minutes=1), round_id="r1")
        self.ok("ask", "t", "r1", data=[{"node": "a", "prompt": "A?"}])


class PromptKeyTest(unittest.TestCase):
    def test_numbers_emphasis_and_whitespace_do_not_make_a_new_question(self):
        same = ("Q4. What is A?", "**Question 1 (node a):** What is A?", "2) What  is A?", "What is A?")
        self.assertEqual({learning_state.prompt_key(prompt) for prompt in same}, {"WhatisA?"})
        self.assertEqual(learning_state.prompt_key("题 1：A 是什么？"), learning_state.prompt_key("**第 3 题**（节点 a）：A 是 什么？"))
        self.assertNotEqual(learning_state.prompt_key("What is A?"), learning_state.prompt_key("What is B?"))

    def test_only_the_leading_number_is_dropped(self):
        """A number inside the question is part of the question."""
        self.assertNotEqual(learning_state.prompt_key("Scores are [2, 0]. Weights?"),
                            learning_state.prompt_key("Scores are [3, 0]. Weights?"))
        self.assertNotEqual(learning_state.prompt_key("Q1: 2 + 2?"), learning_state.prompt_key("Q1: 3 + 2?"))


if __name__ == "__main__":
    unittest.main()
