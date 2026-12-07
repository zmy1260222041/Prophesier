"""Tiering (belief), the pre-answer brief, user feedback and the measure command."""

import json
import sys
from contextlib import closing
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import SCRIPT, Base, ago, answer, cli, cli_raw, connect, iso, now, observe, run  # noqa: E402

from dialogue_learning import belief, brief  # noqa: E402
from dialogue_learning import concepts as cl  # noqa: E402

PARTIAL = "formula right, arithmetic wrong"


class TierRulesTest(Base):
    """`belief.tier_of` is a pure function of the evidence ordering."""

    @staticmethod
    def item(at, rank=0, seq=1):
        return {"at": at, "seq": seq, "order": (at, rank, seq), "how": "how", "detail": "detail"}

    def test_the_most_recent_evidence_decides(self):
        item = self.item
        cases = [
            ({}, "一句带过"),
            ({"weak": item("2026-01-01")}, "一句带过"),
            ({"strong": item("2026-01-01")}, "当已知"),
            ({"negative": item("2026-01-01")}, "展开"),
            ({"strong": item("2026-01-02"), "negative": item("2026-01-01")}, "当已知"),
            ({"strong": item("2026-01-01"), "negative": item("2026-01-02")}, "展开"),
            ({"weak": item("2026-01-03"), "negative": item("2026-01-02")}, "一句带过"),
            ({"strong": item("2026-01-01"), "weak": item("2026-01-03"), "negative": item("2026-01-02")}, "当已知"),
        ]
        for evidence, expected in cases:
            with self.subTest(evidence=sorted(evidence)):
                self.assertEqual(belief.tier_of(evidence), expected)

    def test_on_a_tie_feedback_counts_as_later_than_an_answer(self):
        same_second = "2026-01-01T00:00:00+00:00"
        answered = self.item(same_second, rank=belief.ASSESSMENT, seq=9)
        corrected = self.item(same_second, rank=belief.FEEDBACK, seq=1)
        self.assertEqual(belief.tier_of({"strong": answered, "negative": corrected}), "展开")
        self.assertEqual(belief.tier_of({"negative": answered, "weak": corrected}), "一句带过")


class BeliefTest(Base):
    """How node evidence reaches concepts, and where each concept ends up."""

    def test_a_correct_answer_marks_every_concept_of_the_node(self):
        observe(self.db_path, "t", "e1", [answer("loss", "apply", "correct", "computed -ln 0.4")])
        tiers = self.tiers("neg-log-likelihood", "softmax-normalize", "linear-score")
        self.assertEqual([tiers[c]["tier"] for c in ("neg-log-likelihood", "softmax-normalize")], ["当已知"] * 2)
        self.assertEqual(tiers["linear-score"], {"tier": "一句带过", "reason": "还没有作答记录"})

    def test_a_wrong_answer_blames_only_the_primary_concept(self):
        # `loss` is mostly about negative log-likelihood: a slip there must not suggest softmax is shaky too.
        observe(self.db_path, "t", "e1", [answer("loss", "apply", "partial", PARTIAL)])
        tiers = self.tiers("neg-log-likelihood", "softmax-normalize")
        self.assertEqual(tiers["neg-log-likelihood"]["tier"], "展开")
        self.assertIn(f"上次部分对：{PARTIAL}", tiers["neg-log-likelihood"]["reason"])
        self.assertEqual(tiers["softmax-normalize"]["reason"], "还没有作答记录")

    def test_the_latest_evidence_wins_in_both_directions(self):
        early, later = ago(days=3), ago(days=2)
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "partial", "forgot the division")], at=iso(early))
        self.assertEqual(self.tiers("softmax-normalize", at=early + timedelta(hours=1))["softmax-normalize"]["tier"], "展开")
        observe(self.db_path, "t", "e2", [answer("softmax", "explain", "correct", "exponentiate, then divide")], at=iso(later))
        self.assertEqual(self.tiers("softmax-normalize", at=later + timedelta(hours=1))["softmax-normalize"]["tier"], "当已知")
        observe(self.db_path, "t", "e3", [answer("softmax", "explain", "incorrect", "said it just exponentiates")])
        tier = self.tiers("softmax-normalize")["softmax-normalize"]
        self.assertEqual(tier["tier"], "展开")
        self.assertIn("上次答错", tier["reason"])

    def test_saying_i_dont_understand_beats_an_older_correct_answer_from_another_topic(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")], at=iso(ago(days=3)))
        observe(self.db_path, "u", "e2", [answer("s", "self_report", "unclear", "cannot tell scores from probabilities")],
                at=iso(ago(days=2)))
        tier = self.tiers("softmax-normalize")["softmax-normalize"]
        self.assertEqual(tier["tier"], "展开")
        self.assertIn("用户说过不懂：cannot tell scores from probabilities", tier["reason"])

    def test_weak_evidence_only_reaches_a_one_sentence_gloss(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "self_report", "understood", "said got it")])
        claimed = self.tiers("softmax-normalize")["softmax-normalize"]
        self.assertEqual((claimed["tier"], claimed["reason"]), ("一句带过", "自报懂了"))
        observe(self.db_path, "u", "e2", [answer("z", "apply", "correct", "followed the worked example", assistance="shown")])
        self.assertEqual(self.tiers("residual-addition")["residual-addition"]["reason"], "有提示才答对")

    def test_verification_expires_into_a_one_sentence_gloss(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        known = self.tiers("softmax-normalize")["softmax-normalize"]
        self.assertEqual(known["tier"], "当已知")
        self.assertIn("独立答对", known["reason"])
        expired = self.tiers("softmax-normalize", at=now() + timedelta(days=30))["softmax-normalize"]
        self.assertEqual((expired["tier"], expired["reason"]), ("一句带过", "以前独立答对，已到复查时间"))

    def test_a_mention_alone_is_not_evidence(self):
        observe(self.db_path, "t", "e1", [{"node": "softmax", "kind": "mention", "source": "spontaneous",
                                           "evidence": "asked in passing"}])
        self.assertEqual(self.tiers("softmax-normalize")["softmax-normalize"]["reason"], "还没有作答记录")

    def test_evidence_survives_when_its_node_leaves_the_graph(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        cli(self.db_path, "graph", "t", "--revision", "1", payload={"title": "Softmax loss", "goal": "loss", "nodes": [
            {"id": "scores", "label": "Linear scores", "requires": []},
            {"id": "loss", "label": "Negative log loss", "requires": ["scores"]}]})
        self.assertEqual(self.tiers("softmax-normalize")["softmax-normalize"]["tier"], "当已知")

    def test_feedback_moves_the_concept_and_the_latest_word_stands(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        cli(self.db_path, "feedback", "softmax-normalize", "--outcome", "unclear", "--note", "A: lost me")
        tier = self.tiers("softmax-normalize")["softmax-normalize"]
        self.assertEqual(tier["tier"], "展开")
        self.assertIn("用户回过「不懂」：A: lost me", tier["reason"])
        cli(self.db_path, "feedback", "softmax-normalize", "--outcome", "verbose")      # "I do know this"
        self.assertEqual(self.tiers("softmax-normalize")["softmax-normalize"]["tier"], "当已知",
                         "the earlier independent answer counts again")
        observe(self.db_path, "t", "e2", [answer("loss", "apply", "partial", PARTIAL)])
        cli(self.db_path, "feedback", "neg-log-likelihood", "--outcome", "verbose")
        tier = self.tiers("neg-log-likelihood")["neg-log-likelihood"]
        self.assertEqual((tier["tier"], tier["reason"]), ("一句带过", "用户说过「这个我知道」"),
                         "'I know this' lifts an expanded concept only to a gloss, never to known")

    def test_feedback_in_the_same_second_as_the_answer_still_wins(self):
        """Regression: assessments.seq and concept_evidence.seq are different counters and must not be compared."""
        moment = iso(ago(hours=1))
        observe(self.db_path, "t", "e1", [answer("scores", "explain", "correct", "filler"),
                                          answer("softmax", "explain", "correct", "explained it")], at=moment)
        with closing(connect(self.db_path)) as db, db:   # the answer got seq 2; the feedback gets seq 1
            db.execute("INSERT INTO concept_evidence (concept, kind, outcome, detail, created_at) "
                       "VALUES ('softmax-normalize', 'feedback', 'unclear', 'lost me', ?)", (moment,))
        self.assertEqual(self.tiers("softmax-normalize")["softmax-normalize"]["tier"], "展开")

    def test_feedback_older_than_a_later_answer_does_not_stick(self):
        with closing(connect(self.db_path)) as db, db:
            db.execute("INSERT INTO concept_evidence (concept, kind, outcome, detail, created_at) "
                       "VALUES ('softmax-normalize', 'feedback', 'unclear', 'lost me', ?)", (iso(ago(hours=5)),))
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")], at=iso(ago(hours=1)))
        self.assertEqual(self.tiers("softmax-normalize")["softmax-normalize"]["tier"], "当已知")


class BriefTest(Base):
    def test_hit_lines_follow_the_tiers(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        text = self.brief(message="what is softmax")["text"]
        self.assertTrue(text.startswith(brief.HEADER))
        self.assertIn("A 当已知：Softmax turns scores into probabilities（softmax-normalize）——", text)
        self.assertIn("讲到它们会用到的前置概念：1 个都还没有作答记录。", text)   # the linear classifier has no record
        gloss = self.brief(message="what is cross-entropy")["text"]
        self.assertIn("一句带过：Negative log-likelihood（neg-log-likelihood）——还没有作答记录；"
                      "定义：-log p of the correct class.", gloss)
        observe(self.db_path, "t", "e2", [answer("loss", "apply", "partial", PARTIAL)])
        self.assertIn(f"展开：Negative log-likelihood（neg-log-likelihood）——上次部分对：{PARTIAL}",
                      self.brief(message="what is cross-entropy")["text"])

    def test_known_concepts_get_letters_in_the_order_they_are_listed(self):
        observe(self.db_path, "t", "e1", [answer("scores", "explain", "correct", "ok"),
                                          answer("softmax", "explain", "correct", "ok")])
        record = self.brief(message="linear classifier and softmax, how do they connect?")
        self.assertEqual([(i["concept"], i["letter"]) for i in record["items"]],
                         [("linear-score", "A"), ("softmax-normalize", "B")], "most specific alias first")
        self.assertEqual([m["alias"] for m in record["matched"]], ["linear classifier", "softmax"])
        self.assertIn("A 当已知：A linear classifier scores each class", record["text"])
        self.assertIn("B 当已知：Softmax turns scores into probabilities", record["text"])

    def test_prerequisites_with_a_record_are_listed_with_their_tier(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        observe(self.db_path, "t", "e2", [answer("scores", "explain", "incorrect", "mixed up weights and inputs")])
        # One hop only: cross-entropy lists softmax, not softmax's own prerequisite.
        self.assertIn("前置概念：A 当已知 Softmax turns scores into probabilities。",
                      self.brief(message="what is cross-entropy")["text"])
        self.assertIn("前置概念：展开 A linear classifier scores each class——上次答错",
                      self.brief(message="what is softmax")["text"])
        self.assertNotIn("前置概念", self.brief(message="what is a linear classifier")["text"])

    def test_nothing_to_say_means_nothing_injected(self):
        self.assertEqual(self.brief(message="please zip my code")["text"], "")
        self.assertEqual(self.brief(message="   ")["text"], "")
        self.assertEqual(self.brief()["text"], "")

    def test_the_topic_block_covers_messages_that_name_no_concept(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        cli(self.db_path, "ask", "t", "r1", payload=[{"node": "loss", "prompt": "Why take the negative log?"}])
        self.touch("u", seconds_ago=3600)
        text = self.brief(message="answer to question 1: true", recent_hours=6)["text"]
        self.assertIn("主题续接", text)
        self.assertIn("第 1 题（节点 loss）：Why take the negative log?", text)
        self.assertIn("已清楚：Exponentiate, normalise（共 1 个）", text)
        self.assertIn("其余节点：没有任何记录 2 个", text)   # scores, and loss (which still needs negative log-likelihood)

    def test_the_topic_block_reports_concepts_known_from_another_topic(self):
        observe(self.db_path, "u", "e1", [answer("s", "explain", "correct", "explained it in the other topic")])
        self.touch("t", seconds_ago=0)
        self.touch("u", seconds_ago=60)
        text = self.brief(message="continue", recent_hours=6)["text"]
        # A node counts only when every concept it uses was verified elsewhere: `loss` also needs NLL.
        self.assertIn("本主题没有记录、但用到的概念在别的主题独立答对过：Exponentiate, normalise（共 1 个）", text)
        self.assertIn("其余节点：没有任何记录 2 个", text)

    def test_the_topic_block_lists_self_reported_nodes_apart_from_blank_ones(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "self_report", "understood", "said they got it")])
        observe(self.db_path, "t", "e2", [dict(answer("scores", "apply", "correct", "right after seeing the example"),
                                               assistance="shown")])
        text = self.brief(message="continue", recent_hours=6)["text"]
        self.assertIn("待验证（仅自报/有提示）：", text)
        self.assertIn("Exponentiate, normalise", text)
        self.assertIn("Linear scores", text)
        self.assertIn("其余节点：没有任何记录 1 个", text)   # only `loss` has no record at all

    def test_a_topic_that_went_quiet_is_not_continued(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        self.assertIn("主题续接", self.brief(message="continue", recent_hours=6)["text"])
        self.assertEqual(self.brief(message="continue", recent_hours=6, at=now() + timedelta(hours=7))["text"], "")
        self.assertEqual(self.brief(message="continue", recent_hours=0)["text"], "")

    def test_long_labels_are_cut_and_the_brief_stays_short(self):
        many = [{"id": f"kw{i:02d}-concept", "label": f"A very long concept name number {i} " * 3,
                 "definition": "A long definition sentence. " * 20, "aliases": [f"key{i:02d}"]} for i in range(12)]
        with closing(connect(self.db_path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            cl.upsert_concepts(db, many, "2026-11-01T00:00:00+00:00")
        record = self.brief(message=" ".join(f"key{i:02d}" for i in range(12)), recent_hours=6)
        lines = record["text"].split("\n")
        self.assertLessEqual(len(lines), brief.MAX_LINES + 1, "header plus at most MAX_LINES lines")
        self.assertEqual(sum(1 for line in lines if line.startswith("一句带过：")), brief.MAX_HITS)
        self.assertLessEqual(len(record["text"]), brief.MAX_TEXT + 600)
        self.assertTrue(all(line.endswith("A long definition sentence.") for line in lines if line.startswith("一句带过：")),
                        "only the first sentence of the definition is shown")

    def test_the_log_keeps_matched_aliases_but_never_the_message(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        record = self.brief(message="softmax and my very private question")
        brief.log(self.db_path, now(), record)
        row = self.rows("SELECT * FROM briefs")[0]
        self.assertEqual(json.loads(row["matched"]), [{"concept": "softmax-normalize", "alias": "softmax"}])
        self.assertEqual(json.loads(row["items"])[0],
                         {"concept": "softmax-normalize", "tier": "当已知", "letter": "A", "via": "message"})
        self.assertNotIn("private", json.dumps(dict(row), ensure_ascii=False))
        brief.log(self.dir / "nope" / "x.sqlite3", now(), record)   # logging is best effort: no exception

    def test_topic_mode_groups_every_concept_of_the_topic(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        observe(self.db_path, "t", "e2", [answer("loss", "apply", "partial", PARTIAL)])
        lines = self.brief(topic="t")["text"].split("\n")
        self.assertIn("共 3 个概念", lines[1])
        self.assertEqual(lines[2], "当已知（1 个）：A Softmax turns scores into probabilities")
        self.assertEqual(lines[3], "一句带过（1 个）：都还没有作答记录。")
        self.assertIn("展开（1 个）：", lines)
        self.assertIn(f"- Negative log-likelihood（neg-log-likelihood）——上次部分对：{PARTIAL}", lines)
        cli(self.db_path, "graph", "plain", "--revision", "0",
            payload={"title": "Unmapped", "goal": None, "nodes": [{"id": "a", "label": "A", "requires": []}]})
        self.assertIn("的节点还没有映射到概念。", self.brief(topic="plain")["text"])

    def test_first_sentence(self):
        self.assertEqual(brief.first_sentence("Softmax turns scores into probabilities. It sums to 1."),
                         "Softmax turns scores into probabilities.")
        self.assertEqual(brief.first_sentence("Use e.g. a small example. Then more."), "Use e.g. a small example.")
        self.assertEqual(brief.first_sentence("取指数再归一。然后除以总和。"), "取指数再归一")
        long = brief.first_sentence("word " * 40)
        self.assertTrue(long.endswith("…") and len(long) <= 71)
        self.assertEqual(brief.first_sentence("Line one\nstill the same sentence."), "Line one still the same sentence.")


class BriefCliTest(Base):
    def cli_text(self, *args, data=None):
        return run(SCRIPT, "--db", str(self.db_path), *args, data=data)

    def test_prompt_json_hook_and_topic_outputs(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        text = self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0")
        self.assertEqual(text.returncode, 0)
        self.assertIn("A 当已知：Softmax", text.stdout)
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 0, "a plain --prompt is a preview: not logged")
        record = json.loads(self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0",
                                          "--log", "--json").stdout)
        self.assertEqual(record["items"][0]["letter"], "A")
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 1, "--log writes the row a hook would")
        self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0", "--log", "--no-log")
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 1, "--no-log wins over --log")
        hook = self.cli_text("brief", "--hook", "--recent-hours", "0",
                             data=json.dumps({"prompt": "what is softmax", "session_id": "s"}))
        output = json.loads(hook.stdout)["hookSpecificOutput"]
        self.assertEqual(output["hookEventName"], "UserPromptSubmit")
        self.assertTrue(output["additionalContext"].startswith(brief.HEADER))
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 2, "hook mode logs what it injects")
        empty = self.cli_text("brief", "--hook", "--recent-hours", "0", data='{"prompt": "zip it"}')
        self.assertEqual((empty.returncode, empty.stdout), (0, ""))
        before = self.rows("SELECT count(*) FROM briefs")[0][0]
        topic = self.cli_text("brief", "--topic", "t")
        self.assertIn("当已知（1 个）", topic.stdout)
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], before, "viewing a topic is not logged")

    def test_feedback_by_letter_and_by_id(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0", "--log")
        result = cli(self.db_path, "feedback", "A", "--outcome", "unclear")
        self.assertEqual(result["feedback"][0]["concept"], "softmax-normalize")
        self.assertEqual(result["feedback"][0]["tier"], "展开")
        unknown_letter = self.cli_text("feedback", "B")
        self.assertEqual(unknown_letter.returncode, 2)
        self.assertIn("used the letter B", unknown_letter.stderr)
        self.assertEqual(self.cli_text("feedback", "no-such-concept").returncode, 2)
        repeated = cli(self.db_path, "feedback", "softmax-normalize", "softmax-normalize", "--outcome", "verbose")
        self.assertEqual(len(repeated["feedback"]), 1, "a concept named twice is recorded once")

    def test_a_letter_resolves_to_the_latest_brief_that_used_it(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "ok"),
                                          answer("scores", "explain", "correct", "ok")])
        self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0", "--log")             # A = softmax
        self.cli_text("brief", "--prompt", "what is a linear classifier", "--recent-hours", "0", "--log")  # A = linear-score
        self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0")   # a preview must not take A back
        self.assertEqual(cli(self.db_path, "feedback", "A")["feedback"][0]["concept"], "linear-score")

    def test_two_briefs_in_the_same_second_are_ordered_by_insertion_not_by_their_random_ids(self):
        moment = iso(now())
        with closing(connect(self.db_path)) as db, db:
            for brief_id, concept in (("b-20260101-000000-ffff", "linear-score"), ("b-20260101-000000-0000", "softmax-normalize")):
                db.execute("INSERT INTO briefs (id, created_at, topic, matched, items, params_version) VALUES (?, ?, NULL, '[]', ?, 'x')",
                           (brief_id, moment, json.dumps([{"concept": concept, "tier": "当已知", "letter": "A", "via": "message"}])))
        # The id that sorts last was written first; the brief written last must win.
        self.assertEqual(cli(self.db_path, "feedback", "A")["feedback"][0]["concept"], "softmax-normalize")

    def test_feedback_note_is_stored_as_the_users_own_words(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        cli(self.db_path, "feedback", "softmax-normalize", "--note", "why divide by the sum?")
        row = self.rows("SELECT kind, outcome, detail FROM concept_evidence")[0]
        self.assertEqual((row["kind"], row["outcome"], row["detail"]), ("feedback", "unclear", "why divide by the sum?"))

    def test_measure_reports_briefs_and_feedback(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "self_report", "unclear", "lost me")])
        self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0", "--log")
        self.cli_text("brief", "--prompt", "please zip my code", "--recent-hours", "0", "--log")
        cli(self.db_path, "feedback", "softmax-normalize")
        result = cli(self.db_path, "measure")
        self.assertEqual(result["briefs"]["total"], 1, "only briefs that said something are logged")
        self.assertEqual(result["briefs"]["with_concept_hits"], 1)
        self.assertEqual(result["briefs"]["treated_as_known"], 0)
        self.assertEqual(result["briefs"]["feedback"], {"unclear": 1, "verbose": 0})
        self.assertIsNone(result["briefs"]["missed_explanations_per_100_known"], "no known concept, no rate")
        self.assertEqual(sum(w.get("spontaneous_unclear", 0) for w in result["by_week"]), 1)
        self.assertEqual(result["first_attempts"]["attempts"], 0)

    def test_the_missed_explanation_rate_counts_feedback_per_known_concept(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        for _ in range(4):
            self.cli_text("brief", "--prompt", "what is softmax", "--recent-hours", "0", "--log")
        cli(self.db_path, "feedback", "A", "--outcome", "unclear")
        briefs = cli(self.db_path, "measure")["briefs"]
        self.assertEqual((briefs["treated_as_known"], briefs["feedback"]["unclear"]), (4, 1))
        self.assertEqual(briefs["missed_explanations_per_100_known"], 25.0)
        self.assertEqual(briefs["items_by_source_and_tier"], {"message:当已知": 4})

    def test_invalid_feedback_arguments_are_refused(self):
        self.assertEqual(cli_raw(self.db_path, "feedback").returncode, 2)
        self.assertEqual(cli_raw(self.db_path, "feedback", "A", "--outcome", "maybe").returncode, 2)


if __name__ == "__main__":
    import unittest
    unittest.main()
