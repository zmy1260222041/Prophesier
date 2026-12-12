"""hooks/claude_stop_check.py: before a turn ends, check two steps of the rule and hold the turn once if one is missing.

Transcripts are built with the helpers of test_rule_violations.py. The hook runs the way Claude Code runs it: JSON on
stdin; to hold the turn it writes {"decision": "block", "reason": ...} to stdout, otherwise nothing; the exit code is
always 0. Every test points the database, and with it the record of held turns, at its own temporary folder.
"""

import json
import shlex
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))

from helpers import CLAUDE_HOOK, CLAUDE_INSTALLER, ROOT, TempDirTestCase, run  # noqa: E402
from test_rule_violations import LONG, OBSERVE, bash, brief, text, user  # noqa: E402

import claude_stop_check  # noqa: E402

HOOK = ROOT / "hooks" / "claude_stop_check.py"
BRIEF = ("学习状态清单（learning_state.py brief）\n消息里提到的概念：\n"
         "A 当已知：Residual connection（residual-addition）——answered independently on 12-03\n"
         "讲到它们会用到的前置概念：B 当已知 Softmax turns scores into probabilities。")
KNOWN = "本轮当作已知：A Residual connection；B Softmax turns scores into probabilities。哪个不懂回字母。"
KNOWN_EN = ("Assumed known this turn: A Residual connection; B Softmax turns scores into probabilities. "
            "Reply with a letter if any is unclear.")
ASK = bash("00:05", "python3 learning_state.py ask t r1 <<'EOF'\n[]\nEOF")
QUESTIONS = "## Check questions\n\n**Question 1** (node a): first\n\n**Question 2** (node b): second\n"


def stop_feedback(minute, reason):
    """What Claude Code logs after a held turn: a meta user message, not a new message from the user."""
    entry = user(minute, f"Stop hook feedback: {reason}")
    entry["isMeta"] = True
    return entry


class StopCheckCase(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.transcript = self.dir / "session.jsonl"
        self.env = {"DIALOGUE_LEARNING_DB": str(self.dir / "state.sqlite3")}

    def write(self, *entries):
        self.transcript.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries), encoding="utf-8")

    def stop(self, last_message="", active=False, raw=None, session="s1", **env):
        event = {"session_id": session, "transcript_path": str(self.transcript), "hook_event_name": "Stop",
                 "stop_hook_active": active, "last_assistant_message": last_message}
        result = run(HOOK, data=raw if raw is not None else json.dumps(event), env={**self.env, **env})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertTrue(result.stdout.isascii(), "ASCII JSON survives any stdout encoding")
        return json.loads(result.stdout)["reason"] if result.stdout.strip() else None

    def held(self, **kwargs):
        """The reason of a turn that must be held; a silent hook fails here, not with a TypeError further on."""
        reason = self.stop(**kwargs)
        self.assertIsNotNone(reason, "the hook let the turn end")
        return reason


class HoldTest(StopCheckCase):
    def test_a_teaching_turn_without_the_line_is_held_once(self):
        self.write(user("00:00", "why does a residual let the gradient through"), brief("00:00", BRIEF), OBSERVE,
                   text("00:20", LONG))
        reason = self.held()
        self.assertIn("State your assumptions", reason)
        self.assertIn(KNOWN, reason, "the line is built from the brief, ready to copy")
        self.assertIn(KNOWN_EN, reason)
        self.assertNotIn("Record what the user showed", reason)
        self.assertNotIn("规则", reason, "no private rule numbers")
        self.assertIsNone(self.stop(), "once per user message, also when the model is woken later and stops again")
        self.assertTrue((self.dir / "stop-check.json").exists(), "the record sits next to the database")

    def test_the_continuation_after_a_hold_ends_freely(self):
        self.write(user("00:00", "q"), brief("00:00", BRIEF), OBSERVE, text("00:20", LONG))
        self.assertIsNone(self.stop(active=True))

    def test_the_feedback_message_is_not_a_new_user_message(self):
        """The reason of a held turn is logged as a meta user message: what follows still belongs to the same turn."""
        held = [user("00:00", "q"), brief("00:00", BRIEF), OBSERVE, text("00:20", LONG),
                stop_feedback("00:21", "Dialogue-learning check before the turn ends")]
        self.write(*held, text("00:30", "Noted."))
        self.assertIsNotNone(self.stop(session="lost-record"), "the brief still applies: the line is still missing")
        self.write(*held, text("00:30", KNOWN))
        self.assertIsNone(self.stop(session="another"), "the line added after the hold counts for this turn")

    def test_a_new_user_message_can_be_held_again(self):
        turn = [user("00:00", "q"), brief("00:00", BRIEF), OBSERVE, text("00:20", LONG)]
        self.write(*turn)
        self.assertIsNotNone(self.stop())
        self.write(*turn, user("01:00", "q again"), brief("01:00", BRIEF),
                   bash("01:05", "python3 learning_state.py observe t e2"), text("01:20", LONG))
        self.assertIsNotNone(self.stop())

    def test_an_answer_without_observe_is_held(self):
        asked = {"registered with ask": (ASK, text("00:10", "Two questions for you.")),
                 "under a heading": (OBSERVE, text("00:10", QUESTIONS))}
        for how, questions in asked.items():
            for answer in ("1 yes, 2 no", "Q1: yes. Q2: they stay the same"):
                with self.subTest(questions=how, answer=answer):
                    self.write(user("00:00", "q"), *questions, user("01:00", answer), text("01:10", "Right on both."))
                    reason = self.held(session=f"{how}|{answer}")
                    self.assertIn("Record what the user showed", reason)
                    self.assertIn('"round"', reason)
                    self.assertNotIn("State your assumptions", reason)


class PassTest(StopCheckCase):
    def test_a_turn_that_follows_the_rule_passes(self):
        for line in (KNOWN, KNOWN_EN):
            with self.subTest(line=line[:10]):
                self.write(user("00:00", "q"), brief("00:00", BRIEF), OBSERVE, text("00:20", LONG + "\n" + line))
                self.assertIsNone(self.stop())

    def test_the_last_message_not_yet_in_the_transcript_counts(self):
        self.write(user("00:00", "q"), brief("00:00", BRIEF), OBSERVE, text("00:20", LONG))
        self.assertIsNone(self.stop(last_message=KNOWN))

    def test_turns_that_are_not_teaching_pass(self):
        self.write(user("00:00", "fix my packaging script"), brief("00:00", BRIEF), bash("00:05", "ls"),
                   text("00:20", LONG))
        self.assertIsNone(self.stop())

    def test_an_answer_that_was_recorded_passes(self):
        self.write(user("00:00", "q"), ASK, text("00:10", "Two questions for you."), user("01:00", "1 yes, 2 no"),
                   bash("01:05", "python3 learning_state.py observe t e2"), text("01:10", "Right on both."))
        self.assertIsNone(self.stop())

    def test_a_comment_after_questions_is_not_an_answer(self):
        self.write(user("00:00", "q"), OBSERVE, text("00:10", QUESTIONS),
                   user("01:00", "your formula did not render"), text("01:10", "Sent again."))
        self.assertIsNone(self.stop())

    def test_it_can_be_switched_off(self):
        self.write(user("00:00", "q"), brief("00:00", BRIEF), OBSERVE, text("00:20", LONG))
        self.assertIsNone(self.stop(DIALOGUE_LEARNING_STOP_CHECK="0"))

    def test_bad_input_passes_silently(self):
        for raw in ("", "not json", "[]", "null", json.dumps({"transcript_path": 5}),
                    json.dumps({"transcript_path": str(self.dir / "missing.jsonl")})):
            with self.subTest(raw=raw):
                self.assertIsNone(self.stop(raw=raw))


class NoSqliteTest(StopCheckCase):
    def test_the_stop_check_runs_on_a_python_without_sqlite(self):
        """It reads only the transcript, never the database: a Python built without SQLite still holds the turn."""
        fake = self.dir / "fake" / "sqlite3"
        fake.mkdir(parents=True)
        (fake / "__init__.py").write_text("raise ModuleNotFoundError(\"No module named '_sqlite3'\", name='_sqlite3')\n")
        self.write(user("00:00", "q"), brief("00:00", BRIEF), OBSERVE, text("00:20", LONG))
        self.assertIn("State your assumptions", self.stop(PYTHONPATH=str(fake.parent)))


class InstallerTest(TempDirTestCase):
    """scripts/hook.py installs and removes both hooks together; doctor test-runs the end-of-turn check against a
    made-up transcript."""

    def setUp(self):
        super().setUp()
        self.folder = self.dir / "project"
        self.folder.mkdir()
        self.settings = self.folder / ".claude" / "settings.local.json"
        self.env = {"DIALOGUE_LEARNING_DB": str(self.dir / "state.sqlite3")}

    def installer(self, action):
        return run(CLAUDE_INSTALLER, action, str(self.folder), env=self.env)

    def ok(self, action):
        result = self.installer(action)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def data(self):
        return json.loads(self.settings.read_text())

    def rewrite(self, change):
        data = self.data()
        change(data)
        self.settings.write_text(json.dumps(data))

    def test_install_adds_both_hooks_and_remove_takes_both_out(self):
        self.assertIn("(brief hook, end-of-turn check)", self.ok("install"))
        [group] = self.data()["hooks"]["Stop"]
        parts = shlex.split(group["hooks"][0]["command"])
        self.assertEqual((Path(parts[1]), parts[2:]), (HOOK, ["||", "true"]))
        self.assertEqual(group["hooks"][0]["timeout"], 10)
        self.assertIn("hooks already installed", self.ok("install"))
        status = self.ok("status")
        self.assertIn("brief hook: installed", status)
        self.assertIn("end-of-turn check: installed", status)
        self.assertIn("(brief hook, end-of-turn check)", self.ok("remove"))
        self.assertFalse(self.settings.exists())

    def test_an_install_from_before_the_stop_check_gets_it_and_the_rest_stays_put(self):
        self.ok("install")
        other = {"hooks": [{"type": "command", "command": "echo hi"}]}

        def older(data):
            data["hooks"] = {"UserPromptSubmit": data["hooks"]["UserPromptSubmit"] + [other]}
        self.rewrite(older)
        before = self.data()["hooks"]["UserPromptSubmit"]
        output = self.ok("install")
        self.assertIn("hooks installed: ", output)
        self.assertIn("(end-of-turn check)", output)
        self.assertNotIn("replaced an earlier brief hook", output)
        self.assertEqual(self.data()["hooks"]["UserPromptSubmit"], before, "the unchanged brief hook stays where it is")
        self.assertEqual(len(self.data()["hooks"]["Stop"]), 1)

    def test_a_duplicate_stop_check_is_reported_collapsed_by_install_and_all_removed(self):
        def twice(data):
            data["hooks"]["Stop"].append(data["hooks"]["Stop"][0])
        self.ok("install")
        self.rewrite(twice)
        self.assertIn("end-of-turn check: installed 2 times, so every turn is checked 2 times", self.ok("status"))
        doctor = self.installer("doctor")
        self.assertEqual(doctor.returncode, 1)
        self.assertIn("registered 2 times, so every turn is checked 2 times", doctor.stdout)
        self.ok("install")
        self.assertEqual(len(self.data()["hooks"]["Stop"]), 1)
        self.rewrite(twice)
        self.assertIn("(brief hook, end-of-turn check: 2 registrations)", self.ok("remove"))
        self.assertFalse(self.settings.exists())

    def test_doctor_tries_the_stop_check_on_a_made_up_transcript(self):
        self.ok("install")
        output = self.ok("doctor")
        self.assertIn("a test run against a made-up transcript held the turn that lacked the assumptions line", output)
        self.assertIn("All checks passed.", output)
        self.assertFalse((self.dir / "stop-check.json").exists(), "the test run keeps its record in a temporary folder")

    def test_a_missing_stop_check_is_only_a_note(self):
        self.ok("install")
        self.rewrite(lambda data: data["hooks"].pop("Stop"))
        output = self.ok("doctor")
        self.assertIn("note     not installed (was this folder installed before the end-of-turn check existed?). "
                      "To add it: python3 ", output)
        self.assertIn("end-of-turn check: not installed", self.ok("status"))

    def doctor_with_a_fake_stop_check(self, source):
        """Install, point the Stop hook at a script of the same name elsewhere, and run doctor."""
        fake = self.dir / "elsewhere" / "claude_stop_check.py"
        fake.parent.mkdir()
        fake.write_text(source)
        self.ok("install")

        def elsewhere(data):
            data["hooks"]["Stop"][0]["hooks"][0]["command"] = f"{shlex.quote(sys.executable)} {shlex.quote(str(fake))} || true"
        self.rewrite(elsewhere)
        return self.installer("doctor")

    def test_doctor_says_why_the_stop_check_did_not_hold(self):
        result = self.doctor_with_a_fake_stop_check("import sys\nprint('ImportError: boom', file=sys.stderr)\n")
        self.assertEqual(result.returncode, 1)
        self.assertIn("it ran but did not hold the made-up turn that lacked the assumptions line (ImportError: boom)",
                      result.stdout)

    def test_a_hook_that_holds_for_another_reason_does_not_pass(self):
        """Holding is not enough: a hook that holds every turn would pass a check that only looks for "block"."""
        result = self.doctor_with_a_fake_stop_check(
            'import json\nprint(json.dumps({"decision": "block", "reason": "Keep going."}))\n')
        self.assertEqual(result.returncode, 1)
        self.assertIn("it ran but did not hold the made-up turn that lacked the assumptions line", result.stdout)

    def test_the_brief_hook_is_still_found_where_it_always_was(self):
        """Installing both hooks leaves the brief hook's registration exactly as before."""
        self.ok("install")
        [group] = self.data()["hooks"]["UserPromptSubmit"]
        self.assertEqual(Path(shlex.split(group["hooks"][0]["command"])[1]), CLAUDE_HOOK)
        self.assertEqual(group["hooks"][0]["timeout"], 5)


class ReasonTest(unittest.TestCase):
    def test_the_line_is_built_from_the_brief_or_falls_back_to_placeholders(self):
        self.assertEqual(claude_stop_check.known_line(BRIEF), KNOWN)
        self.assertEqual(claude_stop_check.known_line(BRIEF, english=True), KNOWN_EN)
        self.assertIn("<letter> <concept>", claude_stop_check.known_line("学习状态清单\n一句带过：KV"))


if __name__ == "__main__":
    unittest.main()
