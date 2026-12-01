"""conversation_stats.py: per-turn reply length, waiting time and tool use, from Claude Code session logs."""

import json
import statistics
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from helpers import STATS, TempDirTestCase, run  # noqa: E402

import conversation_stats as stats  # noqa: E402

FIRST_REPLY = "Softmax turns scores into probabilities that sum to one."
SECOND_REPLY = "More detail follows."
THIRD_REPLY = "Sure."


def user(at, text, **extra):
    return {"type": "user", "timestamp": at, "message": {"content": text}, **extra}


def assistant(at, *blocks):
    return {"type": "assistant", "timestamp": at, "message": {"content": list(blocks)}}


def text(value):
    return {"type": "text", "text": value}


def tool_use(command):
    return {"type": "tool_use", "name": "Bash", "input": {"command": command}}


def write_session(folder, name, entries):
    path = Path(folder) / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
    return path


class SessionFixture(TempDirTestCase):
    """Two turns on 2026-11-24 and one on 2026-11-20 in a session that used the tool; plus a session that did not."""

    def setUp(self):
        super().setUp()
        self.folder = self.dir / "sessions"
        self.folder.mkdir()
        write_session(self.folder, "uses-tool", [
            user("2026-11-20T09:00:00.000Z", "my private question about attention"),
            assistant("2026-11-20T09:00:10.000Z", text(THIRD_REPLY)),
            user("2026-11-24T10:00:00.000Z", "my other private question about softmax"),
            assistant("2026-11-24T10:00:05.000Z", text(FIRST_REPLY), tool_use("python3 learning_state.py topics")),
            {"type": "user", "timestamp": "2026-11-24T10:00:06.000Z",
             "message": {"content": [{"type": "tool_result", "content": "ok"}]}},
            assistant("2026-11-24T10:00:30.000Z", text(SECOND_REPLY)),
            user("2026-11-24T10:05:00.000Z", "ok"),
            assistant("2026-11-24T10:05:20.000Z", text(THIRD_REPLY)),
        ])
        write_session(self.folder, "no-tool", [
            user("2026-11-24T11:00:00.000Z", "unrelated chat"),
            assistant("2026-11-24T11:00:05.000Z", text("hello")),
        ])

    def stats(self, *flags):
        result = run(STATS, str(self.folder), *flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)


class TurnStatisticsTest(SessionFixture):
    def test_only_sessions_that_used_the_tool_are_counted(self):
        report = self.stats()
        self.assertEqual((report["sessions"], report["all"]["rounds"]), (1, 3))

    def test_each_turn_measures_chars_waiting_and_tool_calls(self):
        turns = stats.rounds(self.folder / "uses-tool.jsonl")
        self.assertEqual(len(turns), 3, "the tool_result entry is not a user turn")
        second = turns[1]
        self.assertEqual(second["chars"], len(FIRST_REPLY) + len(SECOND_REPLY))
        self.assertEqual((second["first_text"], second["duration"], second["tools"]), (5.0, 30.0, 1))
        third = turns[2]
        self.assertEqual((third["chars"], third["first_text"], third["duration"], third["tools"]),
                         (len(THIRD_REPLY), 20.0, 20.0, 0))

    def test_medians_are_over_turns(self):
        report = self.stats()["all"]
        expected = statistics.median([len(THIRD_REPLY), len(FIRST_REPLY) + len(SECOND_REPLY), len(THIRD_REPLY)])
        self.assertEqual(report["chars_median"], expected)
        self.assertEqual(report["tools_per_round_median"], 0)

    def test_turns_are_bucketed_by_iso_week(self):
        weeks = self.stats()["by_week"]
        late = datetime(2026, 11, 24, tzinfo=timezone.utc).isocalendar()
        early = datetime(2026, 11, 20, tzinfo=timezone.utc).isocalendar()
        self.assertEqual(weeks[f"{late[0]}-W{late[1]:02d}"]["rounds"], 2)
        self.assertEqual(weeks[f"{early[0]}-W{early[1]:02d}"]["rounds"], 1)

    def test_all_sessions_makes_a_baseline_possible_before_the_tool_was_ever_used(self):
        report = self.stats("--all-sessions")
        self.assertEqual((report["sessions"], report["all"]["rounds"]), (2, 4), "the session that never used the tool counts too")
        self.assertTrue(report["all_sessions"])
        self.assertEqual(self.stats()["all_sessions"], False)

    def test_the_output_says_how_many_session_files_were_scanned(self):
        self.assertEqual(self.stats()["session_files"], 2)

    def test_a_wrong_or_empty_folder_is_an_error_not_silent_zeros(self):
        empty = self.dir / "empty"
        empty.mkdir()
        for folder in (self.dir / "does-not-exist", empty):
            with self.subTest(folder=folder.name):
                result = run(STATS, str(folder))
                self.assertEqual(result.returncode, 2)
                self.assertIn("no *.jsonl session files", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_no_message_text_appears_in_the_output(self):
        result = run(STATS, str(self.folder))
        for secret in ("private question", "softmax turns", "unrelated chat"):
            self.assertNotIn(secret.lower(), result.stdout.lower())

    def test_it_is_read_only(self):
        before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in self.folder.iterdir()}
        self.stats()
        self.assertEqual({p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in self.folder.iterdir()}, before)


class SinceFilterTest(SessionFixture):
    """Regression: `--since 2026-11-24` is naive, the log timestamps are timezone-aware, and Python cannot compare them."""

    def test_a_bare_date_is_accepted_and_read_as_utc(self):
        report = self.stats("--since", "2026-11-24")
        self.assertEqual(report["all"]["rounds"], 2, "the turn from 2026-11-20 is excluded, no TypeError")
        self.assertEqual(report["since"], "2026-11-24")

    def test_the_old_behaviour_really_was_a_crash(self):
        naive = datetime.fromisoformat("2026-11-24")
        aware = datetime.fromisoformat("2026-11-24T10:00:00+00:00")
        with self.assertRaises(TypeError):
            naive <= aware

    def test_timestamps_with_and_without_a_zone_select_the_same_turns(self):
        for value in ("2026-11-24T10:02:00", "2026-11-24T10:02:00Z", "2026-11-24T10:02:00+00:00",
                      "2026-11-24T05:02:00-05:00"):
            with self.subTest(since=value):
                self.assertEqual(self.stats("--since", value)["all"]["rounds"], 1, "only the 10:05 turn is later")

    def test_a_date_after_everything_leaves_nothing(self):
        report = self.stats("--since", "2027-01-01")
        self.assertEqual((report["sessions"], report["all"]), (0, {"rounds": 0}))

    def test_an_invalid_value_is_a_usage_error_not_a_traceback(self):
        result = run(STATS, str(self.folder), "--since", "yesterday")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--since must be an ISO date", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_parse_since_always_returns_an_aware_datetime(self):
        for value in ("2026-11-24", "2026-11-24T10:00:00", "2026-11-24T10:00:00Z", "2026-11-24T10:00:00+08:00"):
            self.assertIsNotNone(stats.parse_since(value).tzinfo, value)
        self.assertEqual(stats.parse_since("2026-11-24").utcoffset().total_seconds(), 0)
        self.assertEqual(stats.parse_since("2026-11-24T10:00:00+08:00").utcoffset().total_seconds(), 8 * 3600)


class ParsingTest(unittest.TestCase):
    def test_only_what_the_user_typed_counts_as_a_message(self):
        self.assertEqual(stats.typed_text(user("2026-01-01T00:00:00Z", "hello")), "hello")
        self.assertEqual(stats.typed_text(user("2026-01-01T00:00:00Z", [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])), "a\nb")
        for entry in (user("2026-01-01T00:00:00Z", "hello", isMeta=True),
                      user("2026-01-01T00:00:00Z", "summary", isCompactSummary=True),
                      user("2026-01-01T00:00:00Z", "<system-reminder>x</system-reminder>"),
                      user("2026-01-01T00:00:00Z", "<command-name>/clear</command-name>"),
                      user("2026-01-01T00:00:00Z", "Caveat: the messages below were generated by the user"),
                      user("2026-01-01T00:00:00Z", [{"type": "tool_result", "content": "x"}]),
                      assistant("2026-01-01T00:00:00Z", text("hi"))):
            self.assertIsNone(stats.typed_text(entry))

    def test_reminders_inside_a_message_are_stripped(self):
        entry = user("2026-01-01T00:00:00Z", "<system-reminder>ignore</system-reminder>real question")
        self.assertEqual(stats.typed_text(entry), "real question")

    def test_a_message_logged_twice_in_the_same_minute_is_one_turn(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = write_session(tmp, "s", [user("2026-01-01T00:00:01Z", "hello"), user("2026-01-01T00:00:02Z", "hello"),
                                            assistant("2026-01-01T00:00:05Z", text("hi")),
                                            user("2026-01-01T00:02:00Z", "hello")])
            self.assertEqual(len(stats.rounds(path)), 2)

    def test_garbage_lines_and_entries_without_timestamps_are_skipped(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            path.write_text('not json\n{"type": "user"}\n' + json.dumps(user("2026-01-01T00:00:01Z", "hello")) + "\n")
            self.assertEqual(len(stats.rounds(path)), 1)

    def test_summarize_handles_an_empty_list_and_missing_waits(self):
        self.assertEqual(stats.summarize([]), {"rounds": 0})
        silent = [{"at": datetime.now(timezone.utc), "chars": 0, "first_text": None, "duration": 0.0, "tools": 2}]
        self.assertIsNone(stats.summarize(silent)["first_text_seconds_median"])


if __name__ == "__main__":
    unittest.main()
