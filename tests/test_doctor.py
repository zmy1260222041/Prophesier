"""What happens on a machine that cannot run the tools, and the installers' `doctor` subcommands.

A Python built without its sqlite3 module is simulated with a `sqlite3` package on PYTHONPATH that fails the way the
real one does when `_sqlite3` was not compiled; an old SQLite is simulated by patching the version the module reports.
"""

import json
import os
import shlex
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import (ANTIGRAVITY_HOOK, ANTIGRAVITY_INSTALLER, CLAUDE_HOOK, CLAUDE_INSTALLER, QUICKSTART, SCRIPT,  # noqa: E402
                     TOPIC_T, TempDirTestCase, cli, cli_raw, run)

from dialogue_learning import doctor  # noqa: E402

NOT_A_DATABASE = b"this is not a database" * 100


def python_without_sqlite(folder):
    """A folder that, put on PYTHONPATH, makes `import sqlite3` fail as on a Python built without SQLite."""
    package = folder / "sqlite3"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "raise ModuleNotFoundError(\"No module named '_sqlite3'\", name='_sqlite3')\n", encoding="utf-8")
    return folder


class EnvironmentTest(unittest.TestCase):
    def test_this_python_passes(self):
        self.assertEqual(doctor.environment_problems(), [])

    def old_sqlite(self):
        return mock.patch.multiple(sqlite3, sqlite_version_info=(3, 22, 0), sqlite_version="3.22.0")

    def test_an_old_sqlite_is_named_with_the_version_it_needs(self):
        with self.old_sqlite():
            problems = doctor.environment_problems()
        self.assertEqual(len(problems), 1)
        self.assertIn("SQLite 3.22.0", problems[0])
        self.assertIn("3.24.0 or newer", problems[0])

    def test_an_old_python_is_named(self):
        with mock.patch.object(sys, "version_info", (3, 8, 18, "final", 0)):
            problems = doctor.environment_problems()
        self.assertIn("Python 3.8.18", problems[0])
        self.assertIn("3.9 or newer", problems[0])

    def test_require_exits_with_the_problems_instead_of_a_traceback(self):
        with self.old_sqlite(), self.assertRaises(SystemExit) as raised:
            doctor.require()
        self.assertIn("3.24.0 or newer", str(raised.exception.code))


class CommandTest(unittest.TestCase):
    NAME = "claude_prompt_brief.py"

    def test_a_hook_is_recognised_by_its_script_name_whatever_python_or_checkout_runs_it(self):
        for command in (f"/usr/bin/python3 /a/hooks/{self.NAME} || true",
                        f"'/with space/python3' '/b c/hooks/{self.NAME}' || true",
                        f"PYTHONPATH=/x python3 {self.NAME}"):
            self.assertTrue(doctor.runs_script(command, self.NAME), command)
        for command in ("echo hi", f"python3 /a/{self.NAME}.bak", "python3 'unterminated", None, 5):
            self.assertFalse(doctor.runs_script(command, self.NAME), command)

    def test_the_parts_of_a_command(self):
        self.assertEqual(doctor.command_parts(f"A=1 B=2 /py /s/{self.NAME} || true", self.NAME),
                         (["A=1", "B=2"], "/py", f"/s/{self.NAME}"))
        self.assertEqual(doctor.command_problems("", self.NAME), ["the command cannot be read"])


class WithoutSqliteTest(TempDirTestCase):
    """A Python built without its sqlite3 module: pyenv without libsqlite3-dev, some minimal container images."""

    def setUp(self):
        super().setUp()
        self.db = self.dir / "state.sqlite3"
        self.env = {"PYTHONPATH": str(python_without_sqlite(self.dir / "fake")), "DIALOGUE_LEARNING_DB": str(self.db)}
        self.folder = self.dir / "project"
        self.folder.mkdir()

    def assertExplained(self, result):
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("built without its sqlite3 module", result.stderr)
        self.assertIn("libsqlite3-dev", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_the_state_tool_explains_instead_of_crashing(self):
        self.assertExplained(run(SCRIPT, "topics", env=self.env))
        self.assertFalse(self.db.exists())

    def test_the_quickstart_explains_before_it_starts(self):
        result = run(QUICKSTART, env=self.env)
        self.assertExplained(result)
        self.assertEqual(result.stdout, "", "it stops before the first step, not halfway through the demo")

    def test_the_installers_refuse_and_write_nothing(self):
        for installer, written in ((CLAUDE_INSTALLER, ".claude"), (ANTIGRAVITY_INSTALLER, ".agents")):
            with self.subTest(installer=installer.name):
                result = run(installer, "install", str(self.folder), env=self.env)
                self.assertExplained(result)
                self.assertIn("Nothing was installed", result.stderr)
                self.assertFalse((self.folder / written).exists())

    def test_doctor_reports_it_and_status_still_runs(self):
        for installer in (CLAUDE_INSTALLER, ANTIGRAVITY_INSTALLER):
            with self.subTest(installer=installer.name):
                result = run(installer, "doctor", str(self.folder), env=self.env)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("PROBLEM  This Python", result.stdout)
                self.assertIn("built without its sqlite3 module", result.stdout)
                status = run(installer, "status", str(self.folder), env=self.env)
                self.assertEqual(status.returncode, 0, status.stderr)

    def test_the_hooks_stay_silent(self):
        cli(self.db, "graph", "t", "--revision", "0", payload=TOPIC_T)   # a real database, so the hooks get to the import
        claude = run(CLAUDE_HOOK, data='{"prompt": "what is softmax"}', env=self.env)
        self.assertEqual((claude.returncode, claude.stdout, claude.stderr), (0, "", ""))
        event = json.dumps({"hookEventName": "PreInvocation", "conversationId": "c1", "lastUserInput": "what is softmax"})
        antigravity = run(ANTIGRAVITY_HOOK, data=event,
                          env={**self.env, "DIALOGUE_LEARNING_STATE": str(self.dir / "brief-state.json")})
        self.assertEqual((antigravity.returncode, antigravity.stdout.strip(), antigravity.stderr), (0, "{}", ""))


class DatabaseMessageTest(TempDirTestCase):
    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can write into any folder")
    def test_a_folder_that_cannot_be_written_is_named_with_the_way_out(self):
        locked = self.dir / "locked"
        locked.mkdir(mode=0o500)
        self.addCleanup(locked.chmod, 0o700)
        result = cli_raw(locked / "data" / "state.sqlite3", "graph", "t", "--revision", "0", payload=TOPIC_T)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(f"{locked / 'data'} is not writable", result.stderr)
        self.assertIn("$DIALOGUE_LEARNING_DB", result.stderr)

    def test_a_damaged_database_is_named_with_the_way_out_and_left_alone(self):
        damaged = self.dir / "state.sqlite3"
        damaged.write_bytes(NOT_A_DATABASE)
        for args in (("topics",), ("brief", "--prompt", "what is softmax")):
            with self.subTest(args=args):
                result = cli_raw(damaged, *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(str(damaged), result.stderr)
                self.assertIn("Move it aside", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(damaged.read_bytes(), NOT_A_DATABASE)


class DoctorTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.folder = self.dir / "project"
        self.folder.mkdir()
        self.db = self.dir / "state.sqlite3"
        self.state = self.dir / "brief-state.json"
        self.env = {"DIALOGUE_LEARNING_DB": str(self.db), "DIALOGUE_LEARNING_STATE": str(self.state)}

    def tool(self, installer, *args):
        return run(installer, *args, env=self.env)

    def install(self, installer, *flags):
        result = self.tool(installer, "install", str(self.folder), *flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"doctor {self.folder}", result.stdout, "install says how to check the installation")

    def doctor(self, installer, *folder):
        return self.tool(installer, "doctor", *[str(path) for path in folder])

    def set_claude_command(self, command):
        settings = self.folder / ".claude" / "settings.local.json"
        data = json.loads(settings.read_text())
        data["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"] = command
        settings.write_text(json.dumps(data))

    def test_a_healthy_claude_install_passes_without_touching_the_real_database(self):
        cli(self.db, "graph", "t", "--revision", "0", payload=TOPIC_T)
        before = self.db.read_bytes()
        self.install(CLAUDE_INSTALLER, "--with-rules")
        result = self.doctor(CLAUDE_INSTALLER, self.folder)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 topics, 3 concepts, 0 briefs logged; integrity check passed", result.stdout)
        self.assertIn("a test run against a throw-away database returned a brief", result.stdout)
        self.assertIn("installed and up to date", result.stdout)
        self.assertIn("All checks passed.", result.stdout)
        self.assertEqual(self.db.read_bytes(), before, "the test run seeds and reads its own database")

    def test_without_a_folder_it_checks_python_and_the_database(self):
        result = self.doctor(CLAUDE_INSTALLER)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("not created yet", result.stdout)
        self.assertFalse(self.db.exists(), "checking never creates the database")

    def test_a_damaged_database_is_a_problem_with_its_fix(self):
        self.db.write_bytes(NOT_A_DATABASE)
        result = self.doctor(CLAUDE_INSTALLER)
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"PROBLEM  {self.db} cannot be read as a state database", result.stdout)
        self.assertIn("Move it aside", result.stdout)
        self.assertEqual(self.db.read_bytes(), NOT_A_DATABASE)

    def test_a_missing_hook_is_a_problem_with_its_fix(self):
        result = self.doctor(CLAUDE_INSTALLER, self.folder)
        self.assertEqual(result.returncode, 1)
        self.assertIn("PROBLEM  not installed. Fix: python3 ", result.stdout)
        self.assertIn("1 problem(s) found", result.stdout)

    def test_settings_that_are_not_json_are_a_problem_and_stay_untouched(self):
        settings = self.folder / ".claude" / "settings.local.json"
        settings.parent.mkdir()
        settings.write_text("{not json")
        result = self.doctor(CLAUDE_INSTALLER, self.folder)
        self.assertEqual(result.returncode, 1)
        self.assertIn("not valid JSON", result.stdout)
        self.assertIn("Repair the file by hand", result.stdout)
        self.assertEqual(settings.read_text(), "{not json")

    def test_a_hook_whose_python_is_gone_is_a_problem(self):
        self.install(CLAUDE_INSTALLER)
        self.set_claude_command(f"/gone/python3 {shlex.quote(str(CLAUDE_HOOK))} || true")
        result = self.doctor(CLAUDE_INSTALLER, self.folder)
        self.assertEqual(result.returncode, 1)
        self.assertIn("its Python no longer exists: /gone/python3", result.stdout)

    def test_a_hook_python_without_sqlite_is_caught_by_the_test_run(self):
        """The registered Python exists, so only running it shows that it cannot work."""
        fake = python_without_sqlite(self.dir / "fake")
        self.install(CLAUDE_INSTALLER)
        self.set_claude_command(f"PYTHONPATH={shlex.quote(str(fake))} {shlex.quote(sys.executable)} "
                                f"{shlex.quote(str(CLAUDE_HOOK))} || true")
        result = self.doctor(CLAUDE_INSTALLER, self.folder)
        self.assertEqual(result.returncode, 1)
        self.assertIn("its Python cannot run the state tool", result.stdout)
        self.assertIn("built without its sqlite3 module", result.stdout)

    def test_a_healthy_antigravity_install_passes_in_both_modes(self):
        for flags in ((), ("--on-demand",)):
            with self.subTest(flags=flags):
                self.install(ANTIGRAVITY_INSTALLER, *flags)
                result = self.doctor(ANTIGRAVITY_INSTALLER, self.folder)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("a test run against a throw-away database returned a brief", result.stdout)
        self.assertFalse(self.state.exists(), "the test run keeps the hook's bookkeeping in its own folder")
        self.assertFalse((self.dir / "antigravity-enabled").exists(), "and its on-demand switch too")


if __name__ == "__main__":
    unittest.main()
