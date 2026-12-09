"""Hooks and installers: Claude Code UserPromptSubmit, Antigravity PreInvocation (always on and on demand)."""

import io
import json
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))

from helpers import (ANTIGRAVITY_HOOK, ANTIGRAVITY_INSTALLER, CLAUDE_HOOK, CLAUDE_INSTALLER, ROOT, RULES, Base,  # noqa: E402
                     TempDirTestCase, answer, cli, observe, run, sandbox_env)

import antigravity_brief  # noqa: E402
from antigravity_brief import switch_requested  # noqa: E402

STATE_TOOL = shlex.quote(str(ROOT / "learning_state.py"))


def payload(prompt, conversation="c1", event="PreInvocation", **extra):
    """The PreInvocation input Antigravity documents: common fields plus invocationNum and initialNumSteps."""
    return json.dumps({"hookEventName": event, "conversationId": conversation, "lastUserInput": prompt,
                       "workspacePaths": ["/w"], "cwd": "/w", "invocationNum": 1, "initialNumSteps": 0, **extra})


class ClosedPipe(io.StringIO):
    """A stdout whose reader has gone away: every write fails the way a closed pipe does."""

    def write(self, text):
        raise BrokenPipeError("the reader has gone away")


class ClaudeHookScriptTest(Base):
    def hook(self, stdin, env=None):
        return run(CLAUDE_HOOK, data=stdin, env={"DIALOGUE_LEARNING_DB": str(self.db_path), **(env or {})})

    def test_a_valid_prompt_yields_additional_context_and_nothing_else(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        result = self.hook(json.dumps({"prompt": "what is softmax", "cwd": "/x", "session_id": "s",
                                       "hook_event_name": "UserPromptSubmit"}))
        self.assertEqual(result.returncode, 0)
        output = json.loads(result.stdout)
        self.assertEqual(list(output), ["hookSpecificOutput"])
        self.assertEqual(output["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
        context = output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("A 当已知：Softmax", context)
        self.assertEqual(context, self.brief(message="what is softmax", recent_hours=6)["text"],
                         "the hook injects the brief verbatim: facts only, no appended instructions")
        self.assertEqual(len(self.rows("SELECT * FROM briefs")), 1)

    def test_it_never_blocks_the_prompt(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        silent = ("not json", "", "{}", '{"prompt": "   "}', "[1, 2]", "null", '{"prompt": 5}',
                  '{"prompt": "<command-name>/clear</command-name>"}',
                  '{"prompt": "<local-command-stdout>ok</local-command-stdout>"}')
        for stdin in silent:
            result = self.hook(stdin)
            self.assertEqual((result.returncode, result.stdout), (0, ""), stdin)
        self.assertEqual(self.hook('{"prompt": "what is softmax"}', {"DIALOGUE_LEARNING_BRIEF": "0"}).stdout, "")
        missing = self.hook('{"prompt": "what is softmax"}', {"DIALOGUE_LEARNING_DB": str(self.dir / "none.sqlite3")})
        self.assertEqual((missing.returncode, missing.stdout), (0, ""))
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 0)

    def test_a_corrupt_or_foreign_database_is_survived(self):
        garbage = self.dir / "garbage.sqlite3"
        garbage.write_bytes(b"this is not a database" * 100)
        result = self.hook('{"prompt": "what is softmax"}', {"DIALOGUE_LEARNING_DB": str(garbage)})
        self.assertEqual((result.returncode, result.stdout), (0, ""))

    def test_the_database_is_opened_read_only_and_only_the_log_is_written(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        before = self.rows("SELECT count(*) FROM assessments")[0][0], self.rows("SELECT count(*) FROM concepts")[0][0]
        self.hook('{"prompt": "what is softmax"}')
        after = self.rows("SELECT count(*) FROM assessments")[0][0], self.rows("SELECT count(*) FROM concepts")[0][0]
        self.assertEqual(before, after)

    def test_the_installed_command_works_through_the_shell_and_survives_a_missing_script(self):
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        folder = self.dir / "workspace"
        folder.mkdir()
        self.assertEqual(run(CLAUDE_INSTALLER, "install", str(folder)).returncode, 0)
        command = json.loads((folder / ".claude" / "settings.local.json").read_text())["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
        env = sandbox_env(DIALOGUE_LEARNING_DB=str(self.db_path))
        ok = subprocess.run(command, shell=True, input='{"prompt": "what is softmax"}', capture_output=True,
                            text=True, env=env, timeout=60)
        self.assertEqual(ok.returncode, 0)
        self.assertIn("additionalContext", ok.stdout)
        broken = command.replace("claude_prompt_brief.py", "does_not_exist.py")
        failed = subprocess.run(broken, shell=True, input='{"prompt": "x"}', capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(failed.returncode, 0, "`|| true` turns the interpreter's exit code 2 into 0, which does not block")

    def test_the_output_is_ascii_json_so_any_stdout_encoding_carries_it(self):
        """Regression: with ensure_ascii=False a stdout that cannot encode Chinese (a Windows code page) lost the brief."""
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        for encoding in ("utf-8", "cp1252", "ascii"):
            with self.subTest(encoding=encoding):
                result = self.hook('{"prompt": "what is softmax"}', {"PYTHONIOENCODING": encoding})
                self.assertTrue(result.stdout.isascii(), result.stdout[:80])
                self.assertIn("A 当已知：Softmax", json.loads(result.stdout)["hookSpecificOutput"]["additionalContext"])
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 3)

    def in_process(self, stdout):
        import claude_prompt_brief
        with mock.patch.dict(os.environ, {"DIALOGUE_LEARNING_DB": str(self.db_path)}), \
                mock.patch("sys.stdin", io.StringIO('{"prompt": "what is softmax"}')), mock.patch("sys.stdout", stdout):
            os.environ.pop("DIALOGUE_LEARNING_BRIEF", None)
            return claude_prompt_brief.main()

    def test_a_brief_that_could_not_be_written_out_is_not_logged(self):
        """Regression: the brief was logged before it was printed, so a failed write still counted as injected."""
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        self.assertEqual(self.in_process(ClosedPipe()), 0)
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 0, "nothing reached the model, nothing is counted")
        delivered = io.StringIO()
        self.assertEqual(self.in_process(delivered), 0)
        self.assertIn("additionalContext", delivered.getvalue())
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 1)


class ClaudeInstallerTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.folder = self.dir / "project"
        self.folder.mkdir()
        self.settings = self.folder / ".claude" / "settings.local.json"
        self.rule = self.folder / ".claude" / "rules" / "dialogue-learning.md"
        self.env = {"DIALOGUE_LEARNING_DB": str(self.dir / "state.sqlite3")}

    def tool(self, action, *flags, check=True):
        result = run(CLAUDE_INSTALLER, action, str(self.folder), *flags, env=self.env)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def groups(self):
        return json.loads(self.settings.read_text())["hooks"]["UserPromptSubmit"]

    def test_install_is_idempotent_and_removable(self):
        self.tool("install")
        self.assertEqual(len(self.groups()), 1)
        handler = self.groups()[0]["hooks"][0]
        parts = shlex.split(handler["command"])
        self.assertEqual((Path(parts[1]), parts[2:]), (CLAUDE_HOOK, ["||", "true"]))
        self.assertEqual((handler["type"], handler["timeout"]), ("command", 5))
        self.tool("install")
        self.assertEqual(len(self.groups()), 1)
        self.assertEqual(list(self.settings.parent.glob("*.bak-*")), [], "repeating the install leaves no backup")
        self.assertIn("hook: installed", self.tool("status").stdout)
        self.tool("remove")
        self.assertFalse(self.settings.exists())
        self.assertFalse((self.folder / ".claude").exists(), "empty folders are cleaned up")
        self.assertIn("hook: not installed", self.tool("status").stdout)

    def test_existing_settings_are_kept_and_backed_up(self):
        other = {"type": "command", "command": "echo hi"}
        self.settings.parent.mkdir()
        self.settings.write_text(json.dumps({"permissions": {"allow": ["Bash(ls)"]},
                                              "hooks": {"UserPromptSubmit": [{"hooks": [other]}]}}))
        self.tool("install")
        data = json.loads(self.settings.read_text())
        self.assertEqual(data["permissions"], {"allow": ["Bash(ls)"]})
        self.assertEqual([h["command"] for h in data["hooks"]["UserPromptSubmit"][0]["hooks"]], ["echo hi"])
        self.assertEqual(len(list(self.settings.parent.glob("settings.local.json.bak-*"))), 1)
        self.tool("remove")
        self.assertEqual(json.loads(self.settings.read_text())["hooks"]["UserPromptSubmit"], [{"hooks": [other]}])

    def test_settings_that_are_not_valid_json_are_never_overwritten(self):
        self.settings.parent.mkdir()
        self.settings.write_text("{not json")
        result = self.tool("install", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not valid JSON", result.stderr)
        self.assertEqual(self.settings.read_text(), "{not json")

    def test_a_missing_folder_fails_cleanly(self):
        result = run(CLAUDE_INSTALLER, "install", str(self.dir / "nope"), env=self.env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("folder does not exist", result.stderr)

    def test_without_the_flag_no_rule_is_written_and_the_hint_says_why_it_matters(self):
        output = self.tool("install").stdout
        self.assertFalse(self.rule.exists())
        self.assertIn("rule NOT installed", output)
        self.assertIn("--with-rules", output)

    def test_with_rules_writes_a_path_filled_rule_and_never_touches_claude_md(self):
        claude_md = self.folder / "CLAUDE.md"
        claude_md.write_text("# My own project notes\n")
        self.tool("install", "--with-rules")
        text = self.rule.read_text()
        self.assertTrue(text.startswith("<!-- prophesier: managed file"))
        self.assertNotIn("{{", text)
        self.assertIn(f"python3 {STATE_TOOL} graph", text)
        self.assertIn(f"python3 {STATE_TOOL} feedback", text)
        self.assertEqual(claude_md.read_text(), "# My own project notes\n")
        again = self.tool("install", "--with-rules").stdout
        self.assertIn("rule already installed", again)
        self.assertEqual(list(self.rule.parent.glob("*.bak-*")), [])

    def test_with_rules_warns_about_absolute_paths_and_explains_the_permission_prompt(self):
        output = self.tool("install", "--with-rules").stdout
        self.assertIn("absolute paths from this machine", output)
        self.assertIn("do not commit .claude/rules/dialogue-learning.md", output)
        self.assertIn("permissions.allow", output)
        self.assertIn(f"Bash(python3 {ROOT / 'learning_state.py'}:*)", output)
        self.assertNotIn("permissions.allow", self.tool("install").stdout, "without a rule file there is nothing to allow")

    def test_a_different_existing_rule_is_backed_up_before_it_is_replaced(self):
        self.rule.parent.mkdir(parents=True)
        self.rule.write_text("my own rule\n")
        self.tool("install", "--with-rules")
        backups = list(self.rule.parent.glob("dialogue-learning.md.bak-*"))
        self.assertEqual([b.read_text() for b in backups], ["my own rule\n"])
        self.assertNotEqual(self.rule.read_text(), "my own rule\n")

    def test_remove_deletes_the_rule_only_while_it_is_unedited(self):
        self.tool("install", "--with-rules")
        self.assertIn("rule: installed, up to date", self.tool("status").stdout)
        self.tool("remove")
        self.assertFalse(self.rule.exists())
        self.assertFalse((self.folder / ".claude").exists())
        self.tool("install", "--with-rules")
        self.rule.write_text(self.rule.read_text() + "\nMy own addition.\n")
        self.assertIn("present but different", self.tool("status").stdout)
        output = self.tool("remove").stdout
        self.assertTrue(self.rule.exists())
        self.assertIn("rule left in place", output)
        self.assertFalse(self.settings.exists(), "the hook itself is removed either way")

    def test_status_describes_the_database_without_creating_it(self):
        database = self.dir / "state.sqlite3"
        self.assertIn("not created yet", self.tool("status").stdout)
        self.assertFalse(database.exists())
        from helpers import TOPIC_T
        cli(database, "graph", "t", "--revision", "0", payload=TOPIC_T)
        self.assertIn("1 topics, 3 concepts, 0 briefs logged", self.tool("status").stdout)

    def test_the_rules_subcommand_prints_the_full_rule_with_the_tool_path_filled_in(self):
        result = run(CLAUDE_INSTALLER, "rules")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("# Dialogue learning loop"))
        self.assertNotIn("{{", result.stdout)
        self.assertIn(f"python3 {STATE_TOOL} observe", result.stdout)

    def settings_with(self, *handlers):
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": list(handlers)}]}}))

    @staticmethod
    def handler(command):
        return {"type": "command", "command": command, "timeout": 5}

    def commands(self):
        return [handler["command"] for group in self.groups() for handler in group["hooks"]]

    def test_a_hook_left_by_another_python_or_a_moved_checkout_is_recognised_and_replaced(self):
        """Regression: the hook was recognised by its whole command, so status said "not installed", remove could not
        remove it, and install added a second one."""
        stale = "/gone/python3 /old/checkout/hooks/claude_prompt_brief.py || true"
        self.settings_with(self.handler(stale))
        status = self.tool("status").stdout
        self.assertIn("hook: installed", status)
        self.assertIn("its Python no longer exists: /gone/python3", status)
        self.assertIn("its script no longer exists: /old/checkout/hooks/claude_prompt_brief.py", status)
        self.assertIn(f"replaced an earlier brief hook: {stale}", self.tool("install").stdout)
        self.assertEqual(len(self.commands()), 1)
        self.assertEqual(Path(shlex.split(self.commands()[0])[1]), CLAUDE_HOOK)
        self.assertEqual(len(list(self.settings.parent.glob("settings.local.json.bak-*"))), 1)
        self.assertNotIn("BROKEN", self.tool("status").stdout)

    def test_duplicates_are_reported_collapsed_by_install_and_all_removed(self):
        self.tool("install")
        current = self.commands()[0]
        twice = (self.handler(current), self.handler(f"python3 {shlex.quote(str(CLAUDE_HOOK))} || true"))
        self.settings_with(*twice)
        self.assertIn("installed 2 times, so every message gets 2 briefs", self.tool("status").stdout)
        self.tool("install")
        self.assertEqual(self.commands(), [current])
        self.settings_with(*twice)
        self.assertIn("2 registrations", self.tool("remove").stdout)
        self.assertFalse(self.settings.exists())

    def test_remove_takes_only_the_brief_hook_out_of_a_shared_group(self):
        other = self.handler("echo hi")
        self.settings_with(other, self.handler("/gone/python3 /old/hooks/claude_prompt_brief.py || true"))
        self.tool("remove")
        self.assertEqual(self.groups(), [{"hooks": [other]}])


class AntigravityHookScriptTest(Base):
    def setUp(self):
        super().setUp()
        self.state = self.dir / "brief-state.json"
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])

    def hook(self, stdin, env=None):
        return run(ANTIGRAVITY_HOOK, data=stdin, env={"DIALOGUE_LEARNING_DB": str(self.db_path),
                                                      "DIALOGUE_LEARNING_STATE": str(self.state), **(env or {})})

    @staticmethod
    def injected(result):
        return json.loads(result.stdout)["injectSteps"][0]["systemMessage"]["systemMessage"]

    def test_the_first_model_call_of_a_turn_injects_the_brief_once(self):
        first = self.hook(payload("what is softmax"))
        self.assertEqual(first.returncode, 0)
        text = self.injected(first)
        self.assertTrue(text.startswith("学习状态清单（learning_state.py brief）"))
        self.assertIn("A 当已知：Softmax", text)
        self.assertIn("Usage:", text)
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 1)
        # Every tool use makes the model run again within the same turn: no second injection, no second log row.
        again = self.hook(payload("what is softmax", invocationNum=2, initialNumSteps=4))
        self.assertEqual((again.returncode, again.stdout.strip()), (0, "{}"))
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 1)

    def test_a_new_message_or_a_new_conversation_injects_again(self):
        self.hook(payload("what is softmax"))
        self.hook(payload("what is cross-entropy", invocationNum=3))
        self.hook(payload("what is softmax", conversation="c2"))
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 3)

    def test_nothing_is_injected_for_commands_other_events_and_bad_input(self):
        for stdin in (payload("/explain main.py"), payload("<system-reminder>x</system-reminder>"),
                      payload("what is softmax", event="PreToolUse"), "", "not json", "[1]"):
            result = self.hook(stdin)
            self.assertEqual(result.returncode, 0, stdin)
            self.assertNotIn("injectSteps", result.stdout, stdin)
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 0)

    def test_a_request_unrelated_to_study_only_gets_the_topic_block(self):
        text = self.injected(self.hook(payload("please zip my code")))
        self.assertIn("主题续接", text)
        self.assertNotIn("消息里提到的概念", text)

    def test_it_can_be_switched_off_and_survives_a_missing_database(self):
        off = self.hook(payload("what is softmax"), {"DIALOGUE_LEARNING_BRIEF": "0"})
        self.assertEqual((off.returncode, off.stdout), (0, ""))
        missing = self.hook(payload("what is softmax"), {"DIALOGUE_LEARNING_DB": str(self.dir / "none.sqlite3")})
        self.assertEqual((missing.returncode, missing.stdout.strip()), (0, "{}"))
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 0)

    def test_the_output_has_only_the_documented_keys(self):
        data = json.loads(self.hook(payload("what is softmax")).stdout)
        self.assertEqual(list(data), ["injectSteps"])
        self.assertEqual(list(data["injectSteps"][0]), ["systemMessage"])
        self.assertEqual(list(data["injectSteps"][0]["systemMessage"]), ["systemMessage"])

    def test_tool_and_template_paths_come_from_this_checkout(self):
        self.assertEqual(antigravity_brief.STATE_TOOL, ROOT / "learning_state.py")
        self.assertEqual(antigravity_brief.RULE_TEMPLATE, ROOT / "rules" / "antigravity-rule.md")
        self.assertTrue(antigravity_brief.RULE_TEMPLATE.exists())
        text = self.injected(self.hook(payload("what is softmax")))
        self.assertIn(f"python3 {STATE_TOOL} feedback A --outcome unclear", text)
        self.assertNotIn("{{", text)

    def test_fill_replaces_every_placeholder_and_quotes_awkward_paths(self):
        filled = antigravity_brief.fill("run {{STATE_TOOL}} in {{SCOPE}}", "this conversation")
        self.assertEqual(filled, f"run {STATE_TOOL} in this conversation")
        original = antigravity_brief.STATE_TOOL
        try:
            antigravity_brief.STATE_TOOL = Path("/tmp/with space/learning_state.py")
            self.assertEqual(antigravity_brief.fill("{{STATE_TOOL}}"), "'/tmp/with space/learning_state.py'")
        finally:
            antigravity_brief.STATE_TOOL = original

    def test_frontmatter_is_stripped_from_the_template_body(self):
        body = antigravity_brief.strip_frontmatter(antigravity_brief.RULE_TEMPLATE.read_text(encoding="utf-8"))
        self.assertTrue(body.lstrip().startswith("# Dialogue learning loop"))
        self.assertNotIn("trigger:", body)
        self.assertEqual(antigravity_brief.strip_frontmatter("no frontmatter"), "no frontmatter")

    def test_the_output_is_ascii_json_so_any_stdout_encoding_carries_it(self):
        result = self.hook(payload("what is softmax"), {"PYTHONIOENCODING": "cp1252"})
        self.assertTrue(result.stdout.isascii(), result.stdout[:80])
        self.assertIn("A 当已知：Softmax", self.injected(result))
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 1)

    def in_process(self, message, stdout):
        with mock.patch.dict(os.environ, {"DIALOGUE_LEARNING_DB": str(self.db_path)}), \
                mock.patch.object(antigravity_brief, "STATE", self.state), \
                mock.patch.object(antigravity_brief, "ENABLED", self.dir / "antigravity-enabled"), \
                mock.patch("sys.argv", ["antigravity_brief.py"]), \
                mock.patch("sys.stdin", io.StringIO(payload(message))), mock.patch("sys.stdout", stdout):
            os.environ.pop("DIALOGUE_LEARNING_BRIEF", None)
            return antigravity_brief.main()

    def test_a_brief_that_could_not_be_written_out_is_not_logged(self):
        """Regression: the brief was logged before it was printed, so a failed write still counted as injected."""
        self.assertEqual(self.in_process("what is softmax", ClosedPipe()), 0)
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 0, "nothing reached the model, nothing is counted")
        delivered = io.StringIO()
        self.assertEqual(self.in_process("what is cross-entropy", delivered), 0)
        self.assertIn("injectSteps", delivered.getvalue())
        self.assertEqual(self.rows("SELECT count(*) FROM briefs")[0][0], 1)


class AntigravityOnDemandTest(Base):
    """On demand: silent by default; only a conversation that asked gets a brief, from that message on."""

    def setUp(self):
        super().setUp()
        self.state = self.dir / "brief-state.json"
        self.markers = self.dir / "antigravity-enabled"
        observe(self.db_path, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])

    def hook(self, prompt, conversation="c1", **extra):
        """The injected text, or "" when nothing was injected."""
        result = run(ANTIGRAVITY_HOOK, "--on-demand", data=payload(prompt, conversation, **extra),
                     env={"DIALOGUE_LEARNING_DB": str(self.db_path), "DIALOGUE_LEARNING_STATE": str(self.state)})
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        return data["injectSteps"][0]["systemMessage"]["systemMessage"] if data else ""

    def briefs(self):
        return self.rows("SELECT count(*) FROM briefs")[0][0]

    def test_it_stays_silent_until_the_conversation_asks(self):
        for prompt in ("what is softmax", "enable the Codex subagent", "what is the learning brief?",
                       "don't enable learning brief yet", "enable this project"):
            self.assertEqual(self.hook(prompt), "", prompt)
        self.assertEqual(self.briefs(), 0)
        self.assertFalse(self.state.exists(), "a conversation that never asked leaves no de-duplication record either")
        self.assertFalse(self.markers.exists())

    def test_asking_loads_the_full_rules_and_then_every_message_gets_a_brief(self):
        first = self.hook("enable learning brief, what is softmax")
        self.assertTrue(first.startswith("The user asked to enable the learning brief for this conversation only"), first[:80])
        self.assertIn("# Dialogue learning loop (hook enabled in this conversation)", first)
        self.assertIn(f"python3 {STATE_TOOL} feedback A --outcome unclear", first)
        self.assertIn(f"python3 {STATE_TOOL} observe", first, "the write-back loop travels with the activation")
        self.assertIn("A 当已知：Softmax", first)
        for leftover in ("{{", "this workspace", "trigger:"):
            self.assertNotIn(leftover, first)
        self.assertEqual(self.hook("enable learning brief, what is softmax", invocationNum=2), "", "once per turn")
        later = self.hook("what is cross-entropy", invocationNum=3)
        self.assertTrue(later.startswith("学习状态清单（learning_state.py brief）"), later[:60])
        self.assertIn("Usage:", later)
        self.assertNotIn("The user asked to enable", later)
        self.assertEqual(self.hook("what is cross-entropy", conversation="c2"), "", "other conversations are unaffected")
        self.assertEqual(self.briefs(), 2)

    def test_it_stays_on_when_a_message_has_no_records(self):
        for topic in ("t", "u"):
            self.touch(topic, seconds_ago=10 * 3600)   # past the 6-hour window: no topic continuation either
        first = self.hook("enable learning brief")
        self.assertIn("names no concept with a record", first)
        self.assertIn("本轮当作已知", first, "the full usage is attached even when the brief is empty")
        self.assertIn("still enabled", self.hook("please zip my code"))
        self.assertEqual(self.briefs(), 0)

    def test_the_stop_phrase_turns_it_off_and_it_can_be_turned_on_again(self):
        self.hook("enable learning brief")
        stopped = self.hook("disable learning brief")
        self.assertIn("disable the learning brief", stopped)
        self.assertNotIn("消息里提到的概念", stopped)
        self.assertEqual(self.hook("disable learning brief", invocationNum=2), "")
        self.assertEqual(self.hook("what is softmax"), "")
        self.assertTrue(self.hook("enable learning brief").startswith("The user asked to enable"),
                        "an identical earlier message still re-injects the full usage")

    def test_chinese_phrases_work_too(self):
        self.assertTrue(self.hook("启用学习清单，softmax 是什么").startswith("The user asked to enable"))
        self.assertIn("A 当已知：Softmax", self.hook("softmax 是什么", invocationNum=2))
        self.assertIn("disable the learning brief", self.hook("停用学习清单"))

    def test_the_switch_survives_other_conversations(self):
        self.hook("enable learning brief", conversation="old")
        for number in range(60):   # the de-duplication record keeps 50 conversations; the switch must not be lost with it
            self.hook("enable learning brief", conversation=f"c{number}")
        self.assertIn("消息里提到的概念", self.hook("what is softmax", conversation="old"))

    def test_a_conversation_id_cannot_escape_the_marker_folder(self):
        self.hook("enable learning brief", conversation="../../escape")
        self.assertEqual([path.name for path in self.markers.iterdir()], ["______escape"])
        self.assertEqual(self.hook("enable learning brief", conversation=""), "")


class SwitchPhraseTest(unittest.TestCase):
    def test_phrases(self):
        cases = {
            True: ["启用学习清单", "帮我启用一下学习清单", "这个对话启用 learning-brief", "Enable learning brief",
                   "please enable the learning brief", "turn on learning brief", "开启学习清单模式", "把学习清单开启",
                   "启用学习状态清单，然后解释 KV cache", "要不启用学习清单吧", "能不能启用学习清单", "别忘了启用学习清单",
                   "不要啰嗦启用学习清单", "特别想启用学习清单", "启用学习状态驱动讲解", "停用学习清单。算了，还是启用学习清单",
                   "Enable dialogue learning", "switch on the learning harness for this chat"],
            False: ["停用学习清单", "关掉学习清单", "学习清单先关掉", "不要启用学习清单", "先别启用学习清单",
                    "不需要在这个对话里启用学习清单", "学习清单暂时不启用", "不启用学习清单",
                    "启用学习清单？不了，关闭学习清单", "disable learning brief", "turn off the learning brief",
                    "don't enable learning brief", "do not turn on learning brief",
                    "enable learning brief. Actually, disable the learning brief"],
            None: ["启用这个项目", "启用 Codex 子代理", "学习清单是什么", "打开学习状态库看看", "不要关闭学习清单",
                   "启用代码检查，学习清单以后再说", "继续", "", "is the learning brief enabled?", "I enabled it yesterday",
                   "what does the learning brief do", "enable the project", "dialogue learning disabled mode"],
        }
        for expected, prompts in cases.items():
            for prompt in prompts:
                self.assertIs(switch_requested(prompt), expected, prompt)


class AntigravityInstallerTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.folder = self.dir / "project"
        self.folder.mkdir()
        self.agents = self.folder / ".agents"
        self.hooks = self.agents / "hooks.json"
        self.rule = self.agents / "rules" / "dialogue-learning.md"
        self.env = {"DIALOGUE_LEARNING_STATE": str(self.dir / "brief-state.json"),
                    "DIALOGUE_LEARNING_DB": str(self.dir / "state.sqlite3")}

    def tool(self, action, *flags):
        result = run(ANTIGRAVITY_INSTALLER, action, str(self.folder), *flags, env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def command_parts(self):
        command = json.loads(self.hooks.read_text())["dialogue-learning"]["PreInvocation"][0]["command"]
        return shlex.split(command)

    def test_on_demand_install_has_no_always_on_rule(self):
        self.tool("install", "--on-demand")
        parts = self.command_parts()
        self.assertEqual((Path(parts[1]), parts[2:]), (ANTIGRAVITY_HOOK, ["--on-demand", "||", "true"]))
        self.assertFalse(self.rule.exists(), "an always-on rule would be loaded by every conversation")
        status = self.tool("status")
        self.assertIn("installed (on demand", status)
        self.assertIn("enabled conversations (all on-demand workspaces together): 0", status)
        self.tool("remove")
        self.assertFalse(self.agents.exists())

    def test_switching_modes_replaces_the_command_and_the_rule(self):
        self.tool("install")
        self.tool("install", "--on-demand")
        self.assertIn("--on-demand", self.command_parts())
        self.assertFalse(self.rule.exists())
        self.assertEqual(len(list(self.rule.parent.glob("dialogue-learning.md.bak-*"))), 1)
        self.tool("install")
        self.assertNotIn("--on-demand", self.command_parts())
        self.assertTrue(self.rule.exists())
        self.assertIn("installed (always on)", self.tool("status"))

    def test_remove_keeps_whatever_else_lives_in_the_folder(self):
        skill = self.agents / "skills" / "x" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("x")
        self.tool("install", "--on-demand")
        self.tool("remove")
        self.assertTrue(skill.exists())
        self.assertFalse(self.hooks.exists())

    def test_install_is_scoped_to_the_workspace_and_removable(self):
        self.tool("install")
        hook = json.loads(self.hooks.read_text())["dialogue-learning"]
        self.assertEqual(list(hook), ["PreInvocation"])
        handler = hook["PreInvocation"][0]
        self.assertEqual((handler["type"], handler["timeout"]), ("command", 10))
        self.assertEqual((Path(self.command_parts()[1]), self.command_parts()[2:]), (ANTIGRAVITY_HOOK, ["||", "true"]))
        rule = self.rule.read_text()
        self.assertTrue(rule.startswith("---\ntrigger: always_on\n"), rule[:60])
        self.assertNotIn("{{", rule)
        self.assertIn(f"python3 {STATE_TOOL} feedback", rule)
        self.assertIn("# Dialogue learning loop (hook enabled in this workspace)", rule)
        self.tool("install")
        self.assertEqual(len(json.loads(self.hooks.read_text())["dialogue-learning"]["PreInvocation"]), 1)
        self.assertEqual(list(self.agents.rglob("*.bak-*")), [], "repeating the install leaves no backup")
        self.assertIn("installed", self.tool("status"))
        self.tool("remove")
        self.assertFalse(self.agents.exists())
        self.assertIn("not installed", self.tool("status"))

    def test_the_installed_rule_is_self_contained(self):
        """No other document is needed: the workspace rule carries the brief, assumptions and the whole write-back loop."""
        self.tool("install")
        rule = self.rule.read_text()
        for needle in ("当已知", "一句带过", "展开", "本轮当作已知：", "哪个不懂回字母", "--outcome unclear", "--outcome verbose",
                       " graph ", " ask ", " observe ", "new_concepts", "aliases", "partial", "incorrect"):
            self.assertIn(needle, rule)

    def test_remove_deletes_the_rule_only_while_it_is_unedited(self):
        self.tool("install")
        self.rule.write_text(self.rule.read_text() + "\nMy own addition.\n")
        output = self.tool("remove")
        self.assertTrue(self.rule.exists(), "an edited rule is somebody's work")
        self.assertIn("rule left in place", output)
        self.assertFalse(self.hooks.exists(), "the hook itself is removed either way")

    def test_install_warns_that_the_written_files_hold_absolute_paths(self):
        for flags in ((), ("--on-demand",)):
            with self.subTest(flags=flags):
                output = self.tool("install", *flags)
                self.assertIn("absolute paths from this machine", output)
                self.assertIn(".gitignore", output)

    def test_other_hooks_are_kept_and_backed_up(self):
        other = {"lint": {"PostToolUse": [{"matcher": "run_command", "hooks": [{"command": "./lint.sh"}]}]}}
        self.hooks.parent.mkdir()
        self.hooks.write_text(json.dumps(other))
        self.tool("install")
        data = json.loads(self.hooks.read_text())
        self.assertEqual(data["lint"], other["lint"])
        self.assertEqual(len(list(self.agents.glob("hooks.json.bak-*"))), 1)
        self.tool("remove")
        self.assertEqual(json.loads(self.hooks.read_text()), other)
        self.assertFalse(self.rule.exists())

    def test_the_installed_command_runs_through_the_shell(self):
        from helpers import TOPIC_T
        database = self.dir / "state.sqlite3"
        cli(database, "graph", "t", "--revision", "0", payload=TOPIC_T)
        observe(database, "t", "e1", [answer("softmax", "explain", "correct", "explained it")])
        self.tool("install")
        command = json.loads(self.hooks.read_text())["dialogue-learning"]["PreInvocation"][0]["command"]
        result = subprocess.run(command, shell=True, input=payload("what is softmax"), capture_output=True, text=True,
                                env=sandbox_env(**self.env), timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("A 当已知：Softmax", json.loads(result.stdout)["injectSteps"][0]["systemMessage"]["systemMessage"])

    def test_status_describes_the_database_without_creating_it(self):
        self.tool("install")
        self.assertIn("not created yet", self.tool("status"))
        self.assertFalse((self.dir / "state.sqlite3").exists())

    def test_a_hook_registered_from_elsewhere_is_recognised_and_replaced(self):
        """Regression: status compared whole commands, so a hook from a moved checkout read as "not installed"."""
        stale = "/gone/python3 /old/checkout/hooks/antigravity_brief.py --on-demand || true"
        self.hooks.parent.mkdir()
        self.hooks.write_text(json.dumps({"dialogue-learning": {"PreInvocation": [{"type": "command", "command": stale}]}}))
        status = self.tool("status")
        self.assertIn("installed (on demand", status)
        self.assertIn("its Python no longer exists: /gone/python3", status)
        self.assertIn(f"replaced an earlier hook command: {stale}", self.tool("install", "--on-demand"))
        self.assertEqual(Path(self.command_parts()[1]), ANTIGRAVITY_HOOK)
        self.assertNotIn("BROKEN", self.tool("status"))


class RuleTemplateTest(unittest.TestCase):
    def test_every_rule_file_uses_only_the_known_placeholders(self):
        import re
        allowed = {"rules/learning-loop.md": {"{{STATE_TOOL}}"}, "rules/claude-md-snippet.md": {"{{STATE_TOOL}}"},
                   "rules/antigravity-rule.md": {"{{STATE_TOOL}}", "{{SCOPE}}"}}
        for name, placeholders in allowed.items():
            with self.subTest(name=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                self.assertTrue(set(re.findall(r"\{\{[A-Z_]+\}\}", text)) <= placeholders)
                self.assertIn("{{STATE_TOOL}}", text)


if __name__ == "__main__":
    unittest.main()
