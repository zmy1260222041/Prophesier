<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img alt="Prophesier: aligning human cognitive speed with AI" src=".github/assets/banner-light.svg" width="760">
  </picture>
</p>

<p align="center">
  <strong>Your AI explains what you are shaky on, glosses what is new to you, and skips what you have already shown you know.</strong>
</p>

<p align="center">
  <a href="#30-second-quickstart">Quickstart</a> ·
  <a href="#install-it-where-you-chat">Install</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="No dependencies" src="https://img.shields.io/badge/dependencies-none-2ea44f">
  <img alt="State in a local SQLite file" src="https://img.shields.io/badge/state-local%20SQLite-003B57?logo=sqlite&logoColor=white">
  <img alt="Hooks for Claude Code and Antigravity" src="https://img.shields.io/badge/hooks-Claude%20Code%20%7C%20Antigravity-7048e8">
  <img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue">
</p>

Prophesier keeps a small local record of what you have **shown** you understand. Before your AI assistant writes a
reply, a hook tells the model how deep to go on each concept in your message: skip what you know, explain from scratch
what you were shaky on, and give one plain sentence for the rest. When it guesses wrong, you correct it with one letter.

Most AI tutors decide **what lesson comes next**. Prophesier decides **how deeply each prerequisite is explained inside
a single answer**, in the chats you already have: Claude Code, Antigravity, or any agent that can run a shell command.

- **Depth per concept, decided per message.** Three tiers, **known**, **gloss** and **expand**, chosen concept by
  concept from what you have shown.
- **Evidence, not self-report.** Only an independent, correct explanation or application makes a concept known. "Got
  it", or a right answer after a hint, does not. Known concepts fade on an FSRS-6-shaped curve and come back for review.
- **One-letter corrections.** Each reply ends by listing, with letters, what it assumed you know. Reply "A, you lost
  me" and A is explained in full from the next brief on.
- **Local and dependency-free.** The Python standard library and one SQLite file in your home folder. No network, no
  telemetry, no daemon.
- **Never in the way.** The hooks never block a message, and `doctor` tells you when something is off and how to fix it.

> [!NOTE]
> **Experimental lightweight middleware / reference architecture for cognitive-state-driven AI explanations.**
> About 290 tests pin down the behaviour described here, but its effect on real learning or conversation efficiency
> **has not been measured**. Read it as a tested design, not as a result.

## What happens in a turn

You ask: *"How does a skip connection work with softmax in a transformer?"* Earlier you answered a softmax question
correctly on your own, and gave a half-right answer on residual connections. Before the model writes, a hook hands it
a brief that puts each concept in your message on a tier:

| Concept in your message | Tier | Why |
| --- | --- | --- |
| Residual connection | **expand** | Your last answer was only partly right: "Got x + F(x) = [1.1, 1.8] but could not say why gradients flow better." |
| Softmax | **known**, letter A | You answered it correctly on your own, recently |

<details>
<summary>The raw brief, as <code>examples/quickstart.py</code> prints it (it is written for the model, and its labels are in Chinese for now)</summary>

```text
学习状态清单（learning_state.py brief）
消息里提到的概念：
展开：A residual connection adds a sublayer's input back to its output（residual-connection）——上次部分对：Got x + F(x) = [1.1, 1.8] but could not…
A 当已知：Softmax turns scores into probabilities that sum to 1（softmax-normalize）——12-01 独立答对
```

</details>

The three tiers:

| Tier | When | What the model is told to do |
| --- | --- | --- |
| **known** | You answered independently and correctly, recently | Assume it. Do not explain it. List it, with a letter, in an assumptions line. |
| **gloss** | No record, or only weak evidence (a claim, an assisted answer, an expired verification) | One plain sentence, then move on. |
| **expand** | Your latest evidence is negative, or you said you did not get it | Explain from first principles: the problem, the bottleneck, the mechanism, a worked example. |

What that is meant to change (an illustration written by hand to show the design, **not recorded model output**):

| | Without a brief | With the brief above |
| --- | --- | --- |
| Softmax | Re-explained in a paragraph | Used as "the attention weights (softmax)", not re-explained |
| Residual connection | One sentence | Gets the words: the problem (deep stacks), the bottleneck with numbers, the mechanism, a worked example |
| End of reply | Nothing | `Assumed known this turn: A Softmax. Reply with a letter if any is unclear.` |
| You reply "A, you lost me" | The model apologises, re-explains, then forgets | `feedback A` is recorded: softmax is **expand** in the **next** brief |

## 30-second quickstart

```bash
git clone https://github.com/zmy1260222041/Prophesier.git && cd Prophesier
python3 examples/quickstart.py
```

All you need is Python 3.9 or newer; there is nothing to `pip install`. The quickstart runs the whole cycle on an
**empty temporary database** in about a second and touches nothing else: it builds a topic graph with inline concepts,
records one strong and one weak answer, shows the brief above, flips softmax to **expand** with a one-letter reply, and
prints the counters. It checks its own results and exits non-zero if the engine ever stops behaving this way.
(`--keep` leaves the temporary database for you to explore.)

## Install it where you chat

```bash
# Claude Code: the hook, plus the rule file that teaches the model to use and update the state
python3 scripts/hook.py install ~/path/to/workspace --with-rules

# Antigravity: always on in the workspace ...
python3 scripts/antigravity_hook.py install ~/path/to/workspace
# ... or per conversation: say "enable learning brief" in the conversations you want it in
python3 scripts/antigravity_hook.py install ~/path/to/workspace --on-demand

# Any other agent (Cursor, Codex, ...): print the host-agnostic rule with the tool path filled in
python3 scripts/hook.py rules >> ~/path/to/workspace/AGENTS.md

# Undo, for Claude Code and for Antigravity
python3 scripts/hook.py remove ~/path/to/workspace
python3 scripts/antigravity_hook.py remove ~/path/to/workspace
```

Everything is scoped to the one workspace you name. `--with-rules` writes `.claude/rules/dialogue-learning.md`; your
`CLAUDE.md` is never touched, an existing different rule file is backed up first, and `remove` deletes the file only
while it is unedited. Install the rule file: it is what makes the model write evidence back, and it matters more than
any other setting (see [the next question](#does-it-work-out-of-the-box-from-an-empty-database)).

For Claude Code, `install` also registers an end-of-turn check (a Stop hook) that holds a teaching turn once when it
ends without the assumptions line, or without an `observe` after you answered a check question, so that the model adds
what is missing.

Expect Claude Code to ask permission the first few times the model runs a `learning_state.py` command;
`install --with-rules` prints an allow rule you can add so it stops asking.

## Recommended thinking effort

**Run learning chats at `medium` effort, not at `max`.** `medium` is Claude Code's default for Claude Opus 5.5,
Sonnet 5.5, Haiku 5.5 and Fable 5.2 (as of December 2026), so on those models leaving the setting alone is enough.

```bash
claude --effort medium      # for one session
```

Inside a session, `/effort medium` does the same, and Claude Code keeps it for that model. An exported
`CLAUDE_CODE_EFFORT_LEVEL` overrides both. The levels each model offers and their defaults are in the
[Claude Code documentation](https://code.claude.com/docs/en/model-config#adjust-effort-level).

The rule file gives the model a routine for every learning turn: read the brief, write the first paragraph, then run
`graph`, `ask` or `observe`. The likely cost of a high effort level is that the model deliberates over that routine
before it writes, so the first sentence comes late. That is an inference from the turns below; no test isolated it.

The evidence behind this recommendation is thin, so read it as a starting point:

| Effort | What was observed | Where |
| --- | --- | --- |
| `medium` | The first sentence came after a median of 19 s (29 s at most), the whole turn took a median of 47 s, and 67 of 74 scripted behaviour checks passed | 23 scripted turns on 2026-12-19: Opus 5.5, Claude Code 2.1.347, hooks installed |
| `medium` | One turn thought for 6.5 minutes before its first sentence | 1 of 26 turns in that setup, counting a 3-turn trial run |
| `max` | A one-line question, asking to confirm that a cost was about 2 log n, got 2.5 minutes of thinking, about 22,000 output tokens, and then tool calls. Its first sentence came after 8 minutes | One turn of the author's own use: Opus 5.5, late in a long session |

- The scripted turns ran on the development version this repository is synced from. Its rule file is shorter than the
  one shipped here.
- `low`, `high` and `xhigh` were not measured, and no two levels were compared on the same turns. The Claude Code
  documentation itself calls `max` "prone to overthinking".
- Nothing was measured on Antigravity or other hosts. Start from the host's default.
- These are waiting times under the rule file. They do not show whether the tool helps you learn.

## Check that it works

```bash
python3 scripts/hook.py status ~/path/to/workspace       # hooks, rule file, database
python3 scripts/hook.py doctor ~/path/to/workspace       # check everything and test-run the hooks; prints a fix per problem
python3 scripts/antigravity_hook.py doctor ~/path/to/workspace   # the same for Antigravity
python3 learning_state.py brief --prompt "what is softmax"   # what the hook would inject for a message
python3 learning_state.py measure                        # briefs injected, concepts assumed known, corrections
```

The hooks never block a message, so when one fails it says nothing and the chat simply has no brief. `doctor` is where
that shows. It checks Python, SQLite and the database, then runs each registered hook once the way the host would (the
brief hook against a throw-away database, the end-of-turn check against a made-up transcript), and prints a fix for
every problem (exit code 1 when there is one). Here it catches hooks whose Python was uninstalled (paths shortened):

```text
$ python3 scripts/hook.py doctor ~/path/to/workspace
Python (/opt/miniconda3/bin/python3)
  ok       Python 3.13.13 with SQLite 3.51.2
State database
  ok       ~/.local/share/dialogue-learning/state.sqlite3: 0 topics, 10 concepts, 0 briefs logged; integrity check passed
Claude Code brief hook (~/path/to/workspace/.claude/settings.local.json)
  PROBLEM  /usr/local/bin/python3.11 ~/Prophesier/hooks/claude_prompt_brief.py || true: its Python no longer exists: /usr/local/bin/python3.11. Fix: python3 ~/Prophesier/scripts/hook.py install ~/path/to/workspace
  ok       ~/path/to/workspace/.claude/rules/dialogue-learning.md: installed and up to date
Claude Code end-of-turn check (Stop hook)
  PROBLEM  /usr/local/bin/python3.11 ~/Prophesier/hooks/claude_stop_check.py || true: its Python no longer exists: /usr/local/bin/python3.11. Fix: python3 ~/Prophesier/scripts/hook.py install ~/path/to/workspace

2 problem(s) found; each PROBLEM line says how to fix it.
```

Running `install` again is always safe: it replaces an entry left by a moved checkout or another Python instead of
adding a second one.

On a fresh install, `brief` and `measure` answer `database does not exist`. That is expected: nothing has been written
yet, and the hook stays silent until something has. To watch the hook itself work first, point it at a scratch
database seeded with the demo concepts:

```bash
DIALOGUE_LEARNING_DB=/tmp/demo.sqlite3 python3 learning_state.py concepts add --input examples/demo_concepts.json
echo '{"prompt": "what is softmax"}' | DIALOGUE_LEARNING_DB=/tmp/demo.sqlite3 python3 hooks/claude_prompt_brief.py
```

## How it works

```mermaid
flowchart LR
    A["You send a message"] --> B["Hook: brief (read-only)"]
    B --> C["Model reads the brief, answers by tier,<br/>ends with: Assumed known this turn: A ..."]
    C --> D["You: 'A, you lost me'<br/>or answer a check question"]
    D --> E["feedback / observe write evidence"]
    E --> F[("SQLite state")]
    F --> B
    C -.->|"graph / ask (after the first paragraph)"| F
```

Evidence rules in one paragraph: only an *independent, correct* explanation, application or transfer makes a node
`verified`; "got it", or a right answer after a hint, is weak evidence. A verified node decays on an FSRS-6-shaped
curve and becomes `review_due`. A wrong answer blames only the node's *primary* concept. Your own feedback is
evidence too, and the latest evidence wins. The details, the data model, the host protocols and an honest list of
limitations are in **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## Does it work out of the box from an empty database?

**The machinery: yes. The personalisation: it has to be earned, and only if the model cooperates.**

- **Nothing to set up.** No seed data, no migration, no daemon. The first write command creates the database, and the
  hooks stay silent (never an error, never a blocked message) until it exists. `python3 examples/quickstart.py` and
  the test suite run the whole loop from an empty file.
- **The first lap is blank by design.** On your first learning question there is nothing to inject, so the model
  answers normally. Then the **rule file tells the model to write back**: register the topic's prerequisite graph and
  concepts with *your own words as aliases* (`graph`), ask one to three check questions (`ask`), and record what you
  showed (`observe`). From roughly your second or third learning turn, briefs start carrying real evidence.
- **That write-back is the weak link.** No component fills the store on its own: if the model does not follow the
  rule file, the store stays empty and every concept stays at the one-sentence default. That is harmless, and it
  makes the tool useless. How reliably a given model complies is something to watch, not something this repository
  can guarantee. Install the rule file (`--with-rules`); it matters more than any other setting.
- **Other limits you should know.** Retrieval is lexical: a concept is found only if one of its aliases appears in
  your message, so the alias "skip connection" does not match "skip connections". The model judges whether your
  answers are right, and nothing checks that judgement. The brief is written for the model, and its labels are in
  Chinese for now (an English rendering is on the roadmap); the replies you read follow your language. And, again,
  no study shows that any of this helps you learn faster.
- **Optional head start.** `python3 learning_state.py concepts add --input examples/demo_concepts.json` registers ten
  generic ML concepts with English and Chinese aliases, so questions about them match from the first message (as
  glosses, until you have shown something).

## Command reference

| Command | What it does |
| --- | --- |
| `graph TOPIC --revision N` | Register or revise a topic's prerequisite graph; `new_concepts` and node `concepts` go in the same transaction |
| `ask TOPIC ROUND` | Register 1 to 3 check questions before sending them; a question you skipped, sent again word for word, and one on a node you answered correctly that is not yet due for review are refused (`--user-requested` when you asked for them) |
| `observe TOPIC EVENT` | Record what the user showed; the program derives the status |
| `feedback A [B ...] --outcome unclear\|verbose` | The one-letter correction (or a concept ID) |
| `brief --prompt TEXT [--log]` / `brief --topic TOPIC` | The block a hook would inject (a preview; a host without a hook adds `--log` to record it as a hook does) / a topic's concepts by tier |
| `show TOPIC [--summary]`, `topics`, `history TOPIC [NODE]` | Read the graph, node statuses, what is ready, pending questions |
| `concepts search\|show\|add\|map\|merge\|import\|export\|strict` | The concept registry and the node-to-concept mapping (`strict on` makes `graph` refuse unmapped nodes: a good guardrail once your agent writes graphs reliably) |
| `measure` | Hit rate, tier counts, corrections, missed explanations per 100 assumed-known concepts |

Environment: `DIALOGUE_LEARNING_DB` (database path, honoured by the CLI and the hooks), `DIALOGUE_LEARNING_BRIEF=0`
(switch the brief hooks off), `DIALOGUE_LEARNING_STOP_CHECK=0` (switch the end-of-turn check off),
`DIALOGUE_LEARNING_STATE` (the Antigravity hook's de-duplication record). Default database:
`~/.local/share/dialogue-learning/state.sqlite3`, in a private (`0700`) folder. The hooks read these variables from
the *host's* environment, not from your shell: if you change the database path, set it where you launch the host, or
keep the default so that every tool agrees.

## How it compares

A summary, not a ranking: the others are generally more mature and better evaluated, and several are complementary.
Facts about them come from code and documentation inspections in late November 2026 (without running the apps) and may
be out of date. Details and caveats are in [ARCHITECTURE.md, section 7](ARCHITECTURE.md#7-comparative-positioning).

| Project | The learner state controls | State reaches the model | Evidence it improves learning |
| --- | --- | --- | --- |
| **Prophesier** | Explanation depth per concept inside an answer | Hook injects a brief *before* the model writes | None. Tests only |
| LearnHarness (Amos Blomqvist, AGPL-3.0) | Within-lesson pacing & plan (knowledge graph stores objective concepts, not ability ratings) | Inside its desktop lesson app | None (noted in its docs) |
| DeepTutor (HKUDS, Apache-2.0) | What to study next; mastery gates | Inside its app; external agents can pull memory via bundled skill | Simulated-student evaluation |
| Tutor MCP (MIT, alpha) | Which concept and activity come next | The model calls tools | Says its tests cannot show learning effect |
| The Learning Harness (Ojasvi Yadav, closed beta) | What to learn, from an evidence list | Inside its own application | None found |

## Repository layout

```text
learning_state.py            the CLI (graph, ask, observe, feedback, brief, show, concepts, measure, ...)
learning_mastery.py          node status and the FSRS-shaped memory model
dialogue_learning/           schema, state, concepts, belief (tiers), brief, backtest, doctor (environment checks)
hooks/                       claude_prompt_brief.py, claude_stop_check.py, antigravity_brief.py
scripts/                     hook.py, antigravity_hook.py (installers), conversation_stats.py, rule_violations.py
rules/                       learning-loop.md (host-agnostic), claude-md-snippet.md, antigravity-rule.md
examples/                    quickstart.py, demo_concepts.json
tests/                       unittest suite (no network, no skips, date-independent)
ARCHITECTURE.md              design, data model, host protocols, limitations, roadmap
```

`python3 scripts/conversation_stats.py ~/.claude/projects/<your-project-folder> [--since 2026-11-24]` measures reply
length, waiting time and tool use per turn from Claude Code session logs. Take a baseline *before* installing with
`--all-sessions` (by default only sessions that used the tool are counted), then compare from time to time.
`python3 scripts/rule_violations.py` counts, from the same logs, how often the model left out the assumptions line or
the `observe` after an answer (the same checks the end-of-turn check makes).

## Development

```bash
python3 -m unittest discover -s tests -v      # no network, no dependencies, 20 to 60 seconds depending on the interpreter
python3 examples/quickstart.py                # the loop end to end, self-checking
```

Tested on Python 3.9, 3.13 and 3.14 (macOS). The hook commands assume a POSIX shell; Windows is untested.

Requirements: Python 3.9 or newer with its `sqlite3` module, using SQLite 3.24 or newer. No database server is
involved: SQLite is a library that ships inside Python, and the python.org installers, Homebrew and most Linux
packages include a recent one. If something is missing, every entry point says what and how to fix it instead of
failing with a traceback, and `install` refuses to register a hook that could not run.

## Privacy

Everything is local. There is no network access and no telemetry. The database is a plain SQLite file, so the evidence
text and concept definitions in it are plain text: do not let a model store secrets there. The briefs log records the
aliases that matched and the tier decisions, **never the text of your messages**. `.gitignore` excludes `*.sqlite3`
and backups.

The installers write **absolute paths from your machine** (home folder, Python interpreter) into the files they
create in a workspace: `.claude/rules/dialogue-learning.md`, `.agents/hooks.json`, `.agents/rules/...`, and any
`AGENTS.md` you append the rule to. Claude Code git-ignores `settings.local.json` on its own; the others are yours to
ignore. Do not commit them to a public repository.

## Licence

MIT, see [LICENSE](LICENSE).
