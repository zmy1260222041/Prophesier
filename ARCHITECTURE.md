# Prophesier — Architecture

This document describes the design of **Prophesier** — built to align human cognitive speed with AI: what problem
it addresses, how a turn flows through it, what it stores, how it decides, how it plugs into AI hosts, and what it
deliberately does not do.

> **Status: experimental.** This is a lightweight reference implementation. Its behaviour is covered by unit and
> end-to-end tests (see [section 9](#9-testing)); its *effect on real learning or conversation efficiency has not been
> measured*. Everything below that sounds like a benefit is a design intent, not a result. Section 8 lists the
> limitations and the evaluation that would be needed to turn intent into evidence.

Contents

1. [Problem and thesis](#1-problem-statement-and-core-thesis)
2. [System architecture and the closed loop](#2-system-architecture-and-the-closed-loop)
3. [Data model](#3-data-model)
4. [Evidence attribution and tiering](#4-evidence-attribution-and-tiering)
5. [Host integration protocols](#5-host-integration-protocols)
6. [Optional presentation layer](#6-optional-presentation-extension-layer-可选展示扩展层)
7. [Comparative positioning](#7-comparative-positioning)
8. [Limitations and roadmap](#8-honest-limitations-and-roadmap)
9. [Testing](#9-testing)

---

## 1. Problem statement and core thesis

### The problem

When you ask an AI assistant to explain something, it has to decide, for every supporting concept in the answer, how
much to say: nothing, a clause, or a paragraph. It makes that decision without knowing you. The usual outcomes are
both bad:

- it **assumes common ground** that does not exist (undefined jargon, skipped steps), and you ask a follow-up; or
- it **explains everything** at the same depth, and you read paragraphs about things you already know.

Most AI-tutoring systems attack a different decision: *what lesson or exercise comes next*. They build a curriculum,
estimate mastery, and gate progress. That is valuable, but it requires you to enter their learning flow. The decision
that remains unsolved in ordinary chats is the one **inside a single answer**: which prerequisite deserves a
paragraph, which a clause, and which nothing at all.

### The thesis

> Keep a small, inspectable, per-user record of **what you have demonstrated, per concept**. Put a compact summary of
> it in front of the model *before* it writes. Make the model **state what it assumed**, so you can correct it with a
> single letter. Write evidence back from the conversation itself, so the next summary is better.

The control point is **explanation depth per concept, inside everyday chats, across AI hosts**. This harness does
not choose your curriculum, does not run lessons, and is not an application you have to learn. It is middleware: a
hook, a SQLite file, a few rule files, and a CLI.

### Design principles

| Principle | What it means in the code |
| --- | --- |
| State lives outside the model and outside any one host | One SQLite file, one stdlib-only CLI (`learning_state.py`). Claude Code, Antigravity and anything else that can run a shell command share it. |
| Evidence beats claims | Only an *independent, correct* explanation, application or transfer verifies a node. "Got it", or a right answer after a hint, is weak evidence (`self_reported`). |
| Deterministic rules before probabilities | Tiering is a pure function of ordered evidence. No model is trained, nothing needs calibration data on day one, and every tier decision traces to a line the user can read. |
| Never block the user | Hooks exit 0 on every error and print nothing (Antigravity: `{}`) when they have nothing to say. The one hook that can hold anything, Claude Code's end-of-turn check (section 5.1), holds a turn whose reply is already on screen, at most once per user message, and never a message. `brief`, `measure` and `concepts search\|show\|export` open the database read-only. Bookkeeping happens after the first paragraph of a reply. |
| Correctable in one keystroke | Every reply that relied on a brief ends with the assumptions it made, each with a letter. Replying with the letter writes feedback that changes the next brief. |
| Local and private | No network, no telemetry. The briefs log stores matched aliases and tier decisions, never message text. |
| Zero dependencies | Python 3.9+ standard library and SQLite. |

---

## 2. System architecture and the closed loop

### 2.1 Components

```mermaid
flowchart LR
    subgraph Host["AI host (Claude Code, Antigravity, ...)"]
        direction TB
        UM["User message"]
        HK["Hook<br/>UserPromptSubmit / PreInvocation"]
        LLM["Model + rule file<br/>rules/*.md"]
        SC["End-of-turn check<br/>Stop (Claude Code)"]
    end
    subgraph Core["Core: Python 3 stdlib + SQLite"]
        direction TB
        CLI["learning_state.py<br/>(CLI)"]
        BR["brief.py<br/>retrieve, tier, render"]
        BE["belief.py<br/>evidence to concept tiers"]
        CO["concepts.py<br/>registry, aliases, Q-matrix"]
        MA["learning_mastery.py<br/>node status + FSRS curve"]
        DB[("state.sqlite3")]
    end
    subgraph Opt["Optional presentation layer (not part of the core)"]
        GR["Knowledge graph view"]
        TTS["TTS narration"]
    end
    UM --> HK
    HK -->|"read-only"| BR
    BR --> BE --> MA
    BE --> CO
    BR --> DB
    BE --> DB
    HK -->|"brief as context"| LLM
    LLM -->|"graph / ask / observe / feedback"| CLI
    LLM -->|"turn ends"| SC
    SC -.->|"holds it once if a step is missing"| LLM
    CLI --> DB
    CLI --> MA
    DB -.->|"show / topics JSON"| GR
    DB -.->|"turn text"| TTS
```

### 2.2 One turn, end to end

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant H as Host hook
    participant S as State (SQLite)
    participant M as Model
    U->>H: "How do skip connections and softmax fit together?"
    H->>S: brief (read-only): match aliases, attribute evidence, tier
    S-->>H: residual-connection = 展开, softmax = 当已知 (letter A)
    H->>M: message + brief (additionalContext / system message)
    M-->>U: first paragraph: expands the weak concept, glosses nothing it was told to assume
    M-->>U: "本轮当作已知：A softmax。哪个不懂回字母。"
    M->>S: graph / ask (write-back, after the first paragraph)
    U->>H: "A 不懂"
    H->>S: brief again (the topic is still in progress)
    M->>S: feedback A --outcome unclear
    Note over S: softmax is now 展开. The very next brief reflects it.
    U->>H: answers a check question
    M->>S: observe (describes the performance, the program derives the status)
    Note over S: memory model: verified knowledge becomes review_due after its stability interval
```

### 2.3 The loop as stages

| Stage | What happens | Where |
| --- | --- | --- |
| 1. Intercept | The host fires a hook on the user's message. The hook never blocks and never fails loudly. | `hooks/claude_prompt_brief.py`, `hooks/antigravity_brief.py` |
| 2. Retrieve | The message is normalised and matched against concept **aliases**. A recently active topic is added even when the message names no concept (replies to a check question contain no concept names). | `concepts.match_message`, `brief._for_message` |
| 3. Attribute | Node-level evidence is turned into concept-level evidence (who gets credit, who gets blamed). | `belief.concept_evidence` |
| 4. Tier | Each concept is classified `当已知` / `一句带过` / `展开`, with a one-line reason. | `belief.tier_of` |
| 5. Render | At most 15 declarative lines, facts only, lettered where something is assumed known. Logged without the message text. | `brief.generate`, `brief.log` |
| 6. Reply | The model answers fully, treats supporting concepts per tier, and ends with its assumptions line. | rules |
| 7. Correct | A letter reply becomes `feedback` evidence on the concept. | `learning_state.py feedback` |
| 8. Write back | The model registers topic graphs and concepts (`graph`), asks check questions (`ask`) and records what the user showed (`observe`). `ask` refuses to re-send a question the user skipped, or to re-test a node not yet due for review (section 3.1). In Claude Code, an end-of-turn check holds a turn once when it lacks the assumptions line, or the `observe` after an answer (section 5.1). | rules + CLI, `hooks/claude_stop_check.py` |
| 9. Decay | Verified knowledge falls due for review on an FSRS-shaped curve and drops from "known" to "gloss". | `learning_mastery.estimate_mastery` |

---

## 3. Data model

SQLite, one file. The default path is `$DIALOGUE_LEARNING_DB` or `~/.local/share/dialogue-learning/state.sqlite3`.

```mermaid
erDiagram
    topics ||--o{ nodes : "has (position NULL = retired)"
    topics ||--o{ rounds : "asks"
    nodes ||--o{ assessments : "evidence about"
    rounds |o--o{ assessments : "answered in"
    nodes ||--o{ node_concepts : "maps to (Q-matrix)"
    concepts ||--o{ node_concepts : "exercised by"
    concepts ||--o{ concept_prereqs : "requires"
    concepts ||--o{ concept_evidence : "feedback about"
    topics {
        text id PK
        text title
        text goal
        int revision
        text updated_at
    }
    nodes {
        text topic PK
        text id PK
        text label
        text prerequisites "JSON array of node IDs"
        int position "NULL when retired from the graph"
    }
    rounds {
        int seq PK
        text topic
        text id
        int revision
        text questions "JSON array of node and prompt"
        text assumed "reserved, not written yet"
    }
    assessments {
        int seq PK
        text topic
        text node
        text event
        text round
        text status
        text evidence
        text assessed_at
        text observation "JSON: kind, outcome, assistance, source"
    }
    concepts {
        text id PK
        text label
        text definition
        text aliases "JSON array"
    }
    node_concepts {
        text topic PK
        text node PK
        text concept PK
        real weight "weights of one node sum to 1"
    }
    concept_prereqs {
        text concept PK
        text requires PK
    }
    concept_evidence {
        int seq PK
        text concept
        text kind "feedback today, implied and inferred reserved"
        text outcome "unclear or verbose"
        text detail
        text created_at
    }
    briefs {
        text id PK
        text created_at
        text topic
        text matched "aliases only, never the message"
        text items "concept, tier, letter, via"
    }
    meta {
        text key PK
        text value "ext_version, mapping_rev:TOPIC, require_node_concepts"
    }
```

### 3.1 What each table is for

| Table | Role |
| --- | --- |
| `topics`, `nodes` | One **dependency graph per topic**: a node is one *checkable idea* (a claim a person can state, apply, or get wrong); `prerequisites` are node IDs. A graph write that drops a node does not delete it: it sets `position = NULL` ("retired"), so history survives. |
| `rounds` | Check questions (1 to 3) registered **before** they are sent, each about a distinct node. A round is closed when every node in it has an answer. `ask` refuses a question whose text, ignoring its number, Markdown emphasis and whitespace, matches a registered question the user never answered (a text registered more than once is judged by its latest registration, and an answer, even a wrong one, frees it), and a question on a node that is `verified` and not yet due for review; `--user-requested` lets both through when the user asked for them. |
| `assessments` | The event log of evidence about nodes. `observation` holds *what the user showed* (`kind`, `outcome`, `assistance`, `source`); `status` is **derived** from it by the program. |
| `concepts` | Reusable ideas shared across topics: ID, label (a claim), definition (the first sentence is what the brief shows), and **aliases**, the retrieval keys. |
| `node_concepts` | The **Q-matrix**: which concepts a node exercises and with what weight. This is what lets evidence in one topic change the explanation in another. The heaviest concept of a node is its *primary* concept. |
| `concept_prereqs` | Explicit prerequisites between concepts. They must be registered; they are *not* derived from the node graphs (see 3.3). |
| `concept_evidence` | Indirect evidence about a concept. Only `kind = 'feedback'` (the one-letter correction) is written in this version. |
| `briefs` | One row per brief that was injected: matched aliases and tier decisions. It never stores the user's message. `measure` computes hit rates and missed-explanation rates from it, and `feedback A` resolves a letter through it. |
| `meta` | Extension bookkeeping: `ext_version`, a per-topic `mapping_rev:<topic>` counter, and the `require_node_concepts` strict-mode flag. |

### 3.2 Backward-compatible schema strategy

The core schema (`topics`, `nodes`, `rounds`, `assessments`, the `current_nodes` view) is the stable base. Other
scripts and agents (an older version of this tool, a different assistant) may read or write the same file, so the
extension follows rules that keep both directions working:

- **`PRAGMA user_version` stays at 2.** A reader that only knows versions 1 and 2 refuses to open any other number,
  which would make rolling back impossible. The extension version is a row in `meta`.
- **Extension tables are created only by write commands**, with `CREATE TABLE IF NOT EXISTS`, plus one
  `ALTER TABLE rounds ADD COLUMN assumed`. Read commands that meet a database without them treat it as empty and
  create nothing.
- **The strictly read-only commands open the database with `?mode=ro`.** `brief`, `measure` and
  `concepts search|show|export` never create, migrate or modify a file. A missing database is an error (exit 2), not
  a new empty file, so a typo in `--db` cannot silently start a second store. (`topics`, `show` and `history` keep the
  behaviour of the earlier tool: they create or migrate the database if needed, which is also what makes
  `topics` a safe first command on a cold start.) The one exception is the briefs log: `brief --hook` and
  `brief --log` read the same way, then append one row to `briefs` through a separate, best-effort connection, and
  only to a database that already exists. A plain `brief --prompt` is a preview and writes nothing.
- **JSON output only gains fields.** Existing keys keep their meaning, so renderers and other agents that parse
  `show` keep working.
- **Version 1 databases migrate in place** (`assessments.observation` is added) on the first command that is not
  strictly read-only.

### 3.3 Concurrency and consistency

Several agents may write the same file (a coding assistant and a notes assistant, say), and the model that issues a
write may be working from stale context. Three mechanisms keep that safe:

- **Write commands run in one `BEGIN IMMEDIATE` transaction.** `graph` registers the graph, the new concepts and the
  node mappings together; any error rolls the whole thing back.
- **Optimistic revisions.** `graph --revision N` must equal the topic's current revision, so a stale agent cannot
  overwrite a newer graph. A request that leaves the structure unchanged is an idempotent no-op, so retries are safe.
  Node-to-concept mappings have their *own* counter (`mapping_revision`), separate on purpose: check questions are
  attached to the graph revision, and a mapping change must not invalidate pending questions.
- **Idempotent events.** `observe TOPIC EVENT` with the same event ID and the same payload writes nothing twice; the
  same ID with a different payload is refused.

Concept prerequisites are registered explicitly rather than derived from node prerequisites, because composite nodes
pull in unrelated ones: "logarithms turn division into subtraction" would otherwise inherit "linear classifier
scores" from the node before it. `concepts show` still prints the derived candidates as a diagnostic.

---

## 4. Evidence attribution and tiering

### 4.1 From a message to node evidence

The model does not assign statuses. It *describes the user's performance* and the program derives the status:

| What the user did | `kind` | `outcome` | `assistance` | Derived status |
| --- | --- | --- | --- | --- |
| Explained the reason, correct | `explain` | `correct` | `none` | **`verified`** |
| Worked an example, correct | `apply` | `correct` | `none` | **`verified`** |
| Used it in a new situation, correct | `transfer` | `correct` | `none` | **`verified`** |
| Correct only after a hint or a worked example | `explain` / `apply` | `correct` | `hinted` / `shown` | `self_reported` |
| Right idea, a step wrong or missing | `explain` / `apply` | `partial` | `none` | `partial` |
| Wrong | `explain` / `apply` | `incorrect` | `none` | `unclear` |
| "Got it" with nothing to show | `self_report` | `understood` | n/a | `self_reported` |
| "I don't get X" | `self_report` | `unclear` | n/a | `unclear` |
| Merely asked about it | `mention` | n/a | n/a | `unknown` (recorded, proves nothing) |

The point of this table is that **a claim of understanding can never produce `verified`**, and a correct answer that
the model itself helped along cannot either. `assistance` is the field that carries that distinction, and the rules
tell the model to be strict with it, because an inflated state makes the next brief skip an explanation the user
needed. (The model still *judges* whether the user's answer was correct; see section 8.)

### 4.2 Node mastery and forgetting

`learning_mastery.estimate_mastery` folds a node's events into one current status:

- The **latest diagnostic event** (verified, partial, unclear) decides the status. Weaker evidence (self-report,
  assisted answers, mentions) only applies when no diagnostic event exists.
- A **verified** event starts a memory model. Initial stability depends on how strong the evidence was:
  7 days for an independent explanation, 10 for an application, 14 for a transfer to a new situation.
- **Retrievability** follows the FSRS-6 *shape*:

  ```text
  R(t) = (1 + FACTOR · t / S) ^ (−DECAY)       DECAY = 0.1542      FACTOR = 0.9^(−1/DECAY) − 1
  ```

  `FACTOR` is chosen so that `R(S) = 0.9`: after one stability interval the memory is predicted to be at 90 %.
- A **spaced repeat** (a verified event at least one day after the anchor) lengthens the interval:
  `S' = min(180, max(S_kind, S · gain))` with `gain = 1 + min(Δdays / S, 1) · (11 − D) / 10`, where the difficulty
  `D = 1 + 9 · (1 + misses) / (2 + attempts)` rises with earlier independent mistakes. A same-day repeat changes
  nothing unless it is stronger evidence (explain, then transfer), which upgrades the interval.
- A later **partial** or **unclear** event resets the memory model.
- When `now ≥ anchor + S`, the node's status becomes **`review_due`**: still a candidate to continue from, but no
  longer "known" for explanation purposes.

The constants are fixed and the update rules are local rules for dialogue evidence. FSRS's *parameters are not
trained* here, and none of this has been fitted to data.

### 4.3 From node evidence to concept evidence (the attribution rules)

A node can exercise several concepts. Credit and blame are not symmetric:

| Node state | Reaches which concepts | Strength |
| --- | --- | --- |
| `verified` | **All** concepts of the node. Doing the step right used every one of them. | strong |
| `partial`, `unclear` (wrong, or "I don't get it") | **Only the primary concept** (largest weight). A mistake usually hangs on one idea; blaming all of them would re-explain things the user knows. | negative |
| `self_reported`, `review_due` | All concepts. | weak |
| mention only | None. | n/a |
| User feedback on a brief (`concept_evidence`) | The named concept. `unclear` ("you assumed I knew it"): negative. `verbose` ("I already knew it"): weak. | negative / weak |

Evidence belongs to the **concept, not to the graph**: when a node leaves its topic's current graph, its history and
mapping still count.

### 4.4 The tier decision

For each concept, keep the latest item of each strength, ordered by `(timestamp, source rank, seq)`, and apply:

```text
the latest negative evidence is not older than any other evidence   ->  展开      (expand)
otherwise, independent verification inside its review interval      ->  当已知    (assume known)
otherwise (weak evidence only, expired verification, or nothing)    ->  一句带过  (one-sentence gloss)
```

Two details that matter:

- **Source rank.** Timestamps have one-second resolution, and the `seq` counters of `assessments` and
  `concept_evidence` are independent tables. On a same-second tie, feedback ranks as *later* than an assessment
  (it answers a brief that was built from the assessments), and `seq` only orders rows within one source. Comparing
  raw `seq` values across tables made the outcome depend on row counts; a regression test pins the fixed behaviour.
- **"I already know this" never promotes to `当已知` by itself.** It lifts an expanded concept to a gloss. Only an
  independent correct answer produces `当已知`.

The brief tells the model, per concept, *which tier and why*: `A 当已知：…——12-01 独立答对` or
`展开：…——上次部分对：Got x + F(x) = [1.1, 1.8] but could not…`. The reason line is the audit trail.

### 4.5 Retrieval

Retrieval is lexical on purpose: it is fast (a hook has a few seconds), explainable, and dependency-free.

- **Normalisation:** NFKC, lower case, the Chinese possessive 的 removed, hyphens, underscores and whitespace
  collapsed to one space, kept only *between two Latin words*. "Softmax 的梯度", "softmax梯度" and "Softmax梯度" are the
  same string; "KV-cache" is "kv cache".
- **Word boundaries:** an alias that starts or ends with a letter or digit must sit on a word boundary
  ("softmax" does not match "softmaxes").
- **Alias hygiene is enforced at registration:** at least 3 Latin letters or 2 CJK characters, and no
  generic words ("model", "loss", "权重", ...), checked on the canonical form so "模-型" is as generic as "模型".
  A concept with an alias that would match half of all questions is rejected, not accepted and regretted later.
- **Specificity:** hits are ranked by the length of the longest matching alias (cap: 8 hits).
- **One hop of prerequisites:** the prerequisites of hit concepts are listed if they already have a record, with
  their tier; those without a record are only counted.
- **Aliases are the user's words.** Retrieval quality is exactly as good as the aliases are close to what the user
  actually types, which is why the rules tell the model to add the user's own phrasing as aliases.

### 4.6 Why deterministic evidence rules before a calibrated P(known)

A probabilistic mastery model (Bayesian knowledge tracing, logistic models, learned embeddings) is the natural next
step, and it is on the roadmap. It is not where this project starts, for four reasons:

1. **No labelled data on day one.** A calibrated model needs outcomes to fit. The labels this harness can produce
   (the *first independent attempt* at each node, recorded before anyone has explained it) only accumulate with use;
   `measure` and `dialogue_learning/backtest.py` already extract them and report two trivial baselines.
2. **Auditability.** Every tier decision is a function of a short, readable evidence list. The model sees the reason,
   so does the user, and a wrong decision can be traced to the evidence line that caused it.
3. **Bounded, visible, cheap-to-correct failure.** A wrong `当已知` costs one letter ("A 不懂"); a wrong `展开` costs
   some reading and one `feedback --outcome verbose`. Neither requires retraining anything.
4. **The default tier dominates a young store.** Most concepts have no evidence at first, and they all land on
   `一句带过`. Getting that default and the correction path right matters more than the third decimal of a probability.

The intended upgrade path (not implemented): `logit P(known) = logit p0 + Σ wₖ · ln LRₖ`, with `p0` from the memory
model, likelihood ratios per evidence kind, time-decayed indirect evidence, and propagation along concept
prerequisite edges, fitted on the first-independent-attempt backtest with a time-ordered split and judged by Brier
score against the baselines `measure` already reports.

---

## 5. Host integration protocols

The core never talks to a host. A host integration is (a) a hook that calls the brief and (b) a rule file that tells
the model what to do with it; Claude Code also gets (c) an end-of-turn check that holds a turn once when the model
skipped a step of the rule. This section records the contracts the hooks were built against.

> **Provenance.** The Claude Code and Antigravity contracts below are the ones the original author built and ran
> these hooks against. They were **not re-verified against live documentation while this repository was prepared**,
> except the end-of-turn check (`Stop`), which was checked against Claude Code's hooks documentation when it was
> added. If a host changes its hook protocol, the tests in `tests/test_hooks.py` and `tests/test_stop_check.py` pin
> what this code *emits and accepts*, and the host's current documentation decides what it expects.

### 5.1 Claude Code: `UserPromptSubmit` to `additionalContext`

| | |
| --- | --- |
| Registered in | `<workspace>/.claude/settings.local.json` (`scripts/hook.py install`) |
| Input (stdin) | JSON with `prompt`, `cwd`, `session_id`, `hook_event_name`, ... |
| Output (stdout) | `{"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "<brief>"}}`, as ASCII JSON (Chinese as `\uXXXX` escapes), so a stdout that cannot encode Chinese still carries it |
| Exit code | **Always 0.** Exit code 2 blocks the user's message. |
| Silent when | the prompt is empty or a slash-command echo; the database does not exist; there is nothing to say; this Python has no `sqlite3` module; **any** exception |
| Command | `<python> <repo>/hooks/claude_prompt_brief.py \|\| true`, timeout 5 s |
| Recognised by | the script name `claude_prompt_brief.py` in the command, not the whole command, so `status`, `remove` and a repeated `install` also find an entry left by another Python or a moved checkout; `install` keeps exactly one |
| Rules | `.claude/rules/dialogue-learning.md` (`install --with-rules`), loaded by Claude Code on its own; `CLAUDE.md` is never touched |

The brief is injected **verbatim and facts-only**. Usage instructions live in the rule file, not in the injection:
imperative sentences inside injected context may trip a model's prompt-injection defences, and the rule file is the
right place for instructions.

The `|| true` is load-bearing: if the interpreter or script is missing, the shell would otherwise report a non-zero
status, and status 2 blocks the prompt.

The brief is written out first and logged only afterwards. A brief that never reached the model (stdout closed, the
host gone) must not appear in the `briefs` log, because `measure` counts the log and `feedback A` resolves a letter
against the latest logged brief. Both brief hooks follow this order, and so does the end-of-turn check: it records a
held message only after the hold was written out.

Because a failing hook is silent by design, the installers carry a separate check: `scripts/hook.py doctor <folder>`
(and `scripts/antigravity_hook.py doctor <folder>`) checks the Python, its SQLite and the database, then runs every
registered command once through `sh -c`, as the host would, against a database and a state file in a temporary folder
(the end-of-turn check against a made-up transcript, whose turn it must hold for the missing assumptions line), and
prints a fix for each problem. `install` itself refuses to register a hook that its Python could not run.

Two adoption details live outside the code. **Permission prompts:** Claude Code asks before it runs each
`learning_state.py` command unless an allow rule covers it, and a loop that needs several calls per turn is tedious
and less likely to be followed with prompts in the way; `install --with-rules` prints a suggested rule rather than
editing your permissions for you. **Absolute paths:** the files an installer writes contain this machine's paths
(home folder, interpreter), so adopters should not commit them to a public repository; the installers say so.

#### End-of-turn check: `Stop` to `decision: block`

The loop depends on the model writing back, and a rule file cannot make it (section 8.1, limitation 2). In Claude Code
a second hook, installed and removed together with the brief hook, checks two steps of the rule as a turn ends, and
holds the turn once when one is missing.

| | |
| --- | --- |
| Registered in | the same `settings.local.json`, event `Stop`; `install` adds it to an earlier install without moving the brief hook |
| Input (stdin) | JSON with `session_id`, `transcript_path`, `stop_hook_active`, `last_assistant_message`, ... |
| Output (stdout) | `{"decision": "block", "reason": "<what is missing, and the line to add>"}` to hold the turn, nothing to let it end; ASCII JSON, as above |
| Exit code | Always 0 |
| Holds when | a teaching turn (one that ran `observe`, `ask` or `graph`) ends without the assumptions line (`本轮当作已知：…` or `Assumed known this turn: …`) although its brief lettered concepts assumed known; or the previous turn asked check questions (registered with `ask`, or under a "Check questions" / 检查题 heading), the user's message reads like an answer, and this turn never ran `observe` |
| Never holds | the same user message twice: `stop_hook_active` lets the continuation it caused end, and a record of held messages (`stop-check.json` next to the database, or `DIALOGUE_LEARNING_STOP_STATE`) lets a later wake-up end; with `DIALOGUE_LEARNING_STOP_CHECK=0`; on **any** exception |
| Command | `<python> <repo>/hooks/claude_stop_check.py \|\| true`, timeout 10 s |
| Recognised by | the script name `claude_stop_check.py`, as for the brief hook |

The reply is already on screen when the hook runs, so a held turn changes nothing the user has read: the model carries
on and appends the line, or records the answer, both of which belong at the end of a reply anyway. The reason names the
rule section that was skipped and, for the assumptions line, gives the line ready to copy, built from the brief's
letters. The hook reads only the session transcript, never the database, so it also runs on a Python without
`sqlite3`. Its two checks are the functions `scripts/rule_violations.py` uses to count the same omissions in past
session logs, so the hook and the statistics agree on what counts as missing.

### 5.2 Antigravity: `PreInvocation` to `injectSteps.systemMessage`

| | |
| --- | --- |
| Registered in | `<workspace>/.agents/hooks.json` (`scripts/antigravity_hook.py install`), key `dialogue-learning` |
| Fires | **before every model invocation**, i.e. once per tool use within a turn, not once per user message |
| Input (stdin) | JSON with `hookEventName`, `conversationId`, `lastUserInput`, `workspacePaths`, `cwd`, `invocationNum`, `initialNumSteps` |
| Output (stdout) | `{"injectSteps": [{"systemMessage": {"systemMessage": "<text>"}}]}`, or `{}` for nothing; ASCII JSON, as in 5.1 |
| Exit code | Always 0 |
| Command | `<python> <repo>/hooks/antigravity_brief.py [--on-demand] \|\| true`, timeout 10 s |
| Recognised by | the `dialogue-learning` key: whatever command is registered under it, from any Python or checkout, is reported by `status` and replaced by `install` |

Because the hook fires several times per turn, it **injects each message once**: it keeps
`antigravity-brief-state.json` (conversation → `{digest, at}`; a 30-minute window; the 50 most recent conversations).
Unlike the Claude Code hook, every injection carries a short usage note, because an injected system message exists to
carry instructions and the note guarantees the model knows what to do with the brief even if the workspace rule did
not load.

**Two modes**

| | Always on | On demand (`--on-demand`) |
| --- | --- | --- |
| Rule file | `.agents/rules/dialogue-learning.md` (`trigger: always_on`) | none: it would load in every conversation |
| Who gets briefs | every conversation in the workspace | only a conversation in which the user said "enable learning brief" (or 启用学习清单) |
| State | none beyond de-duplication | one empty marker file per conversation in `antigravity-enabled/` (they never expire, and parallel conversations never overwrite each other) |
| Switching off | uninstall | "disable learning brief" (or 停用学习清单) in that conversation |
| First injection | brief + usage note | an activation notice, the **full rule text** scoped to "this conversation", then the brief |

The switch phrases are matched by a regular expression that requires the *feature's name* ("learning brief",
"learning harness", "dialogue learning", 学习清单, ...) next to the verb, and understands negation ("don't enable",
"先别启用" turn nothing on), questions ("is the learning brief enabled?" is not a request) and the last-mention-wins
rule for messages that contain both. `tests/test_hooks.py::SwitchPhraseTest` is the specification.

Conversation IDs are sanitised before they become marker file names, so an ID such as `../../x` cannot escape the
marker folder.

### 5.3 Other hosts (Cursor, Codex, anything with a shell)

No hook is shipped for them, but the loop does not need one:

- `python3 scripts/hook.py rules` prints the host-agnostic rule (`rules/learning-loop.md`) with the tool path filled
  in, for `AGENTS.md`, `.cursor/rules/`, or any equivalent.
- Without a hook, the rule tells the agent to fetch the brief itself:
  `learning_state.py brief --prompt "<the user's message>" --log` prints the same block and logs it as a hook would,
  so a later `feedback A` can find its letter. Without `--log` (or `--hook`) the command is a preview and logs nothing.

### 5.4 Failure model

| Situation | Behaviour |
| --- | --- |
| Database does not exist (cold start) | Hooks stay silent. The strictly read-only commands (`brief`, `measure`, `concepts search\|show\|export`) exit 2 with `database does not exist` and create nothing. `topics`, `show`, `history` and every write command (`graph`, ...) create it. |
| Extension tables missing | Treated as an empty store. |
| Database locked or corrupt | The hook swallows the error and prints nothing. The briefs log write is best effort (1 s timeout). `learning_state.py` exits 2 with a message that names the file and says how to move it aside or point `DIALOGUE_LEARNING_DB` elsewhere; the file is never changed. |
| Data folder not writable | `learning_state.py` exits 2 naming the folder and the way out (make it writable, or point `--db` / `DIALOGUE_LEARNING_DB` elsewhere); `doctor` reports the same before anything has been written. |
| Python without `sqlite3`, SQLite older than 3.24 | Hooks stay silent. Every entry point (`learning_state.py`, both installers, the quickstart) calls `dialogue_learning.doctor.require()` before it imports `sqlite3` and exits with what is missing and how to install it, not with a traceback; `install` registers nothing. |
| Writing the hook's output fails | Nothing is logged (section 5.1): only briefs that were written out count. |
| Hook registered by another Python, or from a checkout that moved | `status` shows the command, marks it `BROKEN` when its Python or script is gone, and `install` replaces it in place. |
| A hook fails for any other reason | Silent by design; `doctor` (section 5.1) finds it and prints the fix. |
| The end-of-turn check cannot write its record of held messages | The turn is still held once and the continuation passes (`stop_hook_active`), but a later wake-up for the same message may be held again. |
| Malformed hook input | Silent, exit 0. |
| `brief --hook` fails | Exits 0 as well; exit code 2 would block the prompt. Outside hook mode a failure exits 2 with a message. |
| Stale write from an agent working on old context | Refused with the current revision in the message. |
| The model does not follow the rules | Nothing is written; every concept stays at the default gloss. Harmless, and the weakest link (section 8). In Claude Code the end-of-turn check catches a missing assumptions line or a missing `observe` after an answer, once per message; a model that never starts the loop passes it untouched. |

---

## 6. Optional presentation extension layer (可选展示扩展层)

The core is a zero-dependency state engine. It has **no UI**, and it should not grow one. Two presentation features
are useful on top of it, and both are intentionally **decoupled, optional, and kept out of the core**. They consume
the same machine-readable JSON the CLI already prints, and they neither import core code nor write state themselves.
**No implementation of either layer ships in this repository**: this section documents the contract they are built
on, so that a graph view or a narration step can be written (or swapped) by anyone without touching the core.

| Layer | What it does | What it reads |
| --- | --- | --- |
| **Interactive knowledge dependency graph** (the `learning-graph` sidecar / embed) | Renders a topic's prerequisite graph in a sidebar or embedded view: nodes coloured by status, edges from `requires`, the nodes being explained this turn highlighted, unverified regions fogged out. Clicking a node sends a normal chat message ("continue from this node"), so state still changes only through ordinary turns. | `learning_state.py show TOPIC`, `topics` |
| **Asynchronous TTS voice narration** | After the text of a turn has been sent, a background job rewrites the turn into a short spoken script and synthesises audio, attached after the text. It never delays the first token, plays only on user action, and *listening is never recorded as understanding*. | the turn's own text; optionally `show` for node names |

### 6.1 The JSON contract they depend on

`learning_state.py topics` returns `{total, counts, topics: [{id, title, goal, revision, updated_at, total, counts}]}`.

`learning_state.py show TOPIC` returns (fields only ever get added, never repurposed):

```jsonc
{
  "id": "ml-transformer-block", "title": "...", "goal": "transformer-block",
  "revision": 1, "mapping_revision": 1, "updated_at": "2026-12-01T00:00:00+00:00",
  "total": 5,
  "counts": {"verified": 1, "self_reported": 0, "partial": 1, "unclear": 0, "unknown": 3, "review_due": 0},
  "ready": ["score-with-dot-product", "add-back-input"],     // not verified, prerequisites met: good places to continue
  "gaps": [...], "unresolved": [...], "review_due": [...],
  "goal_ready": false, "can_advance": false, "all_verified": false,
  "open_round": {"id": "r-demo-01", "questions": [{"node": "...", "prompt": "...", "number": 1}]},   // or null
  "nodes": [{
    "id": "add-back-input", "label": "...", "requires": [], "blocked_by": [],
    "status": "partial",                // verified | self_reported | partial | unclear | unknown | review_due
    "display_status": "不清楚",          // 已清楚 | 待确认 | 不清楚 | 待复查  (what a renderer shows)
    "understood": false,                // status == verified
    "evidence": "...", "next_check": null, "assessed_at": "...",
    "mastery": {"reason": "partial", "reason_text": "...", "stability_days": null, "retrievability": null,
                "review_due_at": null, "independent_attempts": 1, "independent_successes": 0, "...": "..."},
    "concepts": [{"id": "residual-connection", "label": "...", "weight": 1.0}]
  }],
  "concepts": {"softmax-normalize": {"label": "...", "p_known": null,   // null = not estimated; never read it as 'unknown'
                                     "evidence_elsewhere": [{"topic": "...", "node": "...", "status": "verified",
                                                             "display_status": "已清楚", "retired": false}]}}
}
```

`brief --json` returns `{id, text, topic, matched: [{concept, alias}], items: [{concept, tier, letter, via}]}`.
`measure` and `history TOPIC [NODE]` are the other read surfaces.

Because the layer is a *consumer of a stable JSON contract*, it can be replaced, run in another process, or removed
without touching the core, and the core's tests do not depend on it.

---

## 7. Comparative positioning

Several projects adapt AI behaviour to a learner. They differ in **what the learner model controls**, **when and
how its state reaches the model**, and **whether you have to enter their flow**. The table is a summary, not a
ranking: most of these are more mature, more featureful, and better evaluated than this repository, and several are
complementary to it.

> **Reading the table.** Facts about LearnHarness, DeepTutor, Tutor MCP, and The Learning Harness come from code and
> documentation inspections done in late November 2026 (none of the apps were run end to end) and may be out of date.
> Please check the projects directly before relying on any cell.

| | **This harness** | **LearnHarness** (Amos Blomqvist, AGPL-3.0) | **DeepTutor** (HKUDS, Apache-2.0) | **Tutor MCP** (`ArnaudGuiovanna/tutor-mcp`, MIT, alpha) | **The Learning Harness** (Ojasvi Yadav, closed beta) |
| --- | --- | --- | --- | --- | --- |
| Form | Hook + rule files + SQLite CLI, retrofitted onto existing chats | Standalone lesson-based desktop learning app | Self-contained learning application (web, desktop, CLI) | MCP server (Go + SQLite) | Mac application |
| What the learner state **controls** | **Explanation depth per concept inside one answer** | Within-lesson pacing & plan via diagnostic check (knowledge graph stores objective concepts, explicitly not ability ratings) | What to study next; gates progress between knowledge points | Which concept to teach next and which activity | What to learn and what to skip, from an evidence list |
| How state **reaches the model** | A hook injects a short brief *before the model writes*; the model also writes back | Inside the lesson session; new sessions only see prior lesson/concept names from the knowledge graph | Inside the application (learning goals/summaries auto-loaded; external agents can pull memory via its bundled skill, not auto-injected pre-reply) | The model calls tools in the conversation | Inside the application |
| Evidence source | Behaviour in ordinary chats: explanations, applications, transfers, one-letter corrections | Diagnostic pre-check + in-lesson thinking & check questions (no cross-session ability score yet) | Mastery checks; layered learner memory | Assessments with frozen rubrics | Dated checks of facts, concepts, skills |
| User can see and correct it | Reply ends with the assumptions, each lettered; one letter corrects | Ask the tutor in-lesson to revise the plan | Memory graph, readable and editable | Open learner-model view | Plan confirmed by the user |
| Works across hosts | Claude Code, Antigravity; any shell-capable agent via rules | Standalone app (can invoke Claude Code CLI as a backend, with hooks/`CLAUDE.md` disabled) | Application; external agents can query memory via bundled skill | Any MCP client | Inside the application only |
| Forgetting | Fixed FSRS-6-shaped curve per node, marks `review_due` | Separate practice sessions + flashcard plugin (separate from lesson tutor) | Review tasks | FSRS-5 per concept, schedules reviews | Re-checks; falls back one step when a check fails |
| Probabilistic mastery | **No** (deterministic evidence rules) | **No** (cross-session ability scoring not present in knowledge graph) | Per knowledge point gate | **Yes** (Bayesian knowledge tracing) | Evidence list |
| Needs a curriculum or learning flow first | **No** | Yes (start a lesson for a goal) | Yes | Yes (a domain concept graph) | Yes (a learning goal) |
| Evidence that it improves learning | **None.** Unit and end-to-end tests only | None (explicitly noted in its own docs) | Simulated-student evaluation; memory evaluation on synthetic samples | States its tests cannot show learning effect; an evaluation protocol exists, without data | None found |
| Maturity | Experimental, one author, ~210 tests | Large, actively maintained | Large, actively maintained | Alpha | Closed beta |

### Where this is different, and where it is not

- **Different:** the control point (depth *within* an answer rather than the next lesson), the timing (a hook injects
  before the model writes, so the first paragraph already reflects the state), and the retrofit nature (it attaches
  to chats you already have, in hosts you already use, without a curriculum).
- **Not different, and behind:** probabilistic mastery estimation, diagnostics and placement tests, multi-user
  deployment, a real UI, curricula, and above all **evaluation**. The tutoring systems above model mastery
  more rigorously. This harness is closest in spirit to using one of them as the *curriculum* and this as the
  *explanation-depth* layer.
- **A shared weakness:** all of these depend on an AI to *judge* the learner's answers, and none has shown the
  effect on learning outcomes that would justify strong claims (section 8).

---

## 8. Honest limitations and roadmap

### 8.1 Limitations

1. **Experimental, unvalidated.** There is no controlled study, no user trial, no measured effect on learning or on
   conversation efficiency. `measure` and `scripts/conversation_stats.py` can show whether numbers move after
   installation (reply length, "I don't get it" counts, missed-explanation rate per 100 assumed-known concepts), not
   *why*, and not whether people learn more. Treat the design as a hypothesis.
2. **The cold start relies on the host model following the rules.** Nothing writes to the store except the model's own
   `graph`, `ask`, `observe` and `feedback` calls. If the model skips them, the store stays empty and every concept
   stays at the default one-sentence gloss: harmless, and useless. The rules, the quickstart and the tests make the
   loop *executable and verified*; they cannot make a particular model *comply*. Installing the rule file
   (`--with-rules`) matters more than any other setting. In Claude Code, the end-of-turn check (section 5.1) holds a
   turn once when it skips the assumptions line or the `observe` after an answer, and `scripts/rule_violations.py`
   counts how often that happened in past sessions; neither catches a model that never starts the loop.
3. **The model judges the user's answers.** `observe` records what the model says the user showed, and nothing
   checks that judgement against a human or a rubric. Models agreeing with each other is not the same as being right,
   so a model-judged "correct" can be wrong. The strict `assistance` semantics and the user-visible assumptions line
   mitigate this; they do not remove it.
4. **Retrieval is lexical.** A concept is found only if one of its aliases appears in the message. Paraphrases,
   misspellings and new vocabulary miss until an alias is added. There is no semantic fallback.
5. **Concept hygiene is manual.** Models may register near-duplicate concepts; `concepts merge` and `concepts search`
   exist, nothing runs them automatically.
6. **Tiers are rules, not calibrated probabilities.** Thresholds (7/10/14-day stability, one-hop prerequisites,
   primary-only blame, "weak evidence never makes known") are reasoned defaults, not fitted values.
7. **"Known" is not "mastered".** `当已知` means *demonstrated independently and recently on at least one node using
   this concept*, and nothing stronger.
8. **Node-level and concept-level views can disagree** after a correction (a node can read "clear" while one of its
   concepts is `展开`). The rules say the concept tier decides.
9. **The brief is rendered in Chinese.** The tier names are literal tokens; the rules explain them, and models
   handle them fine, but there is no English rendering yet. Hook messages and CLI errors are in English.
10. **Single user, plain text, POSIX.** No authentication or encryption (the file is local, in a `0700` folder);
    evidence text is stored in plain text; hook commands assume a POSIX shell; Windows is untested.
11. **Reserved, not implemented:** `concept_evidence.kind` values `implied` / `inferred` and `ln_lr`,
    `rounds.assumed`, and a numeric `p_known` (the field is present and `null`).
12. **Host protocols can change.** See the provenance note in section 5.
13. **Permission prompts add friction.** Until the user allows `learning_state.py` commands in the host, each
    write-back call may ask for approval, which makes the loop less likely to run. The installer prints the rule to add;
    it does not add it.
14. **Silent mistakes in model-written payloads are only partly caught.** An unknown field (`"concept"` for
    `"concepts"`) now produces a warning and an `ignored_fields` entry, and `unmapped_nodes` lists nodes saved without
    concepts, but a *plausible wrong* mapping is indistinguishable from a right one. `concepts strict on` forces every
    node to be mapped; it cannot check the mapping is sensible.

### 8.2 Roadmap

| # | Item | Notes |
| --- | --- | --- |
| R1 | **Post-turn concept extraction and merge.** After a turn, extract candidate concepts and the user's own phrasing, compare each against the registry (top-K nearest by alias and label, then a merge-or-create decision), and harvest user phrasing into aliases automatically. | Conceptually inspired by the extract-and-merge pipeline of LearnHarness; to be implemented cleanly from scratch under MIT, taking neither code nor text from that AGPL-licensed project. Runs as an optional host-side step (a post-turn hook) so it does not depend on the model's discipline. Proposals should be reviewable as a diff. |
| R2 | **Calibrated `logit P(known)` and edge propagation.** Fit likelihood ratios and a prior on the first-independent-attempt backtest (time-ordered split), propagate evidence along concept prerequisite edges, and fill `p_known`. | Gate: must beat the constant-rate and "no evidence = unknown" baselines on Brier score, with intervals, before it replaces any rule. |
| R3 | **Evaluation protocol E1 to E4** (below). | The prerequisite for any claim of benefit. |
| R4 | English rendering of the brief (tier names, reasons), selectable by locale. | Tokens stay stable; only the surface changes. |
| R5 | More hosts (a Codex hook, an editor-rules generator) and a Windows-safe command form. | |
| R6 | Optional semantic retrieval fallback when no alias matches. | Must stay optional to keep the core dependency-free. |

**Evaluation protocol (R3)**

| | Question | Data | Compared with | Metrics |
| --- | --- | --- | --- | --- |
| **E1** | Does the state predict the next independent answer? | first independent attempts, public knowledge-tracing datasets | constant rate; "no evidence = unknown"; a Bayesian-knowledge-tracing baseline | Brier score, AUC, calibration curve |
| **E2** | Does the explanation change *only where the state says it should*? | a fixed concept graph with sampled knowledge states | self-reported level in the prompt; evidence without tiers; no state | expanded-iff-should-expand precision and recall |
| **E3** | With learner state, is the model less likely to over-help or over-explain? | an over-help benchmark of tutoring decisions | the bare model | the benchmark's published metrics |
| **E4** | Do people understand faster? | a small human study | self-report-in-prompt; a tutoring system | post-test score, reading time, turns per question, "I don't get it" rate |

E2 and E3 would be the direct evidence that tiering does what it is designed to do. E1 is a precondition for R2. E4 is
the only one that measures what the project is *for*.

---

## 9. Testing

`python3 -m unittest discover -s tests -v` runs about 290 tests in 20 to 60 seconds (depending on the interpreter), with no network, no skipped
tests, no database snapshot and no dependency on the date it runs on (all times are relative). Every subprocess runs
with a throw-away `HOME` and without any `DIALOGUE_LEARNING_*` variable, so no test can reach a real state directory.

| File | Covers |
| --- | --- |
| `test_state.py` | schema compatibility (version stays 2, baseline columns, v1 migration, read commands never create or modify), graph validation and revisions, the ask/observe state machine and status derivation, `show` semantics, the memory model, the backtest, default paths, hook-mode exit codes |
| `test_ask_checks.py` | `ask` refusing a skipped question sent again (question numbers, emphasis and whitespace ignored; the latest registration decides; half-answered rounds) and a question on a node verified and not yet due for review; `--user-requested`; a retried registration, and nodes that are due for review, answered with a hint, unanswered or reopened by a later mistake, still accepted |
| `test_concepts.py` | alias normalisation and boundaries, generic-alias rejection, the Q-matrix, strict mode, revisions, merge, export/import round trips, retired mappings, the alias-harvesting flow |
| `test_brief.py` | tier rules (including the same-second tie), evidence attribution, brief rendering and caps, the log, letters, feedback, `measure` |
| `test_hooks.py` | both hooks (silence, exit codes, once-per-message, both modes, switch phrases, ASCII output under any stdout encoding, no log entry for a brief that could not be written out) and both installers (idempotent, backups, `--with-rules` never touching `CLAUDE.md`, installed commands executed through `sh -c`, stale and duplicate registrations found and replaced) |
| `test_stop_check.py` | the end-of-turn check: held once per user message (the continuation it caused, a later wake-up, its own feedback message), both checks, Chinese and English lines and answers, `last_assistant_message`, the switch, malformed input, a Python without `sqlite3`; both hooks installed and removed together, an older install upgraded, duplicates; `doctor` holding a made-up turn, and failing a hook that does not hold or holds for another reason |
| `test_doctor.py` | a Python without `sqlite3` (simulated on `PYTHONPATH`) and an old SQLite: readable messages from every entry point, installers that refuse, silent hooks; the damaged-database and unwritable-folder messages; `doctor` passing a healthy install of either host without touching the real database, and catching a missing hook, a vanished interpreter and an interpreter without `sqlite3` |
| `test_conversation_stats.py` | turn statistics, the `--since` timezone fix, `--all-sessions` for a pre-install baseline, wrong folders being errors rather than silent zeros |
| `test_rule_violations.py` | what counts as a teaching turn, an assumptions line (either language; letters inside the prerequisite line), a check-question answer and an `observe`; forked sessions counted once; the CLI's JSON and table; a bad `--since` and missing folders as errors |
| `test_cold_start_e2e.py` | the rule files' own examples run verbatim on an empty database; every command and flag the rules mention exists in the CLI; the real hook driven from silent to personalised to flipped by one letter; evidence following a concept into a new topic; the quickstart leaving no trace |
| `test_docs.py` | every script the docs tell you to run exists, relative links and anchors resolve, the README's example brief is what the quickstart really prints, both READMEs show the same commands |

The suite also passes on Python 3.9, 3.13 and 3.14. As a sanity check on the tests themselves, each of the fixed
bugs and safety properties above (tie-breaking, the naive `--since`, self-report promotion, exit codes, `|| true`,
read-only commands, review expiry, a typo in a rule example; logging a brief before writing it out, non-ASCII hook
output, recognising a hook by its whole command, an entry point or installer that skips the environment check, a
corruption message without the file, a `doctor` that never runs the hook) was re-introduced in a scratch copy and the
suite failed every time. The same was done for the end-of-turn check and the `ask` refusals (either refusal removed;
question numbers not stripped; an assumptions-line letter recognised only at the start of a line; English lines or
answers not recognised; the record of held turns, `stop_hook_active` or `last_assistant_message` ignored; `install`
adding only one missing hook; a `doctor` that accepts any hold).
