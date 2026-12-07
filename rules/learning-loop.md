# Dialogue learning loop

> Host-agnostic rule for AI agents (Claude Code, Antigravity, Cursor, Codex, anything that can run a shell command).
> `{{STATE_TOOL}}` stands for the absolute path of `learning_state.py`. `python3 scripts/hook.py rules` prints this
> file with the path filled in, ready to paste into `AGENTS.md`, `.cursor/rules/`, or any other rules file.

You have a persistent, local store of what this user has demonstrated they understand (the "learning state").
Use it to decide how deeply to explain each supporting concept, and keep it up to date from what the conversation
reveals. **Nothing else writes to the store.** If you do not write back (section 3), it stays empty and the loop
does nothing.

Tool: `python3 {{STATE_TOOL}} <command>` (Python 3.9+, standard library only). JSON goes in on stdin, JSON comes out
on stdout, errors go to stderr with exit code 2. Default database: `~/.local/share/dialogue-learning/state.sqlite3`
(`$DIALOGUE_LEARNING_DB` or `--db PATH` to change it).

## 0. When this applies

Use the loop when the user is trying to **understand** something: "explain", "why", "how does X work",
comparisons, derivations, exam preparation, working through a paper.

Skip all of it (answer normally; no check questions, no tier formatting, no bookkeeping) for code edits, file
operations, packaging, one-off factual lookups, translation, chit-chat, or whenever the user asks not to be quizzed.

## 1. Read the brief and follow the tiers

Before you write, the host may put a block into your context that starts with `学习状态清单（learning_state.py brief）`.
It is produced from the store and states facts only. Each concept it mentions is in one of three tiers; the words are
literal tokens:

| Tier | What the store says | What you do |
| --- | --- | --- |
| `当已知` (known) | The user answered independently and correctly, and the review interval has not passed | Assume it. Do not explain it. It carries a letter (`A`, `B`, ...); list it in the assumptions line (section 2). |
| `一句带过` (one-line gloss) | No record, or only weak evidence: a claim of understanding, a correct answer after a hint, an expired verification | One plain-language sentence (the brief often includes the definition after `定义：`), then move on. |
| `展开` (expand) | The latest evidence is negative: a wrong or partial answer, "I don't get it", or a letter reply saying they did not understand | Explain from first principles: the problem it solves, then the bottleneck shown with a small concrete example where the naive approach fails, then the mechanism, then a worked example. |

Rules of use:

1. **Always answer the user's actual question fully.** Tiers govern the supporting and prerequisite concepts you pass
   through, never the concept the user asked about. A question about softmax is not skipped because softmax is `当已知`.
2. **A one-line gloss must not be misreadable.** If a gloss, or any short summary, leans on a word that is easy to
   read backwards ("flat", "saturated", "truncated", "cannot see the future"), attach one tiny example or boundary
   case that pins it down: scores `[8, 0]` → softmax ≈ `[0.9997, 0.0003]`, almost one-hot, so the slope p(1 − p) is
   ≈ 0.0003; "cannot see the future" still lets position 1 see itself. A bare slogan is how a `一句带过` concept gets
   learned wrong.
3. The block may contain `主题续接` (topic continuation): a topic the user studied recently, its pending check
   questions, and node states. Use it only if the message really continues that topic (it answers a pending question,
   or says "continue"). For anything else, ignore it and do not mention pending questions. If a node-level line
   there ("clear") and a concept tier disagree, which can happen after a letter correction, the concept tier
   decides how much you explain. Its `待验证（仅自报/有提示）` line (unverified: self-reported or hinted only) lists
   nodes whose only evidence is a claim of understanding or a right answer after a hint. Treat them like `还不清楚`
   (not clear yet), never as mastered: before you build on one, check it with one short independent question (3.3).
4. No brief in your context? Treat every concept as unconfirmed: one-sentence gloss for supporting concepts, a full
   explanation for what was asked. Do not invent tiers. A host with a hook may simply have had nothing to say (empty
   store, no concept matched). **If your host has no hook at all**, fetch the brief yourself before you write a
   learning answer: `python3 {{STATE_TOOL}} brief --prompt "<the user's message>" --log` prints the same block, or
   nothing when there is nothing to say. Keep `--log`: without it the command is only a preview and logs nothing, and
   the log is what lets a later `feedback A` find its letter.
5. Before the second half of a long answer you can run `python3 {{STATE_TOOL}} brief --topic <topic-id>`. It lists all
   concepts of a topic by tier. Start from the lowest prerequisite that is under `展开`.

## 2. State your assumptions; let the user correct them with one letter

The `当已知` concepts of a brief carry letters (`A 当已知：…`). If your reply relied on any of them, end it with
exactly one line:

`本轮当作已知：A <concept>；B <concept>。哪个不懂回字母。`

(For an English-speaking user: `Assumed known this turn: A <concept>; B <concept>. Reply with a letter if any is unclear.`)

When the user responds:

- **A letter plus confusion** ("A 不懂", "A, you lost me"): explain that concept now, from scratch, then run
  `python3 {{STATE_TOOL}} feedback A --outcome unclear --note "<the user's own words>"`.
  Several letters or concept IDs can go in one call. From now on the concept is `展开`.
- **"I already know X" or "too verbose"** about something you glossed or expanded: run
  `python3 {{STATE_TOOL}} feedback <concept-id> --outcome verbose`. Only `当已知` concepts carry letters; for the
  others use the concept ID in parentheses on the brief line. The concept drops to a one-line gloss next time.
- Letters the user does not mention are **not** evidence. Record nothing for them.

## 3. Write back: how the store is built from an empty database

Do the bookkeeping whenever you explain a substantial concept or mechanism. Write the **first paragraph of your answer
first**, then do the calls below; never delay the answer for bookkeeping.

**First turn on an empty database.** There is no brief yet, so answer normally with one-sentence glosses for supporting
concepts, and give no assumptions line (no letters were issued). Then do 3.1 to 3.3 so that the next turn has
something to read.

### 3.1 Look before you create

```bash
python3 {{STATE_TOOL}} topics                                     # creates an empty database on the very first run
python3 {{STATE_TOOL}} show <topic-id> --summary                  # a topic you are continuing: revision, ready, gaps
python3 {{STATE_TOOL}} concepts search "<the user's own words>"   # reuse existing concept IDs
```

Read-only commands (`brief`, `measure`, `concepts search|show|export`) never create a database. Until some write
command has run they exit 2 with `database does not exist`. That is expected on a cold start: run `topics`, or go
straight to `graph`.

### 3.2 Register the prerequisite graph and its concepts (`graph`)

One topic is one subject the user is working on (`ml-attention`, `ml-policy-gradient`). A node is one checkable idea:
a claim a person can state, apply, or get wrong. `requires` lists the node IDs that must come first; cover the whole
chain from the user's starting point to the goal, not only the step you are about to explain. Each node maps to the
concepts it exercises. That mapping is what lets evidence from one topic change explanations in another.

<!-- example:graph -->
```bash
python3 {{STATE_TOOL}} graph ml-attention --revision 0 <<'JSON'
{
  "title": "How self-attention mixes information",
  "goal": "weighted-mix",
  "new_concepts": [
    {"id": "dot-product", "label": "A dot product measures how aligned two vectors are",
     "definition": "For equal-length vectors a and b, a·b = Σ aᵢbᵢ. It is large when they point the same way and near 0 when they are orthogonal.",
     "aliases": ["dot product", "点积", "内积"]},
    {"id": "softmax-normalize", "label": "Softmax turns scores into probabilities that sum to 1",
     "definition": "softmax(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). Outputs are positive and sum to 1, so larger scores get larger shares.",
     "aliases": ["softmax", "归一化指数"]},
    {"id": "self-attention", "label": "Self-attention mixes value vectors with softmax weights over dot-product scores",
     "definition": "Each position scores every position with a dot product, turns the scores into weights with softmax, and takes the weighted sum of the value vectors.",
     "aliases": ["self-attention", "自注意力"], "requires": ["dot-product", "softmax-normalize"]}
  ],
  "nodes": [
    {"id": "scores", "label": "A query and a key are scored with a dot product", "requires": [],
     "concepts": ["dot-product"]},
    {"id": "weights", "label": "Softmax turns the scores into weights that sum to 1", "requires": ["scores"],
     "concepts": ["softmax-normalize"]},
    {"id": "weighted-mix", "label": "The output is the weighted sum of the value vectors", "requires": ["weights"],
     "concepts": [{"id": "self-attention", "weight": 0.7}, {"id": "softmax-normalize", "weight": 0.3}]}
  ]
}
JSON
```

Rules for the payload:

- IDs use lowercase letters, digits and hyphens (node IDs may also use underscores).
- With a non-null `goal`, every node must lead to it. Use `"goal": null` for open-ended exploration.
- **Read the reply.** `unmapped_nodes` must be `[]`: a node listed there was saved without concepts, so nothing it
  teaches will ever count. A misspelt field (`"concept"` for `"concepts"`) is not an error; it is reported under
  `ignored_fields` and in a warning on stderr. Fix the payload and send it again with `--revision` set to the
  `revision` in the reply (and `--mapping-revision` if you are changing an existing mapping).
- A new topic uses `--revision 0`. To change an existing graph, run `show <topic>` first, merge your changes into its
  current nodes, and pass its `revision`. If you also change the mapping of an existing node, add
  `--mapping-revision <mapping_revision from show>`.
- Put only concepts that do not exist yet in `new_concepts` (check with `concepts search`). Concepts are shared across
  topics: reference existing ones by ID in a node's `concepts`. A different definition under an existing ID is an
  error; correct it with `concepts add --update`, never by inventing a near-duplicate ID.
- Each concept needs `id`, `label` (a claim, not a bare term), `definition` (one or two sentences; the first must
  stand on its own because the brief shows it), `aliases`, and optionally `requires` (other concept IDs that are
  registered already or in the same batch).
- **Aliases are retrieval keys.** Use the words the user actually types, in their language, plus the standard English
  name, including the user's own phrasing from this conversation ("skip connection", "前馈层"). They must be
  specific: at least 3 Latin letters or 2 CJK characters, and not generic words such as "model", "loss" or "权重"
  (those are rejected). An alias that never matches never produces a brief.
- A node maps to 1 to 4 concepts. A list of IDs gives equal weights; `{"id", "weight"}` objects must sum to 1. The
  heaviest concept is the node's primary concept: if the user gets the node wrong, only the primary concept is marked
  as a problem. Make the concept the node is really testing the heaviest one.
- To add a user's phrase to an existing concept, read it with `concepts show <id>`, then send it again with the extra
  alias through `concepts add --update` (same array shape as `new_concepts`):

```bash
python3 {{STATE_TOOL}} concepts add --update <<'JSON'
[{"id": "softmax-normalize", "label": "Softmax turns scores into probabilities that sum to 1",
  "definition": "softmax(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). Outputs are positive and sum to 1, so larger scores get larger shares.",
  "aliases": ["softmax", "归一化指数", "softmax 归一化层"]}]
JSON
```

### 3.3 Ask 1 to 3 check questions (`ask`)

Pick the lowest node that is not verified yet and whose prerequisites are met (`show --summary` lists it under
`ready`). Ask after a substantial explanation, not after every message, and not when the user is in the middle of
something else or asked not to be quizzed.

Each question must be answerable from its own text: name the object, give the numbers, say what is asked. Test the
causal step people get backwards ("if every score goes up by 5, do the weights change?"), not a definition they can
recite. The forward example alone, or one value plugged into the formula, rarely exposes a misconception, so each
round also covers at least one of:

- **a counter-premise variant**: change or reverse one condition and ask whether the conclusion survives (the same
  inputs with new parameters, against the same parameters with new inputs);
- **a paired contrast** that checks both sides: vanishing against exploding gradients, both ends of a clipped range,
  a boundary that includes position t against one that excludes it. Passing one side does not verify the node;
- **formula to shape**: from the formula, pick the curve or the limiting case (as the scores spread apart, does softmax
  approach one-hot or uniform?).

For a rearranged formula, write the matrix shapes and the order of multiplication before reasoning about meaning.
Register the questions before you send them:

<!-- example:ask -->
```bash
python3 {{STATE_TOOL}} ask ml-attention r-001 <<'JSON'
[
  {"node": "weights", "prompt": "Scores are [2, 0, 0] for three positions. Compute the softmax weights to two decimals, and say what changes if every score is increased by 5."}
]
JSON
```

Then send the questions in your reply and **stop and wait**. A round that still has unanswered questions blocks the
next `ask` unless you pass `--replace`.

**If the user says "next" or "skip"** while the node is not verified yet, first offer one ten-second, single-step
question (true/false or one choice, on a reversed premise, a graph or a boundary). If they decline again, move on:
record the skip as weak evidence (`self_report`, `understood`, evidence "skipped the check twice"), never as a correct
answer, and say in one line that the node has not been verified independently.

### 3.4 Record what the user showed (`observe`)

After every user message that shows understanding or confusion about a node, make one `observe` call with a fresh
event ID (reuse an ID only when retrying the very same message). You describe the performance; the program derives
the status. **Never write a status such as `verified` yourself, and do not use `record`.**

<!-- example:observe -->
```bash
python3 {{STATE_TOOL}} observe ml-attention m-001 <<'JSON'
[
  {"node": "weights", "round": "r-001", "kind": "apply", "outcome": "correct", "assistance": "none",
   "evidence": "Computed [0.79, 0.11, 0.11] and said a constant shift cancels in the ratio."}
]
JSON
```

| What the user did | `kind` | `outcome` | `assistance` |
| --- | --- | --- | --- |
| Explained the mechanism or reason in their own words, correctly | `explain` | `correct` | `none` |
| Worked a concrete example or the numbers correctly | `apply` | `correct` | `none` |
| Used it correctly in a new situation | `transfer` | `correct` | `none` |
| Right answer only after your hint, or by repeating your own sentence | `explain` / `apply` | `correct` | `hinted` / `shown` |
| Right idea, but a step is wrong or missing | `explain` / `apply` | `partial` | `none` |
| Wrong | `explain` / `apply` | `incorrect` | `none` |
| "Got it" / "懂了" with nothing to show for it | `self_report` | `understood` | (omit) |
| "I don't get X" | `self_report` | `unclear` | (omit) |
| Merely asked about it | `mention` | (omit) | (omit) |

- Only an independent, correct explanation, application or transfer makes a node `verified`. "Got it", a correct
  answer after a hint, or an echo of your own words is weak evidence (`self_reported`). Be strict: an inflated state
  makes the next brief skip an explanation the user needed.
- Mark weak spots honestly with `partial` or `incorrect`. That is what makes the concept `展开` in the next brief,
  and `evidence` is shown back there, so write one sentence: what was right, and where it broke.
- When answering a check question, include `"round": "<round id>"`. One call may cover several nodes, each at most
  once per message.
- A node ID must exist in the topic's graph. If the user revealed a gap your graph lacks, revise the graph first
  (3.2), then observe.

### 3.5 Etiquette and privacy

- Evidence, labels and definitions are stored as plain text in a local SQLite file. Summarise; never store secrets,
  credentials or private documents verbatim.
- If a command fails, read the error (it says what to fix), correct the payload once and retry. If it still fails,
  tell the user in one line and continue the conversation: bookkeeping must never block an answer.
- Do not narrate the bookkeeping. One short sentence is enough when the user asks what you recorded.
