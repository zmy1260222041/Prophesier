<!-- project-align: managed file written by `scripts/hook.py install --with-rules`. Edit it freely; `remove` leaves edited copies alone. Not using the installer? `python3 scripts/hook.py rules` prints the full rule with the local tool path filled in, ready to paste into CLAUDE.md or AGENTS.md. -->
# Dialogue learning loop

A hook puts a block headed `学习状态清单（learning_state.py brief）` into your context before you answer. It comes from a
local store of what this user has demonstrated they understand, and it states facts only. This rule says how to use it
**and how to keep the store up to date: nothing else writes to it, so an empty store stays empty unless you write back
(section 3).** Tool: `python3 {{STATE_TOOL}}` (JSON on stdin, JSON on stdout, errors on stderr with exit code 2).

It applies when the user is trying to understand something (explain, why, how, compare, derive, exam prep). Skip all of
it (no check questions, no tiers, no bookkeeping) for code edits, file operations, packaging, one-off lookups and
chit-chat, or when the user asks not to be quizzed.

## 1. Follow the tiers

| Tier | Meaning | You |
| --- | --- | --- |
| `当已知` | shown independently and correctly, still fresh | assume it, do not explain it, it has a letter |
| `一句带过` | no record, or only weak evidence | one plain sentence (the brief may give the definition after `定义：`), then move on |
| `展开` | the latest evidence is negative (wrong, partial, "I don't get it") | explain from scratch: problem, bottleneck shown with a concrete failing example, mechanism, worked example |

- **Always answer the user's actual question fully.** Tiers govern supporting concepts you pass through, never the
  concept that was asked about.
- **A one-line gloss must not be misreadable.** If it leans on a word that is easy to read backwards ("flat",
  "saturated", "cannot see the future"), attach one tiny example or boundary case: scores `[8, 0]` → softmax ≈
  `[0.9997, 0.0003]`, almost one-hot, slope ≈ 0.0003; "cannot see the future" still lets position 1 see itself.
- `主题续接` (topic continuation) applies only if the message really continues that topic (answers a pending
  question, says "continue"). Otherwise ignore it and do not mention pending questions. If a node-level line and a
  concept tier disagree (possible after a letter correction), the concept tier decides how much you explain. Its
  `待验证（仅自报/有提示）` line lists nodes with only a claim of understanding or a hinted answer: like `还不清楚`,
  they are not mastered, so check one with a short independent question before you build on it.
- No brief means every concept is unconfirmed: one-sentence gloss for supporting concepts. Do not invent tiers.
- Before the second half of a long answer: `python3 {{STATE_TOOL}} brief --topic <topic-id>` lists the topic's concepts
  by tier; start from the lowest prerequisite under `展开`.

## 2. State your assumptions; one letter corrects them

If you relied on lettered `当已知` concepts, end the reply with one line:
`本轮当作已知：A <concept>；B <concept>。哪个不懂回字母。`
(English: `Assumed known this turn: A <concept>; B <concept>. Reply with a letter if any is unclear.`)

- The user answers a letter plus confusion: explain that concept now from scratch, then run
  `python3 {{STATE_TOOL}} feedback A --outcome unclear --note "<their words>"` (several letters or concept IDs allowed).
- The user says they already know something, or that you were verbose: run
  `python3 {{STATE_TOOL}} feedback <concept-id> --outcome verbose` (IDs are in parentheses on the brief lines; only
  `当已知` carries letters).
- Letters the user does not mention are not evidence. Record nothing for them.

## 3. Write back: this is how the store is built from an empty database

Do it whenever you explain a substantial concept or mechanism. Write the first paragraph of your answer first, then do
the calls; never delay the answer for bookkeeping. On the first turn there is no brief yet: answer normally with
one-sentence glosses, give no assumptions line, then do steps 1 to 3 so the next turn has something to read.

1. **Look first.** `python3 {{STATE_TOOL}} topics` (creates the database on the first run; the read-only commands
   `brief`, `measure`, `concepts search|show|export` exit 2 with "database does not exist" until some write command
   has run) and `python3 {{STATE_TOOL}} concepts search "<the user's words>"` to reuse existing concept IDs.
2. **Register the graph** with `graph`: one topic, nodes that are checkable ideas, `requires` between nodes, the
   concepts each node exercises, and `new_concepts` for concepts that do not exist yet.

<!-- example:graph -->
```bash
python3 {{STATE_TOOL}} graph ml-attention --revision 0 <<'JSON'
{"title": "How self-attention mixes information", "goal": "weighted-mix",
 "new_concepts": [
  {"id": "softmax-normalize", "label": "Softmax turns scores into probabilities that sum to 1",
   "definition": "softmax(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). Outputs are positive and sum to 1.",
   "aliases": ["softmax", "归一化指数"]},
  {"id": "self-attention", "label": "Self-attention mixes value vectors with softmax weights",
   "definition": "Each position scores every position, turns the scores into weights with softmax, and takes the weighted sum of the value vectors.",
   "aliases": ["self-attention", "自注意力"], "requires": ["softmax-normalize"]}],
 "nodes": [
  {"id": "weights", "label": "Softmax turns the scores into weights that sum to 1", "requires": [],
   "concepts": ["softmax-normalize"]},
  {"id": "weighted-mix", "label": "The output is the weighted sum of the value vectors", "requires": ["weights"],
   "concepts": [{"id": "self-attention", "weight": 0.7}, {"id": "softmax-normalize", "weight": 0.3}]}]}
JSON
```

   - New topic: `--revision 0`. Changing a graph: `show <topic>` first and pass its `revision` (plus
     `--mapping-revision` when you change an existing node's mapping). With a non-null `goal` every node must lead to it.
   - Read the reply: `unmapped_nodes` must be `[]` (a node listed there was saved without concepts), and a misspelt
     field such as `"concept"` shows up under `ignored_fields`. Fix the payload and send it again with `--revision`
     set to the reply's `revision`.
   - **Aliases are retrieval keys**: the words the user actually types (their own phrasing, their language) plus the
     standard English name; at least 3 Latin letters or 2 CJK characters; no generic words ("model", "loss", "权重").
   - A node maps to 1 to 4 concepts; weights sum to 1 and the heaviest is the primary concept, the only one marked as a
     problem when the node is answered wrongly. Reuse concept IDs found by `concepts search`; a different definition
     under an existing ID is an error (fix it with `concepts add --update`).
3. **Ask 1 to 3 check questions** on the lowest unverified node whose prerequisites are met (`show --summary` lists it
   under `ready`). Register them first, then send them and stop and wait. Each question must be answerable from its own
   text (object, numbers, what is asked) and should test a causal step people get backwards, not a recitable definition.
   Ask after substantial explanations, not after every message.
   - Beyond the forward example, cover at least one of: a counter-premise variant (change one condition: does the
     conclusion survive?), a paired contrast that checks both sides (vanishing against exploding gradients, a boundary
     with and without position t; one side alone does not verify the node), or formula to shape (pick the curve or the
     limiting case). For a rearranged formula, write the matrix shapes first.
   - The user says "skip" on an unverified node: offer one ten-second, single-step question first. If they decline
     again, record it as `self_report` / `understood` (weak evidence, never a correct answer) and say in one line that
     the node is not independently verified.

<!-- example:ask -->
```bash
python3 {{STATE_TOOL}} ask ml-attention r-001 <<'JSON'
[{"node": "weights", "prompt": "Scores are [2, 0, 0] for three positions. Compute the softmax weights to two decimals, and say what changes if every score is increased by 5."}]
JSON
```

4. **Record what the user showed** with `observe`, one call per user message, a fresh event ID each time. You describe
   the performance; the program derives the status. Never write a status yourself and do not use `record`.

<!-- example:observe -->
```bash
python3 {{STATE_TOOL}} observe ml-attention m-001 <<'JSON'
[{"node": "weights", "round": "r-001", "kind": "apply", "outcome": "correct", "assistance": "none",
  "evidence": "Computed [0.79, 0.11, 0.11] and said a constant shift cancels in the ratio."}]
JSON
```

| What the user did | `kind` | `outcome` | `assistance` |
| --- | --- | --- | --- |
| Explained the reason in their own words, correctly | `explain` | `correct` | `none` |
| Worked a concrete example correctly | `apply` | `correct` | `none` |
| Used it correctly in a new situation | `transfer` | `correct` | `none` |
| Right only after your hint, or by repeating your sentence | `explain` / `apply` | `correct` | `hinted` / `shown` |
| Right idea, a step wrong or missing | `explain` / `apply` | `partial` | `none` |
| Wrong | `explain` / `apply` | `incorrect` | `none` |
| "Got it" / "懂了" with nothing to show | `self_report` | `understood` | (omit) |
| "I don't get X" | `self_report` | `unclear` | (omit) |
| Merely asked about it | `mention` | (omit) | (omit) |

   Only an independent correct answer makes a node `verified`; "got it" or an echo of your own words never does. Be
   strict, because an inflated state makes the next brief skip an explanation the user needed. Mark weak spots honestly
   with `partial` / `incorrect`: that is what makes the concept `展开` next time, and `evidence` is shown back there, so
   write one sentence (what was right, where it broke). Answering a check question: include `"round": "<round id>"`.

Etiquette: stored text is plain text in a local SQLite file, so summarise and never store secrets. If a command fails,
read the error (it says what to fix), correct the payload once and retry; if it still fails, tell the user in one line
and carry on. Bookkeeping must never block an answer.
