#!/usr/bin/env python3
"""Walk through the whole weak-spot cycle on an empty database in about a second.

    python3 examples/quickstart.py            # runs in a temp folder and deletes it afterwards
    python3 examples/quickstart.py --keep     # keep the temp database so you can poke at it

Nothing outside a temporary folder is touched: every command gets an explicit --db path inside it and a
throw-away HOME, so your real learning state (~/.local/share/dialogue-learning) is never read or written.

What it shows, with the exact commands an AI agent runs for you when it follows rules/learning-loop.md:

  1. empty database -> the AI builds a topic graph with inline concepts and node mappings   (graph)
  2. it asks two check questions; the user answers one well and one only half well          (ask, observe)
  3. a new message names both concepts: the one the user showed is 当已知, the weak one 展开   (brief)
  4. the user replies "A 不懂" -> one command flips that concept to 展开 for the next brief   (feedback)
  5. the counters that make the effect measurable                                           (measure)

The script checks its own results and exits non-zero if the engine ever stops behaving like this.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dialogue_learning.doctor import require  # noqa: E402  (standard library only)

TOOL = ROOT / "learning_state.py"
CONCEPTS = json.loads((ROOT / "examples" / "demo_concepts.json").read_text(encoding="utf-8"))

TOPIC = "ml-transformer-block"
MESSAGE = "skip connection 和 softmax 在 transformer 里怎么配合"
GRAPH = {
    "title": "How a transformer block combines attention and a residual connection",
    "goal": "transformer-block",
    "new_concepts": CONCEPTS,
    "nodes": [
        {"id": "score-with-dot-product", "label": "A query and a key are scored with a dot product",
         "requires": [], "concepts": ["dot-product"]},
        {"id": "weights-with-softmax", "label": "Softmax turns the scores into weights that sum to 1",
         "requires": [], "concepts": ["softmax-normalize"]},
        {"id": "mix-values", "label": "The output is the weighted sum of the value vectors",
         "requires": ["score-with-dot-product", "weights-with-softmax"],
         "concepts": [{"id": "self-attention", "weight": 0.7}, {"id": "softmax-normalize", "weight": 0.3}]},
        {"id": "add-back-input", "label": "A residual connection adds the sublayer input back to its output",
         "requires": [], "concepts": ["residual-connection"]},
        {"id": "transformer-block", "label": "A block applies attention, then adds the input back",
         "requires": ["mix-values", "add-back-input"],
         "concepts": [{"id": "residual-connection", "weight": 0.6}, {"id": "self-attention", "weight": 0.4}]},
    ],
}
QUESTIONS = [
    {"node": "weights-with-softmax",
     "prompt": "Scores are [2, 0, 0] for three positions. Compute the softmax weights to two decimals, "
               "and say what changes if every score is increased by 5."},
    {"node": "add-back-input",
     "prompt": "A sublayer outputs F(x) = [0.1, -0.2] for the input x = [1, 2]. What does the block output "
               "with a residual connection, and why does the residual path help gradients reach early layers?"},
]
ANSWERS = [
    {"node": "weights-with-softmax", "round": "r-demo-01", "kind": "apply", "outcome": "correct", "assistance": "none",
     "evidence": "Computed [0.79, 0.11, 0.11] and said a constant shift cancels in the ratio."},
    {"node": "add-back-input", "round": "r-demo-01", "kind": "apply", "outcome": "partial", "assistance": "none",
     "evidence": "Got x + F(x) = [1.1, 1.8] but could not say why gradients flow better."},
]


class Demo:
    def __init__(self, folder):
        self.db = Path(folder) / "state.sqlite3"
        home = Path(folder) / "home"
        home.mkdir()
        # A throw-away HOME and an explicit --db: the real state directory cannot be reached from here.
        self.env = dict(os.environ, HOME=str(home), DIALOGUE_LEARNING_DB=str(self.db), PYTHONDONTWRITEBYTECODE="1")

    def run(self, *args, payload=None, note=""):
        shown = " ".join(a if " " not in a else f'"{a}"' for a in args)
        print(f"  $ learning_state.py {shown}{'   # ' + note if note else ''}")
        result = subprocess.run([sys.executable, str(TOOL), "--db", str(self.db), *args],
                                input=None if payload is None else json.dumps(payload, ensure_ascii=False),
                                capture_output=True, text=True, env=self.env, timeout=60)
        if result.returncode != 0:
            sys.exit(f"quickstart: command failed ({result.returncode}): {result.stderr.strip()}")
        return json.loads(result.stdout) if result.stdout.strip() else None


def check(condition, message):
    if not condition:
        sys.exit(f"quickstart self-check failed: {message}")


def indent(text, prefix="    | "):
    return "\n".join(prefix + line for line in text.splitlines())


def tiers_of(record):
    return {item["concept"]: item["tier"] for item in record["items"]}


def main():
    parser = argparse.ArgumentParser(description="Zero-side-effect walkthrough of the learning-state loop")
    parser.add_argument("--keep", action="store_true", help="keep the temporary database and print its path")
    args = parser.parse_args()
    require()   # a Python without sqlite3, or with an old SQLite, gets the fix instead of a failure halfway through
    folder = tempfile.mkdtemp(prefix="dialogue-learning-quickstart-")
    try:
        demo = Demo(folder)
        print(f"Temporary database (empty, deleted when this script ends): {demo.db}\n")

        print("[1/5] An AI explained attention and residual connections for the first time and built the topic graph.")
        graph = demo.run("graph", TOPIC, "--revision", "0", payload=GRAPH,
                         note="5 nodes, 10 concepts, each node mapped to the concepts it exercises")
        check(graph["unmapped_nodes"] == [] and len(graph["concepts_added"]) == len(CONCEPTS), "graph registration")
        print(f"    -> {graph['total']} nodes, {len(graph['concepts_added'])} concepts registered, "
              f"{len(graph['unmapped_nodes'])} unmapped nodes")
        summary = demo.run("show", TOPIC, "--summary", note="which nodes can be checked right now?")
        print(f"    -> ready to check: {', '.join(summary['ready'])}\n")

        print("[2/5] It asks two check questions; the user answers the first well and the second only half well.")
        demo.run("ask", TOPIC, "r-demo-01", payload=QUESTIONS, note="registered before the questions are sent")
        observed = demo.run("observe", TOPIC, "m-demo-01", payload=ANSWERS,
                            note="the AI describes what the user showed; the program derives the status")
        check(observed["counts"]["verified"] == 1 and observed["counts"]["partial"] == 1, "observe statuses")
        print("    -> weights-with-softmax: independent correct answer          -> verified")
        print("    -> add-back-input:       right arithmetic, no causal reason  -> partial   (the weak spot)\n")

        print(f'[3/5] Next message from the user: "{MESSAGE}"')
        # --recent-hours 0 hides the "topic continuation" block so the output focuses on the concept tiers.
        # --log records the brief as the hook does; without it the command would only be a preview.
        record = demo.run("brief", "--prompt", MESSAGE, "--recent-hours", "0", "--json", "--log",
                          note="what the hook injects before the model writes")
        print(indent(record["text"]))
        check(tiers_of(record) == {"residual-connection": "展开", "softmax-normalize": "当已知"}, "first brief tiers")
        letters = {item["concept"]: item["letter"] for item in record["items"]}
        check(letters["softmax-normalize"] == "A", "softmax should carry the letter A")
        print("    How the AI reads it:")
        print("      A 当已知  softmax: shown independently -> assume it, do not re-explain it")
        print("      展开      residual connection: last answer was partial -> explain from first principles")
        print("      and end the reply with:  本轮当作已知：A Softmax …。哪个不懂回字母。\n")

        print('[4/5] The user replies "A 不懂": softmax was assumed, but did not land.')
        feedback = demo.run("feedback", "A", "--outcome", "unclear", "--note", "A 不懂",
                            note="letter A is resolved through the briefs log")
        check(feedback["feedback"][0]["concept"] == "softmax-normalize", "letter A resolves to softmax")
        print(f"    -> softmax-normalize is now: {feedback['feedback'][0]['tier']}"
              f"  ({feedback['feedback'][0]['reason']})")
        record = demo.run("brief", "--prompt", MESSAGE, "--recent-hours", "0", "--json", "--log",
                          note="same message, next turn")
        print(indent(record["text"]))
        check(tiers_of(record) == {"residual-connection": "展开", "softmax-normalize": "展开"}, "tiers after feedback")
        print("    Both concepts are 展开 now: one flip, no retraining, effective on the very next message.\n")

        print("[5/5] The counters that make the effect measurable.")
        stats = demo.run("measure")["briefs"]
        print(f"    briefs injected: {stats['total']}, with a concept hit: {stats['with_concept_hits']}, "
              f"concepts treated as known: {stats['treated_as_known']}, feedback: {stats['feedback']}")
        print("    (one conversation is not a statistic; over many turns, missed_explanations_per_100_known is the\n"
              "     number to watch: how often 'known' turned out to be wrong.)")
        check(stats["total"] == 2 and stats["feedback"]["unclear"] == 1, "measure counters")

        print("\nSelf-check passed. Next: install the hook and the rules into a workspace, see README.md:")
        print("    python3 scripts/hook.py install ~/path/to/workspace --with-rules          # Claude Code")
        print("    python3 scripts/antigravity_hook.py install ~/path/to/workspace           # Antigravity")
        if args.keep:
            print(f"\nKept: {demo.db}\n  python3 learning_state.py --db {demo.db} show {TOPIC}")
            return 0
    finally:
        if not args.keep:
            shutil.rmtree(folder, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
