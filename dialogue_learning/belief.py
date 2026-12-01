"""Explanation tiers per concept: attribute node-level evidence to concepts, then say 当已知 / 一句带过 / 展开.

This is the deliberately narrow first version. It makes no probability estimate and needs no calibration:
it reuses the node states computed by `learning_mastery.estimate_mastery` (deterministic rules over
observed behaviour) and answers one question per concept: how much should be explained here?

How evidence reaches a concept:

- Node answered correctly and independently (verified): recorded on *all* concepts of the node.
  Getting the step right used every concept in it.
- Node answered partially, wrongly, or the user said they did not understand: recorded on the node's
  *primary* concept only (largest weight). A mistake usually hangs on one concept, not on all of them.
- User only claimed to understand, answered correctly after a hint or worked example (self_reported),
  or an old verification has reached its review date (review_due): all concepts, as weak evidence.
- Only mentioned: not counted.
- User feedback on a brief (concept_evidence, kind = feedback): `unclear` means "you assumed I knew it
  and I did not" (negative); `verbose` means "I already knew this" (weak evidence).

Tier of one concept, judged by the most recent evidence:

- the latest negative evidence is not older than any other evidence  -> 展开 (expand)
- otherwise, independent verification inside its review interval      -> 当已知 (assume known)
- otherwise (weak evidence only, expired verification, or nothing)    -> 一句带过 (one-sentence gloss)

Evidence belongs to the concept, not to the graph: when the source node leaves the current graph its
historical evidence still counts.
"""

from datetime import datetime

from learning_mastery import estimate_mastery

from . import concepts as concept_layer
from .schema import has_extension
from .state import evidence_by_node

KNOWN, PASS, EXPAND = "当已知", "一句带过", "展开"
TIERS = (KNOWN, PASS, EXPAND)
STRONG, WEAK, NEGATIVE = "strong", "weak", "negative"
NO_RECORD = "还没有作答记录"

# Tie-break between evidence sources when two items carry the same second-resolution timestamp.
# `seq` values come from different tables (assessments vs concept_evidence) and cannot be compared, so
# the source ranks first: feedback answers a brief that was built from the assessments, so on a tie it
# counts as the later event.
ASSESSMENT, FEEDBACK = 0, 1


def clip(text, limit):
    """Keep an evidence summary short, cutting at punctuation."""
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip("，,、；;：: ") + "…"


def local_day(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%m-%d")


def concept_evidence(db, now):
    """{concept: {strength: {"at", "seq", "order", "how", "detail"}}}; the latest item per concept and strength.

    Items are ordered by (time, source rank, seq): by timestamp first, then assessment before feedback,
    then write order within the same source.
    """
    histories = evidence_by_node(db, now, include_retired=True)
    current, retired = concept_layer.node_concepts(db), concept_layer.node_concepts(db, retired=True)
    latest = {}

    def note(cid, strength, at, rank, seq, how, detail=None):
        order = (at, rank, seq)
        kinds = latest.setdefault(cid, {})
        if strength not in kinds or order >= kinds[strength]["order"]:
            kinds[strength] = {"at": at, "seq": seq, "order": order, "how": how, "detail": detail}

    for key, pairs in {**retired, **current}.items():
        events = histories.get(key)
        if not events:
            continue
        state = estimate_mastery(events, now)
        status, at = state["status"], state["assessed_at"]
        event = next(e for e in reversed(events) if e["assessed_at"] == at)
        observation = event["observation"] or {}
        if status == "verified":
            strength, how = STRONG, "独立答对"
        elif status == "review_due":
            strength, how = WEAK, "以前独立答对，已到复查时间"
        elif status == "self_reported":
            strength = WEAK
            how = "自报懂了" if observation.get("kind") == "self_report" else "有提示才答对"
        elif status in ("partial", "unclear"):
            strength = NEGATIVE
            if observation.get("kind") == "self_report":
                how = "用户说过不懂"
            else:
                how = {"partial": "上次部分对", "incorrect": "上次答错"}.get(observation.get("outcome"), "上次没答对")
        else:
            continue
        # Doing the step right used every concept; a mistake usually hangs on one: primary concept only.
        targets = pairs if strength != NEGATIVE else pairs[:1]
        for cid, _ in targets:
            note(cid, strength, at, ASSESSMENT, event["seq"], how,
                 event["evidence"] if strength == NEGATIVE else None)

    if has_extension(db):
        for cid, outcome, at, seq, detail in db.execute(
                "SELECT concept, outcome, created_at, seq, detail FROM concept_evidence WHERE kind = 'feedback'"):
            unclear = outcome == "unclear"
            note(cid, NEGATIVE if unclear else WEAK, at, FEEDBACK, seq,
                 "用户回过「不懂」" if unclear else "用户说过「这个我知道」", detail)
    return latest


def tier_of(evidence):
    """Judge by the most recent evidence: negative that nothing has superseded -> expand; verified -> known; else gloss."""
    negative = evidence.get(NEGATIVE)
    later = [item for key, item in evidence.items()
             if key != NEGATIVE and item["order"] > negative["order"]] if negative else []
    if negative and not later:
        return EXPAND
    return KNOWN if STRONG in evidence else PASS


def reason_of(tier, evidence):
    if tier == EXPAND:
        item = evidence[NEGATIVE]
        return f"{item['how']}：{clip(item['detail'], 40)}" if item["detail"] else item["how"]
    if tier == KNOWN:
        return f"{local_day(evidence[STRONG]['at'])} {evidence[STRONG]['how']}"
    weak = evidence.get(WEAK)
    return weak["how"] if weak else NO_RECORD


def tiers(db, now, concept_ids=None):
    """{concept: {"tier": tier, "reason": basis}}.

    With `concept_ids`, only those concepts are returned and ones without evidence are listed as
    一句带过; without it, every concept that has evidence is returned.
    """
    wanted = None if concept_ids is None else set(concept_ids)
    result = {}
    for cid, evidence in concept_evidence(db, now).items():
        if wanted is None or cid in wanted:
            tier = tier_of(evidence)
            result[cid] = {"tier": tier, "reason": reason_of(tier, evidence)}
    for cid in (wanted or ()) - result.keys():
        result[cid] = {"tier": PASS, "reason": NO_RECORD}
    return result
