"""Per-node mastery: derive a node's current status from dialogue evidence and elapsed time.

Evidence arrives as a time-ordered list of assessment events (written by `learning_state.py observe`).
Each event already carries a status computed by `observation_status`; `estimate_mastery` folds the
events into one current status plus the memory-model details behind it (stability, retrievability,
review due date).

The forgetting curve borrows the FSRS-6 shape (https://github.com/open-spaced-repetition). The constants
are fixed, not trained, and the stability updates below are local rules for dialogue evidence, not FSRS's
trained update formulas. Evidence strength decides the starting stability: an independent explanation
holds for 7 days, an independent application for 10, an independent transfer to a new situation for 14.
"""

from datetime import datetime, timedelta, timezone


EVIDENCE_STATUSES = ("verified", "self_reported", "partial", "unclear", "unknown")
OBSERVATION_OUTCOMES = {
    "mention": (None,),
    "self_report": ("understood", "unclear"),
    "explain": ("correct", "partial", "incorrect"),
    "apply": ("correct", "partial", "incorrect"),
    "transfer": ("correct", "partial", "incorrect"),
}
INITIAL_STABILITY_DAYS = {"legacy": 7.0, "explain": 7.0, "apply": 10.0, "transfer": 14.0}
MAX_STABILITY_DAYS = 180
TARGET_RETRIEVABILITY = 0.90
# FSRS-6 forgetting curve R(t) = (1 + FACTOR * t / S) ** -DECAY, with the decay constant (w20) fixed at
# its published default. FACTOR is chosen so that R(S) = TARGET_RETRIEVABILITY: after one stability
# interval the memory is predicted to be at 90 %.
DECAY = 0.1542
FACTOR = TARGET_RETRIEVABILITY ** (-1 / DECAY) - 1

# Human-readable reason per derived state. These strings are part of the `show` output
# (mastery.reason_text) and are written in Chinese like the rest of the brief payload.
REASONS = {
    "no_evidence": "还没有这个节点的作答证据。",
    "mention_only": "曾主动提及，等待具体解释或应用。",
    "self_reported": "已自报理解，等待独立作答。",
    "assisted": "在提示或示范后答对，等待独立作答。",
    "partial": "最近一次有效作答仍有部分步骤需要确认。",
    "unclear": "最近一次有明确卡点或错误。",
    "legacy": "沿用此前的验证记录。",
    "explain": "已独立解释这个概念。",
    "apply": "已独立把概念用于具体问题。",
    "transfer": "已独立把概念用于新情境。",
    "review_due": "已有验证记录，已到建议复查时间。",
}


def observation_status(observation):
    """Translate one observation to an evidence status, before time is considered.

    Only an independent correct answer (assistance == "none") reaches `verified`. A correct answer after
    a hint or a worked example, or a bare "I understood", is only `self_reported`.
    """
    kind, outcome = observation["kind"], observation["outcome"]
    if kind == "self_report":
        return "self_reported" if outcome == "understood" else "unclear"
    if outcome == "incorrect":
        return "unclear"
    if outcome == "partial":
        return "partial"
    if outcome == "correct" and observation["assistance"] == "none":
        return "verified"
    if outcome == "correct":
        return "self_reported"
    return "unknown"


def estimate_mastery(events, now):
    """Return the derived state and evidence for one node, given its events in order.

    The latest diagnostic event (verified / partial / unclear) decides the status; weaker evidence
    (self-report, assisted answers, mentions) only applies when no diagnostic event exists. A verified
    node whose review date has passed becomes `review_due`.
    """
    diagnostic = None
    weak_evidence = None
    last_mention = None
    last_spontaneous_at = None
    last_verified_at = None
    anchor = None
    stability = None
    strongest_initial = 0.0
    spontaneous_mentions = 0
    independent_attempts = 0
    independent_successes = 0
    transfer_successes = 0
    difficulty = None
    misses = 0.0
    diagnostic_reason = "no_evidence"
    weak_reason = "no_evidence"

    for event in events:
        observation = event["observation"] or {}
        kind = observation.get("kind", "legacy")
        status = event["status"]
        when = datetime.fromisoformat(event["assessed_at"]).astimezone(timezone.utc)
        if observation.get("source") == "spontaneous":
            spontaneous_mentions += 1
            last_spontaneous_at = when

        if kind == "mention":
            last_mention = event
            continue
        if observation.get("assistance") == "none":
            independent_attempts += 1
            misses += {"unclear": 1, "partial": .5}.get(status, 0)
            difficulty = 1 + 9 * (1 + misses) / (2 + independent_attempts)
            if status == "verified":
                independent_successes += 1
                transfer_successes += kind == "transfer"

        if status == "verified":
            diagnostic = event
            diagnostic_reason = kind
            last_verified_at = when
            initial = INITIAL_STABILITY_DAYS[kind]
            if anchor is None:
                anchor, stability, strongest_initial = when, initial, initial
                continue

            # A repeat success only lengthens the interval when it comes at least a day after the
            # anchor (spaced practice); a same-day repeat can only upgrade to a stronger kind of evidence.
            days = (when - anchor).total_seconds() / 86400
            if days >= 1:
                spacing = min(days / stability, 1)
                gain = 1 + spacing * (11 - (difficulty or 5.5)) / 10
                anchor, stability = when, min(MAX_STABILITY_DAYS, max(initial, stability * gain))
                strongest_initial = max(strongest_initial, initial)
            elif initial > strongest_initial:
                anchor, stability, strongest_initial = when, max(stability, initial), initial
        elif status in ("partial", "unclear"):
            diagnostic = event
            diagnostic_reason = status
            anchor = stability = None
        elif status == "self_reported":
            weak_evidence = event
            weak_reason = "assisted" if observation.get("outcome") == "correct" else "self_reported"
        elif not weak_evidence and event["evidence"]:
            weak_evidence = event

    evidence = diagnostic or weak_evidence or last_mention
    status = evidence["status"] if evidence else "unknown"
    reason = diagnostic_reason if diagnostic else weak_reason
    if reason == "no_evidence" and last_mention and not (diagnostic or weak_evidence):
        reason = "mention_only"

    due_at = retrievability = None
    if anchor is not None:
        elapsed = max(0, (now - anchor).total_seconds() / 86400)
        retrievability = (1 + FACTOR * elapsed / stability) ** (-DECAY)
        due_at = anchor + timedelta(days=stability)
        if now >= due_at:
            status, reason = "review_due", "review_due"

    return {
        "status": status,
        "evidence": evidence["evidence"] if evidence else None,
        "next_check": evidence["next_check"] if evidence else None,
        "assessed_at": evidence["assessed_at"] if evidence else None,
        "mastery": {
            "reason": reason,
            "reason_text": REASONS[reason],
            "spontaneous_mentions": spontaneous_mentions,
            "last_spontaneous_at": last_spontaneous_at.isoformat() if last_spontaneous_at else None,
            "independent_attempts": independent_attempts,
            "independent_successes": independent_successes,
            "transfer_successes": transfer_successes,
            "last_verified_at": last_verified_at.isoformat() if last_verified_at else None,
            "memory_anchor_at": anchor.isoformat() if anchor else None,
            "difficulty": round(difficulty, 2) if difficulty is not None else None,
            "stability_days": round(stability, 3) if stability is not None else None,
            "retrievability": round(retrievability, 4) if retrievability is not None else None,
            "review_due_at": due_at.isoformat() if due_at else None,
        },
    }
