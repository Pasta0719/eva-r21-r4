"""Keep learning proposals flowing instead of piling up.

Material supply was not the stall: proposals duplicated the same
dataset across sessions, already-covered tasks travelled all the way
to evaluation, and sessions whose material had arrived did not treat
``learn`` as the default next action.  These helpers bundle duplicates,
return already-covered proposals at proposal time, and describe the
learn-default.  Steering only: what to learn stays EVA's decision,
daily thinking is not stopped, and adoption still requires the
independent evaluation.
"""
from __future__ import annotations

# Sessions resumed per scan when evaluation material has arrived.
# One-per-scan left dozens of ready sessions waiting behind each other;
# the cap keeps a single scan bounded.
MAX_RESUMES_PER_SCAN = 12

_ACTIVE_STATES = ("waiting", "ready", "paused", "switched")


def proposal_shape(task):
    """The shape two proposals must share to count as the same proposal."""
    task = task or {}
    return (str(task.get("dataset") or "").strip(),
            str(task.get("input_type") or "").strip(),
            str(task.get("output_type") or "").strip())


def duplicate_proposal(store, row, task, kind):
    """Another active session already carrying this proposal shape.

    Returns {"session": id, "count": n} or None.  Bundling here stops
    the same dataset being ordered again and again while the first
    proposal is still in flight.
    """
    shape = proposal_shape(task)
    if not shape[0]:
        return None
    found = []
    for state in _ACTIVE_STATES:
        for _key, other in store.rows("operational", 200, kind=kind, state=state):
            if other.get("id") == row.get("id"):
                continue
            prep = other.get("learning_preparation")
            if not prep or proposal_shape(prep) != shape:
                continue
            if any(e.get("kind") == "skill_result"
                   for e in other.get("journal") or []):
                continue
            found.append(other.get("id"))
    if not found:
        return None
    return {"session": found[0], "count": len(found)}


def already_covered(store, task):
    """An inherited skill already covering this proposal shape.

    Same dataset and same input/output types as an adopted skill means
    evaluation would only report "already able".  A different shape on
    the same dataset is not covered: it may be cumulative growth.
    """
    shape = proposal_shape(task)
    if not shape[0]:
        return None
    try:
        skill_ids = store.genome().get("inherited_skill_ids") or []
    except Exception:
        return None
    for skill_id in skill_ids:
        skill = store.get("skills", skill_id, {}) or {}
        if (str(skill.get("task") or "").strip(),
                str(skill.get("input_type") or "").strip(),
                str(skill.get("output_type") or "").strip()) == shape:
            return {"skill_id": skill_id,
                    "description": skill.get("description") or shape[0]}
    return None


def learn_ready_packet(choices):
    """Packet marker: material arrived, learn is the default next action."""
    if not choices:
        return None
    return {"default_next_action": "learn",
            "datasets": sorted(str(c) for c in choices)[:8]}


def learn_ready_guide(packet_value):
    if not packet_value or packet_value.get("default_next_action") != "learn":
        return ""
    return ("学習材料が届いている。既定の次行動はlearn（届いた材料で学ぶ）。"
            "別の行動を選ぶ場合は、なぜ今学ぶよりそれが先かを一文で記すこと。"
            "命令ではなく、何を学ぶかは自分で決める。日常の思考や対話を"
            "止めるものではない。学んで採用されればできることが増える。")
