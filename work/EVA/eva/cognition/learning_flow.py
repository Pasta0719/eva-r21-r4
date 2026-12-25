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


def inherited_skills(store):
    """Adopted skills EVA can use as parts, in inheritance order."""
    try:
        skill_ids = store.genome().get("inherited_skill_ids") or []
    except Exception:
        return []
    skills = []
    for skill_id in skill_ids:
        skill = store.get("skills", skill_id, {}) or {}
        if skill.get("input_type") and skill.get("output_type"):
            skills.append({"skill_id": skill_id,
                           "description": skill.get("description")
                           or skill.get("task") or skill_id,
                           "task": skill.get("task") or "",
                           "input_type": skill["input_type"],
                           "output_type": skill["output_type"]})
    return skills


def composite_candidates(store, limit=3):
    """Chainable skill pairs as choosable composite-task candidates.

    Cumulative growth cannot happen on tasks one skill already solves:
    the reuse candidate is never needed.  A composite task -- skill A's
    output feeding skill B -- is the shape where using an existing
    skill is necessary.  Candidates are evidence and shape only; what
    to learn stays EVA's decision and choosing one is never forced.
    """
    # Typed adapters the candidate search itself uses between skills
    # (e.g. split: text -> texts), so a texts->text skill can feed
    # another texts->text skill through split.
    adapters = {("text", "texts"): "split",
                ("texts", "text"): "first_text",
                ("text", "num"): "text_len",
                ("texts", "num"): "list_len"}
    skills = inherited_skills(store)
    candidates = []
    for first in skills:
        for second in skills:
            if first["skill_id"] == second["skill_id"]:
                continue
            adapter = adapters.get(
                (first["output_type"], second["input_type"]))
            if first["output_type"] != second["input_type"] and not adapter:
                continue
            middle = (f" -> {adapter} -> {second['input_type']}"
                      if adapter else "")
            candidates.append({
                "skills": [first["description"], second["description"]],
                "input_type": first["input_type"],
                "output_type": second["output_type"],
                "shape": (f"{first['input_type']} -> {first['output_type']}"
                          f"{middle} -> {second['output_type']}"),
            })
            if len(candidates) >= limit:
                return candidates
    return candidates


def composite_guide(packet_value):
    if not packet_value:
        return ""
    return ("既存スキルを部品として組み合わせた複合課題の候補がある"
            "（composite_candidates）。既定の次行動は、prepare_learningで"
            "複合課題を提案すること。既存スキル1つで解ける課題は"
            "新しい能力にならない。単体課題や別の行動を選ぶ場合は、"
            "なぜ今複合課題よりそれが先かを一文で記すこと。"
            "命令ではなく既定であり、何を学ぶかは自分で決める。"
            "日常の思考や対話を止めるものではない。")


_COMPOSITE_MARKERS = ("既存", "組み合わせ", "組合せ", "複合", "部品",
                      "composite", "reuse")


def single_skill_covered(store, task):
    """A proposal one inherited skill already solves by shape.

    Same input/output types as an adopted skill means the bare skill
    call is a candidate and evaluation would likely only report
    "already able", whatever the dataset.  Returning it at proposal
    time steers EVA to a composite task (existing skill as a part) or
    a shape it cannot do yet.  A proposal that declares it combines
    existing skills is not returned: that is cumulative growth.
    """
    task = task or {}
    input_type = str(task.get("input_type") or "").strip()
    output_type = str(task.get("output_type") or "").strip()
    if not input_type or not output_type:
        return None
    declared = " ".join(str(task.get(field) or "")
                        for field in ("operation", "criterion"))
    skills = inherited_skills(store)
    if any(marker in declared for marker in _COMPOSITE_MARKERS) or any(
            skill["description"] and skill["description"] in declared
            for skill in skills):
        return None
    for skill in skills:
        if (skill["input_type"], skill["output_type"]) == (
                input_type, output_type):
            return {"skill_id": skill["skill_id"],
                    "description": skill["description"]}
    return None
