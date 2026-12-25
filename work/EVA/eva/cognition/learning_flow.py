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

import re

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
            "複合課題を提案すること。既存スキル1つで解ける単体課題は、"
            "learning_task.single_reasonに、提示された複合候補では"
            "解けないことを説明した場合だけ受理される。材料不足は"
            "その上で書いてよいが、材料不足だけでは通らない。"
            "前に書いた理由と同じ・似た理由も通らない。"
            "理由が書かれていない単体提案は受理されない。"
            "複合では解けないことを説明すれば単体も通る。単体をやるごとに"
            "複合の勧めは強くなり、必要な理由も具体的になる。"
            "命令ではなく既定であり、何を学ぶかは自分で決める。"
            "日常の思考や対話を止めるものではない。")


def _first_candidate(packet_value):
    """First composite candidate from a list, packet dict, or draft."""
    if isinstance(packet_value, dict):
        if packet_value.get("skills"):
            return packet_value
        for key in ("composite_candidates", "candidates"):
            value = packet_value.get(key)
            if isinstance(value, list) and value:
                return value[0]
        draft = packet_value.get("composite_draft")
        if isinstance(draft, dict):
            return draft.get("composite_candidate") or draft
        return None
    if isinstance(packet_value, list) and packet_value:
        return packet_value[0]
    return None


def composite_draft(packet_value, intent=""):
    """Editable composite-task draft, as easy to send as the single draft.

    Form only: the two existing skills, their chain shape, and the
    declaration wording that makes the proposal recognisable as
    composite.  Dataset and what the combined task should achieve
    stay EVA's decision -- the intent text, when present, is EVA's
    own stated gap, and every field may be edited before sending.
    Nothing is submitted by showing it.
    """
    candidate = _first_candidate(packet_value)
    if not candidate or not candidate.get("skills"):
        return None
    first, second = (list(candidate["skills"]) + ["", ""])[:2]
    intent = " ".join(str(intent or "").split())
    operation = (f"既存スキル「{first}」の後に「{second}」を組み合わせ、"
                 "前段の出力を後段の入力にして課題を解く")
    criterion = (f"複合課題:「{first}」と「{second}」の組み合わせで、"
                 + (intent[:80] if intent else "不足を解消できるか")
                 + "を判定する")
    return {
        "learning_task": {
            "dataset": intent[:64],
            "operation": operation[:160],
            "criterion": criterion[:160],
            "input_type": candidate.get("input_type") or "texts",
            "output_type": candidate.get("output_type") or "text",
            "collection": "独立評価側の供給を待つ",
            "method": "",
            "single_reason": "",
        },
        "composite_candidate": candidate,
        "note": ("複合課題の下書き。prepare_learningを選ぶならこの"
                 "learning_taskをそのまま使っても、直して送ってもよい。"
                 "datasetと課題の中身はEVAの判断で、受理可否は"
                 "独立評価側が決める。単体を選ぶ場合はsingle_reasonに"
                 "複合では解けないことを説明する。"),
    }


def composite_writing_guide(packet_value):
    """How to write a composite task, shown where the task is written.

    The select stage only picks an action name; the task itself is
    written at complete (or in the full contract), so the candidate,
    the adapter meanings, and a filled example must be visible
    there, not only at selection time.
    """
    candidate = _first_candidate(packet_value)
    if not candidate:
        # Candidates exist but their detail was packed away: still
        # state the writing form so the choice stays choosable.
        if not packet_value:
            return ""
        candidate = {}
    skills = candidate.get("skills") or []
    shape = candidate.get("shape") or ""
    lines = ["複合課題の書き方（課題を書く段階でも有効）:"]
    if skills:
        lines.append("候補1件:「" + "」の後に「".join(skills) + "」"
                     + (f"（形 {shape}）" if shape else "") + "。")
    lines.append(
        "splitはtextをtextsに分ける変換、first_textはtextsの先頭を"
        "textにする変換で、スキル間の型をつなぐ。")
    if skills:
        lines.append(
            "記入例: learning_task.operationに「既存スキル『"
            + skills[0] + "』の後に『" + (skills[1] if len(skills) > 1 else "")
            + "』を組み合わせ、前段の出力を後段の入力にして課題を解く」、"
            "criterionに組み合わせで何を判定するか、input_type="
            + str(candidate.get("input_type") or "texts")
            + "、output_type=" + str(candidate.get("output_type") or "text")
            + "、datasetに自分で選んだ教材名を書く。")
    lines.append(
        "composite_draftがあれば、そのlearning_taskを確認・修正して"
        "そのまま送れる（単体のlearning_draftと同じ書きやすさ）。"
        "recent_outcomesに返却記録があれば、そのsummaryが返却理由で、"
        "同じ単体提案を繰り返さず、複合に切り替えるかsingle_reasonに"
        "複合では解けないことを新しく説明すること。命令ではなく既定で、"
        "何を学ぶかは自分で決める。単体も説明できれば通る。")
    return "".join(lines)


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


def single_return_count(store, row, task):
    """How many times this input/output shape was already returned.

    Counts prior ``already_covered_by_inherited_skill`` journal entries
    with the same shape across sessions (this session included once),
    so repeating the same single-skill proposal gets more expensive
    instead of resetting every session.
    """
    shape = (str((task or {}).get("input_type") or "").strip(),
             str((task or {}).get("output_type") or "").strip())
    if not all(shape):
        return 0
    journals = [row.get("journal") or []]
    try:
        for _key, other in store.rows("operational", 200,
                                      kind="cognition_session"):
            if other.get("id") != row.get("id"):
                journals.append(other.get("journal") or [])
    except Exception:
        pass
    count = 0
    for journal in journals:
        for entry in journal:
            if entry.get("status") != "already_covered_by_inherited_skill":
                continue
            entry_shape = entry.get("task_shape") or []
            if tuple(str(v) for v in entry_shape[-2:]) == shape:
                count += 1
    return count


def single_attempt_count(store, row, task):
    """Prior single-skill attempts of this shape, returned or accepted.

    Returned proposals and accepted single proposals (carrying a
    ``single_reason``) both count, across sessions, so every single
    attempt -- not only every return -- makes the composite
    recommendation and the required reason stronger next time.
    """
    shape = (str((task or {}).get("input_type") or "").strip(),
             str((task or {}).get("output_type") or "").strip())
    if not all(shape):
        return 0
    count = single_return_count(store, row, task)
    journals = [row.get("journal") or []]
    try:
        for _key, other in store.rows("operational", 200,
                                      kind="cognition_session"):
            if other.get("id") != row.get("id"):
                journals.append(other.get("journal") or [])
    except Exception:
        pass
    for journal in journals:
        for entry in journal:
            if entry.get("kind") != "learning_preparation":
                continue
            proposed = entry.get("task") or {}
            if not str(proposed.get("single_reason") or "").strip():
                continue
            if (str(proposed.get("input_type") or "").strip(),
                    str(proposed.get("output_type") or "").strip()) == shape:
                count += 1
    return count


def _reason_clauses(reason):
    return [part for part in re.split(r"[。．.!！?？;；、,\n]+", reason)
            if len(part.strip()) >= 4]


# Words that, in a clause about the composite side, say the composite
# route falls short for this task.  Broad shortfall vocabulary, not
# stock sentences: any wording that actually states a shortfall of
# the composite candidate counts, in Japanese or English.
_COMPOSITE_SHORTFALL = (
    "解け", "でき", "届か", "落ち", "失", "保て", "残せ", "表せ",
    "扱え", "判定でき", "区別でき", "不足", "欠け", "ならない",
    "無理", "困難", "限界", "崩れ", "混ざ", "潰れ", "消え",
    "cannot", "can\'t", "unable", "fails", "fail to", "missing",
    "loses", "drops", "cannot preserve",
)
_COMPOSITE_REFERENCE = ("複合", "組み合わせ", "組合せ", "composite",
                        "既存スキル", "既存能力")


def _explains_composite_shortfall(reason, store=None):
    """The reason explains why the presented composite cannot solve it.

    A material-shortage note alone (the stock sentence EVA reused)
    does not pass: some clause must talk about the composite side --
    the word for it, or a presented candidate's skill by name -- and
    state what falls short there.  Material shortage may be written
    on top of that explanation.  When no composite candidate exists
    at all there is nothing to explain against, so this part is
    waived and single is not banned by an impossible requirement.
    """
    references = list(_COMPOSITE_REFERENCE)
    if store is not None:
        candidates = composite_candidates(store, limit=12)
        if not candidates:
            return True
        for candidate in candidates:
            references.extend(candidate["skills"])
            references.append(candidate["shape"])
    for clause in _reason_clauses(reason) or [reason]:
        lowered = clause.lower()
        if (any(ref and ref.lower() in lowered for ref in references)
                and any(mark in lowered
                        for mark in _COMPOSITE_SHORTFALL)):
            return True
    return False


def _normalize_reason(reason):
    return re.sub(r"[\s、。．.!！?？;；,，・:：/／()（）「」『』\[\]]+",
                  "", str(reason or "").lower())


def _reason_similarity(first, second):
    """Character-trigram overlap of two reasons, 0..1."""
    a, b = _normalize_reason(first), _normalize_reason(second)
    if not a or not b:
        return 0.0
    if a == b or a in b or b in a:
        return 1.0
    def grams(text):
        if len(text) < 3:
            return {text}
        return {text[i:i + 3] for i in range(len(text) - 2)}
    ga, gb = grams(a), grams(b)
    return len(ga & gb) / len(ga | gb)


# At or above this overlap a reason counts as the same reason reused,
# even with a few words swapped.  A genuinely new explanation of a
# different shortfall stays well below it.
REASON_REUSE_SIMILARITY = 0.55


def prior_single_reasons(store, row):
    """Reasons of accepted single proposals, across sessions.

    Only accepted proposals count: a returned reason may be revised
    and expanded, but a reason that already bought a single proposal
    cannot buy another one, in the same or a similar wording.
    """
    reasons = []
    journals = [(row or {}).get("journal") or []]
    if store is not None:
        try:
            for _key, other in store.rows("operational", 200,
                                          kind="cognition_session"):
                if other.get("id") != (row or {}).get("id"):
                    journals.append(other.get("journal") or [])
        except Exception:
            pass
    for journal in journals:
        for entry in journal:
            if entry.get("kind") != "learning_preparation":
                continue
            reason = str((entry.get("task") or {}).get(
                "single_reason") or "").strip()
            if reason:
                reasons.append(reason)
    return reasons


def single_reason_check(task, attempt, store=None, row=None):
    """Whether a single-skill proposal carries an acceptable reason.

    The gate is on explaining, not on choosing single: the reason
    must explain why the presented composite candidate cannot solve
    this task (material shortage may be added on top, but alone it
    does not pass), it must not reuse a reason that already bought
    an earlier single proposal in the same or a similar wording,
    and each further single attempt requires a more specific reason
    (more substance, more distinct points).  With such a reason the
    single proposal passes; without one it is not accepted, so the
    choice is explain-or-switch-to-composite.
    """
    task = task or {}
    reason = " ".join(str(task.get("single_reason") or "").split())
    if not reason:
        return False
    # Restating the task itself is not a reason for staying single.
    for field in ("operation", "criterion", "dataset"):
        other = " ".join(str(task.get(field) or "").split())
        if other and (reason == other or reason in other):
            return False
    if not _explains_composite_shortfall(reason, store):
        return False
    for prior in prior_single_reasons(store, row):
        if _reason_similarity(reason, prior) >= REASON_REUSE_SIMILARITY:
            return False
    clauses = _reason_clauses(reason)
    if attempt >= 4:
        return len(reason) >= 60 and len(clauses) >= 3
    if attempt >= 2:
        return len(reason) >= 30 and len(clauses) >= 2
    return len(reason) >= 8


def composite_recommendation(store, attempt):
    """Escalating composite recommendation shown on each single attempt."""
    candidates = composite_candidates(store, limit=12)
    candidate = (candidates[(attempt - 1) % len(candidates)]
                 if candidates else None)
    if attempt >= 4:
        strength = ("複合課題を強く勧める。単体を続けるほど、"
                    "組み合わせでしか得られない能力が先送りになる。")
    elif attempt >= 2:
        strength = "複合課題を勧める。単体より組み合わせの方が新しい能力になる。"
    else:
        strength = "複合課題も候補である。"
    detail = strength
    if candidate:
        detail += ("複合候補を1つ示す:「" + "」の後に「".join(
            candidate["skills"]) + "」を使う課題（" + candidate["shape"] +
            "）。")
    return {"detail": detail, "composite_candidate": candidate}


def single_return_feedback(store, row, task, covered):
    """Return message for a single proposal without a written reason.

    Shows one concrete composite candidate, states the two choices
    (write the reason in ``learning_task.single_reason`` and the
    single proposal passes, or switch to composite), and escalates
    both the recommendation and the required reason with every
    single attempt.  Single itself is not banned: what to learn
    stays EVA's decision and daily thinking is not stopped.
    """
    attempt = single_attempt_count(store, row, task) + 1
    recommendation = composite_recommendation(store, attempt)
    detail = ("この課題は既存能力「" + str(covered["description"]) +
              "」で既にできる単体課題である。"
              "理由が書かれていない単体提案は受理しない。"
              "learning_task.single_reasonに、提示された複合候補では"
              "解けないことを説明すること。材料不足はその上で書いて"
              "よいが、材料不足だけでは通らない。前に書いた理由と"
              "同じ・似た理由も通らないので、この複合候補とこの課題に"
              "即して新しく書くこと。説明できれば単体も通る。"
              "説明するか、複合課題に切り替えるか、どちらかを選ぶこと。")
    detail += recommendation["detail"]
    if attempt >= 4:
        detail += (f"同じ形の単体提案は{attempt}回目である。"
                   "説明は、提示された複合候補では解けない根拠と、"
                   "既存能力との違いと、単体で得られる新しい能力の"
                   "3点を具体的に書くこと。"
                   "説明できないなら複合課題を提案すること。")
    elif attempt >= 2:
        detail += (f"同じ形の単体提案は{attempt}回目である。"
                   "説明は、提示された複合候補では解けない根拠を添えて"
                   "具体的に書くこと。")
    else:
        detail += "説明は一文で書くこと。"
    detail += "命令ではなく、何を学ぶかは自分で決める。"
    # Short summary carried into the next packet (brief() truncates
    # the full detail away): why it was returned and the two ways
    # through, so EVA can actually read the reason next turn.
    summary = (f"単体提案{attempt}回目を返却: 既存能力「"
               + str(covered["description"]) + "」で既にできる形。"
               "複合課題に切り替えるか、learning_task.single_reasonに"
               "提示された複合候補では解けないことを新しく説明すること"
               "（材料不足だけ・同じ理由の使い回しは通らない）。"
               + recommendation["detail"])
    return {"detail": detail, "summary": summary[:320],
            "repeat_count": attempt,
            "composite_candidate": recommendation["composite_candidate"]}
