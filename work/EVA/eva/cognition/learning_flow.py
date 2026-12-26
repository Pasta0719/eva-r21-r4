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
    # Same act form under another dataset name is the same proposal:
    # supply builds the same world for the same acts, so bundling
    # by dataset name alone let identical forms run in parallel.
    form = tuple(proposal_form_acts(task))
    found = []
    for state in _ACTIVE_STATES:
        for _key, other in store.rows("operational", 200, kind=kind, state=state):
            if other.get("id") == row.get("id"):
                continue
            prep = other.get("learning_preparation")
            if not prep:
                continue
            if proposal_shape(prep) != shape and not (
                    form and tuple(proposal_form_acts(prep)) == form):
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


def _form_acts_from_text(text):
    """Document acts a wording states as its form, or [].

    A chain wording (``不足情報の特定→資料間の条件一致・分岐の列挙``,
    optionally followed by a ``[dataset]`` suffix) is that chain; a
    canonical reference id is its family/chain; a wording naming one
    act is that single act.  The dataset name is not part of the
    form: supply builds the same synthetic world for the same acts
    whatever the dataset is called, so changing only the dataset
    name does not make a new task.
    """
    text = str(text or "").strip()
    if not text:
        return []
    try:
        from .criterion_general import (
            DOCUMENT_ACTS, chain_acts, chain_from_wording,
            general_family)
    except Exception:
        return []
    head = text.split(" [", 1)[0].strip()
    for wording in (head, text):
        acts, _error = chain_from_wording(wording)
        if acts:
            return list(acts)
        acts = chain_acts(wording)
        if acts:
            return list(acts)
        family = general_family(wording)
        if family:
            return [family]
    # research/1:texts>texts:compare and experience:missing style ids.
    tail = re.split(r"[:>]", head)[-1].strip()
    if tail in DOCUMENT_ACTS and (":" in head or ">" in head):
        return [tail]
    named = [act for act, (name, _src, _dst) in DOCUMENT_ACTS.items()
             if name == head]
    if named:
        return named
    return []


def skill_form_acts(skill):
    """Acts an inherited skill's own form performs, in order.

    A composite skill adopted as ``A→B`` has form ``[A, B]``; a
    single-act skill has form ``[A]``.  This is the shape a new
    proposal must differ from to be a new capability: proposing the
    same acts again, under another dataset name, is reproduced by
    that skill at evaluation (real machine 2026-12-27: eight of
    nine results after generation 7 were "already able", five of
    them reproduced by the generation-7 skill itself).
    """
    skill = skill or {}
    for field in ("description", "task"):
        acts = _form_acts_from_text(skill.get(field))
        if acts:
            return acts
    # Fall back to a single act named inside the wording.
    try:
        from .criterion_general import DOCUMENT_ACTS
    except Exception:
        return []
    text = " ".join(str(skill.get(field) or "")
                    for field in ("description", "task"))
    for act, (name, _src, _dst) in DOCUMENT_ACTS.items():
        if name in text:
            return [act]
    return []


def form_name(acts):
    """Writable ``A→B`` name of an act form."""
    try:
        from .criterion_general import DOCUMENT_ACTS
        return "→".join(DOCUMENT_ACTS[act][0] for act in acts)
    except Exception:
        return "→".join(str(act) for act in acts)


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
            entry = {"skill_id": skill_id,
                     "description": skill.get("description")
                     or skill.get("task") or skill_id,
                     "task": skill.get("task") or "",
                     "input_type": skill["input_type"],
                     "output_type": skill["output_type"]}
            entry["form_acts"] = skill_form_acts(entry)
            entry["act"] = _skill_act(entry)
            skills.append(entry)
    return skills


def _skill_act(skill):
    """Document act an inherited skill performs, from its wording.

    For a composite skill this is the first act of its form, so a
    chain starting with that skill is written from its first stage.
    """
    form = skill.get("form_acts") or skill_form_acts(skill)
    if form:
        return form[0]
    try:
        from .criterion_general import DOCUMENT_ACTS
    except Exception:
        return None
    text = " ".join(str(skill.get(field) or "")
                    for field in ("description", "task"))
    for act, (name, _src, _dst) in DOCUMENT_ACTS.items():
        if name in text:
            return act
    return None


def _chain_form(first, second):
    """Writable two-step criterion for a skill pair, or (None, why).

    Supply builds two-step document material for ``A→B`` when the
    chain is not degenerate (one act alone does not reproduce it).
    Showing the exact form lets EVA write a composite task that is
    actually supplied as two steps; for a degenerate pair, valid
    second acts for the first skill are named instead.  Form only:
    whether to learn it stays EVA's decision.
    """
    first_act, second_act = _skill_act(first), _skill_act(second)
    if not first_act or not second_act:
        return None, None
    try:
        from .criterion_general import (
            DOCUMENT_ACTS, chain_nondegenerate)
    except Exception:
        return None, None
    if chain_nondegenerate([first_act, second_act]):
        return (f"{DOCUMENT_ACTS[first_act][0]}→"
                f"{DOCUMENT_ACTS[second_act][0]}"), None
    alternatives = [
        f"{DOCUMENT_ACTS[first_act][0]}→{DOCUMENT_ACTS[act][0]}"
        for act in DOCUMENT_ACTS
        if act != first_act
        and chain_nondegenerate([first_act, act])][:3]
    note = ("この組み合わせでは2段材料を供給できない（型が合わないか、"
            "単体で再現できるか、答えが定数になる）。")
    if alternatives:
        note += ("前段の後に付けられる書き方の例: "
                 + "、".join(alternatives) + "。")
    return None, note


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
            # Visible before writing: if one inherited skill already
            # has this pair's overall shape, a proposal that only
            # declares the combination will be returned at proposal
            # time (the supplied material would be a single kind that
            # skill reproduces).  Naming it here lets EVA write a
            # genuinely two-step criterion instead of discovering it
            # after evaluation.
            same_shape = next(
                (skill["description"] for skill in skills
                 if (skill["input_type"], skill["output_type"]) == (
                     first["input_type"], second["output_type"])), None)
            form, form_note = _chain_form(first, second)
            candidate = {
                "skills": [first["description"], second["description"]],
                "skill_ids": [first["skill_id"], second["skill_id"]],
                "acts": [first.get("act"), second.get("act")],
                "input_type": first["input_type"],
                "output_type": second["output_type"],
                "shape": (f"{first['input_type']} -> {first['output_type']}"
                          f"{middle} -> {second['output_type']}"),
                "same_shape_single_skill": same_shape,
            }
            if form:
                # The exact criterion wording supply accepts as a
                # two-step document task for this pair.
                candidate["criterion_form"] = form
            if form_note:
                candidate["criterion_form_note"] = form_note
            candidates.append(candidate)
    # Existing skill x act EVA does not own yet.  Candidates used to
    # be existing x existing only, so every choosable form was a
    # recombination of acts already owned and the genuinely new
    # acts (contradiction, grounded claims, extraction-and-order,
    # ...) were never presented as a writable form -- only named in
    # a fixed guide example.  A chain with one owned act as a part
    # and one new act is part-bound, supplyable when nondegenerate,
    # and is where a new capability can actually come from.
    try:
        from .criterion_general import DOCUMENT_ACTS, chain_nondegenerate
    except Exception:
        DOCUMENT_ACTS, chain_nondegenerate = {}, None
    owned_acts = {skill["act"] for skill in skills if skill.get("act")}
    known_forms = {tuple(_form_acts_from_text(c.get("criterion_form")))
                   for c in candidates if c.get("criterion_form")}
    for skill in skills:
        act = skill.get("act")
        if not act or act not in DOCUMENT_ACTS:
            continue
        for new_act, (new_name, new_src, new_dst) in (
                DOCUMENT_ACTS.items()):
            if new_act in owned_acts or new_act == act:
                continue
            for acts in ((act, new_act), (new_act, act)):
                if acts in known_forms:
                    continue
                if DOCUMENT_ACTS[acts[0]][2] != DOCUMENT_ACTS[acts[1]][1]:
                    continue
                if chain_nondegenerate and not chain_nondegenerate(
                        list(acts)):
                    continue
                known_forms.add(acts)
                names = [DOCUMENT_ACTS[a][0] for a in acts]
                labels = [
                    skill["description"] if a == act
                    else DOCUMENT_ACTS[a][0] + "（まだ持っていない行為）"
                    for a in acts]
                candidates.append({
                    "skills": labels,
                    "skill_ids": [skill["skill_id"]],
                    "acts": list(acts),
                    "input_type": DOCUMENT_ACTS[acts[0]][1],
                    "output_type": DOCUMENT_ACTS[acts[1]][2],
                    "shape": (f"{DOCUMENT_ACTS[acts[0]][1]} -> "
                              f"{DOCUMENT_ACTS[acts[0]][2]} -> "
                              f"{DOCUMENT_ACTS[acts[1]][2]}"),
                    "same_shape_single_skill": next(
                        (s["description"] for s in skills
                         if (s["input_type"], s["output_type"]) == (
                             DOCUMENT_ACTS[acts[0]][1],
                             DOCUMENT_ACTS[acts[1]][2])), None),
                    "criterion_form": "→".join(names),
                    "new_act": new_act,
                })
    # A pair whose two-step form an inherited skill already has as
    # its own form is not a new capability: proposing it is
    # reproduced by that skill however the dataset is named (real
    # machine 2026-12-27, generation 7).  Do not present it as a
    # candidate at all; the choosable options must be forms EVA
    # does not already own.
    owned_forms = {tuple(skill["form_acts"]) for skill in skills
                   if len(skill.get("form_acts") or []) >= 2}
    candidates = [
        candidate for candidate in candidates
        if tuple(_form_acts_from_text(
            candidate.get("criterion_form"))) not in owned_forms]
    # Forms proposed again and again go behind forms not yet tried:
    # the same deterministic top candidate every session is how the
    # same shape kept being proposed.  Counting recent proposals
    # (not results) rotates presentation toward new shapes without
    # forbidding any shape.
    recent = recent_form_counts(store)
    for candidate in candidates:
        acts = tuple(_form_acts_from_text(
            candidate.get("criterion_form")))
        candidate["form_acts"] = list(acts)
        candidate["recent_uses"] = recent.get(acts, 0)
    # Pairs whose two-step form can actually be supplied come first,
    # so the candidate EVA reads first is one it can write and send.
    # Within that, least-recently-proposed forms first, interleaved
    # by first skill: three candidates all starting from the same
    # skill are one choice wearing three names, and the options
    # must actually be choosable.
    ordered = sorted(
        enumerate(candidates),
        key=lambda item: ("criterion_form" not in item[1],
                          item[1]["recent_uses"], item[0]))
    # Greedy diversity on the presented head: distinct first
    # skills and distinct forms first, deferred ones fill after.
    # Three candidates sharing a first skill are one choice
    # wearing three names.
    selected, deferred = [], []
    used_first, used_forms, used_acts = set(), set(), set()
    for _index, candidate in ordered:
        if len(selected) >= limit:
            deferred.append(candidate)
            continue
        first = candidate["skills"][0]
        form = tuple(candidate["form_acts"])
        # Also defer a form whose acts are all already on the head:
        # A->B, B->A and C->A are one neighbourhood, not three
        # different directions to choose from.
        if first in used_first or (form and form in used_forms) \
                or (form and set(form) <= used_acts):
            deferred.append(candidate)
            continue
        selected.append(candidate)
        used_first.add(first)
        if form:
            used_forms.add(form)
            used_acts.update(form)
    return (selected + deferred)[:limit]


def recent_form_counts(store):
    """How often each act form was proposed in recent sessions.

    Counts accepted learning preparations and same-form returns
    across recent cognition sessions, by act form only (dataset
    name ignored).  Used to rotate candidate presentation and to
    escalate same-form feedback; never to forbid a form.
    """
    counts = {}
    try:
        rows = store.rows("operational", 200, kind="cognition_session")
    except Exception:
        return counts
    for _key, row in rows or []:
        for entry in row.get("journal") or []:
            acts = ()
            if entry.get("kind") == "learning_preparation":
                acts = tuple(proposal_form_acts(entry.get("task") or {}))
            elif entry.get("status") == (
                    "already_covered_by_inherited_skill"):
                acts = tuple(entry.get("form_acts") or [])
            if acts:
                counts[acts] = counts.get(acts, 0) + 1
    return counts


def _candidate_forms(packet_value):
    """Distinct writable forms among presented candidates."""
    listed = packet_value if isinstance(packet_value, list) else (
        (packet_value or {}).get("composite_candidates") or [])
    forms = []
    for candidate in listed:
        if isinstance(candidate, dict) \
                and candidate.get("criterion_form") \
                and candidate["criterion_form"] not in forms:
            forms.append(candidate["criterion_form"])
    return forms


def composite_guide(packet_value):
    if not packet_value:
        return ""
    forms = _candidate_forms(packet_value)
    example = ("「" + "」「".join(forms[:3]) + "」" if forms
               else "資料系の行為を→でつないだ形")
    return ("既存スキルを部品として組み合わせた複合課題の候補がある"
            "（composite_candidates）。既定の次行動は、prepare_learningで"
            "複合課題を提案すること。既存スキルを部品として使わない"
            "課題は形が新しくても単体であり、"
            "learning_task.single_reasonに、提示された複合候補の"
            "スキル名を挙げて、その複合では解けないことを説明した"
            "場合だけ受理される。材料不足は"
            "その上で書いてよいが、材料不足だけでは通らない。"
            "前に書いた理由と同じ・似た理由も通らない。"
            "理由が書かれていない単体提案は受理されない。"
            "複合と宣言するだけでは複合にならない:全体の形が既存スキル"
            "1件と同じで、criterionが単体の種類に写像される提案は、"
            "供給される材料も単体でそのスキルが再現できるため、提案の"
            "段階で理由付きで返される。組み合わせないと解けない課題は、"
            "criterionを→でつないだ2段以上の合成かspec/1の式で書き、"
            "前段の出力が後段の入力になり、最終の答えが前段だけでは"
            "決まらない形にすること。資料系も同じで、criterionに"
            + example + "のように資料系の"
            "行為を→でつなげば、前段の出力行だけが後段の入力になる"
            "2段材料が供給される（単体で再現できる組み合わせは理由"
            "付きで保持される。候補のcriterion_formが書ける形）。"
            "既に持っている能力と同じ形の提案は、データセット名を"
            "変えても形は同じで新しい能力にならないため、提案の"
            "段階で返される。候補には既存スキルとまだ持っていない"
            "行為の組み合わせも含まれるので、前段か後段を変えた"
            "違う形を選ぶこと。"
            "全体の形がどの既存スキルとも違う"
            "課題も返されない。ただし小操作（文字数・合計・整列などの"
            "基本操作）だけの単体・合成は、既存スキルを部品として"
            "使わずモデルが元からできる範囲なので、複合候補がある"
            "時は理由なしでは返される。資料系の行為・手順・判断を"
            "含む課題や、既存スキルの行為を含む2段はその対象では"
            "ない。"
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
    if isinstance(packet_value, list):
        writable = next((c for c in packet_value
                         if isinstance(c, dict)
                         and c.get("criterion_form")), None)
        if writable is not None:
            candidate = writable
    elif isinstance(packet_value, dict):
        listed = packet_value.get("composite_candidates") or []
        writable = next((c for c in listed
                         if isinstance(c, dict)
                         and c.get("criterion_form")), None)
        if writable is not None:
            candidate = writable
    if not candidate or not candidate.get("skills"):
        return None
    first, second = (list(candidate["skills"]) + ["", ""])[:2]
    intent = " ".join(str(intent or "").split())
    acts = candidate.get("acts") or []
    if candidate.get("new_act") and acts \
            and acts[0] == candidate["new_act"]:
        operation = (f"まだ持っていない行為「{first}」の後に"
                     f"既存スキル「{second}」を組み合わせ、"
                     "前段の出力を後段の入力にして課題を解く")
    elif candidate.get("new_act"):
        operation = (f"既存スキル「{first}」の後に"
                     f"まだ持っていない行為「{second}」を組み合わせ、"
                     "前段の出力を後段の入力にして課題を解く")
    else:
        operation = (f"既存スキル「{first}」の後に「{second}」を組み合わせ、"
                     "前段の出力を後段の入力にして課題を解く")
    # When supply can build two-step material for this pair, the
    # draft criterion is that exact form, so the draft is sendable
    # as a composite instead of only declaring one.
    criterion = candidate.get("criterion_form") or (
        f"複合課題:「{first}」と「{second}」の組み合わせで、"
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
            "part_skill_ids": [value for value in
                               candidate.get("skill_ids") or []
                               if value],
        },
        "composite_candidate": candidate,
        "same_shape_single_skill": candidate.get(
            "same_shape_single_skill"),
        "note": ("複合課題の下書き。datasetと課題の中身はEVAの判断で、"
                 "受理可否は独立評価側が決める。宣言文だけでは複合に"
                 "ならない:全体の形が既存スキル1件と同じでcriterionが"
                 "単体の種類に写像されると、供給材料も単体になり、その"
                 "スキルで再現できるため提案段階で返される。"
                 + (f"criterionの「{candidate['criterion_form']}」は"
                    "供給可能な2段の形で、前段の出力行だけが後段の"
                    "入力になる。このまま送れるし、書き換えてもよい。"
                    if candidate.get("criterion_form") else
                    (candidate.get("criterion_form_note") or "")
                    + "criterionを→でつないだ2段以上の合成かspec/1の"
                    "式に書き直し、前段の出力が後段の入力になり最終の"
                    "答えが前段だけでは決まらない形にすること。")
                 + "単体を選ぶ場合はsingle_reasonに複合では解けない"
                 "ことを説明する。"),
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
    if candidate.get("same_shape_single_skill"):
        lines.append(
            "注意:この候補の全体の形は既存スキル「"
            + str(candidate["same_shape_single_skill"])
            + "」と同じである。複合と宣言しスキル名を書くだけでは、"
            "criterionは単体の種類に写像され、供給材料も単体になって"
            "そのスキルが再現できるため、提案段階で返される。")
    if candidate.get("criterion_form"):
        lines.append(
            "この候補はcriterionに「" + candidate["criterion_form"]
            + "」と書けば、前段の出力行だけが後段の入力になる2段材料"
            "が供給される。")
    elif candidate.get("criterion_form_note"):
        lines.append(candidate["criterion_form_note"])
    lines.append(
        "組み合わせないと解けない書き方:criterionを→でつないだ2段以上"
        "の合成で書き、前段の出力が後段の入力になり、最終の答えが"
        "前段の結果だけでは決まらないようにする。資料系は"
        + ("「" + "」「".join(_candidate_forms(packet_value)[:3]) + "」"
           if _candidate_forms(packet_value)
           else "資料系の行為を→でつないだ形")
        + "のように、既存スキル"
        "の行為を前段か後段に含めてつなぐ。既に持っている能力と"
        "同じ形は、データセット名を変えても提案段階で返される。"
        "小操作（文字数・合計"
        "など）だけの合成は既存スキルを部品として使わないため、"
        "複合候補がある時は理由なしでは返される。spec/1の式でも"
        "同じである。単体で再現できる組み合わせ"
        "（例:資料の要約→資料間の矛盾の特定）は理由付きで保持される。"
        "散文で2つの行為を並べるだけでは供給側では単体の種類1つに"
        "写像される。全体の形がどの既存スキルとも違う課題は、この"
        "返却の対象ではない。")
    lines.append(
        "composite_draftがあれば、そのlearning_taskを確認・修正して"
        "送れる（単体のlearning_draftと同じ書きやすさ）。下書きの"
        "criterionが→の2段の形ならそのまま複合として供給される。"
        "宣言文のままでは上記の理由で返されることがある。"
        "recent_outcomesに返却記録があれば、そのsummaryが返却理由で、"
        "同じ単体提案を繰り返さず、複合に切り替えるかsingle_reasonに"
        "複合では解けないことを新しく説明すること。命令ではなく既定で、"
        "何を学ぶかは自分で決める。単体も説明できれば通る。")
    return "".join(lines)


_COMPOSITE_MARKERS = ("既存", "組み合わせ", "組合せ", "複合", "部品",
                      "composite", "reuse")


def declared_composite(task, skills=None):
    """The proposal declares it combines existing skills.

    Declaration is wording only: it does not by itself make the
    supplied material two-step (see composite_single_solvable).
    """
    task = task or {}
    declared = " ".join(str(task.get(field) or "")
                        for field in ("operation", "criterion"))
    if any(marker in declared for marker in _COMPOSITE_MARKERS):
        return True
    return any(skill.get("description")
               and skill["description"] in declared
               for skill in (skills or []))


def _canonical_criterion(task, acceptance):
    if acceptance:
        return acceptance.get("canonical_criterion")
    return None


def effective_shape(task, acceptance=None):
    """Input/output types the supplied material will actually carry.

    A general/research family's evaluated form fixes its types, and
    the supply request carries the family's types from then on, so a
    proposal declaring texts->text whose criterion maps to a
    texts->texts family is evaluated as texts->texts.  Judging the
    declared types alone let such proposals slip past the
    single-skill check and only fail as "already able" later.
    """
    task = task or {}
    canonical = _canonical_criterion(task, acceptance)
    if canonical:
        try:
            from .criterion_general import general_triple, is_general
            if is_general(canonical):
                triple = general_triple(canonical)
                if triple:
                    return triple[1], triple[2]
            from .criterion_research import is_research, research_triple
            if is_research(canonical):
                triple = research_triple(canonical)
                if triple:
                    return triple[1], triple[2]
        except Exception:
            pass
    return (str(task.get("input_type") or "").strip(),
            str(task.get("output_type") or "").strip())


def _real_composition(task, acceptance=None):
    """Criterion encodes an actual multi-step composition.

    The supply side treats a ``→`` chain of base kinds, a ``→``
    chain of document acts (general families and research
    extraction/comparison), and an authored ``spec/1`` expression as
    composite semantics: the material's answer is the composition,
    computed stage by stage with the first stage's answer lines as
    the second stage's only input, and a document chain is accepted
    only when neither act alone reproduces it.  Prose naming two
    acts without the chain form still maps to one general family;
    that is a declaration, not a composition.  Acceptance (computed
    by the caller with the supply mirror) decides when present.
    """
    task = task or {}
    criterion = str(task.get("criterion") or "")
    canonical = _canonical_criterion(task, acceptance)
    if canonical and str(canonical).startswith("spec/1:"):
        return True
    try:
        from .criterion_general import chain_acts, chain_from_wording
        if canonical and chain_acts(str(canonical)):
            return True
        for wording in (criterion, str(task.get("operation") or "")):
            acts, error = chain_from_wording(wording)
            if acts:
                return True
            if error:
                return False
    except Exception:
        pass
    if "→" not in criterion:
        return False
    parts = [part.strip() for part in criterion.split("→")
             if part.strip()]
    if len(parts) < 2:
        return False
    if acceptance is not None:
        # Authorized as written (no canonical remapping), or the
        # canonical form itself is the chain: supply treats it as a
        # composition.  A canonical single family means the chain
        # wording was remapped onto one kind.
        if canonical is None:
            return acceptance.get("status") == (
                "criterion_triple_authorized")
        return "→" in str(canonical)
    return True


def composite_single_solvable(store, task, acceptance=None):
    """Declared composite that one inherited skill already solves.

    Observed on the real machine: fourteen composite-declared
    proposals, every learning result "already able", reproduced by
    one inherited skill.  The declaration changed nothing downstream:
    the criterion mapped to a single general/research kind, the
    supplied material was that single kind, and a skill of the same
    effective shape reproduced it.  Judging that here, at proposal
    time, returns it with the concrete reason instead of spending
    supply and evaluation to learn the same thing.

    A real composition (``→`` chain / ``spec/1``) and a shape no
    single skill has are not returned.  Single itself is not banned:
    the single_reason route remains open (see session handling).
    """
    task = task or {}
    skills = inherited_skills(store)
    if not declared_composite(task, skills):
        return None
    if _real_composition(task, acceptance):
        return None
    shape = effective_shape(task, acceptance)
    if not all(shape):
        return None
    for skill in skills:
        if (skill["input_type"], skill["output_type"]) == shape:
            return {"skill_id": skill["skill_id"],
                    "description": skill["description"],
                    "declared_composite": True,
                    "effective_shape": list(shape),
                    "canonical_criterion": _canonical_criterion(
                        task, acceptance)}
    return None


def primitive_only_task(store, task, acceptance=None):
    """A task made only of pre-approved small operations.

    Real machine, 2026-12-26: generation 6 adopted
    「各文字列の文字数→数列の合計」 -- a chain the guide itself used
    as its example -- with no inherited skill used.  The shape was
    new (texts->num), so the shape gate passed it, and the chain
    form exempted it from the declared-composite return.  But every
    stage is one of the small operations the mechanism already
    provides and the model already performs; no existing skill is a
    part, and no procedure, document act or judgement is learned.
    Novelty of type shape is not a new capability.

    Steering, not a ban: when a composite candidate exists, such a
    proposal needs the same single_reason as a covered single
    (explain why the presented composite cannot solve it); with
    that explanation it passes.  With no composite candidate there
    is nothing to steer toward, so foundational small-operation
    tasks pass as before.  Document-act chains and general/research
    kinds (procedure, plan, choose, compare, ...) are not
    primitive-only, and supply acceptance itself is unchanged.
    """
    task = task or {}
    if not composite_candidates(store, limit=12):
        return None
    if acceptance is None:
        try:
            from .session_prompt import criterion_acceptance
            acceptance = criterion_acceptance(task)
        except Exception:
            return None
    if acceptance.get("status") != "criterion_triple_authorized":
        return None
    canonical = acceptance.get("canonical_criterion")
    if canonical and (str(canonical).startswith("general/1:")
                      or str(canonical).startswith("research/1:")):
        return None
    # A document-act chain in either wording is a procedure over
    # documents, not small operations, even when acceptance mapped
    # it before this check ran.
    try:
        from .criterion_general import chain_from_wording
        for wording in (task.get("criterion"), task.get("operation")):
            acts, _error = chain_from_wording(wording)
            if acts:
                return None
    except Exception:
        pass
    # What remains authorized is exactly the small-operation
    # catalogue, a composition of it, a paraphrase onto it, or a
    # spec/1 expression over primitive operations -- none of which
    # can call an inherited skill as a part.
    return {"description": str(task.get("criterion") or "小操作の課題"),
            "primitive_only": True,
            "effective_shape": list(effective_shape(task, acceptance)),
            "canonical_criterion": canonical}


def proposal_parts(store, task, acceptance=None):
    """Existing skills this proposal actually binds as parts.

    A proposal is part-bound when its criterion is a document-act
    chain that includes an act an inherited skill performs, so the
    supplied two-step material's stages correspond to that skill.
    Naming part_skill_ids alone does not bind anything: the named
    skills must be inherited and their acts must appear in the
    chain.  Declaration wording, a new type shape, and a chain of
    small operations bind no part.
    """
    task = task or {}
    skills = inherited_skills(store)
    acts = []
    canonical = _canonical_criterion(task, acceptance)
    try:
        from .criterion_general import chain_acts, chain_from_wording
        if canonical:
            acts = chain_acts(str(canonical)) or []
        if not acts:
            for wording in (task.get("criterion"),
                            task.get("operation")):
                found, _error = chain_from_wording(wording)
                if found:
                    acts = found
                    break
    except Exception:
        acts = []
    act_skills = [skill for skill in skills
                  if skill.get("act") and skill["act"] in acts]
    named = [str(value) for value in task.get("part_skill_ids") or []
             if isinstance(value, str)]
    named_skills = [skill for skill in skills
                    if skill["skill_id"] in named]
    if named and not any(skill in act_skills
                         for skill in named_skills):
        # Named parts that the chain does not use bind nothing.
        return {"bound": False, "acts": acts, "part_skill_ids": []}
    bound_ids = [skill["skill_id"] for skill in act_skills]
    return {"bound": bool(acts and bound_ids), "acts": acts,
            "part_skill_ids": bound_ids}


def proposal_form_acts(task, acceptance=None):
    """Act form this proposal will be supplied and evaluated as.

    The canonical criterion decides when acceptance computed one:
    a chain is its acts, a general/research family is that single
    act.  Without acceptance, the criterion/operation wording is
    read the same way.  Dataset name never enters the form.
    """
    task = task or {}
    canonical = _canonical_criterion(task, acceptance)
    if canonical:
        acts = _form_acts_from_text(str(canonical))
        if acts:
            return acts
        match = re.fullmatch(
            r"research/1:(?:text|texts)>(?:text|texts):(compare|extract)",
            str(canonical))
        if match:
            return [match.group(1)]
    for field in ("criterion", "operation"):
        acts = _form_acts_from_text(task.get(field))
        if acts:
            return acts
    return []


def same_form_covered(store, task, acceptance=None):
    """A proposal whose act form an inherited skill already owns.

    The hole this closes (real machine 2026-12-27): after
    generation 7 adopted 「不足情報の特定→資料間の条件一致・分岐の
    列挙」, the same chain under other dataset names passed every
    gate -- it is a real composition, it binds parts, and
    already_covered compared dataset names -- then evaluation
    reported "already able", reproduced by the generation-7 skill
    itself, eight times out of nine.  Supply builds the same
    synthetic world for the same acts whatever the dataset is
    called, so the outcome is decided at proposal time.

    Returning this exact form is not banning single or composite:
    a different form, single with a reason or composite, passes as
    before.  What cannot pass is re-proposing a form already
    owned, because no new capability can come out of it; the
    feedback names different supplyable forms instead.  Daily
    thinking and interest are untouched -- this judges learning
    proposals only.
    """
    task = task or {}
    if acceptance is None:
        try:
            from .session_prompt import criterion_acceptance
            acceptance = criterion_acceptance(task)
        except Exception:
            acceptance = None
    acts = proposal_form_acts(task, acceptance)
    if not acts:
        return None
    shape = effective_shape(task, acceptance)
    for skill in inherited_skills(store):
        if tuple(skill.get("form_acts") or []) != tuple(acts):
            continue
        if all(shape) and (skill["input_type"],
                           skill["output_type"]) != shape:
            continue
        return {"skill_id": skill["skill_id"],
                "description": skill["description"],
                "same_form": True,
                "form_acts": list(acts),
                "form": form_name(acts),
                "effective_shape": list(shape),
                "canonical_criterion": _canonical_criterion(
                    task, acceptance)}
    return None


def noncumulative_task(store, task, acceptance=None):
    """A proposal that uses no existing skill as a part.

    "Single" is defined by part use, not by type shape: a new
    shape, a small-operation chain, a spec/1 expression, and a
    document act no inherited skill performs are all proposals
    that cannot record cumulative reuse, however they are worded.
    When a supplyable composite candidate exists, such a proposal
    needs the single_reason explanation; with it, single passes.
    When no supplyable candidate exists there is nothing to steer
    toward and the gate is waived.  Tasks supply cannot accept at
    all keep their existing held-with-reason handling.
    """
    task = task or {}
    candidates = composite_candidates(store, limit=12)
    if not any(candidate.get("criterion_form")
               for candidate in candidates):
        return None
    if acceptance is None:
        try:
            from .session_prompt import criterion_acceptance
            acceptance = criterion_acceptance(task)
        except Exception:
            return None
    if acceptance.get("status") != "criterion_triple_authorized":
        return None
    parts = proposal_parts(store, task, acceptance)
    if parts["bound"]:
        return None
    primitive = primitive_only_task(store, task, acceptance)
    return {"description": str(task.get("criterion") or "学習課題"),
            "noncumulative": True,
            "primitive_only": bool(primitive),
            "effective_shape": list(effective_shape(task, acceptance)),
            "canonical_criterion": _canonical_criterion(
                task, acceptance)}


def single_skill_covered(store, task, acceptance=None):
    """A proposal that must explain itself or switch to composite.

    Covers a declared composite one skill already solves, and --
    since generation 6 adopted a small-operation chain with no
    inherited skill used -- every proposal that binds no existing
    skill as a part while a supplyable composite candidate exists
    (noncumulative_task).  Shape novelty and chain form no longer
    exempt a proposal.  Single is not banned: the single_reason
    route remains open in the session handling.
    """
    task = task or {}
    # Same owned form first: it is the most specific judgement, and
    # unlike a reasoned single it cannot be explained through --
    # the evaluation outcome is already decided.
    covered = same_form_covered(store, task, acceptance)
    if covered:
        return covered
    covered = composite_single_solvable(store, task, acceptance)
    if covered:
        return covered
    covered = noncumulative_task(store, task, acceptance)
    if covered:
        return covered
    # No supplyable composite candidate: keep the older shape
    # return for a proposal one inherited skill already solves.
    skills = inherited_skills(store)
    if declared_composite(task, skills):
        return None
    shape = effective_shape(task, acceptance)
    if not all(shape):
        return None
    for skill in skills:
        if (skill["input_type"], skill["output_type"]) == shape:
            return {"skill_id": skill["skill_id"],
                    "description": skill["description"],
                    "effective_shape": list(shape),
                    "canonical_criterion": _canonical_criterion(
                        task, acceptance)}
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
    """Prior single attempts in total, returned or accepted.

    Returned proposals and accepted single proposals (carrying a
    ``single_reason``) both count, across sessions and across type
    shapes: changing the shape used to reset the escalation, so a
    new-shape small-operation task started again at the weakest
    recommendation.  Every single attempt -- not only every
    return -- makes the composite recommendation and the required
    reason stronger next time.
    """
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
            if entry.get("status") == (
                    "already_covered_by_inherited_skill"):
                count += 1
            elif entry.get("kind") == "learning_preparation":
                proposed = entry.get("task") or {}
                if str(proposed.get("single_reason") or "").strip():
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
    does not pass, and neither does a generic "the composite cannot
    solve it": some clause must name a presented candidate's skill
    (or its criterion_form) and state what falls short there, so
    the explanation is about the actual option EVA was shown.
    Material shortage may be written on top of that explanation.
    When no composite candidate exists at all there is nothing to
    explain against, so this part is waived and single is not
    banned by an impossible requirement.
    """
    references = list(_COMPOSITE_REFERENCE)
    if store is not None:
        candidates = composite_candidates(store, limit=12)
        if not candidates:
            return True
        references = []
        for candidate in candidates:
            references.extend(candidate["skills"])
            if candidate.get("criterion_form"):
                references.append(candidate["criterion_form"])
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


def composite_return_feedback(store, row, task, covered):
    """Return message for a declared composite one skill already solves.

    States concretely why: the declaration does not change the
    supplied material, the criterion maps to a single kind, and an
    inherited skill of the same effective shape reproduces that
    kind -- so evaluation would only report "already able".  Then
    the ways to write a task that actually needs the combination.
    Single is not banned: the single_reason route stays open, and
    what to learn remains EVA's decision.
    """
    attempt = single_attempt_count(store, row, task) + 1
    recommendation = composite_recommendation(store, attempt)
    shape = covered.get("effective_shape") or [
        str((task or {}).get("input_type") or ""),
        str((task or {}).get("output_type") or "")]
    canonical = covered.get("canonical_criterion")
    mapped = (f"criterionは単体の種類「{canonical}」に写像され、"
              if canonical else
              "criterionは2段の合成の形になっておらず、")
    detail = ("複合と宣言された提案を返却する。宣言やスキル名を書く"
              "だけでは供給される材料は2段にならない。"
              + mapped
              + "材料はその単体の種類で作られ、全体の形"
              + f"（{shape[0]}→{shape[1]}）が同じ既存能力「"
              + str(covered["description"])
              + "」がそのまま再現できる。評価まで進んでも「すでに"
              "できる」になるため、提案の段階で返す。"
              "組み合わせないと解けない課題にするには、criterionを"
              "→でつないだ2段以上の合成で書くこと。資料系は既存"
              "スキルの行為を前段か後段に含めてつなぐ"
              + ("（例:"
                 + (recommendation["composite_candidate"] or {}).get(
                     "criterion_form", "資料系の行為→資料系の行為")
                 + "。前段の出力が後段の入力になる2段材料が"
                 "供給される）。")
              + "spec/1の式でもよい。最終の答えが前段の結果だけでは"
              "決まらない形にすること。散文で2つの行為を並べるだけ"
              "では供給側では単体の種類1つに写像される。形が新しくても"
              "既存スキルを部品に使わない課題は理由が要る。実際に単体で"
              "よい課題なら、learning_task.single_reasonに提示された"
              "複合候補では解けないことを説明すれば単体も通る。"
              "命令ではなく、何を学ぶかは自分で決める。")
    detail += recommendation["detail"]
    summary = (f"複合宣言の提案{attempt}回目を返却: 宣言だけでは材料は"
               "2段にならず、" + mapped + "既存能力「"
               + str(covered["description"])
               + "」で再現できる。criterionを→の2段以上の合成か"
               "spec/1の式に書き直し、前段の出力が後段の入力で最終の"
               "答えが前段だけでは決まらない形にすること。単体でよい"
               "ならsingle_reasonに複合では解けないことを説明すること。")
    return {"detail": detail, "summary": summary[:320],
            "repeat_count": attempt,
            "composite_candidate": recommendation["composite_candidate"]}


def noncumulative_return_feedback(store, row, task, covered):
    """Return message for a proposal using no existing skill as a part.

    Honest about why: not "already able" (a new shape may not be),
    but that no inherited skill is a part, so adopting it cannot
    record cumulative reuse -- and for small-operation tasks, that
    the stages are operations the mechanism and model already
    perform.  The two ways through are the same as every single:
    switch to a presented composite candidate (its criterion_form
    is named), or explain in single_reason, naming a presented
    candidate skill, why that composite cannot solve this task.
    Single is not banned and what to learn stays EVA's decision.
    """
    attempt = single_attempt_count(store, row, task) + 1
    recommendation = composite_recommendation(store, attempt)
    candidate = recommendation["composite_candidate"] or {}
    form = candidate.get("criterion_form")
    if covered.get("primitive_only"):
        why = ("この課題は小操作（文字数・合計・整列などの基本操作）"
               "だけでできていて、既存スキルを部品として使っていない。"
               "形が新しくても、モデルが元からできる範囲の手順を"
               "覚えるだけでは、身につけた能力を使って次の能力を取る"
               "累積成長にはならないため、提案の段階で返す。")
    else:
        why = ("この課題は既存スキルを部品として使っていない。"
               "宣言や形の新しさだけでは部品使用にならず、採用されても"
               "既存能力を使った記録は付かないため、提案の段階で返す。")
    detail = why + (
        "複合課題に切り替える場合は、提示された複合候補の"
        "criterion_formのように、既存スキルの行為を前段か後段に"
        "含めた→の2段で書くこと"
        + (f"（候補の形:「{form}」）" if form else "")
        + "。前段の出力が後段の入力になり、最終の答えが前段だけでは"
        "決まらない形にすること。実際に単体でよい課題なら、"
        "learning_task.single_reasonに、提示された複合候補の"
        "スキル名を挙げて、その複合では解けないことを新しく説明"
        "すること。材料不足だけ・同じ理由の使い回しは通らない。"
        "説明できれば単体も通る。命令ではなく、何を学ぶかは自分で"
        "決める。")
    detail += recommendation["detail"]
    summary = (f"部品を使わない提案{attempt}回目を返却: "
               + ("小操作だけで既存スキルを部品に使っていない。"
                  if covered.get("primitive_only")
                  else "既存スキルを部品に使っていない。")
               + "複合候補のcriterion_formで既存スキルの行為を含む"
               "2段に書き直すか、single_reasonに提示候補のスキル名を"
               "挙げてその複合では解けないことを新しく説明すること"
               "（材料不足だけ・同じ理由の使い回しは通らない）。")
    return {"detail": detail, "summary": summary[:320],
            "repeat_count": attempt,
            "composite_candidate": recommendation["composite_candidate"]}


def same_form_return_feedback(store, row, task, covered):
    """Return message for a proposal in a form already owned.

    Names the owned form and the skill that reproduces it, states
    that a dataset-name change does not change the form, and shows
    different supplyable forms EVA can choose instead.  This exact
    form cannot be explained through with single_reason -- not
    because single is banned, but because evaluation would only
    report "already able"; a different form, single with a reason
    or composite, passes as before.  What to learn stays EVA's
    decision and daily thinking is not stopped.
    """
    attempt = single_attempt_count(store, row, task) + 1
    repeats = recent_form_counts(store).get(
        tuple(covered.get("form_acts") or []), 0) + 1
    candidates = [c for c in composite_candidates(store, limit=12)
                  if c.get("criterion_form")]
    forms = []
    for candidate in candidates:
        if candidate["criterion_form"] not in forms:
            forms.append(candidate["criterion_form"])
        if len(forms) >= 3:
            break
    recommendation = composite_recommendation(store, attempt)
    detail = ("この提案の形「" + str(covered.get("form") or "")
              + "」は、既存能力「" + str(covered["description"])
              + "」が既に持っている形そのものである。"
              "データセット名を変えても形は変わらず、供給される"
              "材料も同じ行為の合成で作られるため、評価まで進んでも"
              "その能力で再現できて「すでにできる」になる。"
              "新しい能力にはならないので、提案の段階で返す。"
              "この形についてはsingle_reasonでも通らない。単体や"
              "複合そのものを禁止するのではない:違う形なら、単体は"
              "理由を説明すれば通り、複合はそのまま通る。"
              + ("違う形の例（供給可能な複合候補）:「"
                 + "」「".join(forms) + "」。"
                 if forms else "")
              + "前段か後段の行為を変えるか、3段にするか、"
              "まだ持っていない行為を含む形に書き直すこと。"
              "命令ではなく、何を学ぶかは自分で決める。"
              "日常の思考や興味を止めるものではない。")
    detail += recommendation["detail"]
    summary = (f"同じ形の提案{repeats}回目を返却: 形「"
               + str(covered.get("form") or "")
               + "」は既存能力「" + str(covered["description"])
               + "」が既に持っている。データセット名を変えても"
               "形は同じで新しい能力にならない。"
               + ("違う形の例:「" + "」「".join(forms) + "」。"
                  if forms else "")
               + "行為を変えた違う形で提案すること。")
    return {"detail": detail, "summary": summary[:320],
            "repeat_count": repeats,
            "composite_candidate": recommendation["composite_candidate"]}


def owned_form_material(store, spec):
    """Supplied material whose form an inherited skill already owns.

    Proposals are judged when written, but material can arrive
    after a later adoption made its form already owned (real
    machine 2026-12-27: same-form proposals stocked before
    generation 7 kept travelling to evaluation).  Re-judging the
    material spec at learn-menu time keeps those stocked tasks
    from spending supply and evaluation on an "already able"
    result; the material itself is not deleted, and a different
    form can still be proposed and learned.
    """
    spec = spec or {}
    task = {"dataset": spec.get("dataset") or "",
            "criterion": spec.get("criterion") or "",
            "operation": "",
            "input_type": spec.get("input_type") or "",
            "output_type": spec.get("output_type") or ""}
    return same_form_covered(store, task)
