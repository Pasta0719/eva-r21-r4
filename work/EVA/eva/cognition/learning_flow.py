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

# Reason burden for old-parts-only known x known combinations
# (担当B).  Skills acquired up to generation 6 are the pre-cumulative
# stock (generations 2 and 5 among them): recombining only those
# parts, with no newer skill and no not-yet-owned act, is the shape
# that kept being proposed instead of building on what was just
# acquired, and a record of using only those old parts does not
# count as proof of cumulative growth.  Such a proposal must explain
# why the known x known combination is necessary.  Using a skill
# acquired at generation 7 or later as a part, or including an act
# EVA does not own yet, is exempt -- that is the growth direction
# being steered toward.  A part whose generation is unrecorded is
# not positively old, so it does not trigger the burden.
#
# The generation-7 line is a historical cutoff, not a measure of
# newness: it marks adoption under the cumulative regime that
# existed before the certification ruler.  After the certification
# reset (generation back to 1, certified 0) the first certified
# capability is adopted at generation 1, so the cutoff alone would
# treat the newest certified part as old stock and close the next
# growth route until generation 7.  A part therefore also counts
# as new when it carries the current ruler's certification proof:
# a certification record at the current CERTIFICATION_VERSION
# with its ``generation_certified`` mark.  The mark/count alone
# is not proof -- pre-reset certified stock carried both -- and
# demotion clears them.  An old skill
# that re-certifies under the current gates carries that proof
# because it is a certified capability now, not because its old
# adoption record counts; a provisional/uncertified old skill
# never counts, exactly as before.
OLD_PART_GENERATION_MAX = 6
NEW_PART_GENERATION_MIN = 7


def certified_part_is_new(skill):
    """A certified part that counts as the previous generation.

    Either adopted at generation 7 or later (the legacy cutoff)
    or certified under the current ruler: a certification record
    at the current CERTIFICATION_VERSION carrying its
    ``generation_certified`` mark.  A mark/count from an older
    ruler (pre-reset certified stock) is not proof, and
    uncertified skills never count, whatever their generation.
    """
    if not (skill or {}).get("certified"):
        return False
    acquired = skill.get("generation_acquired")
    if type(acquired) is int and acquired >= NEW_PART_GENERATION_MIN:
        return True
    mark = skill.get("generation_certified")
    if type(mark) is not int or mark < 2:
        return False
    try:
        from ..learning.certification import CERTIFICATION_VERSION
    except Exception:
        return False
    return skill.get("certification_version") == \
        CERTIFICATION_VERSION


def part_is_positively_old(skill):
    """Old pre-cumulative stock, positively: recorded generation
    at most 6 and no current-ruler certification proof.  An
    unrecorded generation is not positively old."""
    acquired = (skill or {}).get("generation_acquired")
    return (type(acquired) is int
            and acquired <= OLD_PART_GENERATION_MAX
            and not certified_part_is_new(skill))


def single_reason_requirements(effective_attempt):
    """(minimum length, minimum clauses) for a single_reason.

    The one ruler ``single_reason_check`` applies, named here so
    the guide and the return feedback state exactly what the
    gate measures instead of leaving EVA to guess it.
    """
    attempt = max(1, int(effective_attempt or 1))
    if attempt >= 4:
        return 60, 3
    if attempt >= 2:
        return 30, 2
    return 8, 1


def single_reason_guide(burden=None):
    """The single-reason ruler, stated to EVA in full.

    Length/clause burden by attempt, the same-clause condition
    (a presented candidate's skill name or criterion_form and a
    shortfall wording in one clause), and the reuse rule
    (similarity 0.55 or more against a reason that already
    bought a single proposal; those past reasons are not shown,
    so each reason must be written afresh around this task).
    ``burden`` (from ``single_reason_burden``) adds the current
    attempt and what this next proposal needs.
    """
    text = (
        "single_reasonの物差し:試行1回目は8字以上、2〜3回目は"
        "30字以上で2節以上、4回目以降は60字以上で3節以上"
        "（節は「。」や「、」で区切られた4字以上の部分。"
        "直近の採用に複合があれば試行回数の負担は軽くなる）。"
        "提示候補のスキル名かcriterion_formと「解けない・不足・"
        "届かない」等の不足表現は、同じ節の中に書くこと"
        "（別の節に分かれていると、複合では解けない説明として"
        "数えられない）。前に受理された理由と似た理由"
        "（類似度0.55以上）も通らない。過去の理由は提示されない"
        "ので、毎回この課題固有の不足や事情を入れて大きく"
        "書き換えること。材料不足だけの理由も通らない。")
    if isinstance(burden, dict) and burden.get("next_attempt"):
        text += (
            f"いま単体で提案すると{burden['next_attempt']}回目の"
            f"試行（負担計算では{burden['effective_attempt']}回目）"
            f"になり、single_reasonは{burden['min_length']}字以上・"
            f"{burden['min_clauses']}節以上が要る。")
    return text


def _packet_burden(packet_value):
    if isinstance(packet_value, dict):
        burden = packet_value.get("single_reason_burden")
        if isinstance(burden, dict):
            return burden
    return None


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
    from . import session_sweep
    for state in _ACTIVE_STATES:
        # Every active session, not a newest-200 window: an older
        # in-flight proposal outside the window was duplicated.
        for other in session_sweep.all_sessions(store, state=state):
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
    # The form a wording states is read syntactically first: a
    # chain supply would hold as degenerate, type-mismatched or
    # over-long is still the form an adopted skill performs (and
    # the form a proposal is proposing).  Reading it only through
    # chain_from_wording truncated such a skill to its first act
    # in the fallback below, so its later acts looked unacquired
    # and it was presented as a single-act part it is not.
    by_name = {name: act for act, (name, _src, _dst)
               in DOCUMENT_ACTS.items()}
    if "→" in head:
        parts = [part.strip().strip("「」『』")
                 for part in head.split("→") if part.strip()]
        acts = [by_name.get(part) or (part if part in DOCUMENT_ACTS
                                      else None)
                for part in parts]
        if len(acts) >= 2 and all(acts):
            return acts
    if head.startswith("general/1:") and "+" in head:
        acts = head[len("general/1:"):].split("+")
        if len(acts) >= 2 and all(act in DOCUMENT_ACTS
                                  for act in acts):
            return acts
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


def _valid_form_acts(acts, skill):
    """Act list that is a real document-act form for this skill."""
    try:
        from .criterion_general import DOCUMENT_ACTS
    except Exception:
        return []
    acts = [str(act) for act in acts or []]
    if not acts or any(act not in DOCUMENT_ACTS for act in acts):
        return []
    if any(DOCUMENT_ACTS[a][2] != DOCUMENT_ACTS[b][1]
           for a, b in zip(acts, acts[1:])):
        return []
    if skill.get("input_type") and \
            DOCUMENT_ACTS[acts[0]][1] != skill["input_type"]:
        return []
    if skill.get("output_type") and \
            DOCUMENT_ACTS[acts[-1]][2] != skill["output_type"]:
        return []
    return acts


def skill_form(skill, programs=None):
    """(acts, source) -- the form a skill performs, and how known.

    Judging sameness by the description string let a renamed or
    paraphrased skill hide its form: its acts were presented as
    not-yet-owned and the same form passed the proposal gate.
    The form is therefore read first from what the skill actually
    executes -- the ordered pipeline of document-act operations
    in its executable representation, expanding calls to part
    skills -- then from the canonical form recorded at adoption,
    and only for legacy rows carrying neither from the canonical
    act names in its wording.  ``source`` says which, so a
    name-only form is never presented as measured fact.
    """
    skill = skill or {}
    if skill.get("executable_representation"):
        try:
            from ..learning.practical_verification import skill_stages
            acts = _valid_form_acts(
                skill_stages(skill, programs), skill)
        except Exception:
            acts = []
        if acts:
            return acts, "executable_pipeline"
    acts = _valid_form_acts(skill.get("form_acts"), skill)
    if acts:
        return acts, "recorded_form"
    for field in ("description", "task"):
        acts = _form_acts_from_text(skill.get(field))
        if acts:
            return acts, "description_name"
    # Fall back to a single act named inside the wording.
    try:
        from .criterion_general import DOCUMENT_ACTS
    except Exception:
        return [], "unknown"
    text = " ".join(str(skill.get(field) or "")
                    for field in ("description", "task"))
    for act, (name, _src, _dst) in DOCUMENT_ACTS.items():
        if name in text:
            return [act], "description_name"
    return [], "unknown"


def skill_form_acts(skill, programs=None):
    """Acts an inherited skill's own form performs, in order.

    A composite skill adopted as ``A→B`` has form ``[A, B]``; a
    single-act skill has form ``[A]``.  This is the shape a new
    proposal must differ from to be a new capability: proposing the
    same acts again, under another dataset name, is reproduced by
    that skill at evaluation (real machine 2026-12-27: eight of
    nine results after generation 7 were "already able", five of
    them reproduced by the generation-7 skill itself).
    """
    return skill_form(skill, programs)[0]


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
    rows = {skill_id: store.get("skills", skill_id, {}) or {}
            for skill_id in skill_ids}
    # Executable programs of every inherited skill, so a composite
    # skill's form expands through its call nodes to the acts it
    # actually performs instead of trusting its description.
    programs = {skill_id: row["executable_representation"]
                for skill_id, row in rows.items()
                if row.get("executable_representation")}
    skills = []
    for skill_id in skill_ids:
        skill = rows[skill_id]
        if skill.get("input_type") and skill.get("output_type"):
            generation = skill.get("generation_acquired")
            entry = {"skill_id": skill_id,
                     "description": skill.get("description")
                     or skill.get("task") or skill_id,
                     "task": skill.get("task") or "",
                     "input_type": skill["input_type"],
                     "output_type": skill["output_type"],
                     # Adoption generation, when recorded.  A part
                     # taken from generation 7 onward is what a
                     # three-stage candidate may claim as cumulative
                     # reuse; older parts (generations 2 and 5 on the
                     # real machine) are never counted as that proof,
                     # and an unrecorded generation proves nothing.
                     "generation_acquired": (
                         generation if isinstance(generation, int)
                         and not isinstance(generation, bool)
                         else None)}
            from ..learning.certification import (
                certification_record, certification_status,
                is_certified)
            entry["certification_status"] = certification_status(skill)
            entry["certified"] = is_certified(skill)
            # Current-ruler certification proof (see
            # certified_part_is_new): the mark/count a certified
            # skill carries, cleared on demotion.  Without these
            # the first certified capability (adopted at
            # generation 1 after the reset) reads as old stock.
            record = certification_record(skill) or {}
            entry["certification_version"] = record.get("version")
            mark = record.get("generation_certified")
            entry["generation_certified"] = (
                mark if type(mark) is int else None)
            entry["generation_counted"] = (
                record.get("generation_counted") is True)
            entry["form_acts"], entry["form_source"] = skill_form(
                {**skill, **entry}, programs)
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


def owned_acts(skills):
    """Every act an inherited skill performs, in any stage.

    A two-stage skill ``A→B`` owns both A and B: presenting B as a
    not-yet-owned act because only the first stage was read would
    steer EVA back into a form it already has.
    """
    owned = set()
    for skill in skills:
        owned.update(skill.get("form_acts") or [])
        if skill.get("act"):
            owned.add(skill["act"])
    return owned


def _writable_form(acts):
    """Criterion wording supply accepts for this act chain, or None.

    Adjacent identical acts, type mismatches, over-long chains and
    degenerate chains (one act alone reproduces them) are returned
    at acceptance, so a candidate in such a form is not choosable
    and must not be presented as one.
    """
    try:
        from .criterion_general import chain_from_wording
    except Exception:
        return None
    form = form_name(acts)
    found, error = chain_from_wording(form)
    if error or list(found or []) != list(acts):
        return None
    return form


def candidate_id_for(acts, skill_ids):
    """Stable id of one presented candidate form + its parts.

    Presentation, proposal and acceptance records carry this id
    (or the form itself) so the funnel can be counted afterwards
    instead of reconstructed from whichever packet happened to be
    last.  It names the choice, never a conclusion: choosing it
    stays EVA's decision.
    """
    import hashlib
    seed = "+".join(acts) + "|" + ",".join(skill_ids)
    return "cc-" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


_PROBE_ANSWER_CACHE = {}


def _probe_answers(acts):
    """Chain answers on the degeneracy probe worlds, or None."""
    key = tuple(acts)
    if key not in _PROBE_ANSWER_CACHE:
        try:
            from .criterion_general import _apply_act, _probe_worlds
            answers = []
            for world in _probe_worlds(acts[0]):
                value = world
                for act in acts:
                    value = _apply_act(act, value)
                answers.append(repr(value))
            _PROBE_ANSWER_CACHE[key] = answers
        except Exception:
            _PROBE_ANSWER_CACHE[key] = None
    return _PROBE_ANSWER_CACHE[key]


def _parts_bite(acts, part_forms):
    """Every named part changes the answer on probe worlds.

    A candidate naming two certified parts where removing one
    part leaves every probe answer unchanged is a one-part task
    wearing a two-part name: learning it would record reuse of
    only the part that bites.  Such a form is not presented as a
    two-part candidate (the one-part form itself may still be
    presented through its own route).  A part whose removal
    breaks the type chain, or changes the first act (so the
    probe worlds are no longer the same inputs), is necessary
    by construction and is not judged here.
    """
    try:
        from .criterion_general import DOCUMENT_ACTS
    except Exception:
        return True
    full = _probe_answers(acts)
    if full is None:
        return True
    start = 0
    for form in part_forms:
        form = list(form)
        found = None
        for index in range(start, len(acts) - len(form) + 1):
            if acts[index:index + len(form)] == form:
                found = index
                break
        if found is None:
            continue
        start = found + len(form)
        reduced = acts[:found] + acts[found + len(form):]
        if not reduced or reduced[0] != acts[0]:
            continue
        if any(DOCUMENT_ACTS[a][2] != DOCUMENT_ACTS[b][1]
               for a, b in zip(reduced, reduced[1:])):
            continue
        if _probe_answers(reduced) == full:
            return False
    return True


def _candidate(acts, labels, skill_ids, skills_by_id, new_act=None,
               part_skill=None, part_skills=None):
    """One presented candidate, or None when its form is unwritable."""
    form = _writable_form(acts)
    if not form:
        return None
    parts = list(part_skills or
                 ([part_skill] if part_skill is not None else []))
    # Parts whose forms are named in the candidate: the explicit
    # part skills when given, otherwise every skill id (single x
    # single and single x new act name their part that way).
    bite_forms = [part["form_acts"] for part in parts] or [
        skills_by_id[skill_id]["form_acts"]
        for skill_id in skill_ids if skill_id in skills_by_id]
    if bite_forms and not _parts_bite(list(acts), bite_forms):
        return None
    try:
        from .criterion_general import DOCUMENT_ACTS
        types = [DOCUMENT_ACTS[acts[0]][1]] + [
            DOCUMENT_ACTS[act][2] for act in acts]
    except Exception:
        return None
    candidate = {
        # ``id`` mirrors candidate_id so the prompt-budget packer's
        # packet_ids reports exactly which candidates survived
        # packing and were actually presented.
        "id": candidate_id_for(list(acts), list(skill_ids)),
        "candidate_id": candidate_id_for(list(acts), list(skill_ids)),
        "skills": labels,
        "skill_ids": list(skill_ids),
        "acts": list(acts),
        "form_acts": list(acts),
        "input_type": types[0],
        "output_type": types[-1],
        "shape": " -> ".join(types),
        "same_shape_single_skill": next(
            (skill["description"] for skill in skills_by_id.values()
             if (skill["input_type"], skill["output_type"]) == (
                 types[0], types[-1])), None),
        "criterion_form": form,
        "stages": len(acts),
        "includes_unacquired_act": new_act is not None,
    }
    if new_act is not None:
        candidate["new_act"] = new_act
    if parts:
        # The whole adopted skill is the part, not one of its acts:
        # its form appears in the chain unchanged and its id is the
        # id a proposal must name for the part binding to count.
        # Two certified skills used whole carry both ids/forms, in
        # chain order, so a proposal naming both binds both.
        candidate["part_skill_ids"] = [part["skill_id"]
                                       for part in parts]
        candidate["part_forms"] = [form_name(part["form_acts"])
                                   for part in parts]
        candidate["part_generations"] = [
            part.get("generation_acquired") for part in parts]
        if len(parts) == 1:
            candidate["part_skill_id"] = parts[0]["skill_id"]
            candidate["part_form"] = candidate["part_forms"][0]
            candidate["part_generation"] = parts[0].get(
                "generation_acquired")
    return candidate


def composite_candidates(store, limit=3):
    """Choosable composite-task candidates, new acts first.

    Cumulative growth cannot happen on tasks one skill already
    solves: the reuse candidate is never needed.  A composite task
    -- an existing skill used as a part, feeding or fed by another
    act -- is the shape where using an existing skill is necessary.

    Presentation allocation (steering only; return conditions and
    the independent evaluation are unchanged): of the presented
    slots, candidates including a not-yet-owned act take at least
    two of every three and known-act x known-act candidates at
    most one of every three, whenever that many new-act candidates
    exist.  When fewer new-act candidates exist than the
    allocation needs, the remaining slots fill with known x known
    rather than presenting nothing -- an allocation cannot invent
    candidates.  Two certified skills used whole (two-stage x
    two-stage, three-stage x certified, any shape the chain cap
    admits) are candidates in their own right, and with one
    not-yet-owned act before, between or after them: merely
    connecting the parts is a form the existing-skill judgement
    can already reproduce, so the presented growth route carries
    a new element, while the plain pair stays presented as the
    known x known slot.  Duplicate forms and forms acceptance
    would return
    (adjacent identical acts, type mismatch, degenerate, over-long)
    are not presented at all, and neither is a form an inherited
    skill already owns.  What to learn stays EVA's decision and
    choosing a candidate is never forced; single with a reason
    passes as before.

    No certified part at all (real machine 2026-12-28: a
    certification-version change demoted the only two certified
    skills, so every route below -- all of which require a
    certified part -- generated nothing and presentation stopped
    for hours): the entrance must not close silently, and it must
    not reopen by calling a provisional skill a part.  Instead
    first-capability candidates are presented: writable two-act
    chains in a form no inherited skill owns, including a
    not-yet-owned act when one exists, carrying no part claim
    (``candidate_kind="first_capability"``, empty part ids).  A
    proposal choosing one is single and still needs its reason;
    if it is adopted and passes every other certification gate,
    the first-capability exception is the existing route by
    which it can certify without a named part, after which the
    certified-part routes below reopen.  Certification criteria
    and part binding are unchanged.
    """
    skills = inherited_skills(store)
    skills_by_id = {skill["skill_id"]: skill for skill in skills}
    try:
        from .criterion_general import DOCUMENT_ACTS, MAX_CHAIN_ACTS
    except Exception:
        DOCUMENT_ACTS = {}
        MAX_CHAIN_ACTS = 16
    owned = owned_acts(skills)
    unacquired = [act for act in DOCUMENT_ACTS if act not in owned]
    owned_forms = {tuple(skill["form_acts"]) for skill in skills
                   if len(skill.get("form_acts") or []) >= 2}
    candidates = []

    def add(candidate):
        if candidate is not None and tuple(
                candidate["form_acts"]) not in owned_forms:
            candidates.append(candidate)

    recent = recent_form_counts(store)
    if skills and not any(skill.get("certified") for skill in skills):
        # First-capability route (see docstring): no certified
        # part exists to bind, so no candidate here names a part.
        # Two-act chains only -- a single act is a single built-in
        # operation and certification rejects it as equivalent --
        # in a form no inherited skill owns, writable and
        # non-degenerate by the same _candidate check every other
        # route uses.  New-act forms are collected first and
        # least-recently-proposed forms before repeated ones, so
        # presentation rotates instead of pinning one head form.
        def act_label(act):
            kind = ("まだ持っていない行為" if act not in owned
                    else "既知の行為")
            return DOCUMENT_ACTS[act][0] + f"（{kind}）"

        pairs = []
        for first in DOCUMENT_ACTS:
            for second in DOCUMENT_ACTS:
                if first == second:
                    continue
                if DOCUMENT_ACTS[first][2] != \
                        DOCUMENT_ACTS[second][1]:
                    continue
                acts = (first, second)
                if acts in owned_forms:
                    continue
                pairs.append((
                    not any(act not in owned for act in acts),
                    recent.get(acts, 0), acts))
        pairs.sort()
        targets = {True: max(6, limit * 2), False: max(3, limit)}
        collected = {True: 0, False: 0}
        for _known_only, _recent, acts in pairs:
            has_new = any(act not in owned for act in acts)
            if collected[has_new] >= targets[has_new]:
                continue
            new_act = next(
                (act for act in acts if act not in owned), None)
            candidate = _candidate(
                list(acts), [act_label(act) for act in acts], [],
                skills_by_id, new_act=new_act)
            if candidate is None:
                continue
            candidate["candidate_kind"] = "first_capability"
            candidate["part_skill_ids"] = []
            candidate["known_act"] = next(
                (act for act in acts if act in owned), None)
            add(candidate)
            collected[has_new] += 1
            if all(collected[key] >= targets[key]
                   for key in targets):
                break

    # Known act x known act: two single-act skills chained.  A
    # multi-stage skill is not entered here by its first act alone;
    # that would name it as a part of a form it does not perform.
    # It enters whole, as a three-stage part below.
    # Only a certified capability counts as a part.  Provisional,
    # undetermined and rejected skills are not presented as parts:
    # using one would be single, not composite (proposal_parts).
    singles = [skill for skill in skills
               if skill.get("certified")
               and len(skill.get("form_acts") or []) == 1]
    for first in singles:
        for second in singles:
            if first["skill_id"] == second["skill_id"]:
                continue
            acts = [first["form_acts"][0], second["form_acts"][0]]
            if acts[0] == acts[1]:
                continue
            add(_candidate(
                acts, [first["description"], second["description"]],
                [first["skill_id"], second["skill_id"]], skills_by_id))

    # Existing skill x act EVA does not own yet.  Candidates used to
    # be existing x existing only, so every choosable form was a
    # recombination of acts already owned and the genuinely new
    # acts were never presented as a writable form.  A chain with
    # one owned act as a part and one new act is part-bound,
    # supplyable when nondegenerate, and is where a new capability
    # can actually come from.
    for skill in singles:
        act = skill["form_acts"][0]
        for new_act in unacquired:
            label = DOCUMENT_ACTS[new_act][0] + "（まだ持っていない行為）"
            add(_candidate(
                [act, new_act], [skill["description"], label],
                [skill["skill_id"]], skills_by_id, new_act=new_act))
            add(_candidate(
                [new_act, act], [label, skill["description"]],
                [skill["skill_id"]], skills_by_id, new_act=new_act))

    # Multi-stage part + new act: a new certified skill (adopted
    # from generation 7 onward, or carrying the current ruler's
    # certification mark -- the first certified capability after
    # the reset is adopted at generation 1 and must be usable as
    # the next part at once), used whole as a part, plus one
    # not-yet-owned act before or after it.  This is the presented
    # route by which a skill that was itself taken by reusing a
    # part becomes the part for the next capability -- including
    # a three-stage skill, which the old len==2 condition
    # excluded from ever being a part again.  An old part with no
    # certification proof is not presented this way and never
    # counts as cumulative proof.
    certified = [skill for skill in skills
                 if skill.get("certified")
                 and skill.get("form_acts")]
    multi_parts = [
        skill for skill in certified
        if len(skill["form_acts"]) >= 2
        and certified_part_is_new(skill)]
    for skill in multi_parts:
        form = list(skill["form_acts"])
        for new_act in unacquired:
            label = DOCUMENT_ACTS[new_act][0] + "（まだ持っていない行為）"
            add(_candidate(
                form + [new_act], [skill["description"], label],
                [skill["skill_id"]], skills_by_id, new_act=new_act,
                part_skill=skill))
            add(_candidate(
                [new_act] + form, [label, skill["description"]],
                [skill["skill_id"]], skills_by_id, new_act=new_act,
                part_skill=skill))

    # Multi-stage certified part + known act: the known x known
    # form of the route above.  Without it, a certified stock of
    # one multi-stage skill whose type-compatible new acts are
    # all degenerate (real machine 2026-12-27: one certified
    # missing->compare skill, infer degenerate in both
    # directions) presented no candidate at all, although
    # supplyable certified-part + known-act forms existed --
    # the entrance was structurally closed, not merely
    # unchosen.  Every certified multi-stage skill may be the
    # part here (not only generation 7 onward): this is the
    # known x known slot, it claims no cumulative proof by
    # itself, and certification still requires the part to
    # bite under the reproducibility ruler.  An old part keeps
    # the old-known reason burden (below).  The known act must
    # change the probe answers over the part alone, or it is
    # decoration on a form the part already performs.
    for skill in certified:
        form = list(skill["form_acts"])
        if len(form) < 2:
            continue
        part_answers = _probe_answers(form)
        for known_act in DOCUMENT_ACTS:
            if known_act not in owned:
                continue
            label = DOCUMENT_ACTS[known_act][0] + "（既知の行為）"
            for acts, labels in (
                    (form + [known_act],
                     [skill["description"], label]),
                    ([known_act] + form,
                     [label, skill["description"]])):
                if tuple(acts) in owned_forms:
                    continue
                if part_answers is not None \
                        and _probe_answers(acts) == part_answers:
                    continue
                candidate = _candidate(
                    acts, labels, [skill["skill_id"]], skills_by_id,
                    part_skill=skill)
                if candidate is not None:
                    candidate["known_act"] = known_act
                    add(candidate)

    # Two certified skills used whole, plain and with one
    # not-yet-owned act before, between or after them.  Until now
    # presentation only ever built one-part forms (single x
    # single, single/multi x new act), so once the certified
    # stock was mostly two- and three-stage skills and the
    # supplyable new acts were owned, no candidate existed at
    # all -- certified x certified composition was not merely
    # unchosen, it was unpresentable.  At least one part must be
    # a multi-stage part from generation 7 onward (single x
    # single is the known x known pair above, and an old or
    # unrecorded multi-stage part is not presented as cumulative
    # proof, as with the multi-stage part above); the other part
    # is any certified skill, single or multi-stage, with no
    # shape restriction beyond the chain cap and type matching.
    # The plain pair is the known x known form; the pair with a
    # new act is the growth form, because a task merely
    # connecting the parts is one the existing-skill judgement
    # already reproduces, so it needs the new element to be a
    # new capability.  Pair x bridge combinations multiply, and
    # each writable check probes the chain, so specs are
    # evaluated in a bounded, prioritised order (new-element
    # forms first, shorter before longer, least-recently-proposed
    # before repeated) and evaluation stops once enough of each
    # class is collected; the probe cache makes repeats cheap.
    multi_ids = {skill["skill_id"] for skill in multi_parts}
    specs = []
    for first in certified:
        for second in certified:
            if first["skill_id"] == second["skill_id"]:
                continue
            if first["skill_id"] not in multi_ids \
                    and second["skill_id"] not in multi_ids:
                continue
            form_first = list(first["form_acts"])
            form_second = list(second["form_acts"])
            variants = [(form_first + form_second, None,
                         [first["description"],
                          second["description"]])]
            for new_act in unacquired:
                label = (DOCUMENT_ACTS[new_act][0]
                         + "（まだ持っていない行為）")
                variants.extend((
                    ([new_act] + form_first + form_second, new_act,
                     [label, first["description"],
                      second["description"]]),
                    (form_first + [new_act] + form_second, new_act,
                     [first["description"], label,
                      second["description"]]),
                    (form_first + form_second + [new_act], new_act,
                     [first["description"],
                      second["description"], label])))
            for acts, new_act, labels in variants:
                if len(acts) > MAX_CHAIN_ACTS or tuple(acts) in owned_forms:
                    continue
                # Cheap rejections before the degeneracy probe:
                # adjacent identical acts and type mismatches are
                # returned at acceptance whatever the probe says.
                if any(a == b for a, b in zip(acts, acts[1:])):
                    continue
                if any(DOCUMENT_ACTS[a][2] != DOCUMENT_ACTS[b][1]
                       for a, b in zip(acts, acts[1:])):
                    continue
                generations = [
                    part.get("generation_acquired")
                    for part in (first, second)]
                specs.append((
                    new_act is None, len(acts),
                    recent.get(tuple(acts), 0),
                    -max([gen for gen in generations
                          if isinstance(gen, int)] or [-1]),
                    tuple(acts), acts, labels,
                    [first, second], new_act))
    specs.sort(key=lambda spec: spec[:5])
    # Evaluate pair shapes round-robin, not shortest-first to
    # exhaustion.  Adding supplyable texts->texts acts made the
    # shortest pair shape (two-stage x single x new act) valid in
    # bulk; a purely length-ordered probe budget then collected
    # only that shape and never reached two-stage x two-stage or
    # a three-stage part, although those forms were writable.
    # Within each shape the prioritised order above is kept.
    shape_groups = {}
    for spec in specs:
        shape = (spec[0], tuple(
            len(part["form_acts"]) for part in spec[7]))
        shape_groups.setdefault(shape, []).append(spec)
    shape_totals = {shape: len(queue)
                    for shape, queue in shape_groups.items()}
    specs = []
    shape_queues = list(shape_groups.values())
    while shape_queues:
        remaining = []
        for queue in shape_queues:
            specs.append(queue.pop(0))
            if queue:
                remaining.append(queue)
        shape_queues = remaining
    collected = {True: 0, False: 0}
    evaluated = {True: 0, False: 0}
    # Separate probe budgets per class: new-element specs are far
    # more numerous and mostly degenerate, and a shared budget
    # spent entirely on them never reached a plain pair at all.
    budgets = {True: 160, False: 80}
    targets = {True: 12, False: 6}
    # The class target is a floor, not a shape cap: keep probing
    # a shape that has produced no candidate yet (within the same
    # budget) even after the class target is met, so a shape whose
    # first few specs are degenerate is not silently absent.
    shape_evaluated = {shape: 0 for shape in shape_groups}
    shape_collected = {shape: 0 for shape in shape_groups}

    def class_done(key):
        if evaluated[key] >= budgets[key]:
            return True
        if collected[key] < targets[key]:
            return False
        return all(
            shape_collected[shape] > 0
            or shape_evaluated[shape] >= shape_totals[shape]
            for shape in shape_groups
            if (not shape[0]) == key)

    for spec in specs:
        if all(class_done(key) for key in (True, False)):
            break
        _plain, _stages, _recent, _gen, _key, acts, labels, \
            parts, new_act = spec
        key = new_act is not None
        shape = (_plain, tuple(
            len(part["form_acts"]) for part in parts))
        if evaluated[key] >= budgets[key]:
            continue
        if collected[key] >= targets[key] \
                and shape_collected[shape] > 0:
            continue
        evaluated[key] += 1
        shape_evaluated[shape] += 1
        candidate = _candidate(
            acts, labels, [part["skill_id"] for part in parts],
            skills_by_id, new_act=new_act, part_skills=parts)
        if candidate is not None \
                and tuple(acts) not in owned_forms:
            candidates.append(candidate)
            collected[new_act is not None] += 1
            shape_collected[shape] += 1

    # One candidate per form.  The same form reached through
    # different part skills is one choice wearing several names;
    # keep the strongest part claim the form can carry: more
    # certified parts first (a two-part candidate must not be
    # deduped away in favour of the same form naming one part),
    # then the part from the latest recorded generation.
    by_form = {}
    for candidate in candidates:
        key = tuple(candidate["form_acts"])
        generations = [
            skills_by_id[skill_id].get("generation_acquired")
            for skill_id in candidate["skill_ids"]
            if skill_id in skills_by_id]
        rank = (len(candidate["skill_ids"]),
                max([value for value in generations
                     if isinstance(value, int)] or [-1]))
        if key not in by_form or rank > by_form[key][0]:
            by_form[key] = (rank, candidate)
    candidates = [candidate for _rank, candidate in by_form.values()]

    # Forms proposed again and again go behind forms not yet tried:
    # the same deterministic top candidate every session is how the
    # same shape kept being proposed.  Counting recent proposals
    # (not results) rotates presentation toward new shapes without
    # forbidding any shape.  (recent was read above, where it also
    # prioritises which pair forms get probed.)
    knownness_rates = pair_knownness_rates(store)
    generations = {skill["skill_id"]: skill.get("generation_acquired")
                   for skill in skills}
    for candidate in candidates:
        candidate["recent_uses"] = recent.get(
            tuple(candidate["form_acts"]), 0)
        part_generations = [generations.get(skill_id)
                            for skill_id in candidate["skill_ids"]]
        candidate["part_generations"] = part_generations
        candidate["part_generation_certified"] = [
            skills_by_id[skill_id].get("generation_certified")
            if skill_id in skills_by_id else None
            for skill_id in candidate["skill_ids"]]
        # Reason burden only for old-parts-only known x known: a
        # new certified part (generation 7 or later, or carrying
        # the certification mark -- including the first certified
        # capability adopted at generation 1), or a not-yet-owned
        # act, exempts.  An unrecorded generation is not
        # positively old and does not trigger it.
        parts = [skills_by_id[skill_id]
                 for skill_id in candidate["skill_ids"]
                 if skill_id in skills_by_id]
        candidate["reason_burden"] = (
            "old_known_combination"
            if not candidate["includes_unacquired_act"]
            and not candidate.get("new_act")
            and parts
            and len(parts) == len(candidate["skill_ids"])
            and all(part_is_positively_old(part) for part in parts)
            else None)
        # Behavioural knownness measured by actually chaining this
        # pair on probe inputs in earlier prechecks (aggregate rate
        # only; None = unmeasured, never treated as known).  It
        # orders presentation and strengthens the reason burden;
        # it never returns a task by itself.
        candidate["knownness_rate"] = knownness_rates.get(
            tuple(candidate["skill_ids"]))

    def order_key(item):
        index, candidate = item
        # Exempt combinations before burdened old x old ones, and
        # combinations behaviourally less known before ones
        # already reproduced by chaining (unmeasured sits in the
        # middle: absence of measurement is not knownness), then
        # least-recently-proposed forms first.  Nothing is
        # forbidden; this is presentation order only.
        return (bool(candidate.get("reason_burden")),
                candidate["knownness_rate"]
                if candidate.get("knownness_rate") is not None
                else 0.5,
                candidate["recent_uses"],
                candidate.get("stages") or 0, index)

    ordered = [candidate for _index, candidate in sorted(
        enumerate(candidates), key=order_key)]
    new_candidates = [candidate for candidate in ordered
                      if candidate["includes_unacquired_act"]]
    known_candidates = [candidate for candidate in ordered
                        if not candidate["includes_unacquired_act"]]
    known_cap = limit // 3 if limit >= 3 else 0
    # The cap binds only when enough new-act candidates exist to
    # fill the rest of the presented slots; otherwise known x
    # known fills what new acts cannot.  When it binds, the known
    # slots are actually filled from the known pool (exempt
    # first, then burdened) rather than letting new-act
    # candidates crowd burdened combinations out of a long list
    # entirely: burdened is presented behind exempt, not hidden.
    cap_binds = len(new_candidates) >= max(0, limit - known_cap)
    if cap_binds:
        known_target = min(len(known_candidates), known_cap)
    else:
        known_target = min(len(known_candidates),
                           max(0, limit - len(new_candidates)))
    new_target = min(len(new_candidates),
                     max(0, limit - known_target))

    selected = []
    used_first, used_forms, used_acts = set(), set(), set()

    def take(candidate):
        selected.append(candidate)
        used_first.add(candidate["skills"][0])
        used_forms.add(tuple(candidate["form_acts"]))
        used_acts.update(candidate["form_acts"])

    def select_from(pool, target):
        # Greedy diversity: distinct first entries and distinct
        # forms first, deferred ones fill after.  Three candidates
        # sharing a first entry are one choice wearing three
        # names, and a form whose acts are all already presented
        # is the same neighbourhood, not a new direction.  A
        # burdened candidate never takes a slot while an exempt
        # candidate from the same pool is only diversity-deferred.
        start = len(selected)
        deferred = []
        for candidate in pool:
            if len(selected) - start >= target:
                break
            form = tuple(candidate["form_acts"])
            if candidate["skills"][0] in used_first \
                    or form in used_forms \
                    or set(form) <= used_acts:
                deferred.append(candidate)
                continue
            if candidate.get("reason_burden") and any(
                    not other.get("reason_burden")
                    for other in deferred):
                deferred.append(candidate)
                continue
            take(candidate)
        for candidate in deferred:
            if len(selected) - start >= target:
                break
            if tuple(candidate["form_acts"]) in used_forms:
                continue
            take(candidate)

    select_from(new_candidates, new_target)
    select_from(known_candidates, known_target)
    # Guaranteed presented slots, when such candidates exist: a
    # two-certified-parts candidate carrying a new element, and a
    # three-stage candidate.  They are the routes by which skills
    # taken by reusing parts become parts again, and diversity
    # deferral must not bury them behind shorter forms -- a
    # candidate that exists only in a longer internal list was
    # never presented to EVA at all.  Each replaces a selected
    # candidate of the same new/known class where possible, so
    # the allocation above is unchanged, and an already-guaranteed
    # candidate is never the one replaced.
    if limit >= 3 and selected:
        protected = set()

        def ensure(predicate):
            if any(predicate(candidate) for candidate in selected):
                protected.update(
                    id(candidate) for candidate in selected
                    if predicate(candidate))
                return
            wanted = next(
                (candidate for candidate in ordered
                 if predicate(candidate)
                 and candidate not in selected), None)
            if wanted is None:
                return
            if len(selected) < limit:
                selected.append(wanted)
            else:
                replaceable = [
                    index for index, candidate in enumerate(selected)
                    if id(candidate) not in protected]
                same_class = [
                    index for index in replaceable
                    if selected[index]["includes_unacquired_act"]
                    == wanted["includes_unacquired_act"]]
                pool = same_class or replaceable
                if not pool:
                    return
                selected[pool[-1]] = wanted
            protected.add(id(wanted))

        ensure(lambda candidate: len(candidate["skill_ids"]) >= 2
               and candidate["includes_unacquired_act"]
               and len(candidate.get("part_skill_ids") or []) >= 2)
        # The three-stage route specifically: one multi-stage
        # part whole plus a new act.  A two-part candidate that
        # happens to total three stages does not discharge it.
        ensure(lambda candidate: candidate.get("stages") == 3
               and candidate.get("part_form")
               and candidate["includes_unacquired_act"])
        ensure(lambda candidate:
               len(candidate.get("part_skill_ids") or []) >= 2)
        if limit >= 12:
            # A longer presented list must also show the pair
            # shapes themselves, not only the shortest pair:
            # plain certified x certified, two-stage x two-stage,
            # and a three-stage part used whole.  Without this,
            # bulk one-part candidates from a larger act catalogue
            # bury every longer pair beyond the presented list.
            def part_lengths(candidate):
                return tuple(
                    len(skills_by_id[skill_id]["form_acts"])
                    for skill_id in
                    candidate.get("part_skill_ids") or []
                    if skill_id in skills_by_id)

            ensure(lambda candidate:
                   len(candidate.get("part_skill_ids") or []) >= 2
                   and not candidate["includes_unacquired_act"])
            ensure(lambda candidate:
                   part_lengths(candidate) == (2, 2))
            ensure(lambda candidate:
                   len(candidate.get("part_skill_ids") or []) >= 2
                   and 3 in part_lengths(candidate))
    # Presentation order: new-act candidates head the list, so
    # the first form read -- and the draft default -- is one that
    # can grow; then exempt known x known, then burdened old x
    # old, each by behavioural knownness low to high and then by
    # least-recently proposed.
    selected.sort(key=lambda candidate: (
        not candidate["includes_unacquired_act"],
        bool(candidate.get("reason_burden")),
        candidate["knownness_rate"]
        if candidate.get("knownness_rate") is not None else 0.5,
        candidate["recent_uses"], candidate.get("stages") or 0))
    return selected[:limit]


def candidate_record(candidate):
    """Countable summary of one presented candidate.

    Form, parts and the new act only -- no material, no answer,
    nothing that steers beyond what was already presented.
    """
    candidate = candidate or {}
    acts = list(candidate.get("form_acts")
                or candidate.get("acts") or [])
    skill_ids = list(candidate.get("skill_ids") or [])
    return {
        "candidate_id": candidate.get("candidate_id")
        or candidate_id_for(acts, skill_ids),
        "form_acts": acts,
        "criterion_form": candidate.get("criterion_form")
        or (form_name(acts) if acts else ""),
        "skill_ids": skill_ids,
        "part_skill_ids": list(candidate.get("part_skill_ids")
                               or skill_ids),
        "stages": candidate.get("stages") or len(acts),
        "includes_unacquired_act": bool(
            candidate.get("includes_unacquired_act")
            or candidate.get("new_act")),
        "new_act": candidate.get("new_act"),
        "known_act": candidate.get("known_act"),
        "candidate_kind": candidate.get("candidate_kind")
        or "certified_part",
    }


def record_presentation(store, candidates, *, session_id=None,
                        stage=None, key=None, generated_count=None,
                        zero_reason=None):
    """Record the candidate list actually presented, or None.

    Presentation used to leave no record at all: the packet was
    rebuilt every turn and only the latest session-input receipt
    survived, without the candidates, so afterwards nobody could
    count what was presented, what EVA proposed from it, and what
    was accepted -- the funnel was reconstructed by guesswork.
    One operational row per presentation (keyed by the caller so
    a repeated receipt for the same model call overwrites rather
    than double-counts), carrying candidate_record summaries.

    A presentation opportunity that presented zero candidates is
    recorded too, with count 0: candidate generation returning
    nothing (or budget packing dropping everything generated)
    used to leave no trace, so a structurally closed entrance
    continued silently and the watch had nothing to conclude
    from.  ``generated_count`` separates the two: 0 means
    generation itself produced nothing; a positive count with
    presented count 0 means generated candidates never reached
    the model call.  Recording never blocks presentation:
    failures return None.
    """
    records = [candidate_record(candidate)
               for candidate in candidates or []
               if isinstance(candidate, dict)]
    if store is None:
        return None
    if generated_count is None:
        generated_count = len(records)
    from ..kernel import now, uid
    row = {
        "kind": "composite_candidate_presentation",
        "session_id": session_id,
        "stage": stage,
        "at": now(),
        "count": len(records),
        "generated_count": generated_count,
        "zero": not records,
        "zero_reason": (zero_reason if not records else None),
        "candidates": records,
    }
    row_key = key or ("composite-presentation:" + uid())
    try:
        store.put("operational", row_key, row)
    except Exception:
        return None
    return {**row, "id": row_key}


def candidate_funnel_counts(store):
    """Presented / proposed / accepted counts, by candidate form.

    Presented: composite_candidate_presentation rows (one per
    model call that actually carried the candidates).  Proposed:
    learning proposals recorded in session journals -- accepted
    preparations plus proposals returned at the gate, each by
    its act form.  Accepted: learning_preparation entries, the
    proposals that passed the gate.  ``matched_*`` counts only
    forms that were presented at some point, so a proposal EVA
    wrote without a presented candidate is visible as such
    instead of being silently credited to presentation.  This
    is counting only; it steers nothing.
    """
    presented = {}
    presentations = 0
    zero_presentations = 0
    generated_candidates = 0
    latest = None
    try:
        rows = store.rows(
            "operational", 1000,
            kind="composite_candidate_presentation")
    except Exception:
        rows = []
    for _key, row in rows or []:
        if not isinstance(row, dict):
            continue
        presentations += 1
        count = row.get("count")
        if not isinstance(count, int):
            count = len(row.get("candidates") or [])
        if count == 0:
            zero_presentations += 1
        generated = row.get("generated_count")
        generated_candidates += generated if isinstance(
            generated, int) else count
        at = str(row.get("at") or "")
        if latest is None or at >= latest[0]:
            latest = (at, count, generated if isinstance(
                generated, int) else count, row.get("zero_reason"))
        for record in row.get("candidates") or []:
            form = tuple(record.get("form_acts") or [])
            if form:
                presented[form] = presented.get(form, 0) + 1
    proposed = {}
    accepted = {}
    try:
        sessions = store.rows("operational", 1000,
                              kind="cognition_session")
    except Exception:
        sessions = []
    for _key, row in sessions or []:
        for entry in (row or {}).get("journal") or []:
            if entry.get("kind") == "learning_preparation":
                form = tuple(proposal_form_acts(
                    entry.get("task") or {}))
                if form:
                    proposed[form] = proposed.get(form, 0) + 1
                    accepted[form] = accepted.get(form, 0) + 1
            elif entry.get("status") == (
                    "already_covered_by_inherited_skill"):
                form = tuple(entry.get("form_acts") or [])
                if form:
                    proposed[form] = proposed.get(form, 0) + 1

    def total(counts, forms=None):
        return sum(count for form, count in counts.items()
                   if forms is None or form in forms)

    presented_forms = set(presented)
    return {
        "presentations": presentations,
        "zero_presentations": zero_presentations,
        "generated_candidates": generated_candidates,
        "latest_presentation": (
            {"at": latest[0], "count": latest[1],
             "generated_count": latest[2],
             "zero_reason": latest[3]} if latest else None),
        "presented_candidates": total(presented),
        "presented_forms": len(presented_forms),
        "proposed": total(proposed),
        "accepted": total(accepted),
        "matched_proposed": total(proposed, presented_forms),
        "matched_accepted": total(accepted, presented_forms),
        "by_form": {
            form_name(list(form)): {
                "presented": presented.get(form, 0),
                "proposed": proposed.get(form, 0),
                "accepted": accepted.get(form, 0),
            }
            for form in sorted(
                presented_forms | set(proposed), key=form_name)},
    }


def untrodden_map(store):
    """Map of owned, unacquired, tried and returned act forms.

    Evidence for choosing, with no ranking and no recommendation:
    acts are listed in catalogue order, forms in name order, and
    counts are facts about the record, not a score.  The catalogue
    is not a ceiling -- the map carries an explicit field for
    naming an act that is not in it, in EVA's own words.  What to
    learn stays EVA's decision; single with a reason passes as
    before, and acceptance and evaluation stay independent.
    """
    skills = inherited_skills(store)
    try:
        from .criterion_general import DOCUMENT_ACTS
    except Exception:
        DOCUMENT_ACTS = {}
    owned = owned_acts(skills)
    owned_entries = []
    for act, (name, _src, _dst) in DOCUMENT_ACTS.items():
        if act not in owned:
            continue
        owned_entries.append({
            "act": act, "name": name,
            "skill_ids": [skill["skill_id"] for skill in skills
                          if act in (skill.get("form_acts") or [])
                          or skill.get("act") == act]})
    unacquired_entries = [
        {"act": act, "name": name,
         "input_type": src, "output_type": dst}
        for act, (name, src, dst) in DOCUMENT_ACTS.items()
        if act not in owned]
    tried, failed = {}, {}
    try:
        rows = store.rows("operational", 200, kind="cognition_session")
    except Exception:
        rows = []
    for _key, row in rows or []:
        for entry in row.get("journal") or []:
            if entry.get("kind") == "learning_preparation":
                acts = tuple(proposal_form_acts(
                    entry.get("task") or {}))
                if acts:
                    tried[acts] = tried.get(acts, 0) + 1
            elif entry.get("status") == (
                    "already_covered_by_inherited_skill"):
                acts = tuple(entry.get("form_acts") or [])
                if acts:
                    failed[acts] = failed.get(acts, 0) + 1

    def form_entries(counts):
        return [{"form": form_name(acts), "form_acts": list(acts),
                 "count": counts[acts]}
                for acts in sorted(counts, key=form_name)]

    return {
        "owned_acts": owned_entries,
        "unacquired_acts": unacquired_entries,
        "tried_forms": form_entries(tried)[:24],
        # Forms returned at proposal time.  This is the failure the
        # record carries a form for; it is not a claim about
        # evaluation outcomes, which are recorded elsewhere.
        "failed_forms": form_entries(failed)[:24],
        "self_named_act": "",
        "note": ("未踏地図。順位付けも推奨もない:所有行為・未獲得行為・"
                 "試行済み形・返却された失敗形を並べただけであり、"
                 "どれを選ぶかはEVAの判断である。目録は上限ではない。"
                 "目録にない行為を自分で名指ししてよい:その場合は"
                 "self_named_actに自分の言葉で行為を書き、"
                 "learning_taskのoperation/criterionにも同じ言葉で"
                 "書くこと。受理と評価は独立側が決める。単体は理由を"
                 "説明すれば通る。命令ではなく既定の提示である。"),
    }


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
    listed = packet_value if isinstance(packet_value, list) else (
        (packet_value or {}).get("composite_candidates") or [])
    if isinstance(packet_value, dict) and not listed and not (
            packet_value.get("composite_draft")):
        # A whole packet with no candidates presented: no guide,
        # exactly as passing the empty candidate list behaved.
        # (Draft-only packets keep the generic guide, as the
        # [{}] placeholder callers used to pass.)
        return ""
    burden_guide = single_reason_guide(_packet_burden(packet_value))
    if listed and all(
            isinstance(candidate, dict)
            and candidate.get("candidate_kind") == "first_capability"
            for candidate in listed):
        forms = _candidate_forms(packet_value)
        example = ("「" + "」「".join(forms[:3]) + "」" if forms
                   else "資料系の行為を→でつないだ形")
        return (
            "いま認定済みの能力が1件もないため、認定済みスキルを"
            "部品として使う複合候補は提示できない。暫定・未認定の"
            "スキルを部品に挙げても複合にはならず単体として扱われる"
            "（部品として数えられるのは認定された能力だけ）。"
            "composite_candidatesにあるのは、最初の認定能力を目指す"
            "候補である:既存スキルが持っていない形の2段の鎖"
            f"（例:{example}）で、part_skill_idsは空であり複合の"
            "主張ではない。既定の次行動は、prepare_learningで"
            "この候補のcriterion_formの形か、自分で選んだ別の形の"
            "課題を提案すること。その提案は単体なので、"
            "learning_task.single_reasonに、認定済み部品がないため"
            "提示候補の形では複合として解けないことと、この課題で"
            "得たい新しい能力を、候補の形を挙げて新しく説明する"
            "こと。材料不足だけ・前に書いた理由と同じ理由では"
            "通らない。単一の行為だけの課題は既存の単体操作と"
            "等価と判定され認定されないため、2段以上の鎖か"
            "spec/1の式で、前段の出力が後段の入力になり最終の"
            "答えが前段だけでは決まらない形にすること。既に"
            "持っている能力と同じ形はデータセット名を変えても"
            "提案段階で返される。採用され、他の認定の門を全部"
            "通れば、最初の認定能力として部品なしで認定されうる。"
            "untrodden_mapの未獲得行為や、目録にない行為を自分で"
            "名指しする形を選んでもよい。" + burden_guide
            + "命令ではなく既定であり、"
            "何を学ぶかは自分で決める。日常の思考や対話を止める"
            "ものではない。")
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
            "多段材料が供給される（単体で再現できる組み合わせは理由"
            "付きで保持される。候補のcriterion_formが書ける形）。"
            "既に持っている能力と同じ形の提案は、データセット名を"
            "変えても形は同じで新しい能力にならないため、提案の"
            "段階で返される。候補の枠は、まだ持っていない行為を含む"
            "候補が最低2件、既知の行為同士の組み合わせは最大1件に"
            "割り当てられている（新しい行為の候補が足りる場合）。"
            "下書き（composite_draft）の既定も新しい行為入りの候補で"
            "ある。多段の既存スキルをそのまま部品にして新しい行為を"
            "1つ足した候補（part_skill_idに部品スキルのID、"
            "part_formにその形）も、認定済みスキル2件をそのまま"
            "部品として使い、まだ持っていない行為を前・間・後の"
            "どこかに含む候補（part_skill_idsに部品2件のID、"
            "part_formsにその形）も含まれる。部品をそのままつなぐ"
            "だけの形は既存スキル判定で再現できるため、新しい能力"
            "としては新しい行為を含む形を選ぶこと。部品として"
            "数えられるのは、"
            "part_skill_idsに挙げたスキルの形がcriterionの鎖の中に"
            "そのまま連続して入っている場合だけである。部品として"
            "数えられるのは能力として認定されたスキルだけで、"
            "暫定・未認定のスキルを部品に挙げても複合にはならず"
            "単体として扱われる。"
            "untrodden_map（未踏地図）には所有行為・未獲得行為・"
            "試行済み形・返却された失敗形が順位付けなしで並ぶ。"
            "目録は上限ではない:目録にない行為を自分で名指しして"
            "よく、その場合はuntrodden_mapのself_named_actと"
            "learning_taskのoperation/criterionに自分の言葉で書くこと。"
            "全体の形がどの既存スキルとも違う"
            "課題も返されない。ただし小操作（文字数・合計・整列などの"
            "基本操作）だけの単体・合成は、既存スキルを部品として"
            "使わずモデルが元からできる範囲なので、複合候補がある"
            "時は理由なしでは返される。資料系の行為・手順・判断を"
            "含む課題や、既存スキルの行為を含む2段はその対象では"
            "ない。"
            "複合では解けないことを説明すれば単体も通る。単体をやるごとに"
            "複合の勧めは強くなり、必要な理由も具体的になる。"
            "ただし直近の採用に複合があれば単体の理由は簡易でよい"
            "（負担は一方通行に重くならない）。既知の行為同士の複合でも、"
            "部品が認定の世代印のない古いスキルだけの場合は、なぜ既知の"
            "組み合わせでなければならないかをsingle_reasonに説明する"
            "こと。部品に認定済みで世代印のあるスキル（最初の認定能力を含む）を使う場合と、まだ持って"
            "いない行為を含む場合はその理由は要らない。"
            + burden_guide
            + "命令ではなく既定であり、何を学ぶかは自分で決める。"
            "日常の思考や対話を止めるものではない。")


def _first_candidate(packet_value):
    """Head composite candidate from a list, packet dict, or draft.

    A candidate including a not-yet-owned act heads the
    presentation whenever one is listed, so the candidate read
    first is one that can grow.
    """
    def head(listed):
        return next(
            (c for c in listed if isinstance(c, dict)
             and (c.get("includes_unacquired_act") or c.get("new_act"))),
            listed[0] if listed else None)

    if isinstance(packet_value, dict):
        if packet_value.get("skills"):
            return packet_value
        for key in ("composite_candidates", "candidates"):
            value = packet_value.get(key)
            if isinstance(value, list) and value:
                return head(value)
        draft = packet_value.get("composite_draft")
        if isinstance(draft, dict):
            return draft.get("composite_candidate") or draft
        return None
    if isinstance(packet_value, list) and packet_value:
        return head(packet_value)
    return None


def composite_draft(packet_value, intent=""):
    """Editable composite-task draft, as easy to send as the single draft.

    Form only: the part skill, its chain shape, and the
    declaration wording that makes the proposal recognisable as
    composite.  The default draft is a candidate including a
    not-yet-owned act whenever one is presented, so confirming the
    draft as shown grows instead of recombining owned acts.
    Dataset and what the combined task should achieve stay EVA's
    decision -- the intent text, when present, is EVA's own stated
    gap, and every field may be edited before sending.  Nothing is
    submitted by showing it.
    """
    candidate = _first_candidate(packet_value)
    listed = packet_value if isinstance(packet_value, list) else (
        (packet_value or {}).get("composite_candidates") or []
        if isinstance(packet_value, dict) else [])
    writable = [c for c in listed
                if isinstance(c, dict) and c.get("criterion_form")]
    if writable:
        candidate = next(
            (c for c in writable
             if c.get("includes_unacquired_act") or c.get("new_act")),
            writable[0])
    if not candidate or not candidate.get("skills"):
        return None
    first, second = (list(candidate["skills"]) + ["", ""])[:2]
    intent = " ".join(str(intent or "").split())
    acts = candidate.get("acts") or []
    first_capability = candidate.get(
        "candidate_kind") == "first_capability"
    if first_capability:
        # No certified part exists: the draft must not declare a
        # composite or name a provisional skill as a part.  It is
        # a single proposal aiming at the first certified
        # capability, with its reason stated against the presented
        # form; EVA edits the reason into its own words (a reused
        # reason does not buy a second single proposal).
        operation = (
            "「" + "」の後に「".join(candidate["skills"])
            + "」を組み合わせ、前段の出力を後段の入力にして"
            "課題を解く（認定済み部品がまだないため単体提案）")
    elif len(candidate.get("part_skill_ids") or []) >= 2:
        # Two certified skills used whole, with or without a new
        # act: name every segment in chain order (the labels are
        # already in that order), so the second part is not
        # silently dropped from the declaration.
        operation = (
            "「" + "」の後に「".join(candidate["skills"])
            + "」を組み合わせ、前段の出力を後段の入力にして"
            + f"{candidate.get('stages') or len(acts)}段の課題を解く"
            + ("（認定済みスキル2件をそのまま部品として使い、"
               "まだ持っていない行為を含む）"
               if candidate.get("new_act") else
               "（認定済みスキル2件をそのまま部品として使う）"))
    elif candidate.get("part_form"):
        # Multi-stage draft: the adopted skill whole as the part
        # (named by its id in part_skill_ids), plus one act before
        # or after it -- a not-yet-owned act, or a known act in
        # the known x known slot.  The part's own form stays
        # unchanged inside the chain.
        extra_act = candidate.get("new_act") or candidate.get(
            "known_act")
        part_label = first if acts and acts[-1] == extra_act \
            else second
        extra_label = second if part_label == first else first
        order = ("の後に" if part_label == first else "の前に")
        extra_kind = ("まだ持っていない行為"
                      if candidate.get("new_act") else "既知の行為")
        operation = (
            f"既存スキル「{part_label}」"
            f"（形「{candidate['part_form']}」をそのまま部品として使う）"
            f"{order}{extra_kind}「{extra_label}」を組み合わせ、"
            "前段の出力を後段の入力にして"
            f"{candidate.get('stages') or 3}段の課題を解く")
    elif candidate.get("new_act") and acts \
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
    # When supply can build chained material for this candidate,
    # the draft criterion is that exact form, so the draft is
    # sendable as a composite instead of only declaring one.
    criterion = candidate.get("criterion_form") or (
        f"複合課題:「{first}」と「{second}」の組み合わせで、"
        + (intent[:80] if intent else "不足を解消できるか")
        + "を判定する")
    # The draft reason must satisfy the heaviest burden (attempt
    # 4 onward: 60+ characters, 3+ clauses, candidate form and
    # shortfall in one clause), not only the first attempt: a
    # two-clause draft sent as shown was returned from the fourth
    # attempt onward however often EVA confirmed it.  EVA's own
    # stated intent is woven in so the reason is about this task;
    # reusing it near-verbatim for the next proposal still fails
    # the reuse ruler, as the note says.
    draft_reason = (
        f"提示候補「{criterion}」は認定済み部品がないため"
        "複合としては解けない。"
        "暫定スキルを部品に挙げても複合にはならず、"
        "部品を使った記録も付かない。"
        + (f"自分の不足「{intent[:48]}」を埋める最初の認定能力を"
           "目指し、この形の単体提案として選ぶ。"
           if intent else
           "最初の認定能力を目指す単体提案として、"
           "この形で得たい新しい能力を自分の言葉で書き足して選ぶ。")
        if first_capability else "")
    return {
        "learning_task": {
            "dataset": intent[:64],
            "operation": operation[:160],
            "criterion": criterion[:160],
            "input_type": candidate.get("input_type") or "texts",
            "output_type": candidate.get("output_type") or "text",
            "collection": "独立評価側の供給を待つ",
            "method": "",
            "single_reason": draft_reason,
            "part_skill_ids": [value for value in
                               candidate.get("skill_ids") or []
                               if value],
        },
        "composite_candidate": candidate,
        "same_shape_single_skill": candidate.get(
            "same_shape_single_skill"),
        "note": (("最初の認定能力を目指す単体提案の下書き。"
                  "認定済み部品がまだないため複合候補は提示できず、"
                  "part_skill_idsは空である。暫定スキルを部品に"
                  "挙げても複合にはならない。single_reasonの下書きは"
                  "試行4回目以降の負担（60字以上・3節以上）でも通る"
                  "形にしてあるが、自分の言葉に書き換えること"
                  "（前に受理された理由と類似度0.55以上の使い回しは"
                  "通らない）。datasetと課題の中身はEVAの判断で、"
                  "受理可否は独立評価側が決める。"
                  + (f"criterionの「{candidate['criterion_form']}」は"
                     f"供給可能な{candidate.get('stages') or 2}段の形で、"
                     "前段の出力行だけが後段の入力になる。"
                     if candidate.get("criterion_form") else ""))
                 if first_capability else
                 ("複合課題の下書き。datasetと課題の中身はEVAの判断で、"
                 "受理可否は独立評価側が決める。宣言文だけでは複合に"
                 "ならない:全体の形が既存スキル1件と同じでcriterionが"
                 "単体の種類に写像されると、供給材料も単体になり、その"
                 "スキルで再現できるため提案段階で返される。"
                 + (f"criterionの「{candidate['criterion_form']}」は"
                    f"供給可能な{candidate.get('stages') or 2}段の形で、"
                    "前段の出力行だけが後段の"
                    "入力になる。このまま送れるし、書き換えてもよい。"
                    if candidate.get("criterion_form") else
                    (candidate.get("criterion_form_note") or "")
                    + "criterionを→でつないだ2段以上の合成かspec/1の"
                    "式に書き直し、前段の出力が後段の入力になり最終の"
                    "答えが前段だけでは決まらない形にすること。")
                 + ("この候補は部品が認定の世代印のない古いスキルだけの"
                    "既知×既知なので、送る場合はsingle_reasonに"
                    "なぜ既知の組み合わせでなければならないかを"
                    "説明すること。認定済みで世代印のある部品か未獲得行為を"
                    "含む形に変えればその理由は要らない。"
                    if candidate.get("reason_burden") else "")
                 + "単体を選ぶ場合はsingle_reasonに複合では解けない"
                 "ことを説明する。")),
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
        if isinstance(packet_value, dict) and not (
                packet_value.get("composite_candidates")
                or packet_value.get("composite_draft")):
            return ""
        candidate = {}
    skills = candidate.get("skills") or []
    shape = candidate.get("shape") or ""
    lines = ["複合課題の書き方（課題を書く段階でも有効）:"]
    if candidate.get("candidate_kind") == "first_capability":
        lines.append(
            "この候補は最初の認定能力を目指す候補で、認定済み部品は"
            "まだない。learning_task.part_skill_idsは空のままにし、"
            "暫定スキルを部品に挙げないこと（複合にはならない）。"
            "提案は単体なのでsingle_reasonに、認定済み部品がない"
            "ため提示候補の形では複合として解けないことと、得たい"
            "新しい能力を候補の形を挙げて新しく説明すること。")
    if skills:
        lines.append("候補1件:「" + "」の後に「".join(skills) + "」"
                     + (f"（形 {shape}）" if shape else "") + "。")
    lines.append(
        "splitはtextをtextsに分ける変換、first_textはtextsの先頭を"
        "textにする変換で、スキル間の型をつなぐ。")
    if skills:
        lines.append(
            "記入例: learning_task.operationに「『"
            + "』の後に『".join(skills)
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
    if len(candidate.get("part_skill_ids") or []) >= 2:
        lines.append(
            f"この候補は{candidate.get('stages') or ''}段である:"
            "認定済みスキル2件（形「"
            + "」「".join(candidate.get("part_forms") or [])
            + "」）をそのまま部品として使う"
            + ("。まだ持っていない行為を含む形であり、部品を"
               "そのままつなぐだけでは既存スキル判定で再現できる"
               if candidate.get("new_act") else "")
            + "。learning_task.part_skill_idsに部品2件のID「"
            + "」「".join(candidate["part_skill_ids"])
            + "」を挙げること。部品として数えられるのは、それぞれの"
            "形がcriterionの鎖の中にそのまま連続して入っている"
            "場合だけである。")
    elif candidate.get("part_form"):
        lines.append(
            f"この候補は{candidate.get('stages') or 3}段である:"
            "既存スキル（形「"
            + str(candidate["part_form"])
            + "」）をそのまま部品として使い、"
            + ("新しい行為を1つ足す。"
               if candidate.get("new_act")
               else "既知の行為を1つ組み合わせる。")
            + "learning_task.part_skill_idsに部品スキルのID「"
            + str(candidate.get("part_skill_id") or "")
            + "」を挙げること。部品として数えられるのは、その形が"
            "criterionの鎖の中にそのまま連続して入っている場合だけ"
            "である。")
    if candidate.get("criterion_form"):
        lines.append(
            "この候補はcriterionに「" + candidate["criterion_form"]
            + "」と書けば、前段の出力行だけが後段の入力になる"
            + f"{candidate.get('stages') or 2}段材料が供給される。")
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
        "criterionが→の多段の形ならそのまま複合として供給される。"
        "宣言文のままでは上記の理由で返されることがある。"
        "proposal_return_reasonがあれば、それが直近の提案返却理由で"
        "（recent_outcomesから落ちても残る）、同じ単体提案を"
        "繰り返さず、複合に切り替えるかsingle_reasonに複合では"
        "解けないことを新しく説明すること。"
        + (f"いま単体で提案すると{_packet_burden(packet_value)['next_attempt']}回目の"
           f"試行で、single_reasonは"
           f"{_packet_burden(packet_value)['min_length']}字以上・"
           f"{_packet_burden(packet_value)['min_clauses']}節以上、"
           "候補名/形と不足表現を同じ節に書き、類似度0.55以上の"
           "使い回しは通らない（物差しの全体は複合案内の通り）。"
           if _packet_burden(packet_value) else
           "single_reasonの物差し（試行回数で変わる長さ・節数、"
           "候補名/形と不足表現を同じ節に書くこと、類似度0.55"
           "以上の使い回し不可）は複合案内の通り。")
        + "命令ではなく既定で、何を学ぶかは自分で決める。"
        "単体も説明できれば通る。")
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
    chain in which an inherited skill's whole form appears
    unchanged, as a contiguous run of stages, so the supplied
    material's stages correspond to that skill used as a part.
    For a single-act skill that is its act appearing in the chain;
    for a two-stage skill both of its acts must appear adjacent
    and in order -- naming that skill for a chain containing only
    its first act binds nothing, because the skill as adopted is
    not what the chain performs.  Naming part_skill_ids alone
    does not bind anything either: a named id counts only when it
    is inherited and its form matches the chain this way, and
    only named ids that match are recorded as the intended parts.
    Declaration wording, a new type shape, and a chain of small
    operations bind no part.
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
    def binds(skill):
        form = list(skill.get("form_acts") or [])
        if not form and skill.get("act"):
            form = [skill["act"]]
        if not form or len(form) > len(acts):
            return False
        return any(acts[index:index + len(form)] == form
                   for index in range(len(acts) - len(form) + 1))

    # An uncertified part does not make a proposal composite:
    # only certified capabilities bind as parts.  Naming an
    # uncertified skill is reported so the return reason can say
    # why it counted as single.
    binding = [skill for skill in skills
               if skill.get("certified") and binds(skill)]
    uncertified_binding = [skill for skill in skills
                           if not skill.get("certified")
                           and binds(skill)]
    named = [str(value) for value in task.get("part_skill_ids") or []
             if isinstance(value, str)]
    if named:
        # Id agreement: only the named skills whose whole form the
        # chain actually contains are the parts.  A named id that
        # does not match, or is not inherited, binds nothing, and
        # unnamed binding skills are not claimed as intended parts.
        bound_ids = [skill_id for skill_id in named
                     if any(skill["skill_id"] == skill_id
                            for skill in binding)]
        return {"bound": bool(acts and bound_ids), "acts": acts,
                "part_skill_ids": bound_ids,
                "uncertified_part_skill_ids": [
                    skill_id for skill_id in named
                    if any(skill["skill_id"] == skill_id
                           for skill in uncertified_binding)]}
    bound_ids = [skill["skill_id"] for skill in binding]
    return {"bound": bool(acts and bound_ids), "acts": acts,
            "part_skill_ids": bound_ids,
            "uncertified_part_skill_ids": [
                skill["skill_id"] for skill in uncertified_binding]}


def intended_part_skill_ids(store, session=None, task=None):
    """Certified parts named at proposal acceptance, for execution.

    Acceptance records the bound certified parts as
    ``intended_parts`` on the session journal, and the supply
    request keeps the proposal's ``part_skill_ids`` -- but neither
    was ever read back, so learning execution searched the whole
    inherited catalogue without knowing which parts the composite
    claim rested on.  This is the read-back: the latest journal
    record wins, then the session's saved preparation, then the
    request task, each re-checked through proposal_parts so only
    parts still inherited, certified, and bound by the chain are
    passed on.  A part that lost certification or inheritance in
    the meantime is dropped here, and the claim record downstream
    shows the shorter list it actually bound.
    """
    candidates = []
    if isinstance(session, dict):
        for entry in reversed(session.get("journal") or []):
            if isinstance(entry, dict) and entry.get("intended_parts"):
                candidates.append((entry.get("task") or task,
                                   entry["intended_parts"]))
                break
        preparation = session.get("learning_preparation")
        if isinstance(preparation, dict) and \
                preparation.get("part_skill_ids"):
            candidates.append((preparation,
                               preparation["part_skill_ids"]))
    if isinstance(task, dict) and task.get("part_skill_ids"):
        candidates.append((task, task["part_skill_ids"]))
    for source, named in candidates:
        probe = dict(source or task or {})
        probe["part_skill_ids"] = list(named)
        bound = proposal_parts(store, probe)["part_skill_ids"]
        if bound:
            return bound
    return []


def pair_knownness_rates(store):
    """Measured behavioural knownness per ordered skill pair.

    Reads the aggregate rates recorded by the pre-learning check
    (skill_precheck.behavioral_knownness.pair_rates: the pair was
    actually chained on probe inputs and this fraction of probe
    answers was reproduced exactly).  Probe inputs and answers are
    never in those records.  The highest measured rate per pair is
    kept.  Unmeasured pairs are absent, not zero and not known.
    Used for candidate presentation order and reason-burden
    strength only; never as a return gate.
    """
    rates = {}
    if store is None:
        return rates
    try:
        # Every recorded measurement, not a newest-200 window: a
        # pair measured earlier must not fall out of presentation
        # ordering merely because newer results arrived.
        rows = store.rows("learning_results", 1000000)
    except Exception:
        return rates
    for _key, row in rows or []:
        if not isinstance(row, dict):
            continue
        knownness = ((row.get("skill_precheck") or {})
                     .get("behavioral_knownness") or {})
        for entry in knownness.get("pair_rates") or []:
            if not (isinstance(entry, (list, tuple))
                    and len(entry) == 3
                    and isinstance(entry[2], (int, float))):
                continue
            pair = (str(entry[0]), str(entry[1]))
            rates[pair] = max(rates.get(pair, 0.0), float(entry[2]))
    return rates


def old_known_combination(store, task, acceptance=None,
                          check_acceptance=True):
    """Known x known composite whose parts are all old skills.

    Structural judgement, not wording: the proposal's act form has
    at least two acts, every act is performed by an inherited skill
    (no not-yet-owned act), and for every act every inherited skill
    performing it was acquired at generation
    OLD_PART_GENERATION_MAX or earlier.  Using a generation-7-or-
    later part, including a new act, or a part with unrecorded
    generation exempts the proposal.  Such a proposal is not
    banned: it passes with a reason explaining why the known x
    known combination is necessary (old_known_reason_check), the
    same explain-or-switch shape as single.  A form already owned
    is judged earlier by same_form_covered and never reaches here.
    """
    task = task or {}
    if check_acceptance and acceptance is None:
        try:
            from .session_prompt import criterion_acceptance
            acceptance = criterion_acceptance(task)
        except Exception:
            acceptance = None
    if check_acceptance and acceptance is not None and \
            acceptance.get("status") != "criterion_triple_authorized":
        return None
    acts = proposal_form_acts(task, acceptance)
    if len(acts) < 2:
        return None
    skills = inherited_skills(store)
    # A part the proposal actually names that is not positively
    # old -- new certified (including the first certified
    # capability at generation 1), generation 7 or later, or
    # unrecorded generation -- exempts it: that is the candidate
    # EVA was shown, and presentation and gate must agree.
    named = [skill for skill in skills
             if skill["skill_id"] in {
                 str(value) for value in
                 task.get("part_skill_ids") or []}
             and skill.get("act") in acts]
    if any(not part_is_positively_old(skill) for skill in named):
        return None
    # Uncertified parts do not form a composite at all; such a
    # proposal is single and is judged by noncumulative_task.
    if any(not skill.get("certified") for skill in skills
           if skill.get("act") in acts):
        # Only when no certified skill performs these acts.
        if not all(any(skill.get("certified")
                       and skill.get("act") == act
                       for skill in skills) for act in acts):
            return None
    parts = []
    for act in acts:
        # A part performing this act is a skill whose whole form
        # is that act; a composite skill merely starting with the
        # act does not perform it alone.  Only when no such skill
        # exists does a composite containing the act count as the
        # (known) way EVA owns it.
        options = [skill for skill in skills
                   if list(skill.get("form_acts") or []) == [act]]
        if not options:
            options = [skill for skill in skills
                       if act in (skill.get("form_acts") or [])]
        if not options:
            return None  # a not-yet-owned act: exempt
        if any(not part_is_positively_old(skill)
               for skill in options):
            return None  # a newer (or unrecorded) part can be used
        parts.append(max(options,
                         key=lambda skill:
                         skill["generation_acquired"]))
    part_ids = [skill["skill_id"] for skill in parts]
    return {"description": form_name(acts),
            "old_known_combination": True,
            "form_acts": list(acts),
            "form": form_name(acts),
            "part_skill_ids": part_ids,
            "part_descriptions": [skill["description"]
                                  for skill in parts],
            "part_generations": [skill["generation_acquired"]
                                 for skill in parts],
            "knownness_rate": pair_knownness_rates(store).get(
                tuple(part_ids)),
            "effective_shape": list(
                effective_shape(task, acceptance)),
            "canonical_criterion": _canonical_criterion(
                task, acceptance)}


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
               for candidate in candidates) \
            and not inherited_skills(store):
        # No skills at all: nothing to be composite with, and no
        # uncertified part is being passed off as composite.
        # When skills exist but none is certified, a proposal
        # using one is single and still needs its reason; the
        # reason check waives naming a candidate that does not
        # exist, so the first certified capability stays reachable
        # by a reasoned single proposal.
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
            "uncertified_part_skill_ids":
                parts.get("uncertified_part_skill_ids") or [],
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
    # A real composite of only old parts still binds parts, so
    # noncumulative_task would pass it silently; the reason burden
    # for old x old known combinations applies instead.  Newer
    # parts and new acts are exempt inside the check.
    covered = old_known_combination(store, task, acceptance)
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
                # An old x old combination return is not a single
                # attempt and must not escalate the single burden.
                if entry.get("return_kind") == (
                        "old_known_combination"):
                    continue
                count += 1
            elif entry.get("kind") == "learning_preparation":
                proposed = entry.get("task") or {}
                if not str(proposed.get("single_reason")
                           or "").strip():
                    continue
                if store is not None and old_known_combination(
                        store, proposed, check_acceptance=False):
                    continue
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
        # Every inherited skill is a possible composite part, so a
        # reason naming one and stating its shortfall explains
        # against the composite route even when that skill's own
        # chains are not among the presented candidates (their
        # forms may be unwritable).  Presentation filtering must
        # not silently tighten the single-reason return condition.
        references.extend(skill["description"]
                          for skill in inherited_skills(store))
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


def single_burden_decay(store):
    """How much recent composite adoptions lighten the single burden.

    The single-reason escalation used to be a one-way ratchet:
    every single attempt made the next reason harder forever, even
    after composite growth resumed.  Now the most recent adoptions
    count the other way: among the latest three adopted results,
    each adoption that actually used at least two inherited skills
    as parts including a new certified part (generation 7 or
    later, or carrying the certification mark) lightens the
    required single reason by one step.  An adoption using only
    old parts with no certification proof does not count -- that
    record is
    not proof of cumulative growth -- and neither does a single
    adoption, so the decay expires as newer adoptions arrive
    instead of accumulating without bound.
    """
    if store is None:
        return 0
    new_parts = {skill["skill_id"]
                 for skill in inherited_skills(store)
                 if certified_part_is_new(skill)}
    try:
        rows = store.rows("learning_results", 200)
    except Exception:
        return 0
    adopted = []
    for _key, row in rows or []:
        if not isinstance(row, dict) \
                or row.get("status") != "adopted":
            continue
        used = row.get("used_skills")
        if not isinstance(used, list):
            continue
        adopted.append(used)
        if len(adopted) >= 3:
            break
    decay = 0
    for used in adopted:
        if len(used) < 2:
            continue
        if any(str(skill_id) in new_parts for skill_id in used):
            decay += 1
    return decay


def effective_single_attempt(attempt, store=None):
    """Single-attempt escalation after recent-composite decay."""
    return max(1, int(attempt or 1) - single_burden_decay(store))


def single_reason_burden(store, row, task=None):
    """What the next single proposal's reason must satisfy.

    The attempt count the gate will use for a proposal written
    now (prior single attempts across sessions + 1), the
    decay-adjusted attempt, and the length/clause minimums for
    it -- carried in the packet so EVA writes against the actual
    ruler, not a guess.  Fail open to the first-attempt ruler.
    """
    try:
        next_attempt = single_attempt_count(store, row, task or {}) + 1
    except Exception:
        next_attempt = 1
    effective = effective_single_attempt(next_attempt, store)
    min_length, min_clauses = single_reason_requirements(effective)
    return {"next_attempt": next_attempt,
            "effective_attempt": effective,
            "min_length": min_length,
            "min_clauses": min_clauses}


def proposal_return_reason(store, row):
    """Latest proposal return reason, across sessions, or None.

    Return feedback used to reach EVA only through
    ``recent_outcomes`` (the last five journal entries of its own
    session): once newer entries pushed it out, or the next
    proposal was written in another session, EVA repeated the
    returned proposal without ever reading why.  This carries
    the latest return summary until a proposal is accepted after
    it, whichever session wrote either.  Summary only -- the
    full detail stays in the journal.
    """
    journals = [((row or {}).get("id"), (row or {}).get("journal")
                 or [])]
    if store is not None:
        try:
            for _key, other in store.rows(
                    "operational", 200, kind="cognition_session"):
                if other.get("id") != (row or {}).get("id"):
                    journals.append((other.get("id"),
                                     other.get("journal") or []))
        except Exception:
            pass
    latest_return = None
    latest_accepted_at = ""
    for session_id, journal in journals:
        for entry in journal:
            if not isinstance(entry, dict):
                continue
            at = str(entry.get("at") or "")
            if entry.get("kind") == "learning_preparation":
                latest_accepted_at = max(latest_accepted_at, at)
            elif entry.get("status") == (
                    "already_covered_by_inherited_skill") \
                    and entry.get("summary"):
                candidate = (at, str(session_id or ""), entry)
                if latest_return is None or candidate[:2] >= \
                        latest_return[:2]:
                    latest_return = candidate
    if latest_return is None or \
            latest_return[0] < latest_accepted_at:
        return None
    entry = latest_return[2]
    return {"summary": str(entry["summary"])[:320],
            "at": latest_return[0],
            "repeat_count": entry.get("repeat_count"),
            "return_kind": entry.get("return_kind"),
            "note": ("直近の提案返却理由。recent_outcomesから落ちても"
                     "ここに残る。同じ提案を繰り返さず、複合に"
                     "切り替えるかsingle_reasonの物差しに沿って"
                     "新しく説明すること。")}


# Broad necessity vocabulary for the old x old reason: the reason
# must say why this known combination is necessary (or what a
# newer part / new act would fall short on), in any wording.  The
# burden trigger itself is structural (part generations and acts);
# this only checks the explanation actually addresses necessity,
# mirroring the composite-shortfall check for single.
_OLD_KNOWN_NECESSITY = (
    "必要", "でなければ", "なければならない", "でないと",
    "置き換え", "代わり", "新しい行為", "未獲得", "世代",
    "解け", "でき", "届か", "不足", "欠け", "失", "保て",
    "残せ", "表せ", "扱え", "区別でき", "判定でき", "限界",
    "cannot", "must", "necessary", "instead", "missing",
    "fails", "unable",
)


def old_known_reason_check(task, covered, store=None, row=None):
    """Whether an old x old combination carries its reason.

    The reason (written in single_reason, the proposal's reason
    field) must reference a part or the form and explain why the
    known x known combination is necessary -- why a generation-7-
    or-later part or a not-yet-owned act does not serve instead.
    It must not restate the task or reuse a reason that already
    bought an earlier proposal.  Strength follows behavioural
    knownness: when chaining these parts already reproduces most
    probe answers, a more specific reason (more substance, more
    distinct points) is required; unmeasured or low knownness
    keeps the reason simple.  With such a reason the proposal
    passes; the combination itself is never banned.
    """
    task = task or {}
    covered = covered or {}
    reason = " ".join(str(task.get("single_reason") or "").split())
    if not reason:
        return False
    for field in ("operation", "criterion", "dataset"):
        other = " ".join(str(task.get(field) or "").split())
        if other and (reason == other or reason in other):
            return False
    references = list(covered.get("part_descriptions") or [])
    if covered.get("form"):
        references.append(covered["form"])
    references.extend(form_name([act])
                      for act in covered.get("form_acts") or [])
    explained = False
    for clause in _reason_clauses(reason) or [reason]:
        lowered = clause.lower()
        if (any(ref and ref.lower() in lowered
                for ref in references)
                and any(mark in lowered
                        for mark in _OLD_KNOWN_NECESSITY)):
            explained = True
            break
    if not explained:
        return False
    for prior in prior_single_reasons(store, row):
        if _reason_similarity(reason, prior) >= REASON_REUSE_SIMILARITY:
            return False
    rate = covered.get("knownness_rate")
    if rate is None and store is not None:
        rate = pair_knownness_rates(store).get(
            tuple(covered.get("part_skill_ids") or []))
    if isinstance(rate, (int, float)) and rate >= 0.8:
        return len(reason) >= 30 and len(_reason_clauses(reason)) >= 2
    return len(reason) >= 8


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
    # Recent composite adoptions decay the escalation, so the
    # burden is not a one-way ratchet (see single_burden_decay).
    # The length/clause ruler is single_reason_requirements, the
    # same one the guide and return feedback state to EVA.
    attempt = effective_single_attempt(attempt, store)
    min_length, min_clauses = single_reason_requirements(attempt)
    if attempt >= 2:
        return len(reason) >= min_length and \
            len(clauses) >= min_clauses
    return len(reason) >= min_length


def composite_recommendation(store, attempt):
    """Escalating composite recommendation shown on each single attempt."""
    candidates = composite_candidates(store, limit=12)
    candidate = (candidates[(attempt - 1) % len(candidates)]
                 if candidates else None)
    if candidate and candidate.get(
            "candidate_kind") == "first_capability":
        detail = (
            "認定済み部品がまだないため複合候補は提示できない。"
            "最初の認定能力を目指す候補を1つ示す:「"
            + str(candidate.get("criterion_form") or "")
            + "」（part_skill_idsは空で、単体提案として"
            "single_reasonに認定済み部品がないため複合として"
            "解けないことを候補の形を挙げて説明すること）。")
        return {"detail": detail, "composite_candidate": candidate}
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


def _next_reason_ruler(store, attempt):
    """(detail, summary) ruler text for the next single proposal.

    ``attempt`` is the returned proposal's number; this return is
    recorded, so the next single proposal is attempt + 1 and is
    judged at that burden.  Stating only "write a reason" left
    EVA guessing the length, clause count, same-clause condition
    and reuse similarity the gate actually measures.
    """
    next_attempt = attempt + 1
    effective = effective_single_attempt(next_attempt, store)
    min_length, min_clauses = single_reason_requirements(effective)
    detail = (
        f"次に単体で提案する時は{next_attempt}回目の試行"
        f"（負担計算では{effective}回目）で、single_reasonは"
        f"{min_length}字以上・{min_clauses}節以上が要る"
        "（節は「。」や「、」で区切られた4字以上の部分）。"
        "提示候補のスキル名かcriterion_formと「解けない・不足・"
        "届かない」等の不足表現は同じ節の中に書くこと。"
        "前に受理された理由と類似度0.55以上の使い回しも"
        "通らない。過去の理由は提示されないので、この課題固有の"
        "不足や事情を入れて大きく書き換えること。")
    summary = (
        f"次回{next_attempt}回目（負担{effective}回目）は"
        f"{min_length}字以上・{min_clauses}節以上、候補名/形と"
        "不足表現を同じ節に、類似度0.55以上の使い回し不可。")
    return detail, summary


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
    effective = effective_single_attempt(attempt, store)
    recommendation = composite_recommendation(store, effective)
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
    if effective < attempt:
        detail += ("直近の採用に複合があるため、単体の理由負担は"
                   "軽くなっている。説明は簡易でよい。")
    if effective >= 4:
        detail += (f"同じ形の単体提案は{attempt}回目である。"
                   "説明は、提示された複合候補では解けない根拠と、"
                   "既存能力との違いと、単体で得られる新しい能力の"
                   "3点を具体的に書くこと。"
                   "説明できないなら複合課題を提案すること。")
    elif effective >= 2:
        detail += (f"同じ形の単体提案は{attempt}回目である。"
                   "説明は、提示された複合候補では解けない根拠を添えて"
                   "具体的に書くこと。")
    else:
        detail += "説明は一文で書くこと。"
    ruler_detail, ruler_summary = _next_reason_ruler(store, attempt)
    detail += ruler_detail
    detail += "命令ではなく、何を学ぶかは自分で決める。"
    # Short summary carried into the next packet (brief() truncates
    # the full detail away): why it was returned and the two ways
    # through, so EVA can actually read the reason next turn.
    summary = (f"単体提案{attempt}回目を返却: 既存能力「"
               + str(covered["description"]) + "」で既にできる形。"
               "複合課題に切り替えるか、learning_task.single_reasonに"
               "提示された複合候補では解けないことを新しく説明すること"
               "（材料不足だけ・同じ理由の使い回しは通らない）。"
               + ruler_summary)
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
    ruler_detail, ruler_summary = _next_reason_ruler(store, attempt)
    detail += ruler_detail
    detail += recommendation["detail"]
    summary = (f"複合宣言の提案{attempt}回目を返却: 宣言だけでは材料は"
               "2段にならず、" + mapped + "既存能力「"
               + str(covered["description"])
               + "」で再現できる。criterionを→の2段以上の合成か"
               "spec/1の式に書き直し、前段の出力が後段の入力で最終の"
               "答えが前段だけでは決まらない形にすること。単体でよい"
               "ならsingle_reasonに複合では解けないことを説明すること。"
               + ruler_summary)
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
    elif covered.get("uncertified_part_skill_ids"):
        why = ("この課題が部品に挙げた既存スキルはまだ能力として"
               "認定されていないため、複合としては数えず単体として"
               "扱う。認定された能力だけが部品になる。単体で学ぶ"
               "理由を書くか、認定済み部品を使う複合に変えること。")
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
    ruler_detail, ruler_summary = _next_reason_ruler(store, attempt)
    detail += ruler_detail
    detail += recommendation["detail"]
    summary = (f"部品を使わない提案{attempt}回目を返却: "
               + ("小操作だけで既存スキルを部品に使っていない。"
                  if covered.get("primitive_only")
                  else "既存スキルを部品に使っていない。")
               + "複合候補のcriterion_formで既存スキルの行為を含む"
               "2段に書き直すか、single_reasonに提示候補のスキル名を"
               "挙げてその複合では解けないことを新しく説明すること"
               "（材料不足だけ・同じ理由の使い回しは通らない）。"
               + ruler_summary)
    return {"detail": detail, "summary": summary[:320],
            "repeat_count": attempt,
            "composite_candidate": recommendation["composite_candidate"]}


def old_known_return_feedback(store, row, task, covered):
    """Return message for an old-parts-only known x known composite.

    Honest about why: the combination itself is not banned and may
    be exactly right, but every part is a generation-6-or-earlier
    skill and no new act is included, so adopting it would record
    reuse of only the old stock, not cumulative growth on what was
    acquired since.  The ways through: explain in single_reason
    why this known combination is necessary (why a newer part or
    a not-yet-owned act does not serve), or switch a part to a
    generation-7-or-later skill / include a new act, which needs
    no such reason.  When chaining these parts already reproduces
    most probe answers behaviourally, that is stated and the
    reason must be more specific.
    """
    candidates = [c for c in composite_candidates(store, limit=12)
                  if c.get("criterion_form")
                  and not c.get("reason_burden")]
    exempt = candidates[0] if candidates else None
    parts = "」「".join(covered.get("part_descriptions") or [])
    generations = "・".join(
        f"世代{gen}" for gen in covered.get("part_generations") or [])
    rate = covered.get("knownness_rate")
    known = ""
    if isinstance(rate, (int, float)):
        known = (f"この部品の組み合わせは、試し入力で既に"
                 f"{rate:.0%}の答えを再現できることが測れている。"
                 + ("既にできる組み合わせに近いため、理由は根拠を"
                    "添えて具体的に書くこと。"
                    if rate >= 0.8 else ""))
    detail = ("既知の行為同士の複合提案を返却する。形「"
              + str(covered.get("form") or "")
              + "」の部品「" + parts + "」は" + generations
              + "の古いスキルだけで、認定済みで世代印のあるスキルも、まだ"
              "持っていない行為も含んでいない。このまま採用されても、"
              "古い部品を使った記録にはなっても、身につけた能力を"
              "使って次の能力を取る累積成長の証明にはならないため、"
              "提案の段階で理由を求める。組み合わせ自体は禁止では"
              "ない:learning_task.single_reasonに、部品名を挙げて、"
              "なぜ既知の組み合わせでなければならないか（認定済みで世代印のある"
              "部品や未獲得行為ではなぜ足りないか）を新しく説明すれば"
              "この提案も通る。前に書いた理由と同じ・似た理由は"
              "通らない。部品の片方を認定済みで世代印のあるスキルに変えるか、"
              "まだ持っていない行為を含む形にすれば、その理由は"
              "要らない"
              + (f"（理由の要らない候補の形:「"
                 f"{exempt['criterion_form']}」）" if exempt else "")
              + "。" + known
              + ("理由の物差し:部品名か形と「必要・でなければ・"
                 "不足」等の必要表現を同じ節に書き、"
                 + ("既にできる組み合わせに近いため30字以上・"
                    "2節以上が要る。"
                    if isinstance(rate, (int, float))
                    and rate >= 0.8 else "8字以上が要る。")
                 + "前に受理された理由と類似度0.55以上の使い回しは"
                 "通らない（過去の理由は提示されない）。")
              + "命令ではなく、何を学ぶかは自分で決める。"
              "日常の思考や対話を止めるものではない。")
    summary = ("古い部品だけの既知×既知の複合を返却: 形「"
               + str(covered.get("form") or "") + "」の部品は"
               + generations + "だけで、累積成長の証明にならない。"
               "single_reasonになぜ既知の組み合わせでなければ"
               "ならないかを新しく説明するか、認定済みで世代印のある部品か"
               "未獲得行為を含む形に変えること（その場合は理由不要）。"
               + ("理由は部品名/形と必要表現を同じ節に、"
                  + ("30字以上・2節以上、" if isinstance(
                      rate, (int, float)) and rate >= 0.8
                     else "8字以上、")
                  + "類似度0.55以上の使い回し不可。"))
    return {"detail": detail, "summary": summary[:320],
            "repeat_count": 1,
            "composite_candidate": exempt}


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
