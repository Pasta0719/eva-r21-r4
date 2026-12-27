"""Certified x certified presentation when new acts are exhausted.

Real machine shape (2026-12-27): nine certified skills,
generations 7-15, one single-act skill and the rest two- to
three-stage document forms; every supplyable fact-table act is
already owned (summarize and select among them) and the acts
left unacquired are the text-input ones, which were degenerate
or type-mismatched in every chain.  Presentation built only
one-part forms, three-stage skills could never be parts again,
and the presented candidate list was empty -- certified x
certified composition was unpresentable, not merely unchosen,
and no record of what had been presented existed to count.

These tests pin: two certified skills used whole are presented
(plain, and with a not-yet-owned act as the new element a
merely-connected pair lacks), the text-input acts chain
supplyably, the draft binds both parts and passes the proposal
gate, supply builds material for the presented form, and
presentation/proposal/acceptance are countable afterwards.
Steering only: choosing stays EVA's decision, single with a
reason still passes, and the independent evaluation criteria
are unchanged.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt
from eva.cognition.criterion_general import (
    DOCUMENT_ACTS, _probe_worlds, chain_from_wording,
    chain_nondegenerate)
from eva.kernel import canonical

# Generations 7-15: eight multi-stage forms and one single.
# Owned acts are exactly the nine supplyable fact-table acts;
# unacquired are the text-input acts, translate, and the newer
# texts->texts families (table/state_action/dialogue/
# procedure_record/record).
FORMS = [
    ["missing", "compare"],            # generation 7
    ["contradict", "missing"],         # 8
    ["extract", "summarize"],          # 9
    ["claims", "missing"],             # 10
    ["infer", "claims"],               # 11
    ["compare", "extract"],            # 12
    ["verify", "claims"],              # 13
    ["missing", "compare", "extract"],  # 14, three-stage
    ["select"],                        # 15, the one single
]


def _skill(acts, generation):
    return {
        "task": "docs",
        "input_type": DOCUMENT_ACTS[acts[0]][1],
        "output_type": DOCUMENT_ACTS[acts[-1]][2],
        "description": "→".join(DOCUMENT_ACTS[a][0] for a in acts),
        "generation_acquired": generation,
        "certification": {"status": "certified",
                          "generation_counted": True},
    }


SKILLS = {f"g{7 + i}": _skill(form, 7 + i)
          for i, form in enumerate(FORMS)}


class Store:
    """Skills plus in-memory operational rows for the funnel."""

    def __init__(self, skills=None, sessions=None):
        self._skills = SKILLS if skills is None else skills
        self._sessions = sessions or []
        self.operational = {}

    def get(self, table, key, default=None):
        if table == "skills":
            return self._skills.get(key, default)
        return self.operational.get(key, default)

    def genome(self):
        return {"inherited_skill_ids": list(self._skills)}

    def put(self, table, key, item):
        assert table == "operational"
        self.operational[key] = item

    def rows(self, table, limit=100, **filters):
        if filters.get("kind") == "cognition_session":
            return [(s["id"], s) for s in self._sessions]
        rows = [(key, row) for key, row in self.operational.items()
                if all(row.get(name) == value
                       for name, value in filters.items())]
        return rows[:limit]


def _two_part(candidates):
    return [c for c in candidates
            if len(c.get("part_skill_ids") or []) >= 2]


def test_fixture_is_the_exhausted_real_shape():
    store = Store()
    skills = lf.inherited_skills(store)
    assert len(skills) == 9
    assert all(s["certified"] for s in skills)
    assert [len(s["form_acts"]) for s in skills] == \
        [2, 2, 2, 2, 2, 2, 2, 3, 1]
    owned = lf.owned_acts(skills)
    assert {"summarize", "select"} <= owned
    assert [a for a in DOCUMENT_ACTS if a not in owned] == \
        ["explain", "plan", "procedure", "predict", "choose",
         "translate", "table", "state_action", "dialogue",
         "procedure_record", "record"]


def test_head_presents_two_certified_parts_with_new_act():
    head = lf.composite_candidates(Store(), limit=3)
    assert head, "presented candidates must not be empty"
    # Allocation still holds: new-act candidates head the list.
    new = [c for c in head if c["includes_unacquired_act"]]
    known = [c for c in head if not c["includes_unacquired_act"]]
    assert len(new) >= 2 and len(known) <= 1
    # A two-certified-parts candidate carrying a new element is
    # in the presented head itself, not only in a longer list.
    pair = [c for c in _two_part(head)
            if c["includes_unacquired_act"]]
    assert pair
    candidate = pair[0]
    assert candidate["new_act"] in (
        "explain", "plan", "procedure", "predict", "choose",
        "table", "state_action", "dialogue", "procedure_record",
        "record")
    assert candidate["candidate_id"] == candidate["id"]
    acts, error = chain_from_wording(candidate["criterion_form"])
    assert error is None and acts == candidate["form_acts"]
    # Both part forms appear whole and contiguous in the chain.
    for part_form in candidate["part_forms"]:
        part_acts, _ = chain_from_wording(part_form) \
            if "→" in part_form else ([None], None)
        if part_acts and part_acts[0] is not None:
            assert any(
                acts[i:i + len(part_acts)] == part_acts
                for i in range(len(acts) - len(part_acts) + 1))


def test_pair_shapes_have_no_form_restriction():
    candidates = lf.composite_candidates(Store(), limit=80)
    pair = _two_part(candidates)
    assert pair
    # Plain certified x certified (the known x known form).
    assert [c for c in pair
            if not c["includes_unacquired_act"]]
    # Two-stage x two-stage with a new act (five stages), and a
    # three-stage part used whole again.
    lengths = []
    for candidate in pair:
        lengths.append(tuple(
            len(lf.skill_form_acts({"description": form}))
            for form in candidate["part_forms"]))
    assert any(a == 2 and b == 2 for a, b in lengths)
    assert any(3 in pair_lengths for pair_lengths in lengths)
    # Every presented form is writable and not already owned.
    owned_forms = {tuple(form) for form in FORMS}
    for candidate in candidates:
        acts, error = chain_from_wording(
            candidate["criterion_form"])
        assert error is None and acts == candidate["form_acts"]
        assert tuple(acts) not in owned_forms


def test_two_part_draft_binds_both_parts_and_passes_gate():
    store = Store()
    head = lf.composite_candidates(store, limit=3)
    candidate = [c for c in _two_part(head)
                 if c["includes_unacquired_act"]][0]
    draft = lf.composite_draft([candidate])
    task = draft["learning_task"]
    assert task["part_skill_ids"] == candidate["part_skill_ids"]
    assert len(task["part_skill_ids"]) == 2
    # The declaration names every segment, second part included.
    for label in candidate["skills"]:
        assert label in task["operation"]
    acceptance = session_prompt.criterion_acceptance(task)
    assert acceptance["status"] == "criterion_triple_authorized"
    parts = lf.proposal_parts(store, task, acceptance)
    assert parts["bound"] is True
    assert parts["part_skill_ids"] == candidate["part_skill_ids"]
    # Not returned at the proposal gate: it binds certified parts
    # and carries a new element, so it is neither single nor a
    # merely-connected pair.
    assert lf.single_skill_covered(store, task, acceptance) is None
    guide = lf.composite_writing_guide([candidate])
    for skill_id in candidate["part_skill_ids"]:
        assert skill_id in guide


def test_text_input_acts_chain_supplyably():
    # Each formerly-degenerate act now heads a nondegenerate
    # chain, and learner/oracle agree stage by stage on the
    # probe worlds (reference() cross-checks both).
    from daily_material_author import reference
    for bridge in ("explain", "plan", "procedure", "predict",
                   "choose"):
        seconds = [act for act in ("claims", "summarize",
                                   "missing", "select")
                   if chain_nondegenerate([bridge, act])]
        assert seconds, bridge
        ref = f"general/1:{bridge}+{seconds[0]}"
        answers = [reference(world, ref)
                   for world in _probe_worlds(bridge)]
        assert all(isinstance(answer, list) for answer in answers)
        assert len({canonical(a) for a in answers}) >= 2
        assert any(answers)


def test_supply_builds_material_for_presented_pair(tmp_path):
    from daily_evaluation_supply import (
        generate_domain, matching_reference)
    from daily_material_author import reference
    from test_general_evaluation import _policy, _row

    head = lf.composite_candidates(Store(), limit=3)
    candidate = [c for c in _two_part(head)
                 if c["includes_unacquired_act"]][0]
    row = _row(candidate["criterion_form"], "組み合わせる",
               candidate["input_type"], candidate["output_type"])
    records = tmp_path / "records"
    policy = _policy(records)
    ref = matching_reference(policy, row)
    assert ref and ref.count("+") == candidate["stages"] - 1
    tmp = tmp_path / "gen"
    tmp.mkdir()
    resolved = generate_domain(policy, row, records, tmp)
    for split in ("training", "holdout", "replay"):
        data = json.loads(
            (tmp / resolved["records"][split]["file"]).read_text(
                encoding="utf-8"))
        assert len(data["inputs"]) == 8
        answers = [reference(value, ref)
                   for value in data["inputs"]]
        # Not constant, and neither part alone is the answer:
        # the new element and both parts all bite.  The presented
        # head pair is a measured two-valued chain, so the supply
        # diversity standard is both values with minority >= 2,
        # not three distinct answers it cannot reach.
        from daily_material_author import answers_diverse
        assert answers_diverse(
            ref, [canonical(a) for a in answers]), answers


def test_head_pair_candidate_is_learnable_using_both_parts(tmp_path):
    # The presented pair candidate is not only writable and
    # supplyable: candidate search over the supplied material
    # finds a program that calls both certified parts (with the
    # new act as a mechanism step), exact on training and
    # holdout.  A pair where one part never bites is not
    # presented as a pair at all.
    from daily_evaluation_supply import (
        generate_domain, matching_reference)
    from daily_material_author import reference
    from eva.dsl import execute, node
    from eva.learning import Task, synthesize
    from test_general_evaluation import _policy, _row

    head = lf.composite_candidates(Store(), limit=3)
    candidate = [c for c in _two_part(head)
                 if c["includes_unacquired_act"]][0]
    records = tmp_path / "records"
    policy = _policy(records)
    row = _row(candidate["criterion_form"], "組み合わせる",
               candidate["input_type"], candidate["output_type"])
    ref = matching_reference(policy, row)
    tmp = tmp_path / "gen"
    tmp.mkdir()
    resolved = generate_domain(policy, row, records, tmp)
    data = {}
    for split in ("training", "holdout"):
        inputs = json.loads(
            (tmp / resolved["records"][split]["file"]).read_text(
                encoding="utf-8"))["inputs"]
        data[split] = [(value, reference(value, ref))
                       for value in inputs]
    task = Task("pair", candidate["criterion_form"],
                candidate["input_type"], candidate["output_type"],
                data["training"], data["holdout"])

    def ast_for(form):
        expr = node("input", DOCUMENT_ACTS[form[0]][1])
        for act in form:
            op = {"compare": "research_compare",
                  "extract": "research_extract"}.get(
                      act, f"general_{act}")
            expr = node(op, DOCUMENT_ACTS[act][2], expr)
        return expr

    skills = {
        f"g{7 + i}": {
            "input_type": DOCUMENT_ACTS[form[0]][1],
            "output_type": DOCUMENT_ACTS[form[-1]][2],
            "ast": ast_for(form)}
        for i, form in enumerate(FORMS)}
    # The accepted composite binds its two named parts, and the
    # real learning path passes that binding to synthesize so the
    # dedicated part-bound slice searches chains calling both.
    finalists, _attempts = synthesize(
        task, skills, strategy="compose", budget=40,
        part_skill_ids=candidate["part_skill_ids"])
    assert finalists
    best = max(finalists, key=lambda f: f["train_score"])
    assert best["train_score"] >= 0.999999
    assert all(execute(best["program"], value, skills)[0] == answer
               for value, answer in data["holdout"])

    def dependencies(ast):
        found = []
        if isinstance(ast, dict):
            if ast.get("op") == "call":
                found.append(ast.get("skill"))
            for child in ast.get("args") or []:
                found += dependencies(child)
        return found

    assert set(candidate["part_skill_ids"]) <= set(
        dependencies(best["program"]["ast"]))


def test_presentation_proposal_acceptance_are_countable():
    store = Store()
    head = lf.composite_candidates(store, limit=3)
    candidate = [c for c in _two_part(head)
                 if c["includes_unacquired_act"]][0]
    row = lf.record_presentation(
        store, head, session_id="s1", stage="reason",
        key="composite-presentation:s1:reason:1:0:None")
    assert row["count"] == len(head)
    assert row["candidates"][0]["candidate_id"]
    # Same key again overwrites: one presentation, not two.
    lf.record_presentation(
        store, head, session_id="s1", stage="reason",
        key="composite-presentation:s1:reason:1:0:None")
    form = candidate["criterion_form"]
    store._sessions = [{
        "id": "s1", "kind": "cognition_session", "journal": [
            {"kind": "learning_preparation",
             "task": {"criterion": form,
                      "input_type": candidate["input_type"],
                      "output_type": candidate["output_type"]}},
            {"kind": "no_progress",
             "status": "already_covered_by_inherited_skill",
             "form_acts": candidate["form_acts"]},
            {"kind": "learning_preparation",
             "task": {"criterion": "不足情報の特定",
                      "input_type": "texts",
                      "output_type": "texts"}},
        ]}]
    counts = lf.candidate_funnel_counts(store)
    assert counts["presentations"] == 1
    assert counts["presented_candidates"] == len(head)
    assert counts["proposed"] == 3
    assert counts["accepted"] == 2
    # The presented form was proposed twice (one accepted, one
    # returned); the unpresented single is not credited.
    assert counts["matched_proposed"] == 2
    assert counts["matched_accepted"] == 1
    assert counts["by_form"][form] == {
        "presented": 1, "proposed": 2, "accepted": 1}


def test_long_or_degenerate_form_is_not_truncated_to_first_act():
    # A skill whose form supply would hold as degenerate is
    # still that whole form: its later acts are owned, and it is
    # not presented as a single-act part.
    skill = {"description": "資料の要約（事実の網羅と根拠）"
                            "→資料間の矛盾の特定",
             "task": "docs"}
    assert lf.skill_form_acts(skill) == ["summarize", "contradict"]
    long_skill = {"description": "→".join(
        DOCUMENT_ACTS[a][0] for a in
        ("missing", "compare", "extract", "summarize")),
        "task": "docs"}
    assert lf.skill_form_acts(long_skill) == [
        "missing", "compare", "extract", "summarize"]
