"""First-capability presentation when no certified part exists.

Real machine 2026-12-28: the certification-version change in
aab2d9a demoted the only two certified skills (certified 2 -> 0,
provisional 19, rejected 5).  Every composite-candidate route
requires a certified part, so generation produced zero from
06:26:50 JST onward while sessions kept reaching the reason
stage (237 session-input receipts, 173 sent, 15 learning
preparations after the last presentation).  The zero also left
no record: the preview projection dropped the empty
composite_candidates key, so no zero presentation was recorded
and the ledger watch could not conclude the entrance was closed.

These tests pin the repair: with skills but no certified part,
writable first-capability candidates are presented carrying no
part claim (provisional skills are never presented as parts,
certification criteria and part binding unchanged); the draft
is a reasoned single proposal that passes the single-reason
gate and binds no part; once a certified part exists the
first-capability route disappears; and the preview projection
keeps the empty candidate key so a zero presentation is
recorded.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session as session_mod
from eva.cognition import session_prompt
from eva.cognition.criterion_general import (
    DOCUMENT_ACTS, chain_from_wording)

OWNED_SINGLES = [
    act for act in DOCUMENT_ACTS
    if act not in ("infer", "translate", "table", "state_action")]


def _skill(acts, status, generation=7):
    return {
        "task": "docs",
        "input_type": DOCUMENT_ACTS[acts[0]][1],
        "output_type": DOCUMENT_ACTS[acts[-1]][2],
        "description": "→".join(DOCUMENT_ACTS[a][0] for a in acts),
        "generation_acquired": generation,
        "certification": {"status": status,
                          "generation_counted": status == "certified"},
    }


# Real-machine shape after the demotion: multi-stage and
# single-act skills exist, none certified.
SKILLS = {f"single-{act}": _skill([act], "provisional")
          for act in OWNED_SINGLES}
SKILLS["provisional-part"] = _skill(["missing", "compare"],
                                    "provisional")
SKILLS["rejected-single"] = _skill(["claims"], "rejected")


class FakeStore:
    def __init__(self, skills=None):
        self._skills = SKILLS if skills is None else skills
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
        rows = [(key, row) for key, row in self.operational.items()
                if all(row.get(name) == value
                       for name, value in filters.items())]
        return rows[:limit]


def test_no_certified_part_presents_first_capability_candidates():
    store = FakeStore()
    skills = lf.inherited_skills(store)
    assert skills and not any(s["certified"] for s in skills)
    head = lf.composite_candidates(store, limit=3)
    assert len(head) == 3
    # New-act forms head the presentation (at least two of three).
    assert sum(1 for c in head
               if c["includes_unacquired_act"]) >= 2
    owned_forms = {tuple(s["form_acts"]) for s in skills
                   if len(s.get("form_acts") or []) >= 2}
    for candidate in lf.composite_candidates(store, limit=12):
        assert candidate["candidate_kind"] == "first_capability"
        # No part claim: a provisional skill is never a part.
        assert candidate["part_skill_ids"] == []
        assert candidate["skill_ids"] == []
        assert tuple(candidate["form_acts"]) not in owned_forms
        assert len(candidate["form_acts"]) >= 2
        acts, error = chain_from_wording(
            candidate["criterion_form"])
        assert error is None and acts == candidate["form_acts"]


def test_first_capability_draft_is_reasoned_single_binding_no_part():
    store = FakeStore()
    candidates = lf.composite_candidates(store, limit=3)
    draft = lf.composite_draft(candidates)
    task = draft["learning_task"]
    assert task["part_skill_ids"] == []
    assert "認定済み部品がまだない" in draft["note"]
    assert task["criterion"] in task["single_reason"]
    acceptance = session_prompt.criterion_acceptance(task)
    assert acceptance["status"] == "criterion_triple_authorized"
    # Not composite, and not a form already owned: the proposal
    # is single, and its stated reason passes the single gate.
    assert lf.proposal_parts(store, task, acceptance)["bound"] \
        is False
    assert lf.same_form_covered(store, task, acceptance) is None
    covered = lf.single_skill_covered(store, task, acceptance)
    assert covered and covered.get("noncumulative")
    assert lf.single_reason_check(task, 1, store, {"journal": []})
    guide = lf.composite_guide(candidates)
    assert "認定済みの能力が1件もない" in guide
    assert "part_skill_idsは空" in guide
    writing = lf.composite_writing_guide(candidates)
    assert "最初の認定能力を目指す候補" in writing
    recommendation = lf.composite_recommendation(store, 1)
    assert "認定済み部品がまだない" in recommendation["detail"]


def test_presentation_record_carries_candidate_kind():
    store = FakeStore()
    candidates = lf.composite_candidates(store, limit=3)
    row = lf.record_presentation(
        store, candidates, session_id="s1", stage="reason",
        generated_count=len(candidates),
        key="composite-presentation:s1:reason:1:0:None")
    assert row["count"] == 3
    assert all(record["candidate_kind"] == "first_capability"
               and record["part_skill_ids"] == []
               for record in row["candidates"])


def test_certified_part_reopens_composite_route_only():
    skills = dict(SKILLS)
    skills["provisional-part"] = _skill(["missing", "compare"],
                                        "certified")
    candidates = lf.composite_candidates(FakeStore(skills),
                                         limit=12)
    assert candidates
    assert all(c.get("candidate_kind") != "first_capability"
               for c in candidates)
    assert all(c["skill_ids"] for c in candidates)


def test_preview_projection_keeps_empty_candidate_key():
    packet = {"session": {"focus": "x"},
              "earlier_understanding": {},
              "composite_candidates": [],
              "memories": []}
    projected = session_mod._preview_reason_projection(packet)
    # The empty list is the zero-presentation opportunity; it
    # must survive projection so log_session_input records it.
    assert projected["composite_candidates"] == []
    assert "memories" not in projected
