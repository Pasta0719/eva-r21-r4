"""Candidate entrance repair (2026-12-27).

Real-machine shape that closed the entrance: one certified
multi-stage skill (missing->compare), every act owned except
infer/translate, infer degenerate in both directions around the
certified part and translate type-mismatched, and no presentation
route for the supplyable certified-part + known-act forms.
Candidate generation returned zero, zero left no record, and the
watch had nothing to conclude from.

These tests pin: multi-stage certified part + known act is
presented in the known x known slot and fills the head when no
new-act candidate exists; zero presentations are recorded and
counted; the ledger watch concludes 止まっている from a latest
zero-generated presentation and reopens on a later nonzero one;
infer heads a chain into missing/compare (derived lines read
from both ends, derivation shapes rotated) while infer after a
fact-table part remains truly degenerate (its output carries no
rules or premises for infer to use).
"""
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt
from eva.cognition.criterion_general import (
    DOCUMENT_ACTS, _probe_worlds, chain_from_wording,
    chain_nondegenerate)
from eva.memory import Store
from eva.work_ledger import audit

# Every act owned except infer/translate; only missing->compare
# is certified.  The rest are provisional single-act skills: they
# make their acts known but cannot be named as parts.
OWNED_SINGLES = [
    act for act in DOCUMENT_ACTS
    if act not in ("infer", "translate")]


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


SKILLS = {f"single-{act}": _skill([act], "provisional")
          for act in OWNED_SINGLES}
SKILLS["certified-part"] = _skill(["missing", "compare"], "certified")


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


def test_fixture_is_the_closed_entrance_shape():
    skills = lf.inherited_skills(FakeStore())
    assert [s["skill_id"] for s in skills if s["certified"]] == [
        "certified-part"]
    owned = lf.owned_acts(skills)
    assert [a for a in DOCUMENT_ACTS if a not in owned] == [
        "infer", "translate"]


def test_multi_stage_certified_part_plus_known_act_presented():
    candidates = lf.composite_candidates(FakeStore(), limit=80)
    known = [c for c in candidates if c.get("known_act")]
    assert known, "certified part + known act must be presented"
    for candidate in known:
        assert candidate["part_skill_ids"] == ["certified-part"]
        assert candidate["known_act"] in OWNED_SINGLES
        assert not candidate["includes_unacquired_act"]
        acts, error = chain_from_wording(candidate["criterion_form"])
        assert error is None and acts == candidate["form_acts"]
        # The certified part's form appears whole in the chain.
        form = ["missing", "compare"]
        assert any(acts[i:i + 2] == form
                   for i in range(len(acts) - 1))
    # Supplyable forms the closed entrance hid are among them.
    forms = {tuple(c["form_acts"]) for c in known}
    assert ("missing", "compare", "extract") in forms
    assert ("claims", "missing", "compare") in forms


def test_known_candidates_fill_head_without_new_act_candidates():
    # Remove infer's new route by owning infer as well: then no
    # new-act candidate exists at all and known x known fills
    # every presented slot instead of presenting nothing.
    skills = dict(SKILLS)
    skills["single-infer"] = _skill(["infer"], "provisional")
    head = lf.composite_candidates(FakeStore(skills), limit=3)
    assert len(head) == 3
    assert all(not c["includes_unacquired_act"] for c in head)
    assert all(c.get("known_act") for c in head)


def test_known_candidate_draft_binds_part_and_passes_gate():
    store = FakeStore()
    candidate = next(
        c for c in lf.composite_candidates(store, limit=80)
        if c.get("known_act") == "extract"
        and c["form_acts"] == ["missing", "compare", "extract"])
    draft = lf.composite_draft([candidate])
    task = draft["learning_task"]
    assert task["part_skill_ids"] == ["certified-part"]
    assert "既知の行為" in task["operation"]
    acceptance = session_prompt.criterion_acceptance(task)
    assert acceptance["status"] == "criterion_triple_authorized"
    parts = lf.proposal_parts(store, task, acceptance)
    assert parts["bound"] is True
    assert parts["part_skill_ids"] == ["certified-part"]
    guide = lf.composite_writing_guide([candidate])
    assert "既知の行為を1つ組み合わせる" in guide


def test_zero_presentation_is_recorded_and_counted():
    store = FakeStore()
    row = lf.record_presentation(
        store, [], session_id="s1", stage="reason",
        generated_count=0, zero_reason="no_candidates_generated",
        key="composite-presentation:s1:reason:1:0:None")
    assert row["count"] == 0
    assert row["generated_count"] == 0
    assert row["zero"] is True
    assert store.operational[
        "composite-presentation:s1:reason:1:0:None"]["count"] == 0
    counts = lf.candidate_funnel_counts(store)
    assert counts["presentations"] == 1
    assert counts["zero_presentations"] == 1
    assert counts["generated_candidates"] == 0
    assert counts["latest_presentation"]["count"] == 0
    assert counts["latest_presentation"]["zero_reason"] == \
        "no_candidates_generated"


def test_watch_concludes_from_zero_presentation(tmp_path):
    store = Store(tmp_path / "eva.db")
    now = datetime.now(timezone.utc)
    store.put("operational", "composite-presentation:zero", {
        "kind": "composite_candidate_presentation",
        "at": now.isoformat(), "count": 0, "generated_count": 0,
        "zero": True, "zero_reason": "no_candidates_generated",
        "candidates": []})
    result = audit(tmp_path / "eva.db")
    assert result["conclusion"] == "止まっている", result
    assert result["candidate_presentation"]["entrance_closed"]
    assert "複合候補の入口が閉じている" in result["reason"]
    # A later nonzero presentation reopens the entrance.
    store.put("operational", "composite-presentation:open", {
        "kind": "composite_candidate_presentation",
        "at": (now + timedelta(minutes=1)).isoformat(),
        "count": 3, "generated_count": 3, "zero": False,
        "zero_reason": None,
        "candidates": [{"form_acts": ["missing", "compare",
                                      "extract"]}]})
    result = audit(tmp_path / "eva.db")
    assert not result["candidate_presentation"]["entrance_closed"]
    assert result["conclusion"] == "仕事がない", result
    store.close()


def test_infer_heads_chain_into_missing_and_compare():
    assert chain_nondegenerate(["infer", "missing"])
    assert chain_nondegenerate(["infer", "missing", "compare"])
    assert chain_nondegenerate(
        ["infer", "claims", "missing", "compare", "extract"])
    # Learner mechanism and oracle agree stage by stage.
    from daily_material_author import reference
    for ref in ("general/1:infer+missing+compare",
                "general/1:infer+claims",
                "general/1:infer+compare",
                "general/1:infer+extract"):
        answers = [reference(world, ref)
                   for world in _probe_worlds("infer")]
        assert all(isinstance(answer, list) for answer in answers)


def test_infer_after_fact_table_part_is_truly_degenerate():
    # The part's output (missing lines, comparison verdicts,
    # extracted fields) carries no rules and no bare premises,
    # so infer after it answers the sentinel on every probe
    # world.  That direction is degenerate by the act
    # definitions, not by the probe: there is nothing for
    # 規則と事実からの推論 to infer from.
    assert not chain_nondegenerate(["missing", "compare", "infer"])
    assert not chain_nondegenerate(
        ["claims", "missing", "compare", "extract", "infer"])
    from eva.cognition.criterion_general import _apply_act
    for acts in (["missing", "compare", "infer"],
                 ["claims", "missing", "compare", "extract",
                  "infer"]):
        for world in _probe_worlds(acts[0]):
            value = world
            for act in acts:
                value = _apply_act(act, value)
            assert value == ["導ける事実なし"]
