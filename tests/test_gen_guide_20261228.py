"""Generation/guide repair (2026-12-28, implementation 3).

Pins: the single-reason ruler (attempt, length/clauses, same
clause, reuse similarity) is stated in the guide and in every
return feedback; the first-capability draft reason satisfies the
heaviest burden; the preview instructions carry composite_guide
once; the first certified capability (adopted at generation 1,
carrying the certification mark) is presented as a part for the
next growth while uncertified old stock still never counts; the
latest proposal return reason survives across sessions until a
proposal is accepted; generation-mark repair is not skipped or
rolled back wholesale when one skill errors.
"""
import os
import sys
from contextlib import contextmanager

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
sys.path.insert(0, os.path.dirname(__file__))
from eva.cognition import learning_flow as lf
from eva.cognition import session as session_mod
from eva.cognition.criterion_general import DOCUMENT_ACTS
from eva.learning.certification import (
    certify_sweep, reconcile_generation_marks)
from test_certification import _skill, _store_with
from test_first_capability_presentation import FakeStore as FirstStore
from test_single_cost import TASK, COVERED


def _skill_row(acts, status, generation=1, mark=None):
    certification = {"status": status,
                     "generation_counted": status == "certified"}
    if mark is not None:
        # Current-ruler certification record (version 6 + mark).
        from eva.learning.certification import (
            CERTIFICATION_VERSION)
        certification["version"] = CERTIFICATION_VERSION
        certification["generation_certified"] = mark
    return {
        "task": "docs",
        "input_type": DOCUMENT_ACTS[acts[0]][1],
        "output_type": DOCUMENT_ACTS[acts[-1]][2],
        "description": "→".join(DOCUMENT_ACTS[a][0] for a in acts),
        "generation_acquired": generation,
        "certification": certification,
    }


class Store:
    """Skills + operational rows, like the presentation tests."""

    def __init__(self, skills=None, sessions=None):
        self._skills = skills or {}
        self._sessions = sessions or []
        self.operational = {}

    def get(self, table, key, default=None):
        if table == "skills":
            return self._skills.get(key, default)
        return self.operational.get(key, default)

    def genome(self):
        return {"inherited_skill_ids": list(self._skills)}

    def put(self, table, key, item):
        self.operational[key] = item

    def rows(self, table, limit=100, **filters):
        if table == "operational" and \
                filters.get("kind") == "cognition_session":
            return [(row["id"], row)
                    for row in self._sessions][:limit]
        rows = [(key, row) for key, row in self.operational.items()
                if all(row.get(name) == value
                       for name, value in filters.items())]
        return rows[:limit]


# ------------------------------------------------------------------
# 1. The ruler is stated, with the current attempt.
def test_guide_states_ruler_and_current_attempt():
    store = FirstStore()
    candidates = lf.composite_candidates(store, limit=3)
    packet = {"composite_candidates": candidates,
              "single_reason_burden": {
                  "next_attempt": 5, "effective_attempt": 4,
                  "min_length": 60, "min_clauses": 3}}
    guide = lf.composite_guide(packet)
    assert "30字以上で2節以上" in guide
    assert "60字以上で3節以上" in guide
    assert "同じ節の中に書くこと" in guide
    assert "類似度0.55以上" in guide
    assert "過去の理由は提示されない" in guide
    assert "5回目の試行" in guide
    assert "60字以上・3節以上が要る" in guide
    writing = lf.composite_writing_guide(packet)
    assert "5回目の試行" in writing
    assert "60字以上・3節以上" in writing
    assert "同じ節に書き" in writing
    assert "類似度0.55以上" in writing
    # A whole packet with no candidates still yields no guide.
    assert lf.composite_guide({"composite_candidates": []}) == ""
    assert lf.composite_writing_guide(
        {"composite_candidates": []}) == ""


def test_burden_counts_prior_attempts_across_sessions():
    returned = {"kind": "no_progress",
                "status": "already_covered_by_inherited_skill",
                "summary": "返却", "at": "2026-12-28T01:00:00+00:00"}
    store = Store(sessions=[
        {"id": "other", "journal": [returned, dict(returned),
                                    dict(returned)]}])
    burden = lf.single_reason_burden(
        store, {"id": "mine", "journal": []})
    assert burden == {"next_attempt": 4, "effective_attempt": 4,
                      "min_length": 60, "min_clauses": 3}


def test_return_feedback_states_next_ruler_within_summary_cap():
    row = {"id": "a", "journal": [
        {"kind": "no_progress",
         "status": "already_covered_by_inherited_skill"}] * 2}
    for feedback in (
            lf.single_return_feedback(Store(), row, TASK, COVERED),
            lf.noncumulative_return_feedback(
                Store(), row, TASK, {"noncumulative": True}),
            lf.composite_return_feedback(
                Store(), row, TASK,
                {**COVERED, "canonical_criterion": "compare",
                 "effective_shape": ["texts", "texts"]})):
        # This return is attempt 3; the next proposal is attempt 4
        # at the heaviest burden, and the summary says so.
        assert "4回目" in feedback["summary"]
        assert "60字以上・3節以上" in feedback["summary"]
        assert "同じ節に" in feedback["summary"]
        assert "類似度0.55以上" in feedback["summary"]
        assert len(feedback["summary"]) <= 320
        assert "同じ節の中に書くこと" in feedback["detail"]
        assert "過去の理由は提示されない" in feedback["detail"]


def test_old_known_feedback_states_its_ruler():
    covered = {"form": "不足情報の特定→資料間の比較",
               "part_descriptions": ["不足情報の特定", "資料間の比較"],
               "part_generations": [2, 5], "knownness_rate": 0.9}
    feedback = lf.old_known_return_feedback(
        Store(), {"id": "a", "journal": []}, TASK, covered)
    assert "30字以上・2節以上" in feedback["summary"]
    assert "同じ節に" in feedback["summary"]
    assert "類似度0.55以上" in feedback["summary"]
    assert len(feedback["summary"]) <= 320


# ------------------------------------------------------------------
# 2. Draft reason passes the heaviest burden; guide sent once.
def test_first_capability_draft_reason_passes_max_burden():
    store = FirstStore()
    candidates = lf.composite_candidates(store, limit=3)
    for intent in ("", "資料の条件が食い違う所を落とさず列挙したい"):
        draft = lf.composite_draft(candidates, intent)
        task = draft["learning_task"]
        reason = task["single_reason"]
        assert len(reason) >= 60
        assert len(lf._reason_clauses(reason)) >= 3
        assert task["criterion"] in reason
        assert lf.single_reason_check(
            task, 4, store, {"journal": []})
        assert lf.single_reason_check(
            task, 9, store, {"journal": []})


def test_preview_instructions_carry_composite_guide_once():
    store = FirstStore()
    candidates = lf.composite_candidates(store, limit=3)
    packet = {"composite_candidates": candidates,
              "composite_draft": lf.composite_draft(candidates)}
    text = session_mod._preview_reason_instructions(
        ["prepare_learning", "wait"], packet, False, False)
    guide = lf.composite_guide(packet)
    assert guide and text.count(guide) == 1
    assert "single_reasonの物差し" in text


# ------------------------------------------------------------------
# 3. First certified capability opens the next growth route.
def _first_certified_store():
    skills = {
        # Adopted at generation 1 after the reset, certified with
        # mark 2: the first certified capability, two-stage.
        "first": _skill_row(["missing", "compare"], "certified",
                            generation=1, mark=2),
        # Old uncertified stock: never a part, never proof.
        "old": _skill_row(["extract", "summarize"], "provisional",
                          generation=2),
        "old-single": _skill_row(["claims"], "provisional",
                                 generation=5),
    }
    return Store(skills)


def test_first_certified_part_presented_with_new_act():
    store = _first_certified_store()
    skills = {s["skill_id"]: s for s in lf.inherited_skills(store)}
    assert lf.certified_part_is_new(skills["first"])
    assert not lf.certified_part_is_new(skills["old"])
    assert lf.part_is_positively_old(skills["old"])
    assert not lf.part_is_positively_old(skills["first"])
    candidates = lf.composite_candidates(store, limit=12)
    growth = [c for c in candidates
              if c.get("part_skill_id") == "first"
              and c.get("new_act")]
    assert growth, [c["criterion_form"] for c in candidates]
    assert all(not c.get("reason_burden") for c in growth)
    # The old provisional skill is never presented as a part.
    assert all("old" not in (c.get("part_skill_ids") or [])
               and "old" not in c["skill_ids"]
               for c in candidates)


def test_first_certified_known_pair_has_no_old_burden():
    store = _first_certified_store()
    candidates = lf.composite_candidates(store, limit=12)
    known = [c for c in candidates
             if c.get("part_skill_id") == "first"
             and not c.get("new_act")]
    assert known
    assert all(not c.get("reason_burden") for c in known)
    # The gate agrees with presentation: naming the first
    # certified part is not an old-parts-only combination.
    candidate = known[0]
    task = {"dataset": "x", "operation": "組み合わせ",
            "criterion": candidate["criterion_form"],
            "input_type": candidate["input_type"],
            "output_type": candidate["output_type"],
            "part_skill_ids": ["first"]}
    assert lf.old_known_combination(store, task) is None


def test_uncertified_old_part_still_not_new():
    # Generation 7 alone does not make an uncertified skill a
    # certified part; certification is not relaxed.
    skill = {"certified": False, "generation_acquired": 9,
             "generation_certified": None,
             "generation_counted": False}
    assert not lf.certified_part_is_new(skill)
    legacy = {"certified": True, "generation_acquired": 7,
              "generation_certified": None,
              "generation_counted": False}
    assert lf.certified_part_is_new(legacy)
    # A mark/count from an older ruler (pre-reset certified
    # stock, no current version) is not proof of newness.
    old_marked = {"certified": True, "generation_acquired": 2,
                  "generation_certified": 3,
                  "generation_counted": True,
                  "certification_version": 5}
    assert not lf.certified_part_is_new(old_marked)
    assert lf.part_is_positively_old(old_marked)


# ------------------------------------------------------------------
# 4. Return reason survives across sessions until accepted.
def test_proposal_return_reason_crosses_sessions():
    returned = {"kind": "no_progress",
                "status": "already_covered_by_inherited_skill",
                "summary": "部品を使わない提案3回目を返却",
                "repeat_count": 3, "return_kind": "single",
                "at": "2026-12-28T02:00:00+00:00"}
    store = Store(sessions=[{"id": "other",
                             "journal": [returned]}])
    # Own journal has moved far past the return (recent_outcomes
    # would have dropped it) and it was another session's return.
    row = {"id": "mine", "journal": [
        {"kind": "retrieval", "at": "2026-12-28T03:00:00+00:00"}
    ] * 9}
    reason = lf.proposal_return_reason(store, row)
    assert reason["summary"] == returned["summary"]
    assert reason["repeat_count"] == 3
    # A proposal accepted after the return resolves it.
    store2 = Store(sessions=[{"id": "other", "journal": [
        returned,
        {"kind": "learning_preparation",
         "at": "2026-12-28T04:00:00+00:00", "task": {}}]}])
    assert lf.proposal_return_reason(store2, row) is None


# ------------------------------------------------------------------
# 5. Generation repair: no wholesale skip or rollback.
def test_reconcile_one_skill_failure_keeps_others_and_generation(
        tmp_path):
    store = _store_with(_skill(), tmp_path)
    certify_sweep(store)
    assert store.genome()["generation"] == 4
    # Drift the genome far away; one skill's write will fail.
    genome = store.genome()
    child = {**genome, "generation": 15}
    child.pop("genome_id", None)
    from eva.kernel import digest
    target = digest(child)
    store.put("genomes", target, {**child, "genome_id": target})
    assert store.move_genome(genome["genome_id"], target)
    part = store.get("skills", "p2")
    part["certification"] = {**part["certification"],
                             "generation_certified": 2}
    store.put("skills", "p2", part)

    real_put = store.put

    def failing_put(table, key, item):
        if table == "skills" and key == "p2":
            raise RuntimeError("write failed")
        return real_put(table, key, item)

    store.put = failing_put
    repair = reconcile_generation_marks(store)
    store.put = real_put
    # The failure is recorded, not swallowed or wholesale.
    assert repair["status"] == "pending"
    assert [e["skill_id"] for e in repair["errors"]] == ["p2"]
    # The genome generation was still repaired to 1 + certified.
    assert store.genome()["generation"] == 4
    # The other certified marks stand.
    marks = {skill_id: store.get("skills", skill_id)
             ["certification"]["generation_certified"]
             for skill_id in ("p1", "s1")}
    assert sorted(marks.values()) == [2, 4] or \
        sorted(marks.values()) == [3, 4]
    # Next repair (write restored) closes the remaining drift.
    again = reconcile_generation_marks(store)
    assert again["status"] == "repaired"
    assert again["discrepancies_after"] == []
    store.close()


def test_sweep_error_does_not_skip_generation_repair(tmp_path):
    store = _store_with(_skill(), tmp_path)
    certify_sweep(store)
    assert store.genome()["generation"] == 4
    # One skill now errors in evidence reading, and the genome
    # generation has drifted: the repair must still run.
    broken = _skill(id="broken")
    broken["certification_evidence"] = "not-a-dict"
    store.put("skills", "broken", broken)
    genome = store.genome()
    child = {**genome, "generation": 15,
             "inherited_skill_ids": [
                 *genome["inherited_skill_ids"], "broken"]}
    child.pop("genome_id", None)
    from eva.kernel import digest
    target = digest(child)
    store.put("genomes", target, {**child, "genome_id": target})
    assert store.move_genome(genome["genome_id"], target)
    judged = certify_sweep(store)
    assert judged["broken"]["status"] == "error"
    assert store.genome()["generation"] == 4
    store.close()
