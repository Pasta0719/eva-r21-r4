"""Propose something new: same owned form returned at proposal time.

Real machine, 2026-12-27: after generation 7 adopted
「不足情報の特定→資料間の条件一致・分岐の列挙」, nine learning
results followed and eight were "already able" -- five reproduced
by the generation-7 skill itself, the rest by the generation-5
single.  The same chain under other dataset names passed every
gate (real composition, part-bound, already_covered compared
dataset names), composite candidates were existing x existing in
a fixed deterministic order with no history, and the draft and
guide example always pointed at the same head candidate.

These tests pin the repaired steering: a proposal whose act form
an inherited skill already owns is returned at proposal time
(dataset name irrelevant, single_reason cannot explain that exact
form through, a different form still passes), candidates exclude
owned forms, include existing-skill x not-yet-owned-act forms,
rotate away from recently proposed forms, and duplicate active
proposals bundle by form.  Single is not banned, daily thinking
is untouched, supply acceptance and the independent evaluation
criteria are unchanged.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt
from test_composite_real import FakeStore

ROW = {"id": "a", "journal": []}

# Generation-7-like store: singles plus the adopted composite.
SKILLS = {
    "s1": {"task": "experience:missing", "input_type": "texts",
           "output_type": "texts", "description": "不足情報の特定"},
    "s2": {"task": "experience:compare", "input_type": "texts",
           "output_type": "texts",
           "description": "資料間の条件一致・分岐の列挙"},
    "s7": {"task": "turkish_general_election_docs",
           "input_type": "texts", "output_type": "texts",
           "description": "不足情報の特定→資料間の条件一致・分岐の列挙"
                          " [turkish_general_election_docs]"},
}

SAME_CHAIN = {
    "dataset": "fifa_world_cup_docs",
    "operation": "既存スキル「不足情報の特定」の後に"
                 "「資料間の条件一致・分岐の列挙」を組み合わせ、"
                 "前段の出力を後段の入力にして課題を解く",
    "criterion": "不足情報の特定→資料間の条件一致・分岐の列挙",
    "input_type": "texts", "output_type": "texts",
    "part_skill_ids": ["s1", "s2"],
}


def _store(sessions=None):
    return FakeStore(skills=dict(SKILLS), sessions=sessions or [])


def test_skill_form_acts_reads_chain_and_single():
    assert lf.skill_form_acts(SKILLS["s7"]) == ["missing", "compare"]
    assert lf.skill_form_acts(SKILLS["s1"]) == ["missing"]
    assert lf.skill_form_acts(SKILLS["s2"]) == ["compare"]


def test_same_chain_other_dataset_returned_at_proposal():
    store = _store()
    acceptance = session_prompt.criterion_acceptance(SAME_CHAIN)
    # Supply can still build it; the proposal gate steers instead.
    assert acceptance["status"] == "criterion_triple_authorized"
    covered = lf.same_form_covered(store, SAME_CHAIN, acceptance)
    assert covered["same_form"] is True
    assert covered["skill_id"] == "s7"
    assert covered["form"] == "不足情報の特定→資料間の条件一致・分岐の列挙"
    # The combined gate reports the same-form judgement first.
    assert lf.single_skill_covered(
        store, SAME_CHAIN, acceptance)["same_form"] is True


def test_same_form_feedback_names_different_forms():
    store = _store()
    covered = lf.same_form_covered(store, SAME_CHAIN)
    fb = lf.same_form_return_feedback(store, ROW, SAME_CHAIN, covered)
    assert "データセット名を変えても" in fb["detail"]
    assert "違う形の例" in fb["detail"]
    # The owned form itself is not offered back as an example.
    assert "「不足情報の特定→資料間の条件一致・分岐の列挙」" \
        not in fb["detail"].split("違う形の例")[1]
    assert "単体や複合そのものを禁止するのではない" in fb["detail"]
    assert "命令ではなく" in fb["detail"]
    assert len(fb["summary"]) <= 320


def test_same_single_act_returned_even_with_reason_shape():
    task = {"dataset": "world_cup_squads_docs",
            "operation": "不足している情報を特定する",
            "criterion": "不足情報の特定",
            "input_type": "texts", "output_type": "texts",
            "single_reason": "資料間の条件一致・分岐の列挙を続けても"
                             "不足の特定だけでは判定できず解けないため"}
    covered = lf.single_skill_covered(_store(), task)
    assert covered["same_form"] is True
    assert covered["skill_id"] == "s1"


def test_different_form_composite_passes_without_reason():
    task = {**SAME_CHAIN,
            "criterion": "不足情報の特定→資料間の矛盾の特定",
            "part_skill_ids": ["s1"]}
    acceptance = session_prompt.criterion_acceptance(task)
    assert lf.same_form_covered(_store(), task, acceptance) is None
    assert lf.single_skill_covered(_store(), task, acceptance) is None


def test_candidates_exclude_owned_form_and_include_new_acts():
    candidates = lf.composite_candidates(_store(), limit=12)
    forms = [c.get("criterion_form") for c in candidates]
    assert "不足情報の特定→資料間の条件一致・分岐の列挙" not in forms
    # Existing skill x not-yet-owned act is presented as a writable
    # form, with the owned skill as the only part id.
    mixed = [c for c in candidates if c.get("new_act")]
    assert mixed
    assert all(len(c["skill_ids"]) == 1 for c in mixed)
    assert all(c["criterion_form"] for c in mixed)
    # The draft is sendable and is not the owned form.
    draft = lf.composite_draft(candidates)
    assert draft["learning_task"]["criterion"] != \
        "不足情報の特定→資料間の条件一致・分岐の列挙"
    assert draft["learning_task"]["part_skill_ids"]
    acceptance = session_prompt.criterion_acceptance(
        draft["learning_task"])
    assert acceptance["status"] == "criterion_triple_authorized"
    assert lf.single_skill_covered(
        _store(), draft["learning_task"], acceptance) is None


def test_candidates_rotate_away_from_recently_proposed_form():
    # A form proposed repeatedly in recent sessions goes behind
    # forms not yet tried, without being forbidden.
    journal = [{"kind": "learning_preparation",
                "task": {"criterion":
                         "不足情報の特定→資料間の矛盾の特定",
                         "input_type": "texts",
                         "output_type": "texts"}}] * 5
    sessions = [{"id": "x", "kind": "cognition_session",
                 "state": "ready", "journal": journal}]
    candidates = lf.composite_candidates(_store(sessions), limit=80)
    forms = [c.get("criterion_form") for c in candidates]
    assert "不足情報の特定→資料間の矛盾の特定" in forms
    assert forms[0] != "不足情報の特定→資料間の矛盾の特定"
    # Not in the presented head either: untried forms come first.
    head = lf.composite_candidates(_store(sessions), limit=3)
    assert "不足情報の特定→資料間の矛盾の特定" not in [
        c.get("criterion_form") for c in head]
    repeated = next(c for c in candidates
                    if c.get("criterion_form") ==
                    "不足情報の特定→資料間の矛盾の特定")
    assert repeated["recent_uses"] == 5


def test_duplicate_active_proposal_bundles_by_form():
    other = {"id": "b", "kind": "cognition_session", "state": "waiting",
             "learning_preparation": dict(SAME_CHAIN), "journal": []}
    store = _store([other])
    renamed = {**SAME_CHAIN, "dataset": "us_election_docs"}
    dup = lf.duplicate_proposal(store, ROW, renamed,
                                "cognition_session")
    assert dup["session"] == "b" and dup["count"] >= 1


def test_guide_examples_come_from_candidates_not_fixed():
    candidates = lf.composite_candidates(_store(), limit=3)
    guide = lf.composite_guide(candidates)
    assert "既に持っている能力と同じ形" in guide
    assert "まだ持っていない" in guide
    writing = lf.composite_writing_guide(candidates)
    assert candidates[0]["criterion_form"] in writing


def test_stocked_material_rejudged_against_current_skills():
    # Material supplied for a form adopted in the meantime leaves
    # the learn menu instead of travelling to an "already able"
    # evaluation; a different form stays learnable.
    owned = {"dataset": "good_governance_docs",
             "criterion": "不足情報の特定→資料間の条件一致・分岐の列挙",
             "input_type": "texts", "output_type": "texts"}
    assert lf.owned_form_material(_store(), owned)["skill_id"] == "s7"
    different = {**owned,
                 "criterion": "不足情報の特定→資料間の矛盾の特定"}
    assert lf.owned_form_material(_store(), different) is None
