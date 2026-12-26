"""Learning must take procedures beyond the model's small operations.

Real machine, 2026-12-26: generation 6 adopted
「各文字列の文字数→数列の合計」 with no inherited skill used.  The
guide itself used that chain as its example, the new type shape
passed the shape gate, and the chain form exempted it from the
declared-composite return.  These tests pin the repaired steering:
"single" means using no existing skill as a part (whatever the
shape or chain form), such a proposal needs a single_reason naming
a presented candidate skill, a part-bound document chain passes
without one, and single itself is not banned.  Supply acceptance
and the independent evaluation criteria are untouched.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt
from test_composite_real import FakeStore, DECLARED

ROW = {"id": "a", "journal": []}
PRIMITIVE = {**DECLARED, "criterion": "各文字列の文字数→数列の合計",
             "input_type": "texts", "output_type": "num"}


def _covered(task, store=None):
    store = store or FakeStore()
    acceptance = session_prompt.criterion_acceptance(task)
    return lf.single_skill_covered(store, task, acceptance), acceptance


def test_primitive_chain_is_returned_without_reason():
    covered, acceptance = _covered(PRIMITIVE)
    # Supply can still build it; the proposal gate steers instead.
    assert acceptance["status"] == "criterion_triple_authorized"
    assert covered["noncumulative"] is True
    assert covered["primitive_only"] is True
    fb = lf.noncumulative_return_feedback(
        FakeStore(), ROW, PRIMITIVE, covered)
    assert "小操作" in fb["detail"]
    assert "部品として使っていない" in fb["detail"]
    assert "criterion_form" in fb["detail"]
    assert "single_reason" in fb["detail"]
    assert "説明できれば単体も通る" in fb["detail"]
    assert len(fb["summary"]) <= 320


def test_primitive_single_new_shape_is_returned():
    task = {"dataset": "lens", "operation": "文字数合計",
            "criterion": "文字数合計",
            "input_type": "texts", "output_type": "num"}
    covered, _ = _covered(task)
    assert covered["primitive_only"] is True


def test_spec_primitive_is_returned():
    task = {"dataset": "parity", "operation": "偶数判定",
            "criterion": "spec/1:eq(mod(x,2),0)",
            "input_type": "num", "output_type": "bool"}
    covered, _ = _covered(task)
    assert covered["noncumulative"] is True
    assert covered["primitive_only"] is True


def test_reason_naming_candidate_skill_passes_single():
    reasoned = {**PRIMITIVE, "single_reason":
                "不足情報の特定の後に資料間の条件一致・分岐の列挙を"
                "続けても文字数の合計は判定できず解けないため、"
                "まず単体で確かめる"}
    assert lf.single_reason_check(reasoned, 1, FakeStore(), ROW)
    # A generic composite mention no longer passes.
    generic = {**PRIMITIVE, "single_reason":
               "複合では途中の変換で条件が落ちて解けないため単体で学ぶ"}
    assert not lf.single_reason_check(generic, 1, FakeStore(), ROW)


def test_part_bound_document_chain_passes_without_reason():
    task = {**DECLARED,
            "criterion": "不足情報の特定→資料間の矛盾の特定",
            "input_type": "texts", "output_type": "texts",
            "part_skill_ids": ["s1"]}
    covered, acceptance = _covered(task)
    assert covered is None
    parts = lf.proposal_parts(FakeStore(), task, acceptance)
    assert parts["bound"] is True
    assert parts["part_skill_ids"] == ["s1"]


def test_named_parts_not_in_chain_bind_nothing():
    task = {**PRIMITIVE, "part_skill_ids": ["s1", "s2"]}
    covered, acceptance = _covered(task)
    assert covered["noncumulative"] is True
    assert lf.proposal_parts(
        FakeStore(), task, acceptance)["bound"] is False


def test_no_supplyable_candidate_waives_gate():
    # One owned skill is enough now: existing x not-yet-owned act
    # is a supplyable composite candidate, so the gate stays.
    class OneSkillStore(FakeStore):
        def genome(self):
            return {"inherited_skill_ids": ["s1"]}
    assert any(c.get("criterion_form") for c in
               lf.composite_candidates(OneSkillStore(), limit=12))
    covered, _ = _covered(PRIMITIVE, OneSkillStore())
    assert covered["noncumulative"] is True
    # With no inherited skill at all there is nothing to steer
    # toward and the gate is waived.
    class NoSkillStore(FakeStore):
        def genome(self):
            return {"inherited_skill_ids": []}
    covered, _ = _covered(PRIMITIVE, NoSkillStore())
    assert covered is None


def test_candidates_carry_ids_acts_and_diversity():
    candidates = lf.composite_candidates(FakeStore(), limit=12)
    assert candidates
    # Pair candidates carry two part ids; existing x new-act
    # candidates carry the one owned part id.
    assert all(c["skill_ids"] and 1 <= len(c["skill_ids"]) <= 2
               for c in candidates)
    assert all("acts" in c for c in candidates)
    firsts = [c["skills"][0]
              for c in lf.composite_candidates(FakeStore(), limit=3)]
    assert len(set(firsts)) > 1
    draft = lf.composite_draft(candidates)
    assert draft["learning_task"]["part_skill_ids"]


def test_attempt_count_spans_shapes():
    other = {"id": "b", "journal": [
        {"kind": "no_progress",
         "status": "already_covered_by_inherited_skill",
         "task_shape": ["old", "nums", "num"]},
        {"kind": "learning_preparation",
         "task": {**PRIMITIVE, "single_reason": "理由"}}]}
    store = FakeStore(sessions=[other])
    assert lf.single_attempt_count(store, ROW, PRIMITIVE) == 2


def test_guides_no_longer_example_primitive_chain():
    guide = lf.composite_writing_guide(
        lf.composite_candidates(FakeStore(), limit=3))
    assert "各文字列の文字数→数列の合計" not in guide
    assert "小操作" in guide
    assert "各要素の絶対値→数列の合計" not in (
        session_prompt.PREPARE_LEARNING_GUIDE)
    assert "小操作だけの合成は既存スキル複合ではなく" in (
        session_prompt.PREPARE_LEARNING_GUIDE)


def test_nomination_requires_composed_for_bound_composite():
    from eva.cognition.daily_training_nomination import select_candidate
    primitive = {"train_score": 1.0,
                 "program": {"ast": {"op": "sum", "args": []}}}
    composed = {"train_score": 1.0,
                "program": {"ast": {"op": "general_contradict",
                                    "args": [{"op": "call",
                                              "skill": "s1"}]}}}
    bare_call = {"train_score": 1.0,
                 "program": {"ast": {"op": "call", "skill": "s1"}}}
    # Bound composite: primitive and bare-call fits do not nominate.
    assert select_candidate(
        [primitive, bare_call], require_composed=True) is None
    assert select_candidate(
        [primitive, composed], require_composed=True) is composed
    # Single route unchanged, but reuse wins a tie.
    assert select_candidate([primitive, composed]) is composed
    assert select_candidate([primitive]) is primitive
