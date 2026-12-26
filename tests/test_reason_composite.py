"""Single reason must explain why the composite cannot solve it.

Material shortage alone (the stock sentence EVA reused) does not
pass, material shortage on top of a composite explanation does,
and a reason that already bought a single proposal cannot be
reused in the same or a similar wording.  Single is not banned.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from test_single_cost import FakeStore, TASK, COVERED

STOCK = ("O1.1は帰属を主張する組織の記述のみで、golden chainの条件・"
         "結論を判定する根拠にならないため、照合手順の学習が必要")
ROW = {"id": "a", "journal": []}


def _check(reason, attempt=1, store=None, row=None):
    return lf.single_reason_check(
        {**TASK, "single_reason": reason}, attempt,
        store if store is not None else FakeStore(),
        row if row is not None else ROW)


def test_material_shortage_alone_does_not_pass():
    assert not _check(STOCK, 1)
    assert not _check(STOCK, 2)
    assert not _check("材料が不足しているため照合手順の学習が必要である", 1)


def test_material_shortage_on_top_of_composite_explanation_passes():
    reason = ("資料間の条件一致・分岐の列挙の後に手順の順序と不足の"
              "点検を続けると条件が落ちて解けない。"
              "そのうえ材料も不足しているため、まず単体で確かめる")
    assert _check(reason, 2)


def test_composite_mention_without_shortfall_does_not_pass():
    assert not _check("複合候補を見た上で単体を選ぶことにした理由である", 1)


def test_naming_presented_candidate_skill_counts():
    reason = ("資料間の条件一致・分岐の列挙の後に手順の順序と不足の"
              "点検を続けると分岐条件が落ちて解けない")
    assert _check(reason, 1)


def test_reused_reason_same_or_similar_does_not_pass():
    first = ("複合では途中の変換で条件が落ちて解けない。"
             "既存能力は別教材でしか確かめていないため、まず単体で確かめる")
    similar = ("複合では途中の変換で条件が落ちて解けないため、"
               "既存能力は別教材でしか確かめておらず、"
               "まず単体で確かめる必要がある")
    other_session = {"id": "b", "journal": [
        {"kind": "learning_preparation",
         "task": {**TASK, "single_reason": first}}]}
    store = FakeStore([other_session])
    assert not _check(first, 2, store=store)
    assert not _check(similar, 2, store=store)
    # A genuinely different explanation still passes: single is
    # not banned, the explanation just has to be new.
    different = ("手順の順序と不足の点検を後段に続けると順序が混ざって"
                 "不足の位置を区別できない。材料も不足しているので、"
                 "順序だけを単体で学ぶ")
    assert _check(different, 2, store=store)


def test_no_composite_candidate_waives_explanation():
    # No inherited skill: no composite candidate exists, so the
    # explanation against a candidate is waived.  (One owned skill
    # now yields existing x new-act candidates, so it no longer
    # counts as "no candidate".)
    class NoSkillStore(FakeStore):
        def genome(self):
            return {"inherited_skill_ids": []}
    assert _check("この教材では単体の正確さが先に要るためである",
                  1, store=NoSkillStore())


def test_feedback_and_guide_state_the_new_terms():
    fb = lf.single_return_feedback(FakeStore(), ROW, TASK, COVERED)
    assert "複合候補では解けないことを説明すること" in fb["detail"]
    assert "材料不足だけでは通らない" in fb["detail"]
    assert "同じ・似た理由も通らない" in fb["detail"]
    assert "説明できれば単体も通る" in fb["detail"]
    guide = lf.composite_guide({"composite_candidates": [{}]})
    assert "複合候補の" in guide and "解けないこと" in guide
    assert "スキル名を挙げて" in guide
    assert "材料不足だけでは通らない" in guide
    assert "同じ・似た理由も通らない" in guide
