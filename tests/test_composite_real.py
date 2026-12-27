"""Declared composite that one inherited skill already solves.

Real machine, 2026-12-25: fourteen composite-declared proposals,
every learning result "already able", reproduced by one inherited
skill.  The declaration exempted the proposal at the entrance, but
the criterion mapped to a single general kind, the supplied
material was that single kind, and a skill of the same effective
shape reproduced it.  These tests pin the proposal-time judgement:
declaration alone is returned with the concrete reason and the
two-step writing form, while a real composition, a shape no single
skill has, and the single_reason route all stay open.  Single is
not banned, no conclusion is handed over, and the independent
evaluation criteria are untouched.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt

SKILLS = {
    "s1": {"task": "experience:missing", "input_type": "texts",
           "output_type": "texts", "description": "不足情報の特定"},
    "s2": {"task": "experience:select", "input_type": "texts",
           "output_type": "texts",
           "description": "資料間の条件一致・分岐の列挙"},
    "s3": {"task": "experience:procedure", "input_type": "text",
           "output_type": "texts", "description": "手順の順序と不足の点検"},
}


class FakeStore:
    def __init__(self, skills=None, sessions=None):
        self._skills = SKILLS if skills is None else skills
        self._sessions = sessions or []

    def get(self, table, key, default=None):
        skill = self._skills.get(key, default)
        # Fixture skills stand for certified capabilities (parts).
        return ({**skill, "certification": {"status": "certified", "generation_counted": True}}
                if isinstance(skill, dict) and table == "skills"
                and "certification" not in skill else skill)

    def genome(self):
        return {"inherited_skill_ids": list(self._skills)}

    def rows(self, table, limit=100, **filters):
        return [(s["id"], s) for s in self._sessions]


# The shape EVA actually sent: composite declaration, skill names,
# declared texts->text, criterion prose with no evaluation plan.
# It used to map silently to one family by cue words; now it is held
# undeclared, and only an explicit plan/1 declaration maps it (to the
# single kind it declares, which the return judgement then catches).
DECLARED = {
    "dataset": "不足の確認",
    "operation": "既存スキル「不足情報の特定」の後に"
                 "「資料間の条件一致・分岐の列挙」を組み合わせ、"
                 "前段の出力を後段の入力にして課題を解く",
    "criterion": "複合課題:「不足情報の特定」と"
                 "「資料間の条件一致・分岐の列挙」の組み合わせで、"
                 "不足を解消できるかを判定する",
    "input_type": "texts", "output_type": "text",
}


def test_undeclared_composite_wording_is_held_not_converted():
    acceptance = session_prompt.criterion_acceptance(DECLARED)
    # No evaluation plan is declared, so nothing maps: held with the
    # reason, not silently converted to the missing/research kind
    # its cue words suggest.
    assert acceptance["status"] == \
        "criterion_triple_outside_approved_references"
    assert acceptance["general_mapping"] == "undeclared"
    assert acceptance["research_mapping"] == "undeclared"
    assert "plan/1:<family>" in acceptance["reason"]
    assert lf.composite_single_solvable(
        FakeStore(), DECLARED, acceptance) is None


def test_declared_composite_mapping_to_single_kind_is_returned():
    task = {**DECLARED, "criterion": "plan/1:missing",
            "output_type": "texts"}
    acceptance = session_prompt.criterion_acceptance(task)
    # Supply reality: one general family, whose form is texts->texts.
    assert acceptance["canonical_criterion"] == "general/1:missing"
    covered = lf.composite_single_solvable(
        FakeStore(), task, acceptance)
    assert covered["declared_composite"] is True
    assert covered["description"] == "不足情報の特定"
    assert covered["effective_shape"] == ["texts", "texts"]
    assert lf.single_skill_covered(
        FakeStore(), task, acceptance)["skill_id"] == "s1"


def test_return_feedback_states_reason_and_two_step_form():
    task = {**DECLARED, "criterion": "plan/1:missing",
            "output_type": "texts"}
    acceptance = session_prompt.criterion_acceptance(task)
    covered = lf.composite_single_solvable(
        FakeStore(), task, acceptance)
    fb = lf.composite_return_feedback(
        FakeStore(), {"id": "a", "journal": []}, task, covered)
    assert "general/1:missing" in fb["detail"]
    assert "不足情報の特定" in fb["detail"]
    assert "宣言やスキル名を書くだけでは" in fb["detail"]
    assert "→" in fb["detail"] and "spec/1" in fb["detail"]
    assert "前段の出力が後段の入力" in fb["detail"]
    # Single stays open through single_reason; not a ban.
    assert "single_reason" in fb["detail"]
    assert "命令ではなく" in fb["detail"]
    assert len(fb["summary"]) <= 320
    assert "返却" in fb["summary"]


def test_primitive_composition_and_spec_need_reason():
    # A chain of small operations (and a spec/1 expression) binds
    # no existing skill as a part: supply can build it, but the
    # proposal gate returns it without a single_reason.  This is
    # the generation-6 adoption shape.
    chained = {**DECLARED, "criterion": "各文字列の文字数→数列の合計",
               "output_type": "num"}
    acceptance = session_prompt.criterion_acceptance(chained)
    assert acceptance["status"] == "criterion_triple_authorized"
    assert lf.composite_single_solvable(
        FakeStore(), chained, acceptance) is None
    covered = lf.single_skill_covered(FakeStore(), chained, acceptance)
    assert covered["noncumulative"] is True
    assert covered["primitive_only"] is True
    spec = {**DECLARED, "criterion": "spec/1:eq(mod(x,2),0)",
            "input_type": "num", "output_type": "bool"}
    acceptance = session_prompt.criterion_acceptance(spec)
    assert lf.composite_single_solvable(
        FakeStore(), spec, acceptance) is None
    assert lf.single_skill_covered(
        FakeStore(), spec, acceptance)["primitive_only"] is True


def test_general_family_arrow_is_a_real_composition():
    # A chain of document acts is supplied as two-step material now:
    # the first act's answer lines are the second act's only input,
    # so it is not returned as a declaration.
    task = {**DECLARED,
            "criterion": "不足情報の特定→条件を満たす対象の抽出と順序付け",
            "output_type": "texts"}
    acceptance = session_prompt.criterion_acceptance(task)
    assert acceptance["canonical_criterion"] == "general/1:missing+select"
    assert lf.composite_single_solvable(
        FakeStore(), task, acceptance) is None
    assert lf.single_skill_covered(FakeStore(), task, acceptance) is None


def test_shape_no_single_skill_has_still_needs_reason():
    # Shape novelty alone no longer exempts a proposal that binds
    # no existing skill as a part.  This wording declares no
    # evaluation plan, so it is held undeclared at acceptance
    # instead of being converted to an owned act by cue words.
    task = {**DECLARED, "criterion": "複合課題:組み合わせで判定する",
            "input_type": "graph", "output_type": "bool"}
    acceptance = session_prompt.criterion_acceptance(task)
    assert acceptance["status"] == \
        "criterion_triple_outside_approved_references"
    assert acceptance["general_mapping"] == "undeclared"
    assert lf.composite_single_solvable(FakeStore(), task) is None
    assert lf.single_skill_covered(FakeStore(), task) is None


def test_single_route_unchanged():
    # Non-declared single of a covered shape is still returned, and
    # explaining why the composite cannot solve it still passes.
    task = {"dataset": "new_docs", "input_type": "texts",
            "output_type": "texts", "operation": "compare",
            "criterion": "match"}
    covered = lf.single_skill_covered(FakeStore(), task)
    assert covered.get("noncumulative") or covered["skill_id"] == "s1"
    assert not covered.get("declared_composite")
    reasoned = {**task, "single_reason":
                "不足情報の特定の後に資料間の条件一致・分岐の列挙を"
                "続けると前段の列挙が潰れて不足の有無を判定できない"
                "ため単体で学ぶ"}
    assert lf.single_reason_check(
        reasoned, 1, FakeStore(), {"id": "a", "journal": []})


def test_candidates_and_draft_show_same_shape_single_skill():
    candidates = lf.composite_candidates(FakeStore(), limit=12)
    assert candidates
    assert all("same_shape_single_skill" in c for c in candidates)
    warned = [c for c in candidates if c["same_shape_single_skill"]]
    assert warned  # texts->texts pairs match an inherited skill
    draft = lf.composite_draft(warned)
    assert draft["same_shape_single_skill"] == (
        warned[0]["same_shape_single_skill"])
    assert "宣言文だけでは複合にならない" in draft["note"]
    guide = lf.composite_writing_guide(warned)
    assert "提案段階で返される" in guide
    assert "→" in guide and "spec/1" in guide
    assert "単体も説明できれば通る" in guide
