"""Cumulative growth conditions: composite candidates, single-skill
return, reserved evaluation arms, dependency recording."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.learning import _finalists, _is_composed, reuse_comparison
from eva.evolution import dependencies

SKILLS = {
    "s1": {"task": "combination_texts_docs", "input_type": "texts",
           "output_type": "text", "description": "資料間の条件一致・分岐の列挙"},
    "s2": {"task": "retrieval_assessment_docs", "input_type": "texts",
           "output_type": "text", "description": "手順の順序と不足の点検"},
    "s3": {"task": "numeric_docs", "input_type": "nums",
           "output_type": "num", "description": "数値の集計"},
}


class FakeStore:
    def __init__(self, skills=None):
        self._skills = skills or {}

    def get(self, table, key, default=None):
        skill = self._skills.get(key, default)
        # Fixture skills stand for certified capabilities (parts).
        return ({**skill, "certification": {"status": "certified", "generation_counted": True}}
                if isinstance(skill, dict) and table == "skills"
                and "certification" not in skill else skill)

    def genome(self):
        return {"inherited_skill_ids": list(self._skills)}


def test_composite_candidates_chainable_pairs_only():
    store = FakeStore(SKILLS)
    candidates = lf.composite_candidates(store, limit=12)
    # nums->num chains with none.
    assert candidates
    # Only writable forms are presented: the compare -> procedure
    # pair's chain form is a type mismatch acceptance would
    # return, so it is no longer presented as a candidate, and
    # existing x not-yet-owned-act candidates carry the head.
    assert all(c.get("criterion_form") for c in candidates)
    assert all(len(c["skills"]) == 2 for c in candidates)
    assert any(c.get("new_act") for c in candidates)
    assert lf.composite_candidates(FakeStore({"s3": SKILLS["s3"]})) == []
    assert "命令ではなく" in lf.composite_guide(candidates)
    assert lf.composite_guide([]) == ""


def test_single_skill_covered_any_dataset_same_shape():
    store = FakeStore(SKILLS)
    task = {"dataset": "brand_new_docs", "input_type": "texts",
            "output_type": "text", "operation": "compare conditions",
            "criterion": "match"}
    covered = lf.single_skill_covered(store, task)
    # Returned: part-free while a supplyable composite candidate
    # exists (existing x new-act candidates included).
    assert covered.get("noncumulative") or covered["skill_id"] == "s1"


def test_composite_declaration_alone_is_returned():
    # Declaration wording alone does not make the supplied material
    # two-step: same overall shape as one skill and no real
    # composition form means that skill reproduces it, so it is
    # returned at proposal time with the reason.
    store = FakeStore(SKILLS)
    task = {"dataset": "brand_new_docs", "input_type": "texts",
            "output_type": "text",
            "operation": "既存スキルを組み合わせて条件比較の後に手順点検",
            "criterion": "match"}
    covered = lf.single_skill_covered(store, task)
    # The canonical kind is an owned act, so this is now judged as
    # the same owned form (returned at proposal either way).
    assert covered.get("declared_composite") or covered.get("same_form")
    named = {**task, "operation": "資料間の条件一致・分岐の列挙を使って判定"}
    named_covered = lf.single_skill_covered(store, named)
    assert named_covered.get("declared_composite") or \
        named_covered.get("same_form")
    # A small-operation chain binds no part: with a supplyable
    # composite candidate present it needs a single_reason.
    chained = {**task, "criterion": "文字列リストの連結→前後の空白を除去"}
    assert lf.single_skill_covered(store, chained)["noncumulative"]


def _candidate(ast, score):
    return (score, 1, {"ast": ast, "type": ast.get("type", "text")})


def test_finalists_reserve_composed_direct_and_without():
    call = {"op": "call", "skill": "s1", "type": "text",
            "args": [{"op": "input", "type": "texts"}]}
    composed = {"op": "strip", "type": "text", "args": [call]}
    plain = {"op": "research_compare", "type": "text",
             "args": [{"op": "input", "type": "texts"}]}
    ranking = [_candidate(plain, 1.0)] + [
        _candidate({"op": f"op{i}", "type": "text",
                    "args": [{"op": "input", "type": "texts"}]}, 1.0)
        for i in range(6)]
    ranking += [_candidate(composed, 0.5), _candidate(call, 0.4)]
    finalists = _finalists(ranking)
    asts = [row["program"]["ast"] for row in finalists]
    assert composed in asts          # composed arm reserved
    assert call in asts              # direct reuse arm reserved
    assert any(not _is_composed(a) and a.get("op") != "call"
               for a in asts)        # without-skill arm present
    comparison = reuse_comparison(finalists)
    assert comparison["skill_ids"] == ["s1"]
    assert comparison["composed_best_train_score"] == 0.5


def test_dependencies_recorded_from_ast():
    call = {"op": "call", "skill": "s1", "type": "text",
            "args": [{"op": "input", "type": "texts"}]}
    composed = {"op": "strip", "type": "text", "args": [call]}
    assert dependencies(composed) == ["s1"]
    assert dependencies({"op": "research_compare", "type": "text",
                         "args": [{"op": "input", "type": "texts"}]}) == []
