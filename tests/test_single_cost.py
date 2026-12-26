"""Single-skill repeat cost: concrete composite candidate on return,
escalating reason requirement."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf

SKILLS = {
    "s1": {"task": "combination_texts_docs", "input_type": "texts",
           "output_type": "text", "description": "資料間の条件一致・分岐の列挙"},
    "s2": {"task": "retrieval_assessment_docs", "input_type": "texts",
           "output_type": "text", "description": "手順の順序と不足の点検"},
}
TASK = {"dataset": "new_docs", "input_type": "texts", "output_type": "text",
        "operation": "compare", "criterion": "match"}
COVERED = {"skill_id": "s1", "description": SKILLS["s1"]["description"]}


class FakeStore:
    def __init__(self, sessions=None):
        self._sessions = sessions or []

    def get(self, table, key, default=None):
        skill = SKILLS.get(key, default)
        return ({**skill, "certification": {"status": "certified", "generation_counted": True}}
                if isinstance(skill, dict) and table == "skills"
                and "certification" not in skill else skill)

    def genome(self):
        return {"inherited_skill_ids": list(SKILLS)}

    def rows(self, table, limit=100, **filters):
        return [(s["id"], s) for s in self._sessions]


def _returned(shape=("texts", "text")):
    return {"kind": "no_progress",
            "status": "already_covered_by_inherited_skill",
            "task_shape": ["old_docs", *shape]}


def test_first_return_shows_one_concrete_composite_candidate():
    row = {"id": "a", "journal": []}
    fb = lf.single_return_feedback(FakeStore(), row, TASK, COVERED)
    assert fb["repeat_count"] == 1
    # The concrete candidate shown is a writable form including a
    # not-yet-owned act; the known x known pair's chain form is a
    # type mismatch acceptance would return, so it is not shown.
    assert fb["composite_candidate"]["skills"][0] == \
        SKILLS["s1"]["description"]
    assert fb["composite_candidate"]["includes_unacquired_act"]
    assert fb["composite_candidate"]["criterion_form"]
    assert "複合候補を1つ示す" in fb["detail"]
    assert "複合候補では解けないことを説明すること" in fb["detail"]
    assert "一文" in fb["detail"]
    assert "命令ではなく" in fb["detail"]


def test_repeat_escalates_reason_requirement():
    row = {"id": "a", "journal": [_returned()]}
    fb = lf.single_return_feedback(FakeStore(), row, TASK, COVERED)
    assert fb["repeat_count"] == 2
    assert "2回目" in fb["detail"]
    assert "複合候補では解けない根拠" in fb["detail"]

    row = {"id": "a", "journal": [_returned()] * 3}
    fb = lf.single_return_feedback(FakeStore(), row, TASK, COVERED)
    assert fb["repeat_count"] == 4
    assert "4回目" in fb["detail"]
    assert "3点" in fb["detail"]


def test_repeat_count_spans_sessions_and_shapes():
    other = {"id": "b", "journal": [_returned(), _returned(("nums", "num"))]}
    row = {"id": "a", "journal": [_returned()]}
    # Own journal counted once even if the session also appears in rows.
    store = FakeStore([row, other])
    assert lf.single_return_count(store, row, TASK) == 2
    # A different shape starts fresh.
    assert lf.single_return_count(
        store, row, {**TASK, "input_type": "nums",
                     "output_type": "num"}) == 1
