"""Reason gate: single proposals need a written reason; each single
attempt strengthens the composite recommendation and the reason."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from test_single_cost import FakeStore, TASK, COVERED, _returned

SHORT = "複合では条件が落ちて解けないため単体が要る"
MID = ("複合では途中の変換で条件が落ちて解けない。"
       "既存能力は別教材でしか確かめていないため、まず単体で確かめる")
LONG = ("複合では途中の変換で条件が落ちて解けない根拠がある。"
        "既存能力との違いは、対象の条件の種類が新しいことである。"
        "単体で得られる新しい能力は、その条件を落とさず列挙することである")


def test_no_reason_single_is_not_accepted():
    assert not lf.single_reason_check(TASK, 1)
    assert not lf.single_reason_check({**TASK, "single_reason": "  "}, 1)
    # Restating the task is not a reason.
    assert not lf.single_reason_check(
        {**TASK, "single_reason": TASK["operation"]}, 1)
    fb = lf.single_return_feedback(FakeStore(), {"id": "a", "journal": []},
                                   TASK, COVERED)
    assert "理由が書かれていない単体提案は受理しない" in fb["detail"]
    assert "説明できれば単体も通る" in fb["detail"]
    assert "single_reason" in fb["detail"]


def test_reason_written_single_passes_and_escalates():
    assert lf.single_reason_check({**TASK, "single_reason": SHORT}, 1)
    # The same short reason no longer suffices on later attempts.
    assert not lf.single_reason_check({**TASK, "single_reason": SHORT}, 2)
    assert lf.single_reason_check({**TASK, "single_reason": MID}, 2)
    assert not lf.single_reason_check({**TASK, "single_reason": MID}, 4)
    assert lf.single_reason_check({**TASK, "single_reason": LONG}, 4)


def test_accepted_singles_count_toward_escalation():
    accepted = {"kind": "learning_preparation",
                "task": {**TASK, "single_reason": SHORT}}
    row = {"id": "a", "journal": [_returned(), accepted]}
    assert lf.single_attempt_count(FakeStore(), row, TASK) == 2
    fb = lf.single_return_feedback(FakeStore(), row, TASK, COVERED)
    assert fb["repeat_count"] == 3
    assert "複合課題を勧める" in fb["detail"]


def test_recommendation_strengthens_each_attempt():
    store = FakeStore()
    first = lf.composite_recommendation(store, 1)["detail"]
    second = lf.composite_recommendation(store, 2)["detail"]
    fourth = lf.composite_recommendation(store, 4)["detail"]
    assert "候補である" in first
    assert "勧める" in second and "強く" not in second
    assert "強く勧める" in fourth
    for detail in (first, second, fourth):
        assert "複合候補を1つ示す" in detail
