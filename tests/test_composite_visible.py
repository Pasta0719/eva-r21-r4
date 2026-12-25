"""Composite candidates and return reasons visible where tasks are written.

EVA repeated single proposals 77 times because at the complete
stage (where learning_task is written) there was no composite
guide, shrink dropped composite_candidates, and brief() truncated
the return reason away.  These tests pin the writing-stage guide,
the composite draft, shrink/droppable survival, and the summary.
Single is not banned and no conclusion is handed over.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session, session_prompt
from test_single_cost import FakeStore, TASK, COVERED

CANDIDATES = [{
    "skills": ["資料間の条件一致・分岐の列挙", "手順の順序と不足の点検"],
    "input_type": "texts", "output_type": "text",
    "shape": "texts -> text -> split -> texts -> text",
}]


def test_writing_guide_names_candidate_example_and_adapters():
    guide = lf.composite_writing_guide(CANDIDATES)
    assert "資料間の条件一致・分岐の列挙" in guide
    assert "手順の順序と不足の点検" in guide
    assert "split" in guide and "first_text" in guide
    assert "記入例" in guide and "input_type=texts" in guide
    assert "output_type=text" in guide
    assert "単体も説明できれば通る" in guide
    assert lf.composite_writing_guide([]) == ""
    assert lf.composite_writing_guide(None) == ""


def test_composite_draft_is_sendable_form():
    draft = lf.composite_draft(CANDIDATES, "条件の一致を確かめたい")
    task = draft["learning_task"]
    assert task["input_type"] == "texts" and task["output_type"] == "text"
    assert "組み合わせ" in task["operation"]
    assert "資料間の条件一致・分岐の列挙" in task["operation"]
    assert task["dataset"] == "条件の一致を確かめたい"
    # Declaration alone is not a composite: the draft's overall shape
    # matches an inherited skill and its criterion is not a two-step
    # form, so sending it verbatim is returned with the reason, and
    # the draft note says so instead of promising acceptance.
    covered = lf.single_skill_covered(FakeStore(), task)
    assert covered["declared_composite"] is True
    assert "宣言文だけでは複合にならない" in draft["note"]
    assert lf.composite_draft([]) is None
    assert lf.composite_draft(None) is None


def test_complete_instructions_carry_composite_guide_and_example():
    packet = {"composite_candidates": CANDIDATES,
              "composite_draft": lf.composite_draft(CANDIDATES)}
    text = session_prompt.completion_instructions(
        "prepare_learning", packet, False, False)
    assert "複合課題の書き方" in text
    assert "記入例" in text and "composite_draft" in text
    # Other actions do not carry it.
    other = session_prompt.completion_instructions(
        "recall", packet, False, False)
    assert "複合課題の書き方" not in other
    # No candidates: no guide, single writing unchanged.
    plain = session_prompt.completion_instructions(
        "prepare_learning", {}, False, False)
    assert "複合課題の書き方" not in plain


def test_stage_packet_keeps_composite_for_prepare_only():
    packet = {"composite_candidates": CANDIDATES,
              "composite_draft": lf.composite_draft(CANDIDATES),
              "learning_draft": {"learning_task": {}},
              "session": {}, "current_eva": {}}
    complete = session_prompt.stage_packet(
        packet, "complete", "prepare_learning")
    assert complete["composite_candidates"] == CANDIDATES
    assert "composite_draft" in complete
    recall = session_prompt.stage_packet(packet, "complete", "recall")
    assert "composite_candidates" not in recall
    assert "composite_draft" not in recall


def test_return_feedback_summary_and_brief_survival():
    fb = lf.single_return_feedback(
        FakeStore(), {"id": "a", "journal": []}, TASK, COVERED)
    assert "返却" in fb["summary"]
    assert "複合課題に切り替えるか" in fb["summary"]
    assert "single_reason" in fb["summary"]
    assert len(fb["summary"]) <= 320
    entry = {"kind": "no_progress", "at": "2026-12-25T00:00:00Z",
             "status": "already_covered_by_inherited_skill",
             "summary": fb["summary"], "detail": fb["detail"] * 3,
             "repeat_count": fb["repeat_count"],
             "task_shape": ["d", "texts", "texts"],
             "composite_candidate": fb["composite_candidate"]}
    briefed = session.brief(entry)
    assert briefed["summary"] == fb["summary"]
    assert briefed["repeat_count"] == fb["repeat_count"]
    assert briefed["composite_candidate"] == fb["composite_candidate"]
    # Legacy entries without summary still surface their detail.
    legacy = dict(entry); legacy.pop("summary")
    assert "既にできる単体課題" in session.brief(legacy)["summary"]


def test_droppable_order_keeps_composite_and_outcomes_late():
    order = session._DROPPABLE_PACKET_FIELDS
    for field in ("composite_candidates", "composite_draft",
                  "learning_draft", "recent_outcomes"):
        assert order.index(field) > order.index("memories")
        assert order.index(field) > order.index("datasets")
