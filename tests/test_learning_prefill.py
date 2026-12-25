import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva.cognition.learning_prefill import draft_learning_task, draft_packet
from eva.cognition.session import LEARNING_BRIEF


def test_short_intent_fills_all_fields():
    task, filled = draft_learning_task("資料間の条件一致と分岐の列挙")
    assert task["criterion"] == "資料間の条件一致と分岐の列挙"
    assert task["operation"] == task["criterion"]
    assert task["dataset"] == task["criterion"][:64]
    assert task["input_type"] == task["output_type"] == "texts"
    assert task["collection"]
    assert set(filled) >= {"criterion", "operation", "dataset",
                           "collection", "input_type", "output_type"}


def test_explicit_values_are_kept():
    task, filled = draft_learning_task(
        "意図", {"criterion": "手順の順序点検", "dataset": "retrieval_docs",
                 "input_type": "text", "output_type": "texts",
                 "method": "自分の学習方法"})
    assert task["criterion"] == "手順の順序点検"
    assert task["dataset"] == "retrieval_docs"
    assert task["input_type"] == "text"
    assert task["method"] == "自分の学習方法"
    assert "dataset" not in filled and "criterion" not in filled


def test_no_intent_no_draft():
    assert draft_learning_task("") == (None, [])
    assert draft_packet("") is None
    assert draft_packet("   ", {}) is None


def test_draft_packet_shows_acceptance_preview_without_submitting():
    packet = draft_packet("資料間の条件一致と分岐の列挙")
    assert packet["learning_task"]["criterion"]
    assert packet["prefilled_fields"]
    assert packet["acceptance_preview"]["status"] in {
        "criterion_triple_authorized",
        "criterion_triple_outside_approved_references"}
    assert "直して送ってもよい" in packet["note"]


def test_taste_only_intent_is_not_forced_through():
    packet = draft_packet("良い文章とは何かという感性の判断")
    # The draft may exist, but acceptance is not relaxed: taste-only
    # wording stays outside the approved references.
    if packet is not None:
        assert packet["acceptance_preview"]["status"] == \
            "criterion_triple_outside_approved_references"


def test_learning_brief_requires_no_field():
    # Choosing prepare_learning must not demand the full form; a short
    # intent in any one field is enough for the executor to prefill.
    assert LEARNING_BRIEF["required"] == []
