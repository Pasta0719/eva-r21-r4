"""Prepare-learning funnel, search repair, and budget recording fixes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva.cognition import session_prompt, session_search


def plan(**kw):
    base = {"terms": ["alpha"], "scope": "both", "files": []}
    base.update(kw)
    return {"search_plan": base}


def test_both_scope_with_files_and_terms_executes():
    out = session_search.plan_for(plan(files=["a.md"]))
    assert out["scope"] == "both" and out["files"] == ["a.md"]


def test_both_scope_two_files_terms_executes():
    out = session_search.plan_for(plan(files=["a.md", "b.md"]))
    assert out["scope"] == "both" and len(out["files"]) == 2


def test_memory_scope_with_file_widens_to_both():
    out = session_search.plan_for(plan(scope="memory", files=["a.md"]))
    assert out["scope"] == "both"
    assert "file_scope_widened_to_both" in out["repairs"]


def test_compare_both_file_narrows_to_documents():
    out = session_search.plan_for(
        plan(terms=["alpha", "beta"], files=["a.md"], mode="compare"))
    assert out["scope"] == "documents"


def test_symbol_terms_dropped_before_length_check():
    long_symbol = "!" * 100
    out = session_search.plan_for(plan(terms=["alpha", long_symbol]))
    assert out["terms"] == ["alpha"]


def test_completion_instructions_carry_search_error_guide():
    text = session_prompt.completion_instructions(
        "recall",
        {"search_error_feedback": {"cause": "terms_exceed_total_length"}},
        False, False)
    assert "160" in text


def test_menu_guide_distinguishes_defer_and_prepare():
    guide = session_prompt.menu_guide(["recall", "prepare_learning", "defer"])
    assert "学習課題化" in guide and "離れる" in guide
