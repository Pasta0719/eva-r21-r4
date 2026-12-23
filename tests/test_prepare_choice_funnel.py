"""Prepare-learning choice funnel, path filenames, funnel diagnostics."""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eva.cognition import session_prompt, session_search


def plan(**kw):
    base = {"terms": ["alpha"], "scope": "both", "files": []}
    base.update(kw)
    return {"search_plan": base}


def test_path_filename_with_terms_reduces_to_basename():
    out = session_search.plan_for(plan(files=["docs/sub/a.md"]))
    assert out["files"] == ["a.md"]
    # Path form and basename form are the same condition/fingerprint.
    assert out == session_search.plan_for(plan(files=["a.md"]))


def test_windows_path_filename_with_terms_reduces():
    out = session_search.plan_for(plan(files=[r"C:\Users\PC_user\notes\b.md"]))
    assert out["files"] == ["b.md"]


def test_path_filename_uncatalogued_still_executes_with_terms():
    out = session_search.plan_for(
        plan(files=["public/unknown.md"]), catalogue={"N1": {"id": "x", "file": "a.md", "sha256": "s"}})
    assert out["files"] == ["unknown.md"]


def test_lines_path_without_catalogue_executes_as_basename():
    out = session_search.plan_for(
        {"search_plan": {"terms": [], "scope": "documents",
                         "files": ["docs/a.md"], "mode": "lines",
                         "lines": [1, 5]}})
    assert out["files"] == ["a.md"] and out["mode"] == "lines"


def test_line_reference_and_traversal_forms():
    out = session_search.plan_for(plan(files=["dir/file.py:10-20"]))
    assert out["files"] == ["file.py"]
    for bad in ("../user.txt", "study: results", "docs/"):
        try:
            session_search.plan_for(plan(files=[bad]))
        except session_search.SearchPlanError as error:
            assert error.details["cause"] == "filename_must_be_basename"
        else:
            raise AssertionError(f"{bad} must refuse")


def test_wire_guide_states_basename_rule():
    assert "basename" in session_search.WIRE_GUIDE


def test_supply_guide_discloses_acceptance_scope_and_gap_kinds():
    guide = session_prompt.SUPPLY_GUIDE
    assert "64種" in guide and "合成" in guide
    assert "知識" in guide and "操作" in guide and "defer" in guide


def test_menu_meaning_discloses_supply_wait():
    guide = session_prompt.menu_guide(["recall", "prepare_learning", "defer"])
    assert "供給待ち" in guide and "操作の不足" in guide


def test_feedback_guides_carry_exit_only_when_prepare_offered():
    review = {"status": "no_local_match",
              "term_feedback": {"terms_seen_nowhere": [0], "term_count": 1,
                                "best_window_term_count": 0}}
    assert "prepare_learning" in session_prompt.search_feedback_guide(review, True)
    assert "prepare_learning" not in session_prompt.search_feedback_guide(review, False)
    err = {"cause": "filename_must_be_basename"}
    assert "prepare_learning" in session_prompt.search_error_guide(err, True)
    assert "prepare_learning" not in session_prompt.search_error_guide(err, False)
    assert "prepare_learning" in session_prompt.citation_feedback_guide(
        "invalid_unknown_citation_id", True)
    assert "prepare_learning" not in session_prompt.citation_feedback_guide(
        "invalid_unknown_citation_id", False)


def test_diagnostics_funnel_counts_offered_and_split_selected(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "analyse", Path(__file__).resolve().parents[1] / "Analyse-Diagnostics.py")
    analyse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyse)
    db = tmp_path / "eva.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE operational (body TEXT)")
    session = {"kind": "cognition_session", "journal": [
        {"kind": "interpretation", "status": "provisional_grounded",
         "action": "recall", "citation": "span_selected", "at": "2026-12-23"},
        {"kind": "interpretation", "status": "provisional_grounded",
         "citation": "span_selected", "at": "2026-12-23"},
    ]}
    receipt = {"kind": "session_input_history", "session_id": "s1",
               "reason_call": 1, "at": "2026-12-23",
               "input_audit": {"offered_actions": ["recall", "prepare_learning"],
                               "preparation_gate": "offered",
                               "selected_action": "recall"}}
    for body in (session, receipt):
        con.execute("INSERT INTO operational VALUES (?)", (json.dumps(body),))
    con.commit()
    con.close()
    out = analyse.aggregate_db(str(db))
    assert out["offered_action"]["prepare_learning"] == 1
    assert out["preparation_gate"]["offered"] == 1
    assert out["split_selected_action"]["recall"] == 1
    assert out["reason_turns"] == 1
    assert out["selected_action"]["recall"] == 1
    assert out["selected_action"]["pre_measurement"] == 1
