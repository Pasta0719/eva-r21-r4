"""Search near-miss feedback and partial citation binding.

Both changes are form-failure removal only: retrieval conditions and
citation binding rules are unchanged. A zero-result search now reports
which form of miss happened, and a bad corroborating citation span no
longer discards a bound primary span (a failed primary is never promoted
from a later span).
"""
import importlib.util
import json
import sqlite3
from pathlib import Path

from eva.cognition import citation_spans, session_prompt
from eva.cognition.grounding import CitationError
from eva.cognition.session_search import TermFeedback


def test_term_feedback_seen_nowhere():
    feedback = TermFeedback(["alpha", "beta"])
    feedback.observe({"alpha"})
    feedback.observe(set())
    summary = feedback.summary()
    assert summary["terms_seen_nowhere"] == [1]
    assert summary["terms_seen_somewhere"] == [0]
    assert summary["best_window_term_count"] == 1
    assert summary["missing_in_best_window"] == [1]


def test_term_feedback_not_co_located_and_full():
    feedback = TermFeedback(["alpha", "beta"])
    feedback.observe({"alpha"})
    feedback.observe({"beta"})
    summary = feedback.summary()
    assert summary["terms_seen_nowhere"] == []
    assert summary["best_window_term_count"] == 1
    feedback.observe({"alpha", "beta"})
    summary = feedback.summary()
    assert summary["best_window_term_count"] == 2
    assert summary["missing_in_best_window"] == []


def test_term_feedback_empty_terms():
    assert TermFeedback([]).summary() is None


def _review(**overrides):
    review = {"status": "no_local_match", "truncated": False,
              "duplicate_windows": 0}
    review.update(overrides)
    return review


def test_search_guide_seen_nowhere():
    guide = session_prompt.search_feedback_guide(_review(term_feedback={
        "term_count": 2, "best_window_term_count": 1,
        "terms_seen_nowhere": [1]}))
    assert "どこにも無かった" in guide
    assert "繰り返さない" in guide


def test_search_guide_not_co_located_suggests_compare():
    guide = session_prompt.search_feedback_guide(_review(term_feedback={
        "term_count": 2, "best_window_term_count": 1,
        "terms_seen_nowhere": []}))
    assert "compare" in guide


def test_search_guide_ambiguous_suggests_catalogue_id():
    guide = session_prompt.search_feedback_guide(_review(
        known_without_usable_excerpt=[
            {"name": "x", "reason": "ambiguous_snapshot"}]))
    assert "catalogue_id" in guide


def test_search_guide_silent_on_success():
    assert session_prompt.search_feedback_guide(
        {"status": "records_retrieved_unassessed"}) == ""
    assert session_prompt.search_feedback_guide(None) == ""


def test_citation_guide_per_code():
    assert "quote_spans" in session_prompt.citation_feedback_guide(
        "invalid_citation_span_not_supplied")
    assert "短く" in session_prompt.citation_feedback_guide(
        "invalid_quote_mismatch")
    assert session_prompt.citation_feedback_guide("unknown_code")


def _bind_one_factory(bad):
    def bind_one(token):
        if token in bad:
            raise CitationError("invalid_unknown_citation_span_id")
        return ({"bound_id": token}, "span_selected", None)
    return bind_one


def test_bind_primary_bad_corroborating_keeps_primary():
    primary, corroborating, rejections, bound = citation_spans.bind_primary(
        ("O1.1", "O2.1", "O3.999"), _bind_one_factory({"O3.999"}))
    assert primary[0]["bound_id"] == "O1.1"
    assert [c["bound_id"] for c in corroborating] == ["O2.1"]
    assert rejections == [{"position": 2,
                           "code": "invalid_unknown_citation_span_id"}]
    assert bound == 1


def test_bind_primary_failed_primary_never_promoted():
    primary, corroborating, rejections, bound = citation_spans.bind_primary(
        ("O1.999", "O2.1"), _bind_one_factory({"O1.999"}))
    assert primary is None
    assert corroborating == []
    assert rejections[0]["position"] == 0
    # Counted for diagnostics only.
    assert bound == 1


def test_completion_instructions_carry_guides():
    packet = {"pending_search_review": _review(term_feedback={
                  "term_count": 2, "best_window_term_count": 1,
                  "terms_seen_nowhere": [1]}),
              "citation_feedback": {"code": "invalid_quote_mismatch"}}
    text = session_prompt.completion_instructions(
        "recall", packet, comparing=False, attachment=False)
    assert "どこにも無かった" in text
    assert "短く" in text


def test_diagnostics_aggregate_new_fields(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "analyse_diagnostics",
        Path(__file__).resolve().parents[1] / "Analyse-Diagnostics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    db = tmp_path / "eva.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE operational (id TEXT, body TEXT, updated TEXT)")
    journal = [
        {"kind": "retrieval", "status": "no_local_match", "at": "2026-12-23",
         "search": {"matches": "no_match_in_searched_records",
                    "truncated": False, "known_without_usable_excerpt": [],
                    "term_feedback": {"term_count": 2,
                                      "best_window_term_count": 1,
                                      "terms_seen_nowhere": [1]}}},
        {"kind": "interpretation", "status": "provisional_grounded",
         "at": "2026-12-23", "citation": "span_selected",
         "citation_rejections": [
             {"position": 2, "code": "invalid_unknown_citation_span_id"}],
         "secondary_spans_bound": 1},
        {"kind": "interpretation", "status": "unbound_proposal",
         "at": "2026-12-23", "citation": "invalid_unknown_citation_span_id",
         "citation_rejections": [
             {"position": 0, "code": "invalid_unknown_citation_span_id"}],
         "secondary_spans_bound": 1},
    ]
    body = json.dumps({"kind": "cognition_session", "journal": journal})
    con.execute("INSERT INTO operational VALUES ('s1', ?, '2026-12-23')",
                (body,))
    con.commit()
    con.close()
    out = module.aggregate_db(str(db))
    assert out["search_term_feedback_class"] == {"term_seen_nowhere": 1}
    assert out["citation_rejection_code"] == {
        "invalid_unknown_citation_span_id": 2}
    assert out["secondary_spans_bound_total"] == 2
    assert out["primary_failed_secondary_bound"] == 1
