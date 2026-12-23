"""Input-budget refusals on Daily (2026-12-23 real-machine aggregate).

19 sessions produced 19 PromptBudgetExceeded before HTTP and no
learning_preparation: the full single-call contract routinely exceeded
the 8192 UTF-8 byte estimate, the split recovery only engaged on the
next turn, calibration never engaged for Japanese/JSON payloads, and
the split-complete recall rule omitted parts of the executable search
contract the validator enforces.
"""
from types import SimpleNamespace

from eva.cognition import session, session_prompt, session_search
from eva.intelligence.prompt_budget import LocalUsage


def test_daily_reason_turns_use_compact_projection_from_first_turn():
    assert session._daily_compact(SimpleNamespace(daily=object()))
    assert not session._daily_compact(SimpleNamespace(daily=None))
    assert not session._daily_compact(SimpleNamespace())


def test_calibration_engages_for_japanese_json_ratio():
    usage = LocalUsage()
    # Observed shape: ~0.55 tokens per UTF-8 byte on mixed payloads.
    usage.observe(6000, 3300, 8192)
    usage.observe(6500, 3575, 8192)
    factor = usage.factor(6200)
    assert factor is not None
    # Still conservative: planned estimate stays above observed tokens.
    assert 6200 * factor > 6200 * 0.55
    assert factor < 0.85


def test_calibration_still_refuses_thin_evidence():
    usage = LocalUsage()
    usage.observe(6000, 3300, 8192)
    assert usage.factor(6200) is None  # one sample is not calibration
    usage.observe(6500, 3575, 8192)
    assert usage.factor(60000) is None  # not comparable to samples


def test_completion_recall_rule_states_full_search_contract():
    text = session_prompt.completion_instructions(
        "recall", {}, comparing=False, attachment=False)
    assert session_search.WIRE_GUIDE in text


def test_search_path_selector_resolves_to_unique_catalogued_basename():
    catalogue = {"N1": {"id": "doc1", "sha256": "a" * 64,
                        "file": "notes.md"}}
    plan = {"search_plan": {"terms": ["alpha"], "scope": "documents",
                            "files": ["docs/notes.md"]}}
    conditions = session_search.plan_for(plan, catalogue)
    assert conditions["files"] == ["notes.md"]
    assert conditions["document"]["id"] == "doc1"


def test_search_path_selector_refuses_ambiguous_or_unknown():
    catalogue = {"N1": {"id": "d1", "sha256": "a" * 64, "file": "notes.md"},
                 "N2": {"id": "d2", "sha256": "b" * 64, "file": "notes.md"}}
    for files in (["docs/notes.md"], ["docs/unknown.md"]):
        plan = {"search_plan": {"terms": ["alpha"], "scope": "documents",
                                "files": files}}
        try:
            session_search.plan_for(plan, catalogue)
        except session_search.SearchPlanError as error:
            assert error.details["cause"] == "filename_must_be_basename"
        else:
            raise AssertionError(files)


def test_brief_preserves_search_error_when_truncating():
    entry = {"kind": "method_failure", "at": "2026-12-23",
             "status": "invalid_local_search_conditions",
             "action": "recall", "reason": "x" * 500,
             "search_error": {"cause": "file_selector_requires_documents_scope",
                              "scope": "both", "mode": "terms",
                              "term_count": 2, "file_count": 1,
                              "line_range_supplied": False,
                              "catalogue_binding": "none"}}
    out = session.brief(entry)
    assert out["search_error"]["cause"] == \
        "file_selector_requires_documents_scope"
