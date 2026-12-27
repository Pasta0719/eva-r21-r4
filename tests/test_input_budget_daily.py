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
    # Observed shape: measured tokens ~0.55x the cold estimate on
    # mixed payloads.  Calibration is a multiplier on the cold
    # estimate and must engage in this direction too.
    usage.observe(9000, 3300, 8192, cold=6000)
    usage.observe(9750, 3575, 8192, cold=6500)
    factor = usage.multiplier(6200, 9300)
    assert factor is not None
    # Still conservative: planned estimate stays above observed tokens.
    assert 6200 * factor > 6200 * 0.55
    assert factor < 1


def test_calibration_still_refuses_thin_evidence():
    usage = LocalUsage()
    usage.observe(9000, 3300, 8192, cold=6000)
    # One sample is not calibration.
    assert usage.multiplier(6200, 9300) is None
    usage.observe(9750, 3575, 8192, cold=6500)
    # Not comparable in size to the samples.
    assert usage.multiplier(60000, 90000) is None
    # Not comparable in composition (bytes per cold token).
    assert usage.multiplier(6200, 6200) is None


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


def test_search_path_selector_ambiguous_or_unknown_binds_nothing():
    # Path form and basename form are the same selector (see
    # test_prepare_choice_funnel): an ambiguous or uncatalogued basename
    # executes unbound -- the retrieval layer excludes ambiguous
    # same-name snapshots and reports uncatalogued names as
    # explicit_not_observed -- instead of a form-only refusal loop.
    # It must never bind to one of the ambiguous snapshots.
    catalogue = {"N1": {"id": "d1", "sha256": "a" * 64, "file": "notes.md"},
                 "N2": {"id": "d2", "sha256": "b" * 64, "file": "notes.md"}}
    for files, basename in ((["docs/notes.md"], "notes.md"),
                            (["docs/unknown.md"], "unknown.md")):
        plan = {"search_plan": {"terms": ["alpha"], "scope": "documents",
                                "files": files}}
        conditions = session_search.plan_for(plan, catalogue)
        assert conditions["files"] == [basename]
        assert conditions.get("document") is None
        basename_plan = {"search_plan": {"terms": ["alpha"],
                                         "scope": "documents",
                                         "files": [basename]}}
        assert conditions == session_search.plan_for(basename_plan, catalogue)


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
