"""QA2 recheck: holes found re-asking the fifteen repaired stages."""
import os
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
sys.path.insert(0, os.path.dirname(__file__))

from eva.cognition import design_findings, session
from eva.learning.certification import (
    assess, generation_mark_discrepancies, reconcile_generation_marks)
from eva.learning.model_baseline import _normalise
from eva.memory import (
    Knowledge, Store, confirm_correction_quote,
    recent_owner_corrections)
from test_certification import _skill, _store_with


def test_quote_cut_before_negation_never_confirms(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.episode("dialogue", "好きなのは赤7じゃないよ",
                  {"source": "dialogue"})
    assert confirm_correction_quote(
        store, "好きなのは赤7", topic="好きなの") is None
    assert recent_owner_corrections(store) == []
    # The full negated wording is the owner's statement.
    assert confirm_correction_quote(
        store, "好きなのは赤7じゃない", topic="好きなの")
    store.close()


def test_number_reading_preserves_value():
    assert _normalise(".5", 0.5)[:2] == (0.5, True)
    assert _normalise("1,5", 1.5)[:2] == (1.5, True)
    assert _normalise("1,000", 1000)[:2] == (1000.0, True)
    # Malformed kanji numerals are unreadable, not another number.
    assert not _normalise("一二", 2)[1]
    assert not _normalise("十十", 20)[1]
    assert _normalise("三百五", 305)[:2] == (305.0, True)


def test_practical_numbers_must_be_consistent():
    skill = _skill()
    skill["practical_verification"] = {
        **skill["practical_verification"],
        "distinct_expected": 99, "majority_share": -1.0,
        "trivial_best_passed": -3}
    verdict = assess(skill, skill["certification_evidence"])
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["practical_transfer"]["reason"] == \
        "practical_evidence_incomplete_or_inconsistent"


def test_generation_mark_below_two_and_invalid_acquired_repair(
        tmp_path):
    store = _store_with(_skill(), tmp_path)
    from eva.learning.certification import certify_sweep
    certify_sweep(store)
    skill = store.get("skills", "s1")
    skill["certification"] = {
        **skill["certification"], "generation_certified": 1}
    skill["generation_acquired"] = "不明"
    store.put("skills", "s1", skill)
    kinds = {row["kind"]
             for row in generation_mark_discrepancies(store)}
    assert "certified_mark_below_two" in kinds
    assert "invalid_generation_acquired" in kinds
    repair = reconcile_generation_marks(store)
    assert repair["status"] == "repaired"
    assert repair["discrepancies_after"] == []
    fixed = store.get("skills", "s1")
    assert fixed["generation_acquired"] is None
    assert fixed["generation_acquired_invalid"] == "不明"
    store.close()


def test_backlog_trickle_refunded_when_no_admission(tmp_path):
    store = Store(tmp_path / "eva.db")
    now = datetime(2026, 12, 28, 5, 0, tzinfo=timezone.utc)
    app = SimpleNamespace(
        store=store,
        _session_sweep_counts={"backlog_deferred": 10,
                               "at": now.isoformat()})
    assert session._admission_blocked_by_backlog(app, now)
    later = now + timedelta(
        seconds=session.BACKLOG_BLOCK_MAX_SECONDS)
    app._session_sweep_counts["at"] = later.isoformat()
    assert not session._admission_blocked_by_backlog(app, later)
    session._refund_backlog_trickle(app)
    # The unused share is available again immediately.
    assert not session._admission_blocked_by_backlog(app, later)
    assert app._backlog_backpressure["trickle_admissions"] == 1
    store.close()


def test_hypothesis_prediction_only_judged_where_evidence_speaks(
        tmp_path):
    store = Store(tmp_path / "eva.db")
    row = {"id": "cognition-session:" + "c" * 64}
    key = design_findings.archive_declared(store, row, {
        "target": "learning", "contrast": "順序を変える",
        "prediction": "uncertain",
        "hypothesis": "候補を先に列挙すると複合が増える",
        "next_action": "まず候補を列挙する"})
    assert key
    method_id = store.get("operational", key)["verification"][
        "method_id"]
    store.put("operational",
              "proposed_learning_method:" + method_id, {
                  **store.get(
                      "operational",
                      "proposed_learning_method:" + method_id),
                  "status": "retired"})
    summaries = design_findings.verify_pending(store)
    assert summaries[0]["status"] == "retired_not_adopted"
    record = store.get("operational", key)
    assert record["verification"]["prediction_supported"] is None
    store.close()


def test_corrupted_regression_cases_are_not_called_repaired(tmp_path):
    from test_adoption_system_failures import EvolutionCase
    case = EvolutionCase()
    case.setUp()
    try:
        skill_id = case.adopt_sort()
        skill = case.store.get("skills", skill_id)
        skill["regression_outputs"] = [
            ["wrong"] for _ in skill["regression_outputs"]]
        skill["evaluation_results"] = []
        skill["training_examples"] = []
        case.store.put("skills", skill_id, skill)
        entries = case.evolution.repair_regression_cases(
            skill_ids=[skill_id])
        assert entries[0]["status"] == \
            "unrepairable_cases_unverified"
    finally:
        case.tearDown()
