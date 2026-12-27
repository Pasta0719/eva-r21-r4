"""QA2-C slice: baseline format/remeasure, practical discrimination,
certification evidence completeness, generation-mark repair.

Each test pins the exit, not only the enumeration: an unmeasured
baseline is retried / kept pending / replaced by a later measured
record; practical cases must beat trivial strategies, not merely
have two distinct answers; a gate with its numbers missing is
undetermined, never a pass; generation marks are repaired to
match certification status, with history kept.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
sys.path.insert(0, os.path.dirname(__file__))
from eva.learning import Task
from eva.learning.certification import (
    assess, certify_sweep, generation_mark_discrepancies,
    is_certified, reconcile_generation_marks)
from eva.learning.daily_growth import (
    MIN_REPRODUCIBILITY_TRIALS, REPRODUCIBILITY_TRIALS,
    reproducibility_verdict)
from eva.learning.model_baseline import _normalise, measure
from eva.learning.practical_verification import (
    _discrimination, verify_skill)
from eva.memory import Store
from test_certification import _skill, _store_with
from test_model_baseline import FakeDeliberation, _task
from test_practical_verification import COMPARE


# ------------------------------------------------------------------
# 1. Baseline: type-directed reading and the re-measure exit.
def test_normalise_reads_representations_not_spelling_lists():
    cases = [
        ("３００", 300), ("1,000", 1000), ("1/2", 0.5),
        ("50%", 0.5), ("三百五", 305), ("二万", 20000),
        ("○", True), (1, True), (0, False), ("True。", True),
        (3, "3"), (True, "true"),
        ("a、b", ["a", "b"]), ("[1, 2]", [1, 2]),
        ('{"x": 1}', {"x": 1}), ("x=1\ny=2", {"x": 1, "y": 2}),
        ([["x", 1]], {"x": 1}), (None, None),
    ]
    for observed, expected in cases:
        value, readable, _folded = _normalise(observed, expected)
        assert readable, (observed, expected)
        assert value == expected, (observed, expected, value)


def test_readable_wrong_content_is_not_format_mismatch():
    # Wrong length / missing key: shape readable, content wrong.
    # Counting these as format mismatch would turn a measured
    # wrong answer into an unmeasured instrument failure.
    for observed, expected in (([1], [1, 2]), ([1, 2, 3], [1, 2]),
                               ({"x": 1}, {"x": 1, "y": 2}),
                               ({"x": 1, "z": 9}, {"x": 1})):
        _value, readable, _folded = _normalise(observed, expected)
        assert readable, (observed, expected)
    # Genuinely unreadable as the requested type stays mismatch.
    assert not _normalise("abc", 3)[1]
    assert not _normalise(None, 3)[1]
    assert not _normalise({"x": 1}, [1, 2])[1]


def test_format_mismatch_retry_with_explicit_form_measures():
    # First attempt answers in an unreadable form; the retry
    # states the form explicitly and the model answers readably.
    # The baseline is measured, not left unmeasured.
    fake = FakeDeliberation(
        [["四", "三", "四", "五"]] * 0
        + [[None, None, None, None]] * 3
        + [[4, 3, 4, 5]] * 3)
    record = asyncio.run(measure(fake, _task()))
    assert record["status"] == "measured"
    assert record["exact_rate"] == 1.0
    assert record["measurement_attempts"] == 2
    assert record["remeasured_after"] == "format_mismatch"


def test_later_measured_baseline_replaces_unmeasured_evidence(
        tmp_path):
    # Adopted while the baseline was unmeasured; a later learning
    # attempt measured it.  Certification must use the measured
    # record instead of staying undetermined on the stale one.
    skill = _skill(task="experience:docs-later-baseline")
    evidence = dict(skill["certification_evidence"])
    evidence["model_baseline"] = {
        "status": "unmeasured", "reason": "model_unavailable",
        "classification": "unmeasured", "exact_rate": None}
    evidence["capability_claim"] = {"claim": "inconclusive"}
    skill["certification_evidence"] = evidence
    store = _store_with(skill, tmp_path)
    measured = _skill()["certification_evidence"]
    store.put("learning_results", "later-attempt", {
        "task": skill["task"], "status": "adopted",
        "model_baseline": measured["model_baseline"],
        "capability_claim": measured["capability_claim"],
        "skill_precheck": measured["skill_precheck"],
        "holdout_score": 1.0,
        "part_claim": measured["part_claim"]})
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "certified", judged["s1"]
    assert is_certified(store.get("skills", "s1"))
    store.close()


# ------------------------------------------------------------------
# 2. Practical discrimination beyond distinct-answer count.
def test_discrimination_audit_beats_trivial_strategies():
    record = verify_skill(COMPARE, {})
    assert record["status"] == "verified"
    assert record["cases"] == 8
    assert record["discriminating"] is True
    assert record["majority_share"] <= 0.75
    assert record["trivial_best_passed"] < record["cases"]


def test_discrimination_rejects_majority_dominated_cases():
    cases = [{"input": [f"doc{i}"], "expected": ["同じ"]}
              for i in range(7)]
    cases.append({"input": ["doc7"], "expected": ["違う"]})
    audit = _discrimination(cases)
    # Two distinct answers, yet one answer covers 7/8: a constant
    # program nearly passes, so the set does not discriminate.
    assert audit["distinct_expected"] == 2
    assert audit["majority_share"] == 0.875
    assert audit["discriminating"] is False


def test_discrimination_rejects_copy_input_cases():
    cases = [{"input": [f"line{i}"], "expected": [f"line{i}"]}
             for i in range(8)]
    audit = _discrimination(cases)
    assert audit["distinct_expected"] == 8
    assert audit["trivial_best_strategy"] == "identity"
    assert audit["trivial_best_passed"] == 8
    assert audit["discriminating"] is False


# ------------------------------------------------------------------
# 3. Certification: missing numbers never pass; one trial ruler.
def _evidence():
    return dict(_skill()["certification_evidence"])


def test_reproducibility_pass_without_numbers_is_undetermined():
    evidence = _evidence()
    evidence["contribution"] = {
        "status": "positive",
        "reproducibility": {"verdict": "pass", "trials": 5}}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["part_contribution"]["reason"] == \
        "reproducibility_evidence_incomplete_or_inconsistent"


def test_reproducibility_three_trials_is_undetermined():
    evidence = _evidence()
    evidence["contribution"] = {
        "status": "positive",
        "reproducibility": {
            "verdict": "pass", "trials": 3,
            "with_successes": 3, "without_successes": 0,
            "with_success_rate": 1.0, "without_success_rate": 0.0}}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"


def test_reproducibility_rates_must_match_successes():
    evidence = _evidence()
    evidence["contribution"] = {
        "status": "positive",
        "reproducibility": {
            "verdict": "pass", "trials": 5,
            "with_successes": 2, "without_successes": 1,
            "with_success_rate": 1.0, "without_success_rate": 0.2}}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"


def test_baseline_label_contradicting_rate_is_undetermined():
    evidence = _evidence()
    evidence["model_baseline"] = {
        "status": "measured", "exact_rate": 0.95,
        "classification": "beyond_model",
        "model_id": "fake-model", "models": ["fake-model"],
        "format_mismatch_rate": 0.0}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["beyond_prior"]["status"] == \
        "undetermined"


def test_practical_verified_without_audit_is_undetermined():
    skill = _skill(practical_verification={
        "status": "verified",
        "judge_version": _skill()["practical_verification"]
        ["judge_version"],
        "passed": 8, "cases": 8, "distinct_expected": 4,
        "stages": ["missing", "compare"]})
    verdict = assess(skill, _evidence())
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["practical_transfer"]["reason"] == \
        "practical_evidence_incomplete_or_inconsistent"


def test_unknown_part_status_is_undetermined_not_pass():
    evidence = _evidence()
    del evidence["part_certification"]
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["part_contribution"]["reason"] == \
        "part_call_or_status_evidence_missing"


def test_one_reproducibility_trial_ruler_everywhere():
    assert MIN_REPRODUCIBILITY_TRIALS == REPRODUCIBILITY_TRIALS == 5
    # Paired counting: extra results in one arm do not change
    # the rates the successes re-derive from.
    def result(exact):
        return (None, 0, None, exact, [], 0, None)
    verdict = reproducibility_verdict(
        [result(True)] * 7,
        [result(True), result(False), result(False),
         result(False), result(False)])
    assert verdict["trials"] == 5
    assert verdict["with_successes"] == 5
    assert verdict["with_success_rate"] == 1.0
    assert verdict["without_success_rate"] == 0.2
    assert verdict["verdict"] == "pass"
    short = reproducibility_verdict([result(True)] * 3,
                                    [result(False)] * 3)
    assert short["verdict"] == "undetermined"


# ------------------------------------------------------------------
# 4. Generation-mark repair exit.
def test_generation_marks_repaired_to_certification_status(tmp_path):
    store = _store_with(_skill(), tmp_path)
    certify_sweep(store)
    assert store.genome()["generation"] == 4
    # Drift every mark: duplicate certified mark, a counted
    # non-certified skill carrying a mark, genome far away, and
    # a history row naming an uncertified skill.  The acquired
    # mark differing from the certified mark is history, not a
    # discrepancy.
    part = store.get("skills", "p2")
    part["certification"] = {**part["certification"],
                             "generation_certified": 2}
    part["generation_acquired"] = 9
    store.put("skills", "p2", part)
    other = _skill(id="other")
    other["certification"] = {
        "status": "provisional", "generation_counted": True,
        "generation_certified": 7}
    store.put("skills", "other", other)
    genome = store.genome()
    child = {**genome, "generation": 15,
             "inherited_skill_ids": [
                 *genome["inherited_skill_ids"], "other"]}
    child.pop("genome_id", None)
    from eva.kernel import digest
    target = digest(child)
    store.put("genomes", target, {**child, "genome_id": target})
    assert store.move_genome(genome["genome_id"], target)
    store.put("generation_history", "stale-row", {
        "generation": 15, "transition": "certified",
        "skills": ["other"], "status": "adopted"})
    kinds = {row["kind"]
             for row in generation_mark_discrepancies(store)}
    assert "duplicate_certified_generation" in kinds
    assert "non_certified_generation_counted" in kinds
    assert "genome_generation_differs_from_certified_count" in kinds
    assert "history_names_uncertified_skill" in kinds
    assert "acquired_mark_differs_from_certified" not in kinds

    repair = reconcile_generation_marks(store)
    assert repair["status"] == "repaired"
    assert repair["discrepancies_after"] == []
    assert store.genome()["generation"] == 4
    marks = {skill_id: store.get("skills", skill_id)
             ["certification"]["generation_certified"]
             for skill_id in ("p1", "p2", "s1")}
    assert sorted(marks.values()) == [2, 3, 4]
    other_record = store.get("skills", "other")["certification"]
    assert other_record["generation_counted"] is False
    assert "generation_certified" not in other_record
    assert other_record["previous_generation_certified"] == 7
    # History is acknowledged, not deleted; acquired history kept.
    assert store.get("generation_history", "stale-row")
    assert store.get("skills", "p2")["generation_acquired"] == 9
    # Repair is idempotent once consistent.
    again = reconcile_generation_marks(store)
    assert again["status"] == "already_consistent"
    assert again["actions"] == []
    store.close()


def test_generation_mark_repair_pending_when_skill_missing(tmp_path):
    store = Store(tmp_path / "eva.db")
    genome = store.genome()
    child = {**genome, "generation": 9,
             "inherited_skill_ids": ["ghost"]}
    child.pop("genome_id", None)
    from eva.kernel import digest
    target = digest(child)
    store.put("genomes", target, {**child, "genome_id": target})
    assert store.move_genome(genome["genome_id"], target)
    repair = reconcile_generation_marks(store)
    # The certified set is unknowable: no renumbering from a guess.
    assert repair["status"] == "pending"
    assert store.genome()["generation"] == 9
    store.close()
