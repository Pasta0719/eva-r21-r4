"""Trial-slot allocation: stuck candidates rotate, near-adoption is measured.

Adoption conditions and independent evaluation are unchanged; these
tests pin who gets measured, not weaker standards. An
already-covered outcome is still neither a trial nor a success --
it only counts as a slot the candidate has consumed, so a
candidate stuck on already-covered tasks cannot hold the slot
forever while untried candidates wait behind it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva.learning import Task, record_method, select_method
from eva.learning.method_evidence import (
    method_evidence, register_proposed_method, refresh_method_status)
from eva.memory import Store


def _task(key="t1", inp="nums", out="num"):
    return Task(key, "課題", inp, out,
                [([1], 1), ([2], 2), ([3], 3), ([4], 4)],
                [([5], 5), ([6], 6), ([7], 7), ([8], 8)])


def _store(tmp_path):
    return Store(tmp_path / "eva.db")


def _covered(store, task, method_id):
    record_method(store, task, method_id, False, 5,
                  {"outcome_kind": "already_covered",
                   "holdout_score": 1.0, "used_skills": ["skill-1"]})


def _near_candidate(store):
    """3 trials, 2 shapes, quality 2/3: two perfect trials short."""
    method_id = register_proposed_method(
        store, "method/1:stages=compose>novelty;recipes=on;budget=60",
        "nums>num")
    task, other = _task(), _task("t2", "text", "num")
    # Successes carry the recorded no-degradation confirmation
    # adoption requires; quality is the only condition short.
    for target in (task, other):
        record_method(store, target, method_id, True, 8,
                      {"holdout_score": 1.0,
                       "prior_capabilities_preserved": True})
    record_method(store, task, method_id, False, 40, {"holdout_score": 0.0})
    assert refresh_method_status(store, method_id) == "candidate"
    return method_id


def test_already_covered_slots_rotate_to_untried_candidate(tmp_path):
    store = _store(tmp_path)
    task = _task()
    stuck = register_proposed_method(
        store, "境界の振る舞いを眺めてから不変量でふるいにかける",
        "nums>num")
    untried = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    # The stuck candidate keeps being handed tasks an inherited
    # skill already covers: no counted trial ever accumulates.
    for _ in range(3):
        _covered(store, task, stuck)
    entry = method_evidence(store, task.features)[stuck]
    assert entry["raw_trials"] == 0 and entry["reuse_successes"] == 3
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == untried
    assert receipt["reason"] == "exploration_trial_slot"
    assert receipt["methods"][stuck]["allocations"] == 3
    assert receipt["methods"][untried]["allocations"] == 0


def test_partial_candidate_stuck_on_covered_tasks_yields_slot(tmp_path):
    store = _store(tmp_path)
    task = _task()
    partial = register_proposed_method(
        store, "境界の振る舞いを眺めてから不変量でふるいにかける",
        "nums>num")
    behind = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    # Two counted trials, then already-covered outcomes only: the
    # counted total never moves, so trial-count ordering alone
    # would keep this candidate ahead of one with a single trial.
    for _ in range(2):
        record_method(store, task, partial, False, 40,
                      {"holdout_score": 0.0})
    for _ in range(5):
        _covered(store, task, partial)
    record_method(store, task, behind, False, 40, {"holdout_score": 0.0})
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == behind
    assert receipt["methods"][partial]["allocations"] == 7
    assert receipt["methods"][behind]["allocations"] == 1
    # Coverage still earns neither a trial nor adoption.
    entry = method_evidence(store, task.features)[partial]
    assert entry["raw_trials"] == 2 and entry["successes"] == 0
    assert refresh_method_status(store, partial) == "candidate"


def test_near_adoption_candidate_gets_slot_among_exploration(tmp_path):
    store = _store(tmp_path)
    task = _task()
    near = _near_candidate(store)
    untried = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    # Three candidate allocations so far: the fourth slot is the
    # near-adoption slot, even though exploration is outstanding.
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == near
    assert receipt["reason"] == "near_adoption_trial_slot"
    assert receipt["near_adoption_candidates"] == {near: 3}
    assert untried in receipt["exploration_candidates"]
    # After that slot is spent, exploration resumes; the near
    # candidate does not take every slot.
    record_method(store, task, near, True, 8,
                  {"holdout_score": 1.0,
                   "prior_capabilities_preserved": True})
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == untried
    assert receipt["reason"] == "exploration_trial_slot"
    assert near in receipt["near_adoption_candidates"]


def test_near_adoption_candidate_measured_without_exploration(tmp_path):
    store = _store(tmp_path)
    task = _task()
    near = _near_candidate(store)
    # A strong incumbent would win on score alone, and no candidate
    # is left to explore: the outstanding measurement is the near
    # candidate's, so it takes the slot.
    for _ in range(20):
        record_method(store, task, "compose", True, 10,
                      {"holdout_score": 1.0})
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == near
    assert receipt["reason"] == "near_adoption_trial_slot"
    assert receipt["exploration_candidates"] == []


def test_far_candidate_gets_no_near_slot_and_conditions_hold(tmp_path):
    store = _store(tmp_path)
    task, other = _task(), _task("t2", "text", "num")
    far = register_proposed_method(
        store, "method/1:stages=novelty>compose;recipes=off;budget=20",
        "nums>num")
    for target in (task, other, task, other):
        record_method(store, target, far, False, 40,
                      {"holdout_score": 0.2})
    untried = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == untried
    assert receipt["near_adoption_candidates"] == {}
    assert refresh_method_status(store, far) == "candidate"


def test_near_candidate_adopts_only_on_full_evidence(tmp_path):
    store = _store(tmp_path)
    task, other = _task(), _task("t2", "text", "num")
    near = _near_candidate(store)
    # One perfect trial is not enough: quality is still below 0.8.
    record_method(store, task, near, True, 8,
                  {"holdout_score": 1.0,
                   "prior_capabilities_preserved": True})
    assert refresh_method_status(store, near) == "candidate"
    # The second reaches exactly the unchanged conditions.
    record_method(store, other, near, True, 8,
                  {"holdout_score": 1.0,
                   "prior_capabilities_preserved": True})
    assert refresh_method_status(store, near) == "adopted"


def test_normal_partial_candidate_still_goes_before_fresh(tmp_path):
    store = _store(tmp_path)
    task = _task()
    partial = register_proposed_method(
        store, "対称性を使って候補を減らす方法", "nums>num")
    for _ in range(2):
        record_method(store, task, partial, True, 8,
                      {"holdout_score": 1.0,
                       "prior_capabilities_preserved": True})
    fresh = register_proposed_method(
        store, "単調性に注目して外挿する方法", "nums>num")
    # No already-covered waste: finishing partly measured evidence
    # still beats starting a fresh candidate, so a stream of new
    # candidates cannot starve the partial one.
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == partial
    assert receipt["reason"] == "exploration_trial_slot"
    assert receipt["methods"][partial]["allocations"] == 2
    assert fresh in receipt["exploration_candidates"]


def test_degraded_success_is_never_near_adoption(tmp_path):
    store = _store(tmp_path)
    task, other = _task(), _task("t2", "text", "num")
    blocked = register_proposed_method(
        store, "method/1:stages=compose>novelty;recipes=on;budget=60",
        "nums>num")
    for target in (task, other):
        record_method(store, target, blocked, True, 8,
                      {"holdout_score": 1.0,
                       "prior_capabilities_preserved": True})
    # Quality is close, but a success recorded despite a degradation
    # failure blocks adoption outright: no near-adoption slot.
    record_method(store, task, blocked, True, 8,
                  {"holdout_score": 1.0,
                   "prior_capabilities_preserved": False})
    record_method(store, task, blocked, False, 40, {"holdout_score": 0.0})
    untried = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    chosen, _spec, receipt = select_method(store, task, True)
    assert receipt["near_adoption_candidates"] == {}
    assert chosen == untried
    assert refresh_method_status(store, blocked) == "candidate"
