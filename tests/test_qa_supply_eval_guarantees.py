"""QA guarantees: supply-wait exits, exploration vs ability,
independent-evaluation 240s cap, adoption-failure classification.

Each test pins a distinction that used to collapse: a supply wait
with no exit, a budget shortage read as a capability shortage, an
evaluation run with no wall-time bound, and system-side adoption
failures counted as candidate verdicts.
"""
import asyncio
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from eva import laboratory
from eva.cognition import independent_material, session_sweep
from eva.cognition.independent_material import HELD_REASON, PENDING_REASON, REQUEST
from eva.evolution import ADOPTION_FAILURE_KINDS, adoption_failure_kind
from eva.kernel import digest
from eva.learning import Task, synthesize
from eva.learning.typed_search import search_candidates_with_outcome
from eva.memory import Store


# --- independent evaluation: one run, 240s cap -----------------------

def test_evaluation_deadline_caps_total_across_splits(monkeypatch, tmp_path):
    allowances = []

    async def always_timeout(programs, inputs, skills, scratch, **kwargs):
        allowances.append(kwargs.get("timeout"))
        raise TimeoutError

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", always_timeout)
    diagnostics = []
    with pytest.raises(laboratory.EvaluationTimeout):
        asyncio.run(laboratory.evaluate_worker(
            [{"ast": {}}] * 2, [1, 2], {}, tmp_path,
            stage="independent_evaluation", diagnostics=diagnostics,
            deadline=time.perf_counter() - 1))
    # No single allowance exceeds the cap, and the run ends by
    # deadline instead of splitting/retrying without bound.
    assert all(a <= 240 for a in allowances)
    assert diagnostics[-1]["action"] == "evaluation_deadline_exceeded"


def test_single_execution_allowance_never_exceeds_240(monkeypatch, tmp_path):
    seen = []

    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        seen.append(kwargs.get("timeout"))
        return [{"outputs": [1], "steps": [1]}]

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)
    asyncio.run(laboratory.evaluate_worker(
        [{"ast": {}}], [1], {}, tmp_path, timeout=9999))
    assert seen and 239 < seen[0] <= 240


# --- supply waiting: both states have an exit ------------------------

def _session_row(reason, first_days_ago, idle_hours_ago=0):
    now = datetime.now(timezone.utc)
    first = now - timedelta(days=first_days_ago)
    last = now - timedelta(hours=idle_hours_ago)
    return {"id": "s1", "state": "waiting", "reason": reason,
            "journal": [{"at": first.isoformat()},
                        {"at": last.isoformat()}],
            "at": first.isoformat()}, now


@pytest.mark.parametrize("reason", [PENDING_REASON, HELD_REASON])
def test_supply_wait_expires_by_age_even_with_recent_activity(reason):
    row, now = _session_row(reason, first_days_ago=8, idle_hours_ago=1)
    action, detail = session_sweep.classify(row, now)
    assert (action, detail) == ("expire", "material_wait_lifetime_exceeded")


@pytest.mark.parametrize("reason", [PENDING_REASON, HELD_REASON])
def test_supply_wait_young_still_waits(reason):
    row, now = _session_row(reason, first_days_ago=1, idle_hours_ago=1)
    assert session_sweep.classify(row, now)[0] == "wait"


def test_supply_wait_without_timestamp_expires():
    row = {"id": "s1", "state": "waiting", "reason": HELD_REASON,
           "journal": []}
    action, detail = session_sweep.classify(
        row, datetime.now(timezone.utc))
    assert (action, detail) == ("expire", "material_wait_timestamp_missing")


def _request_store(tmp_path, **overrides):
    store = Store(tmp_path / "eva.db")
    ident = digest(["qa-request"])
    session_id = "cognition-session:" + digest(["qa-session"])
    store.put("operational", session_id, dict(
        id=session_id, kind="cognition_session", state="waiting",
        reason=overrides.pop("session_reason", PENDING_REASON),
        seed=dict(label="q"), reasoning=dict(question="q"), journal=[],
        independent_request=ident))
    wants = dict(
        kind=REQUEST, id=ident, session=session_id,
        identity=store.identity()["id"],
        task=dict(dataset="d", criterion="資料の要約（事実の網羅と根拠）",
                  operation="要約", input_type="texts",
                  output_type="texts", collection="資料"),
        sources=[digest(["src"])], question="q", missing="m",
        required=["training", "holdout", "replay"],
        status="pending_independent_material",
        at="2026-12-20T00:00:00+00:00")
    wants.update(overrides)
    store.put("operational", REQUEST + ":" + ident, wants)
    return store, ident, session_id


def test_hold_expired_holds_unparseable_timestamp(tmp_path):
    store, ident, _ = _request_store(tmp_path, at="not-a-time")
    app = SimpleNamespace(store=store)
    assert independent_material.hold_expired(app) == 1
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["supply_state"] == "held"
    assert wants["held_reason"] == \
        "independent_material_timestamp_invalid"
    store.close()


def test_held_generation_failure_retried_after_interval(tmp_path):
    old = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    store, ident, session_id = _request_store(
        tmp_path, session_reason=HELD_REASON, supply_state="held",
        held_reason="input_generation_exhausted", held_at=old,
        supply_rejection={"reason": "input_generation_exhausted"})
    # Too soon: still held.  After the retry interval: back to pending
    # with a fresh wait window, rejection kept against stale notices.
    assert independent_material.rejudge_held(
        store, at=datetime.fromisoformat(old).timestamp() + 3600) == 0
    assert independent_material.rejudge_held(store) == 1
    wants = store.get("operational", REQUEST + ":" + ident)
    assert "supply_state" not in wants and "held_reason" not in wants
    assert wants["supply_rejection"]["reason"] == \
        "input_generation_exhausted"
    assert wants["at"] > old
    row = store.get("operational", session_id)
    assert row["reason"] == PENDING_REASON
    store.close()


def test_orphan_request_without_timestamp_closes(tmp_path):
    store, ident, session_id = _request_store(tmp_path, at="broken")
    row = store.get("operational", session_id)
    store.put("operational", session_id, {**row, "state": "finished"})
    app = SimpleNamespace(store=store)
    assert independent_material.sweep_orphan_requests(app) == 1
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["status"] == "superseded_session_closed"
    store.close()


# --- exploration budget vs capability --------------------------------

def test_typed_search_outcome_distinguishes_budget():
    task = Task("qa-sort", "並べ替える", "texts", "texts",
                [(["b", "a"], ["a", "b"]), (["d", "c"], ["c", "d"])],
                [])
    _candidates, outcome = search_candidates_with_outcome(
        task, {}, node_budget=1)
    assert outcome["kind"] in (
        "exploration_budget_exhausted", "exact_fit_found")
    assert outcome["node_budget"] >= 15000  # scaled floor, recorded


def test_synthesize_diagnostics_budget_vs_space():
    rows = [([float(i)], float(i * i)) for i in range(1, 7)]
    task = Task("qa-square", "二乗", "nums", "num", rows, [])
    diagnostics = {}
    synthesize(task, {}, budget=2, diagnostics=diagnostics)
    assert diagnostics["kind"] in (
        "exploration_budget_exhausted", "perfect_fit_found")
    assert diagnostics["budget"] == 2
    assert diagnostics["capability_proven_absent"] is (
        diagnostics["kind"] == "search_space_exhausted_no_fit")


# --- adoption failure classification ---------------------------------

def test_adoption_failure_table_is_complete_and_consistent():
    for kind, (side, counts) in ADOPTION_FAILURE_KINDS.items():
        assert side in ("candidate", "system", "authority",
                        "exploration"), kind
        if side in ("system", "authority", "exploration"):
            assert counts is False, kind
    assert adoption_failure_kind("principle_mismatch") == ("system", False)
    assert adoption_failure_kind(
        "regression_admission_changed") == ("system", False)
    assert adoption_failure_kind(
        "adoption_commit_error:RuntimeError") == ("system", False)
    assert adoption_failure_kind("holdout_failed") == ("candidate", True)
    assert adoption_failure_kind(
        "regression_mismatch:skill1") == ("candidate", True)
    assert adoption_failure_kind(
        "exploration_budget_exhausted") == ("exploration", False)


def test_stated_four_stage_chain_is_a_candidate():
    # Supply accepts 4+-stage chains; the candidate stream must be
    # able to express the stated chain, not only two-step pairs.
    from eva.learning import _native_features
    task = Task("qa-chain", "根拠付き事実の列挙→不足情報の特定→"
                "資料間の条件一致・分岐の列挙→対話の意図の推測",
                "texts", "texts", [(["a"], ["b"])], [])
    features = []
    for feature in _native_features(task, {}, "compose"):
        features.append(feature)
        if len(features) >= 80:
            break
    def ops(ast):
        return [ast["op"]] + [op for arg in ast.get("args", [])
                              for op in ops(arg)]
    assert any(ops(f) == ["general_dialogue", "research_compare",
                          "general_missing", "general_claims", "input"]
               for f in features), [ops(f) for f in features[:5]]
