"""Session sweep + pool deadlines: every open circuit has an exit.

Synthetic known-answer tests for the 2026-12-27 stagnation repair:
paused/waiting sessions are resumed oldest-first under a cap,
superseded/expired with reasons recorded, material waits keep their
own path, and the ledger reports pools in numbers.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from eva.cognition import session_sweep
from eva.cognition.signal_adapter import expire_pending_candidates
from eva.learning.method_evidence import retire_stale_candidates
from eva.memory import Store
from eva.work_ledger import audit, classify

NOW = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)


def stamp(hours_ago):
    return (NOW - timedelta(hours=hours_ago)).isoformat()


def session_row(ident, state, reason, hours_ago, **extra):
    return {"id": ident, "kind": "cognition_session", "state": state,
            "reason": reason, "stage": "reason", "reason_calls": 12,
            "action_calls": 8, "failures": 3, "pending": None,
            "inference_inflight": None, "refs": [],
            "seed": {"table": "research_followup", "record": ident,
                     "content": ident, "label": ident},
            "journal": [{"kind": "technical_failure",
                         "at": stamp(hours_ago)}],
            "at": stamp(hours_ago), **extra}


def make_app(tmp_path, rows):
    store = Store(tmp_path / "eva.db")
    for row in rows:
        store.put("operational", row["id"], row)
    return SimpleNamespace(store=store), store


def test_sweep_resumes_oldest_first_under_cap(tmp_path):
    rows = [session_row(f"s{i}", "paused", "session_budget_used", 100 - i)
            for i in range(20)]
    app, store = make_app(tmp_path, rows)
    counts = session_sweep.sweep_sessions(app, moment=NOW, resume_cap=12)
    assert counts["scanned"] == 20
    assert counts["resumed"] == 12
    assert counts["resume_deferred_cap"] == 8
    # Oldest twelve resumed; the rest remain paused for the next sweep.
    states = {r["id"]: r["state"] for r in
              session_sweep.all_sessions(store)}
    assert all(states[f"s{i}"] == "ready" for i in range(12))
    assert all(states[f"s{i}"] == "paused" for i in range(12, 20))
    resumed = store.get("operational", "s0")
    assert resumed["reason_calls"] == 0
    assert resumed["sweep"]["attempts"] == 1
    assert resumed["journal"][-1]["status"] == "sweep_resume"
    store.close()


def test_sweep_resumes_waiting_and_technical_pauses(tmp_path):
    rows = [
        session_row("w1", "waiting", "research_unresolved", 30),
        session_row("w2", "waiting", "自由文の理由で待っている", 30),
        session_row("p1", "paused", "prompt_budget_exceeded", 30),
        session_row("p2", "paused", "split_input_changed", 30),
        session_row("p3", "paused", "structured_response_failure", 30),
        session_row("fresh", "paused", "session_budget_used", 0.1),
    ]
    app, store = make_app(tmp_path, rows)
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["resumed"] == 5
    assert counts["waiting_cooldown"] == 1
    assert store.get("operational", "fresh")["state"] == "paused"
    store.close()


def test_sweep_keeps_material_wait_and_expires_it_after_lifetime(tmp_path):
    rows = [
        session_row("m1", "waiting", "independent_material_held", 72),
        session_row("m2", "waiting", "independent_material_held", 24 * 8),
    ]
    app, store = make_app(tmp_path, rows)
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["waiting_material"] == 1
    assert counts["expired"] == 1
    assert store.get("operational", "m1")["state"] == "waiting"
    closed = store.get("operational", "m2")
    assert closed["state"] == "expired"
    assert closed["reason"] == "material_wait_lifetime_exceeded"
    assert closed["journal"][-1]["kind"] == "sweep_closed"
    store.close()


def test_sweep_supersedes_replaced_session(tmp_path):
    old = session_row("old", "paused", "session_budget_used", 50)
    new = session_row("new", "ready", None, 1)
    new["seed"] = dict(old["seed"])
    app, store = make_app(tmp_path, [old, new])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["superseded"] == 1
    assert store.get("operational", "old")["state"] == "superseded"
    store.close()


def test_sweep_expires_after_attempts_without_progress(tmp_path):
    row = session_row("stuck", "paused", "generation_incomplete", 30,
                      sweep={"attempts": 6, "progress_mark": 1,
                             "revision": session_sweep.SWEEP_REVISION})
    app, store = make_app(tmp_path, [row])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    closed = store.get("operational", "stuck")
    assert closed["reason"] == "resume_attempts_exhausted_without_progress"
    store.close()


def test_sweep_closes_bound_material_request(tmp_path):
    row = session_row("m", "waiting", "independent_material_held", 24 * 8,
                      independent_request="req1")
    app, store = make_app(tmp_path, [row])
    store.put("operational", "daily-evaluation-request:req1",
              {"kind": "daily-evaluation-request", "id": "req1",
               "status": "pending_independent_material",
               "session": "m", "at": stamp(24 * 8)})
    session_sweep.sweep_sessions(app, moment=NOW)
    request = store.get("operational", "daily-evaluation-request:req1")
    assert request["status"] == "superseded_session_closed"
    store.close()


def test_signal_pending_expires_after_lifetime(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "cand-old",
              {"kind": "signal_candidate", "id": "cand-old",
               "state": "pending", "created_at": stamp(24 * 31)})
    store.put("operational", "cand-new",
              {"kind": "signal_candidate", "id": "cand-new",
               "state": "pending", "created_at": stamp(24)})
    expired = expire_pending_candidates(store, moment=NOW)
    assert expired == ["cand-old"]
    assert store.get("operational", "cand-old")["state"] == "expired"
    assert store.get("operational", "cand-new")["state"] == "pending"
    store.close()


def test_method_candidate_retires_after_lifetime(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "proposed_learning_method:m1",
              {"kind": "proposed_learning_method", "id": "m1",
               "status": "candidate"})
    # Backdate the row's updated stamp past the lifetime.
    store.db.execute(
        "UPDATE operational SET updated=? WHERE id=?",
        (stamp(24 * 31), "proposed_learning_method:m1"))
    store.db.commit()
    retired = retire_stale_candidates(store, moment=NOW)
    assert retired == ["m1"]
    row = store.get("operational", "proposed_learning_method:m1")
    assert row["status"] == "retired"
    assert classify("operational", row)[1] == "record"
    store.close()


def test_ledger_reports_pools_in_numbers(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "cand1",
              {"kind": "signal_candidate", "state": "pending",
               "created_at": stamp(30),
               "last_presented_at": stamp(1)})
    store.put("operational", "cand2",
              {"kind": "signal_candidate", "state": "pending",
               "created_at": stamp(50)})
    store.put("goals", "g1", {"status": "hold", "updated_at": stamp(90)})
    result = audit(tmp_path / "eva.db", now=NOW)
    assert result["conclusion"] == "動いている", result["reason"]
    assert result["signal_pool"]["count"] == 2
    assert result["signal_pool"]["unpresented"] == 1
    assert result["signal_pool"]["oldest_hours"] == 50.0
    assert result["pools"]["goals"]["count"] == 1
    assert result["pools"]["goals"]["oldest_wait_hours"] == 90.0
    store.close()


def test_ledger_session_deadline_uses_journal_not_creation(tmp_path):
    store = Store(tmp_path / "eva.db")
    # Created long ago, progressed an hour ago: not stagnation.
    store.put("operational", "s1",
              {"kind": "cognition_session", "state": "paused",
               "reason": "session_budget_used", "at": stamp(100),
               "journal": [{"kind": "x", "at": stamp(1)}]})
    result = audit(tmp_path / "eva.db", now=NOW)
    assert result["conclusion"] == "動いている", result["reason"]
    store.close()


def test_starved_ready_session_dispatches_next():
    from eva.cognition import session_policy
    starved = {"id": "old", "dispatch_skips": 329, "stage": "reason",
               "seed": {"table": "research_followup", "label": "old"},
               "journal": []}
    fresh = {"id": "new", "dispatch_skips": 0, "stage": "reason",
             "seed": {"table": "research_followup", "label": "new"},
             "journal": []}
    row, trace = session_policy.choose(object(), [fresh, starved])
    assert row["id"] == "old"
    assert trace["policy"] == "starvation_override"
    assert trace["dispatch_skips"] == 329
