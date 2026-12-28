"""Drain-entry repair 2026-12-28: trickle, backpressure clock, ready budget.

Real-machine shape (11:17 JST): ready 17 against limit 16, sweep
resume budget min(12, 16-17)=0, 256 resumable deferred.  The
trickle check sat behind the ordinary admission condition (ready
empty or <12 with a stall), so at ready >=12 it was never
consulted; the boundary-review lane returned before ordinary
admission every scan; a stale/error sweep record erased the
backpressure clock; a consumed trickle share was refunded only
when admission returned nothing, not when it produced no new
ready row; and every ready-return path counted ready differently
(or not at all), so the queue grew past its limit.

Repairs, no criterion relaxed: trickle due-ness is its own
admission reason, ahead of the boundary lane for one admission;
the share is consumed only when a new ready row actually
appears; only a fresh sweep confirming zero deferrals clears
the clock; and every ready transition goes through one budget
(limit 16, one count) with oldest-first promotion of deferred
rows.  Human dialogue replies are the only standing exemption.
"""
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from eva.cognition import session, session_sweep
from eva.memory import Store

NOW = datetime(2026, 12, 28, 2, 17, tzinfo=timezone.utc)


def _row(ident, state="ready", table="research_followup", **extra):
    return {"id": ident, "kind": session.KIND, "state": state,
            "reason": None, "stage": "reason",
            "seed": {"table": table, "record": ident,
                     "content": ident, "label": ident},
            "refs": [], "journal": [], "reason_calls": 0,
            "action_calls": 0, "failures": 0,
            "pending": None, "inference_inflight": None,
            "completed_intents": [], "failed_intents": [],
            "at": "2026-12-27T00:00:00+00:00", **extra}


def _fill_ready(store, count, table="research_followup"):
    for n in range(count):
        store.put("operational", f"ready{n}",
                  _row(f"ready{n}", table=table))


def _app(store, **extra):
    return SimpleNamespace(store=store, daily=object(),
                           chat_pending=False, **extra)


def _seed(table="research_followup", record="new-work"):
    return {"table": table, "record": record, "content": record,
            "label": record, "refs": [], "experience": "",
            "depth": 0}


# -- B1/B2: one budget, one count, every path ---------------------

def test_new_defers_at_limit_and_promotes_when_room_opens(tmp_path):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 16)
    app = _app(store)
    row = session.new(app, _seed())
    # Created waiting, not lost and not a 17th ready row.
    assert row["state"] == "waiting"
    assert row["reason"] == session.READY_BUDGET_DEFERRED_REASON
    assert session._ready_count(store) == 16
    status = session.ready_budget_status(store)
    assert status["ready"] == 16 and status["limit"] == 16
    assert status["room"] == 0 and status["deferred_waiting"] == 1
    assert status["deferred_total"] >= 1
    assert status["deferred_by_lane"].get("new", 0) >= 1
    # Room opens: presenting the seed again promotes it.
    store.put("operational", "ready0",
              {**store.get("operational", "ready0"),
               "state": "paused", "reason": "done_for_now"})
    row = session.new(app, _seed())
    assert row["state"] == "ready"
    assert session._ready_count(store) == 16
    store.close()


def test_ready_count_is_the_sweep_count_including_origins(tmp_path):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 14)
    # Learning/prediction origins are excluded from the dispatch
    # list but still occupy the ready queue the sweep budgets.
    store.put("operational", "learn0",
              _row("learn0", table=session.learning_origin.TABLE))
    store.put("operational", "pred0",
              _row("pred0", table=session.prediction_origin.TABLE))
    assert session._ready_count(store) == \
        len(session_sweep.all_sessions(store, state="ready")) == 16
    row = session.new(_app(store), _seed())
    assert row["state"] == "waiting"
    store.close()


def test_save_backstop_defers_external_resume_paths(tmp_path):
    # External material arrival / protected training / the sweep
    # resume through session.save; the backstop defers them in
    # place and promotion is their exit.
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 16)
    waiting = _row("ext0", state="waiting",
                   reason="pending_independent_material")
    store.put("operational", "ext0", waiting)
    saved = session.save(store, waiting, state="ready", reason=None)
    assert saved["state"] == "waiting"
    assert saved["reason"] == session.READY_BUDGET_DEFERRED_REASON
    assert saved["ready_budget_deferred_from"] == \
        "pending_independent_material"
    assert session._ready_count(store) == 16
    store.put("operational", "ready0",
              {**store.get("operational", "ready0"),
               "state": "finished", "reason": "done"})
    promoted = session._promote_ready_budget_deferred(_app(store))
    assert [r["id"] for r in promoted] == ["ext0"]
    assert store.get("operational", "ext0")["state"] == "ready"
    store.close()


def test_promotion_is_oldest_deferred_first(tmp_path):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 15)  # one slot of room
    for n, at in enumerate(["2026-12-28T03:00:00+00:00",
                            "2026-12-28T01:00:00+00:00",
                            "2026-12-28T02:00:00+00:00"]):
        store.put("operational", f"def{n}", _row(
            f"def{n}", state="waiting",
            reason=session.READY_BUDGET_DEFERRED_REASON,
            ready_budget_deferred_at=at))
    promoted = session._promote_ready_budget_deferred(_app(store))
    assert [r["id"] for r in promoted] == ["def1"]  # oldest, one slot
    assert session._ready_count(store) == 16
    store.close()


def test_human_reply_is_the_standing_exemption(tmp_path):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 16)
    row = _row("cognition-session:abc", state="waiting_for_human",
               human_exchange={"state": "pending",
                               "event_id": "ev1",
                               "question": "どうですか"})
    row["journal"] = [{"kind": "human_notice", "action": "ask",
                       "event_id": "ev1", "text": "どうですか",
                       "at": NOW.isoformat()}]
    store.put("operational", row["id"], row)
    app = SimpleNamespace(
        store=store, daily=None,
        resources=SimpleNamespace(storage_available=lambda: True),
        activity_sleep=threading.Event())
    session.human_reply(app, "abc", "元気です")
    saved = store.get("operational", row["id"])
    assert saved["state"] == "ready"  # 17th row, owner was waiting
    assert session._ready_count(store) == 17
    store.close()


def test_boundary_lane_is_budget_gated(tmp_path):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 16)
    store.put("operational", "bnd0", _row(
        "bnd0", state="waiting", table="reranker_review",
        boundary_retry_at=0))
    # Waiting boundary row does not jump the budget...
    assert session._admit_boundary_review(_app(store)) is None
    assert store.get("operational", "bnd0")["state"] == "waiting"
    # ...and admits once room opens.
    store.put("operational", "ready0",
              {**store.get("operational", "ready0"),
               "state": "paused", "reason": "done_for_now"})
    row = session._admit_boundary_review(_app(store))
    assert row is not None and row["id"] == "bnd0"
    assert row["state"] == "ready"
    store.close()


def test_scoped_approval_deferral_does_not_consume_receipt(tmp_path):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 16)
    row = _row("appr0", state="waiting",
               reason="scoped_approval_pending")
    row["journal"] = [{"kind": "approval_request",
                       "request_id": "req1", "at": NOW.isoformat()}]
    store.put("operational", "appr0", row)
    store.put("operational", "req1", {
        "id": "req1", "kind": "session_approval_request",
        "session_id": "appr0", "op": "public_read",
        "target": "topic", "status": "pending"})
    app = _app(store, research=SimpleNamespace(
        set_public_topic=lambda *a, **k: None))
    session._reconcile_scoped_approvals(app)
    # Deferred by budget: receipt and session untouched, retryable.
    assert store.get("operational", "req1")["status"] == "pending"
    assert store.get("operational", "appr0")["state"] == "waiting"
    store.put("operational", "ready0",
              {**store.get("operational", "ready0"),
               "state": "paused", "reason": "done_for_now"})
    session._reconcile_scoped_approvals(app)
    assert store.get("operational", "appr0")["state"] == "ready"
    store.close()


# -- A4: only a fresh zero sweep clears the clock -----------------

def _deferred_app(store, deferred, moment, **counts):
    return SimpleNamespace(
        store=store,
        _session_sweep_counts={"backlog_deferred": deferred,
                               "at": moment.isoformat(), **counts})


def test_stale_and_error_sweeps_preserve_the_clock(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 256, NOW)
    session._observe_backlog_backpressure(app, NOW)
    since = app._backlog_backpressure["since"]
    later = NOW + timedelta(seconds=3600)
    # Stale record (sweep stopped): clock preserved, not cleared.
    stale = _deferred_app(store, 256, NOW)
    stale._backlog_backpressure = app._backlog_backpressure
    session._observe_backlog_backpressure(stale, later)
    assert stale._backlog_backpressure["since"] == since
    # Error record: preserved.
    error = SimpleNamespace(
        store=store,
        _session_sweep_counts={"error_type": "RuntimeError",
                               "at": later.isoformat()},
        _backlog_backpressure=app._backlog_backpressure)
    session._observe_backlog_backpressure(error, later)
    assert error._backlog_backpressure["since"] == since
    # Stale zero record: preserved (it proves nothing about now).
    stale_zero = _deferred_app(store, 0, NOW)
    stale_zero._backlog_backpressure = app._backlog_backpressure
    session._observe_backlog_backpressure(stale_zero, later)
    assert stale_zero._backlog_backpressure["since"] == since
    # Fresh zero sweep, newer than the deferral proof: clears.
    fresh_zero = _deferred_app(store, 0, later)
    fresh_zero._backlog_backpressure = app._backlog_backpressure
    session._observe_backlog_backpressure(fresh_zero, later)
    assert fresh_zero._backlog_backpressure["since"] is None
    store.close()


def test_admission_bound_survives_stale_sweep_record(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 256, NOW)
    assert session._admission_blocked_by_backlog(app, NOW)
    # Sweep record goes stale; the bound still applies from the
    # saved clock instead of restarting or vanishing.
    bound = NOW + timedelta(
        seconds=session.BACKLOG_BLOCK_MAX_SECONDS)
    assert not session._admission_blocked_by_backlog(app, bound)
    assert app._backlog_backpressure["trickle_admissions"] == 1
    assert session._admission_blocked_by_backlog(
        app, bound + timedelta(seconds=60))
    store.close()


# -- A1/A2/A5: trickle is its own admission reason ----------------

def _next_session_app(store, monkeypatch, admit, boundary):
    """next_session with admission/dispatch seams stubbed.

    The wiring under test is next_session's ordering and share
    accounting; _admit's candidate choice and policy dispatch
    have their own tests.  The stub _admit still goes through
    session.new, so the budget/grant path is real.
    """
    app = _app(store, _session_sweep_at=time.time(),
               _session_sweep_counts={
                   "backlog_deferred": 256,
                   "at": datetime.now(timezone.utc).isoformat()})
    monkeypatch.setattr(session, "_admit", admit)
    monkeypatch.setattr(session, "_admit_boundary_review", boundary)
    monkeypatch.setattr(session, "_dispatch",
                        lambda app, ready: ready)
    monkeypatch.setattr(session.specialists, "refresh",
                        lambda app, row, refs: None)
    return app


def _arm_trickle(store, app, seconds_ago=1900):
    since = datetime.now(timezone.utc) - timedelta(
        seconds=seconds_ago)
    state = {"since": since.isoformat(), "last_trickle_at": None,
             "trickle_admissions": 0, "deferred": 256,
             "last_sweep_at": datetime.now(timezone.utc).isoformat()}
    store.put("operational", "backlog-backpressure:v1", state)
    app._backlog_backpressure = state
    return state


def test_trickle_admits_at_ready_17_before_boundary(tmp_path,
                                                      monkeypatch):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 17)  # past the limit, ordinary condition off
    calls = []

    def admit(app):
        calls.append("ordinary")
        return session.new(app, _seed())

    def boundary(app):
        calls.append("boundary")
        return _row("bnd0", table="reranker_review")

    app = _next_session_app(store, monkeypatch, admit, boundary)
    _arm_trickle(store, app)
    ready = session.next_session(app)
    # One ordinary admission first; boundary lane skipped this
    # scan; the share was consumed by the actual new ready row.
    assert calls == ["ordinary"]
    assert session._ready_count(store) == 18
    assert any(r["seed"]["record"] == "new-work" for r in ready)
    state = store.get("operational", "backlog-backpressure:v1")
    assert state["trickle_admissions"] == 1
    assert state["last_trickle_at"]
    # Next scan inside the interval: no second trickle admission.
    ready = session.next_session(app)
    assert calls == ["ordinary", "boundary"]
    assert session._ready_count(store) == 18
    store.close()


def test_trickle_share_not_consumed_without_new_ready_row(
        tmp_path, monkeypatch):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 17)
    calls = []

    def admit(app):
        calls.append("ordinary")
        # Returns an already-ready row: no new ready row appears.
        return store.get("operational", "ready0")

    def boundary(app):
        calls.append("boundary")
        return None

    app = _next_session_app(store, monkeypatch, admit, boundary)
    _arm_trickle(store, app)
    session.next_session(app)
    assert calls == ["ordinary", "boundary"]  # boundary still runs
    state = store.get("operational", "backlog-backpressure:v1")
    assert state["trickle_admissions"] == 0
    assert not state["last_trickle_at"]
    # Share still due on the next scan.
    assert session._trickle_due(app)
    store.close()


def test_trickle_promotes_oldest_deferred_before_new_work(
        tmp_path, monkeypatch):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 17)
    store.put("operational", "def0", _row(
        "def0", state="waiting",
        reason=session.READY_BUDGET_DEFERRED_REASON,
        ready_budget_deferred_at="2026-12-28T01:00:00+00:00"))
    calls = []
    app = _next_session_app(
        store, monkeypatch,
        lambda app: calls.append("ordinary"),
        lambda app: calls.append("boundary"))
    _arm_trickle(store, app)
    session.next_session(app)
    assert calls == []  # promotion was the trickle admission
    assert store.get("operational", "def0")["state"] == "ready"
    assert session._ready_count(store) == 18
    state = store.get("operational", "backlog-backpressure:v1")
    assert state["trickle_admissions"] == 1
    store.close()


def test_trickle_grant_allows_exactly_one_overflow_row(tmp_path):
    store = Store(tmp_path / "eva.db")
    _fill_ready(store, 16)
    app = _app(store)
    grant = {"used": False}
    token = session._ready_trickle_grant.set(grant)
    try:
        first = session.new(app, _seed(record="first"))
        second = session.new(app, _seed(record="second"))
    finally:
        session._ready_trickle_grant.reset(token)
    assert first["state"] == "ready"
    assert second["state"] == "waiting"
    assert session._ready_count(store) == 17
    store.close()


def test_refund_restores_previous_trickle_timestamp(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 256, NOW)
    assert session._admission_blocked_by_backlog(app, NOW)
    t1 = NOW + timedelta(seconds=session.BACKLOG_BLOCK_MAX_SECONDS)
    app._session_sweep_counts["at"] = t1.isoformat()
    assert not session._admission_blocked_by_backlog(app, t1)
    t2 = t1 + timedelta(
        seconds=session.BACKLOG_TRICKLE_INTERVAL_SECONDS)
    app._session_sweep_counts["at"] = t2.isoformat()
    assert not session._admission_blocked_by_backlog(app, t2)
    assert app._backlog_backpressure["trickle_admissions"] == 2
    # Second share produced no new ready row: refund restores the
    # first share's timestamp instead of erasing it, so the next
    # share is due one interval after the first, not immediately
    # and not a full interval after the refund.
    session._refund_backlog_trickle(app)
    state = app._backlog_backpressure
    assert state["trickle_admissions"] == 1
    assert state["last_trickle_at"] == t1.isoformat()
    store.close()
