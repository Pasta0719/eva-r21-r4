"""Stagnation slice 2026-12-28: backlog 196 overdue, inference failures.

Real-machine shape (10:33 JST): 258 sweep-deferred behind a full
ready queue (16), ready turnover ~2/hour, new inflow 18/hour all
boundary-review, ordinary admission 0, backlog_backpressure null,
technical failures 33 of 119 journal entries in the last hour
(inference_unavailable 18 + interrupted_inference 15) while extra
learning lanes stayed open.

Three system-side repairs, no criterion relaxed:
1. The lane failure guard read old finished journals, not recent
   entries, so it never shrank lanes under current failures.
2. The backpressure clock only started when an ordinary admission
   was wanted (ready queue has room); while the queue stayed full
   it never started and the state stayed invisible.
3. A session past its 7-day lifetime that the sweep kept resuming
   could cycle forever: each resume resets idle, and a token
   progress entry resets the no-progress attempts counter.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from eva.cognition import learning_parallel as lp
from eva.cognition import session, session_sweep
from eva.memory import Store

NOW = datetime(2026, 12, 28, 1, 33, tzinfo=timezone.utc)


def _stamp(hours_ago):
    return (NOW - timedelta(hours=hours_ago)).isoformat()


def _row(ident, state, entries):
    return {"id": ident, "kind": "cognition_session", "state": state,
            "reason": None, "stage": "reason", "seed": {"table": "x"},
            "journal": [{"kind": kind, "at": _stamp(hours)}
                        for kind, hours in entries],
            "at": _stamp(entries[0][1] if entries else 1)}


# -- 1. failure guard reads recent entries ---------------------------

def test_recent_journal_kinds_tail_is_most_recent(tmp_path):
    store = Store(tmp_path / "eva.db")
    # Old finished sessions: many clean entries, long ago.
    for i in range(5):
        store.put("operational", f"fin{i}", _row(
            f"fin{i}", "finished",
            [("interpretation", 100 - j) for j in range(20)]))
    # Current ready sessions: failures in the last hour.
    store.put("operational", "ready1", _row(
        "ready1", "ready",
        [("technical_failure", 0.9 - j * 0.01) for j in range(30)]))
    kinds = lp.recent_journal_kinds(store, "cognition_session")
    # Tail (what lane_limit reads) is the recent failures, so the
    # guard actually shrinks lanes under the current failure rate.
    assert kinds[-30:] == ["technical_failure"] * 30
    assert lp.lane_limit(kinds) == 1
    store.close()


def test_recent_journal_kinds_clean_recent_keeps_lanes(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "fin", _row(
        "fin", "finished",
        [("technical_failure", 100 - j) for j in range(30)]))
    store.put("operational", "ready1", _row(
        "ready1", "ready",
        [("interpretation", 0.9 - j * 0.01) for j in range(60)]))
    kinds = lp.recent_journal_kinds(store, "cognition_session")
    assert kinds[-60:] == ["interpretation"] * 60
    assert lp.lane_limit(kinds) == lp.MAX_LANES
    store.close()


# -- 2. backpressure clock starts at deferral, trickle untouched -----

def _deferred_app(store, deferred, moment):
    return SimpleNamespace(
        store=store,
        _session_sweep_counts={
            "backlog_deferred": deferred,
            "at": moment.isoformat()})


def test_backpressure_observed_while_ready_queue_full(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 258, NOW)
    # No admission is wanted (queue full): observing alone starts
    # and persists the clock, visible in state and DB.
    session._observe_backlog_backpressure(app, NOW)
    state = app._backlog_backpressure
    assert state["deferred"] == 258
    assert state["since"] == NOW.isoformat()
    assert store.get("operational", "backlog-backpressure:v1",
                     {})["deferred"] == 258
    # Observing past the bound does not consume the trickle share:
    # the first wanted admission after the bound still goes
    # through, and only then does the interval block again.
    later = NOW + timedelta(
        seconds=session.BACKLOG_BLOCK_MAX_SECONDS + 60)
    app._session_sweep_counts["at"] = later.isoformat()
    session._observe_backlog_backpressure(app, later)
    assert app._backlog_backpressure["blocked_seconds"] >= \
        session.BACKLOG_BLOCK_MAX_SECONDS
    assert not app._backlog_backpressure.get("last_trickle_at")
    assert not session._admission_blocked_by_backlog(app, later)
    assert session._admission_blocked_by_backlog(
        app, later + timedelta(seconds=60))
    store.close()


def test_backpressure_observe_clears_when_deferral_ends(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 258, NOW)
    session._observe_backlog_backpressure(app, NOW)
    cleared = _deferred_app(store, 0, NOW)
    cleared._backlog_backpressure = app._backlog_backpressure
    session._observe_backlog_backpressure(cleared, NOW)
    assert cleared._backlog_backpressure["since"] is None
    assert cleared._backlog_backpressure["deferred"] == 0
    store.close()


# -- 3. lifetime exit cannot be cycled past --------------------------

def _session_row(ident, first_hours_ago, last_hours_ago, **extra):
    return {"id": ident, "kind": "cognition_session",
            "state": "paused", "reason": "session_budget_used",
            "stage": "reason", "reason_calls": 12, "action_calls": 1,
            "failures": 0, "pending": None, "inference_inflight": None,
            "seed": {"table": "research_followup", "record": ident,
                     "content": ident, "label": ident},
            "journal": [
                {"kind": "interpretation", "at": _stamp(first_hours_ago)},
                {"kind": "pc_operation", "at": _stamp(last_hours_ago)}],
            "at": _stamp(last_hours_ago), **extra}


def test_lifetime_exceeded_after_resume_expires_despite_recent_idle():
    # Age 8 days, active 1 hour ago (idle reset by the cycle),
    # resumed once, token progress since: previously this resumed
    # again forever.
    row = _session_row(
        "old", 24 * 8, 1,
        completed_intents=["x"],
        sweep={"attempts": 1, "progress_mark": 0,
               "revision": session_sweep.SWEEP_REVISION})
    action, detail = session_sweep.classify(row, NOW)
    assert (action, detail) == ("expire", "lifetime_exceeded_after_resume")


def test_young_session_still_resumes_after_cooldown():
    row = _session_row(
        "young", 100, 30,
        sweep={"attempts": 1, "progress_mark": 0,
               "revision": session_sweep.SWEEP_REVISION})
    action, detail = session_sweep.classify(row, NOW)
    assert action == "resume"


def test_old_never_resumed_session_gets_its_resume_first():
    # Past lifetime but never resumed and recently active: the
    # sweep gives it one resume before the lifetime exit applies,
    # so work is not expired unseen.
    row = _session_row("unseen", 24 * 8, 10)
    action, _detail = session_sweep.classify(row, NOW)
    assert action == "resume"
