"""Drain sweep 2026-12-28: every open state has an age exit.

Real-machine shape: ready 17 rows aged 115-119h were never judged
(scan was paused/waiting only), 245 never-resumed rows deferred
behind a full ready queue with journal writes resetting idle,
human/fenced rows had no age exit, the protected-input exit
required the current sweep revision stamp, one pc_operation
entry reset the attempt count, supersede only counted newer
ready/finished rows, the cooldown origin moved with every
journal write, and a code revision only resumed paused rows.

No bound is relaxed: the 7-day lifetime and the evaluation
criteria are unchanged; closed rows keep journal and seed.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from eva.cognition import session, session_sweep
from eva.memory import Store

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
DAY = 24


def stamp(hours_ago):
    return (NOW - timedelta(hours=hours_ago)).isoformat()


def row(ident, state, first_h, last_h=None, reason=None, **extra):
    last_h = first_h if last_h is None else last_h
    return {"id": ident, "kind": "cognition_session", "state": state,
            "reason": reason, "stage": "reason", "pending": None,
            "inference_inflight": None, "refs": [],
            "completed_intents": [], "failed_intents": [],
            "seed": {"table": "research_followup", "record": ident,
                     "content": ident, "label": ident},
            "journal": [{"kind": "interpretation",
                         "at": stamp(first_h)},
                        {"kind": "technical_failure",
                         "at": stamp(last_h)}],
            "at": stamp(last_h), **extra}


def make_app(tmp_path, rows):
    store = Store(tmp_path / "eva.db")
    for item in rows:
        store.put("operational", item["id"], item)
    return SimpleNamespace(store=store), store


# -- C2: ready/switched are age-judged -------------------------------

def test_ready_past_lifetime_after_resume_expires(tmp_path):
    old = row("ready-old", "ready", DAY * 8, 1,
              sweep={"attempts": 1, "progress_mark": 0,
                     "revision": session_sweep.SWEEP_REVISION})
    young = row("ready-young", "ready", 100, 1)
    app, store = make_app(tmp_path, [old, young])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["scanned"] == 2
    assert counts["expired"] == 1
    assert counts["ready_active"] == 1
    closed = store.get("operational", "ready-old")
    assert closed["state"] == "expired"
    assert closed["reason"] == "lifetime_exceeded_after_resume"
    # Journal and seed material stay in the closed row.
    assert closed["seed"]["record"] == "ready-old"
    assert closed["journal"][0]["kind"] == "interpretation"
    assert closed["journal"][-1]["kind"] == "sweep_closed"
    assert store.get("operational", "ready-young")["state"] == "ready"
    store.close()


def test_ready_never_resumed_active_is_not_closed():
    # Past lifetime but never resumed and recently active: the
    # dispatch path still owns it (no unseen expiry).
    active = row("r", "ready", DAY * 8, 1)
    assert session_sweep.classify(active, NOW) == ("wait", "ready_active")
    # Starved in the queue for a day past its lifetime: exit.
    starved = row("r2", "ready", DAY * 8, 30)
    assert session_sweep.classify(starved, NOW) == (
        "expire", "lifetime_exceeded_without_progress")


def test_switched_past_lifetime_expires_young_waits(tmp_path):
    old = row("sw-old", "switched", DAY * 8, 30,
              reason="selected_material_handoff")
    young = row("sw-young", "switched", 50, 30,
                reason="selected_material_handoff")
    app, store = make_app(tmp_path, [old, young])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    assert counts["switched_waiting"] == 1
    assert store.get("operational", "sw-old")["state"] == "expired"
    assert store.get("operational", "sw-young")["state"] == "switched"
    store.close()


# -- C3: deferral is recorded; starvation cannot outlive lifetime ---

def test_deferral_recorded_once_and_closes_past_lifetime(tmp_path):
    # Ready queue full (16) so the resume budget is zero.
    ready = [row(f"ready{i}", "ready", 10, 1) for i in range(16)]
    stuck = row("stuck", "paused", DAY * 6, 1,
                reason="session_budget_used")
    app, store = make_app(tmp_path, [*ready, stuck])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["resumed"] == 0
    assert counts["resume_deferred_ready_queue"] == 1
    deferred = store.get("operational", "stuck")
    assert deferred["state"] == "paused"
    assert deferred["sweep"]["deferral"]["first_at"] == NOW.isoformat()
    assert deferred["sweep"]["deferral"]["reason"] == "ready_queue_full"
    # Journal writes keep idle fresh, but age crosses 7 days with
    # the deferral on record: the exit fires anyway.
    later = NOW + timedelta(days=2)
    aged = store.get("operational", "stuck")
    aged["journal"] = [*aged["journal"],
                       {"kind": "hold_notice",
                        "at": (later - timedelta(hours=1)).isoformat()}]
    store.put("operational", "stuck", aged)
    counts = session_sweep.sweep_sessions(app, moment=later)
    assert counts["expired"] == 1
    closed = store.get("operational", "stuck")
    assert closed["reason"] == "lifetime_exceeded_after_deferral"
    assert closed["sweep"]["deferral"]["first_at"] == NOW.isoformat()
    store.close()


def test_deferral_cleared_by_resume(tmp_path):
    stuck = row("stuck", "paused", 100, 30,
                reason="session_budget_used",
                sweep={"deferral": {"first_at": stamp(50),
                                    "reason": "resume_cap"}})
    app, store = make_app(tmp_path, [stuck])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["resumed"] == 1
    assert "deferral" not in store.get(
        "operational", "stuck")["sweep"]
    store.close()


# -- C4: human wait / fence / material age exits ---------------------

def _human_row(ident, notice_h, state="waiting_for_human", **extra):
    base = row(ident, state, notice_h + 10, notice_h)
    base["journal"] = [
        {"kind": "interpretation", "at": stamp(notice_h + 10)},
        {"kind": "human_notice", "at": stamp(notice_h),
         "event_id": "ev1", "action": "ask"}]
    base["human_exchange"] = {"state": "pending", "event_id": "ev1",
                              "question": "?"}
    base.update(extra)
    return base


def test_human_wait_expires_after_seven_days(tmp_path):
    old = _human_row("h-old", DAY * 8)
    young = _human_row("h-young", DAY * 6)
    app, store = make_app(tmp_path, [old, young])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    assert counts["skipped_human"] == 1
    closed = store.get("operational", "h-old")
    assert closed["state"] == "expired"
    assert closed["reason"] == "human_wait_lifetime_exceeded"
    assert closed["journal"][-1]["previous_state"] == \
        "waiting_for_human"
    assert store.get("operational", "h-young")["state"] == \
        "waiting_for_human"
    store.close()


def test_human_answered_row_is_never_human_expired():
    answered = _human_row("h", DAY * 8, state="paused",
                          reason="session_budget_used")
    answered["journal"] = [*answered["journal"],
                           {"kind": "human_reply",
                            "at": stamp(DAY * 8 - 1),
                            "request_id": "ev1"}]
    answered["human_exchange"] = {"state": "answered",
                                  "event_id": "ev1"}
    action, detail = session_sweep.classify(answered, NOW)
    assert detail != "human_wait_lifetime_exceeded"
    assert action in ("resume", "expire")  # ordinary judgement


def test_fenced_row_expires_past_lifetime_young_skips():
    old = row("f-old", "paused", DAY * 8, 1,
              reason="evaluation_only_manifest")
    assert session_sweep.classify(
        old, NOW, fence="evaluation_only_manifest") == (
        "expire", "fenced_lifetime_exceeded:evaluation_only_manifest")
    young = row("f-young", "paused", 100, 1,
                reason="evaluation_only_manifest")
    assert session_sweep.classify(
        young, NOW, fence="evaluation_only_manifest") == (
        "skip", "fenced")


def test_fenced_row_closes_in_sweep(tmp_path):
    store = Store(tmp_path / "eva.db")
    sha = "a" * 64
    store.put("observed_documents", "doc1",
              {"id": "doc1", "sha256": sha,
               "evaluation_manifest": {"version": 1, "sha256": sha,
                                       "split": "holdout"}})
    fenced = row("fenced", "paused", DAY * 8, 1,
                 reason="evaluation_only_manifest",
                 refs=["doc1"])
    store.put("operational", "fenced", fenced)
    app = SimpleNamespace(store=store)
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1, counts
    closed = store.get("operational", "fenced")
    assert closed["state"] == "expired"
    assert closed["reason"].startswith("fenced_lifetime_exceeded:")
    store.close()


# -- C5: protected input exit needs no revision stamp ----------------

def _protected_row(ident, revision):
    base = row(ident, "paused", 100, 30,
               reason="prompt_budget_exceeded",
               sweep={"attempts": 1, "progress_mark": 0,
                      "revision": revision})
    base["journal"] = [
        {"kind": "interpretation", "at": stamp(100)},
        {"kind": "technical_failure", "at": stamp(30),
         "status": "prompt_budget_exceeded",
         "diagnostics": [{"fit_reasons": [
             "protected_input_alone_exceeds_context"]}]}]
    return base


def test_protected_input_expires_without_current_revision():
    for revision in ("session-sweep-2", "session-sweep-3", None):
        action, detail = session_sweep.classify(
            _protected_row("p", revision), NOW)
        assert (action, detail) == (
            "expire", "protected_input_exceeds_context"), revision


def test_protected_input_never_resumed_gets_one_resume():
    fresh = _protected_row("p", None)
    fresh["sweep"] = {}
    action, _detail = session_sweep.classify(fresh, NOW)
    assert action == "resume"


# -- C6: pc_operation / proposal are not progress --------------------

def test_pc_operation_does_not_reset_attempts(tmp_path):
    stuck = row("stuck", "paused", 100, 30,
                reason="generation_incomplete",
                sweep={"attempts": 3, "progress_mark": 0,
                       "revision": session_sweep.SWEEP_REVISION})
    stuck["journal"] = [
        {"kind": "interpretation", "at": stamp(100)},
        {"kind": "pc_operation", "at": stamp(29),
         "status": "refused"},
        {"kind": "self_rewrite_proposal", "at": stamp(28)}]
    assert session_sweep.progress_mark(stuck) == 0
    app, store = make_app(tmp_path, [stuck])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    assert store.get("operational", "stuck")["reason"] == \
        "resume_attempts_exhausted_without_progress"
    store.close()


def test_validated_outcome_still_resets_attempts():
    progressed = row("s", "paused", 100, 30,
                     reason="generation_incomplete",
                     completed_intents=["intent-1"],
                     sweep={"attempts": 3, "progress_mark": 0,
                            "revision": session_sweep.SWEEP_REVISION})
    progressed["journal"] = [
        {"kind": "interpretation", "at": stamp(100)},
        {"kind": "validated_plan", "at": stamp(29)}]
    assert session_sweep.progress_mark(progressed) == 2
    action, _detail = session_sweep.classify(progressed, NOW)
    assert action == "resume"


# -- C7: newer unfinished same-seed row supersedes -------------------

def test_newer_unfinished_same_seed_supersedes_older(tmp_path):
    old = row("old", "paused", 100, 1, reason="session_budget_used")
    new = row("new", "paused", 50, 40, reason="session_budget_used")
    new["seed"] = dict(old["seed"])
    # The old row wrote journal recently; creation order decides.
    app, store = make_app(tmp_path, [old, new])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["superseded"] == 1
    closed = store.get("operational", "old")
    assert closed["state"] == "superseded"
    assert closed["reason"] == "new"
    assert store.get("operational", "new")["state"] in (
        "paused", "ready")
    store.close()


def test_seedless_rows_never_supersede_each_other(tmp_path):
    a = row("a", "paused", 100, 30, reason="session_budget_used")
    b = row("b", "paused", 50, 30, reason="session_budget_used")
    a["seed"] = {"table": "x"}
    b["seed"] = {"table": "x"}
    app, store = make_app(tmp_path, [a, b])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["superseded"] == 0
    store.close()


# -- B3: cooldown origin fixed at state entry ------------------------

def test_cooldown_measured_from_state_since_not_journal():
    # Paused 13h ago (cooldown 12h), journal written 1h ago:
    # the journal write must not restart the cooldown.
    paused = row("p", "paused", 100, 1,
                 reason="generation_incomplete",
                 state_since=stamp(13))
    assert session_sweep.classify(paused, NOW) == (
        "resume", "cooldown_elapsed")
    # Paused 1h ago, journal idle 30h: not yet.
    fresh = row("p2", "paused", 100, 30,
                reason="generation_incomplete",
                state_since=stamp(1))
    assert session_sweep.classify(fresh, NOW) == ("wait", "cooldown")


def test_save_stamps_state_since_on_transition_only(tmp_path):
    store = Store(tmp_path / "eva.db")
    base = row("s", "ready", 10, 1)
    store.put("operational", "s", base)
    paused = session.save(store, base, state="paused",
                          reason="generation_incomplete")
    first_stamp = paused["state_since"]
    assert first_stamp
    # Re-saving the same state+reason and journal writes keep it.
    again = session.save(store, paused, state="paused",
                         reason="generation_incomplete")
    assert again["state_since"] == first_stamp
    noted = session.record(store, again, "hold_notice")
    assert noted["state_since"] == first_stamp
    # Reason change inside paused is a new episode; leaving
    # paused clears the stamp.
    changed = session.save(store, noted, state="paused",
                           reason="session_budget_used")
    assert changed["state_since"] >= first_stamp
    ready = session.save(store, changed, state="ready", reason=None)
    assert ready["state_since"] is None
    store.close()


def test_legacy_row_state_since_stamped_once_by_sweep(tmp_path):
    legacy = row("legacy", "paused", 100, 2,
                 reason="generation_incomplete")
    app, store = make_app(tmp_path, [legacy])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["waiting_cooldown"] == 1
    stamped = store.get("operational", "legacy")
    assert stamped["state_since"] == stamp(2)
    # A later journal write does not move the origin, so the
    # cooldown still elapses 12h after the original pause.
    stamped["journal"] = [*stamped["journal"],
                          {"kind": "hold_notice", "at": stamp(1)}]
    store.put("operational", "legacy", stamped)
    later = NOW + timedelta(hours=11)
    counts = session_sweep.sweep_sessions(app, moment=later)
    assert counts["resumed"] == 1
    store.close()


# -- B4: code revision resumes waiting too ---------------------------

def test_code_revision_resumes_waiting_immediately(tmp_path):
    waiting = row("w", "waiting", 100, 1,
                  reason="research_unresolved",
                  sweep={"attempts": 1, "progress_mark": 0,
                         "revision": "session-sweep-3"})
    app, store = make_app(tmp_path, [waiting])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["resumed"] == 1
    resumed = store.get("operational", "w")
    assert resumed["state"] == "ready"
    assert resumed["journal"][-1]["reason"] == "code_revision_changed"
    store.close()
