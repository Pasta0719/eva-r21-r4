"""Session sweep: every open cognition session has a way out.

山口さんの条件（2026-12-27）: 閉じる掃除役がない回路を作らない。
入口だけでなく出口（再開・置き換わり・期限切れ）まで届くこと、
走査が直近N件の窓で古い仕事を見落とさないこと、待ちを滞留と
数えない場合でも件数と最古が数字で見えること。

仕組み:
- 全ての未終了セッション（paused/waiting）を古い順に全件走査し、
  構造条件で分類する。理由の列挙で決めない: 状態・経過時間・
  材料待ちかどうか・同じ種の新しいセッションがあるか・進捗が
  あったか、で決める。知らない理由の言い回しも同じ経路を通る。
- 材料待ち（独立材料の保留・学習準備あり）は材料到着の再開経路が
  受け持つ。掃除役は期限（7日）だけ見て、超えたら理由付きで閉じる。
- それ以外の待ち・停止は冷却時間の後に新しい予算で再開キューへ
  戻す。1回の掃除で再開する上限は保ち、古い順に処理するので
  古い仕事が新しい仕事の後ろに永久に並ぶことはない。
- 再開しても進捗（ジャーナル・完了意図の増加）がないまま上限回数
  に達したもの、7日を超えて進捗が止まったものは expired で閉じ、
  理由と履歴（ジャーナル）を残す。同じ種の新しいセッションに
  置き換わったものは superseded で閉じる。
- 掃除の判定・試行回数・失敗理由は各行の sweep に記録する。
  掃除全体の内訳数字は戻り値と状態ファイルで見える。
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from ..kernel import now as kernel_now
from ..perception.documents import evaluation_session, session_document_fence

KIND = "cognition_session"
# Bump when resume-relevant code changes: technical pauses recorded
# under an older revision become eligible immediately instead of
# waiting out the cooldown.
# Revision 3: progress means completed/validated work, not any
# journal entry (technical failures and no_progress entries used to
# reset the attempt count, so a session that only failed was resumed
# forever and the backlog never digested); a protected input that
# structurally exceeds the context expires after one repeated
# failure instead of being resumed into the same refusal.
SWEEP_REVISION = "session-sweep-3"
# Revision 1 stored progress_mark from before the "resumed" journal
# entry was appended, so the resume itself always looked like
# progress at the next sweep and the no-progress attempt count
# reset forever.  Rows still carrying that revision have a mark
# that is exactly one short; the threshold below compensates for
# that one entry and no more.
_POISONED_PROGRESS_REVISIONS = frozenset({"session-sweep-1"})

RESUME_CAP_PER_SWEEP = 12
# Resuming into an already-long ready queue only moves the backlog:
# keep at most this many sessions ready, oldest paused/waiting first.
READY_QUEUE_LIMIT = 16
CLOSE_CAP_PER_SWEEP = 64
SWEEP_INTERVAL_SECONDS = 60.0

WAITING_COOLDOWN_SECONDS = 6 * 3600
PAUSED_COOLDOWN_SECONDS = 12 * 3600
BUDGET_COOLDOWN_SECONDS = 3600
MATERIAL_WAIT_LIMIT_SECONDS = 7 * 24 * 3600
EXPIRY_AGE_SECONDS = 7 * 24 * 3600
EXPIRY_IDLE_SECONDS = 24 * 3600
MAX_RESUMES_WITHOUT_PROGRESS = 3
STALE_INFLIGHT_SECONDS = 2 * 3600

# Reasons that mean "waiting on independent material supply".  These
# are structural states of the supply circuit, not wording variants:
# the material-arrival path resumes them, the sweep only enforces
# the lifetime.
MATERIAL_WAIT_REASONS = frozenset({
    "independent_material_held", "pending_independent_material",
})
BUDGET_REASONS = frozenset({"session_budget_used"})


def _parse(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def journal_times(row):
    times = [t for t in (_parse(e.get("at")) for e in row.get("journal") or []
                         if isinstance(e, dict)) if t is not None]
    return times


def first_activity(row):
    times = journal_times(row)
    return min(times) if times else _parse(row.get("at"))


def last_activity(row):
    times = journal_times(row)
    return max(times) if times else _parse(row.get("at"))


# Journal kinds that are work product, not activity.  Counting every
# entry made failure itself look like progress: a resumed session
# that only recorded technical_failure / format_failure / no_progress
# reset its attempt count at the next sweep, so
# MAX_RESUMES_WITHOUT_PROGRESS never fired and paused sessions
# cycled resume -> fail -> resume until the 7-day lifetime, eating
# the inference the ready queue needed (real machine 2026-12-28:
# 264 paused/waiting, 166 past the sweep horizon, 0 resumed because
# new admissions kept the ready queue above its limit).
PROGRESS_KINDS = frozenset({
    "validated_plan", "skill_result", "measured_result",
    "learning_task_acceptance", "inherited_holdout_result",
    "self_rewrite_proposal", "pc_operation",
})


def progress_mark(row):
    """Completed intents plus validated work-product entries.

    Stored marks from revision <=2 counted every journal entry, so
    they are larger than any mark computed here; comparing a new
    mark against an old threshold therefore never invents progress
    that did not happen, and the first revision-3 resume stores a
    mark in the new units.
    """
    return (len(row.get("completed_intents") or [])
            + sum(1 for e in row.get("journal") or []
                  if isinstance(e, dict)
                  and e.get("kind") in PROGRESS_KINDS))


def _protected_input_exceeds(row):
    """Last failure was a structural context fit refusal.

    The protected input (instructions, schema, required evidence --
    the parts the packer may not drop) plus the minimum generation
    room exceeds the context, so resuming the same packet into the
    same route refuses again before HTTP, every time.  That is not
    a cooldown wait; it needs a route/revision change or an exit.
    """
    for entry in reversed(row.get("journal") or []):
        if not isinstance(entry, dict):
            continue
        if entry.get("kind") in PROGRESS_KINDS:
            return False
        if entry.get("kind") != "technical_failure":
            continue
        if entry.get("status") != "prompt_budget_exceeded":
            return False
        for diag in entry.get("diagnostics") or []:
            # Only the structural name: the floor name also fires
            # when a smaller generation room would have fit, and
            # those rows keep the ordinary resume path.  Rows from
            # before the split carry only the floor name and exit
            # through the attempts-without-progress rule instead.
            if isinstance(diag, dict) and (
                    "protected_input_alone_exceeds_context"
                    in (diag.get("fit_reasons") or [])):
                return True
        return False
    return False


def _attempts_without_progress(row, sweep):
    """Resume attempts, reset only by progress after the resume.

    The stored mark is taken after the resume's own journal entry,
    so merely being resumed again (paused/waiting with no new
    journal or completed intent since) keeps counting toward
    MAX_RESUMES_WITHOUT_PROGRESS instead of resetting it.
    """
    attempts = sweep.get("attempts") or 0
    if not attempts:
        return 0
    threshold = sweep.get("progress_mark") or 0
    if sweep.get("revision") in _POISONED_PROGRESS_REVISIONS:
        threshold += 1
    if progress_mark(row) > threshold:
        return 0
    return attempts


def open_sessions(store, states=("paused", "waiting")):
    """Every open session, oldest activity first.  No recent-N window."""
    if getattr(store, "db", None) is None:
        out = [row for state in states
               for _key, row in store.rows(
                   "operational", 100000, kind=KIND, state=state)
               if isinstance(row, dict) and row.get("id")]
        out.sort(key=lambda row: (
            last_activity(row) or datetime.min.replace(tzinfo=timezone.utc),
            row["id"]))
        return out
    marks = ",".join("?" for _ in states)
    rows = store.db.execute(
        "SELECT id, body FROM operational "
        "WHERE json_extract(body,'$.kind')=? "
        f"AND json_extract(body,'$.state') IN ({marks})",
        (KIND, *states)).fetchall()
    out = []
    for key, body_text in rows:
        try:
            body = json.loads(body_text)
        except (TypeError, ValueError):
            continue
        if isinstance(body, dict) and body.get("id"):
            out.append(body)
    out.sort(key=lambda row: (
        last_activity(row) or datetime.min.replace(tzinfo=timezone.utc),
        row["id"]))
    return out


def all_sessions(store, state=None, reason=None):
    """Every session (optionally one state/reason), oldest first.

    Replacement for newest-first ``store.rows(..., 40)`` scans whose
    window silently dropped older sessions out of every resume path.
    """
    if getattr(store, "db", None) is None:
        filters = {"kind": KIND}
        if state is not None:
            filters["state"] = state
        if reason is not None:
            filters["reason"] = reason
        out = [row for _key, row in store.rows(
                   "operational", 100000, **filters)
               if isinstance(row, dict) and row.get("id")]
        out.sort(key=lambda row: (
            last_activity(row) or datetime.min.replace(tzinfo=timezone.utc),
            row["id"]))
        return out
    query = ("SELECT id, body FROM operational "
             "WHERE json_extract(body,'$.kind')=?")
    params = [KIND]
    if state is not None:
        query += " AND json_extract(body,'$.state')=?"
        params.append(state)
    if reason is not None:
        query += " AND json_extract(body,'$.reason')=?"
        params.append(reason)
    out = []
    for _key, body_text in store.db.execute(query, params).fetchall():
        try:
            body = json.loads(body_text)
        except (TypeError, ValueError):
            continue
        if isinstance(body, dict) and body.get("id"):
            out.append(body)
    out.sort(key=lambda row: (
        last_activity(row) or datetime.min.replace(tzinfo=timezone.utc),
        row["id"]))
    return out


def _seed_key(row):
    seed = row.get("seed") or {}
    return (seed.get("table"), seed.get("record"))


def classify(row, moment, *, superseded_by=None):
    """Structural decision for one open session.

    Returns (action, detail) where action is one of
    resume / expire / supersede / wait / skip.
    """
    state = row.get("state")
    reason = row.get("reason")
    if state not in ("paused", "waiting"):
        return "skip", "not_open"
    exchange = row.get("human_exchange") or {}
    if exchange.get("state") == "pending":
        return "skip", "human_exchange_pending"
    if superseded_by:
        return "supersede", superseded_by
    first = first_activity(row)
    last = last_activity(row)
    age = (moment - first).total_seconds() if first else None
    idle = (moment - last).total_seconds() if last else None
    sweep = row.get("sweep") or {}
    # Progress since the last sweep resume resets the no-progress
    # count; the resume entry itself is not progress.
    attempts = _attempts_without_progress(row, sweep)
    # Only the supply circuit's own held states are material waits.
    # A research_unresolved session that also has a learning
    # preparation is EVA's own decision to wait; treating it as a
    # material wait trapped it forever, because the material-arrival
    # path excluded research_unresolved sessions (real machine,
    # 2026-12-27: 73 such sessions, none resumed).
    material_wait = reason in MATERIAL_WAIT_REASONS
    if material_wait:
        # Both supply-waiting states (pending and held) end here.
        # The bound is the session's age, not only its idle time:
        # journal activity while waiting (hold notices, re-judgment)
        # must not push the exit out forever, and a row with no
        # parseable timestamp cannot prove it is still young.
        if age is None and idle is None:
            return "expire", "material_wait_timestamp_missing"
        if (age is not None and age > MATERIAL_WAIT_LIMIT_SECONDS) or \
                (idle is not None and idle > MATERIAL_WAIT_LIMIT_SECONDS):
            return "expire", "material_wait_lifetime_exceeded"
        return "wait", "material_arrival_path"
    if _protected_input_exceeds(row) and attempts >= 1 \
            and sweep.get("revision") == SWEEP_REVISION:
        # Already resumed once into the same structural refusal and
        # produced no validated work: another resume is the same
        # refusal.  Expire with the reason recorded (journal and
        # seed material stay; supply may re-present it under a
        # larger context), instead of holding the backlog slot for
        # the 7-day lifetime.
        return "expire", "protected_input_exceeds_context"
    if attempts >= MAX_RESUMES_WITHOUT_PROGRESS:
        return "expire", "resume_attempts_exhausted_without_progress"
    if (age is not None and age > EXPIRY_AGE_SECONDS
            and idle is not None and idle > EXPIRY_IDLE_SECONDS):
        # Past the designed lifetime with no progress for a day:
        # expire even if the queue never reached it, so a backlog
        # cannot outlive its lifetime by starvation.
        return "expire", "lifetime_exceeded_without_progress"
    if age is not None and age > EXPIRY_AGE_SECONDS \
            and (sweep.get("attempts") or 0) >= 1:
        # Past the designed lifetime and already resumed once by
        # the sweep: the idle condition above can never fire for a
        # session the sweep itself keeps resuming (each resume and
        # journal entry resets idle), and a token progress entry
        # per cycle resets the attempts counter, so such a session
        # could cycle resume -> pause -> resume past its lifetime
        # forever, holding a ready-queue slot the deferred backlog
        # needs (real machine 2026-12-28: 258 deferred behind a
        # full ready queue, ready turnover ~2/hour).  The journal
        # and seed material stay; supply may re-present the work
        # as a fresh session.
        return "expire", "lifetime_exceeded_after_resume"
    if row.get("pending") or row.get("inference_inflight"):
        if idle is not None and idle > STALE_INFLIGHT_SECONDS:
            return "resume", "stale_inflight_cleared"
        return "wait", "inflight"
    if state == "waiting":
        cooldown = WAITING_COOLDOWN_SECONDS
    elif reason in BUDGET_REASONS:
        cooldown = BUDGET_COOLDOWN_SECONDS
    else:
        cooldown = PAUSED_COOLDOWN_SECONDS
    revision_changed = sweep.get("revision") not in (None, SWEEP_REVISION)
    if revision_changed and state == "paused":
        return "resume", "code_revision_changed"
    if idle is None or idle >= cooldown:
        return "resume", "cooldown_elapsed"
    return "wait", "cooldown"


def _close(store, row, state, detail, moment):
    from . import session
    sweep = dict(row.get("sweep") or {})
    sweep.update(revision=SWEEP_REVISION, last_attempt_at=kernel_now(),
                 decision=state, decision_reason=detail)
    row = session.record(store, row, "sweep_closed", status=state,
                         reason=detail, previous_state=row.get("state"),
                         previous_reason=row.get("reason"))
    closed = session.save(store, row, state=state, reason=detail,
                          pending=None, inference_inflight=None, sweep=sweep)
    # An independent-material request bound to a closed session must
    # not stay pending forever: close it as superseded by the sweep.
    request_id = row.get("independent_request")
    if request_id:
        key = "daily-evaluation-request:" + str(request_id)
        wants = store.get("operational", key, {})
        if wants.get("status") == "pending_independent_material":
            store.put("operational", key, {
                **wants, "status": "superseded_session_closed",
                "superseded_at": kernel_now(),
                "superseded_reason": detail})
    return closed


def _resume(store, row, detail):
    from . import session
    sweep = dict(row.get("sweep") or {})
    attempts = _attempts_without_progress(row, sweep)
    sweep.update(revision=SWEEP_REVISION, last_attempt_at=kernel_now(),
                 attempts=attempts + 1,
                 decision="resume", decision_reason=detail,
                 previous_state=row.get("state"),
                 previous_reason=row.get("reason"))
    row = session.record(store, row, "resumed", status="sweep_resume",
                         reason=detail, previous_reason=row.get("reason"),
                         sweep_attempt=sweep["attempts"])
    # Mark progress only after recording the resume: storing the
    # pre-record mark made the resume's own journal entry count as
    # progress at the next sweep, resetting attempts forever.
    sweep["progress_mark"] = progress_mark(row)
    return session.save(store, row, state="ready", stage="reason",
                        reason=None, pending=None, inference_inflight=None,
                        reason_calls=0, action_calls=0, failures=0,
                        sweep=sweep)


def sweep_sessions(app, *, moment=None, resume_cap=RESUME_CAP_PER_SWEEP,
                   close_cap=CLOSE_CAP_PER_SWEEP):
    """One sweep over every open session, oldest first.

    Returns the classification counts (including how many remain
    waiting and why) so the backlog is visible in numbers, never
    hidden behind a conclusion word.
    """
    store = app.store
    moment = moment or datetime.now(timezone.utc)
    counts = {"scanned": 0, "resumed": 0, "expired": 0, "superseded": 0,
              "waiting_material": 0, "waiting_cooldown": 0,
              "waiting_inflight": 0, "skipped_fenced": 0,
              "skipped_human": 0, "resume_deferred_cap": 0,
              "resume_deferred_ready_queue": 0, "ready_queue": 0,
              "close_deferred_cap": 0, "oldest_open_hours": None,
              "oldest_deferred_hours": None, "backlog_deferred": 0,
              "by_state_reason": {}}
    sessions = open_sessions(store)
    counts["scanned"] = len(sessions)
    if sessions:
        first = min((first_activity(r) for r in sessions
                     if first_activity(r)), default=None)
        if first:
            counts["oldest_open_hours"] = round(
                (moment - first).total_seconds() / 3600, 1)
    # Same-seed replacement: a newer ready/finished session for the
    # same seed means this open one was replaced.
    newest_by_seed = {}
    for row in all_sessions(store):
        if row.get("state") in ("ready", "finished"):
            key = _seed_key(row)
            at = last_activity(row)
            if key not in newest_by_seed or (
                    at and newest_by_seed[key][1]
                    and at > newest_by_seed[key][1]):
                newest_by_seed[key] = (row["id"], at)
    ready_queue = len(all_sessions(store, state="ready"))
    counts["ready_queue"] = ready_queue
    resume_budget = max(0, min(resume_cap, READY_QUEUE_LIMIT - ready_queue))
    resumed = closed = 0
    for row in sessions:
        label = f"{row.get('state')}:{row.get('reason')}"
        counts["by_state_reason"][label] = \
            counts["by_state_reason"].get(label, 0) + 1
        if evaluation_session(store, row) \
                or session_document_fence(store, row):
            counts["skipped_fenced"] += 1
            continue
        replacement = newest_by_seed.get(_seed_key(row))
        superseded_by = None
        if replacement and replacement[0] != row["id"]:
            own = last_activity(row)
            if own is None or (replacement[1] and replacement[1] > own):
                superseded_by = replacement[0]
        action, detail = classify(row, moment, superseded_by=superseded_by)
        try:
            with store.transaction():
                current = store.get("operational", row["id"], {})
                if current.get("state") not in ("paused", "waiting"):
                    continue
                if action == "resume":
                    if resumed >= resume_budget:
                        if resume_budget >= resume_cap:
                            counts["resume_deferred_cap"] += 1
                        else:
                            counts["resume_deferred_ready_queue"] += 1
                        counts["backlog_deferred"] += 1
                        last = last_activity(row)
                        if last is not None:
                            idle_h = round(
                                (moment - last).total_seconds() / 3600, 1)
                            if counts["oldest_deferred_hours"] is None \
                                    or idle_h > counts[
                                        "oldest_deferred_hours"]:
                                counts["oldest_deferred_hours"] = idle_h
                        continue
                    _resume(store, current, detail)
                    resumed += 1
                    counts["resumed"] += 1
                elif action in ("expire", "supersede"):
                    if closed >= close_cap:
                        counts["close_deferred_cap"] += 1
                        continue
                    _close(store, current,
                           "expired" if action == "expire" else "superseded",
                           detail, moment)
                    closed += 1
                    counts["expired" if action == "expire"
                           else "superseded"] += 1
                elif action == "wait":
                    counts[{"material_arrival_path": "waiting_material",
                            "cooldown": "waiting_cooldown",
                            "inflight": "waiting_inflight"}[detail]] += 1
                elif detail == "human_exchange_pending":
                    counts["skipped_human"] += 1
        except Exception as exc:  # one bad row must not stop the sweep
            counts.setdefault("errors", []).append(
                {"session": row["id"], "error_type": type(exc).__name__})
    # Regression-repair records are read and acted on here too, so
    # a missing-cases target is repaired (or marked awaiting the
    # evaluator / unrepairable) even when no learning run reaches
    # the regression gate; the counts keep the backlog visible.
    evolution = getattr(app, "evolution", None)
    repair = getattr(evolution, "repair_regression_cases", None)
    if callable(repair):
        try:
            repairs = repair()
            counts["regression_repairs"] = {
                status: sum(1 for entry in repairs
                            if entry.get("status") == status)
                for status in sorted(
                    {entry.get("status") for entry in repairs})}
        except Exception as exc:
            counts.setdefault("errors", []).append(
                {"session": "regression_repair",
                 "error_type": type(exc).__name__})
    counts["at"] = kernel_now()
    counts["revision"] = SWEEP_REVISION
    app._session_sweep_counts = counts
    return counts


def sweep_due(app):
    last = getattr(app, "_session_sweep_at", None)
    return last is None or time.time() - last >= SWEEP_INTERVAL_SECONDS


def run_sweep_if_due(app):
    if not sweep_due(app):
        return getattr(app, "_session_sweep_counts", None)
    app._session_sweep_at = time.time()
    try:
        return sweep_sessions(app)
    except Exception as exc:
        counts = {"error_type": type(exc).__name__, "at": kernel_now()}
        app._session_sweep_counts = counts
        return counts
