"""Session sweep: every open cognition session has a way out.

山口さんの条件（2026-12-27）: 閉じる掃除役がない回路を作らない。
入口だけでなく出口（再開・置き換わり・期限切れ）まで届くこと、
走査が直近N件の窓で古い仕事を見落とさないこと、待ちを滞留と
数えない場合でも件数と最古が数字で見えること。

仕組み:
- 全ての未終了セッション（paused/waiting/ready/switched/
  waiting_for_human）を古い順に全件走査し、構造条件で分類する。
  理由の列挙で決めない: 状態・経過時間・材料待ちかどうか・同じ種の
  新しいセッションがあるか・進捗があったか、で決める。知らない
  理由の言い回しも同じ経路を通る。ready/switched は再開対象では
  ないが、年齢判定（7日寿命・置き換わり）の対象ではある:
  ready のまま枠を握り続ける行にも出口が要る（2026-12-28:
  ready 17件が年齢115-119時間で判定を受けずにいた）。
- 材料待ち（独立材料の保留・学習準備あり）は材料到着の再開経路が
  受け持つ。掃除役は期限（7日）だけ見て、超えたら理由付きで閉じる。
  人間待ち（質問から7日、回答が来た行は例外）と柵付き
  （評価専用資料の互換柵、年齢7日）にも同じ出口がある。
- 再開予算が無くて延期した事実は初回延期時刻と一緒に記録する。
  年齢7日を超え、延期記録がある行は、ジャーナル書き込みで
  無活動時間が切れ続けても期限切れで閉じられる。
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
from ..perception.documents import session_document_fence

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
# Revision 4: ready/switched/waiting_for_human join the age scan;
# deferral is recorded so starvation cannot outlive the lifetime;
# human waits and document-fenced rows get the 7-day exit;
# pc_operation / self_rewrite_proposal no longer count as progress
# (a refused PC operation is recorded the same way, so one entry
# reset the attempt count); the cooldown origin is fixed at the
# moment the row entered paused/waiting (state_since), not the
# last journal write; a code revision resumes waiting rows
# immediately too, not only paused ones.
SWEEP_REVISION = "session-sweep-4"

# Every state that is not an exit.  The sweep scans all of them:
# a state the scan does not reach is a state with no way out.
OPEN_STATES = ("paused", "waiting", "ready", "switched",
               "waiting_for_human")
# States whose rows the sweep may resume into the ready queue.
RESUMABLE_STATES = ("paused", "waiting")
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


def state_since(row):
    """When the row entered its current paused/waiting episode.

    session.save stamps state_since on the transition (and on a
    reason change inside paused/waiting); journal writes while
    waiting do not move it, so the cooldown origin is fixed
    instead of restarting at every hold notice.  Rows from before
    the stamp fall back to their last journal activity, and the
    sweep persists that derived origin once so it stops moving.
    """
    return _parse(row.get("state_since")) or last_activity(row)


def _human_wait(row):
    """(pending, answered, wait_start) for the human exchange.

    A reply (human_reply journal entry, or the exchange leaving
    pending) means the dialogue answered: such a row is never
    closed as a human wait.  wait_start is the human_notice that
    asked the pending question; the 7-day exit measures the wait
    itself, so a question asked late in a session's life still
    gets its full answerable window.
    """
    exchange = row.get("human_exchange") or {}
    journal = [e for e in row.get("journal") or []
               if isinstance(e, dict)]
    pending = exchange.get("state") == "pending" or \
        row.get("state") == "waiting_for_human"
    start = None
    for entry in reversed(journal):
        if entry.get("kind") == "human_notice" and (
                not exchange.get("event_id")
                or entry.get("event_id") == exchange.get("event_id")):
            start = _parse(entry.get("at"))
            break
    # A reply to an earlier question does not answer this one:
    # the reply must name the pending event or follow its notice.
    answered = exchange.get("state") in ("answered", "declined") or \
        any(e.get("kind") == "human_reply" and (
            (exchange.get("event_id")
             and e.get("request_id") == exchange.get("event_id"))
            or (start is not None and _parse(e.get("at")) is not None
                and _parse(e.get("at")) > start))
            for e in journal)
    return pending, answered, start


# Journal kinds that are work product, not activity.  Counting every
# entry made failure itself look like progress: a resumed session
# that only recorded technical_failure / format_failure / no_progress
# reset its attempt count at the next sweep, so
# MAX_RESUMES_WITHOUT_PROGRESS never fired and paused sessions
# cycled resume -> fail -> resume until the 7-day lifetime, eating
# the inference the ready queue needed (real machine 2026-12-28:
# 264 paused/waiting, 166 past the sweep horizon, 0 resumed because
# new admissions kept the ready queue above its limit).
# Only completed intents (counted in progress_mark) and validated
# outcomes reset the attempt count.  pc_operation is recorded for
# refused/failed receipts exactly as for done ones, and
# self_rewrite_proposal is a proposal, not a validated outcome:
# one such entry used to reset the count, so a session that only
# poked at the PC (or only proposed) was resumed forever.
PROGRESS_KINDS = frozenset({
    "validated_plan", "skill_result", "measured_result",
    "learning_task_acceptance", "inherited_holdout_result",
})


def progress_mark(row):
    """Completed intents plus validated work-product entries.

    Stored marks from older revisions counted more journal kinds
    (every entry up to revision 2; pc_operation and
    self_rewrite_proposal up to revision 3), so they are larger
    than any mark computed here; comparing a new mark against an
    old threshold therefore never invents progress that did not
    happen, and the first resume under this revision stores a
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


def open_sessions(store, states=OPEN_STATES):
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


def classify(row, moment, *, superseded_by=None, fence=None):
    """Structural decision for one open session.

    Returns (action, detail) where action is one of
    resume / expire / supersede / wait / skip.  Every open state
    is judged; only paused/waiting can be resumed, the rest get
    the age exits (lifetime, superseded, human/fence/material)
    and otherwise wait under their own path.
    """
    state = row.get("state")
    reason = row.get("reason")
    if state not in OPEN_STATES:
        return "skip", "not_open"
    first = first_activity(row)
    last = last_activity(row)
    age = (moment - first).total_seconds() if first else None
    idle = (moment - last).total_seconds() if last else None
    sweep = row.get("sweep") or {}
    # Progress since the last sweep resume resets the no-progress
    # count; the resume entry itself is not progress.
    attempts = _attempts_without_progress(row, sweep)
    past_lifetime = age is not None and age > EXPIRY_AGE_SECONDS
    # Human wait: the dialogue owns the row while the question is
    # answerable, but not forever.  A reply that already arrived
    # is the exception -- that row goes through the ordinary
    # judgement below, never the human-wait exit.
    pending_human, answered, wait_start = _human_wait(row)
    if pending_human and not answered:
        waited = (moment - wait_start).total_seconds() \
            if wait_start else None
        if (waited is not None and waited > EXPIRY_AGE_SECONDS) or \
                (waited is None and past_lifetime):
            # No notice timestamp and past the lifetime: the row
            # cannot prove the question is still young.
            return "expire", "human_wait_lifetime_exceeded"
        return "skip", "human_exchange_pending"
    if superseded_by:
        return "supersede", superseded_by
    if fence:
        # Document-fenced rows are never resumed (the fence is a
        # compatibility protection for evaluation-only material),
        # but the fence is not a lifetime exemption: past 7 days
        # the row closes with the fence denial recorded, instead
        # of sitting skipped forever.
        if past_lifetime or (age is None and idle is None):
            return "expire", f"fenced_lifetime_exceeded:{fence}"
        return "skip", "fenced"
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
        if state in RESUMABLE_STATES:
            return "wait", "material_arrival_path"
        # ready/switched with a stale material reason: the
        # dispatch / material-arrival path owns it until the
        # lifetime above fires.
    if state != "ready" and _protected_input_exceeds(row) \
            and attempts >= 1:
        # Already resumed once into the same structural refusal and
        # produced no validated work: another resume is the same
        # refusal.  The diagnostic name is the structural evidence;
        # no sweep-revision stamp is required (rows resumed under
        # an older revision were unreachable).  Expire with the
        # reason recorded -- journal and seed material stay in the
        # closed row -- instead of holding the backlog slot for
        # the 7-day lifetime.  A ready row gets its run first: if
        # the packet still refuses, it pauses and expires here.
        return "expire", "protected_input_exceeds_context"
    if state != "ready" \
            and attempts >= MAX_RESUMES_WITHOUT_PROGRESS:
        # A ready row at the cap is about to take its last resume
        # run; the cap judges it when it pauses again.
        return "expire", "resume_attempts_exhausted_without_progress"
    if past_lifetime and sweep.get("deferral"):
        # The sweep wanted to resume this row and had no budget;
        # that deferral is recorded with its first time.  Past
        # the lifetime, starvation is an exit, not a reason to
        # live on: journal writes while waiting keep idle under
        # a day, so the idle condition below may never fire for
        # the 245 never-resumed rows behind a full ready queue.
        return "expire", "lifetime_exceeded_after_deferral"
    if past_lifetime and idle is not None \
            and idle > EXPIRY_IDLE_SECONDS:
        # Past the designed lifetime with no progress for a day:
        # expire even if the queue never reached it, so a backlog
        # cannot outlive its lifetime by starvation.
        return "expire", "lifetime_exceeded_without_progress"
    if past_lifetime and (sweep.get("attempts") or 0) >= 1:
        # Past the designed lifetime and already resumed once by
        # the sweep: the idle condition above can never fire for a
        # session the sweep itself keeps resuming (each resume and
        # journal entry resets idle), and a token progress entry
        # per cycle resets the attempts counter, so such a session
        # could cycle resume -> pause -> resume past its lifetime
        # forever, holding a ready-queue slot the deferred backlog
        # needs (real machine 2026-12-28: 258 deferred behind a
        # full ready queue, ready turnover ~2/hour).  This also
        # closes ready/switched rows past their lifetime that were
        # resumed into the queue and never dispatched.  The
        # journal and seed material stay in the closed row.
        return "expire", "lifetime_exceeded_after_resume"
    if state == "ready":
        return "wait", "ready_active"
    if state == "switched":
        # Material arrival / resumption owns a switched row until
        # an age exit above fires.
        return "wait", "switched_wait"
    if state == "waiting_for_human":
        # Answered (or no pending exchange): ordinary judgement
        # already ran; dispatch owns the row now.
        return "wait", "human_answered"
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
    if revision_changed:
        # Resume-relevant code changed since this row was last
        # judged: waiting rows get the immediate resume too, not
        # only paused ones -- the fix that shipped may be exactly
        # what the waiting row was waiting for.
        return "resume", "code_revision_changed"
    since = state_since(row)
    waited = (moment - since).total_seconds() if since else None
    if waited is None or waited >= cooldown:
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
    # The deferral this resume ends must not close the row later:
    # only a deferral recorded since the last resume counts
    # toward the lifetime-after-deferral exit.
    sweep.pop("deferral", None)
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


def _stamp_legacy_state_since(store, row):
    """Persist the derived cooldown origin for pre-stamp rows once.

    Without this, a legacy paused/waiting row's origin is its last
    journal entry, and every journal write while waiting moves
    the cooldown out again.  Stamping the derived value once
    fixes the origin from then on.  No journal entry is written:
    bookkeeping is not activity.
    """
    if row.get("state") not in RESUMABLE_STATES \
            or _parse(row.get("state_since")) is not None:
        return row
    origin = last_activity(row)
    if origin is None:
        return row
    from . import session
    return session.save(store, row, state_since=origin.isoformat())


def _record_deferral(store, row, defer_reason, moment):
    """Record that the sweep wanted to resume this row but could not.

    First deferral time is kept; later deferrals do not rewrite
    the row (the sweep runs every minute and the backlog is
    hundreds of rows).  The record is what lets the lifetime
    exit fire for a starved row whose idle time keeps resetting.
    """
    sweep = dict(row.get("sweep") or {})
    if sweep.get("deferral"):
        return _stamp_legacy_state_since(store, row)
    sweep["deferral"] = {"first_at": moment.isoformat(),
                         "reason": defer_reason}
    from . import session
    patch = {"sweep": sweep}
    if row.get("state") in RESUMABLE_STATES \
            and _parse(row.get("state_since")) is None:
        origin = last_activity(row)
        if origin is not None:
            patch["state_since"] = origin.isoformat()
    return session.save(store, row, **patch)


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
              "waiting_inflight": 0, "ready_active": 0,
              "switched_waiting": 0, "human_answered": 0,
              "skipped_fenced": 0,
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
    # Same-seed replacement: a newer session for the same seed
    # means this open one was replaced.  The newer row need not
    # be ready/finished -- a newer paused/waiting/switched row
    # carries the same seed material, and keeping both means the
    # older one holds a backlog slot for work already re-presented.
    # "Newer" is first activity (creation), not last: journal
    # writes on the old row must not make it look younger than
    # its replacement.  Rows without a seed record never match.
    def _born(row):
        return (first_activity(row) or last_activity(row)
                or datetime.min.replace(tzinfo=timezone.utc),
                row["id"])

    newest_by_seed = {}
    for row in all_sessions(store):
        if row.get("state") in OPEN_STATES + ("finished",):
            key = _seed_key(row)
            if key[1] is None:
                continue
            if key not in newest_by_seed or \
                    _born(row) > newest_by_seed[key][1]:
                newest_by_seed[key] = (row["id"], _born(row))
    ready_queue = len(all_sessions(store, state="ready"))
    counts["ready_queue"] = ready_queue
    resume_budget = max(0, min(resume_cap, READY_QUEUE_LIMIT - ready_queue))
    resumed = closed = 0
    for row in sessions:
        label = f"{row.get('state')}:{row.get('reason')}"
        counts["by_state_reason"][label] = \
            counts["by_state_reason"].get(label, 0) + 1
        fence = session_document_fence(store, row)
        replacement = newest_by_seed.get(_seed_key(row))
        superseded_by = None
        if replacement and replacement[0] != row["id"] \
                and replacement[1] > _born(row):
            superseded_by = replacement[0]
        action, detail = classify(row, moment,
                                  superseded_by=superseded_by,
                                  fence=fence)
        try:
            with store.transaction():
                current = store.get("operational", row["id"], {})
                if current.get("state") != row.get("state"):
                    # Moved since the scan; the next sweep judges
                    # it in its new state instead of acting stale.
                    continue
                if action == "resume":
                    if resumed >= resume_budget:
                        if resume_budget >= resume_cap:
                            counts["resume_deferred_cap"] += 1
                            defer_reason = "resume_cap"
                        else:
                            counts["resume_deferred_ready_queue"] += 1
                            defer_reason = "ready_queue_full"
                        counts["backlog_deferred"] += 1
                        last = last_activity(row)
                        if last is not None:
                            idle_h = round(
                                (moment - last).total_seconds() / 3600, 1)
                            if counts["oldest_deferred_hours"] is None \
                                    or idle_h > counts[
                                        "oldest_deferred_hours"]:
                                counts["oldest_deferred_hours"] = idle_h
                        _record_deferral(store, current, defer_reason,
                                         moment)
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
                            "inflight": "waiting_inflight",
                            "ready_active": "ready_active",
                            "switched_wait": "switched_waiting",
                            "human_answered": "human_answered",
                            }[detail]] += 1
                    _stamp_legacy_state_since(store, current)
                elif detail == "human_exchange_pending":
                    counts["skipped_human"] += 1
                elif detail == "fenced":
                    counts["skipped_fenced"] += 1
                    _stamp_legacy_state_since(store, current)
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
