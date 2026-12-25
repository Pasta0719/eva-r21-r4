"""Extra learning lanes without lowering quality.

One cognition session ran at a time, so while EVA waited on search,
fetch or material supply, nothing else thought, and while it thought,
nothing else waited productively.  Extra lanes run additional
*learning* sessions concurrently so those waits overlap.

Quality guardrails, so this does not make EVA worse:

- At most MAX_LANES sessions at once (primary + extra learning lanes).
- Model inference stays serialized per endpoint (the router lock is
  untouched) and llama-server keeps one slot: lanes overlap waiting,
  not GPU compute, so answers are produced exactly as before.
- A lane never runs the same session, or the same proposal shape
  (dataset + input/output types), as another running lane.
- Recent format/technical failures shrink the lane limit back to one
  until the failure rate recovers.
- Dialogue takes priority: no new lane starts while chat is pending.
- Adoption still requires the independent evaluation; nothing here
  changes criteria, conclusions, or approvals.
"""
from __future__ import annotations

MAX_LANES = 3
# Failure-rate window: at/above this share of recent journal entries
# being format/technical failures, extra lanes close.
FAILURE_RATE_LIMIT = 0.35
MIN_SAMPLE = 12

_FAILURE_KINDS = ("format_failure", "technical_failure")


def is_learning_session(row):
    """A session carrying a learning proposal or ready to learn."""
    if not row:
        return False
    if row.get("learning_preparation"):
        return True
    pending = row.get("pending") or {}
    if pending.get("action") in ("learn", "prepare_learning"):
        return True
    return any(e.get("kind") in ("learning_preparation", "learning_task_acceptance")
               for e in row.get("journal") or [])


def proposal_shape(row):
    prep = (row or {}).get("learning_preparation") or {}
    return (str(prep.get("dataset") or "").strip(),
            str(prep.get("input_type") or "").strip(),
            str(prep.get("output_type") or "").strip())


def lane_limit(recent_kinds):
    """How many sessions may run at once given recent journal kinds.

    recent_kinds: iterable of journal entry kinds, newest last.
    A high format/technical failure share closes extra lanes (limit 1)
    until enough clean entries push the rate back down.
    """
    kinds = list(recent_kinds)[-60:]
    if len(kinds) < MIN_SAMPLE:
        return MAX_LANES
    failures = sum(1 for k in kinds if k in _FAILURE_KINDS)
    if failures / len(kinds) >= FAILURE_RATE_LIMIT:
        return 1
    if failures / len(kinds) >= FAILURE_RATE_LIMIT / 2:
        return 2
    return MAX_LANES


def recent_journal_kinds(store, kind, limit_rows=40):
    """Journal kinds from recent sessions, for the failure-rate guard."""
    kinds = []
    for state in ("ready", "waiting", "paused", "finished"):
        for _key, row in store.rows("operational", limit_rows,
                                    kind=kind, state=state):
            for entry in row.get("journal") or []:
                kinds.append(entry.get("kind") or "")
    return kinds


def pick_lane_session(rows, running_ids, running_shapes):
    """First ready learning session not duplicating a running lane."""
    for row in rows:
        if row.get("state") != "ready" or row.get("id") in running_ids:
            continue
        if row.get("inference_inflight"):
            continue
        if not is_learning_session(row):
            continue
        shape = proposal_shape(row)
        if shape[0] and shape in running_shapes:
            continue
        return row
    return None


def split_deadline_seconds(pending_inferences, base=240):
    """Split-inference deadline given lanes queued at the endpoint.

    Background inference is serialized at the single model endpoint,
    so a lane's select/complete calls wait behind other lanes.  That
    queue wait must not eat the session's own inference allowance:
    each already-running/queued background inference adds one base
    window, capped at three windows total.
    """
    pending = max(0, int(pending_inferences or 0))
    return base * (1 + min(pending, 2))


def primary_dispatch_blocked(row_id, lane_rows):
    """True when an extra lane is already running this session.

    The primary lane picks the top ready session without knowing an
    extra lane is mid-step on it; stepping the same row concurrently
    records interrupted inference and repeats the same intent.  The
    primary lane waits for the next tick instead.
    """
    if not row_id:
        return False
    return any(lane_row_id == row_id
               for lane_row_id, _shape in (lane_rows or {}).values())
