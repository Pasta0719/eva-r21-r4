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
- One lane is reserved for exploration: a proposal whose evaluability
  is unknown (signal/experience seed, or a learning task the supply
  side has not authorised) is accepted into that lane instead of
  competing with ordinary learning for every slot, and if supply
  cannot serve it the reason is recorded back to EVA (see
  independent_material.supply_reason_text).  The reservation only
  binds while an exploration session is actually waiting -- with none
  waiting, ordinary learning may use every lane, so nothing idles.
  Exploration itself is capped at the one reserved lane, so it cannot
  starve ordinary learning either.  When the failure guard shrinks
  the limit to one, no extra lane (exploration included) starts:
  not making EVA worse outranks exploration.
"""
from __future__ import annotations

MAX_LANES = 3
EXPLORATION_RESERVED_LANES = 1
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


def is_exploration_session(row):
    """A learning session whose evaluability is not yet established.

    Signal/experience seeds are exploration by construction; a
    prepared task the supply side has not authorised
    (learning_task_acceptance present and not authorised) is exactly
    the unknown-evaluability proposal the reserved lane exists for.
    A session with no acceptance record yet but an exploration seed
    still counts; an ordinary authorised task does not."""
    if not row:
        return False
    seed = row.get("seed") or {}
    if seed.get("track") == "exploration":
        return True
    if seed.get("table") == "signal_candidate":
        return True
    if seed.get("failure_origin"):
        return True
    acceptance = row.get("learning_task_acceptance") or {}
    status = acceptance.get("status")
    if status and status != "criterion_triple_authorized":
        return True
    return False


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
    """Journal kinds from recent sessions, for the failure-rate guard.

    Chronological by journal timestamp, newest last: lane_limit
    reads the tail of this list, so the tail must be the most
    recent entries.  Concatenating per-state scans put finished
    sessions' old journals at the tail, and the failure guard
    judged those instead of the current failure rate (real
    machine 2026-12-28: technical failures were 28% of the last
    hour's journal entries while extra lanes stayed open).
    Entries without a parseable timestamp sort first, so they
    cannot masquerade as recent.
    """
    from datetime import datetime, timezone

    def stamp(entry):
        value = entry.get("at") if isinstance(entry, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str) and value:
            try:
                parsed = datetime.fromisoformat(
                    value.replace("Z", "+00:00"))
            except ValueError:
                return float("-inf")
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        return float("-inf")

    entries = []
    for state in ("ready", "waiting", "paused", "finished"):
        for _key, row in store.rows("operational", limit_rows,
                                    kind=kind, state=state):
            for entry in row.get("journal") or []:
                if isinstance(entry, dict):
                    entries.append((stamp(entry), entry.get("kind") or ""))
    entries.sort(key=lambda item: item[0])
    return [kind_name for _at, kind_name in entries]


def pick_lane_session(rows, running_ids, running_shapes, *,
                      limit=MAX_LANES, running_total=None,
                      running_exploration=0):
    """First ready learning session not duplicating a running lane.

    Exploration reservation: while an exploration session waits and
    none is running, ordinary sessions may fill at most
    ``limit - EXPLORATION_RESERVED_LANES`` lanes, so the last slot
    stays open for exploration even if ordinary sessions are listed
    first.  Exploration sessions run in at most the reserved lane.
    With no exploration waiting, ordinary sessions may use all lanes.
    ``running_total`` counts every running session lane (primary
    included); it defaults to the running-id count for older callers.
    """
    if running_total is None:
        running_total = len(running_ids or ())
    eligible = []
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
        eligible.append(row)
    exploration_waiting = any(is_exploration_session(r) for r in eligible)
    ordinary_running = max(0, running_total - running_exploration)
    for row in eligible:
        if is_exploration_session(row):
            if running_exploration >= EXPLORATION_RESERVED_LANES:
                continue
        elif (exploration_waiting and not running_exploration
              and limit >= 2
              and ordinary_running >= limit - EXPLORATION_RESERVED_LANES):
            # Keep the reserved slot open; an exploration row later
            # in the list still gets picked in this same call.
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
