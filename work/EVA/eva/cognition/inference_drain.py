"""Inference-rotation drain helpers (2026-12-28 stagnation repair).

The measured bottleneck was not admission: journal entries ran at
~119/hour against 1-2 exits/hour, research inference median was
57.6s on ~19k-token prompts, boundary review took ~23% of
inference time, and transport failures (inference_unavailable
~12/hour, interrupted 9-12/hour) still consumed the session's
reason_calls cap (12) and its 3-failure pause.  These helpers are
the mechanical parts of the repair, kept pure so they can be
tested without a model:

* transport-failure classification, so a connection that never
  produced a model answer refunds reason_calls/failures instead
  of pausing the session (the criteria themselves do not move:
  form failures, incomplete generation and budget refusals still
  count exactly as before);
* an exact memo for the authority revalidation that used to run
  its heavy recomputation inside the endpoint lock and on every
  reasoning delta (~260s/hour inside the lock);
* the no-progress pre-gate: the mechanically decidable part
  (the last journal entry is a no_progress return for action A)
  is applied before inference by removing A from this turn's
  menu only, instead of spending a ~57s inference to be told
  the same thing again;
* the generation gate thresholds for daily-research /
  public_intent inflow while the backlog is large.
"""
from __future__ import annotations

import time

# Error names (diagnostics carry type(exc).__name__) that mean the
# transport, not the model, failed: no answer was produced, so the
# turn must not consume the session's reasoning/failure budget.
TRANSPORT_ERROR_NAMES = frozenset({
    "ReadError", "ConnectError", "ConnectTimeout", "ReadTimeout",
    "WriteError", "WriteTimeout", "PoolTimeout", "NetworkError",
    "RemoteProtocolError", "ConnectionResetError",
    "ConnectionRefusedError", "BrokenPipeError",
    # InferenceUnavailable is deliberately absent: it is also the
    # empty-body error after a received response, which counts.
    # The no-response cases are caught by failure_stage below.
})

# Session-level error codes from session.infer() that can be
# transport failures.  structured_response_failure,
# generation_incomplete, prompt_budget_exceeded and
# split_input_changed are deliberately absent: the model (or the
# budget/authority gate) answered, and those still count.
TRANSPORT_SESSION_ERRORS = frozenset({
    "inference_unavailable", "waiting_for_model",
})


def is_transport_failure(error, diagnostics=None):
    """True when `error` (session.infer code) was transport-only.

    Diagnostics decide the ambiguous cases: an HTTP response that
    arrived (even a 4xx/validation failure) is not transport; a
    5xx from the local server, a network error name, an
    endpoint-wait timeout, or no diagnostics at all (route
    unavailable / queue full / circuit open -- nothing was sent)
    is.  A split deadline counts only when nothing was ever sent.
    """
    diagnostics = [d for d in (diagnostics or []) if isinstance(d, dict)]
    if error == "split_inference_deadline":
        return bool(diagnostics) and not any(
            d.get("http_request_started") for d in diagnostics)
    if error not in TRANSPORT_SESSION_ERRORS:
        return False
    if not diagnostics:
        return True
    last = diagnostics[-1]
    if last.get("error") in TRANSPORT_ERROR_NAMES:
        return True
    status = last.get("http_status")
    if isinstance(status, int) and status >= 500:
        return True
    if last.get("timeout_phase") == "endpoint_wait":
        return True
    if last.get("failure_stage") in {
            "transport_or_preflight", "endpoint_wait"}:
        return True
    # InferenceUnavailable with a received response is the empty /
    # malformed-body path: the model answered, so it counts.
    return not last.get("http_response_received")


def transport_backoff_seconds(streak):
    """Bounded retry delay after `streak` transport failures."""
    streak = max(1, int(streak or 1))
    return min(120, 15 * (2 ** min(streak - 1, 3)))


def store_version(store):
    """Exact store-write version, or None when unavailable.

    Every Store.put/delete appends one work_ledger row in the same
    transaction, so the ledger's max sequence changes if and only
    if a store write landed.  That makes it an exact invalidation
    stamp for store-derived recomputations: unchanged sequence
    means the recomputation would read identical inputs.
    """
    db = getattr(store, "db", None)
    if db is None:
        return None
    try:
        row = db.execute(
            "SELECT COALESCE(MAX(sequence),0) FROM work_ledger"
        ).fetchone()
    except Exception:
        return None
    return row[0] if row else None


class AuthorityMemo:
    """Memoize a boolean authority check by store version.

    The check itself is unchanged and still runs whenever the
    store version moved (any write anywhere) or the memo is older
    than `max_age_seconds` (bounding non-store inputs such as
    in-memory settings).  Only a success is cached; a failure is
    rechecked on the next call so a restored authority is seen
    immediately.  This removes the per-reasoning-delta and
    per-backend-preflight recomputations without weakening what
    is checked: a revocation is a store write, which moves the
    version and forces the full check before the next send.
    """

    def __init__(self, check, version, *, max_age_seconds=30.0,
                 clock=time.monotonic):
        self._check = check
        self._version = version
        self._max_age = max_age_seconds
        self._clock = clock
        self._cached_version = None
        self._cached_at = None
        self.calls = 0
        self.cache_hits = 0

    def __call__(self):
        version = self._version()
        now = self._clock()
        if (version is not None
                and version == self._cached_version
                and self._cached_at is not None
                and now - self._cached_at < self._max_age):
            self.cache_hits += 1
            return True
        self.calls += 1
        result = bool(self._check())
        if result and version is not None:
            # Re-read the version: the check may itself write
            # (receipts), and caching the pre-check version would
            # only cause one extra recomputation, never a stale
            # pass -- but caching the post-check version is exact
            # for the state the check just verified.
            self._cached_version = self._version()
            self._cached_at = now
        else:
            self._cached_version = None
            self._cached_at = None
        return result


# Actions that are always safe exits; the pre-gate never removes
# them, so a gated turn can always wait/defer/finish/switch.
_PREGATE_EXEMPT = frozenset({"wait", "finish", "switch", "defer"})


def pregate(row, menu):
    """Mechanical no-progress pre-gate for one reason turn.

    Returns (menu, note): when the last journal entry is a
    no_progress return for action A (equivalent preparation,
    already covered, duplicate notice, repeated intent, ...),
    A leaves this turn's menu only.  The post-inference gates are
    untouched and A returns next turn; what is saved is the
    inference that would repeat A unchanged and be returned
    again (~20 no_progress/hour measured).  A different action,
    or A after doing something else, remains EVA's choice.
    """
    journal = row.get("journal") or []
    if not journal or not isinstance(journal[-1], dict):
        return list(menu), None
    last = journal[-1]
    if last.get("kind") != "no_progress":
        return list(menu), None
    action = last.get("action")
    if (not isinstance(action, str) or action not in menu
            or action in _PREGATE_EXEMPT):
        return list(menu), None
    remaining = [name for name in menu if name != action]
    if not remaining:
        return list(menu), None
    note = {
        "action": action,
        "status": last.get("status"),
        "detail": str(last.get("detail") or "")[:240],
        "rule": ("前回この行動は進展なしで返されたため、今回は"
                 "選択肢から外れている。別の行動を選ぶか、"
                 "根拠・条件を変えて次回に改めて選ぶこと。"),
    }
    return remaining, note


# Generation gate: while the deferred backlog or the ready queue
# is this large, new daily-research / public_intent inflow only
# replaces every drained slot.  Admission already caps ready at
# ~12 plus the boundary lane and parallel lanes, so ready>=16 or
# deferred>=24 (twice the ready cap) is stagnation, not load.
GENERATION_GATE_DEFERRED = 24
GENERATION_GATE_READY = 16


def generation_gated(deferred, ready):
    """True when inflow generation should pause to let it drain."""
    try:
        deferred = int(deferred or 0)
    except (TypeError, ValueError):
        deferred = 0
    try:
        ready = int(ready or 0)
    except (TypeError, ValueError):
        ready = 0
    return (deferred >= GENERATION_GATE_DEFERRED
            or ready >= GENERATION_GATE_READY)
