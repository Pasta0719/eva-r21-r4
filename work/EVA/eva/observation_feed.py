"""Opt-in, bounded in-process observation. Never runs inference or writes the store.

Provider reasoning deltas are untrusted plain text, held only in process memory,
and recorded only while an observation window is open.
"""
from __future__ import annotations

from collections import deque
from threading import Lock

from .kernel import now

_feeds = {}
_registry_lock = Lock()

# No raw prompt, keys, URL, response or exception payload may enter this channel.
_fields = frozenset({
    "request_id", "task", "task_type", "model", "backend", "stage", "status",
    "reason", "elapsed_s", "wait_s", "prompt_tokens", "completion_tokens",
    "endpoint_wait_ms", "http_status", "timeout_phase", "adjustment", "requested_tokens", "schema_rule", "schema_depth", "effective_completion_tokens", "finish_reason", "score", "baseline_score", "selected",
    "configured_tokens","resource_tokens","max_tokens","wire_max_tokens","packing_requested_tokens","completion_floor_tokens","failure_stage","budget_adjustment_reasons",
    "alternative_id", "scope", "utility", "activation_allowed",
    "queue_depth", "queue_ms", "ms", "reasoning_chars", "source_id", "review_id", "thread_id", "thought_id", "event_id", "token_budget",
})


def attach(path):
    key = str(path)
    with _registry_lock:
        feed = _feeds.get(key)
        if feed is None:
            feed = Feed()
            _feeds[key] = feed
        return feed


def detach(path, feed):
    with _registry_lock:
        if _feeds.get(str(path)) is feed:
            del _feeds[str(path)]
            feed.close()


def watching(store):
    return str(getattr(store, "path", "")) in _feeds


def publish(store, kind, **data):
    feed = _feeds.get(str(getattr(store, "path", "")))
    if feed is not None:
        revision = None
        if kind == "inference_queued":
            try:
                from .perception.gui_authority import gui_memory_revision
                revision = gui_memory_revision(store)
            except Exception:
                # Observing a request is optional; no proof means no raw stream.
                pass
        feed.publish(kind, data, revision=revision)


def retire(store, request_id):
    """Close raw observation on scheduler completion, not per-provider attempt."""
    if (feed := _feeds.get(str(getattr(store, "path", "")))) is not None:
        feed.retire(request_id)


class Feed:
    def __init__(self):
        self._lock = Lock()
        self._seq = 0
        self._records = deque(maxlen=512)
        self._request_scope = {}
        self._unobserved_reported = set()
        self._closed = False

    def publish(self, kind, data, *, revision=None):
        values = {}
        for k, v in data.items():
            if k in _fields and (v is None or type(v) in {str, int, float, bool} or
                                 k=="budget_adjustment_reasons" and isinstance(v,list)):
                values[k] = v[:250] if isinstance(v, str) else v
        request = data.get("request_id")
        # Telemetry may abbreviate display values; raw stream binding must
        # never use a shortened or otherwise ambiguous request identity.
        request = request if isinstance(request, str) and 0 < len(request) <= 250 else None
        # Only the transport may submit actual provider-exposed SSE text.
        if kind == "reasoning_delta":
            piece = data.get("text")
            if not isinstance(piece, str) or not piece or request is None:
                return
            values["text"] = piece[:2048]
            if len(piece) > 2048:
                values["omitted_chars"] = len(piece) - 2048
        with self._lock:
            if self._closed:
                return
            if request and kind == "inference_queued":
                # Only the original scheduler offer in this attached feed
                # may bind. Starts include retries and may have been queued
                # before reattachment or evicted by the bounded registry.
                self._request_scope.setdefault(request, revision)
                if len(self._request_scope) > 512:
                    self._request_scope.pop(next(iter(self._request_scope)))
            if kind == "reasoning_delta":
                scope = self._request_scope.get(request)
                if scope is None:
                    # No original witness: do not buffer the body, but do
                    # record (once per request) that reasoning existed
                    # before observation started, so "not observed" is
                    # distinguishable from "the model exposed nothing".
                    if request not in self._unobserved_reported:
                        self._unobserved_reported.add(request)
                        if len(self._unobserved_reported) > 512:
                            self._unobserved_reported.pop(
                                next(iter(self._unobserved_reported)))
                        self._seq += 1
                        self._records.append((self._seq, now(),
                            "reasoning_unobserved",
                            {"request_id": request,
                             "reason": "queued_before_observation"}))
                    return
                values["memory_revision"] = scope
            self._seq += 1
            self._records.append((self._seq, now(), str(kind)[:64], values))

    def retire(self, request_id):
        with self._lock:
            self._request_scope.pop(request_id, None)
            self._unobserved_reported.discard(request_id)

    def close(self):
        with self._lock:
            self._closed = True
            self._request_scope.clear()
            self._records = deque((r for r in self._records if r[2] != "reasoning_delta"), maxlen=512)

    def read(self, since=0):
        """Return retained records, latest cursor and number lost to buffer limits."""
        with self._lock:
            first = self._records[0][0] if self._records else 1
            return (tuple(record for record in self._records if record[0] > since),
                    self._seq, max(0, first - since - 1))
