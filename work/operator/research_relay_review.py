"""Reconcile private request transcripts with a terminal Founder receipt.

This function operates after the Founder has stopped. It does not collect the
transcript, infer completeness from provided digests, expose material to the
relay client, or certify unused reservations. Both the transcript and overlap
policy must come from independent custody.
"""
from continuation_lamq import MAX_REQUEST, UTILITY_FRAMES
from continuation_limits import MAX_SECONDS, frames
from research_wire_trace import MAX_CUSTODY_BYTES, RelayTrace

_ENDPOINTS = {"/v1/chat/completions", *UTILITY_FRAMES.values()}


def review(requests, *, expected, maximum, still_stopped, review_visible):
    """Replay exact records first; compare visible input only after a match."""
    error = "preview_founder_protected_wire_review_unproved"
    def check():
        if still_stopped() is not True:
            raise PermissionError(error)
    def prove():
        if (type(expected) is not dict or set(expected) != {"count","relay_sha256","terminal"}
                or expected["terminal"] != "founder_evidence_ready"
                or type(requests) is not tuple or type(maximum) is not int or not 1 <= maximum <= frames(MAX_SECONDS)
                or type(expected["count"]) is not int or len(requests) != expected["count"]
                or not 1 <= len(requests) <= maximum):
            return None
        fixed = dict(expected)
        check()
        trace = RelayTrace(maximum=maximum)
        remaining = MAX_CUSTODY_BYTES
        for row in requests:
            if type(row) is not tuple or len(row) != 4:
                return None
            method, path, body, outcome = row
            if any(type(v) is not str for v in (method,path,outcome)) or not ((method == "GET" and path == "/v1/models" and body is None)
                    or (method == "POST" and path in _ENDPOINTS
                        and type(body) is bytes and 1 <= len(body) <= MAX_REQUEST)):
                return None
            remaining -= len(body or b"") + 256
            if remaining < 0:
                return None
            trace.opened(method, path, body)
            trace.ended(outcome)
        trace.terminal(fixed["terminal"])
        if trace.receipt() != fixed or not trace.completed_chat():
            return None
        for method, path, body, outcome in requests:
            check()
            if outcome != "not_forwarded" and review_visible(method, path, body) is not True:
                return None
        check()
        return fixed["relay_sha256"] if expected == fixed else None
    try:
        confirmed = prove()
    except Exception:
        confirmed = None
    if confirmed is None:
        raise PermissionError(error)
    return confirmed
