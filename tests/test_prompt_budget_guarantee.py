"""Prompt-budget construction guarantees (2026-12-27 real machine).

prompt_budget_exceeded paused learning sessions for days although the
model context was 32768: the session ceiling depended on packet
contents (memories>=2 -> 16384, otherwise 8192), the split thresholds
hardcoded 8192, and the 1600 completion floor was treated as a
physical limit, so protected input exceeding 8192-1600 by a few dozen
tokens was refused before HTTP and the session paused.

These tests pin the construction that makes that shape impossible:
the ceiling comes from the route's real context, and a request whose
protected input fits with at least MIN_COMPLETION_TOKENS of
generation room is always sent.
"""
import pytest

from eva.cognition import session
from eva.intelligence.backends import (
    InferenceBackend, InferenceRequest, PromptBudgetExceeded)
from eva.intelligence.prompt_budget import Packet


SETTINGS = {
    "multi": "B",
    "routes": {"think": "glimmer-key", "research": "glimmer-key"},
    "contexts": {"qwen-key": 8192, "glimmer-key": 32768},
    "context": 32768,
    "fallback": "qwen-key",
}


def test_route_context_comes_from_route_not_packet():
    # Empty packet, one memory, many memories: same ceiling.
    for packet in ({}, {"memories": [{}]}, {"memories": [{}, {}, {}]}):
        assert session.route_context(SETTINGS, "reason", packet) == 32768
    # No multi-model settings: legacy ceiling stands.
    assert session.route_context({}, "reason", {}) == 8192
    assert session.route_context(None, "reason", {}) == 8192
    # Broken context values fall back instead of planning unbounded.
    broken = {**SETTINGS, "contexts": {"glimmer-key": "big"},
              "context": None}
    assert session.route_context(broken, "reason", {}) == 8192


def _backend():
    return InferenceBackend("compatible", "http://127.0.0.1:18082/v1",
                            schema_format="prompt")


def _request(chars, *, context=8192, floor=1600, budget=6144):
    # Japanese text: token_estimate counts ~1 token per character.
    return InferenceRequest(
        "think",
        [{"role": "system", "content": "あ" * chars},
         {"role": "user", "content": "{}"}],
        token_budget=budget, context_length=context,
        adaptive_budget=True, diagnostics=[{}],
        packet=Packet((), completion_floor=floor))


def test_preferred_floor_never_refuses_fitting_input():
    # Protected input ~6625 estimate: over 8192-1600 by a few dozen,
    # exactly the real-machine shape.  It must be sent with the
    # generation room that remains, not refused.
    backend = _backend()
    req = _request(6400)
    path, body = backend._payload("m", req, False, False)
    assert body["max_tokens"] >= 256
    assert body["max_tokens"] < 1600
    record = req.diagnostics[-1]
    assert "completion_floor_relaxed_to_fit" in record["fit_reasons"]
    assert record["input_estimate"] + body["max_tokens"] <= 8192


def test_input_that_cannot_fit_even_at_minimum_is_refused():
    backend = _backend()
    req = _request(8200)
    with pytest.raises(PromptBudgetExceeded):
        backend._payload("m", req, False, False)


def test_roomy_context_keeps_preferred_floor():
    backend = _backend()
    req = _request(6300, context=32768)
    path, body = backend._payload("m", req, False, False)
    assert body["max_tokens"] >= 1600
    record = req.diagnostics[-1]
    assert "completion_floor_relaxed_to_fit" not in record["fit_reasons"]
