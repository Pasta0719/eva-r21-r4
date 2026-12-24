"""One inference request gets one total time allowance.

Real machine 2026-12-24: cognition inference ran past 113 seconds
with two ConnectionResetError (WinError 10054) records minutes
apart.  The per-candidate allowance reset for every option, so a
reset connection bought a fresh 240 seconds on the next candidate.
The allowance now spans the whole request, and a reset connection
to the local endpoint retries the same endpoint once inside it.
"""
import asyncio
from types import SimpleNamespace

import httpx

from eva.intelligence.backends import InferenceRequest
from eva.intelligence.router import Router


class FakeStore:
    def get(self, *_args):
        return {}

    def put(self, *_args):
        pass


def make_router(invoke):
    backend = SimpleNamespace(
        generation_timeout=240, generation_tokens=6144,
        kind="compatible", base="http://127.0.0.1:8000/v1",
        reasoning_effort="")
    model = {"backend_id": "local", "model_id": "qwen",
             "local": True, "backend_kind": "compatible",
             "capabilities": {}, "context_length": 8192,
             "display_name": "qwen"}
    router = Router.__new__(Router)
    router.store = FakeStore()
    router.registry = SimpleNamespace(
        backends={"local": backend}, report_local_recovery=False)
    budget = SimpleNamespace(token_budget=6144, inference_workers=2)
    router.resources = SimpleNamespace(
        budget=lambda: budget, configured_budget=lambda: budget,
        control=lambda: {"reasons": []}, memory_limited=lambda: False,
        mode="AUTO")
    router.jobs, router.running_requests = {}, {}
    router.preempted, router.enqueued = set(), {}
    router.observer_active, router.protected = {}, {}
    router.busy_endpoints = {}
    router.closing = False
    router.foreground_endpoint_priority = False
    router.ranked = lambda request: [("k1", model), ("k2", model)]
    router._policy = lambda request: (None, None, None, False)
    router._generation_window = lambda request, configured: (
        budget, 0, "AUTO", 6144)
    router._invoke = invoke
    return router


def request():
    return InferenceRequest(
        "think", [{"role": "user", "content": "x"}],
        token_budget=1000, timeout=240, priority=14, local_only=True,
        resource_ceiling=(8192, 6144, 240), diagnostics=[])


def test_reset_connection_retries_same_endpoint_once():
    calls = []

    async def invoke(backend, model, dispatched, attempt):
        calls.append(attempt["retry_index"])
        if len(calls) == 1:
            raise httpx.ReadError("connection reset")
        return {"ok": True}

    router = make_router(invoke)
    output, _key = asyncio.run(router._generate(request()))
    assert output == {"ok": True}
    assert calls == [0, 1]


def test_total_allowance_is_not_reset_per_candidate(monkeypatch):
    import eva.intelligence.router as router_module

    clock = [1000.0]
    monkeypatch.setattr(router_module, "monotonic", lambda: clock[0])
    allowances = []

    async def invoke(backend, model, dispatched, attempt):
        allowances.append(attempt["timeout_s"])
        clock[0] += 200  # each candidate burns most of the allowance
        raise httpx.ReadError("connection reset")

    router = make_router(invoke)
    try:
        asyncio.run(router._generate(request()))
    except Exception:
        pass
    # First candidate gets the full 240; the retry and any later
    # candidate only get what remains of the same allowance.
    assert allowances[0] == 240
    assert all(value <= 40 for value in allowances[1:])
