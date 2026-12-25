"""Composite-task steering and inference-contention reduction.

Composite candidates were presented but EVA kept proposing
single-skill tasks (13 returned).  The guide now makes proposing a
composite task the default next action (single/other needs a
one-sentence reason; still not a command).  Inference interruptions
came from lanes contending: the primary lane could step a session an
extra lane was already running, the split deadline expired while
queued behind other lanes, and endpoint queue wait ate the
generation allowance.
"""
import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import learning_parallel as lp
from eva.intelligence.backends import InferenceRequest
from eva.intelligence.router import Router


def test_composite_guide_makes_composite_the_default():
    guide = lf.composite_guide([{"skills": ["a", "b"]}])
    assert "既定の次行動は" in guide
    assert "prepare_learning" in guide
    assert "複合課題を提案" in guide
    # Choosing single needs a written reason; without one it is not
    # accepted, with one it passes.
    assert "single_reason" in guide
    assert "理由が書かれていない単体提案は受理されない" in guide
    assert "理由を書けば単体も通る" in guide
    # Steering, not forcing: EVA still decides, daily thinking stays.
    assert "命令ではなく既定" in guide
    assert "何を学ぶかは自分で決める" in guide
    assert "日常の思考や対話を止めるものではない" in guide
    assert lf.composite_guide([]) == ""


def test_split_deadline_grows_with_queued_lanes_bounded():
    assert lp.split_deadline_seconds(0) == 240
    assert lp.split_deadline_seconds(1) == 480
    assert lp.split_deadline_seconds(2) == 720
    assert lp.split_deadline_seconds(9) == 720
    assert lp.split_deadline_seconds(None) == 240


def test_primary_dispatch_blocked_for_lane_running_session():
    lane_rows = {"cognition_session:2": ("row-1", ("ds", "texts", "text"))}
    assert lp.primary_dispatch_blocked("row-1", lane_rows)
    assert not lp.primary_dispatch_blocked("row-2", lane_rows)
    assert not lp.primary_dispatch_blocked("row-1", {})
    assert not lp.primary_dispatch_blocked(None, lane_rows)


class _FakeStore:
    def get(self, *_args):
        return {}

    def put(self, *_args):
        pass


def _router(invoke, timeout=1):
    backend = SimpleNamespace(
        generation_timeout=timeout, generation_tokens=6144,
        kind="compatible", base="http://127.0.0.1:8000/v1",
        reasoning_effort="")
    model = {"backend_id": "local", "model_id": "qwen",
             "local": True, "backend_kind": "compatible",
             "capabilities": {}, "context_length": 8192,
             "display_name": "qwen"}
    router = Router.__new__(Router)
    router.store = _FakeStore()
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
    router.ranked = lambda request: [("k1", model)]
    router._policy = lambda request: (None, None, None, False)
    router._generation_window = lambda request, configured: (
        budget, 0, "AUTO", 6144)
    router._invoke = invoke
    return router


def test_endpoint_wait_does_not_eat_generation_allowance():
    # Allowance is 1s.  Another lane holds the endpoint for 0.6s and
    # generation then takes 0.6s: total 1.2s.  Counting the queue
    # wait against the allowance would time this out mid-generation.
    async def invoke(backend, model, dispatched, attempt):
        await asyncio.sleep(0.6)
        return {"ok": True}

    async def run():
        router = _router(invoke)
        lock = router.busy_endpoints.setdefault(
            ("http", 8000), asyncio.Lock())
        await lock.acquire()

        async def release():
            await asyncio.sleep(0.6)
            lock.release()

        asyncio.create_task(release())
        request = InferenceRequest(
            "think", [{"role": "user", "content": "x"}],
            token_budget=1000, timeout=1, priority=14, local_only=True,
            resource_ceiling=(8192, 6144, 1), diagnostics=[])
        output, _key = await router._generate(request)
        assert output == {"ok": True}
        assert request.diagnostics[0]["endpoint_wait_ms"] >= 500
        assert not lock.locked()

    asyncio.run(run())
