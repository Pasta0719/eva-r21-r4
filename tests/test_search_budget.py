"""Wider lookup budget and dialogue-first inference.

2026-12-25 real machine: the official page reached the candidate
list but its display timed out unread inside the 30s lookup
budget (engines 12/8/8s, candidate display 7s), and answer
synthesis stopped contending with running learning inference.
The budget is now bounded-but-wider (120s whole, 40/28/28 per
engine, 25s candidate display; widened again 2026-12-25 after
nine or more candidates timed out unread at 60/20/14/14/12),
pages already read survive a
budget timeout, and dialogue inference preempts every running
background learning inference (requeued, not lost) while new
background inference does not start until dialogue finishes.
"""
import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import dialogue_web as lookup
from eva.intelligence.backends import InferenceRequest, InferenceUnavailable
from eva.intelligence.router import Router
from eva.research import edge_search


def test_budgets_wider_but_bounded():
    assert lookup.LOOKUP_BUDGET_SECONDS == 120
    assert edge_search.ENGINE_BUDGET_SECONDS == {
        "brave": 40.0, "mojeek": 28.0, "bing": 28.0}
    # All three engines fit inside the whole-lookup budget with
    # room for the guarded fallback.
    assert sum(edge_search.ENGINE_BUDGET_SECONDS.values()) \
        < lookup.LOOKUP_BUDGET_SECONDS
    assert edge_search.CANDIDATE_GOTO_SECONDS == 25.0
    # One slow candidate can use its full display allowance
    # inside every engine's budget.
    assert all(budget > edge_search.CANDIDATE_GOTO_SECONDS
               for budget in
               edge_search.ENGINE_BUDGET_SECONDS.values())


def test_pages_read_survive_budget_timeout(monkeypatch):
    async def run():
        calls = []

        async def discover(frontend, terms, allowed, **_kwargs):
            calls.append(terms)
            if len(calls) == 1:
                # Relevant page without the asked-for hours: kept
                # as material while the next variant searches.
                return [("https://example.jp/shop", "くら寿司 店舗",
                         "くら寿司の店舗案内です。" * 10)]
            await asyncio.sleep(10)
            return []

        monkeypatch.setattr(lookup.browser_web, "discover", discover)
        monkeypatch.setattr(lookup, "LOOKUP_BUDGET_SECONDS", 0.3)

        class Trace:
            def stage(self, *args, **kwargs):
                pass

        class RouterStub:
            async def generate(self, request):
                raise InferenceUnavailable("busy")

        app = SimpleNamespace(
            daily=SimpleNamespace(web_frontend="https://wiby.me/"),
            scratch=None, router=RouterStub())
        answer, route = await lookup._web(
            app, "くら寿司の営業時間を調べて教えて",
            "くら寿司 営業時間", "turn", Trace(),
            lambda: True, {}, explicit=True)
        # Not discarded as unavailable: the read page is shown.
        assert route == "public_lookup_sources"
        assert "くら寿司" in answer

    asyncio.run(run())


class _FakeStore:
    def get(self, *_args):
        # Dialogue and learning share the one local model route,
        # as in daily mode B.
        return {"routes": {"chat": "glimmer", "think": "glimmer"}}

    def put(self, *_args):
        pass


def _router(workers=2):
    budget = SimpleNamespace(token_budget=6144,
                             inference_workers=workers)
    router = Router(_FakeStore(),
                    SimpleNamespace(backends={}),
                    SimpleNamespace(budget=lambda: budget))
    router.foreground_endpoint_priority = True
    return router


def _request(request_id, priority):
    return InferenceRequest(
        "chat" if priority <= 2 else "think",
        [{"role": "user", "content": "x"}],
        request_id=request_id, priority=priority, local_only=True,
        token_budget=100, timeout=30, diagnostics=[])


def test_dialogue_preempts_all_background_and_they_resume():
    async def run():
        router = _router(workers=2)
        order = []
        attempts = {}

        async def background(request):
            attempts[request.request_id] = \
                attempts.get(request.request_id, 0) + 1
            order.append((request.request_id,
                          attempts[request.request_id]))
            if request.request_id == "learn-1" \
                    and attempts[request.request_id] == 1:
                await asyncio.sleep(10)
            return request.request_id

        async def dialogue(request):
            order.append((request.request_id, 1))
            return request.request_id

        bg1 = asyncio.create_task(router._submit(
            _request("learn-1", 14), background))
        bg2 = asyncio.create_task(router._submit(
            _request("learn-2", 14), background))
        await asyncio.sleep(0.2)
        # One learning inference runs; the other waits in queue.
        assert len(router.jobs) == 1
        answer = await asyncio.wait_for(router._submit(
            _request("dialogue", 0), dialogue), timeout=5)
        assert answer == "dialogue"
        # The running learning inference was stopped and later
        # resumed, the queued one waited; neither was lost.
        assert await asyncio.wait_for(bg1, timeout=5) == "learn-1"
        assert await asyncio.wait_for(bg2, timeout=5) == "learn-2"
        assert attempts == {"learn-1": 2, "learn-2": 1}
        # Dialogue ran before either resumed learning inference.
        dialogue_at = order.index(("dialogue", 1))
        assert dialogue_at < order.index(("learn-1", 2))
        assert dialogue_at < order.index(("learn-2", 1))
        await router.close()

    asyncio.run(run())


def test_background_does_not_start_while_dialogue_running():
    async def run():
        router = _router(workers=2)
        order = []

        async def dialogue(request):
            order.append("dialogue-start")
            await asyncio.sleep(0.4)
            order.append("dialogue-end")
            return "dialogue"

        async def background(request):
            order.append("learn-start")
            return "learn"

        talk = asyncio.create_task(router._submit(
            _request("dialogue", 0), dialogue))
        await asyncio.sleep(0.1)
        learn = asyncio.create_task(router._submit(
            _request("learn-1", 14), background))
        assert await asyncio.wait_for(talk, timeout=5) == "dialogue"
        assert await asyncio.wait_for(learn, timeout=5) == "learn"
        assert order == ["dialogue-start", "dialogue-end",
                         "learn-start"]
        await router.close()

    asyncio.run(run())
