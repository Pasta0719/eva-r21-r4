import asyncio
from datetime import UTC, datetime, timedelta

from eva.app import EVA
from eva.cognition.budget import SemanticBudget, plan
from eva.kernel import CognitiveEvent


def test_budget_stops_weak_background_model_from_starving_next_observation(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            asked = []
            was_cancelled = []
            async def slow(event, roles, _skills, **_):
                asked.append((event["id"],roles))
                try:
                    await asyncio.sleep(2)
                except asyncio.CancelledError:
                    was_cancelled.append(event["id"])
                    raise
            def small_budget(kind, available, backlog, pressure):
                chosen=plan(kind,available,backlog,pressure)
                return SemanticBudget(chosen.roles, .03)
            monkeypatch.setattr("eva.app.plan_semantics",small_budget)
            monkeypatch.setattr(app.deliberation,"generate",slow)
            now=datetime.now(UTC)
            old = CognitiveEvent("audit","dialogue",{"text":"古い確認事項"}, timestamp=(now-timedelta(minutes=8)).isoformat())
            shared = CognitiveEvent("audit","research_result",{"text":"到着した知識"},timestamp=now.isoformat())
            app.store.emit(old);app.store.emit(shared)
            await asyncio.wait_for(app._process_events(),.5)
            assert asked[0][0]==old.id  # aged work outranks a newer, higher base-priority item.
            assert set(was_cancelled)=={old.id,shared.id}
            for target in (old,shared):
                result=app.store.get("events",target.id)
                assert result["status"]=="processed"
                assert result["semantic_status"]=="deadline_static_fallback"
                assert "semantic_model" not in result
                assert 1<=len(result["semantic_role_budget"])<=2
        finally:
            await app.close()
    asyncio.run(run())


def test_role_budget_keeps_urgent_criticism_under_load():
    selection=plan("research_result", ["Association","Curiosity","Criticism","Planning"],17,.9)
    assert selection.roles==("Criticism",)
    assert selection.seconds==14


def test_configured_local_deadline_is_used_without_relaxing_default(tmp_path, monkeypatch):
    from types import SimpleNamespace
    async def run():
        app = EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            monkeypatch.setattr("eva.app.plan_semantics",lambda *_:SemanticBudget(("Association",),.03))
            monkeypatch.setattr(app.router,"ranked",lambda req:[("pin",{"backend_id":"fixture"})])
            app.registry.backends["fixture"] = SimpleNamespace(generation_timeout=120)
            async def slow(*args,**kwargs):
                await asyncio.sleep(.07)
                return None,[]
            monkeypatch.setattr(app.deliberation,"generate",slow)
            event = CognitiveEvent("audit","observation",{"text":"設定済みモデルの待機時間を計測"})
            app.store.emit(event)
            await asyncio.wait_for(app._process_events(),.7)
            row = app.store.get("events",event.id)
            assert row["semantic_deadline_s"] >= 120
            assert row["semantic_status"] == "unavailable"
        finally:
            app.registry.backends.pop("fixture",None)
            await app.close()
    asyncio.run(run())
