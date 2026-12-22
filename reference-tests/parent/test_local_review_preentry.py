"""Bounded ordinary scheduler controls; record the evaluator-entry call."""
import asyncio
from dataclasses import replace
import pytest
from test_method_inheritance import gates
from test_recipe_teacher_dispatch import lab_app
from eva.learning import meta

KEYS = ("policy:cognition_edge", "policy:method_search", "policy:recipe_use")


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("change", ("pause", "foreground", "storage", "pressure", "replaced"))
def test_queued_explicit_review_rechecks_before_sandbox_entry(tmp_path, monkeypatch, key, change):
    async def run():
        app = lab_app(tmp_path)
        resources = {"storage": True, "pressure": .1}
        monkeypatch.setattr(app.resources, "storage_available", lambda: resources["storage"])
        monkeypatch.setattr(app.resources, "pressure", lambda: resources["pressure"])
        monkeypatch.setattr(meta, "proposal", lambda _: None)
        old = gates(key)
        new = replace(old, description=old.description+" revised")
        app.evolution.register_task(old)
        calls = []
        async def evaluator(task, **_):
            calls.append(task.description)
            return {"status":"rejected"}
        monkeypatch.setattr(app.evolution, "improve", evaluator)
        try:
            genome = app.store.genome()
            async with app.worker_lock:
                await app.tick(wait=False)
                assert "local_method_review" in app.workers
                if change=="pause":
                    app.configure(background_reasoning=False)
                elif change=="foreground":
                    app.chat_pending.add("queued-user-turn")
                elif change=="storage":
                    resources["storage"]=False
                elif change=="pressure":
                    resources["pressure"]=.99
                elif change=="replaced":
                    app.evolution.register_task(new)
            await asyncio.gather(*tuple(app.workers.values()))
            assert calls==[]
            assert app.store.genome()==genome
            assert not app.store.get("operational", "learned:"+key)
            if change=="pause":
                app.configure(background_reasoning=True)
            elif change=="foreground":
                app.chat_pending.discard("queued-user-turn")
            elif change=="storage":
                resources["storage"]=True
            elif change=="pressure":
                resources["pressure"]=.1
            await app.tick(wait=True)
            assert calls==[(new if change=="replaced" else old).description]
        finally:
            await app.close()
    asyncio.run(run())
