"""Exercise real queue/SQLite/backend packing; no physical GPU or inference service."""
import asyncio
import json
import httpx
import pytest

from eva.intelligence.backends import InferenceRequest
from test_prompt_budget import MODEL, result
from test_resource_recovery import sample, setup


def ask():
    return InferenceRequest("chat", [{"role":"user","content":"private control text"}],
        local_only=True, priority=0, token_budget=6144, model_preference=MODEL, diagnostics=[])


async def endpoint_waiting(app, req):
    async with asyncio.timeout(3):
        while app.router.observer_active.get(req.request_id, {}).get("stage") != "endpoint_wait":
            await asyncio.sleep(.001)


@pytest.mark.parametrize("reason,wire_cap", [("vram",2048),("mode",448),("backend_cap",704),("unchanged",6144)])
def test_queued_calls_use_current_ceiling_without_changing_inflight_or_pin(tmp_path,reason,wire_cap):
    async def run():
        entered, proceed = asyncio.Event(), asyncio.Event()
        traffic=[]
        async def handler(req):
            traffic.append(json.loads(req.content))
            if len(traffic)==1:
                entered.set()
                await proceed.wait()
            return result("確認",40,9)
        app, backend=await setup(tmp_path,handler)
        before=app.store.self_state()
        routes=app.store.get("operational","inference")
        perm=app.store.rows("permissions")
        jobs=[]
        try:
            first, second=ask(),ask()
            jobs.append(asyncio.create_task(app.router.generate(first)))
            await asyncio.wait_for(entered.wait(),3)
            jobs.append(asyncio.create_task(app.router.generate(second)))
            await endpoint_waiting(app,second)
            if reason=="vram":
                sample(app,free=.10)
                assert sample(app,free=.10)["background_blocked"]
            elif reason=="mode":
                app.resources.configure("LOW")
            elif reason=="backend_cap":
                backend.generation_tokens=wire_cap
            proceed.set()
            assert await asyncio.wait_for(asyncio.gather(*jobs),4)==[("確認","q")]*2
            assert [t["max_tokens"] for t in traffic]==[6144,wire_cap]
            meta=second.diagnostics[-1]
            assert meta["resource_effective_ceiling"]==meta["wire_max_tokens"]==wire_cap
            assert meta["requested_tokens"]==6144
            if reason=="backend_cap":
                assert meta["configured_tokens"]==wire_cap and meta["resource_tokens"]==6144
                backend.generation_tokens=6144
            else:
                assert meta["resource_tokens"]==wire_cap
            if reason!="unchanged":
                assert meta["planned_before_dispatch_tokens"]==6144
                assert "resource_recheck" in meta["budget_adjustment_reasons"]
            else:
                assert "resource_recheck" not in meta["budget_adjustment_reasons"]
            if reason=="vram":
                assert "gpu_memory_headroom_low" in meta["resource_reasons"]
                assert sample(app,free=.9)["background_blocked"]
                assert not sample(app,free=.9)["background_blocked"]
            if reason=="mode":
                assert meta["resource_mode"]=="LOW"
                app.resources.configure("CUSTOM")
            assert await app.router.generate(ask())==("確認","q")
            assert traffic[-1]["max_tokens"]==6144
            assert {t["model"] for t in traffic}=={MODEL}
            assert app.store.identity()==before["identity"] and app.store.genome()==before["genome"]
            assert app.store.get("operational","inference")==routes and app.store.rows("permissions")==perm
        finally:
            proceed.set()
            if jobs:
                await asyncio.gather(*jobs,return_exceptions=True)
            await app.close()
            await backend.close()
    asyncio.run(run())


def test_503_retry_obeys_new_memory_guard_and_retains_redacted_failure_on_reopen(tmp_path):
    async def run():
        traffic=[]
        async def handler(req):
            traffic.append(json.loads(req.content))
            if len(traffic)==1:
                assert sample(app,ram=.20)["background_blocked"]
                return httpx.Response(503,json={"error":"never log this body"})
            return result("確認",36,9)
        app, backend=await setup(tmp_path,handler)
        try:
            r=ask()
            assert await app.router.generate(r)==("確認","q")
            assert [t["max_tokens"] for t in traffic]==[6144,2048]
            assert [j["status"] for j in r.diagnostics]==["failed","decoded"]
            assert r.diagnostics[1]["resource_reasons"]==["host_ram_headroom_low"]
            assert r.diagnostics[1]["wire_max_tokens"]==2048
            assert not app.store.rows("events",source="inference")
            snapshot=app.store.get("operational","inference_budget:chat")
            assert snapshot["retry_index"]==1 and snapshot["status"]=="decoded"
            assert snapshot["previous_attempt"]["http_status"]==503
            assert snapshot["previous_attempt"]["adjustment"]=="retry_same_endpoint_busy"
            assert snapshot["previous_attempt"]["wire_max_tokens"]==6144
            assert all(x not in json.dumps(snapshot) for x in ("never log this body","private control text"))
        finally:
            await app.close()
            await backend.close()
        app,backend=await setup(tmp_path,handler)
        try:
            assert app.store.get("operational","inference_budget:chat")==snapshot
            assert len(traffic)==2
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())


@pytest.mark.parametrize("case",["loosen","deadline","explicit_cap","cancelled"])
def test_admission_boundary_cannot_be_renewed_while_waiting(tmp_path,case):
    from dataclasses import asdict
    from eva.intelligence.backends import InferenceUnavailable
    from eva.resources import Budget

    async def run():
        started,release=asyncio.Event(),asyncio.Event()
        traffic=[]
        async def handler(req):
            traffic.append(json.loads(req.content))
            if len(traffic)==1:
                started.set()
                await release.wait()
            return result("正常",10,3)
        app, backend=await setup(tmp_path,handler)
        jobs=[]
        try:
            if case=="loosen":
                app.resources.configure("CUSTOM",asdict(Budget(token_budget=960)))
            first=ask()
            jobs.append(asyncio.create_task(app.router.generate(first)))
            await asyncio.wait_for(started.wait(),3)
            second=ask()
            second.resource_ceiling=(8192,320 if case=="explicit_cap" else 6144,
                                     .15 if case=="deadline" else 5.)
            jobs.append(asyncio.create_task(app.router.generate(second)))
            await endpoint_waiting(app,second)
            if case=="deadline":
                with pytest.raises(InferenceUnavailable):
                    await asyncio.wait_for(jobs[1],2)
                assert second.diagnostics[-1]["timeout_phase"]=="endpoint_wait"
                assert not second.diagnostics[-1].get("http_request_started")
            elif case=="cancelled":
                jobs[1].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await jobs[1]
            elif case=="loosen":
                app.resources.configure("CUSTOM",asdict(Budget(token_budget=6144)))
            else:
                app.resources.configure("LOW")
            release.set()
            assert await asyncio.wait_for(jobs[0],3)==("正常","q")
            if case in {"deadline","cancelled"}:
                assert len(traffic)==1
            else:
                assert await asyncio.wait_for(jobs[1],3)==("正常","q")
                assert len(traffic)==2
                limit=960 if case=="loosen" else 320
                diag=second.diagnostics[-1]
                assert diag["resource_effective_ceiling"]==traffic[-1]["max_tokens"]==limit
                assert diag["timeout_s"]==5.
                if case=="loosen":
                    assert diag["resource_tokens"]==6144
            assert not app.router.protected
            assert {t["model"] for t in traffic}=={MODEL}
        finally:
            release.set()
            await asyncio.gather(*jobs,return_exceptions=True)
            await app.close()
            await backend.close()
    asyncio.run(run())
