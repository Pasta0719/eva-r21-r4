import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import pytest

from eva.cognition import session
from eva.intelligence.backends import InferenceRequest
from eva.resources import Budget
from test_cognition_session import app_for, assessment, import_file, server
from test_prompt_budget import MODEL


def sample(app, *, free=.9, load=99., ram=20., cpu=12., rss=.4):
    app.resources.telemetry.update(cpu=cpu,ram_total_gib=32,ram_used_gib=32-ram,ram_free_gib=ram,
        eva_rss_gib=rss,gpus=[{"name":"RTX test fixture","total_gib":15.9,"used_gib":15.9-free,
                              "free_gib":free,"load":load}])
    app.resources._sample_capacity()
    return app.resources.control()


async def setup(path,handler):
    app,backend=await app_for(path,handler)
    del app.resources.pressure
    app.resources.configure("CUSTOM",asdict(Budget(token_budget=6144,think_interval=12,observe_interval=24)))
    sample(app)
    return app,backend


def test_high_gpu_runtime_uses_custom_budget_and_continues_after_share(tmp_path):
    async def run():
        wires=[]
        def handler(req):
            body=json.loads(req.content); wires.append(body)
            packet=json.loads(body["messages"][-1]["content"])
            assert body["model"]==MODEL
            if len(wires)==1:
                return server(assessment("share",source=packet["sources"][0]["id"],quote="計測値を記録した",
                    human_message="資料に計測値が記録されています。"))
            return server(assessment("finish",reason="記録を確認した"))
        app,backend=await setup(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"note.txt","計測値を記録した。同じ条件で比較できる。")
            app.configure(initiative=True,background_reasoning=True)
            for _ in range(4):
                await app.tick(wait=True)
            row=session.rows(app.store)[0][1]
            assert row["state"]=="finished"
            assert any(j["kind"]=="human_notice" and j["action"]=="share" for j in row["journal"])
            assert "human_exchange" not in row and not session.dialogue_threads(app.store)
            assert len(wires)==2 and all(512<w["max_tokens"]<=6144 for w in wires)
            diag=next(j["diagnostics"][0] for j in row["journal"] if j["kind"]=="interpretation")
            assert diag["resource_configured_tokens"]==diag["resource_tokens"]==6144
            assert not diag["resource_reasons"]
            ctrl=app.snapshot()["resource_control"]
            assert ctrl["configured"]==ctrl["effective"]
            assert (ctrl["effective"]["token_budget"],ctrl["effective"]["think_interval"],
                    ctrl["effective"]["observe_interval"])==(6144,12,24)
        finally:
            await app.close(); await backend.close()
    asyncio.run(run())


@pytest.mark.parametrize("kind,reason", [("vram","gpu_memory_headroom_low"),("ram","host_ram_headroom_low"),
                                         ("rss","eva_ram_limit_reached")])
def test_actual_memory_pressure_defers_and_restores_same_session(tmp_path,kind,reason):
    async def run():
        packets=[]
        def handler(req):
            body=json.loads(req.content); packets.append(body)
            if len(packets)==1:
                return server(assessment("recall"))
            return server(assessment("finish",reason="照合できた"))
        app,backend=await setup(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"note.txt","before and after: 同じ設定で記録した。")
            app.configure(background_reasoning=True)
            identity=app.store.identity(); dna=app.store.genome()
            await app.tick(wait=True)
            parked=session.rows(app.store)[0][1]
            assert parked["pending"] and parked["stage"]=="recall"
            for _ in range(2):
                ctrl=sample(app,**({"free":.15} if kind=="vram" else {"ram":.3} if kind=="ram" else {"rss":10.5}))
            assert ctrl["background_blocked"] and reason in ctrl["reasons"]
            assert ctrl["configured"]["token_budget"]==6144 and ctrl["effective"]["token_budget"]==2048
            for _ in range(4):
                await app.tick(wait=True)
            assert len(packets)==1 and app.store.get("operational",parked["id"])==parked
            assert reason in app.store.get("operational","activity_dispatch")["resource_reasons"]
            # One low-to-middle VRAM fluctuation and repeated reads aren't recovery.
            if kind=="vram":
                assert sample(app,free=.32)["background_blocked"]
                for _ in range(5):
                    assert app.resources.control()["background_blocked"]
                assert sample(app,free=.9)["background_blocked"]
            if kind=="ram":
                assert sample(app,ram=.65)["background_blocked"]
            assert not sample(app)["background_blocked"]
            for _ in range(4):
                await app.tick(wait=True)
            done=app.store.get("operational",parked["id"])
            assert done["state"]=="finished" and any(j["kind"]=="retrieval" for j in done["journal"])
            assert len(packets)==2 and app.store.identity()==identity and app.store.genome()==dna
            assert [x["state"] for x in app.resources.control()["recent_transitions"]][-2:]==["protected","normal"]
        finally:
            await app.close(); await backend.close()
    asyncio.run(run())


def test_legacy_null_fixed_without_rewriting_notice_or_identity(tmp_path):
    async def run():
        def handler(req):
            return server(assessment("finish",reason="続行を確認した"))
        app,backend=await setup(tmp_path,handler)
        try:
            row=session.new(app,{"table":"test","record":"legacy","content":"old","label":"保存済みの活動",
                                  "experience":"以前の経験","refs":[],"depth":0})
            # Exact persisted shape produced by the pre-update share branch.
            notice={"kind":"human_notice","at":row["at"],"status":"shared","action":"share",
                    "text":"保存済みのお知らせ","event_id":"old-notice"}
            app.store.put("operational",row["id"],{**row,"human_exchange":None,"journal":[notice]})
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            after=app.store.get("operational",row["id"])
            assert after["state"]=="finished"
            assert "human_exchange" not in after and after["journal"][0]==notice
        finally:
            await app.close(); await backend.close()
    asyncio.run(run())


def test_real_traceback_and_bounded_restart_without_losing_evidence(tmp_path,monkeypatch,caplog):
    async def run():
        app,backend=await setup(tmp_path,lambda _: server(assessment("finish",reason="再開後の検討が完了した")))
        try:
            await import_file(app,tmp_path,"note.txt","再開に必要な観測事実が保存されている。")
            app.configure(background_reasoning=True)
            original=session.packet_for
            def fail_once(*args):
                packet=None
                return packet.get("missing")  # actual exception in the worker, not a model utterance
            monkeypatch.setattr(session,"packet_for",fail_once)
            await app.tick(wait=True)
            key,row=session.rows(app.store)[0]
            failure=next(j for j in row["journal"] if j["kind"]=="technical_failure")
            assert failure["traceback"][-1]["function"]=="fail_once" and failure["exception"]=="AttributeError"
            assert "Traceback" in caplog.text and "AttributeError" in caplog.text
            assert "NoneType" not in caplog.text
            assert row["state"]=="ready" and session.waiting_for_recovery(app.store)
            assert not app.store.rows("events",source="recovery")  # doesn't become a new ability gap
            await app.tick(wait=True)
            assert app.store.get("operational",key)==row
            monkeypatch.setattr(session,"packet_for",original)
            old_time=(datetime.now(timezone.utc)-timedelta(seconds=100)).isoformat()
            app.store.put("operational",key,{**row,"runtime_recovery":{**row["runtime_recovery"],"at":old_time}})
            refs=row["refs"]
        finally:
            await app.close(); await backend.close()
        app,backend=await setup(tmp_path,lambda _: server(assessment("finish",reason="再開後の検討が完了した")))
        try:
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            done=app.store.get("operational",key)
            assert done["state"]=="finished" and done["refs"]==refs and not done["runtime_recovery"]
            assert any(j["kind"]=="runtime_recovery" for j in done["journal"])
        finally:
            await app.close(); await backend.close()
    asyncio.run(run())


def test_unknown_utilization_does_not_erase_vram_memory(tmp_path):
    async def run():
        app,backend=await setup(tmp_path,lambda _: server("正常"))
        try:
            # A low-availability sample must not be counted again on GUI refresh.
            first=sample(app,free=.1,load=None)
            assert not first["background_blocked"]
            for _ in range(5): assert not app.resources.control()["background_blocked"]
            assert sample(app,free=.1,load=None)["background_blocked"]
            diagnostics=[]
            await app.router.generate(InferenceRequest("chat",[{"role":"user","content":"状況確認"}],
                    local_only=True,priority=0,token_budget=6144,model_preference=MODEL,diagnostics=diagnostics))
            assert diagnostics[-1]["max_tokens"]<=2048
            assert diagnostics[-1]["model"]==MODEL
            assert "gpu_memory_headroom_low" in diagnostics[-1]["resource_reasons"]
        finally:
            await app.close(); await backend.close()
    asyncio.run(run())


def test_old_artificial_ceiling_has_one_evidence_based_resumption(tmp_path):
    async def run():
        app,backend=await setup(tmp_path,lambda _: server(assessment("finish",reason="旧予算による保留から復帰")))
        try:
            row=session.new(app,{"table":"test","record":"old-cap","content":"old-cap","label":"旧活動",
                                  "experience":"保存済みの経験","refs":[],"depth":0})
            row=session.record(app.store,row,"technical_failure",status="generation_incomplete",
                               diagnostics=[{"resource_tokens":512,"configured_tokens":6144,
                                             "resource_mode":"CUSTOM","max_tokens":512}])
            row=session.stop(app,row,"paused","generation_incomplete")
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            result=app.store.get("operational",row["id"])
            assert result["state"]=="finished" and result["resource_recovery_checked"]
            assert any(e.get("status")=="prior_custom_resource_cap_lifted" for e in result["journal"])
            session.stop(app,result,"paused","generation_incomplete")
            await app.tick(wait=True)
            assert app.store.get("operational",row["id"])["state"]=="paused"
        finally:
            await app.close(); await backend.close()
    asyncio.run(run())


def test_repeated_internal_exception_parks_only_affected_session(tmp_path,monkeypatch):
    async def run():
        app,backend=await setup(tmp_path,lambda _: server(assessment("finish",reason="他の資料の評価を完了")))
        try:
            app.configure(background_reasoning=True)
            broken=session.new(app,{"table":"test","record":"a","content":"a","label":"故障した活動",
                                    "experience":"記録は保存","refs":[],"depth":0})
            original=session.packet_for
            def sometimes_broken(app,row,refs):
                if row["id"]==broken["id"]:
                    raise RuntimeError("test-fault")
                return original(app,row,refs)
            monkeypatch.setattr(session,"packet_for",sometimes_broken)
            old_time=(datetime.now(timezone.utc)-timedelta(seconds=100)).isoformat()
            for count in range(1,4):
                await app.tick(wait=True)
                r=app.store.get("operational",broken["id"])
                assert r["runtime_recovery"]["consecutive"]==count
                if count<3:
                    app.store.put("operational",r["id"],{**r,"runtime_recovery":{**r["runtime_recovery"],"at":old_time}})
            assert r["state"]=="paused" and r["reason"]=="internal_exception_recovery_limit"
            control=session.new(app,{"table":"test","record":"b","content":"b","label":"別の活動",
                                     "experience":"独立した観測","refs":[],"depth":0})
            await app.tick(wait=True)
            assert app.store.get("operational",control["id"])["state"]=="finished"
            assert app.store.get("operational",broken["id"])==r
        finally:
            await app.close(); await backend.close()
    asyncio.run(run())
