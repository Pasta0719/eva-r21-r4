import asyncio
import json

import pytest

from eva.app import EVA
from eva.cognition import center, experience_context, grounding
from eva.kernel import now
from eva.intelligence.backends import InferenceRequest
from eva.intelligence.prompt_budget import wire_estimate
from test_inquiry_resolution import source, ticks, decisions
from test_inquiry_phases import server
from test_prompt_budget import attach

TOPIC="補正前後の荷重分布の中央値はどう変化したのでしょうか？"

def next_step(action, **updates):
    return {"action":action,"finding":"","source":"","quote":"","question":"","hypothesis":"",
            "focus":"荷重分布","reason":"次に有用な根拠を探す。",**updates}

def test_quote_failures_are_distinct_and_only_form_is_repaired():
    refs={"S1":{"file":"notes.txt","text":"出口は\n 左側。温度は 18 °C。"},
          "S2":{"file":"module.py","text":"a = 1\n    b = a"}}
    assert grounding.bind("S1","「出口は 左側。」","出口情報",{"S1"},refs)==("出口は\n 左側。","whitespace_aligned")
    for source,quote,available,expect in [
        ("S9","出口は",{"S1"},"unknown_citation_id"),
        ("S2","a = 1",{"S1"},"citation_not_supplied"),
        ("S1","",{"S1"},"empty_quote"),
        ("S1","19 °C",{"S1"},"quote_mismatch"),
        ("S2","a = 1 b = a",{"S2"},"quote_mismatch")]:
        with pytest.raises(grounding.CitationError,match=expect):
            grounding.bind(source,quote,"暫定の解釈",available,refs)


def test_autonomous_from_no_open_inquiries_through_memory_to_isolated_result_and_wait(tmp_path):
    async def go():
        calls=[]
        def handler(request):
            body=json.loads(request.content)
            assert body["model"]=="qwen4-35b-a3b"
            assert wire_estimate(body["messages"])+body["max_tokens"]<=8192
            packet=json.loads(body["messages"][-1]["content"])
            calls.append(packet)
            phase=packet.get("phase")
            if phase=="read":
                return server({"assessment":"document_answer","interpretation":"記録には補正前と補正後の測定列があります。",
                    "source":packet["sources"][0]["id"],"quote":'"before"',"gap":"中央値の変化量は未計算"})
            if phase=="choose":
                assert packet["interpretation"]["assessment"]=="partial"
                return server({"method":"compute","gap":"knowledge","why":"測定列から計算できる。","missing":"中央値の差","review_refs":[]})
            if phase=="compute":
                def median(ref):
                    return {"op":"median","type":"num","args":[{"op":"evidence","type":"nums","ref":ref}]}
                refs={p["ref"].rsplit(".",1)[-1]:p["ref"] for p in packet["variables"]}
                return server({"expression":json.dumps({"op":"sub","type":"num","args":[median(refs["after"]),median(refs["before"])]})})
            if "input" not in packet:
                return server({"frame":{"concepts":[],"relations":[]},"roles":{}})
            if packet["input"]["type"]=="operational":
                assert "reproduced" in packet["input"]["record"]
                return server(next_step("hold"))
            if packet["input"]["title"]=="report.txt":
                if packet["previous_receipt"]["reason"]!="local_recall_executed":
                    return server(next_step("recall",question=TOPIC,focus="loads.json 荷重分布 補正"))
                match=next(x for x in packet["sources"] if '"before"' in x["text"])
                return server(next_step("inquire",finding="補正前後の配列が保存されている。",
                    source=match["id"],quote='"before"',question=TOPIC,hypothesis="補正で中央値が増える可能性がある。"))
            return server(next_step("hold"))
        app=EVA(tmp_path/"eva.db",tmp_path/"lab", _legacy_regression=True)
        backend=attach(app,handler,maximum=6144)
        app.resources.pressure=lambda *_:.1
        backend.generation_timeout=240
        app.observation_review.next=lambda **_:None  # exercise real center, not parallel document-review worker
        app.evolution.next_task=lambda **_:None
        app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
        try:
            previous=await source(app,tmp_path/"old.txt","従来の搬送経路には未確認の分岐があります。")
            app.store.put("inquiry_threads","held",{"id":"held","state":"awaiting_evidence",
              "question":"搬送経路の変更は運転中に実行できますか？","refs":[],"history":[],"at":now()})
            old_id=previous["document_id"]
            center._seen(app.store,"observed_documents",old_id,reason="previously_processed")
            await source(app,tmp_path/"report.txt","荷重分布の補正結果について、測定配列は loads.json に保管した。")
            await source(app,tmp_path/"loads.json",json.dumps({"title":"荷重分布 補正","before":[2,4,6],"after":[4,7,10]}))
            app.configure(background_reasoning=True)
            await ticks(app,22)
            row=next(r for _,r in app.store.rows("operational",kind="cognitive_center") if r["seed"]["label"]=="report.txt")
            assert row["reason"]=="inquiry_registered"
            assert row["findings"][0]["scope"]=="provisional_model_interpretation_not_measured"
            assert row["search"]["retrieved"][0]["file"]=="loads.json"
            inquiry=app.store.get("inquiry_threads",row["inquiry_id"])
            assert inquiry["center_origin"]==row["id"]
            result=next(r for r in decisions(app) if r["origin_id"]==inquiry["id"])
            assert result["result"]["status"]=="reproduced"
            assert result["result"]["outputs"]==[3]
            assert result["interpretations"][0]["gap"]=="中央値の変化量は未計算"
            assert any(p.get("input",{}).get("type")=="operational" for p in calls)
            assert any(x["status"]=="provisional_document_interpretation" for x in experience_context.read_cards(app.store))
            num=len(calls)
            await ticks(app,20)
            assert len(calls)==num
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


@pytest.mark.parametrize("size,requested,cpu,free_ram", [
    (20, 600, 10, 16), (20, 5000, 10, 16), (4100, 5000, 10, 16),
    (20, 5000, 90, 16), (20, 5000, 10, .1),
])
def test_configurable_ceiling_timeout_and_actual_budget(tmp_path, size, requested, cpu, free_ram):
    async def go():
        bodies=[]
        def handler(req):
            assert req.extensions["timeout"]["read"]==240
            body=json.loads(req.content)
            bodies.append(body)
            return server("終了")
        app=EVA(tmp_path/"eva.db",tmp_path/"lab", _legacy_regression=True)
        ceiling = 6144
        backend=attach(app,handler,maximum=ceiling)
        backend.generation_timeout=240
        del app.resources.pressure
        app.resources.telemetry.update(cpu=cpu, ram_free_gib=free_ram, eva_rss_gib=.25, gpus=[])
        app.resources._sample_capacity()
        try:
            await app.router.generate(InferenceRequest("think",[{"role":"user","content":"z"*size}],
                                                token_budget=requested,local_only=True))
            body,=bodies
            cap=body["max_tokens"]
            assert cap+wire_estimate(body["messages"])<=8192 and cap<=ceiling
            if free_ram < 1:
                assert app.resources.memory_limited() and cap <= 2048
            elif cpu == 90:
                assert app.resources.pressure() >= .75 and not app.resources.memory_limited()
                assert cap == ceiling
            elif size>20:
                assert 2048<cap<6144
            elif requested<1000:
                assert cap<=1024
            else:
                assert cap == ceiling
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_interrupted_center_reopens_without_recall_again(tmp_path):
    async def go():
        cancelled=asyncio.Event()
        calls=[]
        async def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if "input" not in packet:
                return server({"frame":{"concepts":[],"relations":[]},"roles":{}})
            calls.append(packet)
            if len(calls)==1:
                return server(next_step("recall",focus="valves.txt 冷却系",question="冷却系のバルブの位置はどこでしょうか？"))
            if len(calls)==2:
                cancelled.set()
                await asyncio.sleep(60)
            return server(next_step("hold"))
        def opened():
            app=EVA(tmp_path/"eva.db",tmp_path/"lab", _legacy_regression=True)
            backend=attach(app,handler,maximum=6144)
            app.resources.pressure=lambda *_:.1
            app.observation_review.next=lambda **_:None
            app.evolution.next_task=lambda **_:None
            return app,backend
        app,backend=opened()
        app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
        await source(app,tmp_path/"report.txt","冷却系の詳細を valves.txt に記録した。")
        await source(app,tmp_path/"valves.txt","冷却系のバルブは入口側に設置した。")
        app.configure(background_reasoning=True)
        task=asyncio.create_task(app.tick(wait=True))
        await asyncio.wait_for(cancelled.wait(),5)
        row=next(r for _,r in app.store.rows("operational",kind="cognitive_center",state="open"))
        assert row["search"]["retrieved"] and len(row["receipts"])==2
        identity=app.store.identity()
        app.workers["cognitive_center"].cancel()
        await task
        await app.close()
        await backend.close()

        app,backend=opened()
        try:
            await ticks(app,1)
            result=app.store.get("operational",row["id"])
            assert result["reason"]=="hold"
            assert result["receipts"][1]["result"]=="interrupted"
            assert result["receipts"][2]["result"]=="hold"
            assert result["search"]==row["search"] and result["refs"]==row["refs"]
            assert app.store.identity()==identity
            assert calls[-1]["previous_receipt"]["search_hits"]>0
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
