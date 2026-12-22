"""Production scheduler, store and validator; independently controlled wire responses."""
import asyncio
import json

import httpx
import pytest

from eva.app import EVA
from eva.cognition import experience_context
from eva.observation_feed import attach as observe, detach
from test_inquiry_resolution import register, source, ticks, decisions
from test_prompt_budget import attach as route
from eva.intelligence.prompt_budget import wire_estimate

QUESTION="保管棚の交換部品について、取り付け可能な位置と未確認の荷重を区別できますか？"
DOC="交換部品の取り付け位置は中央。荷重は未確認。"
SENTINEL="truncated text must never become memory"

def reading(packet,assessment="partial"):
    ref=packet["sources"][0]
    return {"assessment":assessment,"interpretation":"資料によれば取り付け位置は中央です。",
            "source":ref["id"],"quote":"取り付け位置は中央","gap":"荷重の観測値" if assessment=="partial" else ""}

def choice(method):
    return {"method":method,"gap":"knowledge","why":"保存資料の範囲を確認する。","missing":"荷重の条件",
            "review_refs":["S1"] if method=="review" else []}

def server(packet, *, length=False, stream=False):
    content=packet if isinstance(packet,str) else json.dumps(packet,ensure_ascii=False)
    usage={"prompt_tokens":1352,"completion_tokens":2048 if length else 95}
    usage["total_tokens"]=usage["prompt_tokens"]+usage["completion_tokens"]
    reason="length" if length else "stop"
    if stream:
        frames=[{"choices":[{"delta":{"content":content},"finish_reason":None}]},
                {"choices":[{"delta":{},"finish_reason":reason}],"usage":usage}]
        return httpx.Response(200,text="".join("data: "+json.dumps(x)+"\n\n" for x in frames)+"data: [DONE]\n\n",
                              headers={"content-type":"text/event-stream"})
    return httpx.Response(200,json={"choices":[{"message":{"content":content},"finish_reason":reason}],"usage":usage})

async def open_app(path,handler):
    app=EVA(path/"eva.db",path/"lab", _legacy_regression=True)
    app.observation_review.next=lambda **_:None
    app._next_center_turn=lambda:None
    app.inquiry_threads._fresh=lambda *_:[]
    app.evolution.next_task=lambda **_:None
    backend=route(app,handler)
    app.resources.pressure=lambda *_:.1
    return app,backend

def unpack(req):
    body=json.loads(req.content)
    assert body["model"]=="qwen4-35b-a3b" and body["max_tokens"]==2048
    assert wire_estimate(body["messages"])<=6144
    return json.loads(body["messages"][-1]["content"]),body["stream"]

async def seed(app,path):
    app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
    ref=await source(app,path/"shelf.txt",DOC)
    register(app,ref,QUESTION)
    app.configure(background_reasoning=True)

def test_document_answer_no_method_or_measurement_and_no_periodic_rethink(tmp_path):
    async def go():
        phases=[]
        def handler(req):
            p,stream=unpack(req)
            phases.append(p["phase"])
            return server(reading(p,"document_answer"),stream=stream)
        app,b=await open_app(tmp_path,handler)
        try:
            await seed(app,tmp_path)
            await ticks(app,8)
            row,=decisions(app)
            assert phases==["read"]
            assert row["state"]=="completed" and row["result"]["status"]=="interpreted"
            assert row["result"]["scope"]=="source_grounded_model_interpretation_not_measured"
            assert not row["executions"] and not app.store.rows("knowledge_claims")
            cards=experience_context.read_cards(app.store)
            assert any(c["status"]=="provisional_document_interpretation" for c in cards)
            assert app.store.get("operational","activity_dispatch")["decision"]=="waiting_after_document_interpretation"
        finally:
            await app.close()
            await b.close()
        app,b=await open_app(tmp_path,handler)
        try:
            app.store.episode("dialogue","保管棚の交換部品の取付位置が気になる。",{"private":True})
            await ticks(app,7)
            assert phases==["read"]
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())

@pytest.mark.parametrize("streaming",[False,True])
def test_length_keeps_read_and_choice_splits_only_failed_design(tmp_path,streaming):
    async def go():
        phases=[]
        def handler(req):
            p,stream=unpack(req)
            assert stream is streaming
            phases.append(p["phase"])
            if p["phase"]=="read":
                assert "operations" not in p and "method_options" not in p
                return server(reading(p),stream=stream)
            if p["phase"]=="choose":
                assert "operations" not in p and "variables" not in p and p["interpretation"]["assessment"]=="partial"
                return server(choice("compute"),stream=stream)
            assert p["phase"]=="compute" and p["operations"]["text_len"]=="text → num"
            return server('{"expression":"'+SENTINEL,length=True,stream=stream)
        app,b=await open_app(tmp_path,handler)
        feed=observe(app.store.path) if streaming else None
        try:
            await seed(app,tmp_path)
            app.store.episode("dialogue","保管棚の交換部品の荷重条件を検討。",{"private":True})
            await ticks(app,10)
            row,=decisions(app)
            assert phases==["read","choose","compute","compute"]
            assert row["state"]=="inference_blocked" and row["reason"]=="generation_incomplete"
            assert row["interpretations"][0]["assessment"]=="partial" and not row["executions"]
            assert row["phase_progress"]["choose"]["value"]["method"]=="compute"
            for call in row["phase_progress"]["compute"]["calls"]:
                d=call["diagnostics"][-1]
                assert (d["finish_reason"],d["prompt_tokens"],d["completion_tokens"],d["length_cause"])==(
                    "length",1352,2048,"generation_budget")
            assert SENTINEL not in json.dumps(row)
            assert app.store.get("operational","activity_dispatch")["decision"]=="waiting_for_inference_recovery"
            assert any(c["status"]=="provisional_document_interpretation" for c in experience_context.read_cards(app.store))
        finally:
            if feed:
                detach(app.store.path,feed)
            await app.close()
            await b.close()
        app,b=await open_app(tmp_path,handler)
        try:
            await ticks(app,8)
            assert phases==["read","choose","compute","compute"]
            assert decisions(app)==[row]
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())

def test_restart_resumes_only_unfinished_stage_and_preserves_search(tmp_path):
    async def go():
        phases=[]
        started=asyncio.Event()
        should_pause=False
        async def handler(req):
            p,stream=unpack(req)
            phase=p["phase"]
            phases.append(phase)
            if phase=="read":
                return server(reading(p),stream=stream)
            if phase=="choose":
                return server(choice("review" if not p["previous_execution"] else "compute"),stream=stream)
            if should_pause:
                started.set()
                await asyncio.Event().wait()
            # Cannot form an executable method: preserve the saved text reading.
            return server({"expression":""},stream=stream)
        app,b=await open_app(tmp_path,handler)
        try:
            await seed(app,tmp_path)
            await source(app,tmp_path/"loads.txt","保管棚の交換部品の荷重の条件。値は実測していない。")
            await ticks(app,1)
            old,=decisions(app)
            assert old["executions"][0]["executed"]=="review" and old["state"]=="continuing"
            should_pause=True
            await app.tick()
            await asyncio.wait_for(started.wait(),5)
        finally:
            await app.close()
            await b.close()
        app,b=await open_app(tmp_path,handler)
        should_pause=False
        try:
            await ticks(app,1)
            row,=decisions(app)
            assert phases==["read","choose","read","choose","compute","compute"]
            assert row["id"]==old["id"] and row["executions"][0]==old["executions"][0]
            assert len(row["interpretations"])==2
            assert row["executions"][-1]["executed"]=="none"
            assert row["executions"][-1]["result"]["reason"]=="no_executable_expression"
            assert row["phase_progress"]["compute"]["calls"][-1]["attempt"]==2
            assert not app.store.rows("knowledge_claims")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_upgrade_reopens_unlinked_legacy_rejection_but_unquoted_claim_is_not_saved(tmp_path):
    async def go():
        phases=[]
        def handler(req):
            p,stream=unpack(req)
            phases.append(p["phase"])
            return server({**reading(p,"document_answer"),"quote":"原文にはない負荷上限"},stream=stream)
        app,b=await open_app(tmp_path,handler)
        try:
            await seed(app,tmp_path)
            thread=app.store.get("inquiry_threads","inquiry")
            from eva.cognition.resolution import eligible
            _,old,*_=eligible(app,route_ready=True,resource_ok=True)
            app.store.put("operational",old["id"],{**old,"state":"rejected","reason":"IncompleteGeneration","model_attempts":2})
            assert not thread.get("resolution_id")
            await ticks(app,12)
            row,=decisions(app)
            assert phases==["read","read"] and row["id"]==old["id"]
            assert row["state"]=="rejected" and row["reason"]=="invalid_quote_mismatch"
            assert not row.get("interpretations") and not app.store.rows("knowledge_claims")
            assert all(c["status"]!="provisional_document_interpretation" for c in experience_context.read_cards(app.store))
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())
