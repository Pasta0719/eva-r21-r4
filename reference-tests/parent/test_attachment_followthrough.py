"""Real log counters + mocked model, actual scheduler/SQLite/index/DSL worker."""
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from eva.app import EVA
from eva.cognition import session
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
from test_prompt_budget import MODEL


TRACE=json.loads(Path(__file__).with_name("eva_lamq_attachment_trace_counters.json").read_text())


def test_gui_start_keeps_other_work_alive_then_reads_attached_text_computes_and_remembers(tmp_path):
    async def go():
        unrelated=[]
        on_wire=[]
        flags={"calculated":False}
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet["cognition_stage"]=="calculate":
                values={v["label"]:v for v in packet["variables"] if "label" in v}
                assert values["入荷"]["preview"]==14 and values["返品"]["unit"]=="箱"
                return server({"steps":[{"op":"sub","args":[values["入荷"]["id"],values["返品"]["id"]]}]})
            if packet["session"]["focus"]=="transport.txt":
                unrelated.append(True)
                return server(assessment("finish",reason="別の運送記録を読んだ。"))
            a=[r for r in packet["sources"] if r["origin"]=="indexed_owner_attachment"]
            if not a:
                return server(assessment("ask",question="保管庫の箱数差は？",
                    human_message="入荷と返品の記録があれば添付していただけますか？"))
            on_wire.extend(a)
            assert packet["human_reply"]["status"]=="attachment_indexed_see_sources"
            assert not any("として添付しました" in r["text"] for r in packet["sources"])
            if len(on_wire)==1:
                # Replay the exact failure class: provider completes normally
                # but treats transport receipt as absent evidence.
                assert TRACE["attachment_linked"] and TRACE["model_reported_attachment_unobserved"]
                return server(assessment("wait",source=TRACE["attachment_reply_citation"],
                    quote="未検証の資料として添付しました。",reason="添付資料未観測"))
            if any(x.get("outputs")==[11] for x in packet["recent_outcomes"]):
                flags["calculated"]=True
                return server(assessment("finish",source=a[0]["id"],quote="返品：3 箱",
                             understanding="差は11箱。監査済みの在庫数を意味しない。"))
            return server(assessment("calculate",source=a[0]["id"],quote="入荷：14 箱",
                attachment_inspection="二つの記録値があるが、棚卸しは未確認。",
                hypothesis="入荷数と返品数の差は正。",question="記録された箱数の差は？",
                calculation_goal="入荷数から返品数を引く",missing="現物の棚卸し数は未確認"))
        app,backend=await app_for(tmp_path,handler)
        async def eventually(fn):
            async with asyncio.timeout(12):
                while not (value:=fn()):
                    await asyncio.sleep(.02)
                return value
        try:
            orig=app.store.self_state()
            await import_file(app,tmp_path,"warehouse.txt","倉庫の入荷と返品が差し引きされる。")
            app.configure(initiative=True,background_reasoning=True)
            # This is what GUI Bridge.start invokes. No manual diagnostic tick
            # after startup: wakeup and wait management are the production loop.
            await app.start()
            sid,row=(await eventually(lambda:session.dialogue_threads(app.store)))[0]
            # Reproduce the old DB without its admission receipt.
            app.store.delete("operational","center-seen:observed_documents:"+row["seed"]["record"])
            app.store.delete("operational","center-content:"+row["seed"]["content"])
            transport=tmp_path/"transport.txt"
            transport.write_text("新しい輸送記録では所要時間を測定した。",encoding="utf-8")
            await app.observe_file(transport)
            await eventually(lambda:unrelated)
            assert app.store.get("operational",sid)["state"]=="waiting_for_human"
            assert (await eventually(lambda:app.store.get("operational","activity_dispatch",{}).get("pending_human")))
            before=len(on_wire)
            await asyncio.sleep(.1)
            assert len(on_wire)==before
            path=tmp_path/"stocks.txt"
            path.write_bytes("箱の個数の資料\r\n入荷：14 箱\r\n返品：3 箱\r\n".encode())
            await app.attach_cognition_reply(sid.split(":",1)[1],path)
            await eventually(lambda:app.store.get("operational",sid)["state"]=="finished")
            row=app.store.get("operational",sid)
            assert flags["calculated"]
            reading=next(j for j in row["journal"] if j["kind"]=="attachment_review" and j["status"].startswith("quoted"))
            assert reading["provenance"]["entailment"]=="not_independently_evaluated"
            assert any(j["status"]=="not_acknowledged_retry" for j in row["journal"])
            sent=next(d for j in row["journal"] for d in j.get("diagnostics",[])
                      if d.get("http_response_received") and any(v["id"].startswith("A") for v in d["wire_sources"]))
            assert next(r["excerpt_sha256"] for r in sent["wire_sources"] if r["id"]==on_wire[0]["id"])==hashlib.sha256(on_wire[0]["text"].encode()).hexdigest()
            result=next(j for j in row["journal"] if j["kind"]=="measured_result")
            assert result["outputs"]==[11] and result["attachment_document_ids"]
            assert any(e["session_id"]==sid and e["kind"]=="measured_result" for _,e in session.visible_memory(app.store))
            assert not app.store.rows("knowledge_claims")
            assert app.store.identity()==orig["identity"] and app.store.genome()==orig["genome"]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def diagnostic():
    spec=importlib.util.spec_from_file_location("eva_diag",Path(__file__).parents[1]/"EVA-COGNITION-DIAG.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("reply_late",[True,False])
def test_diagnostic_scheduler_polls_do_not_stop_pending_human(tmp_path,reply_late):
    answers=[]
    def handler(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
        body=json.loads(req.content)
        packet=json.loads(body["messages"][-1]["content"])
        if packet.get("human_reply"):
            answers.append(True)
            result=assessment("finish",reason="返答が同じセッションに届いた")
        elif "ask" in packet["available_actions"]:
            result=assessment("ask",human_message="追加の調査記録はありますか？")
        else:
            result=assessment("finish")
        if body.get("stream"):
            return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{"content":json.dumps(result)},
                "finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
        return server(result)
    async def answer(_,seconds):
        await asyncio.sleep(.8 if reply_late else 6)
        return "試験条件は未確認です。"
    result=asyncio.run(diagnostic().run(tmp_path/"run.json",3,transport=httpx.MockTransport(handler),
                                      interact=answer,activity_limit=1,idle_grace=.1))
    assert TRACE["old_elapsed_seconds"]<TRACE["requested_seconds"] and TRACE["old_scheduler_polls"]==45
    assert result["provider_test"]=="mock_transport" and result["human_prompt_s"]>=.75
    assert result["idle_polls"]>0
    if reply_late:
        assert answers and result["observed_paths"]["assessments_after_reply"]==1
        assert result["activity_steps"]>result["limits"]["activity_steps"]
    else:
        assert result["termination_reason"]=="deadline" and result["elapsed_s"]>=2.95
        assert result["activity_steps"]==1 and result["pending_at_exit"]


def test_gui_attachment_action_uses_pending_request_and_explicit_file_picker(monkeypatch):
    from eva import gui
    calls=[]
    class Harness:
        data={"pending_human_questions":[{"id":"a"*64,"question":"資料はありますか？"}]}
        def _send(self,name,call):
            class App:
                def attach_cognition_reply(self,*args):
                    calls.append((name,*args))
            call(App())
    monkeypatch.setattr(gui.QInputDialog,"getItem",lambda *a:("テキスト資料を添付",True))
    monkeypatch.setattr(gui.QFileDialog,"getOpenFileName",lambda *a:("/test/selected.txt",""))
    gui.Window._reply_cognition(Harness())
    assert calls==[("attach:"+"a"*64,"a"*64,"/test/selected.txt")]
