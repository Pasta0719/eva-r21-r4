"""Replays operator-measured counters, not real Qwen output/quality."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest

from eva.app import EVA
from eva.cognition import session
from eva.cognition.grounding import bind_session,CitationError
from eva.intelligence.backends import InferenceRequest
from eva.intelligence.prompt_budget import wire_bytes, wire_estimate
from test_cognition_session import app_for,assessment,import_file
from test_inquiry_phases import server
from test_prompt_budget import attach,result,MODEL

TRACE=json.loads(Path(__file__).with_name("eva_lamq_trace_counters.json").read_text())


def test_lamq_1939_7335_512_replay_then_calibration_falls_back_on_provider_overflow(tmp_path):
    async def go():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        count=0
        samples=TRACE["observations"]
        def handler(req):
            nonlocal count
            body=json.loads(req.content)
            assert body["model"]==MODEL
            count+=1
            if count<=3:
                sample=samples[count-1]
                assert wire_bytes(body["messages"])==sample["input_estimate"]
                assert sample["prompt_tokens"]+body["max_tokens"]<=8192
                return result("正常",sample["prompt_tokens"],sample["completion_tokens"])
            if count==4:
                return httpx.Response(400,json={"error":"maximum context length"})
            # Conservative retry plans by token estimate, not wire bytes:
            # 7000 bytes of kanji is ~2333 planning tokens.
            assert body["max_tokens"]<=8192-wire_estimate(body["messages"])-384
            return result("正常",2000,90)
        provider=attach(app,handler,maximum=6144)
        def request(sample):
            size=sample["input_estimate"]-wire_bytes([{"role":"user","content":""}])
            # Payload reconstruction from counters only. Include multimodal-width
            # Unicode but never copy the operator's prompt.
            text="記"*(size//3)+"a"*(size%3)
            return InferenceRequest("think",[{"role":"user","content":text}],token_budget=3000,
              adaptive_budget=True,local_only=True,diagnostics=[],retry_length=False,resource_ceiling=(8192,6144,240))
        try:
            for sample in samples[:2]:
                req=request(sample)
                await app.router.generate(req)
                assert req.diagnostics[0]["token_estimator"]=="script_aware_token_estimate_with_template_guard"
            req=request(samples[2])
            await app.router.generate(req)
            measured,=req.diagnostics
            assert measured["prompt_tokens"]==1939 and measured["input_wire_utf8"]==7335
            assert measured["max_tokens"]>3*samples[2]["max_tokens"]
            assert measured["input_estimate"]+measured["max_tokens"]<=8192
            req=request({**samples[2],"input_estimate":7000})
            await app.router.generate(req)
            first,retry=req.diagnostics
            assert first["adjustment"]=="retry_context_with_conservative_estimate"
            assert retry["calibration_factor"] is None and not retry["explicit_fallback_used"]
        finally:
            await app.close()
            await provider.close()
    asyncio.run(go())


def test_citation_transport_repairs_do_not_substitute_text_or_claim_truth():
    sources={"S2":{"text":"測定点の条件が等しいと報告されている。","file":"a.txt"},
             "H1":{"text":"三回目は機器の設定が異なります。","file":"owner"}}
    sent=set(sources)
    assert bind_session("[s2]","測定点の条件が等しい","暫定解釈",sent,sources)[:3]==(
        "S2","測定点の条件が等しい","id_normalized")
    ref,quote,status,original=bind_session("stale","三回目は機器の設定が異なります","暫定解釈",sent,sources)
    assert (ref,status,original)==("H1","id_recovered_by_unique_quote","invalid_unknown_citation_id")
    with pytest.raises(CitationError,match="invalid_citation_not_supplied"):
        bind_session("H1",quote,"暫定解釈",{"S2"},sources)
    with pytest.raises(CitationError,match="invalid_quote_mismatch"):
        bind_session("S2",quote,"暫定解釈",sent,sources)
    with pytest.raises(CitationError,match="invalid_ambiguous_source"):
        bind_session("stale",quote,"暫定解釈",sent|{"H2"},{**sources,"H2":sources["H1"]})
    with pytest.raises(CitationError,match="invalid_unknown_citation_id"):
        bind_session("stale",quote.replace("三","四"),"暫定解釈",sent,sources)


def test_empty_plan_recovers_and_uses_human_operands_without_fact_promotion(tmp_path):
    async def go():
        actual_question="材料の乾燥時間の平均は？"
        actual_reply='{"cycles":[12,15,18],"unit":"h"}'
        plans=[]
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet["cognition_stage"]=="calculate":
                assert packet["calculation_goal"]=="乾燥時間の平均を算出する"
                assert "測定器が不明" in packet["unknown_conditions"]
                values=[v for v in packet["variables"] if v["type"]=="nums"]
                assert values[0]["id"]=="H1.cycles" and values[0]["preview"]==[12,15,18]
                plans.append(packet)
                if len(plans)==1:
                    a=TRACE["empty_plan"]
                    return result('{"steps":[]}',a["prompt_tokens"],a["completion_tokens"],a["finish_reason"])
                assert packet["previous_issue"]=="empty_execution_steps"
                return server({"steps":[{"op":"mean","args":[values[0]["id"]]}]})
            if not packet["human_reply"]:
                return server(assessment("ask",question=actual_question,
                    human_message="乾燥にかかった時間を教えていただけますか？"))
            if any(j["kind"]=="measured_result" for j in packet["recent_outcomes"]):
                return server(assessment("wait",question=actual_question,reason="単位と条件は未検証のため記録を待つ"))
            return server(assessment("calculate",question=actual_question,source="old-id",quote=actual_reply,
                    calculation_goal="乾燥時間の平均を算出する",missing="測定器が不明"))
        app,provider=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"drying.txt","乾燥工程にかかった時間は別紙にまとめた。")
            app.configure(initiative=True,background_reasoning=True)
            await app.tick(wait=True)
            sid,row=session.dialogue_threads(app.store)[0]
            await app.chat("/返答 "+sid.split(":",1)[1]+" "+actual_reply)
            for _ in range(5):
                await app.tick(wait=True)
            journal=app.store.get("operational",sid)["journal"]
            grounded=next(x for x in journal if x["status"]=="provisional_human_report")
            assert grounded["citation"]=="id_recovered_by_unique_quote"
            measured=next(x for x in journal if x["kind"]=="measured_result")
            assert measured["outputs"]==[15] and measured["scope"]=="isolated_computation_on_unverified_report"
            assert measured["unverified_report_ids"]==[grounded["provenance"]["ref"]["document_id"]]
            assert not app.store.rows("knowledge_claims")
        finally:
            await app.close()
            await provider.close()
    asyncio.run(go())


@pytest.mark.parametrize("reply_via_file",[False,True])
def test_scoped_human_training_needs_independent_holdout_and_replay_then_uses_skill(tmp_path,reply_via_file):
    async def go():
        spec={"dataset":"warehouse-tags","context":"物品棚のタグ表記を照合","criterion":"前後空白と大小文字を統一",
              "input_type":"text","output_type":"text"}
        def data(split,rows):
            return json.dumps({"format":"eva-observed-examples/1","schema":spec,"split":split,"rows":rows})
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet.get("session",{}).get("focus") not in (None,"first.json"):
                return server(assessment("wait"))
            stage=packet["cognition_stage"]
            if stage=="learn":
                return server({"dataset":packet["datasets"][0]["id"]})
            if stage=="calculate":
                v=next(x["id"] for x in packet["variables"] if x["id"].endswith(".tag"))
                return server({"steps":[{"op":packet["skills"][-1]["id"],"args":[v]}]})
            if not packet["human_reply"]:
                assert not packet["evaluation_examples_available"]
                return server(assessment("ask",human_message="物品タグの照合例を追加できますか？"))
            if any(j["kind"]=="measured_result" for j in packet["recent_outcomes"]):
                return server(assessment("finish",reason="隔離された再利用を確認"))
            if any(j["kind"]=="skill_result" for j in packet["recent_outcomes"]):
                return server(assessment("calculate",missing="未使用の物品タグに採用能力を適用"))
            assert packet["evaluation_examples_available"]
            return server(assessment("learn",missing="物品棚のタグの照合能力の不足"))
        app,provider=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"first.json",'{"tag":" PALLET SLOT "}')
            await import_file(app,tmp_path,"holdout.json",data("holdout",[[" IRON ","iron"],["GOLD ","gold"],[" Ore","ore"],[" CLAY ","clay"]]))
            await import_file(app,tmp_path,"replay.json",data("replay",[[" Loose PIN "]]))
            identity=app.store.identity()["id"]
            app.configure(initiative=True,background_reasoning=True)
            await app.tick(wait=True)
            sid,_=session.dialogue_threads(app.store)[0]
            reply=data("training",[[" Bolts ","bolts"],[" SWEEP ","sweep"],[" Beam","beam"],[" TUBING","tubing"]])
            if reply_via_file:
                path=tmp_path/"selected-training.json"
                path.write_text(reply,encoding="utf-8")
                await app.attach_cognition_reply(sid.split(":",1)[1],path)
                assert all(not g.get("training") for g in app.experience_learning.tables().values())
            else:
                await app.chat("/返答 "+sid.split(":",1)[1]+" "+reply)
            row=app.store.get("operational",sid)
            assert not session.learning_options(app) and len(session.learning_options(app,row))==1
            for _ in range(14):
                await app.tick(wait=True)
            row=app.store.get("operational",sid)
            learned=next(x for x in row["journal"] if x["kind"]=="skill_result")
            measured=next(x for x in row["journal"] if x["kind"]=="measured_result")
            record=app.store.get("experience_learning",learned["learning_id"])
            assert record["sources"]["training"][0]["status"]=="reported_not_verified"
            assert record["sources"]["holdout"][0].get("document_id")
            assert learned["skill_ids"]==measured["skill_ids"] and measured["outputs"]==["pallet slot"]
            assert learned["evaluation"] and app.store.identity()["id"]==identity
            assert not app.store.rows("knowledge_claims")
        finally:
            await app.close()
            await provider.close()
        reopened=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            assert reopened.store.identity()["id"]==identity
            assert learned["skill_ids"][0] in reopened.evolution.inherited()
            assert any(j["kind"]=="measured_result" for j in reopened.store.get("operational",sid)["journal"])
        finally:
            await reopened.close()
    asyncio.run(go())


def test_explicit_diagnostic_attachment_binds_document_to_original_question(tmp_path):
    import importlib.util
    import json
    spec=importlib.util.spec_from_file_location("eva_diag",Path(__file__).parents[1]/"EVA-COGNITION-DIAG.py")
    diag=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    memo=tmp_path/"humidity.json"
    memo.write_text('{"humidities":[22,26,30],"unit":"percent"}',encoding="utf-8")
    def handler(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
        body=json.loads(req.content)
        packet=json.loads(body["messages"][-1]["content"])
        if packet.get("human_reply"):
            source=next(x for x in packet["sources"] if x["file"]==memo.name)
            answer=assessment("wait",source=source["id"],quote="humidities",reason="添付資料は元の問いで確認した")
        elif "ask" in packet["available_actions"]:
            answer=assessment("ask",human_message="実際の湿度の記録がありますか？")
        else:
            answer=assessment("wait")
        if body.get("stream"):
            return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{"content":json.dumps(answer)},
                "finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
        return server(answer)
    async def answer(q,seconds):
        return ":資料 "+str(memo)
    report=asyncio.run(diag.run(tmp_path/"reply-log.json",25,transport=httpx.MockTransport(handler),interact=answer,idle_grace=.1))
    assert report["production_data_accessed"] is False and not report.get("attachment_errors")
    assert any(j.get("attached_refs") and j["attached_refs"][0]["file"]==memo.name
               for s in report["sessions"] for j in s["journal"])
    assert any(j.get("citation")=="exact" for s in report["sessions"] for j in s["journal"])


def test_prior_paused_inquiry_is_resumed_once_after_upgrade(tmp_path):
    async def go():
        app,provider=await app_for(tmp_path,lambda _:server(assessment("wait")))
        try:
            await import_file(app,tmp_path,"restoration.txt","温度の夜間推移を記録した。")
            row=session.next_session(app)
            row=session.record(app.store,row,"technical_failure",status="generation_incomplete")
            session.save(app.store,row,state="paused",reason="generation_incomplete",pending=None)
            updated=session.next_session(app)
            assert updated["id"]==row["id"] and updated["state"]=="ready"
            assert [x["status"] for x in updated["journal"]]==["generation_incomplete","budget_engine_updated"]
            session.stop(app,updated,"paused","generation_incomplete")
            assert session.next_session(app) is None
        finally:
            await app.close()
            await provider.close()
    asyncio.run(go())
