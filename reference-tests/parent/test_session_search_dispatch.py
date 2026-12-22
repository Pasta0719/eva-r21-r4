"""Normal dispatch integration. Mock language model, real local corpus and SQLite."""
import asyncio
import json
from pathlib import Path

from eva.cognition import session
from eva.cognition import session_policy
from eva.cognition.grounding import bind_session, CitationError
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
import numpy as np
import pytest


def inquiry(terms, *, scope="documents", files=(), **extra):
    return assessment("recall", question="紫外線計の校正条件は？", missing="校正条件の根拠",
                      evaluation_plan="必要箇所の根拠を読んで判定する。",
                      search_plan={"terms":terms,"files":list(files),"scope":scope},**extra)


def test_gui_trace_replay_and_unknown_corpus_search_dispatch(tmp_path):
    async def go():
        app,backend=await app_for(tmp_path,handle)
        try:
            # Source text and order not taken from the owner's evidence.
            await import_file(app,tmp_path,"survey.txt","紫外線計は校正済みと報告された。測定条件の原本は別帳票にある。")
            await import_file(app,tmp_path,"procedure.txt","reference badge: silver / mode: room baseline.")
            await import_file(app,tmp_path,"calibration.txt","humidity_factor: 0.87; sealed chamber; badge: violet.")
            await import_file(app,tmp_path,"copy.txt","Humidity_factor: 0.87;  sealed chamber; badge: violet.")
            await import_file(app,tmp_path,"separate.txt","河川の水位観測では橋脚側の標高補正を確認する。")
            ident=app.store.identity()
            app.workspace.bandit.random=np.random.default_rng(88)
            app.configure(background_reasoning=True)
            for _ in range(45):
                await app.tick(wait=True)
            all_rows=[r for _,r in session.rows(app.store)]
            row=next(r for r in all_rows if r["seed"]["label"]=="survey.txt")
            journal=row["journal"]
            results=[x for x in journal if x["kind"]=="retrieval"]
            assert len(results)==3
            assert [x["status"] for x in results]==[
                "records_retrieved_unassessed","records_retrieved_unassessed","duplicate_information"]
            assert results[0]["search"]["query"]=="procedure.txt reference badge"
            assert [r["file"] for r in results[1]["retrieved"]]==["calibration.txt"]
            assert results[2]["search"]["retrieved"]==[]
            reviews=[e for e in journal if e["kind"]=="retrieval_assessment"]
            assert [r["status"] for r in reviews]==["no_source_bound_assessment",
                                                      "criterion_witnessed_provisional","no_new_information"]
            assert reviews[1]["semantics_independently_verified"] is False
            assert reviews[1]["provenance"]["ref"]["file"]=="calibration.txt"
            assert row["state"]=="waiting" and "不足" in row["reason"]
            assert sum(e["status"]=="repeated_intent" for e in journal)==1
            assert any(r["seed"]["label"]=="separate.txt" and r["state"]=="waiting" for r in all_rows)
            assert not app.store.rows("knowledge_claims")
            assert app.store.identity()==ident
            policy=app.store.rows("learning_policies",30)
            assert any(k.startswith("thompson:session:") and val["count"]>=1 for k,val in policy)
            before=len(calls)
            for _ in range(8):
                await app.tick(wait=True)
            assert len(calls)==before
        finally:
            await app.close()
            await backend.close()

    fixture=json.loads(Path(__file__).with_name("eva_gui_search_trace_counters.json").read_text())
    old=[x for x in fixture["status_sequence"] if x not in {"provisional_grounded","unbound_proposal"}]
    assert old==["new_evidence","new_evidence","no_new_evidence","repeated_intent"]
    calls=[]
    def handle(req):
        packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
        if packet["session"]["focus"]!="survey.txt":
            calls.append("other")
            return server(assessment("wait"))
        count=calls.count("survey")
        calls.append("survey")
        if count==0:
            return server(inquiry(["reference badge"],files=["procedure.txt"]))
        if count==1:
            return server(inquiry(["humidity_factor","sealed chamber"],files=["calibration.txt"]))
        if count==2:
            source=next(s for s in packet["sources"] if s["file"]=="calibration.txt")
            return server(inquiry(["humidity_factor","sealed chamber"],files=["copy.txt"],
                                  source=source["id"],quote="humidity_factor: 0.87; sealed chamber",
                                  understanding="この条件での係数は0.87。温度の根拠はまだない。"))
        if count==3:
            return server(inquiry([" SEALED CHAMBER ","HUMIDITY_FACTOR"],files=["COPY.TXT"]))
        return server(assessment("wait",reason="温度を比較する根拠が不足"))
    asyncio.run(go())


def test_policy_ranks_two_runnable_sessions_and_does_not_select_human_wait(tmp_path):
    async def go():
        app,b=await app_for(tmp_path,lambda _:server(assessment("wait")))
        try:
            def make(key):
                return session.new(app,{"table":"cognition_branch","record":key,"content":key,
                                       "label":key,"experience":"観測","refs":[],"depth":0})
            older=make("older")
            for _ in range(4):
                older=session.record(app.store,older,"no_progress",status="repeated_intent")
            # Explicitly preserve old clock; neither timestamp nor row order drives choice.
            app.store.put("operational",older["id"],{**older,"at":"2026-01-01T00:00:00+00:00"})
            newer=make("newer")
            blocked=make("human")
            session.save(app.store,blocked,state="waiting_for_human")
            app.workspace.bandit.random=np.random.default_rng(34)
            selected=session.next_session(app)
            assert selected["id"]==newer["id"]
            assert selected["dispatch_selection"]["candidate_count"]==2
            assert selected["dispatch_selection"]["policy"]=="contextual_thompson"
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_memory_scope_reaches_wire_and_cannot_become_confirmed_knowledge(tmp_path):
    original="tension coefficient for blue rig equals 0.51."
    def handle(req):
        packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
        if packet["session"]["focus"]!="rig.txt":
            return server(assessment("wait"))
        for rec in packet["memories"]:
            if rec.get("record")==original and rec["id"].startswith("M"):
                return server(assessment("wait",source=rec["id"],quote="tension coefficient",
                                         understanding="記録では張力係数0.51。未検証。"))
        return server(inquiry(["tension coefficient"],scope="memory"))
    async def go():
        app,b=await app_for(tmp_path,handle)
        try:
            await import_file(app,tmp_path,"rig.txt","測定済みの張力係数を保存済みの記録から探す。")
            key=app.store.episode("note",original)
            app.configure(background_reasoning=True)
            for _ in range(8):
                await app.tick(wait=True)
            row=next(r for _,r in session.rows(app.store) if r["seed"]["label"]=="rig.txt")
            found=next(x for x in row["journal"] if x["kind"]=="retrieval")
            assert found["memory_ids"]==[key] and not found["retrieved"] and found["search"]["documents_examined"]==0
            evaluated=next(x for x in row["journal"] if x["kind"]=="retrieval_assessment")
            assert evaluated["status"]=="criterion_witnessed_provisional"
            assert evaluated["provenance"]["ref"]["record_id"]==key
            assert not app.store.rows("knowledge_claims")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_search_condition_is_validation_not_a_path_or_an_outbound_query(tmp_path):
    from eva.cognition.session_search import plan_for
    with pytest.raises(ValueError,match="invalid_local_search_conditions"):
        plan_for({"search_plan":{"scope":"documents","files":["../user.txt"],"terms":["key"]}})
    with pytest.raises(CitationError,match="invalid_citation_not_supplied"):
        bind_session("M1","tension coefficient","暫定的な理解",set(),{"M1":{"text":"tension coefficient"}})


def test_distinct_prose_cannot_repeat_same_validated_dsl_program(tmp_path):
    async def go():
        calls=[]
        def handle(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            calls.append(packet)
            if packet["cognition_stage"]=="calculate":
                arg=next(v["ref"] for v in packet["variables"] if v["type"]=="nums")
                return server({"steps":[{"op":"median","args":[arg]}]})
            count=sum(p["cognition_stage"]=="reason" for p in calls)
            if count in (1,2):
                return server(assessment("calculate",calculation_goal=["中央値を得る","中央値をもう一度求める"][count-1]))
            return server(assessment("wait"))
        app,b=await app_for(tmp_path,handle)
        try:
            await import_file(app,tmp_path,"values.json",'{"values":[1,7,9]}')
            app.configure(background_reasoning=True)
            for _ in range(8):
                await app.tick(wait=True)
            row=session.rows(app.store)[0][1]
            assert sum(x["kind"]=="measured_result" for x in row["journal"])==1
            assert sum(x["status"]=="equivalent_execution" for x in row["journal"])==1
            assert sum(x["kind"]=="validated_plan" for x in row["journal"])==1
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_normal_gui_observes_search_receipts(tmp_path):
    from eva.gui.observation import sample
    async def go():
        app,b=await app_for(tmp_path,lambda _:server(inquiry(["absent marker"])))
        try:
            await import_file(app,tmp_path,"blue.txt","The blue specimen has no recorded trial number.")
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            await app.tick(wait=True)
            payload=sample(app)["activities"]
            assert payload["dispatch"]["selection"]["policy"]=="contextual_thompson"
            journal=payload["cognition_sessions"][0]["journal"]
            event=next(x for x in journal if x["kind"]=="retrieval")
            assert event["conditions"]["terms"]==["absent marker"]
            assert event["status"]=="no_local_match"
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())
