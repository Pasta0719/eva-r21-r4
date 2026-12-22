"""§13 local state transitions through normal tick; model outputs mocked."""
import asyncio
import json

from eva.cognition import session, session_policy, stall_evidence
from eva.gui.observation import sample
from eva.kernel import CognitiveEvent, digest
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
from test_prompt_budget import result as response


def receipts(store, *, session_id=None):
    filters={"kind":stall_evidence.KIND}
    if session_id:
        filters["session_id"]=session_id
    return store.rows("operational",30,**filters)


def test_repeated_search_waits_and_distinct_indexed_source_resumes_once(tmp_path):
    async def go():
        calls=[]
        prior_focus="calibration-notes.txt"
        handoff="calibration-values.json"
        focus="紫外線計校正係数の再測定値から中央値を求める"
        def infer(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            stage=packet["cognition_stage"]
            if stage=="calculate":
                calls.append((stage,None))
                item=next(v for v in packet["variables"] if v["ref"].endswith(".values"))
                return server({"steps":[{"op":"median","args":[item["ref"]]}]})
            name=packet["session"]["focus"]
            calls.append((stage,name))
            source=next((x for x in packet["sources"] if x["file"]==handoff),None)
            if name==handoff and packet.get("parked"):
                return server(assessment("resume",resume_id=packet["parked"][0]["id"],source=source["id"],
                         quote="紫外線計校正係数の再測定値",question=focus,understanding="新しい再測定値を根拠にする"))
            if name==prior_focus:
                if any(x["kind"]=="measured_result" for x in packet["recent_outcomes"]):
                    return server(assessment("wait",question=focus))
                if source:
                    return server(assessment("calculate",source=source["id"],quote="紫外線計校正係数の再測定値",
                               question=focus,calculation_goal="中央値を求める"))
                terms=["新規係数","未登録"] if len(calls)%2 else [" 未登録 ","新規係数 "]
                return server(assessment("recall",question=focus,
                         search_plan={"terms":terms,"scope":"documents","files":[]}))
            return server(assessment("wait"))
        app,backend=await app_for(tmp_path,infer)
        try:
            ident=app.store.identity()
            original=app.store.genome()
            memory=app.store.episode("observation","他の個体記録は保持される。")
            await import_file(app,tmp_path,prior_focus,"紫外線計校正係数の再測定値から中央値を求める。元データは未収録。")
            app.configure(background_reasoning=True)
            for _ in range(12):
                await app.tick(wait=True)
            row_id,row=next((k,r) for k,r in session.rows(app.store) if r["seed"]["label"]==prior_focus)
            assert row["reason"]=="repeated_local_search_no_progress",row["journal"]
            blocked=[r for _,r in receipts(app.store,session_id=row_id) if r["category"]=="prior_method_blocked"]
            assert [(r["status"],r["matching_rejections"]) for r in reversed(blocked)]==[("blocked",1),("parked",2)]
            assert len({r["attempted_plan_hash"] for r in blocked})==1
            assert all(r["scope"]=="previous_intent_identity_only" for r in blocked)
            assert sum(r["kind"]=="retrieval" for r in row["journal"])==1
            n=len(calls)
            for _ in range(5):
                await app.tick(wait=True)
            assert len(calls)==n
        finally:
            await app.close()
            await backend.close()
        app,backend=await app_for(tmp_path,infer)
        try:
            app.configure(background_reasoning=True)
            app.store.emit(CognitiveEvent("user","stagnation",{"text":"新しい値があります","session_id":row_id}))
            for _ in range(4):
                await app.tick(wait=True)
            assert len(calls)==n and len(receipts(app.store,session_id=row_id))==2
            await import_file(app,tmp_path,handoff,json.dumps({"note":"紫外線計校正係数の再測定値から中央値を求める",
                                                             "values":[3,7,14]},ensure_ascii=False))
            for _ in range(14):
                await app.tick(wait=True)
            row=app.store.get("operational",row_id)
            found=dict(receipts(app.store,session_id=row_id))
            resume_id,resumed=next((k,r) for k,r in found.items() if r["category"]=="source_bound_resume")
            assert sum(r["category"]=="source_bound_resume" for r in found.values())==1
            assert resumed["parked_receipt"] in found and found[resumed["parked_receipt"]]["status"]=="parked"
            assert resumed["source"]["sha256"]
            observed,=[r for r in found.values() if r["category"]=="isolated_outcome"]
            assert observed["output_hash"]==digest([7]) and observed["adopted_source_receipt"]==resume_id
            assert observed["scope"]=="reproduced_output_not_real_world_outcome"
            assert len(row["resumptions"])==1
            assert app.store.identity()==ident and app.store.genome()==original
            assert app.store.get("episodes",memory)
            assert any(x["id"]==resume_id for x in sample(app)["activities"]["typed_recovery_receipts"])
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_provider_retry_and_passive_wait_are_not_repeat_stagnation(tmp_path):
    async def go():
        requests=[]
        def infer(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            focus=packet["session"]["focus"]
            requests.append(focus)
            if focus=="paused.txt":
                return response('{"partial":',650,2048,"length")
            return server(assessment("wait"))
        app,b=await app_for(tmp_path,infer)
        try:
            await import_file(app,tmp_path,"paused.txt","The independent environment record could not be opened.")
            await import_file(app,tmp_path,"other.txt","No new evidence has been observed yet.")
            app.configure(background_reasoning=True)
            for _ in range(12):
                await app.tick(wait=True)
            rows=dict(session.rows(app.store))
            row_id=next(key for key,r in rows.items() if r["seed"]["label"]=="paused.txt")
            errors=[r for _,r in receipts(app.store,session_id=row_id)]
            assert errors and {e["status"] for e in errors}=={"paused","retry_scheduled"}
            assert all(e["category"]=="technical_retry" and e["failure_kind"]=="generation_incomplete" for e in errors)
            assert requests.count("paused.txt")==2
            assert any(e["category"]=="passive_wait" for _,e in receipts(app.store))
            assert all(e["category"]!="prior_method_blocked" for _,e in receipts(app.store))
            counts=session_policy.advisory_pressure(rows[row_id])
            assert counts["technical_or_execution_failure"]==2
            assert counts["repeat_or_unchanged"]==0
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())



def test_unassessed_search_is_not_a_technical_failure_or_new_penalty():
    row={"journal":[{"kind":"retrieval","status":"records_retrieved_unassessed"}]}
    pressure=session_policy.advisory_pressure(row)
    assert pressure["pending_retrieval_assessment"]==1
    assert pressure["technical_or_execution_failure"]==0 and session_policy.stalls(row)==0
