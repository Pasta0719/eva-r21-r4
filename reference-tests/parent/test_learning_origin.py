"""The default controller uses independently reproduced local reports, not event prose."""
import asyncio
import json
from dataclasses import replace

from eva.cognition import learning_origin, session
from eva.evolution import initial_tasks
from eva.kernel import CognitiveEvent
from test_cognition_session import app_for, assessment
from test_inquiry_phases import server


def task():
    base=next(initial_tasks())
    return replace(base,description="PRIVATE_OPERATOR_LEARNING_INSTRUCTIONS",
                   holdout=[(9876,1.75*9876**2+11),*base.holdout])


def recorded(store):
    return store.rows("events",1,event_type="learning_result")[0]


def test_normal_tick_resumes_queued_independent_result_exactly_once(tmp_path):
    async def go():
        packets=[]
        def infer(request):
            packet=json.loads(json.loads(request.content)["messages"][-1]["content"])
            packets.append(packet)
            return server(assessment("finish",reason="限定的な学習結果を記録"))
        app,backend=await app_for(tmp_path,infer)
        try:
            result=await app.evolution.improve(task())
            assert result["status"]=="adopted"
            event_id,event=recorded(app.store)
            await app.tick(wait=True)
            saved=app.store.get("events",event_id)
            assert saved["status"]==learning_origin.QUEUED
            assert not packets and not session.rows(app.store)
        finally:
            await app.close()
            await backend.close()
        app,backend=await app_for(tmp_path,infer)
        try:
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            assert len(packets)==1
            packet,=packets
            summary=packet["verified_learning_summary"]
            assert summary["status"]=="independent_exact_holdout_adopted"
            assert summary["case_count"]==len(task().holdout)
            assert summary["adoption_generation"]==result["generation"]
            assert "PRIVATE_OPERATOR" not in json.dumps(packet) and "9876" not in json.dumps(
                {k:v for k,v in packet.items() if k not in {"session","current_eva","verified_learning_summary"}})
            assert packet["available_actions"]==["wait","finish","switch"]
            assert packet["sources"]==packet["memories"]==[]
            row_id,row=session.rows(app.store)[0]
            assert row["state"]=="finished"
            proof=app.store.get("operational",learning_origin.CLAIM+summary["evaluation_id"])
            assert proof=={"turn":row_id,"event":event_id}
            assert app.store.get("events",event_id)["reason"]=="learning_event_admitted"
            # Direct replay of an accepted queue record plus a byte-for-byte
            # event clone with another id must not reopen the model.
            app.store.put("events",event_id,{**event,"status":"pending"})
            clone=app.store.emit(CognitiveEvent("laboratory","learning_result",
                event["content"],provenance=event["provenance"]))
            await app.tick(wait=True)
            assert app.store.get("events",event_id)["reason"]=="learning_event_duplicate_evaluation"
            assert app.store.get("events",clone)["reason"]=="learning_event_no_local_commit"
            assert len(packets)==len(session.rows(app.store))==1
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_normal_tick_rejects_changed_report_and_unauthorized_event(tmp_path):
    async def go():
        packets=[]
        app,backend=await app_for(tmp_path,lambda req:packets.append(req) or server(assessment("finish")))
        try:
            await app.evolution.improve(task())
            event_id,event=recorded(app.store)
            proof=app.store.get("operational",learning_origin.COMMIT+event_id)
            assessment_row=app.store.get("experiments",proof["experiment"])
            app.store.put("experiments",proof["experiment"],{**assessment_row,"passed":False})
            human=app.store.emit(CognitiveEvent("human","learning_result",event["content"]))
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            assert app.store.get("events",event_id)["reason"]=="learning_event_no_independent_exact_holdout"
            assert app.store.get("events",human)["reason"]=="learning_event_not_local_laboratory"
            assert not packets and not session.rows(app.store)
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_session_origin_cannot_requeue_its_own_learning_result(tmp_path):
    async def go():
        packets=[]
        app,backend=await app_for(tmp_path,lambda req:packets.append(req) or server(assessment("finish")))
        try:
            parent=session.new(app,{"table":"cognition_branch","record":"fixture","label":"existing",
                                    "content":"fixture","experience":"","refs":[],"depth":1})
            session.save(app.store,parent,state="waiting")
            assert (await app.evolution.improve(task(),cognition_origin=parent["id"]))["status"]=="adopted"
            event_id,_=recorded(app.store)
            app.configure(background_reasoning=True)
            for _ in range(3):
                await app.tick(wait=True)
            assert app.store.get("events",event_id)["reason"]=="learning_event_already_handled_by_parent_session"
            assert not packets
            assert [r["id"] for _,r in session.rows(app.store)]==[parent["id"]]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_partial_commit_is_rejected_not_a_tick_fault(tmp_path):
    async def go():
        app,backend=await app_for(tmp_path,lambda _:server(assessment("finish")))
        try:
            event=CognitiveEvent("laboratory","learning_result",{"text":"looks verified"})
            event_id=app.store.emit(event)
            app.store.put("operational",learning_origin.COMMIT+event_id,
                          {"event_hash":learning_origin._hash_event(event.record())})
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            assert app.store.get("events",event_id)["reason"]=="learning_event_malformed_local_evidence"
            assert not session.rows(app.store)
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
