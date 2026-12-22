"""A real normal tick + two DSL subprocesses; only model decisions are mocked."""
import asyncio
import json

import pytest

from eva.app import EVA
from eva.cognition import prediction_origin as bridge, session
from eva.kernel import CognitiveEvent, digest
from test_calculation_forecast import DOC
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
from test_prompt_budget import attach


class Model:
    def __init__(self,forecast=6,*,boolean=False):
        self.requests=[]
        self.visits={}
        self.forecast=forecast
        self.boolean=boolean
        self.reflection_action="finish"

    def __call__(self,req):
        wire=json.loads(req.content)
        payload=json.loads(wire["messages"][-1]["content"])
        self.requests.append(payload)
        if "verified_prediction_summary" in payload:
            return server({"action":self.reflection_action,"reflection":"保存された条件だけの差として保留する。"})
        if payload["cognition_stage"]=="calculate":
            locators={v["ref"].rsplit(".",1)[-1]:v["ref"] for v in payload["variables"]}
            step=(dict(op="lt",args=[locators["left"],locators["right"]]) if self.boolean else
                  dict(op="median",args=[locators["series"]]))
            return server({"steps":[step],**({"forecast":self.forecast} if self.forecast is not None else {})})
        key=payload["session"]["id"]
        self.visits[key]=self.visits.get(key,0)+1
        return server(assessment("calculate",calculation_goal="保存値を集計する") if self.visits[key]==1 else assessment("wait"))

    @property
    def reflections(self):
        return [r for r in self.requests if "verified_prediction_summary" in r]


async def measure_first(app,path,*,review=True,record=True):
    await import_file(app,path,"PRIVATE-INTERNAL-SAMPLE.json",json.dumps(DOC))
    app.configure(background_reasoning=True,record_calculation_forecasts=record,**{bridge.SETTING:review})
    await app.tick(wait=True)
    await app.tick(wait=True)
    return session.rows(app.store)[0][1]


def events(app):
    return app.store.rows("events",20,event_type="prediction_error")


def reflections(app):
    return [r for _,r in session.rows(app.store) if r["seed"]["table"]==bridge.TABLE]


def reopen(path,model):
    app=EVA(path/"eva.db",path/"lab")
    b=attach(app,model,maximum=6144)
    b.generation_timeout=360
    app.resources.pressure=lambda *_:.1
    return app,b


@pytest.mark.parametrize("value,boolean,kind",[(6,False,"num"),(False,True,"bool")])
def test_verified_mismatch_enters_normal_subordinate_specialist_after_reopen(tmp_path,monkeypatch,value,boolean,kind):
    async def go():
        model=Model(value,boolean=boolean)
        app,b=await app_for(tmp_path,model)
        local_workers=[]
        real=session.evaluate_worker
        async def worker(programs,inputs,skills,scratch):
            assert len(app.store.rows("operational",8,kind="calculation_forecast"))==1
            local_workers.append(digest(programs[0]))
            return await real(programs,inputs,skills,scratch)
        monkeypatch.setattr(session,"evaluate_worker",worker)
        try:
            app.perception.configure("files",False)
            assert app.perception.revisions["files"]==1
            original=await measure_first(app,tmp_path)
            [(event_id,event)]=events(app)
            assert len(local_workers)==2 and local_workers[0]==local_workers[1]
            assert event["status"]=="pending" and event["_local_experience"] is True
            assert not reflections(app) and len(model.requests)==2
            identity=app.store.identity()
        finally:
            await app.close(); await b.close()
        app,b=reopen(tmp_path,model)
        try:
            assert app.perception.revisions["files"]==0
            await app.tick(wait=True)  # the still-ready originating session gets the next slot
            assert not model.reflections and app.store.get("operational",original["id"])["state"]=="waiting"
            assert app.store.get("events",event_id)["status"]==bridge.QUEUED
            protected={t:app.store.rows(t,30) for t in ("goals","knowledge_claims","skills","learning_results","learning_policies")}
            await app.tick(wait=True)
            [result]=reflections(app)
            assert result["state"]=="finished" and result["reason_calls"]==1
            assert result["dispatch_selection"]["policy"]=="contextual_thompson"
            assert result["journal"][-1]["status"]=="provisional_interpretation_not_evidence"
            [packet]=model.reflections
            assert set(packet)=={"verified_prediction_summary","current_eva","available_actions","cognition_stage","specialists"}
            assert set(packet["current_eva"])=={"principle"}
            assert packet["specialists"]["prediction"] is True and packet["available_actions"]==["wait","finish"]
            assert packet["verified_prediction_summary"]=={"status":"verified_reproducible_calculation_mismatch",
                        "output_type":kind,"source_count":1,"scope":bridge.SUMMARY_SCOPE}
            encoded=json.dumps(packet)
            assert not any(x in encoded for x in ("PRIVATE-INTERNAL",event_id,original["id"],"series","forecast_id","actual","operands"))
            for _ in range(3):
                await app.tick(wait=True)
            assert len(events(app))==len(reflections(app))==len(model.reflections)==1 and len(local_workers)==2
            assert app.store.identity()==identity and all(protected[t]==app.store.rows(t,30) for t in protected)
            assert not app.store.db.execute("SELECT 1 FROM sync_events WHERE row_id IN (?,?)",(event_id,result["id"])).fetchone()
        finally:
            await app.close(); await b.close()
    asyncio.run(go())


@pytest.mark.parametrize("mode",["equality","record_only","reflection_only","changed_permission","restore_permission",
                                  "same_state_permission","tampered","legacy"])
def test_no_candidate_for_default_equal_stale_or_nonlocal(tmp_path,monkeypatch,mode):
    async def go():
        model=Model(None if mode=="reflection_only" else 8 if mode in {"equality","legacy"} else 6)
        app,b=await app_for(tmp_path,model)
        real=session.evaluate_worker
        calls=0
        async def worker(*args):
            nonlocal calls
            local=await real(*args)
            calls+=1
            if calls==1 and mode=="changed_permission":
                app.perception.configure("files",False)
            elif calls==1 and mode in {"restore_permission","same_state_permission"}:
                before=tuple(app.store.db.execute("SELECT body,updated FROM permissions WHERE id='files'").fetchone())
                if mode=="restore_permission":
                    app.perception.configure("files",True)
                app.perception.configure("files",False)
                after=tuple(app.store.db.execute("SELECT body,updated FROM permissions WHERE id='files'").fetchone())
                assert before[0]==after[0]
                if mode=="same_state_permission":
                    assert before==after  # Only the durable explicit-config epoch distinguishes this authorization change.
            return local
        monkeypatch.setattr(session,"evaluate_worker",worker)
        try:
            if mode in {"restore_permission","same_state_permission"}:
                app.perception.configure("files",False)
            await measure_first(app,tmp_path,review=mode!="record_only",record=mode!="reflection_only")
            if mode=="tampered":
                [(_,event)]=events(app)
                receipt=app.store.get("operational",bridge.SEEN+event["content"]["execution"])
                compare=app.store.get("operational",receipt["comparison"])
                app.store.put("operational",receipt["comparison"],{**compare,"output_hash":"fabricated"})
            elif mode=="legacy":
                with app.store.local_experience():
                    app.store.emit(CognitiveEvent(bridge.SOURCE,"prediction_error",{"execution":"fabricated","scope":bridge.SUMMARY_SCOPE},
                            provenance={"private":True,"local_document":True}))
                app.store.emit(CognitiveEvent("prediction","prediction_error",{"text":"legacy report","error":.8}))
            else:
                assert not events(app)
            for _ in range(4):
                await app.tick(wait=True)
            assert calls==2 and not reflections(app) and len(model.requests)==3
            assert all(r["status"]=="processed" for _,r in events(app))
            if mode=="legacy":
                assert {r["reason"] for _,r in events(app)}=={"prediction_event_missing_local_execution_seal","recorded_for_cognition_session"}
        finally:
            await app.close(); await b.close()
    asyncio.run(go())


@pytest.mark.parametrize("first",[6,8])
def test_repeated_actual_execution_in_another_session_never_creates_another_event(tmp_path,first,monkeypatch):
    async def go():
        model=Model(first)
        app,b=await app_for(tmp_path,model)
        executed=[]
        real=session.evaluate_worker
        async def worker(programs,*args):
            executed.append(digest(programs[0]))
            return await real(programs,*args)
        monkeypatch.setattr(session,"evaluate_worker",worker)
        try:
            primary=await measure_first(app,tmp_path)
            await app.tick(wait=True)
            assert app.store.get("operational",primary["id"])["state"]=="waiting"
        finally:
            await app.close(); await b.close()
        app,b=reopen(tmp_path,model)
        try:
            model.forecast=2  # Different prediction, exact same compilation and source snapshot.
            session.new(app,{"table":"cognition_branch","record":"new-separate-run","content":digest("new evaluation"),
                  "label":"独立の問いで同じ計算を行う","experience":"","depth":1,"refs":primary["refs"]})
            for _ in range(8):
                await app.tick(wait=True)
            assert len(executed)==4 and len(set(executed))==1
            comparisons=app.store.rows("operational",8,kind="calculation_forecast_comparison")
            assert len(comparisons)==2
            expected=int(first!=8)
            assert len(events(app))==len(reflections(app))==len(model.reflections)==expected
        finally:
            await app.close(); await b.close()
    asyncio.run(go())


@pytest.mark.parametrize("failure",["interrupted_pair","reopened_source_changed","reflected_action_invalid"])
def test_mismatch_reflection_disallows_stale_source_interruption_and_recursive_action(tmp_path,monkeypatch,failure):
    async def go():
        model=Model(6)
        app,b=await app_for(tmp_path,model)
        real=session.evaluate_worker
        calls=[]
        async def worker(*args):
            calls.append(1)
            if failure=="interrupted_pair" and len(calls)==2:
                raise asyncio.CancelledError
            return await real(*args)
        monkeypatch.setattr(session,"evaluate_worker",worker)
        try:
            await measure_first(app,tmp_path)
            if failure=="interrupted_pair":
                assert not events(app)
        finally:
            await app.close(); await b.close()
        app,b=reopen(tmp_path,model)
        try:
            if failure=="reopened_source_changed":
                name,doc=app.store.rows("observed_documents",1)[0]
                app.store.put("observed_documents",name,{**doc,"sha256":"changed"})
            elif failure=="reflected_action_invalid":
                model.reflection_action="calculate"
            for _ in range(6):
                await app.tick(wait=True)
            assert len(calls)==2
            if failure=="interrupted_pair":
                assert not events(app) and not reflections(app)
                compare=app.store.rows("operational",8,kind="calculation_forecast_comparison")[0][1]
                assert compare["status"]=="unscored"
            elif failure=="reopened_source_changed":
                assert not reflections(app) and not model.reflections
                assert "stale" in events(app)[0][1]["reason"]
            else:
                [review]=reflections(app)
                assert review["state"]=="paused" and review["pending"] is None and review["reason_calls"]==1
                assert len(events(app))==len(model.reflections)==1 and not app.store.rows("goals",12)
        finally:
            await app.close(); await b.close()
    asyncio.run(go())


@pytest.mark.parametrize("presentation_only",[True,False])
def test_notification_updates_preserve_pending_but_runtime_enable_aba_does_not(tmp_path,presentation_only):
    async def go():
        model=Model()
        app,b=await app_for(tmp_path,model)
        try:
            await measure_first(app,tmp_path)
            [(event_id,event)]=events(app)
            summary,_=bridge.verify(app,event_id,event)
            assert summary is not None
            epoch=app.store.get("operational",bridge.SETTINGS_REVISION)["revision"]
            if presentation_only:
                app.configure(notification_style="silent",notification_interval=151)
                assert app.store.get("operational",bridge.SETTINGS_REVISION)["revision"]==epoch
            else:
                # The final effective settings are identical; the epoch must
                # catch the interruption instead of comparing only final JSON.
                prior=app.settings
                app.configure(background_reasoning=False)
                app.configure(background_reasoning=True)
                assert app.settings==prior
                assert app.store.get("operational",bridge.SETTINGS_REVISION)["revision"]==epoch+2
        finally:
            await app.close(); await b.close()
        app,b=reopen(tmp_path,model)
        try:
            await app.tick(wait=True)
            await app.tick(wait=True)
            assert len(model.reflections)==int(presentation_only)
            reason=app.store.get("events",event_id)["reason"]
            assert reason==("prediction_event_admitted" if presentation_only else
                            "prediction_event_evidence_stale_or_unverified")
        finally:
            await app.close(); await b.close()
    asyncio.run(go())
