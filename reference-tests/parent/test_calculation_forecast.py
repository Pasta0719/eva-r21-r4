"""Optional calculation forecast: real subprocesses with a mocked local model."""
import asyncio
import json

import pytest

from eva.cognition import calculation_forecast as forecast, session
from eva.gui.observation import sample
from eva.kernel import digest
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server

MISSING=object()
DOC={"series":[2,8,11],"left":2,"right":9}


def rows(app,kind="calculation_forecast"):
    return app.store.rows("operational",12,kind=kind)


def handler(requests,proposed=MISSING,*,boolean=False,repeat=False):
    def infer(req):
        wire=json.loads(req.content)
        packet=json.loads(wire["messages"][-1]["content"])
        requests.append((packet,wire.get("response_format",{})))
        if packet["cognition_stage"]=="calculate":
            mapped={v["ref"].rsplit(".",1)[1]:v["ref"] for v in packet["variables"] if "." in v["ref"]}
            steps=([{"op":"lt","args":[mapped["left"],mapped["right"]]}] if boolean else
                   [{"op":"median","args":[mapped["series"]]}])
            return server({"steps":steps,**({"forecast":proposed} if proposed is not MISSING else {})})
        n=sum(p["cognition_stage"]=="reason" for p,_ in requests)
        if n==1 or (repeat and n==2):
            return server(assessment("calculate",calculation_goal=(
                "右の値が大きいかを照合する" if boolean else "中央値を求める")
                + ("。これをもう一度確認する" if n==2 else "")))
        return server(assessment("wait"))
    return infer


async def queue(app,tmp_path,enabled):
    await import_file(app,tmp_path,"sample.json",json.dumps(DOC))
    app.configure(background_reasoning=True,record_calculation_forecasts=enabled)
    await app.tick(wait=True)


@pytest.mark.parametrize(("forecasted","boolean","actual","expected_diff"),[
    ("6",False,8,2), (False,True,True,None),
])
def test_forecast_committed_before_each_worker_and_linked_after(tmp_path,monkeypatch,forecasted,boolean,actual,expected_diff):
    async def go():
        requests=[]
        app,b=await app_for(tmp_path,handler(requests,forecasted,boolean=boolean))
        real=session.evaluate_worker
        before=[]
        async def witness(programs,inputs,skills,scratch):
            ident,proposal=rows(app)[0]
            pending=session.rows(app.store)[0][1]["pending"]
            assert pending["running"] and pending["forecast_id"]==ident
            assert proposal["phase"]=="committed_before_worker"
            assert "forecast" not in session.rows(app.store)[0][1]["journal"][-1]["plan"]
            assert proposal["binding"]["program_hash"]==digest(programs[0])
            assert not rows(app,"calculation_forecast_comparison")
            before.append(ident)
            return await real(programs,inputs,skills,scratch)
        monkeypatch.setattr(session,"evaluate_worker",witness)
        try:
            await queue(app,tmp_path,True)
            await app.tick(wait=True)
            await app.tick(wait=True)
            proposal_id,proposal=rows(app)[0]
            assert before==[proposal_id,proposal_id]
            _,compared=rows(app,"calculation_forecast_comparison")[0]
            assert compared["status"]=="compared" and compared["comparison"]=="different"
            assert compared.get("absolute_difference")==expected_diff
            assert compared["output_hash"]==digest([actual])
            assert app.store.get("operational",compared["measured_receipt"])["category"]=="isolated_outcome"
            assert all("forecast" not in p for p,_ in requests) and len(requests)==3
            assert proposal_id not in json.dumps(requests)
            frame=sample(app)["activities"]
            assert frame["calculation_forecasts"][0]["id"]==proposal_id
            assert frame["calculation_forecast_comparisons"][0]["comparison"]=="different"
            assert not app.store.rows("events",12,event_type="prediction_error")
            assert not app.store.db.execute("SELECT 1 FROM sync_events WHERE row_id=?",(proposal_id,)).fetchone()
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


@pytest.mark.parametrize(("enabled","proposed"),[(False,MISSING),(True,MISSING),(True,"6 units"),(True,True),(True,"NaN")])
def test_default_or_missing_invalid_prediction_does_not_block_calculation(tmp_path,enabled,proposed,monkeypatch):
    async def go():
        observed_schemas=[]
        real=session.infer
        async def inspect(app,row,stage,packet,instructions,schema,**params):
            if stage=="calculate":
                observed_schemas.append(schema)
            return await real(app,row,stage,packet,instructions,schema,**params)
        monkeypatch.setattr(session,"infer",inspect)
        requests=[]
        app,b=await app_for(tmp_path,handler(requests,proposed))
        try:
            await queue(app,tmp_path,enabled)
            await app.tick(wait=True)
            assert not rows(app) and not rows(app,"calculation_forecast_comparison")
            results=[r for r in session.rows(app.store)[0][1]["journal"] if r["kind"]=="measured_result"]
            assert results and results[0]["outputs"]==[8]
            assert len(requests)==2
            if not enabled:
                assert observed_schemas==[session.ARGUMENTS]
            else:
                assert "forecast" in observed_schemas[0]["properties"]
                assert "forecast" not in observed_schemas[0]["required"]
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


@pytest.mark.parametrize(("condition","reason"),[
    ("source","state_or_sources_changed"),
    ("receipt","incompatible_or_changed_forecast_binding"),
    ("replay","isolated_result_not_reproducible"),
])
def test_changed_source_receipt_or_worker_cannot_score_forecast(tmp_path,monkeypatch,condition,reason):
    async def go():
        requests=[]
        app,b=await app_for(tmp_path,handler(requests,8))
        real=session.evaluate_worker
        count=0
        async def interfere(programs,inputs,skills,scratch):
            nonlocal count
            answer=await real(programs,inputs,skills,scratch)
            count+=1
            if count==1 and condition=="source":
                key,doc=app.store.rows("observed_documents",1)[0]
                app.store.put("observed_documents",key,{**doc,"sha256":"different"})
            if count==1 and condition=="receipt":
                key,proposal=rows(app)[0]
                app.store.put("operational",key,{**proposal,"value":2})
            if count==2 and condition=="replay":
                answer=[{**answer[0],"outputs":[10]}]
            return answer
        monkeypatch.setattr(session,"evaluate_worker",interfere)
        try:
            await queue(app,tmp_path,True)
            await app.tick(wait=True)
            _,compared=rows(app,"calculation_forecast_comparison")[0]
            assert compared["status"]=="unscored" and compared["reason"]==reason
            assert "comparison" not in compared and "output_hash" not in compared
            assert count==2
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_interrupted_forecast_stays_unscored_after_database_reopen(tmp_path,monkeypatch):
    async def go():
        requests=[]
        app,b=await app_for(tmp_path,handler(requests,8))
        real=session.evaluate_worker
        started=[]
        async def cut(*args):
            started.append(True)
            raise asyncio.CancelledError
        monkeypatch.setattr(session,"evaluate_worker",cut)
        try:
            identity=app.store.identity()
            await queue(app,tmp_path,True)
            await app.tick(wait=True)
            ident,_=rows(app)[0]
            assert started==[True] and len(requests)==2
            assert not rows(app,"calculation_forecast_comparison")
        finally:
            await app.close()
            await b.close()
        monkeypatch.setattr(session,"evaluate_worker",real)
        app,b=await app_for(tmp_path,handler(requests,8))
        try:
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            _,compared=rows(app,"calculation_forecast_comparison")[0]
            assert compared["status"]=="unscored" and compared["forecast_id"]==ident
            assert compared["reason"]=="interrupted_before_reproducible_outcome"
            assert len(requests)==2 and app.store.identity()==identity
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_equivalent_already_observed_program_is_not_new_forecast(tmp_path):
    async def go():
        requests=[]
        app,b=await app_for(tmp_path,handler(requests,8,repeat=True))
        try:
            await queue(app,tmp_path,True)
            for _ in range(12):
                await app.tick(wait=True)
            row=session.rows(app.store)[0][1]
            assert any(e["status"]=="equivalent_execution" for e in row["journal"])
            assert len(rows(app))==len(rows(app,"calculation_forecast_comparison"))==1
            assert sum(p["cognition_stage"]=="calculate" for p,_ in requests)==2
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())
