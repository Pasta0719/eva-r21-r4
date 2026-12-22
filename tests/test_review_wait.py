"""Real ordinary calculation, cold continuation child, simulated LAMQ."""
import asyncio
import json
import os

import httpx

from continuation_lamq import STOP_STATES
from continuation_runtime import run
from eva.app import EVA
from eva.cognition import observation_experience, session
from eva.learning import research_submission
from eva.learning.preview_model import restrict_model_before_start
from eva.preview_model_transport import MODEL
from test_cognition_session import assessment, import_file
from test_inquiry_phases import server
from test_prompt_budget import attach


def test_continue_reports_unreviewed_research_without_enrolling_it(tmp_path):
    tmp_path.chmod(0o700)
    database = tmp_path/"eva.sqlite"
    lab = tmp_path/"lab"
    lab.mkdir(mode=0o700)

    async def go():
        calls=[]
        def answer(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet.get("cognition_stage")=="calculate":
                [ref]=[v["id"] for v in packet["variables"] if v["id"].endswith(".series")]
                calls.append("compare")
                return server({"steps":[{"op":"map/abs","args":[ref]},{"op":"median","args":["@1"]}],
                    "baseline_steps":[{"op":"reverse","args":[ref]},{"op":"map/abs","args":["@1"]},
                                      {"op":"sort","args":["@2"]},{"op":"median","args":["@3"]}]})
            if any(row.get("paired_research") for row in packet.get("recent_outcomes",[])):
                calls.append("finish")
                return server(assessment("finish"))
            calls.append("calculate")
            return server(assessment("calculate",calculation_goal="Compare two methods over observed sensor readings"))
        app=EVA(database,lab,autonomous_research=True)
        backend=attach(app,answer,maximum=6144)
        app.configure(initiative=False,semantic_memory=False,background_reasoning=False)
        app.resources.pressure=lambda *_:.1
        try:
            await import_file(app,tmp_path,"sensor-readings.json",json.dumps({"series":[2,4,6]}))
            app.configure(background_reasoning=True)
            for _ in range(7):
                await app.tick(wait=True)
                if "finish" in calls:
                    break
            assert calls==["calculate","compare","finish"]
            [record]=app.store.rows("operational",5,kind=research_submission.KIND)
            assert research_submission.has_valid_local_submission(app.store)
            original=app.store.identity(),app.store.genome()
            [(src, _)]=app.store.rows("observed_documents",5)
            restrict_model_before_start(app)
            app.configure(background_enabled=True,background_reasoning=True,initiative=False,semantic_memory=False)
            # Simulate only earlier protected profile transfer; do not create a
            # grant, cohort, independent receipt, trial ledger or evaluator.
            with app.store.transaction():
                observation_experience.retain(app.store,"b"*64,"matched","synthetic_observation")
        finally:
            await app.close()
            await backend.close()
        database.chmod(0o600)
        identity=lambda p:[p.stat().st_dev,p.stat().st_ino]
        pin={"root":identity(tmp_path),"db":identity(database)}
        stopped=[]
        class SimulatedLAMQ(httpx.MockTransport):
            async def finish(self,status):
                assert status in STOP_STATES
                stopped.append(status)
        def handler(req):
            if req.method=="GET":
                return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192,
                    "structured_mode":"json_schema","capabilities":["chat","structured"]}]})
            if not req.url.path.endswith("/chat/completions"):
                return httpx.Response(404)
            wire=json.loads(req.content)
            raw=server(assessment("wait",reason="No new supported comparison"))
            if not wire.get("stream"):
                return raw
            msg=raw.json()["choices"][0]["message"]
            packet={"choices":[{"index":0,"delta":{"content":msg["content"]},"finish_reason":"stop"}]}
            return httpx.Response(200,headers={"content-type":"text/event-stream"},
                content="data: "+json.dumps(packet)+"\n\ndata: [DONE]\n\n")

        await run(tmp_path,pin,10,SimulatedLAMQ(handler))
        assert stopped==["valid_local_research_submission"]
        assert not list(tmp_path.glob("eva.sqlite-*"))
        app=EVA(database,lab,autonomous_research=True)
        try:
            assert (app.store.identity(),app.store.genome())==original
            assert app.store.get("operational",record[0])==record[1]
            assert not app.store.rows("skills",1)
            proof=app.store.get("operational","preview_continuation_lifecycle")
            assert proof["requested_stop"]==stopped[0]
            # Later revocation invalidates the intake without altering the
            # original proposal or giving it a rejection disposition.
            doc=app.store.get("observed_documents",src)
            app.store.put("observed_documents",src,{**doc,"cognition_reply_request":"revoked-scope"})
            assert not research_submission.has_valid_local_submission(app.store)
            assert app.store.get("operational",record[0])==record[1]
        finally:
            await app.close()
        await run(tmp_path,pin,10,SimulatedLAMQ(handler))
        assert stopped==["valid_local_research_submission","evidence_wait"]
        assert not list(tmp_path.glob("eva.sqlite-*"))
    mask=os.umask(0o077)
    try:
        asyncio.run(go())
    finally:
        os.umask(mask)
