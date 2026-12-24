import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from eva.cognition import citation_diagnostics as trace, session
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


def test_enabled_disabled_and_unwritable_keep_actual_citation_and_search_identical(
        tmp_path, monkeypatch):
    async def run(path, mode):
        path.mkdir()
        if mode == "off":
            monkeypatch.delenv(trace.FLAG, raising=False)
        else:
            monkeypatch.setenv(trace.FLAG, "1")
        logfile = path / trace.FILENAME
        if mode == "unwritable":
            logfile.mkdir()
        received = []
        quote = "humidity factor is 0.87"
        def handle(req):
            packet = json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet["session"]["focus"] != "survey.txt":
                return server(assessment("wait"))
            received.append(sorted(r["id"] for r in packet["sources"]))
            source = next((r["id"] for r in packet["sources"] if r["file"] == "factor.txt"), "")
            plan = {"terms": ["humidity factor"], "scope": "documents", "files": ["factor.txt"]}
            if len(received) == 1:
                return server(assessment("recall", search_plan=plan))
            if len(received) == 2:
                assert source
                return server(assessment("recall", source=source, quote="not in original",
                                         search_plan={**plan, "terms":["nonexistent passage"]}))
            return server(assessment("wait", source=source, quote=quote))

        app, backend = await app_for(path, handle)
        try:
            await import_file(app,path,"survey.txt","校正条件は別ファイルに記録された。")
            await import_file(app,path,"factor.txt",quote+"; sealed chamber.")
            app.workspace.bandit.random=np.random.default_rng(88)
            app.configure(background_reasoning=True)
            for _ in range(18):
                await app.tick(wait=True)
            row=next(r for _,r in session.rows(app.store) if r["seed"]["label"]=="survey.txt")
            interp=[(e["status"],e["citation"]) for e in row["journal"] if e["kind"]=="interpretation"]
            searches=[e["status"] for e in row["journal"] if e["kind"]=="retrieval_assessment"]
            assert row["state"]=="waiting"
            assert interp==[("unbound_proposal","not_provided"),("unbound_proposal","invalid_quote_mismatch"),
                            ("provisional_grounded","exact")]
            # The empty second search added nothing, but the third turn's
            # grounded citation of the prior source is recorded as
            # progress (session_search.assessment semantics); it is not
            # "no_new_information", which is reserved for an empty search
            # with no grounded interpretation.
            assert searches==["no_source_bound_assessment",
                              "interpretation_on_prior_source_after_empty_search"]
            if mode=="off":
                assert not logfile.exists()
            elif mode=="on":
                records=[json.loads(l) for l in logfile.read_text().splitlines()]
                own=[e for e in records if e["session_id"]==row["id"]]
                reqs={e["request_id"]:e for e in own if e["kind"]=="reason_inference"}
                final=[e for e in own if e["kind"]=="citation_assessment"]
                assert len(final)==len(reqs)==3
                for i,event in enumerate(final):
                    request=reqs[event["request_id"]]
                    assert event["reason_call"]==request["reason_call"]
                    assert event["sent_citation_ids"]["sources"]==received[i]
                    assert request["sent_to_provider"] is True
                    assert event["citation"]==interp[i][1]
                assert final[0]["search_assessment"] is None
                assert final[1]["submitted"]["quote"]=="not in original"
                assert final[1]["rejection_code"]=="invalid_quote_mismatch"
                assert final[1]["search_assessment"]["assessment"]==searches[0]
                assert final[2]["bound_source_id"]==final[2]["submitted"]["source"]
                assert final[2]["rejection_code"] is None
                assert final[2]["search_assessment"]["assessment"]==searches[1]
                assert final[1]["search_assessment"]["attempt_id"]!=final[2]["search_assessment"]["attempt_id"]
            return interp, searches, received
        finally:
            await app.close()
            await backend.close()

    async def compare():
        baseline=await run(tmp_path/"off","off")
        assert await run(tmp_path/"on","on")==baseline
        assert await run(tmp_path/"bad","unwritable")==baseline
    asyncio.run(compare())


def test_split_phase_metadata_uses_only_current_attempt_and_never_marks_unsent(tmp_path):
    path=tmp_path/trace.FILENAME
    recorder=trace.Trace(path)
    row={"id":"s", "reason_calls":2}
    recorder.inference(row,"select-id","select",[{"http_request_started":True,
                      "wire_record_ids":{"sources":["S1"]},"status":"decoded"}],{})
    recorder.inference(row,"refused-id","complete",[{"http_request_started":False,
                      "wire_record_ids":{"sources":["S2"]},"error":"PromptBudgetExceeded"}],{"sources":{"S2"}})
    recorder.inference(row,"complete-id","complete",[
        {"http_request_started":True,"retry_index":0,"wire_record_ids":{"sources":["S3"]}},
        {"http_request_started":True,"retry_index":1,"wire_record_ids":{"sources":["S4"]}}],{"sources":{"S3"}})
    a,b,c=[json.loads(line) for line in path.read_text().splitlines()]
    assert a["sent_citation_ids"]["sources"]==["S1"]
    assert b["sent_to_provider"] is False and b["sent_citation_ids"]["sources"]==[]
    assert c["sent_citation_ids"]["sources"]==["S4"]
    assert recorder.last["request_id"]=="complete-id"
    assert c["router_attempt"]==2 and c["retry_index"]==1
