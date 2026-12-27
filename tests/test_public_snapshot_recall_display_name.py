"""Reproduce a named recall miss after Daily's actual public-source ingestion."""
import asyncio

import pytest

from eva.app import EVA
from eva.daily import Daily
from eva.cognition import research_origin, session, session_search
from eva.kernel import digest
from eva.research import public_lane
from test_daily_desktop import workspace


@pytest.mark.parametrize("mode",["lines","terms","compare"])
@pytest.mark.parametrize("case",["long","short","collision","unlinked"])
def test_recall_uses_exact_visible_title_without_widening_scope(tmp_path,mode,case):
    async def run():
        directory=workspace(tmp_path)
        daily=Daily(directory)
        app=EVA(directory/"eva.db",directory/"experiments",daily=daily)
        daily.configure(app)
        app.resources.pressure=lambda *_:.1
        title="A long public study title " + ("exploring research snapshots " * 5)
        if case=="short": title="Short study title "
        required="independent replication threshold"
        source1=public_lane.source({"DOI":"10.1234/slong","title":[title+"First"],
                                   "abstract":"Earlier intro.\n"+required+" was 18."})
        source2=public_lane.source({"DOI":"10.1234/slong2","title":[title+"Second"],
                                   "abstract":"Other intro.\n"+required+" was 65."})
        source1=dict(source1,body="Earlier intro describes the baseline.\n"+required+" was 18.",
                     question_evidence="Earlier intro describes the baseline.")
        source2=dict(source2,body="Other intro describes a second baseline.\n"+required+" was 65.",
                     question_evidence="Other intro describes a second baseline.")
        try:
            daily.permit(True)
            for i,sources in enumerate(([source1,source2],) if case=="collision" else ([source1],[source2])):
                b={"epoch":daily.epoch,"query":f"source snapshot {i}","at":"fixture","sources":sources}
                daily.ingest(app,{"batches":[{**b,"id":digest(b)}]})
            key,event=next((k,e) for k,e in app.store.rows("events",event_type="research_followup")
                           if "snapshot 0" in e["content"]["question"])
            seed=research_origin.event_seed(app.store,key,event)
            # The first sent excerpt is already known. Ask for the raw second
            # line/new phrase using the literal filename EVA actually shows.
            row=session.new(app,seed)
            visible=session.packet_for(app,row,session.refs_for(app,row))[0]["sources"][0]["file"]
            assert len(visible)==95 if case!="short" else visible=="Short study title First"
            files=[visible] if case!="unlinked" else ["unlinked exact name"]
            cond=session_search.plan_for({"search_plan":{"scope":"documents","files":files,
                "terms":[] if mode=="lines" else ["independent replication","threshold"],
                "mode":mode,**({"lines":[2,2]} if mode=="lines" else {})}})
            row=session.save(app.store,row,stage="recall",action_calls=1,reasoning={"question":required},pending={
                "action":"recall","intent":"fixture", "model":"fixture","missing":required,
                "search_conditions":cond})
            final=await session._execute_plan(app,row)
            rec=next(e for e in final["journal"] if e["kind"]=="retrieval")
            if case in {"long","short"}:
                assert rec["status"]=="records_retrieved_unassessed", rec["search"]
                assert all(r["document_id"]==seed["origin_source_ids"][0] for r in final["refs"])
                assert any(required+" was 18." in r["text"] for r in final["refs"])
            else:
                assert not rec["retrieved"]
                expected="ambiguous_snapshot" if case=="collision" else None
                assert expected is None or any(e["reason"]==expected for e in rec["search"]["known_without_usable_excerpt"])
            assert not app.store.genome()["inherited_skill_ids"]
        finally:
            await app.close()
    asyncio.run(run())


def test_normal_daily_ticks_research_followup_and_requests_independent_material(tmp_path):
    import json
    import httpx
    from eva.cognition import independent_material
    from eva.daily import LAMQ, MODEL
    from test_cognition_session import assessment

    async def run():
        directory=workspace(tmp_path)
        daily=Daily(directory)
        app=EVA(directory/"eva.db",directory/"experiments",daily=daily)
        daily.configure(app)
        app.resources.pressure=lambda *_:.1
        app.configure(initiative=False,semantic_memory=False)
        topic="Public reading " + "long title "*15
        first="A calibration comparison describes the initial instrument."
        fresh="The calibration threshold used an independent reference."
        source=public_lane.source({"DOI":"10.1234/full-chain-normal","title":[topic],"abstract":first+" "+fresh})
        source={**source,"question_evidence":first}
        seen=[]

        def mock(request):
            if request.method=="GET":
                return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
            packet=json.loads(json.loads(request.content)["messages"][-1]["content"])
            if packet.get("budget_phase")=="select":
                # Mirror the completion choice below.
                rows=packet.get("sources",[])
                new=[s for r in rows for s in r.get("quote_spans",[]) if fresh in s["text"]]
                action=("recall" if not packet.get("pending_search_review") and not seen else
                        "prepare_learning" if new and packet.get("pending_search_review")
                        and "prepare_learning" in packet["available_actions"] else "wait")
                return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps({"action":action})},
                                                            "finish_reason":"stop"}]})
            result=assessment("wait")
            if packet.get("citation_mode"):
                rows=packet["sources"]
                new=[s for r in rows for s in r.get("quote_spans",[]) if fresh in s["text"]]
                if not packet.get("pending_search_review") and not seen:
                    seen.append("recall")
                    result=assessment("recall",source=rows[0]["quote_spans"][0]["id"],
                                      search_plan={"terms":["calibration threshold"],"scope":"documents","files":[rows[0]["file"]]})
                elif new and packet.get("pending_search_review") and "prepare_learning" in packet["available_actions"]:
                    seen.append("prepare_learning")
                    result=assessment("prepare_learning",source=new[0]["id"],missing="検証できる能力がない",
                        learning_task={"dataset":"threshold transform","operation":"測定値の表記を正規化する plan/1:claims",
                                       "input_type":"text","output_type":"text","criterion":"未知の測定値の表記",
                                       "collection":"独立の試験者に参照測定と分割を依頼する"})
                result.pop("quote")
            return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(result)},
                                                        "finish_reason":"stop"}]})

        try:
            app.registry.transports[LAMQ]=httpx.MockTransport(mock)
            await app.registry.refresh()
            daily.permit(True)
            b={"epoch":daily.epoch,"query":"calibration comparison","at":"fixture","sources":[source]}
            daily.ingest(app,{"batches":[{**b,"id":digest(b)}]})
            daily.permit(False)
            requests=[]
            for _ in range(14):
                await app.tick(wait=True)
                requests=[r for _,r in app.store.rows("operational",kind=independent_material.REQUEST)]
                if requests:
                    break
            assert seen==["recall","prepare_learning"]
            assert len(requests)==1 and requests[0]["status"]=="pending_independent_material", [(r["seed"]["table"], [(e["kind"],e.get("status"),e.get("citation"),e.get("diagnostics",[])[-1].get("schema_rule") if e.get("diagnostics") else None) for e in r["journal"]]) for _,r in session.rows(app.store)]
            row=app.store.get("operational",requests[0]["session"])
            e=next(x for x in row["journal"] if x["kind"]=="retrieval_assessment")
            assert e["status"]=="criterion_witnessed_provisional"
            assert e["provenance"]["quote"]==fresh
            # Non-taste wording outside the approved references, with
            # its evaluation method declared, is accepted under the
            # general evaluation family, so the session waits pending
            # (not held) for independent supply.
            assert row["reason"]=="pending_independent_material"
            assert requests[0]["task"]["criterion"]=="general/1:claims"
            assert requests[0]["task"]["criterion_original"]=="未知の測定値の表記"
            assert not app.store.genome()["inherited_skill_ids"]
        finally:
            await app.close()

    asyncio.run(run())


@pytest.mark.parametrize("expected",[True,False])
def test_retained_recall_runner_stops_without_new_scoped_papers(tmp_path,expected):
    import runpy
    from pathlib import Path
    runner=runpy.run_path(str(Path(__file__).resolve().parents[1]/"work"/"EVA"/"Replay-R4-Citation.py"))

    async def run():
        directory=workspace(tmp_path)
        daily=Daily(directory)
        app=EVA(directory/"eva.db",directory/"experiments",daily=daily)
        daily.configure(app)
        app.resources.pressure=lambda *_:.1
        a="A baseline description was already present."
        b="An unseen steady-state interval was documented."
        src=public_lane.source({"DOI":"10.1234/replay-followup","title":["Study "+"a long public title "*8],"abstract":a+" "+b})
        daily.permit(True)
        group={"epoch":daily.epoch,"query":"baseline description","at":"fixture",
               "sources":[{**src,"question_evidence":a}]}
        daily.ingest(app,{"batches":[{**group,"id":digest(group)}]})
        daily.permit(False)
        key,event=app.store.rows("events",event_type="research_followup")[0]
        row=session.new(app,research_origin.event_seed(app.store,key,event))
        row=session.save(app.store,row,reasoning={"question":"Choose the missing paper evidence."})
        cond=session_search.plan_for({"search_plan":{"scope":"documents","files":[row["refs"][0]["file"]],
            "terms":["steady-state interval" if expected else "absent keyword"]}})
        row=session.record(app.store,row,"retrieval",status="no_local_match",attempt="retained-test",
                           conditions=cond,search={"missing":"steady-state interval"},retrieved=[],memory_ids=[])
        try:
            end,summary=await runner["replay_saved_recall"](app,row)
            assert summary["recorded_status"]=="no_local_match"
            assert bool(summary["new_public_count"]) is expected
            assert end["journal"][-1]["kind"]=="retrieval"
            assert not end.get("independent_request")
            assert not app.store.genome()["inherited_skill_ids"]
        finally:
            await app.close()
    asyncio.run(run())
