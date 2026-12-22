"""Offline normal calculations with independent reference labels and mocked planning."""
import asyncio
from contextlib import closing, asynccontextmanager
import json
import sqlite3
import statistics

import pytest

from eva.cognition import center, route_lifecycle, route_outcomes, session, specialists, topology
from eva.kernel import digest
from test_method_inheritance import gates
from eva.cognition.route_trials import Case
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
from test_route_trials import frame


def transport(i):
    return Case(frame(i), {"Planning":{"Association":bool(i%2)}})


@asynccontextmanager
async def setup(tmp_path, readings, *, inherited=False):
    # The reference values stay outside the session, candidate, and provider.
    calls=[]
    sessions=[]
    def answer(req):
        packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
        if packet["cognition_stage"]=="calculate":
            var=next(v for v in packet["variables"] if v["type"]=="nums")
            op=var["ref"].split(".")[-1]
            calls.append(op)
            return server({"steps":[{"op":op,"args":[var["ref"]]}]})
        return server(assessment("calculate",calculation_goal="指定された統計量を計算する"))
    async def fixture(directory):
        branch,backend=await app_for(directory,answer)
        branch.configure(background_reasoning=True)
        async def close():
            await branch.close()
            await backend.close()
        return branch,close
    original,b=await app_for(tmp_path/"origin",answer)
    try:
        def changed(i):
            # Independently declared deliveries: previous links except
            # Association → Planning. Do not call the candidate to label them.
            if not inherited:
                return transport(i)
            meaning="tested" if i%3 else "non_independent"
            return Case(frame(i),{"Imagination":{"Association":bool(i%2)},
                                  "Reflection":{"Criticism":meaning},
                                  "Planning":{"Criticism":meaning,"Prediction":i%5,"Metacognition":i/100},
                                  "Learning":{"Reflection":i%4,"Curiosity":bool(i%2)}})
        baseline=()
        if inherited:
            original.evolution.register_task(gates("policy:cognition_edge"))
            original.configure(background_reasoning=True)
            await original.tick(wait=True)
            assert original.store.genome()["cognition_policy"]["edge_skill_id"]
            baseline=topology.EDGES
        review=await route_lifecycle.review(original.store,baseline,[changed(i) for i in (1,2,3)],
                                           [changed(i) for i in (13,16,19)],tmp_path/"lab")
        assert review["status"]=="shadow"
        for i,(operation,linked,other) in enumerate(readings):
            directory=tmp_path/str(i)
            directory.mkdir()
            with closing(sqlite3.connect(directory/"eva.db")) as to:
                original.store.db.backup(to)
            app,backend=await app_for(directory,answer)
            sessions.append((app,backend))
            for label,data in (("linked",linked),("other",other)):
                await import_file(app,directory,label+".json",json.dumps({operation:data}))
            graph=app.workspace.knowledge
            graph.connect(graph.concept("linked.json"),graph.concept("instrument transfer procedure"),
                          strength=.92,confidence=.95)
            app.configure(background_reasoning=True)
            for _ in range(2):
                seed=center._seed(app)
                row=session.new(app,seed)
                ctx=specialists.refresh(app,row,list(session.refs_for(app,row).values()))
                row=await session.step(app,session.save(app.store,row,specialist_context=ctx))
                assert row["stage"]=="calculate"
                if seed["label"]=="other.json":
                    app.store.put("goals","current-objective",{"status":"active","dependencies":[]})
                    session.save(app.store,row,goal_id="current-objective")
        yield [a for a,_ in sessions],fixture,calls,review["id"]
    finally:
        for app,backend in [*sessions,(original,b)]:
            await app.close()
            await backend.close()


DATA=(("median",[11,13,17],[4,7,22]),
      ("max",[21,25,32],[17,5,2]),
      ("sum",[3,7,4],[9,1,4]))


def test_two_arms_differ_on_actual_replayed_outcomes_with_opposite_and_neutral_controls(tmp_path):
    async def go():
        # A target linked to the graph, a target that is not, and a case
        # where different inputs happen to give the same acceptable result.
        criteria = (statistics.median(DATA[0][1]), max(DATA[1][2]), sum(DATA[2][2]))
        async with setup(tmp_path,DATA) as (apps,fixture,calls,review):
            snapshots=[(app.store.db.total_changes,app.store.genome(),app.store.identity()) for app in apps]
            pools=[(app,value,"num") for app,value in zip(apps,criteria)]
            result=await route_outcomes.reviewed_cohort(pools,fixture)
            assert result["activation_allowed"] is False and result["authority"]=="local_fixture_only"
            assert result["review_id"]==review and result["status"]=="controlled_comparison"
            assert result["control_count"]==6 and calls==["median"]*2+["max"]*2+["sum"]*2
            assert [r["gain"] for r in result["reports"]]==[1,-1,0]
            assert all(r["changed_choice"] and r["baseline"]["dsl_steps"]==r["candidate"]["dsl_steps"]==2
                       for r in result["reports"])
            assert result["baseline_matches"]==result["candidate_matches"]==2
            assert result["worsened"]==result["improved"]==result["unchanged"]==1
            assert snapshots==[(app.store.db.total_changes,app.store.genome(),app.store.identity()) for app in apps]
    asyncio.run(go())


def test_no_relabelled_duplicates_or_incomplete_cohort(tmp_path):
    async def go():
        async with setup(tmp_path,(DATA[0],("max",[11.,13.,17.],[15,90,51]))) as (apps,fixture,calls,_):
            for inputs,match in (([(apps[0],4,"num")],"invalid_route_cohort"),
                                  ([(a,4,"num") for a in apps],"repeated_inputs")):
                with pytest.raises(ValueError,match=match):
                    await route_outcomes.reviewed_cohort(inputs,fixture)
            assert not calls
    asyncio.run(go())


def test_unknown_or_absent_controls_cannot_be_dropped_and_rescored(tmp_path,monkeypatch):
    async def go():
        async with setup(tmp_path,DATA[:2]) as (apps,fixture,calls,_):
            pools=[(a,3,"num") for a in apps]
            original=session.step
            async def lose_evidence(app,row):
                after=await original(app,row)
                if len(calls)==1:
                    for key,_ in app.store.rows("operational",8,kind="cognition_stall_receipt",
                                                category="isolated_outcome",session_id=row["id"]):
                        app.store.delete("operational",key)
                return after
            monkeypatch.setattr(session,"step",lose_evidence)
            result=await route_outcomes.reviewed_cohort(pools,fixture)
            assert len(calls)==4 and result["activation_allowed"] is False
            assert result["status"]=="inconclusive_missing_controls" and "improved" not in result
    asyncio.run(go())


@pytest.mark.parametrize("change",("retirement","posterior","clone_retired","third_ready","transport_overlap"))
def test_preflight_all_arms_and_refuse_drift_during_replay(tmp_path,change):
    async def go():
        async with setup(tmp_path,DATA[:2]) as (apps,fixture,calls,review):
            pools=[(a,3,"num") for a in apps]
            if change=="third_ready":
                row=next(iter(session.rows(apps[1].store)))[1]
                session.save(apps[1].store,row,stage="reason")
            if change=="transport_overlap":
                from eva.cognition.route_trials import _case_fingerprint
                row=next(iter(session.rows(apps[1].store)))[1]
                key=_case_fingerprint(Case(specialists.summarize(apps[1],row),{}))
                apps[1].store.put("operational",route_lifecycle.TRAINED+key,{"id":"other"})
            async def tamper(directory):
                clone,close=await fixture(directory)
                if change=="retirement":
                    assert route_lifecycle.retire(apps[1].store,review)
                elif change=="posterior":
                    clone.store.put("learning_policies","thompson:session:observed_documents:calculate",
                                    {"count":23})
                elif change=="clone_retired":
                    assert route_lifecycle.retire(clone.store,review)
                return clone,close
            match={"retirement":"origin_changed","posterior":"posterior_changed","clone_retired":"current_shadow",
                   "third_ready":"ready_document_pool","transport_overlap":"projection_already_used"}[change]
            with pytest.raises(ValueError,match=match):
                await route_outcomes.reviewed_cohort(pools,tamper)
            assert not calls
    asyncio.run(go())


def test_real_inherited_eight_edge_graph_not_equivalent_to_no_edges(tmp_path):
    async def go():
        async with setup(tmp_path,DATA[:2],inherited=True) as (apps,fixture,calls,review):
            result=await route_outcomes.reviewed_cohort([(apps[0],13,"num"),(apps[1],17,"num")],fixture)
            assert result["review_id"]==review and len(calls)==4
            assert result["baseline_hash"]==digest(topology.EDGES)
            assert result["candidate_hash"]==digest(tuple(e for e in topology.EDGES if e!=("Association","Planning")))
            assert result["unchanged"]==2
            assert all(not item["changed_choice"] for item in result["reports"])
            assert result["activation_allowed"] is False
    asyncio.run(go())


@pytest.mark.parametrize("change",["new_scope","clone_scope","goals","offline_transport"])
def test_unbound_source_or_incorrect_execution_context_rejected(tmp_path,change):
    async def go():
        async with setup(tmp_path,DATA[:2]) as (apps,fixture,calls,_):
            def scope(app):
                k,doc=app.store.rows("observed_documents",1)[0]
                app.store.put("observed_documents",k,{**doc,"cognition_reply_request":"new"})
            if change=="new_scope":
                scope(apps[1])
            async def tamper(directory):
                clone,close=await fixture(directory)
                if change=="clone_scope":
                    scope(clone)
                elif change=="goals":
                    clone.store.put("goals","current-objective",{"status":"abandoned","dependencies":[]})
                elif change=="offline_transport":
                    clone.registry.backends.clear()
                return clone,close
            with pytest.raises(ValueError,match="indexed_sources|preconditions_changed|offline_provider|stale_specialist_context"):
                await route_outcomes.reviewed_cohort([(a,13,"num") for a in apps],tamper)
            assert not calls
    asyncio.run(go())

@pytest.mark.parametrize("change", ("revision", "source_ids", "clone_revision"))
def test_refuses_stale_context_before_any_calculation_without_refreshing_origin(tmp_path,change):
    async def go():
        async with setup(tmp_path,DATA[:2]) as (apps,fixture,calls,_):
            def stale(app):
                row=next(r for _,r in session.rows(app.store) if r["seed"]["label"]=="linked.json")
                active=row["specialist_context"]
                stale_ctx={**active,"attention":active["direct"]}
                if change=="source_ids":
                    stale_ctx["source_ids"]=["previous_document"]
                else:
                    stale_ctx["revision"]="0"*64
                session.save(app.store,row,specialist_context=stale_ctx)
                return row["id"],active
            if change!="clone_revision":
                session_id,active=stale(apps[1])
            async def tamper(directory):
                branch,close=await fixture(directory)
                if change=="clone_revision":
                    stale(branch)
                return branch,close
            changes=[a.store.db.total_changes for a in apps]
            with pytest.raises(ValueError,match="stale_specialist_context"):
                await route_outcomes.reviewed_cohort([(a,0,"num") for a in apps],tamper)
            assert not calls
            assert changes==[a.store.db.total_changes for a in apps]
            if change=="revision":
                # This is a repairable state normal dispatch refreshes, not
                # an unavailable document or completed cognition path.
                session.next_session(apps[1])
                assert apps[1].store.get("operational",session_id)["specialist_context"]==active
    asyncio.run(go())

def test_incomplete_legacy_fragments_are_not_specialist_evidence(tmp_path):
    async def go():
        async with setup(tmp_path,DATA[:2]) as (apps,_,calls,_):
            app=apps[0]
            row=next(r for _,r in session.rows(app.store))
            unchanged=specialists.summarize(app,row)
            malformed=[{"kind":"measured_result"},{"kind":"method_failure","status":None},
                       None,{"status":"reproduced"}]
            damaged=session.save(app.store,row,journal=[*row["journal"],*malformed])
            assert specialists.summarize(app,damaged)==unchanged
            assert app.store.get("operational",row["id"])["journal"]==damaged["journal"]
            assert not calls
    asyncio.run(go())
