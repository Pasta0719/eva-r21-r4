"""Frozen comparison of real normal-session work, with no deployment."""
import asyncio
import json
import statistics
from dataclasses import replace

import pytest

from eva.cognition import center, route_outcomes, session, specialists, topology
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
from test_method_inheritance import gates

NO_ROUTE=()
LINK=(("Association","Planning"),)
SEED=73


@pytest.mark.parametrize("authoritative",["current","archive"])
def test_route_selection_is_scored_on_both_replayed_isolated_outcomes(tmp_path,authoritative,monkeypatch):
    async def go():
        requests=[]
        def infer(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            requests.append(packet["cognition_stage"])
            if packet["cognition_stage"]=="calculate":
                v=next(v["ref"] for v in packet["variables"] if v["ref"].endswith(".readings"))
                return server({"steps":[{"op":"median","args":[v]}]})
            return server(assessment("calculate",calculation_goal="照合用の中央値"))
        measurements={"current":[10,13,17],"archive":[4,7,22]}
        # Predeclare the evaluation target from the test's synthetic measurement
        # dataset. Neither provider proposal nor route visibility supplies it.
        expected=statistics.median(measurements[authoritative])
        root,backend=await app_for(tmp_path/"origin",infer)
        try:
            files=tmp_path/"files"
            files.mkdir()
            for when,data in measurements.items():
                await import_file(root,files,when+".json",json.dumps({"readings":data}))
            graph=root.workspace.knowledge
            graph.connect(graph.concept("current.json"),graph.concept("independent instrument handbook"),
                          strength=.92,confidence=.95)
            root.configure(background_reasoning=True)
            candidates={}
            for _ in range(2):
                seed=center._seed(root)
                row=session.new(root,seed)
                frame=specialists.refresh(root,row,list(session.refs_for(root,row).values()))
                row=session.save(root.store,row,specialist_context=frame)
                row=await session.step(root,row)
                assert row["stage"]=="calculate" and "running" not in row["pending"]
                which=seed["label"].split(".",1)[0]
                if which=="archive":
                    # Independent fixture gives the archival calculation a
                    # preexisting active objective. Existing normal scoring
                    # puts it just ahead of the linked current-data candidate.
                    root.store.put("goals","archive-existing-goal",{"status":"active","dependencies":[]})
                    row=session.save(root.store,row,goal_id="archive-existing-goal")
                candidates[which]=row
            before=root.store.db.total_changes
            frozen=route_outcomes.freeze(root,list(candidates.values()))
            assert root.store.db.total_changes==before
            study=route_outcomes.preregister(frozen,NO_ROUTE,LINK,SEED,expected,"num")
            assert study.baseline_choice==candidates["archive"]["id"]
            assert study.candidate_choice==candidates["current"]["id"]
            assert root.store.db.total_changes==before
            async def fixture(directory):
                replay,provider=await app_for(directory,infer)
                replay.configure(background_reasoning=True)
                async def close():
                    await replay.close()
                    await provider.close()
                return replay,close

            observed={r["id"]:await route_outcomes.replay(study,root,r["id"],fixture)
                      for r in candidates.values()}
            assert root.store.db.total_changes==before
            assert all(observed[row["id"]].measured_value==statistics.median(measurements[label])
                       for label,row in candidates.items())
            result=route_outcomes.compare(study,observed)
            assert result["status"]=="controlled_comparison"
            assert result["gain"]==(1 if authoritative=="current" else -1)
            assert result["changed_choice"] is True and result["activation_allowed"] is False
            assert result["baseline"]["observed_matches"] is (authoritative=="archive")
            assert result["candidate"]["observed_matches"] is (authoritative=="current")
            other=statistics.median(measurements["archive" if authoritative=="current" else "current"])
            for changed in (replace(study,expected=other),
                            replace(study,baseline_choice=study.candidate_choice,candidate_choice=study.baseline_choice),
                            replace(study,seed=SEED+1),replace(study,candidate=NO_ROUTE)):
                with pytest.raises(ValueError,match="route_outcome_protocol_changed"):
                    route_outcomes.compare(changed,observed)

            selected=study.candidate_choice
            false_result={**observed,selected:replace(observed[selected],measured_value=observed[selected].measured_value+999)}
            with pytest.raises(ValueError,match="unverified_route_control"):
                route_outcomes.compare(study,false_result)

            async def wrong_objective(directory):
                branch,close=await fixture(directory)
                original=branch.store.get("operational",selected)
                # Replay starts with a genuinely modified run body but the
                # already recorded intent and history have been copied exactly.
                branch.store.put("operational",selected,{**original,"pending":{
                    **original["pending"],"objective":"Check ratio in another method"}})
                return branch,close
            call_count=len(requests)
            with pytest.raises(ValueError,match="route_replay_preconditions_changed"):
                await route_outcomes.replay(study,root,selected,wrong_objective)
            assert len(requests)==call_count

            actual_step=session.step
            async def without_receipt(branch,row):
                after=await actual_step(branch,row)
                for key,_ in branch.store.rows("operational",1,kind="cognition_stall_receipt",
                                                session_id=row["id"],category="isolated_outcome"):
                    branch.store.delete("operational",key)
                return after
            monkeypatch.setattr(session,"step",without_receipt)
            incomplete={**observed,selected:await route_outcomes.replay(study,root,selected,fixture)}
            assert route_outcomes.compare(study,incomplete)["status"]=="inconclusive_missing_reproduced_outcomes"
            if authoritative == "current":
                assert (await root.evolution.improve(gates("policy:cognition_edge")))["status"]=="adopted"
                snapshot = route_outcomes.freeze(root,list(candidates.values()))
                for subject in snapshot.subjects:
                    active = subject["item"]["topology"]
                    assert tuple((e["source"],e["target"]) for e in active["edges"]
                                 if e["enabled"]) == topology.EDGES
                unchanged=root.store.db.total_changes
                with pytest.raises(ValueError,match="route_outcome_baseline_not_active"):
                    route_outcomes.preregister(snapshot,NO_ROUTE,LINK,SEED,expected,"num")
                correct=route_outcomes.preregister(snapshot,topology.EDGES,LINK,SEED,expected,"num")
                assert correct.baseline==topology.EDGES
                assert root.store.db.total_changes==unchanged

        finally:
            await root.close()
            await backend.close()
    asyncio.run(go())
