"""Actual SQLite sessions and independent transport checks; model responses are mocked."""
import asyncio
import copy
import json

import pytest

from eva.cognition import route_lifecycle as lifecycle, session, session_policy, specialists
from eva.cognition.route_trials import Case
from eva.evolution import initial_tasks
from eva.memory import Store
from eva.observation_feed import attach, detach
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
from test_route_trials import frame


def cases(ids):
    return [Case(frame(i), {"Learning": {"Imagination": bool((i+1)%2)}}) for i in ids]


async def trial(store, tmp_path):
    return await lifecycle.review(store, (), cases((1,2,3)), cases((11,12,13)), tmp_path/"lab")


def test_normal_tick_reopens_trial_without_changing_model_or_bandit(tmp_path, monkeypatch):
    async def go():
        packets=[]
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            packets.append(packet)
            return server(assessment("wait",missing="追加資料待ち"))
        app,backend=await app_for(tmp_path,handler)
        try:
            before=app.store.genome()
            result=await trial(app.store,tmp_path)
            assert result["status"]=="shadow"
            assert not packets
        finally:
            await app.close()
            await backend.close()
        app,backend=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"salinity.txt","The independent calibration record is missing.")
            app.configure(background_reasoning=True)
            feed=attach(app.store.path)
            try:
                await app.tick(wait=True)
                ranks=[event for _,_,kind,event in feed.read()[0] if kind=="route_rank_comparison"]
                assert len(ranks)==1 and ranks[0]["scope"]=="sort_only_same_draw"
                assert ranks[0]["status"]=="unchanged_winner" and ranks[0]["utility"]=="unmeasured"
                assert ranks[0]["alternative_id"]==ranks[0]["thought_id"]
                assert ranks[0]["activation_allowed"] is False and ranks[0]["review_id"]==result["id"]
            finally:
                detach(app.store.path,feed)
            _,row=session.rows(app.store)[0]
            shadow=row["dispatch_selection"]["topology"]["shadow"]
            assert shadow=={"id":result["id"],"status":"shadow_observed",
                            "changed_receivers":["Learning"],"scope":"transport_only"}
            assert app.store.genome()==before and len(packets)==1
            assert "shadow" not in json.dumps(packets) and result["id"] not in json.dumps(packets)
            assert "routed_role_inputs" not in packets[0]["specialists"]
            monkeypatch.setattr(session_policy,"elapsed",lambda _: 4.)
            data=app.store.rows("interests",24),app.store.get("emotion_states","current",{})
            with_shadow,features=session_policy._features(app,row,*data)
            first=specialists.wire(specialists.summarize(app,row))
            assert lifecycle.retire(app.store,result["id"])
            without,clean=session_policy._features(app,row,*data)
            assert with_shadow["topology"].pop("shadow")==shadow
            assert with_shadow==without and (features==clean).all()
            assert specialists.wire(specialists.summarize(app,row))==first
            assert not any("advisory_route_review" in str(row["row_id"]) for row in
                           app.store.db.execute("SELECT row_id FROM sync_events"))
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_bad_or_consumed_holdouts_leave_old_shadow_unchanged(tmp_path):
    async def go():
        store=Store(tmp_path/"eva.db")
        try:
            assert (await trial(store,tmp_path))["status"]=="shadow"
            prior=store.get("operational",lifecycle.STATE)
            assert (await trial(store,tmp_path))=={"status":"holdout_already_used"}
            unchanged=[Case(frame(i),{}) for i in (22,23,24)]
            failure=await lifecycle.review(store,(),cases((1,2,3)),unchanged,tmp_path/"lab")
            assert failure["status"]=="not_approved"
            assert failure["verdict"]["candidate_exact"]==0
            # Relabeling the failed holdout or adding metadata cannot open it.
            new_holdout=cases((22,23,24))
            for case in new_holdout:
                case.frame["diagnostic_timestamp"]="not_an_input"
            assert (await lifecycle.review(store,(),cases((1,2,3)),new_holdout,
                                           tmp_path/"lab"))["status"]=="holdout_already_used"
            assert store.get("operational",lifecycle.STATE)==prior
            assert lifecycle.observe(store,frame(5),(),{})["status"]=="shadow_observed"
            assert lifecycle.observe(store,frame(5),(("Prediction","Planning"),),{})["status"]=="shadow_baseline_differs"
        finally:
            store.close()
    asyncio.run(go())


def test_retired_record_does_not_replay_and_malformed_receipts_do_not_crash(tmp_path):
    async def go():
        store=Store(tmp_path/"eva.db")
        try:
            result=await trial(store,tmp_path)
            trial_id=result["id"]
            key=lifecycle.REVIEW+trial_id
            saved=store.get("operational",key)
            prior=store.get("operational",lifecycle.STATE)
            bad=copy.deepcopy(saved)
            bad["verdict"]["candidate_exact"]=0
            store.put("operational",key,bad)
            assert lifecycle.observe(store,frame(5),(),{})["status"]=="shadow_unavailable"
            store.put("operational",key,saved)
            store.put("operational",lifecycle.STATE,{**prior,"routes":[["Planning","Permissions"]]})
            assert lifecycle.observe(store,frame(5),(),{})["status"]=="shadow_unavailable"
            store.put("operational",lifecycle.STATE,prior)
            assert not lifecycle.retire(store,"unknown")
            assert lifecycle.retire(store,trial_id)
            assert lifecycle.observe(store,frame(5),(),{}) is None
            assert not lifecycle.retire(store,trial_id)
            store.put("operational",lifecycle.STATE,prior)
            assert lifecycle.observe(store,frame(5),(),{})["status"]=="shadow_unavailable"
            store.db.execute("UPDATE operational SET body='invalid json' WHERE id=?",(lifecycle.STATE,))
            assert lifecycle.observe(store,frame(5),(),{})["status"]=="shadow_unavailable"
        finally:
            store.close()
    asyncio.run(go())


def test_stale_after_independent_generation_change(tmp_path):
    async def go():
        app,backend=await app_for(tmp_path,lambda _:server({}))
        try:
            await trial(app.store,tmp_path)
            new=await app.evolution.improve(next(initial_tasks()))
            assert new["status"]=="adopted"
            assert lifecycle.observe(app.store,frame(5),(),{})["status"]=="shadow_stale_genome"
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_retirement_during_comparison_wins(tmp_path,monkeypatch):
    async def go():
        store=Store(tmp_path/"eva.db")
        try:
            initial=await trial(store,tmp_path)
            real=lifecycle.compare
            async def delayed(*args):
                verdict=await real(*args)
                assert lifecycle.retire(store,initial["id"])
                return verdict
            monkeypatch.setattr(lifecycle,"compare",delayed)
            result=await lifecycle.review(store,(),cases((1,2,3)),cases((31,32,33)),tmp_path/"lab")
            assert result["status"]=="review_stale"
            assert lifecycle.observe(store,frame(5),(),{}) is None
        finally:
            store.close()
    asyncio.run(go())


def test_ledger_saturates_without_forgetting_prior_splits(tmp_path,monkeypatch):
    async def go():
        store=Store(tmp_path/"eva.db")
        try:
            monkeypatch.setattr(lifecycle,"MAX_LEDGER_CASES",6)
            assert (await trial(store,tmp_path))["status"]=="shadow"
            old=store.get("operational",lifecycle.STATE)
            assert (await lifecycle.review(store,(),cases((1,2,3)),cases((42,43,44)),
                                           tmp_path/"lab"))["status"]=="trial_ledger_full"
            assert (await lifecycle.review(store,(),cases((42,43,44)),cases((1,2,3)),
                                           tmp_path/"lab"))["status"]=="previously_trained_holdout"
            assert (await trial(store,tmp_path))["status"]=="holdout_already_used"
            assert store.get("operational",lifecycle.STATE)==old
        finally:
            store.close()
    asyncio.run(go())


def test_cancelled_review_does_not_reopen_heldout_labels(tmp_path,monkeypatch):
    async def go():
        store=Store(tmp_path/"eva.db")
        try:
            async def cancel(*args):
                raise asyncio.CancelledError
            monkeypatch.setattr(lifecycle,"compare",cancel)
            with pytest.raises(asyncio.CancelledError):
                await trial(store,tmp_path)
            assert (await trial(store,tmp_path))["status"]=="holdout_already_used"
            assert store.get("operational",lifecycle.STATE) is None
        finally:
            store.close()
    asyncio.run(go())


def test_worker_budget_declines_cleanly_without_releasing_heldouts(tmp_path, monkeypatch):
    from eva.cognition import route_trials
    from eva.cognition.route_contract import signal

    baseline = (("Criticism","Reflection"), ("Planning","Prediction"),
                ("Imagination","Association"), ("Learning","Metacognition"))
    new_edge = ("Association","Curiosity")
    targets = (*baseline, new_edge)

    def case(i):
        value = frame(i)
        return Case(value, {dst: {src: signal(src, value)} for src, dst in targets})

    async def go():
        store = Store(tmp_path/"eva.db")
        try:
            invokes = 0
            worker = route_trials.evaluate_worker

            async def counted(*args):
                nonlocal invokes
                invokes += 1
                return await worker(*args)

            monkeypatch.setattr(route_trials, "evaluate_worker", counted)
            training = [case(i) for i in (1,2,3)]
            oversized = [case(i) for i in range(50,81)]
            declined = await lifecycle.review(store, baseline, training, oversized, tmp_path/"lab")
            assert declined["status"] == "not_approved"
            assert declined["verdict"] == {
                "passed":False,"repeatable":False,"reason":"route_trial_batch_limit"}
            assert invokes == 0
            assert store.get("operational", lifecycle.STATE) is None
            assert await lifecycle.review(store, baseline, training, oversized[:30], tmp_path/"lab")=={
                "status":"holdout_already_used"}
            at_limit = await lifecycle.review(store, baseline, training,
                                               [case(i) for i in range(90,120)], tmp_path/"lab")
            assert at_limit["status"]=="shadow"
            assert at_limit["verdict"]["baseline_exact"]==0
            assert at_limit["verdict"]["candidate_exact"]==30
            assert invokes==2
        finally:
            store.close()

    asyncio.run(go())


def test_genome_aba_during_review_and_observation_are_not_current(tmp_path, monkeypatch):
    async def go():
        app, backend = await app_for(tmp_path,lambda _:server({}))
        try:
            store = app.store
            ancestor = store.genome()["genome_id"]
            adoption = await app.evolution.improve(next(initial_tasks()))
            assert adoption["status"] == "adopted"
            current = store.genome()["genome_id"]
            assert current != ancestor

            def aba():
                first = store.genome_pointer_epoch(store.identity()["id"], current)
                assert store.move_genome(current, ancestor)
                assert store.move_genome(ancestor, current)
                assert store.genome_pointer_epoch(store.identity()["id"], current) == first + 2

            approved = await trial(store,tmp_path)
            assert approved["status"] == "shadow"
            aba()
            assert lifecycle.observe(store,frame(5),(),{})["status"] == "shadow_stale_genome"
            prior = store.get("operational",lifecycle.STATE)
            real = lifecycle.compare

            async def held(*args):
                verdict = await real(*args)
                assert verdict["passed"]
                aba()
                return verdict

            monkeypatch.setattr(lifecycle, "compare", held)
            outcomes = cases((110,120,130))
            assert await lifecycle.review(store,(),cases((1,2,3)),outcomes,tmp_path/"lab")=={
                "status":"review_stale"}
            assert store.get("operational",lifecycle.STATE)==prior
            assert await lifecycle.review(store,(),cases((1,2,3)),outcomes,tmp_path/"lab")=={
                "status":"holdout_already_used"}
        finally:
            await app.close()
            await backend.close()

    asyncio.run(go())


@pytest.mark.parametrize("interruption", ["aba","retire"])
def test_rank_feed_rechecks_epoch_and_head_at_publication(tmp_path, monkeypatch, interruption):
    async def go():
        calls=[]
        def handler(req):
            calls.append(req)
            return server(assessment("wait",missing="追加資料待ち"))
        app, backend = await app_for(tmp_path,handler)
        feed=attach(app.store.path)
        try:
            original=app.store.genome()["genome_id"]
            assert (await app.evolution.improve(next(initial_tasks())))["status"]=="adopted"
            current=app.store.genome()["genome_id"]
            assert current!=original
            reviewed=await trial(app.store,tmp_path)
            assert reviewed["status"]=="shadow"
            await import_file(app,tmp_path,"specimen.txt","A calibration record is missing.")
            normal=app.workspace.bandit.choose
            def run_after_projections(pool, **kwargs):
                assert any(kwargs["route_probes"].values())
                other = Store(app.store.path)
                try:
                    if interruption=="aba":
                        assert other.move_genome(current,original)
                        assert other.move_genome(original,current)
                    else:
                        assert lifecycle.retire(other,reviewed["id"])
                finally:
                    other.close()
                return normal(pool,**kwargs)
            monkeypatch.setattr(app.workspace.bandit,"choose",run_after_projections)
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            reports=[entry for _,_,kind,entry in feed.read()[0] if kind=="route_rank_comparison"]
            assert len(reports)==1 and reports[0]["status"]=="stale_projection"
            assert "alternative_id" not in reports[0] and reports[0]["utility"]=="unmeasured"
            assert len(calls)==1 and app.store.genome()["genome_id"]==current
        finally:
            detach(app.store.path,feed)
            await app.close()
            await backend.close()
    asyncio.run(go())
