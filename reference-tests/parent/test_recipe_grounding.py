"""Training-only normal recipe intent; actual evaluator and adoption unchanged."""
import asyncio
from dataclasses import replace
from string import ascii_letters

import pytest
from eva import evolution
from eva.app import EVA
from eva.kernel import digest
from eva.learning import Task, meta
from eva.learning.recipe_grounding import FIT_CAP
from eva.learning.recipe_origin import SNAPSHOT, inspect


async def refuse_model(*_args,**_kwargs):
    raise AssertionError("neither local recipe choice nor learning may call a model")


def local_app(root, database="ordinary.sqlite"):
    app=EVA(root/database,root/"lab")
    app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
    app.resources.pressure=lambda *_:.10
    app.router.generate=app.router.embed=app.deliberation.infer=refuse_model
    return app


def task_policy(positive=True):
    def cases(counts):
        return [([1.,0.,n/60,0.,1.,0.],(n>=12) is positive) for n in counts]
    return Task("policy:recipe_use","independently tested operator preference in this fixture","nums","bool",
                cases((4,6,8,10,13,18,21,22)),cases((5,7,9,11,12,17,19,24)))


def texts(prefix,lengths,threshold):
    return [(prefix+c*(n-len(prefix)),n>=threshold) for n,c in zip(lengths,ascii_letters)]


def original():
    sizes=(3,7,11,12,14,15,2,5,6,9,4,8)
    return Task("brochure:width","old constrained brochure examples","text","bool",
                texts("r",sizes,8),texts("s",sizes,8))


def target(*, revealing=True, goal=25, train="y", hold="z"):
    sizes=([3,24,25,45] if revealing else [3,5,30,45])*4
    # These training labels are identical for the two blinded goals in the
    # weak case. The oracle has separate inputs in all variants.
    return Task("poster:format","format margin study","text","bool",texts(train,sizes,goal),
                texts(hold,[3,12,24,25,29,45]*2,goal))


async def enroll(app,gate=True):
    first=await app.evolution.improve(original())
    assert first["status"]=="adopted" and first["recipe"]["op"]=="text_len"
    if gate is not None:
        t=task_policy(gate)
        app.evolution.register_task(t)
        assert app.store.get("operational","dataset:"+t.key)["task_origin"]=="explicit"
        app.configure(background_reasoning=True)
        await app.tick(wait=True)
        assert app.store.get("operational","activity_dispatch")["decision"]=="local_method_review"
        assert app.store.genome()["learning_policy"]["recipe_skill_id"]
        app.configure(background_reasoning=False)
    return first


def test_production_protected_adopted_gate_then_supported_live_seed_and_separate_receipt(tmp_path,monkeypatch):
    async def run():
        app=local_app(tmp_path)
        try:
            before=await enroll(app)
            identity=app.store.identity()
            old=app.store.genome()
            old_caps=app.evolution.inherited()
            cfg=app.settings
            calls=[]
            workers=[]
            native=evolution.synthesize
            worker=evolution.evaluate_worker
            async def observed_worker(programs,inputs,skills,scratch):
                workers.append((len(programs),tuple(inputs)))
                return await worker(programs,inputs,skills,scratch)
            def observed_synthesis(view,skills,strategy="compose",budget=40,recipes=()):
                assert not view.holdout
                result=native(view,skills,strategy,budget,recipes)
                calls.append((budget,bool(recipes),result[1]))
                return result
            monkeypatch.setattr(evolution,"synthesize",observed_synthesis)
            monkeypatch.setattr(evolution,"evaluate_worker",observed_worker)
            t=target()
            observed=await app.evolution.improve(t)
            assert observed["status"]=="adopted" and observed["reused_recipe"] is True
            assert observed["recipe"]==before["recipe"]
            policy=observed["recipe_policy"]
            assert policy["grounding"]=="supported" and policy["seeded_search"] is True
            assert policy["skill_id"]==old["learning_policy"]["recipe_skill_id"]
            assert policy["holdout_eligibility"]=="eligible" and policy["admission_worker_calls"]==2
            assert [x["status"] for x in policy["training_checks"]]==["correctness_benefit"]*2
            assert calls[:4]==[(FIT_CAP,False,11),(FIT_CAP,True,2)]*2
            assert calls[4][:2]==(40,True)
            assert [n for n,_ in workers[:2]]==[2,2]
            assert {x for _,xs in workers[:2] for x in xs}=={x for x,_ in t.training}
            assert not {x for _,xs in workers[:2] for x in xs}.intersection(x for x,_ in t.holdout)
            # Separate paired experiment remains authenticated and shows only
            # an equal-exact cost gain here, not a held-out correctness gain.
            pair=observed["acquisition_method_trial"]
            assert pair["attempt_cap"]==24 and all(pair[a]["all_examples_matched"] for a in ("baseline","seeded"))
            assert pair["baseline"]["attempts"]==12 and pair["seeded"]["attempts"]==2
            assert meta._measure(app.store,pair["local_receipt_id"],t.key,current_only=True)
            skills=app.evolution.inherited()
            assert all(skills[key]==code for key,code in old_caps.items())
            assert app.store.identity()["id"]==identity["id"] and app.store.identity()["principle"]==identity["principle"]
            assert app.store.genome()["generation"]==old["generation"]+1 and app.settings==cfg
            new=next(key for key in skills if key not in old_caps)
            assert app.evolution.use(new,"a"*26) is True and app.evolution.use(new,"b"*23) is False
            assert all(app.store.get("experiments",i)["repeatable"] for i in app.store.get("skills",new)["evaluation_results"])
        finally:
            await app.close()
    asyncio.run(run())


def test_indistinguishable_public_examples_same_decision_under_hidden_oracle_swap_and_reconsider_reopen(tmp_path):
    async def go():
        master=local_app(tmp_path,"master.sqlite")
        try:
            await enroll(master)
            image=master.store.db.serialize()
        finally:
            await master.close()
        decisions=[]
        t0=target(revealing=False,goal=25)
        t1=target(revealing=False,goal=8)
        assert t0.training==t1.training and t0.holdout!=t1.holdout
        for j,t in enumerate((t0,t1)):
            root=tmp_path/str(j)
            root.mkdir()
            db=root/"ordinary.sqlite"
            db.write_bytes(image)
            app=local_app(root)
            try:
                app.evolution.register_task(t)
                result=await app.evolution.improve(t)
                trace=result["recipe_policy"]
                assert trace["grounding"]=="inconclusive" and trace["seeded_search"] is False
                assert all(row["status"]=="no_recipe_contribution" for row in trace["training_checks"])
                assert not result.get("reused_recipe")
                decisions.append(trace)
                if j==1:
                    assert result["status"]=="adopted"  # incumbent remained usable in this world
                else:
                    assert result["status"]=="rejected"
            finally:
                await app.close()
        assert decisions[0]==decisions[1]
        app=local_app(tmp_path/"0")
        try:
            fresh=target()
            app.evolution.register_task(fresh)
            registered=app.evolution.next_task(key=fresh.key,include_diagnostics=False)
            assert registered and digest(registered.training)==digest(fresh.training)
            result=await app.evolution.improve(registered)
            assert result["status"]=="adopted" and result["reused_recipe"] is True
        finally:
            await app.close()
    asyncio.run(go())


@pytest.mark.parametrize("mode,grounding,status",(
    ("unconfigured","not_requested","unconfigured"),
    ("negative","not_requested","evaluated"),
    ("missing_gate_evaluation","unverified_policy","evaluated"),
    ("malformed_gate_program","not_requested","fallback"),
    ("sham_prior_origin","insufficient_provenance","evaluated"),
    ("weak_distinctness","insufficient_distinct_training","evaluated"),
))
def test_default_negative_unverified_and_weak_paths_use_only_incumbent(tmp_path,monkeypatch,mode,grounding,status):
    async def run():
        app=local_app(tmp_path)
        try:
            first=await enroll(app,None if mode=="unconfigured" else mode!="negative")
            t=target()
            if mode=="missing_gate_evaluation":
                key=app.store.genome()["learning_policy"]["recipe_skill_id"]
                experiment,=app.store.get("skills",key)["evaluation_results"]
                app.store.delete("operational","isolated-learning-check:"+experiment)
            if mode=="malformed_gate_program":
                key=app.store.genome()["learning_policy"]["recipe_skill_id"]
                skill=app.store.get("skills",key)
                skill["executable_representation"]["ast"]={"op":"unrecognized","type":"bool"}
                app.store.put("skills",key,skill)
            if mode=="sham_prior_origin":
                proof=inspect(app.store,replace(t,holdout=[]),first["recipe"])[1]
                experiment=app.store.get("operational",SNAPSHOT+proof)["experiment"]
                app.store.delete("operational","isolated-learning-check:"+experiment)
            if mode=="weak_distinctness":
                # Six independent training inputs despite sixteen rows; six
                # row copies must not magically become sixteen new witnesses.
                small=t.training[:6]
                t=replace(t,training=small+small+small[:4])
            old=app.store.genome()["learning_policy"].get("recipe_skill_id")
            raw=evolution.synthesize
            calls=[]
            def track(task,skills,strategy="compose",budget=40,recipes=()):
                calls.append((budget,bool(recipes)))
                return raw(task,skills,strategy,budget,recipes)
            monkeypatch.setattr(evolution,"synthesize",track)
            result=await app.evolution.improve(t)
            trace=result["recipe_policy"]
            assert trace["status"]==status and trace["grounding"]==grounding and trace["seeded_search"] is False
            assert not result.get("reused_recipe")
            assert not any(b==FIT_CAP or b==40 and seeded for b,seeded in calls)
            assert any(b==40 and not seeded for b,seeded in calls)
            assert app.store.genome()["learning_policy"].get("recipe_skill_id")==old
        finally:
            await app.close()
    asyncio.run(run())


def test_real_protected_overlap_does_not_select_another_search_or_produce_labels(tmp_path,monkeypatch):
    async def run():
        app=local_app(tmp_path)
        try:
            await enroll(app)
            original_generation=app.store.genome()
            old_trials=app.store.rows("experiments",500)
            t=target()
            # Previous exposure is a protected replay failure, *not* a signal
            # that the ordinary training contrast did or did not support use.
            x,_=original().holdout[0]
            t=replace(t,holdout=[(x,False),*t.holdout[1:]])
            raw=evolution.synthesize
            calls=[]
            def track(task,skills,strategy="compose",budget=40,recipes=()):
                calls.append((budget,bool(recipes)))
                return raw(task,skills,strategy,budget,recipes)
            monkeypatch.setattr(evolution,"synthesize",track)
            result=await app.evolution.improve(t)
            trace=result["recipe_policy"]
            assert result["status"]=="rejected" and result["reason"]=="independent_recipe_overlap"
            assert trace["grounding"]=="supported" and trace["holdout_eligibility"]=="overlap"
            assert calls==[(FIT_CAP,False),(FIT_CAP,True)]*2 + [(40,True)]
            assert result["holdout_score"] is None and not meta.harvest(app.store)
            assert app.store.rows("experiments",500)==old_trials
            assert app.store.genome()==original_generation
        finally:
            await app.close()
    asyncio.run(run())


def test_authentic_adverse_attribution_remains_diagnostic_and_does_not_seed_live_search(tmp_path):
    from test_method_inheritance import paired_fixture

    async def run():
        app=local_app(tmp_path)
        try:
            seed,_=paired_fixture(1,3,prior=True)
            prior=await app.evolution.improve(seed)
            assert prior["status"]=="adopted"
            vectors=[[20.+1.7*i,-68+i*i*.43,2-i*.9,12-i*1.29] for i in range(1,12)]
            measured=[(x,sum(y*y for y in x)/len(x)) for x in vectors]
            t=Task("review:heat-power","different numeric data relation","nums","num",measured[:6],measured[6:])
            result=await app.evolution.improve(t)
            traces=[r for _,r in app.store.rows("learning_results",20) if r.get("task")==t.key]
            assert traces and not result.get("reused_recipe")
            assert all(r["recipe_policy"]["status"]=="unconfigured"
                       and r["recipe_policy"]["seeded_search"] is False for r in traces)
            report=next(r["acquisition_method_trial"] for r in traces if r["acquisition_method_trial"])
            assert report["baseline"]["all_examples_matched"] and not report["seeded"]["all_examples_matched"]
            book=meta._measure(app.store,report["local_receipt_id"],t.key,current_only=True)
            assert book is not None and book[2] is False and not report["gain_observed"]
        finally:
            await app.close()
    asyncio.run(run())


@pytest.mark.parametrize("binding",("gate","source"))
def test_revalidated_authority_lost_during_real_seeded_lab_work_does_not_adopt_or_switch(tmp_path,monkeypatch,binding):
    async def run():
        app=local_app(tmp_path)
        try:
            prior=await enroll(app)
            t=target()
            parent=app.store.genome()
            if binding=="gate":
                id=parent["learning_policy"]["recipe_skill_id"]
                sealed,=app.store.get("skills",id)["evaluation_results"]
            else:
                ref=inspect(app.store,replace(t,holdout=[]),prior["recipe"])[1]
                sealed=app.store.get("operational",SNAPSHOT+ref)["experiment"]
            evaluate=app.evolution.lab.evaluate
            observed=[]
            async def wrapped(*args,**kwargs):
                report=await evaluate(*args,**kwargs)
                if kwargs.get("archive_task")==t.key:
                    observed.append(report)
                    app.store.delete("operational","isolated-learning-check:"+sealed)
                return report
            monkeypatch.setattr(app.evolution.lab,"evaluate",wrapped)
            result=await app.evolution.improve(t)
            assert len(observed)==1 and observed[0][1]["repeatable"]
            assert result["status"]=="rejected" and result["reason"]=="independent_recipe_unverified"
            assert result["holdout_score"] is None and result["recipe_policy"]["seeded_search"] is True
            assert result["recipe_policy"]["holdout_eligibility"]=="unverified" and not meta.harvest(app.store)
            assert not any(r.get("target_capability")==t.key for _,r in app.store.rows("evolution_candidates",50))
            assert app.store.genome()==parent
        finally:
            await app.close()
    asyncio.run(run())
