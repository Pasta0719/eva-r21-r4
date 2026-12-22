import asyncio
import json

import pytest
from eva.cognition import session
from eva.learning import Task, reusable_recipes
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


def gates(key):
    def examples(start):
        return [([value,p/100,0.,0.,.75,0.],bool(value))
                for p in range(start,start+8) for value in (0.,1.)]
    return Task(key,"advisory gate", "nums","bool",examples(4),examples(22))


def test_normal_tick_adopts_and_uses_independently_checked_graph(tmp_path):
    async def run():
        packets=[]
        def infer(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            packets.append(packet)
            return server(assessment("wait",missing="待つ"))
        app,b=await app_for(tmp_path,infer)
        try:
            identity=app.store.identity()
            app.evolution.register_task(gates("policy:cognition_edge"))
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            key=app.store.genome()["cognition_policy"]["edge_skill_id"]
            saved=app.store.get("skills",key)
            evaluation=app.store.get("experiments",saved["evaluation_results"][0])
            assert evaluation["passed"] and evaluation["repeatable"] and evaluation["all_examples_matched"]
            related=app.workspace.knowledge.concept("rainwater")
            app.workspace.knowledge.connect(related,app.workspace.knowledge.concept("infiltration"),strength=.9)
            await import_file(app,tmp_path,"hydrology.txt","rainwater storage changes over the season.")
            await app.tick(wait=True)
            assert packets and packets[0]["specialists"]["routed_role_inputs"]["Planning"]["Association"] is True
            _,row=session.rows(app.store)[0]
            topology=row["dispatch_selection"]["topology"]
            assert topology["receipt"]["status"]=="evaluated" and topology["receipt"]["skill_id"]==key
            assert topology["edges"] and all(e["enabled"] for e in topology["edges"])
            assert app.store.identity()["id"]==identity["id"]
            assert app.store.identity()["principle"]==identity["principle"]
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_acquired_method_is_used_by_real_later_synthesis(tmp_path):
    async def run():
        app,b=await app_for(tmp_path,lambda req: server({}))
        try:
            t=Task("fixture:aperture","aperture correction","num","num",
                   [(x,x*x+4) for x in (-6,-4,-2,1,3,5)],[(x,x*x+4) for x in (-7,-3,2,6)])
            assert (await app.evolution.improve(t))["status"]=="adopted"
            app.evolution.register_task(gates("policy:method_search"))
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            g=app.store.genome()
            assert g["learning_policy"]["search_skill_id"]
            # Subsequent real capability synthesis sees a compatible inherited skill;
            # the adopted selector uses that input to select a different strategy.
            new=Task("fixture:optical","optical response","num","num",
                     [(x,2*x*x-3) for x in (-9,-5,-2,2,4,7)],[(x,2*x*x-3) for x in (-8,-3,3,9)])
            result=await app.evolution.improve(new)
            assert result["status"]=="adopted",result
            assert result["method"]=="novelty" and result["strategy_policy"]["status"]=="evaluated"
            assert result["strategy_policy"]["skill_id"]==g["learning_policy"]["search_skill_id"]
            assert app.store.genome()["learning_policy"]["search_skill_id"]==g["learning_policy"]["search_skill_id"]
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


@pytest.mark.parametrize("family",["text","scalar","sequence"])
def test_cross_family_transfer_keeps_untouched_oracles_and_equal_budgets(tmp_path,family):
    def make(key,kind,out,train,test,rule):
        return Task(key,key,kind,out,[(x,rule(x)) for x in train],[(x,rule(x)) for x in test])
    match family:
        case "text":
            first=make("routes","text","text",[" NE ","South ","West"," East"],[" IN "," DOWN","Side "," Out"],lambda x:x.strip().lower())
            later=make("catalog","text","text",[" Pear ","PLUM"," Apple","kiwi "],[" Mint ","CUMIN"," Water","Gold "],lambda x:x.strip().lower())
        case "scalar":
            first=make("acoustics","num","num",[-5,-2,1,7],[-6,-3,2,8],lambda x:2*x*x+7)
            later=make("optics","num","num",[-11,-4,3,9],[-12,-8,6,10],lambda x:7*x*x-2)
        case "sequence":
            vectors=lambda offset:[[offset+p,offset-2*p,offset+3-p,offset+p*p] for p in (1,3,4,8)]
            first=make("rainfall","nums","num",vectors(30),vectors(40),lambda x:sorted(x)[-1])
            later=make("signal","nums","num",vectors(100),vectors(120),lambda x:3*max(x)-1)
    async def run():
        app,b=await app_for(tmp_path,lambda req: server({}))
        try:
            learned=await app.evolution.improve(first)
            assert learned["status"]=="adopted"
            # Neither arm may call the acquired routine. A recipe is the only shared artifact.
            recipes=reusable_recipes(app.store,later,{})
            assert recipes
            trial=await app.evolution.compare_acquisition_methods(later,{},recipes)
            rows=[app.store.get("experiments",trial[arm]["experiment_id"]) for arm in ("baseline","seeded")]
            assert all(r["expected"]==[y for x,y in later.holdout] and r["inputs"]==[x for x,y in later.holdout] for r in rows)
            assert all(r["repeatable"] and r["all_examples_matched"] for r in rows)
            assert trial["attempt_cap"]==24 and trial["gain_observed"],trial
            print(f"{family}: {trial['baseline']['attempts']} -> {trial['seeded']['attempts']}; independent holdout 4/4 in each arm")
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_acquired_composition_changes_heldout_correctness_not_only_cost(tmp_path):
    from eva.learning import synthesize
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            def measurable(key,formula,offset):
                return Task(key,key,"num","num",[(i,formula(i)) for i in
                    range(-7+offset,5+offset,2)],[(i,formula(i)) for i in range(6+offset,14+offset,2)])
            for t in (measurable("square",lambda x:x*x,0), measurable("corrected",lambda x:x*x+5,0)):
                assert (await app.evolution.improve(t))["status"]=="adopted"
            task=measurable("compound calibration",lambda x:(x*x+5)**2+7,-1)
            inherited=app.evolution.inherited()
            # Fixed training-only input, same synthesis cap, same laboratory.
            frozen=Task(task.key,task.description,task.input_type,task.output_type,task.training,[])
            scores={}
            for name,abilities in (("without",{}),("with",inherited)):
                choices,_=synthesize(frozen,abilities,"compose",40)
                scores[name]=[]
                for candidate in choices[:4]:
                    _,result=await app.evolution.lab.evaluate(candidate["program"],task.holdout,
                                                               abilities,local_examples=True)
                    scores[name].append(result)
            assert any(r["repeatable"] and r["all_examples_matched"] for r in scores["with"])
            assert not any(r["all_examples_matched"] for r in scores["without"])
            print("compound: 0 exact held-out procedures without inherited abilities; exact independently reproduced procedure with them")
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_policy_label_split_rejects_float_duplicate_and_bad_labels():
    g=gates("policy:cognition_edge")
    bad=Task(g.key,g.description,g.input_type,g.output_type,g.training,
             [([float(x) for x in values],label) for values,label in g.training[:4]])
    with pytest.raises(ValueError,match="重複"):
        bad.validate()
    wrong=Task(g.key,g.description,g.input_type,g.output_type,g.training,[(x,int(y)) for x,y in g.holdout])
    with pytest.raises(ValueError,match="型"):
        wrong.validate()


def test_normal_loop_rejects_wrapper_only_recipe_gate_even_with_repeatable_experiments(tmp_path):
    from eva.dsl import node
    from eva.learning.meta import proposal
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            assert proposal(app.store) is None
            identity=app.store.identity()["id"]
            for f,family in enumerate(("num>num","nums>num","text>text")):
                for n in range(4):
                    case=20*f+4*n
                    observed=[(case+j,case+j) for j in range(4)]
                    much=n>=2
                    # Isolated outcomes are real; trial history is intentionally
                    # assembled as a controlled scheduler test, not live research.
                    code=lambda ast: {"input_type":"num","output_type":"num","ast":ast}
                    correct=code(node("input","num"))
                    baseline,_=await app.evolution.lab.evaluate(correct,observed,{},local_examples=True)
                    seeded,_=await app.evolution.lab.evaluate(correct,observed,{},local_examples=True)
                    name=f"fixture:{f}:{n}"
                    app.store.put("learning_results",name,{"task":name,"acquisition_method_trial":{
                        "task":name,"family":family,"features":[1.,0.,.12+.013*f+.22*n,0.,0.,0.],
                        "baseline":{"experiment_id":baseline,"attempts":4},
                        "seeded":{"experiment_id":seeded,"attempts":1 if much else 5}}})
            assert proposal(app.store) is None
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            assert "recipe_skill_id" not in app.store.genome()["learning_policy"]
            assert app.store.identity()["id"]==identity
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def paired_fixture(f,n, *, prior=False):
    from eva.dsl import node
    typ,out=(("num","num"),("nums","num"),("text","text"))[f]
    pos=n>=2
    total=(4,6,16,18)[n]
    arg=node("input",typ)
    prefix=500*n+80*f+(93 if prior else 0)
    if typ=="num":
        ins=[(-1)**i*(i+(prefix%53)/2)+prefix/108 for i in range(1,total+6)]
        expr=node("mul","num",arg,arg) if pos else arg
        rule=(lambda x:x*x) if pos else (lambda x:x)
    elif typ=="nums":
        ins=[[prefix+i, -2-i, i+4, prefix+8-i*i] for i in range(1,total+6)]
        expr=(node("max","num",arg) if pos else
              node("sum","num",node("map","nums",arg,node("abs","num",node("item","num")))))
        rule=max if pos else (lambda x:sum(map(abs,x)))
    else:
        ins=[f"  DATA_{prefix+i}    " for i in range(1,total+6)]
        expr=node("strip","text",node("lower","text",arg)) if pos else arg
        rule=(lambda x:x.lower().strip()) if pos else (lambda x:x)
    arr=[(x,rule(x)) for x in ins]
    return Task(f"fixture:paired:{f}:{n}:{prior}","fixture task",typ,out,arr[:total],arr[total:]), expr


def test_genuine_attempt_only_pairs_do_not_train_a_correctness_policy(tmp_path):
    from eva.learning.meta import harvest, proposal, training_evidence
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            for f in (1,0,2):
                prior,_=paired_fixture(f,3,prior=True)
                source=await app.evolution.improve(prior)
                assert source["status"]=="adopted",source
                recipe=source["recipe"]
                for n in range(4):
                    task,_=paired_fixture(f,n)
                    # Only the seed AST may transfer; do not supply a finished routine.
                    from eva.evolution import dependencies
                    used=dependencies(recipe)
                    assert not used,recipe
                    compared=await app.evolution.compare_acquisition_methods(task,{},[recipe])
                    assert compared.get("local_receipt_id"),compared
                    assert compared["gain_observed"] is (n>=2),compared
                    # A display writer cannot create or amend the stored provenance.
                    wrapper={**compared,"family":"fake_family","features":[.9]*6}
                    app.store.put("learning_results",task.key,{"task":task.key,"acquisition_method_trial":wrapper})
            assert set(harvest(app.store))=={"num>num","nums>num","text>text"}
            audit=training_evidence(app.store)
            assert audit["verified_pairs"]==12 and audit["qualified_positive_signatures"]==0
            assert audit["correctness"]["exact_tie_attempt_delta"]>=6
            assert proposal(app.store) is None
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            assert not app.store.get("operational","dataset:policy:recipe_use")
            assert not app.store.genome()["learning_policy"].get("recipe_skill_id")
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_measured_pair_cannot_be_rebooked_tampered_or_transplanted(tmp_path):
    from dataclasses import replace
    from eva.learning.meta import TRIAL_PREFIX, harvest
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            task,recipe=paired_fixture(0,3)
            prior,_=paired_fixture(0,3,prior=True)
            assert (await app.evolution.improve(prior))["status"]=="adopted"
            result=await app.evolution.compare_acquisition_methods(task,{},[recipe])
            trial_id=result["local_receipt_id"]
            wrapper={"task":task.key,"acquisition_method_trial":result}
            app.store.put("learning_results","true",wrapper)
            app.store.put("learning_results","renamed",{**wrapper,"task":"renamed"})
            app.store.put("learning_results","copy",wrapper)
            twice=await app.evolution.compare_acquisition_methods(task,{},[recipe])
            app.store.put("learning_results","same_holdout",{"task":task.key,"acquisition_method_trial":twice})
            overlap=replace(task,key="partial_overlap",holdout=[*task.holdout[1:],(-200,40000)])
            newer=await app.evolution.compare_acquisition_methods(overlap,{},[recipe])
            app.store.put("learning_results","partial_overlap",{"task":overlap.key,"acquisition_method_trial":newer})
            groups=harvest(app.store)
            assert sum(len(rows) for rows in groups["num>num"].values())==1
            app.store.delete("learning_results","same_holdout")
            app.store.delete("learning_results","partial_overlap")
            receipt=app.store.get("operational",TRIAL_PREFIX+trial_id)
            app.store.put("operational",TRIAL_PREFIX+trial_id,{**receipt,"training_count":4})
            assert not harvest(app.store)
            app.store.put("operational",TRIAL_PREFIX+trial_id,receipt)
            measured=result["seeded"]["experiment_id"]
            experiment=app.store.get("experiments",measured)
            app.store.put("experiments",measured,{**experiment,"all_examples_matched":False})
            assert not harvest(app.store)
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_candidate_less_arm_retains_diagnostics_but_cannot_train_meta_policy(tmp_path,monkeypatch):
    import eva.evolution as owner
    from eva.learning.meta import harvest
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            original=owner.synthesize
            def omit_baseline(task, available, strategy, budget, recipes):
                return original(task,available,strategy,budget,recipes) if recipes else ([],24)
            monkeypatch.setattr(owner,"synthesize",omit_baseline)
            task,recipe=paired_fixture(0,3)
            compared=await app.evolution.compare_acquisition_methods(task,{},[recipe])
            assert compared["baseline"]["candidate"] is False
            assert compared["seeded"]["experiment_id"]
            assert "local_receipt_id" not in compared
            app.store.put("learning_results",task.key,{"task":task.key,"acquisition_method_trial":compared})
            assert not harvest(app.store)
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_method_worker_fault_does_not_spin_or_poison_changed_dataset(tmp_path, monkeypatch):
    from dataclasses import replace
    async def run():
        app,b=await app_for(tmp_path,lambda req: server({}))
        try:
            calls=[]
            real=app.evolution.improve
            async def fail_once(task):
                calls.append(task.key)
                if len(calls)==1:
                    raise RuntimeError("simulated worker fault")
                return await real(task)
            monkeypatch.setattr(app.evolution,"improve",fail_once)
            app.configure(background_reasoning=True)
            task=gates("policy:cognition_edge")
            app.evolution.register_task(task)
            await app.tick(wait=True)
            await app.tick(wait=True)
            assert calls==[task.key]
            assert not app.store.genome().get("cognition_policy",{}).get("edge_skill_id")
            app.evolution.register_task(replace(task,training=task.training[2:]))
            await app.tick(wait=True)
            assert calls==[task.key,task.key]
            assert app.store.genome()["cognition_policy"]["edge_skill_id"]
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_adopted_recipe_rejects_renamed_reordered_float_aliases_of_seen_examples(tmp_path):
    from eva.learning.meta import harvest
    from eva.learning.recipe_origin import inspect
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            def squares(key, inputs, holdout):
                return Task(key,key,"num","num",[(x,3*x*x+2) for x in inputs],
                            [(x,3*x*x+2) for x in holdout])
            source=squares("first",[-9,-7,-3,2,5],[-8,-4,1,3,7])
            result=await app.evolution.improve(source)
            assert result["status"]=="adopted"
            recipe=result["recipe"]
            for old in (source.training,source.holdout):
                renamed=squares("renamed",[-24,-16,8,21,33],[float(x) for x,_ in reversed(old)])
                assert inspect(app.store,renamed,recipe)==("overlap",None)
                assert not reusable_recipes(app.store,renamed,{})
                trial=await app.evolution.compare_acquisition_methods(renamed,{},[recipe])
                assert trial["blocked_recipes"]==1 and not trial["gain_observed"]
                assert "local_receipt_id" not in trial
            disjoint=squares("genuinely_new",[-24,-16,8,21,33],[-50,-39,47,50,67])
            assert reusable_recipes(app.store,disjoint,{})==[recipe]
            trial=await app.evolution.compare_acquisition_methods(disjoint,{},[recipe])
            assert trial["recipe_lineage_verified"] and trial["gain_observed"] and trial.get("local_receipt_id")
            app.store.put("learning_results",disjoint.key,{"task":disjoint.key,"acquisition_method_trial":trial})
            assert "num>num" in harvest(app.store)
            assert len(app.evolution.inherited())==1
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_legacy_recipe_can_run_but_cannot_invent_transfer_origin(tmp_path):
    from eva.learning import record_method
    from eva.learning.meta import harvest
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            task,recipe=paired_fixture(0,3)
            prior,_=paired_fixture(0,3,prior=True)
            record_method(app.store,prior,"compose",True,3,
                          {"recipe":recipe,"holdout_score":1.,"candidate_steps":3})
            assert reusable_recipes(app.store,task,{})==[recipe]
            trial=await app.evolution.compare_acquisition_methods(task,{},[recipe])
            assert trial["gain_observed"] and not trial["recipe_lineage_verified"]
            assert "local_receipt_id" not in trial
            app.store.put("learning_results",task.key,{"task":task.key,"acquisition_method_trial":trial})
            assert not harvest(app.store)
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())


def test_callable_lineage_crosses_output_type_and_blocks_exposed_holdout(tmp_path):
    from eva.learning.recipe_origin import inspect, current_skill_origin
    from eva.learning.meta import harvest
    def xs(prefix):
        return [f"  {prefix} {t}    " for t in ("Ab","CDing","ez","EFFGH","glass","HA")]
    def make(key,kind,train,hold,rule):
        return Task(key,key,"text",kind,[(x,rule(x)) for x in xs(train)],[(x,rule(x)) for x in xs(hold)])
    normalize=lambda x:x.strip().lower()
    length=lambda x:len(normalize(x))
    async def run():
        app,b=await app_for(tmp_path,lambda req:server({}))
        try:
            a=await app.evolution.improve(make("normalize-text","text","source-train","source-hold",normalize))
            assert a["status"]=="adopted"
            a_id=app.store.genome()["inherited_skill_ids"][-1]
            measured=await app.evolution.improve(make("measure-length","num","length-train","length-hold",length))
            assert measured["status"]=="adopted" and measured["used_skills"]==[a_id]
            learned=measured["recipe"]
            assert learned["op"]=="text_len"
            b_id=app.store.genome()["inherited_skill_ids"][-1]
            snapshot,_=current_skill_origin(app.store,b_id)
            assert snapshot and snapshot["complete"]
            assert [k for k,_ in snapshot["skill_ancestry"]]==[a_id]
            available={a_id:app.evolution.inherited()[a_id]}
            overlap=make("third-task","num","third-train","source-hold",length)
            assert inspect(app.store,overlap,learned)==("overlap",None)
            rejected=await app.evolution.compare_acquisition_methods(overlap,available,[learned])
            assert rejected["blocked_recipes"]==1 and "local_receipt_id" not in rejected
            fresh=make("new-task","num","third-train","third-hold",length)
            accepted=await app.evolution.compare_acquisition_methods(fresh,available,[learned])
            assert accepted["recipe_lineage_verified"] and accepted["local_receipt_id"]
            app.store.put("learning_results",fresh.key,{"task":fresh.key,"acquisition_method_trial":accepted})
            assert "text>num" in harvest(app.store)
        finally:
            await app.close()
            await b.close()
    asyncio.run(run())
