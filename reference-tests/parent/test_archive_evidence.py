"""Archive probes use separately reproduced local DSL, not preset vectors."""
import asyncio

import pytest

from eva.app import EVA
from eva.dsl import node
from eva.evolution import archive_evidence as evidence
from eva.kernel import digest
from eva.laboratory import score
from eva.learning import Task,structure


def program(offset=0, op="add"):
    val=node("input","num")
    return {"input_type":"num","output_type":"num","ast":node(op,"num",val,node("const","num",value=offset))}


def task(values=(1,2,3,4),*,key="archive:identity",expected=lambda x:x):
    return Task(key,"exact typed archive probe","num","num",[(x,x) for x in (-8,-7,-6,-5)],
                [(x,expected(x)) for x in values])


async def execute(app, fixture, expr, *, seal=True, qualify=True):
    ident,result=await app.evolution.lab.evaluate(expr,fixture.holdout,{},local_examples=True,independent_replay=seal,
                                                archive_task=fixture.key if seal and qualify else None)
    assert result["repeatable"] and result["independent_replay"]
    return ident,result


def row(app, key):
    return next(r for _,r in app.store.rows("archive",20) if r["candidate"]==key)


@pytest.mark.parametrize(("control","measured","runs"),[
    ("disjoint",None,0),("different_length",None,0),("different_task",None,0),("different_oracle",None,0),
    ("reversed",0.,1),("identical",0.,1),("real_change",1.,1),("permutation_false_negative",1.,1),
])
def test_behavior_compares_only_exact_typed_independent_oracle(tmp_path,control,measured,runs):
    async def go():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            start=task()
            first=program()
            second=program(1) if control=="real_change" else first
            match control:
                case "disjoint": later=task((1000,2000,3000,4000))
                case "different_length": later=task((1000,2000,3000,4000,5000))
                case "different_task": later=task(key="archive:unrelated-definition")
                case "different_oracle": later=task(expected=lambda x:x+1)
                case "reversed": later=task((4.,3.,2.,1.))
                case "permutation_false_negative":
                    start=task((-2,-1,1,2)); later=task((2,1,-1,-2))
                    first,second=program(1,"mul"),program(-1,"mul")
                case _: later=start
            original_identity=app.store.identity()
            before=app.store.genome()
            eid,base=await execute(app,start,first)
            sid,out=await execute(app,later,second)
            app.evolution._archive("baseline",start,first,base,2,experiment=eid,skills={})
            novelty=app.evolution._archive("shadow",later,second,out,2,experiment=sid,skills={})
            artifact=row(app,"shadow")
            assert structure(first["ast"])==structure(second["ast"])
            assert artifact["behavioral_novelty"]==measured and artifact["comparable_behavior_runs"]==runs
            assert artifact["structural_novelty"]==artifact["cell"][-1]==0  # MAP-Elites keeps the structural axis
            assert artifact["behavioral_status"] == ("measured" if runs else "unmeasured")
            assert novelty==(.35 if control in {"real_change","permutation_false_negative"} else 0.)
            assert artifact["behavior_probe"]["experiment"]==sid
            assert artifact["behavior_probe"]["case_count"]==len(later.holdout)
            assert (artifact["behavior_probe"]["oracle"]==row(app,"baseline")["behavior_probe"]["oracle"]) is bool(runs)
            assert not ({"inputs","expected","outputs"} & artifact["behavior_probe"].keys())
            if control=="real_change":
                assert base["passed"] and not out["passed"] and base["outputs"]!=out["outputs"]
            if control=="permutation_false_negative":
                assert base["passed"] and not out["passed"] and base["outputs"]==out["outputs"]
                assert score(out["outputs"],base["outputs"])==1.  # The old positional vector misses all four real changes.
            assert app.store.identity()==original_identity and app.store.genome()==before
            assert not app.store.rows("learning_results",20)
            assert not app.store.db.execute("SELECT 1 FROM sync_events WHERE table_name='archive'").fetchone()
        finally:
            await app.close()
    asyncio.run(go())


@pytest.mark.parametrize("altered",["not_sealed","no_task_at_measurement","changed_result","wrong_program","skills_context","archive_vector","archive_program","archive_experiment"])
def test_unsealed_or_altered_archive_evidence_does_not_make_a_behavior_claim(tmp_path,altered):
    async def go():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            exact=task()
            alpha,beta=program(),program(1)
            eid,base=await execute(app,exact,alpha)
            sid,actual=await execute(app,exact,beta,seal=altered!="not_sealed",qualify=altered!="no_task_at_measurement")
            app.evolution._archive("baseline",exact,alpha,base,2,experiment=eid,skills={})
            key,previous=app.store.rows("archive",1)[0]
            skills={}
            if altered=="archive_vector":
                # This editable compatibility view is not the historical evidence.
                app.store.put("archive",key,{**previous,"behavior":[9,9,9,9]})
            elif altered=="archive_program":
                app.store.put("archive",key,{**previous,"program":beta})
            elif altered=="archive_experiment":
                app.store.put("experiments",eid,{**base,"outputs":[2,3,4,5]})
            elif altered=="changed_result":
                actual={**actual,"outputs":[41,42,43,44]}
            elif altered=="wrong_program":
                beta=alpha
            elif altered=="skills_context":
                skills={"unrelated-unchecked":alpha}
            app.evolution._archive("shadow",exact,beta,actual,2,experiment=sid,skills=skills)
            saved=row(app,"shadow")
            if altered=="archive_vector":
                assert saved["behavioral_novelty"]==1. and saved["comparable_behavior_runs"]==1
            else:
                assert saved["behavioral_novelty"] is None and saved["comparable_behavior_runs"]==0
                if altered not in {"archive_program","archive_experiment"}:
                    assert saved["behavior_probe"] is None
        finally:
            await app.close()
    asyncio.run(go())


def test_legacy_archive_readable_but_behavior_unmeasured_and_normal_writer_bound(tmp_path):
    async def go():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            target=task(key="experience:archive-normal")
            old_program=program()
            old_task=task(key="archive:legacy-id")
            historical={"task":old_task.key,"candidate":"old","program":old_program,"behavior":[100,200,300,400],
                        "structure":repr(structure(old_program["ast"])),"quality":.9,"novelty":.8,"cell":[3,3,3,3]}
            app.store.put("archive","legacy-cell",historical)
            assert evidence.archived(app.store,historical) is None
            app.evolution.register_task(old_task)
            assert app._revisit_ready() and await app._revisit()
            assert app.store.get("operational","revisit:old")["experiment_id"]
            result=await app.evolution.improve(target)
            assert result["status"]=="adopted"
            [(candidate_id,record)]=app.store.rows("evolution_candidates",8,status="adopted")
            saved=row(app,candidate_id)
            assert saved["behavioral_novelty"] is None and saved["comparable_behavior_runs"]==0
            assert saved["behavior_probe"]["experiment"]==record["experiment_ids"][0]
            assert saved["behavior_probe"]["program_hash"]==digest(record["proposed_structure"])
            assert evidence.archived(app.store,saved) is not None
            assert app.store.get("archive","legacy-cell")==historical
        finally:
            await app.close()
    asyncio.run(go())


def test_retagging_both_archive_task_and_oracle_cannot_reassign_genuine_sibling_receipt(tmp_path):
    async def go():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            original,sibling=task(key="archive:measured-task"),task(key="archive:same-oracle-sibling")
            alpha,beta=program(),program(1)
            eid,measured=await execute(app,original,alpha)
            app.evolution._archive("original",original,alpha,measured,2,experiment=eid,skills={})
            key,prior=app.store.rows("archive",1)[0]
            assert evidence.archived(app.store,prior)
            expected=evidence._indexed("num","num",measured["inputs"],measured["expected"])
            relabeled={**prior,"task":sibling.key,"behavior_probe":{**prior["behavior_probe"],
                      "oracle":evidence._oracle(sibling.key,("num","num"),expected)}}
            app.store.put("archive",key,relabeled)
            # This is the real original measured output and valid program seal,
            # not a forged numeric vector. Its measured task cannot be changed.
            assert app.store.get("operational","isolated-learning-check:"+eid)["archive_task"]==original.key
            assert evidence.archived(app.store,relabeled) is None
            assert evidence.measure(app.store,sibling,alpha,measured,eid,{}) is None
            sid,reference=await execute(app,sibling,beta)
            app.evolution._archive("sibling",sibling,beta,reference,2,experiment=sid,skills={})
            current=row(app,"sibling")
            assert current["behavioral_status"]=="unmeasured" and current["comparable_behavior_runs"]==0
            assert evidence.archived(app.store,current)
        finally:
            await app.close()
    asyncio.run(go())
