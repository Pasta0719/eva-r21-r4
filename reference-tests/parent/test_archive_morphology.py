"""Static morphology uses validated typed ASTs, not archival display text."""
import asyncio
from dataclasses import replace

import pytest

from eva.app import EVA
from eva.dsl import node
from eva.evolution import archive_evidence, archive_morphology
from eva.learning import Task, select_strategy, structure, synthesize
from test_archive_storage import policy


def artifact(app, candidate):
    return next((i,r) for i,r in app.store.rows("archive",24) if r["candidate"]==candidate)


async def measured(app, task, program, skills=None):
    eid,result=await app.evolution.lab.evaluate(program,task.holdout,skills or {},local_examples=True,
                                               independent_replay=True,archive_task=task.key)
    assert result["passed"] and result["repeatable"] and result["all_examples_matched"]
    return eid,result


@pytest.mark.parametrize(("control","distance","observed","unverified","behavior"),[
    ("forged_label",0.,1,0,0.),
    ("true_shape_change",1.,1,0,0.),
    ("wrong_arity",None,0,1,None),
    ("wrong_type",None,0,1,None),
    ("over_depth",None,0,1,None),
    ("unknown_call",None,0,1,None),
])
def test_actual_protected_learning_does_not_trust_old_label_or_invalid_program(tmp_path,control,distance,observed,unverified,behavior):
    async def go():
        app=EVA(tmp_path/"eva.db",tmp_path/"true-lab")
        try:
            lab=policy()
            strategy=select_strategy(app.store,lab,False)
            proposals,attempts=synthesize(replace(lab,holdout=[]),{},strategy)
            expected=proposals[0]["program"]
            # Use a distinct, lawful archive cell to observe the original
            # independent row unchanged despite ordinary quality replacement
            # of the same cell remaining in force.
            historical_attempts=100 if min(3,int(4/max(attempts,1)))==3 else 1
            previous=expected
            if control=="true_shape_change":
                # Static difference with exactly the same measured behavior
                # on the original oracle; don't mistake it for usefulness.
                previous={**expected,"ast":node("and","bool",expected["ast"],node("const","bool",value=True))}
            eid,minimum=await measured(app,lab,previous)
            app.evolution._archive("genuine-history",lab,previous,minimum,historical_attempts,
                                   experiment=eid,skills={})
            key,record=artifact(app,"genuine-history")
            assert archive_evidence.archived(app.store,record)
            if control=="forged_label":
                record={**record,"structure":"forged arbitrary shape forcing different morphology"}
            elif control not in {"true_shape_change"}:
                if control=="wrong_arity":
                    fake=node("and","bool",node("const","bool",value=True))
                elif control=="wrong_type":
                    fake=node("and","bool",node("const","num",value=7),node("const","bool",value=True))
                elif control=="unknown_call":
                    fake=node("call","bool",node("input","nums"),skill="f"*64)
                else:
                    fake=node("const","bool",value=True)
                    for _ in range(40):
                        fake=node("not","bool",fake)
                record={**record,"structure":"forged missing or divergent morphology","program":{**expected,"ast":fake}}
            app.store.put("archive",key,record)
            before=app.store.get("archive",key)
            app.evolution.register_task(lab)
            await app.tick(wait=True)
            assert app.store.get("operational","activity_dispatch")["decision"]=="local_method_review"
            [(cid,candidate)]=app.store.rows("evolution_candidates",8,status="adopted")
            evaluation=app.store.get("experiments",candidate["experiment_ids"][0])
            assert candidate["proposed_structure"]==expected
            assert evaluation["repeatable"] and evaluation["independent_replay"] and evaluation["all_examples_matched"]
            assert app.store.genome()["cognition_policy"]["edge_skill_id"]
            _,saved=artifact(app,cid)
            assert saved["structural_novelty"]==distance
            assert saved["structural_prior"]==(None if observed else 1.)
            assert saved["structural_status"]==("static_comparison" if observed else "unmeasured")
            assert saved["comparable_structure_runs"]==observed and saved["unverified_structure_runs"]==unverified
            assert saved["behavioral_novelty"]==behavior
            assert saved["behavioral_status"]==("measured" if behavior is not None else "unmeasured")
            assert saved["novelty"]==(.0 if control=="forged_label" else .65)
            assert archive_evidence.archived(app.store,saved) and app.store.get("archive",key)==before
            assert "archive_diagnostic" not in candidate
        finally:
            await app.close()
    asyncio.run(go())


def make_text_task(key, prefix, out, transform):
    def cases(split):
        inputs=[f"  {prefix}-{split} {text}    " for text in ("Ab","CDing","ez","EFFGH","glass","HA")]
        return [(x,transform(x)) for x in inputs]
    return Task(key,"typed text exercise","text",out,cases("training"),cases("probe"))


@pytest.mark.parametrize("tamper",["none","executable","task_alias","missing"])
def test_retained_inactive_content_addressed_dependency_validates_static_only(tmp_path,tamper):
    async def go():
        app=EVA(tmp_path/"eve.db",tmp_path/"actual-worker-lab")
        try:
            start=app.store.genome()["genome_id"]
            a=make_text_task("experience:archive-normalizer","normalization","text",lambda x:x.strip().lower())
            b=make_text_task("experience:archive-trimmed-length","length","num",lambda x:len(x.strip().lower()))
            assert (await app.evolution.improve(a))["status"]=="adopted"
            second=await app.evolution.improve(b)
            assert second["status"]=="adopted" and len(second["used_skills"])==1
            [dep]=second["used_skills"]
            old_key,old=next((kid,r) for kid,r in app.store.rows("archive",16) if r["task"]==b.key)
            assert archive_evidence.archived(app.store,old)
            # Disable that historical skill on the current individual; its
            # authentic local content address remains retained but is not
            # a current capability or execution permission.
            active=app.store.genome()["genome_id"]
            assert app.store.move_genome(active,start)
            assert app.evolution.inherited()=={}
            retained=app.store.get("skills",dep)
            if tamper=="executable":
                changed={"input_type":"text","output_type":"text","ast":node("input","text")}
                app.store.put("skills",dep,{**retained,"executable_representation":changed})
            elif tamper=="task_alias":
                app.store.put("skills",dep,{**retained,"task":"experience:other-title-same-body"})
            elif tamper=="missing":
                app.store.delete("skills",dep)
            valid = tamper=="none"
            contextual=archive_morphology.validated_structure(old["program"],archive_morphology.RetainedCalls(app.store))
            assert contextual==(repr(structure(old["program"]["ast"])) if valid else None)
            assert archive_evidence.archived(app.store,old)  # keep behavioral proof, never do a replay

            # On the exact same historical ASCII oracle, a non-call
            # program independently reproduces the same outputs. The old
            # behavioral proof must still count even if the retained static
            # executable dependency is unavailable or invalid now.
            direct={"input_type":"text","output_type":"num",
                    "ast":node("text_len","num",node("strip","text",node("input","text")))}
            eid,result=await measured(app,b,direct)
            different_cell=100 if old["cell"][1]==3 else 1
            assert app.evolution._archive("static-check",b,direct,result,different_cell,experiment=eid,skills={})==.65
            _,new=artifact(app,"static-check")
            assert new["structural_novelty"]==(1. if valid else None)
            assert new["structural_prior"]==(None if valid else 1.)
            assert new["comparable_structure_runs"]==int(valid)
            assert new["unverified_structure_runs"]==int(not valid)
            assert new["behavioral_novelty"]==0. and new["comparable_behavior_runs"]==1
            assert app.store.get("archive",old_key)==old and app.store.genome()["genome_id"]==start
        finally:
            await app.close()
    asyncio.run(go())
