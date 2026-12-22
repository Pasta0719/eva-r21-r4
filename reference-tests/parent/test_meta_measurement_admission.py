"""Current correctness teacher: genuine local receipts plus pure split controls."""
import asyncio
from dataclasses import asdict, replace

import pytest

from eva.dsl import node
from eva.kernel import digest
from eva.learning import Task, input_signature, meta
from test_cognition_session import app_for, server


def outcome(expected,observed):
    return {"expected":expected,"outputs":observed,
            "all_examples_matched":all(meta._exact(a,b) for a,b in zip(expected,observed))}


@pytest.mark.parametrize("baseline,seeded,attempts,kind,label",[
    ([0,0,0,0],[1,1,1,1],(3,4),"exact_correctness_gain",True),
    ([1,1,1,1],[0,1,0,0],(4,2),"exact_correctness_harm",False),
    ([1,0,0,0],[0,1,1,1],(5,2),"mixed",None),
    ([0,0,0,0],[1,0,0,0],(5,2),"partial_correctness_gain",None),
    ([1,1,0,0],[1,0,0,0],(3,1),"partial_correctness_harm",None),
    ([1,1,1,1],[1,1,1,1],(4,1),"exact_tie_attempt_delta",None),
    ([1,1,1,1],[1,1,1,1],(4,7),"exact_tie_attempt_delta",None),
    ([1,1,1,1],[1,1,1,1],(4,4),"no_measured_benefit",None),
    ([1,1,0,0],[1,1,0,0],(4,1),"no_measured_benefit",None),
])
def test_casewise_exactness_never_conflates_attempts_with_label(baseline,seeded,attempts,kind,label):
    expected=[1,1,1,1]
    pair=[outcome(expected,baseline),outcome(expected,seeded)]
    contrast=meta._contrast(pair,attempts)
    assert contrast.correctness==kind and contrast.label is label
    assert contrast.attempts==("same_attempts" if attempts[0]==attempts[1] else
                               "fewer_attempts" if attempts[0]>attempts[1] else "more_attempts")
    corrupt=[pair[0],{**pair[1],"all_examples_matched":not pair[1]["all_examples_matched"]}]
    assert meta._contrast(corrupt,attempts)==meta.Contrast("incomplete","unavailable",None)


def scalar(key,visible,unseen,goal):
    return Task("test-evidence:"+key,"ordinary synthetic scalar","num","num",
                [(x,goal(x)) for x in visible],[(x,goal(x)) for x in unseen])


def register_pair(store,key,task,receipt):
    store.put("learning_results",key,{"task":task.key,"acquisition_method_trial":{"local_receipt_id":receipt}})


def test_real_native_v4_pairs_visible_alias_overlap_and_bounded_coverage(tmp_path,monkeypatch):
    async def run():
        eva,backend=await app_for(tmp_path,lambda _:server({}))
        try:
            prior=scalar("prior",[-411,-407,-403,405,409,413],[-510,-512,516,518],abs)
            adopted=await eva.evolution.improve(prior)
            recipe=node("abs","num",node("input","num"))
            assert adopted["status"]=="adopted" and adopted["recipe"]==recipe
            genome=eva.store.genome()
            visible=[72,73,74,75,76,77]
            gain=scalar("gain",visible,[-810,-812,-816,-820],abs)
            harm=scalar("harm",visible,[-911,-912,-914,-916],lambda x:x)
            tie=scalar("cost",[-570,-565,-562,563,568,570,572],[-330,-334,331,335],abs)
            # Compare actual native search and replicated Lab worker outcomes.
            items={}
            for t in (gain,harm,tie):
                result=await eva.evolution.compare_acquisition_methods(t,{},[recipe])
                items[t.key]=result["local_receipt_id"]
                register_pair(eva.store,t.key,t,items[t.key])
            copy="copy-of-authentic-gain"
            register_pair(eva.store,copy,gain,items[gain.key])
            for i in range(85):
                eva.store.put("learning_results",f"unrelated-{i}",{"task":"unrelated"})
            before=eva.store.db.total_changes
            report=meta.training_evidence(eva.store)
            assert eva.store.db.total_changes==before
            assert len(meta.harvest(eva.store))==1
            assert report["correctness"]=={"exact_correctness_gain":1,"exact_correctness_harm":1,"exact_tie_attempt_delta":1}
            assert report["verified_pairs"]==3 and report["duplicate_wrappers"]==1
            assert report["history_complete"] and report["qualified_signatures"]==0
            # Two real arms replay an overlapping raw input with the same
            # signed arithmetic expressed as float instead of integer.
            overlap=replace(gain,key="test-evidence:overlap",
                            holdout=[(-810.0,810),(-956,956),(-958,958),(-960,960)])
            overlap_result=await eva.evolution.compare_acquisition_methods(overlap,{},[recipe])
            register_pair(eva.store,"overlap",overlap,overlap_result["local_receipt_id"])
            a=meta.training_evidence(eva.store)
            assert a["overlap_quarantined"]==2
            assert a["verified_pairs"]==4 and a["qualified_signatures"]==0
            eva.store.delete("learning_results",gain.key)
            register_pair(eva.store,gain.key,gain,items[gain.key])
            b=meta.training_evidence(eva.store)
            assert b==a
            # If the bounded window becomes smaller than the history, current
            # genuine receipts still qualify inside the measured scope instead
            # of disabling the teacher permanently.
            monkeypatch.setattr(meta,"HISTORY_ROWS",2)
            eva.store.delete("learning_results","overlap")
            eva.store.delete("learning_results",gain.key)
            eva.store.delete("learning_results",copy)
            eva.store.delete("learning_results",tie.key)
            register_pair(eva.store,"current-harm",harm,items[harm.key])
            bounded=meta.training_evidence(eva.store)
            assert bounded["cohort_complete"] and not bounded["history_complete"]
            assert bounded["bounded_reasons"]==["history_row_limit"]
            assert bounded["verified_pairs"]==1 and bounded["qualified_negative_signatures"]==1
            assert bounded["status"]=="single_class"
            assert report["scope_hash"]!=bounded["scope_hash"]
            assert eva.store.genome()==genome
        finally:
            await eva.close()
            await backend.close()
    asyncio.run(run())


def witness(typ, out, count, label, index, *, shared=None):
    flags=[1.,0.,count/60,float(typ in {"nums","texts","graph"}),float(out in {"num","bool"}),float(typ==out)]
    name=f"simulated-{index}"
    return meta.Witness(f"{typ}>{out}",flags,frozenset((shared or f"case:{name}",)),(f"L:{name}",f"R:{name}"),
                        name,meta.Contrast("exact_correctness_gain" if label is True else
                                           "exact_correctness_harm" if label is False else "no_measured_benefit",
                                           "same_attempts",label),label is True)


def test_teacher_uses_actual_balanced_final_splits_and_stable_scope_signature():
    # Policy-shaping unit only, not a claim about independently signed evidence.
    pool=[witness("num","num",n,True,n) for n in range(4,39)]
    pool += [witness("nums","num",n,True,100+n) for n in range(4,39)]
    pool += [witness("num","num",n,False,n) for n in (50,51)]
    pool += [witness("nums","num",n,False,100+n) for n in (50,51)]
    # Bool and scalar can share feature shape. Use genuinely foreign
    # counts, but include one same-signature neutral control below.
    pool += [witness("bool","bool",n,label,200+n) for n,label in ((42,True),(43,True),(44,False),(45,False),(46,True))]
    pool.append(witness("num","num",46,None,746))
    report={}
    _,good=meta._qualified(pool,report)
    draft,reason=meta._teacher(pool,good)
    assert reason=="eligible"
    task,receipt=draft
    assert (receipt["schema"],receipt["version"])==(meta.TEACHER_SCHEMA,meta.TEACHER_VERSION)
    assert receipt["holdout_family"]=="bool>bool" and receipt["training_families"]==["num>num","nums>num"]
    assert receipt["training_counts"]==dict(positive=4,negative=4)
    assert receipt["holdout_counts"]==dict(positive=2,negative=2)
    assert receipt["dataset_hash"]==digest(asdict(task))
    assert receipt["signature"]==digest([meta.TEACHER_SCHEMA,meta.TEACHER_VERSION,
                                         "bool>bool",task.training,task.holdout])
    assert all(input_signature(x) for x,_ in task.training)
    assert not {input_signature(x) for x,_ in task.training}&{input_signature(x) for x,_ in task.holdout}
    assert not any(row[0][2]==46/60 for row in [*task.training,*task.holdout])
    mixed=[witness("num","num",4,False,894), *pool]
    forward={}
    reverse={}
    _,good_a=meta._qualified(mixed,forward)
    _,good_b=meta._qualified(list(reversed(mixed)),reverse)
    assert meta._teacher(mixed,good_a)==meta._teacher(list(reversed(mixed)),good_b)
    assert forward==reverse


def test_overlap_quarantine_prefers_no_receipt_to_first_collision():
    pool=[witness("num","num",4,True,1,shared="shared"),
          witness("num","num",5,False,2,shared="shared"),
          witness("num","num",5,True,3)]
    report={}
    clean,eligible=meta._qualified(pool,report)
    assert clean==pool[2:] and not eligible
    assert report["overlap_quarantined"]==2 and report["signature_withheld"]==2
