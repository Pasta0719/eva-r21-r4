import asyncio
from dataclasses import replace
import json
import sys

import pytest

from eva.dsl import node
from eva.learning import Task
from eva.learning.shadow_admission import AdmissionError, SelectedPlan, ShadowAdmission, Source, Ticket
from test_composition_probe import fresh_targets
from test_method_outcomes import fixture

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="isolated shadow search is Linux-only")


async def observed(app, folder, filename, doc, **kw):
    path=folder/filename
    path.write_text(json.dumps(doc,ensure_ascii=False),encoding="utf-8")
    key=await app.perception.import_file(path,**kw)
    await app.tick(wait=True)
    assert app.store.get("observed_documents",key)["status"]=="complete"
    return Source(key,app.store.get("observed_documents",key)["sha256"])


async def staged(app, tmp_path):
    plans=[]
    for i,target in enumerate(fresh_targets()[:2]):
        n=node("input",target.input_type)
        ast=(node("concat","text",node("lower","text",n),node("strip","text",n)) if i==0 else
             node("add","num",node("mean","num",n),node("median","num",n)))
        reference={"input_type":target.input_type,"output_type":target.output_type,"ast":ast}
        shared={"format":"eva-observed-examples/1","schema":{"dataset":f"local-shadow-{i}","context":"private selection sentinel",
                         "criterion":"independent supervised examples","input_type":target.input_type,"output_type":target.output_type}}
        sources=[]
        for split, rows in [("training",target.training),("holdout",target.holdout),
                            ("replay",[[" REPLAY-NOT-A-LABEL "]] if i==0 else [[[3.11,2.42,8.89]]])]:
            sources.append(await observed(app,tmp_path,f"shadow-{i}-{split}.json",{**shared,"split":split,"rows":rows}))
        plans.append(SelectedPlan(*sources,reference))
    return plans


def test_explicit_exact_local_splits_independently_checked_and_summary_only(tmp_path):
    async def go():
        app,backend,_,_,methods=await fixture(tmp_path)
        try:
            selected=await staged(app,tmp_path)
            gate=ShadowAdmission(app)
            with pytest.raises(AdmissionError,match="explicit_selection_approval"):
                await gate.prove(Ticket("manual_selection_not_authorization"))
            with pytest.raises(AdmissionError,match="reproduced_local_reference"):
                await gate.run(Ticket("raw_record_not_authorization"))
            before=app.store.db.serialize()
            approval=gate.confirm_trusted_local_selection(selected,methods)
            token=await gate.prove(approval)
            with pytest.raises(AdmissionError,match="explicit_selection_approval"):
                await gate.prove(approval)
            summary=await gate.run(token)
            assert app.store.db.serialize()==before
            assert summary["reference_checks"]==2 and summary["live_adoption_allowed"] is False
            assert [(x["baseline"]["exact_matches"],x["shadow"]["exact_matches"]) for x in summary["outcomes"]]==[(0,4),(0,4)]
            assert [x["cases"] for x in summary["outcomes"]]==[4,4]
            assert {key for row in summary["outcomes"] for key in row}=={"cases","baseline","shadow","worker_wall_s"}
            assert not any(value in json.dumps(summary) for value in ("private selection sentinel","REPLAY-NOT-A-LABEL","program_hash","holdout","dataset:"))
            with pytest.raises(AdmissionError,match="reproduced_local_reference"):
                await gate.run(token)
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_rejects_nonauthoritative_sources_stale_permission_and_known_prior_evaluation(tmp_path):
    async def go():
        app,backend,_,_,methods=await fixture(tmp_path)
        try:
            selected=await staged(app,tmp_path)
            gate=ShadowAdmission(app)
            with pytest.raises(AdmissionError,match="two_to_eight"):
                gate.confirm_trusted_local_selection(selected[:1],methods)
            ordinary=await observed(app,tmp_path,"no-oracle.json",{"note":"ordinary supplemental data"})
            with pytest.raises(AdmissionError,match="not_an_explicit_typed_split"):
                gate.confirm_trusted_local_selection([replace(selected[0],training=ordinary),selected[1]],methods)
            attachment=await observed(app,tmp_path,"not-global.json",{"note":"attached"},reply_request="conversation-scoped")
            with pytest.raises(AdmissionError,match="not_manual_local_observation"):
                gate.confirm_trusted_local_selection([replace(selected[0],training=attachment),selected[1]],methods)
            fake="non-observation"
            row=app.store.get("observed_documents",selected[0].holdout.observation)
            app.store.put("observed_documents",fake,{**row,"id":fake,"content_owner":row["id"]})
            with pytest.raises(AdmissionError,match="not_manual_local_observation"):
                gate.confirm_trusted_local_selection([replace(selected[0],holdout=Source(fake,row["sha256"])),selected[1]],methods)
            wrong_reference={**selected[0].reference,"ast":node("strip","text",node("input","text"))}
            ticket=gate.confirm_trusted_local_selection([replace(selected[0],reference=wrong_reference),selected[1]],methods)
            with pytest.raises(AdmissionError,match="reference_disagrees"):
                await gate.prove(ticket)
            ticket=gate.confirm_trusted_local_selection(selected,methods)
            app.perception.configure("files",False)
            with pytest.raises(AdmissionError,match="generation_or_permission_changed"):
                await gate.prove(ticket)
            ticket=gate.confirm_trusted_local_selection(selected,methods)
            chunk=f"{selected[0].training.observation}:00000000"
            raw=app.store.get("document_chunks",chunk)
            changed=raw["text"].replace("private selection sentinel","PRIVATE selection sentinel")
            assert len(changed)==len(raw["text"]) and changed!=raw["text"]
            app.store.put("document_chunks",chunk,{**raw,"text":changed})
            with pytest.raises(AdmissionError,match="source_changed"):
                await gate.prove(ticket)
            app.store.put("document_chunks",chunk,raw)
            ticket=gate.confirm_trusted_local_selection(selected,methods)
            incidental = Task("unrelated:normalize-numbers","", "nums", "nums",
                [(x, sorted(x)) for x in ([301,2],[319,4,111],[333,-4,2],[356,99,-3])],
                [(x, sorted(x)) for x in ([400,-2],[429,4,18],[488,7,6],[456,28,-9])])
            assert (await app.evolution.improve(incidental))["status"]=="adopted"
            with pytest.raises(AdmissionError,match="generation_or_permission_changed"):
                await gate.prove(ticket)
            x,y=fresh_targets()[0].holdout[0]
            await app.evolution.lab.evaluate(selected[0].reference,[(x,y)],{},local_examples=True,independent_replay=True)
            with pytest.raises(AdmissionError,match="prior_evaluation"):
                gate.confirm_trusted_local_selection(selected,methods)
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_foreground_preempts_real_shadow_and_no_concurrent_shadow(tmp_path):
    async def go():
        app,backend,_,_,methods=await fixture(tmp_path)
        try:
            selected=await staged(app,tmp_path)
            first,second=ShadowAdmission(app),ShadowAdmission(app)
            proof=await first.prove(first.confirm_trusted_local_selection(selected,methods))
            another=await second.prove(second.confirm_trusted_local_selection(selected,methods))
            prior=app.store.db.serialize()
            begun=asyncio.create_task(first.run(proof))
            await asyncio.sleep(.075)
            assert not begun.done()
            with pytest.raises(AdmissionError,match="already_running"):
                await second.run(another)
            assert not begun.done()
            app.chat_pending=True
            with pytest.raises(AdmissionError,match="foreground_or_stop"):
                await asyncio.wait_for(begun,4)
            app.chat_pending=False
            assert app.store.db.serialize()==prior
            assert await second.prove(second.confirm_trusted_local_selection(selected,methods))
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
