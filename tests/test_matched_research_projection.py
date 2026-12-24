"""Portable, actual native paired acquisition; synthetic task choice/authority only."""
import asyncio
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
from types import SimpleNamespace
import pytest
from matched_research_projection import Anchor, bind_protected_comparison, project_for_research
from matched_later_dispatch import _verify_closed_result
import sqlite3
from time import time

from automatic_synthetic_material import synthetic_cohort
from eva.kernel import canonical, digest
from eva.laboratory.guarded_input import bound_source
from eva.learning import Task, input_signature, task_description, typed_method_dispatch as dispatch
from eva.learning import typed_method_inheritance as inheritance
from eva.learning.method_selection_binding import bind
from eva.learning.preview_commit_corroboration import _ClosedReadStore
from eva.learning.proposal_methods import propose
from evaluator_ledger import Ledger
import matched_cold_control as control
import matched_factual_capture as capture
from post_cold_attribution import Precommit, ordinary_task_hash
from post_cold_evidence import _index_actual_candidates
from prospective_scope_index import DOMAIN as INDEX_DOMAIN, applicability_verifier
from test_recipe_grounding import local_app
from test_shadow_admission import observed
from test_typed_method_inheritance import real_pending


def ro(path):
    conn=sqlite3.connect(f"file:{path}?mode=ro&immutable=1",uri=True)
    conn.row_factory=sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA trusted_schema=OFF")
    return conn


def test_real_typed_and_full_ordinary_acquisition_share_captured_scope(tmp_path):
    async def go():
        app=local_app(tmp_path)
        try:
            original,_ = await real_pending(app)
            plan=propose("nums","num")[2]
            selected=bind(app.store,original.intent_key,digest(plan))
            manifest,files=synthetic_cohort("later")
            group_spec=manifest["groups"][0]
            for name,content in files.items():
                import json
                await observed(app,tmp_path,name,json.loads(content))
            dataset,group=next(iter(app.experience_learning.tables().items()))
            entries,sources=app.experience_learning._examples(group)
            task_key="experience:"+digest(["nums","num",[
                sorted(canonical([input_signature(x),input_signature(y)]) for x,y in entries[k])
                for k in ("training","holdout")]])
            task=Task(task_key,task_description(group["spec"]),"nums","num",entries["training"],entries["holdout"])
            replay=[x for x, in entries["replay"]]
            scope=digest(["typed-observed-task/1",task.key,sources])

            # Freeze B's independently specified synthetic material before
            # issuing A's fixture seal. The runtime gets only an authenticated
            # leaf, not the blind inputs, labels, or authority to spend it.
            hidden=[[-18005,12,-3],[18083,-199],[-18200,5,19],[18026,-88,0]]
            reference=group_spec["reference"]; nonce="4"*64
            commitment=control.blind_commitment(hidden,reference,nonce=nonce)
            index={"format":INDEX_DOMAIN,"owner":app.store.identity()["id"],"plan":selected.plan_hash,
                   "components":[],"entries":[{"task_scope":scope,"training":digest(task.training),
                                                "blind":commitment,"reservation":digest("fixture reservation")}]}
            # TEST trust only; ordinary app/candidate and lifecycle checks
            # below run actual workers and real SQLite adoption/stopped reads.
            seal=inheritance.PromotionSeal(*[digest(["comparison-test-only",i]) for i in range(3)],
                                            digest(index),selected.intent_hash,selected.plan_hash)
            auth=object()
            owner,parent=app.store.identity()["id"],app.store.genome()["genome_id"]
            seam=inheritance.evaluator_seam(
                verify_pending=lambda store,x,p:seal if x is auth and p==selected else None,
                verify_installed=lambda store,x,who,old:(x,who,old)==(seal,owner,parent))
            inheritance.configure_local(app.store,True)
            install=seam.adopt(app.store,seam.authorize(app.store,selected,auth))
            await app.close()
            app=local_app(tmp_path)
            assert app.store.genome()["genome_id"]==install["genome_id"]
            app.configure(background_reasoning=True,background_enabled=True)
            generation=install["genome_id"]
            epoch=app.store.genome_pointer_epoch(owner,generation)
            base=Precommit(owner,generation,epoch,install["method_id"],digest(plan),scope,
                           ordinary_task_hash(task,replay),commitment,int(time())+150,50)
            session="cognition-session:"+"1"*64
            learning="2"*64
            running="3"*64
            app.store.put("operational",session,{"kind":"cognition_session","id":session,"stage":"learn",
                    "state":"ready","pending":{"running":True,"intent":running}})
            def lease(store,binding):
                return (store.identity()["id"]==owner and binding.method_id==install["method_id"]
                        and binding.applicability_sha256==seal.applicability_sha256)
            allowed=applicability_verifier(read_index=lambda ref:index if ref==seal.applicability_sha256 else None,
                                           checked_components=lambda *_:(),live=lease)
            app.evolution._trusted_typed_nomination=dispatch.trusted_dispatch(
                bind_descendant=seam.bind_descendant,verify_applicability=allowed)
            tape={}
            def publish_before(header,image):
                tape["header"]=header
                tape["image"]=image
                return True
            def publish_after(data):
                tape["completion"]=data
                return True
            actual_improve=app.evolution.improve
            async def native_wrapper(t,**kw):
                assert t==task and kw["_typed_scope_ref"]==scope
                tape["attempt"]=kw["experience_attempt"]
                # Mimic the production call-site attachment, without adding a
                # persisted setting, test path, or extra allowed role action.
                app.evolution.improve=actual_improve
                return await capture.run_matched_actual(app,t,kw["experience_attempt"],task_scope=scope,
                      wall_s=50,source_check=kw["source_check"],publish_before=publish_before,publish_after=publish_after)
            app.evolution.improve=native_wrapper
            result=await app.experience_learning.run(
                ({"id":learning,"origin_table":"operational","origin_id":session},
                 {"aim":"fixture-selected operation","refs":[]},{"D1":(dataset,group)}),
                diagnosis=(dict(gap="capability",dataset="D1",task="fixed scope fixture",reason="fixture"),"mock",learning))
            assert result["state"]=="applied",result
            assert tape["completion"]["status"]=="adopted" and tape["completion"]["typed_method_use"]
            stopped=app.store.path
            await app.close()
            saved=tmp_path/"read-only-before.sqlite"
            saved.write_bytes(tape["image"])
            with closing(ro(saved)) as beforec, closing(ro(stopped)) as afterc:
                before,after=_ClosedReadStore(beforec),_ClosedReadStore(afterc)
                header=tape["header"]; completion=tape["completion"]
                assert header["pointer_epoch"]==base.origin_pointer_epoch
                match=control.Match(base,header["state_sha256"],header["resource_policy_sha256"],
                                    header["attempt_sha256"],capture.factual_record_sha256(header,completion))
                # Real committed records, not a forged POSIX stop lease.
                [(event,experience)]=_index_actual_candidates(before,after,task_key=task.key,
                    method_id=install["method_id"],task_scope=scope)
                assert experience==learning
                ledger=Ledger.provision(tmp_path/"control-ledger.sqlite")
                coordinates=("5"*64,digest([control.DOMAIN,asdict(match)]),commitment,"6"*64)
                assert ledger.register(*coordinates)
                assert ledger.claim(*coordinates)==coordinates
                out=await control.compare_matched_acquisition(before=before,after=after,task=task,
                    public_replay=replay,match=match,attempt=tape["attempt"],event_id=event,
                    experience_id=experience,read_blind=lambda:(hidden,reference,nonce),
                    checked_capture=lambda m,e,x: capture.corroborate_factual_record(header,completion,match=m,
                         snapshot_sha256=header["snapshot_sha256"],typed_use_ref=completion["typed_method_use"],task_key=task.key),
                    source_check=bound_source(lambda:True,before.transaction),ledger=ledger,coordinates=coordinates)
                assert out["status"] in {"validated_acquisition_advantage","matched_blind_accuracy_gain",
                                         "matched_blind_tie","matched_blind_partial_accuracy_gain","matched_blind_accuracy_loss","existing_skill_sufficient","inconclusive"}
                assert out["adoption_allowed"] is False
                receipt=bind_protected_comparison(before,after,task,match,out,
                    original_install_sha256=digest("test configured retained proof"),
                    after_database_sha256=sha256(stopped.read_bytes()).hexdigest(),
                    event=event,experience=experience,stop_lease=lambda:True)
                a=Anchor(**receipt["anchor"])
                # Stub is the already authenticated readback coordinate; this
                # portable test neither proves authority transport nor a WSL stop.
                expected=Anchor(coordinates[1],digest("test configured retained proof"),owner,
                    install["genome_id"],header["pointer_epoch"],after.genome()["genome_id"],
                    after.genome_pointer_epoch(owner,after.genome()["genome_id"]),
                    sha256(stopped.read_bytes()).hexdigest(),install["method_id"],scope,session,
                    event,experience,completion["typed_method_use"].split(":",1)[1])
                assert a==expected
                kwargs=dict(expected=expected,authenticated_sha256=digest(receipt),live=lambda _:True)
                result=project_for_research(receipt,**kwargs)
                assert result=={"kind":"matched_research_comparison",**out}
                # Dedicated stopped host readback. Emulate only root directory
                # custody in this portable test; the B witness is not mocked.
                import matched_research_retention as retention
                from matched_research_projection import corroborate_research_anchor
                from unittest.mock import patch
                import os
                archive=tmp_path/"protected-archive"
                archive.mkdir()
                lease_live=True
                def archive_fd(_path):
                    return os.open(archive,os.O_RDONLY|os.O_DIRECTORY)
                def file_read(path,*,uid,limit,private):
                    assert uid==0 and private and limit==4096
                    return path.read_bytes()
                proof_input=dict(original_install_sha256=expected.original_install_sha256,
                    after_database_sha256=expected.after_database_sha256,event=event,
                    experience=experience,stop_lease=lambda:lease_live)
                witnessed=corroborate_research_anchor(before,after,task,match,**proof_input)
                assert witnessed==expected
                with patch.object(retention,"_state_fd",archive_fd), patch.object(retention,"_file_bytes",file_read):
                    retention.retain_stopped(archive,expected.request_sha256,canonical(receipt).encode(),
                                             live=lambda:lease_live)
                    read=dict(expected=witnessed,authenticated_sha256=digest(receipt),live=lambda _:lease_live)
                    assert retention.read_research_result(archive,**read)==result
                    with pytest.raises(PermissionError,match="unbound_research_projection"):
                        retention.read_research_result(archive,**{**read,"authenticated_sha256":digest("other receipt")})
                    lease_live=False
                    with pytest.raises(PermissionError,match="unbound_research_projection"):
                        retention.read_research_result(archive,**read)
                lease_live=True
                with pytest.raises(PermissionError,match="event_scope_changed"):
                    corroborate_research_anchor(before,after,task,match,**{**proof_input,"experience":digest("unrelated B")})
                lease_live=False
                with pytest.raises(PermissionError,match="evidence_lease_required"):
                    corroborate_research_anchor(before,after,task,match,**proof_input)
                mutable={**receipt,"result":dict(out)}
                calls=0
                def change_during_final_lease(_):
                    nonlocal calls
                    calls+=1
                    if calls==2:
                        mutable["result"].update(status="inconclusive",adoption_allowed=True)
                    return True
                assert project_for_research(mutable,**{**kwargs,"live":change_during_final_lease})==result
                assert calls==2 and mutable["result"]["adoption_allowed"] is True
                assert len(canonical(result).encode())<512
                assert not any(x in canonical(result) for x in
                    (event,experience,scope,a.candidate,a.original_install_sha256,str(hidden[0])))
                pins=dict(proof_sha=a.original_install_sha256,match=match,
                          ticket=SimpleNamespace(request_sha256=coordinates[1]),
                          after_database_sha256=a.after_database_sha256)
                assert _verify_closed_result(receipt,**pins)==out["status"]
                for name, value in (("proof_sha",digest("other proof")),
                                    ("after_database_sha256",digest("other profile"))):
                    with pytest.raises(PermissionError,match="attested_result_scope_changed"):
                        _verify_closed_result(receipt,**{**pins,name:value})
                for name,value in (("intent",digest("other intent")), ("authenticated_sha256",digest("other")),
                                   ("live",lambda _:False)):
                    if name=="intent":
                        with pytest.raises(PermissionError,match="unbound_research_projection"):
                            project_for_research(receipt,**{**kwargs,"expected":replace(expected,experience=value)})
                    else:
                        with pytest.raises(PermissionError,match="unbound_research_projection"):
                            project_for_research(receipt,**{**kwargs,name:value})
                with pytest.raises(PermissionError,match="unbound_research_projection"):
                    project_for_research({**receipt,"result":{**out,"adoption_allowed":True}},**kwargs)
                with pytest.raises(PermissionError,match="event_scope_changed"):
                    bind_protected_comparison(before,after,task,match,out,
                        original_install_sha256=a.original_install_sha256,
                        after_database_sha256=a.after_database_sha256,event=event,
                        experience=digest("wrong B"),stop_lease=lambda:True)
                print("portable actual matched acquisition from precommitted scope + projected result:",out["status"])
        finally:
            if not app.closed:
                await app.close()
    asyncio.run(go())

    
def test_readback_recipient_requires_exact_head_and_live_attestation():
    from matched_research_projection import ColdResearchReceipt, attach_cold_research_context
    from eva.cognition.learning_origin import COMMIT
    from uuid import UUID

    owner,event,candidate=(str(UUID(int=i)) for i in (1,2,3))
    anchor=Anchor(*[digest(x) for x in ("request","A archive")],owner,
        digest("A"),3,digest("B"),4,digest("B stopped bytes"),
        digest("A method"),digest("B scope"),"cognition-session:"+digest("B session"),
        event,digest("B experience"),candidate)
    head=anchor.after_genome
    enabled=True
    result={"kind":"matched_research_comparison","scope":control.DOMAIN,
        "metric":"same_choice_native_acquisition_then_blind_reference","status":"matched_blind_tie",
        "adoption_allowed":False,"task_choice_compared":False,"cpu_rss_matched":False}
    store=SimpleNamespace(identity=lambda:{"id":owner},genome=lambda:{"genome_id":head},
        genome_pointer_epoch=lambda *_:4,get=lambda table,key,_:{"candidate":candidate,
         "genome":anchor.after_genome,"parent_session":anchor.session} if key==COMMIT+event else {})
    app=SimpleNamespace(store=store)

    def attested(a):
        return result if enabled and a==anchor else None

    args=dict(database_sha256=anchor.after_database_sha256,retained_sha256=anchor.original_install_sha256,
              inherited=lambda:SimpleNamespace(method_id=anchor.method))
    received=ColdResearchReceipt(anchor,attested)
    with pytest.raises(PermissionError,match="profile_changed"):
        attach_cold_research_context(app,received,**{**args,"database_sha256":digest("foreign stopped bytes")})
    read=attach_cold_research_context(app,received,**args)
    assert read()==(anchor.request_sha256,event,result)
    result["adoption_allowed"]=True
    assert read() is None
    result["adoption_allowed"]=False
    enabled=False
    assert read() is None
    enabled=True
    head=digest("foreign head")
    assert read() is None
