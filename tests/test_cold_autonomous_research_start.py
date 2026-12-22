"""Cold startup seam on an enrolled fixture, not a successful v3 assay."""
import asyncio
from dataclasses import asdict, replace
import os
import socket

import pytest

from cold_operator import _drive_cold_research, _open_cold_research
from continuation_lamq import Transport
from eva.app import EVA
from eva.kernel import canonical, digest
from eva.laboratory.guarded_input import bound_source
from eva.learning import Task
from eva.learning.typed_method_dispatch import DispatchRevoked
from prospective_scope_index import DOMAIN
from eva.learning.independent_method_outcome_receipt import verify_external_receipt
from eva.learning.preview_retained_snapshot import _NAME, _store_retained
from eva.learning.preview_start import _PreviewProfilePin
from eva.learning.retained_install_proof import ProtectedInstall, installed_verifier
from eva.learning.typed_method_inheritance import InheritanceDenied, PromotionSeal, evaluator_seam
from eva.preview_model_transport import BACKEND
from test_independent_method_outcome_receipt import fixture
from test_typed_method_inheritance import real_pending


@pytest.mark.skipif(os.geteuid()==0,reason="retained input requires real non-root disposable owner")
def test_no_fixed_task_or_worker_start_before_exact_inheritance(tmp_path,monkeypatch):
    async def go():
        db=tmp_path/"eva.sqlite"
        app=EVA(db,tmp_path/"lab")
        proof=None
        try:
            selection,plan=await real_pending(app)
            store=app.store
            keys,authority,_,expected,statement=fixture(store)
            task=Task("experience:"+digest("later"),"", "nums","num",
                      [([n, n+2], 2) for n in range(4)],[])
            assert plan["input_type"]==task.input_type and plan["output_type"]==task.output_type
            scope=digest("unseen authorized scope")
            index={"format":DOMAIN,"owner":expected.owner,"plan":selection.plan_hash,
                   "components":[],"entries":[{"task_scope":scope,"training":digest(task.training),
                       "blind":digest("unopened blind"),"reservation":digest("unused reservation")}]}
            expected=replace(expected,intent_hash=selection.intent_hash,plan_hash=selection.plan_hash,
                             applicability_sha256=digest(index))
            raw=canonical({**statement,**asdict(expected)}).encode()
            sig=keys[1].sign(raw)
            receipt=verify_external_receipt(store,raw,sig,expected=expected,selected_plan=plan,
                                            current_evaluator=lambda:authority)
            assert receipt is not None
            seal=PromotionSeal(expected.protocol_precommit,receipt.signed_receipt_sha256,
                               expected.measurement_sha256,expected.applicability_sha256,
                               expected.intent_hash,expected.plan_hash)
            saved=[]
            def persist(_store,link):
                saved.append(ProtectedInstall(link,expected,raw,sig))
                return True
            installed=installed_verifier(protected_lookup=lambda ref:next(
                (item for item in saved if item.link.seal.proof_ref==ref),None),
                current_evaluator=lambda item:authority if item==expected else None)
            seam=evaluator_seam(verify_pending=lambda *_:seal,verify_installed=installed,
                                verify_parent=lambda _,claimed,owner,parent:
                                    (claimed,owner,parent)==(seal,expected.owner,expected.evaluated_parent),
                                record_install=persist)
            seam.adopt(store,seam.authorize(store,selection,object()))
            [proof]=saved
        finally:
            await app.close()
        db.chmod(0o600)
        (tmp_path/"lab").chmod(0o700)
        backup=db.with_suffix(".sqlite.backup")
        if backup.exists():
            backup.chmod(0o600)
        rs=tmp_path.stat(); ds=db.stat()
        pin=_PreviewProfilePin(tmp_path,(rs.st_dev,rs.st_ino),(ds.st_dev,ds.st_ino),expected.owner)
        capsule=tmp_path/"protected"
        capsule.mkdir(mode=0o700)
        directory=os.open(capsule,os.O_RDONLY|os.O_DIRECTORY)
        start=[]
        async def observed(app):
            assert app._autonomous_research
            assert set(app.registry.transports)=={BACKEND}
            assert app.registry.transports[BACKEND].delegate is relay
            assert app.store.genome()["genome_id"]==proof.link.installed_child
            start.append(app)
        monkeypatch.setattr(EVA,"start",observed)
        live=True
        def current(wanted):
            return authority if live and wanted==expected else None
        a,b=socket.socketpair(type=socket.SOCK_SEQPACKET)
        try:
            pin_hash=_store_retained(directory,proof,current_evaluator=current,
                                     corroborate_committed=lambda left,right:left==proof.link and right==expected)
            fd=os.open(capsule/_NAME,os.O_RDONLY)
            try:
                relay=Transport(a)
                args=dict(pin=pin,snapshot_fd=fd,snapshot_sha256=pin_hash,operator_uid=os.geteuid(),
                          current_evaluator=current,transport=relay)
                # Revocation refuses before registering any worker/model activity.
                live=False
                with pytest.raises(InheritanceDenied):
                    await _open_cold_research(**args)
                assert not start
                live=True
                reads=[]
                def read_index(ref):
                    reads.append(ref)
                    return index if ref==expected.applicability_sha256 else None

                with pytest.raises(PermissionError,match="relay_or_pin_required"):
                    await _open_cold_research(**args,capture_matched=True)
                cold,verify=await _open_cold_research(**args,scope_index_reader=read_index,
                                                     capture_matched=True)
                try:
                    assert start==[cold] and verify().method_id==proof.link.method_id
                    assert not (tmp_path/"later-task.json").exists() and not reads
                    nomination=cold._typed_startup_nomination # start() is stubbed in this phase test
                    checked=bound_source(lambda:True,cold.store.transaction)
                    outside=await nomination(cold.store,task,scope_ref=digest("other choice"),source_check=checked)
                    assert outside.status=="incumbent_no_proven_applicability" and outside.nomination is None
                    from eva.cognition.experience_learning import PAIRED_OUTSIDE_SCOPE
                    runner=cold.experience_learning._protected_paired_acquisition
                    assert await runner(task,{},task_scope=digest("other choice"),source_check=lambda:True) is PAIRED_OUTSIDE_SCOPE
                    assert not (tmp_path/"matched-factual").exists()
                    inside=await nomination(cold.store,task,scope_ref=scope,source_check=checked)
                    assert inside.status in {"typed_training_nomination","incumbent_typed_training_abstained"}
                    assert reads and all(ref==expected.applicability_sha256 for ref in reads)
                    original=index["entries"][0]["blind"]
                    index["entries"][0]["blind"]=digest("changed blind")
                    with pytest.raises(DispatchRevoked,match="not_committed"):
                        await nomination(cold.store,task,scope_ref=scope,source_check=checked)
                    index["entries"][0]["blind"]=original
                    live=False
                    with pytest.raises(InheritanceDenied):
                        verify()
                finally:
                    await cold.close()

                # The lifecycle wrapper must close before acknowledging on
                # the model channel, and must not start on a revoked receipt.
                from types import SimpleNamespace
                import continuation_runtime
                stop_events=[]
                async def finished(self,status):
                    assert self is relay and start[-1].closed
                    stop_events.append(status)
                monkeypatch.setattr(Transport, "finish", finished)
                tick=iter((0, 11))
                monkeypatch.setattr(continuation_runtime,"time",SimpleNamespace(monotonic=lambda: next(tick)))
                with pytest.raises(InheritanceDenied):
                    await _drive_cold_research(seconds=10,**args)
                assert len(start)==1 and not stop_events
                live=True
                assert await _drive_cold_research(seconds=10,**args)=="model_unavailable"
                assert len(start)==2 and stop_events==["model_unavailable"]
            finally:
                os.close(fd)
        finally:
            os.close(directory)
            a.close(); b.close()
    asyncio.run(go())


def test_matched_stop_waits_for_exact_applied_attempt_and_checks_live_head(monkeypatch):
    from types import SimpleNamespace
    import continuation_runtime
    from cold_operator import _matched_stop_ready
    from eva.app import EVA

    attempt = {"owner":"experience-b","parent":"ordinary-b"}
    typed_ref = "typed-method-acquisition:b"
    rows = {
        ("experience_learning","experience-b"): {
            "state":"replaying","task":"task-b","evaluation_origin":"own_attempt",
            "evaluation_attempt":attempt},
        ("operational",typed_ref): {"status":"adopted","method_id":"method-a","plan_sha256":"plan-a"},
        ("generation_history","child"): {"previous":"parent"},
    }
    alive = True
    epoch = 6
    verify_count = 0
    def verify():
        nonlocal verify_count
        verify_count += 1
        if not alive:
            raise PermissionError("revoked")
        return SimpleNamespace(method_id="method-a",plan_hash="plan-a")
    store = SimpleNamespace(get=lambda table,key,default=None: rows.get((table,key),default),
              identity=lambda: {"id":"eva"},genome=lambda: {"genome_id":"child"},
              genome_pointer_epoch=lambda owner,head: epoch if (owner,head)==("eva","child") else None)
    ready = lambda: _matched_stop_ready(store,verify,attempt,"task-b",typed_ref,"parent",5)
    exp = rows["experience_learning","experience-b"]
    assert not ready()
    exp.update(state="applied",evaluation_attempt={"owner":"experience-b","parent":"other"})
    assert not ready()
    exp.update(evaluation_attempt=attempt)
    assert ready()
    host = SimpleNamespace(store=store,_protected_cold_stop_ready=ready,
                           workers={},_session_idle_after_dispatch="unchanged")
    assert asyncio.run(continuation_runtime.await_ordinary_stop(host,10,verify=verify)) == "matched_acquisition_stopped"
    # No action dispatch (or indexing) may advance the just-observed head.
    asyncio.run(EVA._session_tick(host,wait=False))
    assert host._session_idle_after_dispatch == "unchanged"
    epoch = 7
    with pytest.raises(PermissionError,match="preview_matched_applied_head_changed"):
        ready()
    alive = False
    with pytest.raises(PermissionError,match="revoked"):
        ready()
    assert verify_count >= 7
