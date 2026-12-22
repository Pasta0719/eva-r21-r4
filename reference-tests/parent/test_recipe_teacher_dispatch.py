"""Normal scheduler contract; mocked teacher proof, real persistence/reopen."""
from dataclasses import asdict, replace
import asyncio

import pytest

from eva.app import EVA
from eva.kernel import digest
from eva.learning import Task, meta, teacher_dispatch as td


def dataset(n):
    return Task(td.RECIPE_TASK,"bounded test teacher","nums","bool",
                [([1,0,x/400,0,1,1],bool(x%2)) for x in range(n,n+8)],
                [([1,0,x/400,0,1,1],bool(x%2)) for x in range(n+25,n+29)])


def lab_app(tmp):
    app=EVA(tmp/"evidence.db",tmp/"lab")
    app.configure(background_enabled=True,background_reasoning=True,
                  initiative=False,semantic_memory=False)
    app.resources.pressure=lambda *_:.1
    app.resources.storage_available=lambda *_:True
    app._local_think_ready=lambda:False
    return app


def mock_receipt(task,details=None):
    stem=[meta.TEACHER_SCHEMA,meta.TEACHER_VERSION,"num>num"]
    return {"schema":stem[0],"version":stem[1],"holdout_family":stem[2],
            "dataset_hash":digest(asdict(task)),"signature":digest(stem+[task.training,task.holdout]),
            **(details or {})}


def test_normal_reopen_waits_for_different_evidence_and_preserves_legacy(tmp_path,monkeypatch):
    async def run():
        old=dataset(0)
        app=lab_app(tmp_path)
        store=app.store
        store.put("operational",td.DATASET_KEY,{"kind":"dataset","task":asdict(old)})
        store.put("operational","recipe_policy_proposal",{"holdout_family":"num>num",
                  "signature":digest([old.training,old.holdout,"num>num"])})
        store.put("operational","learned:"+td.RECIPE_TASK,{"status":"rejected","attempts":1})
        identity=store.identity(); genome=store.genome(); legacy=store.get("operational",td.DATASET_KEY)
        await app.close()
        app=lab_app(tmp_path)
        calls=[]
        deck=[None]
        monkeypatch.setattr(meta,"proposal",lambda _:deck[0])
        async def reject(task, **_):
            calls.append(digest(asdict(task)))
            return {"status":"rejected"}
        monkeypatch.setattr(app.evolution,"improve",reject)
        try:
            await app.tick(wait=True)
            assert calls==[]
            new=dataset(100)
            stale={**mock_receipt(new),"version":0}
            deck[0]=(new,stale)
            await app.tick(wait=True)
            assert calls==[]
            deck[0]=(new,mock_receipt(new))
            await app.tick(wait=True)
            deck[0]=(new,mock_receipt(new,{"nonsemantic_annotation":4}))
            await app.tick(wait=True)
            permuted=replace(new,description="relabel",training=new.training[::-1],holdout=new.holdout[::-1])
            deck[0]=(permuted,mock_receipt(permuted))
            await app.tick(wait=True)
            after=dataset(200)
            deck[0]=(after,mock_receipt(after))
            await app.tick(wait=True)
            assert calls==[digest(asdict(new)),digest(asdict(after))]
            assert app.store.identity()==identity and app.store.genome()==genome
            assert app.store.get("operational",td.DATASET_KEY)==legacy
            assert app.store.get("operational","learned:"+td.RECIPE_TASK)=={"status":"rejected","attempts":1}
        finally:
            await app.close()
    asyncio.run(run())


def test_automatic_waiting_worker_rechecks_proof_and_yields_to_registered_data(tmp_path,monkeypatch):
    async def run():
        app=lab_app(tmp_path)
        first=dataset(0)
        deck=[(first,mock_receipt(first))]
        monkeypatch.setattr(meta,"proposal",lambda _:deck[0])
        calls=[]
        async def reject(task, **_):
            calls.append(digest(asdict(task)))
            return {"status":"rejected"}
        monkeypatch.setattr(app.evolution,"improve",reject)
        try:
            async with app.worker_lock:
                await app.tick(wait=False)
                assert "local_method_review" in app.workers
                deck[0]=None
            await asyncio.gather(*tuple(app.workers.values()))
            assert not calls
            deck[0]=(first,mock_receipt(first))
            async with app.worker_lock:
                await app.tick(wait=False)
                assert "local_method_review" in app.workers
                user=dataset(200)
                app.evolution.register_task(user)
            await asyncio.gather(*tuple(app.workers.values()))
            assert not calls
            await app.tick(wait=True)
            assert calls==[digest(asdict(user))]
            assert td.explicit_available(app.store)
        finally:
            await app.close()
    asyncio.run(run())


def test_explicit_reregistration_can_identify_previously_ambiguous_legacy(tmp_path):
    async def run():
        app=lab_app(tmp_path)
        task=dataset(0)
        try:
            store=app.store
            store.put("operational",td.DATASET_KEY,{"kind":"dataset","task":asdict(task)})
            store.put("operational","recipe_policy_proposal",{"holdout_family":"num>num",
                      "signature":digest([task.training,task.holdout,"num>num"])})
            assert not td.explicit_available(store)
            assert app.evolution.next_task(key=td.RECIPE_TASK,include_diagnostics=False) is None
            store.delete("operational","recipe_policy_proposal")
            assert not td.explicit_available(store)
            assert app.evolution.next_task(key=td.RECIPE_TASK,include_diagnostics=False) is None
            app.evolution.register_task(task)
            assert td.explicit_available(store)
            assert app.evolution.next_task(key=td.RECIPE_TASK,include_diagnostics=False) is not None
        finally:
            await app.close()
    asyncio.run(run())


def test_reserved_attempt_survives_reopen_and_changed_teacher_can_run(tmp_path,monkeypatch):
    async def run():
        task=dataset(0)
        deck=[(task,mock_receipt(task))]
        monkeypatch.setattr(meta,"proposal",lambda _:deck[0])
        app=lab_app(tmp_path)
        chosen,origin=td.prepare(app.store)
        assert td.reserve(app.store,chosen,origin)
        assert not td.reserve(app.store,chosen,origin)
        # Actual close/open with the durable state which a hard exit would
        # leave. No artificial completion or error receipt is inserted.
        await app.close()
        app=lab_app(tmp_path)
        calls=[]
        async def reject(task, **_):
            calls.append(digest(asdict(task)))
            return {"status":"rejected"}
        monkeypatch.setattr(app.evolution,"improve",reject)
        try:
            await app.tick(wait=True)
            assert calls==[]
            assert app.store.get("operational",td.review_key(origin))["status"]=="reserved"
            new=dataset(300)
            deck[0]=(new,mock_receipt(new))
            await app.tick(wait=True)
            assert calls==[digest(asdict(new))]
        finally:
            await app.close()
    asyncio.run(run())


def test_queued_automatic_review_honors_explicit_pause_before_worker_entry(tmp_path,monkeypatch):
    async def run():
        app=lab_app(tmp_path)
        task=dataset(0)
        monkeypatch.setattr(meta,"proposal",lambda _:(task,mock_receipt(task)))
        calls=[]
        async def reject(_task, **_):
            calls.append(1)
            return {"status":"rejected"}
        monkeypatch.setattr(app.evolution,"improve",reject)
        try:
            async with app.worker_lock:
                await app.tick(wait=False)
                assert "local_method_review" in app.workers
                app.configure(background_reasoning=False)
            await asyncio.gather(*tuple(app.workers.values()))
            assert calls==[]
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            assert calls==[1]
        finally:
            await app.close()
    asyncio.run(run())


@pytest.mark.parametrize("manual_arrives",[False,True])
def test_real_lab_teacher_result_keeps_manual_owner_independent(tmp_path,monkeypatch,manual_arrives):
    from test_method_inheritance import gates
    async def run():
        app=lab_app(tmp_path)
        task=gates(td.RECIPE_TASK)
        manual=dataset(300)
        monkeypatch.setattr(meta,"proposal",lambda _:(task,mock_receipt(task)))
        evaluations=[]
        parent=app.store.genome()["genome_id"]
        evaluate=app.evolution.lab.evaluate
        async def wrapped(*args,**kw):
            exp,actual=await evaluate(*args,**kw)
            evaluations.append((exp,actual))
            if manual_arrives and len(evaluations)==1:
                app.evolution.register_task(manual)
            return exp,actual
        monkeypatch.setattr(app.evolution.lab,"evaluate",wrapped)
        try:
            prepared=td.prepare(app.store)
            assert prepared
            _,origin=prepared
            await app.tick(wait=True)
            assert any(row["independent_replay"] and row["passed"] for _,row in evaluations)
            assert app.store.get("operational","learned:"+td.RECIPE_TASK) is None
            if manual_arrives:
                assert app.store.genome()["genome_id"]==parent
                assert td.matches_explicit(app.store,manual)
                assert app.evolution.next_task(key=td.RECIPE_TASK,include_diagnostics=False)
                assert app.store.get("operational",td.review_key(origin))["status"]=="interrupted"
                assert app.store.get("operational",td.outcome_key(origin)) is None
                assert any(row.get("reason")=="automatic_teacher_evidence_superseded"
                           for _,row in app.store.rows("learning_results"))
            else:
                assert app.store.genome()["genome_id"]!=parent
                assert app.store.get("operational",td.outcome_key(origin))["status"]=="adopted"
                assert app.store.get("operational",td.review_key(origin))["status"]=="adopted"
        finally:
            await app.close()
    asyncio.run(run())
