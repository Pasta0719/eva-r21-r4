"""Actual normal learning keeps an independent result despite corrupt archival metadata."""
import asyncio
import json

import pytest

from eva.app import EVA
from eva.dsl import node
from eva.evolution import archive_evidence, archive_storage
from eva.learning import Task


def policy():
    def examples(start):
        return [([value,p/100,0.,0.,.75,0.],bool(value)) for p in range(start,start+8) for value in (0.,1.)]
    return Task("policy:cognition_edge","independent typed local method","nums","bool",examples(4),examples(22))


def setup_legacy(store, qualities):
    with store.transaction():
        store.db.executemany("INSERT INTO archive VALUES (?,?,?)",(
            (f"legacy-{seq:03d}",json.dumps({"task":f"old:{seq}","quality":quality,"behavior":[seq]}),
             "2000-01-01T00:00:00+00:00") for seq,quality in enumerate(qualities)))


def raw(store,key):
    found=store.db.execute("SELECT CAST(body AS BLOB),CAST(updated AS BLOB) FROM archive WHERE id=?",(key,)).fetchone()
    return tuple(found) if found else None


@pytest.mark.parametrize("full",[False,True])
def test_normal_local_method_dispatch_preserves_bad_history_and_commits_real_learning(tmp_path, full):
    async def go():
        app=EVA(tmp_path/"before.db",tmp_path/"actual-lab")
        try:
            samples={
                "no-rank":b'{"task":"old:documented","behavior":[1]}',
                "raw-invalid-utf8":b'{"task":"bad=\xff","quality":.5}',
                "raw-bad-json":b'not json',
                "nonfinite":b'{"task":"old:nonfinite","quality":NaN}',
                "infinite-exponent":b'{"task":"old:infinity","quality":1e999}',
                "dup-rank":b'{"task":"old:dup","quality":0.1,"quality":0.7}',
                "bool-rank":b'{"task":"old:boolean","quality":true}',
                "string-rank":b'{"task":"old:string","quality":"0.2"}',
                "bad-stamp":b'{"task":"old:stamp","quality":0.4}',
            }
            with app.store.transaction():
                for key,body in samples.items():
                    stamp=b'bad-stamp\xff' if key=="bad-stamp" else b'2001-01-01T00:00:00+00:00'
                    app.store.db.execute("INSERT INTO archive VALUES (?,CAST(? AS TEXT),CAST(? AS TEXT))",(key,body,stamp))
            old_copies={key:raw(app.store,key) for key in samples}
            setup_legacy(app.store,[.25]*(archive_storage.CAPACITY-len(samples) if full else 1))
            app.evolution.register_task(policy())
            identity=app.store.identity()["id"]
            await app.tick(wait=True)
            assert app.store.get("operational","activity_dispatch")["decision"]=="local_method_review"
            [(candidate_id,candidate)] = app.store.rows("evolution_candidates",10,status="adopted")
            [eid]=candidate["experiment_ids"]
            actual=app.store.get("experiments",eid)
            assert actual["repeatable"] and actual["independent_replay"] and actual["all_examples_matched"]
            assert app.store.genome()["cognition_policy"]["edge_skill_id"] and app.store.identity()["id"]==identity
            assert {"adopted"}=={r["status"] for _,r in app.store.rows("learning_results",6)}
            assert not app.store.db.execute("SELECT 1 FROM sync_events WHERE table_name='archive'").fetchone()
            assert {key:raw(app.store,key) for key in samples}==old_copies
            if full:
                assert candidate["archive"] is None and candidate["archive_diagnostic"] == {
                    "status":"unscored","reason":"archive_capacity_unrankable"}
                assert app.store.db.execute("SELECT COUNT(*) FROM archive").fetchone()[0]==archive_storage.CAPACITY
            else:
                assert type(candidate["archive"]) is float and not candidate.get("archive_diagnostic")
                valid=[row for row in archive_storage.scan(app.store) if row.quality is not None]
                assert len(valid)==2
                artifact=next(app.store.get("archive",row.key) for row in valid if not row.key.startswith("legacy-"))
                assert artifact["candidate"]==candidate_id and archive_evidence.archived(app.store,artifact)
        finally:
            await app.close()
    asyncio.run(go())


async def evaluate_identity(app,key="archive:direct"):
    expr={"input_type":"num","output_type":"num","ast":node("input","num")}
    fixture=Task(key,"numeric identity","num","num",[(i,i) for i in (-4,-3,-2,-1)],[(i,i) for i in (1,2,3,4)])
    eid,result=await app.evolution.lab.evaluate(expr,fixture.holdout,{},local_examples=True,
                                               independent_replay=True,archive_task=fixture.key)
    assert result["passed"] and result["repeatable"]
    return fixture,expr,eid,result


def test_invalid_same_cell_is_unscored_not_overwritten_by_valid_different_receipt(tmp_path):
    async def go():
        app=EVA(tmp_path/"cell.db",tmp_path/"actual-lab")
        try:
            task,expr,eid,result=await evaluate_identity(app)
            assert app.evolution._archive("outer-a",task,expr,result,5,experiment=eid,skills={})==.65
            [entry]=archive_storage.scan(app.store)
            corrupt=b'{"task":"old:protected-cell","quality":null,"program":{"input_type":"num","output_type":"num"}}'
            app.store.db.execute("UPDATE archive SET body=CAST(? AS TEXT) WHERE id=?",(corrupt,entry.key))
            snapshot=raw(app.store,entry.key)
            same,prog,other,another=await evaluate_identity(app)
            diag={}
            assert app.evolution._archive("outer-b",same,prog,another,5,
                                         experiment=other,skills={},diagnostic=diag) is None
            assert diag=={"status":"unscored","reason":"archive_incumbent_unrankable"}
            assert raw(app.store,entry.key)==snapshot
            assert eid!=other and app.store.get("experiments",other)["passed"]
        finally:
            await app.close()
    asyncio.run(go())


def test_valid_old_numeric_order_and_ties_preserved_under_bounded_prune(tmp_path):
    async def go():
        app=EVA(tmp_path/"tie.db",tmp_path/"actual-lab")
        try:
            setup_legacy(app.store,[.25]*(archive_storage.CAPACITY-1)+[.75])
            old={r.key:raw(app.store,r.key) for r in archive_storage.scan(app.store)}
            task,expr,eid,result=await evaluate_identity(app)
            assert app.evolution._archive("new",task,expr,result,5,experiment=eid,skills={})==.65
            retained=archive_storage.scan(app.store)
            new=[r for r in retained if not r.key.startswith("legacy-")]
            assert len(retained)==archive_storage.CAPACITY and len(new)==1 and new[0].quality>.75
            # Equal-quality cells with identical timestamps retain the exact
            # previous ascending ID tie order. The numeric higher row remains.
            assert raw(app.store,"legacy-094") is None
            assert all(raw(app.store,k)==v for k,v in old.items() if k!="legacy-094")
            assert archive_evidence.archived(app.store,app.store.get("archive",new[0].key))
        finally:
            await app.close()
    asyncio.run(go())


@pytest.mark.parametrize(("bound","value"),[("SCAN_LIMIT",1),("SCAN_BYTES",30)])
def test_ambiguous_archive_scan_budget_never_prunes_or_changes_good_history(tmp_path,monkeypatch,bound,value):
    async def go():
        app=EVA(tmp_path/"limit.db",tmp_path/"actual-lab")
        try:
            setup_legacy(app.store,[.1,.2])
            copies={f"legacy-{i:03d}":raw(app.store,f"legacy-{i:03d}") for i in range(2)}
            monkeypatch.setattr(archive_storage,bound,value)
            task,expr,eid,result=await evaluate_identity(app)
            diag={}
            assert app.evolution._archive("new",task,expr,result,5,experiment=eid,skills={},diagnostic=diag) is None
            assert diag=={"status":"unscored","reason":"archive_inventory_limit"}
            assert {k:raw(app.store,k) for k in copies}==copies
            assert app.store.db.execute("SELECT COUNT(*) FROM archive").fetchone()[0]==2
        finally:
            await app.close()
    asyncio.run(go())


def test_tied_timestamp_overlimit_does_not_scale_scan_or_read_any_json(tmp_path,monkeypatch,capsys):
    async def go():
        observed=[]
        def forbidden(*args):
            raise AssertionError("oversized archive must not decode a payload")
        monkeypatch.setattr(archive_storage,"_prepare",forbidden)
        for count in (archive_storage.SCAN_LIMIT+1, 23_000):
            app=EVA(tmp_path/f"{count}.db",tmp_path/"actual-lab")
            try:
                with app.store.transaction():
                    app.store.db.executemany("INSERT INTO archive VALUES (?,?,?)",
                        ((f"legacy-row-{i:05d}",'{"quality":0.3,"task":"old"}',"same timestamp")
                         for i in range(count)))
                task,expr,eid,result=await evaluate_identity(app)
                calls,sql=[],[]
                def step():
                    calls.append(1)
                    return 0
                app.store.db.set_progress_handler(step,100)
                app.store.db.set_trace_callback(sql.append)
                detail={}
                assert app.evolution._archive("new",task,expr,result,5,experiment=eid,
                                              skills={},diagnostic=detail) is None
                app.store.db.set_progress_handler(None,0)
                app.store.db.set_trace_callback(None)
                assert detail=={"status":"unscored","reason":"archive_inventory_limit"}
                observed.append(len(calls))
                reads=[s.strip() for s in sql if s.lstrip().upper().startswith("SELECT")]
                assert reads==["SELECT rowid FROM archive LIMIT "+str(archive_storage.SCAN_LIMIT+1)]
                assert app.store.db.execute("SELECT COUNT(*) FROM archive").fetchone()[0]==count
            finally:
                app.store.db.set_progress_handler(None,0)
                app.store.db.set_trace_callback(None)
                await app.close()
        print("Over-limit tied-row writer cost (/100 SQLite VM operations):",observed)
        assert observed[0]==observed[1] and observed[1]<=15
    asyncio.run(go())
    assert "Over-limit tied-row writer cost" in capsys.readouterr().out
