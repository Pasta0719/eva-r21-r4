"""Synthetic research and temporary keys; real Daily, reservation, subprocess scorer and cold inbox."""
import asyncio,json,os,sys,sqlite3,time,runpy,threading
from pathlib import Path
from contextlib import closing
import pytest,httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"evaluator"))
from eva.app import EVA
from eva.daily import Daily,LAMQ,profile
from eva.kernel import digest,canonical
from eva.cognition.independent_material import REQUEST
from eva.cognition.daily_training_nomination import KIND
from eva.research import public_lane
from eva.memory import Store
from eva.evolution import Evolution
from eva.laboratory import evaluate_worker
from eva.learning.daily_profile_lease import apply_inbox_before_start
from daily_material_author import reference,TYPED
from test_daily_launch_supply import PROFILES,model_fixture
from test_daily_desktop import SAMPLE
import window

def test_typed_references(monkeypatch):
    results=["Ab-X","  ab-x ",4,7,["Ab-X"],["ab-x"]]
    assert [reference("  Ab-X ",k) for k in TYPED]==results
    for k in TYPED:
        for v in (3,["a"],"xx yy","雨"):
            with pytest.raises(ValueError):reference(v,k)
    import eva.dsl
    monkeypatch.setattr(eva.dsl,"execute",lambda *a:("bad",0))
    with pytest.raises(ValueError):reference("Aa","dsl-strip/1")

def test_window_timeout_and_stale(tmp_path,monkeypatch):
    fn=runpy.run_path(str(ROOT/"Run-Growth.py"))["assessment_window"]
    window.publish(tmp_path/"window-result.json",dict(token="stale",results=[]))
    fn(tmp_path,dict(assessment_wait=1,independent_station=True),0)
    assert "assessment_unconfirmed" in (tmp_path/"events.jsonl").read_text()
    assert json.loads((tmp_path/"window.json").read_bytes())["until"]==0

def setup(root,seed,row,spec,issuer):
    import station
    from daily_retention_vault import Vault
    for d in ("records","reviews","vault","state","state/scratch"):(root/d).mkdir(mode=0o700)
    Vault(root/"vault",create=True)
    with closing(Store(root/"state/judge.sqlite")) as judge:
        seed.db.backup(judge.db)
        parent=judge.genome()["genome_id"]
    (root/"state/judge.sqlite").chmod(0o600)
    keys=dict(review=Ed25519PrivateKey.generate(),issuer=issuer,verdict=Ed25519PrivateKey.generate())
    for k,v in keys.items():
        path=root/(k+".bin")
        path.write_bytes(v.private_bytes_raw())
        path.chmod(0o600)
    def put(name,obj):
        (root/"records"/name).write_bytes(station.encode(obj))
        return dict(file=name,sha256=digest(obj))
    banks={s:put(s+"-bank.json",dict(origin="independent-random-"+s,split=s,seed=os.urandom(32).hex()))
           for s in ("training","holdout","replay","comparison")}
    policy=put("general.json",dict(format="eva-generated-domain/1",reference="ascii-identifier-length/1",
        operations=["観測地点識別子の文字数を数える"],approved_sources=row["sources"],context=spec["context"],
        metric="existing-protected-lab/1",generation="bounded-disjoint/1",scope="typed-total-function/1",
        exposure_inventory="stopped-wire/1",basis="independent identifier length convention",banks=banks))
    scope=dict(descendants=2,operator_sid="operator",learner_sid="learner",evaluator_uid=os.getuid(),format="eva-standing-review/1",owner=row["identity"],parent=parent,baseline=None,
        issued=int(time.time())-1,expires=int(time.time())+600,learner_uid=os.getuid()+1,
        policies=[policy],independent_nonexposure=True,allow_review_and_reservation=True,allow_stopped_capture=True,
        **{k:v.public_key().public_bytes_raw().hex() for k,v in keys.items()})
    auth=Ed25519PrivateKey.generate()
    (root/"authority.pub").write_bytes(auth.public_key().public_bytes_raw())
    (root/"grant.json").write_bytes(station.encode(dict(scope=scope,signature=auth.sign(station.AUTH+station.encode(scope)).hex())))
    return dict(operator_sid="operator",learner_sid="learner",authority=auth.public_key().public_bytes_raw().hex(),owner=scope["owner"],training_pin=scope["issuer"],verdict_pin=scope["verdict"])

@pytest.mark.skipif(not hasattr(os,"pidfd_open") and not os.getenv("TEST_EVA_WSL_FIXTURE"),reason="Linux worker")
def test_ordinary_window(tmp_path,monkeypatch):
    import station
    from PySide6.QtCore import QLockFile
    run=tmp_path/"run"
    run.mkdir()
    for d in ("profile","training","verdicts"):(run/d).mkdir()
    root=tmp_path/"private"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(station,"ANCHOR",root/"authority.pub")
    path=run/"profile"
    profile(path)
    db=path/"eva.db"
    issuer=Ed25519PrivateKey.generate()
    pin=issuer.public_key().public_bytes_raw().hex()
    spec,task,_=PROFILES["identifier-length"]
    cross=os.getenv("TEST_EVA_WSL_FIXTURE")
    if cross:
        import subprocess,base64
        d=Path(cross)
        cmd=["wsl.exe","-d","Ubuntu","--exec",os.environ["TEST_EVA_WSL_PYTHON"],"-I","-B",cross+"/qa/cross_fixture.py"]
        label,cfg,unused=json.loads(subprocess.check_output(cmd,timeout=40))
        cmd.append(label)
        pin=cfg["training_pin"]
        db.write_bytes(base64.b64decode(unused))
    async def ordinary(first):
        daily=Daily(path,protected_training_inbox=run/"training",evaluation_signer=pin,fresh_profile=first)
        app=EVA(db,path/"experiments",daily=daily)
        app.resources.pressure=lambda *_:.1
        app.configure(semantic_memory=False,initiative=False)
        daily.configure(app)
        app.registry.transports[LAMQ]=httpx.MockTransport(lambda r:model_fixture(r,task))
        try:
            if first:
                with closing(Store(tmp_path/"seed.db")) as seed:app.store.db.backup(seed.db)
                await app.registry.refresh()
                daily.permit(True)
                sample={**SAMPLE[0],"abstract":"River station codes use consistent lengths in these rainfall records."}
                batch={"epoch":daily.epoch,"query":"river station codes","at":"fixture","sources":[public_lane.source(sample)]}
                daily.ingest(app,{"batches":[{**batch,"id":digest(batch)}]})
                daily.permit(False)
                for _ in range(18):
                    await app.tick(wait=True)
                    if found:=app.store.rows("operational",4,kind=REQUEST):return found[0][1]
                pytest.fail("no request")
            bg=asyncio.create_task(daily.material_inbox(app))
            try:
                for _ in range(300):
                    if found:=app.store.rows("operational",4,kind=KIND):
                        assert found[0][1]["status"]=="pending_evaluation"
                        return
                    await asyncio.sleep(.03)
                pytest.fail("no candidate")
            finally:
                bg.cancel()
                await asyncio.gather(bg,return_exceptions=True)
        finally:await app.close()
    row=asyncio.run(ordinary(True))
    if not cross:
        with closing(Store(tmp_path/"seed.db")) as seed:cfg=setup(root,seed,row,spec,issuer)
    fn=runpy.run_path(str(ROOT/"Run-Growth.py"))["assessment_window"]
    def step(index):
        t=threading.Thread(target=fn,args=(run,dict(assessment_wait=90,cycles=3,independent_station=True),index),daemon=True)
        t.start()
        try:
            for _ in range(200):
                if (run/"window.json").exists():
                    win=json.loads((run/"window.json").read_bytes())
                    if win["epoch"]==index:break
                time.sleep(.01)
            def transport(packet,live,seconds):
                assert live()
                if cross:
                    bad=window.exchange(cmd,{**packet,"authority":"0"*64},live,seconds)
                    assert bad=={"pending":True}
                    result=window.exchange(cmd,packet,live,seconds)
                    assert not result.get("pending"),result
                    print("WSL2",index,sorted(result))
                    return result
                if index==2:return station.handle(root,packet,live)
                if not index:
                    with pytest.raises(PermissionError):station.handle(root,{**packet,"parent":"0"*64},live)
                    with pytest.raises(PermissionError):station.handle(root,packet,lambda:False)
                else:
                    from eva.cognition.daily_wire_exposure import literal
                    hidden=json.loads((root/"reviews"/(row["id"]+".review.json")).read_bytes())["draft"]["material"]["holdout"]["rows"][0][0]
                    with pytest.raises(ValueError):
                        station.handle(root,{**packet,"exposure":{**packet["exposure"],
                            "literal_fields":[literal(hidden)]}},live)
                result=station.handle(root,packet,live)
                hidden=json.loads((root/"reviews"/(row["id"]+".review.json")).read_bytes())["draft"]["material"]["holdout"]["rows"][0][0]
                assert hidden not in canonical(result)
                if index:
                    assert station.handle(root,packet,live)==result
                    with closing(sqlite3.connect(root/"ledger.sqlite")) as audit:
                        assert audit.execute("SELECT count(*) FROM reservation").fetchone()==(1,)
                return result
            def checked(*args):
                try:return transport(*args)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise
            outcome=window.process(run,cfg,win,checked)
            if index==2:assert outcome==[[s_genome,"synchronized"]]
            else:assert outcome==[[row["id"],"verdict" if index else "training"]],outcome
            window.publish(run/"window-result.json",dict(token=win["token"],results=outcome))
        finally:
            if sys.exc_info()[0]:(run/"STOP").touch()
            t.join(3)
    step(0)
    asyncio.run(ordinary(False))
    step(1)
    lock=QLockFile(str(path/"eva.lock"))
    assert lock.tryLock(0)
    try:
        outcomes=apply_inbox_before_start(db,path/"experiments",run/"verdicts",training_signer=pin,
                                          verdict_signer=cfg["verdict_pin"],lock=lock)
        assert outcomes==[{"request":row["id"],"status":"adopted"}]
    finally:lock.unlock()
    with closing(Store(db)) as s:
        assert s.get("operational",row["session"])["state"]=="ready"
        skills=Evolution(s,path/"experiments").inherited()
        key,=skills
        result,=asyncio.run(evaluate_worker([skills[key]],["restarted"],skills,path/"experiments"))
        print("ADOPTED",s.genome()["generation"],"REUSE",result)
        assert result["outputs"]==[9]
        s_genome=s.genome()["genome_id"]
    step(2)
    with closing(Store(db)) as s:
        if not cross:
            from lineage import synchronize
            adopted=s.get("operational",KIND+":"+row["id"])["result"]
            g=station.authority(root)
            transition=dict(parent=s.genome()["genome_id"],adoption=dict(previous=g["parent"],
                ref=adopted["receipt_sha256"],strategy=adopted["strategy"],created_at=s.genome()["created_at"]))
            with closing(sqlite3.connect(root/"ledger.sqlite")) as log:
                with pytest.raises(PermissionError):
                    synchronize(root,g,{**transition,"parent":"a"*64},log,lambda:True)
                synchronize(root,g,transition,log,lambda:True)
                synchronize(root,g,transition,log,lambda:True)
            with closing(Store(root/"state/judge.sqlite")) as judge:
                assert judge.genome()==s.genome()
                assert Evolution(judge,root/"state/scratch").inherited()==skills
                print("MATCHED PROTECTED SHADOW",judge.genome()["generation"])
            import contrast
            contrast.sweep(root)
            with closing(sqlite3.connect(root/"ledger.sqlite")) as log:
                decision=log.execute("SELECT report FROM contrasts").fetchone()
                assert decision and json.loads(decision[0])["reason"]=="no_single_inherited_call"

@pytest.mark.skipif(not hasattr(os,"getuid"),reason="Linux custodian")
def test_new_profile_and_controlled_activation(tmp_path):
    from birth import birth
    pin=Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
    private=tmp_path/"private"
    async def initialize():
        return await birth(private,pin)
    initial=asyncio.run(initialize())
    with pytest.raises(FileExistsError):asyncio.run(initialize())
    mod=runpy.run_path(str(ROOT/"Run-Growth.py"))
    install=mod["install_initial"]
    install.__globals__["ROOT"]=private
    run=tmp_path/"runner"
    (run/"profile").mkdir(parents=True)
    cfg=dict(training_pin=pin,owner=initial["owner"],parent=initial["parent"],initial_sha256=initial["sha256"])
    with pytest.raises(PermissionError):install(run,{**cfg,"initial_sha256":"0"*64})
    install(run,cfg)
    with pytest.raises(PermissionError):install(run,cfg)
    with closing(Store(run/"profile/eva.db")) as s,closing(Store(private/"state/judge.sqlite")) as t:
        assert s.genome()==t.genome()
        assert s.get("operational","daily-protected-training-profile")["training_signer"]==pin
        assert not s.genome()["inherited_skill_ids"]

def test_final_timeout_requires_retry(tmp_path):
    fn=runpy.run_path(str(ROOT/"Run-Growth.py"))["assessment_window"]
    window.publish(tmp_path/"window-result.json",dict(token="stale",results=[]))
    with pytest.raises(RuntimeError,match="final_sync_unconfirmed_resume_required"):
        fn(tmp_path,dict(cycles=3,assessment_wait=1,independent_station=True),2)
    assert json.loads((tmp_path/"window.json").read_bytes())["until"]==0
