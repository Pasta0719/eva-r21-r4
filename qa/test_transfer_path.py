"""Production Daily scheduler and cold CLI with synthetic assessor and model data."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
import pytest

from eva import __main__, gui
from eva.app import EVA
from eva.cognition.daily_training_nomination import DOMAIN, KIND, session_outcome
from eva.cognition.independent_material import REQUEST
from eva.daily import Daily, LAMQ
from eva.evolution import dependencies
from eva.kernel import canonical, digest
from eva.laboratory import evaluate_worker
from eva.learning import Task, synthesize
from eva.learning.daily_protected_receipt import COORDS, DOMAIN as VERDICT, canonical_receipt
from eva.learning.daily_verdict_transfer import consume, pack
from eva.memory import Store
from eva.research import public_lane
from test_daily_desktop import SAMPLE, workspace
from test_daily_launch_supply import LENGTH_SPEC, LENGTH_TASK, model_fixture


def test_cross_packet(tmp_path, monkeypatch):
    from eva.intelligence import daily_models as dm
    monkeypatch.setattr(dm,"CONFIG",tmp_path/"config.json")
    profile = workspace(tmp_path)
    sent_models=[]
    training = tmp_path/"training"
    replies = tmp_path/"replies"
    training.mkdir()
    replies.mkdir()
    trainer = Ed25519PrivateKey.generate()
    assessor = Ed25519PrivateKey.generate()
    training_pin = trainer.public_key().public_bytes_raw().hex()
    verdict_pin = assessor.public_key().public_bytes_raw().hex()
    db, scratch = profile/"eva.db", profile/"experiments"

    async def nominate(name, pairs, *, fresh, stagnant=False):
        mode = {"first-calibration":"A","unregistered-follow-on":"B","third-calibration":"C"}[name]
        dm.CONFIG.write_text(json.dumps(dict(mode=mode,qwen="q",glimmer="g",context=32768,tokens=[6144,6144])))
        daily = Daily(profile,protected_training_inbox=training,evaluation_signer=training_pin,fresh_profile=fresh)
        app = EVA(db,scratch,daily=daily)
        spec = {**LENGTH_SPEC,"dataset":name,"input_type":"num","criterion":"独立測定値と一致"}
        task = {**LENGTH_TASK,"dataset":name,"input_type":"num","criterion":spec["criterion"]}
        daily.configure(app)
        app.configure(semantic_memory=False,initiative=False)
        app.resources.pressure = lambda *_: .1
        if mode=="C":
            from eva.cognition import experience_context as memory
            original_select=memory.select
            def controlled(store,query,**kw):
                if kw.get("mode")=="activity":
                    cards=[c for c in memory.read_cards(store) if c["kind"]=="acquisition"]
                    assert len(cards)>=2
                    return cards[:2],False
                return original_select(store,query,**kw)
            monkeypatch.setattr(memory,"select",controlled)
        def handle(req):
            if req.method=="GET":
                return httpx.Response(200,json={"data":[{"id":"q"},{"id":"g"}]})
            if req.url.path=="/v1/chat/completions":
                sent_models.append((mode,json.loads(req.content)["model"]))
            response=model_fixture(req,task)
            if mode=="C" and req.url.path=="/v1/chat/completions" and response.status_code==200:
                body=json.loads(req.content)
                packet=json.loads(body["messages"][-1]["content"])
                answer=json.loads(response.json()["choices"][0]["message"]["content"])
                if answer.get("action")=="prepare_learning":
                    assert body["model"]=="g"
                    ids=[m["id"] for m in packet["memories"]]
                    assert len(ids)>=2
                    answer.update(transfer_refs=ids[:2],hypothesis="fixture relationship")
                    return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(answer)},"finish_reason":"stop"}]})
            return response
        app.registry.transports[dm.KEY]=httpx.MockTransport(handle)
        try:
            if fresh:
                original = app.store.identity()["id"]
                app.store.episode("observation","protected growth cold memory",{"private":True})
                direct = await app.evolution.improve(Task("standalone","fixture","num","num",pairs,[]))
                assert direct["reason"]=="protected_assessment_required"
            else:
                original = app.store.identity()["id"]
            await app.registry.refresh()
            daily.permit(True)
            material = public_lane.source({**SAMPLE[0],"DOI":"10.1234/"+name,
                "abstract":"Measurements are supplied independently for "+name+" in an alpine field trial."})
            batch = {"epoch":daily.epoch,"query":name,"at":"fixture","sources":[material]}
            daily.ingest(app,{"batches":[{**batch,"id":digest(batch)}]})
            daily.permit(False)
            for _ in range(28):
                await app.tick(wait=True)
                request = next((item for _,item in app.store.rows("operational",48,kind=REQUEST)
                                if item.get("status")=="pending_independent_material"
                                and item["task"]["dataset"]==name),None)
                if request:
                    break
            assert request
            if stagnant:
                for index in range(12):
                    app.store.put("history",str(index),{"kind":"experiment","reward":0.,"duplicate":1.})
            stamp = int(time.time())
            body = {"format":"eva-daily-training-offer/1","request":request["id"],"owner":original,
                    "sources":request["sources"],"issued":stamp-1,"expires":stamp+180,
                    "training":{"format":"eva-observed-examples/1","split":"training","schema":spec,"rows":pairs}}
            issued = {"offer":body,"signature":trainer.sign(DOMAIN+canonical(body).encode()).hex()}
            public_lane.publish(training/(request["id"]+".training.json"),issued)
            await daily.protected_training.poll(app,profile/"evaluation-nominations")
            row = app.store.get("operational",KIND+":"+request["id"])
            assert not app.store.rows("experiments",10)
            if mode=="C":
                hint=app.store.get("operational","daily-transfer-use:"+request["id"])
                assert hint and hint["candidate"]==row["candidate"]
                assert len(hint["hint"]["refs"])==2
                assert "transfer_hint" not in row["ordinary_training"]
            return original,row,app.evolution.inherited()
        finally:
            await app.close()

    def verdict(row, *, signer=assessor):
        now = int(time.time())
        body = {key:row[key] for key in ("scope","owner","parent","epoch","candidate","inventory")}
        body.update(trial=digest([row["request"],"test-only"]),baseline=None,
                    format="eva-daily-protected-assessment/1",experiment=str(uuid4()),decision="passed",
                    holdout_passed=True,prior_capabilities_preserved=True)
        raw = canonical_receipt(body,{key:body[key] for key in COORDS},issued=now-1,expires=now+120)
        return pack(row["request"],raw,signer.sign(VERDICT+raw))

    def launch():
        state = []
        def observe(database, _scratch, *, daily):
            store = Store(database)
            try:
                state.append((store.identity()["id"], store.genome()))
            finally:
                store.close()
            return 0
        monkeypatch.setattr(gui,"run_gui",observe)
        monkeypatch.setattr(sys,"argv",["eva","--daily","--data-dir",str(profile),
           "--experiment-dir",str(scratch),"--protected-training-inbox",str(training),
           "--evaluation-signer",training_pin,"--protected-verdict-inbox",str(replies),
           "--protected-verdict-signer",verdict_pin])
        assert __main__.main()==0
        [value] = state
        return value

    import math
    a_cases = [[x,abs(x-2)] for x in (-9,2,-3,7,13,-14)]
    owner,a,_ = asyncio.run(nominate("first-calibration",a_cases,fresh=True))
    assert a["status"]=="pending_evaluation" and a["ordinary_training"]["strategy"]=="compose"
    a_blind = [113,-62,-37,10]
    measured_a = asyncio.run(evaluate_worker([a["nomination"]["program"]],a_blind,{},scratch))
    assert measured_a[0]["outputs"] == [abs(x-2) for x in a_blind]
    path = replies/(a["request"]+".verdict.json")
    path.write_bytes(verdict(a,signer=trainer))
    assert launch()[1]["generation"]==1
    wire = verdict(a)
    store = Store(db)
    lease_calls = []
    def lost():
        lease_calls.append(1)
        return len(lease_calls)<3
    try:
        with pytest.raises(PermissionError,match="interrupted"):
            consume(store,scratch,wire,pinned_key=verdict_pin,clock=lambda:int(time.time()),exclusive=lost)
        assert store.genome()["generation"]==1 and not store.rows("skills") and not store.rows("improvement_methods")
    finally:
        store.close()
    path.write_bytes(wire)
    identity,first = launch()
    assert identity==owner and first["generation"]==2
    assert launch()[1]["genome_id"]==first["genome_id"]

    second_cases = [[x,3*abs(x-2)+14] for x in (-18,-7,0,5,19,26)]
    _,b,inherited = asyncio.run(nominate("unregistered-follow-on",second_cases,fresh=False))
    assert b["status"]=="pending_evaluation"
    prior, = first["inherited_skill_ids"]
    # Evidence-based selection may pick compose; the prior skill
    # must still be a real dependency of the nominated program.
    assert b["ordinary_training"]["strategy"] in {"reuse","compose"}
    assert dependencies(b["nomination"]["program"]["ast"])==[prior]
    visible = Task(b["nomination"]["task"],"held-out fixture","num","num",second_cases,[])
    absent, absent_attempts = synthesize(visible, {}, "reuse")
    if not absent or absent[0]["train_score"]<.999:
        proposals, fallback_attempts = synthesize(visible, {}, "compose")
        absent_attempts += fallback_attempts
        absent = proposals
    blind = [-21,-6,3,24]
    expected = [3*abs(x-2)+14 for x in blind]

    async def independent_fixture():
        result = await evaluate_worker([b["nomination"]["program"]],blind,inherited,scratch,record_calls=True)
        control = await evaluate_worker([absent[0]["program"]],blind,{},scratch,record_calls=True)
        assert result[0]["outputs"]==expected
        assert control[0]["outputs"]!=expected
        assert all(prior in row for row in result[0]["called_skills"])
        assert absent_attempts > b["attempts"]
        if target := os.environ.get("R21_GROWTH_MEASUREMENT"):
            report = {}
            for label, arm, attempts in (("with_prior",result[0],b["attempts"]),
                                       ("without_prior",control[0],absent_attempts)):
                report[label] = {"attempts":attempts,"cases":len(blind),
                    "exact":sum(x==y for x,y in zip(arm["outputs"],expected)),
                    "steps":sum(arm["steps"]),"calls_prior":sum(prior in row for row in arm["called_skills"])}
            Path(target).write_text(json.dumps(report,indent=2),encoding="utf-8")
    asyncio.run(independent_fixture())
    (replies/(b["request"]+".verdict.json")).write_bytes(verdict(b))
    assert launch()[1]["generation"]==3
    s = Store(db)
    try:
        assert s.identity()["id"]==owner and len(s.genome()["inherited_skill_ids"])==2
        # Both generations selected compose under evidence-based
        # selection, so one method id is inherited, not two.
        assert len(s.genome()["improvement_method_ids"])==1
        assert any(r["text"]=="protected growth cold memory" for _,r in s.rows("episodes",80))
        pending = s.get("operational",REQUEST+":"+b["request"])
        outcome = session_outcome(s,s.get("operational",pending["session"]))
        assert outcome["status"]=="adopted" and outcome["holdout_passed"] is True
        assert not s.rows("experiments",10)
    finally:
        s.close()

    third = lambda x: math.sqrt(3*abs(x-2)+14)
    pairs = [[x,third(x)] for x in (-40,-17,-4,6,23,52)]
    _,c,both = asyncio.run(nominate("third-calibration",pairs,fresh=False))
    assert c["status"]=="pending_evaluation"
    second, = set(both)-{prior}
    prog = c["nomination"]["program"]
    assert second in dependencies(prog["ast"])
    unseen=[-84,-22,8,42]
    observed=asyncio.run(evaluate_worker([prog],unseen,both,scratch,record_calls=True))[0]
    assert observed["outputs"]==pytest.approx([third(x) for x in unseen])
    assert all(second in calls for calls in observed["called_skills"])
    task=Task("c","control","num","num",pairs,[])
    for pool in ({prior:both[prior]}, {}, {"irrelevant":{**both[prior],"ast":{"op":"input","type":"num"}}}):
        candidates,count=synthesize(task,pool,"compose")
        assert candidates and candidates[0]["train_score"]<.999
        result=asyncio.run(evaluate_worker([candidates[0]["program"]],unseen,pool,scratch))[0]
        assert result["outputs"]!=pytest.approx([third(x) for x in unseen])
    if hasattr(__import__("os"),"pidfd_open"):
        from contrast import measure
        data={**vars(task),"holdout":[[x,third(x)] for x in unseen]}
        contrast={"task":data,"inherited":both,"trace":c["ordinary_training"],"program":prog,
                  "blind":[[x,third(x)] for x in (-90,-85,11,97)]}
        report=asyncio.run(measure(contrast,scratch,lambda:None))
        print("BLIND REMOVAL",report)
        assert report["status"]=="positive" and report["prior_skill"]==second
        assert asyncio.run(measure(dict(contrast,blind=data["holdout"]),scratch,lambda:None))["status"]=="unmeasured"
    (replies/(c["request"]+".verdict.json")).write_bytes(verdict(c))
    identity,last=launch()
    assert identity==owner and last["generation"]==4 and len(last["inherited_skill_ids"])==3

    assert ("A","q") in sent_models and ("B","g") in sent_models
    assert any(m=="C" for m,n in sent_models)
    app=EVA(db,scratch,daily=Daily(profile,protected_training_inbox=training,evaluation_signer=training_pin))
    try:
        app.daily.configure(app)
        skills=app.evolution.inherited()
        key,=set(skills)-set(both)
        final=asyncio.run(evaluate_worker([skills[key]],unseen,skills,scratch,record_calls=True))[0]
        assert final["outputs"]==pytest.approx([third(x) for x in unseen])
        assert all(second in calls for calls in final["called_skills"])
    finally:
        asyncio.run(app.close())

