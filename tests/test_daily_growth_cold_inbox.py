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

try:
    import PySide6.QtWidgets  # noqa: F401
except ImportError:
    # importorskip only skips a missing module; a present PySide6
    # whose Qt shared libraries cannot load (no libEGL) is the
    # same environment gap, not a product failure.
    pytest.skip("Qt GUI tests need loadable PySide6", allow_module_level=True)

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


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="secure inbox reads require an ordinary (non-root) OS user")
def test_daily_protected_training_reopens_on_signed_results_and_learns_again(tmp_path, monkeypatch):
    profile = workspace(tmp_path)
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
        daily = Daily(profile,protected_training_inbox=training,evaluation_signer=training_pin,fresh_profile=fresh)
        app = EVA(db,scratch,daily=daily)
        spec = {**LENGTH_SPEC,"dataset":name,"input_type":"num","criterion":"独立測定値と一致"}
        task = {**LENGTH_TASK,"dataset":name,"input_type":"num","criterion":spec["criterion"]}
        daily.configure(app)
        app.configure(semantic_memory=False,initiative=False)
        app.resources.pressure = lambda *_: .1
        app.registry.transports[LAMQ] = httpx.MockTransport(lambda req: model_fixture(req,task))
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
    # Method selection is evidence-based: the first success was
    # recorded under compose, so compose may be chosen again; the
    # substantive claim is that the candidate actually reuses prior.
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
        # Both adoptions may share the evidence-selected method; the
        # genome records each distinct method once.
        assert len(s.genome()["improvement_method_ids"])==len({
            a["ordinary_training"]["method"],b["ordinary_training"]["method"]})
        assert any(r["text"]=="protected growth cold memory" for _,r in s.rows("episodes",80))
        pending = s.get("operational",REQUEST+":"+b["request"])
        outcome = session_outcome(s,s.get("operational",pending["session"]))
        assert outcome["status"]=="adopted" and outcome["holdout_passed"] is True
        assert not s.rows("experiments",10)
    finally:
        s.close()
