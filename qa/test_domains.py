import asyncio,json,os,sys,sqlite3,time
from pathlib import Path
import pytest,httpx
from eva.cognition.daily_wire_exposure import WireExposure,literal,typed_atoms
from eva.kernel import canonical,digest
from daily_material_author import REFERENCES,reference
from daily_evaluation_supply import generate_domain
from daily_training_supply import propose,screened
from eva.cognition.daily_wire_exposure import FORMAT
from eva.cognition.independent_material import REQUEST
from eva.daily import Daily,profile
from eva.app import EVA

@pytest.mark.parametrize("ref",sorted(REFERENCES))
def test_generated(ref,tmp_path):
    records=tmp_path/"records"
    records.mkdir()
    rule=REFERENCES[ref]
    sources=[digest("public")]
    row=dict(id=digest(ref),identity="owner",sources=sources,task=dict(dataset="unknown-study",
        criterion=rule[0],operation="independent operation",input_type=rule[1],output_type=rule[2]))
    banks={}
    for split in ("training","holdout","replay"):
        value=dict(split=split,seed=os.urandom(32).hex(),origin=split+"-independent-bank")
        filename=split+".json"
        (records/filename).write_text(canonical(value),encoding="utf8")
        banks[split]=dict(file=filename,sha256=digest(value))
    policy=dict(format="eva-generated-domain/1",reference=ref,operations=[row["task"]["operation"]],
        approved_sources=sources,context="typed evidence",metric="existing-protected-lab/1",
        generation="bounded-disjoint/1",scope="typed-total-function/1",exposure_inventory="stopped-wire/1",
        basis="separate evidence",banks=banks)
    for bad in ({"sources":[digest("other")]},{"task":dict(row["task"],operation="different")},
                {"task":dict(row["task"],criterion="invented")}):
        assert generate_domain(policy,{**row,**bad},records,tmp_path) is None
    resolved=generate_domain(policy,row,records,tmp_path)
    exposure=dict(format=FORMAT,identity="owner",requests=[row["id"]],calls=2,head=digest("ok"),
                  literal_fields=[literal("previous")],seen=[],typed_capture="bounded-atoms/1")
    (tmp_path/"snapshot.json").write_text(canonical(exposure),encoding="utf8")
    resolved["exposure_inventory"]=dict(file="snapshot.json",sha256=digest(exposure),kind=FORMAT)
    path=tmp_path/"resolved.json"
    path.write_text(canonical(resolved),encoding="utf8")
    item,receipt=propose(row,tmp_path,path,digest(resolved))
    assert receipt["rows"]==dict(training=8,holdout=8,replay=8)
    spec=item["material"]["training"]["schema"]
    approved=(digest(item),item,spec,None)
    assert screened(row,exposure,approved)
    hidden=item["material"]["holdout"]["rows"][0][0]
    assert not screened(row,{**exposure,"literal_fields":list(typed_atoms(hidden))},approved)
    if rule[1]!="text":
        assert not screened(row,{**exposure,"typed_capture":None},approved)
    for x,y in item["material"]["holdout"]["rows"]:assert y==reference(x,ref)

def test_numeric_capture(tmp_path):
    journal=WireExposure(tmp_path/"wire.db","owner",fresh=True)
    try:
        asyncio.run(journal.before_request(httpx.Request("POST","http://localhost",json={
            "number":-14321.0,"nested":["1.2345E4",23334]})))
        snap=journal.typed_snapshot([],set())
        assert {literal("14321"),literal("12345"),literal("23334")}<=set(snap["literal_fields"])
    finally:journal.close()

def test_gap_to_bound_request(tmp_path):
    async def run():
        path=tmp_path/"profile"
        path.mkdir()
        profile(path)
        inbox=tmp_path/"inbox"
        inbox.mkdir()
        daily=Daily(path,protected_training_inbox=inbox,evaluation_signer="1"*64,fresh_profile=True)
        app=EVA(path/"eva.db",path/"scratch",daily=daily)
        daily.configure(app)
        try:
            store=app.store
            body="Observed instrument readings require an absolute value."
            url="https://example.org/fixture"
            key=digest([url,body])
            store.put("research_sources",key,dict(body=body,url=url,private=False))
            store.put("history","record",dict(kind="research",gain=0,hypothesis="instrument readings",input_evidence_ids=[key]))
            learn=app.experience_learning
            item=learn.next()
            assert item and not item[2]
            task=dict(dataset="no-registration",criterion="絶対値",operation="絶対値を求める",input_type="num",
                      output_type="num",collection="separate sources")
            result=await learn.run(item,diagnosis=(dict(gap="capability",task="absolute value",dataset="",reason="gap",
                                   learning_task=task),"mock","fixture"))
            assert result["state"]=="deferred_independent" and result["independent_request"]
            request=store.get("operational",REQUEST+":"+result["independent_request"])
            assert request["sources"]==[key] and request["required"]==["training"]
            assert store.get("operational",request["session"])["reason"]=="pending_independent_material"
            assert not store.genome()["inherited_skill_ids"]
        finally:await app.close()
    asyncio.run(run())
