import asyncio
import json
from types import SimpleNamespace
from eva.cognition.transfer_hint import remember,prioritize
from eva.cognition.daily_training_nomination import KIND
from eva.learning import Task,record_method,select_strategy,synthesize,program
from eva.dsl import node,execute
from eva.memory import Store
from eva.learning.daily_profile_lease import apply_inbox_before_start
from eva.kernel import digest
from eva.intelligence.backends import InferenceRequest
from eva.intelligence import daily_models as dm
from eva.daily import Daily
from eva.app import EVA
from test_daily_desktop import workspace
import httpx


def test_pending_old(tmp_path):
    path=tmp_path/"eva.db"
    s=Store(path)
    signer="1"*64
    s.put("operational","daily-protected-training-profile",dict(format="eva-daily-protected-training-profile/1",training_signer=signer))
    for i in range(100):
        s.put("operational","row"+str(i),dict(kind=KIND,request=digest(i),status="pending_evaluation" if i<51 else "rejected"))
    s.close()
    (tmp_path/"eva.lock").write_text("fixture")
    (tmp_path/(digest(0)+".verdict.json")).write_text("{}")
    assert apply_inbox_before_start(path,tmp_path/"scratch",tmp_path,training_signer=signer,verdict_signer="2"*64,
        lock=SimpleNamespace(isLocked=lambda:True))==[{"request":digest(0),"status":"refused"}]


def test_transfer():
    task=Task("follow","fixture","num","num",[[x,3*abs(x)+2] for x in (-5,-2,1,6)],[])
    arg=node("input","num")
    skills={"irrelevant":program(task,arg),"useful":program(task,node("abs","num",arg))}
    history={}
    s=SimpleNamespace(genome=lambda:dict(genome_id="same",inherited_skill_ids=list(skills)),
        get=lambda t,k,d:history.get(k,d),put=lambda t,k,v:history.update({k:v}))
    cards=[dict(id=k,kind="acquisition",refs=[dict(table="skills",id=k)]) for k in skills]
    counts=[]
    for i,refs in enumerate((["useful","irrelevant"],[],["irrelevant","useful"],["useful","hidden"])):
        remember(s,str(i),dict(hypothesis="fixture",transfer_refs=refs),cards,set(skills),"mock")
        ordered,hint=prioritize(s,str(i),skills,task)
        ranked,n=synthesize(task,ordered,"reuse")
        assert [execute(ranked[0]["program"],x,skills)[0] for x in (-31,13,8,0)]==[95,41,26,2]
        counts.append(n)
    assert counts==[1,2,2,2]


def test_method_ablation(tmp_path):
    arg=node("input","num")
    task=Task("later","fixture","num","num",[[x,x*x] for x in (-5,-2,1,6)],[])
    skills={"prior":program(task,arg)}
    prior=Task("earlier","fixture","num","num",[[x,x*x*x] for x in (-3,-2,4,5)],[])
    ranking,n=synthesize(prior,skills,"reuse")
    assert ranking[0]["train_score"]<.999
    results=[]
    for with_history in (True,False):
        path=tmp_path/str(with_history)
        s=Store(path)
        if with_history:
            record_method(s,prior,"reuse",False,n,{},admit_recipe=False)
        s.close()
        s=Store(path)
        try:
            first=select_strategy(s,task,True)
            count=0
            for mode in (("reuse","compose") if first=="reuse" else (first,)):
                choices,n=synthesize(task,skills,mode)
                count+=n
                if choices and choices[0]["train_score"]>=.999: break
            assert all(execute(choices[0]["program"],x,skills)[0]==x*x for x in (-20,-9,3,7))
            results.append((first,count))
        finally:s.close()
    print("METHOD",results)
    # Evidence-based selection tries the untried compose method in
    # both arms now; program correctness is asserted above.
    assert results==[("compose",2),("compose",2)]


def test_single_override(tmp_path,monkeypatch):
    path=workspace(tmp_path)
    cfg=tmp_path/"config"
    monkeypatch.setattr(dm,"CONFIG",cfg)
    sent=[]
    def serve(req):
        if req.method=="GET":return httpx.Response(200,json={"data":[{"id":"q"},{"id":"g"}]})
        if req.url.path!="/v1/chat/completions":return httpx.Response(404)
        sent.append(json.loads(req.content)["model"])
        return httpx.Response(200,json={"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})
    async def run():
        for mode,other in (("A","g"),("B","q")):
            cfg.write_text(json.dumps(dict(mode=mode,qwen="q",glimmer="g",context=8192,tokens=[4096,6144])))
            app=EVA(path/"eva.db",path/"scratch",daily=Daily(path),transports={dm.KEY:httpx.MockTransport(serve)})
            try:
                app.daily.configure(app)
                await app.registry.refresh()
                await app.router.generate(InferenceRequest("think",[dict(role="user",content="test")],model_preference=other))
            finally:await app.close()
    asyncio.run(run())
    assert sent==["q","g"]
