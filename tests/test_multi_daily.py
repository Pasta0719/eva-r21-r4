import asyncio
import json
import httpx
import pytest
from eva.app import EVA
from eva.daily import Daily
from eva.intelligence import daily_models as dm
from eva.intelligence.backends import InferenceRequest
from eva.cognition.daily_training_nomination import TrainingInbox, REQUEST
from eva.cognition import experience_context as ec
from test_daily_desktop import workspace

def test_modes(tmp_path,monkeypatch):
    path=workspace(tmp_path)
    cfg=tmp_path/"settings.json"
    monkeypatch.setattr(dm,"CONFIG",cfg)
    posted=[]
    def handle(req):
        assert req.url.host=="127.0.0.1" and req.url.port==18081
        if req.url.path=="/v1/models":
            return httpx.Response(200,json={"data":[{"id":n} for n in ("q","g","other")]})
        if req.url.path=="/v1/chat/completions":
            body=json.loads(req.content)
            posted.append(body["model"])
            return httpx.Response(200,json={"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})
        return httpx.Response(404)
    async def run():
        identity=None
        for mode in ("A","B","C","D","legacy"):
            cfg.write_text(json.dumps(dict(mode=mode,qwen="q",glimmer="g",context=8192,tokens=[4096,6144])))
            daily=Daily(path)
            app=EVA(path/"eva.db",path/"experiments",daily=daily,transports={dm.KEY:httpx.MockTransport(handle)})
            try:
                daily.configure(app)
                s=app.store
                identity=identity or s.identity()["id"]
                assert identity==s.identity()["id"]
                settings=s.get("operational","inference")
                if mode=="legacy":
                    assert not settings.get("multi") and s.get("intelligence_backends","daily-lamq")["enabled"]
                    continue
                await app.registry.refresh()
                for task in ("chat","research","think"):
                    pref=dm.session_model(settings,"reason",{"memories":[1]}) if task=="think" else None
                    req=InferenceRequest(task,[{"role":"user","content":"test"}],model_preference=pref,local_only=True)
                    options=app.router.ranked(req)
                    expected={"A":["q"],"B":["g"],"C":["q" if task=="chat" else "g"],"D":["g","q"]}[mode]
                    assert sorted(row["model_id"] for _,row in options)==expected
                    await app.router.generate(req)
                    assert posted[-1] in expected
                if mode=="D":
                    for i in range(101):
                        s.put("operational","r%04d"%i,dict(id=i,kind=REQUEST,resume_when="protected_assessment",status="pending_independent_material"))
                    from eva.cognition.independent_material import request_page
                    cursor=""
                    pages=[]
                    for _ in range(3):
                        page,cursor=request_page(s,REQUEST,cursor)
                        pages.extend(row["id"] for row in page)
                    assert pages==list(range(101)) and not cursor
                    box=TrainingInbox.__new__(TrainingInbox)
                    assert [r["id"] for _ in range(3) for r in box._pending(s)]==list(range(101))
            finally:
                await app.close()
    asyncio.run(run())

def test_history_window(monkeypatch):
    class S:
        def get(self,*args):return {"multi":"B"}
    limits=[]
    def cards(store,limit=28):
        limits.append(limit)
        return []
    monkeypatch.setattr(ec,"read_cards",cards)
    ec.select(S(),"river comparison",mode="activity")
    assert limits==[112]


def test_ingress_cursor(tmp_path,monkeypatch):
    from eva.cognition import independent_material as mat
    from types import SimpleNamespace
    for i in range(65):
        (tmp_path/f"{i:03d}.evidence.json").write_text("{}")
    seen=[]
    class FakeStore:
        def __init__(self):self.rows={}
        def get(self,table,key,default=None):return self.rows.get((table,key),default)
        def put(self,table,key,value):self.rows[(table,key)]=value
    app=SimpleNamespace(store=FakeStore())
    monkeypatch.setattr(mat.file_access,"policy",lambda s:SimpleNamespace(local=lambda path,scope:path))
    monkeypatch.setattr(mat.file_access,"directory",lambda root:None)
    async def check(w):pass
    app.perception=SimpleNamespace(_recheck_file=check)
    monkeypatch.setattr(mat.file_access,"read",lambda path,*a,**kw:(path.name,None))
    async def accept(app,raw,*args):seen.append(raw)
    monkeypatch.setattr(mat,"accept",accept)
    box=mat.Inbox(tmp_path,"a"*64)
    for _ in range(4):asyncio.run(box.poll(app,tmp_path))
    assert seen==[f"{i:03d}.evidence.json" for i in range(65)]
