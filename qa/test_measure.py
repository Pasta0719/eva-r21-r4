import asyncio,json,runpy
from pathlib import Path
import httpx
from eva.app import EVA
from eva.daily import Daily,profile
from eva.memory import Store
from eva.intelligence import daily_models as dm
from eva.intelligence.backends import InferenceRequest

def test_d_feedback(tmp_path,monkeypatch):
    profile(tmp_path)
    cfg=tmp_path.parent/(tmp_path.name+"-settings.json")
    monkeypatch.setattr(dm,"CONFIG",cfg)
    cfg.write_text(json.dumps(dict(mode="D",qwen="q",glimmer="g",context=8192,tokens=[6144,6144])))
    def respond(req):
        return httpx.Response(200,json={"data":[{"id":"q"},{"id":"g"}]})
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"exp",daily=Daily(tmp_path),transports={dm.KEY:httpx.MockTransport(respond)})
        try:
            app.daily.configure(app)
            await app.registry.refresh()
            req=InferenceRequest("chat",[])
            for winner in ("q","g"):
                for key,m in app.router.ranked(req):
                    app.store.put("model_benchmarks",key,{"task_quality_scores":{"chat":int(m["model_id"]==winner)}})
                assert app.router.ranked(req)[0][1]["model_id"]==winner
        finally:await app.close()
    asyncio.run(run())

def test_arm(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    arm=runpy.run_path(str(root/"Compare-Daily.py"))["arm"]
    monkeypatch.setattr(dm,"CONFIG",tmp_path/"config")
    def serve(req):
        assert req.url.host=="127.0.0.1" and req.url.port==18081
        if req.method=="GET":return httpx.Response(200,json={"data":[{"id":"q"},{"id":"g"}]})
        return httpx.Response(503)
    arm.__globals__["EVA"]=lambda *a,**kw:EVA(*a,**kw,transports={dm.KEY:httpx.MockTransport(serve)})
    seed=tmp_path/"seed";seed.mkdir();profile(seed)
    s=Store(seed/"eva.db");s.close()
    result=asyncio.run(arm(tmp_path,seed,dict(qwen="q",glimmer="g",context=8192,tokens=[6144,6144]),0,"C",2,0))
    assert result["before"]["identity"]==result["after"]["identity"]
    assert not result["complete"]
