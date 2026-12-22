def test_controlled_runner(tmp_path,monkeypatch):
    from pathlib import Path
    import runpy
    root=Path(__file__).resolve().parents[1]
    runner=runpy.run_path(str(root/"Verify-Models.py"))
    func=runner["main"]
    monkeypatch.setattr(dm,"CONFIG",tmp_path/"daily-models.json")
    dm.CONFIG.write_bytes((root/"daily-models.example.json").read_bytes())
    names=json.loads(dm.CONFIG.read_bytes())
    def handle(req):
        if req.method=="GET":
            return httpx.Response(200,json={"data":[{"id":names[k]} for k in ("qwen","glimmer")]})
        return httpx.Response(200,json={"choices":[{"message":{"content":'{"sum":5}'},"finish_reason":"stop"}]})
    func.__globals__.update(ROOT=tmp_path,memory=lambda:{},EVA=lambda *a,**kw:EVA(*a,**kw,transports={dm.KEY:httpx.MockTransport(handle)}))
    assert asyncio.run(func())==0
    rows=list(tmp_path.glob("verify-*/metrics.jsonl"))
    assert len(rows)==1 and len(rows[0].read_text().splitlines())==36
import json,asyncio,httpx
from eva.app import EVA
from eva.intelligence import daily_models as dm
