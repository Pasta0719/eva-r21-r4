import asyncio
import json
from contextlib import aclosing
from dataclasses import asdict
import importlib.util
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from eva.app import EVA
from eva.gui import Bridge
from eva.intelligence.backends import IncompleteGeneration, InferenceBackend, InferenceRequest, InferenceUnavailable
from eva.resources import Budget

MODEL="qwen4-35b-a3b"
USAGE={"prompt_tokens":6144,"completion_tokens":2048,"total_tokens":8192}
QUESTION="人間が知識を持っていることと、その知識を理解していることには、どのような違いがあると思いますか？"
SECRET="should-not-be-displayed"

def test_gui_reports_limit_without_accepting_partial_then_recovers(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        history=[]
        # This fixture tests generation limits at a fixed host pressure.
        app.resources.pressure=lambda budget=None:0.0
        async def factory(req):
            body=json.loads(await req.aread())
            history.append(body)
            effort=body["reasoning_effort"]
            text=SECRET if effort=="medium" else "知っている事実を新しい状況へ応用できるかが違います。"
            return httpx.Response(200,json={"choices":[{"finish_reason":"length" if effort=="medium" else "stop",
                "message":{"content":text,"reasoning_content":SECRET}}],"usage":USAGE})
        backend=InferenceBackend("compatible","http://127.0.0.1:8000/v1",schema_format="prompt",
            reasoning_effort="medium",generation_timeout=120,generation_tokens=2048,transport=httpx.MockTransport(factory))
        app.registry.backends["qa-backend"]=backend
        app.resources.configure("CUSTOM",asdict(Budget(token_budget=2048)))
        app.store.put("model_registry","q35",{"model_id":MODEL,"display_name":MODEL,
            "backend_id":"qa-backend","backend_kind":"compatible","local":True,"availability":True,
            "capabilities":{"chat":True,"stream":True,"structured":False}})
        app.store.put("operational","inference",{"auto":False,"routes":{"chat":"q35"}})
        bridge=Bridge(tmp_path/"unused.db",tmp_path)
        bridge.app=app
        bridge.loop=asyncio.get_running_loop()
        bridge.stop_signal=asyncio.Event()
        got=asyncio.Queue()
        bridge.result.connect(lambda key,val:got.put_nowait((key,val)))
        bridge.failure.connect(lambda key,val:got.put_nowait(("error",val)))
        try:
            async def chat(key):
                assert bridge.call("chat:"+key,lambda a:a.chat(QUESTION,turn_id=key))
                k,reply=await asyncio.wait_for(got.get(),4)
                assert k=="chat:"+key and SECRET not in reply,reply
                return reply
            reply=await chat("exhausted")
            assert "生成トークンの上限" in reply and "low" in reply
            p=app.store.get("dialogue_traces","exhausted")["phases"]
            assert p["response"]["status"]=="generation_limit" and p["reasoning"]["answer_path"]=="generation_limit"
            last=p["reasoning"]["attempts"][-1]
            assert last["finish_reason"]=="length" and last["max_tokens"]==2048
            assert last["prompt_tokens"]==6144 and last["completion_tokens"]==2048
            assert last["reasoning_chars"]==last["final_chars"]==len(SECRET) and "reasoning_tokens" not in last
            assert any(row.get("reply_failed") for _,row in app.store.rows("episodes",kind="assistant"))
            assert [r["reasoning_effort"] for r in history]==["medium"]
            backend.reasoning_effort="low"
            assert "応用できるか" in await chat("resolved")
            assert SECRET not in json.dumps(history,ensure_ascii=False)
            assert not any("生成トークンの上限" in m["content"] for m in history[-1]["messages"])
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())

@pytest.mark.parametrize(("finish","done","text","error"),[
    ("stop",True,"正常",None),("stop",False,"正常",None),(None,True,"互換",None),
    ("length",True,"途中",IncompleteGeneration),(None,False,"途中",InferenceUnavailable),
    ("stop",True,"",InferenceUnavailable),("content_filter",True,"拒否",InferenceUnavailable)])
def test_sse_validates_finish_and_never_yields_reasoning(finish,done,text,error):
    def frame(item):
        return "data: "+json.dumps(item)+"\n\n"
    lines=frame({"choices":[{"delta":{"reasoning_content":SECRET}}]})
    if text:
        lines+=frame({"choices":[{"delta":{"content":text}}]})
    if finish:
        lines+=frame({"choices":[{"delta":{},"finish_reason":finish}]})
        lines+=frame({"choices":[],"usage":USAGE})
    if done:
        lines+="data: [DONE]\n\n"
    async def run():
        req=InferenceRequest("chat",[],diagnostics=[{}])
        server=httpx.MockTransport(lambda _:httpx.Response(200,text=lines))
        backend=InferenceBackend("compatible","http://127.0.0.1:8000/v1",transport=server)
        parts=[]
        async def read():
            async with aclosing(backend.stream(MODEL,req,{})) as gen:
                async for part in gen:
                    parts.append(part)
        try:
            if error:
                with pytest.raises(error):
                    await read()
            else:
                await read()
            assert "".join(parts)==text and SECRET not in parts
            record=req.diagnostics[0]
            assert record["stream_terminal"]==bool(done or finish) and record["reasoning_chars"]==len(SECRET)
            if finish:
                assert record["finish_reason"]==finish and record["completion_tokens"]==2048
        finally:
            await backend.close()
    asyncio.run(run())

def test_direct_control_probe_uses_local_http_no_raw_outputs():
    path=Path(__file__).resolve().parents[1]/"Probe-EVA-LAMQ.py"
    spec=importlib.util.spec_from_file_location("probe",path)
    probe=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    wire=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            wire.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            current=wire[-1]
            msg={"content":"本文","reasoning_content":SECRET}
            if current["stream"]:
                body='data: '+json.dumps({"choices":[{"delta":msg,"finish_reason":"stop"}]})+'\n\n'
                body+='data: '+json.dumps({"choices":[],"usage":USAGE})+'\n\ndata: [DONE]\n\n'
            else:
                body=json.dumps({"choices":[{"message":msg,"finish_reason":"length"}],"usage":USAGE})
            payload=body.encode()
            self.send_response(200)
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    t=threading.Thread(target=server.serve_forever,daemon=True)
    t.start()
    try:
        probe.URL=f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        a=probe.probe("medium",2048,False,3)
        b=probe.probe("low",2048,True,3)
        assert a["finish_reason"]=="length" and b["done_marker"] and b["finish_reason"]=="stop"
        assert a["completion_tokens"]==b["completion_tokens"]==2048
        assert a["reasoning_chars"]==len(SECRET) and b["final_chars"]==2
        assert SECRET not in json.dumps([a,b])
        assert wire[0]["messages"]==wire[1]["messages"]
    finally:
        server.shutdown()
        server.server_close()
        t.join()


def test_gui_edits_same_connection_without_changing_routes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from eva import gui
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            key=app.registry.configure("compatible","http://127.0.0.1:8000/v1",schema_format="prompt",
                                       reasoning_effort="medium",generation_timeout=120,generation_tokens=2048)
            routes={"auto":False,"routes":{"chat":"original-route"}}
            app.store.put("operational","inference",routes)
            saved=app.store.get("intelligence_backends",key)
            sent=[]
            form=SimpleNamespace(tables={"backends":SimpleNamespace(record=lambda:(key,saved))},
                                 _send=lambda tag,fn:sent.append((tag,fn)))
            def fields(_,title,rows):
                assert rows[0][2][1]=="medium" and rows[1][2]=="120" and rows[2][2]=="2048"
                return {"reasoning_effort":"low","generation_timeout":"120","generation_tokens":"2048"}
            async def refresh():
                return {}
            monkeypatch.setattr(gui,"ask_fields",fields)
            monkeypatch.setattr(app.registry,"refresh",refresh)
            gui.Window._edit_local_generation(form)
            assert len(sent)==1 and sent[0][0]=="backend"
            await sent[0][1](app)
            assert app.store.get("intelligence_backends",key)=={**saved,"reasoning_effort":"low"}
            assert app.store.get("operational","inference")==routes
        finally:
            await app.close()
    asyncio.run(run())
