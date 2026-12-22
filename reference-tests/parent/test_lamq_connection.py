"""LAMQ wire compatibility using a local HTTP double; no GPU or model claim."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from eva.app import EVA
from eva.gui import Window
from eva import gui
from eva.intelligence.backends import InferenceRequest, InferenceUnavailable
from eva.kernel import CognitiveEvent

MODEL="qwen4-35b-a3b"

def test_gui_configuration_routes_ordinary_thought_and_extract(tmp_path,monkeypatch):
    wire=[]
    class Server(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def respond(self,data,status=200):
            body=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def respond_sse(self, answer):
            chunks = [{"reasoning_content":"内部推論（非表示）"}, {"content":answer}, {}]
            body = ("".join("data: " + json.dumps({"choices":[{"delta":chunk}]},ensure_ascii=False)
                            + "\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            assert self.path=="/v1/models"
            self.respond({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"lamq","context_length":8192}]})
        def do_POST(self):
            assert self.path=="/v1/chat/completions"
            req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            wire.append(req)
            assert req["model"]==MODEL and "response_format" not in req
            assert not self.headers.get("Authorization") and req["reasoning_effort"]=="medium"
            if not req.get("stream"):
                assert req["max_tokens"]==2048
            system=req["messages"][0]["content"]
            content=req["messages"][-1]["content"]
            if req.get("stream"):
                from eva.intelligence.benchmark import TASKS
                task=next(entry for entry in TASKS if entry[1]==content)
                answer=task[2] if not task[3] else json.dumps({"answer":task[2]})
                if task[3]:
                    assert "JSON Schema:" in system
                self.respond_sse(answer)
                return
            if "role_tasks" in content:
                assert "JSON Schema:" in system
                text=json.dumps({"frame":{"concepts":[],"relations":[]},"roles":{
                    "Association":{"idea":"温度上昇と周期の差を同一時刻の観測で比較する。","evidence_ids":["M1"],
                                   "question":"","action":"consolidate"}}},ensure_ascii=False)
            elif "quotation" in content:
                assert "JSON Schema:" in system
                text=json.dumps({"claims":[{"subject":"試料A","predicate":"設定温度","value":"20度",
                    "evidence":"試料Aの設定温度は20度でした。","scope":"今回の試験"}],"concepts":[],"relations":[],
                    "question":"","question_evidence":""},ensure_ascii=False)
            elif '"claims"' in content:
                assert "JSON Schema:" in system
                text='{"comparisons":[],"question":"","support":["C1"],"criterion_met":false}'
            elif "JSON Schema:" in system:
                text='{"answer":"bad type"}'
            else:
                text="試験対話の応答です。"
            self.respond({"choices":[{"message":{"content":text,"reasoning_content":"not displayed"}}]})
    server=ThreadingHTTPServer(("127.0.0.1",0),Server)
    runner=threading.Thread(target=server.serve_forever,daemon=True)
    runner.start()
    async def exercise():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            from dataclasses import asdict
            from eva.resources import Budget
            app.resources.configure("CUSTOM",asdict(Budget(token_budget=2048)))
            for key,_ in app.store.rows("intelligence_backends"):
                await app.registry.remove(key)
            calls=[]
            form=SimpleNamespace(_send=lambda tag,fn:calls.append((tag,fn)))
            def setup(_parent,_title,fields):
                assert ("schema_format","構造化出力（LAMQは prompt）",
                        (["json_schema","json_object","prompt"],"json_schema"),"combo") in fields
                return {"kind":"compatible","url":f"http://127.0.0.1:{server.server_address[1]}/v1",
                        "key_env":"","allow_remote":False,"schema_format":"prompt",
                        "reasoning_effort":"medium","generation_timeout":"120","generation_tokens":"2048"}
            monkeypatch.setattr(gui,"ask_fields",setup)
            Window._add_backend(form)
            assert len(calls)==1 and calls[0][0]=="backend"
            await calls.pop()[1](app)
            rows=app.store.rows("model_registry")
            assert len(rows)==1
            key, row=rows[0]
            assert row["display_name"]==MODEL and row["context_length"]==8192
            assert row["local"] and row["availability"] and not row["capabilities"]["structured"]
            form.data={"models":rows}
            label=f"{MODEL} · compatible · {key[:5]}"
            monkeypatch.setattr(gui,"ask_fields", lambda *_: {
                "auto":False,"backend_priority":"compatible","fallback":"","chat":label,"think":label,"extract":label,
                "research":"","vision":"","embed":""})
            Window._routes(form)
            assert calls[0][0]=="routes"
            calls.pop()[1](app)
            settings=app.store.get("operational","inference")
            assert settings["routes"]==dict.fromkeys(["chat","think","extract"],key) and settings["auto"] is False
            reply=await app.chat("こんにちは。")
            assert "試験対話の応答です。" in reply and "not displayed" not in reply
            origin=app.store.episode("observation","温度が上がると周期に差が出た。",{"private":True})
            ident=app.store.emit(CognitiveEvent("test","observation",{"text":"計測条件を照合する。"},
                                   related_memory_ids=[origin],provenance={"private":True}))
            _, contributions=await app.deliberation.generate(app.store.get("events",ident),["Association"],[],compact=True)
            assert len(contributions)==1 and contributions[0]["evidence_ids"]==[origin]
            async def document(url):
                return [{"body":"試料Aの設定温度は20度でした。","document_kind":"web",
                         "title":"温度観測資料","url":url,"provider":"fixture","coverage":"full"}]
            monkeypatch.setattr(app.research, "_url", document)
            app.store.put("permissions", "web", {"enabled": True})
            learned=await app.research.investigate("試料Aの設定", url="https://example.test/temperature", manual=True)
            assert learned["gain"] > 0 and len(learned["knowledge_ids"]) == 1
            claim=app.store.get("knowledge_claims",learned["knowledge_ids"][0])
            assert claim["value"]=="20度" and claim["evidence"]=="試料Aの設定温度は20度でした。"
            assert learned["decisive"] is False  # one source is not conclusive
            schema={"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]}
            with pytest.raises(InferenceUnavailable):
                await app.router.generate(InferenceRequest("extract",[{"role":"user","content":"型の検証"}],response_schema=schema))
            form.tables={"models":SimpleNamespace(record=lambda: (key,row))}
            Window._bench(form)
            assert calls[0][0]=="benchmark"
            metrics=await calls.pop()[1](app)
            assert all(v==1 for v in metrics["task_quality_scores"].values())
            assert metrics["structured_output_success_rate"]==1
            assert metrics["first_token_latency"]>0 and metrics["generation_speed"]>0
            assert metrics["measured_memory"] is None  # LAMQ did not report VRAM
            monkeypatch.setattr(gui,"ask_fields", lambda *_: {
                "auto":True,"backend_priority":"compatible","fallback":"","chat":"","think":"",
                "extract":"","research":"","vision":"","embed":""})
            Window._routes(form)
            calls.pop()[1](app)
            assert [k for k,_ in app.router.ranked(InferenceRequest("chat",[],local_only=True))]==[key]
            assert len(wire)>=9
        finally:
            await app.close()
    try:
        asyncio.run(exercise())
    finally:
        server.shutdown()
        server.server_close()
        runner.join()


def test_explicit_prompt_mode_ignores_native_schema_flag_but_default_is_unchanged():
    from eva.intelligence.backends import InferenceBackend

    async def compare():
        schema={"type":"object","properties":{"ready":{"type":"boolean"}},"required":["ready"]}
        request=InferenceRequest("extract",[{"role":"user","content":"状態を返してください"}],response_schema=schema)
        for mode in ("prompt","json_schema","json_object"):
            backend=InferenceBackend("compatible","http://127.0.0.1:8099",schema_format=mode)
            try:
                caps=await backend.capabilities(MODEL,{"capabilities":["structured"],"context_length":8192})
                assert caps["structured"] is (mode!="prompt")
                for stream in (False,True):
                    path,body=backend._payload(MODEL,request,stream,structured_capable=True)
                    assert path=="v1/chat/completions" and body["stream"] is stream
                    if mode=="prompt":
                        assert "response_format" not in body and "JSON Schema:" in body["messages"][0]["content"]
                    else:
                        assert body["response_format"]["type"]==mode and body["messages"]==request.messages
            finally:
                await backend.close()
    asyncio.run(compare())


def test_timeout_and_cancel_disconnect_real_loopback_and_release_queue(tmp_path):
    from types import SimpleNamespace
    from eva.gui import Bridge
    from eva.intelligence.backends import InferenceBackend

    async def exercise():
        starts=asyncio.Queue()
        ends=asyncio.Queue()
        async def connection(reader,writer):
            try:
                header=(await reader.readuntil(b"\r\n\r\n")).decode()
                length=next(int(line.split(":")[1]) for line in header.splitlines()
                            if line.lower().startswith("content-length:"))
                req=json.loads(await reader.readexactly(length))
                await starts.put(req)
                if req["messages"][-1]["content"]=="recovery":
                    body=b'{"choices":[{"message":{"content":"recovered","reasoning_content":"hidden"}}]}'
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "
                                 +str(len(body)).encode()+b"\r\n\r\n"+body)
                    await writer.drain()
                    return
                assert await asyncio.wait_for(reader.read(),5)==b""
                await ends.put(True)
            finally:
                writer.close()
                await writer.wait_closed()
        server=await asyncio.start_server(connection,"127.0.0.1",0)
        port=server.sockets[0].getsockname()[1]
        backend=InferenceBackend("compatible",f"http://127.0.0.1:{port}/v1",
                                 schema_format="prompt",reasoning_effort="medium",generation_timeout=1)
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            key="loopback"
            from dataclasses import asdict
            from eva.resources import Budget
            app.resources.configure("CUSTOM",asdict(Budget(inference_workers=1)))
            app.registry.backends[key]=backend
            app.store.put("model_registry","lamq",{"backend_id":key,"backend_kind":"compatible","local":True,
                "model_id":MODEL,"display_name":MODEL,"capabilities":{"chat":True},"availability":True})
            app.store.put("operational","inference",{"auto":False,"routes":{"chat":"lamq"}})
            def query(text,ident=None):
                return InferenceRequest("chat",[{"role":"user","content":text}],priority=0,timeout=30,
                                        **({"request_id":ident} if ident else {}))
            before=asyncio.get_running_loop().time()
            with pytest.raises(InferenceUnavailable,match="Timeout"):
                await app.router.generate(query("timeout"))
            assert .8 < asyncio.get_running_loop().time()-before < 4
            assert (await starts.get())["reasoning_effort"]=="medium"
            await asyncio.wait_for(ends.get(),3)
            backend.generation_timeout=15
            bridge=Bridge(tmp_path/"unused.db",tmp_path)
            bridge.app=app
            bridge.loop=asyncio.get_running_loop()
            bridge.stop_signal=asyncio.Event()
            failures=asyncio.Queue()
            bridge.failure.connect(lambda n,e:failures.put_nowait((n,e)))
            assert bridge.call("chat:running",lambda a:a.router.generate(query("cancel","running")))
            await asyncio.wait_for(starts.get(),3)
            assert bridge.call("chat:queued",lambda a:a.router.generate(query("never sent","queued")))
            # The GUI uses this exact Bridge cancellation entry for its tracked turns.
            # Both turns are cancelled without relying on the server's normal response.
            Window._cancel_chat(SimpleNamespace(chat_inflight={"running","queued"},bridge=bridge))
            received={await asyncio.wait_for(failures.get(),3) for _ in range(2)}
            assert received=={("chat:running","対話を中断しました"),("chat:queued","対話を中断しました")}
            await asyncio.wait_for(ends.get(),3)
            answer,selected=await app.router.generate(query("recovery"))
            assert answer=="recovered" and "hidden" not in answer and selected=="lamq"
            assert (await starts.get())["messages"][-1]["content"]=="recovery"
            assert starts.empty() and not backend.running and not bridge.chat_calls
        finally:
            await app.close()
            server.close()
            await server.wait_closed()
    asyncio.run(exercise())
