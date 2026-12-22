import asyncio
import importlib.util
import json
import os
from pathlib import Path
from dataclasses import asdict

import httpx

from eva.app import EVA
from eva.gui import Bridge
from eva.intelligence.backends import InferenceBackend
from eva.resources import Budget


def test_gui_dialogue_inference_and_unrelated_ledger_paths(tmp_path):
    async def run():
        delay=float(os.environ.get("EVA_DIAG_DELAY", "0"))
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        sent=[]
        fake_responses=["current","both","concept","unknown_citation","bad_json","bad_json","cut","empty"]
        async def api(request):
            body=json.loads(await request.aread())
            sent.append(body)
            mode=fake_responses.pop(0)
            assert request.url.path=="/v1/chat/completions"
            assert body["model"]=="qwen4-35b-a3b" and body["reasoning_effort"]=="medium"
            assert "response_format" not in body and body["max_tokens"]==2048
            if mode=="concept":
                assert "JSON Schema:" not in body["messages"][0]["content"]
                answer="事実を覚えているだけでは、別の状況で理由を説明できるとは限りません。"
            else:
                assert "JSON Schema:" in body["messages"][0]["content"]
                packet=json.loads(body["messages"][-1]["content"])
                evidence={r["tag"]:r for r in packet["evidence"] if r["provider"]=="self"}
                citations=[r["id"] for r in evidence.values()]
                answer="測定条件の再現性を照合しています。"
                if mode=="current":
                    if delay:
                        await asyncio.sleep(delay)
                    assert list(evidence)==["current_activity"]
                    assert "測定条件の再現性" in evidence["current_activity"]["text"]
                    assert "無関係な目的" not in evidence["current_activity"]["text"]
                if mode=="both":
                    assert set(evidence)=={"limitations","improvement"}
                    answer="未検証の条件では精度を保証できません。既存能力を保てるか、隔離環境で比較します。"
                if mode=="unknown_citation":
                    citations=["R999"]
                answer=json.dumps({"summary":answer,"citations":citations},ensure_ascii=False)
                if mode=="bad_json":
                    answer="not json"
                if mode=="empty":
                    answer=""
            return httpx.Response(200,json={"choices":[{"finish_reason":"length" if mode=="cut" else "stop",
                "message":{"content":answer,"reasoning_content":"private-thought-sentinel"}}]})

        router=app.router
        backend=InferenceBackend("compatible","http://127.0.0.1:8000/v1",schema_format="prompt",
            reasoning_effort="medium",generation_timeout=120,generation_tokens=2048,transport=httpx.MockTransport(api))
        router.registry.backends["lamq"]=backend
        app.resources.configure("CUSTOM",asdict(Budget(token_budget=2048)))
        app.store.put("model_registry","q35",{"model_id":"qwen4-35b-a3b","display_name":"Qwen4",
            "backend_id":"lamq","backend_kind":"compatible","local":True,"availability":True,
            "capabilities":{"chat":True,"stream":True,"structured":False}})
        app.store.put("operational","inference",{"auto":False,"routes":{"chat":"q35"}})
        app.store.put("operational","workspace",{"current":"running"})
        app.store.put("thoughts","running",{"id":"running","status":"running","proposed_activity":"research",
                                         "hypothesis":"測定条件の再現性を照合する"})
        app.store.put("goals","test",{"description":"無関係な目的","status":"active"})
        bridge=Bridge(tmp_path/"unused.db",tmp_path)
        bridge.app=app
        bridge.loop=asyncio.get_running_loop()
        bridge.stop_signal=asyncio.Event()
        received=asyncio.Queue()
        bridge.result.connect(lambda key,val:received.put_nowait((key,val)))
        bridge.failure.connect(lambda key,val:received.put_nowait(("failure",val)))

        async def chat(text,tid):
            name="chat:"+tid
            assert bridge.call(name,lambda a:a.chat(text,turn_id=tid))
            key,response=await asyncio.wait_for(received.get(),delay+4)
            assert key==name and "private-thought-sentinel" not in response, response
            return response,app.store.get("dialogue_traces",tid)["phases"]["reasoning"]
        try:
            answer,trace=await chat("現在、どんなことを考えていますか？","current")
            assert "測定条件の再現性" in answer and trace["turn_deadline_s"]==128
            assert trace["attempts"][0]["status"]=="decoded" and trace["attempts"][0]["separate_reasoning"]
            assert trace["attempts"][0]["ms"]>=delay*1000-1
            assert trace["citation_validation"] and trace["answer_path"]=="model_inference"
            answer,trace=await chat("あなたに足りない技能と、これから身につけたいことを聞かせて。","both")
            assert "隔離環境で比較" in answer and trace["citation_validation"]
            answer,trace=await chat("知識を持つことと理解することはどう違いますか？","concept")
            assert "理由を説明" in answer and trace["generation_path"]=="ordinary"
            for mode,code in (("unknown","unknown_citation"),("bad","JSONDecodeError"),
                              ("cut","IncompleteGeneration"),("empty","InferenceUnavailable")):
                answer,trace=await chat("いま何を検討している？",mode)
                assert "モデルによる説明を採用できなかった" in answer
                assert trace["answer_path"]=="current_self_ledger"
                assert code in trace.get("candidate_rejection_codes",[]) or trace.get("model_fallback_reason")==code
                if mode=="bad":
                    assert len(trace["attempts"])==2
                    assert trace["attempts"][0]["adjustment"]=="retry_strict_json_same_model"
                    assert all(r["error"]=="JSONDecodeError" for r in trace["attempts"])
                if mode=="cut":
                    assert trace["attempts"][0]["finish_reason"]=="length"
            assert not fake_responses
        finally:
            await app.close()
            await backend.close()
        script=Path(__file__).resolve().parents[1]/"Export-EVA-Dialogue-Trace.py"
        spec=importlib.util.spec_from_file_location("export_trace",script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        exported=module.export(tmp_path/"eva.db",7)
        raw=json.dumps(exported,ensure_ascii=False)
        assert len(exported)==7 and "qwen4-35b-a3b" in raw and "unknown_citation" in raw
        assert "測定条件" not in raw and "private-thought-sentinel" not in raw and "127.0.0.1" not in raw

    asyncio.run(run())
