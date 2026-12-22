import asyncio
import json
import os
from contextlib import aclosing

import httpx
import pytest
from jsonschema import ValidationError

from eva.app import EVA
from eva.intelligence.backends import InferenceBackend, InferenceRequest, InferenceUnavailable, structured
from eva.intelligence.benchmark import SCHEMA


class SimulatedServer:
    """HTTP protocol test fixture. Responses in this file do not measure model capabilities."""
    def __init__(self):
        self.online = True
        self.bad_generation = False
        self.seen = []

    def __call__(self, req):
        path = req.url.path
        payload = json.loads(req.content) if req.content else {}
        self.seen.append((path, payload))
        if not self.online:
            raise httpx.ConnectError("test offline", request=req)
        if path in {"/api/version", "/health", "/props"}:
            return httpx.Response(200, json={"version": "test", "status": "ok"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "sim-ollama", "size": 1200000}]})
        if path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "vision", "embedding", "thinking"],
                "model_info": {"test.context_length": 4096}})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "sim-compatible", "capabilities": ["structured"]}]})
        if path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1., 2., 3.] for _ in payload["input"]]})
        if path in {"/api/chat", "/v1/chat/completions"}:
            if self.bad_generation:
                return httpx.Response(500, json={"error": "test failure"})
            output = '{"answer":31}' if payload.get("format") or payload.get("response_format") else "会話テスト用応答"
            if payload["stream"]:
                body = (json.dumps({"message": {"content": output}}) + "\n") if path.startswith("/api") else (
                    "data: " + json.dumps({"choices": [{"delta": {"content": output}}]}) + "\n\ndata: [DONE]\n\n")
                return httpx.Response(200, text=body)
            wrapped = {"message": {"content": output}}
            return httpx.Response(200, json=wrapped if path.startswith("/api") else {"choices": [wrapped]})
        return httpx.Response(404)


async def fixture_app(tmp_path):
    a, b, c = SimulatedServer(), SimulatedServer(), SimulatedServer()
    transports = {key: httpx.MockTransport(server)
                  for key, server in [("local-ollama", a), ("compatible", b), ("local-llama", c)]}
    eva = EVA(tmp_path / "eva.db", tmp_path / "scratch", transports=transports)
    eva.registry.configure("compatible", "http://127.0.0.1:8981/v1", key="compatible")
    await eva.registry.refresh()
    return eva, a, b, c


def test_multiple_backend_protocols_and_capabilities(tmp_path):
    async def run():
        eva, a, b, c = await fixture_app(tmp_path)
        try:
            models = [row for _, row in eva.store.rows("model_registry")]
            assert {r["backend_kind"] for r in models} == {"llama.cpp", "ollama", "compatible"}
            ollama = next(r for r in models if r["backend_kind"] == "ollama")
            assert ollama["capabilities"]["image"] and ollama["capabilities"]["embed"]
            assert ollama["context_length"] == 4096
            assert ("/api/show", {"model": "sim-ollama"}) in a.seen
            assert c.seen[0][0] == "/health"
            space, vecs = await eva.router.embed(["hello"])
            assert space.startswith("model:") and vecs == [[1., 2., 3.]]
            with pytest.raises(ValueError):
                eva.registry.configure("compatible", "http://remote.example/v1", allow_remote=True)
            with pytest.raises(PermissionError):
                eva.registry.configure("compatible", "https://remote.example/v1")
        finally:
            await eva.close()
    asyncio.run(run())


def test_measured_and_task_specific_model_routing(tmp_path):
    async def run():
        eva, *_ = await fixture_app(tmp_path)
        try:
            models = {r["backend_kind"]: k for k, r in eva.store.rows("model_registry")}
            eva.store.put("model_benchmarks", models["compatible"],
                          {"task_quality_scores": {"chat": 1., "research": .1}, "generation_speed": 65})
            eva.store.put("model_benchmarks", models["llama.cpp"],
                          {"task_quality_scores": {"chat": .3, "research": .95}, "generation_speed": 22})
            assert eva.router.ranked(InferenceRequest("chat", []))[0][0] == models["compatible"]
            assert eva.router.ranked(InferenceRequest("research", []))[0][0] == models["llama.cpp"]
            eva.store.put("operational", "inference", {"routes": {"chat": models["ollama"]}, "auto": False})
            assert [k for k, _ in eva.router.ranked(InferenceRequest("chat", []))] == [models["ollama"]]
        finally:
            await eva.close()
    asyncio.run(run())


def test_schema_validation_and_stream(tmp_path):
    async def run():
        eva, *_ = await fixture_app(tmp_path)
        try:
            req = InferenceRequest("extract", [{"role": "user", "content": "JSON answer"}], response_schema=SCHEMA)
            value, _ = await eva.router.generate(req)
            assert value == {"answer": 31}
            with pytest.raises(ValidationError):
                structured('{"answer":"31"}', SCHEMA)
            backend = eva.registry.backends["local-ollama"]
            caps = await backend.capabilities("sim-ollama")
            async with aclosing(backend.stream("sim-ollama", req, caps)) as stream:
                chunks = [part async for part in stream]
            assert structured("".join(chunks), SCHEMA) == value
        finally:
            await eva.close()
    asyncio.run(run())


def test_fallback_and_reconnection_preserve_identity(tmp_path):
    async def run():
        eva, a, b, _ = await fixture_app(tmp_path)
        try:
            ids = {r["backend_kind"]: k for k, r in eva.store.rows("model_registry")}
            identity = eva.store.identity()
            eva.store.put("operational", "inference", {"routes": {"chat": ids["ollama"]},
                         "fallback": ids["compatible"], "auto": False})
            request = InferenceRequest("chat", [{"role": "user", "content": "test"}])
            a.bad_generation = True
            assert (await eva.router.generate(request))[1] == ids["compatible"]
            assert eva.store.identity() == identity
            a.online = False
            await eva.registry.refresh()
            assert eva.store.get("intelligence_backends", "local-ollama")["status"] == "offline"
            a.online, a.bad_generation = True, False
            await eva.registry.refresh()
            assert eva.store.get("intelligence_backends", "local-ollama")["status"] == "online"
            assert (await eva.router.generate(request))[1] == ids["ollama"]
            assert eva.store.identity() == identity
            assert not eva.store.rows("events", event_type="knowledge", source="inference")
            assert eva.store.get("operational","inference_fallback:chat")["kind"]=="explicit"
        finally:
            await eva.close()
    asyncio.run(run())


@pytest.mark.live
@pytest.mark.parametrize("kind,env_key,model_key", [
    ("ollama", "EVA_LIVE_OLLAMA", "EVA_LIVE_OLLAMA_MODEL"),
    ("llama.cpp", "EVA_LIVE_LLAMA", "EVA_LIVE_LLAMA_MODEL"),
    ("compatible", "EVA_LIVE_COMPATIBLE", "EVA_LIVE_COMPATIBLE_MODEL"),
])
def test_real_backend_text(tmp_path, kind, env_key, model_key):
    url = os.environ.get(env_key)
    if not url:
        pytest.skip(f"{env_key} is not set")
    if kind == "compatible" and os.environ.get("EVA_LIVE_COMPATIBLE_TOKEN"):
        token_env = "EVA_LIVE_COMPATIBLE_TOKEN"
    else:
        token_env = ""

    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch")
        try:
            key = eva.registry.configure(kind, url, key="live", allow_remote=kind == "compatible", key_env=token_env)
            await eva.registry.refresh()
            selected = os.environ.get(model_key)
            models = [(model_id, row) for model_id, row in eva.store.rows("model_registry", 80, backend_id=key)
                      if row["availability"] and row["capabilities"].get("chat") and
                      (not selected or row["model_id"] == selected)]
            assert models, eva.store.get("intelligence_backends", key)
            model_id, model = models[0]
            request = InferenceRequest("chat", [{"role": "user", "content":
                "2 足す 3 はいくつですか。数字だけで短く答えてください。"}],
                model_preference=model_id, token_budget=384, timeout=100)
            answer, routed = await eva.router.generate(request)
            assert routed == model_id and "5" in answer, answer
            after = eva.store.identity()
            assert after["id"]
            print(f"{kind}: {model['model_id']} => {answer.strip()}")
        finally:
            await eva.close()
    asyncio.run(run())


@pytest.mark.live
def test_real_ollama_image_and_structured_output(tmp_path):
    url, vision = os.environ.get("EVA_LIVE_OLLAMA"), os.environ.get("EVA_LIVE_VISION_MODEL")
    if not url or not vision:
        pytest.skip("an explicit local vision model is required")

    async def run():
        import cv2
        import numpy as np
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch")
        try:
            key = eva.registry.configure("ollama", url, key="vision-live")
            await eva.registry.refresh()
            model_id, model = next((model_id, row) for model_id, row in eva.store.rows("model_registry", backend_id=key)
                                   if row["model_id"] == vision)
            assert model["capabilities"]["image"]
            req = InferenceRequest("extract", [{"role": "user", "content": "12 + 19。JSONの answer に整数を返す。"}],
                                   response_schema=SCHEMA, model_preference=model_id, timeout=100, token_budget=360)
            assert (await eva.router.generate(req))[0] == {"answer": 31}
            image = np.zeros((384, 384, 3), dtype="uint8")
            image[:, :] = (0, 0, 255)
            assert cv2.imwrite(str(tmp_path / "red.png"), image)
            event = await eva.perception.import_file(tmp_path / "red.png")
            text = eva.store.get("events", event)["content"]["text"]
            assert "赤" in text or "red" in text.casefold(), text
            print(f"{vision} image => {text}")
        finally:
            await eva.close()
    asyncio.run(run())


def test_active_local_request_does_not_lose_model_on_discovery(tmp_path):
    async def run():
        upstream = SimulatedServer()
        app = EVA(tmp_path/"eva.db",tmp_path/"scratch",
                  transports={"busy":httpx.MockTransport(upstream)})
        try:
            key=app.registry.configure("compatible","http://127.0.0.1:9000",key="busy",schema_format="json_object")
            config=app.store.get("intelligence_backends", key)
            assert await app.registry._refresh_one(key, config) == "online"
            backend=app.registry.backends[key]
            model=app.store.rows("model_registry",1,backend_id=key)[0][1]
            req=InferenceRequest("think",[{"role":"user","content":"fixture"}],response_schema=SCHEMA)
            path, payload=backend._payload("sim-compatible",req,False,model["capabilities"]["structured"])
            assert path == "v1/chat/completions"
            assert payload["response_format"] == {"type":"json_object","schema":SCHEMA}
            upstream.online=False
            backend.running["busy-wire"]=asyncio.current_task()
            try:
                before=len(upstream.seen)
                assert await app.registry._refresh_one(key, app.store.get("intelligence_backends",key)) == "online"
                assert len(upstream.seen)==before
                assert app.store.rows("model_registry",1,backend_id=key)[0][1]["availability"]
            finally:
                backend.running.clear()
            assert await app.registry._refresh_one(key, app.store.get("intelligence_backends",key)) == "offline"
            assert not app.store.rows("model_registry",1,backend_id=key)[0][1]["availability"]
        finally:
            await app.close()
    asyncio.run(run())
