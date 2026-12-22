import asyncio
import json

import httpx
import pytest

from eva.app import EVA
from eva.intelligence.backends import InferenceRequest, InferenceUnavailable
from eva.intelligence.prompt_budget import Packet
from eva.observation_feed import attach, detach

SCHEMA = {"type":"object","properties":{"answer":{"type":"integer"}},
          "required":["answer"],"additionalProperties":False}


def request(task="chat", **kw):
    return InferenceRequest(task,[{"role":"user","content":"検証対象です。"}],
                            diagnostics=[], local_only=True, **kw)


class Endpoint:
    def __init__(self, model, releases=None):
        self.model, self.releases = model, releases
        self.calls = []
        self.modes = []
        self.active = self.maximum = 0
        self.entered = asyncio.Event()
        self.reasoning_sent = asyncio.Event()

    async def __call__(self, req):
        if req.url.path=="/v1/models":
            return httpx.Response(200,json={"data":[{"id":self.model,"context_length":8192}]})
        self.calls.append(json.loads(req.content))
        mode=self.modes.pop(0) if self.modes else None
        if mode=="busy":
            return httpx.Response(503,json={"error":"server busy"})
        if mode=="fail":
            return httpx.Response(500,json={"error":"sensitive payload"})
        if self.calls[-1]["stream"]:
            parent=self
            class Stream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield b'data: {"choices":[{"delta":{"reasoning_content":"provider-only thought"},"finish_reason":null}]}\n\n'
                    parent.reasoning_sent.set()
                    if parent.releases:
                        await parent.releases.wait()
                    yield b'data: {"choices":[{"delta":{"content":"{\\"answer\\":31}"},"finish_reason":null}]}\n\n'
                    yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    yield b'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":20,"total_tokens":70}}\n\n'
                    yield b'data: [DONE]\n\n'
            return httpx.Response(200,stream=Stream())
        self.active+=1
        self.maximum=max(self.maximum,self.active)
        self.entered.set()
        try:
            if self.releases:
                await self.releases.wait()
            final='{"answer":31}' if not mode else '{"answer":"wrong"}'
            return httpx.Response(200,json={"choices":[{"message":{"content":final},
                                  "finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":20}})
        finally:
            self.active-=1


async def app_fixture(tmp_path, primary, alternate):
    def absent(req):
        return httpx.Response(404)
    transports={k:httpx.MockTransport(v) for k,v in [("p",primary),("q",alternate),
                ("local-llama",absent),("local-ollama",absent)]}
    eva=EVA(tmp_path/"test.db",tmp_path/"scratch",transports=transports)
    for key,port in (("p",9010),("q",9011)):
        eva.registry.configure("compatible",f"http://127.0.0.1:{port}/v1",key=key,
                               schema_format="prompt",generation_timeout=12,generation_tokens=2048)
    await eva.registry.refresh()
    keys={row["backend_id"]:key for key,row in eva.store.rows("model_registry")}
    return eva,keys


@pytest.mark.parametrize("auto",[False,True])
def test_explicit_pin_never_uses_other_backend_on_failure(tmp_path,auto):
    async def run():
        primary,alternate=Endpoint("qwen4-35b-a3b"),Endpoint("other")
        app,keys=await app_fixture(tmp_path,primary,alternate)
        try:
            app.store.put("operational","inference",{"auto":auto,"routes":{"chat":keys["p"]},"fallback":None})
            primary.modes=["fail"]
            req=request()
            with pytest.raises(InferenceUnavailable):
                await app.router.generate(req)
            assert req.diagnostics[0]["http_status"]==500
            assert req.diagnostics[0]["policy"]=="fixed"
            assert not alternate.calls
            # Pinned route must not leak to a configured peer when unavailable.
            assert not app.router.delegation_allowed(InferenceRequest("chat",[]))
            await app.registry.remove("p")
            assert not app.router.ranked(req)
            with pytest.raises(InferenceUnavailable):
                await app.router.generate(req)
            assert not alternate.calls
            assert not app.store.rows("events",source="inference")
        finally:
            await app.close()
    asyncio.run(run())


def test_manual_text_route_inheritance_busy_and_strict_json(tmp_path):
    async def run():
        primary,alternate=Endpoint("qwen4-35b-a3b"),Endpoint("other")
        app,keys=await app_fixture(tmp_path,primary,alternate)
        try:
            app.store.put("operational","inference",{"auto":False,"routes":{"chat":keys["p"]}})
            primary.modes=["busy"]
            req=request("think",response_schema=SCHEMA)
            assert await app.router.generate(req)==({"answer":31},keys["p"])
            assert [r.get("http_status") for r in req.diagnostics]==[503,None]
            assert not alternate.calls and all(c["max_tokens"]==2048 for c in primary.calls)
            assert not app.router.ranked(request("vision",modality="image"))
            assert not app.router.ranked(request("embed"),capability="embed")
            primary.modes=["bad_schema","bad_schema"]
            req=InferenceRequest("extract",[{"role":"user","content":json.dumps({"question":"test","evidence":[]})}],
                                 response_schema=SCHEMA,packet=Packet(("evidence",)),diagnostics=[])
            with pytest.raises(InferenceUnavailable):
                await app.router.generate(req)
            assert len(req.diagnostics)==2
            assert req.diagnostics[0]["schema_rule"]=="type"
            assert req.diagnostics[0]["adjustment"]=="retry_strict_json_same_model"
            assert not alternate.calls
        finally:
            await app.close()
    asyncio.run(run())


def test_raw_id_collision_never_selects_either_endpoint(tmp_path):
    async def run():
        primary,alternate=Endpoint("same-id"),Endpoint("same-id")
        app,_=await app_fixture(tmp_path,primary,alternate)
        try:
            app.store.put("operational","inference",{"auto":False,"routes":{"chat":"same-id"}})
            with pytest.raises(InferenceUnavailable):
                await app.router.generate(request())
            assert not primary.calls and not alternate.calls
        finally:
            await app.close()
    asyncio.run(run())


def test_lamq_stream_publishes_real_delta_before_answer_and_keeps_validator(tmp_path):
    async def run():
        release=asyncio.Event()
        primary,alternate=Endpoint("qwen4-35b-a3b",release),Endpoint("other")
        app,keys=await app_fixture(tmp_path,primary,alternate)
        feed=attach(app.store.path)
        try:
            app.store.put("operational","inference",{"auto":False,"routes":{"chat":keys["p"]}})
            req=request(priority=0,response_schema=SCHEMA)
            job=asyncio.create_task(app.router.generate(req))
            await asyncio.wait_for(primary.reasoning_sent.wait(),2)
            assert not job.done()
            records,*_=feed.read(0)
            assert any(k=="reasoning_delta" and v["text"]=="provider-only thought" and
                       v["request_id"]==req.request_id for _,_,k,v in records)
            release.set()
            assert await asyncio.wait_for(job,2)==({"answer":31},keys["p"])
            assert primary.calls[0]["stream_options"]=={"include_usage":True}
            assert req.diagnostics[-1]["prompt_tokens"]==50
            assert req.diagnostics[-1]["reasoning_chars"]==21
            assert req.diagnostics[-1]["finish_reason"]=="stop"
            assert "provider-only thought" not in json.dumps(app.store.get("operational","inference_budget:chat"))
        finally:
            release.set()
            detach(app.store.path,feed)
            await app.close()
    asyncio.run(run())


def test_local_compatible_competing_dialogues_are_serialized(tmp_path):
    async def run():
        release=asyncio.Event()
        primary,alternate=Endpoint("qwen4-35b-a3b",release),Endpoint("other")
        app,keys=await app_fixture(tmp_path,primary,alternate)
        try:
            app.store.put("operational","inference",{"auto":False,"routes":{"chat":keys["p"]}})
            reservations=[request(priority=0),request(priority=0)]
            first=asyncio.create_task(app.router.generate(reservations[0]))
            await asyncio.wait_for(primary.entered.wait(),2)
            second=asyncio.create_task(app.router.generate(reservations[1]))
            await asyncio.sleep(.05)
            assert len(primary.calls)==1
            release.set()
            assert all(key==keys["p"] for _,key in await asyncio.gather(first,second))
            assert primary.maximum==1
            assert reservations[1].diagnostics[0]["endpoint_wait_ms"]+reservations[1].diagnostics[0]["queue_ms"]>=20
        finally:
            release.set()
            await app.close()
    asyncio.run(run())
