import asyncio
from pathlib import Path

from eva.app import EVA
from eva.cognition.context import acquire
from eva.kernel import CognitiveEvent


def test_local_workflow_does_not_delegate_and_ignores_prior_plural_focus(tmp_path,monkeypatch):
    import eva.app
    root=Path(eva.app.__file__).parent
    async def run():
        eva=EVA(tmp_path/"state.db",tmp_path/"lab")
        try:
            docs=[await eva.perception.import_file(root / name) for name in
                  ("conversation.py","app.py","intelligence/router.py")]
            await eva._process_events()
            eva.configure(delegate_inference=True,allow_remote_chat=True)
            eva.store.put("operational","document_conversation",
                          {"active":docs,"visits":[{"ids":docs,"query":"観測の話"}]})
            seen=[]
            monkeypatch.setattr(eva.router,"ranked",lambda req,**kw:[1])
            async def invalid(req):
                seen.append(req)
                assert req.local_only
                return {"summary":"自律活動は止まります。", "citations":["R999"]},"fixture"
            monkeypatch.setattr(eva.router,"generate",invalid)
            def unavailable(*args,**kwargs):
                raise AssertionError("private retrieval delegated")
            monkeypatch.setattr(eva.hub,"offer",unavailable)
            q="こちらが話しかけて回答を待っている間、君自身の作業は止まるの、それとも並行で進むの？"
            reply=await eva.chat(q,turn_id="shared-route")
            assert seen and "活動全体を止めるものではありません" in reply
            assert "推論に対して" in reply
            trace=eva.store.get("dialogue_traces","shared-route")["phases"]
            assert "behavior" in trace["retrieval"]["context_providers"]
            assert trace["reasoning"]["model_fallback_reason"]=="unbound_or_incomplete_citations"
            assert "どちらですか" not in reply
            assert "shared-route" not in str(eva.hub._changes(0))
        finally:
            await eva.close()
    asyncio.run(run())


def test_autonomous_context_acquires_same_observations_without_invoking_model(tmp_path):
    import eva.app
    root=Path(eva.app.__file__).parent
    async def run():
        app=EVA(tmp_path/"state.db",tmp_path/"lab")
        try:
            for name in ("conversation.py","app.py","intelligence/router.py"):
                await app.perception.import_file(root/name)
            await app._process_events()
            q="あなたが返事を作っている途中、自律活動も進むの？"
            one=acquire(app,q)
            private=CognitiveEvent("fixture","observation",{"text":q},provenance={"private":True}).record()
            two=acquire(app,q,mode="activity",event=private)
            a={r["record_id"] for r in one.rows if r["provider"]=="behavior"}
            b={r["record_id"] for r in two.rows if r["provider"]=="behavior"}
            assert a==b and len(a)>=2
            public=CognitiveEvent("fixture","observation",{"text":q},provenance={}).record()
            assert not set(r["provider"] for r in
                           acquire(app,q,mode="activity",event=public).rows)&{"behavior","document","code"}
        finally:
            await app.close()
    asyncio.run(run())
