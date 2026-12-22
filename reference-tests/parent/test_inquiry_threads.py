"""Real app scheduler, mocked HTTP; no actual local model or user state."""
import asyncio
import json
import httpx

from eva.app import EVA
from eva.cognition.inquiry_threads import InquiryThreads


def test_new_documents_can_continue_and_revise_a_provisional_inquiry(tmp_path):
    async def run():
        calls=[]
        model="qwen4-35b-a3b"
        expectation="光量測定の照度は比較条件が同じなら一致するかもしれません。"
        revision="光量測定の照度は比較条件の記述が同じでも一致しないかもしれません。"
        def simulate(request):
            if request.url.path.endswith("/models"):
                return httpx.Response(200,json={"data":[{"id":model,"context_length":8192}]})
            body=json.loads(request.content)
            assert request.url.path=="/v1/chat/completions" and body["model"]==model
            packet=json.loads(body["messages"][-1]["content"])
            calls.append(packet)
            if "rejected" in packet:
                assert packet["rejected"]=={"o":"invalid_observation_id"}
                ans={"o":"A","q":["A","既存の問いを上書きしてはいけません。"]}
            elif "old_or_new" in packet:
                left=next(r["id"] for r in packet["old_or_new"] if "10 lx" in r["text"])
                right=next(r["id"] for r in packet["old_or_new"] if r["new"] and "16 lx" in r["text"])
                ans={"method":"compare","left":left,"right":right,"term":"光量測定",
                     "expect":"equal","reason":"光量測定の照度を照合します。","revision":revision}
            else:
                ans={"o":"A"}
                if "10 lx" in packet["evidence"][0]["text"]:
                    ans.update(o="UNKNOWN",q=["A","光量測定の照度は比較条件が同じなら一致しますか？"],
                               h=["A",expectation],r=["A","MISSING","根拠なしの断定です。"])
            wire=json.dumps(ans,ensure_ascii=False)
            if body["stream"]:
                return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{
                    "content":wire},"finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
            return httpx.Response(200,json={"choices":[{"message":{"content":wire},"finish_reason":"stop"}]})
        def forbidden(request):
            assert request.method != "POST", "pinned request may not use an alternate model"
            return httpx.Response(404)
        transports={k:httpx.MockTransport(forbidden) for k in ("local-ollama","local-llama")}
        transports["pinned"]=httpx.MockTransport(simulate)
        db,lab=tmp_path/"eva.db",tmp_path/"lab"
        app=EVA(db,lab,transports=transports, _legacy_regression=True)
        async def import_doc(name,content):
            p=tmp_path/name
            p.write_text(content,encoding="utf8")
            await app.perception.import_file(p)
            await app._process_events()
        async def ticks():
            for _ in range(7):
                await app.tick(wait=True)
        try:
            app.configure(background_reasoning=True,semantic_memory=False,initiative=False)
            app.evolution.next_task=lambda **_: None
            app.registry.configure("compatible","http://127.0.0.1:8000/v1",key="pinned",schema_format="prompt")
            await app.registry.refresh()
            local=next(k for k,r in app.store.rows("model_registry") if r["model_id"]==model)
            app.store.put("operational","inference",{"routes":{"think":local},"auto":False})
            before=(app.store.self_state()["identity"],app.store.genome(),app.store.rows("skills"))
            source="光量測定では比較条件を固定し、照度を 10 lx と記録した。"
            await import_doc("light-a.txt",source)
            await ticks()
            [(key,thread)]=app.store.rows("inquiry_threads")
            assert thread["state"]=="awaiting_evidence" and thread["hypothesis"]==expectation
            [(_,review)]=app.store.rows("observation_reviews")
            assert review["artifacts"]["relation"]["reason"]=="unresolved_support_id"
            assert review["artifacts"]["observation"]["status"]=="accepted"
            assert review["repair"]["accepted_keys"]==["o"] and review["artifacts"]["question"]["text"]==thread["question"]
            assert sum("rejected" in p for p in calls)==1
            await import_doc("identical.txt",source)
            await import_doc("bird.txt","渡り鳥の群れは北へ飛んだ。")
            await ticks()
            assert not any("old_or_new" in p for p in calls)
            await import_doc("light-b.txt","光量測定では比較条件を固定し、照度を 16 lx と記録した。")
            await ticks()
            thread=app.store.get("inquiry_threads",key)
            assert thread["state"]=="reviewed",thread
            assert thread["hypothesis"]==revision,thread
            [trial]=thread["history"]
            assert trial["previous_hypothesis"]==expectation and trial["hypothesis_updated"]
            assert trial["status"]=="provisional" and trial["result"]["consistent"] is False
            assert {e["file"] for e in trial["evidence"]}=={"light-a.txt","light-b.txt"}
            snap=app.snapshot()
            assert key in str(snap["inquiry_threads"]) and key in str(snap["thoughts"])
            assert key not in str(app.hub._changes(0))
            assert sum("old_or_new" in p for p in calls)==1
            await ticks()
            assert sum("old_or_new" in p for p in calls)==1
            assert before==(app.store.self_state()["identity"],app.store.genome(),app.store.rows("skills"))
        finally:
            await app.close()
        reloaded=EVA(db,lab,transports=transports, _legacy_regression=True)
        try:
            assert reloaded.store.get("inquiry_threads",key)["history"]==[trial]
        finally:
            await reloaded.close()
    asyncio.run(run())


def test_mismatched_units_or_duplicate_anchors_are_not_measured():
    plan={"method":"compare","term":"light","left":"S1","right":"S2","expect":"equal"}
    sources={"S1":{"sha256":"a","text":"light 10 lx"},"S2":{"sha256":"b","text":"light 9 K"}}
    assert InquiryThreads.check(plan,sources)["reason"]=="ambiguous_or_incompatible_units"
    sources["S2"]["text"]="light 10 lx then 9 lx"
    assert InquiryThreads.check(plan,sources)["status"]=="not_run"
    sources["S2"]={"sha256":"a","text":"light 10 lx"}
    assert InquiryThreads.check(plan,sources)["reason"]=="invalid_target_or_anchor"
