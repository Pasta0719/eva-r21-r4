"""Existing local databases; no extra input after reopen. Mock model, real SQLite and scheduler."""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from eva.app import EVA
from eva.cognition import resumption
from eva.gui.observation import sample
from eva.kernel import CognitiveEvent, digest
from eva.cognition.observation_review import _source


def mock_lamq(topic, unit, calls):
    model="qwen4-35b-a3b"
    def reply(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200,json={"data":[{"id":model,"context_length":8192}]})
        body=json.loads(req.content)
        assert body["model"]==model
        packet=json.loads(body["messages"][-1]["content"])
        calls.append(packet)
        if "old_or_new" in packet:
            sources=packet["old_or_new"]
            left=next(r for r in sources if not r["new"])
            right=next(r for r in sources if r["new"])
            answer={"method":"compare","left":left["id"],"right":right["id"],"term":topic,
                     "expect":"equal","reason":"保存された二つの測定値を比較します。",
                     "revision":f"{topic}の値は条件が同じでも一致しない可能性があります。",
                     "next_question":f"{topic}は器具を校正する前後で変わりますか？"}
        elif "datasets" in packet:
            answer={"gap":"information","dataset":"","reason":"別の記録が必要です。","task":""}
        else:
            answer={"o":"A"}
        serialized=json.dumps(answer,ensure_ascii=False)
        if body["stream"]:
            return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{
                "content":serialized},"finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
        return httpx.Response(200,json={"choices":[{"message":{"content":serialized},"finish_reason":"stop"}]})
    def forbidden(req):
        assert req.method!="POST","pinned model must not fall back"
        return httpx.Response(404)
    return {"pinned":httpx.MockTransport(reply),
            **{k:httpx.MockTransport(forbidden) for k in ("local-ollama","local-llama")}}


async def import_doc(app, path, text):
    path.write_text(text,encoding="utf8")
    await app.perception.import_file(path)
    await app._process_events()


def saved_review(app,key,topic):
    [ref,*_]=_source(app.store,app.store.get("observed_documents",key))
    art,reason=app.observation_review._validated({"o":"A","q":["A",f"{topic}の測定値は同条件で一致しますか？"],
                                "h":["A",f"{topic}は同条件なら測定値が一致するかもしれません。"]},{"A":ref})
    assert not reason and art["artifacts"]["question"]["status"]=="provisional"
    doc=app.store.get("observed_documents",key)
    return {"id":digest(["observation-review-v2",ref["sha256"],doc["ext"]]),"schema":2,
            "document_id":key,"sha256":ref["sha256"],"state":"reviewed",
            "private":True,"at":"2026-01-01T00:00:00+00:00",**art}


@pytest.mark.parametrize("topic,unit,a,b", [("毛細管液面上昇","mm",6,11),("風洞流速測定","m",19,4),
                                         ("陶板の熱流束","W",32,32)])
def test_saved_review_and_old_distinct_source_resume_without_new_user_input(tmp_path,topic,unit,a,b):
    async def go():
        calls=[]
        db,lab=tmp_path/"eva.db",tmp_path/"lab"
        tx=mock_lamq(topic,unit,calls)
        older=EVA(db,lab,transports=tx, _legacy_regression=True)
        try:
            older.configure(background_reasoning=True,semantic_memory=False,initiative=False)
            older.registry.configure("compatible","http://127.0.0.1:8000/v1",key="pinned",schema_format="prompt")
            await older.registry.refresh()
            local=next(k for k,r in older.store.rows("model_registry") if r["model_id"]=="qwen4-35b-a3b")
            older.store.put("operational","inference",{"routes":{"think":local},"auto":False})
            material=lambda n:f"{topic}の測定試験では室温と観察時刻を固定し、{topic} {n} {unit} を記録した。"
            # Equal result must still have independent source bytes.
            await import_doc(older,tmp_path/"older.txt",material(b)+"計器は二番を使用した。")
            for i in range(38 if unit=="mm" else 0):
                await import_doc(older,tmp_path/f"unrelated-{i}.txt",f"渡り鳥の巣は沖の岩場の上にある。北側の地点 {i}。")
            await import_doc(older,tmp_path/"current.txt",material(a))
            current=next(key for key,r in older.store.rows("observed_documents",100) if r["filename"]=="current.txt")
            review=saved_review(older,current,topic)
            # Crash window/legacy state: review committed, next ledger empty.
            older.store.put("observation_reviews",review["id"],review)
            assert not older.store.rows("inquiry_threads")
            before=(older.store.identity(),older.store.genome(),older.store.rows("skills"))
        finally:
            await older.close()
        app=EVA(db,lab,transports=tx, _legacy_regression=True)
        try:
            await app.tick(wait=True)
            [(_, waiting_model)]=app.store.rows("inquiry_threads")
            assert waiting_model["state"]=="waiting_model" and not calls
            await app.registry.refresh()  # same discovery action as production start
            for _ in range(8):
                await app.tick(wait=True)
            [(_,thread)]=app.store.rows("inquiry_threads")
            assert app.store.get("observation_reviews",review["id"])["inquiry_id"]==thread["id"]
            [trial]=thread["history"]
            assert trial["result"]["left_value"]==str(a) and trial["result"]["right_value"]==str(b)
            assert trial["result"]["consistent"]==(a==b)
            assert trial["hypothesis_updated"]==(a!=b)
            assert {r["file"] for r in trial["evidence"]}=={"current.txt","older.txt"}
            checks=[packet for packet in calls if "old_or_new" in packet]
            assert len(checks)==1
            assert "related_experience" in checks[0]
            assert thread["id"] in str(sample(app))
            assert app.store.rows("operational",kind="grounded_activity_result")
            assert (app.store.identity(),app.store.genome(),app.store.rows("skills"))==before
        finally:
            await app.close()
        reopened=EVA(db,lab,transports=tx, _legacy_regression=True)
        try:
            for _ in range(4):
                await reopened.tick(wait=True)
            assert len([p for p in calls if "old_or_new" in p])==1
            assert reopened.store.get("inquiry_threads",thread["id"])["history"]==[trial]
        finally:
            await reopened.close()
    asyncio.run(go())


def test_no_related_evidence_remains_waiting_without_repeated_inference(tmp_path):
    async def go():
        calls=[]
        app=EVA(tmp_path/"eva.db",tmp_path/"lab",transports=mock_lamq("和布の張力","N",calls), _legacy_regression=True)
        try:
            await import_doc(app,tmp_path/"cloth.txt","和布の張力の試験では、和布の張力 9 N を記録した。")
            key,doc=app.store.rows("observed_documents",1)[0]
            review=saved_review(app,key,"和布の張力")
            app.store.put("observation_reviews",review["id"],review)
            app.configure(background_reasoning=True,semantic_memory=False,initiative=False)
            app.experience_learning.next=lambda **_:None  # isolate the no-independent-source branch
            for _ in range(8):
                await app.tick(wait=True)
            [(tid,thread)]=app.store.rows("inquiry_threads")
            assert thread["state"]=="awaiting_evidence"
            state=app.store.get("operational","activity_dispatch")
            assert state["decision"]=="waiting_for_independent_evidence"
            assert state["inquiry_waits"][0]["id"]==tid
            for _ in range(8):
                await app.tick(wait=True)
            assert app.store.get("operational","activity_dispatch")==state and not calls
            assert not app.store.rows("operational",kind="grounded_activity_result")
        finally:
            await app.close()
    asyncio.run(go())


def test_public_resumption_uses_only_exact_public_phrase_and_existing_permission(tmp_path):
    async def go():
        sent=[]
        def mock_web(request):
            sent.append(str(request.url))
            return httpx.Response(200,json={"query":{"pages":[]},"message":{"items":[]}},
                                  headers={"Content-Type":"application/json"})
        app=EVA(tmp_path/"eva.db",tmp_path/"lab",research_transport=httpx.MockTransport(mock_web), _legacy_regression=True)
        try:
            app.configure(background_reasoning=True,semantic_memory=False,initiative=False)
            query="木製橋梁の耐用年数をどう評価するか？"
            exact="木製橋梁の耐用年数は設置場所によると記録されている。"
            sid=digest(["https://ja.wikipedia.org/wiki/example",exact])
            claim=app.workspace.knowledge.claim("木製橋梁","耐用年数","設置場所による",
                    evidence=exact,kind="fact",confidence=.6,provenance={"source_id":sid},compare=False)
            app.store.put("research_sources",sid,{"provider":"Wikipedia","question":query,"claim_ids":[claim],
                "url":"https://ja.wikipedia.org/wiki/example","body":exact,"query":"木製橋梁 設置場所"})
            def emit(private):
                key=app.store.emit(CognitiveEvent("research","research_followup",{"text":query,"question":query,"claim_ids":[claim]},
                    related_memory_ids=[sid],provenance={"private":private}))
                e=app.store.get("events",key)
                app.store.put("events",key,{**e,"status":"processed"})
                st=app.store.get("operational","workspace")
                app.store.put("operational","workspace",{**st,"unresolved_questions":[{"event_id":key,"question":query}]})
            emit(True)
            app.store.put("permissions","web",{"enabled":True})
            assert not resumption.recover_public(app)
            app.store.put("permissions","web",{"enabled":False})
            emit(False)
            assert not resumption.recover_public(app) and not sent
            app.store.put("permissions","web",{"enabled":True})
            # No local model installed in this fixture: do not turn an eligible
            # public witness into an outbound request without a choice.
            assert resumption.recover_public(app,preview=True)["public_excerpt"]=="木製橋梁 耐用年数"
            await app.tick(wait=True)
            assert not sent
            assert resumption.recover_public(app)
            for _ in range(6):
                await app.tick(wait=True)
            assert len(sent)==2 and "木製橋梁 耐用年数"==app.store.get("operational","research")["topic"]
            [(_,record)]=app.store.rows("history",kind="research")
            assert record["gain"]==0 and record["sources"]==[]  # empty retrieval is not learning
            due=(datetime.now(timezone.utc)-timedelta(days=1)).isoformat()
            app.store.put("operational","research",{"last_request":due})
            await app.tick(wait=True)
            assert len(sent)==2
        finally:
            await app.close()
    asyncio.run(go())
