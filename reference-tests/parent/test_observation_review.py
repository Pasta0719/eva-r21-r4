"""Application scheduler -> read-only source review -> real route -> simulated HTTP."""
import asyncio
import json

import httpx

from eva.app import EVA
from eva.kernel import CognitiveEvent


def test_saved_observations_become_novel_private_activity_and_are_not_repeated(tmp_path):
    async def run():
        files = {
            "monitor.txt":"冷却槽の水位警報は青い標識の位置で確認します。",
            "protocol.txt":"冷却槽の水位警報は青い標識の位置で確認します。低い水位では警報が続きます。",
            "birds.md":"海鳥の群れが浜辺を通って北へ渡ります。",
            "flower.txt":"青い花びらが夏の夜に開きます。",
        }
        seen = []
        remote_calls = []
        def simulated(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200,json={"data":[{"id":"review-fixture","context_length":8192}]})
            assert request.url.path=="/v1/chat/completions"
            payload=json.loads(request.content)
            packet=json.loads(payload["messages"][-1]["content"])
            rows=packet["evidence"]
            raw=rows[0]["text"]
            assert "出版" not in str(payload)
            assert "代替推論" not in str(payload)
            seen.append(rows)
            paired=next((x for x in rows if x["id"].startswith("C") and "冷却槽の水位警報" in x["text"]),None)
            if "冷却槽の水位警報" in raw:
                report={"o":"A","q":["A","水位警報が続く時間は冷却槽のどの条件に依存しますか？"],
                        "h":["A","標識の位置が下がると警報が長く続くかもしれません。"]}
                if paired:
                    report["r"]=["A",paired["id"],"二つの資料が冷却槽の水位警報と青い標識を結び付けています。"]
                    report["t"]=["A",paired["id"],"青い標識の位置"]
            else:
                report={"o":"A"}
            if payload["stream"]:
                return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{
                    "content":json.dumps(report,ensure_ascii=False)},"finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
            return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(report,ensure_ascii=False)},
                                 "finish_reason":"stop"}]})
        def inert(request):
            return httpx.Response(404)
        def remote(request):
            if request.method=="POST":
                remote_calls.append(request.url.path)
            return httpx.Response(200,json={"data":[{"id":"remote-fixture","context_length":8192}]})
        transport={key:httpx.MockTransport(handler) for key,handler in {
            "local-ollama":inert,"local-llama":inert,"local-review":simulated,"remote-review":remote}.items()}
        db=tmp_path/"eva.db"
        scratch=tmp_path/"lab"
        app=EVA(db,scratch,transports=transport, _legacy_regression=True)
        try:
            app.configure(background_reasoning=False,semantic_memory=False,initiative=False)
            for filename,body in files.items():
                path=tmp_path/filename
                path.write_text(body,encoding="utf-8")
                await app.perception.import_file(path)
            await app._process_events()
            assert len(app.store.rows("observed_documents",status="complete")) == 4
            assert not app.store.rows("observation_reviews")
            identity=app.store.self_state()["identity"]
            genome=app.store.genome()
            skills=app.store.rows("skills")
        finally:
            await app.close()
        app=EVA(db,scratch,transports=transport, _legacy_regression=True)
        try:
            app.configure(background_reasoning=True,semantic_memory=False,initiative=False)
            app.registry.configure("compatible","http://127.0.0.1:8000/v1",key="local-review",schema_format="prompt")
            app.registry.configure("compatible","https://example.test/v1",key="remote-review",allow_remote=True)
            await app.registry.refresh()
            local=next(key for key,row in app.store.rows("model_registry") if row["model_id"]=="review-fixture")
            app.store.put("operational","inference",{"routes":{"think":local},"auto":False})
            app.inquiry_threads.iter_ready=lambda **_: iter(())  # The independent threaded follow-up has its own fixture.
            app.evolution.next_task=lambda **_: None  # Do not conflate regular lab adoption with observation.
            app.store.put("goals","irrelevant",{"description":"出版業界の販路を追う","status":"active"})
            noise=CognitiveEvent("inference","knowledge",{"text":"think の代替推論が成功: fixture"},
                                 provenance={"fallback_from":["not_available"],"backend":"fixture"})
            no_id=app.store.emit(noise)
            for _ in range(4):
                await app.tick(wait=True)
            rows=[row for _,row in app.store.rows("observation_reviews")]
            assert len(seen)==len(rows)==4 and all(row["state"]=="reviewed" for row in rows),rows
            assert sum(bool(row["check"] and row["check"]["matched"]) for row in rows)==1
            assert any(row["artifacts"]["test"].get("reason")=="no_new_evidence" for row in rows)
            assert any(row["previous_questions_rechecked"] for row in rows)
            assert sum(len(env)>1 for env in seen)==2
            assert app.store.get("events",no_id)["reason"]=="operational_notice"
            assert not any(no_id in row.get("triggering_event_ids",[]) for _,row in app.store.rows("thoughts"))
            assert not remote_calls
            assert "冷却槽" not in str(app.hub._changes(0))
            assert app.store.self_state()["identity"]==identity and app.store.genome()==genome
            assert app.store.rows("skills")==skills

            duplicate=tmp_path/"identical.txt"
            duplicate.write_text(files["protocol.txt"],encoding="utf-8")
            await app.perception.import_file(duplicate)
            await app._process_events()
            await app.tick(wait=True)
            assert len(app.store.rows("observation_reviews"))==4
            assert len(seen)==4
        finally:
            await app.close()
    asyncio.run(run())


def test_cited_span_resolves_programmatically_and_proposals_stay_separate(tmp_path):
    from eva.cognition.observation_review import _source
    from eva.cognition.proposal_checks import linked_text
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab", _legacy_regression=True)
        try:
            texts={"one.txt":"\n水門を閉じます。\n警報が鳴ります。\n",
                   "two.txt":"水路の入口は自動で遮断します。"}
            keys=[]
            for name,text in texts.items():
                path=tmp_path/name; path.write_text(text,encoding="utf8")
                keys.append(await app.perception.import_file(path))
            await app._process_events()
            data={label:_source(app.store,app.store.get("observed_documents",id_))[0]
                  for label,id_ in zip(("A","C1"),keys)}
            # Earlier substring/lexical gates rejected model output if its
            # copied quote differed by formatting or its paraphrase shared no words.
            summary="流入を止めます。"
            assert not linked_text(summary, [data["A"]["text"]])
            assert "水門を閉じます" in data["A"]["text"]
            # Punctuation-normalized, model-copied text trips the old exact
            # quote check. Compact IDs avoid that failure without loosening it.
            assert "水門を閉じます!" not in data["A"]["text"]
            relation="流入遮断と防災設備を比べます。"
            assert not linked_text(relation,[data["A"]["text"]])
            result,reason=app.observation_review._validated({
                "o":"A","r":["A","C1",relation],"q":["A","なぜ警報が鳴りますか？"],
                "h":["A",summary],"t":["A","C1","水門を閉じます"]},data)
            assert reason is None
            aa=result["artifacts"]
            assert aa["observation"]["text"] == data["A"]["text"]
            assert aa["observation"]["refs"][0]["line"]==1
            assert aa["observation"]["refs"][0]["end_line"]==3
            assert aa["relation"]["status"]=="provisional" and aa["relation"]["support"]=="none"
            assert aa["hypothesis"]["status"]=="provisional" and aa["hypothesis"]["support"]=="none"
            assert aa["test"]["status"]=="accepted" and aa["test"]["matched"] is False
            bad,reason=app.observation_review._validated({
                    "o":"A","r":["A","C9",relation],"q":17,"h":["A",summary],
                    "t":["A","C1","黄色い箱"]},data)
            assert reason is None
            assert bad["artifacts"]["observation"]["status"]=="accepted"
            assert bad["artifacts"]["hypothesis"]["status"]=="provisional"
            assert bad["artifacts"]["relation"]["reason"]=="unresolved_support_id"
            assert bad["artifacts"]["question"]["reason"]=="invalid_artifact_shape"
            assert bad["artifacts"]["test"]["reason"]=="phrase_not_in_anchor"
            # Existing provenance cannot be satisfied by merely matching text
            # passed into the validator if the persisted source was changed.
            corrupt={**data,"A":{**data["A"],"text":"黄色い箱を運びます。"}}
            rejected,reason=app.observation_review._validated({"o":"A"},corrupt)
            assert reason=="no_admitted_artifact"
            assert rejected["artifacts"]["observation"]["reason"]=="invalid_observation_id"
        finally:
            await app.close()
    asyncio.run(run())


def test_idle_does_not_reinject_unrelated_goal_or_repeat_absent_new_evidence(tmp_path):
    from eva.cognition import center
    app=EVA(tmp_path/"eva.db",tmp_path/"lab", _legacy_regression=True)
    try:
        app.store.put("goals","irrelevant",{"description":"出版業界の販路を追う","status":"active"})
        for _ in range(83):
            app.store.episode("observation","冷却槽の水位を写真で確かめます。",{"private":True})
        first=center.next_turn(app)
        assert "出版" not in first["seed"]["experience"]
        center._finish(app.store,first,"hold")
        # Page through legacy duplicates without triggering another inference.
        for _ in range(85):
            assert center.next_turn(app) is None
        assert not app.store.rows("events")
    finally:
        asyncio.run(app.close())
