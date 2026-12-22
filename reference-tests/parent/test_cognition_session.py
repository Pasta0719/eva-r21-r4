import asyncio
import json

from eva.app import EVA
from eva.cognition import session
from eva.intelligence.prompt_budget import wire_estimate
from test_prompt_budget import attach, result, MODEL
from test_inquiry_phases import server


def assessment(action, **extra):
    if action=="recall":
        extra={"search_plan":{"terms":["before","after"],"scope":"documents","files":[]},**extra}
    return {"action":action,"goal":"保存値を照合する","hypothesis":"調整後の中央値が高い",
            "source":"","quote":"","question":"機材の調整前後の差は？",
            "missing":"荷重比較 before after","understanding":"暫定の理解を保持する","reason":"根拠を調べる",**extra}

async def app_for(path, handler):
    app=EVA(path/"eva.db",path/"lab")
    backend=attach(app,handler,maximum=6144)
    backend.generation_timeout=360
    app.resources.pressure=lambda *_:.1
    app.configure(initiative=False,semantic_memory=False,background_reasoning=False)
    return app,backend

async def import_file(app,tmp_path,name,contents):
    path=tmp_path/name
    path.write_text(contents,encoding="utf-8")
    await app.perception.import_file(path)
    await app.tick(wait=True)


def test_actual_controller_restarts_preserves_reading_and_uses_measured_result(tmp_path):
    async def go():
        plan_infers=0; reason_infers=0; requests=[]
        def handler(req):
            nonlocal plan_infers,reason_infers
            wire=json.loads(req.content)
            assert wire["model"]==MODEL
            assert wire["max_tokens"]+wire_estimate(wire["messages"])/2<=8192 # mock backend tokenization; calibrated tests use recorded counts
            assert req.extensions["timeout"]["read"]==240
            packet=json.loads(wire["messages"][-1]["content"])
            requests.append(packet)
            if packet["cognition_stage"]=="calculate":
                plan_infers+=1
                if plan_infers==1:
                    return result('{"steps":[',650,2048,"length")
                if plan_infers==2:
                    return server('{"steps":[bad')
                vals={v["ref"].split(".")[-1]:v["ref"] for v in packet["variables"]}
                return server({"steps":[{"op":"median","type":"num","args":[vals["after"]]},
                    {"op":"median","type":"num","args":[vals["before"]]},
                    {"op":"sub","type":"num","args":["@1","@2"]}]})
            if packet["session"]["focus"]=="loads.json":
                return server(assessment("wait",missing="条件の記録が無い",reason="追加の根拠が必要"))
            reason_infers+=1
            if reason_infers==1:
                return server(assessment("recall",source=packet["sources"][0]["id"],quote="loads.json"))
            if reason_infers==2:
                assert any(x["status"]=="records_retrieved_unassessed" for x in packet["recent_outcomes"])
                return server(assessment("calculate"))
            if reason_infers==3:
                assert any(x["status"]=="execution_plan_unavailable" for x in packet["recent_outcomes"])
                return server(assessment("calculate",missing="中央値の差だけを計算する"))
            if reason_infers==4:
                assert any(x.get("outputs")==[3] for x in packet["recent_outcomes"])
                return server(assessment("switch",understanding="中央値が3変化した。次は別件へ移る。"))
            return server(assessment("wait",missing="条件の記録が無い",reason="追加の根拠が必要"))
        app,backend=await app_for(tmp_path,handler)
        try:
            original=app.store.self_state()
            await import_file(app,tmp_path,"report.txt","荷重比較 before after の値は loads.json に保管した。")
            await import_file(app,tmp_path,"loads.json",json.dumps({"before":[2,4,6],"after":[3,7,10]}))
            app.configure(background_reasoning=True)
            for _ in range(3):
                await app.tick(wait=True)
            sid=session.rows(app.store)[0][0]
            before=app.store.get("operational",sid)
            assert before["stage"]=="calculate" and any(x["kind"]=="interpretation" for x in before["journal"])
        finally:
            await app.close()
            await backend.close()
        app,backend=await app_for(tmp_path,handler)
        try:
            app.configure(background_reasoning=True)
            for _ in range(16):
                await app.tick(wait=True)
            done=app.store.get("operational",sid)
            journal=done["journal"]
            assert done["state"]=="switched",journal
            assert {"technical_failure","format_failure","measured_result","interpretation","retrieval"} <= {x["kind"] for x in journal}
            assert any(x.get("purpose") is None and x["kind"]=="interpretation" and x["status"]=="provisional_grounded" for x in journal)
            measured=next(x for x in journal if x["kind"]=="measured_result")
            assert measured["outputs"]==[3] and measured["provenance"][0]["file"]=="loads.json"
            assert app.store.self_state()["identity"]==original["identity"]
            assert app.store.genome()==original["genome"]
            assert app.snapshot()["cognition_memories"]
            others=[r for key,r in session.rows(app.store) if key!=sid]
            assert others and others[0]["state"]=="waiting"
            prior=len(requests)
            for _ in range(12):
                await app.tick(wait=True)
            assert len(requests)==prior
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_worker_failure_is_feedback_not_measurement(tmp_path,monkeypatch):
    async def go():
        calls=[]
        async def worker(*args):
            calls.append(args)
            return [{"error":"synthetic_failure"}]
        monkeypatch.setattr(session,"evaluate_worker",worker)
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet["cognition_stage"]=="calculate":
                return server({"steps":[{"op":"median","type":"num","args":[next(v["ref"] for v in packet["variables"] if v["type"]=="nums")]}]})
            if packet["recent_outcomes"]:
                assert packet["recent_outcomes"][-1]["status"]=="analysis_failed_or_not_repeatable"
                return server(assessment("wait"))
            return server(assessment("calculate"))
        app,backend=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"numbers.json",'{"readings":[4,5,6]}')
            app.configure(background_reasoning=True)
            for _ in range(7):await app.tick(wait=True)
            r=session.rows(app.store)[0][1]
            assert len(calls)==2
            assert r["state"]=="waiting"
            assert any(j["kind"]=="execution_failure" for j in r["journal"])
            assert not any(j["kind"]=="measured_result" for j in r["journal"])
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_actual_independent_adoption_and_later_application(tmp_path):
    async def go():
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            stage=packet["cognition_stage"]
            if stage=="learn":
                return server({"dataset":packet["datasets"][0]["id"]})
            if stage=="calculate":
                ref=next(v["ref"] for v in packet["variables"] if v["ref"].endswith(".sample"))
                return server({"steps":[{"op":packet["skills"][-1]["id"],"type":"text","args":[ref]}]})
            recent=packet["recent_outcomes"]
            if any(x["kind"]=="measured_result" for x in recent):
                return server(assessment("finish"))
            if any(x["kind"]=="skill_result" for x in recent):
                return server(assessment("calculate",missing="台帳の新しい入力を新能力で照合する"))
            return server(assessment("learn",missing="施設名の余白と大文字を統一する能力が不足"))
        app,backend=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"registry.json",'{"sample":" Central Depot "}')
            spec={"dataset":"facility-check","context":"施設名の台帳照合","criterion":"余白と大文字を統一",
                  "input_type":"text","output_type":"text"}
            splits={"training":[[" Zebra ","zebra"],[" BRANCH ","branch"],[" Alley","alley"],[" EAST","east"]],
                    "holdout":[["\tOak  ","oak"],[" HALL ","hall"],[" Post","post"],[" LAGOON ","lagoon"]],
                    "replay":[[" New Plaza "]]}
            for split,examples in splits.items():
                await import_file(app,tmp_path,split+".json",json.dumps({"format":"eva-observed-examples/1",
                    "schema":spec,"split":split,"rows":examples}))
            identity=app.store.identity()
            prior=set(app.store.genome()["inherited_skill_ids"])
            app.configure(background_reasoning=True)
            for _ in range(5):await app.tick(wait=True)
            new=set(app.store.genome()["inherited_skill_ids"])-prior
            assert len(new)==1
            journal=next(r["journal"] for _,r in session.rows(app.store) if r["seed"]["label"]=="registry.json")
            learned=next(x for x in journal if x["kind"]=="skill_result")
            assert learned["evaluation"] and any(x["passed"] and x["repeatable"] for x in learned["evaluation"])
            saved = app.store.get("evolution_candidates", learned["parent_result_binding"]["candidate"])
            assert saved["ordinary_search"]["stages"][-1]["frontier"]
            measured=next(x for x in journal if x["kind"]=="measured_result")
            assert measured["outputs"]==["central depot"] and set(measured["skill_ids"])==new
            receipt = app.store.get("operational", "executed-skill-plan:" + measured["isolated_outcome_receipt"])
            assert set(receipt["aliases"].values()) == new
            assert app.store.identity()["id"]==identity["id"]
            assert app.store.identity()["principle"]==identity["principle"]
            assert app.store.identity()["current_genome"]!=identity["current_genome"]
            assert app.store.rows("knowledge_claims")==[]  # nothing provisional promoted
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_disposable_diagnostic_checks_model_context_and_writes_one_trace(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    import httpx
    import pynvml
    # The fixture model uses no GPU. Keep host VRAM demand from unrelated
    # processes outside this diagnostic test of session persistence.
    monkeypatch.setattr(pynvml, "nvmlDeviceGetCount", lambda: 0)
    spec=importlib.util.spec_from_file_location("diagnostic",Path(__file__).parents[1]/"EVA-COGNITION-DIAG.py")
    diag=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    calls=[]
    def handle(req):
        calls.append((req.method,req.url.path,req.url.host))
        assert req.url.host=="127.0.0.1"
        if req.url.path.endswith("/models"):
            return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
        body=json.loads(req.content)
        assert body["model"]==MODEL
        packet=json.loads(body["messages"][-1]["content"])
        assert packet["cognition_stage"]=="reason"
        value=assessment("wait")
        if body.get("stream"):
            return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{"content":json.dumps(value)},
                 "finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
        return server(value)
    # Real product DB path must never be opened or changed.
    appdb=tmp_path/"data"/"eva.db"
    appdb.parent.mkdir()
    appdb.write_bytes(b"production sentinel")
    output=tmp_path/"test-result.json"
    report=asyncio.run(diag.run(output,30,transport=httpx.MockTransport(handle),idle_grace=.1))
    assert json.loads(output.read_text(encoding="utf-8"))["sessions"]
    assert report["termination_reason"]=="quiescent_no_runnable_evidence" and report["provider_test"]=="mock_transport"
    assert report["production_data_accessed"] is False and report["measured_outputs"]==[]
    assert appdb.read_bytes()==b"production sentinel"
    assert not output.with_suffix(".tmp").exists()


def test_interrupted_request_and_blank_assessment_keep_understanding(tmp_path):
    async def go():
        calls=[]
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            calls.append(packet)
            if len(calls)==1:
                return server(assessment("recall",understanding="分析条件は資料に記録されている"))
            return server(assessment("wait",understanding="",hypothesis="",reason="独立資料がなく待つ"))
        app,backend=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"condition.txt","機材の調整前後の荷重比較と分析条件。")
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            key,r=session.rows(app.store)[0]
            session.save(app.store,r,inference_inflight="reason")
        finally:
            await app.close()
            await backend.close()
        app,backend=await app_for(tmp_path,handler)
        try:
            app.configure(background_reasoning=True)
            for _ in range(3):
                await app.tick(wait=True)
            row=app.store.get("operational",key)
            assert row["state"]=="waiting"
            assert row["reasoning"]["understanding"]=="分析条件は資料に記録されている"
            assert any(x.get("status")=="interrupted_inference" for x in row["journal"])
            assert calls[-1]["earlier_understanding"]["understanding"]==row["reasoning"]["understanding"]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_unseeded_gap_asks_locally_then_resumes_same_activity_after_restart(tmp_path):
    async def go():
        seen=[]
        def handle(req):
            wire=json.loads(req.content)
            packet=json.loads(wire["messages"][-1]["content"])
            assert packet["evaluation_examples_available"] is False
            seen.append(packet)
            if packet.get("human_reply"):
                assert packet["human_reply"]["status"]=="reported_not_verified"
                assert packet["human_reply"]["text"]=="交換前後で扉は同じ条件でした。"
                answer=assessment("wait",missing="校正証明が未取得",reason="扉の条件は回答に基づくが、校正を待つ")
            elif "ask" in packet["available_actions"]:
                answer=assessment("ask",missing="扉条件を追加で確認したい",
                                  human_message="交換前後で測定時の扉の条件は同じでしたか？")
            else:
                answer=assessment("wait")
            return server(answer)
        app,provider=await app_for(tmp_path,handle)
        notices=[]
        try:
            app.assistant_notice=notices.append
            await import_file(app,tmp_path,"sample.txt","機材の調整前後で荷重を測定した。扉の条件は報告書にない。")
            app.configure(initiative=True,background_reasoning=True)
            await app.tick(wait=True)
            sid,row=session.dialogue_threads(app.store)[0]
            assert len(notices)==1 and "/返答 " in notices[0]
            assert app.snapshot()["pending_human_questions"][0]["id"]==sid.split(":",1)[1]
            assert row["state"]=="waiting_for_human"
            identity=app.store.identity()
        finally:
            await app.close()
            await provider.close()
        app,provider=await app_for(tmp_path,handle)
        try:
            app.configure(initiative=True,background_reasoning=True)
            for _ in range(3):
                await app.tick(wait=True)
            assert len(seen)==1
            ident=sid.split(":",1)[1]
            assert "元の認知活動" in await app.chat("/返答 "+ident+" 交換前後で扉は同じ条件でした。")
            with __import__("pytest").raises(ValueError):
                await app.chat("/返答 "+ident+" 二度目の返信")
            await app.tick(wait=True)
            row=app.store.get("operational",sid)
            assert row["state"]=="waiting" and row["human_exchange"]["state"]=="answered"
            req,= [x for x in row["journal"] if x["kind"]=="human_notice"]
            reply,= [x for x in row["journal"] if x["kind"]=="human_reply"]
            assert req["event_id"]==reply["request_id"] and len(seen)==2
            assert not app.store.rows("knowledge_claims") and app.store.identity()==identity
        finally:
            await app.close()
            await provider.close()
    asyncio.run(go())


def test_repeated_failed_method_does_not_end_goal_or_reexecute(tmp_path):
    async def go():
        plans=[]; reasons=0
        def handle(req):
            nonlocal reasons
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet["cognition_stage"]=="calculate":
                plans.append(packet)
                return server({"steps":[{"op":"bad","type":"num","args":["missing"]}]})
            reasons+=1
            if reasons<=2:
                return server(assessment("calculate"))
            assert any(x["status"]=="repeated_intent" for x in packet["recent_outcomes"])
            return server(assessment("wait",reason="別資料の校正値が必要"))
        app,provider=await app_for(tmp_path,handle)
        try:
            await import_file(app,tmp_path,"input.json",'{"before":[1,2],"after":[3,4]}')
            app.configure(background_reasoning=True)
            for _ in range(6):
                await app.tick(wait=True)
            row=session.rows(app.store)[0][1]
            assert row["state"]=="waiting" and row["reasoning"]["goal"] and len(plans)==1
            assert [x["kind"] for x in row["journal"]].count("method_failure")==1
        finally:
            await app.close()
            await provider.close()
    asyncio.run(go())


def test_windows_diagnostic_collects_real_operator_reply_without_examples(tmp_path):
    import importlib.util
    import httpx
    from pathlib import Path
    spec=importlib.util.spec_from_file_location("diag_session",Path(__file__).parents[1]/"EVA-COGNITION-DIAG.py")
    diag=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    asked=False
    def handle(req):
        nonlocal asked
        if req.url.path.endswith("/models"):
            return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
        data=json.loads(req.content)
        packet=json.loads(data["messages"][-1]["content"])
        assert not packet["evaluation_examples_available"]
        assert "learn" not in packet["available_actions"]
        if not asked:
            assert "ask" in packet["available_actions"]
            asked=True
            value=assessment("ask",human_message="測定条件の正式な記録を確認できますか？",
                             evaluation_plan="独立した測定記録があれば再現性を評価する。")
        else:
            value=assessment("wait",reason="追加記録待ち")
        if data.get("stream"):
            return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{"content":json.dumps(value)},
                "finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
        return server(value)
    async def answer(q,seconds):
        assert "正式" in q and seconds>0
        return "現在は正式な記録を持っていません。"
    report=asyncio.run(diag.run(tmp_path/"trace.json",30,transport=httpx.MockTransport(handle),interact=answer,idle_grace=.1))
    assert report["initiative_enabled"] and not report["preseeded_learning_examples"]
    assert report["observed_paths"]["self_started_questions"]==1
    assert report["observed_paths"]["linked_human_replies"]==1
    assert report["observed_paths"]["assessments_after_reply"]==1
    assert report["observed_paths"]["independent_method_trials"]==0
    assert any(x.get("evaluation_plan") for s in report["sessions"] for x in s["journal"])


def test_related_question_creates_separate_activity_and_keeps_parent_goal(tmp_path):
    async def go():
        def handle(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet["session"]["origin"]=="cognition_branch":
                return server(assessment("wait",reason="基準の別資料が必要"))
            if packet["earlier_understanding"]:
                return server(assessment("branch",question="基準器の交換履歴はどう保存されたか？",
                                         source=packet["sources"][0]["id"],quote="基準器の交換履歴"))
            return server(assessment("recall",goal="荷重の差を明らかにする",question="荷重の差はどれくらいか？"))
        app,provider=await app_for(tmp_path,handle)
        try:
            await import_file(app,tmp_path,"records.txt","荷重を記録した。基準器の交換履歴は別にある。")
            app.configure(background_reasoning=True)
            for _ in range(6):
                await app.tick(wait=True)
            rows=[r for _,r in session.rows(app.store)]
            original=next(r for r in rows if r["seed"]["table"]=="observed_documents")
            branch=next(r for r in rows if r["seed"]["table"]=="cognition_branch")
            assert branch["parent_id"]==original["id"] and branch["state"]=="waiting"
            assert original["state"]=="waiting" and original["reason"]=="related_activity_started"
            assert original["reasoning"]["goal"]=="荷重の差を明らかにする"
            assert any(x["kind"]=="related_result" and x["child_id"]==branch["id"] for x in original["journal"])
        finally:
            await app.close()
            await provider.close()
    asyncio.run(go())
