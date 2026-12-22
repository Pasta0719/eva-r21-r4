"""Real EVA scheduler, SQLite and isolated DSL; LAMQ transport simulated."""
import asyncio
import json

from eva.cognition import resolution
from eva.gui.observation import sample
from eva.intelligence.prompt_budget import wire_estimate
from test_inquiry_resolution import answer, decisions, fixture, register, source, ticks, split_fixture
from test_prompt_budget import attach, result

ASK="架台の加振試験を同じ固定条件で比較し、補正後に許容振幅を超えたか確認できますか？"
GAP="加振試験の固定条件と rig_limit rig_measured の測定記録"


async def setup(path, choose):
    app,new,_=await fixture(path,"budget",choose)
    sent=[]
    split=split_fixture()
    def handler(req):
        body=json.loads(req.content)
        packet=json.loads(body["messages"][-1]["content"])
        assert body["model"]=="qwen4-35b-a3b" and body["max_tokens"]==2048
        assert wire_estimate(body["messages"])<=6144
        def record(p):
            sent.append(p)
            return choose(p)
        return result(json.dumps(split(packet,record),ensure_ascii=False),900,240)
    backend=attach(app,handler)
    app.resources.pressure=lambda *_:.1
    app.inquiry_threads._fresh=lambda *_:[]
    return app,sent,backend


def proposal(packet):
    if not packet["previous_execution"]:
        return answer("review","information",review_refs=["S1"],missing=GAP)
    vars={r["ref"].rsplit(".",1)[-1]:r["ref"] for r in packet["variables"]}
    assert set(vars)>={"rig_limit","rig_measured"}, packet
    expression={"op":"lt","type":"bool","args":[{"op":"evidence","type":"num","ref":vars[k]}
                for k in ("rig_limit","rig_measured")]}
    return answer("compute","knowledge",expression=json.dumps(expression),prediction="true")


async def saved_case(app,p):
    origin=await source(app,p/"origin.txt","架台の加振試験の固定条件。"+"固定治具を交換せず、温度24℃で測定を行った。"*17)
    register(app,origin,ASK)
    saved={}
    for label,body in [
        ("work.json",json.dumps({"condition":"架台の加振試験の固定条件、温度24℃",
                              "rig_limit":5.25,"rig_measured":6.75},ensure_ascii=False)),
        ("conditions.txt","架台の加振試験の固定条件。"+"補正の前後で計器を変更せず、室温24℃。"*16),
        ("repeats.txt","架台の加振試験の固定条件。"+"3回ずつ繰り返し、別の日の結果とは区別した。"*17),
        ("record.txt","架台の加振試験の固定条件。"+"記録用紙は実施順を保ったまま保存した。"*16),
    ]:
        ref=await source(app,p/label,body)
        saved[label]=ref
    app.configure(background_reasoning=True)
    await ticks(app,1)
    row,=decisions(app)
    assert row["state"]=="continuing",row
    assert row["result"]["search"]["documents_examined"]>=4
    assert row["result"]["search"]["retrieved"]
    for i in range(3):
        app.store.episode("dialogue",f"架台の加振試験の固定条件、過去の比較記録 {i}。"+"振幅と測定条件の整合性。"*30,
                          {"private":True})
    thread=app.store.get("inquiry_threads","inquiry")
    # Earlier measured traces store actual arrays, not just one scalar.
    app.store.put("inquiry_threads","inquiry",{**thread,"analysis_feedback":[{
        "id":"prior-large-run","knowledge_status":"measured_on_saved_inputs_only",
        "outputs":[i/7 for i in range(180)],
        "hypothesis_assessment":{"consistent":None},"next_question":"補正前の再測定条件は？"}]})
    return row,saved


def test_multisource_search_followthrough_at_8192_with_realistic_past_outputs(tmp_path):
    async def go():
        app,sent,backend=await setup(tmp_path,proposal)
        try:
            initial,saved=await saved_case(app,tmp_path)
            before=(app.store.identity(),app.store.genome(),app.store.rows("skills"),app.store.rows("permissions"))
            await ticks(app,3)
            row,=decisions(app)
            assert row["id"]==initial["id"] and row["state"]=="completed",row
            assert row["result"]["outputs"]==[True]
            assert [r["executed"] for r in row["executions"]]==["review","compute"]
            stage=row["phase_progress"]["choose"]["calls"][0]
            diag=stage["diagnostics"][-1]
            assert diag["context_length"]==8192 and diag["input_budget"]==6144
            assert diag["input_estimate"]<=6144
            assert len(sent)==2 and len(sent[1]["sources"])>=2
            assert sent[1]["previous_execution"]["result"]=="local_search_executed"
            measured,=sent[1]["measured_origin_feedback"]
            assert measured["status"]=="full_result_saved" and measured["id"]=="prior-large-run"
            for src in sent[1]["sources"]:
                if src["file"] in saved:
                    by_file=[r for r in row["provided_refs"] if r["file"]==src["file"]]
                    assert any(r["text"]==src["text"] and r["line"]==src["line"] and
                               r["end_line"]==src["end_line"] for r in by_file)
            assert any("6.75" in s["text"] and "24℃" in s["text"] for s in sent[1]["sources"])
            new=app.store.get("inquiry_threads","inquiry")
            assert len(new["analysis_feedback"][0]["outputs"])==180
            assert (app.store.identity(),app.store.genome(),app.store.rows("skills"),app.store.rows("permissions"))==before
            assert "reasoning_phases" in sample(app)["activities"]["inquiry_resolution"][0]
            print("followthrough",diag["input_estimate_before"],diag["input_estimate"],diag["max_tokens"],len(sent[1]["sources"]))
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_legacy_budget_failure_reopens_and_too_small_route_does_not_spin(tmp_path):
    async def go():
        app,sent,backend=await setup(tmp_path,proposal)
        try:
            row,_=await saved_case(app,tmp_path)
            app.store.put("operational",row["id"],{**row,"state":"rejected","reason":"PromptBudgetExceeded","model_attempts":2})
            model=app.store.get("model_registry","q")
            # Impossible even after narrowing; still exactly two local attempts and no wire call.
            app.store.put("model_registry","q",{**model,"context_length":2048})
            await ticks(app,8)
            held,=decisions(app)
            assert held["id"]==row["id"] and held["state"]=="budget_blocked",held
            assert len(held["phase_progress"]["read"]["calls"])==2 and len(sent)==1
            assert held["executions"]==row["executions"] and held["followup_refs"]==row["followup_refs"]
            assert app.store.get("operational","activity_dispatch")["decision"]=="waiting_for_inference_budget"
            await ticks(app,8)
            unchanged,=decisions(app)
            assert unchanged["at"]==held["at"]
            app.store.put("model_registry","q",model)
            await ticks(app,4)
            done,=decisions(app)
            assert done["id"]==row["id"] and done["state"]=="completed",done
            assert len(sent)==2 and done["result"]["outputs"]==[True]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_wait_on_partial_view_replans_with_unsent_verbatim_window(tmp_path):
    after=[]
    def choose(packet):
        if not packet["previous_execution"]:
            return proposal(packet)
        ids={r["id"] for r in packet["sources"]}
        refs={r["ref"].split(".",1)[0] for r in packet["variables"]}
        assert refs<=ids  # Trimmed numerical reference names do not leak.
        after.append(ids)
        return answer("wait","information",missing="同じ設定での外部比較が未観測")
    async def go():
        app,sent,backend=await setup(tmp_path,choose)
        try:
            initial,_=await saved_case(app,tmp_path)
            model=app.store.get("model_registry","q")
            app.store.put("model_registry","q",{**model,"context_length":6900})
            await ticks(app,12)
            row,=decisions(app)
            assert row["id"]==initial["id"] and len(after)==2
            first,second=row["phase_progress"]["choose"]["calls"]
            assert first["omitted_source_ids"]
            assert set(first["omitted_source_ids"]) & after[1]
            assert second["attempt"]==2
            if second["omitted_source_ids"]:
                assert row["state"]=="budget_blocked"
            else:
                assert row["state"]=="waiting" and row["reason"]=="no_feasible_resolution_selected"
            assert len(sent)==3
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
