"""Real scheduler/Store/DSL and isolated evaluation; model/provider transports are simulated."""
import asyncio
import json

import httpx
import pytest

from eva.app import EVA
from eva.cognition.resolution import compile_expression
from eva.cognition.observation_review import _source
from eva.cognition import experience_context
from eva.kernel import CognitiveEvent, digest, now

PIN="qwen4-35b-a3b"
QUESTION="温度補正前後の計測列を比較し、代表値の差を確かめるには何が必要ですか？"

async def source(app, path, body):
    path.write_text(body,encoding="utf8")
    await app.perception.import_file(path)
    await app._process_events()
    key,row=next((k,r) for k,r in app.store.rows("observed_documents",100) if r["filename"]==path.name)
    event=app.store.get("events",key,{})
    if event:
        app.store.put("events",key,{**event,"status":"processed"})
    ref=next(iter(_source(app.store,row)))
    assert app.inquiry_threads.extract(ref)
    return ref

def split_fixture():
    """Legacy outcome fixtures expressed as short replies to the new phases.

    Tests of model failure use their own independent transport.
    """
    pending={}
    def invoke(packet, response):
        phase=packet.get("phase")
        key=packet["inquiry_resolution"]["question"]
        if phase=="read":
            return {"assessment":"unresolved","interpretation":"","source":"","quote":"","gap":"未測定"}
        if phase=="choose":
            from eva.cognition.resolution import _values
            values=_values({r["id"]:r for r in packet["sources"]})
            pending[key]=result=response({**packet,"variables":[{"ref":k,"type":v[0]} for k,v in values.items()],
                                          "examples":[{"id":x} for x in packet["capability_summary"]["dataset_ids"]]})
            return {k:result[k] for k in ("method","gap","why","missing","review_refs")}
        if phase=="compute":
            return {k:v for k,v in pending[key].items() if k in {"expression","prediction","revision","next_question"}}
        if phase=="learn":
            outcome=pending[key]
            return {"task":outcome["task"],"dataset":outcome["dataset"]}
        raise AssertionError(packet)
    return invoke

async def fixture(tmp_path,mode,response,web=None):
    calls=[]
    split=split_fixture()
    def handler(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200,json={"data":[{"id":PIN,"context_length":8192}]})
        body=json.loads(req.content)
        assert body["model"]==PIN
        packet=json.loads(body["messages"][-1]["content"])
        if "inquiry_resolution" in packet:
            def record(p):
                calls.append(p)
                return response(p)
            result=split(packet,record)
        elif mode=="public" and packet.get("input",{}).get("type")=="public":
            assert packet["authorized_public_option"]["public_excerpt"]=="木製橋梁 耐用年数"
            result={"action":"public","finding":"","quote":"","source":"","question":"",
                    "hypothesis":"","focus":"木製橋梁の耐用年数","reason":"公開された根拠を確認する。"}
        else:
            assert packet.get("kind")=="research_result",packet
            result={"frame":{"concepts":[],"relations":[]},"roles":{}}
        wire=json.dumps(result,ensure_ascii=False)
        if not body.get("stream"):
            return httpx.Response(200,json={"choices":[{"message":{"content":wire},"finish_reason":"stop"}]})
        return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{"content":wire},
                "finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
    def denied(req):
        assert req.method!="POST"
        return httpx.Response(404)
    transports={"pinned":httpx.MockTransport(handler),"local-ollama":httpx.MockTransport(denied),
                "local-llama":httpx.MockTransport(denied)}
    def new():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab",transports=transports,research_transport=web, _legacy_regression=True)
        # Focus integration on the saved-inquiry lane; do not schedule new
        # observation inference or unrelated legacy idle reflection.
        app.observation_review.next=lambda **options:None
        if mode!="public":
            app._next_center_turn=lambda:None
        else:
            next_turn=app._next_center_turn
            app._next_center_turn=lambda: turn if (turn:=next_turn()) and turn["seed"]["table"]=="public" else None
        app.evolution.next_task=lambda **options:None
        return app
    app=new()
    app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
    app.registry.configure("compatible","http://127.0.0.1:8000/v1",key="pinned",schema_format="prompt")
    await app.registry.refresh()
    local=next(k for k,v in app.store.rows("model_registry") if v["model_id"]==PIN)
    app.store.put("operational","inference",{"routes":{"think":local},"auto":False})
    return app,new,calls

def register(app, ref, question=QUESTION):
    app.store.put("inquiry_threads","inquiry",{"id":"inquiry","question":question,
         "hypothesis":"温度補正により測定の傾向が変わる可能性がある。","state":"awaiting_evidence",
         "reason":"no_distinct_related_source","at":now(),"refs":[ref],"history":[],"private":True})

def answer(method, gap, **kw):
    return {"method":method,"gap":gap,"why":"利用できる資料と費用を照合した。",
            "missing":"必要な観測または演算の有無を確認する。","expression":"","task":"","dataset":"",
            "review_refs":[],**kw}

async def ticks(app,n=6):
    for _ in range(n): await app.tick(wait=True)

def decisions(app):
    return [row for _,row in app.store.rows("operational",kind="inquiry_resolution")]

@pytest.mark.parametrize("drift",[0,8])
def test_one_file_multiple_variables_compiled_in_isolated_subprocess(tmp_path,drift):
    async def go():
        def proposal(packet):
            assert packet["inquiry_resolution"]["question"]==QUESTION
            assert packet["experiences"]
            def median(ref):
                return {"op":"median","type":"num","args":[{"op":"evidence","type":"nums","ref":ref}]}
            expr={"op":"sub","type":"num","args":[median("S1.after"),median("S1.before")]}
            return answer("compute","knowledge",expression=json.dumps(expr))
        app,new,calls=await fixture(tmp_path,"compute",proposal)
        rows={"題名":"温度補正前後の計測列","before":[4,1,7],"after":[2+drift,7+drift,5+drift]}
        ref=await source(app,tmp_path/"measure.json",json.dumps(rows,ensure_ascii=False))
        register(app,ref)
        app.store.episode("dialogue","温度補正前後の計測列を比較する。代表値を確認する。",{"private":True})
        before=(app.store.identity(),app.store.genome(),app.store.rows("permissions"),app.store.rows("skills"))
        app.configure(background_reasoning=True)
        await app.close()  # The scheduler receives neither a new file nor a user instruction.
        app=new()
        try:
            await app.registry.refresh()
            await ticks(app)
            row,=decisions(app)
            assert row["state"]=="completed",row
            assert row["result"]["outputs"]==[1+drift] and row["result"]["status"]=="reproduced"
            assert row["experience_ids"] and row["methods"]["learn"]["eligible"] is False
            assert row["model"] and row["reference_ids"]==[ref["document_id"]]
            # Local import: the shared fixtures in this module must stay
            # importable on headless runners without PySide6.
            pytest.importorskip("PySide6.QtWidgets", reason="Qt GUI tests need PySide6")
            from eva.gui.observation import sample
            assert row["id"] in str(sample(app)["activities"])
            assert (app.store.identity(),app.store.genome(),app.store.rows("permissions"),app.store.rows("skills"))==before
            thread=app.store.get("inquiry_threads","inquiry")
            assert thread["state"]=="awaiting_evidence" and thread["resolution_id"]==row["id"]
            assert not thread["history"] and not app.store.rows("knowledge_claims")
            assert any(c["status"]=="recorded_inquiry_resolution" for c in experience_context.read_cards(app.store))
            await ticks(app,10)
            assert len(calls)==1
        finally:
            await app.close()
    asyncio.run(go())


def test_learn_method_uses_observed_labels_and_independent_holdout_not_model_answers(tmp_path):
    async def go():
        aim="観測列の測定誤差を比較したいが、計器の観測列から代表値を作れない。"
        def proposal(packet):
            assert packet["method_options"]["learn"]["eligible"] and len(packet["examples"])==1
            assert "rows" not in packet["examples"][0]
            return answer("learn","capability",dataset=packet["examples"][0]["id"],task="観測列から同じ尺度の代表値を得る")
        app,new,calls=await fixture(tmp_path,"learn",proposal)
        try:
            spec={"dataset":"error-calibration","context":"計器の観測列の測定誤差を比較","criterion":"測定誤差の中央値",
                  "input_type":"nums","output_type":"num"}
            train=[[[5,2,8],5],[[4,6,12],6],[[-7,2,1],1],[[15,0,19],15]]
            holdout=[[[4,5,9],5],[[2,13,-4],2],[[8,10,11],10],[[3,-9,20],3]]
            for split,rows in [("training",train),("holdout",holdout),("replay",[[[-2,4,9]]])]:
                path = tmp_path / (split + ".json")
                path.write_text(json.dumps({"format":"eva-observed-examples/1","schema":spec,
                                            "split":split,"rows":rows},ensure_ascii=False), encoding="utf-8")
                await app.perception.import_file(path)
                await app._process_events()
                [(_, recorded)] = app.store.rows("observed_documents", filename=path.name)
                assert recorded["status"] == "complete"
                assert bool(_source(app.store, recorded)) == (split == "training")
            ref=await source(app,tmp_path/"request.txt",aim)
            register(app,ref,aim)
            app.configure(background_reasoning=True)
            # Avoid treating supervised input files themselves as fresh independent prose.
            app.inquiry_threads._fresh=lambda *args: []
            async def forbidden(*args):
                pytest.fail("private evidence reached a peer")
            app.evolution.lab.replication=forbidden
            await ticks(app,3)
            resolution,=decisions(app)
            learning,=[r for _,r in app.store.rows("experience_learning")]
            assert resolution["state"]=="completed" and learning["state"]=="applied", (resolution,learning)
            assert any(e["passed"] and e["repeatable"] for e in learning["evaluation"])
            assert app.store.get("inquiry_threads","inquiry")["skill_application"]["outputs"]==[4]
            assert len(calls)==1
        finally:
            await app.close()
    asyncio.run(go())


def test_public_evidence_acquisition_from_saved_public_question_without_leak(tmp_path):
    async def go():
        sent=[]
        def provider(req):
            sent.append(str(req.url))
            payload=({"query":{"pages":[{"pageid":1,"title":"木製橋梁","extract":"木製橋梁の耐用年数に風雨の影響が報告された。"}]}}
                     if "wikipedia" in req.url.host else {"message":{"items":[]}})
            return httpx.Response(200,json=payload,headers={"Content-Type":"application/json"})
        app,new,calls=await fixture(tmp_path,"public",lambda _:answer("wait","information"),web=httpx.MockTransport(provider))
        query="木製橋梁の耐用年数をどう評価するか？"
        raw="木製橋梁の耐用年数は設置場所によると記録されている。"
        public_parent=digest(["https://ja.wikipedia.org/wiki/example",raw])
        try:
            ref=await source(app,tmp_path/"private.txt","木製橋梁の耐用年数をどう評価するか？ PRIVATE-DO-NOT-SEND")
            register(app,ref,query)
            claim=app.workspace.knowledge.claim("木製橋梁","耐用年数","設置場所による",evidence=raw,kind="fact",
                         confidence=.6,provenance={"source_id":public_parent},compare=False)
            app.store.put("research_sources",public_parent,{"provider":"Wikipedia","question":query,
                "claim_ids":[claim],"url":"https://ja.wikipedia.org/wiki/example","body":raw,"query":"別の検索"})
            event_id=app.store.emit(CognitiveEvent("research","research_followup",{"text":query,"question":query,"claim_ids":[claim]},
                                         related_memory_ids=[public_parent]))
            app.store.put("events",event_id,{**app.store.get("events",event_id),"status":"processed"})
            assert not app.store.get("operational","workspace",{}).get("unresolved_questions")
            app.configure(background_reasoning=True)
            app.store.put("permissions","web",{"enabled":False})
            await ticks(app,2)
            assert not sent
            # Real acquisition and validation; model extraction injects only a
            # source-backed claim, not outcome scores or queue/scheduler actions.
            async def extract(question, source, skill_context=None):
                return {"claims":[{"subject":"木製橋梁","predicate":"耐用年数","value":"風雨の影響",
                   "scope":"資料の記載範囲","evidence":source["body"]}],"concepts":[],"relations":[],
                   "question":"","question_evidence":""}
            async def compare(*args):
                return {"pairs":{},"support":[],"question":"","criterion_met":False}
            app.research._extract=extract
            app.research._compare=compare
            app.store.put("permissions","web",{"enabled":True})
            await ticks(app,8)
            thread=app.store.get("inquiry_threads","inquiry")
            result=thread["public_resolution"]
            assert len(sent)==2 and not any("PRIVATE" in url for url in sent)
            assert result["status"]=="new_source_claims" and result["new_evidence_ids"]
            assert thread["state"]=="awaiting_evidence"
            assert any(p["method_options"]["public_research"]["linked_outcome"] for p in calls)
        finally:
            await app.close()
    asyncio.run(go())


def test_rational_wait_survives_reopen_without_periodic_inference(tmp_path):
    async def go():
        app,new,calls=await fixture(tmp_path,"wait",lambda _:answer("wait","information"))
        ref=await source(app,tmp_path/"single.txt","積雪時の橋の耐荷重を判断するには路面状態の記録が不足している。")
        register(app,ref,"積雪時の橋の耐荷重はどう判断するか？")
        app.configure(background_reasoning=True)
        await ticks(app,10)
        row,=decisions(app)
        assert row["state"]=="waiting" and row["gap"]=="information" and row["result"]["status"]=="not_run"
        await app.close()
        app=new()
        try:
            await app.registry.refresh()
            await ticks(app,10)
            assert decisions(app)==[row] and len(calls)==1
            assert app.store.get("operational","activity_dispatch")["decision"]=="waiting_after_resolution"
        finally:
            await app.close()
    asyncio.run(go())


def test_compiler_fails_closed_for_unbound_evidence_calls_and_constant_answers():
    values={"S1.a":("nums",[1,3,5])}
    for expr in ({"op":"const","type":"num","value":1},
                 {"op":"sum","type":"num","args":[{"op":"evidence","type":"nums","ref":"S1.imaginary"}]},
                 {"op":"call","type":"num","skill":"other","args":[{"op":"evidence","type":"nums","ref":"S1.a"}]}):
        with pytest.raises(ValueError):
            compile_expression(json.dumps(expr),values,{}, {})


@pytest.mark.parametrize("choice,expected",[(["S1"],"completed"),(["E9"],"rejected")])
def test_reexamination_links_actual_records_and_rejects_invented_reference(tmp_path,choice,expected):
    async def go():
        app,_,calls=await fixture(tmp_path,"review",lambda _:answer("review","knowledge",review_refs=choice))
        try:
            ref=await source(app,tmp_path/"log.txt","排水槽の流量計では採取間隔が十五秒である。")
            register(app,ref,"排水槽の試験で採取間隔を確認できますか？")
            app.configure(background_reasoning=True)
            await ticks(app,4)
            row,=decisions(app)
            assert row["state"]==expected and len(calls)==1
            if expected=="completed":
                assert row["result"]["source_refs"][0]["text"]==ref["text"]
                assert not app.store.rows("knowledge_claims")
            else:
                assert row["reason"]=="unbound_review_reference"
        finally:
            await app.close()
    asyncio.run(go())
