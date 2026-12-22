"""Full local scheduling and evidence paths with a mock pinned LAMQ endpoint."""
import asyncio
from dataclasses import asdict
import json

import httpx
import pytest

from eva.app import EVA
from eva.cognition.experience_context import read_cards
from eva.gui.observation import sample
from eva.kernel import CognitiveEvent, ThoughtCandidate
from eva.cognition.semantic import normalized


@pytest.mark.parametrize("topic,unit", [("和紙吸水量","mL"),("断熱板表面温度","K"),("流水導電率","mS")])
def test_unknown_material_flows_through_wait_selection_execution_and_recall(tmp_path,topic,unit):
    async def run():
        packets=[]
        model="qwen4-35b-a3b"
        first=f"{topic}は採取条件を固定すれば測定値が一致するかもしれません。"
        next_q=f"{topic}は採取時刻や機器の校正で変化する可能性がありますか？"
        def simulate(request):
            if request.url.path.endswith("/models"):
                return httpx.Response(200,json={"data":[{"id":model,"context_length":8192}]})
            body=json.loads(request.content)
            assert body["model"]==model
            packet=json.loads(body["messages"][-1]["content"])
            packets.append(packet)
            answer={"o":"A"}
            if "old_or_new" in packet:
                sources=packet["old_or_new"]
                left=next(x for x in sources if not x["new"] and f"8 {unit}" in x["text"])
                right=next(x for x in sources if x["new"])
                answer={"method":"compare","left":left["id"],"right":right["id"],
                        "term":topic,"expect":"equal","reason":f"{topic}の測定値を照合します。",
                        "revision":f"{topic}は採取条件が同じでも一致しないかもしれません。",
                        "next_question":next_q}
            elif "evidence" in packet and f"8 {unit}" in packet["evidence"][0]["text"]:
                answer.update(q=["A",f"{topic}は採取条件を固定すれば一致しますか？"], h=["A",first])
            wire=json.dumps(answer,ensure_ascii=False)
            if body["stream"]:
                return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{
                    "content":wire},"finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
            return httpx.Response(200,json={"choices":[{"message":{"content":wire},"finish_reason":"stop"}]})
        def forbidden(request):
            assert request.method!="POST"
            return httpx.Response(404)
        app=EVA(tmp_path/"eva.db",tmp_path/"lab",transports={
            "pinned":httpx.MockTransport(simulate),
            **{k:httpx.MockTransport(forbidden) for k in ("local-ollama","local-llama")}}, _legacy_regression=True)
        async def ticks(n=6):
            for _ in range(n):
                await app.tick(wait=True)
        def source(n):
            return f"{topic}の測定試験では採取条件を固定し、{topic} {n} {unit} を記録した。"
        async def ingest(file,data):
            p=tmp_path/file
            p.write_text(data,encoding="utf8")
            await app.perception.import_file(p)
        try:
            app.configure(background_reasoning=True,semantic_memory=False,initiative=False)
            app.registry.configure("compatible","http://127.0.0.1:8000/v1",key="pinned",schema_format="prompt")
            await app.registry.refresh()
            local=next(key for key,row in app.store.rows("model_registry") if row["model_id"]==model)
            app.store.put("operational","inference",{"routes":{"think":local},"auto":False})
            app.experience_learning.next=lambda **_:None  # isolate the observation-to-inquiry lane
            await ingest("a.txt",source(8))
            await ticks()
            [(thread_id,thread)]=app.store.rows("inquiry_threads")
            [(wait_id,waiting)]=app.store.rows("thoughts",origin_id=thread_id,activity_route="local_inquiry")
            assert thread["state"]=="awaiting_evidence"
            assert waiting["status"]=="waiting" and waiting["priority"] is None
            assert waiting["decision"]=="needs_independent_source" and len(waiting["evidence_ids"])>=2
            await ingest("exact-copy.txt",source(8))
            await ingest("unrelated.txt","渡り鳥が海岸の上を北に飛んだ。")
            await ticks()
            assert not any("old_or_new" in p for p in packets)
            await ingest("b.txt",source(14))
            await ticks()
            [(_,result)]=app.store.rows("operational",kind="grounded_activity_result")
            assert result["measured"] and result["result"]["hypothesis_updated"] and not result["result"]["consistent"]
            assert result["result"]["next_question"]==normalized(next_q)
            assert len(result["result_evidence_ids"])==2
            done=app.store.get("thoughts",result["thought_id"])
            assert done["priority"]>0 and done["outcome_id"]==result["id"] and done["status"]=="done"
            assert app.store.get("thoughts",wait_id)["decision"]=="new_source_available"
            assert result["id"] in str(sample(app))
            assert "activity-result:"+result["id"] in str(list(read_cards(app.store)))
            await ticks()
            assert sum("old_or_new" in p for p in packets)==1
            if unit=="mL":
                await ingest("c.txt",source(17))
                await ticks()
                checks=[p for p in packets if "old_or_new" in p]
                assert len(checks)==2 and checks[1]["question"]==normalized(next_q)
                assert "related_experience" in checks[1]
                assert len(app.store.get("inquiry_threads",thread_id)["history"])==2
        finally:
            await app.close()
    asyncio.run(run())


def test_queue_deduplicates_blocks_invalid_and_preserves_wait(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab", _legacy_regression=True)
        try:
            event=app.store.emit(CognitiveEvent("local","observation",{"text":"試験根拠の測定条件"}))
            def enqueue(id,kind,question,evidence,task=None):
                row=asdict(ThoughtCandidate("Planning",[event],[],question,kind,.4,.5,.2,.4,.7,
                                            id=id,grounding=id))
                app.store.put("thoughts",id,{**row,"question":question,"evidence_ids":evidence,"task_key":task})
            enqueue("a","thought","測定条件を整理する",[event])
            enqueue("b","thought","測定条件を整理する",[event])
            enqueue("c","experiment","対象のない実験",[])
            enqueue("d","research","文献の対象を調べる",[event])
            enqueue("e","experiment","存在しない評価データを使う",[event],"missing")
            guard=lambda item,key:"dataset_not_eligible" if key=="missing" else None
            item,_=app.workspace.choose({"thought","experiment"},blocked={"research":"no_permission"},executable=guard)
            assert {app.store.get("thoughts",key)["decision"] for key in ("a","b")}=={"selected","duplicate_pending"}
            assert app.store.get("thoughts","c")["decision"]=="unbound_experiment"
            assert app.store.get("thoughts","d")["decision"]=="no_permission"
            assert app.store.get("thoughts","e")["decision"]=="dataset_not_eligible"
            app.store.delete("thoughts",item["id"])
            app.store.delete("events",event)
            await app.tick(wait=True)
            assert app.store.get("operational","activity_dispatch")["decision"]=="waiting_for_runnable_evidence"
            assert not app.store.rows("experiments")
        finally:
            await app.close()
    asyncio.run(run())
