import asyncio
import json
from dataclasses import asdict

from eva.app import EVA
from eva.cognition.semantic import Deliberation, PERSPECTIVES
from eva.cognition.continuity import FLOW
from eva.kernel import CognitiveEvent, ThoughtCandidate


def test_roles_record_dependencies_and_do_not_queue_duplicate_or_foreign_ideas(tmp_path):
    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "experiments")
        try:
            event = CognitiveEvent("research", "research_result", {"text":"測定結果では光の強さに上限がある。"})
            eid=eva.store.emit(event)
            event=eva.store.get("events",eid)
            packets={}
            class Router:
                def ranked(self, request): return [True]
                async def generate(self, request):
                    p=json.loads(request.messages[-1]["content"])
                    if "existing_concepts" in p:
                        return {"concepts":[{"name":"光強度","meaning":"測った光","quote":"光の強さに上限","same_as":""}],"relations":[]},"model"
                    role=next(r for r in FLOW if f"担当は{r}。" in request.messages[0]["content"])
                    packets[role]=p
                    idea={"Association":"光の強さには上限が報告されている。",
                          "Curiosity":"光の強さには上限が報告されている。",
                          "Criticism":"資料显示光照强度发生改变。",
                          "Reflection":"温度の条件が不明なので整理したい。",
                          "Imagination":"温度を一定にすれば再現できるかもしれない。",
                          "Planning":"温度ごとに光の値を比較する。",
                          "Metacognition":"再現できる範囲を別の試料で測り直す。"}[role]
                    return {"idea":idea,"action":PERSPECTIVES[role][1][0],"evidence_ids":["E"],
                            "question":"他の温度でも測れるか","query":"","goal":
                             {"description":"光の再現性を評価する","criterion":"別の資料と比較する"} if role=="Planning" else {"description":"","criterion":""},
                            "skill_id":"","skill_input":""},"model"
            frame, rows = await Deliberation(eva.store, Router()).generate(event, tuple(reversed(FLOW)), [])
            assert [x["artifact"] for x in rows]==[v[0] for v in FLOW.values()]
            assert rows[1]["suppressed"]=="duplicate"
            assert rows[2]["suppressed"]=="language" and rows[2]["idea"]==""
            assert rows[5]["parent_artifacts"] and packets["Metacognition"]["workspace_contributions"][0]["artifact"]=="next_step"
            queued=eva.workspace.process(event,frame,rows)
            assert {"Curiosity","Criticism"}.isdisjoint(t.origin_module for t in queued)
            assert len([x for x in rows if x["question"]])==1
        finally: await eva.close()
    asyncio.run(run())


def test_dialogue_to_goal_to_history_and_reopen_without_authorizing_research(tmp_path):
    async def first():
        eva=EVA(tmp_path/"eva.db",tmp_path/"experiments")
        try:
            async def mocked(req): return ("測定条件が気になります。","mock")
            eva._response=mocked
            await eva.chat("木材乾燥の条件を調べたい")
            row=eva.store.rows("events",event_type="dialogue",source="human")[0][1]
            replies=eva.store.rows("episodes",kind="assistant")
            assert replies[0][1]["provenance"]["conversation_event"]==row["id"]
            frame={"model":"mock","known":[],"concepts":[{"name":"木材乾燥","meaning":"材料の処理","same_as":""}],"relations":[]}
            proposal={"module":"Planning","idea":"木材乾燥の条件を比較する。","action":"thought","question":"温度の違いはあるか",
                      "goal":{"description":"木材乾燥の条件を考える","criterion":"乾燥温度の違いを照合する"},"query":"",
                      "skill_id":"","skill_input":"","private":True,"evidence_ids":[row["id"]]}
            c=asdict(eva.workspace.process(row,frame,[proposal])[0])
            assert c["private"] and eva.workspace.choose({"research"}) is None
            eid=eva.store.episode("analysis","木材乾燥は温度別に比較した。")
            eva.workspace.finish(c,eva.workspace.features(c,eva.store.get("emotion_states","current"),0.),
                                 gain=.5,quality=.8,cost=.01,result_evidence_ids=[eid])
            return (eva.store.identity(),eva.store.genome(),row["id"],eid,c["id"])
        finally: await eva.close()
    identity, genome, origin, episode, thought=asyncio.run(first())
    async def reopened():
        eva=EVA(tmp_path/"eva.db",tmp_path/"experiments")
        try:
            assert eva.store.identity()==identity and eva.store.genome()==genome
            assert eva.store.get("episodes",episode)
            history=eva.store.rows("history")[0][1]
            assert history["origin_event_id"]==origin and history["thought_id"]==thought
            async def fail(_): raise AssertionError("a model must not invent the origin")
            eva._response=fail
            answer=await eva.chat("木材乾燥の研究をなぜ始めたの？")
            assert "会話の記録" in answer and origin[:8] in answer and thought[:8] in answer
            answer=await eva.chat("宇宙航行の研究をなぜ始めたの？")
            assert "特定できません" in answer
        finally: await eva.close()
    asyncio.run(reopened())


def test_turn_fifo_blocks_notice_and_renders_by_question_not_arrival(tmp_path):
    from eva.conversation import ordered

    async def run():
        eva=EVA(tmp_path/"eva.db",tmp_path/"experiments")
        try:
            started=asyncio.Event()
            resume=asyncio.Event()
            seen=[]
            first="turn-first"
            second="turn-second"

            async def generate(req):
                seen.append((req.request_id,[m["content"] for m in req.messages],req.context.get("conversation_history",[])))
                if req.request_id==first:
                    started.set()
                    await resume.wait()
                    return "一問目の回答です。","mock"
                return "二問目の回答です。","mock"

            eva._response=generate
            q1=asyncio.create_task(eva.chat("一問目の内容",turn_id=first))
            await asyncio.wait_for(started.wait(),1)
            q2=asyncio.create_task(eva.chat("それに続く二問目",turn_id=second))
            await asyncio.sleep(0)
            assert eva.chat_pending=={first,second}
            assert len(seen)==1
            notice={"id":"notice","triggering_event_ids":[first],"concept_ids":[],
                    "hypothesis":"資料に新しい観測があります。","evidence_ids":["distinct"]}
            assert await eva._initiative("",notice) is None
            assert not eva.store.get("operational","last_notice",{})
            resume.set()
            assert await asyncio.wait_for(asyncio.gather(q1,q2),2)==["一問目の回答です。","二問目の回答です。"]
            assert seen[1][0]==second and seen[1][1][-1]=="それに続く二問目"
            assert [x["text"] for x in seen[1][2]]==["一問目の内容","一問目の回答です。"]
            assert "それに続く二問目" not in str(seen[0])
            rows=list(reversed(eva.snapshot()["conversation"]))
            assert [(k,r["text"]) for k,r in ordered(rows)]==[
                (first,"一問目の内容"),(first,"一問目の回答です。"),
                (second,"それに続く二問目"),(second,"二問目の回答です。")]
            assert not eva.chat_pending
        finally: await eva.close()
    asyncio.run(run())


def test_interactive_preempts_inflight_inference_and_requeues_background():
    from types import SimpleNamespace
    from eva.intelligence.backends import InferenceRequest
    from eva.intelligence.router import Router

    async def run():
        router=Router(None,None,SimpleNamespace(budget=lambda:SimpleNamespace(inference_workers=1)))
        queued=asyncio.Event()
        order=[]

        async def handle(req):
            if req.priority>=3 and not queued.is_set():
                order.append("background started")
                queued.set()
                try: await asyncio.Future()
                finally: order.append("background yielded")
            order.append(req.task_type)
            return req.request_id

        try:
            bg=InferenceRequest("think",[],priority=14)
            chat=InferenceRequest("chat",[],priority=0)
            job=asyncio.create_task(router._submit(bg,handle))
            await asyncio.wait_for(queued.wait(),1)
            assert await asyncio.wait_for(router._submit(chat,handle),2)==chat.request_id
            assert await asyncio.wait_for(job,2)==bg.request_id
            assert order==["background started","background yielded","chat","think"]
        finally: await router.close()
    asyncio.run(run())


def test_failed_turn_does_not_block_or_attach_to_next_question(tmp_path):
    import pytest
    from eva.conversation import ordered
    async def run():
        eva=EVA(tmp_path/"eva.db",tmp_path/"experiments")
        try:
            async def reply(req):
                if req.request_id=="failed":raise TimeoutError()
                return "回答しました。","stub"
            eva._response=reply
            with pytest.raises(TimeoutError):
                await eva.chat("タイムアウトさせる質問",turn_id="failed")
            await eva.chat("別の質問",turn_id="healthy")
            responses=[(k,r.get("reply_failed",False)) for k,r in ordered(list(reversed(eva.snapshot()["conversation"])))
                       if r["kind"]=="assistant"]
            assert responses==[("failed",True),("healthy",False)]
        finally: await eva.close()
    asyncio.run(run())
