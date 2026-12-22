"""Compare request count and retained evidence, not model capability claims."""
import asyncio
import json

from eva.app import EVA
from eva.kernel import CognitiveEvent


async def measure(tmp_path, compact, *, invented=False):
    eva = EVA(tmp_path/"eva.db",tmp_path/"scratch")
    trace = []
    try:
        origin = eva.store.episode("observation","過去の確認では別の資料にも印がある。",{"private": True})
        event_id = eva.store.emit(CognitiveEvent("test", "observation", {"text":"試験資料には照合用の印がある。"},
                     related_memory_ids=[origin], provenance={"private": True}))
        event = eva.store.get("events",event_id)
        frame = {"concepts":[{"name":"照合用の印","meaning":"比較用の目印","quote":"照合用の印","same_as":""}],
                 "relations":[]}
        out = {"Association":{"idea":"別々の資料に同じ目印がある。","evidence_ids":["E","M1"],
                              "question":"","action":"consolidate"},
               "Curiosity":{"idea":"目印の付け方を両資料で確認する。","evidence_ids":["M1","E"],
                            "question":"どの段階で印が付いたか？","action":"research"}}
        if invented:
            out["Association"]["evidence_ids"] = ["NOT_IN_INPUT"]
        eva.router.ranked = lambda req: [("test",{})]
        async def generate(req):
            assert req.local_only
            scope = json.loads(req.messages[-1]["content"])
            trace.append(req)
            if "役割" in req.messages[0]["content"] or "role_tasks" in scope:
                assert scope["evidence"][0]["id"] == "E"
                assert scope["evidence"][1]["id"] == "M1"
                assert scope["current_eva"]["generation"] == 1
                return {"frame":frame,"roles":out},"test"
            if "existing_concepts" in scope:
                return frame,"test"
            for role,response in out.items():
                if ("担当は"+role) in req.messages[0]["content"]:
                    return {**response,"goal":{"description":"","criterion":""},"query":"",
                            "skill_id":"","skill_input":""},"test"
            raise AssertionError("unexpected mocked call")
        eva.router.generate = generate
        result, rows = await eva.deliberation.generate(event,["Association","Curiosity"],[],compact=compact)
        return {"calls":len(trace),"roles":sorted(row["module"] for row in rows),
                "evidence_held":all(origin in row["evidence_ids"] for row in rows),
                "only_local_action":all(row["action"]!="research" for row in rows),
                "mode":result["execution_plan"]}
    finally:
        await eva.close()


def test_single_packet_preserves_two_grounded_roles_and_does_not_delegate(tmp_path):
    before=asyncio.run(measure(tmp_path/"separate",False))
    after=asyncio.run(measure(tmp_path/"batched",True))
    assert before["calls"]==3 and after["calls"]==1
    assert before["roles"]==after["roles"]==["Association","Curiosity"]
    assert before["evidence_held"] and after["evidence_held"]
    assert after["only_local_action"]
    assert after["mode"]=="compact_single_request"


def test_one_packet_never_creates_role_from_invented_evidence(tmp_path):
    result=asyncio.run(measure(tmp_path,True,invented=True))
    assert result["calls"]==1 and result["roles"]==["Curiosity"]
    assert result["evidence_held"] and result["only_local_action"]


def test_observed_concept_does_not_store_invented_definition():
    from eva.cognition.semantic import grounded_concept
    original = {"name":"炭酸塩","quote":"炭酸塩は水に混ぜる。","same_as":""}
    assert grounded_concept({**original, "meaning":"通常、鉄製の部品である。" }) == {**original,"meaning":""}
    assert grounded_concept({**original, "meaning":"水に混ぜる" })["meaning"] == "水に混ぜる"


def test_type_correct_echo_of_input_never_schedules_a_thought(tmp_path):
    async def verify():
        app=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            text="「交換メモ」を踏まえ、動かす部品と残す部品を間違えない方法を見つける。"
            case=CognitiveEvent("untrusted","observation",{"text":text},provenance={"private":True})
            e=app.store.emit(case)
            app.router.ranked=lambda req: [("test", {})]
            async def raw(req):
                return {"frame":{"concepts":[],"relations":[]},"roles":{
                        "Association":{"idea":text,"action":"consolidate","evidence_ids":["E"],"question":""},
                        "Curiosity":{"idea":"部品ごとの印を確認し、一覧を比較する。","action":"consolidate",
                                     "evidence_ids":["E"],"question":""}}}, "test"
            app.router.generate=raw
            event=app.store.get("events",e)
            frame, roles=await app.deliberation.generate(event,["Association","Curiosity"],[],compact=True)
            assert {x["module"]:x["suppressed"] for x in roles} == {"Association":"event_echo","Curiosity":""}
            assert "Association" not in {v.origin_module for v in app.workspace.process(event,frame,roles)}
        finally:
            await app.close()
    asyncio.run(verify())


def test_one_character_role_instruction_replay_has_no_grounded_contribution(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            event_id=app.store.emit(CognitiveEvent("replay","observation",
                {"text":"資料から分類方法を考える。"},provenance={"private":True}))
            app.router.ranked=lambda req: [("local",{})]
            async def replay(req):
                return {"frame":{"concepts":[],"relations":[]},"roles":{
                    "Association":{"idea":"別な経験・知識を照合し、二つの根拠から具体的な関係を見出す。",
                        "action":"consolidate","evidence_ids":["E"],"question":"分類で取り違えない確認手順を考える。"}
                    }},"local"
            app.router.generate=replay
            e=app.store.get("events",event_id)
            frame, rows=await app.deliberation.generate(e,["Association"],[],compact=True)
            assert [r["suppressed"] for r in rows]==["prompt_echo"]
            assert not app.workspace.process(e,frame,rows)
        finally:
            await app.close()
    asyncio.run(run())
