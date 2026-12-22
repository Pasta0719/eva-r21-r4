import asyncio
import json

from eva.cognition import session
from eva.gui.observation import sample
from test_cognition_session import app_for, assessment, import_file, server


def test_plain_gui_chat_links_grounded_reply_and_exposes_real_session(tmp_path):
    async def run():
        calls=[]
        def handler(req):
            wire=json.loads(req.content)
            packet=json.loads(wire["messages"][-1]["content"])
            calls.append(packet)
            if "evidence" in packet:
                if "unresolved" not in packet:
                    return server({"ids":[x["id"] for x in packet["evidence"]]})
                entry=next((x for x in packet["evidence"] if x["provider"]=="activity"),None)
                assert entry, packet
                assert "温室換気記録" in entry["text"]
                assert "CPU" not in str(packet)
                return server({"summary":"換気資料の記録を元の照合に利用します。まだ独立には確認していません。",
                               "citations":[entry["id"]]})
            if len(calls)==1:
                return server(assessment("ask",question="温室換気記録に風量の測定単位はありますか",
                    source=packet["sources"][0]["id"],quote="風量を記録した",
                    human_message="温室換気記録の測定条件と単位を教えてください。"))
            assert packet["human_reply"]["status"]=="reported_not_verified"
            assert "毎秒" in packet["human_reply"]["text"]
            return server(assessment("finish",understanding="換気資料の単位は人間からの報告として区別する。"))
        app,backend=await app_for(tmp_path,handler)
        try:
            app.store.episode("assistant","CPU報酬推定の技能を試した",{"private":True})
            await import_file(app,tmp_path,"greenhouse.txt","温室換気記録。風量を記録した。")
            app.configure(initiative=True,background_reasoning=True)
            await app.tick(wait=True)
            sid,row=session.rows(app.store)[0]
            assert row["state"]=="waiting_for_human"
            assert session.dialogue_link(app.store,"それはどうなりましたか？") is None
            assert session.dialogue_link(app.store,"CPU報酬推定の検証結果を教えてください") is None
            assert session.dialogue_link(app.store,"温室換気記録の測定条件は窓を開けた状態で、単位は毎秒です。")
            await app.chat("温室換気記録の測定条件は窓を開けた状態で、単位は毎秒です。",turn_id="turn-natural")
            assert app.store.get("operational",sid)["state"]=="ready"
            await app.tick(wait=True)
            final=app.store.get("operational",sid)
            assert final["state"]=="finished"
            assert sum(e["kind"]=="human_reply" for e in final["journal"])==1
            assert next(e for e in final["journal"] if e["kind"]=="human_reply")["turn_id"]=="turn-natural"
            frame=sample(app)["context"]
            assert frame["session"]["id"]==sid
            assert "温室換気記録" in frame["questions"][0]["question"] or frame["questions"][0]["question"]==final["reasoning"]["question"]
            assert frame["session"]["latest_input"]["sources"][0]["file"]=="greenhouse.txt"
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())


def test_typed_plan_repair_and_isolated_numeric_result(tmp_path):
    async def run():
        count=0
        def handler(req):
            nonlocal count
            wire=json.loads(req.content)
            packet=json.loads(wire["messages"][-1]["content"])
            if packet["cognition_stage"]=="calculate":
                count+=1
                vals={v["ref"].split(".")[-1]:v["ref"] for v in packet["variables"] if v["type"]=="nums"}
                assert "pearson" in packet["operations"]
                if count==1:
                    return server({"steps":[{"op":"sub","args":[vals["load"],vals["flow"]]}]})
                issue=packet["previous_issue"]
                assert issue["actual_inputs"]==["nums","nums"] and issue["expected_inputs"]==["num","num"]
                return server({"steps":[{"op":"pearson","args":[vals["load"],vals["flow"]]}]})
            if count:
                return server(assessment("finish"))
            return server(assessment("calculate",question="荷重と流量の相関は？",calculation_goal="保存された対の相関"))
        app,backend=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"paired.json",'{"load":[1,2,3],"flow":[6,4,2]}')
            app.configure(background_reasoning=True)
            for _ in range(5):
                await app.tick(wait=True)
            _,row=session.rows(app.store)[0]
            assert count==2
            assert any(e.get("outputs") and abs(e["outputs"][0]+1)<1e-12 for e in row["journal"])
            assert any(e.get("status")=="operation_type_mismatch" for e in row["journal"])
            diag=app.store.get("operational","inference_budget:think")
            assert {"requested_tokens","max_tokens","prompt_tokens","completion_tokens","budget_adjustment_reasons"}<=diag.keys()
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())
