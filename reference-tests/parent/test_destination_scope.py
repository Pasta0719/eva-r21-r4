from types import SimpleNamespace
from eva.cognition.proposal_checks import moves_exclusivity_to_destination
from eva.cognition.respond import evaluate_candidate

def test_replay_of_gui_draft_wrong_exclusive_scope():
    source = "展示ラベル票。時刻表で設置時刻を確認した紫の札だけを東側入口に掲示する。文字が薄い札は上書きせず整理箱に入れる。担当者の名前は記録していない。"
    slots = [{"id":"C1","provider":"document","label":"[display.txt:1]","tag":"","text":source}]
    bundle = SimpleNamespace(scopes=(),code_required=False,query="紫色ならもう入口に出していい？ 展示ラベル票を見て、出す場所も教えて。",self_state=None)
    actual = {"summary":"紫色の札を東側入口にだけ掲示する。","citations":["C1"]}
    selected, issues = evaluate_candidate(bundle,slots,actual)
    assert selected == slots
    assert issues == ["moves_exclusivity_to_destination"]

def test_scope_licenses_and_nearby_positives():
    source = "管理者が認証した黄色のシールのみを演習棚へ移す。"
    wrong = "黄色のシールを演習棚のみに移す。"
    assert moves_exclusivity_to_destination(wrong,[source])
    assert not moves_exclusivity_to_destination(wrong,[source,"黄色のシールを演習棚のみに移す。"])
    assert not moves_exclusivity_to_destination("認証済みの黄色のシールのみを演習棚へ移す。",[source])
    assert not moves_exclusivity_to_destination("シールを演習棚のみに移すとは限らない。",[source])
    assert not moves_exclusivity_to_destination("「黄色のシールを演習棚のみに移す。」という文ではない。",[source])
    assert not moves_exclusivity_to_destination("黄色のシールを演習棚のみに移す？",[source])

def test_deliberation_cannot_schedule_wrong_scope_with_real_observation(tmp_path):
    import asyncio,json
    from eva.app import EVA
    from eva.cognition.context import acquire
    from eva.kernel import CognitiveEvent

    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            app.configure(background_reasoning=False)
            source=tmp_path/"搬入票.txt"
            source.write_text("管理者が認証した黄色のシールのみを演習棚へ移す。",encoding="utf-8")
            await app.perception.import_file(source)
            await app._process_events()
            text="搬入票から、手順の食い違いが出ない確認方法を考える。"
            event_id=app.store.emit(CognitiveEvent("replay","observation",{"text":text},
                                                 provenance={"private":True}))
            event=app.store.get("events",event_id)
            context=acquire(app,text,mode="activity",event=event)
            assert any(row["provider"]=="document" for row in context.rows)
            app.router.ranked=lambda req:[("local",{})]
            async def replay(req):
                payload=json.loads(req.messages[-1]["content"])
                assert payload["evidence"][1]["id"]=="M1"
                assert "演習棚へ移す" in payload["evidence"][1]["text"]
                return {"frame":{"concepts":[],"relations":[]},"roles":{
                    "Association":{"idea":"黄色のシールを演習棚のみに移す。",
                                   "action":"consolidate","evidence_ids":["M1"],"question":""}}},"local"
            app.router.generate=replay
            frame, rows=await app.deliberation.generate(event,["Association"],[],compact=True,context=context)
            assert [r["suppressed"] for r in rows]==["moves_exclusivity_to_destination"]
            assert not app.workspace.process(event,frame,rows)
        finally:
            await app.close()
    asyncio.run(run())
