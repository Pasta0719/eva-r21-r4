"""Unseen fixtures: real DB, search, scheduler and DSL; model transport is mocked."""
import asyncio
import json

import pytest

from eva.cognition import experience_context
from eva.cognition.semantic import normalized
from eva.gui.observation import sample
from eva.kernel import now
from test_inquiry_resolution import answer, decisions, fixture, register, source, ticks


@pytest.mark.parametrize("actual,expected",[(9,True),(2,False)])
def test_unseen_document_retrieval_feedforward_and_measured_hypothesis_feedback(tmp_path,actual,expected):
    # Across restart, from a French/English identifier not in the anchor.
    async def go():
        ask="水門の開閉時に閾値を超える負荷が測定されたか、保存資料から確認できるか？"
        followup="負荷記録の試験条件と水門の測定結果は別の時刻でも一致するか？"
        def choose(packet):
            previous=packet["previous_execution"]
            if not previous:
                assert any("照合用資料の控え" in s["text"] for s in packet["sources"])
                assert not any("gate_threshold" in s["text"] for s in packet["sources"])
                return answer("review","information",review_refs=["S1"],
                              missing="計測結果 gate_threshold gate_load が保存された資料")
            assert previous["result"]=="local_search_executed"
            assert previous["retrieval"]=="additional_records_retrieved"
            assert not packet["method_options"]["review"]["eligible"]
            variables={v["ref"].split(".")[-1]:v["ref"] for v in packet["variables"]}
            expr={"op":"lt","type":"bool","args":[{"op":"evidence","type":"num","ref":variables[field]}
                  for field in ("gate_threshold","gate_load")]}
            return answer("compute","knowledge",expression=json.dumps(expr),prediction="true",
                          revision="水門の開閉試験の測定負荷は閾値を超えない可能性がある。",
                          next_question=followup)
        app,new,calls=await fixture(tmp_path,"followthrough",choose)
        origin=await source(app,tmp_path/"start.txt","水門の開閉時の測定記録を確認。許容負荷の評価は未完了。")
        linked=await source(app,tmp_path/"pointer.txt","照合用資料の控え。印字された試験番号には測定値の欄がない。")
        stored=await source(app,tmp_path/"record.json",json.dumps(
            {"label":"水門の負荷記録の試験条件","gate_load":actual,"gate_threshold":5},ensure_ascii=False))
        register(app,origin,ask)
        prior=app.store.get("inquiry_threads","inquiry")
        app.store.put("inquiry_threads","inquiry",{**prior,"review_id":"previous-review",
               "hypothesis":"水門の試験中に測定負荷は閾値を超えた可能性がある。"})
        app.store.put("observation_reviews","previous-review",{"id":"previous-review","state":"reviewed","at":now(),
             "document_id":origin["document_id"],"inquiry_handoff":True,"sources":{"A":origin,"C1":linked}})
        # Force no legacy lane: targeted followthrough is what is under test.
        app.inquiry_threads._fresh=lambda *args:[]
        app.configure(background_reasoning=True)
        await ticks(app,1)
        row,=decisions(app)
        assert row["state"]=="continuing"
        assert row["result"]["search"]["retrieved"][0]["document_id"]==stored["document_id"]
        assert len(calls)==1
        await app.close()
        app=new()
        try:
            await app.registry.refresh()
            await ticks(app,8)
            row,=decisions(app)
            assert row["state"]=="completed", row
            review,analysis=row["executions"]
            assert review["proposal"]["method"]==review["executed"]=="review"
            assert review["next_reason"]=="additional_local_records_available"
            assert analysis["executed"]=="compute" and analysis["result"]["outputs"]==[expected]
            assert analysis["result"]["source_refs"][0]["document_id"]==stored["document_id"]
            view,=sample(app)["activities"]["inquiry_resolution"]
            assert view["id"]==row["id"]
            assert view["executions"][0]["search"]["retrieved"][0]["file"]=="record.json"
            assert view["executions"][1]["observed"]["outputs"]==[expected]
            thread=app.store.get("inquiry_threads","inquiry")
            feedback,=thread["analysis_feedback"]
            assert feedback["hypothesis_assessment"]["consistent"]==expected
            assert bool(feedback["provisional_revision"]) is not expected
            assert feedback["next_question"]==normalized(followup) and feedback["next_question_status"]=="provisional_not_executed"
            assert not app.store.rows("knowledge_claims") and thread["hypothesis"].endswith("可能性がある。")
            assert any(c["details"].get("残る問い")==normalized(followup) for c in experience_context.read_cards(app.store))
            assert len(calls)==2
        finally:
            await app.close()
    asyncio.run(go())


def test_no_new_material_does_not_count_rereading_or_restart_as_progress(tmp_path):
    async def go():
        ask="乾燥炉の送風温度を確定できる資料は残っているか？"
        answer1=answer("review","information",review_refs=["S1"],missing="乾燥炉の送風温度記録")
        app,new,calls=await fixture(tmp_path,"wait",lambda _:answer1)
        ref=await source(app,tmp_path/"intro.txt","乾燥炉の送風温度はこの記録では測っていない。")
        register(app,ref,ask)
        app.configure(background_reasoning=True)
        await ticks(app,5)
        row,=decisions(app)
        assert row["reason"]=="no_new_actionable_material"
        assert row["result"]["information_gain"] is False
        assert row["result"]["search"]["matches"]=="no_match_in_searched_records"
        assert app.store.get("operational","activity_dispatch")["decision"]=="waiting_after_resolution"
        await app.close()
        app=new()
        try:
            await app.registry.refresh()
            await source(app,tmp_path/"irrelevant.txt","森林散策の歩行道には丸い標識が置かれている。")
            await ticks(app,12)
            assert len(calls)==1 and len(decisions(app))==1
        finally:
            await app.close()
    asyncio.run(go())


def test_review_no_search_hit_still_compares_typed_option_and_rejects_repeat(tmp_path):
    async def go():
        def choose(packet):
            if packet["previous_execution"]:
                assert not packet["method_options"]["review"]["eligible"]
                return answer("wait","information",missing="光学試験の測定単位")
            return answer("review","knowledge",review_refs=["S1"],missing="光学試験の平均値と測定単位")
        app,new,calls=await fixture(tmp_path,"no-repeat",choose)
        try:
            ref=await source(app,tmp_path/"optics.json",'{"sensor":"光学試験","readings":[9,11]}')
            register(app,ref,"光学試験における測定単位と観測列の意味は？")
            app.configure(background_reasoning=True)
            await ticks(app,10)
            row,=decisions(app)
            assert len(calls)==2 and row["state"]=="waiting"
            a,b=row["executions"]
            assert a["next_reason"]=="reassess_with_available_non_review_methods"
            assert b["proposal"]["method"]=="wait" and b["executed"]=="none"
            assert b["next_reason"]=="no_feasible_resolution_selected"
        finally:
            await app.close()
    asyncio.run(go())


def test_named_saved_but_not_indexed_is_not_reported_absent(tmp_path):
    async def go():
        output=answer("review","information",review_refs=["S1"],missing="missing.csv と saved.csv")
        app,_,calls=await fixture(tmp_path,"coverage",lambda _:output)
        try:
            origin=await source(app,tmp_path/"origin.txt","海藻の観察記録には集計表が添付されていない。")
            register(app,origin,"海藻の観察に使える集計表はあるか？")
            app.store.put("observed_documents","unread",{"id":"unread","status":"failed","filename":"saved.csv"})
            app.configure(background_reasoning=True)
            await ticks(app,4)
            row,=decisions(app)
            trace=row["result"]["search"]
            assert trace["matches"]=="known_but_not_retrieved"
            assert trace["known_without_usable_excerpt"]==[{"name":"saved.csv","document_id":"unread","reason":"not_indexed"}]
            assert trace["explicit_not_observed"]==["missing.csv"]
            assert len(calls)==1
        finally:
            await app.close()
    asyncio.run(go())


def test_old_review_receipt_revisited_on_upgrade_then_genuinely_new_relevant_record_can_resume(tmp_path):
    async def go():
        ask="培地の照度について、測定票が残っているか？"
        choose=lambda p: answer("wait","information",missing="lux_index") if any(
            "lux_index" in s["text"] for s in p["sources"]) else answer(
            "review","information",review_refs=["S1"],missing="lux_index")
        app,new,calls=await fixture(tmp_path,"resumed",choose)
        try:
            ref=await source(app,tmp_path/"plant.txt","培地の照度の測定票が確認できなかった。")
            register(app,ref,ask)
            app.configure(background_reasoning=True)
            from eva.cognition.resolution import eligible
            job=eligible(app,route_ready=True,resource_ok=True)
            old={**job[1],"kind":"inquiry_resolution","state":"completed","selected":"review",
                 "result":{"status":"records_reexamined"},"at":now()}
            app.store.put("operational",old["id"],old)
            t=app.store.get("inquiry_threads","inquiry")
            app.store.put("inquiry_threads","inquiry",{**t,"resolution_id":old["id"]})
            await ticks(app,3)
            assert len(calls)==1
            await source(app,tmp_path/"values.json",'{"metric":"lux_index","lux_index":4}')
            await ticks(app,6)
            assert len(calls)==2 and any("lux_index" in s["text"] for s in calls[-1]["sources"])
            assert len(decisions(app))==3
        finally:
            await app.close()
    asyncio.run(go())


def test_failing_analysis_has_one_bounded_reassessment_without_executing_invalid_code(tmp_path):
    async def go():
        def choose(packet):
            if packet["previous_execution"]:
                assert packet["previous_execution"]["failure_reason"]=="unbound_evidence"
                return answer("wait","information",missing="記録されていない平均値の算定条件")
            return answer("compute","knowledge",expression=json.dumps(
                {"op":"median","type":"num","args":[{"op":"evidence","type":"nums","ref":"S1.unbound"}]}))
        app,_,calls=await fixture(tmp_path,"failed-analysis",choose)
        try:
            ref=await source(app,tmp_path/"signal.json",'{"kind":"音圧試験","readings":[1,2]}')
            witness=await source(app,tmp_path/"note.txt","別封筒は空で、配布用の控えのみ。")
            register(app,ref,"音圧試験の平均値をどの条件で評価できるか？")
            item=app.store.get("inquiry_threads","inquiry")
            app.store.put("inquiry_threads","inquiry",{**item,"review_id":"linked"})
            app.store.put("observation_reviews","linked",{"id":"linked","state":"reviewed","at":now(),
                "document_id":ref["document_id"],"inquiry_handoff":True,"sources":{"A":ref,"C1":witness}})
            app.configure(background_reasoning=True)
            await ticks(app,7)
            row,=decisions(app)
            failure,again=row["executions"]
            assert failure["proposal"]["method"]=="compute" and failure["executed"]=="none"
            assert failure["next_reason"]=="reassess_after_rejected_method"
            assert again["proposal"]["method"]=="wait" and row["state"]=="waiting"
            assert len(calls)==2 and not app.store.rows("knowledge_claims")
        finally:
            await app.close()
    asyncio.run(go())
