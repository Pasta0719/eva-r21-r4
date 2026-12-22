import asyncio

from eva.app import EVA
from eva.cognition.evaluation import quality_snapshot
from eva.kernel import CognitiveEvent


def test_dialogue_trace_locates_retrieval_not_reasoning_on_missing_observation(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            turn="unknown-observation"
            answer=await app.chat("外部通信しないで、まだ観測していない ledger_x.py の定義が分かる？",turn_id=turn)
            assert "未観測" in answer and "ledger_x.py" in answer
            trace=app.store.get("dialogue_traces",turn)
            assert trace["phases"]["scope"]["status"]=="unresolved_source"
            assert trace["phases"]["retrieval"]["status"]=="not_resolved"
            assert trace["phases"]["reasoning"]["status"]=="evidence_status"
            assert trace["phases"]["response"]["status"]=="clarification"
            assert "ledger_x.py" not in str(trace)
            assert "dialogue_traces" not in str(app.hub._changes(0))
        finally:
            await app.close()
    asyncio.run(run())


def test_quality_uses_explicit_denominators_and_does_not_count_unknown_as_pass(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            start=quality_snapshot(app.store)
            assert start["topic_top_share"] is None and start["mean_recorded_quality"] is None
            marker=app.store.emit(CognitiveEvent("test","observation",{"text":"根拠がある引用"}))
            app.store.put("history","empty",{"concept_ids":[],"quality":.5,"gain":0.,"selection_evidence":None})
            app.store.put("history","measured",{"concept_ids":["focus"],"quality":.6,"gain":.4,
                "selection_evidence":{"status":"evaluated","changed_choice":False}})
            app.store.put("history","hypothetical",{"concept_ids":["focus","other"],"quality":.4,"gain":.2,
                "selection_evidence":{"status":"fallback","changed_choice":True}})
            updated=quality_snapshot(app.store)
            assert updated["pending_exact_count"]==1 and updated["oldest_pending_seconds"]>=0
            assert updated["named_topic_outcomes"]==2 and updated["activity_sample"]==3
            assert updated["topic_top_share"]==.6667
            assert updated["policy_evaluations"]==1 and updated["policy_choice_changes"]==0
            assert updated["learning_adopted_sample"]==0 and updated["learning_adopted_holdout_mean"] is None
            assert marker
        finally:
            await app.close()
    asyncio.run(run())



def test_trace_records_scoped_excerpt_and_declined_model_without_cloud(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            path=tmp_path/"fixture_scope.py"
            path.write_text("def report_signal(x): return x + 3\n", encoding="utf-8")
            ident=await app.perception.import_file(path)
            await app._process_events()
            await app.chat("fixture_scope.py の report_signal 関数を説明して",turn_id="static-scope")
            trace=app.store.get("dialogue_traces","static-scope")["phases"]
            assert trace["scope"]["status"]=="source"
            assert trace["retrieval"]["document_id"]==ident
            assert trace["retrieval"]["ranges"][0]["first_line"]==1
            assert trace["reasoning"]["model_fallback_reason"]=="no_local_model"
            assert trace["response"]["status"]=="rendered"
        finally:
            await app.close()
    asyncio.run(run())
