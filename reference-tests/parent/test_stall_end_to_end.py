"""Keep the goal fixed while the normal scheduler switches away from barren search."""
import asyncio
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np

from eva.app import EVA
from eva.kernel import CognitiveEvent, ThoughtCandidate


def test_actual_stall_selects_review_on_same_goal_and_keeps_evidence(tmp_path):
    async def run():
        attempts = []

        def missing(req):
            attempts.append(req.url.host)
            return httpx.Response(200, json={"query": {"pages": []}, "message": {"items": []}})

        app = EVA(tmp_path/"eva.db",tmp_path/"scratch",research_transport=httpx.MockTransport(missing))
        try:
            app.store.put("permissions","web",{"enabled":True})
            focus = app.workspace.knowledge.concept("出典の適用範囲")
            event_id = app.store.emit(CognitiveEvent("audit","observation",{"text":"出典の適用範囲"}, provenance={"private":False}))
            origin = app.store.get("events", event_id)
            goal = app.workspace._goal(origin, "出典の適用範囲", [focus], proposal={
                "description":"出典の適用範囲を比較する","criterion":"別資料の境界条件と対照する"})
            claim = app.workspace.knowledge.claim("出典の適用範囲","有効期間","期間は不明",scope="実験条件",
                                                 compare=False,kind="fact",confidence=.5,evidence="有効期間の記載なし",
                                                 provenance={"source_id":"internal_review"})
            def offer(i):
                return asdict(ThoughtCandidate("Curiosity",[event_id],[focus],
                    "適用範囲を確認する","research",.6,.45,.15,.4,.75,
                    id=f"attempt-{i}", grounding=f"attempt-{i}", goal_ids=[goal], evidence_ids=[claim]))
            # These are actual activity executions through the EVA boundary using a known empty service.
            for i in range(3):
                # Model requests spaced past the actual cooldown without slowing this fixture.
                elapsed_start = datetime.now(UTC) - timedelta(seconds=app.resources.budget().web_interval + 1)
                app.store.put("operational", "research", {"last_request": elapsed_start.isoformat()})
                item=offer(i)
                features=app.workspace.features(item,app.store.get("emotion_states","current"),0.)
                await app._run_activity(item,features)
            assert attempts
            a=app.store.get("interests",focus)
            assert a["method_attempts"]["research"]==3 and a["last_measured_progress"]==0
            app.store.put("thoughts","attempt-3",offer(3))
            app.workspace.bandit.random=np.random.default_rng(173286)
            selected, features=app.workspace.choose({"research","self_evaluate"})
            assert selected["proposed_activity"] == "self_evaluate"
            assert app.store.get("thoughts","attempt-3")["decision"] == "same_input_method_review_pending"
            assert selected["goal_ids"] == [goal] and selected["concept_ids"] == [focus]
            n_calls=len(attempts)
            await app._run_activity(selected,features)
            assert len(attempts)==n_calls
            row=app.store.rows("history",1)[0][1]
            assert row["reviewed"]==1 and row["goal_ids"]==[goal]
            assert app.store.rows("episodes",10,kind="source_review")
            assert app.store.get("interests",focus)["last_measured_progress"]==0
        finally:
            await app.close()
    asyncio.run(run())
