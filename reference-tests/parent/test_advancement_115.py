import asyncio
from dataclasses import asdict

from eva.app import EVA
from eva.cognition.advancement import current_generation_conflict
from eva.evolution.gaps import propose_gap
from eva.kernel import CognitiveEvent, ThoughtCandidate


NO_CREDIT={"gain":.80,"quality":.90,"cost":0.}

def task(app, cid, seed, action="research", goals=()):
    e=app.store.emit(CognitiveEvent("fixture","observation",{"text":"比較試験"}))
    return asdict(ThoughtCandidate("Curiosity",[e],[cid],"資料を比較する。",action,.6,.5,.21,.6,.5,
                                   id=seed,grounding=seed,goal_ids=list(goals)))

def finish(app, item, **details):
    features=app.workspace.features(item,app.store.get("emotion_states","current"),0)
    return app.workspace.finish(item,features,**NO_CREDIT,**details)

def test_retrieval_claim_corroboration_and_heldout_are_distinct(tmp_path):
    async def run():
        a=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            cid=a.workspace.knowledge.concept("適用範囲")
            a.store.put("research_sources","src",{"body":"独立資料本文"})
            finish(a,task(a,cid,"retrieval"),sources=["src"])
            r=a.store.get("interests",cid)
            assert r["learning_counts"]=={"retrieval":1,"knowledge":0,"understanding":0,"transfer":0}
            assert r["learning_status"]=="measured" and r["learning_progress"]==0
            for i in range(2):
                a.store.put("knowledge_claims",f"c{i}",{
                    "subject_id":cid,"predicate":"基準","value":"適用","scope":"条件S",
                    "evidence":"証拠本文","provenance":{"source_id":f"p{i}"}})
            finish(a,task(a,cid,"evidence"),knowledge_ids=["c0","c1"],understanding_pairs=[["c0","c1"]])
            r=a.store.get("interests",cid)
            assert r["learning_counts"]=={"retrieval":0,"knowledge":1,"understanding":1,"transfer":0}
            assert r["learning_progress"]>0
            # Repeated texts or reprocessing the same two claims do not manufacture learning.
            finish(a,task(a,cid,"repeat"),knowledge_ids=["c0","c1"],understanding_pairs=[["c0","c1"]])
            assert a.store.get("interests",cid)["last_measured_progress"]==0
            a.store.put("experiments","held",{"passed":True,"inputs":[1,2,3,4]})
            finish(a,task(a,cid,"transfer","experiment"),transfer_experiments=["held"],task="demo")
            r=a.store.get("interests",cid)
            assert r["learning_counts"]["transfer"]==1 and r["last_measured_progress"]==.5
        finally:await a.close()
    asyncio.run(run())


def test_real_stall_creates_different_method_and_isolated_text_gap(tmp_path):
    async def run():
        a=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            cid=a.workspace.knowledge.concept("資料の形式")
            # A concrete repeated form inconsistency, not just time spent on the topic.
            for i,p in enumerate(("Review","review")):
                a.store.put("knowledge_claims",str(i),{"subject_id":cid,"predicate":p})
            for n in range(3):finish(a,task(a,cid,f"fail{n}"))
            assert a.store.rows("thoughts",proposed_activity="self_evaluate",status="candidate")
            gap=propose_gap(a.evolution)
            assert gap and gap.output_type=="text"
            assert a.evolution.next_task().key==gap.key
            outcome=await a.evolution.improve(gap)
            assert outcome["status"]=="adopted",outcome
            assert outcome["holdout_score"]==1.
            sid=a.store.genome()["inherited_skill_ids"][-1]
            assert a.evolution.use(sid,"  New RECORD  ")=="new record"
            second=propose_gap(a.evolution)
            assert second and second.key=="gap:normalized-coverage"
            result=await a.evolution.improve(second)
            assert result["status"]=="adopted" and result["holdout_score"]==1.
            assert result["comparison_without_inherited"]["holdout_score"]==1.
            assert a.evolution.use(a.store.genome()["inherited_skill_ids"][-1],"  HELLO  ")==5
        finally:await a.close()
    asyncio.run(run())


def test_duplicate_goals_keep_history_and_conflicting_scope_is_not_merged(tmp_path):
    async def run():
        a=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            cid=a.workspace.knowledge.concept("評価")
            e=a.store.get("events",a.workspace.observe("同一条件の確認","fixture"))
            ids=[]
            for i,(description,criterion) in enumerate([
                    ("試料の温度を比較する","20度の範囲を確認する"),
                    ("試料の温度について比較する","20度の範囲を確認する"),
                    ("試料の温度を比較する","30度の範囲を確認する")]):
                g={"focus":cid,"id":f"g{i}","description":description,"criterion":criterion,
                    "private":False,"status":"active","created_at":str(i),"progress":i/5,"activity_ids":[f"op{i}"],
                    "originating_events":[e["id"]],"result_evidence_ids":[f"proof{i}"],
                    "outcomes":[{"thought_id":f"op{i}"}]}
                a.store.put("goals",g["id"],g);ids.append(g["id"])
            assert a.workspace.reconcile_goals()==1
            merged=a.store.get("goals","g0")
            assert merged["progress"]==.2 and set(merged["result_evidence_ids"])=={"proof0","proof1"}
            assert {r["thought_id"] for r in merged["outcomes"]}=={"op0","op1"}
            assert a.store.get("goals","g1")["merged_into"]=="g0"
            assert a.store.get("goals","g2")["status"]=="active"
        finally:await a.close()
    asyncio.run(run())


def test_current_and_past_generations_are_distinct_in_internal_deliberation(tmp_path):
    from eva.cognition.semantic import Deliberation
    assert current_generation_conflict("私は第4世代です。",7)
    assert current_generation_conflict("現在は第4世代です。",7)
    assert not current_generation_conflict("第4世代の時代に能力を獲得しました。現在は第7世代です。",7)
    async def run():
        a=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            ev=a.store.emit(CognitiveEvent("fixture","research_result",{"text":"過去は第4世代と記録されている。"}))
            class R:
                def ranked(self, req):return [True]
                async def generate(self,req):
                    import json
                    p=json.loads(req.messages[-1]["content"])
                    assert p["current_eva"]["generation"]==1
                    if "existing_concepts" in p:return {"concepts":[],"relations":[]},"mock"
                    return {"idea":"私は第4世代です。","action":"consolidate","evidence_ids":["E"],"question":"",
                            "query":"","goal":{"description":"","criterion":""},"skill_id":"","skill_input":""},"mock"
            frame, rows=await Deliberation(a.store,R()).generate(a.store.get("events",ev),["Association"],[])
            assert frame["self_generation"]==1
            assert rows[0]["suppressed"]=="stale_self_state" and not rows[0]["idea"]
        finally:await a.close()
    asyncio.run(run())
