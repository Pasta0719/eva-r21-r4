import asyncio
from dataclasses import asdict

import numpy as np

from eva.app import EVA
from eva.cognition.self_model import requested, snapshot
from eva.evolution import initial_tasks
from eva.kernel import CognitiveEvent, ThoughtCandidate
from eva.learning import Task, policy_sample

def test_usage_and_effect_are_not_acquisition():
    assert requested("獲得した能力を実際に使用した経験と、行動がどう変化したか教えて")[0]==("usage","effects")
    assert set(requested("一覧ではなく、報酬推定を使った効果は？")[0])=={"usage","effects"}

def test_adoption_runtime_counterfactual_and_reopen(tmp_path):
    async def run():
        path=tmp_path/"eva.db"
        app=EVA(path,tmp_path/"exp")
        try:
            def examples(offset):
                return [([((i+offset)*(j+2)%31)/30 for j in range(12)], ((i+offset)*8%31)/30) for i in range(1,11)]
            task=Task("policy:activity_rank","活動候補の特徴から実測報酬を推定","nums","num",examples(0),examples(15))
            outcome=await app.evolution.improve(task)
            assert outcome["status"]=="adopted", outcome
            sid=app.store.genome()["activity_policy"]["outcome_skill_id"]
            query="報酬推定を自律活動の選択で実際に使った？効果は？"
            before=await app.chat(query)
            assert "接続" in before and "使用を示す記録は確認できません" in before
            assert "改善効果も未測定" in before
            event=app.store.emit(CognitiveEvent("fixture","observation",{"text":"比較"}))
            def add(name,cost):
                item=ThoughtCandidate("Planning",[event],[],"条件を比較する。","thought",.4,.5,cost,.4,.7,
                                      id=name,grounding=name)
                app.store.put("thoughts",name,asdict(item))
            add("using-policy",1.)
            add("without-policy",0.)
            class FixedDraw:
                def multivariate_normal(self,*args):return np.zeros(12)
            app.workspace.bandit.random=FixedDraw()
            item,features=app.workspace.choose({"thought"})
            assert item["id"]=="using-policy",item
            receipt=item["selection_evidence"]
            assert receipt["status"]=="evaluated" and receipt["evaluated_count"]==2
            assert receipt["candidate_without_policy"]=="without-policy" and receipt["changed_choice"]
            await app._run_activity(item,features)
            usage=snapshot(app,query)["skills"][-1]["usage"]
            assert usage["bound"] and usage["selections"][0]["status"]=="finished"
            response=await app.chat(query)
            assert "使った記録" in response and "測定1件中1件" in response and "良くなったかは未測定" in response
            assert sid==snapshot(app,query)["skills"][-1]["id"]
        finally: await app.close()
        app=EVA(path,tmp_path/"exp")
        try:
            response=await app.chat(query)
            assert "使った記録" in response and "測定1件中1件" in response
        finally: await app.close()
    asyncio.run(run())


def test_faulty_policy_falls_back_and_manual_skill_has_no_outcome_comparison(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"exp")
        try:
            assert (await app.evolution.improve(next(initial_tasks())))["status"]=="adopted"
            orig=app.store.genome()
            sid=orig["inherited_skill_ids"][-1]
            def bad_genome():
                return {**orig,"activity_policy":{"outcome_skill_id":"nonexistent"}}
            saved=app.store.genome
            app.store.genome=bad_genome
            try:
                value,status=policy_sample(app.store,"policy:activity_rank",[0.]*12,.5)
                assert value==.5 and status["status"]=="fallback"
            finally:
                app.store.genome=saved
            row=app.store.get("skills",sid)
            app.use_skill_for_user(sid,row["regression_inputs"][0])
            answer=await app.chat("実際に能力を使用したことがある？効果は？")
            assert "手動実行" in answer and "実運用の改善効果も未測定" in answer
        finally: await app.close()
    asyncio.run(run())


def test_used_but_did_not_change_choice_and_one_candidate_not_comparison():
    from eva.cognition.skill_evidence import effect_summary, use_summary
    receipt={"id":"receipt-123","candidate_count":2,"used":True,"changed":False}
    s={"name":"推定","usage":{"selections":[receipt],"applications":[],"bound":True,"slot":"policy:activity_rank"}}
    assert "使った記録" in use_summary(s)
    assert "測定1件中0件" in effect_summary(s)
    receipt["candidate_count"]=1
    assert "比較した記録はありません" in effect_summary(s)
