import asyncio
import sqlite3
from dataclasses import asdict

import pytest

from eva.app import EVA
from eva.cognition.self_model import requested, public_context
from eva.cognition.continuity import foreign_prose, japanese_prose, source_language_carryover, localized_reply
from eva.evolution import initial_tasks
from eva.kernel import CognitiveEvent, ThoughtCandidate


@pytest.mark.parametrize(("text","expected"),[
    ("現在の世代と能力の獲得経緯を教えて",{"lineage","capabilities","acquisition"}),
    ("不足している能力と自己改善方法を質問します",{"limitations","improvement"}),
    ("得意なことではなく、苦手なこととその克服方法は？",{"limitations","improvement"}),
    ("採用した実験の成績は？",{"acquisition","experiments"}),
    ("エヴァの系譜を見たい",{"lineage"}),
    ("今は何に取り組んでいる？",{"goals"}),
    ("人間のDNAはなぜ複製される？",set()),
    ("今日の献立を考えて",set()),
    ("現在、どんなことを考えていますか？",{"current_activity"}),
    ("何を思案しているの？",{"current_activity"}),
    ("不足している能力と、今後学びたいことは？",{"limitations","improvement"}),
    ("あなたに足りない技能と、これから身につけたいことを聞かせて。",{"limitations","improvement"}),
    ("知識を持つことと理解することの違いは？",set()),
    ("覚えていることと説明できることには、どのような違いがありますか？",set()),
])
def test_meaning_selects_distinct_facets(text,expected):
    assert set(requested(text)[0])==expected


def test_shared_state_real_adoption_negation_and_followup_after_restart(tmp_path):
    async def prepare():
        app=EVA(tmp_path/"eva.db",tmp_path/"exp")
        try:
            result=await app.evolution.improve(next(initial_tasks()))
            assert result["status"]=="adopted"
            app.store.put("learning_results","test-rejection",{"task":"lab:outside_domain","status":"rejected","attempts":3})
            s=app.snapshot()
            assert s["self_state_status"]=="ok"
            g=s["genome"]
            assert any(v["generation"]==g["generation"] for _,v in s["generations"])
            result=await app.chat("現在の世代と能力の獲得経緯を教えて")
            assert f"第{g['generation']}世代" in result and g["genome_id"][:12] in result
            assert "で採用" in result and "特定できません" not in result
            return result,g,s["identity"]
        finally: await app.close()
    report,g,identity=asyncio.run(prepare())
    async def use():
        app=EVA(tmp_path/"eva.db",tmp_path/"exp")
        try:
            assert app.snapshot()["identity"]==identity
            assert app.snapshot()["genome"]==g
            result=await app.chat("それはどう身につけた？")
            assert "で採用" in result
            result=await app.chat("得意なことではなく、苦手なこととその克服方法は？")
            assert "検証済みの継承能力：" not in result
            assert "lab:outside_domain" in result and "回帰" in result
        finally: await app.close()
    asyncio.run(use())


def test_missing_read_failure_and_model_delivery_are_distinct(tmp_path,monkeypatch):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"exp")
        try:
            s=app.store.self_state(history_limit=10)
            assert s["status"]=="ok"
            async def check(req):
                state=req.context["eva_self"]
                if app.settings["allow_remote_chat"]:
                    assert "not sent" in state["delivery_scope"] and "skills" not in state
                else:
                    assert state["delivery_scope"]=="local_only" and "skills" not in state
                assert state["generation"]==s["genome"]["generation"]
                return "了解しました。","stub"
            app._response=check
            await app.chat("おはよう")
            app.configure(allow_remote_chat=True)
            await app.chat("こんばんは")
            assert public_context({"status":"missing"})["status"]=="missing"
            assert public_context({"status":"read_error"})["status"]=="read_error"
            original=app.store.self_state
            monkeypatch.setattr(app.store,"self_state",lambda **_:{"status":"missing","section":"genome"})
            missing=await app.chat("今は何世代ですか？")
            assert "記録がありません" in missing
            monkeypatch.setattr(app.store,"self_state",lambda **_:{"status":"read_error","section":"genome"})
            error=await app.chat("今は何世代ですか？")
            assert "存在しないとは判断していません" in error
            monkeypatch.setattr(app.store,"self_state",original)
        finally: await app.close()
    asyncio.run(run())


def test_real_bad_hash_is_read_failure_not_missing(tmp_path):
    async def run():
        a=EVA(tmp_path/"eva.db",tmp_path/"exp")
        try:
            g=a.store.genome()
            a.store.put("genomes",g["genome_id"],{**g,"generation":g["generation"]+2})
            assert a.store.self_state()["status"]=="read_error"
            a.store.delete("genomes",g["genome_id"])
            assert a.store.self_state()["status"]=="missing"
            a.store.put("genomes",g["genome_id"],g)
        finally: await a.close()
    asyncio.run(run())


def test_topic_starvation_and_mixed_language_old_candidate(tmp_path):
    async def run():
        a=EVA(tmp_path/"eva.db",tmp_path/"exp")
        try:
            first=a.workspace.knowledge.concept("出版業界")
            second=a.workspace.knowledge.concept("液体の粘度")
            ev=a.store.emit(CognitiveEvent("research","research_result",{"text":"試験"}))
            for i in range(8):
                a.store.put("history",f"h{i}",{"kind":"thought","reward":.8,"gain":.4,"concept_ids":[first]})
            def candidate(cid,text,concept):
                c=ThoughtCandidate("Association",[ev],[concept],text,"thought",.8,.8,.1,.1,.9,id=cid,grounding=cid)
                a.store.put("thoughts",cid,asdict(c))
            candidate("mixed","出版业の数智化改革を調べる",second)
            candidate("frequent","出版業界をもう一度調べる",first)
            candidate("new","液体の粘度を比較する",second)
            assert foreign_prose("出版业の条件を比較する")
            assert japanese_prose("原文「出版业」には引用がある。")
            # v1.1.5 prefers coverage at equal sampled confidence, but never forbids a topic.
            import numpy as np
            class NeutralDraw:
                def multivariate_normal(self,*_):return np.zeros(12)
            a.workspace.bandit.random=NeutralDraw()
            assert a.workspace.choose({"thought"})[0]["id"]=="new"
            a.store.delete("thoughts","new")
            assert a.workspace.choose({"thought"})[0]["id"]=="frequent"
        finally: await a.close()
    asyncio.run(run())

def test_quoted_raw_source_stays_but_unlocalized_narration_is_not_promoted():
    assert source_language_carryover("数智化改革を比較します。", ["出版业数智化改革取得进展"])
    assert not source_language_carryover("出典には「数智化改革」とあります。", ["出版业数智化改革取得进展"])
    response=localized_reply("原文は「出版业」です。\n出版业の政策を評価しました。\n結論は保留します。")
    assert "「出版业」" in response and "結論は保留" in response
    assert "出版业の政策" not in response
