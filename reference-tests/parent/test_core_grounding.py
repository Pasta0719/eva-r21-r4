import asyncio
import json

import pytest

from eva.cognition import research_origin, session
from eva.cognition.skill_evidence import usage
from eva.kernel import CognitiveEvent, PRINCIPLE, digest
from eva.learning import Task
from test_cognition_session import app_for, assessment, import_file, server


@pytest.mark.parametrize("title,question,quote", [
    ("河川観測日報","上流と下流の河川水位が異なる条件は？","下流水位は朝だけ観測した"),
    ("照明透過記録","遮光板の厚さと照明透過率の関係は？","厚さと透過率を別日に記録した"),
])
def test_saved_research_origin_and_canonical_purpose_at_wire(tmp_path,title,question,quote):
    async def run():
        requests=[]
        url="https://example.invalid/source"
        body="測定記録の概要。\n"+quote+"。保管番号一番。"
        key=digest([url,body])
        def handler(req):
            wire=json.loads(req.content)
            packet=json.loads(wire["messages"][-1]["content"])
            requests.append(packet)
            identity=packet["current_eva"]
            assert identity["root_purpose"]["value"]==PRINCIPLE
            assert identity["root_purpose"]["not_an_activity_goal"]
            assert identity["identity_status"]=="ok"
            assert packet["session"]["origin_source_status"]=="available"
            assert packet["session"]["focus"]==question
            item=next(r for r in packet["sources"] if r["origin_witness"])
            assert item["file"]==title and item["line"]==2 and quote in item["text"]
            assert "教育業界の生成AI導入" not in json.dumps(packet,ensure_ascii=False)
            return server(assessment("wait",question=question,source=item["id"],quote=quote,
                missing="独立した同時観測がない",understanding="測定時刻と観測対象が暫定的に分かった。"))
        app,backend=await app_for(tmp_path,handler)
        try:
            app.store.episode("experiment","教育業界の生成AI導入",{"private":True})
            original={"title":title,"url":url,"body":body,"question":question,"question_evidence":quote}
            app.store.put("research_sources",key,original)
            app.store.emit(CognitiveEvent("research","research_followup",{"question":question,"source_ids":[key]},related_memory_ids=[key]))
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            assert len(requests)==1
            sid,row=session.rows(app.store)[0]
            assert row["state"]=="waiting"
            assert any(x["status"]=="provisional_grounded" for x in row["journal"])
            trace=app.store.get("operational","session_input:"+sid)
            assert trace["sent_to_provider"] and trace["sources"][0]["record_id"]==key
            assert trace["budget"]["wire_max_tokens"]>0
            app.store.put("research_sources",key,{**original,"body":"差し替え"})
            assert not session.origin_refs_for(app,row)
            assert research_origin.source(app.store,key) is None
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())


def test_normal_session_uses_independently_adopted_ranker_without_claiming_outcome(tmp_path):
    async def run():
        def handler(req):
            return server(assessment("wait"))
        app,backend=await app_for(tmp_path,handler)
        try:
            def examples(offset):
                return [([((i+offset)*(j+2)%31)/30 for j in range(12)], ((i+offset)*8%31)/30) for i in range(1,11)]
            change=await app.evolution.improve(Task("policy:activity_rank","候補の特性と観測報酬","nums","num",
                                                    examples(0),examples(15)))
            assert change["status"]=="adopted",change
            genome=app.store.genome()
            skill_id=genome["activity_policy"]["outcome_skill_id"]
            await import_file(app,tmp_path,"sound.txt","静かな室内における振動測定を記録した。")
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            _,row=session.rows(app.store)[0]
            receipt=row["dispatch_selection"]["skill_selection"]
            assert receipt["skill_id"]==skill_id and receipt["evaluated_count"]==1
            assert receipt["outcome_comparison"]=="not_measured"
            skill={**app.store.get("skills",skill_id),"id":skill_id}
            records=usage(app.store,genome,skill)
            assert records["bound"] and records["selections"][0]["used"]
            assert records["outcome_comparison"]=="not_measured"
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())


def test_followup_read_only_line_search_stays_in_its_research_scope(tmp_path):
    async def run():
        title,quote="拡散条件の公開資料","測定係数は表の下にある"
        seen=[]
        def handler(req):
            wire=json.loads(req.content)
            packet=json.loads(wire["messages"][-1]["content"])
            seen.append(packet)
            current=next(r for r in packet["sources"] if r["origin_witness"])
            if len(seen)==1:
                return server(assessment("recall",source=current["id"],quote=quote,
                    search_plan={"mode":"lines","scope":"documents","files":[title],"terms":[],"lines":[3,4]}))
            new=next(r for r in packet["sources"] if r["line"]==3 and r["end_line"]==4)
            assert "0.018" in new["text"]
            return server(assessment("finish",source=new["id"],quote="係数 0.018",
                    understanding="通常湿度での係数 0.018 を記録した。別条件への適用は未確認。"))
        app,backend=await app_for(tmp_path,handler)
        try:
            url="https://example.invalid/report"
            body=quote+"。\n補足。\n係数 0.018。\n通常湿度に限る。\n別の条件は未測定。"
            key=digest([url,body])
            app.store.put("research_sources",key,{"title":title,"url":url,"body":body,"question_evidence":quote})
            other=digest(["https://example.invalid/unrelated",body])
            app.store.put("research_sources",other,{"title":title,"url":"https://example.invalid/unrelated","body":body})
            app.store.emit(CognitiveEvent("research","research_followup",
                {"question":"湿度を固定した場合の拡散係数は？","source_ids":[key]},related_memory_ids=[key]))
            app.configure(background_reasoning=True)
            for _ in range(6):
                await app.tick(wait=True)
            sid,row=session.rows(app.store)[0]
            assert row["state"]=="finished",row
            assert len(seen)==2
            retrieved=next(e for e in row["journal"] if e["kind"]=="retrieval")
            assert {x["document_id"] for x in retrieved["retrieved"]}=={key}
            records=app.store.get("operational","session_input:"+sid)["sources"]
            assert {r["record_id"] for r in records}=={key}
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())
