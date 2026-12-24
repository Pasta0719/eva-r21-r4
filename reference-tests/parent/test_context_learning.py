"""Exercise the ordinary GUI scheduler's memory and local learning boundaries."""
import asyncio
import csv
import io
import json

import pytest

from eva.cognition import session
from eva.cognition.resolution_retrieval import search
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server
from test_resource_recovery import setup, sample


def plan(mode, files, terms=(), lines=None):
    return assessment("recall",search_plan={"mode":mode,"scope":"documents",
        "files":files,"terms":list(terms),**({"lines":lines} if lines else {})})


@pytest.mark.parametrize("high_gpu",[False,True])
def test_context_and_cross_document_comparison_in_normal_scheduler(tmp_path,high_gpu):
    async def go():
        buffer = [f"記録 {i:03d} " + "定点記録 " * 7 for i in range(1,101)]
        buffer[69]="基準器: 銅色の計器。"
        buffer[89]="潮位の補正値は +0.37 m。"
        buffer[90]="測定条件: 干潮時のみ有効。"
        calls=[]
        def respond(req):
            data=json.loads(req.content)
            assert data["model"]=="qwen4-35b-a3b"
            p=json.loads(data["messages"][-1]["content"])
            if p["session"]["focus"]!="あらまし.txt":
                return server(assessment("wait"))
            calls.append(p)
            if len(calls)==1:
                return server(plan("compare",["甲.txt","乙.txt"],["基準器","別水位"]))
            if len(calls)==2:
                a=next(x for x in p["sources"] if "基準器" in x["text"])
                b=next(x for x in p["sources"] if "別水位" in x["text"])
                v=plan("lines",["甲.txt"],lines=[89,91])
                v.update(source=a["id"],quote="銅色の計器",understanding="基準器が特定できた。補正条件は周辺行を確認する。")
                v["comparison_sources"]=[{"source":b["id"],"quote":"満潮時の記録。"}]
                return server(v)
            a=next(x for x in p["sources"] if x["line"]==89 and x["end_line"]==91)
            assert a["text"]=="\n".join(buffer[88:91])+"\n"
            return server(assessment("finish",source=a["id"],quote="干潮時のみ有効",
                                     understanding="補正値は +0.37 m だが干潮時に限る。",missing=""))
        app,b=await (setup if high_gpu else app_for)(tmp_path,respond)
        try:
            await import_file(app,tmp_path,"あらまし.txt","補正条件の不足を確かめる。")
            await import_file(app,tmp_path,"甲.txt","\n".join(buffer)+"\n")
            await import_file(app,tmp_path,"乙.txt","別水位: 満潮時の記録。")
            app.configure(background_reasoning=True)
            for _ in range(24):
                await app.tick(wait=True)
            r=next(r for _,r in session.rows(app.store) if r["seed"]["label"]=="あらまし.txt")
            assert r["state"]=="finished"
            results=[e for e in r["journal"] if e["kind"]=="retrieval"]
            assert results[0]["search"]["comparison_covered_terms"]==["別水位","基準器"]
            assert results[1]["conditions"]["lines"]==[89,91]
            assessments=[e for e in r["journal"] if e["kind"]=="retrieval_assessment"]
            assert len(assessments)==2 and all(e["status"]=="quote_bound_interpretation_provisional" for e in assessments)
            assert assessments[0]["comparison_sources"][0]["provenance"]["ref"]["file"]=="乙.txt"
            assert not app.store.rows("knowledge_claims")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_exact_range_across_chunk_boundary_and_scoped_visibility(tmp_path):
    async def go():
        app,b=await app_for(tmp_path,lambda _:server(assessment("wait")))
        try:
            await import_file(app,tmp_path,"log.txt","".join(f"{i:03d} "+("x"*95)+"\n" for i in range(1,50)))
            key,d=next((k,r) for k,r in app.store.rows("observed_documents") if r["filename"]=="log.txt")
            args={"terms":[],"scope":"documents","files":["log.txt"],"mode":"lines","lines":[24,25]}
            refs,_,trace=search(app,"","",[],[],[],conditions=args)
            assert [(r["line"],r["end_line"]) for r in refs]==[(24,24),(25,25)]
            assert all(app.inquiry_threads.extract(r)==r for r in refs)
            assert not trace.get("omitted_matching_windows")
            app.store.put("observed_documents",key,{**d,"cognition_reply_request":"another-session"})
            assert not search(app,"","",[],[],[],conditions=args)[0]
            assert search(app,"","",[],[],refs,conditions=args)[0]==refs
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def csv_data(split,items,dataset="bridge-register"):
    f=io.StringIO(newline="")
    w=csv.writer(f)
    w.writerow(["eva-observed-examples/1",dataset,split,"text","text","橋の台帳照合","空白除去と小文字化"])
    w.writerow(["input"] if split=="replay" else ["input","expected"])
    w.writerows([[json.dumps(x) for x in row] for row in items])
    return f.getvalue()


@pytest.mark.parametrize(("high_gpu","with_dialogue"),[(False,False),(True,False),(False,True)])
def test_prepared_learning_resumes_for_admitted_csv_holdout_then_uses_real_dsl(tmp_path,high_gpu,with_dialogue):
    async def go():
        asked=False
        def respond(req):
            nonlocal asked
            p=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if "evidence" in p:
                return server({"summary":"橋の台帳照合に使う報告を受け取りました。独立した評価はまだです。",
                               "citations":[p["evidence"][0]["id"]]})
            stage=p["cognition_stage"]
            if stage=="learn":
                assert len(p["datasets"])==1
                return server({"dataset":p["datasets"][0]["id"]})
            if stage=="calculate":
                arg=next(v["ref"] for v in p["variables"] if v["ref"].endswith(".sample"))
                return server({"steps":[{"op":p["skills"][-1]["id"],"args":[arg]}]})
            if p["session"]["focus"]!="bridge.json":
                return server(assessment("wait"))
            if any(x["kind"]=="measured_result" for x in p["recent_outcomes"]):
                return server(assessment("finish"))
            if any(x["kind"]=="skill_result" for x in p["recent_outcomes"]):
                return server(assessment("calculate",calculation_goal="保有能力で橋名を正規化する"))
            if p.get("learning_preparation"):
                if p["evaluation_examples_available"]:
                    return server(assessment("learn",missing="橋名表記の標準化を検証"))
                if with_dialogue and not asked:
                    asked=True
                    return server(assessment("ask",question="橋の台帳照合の資料をどう集めるか",
                        human_message="橋の台帳照合の資料をお持ちですか",missing="独立資料の所在"))
                return server(assessment("wait",reason="独立資料を待つ",
                    hypothesis="橋の台帳照合は別に保管された事例で確認する" if with_dialogue else ""))
            s=p["sources"][0]
            assert "prepare_learning" in p["available_actions"] and "learn" not in p["available_actions"]
            return server(assessment("prepare_learning",source=s["id"],quote="bridge",
                missing="橋名表記のばらつきを再利用可能な処理で統一したい",
                learning_task={"dataset":"bridge-register","operation":"橋の台帳名を統一",
                    # Current prepare_learning contract: criterion is the
                    # authorized operation triple, not a scoring prose
                    # description (that lives in collection/missing).
                    "criterion":"空白除去と小文字化","input_type":"text","output_type":"text",
                    "collection":"既存台帳から訓練用と検証用を分け、独立の担当者が正解を確認する"}))
        app,b=await (setup if high_gpu else app_for)(tmp_path,respond)
        try:
            await import_file(app,tmp_path,"bridge.json",'{"sample":" Central bridge "}')
            app.configure(background_reasoning=True,initiative=with_dialogue)
            for _ in range(5):
                await app.tick(wait=True)
            sid,r=session.rows(app.store)[0]
            if with_dialogue:
                assert r["state"]=="waiting_for_human"
                await app.chat("橋の台帳照合の資料は別の担当者が保存しています。",turn_id="bridge-natural")
                assert app.store.get("operational",sid)["state"]=="ready"
                for _ in range(5):
                    await app.tick(wait=True)
                r=app.store.get("operational",sid)
                assert any(e.get("turn_id")=="bridge-natural" and e["status"]=="reported_not_verified" for e in r["journal"])
                assert "別に保管" in r["reasoning"]["hypothesis"]
            assert r["state"]=="waiting" and r["learning_preparation"]["dataset"]=="bridge-register"
            assert not app.store.rows("experiments")
            ident=app.store.identity()["id"]
            genome=app.store.genome()
            app.configure(background_reasoning=False)
            await import_file(app,tmp_path,"training.csv",csv_data("training",[[f" {word.upper()} ",word] for word in ("span","arch","beam","cable")]))
            await import_file(app,tmp_path,"bad.csv",csv_data("holdout",[[" SPAN ","span"]]))
            await import_file(app,tmp_path,"replay.csv",csv_data("replay",[[" Delta "]]))
            app.configure(background_reasoning=True)
            for _ in range(10):
                await app.tick(wait=True)
            assert not app.store.rows("experiments") and app.store.genome()==genome
            # The model cannot manufacture a replacement evaluator: keep previously
            # admitted bad data under its original separate dataset revision.
            doc_id,bad=next((k,d) for k,d in app.store.rows("observed_documents") if d["filename"]=="bad.csv")
            app.store.put("observed_documents",doc_id,{**bad,"manual_selection":False})
            app.configure(background_reasoning=False)
            await import_file(app,tmp_path,"verified.csv",csv_data("holdout",[[f" {word.upper()} ",word] for word in ("deck","rail","north","south")]))
            app.configure(background_reasoning=True)
            if high_gpu:
                for _ in range(20):
                    await app.tick(wait=True)
                    pending=app.store.get("operational",sid)
                    if pending["stage"]=="learn":
                        break
                assert pending["stage"]=="learn"
                assert not app.store.rows("experiments")
                for _ in range(2): sample(app,free=.15)
                for _ in range(3): await app.tick(wait=True)
                assert app.store.get("operational",sid)==pending and not app.store.rows("experiments")
                for _ in range(2): sample(app)
            for _ in range(20):
                await app.tick(wait=True)
            r=app.store.get("operational",sid)
            assert r["state"]=="finished",[(e["kind"],e["status"]) for e in r["journal"]]
            assert any(e["status"]=="eligible_evaluation_sources_arrived" for e in r["journal"])
            gain=next(e for e in r["journal"] if e["kind"]=="skill_result")
            assert any(x["passed"] and x["repeatable"] for x in gain["evaluation"])
            result=next(e for e in r["journal"] if e["kind"]=="measured_result")
            assert result["outputs"]==["central bridge"] and result["skill_ids"]==gain["skill_ids"]
            interests=[app.store.get("interests",k,{}) for k in r["specialist_context"]["direct"]]
            assert any(item.get("learning_evidence",{}).get("transfer") for item in interests)
            assert r["dispatch_selection"]["specialist_comparison"]["scope"]=="same_candidates_same_draw"
            assert app.store.identity()["id"]==ident
            assert not app.store.rows("knowledge_claims")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())
