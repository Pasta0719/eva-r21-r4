"""One real EVA workflow and store. Inference tests use pinned HTTP fixtures."""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from eva.app import EVA
from eva.cognition.context import acquire
from eva.cognition.experience_context import read_cards
from eva.cognition.semantic import PERSPECTIVES
from eva.evolution import initial_tasks
from eva.gui.observation import _experience_report, sample
from eva.kernel import now

MODEL="qwen4-35b-a3b"
QUESTIONS={
    "revision": ("最近の観測や検討で、あなたは何の見立てを改めた？",
                 "以前の自分の考えが変わったことはありますか？",
                 "このところあなたが何に取り組んでいたか聞かせて。"),
    "experiment": ("あなたが最近行った空白区切りの試験の結果は？",
                   "空白区切りの評価結果の記録をどう判定した？"),
    "acquisition": ("最近あなたが獲得した空白区切りの能力を教えて。",
                    "空白区切りの技能を身につけた経緯は何ですか？"),
}
TASKS={
    "revision":"最近の照度フィルターの仮説変更を検討して、結果の適用範囲を点検する。",
    "experiment":"最近の空白区切りの試験を点検し、判定の適用範囲を確認する。",
    "acquisition":"最近獲得した空白区切りの能力を点検し、適用範囲を確認する。",
}
TEXT={
    "revision":"照度フィルターは測定条件を揃えるという以前の見立てを、条件の不一致を根拠に訂正しました。",
    "experiment":"空白区切りのトークン数推定は隔離評価で合格しました。実運用の効果は示していません。",
    "acquisition":"空白区切りのトークン数推定は採用され、現在のDNAに継承されています。使用実績とは別です。",
}
TABLE={"revision":"inquiry_threads","experiment":"experiments","acquisition":"skills"}
STATUS={"revision":"provisional_revision","experiment":"measured_test","acquisition":"adopted"}


@pytest.mark.parametrize("kind",QUESTIONS)
def test_cross_consumer_after_reopen(tmp_path, kind):
    async def scenario():
        posts=[]
        wrong_once=False
        def mock(req):
            nonlocal wrong_once
            if req.method=="GET":
                return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
            body=json.loads(req.content)
            assert req.url.path=="/v1/chat/completions" and body["model"]==MODEL
            packet=json.loads(body["messages"][-1]["content"])
            posts.append(packet)
            if "question" in packet:
                match=next(r for r in packet["evidence"] if r["provider"]=="experience" and r["tag"]==kind)
                detail=json.loads(match["text"])
                assert detail["状態"]==STATUS[kind]
                assert "出版業界" not in json.dumps(packet,ensure_ascii=False)
                if kind=="revision":
                    assert detail["以前"]!=detail["変更後"] and detail["根拠"]=="filter_notes.txt:2"
                    output="変更の記録はありません。" if wrong_once else TEXT[kind]
                    wrong_once=False
                else:
                    output=TEXT[kind]
                reply={"summary":output,"citations":[match["id"]]}
            else:
                hits=[r for r in packet["evidence"] if STATUS[kind] in r["text"]]
                assert len(hits)==1 and hits[0]["id"].startswith("M"),packet
                assert "出版業界" not in json.dumps(packet,ensure_ascii=False)
                by_role={}
                for role in packet["role_tasks"]:
                    data={"idea":TEXT[kind],"question":"","action":PERSPECTIVES[role][1][0],
                          "evidence_ids":[hits[0]["id"]]}
                    if role=="Planning":
                        data["goal"]={"description":"","criterion":""}
                    by_role[role]=data
                reply={"frame":{"concepts":[],"relations":[]},"roles":by_role}
            payload=json.dumps(reply,ensure_ascii=False)
            if not body.get("stream"):
                return httpx.Response(200,json={"choices":[{"message":{"content":payload},"finish_reason":"stop"}]})
            frame={"choices":[{"delta":{"content":payload},"finish_reason":"stop"}]}
            return httpx.Response(200,text="data: "+json.dumps(frame)+"\n\ndata: [DONE]\n\n")

        def blocked(req):
            assert req.method!="POST", "pinned inference cannot use another backend"
            return httpx.Response(404)

        transports={"pinned":httpx.MockTransport(mock),"local-ollama":httpx.MockTransport(blocked),
                    "local-llama":httpx.MockTransport(blocked)}
        db,lab=tmp_path/"eva.db",tmp_path/"lab"
        app=EVA(db,lab,transports=transports)
        app.configure(background_reasoning=False,semantic_memory=False,initiative=False)
        legacy={"description":"出版業界の売上動向","status":"active","at":"2020-01-01T00:00:00+00:00"}
        app.store.put("goals","legacy-goal",legacy)
        app.store.episode("observation","以前の記憶",key="legacy-episode")
        if kind=="revision":
            docpath=tmp_path/"filter_notes.txt"
            docpath.write_text("フィルターを装着した。\n照度測定の条件は一致しなかった。\n",encoding="utf-8")
            original=await app.perception.import_file(docpath)
            rec=app.store.get("observed_documents",original)
            chunk=next(key for key,row in app.store.rows("document_chunks") if row["first_line"]<=2<=row["last_line"])
            inquiry={"id":"filter-check","question":"照度フィルターで条件が揃うか",
                "hypothesis":"照度フィルターを装着しても測定条件は一致しなかった。","state":"reviewed",
                "history":[{"at":now(),"request_id":"review-filter","hypothesis_updated":True,
                    "previous_hypothesis":"照度フィルターを装着すれば測定条件が揃う。",
                    "hypothesis":"照度フィルターを装着しても測定条件は一致しなかった。",
                    "result":{"status":"measured","kind":"literal_within_saved_window","consistent":False},
                    "evidence":[{"document_id":original,"chunk_id":chunk,"file":"filter_notes.txt","line":2,
                                  "end_line":2,"sha256":rec["sha256"]}]}]}
            app.store.put("inquiry_threads","filter-check",inquiry)
        else:
            evaluation=await app.evolution.improve(next(t for t in initial_tasks() if t.key=="lab:word-count"))
            assert evaluation["status"]=="adopted",evaluation
        await app._process_events()
        permissions=app.store.rows("permissions")
        identity=app.store.identity()
        genome=app.store.genome()
        await app.close()
        app=EVA(db,lab,transports=transports)
        try:
            app.registry.configure("compatible","http://127.0.0.1:8000/v1",key="pinned",schema_format="prompt")
            await app.registry.refresh()
            mid=next(k for k,row in app.store.rows("model_registry") if row["model_id"]==MODEL)
            pin={"routes":{"chat":mid,"think":mid},"auto":False}
            app.store.put("operational","inference",pin)
            assert app.store.identity()==identity and app.store.genome()==genome
            assert app.store.rows("permissions")==permissions
            assert app.store.get("episodes","legacy-episode")["text"]=="以前の記憶"
            selected=next(item for item in read_cards(app.store) if item["kind"]==kind)
            assert selected["refs"][0]["table"]==TABLE[kind]
            for i,question in enumerate(QUESTIONS[kind]):
                turn="experience-question-"+str(i)
                answer=await app.chat(question,turn_id=turn)
                assert TEXT[kind] in answer,answer
                receipt=app.store.get("experience_access",turn)
                r=next(x for x in receipt["references"] if x["id"]==selected["id"])
                assert r["cited"] and r["supplied"] and r["sources"]==selected["refs"]
            if kind=="revision":
                wrong_once=True
                answer=await app.chat(QUESTIONS[kind][0],turn_id="wrong-denial")
                assert "変更後" in answer and "一致しなかった" in answer,answer
                assert app.store.get("experience_access","wrong-denial")["mode"]=="record_excerpt_fallback"
                saved=app.store.get("inquiry_threads","filter-check")
                assert saved==inquiry
            app.configure(background_reasoning=True)
            event=app.workspace.observe(TASKS[kind],"fixture",metadata={"private":True})
            await app._process_events()
            receipt=app.store.get("experience_access","activity:"+event)
            assert receipt,posts
            assert any(r["kind"]==kind and r["id"]==selected["id"] and r["supplied"] and r["cited"]
                       for r in receipt["references"]), (receipt,app.store.get("events",event))
            fed=_experience_report(sample(app)["experience_access"])
            assert f"{TABLE[kind]}:{selected['refs'][0]['id']}" in fed and "入力あり／参照あり" in fed,fed
            if kind=="revision":
                assert "filter_notes.txt:2–2 [stored_range]" in fed and "SHA-256=" in fed
            assert app.store.get("operational","inference")==pin
            assert len(posts)==len(QUESTIONS[kind])+1+(kind=="revision"),posts
            sync=str([tuple(row) for row in app.store.db.execute("SELECT body FROM sync_events")])
            assert TEXT[kind] not in sync and selected["id"] not in sync
        finally:
            await app.close()
    asyncio.run(scenario())


def test_recent_recall_excludes_old_and_general_query_does_not_use_cards(tmp_path):
    async def run():
        app=EVA(tmp_path/"data.db",tmp_path/"lab")
        try:
            very_old=(datetime.now(timezone.utc)-timedelta(days=90)).isoformat()
            for k,stamp,topic in (("old",very_old,"書店の需要"),("new",now(),"潮位データの検査")):
                app.store.put("history",k,{"kind":"research","timestamp":stamp,"hypothesis":topic,"gain":.1})
            bundle=acquire(app,"このところあなたは何に取り組んでいますか？")
            assert {x["headline"] for x in bundle.meta["experiences"]}=={"潮位データの検査"}
            assert "experiences" not in acquire(app,"一般的に仮説とは何ですか？").meta
            from eva.kernel import CognitiveEvent
            event=CognitiveEvent("fixture","observation",{"text":"最近の潮位データの検査を再確認する。"}).record()
            assert not any(r["provider"]=="experience" for r in acquire(
                app,event["content"]["text"],mode="activity",event=event).rows)
        finally:
            await app.close()
    asyncio.run(run())


def test_observer_runtime_frame_renders_sources_and_does_not_infer(tmp_path):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    from eva.gui.observation import ObservationWindow
    from eva.memory import Store
    from eva.cognition.experience_context import card, receipt, ref

    qt=QApplication.instance() or QApplication([])
    bridge=SimpleNamespace(call=lambda *args:None)
    db=tmp_path/"eva.db"
    store=Store(db)
    viewer=ObservationWindow(bridge,db)
    try:
        row=card("revision","provisional_revision","inquiry_threads","source-revision",now(),"独立した訂正",{},
                 extra=[ref("observed_documents","source-file",file="fixture.json",line=3,end_line=5,
                            resolution="stored_range",sha256="f"*64)])
        receipt(store,"t","dialogue",[row],supplied=[row["id"]],cited=[row["id"]],mode="validated_model_answer")
        viewer.show()
        viewer.accept(sample(SimpleNamespace(store=store)))
        qt.processEvents()
        text=viewer.experience_access.toPlainText()
        assert "inquiry_threads:source-revision" in text and "fixture.json:3–5" in text
        assert "入力あり／参照あり" in text
    finally:
        viewer.close()
        store.db.close()


def test_update_exact_predecessor_without_rewriting_existing_state(tmp_path):
    import os, subprocess, sys, zipfile
    from pathlib import Path
    from update_install import update

    prior=os.environ.get("EVA_EXPERIENCE_BASELINE_ZIP")
    if not prior:
        pytest.skip("set EVA_EXPERIENCE_BASELINE_ZIP to the delivered Experience-Learning ZIP")
    with zipfile.ZipFile(prior) as z:
        z.extractall(tmp_path/"previous")
    appdir=tmp_path/"previous"/"EVA"
    data=appdir/"data"
    db=data/"eva.db"
    source=Path(__file__).resolve().parents[1]
    seed="""
import asyncio,sys
from pathlib import Path
from eva.app import EVA
from eva.evolution import initial_tasks
from eva.kernel import now
async def go():
    path=Path(sys.argv[1])
    a=EVA(path,path.parent/'lab')
    try:
        await a.evolution.improve(next(t for t in initial_tasks() if t.key=='lab:word-count'))
        a.store.episode('observation','以前の経験',key='predecessor-memory')
        a.store.put('operational','inference',{'auto':False,'routes':{'chat':'example-pinned','think':'example-pinned'}})
        a.store.put('permissions','synthetic-test-permission',{'allowed':False})
        a.store.put('inquiry_threads','past',{ 'question': '防水布の浸透', 'history':[
            {'hypothesis_updated':True,'at':now(),'previous_hypothesis':'防水布は完全に水を遮断する。',
             'hypothesis':'長時間の接触で水が浸透する。','request_id':'former-run'}]})
    finally:
        await a.close()
asyncio.run(go())
"""
    subprocess.run([sys.executable,"-B","-c",seed,str(db)],cwd=appdir,check=True)
    import sqlite3
    def snapshot(path):
        with sqlite3.connect(path) as c:
            return {table:c.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall() for table in
                    ("identity","genomes","skills","generation_history","episodes","permissions","operational","inquiry_threads")}
    before=snapshot(db)
    assert before["skills"] and before["inquiry_threads"]
    backup=update(source,appdir,data,require_existing_db=True)
    assert snapshot(db)==snapshot(backup/"eva.db")==before
    verify="""
import sys
from pathlib import Path
from eva.memory import Store
from eva.cognition.experience_context import select
s=Store(Path(sys.argv[1]))
cards,_=select(s,'最近自分の仮説を見直したことはある？',mode='dialogue')
assert cards and cards[0]['refs'][0]['id']=='past'
assert s.get('operational','inference')['auto'] is False
assert s.db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
s.db.close()
"""
    subprocess.run([sys.executable,"-B","-c",verify,str(db)],cwd=appdir,check=True)
    assert snapshot(db)==before
