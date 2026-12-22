"""Ordinary session admission with real SQLite/index; only provider output mocked."""
import asyncio
import json

import pytest

from eva.cognition import center, session
from eva.cognition.observation_review import _source
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


QUESTION = "出荷時に保冷庫の平均温度はどう変化しましたか？"


def responder(recorded):
    def handle(req):
        packet = json.loads(json.loads(req.content)["messages"][-1]["content"])
        recorded.append(packet)
        return server(assessment("wait", question=QUESTION, reason="独立した記録はまだない"))
    return handle


async def document(app, root, name, source):
    await import_file(app, root, name, source)
    key, doc = app.store.rows("observed_documents", 1, filename=name)[0]
    center._seen(app.store,"observed_documents",key,reason="previously_processed")
    return app.inquiry_threads.extract(next(iter(_source(app.store,doc))))


def candidate(app, key, refs, state="candidate", **extra):
    app.inquiry_threads._put({"id":key, "question":QUESTION, "refs":refs, "history":[],
                              "hypothesis":"出荷時の冷却に差がある", **extra}, state)


@pytest.mark.parametrize("mode", ["claimed", "resolved", "stale"])
def test_real_review_handoff_survives_older_than_window_and_reopen(tmp_path, mode):
    async def go():
        requests=[]
        app,b=await app_for(tmp_path,responder(requests))
        try:
            ref=await document(app,tmp_path,"samples.txt","出荷前の保冷庫の平均温度は5度です。")
            doc_id=ref["document_id"]
            app.inquiry_threads.handoff({"id":"review-A","state":"reviewed",
                "artifacts":{"question":{"status":"provisional","text":QUESTION,"refs":[ref]}}})
            key=app.store.get("observation_reviews","review-A")["inquiry_id"]
            assert key
            for i in range(83):
                other=f"newer-{i:03}"
                candidate(app,other,[{**ref,"sha256":"0"*64}] if mode=="stale" else [ref],
                          "closed" if mode=="resolved" else "candidate")
                if mode=="claimed":
                    center._seen(app.store,"inquiry_threads",other,turn="previously_handled")
            app.store.db.execute("UPDATE inquiry_threads SET updated='2000-01-01T00:00:00Z' WHERE id=?",(key,))
            app.store.db.execute("UPDATE inquiry_threads SET updated='2001-01-01T00:00:00Z' WHERE id<>?",(key,))
            before=app.store.genome()
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            if mode=="stale":
                assert not requests
            else:
                assert len(requests)==1
        finally:
            await app.close()
            await b.close()
        for _ in range(2):
            app,b=await app_for(tmp_path,responder(requests))
            try:
                app.configure(background_reasoning=True)
                await app.tick(wait=True)
            finally:
                await app.close()
                await b.close()
        app,b=await app_for(tmp_path,responder(requests))
        try:
            assert len(requests)==1
            assert requests[0]["session"]["origin_record_id"]==key
            assert requests[0]["sources"][0]["file"]=="samples.txt"
            sid,row=session.rows(app.store)[0]
            assert row["state"]=="waiting"
            assert row["specialist_context"]["source_ids"]==[doc_id]
            assert app.store.get("operational","center-seen:inquiry_threads:"+key)["turn"]==sid
            app.configure(background_reasoning=True)
            for _ in range(9):
                await app.tick(wait=True)
            assert len(requests)==1 and app.store.genome()==before
            assert len(session.rows(app.store))==1
            assert not any("inquiry-admission:" in k for k, in app.store.db.execute("SELECT row_id FROM sync_events"))
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


@pytest.mark.parametrize("way",["original","linked","mixed","review"])
def test_other_request_attachment_cannot_supply_evidence_to_legacy_question(tmp_path,way):
    async def go():
        calls=[]
        app,b=await app_for(tmp_path,responder(calls))
        try:
            raw=await document(app,tmp_path,"other.txt","私有の記録：内輪でのみ照合")
            key=raw["document_id"]
            doc=app.store.get("observed_documents",key)
            app.store.put("observed_documents",key,{**doc,"cognition_reply_request":"unrelated"})
            valid=await document(app,tmp_path,"legal.txt","新しい対照記録：ケース番号1837")
            if way=="review":
                app.store.put("observation_reviews","subject",{
                    "id":"subject","state":"reviewed","sources":{"primary":raw},"artifacts":{}})
            refs=[raw] if way=="original" else ([valid] if way=="mixed" else [])
            history=[{"evidence":[raw]}] if way in {"mixed","linked"} else []
            candidate(app,"thread",refs,history=history,review_id="subject")
            app.configure(background_reasoning=True)
            for _ in range(3):
                await app.tick(wait=True)
            if way=="mixed":
                assert len(calls)==1
                assert [x["file"] for x in calls[0]["sources"]]==["legal.txt"]
                assert all(x["document_id"]==valid["document_id"] for x in session.rows(app.store)[0][1]["refs"])
            else:
                assert not calls and not session.rows(app.store)
            assert "私有の記録" not in json.dumps(calls,ensure_ascii=False)
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_idle_drain_is_not_researched_and_updated_source_is_reconsidered(tmp_path,monkeypatch):
    async def go():
        calls=[]
        app,b=await app_for(tmp_path,responder(calls))
        try:
            ref=await document(app,tmp_path,"readings.txt","初回観測の平均記録は4.5度。")
            key=ref["document_id"]
            original=app.store.get("observed_documents",key)
            app.store.put("observed_documents",key,{**original,"status":"processing"})
            for i in range(48):
                candidate(app,"other"+str(i),[{**ref,"sha256":"x"}])
            candidate(app,"pending",[ref])
            snapshots=[(k,r) for k,r in app.store.rows("inquiry_threads")]
            app.configure(background_reasoning=True)
            checked=[]
            resolve=app.inquiry_threads.extract
            def count(r):
                checked.append(r)
                return resolve(r)
            monkeypatch.setattr(app.inquiry_threads,"extract",count)
            for _ in range(2):
                n=len(checked)
                await app.tick(wait=True)
                assert 0<len(checked)-n<=40
            assert len(checked)==49 and not calls
            for _ in range(6):
                await app.tick(wait=True)
            assert len(checked)==49 and not calls
            assert not app.store.get("operational","center-seen:inquiry_threads:pending")
            app.store.put("observed_documents",key,original)
            for _ in range(5):
                await app.tick(wait=True)
            assert len(calls)==1 and calls[0]["session"]["origin_record_id"]=="pending"
            assert snapshots==app.store.rows("inquiry_threads")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_stale_and_missing_fragments_do_not_shadow_live_or_authorize_scoped_ref(tmp_path):
    async def go():
        calls=[]
        app,b=await app_for(tmp_path,responder(calls))
        try:
            raw=await document(app,tmp_path,"scoped.txt","別の依頼専用の資料。")
            doc=app.store.get("observed_documents",raw["document_id"])
            app.store.put("observed_documents",doc["id"],{**doc,"cognition_reply_request":"other"})
            valid=await document(app,tmp_path,"open.txt","保冷庫内の対照記録。")
            candidate(app,"unrelated",[],history=[{"evidence":[{**raw,"origin":"stored_public_research"}]}])
            candidate(app,"runnable",[None, {**valid,"sha256":"wrong"},valid],history=[None])
            app.store.put("observation_reviews","damaged",{"state":"reviewed",
                "sources":{"first":{"document_id":["not-a-key"]}},"artifacts":{"question":None}})
            candidate(app,"malformed",{"not":"list"},history=[None,{"evidence":[None]}],review_id="damaged")
            app.configure(background_reasoning=True)
            for _ in range(4):
                await app.tick(wait=True)
            assert len(calls)==1 and calls[0]["session"]["origin_record_id"]=="runnable"
            assert [r["file"] for r in calls[0]["sources"]]==["open.txt"]
            assert not app.store.get("operational","center-seen:inquiry_threads:unrelated")
            assert not app.store.get("operational","center-seen:inquiry_threads:malformed")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_advancing_catalogue_does_not_reset_unfinished_scan(tmp_path):
    async def go():
        calls=[]
        app,b=await app_for(tmp_path,responder(calls))
        try:
            valid=await document(app,tmp_path,"signal.txt","水位は点検後に4cm変わった。")
            candidate(app,"target",[valid])
            for i in range(94):
                candidate(app,"stale-"+str(i),[{**valid,"sha256":"stale"}])
            app.configure(background_reasoning=True)
            for i in range(6):
                candidate(app,"arriving-"+str(i),[None])
                await app.tick(wait=True)
                if i==2:
                    assert len(calls)==1
            assert len(calls)==1 and calls[0]["session"]["origin_record_id"]=="target"
            assert app.store.get("operational","center-seen:inquiry_threads:target")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


@pytest.mark.parametrize("bad",["record_id","missing_event","missing_ref","other_scope","stale_hash"])
def test_reply_after_reopen_does_not_bypass_receipt_via_journal(tmp_path,bad):
    async def go():
        packets=[]
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            packets.append(packet)
            if len(packets)==1:
                return server(assessment("ask",question=QUESTION,human_message="記録原本はありますか？"))
            return server(assessment("wait",reason="有効な添付の確認が必要です。"))
        app,b=await app_for(tmp_path,handler)
        marker="owner-log-marker-277"
        try:
            await import_file(app,tmp_path,"prompt.txt","出荷時の保冷記録は担当者に確認する。")
            app.configure(background_reasoning=True,initiative=True)
            await app.tick(wait=True)
            sid,row=session.dialogue_threads(app.store)[0]
            path=tmp_path/"inventory.txt"
            path.write_text(marker,encoding="utf-8")
            await app.attach_cognition_reply(sid.split(":",1)[1],path)
            row=app.store.get("operational",sid)
            entry=next(x for x in row["journal"] if x["kind"]=="human_reply")
            assert session.attachment_refs(app,row)
            ref=entry["attached_refs"][0]
            if bad=="record_id":
                ref["document_id"]=["not-an-id"]
            elif bad=="missing_event":
                del entry["event_id"]
            elif bad=="missing_ref":
                entry["attached_refs"]=[None]
            elif bad=="other_scope":
                key=ref["document_id"]
                doc=app.store.get("observed_documents",key)
                app.store.put("observed_documents",key,{**doc,"cognition_reply_request":"other"})
            elif bad=="stale_hash":
                key=entry["event_id"]
                event=app.store.get("events",key)
                event["content"]["attachment"]["sha256"]="0"*64
                app.store.put("events",key,event)
            app.store.put("operational",sid,row)
        finally:
            await app.close()
            await b.close()
        app,b=await app_for(tmp_path,handler)
        try:
            app.configure(background_reasoning=True,initiative=True)
            await app.tick(wait=True)
            assert len(packets)==2
            assert packets[-1]["human_reply"]["status"]=="attachment_reference_unavailable"
            assert marker not in json.dumps(packets,ensure_ascii=False)
            assert not session.attachment_refs(app,app.store.get("operational",sid))
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_own_reply_subsequent_span_stays_bound_to_original_request(tmp_path):
    async def go():
        packets=[]
        marker="補正後は19.2度。"
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            packets.append(packet)
            if len(packets)==1:
                return server(assessment("ask",question=QUESTION,human_message="測定記録はありますか？"))
            if len(packets)==2:
                assert not any(marker in x["text"] for x in packet["sources"])
                original=next(x for x in packet["sources"] if x["id"].startswith("A"))
                return server(assessment("recall",source=original["id"],quote=original["text"][:14],
                     attachment_inspection="記録の末尾も必要。",search_plan={"scope":"documents","files":["log.txt"],
                     "mode":"lines","lines":[180,180],"terms":[]}))
            source=next((x for x in packet["sources"] if marker in x["text"]),None)
            if source:
                return server(assessment("finish",source=source["id"],quote=marker,understanding="補正後の温度は記録済み。"))
            return server(assessment("wait"))
        app,b=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"measure.txt","温度の記録は別紙を参照する。")
            app.configure(background_reasoning=True,initiative=True)
            await app.tick(wait=True)
            sid,row=session.dialogue_threads(app.store)[0]
            path=tmp_path/"log.txt"
            path.write_text("".join("測定記録"+str(i)+" 未処理の測定値"*6+"\n" for i in range(1,180))+marker+"\n",
                            encoding="utf-8")
            await app.attach_cognition_reply(sid.split(":",1)[1],path)
            for _ in range(4):
                await app.tick(wait=True)
            row=app.store.get("operational",sid)
            assert any(x["kind"]=="retrieval" and x.get("retrieved") for x in row["journal"])
            assert any(marker in x["text"] for x in packets[2]["sources"])
            assert row["state"]=="finished"
            assert any(x["kind"]=="retrieval_assessment" and x["status"]=="quote_bound_interpretation_provisional"
                       for x in row["journal"])
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_invalid_historical_journal_status_does_not_obstruct_other_work(tmp_path):
    async def go():
        seen=[]
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            seen.append(packet["session"]["focus"])
            if len(seen)==1:
                return server(assessment("ask",question=QUESTION,human_message="配達結果はありますか？"))
            return server(assessment("finish"))
        app,b=await app_for(tmp_path,handler)
        try:
            await import_file(app,tmp_path,"first.txt","冷蔵用品の配達は完了したか。")
            app.configure(background_reasoning=True,initiative=True)
            await app.tick(wait=True)
            sid,_=session.dialogue_threads(app.store)[0]
            session.human_reply(app,sid.split(":",1)[1],"まだ配達結果は不明です。")
            await app.tick(wait=True)
            old=app.store.get("operational",sid)
            assert old["state"]=="finished"
            next(x for x in old["journal"] if x["kind"]=="human_reply").pop("status")
            app.store.put("operational",sid,old)
            await import_file(app,tmp_path,"second.txt","気象観測で降水量の単位を確認する。")
            await app.tick(wait=True)
            assert seen==["first.txt","first.txt","second.txt"]
            assert any(m["kind"]=="human_notice" for _,m in session.visible_memory(app.store))
            assert not any(m["kind"]=="human_reply" for _,m in session.visible_memory(app.store))
            assert app.store.get("operational",sid)["journal"]==old["journal"]
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())
