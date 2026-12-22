"""Ordinary controller and chat through mock local model and mock web transport."""
import asyncio
import json

import httpx
import pytest

from eva.app import EVA
from eva.cognition import resumption, session
from eva.kernel import CognitiveEvent, digest
from test_cognition_session import assessment
from test_inquiry_phases import server
from test_prompt_budget import attach


def test_public_research_normal_routes_and_boundary(tmp_path):
    async def go():
        calls, outgoing = [], []
        topic = "地中熱交換器 伝熱 砂層"
        unrelated = "渓流に生息する昆虫 標本"
        private = "PRIVATE-MARKER-0619"
        def mock_model(req):
            body = json.loads(req.content)
            try:
                packet = json.loads(body["messages"][-1]["content"])
            except json.JSONDecodeError:
                payload=next(m["content"].split("\n",1)[1] for m in body["messages"]
                             if m["role"]=="system" and "参照データ" in m["content"])
                calls.append(json.loads(payload))
                return server("公開情報を条件付きで調査できます。")
            calls.append(packet)
            if "available_actions" in packet:
                action = "public" if "public" in packet["available_actions"] else "wait"
                if any(x.get("kind") == "public_result" for x in packet.get("recent_outcomes", [])):
                    action = "finish"
                return server(assessment(action, question=topic, missing="公開論文の観測値が不足"))
            if "quotation" in packet:
                return server({"claims":[],"concepts":[],"relations":[],"question":"","question_evidence":""})
            return server({"summary":"公開情報を条件付きで調査できます。","citations":[]})
        def mock_web(req):
            outgoing.append(req.url)
            return httpx.Response(200, json={"query":{"pages":[]}, "message":{"items":[{
                "title":["Ground heat exchange"], "DOI":"10.9999/test",
                "abstract":"A field study reports distinct transfer rates across two soil layers."
            }]}})
        app = EVA(tmp_path/"e.db",tmp_path/"lab",research_transport=httpx.MockTransport(mock_web))
        backend = attach(app, mock_model,maximum=6144)
        try:
            app.resources.pressure=lambda *_:.1
            app.configure(initiative=False,semantic_memory=False,background_reasoning=False)
            web={"enabled":True,"wikimedia_contact":"private-contact@example.invalid"}
            with pytest.raises(PermissionError):
                app.research.set_public_topic(topic,approved=True)
            app.store.put("permissions","web",web)
            await app.chat(f"公開資料の調査を許可します。{private}について調べられますか？")
            [dialogue]=[p for p in calls if "eva_self" in p]
            info=dialogue["eva_self"]["public_research"]
            assert info["enabled"] and "Crossref" in info["providers_configured"]
            assert "private-contact@" not in str(dialogue)
            assert not resumption.recover_public(app,preview=True,include_owner=True) and not outgoing
            before = app.store.db.execute("SELECT coalesce(max(sequence),0) FROM sync_events").fetchone()[0]
            topic_key=app.research.set_public_topic(topic,approved=True)
            revision=app.store.get("permissions",topic_key)["revision"]
            app.research.set_public_topic(unrelated,approved=True)
            # Use the same app scheduler as GUI. It must run eligible work even
            # if a distinct registered topic precedes it in the queue.
            local=session.new(app,{"table":"test_document","record":"private-seed","content":"private-digest",
                     "label":f"{topic} {private}","experience":private,"refs":[],"depth":0})
            app.configure(background_reasoning=True)
            for _ in range(10):
                await app.tick(wait=True)
                if outgoing:
                    break
            selected=next(p for p in calls if "approved_public_topic" in p)
            assert selected["approved_public_topic"] == topic
            assert selected["current_eva"]["public_research"]["session_state"]=="available"
            assert len(outgoing)==2
            assert {url.params.get("gsrsearch") or url.params.get("query.bibliographic") for url in outgoing} == {topic}
            assert all(private not in str(url) and unrelated not in str(url) for url in outgoing)
            local=app.store.get("operational",local["id"])
            assert any(x.get("status")=="public_retrieved_not_local_proof" and x.get("source_ids")
                       for x in local["journal"])
            assert any(r.get("origin")=="stored_public_research" and "two soil layers" in r.get("text","")
                       for r in local["refs"])
            assert app.research.capability_status()["state"]=="cooldown"
            leaks = app.store.db.execute("SELECT table_name FROM sync_events WHERE sequence > ? "
                                         "AND (body LIKE ? OR body LIKE ?)",
                                         (before, "%" + topic + "%", "%" + revision + "%")).fetchall()
            assert not leaks, [r["table_name"] for r in leaks]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


@pytest.mark.parametrize("revoke", ["topic", "web"])
def test_pending_public_authority_is_rechecked_before_provider_request(tmp_path,revoke):
    async def go():
        sent=[]
        app=EVA(tmp_path/"r.db",tmp_path/"lab",research_transport=httpx.MockTransport(
            lambda req: sent.append(req) or httpx.Response(200,json={})))
        topic="浅海堆積物の粒度分布"
        backend=attach(app,lambda req: server(assessment("public",question=topic)),maximum=6144)
        try:
            app.resources.pressure=lambda *_:.1
            app.configure(initiative=False,semantic_memory=False,background_reasoning=True)
            app.store.put("permissions","web",{"enabled":True})
            app.research.set_public_topic(topic,approved=True)
            for _ in range(6):
                await app.tick(wait=True)
                if rows:=session.rows(app.store):
                    if rows[0][1]["stage"]=="public":
                        break
            [(sid,row)]=session.rows(app.store)
            assert row["stage"]=="public" and row["seed"]["table"]=="public" and not sent
            if revoke=="web":
                app.store.put("permissions","web",{"enabled":False})
            else:
                app.research.set_public_topic(topic,approved=False)
            await app.tick(wait=True)
            assert not sent
            assert any(x.get("status")=="public_authority_changed" for x in app.store.get("operational",sid)["journal"])
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_arxiv_public_followup_requires_opt_in_and_nonprivate_source(tmp_path):
    async def go():
        app=EVA(tmp_path/"a.db",tmp_path/"lab")
        try:
            q="高分子の熱伝導率はどう変わるか"
            exact="高分子の熱伝導率は構造と温度に依存する。"
            sid=digest(["https://arxiv.org/abs/2601.00001",exact])
            claim=app.workspace.knowledge.claim("高分子","熱伝導率","構造と温度に依存",
                        evidence=exact,kind="fact",confidence=.6,provenance={"source_id":sid},compare=False)
            source={"url":"https://arxiv.org/abs/2601.00001","provider":"arXiv","body":exact,
                    "question":q,"claim_ids":[claim]}
            app.store.put("research_sources",sid,source)
            eid=app.store.emit(CognitiveEvent("research","research_followup",{"question":q,"claim_ids":[claim]},
                    related_memory_ids=[sid],provenance={"private":False}))
            app.store.put("events",eid,{**app.store.get("events",eid),"status":"processed"})
            app.store.put("permissions","web",{"enabled":True})
            assert not resumption.recover_public(app,preview=True,include_owner=True)
            app.store.put("permissions","web",{"enabled":True,"arxiv":True})
            assert resumption.recover_public(app,preview=True,include_owner=True)["public_excerpt"]=="高分子 熱伝導率"
            app.store.put("research_sources",sid,{**source,"private":True})
            assert not resumption.recover_public(app,preview=True,include_owner=True)
        finally:
            await app.close()
    asyncio.run(go())


def test_crossref_no_match_is_not_provider_failure(tmp_path):
    async def go():
        sent=[]
        app=EVA(tmp_path/"c.db",tmp_path/"lab",research_transport=httpx.MockTransport(
            lambda req: sent.append(req.url) or httpx.Response(200,json={"message":{"items":[]}})))
        try:
            app.store.put("permissions","web",{"enabled":True,"wikimedia_contact":"ASCIIではない"})
            assert app.research.capability_status()["providers_configured"]==["Crossref"]
            result=await app.research.investigate("浅海堆積物",manual=True)
            assert len(sent)==1 and sent[0].host=="api.crossref.org"
            assert not result["sources"] and not result["provider_errors"]
        finally:
            await app.close()
    asyncio.run(go())


def test_topic_revoked_during_address_validation_stops_http(tmp_path,monkeypatch):
    async def go():
        import eva.research as research
        topic="公開済み海岸断面観測"
        sent=[]
        app=EVA(tmp_path/"r.db",tmp_path/"lab",research_transport=httpx.MockTransport(
            lambda req: sent.append(req) or httpx.Response(200,json={})))
        try:
            app.store.put("permissions","web",{"enabled":True})
            app.research.set_public_topic(topic,approved=True)
            authority=resumption.recover_public(app,preview=True,include_owner=True)
            async def permit_address(*_,**__):
                app.research.set_public_topic(topic,approved=False)
                await asyncio.sleep(0)
            monkeypatch.setattr(research,"public_https",permit_address)
            with pytest.raises(research.OwnerResearchRevoked, match="許可が変更"):
                await app.research.investigate(topic,query=topic,owner_scope=authority["owner_scope"])
            assert not sent
        finally:
            await app.close()
    asyncio.run(go())


def test_failed_approved_query_does_not_loop_and_new_explicit_approval_can_retry(tmp_path):
    async def go():
        topic="海浜形状の季節比較"
        hits=[]
        def unavailable(req):
            hits.append(req)
            return httpx.Response(503)
        app=EVA(tmp_path/"b.db",tmp_path/"lab",research_transport=httpx.MockTransport(unavailable))
        backend=attach(app,lambda req: server(assessment("public",question=topic)),maximum=6144)
        try:
            app.resources.pressure=lambda *_:.1
            app.configure(initiative=False,semantic_memory=False,background_reasoning=True)
            app.store.put("permissions","web",{"enabled":True})
            app.research.set_public_topic(topic,approved=True)
            assert resumption.recover_public(app,preview=True) is None  # not a legacy handoff
            first=resumption.recover_public(app,preview=True,include_owner=True)
            for _ in range(6):
                await app.tick(wait=True)
                if hits:
                    break
            assert len(hits)==2
            app.store.delete("operational","research")  # advance test cooldown
            assert resumption.recover_public(app,preview=True,include_owner=True) is None
            app.research.set_public_topic(topic,approved=False)
            app.research.set_public_topic(topic,approved=True)
            next_scope=resumption.recover_public(app,preview=True,include_owner=True)
            assert next_scope["event_id"]!=first["event_id"]
            assert next_scope["public_excerpt"]==first["public_excerpt"]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
