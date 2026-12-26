"""An evidence-driven, local-model workspace. The model proposes; EVA executes.

Private deliberation never supplies a query to a network provider. Research,
skill use and experiments still pass through their existing authority gates.
"""
from __future__ import annotations

import asyncio
import json

from ..intelligence.backends import InferenceUnavailable
from ..intelligence.prompt_budget import Packet
from ..kernel import digest, now
from ..memory import operational_notice
from ..observation_feed import publish
from . import experience_context as memory
from . import resolution_retrieval as retrieval
from . import resumption, research_origin
from .continuity import japanese_prose
from .grounding import CitationError, bind
from .inquiry_threads import related
from .observation_review import _source
from ..perception.documents import evaluation_only
from .resolution_phases import STR
from .semantic import object_schema

TABLES={
    "observed_documents":"json_extract(body,'$.status')='complete'",
    "episodes":"""json_extract(body,'$.kind') IN ('observation','dialogue','research_source','research_finding','skill_application')""",
    "operational":"""json_extract(body,'$.kind')='inquiry_resolution' AND json_extract(body,'$.state')='completed'
         AND json_extract(body,'$.result.status') IN ('interpreted','reproduced','applied','adopted','local_search_executed')""",
}


def pending(store, table):
    # Versioned immutable snapshots and source record IDs, not recent-N
    # windows. Matching receipt IDs are persisted with the same keys used here.
    return [(r[0], json.loads(r[1])) for r in store.db.execute(
        f"""SELECT x.id,x.body FROM {table} x WHERE {TABLES[table]}
            AND NOT EXISTS (SELECT 1 FROM operational o WHERE o.id='center-seen:' || ? || ':' || x.id)
            ORDER BY x.updated,x.id LIMIT 5""",(table,))]


def _seen(store, table, key, **details):
    store.put("operational",f"center-seen:{table}:{key}",{"kind":"center_receipt",**details})


def _seed(app):
    store=app.store
    # Complete events and hypotheses do not veto fresh attention. Sweep
    # records independently of the scheduler's clock; only actual evidence
    # opens a new turn. Prefer results to connect completed work promptly.
    # Follow-ups are explicit evidence lineage. Do not infer their source from recency.
    for key, body in store.db.execute("""SELECT e.id,e.body FROM events e
        WHERE json_extract(e.body,'$.event_type')='research_followup'
          AND json_extract(e.body,'$.source')='research'
          AND NOT EXISTS(SELECT 1 FROM operational o WHERE o.id='center-seen:research_followup:' || e.id)
        ORDER BY e.updated,e.id LIMIT 5"""):
        # Boundary reviews have a dedicated lane reading the
        # review records directly; a legacy review event in this
        # oldest-first queue must not also consume a session.
        if (json.loads(body).get("content") or {}).get(
                "reranker_review"):
            _seen(store,"research_followup",key,
                  reason="boundary_review_dedicated_lane")
            continue
        if seed:=research_origin.event_seed(store,key,json.loads(body)):
            return seed
        _seen(store,"research_followup",key,reason="missing_question")
    for table in ("operational","observed_documents","episodes"):
        for key,row in pending(store,table):
            if operational_notice(row):
                _seen(store,table,key,reason="operational_notice")
                continue
            depth=0
            if table=="observed_documents":
                if evaluation_only(store,row):
                    _seen(store,table,key,reason="evaluation_only_manifest")
                    continue
                if row.get("cognition_reply_request"):
                    _seen(store,table,key,reason="scoped_human_attachment")
                    continue
                sha=row.get("sha256")
                if not sha or store.get("operational","center-content:"+sha):
                    _seen(store,table,key,reason="same_snapshot")
                    continue
                pages=_source(store,row)
                # Prefer structurally different parts, not just the header.
                sampled=[pages[len(pages)//2],pages[0],pages[-1]] if pages else []
                refs=[]
                for part in sampled:
                    part={**part,"end_line":part["line"]+max(0,len(part["text"].splitlines())-1)}
                    exact=app.inquiry_threads.extract(part)
                    if exact and retrieval.distinct(exact,refs):
                        refs.append(exact)
                label=row.get("filename","")
                experience=""
                content=sha
            elif table=="episodes":
                refs=[]
                label=row.get("kind","")
                if label=="research_source" and research_origin.source(store,key):
                    public=research_origin.source(store,key)
                    admitted=store.db.execute("""SELECT o.id FROM operational o,
                        json_each(o.body,'$.seed.origin_source_ids') source
                        WHERE json_extract(o.body,'$.kind')='cognition_session'
                          AND source.value=? LIMIT 1""",(key,)).fetchone()
                    if admitted:
                        _seen(store,table,key,turn=admitted[0],reason="handled_by_linked_research_followup")
                        continue
                    focus=public.get("question") or public.get("title","")
                    refs=research_origin.excerpts(store,[key],focus)
                    if refs:
                        return {"table":table,"record":key,"content":digest([table,key]),
                                "label":str(focus)[:160],"refs":refs,
                                "origin_refs":refs,"origin_source_ids":[key],"experience":"","depth":0}
                provenance=row.get("provenance") or {}
                if provenance.get("human_request") and provenance.get("session_id"):
                    _seen(store,table,key,reason="already_linked_to_cognition_session",turn=provenance["session_id"])
                    continue
                if origin:=provenance.get("document_id"):
                    if store.get("observed_documents",origin):
                        _seen(store,table,key,reason="indexed_document_has_own_input")
                        continue
                # Preserve the original in the ledger. Select a bounded window
                # around content, plus seek on demand; don't replay a prefix.
                raw=" ".join(str(row.get("text") or "").split())
                half=len(raw)//2
                experience=raw[max(0,half-190):half+190]
                content=digest([label,raw])
            else:
                label=row.get("question","")
                # A derived interpretation of a center-created question is
                # retained & recallable, but cannot recursively self-trigger.
                inquiry=store.get("inquiry_threads",row.get("origin_id") or "",{})
                result=row.get("result") or {}
                if inquiry.get("center_origin"):
                    parent=store.get("operational",inquiry["center_origin"],{})
                    depth=parent.get("seed",{}).get("depth",0)+1
                    if depth>2 or result.get("status") not in {"reproduced","applied","adopted"}:
                        _seen(store,table,key,reason="derived_result_available_for_recall")
                        continue
                refs=[exact for p in (row.get("provided_refs") or [])[:3] if (exact:=app.inquiry_threads.extract(p))]
                experience=f"{result.get('status','')}: {str(result.get('outputs') or (result.get('interpretation') or {}).get('interpretation',''))[:240]}"
                content=digest([table,key,experience])
            if not refs and not experience or store.get("operational","center-content:"+content):
                _seen(store,table,key,reason="empty_or_duplicate_content")
                continue
            return {"table":table,"record":key,"content":content,"label":label[:160],"refs":refs,"experience":experience,"depth":depth}
    return None


def next_turn(app):
    rows=app.store.rows("operational",1,kind="cognitive_center",state="open")
    if rows:
        return rows[0][1]
    public=resumption.recover_public(app,preview=True)
    seed=({"table":"public","record":public["event_id"],"content":digest(["public",public["event_id"]]),
           "label":public["question"],"experience":public["public_excerpt"],"refs":[],"depth":0}
          if public else _seed(app))
    if not seed:
        return None
    ident="center-turn:"+digest([seed["table"],seed["record"]])
    return {"id":ident,"kind":"cognitive_center","state":"open","at":now(),"seed":seed,
            "refs":seed["refs"],"experience_refs":[],"receipts":[],"findings":[]}


def schema(with_search, with_public=False):
    data=object_schema(finding=STR(220),source=STR(8),quote=STR(135),question=STR(155),hypothesis=STR(155),
                       focus=STR(135),reason=STR(140),
                       action={"enum":["hold","inquire"] + (["recall"] if with_search else [])
                               + (["public"] if with_public else [])})
    data["properties"]["goal"]=object_schema(purpose=STR(130),criterion=STR(120))
    return data


def _put(store,row,**values):
    value={**row,**values,"at":now()}
    with store.local_experience():
        store.put("operational",row["id"],value)
    return value


def _finish(store,row,reason):
    with store.transaction():
        row=_put(store,row,state="finished",reason=reason)
        seed=row["seed"]
        _seen(store,seed["table"],seed["record"],turn=row["id"],reason=reason)
        store.put("operational","center-content:"+seed["content"],{"kind":"center_content","turn":row["id"]})
    return row


async def run(app,row):
    store=app.store
    try:
        while len(row["receipts"])<3:
            previous=row["receipts"][-1] if row["receipts"] else {}
            with_search=not row.get("search") and len(row["receipts"])<2
            sources={f"S{i}":p for i,r in enumerate(row["refs"],1)
                     if (p:=app.inquiry_threads.extract(r))}
            seed=row["seed"]
            focus=row.get("focus") or seed["label"]
            public=(resumption.recover_public(app,preview=True,event_id=seed["record"])
                    if seed["table"]=="public" else None)
            cards,_=memory.select(store,focus,mode="activity",
                event={"related_memory_ids":[seed["record"],*(r["document_id"] for r in sources.values())]})
            related_goals=[{"id":key,"purpose":r["description"][:110]}
                           for key,r in store.rows("goals",100)
                           if r.get("status") in {"active","review"} and r.get("description")
                           and related(focus,r["description"])>=.22][:2]
            briefs=[{"id":c["id"],"record":memory.describe(c)} for c in cards]
            packet={"input":{"type":seed["table"],"title":seed["label"],"record":seed["experience"]},
                    "sources":[{"id":key,**{k:r[k] for k in ("file","line","end_line","text")}} for key,r in sources.items()],
                    "experiences":briefs,"local_matches":row["experience_refs"],
                    "related_goals":related_goals,
                    # Rank by relevance to the focus instead of taking
                    # the oldest four: a fixed prefix hid every skill
                    # adopted after the fourth from this packet.
                    "capabilities":[{"id":s["id"],"input":s.get("input_type"),"output":s.get("output_type"),
                                     "description":str(s.get("description") or "")[:80]}
                                    for s in sorted(app.evolution.skill_catalog(),
                                                    key=lambda s: -related(
                                                        focus, str(s.get("description") or "")))[:4]],
                    "previous_findings":[{k:v for k,v in r.items() if k in {"finding","question","scope"}}
                                         for r in row["findings"][-2:]],
                    "previous_receipt":{"reason":previous.get("result"),"search_hits":len(row["refs"])-len(seed["refs"])}}
            if public:
                packet["authorized_public_option"]=public
            diag=[]; sent={}
            item={"attempt":len(row["receipts"])+1,"result":"started"}
            row=_put(store,row,receipts=[*row["receipts"],item])
            publish(store,"cognitive_center",task="think",status="running",reason="evidence_driven_attention")
            try:
                instructions=(
                    "今ある記憶・資料の関連性と価値を評価する。関心はfocus（対象）、理由はreason。"
                    "根拠があれば暫定finding、調べる価値のある未解決question、仮説があればhypothesis。"
                    "findingまたは問いを残すときは、資料sourceの原文quoteを短く一箇所。"
                    "recall=不足をfocusにしてローカル記憶と資料を再検索、inquire=この根拠から次の疑問を登録、hold=進展なし・待機。"
                    "goalは追う価値のある目的と完了条件があるときだけ。資料の記述、推測、実測は別。"
                    "既出の問いを繰り返さない。ここで検索語・計算・学習方法を生成しない。")
                if public:
                    instructions+=" publicは提示した公開資料に限り追加調査を選ぶ。検索語は既存の公開引用だけを使う。"
                if previous.get("result","").startswith("invalid_"):
                    instructions+=" 前回の引用を改変せず、入力にある短い連続原文だけを選ぶ。"
                value,model=await app.deliberation.infer("認知中枢：注意と次の判断",instructions,packet,
                     schema(with_search,bool(public)),tokens=1050 if not previous else 1450,timeout=120,
                     report_failure=True,lean_contract=True,adaptive=True,retry_schema=False,diagnostics=diag,budget_feedback=sent,
                     packet_budget=Packet(("related_goals","capabilities","local_matches","experiences","sources","previous_findings"),
                                          frozenset(list(sources)[:1])))
                ids=sent.get("packet_ids",{})
                item.update(model=model,proposal=value,source_ids=sorted(ids.get("sources",set())),
                            referenced_experiences=[c["refs"][0] for c in cards if c["id"] in ids.get("experiences",set())])
                action=value["action"]
                refs=[]
                if action=="public" and public:
                    queued=resumption.recover_public(app,event_id=seed["record"])
                    item["result"]="verified_public_handoff" if queued else "public_permission_or_source_changed"
                    return _finish(store,_put(store,row,public_task_id=queued,focus=value["focus"]),item["result"])
                if value["finding"].strip() or action=="inquire":
                    quote,match=bind(value["source"],value["quote"],value["finding"] or value["question"],
                                     ids.get("sources",set()),sources)
                    exact=app.inquiry_threads.extract(sources[value["source"]])
                    if exact!=sources[value["source"]]:
                        raise CitationError("invalid_source_changed")
                    refs=[exact]
                    if value["finding"].strip():
                        reading={"finding":value["finding"],"question":value["question"],"hypothesis":value["hypothesis"],
                                 "quote":quote,"citation_match":match,"ref":exact,
                                 "scope":"provisional_model_interpretation_not_measured",
                                 "semantic_status":"not_independently_verified"}
                        if not any(r["finding"]==reading["finding"] and r["ref"]==exact for r in row["findings"]):
                            row=_put(store,row,findings=[*row["findings"],reading])
                if refs and (goal:=value.get("goal")) and japanese_prose(goal["purpose"]) and goal["criterion"].strip():
                    row=_put(store,row,provisional_goal={**goal,"scope":"model_proposal",
                              "evidence_id":refs[0]["document_id"]})
                if action=="recall" and with_search and value["focus"].strip():
                    anchor=(value["question"] or seed["label"]).strip()
                    found,episodes,trace=retrieval.search(app,anchor,value["focus"],row["refs"],cards,[])
                    item["result"]="local_recall_executed"
                    row=_put(store,row,refs=[*found,*row["refs"]],experience_refs=episodes,search=trace,focus=value["focus"])
                    if not found and not episodes:
                        return _finish(store,row,"local_recall_no_new_evidence")
                    continue
                if action=="inquire" and refs and japanese_prose(value["question"]):
                    review={"id":row["id"],"artifacts":{"question":{"status":"provisional","text":value["question"],"refs":refs},
                            "hypothesis":{"status":"provisional","text":value["hypothesis"],"refs":refs}}}
                    with store.local_experience(),store.transaction():
                        thread=next((r[0] for r in store.db.execute(
                            """SELECT id FROM inquiry_threads WHERE json_extract(body,'$.question')=?
                                OR json_extract(body,'$.next_question')=? LIMIT 1""",
                            (value["question"].strip(),)*2)),None)
                        if not thread:
                            thread=app.inquiry_threads.ingest(review)
                        created=store.get("inquiry_threads",thread or "",{})
                        if created.get("review_id")==row["id"]:
                            app.inquiry_threads._put(created,created["state"],center_origin=row["id"])
                            item["result"]="inquiry_registered"
                            return _finish(store,_put(store,row,inquiry_id=thread,focus=value["focus"]),"inquiry_registered")
                        item["result"]="existing_or_invalid_inquiry"
                        return _finish(store,row,item["result"])
                item["result"]="hold" if action=="hold" else "no_executable_action"
                if value["focus"].strip() and row["findings"]:
                    # Keep the interest as a model judgement, not an approved
                    # objective or a cause fabricated by the GUI.
                    row=_put(store,row,provisional_interest={"topic":value["focus"],"reason":value["reason"],
                              "source":row["findings"][-1]["ref"]["document_id"]})
                return _finish(store,_put(store,row,focus=value["focus"]),item["result"])
            except CitationError as exc:
                item["result"]=str(exc)
            except InferenceUnavailable as exc:
                item["result"]=type(exc).__name__
            except asyncio.CancelledError:
                item["result"]="interrupted"
                raise
            finally:
                item["diagnostics"]=diag
                # Preserve outcome written atomically by a terminal branch.
                saved=store.get("operational",row["id"],{})
                row=_put(store,{**row,**saved},receipts=row["receipts"])
        return _finish(store,row,"bounded_turn_blocked")
    finally:
        app.activity_sleep.set()
