"""Bounded admission of saved inquiries, not another activity selector.

The cursor is a local scheduling hint, never a receipt of understanding. A
failed source check must not claim the question or block the rest of the queue.
"""
from __future__ import annotations

import json

from ..kernel import digest
from . import resolution, resolution_retrieval, review_handoff

PAGE = 40
CURSOR = "inquiry-admission:frontier:1"
ELIGIBLE = ("proposed", "queued", "awaiting_evidence", "ready", "retry", "waiting_model",
            "failed", "reviewed", "pending", "evaluating", "candidate", "planning", "checking")


def _stamp(store):
    # The Store writes with INSERT OR REPLACE, so even equal timestamps
    # produce a new rowid. These are indexed tail reads. data_version also
    # invalidates the in-process idle cache on another connection's commit.
    tables = ("inquiry_threads", "observation_reviews", "observed_documents",
              "document_chunks", "research_sources")
    return (store.db.execute("PRAGMA data_version").fetchone()[0], *(
        tuple(store.db.execute(f"SELECT rowid,updated,id FROM {table} ORDER BY rowid DESC LIMIT 1")
              .fetchone() or ()) for table in tables))


def _page(store, after):
    cursor = "AND (i.updated<? OR (i.updated=? AND i.id>?))" if after else ""
    params = [after[0],after[0],after[1]] if after else []
    return store.db.execute(f"""
        SELECT i.updated,i.id,CAST(i.body AS BLOB) FROM inquiry_threads i
        WHERE CASE WHEN json_valid(i.body) THEN ((json_type(i.body,'$.question')='text'
          AND length(trim(json_extract(i.body,'$.question')))>0) OR (json_type(i.body,'$.hypothesis')='text'
          AND length(trim(json_extract(i.body,'$.hypothesis')))>0))
          AND json_extract(i.body,'$.state') IN ({','.join('?' for _ in ELIGIBLE)}) ELSE 0 END
          AND NOT EXISTS(SELECT 1 FROM operational o
                         WHERE o.id='center-seen:inquiry_threads:' || i.id)
          {cursor}
        ORDER BY i.updated DESC, i.id LIMIT ?
    """, (*ELIGIBLE, *params, PAGE+1)).fetchall()


def unscoped(store, ref):
    # A scoped owner reply may enter only via session.attachment_refs and
    # its original authenticated reply. A legacy question is not a reply.
    if ref.get("origin")=="stored_public_research":
        # Public excerpts have their own exact verifier; a document link
        # cannot acquire that scope by copying the public origin label.
        return False
    doc = store.get("observed_documents",ref["document_id"],{})
    return (doc.get("id")==ref["document_id"] and doc.get("cognition_reply_request") is None)


def _seed(app, key, thread, resolve):
    if thread.get("id", key)!=key:
        return None
    original_question=thread.get("question")
    has_question=review_handoff._valid_text(original_question) and bool(original_question.strip())
    review_id=thread.get("review_id")
    review=review_handoff.stored_object(app.store,"observation_reviews",review_id) if isinstance(review_id,str) else {}
    if not has_question or review.get("inquiry_recovery")==review_handoff.RECOVERED:
        kind="question" if has_question else "hypothesis"
        proof=review_handoff.binding(app,thread,key,kind,resolve)
        if not proof:
            return None
        aim,witnesses,identity=proof
        return {"table":"inquiry_threads","record":key,"content":digest([key,aim]),
                "label":aim,"experience":str(thread.get("hypothesis") or "")[:230] if kind=="hypothesis" else "",
                "refs":witnesses,"origin_refs":witnesses,"review_proof":identity,"depth":0}
    aim = thread.get("next_question") or thread["question"]
    if not isinstance(aim,str) or not aim.strip():
        return None
    raw = thread.get("refs")
    originals=[r for x in (raw[:8] if isinstance(raw,list) else ()) if (r:=resolve(app,x))]
    # Skip broken legacy links without discarding intact direct witnesses.
    # A review or a history row is not authority to read another reply.
    linked=[r for r in resolution_retrieval.linked(app,thread) if unscoped(app.store,r)]
    refs=resolution.ranked_sources(originals+linked,{},aim)[:8]
    if not refs:
        return None
    old=(resolution.prior_result(app.store,key)
         if isinstance(thread.get("resolution_id"),str) else {})
    return {"table":"inquiry_threads","record":key,"content":digest([key,aim]),
            "label":aim,"experience":str(thread.get("hypothesis") or "")[:230],
            "prior_status":old.get("status") if isinstance(old,dict) else None,"refs":refs,"origin_refs":originals,"depth":0}


def admit(app, resolve, new):
    store=app.store
    snapshot=_stamp(store)
    if (getattr(app.inquiry_threads, "_admission_drained", None)==snapshot and
            getattr(app.inquiry_threads, "_review_recovery_drained", None)==snapshot):
        return None
    with store.local_experience(),store.transaction():
        updated=review_handoff.recover(app,resolve,new,_stamp(store))
        if updated and updated["state"]=="ready":
            return updated
        revision=_stamp(store)
        state=store.get("operational",CURSOR,{})
        after=state.get("after") if isinstance(state,dict) else None
        if not (isinstance(after,list) and len(after)==2 and all(isinstance(x,str) for x in after)):
            after=None
        # On reopening, finish the old page first. Never mark the whole
        # input set drained if it could have changed since starting the pass.
        if not after:
            app.inquiry_threads._admission_started=revision
        page=_page(store,after)
        answer=None
        n=0
        for n,(updated,key,body) in enumerate(page[:PAGE],1):
            try:
                thread=json.loads(body)
            except (ValueError, UnicodeError, RecursionError):
                continue
            if seed:=_seed(app,key,thread,resolve):
                candidate=new(app,seed)
                if candidate["state"]=="ready":
                    answer=candidate
                    break
        if n<len(page):
            store.put("operational",CURSOR,{"after":[updated,key]})
        else:
            if state:
                store.delete("operational",CURSOR)
            if revision==getattr(app.inquiry_threads,"_admission_started",None):
                app.inquiry_threads._admission_drained=revision
        return answer
