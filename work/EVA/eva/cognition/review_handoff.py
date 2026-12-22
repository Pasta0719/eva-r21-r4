"""Rejoin locally validated observation reviews to ordinary inquiry admission."""
from __future__ import annotations

import json

from ..kernel import digest
from .continuity import japanese_prose, overlap
from .observation_validation import NEW_IDS, validated_report

PAGE=12
CURSOR="observation-inquiry-recovery:frontier:1"
RECOVERED="exact_local_observation_review"
_FIELDS=(("question","q"),("hypothesis","h"))


def _valid_text(value):
    if not isinstance(value,str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def stored_object(store,table,key):
    try:
        value=store.get(table,key,{})
    except (ValueError, UnicodeError, RecursionError):
        return {}
    return value if isinstance(value,dict) else {}


def artifacts(app,key,review,resolve):
    """Only original private v2 review artifacts with exact unscoped local witnesses.

    A v2 legacy row has no signed runtime receipt. Rebuild its saved anchor and
    repeat the existing artifact validation; do not turn reported prose into
    facts. No file reopening, scopes widened, or model inference here.
    """
    if (not isinstance(review,dict) or review.get("id")!=key or review.get("state")!="reviewed"
            or type(review.get("schema")) is not int or review["schema"]!=2 or review.get("private") is not True):
        return {}
    doc_id=review.get("document_id")
    if not isinstance(doc_id,str):
        return {}
    doc=stored_object(app.store,"observed_documents",doc_id)
    sha,ext=doc.get("sha256"),doc.get("ext")
    if (doc.get("id")!=doc_id or doc.get("status")!="complete" or doc.get("cognition_reply_request") is not None
            or not isinstance(sha,str) or not isinstance(ext,str) or sha!=review.get("sha256")
            or key!=digest(["observation-review-v2",sha,ext])):
        return {}
    original=review.get("artifacts")
    if not isinstance(original,dict):
        return {}
    sources=review.get("sources")
    if sources is not None and not isinstance(sources,dict):
        return {}
    result={}
    for name,code in _FIELDS:
        item=original.get(name)
        if (not isinstance(item,dict) or item.get("status")!="provisional"
                or item.get("semantic_status")!="not_established" or not _valid_text(item.get("text"))):
            continue
        refs=item.get("refs")
        if not isinstance(refs,list) or len(refs)!=1 or not isinstance(refs[0],dict):
            continue
        ref=refs[0]
        alias=ref.get("input_id")
        if (not isinstance(alias,str) or alias not in NEW_IDS or ref.get("document_id")!=doc_id
                or ref.get("sha256")!=sha or ref.get("origin")=="stored_public_research"
                or not isinstance(ref.get("id"),str) or type(ref.get("offset")) is not int
                or type(ref.get("end_offset")) is not int):
            continue
        if sources is not None:
            saved=sources.get(alias)
            if not isinstance(saved,dict) or any(saved.get(k)!=ref.get(k) for k in
                                                ("document_id","sha256","chunk_id","offset","end_offset")):
                continue
        try:
            exact=resolve(app,ref)
            if (not exact or exact.get("id")!=ref["id"] or exact.get("text")!=ref.get("text")):
                continue
            checked,_=validated_report({code:[alias,item["text"]]}, {alias:exact},app.store)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        verified=checked[0][name] if checked else {}
        if verified.get("status")=="provisional" and verified.get("text")==item["text"]:
            result[name]=verified
    return result


def _page(store,after):
    cursor="AND (updated>? OR (updated=? AND id>?))" if after else ""
    params=(after[0],after[0],after[1]) if after else ()
    return store.db.execute(f"""
        SELECT updated,id,CAST(body AS BLOB) FROM observation_reviews
        WHERE CASE WHEN json_valid(body) THEN json_extract(body,'$.state')='reviewed'
                  AND json_extract(body,'$.schema')=2
                  AND COALESCE(json_extract(body,'$.inquiry_handoff'),0)=0 ELSE 0 END
          {cursor}
        ORDER BY updated,id LIMIT ?
    """,(*params,PAGE+1)).fetchall()


def _open_threads(store):
    # Keep the historical comparator bound, but damaged legacy JSON must not
    # prevent a verified fresh observation later in the same tick.
    rows=store.db.execute("""SELECT id,CAST(body AS BLOB) FROM inquiry_threads
                             ORDER BY updated DESC,id LIMIT 100""").fetchall()
    for key,body in rows:
        try:
            item=json.loads(body)
        except (ValueError,UnicodeError,RecursionError):
            continue
        if isinstance(item,dict) and item.get("id")==key:
            yield key,item


def _direct(app,thread,resolve):
    refs=thread.get("refs")
    if not isinstance(refs,list):
        return []
    out=[]
    for ref in refs[:8]:
        try:
            exact=resolve(app,ref)
        except (ValueError,AttributeError,KeyError,TypeError):
            continue
        if (exact and exact.get("origin")!="stored_public_research"
                and ("id" not in ref or ref["id"]==exact.get("id"))):
            out.append(exact)
    return out


def _same_witness(left,right):
    if left.get("id") and right.get("id"):
        return left["id"]==right["id"]  # exact span, including independent source digest
    # Legacy line-addressed refs can prove the same original quote, but
    # descriptive text or an arbitrary hash without the resolved span cannot.
    return (left["chunk_id"].rsplit(":",1)[-1]==right["chunk_id"].rsplit(":",1)[-1]
            and all(left.get(k)==right.get(k) for k in ("sha256","line","end_line","text")))


def _match_inquiry(app,review,kind,artifact,resolve):
    from .inquiry_admission import ELIGIBLE

    topic,witness=artifact["text"],artifact["refs"][0]
    eligible=None
    for key,older in _open_threads(app.store):
        if older.get("review_id")==review["id"]:
            continue
        previous=older.get("question") or older.get("hypothesis")
        if not _valid_text(previous) or overlap(topic,previous)<.91:
            continue
        state=older.get("state")
        if not isinstance(state,str):
            continue
        old_refs=_direct(app,older,resolve)
        if not old_refs:
            continue
        older_kind="question" if older.get("question") else "hypothesis"
        certified=binding(app,older,key,older_kind,resolve)
        done=state in {"closed","completed","done","resolved","finished","rejected"}
        receipt=stored_object(app.store,"operational","center-seen:inquiry_threads:"+key)
        consumed=receipt.get("kind")=="center_receipt"
        if any(_same_witness(r,witness) for r in old_refs):
            old_review=stored_object(app.store,"observation_reviews",older["review_id"]) if isinstance(older.get("review_id"),str) else {}
            next_aim=older.get("next_question") or previous
            unclaimed_question=(older_kind=="question" and state in ELIGIBLE
                                and _valid_text(next_aim) and overlap(topic,next_aim)>=.91
                                and older.get("review_id")!=review["id"]
                                and old_review.get("inquiry_recovery")!=RECOVERED)
            if (certified and overlap(topic,certified[0])>=.91) or done or consumed or unclaimed_question:
                return "duplicate",key,older,old_refs
            continue
        # Same-document alternatives do not become a new independent witness
        # merely because their offsets differ. Different local bytes can.
        prior=stored_object(app.store,"operational",receipt["turn"]) if isinstance(receipt.get("turn"),str) else {}
        if (eligible is None and older_kind==kind and certified
                and all(r["sha256"]!=witness["sha256"] for r in old_refs)
                and state in ELIGIBLE and prior.get("state") not in {"finished","waiting_for_human"}):
            eligible=("update",key,older,old_refs)
    return eligible


def recover(app,resolve,new,revision):
    """Bound one mechanical page; leave failed authority checks unclaimed."""
    ledger=app.inquiry_threads
    if getattr(ledger,"_review_recovery_drained",None)==revision:
        return
    store=app.store
    state=store.get("operational",CURSOR,{})
    after=state.get("after") if isinstance(state,dict) else None
    if not (isinstance(after,list) and len(after)==2 and all(isinstance(x,str) for x in after)):
        after=None
    if not after:
        ledger._review_recovery_started=revision
    page=_page(store,after)
    n=0
    candidate=None
    for n,(updated,key,body) in enumerate(page[:PAGE],1):
        try:
            review=json.loads(body)
        except (ValueError, UnicodeError, RecursionError):
            continue
        checked=artifacts(app,key,review,resolve)
        if not checked:
            continue
        kind="question" if "question" in checked else "hypothesis"
        match=_match_inquiry(app,review,kind,checked[kind],resolve)
        existing=match[1] if match else None
        if match and match[0]=="update":
            _,old_key,old,old_refs=match
            witness=checked[kind]["refs"][0]
            # Keep [primary original, fresh witness] at stable positions; no
            # rollback/rewrite of an existing cognition session or claim.
            primary=binding(app,old,old_key,kind,resolve)[1][0]
            others=[r for r in old_refs if not _same_witness(r,primary)]
            old={**old,"refs":[primary,witness,*others[:3]]}
            store.put("inquiry_threads",old_key,old)
            ledger.handoff(review,checked_artifacts=checked,recovery=RECOVERED,existing_inquiry=old_key)
            aim,_,proof=binding(app,old,old_key,kind,resolve,review_id=key)
            refs=[witness,primary,*others[:3]]
            candidate=new(app,{"table":"inquiry_threads","record":old_key,
                               "content":digest(["observation-review-update",old_key,proof["content"]]),
                               "label":aim,"experience":checked[kind]["text"] if kind=="hypothesis" else "",
                               "refs":refs,"origin_refs":refs,"review_proof":proof,"depth":0})
            break
        ledger.handoff(review,checked_artifacts=checked,recovery=RECOVERED,existing_inquiry=existing)
        break  # One bound reassociation per tick, even if more ready rows are saved.
    if n<len(page):
        store.put("operational",CURSOR,{"after":[updated,key]})
    else:
        if state:
            store.delete("operational",CURSOR)
        if revision==getattr(ledger,"_review_recovery_started",None):
            ledger._review_recovery_drained=revision
    return candidate

def binding(app,thread,key,kind,resolve,*,review_id=None):
    """A newly reachable legacy path needs the review and its direct witness."""
    revised=review_id is not None
    review_id=review_id if revised else thread.get("review_id")
    if not isinstance(review_id,str):
        return None
    review=stored_object(app.store,"observation_reviews",review_id)
    if review.get("inquiry_handoff") is not True or review.get("inquiry_id")!=key:
        return None
    checked=artifacts(app,review_id,review,resolve).get(kind)
    base=thread.get(kind)
    if (not checked or not _valid_text(base) or (overlap(checked["text"],base)<.91 if revised
            else checked["text"]!=base) or revised and review.get("inquiry_recovery")!=RECOVERED):
        return None
    witness=checked["refs"][0]
    if not any(exact.get("id")==witness["id"] and exact.get("document_id")==witness["document_id"]
               for exact in _direct(app,thread,resolve)):
        return None
    followup=thread.get("next_question")
    aim=(followup if not revised and _valid_text(followup) and len(followup)<=160 and japanese_prose(followup)
         else checked["text"])
    return aim,[witness],{"kind":kind,"review":review_id,"content":digest([kind,checked["text"],witness["id"],aim]),
                          **({"revision":True} if revised else {})}


def unchanged(app,seed,resolve):
    key=seed["record"]
    proof=seed["review_proof"]
    if not isinstance(proof,dict) or proof.get("kind") not in {"question","hypothesis"}:
        return False
    thread=stored_object(app.store,"inquiry_threads",key)
    if thread.get("id")!=key:
        return False
    live=binding(app,thread,key,proof["kind"],resolve,review_id=proof.get("review") if proof.get("revision") else None)
    return bool(live and live[2]==proof and live[0]==seed["label"])
