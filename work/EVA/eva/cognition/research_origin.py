"""Exact, scoped excerpts of previously stored public research; never fetch here."""
import re
from ..kernel import digest
from .proposal_checks import source_terms

def source(store,key):
    row=store.get("research_sources",key,{})
    body=row.get("body")
    if (not isinstance(body,str) or not body or not isinstance(row.get("url"),str)
            or digest([row["url"],body])!=key or row.get("private") is True):
        return None
    return row

def display_name(row):
    return str(row.get("title") or "公開資料")[:95]


def exact(store,ref):
    row=source(store,ref.get("document_id",""))
    if not row:
        return None
    body=row["body"]
    start,end=ref.get("offset"),ref.get("end_offset")
    if type(start) is not int or type(end) is not int or not 0<=start<end<=len(body) or end-start>430:
        return None
    key=ref["document_id"]
    return {"document_id":key,"sha256":digest(body),"chunk_id":key+":research",
            "offset":start,"end_offset":end,"line":body.count("\n",0,start)+1,
            "end_line":body.count("\n",0,end-1)+1,"file":display_name(row),
            "text":body[start:end],"origin":"stored_public_research","url":row["url"]}

def excerpts(store,ids,question,*,claim_ids=(),limit=4):
    terms=source_terms(question)
    out=[]
    claims=[store.get("knowledge_claims",k,{}) for k in claim_ids[:20]]
    for key in list(dict.fromkeys(ids))[:6]:
        if not (row:=source(store,key)):
            continue
        body=row["body"]
        options=[]
        witnesses=[row.get("question_evidence"),*(c.get("evidence") for c in claims
                    if (c.get("provenance") or {}).get("source_id")==key)]
        for witness in witnesses:
            if not isinstance(witness,str) or not witness.strip() or (at:=body.find(witness))<0:
                continue
            options.append((3,len(terms & source_terms(witness)),at,min(len(body),at+min(len(witness),280))))
        for m in re.finditer(r"[^。！？\n]+[。！？]?",body):
            text=m[0]
            if text.strip():
                options.append((1,len(terms & source_terms(text)),m.start(),min(m.end(),m.start()+240)))
        if options:
            _,_,lo,hi=max(options,key=lambda o:(o[0],o[1],-o[2]))
            if (ref:=exact(store,{"document_id":key,"offset":lo,"end_offset":hi})):
                out.append(ref)
        if len(out)>=limit:
            break
    return out

def event_seed(store,key,event):
    data=event.get("content") or {}
    question=data.get("question")
    if not isinstance(question,str) or not question.strip():
        return None
    ids=[k for k in (data.get("source_ids") or event.get("related_memory_ids") or []) if isinstance(k,str)]
    claim_ids=data.get("claim_ids") or []
    preferred=[(store.get("knowledge_claims",k,{ }).get("provenance") or {}).get("source_id") for k in claim_ids[:20]]
    # Only parent-linked source IDs. A claim pointing elsewhere does not widen scope.
    ids=list(dict.fromkeys([*[p for p in preferred if p in ids],*ids]))
    refs=excerpts(store,ids,question,claim_ids=claim_ids)
    return {"table":"research_followup","record":key,"content":digest([key,question]),"label":question[:160],
            "refs":refs,"origin_refs":refs,"origin_source_ids":ids,"experience":"","depth":0}
