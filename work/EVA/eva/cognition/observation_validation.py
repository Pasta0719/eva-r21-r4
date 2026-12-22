"""Artifact-local validation of compact observation reviews.

Only immutable source spans and program-executed literal comparisons are
verified. Generated explanations, questions and hypotheses are not facts.
"""
from __future__ import annotations

import re

from ..kernel import digest
from ..perception.documents import evaluation_only
from .continuity import japanese_prose, overlap, source_language_carryover
from .proposal_checks import linked_text, reverses_explicit_prohibition

NEW_IDS = frozenset(("A", "B"))
_FIELDS = {"o": "observation", "r": "relation", "q": "question", "h": "hypothesis", "t": "test"}
# Parse/transport can reject invalid JSON, but cannot reject valid siblings due
# to a bad or missing optional field. Validate each field locally below.
SCHEMA = {"type":"object","properties":{key:{} for key in _FIELDS},"additionalProperties":True}
_LINE = re.compile(r"\r\n|\r|\n")


def span(store, row):
    """Resolve a *controller* span against the saved chunk, never the model's quote."""
    doc = store.get("observed_documents", row.get("document_id",""), {})
    chunk_id = row.get("chunk_id","")
    owned = doc.get("content_owner") or doc.get("id")
    if (not owned or not chunk_id.startswith(owned+":") or doc.get("sha256")!=row.get("sha256")
            or evaluation_only(store,doc)):
        return None
    chunk = store.get("document_chunks",chunk_id,{})
    body=chunk.get("text","")
    start,end=row.get("offset",0),row.get("end_offset",len(body))
    if type(start) is not int or type(end) is not int or not 0<=start<end<=len(body):
        return None
    text=body[start:end]
    if text!=row.get("text"):
        return None
    first=chunk["first_line"]+len(_LINE.findall(body[:start]))
    last=first+len(_LINE.findall(text))-int(text.endswith(("\r","\n")))
    source_id=digest(["observation-span-v1",doc["sha256"],chunk_id.rsplit(":",1)[-1],start,end,text])
    return {**row,"text":text,"line":first,"end_line":last,"id":source_id,
            "offset":start,"end_offset":end}


def validated_report(report, raw, store):
    if not isinstance(report,dict):
        return None,"invalid_structure"
    signed={}
    for key,row in raw.items():
        if "claim_id" in row:
            record=store.get("knowledge_claims",row["claim_id"],{})
            if record and str(record.get("evidence") or "").startswith(row["text"]):
                signed[key]={**row,"id":digest(["recorded-claim-evidence",row["claim_id"],row["text"]])}
        elif item:=span(store,row):
            signed[key]=item
    def artifact(status,support="none",**extra):
        return {"status":status,"support":support,**extra}
    def refs(*keys):
        return [{**signed[key],"input_id":key} for key in keys]
    def prose(value, keys):
        texts=[signed[key]["text"] for key in keys]
        if not japanese_prose(value) or source_language_carryover(value,texts):
            return "unsupported_language"
        if reverses_explicit_prohibition(value,texts):
            return "conflicts_with_cited_instruction"
        return ""
    artifacts={label:artifact("missing") for label in _FIELDS.values()}
    selected=report.get("o")
    if selected not in (None,""):
        if not isinstance(selected,str) or selected not in NEW_IDS or selected not in signed:
            artifacts["observation"]=artifact("rejected",reason="invalid_observation_id")
        else:
            artifacts["observation"]=artifact("accepted","exact_source",text=signed[selected]["text"],refs=refs(selected))
    for key,label in (("r","relation"),("q","question"),("h","hypothesis"),("t","test")):
        value=report.get(key)
        if value in (None,[]) or value == "":
            continue
        size=3 if key in "rt" else 2
        if not isinstance(value,list) or len(value)!=size or any(not isinstance(v,str) for v in value):
            artifacts[label]=artifact("rejected",reason="invalid_artifact_shape")
            continue
        ids=value[:-1]
        statement=value[-1].strip()
        limit={"r":140,"q":120,"h":160,"t":65}[key]
        if not statement or len(statement)>limit:
            artifacts[label]=artifact("rejected",reason="empty_or_long_text")
            continue
        if ids[0] not in NEW_IDS or any(i not in signed for i in ids):
            artifacts[label]=artifact("rejected",reason="unresolved_support_id")
            continue
        if size==3 and (ids[1] in NEW_IDS or signed[ids[0]].get("sha256")==signed[ids[1]].get("sha256")):
            artifacts[label]=artifact("rejected",reason="distinct_support_required")
            continue
        if key=="t":
            base,comp=(signed[id_] for id_ in ids)
            if len(statement)<4 or statement not in base["text"]:
                artifacts[label]=artifact("rejected",reason="phrase_not_in_anchor")
                continue
            # Claim records are a prior assertion, not a separately observed source.
            if not comp.get("sha256"):
                artifacts[label]=artifact("rejected",reason="comparison_not_observed")
                continue
            artifacts[label]=artifact("accepted","exact_source",text=statement,refs=refs(*ids),
                matched=statement in comp["text"],scope="retrieved_span_only",method="verbatim_within_retrieved_window",
                source_id=ids[0],target_id=ids[1],phrase=statement)
        else:
            if rejection:=prose(statement,ids):
                artifacts[label]=artifact("rejected",reason=rejection)
                continue
            if key=="q" and overlap(statement,signed[ids[0]]["text"])>=.90:
                artifacts[label]=artifact("rejected",reason="repeats_observation")
                continue
            # A lexical tie (or its absence) is an auditable signal only; no
            # paraphrase, relation or hypothesis can become a verified claim.
            support="source_linked" if all(linked_text(statement,[signed[i]["text"]]) for i in ids) else "none"
            artifacts[label]=artifact("provisional",support,text=statement,refs=refs(*ids),
                                      semantic_status="not_established")
    return (artifacts,signed),None
