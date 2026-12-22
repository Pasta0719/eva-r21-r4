"""Evidence accounting and conservative goal identity, independent of language inference."""
from __future__ import annotations
import re
from ..kernel import digest, unit, now
from ..interest_record import normalize_interest, fraction
from .continuity import key, overlap

FIELDS=("retrieval","knowledge","understanding","transfer")

def verified_units(store,details):
    """Return stage-specific, deduplicable evidence IDs. Text generation earns no credit."""
    facts=set()
    for k in details.get("knowledge_ids",[]):
        r=store.get("knowledge_claims",k,{})
        if r.get("evidence") and r.get("provenance",{}).get("source_id"):
            sig=[r.get("subject_id"),key(r.get("predicate","")),key(r.get("value","")),key(r.get("scope",""))]
            facts.add(digest(sig))
    understanding=set()
    for pair in details.get("understanding_pairs",[]):
        if not isinstance(pair,(tuple,list)) or len(pair)!=2 or pair[0]==pair[1]:
            continue
        a,b=(store.get("knowledge_claims",k,{}) for k in pair)
        sa,sb=(r.get("provenance",{}).get("source_id") for r in (a,b))
        if (sa and sb and sa!=sb and a.get("evidence") and b.get("evidence") and
            all(a.get(k) and a.get(k)==b.get(k) for k in ("subject_id","predicate","value","scope"))):
            understanding.add(digest([a["subject_id"],key(a["predicate"]),key(a["value"]),key(a["scope"])]))
    transfer=set()
    for eid in details.get("transfer_experiments",[]):
        proof=store.get("experiments",eid,{})
        if proof.get("passed") is True and isinstance(proof.get("inputs"),list) and len(proof["inputs"])>=4:
            # Re-running the same held-out inputs is not new transfer evidence.
            transfer.add(digest([details.get("task"),proof["inputs"]]))
    return {"retrieval":{k for k in details.get("sources",[]) if store.get("research_sources",k,{}).get("body")},
            "knowledge":facts,"understanding":understanding,"transfer":transfer}

def register_progress(store, item, details, *, observation_only=False):
    units=verified_units(store,details)
    scores={}
    for cid in dict.fromkeys(item.get("concept_ids",[])[:5]):
        row=normalize_interest(cid,store.get("interests",cid))
        credits=row.get("learning_evidence",{})
        counts={}
        for stage in FIELDS:
            old=set(credits.get(stage,[]))
            added=units[stage]-old
            counts[stage]=len(added)
            credits[stage]=sorted(old|added)
        progress=unit(.16*counts["knowledge"]+.33*counts["understanding"]+.50*counts["transfer"])
        if observation_only and not progress and not counts["retrieval"]:
            continue
        failed=details.get("error") or (not progress and not observation_only)
        recent=fraction(row.get("learning_progress"),0.) if row.get("learning_status")=="measured" else 0.
        attempts=row.get("unproductive_attempts",0)+1 if failed else 0
        methods=row.get("method_attempts",{})
        method=item.get("proposed_activity","unknown")
        methods[method]=methods.get(method,0)+1 if failed else 0
        # A completed scoring pass can legitimately measure zero. A failed
        # activity or a raw retrieval alone cannot create a measurement.
        if not details.get("error") and (not observation_only or progress>0):
            row.update(learning_status="measured",learning_progress=unit(.7*recent+.3*progress),
                       last_measured_progress=progress)
        row.update(learning_last_attempt_status=("failed" if details.get("error") else
                   "retrieval_only" if observation_only and not progress else "measured"),
                   learning_counts=counts,learning_evidence=credits,unproductive_attempts=attempts,
                   method_attempts=methods,stagnation_score=unit(.7*fraction(row.get("stagnation_score"),0.)+.3*bool(failed)))
        store.put("interests",cid,row);scores[cid]=progress
    return scores

def signature(text):
    # Remove superficial politeness, but not scope, negation, numbers, or outcome predicates.
    x=key(text)
    x=re.sub(r"(?:について|に関して)(?=比較|照合|確認|調査)","を",x)
    x=x.replace("突き合わせる","比較する").replace("照らし合わせる","比較する")
    for t in ("について","に関して","を明らかにする","を調べる","を確認する","してください"):
        x=x.replace(t,"")
    return x

def equivalent(a,b):
    # Require matching criteria as well as sufficiently equivalent descriptions and privacy.
    if bool(a.get("private",True))!=bool(b.get("private",True)):
        return False
    a0,b0=map(signature,(a.get("description",""),b.get("description","")))
    a1,b1=map(signature,(a.get("criterion",""),b.get("criterion","")))
    if not a0 or not b0:return False
    for x,y in ((a0,b0),(a1,b1)):
        if bool(x)!=bool(y) or re.findall(r"[0-9]+|以降|未満|以前|禁止|否定|不使用|しない|不可|必須|任意|のみ|まで|以外",x)!=re.findall(r"[0-9]+|以降|未満|以前|以外|禁止|否定|不使用|しない",y):
            return False
    return (a0==b0 or overlap(a0,b0)>=.83) and (a1==b1 or overlap(a1,b1)>=.9)

def merge_records(root,other):
    a,b=root["id"],other["id"]
    for field in ("related_interests","originating_events","dependencies","parent_goal_ids",
                  "planning_evidence_ids","result_evidence_ids","activity_ids"):
        root[field]=list(dict.fromkeys(k for k in [*root.get(field,[]),*other.get(field,[])] if k not in {a,b}))
    by_id={}
    for outcome in [*other.get("outcomes",[]),*root.get("outcomes",[])]:
        by_id[outcome.get("thought_id") or digest(outcome)]=outcome
    root["outcomes"]=list(by_id.values())
    root["progress"]=max(root.get("progress",0),other.get("progress",0))
    root["consecutive_unproductive"]=min(root.get("consecutive_unproductive",0),other.get("consecutive_unproductive",0))
    if root.get("status")!="achieved":
        if other.get("status")=="achieved":root["status"]="achieved"
        elif other.get("status")=="review":root["status"]="review"
        elif other.get("status")=="active" and root.get("status")=="candidate":root["status"]="active"
    root["merged_aliases"]=list(dict.fromkeys([*root.get("merged_aliases",[]),b,*other.get("merged_aliases",[])]))
    root["updated_at"]=now()
    other.update(status="abandoned",merged_into=a,updated_at=now())

def current_generation_conflict(text,generation):
    for clause in re.split(r"[。！？\n]",str(text)):
        clause=re.sub(r"「[^」]*」|『[^』]*』","",clause)
        if re.search(r"過去|当時|以前|時点|時代|獲得|旧世代|親世代|前世代",clause) and not re.search(r"現在|今|現行",clause):
            continue
        for match in re.finditer(r"(?:現在|今|現行|自己認識|自分は|私(?:は|の)|自身(?:は|の)|^\s*)[^、。\n]{0,25}?第\s*([0-9０-９]+)\s*世代",clause):
            if int(match.group(1))!=generation:
                return True
    return False
