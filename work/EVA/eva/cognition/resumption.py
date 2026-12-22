"""Bounded reconciliation of saved public research questions.

Only explicitly registered owner topics or witnessed public queries are eligible.
Private memories, local documents and model-edited queries are not authorities.
"""
from dataclasses import asdict

from ..kernel import ThoughtCandidate, digest, now
from .continuity import foreign_prose
from .semantic import normalized
from .inquiry_threads import related
from .research_origin import source as verified_source


def _relevant(aim, question, outbound):
    return aim is None or related(aim, question+" "+outbound) >= .20


def _signature(outbound, owner_scope=None):
    binding=["existing-public-question",outbound.casefold()]
    return digest(binding+owner_scope if owner_scope else binding)


def _place(store, candidate, *, concept_ids=(), goal_ids=()):
    outbound=candidate["public_excerpt"]
    owner_scope=candidate.get("owner_scope")
    sig=_signature(outbound,owner_scope)
    key="public-followup:"+sig
    if store.get("operational",key):
        return
    question=candidate["question"]
    sid=candidate["event_id"]
    sources=candidate["source_ids"]
    row=ThoughtCandidate("Planning",[sid],list(concept_ids)[:5],question,"research",
                         .45,.28,.32,.62,.58,id=sig,grounding=sig,
                         goal_ids=[],evidence_ids=sources)
    with store.transaction():
        if store.get("operational",key):
            return
        row.goal_ids=[g for g in list(goal_ids)[:4]
                      if (goal:=store.get("goals",g,{})) and not goal.get("private")]
        thought={**asdict(row),"question":question,"search_query":outbound,
                 "resume_origin":"verified_public_question","private":bool(owner_scope),"contributions":[]}
        if owner_scope:
            with store.local_experience():
                store.put("thoughts",sig,thought)
        else:
            store.put("thoughts",sig,thought)
        store.put("operational",key,{"kind":"autonomous_public_handoff","state":"placed","thought_id":sig,
                    "event_id":sid,"source_ids":sources,"question":question,"at":now(),"gap":"information",
                    "selected":"public_research","reason":candidate.get("authority","verified_public_witness"),
                    "considered":{"cost":"provider_cooldown_and_budget","possible_gain":"new_public_source_claims"}})
    return sig


def _known(store, outbound, owner_scope=None):
    return (store.get("operational","public-followup:"+_signature(outbound,owner_scope))
            or any(normalized(src.get("query","")).strip().casefold()==outbound.casefold()
                   for _,src in store.rows("research_sources",120))
            or any(r.get("proposed_activity")=="research" and not r.get("private")
                   and normalized(r.get("search_query") or r.get("question","")).strip().casefold()==outbound.casefold()
                   for _,r in store.rows("thoughts",120,status="candidate")))


def recover_public(app, *, preview=False, event_id=None, aim=None, for_session=False, include_owner=False):
    store=app.store
    if not app.research.allowed():
        return
    for _, entry in store.rows("operational",1,kind="autonomous_public_handoff"):
        if entry.get("state")=="placed" and store.get("thoughts",entry["thought_id"],{}).get("status") in {"candidate","running"}:
            return
    web_epoch = store.web_permission_epoch() if include_owner else None
    for key, scope in (store.rows("permissions",40,kind="owner_public_topic") if web_epoch is not None else []):
        query=scope.get("query","")
        revision=scope.get("revision")
        if not isinstance(revision,str) or not revision:
            continue
        approval_id=key+":"+revision
        if (not isinstance(query,str) or not 0<len(query)<=105 or not query.isprintable()
            or key!="owner-public-topic:"+digest(query.casefold()) or event_id not in (None,approval_id)
            or (preview and not for_session and store.get("operational","center-seen:public:"+approval_id))
            or not _relevant(aim,query,query) or _known(store,query,[key,revision])):
            continue
        candidate={"event_id":approval_id,"question":query,"source_ids":[],"public_excerpt":query,
                   "authority":"owner_approved_exact_topic","owner_scope":[key,revision],"owner_web_epoch":web_epoch}
        return candidate if preview else _place(store,candidate)
    workspace = store.get("operational","workspace",{}).get("unresolved_questions",[])[-25:]
    seen = {item.get("event_id") for item in workspace}
    # A committed public follow-up may be missing from the derived workspace
    # after restart or pruning. Reuse its own verified public provenance only.
    orphaned = [{"event_id":key,"question":event.get("content",{}).get("question")}
                for key,event in store.rows("events",24,source="research",event_type="research_followup",status="processed")
                if key not in seen and isinstance(event.get("content",{}).get("question"),str)]
    for item in [*reversed(workspace), *orphaned]:
        item_event=item.get("event_id","")
        if event_id is not None and item_event!=event_id:
            continue
        if preview and not for_session and store.get("operational","center-seen:public:"+item_event):
            continue
        event=store.get("events",item_event,{})
        prov=event.get("provenance",{})
        body=event.get("content",{})
        if (item.get("resolved_at") or event.get("source")!="research" or
            event.get("event_type")!="research_followup" or event.get("_local_experience") or
            prov.get("private") or prov.get("local_document")):
            continue
        # The research pipeline sets content.question independently of the workspace's model contributions.
        query=normalized(item.get("question","")).strip()
        if not query or query!=normalized(body.get("question","")).strip() or foreign_prose(query) or len(query)>105:
            continue
        sources=[(sid,src) for sid in event.get("related_memory_ids",[])[:12]
                 if (src:=verified_source(store,sid))]
        providers={"Wikipedia","Crossref","URL"}
        if store.get("permissions","web",{}).get("arxiv") is True:
            providers.add("arXiv")
        matched=[sid for sid,src in sources if src.get("provider") in providers and
                 not src.get("_local_experience") and not src.get("private") and
                 src.get("url","").startswith("https://") and normalized(src.get("question","")).strip()==query and
                 set(src.get("claim_ids",[])) & set(body.get("claim_ids",[]))]
        outbound=None
        # Only use public raw substrings in the outbound query. A stored
        # model-written question motivates the action but is not sent.
        for sid in matched:
            src=store.get("research_sources",sid,{})
            raw=normalized(src.get("body",""))
            for ident in sorted(set(src.get("claim_ids",[])) & set(body.get("claim_ids",[]))):
                claim=store.get("knowledge_claims",ident,{})
                quote=normalized(claim.get("evidence",""))
                subject=normalized(claim.get("subject",""))
                predicate=normalized(claim.get("predicate",""))
                if (claim.get("provenance",{}).get("source_id")==sid and not claim.get("_local_experience")
                    and not claim.get("provenance",{}).get("private")
                    and quote and quote in raw and subject and subject in quote and predicate and predicate in quote
                    and len(subject+" "+predicate)<=105 and related(query,subject+" "+predicate)>=.19):
                    outbound=subject+" "+predicate
                    break
            if outbound:
                break
        if not outbound or not _relevant(aim,query,outbound) or _known(store,outbound):
            continue
        candidate={"event_id":event["id"],"question":query,"source_ids":matched,"public_excerpt":outbound}
        if preview:
            return candidate
        return _place(store,candidate,concept_ids=item.get("concept_ids",[]),goal_ids=item.get("goal_ids",[]))


def record_public_outcome(app, item, details):
    """Feedback only; local inquiry details never enter provider requests."""
    if item.get("resume_origin")!="verified_public_question":
        return
    store=app.store
    key="public-followup:"+item["id"]
    base=store.get("operational",key,{})
    if not base:
        return
    novel=[]
    for cid in details.get("knowledge_ids",[])[:8]:
        claim=store.get("knowledge_claims",cid,{})
        provenance=claim.get("provenance",{})
        sid=provenance.get("source_id")
        source=store.get("research_sources",sid or "",{})
        if (source and not provenance.get("private") and not claim.get("_local_experience")
                and sid not in base["source_ids"] and sid in details.get("sources",[])):
            novel.append(cid)
    result={"status":"new_source_claims" if novel else "no_new_verified_source_claims",
            "attempt_id":item["id"], "source_ids":details.get("sources",[]),
            "new_evidence_ids":novel,"error":bool(details.get("error")),
            "scope":"public_source_claims_not_local_hypothesis_proof","at":now()}
    store.put("operational",key,{**base,**result,"state":"finished"})
    for tid,thread in store.rows("inquiry_threads",80):
        aim=thread.get("next_question") or thread.get("question") or thread.get("hypothesis") or ""
        query=base["question"]
        # Topic similarity is only a navigation link, never proof that the
        # public research answers the private question.
        if aim and (normalized(aim).strip()==query or related(aim,query)>=.55):
            with store.local_experience():
                store.put("inquiry_threads",tid,{**thread,"public_resolution":result})
    app.activity_sleep.set()
