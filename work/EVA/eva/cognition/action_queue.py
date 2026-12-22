"""Evidence lane for observation-based questions and learning gaps.

Schedules only existing read-only inquiry and isolated learning handlers. Source
IDs are resolved by those handlers, never executed or interpreted as commands.
"""
from __future__ import annotations

from ..kernel import digest, elapsed, now
from . import experience_context
from .inquiry_threads import related


def context(store, aim, sources):
    rows,_=experience_context.select(store,aim,mode="activity",
            event={"content":{"result_evidence_ids":list(sources)}})
    return rows


def _persist(store, row):
    with store.local_experience():
        store.put("thoughts",row["id"],row)


def _plan(app, route, value):
    store=app.store
    if route=="local_inquiry":
        ref=[r for raw in value.get("refs",[]) if (r:=app.inquiry_threads.extract(raw))]
        fresh=value.get("fresh_refs") or app.inquiry_threads._fresh(value)
        refs={r["sha256"]:r["document_id"] for r in [*ref,*fresh]}
        key=value["id"]
        question=value.get("next_question") or value.get("question") or value.get("hypothesis")
        reason="no_verified_source" if not ref else "needs_independent_source" if len(refs)<2 else ""
        signature=[key,*sorted(refs)]
        payload={**value,"fresh_refs":fresh}
        weight=.64
        if not ref:
            app.inquiry_threads._put(value,"failed",reason="no_verified_source")
        elif reason and value.get("state")!="awaiting_evidence":
            app.inquiry_threads._put(value,"awaiting_evidence",reason="no_distinct_related_source")
        source_ids=list(refs.values())
        links=[key]
        origin_table="inquiry_threads"
    else:
        item, origin, groups=value
        key=item["origin_id"]
        question=origin["aim"]
        links=[key]
        source_ids=list(dict.fromkeys([*(x for x in origin["refs"] if x),*
                   (doc_id for _,group in groups.values() for split in ("training","holdout","replay")
                    for doc_id,_,_ in group[split])]))
        payload=value
        signature=[item["id"]]
        reason="" if source_ids or origin["goals"] else "missing_grounding"
        weight=.59 if groups else .42
        origin_table=item["origin_table"]
    if not question:
        return None
    id=digest(["grounded-action",route,signature])
    old=store.get("thoughts",id,{})
    evidence=context(store,question,[*links,*source_ids])
    events=[store.get("events",s,{}) for s in source_ids]
    concepts=list(dict.fromkeys([*(c for s in links for c in store.get(origin_table,s,{}).get("concept_ids",[])),
                                 *(c for event in events for c in event.get("concept_ids",[]))]))
    concepts=[c for c in concepts if store.get("concepts",c)]
    # Related past conclusions can guide the comparison. They are not raw
    # observations, new measurements, or supervised training inputs.
    row={**old,"id":id,"activity_route":route,"origin_module":"Curiosity" if route=="local_inquiry" else "Metacognition",
         "proposed_activity":route,"hypothesis":question[:300],"question":question[:180],
         "triggering_event_ids":[s for s in source_ids if store.get("events",s)][:4],
         "concept_ids":concepts[:5],
         "evidence_ids":list(dict.fromkeys([*links,*source_ids[:8],*(r["id"] for r in evidence)])),
         "origin_id":key,"origin_table":origin_table,"grounding":digest(signature),"private":True,
         "registered_at":old.get("registered_at") or now()}
    if reason:
        if (old.get("status"),old.get("decision"),old.get("evidence_ids"))!=("waiting",reason,row["evidence_ids"]):
            _persist(store,{**row,"status":"waiting","priority":None,"decision":reason})
        return None
    if old.get("status")=="done" and old.get("decision") not in {"waiting_model","interrupted"}:
        return None
    for old_id, previous in store.rows("thoughts", 28, origin_id=key, activity_route=route):
        if route=="local_inquiry" and old_id!=id and previous.get("status")=="waiting":
            _persist(store,{**previous,"status":"deferred","decision":"new_source_available"})
    priority=weight+min(.27,max(0.,elapsed(row["registered_at"]))/450)
    row={**row,"status":"candidate","priority":priority,"decision":"ready_grounded"}
    _persist(store,row)
    return row,payload,evidence


def choose(app, review, inquiry, experience, *, resolve=None):
    plans=[]
    # Skip archived/completed first rows rather than hiding subsequent work.
    for value in inquiry:
        if plan:=_plan(app,"local_inquiry",value):
            plans.append(plan)
            break
    decision=resolve(plans[0][0]["origin_id"] if plans else None) if resolve else None
    if decision and experience and experience[0]["origin_id"]==decision[1]["origin_id"]:
        experience=None  # The resolution lane can pass its own diagnosis to the same lab.
    if experience and (plan:=_plan(app,"experience_learning",experience)):
        plans.append(plan)
    # The review of a newly indexed source remains an independent entry.
    # Reserve one opportunity in three for review to prevent a busy old
    # inquiry from starving sources. This never runs an ineligible job.
    if review and (not plans or app.tick_count%3==0):
        app.store.put("operational","activity_dispatch",{"at":now(),"decision":"indexed_source_review"})
        for row,_,_ in plans:
            _persist(app.store,{**row,"decision":"indexed_source_review_first"})
        return "observation_review",app._review_observation(review)
    if decision and (not plans or decision[0]>max(p[0]["priority"] for p in plans)):
        from . import resolution
        return "inquiry_resolution", resolution.run(app,decision)
    if not plans:
        return None
    row,payload,evidence=max(plans,key=lambda p:(p[0]["priority"],p[0]["id"]))
    for other,_,_ in plans:
        if other["id"]!=row["id"]:
            _persist(app.store,{**other,"decision":"other_grounded_activity_first"})
    return row["activity_route"], run(app,row,payload,evidence)


def _knowledge_thread(app, row):
    """Link only already validated reviews that share provenance and topic."""
    key=row["origin_id"]
    if row["origin_table"]=="inquiry_threads" and app.store.get("inquiry_threads",key):
        return key
    source_ids=set(row["evidence_ids"])
    for _,review in app.store.rows("observation_reviews",24,state="reviewed"):
        for name in ("question","hypothesis"):
            part=review.get("artifacts",{}).get(name,{})
            if (part.get("text") and related(row["hypothesis"],part["text"])>=.34
                and any(ref.get("document_id") in source_ids for ref in part.get("refs",[]))):
                if thread:=app.inquiry_threads.ingest(review):
                    return thread
    return None


async def run(app, row, payload, evidence):
    store=app.store
    route=row["activity_route"]
    running={**row,"status":"running","decision":"selected_grounded","started_at":now()}
    _persist(store,running)
    store.put("operational","activity_dispatch",{"at":now(),"decision":"selected_grounded","thought_id":row["id"],"lane":route})
    try:
        if route=="local_inquiry":
            result=await app.inquiry_threads.run(payload,experience=evidence)
            record=result.get("result",{})
            entry=(result.get("history") or [{}])[-1]
            ok=record.get("status")=="measured" and entry.get("request_id")==result.get("request_id")
            # Exact verdict belongs to the original inquiry ledger. Do not
            # infer gain, general validity or confidence from executing a check.
            summary={"kind":record.get("kind"),"consistent":record.get("consistent"),
                     "hypothesis_updated":entry.get("hypothesis_updated") if ok else None,
                     "scope":record.get("scope"),"related_question":result.get("question"),
                     "next_question":entry.get("next_question") if ok else None}
            eids=[e["document_id"] for e in entry.get("evidence",[]) if e.get("document_id")] if ok else []
            canon_ref=result["id"]
            reason=result.get("reason")
        else:
            result=await app.experience_learning.run(payload,experience=evidence)
            ok=result.get("state") in {"applied","adopted"}
            canonical=result.get("result") or {}
            summary={"gap":result.get("gap"),"proposed_task":result.get("proposed_task"),
                     "skill_id":result.get("skill_id"),"scope":canonical.get("scope")}
            eids=[e["id"] for e in result.get("evaluation",[]) if e.get("id")] if ok else []
            canon_ref=result["id"]
            reason=result.get("reason")
        state=result.get("state")
        if state in {"awaiting_evidence","waiting_model","interrupted"}:
            stored_state="waiting"
        else:
            stored_state="done"
        if route=="experience_learning" and state=="classified":
            if result.get("gap")=="information":
                stored_state,reason="waiting","needs_related_observation"
            elif result.get("gap")=="knowledge":
                thread=_knowledge_thread(app,row)
                stored_state,reason="waiting","linked_local_inquiry" if thread else "needs_verified_local_references"
                summary["linked_inquiry_id"]=thread
            elif result.get("gap")=="unclear":
                stored_state,reason="waiting","uncertain_gap"
        if state=="rejected" and reason=="no_grounded_compatible_dataset":
            stored_state,reason="waiting","needs_validated_examples"
        key=digest(["grounded-outcome",row["id"],result.get("request_id") or result.get("at")])
        # Separate from ordinary bandit history; no fabricated reward or
        # evidence gain enters existing learned selection policies.
        store.put("operational","activity-result:"+key,{"id":key,"kind":"grounded_activity_result",
                  "state":state,"decision":reason,"at":now(),"route":route,"thought_id":row["id"],
                  "origin_id":row["origin_id"],"source_record":canon_ref,
                  "input_evidence_ids":row["evidence_ids"],"result_evidence_ids":eids,
                  "measured":ok,"result":summary})
        _persist(store,{**running,"status":stored_state,"decision":reason or state,
                        "outcome_id":key,"result_state":state})
    except BaseException as exc:
        from asyncio import CancelledError
        label="interrupted" if isinstance(exc,CancelledError) else type(exc).__name__
        _persist(store,{**running,"status":"waiting","decision":label})
        raise
    finally:
        app.activity_sleep.set()
