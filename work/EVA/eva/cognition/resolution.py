"""Resolve a saved inquiry without requiring an independent document first.

Proposals are local, typed and bounded; a reproducible computation is not a
verified world claim. Public retrieval has a separate, already-approved origin.
"""
from __future__ import annotations

import asyncio
import json
from itertools import islice
from time import monotonic

from ..dsl import SIGNATURES, TYPES, node, validate
from ..intelligence.backends import InferenceRequest
from ..kernel import digest, elapsed, now, uid
from ..laboratory import evaluate_worker
from ..observation_feed import publish
from . import experience_context as shared, resolution_retrieval as retrieval
from .continuity import japanese_prose, overlap
from .inquiry_threads import related
from .semantic import normalized
from .experience_learning import unique
from . import resolution_phases as stage

MAX_PER_QUESTION = 8
BUDGET_POLICY = 2


def budget_profile(app):
    # No timestamp or transient availability: do not retry identical inputs
    # every tick or on reboot. A route/limit change or relevant new evidence
    # can wake the same question without discarding its previous execution.
    return digest([BUDGET_POLICY,app.store.get("operational","inference",{}),
                   [(key,m.get("context_length"),backend.generation_tokens,backend.schema_format)
                    for key,m in app.router.ranked(InferenceRequest("think",[],local_only=True))
                    if (backend:=app.registry.backends.get(m["backend_id"]))],
                   getattr(app.resources,"mode","AUTO"), app.resources.budget().token_budget])


def legacy_budget(row):
    return row.get("state") in {"waiting_model","rejected"} and row.get("reason") in {"PromptBudgetExceeded","IncompleteGeneration"}


def ranked_sources(raw, old, intent):
    unique=[]
    for ref in raw:
        if retrieval.distinct(ref,unique):
            unique.append(ref)
    found={retrieval.identity(ref) for ref in old.get("followup_refs",[])}
    anchor=unique[:1]
    tail=sorted(unique[1:],key=lambda r:(retrieval.identity(r) in found,related(intent,r["text"])),reverse=True)
    # Only change ordering after search; initial S IDs remain stable for an
    # identical set of saved snapshots.
    return anchor+(tail if found else unique[1:])


def measured_packet(value):
    # Large arrays are retained in SQLite; the model sees a locator, never a
    # shortened array passed off as the measured result.
    from ..intelligence.prompt_budget import compact,estimate
    if estimate(compact(value))<=480:
        return value
    return {"status":"full_result_saved","id":value.get("id"),
            "knowledge_status":value.get("knowledge_status"),
            "next_question":value.get("next_question")}



def persist(app, row, state, **extra):
    value = {**row, **extra, "state":state, "at":now()}
    with app.store.local_experience():
        app.store.put("operational",row["id"],value)
    publish(app.store,"resolution_"+state, request_id=value.get("request_id"), task="think",
            reason=value["state"], thread_id=row["origin_id"])
    return value


def _values(refs):
    """Only native, bounded JSON values from the exact saved spans; no
    model-transcribed numbers or fields. Text is also available verbatim."""
    values = {}
    for label,ref in refs.items():
        values[label] = ("text",ref["text"])
        try:
            native=json.loads(ref["text"], object_pairs_hook=unique)
        except (ValueError,RecursionError):
            continue
        def expose(key,v):
            from ..dsl import typecheck
            kind=next((t for t in ("num","bool","text","nums","texts","graph")
                       if (not isinstance(v,list) or v) and typecheck(v,t)),None)
            if kind:
                values[key]=(kind,v)
        if type(native) is dict:
            for key,val in islice(native.items(),12):
                if key and len(key)<=40 and key.isprintable():
                    expose(label+"."+key,val)
        else:
            expose(label+".value",native)
    return values


def labelled_text_values(refs):
    """Strict, line-level label: scalar [unit]. No guesses about units, spans,
    relationships, or directions; uncertain/multiple values remain raw text."""
    import math
    import re
    pattern=re.compile(r"([^:：\n\r]{1,60})[:：]\s*([+-]?[0-9]{1,12}(?:\.[0-9]{1,12})?)"
                       r"\s*([a-zA-Zµμ°%/²³][a-zA-Z0-9µμ°%/·²³ ^-]{0,18}|[\u3040-\u30ff\u4e00-\u9fff]{1,4})?")
    out={}
    for label,ref in refs.items():
        if not ref["file"].lower().endswith((".txt",".md",".rst")):
            continue
        for n,line in enumerate(ref["text"].splitlines()[:20],1):
            match=pattern.fullmatch(line.strip())
            if not match:
                continue
            field,number,unit=match.groups()
            value=float(number) if "." in number else int(number)
            if math.isfinite(value):
                out[f"{label}._line{n}"]={"value":value,"label":field.strip(),"unit":unit or ""}
    return out


def operation_catalogue(values, skills):
    # Typed closure: only operators with reachable inputs. AST validation
    # still enforces requirements not expressible as a signature (e.g. bodies).
    known={v[0] for v in values.values()} | {"num","bool"}
    ops={}
    signatures={**SIGNATURES,**{f'call K{i}':((r["input_type"],),r["output_type"])
                                 for i,r in enumerate(skills,1)}}
    while True:
        before=len(known)
        for name,(args,out) in signatures.items():
            if all(t in known for t in args):
                ops[name]=",".join(args)+" → "+out
                known.add(out)
        if len(known)==before:
            break
    # Skill signatures are supplied once in the independently budgeted skills list.
    return {k:v for k,v in ops.items() if not k.startswith("call ")}


def compile_expression(text, values, aliases, inherited):
    data=json.loads(text, object_pairs_hook=unique)
    used=set()
    count=0
    def compile_node(v,depth=0):
        nonlocal count
        count+=1
        if depth>10 or count>64 or type(v) is not dict:
            raise ValueError("analysis_expression_limit")
        op,kind=v.get("op"),v.get("type")
        if type(op) is not str or type(kind) is not str or kind not in TYPES:
            raise ValueError("analysis_schema")
        if op=="evidence":
            key=v.get("ref")
            if set(v)!={"op","type","ref"} or type(key) is not str or key not in values or values[key][0]!=kind:
                raise ValueError("unbound_evidence")
            used.add(key)
            return node("const",kind,value=values[key][1])
        if op=="const":
            if set(v)!={"op","type","value"} or kind not in {"num","bool"} or v["value"] not in (-1,0,1,2):
                raise ValueError("analysis_constant")
            return v
        params={}
        allowed={"op","type","args"}
        if op=="call":
            allowed.add("skill")
            key=v.get("skill")
            if type(key) is not str or key not in aliases:
                raise ValueError("analysis_skill")
            params["skill"]=aliases[key]
        if set(v)-allowed or type(v.get("args",[])) is not list or len(v.get("args",[]))>3:
            raise ValueError("analysis_schema")
        if op in {"input","const","evidence"}:
            raise ValueError("analysis_schema")
        return node(op,kind,*(compile_node(arg,depth+1) for arg in v.get("args",[])),**params)
    ast=compile_node(data)
    program={"input_type":"bool","output_type":ast["type"],"ast":ast}
    if not used or data.get("op") in {"evidence","const"}:
        raise ValueError("no_evidence_bound_operation")
    validate(program,inherited)
    return program,sorted(used)


def old_citation_failure(row):
    return row.get("state")=="rejected" and row.get("reason")=="invalid_interpretation_evidence"


def eligible(app, *, route_ready, resource_ok, legacy_key=None):
    store=app.store
    if not route_ready or not resource_ok:
        return
    # When there is no work, avoid rescanning the evidence store every tick.
    # New documents/inquiries and local model discovery bypass the quiet cache.
    started=monotonic()
    stamp=(legacy_key,*(store.db.execute(f"SELECT MAX(updated), count(*) FROM {table}").fetchone()[:]
                       for table in ("inquiry_threads","observed_documents","skills","research_sources")))
    catalogue_at=stamp[2][0]
    profile=budget_profile(app)
    stamp=(*stamp,profile)
    cached=getattr(app,"_quiet_resolution_scan",None)
    if cached and cached[0]==stamp and started-cached[1]<10:
        return
    runnable=[]
    for key,thread in reversed(store.rows("inquiry_threads",80)):
        if thread.get("state") not in {"candidate","awaiting_evidence","reviewed","failed"}:
            continue
        applied=thread.get("skill_application") or {}
        prior=store.get("operational",thread.get("resolution_id") or "",{})
        if not prior:
            prior=next((r for _,r in store.rows("operational",MAX_PER_QUESTION,kind="inquiry_resolution",origin_id=key)
                        if (legacy_budget(r) or old_citation_failure(r)) and r.get("question")== (thread.get("next_question") or thread.get("question") or thread.get("hypothesis"))
                        and r.get("hypothesis")==thread.get("hypothesis")), {})
        budget_prior=(prior.get("state") in {"budget_blocked","inference_blocked"} or legacy_budget(prior))
        retry_legacy_citation=old_citation_failure(prior)
        unfinished=budget_prior or retry_legacy_citation or bool((prior.get("executions") or prior.get("phase_progress")) and prior.get("state") in
                        {"continuing","waiting_model","planning","evaluating","interrupted"})
        if key==legacy_key and not unfinished and not thread.get("center_origin"):
            continue
        if (applied and prior.get("selected")=="learn" and prior.get("state")=="completed" and
                prior.get("question")== (thread.get("next_question") or thread.get("question") or thread.get("hypothesis")) and
                prior.get("methods",{}).get("public_research",{}).get("linked_outcome")==thread.get("public_resolution")):
            continue  # Its own newly adopted capability must not retrigger the same job.
        result=thread.get("result") or {}
        if thread.get("state")=="reviewed" and result.get("status")=="measured" and result.get("consistent") is not False and not thread.get("next_question"):
            continue
        question=thread.get("next_question") or thread.get("question") or thread.get("hypothesis")
        if not question:
            continue
        refs=[ref for raw in thread.get("refs",[])[:5] if (ref:=app.inquiry_threads.extract(raw))]
        if not refs:
            continue  # legacy unverified records retain existing handling
        skill_rows=app.evolution.skill_catalog()
        histories,_=shared.select(store,question,mode="activity",
                   event={"id":key,"content":{"result_evidence_ids":[key,*(r["document_id"] for r in refs)]}},
                   exclude_tables={"operational"})
        # Results of this resolver cannot trigger themselves. Related independent
        # evidence may do so; an operational notification is not evidence.
        histories=[x for x in histories if x["refs"][0]["table"]!="operational"
                   and not any(r["id"]==key and r["table"]=="inquiry_threads" for r in x["refs"])][:3]
        learning=app.experience_learning.next(route_ready=route_ready, origin_key=key) if resource_ok else None
        ready_tables={}
        for label,entry in (learning[2].items() if learning else ()):
            try:
                app.experience_learning._examples(entry[1])
            except ValueError:
                continue
            ready_tables[label]=entry
        public=thread.get("public_resolution")
        ids=[r["id"] for r in histories]
        inputs=[(r["sha256"],r["chunk_id"],r["line"],r["end_line"],digest(r["text"])) for r in refs]
        fingerprint_items=[question,thread.get("hypothesis"),inputs,sorted(ids),
                     sorted(i for v,g in ready_tables.values() for split in ("training","holdout","replay") for _,i,_ in g[split]),
                     sorted(r["id"] for r in skill_rows), (public or {}).get("new_evidence_ids",[])]
        base_id="inquiry-resolution:"+digest([key,digest(fingerprint_items)])
        old_base=store.get("operational",base_id,{})
        witnesses=retrieval.linked(app,thread)
        base_refs=list(refs)
        for related_ref in witnesses:
            if len(base_refs)>=5:
                break
            if retrieval.distinct(related_ref,base_refs):
                base_refs.append(related_ref)
        before_resume_refs=base_refs
        resumed=None
        before_catalogue=prior.get("catalogue_at")
        if ((not unfinished or budget_prior) and prior.get("state") in {"completed","waiting","rejected","budget_blocked","inference_blocked"} and
                prior.get("question")==question and before_catalogue and catalogue_at and catalogue_at>before_catalogue):
            memo=getattr(app,"_resolution_reopen_probe",{})
            app._resolution_reopen_probe=memo
            marker=(key,prior["id"],catalogue_at)
            if marker not in memo:
                if len(memo)>=100:
                    memo.clear()
                prior_missing=prior.get("missing") or next((e["proposal"]["missing"] for e in reversed(prior.get("executions",[]))
                                                            if e["proposal"]["missing"]),"")
                later=(thread.get("analysis_feedback") or [{}])[-1].get("next_question")
                resume_target=" ".join(p for p in (question,later) if p)
                found,_,probe=retrieval.search(app,resume_target,prior_missing,base_refs,histories,witnesses,
                                               newer_than=before_catalogue)
                memo[marker]=(found,probe)
            found,probe=memo[marker]
            if found:
                base_refs=[*base_refs[:max(1,5-len(found))],*found][:5]
                resumed=probe
        extras=[retrieval.identity(r) for r in before_resume_refs[len(refs):]]
        if extras:
            fingerprint_items.append(extras)
        # A v1 completed review was only a receipt, not actual reconsideration.
        # Recover it once on the same stored evidence; old genuine waits remain quiet.
        if old_base.get("selected")=="review" and old_base.get("state")=="completed" and not old_base.get("executions"):
            fingerprint_items.append("review_continuation_v2")
        fingerprint=digest(fingerprint_items)
        budget_fingerprint=fingerprint
        if resumed:
            fingerprint=digest([fingerprint,resumed["retrieved"]])
        if (prior.get("state")=="completed" and prior.get("reason")=="document_interpretation_recorded"
                and prior.get("question")==question and prior.get("hypothesis")==thread.get("hypothesis")
                and not resumed and prior.get("origin_refs")==[list(retrieval.identity(r)) for r in refs]):
            continue  # Unrelated new memories/skills do not reopen a documentary answer.
        if (prior.get("state") in {"waiting","completed","rejected"} and not legacy_budget(prior) and not retry_legacy_citation
                and prior.get("budget_input")==budget_fingerprint and not resumed):
            continue
        rid=prior["id"] if unfinished and prior.get("question")==question else "inquiry-resolution:"+digest([key,fingerprint])
        old=store.get("operational",rid,{})
        if not old and legacy_budget(old_base):
            rid,old=base_id,old_base
        if old_citation_failure(old):
            # Old validator discarded the reason. Retain the obsolete receipt
            # separately; initialize only the reading, not completed searches.
            old={**old,"legacy_citation_receipt":old.get("phase_progress",{}).get("read"),
                 "executions":[e for e in old.get("executions",[]) if e.get("result",{}).get("reason")!="invalid_interpretation_evidence"],
                 "phase_progress":{},"phase_scope":None,"model_attempts":0,"state":"continuing"}
        if legacy_budget(old):
            old={**old,"model_attempts":0}
        elif old.get("state") in {"waiting","completed","rejected"}:
            continue
        if (old.get("state") in {"budget_blocked","inference_blocked"} and old.get("budget_profile")==profile
                and old.get("budget_input")==budget_fingerprint and not resumed):
            continue
        prior_runs=store.rows("operational",MAX_PER_QUESTION,kind="inquiry_resolution",origin_id=key)
        other_attempts=sum(max(1,len(entry.get("executions") or ())+entry.get("model_attempts",0))
                           for rid0,entry in prior_runs if rid0!=rid)
        remaining=MAX_PER_QUESTION-other_attempts
        if remaining<=0 or len(old.get("executions",[]))+old.get("model_attempts",0)>=remaining:
            continue
        if old.get("executions"):
            current_extras=found if resumed else []
            base_refs=list(refs[:1])
            for candidate in [*current_extras,*old.get("followup_refs",[]),*old.get("provided_refs",[]),*refs[1:],*witnesses]:
                if len(base_refs)>=5:
                    break
                if (ref:=app.inquiry_threads.extract(candidate)) and retrieval.distinct(ref,base_refs):
                    base_refs.append(ref)
        if old.get("state")=="waiting_model" and not legacy_budget(old) and elapsed(old["at"])<60:
            continue
        plan={"id":rid,"kind":"inquiry_resolution","origin_id":key,"question":question,
              "hypothesis":thread.get("hypothesis"),"reference_ids":list(dict.fromkeys(r["document_id"] for r in base_refs)),
              "experience_ids":ids,"provided_refs":base_refs,"origin_refs":[list(retrieval.identity(r)) for r in refs],"status_at_start":thread["state"],"remaining_budget":remaining-old.get("model_attempts",0),
              "catalogue_at":catalogue_at if resumed or not unfinished else old.get("catalogue_at",catalogue_at),
              "budget_profile":profile,"budget_input":budget_fingerprint,
              "resumed_search":old.get("resumed_search") if unfinished else resumed}
        methods={"review":{"eligible":not any(e.get("executed")=="review" for e in old.get("executions",[])),
                           "cost":"bounded_local_retrieval",
                           "possible_gain":"retrieve_unread_evidence"},
                 "compute":{"eligible":True,"cost":"two_bounded_local_runs","possible_gain":"reproducible_local_result"},
                 "learn":{"eligible":bool(ready_tables),"cost":"isolated_training_holdout_replay",
                          "possible_gain":"reusable_procedure","blocked":None if ready_tables else "no_validated_examples"},
                 "public_research":{"eligible":False,"cost":"approved_provider_budget","blocked":"separately_scoped_public_origin_required",
                                    "linked_outcome":public,
                                    "permitted":app.research.allowed()},
                 "wait":{"eligible":True,"cost":"none","possible_gain":"none_without_new_information"}}
        # Planning can still find a gap with one source; it does not make every
        # proposed action runnable. Use age/ability readiness only for scheduling.
        runnable.append((.99 if old.get("executions") else .70 if thread.get("center_origin") else .57+(.08 if ready_tables else 0),
                         {**plan,"methods":methods},base_refs,histories,skill_rows,learning,ready_tables,old,witnesses))
        if len(runnable)>=2:
            break
    if not runnable:
        app._quiet_resolution_scan=stamp,started
    return max(runnable,key=lambda x:x[0],default=None)


async def run(app, job):
    _,row,raw,histories,catalog,learning,datasets,old,witnesses=job
    store=app.store
    request=uid()
    started=monotonic()
    executions=list(old.get("executions",[]))
    row=persist(app,{**old,**row},"planning",request_id=request,
                reason="evaluating_previous_execution" if executions else "assessing_resolution_options",
                model_attempts=old.get("model_attempts",0),executions=executions)
    store.put("operational","activity_dispatch",{"decision":"evaluating_inquiry_resolution",
                 "inquiry_id":row["origin_id"],"at":now()})
    gap_context=executions[-1]["result"].get("remaining_gap") if executions else None
    ranked=ranked_sources(raw,old," ".join(filter(None,(row["question"],row["hypothesis"],gap_context))))
    refs={f"S{i+1}":r for i,r in enumerate(ranked)}
    search_refs=tuple(refs.values())
    memories={f"E{i+1}":r for i,r in enumerate(histories)}
    values=_values(refs)
    aliases={f"K{i+1}":r["id"] for i,r in enumerate(catalog)}
    packet={"inquiry_resolution":{"question":row["question"],"hypothesis":row["hypothesis"]},
            "sources":[{"id":k,"file":v["file"],"line":v["line"],"end_line":v["end_line"],"text":v["text"]} for k,v in refs.items()],
            "variables":[{"ref":k,"type":v[0]} for k,v in values.items()],
            "experiences":[{"id":k,"record":shared.describe(v)} for k,v in memories.items()],
            "skills":[{**r,"id":k} for k,r in zip(aliases,catalog)],
            "examples":[{"id":k,**v["spec"]} for k,(_,v) in datasets.items()],
            "method_options":row["methods"],
            "prior_review_locations":[{"source":k} for k,r in refs.items()
                                      if any(retrieval.identity(r)==retrieval.identity(x) for x in witnesses)],
            "previous_execution": ({"method":executions[-1]["executed"],"result":executions[-1]["result"]["status"],
                                    "retrieval":executions[-1]["result"].get("search",{}).get("matches"),
                                    "remaining_gap":gap_context or executions[-1]["proposal"].get("missing"),
                                    "failure_reason":executions[-1]["result"].get("reason")} if executions else None),
            "previous_local_outcome": (old.get("result") or prior_result(store,row["origin_id"])).get("status"),
            "retrieved_experience":[r for r in old.get("followup_memory",[]) if r.get("id") not in
                                    {h["id"] for h in histories}],
            "measured_origin_feedback": [measured_packet({"id":f.get("id"),**compact_feedback(f)}) for f in
                store.get("inquiry_threads",row["origin_id"],{}).get("analysis_feedback",[])[-1:]]}
    action_started=None
    decision=None
    learned=None
    scope=stage.same_scope(row,refs)
    if row.get("phase_scope")!=scope:
        row={**row,"phase_progress":{},"phase_scope":scope,"selected":None,"blocked_phase":None}
    elif old.get("budget_profile")!=row.get("budget_profile") or old.get("budget_input")!=row.get("budget_input"):
        row={**row,"phase_progress":{k:v for k,v in row.get("phase_progress",{}).items() if "value" in v}}
    row.pop("blocked_phase",None)
    row.setdefault("phase_progress",{})

    def checkpoint():
        persist(app,row,"planning",phase_scope=scope)

    with store.local_experience(),store.transaction():
        current=store.get("inquiry_threads",row["origin_id"],{})
        if (current and (current.get("next_question") or current.get("question") or current.get("hypothesis"))==row["question"]
                and current.get("hypothesis")==row["hypothesis"]):
            app.inquiry_threads._put(current,current["state"],resolution_id=row["id"],
                resolution_state="planning",resolution_reason="resolution_phase_in_progress")

    def current_sources(bound):
        current=store.get("inquiry_threads",row["origin_id"],{})
        if ((current.get("next_question") or current.get("question") or current.get("hypothesis"))!=row["question"] or
                current.get("hypothesis")!=row["hypothesis"]):
            raise ValueError("inquiry_changed_during_planning")
        if not all(app.inquiry_threads.extract(refs[k])==refs[k] for k in bound):
            raise ValueError("source_changed_during_planning")
        return current

    def validate_read(value, ids):
        from .grounding import bind, CitationError
        read=ids.get("sources",set())
        if value["assessment"]=="unresolved" and not value["interpretation"].strip():
            if any(value[k].strip() for k in ("source","quote")):
                raise stage.InvalidProposal("invalid_citation_without_interpretation")
            return value
        try:
            quote,mode=bind(value["source"],value["quote"],value["interpretation"],read,refs)
        except CitationError as exc:
            raise stage.InvalidProposal(str(exc)) from exc
        # A valid interpretation can coexist with a remaining gap. Do not
        # silently turn such a reading into a fully resolved question.
        assessment=("partial" if value["gap"].strip() or value["assessment"]=="unresolved"
                    else value["assessment"])
        return {**value,"quote":quote,"citation_match":mode,"assessment":assessment}

    all_methods=row["methods"]
    try:
        read_packet={k:packet[k] for k in ("inquiry_resolution","sources","previous_execution","measured_origin_feedback")}
        reading,model,read_ids=await stage.ask(app,row,"read",read_packet,
            "資料から分かる内容だけを日本語1文で説明。方法・式は考えない。"
            "document_answer=資料上の説明で足りる、partial=一部だけ、unresolved=説明できない。"
            "前二者は根拠sourceと短い原文quoteを一つ。未測定を実測としない。"
            "まだ残る疑問はgap。解釈と未解決事項は同時に残せる。根拠なしなら解釈と引用は空。",stage.READ,checkpoint,
            validate=validate_read,
            retry_instructions="式や方法は不要。資料で分かる一文と原文を一箇所。無ければ unresolved。未測定は gap。")
        current=current_sources(read_ids.get("sources",set()))
        row["reading_outcome"]="interpretation_saved" if reading["assessment"]!="unresolved" else "no_interpretation"
        row["reading_gap"]=reading["gap"]
        checkpoint()
        if reading["assessment"]!="unresolved":
            origin=refs[reading["source"]]
            interpretation={**reading,"ref":origin,"scope":"source_grounded_model_interpretation_not_measured",
                            "context_id":scope,"model":model,"semantic_status":"not_independently_verified"}
            history=row.get("interpretations",[])
            if not any(x["context_id"]==scope for x in history):
                row={**row,"interpretations":[*history,interpretation][-8:]}
            checkpoint()
        if reading["assessment"]=="document_answer":
            document_result={"status":"interpreted","scope":"source_grounded_model_interpretation_not_measured",
                             "interpretation":interpretation}
            with store.local_experience(),store.transaction():
                app.inquiry_threads._put(current,current["state"],resolution_id=row["id"],
                    resolution_state="completed",resolution_reason="document_interpretation_recorded")
                persist(app,row,"completed",reason="document_interpretation_recorded",model=model,
                        selected="interpretation",result=document_result,elapsed_s=round(monotonic()-started,3))
            return

        # The choice requires no code. Offer only methods supported by actual
        # capabilities, available observations and independent example sets.
        available=["wait"]
        if all_methods["review"]["eligible"]:
            available.append("review")
        # The typed DSL accepts both text and structured saved data.
        if values:
            available.append("compute")
        if datasets:
            available.append("learn")
        choice={k:v for k,v in packet.items() if k not in {"variables","skills","examples"}}
        choice["interpretation"]={k:reading[k] for k in ("assessment","interpretation","source","gap")}
        choice["method_options"]={k:{"eligible":v["eligible"],**({"cost":v["cost"]} if v["eligible"] else {})}
                                  for k,v in all_methods.items()}
        public=all_methods["public_research"].get("linked_outcome") or {}
        choice["method_options"]["public_research"]["linked_outcome"]={
            k:public[k] for k in ("status","new_evidence_ids","task_id") if k in public} or None
        choice["capability_summary"]={"input_types":sorted({v[0] for v in values.values()}),
                                      "dataset_count":len(datasets),"dataset_ids":list(datasets),"skill_count":len(aliases)}
        selection,model,ids=await stage.ask(app,row,"choose",choice,
            "不足の種類と、実行できる次の方法を一つ選ぶ。式や実験手順は書かない。"
            "review=未調査の保存資料を検索。review_refsは入力の資料か経験のID。"
            "compute=保存値で検査。文字列演算は文章の意味やコード実行を検証しない。"
            "learn=能力不足かつ独立評価例あり、wait=手段がない。"
            "情報・解釈・能力不足は information/knowledge/capability、判別不能は unclear。"
            "既に実行した検索は繰り返さない。外部アクセス不可。",stage.choose_schema(available),checkpoint,
            coverage=True,force_sources=[reading["source"]] if reading["source"] else (),
            retry_instructions="次の一手だけ選ぶ。式や実験手順なし。手段が無ければwait。reviewなら根拠IDを指定。")
        decision={**selection,"expression":"","dataset":"","task":""}
        selected_method=selection["method"]
        row={**row,"selected":selected_method,"gap":selection["gap"],"missing":selection["missing"],
             "selection_reason":selection["why"],"model":model}
        checkpoint()
        if selected_method=="compute":
            design={k:packet[k] for k in ("inquiry_resolution","sources","variables","skills")}
            design["selected_test"]=selection["missing"]
            design["operations"]=operation_catalogue(values,catalog)
            design["control"]={"if":"bool,T,T → T","map":"nums/texts, body(item) → nums/texts",
                               "fold":"nums/texts, T, body(item,acc:T) → T"}
            code,model,ids=await stage.ask(app,row,"compute",design,
                "選定済みの不足だけを保存値で検査する型付きASTをJSON文字列expressionに。"
                "節はop,type,args。葉はop=evidence,type,ref。constの数は-1/0/1/2、又はbool。"
                "callはskill=K番号とargs一個。表にない操作や値を作らない。構成不能ならexpressionは空。"
                "真偽を予測する場合のみprediction。revisionとnext_questionは暫定案。",stage.EXPR,checkpoint,
                retry_instructions="与えた操作表だけで最短のAST。葉はevidenceとrefか、許可されたconst。"
                                   "式を作れないなら空。解説・代替案は生成しない。")
            decision.update(code)
            if not decision["expression"].strip():
                raise ValueError("no_executable_expression")
        elif selected_method=="learn":
            if selection["gap"]!="capability":
                raise ValueError("learn_requires_capability_gap")
            design={k:packet[k] for k in ("inquiry_resolution","sources","examples")}
            design["capability_gap"]=selection["missing"]
            task,model,ids=await stage.ask(app,row,"learn",design,
                "既存の独立評価例から適合するdatasetを一つ選び、操作をtaskに一文。"
                "適合例なしなら空。正解や評価用ラベルを生成しない。",stage.TRAIN,checkpoint,
                retry_instructions="不足に適合する例のIDと操作一文。無ければ空。")
            decision.update(task)

        current_sources(ids.get("sources",set()))
        refs={k:r for k,r in refs.items() if k in ids.get("sources",set())}
        values=_values(refs)
        memories={k:r for k,r in memories.items() if k in ids.get("experiences",set())}
        aliases={k:v for k,v in aliases.items() if k in ids.get("skills",set())}
        datasets={k:v for k,v in datasets.items() if k in ids.get("examples",set())} if selected_method=="learn" else datasets
        reason="model_proposal"
        method=decision["method"]
        shared.receipt(store,"resolution:"+request,"activity",histories,
                       supplied={r["id"] for r in memories.values()},mode="inquiry_resolution_context")
        row=persist(app,row,"evaluating",model=model, gap=decision["gap"], missing=decision["missing"],
                    selection_reason=decision["why"], selected=method, reason=reason)
        current=store.get("inquiry_threads",row["origin_id"],{})
        if ((current.get("next_question") or current.get("question") or current.get("hypothesis"))!=row["question"] or
                current.get("hypothesis")!=row["hypothesis"]):
            raise ValueError("inquiry_changed_during_planning")
        if not all(app.inquiry_threads.extract(ref)==ref for ref in refs.values()):
            raise ValueError("source_changed_during_planning")
        result={"status":"not_run","scope":"internal_question_only"}
        state="waiting"
        next_reason=None
        if method=="review":
            chosen=decision["review_refs"]
            if not chosen or any(k not in refs and k not in memories for k in chosen):
                raise ValueError("unbound_review_reference")
            if not row["methods"]["review"]["eligible"]:
                method="none"
                reason="review_already_executed_no_new_action"
            else:
                selected=[refs[k] for k in dict.fromkeys(chosen) if k in refs]
                missing=" ".join(decision["missing"].split())
                # Search can rank using the original question and selected
                # record even when the proposed gap is short.
                chosen_experiences=[memories[k] for k in dict.fromkeys(chosen) if k in memories]
                focus=" ".join([row["question"], *(r["text"][:140] for r in selected[:1]),
                                *(e["headline"][:100] for e in chosen_experiences[:2])])[:420]
                additional_witnesses=[]
                for memory in chosen_experiences:
                    for location in memory["refs"][:5]:
                        if (location["table"]=="observed_documents" and location.get("chunk")
                                and type(location.get("line")) is int):
                            location={"document_id":location["id"],"sha256":location.get("sha256"),
                                      "chunk_id":location["chunk"],"line":location["line"],
                                      "end_line":location.get("end_line",location["line"])}
                            if exact:=app.inquiry_threads.extract(location):
                                additional_witnesses.append(exact)
                action_started="local_retrieval"
                found,episodes,trace=retrieval.search(app,focus,missing,search_refs,histories,
                                                     [*witnesses,*additional_witnesses])
                typed_action=any(kind!="text" for kind,_ in values.values())
                actionable=bool(found or episodes or datasets or (typed_action and missing)
                                or row["methods"]["public_research"]["linked_outcome"])
                if actionable and not executions and row["remaining_budget"]>1:
                    state="continuing"
                    next_reason=("additional_local_records_available" if found or episodes else
                                 "reassess_with_available_non_review_methods")
                    reason=next_reason
                else:
                    state,reason="completed",("resolution_budget_used" if actionable else "no_new_actionable_material")
                result={"status":"local_search_executed","scope":"local_retrieval_not_semantic_validation",
                        "source_refs":selected,"experience_ids":[memories[k]["id"] for k in dict.fromkeys(chosen) if k in memories],
                        "search":trace,"remaining_gap":missing or None,"information_gain":bool(found or episodes)}
                row={**row,"followup_refs":found,"followup_memory":episodes}
        elif method=="compute":
            if any(e.get("failed_expression") and e["failed_expression"]==digest(decision["expression"]) for e in executions):
                raise ValueError("same_failed_expression")
            inherited=app.evolution.inherited()
            program,bindings=compile_expression(decision["expression"],values,aliases,inherited)
            # Existing isolated runner, twice in separate subprocesses; no
            # export, peer dispatch, skill adoption or model-produced labels.
            action_started="isolated_dsl_execution"
            async with app.worker_lock:
                first=await evaluate_worker([program],[False],inherited,app.evolution.lab.scratch)
                second=await evaluate_worker([program],[False],inherited,app.evolution.lab.scratch)
            if first!=second or first[0].get("error"):
                raise ValueError("analysis_failed_or_not_repeatable")
            result={"status":"reproduced","scope":"computation_on_saved_values_not_verified_hypothesis",
                    "outputs":first[0]["outputs"],"steps":first[0]["steps"],"bindings":bindings,
                    "expression":decision["expression"],
                    "source_refs":[refs[k] for k in sorted({x.split(".",1)[0] for x in bindings})]}
            observed=first[0]["outputs"][0]
            expected=decision.get("prediction","")
            result["prediction"]={"proposed":(expected=="true") if expected and type(observed) is bool else None,
                                  "observed":observed,
                                  "consistent":observed==(expected=="true") if expected and type(observed) is bool else None,
                                  "scope":"model_proposed_prediction_not_hypothesis_entailment"}
            result["feedback"]=feedback(row,result,decision,current)
            state,reason="completed","local_dsl_computation_reproduced"
        elif method=="learn":
            if any(e.get("failed_dataset") and e["failed_dataset"]==decision["dataset"] for e in executions):
                raise ValueError("same_failed_learning_dataset")
            label=decision["dataset"]
            if decision["gap"]!="capability" or label not in datasets or not decision["task"].strip():
                raise ValueError("no_validated_examples_for_selected_gap")
            if any(store.get("observed_documents",key,{}).get("sha256")!=sha
                   for split in ("training","holdout","replay") for key,sha,_ in datasets[label][1][split]):
                raise ValueError("examples_changed_during_planning")
            classified={**decision,"reason":decision["why"]}
            action_started="isolated_learning"
            with store.local_experience():
                learned=await app.experience_learning.run((learning[0],learning[1],{label:datasets[label]}),
                    experience=histories, diagnosis=(classified,model,request))
            result={"status":learned["state"],"learning_id":learned["id"],"scope":"independent_holdout_and_local_replay",
                    "evaluation":learned.get("evaluation"),"application":learned.get("result")}
            state,reason=("completed" if learned["state"] in {"applied","adopted"} else "rejected"),learned["reason"]
            if state=="rejected":
                raise ValueError("isolated_learning_"+str(reason)[:95])
        elif method=="wait":
            reason="no_feasible_resolution_selected"
        else:
            raise ValueError("invalid_resolution_method")
        execution={"request_id":request,"model":model,"execution_started":action_started,"proposal":{
                   "method":decision["method"],"gap":decision["gap"],"missing":decision["missing"],
                   "why":decision["why"],"review_refs":decision["review_refs"]},
                   "executed": method if method!="wait" else "none","result":result,
                   "next_reason":next_reason or reason}
        row={**row,"executions":[*executions,execution]}
        with store.local_experience(), store.transaction():
            current=store.get("inquiry_threads",row["origin_id"])
            if current and ((current.get("next_question") or current.get("question") or current.get("hypothesis"))!=row["question"]
                            or current.get("hypothesis")!=row["hypothesis"]):
                raise ValueError("inquiry_changed_during_execution")
            if current:
                # Preserve the unresolved epistemic state. Computation and
                # learning are reusable experiences, not an implicit resolution.
                fields={"resolution_id":row["id"],"resolution_state":state,"resolution_reason":reason}
                if result.get("feedback"):
                    fields["analysis_feedback"]=[*current.get("analysis_feedback",[]),result["feedback"]][-8:]
                    consumed=current.get("resolution_consumed") or {}
                    old_hashes=consumed.get("hashes",[]) if consumed.get("question")==row["question"] else []
                    fields["resolution_consumed"]={"question":row["question"],"hashes":list(dict.fromkeys([
                        *old_hashes,*(ref["sha256"] for ref in result["source_refs"])]))[-32:]}
                app.inquiry_threads._put(current,current["state"],**fields)
            persist(app,row,state,reason=reason,result=result,elapsed_s=round(monotonic()-started,3))
    except stage.PhaseBlocked as exc:
        reason=exc.reason
        status="budget_blocked" if reason in {"prompt_budget_exceeded","unread_evidence_within_budget"} else "inference_blocked"
        with store.local_experience(),store.transaction():
            current=store.get("inquiry_threads",row["origin_id"],{})
            if (current and (current.get("next_question") or current.get("question") or current.get("hypothesis"))==row["question"]
                    and current.get("hypothesis")==row["hypothesis"]):
                app.inquiry_threads._put(current,current["state"],resolution_id=row["id"],
                    resolution_state=status,resolution_reason=reason)
            persist(app,row,status,reason=reason,blocked_phase=exc.phase,elapsed_s=round(monotonic()-started,3))
    except (ValueError,LookupError,TypeError,ArithmeticError,RuntimeError,TimeoutError,RecursionError) as exc:
        error=str(exc)[:160] or type(exc).__name__
        selected=row.get("selected")
        safe_alternative=selected in {"compute","learn"}
        invalid_runs=[r for r in executions if r.get("result",{}).get("status")=="method_rejected"]
        retry=bool(not invalid_runs and len(executions)+1<row["remaining_budget"] and safe_alternative and
                   not error.startswith(("inquiry_changed","source_changed","examples_changed")))
        if selected in {"compute","learn"} and selected in row.get("phase_progress",{}):
            row["phase_progress"][selected]["execution_rejection"]=error
        failure={"status":"method_rejected","reason":error,"remaining_gap":row.get("missing"),
                 "scope":"failed_execution_not_evidence"}
        if selected=="learn" and action_started and learned is not None:
            failure["learning_id"]=learned["id"]
        attempt={"request_id":request,"model":row.get("model"),"execution_started":action_started,
                 "proposal":{"method":selected,"gap":row.get("gap"),"missing":row.get("missing"),
                             "why":row.get("selection_reason")},
                 "executed":selected if action_started else "none","result":failure,
                 "next_reason":"reassess_after_rejected_method" if retry else error}
        if selected=="compute" and decision is not None:
            attempt["failed_expression"]=digest(decision["expression"])
        if selected=="learn" and decision is not None:
            attempt["failed_dataset"]=decision["dataset"]
        row={**row,"executions":[*executions,attempt]}
        with store.local_experience(),store.transaction():
            current=store.get("inquiry_threads",row["origin_id"],{})
            if (current and (current.get("next_question") or current.get("question") or current.get("hypothesis"))==row["question"]
                    and current.get("hypothesis")==row["hypothesis"]):
                app.inquiry_threads._put(current,current["state"],resolution_id=row["id"],
                    resolution_state="continuing" if retry else "rejected",
                    resolution_reason="reassess_after_rejected_method" if retry else "no_executable_method")
            persist(app,row,"continuing" if retry else "rejected",reason=error,result=failure,
                    execution_failed_after=action_started,elapsed_s=round(monotonic()-started,3))
    except asyncio.CancelledError:
        persist(app,row,"interrupted",reason="resolution_cancelled")
        raise
    finally:
        app.activity_sleep.set()


def prior_result(store,key):
    thread=store.get("inquiry_threads",key,{})
    return store.get("operational",thread.get("resolution_id") or "",{}).get("result") or {}


def compact_feedback(entry):
    return {k:entry.get(k) for k in ("knowledge_status","hypothesis_assessment","outputs",
                                      "provisional_revision","next_question","scope")}


def feedback(row,result,decision,thread):
    """Separate exact computed knowledge from provisional interpretation."""
    texts=" ".join(r["text"] for r in result["source_refs"])
    def grounded(name):
        value=normalized(decision.get(name,"")).strip()
        return value if value and japanese_prose(value) and related(value,texts)>=.19 else ""
    suggested=grounded("next_question")
    previous=[row["question"],thread.get("question") or "",
              *(item.get("next_question") or "" for item in thread.get("analysis_feedback",[]))]
    if any(p and overlap(suggested,p)>=.86 for p in previous):
        suggested=""
    revised=grounded("revision") if result["prediction"]["consistent"] is False else ""
    if revised and overlap(revised,row.get("hypothesis") or "")>=.94:
        revised=""
    return {"id":row["id"],"kind":"reproduced_local_result","knowledge_status":"measured_on_saved_inputs_only",
            "question":row["question"],"hypothesis_before":row.get("hypothesis"),
            "hypothesis_assessment":result["prediction"],"outputs":result["outputs"],
            "evidence":result["source_refs"],"provisional_revision":revised or None,
            "next_question":suggested or None,
            "next_question_status":"provisional_not_executed" if suggested else None,
            "scope":"not_external_knowledge_or_validated_causal_claim"}
