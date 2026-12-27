"""Admit committed local learning results, not text purporting to report one."""
from ..kernel import digest

TABLE = "verified_learning_result"
QUEUED = "ready_for_cognition"
COMMIT = "learning-origin-commit:"
CLAIM = "learning-origin-claim:"


def _hash_event(event):
    # Local privacy stamping may tighten access after commit. It does not
    # change source attribution, content, or the underlying evidence.
    provenance={k:v for k,v in (event.get("provenance") or {}).items() if k!="private"}
    return digest({**{k:event.get(k) for k in ("id","source","event_type","content")},"provenance":provenance})


def commit(store, event_id, report_id, candidate_id, *, parent_session=None):
    # Called synchronously inside the adoption transaction, after all writes.
    event = store.get("events",event_id)
    report = store.get("learning_results",report_id)
    candidate = store.get("evolution_candidates",candidate_id)
    experiment, = candidate["experiment_ids"]
    receipt = store.get("operational","isolated-learning-check:"+experiment,{})
    genome = store.genome()
    store.put("operational",COMMIT+event_id,{"event_hash":_hash_event(event),
        "report":report_id,"report_hash":digest(report),"candidate":candidate_id,
        "candidate_hash":digest(candidate),"experiment":experiment,"experiment_hash":receipt.get("experiment_hash"),
        "genome":genome["genome_id"],"parent_session":parent_session})


def verify(store, event_id, event, *, parent_followthrough=False):
    try:
        return _verify(store,event_id,event,parent_followthrough)
    except (AttributeError,KeyError,TypeError,ValueError,OverflowError):
        return None,"learning_event_malformed_local_evidence"


def _verify(store, event_id, event, parent_followthrough, *, _protected_quiescent=None):
    if not isinstance(event,dict) or event.get("id") != event_id or event.get("event_type") != "learning_result":
        return None,"learning_event_identity_mismatch"
    if event.get("source") != "laboratory":
        return None,"learning_event_not_local_laboratory"
    proof = store.get("operational",COMMIT+event_id,{})
    if not proof:
        return None,"learning_event_no_local_commit"
    if _hash_event(event)!=proof["event_hash"]:
        return None,"learning_event_commit_mismatch"
    candidate=store.get("evolution_candidates",proof["candidate"],{})
    report=store.get("learning_results",proof["report"],{})
    if (candidate.get("status")!="adopted" or report.get("status")!="adopted"
            or digest(candidate)!=proof["candidate_hash"] or digest(report)!=proof["report_hash"]
            or report.get("task")!=candidate.get("target_capability")):
        return None,"learning_event_uncommitted_evidence"
    test_id=proof["experiment"]
    measured=store.get("experiments",test_id,{})
    check=store.get("operational","isolated-learning-check:"+test_id,{})
    if (not proof["experiment_hash"] or check.get("experiment_hash")!=proof["experiment_hash"]
            or digest(measured)!=proof["experiment_hash"] or not measured.get("independent_replay")
            or measured.get("repeatable") is not True or measured.get("passed") is not True
            or measured.get("all_examples_matched") is not True
            or candidate.get("measured_results")!=measured):
        return None,"learning_event_no_independent_exact_holdout"
    history=store.get("generation_history",proof["genome"],{})
    if (history.get("status")!="adopted" or history.get("candidate")!=proof["candidate"]
            or history.get("generation")!=report.get("generation")
            or candidate.get("parent_genome_id")!=history.get("previous")):
        return None,"learning_event_generation_mismatch"
    from ..learning.skill_identity import identifier
    skill_id=identifier(report["task"],candidate["proposed_structure"],candidate.get("skill_identity_scope"))
    if skill_id is None:
        return None,"learning_event_skill_scope_invalid"
    if (skill_id not in history.get("skills",[]) or skill_id not in store.genome()["inherited_skill_ids"]
            or test_id not in store.get("skills",skill_id,{}).get("evaluation_results",[])):
        return None,"learning_event_skill_not_inherited"
    if proof.get("parent_session"):
        if not parent_followthrough:
            return None,"learning_event_already_handled_by_parent_session"
        parent=store.get("operational",proof["parent_session"],{})
        if (parent.get("kind")!="cognition_session" or parent.get("id")!=proof["parent_session"]
                or (parent.get("state") not in {"finished","paused","switched","waiting"}
                    and not (_protected_quiescent is not None and parent.get("state")=="ready"
                             and parent.get("stage")=="reason"
                             and _protected_quiescent(parent) is True))
                or parent.get("pending") or parent.get("inference_inflight")
                or not any(e.get("kind")=="skill_result" and not e.get("cached")
                           and skill_id in e.get("skill_ids",[])
                           and (e.get("parent_result_binding") or {}).get("event")==event_id
                           for e in parent.get("journal",[]))):
            return None,"learning_event_parent_outcome_not_settled"
    elif parent_followthrough:
        return None,"learning_event_not_session_owned"
    if report["task"].startswith(("policy:","telemetry:")):
        return None,"learning_event_internal_policy_result"
    # Never expose raw task descriptions, dataset text, holdout examples, or
    # expected/computed values to the downstream model.
    return {"status":"independent_exact_holdout_adopted","evaluation_id":test_id,
            "adoption_generation":history["generation"],"score":measured["score"],
            "case_count":len(measured["inputs"]),"skill_id":skill_id,
            **({"evaluated_task":report["task"]} if parent_followthrough else {})},"verified_learning_result"


def stamp(store,event_id,event,status,reason):
    with store.local_experience():
        store.put("events",event_id,{**event,"status":status,"reason":reason})


def queue(store,event_id,event):
    summary,reason=verify(store,event_id,event)
    if summary and store.get("operational",CLAIM+summary["evaluation_id"]):
        summary,reason=None,"learning_event_duplicate_evaluation"
    stamp(store,event_id,event,QUEUED if summary else "processed",reason)


def waiting(store):
    return store.rows("events",8,oldest=True,status=QUEUED,event_type="learning_result")
