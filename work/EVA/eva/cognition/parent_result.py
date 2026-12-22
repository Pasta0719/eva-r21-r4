"""Project one parent-owned isolated learning outcome, not a citation or skill grant."""
from __future__ import annotations

import json
import math
import re
import sqlite3

from ..dsl import typecheck
from ..kernel import digest
from . import learning_origin, stall_evidence

MAX_COMPACT_BYTES = 420
RECENT_AT_CAPTURE = 48
JOURNAL_TAIL = 16
# Transport-only marker. It is deliberately not a short citation alias.
STATUS_MARKER = "parent-learning-status"
FAILURES = (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, RecursionError, sqlite3.Error)
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SHA = re.compile(r"[0-9a-f]{64}")
KINDS = {"skill_result","evaluation_failure","execution_failure"}


def _uuid(value):
    return type(value) is str and UUID.fullmatch(value) is not None


def is_learning_entry(item):
    return (type(item) is dict and item.get("action") == "learn"
            and type(item.get("kind")) is str and item["kind"] in KINDS)


def _owner(store, session, learning_id):
    if (type(session) is not str or not session.startswith("cognition-session:")
            or not SHA.fullmatch(session.removeprefix("cognition-session:"))
            or type(learning_id) is not str or not SHA.fullmatch(learning_id)):
        return None
    lived = store.get("operational",session,{})
    record = store.get("experience_learning",learning_id,{})
    if (lived.get("kind") != "cognition_session" or lived.get("id") != session
            or record.get("origin_table") != "operational" or record.get("origin_id") != session
            or record.get("id") != learning_id or record.get("request_id") != learning_id):
        return None
    return record


def _attempt_shape(attempt):
    return (type(attempt) is dict and attempt.keys() == {"id","owner","parent","intent"}
            and _uuid(attempt["id"]) and all(type(attempt[k]) is str for k in ("owner","parent","intent"))
            and SHA.fullmatch(attempt["owner"]) and SHA.fullmatch(attempt["intent"]))


def running_attempt(store, task, attempt):
    """Bind the real evaluator only while the exact local parent owns a run."""
    try:
        if (type(task) is not str or not task.startswith("experience:") or not _attempt_shape(attempt)):
            return False
        item = _owner(store,attempt["parent"],attempt["owner"])
        parent = store.get("operational",attempt["parent"],{})
        pending = parent.get("pending") or {}
        return bool(item and item.get("task") == task and item.get("state") == "evaluating"
                    and item.get("evaluation_origin") == "own_attempt" and item.get("evaluation_attempt") == attempt
                    and parent.get("stage") == "learn" and parent.get("state") == "ready"
                    and pending.get("running") is True and pending.get("intent") == attempt["intent"])
    except FAILURES:
        return False


def _recent(store, table):
    # Private caller constants only; an existing timestamp index bounds work
    # even for tied timestamps. Nothing is scanned on the packet read side.
    if table not in {"events","evolution_candidates"}:
        raise ValueError("unapproved receipt table")
    for key,blob in store.db.execute(f"SELECT id, CAST(body AS BLOB) FROM {table} "
            f"INDEXED BY {table}_updated ORDER BY updated DESC LIMIT ?", (RECENT_AT_CAPTURE,)):
        try:
            if _uuid(key) and len(blob) <= 524288:
                decoded = json.loads(blob)
                if type(decoded) is dict:
                    yield key, decoded
        except (TypeError, ValueError, RecursionError):
            continue


def _binding(store, owner, candidate, evaluation, **extra):
    if not _uuid(candidate) or not _uuid(evaluation):
        return None
    return {"owner_hash":digest(owner),"candidate":candidate,"evaluation":evaluation,
            "candidate_hash":digest(store.get("evolution_candidates",candidate,{})),
            "seal_hash":digest(store.get("operational","isolated-learning-check:"+evaluation,{})),**extra}


def capture(store, session, learned):
    """Attach local locators at the ordinary parent outcome, not via the model."""
    try:
        item = _owner(store,session,learned["id"])
        if (not item or item != learned or item.get("state") not in {"applied","adopted","rejected"}
                or item.get("evaluation_origin") != "own_attempt"):
            return None
        key = item.get("task")
        if type(key) is not str or not key.startswith("experience:"):
            return None
        if item["state"] in {"applied","adopted"}:
            for eid,event in _recent(store,"events"):
                if event.get("event_type") != "learning_result" or event.get("source") != "laboratory":
                    continue
                native = store.get("operational",learning_origin.COMMIT+eid,{})
                if native.get("parent_session") != session:
                    continue
                locators = _binding(store,item,native.get("candidate"),native.get("experiment"),event=eid)
                if _measurement(store,session,item,locators) is not None:
                    return locators
        else:
            for cid,candidate in _recent(store,"evolution_candidates"):
                if candidate.get("target_capability") != key or candidate.get("status") != "rejected":
                    continue
                trials = candidate.get("experiment_ids",[])
                if type(trials) is not list or len(trials) != 1:
                    continue
                locators = _binding(store,item,cid,trials[0])
                if _measurement(store,session,item,locators) is not None:
                    return locators
    except FAILURES:
        pass
    return None


def _measurement(store, session, item, locators):
    if (type(locators) is not dict or digest(item) != locators.get("owner_hash")
            or not _uuid(locators.get("candidate")) or not _uuid(locators.get("evaluation"))):
        return None
    key = item.get("task")
    if type(key) is not str or not key.startswith("experience:"):
        return None
    attempt = item.get("evaluation_attempt")
    if (item.get("evaluation_origin") != "own_attempt" or not _attempt_shape(attempt)
            or attempt["parent"] != session or attempt["owner"] != item.get("id")):
        return None
    cid,eid = locators["candidate"],locators["evaluation"]
    case_count = item.get("example_counts",{}).get("holdout")
    listed = item.get("evaluation")
    if (type(case_count) is not int or not 4 <= case_count <= 36 or type(listed) is not list or len(listed) > 8):
        return None
    witness = next((e for e in listed if type(e) is dict and e.get("id") == eid),None)
    if not witness:
        return None
    candidate = store.get("evolution_candidates",cid,{})
    experiment = store.get("experiments",eid,{})
    sealed = store.get("operational","isolated-learning-check:"+eid,{})
    program = candidate.get("proposed_structure",{})
    if (digest(candidate) != locators.get("candidate_hash") or digest(sealed) != locators.get("seal_hash")
            or sealed.get("parent_attempt") != attempt
            or not isinstance(sealed.get("skills_hash"),str) or not SHA.fullmatch(sealed["skills_hash"])
            or candidate.get("id") != cid or candidate.get("target_capability") != key
            or candidate.get("experiment_ids") != [eid] or candidate.get("measured_results") != experiment
            or candidate.get("compatibility") is not True
            or sealed.get("archive_task") != key or sealed.get("experiment_hash") != digest(experiment)
            or sealed.get("program_hash") != digest(program)
            or experiment.get("local_examples") is not True or experiment.get("independent_replay") is not True
            or experiment.get("repeatable") is not True or experiment.get("error") is not None
            or any(witness.get(k) != experiment.get(k) for k in ("passed","repeatable","score"))):
        return None
    xs,ys,actual = (experiment[k] for k in ("inputs","expected","outputs"))
    inp,out = program["input_type"],program["output_type"]
    if (not all(type(v) is list and len(v) == case_count for v in (xs,ys,actual))
            or not all(typecheck(x,inp) for x in xs) or not all(typecheck(y,out) for y in (*ys,*actual))
            or type(experiment.get("passed")) is not bool):
        return None
    exact = sum(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9) if out=="num" else a==b
                for a,b in zip(actual,ys))
    if experiment.get("all_examples_matched") is not (exact==case_count):
        return None
    steps = experiment.get("steps")
    if type(steps) not in (float,int) or not math.isfinite(steps) or not 0 <= steps <= 50000:
        return None
    adoption = "not_adopted"
    replay = "not_verified"
    replay_cases = 0
    if item["state"] in {"applied","adopted"}:
        event_id = locators.get("event")
        if not _uuid(event_id) or candidate.get("status") != "adopted" or experiment["passed"] is not True or exact!=case_count:
            return None
        event = store.get("events",event_id,{})
        commit = store.get("operational",learning_origin.COMMIT+event_id,{})
        if (event.get("id") != event_id or event.get("source") != "laboratory" or event.get("event_type") != "learning_result"
                or event.get("content",{}).get("candidate") != cid
                or commit.get("event_hash") != learning_origin._hash_event(event)
                or commit.get("parent_session") != session or commit.get("candidate") != cid
                or commit.get("candidate_hash") != digest(candidate) or commit.get("experiment") != eid
                or commit.get("experiment_hash") != sealed.get("experiment_hash")):
            return None
        report = store.get("learning_results",commit["report"],{})
        history = store.get("generation_history",commit["genome"],{})
        genome = store.get("genomes",commit["genome"],{})
        from ..learning.skill_identity import identifier
        skill_id = identifier(key,program,candidate.get("skill_identity_scope"))
        if skill_id is None:
            return None
        skill = store.get("skills",skill_id,{})
        if (report.get("task") != key or report.get("status") != "adopted" or digest(report) != commit.get("report_hash")
                or history.get("status") != "adopted" or history.get("candidate") != cid
                or history.get("generation") != report.get("generation")
                or candidate.get("parent_genome_id") != history.get("previous")
                or skill_id not in history.get("skills",[]) or skill_id not in genome.get("inherited_skill_ids",[])
                or skill.get("id") != skill_id or skill.get("task") != key or item.get("skill_id") != skill_id
                or skill.get("evaluation_results") != [eid] or skill.get("executable_representation") != program):
            return None
        adoption = "current" if skill_id in store.genome()["inherited_skill_ids"] else "historical"
        applied = item.get("result",{})
        if (item["state"] == "applied" and applied.get("experience_id") == item["id"]
                and applied.get("skill_id") == skill_id and applied.get("scope") == "local_replay_unlabelled"
                and applied.get("status") == "provisional" and type(applied.get("outputs")) is list):
            observed = applied["outputs"]
            requested = item.get("example_counts",{}).get("replay")
            if type(requested) is int and len(observed) == requested and 1 <= requested <= 4 and all(typecheck(x,out) for x in observed):
                replay = "unlabelled"
                replay_cases = requested
    elif (item.get("state") != "rejected" or candidate.get("status") != "rejected"
            or "event" in locators):
        return None
    summary = {"proof":"independent_holdout","locator":eid,"cases":case_count,"exact":exact,
               "passed":experiment["passed"],"reproduced":True,"mean_steps":round(steps,3),
               "evaluation_scope":"originating_session_attempt","adoption":adoption,"replay":replay,
               "replay_cases":replay_cases,"field_effect":"not_measured"}
    return summary if len(json.dumps(summary,separators=(",",":"))) <= MAX_COMPACT_BYTES else None


def _one(store, row, entry):
    item = _owner(store,row["id"],entry["learning_id"])
    if not item:
        return {"proof":"unavailable","field_effect":"not_measured"}
    own = item.get("state")
    if item.get("evaluation_origin") == "cached":
        return {"proof":"cached_result_not_remeasured","field_effect":"not_measured"}
    if entry["kind"] == "execution_failure" and not item.get("evaluation"):
        # An execution without a standalone evaluation cannot own a
        # purported measurement binding. Do not accept a stale borrowed seal.
        proof = ("unavailable" if own == "rejected" and entry.get("parent_result_binding")
                 else "execution_not_verified")
        return {"proof":proof,"field_effect":"not_measured"}
    if (entry["kind"] == "skill_result" and own not in {"applied","adopted"}
            or entry["kind"] == "evaluation_failure" and own != "rejected"
            or entry["kind"] == "execution_failure"):
        return {"proof":"unavailable","field_effect":"not_measured"}
    if measured := _measurement(store,row["id"],item,entry.get("parent_result_binding")):
        return measured
    return {"proof":"unavailable","field_effect":"not_measured"}


def _new_isolated_outcome(store, row, index, entry):
    # The post-worker journal entry and the local receipt are written in
    # the same transaction. A copied status string, old unbound record,
    # or a receipt from a different execution cannot supersede this proof.
    if (index < 1 or entry.get("action")!="calculate"
            or entry.get("scope") not in ("isolated_computation_on_saved_values",
                                          "isolated_computation_on_unverified_report",
                                          "isolated_computation_on_indexed_attachment_unverified")
            or entry.get("effect_status")!="output_observed_causal_benefit_not_measured"):
        return False
    plan=row["journal"][index-1]
    if type(plan) is not dict or plan.get("kind")!="validated_plan" or plan.get("status")!="validated_for_execution":
        return False
    key=entry.get("isolated_outcome_receipt")
    execution=plan.get("execution_key")
    if (type(key) is not str or not key.startswith("cognition-stall:")
            or not SHA.fullmatch(key.removeprefix("cognition-stall:"))
            or type(execution) is not str or not SHA.fullmatch(execution)):
        return False
    outputs,steps,refs=(entry.get(k) for k in ("outputs","steps","provenance"))
    if (type(outputs) is not list or len(outputs)!=1 or type(steps) is not list or len(steps)!=1
            or type(steps[0]) is not int or not 1<=steps[0]<=50000
            or type(refs) is not list or not refs or any(type(ref) is not dict or not ref.get("document_id") for ref in refs)):
        return False
    actual=store.get("operational",key,{})
    count=index+1
    evidence={"phase":"calculate","output_hash":digest(outputs),"execution_hash":execution,
              "adopted_source_receipt":actual.get("adopted_source_receipt"),
              "evidence_locations":[stall_evidence.source(ref) for ref in refs]}
    expected={**evidence,"kind":stall_evidence.KIND,"version":stall_evidence.VERSION,
              "session_id":row["id"],"category":"isolated_outcome","status":"reproduced",
              "from_state":"ready","to_state":"ready","scope":stall_evidence.SCOPES["isolated_outcome"],
              "journal_size":count}
    return (type(actual.get("version")) is int and type(actual.get("journal_size")) is int
            and all(k in actual and actual[k]==v for k,v in expected.items())
            and key==stall_evidence.locator(row["id"],"isolated_outcome","reproduced",count,evidence))


def projection(store, row):
    """Return a compact summary and the exact verified native journal index."""
    start=max(0,len(row["journal"])-JOURNAL_TAIL)
    for index in range(len(row["journal"])-1,start-1,-1):
        entry=row["journal"][index]
        if type(entry) is not dict:
            continue
        if entry.get("kind")=="measured_result" and entry.get("status")=="reproduced":
            try:
                if _new_isolated_outcome(store,row,index,entry):
                    return None,None
            except FAILURES:
                pass
        if is_learning_entry(entry):
            try:
                view=_one(store,row,entry)
                return view,index if view["proof"]=="independent_holdout" else None
            except FAILURES:
                return {"proof":"unavailable","field_effect":"not_measured"},None
    return None,None


def latest(store, row):
    return projection(store,row)[0]


def status_marker(packet):
    evidence=packet.get("parent_learning_result")
    return (type(evidence) is dict and evidence.get("proof")=="independent_holdout"
            and any(e=={"kind":e.get("kind"),"summary":"parent_learning_result","id":STATUS_MARKER}
                    and e.get("kind") in KINDS
                    for e in packet["recent_outcomes"] if type(e) is dict and type(e.get("kind")) is str))


def brief(item):
    # Even a short raw replay/report is not a reasoner input. Fixed context
    # is supplied separately only for one genuinely owned latest result.
    return {"kind":item["kind"],"summary":"parent_learning_result"}
