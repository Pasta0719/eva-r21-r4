"""Local §13 transition receipts. Inspection evidence only; not dispatch authority."""
from ..kernel import digest, now

KIND="cognition_stall_receipt"
VERSION=1
SCOPES={
    "prior_method_blocked":"previous_intent_identity_only",
    "passive_wait":"model_wait_accepted_not_a_progress_finding",
    "technical_retry":"runtime_or_provider_failure_not_semantic_stagnation",
    "source_bound_resume":"distinct_indexed_source_not_novelty_or_entailment",
    "isolated_outcome":"reproduced_output_not_real_world_outcome",
}


def locator(session_id,category,status,journal_size,evidence):
    return "cognition-stall:"+digest([session_id,category,status,journal_size,evidence])


def write(store,row,category,status,*,before=None,**evidence):
    # The receipt deliberately excludes proposed text, raw inputs/results and
    # model reasoning. This is a view of real transitions, not an extra event
    # that can put a session back in the queue.
    journal_size=len(row["journal"])
    session_id=row["id"]
    ident=locator(session_id,category,status,journal_size,evidence)
    if store.get("operational",ident):
        return ident
    store.put("operational",ident,{"kind":KIND,"version":VERSION,"session_id":session_id,
        "category":category,"status":status,"from_state":before,"to_state":row["state"],
        "scope":SCOPES[category],"journal_size":journal_size,"at":now(),**evidence})
    return ident


def latest(store,session_id,category,status):
    rows=store.rows("operational",1,kind=KIND,session_id=session_id,category=category,status=status)
    return rows[0][0] if rows else None


def source(ref):
    fields=("document_id","chunk_id","sha256","line","end_line","origin")
    return {k:ref[k] for k in fields if k in ref}


def parked_at(store,row):
    for key,record in store.rows("operational",16,kind=KIND,session_id=row["id"]):
        if (record.get("journal_size")==len(row["journal"]) and record.get("to_state")==row["state"]
                and record.get("status") in {"parked","paused"}):
            return key
    return None
