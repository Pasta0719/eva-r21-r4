"""Bounded local evidence. Does not change action choice, authority or adoption."""
from eva.kernel import digest
from eva.learning.method_lifecycle import _hex

PREFIX = "cold-research-action-witness:"
ACTIONS = frozenset(("recall", "calculate", "learn"))
COMPLETED = frozenset((
    ("recall","retrieval","records_retrieved_unassessed"),
    ("calculate","measured_result","reproduced"),
    ("learn","skill_result","applied"),
    ("learn","skill_result","adopted"),
    ("learn","inherited_holdout_result","exact_reproduced"),
))


def stage(store, row, *, action, intent, comparison):
    """Called only after final ordinary validation with reverified C context."""
    seed=row["seed"]
    if (action not in ACTIONS or seed.get("table")!="outcome_research"
            or not _hex(seed.get("matched_request")) or not _hex(intent)
            or type(comparison) is not dict or not row["journal"]):
        return None
    call=row["reason_calls"]
    receipt=store.get("operational","session_input:"+row["id"]+":"+str(call),{})
    attempts=receipt.get("input_audit",{}).get("wire_attempts",[])
    accepted=attempts[-1] if type(attempts) is list and attempts else {}
    sha=digest(comparison)
    if (accepted.get("wire_matched_projection_sha256")!=sha
            or accepted.get("http_request_started") is not True
            or accepted.get("http_response_received") is not True
            or accepted.get("status")!="decoded" or accepted.get("budget_phase")=="select"):
        return None
    index=next((i for i in range(len(row["journal"])-1,-1,-1)
                if row["journal"][i].get("kind")=="interpretation"),None)
    if index is None:
        return None
    decision=row["journal"][index]
    if action!="recall" and (decision.get("citation") not in (
            "exact","wrapper_removed","id_normalized","id_recovered_by_unique_quote")
            or not decision.get("provenance")):
        return None
    return {"kind":"cold_research_action_witness","request":seed["matched_request"],
            "event":seed["event_id"],"session":row["id"],"projection_sha256":sha,
            "reason_call":call,"decision_index":index,"decision_sha256":digest(decision),
            "intent":intent,"action":action}


def seal(store,row, pending,kind,status):
    proof=(pending or {}).get("cold_action_witness")
    if (type(proof) is not dict or proof["intent"] != (pending or {}).get("intent")
            or (proof["action"],kind,status) not in COMPLETED
            or proof["intent"] not in row.get("completed_intents",())
            or proof["session"]!=row["id"] or proof["request"]!=row["seed"].get("matched_request")
            or proof["event"]!=row["seed"].get("event_id")):
        return
    key=PREFIX+row["id"]
    if store.get("operational",key) is not None:
        return
    journal=row["journal"]
    idx=len(journal)-1
    if (not 0<=proof["decision_index"]<idx
            or digest(journal[proof["decision_index"]])!=proof["decision_sha256"]
            or journal[idx].get("action")!=proof["action"]):
        return
    with store.local_experience():
        store.put("operational",key,{**proof,"outcome_index":idx,"outcome_sha256":digest(journal[idx])})
