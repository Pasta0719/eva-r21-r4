"""Use in isolated stopped evaluator only; no root SQLite or acceptance grant."""
import os
from dataclasses import dataclass

from eva.kernel import digest
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_commit_corroboration import _ClosedReadStore
from matched_research_projection import Anchor, valid_result

PREFIX = "cold-research-action-witness:"
# Normal runtime successful journal outcomes; technical failure and mere
# scheduling never qualify. Additional actions need measured proof contracts.
_OPERATIONS = {
    ("recall", "retrieval", "records_retrieved_unassessed"),
    ("calculate", "measured_result", "reproduced"),
    ("learn", "skill_result", "applied"),
    ("learn", "skill_result", "adopted"),
    ("learn", "inherited_holdout_result", "exact_reproduced"),
}


@dataclass(frozen=True)
class Completed:
    request: str
    event: str
    session: str
    intent: str
    action: str
    witness_sha256: str


def _deny():
    raise PermissionError("preview_stopped_c_evidence_unproved")


def _inspect(view, *, anchor, expected_projection, expected_seed, live):
    """Only serve accepted facts within caller-authenticated stopped lease."""
    if (type(anchor) is not Anchor or not _hex(expected_seed)
            or type(expected_projection) is not dict
            or expected_projection.get("kind")!="matched_research_comparison"
            or not valid_result({k:v for k,v in expected_projection.items() if k!="kind"})
            or not callable(live) or live() is not True):
        _deny()
    anchor.check()
    request,event=anchor.request_sha256,anchor.event
    projection=digest(expected_projection)
    identity=view.identity()
    if identity.get("id")!=anchor.owner:
        _deny()
    key="outcome-research-matched:"+request
    marker=view.get("operational",key,{})
    sid=marker.get("turn")
    if (type(sid) is not str
            or sid != "cognition-session:"+digest(["outcome_research",digest(["matched_outcome",request]),expected_seed])):
        _deny()
    row=view.get("operational",sid,{})
    seed=row.get("seed",{})
    journal=row.get("journal")
    if (row.get("id")!=sid or row.get("kind")!="cognition_session"
            or seed.get("table")!="outcome_research" or seed.get("matched_request")!=request
            or seed.get("event_id")!=event or seed.get("content")!=expected_seed
            or seed.get("record")!=digest(["matched_outcome",request])
            or row.get("pending") or row.get("inference_inflight")
            or type(journal) is not list or not 1<=len(journal)<=256):
        _deny()
    proof=view.get("operational",PREFIX+sid,{})
    if (type(proof) is not dict or set(proof)!={
            "kind","request","event","session","projection_sha256","reason_call",
            "decision_index","decision_sha256","outcome_index","outcome_sha256","intent","action"}
            or proof["kind"]!="cold_research_action_witness"
            or (proof["request"],proof["event"],proof["session"],proof["projection_sha256"])
               !=(request,event,sid,projection)
            or not _hex(proof["intent"])
            or not all(type(proof[k]) is int and proof[k]>=0
                       for k in ("reason_call","decision_index","outcome_index"))
            or not 0<=proof["decision_index"]<proof["outcome_index"]<len(journal)):
        _deny()
    first,last=[journal[proof[k]] for k in ("decision_index","outcome_index")]
    if (type(first) is not dict or type(last) is not dict
            or digest(first)!=proof["decision_sha256"] or digest(last)!=proof["outcome_sha256"]
            or first.get("kind")!="interpretation"
            or (proof["action"],last.get("kind"),last.get("status")) not in _OPERATIONS
            or last.get("action")!=proof["action"]
            or proof["intent"] not in row.get("completed_intents",())):
        _deny()
    if proof["action"]=="recall":
        # An initial recall can be warranted by the verified comparison
        # before any local source is retrieved. Require subsequent evidence
        # assessment for the *same* retrieval, not merely a nonempty result.
        if (last.get("attempt") != proof["intent"] or not any(
                type(entry) is dict and entry.get("kind")=="retrieval_assessment"
                and entry.get("attempt")==proof["intent"]
                and entry.get("status") in ("criterion_witnessed_provisional",
                                            "quote_bound_interpretation_provisional")
                and entry.get("provenance")
                for entry in journal[proof["outcome_index"]+1:])):
            _deny()
    elif (first.get("citation") not in ("exact","wrapper_removed",
                                        "id_normalized","id_recovered_by_unique_quote")
          or not first.get("provenance")):
        _deny()
    receipt=view.get("operational","session_input:"+sid+":"+str(proof["reason_call"]),{})
    attempts=receipt.get("input_audit",{}).get("wire_attempts",())
    # Exact post-packing hash on the accepted provider response, not just a
    # pre-packing context or select-only observation.
    hit=(attempts[-1] if type(attempts) is list and attempts else {})
    if (receipt.get("session_id")!=sid or receipt.get("sent_to_provider") is not True
            or hit.get("wire_matched_projection_sha256")!=projection
            or hit.get("http_request_started") is not True
            or hit.get("http_response_received") is not True
            or hit.get("status")!="decoded" or hit.get("budget_phase")=="select"
            or live() is not True):
        _deny()
    return Completed(request,event,sid,proof["intent"],proof["action"],digest(proof))


def verify_stopped_c(view, **kwargs):
    """Caller supplies already pinned immutable read-only evaluator view."""
    if (os.getuid()<=0 or os.getuid()!=os.geteuid() or
            os.getgid()!=os.getegid() or type(view) is not _ClosedReadStore):
        _deny()
    # Never open or process SQLite as native root in this module.
    with view.transaction():
        return _inspect(view, **kwargs)
