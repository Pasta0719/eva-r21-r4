"""Locally scoped forecasts of one isolated calculation; never action evidence."""
import json

from ..dsl import typecheck
from ..kernel import digest, now

PROPOSAL="calculation-forecast:"
COMPARISON="calculation-forecast-comparison:"
SETTING="record_calculation_forecasts"
VERSION=1
SUPPORTED={"num","bool"}


def parse(proposed,output_type):
    if output_type not in SUPPORTED:
        return None
    if isinstance(proposed,str):
        if not proposed.strip() or len(proposed)>64:
            return None
        try:
            proposed=json.loads(proposed)
        except ValueError:
            return None
    return proposed if typecheck(proposed,output_type) else None


def binding(store,program,method,source_bindings,inherited):
    """Only sizes and fingerprints are stored, not raw execution operands."""
    return {"execution_hash":method,"program_hash":digest(program),
            "source_bindings_hash":digest(source_bindings),
            "inherited_programs_hash":digest(inherited),"genome":store.genome()["genome_id"],
            "output_type":program["output_type"]}


def commit(store,row,proposed,bound,model):
    """Persist on the same transaction as pending=running, before worker awaits."""
    value=parse(proposed,bound["output_type"])
    if value is None:
        return None
    prior={"kind":"calculation_forecast","version":VERSION,"session_id":row["id"],
           "intent":row["pending"]["intent"],"binding":bound,"value":value,
           "model":model,"scope":"proposal_for_saved_input_calculation_not_observation",
           "phase":"committed_before_worker","at":now()}
    ident=PROPOSAL+digest(prior)
    store.put("operational",ident,prior)
    return ident


def _committed(store,ident):
    row=store.get("operational",ident,{})
    if (not isinstance(row,dict) or row.get("version")!=VERSION or row.get("kind")!="calculation_forecast"
            or row.get("phase")!="committed_before_worker" or ident!=PROPOSAL+digest(row)):
        return None
    return row


def _result(store,ident,status,**fields):
    key=COMPARISON+ident.removeprefix(PROPOSAL)
    if store.get("operational",key) is not None:
        return None
    store.put("operational",key,{"kind":"calculation_forecast_comparison","version":VERSION,
        "status":status,"forecast_id":ident,"scope":"local_snapshot_comparison_not_achieved_goal",
        "at":now(),**fields})
    return key


def reject(store,row,reason):
    """No comparison if work never completed twice under the frozen binding."""
    ident=(row.get("pending") or {}).get("forecast_id")
    if not isinstance(ident,str) or not ident.startswith(PROPOSAL):
        return None
    return _result(store,ident,"unscored",session_id=row["id"],reason=reason)


def compare(store,row,bound,outputs,replay_outputs,measured_receipt):
    """Called only with identical subprocess returns and a saved measured receipt."""
    pending=row.get("pending") or {}
    ident=pending.get("forecast_id")
    if not isinstance(ident,str) or not ident.startswith(PROPOSAL):
        return None
    proposal=_committed(store,ident)
    measured=store.get("operational",measured_receipt,{})
    expected_type=bound["output_type"]
    if (not proposal or proposal.get("session_id")!=row["id"]
            or proposal.get("intent")!=pending.get("intent") or proposal.get("binding")!=bound
            or not isinstance(outputs,list) or not isinstance(replay_outputs,list)
            or not len(outputs)==len(replay_outputs)==1 or outputs!=replay_outputs
            or not typecheck(outputs[0],expected_type) or not typecheck(replay_outputs[0],expected_type)
            or measured.get("kind")!="cognition_stall_receipt" or measured.get("category")!="isolated_outcome"
            or measured.get("session_id")!=row["id"] or measured.get("status")!="reproduced"
            or measured.get("output_hash")!=digest(outputs) or measured.get("execution_hash")!=bound["execution_hash"]):
        return reject(store,row,"incompatible_or_changed_forecast_binding")
    expected=parse(proposal["value"],bound["output_type"])
    if expected is None:
        return reject(store,row,"invalid_committed_value")
    # No precision tolerance or weighted reward is inferred.
    fields={"session_id":row["id"],"measured_receipt":measured_receipt,
            "output_hash":digest(outputs),"output_type":bound["output_type"],
            "comparison":"equal" if outputs[0]==expected else "different"}
    if bound["output_type"]=="num":
        fields["absolute_difference"]=abs(outputs[0]-expected)
    return _result(store,ident,"compared",**fields)
