"""Decode only the v2 protected enrollment. No label, DB or signer access."""
from dataclasses import dataclass
import json
from functools import partial

from continuation_predecessor import Predecessor

from eva.kernel import canonical
from eva.learning import input_signature
from eva.learning.first_standing_scope import _scope
from eva.learning.method_assessment_policy import envelope
from eva.learning.standing_method_review import FirstStandingGrant
from eva.perception.example_manifest import parse_table
from public_founder_material import public_founder_catalog, public_founder_material

FORMAT = "eva-preview-operator-trial/2"
_FIELDS = {"intent_key","plan_hash","expires_at","statement_json","signature","groups_json","methods"}


@dataclass(frozen=True)
class FirstTrialCoordinates:
    """Shared structurally checked wire view, not a capability or verdict."""
    statement_json: str
    signature: bytes
    groups_json: str
    catalog_json: str
    custody_json: str
    custody_signature: bytes


def first_trial_coordinates(spec, request, *, predecessor=None):
    row,outer=spec["grant"],spec["first_scope"]
    if (spec["format"]!=FORMAT or type(row) is not dict or row.keys()!=_FIELDS
            or type(outer) is not dict or outer.keys()!={"statement","signature"}
            or type(outer["statement"]) is not dict or type(row.get("groups_json")) is not str
            or type(row.get("statement_json")) is not str or type(row.get("methods")) is not list):
        raise PermissionError("preview_first_trial_frozen_shape")
    groups=json.loads(row["groups_json"])
    custody=json.loads(row["statement_json"])
    if (type(groups) is not list or canonical(groups)!=row["groups_json"]
            or type(custody) is not dict or canonical(custody)!=row["statement_json"]
            or any(type(encoded) is not str or len(encoded)!=128 or bytes.fromhex(encoded).hex()!=encoded
                   for encoded in (row["signature"],outer["signature"]))):
        raise PermissionError("preview_first_trial_frozen_encoding")
    scope=request.scope
    catalog=public_founder_catalog(scope.owner)
    raw=canonical(outer["statement"])
    outer_sig=bytes.fromhex(outer["signature"])
    if predecessor is not None and type(predecessor) is not Predecessor:
        raise PermissionError("preview_followup_trial_no_protected_predecessor")
    first=_scope(raw,outer_sig,canonical({"groups":groups,"methods":row["methods"]}),
                 catalog,spec["cohort_sha256"],
                 predecessor_sourcepack=None if predecessor is None else predecessor.sourcepack)
    if predecessor is not None and (
            first["round"],first["predecessor_decision"],first["predecessor_terminal_sha256"]) != (
                predecessor.round_number,predecessor.decision,predecessor.terminal):
        raise PermissionError("preview_followup_trial_predecessor_changed")
    if (first["owner"],first["parent"],first["epoch"],first["trust"],first["recovery"],
            first["seal"],first["plan"],first["expires"]) != (
            scope.owner,scope.evaluated_parent,scope.pointer_epoch,scope.custodian_revision,
            scope.recovery_era,row["intent_key"],scope.plan_sha256,row["expires_at"]):
        raise PermissionError("preview_first_trial_request_scope_changed")
    if (row["plan_hash"]!=first["plan"] or custody.get("study_protocol_id")!=scope.study_protocol_id
            or custody.get("applicability_sha256")!=scope.applicability_sha256
            or envelope(protocol_id=scope.study_protocol_id,intent_hash=first["intent"],
                        plan_hash=first["plan"],applicability_hash=scope.applicability_sha256,wall_s=60)
            !=scope.protocol_precommit):
        raise PermissionError("preview_first_trial_qualification_changed")
    return FirstTrialCoordinates(raw,outer_sig,canonical({"groups":groups,"methods":row["methods"]}),
                                 canonical(catalog),row["statement_json"],bytes.fromhex(row["signature"]))


def first_frozen_grant(spec,request,*,predecessor=None):
    coords=first_trial_coordinates(spec,request,predecessor=predecessor)
    first=json.loads(coords.statement_json)
    groups=json.loads(coords.groups_json)
    row=spec["grant"]
    inputs=set()
    measured=None
    for name,raw in public_founder_material(first["owner"]).items():
        if not name.endswith(("_training.json","_holdout.json","_replay.json")):
            continue
        _,_,data=parse_table(raw.decode())
        inputs.update(input_signature(x[0]) for x in data)
        if name == first["family"]+"_training.json":
            measured=data
    if measured is None:
        raise PermissionError("preview_first_trial_public_registration_missing")
    extra={}
    if predecessor is not None:
        from automatic_synthetic_material import is_followup_trial_input
        extra.update(predecessor=(predecessor.sourcepack,predecessor.decision,predecessor.terminal),
                     trial_partition=partial(is_followup_trial_input,round_number=predecessor.round_number))
    return FirstStandingGrant("",first["decision"],row["intent_key"],row["plan_hash"],row["expires_at"],
        coords.custody_json,coords.custody_signature,row["groups_json"],tuple(groups["methods"]),
        outer_json=coords.statement_json,outer_signature=coords.signature,cohort_sha256=first["trial_sourcepack"],
        public_catalog_json=coords.catalog_json,public_training_json=canonical(measured),
        public_inputs=tuple(sorted(inputs)),**extra)
