"""Exact first-origin enrollment adapter. No measurement or adoption."""
from dataclasses import asdict
from hashlib import sha256
from secrets import token_hex
from time import time
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from continuation_predecessor import Predecessor
from deployment_material import _coordinates
from eva.kernel import canonical, digest
from eva.laboratory.guarded_input import bound_source
from eva.learning.external_outcome_request import PreparedRequest
from eva.learning.first_standing_scope import DOMAIN, FOLLOWUP_DOMAIN, verify, verify_followup
from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE
from eva.learning.independent_source_custody import Attestation
from eva.learning.local_custodian_trust import current_local_custodian, trusted_local_verifier
from eva.learning.method_assessment_policy import envelope
from eva.learning.method_lifecycle import _hex
from eva.learning.protected_outcome_inspection import EvaluatorScope
from first_qualification_scope import FirstScope, qualified_scope
from local_prospective_authorization import _preregister
from public_founder_material import public_founder_catalog

FORMAT = "eva-preview-machine-prospective/2"
REQUEST = "eva-preview-first-custody-draft/2"
TRIAL = "eva-preview-operator-trial/2"
_REQUEST = {"format","owner","seal","family","initial_sourcepack","cohort_sha256",
            "decision","plan","intent","group_description","applicability_sha256","expires"}
_PACKET = {"statement", "signature"}
_FOLLOWUP_REQUEST = "eva-preview-followup-custody-draft/1"
_PREVIOUS = {"round","predecessor_sourcepack","predecessor_decision","predecessor_terminal_sha256"}


def _prior_fields(predecessor):
    return dict(round=predecessor.round_number, predecessor_sourcepack=predecessor.sourcepack,
                predecessor_decision=predecessor.decision, predecessor_terminal_sha256=predecessor.terminal)



def _request(req, *, predecessor=None):
    followup = predecessor is not None
    if (type(req) is not dict or req.keys()!=(_REQUEST|_PREVIOUS if followup else _REQUEST)
            or req["format"]!=(_FOLLOWUP_REQUEST if followup else REQUEST)
            or (followup and (type(predecessor) is not Predecessor or type(req["round"]) is not int
                or {k:req[k] for k in _PREVIOUS} != _prior_fields(predecessor)))
            or type(req["expires"]) is not int or not time()<req["expires"]
            or type(req["group_description"]) is not dict or not 1<=len(canonical(req["group_description"]).encode())<=65536
            or not all(_hex(req[k]) for k in ("plan","intent","cohort_sha256"))):
        raise PermissionError("preview_first_enrollment_invalid_request")
    return FirstScope(req["seal"],req["family"],req["initial_sourcepack"],req["cohort_sha256"],
                      req["decision"],req["applicability_sha256"],predecessor)


def _qualified(origin, cohort, req, *, clean_stopped, predecessor=None):
    first=_request(req,predecessor=predecessor)

    def check():
        if clean_stopped() is not True:
            raise PermissionError("preview_first_enrollment_lease_lost")

    alternate, data, statement=qualified_scope(origin,cohort,first=first,
        group_description=req["group_description"],custody=bound_source(check,origin.transaction))
    chosen=alternate.selection
    if ((chosen.intent_key,chosen.intent_hash,chosen.plan_hash)!=(req["seal"],req["intent"],req["plan"])
            or statement["owner"]!=req["owner"]):
        raise PermissionError("preview_first_enrollment_alternate_changed")
    return data, statement


def unsigned_first_custody(origin, cohort, req, *, clean_stopped, predecessor=None):
    """No signatures/state writes; trusted root separately checks its own pending precommit."""
    with origin.transaction():
        return _qualified(origin,cohort,req,clean_stopped=clean_stopped,predecessor=predecessor)[1]


def outer_statement(req, attestation, *, predecessor=None):
    """Deterministic v2 signable bytes after protected root checked exact draft."""
    _request(req,predecessor=predecessor)
    if type(attestation) is not dict or attestation.keys()!=_PACKET:
        raise PermissionError("preview_first_enrollment_bad_attestation")
    row=attestation["statement"]
    return dict(type=DOMAIN if predecessor is None else FOLLOWUP_DOMAIN,owner=row["owner"],parent=row["incumbent_genome"],epoch=row["incumbent_epoch"],
        trust=row["trust_revision"],recovery=row["custody_recovery_era"],seal=req["seal"],intent=req["intent"],
        plan=req["plan"],catalog=digest(public_founder_catalog(req["owner"])),family=req["family"],
        initial_sourcepack=req["initial_sourcepack"],trial_sourcepack=req["cohort_sha256"],decision=req["decision"],
        expires=req["expires"],groups_sha256=digest(canonical(req["group_description"])),
        custody_sha256=digest([row,attestation["signature"]]),
        **({} if predecessor is None else _prior_fields(predecessor)))


def _packet(value):
    if (type(value) is not dict or value.keys()!=_PACKET or type(value["statement"]) is not dict
            or type(value["signature"]) is not str or len(value["signature"])!=128):
        raise PermissionError("preview_first_enrollment_bad_packet")
    signature=bytes.fromhex(value["signature"])
    if signature.hex()!=value["signature"]:
        raise PermissionError("preview_first_enrollment_noncanonical_signature")
    return value["statement"],signature


def first_manifest(req, attestation, first_scope, nonce, policy):
    return digest(["eva-preview-frozen-first-comparison-material/2",nonce,req,attestation,first_scope,policy])


def preflight_first(origin, prospective, *, clean_stopped, wall_limit=360, predecessor=None):
    """Check both real signatures, current alternate and idle lease without a cohort."""
    if (type(prospective) is not dict or prospective.keys()!=
            {"format","request","attestation","first_scope","later_scope_sha256","blind_commitment"}
            or prospective["format"]!=FORMAT or type(wall_limit) is not int or not 1<=wall_limit<=720):
        raise PermissionError("preview_first_enrollment_wrong_envelope")
    req=prospective["request"]
    _request(req,predecessor=predecessor)
    if _preregister(prospective["later_scope_sha256"],prospective["blind_commitment"])!=req["applicability_sha256"]:
        raise PermissionError("preview_first_enrollment_later_commitment_changed")
    statement,sig=_packet(prospective["attestation"])
    outer,osig=_packet(prospective["first_scope"])
    attestation=Attestation(statement,sig)
    with origin.transaction():
        if clean_stopped() is not True:
            raise PermissionError("preview_first_enrollment_lease_lost")
        verifier=verify if predecessor is None else verify_followup
        prior={k:v for k,v in _prior_fields(predecessor).items() if k!="round"} if predecessor is not None else {}
        selected,claim,row=verifier(origin,canonical(outer),osig,canonical(req["group_description"]),attestation,
            approved_catalog=public_founder_catalog(req["owner"]),trial_sourcepack=req["cohort_sha256"],**prior)
        if (row!=outer_statement(req,prospective["attestation"],predecessor=predecessor)
                or (selected.intent_hash,selected.plan_hash)!=(req["intent"],req["plan"])
                or origin.get("operational",claim) is not None or clean_stopped() is not True):
            raise PermissionError("preview_first_enrollment_wrong_authorization")
        return req,attestation,claim,row


def register_first(origin, cohort, prospective, *, clean_stopped, wall_limit=360, predecessor=None):
    """Revalidate under existing read-only origin lease, then emit normal evaluator pledge."""

    from local_evaluator_enrollment import _POLICY

    with origin.transaction():
        req,attestation,claim,row=preflight_first(origin,prospective,clean_stopped=clean_stopped,
                                                wall_limit=wall_limit,predecessor=predecessor)
        statement,sig=attestation.statement,attestation.signature
        data,expected=_qualified(origin,cohort,req,clean_stopped=clean_stopped,predecessor=predecessor)
        study,_,_,witnesses,scope=data
        seal=trusted_local_verifier(origin)(study.protocol_id,witnesses,scope,attestation)
        if seal is None or canonical(statement)!=canonical(expected) or clean_stopped() is not True:
            raise PermissionError("preview_first_enrollment_invalid_independent_attestation")
        key=Ed25519PrivateKey.generate()
        evaluator=EvaluatorAuthority(key.public_key().public_bytes_raw(),str(uuid4()),ROLE)
        if (evaluator.revision==row["trust"] or evaluator.public_key==current_local_custodian(origin).key):
            raise PermissionError("preview_first_enrollment_evaluator_not_distinct")
        nonce=token_hex(32)
        manifest=first_manifest(req,prospective["attestation"],prospective["first_scope"],nonce,_POLICY)
        precommit=envelope(protocol_id=study.protocol_id,intent_hash=req["intent"],plan_hash=req["plan"],
                           applicability_hash=seal.applicability_sha256,wall_s=60)
        scope=EvaluatorScope(row["owner"],row["parent"],row["epoch"],seal.recovery_era,row["trust"],
            study.protocol_id,precommit,_POLICY,req["plan"],seal.applicability_sha256,seal.evidence_manifest_ref)
        kh=sha256(evaluator.public_key).hexdigest()
        request=PreparedRequest(scope,kh,evaluator.revision,
            digest(["external-typed-outcome-request/1",asdict(scope),kh,evaluator.revision]))
        pledge=["eva-prospective-comparison-manifest/1",request.request_sha256,manifest]
        grant=dict(intent_key=req["seal"],plan_hash=req["plan"],expires_at=row["expires"],
            statement_json=canonical(statement),signature=sig.hex(),
            groups_json=canonical(req["group_description"]["groups"]),methods=req["group_description"]["methods"])
        signed=dict(format=TRIAL,first_scope=prospective["first_scope"],nonce=nonce,request=asdict(request),
            cohort_sha256=req["cohort_sha256"],comparison_manifest_sha256=manifest,deadline=wall_limit,
            grant=grant,claim=claim,commitment_signature=key.sign(canonical(pledge).encode()).hex())
        if _coordinates(signed)!=(request,(nonce,request.request_sha256,manifest,kh)):
            raise PermissionError("preview_first_enrollment_coordinate_mismatch")
        authority=dict(format="eva-preview-current-evaluator/1",scope=asdict(scope),revision=evaluator.revision,
                       public_key=evaluator.public_key.hex(),expires_at=row["expires"],eligible=True)
        later=dict(owner=scope.owner,evaluated_parent=scope.evaluated_parent,parent_pointer_epoch=scope.pointer_epoch,
            study_protocol_id=scope.study_protocol_id,protocol_precommit=scope.protocol_precommit,
            intent_hash=req["intent"],plan_hash=scope.plan_sha256,applicability_sha256=scope.applicability_sha256,
            comparison_evidence_manifest_sha256=manifest)
        return key,signed,authority,{"later_coordinates":later}
