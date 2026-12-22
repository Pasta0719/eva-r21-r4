"""Validate an evaluator's staged v3 outer statement before custody signing."""
from dataclasses import asdict
from time import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from enrollment_drafts import _unsigned_research_request
from eva.kernel import canonical, digest
from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE
from eva.learning.independent_source_custody import Attestation
from eva.learning.local_custodian_trust import current_local_custodian
from eva.learning.method_lifecycle import _hex
from eva.learning.standing_method_review import research_standing_claim
from local_evaluator_enrollment import _POLICY
from research_custody_approval import FORMAT as APPROVAL, _stock_lease, _bound_statement
from research_trial_preparation import FORMAT, OUTER, _signature

DRAFT = "eva-preview-v3-unsigned-outer-registration/1"


def rebuild_outer(origin, cohort, approval, staged, *, stop, stock, authenticated_stock_sha256,
                  pinned_custodian, pinned_evaluator, reservation, read_live_binding):
    """Independently reconstruct and verify canonical BEGIN output, without keys.

    Use a stopped read-only origin and frozen evaluator-only cohort. Identity,
    stock, and the reservation must come separately from staged.
    """
    if (type(staged) is not dict or set(staged)!={"format","stock_approval_sha256","spec","outer","public_key"}
            or staged["format"]!=DRAFT or type(approval) is not dict
            or set(approval)!={"format","request","attestation"} or approval["format"]!=APPROVAL
            or staged["stock_approval_sha256"]!=digest(approval)
            or type(pinned_evaluator) is not EvaluatorAuthority or pinned_evaluator.role!=ROLE
            or type(pinned_evaluator.public_key) is not bytes or len(pinned_evaluator.public_key)!=32
            or staged["public_key"]!=pinned_evaluator.public_key.hex()
            or type(reservation) is not dict or set(reservation)!={"nonce","deadline","expires_at"}
            or not _hex(reservation["nonce"]) or type(reservation["deadline"]) is not int
            or not 1<=reservation["deadline"]<=720 or type(reservation["expires_at"]) is not int
            or not time()<reservation["expires_at"]<=time()+2*reservation["deadline"]+1200):
        raise PermissionError("preview_research_outer_staged_shape")
    row=approval["request"]
    detached=approval["attestation"]
    if type(detached) is not dict or set(detached)!={"statement","signature"} or type(detached["statement"]) is not dict:
        raise PermissionError("preview_research_outer_approval_shape")
    statement=detached["statement"]
    synthetic_envelope={"format":"eva-preview-unsigned-enrollment/1","kind":"custody",
                        "signable_utf8":canonical(statement),
                        "draft":{"status":"unsigned_research_draft","statement":statement}}
    _bound_statement(row,synthetic_envelope,stop,stock["applicability_sha256"])
    lease=_stock_lease(row,statement,stop,stock,authenticated_stock_sha256)
    if reservation["expires_at"]>lease["expires_at"]:
        raise PermissionError("preview_research_outer_exceeds_stock_expiry")

    def check():
        if (read_live_binding()!=lease or pinned_custodian is None
                or time()>=reservation["expires_at"]):
            raise PermissionError("preview_research_outer_lease_changed")
        with origin.transaction():
            if current_local_custodian(origin)!=pinned_custodian:
                raise PermissionError("preview_research_outer_custodian_changed")

    check()
    attestation=Attestation(statement,_signature(detached["signature"]))
    base=digest(["eva-preview-frozen-research-comparison-material/1",approval,_POLICY,
                 reservation["nonce"],reservation["deadline"]])
    selection={k:row[k] for k in ("submission_key","pinned_submission_sha256","plan_hash",
                                "group_description","applicability_sha256")}
    request,compound=_unsigned_research_request(
        origin,cohort,attestation=attestation,evaluator=pinned_evaluator,policy_sha256=_POLICY,
        independent_comparison_sha256=base,**selection)
    exact_outer={"format":OUTER,"request_sha256":request.request_sha256,
                 "submission_key":row["submission_key"],"submission_sha256":row["pinned_submission_sha256"],
                 "base_comparison_sha256":base,"cohort_sha256":row["cohort_sha256"],
                 "expires_at":reservation["expires_at"],"nonce":reservation["nonce"]}
    exact_spec={"format":FORMAT,"request":asdict(request),"nonce":reservation["nonce"],
                "comparison_manifest_sha256":compound,"grant":{
                    "statement_json":canonical(statement),"signature":detached["signature"],
                    "groups_json":canonical(row["group_description"])},
                "claim":research_standing_claim(request.scope.owner,attestation),
                "deadline":reservation["deadline"],"cohort_sha256":row["cohort_sha256"]}
    if canonical(staged["outer"])!=canonical(exact_outer) or canonical(staged["spec"])!=canonical(exact_spec):
        raise PermissionError("preview_research_outer_stage_rebuild_changed")
    check()
    return exact_outer, lease


def sign_outer(origin, cohort, approval, staged, *, stop, stock, authenticated_stock_sha256,
               pinned_custodian, pinned_evaluator, reservation, read_live_binding, sign_custody):
    """Validate a stopped draft and sign only its reconstructed outer statement."""
    exact_outer, lease = rebuild_outer(
        origin, cohort, approval, staged, stop=stop, stock=stock,
        authenticated_stock_sha256=authenticated_stock_sha256,
        pinned_custodian=pinned_custodian, pinned_evaluator=pinned_evaluator,
        reservation=reservation, read_live_binding=read_live_binding)

    def check():
        if read_live_binding()!=lease or time()>=reservation["expires_at"]:
            raise PermissionError("preview_research_outer_lease_changed")
        with origin.transaction():
            if current_local_custodian(origin)!=pinned_custodian:
                raise PermissionError("preview_research_outer_custodian_changed")

    check()
    body=canonical(exact_outer).encode()
    signature=sign_custody(body)
    if type(signature) is not bytes or len(signature)!=64:
        raise PermissionError("preview_research_outer_custody_signature_shape")
    Ed25519PublicKey.from_public_bytes(pinned_custodian.key).verify(signature,body)
    check()
    return {"statement":exact_outer,"signature":signature.hex()}
