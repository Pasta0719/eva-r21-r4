"""Evaluator-side v3 registration, separate from host enrollment and trial execution."""

from dataclasses import asdict
import json
from secrets import token_hex
from time import time
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from deployment_material import _coordinates, _trial_format
from enrollment_drafts import _unsigned_research_request
from eva.kernel import canonical, digest
from eva.learning.independent_method_outcome_receipt import ROLE, EvaluatorAuthority
from eva.learning.independent_source_custody import Attestation
from eva.learning.local_custodian_trust import current_local_custodian
from eva.learning.method_lifecycle import _hex
from eva.learning.standing_method_review import research_standing_claim
from local_evaluator_enrollment import _POLICY
from research_trial_preparation import (
    FORMAT, OUTER, _signature, verified_research_material,
)

APPROVAL = "eva-preview-v3-custody-approval/1"
DRAFT = "eva-preview-v3-unsigned-outer-registration/1"
_SELECTION = {"submission_key", "pinned_submission_sha256", "plan_hash", "group_description", "applicability_sha256"}
_DRAFT = {"format", "stock_approval_sha256", "spec", "outer", "public_key"}


def _bound(origin, pinned_custodian, check_live, expires_at):
    if (not callable(check_live) or check_live() is not True
            or type(expires_at) is not int or not time() < expires_at
            or pinned_custodian is None):
        raise PermissionError("preview_v3_registration_lease_or_custody_changed")
    with origin.transaction():
        if current_local_custodian(origin) != pinned_custodian:
            raise PermissionError("preview_v3_registration_lease_or_custody_changed")


def _build(origin, cohort, approval, *, key, revision, nonce, deadline, expires_at,
           cohort_pin, applicability_pin, pinned_custodian, check_live):
    _bound(origin, pinned_custodian, check_live, expires_at)
    if (type(approval) is not dict or approval.keys() != {"format", "request", "attestation"}
            or approval["format"] != APPROVAL or not all(map(_hex, (cohort_pin, applicability_pin, nonce)))
            or type(deadline) is not int or not 1 <= deadline <= 720
            or expires_at > time() + 2 * deadline + 1200):
        raise PermissionError("preview_v3_registration_approval_shape")
    approval = json.loads(canonical(approval))
    row, detached = approval["request"], approval["attestation"]
    if (type(row) is not dict or row.keys() != _SELECTION | {"format", "owner", "cohort_sha256"}
            or row["format"] != "eva-preview-research-enrollment-draft/3"
            or row["cohort_sha256"] != cohort_pin or row["applicability_sha256"] != applicability_pin
            or type(detached) is not dict or detached.keys() != {"statement", "signature"}
            or type(detached["statement"]) is not dict or detached["statement"].get("owner") != row["owner"]):
        raise PermissionError("preview_v3_registration_approval_binding")
    att = Attestation(detached["statement"], _signature(detached["signature"]))
    role = EvaluatorAuthority(key.public_key().public_bytes_raw(), revision, ROLE)
    base = digest(["eva-preview-frozen-research-comparison-material/1", approval, _POLICY, nonce, deadline])
    request, compound = _unsigned_research_request(
        origin, cohort, attestation=att, evaluator=role, policy_sha256=_POLICY,
        independent_comparison_sha256=base, **{k: row[k] for k in _SELECTION},
    )
    outer = {"format": OUTER, "request_sha256": request.request_sha256,
             "submission_key": row["submission_key"], "submission_sha256": row["pinned_submission_sha256"],
             "base_comparison_sha256": base, "cohort_sha256": cohort_pin, "expires_at": expires_at, "nonce": nonce}
    spec = {"format": FORMAT, "request": asdict(request), "nonce": nonce, "comparison_manifest_sha256": compound,
            "grant": {"statement_json": canonical(att.statement), "signature": att.signature.hex(),
                      "groups_json": canonical(row["group_description"])},
            "claim": research_standing_claim(request.scope.owner, att), "deadline": deadline, "cohort_sha256": cohort_pin}
    _bound(origin, pinned_custodian, check_live, expires_at)
    return {"format": DRAFT, "stock_approval_sha256": digest(approval), "spec": spec,
            "outer": outer, "public_key": role.public_key.hex()}, request, role


def begin(origin, cohort, approval, *, cohort_pin, applicability_pin, pinned_custodian,
          check_live, deadline, expires_at, nonce=None):
    """Freeze evaluator coordinates. The key and complete draft stay evaluator-private."""
    _bound(origin, pinned_custodian, check_live, expires_at)
    key = Ed25519PrivateKey.generate()
    draft, _, _ = _build(
        origin, cohort, approval, key=key, revision=str(uuid4()), nonce=token_hex(32) if nonce is None else nonce,
        deadline=deadline, expires_at=expires_at, cohort_pin=cohort_pin, applicability_pin=applicability_pin,
        pinned_custodian=pinned_custodian, check_live=check_live,
    )
    return key, draft


def finalize(origin, open_cohort, approval, staged, detached_outer, *, key, cohort_pin,
             applicability_pin, pinned_custodian, check_live):
    """Verify stopped origin and exact dual custody signatures before opening the cohort."""
    if (type(staged) is not dict or staged.keys() != _DRAFT or staged["format"] != DRAFT
            or type(detached_outer) is not dict or detached_outer.keys() != {"statement", "signature"}
            or type(staged["outer"]) is not dict or detached_outer["statement"] != staged["outer"]):
        raise PermissionError("preview_v3_registration_outer_binding")
    expires_at = staged["outer"].get("expires_at")
    _bound(origin, pinned_custodian, check_live, expires_at)
    old = staged["spec"]
    candidate = {**old, "research_scope": detached_outer}
    expected, _ = _coordinates(candidate)
    if (staged["public_key"] != key.public_key().public_bytes_raw().hex()
            or not _hex(cohort_pin) or cohort_pin != old["cohort_sha256"]
            or not _hex(applicability_pin) or applicability_pin != expected.scope.applicability_sha256
            or digest(approval) != staged["stock_approval_sha256"]):
        raise PermissionError("preview_v3_registration_pinned_input_changed")
    with origin.transaction():
        material = verified_research_material(candidate, expected, origin)
        if (old["claim"] != research_standing_claim(expected.scope.owner, material.custody)
                or origin.get("operational", old["claim"]) is not None):
            raise PermissionError("preview_v3_registration_claim_changed")
    _bound(origin, pinned_custodian, check_live, expires_at)
    with open_cohort() as cohort:
        draft, request, role = _build(
            origin, cohort, approval, key=key, revision=expected.evaluator_revision, nonce=old["nonce"],
            deadline=old["deadline"], expires_at=expires_at, cohort_pin=cohort_pin,
            applicability_pin=applicability_pin, pinned_custodian=pinned_custodian, check_live=check_live,
        )
    if request != expected or draft != staged:
        raise PermissionError("preview_v3_registration_draft_changed")
    _bound(origin, pinned_custodian, check_live, expires_at)
    wire = canonical(["eva-prospective-comparison-manifest/1", request.request_sha256,
                      candidate["comparison_manifest_sha256"]]).encode()
    signed = {**candidate, "commitment_signature": key.sign(wire).hex()}
    if _trial_format(signed) != 3 or _coordinates(signed)[0] != request:
        raise PermissionError("preview_v3_registration_bad_signed_trial")
    public_authority = {"format": "eva-preview-current-evaluator/1", "scope": asdict(request.scope),
                        "revision": role.revision, "public_key": role.public_key.hex(),
                        "expires_at": expires_at, "eligible": True}
    _bound(origin, pinned_custodian, check_live, expires_at)
    return signed, public_authority
