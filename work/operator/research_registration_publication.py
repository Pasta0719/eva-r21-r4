"""Read-only v3 public output verification for the stopped root supervisor.

This does not provide the lease, read private inputs, reserve a trial, or install
the root authority. Publication must preserve the checked exact bytes and lease.
"""

from dataclasses import asdict
from time import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from deployment_material import _coordinates, _data_json, _trial_format
from eva.kernel import canonical, digest
from eva.learning.independent_method_outcome_receipt import _authority_shape
from eva.learning.standing_method_review import research_standing_claim
from research_evaluator_registration import DRAFT
from research_trial_preparation import _signature, authenticate_research_parent


def verified_ready(signed_bytes, authority_bytes, draft_bytes, *,
                   approved_outer, approval_sha256, draft_sha256, cohort_sha256,
                   policy_sha256, deadline, expires_at, pinned_custodian,
                   pinned_evaluator, check_live):
    """Validate actual evaluator output against host-sealed coordinates."""
    def check():
        if (not callable(check_live) or check_live() is not True
                or type(expires_at) is not int or not time() < expires_at):
            raise PermissionError("preview_v3_publication_not_live")

    check()
    signed, authority, draft = map(_data_json, (signed_bytes, authority_bytes, draft_bytes))
    if (_trial_format(signed) != 3 or not _authority_shape(pinned_evaluator)
            or digest(draft) != draft_sha256
            or draft.keys() != {"format", "stock_approval_sha256", "outer", "spec", "public_key"}
            or draft["format"] != DRAFT or draft["stock_approval_sha256"] != approval_sha256
            or draft["public_key"] != pinned_evaluator.public_key.hex()
            or signed["research_scope"] != approved_outer
            or signed["research_scope"]["statement"] != draft["outer"]
            or signed["cohort_sha256"] != cohort_sha256
            or type(signed["deadline"]) is not int or signed["deadline"] != deadline
            or signed["research_scope"]["statement"].get("expires_at") != expires_at
            or canonical({k: v for k, v in signed.items() if k not in {"commitment_signature", "research_scope"}})
                  != canonical(draft["spec"])):
        raise PermissionError("preview_v3_publication_exact_stage_required")
    request, coords = _coordinates(signed)
    _, _, _, attestation = authenticate_research_parent(signed, request, pinned_custodian)
    if (request.scope.policy_sha256 != policy_sha256
            or request.evaluator_revision != pinned_evaluator.revision
            or pinned_custodian.key == pinned_evaluator.public_key
            or pinned_custodian.revision == pinned_evaluator.revision
            or signed["claim"] != research_standing_claim(request.scope.owner, attestation)):
        raise PermissionError("preview_v3_publication_authority_changed")
    from hashlib import sha256
    if coords[3] != sha256(pinned_evaluator.public_key).hexdigest():
        raise PermissionError("preview_v3_publication_evaluator_key_changed")
    Ed25519PublicKey.from_public_bytes(pinned_evaluator.public_key).verify(
        _signature(signed["commitment_signature"]),
        canonical(["eva-prospective-comparison-manifest/1", coords[1], coords[2]]).encode(),
    )
    expected = {"format": "eva-preview-current-evaluator/1", "scope": asdict(request.scope),
                "revision": pinned_evaluator.revision, "public_key": pinned_evaluator.public_key.hex(),
                "expires_at": expires_at, "eligible": True}
    if authority_bytes != canonical(expected).encode():
        raise PermissionError("preview_v3_publication_unexpected_authority")
    check()
    return authority_bytes
