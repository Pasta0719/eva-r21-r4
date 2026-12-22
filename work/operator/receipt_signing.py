"""Private evaluator helper, not a runtime service or custody boundary."""
from hashlib import sha256
from time import time
from dataclasses import asdict

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.kernel import canonical, digest
from eva.learning.protected_outcome_inspection import EvaluatorScope
from eva.learning.external_outcome_request import PreparedRequest
from eva.learning.independent_method_outcome_receipt import (
    _authority_shape, _expected_shape, _statement_bytes,
)


# One original signature, including the stopped handoff and the bounded
# cold phase (up to 720 seconds). Never renewed or extended post-exposure.
_PREVIEW_RECEIPT_SECONDS = 900


def _sign_current_native_outcome(request, expected, authority, key, coordinates, ledger):
    """Sign an already projected result of this operator's own native run only.

    Call inside the trusted operator after _expected_observation. Do not expose
    this function to a remote caller or accept a caller-supplied projection.
    """
    if (not _expected_shape(expected) or type(request) is not PreparedRequest
            or type(request.scope) is not EvaluatorScope
            or digest(["external-typed-outcome-request/1", asdict(request.scope),
                       request.evaluator_key_sha256, request.evaluator_revision]) != request.request_sha256
            or not _authority_shape(authority)
            or not isinstance(key, Ed25519PrivateKey)
            or key.public_key().public_bytes_raw() != authority.public_key
            or sha256(authority.public_key).hexdigest() != request.evaluator_key_sha256
            or authority.revision != request.evaluator_revision
            or expected.owner != request.scope.owner
            or expected.evaluated_parent != request.scope.evaluated_parent
            or expected.parent_pointer_epoch != request.scope.pointer_epoch
            or expected.custody_recovery_era != request.scope.recovery_era
            or expected.source_manifest_ref != request.scope.source_manifest_ref
            or expected.custodian_trust_revision != request.scope.custodian_revision
            or expected.study_protocol_id != request.scope.study_protocol_id
            or expected.protocol_precommit != request.scope.protocol_precommit
            or expected.plan_hash != request.scope.plan_sha256
            or expected.applicability_sha256 != request.scope.applicability_sha256
            or expected.evaluator_policy_sha256 != request.scope.policy_sha256
            or type(coordinates) is not tuple or len(coordinates) != 4
            or coordinates[1:] != (request.request_sha256, expected.comparison_evidence_manifest_sha256,
                                   request.evaluator_key_sha256)
            or ledger.current(*coordinates) != coordinates):
        return None
    def issue():
        now = int(time())
        raw = _statement_bytes(expected, authority, now, now + _PREVIEW_RECEIPT_SECONDS)
        return raw, key.sign(raw)

    projection = canonical(asdict(expected)).encode()
    return ledger.issue_once(coordinates, sha256(projection).hexdigest(), issue,
                             native_projection=projection)
