"""Detached prospective request preparation, no evaluator issuer or authority grant.

An external operator may independently pin a policy and resolve its current
role-separated evaluator for this exact cohort. Without separately retained
raw evaluation evidence the existing assay cannot issue a signed decision.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256

from eva.kernel import canonical, digest
from .independent_method_outcome_receipt import ExpectedOutcome, _authority_shape
from .method_lifecycle import _hex
from .protected_outcome_inspection import DENY, EvaluatorScope, capture_inspection


@dataclass(frozen=True)
class PreparedRequest:
    scope: EvaluatorScope
    evaluator_key_sha256: str
    evaluator_revision: str
    request_sha256: str


def _capture_request(gate, approval, *, operator_scope, operator_policy_sha256, resolve_external_evaluator,
                     expected_from_independent_evidence, _with_evidence=False):
    if type(operator_scope) is not EvaluatorScope or not callable(resolve_external_evaluator):
        return None
    scope_pin=None
    authority_pin=None

    def scoped_read(scope):
        nonlocal scope_pin, authority_pin
        # A request discovered from the assay is not sufficient to authorize
        # it. An independently provisioned operator must already name it.
        if scope != operator_scope or scope.policy_sha256!=operator_policy_sha256:
            return None
        authority=resolve_external_evaluator(scope)
        if not _authority_shape(authority):
            return None
        if scope_pin is None:
            scope_pin,authority_pin=scope,authority
        return authority if (scope,authority)==(scope_pin,authority_pin) else None

    guarded=capture_inspection(gate,approval,evaluator_policy_sha256=operator_policy_sha256,
                               expected_from_independent_evidence=expected_from_independent_evidence,current_evaluator=scoped_read,
                               _with_evidence=_with_evidence)
    if guarded is None or scope_pin is None:
        return None
    key_sha=sha256(authority_pin.public_key).hexdigest()
    stamp=digest(["external-typed-outcome-request/1",asdict(scope_pin),key_sha,authority_pin.revision])
    return PreparedRequest(scope_pin,key_sha,authority_pin.revision,stamp),guarded


def prepare_external_request(gate, approval, *, operator_scope, operator_policy_sha256, resolve_external_evaluator):
    """Read-only, before native gate proof/assay. Returns metadata, not authority."""
    try:
        captured=_capture_request(gate,approval,operator_scope=operator_scope,
                             operator_policy_sha256=operator_policy_sha256,
                             resolve_external_evaluator=resolve_external_evaluator,
                             expected_from_independent_evidence=lambda:None)
        return captured[0] if captured is not None else None
    except DENY:
        return None


def prepare_scoped_research_request(raw, gate, approval, *, operator_scope, operator_policy_sha256,
                                    pinned_submission_sha256, resolve_external_evaluator):
    """Link a normal session submission to an already independently approved scope.

    The protected caller must pin the exact submission ID from reviewed
    bytes and provide the normal scope/approval; neither comes from EVA's
    record. No fallback to authorizing the submitted plan by its shape.
    """
    from .research_submission import coordinates

    if type(operator_scope) is not EvaluatorScope or not _hex(pinned_submission_sha256):
        return None
    try:
        stamp = coordinates(raw, owner=operator_scope.owner, parent=operator_scope.evaluated_parent,
                            epoch=operator_scope.pointer_epoch, plan_sha256=operator_scope.plan_sha256)
    except DENY:
        return None
    if stamp != pinned_submission_sha256:
        return None
    return prepare_external_request(gate, approval, operator_scope=operator_scope,
                operator_policy_sha256=operator_policy_sha256,resolve_external_evaluator=resolve_external_evaluator)


def reverify_external_request(request, gate, approval, *, operator_policy_sha256, resolve_external_evaluator):
    """Verify the unchanged prospective request or fail closed; never reopen it."""
    if type(request) is not PreparedRequest:
        return False
    current=prepare_external_request(gate,approval,operator_scope=request.scope,
                operator_policy_sha256=operator_policy_sha256,resolve_external_evaluator=resolve_external_evaluator)
    return current is not None and request==current


def bind_one_shot_inspection(request, gate, approval, *, resolve_external_evaluator,
                             expected_from_independent_evidence,
                             comparison_manifest_sha256, commitment_signature, _with_evidence=False):
    """Trusted host verifier only; neither signs, issues, nor admits a method.

    The independent host must provision the same request and evidence
    supplier before native proof. Its current evaluator must sign a separate,
    domain-separated commitment to an independently frozen comparison
    manifest. This does not attest that the manifest's contents are valid.
    An attempt consumes this handle even on
    refusal. This is in-process single use, not a durable spend registry.
    """
    if (type(request) is not PreparedRequest or type(request.scope) is not EvaluatorScope
            or not callable(expected_from_independent_evidence)
            or not _hex(request.request_sha256) or not _hex(comparison_manifest_sha256)
            or type(commitment_signature) is not bytes or len(commitment_signature)!=64):
        return None

    statement=canonical(["eva-prospective-comparison-manifest/1",request.request_sha256,
                         comparison_manifest_sha256]).encode("utf-8")

    def committed_authority(scope):
        authority=resolve_external_evaluator(scope)
        if not _authority_shape(authority):
            return None
        try:
            from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        except ImportError:
            return None
        try:
            Ed25519PublicKey.from_public_bytes(authority.public_key).verify(commitment_signature,statement)
        except (InvalidSignature,UnsupportedAlgorithm):
            return None
        return authority

    def committed_evidence():
        expected=expected_from_independent_evidence()
        return expected if (type(expected) is ExpectedOutcome
                            and expected.comparison_evidence_manifest_sha256==comparison_manifest_sha256) else None

    try:
        captured=_capture_request(gate,approval,operator_scope=request.scope,
                    operator_policy_sha256=request.scope.policy_sha256,
                    resolve_external_evaluator=committed_authority,
                    expected_from_independent_evidence=committed_evidence,_with_evidence=_with_evidence)
    except DENY:
        return None
    if captured is None or captured[0]!=request:
        return None
    _,inspect=captured
    from threading import Lock
    lock=Lock()

    def once(qualification_key, signed_bytes, signature):
        nonlocal inspect
        with lock:
            chosen,inspect=inspect,None
        return None if chosen is None else chosen(qualification_key,signed_bytes,signature)

    return once


def scoped_research_manifest(request, *, pinned_submission_sha256, comparison_manifest_sha256):
    """Commit to the exact reviewed wire and the independently frozen comparison.

    The arguments come from protected enrollment, never the submitting model.
    This digest does not establish independence or replace a nonce/ledger.
    """
    if (type(request) is not PreparedRequest or type(request.scope) is not EvaluatorScope
            or not _hex(request.request_sha256) or not _hex(pinned_submission_sha256)
            or not _hex(comparison_manifest_sha256)):
        raise ValueError("scoped_research_commitment_shape")
    return digest(["eva-scoped-research-comparison/1",request.request_sha256,
                   pinned_submission_sha256,comparison_manifest_sha256])


def bind_scoped_research_inspection(raw, request, gate, approval, *,
                                    pinned_submission_sha256, comparison_manifest_sha256,
                                    resolve_external_evaluator, expected_from_independent_evidence,
                                    commitment_signature, _with_evidence=False):
    """Bind the ordinary proposal and independent policy to the same outcome.

    The existing inspector verifies authority and a signature over the merged
    manifest. The protected caller must still claim the existing external
    nonce before running an assay; this wrapper does not mint or claim one.
    There is no fallback to an unscoped manifest if the exact wire mismatches.
    """
    if type(request) is not PreparedRequest or type(request.scope) is not EvaluatorScope:
        return None
    try:
        merged=scoped_research_manifest(request,pinned_submission_sha256=pinned_submission_sha256,
                                        comparison_manifest_sha256=comparison_manifest_sha256)
        scoped=prepare_scoped_research_request(raw,gate,approval,operator_scope=request.scope,
                  operator_policy_sha256=request.scope.policy_sha256,
                  pinned_submission_sha256=pinned_submission_sha256,
                  resolve_external_evaluator=resolve_external_evaluator)
        if scoped is None or scoped!=request:
            return None
        return bind_one_shot_inspection(request,gate,approval,
                    resolve_external_evaluator=resolve_external_evaluator,
                    expected_from_independent_evidence=expected_from_independent_evidence,
                    comparison_manifest_sha256=merged,commitment_signature=commitment_signature,
                    _with_evidence=_with_evidence)
    except DENY:
        return None
