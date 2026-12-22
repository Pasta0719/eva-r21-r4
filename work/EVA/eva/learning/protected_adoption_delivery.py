"""Private atomic handoff after an exact same-live independent inspection.

No caller from the model, wire, or untrusted configuration is permitted.
"""
from dataclasses import asdict
import time

from eva.kernel import digest

from .external_outcome_request import PreparedRequest
from .independent_method_outcome_receipt import VerifiedReceipt, _expected_shape, verify_external_receipt
from .method_lifecycle import _hex
from .method_selection_binding import Selection
from .protected_outcome_inspection import EvaluatorScope, _InspectedOutcome
from .qualified_method_admission import QUALIFICATION
from .typed_method_inheritance import InheritanceDenied, PromotionSeal, evaluator_seam


def _deliver_adoption(store, *, request, expected, receipt, selection,
                      live_exact, retained_exact, persist_exact, raw, signature, current_evaluator):
    """Accept only the pair returned by the same live protected inspector.

    The host wraps its already pinned read-only live check (including the
    exact local observation reconciliation). The post-install check verifies
    protected original evidence and actual lineage; persistence writes only
    a locator and disposition in this Store. Never call an external service
    inside these callbacks. A receipt parsed from wire is not such a pair.
    """
    if (not store.db.in_transaction or type(request) is not PreparedRequest
            or not _expected_shape(expected) or type(receipt) is not VerifiedReceipt
            or type(selection) is not Selection
            or not all(callable(fn) for fn in (live_exact, retained_exact, persist_exact, current_evaluator))):
        raise InheritanceDenied("unbound_protected_adoption_delivery")
    scope = EvaluatorScope(expected.owner, expected.evaluated_parent, expected.parent_pointer_epoch,
        expected.custody_recovery_era, expected.custodian_trust_revision, expected.study_protocol_id,
        expected.protocol_precommit, expected.evaluator_policy_sha256, expected.plan_hash,
        expected.applicability_sha256, expected.source_manifest_ref)
    if (type(request.scope) is not EvaluatorScope or request.scope != scope
            or request.request_sha256 != digest(["external-typed-outcome-request/1",asdict(scope),
                request.evaluator_key_sha256,request.evaluator_revision])
            or not _hex(receipt.signed_receipt_sha256)
            or not _hex(receipt.evaluator_key_sha256)
            or receipt.evaluator_key_sha256 != request.evaluator_key_sha256
            or receipt.evaluator_revision != request.evaluator_revision
            or type(receipt.expires_at) is not int
            or (selection.intent_hash, selection.plan_hash) != (expected.intent_hash, expected.plan_hash)):
        raise InheritanceDenied("unbound_protected_adoption_delivery")
    # Metadata does not include the expected outcome. Cryptographically
    # rebind the exact expected+wire pair before allowing even a pending ticket.
    if verify_external_receipt(store, raw, signature, expected=expected,
            selected_plan=selection.materialize(store), current_evaluator=current_evaluator) != receipt:
        raise InheritanceDenied("unbound_protected_adoption_delivery")
    token = object()
    seal = PromotionSeal(expected.protocol_precommit, receipt.signed_receipt_sha256,
        expected.measurement_sha256, expected.applicability_sha256, expected.intent_hash, expected.plan_hash)

    def unexpired():
        return time.time() < receipt.expires_at

    def lease():
        return (store.db.in_transaction and unexpired()
                and live_exact() is True and unexpired())

    def pending(origin, opaque, selected):
        return seal if origin is store and opaque is token and selected is selection and lease() else None

    def parent(origin, candidate, owner, old):
        return (origin is store and candidate == seal
                and (owner, old) == (expected.owner, expected.evaluated_parent) and lease())

    def retained(origin, candidate, owner, old):
        return (origin is store and candidate == seal
                and (owner, old) == (expected.owner, expected.evaluated_parent) and unexpired()
                and retained_exact(origin, candidate, owner, old) is True and unexpired())

    def persist(origin, link):
        return (origin is store and link.seal == seal
                and (link.owner, link.evaluated_parent, link.parent_epoch, link.admission_epoch)
                == (expected.owner, expected.evaluated_parent, expected.parent_pointer_epoch,
                    expected.local_admission_epoch)
                and unexpired() and persist_exact(origin, link) is True)

    seam = evaluator_seam(verify_pending=pending, verify_parent=parent,
                          verify_installed=retained, record_install=persist)
    return seam.adopt(store, seam.authorize(store, selection, token))


def _deliver_inspected_adoption(store, *, request, inspected, selection, wire,
                                check_live_qualification, retained_exact,
                                persist_exact, current_evaluator):
    """Private join for a host that still owns the original live inspection.

    The paired object is not authority by type. The original still-pending
    assay must supply both this exact object and the synchronous callback
    that repeats its live checks and returns the reconciled qualification
    locator. This helper never calls the receiver, publishes retained proof,
    or changes any default standing behavior.
    """
    if (not store.db.in_transaction or type(inspected) is not _InspectedOutcome
            or type(inspected.qualification_key) is not str
            or not inspected.qualification_key.startswith(QUALIFICATION)
            or not _hex(inspected.qualification_key[len(QUALIFICATION):])
            or type(wire) is not tuple or len(wire) != 2
            or type(wire[0]) is not bytes or type(wire[1]) is not bytes
            or not callable(check_live_qualification)):
        raise InheritanceDenied("unbound_inspected_adoption")

    def live_exact():
        live_key = check_live_qualification()
        return type(live_key) is str and live_key == inspected.qualification_key

    return _deliver_adoption(store, request=request, expected=inspected.expected,
        receipt=inspected.receipt, selection=selection, live_exact=live_exact,
        retained_exact=retained_exact, persist_exact=persist_exact, raw=wire[0],
        signature=wire[1], current_evaluator=current_evaluator)


def _deliver_live_local_install(store, *, request, inspected, selection, wire,
                                check_live_qualification, current_lease,
                                record_local, current_evaluator):
    """Same-scope CAS only; the temporary install evidence is never exported.

    The receipt and expected measurement have already been independently
    checked in the pending assay. In installed mode, authenticate the same
    evidence again against the savepoint's actual new child and current
    authority. The seam checks full deterministic lineage. Cold startup
    always requires a separate protected source of committed-child proof.
    """
    from .retained_install_proof import ProtectedInstall, installed_verifier

    if not all(callable(check) for check in (current_lease,record_local,current_evaluator)):
        raise InheritanceDenied("unbound_local_install")
    provisional=None

    def record(origin, link):
        nonlocal provisional
        if (origin is not store or not origin.db.in_transaction or provisional is not None
                or current_lease() is not True or record_local(origin,link) is not True):
            return False
        provisional=ProtectedInstall(link,inspected.expected,*wire)
        return True

    def lookup(ref):
        if provisional is not None and provisional.link.seal.proof_ref == ref:
            return provisional
        return None

    installed=installed_verifier(protected_lookup=lookup,
        current_evaluator=lambda expected: current_evaluator()
            if expected == inspected.expected else None)

    def retained(origin,seal,owner,parent):
        return (origin is store and origin.db.in_transaction and current_lease() is True
                and installed(origin,seal,owner,parent) is True and current_lease() is True)

    try:
        return _deliver_inspected_adoption(store,request=request,inspected=inspected,
            selection=selection,wire=wire,check_live_qualification=check_live_qualification,
            retained_exact=retained,persist_exact=record,current_evaluator=current_evaluator)
    finally:
        provisional=None
