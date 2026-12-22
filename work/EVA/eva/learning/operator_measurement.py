"""Protected-operator projection for *its own* native isolated run.

No database, receipt, wire result or signing key is accepted here. Call only
inside the trusted measurement host from its direct native return and frozen
run coordinates, never from an EVA report received over transport. This pure
projection does not itself provide independence, authenticate a process or
authorize a signer/adoption.
"""
from hashlib import sha256

from eva.kernel import digest
from .external_outcome_request import PreparedRequest
from .independent_method_outcome_receipt import ExpectedOutcome, _expected_shape
from .method_lifecycle import _hex
from .method_qualification_evidence import retained
from .prospective_method_admission import RESULT_PREFIX, _observation_record
from .qualified_method_admission import QUALIFICATION, QualifiedMethodAdmission, ScopeSeal, _qualification_record
from .shadow_admission import AdmissionError


def _expected_observation(request, *, logical_protocol, intent_key, intent_hash,
                          local_admission_epoch, manifest, wall_seconds, native, references):
    if type(request) is not PreparedRequest or not _hex(intent_hash) or not _hex(manifest):
        raise AdmissionError("operator_measurement_invalid_precommit")
    scope = request.scope
    if (type(native) is not dict or native.get("plan_sha256") != scope.plan_sha256
            or native.get("study_protocol_id") != scope.study_protocol_id
            or native.get("requested_wall_timeout_s_per_arm") != wall_seconds):
        raise AdmissionError("operator_measurement_scope_changed")
    evidence, content_id = retained(native, reference_checks=references)
    observation = _observation_record(native, logical_protocol, owner=scope.owner,
        parent=scope.evaluated_parent, intent_key=intent_key, intent_hash=intent_hash, plan_hash=scope.plan_sha256)
    ref = RESULT_PREFIX + digest(observation)
    seal = ScopeSeal(scope.applicability_sha256, scope.study_protocol_id,
                     scope.source_manifest_ref, scope.recovery_era)
    qualified = _qualification_record(native, seal=seal, prereg=scope.protocol_precommit,
        wall_s=wall_seconds, plan_hash=scope.plan_sha256, ref=ref,
        evidence=evidence, evidence_hash=content_id)
    if qualified["finding"] != "observed_labelled_exactness_gain":
        return None
    key = QUALIFICATION + digest(qualified)
    binding = digest(["post-measurement-inspection/1",key,ref,scope.evaluated_parent,
                      scope.pointer_epoch,content_id,scope.protocol_precommit])
    output = ExpectedOutcome(scope.owner, scope.evaluated_parent, scope.pointer_epoch,
        scope.recovery_era, scope.source_manifest_ref, scope.custodian_revision,
        local_admission_epoch, scope.study_protocol_id, native["assessment_protocol_id"],
        scope.protocol_precommit, intent_hash, scope.plan_sha256, scope.applicability_sha256,
        binding, content_id, scope.policy_sha256, manifest)
    if not _expected_shape(output):
        raise AdmissionError("operator_measurement_invalid_scope")
    return output


def _bind_native_operator_capture(gate, approval, *, request, manifest, resolve_evaluator):
    """Trusted operator's capture of its own ORIGINAL measurement, no signing.

    Attach before proof, only to the protected controller the operator owns.
    The reader consumes this in-process handle after the original transaction
    commits and independently rechecks the exact stored qualification. This
    is not a durable ledger, an operator installer, or a candidate RPC.
    """
    from .external_outcome_request import reverify_external_request
    from .protected_outcome_inspection import EvaluatorScope, _matching_record
    from .independent_method_outcome_receipt import _authority_shape
    from .standing_method_review import FirstStandingGrant, _HostedQualification
    from .typed_method_inheritance import _live

    if (type(gate) not in (QualifiedMethodAdmission, _HostedQualification)
            or type(request) is not PreparedRequest or type(request.scope) is not EvaluatorScope
            or not _hex(manifest)
            or getattr(gate,"_operator_native_capture",None) is not None
            or not callable(resolve_evaluator)):
        raise AdmissionError("operator_measurement_capture_unbound")
    store=gate._app.store
    with store.transaction():
        pending=gate._approval
        frozen=gate._precommit
        if (pending is None or frozen is None or pending[0] is not approval
                or gate._proof is not None or not reverify_external_request(request,gate,approval,
                    operator_policy_sha256=request.scope.policy_sha256,resolve_external_evaluator=resolve_evaluator)):
            raise AdmissionError("operator_measurement_capture_unbound")
        selection=gate._selection
        founder_seal = type(gate) is _HostedQualification and type(gate._grant) is FirstStandingGrant
        authority=resolve_evaluator(request.scope)
        if (not _authority_shape(authority) or authority.revision!=request.evaluator_revision
                or sha256(authority.public_key).hexdigest()!=request.evaluator_key_sha256):
            raise AdmissionError("operator_measurement_capture_changed")
        position=_live(store)[0]
        source=gate._source_guard(pending[1],pending[2],pending[-1])

    result=None
    completed=False
    detached=False

    def live():
        source()
        if (gate._selection is not selection or gate._precommit is not frozen
                or _live(store)[0] != position or resolve_evaluator(request.scope) != authority):
            raise AdmissionError("operator_measurement_capture_changed")

    def capture(key, native, protocol, refs):
        nonlocal completed,result
        if (detached or completed or not store.db.in_transaction
                or gate._approval is not None or gate._proof is not None):
            raise AdmissionError("operator_measurement_capture_unbound")
        completed=True
        live()
        expected=_expected_observation(request, logical_protocol=protocol,
            intent_key=selection.intent_key,intent_hash=selection.intent_hash,
            local_admission_epoch=position[3],manifest=manifest,wall_seconds=frozen[5],
            native=native,references=refs)
        if expected is not None:
            if _matching_record(store,key,expected,selection.intent_key,frozen[5], founder_seal=founder_seal,
                                research_submission_sha256=selection._research_submission_sha256) is None:
                raise AdmissionError("operator_measurement_capture_binding_changed")
            result=key,expected

    gate._operator_native_capture=capture

    def take():
        nonlocal result,detached
        if not completed or detached or store.db.in_transaction:
            return None
        chosen,result=result,None
        detached=True
        with store.transaction():
            live()
            return (chosen[1] if chosen is not None and _matching_record(
                store,chosen[0],chosen[1],selection.intent_key,frozen[5], founder_seal=founder_seal,
                                research_submission_sha256=selection._research_submission_sha256) is not None else None)

    return take
