"""Read-only inspection of a post-measurement signed outcome by a trusted host."""
from dataclasses import dataclass
import json
from sqlite3 import Error as SQLiteError
import time

from eva.cognition.graph_runtime import _runtime_admitted, _runtime_token
from eva.kernel import canonical, digest
from eva.laboratory.guarded_input import TransactionalInput
from .independent_method_outcome_receipt import ExpectedOutcome, VerifiedReceipt, _authority_shape, verify_external_receipt
from .local_custodian_trust import current_local_custodian
from .method_lifecycle import _hex
from .method_qualification_evidence import KIND as MEASUREMENT_KIND, retained
from .method_assessment_policy import finding
from .method_review_feedback import INTENT_PREFIX
from .prospective_method_admission import RESULT_KIND, RESULT_PREFIX, _measured
from .qualified_method_admission import QUALIFICATION, QualifiedMethodAdmission
from .shadow_admission import AdmissionError

QUALIFICATION_FIELDS = frozenset({
    "kind", "_local_experience", "protocol_precommit", "observation_ref", "evidence_manifest_ref",
    "scope_sha256", "custody_recovery_era", "finding", "measurement", "measurement_sha256",
    "live_adoption_allowed", "at",
})
OBSERVATION_FIELDS = frozenset({
    "kind", "version", "_local_experience", "owner", "evaluated_genome", "intent_key", "intent_hash",
    "plan_hash", "protocol_ref", "comparison_ref", "observations", "teacher_evidence", "adoption_allowed", "at",
})
MEASUREMENT_FIELDS = frozenset({
    "kind", "groups", "wall_timeout_per_arm_s", "assessment_protocol", "study_protocol", "plan_hash",
    "resource_cost_parity_claimed", "teacher_evidence", "promotion_authority",
})

MAX_LOCAL_RECORD_BYTES = 128 * 1024
DENY = (AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError, OverflowError, PermissionError, SQLiteError)


def _stored_content(store, key, prefix, kind):
    if type(key) is not str or not key.startswith(prefix) or not _hex(key[len(prefix):]):
        return None
    raw=store.db.execute("SELECT body FROM operational WHERE id=? AND length(CAST(body AS BLOB))<=?",
                         (key,MAX_LOCAL_RECORD_BYTES)).fetchone()
    row=json.loads(raw[0]) if raw is not None else None
    if (type(row) is dict and row.get("kind")==kind and row.get("_local_experience") is True
            and digest({k:v for k,v in row.items() if k!="at"})==key[len(prefix):]):
        return row
    return None


def _same_nested_outcome(evidence, observed, wall, expected):
    """Round-trip the native durable projection; reject any foreign nested shape."""
    groups=[]
    references=[]
    summary=[]
    for index, group in enumerate(evidence["groups"]):
        if type(group) is not dict or type(group.get("group")) is not int or group["group"]!=index:
            return False
        costs = {}
        for name in ("incumbent","selected"):
            value=group["training_cost"][name]
            if type(value.get("nominated")) is not bool:
                return False
            costs[name]={"status":"nominated" if value["nominated"] else "abstained",
                         "elapsed_wall_s":value["elapsed_wall_s"]}
        original=group["replay"]
        replay={"cases":original["cases"],"target_basis":"reproduced_predeclared_reference_not_labelled_holdout",
                "reference_receipt":original["reference_receipt"],
                "reference_program_sha256":original["reference_program_sha256"],
                "baseline":original["incumbent"],"selected_plan":original["selected"]}
        item={"case_group":index,"holdout_cases":group["holdout_cases"],
              "incumbent":group["incumbent"],"selected":group["selected"],
              "training_cost":costs,"replay_observation":replay}
        if "host_wall_observation" in group:
            timing=group["host_wall_observation"]
            item.update(initial_reference_lab_wall_s=timing["shared_initial_reference_lab"],
                        assessment_host_wall_s=timing["holdout_and_preservation"])
            replay.update(replay_host_wall_s=timing["exact_reference_replay_arms"],
                          shared_reference_host_wall_s=timing["shared_exact_replay_reference"])
        groups.append(item)
        references.append(group["initial_reference_proof"])
        size=item["holdout_cases"]
        summary.append({"holdout_cases":size,"replay_cases":replay["cases"],
                        "incumbent":_measured(item["incumbent"],size),
                        "selected":_measured(item["selected"],size),
                        "selected_replay":_measured(replay["selected_plan"],replay["cases"]),
                        "preservation":item["selected"].get("preservation",{}).get("status")})
    report={"scope":"protected_training_nomination_observation",
            "study_protocol_id":expected.study_protocol_id,"assessment_protocol_id":expected.assessment_protocol_id,
            "plan_sha256":expected.plan_hash,"live_adoption_allowed":False,"aggregate_cpu_rss_matched":False,
            "requested_wall_timeout_s_per_arm":wall,"results":groups}
    roundtrip,digest_after=retained(report,reference_checks=tuple(references))
    return (digest_after==expected.measurement_sha256 and canonical(evidence)==canonical(roundtrip)
            and canonical(observed)==canonical(summary)
            and finding(report,study=expected.study_protocol_id,plan=expected.plan_hash,wall_s=wall)
                =="observed_labelled_exactness_gain")


def _matching_record(store, key, expected, intent_key, wall_s, *, founder_seal=False,
                     research_submission_sha256=None):
    # Origin comes from the protected live selection, never the result row.
    from .ordinary_setback import COMPLETED
    from .research_submission import PREFIX as RESEARCH_PREFIX
    if research_submission_sha256 is None:
        prefix = COMPLETED if founder_seal else INTENT_PREFIX
    elif (founder_seal is False and _hex(research_submission_sha256)
          and type(expected) is ExpectedOutcome and expected.intent_hash==research_submission_sha256):
        prefix = RESEARCH_PREFIX
    else:
        return None
    if (type(founder_seal) is not bool or type(expected) is not ExpectedOutcome
            or type(intent_key) is not str or not intent_key.startswith(prefix)
            or not _hex(intent_key[len(prefix):])):
        return None
    row = _stored_content(store,key,QUALIFICATION,"private_protected_method_qualification")
    if (row is None or row.keys()!=QUALIFICATION_FIELDS or type(row.get("at")) is not str
            or row.get("live_adoption_allowed") is not False
            or row.get("finding") != "observed_labelled_exactness_gain"
            or row.get("protocol_precommit") != expected.protocol_precommit
            or row.get("evidence_manifest_ref") != expected.source_manifest_ref
            or row.get("scope_sha256") != expected.applicability_sha256
            or "custody_recovery_era" not in row or row["custody_recovery_era"] != expected.custody_recovery_era
            or row.get("measurement_sha256") != expected.measurement_sha256):
        return None
    evidence = row.get("measurement")
    if (type(evidence) is not dict or evidence.keys()!=MEASUREMENT_FIELDS
            or evidence.get("kind") != MEASUREMENT_KIND
            or type(evidence.get("groups")) is not list or not 2<=len(evidence["groups"])<=8
            or evidence.get("resource_cost_parity_claimed") is not False
            or digest(evidence) != expected.measurement_sha256
            or evidence.get("promotion_authority") is not False
            or evidence.get("teacher_evidence") is not False
            or evidence.get("assessment_protocol") != expected.assessment_protocol_id
            or evidence.get("study_protocol") != expected.study_protocol_id
            or evidence.get("plan_hash") != expected.plan_hash):
        return None
    observed = _stored_content(store,row.get("observation_ref"),RESULT_PREFIX,RESULT_KIND)
    if (observed is None or observed.keys()!=OBSERVATION_FIELDS or type(observed.get("at")) is not str
            or type(observed.get("version")) is not int or observed["version"] != 1
            or observed.get("intent_key") != intent_key or not _hex(observed.get("protocol_ref"))
            or type(observed.get("observations")) is not list
            or len(observed["observations"]) != len(evidence["groups"])
            or observed.get("teacher_evidence") is not False
            or observed.get("adoption_allowed") is not False
            or observed.get("comparison_ref") != expected.assessment_protocol_id
            or observed.get("owner") != expected.owner
            or observed.get("evaluated_genome") != expected.evaluated_parent
            or observed.get("intent_hash") != expected.intent_hash
            or observed.get("plan_hash") != expected.plan_hash):
        return None
    if not _same_nested_outcome(evidence,observed["observations"],wall_s,expected):
        return None
    # Local row identities plus the measurement and precommit are necessary
    # cross-checks, never authorization. Trusted evaluator must independently
    # precompute this binding from candidate, scope and protected evidence.
    binding = digest(["post-measurement-inspection/1",key,row["observation_ref"],
                      expected.evaluated_parent,expected.parent_pointer_epoch,
                      expected.measurement_sha256,expected.protocol_precommit])
    return binding if binding == expected.frozen_measurement_binding_sha256 else None


def _hosted_marker(gate, hosted_type, prefix):
    if type(gate) is not hosted_type:
        return None
    claim, review = gate._claim, gate._grant.review_hash
    if (type(claim) is not str or not claim.startswith(prefix) or not _hex(claim[len(prefix):])
            or not _hex(review)):
        raise AdmissionError("protected_outcome_inspection_hosted_marker_invalid")
    raw=gate._app.store.db.execute("SELECT body FROM operational WHERE id=? AND length(CAST(body AS BLOB))<=?",
                                   (claim,MAX_LOCAL_RECORD_BYTES)).fetchone()
    marker=json.loads(raw[0]) if raw is not None else None
    # Current standing v2 emitter deliberately has no version field. Requiring
    # the exact emitted keys rejects foreign or future marker formats.
    if (type(marker) is not dict or marker.keys()!={"kind","_local_experience","review","status"}
            or marker["kind"]!="standing_method_experiment" or marker["_local_experience"] is not True
            or marker["review"]!=review or marker["status"]!="started"):
        raise AdmissionError("protected_outcome_inspection_hosted_marker_invalid")
    return claim,review


@dataclass(frozen=True)
class EvaluatorScope:
    """Trusted external lookup key, fixed before opening source labels."""
    owner: str
    evaluated_parent: str
    pointer_epoch: int
    recovery_era: str | None
    custodian_revision: str
    study_protocol_id: str
    protocol_precommit: str
    policy_sha256: str
    plan_sha256: str
    applicability_sha256: str
    source_manifest_ref: str


@dataclass(frozen=True)
class _InspectedOutcome:
    """Private paired evidence, not a permit, persistent locator or wire format."""
    expected: ExpectedOutcome
    receipt: VerifiedReceipt
    qualification_key: str


def capture_inspection(gate, approval, *, evaluator_policy_sha256=None,
                       expected_from_independent_evidence=None, current_evaluator=None,
                       _with_evidence=False):
    """Capture the still-pending approval, before reference or candidate assay.

    current_evaluator(scope) must resolve an independently authorized
    evaluator for this exact immutable cohort and policy, not a global key
    or an authority taken from a receipt.

    No raw result/receipt can supply expected facts. External protected host
    callbacks are required, synchronous, transaction-bound and read-only.
    These are not configurable by model, settings or past local observations.
    """
    from .standing_method_review import CLAIM_PREFIX, FirstStandingGrant, _HostedQualification
    if (not callable(expected_from_independent_evidence) or not callable(current_evaluator)
            or type(gate) not in (QualifiedMethodAdmission,_HostedQualification)
            or not _hex(evaluator_policy_sha256)):
        return None
    try:
        app=gate._app
        store=app.store
        with store.transaction():
            exact=gate._approval
            if exact is None or approval is not exact[0] or gate._proof is not None:
                return None
            _,revision,view,_,_,protocol,witnesses,scope=exact
            frozen=gate._precommit
            if frozen is None or frozen[0] is not approval:
                return None
            runtime=_runtime_token(app)
            if runtime != gate._runtime or not _runtime_admitted(app,runtime):
                return None
            source=gate._source_guard(revision,view,scope)
            if type(source) is not TransactionalInput:
                return None
            hosted=_hosted_marker(gate,_HostedQualification,CLAIM_PREFIX)
            founder_seal = hosted is not None and type(gate._grant) is FirstStandingGrant
            source()
            study=frozen[6]
            seal,prereg=gate._verify_precommit(study,witnesses,scope,wall_s=frozen[5])
            if study.protocol_id != protocol:
                return None
            selection=gate._selection
            plan=json.loads(canonical(selection.materialize(store)))
            stamp=digest(plan)
            owner,head=store.identity()["id"],store.genome()["genome_id"]
            epoch=store.genome_pointer_epoch(owner,head)
            source_custodian=current_local_custodian(store)
            if epoch is None or source_custodian is None:
                return None
            evaluator_scope=EvaluatorScope(owner,head,epoch,seal.recovery_era,source_custodian.revision,
                                            protocol,prereg,evaluator_policy_sha256,stamp,
                                            seal.applicability_sha256,seal.evidence_manifest_ref)
            preauthorized=current_evaluator(evaluator_scope)
            if (not _authority_shape(preauthorized)
                    or preauthorized.public_key==source_custodian.key
                    or preauthorized.revision==source_custodian.revision):
                return None
            # No external reader may replace the pending approval in capture.
            source()
            if (gate._approval is not exact or gate._proof is not None or gate._precommit is not frozen
                    or not _runtime_admitted(app,runtime) or current_evaluator(evaluator_scope)!=preauthorized
                    or current_local_custodian(store)!=source_custodian):
                return None
    except DENY:
        return None

    denied=False
    def live():
        if (not _runtime_admitted(app,runtime) or gate._precommit is not frozen
                or gate._selection is not selection):
            raise AdmissionError("protected_outcome_inspection_scope_revoked")
        if _hosted_marker(gate,_HostedQualification,CLAIM_PREFIX)!=hosted:
            raise AdmissionError("protected_outcome_inspection_hosted_marker_changed")
        if current_evaluator(evaluator_scope)!=preauthorized or current_local_custodian(store)!=source_custodian:
            raise AdmissionError("protected_outcome_external_authority_changed")
        source()
        current=gate._verify_precommit(study,witnesses,scope,wall_s=frozen[5])
        if current != (seal,prereg) or digest(selection.materialize(store))!=stamp:
            raise AdmissionError("protected_outcome_inspection_scope_revoked")

    def inspect(qualification_key, signed_bytes, signature):
        nonlocal denied
        if denied:
            return None
        try:
            with store.transaction():
                live()
                # Require both original approval and reference proof consumed.
                # Consumption and local rows alone are still no authority.
                if gate._approval is not None or gate._proof is not None:
                    return None
                expected=expected_from_independent_evidence()
                if (type(expected) is not ExpectedOutcome or expected.plan_hash != stamp
                        or expected.intent_hash != selection.intent_hash
                        or expected.study_protocol_id != protocol
                        or expected.protocol_precommit != prereg
                        or expected.evaluator_policy_sha256 != evaluator_policy_sha256
                        or expected.applicability_sha256 != seal.applicability_sha256
                        or expected.source_manifest_ref != seal.evidence_manifest_ref
                        or _matching_record(store,qualification_key,expected,selection.intent_key,frozen[5], founder_seal=founder_seal,
                                          research_submission_sha256=selection._research_submission_sha256) is None):
                    return None
                refused=False

                def pinned():
                    nonlocal refused
                    if current_evaluator(evaluator_scope)!=preauthorized:
                        refused=True
                    return None if refused else preauthorized

                checked=verify_external_receipt(store,signed_bytes,signature,expected=expected,
                                                selected_plan=plan,current_evaluator=pinned)
                # Check after signature and potentially re-entrant host
                # reads, with the ORIGIN Store still in its transaction.
                live()
                if refused:
                    raise AdmissionError("protected_outcome_external_authority_changed")
                if checked is None or _matching_record(store,qualification_key,expected,selection.intent_key,frozen[5], founder_seal=founder_seal,
                                          research_submission_sha256=selection._research_submission_sha256) is None:
                    return None
                if expected_from_independent_evidence()!=expected:
                    raise AdmissionError("protected_outcome_external_evidence_changed")
                if pinned() is None:
                    raise AdmissionError("protected_outcome_external_authority_changed")
                live()
                if _matching_record(store,qualification_key,expected,selection.intent_key,frozen[5], founder_seal=founder_seal,
                                          research_submission_sha256=selection._research_submission_sha256) is None:
                    raise AdmissionError("protected_outcome_measurement_changed")
                if time.time() >= checked.expires_at:
                    return None
                if _with_evidence is True:
                    return _InspectedOutcome(expected, checked, qualification_key)
                return checked
        except DENY:
            denied=True
            return None
    return inspect
