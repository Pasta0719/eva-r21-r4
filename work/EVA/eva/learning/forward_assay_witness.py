"""Opt-in detached witness for one protected native assay; never issues receipts."""
import asyncio
from dataclasses import asdict, dataclass
from hashlib import sha256

from eva.cognition.graph_runtime import _runtime_admitted
from eva.kernel import canonical, digest
from .external_outcome_request import (
    PreparedRequest, bind_one_shot_inspection, bind_scoped_research_inspection,
    reverify_external_request, scoped_research_manifest,
)
from .local_custodian_trust import current_local_custodian
from .protected_outcome_inspection import EvaluatorScope, _InspectedOutcome, _hosted_marker
from .independent_method_outcome_receipt import MAX_RECEIPT_BYTES, _authority_shape
from .method_lifecycle import _bounded_int, _hex
from .method_assessment_policy import finding
from .method_qualification_evidence import retained
from .qualified_method_admission import QUALIFICATION, QualifiedMethodAdmission
from .shadow_admission import AdmissionError, _cohort_transaction, _selected_metadata

MAX_EVENTS = 8 * (5 + 2 * 24)


@dataclass(frozen=True)
class _ScopedResearchOrigin:
    """Protected host inputs, not authorization from the submitted wire."""
    wire: str
    pinned_submission_sha256: str
    independent_comparison_sha256: str


@dataclass(frozen=True)
class _OutcomeIntake:
    """Protected host opt-in: retrieve external bytes, never sign or install."""
    comparison_manifest_sha256: str
    commitment_signature: bytes
    expected_from_independent_evidence: object
    receive: object
    timeout_seconds: int
    complete_nonadoption: object | None = None
    research_origin: _ScopedResearchOrigin | None = None


@dataclass(frozen=True)
class _HostedAdoption:
    """Explicit protected-host install option; never decoded from data.

    Provision only from the protected host. Authorizes the same-request
    local CAS path, never any later use or a cold-start trust source.
    """
    request: PreparedRequest


_HOSTED_ADOPTION_COMPLETE = object()
_LOCAL_INSTALL_LOCATOR = "private-standing-method-install:"


@dataclass(frozen=True)
class ForwardAssayContext:
    """Trusted host provisioning only; grants no adoption or execution rights."""
    request: PreparedRequest
    nonce: str
    resolve_external_evaluator: object
    claim_nonce: object
    current_nonce: object
    outcome_intake: _OutcomeIntake | None = None
    hosted_adoption: _HostedAdoption | None = None
    operator_cohort: object | None = None
    operator_capture_sink: object | None = None


def _receipt_frame(wire):
    """Validate the receiver contract before entering the Store transaction."""
    if (type(wire) is not tuple or len(wire)!=2
            or type(wire[0]) is not bytes or not 1<=len(wire[0])<=MAX_RECEIPT_BYTES
            or type(wire[1]) is not bytes or len(wire[1])!=64):
        raise AdmissionError("forward_assay_receipt_unavailable")
    return wire


class _ForwardAssay:
    def __init__(self, request, nonce, authorization, source_authority):
        self.request, self.nonce = request, nonce
        self.authorization, self.authority = authorization, source_authority
        self.events = []
        self.closed = False

    def check(self):
        if self.closed:
            raise AdmissionError("forward_assay_closed")
        try:
            if self.authority(self.request.scope,self.nonce) != self.authorization:
                raise AdmissionError("forward_assay_revoked")
        except Exception:
            self.closed=True
            raise

    def add(self, row):
        self.check()
        if len(self.events)>=MAX_EVENTS:
            self.closed=True
            raise AdmissionError("forward_assay_event_limit")
        self.events.append(row)

    def reference(self, index, receipt, sealed, record):
        # Caller only invokes here with the actual isolated record and matching
        # Store-sealed experiment hash, before leaving ephemeral lab custody.
        if (not _bounded_int(index,0,7) or sealed.get("experiment_hash")!=digest(record)
                or record.get("repeatable") is not True or record.get("all_examples_matched") is not True):
            raise AdmissionError("forward_assay_reference_unbound")
        self.add({"group":index,"role":"initial_reference",
                  "receipt":digest([receipt,sealed]),
                  "verified_record_commitment":digest([self.nonce,receipt,sealed["experiment_hash"]])})

    def phase(self, group, phase):
        if not _bounded_int(group,0,7) or phase not in ("incumbent","selected","replay_incumbent","replay_selected"):
            raise AdmissionError("forward_assay_ordinal")
        def check(ordinal, receipt, seal, record, exact):
            if (seal.get("experiment_hash")!=digest(record)
                    or record.get("repeatable") is not True
                    or not _bounded_int(exact,0,len(record["outputs"]))):
                raise AdmissionError("forward_assay_unbound_measurement")
            self.add({"group":group,"role":phase,"subcheck":ordinal,
                "receipt":digest([receipt,seal]),
                "verified_record_commitment":digest([self.nonce,receipt,seal["experiment_hash"]]),
                "exact":exact,"cases":len(record["outputs"]),"dsl_steps":record["steps"]})
        return check

    def replay_reference(self, group, proof, case_count):
        if not _bounded_int(group,0,7) or not _hex(proof) or not _bounded_int(case_count,1,4):
            raise AdmissionError("forward_assay_replay_unbound")
        self.add({"group":group,"role":"replay_reference","receipt":proof,"cases":case_count})

    def _checked_qualification_key(self, gate, outcome):
        """Check the exact recorded qualification; do not close or authorize it."""
        self.check()
        native=outcome["report"]
        if (native["study_protocol_id"]!=self.request.scope.study_protocol_id
                or native["plan_sha256"]!=self.request.scope.plan_sha256
                or outcome.get("live_adoption_allowed") is not False):
            raise AdmissionError("forward_assay_report_changed")
        reference_receipts=[]
        for i,row in enumerate(native["results"]):
            entries=[entry for entry in self.events if entry["group"]==i]
            if (sum(e["role"]=="initial_reference" for e in entries)!=1
                    or sum(e["role"]=="replay_reference" for e in entries)!=1):
                raise AdmissionError("forward_assay_missing_reference")
            reference_receipts.append(next(e["receipt"] for e in entries if e["role"]=="initial_reference"))
            roles={"incumbent":row["incumbent"],"selected":row["selected"],
                   "replay_incumbent":row["replay_observation"]["baseline"],
                   "replay_selected":row["replay_observation"]["selected_plan"]}
            for role, observed in roles.items():
                if observed["status"]=="reproduced" and not any(
                        e["role"]==role and e.get("subcheck")==-1
                        and (e["receipt"],e["exact"])==(observed["comparison_receipt"],observed["exact_matches"])
                        for e in entries):
                    raise AdmissionError("forward_assay_missing_native_match")
        # Recompute the actual private qualification projection using the
        # receipts witnessed before scratch closed; refuse if final durable
        # linked facts disagree. No reopen of training/holdout/replay sources.
        evidence,evidence_hash=retained(native,reference_checks=tuple(reference_receipts))
        _,_,_,seal,prereg,wall,*_=gate._precommit
        qualification={"_local_experience":True,"kind":"private_protected_method_qualification",
            "protocol_precommit":prereg,"observation_ref":outcome["local_observation_ref"],
            "evidence_manifest_ref":seal.evidence_manifest_ref,"scope_sha256":seal.applicability_sha256,
            "custody_recovery_era":seal.recovery_era,"finding":finding(native,study=seal.study_protocol_id,
               plan=self.request.scope.plan_sha256,wall_s=wall),
            "measurement":evidence,"measurement_sha256":evidence_hash,"live_adoption_allowed":False}
        qualification_key=QUALIFICATION+digest(qualification)
        stored=gate._app.store.get("operational",qualification_key,{})
        if canonical({k:v for k,v in stored.items() if k!="at"})!=canonical(qualification):
            raise AdmissionError("forward_assay_qualification_binding_changed")
        return qualification_key

    def finish(self, gate, outcome):
        self._checked_qualification_key(gate, outcome)
        # Per-role counts and deterministic commitments stay in the protected
        # evaluator. Even a one-case exact count can expose a held-out label.
        # The return is independent of the rejection/admission finding.
        self.closed=True
        return {"status":"completed_no_adoption","signing_authority":False,"adoption_allowed":False}


async def run_forward_assay(gate, approval, *, request, nonce, resolve_external_evaluator,
                            claim_nonce, current_nonce, outcome_intake=None, hosted_adoption=None):
    """External host opts in to one live assay; atomic independent nonce claim required.

    Callbacks remain trusted and operator-side. claim_nonce(request, nonce)
    must consume a precommitted external claim exactly once even on cancel or
    failure. current_nonce(scope, nonce) must return the identical protected
    claim while current. No internal nonce mint, default claim or label reopen.
    Returns only untargeted completion status, never a result transcript.
    """
    from .standing_method_review import CLAIM_PREFIX, FirstStandingGrant, ResearchStandingGrant, _HostedQualification

    if (type(gate) not in (QualifiedMethodAdmission, _HostedQualification) or type(request) is not PreparedRequest
            or type(request.scope) is not EvaluatorScope or not _hex(nonce)
            or not callable(claim_nonce) or not callable(current_nonce) or not callable(resolve_external_evaluator)
            or getattr(gate,"_forward_assay",None) is not None):
        raise AdmissionError("forward_assay_opt_in_required")
    if outcome_intake is not None and (
            type(outcome_intake) is not _OutcomeIntake
            or not callable(outcome_intake.receive)
            or (outcome_intake.complete_nonadoption is not None
                and not callable(outcome_intake.complete_nonadoption))
            or not _bounded_int(outcome_intake.timeout_seconds,1,60)):
        raise AdmissionError("forward_assay_invalid_outcome_intake")
    if hosted_adoption is not None and (
            type(gate) is not _HostedQualification
            or type(hosted_adoption) is not _HostedAdoption
            or hosted_adoption.request is not request
            or outcome_intake is None):
        raise AdmissionError("forward_assay_adoption_unbound")
    inspect=None
    with gate._app.store.transaction():
        active=gate._approval
        precommit=gate._precommit
        if active is None or precommit is None or active[0] is not approval or precommit[0] is not approval:
            raise AdmissionError("forward_assay_precommit_missing")
        _,revision,view,_,_,protocol,witnesses,scope=active
        study=precommit[6]
        hosted=_hosted_marker(gate,_HostedQualification,CLAIM_PREFIX)
        app=gate._app
        token=gate._runtime

        def live_host():
            if (not _runtime_admitted(app,token)
                    or _hosted_marker(gate,_HostedQualification,CLAIM_PREFIX)!=hosted
                    or gate._live()!=view):
                raise AdmissionError("forward_assay_host_changed")

        def current_scope():
            with _cohort_transaction(gate._app):
                return scope_in_snapshot()

        def scope_in_snapshot():
            live_host()
            gate._consent(revision)
            if (gate._live()!=view or gate._precommit is not precommit or study.protocol_id!=protocol
                    or any(_selected_metadata(gate._app,source)[1]!=approved for source,approved in scope)):
                raise AdmissionError("forward_assay_scope_changed")
            seal,prereg=gate._verify_precommit(study,witnesses,scope,wall_s=precommit[5])
            store=gate._app.store
            owner,head=store.identity()["id"],store.genome()["genome_id"]
            custodian=current_local_custodian(store)
            exact=EvaluatorScope(owner,head,store.genome_pointer_epoch(owner,head),seal.recovery_era,
                       custodian.revision if custodian else "",protocol,prereg,request.scope.policy_sha256,
                       gate._selection.plan_hash,seal.applicability_sha256,seal.evidence_manifest_ref)
            if exact!=request.scope or not _hex(exact.policy_sha256):
                raise AdmissionError("forward_assay_request_changed")
            evaluator=resolve_external_evaluator(exact)
            if (not custodian or not _authority_shape(evaluator)
                    or evaluator.revision!=request.evaluator_revision or evaluator.revision==custodian.revision
                    or evaluator.public_key==custodian.key
                    or sha256(evaluator.public_key).hexdigest()!=request.evaluator_key_sha256
                    or digest(["external-typed-outcome-request/1",asdict(exact),
                               request.evaluator_key_sha256,request.evaluator_revision])!=request.request_sha256):
                raise AdmissionError("forward_assay_evaluator_scope")
            return exact

        # Reuse the protected inspector's pending-window authorization
        # checks, but keep the inspector and all disposition authority private.
        def pending_request():
            if not reverify_external_request(request,gate,approval,
                    operator_policy_sha256=request.scope.policy_sha256,
                    resolve_external_evaluator=resolve_external_evaluator):
                raise AdmissionError("forward_assay_pending_request_unbound")

        current_scope()
        pending_request()
        proposal_pin=gate._selection._research_submission_sha256
        if proposal_pin is not None and (
                outcome_intake is None or type(outcome_intake.research_origin) is not _ScopedResearchOrigin
                or outcome_intake.research_origin.pinned_submission_sha256!=proposal_pin):
            raise AdmissionError("forward_assay_research_scope_required")
        if proposal_pin is not None and not callable(outcome_intake.complete_nonadoption):
            raise AdmissionError("forward_assay_research_nonadoption_custody_required")
        if outcome_intake is not None:
            origin=outcome_intake.research_origin
            if origin is None:
                inspect=bind_one_shot_inspection(request,gate,approval,
                    resolve_external_evaluator=resolve_external_evaluator,
                    expected_from_independent_evidence=outcome_intake.expected_from_independent_evidence,
                    comparison_manifest_sha256=outcome_intake.comparison_manifest_sha256,
                    commitment_signature=outcome_intake.commitment_signature, _with_evidence=True)
            else:
                if (type(origin) is not _ScopedResearchOrigin or not _hex(origin.pinned_submission_sha256)
                        or not _hex(origin.independent_comparison_sha256)
                        or scoped_research_manifest(request,
                            pinned_submission_sha256=origin.pinned_submission_sha256,
                            comparison_manifest_sha256=origin.independent_comparison_sha256)
                        != outcome_intake.comparison_manifest_sha256):
                    raise AdmissionError("forward_assay_research_commitment_changed")
                inspect=bind_scoped_research_inspection(origin.wire,request,gate,approval,
                    pinned_submission_sha256=origin.pinned_submission_sha256,
                    comparison_manifest_sha256=origin.independent_comparison_sha256,
                    resolve_external_evaluator=resolve_external_evaluator,
                    expected_from_independent_evidence=outcome_intake.expected_from_independent_evidence,
                    commitment_signature=outcome_intake.commitment_signature, _with_evidence=True)
            if inspect is None:
                raise AdmissionError("forward_assay_outcome_intake_unbound")
        claimed=claim_nonce(request,nonce)
        if claimed is None or gate._approval is not active:
            raise AdmissionError("forward_assay_claim_refused")
        current_scope()
        pending_request()

        def current(scope,challenge):
            with app.store.transaction():
                live_host()
                evaluator=resolve_external_evaluator(scope)
                if (not _authority_shape(evaluator) or evaluator.revision!=request.evaluator_revision
                        or sha256(evaluator.public_key).hexdigest()!=request.evaluator_key_sha256):
                    return None
                live=current_nonce(scope,challenge)
                live_host()
                return live

        witness=_ForwardAssay(request,nonce,claimed,current)
        witness.check()
    gate._forward_assay=witness
    try:
        proof=await gate.prove(approval)
        outcome=await gate.run_frozen(proof)
        def check_live_finish():
            # The native final write already rechecked original source bytes.
            # Recheck original claim, metadata and permission after any wait.
            current_scope()
            base=gate._precommit
            witness.check()
            if base is None or base[0] is not approval:
                raise AdmissionError("forward_assay_precommit_changed")
            gate._verify_precommit(base[6],base[7],base[8],wall_s=base[5])

        with app.store.transaction():
            check_live_finish()
            if inspect is None:
                return witness.finish(gate,outcome)
            qualification=witness._checked_qualification_key(gate,outcome)
            # Only authenticated protected paths can retire a measured
            # nonadoption. A transport or incomplete measurement must not
            # masquerade as an independent negative result.
            standing = type(gate) is _HostedQualification and type(gate._grant) in {
                FirstStandingGrant,ResearchStandingGrant}
            if standing or proposal_pin is not None:
                recorded=app.store.get("operational",qualification,{})
                if recorded["finding"]!="observed_labelled_exactness_gain":
                    if recorded["finding"] not in {
                            "measured_selected_inexact", "observed_accuracy_tie",
                            "observed_reference_only_gain"}:
                        raise AdmissionError("forward_assay_comparison_not_qualified_for_recall")
                    complete=outcome_intake.complete_nonadoption
                    result=witness.finish(gate,outcome)
                    decision=(gate._grant.review_hash if standing else
                              digest(["eva-protected-ordinary-research-nonadoption/1",
                                      proposal_pin,request.request_sha256,
                                      outcome_intake.comparison_manifest_sha256,nonce]))
                    if complete is not None and complete(request,nonce,qualification,
                            outcome["local_observation_ref"],decision) is not True:
                        raise AdmissionError("forward_assay_nonadoption_not_retained")
                    # Keep reference-only gain, ties and misses indistinguishable.
                    if standing:
                        gate._measured_no_adoption=True
                    return result

        # Never ask the receiver to sign given a local report, score, or key.
        # No receipt/qualification details pass back into the query or outward.
        if app.store.db.in_transaction:
            raise AdmissionError("forward_assay_receipt_inside_transaction")
        try:
            wire=await asyncio.wait_for(outcome_intake.receive(request,nonce),
                                        timeout=outcome_intake.timeout_seconds)
        except (TimeoutError,OSError) as exc:
            raise AdmissionError("forward_assay_receipt_unavailable") from exc
        wire=_receipt_frame(wire)
        with app.store.transaction():
            check_live_finish()
            if witness._checked_qualification_key(gate,outcome)!=qualification:
                raise AdmissionError("forward_assay_qualification_binding_changed")
            verified=inspect(qualification,*wire)
            if type(verified) is not _InspectedOutcome or verified.qualification_key!=qualification:
                raise AdmissionError("forward_assay_receipt_refused")
            check_live_finish()
            if hosted_adoption is None:
                return witness.finish(gate,outcome)
            from .protected_adoption_delivery import _deliver_live_local_install

            def pending_qualification():
                check_live_finish()
                return witness._checked_qualification_key(gate,outcome)

            # Still require current independent lease without the
            # old-parent/started-claim constraint after the child CAS.
            def current_lease():
                return (_runtime_admitted(app,token)
                        and current_nonce(request.scope,nonce)==claimed
                        and _runtime_admitted(app,token))

            store=app.store
            claim,review=hosted
            locator=_LOCAL_INSTALL_LOCATOR+claim[len(CLAIM_PREFIX):]

            def persist(origin, link):
                marker=origin.get("operational",claim,{})
                if (origin is not store or marker.get("status")!="started" or marker.get("review")!=review
                        or origin.get("operational",locator) is not None):
                    return False
                with origin.local_experience():
                    origin.put("operational",locator,{"_local_experience":True,
                        "child":link.installed_child,"parent":link.evaluated_parent,
                        "proof_ref":link.seal.proof_ref})
                    origin.put("operational",claim,{**marker,"status":"adopted"})
                return True

            _deliver_live_local_install(store,request=request,inspected=verified,
                selection=gate._selection,wire=wire,check_live_qualification=pending_qualification,
                current_lease=current_lease,record_local=persist,
                current_evaluator=lambda:resolve_external_evaluator(request.scope))
            return _HOSTED_ADOPTION_COMPLETE
    finally:
        witness.closed=True
        witness.events.clear()
        del gate._forward_assay
