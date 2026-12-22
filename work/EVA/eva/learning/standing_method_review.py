"""Protected local host interface for one-shot evaluation of a rejected method.

Only an embedding host may supply immutable grants. No model, settings, GUI or
data path provisions them here. Adoption requires a separate protected host opt-in.
"""
from dataclasses import asdict, dataclass
import asyncio
import json
import math
import time

from eva.kernel import canonical, digest, now
from eva.cognition import graph_runtime
from . import composition_worker as backend
from eva.memory import METHOD_CUSTODY_RECOVERY_ERA
from .independent_source_custody import Attestation
from .forward_assay_witness import ForwardAssayContext, _HOSTED_ADOPTION_COMPLETE, run_forward_assay
from .local_custodian_trust import current_local_custodian, trusted_local_verifier
from .method_lifecycle import _hex
from .prospective_method_review import REVIEW_PREFIX
from .qualified_method_admission import QualifiedMethodAdmission
from .shadow_admission import AdmissionError, SelectedPlan, Source, _bind_operator_cohort

WORKER = "qualified_method_reconsideration"
CLAIM_PREFIX = "private-standing-method-experiment:"
MAX_GRANTS = 16


def measured_nonadoptions(store, limit, *, review=None):
    """Read only the coarse local terminal recall, never the evaluation data."""
    filters={"kind":"standing_method_experiment","recall":"measured_no_adoption/1",
             "status":"evaluated_without_adoption"}
    if review is not None:
        filters["review"]=review
    return [(key,row) for key,row in store.rows("operational",limit,**filters)
            if key.startswith(CLAIM_PREFIX) and _hex(key[len(CLAIM_PREFIX):])
            and _hex(row.get("review")) and row.get("_local_experience") is True
            and type(row.get("at")) is str]


@dataclass(frozen=True)
class StandingGrant:
    review_key: str
    review_hash: str
    intent_key: str
    plan_hash: str
    expires_at: float
    statement_json: str
    signature: bytes
    groups_json: str
    methods: tuple[str, ...]
    # This is deliberately excluded from the persisted review/grant data:
    # a protected embedding host supplies it separately, never model/GUI.
    forward_assay: ForwardAssayContext | None = None

    @classmethod
    def freeze(cls, review_key, review, intent_key, plan_hash, expires_at,
               groups, methods, attestation):
        # Assert supported types before serializing a detached, immutable copy.
        if (not isinstance(review, dict) or not isinstance(attestation, Attestation)
                or type(attestation.signature) is not bytes or len(attestation.signature) != 64
                or not isinstance(groups, (tuple,list)) or not 2 <= len(groups) <= 8):
            raise AdmissionError("standing_invalid_grant")
        values = []
        for group in groups:
            if type(group) is not SelectedPlan or any(
                type(getattr(group, role)) is not Source for role in ("training","holdout","replay")):
                raise AdmissionError("standing_invalid_grant")
            values.append({"sources": [[s.observation, s.sha256] for s in
                                       (group.training, group.holdout, group.replay)],
                           "reference": group.reference})
        return cls(review_key,digest(review),intent_key,plan_hash,expires_at,
                   canonical(attestation.statement),attestation.signature,canonical(values),tuple(methods))

    def materialize(self):
        rows = json.loads(self.groups_json)
        return [SelectedPlan(*(Source(*s) for s in row["sources"]), row["reference"]) for row in rows]


@dataclass(frozen=True)
class FirstStandingGrant(StandingGrant):
    """Separate internal v2 adapter; never accepted as a legacy review."""
    outer_json: str = ""
    outer_signature: bytes = b""
    cohort_sha256: str = ""
    public_catalog_json: str = ""
    public_training_json: str = ""
    public_inputs: tuple = ()
    # Only the protected host can inject predecessor coordinates and the
    # exact partition predicate. Neither is decoded from grant JSON here.
    predecessor: tuple | None = None
    trial_partition: object | None = None


RESEARCH_STANDING = "eva-preview-scoped-research-standing/1"


def research_standing_claim(owner, attestation):
    """Structural claim key only; check evaluator authority separately."""
    if (type(attestation) is not Attestation or type(attestation.statement) is not dict
            or type(owner) is not str or not owner or attestation.statement.get("owner")!=owner
            or not _hex(attestation.statement.get("sources_sha256"))):
        raise AdmissionError("standing_research_claim_shape")
    return CLAIM_PREFIX+digest([owner,attestation.statement["sources_sha256"]])


@dataclass(frozen=True)
class ResearchStandingGrant(StandingGrant):
    """Only a protected embedding host may construct this detached grant."""
    raw_submission: str = ""
    pinned_submission_sha256: str = ""
    outer_json: str = ""
    outer_signature: bytes = b""
    cohort_sha256: str = ""

    @classmethod
    def freeze(cls, submission_key, raw_submission, pinned_submission_sha256, expires_at,
               groups, methods, attestation, *, forward_assay, outer_json, outer_signature,
               cohort_sha256):
        from .research_submission import decode
        row=decode(raw_submission)
        if (type(outer_json) is not str or len(outer_json)>4096
                or type(outer_signature) is not bytes or len(outer_signature)!=64):
            raise AdmissionError("standing_research_outer_shape")
        outer=json.loads(outer_json)
        base=StandingGrant.freeze("",outer,submission_key,digest(row["plan"]),expires_at,
                                  groups,methods,attestation)
        return cls(base.review_key,base.review_hash,base.intent_key,base.plan_hash,base.expires_at,
                   base.statement_json,base.signature,base.groups_json,base.methods,forward_assay,
                   raw_submission,pinned_submission_sha256,outer_json,outer_signature,cohort_sha256)


def _research_authorized(store, grant):
    from hashlib import sha256
    from .external_outcome_request import PreparedRequest, scoped_research_manifest
    from .forward_assay_witness import _HostedAdoption, _OutcomeIntake, _ScopedResearchOrigin
    from .independent_method_outcome_receipt import _authority_shape
    from .method_selection_binding import bind_research
    from .protected_outcome_inspection import EvaluatorScope
    from .research_submission import coordinates, read_pending
    from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    forward=grant.forward_assay
    if (not store.db.in_transaction or grant.review_key!="" or not _hex(grant.cohort_sha256)
            or not _hex(grant.pinned_submission_sha256) or not _hex(grant.plan_hash)
            or type(grant.expires_at) is not int or grant.expires_at<=time.time()
            or type(grant.methods) is not tuple or not 1<=len(grant.methods)<=16
            or len(set(grant.methods))!=len(grant.methods) or not all(_hex(x) for x in grant.methods)
            or any(type(x) is not str or not 1<=len(x)<=size for x,size in (
                (grant.outer_json,4096),(grant.groups_json,65536),(grant.statement_json,8192)))
            or len(grant.groups_json.encode())>65536
            or any(type(x) is not bytes or len(x)!=64 for x in (grant.signature,grant.outer_signature))
            or type(forward) is not ForwardAssayContext or not _hex(forward.nonce)
            or not all(callable(x) for x in (forward.resolve_external_evaluator,forward.claim_nonce,
                       forward.current_nonce,forward.operator_capture_sink))
            or type(forward.request) is not PreparedRequest or type(forward.request.scope) is not EvaluatorScope
            or type(forward.hosted_adoption) is not _HostedAdoption
            or forward.hosted_adoption.request is not forward.request
            or type(forward.outcome_intake) is not _OutcomeIntake):
        raise AdmissionError("standing_research_grant_shape")
    request=forward.request
    scope=request.scope
    if request.request_sha256!=digest(["external-typed-outcome-request/1",asdict(scope),
                                       request.evaluator_key_sha256,request.evaluator_revision]):
        raise AdmissionError("standing_research_request_changed")
    intake=forward.outcome_intake
    origin=intake.research_origin
    if (type(origin) is not _ScopedResearchOrigin or origin.wire!=grant.raw_submission
            or origin.pinned_submission_sha256!=grant.pinned_submission_sha256
            or not _hex(origin.independent_comparison_sha256)
            or not callable(intake.complete_nonadoption) or not callable(intake.expected_from_independent_evidence)
            or not callable(intake.receive) or type(intake.timeout_seconds) is not int
            or not 1<=intake.timeout_seconds<=60
            or type(intake.commitment_signature) is not bytes or len(intake.commitment_signature)!=64):
        raise AdmissionError("standing_research_forward_shape")
    outer=json.loads(grant.outer_json)
    expected={"format":RESEARCH_STANDING,"request_sha256":request.request_sha256,"nonce":forward.nonce,
              "submission_key":grant.intent_key,"submission_sha256":grant.pinned_submission_sha256,
              "base_comparison_sha256":origin.independent_comparison_sha256,
              "cohort_sha256":grant.cohort_sha256,"expires_at":grant.expires_at}
    statement=json.loads(grant.statement_json)
    groups=json.loads(grant.groups_json)
    comparison=scoped_research_manifest(request,pinned_submission_sha256=grant.pinned_submission_sha256,
                                       comparison_manifest_sha256=origin.independent_comparison_sha256)
    if (canonical(outer)!=grant.outer_json or outer!=expected or digest(outer)!=grant.review_hash
            or intake.comparison_manifest_sha256!=comparison
            or type(statement) is not dict or canonical(statement)!=grant.statement_json
            or type(groups) is not list or not 2<=len(groups)<=8 or canonical(groups)!=grant.groups_json):
        raise AdmissionError("standing_research_scope_changed")

    owner,genome=store.identity()["id"],store.genome()["genome_id"]
    epoch=store.genome_pointer_epoch(owner,genome)
    custodian=current_local_custodian(store)
    recovery=store.get("operational",METHOD_CUSTODY_RECOVERY_ERA)
    if (custodian is None or type(epoch) is not int
            or (owner,genome,epoch,grant.plan_hash,custodian.revision)!=(scope.owner,scope.evaluated_parent,
                    scope.pointer_epoch,scope.plan_sha256,scope.custodian_revision)
            or statement.get("study_protocol_id")!=scope.study_protocol_id
            or statement.get("applicability_sha256")!=scope.applicability_sha256
            or scope.source_manifest_ref!=digest([statement,custodian.key.hex(),grant.signature.hex()])
            or scope.recovery_era!=(recovery["era"] if recovery is not None else None)
            or (statement.get("owner"),statement.get("incumbent_genome"),statement.get("incumbent_epoch"),
                statement.get("trust_revision"),statement.get("custody_recovery_era"))!=(
                    owner,genome,epoch,custodian.revision,scope.recovery_era)):
        raise AdmissionError("standing_research_custody_changed")
    try:
        verifier=Ed25519PublicKey.from_public_bytes(custodian.key)
        verifier.verify(grant.outer_signature,grant.outer_json.encode())
        verifier.verify(grant.signature,grant.statement_json.encode())
        evaluator=forward.resolve_external_evaluator(scope)
        if (not _authority_shape(evaluator) or evaluator.public_key==custodian.key
                or evaluator.revision==custodian.revision or evaluator.revision!=request.evaluator_revision
                or sha256(evaluator.public_key).hexdigest()!=request.evaluator_key_sha256):
            raise AdmissionError("standing_research_evaluator_changed")
        Ed25519PublicKey.from_public_bytes(evaluator.public_key).verify(intake.commitment_signature,
             canonical(["eva-prospective-comparison-manifest/1",request.request_sha256,comparison]).encode())
    except (InvalidSignature,UnsupportedAlgorithm) as exc:
        raise AdmissionError("standing_research_bad_signature") from exc
    if (read_pending(store,grant.intent_key)!=grant.raw_submission
            or coordinates(grant.raw_submission,owner=owner,parent=genome,epoch=epoch,
                           plan_sha256=grant.plan_hash)!=grant.pinned_submission_sha256):
        raise AdmissionError("standing_research_submission_changed")
    selected=bind_research(store,grant.intent_key,grant.plan_hash,
                           pinned_submission_sha256=grant.pinned_submission_sha256)
    return selected,research_standing_claim(owner,Attestation(statement,grant.signature)),statement



def _first_authorized(store, grant, *, own_measurement=None):
    from .first_standing_scope import _verify, verify
    if (grant.review_key != "" or type(grant.methods) is not tuple or not 1<=len(grant.methods)<=8
            or len(set(grant.methods))!=len(grant.methods) or not all(_hex(m) for m in grant.methods)
            or type(grant.expires_at) is not int or type(grant.groups_json) is not str
            or not 1<=len(grant.groups_json.encode())<=65536):
        raise AdmissionError("standing_first_scope_shape")
    groups=json.loads(grant.groups_json)
    if type(groups) is not list or not 2<=len(groups)<=8 or canonical(groups)!=grant.groups_json:
        raise AdmissionError("standing_first_groups_shape")
    catalog=json.loads(grant.public_catalog_json)
    custody=json.loads(grant.statement_json)
    if canonical(catalog)!=grant.public_catalog_json or canonical(custody)!=grant.statement_json:
        raise AdmissionError("standing_first_noncanonical_scope")
    params=dict(approved_catalog=catalog,trial_sourcepack=grant.cohort_sha256)
    if grant.predecessor is None:
        if grant.trial_partition is not None or own_measurement is not None:
            raise AdmissionError("standing_first_unexpected_followup")
        verifier=verify
    else:
        if (type(grant.predecessor) is not tuple or len(grant.predecessor)!=3
                or not all(map(_hex,grant.predecessor)) or not callable(grant.trial_partition)):
            raise AdmissionError("standing_first_invalid_followup")
        pack,decision,terminal=grant.predecessor
        params.update(predecessor_sourcepack=pack,predecessor=(decision,terminal),
                      own_measurement=own_measurement)
        verifier=_verify
    chosen,claim,outer=verifier(store,grant.outer_json,grant.outer_signature,
        canonical({"groups":groups,"methods":list(grant.methods)}),Attestation(custody,grant.signature),
        **params)
    if (grant.intent_key,grant.plan_hash,grant.review_hash,grant.expires_at)!=(
            chosen.intent_key,chosen.plan_hash,outer["decision"],outer["expires"]):
        raise AdmissionError("standing_first_grant_changed")
    return chosen,claim,custody,outer,catalog


def _authorized(store, grant):
    """Check live private metadata; do not open data in the scheduler."""
    if type(grant) is FirstStandingGrant:
        try:
            _,claim,custody,_,_=_first_authorized(store,grant)
            return claim,custody
        except (ValueError, TypeError, AttributeError, KeyError, PermissionError):
            return None
    if type(grant) is ResearchStandingGrant:
        try:
            _,claim,custody=_research_authorized(store,grant)
            return claim,custody
        except (ImportError, ValueError, TypeError, AttributeError, KeyError, PermissionError, RecursionError):
            return None
    if (type(grant) is not StandingGrant or type(grant.signature) is not bytes
            or len(grant.signature) != 64 or type(grant.statement_json) is not str
            or len(grant.statement_json) > 8192 or type(grant.groups_json) is not str
            or len(grant.groups_json) > 65536
            or type(grant.expires_at) not in (int,float) or not math.isfinite(grant.expires_at)
            or grant.expires_at <= time.time() or type(grant.methods) is not tuple
            or len(grant.methods) > 16 or not all(_hex(m) for m in grant.methods)
            or type(grant.review_key) is not str or not grant.review_key.startswith(REVIEW_PREFIX)
            or not _hex(grant.review_key.removeprefix(REVIEW_PREFIX))
            or not _hex(grant.review_hash) or not _hex(grant.plan_hash)):
        return None
    try:
        statement=json.loads(grant.statement_json)
        row=store.get("operational",grant.review_key)
        if (type(statement) is not dict or type(row) is not dict or digest(row)!=grant.review_hash
                or row.get("kind")!="private_prospective_method_reconsideration"
                or row.get("_local_experience") is not True
                or row.get("status")!="awaiting_fresh_independent_scope"
                or row.get("failed_plan_hash")==grant.plan_hash
                or type(row.get("alternative_plan_hashes")) is not list
                or grant.plan_hash not in row["alternative_plan_hashes"]):
            return None
        owner, genome = store.identity()["id"], store.genome()["genome_id"]
        epoch = store.genome_pointer_epoch(owner,genome)
        custodian=current_local_custodian(store)
        recovery=store.get("operational",METHOD_CUSTODY_RECOVERY_ERA)
        if (not custodian or epoch is None or statement.get("owner") != owner
                or statement.get("incumbent_genome")!=genome
                or statement.get("incumbent_epoch")!=epoch
                or statement.get("trust_revision")!=custodian.revision
                or statement.get("custody_recovery_era")!=(recovery["era"] if recovery is not None else None)):
            return None
        # Reject an invalid signature before the qualified host can load
        # selected source bodies to independently cross-check its manifest.
        try:
            from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        except ImportError:
            return None
        try:
            Ed25519PublicKey.from_public_bytes(custodian.key).verify(
                grant.signature, canonical(statement).encode("utf-8"))
        except (InvalidSignature, UnsupportedAlgorithm):
            return None
        from .method_selection_binding import bind
        bound=bind(store,grant.intent_key,grant.plan_hash)
        if (bound.intent_hash != row.get("intent_hash") or not _hex(statement.get("sources_sha256"))
                or not _hex(statement.get("study_protocol_id"))):
            return None
        # A reissued token, a repair, a new plan or time extension may not
        # reset the cohort budget. The exposure ledger also checks examples
        # across distinct source IDs/custodian manifests.
        return CLAIM_PREFIX+digest([owner,statement["sources_sha256"]]), statement
    except (TypeError,ValueError,AttributeError,KeyError):
        return None


class _HostedQualification(QualifiedMethodAdmission):
    def __init__(self, app, grant, claim):
        if type(grant) is FirstStandingGrant:
            from .shadow_admission import ShadowAdmission
            self._selection,checked,*_=_first_authorized(app.store,grant)
            if checked != claim:
                raise AdmissionError("standing_first_claim_changed")
            ShadowAdmission.__init__(self,app)
            self._runtime=graph_runtime._runtime_token(app)
            self._check_independence=trusted_local_verifier(app.store)
            self._precommit=None
        elif type(grant) is ResearchStandingGrant:
            with app.store.transaction():
                selected,checked,_=_research_authorized(app.store,grant)
                if checked!=claim or getattr(app,"_preview_research_claim",None)!=claim:
                    raise AdmissionError("standing_research_claim_changed")
                self._initialize_bound(app,selected)
                self._check_independence=trusted_local_verifier(app.store)
                self._precommit=None
        else:
            super().__init__(app,grant.intent_key,grant.plan_hash,
                             check_independence=trusted_local_verifier(app.store))
        self._grant=grant
        self._own_measurement=None
        self._claim=claim
        self._worker=asyncio.current_task()

    def _prepare_selection(self, selection, method_ids, *, expected_scope=None):
        if type(self._grant) is not FirstStandingGrant:
            return super()._prepare_selection(selection,method_ids,expected_scope=expected_scope)
        from ..laboratory.guarded_input import bound_source
        from .first_method_comparison import bind as first_bind, prepare
        app=self._app
        grant=self._grant
        def current():
            self._live()

        _,_,_,outer,catalog=_first_authorized(app.store,grant,own_measurement=self._own_measurement)
        origin=first_bind(app.store,outer["seal"],grant.plan_hash,catalog)
        return prepare(app,origin,selection,method_ids,approved_documents=catalog,
            measured_training=json.loads(grant.public_training_json),known_prior_inputs=grant.public_inputs,
            custody=bound_source(current,app.store.transaction),expected_scope=expected_scope,
            required_partition=grant.trial_partition)

    def _retain_exact_followup(self, observation):
        grant=self._grant
        if type(grant) is not FirstStandingGrant or grant.predecessor is None:
            return
        if self._own_measurement is not None:
            raise AdmissionError("standing_followup_duplicate_measurement")
        _,claim,_,_,_=_first_authorized(self._app.store,grant,own_measurement=observation)
        if claim!=self._claim:
            raise AdmissionError("standing_followup_measurement_claim_changed")
        self._own_measurement=observation

    def _allowed_activity_worker(self):
        return self._worker

    def _live(self):
        with self._app.store.transaction():
            if self._own_measurement is None:
                current=_authorized(self._app.store,self._grant)
            else:
                _,checked,custody,_,_=_first_authorized(self._app.store,self._grant,
                                                        own_measurement=self._own_measurement)
                current=(checked,custody)
            state=self._app.store.get("operational",self._claim,{})
            if (not backend.native_probe_available() or current is None or current[0]!=self._claim
                    or state.get("status")!="started"
                    or state.get("review")!=self._grant.review_hash):
                raise AdmissionError("standing_method_authority_revoked")
            return digest([super()._live(),self._grant.review_hash,self._claim])



def _connect_operator_capture(gate, ticket, forward):
    """Provisioned evaluator connects to this exact approval before measurement."""
    from .forward_assay_witness import _HostedAdoption, _OutcomeIntake
    from .operator_measurement import _bind_native_operator_capture

    sink = forward.operator_capture_sink
    if sink is None:
        return
    if (not callable(sink) or forward.operator_cohort is None
            or type(forward.outcome_intake) is not _OutcomeIntake
            or type(forward.hosted_adoption) is not _HostedAdoption
            or forward.hosted_adoption.request is not forward.request):
        raise AdmissionError("standing_operator_capture_unbound")
    take = _bind_native_operator_capture(
        gate, ticket, request=forward.request,
        manifest=forward.outcome_intake.comparison_manifest_sha256,
        resolve_evaluator=forward.resolve_external_evaluator)
    # Only the protected signer gets this handle; no result has been measured.
    if sink(take) is not True:
        raise AdmissionError("standing_operator_capture_refused")

async def _run(app,grant,claim):
    outcome="rejected"
    measured_no_adoption=False
    try:
        forward=grant.forward_assay
        if forward is not None and type(forward) is not ForwardAssayContext:
            raise AdmissionError("standing_invalid_forward_assay")
        with _bind_operator_cohort(app, forward.operator_cohort if forward else None):
            gate=_HostedQualification(app,grant,claim)
            ticket=gate.confirm_trusted_local_selection(grant.materialize(),grant.methods,
                          evidence=Attestation(json.loads(grant.statement_json),grant.signature))
            if forward is None:
                result=await gate.run_frozen(await gate.prove(ticket))
                if result.get("live_adoption_allowed") is not False:
                    raise AdmissionError("standing_unexpected_promotion")
            else:
                _connect_operator_capture(gate, ticket, forward)
                result=await run_forward_assay(gate,ticket,request=forward.request,nonce=forward.nonce,
                    resolve_external_evaluator=forward.resolve_external_evaluator,
                    claim_nonce=forward.claim_nonce,current_nonce=forward.current_nonce,
                    outcome_intake=forward.outcome_intake,hosted_adoption=forward.hosted_adoption)
                if result is _HOSTED_ADOPTION_COMPLETE:
                    # The private terminal claim was set atomically with DNA.
                    return
                if result!={"status":"completed_no_adoption","signing_authority":False,"adoption_allowed":False}:
                    raise AdmissionError("standing_unexpected_forward_assay")
        measured_no_adoption = (type(grant) in {FirstStandingGrant,ResearchStandingGrant}
                                and getattr(gate, "_measured_no_adoption", False) is True)
        outcome="evaluated_without_adoption"
    except asyncio.CancelledError:
        outcome="interrupted"
        raise
    except (ValueError,RuntimeError,TypeError,KeyError,AttributeError):
        # A public error report must not expose source metadata or scope text.
        pass
    finally:
        with app.store.transaction(), app.store.local_experience():
            state=app.store.get("operational",claim,{})
            if state.get("status")=="started" and state.get("review")==grant.review_hash:
                terminal={**state,"status":outcome}
                if measured_no_adoption:
                    # Atomic with the exact reserved attempt's terminal status.
                    terminal.update(recall="measured_no_adoption/1", at=now())
                app.store.put("operational",claim,terminal)


def start(app,grants):
    if not grants or getattr(app,"_standing_worker_blocked",False) or not backend.native_probe_available():
        return False
    token=graph_runtime._runtime_token(app)
    with app.store.transaction():
        if not graph_runtime._runtime_admitted(app,token):
            return False
        for grant in grants:
            checked=_authorized(app.store,grant)
            if checked is None or type(grant) is FirstStandingGrant and (
                    type(grant.forward_assay) is not ForwardAssayContext
                    or grant.forward_assay.operator_cohort is None
                    or grant.forward_assay.hosted_adoption is None):
                continue
            claim,_=checked
            if type(grant) is ResearchStandingGrant and (
                    grant.forward_assay.operator_cohort is None
                    or getattr(app,"_preview_research_claim",None)!=claim):
                continue
            if app.store.get("operational",claim) is not None:
                continue
            app._activity_task(WORKER,_preflight_and_run(app,grant,claim,token))
            return True
    return False


async def _preflight_and_run(app,grant,claim,token):
    def preflight_authority():
        with app.store.transaction():
            if not graph_runtime._runtime_admitted(app,token):
                raise AdmissionError("standing_method_preflight_changed")
            checked=_authorized(app.store,grant)
            if (not backend.native_probe_available() or checked is None or checked[0]!=claim
                    or app.store.get("operational",claim) is not None):
                raise AdmissionError("standing_method_preflight_changed")

    try:
        # Attest using the same isolated Linux executable and process
        # transport as the real worker, with a challenge only, never a source.
        preflight_authority()
        await backend.attest_native_worker(source_check=preflight_authority)
    except backend.WorkerFailure:
        # Fail closed for this boot, without spending any cohort.
        app._standing_worker_blocked=True
        return
    except (ValueError, OSError):
        return
    with app.store.transaction(), app.store.local_experience():
        try:
            preflight_authority()
        except AdmissionError:
            return
        # Claim only after genuine confinement attestation. No await between
        # final eligibility and this durable attempt reservation.
        app.store.put("operational",claim,{"kind":"standing_method_experiment",
                      "_local_experience":True,"review":grant.review_hash,"status":"started"})
    await _run(app,grant,claim)
