"""Freeze a qualification protocol before reference testing, without installing.

The authority to certify independent source custody and an applicable stratum
must come from a protected host. The packaged ordinary application has no
permissive verifier or effect from this uninstalled controller.
"""
from dataclasses import dataclass
import math
from uuid import UUID

from eva.kernel import digest, now
from eva.laboratory.guarded_input import TransactionalInput
from eva.memory import METHOD_CUSTODY_RECOVERY_ERA
from .method_assessment_policy import envelope, finding
from .method_qualification_evidence import retained
from .method_lifecycle import _hex
from .prospective_method_admission import ProspectiveMethodAdmission
from .shadow_admission import _cohort_transaction
from .shadow_admission import AdmissionError

QUALIFICATION = "private-protected-method-qualification:"


@dataclass(frozen=True)
class ScopeSeal:
    """Authenticated by the trusted custody resolver, not a user/data DTO."""
    applicability_sha256: str
    study_protocol_id: str
    evidence_manifest_ref: str
    # For restored databases, the protected evaluator must attest a manifest
    # from the current recovery era; old evidence cannot be upgraded in place.
    recovery_era: str | None = None


def _official_recovery_era(value):
    if type(value) is not str or len(value) != 36:
        return False
    try:
        identifier = UUID(value)
    except ValueError:
        return False
    return identifier.version == 4 and str(identifier) == value


def _qualification_record(result, *, seal, prereg, wall_s, plan_hash, ref, evidence, evidence_hash):
    outcome = finding(result, study=seal.study_protocol_id, plan=plan_hash, wall_s=wall_s)
    row = {"_local_experience": True, "kind": "private_protected_method_qualification",
           "protocol_precommit": prereg, "observation_ref": ref,
           "evidence_manifest_ref": seal.evidence_manifest_ref, "scope_sha256": seal.applicability_sha256,
           "custody_recovery_era": seal.recovery_era, "finding": outcome,
           "measurement": evidence, "measurement_sha256": evidence_hash, "live_adoption_allowed": False}
    return row


def _prepare_research_study(app, bound, selection, methods, *, expected_scope=None):
    """Identical custody-draft and qualified-execution preparation."""
    from .method_outcomes import freeze
    from .research_submission import excluded_inputs
    from .shadow_admission import _cohort_store, _prepare_examples_locked

    if _cohort_store(app) is app.store:
        raise AdmissionError("method_qualification_research_requires_private_cohort")
    pin = bound._research_submission_sha256
    with _cohort_transaction(app):
        plan = bound.materialize(app.store)
        try:
            excluded = excluded_inputs(app.store, bound.intent_key, pin)
        except PermissionError as exc:
            raise AdmissionError("method_qualification_research_exploration_scope_missing") from exc
        tasks, references, witnesses, scope = _prepare_examples_locked(
            app, selection, expected_scope=expected_scope, excluded_research_inputs=excluded)
        if any((task.input_type,task.output_type) != (plan["input_type"],plan["output_type"]) for task in tasks):
            raise AdmissionError("selected_method_incompatible_cohort")
        return freeze(app.store,tasks,methods),tasks,references,witnesses,scope


class QualifiedMethodAdmission(ProspectiveMethodAdmission):
    def __init__(self, app, intent_key, plan_hash, *, check_independence):
        if not callable(check_independence):
            raise AdmissionError("method_qualification_requires_custody_verifier")
        super().__init__(app, intent_key, plan_hash)
        self._check_independence = check_independence
        self._precommit = None

    @classmethod
    def from_reviewed_research(cls, app, submission_key, plan_hash, *,
                               pinned_submission_sha256, check_independence):
        """Protected operator entry, not an enrollment or an approval.

        This resolves the real local proposal instead of importing a legacy
        cost-review intent. The same custody, replay and resource gates still
        apply. The scoped forward route must bind the independently reviewed
        proposal at measurement issuance.
        """
        from .method_selection_binding import bind_research

        if cls is not QualifiedMethodAdmission or not callable(check_independence):
            raise AdmissionError("method_qualification_requires_custody_verifier")
        selection=bind_research(app.store,submission_key,plan_hash,
                                pinned_submission_sha256=pinned_submission_sha256)
        gate=cls.__new__(cls)
        gate._initialize_bound(app,selection)
        gate._check_independence=check_independence
        gate._precommit=None
        return gate

    def _prepare_selection(self, selection, methods, *, expected_scope=None):
        pin = self._selection._research_submission_sha256
        if pin is None:
            return super()._prepare_selection(selection, methods, expected_scope=expected_scope)

        return _prepare_research_study(self._app,self._selection,selection,methods,
                                       expected_scope=expected_scope)

    def _checked_custody(self, *, study, witnesses, scope, evidence):
        seal = self._check_independence(study.protocol_id, witnesses, scope, evidence)
        if (type(seal) is not ScopeSeal or seal.study_protocol_id != study.protocol_id
                or not _hex(seal.applicability_sha256) or not _hex(seal.evidence_manifest_ref)
                or (seal.recovery_era is not None and not _official_recovery_era(seal.recovery_era))):
            raise AdmissionError("method_qualification_independence_not_verified")
        absent = object()
        try:
            marker = self._app.store.get("operational", METHOD_CUSTODY_RECOVERY_ERA, absent)
        except (ValueError, RecursionError) as exc:
            raise AdmissionError("method_qualification_recovery_era_invalid") from exc
        if marker is not absent and (
                type(marker) is not dict or set(marker) != {"_local_experience", "era"}
                or marker["_local_experience"] is not True or not _official_recovery_era(marker["era"])):
            raise AdmissionError("method_qualification_recovery_era_invalid")
        # Legacy/no marker does not prove an uninterrupted custody history.
        # The trusted verifier must still independently establish continuity.
        expected = None if marker is absent else marker["era"]
        if seal.recovery_era != expected:
            raise AdmissionError("method_qualification_recovery_custody_required")
        return seal

    def confirm_trusted_local_selection(self, selection, method_ids, *, evidence, wall_s=60):
        # Validate before issuing the ticket; changing wall after proof would
        # change the protocol on a path that has already opened labelled cases.
        if type(wall_s) not in (int, float) or not math.isfinite(wall_s) or not 0 < wall_s <= 90:
            raise AdmissionError("method_qualification_wall_bound")
        with self._app.store.transaction():
            self._live()
            # The exact approved cohort must use the same restricted
            # preparation path here, during proof and during measurement.
            study, _, _, witnesses, scope = self._prepare_selection(selection, method_ids)
            seal = self._checked_custody(study=study, witnesses=witnesses, scope=scope, evidence=evidence)
            prereg = envelope(protocol_id=study.protocol_id, intent_hash=self._selection.intent_hash,
                              plan_hash=self._selection.plan_hash, applicability_hash=seal.applicability_sha256,
                              wall_s=wall_s)
            ticket = super().confirm_trusted_local_selection(selection, method_ids)
            # Bind the identity of the exact trusted approval, not a copied token.
            if self._approval[0] is not ticket or self._approval[-3:] != (study.protocol_id, witnesses, scope):
                self._approval, self._precommit = None, None
                raise AdmissionError("method_qualification_approval_changed")
            self._precommit = (ticket, self._consent_revision, evidence, seal, prereg, wall_s,
                               study, witnesses, scope)
            return ticket

    def _verify_precommit(self, study, witnesses, scope, *, wall_s):
        frozen = self._precommit
        if frozen is None or frozen[1] != self._consent_revision or frozen[5] != wall_s:
            raise AdmissionError("method_qualification_requires_precommitted_scope")
        _, _, evidence, prior, prereg, _, exact_study, exact_witnesses, exact_scope = frozen
        if (study, witnesses, scope) != (exact_study, exact_witnesses, exact_scope):
            raise AdmissionError("method_qualification_custody_changed")
        current = self._checked_custody(study=study, witnesses=witnesses, scope=scope, evidence=evidence)
        if current != prior or current.study_protocol_id != study.protocol_id:
            raise AdmissionError("method_qualification_custody_changed")
        return current, prereg

    def _before_reference_evaluation(self, *, study, plans, methods, witnesses, scope, source_check):
        if self._precommit is None:
            raise AdmissionError("method_qualification_requires_precommitted_scope")
        if (self._selection._research_submission_sha256 is not None
                and getattr(self,"_forward_assay",None) is None):
            raise AdmissionError("method_qualification_requires_research_forward")
        with self._app.store.transaction():
            source_check()
            self._verify_precommit(study, witnesses, scope, wall_s=self._precommit[5])
        super()._before_reference_evaluation(study=study, plans=plans, methods=methods,
                                            witnesses=witnesses, scope=scope, source_check=source_check)

    def _source_guard(self, revision, view, scope):
        base = super()._source_guard(revision, view, scope)
        frozen = self._precommit
        if frozen is None or frozen[1] != revision or frozen[8] != scope:
            raise AdmissionError("method_qualification_requires_precommitted_scope")

        denied = False
        def checked():
            nonlocal denied
            if denied:
                raise AdmissionError("method_qualification_custody_previously_refused")
            try:
                with self._app.store.transaction():
                    base()
                    if self._precommit is not frozen:
                        raise AdmissionError("method_qualification_custody_changed")
                    self._verify_precommit(frozen[6], frozen[7], scope, wall_s=frozen[5])
                    witness=getattr(self,"_forward_assay",None)
                    if witness is not None:
                        witness.check()
            except Exception:
                # Never let a single interrupted transport attempt reopen
                # because a transient callback begins reporting success again.
                denied = True
                raise

        return TransactionalInput(checked, lambda: _cohort_transaction(self._app))

    async def run_frozen(self, proof):
        if self._precommit is None:
            raise AdmissionError("method_qualification_requires_precommitted_scope")
        return await self.run_paired_replay(proof, wall_timeout_s=self._precommit[5])

    async def _run(self, proof, *, keep_local_observation, include_replay=False, paired_wall=None):
        internal = self._proof
        if internal is None or internal[0] is not proof:
            raise AdmissionError("method_qualification_requires_proven_reference")
        _, revision, view, plans, methods, protocol, witnesses, scope, _ = internal
        with self._app.store.transaction():
            study, _, _ = self._recheck(revision, view, plans, methods, protocol, witnesses, scope)
            self._verify_precommit(study, witnesses, scope, wall_s=paired_wall)
        return await super()._run(proof, keep_local_observation=keep_local_observation,
                                  include_replay=include_replay, paired_wall=paired_wall)

    def _retain_prospective_observation(self, result, logical_protocol, *, study, witnesses, scope, reference_checks=()):
        # Called only by the owner-controlled protected measurement, inside the
        # final origin transaction after the base source and stop checks.
        if self._precommit is None:
            raise AdmissionError("method_qualification_requires_precommitted_scope")
        _, revision, _, seal, prereg, wall_s, *_ = self._precommit
        self._consent(revision)
        self._verify_precommit(study, witnesses, scope, wall_s=wall_s)
        evidence, evidence_hash = retained(result, reference_checks=reference_checks)
        ref = super()._retain_prospective_observation(
            result, logical_protocol, study=study, witnesses=witnesses, scope=scope)
        row = _qualification_record(result, seal=seal, prereg=prereg, wall_s=wall_s,
            plan_hash=self._selection.plan_hash, ref=ref, evidence=evidence, evidence_hash=evidence_hash)
        key = QUALIFICATION + digest(row)
        if self._app.store.get("operational", key) is not None:
            raise AdmissionError("method_qualification_already_recorded")
        with self._app.store.local_experience():
            self._app.store.put("operational", key, {**row, "at": now()})
        retain_continuity=getattr(self,"_retain_exact_followup",None)
        if retain_continuity is not None:
            retain_continuity(ref)
        capture=getattr(self,"_operator_native_capture",None)
        if capture is not None:
            capture(key,result,logical_protocol,reference_checks)
        return ref
