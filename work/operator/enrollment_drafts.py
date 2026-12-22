"""Protected read-only inputs for independent EVA enrollment. Never signs or enrolls."""
from contextlib import closing, contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import os
import sqlite3
import time
from types import SimpleNamespace

from deployment_material import _ReadOnlyCohort, _cohort
from eva.cognition.experience_learning import ExperienceLearning
from eva.kernel import canonical, digest
from eva.learning.external_outcome_request import PreparedRequest
from eva.learning.independent_method_outcome_receipt import _authority_shape
from eva.learning.independent_source_custody import Attestation, DECLARATION, DOMAIN, source_manifest_sha256
from eva.learning.initial_method_observation import DOMAIN as INITIAL_DOMAIN, _cases
from eva.learning.local_custodian_trust import current_local_custodian, trusted_local_verifier
from eva.learning.method_assessment_policy import envelope
from eva.learning.method_lifecycle import _hex
from eva.learning.method_selection_binding import bind
from eva.learning.preview_commit_corroboration import _ClosedReadStore
from eva.learning.preview_start import _checked_path
from eva.learning.protected_outcome_inspection import EvaluatorScope
from eva.learning.shadow_admission import _bind_operator_cohort, _prepare
from eva.learning.standing_method_review import StandingGrant, _authorized
from eva.memory import METHOD_CUSTODY_RECOVERY_ERA
from method_handoff import eligible_review


@contextmanager
def _protected_draft_inputs(pin, *, clean_stopped, private, cohort_sha256, initial, first_registration=None, predecessor=None):
    """Only an owner-controlled supervisor supplies the held stop/pin lease."""
    if not callable(clean_stopped) or clean_stopped() is not True or type(initial) is not bool:
        raise PermissionError("preview_enrollment_original_profile_not_stopped")
    if predecessor is not None:
        from continuation_predecessor import Predecessor
        if initial or type(predecessor) is not Predecessor:
            raise PermissionError("preview_enrollment_wrong_followup_predecessor")
    path, _ = _checked_path(pin)
    dbfd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        before = os.fstat(dbfd)
        if (before.st_dev, before.st_ino) != pin.db_id or not 1 <= before.st_size <= 32 * 1024 * 1024:
            raise PermissionError("preview_enrollment_profile_pin_mismatch")
        filename = "initial-cohort.sqlite" if initial else "cohort.sqlite"
        def read_origin():
            return closing(sqlite3.connect(
                f"file:/proc/self/fd/{dbfd}?mode=ro&immutable=1", uri=True, timeout=0))

        def view(db):
            db.row_factory=sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            return _ClosedReadStore(db)

        if first_registration is not None:
            from first_evaluator_enrollment import preflight_first
            if initial or first_registration.get("request",{}).get("cohort_sha256")!=cohort_sha256:
                raise PermissionError("preview_enrollment_wrong_first_registration")
            with read_origin() as db:
                origin=view(db)
                preflight_first(origin,first_registration,clean_stopped=clean_stopped,predecessor=predecessor)
                with _cohort(private,cohort_sha256,filename=filename) as cohort:
                    yield origin,cohort
        else:
            with _cohort(private,cohort_sha256,filename=filename) as cohort,read_origin() as db:
                yield view(db),cohort
        after = os.fstat(dbfd)
        if (not clean_stopped() is True or
                (before.st_size,before.st_mtime_ns,before.st_ctime_ns) !=
                (after.st_size,after.st_mtime_ns,after.st_ctime_ns)):
            raise PermissionError("preview_enrollment_stopped_profile_changed")
        _checked_path(pin)
    finally:
        os.close(dbfd)


def _scope_state(origin):
    if type(origin) is not _ClosedReadStore or not origin.db.in_transaction or not origin.db.execute("PRAGMA query_only").fetchone()[0]:
        raise PermissionError("preview_enrollment_read_only_origin_required")
    owner, parent = origin.identity()["id"], origin.genome()["genome_id"]
    epoch = origin.genome_pointer_epoch(owner, parent)
    custodian = current_local_custodian(origin)
    recovery = origin.get("operational", METHOD_CUSTODY_RECOVERY_ERA)
    era = recovery["era"] if recovery is not None else None
    if custodian is None or type(epoch) is not int or epoch < 0:
        raise PermissionError("preview_enrollment_current_custody_required")
    return owner, parent, epoch, custodian, era


def _study(origin, cohort, group_description):
    if type(cohort) is not _ReadOnlyCohort:
        raise PermissionError("preview_enrollment_dedicated_cohort_required")
    origin_view = SimpleNamespace(store=origin, experience_learning=
        SimpleNamespace(_examples=lambda group: ExperienceLearning._examples(None,group)))
    raw = canonical(group_description)
    if not 1 <= len(raw.encode()) <= 65536:
        raise ValueError("preview_enrollment_group_bound")
    groups, methods = _cases(raw)
    with _bind_operator_cohort(origin_view, cohort):
        study, _, _, witnesses, scope = _prepare(origin_view, groups, methods)
    return raw, groups, methods, study.protocol_id, witnesses, scope


def _research_scope(origin, cohort, *, submission_key, pinned_submission_sha256,
                    plan_hash, group_description, applicability_sha256):
    from eva.learning.method_selection_binding import bind_research
    from eva.learning.qualified_method_admission import _prepare_research_study

    if type(cohort) is not _ReadOnlyCohort or not _hex(applicability_sha256):
        raise PermissionError("preview_research_draft_scope_required")
    owner, parent, epoch, custodian, era = _scope_state(origin)
    chosen = bind_research(origin,submission_key,plan_hash,
                           pinned_submission_sha256=pinned_submission_sha256)
    view = SimpleNamespace(store=origin, experience_learning=
        SimpleNamespace(_examples=lambda group: ExperienceLearning._examples(None,group)))
    raw = canonical(group_description)
    if not 1 <= len(raw.encode()) <= 65536:
        raise ValueError("preview_enrollment_group_bound")
    groups, methods = _cases(raw)
    with _bind_operator_cohort(view,cohort):
        study, _, _, witnesses, scope = _prepare_research_study(view,chosen,groups,methods)
    statement = {"type":DOMAIN,"assertion":DECLARATION,"owner":owner,"incumbent_genome":parent,
                 "incumbent_epoch":epoch,"trust_revision":custodian.revision,"custody_recovery_era":era,
                 "study_protocol_id":study.protocol_id,"sources_sha256":source_manifest_sha256(scope,witnesses),
                 "applicability_sha256":applicability_sha256}
    return chosen,custodian,study.protocol_id,witnesses,scope,statement


def _unsigned_research_custody(origin, cohort, **selection):
    """Draft only. The protected host supplies the cohort; signer certifies it."""
    with origin.transaction():
        return _research_scope(origin,cohort,**selection)[-1]


def _unsigned_research_request(origin, cohort, *, attestation, evaluator, policy_sha256,
                               independent_comparison_sha256, **selection):
    """Produce commitment coordinates, not a trial, grant, signature or claim."""
    from eva.learning.external_outcome_request import scoped_research_manifest

    if (type(attestation) is not Attestation or not _authority_shape(evaluator)
            or not all(map(_hex,(policy_sha256,independent_comparison_sha256)))):
        raise ValueError("preview_research_request_draft_shape")
    with origin.transaction():
        chosen,custodian,study,witnesses,scope,statement = _research_scope(origin,cohort,**selection)
        if (evaluator.public_key == custodian.key or evaluator.revision == custodian.revision
                or attestation.statement != statement):
            raise PermissionError("preview_enrollment_distinct_current_authority_required")
        seal = trusted_local_verifier(origin)(study,witnesses,scope,attestation)
        if seal is None:
            raise PermissionError("preview_enrollment_invalid_independent_attestation")
        precommit = envelope(protocol_id=study,intent_hash=chosen.intent_hash,plan_hash=chosen.plan_hash,
                             applicability_hash=seal.applicability_sha256,wall_s=60)
        coordinates = EvaluatorScope(statement["owner"],statement["incumbent_genome"],
            statement["incumbent_epoch"],seal.recovery_era,custodian.revision,study,precommit,
            policy_sha256,chosen.plan_hash,seal.applicability_sha256,seal.evidence_manifest_ref)
        key = sha256(evaluator.public_key).hexdigest()
        request = PreparedRequest(coordinates,key,evaluator.revision,
            digest(["external-typed-outcome-request/1",asdict(coordinates),key,evaluator.revision]))
        manifest = scoped_research_manifest(request,pinned_submission_sha256=chosen.intent_hash,
                                            comparison_manifest_sha256=independent_comparison_sha256)
        return request,manifest


def _unsigned_initial(origin, cohort, *, intent_key, plan_hash, group_description,
                      cohort_sha256, expires, wall, seconds, custodian_key_sha256=None):
    """Return an initial observation template missing its required independent signature."""
    if (not _hex(cohort_sha256) or type(expires) is not int or not time.time() < expires
            or type(wall) is not int or not 1 <= wall <= 90
            or type(seconds) is not int or not 1 <= seconds <= 720):
        raise ValueError("preview_enrollment_initial_bounds")
    with origin.transaction():
        owner, parent, epoch, custodian, _ = _scope_state(origin)
        if custodian_key_sha256 is not None and (
                not _hex(custodian_key_sha256) or sha256(custodian.key).hexdigest() != custodian_key_sha256):
            raise PermissionError("preview_initial_custody_public_key_not_live")
        selected = bind(origin, intent_key, plan_hash)
        raw, *_ = _study(origin, cohort, group_description)
        frozen = {"type":INITIAL_DOMAIN,"owner":owner,"parent":parent,"epoch":epoch,
                  "trust":custodian.revision,"intent":intent_key,"intent_sha256":selected.intent_hash,
                  "plan":plan_hash,"cohort_sha256":sha256(raw.encode()).hexdigest(),
                  "sourcepack_sha256":cohort_sha256,"expires":expires,"wall":wall}
        return {"format":"eva-preview-initial-observation/1","statement":frozen,
                "groups":json.loads(raw),"seconds":seconds}


def _qualified_scope(origin, cohort, *, review_key, intent_key, plan_hash,
                     group_description, applicability_sha256, custodian_key_sha256=None,
                     review_sha256=None, initial_failed_plan=None, initial_cohort_sha256=None):
    owner, parent, epoch, custodian, era = _scope_state(origin)
    if not _hex(applicability_sha256):
        raise ValueError("preview_enrollment_later_applicability")
    eligible = eligible_review(origin, review_key, intent_key=intent_key, plan_hash=plan_hash)
    machine = (custodian_key_sha256, review_sha256, initial_failed_plan, initial_cohort_sha256)
    if any(value is not None for value in machine):
        from eva.learning.initial_method_observation import WORKER
        review = origin.get("operational",review_key,{})
        marker = origin.get("operational", "private-initial-method-observation:" +
                            digest([owner, initial_cohort_sha256]), {})
        if (not all(map(_hex,machine)) or sha256(custodian.key).hexdigest()!=custodian_key_sha256
                or eligible["review_sha256"]!=review_sha256 or review.get("failed_plan_hash")!=initial_failed_plan
                or marker.get("_local_experience") is not True or marker.get("kind")!=WORKER
                or marker.get("status")!="recorded" or not _hex(marker.get("observation_ref"))
                or marker["observation_ref"]!=review.get("observation_ref")):
            raise PermissionError("preview_prospective_review_not_from_initial_grant")
    _, groups, methods, study, witnesses, scope = _study(origin, cohort, group_description)
    statement = {"type":DOMAIN,"assertion":DECLARATION,"owner":owner,"incumbent_genome":parent,
                 "incumbent_epoch":epoch,"trust_revision":custodian.revision,"custody_recovery_era":era,
                 "study_protocol_id":study,"sources_sha256":source_manifest_sha256(scope,witnesses),
                 "applicability_sha256":applicability_sha256}
    return eligible, groups, methods, study, witnesses, scope, custodian, statement


def _unsigned_custody(origin, cohort, **selection):
    """Exact existing attestation form; independent signer must certify facts."""
    with origin.transaction():
        return _qualified_scope(origin, cohort, **selection)[-1]


def _unsigned_trial(origin, cohort, *, attestation, evaluator, policy_sha256, manifest_sha256,
                    nonce, cohort_sha256, deadline, grant_expires, **selection):
    """Verify detached custody signature; prepare metadata, no evaluator state or signature."""
    if (type(attestation) is not Attestation or not _authority_shape(evaluator)
            or not all(_hex(v) for v in (policy_sha256,manifest_sha256,nonce,cohort_sha256))
            or type(deadline) is not int or not 1 <= deadline <= 720
            or type(grant_expires) is not int or not time.time() < grant_expires):
        raise ValueError("preview_enrollment_trial_bounds")
    with origin.transaction():
        eligible, groups, methods, study, witnesses, scope, custodian, statement = _qualified_scope(
            origin, cohort, **selection)
        if (evaluator.public_key == custodian.key or evaluator.revision == custodian.revision
                or attestation.statement != statement):
            raise PermissionError("preview_enrollment_distinct_current_authority_required")
        seal = trusted_local_verifier(origin)(study,witnesses,scope,attestation)
        if seal is None:
            raise PermissionError("preview_enrollment_invalid_independent_attestation")
        plan, intent = selection["plan_hash"], eligible["intent_sha256"]
        precommit = envelope(protocol_id=study,intent_hash=intent,plan_hash=plan,
                             applicability_hash=seal.applicability_sha256,wall_s=60)
        coordinates = EvaluatorScope(statement["owner"],statement["incumbent_genome"],
            statement["incumbent_epoch"],seal.recovery_era,custodian.revision,study,precommit,
            policy_sha256,plan,seal.applicability_sha256,seal.evidence_manifest_ref)
        key = sha256(evaluator.public_key).hexdigest()
        request = PreparedRequest(coordinates,key,evaluator.revision,
            digest(["external-typed-outcome-request/1",asdict(coordinates),key,evaluator.revision]))
        review_key = selection["review_key"]
        grant = StandingGrant.freeze(review_key,origin.get("operational",review_key),selection["intent_key"],
                                     plan,grant_expires,groups,methods,attestation)
        authorized = _authorized(origin,grant)
        if authorized is None or origin.get("operational",authorized[0]) is not None:
            raise PermissionError("preview_enrollment_claim_exhausted")
        fields = asdict(grant)
        fields.pop("forward_assay")
        fields["signature"] = grant.signature.hex()
        incoming = {"format":"eva-preview-operator-trial/1","nonce":nonce,"request":asdict(request),
                    "cohort_sha256":cohort_sha256,"comparison_manifest_sha256":manifest_sha256,
                    "deadline":deadline,"grant":fields,"claim":authorized[0]}
        # Strict prepare requires commitment_signature; this unsigned output
        # cannot be consumed unless the independent evaluator completes it.
        later_coordinates = {"owner": coordinates.owner, "evaluated_parent": coordinates.evaluated_parent,
            "parent_pointer_epoch": coordinates.pointer_epoch, "study_protocol_id": study,
            "protocol_precommit": precommit, "intent_hash": intent, "plan_hash": plan,
            "applicability_sha256": seal.applicability_sha256,
            "comparison_evidence_manifest_sha256": manifest_sha256}
        return {"incoming_template":incoming,"later_coordinates":later_coordinates,"commitment_statement":
                ["eva-prospective-comparison-manifest/1",request.request_sha256,manifest_sha256]}


def _unsigned_initial_first(origin, cohort, *, statement, group_description, custodian_key_sha256,
                            clean_stopped):
    """Independent stopped reader checks v2 input without any signing material."""
    from eva.learning.first_method_comparison import bind as bind_first
    from eva.learning.first_method_observation_scope import DOMAIN, _FIELDS
    from eva.laboratory.guarded_input import bound_source
    from first_origin_pilot import prepare_public_pilot
    from method_handoff import protected_first_coordinates
    from public_founder_material import public_founder_catalog

    with origin.transaction():
        owner,parent,epoch,custodian,recovery=_scope_state(origin)
        chosen=protected_first_coordinates(origin)
        raw=canonical(group_description)
        if (chosen is None or clean_stopped() is not True or type(cohort) is not _ReadOnlyCohort
                or type(statement) is not dict or statement.keys()!=_FIELDS
                or (statement["owner"],statement["parent"],statement["epoch"],statement["trust"],
                    statement["recovery"]) != (owner,parent,epoch,custodian.revision,recovery)
                or statement["type"]!=DOMAIN or not _hex(statement["sourcepack_sha256"])
                or type(statement["expires"]) is not int or not time.time()<statement["expires"]
                or type(statement["wall"]) is not int or not 1<=statement["wall"]<=90
                or type(statement["seconds"]) is not int or not statement["wall"]<=statement["seconds"]<=720
                or sha256(raw.encode()).hexdigest()!=statement["groups_sha256"]
                or sha256(custodian.key).hexdigest()!=custodian_key_sha256
                or any(statement[k]!=chosen[v] for k,v in (
                    ("seal","seal"),("choice","choice_sha256"),("catalog","catalog_sha256"),
                    ("family","family"),("intent","intent_sha256"),("plan","plan_sha256")))):
            raise PermissionError("preview_first_unsigned_scope_changed")
        groups, methods = _cases(raw)
        if list(methods)!=chosen["adopted_recipe_method_ids"]:
            raise PermissionError("preview_first_method_inventory_changed")
        catalog=public_founder_catalog(owner)
        binding=bind_first(origin,statement["seal"],statement["plan"],catalog)
        app=SimpleNamespace(store=origin,experience_learning=SimpleNamespace(
            _examples=lambda group: ExperienceLearning._examples(None,group)))

        def current():
            if clean_stopped() is not True or time.time()>=statement["expires"]:
                raise PermissionError("preview_first_unsigned_stopped_lease_changed")

        with _bind_operator_cohort(app,cohort):
            prepare_public_pilot(app,binding,groups,methods,approved_documents=catalog,
                                 custody=bound_source(current,origin.transaction), phase="initial")
        current()
        return {"format":"eva-preview-first-observation/2","statement":statement,
                "groups":group_description}
