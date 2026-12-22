"""Disposable evaluator-side origin/material matching. Does not sign or publish."""
from functools import partial
from hashlib import sha256

from eva.kernel import digest
from eva.learning import input_signature
from eva.learning.first_method_comparison import FirstMethodOrigin, prepare
from eva.perception.example_manifest import parse_table

from automatic_synthetic_material import _target, is_followup_trial_input
from public_founder_material import admitted_public_family, public_founder_material


def prepare_public_pilot(app, binding, selection, methods, *, approved_documents,
                         custody, expected_scope=None, phase="trial", round_number=None):
    if type(binding) is not FirstMethodOrigin:
        raise PermissionError("first_pilot_invalid_origin")
    if (phase not in {"initial", "trial", "followup-trial"}
            or (phase == "followup-trial") != (type(round_number) is int and 2 <= round_number <= 64)
            or (phase != "followup-trial" and round_number is not None)):
        raise PermissionError("first_pilot_invalid_phase")
    family = admitted_public_family(binding.owner, binding.training_hash)
    if family is None:
        raise PermissionError("first_pilot_unregistered_material_family")
    # Require the approved reference pair, not just a compatible type. This
    # compares hashes of bounded pure DSL, never evaluates user source code.
    if tuple(digest(group.reference) for group in selection) != tuple(
            digest(_target(phase, index)[0]) for index in range(2)):
        raise PermissionError("first_pilot_reference_family_mismatch")
    visible = public_founder_material(binding.owner)
    published_inputs, measured = set(), None
    for name, raw in visible.items():
        if not name.endswith(("_training.json", "_holdout.json", "_replay.json")):
            continue
        sha = sha256(raw).hexdigest()
        job = digest(["eva-preview-founder-observation/1",binding.owner,name,sha])
        if approved_documents.get(job) != sha:
            raise PermissionError("first_pilot_public_manifest_changed")
        _, _, rows = parse_table(raw.decode("utf-8"))
        published_inputs.update(input_signature(pair[0]) for pair in rows)
        if name == f"{family}_training.json":
            measured = rows
    if measured is None:
        raise PermissionError("first_pilot_missing_training")
    return prepare(app, binding, selection, methods, approved_documents=approved_documents,
                   measured_training=measured, known_prior_inputs=published_inputs,
                   custody=custody, expected_scope=expected_scope,
                   required_partition=(partial(is_followup_trial_input,round_number=round_number)
                                       if phase=="followup-trial" else None))


async def observe_signed_first(app, *, private_root, statement, signature, groups,
                               approved_documents, verified_family, phase_seconds):
    """Evaluator-only initial experiment. No signing, installation or router IO.

    The existing protected launcher must pin and isolate this process. Do not
    expose this function as a model action or use it outside the warm role.
    """
    import asyncio
    from eva.cognition import graph_runtime
    from eva.learning.composition_worker import attest_native_worker
    from eva.learning.first_method_comparison import bind
    from eva.learning.first_method_observation_scope import verify
    from eva.learning.initial_method_observation import _cases
    from eva.learning.prospective_method_admission import ProspectiveMethodAdmission
    from eva.learning.shadow_admission import AdmissionError, ShadowAdmission, _bind_operator_cohort
    from eva.laboratory.guarded_input import bound_source
    from deployment_material import _cohort

    token = graph_runtime._runtime_token(app)
    catalog = dict(approved_documents)
    store = app.store
    owner_task = asyncio.current_task()

    def authorized():
        if not graph_runtime._runtime_admitted(app, token):
            raise AdmissionError("first_observation_runtime_not_admitted")
        return verify(store, statement, signature, groups, approved_catalog=catalog,
                      verified_family=verified_family, phase_seconds=phase_seconds)

    selected, row = authorized()
    cohort_plan, methods = _cases(groups)
    origin = bind(store, row["seal"], row["plan"], catalog)
    marker = "private-first-method-initial-spend:" + digest([row["owner"], row["sourcepack_sha256"]])

    def initial_check():
        if authorized() != (selected, row) or store.get("operational", marker) is not None:
            raise AdmissionError("first_observation_expired_or_already_spent")

    def running_check():
        if (authorized() != (selected, row) or store.get("operational", marker) !=
                {"kind":"private_first_method_initial_spend","_local_experience":True,"status":"started"}):
            raise AdmissionError("first_observation_authority_lost")

    class _FirstObserver(ProspectiveMethodAdmission):
        def __init__(self):
            ShadowAdmission.__init__(self, app)
            self._selection = selected
            self._runtime = token

        def _allowed_activity_worker(self):
            return owner_task

        def _live(self):
            running_check()
            return digest([super()._live(), marker, row["choice"]])

        def _prepare_selection(self, selection, method_ids, *, expected_scope=None):
            return prepare_public_pilot(app, origin, selection, method_ids,
                       approved_documents=catalog, custody=bound_source(running_check,store.transaction),
                       expected_scope=expected_scope, phase="initial")

    # No file or protected label opens before checking signature, authority,
    # native confinement, parsed commitment and current exact recorded choice.
    initial_check()
    await attest_native_worker(source_check=bound_source(initial_check,store.transaction))
    with store.transaction(), store.local_experience():
        initial_check()
        store.put("operational", marker, {"kind":"private_first_method_initial_spend",
                    "_local_experience":True,"status":"started"})

    status, observed_ref = "failed", None
    try:
        with _cohort(private_root,row["sourcepack_sha256"],filename="initial-cohort.sqlite") as cohort:
            with _bind_operator_cohort(app, cohort):
                gate = _FirstObserver()
                ticket = gate.confirm_trusted_local_selection(cohort_plan, methods)
                result = await gate.run_paired_replay(await gate.prove(ticket), wall_timeout_s=row["wall"])
                if result.get("live_adoption_allowed") is not False or not result.get("local_observation_ref"):
                    raise AdmissionError("first_observation_not_measured")
                observed_ref = digest(result["local_observation_ref"])
        status = "recorded"
    except asyncio.CancelledError:
        status = "interrupted"
        raise
    finally:
        with store.transaction(), store.local_experience():
            if store.get("operational", marker, {}).get("status") == "started":
                finished={"kind":"private_first_method_initial_spend","_local_experience":True,"status":status}
                if observed_ref is not None:
                    finished["observation_ref"] = observed_ref
                store.put("operational",marker,finished)
    # The measured row stays under evaluator control. Only return disposition.
    return status


def prepare_verified_alternate(app, selection, methods, *, seal, approved_documents,
                               family, initial_sourcepack, trial_sourcepack,
                               decision_sha256, custody, expected_scope=None,
                               followup_predecessor=None):
    """Rebuild fresh scoped evidence for a once-selected first-origin alternate.

    Trusted protected caller must already own the independent, immutable trial
    cohort and its stopped-profile lease. This returns a Study only; existing
    preregistration, exposure ledger, native qualification and signing are
    still required. Never use the model's response as a custody declaration.
    """
    from eva.learning.first_method_alternate import verified_alternate
    from eva.learning.first_method_alternate_split import MeasuredFollowup, verified_measured_followup
    from eva.learning.method_lifecycle import _hex
    from eva.laboratory.guarded_input import TransactionalInput, bound_source

    if (not isinstance(custody, TransactionalInput)
            or not all(map(_hex, (initial_sourcepack, trial_sourcepack, decision_sha256)))
            or initial_sourcepack == trial_sourcepack
            or (followup_predecessor is not None and type(followup_predecessor) is not MeasuredFollowup)):
        raise PermissionError("first_alternate_trial_custody_invalid")
    catalog = dict(approved_documents)

    def current():
        custody()
        if followup_predecessor is None:
            exact = verified_alternate(app.store, seal, catalog, family, initial_sourcepack)
        else:
            second = verified_measured_followup(app.store, seal, catalog, family, initial_sourcepack)
            if second != followup_predecessor:
                raise PermissionError("first_followup_predecessor_changed")
            exact = second.alternate
        if exact is None or exact.decision_sha256 != decision_sha256:
            raise PermissionError("first_alternate_decision_not_current")
        return exact

    with custody.transaction(), app.store.transaction():
        checked = current()
        origin = bind_origin(app, checked, catalog)
        study = prepare_public_pilot(app, origin, selection, methods, approved_documents=catalog,
                 custody=bound_source(current, custody.transaction), expected_scope=expected_scope,
                 phase="trial" if followup_predecessor is None else "followup-trial",
                 round_number=None if followup_predecessor is None else followup_predecessor.round_number)
        if current() != checked:
            raise PermissionError("first_alternate_decision_changed")
        return checked, study


def bind_origin(app, checked, catalog):
    from eva.learning.first_method_comparison import bind

    chosen = checked.selection
    exact = bind(app.store, chosen.intent_key, chosen.plan_hash, catalog)
    if exact.intent_hash != chosen.intent_hash:
        raise PermissionError("first_alternate_intent_changed")
    return exact
