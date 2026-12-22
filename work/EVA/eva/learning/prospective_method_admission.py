"""A one-time, owner-scoped evaluation, not a qualification or install API."""
import json

from eva.kernel import digest, now
from .method_evaluation_exposure import reserve
from .method_lifecycle import _bounded_int, _hex
from .method_selection_admission import MethodSelectionAdmission
from .proposal_replay_measure import from_approved_scope
from .shadow_admission import AdmissionError, SelectedPlan


RESULT_PREFIX = "private-prospective-method-observation:"
RESULT_KIND = "private_prospective_method_observation"


def _measured(outcome, bound):
    if not isinstance(outcome, dict) or outcome.get("status") not in {
            "reproduced", "no_candidate", "not_reproduced"}:
        raise AdmissionError("prospective_invalid_measurement")
    if outcome["status"] != "reproduced":
        return {"status": outcome["status"], "exact": None, "experiment_ref": None}
    count, ref = outcome.get("exact_matches"), outcome.get("comparison_receipt")
    if not _bounded_int(count, 0, bound) or not _hex(ref):
        raise AdmissionError("prospective_invalid_measurement")
    return {"status": "reproduced", "exact": count, "experiment_ref": ref}


def _observation_record(result, logical_protocol, *, owner, parent, intent_key, intent_hash, plan_hash):
    if (not _hex(logical_protocol)
            or result.get("scope") != "protected_training_nomination_observation"
            or result.get("live_adoption_allowed") is not False
            or not _hex(result.get("assessment_protocol_id"))):
        raise AdmissionError("prospective_invalid_measurement")
    rows = result["results"]
    if type(rows) is not list or not 2 <= len(rows) <= 8:
        raise AdmissionError("prospective_invalid_measurement")
    observed = []
    for row in rows:
        hold, replay = row["holdout_cases"], row["replay_observation"]
        size = replay.get("cases")
        if (not _bounded_int(hold, 1, 128) or not _bounded_int(size, 1, 4)
                or replay.get("target_basis") != "reproduced_predeclared_reference_not_labelled_holdout"):
            raise AdmissionError("prospective_invalid_measurement")
        preserve = row["selected"].get("preservation")
        incumbent = _measured(row["incumbent"], hold)
        selection = _measured(row["selected"], hold)
        retry = _measured(replay["selected_plan"], size)
        preserve_status = preserve.get("status") if isinstance(preserve, dict) else None
        if preserve_status not in {None, "pass", "failed_or_unmeasured"}:
            raise AdmissionError("prospective_invalid_measurement")
        observed.append({"holdout_cases": hold, "replay_cases": size, "incumbent": incumbent,
                         "selected": selection, "selected_replay": retry,
                         "preservation": preserve_status})
    receipt = {"kind": RESULT_KIND, "version": 1, "_local_experience": True,
               "owner": owner, "evaluated_genome": parent,
               "intent_key": intent_key, "intent_hash": intent_hash, "plan_hash": plan_hash,
               "protocol_ref": logical_protocol, "comparison_ref": result["assessment_protocol_id"],
               "observations": observed, "teacher_evidence": False, "adoption_allowed": False}
    return receipt


class ProspectiveMethodAdmission(MethodSelectionAdmission):
    """The selected live method cannot be retried against consumed examples.

    This explicitly named path mutates only the local exposure ledger. The
    read-only comparisons remain separate and have no qualification authority.
    """

    def _before_reference_evaluation(self, *, study, plans, methods, witnesses, scope, source_check):
        cohort = [SelectedPlan(train, holdout, replay, json.loads(reference))
                  for train, holdout, replay, reference in plans]
        reader = from_approved_scope(self._app, cohort, methods, study.protocol_id,
                                     witnesses, scope, source_check)
        # The trusted host opens approved data here to reserve inputs before
        # any reference evaluation. Neither the reservation nor the replay
        # data is accessible to nomination/training subprocesses.
        reserve(self._app.store, study, reader.read(study), source_check=source_check)

    def _retain_prospective_observation(self, result, logical_protocol, *, study, witnesses, scope, reference_checks=()):
        store = self._app.store
        if not store.db.in_transaction:
            raise AdmissionError("prospective_invalid_measurement")
        receipt = _observation_record(result, logical_protocol, owner=store.identity()["id"],
            parent=store.genome()["genome_id"], intent_key=self._selection.intent_key,
            intent_hash=self._selection.intent_hash, plan_hash=self._selection.plan_hash)
        key = RESULT_PREFIX + digest(receipt)
        if store.get("operational", key) is not None:
            raise AdmissionError("prospective_observation_already_recorded")
        with store.local_experience():
            store.put("operational", key, {**receipt, "at": now()})
        return key

    async def _run(self, proof, *, keep_local_observation, include_replay=False, paired_wall=None):
        if keep_local_observation or not include_replay or paired_wall is None:
            raise AdmissionError("prospective_requires_paired_replay")
        return await super()._run(proof, keep_local_observation=False, include_replay=True,
                                  paired_wall=paired_wall)
