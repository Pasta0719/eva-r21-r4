"""Private, bounded memory of a protected observation, never a promotion certificate."""
from ..kernel import digest, now
from . import method_lifecycle as life
from .shadow_admission import AdmissionError

KIND = "private_method_holdout_observation"
PREFIX = "private-method-holdout-observation:"
OBSERVATIONS = frozenset({"no_candidate", "not_reproduced", "heldout_incomplete",
                          "preservation_failed_or_unmeasured", "all_cases_exact_and_preserved"})


def _side(raw, total):
    if type(raw) is not dict:
        raise AdmissionError("selected_method_observation_invalid")
    observed = raw.get("observation")
    count = raw.get("exact_matches")
    evidence = raw.get("comparison_receipt")
    if (type(observed) is not str or observed not in OBSERVATIONS
            or count is not None and not life._bounded_int(count, 0, total)
            or evidence is not None and not life._hex(evidence)):
        raise AdmissionError("selected_method_observation_invalid")
    return {"observation": observed, "exact_matches": count, "experiment_ref": evidence}


def _record(store, result, protocol, plan_hash):
    """Only called inside the already-checked local host result transaction."""
    if not store.db.in_transaction:
        raise AdmissionError("selected_method_requires_host_transaction")
    required = ("budget_matched", "training_attempt_units_match", "replay_partition_scored", "live_adoption_allowed")
    if (result.get("scope") != "offline_unmatched_heldout_observation"
            or any(result.get(flag) is not False for flag in required)
            or not life._hex(protocol) or not life._hex(plan_hash)
            or result.get("plan_sha256") != plan_hash):
        raise AdmissionError("selected_method_observation_invalid")
    rows = result.get("results")
    if type(rows) is not list or not 2 <= len(rows) <= 8:
        raise AdmissionError("selected_method_observation_invalid")
    public_counts = []
    for index, row in enumerate(rows):
        if (type(row) is not dict or type(row.get("case_group")) is not int or row["case_group"] != index
                or not life._bounded_int(row.get("oracle_cases"), 1, 128)):
            raise AdmissionError("selected_method_observation_invalid")
        size = row["oracle_cases"]
        public_counts.append({"cases": size, "baseline": _side(row.get("baseline"), size),
                              "candidate": _side(row.get("selected_plan"), size)})
    key = PREFIX + digest([protocol, plan_hash])
    receipt = {"kind": KIND, "version": 1, "protocol_ref": protocol, "plan_sha256": plan_hash,
               "_local_experience": True, "cases": public_counts,
               "repeatable_budget_comparison": False, "scored_replay": False,
               "teacher_evidence": False, "adoption_allowed": False}
    prior = store.get("operational", key)
    if prior is not None:
        if type(prior) is not dict or {k: v for k, v in prior.items() if k != "at"} != receipt:
            raise AdmissionError("selected_method_observation_already_recorded")
        return key
    with store.local_experience():
        store.put("operational", key, {**receipt, "at": now()})
    return key
