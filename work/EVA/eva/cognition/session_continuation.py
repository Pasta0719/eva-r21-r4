"""Small privacy-safe projection of durable, session-bound execution experience."""
from . import evaluation_observation, parent_result, session_calculation

LEARNING = {"evaluation_failure", "execution_failure", "skill_result"}
SEARCH = {"invalid_local_search_conditions", "catalogue_target_not_sent_or_conflicting",
          "switch_requires_sent_document", "no_local_match", "repeated_intent", "invalid_line_range", "invalid_comparison_conditions"}
PROOFS = {"independent_holdout", "cached_result_not_remeasured", "execution_not_verified", "unavailable"}


def project(store, row):
    journal = row.get("journal", [])
    result = {}
    for entry in reversed(journal):
        if entry.get("action") != "learn" or entry.get("kind") not in LEARNING:
            continue
        try:
            view = parent_result._one(store, row, entry)
        except parent_result.FAILURES:
            view = {}
        proof = view.get("proof")
        observed=evaluation_observation.project(store,row["id"],
            store.get("experience_learning",entry.get("learning_id"),{}),entry.get("parent_result_binding"))
        item = {"status": {"evaluation_failure":"reported_rejection", "execution_failure":"execution_failed",
                           "skill_result":"recorded_success"}[entry["kind"]],
                "scope": proof if proof in PROOFS else "unavailable"}
        if entry["kind"] == "skill_result":
            break  # Keep the existing grounded parent success, not a second copy.
        if proof == "cached_result_not_remeasured":
            item["status"]="cached_prior_result"
        if observed.get("status")=="no_candidate_evaluated":
            item.update(status="no_candidate_evaluated",scope="execution_not_verified")
        if proof == "independent_holdout":
            item.update({k:view[k] for k in ("passed","adoption") if k in view})
        reason=entry.get("status")
        if reason in {"holdout_or_regression_failed","cached_learning_result_not_remeasured",
                      "no_candidate_reached_independent_evaluation"}:
            item["reason"]=reason
        result["last_learning"] = item
        break
    for entry in reversed(journal):
        if entry.get("kind") == "retrieval":
            break
        if entry.get("status") not in SEARCH or entry.get("action") != "recall":
            continue
        result["last_search"] = {"status":entry["status"]}
        # Redacted, typed diagnostics produced by the validated search planner.
        if type(entry.get("search_error")) is dict:
            result["last_search"]["validation"] = entry["search_error"]
        break
    if failure := session_calculation.unresolved_calculation(journal):
        issue=failure.get("plan_error") or {}
        result["calculation"] = {"scope":"not_measured",
                                 "repair":"use_sent_operands_and_prior_steps",
                                 **{k:issue[k] for k in ("step","argument","reference_kind") if k in issue}}
    elif any(e.get("kind")=="measured_result" and e.get("status")=="reproduced" for e in journal):
        result["calculation"] = {"scope":"isolated_local_measurement", "independent_evaluation":"not_implied"}
    return result


def access(choices, registered, prepared, *, prior_verified=False, reported=None):
    # These are local capabilities, not evidence that an evaluator ran.
    return {"evaluation_api":"learn" if choices else "no_eligible_new_scope",
            "eligible_scopes":len(choices), "registered_complete_scopes":registered,
            "preparation_available":prepared, "raw_holdout_replay":"not_available_to_model",
            "prior_isolated_evaluation":"completed" if prior_verified else "not_proven_for_this_turn",
            **({"last_learning_scope":reported["scope"]} if reported else {})}
