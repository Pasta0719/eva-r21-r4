"""Bounded learning provenance for cognition and diagnostics, never authorization."""
from . import parent_result

STATUSES = frozenset({"fresh_independent_holdout", "cached_result_not_remeasured",
    "no_candidate_evaluated", "own_attempt_unverified", "origin_unrecorded", "unavailable"})


def project(store, session_id, learned, binding=None):
    """No labels, examples, IDs, raw runner output, or authority enter this view."""
    try:
        item = parent_result._owner(store, session_id, learned["id"])
        if not item or item != learned:
            return {"status":"unavailable"}
        origin = item.get("evaluation_origin")
        if origin == "cached":
            return {"status":"cached_result_not_remeasured"}
        if origin != "own_attempt":
            return {"status":"origin_unrecorded"}
        if binding and (measure := parent_result._measurement(store, session_id, item, binding)):
            return {"status":"fresh_independent_holdout", "passed":measure["passed"],
                    "adoption":measure["adoption"]}
        if item.get("evaluation_work") == "no_candidate_evaluated" and not item.get("evaluation"):
            return {"status":"no_candidate_evaluated"}
        return {"status":"own_attempt_unverified"}
    except parent_result.FAILURES:
        return {"status":"unavailable"}


def latest(store, row):
    """Revalidate the latest owned journal entry without trusting output prose."""
    try:
        for entry in reversed(row["journal"][-parent_result.JOURNAL_TAIL:]):
            if parent_result.is_learning_entry(entry):
                item = store.get("experience_learning", entry.get("learning_id"), {})
                return project(store, row["id"], item, entry.get("parent_result_binding"))
    except parent_result.FAILURES:
        return {"status":"unavailable"}
    return None
