"""One bounded idle reconsideration after a measured method setback."""
from eva.kernel import digest, now
from .method_selection_binding import bind
from .prospective_method_admission import RESULT_PREFIX, RESULT_KIND

REVIEW_PREFIX = "private-prospective-method-reconsideration:"
MAX_RECEIPTS = 64


def _measured_setback(result):
    for row in result["observations"]:
        if any(part["status"] == "reproduced" and part["exact"] < row[count]
               for part, count in ((row["selected"], "holdout_cases"),
                                   (row["selected_replay"], "replay_cases"))):
            return "reproduced_inexact_result"
    return None


def reconsider(store, *, admitted):
    """Retain an untested alternative, never a ranking, label or permission."""
    with store.transaction(), store.local_experience():
        if not admitted():
            return None
        owner, genome = store.identity()["id"], store.genome()["genome_id"]
        rows = store.rows("operational", MAX_RECEIPTS + 1, kind=RESULT_KIND)
        if len(rows) > MAX_RECEIPTS:
            return None
        candidates = {}
        for key, row in rows:
            try:
                stable = {k: v for k, v in row.items() if k != "at"}
                if (key != RESULT_PREFIX + digest(stable)
                        or row.get("_local_experience") is not True or row.get("version") != 1
                        or row.get("owner") != owner or row.get("evaluated_genome") != genome
                        or row.get("adoption_allowed") is not False or row.get("teacher_evidence") is not False):
                    continue
                selected = bind(store, row["intent_key"], row["plan_hash"])
                if selected.intent_hash != row["intent_hash"]:
                    continue
                candidates[key] = row, _measured_setback(row)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
        # No claiming an alternate is new after truncating the relevant history.
        for receipt, (row, problem) in candidates.items():
            key = REVIEW_PREFIX + digest(receipt)
            if not problem or store.get("operational", key) is not None:
                continue
            same_intent = [record["plan_hash"] for record, _ in candidates.values()
                           if record["intent_hash"] == row["intent_hash"]]
            source = store.get("operational", row["intent_key"])
            untested = [digest(plan) for plan in source["plans"] if digest(plan) not in same_intent]
            if not admitted():
                return None
            store.put("operational", key, {
                "kind": "private_prospective_method_reconsideration", "_local_experience": True,
                "at": now(), "intent_hash": row["intent_hash"], "failed_plan_hash": row["plan_hash"],
                "observation_ref": digest(receipt), "signal": problem,
                "alternative_plan_hashes": untested, "status": (
                    "awaiting_fresh_independent_scope" if untested else "no_untested_plan_in_intent"),
                "teacher_evidence": False, "adoption_allowed": False, "grants_training_authority": False,
            })
            return key
        return None
