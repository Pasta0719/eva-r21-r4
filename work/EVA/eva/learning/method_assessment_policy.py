"""Interpretation of a measured prospective comparison; never issues authority.

A protected caller must separately authenticate inputs, custody, scope, the
incumbent generation, actual receipts and effect (rather than dictionary shape).
"""
import math

from eva.kernel import digest
from .method_lifecycle import _bounded_int, _hex

# A fixed testable rule chosen before reading results. This evaluates just the
# observed stratum; it does not assert that the method works for other tasks.
VERSION = "bounded-prospective-method-comparison/1"
METRIC = "independent_exact_count_without_observed_regression"
SCOPE = "protected_training_nomination_observation"


def envelope(*, protocol_id, intent_hash, plan_hash, applicability_hash, wall_s):
    if (not all(_hex(v) for v in (protocol_id, intent_hash, plan_hash, applicability_hash))
            or type(wall_s) not in (int, float) or not math.isfinite(wall_s)
            or not 0 < wall_s <= 90):
        raise ValueError("method_assessment_invalid_precommit")
    return digest([VERSION, METRIC, protocol_id, intent_hash, plan_hash, applicability_hash, wall_s])


def _nominee(result, limit):
    steps = result.get("interpreter_steps") if isinstance(result, dict) else None
    if (not isinstance(result, dict) or result.get("status") != "reproduced"
            or not _hex(result.get("comparison_receipt"))
            or not _bounded_int(result.get("exact_matches"), 0, limit)
            or type(steps) not in (int, float) or not math.isfinite(steps) or steps <= 0):
        return None
    return result["exact_matches"]


def _preserved(result):
    data = result.get("preservation")
    return (isinstance(data, dict) and data.get("status") == "pass"
            and _hex(data.get("receipt_hash")) and type(data.get("total")) is int
            and data["total"] > 0 and type(data.get("matches")) is int and data["total"] == data["matches"])


def finding(report, *, study, plan, wall_s):
    """A narrow measurement finding (not a promotion decision).

    For equivalence on accuracy, this correctness protocol deliberately does
    not infer a resource benefit from different internal attempt counts.
    """
    if (not isinstance(report, dict) or report.get("scope") != SCOPE
            or report.get("study_protocol_id") != study or report.get("plan_sha256") != plan
            or report.get("requested_wall_timeout_s_per_arm") != wall_s
            or not _hex(report.get("assessment_protocol_id"))
            or report.get("live_adoption_allowed") is not False):
        return "comparison_incomplete"
    rows = report.get("results")
    if type(rows) is not list or not 2 <= len(rows) <= 8:
        return "comparison_incomplete"
    labelled_gain = False
    reference_gain = False
    measured_failure = False
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            return "comparison_incomplete"
        if type(row.get("case_group")) is not int or row["case_group"] != index:
            return "comparison_incomplete"
        hold, replay = row.get("holdout_cases"), row.get("replay_observation")
        if (not _bounded_int(hold, 1, 128) or not isinstance(replay, dict)
                or not _bounded_int(replay.get("cases"), 1, 4)
                or replay.get("target_basis") != "reproduced_predeclared_reference_not_labelled_holdout"
                or not _hex(replay.get("reference_receipt"))):
            return "comparison_incomplete"
        arms = (row.get("incumbent"), row.get("selected"))
        first, second = [_nominee(arm, hold) for arm in arms]
        prior_again, new_again = [_nominee(replay.get(slot), replay["cases"])
                                  for slot in ("baseline", "selected_plan")]
        if None in (first, second, prior_again, new_again):
            return "comparison_incomplete"
        if not all(map(_preserved, arms)):
            return "preservation_failed_or_unmeasured"
        costs = row.get("training_cost", {})
        for name in ("incumbent", "selected"):
            arm = costs.get(name) if isinstance(costs, dict) else None
            elapsed = arm.get("elapsed_wall_s") if isinstance(arm, dict) else None
            if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or not 0 < elapsed <= wall_s
                    or arm.get("status") != "nominated"):
                return "resource_incomplete"
        measured_failure |= second != hold or new_again != replay["cases"]
        labelled_gain |= second > first
        reference_gain |= new_again > prior_again
    if measured_failure:
        return "measured_selected_inexact"
    if labelled_gain:
        return "observed_labelled_exactness_gain"
    if reference_gain:
        return "observed_reference_only_gain"
    return "observed_accuracy_tie"
