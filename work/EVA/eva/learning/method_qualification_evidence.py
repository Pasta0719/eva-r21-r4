"""Allowlisted durable evidence of a local assay; not an adoption certificate."""
import math

from eva.kernel import digest
from .method_lifecycle import _bounded_int, _hex
from .shadow_admission import AdmissionError

KIND = "protected_nomination_measurement_evidence/1"


def _typed_measurement(row, bound):
    state = row.get("status") if type(row) is dict else None
    if state in ("no_candidate", "not_reproduced"):
        # Do not infer precision, reproducibility or cost from an aborted arm.
        return {"status": state}
    steps = row.get("interpreter_steps") if type(row) is dict else None
    if (state != "reproduced" or not _hex(row.get("comparison_receipt"))
            or not _bounded_int(row.get("exact_matches"), 0, bound)
            or type(steps) not in (int, float) or not math.isfinite(steps) or steps < 0):
        raise AdmissionError("qualification_invalid_evaluator_evidence")
    return {key: row[key] for key in ("status", "comparison_receipt", "exact_matches", "interpreter_steps")}


def _nominee(row, limit):
    observed = _typed_measurement(row, limit)
    program = row.get("program_hash")
    if observed["status"] == "reproduced" and not _hex(program):
        raise AdmissionError("qualification_program_unbound")
    if _hex(program):
        observed["program_hash"] = program
    preserved = row.get("preservation")
    if preserved is not None:
        if (type(preserved) is not dict or not _hex(preserved.get("receipt_hash"))
                or not _bounded_int(preserved.get("total"), 0, 4096)
                or not _bounded_int(preserved.get("matches"), 0, preserved["total"])
                or preserved.get("status") not in ("pass", "failed_or_unmeasured")
                or (preserved["status"] == "pass") != (preserved["total"] > 0 and
                                                      preserved["total"] == preserved["matches"])):
            raise AdmissionError("qualification_invalid_preservation_evidence")
        observed["preservation"] = {k: preserved[k] for k in ("matches", "total", "receipt_hash", "status")}
    return observed


def _wall(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise AdmissionError("qualification_invalid_host_wall_observation")
    return value


def _paired_wall(observed):
    if type(observed) is not dict or observed.keys() != {"incumbent", "selected"}:
        raise AdmissionError("qualification_invalid_host_wall_observation")
    return {arm: _wall(observed[arm]) for arm in ("incumbent", "selected")}


def retained(result, *, reference_checks):
    """Drop inputs, executable bodies, intermediate outputs and free-form text.

    This is called only by the final owner-guarded transaction and keeps failed
    comparisons. Hashes and cost observations remain nonauthorizing.
    """
    if (type(result) is not dict or not all(_hex(result.get(k)) for k in
            ("study_protocol_id", "assessment_protocol_id", "plan_sha256"))
            or result.get("live_adoption_allowed") is not False or result.get("aggregate_cpu_rss_matched") is not False
            or result.get("scope") != "protected_training_nomination_observation"):
        raise AdmissionError("qualification_invalid_report_binding")
    wall = result.get("requested_wall_timeout_s_per_arm")
    groups = result.get("results")
    if (type(wall) not in (int, float) or not math.isfinite(wall) or not 0 < wall <= 90
            or type(groups) is not list or not 2 <= len(groups) <= 8
            or type(reference_checks) is not tuple or len(reference_checks) != len(groups)
            or not all(_hex(ref) for ref in reference_checks)):
        raise AdmissionError("qualification_missing_reference_binding")

    recordings = []
    for idx, (row, checked_ref) in enumerate(zip(groups, reference_checks)):
        if (type(row) is not dict or type(row.get("case_group")) is not int or row["case_group"] != idx
                or not _bounded_int(row.get("holdout_cases"), 1, 128)):
            raise AdmissionError("qualification_invalid_case_range")
        replay = row.get("replay_observation")
        if (type(replay) is not dict or replay.get("target_basis") != "reproduced_predeclared_reference_not_labelled_holdout"
                or not _bounded_int(replay.get("cases"), 1, 4)
                or not all(_hex(replay.get(k)) for k in ("reference_program_sha256", "reference_receipt"))):
            raise AdmissionError("qualification_invalid_replay_binding")
        cost = row.get("training_cost")
        metrics = {}
        for name in ("incumbent", "selected"):
            arm = cost.get(name) if type(cost) is dict else None
            elapsed = arm.get("elapsed_wall_s") if type(arm) is dict else None
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                raise AdmissionError("qualification_invalid_cost_observation")
            metrics[name] = {"elapsed_wall_s": elapsed, "nominated": arm.get("status") == "nominated"}
        wall_fields = ("replay_host_wall_s", "shared_reference_host_wall_s")
        timing = {}
        if ("assessment_host_wall_s" in row or "initial_reference_lab_wall_s" in row
                or any(key in replay for key in wall_fields)):
            timing["host_wall_observation"] = {
                "scope": "host_elapsed_including_worker_and_checks_not_process_cpu_or_rss/1",
                "shared_initial_reference_lab": _wall(row.get("initial_reference_lab_wall_s")),
                "holdout_and_preservation": _paired_wall(row.get("assessment_host_wall_s")),
                "exact_reference_replay_arms": _paired_wall(replay.get("replay_host_wall_s")),
                "shared_exact_replay_reference": _wall(replay.get("shared_reference_host_wall_s")),
            }
        n = row["holdout_cases"]
        r = replay["cases"]
        recordings.append({"group": idx, "initial_reference_proof": checked_ref, "holdout_cases": n,
                           "incumbent": _nominee(row["incumbent"], n), "selected": _nominee(row["selected"], n),
                           "training_cost": metrics, **timing,
                           "replay": {"cases": r, "reference_receipt": replay["reference_receipt"],
                                      "reference_program_sha256": replay["reference_program_sha256"],
                                      "incumbent": _typed_measurement(replay["baseline"], r),
                                      "selected": _typed_measurement(replay["selected_plan"], r)}})

    evidence = {"kind": KIND, "groups": recordings, "wall_timeout_per_arm_s": wall,
                "assessment_protocol": result["assessment_protocol_id"], "study_protocol": result["study_protocol_id"],
                "plan_hash": result["plan_sha256"], "resource_cost_parity_claimed": False,
                "teacher_evidence": False, "promotion_authority": False}
    return evidence, digest(evidence)
