"""Read-only protected assessment of training nominations, not a promotion gate."""
from contextlib import closing
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from eva.dsl import validate
from eva.kernel import canonical, digest
from eva.laboratory import Laboratory
from eva.laboratory.guarded_input import TransactionalInput
from eva.learning import Task, proposal_methods
from eva.learning.method_outcomes import Study, _arm, freeze
from eva.learning.proposal_holdout_study import _observed
from eva.memory import Store


async def assess(origin, study, selected_plan, *, source_check, compare_training, wall_timeout_s, replay_reader=None, witness=None):
    """Freeze both arms for the cohort before opening labels in the evaluator.

    compare_training is the internal host orchestrator, whose evaluator
    eligibility check reads the frozen split; its child workers never see it.
    Accept no model callback or caller-supplied assessment, and do not persist
    a decision or choose a different candidate after measuring it.
    """
    if not isinstance(source_check, TransactionalInput) or type(study) is not Study:
        raise ValueError("nomination_assessment_requires_authorized_study")
    if (type(wall_timeout_s) not in (int, float) or not math.isfinite(wall_timeout_s)
            or not 0 < wall_timeout_s <= 90):
        raise ValueError("nomination_assessment_wall_bound")
    if replay_reader is not None:
        from .proposal_replay_measure import ReplayReader, measure_group
        if type(replay_reader) is not ReplayReader or replay_reader.source_check is not source_check:
            raise ValueError("nomination_assessment_replay_requires_same_source")
    plan = json.loads(canonical(selected_plan))
    type_in, type_out, _ = proposal_methods._decode(plan, proposal_methods.STAGE_ROLES)
    snapshot = json.loads(study.snapshot)
    if digest(snapshot) != study.protocol_id:
        raise ValueError("nomination_assessment_study_changed")
    tasks = [Task(**record["task"]) for record in snapshot["designs"]]
    if any((task.input_type, task.output_type) != (type_in, type_out) for task in tasks):
        raise ValueError("nomination_assessment_plan_shape")

    def verify():
        with source_check.transaction():
            source_check()
            if freeze(origin, tasks, snapshot["method_ids"]) != study:
                raise ValueError("nomination_assessment_source_changed")

    verify()
    inventory = snapshot["inventory"]
    inherited = {key: expr for key, owner, expr, _, _ in inventory if not owner.startswith("telemetry:")}
    frozen = []
    for task in tasks:
        # The protected host must be able to check the actual hold-out's
        # independence. The disposable HOST copy is never a child DTO.
        approved = Task(task.key, "", type_in, type_out, json.loads(canonical(task.training)),
                        json.loads(canonical(task.holdout)))
        wire = await compare_training(origin, approved, json.loads(canonical(plan)),
                                      wall_timeout_s=wall_timeout_s, source_check=source_check)
        source_check()
        if (type(wire) is not dict or wire.get("scope") != "guarded_native_training_proposers/1"
                or wire.get("wall_timeout_s_per_arm") != wall_timeout_s
                or wire.get("aggregate_cpu_rss_matched") is not False
                or wire.get("plan_sha256") != digest(plan) or wire.get("live_adoption_allowed") is not False):
            raise ValueError("nomination_assessment_training_receipt")
        nominees, cost = [], {}
        for name, skills in (("incumbent", inherited), ("selected", {})):
            outcome = wire[name]
            if type(outcome) is not dict or "candidate" not in outcome:
                raise ValueError("nomination_assessment_missing_arm")
            candidate = outcome["candidate"]
            if candidate is not None:
                candidate = json.loads(canonical(candidate))
                if (type(candidate) is not dict or set(candidate) != {"input_type", "output_type", "ast"}
                        or (candidate["input_type"], candidate["output_type"]) != (type_in, type_out)):
                    raise ValueError("nomination_assessment_invalid_candidate")
                validate(candidate, skills)
            nominees.append(candidate)
            elapsed = outcome.get("elapsed_wall_s")
            status = outcome.get("status")
            if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
                    or type(status) is not str or len(status) > 96
                    or (candidate is not None) != (status == "nominated")
                    or status == "nominated" and elapsed > wall_timeout_s):
                raise ValueError("nomination_assessment_training_cost")
            measured = {"status": status, "elapsed_wall_s": elapsed}
            if name == "incumbent" and "fold_fit_cost" in outcome:
                measured.update(fold_fit_count=len(outcome["fold_fit_cost"]),
                                fold_check_calls=outcome["fold_check_calls"],
                                final_fit_count=len(outcome["final_fit_cost"]))
            if name == "selected" and "training_cost" in outcome:
                selected_cost = outcome["training_cost"]
                measured.update(attempted_programs=selected_cost["attempts"],
                                completed_dsl_steps=selected_cost["completed_dsl_steps"])
            cost[name] = measured
        frozen.append((*nominees, cost))
    verify()
    # Read only after all nominations are frozen, then score exactly those
    # programs; replay does not choose a new nominee or refit either arm.
    replay = replay_reader.read(study) if replay_reader is not None else None
    if replay is not None and len(replay) != len(frozen):
        raise ValueError("nomination_assessment_replay_cohort")
    results = []
    with TemporaryDirectory(prefix="eva-protected-nominations-") as scratch:
        directory = Path(scratch)
        with closing(Store(directory / "assessment.db")) as records:
            lab = Laboratory(records, directory / "lab")
            for ordinal, (task, (incumbent, selected, cost)) in enumerate(zip(tasks, frozen)):
                arms, assessment_cost = [], []
                for slot, candidate, skills in (("incumbent",incumbent,inherited), ("selected",selected,{})):
                    started = perf_counter()
                    arms.append(await _arm(lab, {"candidate": candidate}, task, skills, inventory,
                                           source_check=source_check,
                                           **({"witness":witness.phase(ordinal,slot)} if witness else {})))
                    assessment_cost.append(perf_counter() - started)
                baseline, new = arms
                size = len(task.holdout)
                both_measured = all(arm["status"] == "reproduced" for arm in arms)
                row = {"case_group": ordinal, "holdout_cases": size,
                                "nomination_observations": {slot: _observed(arm, size)
                                    for slot, arm in zip(("incumbent", "selected"), arms)},
                                "incumbent": baseline, "selected": new, "training_cost": cost,
                                "assessment_host_wall_s": dict(zip(("incumbent", "selected"), assessment_cost)),
                                "paired_exact_delta": (new["exact_matches"]-baseline["exact_matches"])
                                                       if both_measured else None}
                if replay is not None:
                    row["replay_observation"] = await measure_group(
                        lab, replay[ordinal], incumbent, selected, inherited, source_check=source_check,
                        **({"witness":witness,"group_index":ordinal} if witness else {}))
                results.append(row)
    verify()
    protocol = ["training-nomination-assessment/1", study.protocol_id, digest(plan), wall_timeout_s]
    if replay is not None:
        protocol += ["same-frozen-nominees-reference-replay/1", replay_reader._witnesses]
    return {"scope": "protected_training_nomination_observation", "study_protocol_id": study.protocol_id,
            "assessment_protocol_id": digest(protocol),
            "requested_wall_timeout_s_per_arm": wall_timeout_s, "aggregate_cpu_rss_matched": False,
            "plan_sha256": digest(plan),
            "live_adoption_allowed": False, "results": results}
