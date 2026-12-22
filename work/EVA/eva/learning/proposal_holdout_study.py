"""Detached paired held-out observation, not a method authorization or verdict."""
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from eva.kernel import canonical, digest
from eva.laboratory import Laboratory
from eva.laboratory.guarded_input import TransactionalInput
from eva.learning import Task, proposal_methods
from eva.learning.composition_probe import TrainingProblem
from eva.learning.composition_worker import search_worker, train_plan_worker
from eva.learning.method_outcomes import CAP, Study, _arm, freeze
from eva.learning.proposal_worker_protocol import PLAN_LIMIT
from eva.memory import Store


def _observed(arm, total):
    if arm["status"] != "reproduced":
        return arm["status"]
    if arm["preservation"]["status"] != "pass":
        return "preservation_failed_or_unmeasured"
    if arm["exact_matches"] != total:
        return "heldout_incomplete"
    return "all_cases_exact_and_preserved"


async def observe(origin, study, selected_plan, *, source_check, replay_reader=None):
    """Measure a frozen study without changing the source or selecting a plan.

    The external owner/cohort authority is mandatory and independent of this
    helper. Only measured effects on these cases are returned; the two search
    strategies are neither cost-matched nor equivalent in candidate grammar.
    """
    if not isinstance(source_check, TransactionalInput):
        raise ValueError("proposal_study_requires_transactional_source")
    if replay_reader is not None:
        from eva.learning.proposal_replay_measure import ReplayReader, measure_group
        if type(replay_reader) is not ReplayReader or replay_reader.source_check is not source_check:
            raise ValueError("proposal_study_replay_requires_same_source")
    if type(study) is not Study:
        raise ValueError("proposal_study_protocol_changed")
    dataset = json.loads(study.snapshot)
    if digest(dataset) != study.protocol_id:
        raise ValueError("proposal_study_protocol_changed")
    # Freeze the caller's data object before any await and reject inconsistent
    # scope for *all* tasks before any search receives training material.
    chosen = json.loads(canonical(selected_plan))
    ins, outs, _ = proposal_methods._decode(chosen, proposal_methods.STAGE_ROLES)
    tasks = [Task(**record["task"]) for record in dataset["designs"]]
    if any((task.input_type, task.output_type) != (ins, outs) for task in tasks):
        raise ValueError("proposal_study_plan_shape")

    def verify_scope():
        with source_check.transaction():
            source_check()
            if freeze(origin, tasks, dataset["method_ids"]) != study:
                raise ValueError("proposal_study_source_changed")

    verify_scope()
    inventory = dataset["inventory"]
    skills = {key: expr for key, owner, expr, _, _ in inventory if not owner.startswith("telemetry:")}
    frozen_hash = digest(chosen)
    measurements = []
    for task in tasks:
        problem = TrainingProblem("", "", task.input_type, task.output_type, tuple(task.training))
        baseline = await search_worker(problem, skills, (), source_check=source_check)
        selected = await train_plan_worker(problem, chosen, source_check=source_check)
        if selected["training"]["plan_sha256"] != frozen_hash:
            raise ValueError("proposal_study_selected_plan_changed")
        measurements.append((baseline, selected))
    # No held-out evaluator is run until both training arms have finished for
    # the entire cohort. Only the lab subprocess receives oracle-side operands.
    verify_scope()
    # Open the replay-only records for measurement only after every training
    # child is closed. Even this optional host-side reader cannot feed search.
    replay = replay_reader.read(study) if replay_reader is not None else None
    if replay is not None and len(replay) != len(tasks):
        raise ValueError("proposal_study_replay_cohort")
    results = []
    with TemporaryDirectory(prefix="eva-proposal-holdout-") as tmp:
        directory = Path(tmp)
        with closing(Store(directory / "receipt.db")) as receipt_store:
            lab = Laboratory(receipt_store, directory / "lab")
            for ordinal, (task, (base_wire, selected_wire)) in enumerate(zip(tasks, measurements)):
                base_search = base_wire["arms"][0]
                selected_search = selected_wire["training"]
                winner = selected_search["winner"]
                baseline = await _arm(lab, base_search, task, skills, inventory, source_check=source_check)
                selected = await _arm(lab, {"candidate": winner["program"] if winner is not None else None},
                                      task, {}, inventory, source_check=source_check)
                oracle_cases = len(task.holdout)
                baseline["observation"] = _observed(baseline, oracle_cases)
                selected["observation"] = _observed(selected, oracle_cases)
                baseline["training_cost"] = {k: base_search[k] for k in
                    ("feature_attempts", "fitted_programs", "dsl_calls", "completed_dsl_steps", "elapsed_search_s")}
                selected["training_cost"] = {k: selected_search[k] for k in
                    ("attempts", "dsl_calls", "completed_dsl_steps", "elapsed_search_s", "frontier_truncated")}
                both_measured = baseline["status"] == selected["status"] == "reproduced"
                row = {"case_group": ordinal, "oracle_cases": oracle_cases,
                                "oracle_hash": digest(task.holdout), "baseline": baseline,
                                "selected_plan": selected, "paired_exact_delta": (
                                    selected["exact_matches"] - baseline["exact_matches"] if both_measured else None)}
                if replay is not None:
                    row["replay_observation"] = await measure_group(
                        lab, replay[ordinal], base_search["candidate"], winner["program"] if winner is not None else None,
                        skills, source_check=source_check)
                results.append(row)
    verify_scope()
    replay_scored = replay is not None and all(
        row["replay_observation"][arm]["status"] == "reproduced"
        for row in results for arm in ("baseline", "selected_plan"))
    return {"scope": "offline_unmatched_heldout_observation", "study_protocol_id": study.protocol_id,
            "plan_sha256": frozen_hash, "observation_protocol_id": digest(
                ["proposal-holdout/1", study.protocol_id, frozen_hash, CAP, PLAN_LIMIT] if replay is None
                else ["proposal-holdout-replay/1", study.protocol_id, frozen_hash, CAP, PLAN_LIMIT,
                      replay_reader._witnesses]),
            "budget_matched": False, "training_attempt_units_match": False,
            "baseline_budget": {"feature_cap": CAP, "fits_features": True, "allows_inherited_skills": True,
                                "worker_also_searches_v1_prototype": True},
            "selected_plan_budget": {"frontier_cap": PLAN_LIMIT, "fits_features": False,
                                     "allows_inherited_skills": False},
            "holdout_source": "predeclared_study_split", "replay_partition_scored": replay_scored,
            "live_adoption_allowed": False, "results": results}
